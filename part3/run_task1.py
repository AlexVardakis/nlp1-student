#!/usr/bin/env python3
"""Project 3 — Full Task 1 Experiment Runner (Snellius-ready, vLLM v1).

Implements the complete Task 1 design from `part3/NOTES.md`:
  0. Exact Project 1/2 IMDB split reconstruction (2,000 val + 22,678 new_test),
     stratified 4,000-review held-out test subsample (saved to disk), and
     representativeness checks (class balance + word-count quartiles + KS tests).
  1. Step 1.3 — Prompt comparison (P1_minimal vs P3_criteria, 0-shot, greedy, 2k val)
     on Qwen/Qwen3.5-4B -> selects winning prompt.
  2. Step 1.4 — Few-shot study (0-shot reused + 1-shot Pos/Neg class-bias +
     2-shot Set A [Pos, Neg], reversed [Neg, Pos], and Set B [Pos, Neg], 2k val)
     on Qwen/Qwen3.5-4B -> selects winning shot setup.
  3. Step 1.5 — Sampling parameter sweep (T in {0.3, 0.7}, top_p in {0.5, 0.8},
     top_k in {2, 20}, Qwen preset T=0.7/p=0.8/k=20; 3 seeds each = 21 runs, 2k val)
     on Qwen/Qwen3.5-4B -> selects winning sampling config.
  4. Step 1.6 — Cross-family comparison & final test:
     - Qwen/Qwen3.5-4B final evaluation on 4,000 stratified test reviews
       (run before unloading Qwen so each model is loaded only once).
     - ibm-granite/granite-4.2-3b validation check on 2,000 val reviews
       (Qwen's winning sampling config + IBM preset T=1.0, top_p=0.95 x 3 seeds).
     - ibm-granite/granite-4.2-3b final evaluation on 4,000 stratified test reviews
       (Qwen's winning config, plus IBM preset if it beat Qwen's config on val).
     - McNemar's test, prediction agreement, error by word-count quartile,
       confusion matrices, and compute/resource comparison.

Every single run saves per-review raw outputs, parsed predictions, gold labels,
token counts, and metrics atomically to `part3/results/task1/runs/<run_id>.json`,
and completed runs are automatically reused on restart (pass `--force` to rerun).

Use `--dry-run` locally on Mac/CPU to verify splits, demos, run plan, and parser.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, ks_2samp


# ---------------------------------------------------------------------------
# Constants & Prompts
# ---------------------------------------------------------------------------

QWEN_ID = "Qwen/Qwen3.5-4B"
GRANITE_ID = "ibm-granite/granite-4.2-3b"

VAL_SEED = 0
N_VALIDATION = 2000
TEST_4K_SEED = 42
N_TEST_4K = 4000
STOCHASTIC_SEEDS = [0, 1, 2]
MAX_NEW_TOKENS = 16

# Selection thresholds (matching NOTES.md & Project 1/2 0.5pp ROPE)
STOCHASTIC_GAIN_THRESHOLD = 0.005  # Require >= +0.5pp to prefer stochastic over greedy
SHOT_TIE_MARGIN = 0.0015  # Within 0.15pp, prefer simpler/better-balanced setup

PROMPTS = {
    "P1_minimal": (
        "Classify the sentiment of the following movie review as Positive or Negative. "
        "Reply with exactly one word: Positive or Negative."
    ),
    "P3_criteria": (
        "Classify the overall sentiment of the following movie review as Positive or Negative. "
        "Focus on the reviewer's final verdict, paying attention to sarcasm, negation, and mixed praise or criticism. "
        "Reply with exactly one word: Positive or Negative."
    ),
}

LABEL_MAP = {"negative": 0, "positive": 1}
QUARTILE_LABELS = ["Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long"]


# ---------------------------------------------------------------------------
# 1. HTML-only cleaning, splits & representativeness
# ---------------------------------------------------------------------------


class ReviewHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        self.parts.append(" ")

    def handle_endtag(self, tag) -> None:
        self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def strip_html_only(text: str) -> str:
    """Strip HTML tags/entities and collapse whitespace while keeping original casing & punctuation."""
    parser = ReviewHTMLParser()
    parser.feed(text)
    parser.close()
    return " ".join("".join(parser.parts).split())


def _find_cached_imdb_snapshot() -> Path | None:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    snapshots_dir = hub_dir / "datasets--mteb--imdb" / "snapshots"
    if not snapshots_dir.exists():
        return None
    for snap in sorted(snapshots_dir.iterdir(), reverse=True):
        if (snap / "data" / "train-00000-of-00001.parquet").exists() and (
            snap / "data" / "test-00000-of-00001.parquet"
        ).exists():
            return snap
    return None


def load_imdb_splits(out_dir: Path, local_imdb_dir: str | None = None):
    splits = {
        "train": "data/train-00000-of-00001.parquet",
        "test": "data/test-00000-of-00001.parquet",
    }

    if local_imdb_dir:
        base = Path(local_imdb_dir)
        print(f"Loading IMDB from local directory: {base}")
        df_train = pd.read_parquet(base / splits["train"])
        df_test_orig = pd.read_parquet(base / splits["test"])
    else:
        try:
            df_train = pd.read_parquet("hf://datasets/mteb/imdb/" + splits["train"])
            df_test_orig = pd.read_parquet("hf://datasets/mteb/imdb/" + splits["test"])
        except Exception as exc:
            cached = _find_cached_imdb_snapshot()
            if cached is None:
                raise
            print(
                f"HuggingFace remote fetch unavailable ({type(exc).__name__}); "
                f"using local cache: {cached}"
            )
            df_train = pd.read_parquet(cached / splits["train"])
            df_test_orig = pd.read_parquet(cached / splits["test"])

    # Exact Project 1/2 splits
    df_val = df_test_orig.sample(n=N_VALIDATION, random_state=VAL_SEED).sort_index()
    df_test_full = df_test_orig.drop(index=df_val.index)

    # Assert exact bit-for-bit match against saved Project 1 index files if present
    script_dir = Path(__file__).resolve().parent
    p1_dir = script_dir.parent / "part1" / "results" / "sentiment"
    val_idx_file = p1_dir / "validation_test_indices.npy"
    test_idx_file = p1_dir / "new_test_indices.npy"
    if val_idx_file.exists():
        saved_val = np.load(val_idx_file)
        assert np.array_equal(saved_val, df_val.index.to_numpy()), "Validation indices mismatch!"
        print(f"Verified exact bit-for-bit match with {val_idx_file}")
    if test_idx_file.exists():
        saved_test = np.load(test_idx_file)
        assert np.array_equal(np.sort(saved_test), df_test_full.index.to_numpy()), (
            "new_test indices mismatch!"
        )
        print(f"Verified exact bit-for-bit match with {test_idx_file}")

    # HTML-only cleaning + word counts
    for frame in (df_train, df_val, df_test_full):
        frame["text_clean"] = frame["text"].map(strip_html_only)
        frame["word_count"] = frame["text_clean"].str.split().str.len()

    # Word-count quartile edges derived from full new_test (also added to val/test_4k)
    val_q = pd.qcut(df_val["word_count"], q=4, labels=QUARTILE_LABELS)
    df_val["wc_quartile"] = val_q.astype(str)

    test_q, q_edges = pd.qcut(
        df_test_full["word_count"], q=4, labels=QUARTILE_LABELS, retbins=True
    )
    df_test_full["wc_quartile"] = test_q.astype(str)

    # Build or reload the deterministic 4,000-review stratified test subsample
    test_4k_idx_path = out_dir / "test_4k_indices.npy"
    if test_4k_idx_path.exists():
        test_4k_indices = np.load(test_4k_idx_path)
        assert len(test_4k_indices) == N_TEST_4K, (
            f"Expected {N_TEST_4K} indices in {test_4k_idx_path}, got {len(test_4k_indices)}"
        )
        assert set(test_4k_indices).issubset(set(df_test_full.index)), (
            "Saved test_4k_indices overlap with validation set!"
        )
        df_test_4k = df_test_full.loc[test_4k_indices].copy()
        print(f"Loaded existing 4k test indices from {test_4k_idx_path}")
    else:
        # Proportional stratification jointly on (label x wc_quartile) summing to exactly 4,000
        groups = list(df_test_full.groupby(["label", "wc_quartile"], sort=True))
        exact_alloc = [len(g) * N_TEST_4K / len(df_test_full) for _, g in groups]
        floor_alloc = [int(math.floor(x)) for x in exact_alloc]
        remainder = N_TEST_4K - sum(floor_alloc)
        frac_order = np.argsort([-(x - f) for x, f in zip(exact_alloc, floor_alloc)])
        for idx in frac_order[:remainder]:
            floor_alloc[idx] += 1

        parts = []
        for (key, grp), k in zip(groups, floor_alloc):
            parts.append(grp.sample(n=k, random_state=TEST_4K_SEED))
        df_test_4k = pd.concat(parts).sort_index().copy()
        assert len(df_test_4k) == N_TEST_4K
        assert set(df_test_4k.index).isdisjoint(set(df_val.index)), (
            "Leakage detected between df_val and df_test_4k!"
        )
        np.save(test_4k_idx_path, df_test_4k.index.to_numpy())
        print(f"Created and saved stratified 4k test indices to {test_4k_idx_path}")

    print(
        f"Loaded splits | train: {len(df_train):,} | val: {len(df_val):,} | "
        f"new_test_full: {len(df_test_full):,} | test_4k: {len(df_test_4k):,}"
    )
    return df_train, df_val, df_test_full, df_test_4k


def save_split_representativeness(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test_full: pd.DataFrame,
    df_test_4k: pd.DataFrame,
    out_dir: Path,
) -> dict:
    rows = []
    for name, frame in [
        ("Train (24,904)", df_train),
        ("Val (2,000)", df_val),
        ("New Test Full (22,678)", df_test_full),
        ("Test 4k Subsample (4,000)", df_test_4k),
    ]:
        wc = frame["word_count"]
        rows.append(
            {
                "Split": name,
                "N": int(len(frame)),
                "% Positive": round(float((frame["label"] == 1).mean() * 100), 2),
                "Mean Words": round(float(wc.mean()), 1),
                "Median Words": round(float(wc.median()), 1),
                "Q25": round(float(wc.quantile(0.25)), 1),
                "Q75": round(float(wc.quantile(0.75)), 1),
                "Q95": round(float(wc.quantile(0.95)), 1),
                "Max Words": int(wc.max()),
            }
        )

    rep_df = pd.DataFrame(rows)
    print("\n=== Split Representativeness Check ===")
    print(rep_df.to_string(index=False))

    ks_val_train = ks_2samp(df_val["word_count"], df_train["word_count"])
    ks_val_test = ks_2samp(df_val["word_count"], df_test_full["word_count"])
    ks_4k_test = ks_2samp(df_test_4k["word_count"], df_test_full["word_count"])
    ks_4k_train = ks_2samp(df_test_4k["word_count"], df_train["word_count"])

    ks_summary = {
        "val_vs_train": {"stat": float(ks_val_train.statistic), "p": float(ks_val_train.pvalue)},
        "val_vs_new_test": {"stat": float(ks_val_test.statistic), "p": float(ks_val_test.pvalue)},
        "test4k_vs_new_test": {"stat": float(ks_4k_test.statistic), "p": float(ks_4k_test.pvalue)},
        "test4k_vs_train": {"stat": float(ks_4k_train.statistic), "p": float(ks_4k_train.pvalue)},
    }
    for k, v in ks_summary.items():
        print(f"KS test ({k:20s}): stat={v['stat']:.4f}, p={v['p']:.4f}")

    # Plot word-count distributions for all 4 splits
    plot_path = out_dir / "split_representativeness.png"
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    bins = np.linspace(0, 1000, 45)
    ax.hist(
        df_train["word_count"].clip(upper=1000),
        bins=bins,
        density=True,
        histtype="step",
        lw=1.5,
        label="Train (24.9k)",
    )
    ax.hist(
        df_test_full["word_count"].clip(upper=1000),
        bins=bins,
        density=True,
        histtype="step",
        lw=1.5,
        label="New Test Full (22.7k)",
    )
    ax.hist(
        df_val["word_count"].clip(upper=1000),
        bins=bins,
        density=True,
        histtype="step",
        lw=1.9,
        linestyle="--",
        label="Val (2.0k)",
    )
    ax.hist(
        df_test_4k["word_count"].clip(upper=1000),
        bins=bins,
        density=True,
        histtype="step",
        lw=1.9,
        linestyle=":",
        label="Test Subsample (4.0k)",
    )
    ax.set_xlabel("Review word count (clipped at 1000)")
    ax.set_ylabel("Density")
    ax.set_title("IMDB Word-Count Distribution Across All Project 3 Splits")
    ax.legend()
    plt.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    rep_payload = {"table": rows, "ks_tests": ks_summary, "plot_path": str(plot_path)}
    (out_dir / "split_representativeness.json").write_text(json.dumps(rep_payload, indent=2))
    rep_df.to_csv(out_dir / "split_representativeness.csv", index=False)
    print(f"Saved representativeness stats & plot to {out_dir}")
    return rep_payload


def select_training_demos(df_train: pd.DataFrame, out_dir: Path) -> dict:
    """Sample fixed, typical medium-length (80–150 word) train demos for Set A and Set B."""
    med_train = df_train[(df_train["word_count"] >= 80) & (df_train["word_count"] <= 150)]
    pos_pool = med_train[med_train["label"] == 1].sample(n=2, random_state=42)
    neg_pool = med_train[med_train["label"] == 0].sample(n=2, random_state=42)

    set_a_pos = pos_pool.iloc[0]
    set_b_pos = pos_pool.iloc[1]
    set_a_neg = neg_pool.iloc[0]
    set_b_neg = neg_pool.iloc[1]

    def _entry(row, lbl_str: str) -> dict:
        return {
            "train_index": int(row.name),
            "label": int(row["label"]),
            "label_str": lbl_str,
            "word_count": int(row["word_count"]),
            "text_clean": str(row["text_clean"]),
        }

    demos_catalog = {
        "setA_pos": _entry(set_a_pos, "Positive"),
        "setA_neg": _entry(set_a_neg, "Negative"),
        "setB_pos": _entry(set_b_pos, "Positive"),
        "setB_neg": _entry(set_b_neg, "Negative"),
    }
    (out_dir / "fewshot_demos.json").write_text(json.dumps(demos_catalog, indent=2))
    print("\n=== Selected Training Demonstrations (strictly from df_train) ===")
    for k, d in demos_catalog.items():
        print(
            f"  {k:10s} | train_idx={d['train_index']:5d} | {d['word_count']:3d} words | "
            f"{d['text_clean'][:95]}..."
        )
    return demos_catalog


# ---------------------------------------------------------------------------
# 2. Conversation builder, strict parser & metrics
# ---------------------------------------------------------------------------


def build_messages(review: str, system_prompt: str, demos: list[dict] | None = None):
    messages = [{"role": "system", "content": system_prompt}]
    if demos:
        for d in demos:
            messages.append({"role": "user", "content": f"Movie review:\n{d['text_clean']}"})
            messages.append({"role": "assistant", "content": d["label_str"]})
    messages.append({"role": "user", "content": f"Movie review:\n{review}"})
    return messages


def parse_output(raw_text: str) -> dict:
    stripped = raw_text.strip()
    lower = stripped.lower()
    has_think = ("<think>" in lower) or ("</think>" in lower)
    is_chatty = len(stripped.split()) > 1

    if lower in LABEL_MAP:
        return {
            "pred": LABEL_MAP[lower],
            "parse_mode": "strict_exact",
            "strict_exact": True,
            "is_chatty": False,
            "has_think": has_think,
        }

    cleaned_word = re.sub(r"[^a-z]", "", lower)
    if (not is_chatty) and cleaned_word in LABEL_MAP:
        return {
            "pred": LABEL_MAP[cleaned_word],
            "parse_mode": "punct_exact",
            "strict_exact": False,
            "is_chatty": False,
            "has_think": has_think,
        }

    m = re.search(r"\b(positive|negative)\b", lower)
    if m:
        matches = set(re.findall(r"\b(positive|negative)\b", lower))
        if len(matches) == 1:
            return {
                "pred": LABEL_MAP[m.group(1)],
                "parse_mode": "fallback_regex",
                "strict_exact": False,
                "is_chatty": is_chatty,
                "has_think": has_think,
            }

    return {
        "pred": -1,
        "parse_mode": "invalid",
        "strict_exact": False,
        "is_chatty": is_chatty,
        "has_think": has_think,
    }


def run_parser_unit_tests() -> None:
    cases = [
        ("Positive", 1, "strict_exact", True, False),
        (" Negative\n", 0, "strict_exact", True, False),
        ("Positive.", 1, "punct_exact", False, False),
        ("Yes for sure! This class is positive", 1, "fallback_regex", False, False),
        ("<think>hmm</think> Positive", 1, "fallback_regex", False, True),
        ("Not positive, actually negative", -1, "invalid", False, False),
    ]
    for sample, exp_pred, exp_mode, exp_exact, exp_think in cases:
        res = parse_output(sample)
        assert res["pred"] == exp_pred
        assert res["parse_mode"] == exp_mode
        assert res["strict_exact"] == exp_exact
        assert res["has_think"] == exp_think
    print("Parser unit tests passed (6/6).")


def get_device_vram_used_gb() -> float | None:
    """Measure real GPU VRAM used across all processes (including vLLM EngineCore child)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first_line = out.splitlines()[0].strip()
        return round(float(first_line) / 1024.0, 2)
    except Exception:
        try:
            import torch

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info()
                return round((total_b - free_b) / (1024**3), 2)
        except Exception:
            pass
    return None


def compute_run_metrics(
    df_eval: pd.DataFrame,
    raw_texts: list[str],
    out_tok_lens: list[int],
    prompt_tok_lens: list[int],
    elapsed: float,
    peak_vram_gb: float | None,
) -> tuple[dict, dict]:
    gold = [int(x) for x in df_eval["label"].tolist()]
    indices = [int(x) for x in df_eval.index.tolist()]
    word_counts = [int(x) for x in df_eval["word_count"].tolist()]
    quartiles = [str(x) for x in df_eval["wc_quartile"].tolist()]

    parsed = [parse_output(t) for t in raw_texts]
    preds = [p["pred"] for p in parsed]
    parse_modes = [p["parse_mode"] for p in parsed]
    strict_flags = [p["strict_exact"] for p in parsed]

    n = len(gold)
    correct = sum(p == y for p, y in zip(preds, gold))
    acc = correct / n
    acc_se = math.sqrt(acc * (1.0 - acc) / n)

    strict_n = sum(strict_flags)
    valid_n = sum(p != -1 for p in preds)
    invalid_n = sum(p == -1 for p in preds)
    chatty_n = sum(p["is_chatty"] for p in parsed)
    think_n = sum(p["has_think"] for p in parsed)
    pred_pos_n = sum(p == 1 for p in preds)
    gold_pos_n = sum(y == 1 for y in gold)

    tn = sum(y == 0 and p == 0 for y, p in zip(gold, preds))
    fp = sum(y == 0 and p == 1 for y, p in zip(gold, preds))
    fn = sum(y == 1 and p == 0 for y, p in zip(gold, preds))
    tp = sum(y == 1 and p == 1 for y, p in zip(gold, preds))
    inv0 = sum(y == 0 and p == -1 for y, p in zip(gold, preds))
    inv1 = sum(y == 1 and p == -1 for y, p in zip(gold, preds))

    # Error rate by review length quartile
    quartile_stats = {}
    for q in QUARTILE_LABELS:
        q_idxs = [i for i, ql in enumerate(quartiles) if ql == q]
        qn = len(q_idxs)
        q_corr = sum(preds[i] == gold[i] for i in q_idxs)
        q_inv = sum(preds[i] == -1 for i in q_idxs)
        quartile_stats[q] = {
            "n": qn,
            "accuracy": round(q_corr / qn, 6) if qn else 0.0,
            "error_rate": round(1.0 - (q_corr / qn), 6) if qn else 0.0,
            "invalid_count": q_inv,
        }

    metrics = {
        "n": n,
        "correct": correct,
        "accuracy": round(acc, 6),
        "accuracy_pct": round(acc * 100.0, 2),
        "accuracy_se_pct": round(acc_se * 100.0, 3),
        "strict_exact_pct": round(100.0 * strict_n / n, 2),
        "parsed_pct": round(100.0 * valid_n / n, 2),
        "invalid_count": invalid_n,
        "invalid_pct": round(100.0 * invalid_n / n, 2),
        "chatty_count": chatty_n,
        "think_leak_count": think_n,
        "pred_pos_pct": round(100.0 * pred_pos_n / n, 2),
        "gold_pos_pct": round(100.0 * gold_pos_n / n, 2),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "invalid_gold_0": inv0,
            "invalid_gold_1": inv1,
        },
        "avg_out_tokens": round(float(np.mean(out_tok_lens)), 3),
        "max_out_tokens": int(max(out_tok_lens)),
        "total_prompt_tokens": int(sum(prompt_tok_lens)),
        "total_output_tokens": int(sum(out_tok_lens)),
        "wall_time_sec": round(elapsed, 3),
        "reviews_per_sec": round(n / max(elapsed, 1e-6), 2),
        "peak_vram_gb": peak_vram_gb,
        "by_length_quartile": quartile_stats,
    }

    predictions = {
        "indices": indices,
        "gold": gold,
        "pred": preds,
        "raw_text": raw_texts,
        "parse_mode": parse_modes,
        "strict_exact": strict_flags,
        "out_tokens": out_tok_lens,
        "word_count": word_counts,
        "wc_quartile": quartiles,
    }
    return metrics, predictions


def compute_multi_seed_stats(runs: list[dict]) -> dict:
    """Aggregate mean ± std accuracy, invalid rate, and seed flip rate across seeds."""
    accs = [r["metrics"]["accuracy_pct"] for r in runs]
    invs = [r["metrics"]["invalid_pct"] for r in runs]
    pred_pos = [r["metrics"]["pred_pos_pct"] for r in runs]
    speeds = [r["metrics"]["reviews_per_sec"] for r in runs]

    pred_matrix = np.array([r["predictions"]["pred"] for r in runs])  # (S, N)
    if len(runs) > 1:
        # Fraction of reviews where not all seeds agree on the same prediction
        disagree = np.any(pred_matrix != pred_matrix[0:1, :], axis=0)
        flip_rate_pct = round(float(disagree.mean() * 100.0), 3)
        # Pairwise average disagreement across seed pairs
        pair_flips = []
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                pair_flips.append(float((pred_matrix[i] != pred_matrix[j]).mean() * 100.0))
        pairwise_flip_pct = round(float(np.mean(pair_flips)), 3)
    else:
        flip_rate_pct = 0.0
        pairwise_flip_pct = 0.0

    return {
        "n_seeds": len(runs),
        "acc_mean_pct": round(float(np.mean(accs)), 2),
        "acc_std_pct": round(float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0, 3),
        "acc_per_seed_pct": accs,
        "invalid_mean_pct": round(float(np.mean(invs)), 3),
        "pred_pos_mean_pct": round(float(np.mean(pred_pos)), 2),
        "seed_any_flip_pct": flip_rate_pct,
        "seed_pairwise_flip_pct": pairwise_flip_pct,
        "mean_rev_per_sec": round(float(np.mean(speeds)), 2),
    }


def compute_mcnemar(run_a: dict, run_b: dict, label_a: str, label_b: str) -> dict:
    """Compute exact McNemar's test and prediction agreement between two runs on identical split."""
    idx_a = run_a["predictions"]["indices"]
    idx_b = run_b["predictions"]["indices"]
    assert idx_a == idx_b, "Cannot compute McNemar's test on different index orders!"

    gold = np.array(run_a["predictions"]["gold"])
    pa = np.array(run_a["predictions"]["pred"])
    pb = np.array(run_b["predictions"]["pred"])

    ca = pa == gold
    cb = pb == gold

    both_correct = int(np.sum(ca & cb))
    both_wrong = int(np.sum((~ca) & (~cb)))
    a_only = int(np.sum(ca & (~cb)))  # n10: A right, B wrong
    b_only = int(np.sum((~ca) & cb))  # n01: A wrong, B right
    discordant = a_only + b_only
    agreement_pct = round(float((pa == pb).mean() * 100.0), 2)

    if discordant > 0:
        exact_p = float(binomtest(min(a_only, b_only), n=discordant, p=0.5).pvalue)
        chi2_stat = ((abs(a_only - b_only) - 1.0) ** 2) / discordant
        chi2_p = float(chi2.sf(chi2_stat, df=1))
    else:
        exact_p = 1.0
        chi2_stat = 0.0
        chi2_p = 1.0

    return {
        "model_a": label_a,
        "model_b": label_b,
        "n": int(len(gold)),
        "acc_a_pct": run_a["metrics"]["accuracy_pct"],
        "acc_b_pct": run_b["metrics"]["accuracy_pct"],
        "diff_a_minus_b_pp": round(
            run_a["metrics"]["accuracy_pct"] - run_b["metrics"]["accuracy_pct"], 2
        ),
        "prediction_agreement_pct": agreement_pct,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "a_correct_b_wrong": a_only,
        "a_wrong_b_correct": b_only,
        "mcnemar_exact_p": round(exact_p, 6),
        "mcnemar_chi2_cc": round(float(chi2_stat), 4),
        "mcnemar_chi2_p": round(chi2_p, 6),
    }


# ---------------------------------------------------------------------------
# 3. vLLM loader, warmup, cached runner & unloader
# ---------------------------------------------------------------------------


def load_vllm_model(
    model_id: str,
    dtype: str,
    max_model_len: int = 8192,
    gpu_mem_util: float = 0.85,
    text_only: bool = False,
):
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    kwargs = dict(
        model=model_id,
        dtype=dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )
    if text_only:
        sig = inspect.signature(LLM.__init__)
        if "language_model_only" in sig.parameters:
            kwargs["language_model_only"] = True
        else:
            kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    llm = LLM(**kwargs)
    load_sec = round(time.perf_counter() - t0, 2)

    # Warmup BOTH greedy and stochastic (top_p + top_k) kernels so JIT compile
    # does not distort timing on the first stochastic config.
    warmup_msgs = [build_messages("Great movie, I loved every minute!", PROMPTS["P1_minimal"])]
    for sp in [
        SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS),
        SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=MAX_NEW_TOKENS, seed=0),
        SamplingParams(temperature=1.0, top_p=0.95, max_tokens=MAX_NEW_TOKENS, seed=0),
    ]:
        _ = llm.chat(
            messages=warmup_msgs,
            sampling_params=sp,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )

    vram_after_load = get_device_vram_used_gb()
    print(
        f"Loaded & warmed up {model_id} in {load_sec:.1f}s | Device VRAM used: {vram_after_load} GB"
    )
    return llm, load_sec, vram_after_load


def unload_vllm_model(llm) -> None:
    import torch

    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception as exc:
        print(f"(Note: engine_core shutdown skipped: {exc})")
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
    except Exception:
        pass
    del llm
    gc.collect()
    time.sleep(2)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        free_gb, total_gb = torch.cuda.mem_get_info()
        print(f"GPU unloaded | Free VRAM: {free_gb / 1e9:.1f} / {total_gb / 1e9:.1f} GB")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def execute_or_load_run(
    *,
    llm,
    run_id: str,
    stage: str,
    model_id: str,
    model_short: str,
    split_name: str,
    df_eval: pd.DataFrame,
    prompt_id: str,
    shot_name: str,
    demos: list[dict] | None,
    sampling_cfg: dict,
    seed: int | None,
    runs_dir: Path,
    gpu_name: str,
    model_load_time_sec: float,
    force: bool = False,
) -> dict:
    run_path = runs_dir / f"{run_id}.json"
    if run_path.exists() and not force:
        cached = json.loads(run_path.read_text())
        if cached.get("metrics", {}).get("n") == len(df_eval):
            m = cached["metrics"]
            print(
                f"  [CACHED] {run_id:45s} | acc={m['accuracy_pct']:5.2f}% | "
                f"inv={m['invalid_pct']:4.2f}% | pos={m['pred_pos_pct']:5.2f}%"
            )
            return cached

    from vllm import SamplingParams

    sp_kwargs = dict(
        temperature=float(sampling_cfg["temperature"]),
        top_p=float(sampling_cfg.get("top_p", 1.0)),
        top_k=int(sampling_cfg.get("top_k", -1)),
        max_tokens=MAX_NEW_TOKENS,
    )
    if seed is not None and sp_kwargs["temperature"] > 0.0:
        sp_kwargs["seed"] = int(seed)
    sp = SamplingParams(**sp_kwargs)

    system_prompt = PROMPTS[prompt_id]
    conversations = [
        build_messages(review, system_prompt, demos=demos)
        for review in df_eval["text_clean"].tolist()
    ]

    vram_before = get_device_vram_used_gb()
    t0 = time.perf_counter()
    outputs = llm.chat(
        messages=conversations,
        sampling_params=sp,
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=False,
    )
    elapsed = time.perf_counter() - t0
    vram_after = get_device_vram_used_gb()
    peak_vram = max(
        [v for v in (vram_before, vram_after) if v is not None], default=None
    )

    raw_texts = [out.outputs[0].text for out in outputs]
    out_tok_lens = [len(out.outputs[0].token_ids) for out in outputs]
    prompt_tok_lens = [len(out.prompt_token_ids) for out in outputs]

    metrics, predictions = compute_run_metrics(
        df_eval=df_eval,
        raw_texts=raw_texts,
        out_tok_lens=out_tok_lens,
        prompt_tok_lens=prompt_tok_lens,
        elapsed=elapsed,
        peak_vram_gb=peak_vram,
    )

    payload = {
        "run_id": run_id,
        "stage": stage,
        "model_id": model_id,
        "model_short": model_short,
        "split": split_name,
        "prompt_id": prompt_id,
        "prompt_text": system_prompt,
        "shot_name": shot_name,
        "demo_train_indices": [d["train_index"] for d in demos] if demos else [],
        "demo_labels": [d["label_str"] for d in demos] if demos else [],
        "sampling": sp_kwargs,
        "seed": seed,
        "enable_thinking": False,
        "gpu_name": gpu_name,
        "model_load_time_sec": model_load_time_sec,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "predictions": predictions,
    }
    _atomic_write_json(run_path, payload)

    print(
        f"  [RUN]    {run_id:45s} | acc={metrics['accuracy_pct']:5.2f}% ± {metrics['accuracy_se_pct']:.2f}% | "
        f"exact={metrics['strict_exact_pct']:5.1f}% | inv={metrics['invalid_pct']:4.2f}% | "
        f"pos={metrics['pred_pos_pct']:5.2f}% | {metrics['reviews_per_sec']:5.1f} rev/s ({elapsed:5.1f}s)"
    )
    return payload


# ---------------------------------------------------------------------------
# 4. Selection rules (from NOTES.md)
# ---------------------------------------------------------------------------


def select_winning_prompt(run_p1: dict, run_p3: dict) -> tuple[str, dict]:
    acc1 = run_p1["metrics"]["accuracy"]
    acc3 = run_p3["metrics"]["accuracy"]
    inv1 = run_p1["metrics"]["invalid_pct"]
    inv3 = run_p3["metrics"]["invalid_pct"]

    if acc3 > acc1 and inv3 <= inv1 + 1.0:
        winner = "P3_criteria"
        reason = f"P3_criteria ({acc3*100:.2f}%) > P1_minimal ({acc1*100:.2f}%)"
    elif acc1 > acc3:
        winner = "P1_minimal"
        reason = f"P1_minimal ({acc1*100:.2f}%) > P3_criteria ({acc3*100:.2f}%)"
    else:
        winner = "P1_minimal"
        reason = f"Tie ({acc1*100:.2f}% vs {acc3*100:.2f}%) -> simpler P1_minimal selected"

    return winner, {
        "winning_prompt": winner,
        "reason": reason,
        "P1_minimal_acc_pct": run_p1["metrics"]["accuracy_pct"],
        "P3_criteria_acc_pct": run_p3["metrics"]["accuracy_pct"],
    }


def select_winning_shot(shot_runs: dict[str, dict]) -> tuple[str, dict]:
    """Compare 0-shot and balanced 2-shot setups (1-shot runs are class-bias diagnostics)."""
    candidates = ["0shot", "2shot_setA_pos_neg", "2shot_setA_neg_pos", "2shot_setB_pos_neg"]
    best_name = max(
        candidates,
        key=lambda k: (
            shot_runs[k]["metrics"]["accuracy"],
            -shot_runs[k]["metrics"]["invalid_pct"],
            -abs(
                shot_runs[k]["metrics"]["pred_pos_pct"]
                - shot_runs[k]["metrics"]["gold_pos_pct"]
            ),
        ),
    )
    best_acc = shot_runs[best_name]["metrics"]["accuracy"]
    zero_acc = shot_runs["0shot"]["metrics"]["accuracy"]

    # Prefer simpler 0-shot if within tie margin (0.15pp)
    if best_name != "0shot" and (best_acc - zero_acc) < SHOT_TIE_MARGIN:
        chosen = "0shot"
        reason = (
            f"Best 2-shot ({best_name}: {best_acc*100:.2f}%) is within {SHOT_TIE_MARGIN*100:.2f}pp "
            f"of simpler 0-shot ({zero_acc*100:.2f}%) -> selected 0shot"
        )
    else:
        chosen = best_name
        reason = (
            f"{chosen} achieved highest balanced accuracy ({shot_runs[chosen]['metrics']['accuracy_pct']:.2f}%) "
            f"with pred_pos={shot_runs[chosen]['metrics']['pred_pos_pct']:.2f}%"
        )

    # Order & example sensitivity diagnostics
    p_pn = np.array(shot_runs["2shot_setA_pos_neg"]["predictions"]["pred"])
    p_np = np.array(shot_runs["2shot_setA_neg_pos"]["predictions"]["pred"])
    p_sb = np.array(shot_runs["2shot_setB_pos_neg"]["predictions"]["pred"])
    order_flip_pct = round(float((p_pn != p_np).mean() * 100.0), 2)
    example_flip_pct = round(float((p_pn != p_sb).mean() * 100.0), 2)

    return chosen, {
        "winning_shot": chosen,
        "reason": reason,
        "order_sensitivity_flip_pct": order_flip_pct,
        "example_choice_flip_pct": example_flip_pct,
        "1shot_pos_pred_pos_pct": shot_runs["1shot_pos"]["metrics"]["pred_pos_pct"],
        "1shot_neg_pred_pos_pct": shot_runs["1shot_neg"]["metrics"]["pred_pos_pct"],
    }


def select_winning_sampling(greedy_run: dict, stochastic_groups: dict[str, list[dict]]) -> tuple[str, dict, dict]:
    greedy_acc = greedy_run["metrics"]["accuracy"]
    best_name = "greedy_T0"
    best_cfg = {"name": "greedy_T0", "temperature": 0.0, "top_p": 1.0, "top_k": -1}
    best_mean_acc = greedy_acc
    best_group_stats = compute_multi_seed_stats([greedy_run])

    all_stats = {"greedy_T0": best_group_stats}
    for name, (cfg, runs) in stochastic_groups.items():
        st = compute_multi_seed_stats(runs)
        all_stats[name] = st
        mean_acc = st["acc_mean_pct"] / 100.0
        if mean_acc > best_mean_acc:
            best_mean_acc = mean_acc
            best_name = name
            best_cfg = cfg
            best_group_stats = st

    gain = best_mean_acc - greedy_acc
    if best_name != "greedy_T0" and gain >= STOCHASTIC_GAIN_THRESHOLD:
        chosen_name = best_name
        chosen_cfg = best_cfg
        reason = (
            f"{best_name} ({best_mean_acc*100:.2f}% ± {best_group_stats['acc_std_pct']:.2f}%) "
            f"beat greedy ({greedy_acc*100:.2f}%) by +{gain*100:.2f}pp (>= {STOCHASTIC_GAIN_THRESHOLD*100:.2f}pp)"
        )
    else:
        chosen_name = "greedy_T0"
        chosen_cfg = {"name": "greedy_T0", "temperature": 0.0, "top_p": 1.0, "top_k": -1}
        reason = (
            f"Best stochastic ({best_name}: {best_mean_acc*100:.2f}%) did not exceed greedy "
            f"({greedy_acc*100:.2f}%) by >= {STOCHASTIC_GAIN_THRESHOLD*100:.2f}pp -> keeping deterministic greedy T=0.0"
        )

    return chosen_name, chosen_cfg, {
        "winning_sampling": chosen_name,
        "winning_sampling_cfg": chosen_cfg,
        "reason": reason,
        "all_configs": all_stats,
    }


# ---------------------------------------------------------------------------
# 5. Main experiment pipeline
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project 3 — Full Task 1 Runner")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify splits, 4k test stratification, demos, parser, and print full execution plan (no GPU).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if a run JSON already exists in results/task1/runs/.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=8192,
        help="vLLM max_model_len (default: 8192).",
    )
    parser.add_argument(
        "--gpu-mem-util",
        type=float,
        default=0.85,
        help="vLLM gpu_memory_utilization (default: 0.85).",
    )
    parser.add_argument(
        "--local-imdb-dir",
        type=str,
        default=None,
        help="Optional local folder with mteb/imdb parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results" / "task1"),
        help="Output directory for Task 1 artifacts (default: part3/results/task1).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    t_start_all = time.perf_counter()

    # Section 0: Data, splits, representativeness, training demos & parser checks
    df_train, df_val, df_test_full, df_test_4k = load_imdb_splits(
        out_dir=out_dir, local_imdb_dir=args.local_imdb_dir
    )
    rep_info = save_split_representativeness(
        df_train, df_val, df_test_full, df_test_4k, out_dir=out_dir
    )
    demos_catalog = select_training_demos(df_train, out_dir=out_dir)
    run_parser_unit_tests()

    shot_demo_map: dict[str, list[dict] | None] = {
        "0shot": None,
        "1shot_pos": [demos_catalog["setA_pos"]],
        "1shot_neg": [demos_catalog["setA_neg"]],
        "2shot_setA_pos_neg": [demos_catalog["setA_pos"], demos_catalog["setA_neg"]],
        "2shot_setA_neg_pos": [demos_catalog["setA_neg"], demos_catalog["setA_pos"]],
        "2shot_setB_pos_neg": [demos_catalog["setB_pos"], demos_catalog["setB_neg"]],
    }

    sampling_sweep_specs = [
        ("T0.3_p1.0_k-1", {"name": "T0.3_p1.0_k-1", "temperature": 0.3, "top_p": 1.0, "top_k": -1}),
        ("T0.7_p1.0_k-1", {"name": "T0.7_p1.0_k-1", "temperature": 0.7, "top_p": 1.0, "top_k": -1}),
        ("T0.7_p0.5_k-1", {"name": "T0.7_p0.5_k-1", "temperature": 0.7, "top_p": 0.5, "top_k": -1}),
        ("T0.7_p0.8_k-1", {"name": "T0.7_p0.8_k-1", "temperature": 0.7, "top_p": 0.8, "top_k": -1}),
        ("T0.7_p1.0_k2", {"name": "T0.7_p1.0_k2", "temperature": 0.7, "top_p": 1.0, "top_k": 2}),
        ("T0.7_p1.0_k20", {"name": "T0.7_p1.0_k20", "temperature": 0.7, "top_p": 1.0, "top_k": 20}),
        (
            "T0.7_p0.8_k20_qwen_preset",
            {"name": "T0.7_p0.8_k20_qwen_preset", "temperature": 0.7, "top_p": 0.8, "top_k": 20},
        ),
    ]
    ibm_preset_cfg = {
        "name": "T1.0_p0.95_k-1_ibm_preset",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": -1,
    }
    greedy_cfg = {"name": "greedy_T0", "temperature": 0.0, "top_p": 1.0, "top_k": -1}

    if args.dry_run:
        print("\n=== Execution Plan Summary (Dry Run) ===")
        print("  Phase A — Qwen/Qwen3.5-4B (loaded once):")
        print("    Step 1.3 (Prompts, 2k val):     2 runs  (P1_minimal, P3_criteria)")
        print("    Step 1.4 (Few-shot, 2k val):    5 new runs (+ 0-shot reused from Step 1.3)")
        print("    Step 1.5 (Sampling, 2k val):   21 new runs (7 configs x 3 seeds + greedy reused)")
        print("    Step 1.6B (Final test, 4k):     1 run (greedy) or 3 runs (if stochastic wins)")
        print("  Phase B — ibm-granite/granite-4.2-3b (loaded once):")
        print("    Step 1.6A (Val check, 2k val):  1 (or 3) Qwen-winning + 3 IBM preset runs")
        print("    Step 1.6B (Final test, 4k):     1 (or 3) Qwen-winning (+ 3 IBM preset if it wins val)")
        print(f"  Output directory: {out_dir}")
        print("\nDRY RUN PASSED! Ready to run on Snellius A100.")
        return

    # GPU check
    import torch
    import transformers
    import vllm

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Run via `sbatch run_task1.sh` on Snellius, "
            "or pass `--dry-run` for local CPU verification."
        )

    gpu_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    dtype = "bfloat16" if bf16_ok else "float16"
    print(
        f"\nGPU: {gpu_name} ({total_gb:.1f} GB) | PyTorch: {torch.__version__} | "
        f"vLLM: {vllm.__version__} | transformers: {transformers.__version__} | dtype: {dtype}"
    )

    # =========================================================================
    # PHASE A — Qwen/Qwen3.5-4B (Steps 1.3, 1.4, 1.5, and Qwen 4k Final Test)
    # =========================================================================
    print(f"\n==================== PHASE A: {QWEN_ID} ====================")
    llm_qwen, qwen_load_s, qwen_load_vram = load_vllm_model(
        QWEN_ID,
        dtype=dtype,
        max_model_len=args.max_model_len,
        gpu_mem_util=args.gpu_mem_util,
        text_only=True,
    )

    # --- Step 1.3: Prompt comparison (2 runs on 2k val) ---
    print("\n--- Step 1.3: Prompt Comparison (Qwen3.5-4B, 0-shot, greedy, 2k val) ---")
    run_p1 = execute_or_load_run(
        llm=llm_qwen,
        run_id="qwen_step1_P1_0shot_greedy",
        stage="step1_prompts",
        model_id=QWEN_ID,
        model_short="Qwen3.5-4B",
        split_name="val_2k",
        df_eval=df_val,
        prompt_id="P1_minimal",
        shot_name="0shot",
        demos=None,
        sampling_cfg=greedy_cfg,
        seed=None,
        runs_dir=runs_dir,
        gpu_name=gpu_name,
        model_load_time_sec=qwen_load_s,
        force=args.force,
    )
    run_p3 = execute_or_load_run(
        llm=llm_qwen,
        run_id="qwen_step1_P3_0shot_greedy",
        stage="step1_prompts",
        model_id=QWEN_ID,
        model_short="Qwen3.5-4B",
        split_name="val_2k",
        df_eval=df_val,
        prompt_id="P3_criteria",
        shot_name="0shot",
        demos=None,
        sampling_cfg=greedy_cfg,
        seed=None,
        runs_dir=runs_dir,
        gpu_name=gpu_name,
        model_load_time_sec=qwen_load_s,
        force=args.force,
    )
    winning_prompt, step1_decision = select_winning_prompt(run_p1, run_p3)
    print(f"Step 1.3 Decision: {step1_decision['reason']}")

    step1_df = pd.DataFrame(
        [
            {
                "prompt_id": r["prompt_id"],
                "accuracy_pct": r["metrics"]["accuracy_pct"],
                "accuracy_se_pct": r["metrics"]["accuracy_se_pct"],
                "strict_exact_pct": r["metrics"]["strict_exact_pct"],
                "invalid_pct": r["metrics"]["invalid_pct"],
                "pred_pos_pct": r["metrics"]["pred_pos_pct"],
                "wall_time_sec": r["metrics"]["wall_time_sec"],
                "reviews_per_sec": r["metrics"]["reviews_per_sec"],
            }
            for r in (run_p1, run_p3)
        ]
    )
    step1_df.to_csv(out_dir / "step1_prompts.csv", index=False)

    # --- Step 1.4: Few-shot study (0-shot reused + 5 new runs on 2k val) ---
    print(f"\n--- Step 1.4: Few-Shot Study (Qwen3.5-4B, {winning_prompt}, greedy, 2k val) ---")
    zero_shot_run = run_p1 if winning_prompt == "P1_minimal" else run_p3
    shot_runs: dict[str, dict] = {"0shot": zero_shot_run}
    for shot_name in [
        "1shot_pos",
        "1shot_neg",
        "2shot_setA_pos_neg",
        "2shot_setA_neg_pos",
        "2shot_setB_pos_neg",
    ]:
        shot_runs[shot_name] = execute_or_load_run(
            llm=llm_qwen,
            run_id=f"qwen_step2_{winning_prompt}_{shot_name}_greedy",
            stage="step2_fewshot",
            model_id=QWEN_ID,
            model_short="Qwen3.5-4B",
            split_name="val_2k",
            df_eval=df_val,
            prompt_id=winning_prompt,
            shot_name=shot_name,
            demos=shot_demo_map[shot_name],
            sampling_cfg=greedy_cfg,
            seed=None,
            runs_dir=runs_dir,
            gpu_name=gpu_name,
            model_load_time_sec=qwen_load_s,
            force=args.force,
        )

    winning_shot, step2_decision = select_winning_shot(shot_runs)
    winning_demos = shot_demo_map[winning_shot]
    print(f"Step 1.4 Decision: {step2_decision['reason']}")
    print(
        f"  Order flip (Pos,Neg vs Neg,Pos): {step2_decision['order_sensitivity_flip_pct']:.2f}% | "
        f"Example flip (Set A vs Set B): {step2_decision['example_choice_flip_pct']:.2f}%"
    )

    step2_df = pd.DataFrame(
        [
            {
                "shot_name": k,
                "accuracy_pct": r["metrics"]["accuracy_pct"],
                "accuracy_se_pct": r["metrics"]["accuracy_se_pct"],
                "strict_exact_pct": r["metrics"]["strict_exact_pct"],
                "invalid_pct": r["metrics"]["invalid_pct"],
                "pred_pos_pct": r["metrics"]["pred_pos_pct"],
                "wall_time_sec": r["metrics"]["wall_time_sec"],
                "reviews_per_sec": r["metrics"]["reviews_per_sec"],
            }
            for k, r in shot_runs.items()
        ]
    )
    step2_df.to_csv(out_dir / "step2_fewshot.csv", index=False)

    # --- Step 1.5: Sampling parameter sweep (21 new runs on 2k val) ---
    print(
        f"\n--- Step 1.5: Sampling Sweep (Qwen3.5-4B, {winning_prompt}, {winning_shot}, 2k val) ---"
    )
    greedy_baseline_run = shot_runs[winning_shot]
    stochastic_groups: dict[str, tuple[dict, list[dict]]] = {}
    for cfg_name, cfg in sampling_sweep_specs:
        seed_runs = []
        for s in STOCHASTIC_SEEDS:
            seed_runs.append(
                execute_or_load_run(
                    llm=llm_qwen,
                    run_id=f"qwen_step3_{winning_prompt}_{winning_shot}_{cfg_name}_seed{s}",
                    stage="step3_sampling",
                    model_id=QWEN_ID,
                    model_short="Qwen3.5-4B",
                    split_name="val_2k",
                    df_eval=df_val,
                    prompt_id=winning_prompt,
                    shot_name=winning_shot,
                    demos=winning_demos,
                    sampling_cfg=cfg,
                    seed=s,
                    runs_dir=runs_dir,
                    gpu_name=gpu_name,
                    model_load_time_sec=qwen_load_s,
                    force=args.force,
                )
            )
        stochastic_groups[cfg_name] = (cfg, seed_runs)

    winning_sampling_name, winning_sampling_cfg, step3_decision = select_winning_sampling(
        greedy_baseline_run, stochastic_groups
    )
    print(f"Step 1.5 Decision: {step3_decision['reason']}")

    step3_rows = []
    for cfg_name, st in step3_decision["all_configs"].items():
        step3_rows.append({"sampling_config": cfg_name, **st})
    step3_df = pd.DataFrame(step3_rows)
    step3_df.to_csv(out_dir / "step3_sampling.csv", index=False)
    print(step3_df[["sampling_config", "acc_mean_pct", "acc_std_pct", "seed_any_flip_pct", "invalid_mean_pct"]].to_string(index=False))

    # --- Step 1.6B (Qwen part): Final test evaluation on 4,000 stratified reviews ---
    print(
        f"\n--- Step 1.6B (Qwen): Final Test on 4,000 Reviews "
        f"({winning_prompt}, {winning_shot}, {winning_sampling_name}) ---"
    )
    qwen_test_seeds = [None] if winning_sampling_cfg["temperature"] == 0.0 else STOCHASTIC_SEEDS
    qwen_test_runs = []
    for s in qwen_test_seeds:
        suffix = "greedy" if s is None else f"seed{s}"
        qwen_test_runs.append(
            execute_or_load_run(
                llm=llm_qwen,
                run_id=f"qwen_step4_test4k_{winning_prompt}_{winning_shot}_{winning_sampling_name}_{suffix}",
                stage="step4_final_test",
                model_id=QWEN_ID,
                model_short="Qwen3.5-4B",
                split_name="test_4k",
                df_eval=df_test_4k,
                prompt_id=winning_prompt,
                shot_name=winning_shot,
                demos=winning_demos,
                sampling_cfg=winning_sampling_cfg,
                seed=s,
                runs_dir=runs_dir,
                gpu_name=gpu_name,
                model_load_time_sec=qwen_load_s,
                force=args.force,
            )
        )

    unload_vllm_model(llm_qwen)

    # =========================================================================
    # PHASE B — ibm-granite/granite-4.2-3b (Step 1.6A Val + Step 1.6B 4k Test)
    # =========================================================================
    print(f"\n==================== PHASE B: {GRANITE_ID} ====================")
    llm_granite, granite_load_s, granite_load_vram = load_vllm_model(
        GRANITE_ID,
        dtype=dtype,
        max_model_len=args.max_model_len,
        gpu_mem_util=args.gpu_mem_util,
        text_only=False,
    )

    # --- Step 1.6A: Granite validation check (2,000 val) ---
    print(
        f"\n--- Step 1.6A: Granite Val Check ({winning_prompt}, {winning_shot}, 2k val) ---"
    )
    granite_val_qwen_cfg_runs = []
    for s in qwen_test_seeds:
        suffix = "greedy" if s is None else f"seed{s}"
        granite_val_qwen_cfg_runs.append(
            execute_or_load_run(
                llm=llm_granite,
                run_id=f"granite_step4_val2k_{winning_prompt}_{winning_shot}_{winning_sampling_name}_{suffix}",
                stage="step4_granite_val",
                model_id=GRANITE_ID,
                model_short="Granite-4.2-3B",
                split_name="val_2k",
                df_eval=df_val,
                prompt_id=winning_prompt,
                shot_name=winning_shot,
                demos=winning_demos,
                sampling_cfg=winning_sampling_cfg,
                seed=s,
                runs_dir=runs_dir,
                gpu_name=gpu_name,
                model_load_time_sec=granite_load_s,
                force=args.force,
            )
        )

    granite_val_ibm_runs = []
    for s in STOCHASTIC_SEEDS:
        granite_val_ibm_runs.append(
            execute_or_load_run(
                llm=llm_granite,
                run_id=f"granite_step4_val2k_{winning_prompt}_{winning_shot}_{ibm_preset_cfg['name']}_seed{s}",
                stage="step4_granite_val",
                model_id=GRANITE_ID,
                model_short="Granite-4.2-3B",
                split_name="val_2k",
                df_eval=df_val,
                prompt_id=winning_prompt,
                shot_name=winning_shot,
                demos=winning_demos,
                sampling_cfg=ibm_preset_cfg,
                seed=s,
                runs_dir=runs_dir,
                gpu_name=gpu_name,
                model_load_time_sec=granite_load_s,
                force=args.force,
            )
        )

    granite_val_qwen_stats = compute_multi_seed_stats(granite_val_qwen_cfg_runs)
    granite_val_ibm_stats = compute_multi_seed_stats(granite_val_ibm_runs)
    ibm_preset_won_val = (
        granite_val_ibm_stats["acc_mean_pct"] > granite_val_qwen_stats["acc_mean_pct"]
    )
    print(
        f"Granite 2k Val | Qwen-cfg ({winning_sampling_name}): {granite_val_qwen_stats['acc_mean_pct']:.2f}% ± {granite_val_qwen_stats['acc_std_pct']:.2f}% | "
        f"IBM preset (T=1.0, p=0.95): {granite_val_ibm_stats['acc_mean_pct']:.2f}% ± {granite_val_ibm_stats['acc_std_pct']:.2f}% "
        f"-> IBM preset won val: {ibm_preset_won_val}"
    )

    step4_val_df = pd.DataFrame(
        [
            {"config": f"Granite ({winning_sampling_name})", **granite_val_qwen_stats},
            {"config": f"Granite ({ibm_preset_cfg['name']})", **granite_val_ibm_stats},
        ]
    )
    step4_val_df.to_csv(out_dir / "step4_granite_val.csv", index=False)

    # --- Step 1.6B (Granite part): Final test evaluation on 4,000 stratified reviews ---
    print(f"\n--- Step 1.6B (Granite): Final Test on 4,000 Reviews ---")
    granite_test_qwen_cfg_runs = []
    for s in qwen_test_seeds:
        suffix = "greedy" if s is None else f"seed{s}"
        granite_test_qwen_cfg_runs.append(
            execute_or_load_run(
                llm=llm_granite,
                run_id=f"granite_step4_test4k_{winning_prompt}_{winning_shot}_{winning_sampling_name}_{suffix}",
                stage="step4_final_test",
                model_id=GRANITE_ID,
                model_short="Granite-4.2-3B",
                split_name="test_4k",
                df_eval=df_test_4k,
                prompt_id=winning_prompt,
                shot_name=winning_shot,
                demos=winning_demos,
                sampling_cfg=winning_sampling_cfg,
                seed=s,
                runs_dir=runs_dir,
                gpu_name=gpu_name,
                model_load_time_sec=granite_load_s,
                force=args.force,
            )
        )

    granite_test_ibm_runs = []
    if ibm_preset_won_val:
        print("  IBM preset beat Qwen's sampling config on Granite val -> also running IBM preset on 4k test.")
        for s in STOCHASTIC_SEEDS:
            granite_test_ibm_runs.append(
                execute_or_load_run(
                    llm=llm_granite,
                    run_id=f"granite_step4_test4k_{winning_prompt}_{winning_shot}_{ibm_preset_cfg['name']}_seed{s}",
                    stage="step4_final_test",
                    model_id=GRANITE_ID,
                    model_short="Granite-4.2-3B",
                    split_name="test_4k",
                    df_eval=df_test_4k,
                    prompt_id=winning_prompt,
                    shot_name=winning_shot,
                    demos=winning_demos,
                    sampling_cfg=ibm_preset_cfg,
                    seed=s,
                    runs_dir=runs_dir,
                    gpu_name=gpu_name,
                    model_load_time_sec=granite_load_s,
                    force=args.force,
                )
            )

    unload_vllm_model(llm_granite)

    # =========================================================================
    # PHASE C — Final Head-to-Head Comparison, McNemar's Test & Summary JSON
    # =========================================================================
    print("\n==================== PHASE C: Final Summary & McNemar's Test ====================")
    qwen_primary_test = qwen_test_runs[0]
    granite_primary_test = granite_test_qwen_cfg_runs[0]

    mcnemar_res = compute_mcnemar(
        qwen_primary_test,
        granite_primary_test,
        label_a=f"Qwen3.5-4B ({winning_sampling_name})",
        label_b=f"Granite-4.2-3B ({winning_sampling_name})",
    )
    print(
        f"McNemar (4k test): Qwen={mcnemar_res['acc_a_pct']:.2f}% vs Granite={mcnemar_res['acc_b_pct']:.2f}% "
        f"(diff={mcnemar_res['diff_a_minus_b_pp']:+.2f}pp) | agreement={mcnemar_res['prediction_agreement_pct']:.2f}% | "
        f"Qwen-only={mcnemar_res['a_correct_b_wrong']}, Granite-only={mcnemar_res['a_wrong_b_correct']} | "
        f"exact p={mcnemar_res['mcnemar_exact_p']:.6f}"
    )

    final_rows = []
    for label, runs, load_s, load_vram in [
        (f"Qwen3.5-4B ({winning_sampling_name})", qwen_test_runs, qwen_load_s, qwen_load_vram),
        (
            f"Granite-4.2-3B ({winning_sampling_name})",
            granite_test_qwen_cfg_runs,
            granite_load_s,
            granite_load_vram,
        ),
    ]:
        st = compute_multi_seed_stats(runs)
        r0 = runs[0]["metrics"]
        final_rows.append(
            {
                "model_config": label,
                "n_seeds": st["n_seeds"],
                "acc_mean_pct": st["acc_mean_pct"],
                "acc_std_pct": st["acc_std_pct"],
                "acc_se_pct": r0["accuracy_se_pct"],
                "strict_exact_pct": r0["strict_exact_pct"],
                "invalid_pct": st["invalid_mean_pct"],
                "pred_pos_pct": st["pred_pos_mean_pct"],
                "wall_time_sec": r0["wall_time_sec"],
                "reviews_per_sec": st["mean_rev_per_sec"],
                "model_load_sec": load_s,
                "peak_vram_gb": r0["peak_vram_gb"] or load_vram,
            }
        )
    if granite_test_ibm_runs:
        st_ibm = compute_multi_seed_stats(granite_test_ibm_runs)
        r0 = granite_test_ibm_runs[0]["metrics"]
        final_rows.append(
            {
                "model_config": f"Granite-4.2-3B ({ibm_preset_cfg['name']})",
                "n_seeds": st_ibm["n_seeds"],
                "acc_mean_pct": st_ibm["acc_mean_pct"],
                "acc_std_pct": st_ibm["acc_std_pct"],
                "acc_se_pct": r0["accuracy_se_pct"],
                "strict_exact_pct": r0["strict_exact_pct"],
                "invalid_pct": st_ibm["invalid_mean_pct"],
                "pred_pos_pct": st_ibm["pred_pos_mean_pct"],
                "wall_time_sec": r0["wall_time_sec"],
                "reviews_per_sec": st_ibm["mean_rev_per_sec"],
                "model_load_sec": granite_load_s,
                "peak_vram_gb": r0["peak_vram_gb"] or granite_load_vram,
            }
        )

    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(out_dir / "step4_final_test_comparison.csv", index=False)
    print("\n=== Final 4,000-Review Test Comparison ===")
    print(final_df.to_string(index=False))

    total_elapsed = round(time.perf_counter() - t_start_all, 1)
    master_summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_time_sec": total_elapsed,
        "gpu_name": gpu_name,
        "dtype": dtype,
        "split_representativeness": rep_info,
        "step1_decision": step1_decision,
        "step2_decision": step2_decision,
        "step3_decision": step3_decision,
        "step4_granite_val": {
            "qwen_cfg_stats": granite_val_qwen_stats,
            "ibm_preset_stats": granite_val_ibm_stats,
            "ibm_preset_won_val": ibm_preset_won_val,
        },
        "step4_final_test_table": final_rows,
        "step4_mcnemar": mcnemar_res,
        "step4_test_quartiles": {
            "qwen": qwen_primary_test["metrics"]["by_length_quartile"],
            "granite": granite_primary_test["metrics"]["by_length_quartile"],
        },
        "step4_confusion_matrices": {
            "qwen": qwen_primary_test["metrics"]["confusion_matrix"],
            "granite": granite_primary_test["metrics"]["confusion_matrix"],
        },
    }
    _atomic_write_json(out_dir / "task1_master_summary.json", master_summary)
    print(f"\nALL TASK 1 EXPERIMENTS COMPLETE in {total_elapsed / 60:.1f} min!")
    print(f"Master summary saved to {out_dir / 'task1_master_summary.json'}")
    print(f"Per-review predictions saved in {runs_dir}/*.json")


if __name__ == "__main__":
    main()
