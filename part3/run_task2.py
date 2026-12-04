#!/usr/bin/env python3
"""Project 3 — Full Task 2 LoRA Fine-Tuning & Evaluation Pipeline (Snellius-ready).

Implements the complete Task 2 plan from `part3/NOTES.md` on `Qwen/Qwen3.5-4B` (BF16):
  - Stage 0 (`--stage smoke`, ~3-4 min GPU smoke test):
      Exercises every real GPU path before spending SBUs on the full sweep:
      base model load, language-model-only LoRA target check, worst-case longest-sequence
      validation loss (OOM test), 8 training steps, adapter save, 40-review HF eval
      (including Q4_long >1024-token reviews), adapter unload + reload, merge into $TMPDIR,
      and vLLM reload + parity check.
  - Stage 1 (`--stage ablation`):
      One-at-a-time LoRA hyperparameter ablation on a fixed balanced 2,000-review
      stratified subset of `df_train` (1 epoch = 63 steps @ eff_batch=32,
      train_max_seq_len=1024, assistant-only loss on sliced supervised logits).
      Evaluates every adapter 0-shot (`P1_minimal`, greedy T=0, `enable_thinking=False`,
      eval_max_seq_len=8192 matching Task 1) on the exact 2,000-review validation set.
      Runs 6 core configs (+ 1 automatic confirmation run if non-center winners combine),
      centered at `r=16, attn_mlp, lr=5e-5` (LR axis: `{1e-5, 5e-5, 2e-4}`).
  - Stage 2 & 3 (`--stage scale_and_test`):
      Scales ONLY the winning LoRA config 6x to 12,000 stratified training reviews
      (1 epoch = 375 steps), compares `2k (1 epoch)` vs `12k (1 epoch)` on 2k val,
      saves the permanent adapter to `results/task2/adapters/winner_lora/` (for Task 4),
      merges it temporarily into `$TMPDIR`, and evaluates ONCE on the exact 4,000-review
      held-out test set (`results/task1/test_4k_indices.npy`) at `eval_max_seq_len=8192`
      via vLLM (with consistent HF fallback) + exact McNemar's test vs Task 1.

Resumable with strict SHA-256 config fingerprinting (any setting change automatically
invalidates stale cached runs). Use `--dry-run` locally for CPU verification.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2


# ---------------------------------------------------------------------------
# Constants (aligned bit-for-bit with Task 1)
# ---------------------------------------------------------------------------

QWEN_ID = "Qwen/Qwen3.5-4B"
VAL_SEED = 0
N_VALIDATION = 2000
TRAIN_ABLATE_SEED = 42
N_TRAIN_ABLATE = 2000
TRAIN_SCALE_SEED = 42
N_TRAIN_SCALE = 12000
TEST_4K_SEED = 42
N_TEST_4K = 4000
MAX_NEW_TOKENS = 16

DEFAULT_TRAIN_MAX_SEQ_LEN = 1024
DEFAULT_EVAL_MAX_SEQ_LEN = 8192  # Matches Task 1 full-context evaluation policy
EFF_BATCH_SIZE = 32
DEFAULT_MICRO_BATCH = 8  # 8 x grad_accum 4 = 32 (smoke measured 10.5GB @ bsz=2 -> ~18-20GB @ bsz=8)
DEFAULT_VAL_LOSS_BATCH = 2  # Dedicated small batch size for loss eval (prevents OOM on long seqs)
DEFAULT_EVAL_BATCH = 32  # Automatically stepped down for long sequences (>512 / >1024 / >2048 tokens)
LORA_DROPOUT = 0.05
WARMUP_RATIO = 0.10  # 10% linear warmup (prevents early overconfident logit spikes)
WEIGHT_DECAY = 0.01
LOSS_IMPL_VERSION = "masked_supervised_logits_v2"

P1_MINIMAL = (
    "Classify the sentiment of the following movie review as Positive or Negative. "
    "Reply with exactly one word: Positive or Negative."
)

LABEL_MAP = {"negative": 0, "positive": 1}
ID_TO_LABEL = {0: "Negative", 1: "Positive"}
QUARTILE_LABELS = ["Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long"]


# ---------------------------------------------------------------------------
# 1. HTML-only cleaning, splits & stratified 4k training subset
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


def _stratified_subsample(df: pd.DataFrame, n_target: int, seed: int) -> pd.DataFrame:
    """Proportional joint stratification on (label x wc_quartile) summing to exactly n_target."""
    groups = list(df.groupby(["label", "wc_quartile"], sort=True))
    exact_alloc = [len(g) * n_target / len(df) for _, g in groups]
    floor_alloc = [int(math.floor(x)) for x in exact_alloc]
    remainder = n_target - sum(floor_alloc)
    frac_order = np.argsort([-(x - f) for x, f in zip(exact_alloc, floor_alloc)])
    for idx in frac_order[:remainder]:
        floor_alloc[idx] += 1

    parts = []
    for (_, grp), k in zip(groups, floor_alloc):
        parts.append(grp.sample(n=k, random_state=seed))
    return pd.concat(parts).sort_index().copy()


def load_all_splits(task1_dir: Path, task2_dir: Path, local_imdb_dir: str | None = None):
    splits = {
        "train": "data/train-00000-of-00001.parquet",
        "test": "data/test-00000-of-00001.parquet",
    }

    if local_imdb_dir:
        base = Path(local_imdb_dir)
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

    # Exact Project 1/2/3 splits
    df_val = df_test_orig.sample(n=N_VALIDATION, random_state=VAL_SEED).sort_index()
    df_test_full = df_test_orig.drop(index=df_val.index)

    script_dir = Path(__file__).resolve().parent
    p1_dir = script_dir.parent / "part1" / "results" / "sentiment"
    if (p1_dir / "validation_test_indices.npy").exists():
        saved_val = np.load(p1_dir / "validation_test_indices.npy")
        assert np.array_equal(saved_val, df_val.index.to_numpy()), "Val indices mismatch!"
        print(f"Verified exact match with {p1_dir / 'validation_test_indices.npy'}")
    if (p1_dir / "new_test_indices.npy").exists():
        saved_test = np.load(p1_dir / "new_test_indices.npy")
        assert np.array_equal(np.sort(saved_test), df_test_full.index.to_numpy()), (
            "new_test indices mismatch!"
        )
        print(f"Verified exact match with {p1_dir / 'new_test_indices.npy'}")

    for frame in (df_train, df_val, df_test_full):
        frame["text_clean"] = frame["text"].map(strip_html_only)
        frame["word_count"] = frame["text_clean"].str.split().str.len()

    df_train["wc_quartile"] = pd.qcut(df_train["word_count"], q=4, labels=QUARTILE_LABELS).astype(str)
    df_val["wc_quartile"] = pd.qcut(df_val["word_count"], q=4, labels=QUARTILE_LABELS).astype(str)
    df_test_full["wc_quartile"] = pd.qcut(
        df_test_full["word_count"], q=4, labels=QUARTILE_LABELS
    ).astype(str)

    # Reuse exact Task 1 4,000-review held-out test subsample
    test_4k_path = task1_dir / "test_4k_indices.npy"
    if test_4k_path.exists():
        test_4k_idx = np.load(test_4k_path)
        assert len(test_4k_idx) == N_TEST_4K
        assert set(test_4k_idx).issubset(set(df_test_full.index))
        df_test_4k = df_test_full.loc[test_4k_idx].copy()
        print(f"Loaded exact Task 1 4k test indices from {test_4k_path}")
    else:
        df_test_4k = _stratified_subsample(df_test_full, N_TEST_4K, TEST_4K_SEED)
        task1_dir.mkdir(parents=True, exist_ok=True)
        np.save(test_4k_path, df_test_4k.index.to_numpy())
        print(f"Created 4k test indices at {test_4k_path}")

    # Deterministic balanced 2,000-review stratified training subset for Stage 1 ablation
    train_2k_path = task2_dir / "train_2k_indices.npy"
    if train_2k_path.exists():
        train_2k_idx = np.load(train_2k_path)
        assert len(train_2k_idx) == N_TRAIN_ABLATE
        assert set(train_2k_idx).issubset(set(df_train.index))
        df_train_2k = df_train.loc[train_2k_idx].copy()
        print(f"Loaded existing 2k ablation train indices from {train_2k_path}")
    else:
        df_train_2k = _stratified_subsample(df_train, N_TRAIN_ABLATE, TRAIN_ABLATE_SEED)
        task2_dir.mkdir(parents=True, exist_ok=True)
        np.save(train_2k_path, df_train_2k.index.to_numpy())
        print(f"Created and saved 2k ablation train indices to {train_2k_path}")

    # Deterministic balanced 12,000-review stratified training subset for Stage 2 (6x scale-up)
    train_12k_path = task2_dir / "train_12k_indices.npy"
    if train_12k_path.exists():
        train_12k_idx = np.load(train_12k_path)
        assert len(train_12k_idx) == N_TRAIN_SCALE
        assert set(train_12k_idx).issubset(set(df_train.index))
        df_train_12k = df_train.loc[train_12k_idx].copy()
        print(f"Loaded existing 12k scale-up train indices from {train_12k_path}")
    else:
        df_train_12k = _stratified_subsample(df_train, N_TRAIN_SCALE, TRAIN_SCALE_SEED)
        task2_dir.mkdir(parents=True, exist_ok=True)
        np.save(train_12k_path, df_train_12k.index.to_numpy())
        print(f"Created and saved 12k scale-up train indices to {train_12k_path}")

    print(
        f"Splits ready | train_2k: {len(df_train_2k):,} ({(df_train_2k['label']==1).mean()*100:.2f}% pos) | "
        f"train_12k: {len(df_train_12k):,} ({(df_train_12k['label']==1).mean()*100:.2f}% pos) | "
        f"val_2k: {len(df_val):,} | test_4k: {len(df_test_4k):,}"
    )
    return df_train_2k, df_train_12k, df_val, df_test_4k


# ---------------------------------------------------------------------------
# 2. Parser, metrics, McNemar's test & config fingerprinting
# ---------------------------------------------------------------------------


def build_prompt_messages(review: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": P1_MINIMAL},
        {"role": "user", "content": f"Movie review:\n{review}"},
    ]


def compute_config_fingerprint(config_dict: dict) -> str:
    canonical = json.dumps(config_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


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


def compute_eval_metrics(
    df_eval: pd.DataFrame,
    raw_texts: list[str],
    out_tok_lens: list[int],
    elapsed: float,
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
        "eval_wall_time_sec": round(elapsed, 3),
        "eval_reviews_per_sec": round(n / max(elapsed, 1e-6), 2),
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


def compute_mcnemar(run_a: dict, run_b: dict, label_a: str, label_b: str) -> dict:
    idx_a = run_a["predictions"]["indices"]
    idx_b = run_b["predictions"]["indices"]
    assert idx_a == idx_b, "Cannot compute McNemar on mismatched indices!"
    gold = np.array(run_a["predictions"]["gold"])
    pa = np.array(run_a["predictions"]["pred"])
    pb = np.array(run_b["predictions"]["pred"])
    ca, cb = (pa == gold), (pb == gold)

    both_correct = int(np.sum(ca & cb))
    both_wrong = int(np.sum((~ca) & (~cb)))
    a_only = int(np.sum(ca & (~cb)))
    b_only = int(np.sum((~ca) & cb))
    discordant = a_only + b_only
    agreement_pct = round(float((pa == pb).mean() * 100.0), 2)

    if discordant > 0:
        exact_p = float(binomtest(min(a_only, b_only), n=discordant, p=0.5).pvalue)
        chi2_stat = ((abs(a_only - b_only) - 1.0) ** 2) / discordant
        chi2_p = float(chi2.sf(chi2_stat, df=1))
    else:
        exact_p, chi2_stat, chi2_p = 1.0, 0.0, 1.0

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


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def get_device_vram_used_gb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return round(float(out.splitlines()[0].strip()) / 1024.0, 2)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 3. Tokenization & memory-safe assistant-only loss
# ---------------------------------------------------------------------------


def build_tokenized_examples(
    df: pd.DataFrame,
    tokenizer,
    max_seq_len: int,
) -> list[dict]:
    """Build assistant-only masked examples: labels=-100 on prompt, real ids on label+<|im_end|>."""
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    end_tok_id = (
        im_end_id
        if (im_end_id is not None and im_end_id != tokenizer.unk_token_id)
        else tokenizer.eos_token_id
    )

    placeholder = "<<<REVIEW_SLOT>>>"
    template_str = tokenizer.apply_chat_template(
        build_prompt_messages(placeholder),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix_str, suffix_str = template_str.split(placeholder)
    prefix_ids = tokenizer(prefix_str, add_special_tokens=False)["input_ids"]
    suffix_ids = tokenizer(suffix_str, add_special_tokens=False)["input_ids"]

    label_tok_cache = {
        lbl_int: tokenizer(lbl_str, add_special_tokens=False)["input_ids"] + [end_tok_id]
        for lbl_int, lbl_str in ID_TO_LABEL.items()
    }
    max_ans_len = max(len(v) for v in label_tok_cache.values())
    max_review_toks = max_seq_len - len(prefix_ids) - len(suffix_ids) - max_ans_len
    assert max_review_toks > 128, f"max_seq_len={max_seq_len} too small for template!"

    examples: list[dict] = []
    truncated_count = 0
    for text, lbl in zip(df["text_clean"].tolist(), df["label"].tolist()):
        rev_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(rev_ids) > max_review_toks:
            head_n = int(max_review_toks * 0.7)
            tail_n = max_review_toks - head_n
            rev_ids = rev_ids[:head_n] + rev_ids[-tail_n:]
            truncated_count += 1

        prompt_ids = prefix_ids + rev_ids + suffix_ids
        ans_ids = label_tok_cache[int(lbl)]
        input_ids = prompt_ids + ans_ids
        labels = ([-100] * len(prompt_ids)) + ans_ids
        examples.append({"input_ids": input_ids, "labels": labels, "length": len(input_ids)})

    n_supervised = sum(1 for x in examples[0]["labels"] if x != -100)
    assert n_supervised == len(label_tok_cache[int(df["label"].iloc[0])]), (
        f"Assistant-only masking failed: expected {len(label_tok_cache[0])} supervised tokens, got {n_supervised}"
    )
    print(
        f"Tokenized {len(examples):,} examples (max_seq_len={max_seq_len}) | "
        f"head+tail truncated: {truncated_count} ({100*truncated_count/len(examples):.2f}%) | "
        f"supervised tokens/example: {n_supervised}"
    )
    return examples


def make_length_grouped_batches(
    examples: list[dict],
    batch_size: int,
    seed: int,
    mega_mult: int = 40,
) -> list[list[dict]]:
    rng = random.Random(seed)
    idxs = list(range(len(examples)))
    rng.shuffle(idxs)

    mega_size = batch_size * mega_mult
    batches: list[list[dict]] = []
    for start in range(0, len(idxs), mega_size):
        chunk = idxs[start : start + mega_size]
        chunk.sort(key=lambda i: examples[i]["length"], reverse=True)
        for b_start in range(0, len(chunk), batch_size):
            batches.append([examples[i] for i in chunk[b_start : b_start + batch_size]])
    rng.shuffle(batches)
    return batches


def collate_train_batch(batch: list[dict], pad_token_id: int, device):
    import torch

    max_len = max(len(x["input_ids"]) for x in batch)
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, x in enumerate(batch):
        L = len(x["input_ids"])
        input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(x["labels"], dtype=torch.long)

    return {
        "input_ids": input_ids.to(device, non_blocking=True),
        "attention_mask": attention_mask.to(device, non_blocking=True),
        "labels": labels.to(device, non_blocking=True),
    }


def compute_masked_assistant_loss(model, batch: dict):
    """Compute cross-entropy ONLY on supervised (non--100) token positions.

    Avoids HF's `ForCausalLMLoss` casting the full `(B, L, V)` logits tensor
    (e.g. 248k vocab x 1024 tokens) to FP32, slashing peak loss VRAM from >15 GiB
    to a few megabytes while producing mathematically identical gradients.
    """
    import torch.nn.functional as F

    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    )
    shift_logits = out.logits[:, :-1, :]
    shift_labels = batch["labels"][:, 1:]
    valid_mask = shift_labels != -100
    supervised_logits = shift_logits[valid_mask]
    supervised_labels = shift_labels[valid_mask]
    assert supervised_labels.numel() > 0, "Batch has zero supervised tokens!"
    return F.cross_entropy(supervised_logits.float(), supervised_labels)


# ---------------------------------------------------------------------------
# 4. Base model loader, LoRA target module resolution, train & eval
# ---------------------------------------------------------------------------


def load_hf_base_model(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = dict(
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, attn_implementation="sdpa", **load_kwargs
        )
    except ValueError:
        from transformers import AutoModelForImageTextToText

        print(f"AutoModelForCausalLM declined {model_id}; loading via AutoModelForImageTextToText.")
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, attn_implementation="sdpa", **load_kwargs
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    model.config.use_cache = False
    model.to("cuda")
    for p in model.parameters():
        p.requires_grad = False
    return model, tokenizer


def resolve_lora_target_modules(model, mode: str) -> tuple[str | list[str], dict]:
    """Target ONLY language-model linear layers (never vision encoder layers)."""
    if mode == "attn_only":
        suffixes = ("q_proj", "k_proj", "v_proj", "o_proj")
    elif mode == "attn_mlp":
        suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    else:
        raise ValueError(f"Unknown target_modules mode: {mode}")

    import torch.nn as nn

    matched_names = []
    has_language_model_prefix = False
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        low = name.lower()
        if "visual" in low or "vision" in low or "merger" in low:
            continue
        if "language_model" in low:
            has_language_model_prefix = True
        if name.split(".")[-1] in suffixes:
            matched_names.append(name)

    assert len(matched_names) > 0, f"No linear modules matched for mode={mode}!"
    suffix_counts = {}
    for n in matched_names:
        s = n.split(".")[-1]
        suffix_counts[s] = suffix_counts.get(s, 0) + 1

    if has_language_model_prefix:
        pattern = r".*language_model.*\.(" + "|".join(suffixes) + r")$"
        target_spec: str | list[str] = pattern
    else:
        target_spec = list(suffixes)

    info = {
        "mode": mode,
        "target_spec": target_spec,
        "matched_linear_modules": len(matched_names),
        "per_projection_counts": suffix_counts,
    }
    return target_spec, info


def evaluate_val_loss(
    model,
    val_examples: list[dict],
    pad_token_id: int,
    val_loss_batch_size: int,
    device,
) -> float:
    import torch

    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_examples = 0
    sorted_ex = sorted(val_examples, key=lambda x: x["length"], reverse=True)
    with torch.inference_mode():
        for i in range(0, len(sorted_ex), val_loss_batch_size):
            chunk = sorted_ex[i : i + val_loss_batch_size]
            batch = collate_train_batch(chunk, pad_token_id, device)
            loss = compute_masked_assistant_loss(model, batch)
            total_loss += float(loss.item()) * len(chunk)
            total_examples += len(chunk)
            del batch, loss
    if was_training:
        model.train()
    return round(total_loss / max(total_examples, 1), 5)


def evaluate_hf_batched(
    model,
    tokenizer,
    df_eval: pd.DataFrame,
    eval_batch_size: int = DEFAULT_EVAL_BATCH,
    eval_max_seq_len: int = DEFAULT_EVAL_MAX_SEQ_LEN,
) -> tuple[dict, dict]:
    """Length-sorted batched 0-shot greedy generation in PyTorch/HF using full eval_max_seq_len.

    Adaptive batch sizing keeps long reviews (>768 / >1536 tokens) OOM-safe without
    truncating them below `eval_max_seq_len` (8192, matching Task 1 and vLLM!).
    """
    import torch

    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", False)
    prev_pad_side = tokenizer.padding_side

    model.eval()
    model.config.use_cache = True
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    tokenizer.padding_side = "left"

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [tokenizer.eos_token_id]
    if im_end_id is not None and im_end_id != tokenizer.unk_token_id and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)

    placeholder = "<<<REVIEW_SLOT>>>"
    template_str = tokenizer.apply_chat_template(
        build_prompt_messages(placeholder),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix_str, suffix_str = template_str.split(placeholder)
    prefix_ids = tokenizer(prefix_str, add_special_tokens=False)["input_ids"]
    suffix_ids = tokenizer(suffix_str, add_special_tokens=False)["input_ids"]
    max_rev_toks = eval_max_seq_len - len(prefix_ids) - len(suffix_ids) - MAX_NEW_TOKENS

    prompt_id_lists = []
    trunc_n = 0
    for text in df_eval["text_clean"].tolist():
        r_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(r_ids) > max_rev_toks:
            h = int(max_rev_toks * 0.7)
            r_ids = r_ids[:h] + r_ids[-(max_rev_toks - h) :]
            trunc_n += 1
        prompt_id_lists.append(prefix_ids + r_ids + suffix_ids)
    if trunc_n > 0:
        print(f"  (Note: {trunc_n} eval prompts exceeded eval_max_seq_len={eval_max_seq_len})")

    # Sort descending by length and dynamically choose safe batch size per length bucket
    order = sorted(range(len(prompt_id_lists)), key=lambda i: len(prompt_id_lists[i]), reverse=True)
    raw_texts = [""] * len(prompt_id_lists)
    out_tok_lens = [0] * len(prompt_id_lists)

    t0 = time.perf_counter()
    device = next(model.parameters()).device
    pos = 0
    with torch.inference_mode():
        while pos < len(order):
            lead_len = len(prompt_id_lists[order[pos]])
            if lead_len > 2048:
                bsz_cap = min(eval_batch_size, 2)
            elif lead_len > 1024:
                bsz_cap = min(eval_batch_size, 8)
            elif lead_len > 512:
                bsz_cap = min(eval_batch_size, 16)
            else:
                bsz_cap = eval_batch_size

            batch_idxs = order[pos : pos + bsz_cap]
            pos += len(batch_idxs)

            seqs = [prompt_id_lists[i] for i in batch_idxs]
            max_l = max(len(s) for s in seqs)
            bsz = len(seqs)

            inp = torch.full((bsz, max_l), tokenizer.pad_token_id, dtype=torch.long, device=device)
            mask = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            for row, s in enumerate(seqs):
                L = len(s)
                inp[row, max_l - L :] = torch.tensor(s, dtype=torch.long, device=device)
                mask[row, max_l - L :] = 1

            gen = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
                use_cache=True,
            )
            new_tokens = gen[:, max_l:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for row, orig_i in enumerate(batch_idxs):
                raw_texts[orig_i] = decoded[row]
                tok_row = new_tokens[row].tolist()
                n_tok = sum(1 for t in tok_row if t != tokenizer.pad_token_id)
                out_tok_lens[orig_i] = max(n_tok, 1)

    elapsed = time.perf_counter() - t0
    tokenizer.padding_side = prev_pad_side
    model.config.use_cache = prev_use_cache
    if was_training:
        model.train()

    return compute_eval_metrics(df_eval, raw_texts, out_tok_lens, elapsed)


def train_and_eval_lora_run(
    *,
    base_model,
    tokenizer,
    run_id: str,
    stage: str,
    train_examples: list[dict],
    val_loss_examples: list[dict],
    df_val: pd.DataFrame,
    r: int,
    lora_alpha: int,
    target_mode: str,
    learning_rate: float,
    num_epochs: int,
    micro_batch_size: int,
    val_loss_batch_size: int,
    eval_batch_size: int,
    train_max_seq_len: int,
    eval_max_seq_len: int,
    seed: int,
    runs_dir: Path,
    adapters_dir: Path,
    gpu_name: str,
    force: bool = False,
    max_steps_override: int | None = None,
) -> tuple[dict, object]:
    """Train one LoRA config on the frozen base_model, evaluate on df_val, save JSON & adapter, then unload."""
    import torch
    from peft import LoraConfig, get_peft_model

    target_spec, target_info = resolve_lora_target_modules(base_model, target_mode)
    hp_dict = {
        "model_id": QWEN_ID,
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": LORA_DROPOUT,
        "target_mode": target_mode,
        "target_spec": target_info["target_spec"],
        "learning_rate": learning_rate,
        "num_epochs": num_epochs,
        "train_size": len(train_examples),
        "eff_batch_size": EFF_BATCH_SIZE,
        "micro_batch_size": micro_batch_size,
        "train_max_seq_len": train_max_seq_len,
        "eval_max_seq_len": eval_max_seq_len,
        "seed": seed,
        "assistant_only_loss": True,
        "loss_impl": LOSS_IMPL_VERSION,
        "max_steps_override": max_steps_override,
    }
    fingerprint = compute_config_fingerprint(hp_dict)

    run_path = runs_dir / f"{run_id}.json"
    adapter_path = adapters_dir / run_id
    if run_path.exists() and adapter_path.exists() and not force:
        cached = json.loads(run_path.read_text())
        if (
            cached.get("config_fingerprint") == fingerprint
            and cached.get("metrics", {}).get("n") == len(df_val)
        ):
            m = cached["metrics"]
            tr = cached["training"]
            print(
                f"  [CACHED] {run_id:42s} | fp={fingerprint} | val_acc={m['accuracy_pct']:5.2f}% | "
                f"params={tr['trainable_pct']:.3f}% | vram={tr['peak_vram_allocated_gb']:.1f}GB | "
                f"time={tr['train_time_sec']:.0f}s"
            )
            return cached, base_model
        print(f"  [CACHE INVALIDATED] {run_id}: fingerprint or split changed -> rerunning.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=LORA_DROPOUT,
        target_modules=target_spec,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.config.use_cache = False

    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_pct = round(100.0 * trainable_params / total_params, 4)

    grad_accum = max(1, EFF_BATCH_SIZE // micro_batch_size)
    batches_per_epoch = make_length_grouped_batches(train_examples, micro_batch_size, seed=seed)
    steps_per_epoch = math.ceil(len(batches_per_epoch) / grad_accum)
    total_steps = steps_per_epoch * num_epochs
    if max_steps_override is not None:
        total_steps = min(total_steps, max_steps_override)
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(
        f"\n--- Training {run_id} (fp={fingerprint}) | r={r}, alpha={lora_alpha}, "
        f"modules={target_mode} ({target_info['matched_linear_modules']} layers), lr={learning_rate:.0e} | "
        f"trainable={trainable_params:,} ({trainable_pct:.3f}%) | "
        f"N={len(train_examples):,}, epochs={num_epochs}, steps={total_steps}, "
        f"micro_bsz={micro_batch_size}, grad_accum={grad_accum} ---"
    )

    device = next(peft_model.parameters()).device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    val_loss_history = [
        {
            "step": 0,
            "val_loss": evaluate_val_loss(
                peft_model, val_loss_examples, tokenizer.pad_token_id, val_loss_batch_size, device
            ),
        }
    ]
    print(f"  step    0/{total_steps} | initial val_loss={val_loss_history[0]['val_loss']:.4f}")
    train_loss_history = []
    eval_every = max(1, min(25, total_steps)) if total_steps <= 20 else max(25, total_steps // 5)

    t0 = time.perf_counter()
    peft_model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    running_loss = 0.0
    running_count = 0
    stop_early = False

    for epoch in range(num_epochs):
        if stop_early:
            break
        epoch_batches = make_length_grouped_batches(
            train_examples, micro_batch_size, seed=seed + epoch
        )
        for b_idx, batch_items in enumerate(epoch_batches):
            batch = collate_train_batch(batch_items, tokenizer.pad_token_id, device)
            loss = compute_masked_assistant_loss(peft_model, batch)
            (loss / grad_accum).backward()

            running_loss += float(loss.item())
            running_count += 1
            del batch, loss

            is_last_in_epoch = (b_idx + 1) == len(epoch_batches)
            if ((b_idx + 1) % grad_accum == 0) or is_last_in_epoch:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in peft_model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                log_every = max(1, total_steps // 12)
                if global_step % log_every == 0 or global_step == total_steps:
                    avg_l = round(running_loss / max(running_count, 1), 5)
                    train_loss_history.append(
                        {
                            "step": global_step,
                            "train_loss": avg_l,
                            "lr": round(float(scheduler.get_last_lr()[0]), 8),
                        }
                    )
                    running_loss = 0.0
                    running_count = 0

                if global_step % eval_every == 0 or global_step == total_steps:
                    vl = evaluate_val_loss(
                        peft_model,
                        val_loss_examples,
                        tokenizer.pad_token_id,
                        val_loss_batch_size,
                        device,
                    )
                    val_loss_history.append({"step": global_step, "val_loss": vl})
                    elapsed_so_far = time.perf_counter() - t0
                    last_tl = train_loss_history[-1]["train_loss"] if train_loss_history else float("nan")
                    print(
                        f"  step {global_step:4d}/{total_steps} ({elapsed_so_far:5.1f}s) | "
                        f"train_loss={last_tl:.4f} | val_loss={vl:.4f}"
                    )

                if max_steps_override is not None and global_step >= max_steps_override:
                    stop_early = True
                    break

    train_time_sec = round(time.perf_counter() - t0, 2)
    peak_alloc_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
    peak_reserved_gb = round(torch.cuda.max_memory_reserved(device) / (1024**3), 2)
    device_vram_gb = get_device_vram_used_gb() or peak_reserved_gb

    if adapter_path.exists():
        shutil.rmtree(adapter_path)
    adapter_path.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    adapter_size_mb = _dir_size_mb(adapter_path)

    # Evaluate 0-shot using full eval_max_seq_len (8192, identical to Task 1 & vLLM!)
    metrics, predictions = evaluate_hf_batched(
        peft_model,
        tokenizer,
        df_val,
        eval_batch_size=eval_batch_size,
        eval_max_seq_len=eval_max_seq_len,
    )

    payload = {
        "run_id": run_id,
        "config_fingerprint": fingerprint,
        "stage": stage,
        "model_id": QWEN_ID,
        "split": f"val_{len(df_val)}",
        "prompt_id": "P1_minimal",
        "shot_name": "0shot_lora",
        "enable_thinking": False,
        "gpu_name": gpu_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hyperparams": {**hp_dict, "target_info": target_info},
        "training": {
            "trainable_params": int(trainable_params),
            "total_params": int(total_params),
            "trainable_pct": trainable_pct,
            "adapter_size_mb": adapter_size_mb,
            "adapter_path": str(adapter_path),
            "total_steps": global_step,
            "train_time_sec": train_time_sec,
            "peak_vram_allocated_gb": peak_alloc_gb,
            "peak_vram_reserved_gb": peak_reserved_gb,
            "peak_vram_gb": device_vram_gb,
            "train_loss_history": train_loss_history,
            "val_loss_history": val_loss_history,
            "final_train_loss": train_loss_history[-1]["train_loss"] if train_loss_history else None,
            "final_val_loss": val_loss_history[-1]["val_loss"] if val_loss_history else None,
        },
        "metrics": metrics,
        "predictions": predictions,
    }
    _atomic_write_json(run_path, payload)

    print(
        f"  [DONE]   {run_id:42s} | val_acc={metrics['accuracy_pct']:5.2f}% ± {metrics['accuracy_se_pct']:.2f}% | "
        f"inv={metrics['invalid_pct']:4.2f}% | pos={metrics['pred_pos_pct']:5.2f}% | "
        f"params={trainable_pct:.3f}% ({adapter_size_mb:.1f}MB) | "
        f"VRAM={peak_alloc_gb:.1f}/{device_vram_gb:.1f}GB | train={train_time_sec:.0f}s"
    )

    del optimizer, scheduler
    restored_base = peft_model.unload()
    del peft_model
    gc.collect()
    torch.cuda.empty_cache()
    return payload, restored_base


def merge_adapter_to_dir(base_model, tokenizer, adapter_dir: Path, merged_dir: Path) -> None:
    from peft import PeftModel

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    peft_winner = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_winner.merge_and_unload()
    merged_model.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    base_snaps = hf_home / "hub" / f"models--{QWEN_ID.replace('/', '--')}" / "snapshots"
    if base_snaps.exists():
        for snap in sorted(base_snaps.iterdir(), reverse=True):
            for aux in snap.glob("*preprocessor*.json"):
                if not (merged_dir / aux.name).exists():
                    shutil.copy2(aux, merged_dir / aux.name)
            break
    print(f"Merged LoRA adapter into temporary directory: {merged_dir}")


def evaluate_merged_in_vllm(
    merged_dir: Path,
    df_splits: dict[str, pd.DataFrame],
    eval_max_seq_len: int = DEFAULT_EVAL_MAX_SEQ_LEN,
) -> tuple[dict[str, tuple[dict, dict]], float]:
    """Load merged LoRA model in vLLM using exact `eval_max_seq_len` (8192, matching HF & Task 1)."""
    import torch
    from vllm import LLM, SamplingParams

    dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    kwargs = dict(
        model=str(merged_dir),
        dtype=dtype,
        max_model_len=eval_max_seq_len,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )
    sig = inspect.signature(LLM.__init__)
    if "language_model_only" in sig.parameters:
        kwargs["language_model_only"] = True
    else:
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

    t_load = time.perf_counter()
    llm = LLM(**kwargs)
    load_sec = round(time.perf_counter() - t_load, 2)

    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    _ = llm.chat(
        messages=[build_prompt_messages("Great movie!")],
        sampling_params=sp,
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=False,
    )

    results = {}
    for split_name, df_split in df_splits.items():
        convs = [build_prompt_messages(r) for r in df_split["text_clean"].tolist()]
        t0 = time.perf_counter()
        outs = llm.chat(
            messages=convs,
            sampling_params=sp,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        elapsed = time.perf_counter() - t0
        raw_texts = [o.outputs[0].text for o in outs]
        out_lens = [len(o.outputs[0].token_ids) for o in outs]
        results[split_name] = compute_eval_metrics(df_split, raw_texts, out_lens, elapsed)

    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
    except Exception:
        pass
    del llm
    gc.collect()
    time.sleep(2)
    torch.cuda.empty_cache()
    return results, load_sec


# ---------------------------------------------------------------------------
# 5. Config selection logic
# ---------------------------------------------------------------------------


def select_best_ablation_config(ablation_runs: list[dict]) -> dict:
    best_acc = max(r["metrics"]["accuracy"] for r in ablation_runs)
    near_best = [r for r in ablation_runs if (best_acc - r["metrics"]["accuracy"]) <= 0.0015]
    winner = min(
        near_best,
        key=lambda r: (
            r["training"]["trainable_params"],
            -r["metrics"]["accuracy"],
        ),
    )
    return {
        "winning_run_id": winner["run_id"],
        "r": winner["hyperparams"]["r"],
        "lora_alpha": winner["hyperparams"]["lora_alpha"],
        "target_mode": winner["hyperparams"]["target_mode"],
        "learning_rate": winner["hyperparams"]["learning_rate"],
        "val_acc_pct": winner["metrics"]["accuracy_pct"],
        "trainable_pct": winner["training"]["trainable_pct"],
        "reason": (
            f"Selected {winner['run_id']} (val_acc={winner['metrics']['accuracy_pct']:.2f}%, "
            f"trainable={winner['training']['trainable_pct']:.3f}%, "
            f"adapter={winner['training']['adapter_size_mb']:.1f}MB); "
            f"best overall val_acc was {best_acc*100:.2f}% (tie-break <= 0.15pp favors fewer params)."
        ),
    }


def _ablation_row(r: dict) -> dict:
    hp = r["hyperparams"]
    tr = r["training"]
    m = r["metrics"]
    return {
        "run_id": r["run_id"],
        "train_size": hp["train_size"],
        "r": hp["r"],
        "lora_alpha": hp["lora_alpha"],
        "target_mode": hp["target_mode"],
        "lr": hp["learning_rate"],
        "trainable_params": tr["trainable_params"],
        "trainable_pct": tr["trainable_pct"],
        "adapter_mb": tr["adapter_size_mb"],
        "peak_vram_alloc_gb": tr["peak_vram_allocated_gb"],
        "peak_vram_gb": tr["peak_vram_gb"],
        "train_time_sec": tr["train_time_sec"],
        "final_train_loss": tr["final_train_loss"],
        "final_val_loss": tr["final_val_loss"],
        "val_acc_pct": m["accuracy_pct"],
        "val_acc_se_pct": m["accuracy_se_pct"],
        "val_invalid_pct": m["invalid_pct"],
        "val_pred_pos_pct": m["pred_pos_pct"],
        "eval_rev_per_sec": m["eval_reviews_per_sec"],
    }


# ---------------------------------------------------------------------------
# 6. CLI & Main pipeline
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project 3 — Task 2 LoRA Fine-Tuning Runner")
    parser.add_argument(
        "--stage",
        choices=["smoke", "ablation", "scale_and_test", "all"],
        default="all",
        help="Stage to run: smoke (~3 min GPU sanity check), ablation, scale_and_test, or all.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify splits, plan, and parser locally (no GPU).")
    parser.add_argument("--force", action="store_true", help="Re-run even if matching cached JSON & adapter exist.")
    parser.add_argument("--micro-batch-size", type=int, default=DEFAULT_MICRO_BATCH)
    parser.add_argument("--val-loss-batch-size", type=int, default=DEFAULT_VAL_LOSS_BATCH)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH)
    parser.add_argument("--train-max-seq-len", type=int, default=DEFAULT_TRAIN_MAX_SEQ_LEN)
    parser.add_argument("--eval-max-seq-len", type=int, default=DEFAULT_EVAL_MAX_SEQ_LEN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-imdb-dir", type=str, default=None)
    parser.add_argument(
        "--task1-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results" / "task1"),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results" / "task2"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    task1_dir = Path(args.task1_dir)
    out_dir = Path(args.output_dir)
    runs_dir = out_dir / "runs"
    adapters_dir = out_dir / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()

    df_train_2k, df_train_12k, df_val, df_test_4k = load_all_splits(
        task1_dir=task1_dir,
        task2_dir=out_dir,
        local_imdb_dir=args.local_imdb_dir,
    )

    core_ablation_specs = [
        ("lora_2k_r16_attn_mlp_lr5e-5", 16, 32, "attn_mlp", 5e-5),
        ("lora_2k_r4_attn_mlp_lr5e-5", 4, 8, "attn_mlp", 5e-5),
        ("lora_2k_r32_attn_mlp_lr5e-5", 32, 64, "attn_mlp", 5e-5),
        ("lora_2k_r16_attn_only_lr5e-5", 16, 32, "attn_only", 5e-5),
        ("lora_2k_r16_attn_mlp_lr1e-5", 16, 32, "attn_mlp", 1e-5),
        ("lora_2k_r16_attn_mlp_lr2e-4", 16, 32, "attn_mlp", 2e-4),
    ]

    if args.dry_run:
        print("\n=== Task 2 Execution Plan (Dry Run — Option A) ===")
        print(
            f"  Base model: {QWEN_ID} (BF16, assistant-only sliced-logit loss, warmup={int(WARMUP_RATIO*100)}%, "
            f"train_max_seq_len={args.train_max_seq_len}, eval_max_seq_len={args.eval_max_seq_len})"
        )
        print(
            f"  Batch sizes: micro_train={args.micro_batch_size} (eff={EFF_BATCH_SIZE}), "
            f"val_loss={args.val_loss_batch_size}, eval_gen={args.eval_batch_size} (adaptive for long seqs)"
        )
        print("  Stage 0 (`--stage smoke`): ~3-5 min real GPU smoke test (loss, 8 steps, HF eval, reload, merge, vLLM parity)")
        print("  Stage 1 (`--stage ablation`, 2,000 train reviews, 1 epoch = 63 steps/run):")
        for idx, (rid, r, a, m, lr) in enumerate(core_ablation_specs, 1):
            print(f"    Run {idx}: {rid:32s} | r={r:2d}, alpha={a:2d}, modules={m:9s}, lr={lr:.0e}")
        print("    (+ optional Run 7 confirmation if separate non-center winners combine)")
        print("  Stage 2 (`--stage scale_and_test`, 12,000 train reviews = 6x jump, 1 epoch = 375 steps):")
        print("    Scale winning LoRA config to 12k stratified train -> compare 2k vs 12k on 2k val (8192 ctx)")
        print("  Stage 3 (final held-out test, 4,000 reviews from Task 1 `test_4k_indices.npy`, 8192 ctx):")
        print("    Save winner adapter -> merge into $TMPDIR -> evaluate 0-shot in vLLM + McNemar vs Task 1")
        print(f"  Output directory: {out_dir}")
        print("\nDRY RUN PASSED! Ready for Snellius A100.")
        return

    import peft
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Submit via `sbatch run_task2_smoke.sh` on Snellius, "
            "or pass `--dry-run` for local CPU checks."
        )
    gpu_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(
        f"\nGPU: {gpu_name} ({total_gb:.1f} GB) | PyTorch: {torch.__version__} | "
        f"transformers: {transformers.__version__} | peft: {peft.__version__}"
    )

    print(f"\nLoading base model {QWEN_ID} in BF16...")
    base_model, tokenizer = load_hf_base_model(QWEN_ID)

    # =========================================================================
    # STAGE 0 — GPU Smoke Test (~3-4 min: exercises every GPU path end-to-end)
    # =========================================================================
    if args.stage == "smoke":
        print("\n==================== STAGE 0: Task 2 GPU Smoke Test ====================")
        for mode in ("attn_only", "attn_mlp"):
            _, info = resolve_lora_target_modules(base_model, mode)
            print(f"  Target check [{mode:9s}]: {info['matched_linear_modules']} modules | {info['per_projection_counts']}")

        # Use the 24 longest val reviews to stress-test val_loss memory right away!
        df_val_longest = df_val.sort_values("word_count", ascending=False).head(24)
        smoke_val_loss_ex = build_tokenized_examples(
            df_val_longest, tokenizer, max_seq_len=args.train_max_seq_len
        )
        # 40 stratified val reviews (including Q4_long > 1024 tokens) for HF vs vLLM parity
        df_val_smoke = _stratified_subsample(df_val, 40, seed=42)
        # 256 stratified train reviews -> 8 optimizer steps at eff_batch=32
        df_train_smoke = _stratified_subsample(df_train_2k, 256, seed=42)
        smoke_train_ex = build_tokenized_examples(
            df_train_smoke, tokenizer, max_seq_len=args.train_max_seq_len
        )

        smoke_dir = out_dir / "smoke_test"
        smoke_res, base_model = train_and_eval_lora_run(
            base_model=base_model,
            tokenizer=tokenizer,
            run_id="smoke_r16_attn_mlp_8steps",
            stage="stage0_smoke",
            train_examples=smoke_train_ex,
            val_loss_examples=smoke_val_loss_ex,
            df_val=df_val_smoke,
            r=16,
            lora_alpha=32,
            target_mode="attn_mlp",
            learning_rate=5e-5,
            num_epochs=1,
            micro_batch_size=args.micro_batch_size,
            val_loss_batch_size=args.val_loss_batch_size,
            eval_batch_size=args.eval_batch_size,
            train_max_seq_len=args.train_max_seq_len,
            eval_max_seq_len=args.eval_max_seq_len,
            seed=args.seed,
            runs_dir=smoke_dir,
            adapters_dir=smoke_dir / "adapters",
            gpu_name=gpu_name,
            force=True,
            max_steps_override=8,
        )

        # Verify adapter reload + merge to $TMPDIR + vLLM exact parity on the same 40 reviews
        tmp_root = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
        merged_dir = tmp_root / f"qwen_lora_smoke_merged_{os.getpid()}"
        adapter_src = Path(smoke_res["training"]["adapter_path"])
        merge_adapter_to_dir(base_model, tokenizer, adapter_src, merged_dir)

        del base_model
        gc.collect()
        torch.cuda.empty_cache()

        try:
            vllm_res, vllm_load_s = evaluate_merged_in_vllm(
                merged_dir, {"smoke40": df_val_smoke}, eval_max_seq_len=args.eval_max_seq_len
            )
            vm, vp = vllm_res["smoke40"]
            hf_preds = np.array(smoke_res["predictions"]["pred"])
            vl_preds = np.array(vp["pred"])
            agree_pct = float((hf_preds == vl_preds).mean() * 100.0)
            print(
                f"\nSMOKE PARITY CHECK (40 stratified val reviews, eval_max_seq_len={args.eval_max_seq_len}):"
                f"\n  HF   acc={smoke_res['metrics']['accuracy_pct']:.2f}% | inv={smoke_res['metrics']['invalid_pct']:.2f}% | {smoke_res['metrics']['eval_reviews_per_sec']:.1f} rev/s"
                f"\n  vLLM acc={vm['accuracy_pct']:.2f}% | inv={vm['invalid_pct']:.2f}% | {vm['eval_reviews_per_sec']:.1f} rev/s (load {vllm_load_s:.1f}s)"
                f"\n  HF vs vLLM exact prediction agreement: {agree_pct:.1f}%"
            )
        finally:
            if merged_dir.exists():
                shutil.rmtree(merged_dir, ignore_errors=True)

        print(f"\nTASK 2 GPU SMOKE TEST PASSED in {(time.perf_counter() - t_all)/60:.1f} min!")
        return

    # Fixed 400-review stratified subset of df_val for periodic val_loss tracking during training
    df_val_loss_sub = _stratified_subsample(df_val, 400, seed=0)
    val_loss_examples = build_tokenized_examples(
        df_val_loss_sub, tokenizer, max_seq_len=args.train_max_seq_len
    )

    ablation_summary_path = out_dir / "ablation_summary.json"
    ablation_runs: list[dict] = []

    # =========================================================================
    # STAGE 1 — Fast One-at-a-Time Hyperparameter Ablation (2,000 train, 1 ep)
    # =========================================================================
    if args.stage in ("ablation", "all"):
        print("\n==================== STAGE 1: LoRA Hyperparameter Ablation (2k Train, 1 Epoch) ====================")
        train_2k_examples = build_tokenized_examples(
            df_train_2k, tokenizer, max_seq_len=args.train_max_seq_len
        )

        for rid, r, alpha, tmode, lr in core_ablation_specs:
            res, base_model = train_and_eval_lora_run(
                base_model=base_model,
                tokenizer=tokenizer,
                run_id=rid,
                stage="stage1_ablation",
                train_examples=train_2k_examples,
                val_loss_examples=val_loss_examples,
                df_val=df_val,
                r=r,
                lora_alpha=alpha,
                target_mode=tmode,
                learning_rate=lr,
                num_epochs=1,
                micro_batch_size=args.micro_batch_size,
                val_loss_batch_size=args.val_loss_batch_size,
                eval_batch_size=args.eval_batch_size,
                train_max_seq_len=args.train_max_seq_len,
                eval_max_seq_len=args.eval_max_seq_len,
                seed=args.seed,
                runs_dir=runs_dir,
                adapters_dir=adapters_dir,
                gpu_name=gpu_name,
                force=args.force,
            )
            ablation_runs.append(res)

        by_id = {x["run_id"]: x for x in ablation_runs}
        best_r_run = max(
            [
                by_id["lora_2k_r4_attn_mlp_lr5e-5"],
                by_id["lora_2k_r16_attn_mlp_lr5e-5"],
                by_id["lora_2k_r32_attn_mlp_lr5e-5"],
            ],
            key=lambda x: x["metrics"]["accuracy"],
        )
        best_mod_run = max(
            [
                by_id["lora_2k_r16_attn_only_lr5e-5"],
                by_id["lora_2k_r16_attn_mlp_lr5e-5"],
            ],
            key=lambda x: x["metrics"]["accuracy"],
        )
        best_lr_run = max(
            [
                by_id["lora_2k_r16_attn_mlp_lr1e-5"],
                by_id["lora_2k_r16_attn_mlp_lr5e-5"],
                by_id["lora_2k_r16_attn_mlp_lr2e-4"],
            ],
            key=lambda x: x["metrics"]["accuracy"],
        )
        combo = (
            best_r_run["hyperparams"]["r"],
            best_mod_run["hyperparams"]["target_mode"],
            best_lr_run["hyperparams"]["learning_rate"],
        )
        tested_combos = {
            (x["hyperparams"]["r"], x["hyperparams"]["target_mode"], x["hyperparams"]["learning_rate"])
            for x in ablation_runs
        }
        if combo not in tested_combos:
            cr, cmode, clr = combo
            lr_tag = f"{clr:.0e}".replace("-0", "-")
            combo_id = f"lora_2k_r{cr}_{cmode}_lr{lr_tag}_combo"
            print(f"\nNon-center winners combined -> running safeguard Run #7: {combo_id}")
            res, base_model = train_and_eval_lora_run(
                base_model=base_model,
                tokenizer=tokenizer,
                run_id=combo_id,
                stage="stage1_ablation_combo",
                train_examples=train_2k_examples,
                val_loss_examples=val_loss_examples,
                df_val=df_val,
                r=cr,
                lora_alpha=2 * cr,
                target_mode=cmode,
                learning_rate=clr,
                num_epochs=1,
                micro_batch_size=args.micro_batch_size,
                val_loss_batch_size=args.val_loss_batch_size,
                eval_batch_size=args.eval_batch_size,
                train_max_seq_len=args.train_max_seq_len,
                eval_max_seq_len=args.eval_max_seq_len,
                seed=args.seed,
                runs_dir=runs_dir,
                adapters_dir=adapters_dir,
                gpu_name=gpu_name,
                force=args.force,
            )
            ablation_runs.append(res)

        ablation_decision = select_best_ablation_config(ablation_runs)
        ablation_df = pd.DataFrame([_ablation_row(x) for x in ablation_runs])
        ablation_df.to_csv(out_dir / "ablation_summary.csv", index=False)
        _atomic_write_json(
            ablation_summary_path,
            {"decision": ablation_decision, "runs": [_ablation_row(x) for x in ablation_runs]},
        )

        print("\n=== Stage 1 Ablation Summary (2k Val, eval_max_seq_len=8192) ===")
        print(
            ablation_df[
                [
                    "run_id",
                    "r",
                    "target_mode",
                    "lr",
                    "trainable_pct",
                    "adapter_mb",
                    "peak_vram_alloc_gb",
                    "train_time_sec",
                    "val_acc_pct",
                ]
            ].to_string(index=False)
        )
        print(f"Stage 1 Decision: {ablation_decision['reason']}")

        if args.stage == "ablation":
            print(
                f"\nStage 1 finished in {(time.perf_counter() - t_all)/60:.1f} min. "
                "Ready for `--stage scale_and_test`."
            )
            return

    # =========================================================================
    # STAGE 2 — Scale Winning Config 6x to 12,000 Stratified Reviews (1 Epoch)
    # =========================================================================
    print("\n==================== STAGE 2: 6x Data Scale-Up (12,000 Train, 1 Epoch) ====================")
    assert ablation_summary_path.exists(), (
        f"Missing {ablation_summary_path}. Run `--stage ablation` first!"
    )
    ablation_saved = json.loads(ablation_summary_path.read_text())
    ablation_decision = ablation_saved["decision"]
    win_2k_run = json.loads((runs_dir / f"{ablation_decision['winning_run_id']}.json").read_text())

    train_12k_examples = build_tokenized_examples(
        df_train_12k, tokenizer, max_seq_len=args.train_max_seq_len
    )
    lr_tag = f"{ablation_decision['learning_rate']:.0e}".replace("-0", "-")
    scale_run_id = (
        f"lora_12k_r{ablation_decision['r']}_{ablation_decision['target_mode']}_lr{lr_tag}"
    )

    scale_run, base_model = train_and_eval_lora_run(
        base_model=base_model,
        tokenizer=tokenizer,
        run_id=scale_run_id,
        stage="stage2_12k_scale",
        train_examples=train_12k_examples,
        val_loss_examples=val_loss_examples,
        df_val=df_val,
        r=ablation_decision["r"],
        lora_alpha=ablation_decision["lora_alpha"],
        target_mode=ablation_decision["target_mode"],
        learning_rate=ablation_decision["learning_rate"],
        num_epochs=1,
        micro_batch_size=args.micro_batch_size,
        val_loss_batch_size=args.val_loss_batch_size,
        eval_batch_size=args.eval_batch_size,
        train_max_seq_len=args.train_max_seq_len,
        eval_max_seq_len=args.eval_max_seq_len,
        seed=args.seed,
        runs_dir=runs_dir,
        adapters_dir=adapters_dir,
        gpu_name=gpu_name,
        force=args.force,
    )

    acc_2k = win_2k_run["metrics"]["accuracy_pct"]
    acc_12k = scale_run["metrics"]["accuracy_pct"]
    if acc_12k >= acc_2k:
        final_winner_run = scale_run
        scale_reason = (
            f"12k scale-up ({acc_12k:.2f}%) >= 2k ablation ({acc_2k:.2f}%) on 2k val "
            f"[diff {acc_12k - acc_2k:+.2f}pp] -> selected 12k LoRA adapter."
        )
    else:
        final_winner_run = win_2k_run
        scale_reason = (
            f"2k ablation ({acc_2k:.2f}%) scored higher than 12k scale-up ({acc_12k:.2f}%) on 2k val "
            f"[diff {acc_2k - acc_12k:+.2f}pp] -> selected 2k LoRA adapter (lower training cost; "
            "note schedule length and training duration also differ)."
        )
    print(f"\nStage 2 Data-Scale Decision: {scale_reason}")

    scale_df = pd.DataFrame([_ablation_row(win_2k_run), _ablation_row(scale_run)])
    scale_df.to_csv(out_dir / "stage2_data_scale.csv", index=False)

    winner_adapter_src = Path(final_winner_run["training"]["adapter_path"])
    winner_adapter_dst = adapters_dir / "winner_lora"
    if winner_adapter_dst.exists():
        shutil.rmtree(winner_adapter_dst)
    shutil.copytree(winner_adapter_src, winner_adapter_dst)
    print(
        f"Saved permanent winning LoRA adapter to {winner_adapter_dst} "
        f"({_dir_size_mb(winner_adapter_dst):.1f} MB)"
    )

    # =========================================================================
    # STAGE 3 — Final Held-Out Test (4,000 Stratified Reviews, 8192 ctx, 0-Shot)
    # =========================================================================
    print("\n==================== STAGE 3: Final 4,000-Review Test & McNemar vs Task 1 ====================")
    tmp_root = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
    merged_dir = tmp_root / f"qwen_lora_merged_{os.getpid()}"
    merge_adapter_to_dir(base_model, tokenizer, winner_adapter_dst, merged_dir)

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    eval_engine = "vllm"
    try:
        vllm_outs, vllm_load_s = evaluate_merged_in_vllm(
            merged_dir,
            {"val_2k": df_val, "test_4k": df_test_4k},
            eval_max_seq_len=args.eval_max_seq_len,
        )
        val_m_vllm, val_p_vllm = vllm_outs["val_2k"]
        test_m, test_p = vllm_outs["test_4k"]
        hf_val_preds = np.array(final_winner_run["predictions"]["pred"])
        vllm_val_preds = np.array(val_p_vllm["pred"])
        parity_agree = round(float((hf_val_preds == vllm_val_preds).mean() * 100.0), 2)
        print(
            f"vLLM vs HF parity check on 2k val (identical {args.eval_max_seq_len}-tok context): "
            f"vLLM={val_m_vllm['accuracy_pct']:.2f}% vs HF={final_winner_run['metrics']['accuracy_pct']:.2f}% "
            f"| exact agreement={parity_agree:.2f}%"
        )
    except Exception as exc:
        print(f"vLLM evaluation failed ({exc}); falling back to batched HF at identical eval_max_seq_len={args.eval_max_seq_len}.")
        eval_engine = "hf_batched"
        vllm_load_s = 0.0
        parity_agree = 100.0
        fallback_model, fallback_tok = load_hf_base_model(str(merged_dir))
        val_m_vllm, val_p_vllm = evaluate_hf_batched(
            fallback_model,
            fallback_tok,
            df_val,
            eval_batch_size=args.eval_batch_size,
            eval_max_seq_len=args.eval_max_seq_len,
        )
        test_m, test_p = evaluate_hf_batched(
            fallback_model,
            fallback_tok,
            df_test_4k,
            eval_batch_size=args.eval_batch_size,
            eval_max_seq_len=args.eval_max_seq_len,
        )
        del fallback_model
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        if merged_dir.exists():
            shutil.rmtree(merged_dir, ignore_errors=True)

    test_run_id = f"task2_winner_test4k_{final_winner_run['run_id']}_0shot_greedy"
    test_payload = {
        "run_id": test_run_id,
        "stage": "stage3_final_test",
        "model_id": QWEN_ID,
        "adapter_source": final_winner_run["run_id"],
        "winner_adapter_dir": str(winner_adapter_dst),
        "split": "test_4k",
        "prompt_id": "P1_minimal",
        "shot_name": "0shot_lora",
        "eval_engine": eval_engine,
        "eval_max_seq_len": args.eval_max_seq_len,
        "vllm_load_sec": vllm_load_s,
        "val_hf_vllm_agreement_pct": parity_agree,
        "enable_thinking": False,
        "gpu_name": gpu_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hyperparams": final_winner_run["hyperparams"],
        "training": final_winner_run["training"],
        "metrics": test_m,
        "predictions": test_p,
    }
    _atomic_write_json(runs_dir / f"{test_run_id}.json", test_payload)
    print(
        f"\nFINAL 4k TEST — Qwen3.5-4B + LoRA (0-shot, {eval_engine}, max_len={args.eval_max_seq_len}): "
        f"{test_m['accuracy_pct']:.2f}% ± {test_m['accuracy_se_pct']:.2f}% | "
        f"strict_exact={test_m['strict_exact_pct']:.2f}% | inv={test_m['invalid_pct']:.2f}% | "
        f"pred_pos={test_m['pred_pos_pct']:.2f}% | speed={test_m['eval_reviews_per_sec']:.1f} rev/s "
        f"({test_m['eval_wall_time_sec']:.1f}s)"
    )

    mcnemar_comparisons = {}
    task1_runs_dir = task1_dir / "runs"
    for key, fname, lbl in [
        (
            "lora_vs_task1_qwen_2shot",
            "qwen_step4_test4k_P1_minimal_2shot_setA_pos_neg_greedy_T0_greedy.json",
            "Task 1 Qwen3.5-4B (2-shot greedy)",
        ),
        (
            "lora_vs_task1_granite_2shot",
            "granite_step4_test4k_P1_minimal_2shot_setA_pos_neg_greedy_T0_greedy.json",
            "Task 1 Granite-4.2-3B (2-shot greedy)",
        ),
    ]:
        t1_file = task1_runs_dir / fname
        if t1_file.exists():
            t1_run = json.loads(t1_file.read_text())
            mc = compute_mcnemar(
                test_payload, t1_run, label_a="Task 2 Qwen3.5-4B LoRA (0-shot)", label_b=lbl
            )
            mcnemar_comparisons[key] = mc
            print(
                f"McNemar ({key}): LoRA={mc['acc_a_pct']:.2f}% vs {lbl}={mc['acc_b_pct']:.2f}% "
                f"({mc['diff_a_minus_b_pp']:+.2f}pp) | agreement={mc['prediction_agreement_pct']:.2f}% | "
                f"LoRA-only={mc['a_correct_b_wrong']}, baseline-only={mc['a_wrong_b_correct']} | "
                f"exact p={mc['mcnemar_exact_p']:.6f}"
            )

    total_elapsed = round(time.perf_counter() - t_all, 1)
    master_task2 = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_time_sec": total_elapsed,
        "gpu_name": gpu_name,
        "ablation_decision": ablation_decision,
        "scale_decision": {
            "winner_run_id": final_winner_run["run_id"],
            "winner_adapter_dir": str(winner_adapter_dst),
            "val_acc_2k_pct": acc_2k,
            "val_acc_12k_pct": acc_12k,
            "reason": scale_reason,
        },
        "final_test_4k": {
            "run_id": test_run_id,
            "eval_engine": eval_engine,
            "eval_max_seq_len": args.eval_max_seq_len,
            "val_2k_parity_acc_pct": val_m_vllm["accuracy_pct"],
            "val_hf_vllm_agreement_pct": parity_agree,
            "metrics": test_m,
            "hyperparams": final_winner_run["hyperparams"],
            "training_summary": {
                k: v
                for k, v in final_winner_run["training"].items()
                if k not in ("train_loss_history", "val_loss_history")
            },
        },
        "mcnemar_vs_task1": mcnemar_comparisons,
    }
    _atomic_write_json(out_dir / "task2_master_summary.json", master_task2)
    print(f"\nALL TASK 2 EXPERIMENTS COMPLETE in {total_elapsed / 60:.1f} min!")
    print(f"Master summary: {out_dir / 'task2_master_summary.json'}")
    print(f"Winning adapter for Task 4: {winner_adapter_dst}")


if __name__ == "__main__":
    main()
