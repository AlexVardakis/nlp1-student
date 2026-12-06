#!/usr/bin/env python3
"""Project 3 — Task 3: Unified 4,000-Review Test Comparison (P1, P2, and P3 LLMs).

Evaluates the selected Project 1 and Project 2 winners on the EXACT same 4,000-review
held-out IMDB test split (`part3/results/task1/test_4k_indices.npy`) used for all
Project 3 LLM evaluations, then aggregates every LLM and classical/neural baseline
into unified tables, uncertainty analyses, paired McNemar's tests (with Holm-Bonferroni
correction), quartile breakdowns, error-overlap diagnostics, and compute metrics.

Models trained & evaluated locally on CPU (3 seeds each on full 24,904 train split,
early-stopped on the exact 2,000-review validation split):
  1. Project 1 Winner (classical sparse):
     `mlp_tfidf-enc` — BPE-5000 TF-IDF (fit strictly on df_train) + 1-layer SparseMLP
     (`hidden_dim=128, dropout=0.1, lr=1e-4, wd=1e-4, bs=64, max_epochs=50, patience=5, min_delta=1e-3`).
  2. Project 2 Winner (recurrent neural):
     `lstm_ft300_finetuned_clip_meanmax_bi_fulltok512` — Step-4 Bidirectional LSTM with
     mean+max pooling, gradient clipping (`1.0`), fine-tuned fastText-300d embeddings,
     full-sequence CoherentImdbTokenizer capped at 512 tokens
     (`hidden_size=64, MLP 64->64, dropout=0.3, lr=1e-3, wd=1e-4, bs=32, max_epochs=8, patience=2`).

Cached Snellius A100 LLM 4k-test runs loaded for unified comparison:
  3. Task 1: `ibm-granite/granite-4.2-3b` (2-shot, IBM preset T=1.0/p=0.95, 3 seeds)
  4. Task 1: `ibm-granite/granite-4.2-3b` (2-shot, greedy T=0)
  5. Task 1: `Qwen/Qwen3.5-4B` (2-shot, greedy T=0)
  6. Task 2: `Qwen/Qwen3.5-4B + LoRA` (12k train, r=16 attn+mlp lr=2e-4, 0-shot greedy T=0)

Outputs written atomically under `part3/results/task3/`:
  - `runs/<model>_test4k_seed<seed>.json`
  - `models/<model>/seed-<seed>/model.{pt,json}`
  - `task3_master_summary.json`
  - `task3_comparison_table.csv`
  - `task3_mcnemar_matrix.csv`
  - `task3_quartiles.csv`
  - `task3_compute_table.csv`

Usage:
  .venv/bin/python part3/run_task3.py [--dry-run] [--force] [--summarize-only]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import platform
import re
import resource
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from scipy.stats import binomtest, chi2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

# Ensure repo root is importable
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import part1.smlp as smlp
import part2.clslib as p2_clslib
import part2.recurrent as recurrent

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

PART1_RES = REPO_ROOT / "part1" / "results" / "sentiment"
PART2_RES = REPO_ROOT / "part2" / "results" / "sentiment"
TASK1_DIR = SCRIPT_DIR / "results" / "task1"
TASK2_DIR = SCRIPT_DIR / "results" / "task2"
TASK3_DIR = SCRIPT_DIR / "results" / "task3"
RUNS_DIR = TASK3_DIR / "runs"
MODELS_DIR = TASK3_DIR / "models"

SEEDS = [42, 67, 123]
PRIMARY_SEED = 42
BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 42
QUARTILE_LABELS = ["Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long"]

# Exact Project 1 MLP_ARGS (part1/project.ipynb cell 23)
P1_MLP_ARGS = {
    "hidden_dim": 128,
    "dropout": 0.1,
    "batch_size": 64,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "num_epochs": 50,
    "patience": 5,
    "min_delta": 1e-3,
}

# Exact Project 2 Step-4 BiLSTM config (part2/results/sentiment/lstm_ft300_finetuned_clip_meanmax_bi_fulltok512/seed-42/config.json)
P2_MAX_TOKENS = 512
P2_ENC_KWARGS = {
    "hidden_size": 64,
    "word_dropout": 0.0,
    "pooling": "meanmax",
    "bidirectional": True,
}
P2_REGRESSOR_KWARGS = {
    "hidden_size1": 64,
    "hidden_size2": 64,
    "dropout": 0.3,
}
P2_OPT_KWARGS = {
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "max_epochs": 8,
    "patience": 2,
    "min_delta": 0.0,
    "clip_grad_norm": 1.0,
}

# Existing Snellius A100 LLM 4k-test artifacts
LLM_RUN_FILES = {
    "granite_2shot_ibm_s0": TASK1_DIR / "runs" / "granite_step4_test4k_P1_minimal_2shot_setA_pos_neg_T1.0_p0.95_k-1_ibm_preset_seed0.json",
    "granite_2shot_ibm_s1": TASK1_DIR / "runs" / "granite_step4_test4k_P1_minimal_2shot_setA_pos_neg_T1.0_p0.95_k-1_ibm_preset_seed1.json",
    "granite_2shot_ibm_s2": TASK1_DIR / "runs" / "granite_step4_test4k_P1_minimal_2shot_setA_pos_neg_T1.0_p0.95_k-1_ibm_preset_seed2.json",
    "granite_2shot_greedy": TASK1_DIR / "runs" / "granite_step4_test4k_P1_minimal_2shot_setA_pos_neg_greedy_T0_greedy.json",
    "qwen_2shot_greedy": TASK1_DIR / "runs" / "qwen_step4_test4k_P1_minimal_2shot_setA_pos_neg_greedy_T0_greedy.json",
    "qwen_lora_12k_0shot": TASK2_DIR / "runs" / "task2_winner_test4k_lora_12k_r16_attn_mlp_lr2e-4_0shot_greedy.json",
}


# ---------------------------------------------------------------------------
# Utilities: hardware, atomic JSON, metrics, bootstrap, McNemar
# ---------------------------------------------------------------------------

def get_cpu_brand() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or platform.machine()


def get_peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes; Linux returns kilobytes
    if sys.platform == "darwin":
        return usage / (1024 ** 2)
    return usage / 1024.0


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def dir_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 ** 2)
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 ** 2)


def compute_classification_metrics(
    gold: np.ndarray,
    pred: np.ndarray,
    wc_quartiles: list[str],
    eval_wall_time_sec: float | None = None,
) -> dict:
    """Compute unified accuracy, Macro-F1/P/R, calibration, CM, and quartile metrics."""
    gold = np.asarray(gold, dtype=int)
    pred = np.asarray(pred, dtype=int)
    n = int(len(gold))
    valid_mask = (pred == 0) | (pred == 1)
    invalid_count = int((~valid_mask).sum())
    correct = int(((pred == gold) & valid_mask).sum())
    acc = correct / n
    acc_se = float(np.sqrt(acc * (1.0 - acc) / n))

    # Macro P/R/F1 over classes [0, 1]; invalid predictions (-1) count as misses on gold class
    prec_macro = float(precision_score(gold, pred, labels=[0, 1], average="macro", zero_division=0))
    rec_macro = float(recall_score(gold, pred, labels=[0, 1], average="macro", zero_division=0))
    f1_macro = float(f1_score(gold, pred, labels=[0, 1], average="macro", zero_division=0))

    tn = int(((gold == 0) & (pred == 0)).sum())
    fp = int(((gold == 0) & (pred == 1)).sum())
    fn = int(((gold == 1) & (pred == 0)).sum())
    tp = int(((gold == 1) & (pred == 1)).sum())
    inv0 = int(((gold == 0) & (~valid_mask)).sum())
    inv1 = int(((gold == 1) & (~valid_mask)).sum())

    pred_pos_pct = float((pred == 1).sum() / max(int(valid_mask.sum()), 1) * 100.0)
    gold_pos_pct = float((gold == 1).mean() * 100.0)

    by_q = {}
    q_arr = np.asarray(wc_quartiles)
    for q in QUARTILE_LABELS:
        m = q_arr == q
        qn = int(m.sum())
        q_corr = int(((pred[m] == gold[m]) & valid_mask[m]).sum())
        q_inv = int((~valid_mask[m]).sum())
        q_acc = q_corr / qn if qn > 0 else 0.0
        by_q[q] = {
            "n": qn,
            "accuracy": round(q_acc, 6),
            "accuracy_pct": round(q_acc * 100.0, 2),
            "error_rate": round(1.0 - q_acc, 6),
            "invalid_count": q_inv,
        }

    out = {
        "n": n,
        "correct": correct,
        "errors": n - correct,
        "accuracy": round(acc, 6),
        "accuracy_pct": round(acc * 100.0, 2),
        "accuracy_se_pct": round(acc_se * 100.0, 3),
        "macro_precision_pct": round(prec_macro * 100.0, 2),
        "macro_recall_pct": round(rec_macro * 100.0, 2),
        "macro_f1_pct": round(f1_macro * 100.0, 2),
        "invalid_count": invalid_count,
        "invalid_pct": round(invalid_count / n * 100.0, 3),
        "pred_pos_pct": round(pred_pos_pct, 2),
        "gold_pos_pct": round(gold_pos_pct, 2),
        "calib_bias_pp": round(pred_pos_pct - gold_pos_pct, 2),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "invalid_gold_0": inv0,
            "invalid_gold_1": inv1,
        },
        "by_length_quartile": by_q,
    }
    if eval_wall_time_sec is not None:
        out["eval_wall_time_sec"] = round(float(eval_wall_time_sec), 3)
        out["eval_reviews_per_sec"] = round(n / max(float(eval_wall_time_sec), 1e-9), 2)
    return out


def bootstrap_accuracy_ci(
    correct_vec: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Non-parametric percentile bootstrap 95% CI (in %) for accuracy."""
    rng = np.random.default_rng(seed)
    c = np.asarray(correct_vec, dtype=np.float32)
    n = len(c)
    # Chunked for low RAM footprint
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(k, n))
        means[start : start + k] = c[idx].mean(axis=1)
    lo, hi = np.percentile(means * 100.0, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return round(float(lo), 2), round(float(hi), 2)


def paired_bootstrap_diff_stats(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
    rope_pp: float = 0.50,
) -> dict:
    """Paired percentile bootstrap 95% CI and ROPE (±rope_pp) probabilities for acc(A) - acc(B)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(correct_a, dtype=np.float32) - np.asarray(correct_b, dtype=np.float32)
    n = len(d)
    means_pp = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(k, n))
        means_pp[start : start + k] = d[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means_pp, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "ci_lo": round(float(lo), 2),
        "ci_hi": round(float(hi), 2),
        "rope_pp": rope_pp,
        "rope_p_a_wins_pct": round(float((means_pp > rope_pp).mean() * 100.0), 1),
        "rope_p_tie_pct": round(float((np.abs(means_pp) <= rope_pp).mean() * 100.0), 1),
        "rope_p_b_wins_pct": round(float((means_pp < -rope_pp).mean() * 100.0), 1),
    }


def mcnemar_pair(
    name_a: str,
    name_b: str,
    gold: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict:
    """Exact paired McNemar's test + continuity-corrected chi2 + paired bootstrap 95% CI & ROPE (±0.5pp)."""
    gold = np.asarray(gold, dtype=int)
    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    ca = pred_a == gold
    cb = pred_b == gold
    n11 = int((ca & cb).sum())
    n00 = int(((~ca) & (~cb)).sum())
    n10 = int((ca & (~cb)).sum())  # A right, B wrong
    n01 = int(((~ca) & cb).sum())  # A wrong, B right
    n_disc = n10 + n01
    if n_disc == 0:
        exact_p = 1.0
        chi2_stat = 0.0
        chi2_p = 1.0
    else:
        exact_p = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
        chi2_stat = float((abs(n10 - n01) - 1) ** 2 / n_disc)
        chi2_p = float(1.0 - chi2.cdf(chi2_stat, df=1))
    diff_pp = float((ca.mean() - cb.mean()) * 100.0)
    boot = paired_bootstrap_diff_stats(ca, cb, rope_pp=0.50)
    agreement = float((pred_a == pred_b).mean() * 100.0)
    return {
        "model_a": name_a,
        "model_b": name_b,
        "n": int(len(gold)),
        "acc_a_pct": round(float(ca.mean() * 100.0), 2),
        "acc_b_pct": round(float(cb.mean() * 100.0), 2),
        "diff_a_minus_b_pp": round(diff_pp, 2),
        "diff_ci95_lo_pp": boot["ci_lo"],
        "diff_ci95_hi_pp": boot["ci_hi"],
        "rope_pp": boot["rope_pp"],
        "rope_p_a_wins_pct": boot["rope_p_a_wins_pct"],
        "rope_p_tie_pct": boot["rope_p_tie_pct"],
        "rope_p_b_wins_pct": boot["rope_p_b_wins_pct"],
        "prediction_agreement_pct": round(agreement, 2),
        "both_correct": n11,
        "both_wrong": n00,
        "a_correct_b_wrong": n10,
        "a_wrong_b_correct": n01,
        "mcnemar_exact_p": exact_p,
        "mcnemar_chi2_cc": round(chi2_stat, 4),
        "mcnemar_chi2_p": chi2_p,
    }


def apply_holm_bonferroni(pairs: list[dict], p_key: str = "mcnemar_exact_p") -> None:
    """In-place Holm-Bonferroni family-wise error correction across pairwise tests."""
    m = len(pairs)
    order = sorted(range(m), key=lambda i: pairs[i][p_key])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, pairs[idx][p_key] * (m - rank))
        running_max = max(running_max, adj)
        pairs[idx]["holm_p"] = running_max
        pairs[idx]["sig_005_holm"] = bool(running_max < 0.05)


def compute_seed_flip_stats(pred_list: list[np.ndarray]) -> dict:
    """Fraction of examples whose predicted label varies across seeds."""
    arr = np.vstack([np.asarray(p, dtype=int) for p in pred_list])
    k, n = arr.shape
    any_flip = float((arr.max(axis=0) != arr.min(axis=0)).mean() * 100.0)
    pw_flips = []
    for i in range(k):
        for j in range(i + 1, k):
            pw_flips.append(float((arr[i] != arr[j]).mean() * 100.0))
    return {
        "seed_any_flip_pct": round(any_flip, 2),
        "seed_pairwise_flip_pct": round(float(np.mean(pw_flips)) if pw_flips else 0.0, 2),
    }


# ---------------------------------------------------------------------------
# Data loading & alignment check
# ---------------------------------------------------------------------------

def load_aligned_splits():
    df_train = pd.read_parquet(PART2_RES / "imdb_train_clean.parquet")
    df_val = pd.read_parquet(PART2_RES / "imdb_val_clean.parquet")
    df_test = pd.read_parquet(PART2_RES / "imdb_test_clean.parquet")
    test_4k_idx = np.load(TASK1_DIR / "test_4k_indices.npy")
    df_test_4k = df_test.loc[test_4k_idx].copy()

    # Verify exact bit-for-bit alignment with Task 1 & Task 2 LLM test_4k runs
    q_ref = json.loads(LLM_RUN_FILES["qwen_2shot_greedy"].read_text(encoding="utf-8"))
    l_ref = json.loads(LLM_RUN_FILES["qwen_lora_12k_0shot"].read_text(encoding="utf-8"))
    assert np.array_equal(test_4k_idx, q_ref["predictions"]["indices"]), "test_4k indices mismatch with Task 1!"
    assert np.array_equal(test_4k_idx, l_ref["predictions"]["indices"]), "test_4k indices mismatch with Task 2!"
    assert np.array_equal(df_test_4k["label"].to_numpy(), q_ref["predictions"]["gold"]), "gold labels mismatch!"
    assert np.array_equal(df_test_4k["label"].to_numpy(), l_ref["predictions"]["gold"]), "Task 2 gold mismatch!"

    wc_4k = q_ref["predictions"]["word_count"]
    wc_q_4k = q_ref["predictions"]["wc_quartile"]
    assert np.array_equal(df_test_4k["text_clean"].str.split().str.len().to_numpy(), wc_4k), "word_count mismatch!"

    return df_train, df_val, df_test, df_test_4k, test_4k_idx, wc_4k, wc_q_4k


# ---------------------------------------------------------------------------
# Project 1: BPE-5000 TF-IDF + 1-Layer SparseMLP
# ---------------------------------------------------------------------------

class P1ReviewHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        self.parts.append(" ")

    def handle_endtag(self, tag) -> None:
        self.parts.append(" ")

    def handle_data(self, data) -> None:
        self.parts.append(data)


def p1_normalize_review(text: str) -> str:
    """Verbatim copy of part1/project.ipynb normalize_review."""
    parser = P1ReviewHTMLParser()
    parser.feed(text)
    parser.close()
    text = "".join(parser.parts)
    text = re.sub(
        r"[^\W\d_]+(?:['’][^\W\d_]+)*",
        lambda match: match[0] if match[0].isupper() else match[0].lower(),
        text,
    )
    return " ".join(text.split())


def train_and_eval_p1(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test_4k: pd.DataFrame,
    test_4k_idx: np.ndarray,
    wc_4k: list[int],
    wc_q_4k: list[str],
    seeds: list[int],
    force: bool = False,
) -> list[dict]:
    print("\n" + "=" * 72)
    print("PROJECT 1: BPE-5000 TF-IDF + 1-Layer SparseMLP (Full Train, 3 Seeds)")
    print("=" * 72)

    todo_seeds = []
    cached_runs = {}
    for seed in seeds:
        run_file = RUNS_DIR / f"p1_tfidf_mlp_test4k_seed{seed}.json"
        if run_file.exists() and not force:
            data = json.loads(run_file.read_text(encoding="utf-8"))
            if np.array_equal(data["predictions"]["indices"], test_4k_idx):
                print(
                    f"  [CACHED] p1_tfidf_mlp seed={seed}: "
                    f"val={data['val_2k_metrics']['accuracy_pct']:.2f}%, "
                    f"test4k={data['metrics']['accuracy_pct']:.2f}% "
                    f"({data['metrics']['eval_reviews_per_sec']:.0f} rev/s)"
                )
                cached_runs[seed] = data
                continue
        todo_seeds.append(seed)

    if not todo_seeds:
        return [cached_runs[s] for s in seeds]

    tok_path = PART1_RES / "BPE_tokenizer_imdb_vs_5000_mf_2.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    vocab_size = len(tokenizer.get_vocab())
    assert vocab_size == 5000, f"Unexpected BPE vocab size: {vocab_size}"
    print(f"Loaded BPE tokenizer ({vocab_size:,} tokens) from {tok_path.name}")

    # Strict featurization ordering: normalize & fit TF-IDF strictly on df_train
    t_prep0 = time.perf_counter()
    train_texts = [p1_normalize_review(t) for t in df_train["text"].tolist()]
    train_labels = df_train["label"].astype(int).tolist()
    val_texts = [p1_normalize_review(t) for t in df_val["text"].tolist()]
    val_labels = df_val["label"].astype(int).tolist()
    raw_test_4k_texts = df_test_4k["text"].tolist()
    test_4k_labels = df_test_4k["label"].astype(int).to_numpy()

    t_vec0 = time.perf_counter()
    vectorizer = TfidfVectorizer(
        analyzer=lambda text: tokenizer.encode(text).ids,
        vocabulary=range(vocab_size),
        lowercase=False,
        dtype=np.float32,
    )
    X_train_sparse = vectorizer.fit_transform(train_texts).tocsr()
    feature_fit_sec = time.perf_counter() - t_vec0
    X_val_sparse = vectorizer.transform(val_texts).tocsr()
    prep_train_sec = time.perf_counter() - t_prep0
    print(
        f"TF-IDF fitted strictly on {len(train_texts):,} train reviews: "
        f"shape={X_train_sparse.shape}, nnz={X_train_sparse.nnz:,} "
        f"(tfidf_fit={feature_fit_sec:.2f}s, total_prep={prep_train_sec:.2f}s)"
    )

    val_loader = DataLoader(
        smlp.SparseDataset(X_val_sparse, val_labels),
        batch_size=P1_MLP_ARGS["batch_size"],
        shuffle=False,
        collate_fn=smlp.sparse_collate,
    )

    device = torch.device("cpu")
    cpu_brand = get_cpu_brand()
    criterion = nn.NLLLoss()
    tokenizer_disk_mb = dir_size_mb(tok_path)

    for seed in todo_seeds:
        print(f"\n--- Training P1 TF-IDF MLP (seed={seed}) on {len(train_labels):,} reviews ---")
        torch.manual_seed(seed)
        np.random.seed(seed)

        train_gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            smlp.SparseDataset(X_train_sparse, train_labels),
            batch_size=P1_MLP_ARGS["batch_size"],
            shuffle=True,
            generator=train_gen,
            collate_fn=smlp.sparse_collate,
        )

        model = smlp.SparseMLP(
            input_dim=vocab_size,
            hidden_dim=P1_MLP_ARGS["hidden_dim"],
            num_classes=2,
            dropout=P1_MLP_ARGS["dropout"],
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=P1_MLP_ARGS["learning_rate"],
            weight_decay=P1_MLP_ARGS["weight_decay"],
        )

        num_params = sum(p.numel() for p in model.parameters())
        num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        best_val_loss = float("inf")
        stop_ref_loss = float("inf")
        best_epoch = 0
        best_state = None
        epochs_no_imp = 0
        history = []

        t_tr0 = time.perf_counter()
        for epoch in range(1, P1_MLP_ARGS["num_epochs"] + 1):
            te0 = time.perf_counter()
            tr_m = smlp.train_one_epoch(model, train_loader, optimizer, criterion, device)
            va_m, _ = smlp.evaluate(model, val_loader, criterion, device)
            ep_sec = time.perf_counter() - te0

            improved_best = va_m["loss"] <= best_val_loss
            if improved_best:
                best_val_loss = va_m["loss"]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if va_m["loss"] < stop_ref_loss - P1_MLP_ARGS["min_delta"]:
                stop_ref_loss = va_m["loss"]
                epochs_no_imp = 0
            else:
                epochs_no_imp += 1

            history.append({
                "epoch": epoch,
                "train_loss": round(tr_m["loss"], 5),
                "train_acc": round(tr_m["accuracy"], 5),
                "val_loss": round(va_m["loss"], 5),
                "val_acc": round(va_m["accuracy"], 5),
                "seconds": round(ep_sec, 2),
            })
            if epoch == 1 or epoch % 5 == 0 or improved_best:
                mark = " *" if improved_best else ""
                print(
                    f"  ep {epoch:02d} | tr_loss={tr_m['loss']:.4f} tr_acc={tr_m['accuracy']:.4f} | "
                    f"val_loss={va_m['loss']:.4f} val_acc={va_m['accuracy']:.4f}{mark} ({ep_sec:.1f}s)"
                )
            if epochs_no_imp >= P1_MLP_ARGS["patience"]:
                print(f"  Early stopping at epoch {epoch} (best_epoch={best_epoch}, val_loss={best_val_loss:.4f})")
                break

        train_sec = time.perf_counter() - t_tr0
        assert best_state is not None
        model.load_state_dict(best_state)

        # Save model checkpoint + metadata
        m_dir = MODELS_DIR / "p1_tfidf_mlp" / f"seed-{seed}"
        m_dir.mkdir(parents=True, exist_ok=True)
        pt_path = m_dir / "model.pt"
        torch.save(best_state, pt_path)
        (m_dir / "model.json").write_text(
            json.dumps(
                {
                    "input_dim": vocab_size,
                    "hidden_dim": P1_MLP_ARGS["hidden_dim"],
                    "num_classes": 2,
                    "dropout": P1_MLP_ARGS["dropout"],
                    "hidden_layers": 1,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        model_disk_mb = dir_size_mb(pt_path)

        # Final val_2k check
        val_m_final, val_preds = smlp.evaluate(model, val_loader, criterion, device)
        val_metrics = {
            "n": len(val_labels),
            "accuracy_pct": round(val_m_final["accuracy"] * 100.0, 2),
            "loss": round(val_m_final["loss"], 5),
            "macro_f1_pct": round(float(f1_score(val_labels, val_preds, average="macro")) * 100.0, 2),
        }

        # End-to-end 4k test inference timing (normalize + BPE TF-IDF transform + forward pass)
        t_inf_e2e0 = time.perf_counter()
        test_norm = [p1_normalize_review(t) for t in raw_test_4k_texts]
        X_test_sparse = vectorizer.transform(test_norm).tocsr()
        t_fwd0 = time.perf_counter()
        test_loader = DataLoader(
            smlp.SparseDataset(X_test_sparse, [0] * len(test_norm)),
            batch_size=P1_MLP_ARGS["batch_size"],
            shuffle=False,
            collate_fn=smlp.sparse_collate,
        )
        model.eval()
        all_probs = []
        with torch.no_grad():
            for xb, _ in test_loader:
                logp = model(xb.to(device))
                all_probs.append(logp.exp().cpu().numpy())
        probs = np.vstack(all_probs)
        fwd_sec = time.perf_counter() - t_fwd0
        e2e_sec = time.perf_counter() - t_inf_e2e0

        preds = probs.argmax(axis=1).astype(int)
        metrics = compute_classification_metrics(test_4k_labels, preds, wc_q_4k, eval_wall_time_sec=e2e_sec)
        metrics["eval_forward_only_sec"] = round(fwd_sec, 4)
        metrics["eval_forward_only_rev_per_sec"] = round(len(test_norm) / max(fwd_sec, 1e-9), 2)
        metrics["eval_preprocess_transform_sec"] = round(e2e_sec - fwd_sec, 4)

        payload = {
            "run_id": f"p1_tfidf_mlp_test4k_seed{seed}",
            "project": "Project 1",
            "model_key": "p1_tfidf_mlp",
            "model_name": "P1: BPE-5k TF-IDF + 1-Layer MLP",
            "seed": seed,
            "device": str(device),
            "hardware": f"{cpu_brand} (CPU, {torch.get_num_threads()} threads)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hyperparams": {**P1_MLP_ARGS, "vocab_size": vocab_size, "tokenizer": tok_path.name},
            "training": {
                "train_size": len(train_labels),
                "val_size": len(val_labels),
                "total_params": int(num_params),
                "trainable_params": int(num_trainable),
                "trainable_pct": 100.0,
                "model_disk_mb": round(model_disk_mb, 3),
                "tokenizer_disk_mb": round(tokenizer_disk_mb, 3),
                "total_artifact_mb": round(model_disk_mb + tokenizer_disk_mb, 3),
                "epochs_run": len(history),
                "best_epoch": best_epoch,
                "best_val_loss": round(best_val_loss, 5),
                "feature_fit_sec": round(feature_fit_sec, 2),
                "prep_train_sec": round(prep_train_sec, 2),
                "train_time_sec": round(train_sec, 2),
                "total_fit_time_sec": round(prep_train_sec + train_sec, 2),
                "peak_rss_mb": round(get_peak_rss_mb(), 1),
                "history": history,
            },
            "val_2k_metrics": val_metrics,
            "metrics": metrics,
            "predictions": {
                "indices": test_4k_idx.tolist(),
                "gold": test_4k_labels.tolist(),
                "pred": preds.tolist(),
                "prob_positive": [round(float(p), 6) for p in probs[:, 1]],
                "word_count": wc_4k,
                "wc_quartile": wc_q_4k,
            },
        }
        atomic_write_json(RUNS_DIR / f"p1_tfidf_mlp_test4k_seed{seed}.json", payload)
        cached_runs[seed] = payload
        print(
            f"  [DONE] P1 seed={seed}: val={val_metrics['accuracy_pct']:.2f}% | "
            f"test4k={metrics['accuracy_pct']:.2f}% (F1={metrics['macro_f1_pct']:.2f}%) | "
            f"train={train_sec:.1f}s | test4k_e2e={e2e_sec:.2f}s ({metrics['eval_reviews_per_sec']:.0f} rev/s)"
        )

    return [cached_runs[s] for s in seeds]


# ---------------------------------------------------------------------------
# Project 2: Step-4 BiLSTM (fine-tuned fastText-300d, mean+max, clip, fulltok 512)
# ---------------------------------------------------------------------------

def load_fasttext300_cached() -> p2_clslib.PretrainedEmbeddings:
    cache_file = PART2_RES / "emb_cache" / "fasttext-300d.npz"
    if not cache_file.exists():
        raise FileNotFoundError(f"Missing cached fastText embeddings: {cache_file}")
    data = np.load(cache_file, allow_pickle=True)
    words = data["words"].tolist()
    vectors = data["vectors"]
    emb = object.__new__(p2_clslib.PretrainedEmbeddings)
    emb.vocab = p2_clslib.Vocabulary(init=words, default="<unk>", frozen=True)
    emb.vectors = vectors
    emb.num_dims = int(vectors.shape[1])
    emb.unk_token = "<unk>"
    emb.pad_token = "<pad>"
    return emb


def clean_ptb_tokens(text: str) -> list[str]:
    text = text.lower().replace("\x96", " - ").replace("\x97", " - ").replace("--", " - ")
    return nltk.tokenize.word_tokenize(text, language="english")


class CoherentImdbFullSeqTokenizer(p2_clslib.Tokenizer):
    """Exact Project 2 Step-4 tokenizer (remove_punct=False, remove_stopwords=False)."""

    def __init__(self, vocab: p2_clslib.Vocabulary, ptb_map: dict[str, list[str]] | None = None):
        self.vocab = vocab
        self.has_nt = "n't" in vocab
        self.ptb_map = ptb_map
        self._id_cache: dict[str, list[int]] = {}

    def tokens(self, text: str) -> list[str]:
        base_toks = self.ptb_map.get(text) if self.ptb_map is not None else None
        if base_toks is None:
            base_toks = clean_ptb_tokens(text)
        out = []
        for tok in base_toks:
            if tok in ("``", "''") and tok not in self.vocab and '"' in self.vocab:
                tok = '"'
            elif tok == "n't" and not self.has_nt:
                tok = "not"
            if tok not in self.vocab and any(sep in tok for sep in ("-", "/", ".")):
                sub_parts = [p for p in re.split(r"[-/.]+", tok) if p]
                if len(sub_parts) > 1:
                    out.extend(sub_parts)
                    continue
            out.append(tok)
        return out

    def ids(self, text: str) -> list[int]:
        cached = self._id_cache.get(text)
        if cached is None:
            cached = [self.vocab.index(t) for t in self.tokens(text)]
            if not cached:
                cached = [self.vocab.default_index]
            self._id_cache[text] = cached
        return cached


def train_and_eval_p2(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    df_test_4k: pd.DataFrame,
    test_4k_idx: np.ndarray,
    wc_4k: list[int],
    wc_q_4k: list[str],
    seeds: list[int],
    force: bool = False,
) -> list[dict]:
    print("\n" + "=" * 72)
    print("PROJECT 2: Step-4 BiLSTM + Fine-tuned fastText-300d (Full Train, 3 Seeds)")
    print("=" * 72)

    todo_seeds = []
    cached_runs = {}
    for seed in seeds:
        run_file = RUNS_DIR / f"p2_bilstm_ft300_test4k_seed{seed}.json"
        if run_file.exists() and not force:
            data = json.loads(run_file.read_text(encoding="utf-8"))
            if np.array_equal(data["predictions"]["indices"], test_4k_idx):
                print(
                    f"  [CACHED] p2_bilstm_ft300 seed={seed}: "
                    f"val={data['val_2k_metrics']['accuracy_pct']:.2f}%, "
                    f"test4k={data['metrics']['accuracy_pct']:.2f}% "
                    f"({data['metrics']['eval_reviews_per_sec']:.0f} rev/s)"
                )
                cached_runs[seed] = data
                continue
        todo_seeds.append(seed)

    if not todo_seeds:
        return [cached_runs[s] for s in seeds]

    t_setup0 = time.perf_counter()
    print("Loading fastText-300d cache and PTB token cache from part2/results/sentiment/...")
    fasttext300 = load_fasttext300_cached()
    ptb_cache_path = PART2_RES / "ptb_tokens_cache.pkl"
    with open(ptb_cache_path, "rb") as f:
        ptb_map = pickle.load(f)["ptb"]

    all_imdb_texts = (
        df_train["text_clean"].tolist()
        + df_val["text_clean"].tolist()
        + df_test["text_clean"].tolist()
    )
    full_tok_all = CoherentImdbFullSeqTokenizer(fasttext300.vocab, ptb_map=ptb_map)
    ft300_imdb_fullseq = recurrent.corpus_embeddings(fasttext300, full_tok_all, all_imdb_texts)

    vocab_size = len(ft300_imdb_fullseq.vocab)
    print(f"Built compact IMDB fastText-300d table: {vocab_size:,} rows in {time.perf_counter() - t_setup0:.1f}s")
    assert 95000 <= vocab_size <= 105000, f"Unexpected IMDB fastText vocab size: {vocab_size}"

    # Verify exact vector equivalence against the full 830k fastText table on test_4k
    base_tok_cached = CoherentImdbFullSeqTokenizer(ft300_imdb_fullseq.vocab, ptb_map=ptb_map)
    n_eq = recurrent.check_same_tokenization(
        full_tok_all, fasttext300, base_tok_cached, ft300_imdb_fullseq, df_test_4k["text_clean"].tolist()
    )
    print(f"Verified 100% identical tokens & vectors vs full 830k fastText table on all {n_eq:,} test_4k reviews")
    del fasttext300, full_tok_all
    gc.collect()

    tok_train_val = recurrent.TruncatedTokenizer(base_tok_cached, P2_MAX_TOKENS)

    t_enc0 = time.perf_counter()
    train_ids = [tok_train_val.ids(t) for t in df_train["text_clean"].tolist()]
    train_labels = df_train["label"].astype(int).tolist()
    es_ids = [tok_train_val.ids(t) for t in df_val["text_clean"].tolist()]
    es_labels = df_val["label"].astype(int).tolist()
    test_4k_texts_clean = df_test_4k["text_clean"].tolist()
    test_4k_labels = df_test_4k["label"].astype(int).to_numpy()
    test_4k_ids_cached = [tok_train_val.ids(t) for t in test_4k_texts_clean]
    encode_sec = time.perf_counter() - t_enc0
    setup_total_sec = time.perf_counter() - t_setup0
    print(f"Tokenized train/val/test4k in {encode_sec:.1f}s (total setup {setup_total_sec:.1f}s)")

    # Uncached tokenizer for honest end-to-end 4k test tokenization timing
    uncached_base_tok = CoherentImdbFullSeqTokenizer(ft300_imdb_fullseq.vocab, ptb_map=None)
    uncached_tok = recurrent.TruncatedTokenizer(uncached_base_tok, P2_MAX_TOKENS)
    t_tok_raw0 = time.perf_counter()
    test_4k_ids_fresh = [uncached_tok.ids(t) for t in test_4k_texts_clean]
    test_4k_tokenize_sec = time.perf_counter() - t_tok_raw0
    assert test_4k_ids_fresh == test_4k_ids_cached, "Uncached vs cached tokenization mismatch!"
    print(f"Fresh uncached tokenization of 4,000 test reviews took {test_4k_tokenize_sec:.2f}s")

    pad_id = ft300_imdb_fullseq.vocab.index(ft300_imdb_fullseq.pad_token)
    device = torch.device("cpu")
    cpu_brand = get_cpu_brand()

    for seed in todo_seeds:
        print(f"\n--- Training P2 Step-4 BiLSTM (seed={seed}) on {len(train_labels):,} reviews (CPU) ---")
        np.random.seed(seed)
        model = recurrent.build_model(
            embedding_matrix=ft300_imdb_fullseq.vectors,
            freeze_embeddings=False,
            pad_id=pad_id,
            num_classes=2,
            enc_kwargs=P2_ENC_KWARGS,
            regressor_kwargs=P2_REGRESSOR_KWARGS,
            init_seed=seed,
        )
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        non_emb_params = sum(
            p.numel()
            for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith("encoder.embedding")
        )

        t_tr0 = time.perf_counter()
        model, history, best_epoch, epochs_run = recurrent.train_lstm(
            model=model,
            train_ids=train_ids,
            train_labels=train_labels,
            es_ids=es_ids,
            es_labels=es_labels,
            pad_id=pad_id,
            opt_kwargs=P2_OPT_KWARGS,
            shuffle_seed=seed,
            device=device,
            log=print,
        )
        train_sec = time.perf_counter() - t_tr0

        # Save model checkpoint + metadata
        m_dir = MODELS_DIR / "p2_bilstm_ft300" / f"seed-{seed}"
        m_dir.mkdir(parents=True, exist_ok=True)
        pt_path = m_dir / "model.pt"
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, pt_path)
        (m_dir / "model.json").write_text(
            json.dumps(
                {
                    "enc_type": "lstm-meanmax",
                    "enc_kwargs": {**P2_ENC_KWARGS, "freeze_embeddings": False, "padding_idx": pad_id},
                    "regressor_kwargs": {**P2_REGRESSOR_KWARGS, "num_classes": 2},
                    "max_tokens": P2_MAX_TOKENS,
                    "vocab_size": vocab_size,
                    "emb_dim": 300,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        model_disk_mb = dir_size_mb(pt_path)

        # Final val_2k check
        val_logp = recurrent.predict_logprobs_ids(model, es_ids, P2_OPT_KWARGS["batch_size"], pad_id, device)
        val_preds = val_logp.argmax(axis=1)
        val_loss = float(-val_logp[np.arange(len(es_labels)), es_labels].astype(np.float64).mean())
        val_metrics = {
            "n": len(es_labels),
            "accuracy_pct": round(float(accuracy_score(es_labels, val_preds)) * 100.0, 2),
            "loss": round(val_loss, 5),
            "macro_f1_pct": round(float(f1_score(es_labels, val_preds, average="macro")) * 100.0, 2),
        }

        # 4k test forward pass + end-to-end serving time (fresh tokenization + forward)
        t_fwd0 = time.perf_counter()
        test_logp = recurrent.predict_logprobs_ids(model, test_4k_ids_fresh, P2_OPT_KWARGS["batch_size"], pad_id, device)
        fwd_sec = time.perf_counter() - t_fwd0
        e2e_sec = test_4k_tokenize_sec + fwd_sec

        preds = test_logp.argmax(axis=1).astype(int)
        prob_pos = np.exp(test_logp[:, 1])
        metrics = compute_classification_metrics(test_4k_labels, preds, wc_q_4k, eval_wall_time_sec=e2e_sec)
        metrics["eval_forward_only_sec"] = round(fwd_sec, 4)
        metrics["eval_forward_only_rev_per_sec"] = round(len(test_4k_ids_fresh) / max(fwd_sec, 1e-9), 2)
        metrics["eval_tokenize_sec"] = round(test_4k_tokenize_sec, 4)

        payload = {
            "run_id": f"p2_bilstm_ft300_test4k_seed{seed}",
            "project": "Project 2",
            "model_key": "p2_bilstm_ft300",
            "model_name": "P2: Step-4 BiLSTM + Fine-tuned fastText-300d",
            "seed": seed,
            "device": str(device),
            "hardware": f"{cpu_brand} (CPU, {torch.get_num_threads()} threads)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hyperparams": {
                "enc_kwargs": {**P2_ENC_KWARGS, "freeze_embeddings": False, "padding_idx": pad_id},
                "regressor_kwargs": {**P2_REGRESSOR_KWARGS, "num_classes": 2},
                "opt_kwargs": P2_OPT_KWARGS,
                "max_tokens": P2_MAX_TOKENS,
                "vocab_size": vocab_size,
                "emb_dim": 300,
            },
            "training": {
                "train_size": len(train_labels),
                "val_size": len(es_labels),
                "total_params": int(total_params),
                "trainable_params": int(trainable_params),
                "non_embedding_params": int(non_emb_params),
                "trainable_pct": 100.0,
                "model_disk_mb": round(model_disk_mb, 2),
                "total_artifact_mb": round(model_disk_mb, 2),
                "epochs_run": int(epochs_run),
                "best_epoch": int(best_epoch),
                "best_val_loss": round(val_loss, 5),
                "setup_time_sec": round(setup_total_sec, 2),
                "train_time_sec": round(train_sec, 2),
                "total_fit_time_sec": round(train_sec, 2),
                "peak_rss_mb": round(get_peak_rss_mb(), 1),
                "history": history,
            },
            "val_2k_metrics": val_metrics,
            "metrics": metrics,
            "predictions": {
                "indices": test_4k_idx.tolist(),
                "gold": test_4k_labels.tolist(),
                "pred": preds.tolist(),
                "prob_positive": [round(float(p), 6) for p in prob_pos],
                "word_count": wc_4k,
                "wc_quartile": wc_q_4k,
            },
        }
        atomic_write_json(RUNS_DIR / f"p2_bilstm_ft300_test4k_seed{seed}.json", payload)
        cached_runs[seed] = payload
        print(
            f"  [DONE] P2 seed={seed}: best_ep={best_epoch}/{epochs_run} | val={val_metrics['accuracy_pct']:.2f}% | "
            f"test4k={metrics['accuracy_pct']:.2f}% (F1={metrics['macro_f1_pct']:.2f}%) | "
            f"train={train_sec:.1f}s | test4k_e2e={e2e_sec:.2f}s ({metrics['eval_reviews_per_sec']:.0f} rev/s)"
        )
        del model
        gc.collect()

    return [cached_runs[s] for s in seeds]


# ---------------------------------------------------------------------------
# Unified Task 3 Summary & Statistical Analysis
# ---------------------------------------------------------------------------

def build_summary(p1_runs: list[dict], p2_runs: list[dict], wc_q_4k: list[str]) -> dict:
    print("\n" + "=" * 72)
    print("BUILDING UNIFIED TASK 3 SUMMARY (ALL MODELS ON EXACT 4,000 TEST REVIEWS)")
    print("=" * 72)

    llm_data = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in LLM_RUN_FILES.items()}
    gold = np.asarray(llm_data["qwen_2shot_greedy"]["predictions"]["gold"], dtype=int)
    indices = np.asarray(llm_data["qwen_2shot_greedy"]["predictions"]["indices"], dtype=int)

    # Sanity-check exact alignment across all runs
    for r in p1_runs + p2_runs + list(llm_data.values()):
        assert np.array_equal(r["predictions"]["indices"], indices)
        assert np.array_equal(r["predictions"]["gold"], gold)

    # Helper to aggregate multi-seed or single-seed systems
    def summarize_system(
        key: str,
        label: str,
        short_label: str,
        stage: str,
        paradigm: str,
        runs: list[dict],
        primary_idx: int,
        compute_info: dict,
    ) -> tuple[dict, np.ndarray]:
        preds_per_seed = [np.asarray(r["predictions"]["pred"], dtype=int) for r in runs]
        m_per_seed = [
            compute_classification_metrics(
                gold,
                p,
                wc_q_4k,
                eval_wall_time_sec=r["metrics"].get("eval_wall_time_sec", r["metrics"].get("wall_time_sec")),
            )
            for p, r in zip(preds_per_seed, runs)
        ]

        accs = [m["accuracy_pct"] for m in m_per_seed]
        f1s = [m["macro_f1_pct"] for m in m_per_seed]
        invs = [m["invalid_pct"] for m in m_per_seed]
        pos_pcts = [m["pred_pos_pct"] for m in m_per_seed]
        speeds = [m["eval_reviews_per_sec"] for m in m_per_seed]
        times = [m["eval_wall_time_sec"] for m in m_per_seed]

        # Select median-accuracy seed for multi-seed systems so paired tests match the multi-seed mean
        if primary_idx is None:
            order = sorted(range(len(accs)), key=lambda i: accs[i])
            primary_idx = order[len(order) // 2]
        primary_seed_val = runs[primary_idx].get("seed", 0)
        primary_pred = preds_per_seed[primary_idx]
        primary_m = m_per_seed[primary_idx]
        ci_lo, ci_hi = bootstrap_accuracy_ci(primary_pred == gold)
        flip_stats = compute_seed_flip_stats(preds_per_seed) if len(runs) > 1 else {
            "seed_any_flip_pct": 0.0,
            "seed_pairwise_flip_pct": 0.0,
        }

        # Mean quartile accuracy across seeds
        q_summary = {}
        for q in QUARTILE_LABELS:
            q_vals = [m["by_length_quartile"][q]["accuracy_pct"] for m in m_per_seed]
            q_summary[q] = {
                "mean_pct": round(float(np.mean(q_vals)), 2),
                "std_pct": round(float(np.std(q_vals, ddof=1)), 3) if len(q_vals) > 1 else 0.0,
                "primary_pct": primary_m["by_length_quartile"][q]["accuracy_pct"],
            }

        # Optional soft-vote ensemble check for multi-seed neural baselines
        ens_acc_pct = None
        if len(runs) > 1 and "prob_positive" in runs[0]["predictions"]:
            avg_prob = np.mean([r["predictions"]["prob_positive"] for r in runs], axis=0)
            ens_preds = (avg_prob >= 0.5).astype(int)
            ens_acc_pct = round(float((ens_preds == gold).mean() * 100.0), 2)

        row = {
            "key": key,
            "label": label,
            "short_label": short_label,
            "stage": stage,
            "paradigm": paradigm,
            "n_seeds": len(runs),
            "primary_seed": primary_seed_val,
            "acc_mean_pct": round(float(np.mean(accs)), 2),
            "acc_std_pct": round(float(np.std(accs, ddof=1)), 3) if len(accs) > 1 else 0.0,
            "acc_per_seed_pct": accs,
            "primary_acc_pct": primary_m["accuracy_pct"],
            "acc_se_pct": primary_m["accuracy_se_pct"],
            "boot_ci95_lo_pct": ci_lo,
            "boot_ci95_hi_pct": ci_hi,
            "macro_f1_mean_pct": round(float(np.mean(f1s)), 2),
            "macro_f1_primary_pct": primary_m["macro_f1_pct"],
            "invalid_mean_pct": round(float(np.mean(invs)), 3),
            "pred_pos_mean_pct": round(float(np.mean(pos_pcts)), 2),
            "calib_bias_pp": round(float(np.mean(pos_pcts) - 50.20), 2),
            "seed_any_flip_pct": flip_stats["seed_any_flip_pct"],
            "seed_pairwise_flip_pct": flip_stats["seed_pairwise_flip_pct"],
            "ensemble_3seed_acc_pct": ens_acc_pct,
            "primary_errors": primary_m["errors"],
            "primary_cm": primary_m["confusion_matrix"],
            "eval_wall_time_sec": round(float(np.mean(times)), 2),
            "eval_reviews_per_sec": round(float(np.mean(speeds)), 2),
            "ms_per_review": round(1000.0 / max(float(np.mean(speeds)), 1e-9), 2),
            "quartiles": q_summary,
            "compute": compute_info,
        }
        return row, primary_pred

    # Build compute profiles from real logged artifacts
    p1_train_times = [r["training"]["train_time_sec"] for r in p1_runs]
    p2_train_times = [r["training"]["train_time_sec"] for r in p2_runs]
    lora_tr = llm_data["qwen_lora_12k_0shot"]["training"]

    systems_spec = [
        (
            "p1_tfidf_mlp",
            "P1: BPE-5k TF-IDF + 1-Layer MLP",
            "P1: TF-IDF MLP",
            "Project 1",
            "Sparse Classical + Shallow NN",
            p1_runs,
            None,
            {
                "hardware": p1_runs[0]["hardware"],
                "gpu_required": False,
                "total_params": p1_runs[0]["training"]["total_params"],
                "trainable_params": p1_runs[0]["training"]["trainable_params"],
                "train_reviews": p1_runs[0]["training"]["train_size"],
                "train_time_sec_single": round(float(np.mean(p1_train_times)), 1),
                "train_time_std_sec": round(float(np.std(p1_train_times, ddof=1)), 1),
                "artifact_disk_mb": p1_runs[0]["training"]["total_artifact_mb"],
                "base_model_gb": 0.0,
                "peak_memory_gb": round(p1_runs[0]["training"]["peak_rss_mb"] / 1024.0, 2),
                "memory_type": "CPU RAM (RSS)",
                "eval_forward_only_rev_per_sec": round(
                    float(np.mean([r["metrics"]["eval_forward_only_rev_per_sec"] for r in p1_runs])), 1
                ),
            },
        ),
        (
            "p2_bilstm_ft300",
            "P2: Step-4 BiLSTM + fastText-300d",
            "P2: Step-4 BiLSTM",
            "Project 2",
            "Static Embeddings + Recurrent NN",
            p2_runs,
            None,
            {
                "hardware": p2_runs[0]["hardware"],
                "gpu_required": False,
                "total_params": p2_runs[0]["training"]["total_params"],
                "trainable_params": p2_runs[0]["training"]["trainable_params"],
                "non_embedding_params": p2_runs[0]["training"]["non_embedding_params"],
                "train_reviews": p2_runs[0]["training"]["train_size"],
                "train_time_sec_single": round(float(np.mean(p2_train_times)), 1),
                "train_time_std_sec": round(float(np.std(p2_train_times, ddof=1)), 1),
                "artifact_disk_mb": p2_runs[0]["training"]["total_artifact_mb"],
                "base_model_gb": 0.94,  # fasttext-300d.npz cache (full 830k table on disk)
                "peak_memory_gb": round(p2_runs[0]["training"]["peak_rss_mb"] / 1024.0, 2),
                "memory_type": "CPU RAM (RSS)",
                "eval_forward_only_rev_per_sec": round(
                    float(np.mean([r["metrics"]["eval_forward_only_rev_per_sec"] for r in p2_runs])), 1
                ),
            },
        ),
        (
            "granite_2shot_ibm",
            "P3 Task 1: Granite-4.2-3B (2-shot, IBM preset)",
            "Granite-3B (2-shot, T=1)",
            "Project 3 (Task 1)",
            "LLM Few-Shot Prompting (Stochastic)",
            [llm_data["granite_2shot_ibm_s0"], llm_data["granite_2shot_ibm_s1"], llm_data["granite_2shot_ibm_s2"]],
            None,
            {
                "hardware": "NVIDIA A100-SXM4-40GB (vLLM BF16)",
                "gpu_required": True,
                "total_params": 3_400_000_000,  # ~3.4B (6.85 GiB BF16 weights)
                "trainable_params": 0,
                "train_reviews": 0,
                "train_time_sec_single": 0.0,
                "train_time_std_sec": 0.0,
                "artifact_disk_mb": 0.0,
                "base_model_gb": 6.85,
                "peak_memory_gb": 34.68,
                "memory_type": "GPU VRAM (vLLM pool + KV)",
                "model_load_sec": 68.2,
            },
        ),
        (
            "granite_2shot_greedy",
            "P3 Task 1: Granite-4.2-3B (2-shot, greedy)",
            "Granite-3B (2-shot)",
            "Project 3 (Task 1)",
            "LLM Few-Shot Prompting (Greedy)",
            [llm_data["granite_2shot_greedy"]],
            0,
            {
                "hardware": "NVIDIA A100-SXM4-40GB (vLLM BF16)",
                "gpu_required": True,
                "total_params": 3_400_000_000,
                "trainable_params": 0,
                "train_reviews": 0,
                "train_time_sec_single": 0.0,
                "train_time_std_sec": 0.0,
                "artifact_disk_mb": 0.0,
                "base_model_gb": 6.85,
                "peak_memory_gb": 34.68,
                "memory_type": "GPU VRAM (vLLM pool + KV)",
                "model_load_sec": 68.2,
            },
        ),
        (
            "qwen_2shot_greedy",
            "P3 Task 1: Qwen3.5-4B (2-shot, greedy)",
            "Qwen3.5-4B (2-shot)",
            "Project 3 (Task 1)",
            "LLM Few-Shot Prompting (Greedy)",
            [llm_data["qwen_2shot_greedy"]],
            0,
            {
                "hardware": "NVIDIA A100-SXM4-40GB (vLLM BF16)",
                "gpu_required": True,
                "total_params": 4_226_984_960,
                "trainable_params": 0,
                "train_reviews": 0,
                "train_time_sec_single": 0.0,
                "train_time_std_sec": 0.0,
                "artifact_disk_mb": 0.0,
                "base_model_gb": 7.94,
                "peak_memory_gb": 34.10,
                "memory_type": "GPU VRAM (vLLM pool + KV)",
                "model_load_sec": 61.1,
            },
        ),
        (
            "qwen_lora_12k_0shot",
            "P3 Task 2: Qwen3.5-4B + LoRA (12k, 0-shot)",
            "Qwen3.5-4B + LoRA (0-shot)",
            "Project 3 (Task 2)",
            "LLM Parameter-Efficient Fine-Tuning",
            [llm_data["qwen_lora_12k_0shot"]],
            0,
            {
                "hardware": "NVIDIA A100-SXM4-40GB (HF BF16 train / vLLM eval)",
                "gpu_required": True,
                "total_params": int(lora_tr["total_params"]),
                "trainable_params": int(lora_tr["trainable_params"]),
                "train_reviews": 12000,
                "train_time_sec_single": round(float(lora_tr["train_time_sec"]), 1),
                "train_time_std_sec": 0.0,
                "artifact_disk_mb": round(float(lora_tr["adapter_size_mb"]), 2),
                "base_model_gb": 7.94,
                "peak_memory_gb": round(float(lora_tr["peak_vram_allocated_gb"]), 2),
                "peak_vram_reserved_gb": round(float(lora_tr["peak_vram_reserved_gb"]), 2),
                "memory_type": "GPU VRAM (HF alloc / 36.9 reserved)",
                "model_load_sec": 101.3,
            },
        ),
    ]

    summary_rows = []
    primary_preds = {}
    for spec in systems_spec:
        row, p_pred = summarize_system(*spec)
        summary_rows.append(row)
        primary_preds[row["key"]] = p_pred

    # 1. Pairwise McNemar matrix across the 5 main deterministic/primary systems
    #    (excluding Granite stochastic preset from the 5x5 core matrix, but also testing Granite greedy vs IBM preset!)
    core_keys = [
        "p1_tfidf_mlp",
        "p2_bilstm_ft300",
        "granite_2shot_greedy",
        "qwen_2shot_greedy",
        "qwen_lora_12k_0shot",
    ]
    key_to_short = {r["key"]: r["short_label"] for r in summary_rows}

    mcnemar_pairs = []
    for i in range(len(core_keys)):
        for j in range(i + 1, len(core_keys)):
            ka, kb = core_keys[j], core_keys[i]  # higher-stage minus lower-stage
            pair = mcnemar_pair(key_to_short[ka], key_to_short[kb], gold, primary_preds[ka], primary_preds[kb])
            pair["key_a"] = ka
            pair["key_b"] = kb
            mcnemar_pairs.append(pair)
    apply_holm_bonferroni(mcnemar_pairs)

    # Multi-seed robustness check: verify every P1/P2 seed vs every other model gives the same significance verdict
    multiseed_mcnemar_check = {}
    for m_key, m_runs in [("p1_tfidf_mlp", p1_runs), ("p2_bilstm_ft300", p2_runs)]:
        for target_key in core_keys:
            if target_key == m_key:
                continue
            target_runs = (
                p1_runs if target_key == "p1_tfidf_mlp"
                else p2_runs if target_key == "p2_bilstm_ft300"
                else [llm_data[target_key]]
            )
            diffs, pvals = [], []
            for r1 in m_runs:
                for r2 in target_runs:
                    res = mcnemar_pair(
                        target_key,
                        m_key,
                        gold,
                        np.asarray(r2["predictions"]["pred"], dtype=int),
                        np.asarray(r1["predictions"]["pred"], dtype=int),
                    )
                    diffs.append(res["diff_a_minus_b_pp"])
                    pvals.append(res["mcnemar_exact_p"])
            multiseed_mcnemar_check[f"{target_key}_vs_{m_key}"] = {
                "n_seed_pairs": len(diffs),
                "diff_min_pp": round(min(diffs), 2),
                "diff_max_pp": round(max(diffs), 2),
                "max_exact_p": max(pvals),
                "all_sig_001": bool(max(pvals) < 0.01),
            }

    # Granite greedy vs Granite IBM preset (seed 0)
    granite_sampling_mcnemar = mcnemar_pair(
        "Granite-3B (2-shot, greedy)",
        "Granite-3B (2-shot, IBM preset s0)",
        gold,
        primary_preds["granite_2shot_greedy"],
        primary_preds["granite_2shot_ibm"],
    )

    # 2. Error overlap / complementarity across the 5 core systems
    correct_mat = np.vstack([primary_preds[k] == gold for k in core_keys])  # [5, 4000]
    n_correct_models = correct_mat.sum(axis=0)
    all_5_correct = int((n_correct_models == 5).sum())
    all_5_wrong = int((n_correct_models == 0).sum())
    p1_p2_both_wrong = (~correct_mat[0]) & (~correct_mat[1])
    lora_fixes_both_p1_p2 = int((p1_p2_both_wrong & correct_mat[4]).sum())
    qwen2_fixes_both_p1_p2 = int((p1_p2_both_wrong & correct_mat[3]).sum())
    p1_or_p2_correct_lora_wrong = int(((correct_mat[0] | correct_mat[1]) & (~correct_mat[4])).sum())
    both_p1_p2_correct_lora_wrong = int(((correct_mat[0] & correct_mat[1]) & (~correct_mat[4])).sum())
    llm_only_correct = int(((~correct_mat[0]) & (~correct_mat[1]) & correct_mat[2] & correct_mat[3] & correct_mat[4]).sum())

    # Agreement matrix (prediction agreement %)
    agreement_matrix = {}
    for ka in core_keys:
        agreement_matrix[ka] = {}
        for kb in core_keys:
            agreement_matrix[ka][kb] = round(float((primary_preds[ka] == primary_preds[kb]).mean() * 100.0), 2)

    # Break-even inference analysis: Qwen3.5-4B LoRA (0-shot) vs Qwen3.5-4B (2-shot)
    q2_ms = 1000.0 / llm_data["qwen_2shot_greedy"]["metrics"]["reviews_per_sec"]
    ql_ms = 1000.0 / llm_data["qwen_lora_12k_0shot"]["metrics"]["eval_reviews_per_sec"]
    ms_saved_per_rev = q2_ms - ql_ms
    breakeven_reviews = int(round(lora_tr["train_time_sec"] / (ms_saved_per_rev / 1000.0)))

    # Load Task 1 & Task 2 2k-val LLM milestones so Task 3 can also show 0-shot vs 2-shot vs LoRA 2k vs LoRA 12k
    t1_step1 = pd.read_csv(TASK1_DIR / "step1_prompts.csv")
    t1_step2 = pd.read_csv(TASK1_DIR / "step2_fewshot.csv")
    t1_step4_val = pd.read_csv(TASK1_DIR / "step4_granite_val.csv")
    t2_scale = pd.read_csv(TASK2_DIR / "stage2_data_scale.csv")

    llm_val2k_progression = [
        {
            "method": "Granite-4.2-3B (2-shot, greedy)",
            "val_acc_pct": float(t1_step4_val.loc[t1_step4_val["config"].str.contains("greedy_T0"), "acc_mean_pct"].iloc[0]),
            "val_std_pct": 0.0,
            "val_rev_per_sec": float(t1_step4_val.loc[t1_step4_val["config"].str.contains("greedy_T0"), "mean_rev_per_sec"].iloc[0]),
        },
        {
            "method": "Granite-4.2-3B (2-shot, IBM preset, 3 seeds)",
            "val_acc_pct": float(t1_step4_val.loc[~t1_step4_val["config"].str.contains("greedy_T0"), "acc_mean_pct"].iloc[0]),
            "val_std_pct": float(t1_step4_val.loc[~t1_step4_val["config"].str.contains("greedy_T0"), "acc_std_pct"].iloc[0]),
            "val_rev_per_sec": float(t1_step4_val.loc[~t1_step4_val["config"].str.contains("greedy_T0"), "mean_rev_per_sec"].iloc[0]),
        },
        {
            "method": "Qwen3.5-4B (0-shot P3 criteria, greedy)",
            "val_acc_pct": float(t1_step1.loc[t1_step1["prompt_id"] == "P3_criteria", "accuracy_pct"].iloc[0]),
            "val_std_pct": 0.0,
            "val_rev_per_sec": float(t1_step1.loc[t1_step1["prompt_id"] == "P3_criteria", "reviews_per_sec"].iloc[0]),
        },
        {
            "method": "Qwen3.5-4B (0-shot P1 minimal, greedy)",
            "val_acc_pct": float(t1_step1.loc[t1_step1["prompt_id"] == "P1_minimal", "accuracy_pct"].iloc[0]),
            "val_std_pct": 0.0,
            "val_rev_per_sec": float(t1_step1.loc[t1_step1["prompt_id"] == "P1_minimal", "reviews_per_sec"].iloc[0]),
        },
        {
            "method": "Qwen3.5-4B (2-shot Set A, greedy)",
            "val_acc_pct": float(t1_step2.loc[t1_step2["shot_name"] == "2shot_setA_pos_neg", "accuracy_pct"].iloc[0]),
            "val_std_pct": 0.0,
            "val_rev_per_sec": float(t1_step2.loc[t1_step2["shot_name"] == "2shot_setA_pos_neg", "reviews_per_sec"].iloc[0]),
        },
        {
            "method": "Qwen3.5-4B + LoRA (2k train, 0-shot)",
            "val_acc_pct": float(t2_scale.loc[t2_scale["train_size"] == 2000, "val_acc_pct"].iloc[0]),
            "val_std_pct": 0.0,
            "val_rev_per_sec": None,
        },
        {
            "method": "Qwen3.5-4B + LoRA (12k train, 0-shot)",
            "val_acc_pct": float(t2_scale.loc[t2_scale["train_size"] == 12000, "val_acc_pct"].iloc[0]),
            "val_std_pct": 0.0,
            "val_rev_per_sec": 78.57,
        },
    ]

    master = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "test_set": {
            "name": "Stratified 4,000-review held-out IMDB test split",
            "indices_file": "results/task1/test_4k_indices.npy",
            "n": int(len(gold)),
            "gold_pos_pct": round(float(gold.mean() * 100.0), 2),
        },
        "seeds_p1_p2": SEEDS,
        "primary_seed": PRIMARY_SEED,
        "bootstrap_resamples": BOOTSTRAP_B,
        "systems": summary_rows,
        "core_keys": core_keys,
        "mcnemar_core_pairs": mcnemar_pairs,
        "mcnemar_multiseed_check": multiseed_mcnemar_check,
        "mcnemar_granite_greedy_vs_ibm": granite_sampling_mcnemar,
        "error_overlap_5_core": {
            "all_5_correct": all_5_correct,
            "all_5_correct_pct": round(all_5_correct / len(gold) * 100.0, 2),
            "all_5_wrong": all_5_wrong,
            "all_5_wrong_pct": round(all_5_wrong / len(gold) * 100.0, 2),
            "p1_p2_both_wrong": int(p1_p2_both_wrong.sum()),
            "lora_fixes_both_p1_p2": lora_fixes_both_p1_p2,
            "lora_fixes_both_p1_p2_pct": round(lora_fixes_both_p1_p2 / max(int(p1_p2_both_wrong.sum()), 1) * 100.0, 2),
            "qwen2_fixes_both_p1_p2": qwen2_fixes_both_p1_p2,
            "llm_all3_fix_both_p1_p2": llm_only_correct,
            "p1_or_p2_correct_lora_wrong": p1_or_p2_correct_lora_wrong,
            "both_p1_p2_correct_lora_wrong": both_p1_p2_correct_lora_wrong,
            "histogram_models_correct": {str(k): int((n_correct_models == k).sum()) for k in range(6)},
        },
        "prediction_agreement_pct": agreement_matrix,
        "lora_vs_2shot_breakeven": {
            "lora_train_time_sec": round(float(lora_tr["train_time_sec"]), 2),
            "qwen_2shot_ms_per_review": round(q2_ms, 2),
            "qwen_lora_0shot_ms_per_review": round(ql_ms, 2),
            "ms_saved_per_review": round(ms_saved_per_rev, 2),
            "breakeven_reviews": breakeven_reviews,
        },
        "llm_val2k_progression": llm_val2k_progression,
    }

    # Save master JSON and CSV tables
    atomic_write_json(TASK3_DIR / "task3_master_summary.json", master)

    comp_df = pd.DataFrame([
        {
            "key": r["key"],
            "Method": r["label"],
            "Short": r["short_label"],
            "Stage": r["stage"],
            "Seeds": r["n_seeds"],
            "4k Acc Mean (%)": r["acc_mean_pct"],
            "Seed Std (%)": r["acc_std_pct"],
            "Binomial SE (%)": r["acc_se_pct"],
            "Bootstrap 95% CI": f"[{r['boot_ci95_lo_pct']:.2f}, {r['boot_ci95_hi_pct']:.2f}]",
            "Macro-F1 (%)": r["macro_f1_mean_pct"],
            "Invalid (%)": r["invalid_mean_pct"],
            "% Pred Pos": r["pred_pos_mean_pct"],
            "Seed Flip (%)": r["seed_any_flip_pct"],
            "Errors (/4k)": r["primary_errors"],
            "4k Eval (s)": r["eval_wall_time_sec"],
            "Speed (rev/s)": r["eval_reviews_per_sec"],
        }
        for r in summary_rows
    ])
    comp_df.to_csv(TASK3_DIR / "task3_comparison_table.csv", index=False)

    mc_df = pd.DataFrame(mcnemar_pairs)
    mc_df.to_csv(TASK3_DIR / "task3_mcnemar_matrix.csv", index=False)

    q_rows = []
    for r in summary_rows:
        row_q = {"key": r["key"], "Short": r["short_label"]}
        for q in QUARTILE_LABELS:
            row_q[q] = r["quartiles"][q]["mean_pct"]
        row_q["Overall"] = r["acc_mean_pct"]
        row_q["Q4_minus_Q1_pp"] = round(r["quartiles"]["Q4_long"]["mean_pct"] - r["quartiles"]["Q1_short"]["mean_pct"], 2)
        q_rows.append(row_q)
    pd.DataFrame(q_rows).to_csv(TASK3_DIR / "task3_quartiles.csv", index=False)

    compute_rows = []
    for r in summary_rows:
        c = r["compute"]
        compute_rows.append({
            "key": r["key"],
            "Method": r["short_label"],
            "Hardware": c["hardware"],
            "GPU Req": "Yes" if c["gpu_required"] else "No",
            "Total Params": c["total_params"],
            "Trainable Params": c["trainable_params"],
            "Train Reviews": c["train_reviews"],
            "Train Time (s)": c["train_time_sec_single"],
            "Saved Artifact (MB)": c["artifact_disk_mb"],
            "Base Weights (GB)": c["base_model_gb"],
            "Peak Mem (GB)": c["peak_memory_gb"],
            "Mem Type": c["memory_type"],
            "4k Infer (s)": r["eval_wall_time_sec"],
            "Throughput (rev/s)": r["eval_reviews_per_sec"],
            "Latency (ms/rev)": r["ms_per_review"],
            "4k Acc (%)": r["acc_mean_pct"],
        })
    pd.DataFrame(compute_rows).to_csv(TASK3_DIR / "task3_compute_table.csv", index=False)

    print("\n=== Task 3 Unified 4k Test Summary ===")
    print(comp_df[["Short", "4k Acc Mean (%)", "Seed Std (%)", "Bootstrap 95% CI", "Macro-F1 (%)", "Errors (/4k)", "Speed (rev/s)"]].to_string(index=False))
    print("\n=== Paired McNemar's Tests (Core 5 Systems, Holm-Bonferroni Corrected) ===")
    print(mc_df[["model_a", "model_b", "diff_a_minus_b_pp", "a_correct_b_wrong", "a_wrong_b_correct", "mcnemar_exact_p", "holm_p", "sig_005_holm"]].to_string(index=False))
    print(f"\nLoRA vs 2-shot GPU inference break-even: {breakeven_reviews:,} reviews ({ms_saved_per_rev:.2f} ms saved/review)")
    print(f"Saved Task 3 artifacts to {TASK3_DIR}")
    return master


def main() -> None:
    ap = argparse.ArgumentParser(description="Project 3 Task 3 — Unified 4k Test Comparison")
    ap.add_argument("--dry-run", action="store_true", help="Verify split alignment & existing files only")
    ap.add_argument("--force", action="store_true", help="Retrain & overwrite cached P1/P2 runs")
    ap.add_argument("--summarize-only", action="store_true", help="Rebuild summary tables from cached runs")
    args = ap.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df_train, df_val, df_test, df_test_4k, test_4k_idx, wc_4k, wc_q_4k = load_aligned_splits()
    print(
        f"Verified exact alignment: train={len(df_train):,}, val={len(df_val):,}, "
        f"test_full={len(df_test):,}, test_4k={len(df_test_4k):,} "
        f"({df_test_4k['label'].mean()*100:.2f}% pos)"
    )

    if args.dry_run:
        for k, p in LLM_RUN_FILES.items():
            assert p.exists(), f"Missing {p}"
            print(f"  [OK] {k}: {p.name}")
        print("Dry run passed.")
        return

    if args.summarize_only:
        p1_runs = [json.loads((RUNS_DIR / f"p1_tfidf_mlp_test4k_seed{s}.json").read_text()) for s in SEEDS]
        p2_runs = [json.loads((RUNS_DIR / f"p2_bilstm_ft300_test4k_seed{s}.json").read_text()) for s in SEEDS]
    else:
        p1_runs = train_and_eval_p1(df_train, df_val, df_test_4k, test_4k_idx, wc_4k, wc_q_4k, SEEDS, force=args.force)
        p2_runs = train_and_eval_p2(df_train, df_val, df_test, df_test_4k, test_4k_idx, wc_4k, wc_q_4k, SEEDS, force=args.force)

    build_summary(p1_runs, p2_runs, wc_q_4k)


if __name__ == "__main__":
    main()
