#!/usr/bin/env python3
"""Project 3 — Task 4: Project 1 baseline (TF-IDF over the P1 BPE tokens + logistic regression).

Re-creates the Project 1 `logistic_tfidf-enc` system and scores it on the Task 4 sets, so its
robustness sits in the same table as the LLMs (`run_task4.py`) and the P1 Qwen baseline
(`run_task4_p1_qwen.py`). CPU only (ran on the Raspberry Pi).

1. Load the Project 1 training reviews (`mteb/imdb` train, all rows, same parquet as the P1
   notebook) and normalise them with P1's `normalize_review`.
2. Load the saved P1 BPE tokenizer (`part1/results/sentiment/BPE_tokenizer_imdb_vs_5000_mf_2.json`,
   vocab 5,000, min freq 2, trained on the normalised train reviews).
3. Fit scikit-learn's TfidfVectorizer on the train reviews exactly as P1's `TfidfEncoder`
   (analyzer = BPE ids, vocabulary = all tokenizer ids, lowercase=False, float32, default smooth
   idf + L2 norm).
4. Fit ONE logistic regression on all train reviews with P1 settings
   (`LogisticRegression(solver="saga", max_iter=100, random_state=42)`, as `part1/loglin.py`).
   P1 only trained fold models inside cross-validation, so there is no single saved model.
   Sparse input is used directly (P1 went list-of-dense -> csr; the matrix is identical).
5. Save one run per movie-prompt set to `results/task4/runs/p1_tfidf_logreg__<set>.json` in the
   `run_task4.py` format, so `python run_task4.py --summarize-only` includes it.

Usage:
  python run_task4_p1_tfidf.py [--smoke] [--force]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from run_task4 import SETS, TASK4_DIR, compute_metrics, load_sets, smoke_subsample
from run_task4_p1_qwen import normalize_review

PART1_RESULTS = Path(__file__).resolve().parent.parent / "part1" / "results" / "sentiment"
TOKENIZER_PATH = PART1_RESULTS / "BPE_tokenizer_imdb_vs_5000_mf_2.json"
TRAIN_PARQUET = "hf://datasets/mteb/imdb/data/train-00000-of-00001.parquet"
MODEL_KEY = "p1_tfidf_logreg"
LOGISTIC_MAX_ITER = 100
LOGISTIC_SEED = 42

P1_SETS = [k for k, v in SETS.items() if v[2] == "movie"]


def load_train():
    import pandas as pd

    df = pd.read_parquet(TRAIN_PARQUET)
    texts = [normalize_review(t) for t in df["text"]]
    y = df["label"].to_numpy(dtype=int)
    print(f"Loaded {len(texts):,} train reviews, labels {np.bincount(y).tolist()}")
    return texts, y


def build_vectorizer(tokenizer, texts):
    from sklearn.feature_extraction.text import TfidfVectorizer

    # Same constructor as P1's TfidfEncoder (part1/project.ipynb).
    vec = TfidfVectorizer(
        analyzer=lambda text: tokenizer.encode(text).ids,
        vocabulary=range(len(tokenizer.get_vocab())),
        lowercase=False,
        dtype=np.float32,
    )
    X = vec.fit_transform(texts)
    return vec, X


def fit_logistic(X, y):
    from sklearn.linear_model import LogisticRegression

    t0 = time.perf_counter()
    model = LogisticRegression(solver="saga", max_iter=LOGISTIC_MAX_ITER, n_jobs=-1, random_state=LOGISTIC_SEED)
    model.fit(X, y)
    train_acc = float((model.predict(X) == y).mean())
    print(f"Fitted logistic on {len(y):,} train reviews in {time.perf_counter() - t0:.1f}s | "
          f"train acc {train_acc:.4f} | saga iters {int(model.n_iter_[0])}")
    return model, train_acc


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("scikit-learn", "tokenizers", "numpy", "pandas"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 4: Project 1 TF-IDF + logistic baseline")
    ap.add_argument("--smoke", action="store_true", help="10 reviews per set -> results/task4/smoke/")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = TASK4_DIR / "smoke" if args.smoke else TASK4_DIR
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    sets = load_sets()
    if args.smoke:
        sets = smoke_subsample(sets)
    todo = {}
    for key in P1_SETS:
        path = runs_dir / f"{MODEL_KEY}__{key}.json"
        if path.exists() and not args.force:
            cached = json.loads(path.read_text())
            if cached["predictions"]["ids"] == [r["id"] for r in sets[key]]:
                print(f"  [CACHED] {MODEL_KEY}__{key}: acc={cached['metrics']['accuracy_pct']:.2f}%")
                continue
        todo[key] = sets[key]
    if not todo:
        print("All runs cached.")
        return

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    assert len(tokenizer.get_vocab()) == 5000, len(tokenizer.get_vocab())
    train_texts, y_train = load_train()
    t0 = time.perf_counter()
    vectorizer, X_train = build_vectorizer(tokenizer, train_texts)
    print(f"TF-IDF train matrix {X_train.shape}, nnz {X_train.nnz:,} in {time.perf_counter() - t0:.1f}s")
    clf, train_acc = fit_logistic(X_train, y_train)

    for key, rows in todo.items():
        texts = [normalize_review(r["text"]) for r in rows]
        t0 = time.perf_counter()
        X = vectorizer.transform(texts)
        probs = clf.predict_proba(X)[:, 1]
        elapsed = time.perf_counter() - t0
        preds = (probs >= 0.5).astype(int)
        raw = ["Positive" if p == 1 else "Negative" for p in preds]
        n_tok = [len(tokenizer.encode(t).ids) for t in texts]
        metrics, predictions = compute_metrics(rows, raw, [1] * len(rows), n_tok, elapsed)
        predictions["prob_positive"] = [round(float(p), 6) for p in probs]
        payload = {
            "run_id": f"{MODEL_KEY}__{key}",
            "model": MODEL_KEY,
            "model_id": "TF-IDF (P1 BPE vocab 5000, mf 2) + LogisticRegression",
            "tokenizer": str(TOKENIZER_PATH.relative_to(PART1_RESULTS.parent.parent.parent)),
            "classifier": f"LogisticRegression(saga, max_iter={LOGISTIC_MAX_ITER}, random_state={LOGISTIC_SEED}) "
                          f"on all {len(y_train):,} P1 train reviews",
            "classifier_train_acc": round(train_acc, 6),
            "set": key,
            "set_file": SETS[key][0],
            "smoke": bool(args.smoke),
            "package_versions": _versions(),
            "preprocessing": "part1 normalize_review",
            "device": "cpu (Raspberry Pi 5)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
            "predictions": predictions,
        }
        path = runs_dir / f"{MODEL_KEY}__{key}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        tmp.replace(path)
        print(f"  [RUN]    {MODEL_KEY}__{key:24s} | acc={metrics['accuracy_pct']:6.2f}% ± "
              f"{metrics['accuracy_se_pct']:.2f} | pos={metrics['pred_pos_pct']:6.2f}% | {elapsed:5.1f}s")


if __name__ == "__main__":
    main()
