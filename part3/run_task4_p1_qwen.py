#!/usr/bin/env python3
"""Project 3 — Task 4: Project 1 baseline (frozen Qwen3-Embedding-0.6B + logistic regression).

Re-creates the Project 1 `logistic_qwen-enc` system and scores it on the Task 4 sets, so its
robustness can be compared with the Task 4 LLM runs (`run_task4.py`) in one table.

1. Load the Project 1 training embeddings (24,904 IMDB train reviews, 1,024-d, L2-normalised):
   `part1/results/sentiment/qwen_embeddings/Qwen3-Embedding-0.6B_train.npz`
   (gitignored: copy it from the laptop, see TASK_4_README.md).
2. Fit ONE logistic regression on all of them with the Project 1 settings
   (`sklearn LogisticRegression(solver="saga", max_iter=100, random_state=42)`, as `part1/loglin.py`).
   Project 1 only trained fold models inside cross-validation, so there is no single saved model.
3. Normalise the Task 4 texts exactly as Project 1 did (`normalize_review`: HTML strip, lowercase
   except all-caps words, collapse whitespace) and embed them with the same model, instruction,
   max length (8192), left padding, fp16 inference, batch size 4 and L2 normalisation (re-normalised
   in float32 afterwards), all as recorded in the train cache's metadata. The instruction still says
   "movie review" for every set: it is part of the trained system, so it stays fixed.
4. Save one run per set to `results/task4/runs/p1_qwen_logreg__<set>.json` in the same format as
   `run_task4.py`, so `python run_task4.py --summarize-only` includes it.

Usage:
  python run_task4_p1_qwen.py [--smoke] [--force]     # GPU for embedding (CPU works, slowly)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from run_task4 import SETS, TASK4_DIR, compute_metrics, load_sets, smoke_subsample

PART1_RESULTS = Path(__file__).resolve().parent.parent / "part1" / "results" / "sentiment"
TRAIN_NPZ = PART1_RESULTS / "qwen_embeddings" / "Qwen3-Embedding-0.6B_train.npz"
MODEL_KEY = "p1_qwen_logreg"

# Project 1 settings (part1/project.ipynb, "Qwen embedding model" and LOGISTIC_ARGS cells)
QWEN_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
QWEN_REVISION = "main"
QWEN_BATCH_SIZE = 4  # as recorded in the train cache metadata (the notebook default was 8)
QWEN_DTYPE = "float16"  # train cache: fp16 inference, then re-normalised to unit length in float32
QWEN_MAX_LENGTH = 8192
QWEN_PROMPT = (
    "Instruct: Classify the sentiment expressed in the movie review "
    "as positive or negative.\nQuery: "
)
LOGISTIC_MAX_ITER = 100
LOGISTIC_SEED = 42
N_TRAIN = 24904

# The product-prompt Amazon run is an LLM prompt variant; for this system it equals ood_amazon.
P1_SETS = [k for k, v in SETS.items() if v[2] == "movie"]


class ReviewHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        self.parts.append(" ")

    def handle_endtag(self, tag):
        self.parts.append(" ")

    def handle_data(self, data):
        self.parts.append(data)


def normalize_review(text):
    """Copied verbatim from part1/project.ipynb (preprocessing cell)."""
    parser = ReviewHTMLParser()
    parser.feed(text)
    parser.close()
    text = "".join(parser.parts)
    text = re.sub(
        r"[^\W\d_]+(?:['’][^\W\d_]+)*",
        lambda match: match[0] if match[0].isupper() else match[0].lower(),
        text,
    )
    return " ".join(text.split())


def load_train_embeddings() -> tuple[np.ndarray, np.ndarray, dict]:
    if not TRAIN_NPZ.exists():
        raise FileNotFoundError(
            f"Missing {TRAIN_NPZ}. Copy Qwen3-Embedding-0.6B_train.npz from the laptop (see TASK_4_README.md)."
        )
    payload = np.load(TRAIN_NPZ, allow_pickle=False)
    meta = json.loads(str(payload["metadata_json"].item()))
    X, y = payload["embeddings"], payload["labels"].astype(int)
    assert X.shape == (N_TRAIN, 1024) and X.dtype == np.float32, X.shape
    assert len(y) == N_TRAIN and set(np.unique(y)) == {0, 1}
    assert np.allclose(np.linalg.norm(X[:100], axis=1), 1.0, atol=1e-3), "embeddings not L2-normalised"
    for key, expected in [
        ("model_id", QWEN_MODEL_ID),
        ("prompt", QWEN_PROMPT),
        ("max_seq_length", QWEN_MAX_LENGTH),
        ("model_dtype", QWEN_DTYPE),
        ("batch_size", QWEN_BATCH_SIZE),
    ]:
        if key in meta and meta[key] != expected:
            raise ValueError(f"Train cache {key}={meta[key]!r} differs from {expected!r}")
    print(f"Loaded train embeddings {X.shape}, labels {np.bincount(y).tolist()} | cache metadata keys: {sorted(meta)}")
    return X, y, meta


def fit_logistic(X: np.ndarray, y: np.ndarray):
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import LogisticRegression

    t0 = time.perf_counter()
    # Same call as part1/loglin.py fit() with LOGISTIC_ARGS={'max_iter': 100} and seed 42.
    model = LogisticRegression(solver="saga", max_iter=LOGISTIC_MAX_ITER, n_jobs=-1, random_state=LOGISTIC_SEED)
    model.fit(csr_matrix(X), y)
    train_acc = float((model.predict(csr_matrix(X)) == y).mean())
    print(f"Fitted logistic on {len(y):,} train embeddings in {time.perf_counter() - t0:.1f}s | train acc {train_acc:.4f}")
    return model, train_acc


def load_embedder():
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        QWEN_MODEL_ID,
        revision=QWEN_REVISION,
        device=device,
        trust_remote_code=False,
        model_kwargs={"torch_dtype": getattr(torch, QWEN_DTYPE)},
    )
    model.tokenizer.padding_side = "left"
    model.max_seq_length = QWEN_MAX_LENGTH
    model.requires_grad_(False)
    model.eval()
    revision = getattr(model[0].auto_model.config, "_commit_hash", None)
    print(f"Loaded {QWEN_MODEL_ID} on {device} (revision {revision})")
    return model, device, revision


def embed(model, texts: list[str]) -> np.ndarray:
    import torch

    with torch.inference_mode():
        X = model.encode(
            texts,
            prompt=QWEN_PROMPT,
            batch_size=QWEN_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32, copy=False)
    # Same post-processing as the train cache: re-normalise to unit length in float32.
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("sentence-transformers", "transformers", "torch", "scikit-learn", "numpy"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 4: Project 1 Qwen-embedding + logistic baseline")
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

    X_train, y_train, train_meta = load_train_embeddings()
    clf, train_acc = fit_logistic(X_train, y_train)
    embedder, device, revision = load_embedder()
    if train_meta.get("resolved_model_revision") and revision and train_meta["resolved_model_revision"] != revision:
        print(f"WARNING: embedding model revision {revision} differs from the train cache "
              f"({train_meta['resolved_model_revision']}); pin QWEN_REVISION to the cache's revision.")

    for key, rows in todo.items():
        texts = [normalize_review(r["text"]) for r in rows]
        t0 = time.perf_counter()
        X = embed(embedder, texts)
        probs = clf.predict_proba(X)[:, 1]
        elapsed = time.perf_counter() - t0
        preds = (probs >= 0.5).astype(int)
        raw = ["Positive" if p == 1 else "Negative" for p in preds]
        n_tok = [len(embedder.tokenizer(QWEN_PROMPT + t)["input_ids"]) for t in texts]
        metrics, predictions = compute_metrics(rows, raw, [1] * len(rows), n_tok, elapsed)
        metrics["truncated_count"] = int(sum(t > QWEN_MAX_LENGTH for t in n_tok))
        predictions["prob_positive"] = [round(float(p), 6) for p in probs]
        payload = {
            "run_id": f"{MODEL_KEY}__{key}",
            "model": MODEL_KEY,
            "model_id": QWEN_MODEL_ID,
            "model_revision": revision,
            "classifier": f"LogisticRegression(saga, max_iter={LOGISTIC_MAX_ITER}, random_state={LOGISTIC_SEED}) "
                          f"on all {len(y_train):,} P1 train embeddings",
            "classifier_train_acc": round(train_acc, 6),
            "set": key,
            "set_file": SETS[key][0],
            "smoke": bool(args.smoke),
            "embedding_prompt": QWEN_PROMPT,
            "embedding_dtype": QWEN_DTYPE,
            "embedding_batch_size": QWEN_BATCH_SIZE,
            "package_versions": _versions(),
            "preprocessing": "part1 normalize_review",
            "device": device,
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
