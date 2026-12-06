#!/usr/bin/env python3
"""Project 3 — Task 4: Project 2 baseline (BiLSTM, mean+max pooling, FROZEN fastText) on the Task 4 sets.

Re-creates the best Project 2 frozen system, `lstm_ft300_frozen_clip_meanmax_bi_fulltok512`
(part2/project.ipynb, Task 4b step 4), and scores it on the six movie-prompt Task 4 sets so its
robustness sits in the same table as the LLMs (`run_task4.py`) and the other P1 baselines.
Meant for a Kaggle GPU notebook (also runs on CPU, slowly).

Same settings as Project 2 (read from part2/results/sentiment/<system>/seed-42/config.json):
  tokenizer  CoherentImdbTokenizer, full (keep stopwords + punctuation), first 512 tokens
  embedding  fastText wiki-news-300d-1M, frozen (compact table: only words that occur in the texts)
  model      1-layer BiLSTM (hidden 64), mean+max pooling over all states, MLP (64, 64, dropout 0.3)
  training   AdamW lr 1e-3, weight decay 1e-4, batch 32, <= 8 epochs, patience 2, grad clip 1.0,
             best epoch restored (early stopping on Project 2's fixed 2,000 validation reviews)
Project 2 only trained fold models inside cross-validation, so (like the TF-IDF baseline) ONE model is
trained here on all 24,904 IMDB training reviews. The 2,000 validation reviews and the 4k test set
(and so the Task 4 sets) do not overlap (checked).

Preprocessing is Project 2's own: `clean_html` (strip tags), then the tokenizer lowercases via PTB.
The compact embedding table is built from the training, validation AND Task 4 texts (no labels used),
so French / Amazon / SST-2 words still get their real fastText vector instead of <unk>.

Resume: a checkpoint (trainable weights, optimizer, best epoch so far) is written after every epoch to
`results/task4/p2_lstm_ckpt/`; rerunning the same command continues from the last finished epoch.
Finished runs are cached in `results/task4/runs/p2_bilstm_frozen__<set>.json` (`--force` to redo).

Usage (repo root or part3/):
  python part3/run_task4_p2_lstm.py --preflight      # only the checks (also run automatically before training)
  python part3/run_task4_p2_lstm.py [--smoke] [--force] [--seed 42] [--device cuda]
  python part3/run_task4_p2_lstm.py --score-only     # skip training, reuse the saved weights
Then: python part3/run_task4.py --summarize-only      # (CPU) adds the row to the tables
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
import time
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PART3 = Path(__file__).resolve().parent
for p in (str(ROOT), str(PART3)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_task4 import SETS, TASK4_DIR, compute_metrics, load_sets, smoke_subsample  # noqa: E402

MODEL_KEY = "p2_bilstm_frozen"
SYSTEM_NAME = "lstm_ft300_frozen_clip_meanmax_bi_fulltok512"
MAX_TOKENS = 512
ENC_KWARGS = {"hidden_size": 64, "word_dropout": 0.0, "pooling": "meanmax", "bidirectional": True}
REGRESSOR_KWARGS = {"hidden_size1": 64, "hidden_size2": 64, "dropout": 0.3}
OPT_KWARGS = {"learning_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 32, "max_epochs": 8,
              "patience": 2, "min_delta": 0.0, "clip_grad_norm": 1.0}
NUM_CLASSES = 2

PART2_DIR = ROOT / "part2"
EMB_CACHE = PART2_DIR / "results" / "sentiment" / "emb_cache" / "fasttext-300d.npz"
EMB_RAW = PART2_DIR / "wiki-news-300d-1M.vec.zip"
EMB_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip"
VAL_INDICES = ROOT / "part1" / "results" / "sentiment" / "validation_test_indices.npy"
TRAIN_URL = "hf://datasets/mteb/imdb/data/train-00000-of-00001.parquet"
TEST_URL = "hf://datasets/mteb/imdb/data/test-00000-of-00001.parquet"

P2_SETS = [k for k, v in SETS.items() if v[2] == "movie"]  # the six movie-prompt sets


# ---------------------------------------------------------------------------
# Project 2 preprocessing and tokenizer (copied from part2/project.ipynb, cells 6 and 11)
# ---------------------------------------------------------------------------

class _ReviewHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_starttag(self, tag, attrs):
        self.parts.append(" ")

    def handle_endtag(self, tag):
        self.parts.append(" ")

    def handle_data(self, data):
        self.parts.append(data)


def clean_html(text: str) -> str:
    parser = _ReviewHTMLParser()
    parser.feed(text)
    parser.close()
    return " ".join("".join(parser.parts).split())


def make_tokenizer_class():
    """Defined lazily because it needs nltk data and part2.clslib.Tokenizer."""
    import nltk
    import part2.clslib as clslib

    for pkg in ("stopwords", "punkt", "punkt_tab"):
        nltk.download(pkg, quiet=True)

    negation_and_degree_keep = {
        "not", "no", "nor", "never", "n't", "cannot", "without", "hardly", "barely", "scarcely",
        "very", "too", "most", "more", "less", "least", "only", "just", "but", "however", "although", "against",
    }
    stopwords = set(nltk.corpus.stopwords.words("english")) - negation_and_degree_keep
    punct_set = set(string.punctuation) | {"``", "''", "...", ".."}

    def ptb_tokens(text: str) -> list:
        text = text.lower().replace("\x96", " - ").replace("\x97", " - ").replace("--", " - ")
        return nltk.tokenize.word_tokenize(text, language="english")

    class CoherentImdbTokenizer(clslib.Tokenizer):
        """Project 2's tokenizer (see part2/project.ipynb). Full mode = keep punctuation and stopwords."""

        def __init__(self, vocab, remove_punct=False, remove_stopwords=False):
            self.vocab = vocab
            self.remove_punct = remove_punct
            self.remove_stopwords = remove_stopwords
            self.has_nt = ("n't" in vocab)
            self._ptb_cache = {}
            self._id_cache = {}

        def tokens(self, text: str) -> list:
            base = self._ptb_cache.get(text)
            if base is None:
                base = self._ptb_cache[text] = ptb_tokens(text)
            out = []
            for tok in base:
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
            if self.remove_punct:
                out = [t for t in out if t not in punct_set and not all(c in string.punctuation for c in t)]
            if self.remove_stopwords:
                out = [t for t in out if t not in stopwords]
            return out

        def ids(self, text: str) -> list:
            cached = self._id_cache.get(text)
            if cached is None:
                cached = [self.vocab.index(t) for t in self.tokens(text)]
                if not cached:
                    cached = [self.vocab.default_index]
                self._id_cache[text] = cached
            return cached

    return CoherentImdbTokenizer


# ---------------------------------------------------------------------------
# Data and embeddings
# ---------------------------------------------------------------------------

def load_imdb():
    """24,904 train reviews and the fixed 2,000 validation reviews (cleaned), as Project 2 built them."""
    import pandas as pd

    df_train = pd.read_parquet(TRAIN_URL)
    df_test_orig = pd.read_parquet(TEST_URL)
    if VAL_INDICES.exists():
        df_val = df_test_orig.loc[np.load(VAL_INDICES)].copy()
    else:  # fallback used by the Project 2 notebook
        print(f"WARNING: {VAL_INDICES} missing, using sample(2000, random_state=0) as the notebook does")
        df_val = df_test_orig.sample(n=2000, random_state=0).sort_index().copy()
    for df in (df_train, df_val):
        df["text_clean"] = df["text"].map(clean_html)
    print(f"IMDB: train {len(df_train):,}, validation {len(df_val):,}")
    return df_train, df_val


def load_fasttext():
    import part2.clslib as clslib

    if EMB_CACHE.exists():
        data = np.load(EMB_CACHE, allow_pickle=True)
        emb = object.__new__(clslib.PretrainedEmbeddings)
        emb.vocab = clslib.Vocabulary(init=data["words"].tolist(), default="<unk>", frozen=True)
        emb.vectors = data["vectors"]
        emb.num_dims = int(emb.vectors.shape[1])
        emb.unk_token, emb.pad_token = "<unk>", "<pad>"
        print(f"fastText loaded from cache: {len(emb.vocab):,} words")
        return emb
    if not EMB_RAW.exists():
        print(f"Downloading fastText (about 680 MB) -> {EMB_RAW}")
        EMB_RAW.parent.mkdir(parents=True, exist_ok=True)
        tmp = EMB_RAW.with_suffix(EMB_RAW.suffix + ".part")
        urllib.request.urlretrieve(EMB_URL, tmp)
        tmp.replace(EMB_RAW)
    t0 = time.time()
    emb = clslib.PretrainedEmbeddings(str(EMB_RAW), 300, skip_first_line=True)
    EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EMB_CACHE, words=np.array(emb.vocab.words, dtype=object), vectors=emb.vectors)
    print(f"fastText parsed: {len(emb.vocab):,} words in {time.time() - t0:.0f}s (cached to {EMB_CACHE})")
    return emb


def build_tokenizer(full_emb, train_val_texts, task4_texts):
    """Compact table (only words that occur in the texts) + the full tokenizer, truncated to MAX_TOKENS."""
    import part2.recurrent as recurrent

    Tok = make_tokenizer_class()
    t0 = time.time()
    full_tok = Tok(full_emb.vocab)
    compact = recurrent.corpus_embeddings(full_emb, full_tok, list(train_val_texts) + list(task4_texts))
    base_tok = Tok(compact.vocab)
    n = recurrent.check_same_tokenization(full_tok, full_emb, base_tok, compact, list(train_val_texts)[:300] + list(task4_texts)[:300])
    print(f"Compact fastText table: {len(full_emb.vocab):,} -> {len(compact.vocab):,} rows "
          f"(identical tokens and vectors on {n} checked texts, {time.time() - t0:.0f}s)")
    return compact, recurrent.TruncatedTokenizer(base_tok, MAX_TOKENS)


# ---------------------------------------------------------------------------
# Training with a checkpoint after every epoch
# ---------------------------------------------------------------------------

def _trainable_state(model) -> dict:
    """State dict without the frozen embedding table (118 MB); it is rebuilt from fastText."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "embedding" not in k}


def train_with_resume(model, train_ids, train_labels, es_ids, es_labels, pad_id, shuffle_seed, device, ckpt_path,
                      opt=None, stop_after_epoch=None):
    import torch
    import torch.nn as nn
    import part2.recurrent as recurrent

    opt = OPT_KWARGS if opt is None else opt
    model.to(device)
    criterion = nn.NLLLoss()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=opt["learning_rate"], weight_decay=opt["weight_decay"])
    state = {"epoch": 0, "best_loss": float("inf"), "best_epoch": 0, "best_state": None, "bad": 0, "history": []}
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        optimizer.load_state_dict(ck["optimizer"])
        state = ck["state"]
        print(f"Resuming from checkpoint after epoch {state['epoch']} (best epoch {state['best_epoch']})")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(state["epoch"] + 1, opt["max_epochs"] + 1):
        if state["bad"] >= opt["patience"] or (stop_after_epoch is not None and epoch > stop_after_epoch):
            break
        t0 = time.time()
        torch.manual_seed(shuffle_seed * 1000 + epoch)  # dropout masks: same in a resumed run as in an uninterrupted one
        # A fresh loader per epoch, seeded from (seed, epoch), so a resumed run shuffles like an uninterrupted one
        loader = recurrent._make_loader(train_ids, train_labels, opt["batch_size"], pad_id, shuffle=True,
                                        seed=shuffle_seed * 100 + epoch)
        m = recurrent.training_one_epoch_clipped(model, loader, optimizer, criterion, device, opt["clip_grad_norm"])
        es = recurrent._scores(recurrent.predict_logprobs_ids(model, es_ids, opt["batch_size"], pad_id, device), es_labels)
        improved = es["loss"] < state["best_loss"] - opt["min_delta"]
        if improved:
            state.update(best_loss=es["loss"], best_epoch=epoch, best_state=_trainable_state(model), bad=0)
        else:
            state["bad"] += 1
        state["history"].append({"epoch": epoch, "train_loss": m["loss"], "train_accuracy": m["accuracy"],
                                 "es_loss": es["loss"], "es_accuracy": es["accuracy"], "improved": improved,
                                 "seconds": time.time() - t0,
                                 **{k: v for k, v in m.items() if k not in ("loss", "accuracy")}})
        state["epoch"] = epoch
        print(f"  epoch {epoch:02d} | train loss {m['loss']:.4f} acc {m['accuracy']:.4f} | "
              f"early-stop loss {es['loss']:.4f} acc {es['accuracy']:.4f}{' *' if improved else ''} | {time.time() - t0:.0f}s")
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"model": _trainable_state(model), "optimizer": optimizer.state_dict(), "state": state}, tmp)
        tmp.replace(ckpt_path)

    if state["best_state"] is None:
        raise RuntimeError("The early-stopping loss was never finite, so there is no checkpoint to restore")
    model.load_state_dict(state["best_state"], strict=False)
    return model, state


# ---------------------------------------------------------------------------
# Preflight: cheap checks that run BEFORE the long training, so a bug costs seconds, not hours
# ---------------------------------------------------------------------------

class PreflightError(AssertionError):
    pass


def _check(cond, msg):
    if not cond:
        raise PreflightError(msg)
    print(f"  [ok] {msg}")


def preflight(sets, df_train, df_val, full_emb, emb, tokenizer, pad_id, seed=42):
    """
    Checks, in order (stops at the first failure with a clear message):
      1. settings still match Project 2's saved config for this system (if the config file is in the repo),
      2. the six Task 4 sets are there, labelled 0/1, non-empty, paired sets aligned,
      3. tokenizer: lengths 1..512, few <unk> on IMDB, negation kept, truncation works,
      4. embeddings: frozen, row of a known word equals the table, <pad> is zero,
      5. model: right shape and trainable-parameter count, log-probs are valid, padding does not change output,
      6. tiny training on CPU: loss falls on 64 reviews, no NaN, best-epoch restore works,
      7. checkpoint resume: 2 epochs straight == 1 epoch + resume + 1 epoch (same weights),
      8. weights save/load round trip gives identical predictions,
      9. scoring path: compute_metrics runs on real Task 4 rows and the output JSON has the keys run_task4.py reads.
    """
    import tempfile

    import torch
    import torch.nn as nn
    import part2.recurrent as recurrent

    print("Preflight checks:")
    # 1. config
    cfg_path = PART2_DIR / "results" / "sentiment" / SYSTEM_NAME / "seed-42" / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        _check(cfg["max_tokens"] == MAX_TOKENS, f"max_tokens {MAX_TOKENS} == Project 2 config")
        _check(cfg["regressor_kwargs"] == {**REGRESSOR_KWARGS, "num_classes": NUM_CLASSES}, "classifier settings == Project 2 config")
        _check({k: v for k, v in cfg["opt_kwargs"].items()} == OPT_KWARGS, "optimiser settings == Project 2 config")
        want = {**ENC_KWARGS, "freeze_embeddings": True, "padding_idx": 0}
        _check(cfg["enc_kwargs"] == want, "encoder settings (frozen, meanmax, bidirectional) == Project 2 config")
    else:
        print(f"  [skip] {cfg_path} not found, not comparing with Project 2's config")

    # 2. data
    _check(sorted(sets) == sorted(P2_SETS) or set(P2_SETS) <= set(sets), f"all {len(P2_SETS)} Task 4 sets loaded")
    for key in P2_SETS:
        rows = sets[key]
        _check(len(rows) > 0 and all(r["label"] in (0, 1) for r in rows) and all(len(r["text"].strip()) > 0 for r in rows),
               f"{key}: {len(rows)} rows, labels 0/1, no empty text")
    _check(set(df_train["label"]) == {0, 1} and set(df_val["label"]) == {0, 1}, "IMDB train/validation labels are 0/1")
    _check(len(set(df_train["text_clean"]) & set(df_val["text_clean"])) == 0, "validation reviews are not in the training set")

    # 3. tokenizer
    sample = list(df_train["text_clean"][:200])
    ids = [tokenizer.ids(t) for t in sample]
    lens = [len(x) for x in ids]
    _check(min(lens) >= 1 and max(lens) <= MAX_TOKENS, f"token lengths in 1..{MAX_TOKENS} (max seen {max(lens)})")
    unk = emb.vocab.default_index
    unk_frac = sum(i == unk for x in ids for i in x) / sum(lens)
    _check(unk_frac < 0.05, f"<unk> fraction on IMDB sample is {100 * unk_frac:.2f}% (< 5%)")
    toks = tokenizer.tokens("This movie was not good, it never ended.")
    _check("not" in toks and "never" in toks, f"negation words kept by the tokenizer: {toks}")
    long_text = " ".join(["good"] * 2000)
    _check(len(tokenizer.ids(long_text)) == MAX_TOKENS, f"a 2,000-word review is cut to {MAX_TOKENS} tokens")
    _check(len(tokenizer.ids("")) == 1, "an empty text still gives one token (the LSTM needs length >= 1)")

    # 4. embeddings
    w = next(t for t in tokenizer.tokens(sample[0]) if t in emb.vocab and t not in (emb.pad_token, emb.unk_token))
    _check(np.array_equal(emb.vectors[emb.vocab.index(w)], full_emb.vectors[full_emb.vocab.index(w)]),
           f"compact-table vector of '{w}' equals the full fastText vector")
    _check(float(np.abs(emb.vectors[pad_id]).sum()) == 0.0, "<pad> vector is all zeros")

    # 5. model
    model = recurrent.build_model(emb.vectors, True, pad_id, NUM_CLASSES, ENC_KWARGS, REGRESSOR_KWARGS, init_seed=seed)
    emb_before = model.encoder.embedding.weight.detach().clone()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hidden = ENC_KWARGS["hidden_size"]
    _check(not model.encoder.embedding.weight.requires_grad, "embedding table is frozen")
    _check(model.encoder.enc_dim == hidden * 2 * 2, f"encoder output size {model.encoder.enc_dim} (= 64 x 2 directions x mean+max)")
    _check(0 < n_train < 1_000_000, f"{n_train:,} trainable parameters (LSTM + classifier only)")
    model.eval()
    batch = [tokenizer.ids(t) for t in sample[:4]]
    lp = recurrent.predict_logprobs_ids(model, batch, 4, pad_id, torch.device("cpu"))
    _check(lp.shape == (4, 2) and np.allclose(np.exp(lp).sum(1), 1.0, atol=1e-4) and np.isfinite(lp).all(), "log-probs have shape (4, 2), sum to 1, are finite")
    solo = recurrent.predict_logprobs_ids(model, batch[:1], 1, pad_id, torch.device("cpu"))
    _check(np.allclose(lp[0], solo[0], atol=1e-5), "a review gets the same output alone and padded in a batch")

    # 6-8. tiny CPU training, resume, save/load
    cpu = torch.device("cpu")
    tiny_opt = {**OPT_KWARGS, "max_epochs": 6, "patience": 6, "batch_size": 16}
    sub_tr = df_train.sample(64, random_state=1)
    tr_ids = [tokenizer.ids(t) for t in sub_tr["text_clean"]]
    tr_lab = [int(y) for y in sub_tr["label"]]
    sub_es = df_val.sample(32, random_state=1)
    es_ids = [tokenizer.ids(t) for t in sub_es["text_clean"]]
    es_lab = [int(y) for y in sub_es["label"]]

    def fresh():
        return recurrent.build_model(emb.vectors, True, pad_id, NUM_CLASSES, ENC_KWARGS, REGRESSOR_KWARGS, init_seed=seed)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        m_full, st_full = train_with_resume(fresh(), tr_ids, tr_lab, es_ids, es_lab, pad_id, seed, cpu, tmp / "full.pt", opt=tiny_opt)
        h = st_full["history"]
        _check(all(np.isfinite([e["train_loss"], e["es_loss"]]).all() for e in h), "no NaN/inf in the loss over 6 tiny epochs")
        _check(h[-1]["train_loss"] < h[0]["train_loss"] - 0.02, f"training loss falls on 64 reviews ({h[0]['train_loss']:.3f} -> {h[-1]['train_loss']:.3f})")
        _check(st_full["best_epoch"] >= 1, f"best epoch restored (epoch {st_full['best_epoch']})")
        _check(torch.equal(emb_before, m_full.encoder.embedding.weight.detach()), "frozen embeddings did not change during training")

        # resume: 2 epochs straight vs 1 epoch, 'crash', resume to 2
        two = {**tiny_opt, "max_epochs": 2, "patience": 6}
        a, _ = train_with_resume(fresh(), tr_ids, tr_lab, es_ids, es_lab, pad_id, seed, cpu, tmp / "a.pt", opt=two)
        train_with_resume(fresh(), tr_ids, tr_lab, es_ids, es_lab, pad_id, seed, cpu, tmp / "b.pt", opt=two, stop_after_epoch=1)
        b, st_b = train_with_resume(fresh(), tr_ids, tr_lab, es_ids, es_lab, pad_id, seed, cpu, tmp / "b.pt", opt=two)
        same = all(torch.allclose(x, y, atol=1e-6) for x, y in zip(_trainable_state(a).values(), _trainable_state(b).values()))
        _check(st_b["epoch"] == 2 and same, "resuming from the epoch-1 checkpoint gives the same weights as an uninterrupted run")

        # save / load round trip
        wpath = tmp / "w.pt"
        torch.save({"weights": _trainable_state(m_full)}, wpath)
        m_new = fresh()
        m_new.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=False)["weights"], strict=False)
        p1 = recurrent.predict_logprobs_ids(m_full.eval(), es_ids, 16, pad_id, cpu)
        p2 = recurrent.predict_logprobs_ids(m_new.eval(), es_ids, 16, pad_id, cpu)
        _check(np.allclose(p1, p2, atol=1e-6), "saved weights reload to identical predictions")

    # 9. scoring path
    rows = sets[P2_SETS[0]][:20]
    tx = [clean_html(r["text"]) for r in rows]
    ids_ = [tokenizer.ids(t) for t in tx]
    lp = recurrent.predict_logprobs_ids(m_full.eval(), ids_, 16, pad_id, cpu)
    raw = ["Positive" if p == 1 else "Negative" for p in lp.argmax(1)]
    metrics, predictions = compute_metrics(rows, raw, [1] * len(rows), [len(x) for x in ids_], 0.1)
    _check(metrics["n"] == len(rows) and metrics["invalid_count"] == 0 and 0 <= metrics["accuracy"] <= 1, "compute_metrics works on real Task 4 rows, 0 invalid")
    _check(all(k in predictions for k in ("ids", "gold", "pred", "raw_text")), "output has the keys run_task4.py reads")
    print("Preflight passed.\n")



def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("torch", "numpy", "nltk", "pandas"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 4: Project 2 frozen-fastText BiLSTM baseline")
    ap.add_argument("--smoke", action="store_true", help="10 reviews per set, tiny training -> results/task4/smoke/")
    ap.add_argument("--force", action="store_true", help="redo finished runs (keeps the saved weights unless --retrain)")
    ap.add_argument("--retrain", action="store_true", help="ignore the saved weights/checkpoint and train again")
    ap.add_argument("--score-only", action="store_true", help="do not train; load the saved weights")
    ap.add_argument("--seed", type=int, default=42, help="init and batch-order seed (default 42, as Project 2)")
    ap.add_argument("--preflight", action="store_true", help="run only the checks (a few minutes incl. fastText load), then stop")
    ap.add_argument("--skip-preflight", action="store_true", help="do not run the checks before training")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = ap.parse_args()

    out_dir = TASK4_DIR / "smoke" if args.smoke else TASK4_DIR
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "p2_lstm_ckpt"
    weights_path = ckpt_dir / f"{MODEL_KEY}_seed{args.seed}_weights.pt"

    sets = load_sets()
    if args.smoke:
        sets = smoke_subsample(sets)
    todo = {}
    for key in P2_SETS:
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

    import torch
    import part2.recurrent as recurrent

    device = torch.device(args.device) if args.device else recurrent.default_device()
    print(f"Device: {device}")

    df_train, df_val = load_imdb()
    if args.smoke:
        df_train, df_val = df_train.sample(200, random_state=0), df_val.sample(100, random_state=0)
    task4_texts = [clean_html(r["text"]) for key in P2_SETS for r in sets[key]]
    full_emb = load_fasttext()
    emb, tokenizer = build_tokenizer(full_emb, list(df_train["text_clean"]) + list(df_val["text_clean"]), task4_texts)
    pad_id = emb.vocab.index(emb.pad_token)

    if not args.skip_preflight and not args.score_only:
        preflight(sets, df_train, df_val, full_emb, emb, tokenizer, pad_id, seed=args.seed)
    if args.preflight:
        return

    model = recurrent.build_model(emb.vectors, True, pad_id, NUM_CLASSES, ENC_KWARGS, REGRESSOR_KWARGS, init_seed=args.seed)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_trainable:,} (embeddings frozen)")

    history, best_epoch, train_seconds = None, None, None
    if args.score_only or (weights_path.exists() and not args.retrain):
        print(f"Loading saved weights {weights_path}")
        saved = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["weights"], strict=False)
        history, best_epoch = saved.get("history"), saved.get("best_epoch")
    else:
        if args.retrain and (ckpt_dir / "ckpt.pt").exists():
            (ckpt_dir / "ckpt.pt").unlink()
        train_ids = [tokenizer.ids(t) for t in df_train["text_clean"]]
        train_labels = [int(y) for y in df_train["label"]]
        es_ids = [tokenizer.ids(t) for t in df_val["text_clean"]]
        es_labels = [int(y) for y in df_val["label"]]
        assert min(len(x) for x in train_ids + es_ids) >= 1 and max(len(x) for x in train_ids + es_ids) <= MAX_TOKENS
        opt = {**OPT_KWARGS, "max_epochs": 2} if args.smoke else OPT_KWARGS
        t0 = time.time()
        model, state = train_with_resume(model, train_ids, train_labels, es_ids, es_labels, pad_id,
                                         shuffle_seed=args.seed, device=device, ckpt_path=ckpt_dir / "ckpt.pt", opt=opt)
        train_seconds = time.time() - t0
        history, best_epoch = state["history"], state["best_epoch"]
        print(f"Training done. Best epoch {best_epoch}, early-stopping accuracy "
              f"{state['history'][best_epoch - 1]['es_accuracy']:.4f}")
        torch.save({"weights": _trainable_state(model), "history": history, "best_epoch": best_epoch}, weights_path)

    model.to(device)
    train_acc_note = f"best epoch {best_epoch}" if best_epoch else "loaded"
    for key, rows in todo.items():
        texts = [clean_html(r["text"]) for r in rows]
        t0 = time.perf_counter()
        ids = [tokenizer.ids(t) for t in texts]
        logprobs = recurrent.predict_logprobs_ids(model, ids, OPT_KWARGS["batch_size"], pad_id, device)
        elapsed = time.perf_counter() - t0
        probs = np.exp(logprobs[:, 1])
        preds = logprobs.argmax(axis=1)
        raw = ["Positive" if p == 1 else "Negative" for p in preds]
        n_tok = [len(x) for x in ids]
        metrics, predictions = compute_metrics(rows, raw, [1] * len(rows), n_tok, elapsed)
        predictions["prob_positive"] = [round(float(p), 6) for p in probs]
        unk_id = emb.vocab.default_index
        predictions["unk_fraction"] = [round(sum(i == unk_id for i in x) / len(x), 4) for x in ids]
        payload = {
            "run_id": f"{MODEL_KEY}__{key}",
            "model": MODEL_KEY,
            "model_id": f"Project 2 BiLSTM mean+max, frozen fastText-300d ({SYSTEM_NAME}), one model on all train reviews",
            "classifier": f"{ENC_KWARGS}, MLP {REGRESSOR_KWARGS}, {OPT_KWARGS}, seed {args.seed}, {train_acc_note}",
            "history": history,
            "num_trainable_params": n_trainable,
            "train_seconds": train_seconds,
            "set": key,
            "set_file": SETS[key][0],
            "smoke": bool(args.smoke),
            "package_versions": _versions(),
            "preprocessing": "part2 clean_html + CoherentImdbTokenizer (full, first 512 tokens)",
            "device": str(device),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
            "predictions": predictions,
        }
        path = runs_dir / f"{MODEL_KEY}__{key}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        tmp.replace(path)
        print(f"  [RUN]    {MODEL_KEY}__{key:24s} | acc={metrics['accuracy_pct']:6.2f}% ± "
              f"{metrics['accuracy_se_pct']:.2f} | pos={metrics['pred_pos_pct']:6.2f}% | "
              f"unk={100 * np.mean(predictions['unk_fraction']):.1f}%")


if __name__ == "__main__":
    main()
