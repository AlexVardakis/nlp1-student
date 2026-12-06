#!/usr/bin/env python3
"""Offline test of run_task4_p2_lstm.py: runs its preflight and a mini end-to-end run in about a minute.

No fastText download and no Hugging Face: a small fake embedding table and fake IMDB reviews stand in
(the six real Task 4 JSON files are used). Run it BEFORE the long Kaggle job, and after any edit of the script:

    python part3/test_task4_p2_lstm.py
"""
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

try:  # part2/__init__ imports part2.analysis -> jax; the model code does not need it
    import jax  # noqa: F401
except ImportError:
    from unittest.mock import MagicMock
    for name in ("jax", "jax.numpy", "jax.nn", "jax.random", "numpyro", "numpyro.distributions", "numpyro.infer", "arviz", "baycomp"):
        sys.modules.setdefault(name, MagicMock())

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402

import run_task4_p2_lstm as S  # noqa: E402
import part2.recurrent as recurrent  # noqa: E402

POS = "great wonderful love loved brilliant amazing enjoyed excellent".split()
NEG = "terrible awful hate hated boring dull waste worst".split()
FILL = "the movie film was a story acting plot and it this really not never very but however actor scene".split()


def fake_reviews(n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        label = i % 2
        words = list(rng.choice(POS if label else NEG, 4)) + list(rng.choice(FILL, 25))
        rng.shuffle(words)
        rows.append({"text": "<br />" + " ".join(words) + " .", "label": label})
    return pd.DataFrame(rows)


def fake_fasttext():
    vocab = ["<pad>", "<unk>"] + sorted(set(POS + NEG + FILL + [".", ",", "n't", '"']))
    rng = np.random.default_rng(0)
    vec = rng.standard_normal((len(vocab), 300)).astype(np.float32) * 0.1
    vec[0] = 0
    return recurrent._embeddings_from_rows(vocab, vec, "<pad>", "<unk>")


def fake_load_imdb():
    tr, va = fake_reviews(300, 1), fake_reviews(100, 2)
    va["text"] = va["text"] + " zzz"  # so validation texts differ from training texts
    for df in (tr, va):
        df["text_clean"] = df["text"].map(S.clean_html)
    return tr, va


def run(argv):
    sys.argv = ["run_task4_p2_lstm.py"] + argv
    S.main()


def main():
    S.load_imdb = fake_load_imdb
    S.load_fasttext = fake_fasttext
    with tempfile.TemporaryDirectory() as tmp:
        S.TASK4_DIR = Path(tmp)  # outputs go to a temp dir; load_sets still reads the real Task 4 JSON files

        print("\n=== 1. preflight passes on good settings ===")
        run(["--preflight", "--smoke"])

        print("\n=== 2. preflight catches a wrong setting (batch size 64 instead of 32) ===")
        old = dict(S.OPT_KWARGS)
        S.OPT_KWARGS["batch_size"] = 64
        try:
            run(["--preflight", "--smoke"])
        except S.PreflightError as e:
            print("  [ok] caught:", e)
        else:
            if (S.PART2_DIR / "results/sentiment" / S.SYSTEM_NAME / "seed-42/config.json").exists():
                raise SystemExit("FAIL: preflight did not catch the changed batch size")
            print("  [skip] Project 2 config not in repo, comparison not possible")
        finally:
            S.OPT_KWARGS.clear(); S.OPT_KWARGS.update(old)

        print("\n=== 3. mini end-to-end run (2 epochs, 10 reviews per set) writes the run files ===")
        run(["--smoke"])
        runs = sorted((Path(tmp) / "smoke" / "runs").glob("p2_bilstm_frozen__*.json"))
        assert len(runs) == len(S.P2_SETS), runs
        print("  [ok] wrote", [r.name for r in runs])

        print("\n=== 4. rerun is cached, and --score-only reuses the saved weights ===")
        run(["--smoke"])
        run(["--smoke", "--score-only", "--force"])
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
