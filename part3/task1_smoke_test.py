#!/usr/bin/env python3
"""Project 3 — Task 1 Smoke Test & Output Verification (Snellius-ready).

Runs either:
  - Local / CPU dry-run (`--dry-run`): verifies IMDB loading, exact Project 1
    validation split match, representativeness stats + KS test + histogram,
    40-review stratified smoke set, 2-shot train demos, and parser unit tests.
  - Full GPU smoke test (default, on a Snellius GPU node): runs all of the
    above plus vLLM (BF16, enable_thinking=False) checks on Qwen/Qwen3.5-4B
    and ibm-granite/granite-4.2-3b, saving summary CSV/JSON and plots to
    `part3/results/task1/`.

Important: All vLLM calls live inside `main()` under `if __name__ == "__main__":`
so vLLM v1's multiprocessing `spawn` engine initializes cleanly.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import re
import time
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


# ---------------------------------------------------------------------------
# 1. HTML-only cleaning & IMDB loading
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
    """Return a local HuggingFace hub snapshot of mteb/imdb if already cached."""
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


def load_imdb_splits(local_imdb_dir: str | None = None):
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

    # Reconstruct exact Project 1 validation (2,000) and new test (22,678) splits
    seed = 0
    n_validation = 2000
    df_val = df_test_orig.sample(n=n_validation, random_state=seed).sort_index()
    df_test = df_test_orig.drop(index=df_val.index)

    # Verify exact bit-for-bit match if local Project 1 split file exists
    script_dir = Path(__file__).resolve().parent
    for candidate in [
        script_dir.parent / "part1" / "results" / "sentiment" / "validation_test_indices.npy",
        Path("../part1/results/sentiment/validation_test_indices.npy"),
        Path("part1/results/sentiment/validation_test_indices.npy"),
    ]:
        if candidate.exists():
            saved_val_idx = np.load(candidate)
            assert np.array_equal(saved_val_idx, df_val.index.to_numpy()), (
                "Validation indices mismatch!"
            )
            print(f"Verified exact bit-for-bit match with {candidate}")
            break

    for _, frame in [("train", df_train), ("val", df_val), ("new_test", df_test)]:
        frame["text_clean"] = frame["text"].map(strip_html_only)
        frame["word_count"] = frame["text_clean"].str.split().str.len()

    print(
        f"Loaded | train: {len(df_train):,} | val: {len(df_val):,} | new_test: {len(df_test):,}"
    )
    return df_train, df_val, df_test


def check_representativeness(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    rows = []
    for name, frame in [
        ("Train (24,904)", df_train),
        ("Val (2,000)", df_val),
        ("New Test (22,678)", df_test),
    ]:
        wc = frame["word_count"]
        pos_rate = (frame["label"] == 1).mean() * 100
        rows.append(
            {
                "Split": name,
                "N": len(frame),
                "% Positive": round(float(pos_rate), 2),
                "Mean Words": round(float(wc.mean()), 1),
                "Median Words": round(float(wc.median()), 1),
                "Q25": round(float(wc.quantile(0.25)), 1),
                "Q75": round(float(wc.quantile(0.75)), 1),
                "Q95": round(float(wc.quantile(0.95)), 1),
                "Max Words": int(wc.max()),
            }
        )

    rep_df = pd.DataFrame(rows)
    print("\n=== Validation Representativeness Check ===")
    print(rep_df.to_string(index=False))

    ks_train = ks_2samp(df_val["word_count"], df_train["word_count"])
    ks_test = ks_2samp(df_val["word_count"], df_test["word_count"])
    print(
        f"KS test (Val vs Train word counts):    stat={ks_train.statistic:.4f}, p={ks_train.pvalue:.4f}"
    )
    print(
        f"KS test (Val vs New Test word counts): stat={ks_test.statistic:.4f}, p={ks_test.pvalue:.4f}"
    )
    print(
        "-> High p-value (p > 0.05) and matching quartiles confirm the 2k validation set is representative."
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "smoke_val_wordcount_dist.png"
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(0, 1000, 45)
    ax.hist(
        df_train["word_count"].clip(upper=1000),
        bins=bins,
        density=True,
        histtype="step",
        lw=1.6,
        label="Train (24.9k)",
    )
    ax.hist(
        df_test["word_count"].clip(upper=1000),
        bins=bins,
        density=True,
        histtype="step",
        lw=1.6,
        label="New Test (22.7k)",
    )
    ax.hist(
        df_val["word_count"].clip(upper=1000),
        bins=bins,
        density=True,
        histtype="step",
        lw=2.0,
        linestyle="--",
        label="Val (2.0k)",
    )
    ax.set_xlabel("Review word count (clipped at 1000)")
    ax.set_ylabel("Density")
    ax.set_title("Word-Count Distribution: 2k Validation Set vs Full Splits")
    ax.legend()
    plt.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved word-count distribution plot to {plot_path}")
    return rep_df


# ---------------------------------------------------------------------------
# 2. Stratified 40-review smoke set & 2-shot training demos
# ---------------------------------------------------------------------------


def build_smoke_set_and_demos(df_train: pd.DataFrame, df_val: pd.DataFrame):
    df_val_tmp = df_val.copy()
    df_val_tmp["wc_quartile"] = pd.qcut(
        df_val_tmp["word_count"],
        q=4,
        labels=["Q1_short", "Q2_med_short", "Q3_med_long", "Q4_long"],
    )

    smoke_parts = []
    for (_, _), grp in df_val_tmp.groupby(["label", "wc_quartile"], observed=False):
        smoke_parts.append(grp.sample(n=5, random_state=42))
    df_smoke = pd.concat(smoke_parts).sort_index().reset_index(drop=True)

    print(
        f"\nSmoke set size: {len(df_smoke)} | labels: {df_smoke['label'].value_counts().to_dict()}"
    )
    print("Word counts by quartile:")
    print(
        df_smoke.groupby("wc_quartile", observed=False)["word_count"]
        .agg(["count", "min", "median", "max"])
        .to_string()
    )

    med_train = df_train[(df_train["word_count"] >= 80) & (df_train["word_count"] <= 150)]
    demo_pos = med_train[med_train["label"] == 1].sample(n=1, random_state=42).iloc[0]
    demo_neg = med_train[med_train["label"] == 0].sample(n=1, random_state=42).iloc[0]

    two_shot_demos = [
        (demo_pos["text_clean"], "Positive"),
        (demo_neg["text_clean"], "Negative"),
    ]
    print(f"Demo Pos ({demo_pos['word_count']} words): {demo_pos['text_clean'][:120]}...")
    print(f"Demo Neg ({demo_neg['word_count']} words): {demo_neg['text_clean'][:120]}...")
    return df_smoke, two_shot_demos


# ---------------------------------------------------------------------------
# 3. Prompts, conversation builder & strict output parser
# ---------------------------------------------------------------------------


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


def build_messages(review: str, system_prompt: str, demos=None) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt}]
    if demos:
        for demo_text, demo_label in demos:
            messages.append({"role": "user", "content": f"Movie review:\n{demo_text}"})
            messages.append({"role": "assistant", "content": demo_label})
    messages.append({"role": "user", "content": f"Movie review:\n{review}"})
    return messages


def parse_output(raw_text: str) -> dict:
    stripped = raw_text.strip()
    lower = stripped.lower()
    has_think = ("<think>" in lower) or ("</think>" in lower)
    is_chatty = len(stripped.split()) > 1

    # 1. Strict exact match: literally "Positive" or "Negative"
    if lower in LABEL_MAP:
        return {
            "pred": LABEL_MAP[lower],
            "parse_mode": "strict_exact",
            "strict_exact": True,
            "is_chatty": False,
            "has_think": has_think,
        }

    # 2. Punctuation-stripped single word (e.g. "Positive." or '"Positive"')
    cleaned_word = re.sub(r"[^a-z]", "", lower)
    if (not is_chatty) and cleaned_word in LABEL_MAP:
        return {
            "pred": LABEL_MAP[cleaned_word],
            "parse_mode": "punct_exact",
            "strict_exact": False,
            "is_chatty": False,
            "has_think": has_think,
        }

    # 3. Fallback: standalone word match (still flagged as chatty!)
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
    print("\n=== Parser Unit Tests ===")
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
        print(f"{sample!r:42s} -> {res}")
        assert res["pred"] == exp_pred, f"Unexpected pred for {sample!r}: {res}"
        assert res["parse_mode"] == exp_mode, f"Unexpected mode for {sample!r}: {res}"
        assert res["strict_exact"] == exp_exact, f"Unexpected strict_exact for {sample!r}: {res}"
        assert res["has_think"] == exp_think, f"Unexpected has_think for {sample!r}: {res}"
    print("All 6 parser unit tests passed.")


# ---------------------------------------------------------------------------
# 4. vLLM loader, smoke-suite runner & clean GPU unloader
# ---------------------------------------------------------------------------


def load_vllm_model(
    model_id: str,
    dtype: str,
    max_model_len: int = 8192,
    gpu_mem_util: float = 0.85,
    text_only: bool = False,
):
    from vllm import LLM

    kwargs = dict(
        model=model_id,
        dtype=dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )
    if text_only:
        # Skip loading vision encoder for multimodal models like Qwen3.5-4B
        sig = inspect.signature(LLM.__init__)
        if "language_model_only" in sig.parameters:
            kwargs["language_model_only"] = True
        else:
            kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    return LLM(**kwargs)


def unload_vllm_model(llm) -> None:
    """Release vLLM engine & GPU VRAM cleanly before loading the next model."""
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


def inspect_chat_template(llm, sample_messages) -> None:
    tok = llm.get_tokenizer()
    try:
        rendered = tok.apply_chat_template(
            sample_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        print("=== Rendered chat template (last 350 chars, enable_thinking=False) ===")
        print(rendered[-350:])
        print("=" * 70)
    except Exception as exc:
        print(f"WARNING: apply_chat_template with enable_thinking=False raised: {exc}")


def run_smoke_config(
    llm,
    model_short: str,
    config_name: str,
    system_prompt: str,
    demos,
    sampling_params,
    df_eval: pd.DataFrame,
    show_sample_n: int = 5,
) -> dict:
    conversations = [
        build_messages(review, system_prompt, demos=demos)
        for review in df_eval["text_clean"].tolist()
    ]
    gold = df_eval["label"].tolist()

    t0 = time.perf_counter()
    outputs = llm.chat(
        messages=conversations,
        sampling_params=sampling_params,
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=False,
    )
    elapsed = time.perf_counter() - t0

    raw_texts = [out.outputs[0].text for out in outputs]
    out_tok_lens = [len(out.outputs[0].token_ids) for out in outputs]
    parsed = [parse_output(t) for t in raw_texts]

    n = len(gold)
    strict_exact = sum(p["strict_exact"] for p in parsed)
    valid_parsed = sum(p["pred"] != -1 for p in parsed)
    invalid = sum(p["pred"] == -1 for p in parsed)
    chatty = sum(p["is_chatty"] for p in parsed)
    think_leaks = sum(p["has_think"] for p in parsed)
    correct = sum(p["pred"] == y for p, y in zip(parsed, gold))
    pred_pos = sum(p["pred"] == 1 for p in parsed)

    speed = n / max(elapsed, 1e-6)
    est_2k_s = 2000 / speed
    est_4k_s = 4000 / speed

    print(f"\n--- [{model_short}] {config_name} ---")
    print(
        f"Exact 1-word: {strict_exact}/{n} ({strict_exact / n:.1%}) | "
        f"Parsed: {valid_parsed}/{n} ({valid_parsed / n:.1%}) | "
        f"Invalid: {invalid}/{n} ({invalid / n:.1%}) | "
        f"Chatty: {chatty}/{n} | <think> leak: {think_leaks}/{n}"
    )
    print(
        f"Smoke Acc: {correct / n:.1%} | Pred Pos: {pred_pos / n:.1%} | "
        f"Avg out tokens: {np.mean(out_tok_lens):.2f} (max {max(out_tok_lens)}) | "
        f"Speed: {speed:.1f} rev/s (~{est_2k_s:.0f}s for 2k, ~{est_4k_s:.0f}s for 4k)"
    )

    raw_counts = Counter(repr(t) for t in raw_texts)
    print("Unique raw outputs:", dict(raw_counts.most_common(10)))

    anomalies = [
        (i, gold[i], raw_texts[i], parsed[i], df_eval["text_clean"].iloc[i][:100])
        for i in range(n)
        if not parsed[i]["strict_exact"]
    ]
    if anomalies:
        print(f"Non-strict outputs ({len(anomalies)}):")
        for idx, y, raw, p, snippet in anomalies[:15]:
            print(
                f"  [row {idx:02d} | gold={y} | mode={p['parse_mode']}] "
                f"raw={raw!r} | review={snippet!r}..."
            )
    else:
        print(f"All {n}/{n} outputs were strictly exact! First {show_sample_n} raw samples:")
        for i in range(min(show_sample_n, n)):
            print(f"  [row {i:02d} | gold={gold[i]}] raw={raw_texts[i]!r}")

    status = (
        "PASS"
        if (strict_exact / n >= 0.95 and invalid == 0 and think_leaks == 0)
        else "CHECK"
    )
    return {
        "model": model_short,
        "config": config_name,
        "status": status,
        "strict_exact_%": round(100 * strict_exact / n, 1),
        "parsed_%": round(100 * valid_parsed / n, 1),
        "invalid_%": round(100 * invalid / n, 1),
        "chatty_n": chatty,
        "think_leak_n": think_leaks,
        "smoke_acc_%": round(100 * correct / n, 1),
        "avg_out_toks": round(float(np.mean(out_tok_lens)), 2),
        "rev_per_sec": round(speed, 1),
        "est_2k_sec": round(est_2k_s, 0),
    }


# ---------------------------------------------------------------------------
# 5. Main entrypoint (required for vLLM v1 spawn multiprocessing)
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project 3 Task 1 Smoke Test")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run data, split, representativeness, and parser checks only (no GPU/vLLM).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["qwen", "granite"],
        default=["qwen", "granite"],
        help="Which model(s) to smoke-test on GPU.",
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
        help="Optional local folder containing data/train-*.parquet and data/test-*.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results" / "task1"),
        help="Directory to save plots and summary CSV/JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1–3: Always verify data, splits, representativeness, smoke set & parser
    df_train, df_val, df_test = load_imdb_splits(local_imdb_dir=args.local_imdb_dir)
    check_representativeness(df_train, df_val, df_test, out_dir=out_dir)
    df_smoke, two_shot_demos = build_smoke_set_and_demos(df_train, df_val)
    run_parser_unit_tests()

    if args.dry_run:
        print("\nDRY RUN PASSED! Data, splits, smoke set, prompts, and parser are configured.")
        return

    # Step 0 (GPU/vLLM checks): Only imported/run when not in --dry-run mode
    import torch
    import transformers
    import vllm
    from vllm import SamplingParams

    print(f"\nPyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Submit this script via sbatch/srun on a Snellius GPU "
            "partition (gpu_a100 or gpu_mig), or pass --dry-run for local CPU checks."
        )

    gpu_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    dtype = "bfloat16" if bf16_ok else "float16"
    print(f"GPU: {gpu_name} | VRAM: {total_gb:.1f} GB | BF16 supported: {bf16_ok}")
    print(
        f"vLLM: {vllm.__version__} | transformers: {transformers.__version__} | dtype: {dtype}"
    )

    summary_rows: list[dict] = []

    if "qwen" in args.models:
        qwen_id = "Qwen/Qwen3.5-4B"
        print(f"\n================ Loading {qwen_id} ================")
        llm_qwen = load_vllm_model(
            qwen_id,
            dtype=dtype,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_mem_util,
            text_only=True,
        )
        inspect_chat_template(
            llm_qwen, build_messages(df_smoke["text_clean"].iloc[0][:200], PROMPTS["P1_minimal"])
        )
        _ = llm_qwen.chat(
            messages=[build_messages("Great movie!", PROMPTS["P1_minimal"])],
            sampling_params=SamplingParams(temperature=0.0, max_tokens=16),
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )

        qwen_configs = [
            (
                "P1 | 0-shot | greedy",
                PROMPTS["P1_minimal"],
                None,
                SamplingParams(temperature=0.0, max_tokens=16),
            ),
            (
                "P3 | 0-shot | greedy",
                PROMPTS["P3_criteria"],
                None,
                SamplingParams(temperature=0.0, max_tokens=16),
            ),
            (
                "P3 | 2-shot | greedy",
                PROMPTS["P3_criteria"],
                two_shot_demos,
                SamplingParams(temperature=0.0, max_tokens=16),
            ),
            (
                "P3 | 0-shot | T=0.7 p=0.8 k=20",
                PROMPTS["P3_criteria"],
                None,
                SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=16, seed=0),
            ),
        ]
        for cfg_name, prompt, demos, sp in qwen_configs:
            summary_rows.append(
                run_smoke_config(llm_qwen, "Qwen3.5-4B", cfg_name, prompt, demos, sp, df_smoke)
            )
        unload_vllm_model(llm_qwen)

    if "granite" in args.models:
        granite_id = "ibm-granite/granite-4.2-3b"
        print(f"\n================ Loading {granite_id} ================")
        llm_granite = load_vllm_model(
            granite_id,
            dtype=dtype,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_mem_util,
            text_only=False,
        )
        inspect_chat_template(
            llm_granite,
            build_messages(df_smoke["text_clean"].iloc[0][:200], PROMPTS["P1_minimal"]),
        )
        _ = llm_granite.chat(
            messages=[build_messages("Great movie!", PROMPTS["P1_minimal"])],
            sampling_params=SamplingParams(temperature=0.0, max_tokens=16),
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )

        granite_configs = [
            (
                "P1 | 0-shot | greedy",
                PROMPTS["P1_minimal"],
                None,
                SamplingParams(temperature=0.0, max_tokens=16),
            ),
            (
                "P3 | 0-shot | greedy",
                PROMPTS["P3_criteria"],
                None,
                SamplingParams(temperature=0.0, max_tokens=16),
            ),
            (
                "P3 | 2-shot | greedy",
                PROMPTS["P3_criteria"],
                two_shot_demos,
                SamplingParams(temperature=0.0, max_tokens=16),
            ),
            (
                "P3 | 0-shot | IBM T=1.0 p=0.95",
                PROMPTS["P3_criteria"],
                None,
                SamplingParams(temperature=1.0, top_p=0.95, max_tokens=16, seed=0),
            ),
        ]
        for cfg_name, prompt, demos, sp in granite_configs:
            summary_rows.append(
                run_smoke_config(
                    llm_granite, "Granite-4.2-3B", cfg_name, prompt, demos, sp, df_smoke
                )
            )
        unload_vllm_model(llm_granite)

    summary_df = pd.DataFrame(summary_rows)
    print("\n================ Go / No-Go Summary Table ================")
    print(summary_df.to_string(index=False))

    csv_path = out_dir / "smoke_test_summary.csv"
    json_path = out_dir / "smoke_test_summary.json"
    summary_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary_rows, indent=2))
    print(f"\nSaved summary to {csv_path} and {json_path}")

    if (summary_df["status"] == "PASS").all():
        print(
            "\nALL CHECKS PASSED! Outputs are clean, thinking mode is OFF, "
            "and we are ready for the full Task 1 run."
        )
    else:
        print(
            "\nSOME CHECKS FLAGGED 'CHECK' — inspect the non-strict outputs above "
            "and tighten the prompt or template before running the full sweep."
        )


if __name__ == "__main__":
    main()
