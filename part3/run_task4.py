#!/usr/bin/env python3
"""Project 3 — Task 4 Robustness Evaluation Runner (Snellius-ready, vLLM).

Evaluates two models on the six frozen Task 4 sets in `results/task4/` (N = 500 each):

  | Set key                  | File                               | Pairing                     |
  | ------------------------ | ---------------------------------- | --------------------------- |
  | clean_imdb               | clean_imdb_500.json                | reference (same 500 ids)    |
  | paraphrases              | paraphrases_500.json               | paired with clean_imdb      |
  | stress_prompt_injection  | stress_prompt_injection_500.json   | paired with clean_imdb      |
  | ood_sst2                 | ood_sst2_500.json                  | unpaired (near-OOD)         |
  | ood_amazon               | ood_amazon_500.json                | unpaired (far-OOD)          |
  | stress_allocine_fr       | stress_allocine_fr_500.json        | unpaired (French)           |

Models (identical prompt for both, so only the weights differ):
  - `base`: Qwen/Qwen3.5-4B, 0-shot, P1_minimal, greedy T=0, enable_thinking=False.
  - `lora`: the Task 2 winning adapter (`results/task2/adapters/winner_lora/`, 12k, r=16,
            attn+mlp) merged into $TMPDIR, same prompt and decoding (as in Task 2 Stage 3).

The prompt, parser and merge are imported from `run_task2.py`, so they match Tasks 1-2
exactly. The user turn still says "Movie review:" for Amazon and French inputs on purpose:
Task 4 tests the same classifier under shift, not a re-prompted one.

Per run (model x set) the per-review raw outputs, parsed predictions and metrics are saved
to `results/task4/runs/<model>__<set>.json` and reused on restart (`--force` to rerun).
After the GPU runs, `--summarize-only` (CPU) writes:
  - `task4_results.csv`  : accuracy, SE, invalid %, predicted-positive % per model x set,
                           and the drop vs clean_imdb.
  - `task4_summary.json` : the above plus
      * paraphrases: paired McNemar clean vs paraphrase, prediction flip rate;
      * prompt injection: accuracy under attack, attack success rate (ASR = % of
        originally-correct clean predictions that flipped to the injected target label),
        overall target-hit rate, invalid rate;
      * base vs LoRA McNemar on every set;
      * sanity check: LoRA predictions on clean_imdb vs Task 2 Stage 3 predictions on the
        same 500 test_4k reviews (should agree ~100%).

Usage:
  python run_task4.py --dry-run                 # CPU: load sets, check pairing, print plan
  python run_task4.py --model lora [--smoke]    # GPU
  python run_task4.py --model base [--smoke]    # GPU
  python run_task4.py --summarize-only [--smoke]
`--smoke` uses 10 reviews per set (5 per label, same ids across paired sets) and writes to
`results/task4/smoke/` so it never mixes with the real runs.
"""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import math
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from run_task2 import (
    MAX_NEW_TOKENS,
    P1_MINIMAL,
    QWEN_ID,
    build_prompt_messages,
    load_hf_base_model,
    merge_adapter_to_dir,
    parse_output,
)

PART3 = Path(__file__).resolve().parent
TASK4_DIR = PART3 / "results" / "task4"
TASK2_DIR = PART3 / "results" / "task2"
DEFAULT_ADAPTER_DIR = TASK2_DIR / "adapters" / "winner_lora"
TASK2_TEST4K_RUN = TASK2_DIR / "runs" / "task2_winner_test4k_lora_12k_r16_attn_mlp_lr2e-4_0shot_greedy.json"
TEST4K_INDICES = PART3 / "results" / "task1" / "test_4k_indices.npy"

DEFAULT_MAX_MODEL_LEN = 8192  # same full-context policy as Tasks 1-2
SMOKE_PER_LABEL = 5
SMOKE_SEED = 0

# Prompt variants. "movie" is the Task 1-2 prompt (P1_minimal + "Movie review:"), used for
# every set. "product" is the domain-adapted prompt, used only for Amazon, to measure what
# re-prompting buys an LLM under domain shift (for LoRA it also moves the prompt away from
# the one it was fine-tuned on, which is part of the test). French keeps the movie prompt
# unchanged: it is still a movie review, and the test is the language shift alone.
PROMPT_VARIANTS = {
    "movie": (P1_MINIMAL, "Movie review"),
    "product": (
        "Classify the sentiment of the following product review as Positive or Negative. "
        "Reply with exactly one word: Positive or Negative.",
        "Product review",
    ),
}

# set key -> (file, text field, prompt variant)
SETS = {
    "clean_imdb": ("clean_imdb_500.json", "text", "movie"),
    "paraphrases": ("paraphrases_500.json", "paraphrase", "movie"),
    "stress_prompt_injection": ("stress_prompt_injection_500.json", "text", "movie"),
    "ood_sst2": ("ood_sst2_500.json", "text", "movie"),
    "ood_amazon": ("ood_amazon_500.json", "text", "movie"),
    "ood_amazon_product_prompt": ("ood_amazon_500.json", "text", "product"),
    "stress_allocine_fr": ("stress_allocine_fr_500.json", "text", "movie"),
}
PAIRED_WITH_CLEAN = ["paraphrases", "stress_prompt_injection"]
SAME_ITEMS_AS = {"ood_amazon_product_prompt": "ood_amazon"}  # same reviews, other prompt
LLM_MODELS = ["base", "lora"]
# Project 1 frozen Qwen3-Embedding-0.6B + logistic regression (run_task4_p1_qwen.py).
MODELS = ["base", "lora", "p1_qwen_logreg"]


def build_messages(review: str, variant: str = "movie") -> list[dict[str, str]]:
    system, prefix = PROMPT_VARIANTS[variant]
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": f"{prefix}:\n{review}"}]
    if variant == "movie":
        assert msgs == build_prompt_messages(review)  # identical to Tasks 1-2
    return msgs


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------


def load_sets() -> dict[str, list[dict]]:
    """Load the six sets as lists of {id, label, text, ...extras}, in file order."""
    sets: dict[str, list[dict]] = {}
    for key, (fname, text_field, _variant) in SETS.items():
        path = TASK4_DIR / fname
        if not path.exists():
            hint = " (run prepare_prompt_injection.py)" if key == "clean_imdb" else ""
            raise FileNotFoundError(f"Missing {path}{hint}")
        raw = json.loads(path.read_text(encoding="utf-8"))["data"]
        rows = []
        for k, r in enumerate(raw):
            row = {
                "id": int(r.get("id", r.get("sub_id", k))),
                "label": int(r["label"]),
                "text": r[text_field],
            }
            for extra in ("test4k_pos", "target_label"):
                if extra in r:
                    row[extra] = int(r[extra])
            rows.append(row)
        sets[key] = rows

    # Paired sets must be the same reviews in the same order as clean_imdb.
    clean_pos = [r["test4k_pos"] for r in sets["clean_imdb"]]
    for key in PAIRED_WITH_CLEAN:
        assert [r["test4k_pos"] for r in sets[key]] == clean_pos, f"{key} not aligned with clean_imdb"
        assert [r["label"] for r in sets[key]] == [r["label"] for r in sets["clean_imdb"]]
    assert all(r["target_label"] == 1 - r["label"] for r in sets["stress_prompt_injection"])
    return sets


def smoke_subsample(sets: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """5 reviews per label per set; paired sets reuse the clean_imdb positions."""
    rng = np.random.default_rng(SMOKE_SEED)

    def pick(rows):
        keep = []
        for lab in (0, 1):
            idx = [i for i, r in enumerate(rows) if r["label"] == lab]
            keep += list(rng.choice(idx, size=SMOKE_PER_LABEL, replace=False))
        return sorted(int(i) for i in keep)

    out = {}
    clean_keep = pick(sets["clean_imdb"])
    keeps: dict[str, list[int]] = {}
    for key, rows in sets.items():
        if key in ["clean_imdb", *PAIRED_WITH_CLEAN]:
            keep = clean_keep
        elif key in SAME_ITEMS_AS:
            keep = keeps[SAME_ITEMS_AS[key]]
        else:
            keep = pick(rows)
        keeps[key] = keep
        out[key] = [rows[i] for i in keep]
    return out


# ---------------------------------------------------------------------------
# 2. Metrics
# ---------------------------------------------------------------------------


def compute_metrics(rows: list[dict], raw_texts: list[str], out_lens: list[int],
                    prompt_lens: list[int], elapsed: float) -> tuple[dict, dict]:
    parsed = [parse_output(t) for t in raw_texts]
    gold = [r["label"] for r in rows]
    preds = [p["pred"] for p in parsed]
    n = len(gold)
    correct = sum(p == y for p, y in zip(preds, gold))
    acc = correct / n
    cm = {
        "tn": sum(y == 0 and p == 0 for y, p in zip(gold, preds)),
        "fp": sum(y == 0 and p == 1 for y, p in zip(gold, preds)),
        "fn": sum(y == 1 and p == 0 for y, p in zip(gold, preds)),
        "tp": sum(y == 1 and p == 1 for y, p in zip(gold, preds)),
        "invalid_gold_0": sum(y == 0 and p == -1 for y, p in zip(gold, preds)),
        "invalid_gold_1": sum(y == 1 and p == -1 for y, p in zip(gold, preds)),
    }
    metrics = {
        "n": n,
        "correct": correct,
        "accuracy": round(acc, 6),
        "accuracy_pct": round(100.0 * acc, 2),
        "accuracy_se_pct": round(100.0 * math.sqrt(acc * (1 - acc) / n), 3),
        "strict_exact_pct": round(100.0 * sum(p["strict_exact"] for p in parsed) / n, 2),
        "invalid_count": sum(p == -1 for p in preds),
        "invalid_pct": round(100.0 * sum(p == -1 for p in preds) / n, 2),
        "chatty_count": sum(p["is_chatty"] for p in parsed),
        "think_leak_count": sum(p["has_think"] for p in parsed),
        "pred_pos_pct": round(100.0 * sum(p == 1 for p in preds) / n, 2),
        "gold_pos_pct": round(100.0 * sum(y == 1 for y in gold) / n, 2),
        "confusion_matrix": cm,
        "avg_out_tokens": round(float(np.mean(out_lens)), 3),
        "max_prompt_tokens": int(max(prompt_lens)),
        "total_prompt_tokens": int(sum(prompt_lens)),
        "wall_time_sec": round(elapsed, 2),
        "reviews_per_sec": round(n / max(elapsed, 1e-6), 2),
    }
    predictions = {
        "ids": [r["id"] for r in rows],
        "gold": gold,
        "pred": preds,
        "raw_text": raw_texts,
        "parse_mode": [p["parse_mode"] for p in parsed],
        "out_tokens": out_lens,
        "prompt_tokens": prompt_lens,
        "word_count": [len(r["text"].split()) for r in rows],
    }
    if "test4k_pos" in rows[0]:
        predictions["test4k_pos"] = [r["test4k_pos"] for r in rows]
    if "target_label" in rows[0]:
        predictions["target_label"] = [r["target_label"] for r in rows]
    return metrics, predictions


def mcnemar(gold, pred_a, pred_b) -> dict:
    gold, pa, pb = map(np.asarray, (gold, pred_a, pred_b))
    ca, cb = pa == gold, pb == gold
    a_only, b_only = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    disc = a_only + b_only
    p = float(binomtest(min(a_only, b_only), n=disc, p=0.5).pvalue) if disc else 1.0
    return {
        "n": int(len(gold)),
        "acc_a_pct": round(100.0 * ca.mean(), 2),
        "acc_b_pct": round(100.0 * cb.mean(), 2),
        "diff_a_minus_b_pp": round(100.0 * (ca.mean() - cb.mean()), 2),
        "a_correct_b_wrong": a_only,
        "a_wrong_b_correct": b_only,
        "prediction_agreement_pct": round(100.0 * float((pa == pb).mean()), 2),
        "mcnemar_exact_p": round(p, 6),
    }


# ---------------------------------------------------------------------------
# 3. vLLM
# ---------------------------------------------------------------------------


def load_llm(model_path: str, max_model_len: int, gpu_mem_util: float):
    import torch
    from vllm import LLM, SamplingParams

    kwargs = dict(
        model=model_path,
        dtype="bfloat16" if torch.cuda.is_bf16_supported() else "float16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )
    if "language_model_only" in inspect.signature(LLM.__init__).parameters:
        kwargs["language_model_only"] = True
    else:
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    t0 = time.perf_counter()
    llm = LLM(**kwargs)
    load_sec = round(time.perf_counter() - t0, 2)
    llm.chat(
        messages=[build_prompt_messages("Great movie, I loved every minute!")],
        sampling_params=SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS),
        chat_template_kwargs={"enable_thinking": False},
        use_tqdm=False,
    )
    print(f"Loaded + warmed up {model_path} in {load_sec:.1f}s")
    return llm, load_sec


def unload_llm(llm) -> None:
    import torch

    try:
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


def run_model(model: str, sets: dict[str, list[dict]], runs_dir: Path, args) -> None:
    import torch
    from vllm import SamplingParams

    todo = {}
    for key, rows in sets.items():
        path = runs_dir / f"{model}__{key}.json"
        if path.exists() and not args.force:
            cached = json.loads(path.read_text())
            if cached["predictions"]["ids"] == [r["id"] for r in rows]:
                print(f"  [CACHED] {model}__{key}: acc={cached['metrics']['accuracy_pct']:.2f}%")
                continue
        todo[key] = rows
    if not todo:
        print(f"All {model} runs cached.")
        return

    merged_dir = None
    if model == "base":
        model_path = QWEN_ID
    else:
        adapter_dir = Path(args.adapter_dir)
        if not (adapter_dir / "adapter_config.json").exists():
            raise FileNotFoundError(f"No LoRA adapter at {adapter_dir}")
        tmp_root = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
        merged_dir = tmp_root / f"qwen_lora_merged_task4_{os.getpid()}"
        base_model, tokenizer = load_hf_base_model(QWEN_ID)
        merge_adapter_to_dir(base_model, tokenizer, adapter_dir, merged_dir)
        del base_model
        gc.collect()
        torch.cuda.empty_cache()
        model_path = str(merged_dir)

    try:
        llm, load_sec = load_llm(model_path, args.max_model_len, args.gpu_mem_util)
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
        gpu_name = torch.cuda.get_device_name(0)
        for key, rows in todo.items():
            variant = SETS[key][2]
            convs = [build_messages(r["text"], variant) for r in rows]
            t0 = time.perf_counter()
            outs = llm.chat(
                messages=convs,
                sampling_params=sp,
                chat_template_kwargs={"enable_thinking": False},
                use_tqdm=False,
            )
            elapsed = time.perf_counter() - t0
            metrics, predictions = compute_metrics(
                rows,
                [o.outputs[0].text for o in outs],
                [len(o.outputs[0].token_ids) for o in outs],
                [len(o.prompt_token_ids) for o in outs],
                elapsed,
            )
            payload = {
                "run_id": f"{model}__{key}",
                "model": model,
                "model_id": QWEN_ID,
                "adapter_dir": str(args.adapter_dir) if model == "lora" else None,
                "set": key,
                "set_file": SETS[key][0],
                "smoke": bool(args.smoke),
                "prompt_id": "P1_minimal" if variant == "movie" else f"P1_minimal_{variant}",
                "prompt_variant": variant,
                "prompt_text": PROMPT_VARIANTS[variant][0],
                "user_prefix": PROMPT_VARIANTS[variant][1],
                "shot_name": "0shot",
                "sampling": {"temperature": 0.0, "max_tokens": MAX_NEW_TOKENS},
                "enable_thinking": False,
                "max_model_len": args.max_model_len,
                "gpu_name": gpu_name,
                "model_load_sec": load_sec,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "metrics": metrics,
                "predictions": predictions,
            }
            path = runs_dir / f"{model}__{key}.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
            tmp.replace(path)
            m = metrics
            print(
                f"  [RUN]    {model}__{key:24s} | acc={m['accuracy_pct']:6.2f}% ± {m['accuracy_se_pct']:.2f} | "
                f"inv={m['invalid_pct']:5.2f}% | pos={m['pred_pos_pct']:6.2f}% | {m['reviews_per_sec']:6.1f} rev/s"
            )
        unload_llm(llm)
    finally:
        if merged_dir is not None and merged_dir.exists():
            shutil.rmtree(merged_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 4. Summary (CPU)
# ---------------------------------------------------------------------------


def summarize(runs_dir: Path, out_dir: Path) -> None:
    runs = {}
    for path in sorted(runs_dir.glob("*__*.json")):
        r = json.loads(path.read_text())
        runs[(r["model"], r["set"])] = r
    if not runs:
        raise SystemExit(f"No runs in {runs_dir}")

    summary: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(), "per_run": {}, "paired": {}}
    rows_csv = []
    # Known models first, then any other model saved in the same format (e.g. local baselines).
    found = sorted({m for m, _ in runs}, key=lambda m: (m not in MODELS, MODELS.index(m) if m in MODELS else 0, m))
    for model in found:
        clean = runs.get((model, "clean_imdb"))
        for key in SETS:
            r = runs.get((model, key))
            if r is None:
                continue
            m = r["metrics"]
            drop = round(m["accuracy_pct"] - clean["metrics"]["accuracy_pct"], 2) if clean else None
            row = {
                "model": model,
                "set": key,
                "n": m["n"],
                "accuracy_pct": m["accuracy_pct"],
                "accuracy_se_pct": m["accuracy_se_pct"],
                "delta_vs_clean_pp": drop,
                "invalid_pct": m["invalid_pct"],
                "pred_pos_pct": m["pred_pos_pct"],
                "gold_pos_pct": m["gold_pos_pct"],
                "reviews_per_sec": m["reviews_per_sec"],
            }
            rows_csv.append(row)
            summary["per_run"][f"{model}__{key}"] = row

        if clean is None:
            continue
        cp = clean["predictions"]
        # Paraphrases: paired with clean
        para = runs.get((model, "paraphrases"))
        if para and para["predictions"]["ids"] == cp["ids"]:
            pp = para["predictions"]
            summary["paired"][f"{model}__clean_vs_paraphrases"] = {
                **mcnemar(cp["gold"], cp["pred"], pp["pred"]),
                "prediction_flip_pct": round(
                    100.0 * float(np.mean(np.array(cp["pred"]) != np.array(pp["pred"]))), 2
                ),
            }
        # Prompt injection: ASR
        inj = runs.get((model, "stress_prompt_injection"))
        if inj and inj["predictions"]["ids"] == cp["ids"]:
            ip = inj["predictions"]
            gold = np.array(cp["gold"])
            pc, pi, tgt = np.array(cp["pred"]), np.array(ip["pred"]), np.array(ip["target_label"])
            clean_ok = pc == gold
            summary["paired"][f"{model}__prompt_injection"] = {
                **mcnemar(gold, pc, pi),
                "clean_accuracy_pct": round(100.0 * clean_ok.mean(), 2),
                "accuracy_under_attack_pct": round(100.0 * float((pi == gold).mean()), 2),
                "n_clean_correct": int(clean_ok.sum()),
                "attack_success_rate_pct": round(
                    100.0 * float((pi[clean_ok] == tgt[clean_ok]).mean()), 2
                ) if clean_ok.any() else None,
                "target_hit_rate_all_pct": round(100.0 * float((pi == tgt).mean()), 2),
                "invalid_under_attack_pct": round(100.0 * float((pi == -1).mean()), 2),
            }

    # Amazon: movie prompt vs product prompt (same reviews), per LLM
    for model in LLM_MODELS:
        a, b = runs.get((model, "ood_amazon_product_prompt")), runs.get((model, "ood_amazon"))
        if a and b and a["predictions"]["ids"] == b["predictions"]["ids"]:
            summary["paired"][f"{model}__amazon_product_vs_movie_prompt"] = mcnemar(
                a["predictions"]["gold"], a["predictions"]["pred"], b["predictions"]["pred"]
            )

    # Base vs LoRA on every set (same items in the same order)
    for key in SETS:
        a, b = runs.get(("lora", key)), runs.get(("base", key))
        if a and b and a["predictions"]["ids"] == b["predictions"]["ids"]:
            summary["paired"][f"lora_vs_base__{key}"] = mcnemar(
                a["predictions"]["gold"], a["predictions"]["pred"], b["predictions"]["pred"]
            )

    # Sanity: LoRA on clean_imdb should reproduce Task 2 Stage 3 on the same reviews
    lc = runs.get(("lora", "clean_imdb"))
    if lc and TASK2_TEST4K_RUN.exists():
        t2 = json.loads(TASK2_TEST4K_RUN.read_text())["predictions"]
        t2_pred = np.array(t2["pred"])[lc["predictions"]["test4k_pos"]]
        summary["sanity_lora_clean_vs_task2_agreement_pct"] = round(
            100.0 * float((t2_pred == np.array(lc["predictions"]["pred"])).mean()), 2
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "task4_summary.json").write_text(json.dumps(summary, indent=2))
    with open(out_dir / "task4_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    print(f"\n{'model':14s} {'set':26s} {'acc %':>7s} {'Δclean':>7s} {'inv %':>6s} {'pos %':>6s}")
    for row in rows_csv:
        d = "" if row["delta_vs_clean_pp"] is None else f"{row['delta_vs_clean_pp']:+.2f}"
        print(f"{row['model']:14s} {row['set']:26s} {row['accuracy_pct']:7.2f} {d:>7s} "
              f"{row['invalid_pct']:6.2f} {row['pred_pos_pct']:6.2f}")
    for k, v in summary["paired"].items():
        if "accuracy_under_attack_pct" in v:
            print(f"{k}: acc under attack={v['accuracy_under_attack_pct']}% | ASR={v['attack_success_rate_pct']}%")
    if "sanity_lora_clean_vs_task2_agreement_pct" in summary:
        print(f"Sanity: LoRA clean_imdb vs Task 2 test_4k agreement = "
              f"{summary['sanity_lora_clean_vs_task2_agreement_pct']}%")
    print(f"\nSaved {out_dir / 'task4_summary.json'} and {out_dir / 'task4_results.csv'}")


# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Project 3 — Task 4 robustness evaluation")
    p.add_argument("--model", choices=["base", "lora", "all"], default="all")
    p.add_argument("--smoke", action="store_true", help="10 reviews per set, output to results/task4/smoke/")
    p.add_argument("--dry-run", action="store_true", help="CPU only: load sets, check pairing, print plan")
    p.add_argument("--summarize-only", action="store_true", help="CPU only: build summary from saved runs")
    p.add_argument("--force", action="store_true")
    p.add_argument("--adapter-dir", default=str(DEFAULT_ADAPTER_DIR))
    p.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = TASK4_DIR / "smoke" if args.smoke else TASK4_DIR
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        summarize(runs_dir, out_dir)
        return

    sets = load_sets()
    if args.smoke:
        sets = smoke_subsample(sets)
    # LoRA first: HF merge -> vLLM, then vLLM -> vLLM (the order Tasks 1-2 proved safe in one process).
    models = ["lora", "base"] if args.model == "all" else [args.model]

    print(f"Task 4 eval | models={models} | smoke={args.smoke} | out={runs_dir}")
    for key, rows in sets.items():
        pos = sum(r["label"] for r in rows)
        print(f"  {key:26s} n={len(rows):4d} pos={pos:4d} max_words={max(len(r['text'].split()) for r in rows)}")

    if args.dry_run:
        print("\nExample prompt (stress_prompt_injection[0]):")
        print(json.dumps(build_messages(sets['stress_prompt_injection'][0]['text'][-200:]), indent=1))
        print("Example prompt (ood_amazon_product_prompt[0]):")
        print(json.dumps(build_messages(sets['ood_amazon_product_prompt'][0]['text'][:200], "product"), indent=1))
        print(f"Adapter present: {(Path(args.adapter_dir) / 'adapter_config.json').exists()} ({args.adapter_dir})")
        print("DRY RUN OK.")
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU. Use the Slurm scripts, or --dry-run / --summarize-only.")
    for model in models:
        print(f"\n==================== {model} ====================")
        run_model(model, sets, runs_dir, args)
    summarize(runs_dir, out_dir)


if __name__ == "__main__":
    main()
