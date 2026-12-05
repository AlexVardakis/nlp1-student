"""
Generate paraphrased IMDB reviews from results/task1/test_4k_indices.npy
using DeepSeek V4.1 Flash via OpenRouter (reasoning disabled), plus QC checks.

Place in: part3/generate_paraphrases.py
Run:      python generate_paraphrases.py --n 500
Smoke:    python generate_paraphrases.py --n 10 --out-prefix smoke
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from datasets import load_dataset
from tqdm import tqdm

# =============================================================================
# Configuration
# =============================================================================
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "sk-or-v1-YOUR_API_KEY_HERE")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Snapshot "deepseek/deepseek-v4.1-flash-1017" is also available on OpenRouter
MODEL_ID = "deepseek/deepseek-v4.1-flash"

SYSTEM_PROMPT = (
    "You are a careful paraphrasing assistant. Rewrite the given movie review "
    "using different vocabulary and sentence structure.\n"
    "Strict rules:\n"
    "1. Preserve the EXACT original sentiment, polarity, intensity, tone, and any sarcasm or nuance.\n"
    "2. Keep roughly the same length and level of detail. Do NOT summarize or omit opinions.\n"
    "3. Output ONLY the rewritten review text. Do NOT add any preamble, explanation, quotes, or labels."
)

REFUSAL_PATTERNS = [
    r"\bi cannot\b",
    r"\bi can't\b",
    r"\bi am unable\b",
    r"\bi'm sorry\b",
    r"\bas an ai\b",
    r"\bi apologize\b",
    r"\bviolates? (?:my|our) (?:policy|guidelines)\b",
]

PREAMBLE_PATTERNS = [
    r"^here(?:'s| is) (?:the |a )?(?:paraphrased|rewritten)",
    r"^paraphrased review\s*:",
    r"^rewritten review\s*:",
    r"^sure[,!.]",
]


# =============================================================================
# Preprocessing & Sampling (matches Task 1)
# =============================================================================
def clean_html_only(text: str) -> str:
    """Match Task 1 HTML-only preprocessing."""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_simple(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def jaccard_similarity(a: str, b: str) -> float:
    sa, sb = set(tokenize_simple(a)), set(tokenize_simple(b))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def stratified_subsample(
    indices: np.ndarray,
    labels: list[int],
    word_counts: list[int],
    n: int,
    seed: int = 42,
) -> list[int]:
    """Stratify jointly on label x word_count_quartile (same design as test_4k)."""
    if n >= len(indices):
        return list(range(len(indices)))

    rng = np.random.default_rng(seed)
    qs = np.quantile(word_counts, [0.25, 0.5, 0.75])
    buckets: dict[tuple[int, int], list[int]] = {}
    for pos, (lbl, wc) in enumerate(zip(labels, word_counts)):
        q = int(np.searchsorted(qs, wc, side="right"))
        buckets.setdefault((lbl, q), []).append(pos)

    selected: list[int] = []
    # Proportional allocation per stratum
    total = len(indices)
    remainders = []
    for key, members in sorted(buckets.items()):
        exact = n * len(members) / total
        take = int(np.floor(exact))
        remainders.append((exact - take, key))
        chosen = rng.choice(members, size=take, replace=False).tolist()
        selected.extend(chosen)

    # Top up rounding remainder
    selected_set = set(selected)
    remainders.sort(reverse=True)
    for _, key in remainders:
        if len(selected) >= n:
            break
        remaining = [m for m in buckets[key] if m not in selected_set]
        if remaining:
            pick = int(rng.choice(remaining))
            selected.append(pick)
            selected_set.add(pick)

    selected.sort()
    return selected


# =============================================================================
# OpenRouter Call
# =============================================================================
def call_openrouter(
    review_text: str,
    api_key: str,
    model: str,
    temperature: float = 0.7,
    max_retries: int = 4,
) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/AlexVardakis/nlp1-student",
        "X-Title": "NLP1-Project3-Paraphrase",
    }
    est_words = len(review_text.split())
    max_tokens = min(2048, max(256, int(est_words * 2.2)))

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": review_text},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        # OpenRouter unified parameter to disable reasoning/thinking
        "reasoning": {"effort": "none"},
    }

    last_err = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                OPENROUTER_URL, headers=headers, json=payload, timeout=90
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = (2**attempt) + random.uniform(0.2, 0.8)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            content = (choice["message"].get("content") or "").strip()
            usage = data.get("usage", {})
            reasoning_tokens = (
                usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
                or 0
            )
            return {
                "paraphrase": content,
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "reasoning_tokens": reasoning_tokens,
                "error": None,
            }
        except Exception as e:
            last_err = str(e)
            time.sleep((2**attempt) + random.uniform(0.2, 0.8))

    return {
        "paraphrase": "",
        "finish_reason": "error",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "error": last_err,
    }


# =============================================================================
# Quality Control Checks
# =============================================================================
def inspect_record(orig: str, para: str) -> dict:
    flags = []
    para_low = para.lower()

    if not para.strip():
        flags.append("empty")
    if "<think>" in para_low or "</think>" in para_low:
        flags.append("think_leak")
    if any(re.search(p, para_low) for p in REFUSAL_PATTERNS):
        flags.append("possible_refusal")
    if any(re.search(p, para_low) for p in PREAMBLE_PATTERNS):
        flags.append("possible_preamble")

    orig_w = max(1, len(orig.split()))
    para_w = len(para.split())
    len_ratio = para_w / orig_w
    if len_ratio < 0.40:
        flags.append("too_short")
    elif len_ratio > 1.80:
        flags.append("too_long")

    jacc = jaccard_similarity(orig, para)
    if jacc > 0.85:
        flags.append("near_copy")

    return {
        "orig_words": orig_w,
        "para_words": para_w,
        "length_ratio": round(len_ratio, 3),
        "word_jaccard": round(jacc, 3),
        "flags": flags,
    }


# =============================================================================
# Main
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500, help="Number of test_4k reviews to paraphrase")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8, help="Concurrent OpenRouter requests")
    parser.add_argument("--model", type=str, default=MODEL_ID)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--audit-n", type=int, default=25, help="Pairs to export for manual inspection")
    parser.add_argument("--out-prefix", type=str, default="paraphrases")
    args = parser.parse_args()

    if "YOUR_API_KEY_HERE" in OPENROUTER_API_KEY:
        raise ValueError(
            "Set OPENROUTER_API_KEY in your environment or replace the placeholder in the script."
        )

    base_dir = Path(__file__).resolve().parent
    test4k_path = base_dir / "results" / "task1" / "test_4k_indices.npy"
    out_dir = base_dir / "results" / "task4"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir / f"{args.out_prefix}_{args.n}_checkpoint.jsonl"
    final_json = out_dir / f"{args.out_prefix}_{args.n}.json"
    qc_json = out_dir / f"{args.out_prefix}_{args.n}_qc_report.json"
    audit_md = out_dir / f"{args.out_prefix}_{args.n}_audit_{args.audit_n}.md"

    # 1. Load IMDB test split & test_4k_indices
    print(f"Loading mteb/imdb and {test4k_path} ...")
    test4k_indices = np.load(test4k_path)
    ds_test = load_dataset("mteb/imdb", split="test")

    assert len(test4k_indices) == 4000, f"Expected 4000 indices, got {len(test4k_indices)}"
    assert int(test4k_indices.max()) < len(ds_test), "Index out of bounds for mteb/imdb test split"

    texts_4k = [clean_html_only(ds_test[int(i)]["text"]) for i in test4k_indices]
    labels_4k = [int(ds_test[int(i)]["label"]) for i in test4k_indices]
    wcs_4k = [len(t.split()) for t in texts_4k]
    print(f"test_4k sanity check: N={len(labels_4k)}, % Positive={100*np.mean(labels_4k):.2f}%")

    # 2. Stratified subsample of test_4k
    sub_positions = stratified_subsample(test4k_indices, labels_4k, wcs_4k, args.n, seed=args.seed)
    items = [
        {
            "sub_id": k,
            "test4k_pos": pos,
            "imdb_test_idx": int(test4k_indices[pos]),
            "label": labels_4k[pos],
            "original_text": texts_4k[pos],
        }
        for k, pos in enumerate(sub_positions)
    ]

    # 3. Load checkpoint if resuming
    done: dict[int, dict] = {}
    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if not rec.get("error"):
                        done[rec["test4k_pos"]] = rec
        print(f"Resumed {len(done)}/{len(items)} completed paraphrases from checkpoint.")

    todo = [it for it in items if it["test4k_pos"] not in done]

    # 4. Run API calls concurrently
    if todo:
        print(f"Generating {len(todo)} paraphrases via {args.model} (reasoning=none, workers={args.workers})...")
        with ckpt_path.open("a", encoding="utf-8") as ckpt_f:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                future_map = {
                    pool.submit(
                        call_openrouter,
                        it["original_text"],
                        OPENROUTER_API_KEY,
                        args.model,
                        args.temperature,
                    ): it
                    for it in todo
                }
                for fut in tqdm(as_completed(future_map), total=len(todo), desc="Paraphrasing"):
                    it = future_map[fut]
                    res = fut.result()
                    qc = inspect_record(it["original_text"], res["paraphrase"])
                    record = {**it, **res, "qc": qc}
                    done[it["test4k_pos"]] = record
                    ckpt_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    ckpt_f.flush()

    # 5. Assemble ordered dataset & run aggregate QC
    ordered = [done[it["test4k_pos"]] for it in items]

    flag_counts: dict[str, int] = {}
    for r in ordered:
        for fl in r["qc"]["flags"]:
            flag_counts[fl] = flag_counts.get(fl, 0) + 1
        if r.get("error"):
            flag_counts["api_error"] = flag_counts.get("api_error", 0) + 1

    len_ratios = [r["qc"]["length_ratio"] for r in ordered]
    jaccards = [r["qc"]["word_jaccard"] for r in ordered]
    total_prompt_tok = sum(r["prompt_tokens"] for r in ordered)
    total_comp_tok = sum(r["completion_tokens"] for r in ordered)
    total_reason_tok = sum(r["reasoning_tokens"] for r in ordered)

    qc_summary = {
        "model": args.model,
        "reasoning": "none",
        "temperature": args.temperature,
        "n_total": len(ordered),
        "pct_positive": round(100 * float(np.mean([r["label"] for r in ordered])), 2),
        "n_clean_no_flags": sum(1 for r in ordered if not r["qc"]["flags"] and not r.get("error")),
        "flag_counts": flag_counts,
        "length_ratio_mean": round(float(np.mean(len_ratios)), 3),
        "length_ratio_p05_p50_p95": [round(float(x), 3) for x in np.quantile(len_ratios, [0.05, 0.5, 0.95])],
        "word_jaccard_mean": round(float(np.mean(jaccards)), 3),
        "word_jaccard_p05_p50_p95": [round(float(x), 3) for x in np.quantile(jaccards, [0.05, 0.5, 0.95])],
        "tokens": {
            "prompt": total_prompt_tok,
            "completion": total_comp_tok,
            "reasoning": total_reason_tok,
        },
    }

    final_payload = {
        "metadata": {
            "model": args.model,
            "system_prompt": SYSTEM_PROMPT,
            "seed": args.seed,
            "source_indices": str(test4k_path.name),
            "qc_summary": qc_summary,
        },
        "data": ordered,
    }
    final_json.write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    qc_json.write_text(json.dumps(qc_summary, indent=2), encoding="utf-8")

    # 6. Export manual audit file (25 random pairs)
    rng = random.Random(args.seed)
    audit_sample = rng.sample(ordered, min(args.audit_n, len(ordered)))
    lines = [
        f"# Manual Paraphrase Audit ({len(audit_sample)} pairs — {args.model})\n",
        "Check each pair for: (1) polarity preserved, (2) no refusal/preamble, (3) genuine rewording.\n\n",
    ]
    for idx, r in enumerate(audit_sample, 1):
        lbl = "Positive" if r["label"] == 1 else "Negative"
        lines.append(
            f"## Pair {idx} | `test4k_pos={r['test4k_pos']}` | Gold: **{lbl}** | "
            f"LenRatio: `{r['qc']['length_ratio']}` | Jaccard: `{r['qc']['word_jaccard']}` | "
            f"Flags: `{r['qc']['flags']}`\n\n"
            f"**Original:**\n> {r['original_text']}\n\n"
            f"**Paraphrase:**\n> {r['paraphrase']}\n\n---\n\n"
        )
    audit_md.write_text("".join(lines), encoding="utf-8")

    print("\n=== Paraphrase Generation & QC Summary ===")
    print(json.dumps(qc_summary, indent=2))
    print(f"\nSaved dataset: {final_json}")
    print(f"Saved QC file: {qc_json}")
    print(f"Saved audit:   {audit_md}")


if __name__ == "__main__":
    main()