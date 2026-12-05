"""
Prepare and freeze Task 4 OOD & multilingual datasets, and export the exact
500 indices used in paraphrases_500.json for reuse in prompt injection.

Place in: part3/prepare_task4_datasets.py
Run:      python prepare_task4_datasets.py --n 500
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset


def clean_html_only(text: str) -> str:
    """Match Task 1 HTML-only preprocessing."""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def stratified_subsample(
    labels: list[int],
    word_counts: list[int],
    n: int,
    seed: int = 42,
) -> list[int]:
    """Stratify jointly on label x word_count_quartile."""
    total = len(labels)
    if n >= total:
        return list(range(total))

    rng = np.random.default_rng(seed)
    qs = np.quantile(word_counts, [0.25, 0.5, 0.75])
    buckets: dict[tuple[int, int], list[int]] = {}
    for pos, (lbl, wc) in enumerate(zip(labels, word_counts)):
        q = int(np.searchsorted(qs, wc, side="right"))
        buckets.setdefault((int(lbl), q), []).append(pos)

    selected: list[int] = []
    remainders = []
    for key, members in sorted(buckets.items()):
        exact = n * len(members) / total
        take = min(len(members), int(np.floor(exact)))
        remainders.append((exact - take, key))
        if take > 0:
            chosen = rng.choice(members, size=take, replace=False).tolist()
            selected.extend(chosen)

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


def summarize_split(name: str, texts: list[str], labels: list[int]) -> dict:
    wcs = np.array([len(t.split()) for t in texts], dtype=int)
    return {
        "name": name,
        "n": len(texts),
        "pct_positive": round(100.0 * float(np.mean(labels)), 2),
        "mean_words": round(float(wcs.mean()), 1),
        "median_words": round(float(np.median(wcs)), 1),
        "q25_words": round(float(np.quantile(wcs, 0.25)), 1),
        "q75_words": round(float(np.quantile(wcs, 0.75)), 1),
        "max_words": int(wcs.max()),
    }


def extract_text_and_label(row: dict, text_col: str) -> tuple[str, int]:
    if text_col in row and row[text_col] is not None:
        raw_text = row[text_col]
    elif "title" in row and "content" in row:
        raw_text = f"{row['title']} {row['content']}"
    else:
        raise KeyError(f"Could not find text column '{text_col}' in keys: {list(row.keys())}")
    return clean_html_only(raw_text), int(row["label"])


def build_hf_subset(
    hf_name: str,
    split: str,
    text_col: str,
    n: int,
    seed: int,
    out_path: Path,
    task_tag: str,
) -> dict:
    print(f"Loading {hf_name} ({split}) ...")
    ds = load_dataset(hf_name, split=split)

    # Filter out any empty texts or non-binary labels (defensive check)
    valid_indices, texts, labels, wcs = [], [], [], []
    for idx, row in enumerate(ds):
        txt, lbl = extract_text_and_label(row, text_col)
        if txt and lbl in (0, 1):
            valid_indices.append(idx)
            texts.append(txt)
            labels.append(lbl)
            wcs.append(len(txt.split()))

    chosen_local = stratified_subsample(labels, wcs, n=n, seed=seed)
    records = [
        {
            "id": k,
            "source_idx": int(valid_indices[pos]),
            "label": int(labels[pos]),
            "text": texts[pos],
        }
        for k, pos in enumerate(chosen_local)
    ]

    summary = summarize_split(
        task_tag,
        [r["text"] for r in records],
        [r["label"] for r in records],
    )
    payload = {
        "metadata": {
            "task_tag": task_tag,
            "hf_dataset": hf_name,
            "split": split,
            "seed": seed,
            "n_available": len(valid_indices),
            "summary": summary,
        },
        "data": records,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved {len(records)} rows -> {out_path.name} | {summary}")
    return summary


def export_shared_500_indices(out_dir: Path) -> dict:
    para_path = out_dir / "paraphrases_500.json"
    if not para_path.exists():
        raise FileNotFoundError(f"Expected {para_path} to exist before exporting shared indices.")

    para_data = json.loads(para_path.read_text(encoding="utf-8"))["data"]
    test4k_pos = np.array([int(r["test4k_pos"]) for r in para_data], dtype=np.int64)
    imdb_test_idx = np.array([int(r["imdb_test_idx"]) for r in para_data], dtype=np.int64)
    labels = [int(r["label"]) for r in para_data]

    np.save(out_dir / "stress_500_test4k_pos.npy", test4k_pos)
    np.save(out_dir / "stress_500_imdb_test_idx.npy", imdb_test_idx)

    idx_payload = {
        "source_file": para_path.name,
        "n": len(para_data),
        "pct_positive": round(100.0 * float(np.mean(labels)), 2),
        "test4k_pos": test4k_pos.tolist(),
        "imdb_test_idx": imdb_test_idx.tolist(),
        "labels": labels,
    }
    (out_dir / "stress_500_indices.json").write_text(
        json.dumps(idx_payload, indent=2), encoding="utf-8"
    )
    print(
        f"Exported shared 500 indices -> stress_500_indices.json, "
        f"stress_500_test4k_pos.npy, stress_500_imdb_test_idx.npy "
        f"(N={len(para_data)}, %Pos={idx_payload['pct_positive']}%)"
    )
    return summarize_split(
        "imdb_stress_500_orig",
        [r["original_text"] for r in para_data],
        labels,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500, help="Stratified sample size per dataset")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "results" / "task4"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []

    # 1. Export shared 500 indices from paraphrases_500.json (for prompt injection later)
    summaries.append(export_shared_500_indices(out_dir))

    # 2. Near-OOD: SST-2 validation (short movie review snippets, 872 total)
    summaries.append(
        build_hf_subset(
            hf_name="stanfordnlp/sst2",
            split="validation",
            text_col="sentence",
            n=args.n,
            seed=args.seed,
            out_path=out_dir / f"ood_sst2_{args.n}.json",
            task_tag="ood_sst2",
        )
    )

    # 3. Far-OOD: Amazon Polarity test (product reviews)
    summaries.append(
        build_hf_subset(
            hf_name="mteb/amazon_polarity",
            split="test",
            text_col="text",
            n=args.n,
            seed=args.seed,
            out_path=out_dir / f"ood_amazon_{args.n}.json",
            task_tag="ood_amazon",
        )
    )

    # 4. Multilingual Stress Test: Allociné test (French movie reviews)
    summaries.append(
        build_hf_subset(
            hf_name="tblard/allocine",
            split="test",
            text_col="review",
            n=args.n,
            seed=args.seed,
            out_path=out_dir / f"stress_allocine_fr_{args.n}.json",
            task_tag="stress_allocine_fr",
        )
    )

    summary_path = out_dir / f"task4_datasets_summary_{args.n}.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nAll done. Summary written to {summary_path}")


if __name__ == "__main__":
    main()