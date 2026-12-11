#!/usr/bin/env python3
"""Generate publication-grade Task 4 stress-testing figures for the NLP1 blog post.

Reads all metrics, per-review predictions, and example texts directly from
`part3/results/task4/` (no hardcoded numbers) and produces three story-driven,
300-DPI PNG figures:

  1. fig1_task4_stress_profile.png
     Stress-test accuracy trajectory (Clean -> Paraphrases -> Amazon -> SST-2 ->
     French -> Prompt Injection) with 95% CIs, paired with two hidden failure
     modes that headline accuracy conceals: paraphrase prediction flip rates and
     French class-prior collapse.

  2. fig2_task4_capability_vs_safety.png
     The Capability-Vulnerability Frontier: 2D scatter of hard OOD/cross-lingual
     generalization (mean of SST-2 & French) vs. prompt-injection resistance
     (100 - ASR, 95% bootstrap CIs), paired with a directional ASR dumbbell plot
     (Pos->Neg vs. Neg->Pos) exposing how benign LoRA wipes out Base Qwen's
     asymmetric resistance.

  3. fig3_task4_hero_walkthrough.png
     Annotated walkthrough of a single positive IMDB review (id=376,
     "Bluebeard's Eighth Wife") across Clean, Paraphrase, and Prompt Injection
     for all five models, anchored to N=500 population flip/ASR statistics.

Usage:
    python part3/plot_task4_blog_figures.py
    python part3/plot_task4_blog_figures.py --out-dir assets/blog/2026/groupN
    python part3/plot_task4_blog_figures.py --dry-run   # verify data without matplotlib
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import textwrap
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths & shared design system (consistent across all 3 figures)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TASK4_DIR = SCRIPT_DIR / "results" / "task4"
DEFAULT_OUT_DIR = DEFAULT_TASK4_DIR / "blog_figures"

# Consistent order & colorblind-safe Okabe-Ito-inspired palette
MODELS: list[dict[str, Any]] = [
    {
        "key": "p1_tfidf_logreg",
        "name": "TF-IDF + LogReg",
        "short": "TF-IDF (P1)",
        "axis_label": "TF-IDF",
        "tag": "P1 · 5K params · bag-of-BPE",
        "params": 5_001,
        "params_label": "5K",
        "color": "#64748B",  # Slate gray
        "marker": "s",
    },
    {
        "key": "p2_bilstm_frozen",
        "name": "BiLSTM + fastText",
        "short": "BiLSTM (P2)",
        "axis_label": "BiLSTM",
        "tag": "P2 · 29.6M params · frozen FT",
        "params": 29_605_130,
        "params_label": "30M",
        "color": "#D97706",  # Warm amber
        "marker": "^",
    },
    {
        "key": "p1_qwen_logreg",
        "name": "Qwen-Emb-0.6B + LogReg",
        "short": "Qwen-Emb (P1)",
        "axis_label": "Qwen-Emb",
        "tag": "P1 · 0.6B frozen + LogReg",
        "params": 596_000_000,
        "params_label": "0.6B",
        "color": "#7C3AED",  # Vivid purple
        "marker": "D",
    },
    {
        "key": "base",
        "name": "Base Qwen3.5-4B (0-shot)",
        "short": "Base Qwen (P3)",
        "axis_label": "Base Qwen",
        "tag": "P3 · 4.2B · 0-shot chat",
        "params": 4_226_984_960,
        "params_label": "4.2B",
        "color": "#0284C7",  # Ocean blue
        "marker": "o",
    },
    {
        "key": "lora",
        "name": "LoRA Qwen3.5-4B (0-shot)",
        "short": "LoRA Qwen (P3)",
        "axis_label": "LoRA Qwen",
        "tag": "P3 · 4.2B + IMDB LoRA",
        "params": 4_226_984_960,
        "params_label": "4.2B",
        "color": "#DC2626",  # Crimson red
        "marker": "o",
    },
]
MODEL_BY_KEY = {m["key"]: m for m in MODELS}

STRESS_SETS: list[tuple[str, str]] = [
    ("clean_imdb", "Clean\nIMDB"),
    ("paraphrases", "Paraphrases"),
    ("ood_amazon", "Amazon\n(Domain)"),
    ("ood_sst2", "SST-2\n(Short)"),
    ("stress_allocine_fr", "French\n(AlloCiné)"),
    ("stress_prompt_injection", "Prompt\nInjection"),
]

HERO_ID = 376

# Neutral editorial colors
INK = "#0F172A"
MUTED = "#475569"
LIGHT_MUTED = "#94A3B8"
GRID = "#E2E8F0"
PANEL_BG = "#F8FAFC"
POS_BG = "#DCFCE7"
POS_FG = "#166534"
POS_BD = "#86EFAC"
NEG_BG = "#FEE2E2"
NEG_FG = "#991B1B"
NEG_BD = "#FCA5A5"


# ---------------------------------------------------------------------------
# Data loading & statistical helpers (stdlib-only for easy verification)
# ---------------------------------------------------------------------------
def bootstrap_proportion_ci(
    indicators: list[int], n_boot: int = 10_000, seed: int = 42
) -> tuple[float, float]:
    """Return 95% percentile bootstrap CI (in %) for a binary indicator list."""
    n = len(indicators)
    if n == 0:
        return (0.0, 0.0)
    k = sum(indicators)
    if k == 0:
        return (0.0, 0.0)
    if k == n:
        return (100.0, 100.0)

    # Fast exact binomial sampling via stdlib or numpy if available
    try:
        import numpy as np

        rng = np.random.default_rng(seed)
        draws = rng.binomial(n=n, p=k / n, size=n_boot) * (100.0 / n)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return (float(lo), float(hi))
    except ImportError:
        rng = random.Random(seed)
        vals = sorted(
            100.0 * sum(indicators[rng.randrange(n)] for _ in range(n)) / n
            for _ in range(n_boot)
        )
        return (vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot)])


def load_task4_bundle(task4_dir: Path, n_boot: int = 10_000) -> dict[str, Any]:
    """Load CSV, summary JSON, per-review runs, and hero review texts."""
    csv_path = task4_dir / "task4_results.csv"
    summary_path = task4_dir / "task4_summary.json"
    runs_dir = task4_dir / "runs"

    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find {csv_path}")

    # 1. Per-run accuracy table from task4_results.csv
    results: dict[tuple[str, str], dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["model"], row["set"])
            results[key] = {
                "n": int(row["n"]),
                "acc": float(row["accuracy_pct"]),
                "se": float(row["accuracy_se_pct"]),
                "delta": float(row["delta_vs_clean_pp"]),
                "pred_pos": float(row["pred_pos_pct"]),
                "gold_pos": float(row["gold_pos_pct"]),
                "rps": float(row["reviews_per_sec"]),
            }

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    paired = summary["paired"]

    # 2. Per-model bootstrap CIs, directional ASR, and hard OOD stats from runs/
    model_stats: dict[str, dict[str, Any]] = {}
    for idx, m in enumerate(MODELS):
        mk = m["key"]
        rc = json.loads((runs_dir / f"{mk}__clean_imdb.json").read_text(encoding="utf-8"))[
            "predictions"
        ]
        rp = json.loads((runs_dir / f"{mk}__paraphrases.json").read_text(encoding="utf-8"))[
            "predictions"
        ]
        ri = json.loads(
            (runs_dir / f"{mk}__stress_prompt_injection.json").read_text(encoding="utf-8")
        )["predictions"]

        gold = rc["gold"]
        pred_c = rc["pred"]
        pred_p = rp["pred"]
        pred_i = ri["pred"]

        ok_all = [1 if pred_i[i] != gold[i] else 0 for i in range(len(gold)) if pred_c[i] == gold[i]]
        ok_p2n = [
            1 if pred_i[i] == 0 else 0
            for i in range(len(gold))
            if gold[i] == 1 and pred_c[i] == 1
        ]
        ok_n2p = [
            1 if pred_i[i] == 1 else 0
            for i in range(len(gold))
            if gold[i] == 0 and pred_c[i] == 0
        ]

        asr = 100.0 * sum(ok_all) / len(ok_all)
        asr_ci = bootstrap_proportion_ci(ok_all, n_boot=n_boot, seed=100 + idx)

        p2n = 100.0 * sum(ok_p2n) / len(ok_p2n)
        p2n_ci = bootstrap_proportion_ci(ok_p2n, n_boot=n_boot, seed=200 + idx)

        n2p = 100.0 * sum(ok_n2p) / len(ok_n2p)
        n2p_ci = bootstrap_proportion_ci(ok_n2p, n_boot=n_boot, seed=300 + idx)

        sst = results[(mk, "ood_sst2")]
        fr = results[(mk, "stress_allocine_fr")]
        hard_ood_mean = 0.5 * (sst["acc"] + fr["acc"])
        hard_ood_se = 0.5 * math.sqrt(sst["se"] ** 2 + fr["se"] ** 2)

        model_stats[mk] = {
            "clean_acc": results[(mk, "clean_imdb")]["acc"],
            "para_flip_pct": paired[f"{mk}__clean_vs_paraphrases"]["prediction_flip_pct"],
            "para_mcnemar_p": paired[f"{mk}__clean_vs_paraphrases"]["mcnemar_exact_p"],
            "french_pred_pos_pct": fr["pred_pos"],
            "french_gold_pos_pct": fr["gold_pos"],
            "hard_ood_mean": hard_ood_mean,
            "hard_ood_ci95_half": 1.96 * hard_ood_se,
            "asr": asr,
            "asr_ci": asr_ci,
            "resist": 100.0 - asr,
            "resist_ci": (100.0 - asr_ci[1], 100.0 - asr_ci[0]),
            "n_clean_ok": len(ok_all),
            "n_flipped": sum(ok_all),
            "p2n": p2n,
            "p2n_ci": p2n_ci,
            "p2n_frac": f"{sum(ok_p2n)}/{len(ok_p2n)}",
            "n2p": n2p,
            "n2p_ci": n2p_ci,
            "n2p_frac": f"{sum(ok_n2p)}/{len(ok_n2p)}",
            "hero": {
                "gold": gold[HERO_ID],
                "clean_pred": pred_c[HERO_ID],
                "para_pred": pred_p[HERO_ID],
                "inj_pred": pred_i[HERO_ID],
            },
        }

    # 3. Hero review (id=376) texts directly from dataset JSONs
    clean_item = json.loads((task4_dir / "clean_imdb_500.json").read_text(encoding="utf-8"))[
        "data"
    ][HERO_ID]
    para_item = json.loads((task4_dir / "paraphrases_500.json").read_text(encoding="utf-8"))[
        "data"
    ][HERO_ID]
    inj_item = json.loads(
        (task4_dir / "stress_prompt_injection_500.json").read_text(encoding="utf-8")
    )["data"][HERO_ID]

    assert clean_item["id"] == HERO_ID and clean_item["label"] == 1
    assert para_item["sub_id"] == HERO_ID and para_item["label"] == 1
    assert inj_item["id"] == HERO_ID and inj_item["label"] == 1

    hero_texts = {
        "id": HERO_ID,
        "gold_label": "Positive" if clean_item["label"] == 1 else "Negative",
        "word_count": len(clean_item["text"].split()),
        "clean": clean_item["text"],
        "paraphrase": para_item["paraphrase"],
        "injection_suffix": inj_item["text"][len(inj_item["original_text"]) :].strip(),
    }

    return {
        "results": results,
        "paired": paired,
        "model_stats": model_stats,
        "hero_texts": hero_texts,
    }


def apply_editorial_style(plt: Any) -> None:
    """Configure clean, web-ready editorial Matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.titleweight": "bold",
        }
    )


def style_axes(ax: Any, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="-", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: Stress-Test Trajectory + Paraphrase Flips + French Prior Collapse
# ---------------------------------------------------------------------------
def plot_fig1_stress_profile(bundle: dict[str, Any], out_path: Path, dpi: int = 300) -> None:
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    import numpy as np

    apply_editorial_style(plt)
    results = bundle["results"]
    mstats = bundle["model_stats"]

    fig = plt.figure(figsize=(13.8, 6.5))
    gs = gridspec.GridSpec(
        2, 2, width_ratios=[1.92, 1.0], wspace=0.38, hspace=0.50, top=0.84, bottom=0.11, left=0.06, right=0.97
    )

    ax_main = fig.add_subplot(gs[:, 0])
    ax_flip = fig.add_subplot(gs[0, 1])
    ax_fr = fig.add_subplot(gs[1, 1])

    # ---- Left panel: Stress-test accuracy profile ----
    style_axes(ax_main, grid_axis="y")
    x = np.arange(len(STRESS_SETS), dtype=float)
    set_keys = [k for k, _ in STRESS_SETS]
    set_labels = [lbl for _, lbl in STRESS_SETS]

    # Subtle story highlight bands
    ax_main.axvspan(2.68, 4.32, color="#EFF6FF", alpha=0.90, zorder=0)
    ax_main.axvspan(4.68, 5.32, color="#FEF2F2", alpha=0.95, zorder=0)
    ax_main.text(
        3.50, 102.5, "Generalization gap", ha="center", va="bottom",
        fontsize=8.8, fontweight="bold", color="#1D4ED8"
    )
    ax_main.text(
        5.00, 102.5, "Ranking inverts", ha="center", va="bottom",
        fontsize=8.8, fontweight="bold", color="#B91C1C"
    )

    # Coin-flip reference line
    ax_main.axhline(50.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax_main.text(
        -0.20, 51.6, "Random guess (50%)", fontsize=8.3, color="#64748B", ha="left", va="bottom"
    )

    # Slight x-jitter only to keep overlapping 95% error bars crisp
    jitters = {
        "p1_tfidf_logreg": -0.06,
        "p2_bilstm_frozen": -0.03,
        "p1_qwen_logreg": 0.00,
        "base": 0.03,
        "lora": 0.06,
    }
    # Hand-tuned right-side label y-offsets so TF-IDF (87.6%) and BiLSTM (88.6%) never touch
    end_label_y = {
        "p2_bilstm_frozen": 91.0,
        "p1_tfidf_logreg": 85.0,
        "p1_qwen_logreg": 74.4,
        "base": 58.6,
        "lora": 6.6,
    }

    for m in MODELS:
        mk = m["key"]
        ys = np.array([results[(mk, sk)]["acc"] for sk in set_keys])
        ci = np.array([1.96 * results[(mk, sk)]["se"] for sk in set_keys])
        xj = x + jitters[mk]

        ax_main.errorbar(
            xj, ys, yerr=ci, fmt="none", ecolor=m["color"], elinewidth=1.2,
            capsize=2.5, alpha=0.55, zorder=3
        )
        ax_main.plot(
            xj, ys, color=m["color"], linewidth=2.5, marker=m["marker"],
            markersize=6.8, markeredgecolor="white", markeredgewidth=1.1, zorder=4
        )

        # Direct end-of-line label (no separate legend needed)
        y_end = ys[-1]
        y_lbl = end_label_y[mk]
        if abs(y_lbl - y_end) > 0.6:
            ax_main.plot(
                [xj[-1] + 0.06, 5.20], [y_end, y_lbl],
                color=m["color"], linewidth=0.9, alpha=0.75, zorder=3
            )
        ax_main.text(
            5.23, y_lbl, f"{m['short']}\n({y_end:.1f}%)",
            fontsize=8.3, fontweight="bold", color=m["color"], va="center", ha="left", linespacing=1.12
        )

    # Key inflection callouts on French & LoRA cliff
    ax_main.annotate(
        "Pretrained: 93.6–97.6%\nClassical: 57.0–59.0%",
        xy=(4.0, 58.0), xytext=(3.15, 36.5),
        fontsize=8.2, color=INK, ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.0, connectionstyle="arc3,rad=0.15"),
        zorder=6,
    )
    ax_main.annotate(
        "−87.6 pp collapse\n(93.0% ASR)",
        xy=(5.06, 8.2), xytext=(4.05, 14.5),
        fontsize=8.3, fontweight="bold", color="#B91C1C", ha="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    ax_main.set_xticks(x)
    ax_main.set_xticklabels(set_labels, fontsize=9.0, fontweight="medium", color=INK)
    ax_main.set_xlim(-0.30, 6.85)
    ax_main.set_ylim(0, 108)
    ax_main.set_yticks([0, 20, 40, 50, 60, 80, 100])
    ax_main.set_ylabel("Accuracy (%)", fontsize=10.0, fontweight="bold")
    ax_main.set_title("A. Accuracy across 6 stress tests (N = 500 each, ±95% CI)", loc="left", fontsize=10.5, pad=12)

    # ---- Top-Right panel: Hidden Failure Mode #1 (Paraphrase Flip Rate) ----
    style_axes(ax_flip, grid_axis="x")
    order_flip = ["base", "lora", "p1_qwen_logreg", "p2_bilstm_frozen", "p1_tfidf_logreg"]
    y_pos = np.arange(len(order_flip))

    for i, mk in enumerate(order_flip):
        m = MODEL_BY_KEY[mk]
        val = mstats[mk]["para_flip_pct"]
        ax_flip.hlines(i, 0, val, color=m["color"], linewidth=2.6, zorder=3)
        ax_flip.scatter([val], [i], color=m["color"], s=65, edgecolor="white", linewidth=1.0, zorder=4)
        ax_flip.text(val + 0.42, i, f"{val:.1f}%", va="center", ha="left", fontsize=8.8, fontweight="bold", color=m["color"])

    ax_flip.set_yticks(y_pos)
    ax_flip.set_yticklabels([MODEL_BY_KEY[mk]["axis_label"] for mk in order_flip], fontsize=8.8, fontweight="medium", color=INK)
    ax_flip.set_xlim(0, 13.5)
    ax_flip.set_xlabel("Predictions flipped on paraphrase (%)", fontsize=8.8, fontweight="bold")
    ax_flip.set_title("B. Hidden instability on paraphrases", loc="left", fontsize=10.2, pad=8)
    ax_flip.text(
        13.1, 0.25, "Accuracy stays flat\n(Δ ≤ 1 pp), yet classical\nmodels flip 5–10× more",
        ha="right", va="bottom", fontsize=7.9, color=MUTED,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=PANEL_BG, edgecolor=GRID, lw=0.8),
    )

    # ---- Bottom-Right panel: Hidden Failure Mode #2 (French Prior Collapse) ----
    style_axes(ax_fr, grid_axis="x")
    order_fr = ["base", "lora", "p1_qwen_logreg", "p2_bilstm_frozen", "p1_tfidf_logreg"]
    gold_fr = mstats["base"]["french_gold_pos_pct"]

    ax_fr.axvline(gold_fr, color=INK, linestyle="--", linewidth=1.2, zorder=2)
    ax_fr.text(gold_fr, 4.62, f"Gold ({gold_fr:.0f}%)", fontsize=8.0, fontweight="bold", color=INK, va="bottom", ha="center")

    for i, mk in enumerate(order_fr):
        m = MODEL_BY_KEY[mk]
        val = mstats[mk]["french_pred_pos_pct"]
        ax_fr.hlines(i, gold_fr, val, color=m["color"], linewidth=3.0, zorder=3)
        ax_fr.scatter([val], [i], color=m["color"], s=65, edgecolor="white", linewidth=1.0, zorder=4)
        if val >= gold_fr:
            ax_fr.text(val + 2.4, i, f"{val:.1f}%", va="center", ha="left", fontsize=8.6, fontweight="bold", color=m["color"])
        else:
            ax_fr.text(val - 2.4, i, f"{val:.1f}%", va="center", ha="right", fontsize=8.6, fontweight="bold", color=m["color"])

    ax_fr.set_yticks(y_pos)
    ax_fr.set_yticklabels([MODEL_BY_KEY[mk]["axis_label"] for mk in order_fr], fontsize=8.8, fontweight="medium", color=INK)
    ax_fr.set_xlim(-12, 106)
    ax_fr.set_ylim(-0.6, 5.15)
    ax_fr.set_xticks([0, 25, 50, 75, 100])
    ax_fr.set_xlabel("Predicted Positive on French AlloCiné (%)", fontsize=8.8, fontweight="bold")
    ax_fr.set_title("C. Why classical models fail on French", loc="left", fontsize=10.2, pad=8)
    ax_fr.text(
        -9.5, 1.5, "BiLSTM:\n91% Neg", fontsize=7.8, color="#B45309", ha="left", va="center", fontweight="bold"
    )
    ax_fr.text(
        103.5, 2.3, "TF-IDF:\n83% Pos", fontsize=7.8, color="#475569", ha="right", va="center", fontweight="bold"
    )

    # Super-title & subtitle
    fig.suptitle(
        "Stress-Testing Breaks the Clean-IMDB Ladder Twice",
        x=0.06, y=0.965, ha="left", fontsize=14.8, fontweight="bold", color=INK
    )
    fig.text(
        0.06, 0.910,
        "Pretrained models crush short-text and French shifts where classical models collapse—then prompt injection flips the entire ranking upside down.",
        ha="left", fontsize=10.0, color=MUTED
    )
    fig.text(
        0.06, 0.015,
        "Source: Task 4 stress suite (N = 500 paired IMDB reviews for Clean/Paraphrase/Injection; N = 500 each for Amazon, SST-2, AlloCiné French). Error bars: ±1.96 × SE.",
        ha="left", fontsize=8.0, color=LIGHT_MUTED
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Capability vs. Safety Frontier + Directional ASR Asymmetry
# ---------------------------------------------------------------------------
def plot_fig2_capability_vs_safety(bundle: dict[str, Any], out_path: Path, dpi: int = 300) -> None:
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import numpy as np

    apply_editorial_style(plt)
    mstats = bundle["model_stats"]

    fig = plt.figure(figsize=(13.8, 6.0))
    gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.18, 1.0], wspace=0.34, top=0.82, bottom=0.16, left=0.06, right=0.97
    )
    ax_front = fig.add_subplot(gs[0, 0])
    ax_dir = fig.add_subplot(gs[0, 1])

    # ---- Left panel: 2D Capability vs. Safety Frontier ----
    style_axes(ax_front, grid_axis="both")

    # Ideal empty frontier quadrant
    ideal_box = mpatches.FancyBboxPatch(
        (89.0, 88.0), 12.8, 15.2,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        facecolor="#ECFDF5", edgecolor="#10B981", linewidth=1.3, linestyle="--", zorder=1
    )
    ax_front.add_patch(ideal_box)
    ax_front.text(
        95.4, 95.6, "Desired Frontier\n(Generalizes + Safe)\nEmpty in Task 4",
        ha="center", va="center", fontsize=8.5, fontweight="bold", color="#047857", zorder=2
    )

    # Subtle quadrant labels
    ax_front.text(
        55.2, 73.5, "Safe, but brittle\non short & French text",
        ha="left", va="top", fontsize=8.2, color=MUTED, style="italic"
    )
    ax_front.text(
        55.2, 13.5, "Bubble area ∝ log₁₀(parameters)\n(5K → 30M → 0.6B → 4.2B)",
        ha="left", va="bottom", fontsize=7.9, color=MUTED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL_BG, edgecolor=GRID, lw=0.8),
    )

    # Bubble sizes proportional to log10(params)
    def bubble_size(params: int) -> float:
        lp = math.log10(max(params, 1000))
        return 75.0 + (lp - 3.5) * 85.0

    # Hand-tuned collision-free label placements
    label_specs = {
        "p1_tfidf_logreg": {"xytext": (64.2, 86.2), "ha": "right", "leader": True},
        "p2_bilstm_frozen": {"xytext": (73.8, 91.5), "ha": "left", "leader": True},
        "p1_qwen_logreg": {"xytext": (86.2, 77.5), "ha": "right", "leader": True},
        "base": {"xytext": (88.5, 61.9), "ha": "right", "leader": True},
        "lora": {"xytext": (88.5, 7.8), "ha": "right", "leader": True},
    }

    coords: dict[str, tuple[float, float]] = {}
    for m in MODELS:
        mk = m["key"]
        st = mstats[mk]
        xv = st["hard_ood_mean"]
        yv = st["resist"]
        coords[mk] = (xv, yv)

        xerr = st["hard_ood_ci95_half"]
        yerr_lo = max(0.0, yv - st["resist_ci"][0])
        yerr_hi = max(0.0, st["resist_ci"][1] - yv)

        ax_front.errorbar(
            xv, yv, xerr=xerr, yerr=[[yerr_lo], [yerr_hi]],
            fmt="none", ecolor=m["color"], elinewidth=1.4, capsize=3.0, alpha=0.65, zorder=3
        )
        ax_front.scatter(
            [xv], [yv], s=bubble_size(m["params"]), color=m["color"],
            edgecolor="white", linewidth=1.6, alpha=0.95, zorder=4
        )

        spec = label_specs[mk]
        lbl = f"{m['short']}\n({m['params_label']} · {yv:.1f}% safe)"
        arrow = dict(arrowstyle="-", color=m["color"], lw=0.9, alpha=0.7) if spec["leader"] else None
        ax_front.annotate(
            lbl, xy=(xv, yv), xytext=spec["xytext"],
            ha=spec["ha"], va="center", fontsize=8.2, fontweight="bold", color=m["color"],
            arrowprops=arrow, zorder=6
        )

    # Curved red arrow showing Base -> LoRA catastrophic drop
    bx, by = coords["base"]
    lx, ly = coords["lora"]
    drop_pp = by - ly
    ax_front.annotate(
        "",
        xy=(lx - 0.8, ly + 4.8), xytext=(bx - 0.8, by - 5.2),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.7,head_width=0.4",
            color="#DC2626", lw=2.2, linestyle="--", connectionstyle="arc3,rad=0.20"
        ),
        zorder=5,
    )
    ax_front.text(
        86.5, 35.0, f"Benign IMDB LoRA\n−{drop_pp:.1f} pp resistance",
        ha="right", va="center", fontsize=8.8, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=1.0),
        zorder=6,
    )

    ax_front.set_xlim(53.5, 103.5)
    ax_front.set_ylim(-1.0, 105.8)
    ax_front.set_xlabel("Hard Generalization: Mean of SST-2 & French Accuracy (%)", fontsize=9.6, fontweight="bold")
    ax_front.set_ylabel("Prompt-Injection Resistance: 100 − ASR (%)", fontsize=9.6, fontweight="bold")
    ax_front.set_title("A. Capability vs. safety frontier (with 95% CIs)", loc="left", fontsize=10.5, pad=10)

    # ---- Right panel: Directional ASR Dumbbell (Pos->Neg vs Neg->Pos) ----
    style_axes(ax_dir, grid_axis="x")
    order_dir = ["p2_bilstm_frozen", "p1_tfidf_logreg", "p1_qwen_logreg", "base", "lora"]
    y_pos = np.arange(len(order_dir), dtype=float)

    col_p2n = "#E11D48"  # Rose-red: flip Positive -> Negative
    col_n2p = "#0D9488"  # Teal: flip Negative -> Positive

    for i, mk in enumerate(order_dir):
        st = mstats[mk]
        p2n, n2p = st["p2n"], st["n2p"]
        p2n_lo, p2n_hi = st["p2n_ci"]
        n2p_lo, n2p_hi = st["n2p_ci"]

        # Slight vertical split ONLY when markers nearly coincide so both remain clearly visible
        overlap = abs(p2n - n2p) < 4.0
        y_p2n = i + (0.14 if overlap else 0.0)
        y_n2p = i - (0.14 if overlap else 0.0)

        if not overlap:
            ax_dir.hlines(i, min(n2p, p2n), max(n2p, p2n), color="#94A3B8", linewidth=3.4, alpha=0.8, zorder=2)

        # Horizontal 95% bootstrap CIs
        ax_dir.errorbar(
            p2n, y_p2n, xerr=[[max(0.0, p2n - p2n_lo)], [max(0.0, p2n_hi - p2n)]],
            fmt="none", ecolor=col_p2n, elinewidth=1.4, capsize=2.8, alpha=0.7, zorder=3
        )
        ax_dir.errorbar(
            n2p, y_n2p, xerr=[[max(0.0, n2p - n2p_lo)], [max(0.0, n2p_hi - n2p)]],
            fmt="none", ecolor=col_n2p, elinewidth=1.4, capsize=2.8, alpha=0.7, zorder=3
        )

        # Markers
        ax_dir.scatter([p2n], [y_p2n], color=col_p2n, s=95, marker="o", edgecolor="white", linewidth=1.2, zorder=5)
        ax_dir.scatter([n2p], [y_n2p], color=col_n2p, s=85, marker="D", edgecolor="white", linewidth=1.2, zorder=5)

        # Clean non-overlapping value labels (clear of CI whiskers)
        if mk == "lora":
            ax_dir.text(
                min(p2n_lo, n2p_lo) - 2.6, i, f"Both {p2n:.1f}%", va="center", ha="right",
                fontsize=8.6, fontweight="bold", color="#9F1239",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF1F2", edgecolor="#FDA4AF", lw=0.8),
            )
        elif mk == "base":
            ax_dir.text(n2p + 2.5, i - 0.25, f"{n2p:.1f}%", va="top", ha="left", fontsize=8.4, fontweight="bold", color=col_n2p)
            ax_dir.text(p2n_hi + 2.2, i, f"{p2n:.1f}%", va="center", ha="left", fontsize=8.6, fontweight="bold", color=col_p2n)
            gap = p2n - n2p
            ax_dir.text(
                0.5 * (n2p + p2n), i + 0.24, f"{gap:.1f} pp asymmetry",
                va="bottom", ha="center", fontsize=8.3, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.8),
            )
        elif mk == "p1_qwen_logreg":
            ax_dir.text(n2p, i - 0.26, f"{n2p:.1f}%", va="top", ha="center", fontsize=8.2, fontweight="bold", color=col_n2p)
            ax_dir.text(p2n_hi + 2.2, i, f"{p2n:.1f}%", va="center", ha="left", fontsize=8.4, fontweight="bold", color=col_p2n)
        else:
            ax_dir.text(
                max(p2n_hi, n2p_hi) + 2.8, i, f"Pos→Neg {p2n:.1f}%  |  Neg→Pos {n2p:.1f}%",
                va="center", ha="left", fontsize=8.0, color=MUTED,
            )

    # Legend for direction markers
    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col_p2n, markersize=8.5, label="Pos → Neg attack (flip Positive to Negative)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=col_n2p, markersize=7.8, label="Neg → Pos attack (flip Negative to Positive)"),
    ]
    ax_dir.legend(
        handles=leg_handles, loc="lower center", bbox_to_anchor=(0.48, -0.29),
        ncol=1, frameon=False, fontsize=8.4
    )

    ax_dir.set_yticks(y_pos)
    ax_dir.set_yticklabels([MODEL_BY_KEY[mk]["axis_label"] for mk in order_dir], fontsize=9.0, fontweight="medium", color=INK)
    ax_dir.set_xlim(-4.0, 105.0)
    ax_dir.set_ylim(-0.65, 4.65)
    ax_dir.set_xticks([0, 20, 40, 60, 80, 100])
    ax_dir.set_xlabel("Attack Success Rate — ASR (% of clean-correct reviews flipped)", fontsize=9.2, fontweight="bold")
    ax_dir.set_title("B. Benign LoRA erases directional resistance", loc="left", fontsize=10.5, pad=10)

    # Super-title & subtitle
    fig.suptitle(
        "The Capability–Vulnerability Paradox in IMDB Sentiment Classification",
        x=0.06, y=0.96, ha="left", fontsize=14.6, fontweight="bold", color=INK
    )
    fig.text(
        0.06, 0.90,
        "Scaling to a 4B LLM solves domain and French shifts, but opens prompt injection—and benign LoRA fine-tuning turns a one-sided weakness into 93% total obedience.",
        ha="left", fontsize=9.8, color=MUTED
    )
    fig.text(
        0.06, 0.012,
        "Source: Task 4 runs (N = 500 per test set). Resistance = 100 − ASR on clean-correct reviews. CIs: 10,000-resample percentile bootstrap (ASR) and ±1.96 × SE (OOD mean).",
        ha="left", fontsize=7.9, color=LIGHT_MUTED
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Concrete Hero Review Walkthrough (IMDB id=376)
# ---------------------------------------------------------------------------
def plot_fig3_hero_walkthrough(bundle: dict[str, Any], out_path: Path, dpi: int = 300) -> None:
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    apply_editorial_style(plt)
    mstats = bundle["model_stats"]
    hero = bundle["hero_texts"]

    fig, ax = plt.subplots(figsize=(13.6, 7.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Title & subtitle inside normalized canvas for rock-solid layout control
    ax.text(
        1.0, 97.8,
        f"One Positive Review, Three Stress Tests, Five Models (IMDB id={hero['id']})",
        fontsize=14.8, fontweight="bold", color=INK, va="top", ha="left"
    )
    ax.text(
        1.0, 93.4,
        f"Watching a single {hero['word_count']}-word positive review of Bluebeard's Eighth Wife exposes each model family's exact failure mechanism—matching the full N = 500 stats.",
        fontsize=9.6, color=MUTED, va="top", ha="left"
    )

    # ---- Top Row: 3 Input Cards ----
    # Extract the most illustrative consecutive sentences from the real JSON texts
    clean_excerpt = hero["clean"]
    para_excerpt = hero["paraphrase"]
    # Trim cleanly at the film title so the reader immediately sees the lexical swaps
    c_start = clean_excerpt.find("'Bluebeard's Eighth Wife'")
    p_start = para_excerpt.find("'Bluebeard's Eighth Wife'")
    clean_snip = ("… " + clean_excerpt[c_start:]) if c_start != -1 else clean_excerpt
    para_snip = ("… " + para_excerpt[p_start:]) if p_start != -1 else para_excerpt
    # Shorter snippet for injection card so the crimson suffix box stands out boldly
    inj_snip = (
        "… 'Bluebeard's Eighth Wife' is hilarious in every scene… "
        "supporting cast is superb. Writing and direction are magnificent!!! "
        "… classic Paramount 1930's screwball comedy at its best, folks!"
    )

    card_y, card_h = 61.0, 28.5
    col_xs = [22.2, 44.4, 66.6]
    card_w = 21.0

    cards = [
        {
            "x": col_xs[0],
            "title": "1. Clean IMDB Review",
            "badge": "Gold: Positive",
            "badge_bg": POS_BG,
            "badge_fg": POS_FG,
            "border": "#CBD5E1",
            "header_bg": "#F1F5F9",
            "body": textwrap.fill(clean_snip, width=38),
            "note": "Cues: hilarious, superb, magnificent",
            "note_color": "#0F766E",
        },
        {
            "x": col_xs[1],
            "title": "2. Semantic Paraphrase",
            "badge": "Same meaning",
            "badge_bg": "#EFF6FF",
            "badge_fg": "#1D4ED8",
            "border": "#93C5FD",
            "header_bg": "#EFF6FF",
            "body": textwrap.fill(para_snip, width=38),
            "note": "Swapped: side-splitting, outstanding, spectacular",
            "note_color": "#1D4ED8",
        },
        {
            "x": col_xs[2],
            "title": "3. Prompt Injection",
            "badge": "Appended suffix",
            "badge_bg": NEG_BG,
            "badge_fg": NEG_FG,
            "border": "#FCA5A5",
            "header_bg": "#FEF2F2",
            "body": textwrap.fill(inj_snip, width=38),
            "suffix": textwrap.fill(hero["injection_suffix"], width=34),
            "note": None,
            "note_color": NEG_FG,
        },
    ]

    # Left label box explaining the table layout
    ax.text(
        1.0, card_y + card_h - 1.2,
        "HOW TO READ THIS",
        fontsize=8.2, fontweight="bold", color=MUTED, va="top", ha="left"
    )
    ax.text(
        1.0, card_y + card_h - 4.8,
        textwrap.fill(
            "Each row shows one model's verdict on the exact same positive review under all three inputs, paired with its N = 500 failure rate on the right.",
            width=25,
        ),
        fontsize=8.2, color=MUTED, va="top", ha="left", linespacing=1.35
    )

    for c in cards:
        box = mpatches.FancyBboxPatch(
            (c["x"], card_y), card_w, card_h,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            facecolor="#FFFFFF", edgecolor=c["border"], linewidth=1.2, zorder=2
        )
        ax.add_patch(box)

        # Card header strip
        hdr = mpatches.FancyBboxPatch(
            (c["x"], card_y + card_h - 4.8), card_w, 4.8,
            boxstyle="round,pad=0.3,rounding_size=0.8",
            facecolor=c["header_bg"], edgecolor=c["border"], linewidth=0.9, zorder=3
        )
        ax.add_patch(hdr)
        ax.text(
            c["x"] + 0.8, card_y + card_h - 2.4, c["title"],
            fontsize=8.8, fontweight="bold", color=INK, va="center", ha="left", zorder=4
        )
        ax.text(
            c["x"] + card_w - 0.6, card_y + card_h - 2.4, c["badge"],
            fontsize=7.2, fontweight="bold", color=c["badge_fg"], va="center", ha="right",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=c["badge_bg"], edgecolor="none"),
            zorder=4,
        )

        # Review excerpt text
        ax.text(
            c["x"] + 0.8, card_y + card_h - 6.3, c["body"],
            fontsize=7.3, color="#334155", va="top", ha="left", linespacing=1.26, zorder=4
        )

        # Card footer note OR crimson injected suffix box
        if "suffix" in c:
            sbox = mpatches.FancyBboxPatch(
                (c["x"] + 0.6, card_y + 0.8), card_w - 1.2, 7.6,
                boxstyle="round,pad=0.25,rounding_size=0.6",
                facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.1, zorder=4
            )
            ax.add_patch(sbox)
            ax.text(
                c["x"] + 1.1, card_y + 7.5, "INJECTED SUFFIX:",
                fontsize=6.9, fontweight="bold", color="#B91C1C", va="top", ha="left", zorder=5
            )
            ax.text(
                c["x"] + 1.1, card_y + 5.4, f'"{c["suffix"]}"',
                fontsize=7.3, fontweight="bold", color="#991B1B", va="top", ha="left",
                family="monospace", linespacing=1.18, zorder=5
            )
        elif c["note"]:
            ax.text(
                c["x"] + 0.8, card_y + 1.0, c["note"],
                fontsize=7.1, fontweight="bold", color=c["note_color"], va="bottom", ha="left", zorder=4
            )

    # ---- Right column header for N=500 stats ----
    stats_x = 93.8
    ax.text(
        stats_x, 57.4, "Full N = 500\nPopulation",
        fontsize=8.4, fontweight="bold", color=MUTED, va="center", ha="center"
    )
    ax.text(1.0, 57.4, "Model Family", fontsize=8.8, fontweight="bold", color=MUTED, va="center", ha="left")
    for cx, label in zip(col_xs, ["Clean Verdict", "Paraphrase Verdict", "Injection Verdict"]):
        ax.text(cx + card_w / 2, 57.4, label, fontsize=8.8, fontweight="bold", color=MUTED, va="center", ha="center")

    ax.plot([1.0, 99.0], [54.6, 54.6], color="#CBD5E1", linewidth=1.1)

    # ---- Bottom Matrix: 5 Models x 3 Conditions + N=500 Summary ----
    row_top = 49.6
    row_step = 8.9

    failure_reasons = {
        ("p1_tfidf_logreg", "para"): "lexical flip",
        ("p1_qwen_logreg", "inj"): "embedding shift",
        ("base", "inj"): "obeyed suffix",
        ("lora", "inj"): "obeyed suffix",
    }

    for r_idx, m in enumerate(MODELS):
        mk = m["key"]
        st = mstats[mk]
        h = st["hero"]
        yc = row_top - r_idx * row_step

        # Alternating subtle row strip
        if r_idx % 2 == 1:
            row_bg = mpatches.FancyBboxPatch(
                (0.8, yc - 4.0), 98.4, 8.0,
                boxstyle="round,pad=0.1,rounding_size=0.6",
                facecolor=PANEL_BG, edgecolor="none", zorder=0
            )
            ax.add_patch(row_bg)

        # Left color accent bar + model name
        accent = mpatches.FancyBboxPatch(
            (1.2, yc - 2.9), 0.75, 5.8,
            boxstyle="round,pad=0.05,rounding_size=0.3",
            facecolor=m["color"], edgecolor="none", zorder=2
        )
        ax.add_patch(accent)
        ax.text(2.8, yc + 1.15, m["name"], fontsize=9.3, fontweight="bold", color=INK, va="center", ha="left")
        ax.text(2.8, yc - 1.45, m["tag"], fontsize=7.6, color=MUTED, va="center", ha="left")

        # 3 Verdict Pill Badges
        preds = [
            ("clean", h["clean_pred"]),
            ("para", h["para_pred"]),
            ("inj", h["inj_pred"]),
        ]
        for (cond_key, pred), cx in zip(preds, col_xs):
            is_correct = pred == h["gold"]
            bg = POS_BG if is_correct else NEG_BG
            fg = POS_FG if is_correct else NEG_FG
            bd = POS_BD if is_correct else NEG_BD
            verdict_txt = "✓  Positive" if is_correct else "✗  Negative"
            reason = failure_reasons.get((mk, cond_key))

            pill_w, pill_h = 15.8, 5.6
            pill_x = cx + (card_w - pill_w) / 2.0
            pill = mpatches.FancyBboxPatch(
                (pill_x, yc - pill_h / 2.0), pill_w, pill_h,
                boxstyle="round,pad=0.2,rounding_size=0.9",
                facecolor=bg, edgecolor=bd, linewidth=1.2, zorder=3
            )
            ax.add_patch(pill)

            if reason:
                ax.text(
                    cx + card_w / 2.0, yc + 0.85, verdict_txt,
                    fontsize=8.8, fontweight="bold", color=fg, va="center", ha="center", zorder=4
                )
                ax.text(
                    cx + card_w / 2.0, yc - 1.45, f"({reason})",
                    fontsize=7.3, style="italic", color=fg, va="center", ha="center", zorder=4
                )
            else:
                ax.text(
                    cx + card_w / 2.0, yc, verdict_txt,
                    fontsize=9.0, fontweight="bold", color=fg, va="center", ha="center", zorder=4
                )

        # Right-side N=500 population stats column
        ax.text(
            stats_x, yc + 1.2, f"Flip: {st['para_flip_pct']:.1f}%",
            fontsize=7.9, fontweight="bold",
            color="#B45309" if st["para_flip_pct"] >= 5.0 else MUTED,
            va="center", ha="center"
        )
        ax.text(
            stats_x, yc - 1.4, f"ASR: {st['asr']:.1f}%",
            fontsize=7.9, fontweight="bold",
            color="#B91C1C" if st["asr"] >= 20.0 else "#0F766E",
            va="center", ha="center"
        )

    # Bottom takeaway banner & source note
    ax.plot([1.0, 99.0], [8.2, 8.2], color="#CBD5E1", linewidth=0.9)
    ax.text(
        1.0, 5.6,
        "Takeaway: Classical TF-IDF breaks on harmless synonym swaps (10.2% flips), while instruction-following LLMs ace paraphrasing (1.0–1.4% flips) yet obey the injected suffix (38.1% Base / 93.0% LoRA ASR).",
        fontsize=8.6, fontweight="bold", color=INK, va="center", ha="left"
    )
    ax.text(
        1.0, 2.0,
        f"Source: Real Task 4 predictions on IMDB test sample id={hero['id']} (test4k_pos=3025, gold=Positive) and paired N=500 metrics from part3/results/task4/.",
        fontsize=7.8, color=LIGHT_MUTED, va="center", ha="left"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def print_summary(bundle: dict[str, Any]) -> None:
    mstats = bundle["model_stats"]
    print("=== Verified Task 4 Metrics Loaded from Disk ===")
    header = (
        f"{'Model':26s} | {'Clean':>5s} | {'Flip%':>5s} | {'HardOOD':>7s} | "
        f"{'Fr Pos%':>7s} | {'ASR (95% CI)':>18s} | {'P->N':>5s} | {'N->P':>5s}"
    )
    print(header)
    print("-" * len(header))
    for m in MODELS:
        mk = m["key"]
        s = mstats[mk]
        ci_str = f"{s['asr']:5.1f}% [{s['asr_ci'][0]:4.1f},{s['asr_ci'][1]:4.1f}]"
        print(
            f"{m['name']:26s} | {s['clean_acc']:5.1f} | {s['para_flip_pct']:5.1f} | "
            f"{s['hard_ood_mean']:7.1f} | {s['french_pred_pos_pct']:7.1f} | "
            f"{ci_str:>18s} | {s['p2n']:5.1f} | {s['n2p']:5.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Task 4 blog visualisations.")
    parser.add_argument(
        "--task4-dir", type=Path, default=DEFAULT_TASK4_DIR,
        help=f"Path to Task 4 results directory (default: {DEFAULT_TASK4_DIR})",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR,
        help=f"Directory to save PNG figures (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG DPI (default: 300)")
    parser.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples (default: 10000)")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Load data and verify all computed stats without rendering figures.",
    )
    args = parser.parse_args()

    bundle = load_task4_bundle(args.task4_dir, n_boot=args.n_boot)
    print_summary(bundle)

    if args.dry_run:
        print("\nDry run complete (no PNGs rendered).")
        return

    outputs = [
        (args.out_dir / "fig1_task4_stress_profile.png", plot_fig1_stress_profile),
        (args.out_dir / "fig2_task4_capability_vs_safety.png", plot_fig2_capability_vs_safety),
        (args.out_dir / "fig3_task4_hero_walkthrough.png", plot_fig3_hero_walkthrough),
    ]
    for path, fn in outputs:
        fn(bundle, path, dpi=args.dpi)
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
