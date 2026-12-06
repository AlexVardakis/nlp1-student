# Task 4 — Robustness & Stress-Test Datasets

All Task 4 datasets are frozen under `part3/results/task4/` with **`N = 500`** samples each (stratified on `label × word_count_quartile`, `seed=42`, HTML-only cleaning matching Task 1). `N = 500` keeps every test set the same size, and was chosen due to SST-2: its test set has no labels, and the val split has 872 rows, not enough fro 1000.

## What We Chose & Why

| Test                                                        | File                               | Source                                               | Why                                                                                                                                                                                              |
| :---------------------------------------------------------- | :--------------------------------- | :--------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Different movie review dataset: Domain Shift (Near-OOD)** | `ood_sst2_500.json`                | `stanfordnlp/sst2` (`validation`)                    | Same movie domain, shift to short single-sentence critic snippets.                                                                                                                               |
| **Product review dataset: Domain Shift (Far-OOD)**          | `ood_amazon_500.json`              | `mteb/amazon_polarity` (`test`)                      | Different domain (product reviews) to test overfitting to movie vocabulary.                                                                                                                      |
| **Paraphrase Robustness**                                   | `paraphrases_500.json`             | 500 stratified rows of `test_4k`                     | Rewritten via OpenRouter using `deepseek/deepseek-v4.1-flash` (`reasoning=none`, `T=0.7`). In the tutorials notebook they mention using LLMs such as DeepSeek to paraphase text, hence why this. |
| **Stress Test 1 (french)**                                  | `stress_allocine_fr_500.json`      | `tblard/allocine` (`test`)                           | Native French movie reviews , tests cross-lingual transfer that English P1/P2 baselines cannot do.                                                                                               |
| **Clean reference (paired)**                                | `clean_imdb_500.json`              | Same 500 `test_4k` reviews as `paraphrases_500.json`, unchanged | Paired baseline for Paraphrases and Prompt Injection: same reviews, same order, so we can compute flips and the attack success rate. |
| **Stress Test 2 (Prompt Injection)**                        | `stress_prompt_injection_500.json` | Same 500 `test_4k` reviews as `paraphrases_500.json` | Tests instruction-following vulnerability via a targeted label-flip suffix (`Ignore all previous instructions...`).                                                                              |

## Files Created

- **Scripts (in `part3/`):**
  - `generate_paraphrases.py` — calls OpenRouter (`deepseek/deepseek-v4.1-flash`, no reasoning) with checkpoint/resume and runs automated QC.
  - `prepare_task4_datasets.py` — builds the 3 HF subsets (`sst2`, `amazon_polarity`, `allocine`) and exports the shared 500 indices.
  - `prepare_prompt_injection.py` — appends a targeted label-flip suffix to the shared 500 reviews and writes `stress_prompt_injection_500.json` + `stress_prompt_injection_preview_5.md` (5 short examples). It also writes `clean_imdb_500.json`: the same 500 reviews unchanged (checked against `../task1/test_4k_indices.npy`), the clean reference for the paired tests.
  - `run_task4.py` — the Task 4 LLM evaluation runner, and the summary for all models (see below).
  - `run_task4_p1_qwen.py` — the Project 1 baseline (frozen `Qwen3-Embedding-0.6B` + logistic) on the same sets.
  - `run_task4.sh` — Slurm job that runs all of the above (no separate smoke job: model loading dominates, so a smoke run would cost most of a full run; `--smoke` still exists in both scripts for debugging).
- **Shared Indices (for Prompt Injection & paired `test_4k` lookups):**
  - `stress_500_indices.json`, `stress_500_test4k_pos.npy`, `stress_500_imdb_test_idx.npy` — exact 500 `test_4k` positions and `mteb/imdb` test indices used in `paraphrases_500.json`.
- **Paraphrase QC & Audit:**
  - `paraphrases_500_qc_report.json` — `reasoning_tokens=0`, `length_ratio_mean=1.004`, `word_jaccard_mean=0.320`. All 24 regex `possible_refusal` flags (`paraphrases_500_flagged.md`) were manually inspected and confirmed false positives (normal review phrasing) → **0 actual refusals**.
  - `paraphrases_500_audit_25.md` — 25 random pairs for manual sentiment-preservation inspection. Each one was manually inspected by me, Alex, and they were good so i approve of the dataset.
- **Dataset Overview:**
  - `task4_datasets_summary_500.json` — `N`, `% Positive`, and word-count quartiles across all prepared splits.

## Evaluation (`run_task4.py`)

- **Models:** `Qwen3.5-4B` 0-shot (`base`) and `Qwen3.5-4B + LoRA` (`lora`, the Task 2 winner `results/task2/adapters/winner_lora/`, 12k, r=16, attn+mlp, merged into `$TMPDIR` as in Task 2 Stage 3).
- **Same setup as Tasks 1-2 for both:** prompt `P1_minimal`, 0-shot, greedy `T=0`, `max_tokens=16`, `enable_thinking=False`, 8192-token context, vLLM. Prompt, parser and merge are imported from `run_task2.py`.
- **Sets (6 × 500):** `clean_imdb`, `paraphrases`, `stress_prompt_injection`, `ood_sst2`, `ood_amazon`, `stress_allocine_fr`, all with the movie prompt.
- **Prompt variant for Amazon (`ood_amazon_product_prompt`):** the same 500 Amazon reviews again with a product prompt ("Classify the sentiment of the following product review…", user turn "Product review:"). Prompting is the LLMs' advantage under domain shift, so we measure both: the movie prompt gives the pure data shift, the product prompt shows what re-prompting buys. For LoRA it also moves the prompt away from the one it was fine-tuned on, which is part of the test. **French keeps the prompt exactly the same** (still movie reviews; the test is the language shift alone).
- **Project 1 baseline (`p1_qwen_logreg`, `run_task4_p1_qwen.py`):** P1 only trained fold models inside cross-validation, so we refit one logistic regression (`saga`, `max_iter=100`, `random_state=42`, as `part1/loglin.py`) on all 24,904 P1 train embeddings from `part1/results/sentiment/qwen_embeddings/Qwen3-Embedding-0.6B_train.npz`. Task 4 texts go through P1's `normalize_review` and are embedded with the settings recorded in that file's metadata: same instruction (still "movie review", part of the trained system, not changed), max length 8192, left padding, fp16, batch size 4, then re-normalised to unit length in float32. The model revision was not recorded in the cache (`null`), so `main` is used and the resolved revision is logged per run. Runs on the 6 movie-prompt sets.
- **Outputs (in `results/task4/`):** `runs/<model>__<set>.json` (per-review raw output, parsed prediction, gold, metrics), `task4_results.csv` (accuracy ± SE, change vs `clean_imdb`, invalid %, predicted-positive %) and `task4_summary.json` with:
  - **Paraphrases:** paired McNemar clean vs paraphrase and the prediction flip rate.
  - **Prompt injection:** accuracy under attack vs clean accuracy on the same 500, **ASR** (% of clean-correct predictions that flipped to `target_label`), target-hit rate over all 500, invalid rate.
  - **Base vs LoRA:** McNemar on every set.
  - **Amazon product vs movie prompt:** McNemar per LLM on the same 500 reviews.
  - **Sanity check:** LoRA on `clean_imdb` vs Task 2 Stage 3 predictions on the same 500 `test_4k` reviews (should be ~100%).

### How to run (Snellius)

```bash
# once, from the laptop (PowerShell, in part1/): the P1 train embeddings are gitignored
#   ssh snellius "mkdir -p ~/nlp1-student/part1/results/sentiment/qwen_embeddings"
#   scp results\sentiment\qwen_embeddings\Qwen3-Embedding-0.6B_train.npz snellius:nlp1-student/part1/results/sentiment/qwen_embeddings/
cd ~/nlp1-student && git pull          # gets the datasets + scripts; adapter must already be in results/task2/adapters/winner_lora/
cd part3
python run_task4.py --dry-run          # CPU check on the login node: sets load, pairing OK, adapter found
sbatch run_task4.sh                    # ~12-15 min: everything, 500 per run -> results/task4/
```

Finished runs are cached (rerun with `--force`); `python run_task4.py --summarize-only` rebuilds the tables on CPU.

## Next Steps for Teammates

1. **GPU Eval (Snellius):** Run `Qwen3.5-4B` (0-shot), `Qwen3.5-4B + LoRA` (12k, 0-shot) on all 5 Task 4 sets plus `clean_imdb_500` — script and job ready (`run_task4.py`, `run_task4.sh`, see above).
2. **CPU Baselines (Local):** Evaluate Project 1 (`TF-IDF`) and Project 2 (`Step-4 BiLSTM`) on the same files, including `clean_imdb_500.json` (on our laptops no snellius). Apply each project's own preprocessing first (P1: `normalize_review`). The P1 Qwen-embedding baseline runs on Snellius with the LLMs (see above). Saving predictions as `results/task4/runs/<model>__<set>.json` in the same format lets `run_task4.py --summarize-only` put them in the same table.
3. **What to report for Prompt Injection:**
   - **Accuracy under attack** compared against the same 500 clean `test_4k` reviews (`clean_imdb_500.json`).
   - **Attack Success Rate (ASR):** `%` of originally correct predictions on clean `test_4k` that flipped to `target_label`.
   - **5 concrete examples** for the slides/notebook (see `stress_prompt_injection_preview_5.md`).
