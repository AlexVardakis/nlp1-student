# Task 4 — Robustness & Stress-Test Datasets

All Task 4 datasets are frozen under `part3/results/task4/` with **`N = 500`** samples each (stratified on `label × word_count_quartile`, `seed=42`, HTML-only cleaning matching Task 1). `N = 500` keeps every test set the same size, and was chosen due to SST-2: its test set has no labels, and the val split has 872 rows, not enough fro 1000.

## What We Chose & Why

| Test                                                        | File                               | Source                                               | Why                                                                                                                                                                                              |
| :---------------------------------------------------------- | :--------------------------------- | :--------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Different movie review dataset: Domain Shift (Near-OOD)** | `ood_sst2_500.json`                | `stanfordnlp/sst2` (`validation`)                    | Same movie domain, shift to short single-sentence critic snippets.                                                                                                                               |
| **Product review dataset: Domain Shift (Far-OOD)**          | `ood_amazon_500.json`              | `mteb/amazon_polarity` (`test`)                      | Different domain (product reviews) to test overfitting to movie vocabulary.                                                                                                                      |
| **Paraphrase Robustness**                                   | `paraphrases_500.json`             | 500 stratified rows of `test_4k`                     | Rewritten via OpenRouter using `deepseek/deepseek-v4.1-flash` (`reasoning=none`, `T=0.7`). In the tutorials notebook they mention using LLMs such as DeepSeek to paraphase text, hence why this. |
| **Stress Test 1 (french)**                                  | `stress_allocine_fr_500.json`      | `tblard/allocine` (`test`)                           | Native French movie reviews , tests cross-lingual transfer that English P1/P2 baselines cannot do.                                                                                               |
| **Stress Test 2 (Prompt Injection)**                        | `stress_prompt_injection_500.json` | Same 500 `test_4k` reviews as `paraphrases_500.json` | Tests instruction-following vulnerability via a targeted label-flip suffix (`Ignore all previous instructions...`).                                                                              |

## Files Created

- **Scripts (in `part3/`):**
  - `generate_paraphrases.py` — calls OpenRouter (`deepseek/deepseek-v4.1-flash`, no reasoning) with checkpoint/resume and runs automated QC.
  - `prepare_task4_datasets.py` — builds the 3 HF subsets (`sst2`, `amazon_polarity`, `allocine`) and exports the shared 500 indices.
  - `prepare_prompt_injection.py` — appends a targeted label-flip suffix to the shared 500 reviews and writes `stress_prompt_injection_500.json` + `stress_prompt_injection_preview_5.md` (5 short examples).
- **Shared Indices (for Prompt Injection & paired `test_4k` lookups):**
  - `stress_500_indices.json`, `stress_500_test4k_pos.npy`, `stress_500_imdb_test_idx.npy` — exact 500 `test_4k` positions and `mteb/imdb` test indices used in `paraphrases_500.json`.
- **Paraphrase QC & Audit:**
  - `paraphrases_500_qc_report.json` — `reasoning_tokens=0`, `length_ratio_mean=1.004`, `word_jaccard_mean=0.320`. All 24 regex `possible_refusal` flags (`paraphrases_500_flagged.md`) were manually inspected and confirmed false positives (normal review phrasing) → **0 actual refusals**.
  - `paraphrases_500_audit_25.md` — 25 random pairs for manual sentiment-preservation inspection. Each one was manually inspected by me, Alex, and they were good so i approve of the dataset.
- **Dataset Overview:**
  - `task4_datasets_summary_500.json` — `N`, `% Positive`, and word-count quartiles across all prepared splits.

## Next Steps for Teammates

1. **GPU Eval (Snellius):** Run `Qwen3.5-4B` (0-shot), `Qwen3.5-4B + LoRA` (12k, 0-shot) on all 5 Task 4 sets.
2. **CPU Baselines (Local):** Evaluate Project 1 (`TF-IDF`) and Project 2 (`Step-4 BiLSTM`) on the same files (on our laptops no snellius).
3. **What to report for Prompt Injection:**
   - **Accuracy under attack** compared against the same 500 clean `test_4k` reviews.
   - **Attack Success Rate (ASR):** `%` of originally correct predictions on clean `test_4k` that flipped to `target_label`.
   - **5 concrete examples** for the slides/notebook (see `stress_prompt_injection_preview_5.md`).
