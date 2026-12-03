# Project 3 — Task 1 Design Decisions & Notes

> Living notes for implementation, oral assessment, and the final blog post.  
> Status: **Task 1 plan finalized** (ready for implementation).

---

## 0. Data Splits, Preprocessing & Pre-Run Checks

- **Tuning / ablation split (Steps 1.3–1.6):** Full **2,000-review validation set** (`part1/results/sentiment/validation_test_indices.npy`) from `mteb/imdb`.
  - **Why:** Keeps `new_test_indices.npy` (22,678 reviews) strictly untouched during prompt/few-shot/sampling selection (no test-set leakage). Running all 2,000 validation reviews on an A100 with vLLM takes ~20–40s/run and gives tighter standard errors ($\text{SE} \approx 0.6\text{–}0.7\%$) than a 1,000-review subsample.
  - **Required check before LLM runs:** Verify that the 2,000-review validation set is representative of the full IMDB dataset (compare positive/negative class balance and word-count distribution—mean, median, quartiles, histogram, KS test—against the training and held-out test splits).
- **Final head-to-head test split (Qwen3.5-4B vs. Granite-4.2-3b):** A **stratified 4,000-review subsample** of the held-out test set (`new_test_indices.npy`), stratified jointly on `label × word_count_quartile` (fixed seed, indices saved to disk for reproducibility, and checked for representativeness against the full 22,678-review test set).
  - **Why 4,000 reviews:** Avoids running all 22.7k test reviews while keeping standard error small ($\text{SE} \approx 0.45\text{–}0.50\%$ around 90–95% accuracy, matching Project 1 & 2's 0.5pp ROPE) and runtime very fast (~40–80s per run on A100).
- **Text preprocessing for LLMs:** Start from `text_original` and apply **HTML tag/entity stripping only** (collapse redundant whitespace). Preserve natural casing, punctuation, and stopwords because pretrained LLMs use cues like `"TERRIBLE!!!"` and `"not good"`.
- **Thinking mode:** **Explicitly disabled** (`chat_template_kwargs={"enable_thinking": False}`) for all Task 1 experiments on both models.
  - **Why:** Both `Qwen/Qwen3.5-4B` and `ibm-granite/granite-4.2-3b` default to `enable_thinking=True`. Keeping thinking off avoids 30–50× latency overhead and keeps Task 1 cleanly separated from Chain-of-Thought reasoning (Extra Mile).

---

## 1.1 Model Selection, Size & Quantization (GPU Rationale)

- **Primary model:** `Qwen/Qwen3.5-4B` (~4.66B params; hybrid Gated DeltaNet linear attention + full Gated Attention; 262K context; Apache 2.0).
- **Cross-family comparison model:** `ibm-granite/granite-4.2-3b` (~3–4B params; dense decoder-only Transformer `GraniteForCausalLM`; 128K context; Apache 2.0).
- **Why compare these two:** Comparable parameter scale (~3–4.7B), distinct model families and training pipelines, and contrasting architectures (hybrid linear+full attention vs. standard dense Transformer).
- **Why ~4B size is appropriate:** Strong zero-shot instruction following and sensitivity to nuance (negation, sarcasm, mixed reviews) compared to 0.5B tutorial models, while remaining fast enough for systematic ablations and practical for Task 2 LoRA fine-tuning on a single GPU.
- **Quantization choice — native `BF16` (no 4-bit/8-bit quantization):**
  - **GPU argument (Colab A100 40GB / 80GB):** `Qwen3.5-4B` weights in BF16 take only **~9.3 GB VRAM** (`granite-4.2-3b` takes **~6–8 GB**), leaving 30+ GB free for KV cache and large batches.
  - Running native BF16 avoids quantization degradation/calibration noise without sacrificing throughput.
  - *Lookahead for Task 2:* Hybrid linear-attention layers in Qwen3.5 are also more numerically stable under BF16 LoRA than 4-bit QLoRA.

---

## 1.2 Task Framing, Output Parsing & Metrics

- **Framing:** **Direct single-pass label generation** (`Positive` or `Negative`).
  - *Why not Multiple-Choice (`A`/`B`):* `"Positive"` and `"Negative"` already carry strong semantic meaning from pretraining; letter labels add indirection and introduce option-order bias.
  - *Why not multi-question decomposition + aggregation:* Movie reviews express sentiment holistically (e.g., great acting but terrible plot); heuristic aggregation loses holistic weighting, multiplies compute cost by $k\times$, and compounds parsing errors.
- **Output format & parser:**
  - Unconstrained generation with `max_new_tokens=16` so instruction-following failures remain observable.
  - Strict output line shared across prompts: *"Reply with exactly one word: Positive or Negative."*
  - Deterministic parser: strip whitespace/punctuation → exact case-insensitive match → first-word regex fallback → `invalid` (`-1`).
- **Evaluation metrics:**
  - **Primary metric:** **Accuracy** (IMDB is balanced ~50/50, so accuracy weights all four confusion-matrix cells equally; Macro-F1 omitted to keep reporting concise).
  - **Diagnostics:** **Invalid / Non-compliance Rate**, **% Predicted Positive** (class balance), **Confusion Matrix**.
  - **Head-to-head comparison extras (Step 1.6):** **McNemar's test / model agreement**, **error rate by review length quartile**, and **resource stats** (peak VRAM, wall-clock time, reviews/sec).

---

## 1.3 Step 1 — Instruction / Prompt Comparison (0-Shot, Greedy `T=0`)

Compare **2 prompts** on the 2,000-review validation set (identical output-format line so only the instruction framing changes; Expert Persona P2 dropped):

1. **P1 — Minimal Direct:**  
   > *"Classify the sentiment of the following movie review as Positive or Negative. Reply with exactly one word: Positive or Negative."*
2. **P3 — Criteria-Guided:**  
   > *"Classify the overall sentiment of the following movie review as Positive or Negative. Focus on the reviewer's final verdict, paying attention to sarcasm, negation, and mixed praise or criticism. Reply with exactly one word: Positive or Negative."*

- **Selection rule:** Carry forward the higher-accuracy prompt (also checking invalid rate; ties go to the simpler P1).

---

## 1.4 Step 2 — Zero-Shot vs. Few-Shot (Number, Order & Example Choice)

All demonstrations drawn strictly from the **training set** (never validation/test), formatted as alternating `user`/`assistant` turns, evaluated on the 2,000-review validation set with greedy decoding (`T=0`) and the winning prompt from Step 1 (**4-shot dropped**):

1. **0-shot:** Baseline from Step 1 (already run).
2. **1-shot (Class-bias test — 2 runs):**
   - `1-shot (Pos only)`
   - `1-shot (Neg only)`
   - *Goal:* Test whether showing a single class in binary classification skews predictions toward that class.
3. **2-shot (Balanced, 1 per class — 3 runs):**
   - `2-shot [Pos, Neg]` (Set A — typical medium-length ~100-word train reviews)
   - `2-shot [Neg, Pos]` (exact same Set A, reversed order → tests **order sensitivity**)
   - `2-shot [Pos, Neg]` (Set B — alternative pair from train → tests **example choice sensitivity**)

- **Selection rule:** Pick the best shot setup considering accuracy, class balance, and stability.

---

## 1.5 Step 3 — Sampling Parameters (Focused Sweep, No Majority Voting)

Evaluated on the 2,000-review validation set using the winning prompt + shot setup from Steps 1.3–1.4. Run **3 seeds (`0, 1, 2`)** for every stochastic config (`T > 0`) and report **mean ± std accuracy**, seed flip rate, and invalid rate:

| Axis | Settings (`enable_thinking=False`) | Runs |
|---|---|---|
| **Greedy baseline** | `T = 0.0` (already run in Step 2) | 0 new |
| **Temperature** (`top_p=1.0, top_k=-1`) | `T = 0.3`, `T = 0.7` | 2 × 3 seeds = 6 |
| **Top-$p$** (`T=0.7, top_k=-1`) | `top_p = 0.5`, `top_p = 0.8` *(1.0 reused above)* | 2 × 3 seeds = 6 |
| **Top-$k$** (`T=0.7, top_p=1.0`) | `top_k = 2`, `top_k = 20` *(-1 reused above)* | 2 × 3 seeds = 6 |
| **Qwen3.5 recommended preset** | `T = 0.7, top_p = 0.8, top_k = 20` | 1 × 3 seeds = 3 |

- **Total new runs in Step 1.5:** 21 runs (~7–12 min total on Colab A100 with vLLM prefix caching).
- **Selection rule:** Pick the winning sampling configuration for Qwen3.5-4B (preferring deterministic greedy `T=0.0` if stochastic configs show no meaningful accuracy gain).

---

## 1.6 Step 4 — Cross-Family Comparison (`ibm-granite/granite-4.2-3b`) & Final Test

### A. Validation check on Granite 4.2 3B (2,000-review validation set)
Use the same winning prompt & shot setup (`enable_thinking=False`, BF16) and run **2 sampling configs** to ensure any performance gap is not just a tuning mismatch:
1. **Qwen's winning sampling config** (1 run if greedy, or 3 seeds if stochastic).
2. **IBM's recommended sampling config** (`T = 1.0, top_p = 0.95`, 3 seeds).

### B. Final Head-to-Head Test Evaluation (Stratified 4,000-review held-out test subsample)
Evaluate once on the **4,000-review stratified subsample of `new_test_indices.npy`**:
1. **`Qwen/Qwen3.5-4B`** (winning config from Steps 1.3–1.5)
2. **`ibm-granite/granite-4.2-3b`** (with Qwen's winning config, plus IBM's recommended config if it won on validation)

**Final comparison report:**
- Accuracy, Invalid Rate, % Predicted Positive, Confusion Matrix.
- **McNemar's test** & prediction agreement rate between Qwen3.5-4B and Granite-4.2-3b.
- **Accuracy / error rate by review word-count quartile**.
- **Compute/resource comparison:** Peak VRAM, wall-clock time, throughput (reviews/sec).

---

## Implementation Stack (Colab A100)

- **Engine:** `vLLM` offline Python API (`vllm.LLM` + `SamplingParams`, `dtype="bfloat16"`, `enable_prefix_caching=True`, `max_model_len=8192`).
- **Artifacts saved:** All per-run raw generations, parsed labels, and metrics saved as JSON under `part3/results/task1/` (plus saved 4,000-review test subsample indices) so notebooks/plots can reload without re-running GPU jobs.
- **Estimated total A100 runtime for all of Task 1:** ~20–30 minutes end-to-end (including pip setup + model downloads).
