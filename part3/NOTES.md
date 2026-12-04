# Project 3 — Task 1 & Task 2 Design Decisions & Notes

> Living notes for implementation, oral assessment, and the final blog post.  
> Status: **Task 1 completed** (results documented in `part3/project.ipynb`) | **Task 2 plan finalized** (ready for implementation).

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

## Implementation Stack (Snellius A100)

- **Engine:** `vLLM` offline Python API (`vllm.LLM` + `SamplingParams`, `dtype="bfloat16"`, `enable_prefix_caching=True`, `max_model_len=8192`).
- **Artifacts saved:** All per-run raw generations, parsed labels, and metrics saved as JSON under `part3/results/task1/` (plus saved 4,000-review test subsample indices) so notebooks/plots can reload without re-running GPU jobs.
- **Actual Snellius A100 runtime for Task 1:** 30.5 minutes end-to-end (~65 SBUs).

---

# Task 2 — Parameter-Efficient Fine-Tuning (LoRA)

## 2.1 Method Choice & Intuition (Why LoRA, Not Full Fine-Tuning)

- **Base model:** `Qwen/Qwen3.5-4B` in native **BF16** (Task 1 winner: `95.10%` on 4k test, strongest on longer reviews).
- **Why full fine-tuning is infeasible here:**
  - Full BF16 AdamW fine-tuning of a ~4.66B model requires weights (~9 GB) + gradients (~9 GB) + FP32 Adam optimizer states (~37 GB) + activations → **>60 GB VRAM** (exceeds a single Snellius A100-40GB) and stores ~9 GB per checkpoint.
- **How LoRA solves this intuitively:**
  - Freeze the pretrained weight matrix $W_0$ and attach two low-rank matrices $A \in \mathbb{R}^{d \times r}$ and $B \in \mathbb{R}^{r \times k}$ ($r \ll d, k$), forming $W' = W_0 + \frac{\alpha}{r} B A$.
  - Only **~0.1%–1% of parameters** need gradients and Adam optimizer states → peak training VRAM fits comfortably on 1× A100-40GB in native BF16 (without needing 4-bit QLoRA, which is less numerically stable on Qwen3.5's hybrid linear-attention layers; exact VRAM will be logged empirically per run), and saved adapters shrink from ~9 GB to tens of megabytes.

---

## 2.2 Key Training Improvements Over the Tutorial Baseline (`utils/fine_tuning.py`)

1. **Assistant-only (completion-only) loss on sliced supervised logits:**
   - The tutorial's `DataCollatorForLanguageModeling(mlm=False)` computes cross-entropy loss over every token of the input review.
   - We mask all system + user review tokens (`label = -100`) and compute cross-entropy **only on the assistant's target label (`Positive` / `Negative` + `<|im_end|>`)**, slicing out only the supervised positions before casting to FP32 (preventing full-vocabulary FP32 logit spikes on Qwen3.5's ~248k vocab).
2. **Longer training context (`train_max_seq_len = 1024`) & full evaluation context (`eval_max_seq_len = 8192`):**
   - IMDB's 95th percentile is ~593 words (~800 tokens); truncating at `256` (as in the AG News tutorial) cuts off the reviewer's final verdict—precisely where Task 1 showed Qwen is *most* accurate (`Q4_long = 95.69%`).
   - We train at `max_seq_len = 1024` (with head+tail truncation on the rare >1,024-token reviews so the final verdict and assistant turn are never dropped) and evaluate consistently at **`eval_max_seq_len = 8192`** across validation, final testing, and any fallback engine—matching Task 1's exact evaluation policy.
3. **0-shot inference after fine-tuning (`P1_minimal`, `enable_thinking=False`, greedy `T=0`):**
   - Evaluating the LoRA-adapted model **0-shot** tests whether fine-tuning can match or beat Task 1's 2-shot accuracy (`95.10%`) while recovering 0-shot inference speed (Task 1 baseline 0-shot was `77 rev/s` vs. `42 rev/s` for 2-shot; actual merged-LoRA speed will be measured directly in vLLM) and checking whether Qwen's positive skew (`51.98%` pred pos) improves.

---

## 2.3 Limiting Overfitting Ahead of Task 4 OOD Testing (Presentation Talking Point)

- **Key question:** *If we only compute loss on the `Positive`/`Negative` label token, how can over-training still memorize IMDB-specific data?*
- **Answer:** Even with assistant-only loss, **backpropagation flows backwards through every attention and MLP layer reading the input review** (`review tokens → hidden states → final label`). Over too many epochs (e.g., 3–5 epochs), the LoRA adapters can still overfit to IMDB in three ways:
  1. **Spurious domain shortcuts:** Up-weighting IMDB-specific correlates (e.g. `"8/10"`, `"Oscar"`, `"direct-to-video"`, `"plot holes"`, `"B-movie"`, `"cinematography"`) that may not transfer to OOD domains (Task 4).
  2. **Over-confident calibration:** Driving logits toward extreme confidence on IMDB-like style, potentially making predictions more brittle under domain shift or paraphrasing.
  3. **Feature drift:** Pulling adapted layers further from general-purpose language understanding.
- **Precautions (to be tested empirically in Task 4):** Combining **LoRA** (frozen base weights) + **assistant-only loss** (no next-token memorization of movie text) + **1 epoch** may help limit IMDB overfitting—whether this actually improves OOD robustness will be measured directly in Task 4, not assumed beforehand.

---

## 2.4 Hyperparameter Search & Scaling Strategy (Compute-Budget Aware)

### Stage 0 — Real GPU Smoke Test (`run_task2_smoke.sh`, PASSED in 5.5 min)
- Verified end-to-end on Snellius A100-40GB before launching the full sweep:
  - Exact language-model-only targeting: `attn_only = 32` linear modules (`8` full-attention layers), `attn_mlp = 128` modules (`8` attn + `32` MLP layers, **zero vision-tower layers**).
  - Measured peak VRAM at `micro_batch_size = 2`: **10.5 GB allocated / 12.3 GB device VRAM** (zero OOM even on the 24 longest validation reviews), allowing us to safely raise `micro_batch_size` to **`8`** (`grad_accum = 4`, `eff_batch = 32`) for faster training.
  - **100.0% exact HF-vs-vLLM prediction agreement** on 40 stratified validation reviews at `8,192` ctx (`97.50%` acc, `0%` invalid, vLLM `67.7 rev/s`).
  - **Key empirical LR finding from the smoke run:** At `lr = 1e-4` (with `alpha = 2r`), `train_loss` collapsed to `0.00002` by step 4 (overconfident logits on a model already starting at `val_loss = 0.1198`), causing `val_loss` to spike to `1.2465` at step 8 on hard examples. We therefore shifted the LR sweep downward to **`{1e-5, 5e-5, 2e-4}`** (centered at `5e-5`) and increased linear warmup to **`10%`**.

### Stage 1 — One-at-a-Time Ablation (`2,000` stratified train reviews, `1 epoch` = 63 steps; est. ~40–45 min total)
Instead of a full `3 × 2 × 3 = 18`-run grid, we fix a balanced `2,000`-review subset of `df_train` (stratified across `label × word_count_quartile`, `train_2k_indices.npy`) and vary **one knob at a time** around a center config (`eff_batch = 32`, `micro_batch_size = 8`, `train_max_seq_len = 1024`, `eval_max_seq_len = 8192`, `warmup = 10%`, `lora_alpha = 2 * r` so scaling $\alpha/r = 2$ stays constant):

| Run # | Rank `r` (`alpha`) | Target Modules | Learning Rate | What It Isolates |
|---:|---:|---|---:|---|
| **1 (Center)** | `16` (`32`) | `attn + mlp` (128 layers) | `5e-5` | Baseline reference (calibrated from smoke test) |
| **2** | **`4`** (`8`) | `attn + mlp` | `5e-5` | Low rank / adapter capacity vs. params & disk size |
| **3** | **`32`** (`64`) | `attn + mlp` | `5e-5` | High rank capacity vs. overfitting & VRAM |
| **4** | `16` (`32`) | **`attn_only`** (32 layers) | `5e-5` | **Qwen3.5-specific:** only 8/32 layers are full attention vs. all 32 having MLPs |
| **5** | `16` (`32`) | `attn + mlp` | **`1e-5`** | Conservative step size (gentle calibration / underfitting check) |
| **6** | `16` (`32`) | `attn + mlp` | **`2e-4`** | Aggressive step size (overconfidence / instability check) |

*(Safeguard: if the best `r`, best `target_modules`, and best `lr` form an untested combination, run 1 extra confirmation run #7 before scaling up.)*

- Every config is evaluated **0-shot** on the exact same **2,000-review validation set** (`validation_test_indices.npy`) at `eval_max_seq_len = 8192`.
- **Logged for every run (both sides of the tradeoff):**
  - *Resources:* `% trainable params`, adapter size (MB), peak GPU VRAM (GB), wall-clock training time (s / SBUs), inference throughput (`rev/s`).
  - *Performance:* 2k validation accuracy (± SE), invalid rate, `% Pred Pos`, confusion matrix, train/val loss curve.

### Stage 2 — Data-Scale Tradeoff (Winning Config Scaled 6× to `12,000` Stratified Reviews, `1 epoch` = 375 steps)
- Train **only the winning LoRA config** on a balanced `12,000`-review stratified subset of `df_train` (`train_12k_indices.npy`, `1 epoch` = 375 steps, est. ~32–38 min—fits cleanly inside a `< 1h` Snellius short-job slot), logging validation loss periodically to track convergence.
- Compare **`2k` (1 epoch)** vs. **`12k` (1 epoch)** on the exact same 2,000-review validation set to quantify whether 6× more training data/compute meaningfully improves accuracy.

### Stage 3 — Final Held-Out Test Evaluation (`4,000` Stratified Test Reviews)
- Evaluate the single winning LoRA model **once** (0-shot, `P1_minimal`, greedy `T=0`) on `results/task1/test_4k_indices.npy`.
- Run exact paired **McNemar's test** against Task 1's `Qwen3.5-4B (2-shot)` (`95.10%`) and `Granite-4.2-3B (2-shot)` (`94.58%`), plus review-length quartile breakdown, confusion matrix, and speed comparison (`~77 rev/s` 0-shot LoRA vs. `42 rev/s` 2-shot).
- Save the final LoRA adapter permanently under `part3/results/task2/` for reuse in **Task 4** (OOD domain shift, paraphrasing, and stress tests).
