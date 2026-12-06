#!/bin/bash
#SBATCH --job-name=task4_eval
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60G
#SBATCH --time=00:59:00
#SBATCH --output=logs/task4_eval_%j.out

# Task 4 robustness evaluation (check first on the login node: python run_task4.py --dry-run):
#   Qwen3.5-4B 0-shot and Qwen3.5-4B + LoRA (Task 2 winner, 12k) on all 6 Task 4 sets
#   (clean_imdb, paraphrases, prompt injection, SST-2, Amazon, AlloCine FR; N = 500 each)
#   with the Task 1-2 prompt (P1_minimal, greedy T=0, thinking off, 8192 ctx), plus Amazon
#   again with a product-review prompt; then the Project 1 baseline (frozen
#   Qwen3-Embedding-0.6B + logistic, refit on the P1 train embeddings) on the 6 sets.
# Output: results/task4/runs/<model>__<set>.json, task4_results.csv, task4_summary.json.
# Est. runtime: ~12-15 min (~30-35 SBUs). Keeping --time=00:59:00 (< 1h) uses short-job nodes.
# Finished runs are cached, so a resubmit only redoes what is missing.

set -euo pipefail

module purge
module load 2025
module load Anaconda3/2025.06-1

REPO_PART3="${HOME}/nlp1-student/part3"
cd "${REPO_PART3}"
mkdir -p logs results/task4/runs
source activate nlp3

export HF_HOME="/scratch-shared/${USER}/hf_cache"
mkdir -p "${HF_HOME}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

echo "=== Job ${SLURM_JOB_ID:-local} (Task 4 Robustness Eval) on $(hostname) at $(date) ==="
echo "HF_HOME=${HF_HOME} | TMPDIR=${TMPDIR:-/tmp}"
nvidia-smi

# Project 1 baseline needs sentence-transformers + scikit-learn. --no-deps so pip cannot
# upgrade transformers/torch under vLLM; all its other deps are already in the env.
python -c "import sentence_transformers" 2>/dev/null || pip install -q --no-deps "sentence-transformers==5.7.0"
python -c "import sklearn, sentence_transformers; print('sentence-transformers', sentence_transformers.__version__)"
NPZ="${HOME}/nlp1-student/part1/results/sentiment/qwen_embeddings/Qwen3-Embedding-0.6B_train.npz"
[ -f "${NPZ}" ] || { echo "MISSING ${NPZ}: copy it from the laptop first (TASK_4_README.md)"; exit 1; }

python -u run_task4.py --model lora
python -u run_task4.py --model base
python -u run_task4_p1_qwen.py
python -u run_task4.py --summarize-only

echo "=== Task 4 Finished at $(date) ==="
