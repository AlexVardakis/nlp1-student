#!/bin/bash
#SBATCH --job-name=task2_smoke
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60G
#SBATCH --constraint=scratch-node
#SBATCH --time=00:15:00
#SBATCH --output=logs/task2_smoke_%j.out

# Short GPU smoke test (~3-4 min, ~8 SBUs) BEFORE launching the full Task 2 sweep.
# Verifies on real A100 hardware:
#   1. Base model load (Qwen/Qwen3.5-4B, BF16) + language-model-only LoRA targets
#   2. Worst-case longest-sequence val_loss (OOM check)
#   3. 8 optimizer steps with sliced-logit assistant-only loss + measured peak VRAM
#   4. Adapter save, 40-review HF eval (at full 8192 ctx including Q4_long), unload,
#      reload + merge to NVMe ($TMPDIR), and vLLM reload + HF-vs-vLLM parity check.

set -euo pipefail

module purge
module load 2025
module load Anaconda3/2025.06-1

REPO_PART3="${HOME}/nlp1-student/part3"
cd "${REPO_PART3}"
mkdir -p logs results/task2/smoke_test
source activate nlp3

export HF_HOME="/scratch-shared/${USER}/hf_cache"
mkdir -p "${HF_HOME}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

python -c "import peft, accelerate" 2>/dev/null || pip install -q --upgrade-strategy only-if-needed peft accelerate

echo "=== Job ${SLURM_JOB_ID:-local} (Task 2 GPU Smoke Test) on $(hostname) at $(date) ==="
echo "HF_HOME=${HF_HOME} | TMPDIR=${TMPDIR:-/tmp}"
nvidia-smi

python -u run_task2.py \
  --stage smoke \
  --task1-dir "${REPO_PART3}/results/task1" \
  --output-dir "${REPO_PART3}/results/task2"

echo "=== Task 2 GPU Smoke Test Finished at $(date) ==="
