#!/bin/bash
#SBATCH --job-name=task2_ablate
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60G
#SBATCH --time=00:59:00
#SBATCH --output=logs/task2_ablate_%j.out

# Stage 1 of Task 2 (Option A): 6 core one-at-a-time LoRA configs (+ optional #7 combo)
# on 2,000 stratified IMDB train reviews (1 epoch = 63 steps @ micro_bsz=8, eff_batch=32;
# LR axis {1e-5, 5e-5, 2e-4}, 10% warmup), evaluated on 2k val at 8192 ctx.
# Est. runtime: ~40-45 min (~85-95 SBUs). Keeping --time=00:59:00 (< 1h) uses short-job nodes.

set -euo pipefail

module purge
module load 2025
module load Anaconda3/2025.06-1

REPO_PART3="${HOME}/nlp1-student/part3"
cd "${REPO_PART3}"
mkdir -p logs results/task2/runs results/task2/adapters
source activate nlp3

export HF_HOME="/scratch-shared/${USER}/hf_cache"
mkdir -p "${HF_HOME}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

python -c "import peft, accelerate" 2>/dev/null || pip install -q --upgrade-strategy only-if-needed peft accelerate

echo "=== Job ${SLURM_JOB_ID:-local} (Task 2 Stage 1: 2k Ablation) on $(hostname) at $(date) ==="
echo "HF_HOME=${HF_HOME}"
nvidia-smi

python -u run_task2.py \
  --stage ablation \
  --micro-batch-size 8 \
  --task1-dir "${REPO_PART3}/results/task1" \
  --output-dir "${REPO_PART3}/results/task2"

echo "=== Stage 1 Finished at $(date) ==="
