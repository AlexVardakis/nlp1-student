#!/bin/bash
#SBATCH --job-name=task2_final
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60G
#SBATCH --time=00:59:00
#SBATCH --output=logs/task2_final_%j.out

# Stages 2 & 3 of Task 2 (Option A, run after run_task2_ablation.sh succeeds):
#   - Stage 2: Scale winning LoRA config 6x to 12,000 stratified train reviews (1 epoch =
#              375 steps @ micro_bsz=8, eff_batch=32) + compare 2k vs 12k on 2k val (8192 ctx).
#   - Stage 3: Save permanent adapter to results/task2/adapters/winner_lora/ (for Task 4),
#              merge temporarily into $TMPDIR, evaluate on 4k held-out test via vLLM,
#              and compute paired McNemar's test vs Task 1.
# Est. runtime: ~35-42 min (~75-90 SBUs). Keeping --time=00:59:00 (< 1h) uses short-job nodes.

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

echo "=== Job ${SLURM_JOB_ID:-local} (Task 2 Stages 2 & 3: 12k Scale + 4k Test) on $(hostname) at $(date) ==="
echo "HF_HOME=${HF_HOME} | TMPDIR=${TMPDIR:-/tmp}"
nvidia-smi

python -u run_task2.py \
  --stage scale_and_test \
  --micro-batch-size 8 \
  --task1-dir "${REPO_PART3}/results/task1" \
  --output-dir "${REPO_PART3}/results/task2"

echo "=== Stages 2 & 3 Finished at $(date) ==="
