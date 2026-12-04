#!/bin/bash
#SBATCH --job-name=task1_full
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60G
#SBATCH --time=00:55:00
#SBATCH --output=logs/task1_%j.out

# Estimated runtime on 1x A100-40GB (models already cached in /scratch-shared):
# - ~18-22 min if 0-shot wins (~40-45 SBUs)
# - ~26-32 min if 2-shot wins (~55-68 SBUs)
# Keeping --time=00:55:00 (< 1h) qualifies for Snellius's short-job nodes while
# leaving ~2x headroom. All completed runs are saved to results/task1/runs/ so
# re-submitting resumes automatically without redoing finished runs.

set -euo pipefail

module purge
module load 2025
module load Anaconda3/2025.06-1

REPO_PART3="${HOME}/nlp1-student/part3"
cd "${REPO_PART3}"
mkdir -p logs results/task1/runs
source activate nlp3

export HF_HOME="/scratch-shared/${USER}/hf_cache"
mkdir -p "${HF_HOME}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) ==="
echo "HF_HOME=${HF_HOME}"
nvidia-smi

python -u run_task1.py --output-dir "${REPO_PART3}/results/task1"

echo "=== Finished at $(date) ==="
