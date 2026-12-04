#!/bin/bash
#SBATCH --job-name=task1_smoke
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=60G
#SBATCH --time=00:25:00
#SBATCH --output=logs/smoke_%j.out

# Note on partitions & SBUs (Snellius):
# - gpu_a100: 1 GPU (40 GiB VRAM) + up to 18 cores + 120 GiB RAM = 128 SBU/h
#   (matches Task 1 A100 throughput benchmark; a ~5 min smoke test uses ~11 SBUs).
# - For cheaper debugging (64 SBU/h), you can switch to:
#     #SBATCH --partition=gpu_mig
#     #SBATCH --cpus-per-task=9
#     #SBATCH --mem=40G
# - Keeping --time <= 01:00:00 uses Snellius short-job nodes so jobs start sooner.

set -euo pipefail

# Software stack (SURF Snellius 2025)
module purge
module load 2025
module load Anaconda3/2025.06-1

# Environment
REPO_PART3="${HOME}/nlp1-student/part3"
cd "${REPO_PART3}"
mkdir -p logs results/task1
source activate nlp3

# Put large HuggingFace weights (~16 GB) on scratch-shared (8 TiB, 14 days,
# visible across all compute nodes) rather than $HOME (200 GiB quota).
export HF_HOME="/scratch-shared/${USER}/hf_cache"
mkdir -p "${HF_HOME}"
export TOKENIZERS_PARALLELISM=false

echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) ==="
echo "HF_HOME=${HF_HOME}"
nvidia-smi

# Run with -u for live unbuffered logging (watch with: tail -f logs/smoke_<JOBID>.out)
python -u task1_smoke_test.py --output-dir "${REPO_PART3}/results/task1"

echo "=== Finished at $(date) ==="
