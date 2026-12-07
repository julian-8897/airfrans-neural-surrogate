#!/bin/bash
#SBATCH --job-name=airfrans-drag-ablation
#SBATCH --account=astro
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail

source configs/eureka2-scratch.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -m airfoil_surrogate.drag_ablation "$@" --out "$EXP_OUT/result"
