#!/bin/bash
#SBATCH --job-name=airfrans-drag-diagnostic
#SBATCH --account=astro
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.log
set -euo pipefail

if [ "$#" -ne 5 ]; then
    echo 'Usage: original-a100-drag-diagnostic.sbatch TRAINING BASELINES FROZEN TRAIN_STAGE VALIDATION_STAGE' >&2
    exit 2
fi

source configs/eureka2-scratch.sh
export OMP_NUM_THREADS=2
python -m airfoil_surrogate.eval.drag_diagnostic "$@" \
    --out "$EXP_OUT/diagnostic" --device cuda
