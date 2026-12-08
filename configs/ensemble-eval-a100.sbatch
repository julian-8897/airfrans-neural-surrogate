#!/bin/bash
#SBATCH --job-name=airfrans-ens-eval
#SBATCH --account=astro
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --no-requeue
set -euo pipefail

source configs/eureka2-scratch.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
mode="$1"
shift
case "$mode" in
    validate|heldout)
        python -m airfoil_surrogate.eval.ensemble "$mode" "$@" --out "$EXP_OUT/result"
        ;;
    *) exit 2 ;;
esac
