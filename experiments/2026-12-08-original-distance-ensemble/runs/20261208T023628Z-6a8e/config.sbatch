#!/bin/bash
#SBATCH --job-name=airfrans-ens-verify
#SBATCH --account=astro
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
set -euo pipefail

source configs/eureka2-scratch.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m airfoil_surrogate.eval.ensemble verify "$@" --out "$EXP_OUT/result"
