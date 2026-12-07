#!/bin/bash
#SBATCH --job-name=airfrans-drag-eval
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
mode="$1"
shift
case "$mode" in
    validation)
        python -m airfoil_surrogate.eval.drag_ablation "$@" --out "$EXP_OUT/result"
        python -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["winner"] else 4)' "$EXP_OUT/result/decision.json"
        ;;
    heldout)
        python -m airfoil_surrogate.eval.drag_heldout evaluate "$@" --out "$EXP_OUT/result"
        python -m airfoil_surrogate.eval.drag_heldout verify "$@" --out "$EXP_OUT/result"
        ;;
    *) exit 2 ;;
esac
