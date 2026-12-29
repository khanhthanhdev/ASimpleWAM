#!/usr/bin/env bash
# Summarize all 80-task SWEEP-Bench eval logs after eval_sweep80_array.slurm completes.
#SBATCH --job-name=far-v2-summary80x13
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=outputs/slurm/%x_%j.out

set -euo pipefail
EVAL_DIR="${EVAL_DIR:?Set EVAL_DIR=/path/to/eval_results}"
.venv/bin/python scripts/summarize_sweep80.py --eval-dir "$EVAL_DIR"
