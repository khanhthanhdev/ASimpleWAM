#!/usr/bin/env bash
# Train FAR on SWEEP-80 with one A5000 through train_sweep.sh. Submit from FAR/:
#   mkdir -p outputs/slurm && sbatch scripts/train_sweep.slurm
# Extra arguments go to train_sweep.py. To add the joint state and belt speed to a head trained without them:
#   OUT_DIR=$PWD/outputs/NEW EPOCHS=5 sbatch scripts/train_sweep.slurm --use-state --init OLD/epoch_0002/ema.pt
# Submit it again after the 3-day limit or a failure: it continues from the last finished epoch.
# The env overrides of train_sweep.sh (BACKBONE, OUT_DIR, EPOCHS, ...) also work here.
#SBATCH --job-name=far-sweep80
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --output=outputs/slurm/%x_%j.out

set -euo pipefail

BACKBONE="${BACKBONE:-I-JEPA-H}"
export BACKBONE OUT_DIR="${OUT_DIR:-$PWD/outputs/far_sweep80_${BACKBONE}}"
export GPU="$CUDA_VISIBLE_DEVICES" BATCH_SIZE="${BATCH_SIZE:-16}" NUM_WORKERS="${NUM_WORKERS:-4}"
echo "Job $SLURM_JOB_ID on $(hostname), GPU $GPU -> $OUT_DIR"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

resume=()
if [ -f "$OUT_DIR/resume.pt" ]; then
    resume=(--resume)
elif [ ! -d "$OUT_DIR/epoch_0001" ]; then
    # A run that died in its first epoch leaves only these, and train_sweep.py wants an empty directory.
    rm -f "$OUT_DIR/training_config.json" "$OUT_DIR/sweep_meta.json"
fi
bash scripts/train_sweep.sh "${resume[@]}" "$@"
