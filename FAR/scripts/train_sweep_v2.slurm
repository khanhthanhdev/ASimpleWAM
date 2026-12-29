#!/usr/bin/env bash
# Train KineFlow-FAR v2.1 on SWEEP-80 using 2x A5000 DDP strictly within user quota (<= 2 GPU, 8 CPU, 50G RAM).
# Submit from FAR/:
#   mkdir -p outputs/slurm && sbatch scripts/train_sweep_v2.slurm
# Re-submit after time limit or failure: resumes automatically from resume.pt.
#SBATCH --job-name=far-sweep80-v21
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a5000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --output=outputs/slurm/%x_%j.out

set -euo pipefail

BACKBONE="${BACKBONE:-I-JEPA-H}"
export BACKBONE OUT_DIR="${OUT_DIR:-$PWD/outputs/far_sweep80_v21_${BACKBONE}}"
export GPU="$CUDA_VISIBLE_DEVICES"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export NUM_WORKERS="${NUM_WORKERS:-3}"
echo "Job $SLURM_JOB_ID on $(hostname), GPU $GPU -> $OUT_DIR"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

resume=()
if [ -f "$OUT_DIR/resume.pt" ]; then
    resume=(--resume)
elif [ ! -d "$OUT_DIR/epoch_0001" ]; then
    rm -f "$OUT_DIR/training_config.json" "$OUT_DIR/sweep_meta.json"
fi
bash scripts/train_sweep_v2.sh "${resume[@]}" "$@"
