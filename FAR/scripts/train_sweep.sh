#!/usr/bin/env bash
# Train FAR on the local SWEEP-80 dataset (modeled after lerobot-nexarm's train.sh).
#
# Usage:
#   bash scripts/train_sweep.sh
#
# Env overrides:
#   GPU=0
#   BACKBONE=I-JEPA-H
#   DATASET_ROOT=/mnt/disk1/backup_user/25thanh.tk/sweep80_h264
#   OUT_DIR=outputs/far_sweep80
#   EPOCHS=10 BATCH_SIZE=16 GLOBAL_BATCH_SIZE=256 LR=3e-5 NUM_WORKERS=4
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

GPU="${GPU:-0}"
BACKBONE="${BACKBONE:-I-JEPA-H}"
if [ -z "${DATASET_ROOT:-}" ]; then
    if [ -f "/mnt/disk1/backup_user/25thanh.tk/sweep80_h264/meta/info.json" ]; then
        DATASET_ROOT="/mnt/disk1/backup_user/25thanh.tk/sweep80_h264"
    elif [ -f "/mnt/disk1/backup_user/25thanh.tk/sweep80/meta/info.json" ]; then
        DATASET_ROOT="/mnt/disk1/backup_user/25thanh.tk/sweep80"
    elif [ -f "$HOME/data/sweep20/meta/info.json" ]; then
        DATASET_ROOT="$HOME/data/sweep20"
    else
        DATASET_ROOT="$ROOT_DIR/datasets/sweep80_av1"
    fi
fi
OUT_DIR="${OUT_DIR:-$ROOT_DIR/outputs/far_sweep80_${BACKBONE}}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
LR="${LR:-3e-5}"
NUM_WORKERS="${NUM_WORKERS:-4}"
NORM_MODE="${NORM_MODE:-meanstd}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"

export PYTHONUNBUFFERED=1
if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: $PYTHON_BIN not found. Run: bash scripts/setup_sweep_bench.sh" >&2
    exit 1
fi
if [ ! -f "$DATASET_ROOT/meta/info.json" ]; then
    echo "ERROR: Dataset not found at $DATASET_ROOT (missing meta/info.json)." >&2
    exit 1
fi

echo "==> Training FAR ($BACKBONE) on $DATASET_ROOT -> $OUT_DIR (GPU=$GPU)"
mkdir -p "$(dirname "$OUT_DIR")"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" scripts/train_sweep.py \
    --backbone "$BACKBONE" \
    --data "$DATASET_ROOT" \
    --output "$OUT_DIR" \
    --norm-mode "$NORM_MODE" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --global-batch-size "$GLOBAL_BATCH_SIZE" \
    --lr "$LR" \
    --workers "$NUM_WORKERS" \
    "$@"
