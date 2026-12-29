#!/usr/bin/env bash
# Download SWEEP-Bench dataset from Hugging Face OR collect a quick local single-task dataset.
#
# Modes:
#   MODE=collect  Local ConveyorHexSocket-v0 smoke dataset (4 speeds x 20 eps)
#   MODE=hf_av1   Compact SWEEP-80 AV1 dataset (thanhkt/sweep80_av1, ~8.6 GB, LeRobot v3.0)
#   MODE=hf       Full raw SWEEP-Bench parquet dataset (Damin3927/SWEEP-Bench, ~180 GB, LeRobot v2.1)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SWEEP_BENCH_DIR="${SWEEP_BENCH_DIR:-$ROOT_DIR/third_party/SWEEP-Bench}"
MODE="${MODE:-collect}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/datasets}"
export PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$DATA_DIR"

if [ "$MODE" = "hf_av1" ]; then
    HF_REPO_ID="${HF_REPO_ID:-thanhkt/sweep80_av1}"
    OUT_DIR="${OUT_DIR:-$DATA_DIR/sweep80_av1}"
    echo "==> Downloading $HF_REPO_ID into $OUT_DIR..."
    "$ROOT_DIR/.venv/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='$HF_REPO_ID', repo_type='dataset', local_dir='$OUT_DIR')
"
elif [ "$MODE" = "hf" ]; then
    HF_REPO_ID="${HF_REPO_ID:-Damin3927/SWEEP-Bench}"
    OUT_DIR="${OUT_DIR:-$DATA_DIR/SWEEP-Bench}"
    echo "==> Downloading $HF_REPO_ID into $OUT_DIR..."
    "$ROOT_DIR/.venv/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='$HF_REPO_ID', repo_type='dataset', local_dir='$OUT_DIR')
"
elif [ "$MODE" = "collect" ]; then
    TASK="${TASK:-ConveyorHexSocket-v0}"
    STATIC_TASK="${STATIC_TASK:-StaticHexSocket-v0}"
    NUM_EPISODES="${NUM_EPISODES:-20}"
    SPEEDS="${SPEEDS:-0.10 0.25 0.40 static}"
    OUT_PREFIX="${OUT_PREFIX:-$DATA_DIR/hex}"
    cd "$SWEEP_BENCH_DIR"
    for sp in $SPEEDS; do
        if [ "$sp" = "static" ]; then
            extra=(--static --task "$STATIC_TASK")
        else
            extra=(--task "$TASK" --speed-range "$sp" "$sp")
        fi
        echo "  -> Collecting speed=$sp into ${OUT_PREFIX}_${sp}"
        CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" .venv/bin/python scripts/collect.py \
            "${extra[@]}" \
            --scene-style table \
            --background-pool none \
            --platform-style box \
            --randomize \
            --num-episodes "$NUM_EPISODES" \
            --seed 0 \
            --repo-id "local/hex_${sp}" \
            --root "${OUT_PREFIX}_${sp}" \
            --overwrite
    done
else
    echo "Unknown MODE=$MODE (expected 'collect', 'hf_av1', or 'hf')" >&2
    exit 1
fi
