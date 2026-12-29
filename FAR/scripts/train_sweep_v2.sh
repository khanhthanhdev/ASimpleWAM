#!/usr/bin/env bash
# Train KineFlow-FAR v2.1 (sweep_v2 + HighResDetailBranch + Centered BERT Prompts + GPU Aug + Fixed Speed Balance)
# Usage:
#   GPU=0,1 bash scripts/train_sweep_v2.sh
#   GPU=0 bash scripts/train_sweep_v2.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
BACKBONE="${BACKBONE:-I-JEPA-H}"
if [ -z "${DATASET_ROOT:-}" ]; then
    if [ -f "/mnt/disk1/backup_user/25thanh.tk/sweep80_h264/meta/info.json" ]; then
        DATASET_ROOT="/mnt/disk1/backup_user/25thanh.tk/sweep80_h264"
    elif [ -f "/mnt/disk1/backup_user/25thanh.tk/sweep80/meta/info.json" ]; then
        DATASET_ROOT="/mnt/disk1/backup_user/25thanh.tk/sweep80"
    elif [ -f "/mnt/users/25thanh.tk/datasets/sweep80_h264/meta/info.json" ]; then
        DATASET_ROOT="/mnt/users/25thanh.tk/datasets/sweep80_h264"
    elif [ -f "/mnt/users/25thanh.tk/datasets/sweep80_av1/meta/info.json" ]; then
        DATASET_ROOT="/mnt/users/25thanh.tk/datasets/sweep80_av1"
    else
        DATASET_ROOT="$ROOT_DIR/datasets/sweep80_av1"
    fi
fi

IFS=',' read -ra _GPU_LIST <<< "$GPU"
NUM_GPUS="${NUM_GPUS:-${#_GPU_LIST[@]}}"

OUT_DIR="${OUT_DIR:-$ROOT_DIR/outputs/far_sweep80_v21_${BACKBONE}}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
LR="${LR:-1e-4}"
WARMUP_STEPS="${WARMUP_STEPS:-500}"
REPLAN_STEPS="${REPLAN_STEPS:-4}"
HISTORY_FRAMES="${HISTORY_FRAMES:-2}"
HISTORY_STRIDE="${HISTORY_STRIDE:-4}"
FLOW_SAMPLES="${FLOW_SAMPLES:-4}"
ODE_STEPS="${ODE_STEPS:-8}"
AUG_SHIFT="${AUG_SHIFT:-6}"
AUG_JITTER="${AUG_JITTER:-0.15}"
TEXT_ENCODER="${TEXT_ENCODER:-google-bert/bert-base-uncased}"
SPEED_BALANCE_POWER="${SPEED_BALANCE_POWER:-0.0}"
NUM_WORKERS="${NUM_WORKERS:-3}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$ROOT_DIR/.venv/bin/torchrun}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: $PYTHON_BIN not found. Run: bash scripts/setup_sweep_bench.sh" >&2
    exit 1
fi
if [ ! -f "$DATASET_ROOT/meta/info.json" ]; then
    echo "ERROR: Dataset not found at $DATASET_ROOT (missing meta/info.json)." >&2
    exit 1
fi

TRAIN_ARGS=(
    --arch sweep_v2
    --backbone "$BACKBONE"
    --data "$DATASET_ROOT"
    --output "$OUT_DIR"
    --epochs "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --lr "$LR"
    --warmup-steps "$WARMUP_STEPS"
    --replan-steps "$REPLAN_STEPS"
    --history-frames "$HISTORY_FRAMES"
    --history-stride "$HISTORY_STRIDE"
    --flow-samples "$FLOW_SAMPLES"
    --ode-steps "$ODE_STEPS"
    --aug-shift "$AUG_SHIFT"
    --aug-jitter "$AUG_JITTER"
    --text-encoder "$TEXT_ENCODER"
    --balance-speed
    --speed-balance-power "$SPEED_BALANCE_POWER"
    --workers "$NUM_WORKERS"
)

echo "==> Training KineFlow-FAR v2.1 ($BACKBONE, ${NUM_GPUS}xGPU=$GPU, bs=${BATCH_SIZE}/gpu, gbs=${GLOBAL_BATCH_SIZE}, ep=${EPOCHS}) -> $OUT_DIR"
mkdir -p "$(dirname "$OUT_DIR")"

if [ "$NUM_GPUS" -gt 1 ]; then
    MASTER_PORT="${MASTER_PORT:-$((29500 + (${SLURM_JOB_ID:-$$} % 10000)))}"
    CUDA_VISIBLE_DEVICES="$GPU" "$TORCHRUN_BIN" \
        --standalone \
        --nnodes=1 \
        --nproc_per_node="$NUM_GPUS" \
        --master_port="$MASTER_PORT" \
        scripts/train_sweep.py "${TRAIN_ARGS[@]}" "$@"
else
    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" scripts/train_sweep.py "${TRAIN_ARGS[@]}" "$@"
fi
