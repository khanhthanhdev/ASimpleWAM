#!/usr/bin/env bash
# Launch KineFlow-FAR v3 (Clean Native-Video V-JEPA 2 + Compact Kinematic Flow) on SWEEP-Bench.
# Default backbone: V-JEPA2-L (304M, 2.1x lighter & faster). Override with BACKBONE=V-JEPA2-H or I-JEPA-H.
set -euo pipefail

FAR_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$FAR_ROOT/.venv/bin/python"
TORCHRUN="$FAR_ROOT/.venv/bin/torchrun"
BACKBONE="${BACKBONE:-V-JEPA2-L}"
EPOCHS="${EPOCHS:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
DROPOUT="${DROPOUT:-0.05}"
AUG_SHIFT="${AUG_SHIFT:-0}"
AUG_JITTER="${AUG_JITTER:-0.08}"
TEXT_ENCODER="${TEXT_ENCODER:-google-bert/bert-base-uncased}"
WORKERS="${WORKERS:-3}"
NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
NUM_GPUS="${NUM_GPUS:-1}"
if (( NUM_GPUS < 1 )); then NUM_GPUS=1; fi
if (( NUM_GPUS > 2 )); then NUM_GPUS=2; fi

if [[ -z "${DATA:-}" ]]; then
  for cand in "/mnt/users/$USER/datasets/sweep80_av1" "/mnt/disk1/datasets/sweep80_av1"; do
    if [[ -f "$cand/meta/info.json" ]]; then
      DATA="$cand"
      break
    fi
  done
fi
if [[ -z "${DATA:-}" || ! -f "$DATA/meta/info.json" ]]; then
  echo "ERROR: SWEEP-80 dataset not found. Set DATA=/path/to/sweep80_av1" >&2
  exit 1
fi

ENCODER_DIR="$FAR_ROOT/assets/encoders/$BACKBONE"
if [[ ! -d "$ENCODER_DIR" ]]; then
  echo "ERROR: Frozen encoder missing at $ENCODER_DIR." >&2
  echo "Run: $PYTHON $FAR_ROOT/scripts/download_vjepa2.py --backbone $BACKBONE" >&2
  exit 1
fi

OUTPUT="${OUTPUT:-$FAR_ROOT/outputs/far_sweep80_v3_${BACKBONE}}"
RESUME_FLAG=()
if [[ "${RESUME:-0}" == "1" || -f "$OUTPUT/resume.pt" ]]; then
  RESUME_FLAG=(--resume)
fi
SPEED_FLAGS=(--speed-loss-weight "${SPEED_LOSS_WEIGHT:-0.5}")
if [[ "${ORACLE_SPEED:-0}" == "1" ]]; then
  SPEED_FLAGS=(--oracle-speed --speed-loss-weight "${SPEED_LOSS_WEIGHT:-0.5}")
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

CMD=(
  "$FAR_ROOT/scripts/train_sweep.py"
  --arch sweep_v3
  --backbone "$BACKBONE"
  --data "$DATA"
  --output "$OUTPUT"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --global-batch-size "$GLOBAL_BATCH_SIZE"
  --lr "$LR"
  --weight-decay "$WEIGHT_DECAY"
  --dropout "$DROPOUT"
  --aug-shift "$AUG_SHIFT"
  --aug-jitter "$AUG_JITTER"
  --text-encoder "$TEXT_ENCODER"
  --balance-speed
  --speed-balance-power 0.0
  --history-frames 2
  --history-stride 4
  --replan-steps 4
  --flow-samples 4
  --ode-steps 8
  --vel-loss-weight 0.2
  --workers "$WORKERS"
  "${SPEED_FLAGS[@]}"
  "${RESUME_FLAG[@]}"
)

if (( NUM_GPUS > 1 )); then
  exec "$TORCHRUN" --standalone --nnodes=1 --nproc_per_node="$NUM_GPUS" "${CMD[@]}" "$@"
else
  exec "$PYTHON" "${CMD[@]}" "$@"
fi
