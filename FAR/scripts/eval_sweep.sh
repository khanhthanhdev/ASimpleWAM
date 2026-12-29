#!/usr/bin/env bash
# Serve a FAR checkpoint on loopback and evaluate on SWEEP-Bench (`--policy far`).
#
# Single task:
#   CHECKPOINT=outputs/far_sweep_hex TASK=ConveyorHexSocket-v0 SPEED=0.25 NUM_EPISODES=20 \
#   bash scripts/eval_sweep.sh
#
# Multi-speed sweep:
#   MODE=sweep CHECKPOINT=outputs/far_sweep_hex \
#   FAMILIES="ConveyorHexSocket-v0 StaticHexSocket-v0" \
#   SPEEDS="0.10,0.20,0.25,0.30,0.40" NUM_EPISODES=20 OUT_DIR=results/far_sweep_hex \
#   bash scripts/eval_sweep.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${SWEEP_BENCH_DIR:-}" ]; then
    if [ -d "$ROOT_DIR/../../SWEEP-Bench/.git" ]; then
        SWEEP_BENCH_DIR="$(cd "$ROOT_DIR/../../SWEEP-Bench" && pwd)"
    else
        SWEEP_BENCH_DIR="$ROOT_DIR/third_party/SWEEP-Bench"
    fi
fi

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT=/path/to/checkpoint.pt or run_dir}"
MODE="${MODE:-single}" # single | sweep
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-$((10000 + (${SLURM_JOB_ID:-0} % 4000) * 10))}"
SERVER_GPU="${SERVER_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
EVAL_GPU="${EVAL_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"

TASK="${TASK:-ConveyorHexSocket-v0}"
SPEED="${SPEED:-0.25}"
SPEEDS="${SPEEDS:-0.10,0.20,0.25,0.30,0.40}"
NUM_EPISODES="${NUM_EPISODES:-20}"
SEED="${SEED:-1000}"
PLATFORM_STYLE="${PLATFORM_STYLE:-box}"
BACKGROUND_POOL="${BACKGROUND_POOL:-none}"
SCENE_STYLE="${SCENE_STYLE:-table}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/results/sweep_eval}"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
SERVER_LOG="${SERVER_LOG:-$OUT_DIR/server.log}"

if [ -n "${REPLAN_EVERY:-}" ]; then
    export FAR_REPLAN_EVERY="$REPLAN_EVERY"
fi

echo "==> Starting FAR SWEEP-Bench server on ws://${HOST}:${PORT} (GPU ${SERVER_GPU})..."
CUDA_VISIBLE_DEVICES="$SERVER_GPU" "$ROOT_DIR/.venv/bin/python" -m far.sweep_bench.serve \
    --checkpoint "$CHECKPOINT" \
    --host "$HOST" \
    --port "$PORT" \
    >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "==> Stopping FAR server (PID $SERVER_PID)..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

READY=0
for _ in $(seq 1 90); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "FAR server exited early! Log:" >&2
        cat "$SERVER_LOG" >&2
        exit 1
    fi
    if "$ROOT_DIR/.venv/bin/python" -c "import socket; s=socket.create_connection(('$HOST', $PORT), 1); s.close()" 2>/dev/null; then
        READY=1
        break
    fi
    sleep 1
done
if [ "$READY" != "1" ]; then
    echo "Timed out waiting for FAR server on ${HOST}:${PORT}! Log:" >&2
    cat "$SERVER_LOG" >&2
    exit 1
fi

SPEED_TOKEN=()
if grep -q "speed_conditioned=True" "$SERVER_LOG"; then
    SPEED_TOKEN=(--speed-token)
fi

cd "$SWEEP_BENCH_DIR"
if [ "$MODE" = "single" ]; then
    SINGLE_ARGS=(
        --task "$TASK" --policy far --host "$HOST" --port "$PORT" --randomize
        --platform-style "$PLATFORM_STYLE" --background-pool "$BACKGROUND_POOL"
        --num-episodes "$NUM_EPISODES" --seed "$SEED"
    )
    if [ "$BACKGROUND_POOL" = "none" ]; then
        SINGLE_ARGS+=(--scene-style "$SCENE_STYLE")
    fi
    if [[ "$TASK" == Static* ]]; then
        SINGLE_ARGS+=(--static)
    else
        SINGLE_ARGS+=(--speed-range "$SPEED" "$SPEED")
    fi
    CUDA_VISIBLE_DEVICES="$EVAL_GPU" .venv/bin/python scripts/eval.py "${SINGLE_ARGS[@]}" "${SPEED_TOKEN[@]}"
elif [ "$MODE" = "sweep" ]; then
    if [ -n "${FAMILIES:-}" ]; then
        # shellcheck disable=SC2206
        FAM_ARR=($FAMILIES)
    else
        mapfile -t FAM_ARR < <(.venv/bin/python -c "from sweep_bench.tasks.naming import TASK_NAMING; print('\n'.join(TASK_NAMING))")
    fi
    CUDA_VISIBLE_DEVICES="$EVAL_GPU" .venv/bin/python scripts/eval_band_sweep.py \
        --policy far --port "$PORT" --families "${FAM_ARR[@]}" --speeds "$SPEEDS" \
        --episodes "$NUM_EPISODES" --seed "$SEED" --platform-style "$PLATFORM_STYLE" \
        --background-pool "$BACKGROUND_POOL" --out "$OUT_DIR" "${SPEED_TOKEN[@]}"
else
    echo "Unknown MODE=$MODE (expected: single, sweep)" >&2
    exit 1
fi
