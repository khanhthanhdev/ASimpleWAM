#!/usr/bin/env bash
# High-throughput parallel 2-GPU SLURM job array evaluating ALL 80 SWEEP-Bench tasks x 13 speeds (1,040 cells).
#
# Key speed optimizations:
#   1. Dynamic async micro-batching in serve.py (`--max-batch 16 --batch-wait-ms 3.0`) + GPU uint8->bf16 preprocess
#      + hookless I-JEPA-H + native `exterior_history: [-4]`.
#   2. Persistent SAPIEN workers (`eval_sweep_worker.py`) — imports torch/sapien/mani_skill & resolves 185 backgrounds
#      ONCE per worker instead of 1,040 times (eliminates ~5+ hours of cold startup overhead).
#   3. Shared atomic lock-stealing manifest across ALL shards & GPUs — zero shard tail imbalance.
#
# Strictly respects user quota across both concurrent shards:
#   2 shards x (1 GPU, 4 CPUs, 24G RAM) = 2 GPUs, 8 CPUs, 48G RAM total (<= 2 GPU, 8 CPU, 50G RAM).
# Submit from FAR/:
#   CHECKPOINT=$PWD/outputs/far_sweep80_v21_I-JEPA-H/epoch_0010 \
#   EVAL_DIR=$PWD/outputs/eval_far_v21_epoch10_80x13 \
#   sbatch --dependency=afterok:8497 scripts/eval_sweep80_array.slurm
#
# Env overrides: CHECKPOINT, EVAL_DIR, SPEEDS, NUM_EPISODES, JOBS, MAX_BATCH, BATCH_WAIT_MS, COMPILE_SERVER
#SBATCH --job-name=far-v2-eval80x13
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-1
#SBATCH --requeue
#SBATCH --output=outputs/slurm/%x_%A_%a.out

set -euo pipefail

ROOT_DIR="$(pwd)"
SWEEP_BENCH_DIR="${SWEEP_BENCH_DIR:-$HOME/code/SWEEP-Bench}"
CHECKPOINT="${CHECKPOINT:-$ROOT_DIR/outputs/far_sweep80_v21_I-JEPA-H/epoch_0010}"
EVAL_DIR="${EVAL_DIR:-$ROOT_DIR/outputs/eval_far_v21_epoch10_80x13}"
# Anchor speeds (0.10, 0.25, 0.40) first across all 80 tasks, then the 10 intermediate speeds.
SPEEDS="${SPEEDS:-0.10 0.25 0.40 0.15 0.20 0.30 0.35 0.125 0.175 0.225 0.275 0.325 0.375}"
SHARD_ID="${SLURM_ARRAY_TASK_ID:-0}"
JOBS="${JOBS:-5}"
MAX_BATCH="${MAX_BATCH:-16}"
BATCH_WAIT_MS="${BATCH_WAIT_MS:-3.0}"
COMPILE_SERVER="${COMPILE_SERVER:-0}"

export NUM_EPISODES="${NUM_EPISODES:-20}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

mkdir -p "$EVAL_DIR"
EVAL_DIR="$(cd "$EVAL_DIR" && pwd)"
MANIFEST="$EVAL_DIR/manifest.json"
SERVER_LOG="$EVAL_DIR/server_shard_${SHARD_ID}.log"

# Pick a guaranteed free loopback port so multiple shards can safely share a node.
PORT="$("$ROOT_DIR/.venv/bin/python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"

echo "Job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}[shard ${SHARD_ID}] on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-?}, port $PORT, JOBS=$JOBS: $CHECKPOINT -> $EVAL_DIR"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true

if [ ! -e "$CHECKPOINT" ]; then
    echo "ERROR: Checkpoint not found: $CHECKPOINT" >&2
    exit 1
fi

# Atomically build the shared 1,040-cell manifest once so all shards dynamically steal from the same queue.
if [ ! -f "$MANIFEST" ]; then
    TMP_MANIFEST="$EVAL_DIR/.manifest.tmp.${SLURM_JOB_ID:-$$}"
    (
        cd "$SWEEP_BENCH_DIR"
        .venv/bin/python -c "
import json, pathlib, sys
from sweep_bench.tasks.naming import TASK_NAMING
eval_dir = pathlib.Path(sys.argv[1])
speeds = sys.argv[2].split()
items = []
for sp in speeds:
    for full_task in TASK_NAMING:
        short = full_task.removeprefix('Conveyor').removesuffix('-v0')
        items.append({
            'task_id': full_task,
            'speed': float(sp),
            'cell': f'{short}_{sp}',
            'log_path': str(eval_dir / f'{short}_{sp}.log'),
        })
pathlib.Path(sys.argv[3]).write_text(json.dumps(items, indent=2) + '\n', encoding='utf-8')
" "$EVAL_DIR" "$SPEEDS" "$TMP_MANIFEST"
    )
    mv -n "$TMP_MANIFEST" "$MANIFEST" 2>/dev/null || rm -f "$TMP_MANIFEST"
fi

SERVER_ARGS=(
    -m far.sweep_bench.serve
    --checkpoint "$CHECKPOINT"
    --port "$PORT"
    --max-batch "$MAX_BATCH"
    --batch-wait-ms "$BATCH_WAIT_MS"
)
if [ "$COMPILE_SERVER" = "1" ]; then
    SERVER_ARGS+=(--compile)
fi

"$ROOT_DIR/.venv/bin/python" "${SERVER_ARGS[@]}" >"$SERVER_LOG" 2>&1 &
SERVER=$!
WORKER_PIDS=()
cleanup() {
    for pid in "${WORKER_PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    kill "$SERVER" 2>/dev/null || true
}
trap cleanup EXIT

for _ in $(seq 1 120); do
    grep -q "server listening" "$SERVER_LOG" && break
    kill -0 "$SERVER" 2>/dev/null || break
    sleep 2
done
grep -q "server listening" "$SERVER_LOG" || { tail -40 "$SERVER_LOG" >&2; exit 1; }

SPEED_FLAG=()
if grep -q "speed_conditioned=True" "$SERVER_LOG"; then
    SPEED_FLAG=(--speed-token)
fi

cd "$SWEEP_BENCH_DIR"
for w in $(seq 0 $((JOBS - 1))); do
    .venv/bin/python "$ROOT_DIR/scripts/eval_sweep_worker.py" \
        --manifest "$MANIFEST" \
        --host 127.0.0.1 \
        --port "$PORT" \
        --num-episodes "$NUM_EPISODES" \
        --seed 1000 \
        --background-pool outputs/sweep/bg_rc_rcasa.json \
        --worker-label "s${SHARD_ID}w${w}" \
        "${SPEED_FLAG[@]}" &
    WORKER_PIDS+=($!)
done

FAIL=0
for pid in "${WORKER_PIDS[@]}"; do
    wait "$pid" || FAIL=1
done
if [ "$FAIL" != "0" ]; then
    echo "One or more workers reported cell failures on shard $SHARD_ID; re-submit to retry unfinished cells." >&2
    exit 1
fi
echo "Shard $SHARD_ID finished all remaining cells in shared manifest!"
