#!/usr/bin/env bash
# Evaluate a FAR checkpoint on SWEEP-Bench as DEM's e0/e0n were: seed 1000, 20 episodes per cell, table platform,
# random backgrounds. One server feeds JOBS simulators on one GPU. Submit from FAR/; finished cells are skipped.
#   CHECKPOINT=outputs/far_sweep80_I-JEPA-H/epoch_0001 EVAL_DIR=outputs/eval_far_epoch1 \
#   TASKS="Reach FruitDrop" sbatch scripts/eval_sweep.slurm
# Env overrides: TASKS and SPEEDS (space-separated), JOBS, NUM_EPISODES, FAR_REPLAN_EVERY
#SBATCH --job-name=far-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x_%j.out

set -euo pipefail

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT=/path/to/epoch directory}"
EVAL_DIR="${EVAL_DIR:?Set EVAL_DIR=/path/to/results}"
TASKS="${TASKS:?Set TASKS, such as \"Reach FruitDrop\"}"
SPEEDS="${SPEEDS:-0.10 0.25 0.40}"
SPEED_TOKEN=
export NUM_EPISODES="${NUM_EPISODES:-20}" PORT=$((20000 + SLURM_JOB_ID % 10000))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

mkdir -p "$EVAL_DIR"
EVAL_DIR="$(cd "$EVAL_DIR" && pwd)"
export EVAL_DIR
echo "Job $SLURM_JOB_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES: $CHECKPOINT -> $EVAL_DIR"

.venv/bin/python -m far.sweep_bench.serve --checkpoint "$CHECKPOINT" --port "$PORT" >"$EVAL_DIR/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
    grep -q "server listening" "$EVAL_DIR/server.log" && break
    kill -0 "$SERVER" 2>/dev/null || break
    sleep 2
done
grep -q "server listening" "$EVAL_DIR/server.log" || { tail -30 "$EVAL_DIR/server.log" >&2; exit 1; }

# eval.py refuses to run when this disagrees with the checkpoint.
grep -q "speed_conditioned=True" "$EVAL_DIR/server.log" && SPEED_TOKEN=--speed-token
export SPEED_TOKEN

run_cell() {
    local log="$EVAL_DIR/$1_$2.log" rc=0
    grep -qs "exec=" "$log" && return 0
    timeout 3600 .venv/bin/python scripts/eval.py --policy far --port "$PORT" --randomize --seed 1000 \
        --num-episodes "$NUM_EPISODES" --background-pool outputs/sweep/bg_rc_rcasa.json \
        --task "Conveyor$1-v0" --speed-range "$2" "$2" $SPEED_TOKEN >"$log" 2>&1 || rc=$?
    echo "$(date -u +%H:%M:%S) $1 $2 exit $rc, $(grep -c '"success": true' "$log" || true) successes"
    grep -q "exec=" "$log"
}
export -f run_cell

cd "${SWEEP_BENCH_DIR:-$HOME/code/SWEEP-Bench}"
for task in $TASKS; do
    for speed in $SPEEDS; do
        echo "$task $speed"
    done
done | xargs -P "${JOBS:-3}" -L 1 bash -c 'run_cell "$1" "$2"' _ ||
    { echo "Some cells failed; submit again to rerun them" >&2; exit 1; }
