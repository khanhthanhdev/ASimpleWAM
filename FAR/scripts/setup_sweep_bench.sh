#!/usr/bin/env bash
# Bootstrap FAR + SWEEP-Bench environment and register `--policy far`.
#
# Usage:
#   bash scripts/setup_sweep_bench.sh
#
# Optional env vars:
#   SWEEP_BENCH_DIR=/path/to/SWEEP-Bench  (default: ./third_party/SWEEP-Bench)
#   INSTALL_SIM_ASSETS=0                  (set 1 for full 80-task randomized rooms/objects)
#   SKIP_SWEEP_VENV=0                     (set 1 if SWEEP-Bench/.venv is already set up)
#   PYTHON_VERSION=3.10                   (FAR requires >=3.10)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${SWEEP_BENCH_DIR:-}" ]; then
    if [ -d "$ROOT_DIR/../../SWEEP-Bench/.git" ]; then
        SWEEP_BENCH_DIR="$(cd "$ROOT_DIR/../../SWEEP-Bench" && pwd)"
    else
        SWEEP_BENCH_DIR="$ROOT_DIR/third_party/SWEEP-Bench"
    fi
fi
INSTALL_SIM_ASSETS="${INSTALL_SIM_ASSETS:-0}"
SKIP_SWEEP_VENV="${SKIP_SWEEP_VENV:-0}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "==> [1/4] Checking uv..."
command -v uv >/dev/null 2>&1 || {
    echo "ERROR: uv not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
}

echo "==> [2/4] Setting up FAR Python environment (.venv)..."
cd "$ROOT_DIR"
if [ ! -d "$ROOT_DIR/.venv" ]; then
    uv venv --python "$PYTHON_VERSION" "$ROOT_DIR/.venv"
fi
uv pip install --python "$ROOT_DIR/.venv/bin/python" -e ".[video,train,sweep,test]"

echo "==> [3/4] Cloning/patching SWEEP-Bench..."
mkdir -p "$ROOT_DIR/third_party"
if [ ! -d "$SWEEP_BENCH_DIR/.git" ]; then
    git clone https://github.com/Damin3927/SWEEP-Bench.git "$SWEEP_BENCH_DIR"
else
    echo "SWEEP-Bench already present at $SWEEP_BENCH_DIR"
fi
if [ "$SKIP_SWEEP_VENV" != "1" ]; then
    (cd "$SWEEP_BENCH_DIR" && uv sync --extra data)
fi
"$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/scripts/patch_sweep_bench.py" --sweep-bench-dir "$SWEEP_BENCH_DIR"

echo "==> [4/4] Optional simulator assets..."
if [ "$INSTALL_SIM_ASSETS" = "1" ]; then
    (
        cd "$SWEEP_BENCH_DIR"
        .venv/bin/python -m mani_skill.utils.download_asset -y ReplicaCAD
        .venv/bin/python -m mani_skill.utils.download_asset -y AI2THOR
        .venv/bin/python -m mani_skill.utils.download_asset -y RoboCasa
        .venv/bin/python -m mani_skill.utils.download_asset -y ycb
        .venv/bin/python scripts/fetch_table_materials.py
        .venv/bin/python scripts/import_objects.py --source gso --limit 1100 --merge
        .venv/bin/python scripts/import_objects.py --source ycb --limit 100 --merge
        .venv/bin/python scripts/import_polyhaven.py --merge
        .venv/bin/python scripts/import_robocasa.py --merge
        .venv/bin/python scripts/split_merged_sets.py --apply
        .venv/bin/python scripts/reclassify_roles.py --apply
        .venv/bin/python scripts/rehull_collisions.py --ids-file data/rehull_convex_hull_ids.txt --apply
        .venv/bin/python scripts/merge_mesh_manifests.py --check-only
    )
else
    echo "Skipped heavy ManiSkill assets (INSTALL_SIM_ASSETS=0)."
    echo "For full 80-task randomized backgrounds, re-run with INSTALL_SIM_ASSETS=1."
fi

echo ""
echo "Setup complete!"
echo "  FAR env:      $ROOT_DIR/.venv"
echo "  SWEEP-Bench:  $SWEEP_BENCH_DIR"
echo "  Next: download backbone weights (python scripts/download_assets.py) and a dataset (scripts/download_sweep_dataset.sh)."
