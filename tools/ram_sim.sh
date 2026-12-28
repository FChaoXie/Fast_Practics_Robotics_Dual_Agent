#!/usr/bin/env bash
# Project-local paths are inherited by the simulator and its spawned workers.
set -euo pipefail
cd "${PROJECT:-$(dirname "$0")/..}"
: "${STORE:?Set STORE to the data and experiment directory}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TMPDIR="$STORE/cache/tmp" XDG_CACHE_HOME="$STORE/cache" PIP_CACHE_DIR="$STORE/cache/pip"
export PYTHONPATH="$PWD:$STORE/env/mcp:$STORE/env/mujoco-3.3.7"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=6
export MESA_SHADER_CACHE_DISABLE=true
if [[ -d "${ROBOT_PREFIX:-}/lib/bavo-osmesa" ]]; then
    export LD_LIBRARY_PATH="$ROBOT_PREFIX/lib/bavo-osmesa:$ROBOT_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
fi
mkdir -p "$TMPDIR" "$STORE/runs"
python_bin="${ROBOT_PREFIX:+$ROBOT_PREFIX/bin/}python"
case "${1:-}" in
    --mcp) shift; exec "$python_bin" -B -u -m robot_mcp "$@" ;;
    --live) shift; exec "$python_bin" -B -u -m tools.ram_live "$@" ;;
    *) exec "$python_bin" -B -u -m tools.ram_trial "$@" ;;
esac
