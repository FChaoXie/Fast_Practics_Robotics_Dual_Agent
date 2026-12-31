#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
robot_python="$HOME/anaconda3/envs/Robot_Agent/bin/python"
robot_packages="$PWD/.vendor/robot_agent"
if [[ -z "${HARNESS_PYTHON:-}" ]]; then
    if [[ -x "$robot_python" && -d "$robot_packages/numpy" ]]; then
        HARNESS_PYTHON="$robot_python"
    elif [[ -x "$HOME/miniconda3/envs/Robot_Agent/bin/python" ]]; then
        HARNESS_PYTHON="$HOME/miniconda3/envs/Robot_Agent/bin/python"
    elif [[ -x "$HOME/anaconda3/envs/lerobot/bin/python" ]]; then
        HARNESS_PYTHON="$HOME/anaconda3/envs/lerobot/bin/python"
    else
        HARNESS_PYTHON=/usr/bin/python3
    fi
fi
export HARNESS_PYTHON
if [[ "$HARNESS_PYTHON" -ef "$robot_python" && -d "$robot_packages/numpy" ]]; then
    # Keep this CPython 3.10 bundle separate from ROS and other Conda environments.
    export PYTHONNOUSERSITE=1
    export PYTHONPATH="$PWD:$PWD/.vendor/transformers:$robot_packages"
fi
export PYTHONPATH="$PWD/.vendor/piper:$PWD/.vendor/cameras${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == python ]]; then
    shift
    exec "$HARNESS_PYTHON" "$@"
fi
exec "$HARNESS_PYTHON" -m harness "$@"
