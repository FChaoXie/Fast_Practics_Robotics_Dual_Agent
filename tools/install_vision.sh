#!/usr/bin/env bash
# Install isolated inference dependencies only. The checkpoints are separate.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
venv="$root/.vendor/vision"
python_bin="${HARNESS_PYTHON:-/usr/bin/python3}"
mkdir -p "$root/.vendor"
# Distribution Python may omit ensurepip. Bootstrap only the project environment.
"$python_bin" -m venv --copies --without-pip "$venv"
site="$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
"$python_bin" -m pip install --upgrade --target "$site" pip
"$venv/bin/python" -m pip install --only-binary=:all: \
    'torch==2.6.0' 'torchvision==0.21.0' 'xformers==0.0.29.post2' \
    'transformers==5.3.0' einops timm pillow numpy scipy opencv-python-headless mujoco
printf 'export HARNESS_PYTHON=%q\n' "$venv/bin/python"
