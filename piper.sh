#!/usr/bin/env bash
# Always use this checkout's hardware environment. No implicit motion permission.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -x .venv/bin/python ]]; then
    echo '缺少本地环境，请按 PIPER_BACKEND.md 安装 requirements-piper.txt' >&2
    exit 1
fi
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
exec "$PWD/.venv/bin/python" -E -s -u -m tools.run_piper_real "$@"
