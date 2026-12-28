#!/usr/bin/env bash
# Launch the real dual-PiPER task. All motion authorization stays in the host.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# != 0 )); then
    printf '%s\n' '用法：./start_ram.sh' >&2
    exit 2
fi
exec "$PWD/piper.sh" \
    --cameras --allow-motion --brief "将内存条插入对应插槽并核验结果"
