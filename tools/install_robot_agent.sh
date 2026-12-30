#!/usr/bin/env bash
# Install the exact runtime into a named interpreter, independently of the shell's active environment.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
requirements="$root/tools/robot_agent_requirements.txt"
python_bin=""
mode=install
offline=""
bundled=false

usage() {
    cat <<'HELP'
适用于 Linux x86_64、glibc 2.28 或更高版本、CPython 3.10。请指定目标环境中 Python 的绝对路径。
  bash tools/install_robot_agent.sh --python /path/to/Robot_Agent/bin/python [--offline [目录]]
  bash tools/install_robot_agent.sh --python /path/to/Robot_Agent/bin/python --dry-run [--offline [目录]]
  bash tools/install_robot_agent.sh --python /path/to/Robot_Agent/bin/python --check [--bundled]

默认安装到指定的 Conda 或 venv 环境，可能更改其中已有包的版本。建议使用新建的 Robot_Agent 环境。
--offline 只用本地 wheel，默认读取项目的 .vendor/wheels。
--dry-run 按空环境核对依赖解析和 wheel 哈希，不安装。
--check 只核对已安装的包版本及关键模块导入。加 --bundled 时检查本项目的 .vendor 依赖。
此脚本不安装系统驱动、模型权重或 MDM 源码，不打开硬件。
HELP
}
fail() { printf '%s\n' "$1" >&2; exit 2; }

while (( $# )); do
    case "$1" in
        --python)
            [[ -z "$python_bin" && -n "${2:-}" ]] || fail '请仅指定一次 --python 并提供解释器绝对路径'
            python_bin="$2"
            shift 2 ;;
        --offline)
            offline="$root/.vendor/wheels"
            shift
            if (( $# )) && [[ "$1" != -* ]]; then
                [[ -n "$1" ]] || fail '--offline 的目录不能为空'
                offline="$1"
                shift
            fi ;;
        --check|--dry-run)
            [[ "$mode" == install ]] || fail '请只选择 --check 或 --dry-run 中的一项'
            mode="${1#--}"
            shift ;;
        --bundled) bundled=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; fail "未知参数 $1" ;;
    esac
done
[[ "$python_bin" == /* && -f "$python_bin" && -x "$python_bin" ]] || fail '必须用 --python 指定可执行的 Python 绝对路径'
[[ "$bundled" == false || "$mode" == check ]] || fail '--bundled 只用于 --check'
[[ "$mode" != check || -z "$offline" ]] || fail '检查离线安装包请使用 --dry-run --offline'

# -I excludes the active shell's PYTHONPATH, site overrides and ROS packages.
"$python_bin" -I -B - "$mode" <<'PY'
import platform
import sys
from pathlib import Path

if (sys.platform, platform.machine(), sys.implementation.name, sys.version_info[:2]) != (
        "linux", "x86_64", "cpython", (3, 10)):
    raise SystemExit("需要 Linux x86_64 和 CPython 3.10")
if sys.argv[1] == "install" and sys.prefix == sys.base_prefix and not (Path(sys.prefix)/"conda-meta").is_dir():
    raise SystemExit("请选用独立的 Conda 或 venv 环境")
print("Python", sys.version.split()[0], sys.executable)
PY

if [[ "$mode" != check ]]; then
    options=(--only-binary=:all: --require-hashes --no-user --no-cache-dir)
    if [[ -n "$offline" ]]; then
        [[ -d "$offline" ]] || fail "找不到 wheel 目录 $offline"
        options+=(--no-index --find-links "$(cd -- "$offline" && pwd)")
    else
        options+=(--index-url https://pypi.org/simple)
    fi
    if [[ "$mode" == dry-run ]]; then
        options+=(--dry-run --ignore-installed)
    fi
    PIP_CONFIG_FILE=/dev/null "$python_bin" -I -B -m pip --isolated --disable-pip-version-check \
        install "${options[@]}" -r "$requirements"
    if [[ "$mode" == dry-run ]]; then
        exit 0
    fi
fi

HF_HUB_OFFLINE=1 "$python_bin" -I -B - "$requirements" "$bundled" <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

requirements = Path(sys.argv[1])
if sys.argv[2] == "true":
    vendor = requirements.parents[1] / ".vendor"
    paths = [vendor / name for name in ("piper", "cameras", "transformers", "robot_agent")]
    for path in paths:
        if not path.is_dir():
            raise SystemExit(f"缺少项目依赖目录 {path}")
    sys.path[:0] = [str(path) for path in paths]
    print("使用项目依赖", vendor)

pins = [line.split()[0].split("==") for line in requirements.read_text().splitlines()
        if line.strip() and not line.startswith("#")]
errors = []
for name, expected in pins:
    try:
        actual = version(name)
    except PackageNotFoundError:
        actual = "未安装"
    if actual != expected:
        errors.append(f"{name} 需要 {expected}，当前 {actual}")
if errors:
    raise SystemExit("\n".join(errors))

import can, cv2, mujoco, numpy, piper_sdk, pyorbbecsdk, pyrealsense2, scipy, torch, torchvision
from transformers import Sam3Model, Sam3Processor

print(f"已核对 {len(pins)} 个包版本，核心模块导入成功")
PY
