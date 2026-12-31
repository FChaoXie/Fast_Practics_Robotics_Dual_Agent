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
Requires Linux x86_64, glibc 2.28 or later, and CPython 3.10. Supply the absolute path to the target Python interpreter.
  bash tools/install_robot_agent.sh --python /path/to/Robot_Agent/bin/python [--offline [DIR]]
  bash tools/install_robot_agent.sh --python /path/to/Robot_Agent/bin/python --dry-run [--offline [DIR]]
  bash tools/install_robot_agent.sh --python /path/to/Robot_Agent/bin/python --check [--bundled]

Installation may change package versions in the selected Conda or venv environment. A fresh Robot_Agent environment is recommended.
--offline uses only local wheels and defaults to .vendor/wheels in this project.
--dry-run resolves dependencies for an empty environment and checks wheel hashes without installing packages.
--check verifies installed versions and imports key modules. Add --bundled to check project dependencies in .vendor.
This script does not install drivers, model weights or MDM source code. It does not open any hardware.
HELP
}
fail() { printf '%s\n' "$1" >&2; exit 2; }

while (( $# )); do
    case "$1" in
        --python)
            [[ -z "$python_bin" && -n "${2:-}" ]] || fail 'Specify --python once with the absolute interpreter path'
            python_bin="$2"
            shift 2 ;;
        --offline)
            offline="$root/.vendor/wheels"
            shift
            if (( $# )) && [[ "$1" != -* ]]; then
                [[ -n "$1" ]] || fail 'Provide a nonempty directory path for --offline'
                offline="$1"
                shift
            fi ;;
        --check|--dry-run)
            [[ "$mode" == install ]] || fail 'Choose either --check or --dry-run'
            mode="${1#--}"
            shift ;;
        --bundled) bundled=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; fail "Unknown argument $1" ;;
    esac
done
[[ "$python_bin" == /* && -f "$python_bin" && -x "$python_bin" ]] || fail 'Use --python with the absolute path to an executable Python interpreter'
[[ "$bundled" == false || "$mode" == check ]] || fail '--bundled requires --check'
[[ "$mode" != check || -z "$offline" ]] || fail 'Use --dry-run --offline to check local installation packages'

# -I excludes the active shell's PYTHONPATH, site overrides and ROS packages.
"$python_bin" -I -B - "$mode" <<'PY'
import platform
import sys
from pathlib import Path

if (sys.platform, platform.machine(), sys.implementation.name, sys.version_info[:2]) != (
        "linux", "x86_64", "cpython", (3, 10)):
    raise SystemExit("Linux x86_64 and CPython 3.10 are required")
if sys.argv[1] == "install" and sys.prefix == sys.base_prefix and not (Path(sys.prefix)/"conda-meta").is_dir():
    raise SystemExit("Use a separate Conda or venv environment")
print("Python", sys.version.split()[0], sys.executable)
PY

if [[ "$mode" != check ]]; then
    options=(--only-binary=:all: --require-hashes --no-user --no-cache-dir)
    if [[ -n "$offline" ]]; then
        [[ -d "$offline" ]] || fail "Wheel directory $offline not found"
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
            raise SystemExit(f"Missing project dependency directory {path}")
    sys.path[:0] = [str(path) for path in paths]
    print("Using project dependencies from", vendor)

pins = [line.split()[0].split("==") for line in requirements.read_text().splitlines()
        if line.strip() and not line.startswith("#")]
errors = []
for name, expected in pins:
    try:
        actual = version(name)
    except PackageNotFoundError:
        actual = "not installed"
    if actual != expected:
        errors.append(f"{name} requires {expected}, found {actual}")
if errors:
    raise SystemExit("\n".join(errors))

import can, cv2, mujoco, numpy, piper_sdk, pyorbbecsdk, pyrealsense2, scipy, torch, torchvision
from transformers import Sam3Model, Sam3Processor

print(f"Verified {len(pins)} package versions and imported the core modules")
PY
