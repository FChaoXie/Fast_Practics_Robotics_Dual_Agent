#!/usr/bin/env bash
# Project-local installation only. No CAN interface or robot is opened.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
python_bin="${HARNESS_PYTHON:-/usr/bin/python3}"
destination="$root/.vendor/piper"
packages=("piper-sdk==0.6.2" "python-can==4.6.1")
pip_opts=(--only-binary=:all: --disable-pip-version-check --no-cache-dir)
source_opts=()
usage() {
    cat <<'HELP'
在项目根目录运行下列命令。可设置 HARNESS_PYTHON 指定解释器。
  bash tools/install_piper.sh                         联网安装到项目 .vendor/piper
  bash tools/install_piper.sh --check                 离线核对已安装版本、导入路径和接口，不打开 CAN
  bash tools/install_piper.sh --download ./wheels     用相同系统和 Python 版本下载依赖
  bash tools/install_piper.sh --offline ./wheels      从含全部依赖的目录离线安装
HELP
}
case "${1:-}" in
    --download)
        "$python_bin" -m pip download "${pip_opts[@]}" --dest "${2:?缺少 wheel 保存目录}" "${packages[@]}"
        exit 0 ;;
    --offline) source_opts=(--no-index --find-links "${2:?缺少 wheel 所在目录}") ;;
    --check) ;;
    -h|--help) usage; exit 0 ;;
    "") ;;
    *) usage >&2; exit 2 ;;
esac
if [[ "${1:-}" != --check ]]; then
    "$python_bin" -m pip install "${pip_opts[@]}" "${source_opts[@]}" --upgrade --target "$destination" "${packages[@]}"
fi
PYTHONPATH="$destination${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -B - "$destination" <<'PY'
import hashlib
from importlib.metadata import version
import inspect
from pathlib import Path
import sys
from zipfile import ZipFile

root = Path(sys.argv[1]).resolve()
for wheel, expected in {
    "piper_sdk-0.6.2-py3-none-any.whl": "d4aa1088fd6716f2f8c81a269dc5fb88b4c875a859e1c06e95bf2e9e8a6493c6",
    "python_can-4.6.1-py3-none-any.whl": "17f95255868a95108dcfcb90565a684dad32d5a3ebb35afd14f739e18c84ff6c",
}.items():
    path = root.parent / "wheels" / wheel
    if path.is_file():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"缓存文件 SHA-256 不符 {path}")
        with ZipFile(path) as archive:
            for entry in archive.namelist():
                if entry.endswith(".py") and archive.read(entry) != (root / entry).read_bytes():
                    raise SystemExit(f"已安装文件与 wheel 不符 {entry}")
        print("SHA-256 OK", wheel)

import can
import piper_sdk

api = getattr(piper_sdk, "C_PiperInterface_V2", None) or piper_sdk.C_PiperInterface
for name, module, expected in (("piper-sdk", piper_sdk, "0.6.2"), ("python-can", can, "4.6.1")):
    print(name, version(name), module.__file__)
    if version(name) != expected or not Path(module.__file__).resolve().is_relative_to(root):
        raise SystemExit(f"{name} 加载路径或版本与项目要求不一致")
for method in ("ConnectPort", "DisconnectPort", "GetArmJointMsgs", "GetArmHighSpdInfoMsgs",
               "GetArmEndPoseMsgs", "GetArmGripperMsgs", "EnableArm", "MotionCtrl_2",
               "JointCtrl", "EndPoseCtrl", "GripperCtrl", "EmergencyStop"):
    print(method, inspect.signature(getattr(api, method)))
PY
