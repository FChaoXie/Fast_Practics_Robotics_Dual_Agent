#!/usr/bin/env bash
# Check or install only the pinned Linux x86_64 CPython 3.10 camera bindings.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
python_bin="${HARNESS_PYTHON:-/usr/bin/python3}"
destination="$root/.vendor/cameras"
case "${1:---check}" in
    --check) ;;
    --offline)
        wheels="${2:-$root/.vendor/wheels}"
        "$python_bin" -m pip install --target "$destination" --no-index --no-deps \
            --upgrade --no-cache-dir --disable-pip-version-check --only-binary=:all: \
            --find-links "$wheels" --require-hashes -r /dev/stdin <<'WHEELS'
pyrealsense2==2.59.2.11152 --hash=sha256:f7cb9a43475749558509cb422660f1351997358d8e390bfd3f6b9a3c153b0268
pyorbbecsdk2==2.1.4 --hash=sha256:efab8746cbd8d6f0bfd0d4ae63819db0717ca1b3f69a6fb9068ca1f26f281da0
WHEELS
        ;;
    *) echo "Usage: bash tools/install_cameras.sh --check | --offline [wheel-directory]" >&2; exit 2 ;;
esac
PYTHONPATH="$destination${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -B - "$destination" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
import pyrealsense2 as rs
import pyorbbecsdk as ob

root = Path(sys.argv[1]).resolve()
for pkg, module, expected in (("pyrealsense2", rs, "2.59.2.11152"), ("pyorbbecsdk2", ob, "2.1.4")):
    print(pkg, version(pkg), module.__file__)
    if version(pkg) != expected or not Path(module.__file__).resolve().is_relative_to(root):
        raise SystemExit(f"Unexpected import path or version for {pkg}")

# Check class descriptors and enum attributes only. Never construct a camera or pipeline.
for module, required in ((rs, """
    config.enable_device config.enable_stream stream.color stream.depth format.rgb8 format.z16
    align.process pipeline.start pipeline.wait_for_frames pipeline.stop
    composite_frame.get_color_frame composite_frame.get_depth_frame
    video_frame.get_data depth_frame.get_data depth_frame.get_units
"""), (ob, """
    Context.query_devices DeviceList.get_device_by_serial_number Pipeline.get_stream_profile_list
    OBSensorType.COLOR_SENSOR OBSensorType.DEPTH_SENSOR StreamProfileList.get_video_stream_profile
    StreamProfileList.get_default_video_stream_profile OBFormat.RGB OBFormat.BGR OBFormat.MJPG
    OBFormat.YUYV Config.enable_stream Config.set_frame_aggregate_output_mode
    OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE OBStreamType.COLOR_STREAM
    Pipeline.start Pipeline.wait_for_frames Pipeline.stop AlignFilter.process Frame.as_frame_set
    FrameSet.get_color_frame FrameSet.get_depth_frame ColorFrame.get_data ColorFrame.get_width
    ColorFrame.get_height DepthFrame.get_data DepthFrame.get_height DepthFrame.get_width
    DepthFrame.get_depth_scale
""")):
    for path in required.split():
        owner, attr = path.split(".")
        if not hasattr(getattr(module, owner, None), attr):
            raise SystemExit(f"{module.__name__} does not provide {path}")
    print(module.__name__, len(required.split()), "API attributes OK")
PY
