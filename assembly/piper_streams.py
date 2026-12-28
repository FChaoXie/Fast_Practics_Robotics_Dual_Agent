"""Local PiPER RGB-D readers. SDKs are imported only when cameras are requested.

Adapted from Fast-RUA streams (RobotEra Team, 2026, Apache-2.0).
Uses this station's serial bindings and a fixed validated profile.
"""
from contextlib import ExitStack, contextmanager
from functools import partial
import sys

import numpy as np

from .piper_calibration import SERIALS

SIZE = (640, 480)
FPS = 15


def _read_gemini(pipe):
    frames = pipe.wait_for_frames(2000)
    if not frames:
        raise TimeoutError("gemini_timeout")
    color, depth = frames.get_color_frame(), frames.get_depth_frame()
    if not color or not depth:
        raise RuntimeError("gemini_incomplete_pair")
    w, h = SIZE
    return (np.frombuffer(color.get_data(), np.uint8).reshape(h, w, 3).copy(),
            np.frombuffer(depth.get_data(), np.uint16).reshape(h, w).copy(),
            depth.get_depth_scale() / 1000, (color.get_index(), depth.get_index()))


def _read_realsense(pipe):
    frames = pipe.wait_for_frames(3000)
    color, depth = frames.get_color_frame(), frames.get_depth_frame()
    if not color or not depth:
        raise RuntimeError("realsense_incomplete_pair")
    return (np.asanyarray(color.get_data()).copy(), np.asanyarray(depth.get_data()).copy(),
            depth.get_units(), (color.get_frame_number(), depth.get_frame_number()))


class Streams:
    def __init__(self, readers):
        if set(readers) != set(SERIALS):
            raise ValueError("unexpected_camera_set")
        self.readers = readers
        self.last = {}

    def read(self):
        batch = {}
        for name, reader in self.readers.items():
            previous = self.last.get(name)
            for _ in range(8):
                bgr, depth, unit, seq = reader()
                if previous is None or (seq[0] > previous[0] and seq[1] > previous[1]):
                    break
            else:
                raise RuntimeError(f"{name}: repeated_camera_frame")
            self.last[name] = seq
            batch[name] = bgr, depth, unit
        return batch


@contextmanager
def open_streams():
    import pyorbbecsdk as ob
    import pyrealsense2 as rs

    with ExitStack() as stack:
        readers = {}
        ob.Context.set_logger_level(ob.OBLogLevel.ERROR)
        context = ob.Context()
        devices = context.query_devices()
        for name in ("left_wrist", "right_wrist"):
            device = devices.get_device_by_serial_number(SERIALS[name])
            info = device.get_device_info()
            if info.get_serial_number() != SERIALS[name]:
                raise RuntimeError(f"{name}: camera_serial_mismatch")
            print(info.get_name(), SERIALS[name], info.get_firmware_version(), file=sys.stderr)
            pipe, cfg = ob.Pipeline(device), ob.Config()
            for sensor, fmt in ((ob.OBSensorType.COLOR_SENSOR, ob.OBFormat.BGR),
                                (ob.OBSensorType.DEPTH_SENSOR, ob.OBFormat.Y16)):
                profiles = pipe.get_stream_profile_list(sensor)
                cfg.enable_stream(profiles.get_video_stream_profile(*SIZE, fmt, FPS))
            cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
            pipe.start(cfg)
            stack.callback(pipe.stop)
            readers[name] = partial(_read_gemini, pipe)

        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(SERIALS["main"])
        cfg.enable_stream(rs.stream.color, *SIZE, rs.format.bgr8, FPS)
        cfg.enable_stream(rs.stream.depth, *SIZE, rs.format.z16, FPS)
        profile = pipe.start(cfg)
        stack.callback(pipe.stop)
        device = profile.get_device()
        if device.get_info(rs.camera_info.serial_number) != SERIALS["main"]:
            raise RuntimeError("main: camera_serial_mismatch")
        print(device.get_info(rs.camera_info.name), SERIALS["main"],
              device.get_info(rs.camera_info.firmware_version), file=sys.stderr)
        readers["main"] = partial(_read_realsense, pipe)
        streams = Streams(readers)
        for _ in range(6):
            streams.read()
        yield streams
