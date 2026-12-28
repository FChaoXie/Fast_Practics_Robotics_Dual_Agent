"""PiPER camera adapter. Runtime RGB-D profiles are separate from hand-eye calibration."""
from contextlib import contextmanager
import time

import numpy as np

from dual_agent.rgbd_registration import RGBDRegistration
from .piper_calibration import PiperCalibration, ROOT, SERIALS, _read
from .piper_streams import SIZE, open_streams
from .ports import Frame

SENSORS = {"main": "D435i", "left_wrist": "wrist_A", "right_wrist": "wrist_B"}


def camera_models(root=ROOT):
    """Build each camera's maps once, without importing SDKs or opening devices."""
    data = _read(root / "camera_intrinsics.json")
    head = _read(root / "head_calibration.json")
    if data["camera_serials"] != {sensor: SERIALS[name] for name, sensor in SENSORS.items()}:
        raise ValueError("camera_calibration_serial_mismatch")
    if data["units"] != "mm" or tuple(data["size"]) != SIZE:
        raise ValueError("camera_profile_mismatch")
    if (head["serial"] != SERIALS["main"] or head["passed"] is not True
            or tuple(head["runtime"]["size"]) != SIZE):
        raise ValueError("head_calibration_mismatch")
    models = {}
    for name, sensor in SENSORS.items():
        intr = data["intrinsics"][sensor]
        d = intr["depth"]
        # The selected depth streams already have rectified pixels.
        coeffs = d["coeffs"] if name == "main" else list(d["distortion"].values())
        if not coeffs or np.any(np.asarray(coeffs, dtype=float) != 0):
            raise ValueError(f"{name}: unrectified_depth")
        kd = [[d["fx"], 0, d["cx"]], [0, d["fy"], d["cy"]], [0, 0, 1]]
        k = head["runtime"]["K_color"] if name == "main" else intr["K_color"]
        distortion = (head if name == "main" else intr)["D_color_opencv"]
        t = np.array(data["transforms"][f"T_{sensor}_color_from_{sensor}_depth"], float)
        if t.shape != (4, 4):
            raise ValueError("invalid_depth_to_color")
        t[:3, 3] /= 1000
        models[name] = RGBDRegistration(SIZE, k, distortion, kd, t, intr["depth_unit_m"])
    return models


class PiperCameras:
    """Unsynchronized RGB-D streams. Host receipt time is not a wrist exposure pose."""

    def __init__(self, stream, models, calibration):
        self.stream = stream
        self.models = models
        self.calibration = calibration

    def capture(self):
        for _ in range(4):
            raw = self.stream.read()
        received = time.monotonic()
        if set(raw) != set(SERIALS):
            raise RuntimeError("unexpected_camera_set")
        result = {}
        for name, model in self.models.items():
            image, depth = model.rectify(*raw[name])
            pose = self.calibration.operator_T_camera("main") if name == "main" else None
            result[name] = Frame(image, depth, model.K.copy(), received, pose, synchronized=False,
                                 stamp_source="host_batch_received")
        return result


@contextmanager
def open_cameras(*, calibration=None):
    models = camera_models()
    cal = calibration if calibration is not None else PiperCalibration()
    with open_streams() as streams:
        yield PiperCameras(streams, models, cal)
