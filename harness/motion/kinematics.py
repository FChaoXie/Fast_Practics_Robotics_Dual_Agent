"""Offline, arm-specific FK and IK. Device I/O remains in the hardware adapter."""
from __future__ import annotations

import re

import numpy as np

from harness.perception import geometry


# Nominal joint ranges in device coordinates, piper-sdk 0.6.2 C_PiperParamManager.
_PIPER_LIMITS = ((-2.6179, 2.6179), (0., 3.14), (-2.967, 0.),
                 (-1.745, 1.745), (-1.22, 1.22), (-2.09439, 2.09439))


def firmware_model(version):
    """Official piper_ros URDF cutoff. Do not guess unknown version formats."""
    if not isinstance(version, str):
        return None
    match = re.fullmatch(r"(?:S-V)?(\d+)\.(\d+)[.-](\d+)", version)
    return int(tuple(map(int, match.groups())) >= (1, 6, 3)) if match else None


def piper_mdh(dh_is_offset):
    """PiPER link6 model in SDK order [a_(i-1), alpha_(i-1), d_i, theta0_i], SI."""
    if type(dh_is_offset) is not int or dh_is_offset not in (0, 1):
        raise ValueError("PiPER dh_is_offset must be the integer 0 or 1")
    j2, j3 = (-172.22, -102.78) if dh_is_offset else (-174.22, -100.78)
    return np.array([
        [0., 0., .123, 0.],
        [0., -np.pi/2, 0., np.deg2rad(j2)],
        [.28503, 0., 0., np.deg2rad(j3)],
        [-.02198, np.pi/2, .25075, 0.],
        [0., -np.pi/2, 0., 0.],
        [0., np.pi/2, .091, 0.],
    ])


def _joints(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Expected six finite PiPER joint values")
    return q


def _transform(value):
    T = np.asarray(value, dtype=float)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1], rtol=0, atol=1e-6)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), rtol=0, atol=1e-6)
            or np.linalg.det(T[:3, :3]) <= 0):
        raise ValueError("Expected a finite rigid 4x4 transform")
    return T


def link6_tcp(device, calibration):
    """Use the same tool mount as the adapter, including explicit overrides."""
    if "T_link6_tcp" in device:
        return _transform(device["T_link6_tcp"])
    key = device["id"]
    wrist = device.get("wrist_camera") or calibration["arms"][key]["wrist_camera"]
    frames = calibration["transforms_m"]
    return _transform(np.asarray(frames[f"T_{key}_link6_{wrist}"])
                      @ np.linalg.inv(frames[f"T_{key}_tcp_{wrist}"]))


def joint_offset(device, calibration):
    """Convert device angles to harness angles, once at the adapter boundary."""
    mode = device.get("joint_coordinates", "raw")
    if mode == "corrected":
        return np.zeros(6)
    if mode != "raw":
        raise ValueError("joint_coordinates must be raw or corrected")
    degrees = calibration.get("joint_offset_deg", {}).get(device["id"], [0.] * 6)
    return np.deg2rad(_joints(degrees))


def _model(cell, arm):
    inv = cell.inventory
    if not isinstance(arm, str) or not arm:
        raise ValueError("Select an arm by ID or alias")
    key = inv.choose("arm", arm)
    if key not in inv.candidates("arm"):
        raise LookupError(f"Not a configured arm: {arm}")
    device = inv.devices[key]
    model = device.get("kinematics", {})
    if not isinstance(model, dict) or model.get("model") != "piper" or device.get("dof") != 6:
        raise LookupError(f"No supported kinematic model configured for {key}")
    dh = piper_mdh(model.get("dh_is_offset"))
    mount = link6_tcp(device, cell.calibration)
    firmware = model.get("firmware", "")
    expected = firmware_model(firmware)
    if expected is not None and model["dh_is_offset"] != expected:
        raise ValueError(f"{key}: firmware {firmware} requires dh_is_offset={expected}")
    info = dict(arm=key, convention="modified", dh_is_offset=model["dh_is_offset"],
                firmware=firmware, calibration_version=cell.revision,
                joint_coordinates="corrected", gaps=[] if expected is not None else ["unknown_piper_firmware"])
    return device, dh, mount, info


def robot_fk(cell, arm, q_rad):
    """Predict link6 and TCP from calibrated joints such as get_joints.q_rad."""
    _, dh, mount, info = _model(cell, arm)
    q = _joints(q_rad)
    flange = geometry.solve_fk(dh, q, convention="modified")
    return dict(info, q_rad=q.tolist(), T_base_link6=flange, T_base_tcp=(np.asarray(flange) @ mount).tolist())


def robot_ik(cell, arm, T_base_tcp, seed_rad):
    """Fit a TCP pose in the selected arm's base, using calibrated joint coordinates."""
    device, dh, mount, info = _model(cell, arm)
    target = _transform(T_base_tcp)
    lower, upper = np.asarray(_PIPER_LIMITS).T + joint_offset(device, cell.calibration)
    seed = np.clip(_joints(seed_rad), lower, upper)
    fit = geometry.solve_ik(dh, target, seed, mount, convention="modified",
                            bounds_rad=(lower, upper))
    # Numerical convergence only. This is not a physical accuracy or path check.
    if fit["position_error_m"] > 1e-5 or fit["rotation_error_rad"] > 1e-4:
        info["gaps"].append("ik_residual_too_large")
    return dict(info, **fit)


def register(catalog):
    @catalog.register("robot_fk", context=True, requires=("kinematic_arm",))
    def fk(ctx, arm, q_rad):
        """PiPER FK, no I/O. Use get_joints.q_rad as-is. Returns T_base_link6 and T_base_tcp in metres. Check gaps."""
        return robot_fk(ctx.cell, arm, q_rad)

    @catalog.register("robot_ik", context=True, requires=("kinematic_arm",))
    def ik(ctx, arm, T_base_tcp, seed_rad):
        """PiPER IK, no I/O. Use base-to-TCP in metres and get_joints.q_rad seed. Returns calibrated radian candidate, residuals and gaps. No path check."""
        return robot_ik(ctx.cell, arm, T_base_tcp, seed_rad)
