"""Read-only composition of robot feedback, tool calibration and optional RGB-D.

The caller owns source lifetimes. No simulator, camera SDK or robot SDK imports.
"""
from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np

from .ports import ArmFeedback, ArmState, CameraSource


def _pose(value):
    if value is None:
        return None
    t = np.asarray(value, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(t[:3, :3]) < 0):
        raise ValueError("invalid_calibration_transform")
    return t.copy()


def _matrix(value):
    return None if value is None else value.tolist()


@dataclass(frozen=True)
class ArmSpec:
    model: str
    dof: int
    operator_T_base: np.ndarray | None = None
    end_T_tcp: np.ndarray | None = None


@dataclass(frozen=True)
class CameraSpec:
    """Fixed operator_T_camera for parent=None, otherwise end_T_camera."""
    parent: str | None
    mount: np.ndarray | None


class HardwareCell:
    """No write path. A feedback provider cannot confer motion authority."""

    def __init__(self, feedback: ArmFeedback, arms: Mapping[str, ArmSpec], *,
                 cameras: CameraSource | None = None,
                 mounts: Mapping[str, CameraSpec] | None = None):
        if "operator" not in arms or set(arms) - {"operator", "observer"}:
            raise ValueError("invalid_arm_roles")
        self._arms = {}
        for role, arm in arms.items():
            if type(arm.dof) is not int or arm.dof < 1:
                raise ValueError("invalid_joint_count")
            base = _pose(arm.operator_T_base)
            if role == "operator":
                if base is not None and not np.allclose(base, np.eye(4)):
                    raise ValueError("operator_base_is_reference")
                base = np.eye(4)
            self._arms[role] = replace(arm, operator_T_base=base, end_T_tcp=_pose(arm.end_T_tcp))
        self._mounts = {}
        for name, spec in (mounts or {}).items():
            if name in {role+"_"+suffix for role in arms for suffix in ("end","base","tcp")}:
                raise ValueError("ambiguous_camera_frame")
            if spec.parent is not None and spec.parent not in arms:
                raise ValueError("unknown_camera_parent")
            self._mounts[name] = replace(spec, mount=_pose(spec.mount))
        self._feedback = feedback
        self._cameras = cameras
        self._closed = False

    def _check(self):
        if self._closed:
            raise RuntimeError("hardware_session_closed")

    def describe(self):
        self._check()
        return dict(
            backend="hardware_feedback", read_only=True, reference_frame="operator_base",
            arms={role: dict(model=a.model, dof=a.dof, operator_T_base=_matrix(a.operator_T_base),
                             end_T_tcp=_matrix(a.end_T_tcp)) for role, a in self._arms.items()},
            cameras={name: spec.parent for name, spec in self._mounts.items()},
            mounts={name: _matrix(spec.mount) for name, spec in self._mounts.items()},
            wrist_mount_frame="end", capture_available=self._cameras is not None,
        )

    def states(self, roles=None) -> dict[str, ArmState]:
        self._check()
        roles = tuple(self._arms if roles is None else roles)
        if not roles or set(roles) - self._arms.keys():
            raise ValueError("unknown_arm")
        batch = self._feedback.read(roles)
        if set(batch) != set(roles):
            raise ValueError("incomplete_arm_feedback")
        result = {}
        for role in roles:
            arm, s = self._arms[role], batch[role]
            for v in (s.q,) if s.dq is None else (s.q, s.dq):
                if np.shape(v) != (arm.dof,) or not np.isfinite(v).all():
                    raise ValueError("invalid_joint_feedback")
            if not np.isfinite(s.stamp) or (s.width is not None and
                    (not np.isfinite(s.width) or s.width < 0)):
                raise ValueError("invalid_arm_feedback")
            if s.gripper:
                for value in (s.gripper.stamp, s.gripper.torque_nm, s.gripper.angle_rad):
                    if value is not None and not np.isfinite(value):
                        raise ValueError("invalid_gripper_feedback")
            end, tcp = _pose(s.base_T_end), _pose(s.base_T_tcp)
            if arm.end_T_tcp is not None and end is not None:
                derived = end @ arm.end_T_tcp
                if tcp is not None and not np.allclose(derived, tcp, atol=1e-6):
                    raise ValueError("inconsistent_tcp_feedback")
                tcp = derived
            result[role] = replace(s, q=np.array(s.q, float), stamp=float(s.stamp),
                                   dq=None if s.dq is None else np.array(s.dq, float),
                                   width=None if s.width is None else float(s.width),
                                   base_T_end=end, base_T_tcp=tcp)
        return result

    def state(self, arm):
        return self.states((arm,))[arm]

    def capture(self):
        self._check()
        if self._cameras is None:
            raise RuntimeError("camera_source_unavailable")
        frames = self._cameras.capture()
        if not frames or set(frames) - self._mounts.keys():
            raise ValueError("unregistered_camera")
        # A single exposure cannot belong to two camera names, even with calibrated mounts.
        if len({id(frame) for frame in frames.values()}) != len(frames):
            raise ValueError("inconsistent_camera_source")
        for name, frame in frames.items():
            spec = self._mounts[name]
            # Only the source knows the exposure pose. Never attach a later arm reading.
            if frame.operator_T_camera is not None:
                t = _pose(frame.operator_T_camera)
                if spec.mount is None or (spec.parent is None and not np.allclose(t, spec.mount)):
                    raise ValueError("inconsistent_camera_calibration")
                if spec.parent and self._arms[spec.parent].operator_T_base is None:
                    raise ValueError("base_calibration_unavailable")
        return frames

    def close(self):
        self._closed = True
