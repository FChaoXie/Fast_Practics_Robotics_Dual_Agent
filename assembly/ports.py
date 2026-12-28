"""Transport-independent arm and aligned RGB-D contracts. All units SI.

Pose names are target_T_source. An unknown calibration is never identity.
"""
from dataclasses import dataclass
from typing import Protocol
import numpy as np


@dataclass(frozen=True)
class GripperFeedback:
    mode: str
    stamp: float
    torque_nm: float | None = None
    angle_rad: float | None = None
    enabled: bool | None = None
    fault_bits: int | None = None


@dataclass(frozen=True)
class ArmState:
    q: np.ndarray
    dq: np.ndarray | None
    width: float | None
    base_T_tcp: np.ndarray | None
    stamp: float
    base_T_end: np.ndarray | None = None
    gripper: GripperFeedback | None = None
    status: dict | None = None
    dq_source: str | None = None


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    stamp: float
    operator_T_camera: np.ndarray | None
    synchronized: bool = True
    stamp_source: str = "exposure"

    def point(self, u: int, v: int):
        if self.operator_T_camera is None:
            raise ValueError("camera_extrinsics_unavailable")
        h, w = self.depth_m.shape
        if not (0 <= u < w and 0 <= v < h):
            raise ValueError("pixel outside image")
        z = self.depth_m[v, u]
        if not np.isfinite(z) or z <= 0:
            raise ValueError("no measured depth")
        p = np.linalg.solve(self.K, [u, v, 1]) * z
        return (self.operator_T_camera @ np.r_[p, 1])[:3]

    def project(self, xyz):
        if self.operator_T_camera is None:
            raise ValueError("camera_extrinsics_unavailable")
        p = np.linalg.solve(self.operator_T_camera, np.r_[xyz, 1])
        if p[2] <= 0:
            raise ValueError("point behind camera")
        uvz = self.K @ p[:3]
        return uvz[:2] / uvz[2]

    def rgbd(self):
        from dual_agent.vision_tools import RGBD
        return RGBD(self.rgb, self.depth_m, self.K)


class ArmFeedback(Protocol):
    """One coherent acquisition, keyed by logical role rather than bus name."""
    def read(self, roles: tuple[str, ...]) -> dict[str, ArmState]: ...


class CameraSource(Protocol):
    def capture(self) -> dict[str, Frame]: ...


class ReadableCell(CameraSource, Protocol):
    def state(self, arm: str) -> ArmState: ...
    def describe(self) -> dict: ...
    def close(self) -> None: ...


class Workcell(CameraSource, Protocol):
    """Direct controls for local baselines only. Not required of a session driver."""
    def state(self, arm: str) -> ArmState: ...
    def move_j(self, arm: str, q, speed: float = 0.4) -> ArmState: ...
    def move_l(self, arm: str, base_T_tcp, speed: float = 0.03) -> ArmState: ...
    def grip(self, arm: str, width: float) -> ArmState: ...
    def close(self) -> None: ...


class GuardedWorkcell(ReadableCell, Protocol):
    """Trajectory tokens belong to the driver. Only E may submit them."""
    def prepare(self, action, arm, target, speed, preview_only=True) -> dict: ...
    def commit(self, ticket: str) -> ArmState: ...
    def stop_motion(self) -> dict | None: ...
