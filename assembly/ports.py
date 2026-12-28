"""Transport-independent arm and aligned RGB-D contracts. All units SI."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np


@dataclass(frozen=True)
class ArmState:
    q: np.ndarray
    dq: np.ndarray
    width: float
    base_T_tcp: np.ndarray
    stamp: float


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth_m: np.ndarray
    K: np.ndarray
    stamp: float
    operator_T_camera: np.ndarray

    def point(self, u: int, v: int):
        h, w = self.depth_m.shape
        if not (0 <= u < w and 0 <= v < h):
            raise ValueError("pixel outside image")
        z = self.depth_m[v, u]
        if not np.isfinite(z) or z <= 0:
            raise ValueError("no measured depth")
        p = np.linalg.solve(self.K, [u, v, 1]) * z
        return (self.operator_T_camera @ np.r_[p, 1])[:3]

    def project(self, xyz):
        p = np.linalg.solve(self.operator_T_camera, np.r_[xyz, 1])
        if p[2] <= 0:
            raise ValueError("point behind camera")
        uvz = self.K @ p[:3]
        return uvz[:2] / uvz[2]

    def rgbd(self):
        from dual_agent.vision_tools import RGBD
        return RGBD(self.rgb, self.depth_m, self.K)


class Workcell(Protocol):
    def state(self, arm: str) -> ArmState: ...
    def capture(self) -> dict[str, Frame]: ...
    def move_j(self, arm: str, q, speed: float = 0.4) -> ArmState: ...
    def move_l(self, arm: str, base_T_tcp, speed: float = 0.03) -> ArmState: ...
    def grip(self, arm: str, width: float) -> ArmState: ...
    def close(self) -> None: ...


class GuardedWorkcell(Workcell, Protocol):
    """Trajectory tokens belong to the driver. Only E may submit them."""
    def describe(self) -> dict: ...
    def prepare(self, action, arm, target, speed, preview_only=True) -> dict: ...
    def commit(self, ticket: str) -> ArmState: ...
    def stop_motion(self) -> None: ...
