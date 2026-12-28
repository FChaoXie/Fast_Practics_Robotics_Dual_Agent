"""Domain contracts. The sample uses discrete, dimensionless virtual view slots."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np

@dataclass(frozen=True)
class Snapshot:
    station: str
    epoch: int
    scene: int
    calibration: int
    state_version: int
    slot: int
    healthy: bool = True
    occupied: bool = False
    permit: bool = False
    extended: bool = False

@dataclass(frozen=True)
class Frame:
    source: Snapshot
    seq: int
    captured: float
    rgb: np.ndarray
    depth_m: np.ndarray
    # rectified image, camera coordinates, simulated focal lengths and principal point
    intrinsics: tuple[float, float, float, float]

@dataclass(frozen=True)
class Ticket:
    origin: Snapshot
    destination: int
    expires: float
    approved: bool
    motion: str = "view"

@dataclass(frozen=True)
class ForceSample:
    source: Snapshot
    captured: float
    normal: float
    lateral: float

@dataclass(frozen=True)
class Receipt:
    action: str
    outcome: str  # completed / not_sent / unknown
    station: str
    epoch: int

class Camera(Protocol):
    def capture(self) -> Frame: ...

class ViewStation(Protocol):
    capabilities: frozenset[str]
    def snapshot(self) -> Snapshot: ...
    def candidate_view(self, origin: Snapshot, xyz_camera_m: tuple[float,float,float]) -> int | None: ...
    def candidate_bearing(self, origin: Snapshot, offset_px: float) -> int | None: ...
    def next_view(self, origin: Snapshot, goal: int) -> int: ...
    def preview(self, origin: Snapshot, destination: int) -> Ticket: ...
    def submit(self, ticket: Ticket, action: str) -> Receipt: ...

class ProbeStation(ViewStation,Protocol):
    def preview_probe(self,origin: Snapshot,destination: int,kind: str) -> Ticket: ...
    def force(self) -> ForceSample: ...

class Planner(Protocol):
    def choose(self, context_json: str) -> str: ...
