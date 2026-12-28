"""Host-side authority. Never let the planner or a driver description grant access."""
from dataclasses import dataclass

from .client import Sim
from .hardware import HardwareCell
from .guarded import GuardedCell


@dataclass(frozen=True)
class CellAccess:
    backend: str
    physical: bool
    guarded: bool
    capture: bool


def session_access(cell):
    """Exact host types only. A camera-only adapter has no arm authority."""
    if type(cell) is Sim and hasattr(cell, "_port"):
        return CellAccess("mujoco_piper", physical=False, guarded=True, capture=True)
    if type(cell) is HardwareCell:
        return CellAccess("hardware_feedback", physical=True, guarded=False,
                          capture=cell.describe()["capture_available"])
    if type(cell) is GuardedCell:
        return CellAccess("guarded_hardware", physical=True, guarded=True,
                          capture=cell.describe()["capture_available"])
    return None
