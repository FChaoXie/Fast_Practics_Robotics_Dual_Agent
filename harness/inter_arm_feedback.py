"""Live binding for one guarded dispatch, never shared across actions or retries."""
import math
import time

import numpy as np

from .action_feedback import MotionCheckGap
from .feedback_monitor import _times
from .kinematics import _joints


_STREAMS = ("get_arm_status", "get_arm_drives", "get_joints", "get_joint_velocities")


class InterArmGuard:
    def __init__(self, cell, arm, start, policy):
        self.cell, self.arm = cell, arm
        try:
            self.model = cell.inter_arm
            self.peer = self.model.peers[arm]
            self.start = _joints(start).copy()
            # Task settings may tighten, but never relax, the station limits here.
            self.limits = {}
            for key in ("max_age_s", "max_speed_rad_s", "timeout_s", "poll_s"):
                values = (cell.config["feedback_monitor"][key], policy[key])
                if any(isinstance(v, bool) or not math.isfinite(v) or v < 0 or
                       (key != "max_speed_rad_s" and v == 0) for v in values):
                    raise ValueError(key)
                self.limits[key] = min(values)
        except Exception as exc:
            raise MotionCheckGap(f"inter_arm_configuration: {exc}") from exc
        self.peer_q = None

    def _snapshot(self, key, *, wait):
        """Allow CAN warm-up before planning. Never wait in the reserved send callback."""
        deadline = time.monotonic() + self.limits["timeout_s"]
        while True:
            try:
                rows = self.cell.backend.call(key, "get_feedback", streams=_STREAMS)
                for name, count in (("get_joints", 3), ("get_joint_velocities", 6), ("get_arm_drives", 6)):
                    if "packet_timestamps" in rows[name] and len(rows[name]["packet_timestamps"]) != count:
                        raise LookupError(f"incomplete_feedback:{name}")
                stamps = _times(rows, _STREAMS)
                age = time.time() - stamps
                if age.min() < 0. or age.max() > self.limits["max_age_s"]:
                    raise LookupError("stale_feedback")
                status = rows["get_arm_status"]
                if status["faults"] != [] or rows["get_arm_drives"]["faults"] != []:
                    raise ValueError("fault")
                speed = _joints(rows["get_joint_velocities"]["qd_rad_s"])
                if status["motion_status"] != 0 or np.abs(speed).max() > self.limits["max_speed_rad_s"]:
                    raise ValueError("moving")
                return _joints(rows["get_joints"]["q_rad"]).copy(), float(stamps.min())
            except LookupError as exc:
                remaining = deadline - time.monotonic()
                if not wait or remaining <= 0. or isinstance(exc, KeyError):
                    raise MotionCheckGap(f"inter_arm_feedback:{key}:{exc}") from exc
                time.sleep(min(self.limits["poll_s"], remaining))
            except Exception as exc:
                raise MotionCheckGap(f"inter_arm_feedback:{key}:{exc}") from exc

    def check(self, path):
        if self.peer_q is None:
            self.peer_q, _ = self._snapshot(self.peer, wait=True)
        return self.model.check(self.arm, path, self.peer_q)

    def recheck(self):
        """After journal reservation, reject a changed scene before any SDK write."""
        changed = 0.
        oldest = math.inf
        for key, initial in ((self.arm, self.start), (self.peer, self.peer_q)):
            current, stamp = self._snapshot(key, wait=False)
            oldest = min(oldest, stamp)
            changed += np.abs(current - initial) @ self.model.arms[key].reach
        if time.time() - oldest > self.limits["max_age_s"]:
            raise MotionCheckGap("inter_arm_stale_snapshot")
        if not math.isfinite(changed) or changed > self.model.drift:
            raise MotionCheckGap("inter_arm_state_changed")
