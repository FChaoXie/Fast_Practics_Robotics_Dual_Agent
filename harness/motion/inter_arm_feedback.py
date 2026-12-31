"""Live binding for one guarded dispatch, never shared across actions or retries."""
import math
import time

import numpy as np

from harness.motion.action_feedback import MotionCheckGap
from harness.motion.feedback_monitor import _CHANNELS, _evaluate, _observe, _packet_window, _read
from harness.motion.kinematics import _joints


class DispatchGuard:
    """Bind the active arm and, when configured, a stationary peer to one command."""

    def __init__(self, cell, arm, start, policy, *, on_recheck=None):
        self.cell, self.arm = cell, arm
        self.on_recheck = on_recheck
        self.scope = "inter_arm" if cell.inventory.inter_arm else "active_arm"
        try:
            self.model = cell.inter_arm if cell.inventory.inter_arm else None
            self.peer = self.model.peers[arm] if self.model is not None else None
            self.start = _joints(start).copy()
            # Task settings may tighten, but never relax, the station limits here.
            station = cell.config["feedback_monitor"]
            self.limits = {}
            for key in ("max_age_s", "max_speed_rad_s", "timeout_s", "poll_s", "joint_tol_rad"):
                values = (station[key], policy[key])
                if any(isinstance(v, bool) or not math.isfinite(v) or v < 0 or
                       (key not in ("max_speed_rad_s", "joint_tol_rad") and v == 0) for v in values):
                    raise ValueError(key)
                self.limits[key] = min(values)
            self.limits["stable_samples"] = max(station["stable_samples"], policy["stable_samples"])
            self.limits["stable_s"] = max(station.get("stable_s", 0.), policy.get("stable_s", 0.))
        except Exception as exc:
            raise MotionCheckGap(f"{self.scope}_configuration: {exc}") from exc
        self.peer_q = None
        self.peer_feedback = None
        self.active_times = {}

    @staticmethod
    def _check_times(previous, current):
        for name, prior in previous.items():
            if len(current[name]) != len(prior) or (np.asarray(current[name]) < prior).any():
                raise LookupError("feedback_time_reversed")

    def observe_active_times(self, times):
        """Bind the status and joint packets used to prepare this particular target."""
        try:
            self._check_times({k: v for k, v in self.active_times.items() if k in times}, times)
        except LookupError as exc:
            raise MotionCheckGap(f"{self.scope}_feedback:{self.arm}:{exc}") from exc
        self.active_times.update(times)

    def check(self, path):
        if self.peer_q is None:
            try:
                report = _observe(self.cell, self.peer, "peer", {}, 0., self.limits, None)
                self.peer_feedback = dict(arm=self.peer, **report)
                if not report["stable"]:
                    raise ValueError(report["gaps"][-1] if not report.get("faults") else "fault")
                self.peer_q = _joints(report["q_rad"]).copy()
            except Exception as exc:
                raise MotionCheckGap(f"inter_arm_feedback:{self.peer}:{exc}") from exc
        return self.model.check(self.arm, path, self.peer_q)

    def _snapshot(self, key, report):
        """One fresh read after reservation. Never wait in the send callback."""
        try:
            active = key == self.arm
            streams = _CHANNELS["controller" if active else "peer"]
            data = _read(self.cell, key, streams)
            stamps = _packet_window(data, streams, 0., self.limits, report)
            report.update(online=True, stationary=None, phase="dispatch_recheck")
            prior = self.active_times if active else self.peer_feedback["packet_times_s"]
            self._check_times(prior, report["packet_times_s"])
            reading, gaps = _evaluate(data, "dispatch" if active else "peer", {}, self.limits)
            report.update(reading)
            if reading["faults"]:
                raise ValueError("fault")
            if gaps:
                raise ValueError(gaps[0])
            # A stationary peer that was already not at target can still be
            # observed. Neither the commanded arm nor a new state transition
            # inherits this exception. Never use this to confirm a write.
            if not active and not reading["controller_reached"] and self.peer_feedback["controller_reached"]:
                raise ValueError("controller_not_reached")
            return _joints(reading["q_rad"]), float(stamps.min())
        except Exception as exc:
            raise MotionCheckGap(f"{self.scope}_feedback:{key}:{exc}") from exc

    def recheck(self):
        """After journal reservation, reject a changed scene before any SDK write."""
        changed = 0.
        oldest = math.inf
        reports = {}
        try:
            snapshots = [(self.arm, self.start)]
            if self.peer is not None:
                snapshots.append((self.peer, self.peer_q))
            for key, initial in snapshots:
                reports[key] = {}
                current, stamp = self._snapshot(key, reports[key])
                oldest = min(oldest, stamp)
                delta = np.abs(current - initial)
                reports[key]["delta_rad"] = delta.tolist()
                changed_joints = np.flatnonzero(delta > self.limits["joint_tol_rad"]) + 1
                reports[key]["changed_joints"] = changed_joints.tolist()
                if self.model is not None:
                    changed += delta @ self.model.arms[key].reach
                elif changed_joints.size:
                    raise MotionCheckGap("active_arm_state_changed")
            if time.time() - oldest > self.limits["max_age_s"]:
                raise MotionCheckGap(f"{self.scope}_stale_snapshot")
            if self.model is not None and (not math.isfinite(changed) or changed > self.model.drift):
                raise MotionCheckGap("inter_arm_state_changed")
        except MotionCheckGap as exc:
            if self.on_recheck is not None:
                self.on_recheck(str(exc), reports)
            raise
        if self.on_recheck is not None:
            self.on_recheck(None, reports)


InterArmGuard = DispatchGuard  # Original import path retained for existing integrations.
