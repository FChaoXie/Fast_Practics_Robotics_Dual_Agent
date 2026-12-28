"""PiPER-specific preflight, segmented motion and feedback receipts. No SDK imports."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from .hardware import _pose
from .piper_calibration import _read
from .piper_feedback import ADAPTERS
from .piper_path import (DEFAULT_LINK_DISTANCE_M, HIGH, LOW, Geometry, check_q,
                         link_distance, links, near, waypoints)

PROFILE = Path(__file__).with_name("rig_real.json")
# Feedback stroke and command limits differ. Never expand the pinned SDK's preset.
MAX_COMMAND_M = .070
STILL = .035  # rad/s, finite difference
Q_TOL = np.deg2rad(.08)
W_TOL = .00025
# These two missing measurements still permit a calculation on a fresh pose.
_WRITE_ONLY_ISSUES = frozenset({"speed_profile_unverified", "grip_max_feedback_Nm"})


def load_profile(path=PROFILE):
    cfg = _read(Path(path))
    # Legacy profiles explicitly stored measurements. Never promote a limit
    # suggested for commissioning to a measured speed.
    if not any(k in cfg for k in ("speed_basis", "joint_speed_limit_rad_s", "tcp_speed_limit_m_s")):
        cfg["joint_speed_limit_rad_s"] = cfg.get("verified_joint_rad_s")
        cfg["tcp_speed_limit_m_s"] = cfg.get("verified_tcp_m_s")
        if all(cfg[k] is not None for k in ("joint_speed_limit_rad_s", "tcp_speed_limit_m_s")):
            cfg["speed_basis"] = "measured"
    return cfg


def _bounded(x, lo, hi):
    return type(x) in (int, float) and lo <= x <= hi


def profile_issues(cfg, info):
    issues = []
    if cfg["adapters"] != ADAPTERS or cfg["firmware"] != "S-V1.9-1":
        issues.append("station_identity_mismatch")
    if cfg["reviewed"] is not True:
        issues.append("rig_not_reviewed")
    if info["arms"]["observer"]["operator_T_base"] is None or info["mounts"]["right_wrist"] is None:
        issues.append("arm_B_transform_missing")
    boxes = cfg.get("workspace_in_operator_m")
    if boxes is None:
        boxes = {}
    if not isinstance(boxes, dict) or set(boxes) - ADAPTERS.keys():
        issues.append("workspace_in_operator_m")
        boxes = {}
    for role in ADAPTERS:
        tool = _pose(cfg["end_T_tcp_m"][role])
        actual = info["arms"][role]["end_T_tcp"]
        if tool is None or actual is None or not np.allclose(tool, actual, atol=1e-9, rtol=0):
            issues.append(f"{role}:end_T_tcp_m")
        if boxes.get(role) is not None:
            box = np.asarray(boxes[role])
            if (box.shape != (2, 3) or box.dtype.kind not in "iuf" or not np.isfinite(box).all()
                    or not np.all(box[0] < box[1])):
                issues.append(f"{role}:workspace_in_operator_m")
        if not _bounded(cfg["max_width_m"][role], .000001, MAX_COMMAND_M):
            issues.append(f"{role}:max_width_m")
    if not _bounded(link_distance(cfg), DEFAULT_LINK_DISTANCE_M, 2.):
        issues.append("min_link_distance_m")
    if cfg.get("speed_basis") != "measured":
        issues.append("speed_profile_unverified")
    for name, lo, hi in (("joint_rate_percent", 1, 100),
                         ("joint_speed_limit_rad_s", .001, .4), ("tcp_speed_limit_m_s", .0001, .03),
                         ("grip_effort_mNm", 1, 1000), ("grip_max_feedback_Nm", .001, 1.),
                         ("grip_min_width_m", 0., MAX_COMMAND_M)):
        if not _bounded(cfg[name], lo, hi) or (name in ("joint_rate_percent", "grip_effort_mNm")
                                               and type(cfg[name]) is not int):
            issues.append(name)
    if ("grip_min_width_m" not in issues and "operator:max_width_m" not in issues
            and cfg["grip_min_width_m"] >= cfg["max_width_m"]["operator"]):
        issues.append("grip_width_range")
    if ("grip_effort_mNm" not in issues and "grip_max_feedback_Nm" not in issues
            and cfg["grip_effort_mNm"] / 1000 > cfg["grip_max_feedback_Nm"]):
        issues.append("grip_effort_exceeds_limit")
    return issues


def _still(s):
    return s.dq is not None and np.max(abs(s.dq)) < STILL and (s.status or {}).get("motion_status") == 0


def _fresh(s, now):
    return (0 <= now - s.stamp <= .08 and s.gripper is not None
            and 0 <= now - s.gripper.stamp <= .08)


def _issues(states, cfg, active=None, gripping=False):
    issues = []
    now = monotonic()
    for role in ADAPTERS:
        s = states[role]
        flags = s.status or {}
        g = s.gripper
        if not _fresh(s, now):
            issues.append(role+":stale_feedback")
        if (flags.get("ctrl_mode") != 1 or flags.get("mode_feedback") != 1
                or flags.get("teach_status") not in (0, 2)):
            issues.append(role+":requires_can_move_j")
        if (flags.get("arm_status") != 0 or flags.get("error_code") != 0
                or flags.get("drive_flags") != [64]*6 or flags.get("enabled") is not True
                or flags.get("motion_status") not in (0, 1)):
            issues.append(role+":drive_not_ready")
        if s.dq is None or (role != active and not _still(s)):
            issues.append(role+":not_stationary")
        if role == active and s.dq is not None and np.max(abs(s.dq)) > cfg["joint_speed_limit_rad_s"]:
            issues.append(role+":joint_speed_exceeded")
        try:
            check_q(s.q)
        except ValueError:
            issues.append(role+":joint_limit")
        if s.base_T_end is None or (role != active and not near(s.base_T_end, links(s.q)[-1])):
            issues.append(role+":end_fk_mismatch")
        limit = cfg["max_width_m"][role]
        if (g is None or g.mode != "width" or g.fault_bits != 0 or s.width is None
                or not _bounded(s.width, 0., .100)):
            issues.append(role+":gripper_feedback")
        elif limit is not None and s.width > limit:
            issues.append(role+":gripper_width_exceeds_limit")
        if role == "operator":
            if gripping and (g is None or g.enabled is not True):
                issues.append("gripper_not_enabled")
            if (g is None or g.torque_nm is None or (cfg["grip_max_feedback_Nm"] is not None
                    and abs(g.torque_nm) > cfg["grip_max_feedback_Nm"])):
                issues.append("gripper_torque")
    return issues


@dataclass(frozen=True)
class Plan:
    arm: str
    action: str
    initial: dict
    points: tuple
    goal: object


class PiperMotion:
    def __init__(self, cell, profile, sdk=None):
        self.cfg = deepcopy(profile)
        self.sdk = sdk
        info = cell.describe()
        self._issues = profile_issues(self.cfg, info)
        self.geometry = (Geometry(info, self.cfg)
                         if _WRITE_ONLY_ISSUES.issuperset(self._issues) else None)

    def blockers(self):
        return self._issues.copy()

    def limits(self):
        """Publish device constraints only, never a task pose or historical opening."""
        high = self.cfg["max_width_m"]["operator"]
        return dict(joint_rad=[LOW.tolist(), HIGH.tolist()],
                    workspace_in_operator_m=deepcopy(self.cfg.get("workspace_in_operator_m") or {}),
                    min_link_distance_m=link_distance(self.cfg),
                    tcp_source=self.cfg.get("tcp_source"),
                    speed_basis=self.cfg.get("speed_basis"),
                    joint_rate_percent=self.cfg["joint_rate_percent"],
                    joint_speed_limit_rad_s=self.cfg["joint_speed_limit_rad_s"],
                    tcp_speed_limit_m_s=self.cfg["tcp_speed_limit_m_s"],
                    max_width_m=deepcopy(self.cfg["max_width_m"]),
                    grip_effort_mNm=self.cfg["grip_effort_mNm"],
                    grip_effort_source=self.cfg.get("grip_effort_source"),
                    grip_max_feedback_basis=self.cfg.get("grip_max_feedback_basis"),
                    grip_max_feedback_Nm=self.cfg["grip_max_feedback_Nm"],
                    operator_grip_m=[self.cfg["grip_min_width_m"],
                                     None if high is None else min(MAX_COMMAND_M, high)])

    def ready(self, states):
        issues = self.blockers() + _issues(states, self.cfg)
        if issues:
            raise ValueError(", ".join(issues))

    def _target(self, arm, action, target, speed):
        if arm not in ADAPTERS or action not in ("move_j", "move_l", "grip"):
            raise ValueError("invalid_piper_action_or_role")
        raw = np.asarray(target)
        if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
            raise ValueError("invalid_target")
        if action == "grip":
            if arm != "operator" or raw.shape != () or speed is not None:
                raise ValueError("invalid_grip_request")
            width = float(raw)
            lo = self.cfg["grip_min_width_m"] or 0.
            hi = min(MAX_COMMAND_M, self.cfg["max_width_m"][arm] or MAX_COMMAND_M)
            if not lo <= width <= hi or not lo <= round(width*1e6)/1e6 <= hi:
                raise ValueError("grip_range")
            return width
        joint = action == "move_j"
        lower = self.cfg["joint_speed_limit_rad_s" if joint else "tcp_speed_limit_m_s"]
        if not _bounded(speed, lower or .000001, .4 if joint else .03):
            raise ValueError("speed_outside_fixed_profile")
        if joint:
            check_q(raw)
            return raw.astype(float)
        return _pose(raw)

    def plan(self, states, action, arm, target, speed):
        goal = self._target(arm, action, target, speed)
        report = dict(action=action, arm=arm, stamp=states[arm].stamp)
        live = _issues(states, self.cfg, gripping=action=="grip")
        issues = self.blockers() + live
        if self.geometry is None or live:
            return dict(report, status="blocked", blockers=issues, samples=0, duration_s=None,
                        error=", ".join(issues)), None
        try:
            points, duration = self._sample_path(states, arm, action, goal)
        except ValueError as exc:
            if not issues:
                raise
            issues.append(str(exc))
            return dict(report, status="blocked", blockers=issues, samples=0, duration_s=None,
                        error=", ".join(issues)), None
        report.update(samples=max(1,len(points)), duration_s=float(duration) if points else None,
                      interpolation="segmented_tcp" if action=="move_l" else action)
        if issues:
            # Provide geometric feedback without creating an executable plan.
            return dict(report, geometry_checked=True, status="blocked", blockers=issues,
                        error=", ".join(issues)), None
        return dict(report, status="previewed"), Plan(arm, action, states, tuple(points), goal)

    def _sample_path(self, states, arm, action, goal):
        other = "observer" if arm == "operator" else "operator"
        fixed = self.geometry.cloud(other, states[other].q)
        prev = states[arm].q
        self.geometry.check(arm, prev, fixed)
        points = []
        duration = 0.
        if action != "grip":
            tool = self.geometry.tools[arm]
            for q in waypoints(prev, tool, action, goal):
                self.geometry.check(arm, (prev+q)/2, fixed)
                self.geometry.check(arm, q, fixed)
                duration += max(np.max(abs(q-prev))/self.cfg["joint_speed_limit_rad_s"],
                                np.linalg.norm(((links(q)[-1]-links(prev)[-1]) @ tool)[:3,3])
                                / self.cfg["tcp_speed_limit_m_s"])
                points.append(q)
                prev = q
        return points, duration

    def _read(self, plan, read, *, moving=False):
        states = read()
        grip = plan.action == "grip"
        issues = _issues(states, self.cfg, plan.arm if moving and not grip else None, grip)
        if issues:
            raise RuntimeError(", ".join(issues))
        for role, s in states.items():
            initial = plan.initial[role]
            if role != plan.arm or grip:
                if np.max(abs(s.q-initial.q)) > Q_TOL:
                    raise RuntimeError("unexpected_joint_drift")
            if role != plan.arm or not grip or not moving:
                if abs(s.width-initial.width) > W_TOL:
                    raise RuntimeError("unexpected_gripper_drift")
        s = states[plan.arm]
        other = "observer" if plan.arm == "operator" else "operator"
        self.geometry.check(plan.arm, s.q, self.geometry.cloud(other, states[other].q))
        return s

    def execute(self, plan, read, send):
        if self.sdk is None or set(self.sdk) != ADAPTERS.keys():
            raise RuntimeError("sdk_not_connected")
        sdk = self.sdk[plan.arm]
        s = self._read(plan, read)
        if np.max(abs(s.q-plan.initial[plan.arm].q)) > Q_TOL:
            raise RuntimeError("stale_start")
        if plan.action == "grip":
            send(sdk.GripperCtrl_V3, round(plan.goal*1e6), self.cfg["grip_effort_mNm"], 1, 0)
            return self._wait(plan, read, s, None)
        send(sdk.MotionCtrl_2, 1, 1, self.cfg["joint_rate_percent"], 0)
        s = self._read(plan, read)
        if np.max(abs(s.q-plan.initial[plan.arm].q)) > Q_TOL:
            raise RuntimeError("drift_before_first_segment")
        for q in plan.points:
            if not _fresh(s, monotonic()):
                raise RuntimeError("stale_before_dispatch")
            ticks = np.rint(np.rad2deg(q)*1000).astype(int).tolist()
            send(sdk.JointCtrl, *ticks)
            s = self._wait(plan, read, s, q)
        if plan.action == "move_l" and not near(plan.goal, s.base_T_tcp):
            raise RuntimeError("tcp_not_reached")
        return s

    def _wait(self, plan, read, start, q):
        sent = monotonic()
        deadline = sent + 3.
        good = 0
        previous = start
        while monotonic() < deadline:
            s = self._read(plan, read, moving=True)
            if min(s.stamp, s.gripper.stamp) <= sent or monotonic() >= deadline:
                raise RuntimeError("late_or_replayed_feedback")
            if q is None:
                if not min(start.width,plan.goal)-W_TOL <= s.width <= max(start.width,plan.goal)+W_TOL:
                    raise RuntimeError("gripper_tracking_error")
                reached = abs(s.width-plan.goal) <= W_TOL
            else:
                # A short segment can finish before the first in-batch dq estimate.
                # Check average measured speed between batches as well.
                dt = s.stamp - previous.stamp
                displacement = s.base_T_tcp[:3,3] - previous.base_T_tcp[:3,3]
                if dt <= 0 or np.linalg.norm(displacement) > dt*self.cfg["tcp_speed_limit_m_s"]:
                    raise RuntimeError("tcp_speed_exceeded")
                if np.max(abs(s.q-previous.q)) > dt*self.cfg["joint_speed_limit_rad_s"]:
                    raise RuntimeError("joint_speed_exceeded")
                if (np.any(s.q < np.minimum(start.q,q)-Q_TOL)
                        or np.any(s.q > np.maximum(start.q,q)+Q_TOL)):
                    raise RuntimeError("joint_tracking_error")
                if plan.action == "move_l":
                    # A segmented linear command may still deviate between feedback samples.
                    xyz = start.base_T_tcp[:3,3]
                    delta = (links(q)[-1] @ self.geometry.tools[plan.arm])[:3,3] - xyz
                    actual = s.base_T_tcp[:3,3] - xyz
                    f = np.clip(actual @ delta / max(delta @ delta, 1e-16), 0., 1.)
                    if np.linalg.norm(actual - f*delta) > .0008:
                        raise RuntimeError("tcp_tracking_error")
                reached = (_still(s) and np.max(abs(s.q-q)) <= Q_TOL
                           and near(s.base_T_end, links(s.q)[-1])
                           and near(s.base_T_end, links(q)[-1]))
            good = good+1 if reached else 0
            if good >= 2:
                return s
            sent = max(s.stamp, s.gripper.stamp)
            previous = s
            sleep(.01)
        raise TimeoutError("motion_not_confirmed")

    def halt(self, read):
        errors, requested = [], []
        for role in ADAPTERS:
            try:
                self.sdk[role].EmergencyStop(1)
                requested.append(role)
            except Exception as exc:
                errors.append(f"{role}: {exc}")
        after = monotonic()
        confirmed = False
        previous = {}
        stable = dict.fromkeys(ADAPTERS, False)
        try:
            while monotonic()-after < 1.:
                states = read()
                now = monotonic()
                if now-after >= 1.:
                    break
                for role in ADAPTERS:
                    s = states[role]
                    stable[role] = False
                    if not (_fresh(s, now) and min(s.stamp, s.gripper.stamp) > after
                            and s.status["arm_status"] == 1 and s.dq is not None
                            and np.max(abs(s.dq)) < STILL and s.gripper.mode == "width"
                            and s.gripper.fault_bits == 0 and s.width is not None):
                        previous.pop(role, None)
                        continue
                    old = previous.get(role)
                    if old is None or abs(old.width-s.width) > .00005 or np.max(abs(old.q-s.q)) > Q_TOL:
                        previous[role] = s
                        continue
                    stable[role] = min(s.stamp-old.stamp, s.gripper.stamp-old.gripper.stamp) >= .05
                if all(stable.values()):
                    confirmed = not errors
                    break
                sleep(.01)
        except Exception as exc:
            errors.append(str(exc))
        if not confirmed:
            errors.append("dual_stop_unconfirmed")
        return dict(confirmed=confirmed, halt_requested=requested, arm_and_gripper_stable=stable, errors=errors)
