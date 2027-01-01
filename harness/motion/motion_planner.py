"""Read-only PiPER motion diagnostics and local, tolerance-bounded TCP search.

A peer snapshot enables the optional inter-arm check. No commands are sent.
"""
from __future__ import annotations

from itertools import combinations, product
from numbers import Integral

import numpy as np
from scipy.spatial.transform import Rotation

from harness.perception import geometry
from harness.motion import kinematics
from harness.motion.feedback_monitor import check_arm_status


def _limits(cell, arm):
    device, _, _, info = kinematics._model(cell, arm)
    lo, hi = np.asarray(kinematics._PIPER_LIMITS).T + kinematics.joint_offset(device, cell.calibration)
    return info, lo, hi


def _count(value, minimum, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def check_joint_limits(cell, arm, q_rad):
    """Report nominal limits in the same corrected joint convention as get_joints."""
    info, lo, hi = _limits(cell, arm)
    q = kinematics._joints(q_rad)
    margins = np.minimum(q - lo, hi - q)
    bad = (np.flatnonzero(margins < 0) + 1).tolist()
    return dict(arm=info["arm"], within_limits=not bad, violated_joints=bad,
                lower_rad=lo.tolist(), upper_rad=hi.tolist(), margin_rad=margins.tolist(),
                gaps=info["gaps"] + (["joint_limits_exceeded"] if bad else []))


def _bound(value, name):
    if value is None:
        return None
    result = np.asarray(value, dtype=float)
    if result.shape not in ((), (6,)) or not np.isfinite(result).all() or (result < 0).any():
        raise ValueError(f"{name} must be a finite nonnegative scalar or 6-vector")
    return result


def check_trajectory(cell, arm, path_rad, max_joint_step_rad=None, *, times_s=None,
                     max_speed_rad_s=None, max_acceleration_rad_s2=None):
    """Check each sampled joint configuration and any requested step bound."""
    info, lo, hi = _limits(cell, arm)
    path = np.asarray(path_rad, dtype=float)
    if path.ndim != 2 or path.shape[1] != 6 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Expected at least two finite 6-axis configurations")
    margins = np.minimum(path - lo, hi - path)
    delta = np.diff(path, axis=0)
    steps = np.abs(delta)
    bad = np.argwhere(margins < 0)
    gaps = list(info["gaps"])
    if bad.size:
        gaps.append("joint_limits_exceeded")
    continuous, jumps = None, []
    bound = _bound(max_joint_step_rad, "max_joint_step_rad")
    if bound is not None:
        jumps = (np.argwhere(steps > bound) + [1, 1]).tolist()
        continuous = not jumps
        if jumps:
            gaps.append("joint_step_exceeded")
    speed_limit = _bound(max_speed_rad_s, "max_speed_rad_s")
    accel_limit = _bound(max_acceleration_rad_s2, "max_acceleration_rad_s2")
    speed, acceleration = None, None
    if times_s is None:
        if speed_limit is not None or accel_limit is not None:
            gaps.append("missing_trajectory_times")
    else:
        times = np.asarray(times_s, dtype=float)
        if times.shape != (len(path),) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
            raise ValueError("times_s must contain a strictly increasing finite time per sample")
        dt = np.diff(times)[:, None]
        velocity = delta / dt
        speed = np.max(np.abs(velocity), axis=0)
        if speed_limit is not None and (speed > speed_limit).any():
            gaps.append("joint_speed_exceeded")
        if len(path) > 2:
            # Segment velocities live at segment midpoints, including irregular sampling.
            accel = np.diff(velocity, axis=0) / ((dt[1:] + dt[:-1]) / 2.)
            acceleration = np.max(np.abs(accel), axis=0)
            if accel_limit is not None and (acceleration > accel_limit).any():
                gaps.append("joint_acceleration_exceeded")
        elif accel_limit is not None:
            gaps.append("insufficient_acceleration_samples")
    return dict(arm=info["arm"], samples=len(path), continuous=continuous,
                peak_speed_rad_s=None if speed is None else speed.tolist(),
                peak_acceleration_rad_s2=None if acceleration is None else acceleration.tolist(),
                max_step_rad=float(steps.max()), step_by_joint_rad=steps.max(axis=0).tolist(),
                margin_rad=float(margins.min()), path_length_rad=float(np.linalg.norm(steps, axis=1).sum()),
                violations=(bad + [0, 1]).tolist(), jumps=jumps, gaps=gaps)


def _axes(tolerance):
    if tolerance is None:
        return np.zeros(3), False
    a = np.asarray(tolerance, dtype=float)
    if a.shape not in ((), (3,)) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("A tolerance must be a nonnegative scalar or xyz vector")
    return np.broadcast_to(a, (3,)), a.ndim == 0


def _offsets(position, rotation):
    """A scalar means a ball, a vector an axis-aligned box. Zero locks an axis."""
    pos, pos_ball = _axes(position)
    rot, rot_ball = _axes(rotation)
    scale = np.r_[pos, rot]
    yield np.zeros(6)
    axes = np.flatnonzero(scale)
    if not len(axes):
        return
    # Cover every individual direction before spending more solves on combinations.
    for size in range(1, len(axes) + 1):
        for radius in (.5, 1.):
            for indices in combinations(axes, size):
                for signs in product((-1., 1.), repeat=size):
                    direction = np.zeros(6)
                    direction[list(indices)] = signs
                    for group, ball in ((direction[:3], pos_ball), (direction[3:], rot_ball)):
                        if ball:
                            group /= max(1., np.linalg.norm(group))
                    yield direction * scale * radius


def _check_path(cell, arm, path, trajectory, peer_q_rad, guard):
    """Use actual joint samples before they are reduced to a trajectory summary."""
    if trajectory["gaps"] or (guard is None and peer_q_rad is None):
        return dict(collision_checked=False, gaps=trajectory["gaps"])
    check = (guard.check(path) if guard is not None
             else cell.inter_arm.check(arm, path, peer_q_rad))
    return dict(collision_checked=check["samples"] > 0, inter_arm=check, gaps=check["gaps"])


def _walk(cell, arm, start, goal, q, samples, step_limit, alternate_seeds, timing, peer_q_rad, guard):
    """Track the Cartesian line with seeded IK, retaining the first failing sample."""
    path = [q.tolist()]
    seed_attempts = 0
    max_pos = max_rot = 0.
    # PiPER normally receives a flange target. Interpolate the commanded frame
    # for the dual-arm prediction, converting samples back to TCP for robot_ik.
    stride = 1
    mount = np.eye(4)
    if guard is not None or peer_q_rad is not None:
        device = cell.inventory.devices[arm]
        if device.get("pose_frame", "link6") == "link6":
            mount = kinematics.link6_tcp(device, cell.calibration)
        inv = np.linalg.inv(mount)
        start, goal = np.asarray(start) @ inv, goal @ inv
        distance = np.linalg.norm(start[:3, 3] - goal[:3, 3])
        angle = Rotation.from_matrix(start[:3, :3].T @ goal[:3, :3]).magnitude()
        # Retain every original timing knot even for sparse two-point requests.
        stride = int(np.ceil(max(6, distance / .025, angle / np.deg2rad(10)) / (samples-1)))
        if (samples-1)*stride + 1 > cell.inter_arm.budget:
            return dict(gaps=["inter_arm_sample_budget"], seed_attempts=0)
    poses = geometry.preview_motion(start, goal, (samples-1)*stride + 1)
    for index, pose in enumerate(poses[1:], 1):
        if guard is not None or peer_q_rad is not None:
            pose = np.asarray(pose) @ mount
        # First try to stay on the preceding elbow branch. An alternative branch is
        # useful only if that solution is missing or exceeds an explicit step bound.
        solutions = []
        for attempt, seed in enumerate((path[-1], *alternate_seeds), 1):
            seed_attempts += 1
            fit = kinematics.robot_ik(cell, arm, pose, seed)
            if fit["gaps"]:
                continue
            candidate = fit["q_rad"]
            jump = np.abs(np.subtract(candidate, path[-1]))
            solutions.append((float(jump.max()), fit))
            if step_limit is None or np.all(jump <= step_limit):
                break
        if not solutions:
            return dict(gaps=["ik_solution_not_found"], failed_sample=index,
                        seed_attempts=seed_attempts, failed_sample_seed_attempts=attempt,
                        position_error_m=fit["position_error_m"], rotation_error_rad=fit["rotation_error_rad"])
        fit = solutions[-1][1]
        if step_limit is not None and not np.all(np.abs(np.subtract(fit["q_rad"], path[-1])) <= step_limit):
            fit = min(solutions, key=lambda pair: pair[0])[1]
            return dict(gaps=["joint_step_exceeded"], failed_sample=index,
                        seed_attempts=seed_attempts, failed_sample_seed_attempts=attempt,
                        max_step_rad=float(np.max(np.abs(np.subtract(fit["q_rad"], path[-1])))))
        path.append(fit["q_rad"])
        max_pos = max(max_pos, fit["position_error_m"])
        max_rot = max(max_rot, fit["rotation_error_rad"])
    trajectory = check_trajectory(cell, arm, path[::stride], step_limit, **timing)
    if stride > 1:
        dense = check_trajectory(cell, arm, path, step_limit)
        trajectory["ik_samples"] = len(path)
        if dense["gaps"]:
            trajectory["gaps"] = list(dict.fromkeys(trajectory["gaps"] + dense["gaps"]))
    return dict(_check_path(cell, arm, path, trajectory, peer_q_rad, guard),
                q_rad=path[-1], trajectory=trajectory, seed_attempts=seed_attempts,
                max_position_error_m=max_pos, max_rotation_error_rad=max_rot)


def plan_nearby(cell, arm, T_base_tcp, seed_rad, *, translation_tolerance_m=None,
                rotation_tolerance_rad=None, samples=7, max_joint_step_rad=None,
                max_candidates=25, seeds_rad=(), times_s=None, max_speed_rad_s=None,
                max_acceleration_rad_s2=None, peer_q_rad=None, _guard=None):
    """Sample a Cartesian line to the nominal goal first, then allowed nearby poses.

    Offsets use base XYZ and base rotation vectors. Return the first feasible path.
    No tolerance means no displacement. All joint inputs use corrected radians.
    distinct_targets counts Cartesian endpoints, seed_attempts counts IK
    solver calls over the sampled lines, including alternate initializers.
    """
    samples = _count(samples, 2, "samples")
    budget = _count(max_candidates, 1, "max_candidates")
    max_joint_step_rad = _bound(max_joint_step_rad, "max_joint_step_rad")
    nominal = kinematics._transform(T_base_tcp)
    q = kinematics._joints(seed_rad)
    info, lo, hi = _limits(cell, arm)
    arm = info["arm"]
    check = check_joint_limits(cell, arm, q)
    result = dict(arm=arm, reachable=None, T_base_tcp=None, q_rad=None, trajectory=None,
                  candidates=[], gaps=check["gaps"], collision_checked=False,
                  distinct_targets=0, seed_attempts=0)
    if result["gaps"]:
        return result
    start = kinematics.robot_fk(cell, arm, q)["T_base_tcp"]
    timing = dict(times_s=times_s, max_speed_rad_s=max_speed_rad_s,
                  max_acceleration_rad_s2=max_acceleration_rad_s2)
    alternates = [kinematics._joints(seed) for seed in seeds_rad]
    alternates.append((lo+hi)/2)
    targets = set()
    for index, delta in enumerate(_offsets(translation_tolerance_m, rotation_tolerance_rad)):
        if index >= budget:
            result["search_truncated"] = True
            break
        goal = nominal.copy()
        goal[:3, 3] += delta[:3]
        goal[:3, :3] = Rotation.from_rotvec(delta[3:]).as_matrix() @ nominal[:3, :3]
        report = _walk(cell, arm, start, goal, q, samples, max_joint_step_rad, alternates, timing,
                       peer_q_rad, _guard)
        entry = dict(index=index, delta_m=delta[:3].tolist(), rotvec_rad=delta[3:].tolist(),
                     **{k: v for k, v in report.items() if k not in ("q_rad", "trajectory")})
        targets.add(tuple(goal.flat))
        result["distinct_targets"] = len(targets)
        result["seed_attempts"] += report.pop("seed_attempts", 0)
        if report["gaps"] and "first_failed_path" not in result:
            # The short planner history omits the full candidate table.
            result["first_failed_path"] = {k: entry[k] for k in (
                "index", "gaps", "failed_sample", "failed_sample_seed_attempts", "seed_attempts",
                "collision_checked", "delta_m", "rotvec_rad") if k in entry}
        result["candidates"].append(entry)
        if "inter_arm" in report:
            result.update(inter_arm=report["inter_arm"], collision_checked=report["collision_checked"])
        if not report["gaps"]:
            result.update(report, reachable=True, selected=index, T_base_tcp=goal.tolist())
            return result
        if "trajectory" in report:
            entry["trajectory"] = report["trajectory"]
            if any(g in report["gaps"] for g in ("missing_trajectory_times", "insufficient_acceleration_samples")):
                # These depend on the requested sampling, never the goal pose.
                result["gaps"] = report["gaps"]
                return result
    # Absence of a local solution does not prove that the target is unreachable.
    result["gaps"] = ["no_feasible_candidate", *result.get("inter_arm", {}).get("gaps", [])]
    return result


def check_motion(cell, arm, operation, args, *, seed_rad=None, samples=7, max_joint_step_rad=None,
                 times_s=None, max_speed_rad_s=None, max_acceleration_rad_s2=None,
                 peer_q_rad=None, _guard=None, **search):
    """Preview move_j or move_l. Omitting seed_rad reads the arm, without writing."""
    key = cell.inventory.choose("arm", arm)
    if key not in cell.inventory.candidates("arm"):
        raise LookupError(f"Unknown arm {arm}")
    if operation not in ("move_j", "move_l"):
        raise ValueError("check_motion supports move_j or move_l")
    if seed_rad is None:
        seed_rad = cell.backend.call(key, "get_joints")["q_rad"]
    timing = dict(times_s=times_s, max_speed_rad_s=max_speed_rad_s,
                  max_acceleration_rad_s2=max_acceleration_rad_s2)
    if operation == "move_l":
        return plan_nearby(cell, key, args["T_base_tcp"], seed_rad, samples=samples,
                           max_joint_step_rad=max_joint_step_rad, peer_q_rad=peer_q_rad, _guard=_guard,
                           **timing, **search)
    q = kinematics._joints(args["q_rad"])
    path = np.linspace(kinematics._joints(seed_rad), q, _count(samples, 2, "samples"))
    report = check_trajectory(cell, key, path, max_joint_step_rad, **timing)
    checked = _check_path(cell, key, path, report, peer_q_rad, _guard)
    return dict(checked, arm=key, reachable=not checked["gaps"], trajectory=report,
                q_rad=q.tolist() if not checked["gaps"] else None)


def _preview_result(ctx, operation, result):
    """A geometry preview has no dispatch or completion authority, even on a live bench."""
    from harness.runtime.journal import compact
    result.update(phase="preview", dispatch_ready=None, completion_confirmed=None)
    ctx.job["last_motion_preview"] = compact(dict(
        operation=operation, path=ctx.path,
        **{k: v for k, v in result.items() if k not in ("candidates", "trajectory")}))
    return result


def register(catalog):
    @catalog.register("check_arm_status", context=True, requires=("arm",))
    def status(ctx, arm=None, max_age_s=None, timeout_s=None, poll_s=None, wait_for_reached=False):
        """Read one fresh status. timeout_s bounds data freshness waits by default.
        Set wait_for_reached=true to observe fresh arrival and standstill for a full PiPER window.
        This never commands the arm or confirms a receipt. Simulation has no controller signal.
        """
        from harness.motion.action_feedback import policy_for, wait_for_controller
        policy = policy_for(ctx.cell, ctx.job["task"])
        policy.update({k: v for k, v in dict(max_age_s=max_age_s, timeout_s=timeout_s,
                                             poll_s=poll_s).items() if v is not None})
        if wait_for_reached is True:
            return wait_for_controller(ctx.session, ctx.job, arm, policy=policy)
        return check_arm_status(ctx.cell, arm, policy=policy, wait_for_reached=wait_for_reached)

    @catalog.register("check_joint_limits", context=True, requires=("kinematic_arm",))
    def joints(ctx, arm, q_rad):
        """Check six calibrated PiPER joint positions in radians against SDK nominal limits."""
        return check_joint_limits(ctx.cell, arm, q_rad)

    @catalog.register("check_trajectory", context=True, requires=("kinematic_arm",))
    def trajectory(ctx, arm, path_rad, max_joint_step_rad=None, times_s=None,
                   max_speed_rad_s=None, max_acceleration_rad_s2=None):
        """Inspect 6-axis joint limits and optional step, speed and acceleration bounds.
        Provide one timestamp per sample for speed and acceleration. Radians, seconds.
        """
        return check_trajectory(ctx.cell, arm, path_rad, max_joint_step_rad, times_s=times_s,
                                max_speed_rad_s=max_speed_rad_s,
                                max_acceleration_rad_s2=max_acceleration_rad_s2)

    @catalog.register("check_inter_arm_collision", context=True, requires=("inter_arm",))
    def inter_arm(ctx, arm, path_rad, peer_q_rad):
        """Offline capsule clearance for one or more corrected 6-axis poses and a fixed
        peer pose. Metres, radians. No hardware reads. An empty gaps list passes the model.
        """
        key = ctx.cell.inventory.choose("arm", arm)
        return ctx.cell.inter_arm.check(key, path_rad, peer_q_rad)

    @catalog.register("check_motion", context=True, requires=("kinematic_arm",))
    def preview(ctx, arm, operation, args, seed_rad=None, samples=7, max_joint_step_rad=None,
                times_s=None, max_speed_rad_s=None, max_acceleration_rad_s2=None, peer_q_rad=None, **options):
        """Geometry only. This never establishes dispatch readiness. Omit seed_rad to use current joints.
        Pass peer_q_rad to check inter-arm clearance. Without it, collision_checked is false.
        For speed or acceleration checks provide times_s, one timestamp per sample.
        """
        if seed_rad is None:
            seed_rad = ctx.call("get_joints", arm=arm)["q_rad"]
        result = check_motion(ctx.cell, arm, operation, args, seed_rad=seed_rad, samples=samples,
                              max_joint_step_rad=max_joint_step_rad, times_s=times_s,
                              max_speed_rad_s=max_speed_rad_s,
                              max_acceleration_rad_s2=max_acceleration_rad_s2, peer_q_rad=peer_q_rad, **options)
        return _preview_result(ctx, operation, result)

    @catalog.register("plan_nearby", context=True, requires=("kinematic_arm",))
    def nearby(ctx, arm, T_base_tcp, seed_rad=None, translation_tolerance_m=None,
               rotation_tolerance_rad=None, samples=7, max_joint_step_rad=None,
               max_candidates=25, seeds_rad=(), times_s=None, max_speed_rad_s=None,
               max_acceleration_rad_s2=None, peer_q_rad=None):
        """Geometry only, independent of controller readiness. Base xyz or rotation-vector tolerances are per-axis
        bounds or scalar radii. No changes unless allowed. Pass peer_q_rad for inter-arm checks.
        """
        if seed_rad is None:
            seed_rad = ctx.call("get_joints", arm=arm)["q_rad"]
        result = plan_nearby(ctx.cell, arm, T_base_tcp, seed_rad,
                             translation_tolerance_m=translation_tolerance_m,
                             rotation_tolerance_rad=rotation_tolerance_rad,
                             samples=samples, max_joint_step_rad=max_joint_step_rad,
                             max_candidates=max_candidates, seeds_rad=seeds_rad, times_s=times_s, peer_q_rad=peer_q_rad,
                             max_speed_rad_s=max_speed_rad_s, max_acceleration_rad_s2=max_acceleration_rad_s2)
        return _preview_result(ctx, "move_l", result)
