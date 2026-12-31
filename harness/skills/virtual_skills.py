"""Observation-based view adjustment and paired probe/retreat through existing tools."""
from __future__ import annotations

import numpy as np

from harness.runtime.execution import Invocation
from harness.runtime.journal import Unresolved, compact
from harness.planner.progress import BudgetSpent, limits
from harness.motion.contact_effects import providers, read_contact
from harness.motion.feedback_monitor import _validate


def _poses(first, additional):
    goals = [np.asarray(t, dtype=float) for t in [first, *additional]]
    if len(goals) > 4:
        raise ValueError("Supply at most four distinct candidate poses")
    for i, pose in enumerate(goals):
        if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
                not np.allclose(pose[3], [0, 0, 0, 1]) or
                not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6) or
                np.linalg.det(pose[:3, :3]) < 0):
            raise ValueError("Candidate poses must be finite 4×4 rigid transforms")
        if any(np.array_equal(pose, previous) for previous in goals[:i]):
            raise ValueError("Duplicate candidate pose")
    return goals


def _limit(value):
    if value is not None and (not np.isscalar(value) or not np.isfinite(value) or value < 0):
        raise ValueError("Acceptance thresholds must be finite and nonnegative")


def _attempt(ctx, index):
    # Preserve the original journal paths on the first attempt.
    return ctx if not index else Invocation(ctx.session, ctx.job, f"{ctx.path}.candidate{index}")


def _initial(ctx, read):
    """Persist evidence acquired before the next command changes the scene."""
    samples = ctx.job.setdefault("skill_samples", {})
    if ctx.path not in samples:
        samples[ctx.path] = compact(read())
        ctx.session._checkpoint(ctx.job)
    return samples[ctx.path]


def _observe(ctx, camera, selector, target_px, receipt=None):
    if receipt is None:
        image = ctx.call("capture", camera=camera)
        exposure_after_completion = None
    else:
        capture = ctx.call("capture_after_move", camera=camera, receipt=receipt)
        image = capture["frame"]
        exposure_after_completion = capture["exposure_after_completion"]
    if image.get("gaps"):
        raise LookupError(", ".join(image["gaps"]))
    data = ctx.call("measure_region", frame=image, **(selector or {}))
    if target_px is None:
        h, w = image["rgb"].shape[:2]
        target_px = [(w - 1) / 2, (h - 1) / 2]
    center = data["centroid_px"]
    offset = None if center is None else np.subtract(center, target_px)
    return dict(measurement=data, target_px=target_px,
                offset_px=None if offset is None else offset.tolist(),
                center_error_px=None if offset is None else float(np.linalg.norm(offset)),
                exposure_after_completion=exposure_after_completion)


def reframe_sim(ctx, camera, T_base_camera, selector=None, target_px=None,
                candidate_poses=(), max_center_error_px=None, **options):
    """Reposition the wrist camera using T_base_camera and capture a fresh image. target_px defaults
    to the image centre. On hardware or in simulation, supply up to three additional candidate_poses.
    Try them in order until the view meets max_center_error_px and the depth requirements.
    """
    goals = _poses(T_base_camera, candidate_poses)
    _limit(max_center_error_px)
    # Separate branches keep journal paths stable when a resumed job reuses its first frame.
    view = Invocation(ctx.session, ctx.job, ctx.path + ".initial")
    first = _initial(ctx, lambda: _observe(view, camera, selector, target_px))
    tolerance = max_center_error_px if max_center_error_px is not None else 0
    centered = first["center_error_px"] is not None and first["center_error_px"] <= tolerance
    prior = ctx.job.setdefault("view_trials", {}).setdefault(ctx.path, [])
    if len(prior) >= len(goals):
        raise ValueError("Candidate views differ from the original task")
    for index in range(len(prior), len(goals)):
        attempt = _attempt(ctx, index)
        receipt = None
        if index or not centered:
            receipt = attempt.call("adjust_view", camera=camera, T_base_camera=goals[index].tolist(), **options)
        final = _observe(attempt, camera, selector, target_px, receipt)
        evidence = final["measurement"]
        gaps = list(evidence["gaps"])
        if evidence["frame_id"] in {first["measurement"]["frame_id"], *(v["frame_id"] for v in prior)}:
            gaps.append("missing_new_frame")
        if max_center_error_px is not None and (final["center_error_px"] is None
                                                or final["center_error_px"] > tolerance):
            gaps.append("max_center_error_px")
        pending = receipt is not None and receipt["state"] != "COMPLETED"
        if pending:
            gaps.append("motion_not_completed")
        if not gaps or pending or index + 1 == len(goals) or ctx.session.log.load(ctx.job["id"])["signal"]:
            return dict(**final, initial=first, receipt=receipt, move_requested=receipt is not None,
                        frame_id=evidence["frame_id"], gaps=gaps, previous_views=list(prior))
        prior.append(dict(frame_id=evidence["frame_id"], center_error_px=final["center_error_px"], gaps=gaps))
        ctx.event("recovery", strategy="next_view_pose", reason=", ".join(gaps), candidate=index + 1)
        ctx.session._checkpoint(ctx.job)


def _spring(pose, model):
    """One-sided spring at a base-frame Z plane, evaluated at an observed TCP."""
    xyz = np.asarray(pose["T_base_tcp"])[:3, 3]
    penetration = max(float(model["plane_z_m"] - xyz[2]), 0.)
    result = dict(source="virtual_spring", virtual=True, contact=penetration > 0,
                  normal_n=penetration * model["stiffness_n_m"], penetration_m=penetration)
    if "center_xy_m" in model:
        correction = np.subtract(model["center_xy_m"], xyz[:2])
        force = correction * model["lateral_stiffness_n_m"] if penetration else np.zeros(2)
        result.update(lateral_n=force.tolist(),
                      suggested_delta_xy_m=correction.tolist() if penetration else None)
    return result


def _sample(ctx, arm, contact, phase, receipt):
    # Read errors do not erase a requested retreat. Grouping each observation
    # below a named path keeps the retreat write at the same path on re-entry.
    reader = Invocation(ctx.session, ctx.job, ctx.path + "." + phase)
    record = dict(action_id=receipt["action_id"], contact=None, gaps=[],
                  source=contact if isinstance(contact, str) else "virtual_spring",
                  virtual=True)
    try:
        pose = reader.call("get_end_pose", arm=arm)
        record["T_base_tcp"] = pose["T_base_tcp"]
        if isinstance(contact, str):
            # A custom reader cannot promote a simulated motion to real evidence.
            sample = dict(reader.call(contact, arm=arm), virtual=True)
            record.update(reading=sample, contact=compact(sample.get("contact")),
                          gaps=list(sample.get("gaps", ())))
        else:
            record.update(_spring(pose, contact))
    except Unresolved:
        raise
    except Exception as exc:
        record["gaps"].append(f"{phase}: {type(exc).__name__}: {exc}")
    ctx.event("probe_sample", phase=phase, observation=record)
    return record


def _reserve_pair(ctx, required):
    remaining = limits(ctx.job)["calls"]
    if remaining is not None and ctx.job.get("calls", 0) + required > remaining:
        raise BudgetSpent("Insufficient tool calls for a probe and its paired retreat. Use /extend to increase the budget.")


def _pair(ctx, arm, T_base_probe, T_base_retreat, contact, options):
    # Two moves plus a pose read and optional contact sample at each end.
    _reserve_pair(ctx, 6 if isinstance(contact, str) else 4)
    probe = ctx.call("move_l", arm=arm, T_base_tcp=T_base_probe, **options)
    if probe["state"] != "COMPLETED":
        return dict(probe_receipt=probe, retreat_receipt=None, gaps=["probe_not_completed"])
    pressed = _initial(ctx, lambda: _sample(ctx, arm, contact, "probe", probe))
    retreat = ctx.call("move_l", arm=arm, T_base_tcp=T_base_retreat, **options)
    returned = _sample(ctx, arm, contact, "return", retreat)
    return _result(probe, pressed, retreat, returned, T_base_retreat)


def _result(probe, pressed, retreat, returned, T_base_retreat):
    gaps = pressed["gaps"] + returned["gaps"]
    released = returned["contact"] is False and retreat["state"] == "COMPLETED"
    if pressed["contact"] is not True:
        gaps.append("contact_not_observed")
    if not released:
        gaps.append("release_not_observed")
    error_m = None
    if "T_base_tcp" in returned:
        delta = np.asarray(returned["T_base_tcp"])[:3, 3] - np.asarray(T_base_retreat)[:3, 3]
        error_m = float(np.linalg.norm(delta))
    return dict(probe_receipt=probe, retreat_receipt=retreat, probe=pressed, returned=returned,
                contact_observed=pressed["contact"] is True, release_observed=released,
                retreat_error_m=error_m, virtual=pressed["virtual"], gaps=gaps)


def probe_sim(ctx, arm, T_base_probe, T_base_retreat, contact, candidate_poses=(),
              min_normal_n=None, max_lateral_n=None, **options):
    """Probe, sample contact, retreat and verify release. Supply a read-only tool or simulated spring
    parameters for contact. In simulation, supply up to three additional candidate_poses.
    Once release is confirmed, select an untried pose using lateral feedback. Check normal force
    against min_normal_n and lateral force magnitude against max_lateral_n.
    """
    if not providers(ctx.cell.inventory, ctx.cell.backend, "simulation"):
        raise ValueError("probe_sim supports simulation only. Hardware requires synchronised contact feedback and a dedicated retreat controller.")
    if ctx.job["task"].get("constraints", {}).get("quality_before_motion"):
        raise ValueError("Cannot run probe_sim because a fresh image for verification before retreat is not guaranteed during contact")
    if isinstance(contact, str):
        if ctx.session.resolve(contact)["writes"] or contact not in ctx.session.catalog.pure:
            raise ValueError("Contact feedback requires a read-only sampling function without nested calls")
    else:
        # Reject incomplete models before the first command.
        if not np.isscalar(contact["plane_z_m"]) or not np.isfinite(contact["plane_z_m"]):
            raise ValueError("invalid plane_z_m")
        _limit(float(contact["stiffness_n_m"]))
        if "center_xy_m" in contact:
            xy = np.asarray(contact["center_xy_m"], dtype=float)
            if xy.shape != (2,) or not np.isfinite(xy).all():
                raise ValueError("invalid center_xy_m")
            _limit(float(contact["lateral_stiffness_n_m"]))
    return _trials(ctx, T_base_probe, T_base_retreat, candidate_poses, min_normal_n, max_lateral_n,
                   lambda attempt, goal, retreat: _pair(attempt, arm, goal, retreat, contact, options))


def _guarded_pair(ctx, arm, goal, retreat):
    # The station controller guards BOTH standard, journaled moves. Its watchdog
    # must remain effective on process loss and hold on loss of sensor feedback.
    _reserve_pair(ctx, 2)
    log = ctx.session.log
    pending = log.outstanding(ctx.cell.id)
    if pending:
        raise Unresolved(log._receipt(pending))
    prior = ctx.job.get("pending_contact_path")
    if (log.has_dispatched_child(ctx.job["id"], ctx.path)
            or prior and log.has_dispatched_child(ctx.job["id"], prior)):
        # A new controller session cannot attest to an interrupted contact cycle.
        return dict(gaps=["interrupted_contact_probe"])
    if log.motion_lock(ctx.cell.id) or log.load(ctx.job["id"])["signal"]:
        return dict(gaps=["contact_probe_blocked"])
    spec = ctx.cell.inventory.devices[arm]["guarded_contact"]
    speed = spec["speed_percent"]
    with ctx.cell.backend.guarded_contact(arm=arm, T_base_probe=goal, T_base_retreat=retreat,
                                          speed_percent=speed) as controller:
        if read_contact(ctx, controller, arm, "before")["contact"]:
            return dict(gaps=["initial_contact_not_clear"])
        # A changed plan may receive a new path. Persist the original path
        # before dispatch so that a controller/process failure cannot reset it.
        ctx.job["pending_contact_path"] = ctx.path
        ctx.session._checkpoint(ctx.job)
        probe = ctx.call("move_l", arm=arm, T_base_tcp=goal, speed_percent=speed)
        pressed = read_contact(ctx, controller, arm, "probe", probe)
        back = ctx.call("move_l", arm=arm, T_base_tcp=retreat, speed_percent=speed)
        returned = read_contact(ctx, controller, arm, "return", back)
    result = _result(probe, pressed, back, returned, retreat)
    if result["release_observed"]:
        del ctx.job["pending_contact_path"]
        ctx.session._checkpoint(ctx.job)
    return result


def probe_contact(ctx, arm, T_base_probe, T_base_retreat, candidate_poses=(),
                  min_normal_n=None, max_lateral_n=None):
    """Probe under controlled contact on hardware, retreat and measure release. Requires an independent
    protective controller and a calibrated force sensor. Supply explicit candidate poses only.
    The acceptance thresholds min_normal_n and max_lateral_n do not replace controller limits.
    """
    inv = ctx.cell.inventory
    key = inv.choose("arm", arm)
    if key not in providers(inv, ctx.cell.backend, "guarded_contact"):
        return dict(gaps=["missing_guarded_contact"], arm=key)
    task = ctx.job["task"]
    if task.get("constraints", {}).get("quality_before_motion") is not None:
        raise ValueError("Cannot run probe_contact because a fresh image for verification before retreat is not guaranteed during contact")
    policy = ctx.cell.config.get("feedback_monitor", {})
    if (ctx.cell.config.get("motion_checks", {}).get("enabled") is not True
            or policy.get("enabled") is not True
            or any(policy.get(k) != v for k, v in task.get("feedback_monitor", {}).items())):
        raise ValueError("probe_contact requires workcell motion checks and the original workcell feedback policy without task overrides")
    _validate(policy, "move_l")
    return _trials(ctx, T_base_probe, T_base_retreat, candidate_poses, min_normal_n, max_lateral_n,
                   lambda attempt, goal, retreat: _guarded_pair(attempt, key, goal, retreat))


def _trials(ctx, T_base_probe, T_base_retreat, candidate_poses, min_normal_n, max_lateral_n, run_pair):
    _limit(min_normal_n)
    _limit(max_lateral_n)
    goals = _poses(T_base_probe, candidate_poses)
    retreat = _poses(T_base_retreat, ())[0].tolist()
    prior = ctx.job.setdefault("probe_trials", {}).setdefault(ctx.path, [])
    index = prior[-1]["next"] if prior else 0
    while True:
        trial = run_pair(_attempt(ctx, index), goals[index].tolist(), retreat)
        trial.update(candidate=index, previous_trials=list(prior))
        if not trial.get("release_observed") or trial["probe"]["gaps"] or trial["returned"]["gaps"]:
            return trial
        measured = trial["probe"]
        feedback = measured.get("reading", measured)
        for limit, field in ((min_normal_n, "normal_n"), (max_lateral_n, "lateral_n")):
            if limit is None:
                continue
            force = feedback.get(field)
            if force is None or not np.isfinite(force).all():
                trial["gaps"].append("missing_" + field)
                return trial
            if field == "normal_n" and force < limit:
                trial["gaps"].append("min_normal_n")
            if field == "lateral_n" and np.linalg.norm(force) > limit:
                trial["gaps"].append("max_lateral_n")
        tried = {index, *(attempt["candidate"] for attempt in prior)}
        remaining = [i for i in range(len(goals)) if i not in tried]
        if not trial["gaps"] or not remaining or ctx.session.log.load(ctx.job["id"])["signal"]:
            return trial
        shift = feedback.get("suggested_delta_xy_m")
        if shift is not None and (np.shape(shift) != (2,) or not np.isfinite(shift).all()):
            trial["gaps"].append("invalid_contact_direction")
            return trial
        estimate = goals[index][:2, 3] + (np.asarray(shift) if shift is not None else 0.)
        next_index = min(remaining, key=lambda i: np.linalg.norm(goals[i][:2, 3] - estimate))
        prior.append(dict(candidate=index, next=next_index, contact=trial["contact_observed"],
                          action_id=trial["probe_receipt"]["action_id"], gaps=trial["gaps"]))
        ctx.event("recovery", strategy="adjust_probe", reason=", ".join(trial["gaps"]),
                  candidate=next_index)
        ctx.session._checkpoint(ctx.job)
        index = next_index


def register(catalog):
    catalog.register("reframe_sim", context=True, kind="skill",
                     dependencies=("capture", "measure_region", "adjust_view", "capture_after_move"))(reframe_sim)
    catalog.register("probe_sim", "contact_probe", context=True, kind="skill", requires=("simulation",),
                     effect_aliases=("probe_sim",), dependencies=("move_l", "get_end_pose"))(probe_sim)
    catalog.register("probe_contact", "contact_probe", context=True, kind="skill",
                     requires=("guarded_contact",), dependencies=("move_l",))(probe_contact)
