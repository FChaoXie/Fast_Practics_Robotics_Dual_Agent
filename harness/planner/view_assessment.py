"""Read-only assessment of an explicitly proposed optical pose. No hardware calls."""
from __future__ import annotations

import numpy as np

from harness.runtime.observations import current


def _live_facts(session, job, names):
    epoch = session.log.latest_action(session.cell.id)
    for key, node in reversed(list(job.get("fact_nodes", {}).items())):
        if (node.get("tool") not in names or node.get("stale_input") or node.get("alias")
                or node.get("run_epoch") != job.get("run_epoch")
                or node.get("calibration") != session.cell.revision or node.get("epoch") != epoch
                or not current(job, key)):
            continue
        row = job["facts"][key]
        if isinstance(row, dict) and not row.get("gaps") and not row.get("stale"):
            yield key, node, row


def _joint_inputs(session, job, arms):
    inputs = {}
    for key, node, row in _live_facts(session, job, {"get_joints", "get_robot_state"}):
        for arm in arms:
            sample = row.get(arm, row)
            if not isinstance(sample, dict) or arm != sample.get("arm") or arm in inputs:
                continue
            q = sample.get("q_rad" if node["tool"] == "get_joints" else "q")
            if q is not None:
                inputs[arm] = (key, q)
    return inputs


def _camera_states(session, job, host, camera):
    """Current extrinsics may be known even when the target cannot be detected."""
    from harness.perception.active_view import pose
    names = {"capture_keyframe", "find_object", "measure", "inspect", "probe_view", "activate_observe"}
    for _, node, row in _live_facts(session, job, names):
        obs = row.get("measurement", row)
        if (isinstance(obs, dict) and obs.get("camera") == camera and obs.get("arm") == host
                and obs.get("frame_id") and session._latest_exposures.get(camera) == obs["frame_id"]
                and obs.get("T_base_camera") is not None):
            yield pose(obs["T_base_camera"]), node, obs
    for _, _, row in _live_facts(session, job, {"get_robot_state", "get_end_pose"}):
        sample = row.get(host, row)
        if not isinstance(sample, dict) or sample.get("arm") != host:
            continue
        tcp = sample.get("base_T_tcp", sample.get("T_base_tcp"))
        if tcp is not None:
            try:
                mount = pose(session.cell.frames.lookup(host + "_tcp", camera))
            except LookupError:
                continue
            yield pose(tcp) @ mount, {}, {}
            break


def fresh_camera_state(session, job, host, camera):
    """For a resumed request, an earlier session's poses never count."""
    return next(_camera_states(session, job, host, camera), None) is not None


def _preview(session, job, camera, host, goal, args):
    """Preview exactly the supplied movement with measured seeds and configured limits."""
    from harness.motion.motion_planner import check_motion
    from harness.perception.active_view import pose
    cell = session.cell
    inventory = cell.inventory
    if not inventory.guarded_dispatch and not inventory.devices[host].get("kinematics"):
        return dict(preview="unavailable", collision_checked=False)
    arms = inventory.candidates("arm") if inventory.inter_arm else [host]
    samples = _joint_inputs(session, job, arms)
    if missing := sorted(set(arms) - samples.keys()):
        return dict(status="needs_input", reason="missing_joint_feedback", need_joints=missing)
    try:
        mount = pose(cell.frames.lookup(camera, host + "_tcp"))
    except LookupError:
        return dict(status="needs_input", reason="missing_wrist_extrinsics")
    nearby = dict(args.get("nearby") or {})
    if {"_guard", "peer_q_rad"} & nearby.keys():
        return dict(status="rejected", reason="inter_arm_override_forbidden")
    if "seed_rad" in nearby:
        nearby["seeds_rad"] = [nearby.pop("seed_rad"), *nearby.get("seeds_rad", [])]
    limits = {**inventory.motion_checks.get("trajectory", {}),
              **job.get("task", {}).get("constraints", {}).get("trajectory", {})}
    for k in ("max_joint_step_rad", "times_s", "max_speed_rad_s", "max_acceleration_rad_s2"):
        if k in limits:
            nearby[k] = limits[k]
    if "times_s" in nearby:
        nearby["samples"] = len(nearby["times_s"])
    peer = next((arm for arm in arms if arm != host), None)
    # Never call check_motion with seed_rad=None. That path reads the device.
    result = check_motion(cell, host, "move_l", dict(T_base_tcp=goal @ mount),
                          seed_rad=samples[host][1], peer_q_rad=samples[peer][1] if peer else None, **nearby)
    checked = result.get("collision_checked") is True
    preview = dict(preview="geometry", collision_checked=checked, inputs=[v[0] for v in samples.values()])
    preview.update({k: result[k] for k in ("distinct_targets", "seed_attempts", "first_failed_path") if k in result})
    if result.get("gaps") or result.get("reachable") is not True:
        failure = next((c for c in result.get("candidates", ()) if c.get("gaps")), {})
        return dict(preview, status="preview_failed", reason=(result.get("gaps") or ["unreachable"])[0],
                    path_gaps=failure.get("gaps", []), failed_sample=failure.get("failed_sample"))
    if inventory.inter_arm and not checked:
        return dict(preview, status="preview_failed", reason="inter_arm_unchecked")
    if result.get("selected", 0):
        # An alternative path to another goal has no claim on the same view.
        return dict(preview, status="needs_input", reason="reassess_changed_view")
    path = result.get("trajectory") or {}
    return dict(preview, margin_rad=path.get("margin_rad"), path_length_rad=path.get("path_length_rad"),
                inter_arm_distance_m=(result.get("inter_arm") or {}).get("min_distance_m"))


def _view(session, job, state, host, camera, goal, target):
    """Predict only relative change. Visibility and measurement success remain unknown."""
    from harness.perception.active_view import pose, relative_view_change
    from harness.runtime.physical_state import decision
    baseline = job.get("grasp_baselines", {}).get(host, {})
    carried = baseline.get("target")
    instance = state.get("instance_id")
    carried_id = carried.get("instance_id") if isinstance(carried, dict) else None
    record = job.get("visual_instances", {}).get(carried_id, {})
    same = (target is not None and carried == target
            or instance and carried_id == instance
            or state.get("target_id") and state["target_id"] in
            (baseline.get("target_id"), record.get("target_id"), carried))
    if same and (decision(job, host) or baseline.get("lift")):
        # The camera and object share a rigid transform. A different camera
        # observing a carried-object reorientation requires a separate plan.
        return dict(status="rejected", reason="co_moving_camera", relative_change=False)
    current_pose = False
    for base, node, obs in _camera_states(session, job, host, camera):
        current_pose = True
        if np.allclose(base, goal, rtol=0, atol=1e-9):
            return dict(status="rejected", reason="unchanged_view", relative_change=False)
        if (not state.get("target_id") or node.get("target_id") != state["target_id"]
                or instance and (obs.get("instance_ref") or {}).get("instance_id") != instance):
            continue
        if obs.get("T_base_object") is not None:
            obj = pose(obs["T_base_object"])
        elif obs.get("point_base_m") is not None:
            obj = np.eye(4)
            obj[:3, 3] = obs["point_base_m"]
        else:
            continue
        change = relative_view_change(base, goal, obj, obj)
        if change["depth_m"] <= 0:
            return dict(status="rejected", reason="target_behind_camera", relative_change=change)
        return dict(relative_change=change)
    pending = job.get("pending_probe_request") or job.get("viewpoint_request") or {}
    if not current_pose and (state.get("refresh_required") or pending.get("refresh_required")):
        return dict(status="needs_input", reason="refresh_camera_pose", need_camera=camera, need_robot_state=[host])
    return {}


def assess(session, job, state, host, camera, goal, args):
    assessment = _view(session, job, state, host, camera, goal, args.get("target"))
    if not assessment.get("status"):
        assessment.update(_preview(session, job, camera, host, goal, args))
    return dict(assessment, camera=camera, arm=host)
