"""Identify a failing operation independently of its containing plan or skill."""
from __future__ import annotations

import re

from harness.planner.exploration import digest
from harness.planner.feature_progress import objective
from harness.runtime.journal import compact
from harness.planner.progress import tool_stage


def path_of(job):
    return job.get("paths", {}).get(str(job["position"]), f"v{job['version']}/{job['position']}")


def operator_incident(job, stage):
    """A command's retries share the same stage budget, even if the symptom changes."""
    scope = job.get("operator_scope", {})
    if (scope.get("question") and scope.get("version") == job.get("version") and
            (scope.get("path") == path_of(job) or
             scope.get("verification") and job["position"] == len(job["steps"]))):
        return digest(["operator", scope["question"], scope["path"], stage])


def _owner(step):
    """Keep an unresolved step across plan versions, but isolate different targets."""
    args = step.get("args", {})
    target = step.get("target_id") or args.get("target") or step.get("as")
    device = args.get("arm") or args.get("camera")
    owner = [compact(target), step.get("step_id") or step.get("tool"), device, step.get("scene")]
    if step.get("feature") or step.get("required_features"):
        owner.append([step.get("feature"), _features(step)])
    return owner


def _features(step):
    values = step.get("required_features")
    return sorted(k for k in values if isinstance(k, str)) if isinstance(values, (list, tuple)) else []


def _observation_issue(job, step, origin, stage, code, error):
    """A different provider, view or variable name is not a new localization problem."""
    if stage not in ("vision", "geometry", "capture"):
        return
    if code in ("motion_check", "controller_not_reached", "quality"):
        return
    args = step.get("args", {})
    target = step.get("target_id") or origin.get("target_id") or args.get("target")
    if not target and stage != "capture":
        return
    feature = _features(step) or [
        gap.split(":", 1)[1].strip() for gap in error.split(",") if gap.strip().startswith("missing_feature:")]
    scope = objective(job, step)
    if scope:
        # A changed exposure or a successful auxiliary motion invalidates measurements,
        # but does not replenish the allowance for the still-unresolved feature.
        return digest(["feature", stage, scope[0],
                       args.get("criteria"), step.get("scene"), job.get("task", {}).get("scene"),
                       job.get("completion_criteria"), job.get("task", {}).get("verification")])
    if origin.get("deterministic") or code == "stale_reference":
        return
    return digest(["observation", stage, target, feature, args.get("criteria"), step.get("scene"),
                   job.get("task", {}).get("scene"), job.get("last_action_id")])


def _path_failure(job, step, observation):
    """A changed IK initializer is not a new Cartesian path."""
    args = step.get("args", {})
    destination = args.get("args", args)
    if not isinstance(destination, dict):
        destination = {}
    target = destination.get("T_base_tcp", destination.get("q_rad"))
    if isinstance(target, str) and target.startswith("$"):
        from harness.registry.catalog import substitute
        try:
            target = substitute(target, job.get("facts", {}))
        except (LookupError, ValueError, TypeError):
            pass
    result = observation if isinstance(observation, dict) else {}
    candidates = result.get("candidates") or [result.get("first_failed_path") or result]
    records = {}
    for item in candidates:
        if not isinstance(item, dict):
            continue
        route = [args.get("arm"), args.get("operation", "move_l"), target, job.get("last_action_id"),
                 item.get("delta_m"), item.get("rotvec_rad")]
        records[digest(route)] = {k: item[k] for k in ("failed_sample", "gaps", "collision_checked",
                                                       "delta_m", "rotvec_rad", "seed_attempts",
                                                       "failed_sample_seed_attempts") if k in item}
    counts = {k: result[k] for k in ("distinct_targets", "seed_attempts") if k in result}
    return dict(counts, goal=compact(target), routes=records, search_truncated=result.get("search_truncated", False),
                instruction="Only these paths failed. Check a different waypoint, segmented path or permitted "
                            "goal. Preserve the grasp, authorization and tolerances. Preview the complete path.")


def _category(error, origin, catalog, step_tool):
    kind = origin.get("exception", "")
    if "prompt_too_long" in error:
        origin["deterministic"] = True
        return "vision", "prompt_too_long", (
            "Shorten the segmentation prompt without changing target_id, instance, camera or box.")
    if ((error == "missing_grasp_baseline" and origin["tool"] in ("check_holding", "probe_lift"))
            or (error == "missing_grasp_observation" and origin["tool"] == "verify_grasp")):
        # A composite (e.g. grasp_object) can take a new device reading on
        # re-entry. Repeating the standalone summary cannot collect evidence.
        if step_tool == origin["tool"]:
            origin["deterministic"] = True
        return tool_stage(catalog, origin["tool"]), error, (
            "verify_grasp only summarizes existing evidence. For a prior successful trial close, "
            "use check_holding on the same arm and original target to recheck contact and vision. "
            "Only a valid candidate permits probe_lift. If absent, preserve the gripper state and "
            "report the missing evidence. Never substitute a raw motion or another close.")
    if "controller_not_reached" in error or "controller_not_reached" in origin.get("detail", ""):
        return "motion", "controller_not_reached", (
            "Read controller feedback. A changed pose cannot resolve controller readiness. "
            "Do not resend, reset, enable or bypass the dispatch check.")
    if kind == "MotionCheckGap" or error.startswith("MotionCheckGap:"):
        if any(reason in error for reason in ("no_feasible_candidate", "ik_solution_not_found",
               "joint_limits_exceeded", "joint_step_exceeded", "inter_arm_collision")):
            origin["deterministic"] = True
            return "motion", "infeasible_motion", "Change the candidate within task constraints and check the full path."
        return "motion", "motion_check", "Inspect the rejected motion check and receipt before changing the plan."
    if error.startswith("QualityGap:"):
        if origin.get("deterministic") or "requires explicit criteria" in error:
            origin["deterministic"] = True
            return "vision", "invalid_quality_input", "Correct the quality-check input without relaxing the criteria."
        return "vision", "quality", "Refresh the observation and repeat the original quality condition."
    if (kind == "StaleReference" or "StaleReference:" in error or "selection_unresolved:" in error
            or re.search(r"\b(?:stale_frame|stale_reference|box_frame_changed)\b", error)):
        origin["deterministic"] = True
        return "vision", "stale_reference", (
            "Rebind to the verified physical target on the current frame. Use the selected mask, "
            "never a previous frame's array index. Refresh dependent measurements together.")
    if error.startswith("ImagePayloadTooLarge:"):
        return "tool", "image_payload", "Split the existing image batch. Do not recapture or resend the same payload."
    stage = tool_stage(catalog, origin["tool"])
    if re.search(r"\bmissing_depth\b", error):
        return stage, "missing_depth", (
            "Depth is missing at the selected sample. Use another supported measurement or a new view. "
            "Keep inferred points distinct from measured depth.")
    if re.search(r"\b(?:missing_dependency|missing_condition)\b", error):
        origin["deterministic"] = True
        return stage, "missing_dependency", "Refresh the missing source before evaluating its dependents."
    code = kind or error.split(":", 1)[0].split(",", 1)[0][:80]
    if origin.get("deterministic"):
        return stage, code, "Change the inputs, binding or method. Repeating the same computation cannot help."
    return stage, code, "Inspect the leaf failure and try a different observation or method if it persists."


def make_failure(job, catalog, step, error, value, *, preview=False):
    """Keep a compact, serializable explanation for the supervisor, planner and journal."""
    name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
    origin = dict(job.get("failure_origin") or dict(tool=name))
    if not preview:
        job.pop("failure_origin", None)
    origin.setdefault("path", path_of(job))
    error_type = error.split(":", 1)[0]
    if error_type in ("IndexError", "KeyError", "TypeError", "ValueError", "StaleReference", "ImagePayloadTooLarge"):
        origin.setdefault("exception", error_type)
        origin["deterministic"] = True
    if "repeated_failure:" in error:
        origin["deterministic"] = True
        original = error.split("repeated_failure:", 1)[1].strip()
        origin["exception"] = original.split(":", 1)[0]
    stage, code, hint = _category(error, origin, catalog, name)
    arm = re.search(r"inter_arm_feedback:([^:, ]+):", error)
    if arm:
        origin["device"] = arm[1]
    device = origin.get("device") or origin.get("arm")
    if code == "controller_not_reached" and not device:
        device = job.get("last_motion_check", {}).get("arm") or step.get("args", {}).get("arm")
        if device:
            origin["device"] = device
    owner = _owner(step)
    target, operation, binding, scene = owner[:4]
    incident = (operator_incident(job, stage) or _observation_issue(job, step, origin, stage, code, error)
                or digest([stage, code, target or operation, device or binding, scene]))
    previous = job.get("failure", {})
    extra = {}
    if code == "stalled_observation":
        guidance = job.get("probe_guidance", {})
        prior = previous if previous.get("incident_id") == incident else {}
        recorded = job.get("recovery_incidents", {}).get(incident, {})
        root = prior.get("root_error") or prior.get("error") or guidance.get("original_error") or recorded.get("root_error")
        extra.update(stalled_observation=True, same_input_blocked=True)
        if isinstance(root, str) and root and root != "stalled_observation":
            extra["root_error"] = root
            root_category = _category(root, dict(tool=name), catalog, name)[1]
            extra["root_category"] = root_category
        else:
            root_category = None
        extra["view_recoverable"] = bool(
            root_category not in ("stale_reference", "missing_dependency")
            and (guidance.get("view_recoverable") or root_category == "missing_depth"))
        origin["deterministic"] = not extra["view_recoverable"]
    elif code == "missing_depth":
        extra.update(view_recoverable=True, same_input_blocked=True)
    if name in ("check_motion", "plan_nearby") and any(
            k in error for k in ("no_feasible_candidate", "ik_solution_not_found", "inter_arm_clearance",
                                "joint_limits_exceeded", "joint_step_exceeded", "inter_arm_collision")):
        extra.update(path_failure=_path_failure(job, step, value), same_input_blocked=True)
        hint = extra["path_failure"]["instruction"]
    repeated = (previous.get("same_error", 0) if previous.get("incident_id") == incident
                and previous.get("error") == error else 0)
    deterministic = bool(origin.get("deterministic")) and code not in ("quality", "motion_check")
    if not preview and deterministic and name in catalog.pure:
        job.setdefault("read_methods_tried", [name])
    if stage in ("vision", "capture", "geometry"):
        rows = job.get("recovery_incidents", {}).get(incident, {}).get("attempted_reads", [])
        attempts = list(rows)
        source = value.get("camera") if isinstance(value, dict) else None
        row = dict(tool=origin["tool"], camera=origin.get("camera") or source or step.get("args", {}).get("camera"),
                   reason=code)
        if row not in attempts:
            attempts.append(row)
    else:
        attempts = []
    return dict(step=step, error=error, observation=None if preview else compact(value), recovery_stage=stage,
                attempted_reads=attempts[-12:],
                same_error=repeated+1, severity="strict" if repeated else "warning",
                origin=origin, category=code, strategy_hint=hint, deterministic=deterministic,
                incident_id=incident, owner=owner, **extra)


def resolve_incident(job, step):
    """Do not release the allowance of another unresolved step on an unrelated success."""
    owner = _owner(step)
    scope = objective(job, step)
    state = {}
    if scope:
        state = job.get("feature_progress", {}).get(scope[0], {})
        if state and not state.get("satisfied"):
            return
    active = job.get("recovery_incidents", {})
    for key, row in list(active.items()):
        same_feature = state.get("satisfied") and key == _observation_issue(job, step, {}, row["stage"], "", "")
        if same_feature or row["owner"] == owner:
            del active[key]
            if job.get("repair_ids", {}).get(row["stage"]) == key:
                job["repair_ids"].pop(row["stage"])
                job["repairs"].pop(row["stage"], None)
