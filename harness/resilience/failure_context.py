"""Identify a failing operation independently of its containing plan or skill."""
from __future__ import annotations

import re

from harness.planner.exploration import digest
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
    return [compact(target), step.get("step_id") or step.get("tool"), device, step.get("scene")]


def _category(error, origin, catalog, step_tool):
    kind = origin.get("exception", "")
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
    if kind == "StaleReference" or "StaleReference:" in error or "selection_unresolved:" in error:
        origin["deterministic"] = True
        return "vision", "stale_reference", (
            "Rebind to the verified physical target on the current frame. Use the selected mask, "
            "never a previous frame's array index. Refresh dependent measurements together.")
    if error.startswith("ImagePayloadTooLarge:"):
        return "tool", "image_payload", "Split the existing image batch. Do not recapture or resend the same payload."
    stage = tool_stage(catalog, origin["tool"])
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
    # Changing the alias, plan version or algorithm does not replenish a fault
    # for the same identified target. A separate camera binding is a new scope.
    target, operation, binding, scene = owner
    incident = operator_incident(job, stage) or digest([stage, code, target or operation, device or binding, scene])
    previous = job.get("failure", {})
    repeated = (previous.get("same_error", 0) if previous.get("incident_id") == incident
                and previous.get("error") == error else 0)
    deterministic = bool(origin.get("deterministic")) and code not in ("quality", "motion_check")
    if not preview and deterministic and name in catalog.pure:
        job.setdefault("read_methods_tried", [name])
    return dict(step=step, error=error, observation=None if preview else compact(value), recovery_stage=stage,
                same_error=repeated+1, severity="strict" if repeated else "warning",
                origin=origin, category=code, strategy_hint=hint, deterministic=deterministic,
                incident_id=incident, owner=owner)


def resolve_incident(job, step):
    """Do not release the allowance of another unresolved step on an unrelated success."""
    owner = _owner(step)
    active = job.get("recovery_incidents", {})
    for key, row in list(active.items()):
        if row["owner"] == owner:
            del active[key]
            if job.get("repair_ids", {}).get(row["stage"]) == key:
                job["repair_ids"].pop(row["stage"])
                job["repairs"].pop(row["stage"], None)
