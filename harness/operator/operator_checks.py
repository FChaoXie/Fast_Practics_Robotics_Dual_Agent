"""Offer one redundant plan check for omission without authorizing any device write."""
from __future__ import annotations

from harness.registry.catalog import substitute
from harness.planner.exploration import digest
from harness.runtime.journal import compact
from harness.runtime.observations import references
from harness.resilience.recovery import path_of


def _args(session, job, step):
    inv = session.cell.inventory
    bound = {**job.get("facts", {}), "task": job["task"], "roles": inv.resolve_roles(step.get("roles"))}
    return compact(substitute(step.get("args", {}), bound))


def _covered(session, job, check, following, first, second):
    inv = session.cell.inventory
    if check == "check_joint_limits":
        if inv.choose("arm", first["arm"]) != inv.choose("arm", second["arm"]):
            return False
        if following == "check_trajectory":
            return first["q_rad"] in second["path_rad"]
        return second["operation"] == "move_j" and first["q_rad"] == second["args"]["q_rad"]

    arm = inv.choose("arm", second.get("arm"), gripper=True)
    state = job.get("grasp_baselines", {}).get(arm, {})
    if (not state.get("action_id") or state.get("calibration") != session.cell.revision or
            "lift" in state or state.get("recheck") == "invalid" or
            second.get("target", state["target"]) != state["target"]):
        return False
    if check == "verify_grasp":
        # A summary of missing evidence can be replaced by a fresh measurement.
        for evidence in (first["feedback"], first.get("evidence") or {}):
            if (evidence.get("held") is False or evidence.get("gaps") or
                    evidence.get("arm", arm) != arm or evidence.get("target", state["target"]) != state["target"]):
                return False
        return True
    if inv.choose("arm", first.get("arm"), gripper=True) != arm:
        return False
    if first.get("target", state["target"]) != state["target"]:
        return False
    for key, default in (("camera", "camera"), ("width_m", "width_m"), ("contact_effort_nm", "threshold"),
                         ("grasp_offset_m", "offset")):
        if first.get(key, state.get(default)) != second.get(key, state.get(default)):
            return False
    return second["tolerance_m"] <= first.get("tolerance_m", state["tolerance_m"])


def offer(session, job):
    """Only the next independently specified tool may cover the current check."""
    pos = job["position"]
    remaining = job["steps"][pos:]
    if len(remaining) < 2 or job.get("quality_hold") or job.get("reobserve"):
        return None
    step, after = remaining[:2]
    check, following = step["tool"], after["tool"]
    pairs = {"verify_grasp": ("check_holding", "probe_lift"), "check_holding": ("probe_lift",),
             "check_joint_limits": ("check_trajectory", "check_motion")}
    if following not in pairs.get(check, ()):
        return None
    if any(job.get("tool_aliases", {}).get(name, name) != name for name in (check, following)):
        return None
    consumers = [remaining[1:], job["task"].get("verification"), job.get("completion_criteria"), job.get("probes")]
    if step.get("as", check) in references(consumers):
        return None
    try:
        first, second = _args(session, job, step), _args(session, job, after)
        if not _covered(session, job, check, following, first, second):
            return None
    except (LookupError, TypeError, ValueError, AttributeError):
        return None
    path = path_of(job)
    next_path = path_of(dict(job, position=pos + 1))
    if (session.log.has_receipt(job["id"], next_path) or
            session.log.has_dispatched_child(job["id"], next_path)):
        return None
    return dict(check=check, next_tool=following, version=job["version"], path=path, next_path=next_path,
                binding=digest([remaining[:2], first, second, job.get("fact_versions"),
                                job.get("grasp_baselines"), job.get("operator_localization")]))


def describe(item):
    return (f"Optional standalone check {item['check']} at {item['path']}. "
            f"{item['next_tool']} performs the check internally. "
            f"Reply 'confirm skip {item['check']}' to omit only that step and attempt "
            f"{item['next_tool']} once. All built-in checks still run.")


def omit(job, item):
    """Remove just the redundant step. Do not publish a result or move a receipt."""
    pos = job["position"]
    paths = job.get("paths", {})
    job["paths"] = {str(i - (i > pos)): paths.get(str(i), f"v{job['version']}/{i}")
                    for i in range(len(job["steps"])) if i != pos}
    job["steps"].pop(pos)
    job["version"] += 1
    job.pop("failure", None)
    job.setdefault("omitted_checks", []).append(item)
