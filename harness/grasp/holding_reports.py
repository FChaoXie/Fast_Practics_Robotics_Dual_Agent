"""Action-bound grasp reports and independent observations, separate from device proof."""
from __future__ import annotations

from copy import deepcopy
from time import monotonic

from harness.analysis.recommendation import context as suggestions
from harness.operator.directives import active_policy

from harness.planner.advice import active_advice
from harness.planner.planning_context import current_summary
from harness.registry.catalog import substitute
from harness.runtime.execution import Invocation, observation_only
from harness.resilience.failure_context import path_of
from harness.grasp.grasp_recovery import completed_lift, pending_close
from harness.runtime.journal import compact
from harness.planner.planning import ModelPlanner, english_prompt
from harness.planner.progress import charge_request
from harness.validation.verification import gaps_of


def pending_path(job):
    """Identify the failed inner trial, including through a wrapping skill."""
    cursor = path_of(job)
    stages = job.get("manipulation", {})
    failure = job.get("failure", {})
    obs = failure.get("observation") or {}
    if not isinstance(obs, dict):
        return None
    receipt = obs.get("receipt") or {}
    action_id = receipt.get("action_id") if isinstance(receipt, dict) else None
    origin = (failure.get("origin") or {}).get("path") or ""
    pending = job.get("steps", [])[job["position"]:job["position"]+1]
    candidates = []
    for path, stage in stages.items():
        lift = stage.get("lift") if isinstance(stage, dict) else None
        if not isinstance(lift, dict) or not lift.get("action_id") or lift.get("state") != "COMPLETED":
            continue
        if path == cursor:
            return path
        if not pending or failure.get("step") != pending[0]:
            continue
        arm = stage.get("before_lift", {}).get("arm")
        state = job.get("grasp_baselines", {}).get(arm, {})
        # A later skill can lose contact evidence in its own read, without
        # returning the original lift receipt in the failed observation.
        related = (state.get("lift_path") == path and state.get("recheck") == "lift_pending"
                   and obs.get("arm") == arm and obs.get("target") == state.get("target")
                   and obs.get("last_action_id") == lift["action_id"])
        if ((action_id and action_id == lift["action_id"]) or (not action_id and related) or
                (not action_id and path.startswith(cursor + ".") and
                 (origin == path or origin.startswith(path + ".")))):
            candidates.append(path)
    return candidates[0] if len(candidates) == 1 else None


def trial(session, job):
    path = pending_path(job)
    if not path:
        return pending_close(session, job)
    stage = job["manipulation"][path]
    before = stage.get("before_lift", {})
    arm = before.get("arm")
    state = job.get("grasp_baselines", {}).get(arm)
    if (not state or state.get("lift_path", path) != path or state.get("target") != before.get("target")
            or state.get("calibration") != session.cell.revision
            or before.get("calibration_version") != session.cell.revision
            or stage.get("lift_criteria", {}).get("close_id", before.get("last_action_id")) != state.get("action_id")):
        return None
    receipt = completed_lift(Invocation(session, job, path), arm, state, path, stage)
    if not receipt:
        return None
    return dict(path=path, arm=arm, target=state["target"], action_id=receipt["action_id"],
                close_id=state["action_id"], calibration=session.cell.revision)


def active_report(session, job):
    """An old report is never about a different closure, object, or physical scene."""
    report = job.get("holding_report")
    if (not report or report.get("epoch") != session.log.latest_action(job["cell"])
            or report.get("calibration") != session.cell.revision):
        return None
    state = job.get("grasp_baselines", {}).get(report.get("arm"), {})
    stage = job.get("manipulation", {}).get(report.get("path"), {})
    action = "close" if report.get("phase") == "close" else "lift"
    if (not state or not report.get("action_id") or stage.get(action, {}).get("action_id") != report["action_id"]
            or state.get("calibration") != report.get("calibration")
            or action == "lift" and (state.get("lift_path") != report.get("path")
                                     or stage.get("before_lift", {}).get("calibration_version") != session.cell.revision)
            or state.get("action_id") != report.get("close_id") or state.get("target") != report.get("target")
            or state.get("invalid_gaps") or (state.get("lift") and not report.get("physical_proof"))):
        return None
    return report


def independent(session, job, name, *, resolve_alias=True):
    """Use the registered capability graph, including aliases and nested tools."""
    if not isinstance(name, str):
        return False
    if resolve_alias:
        name = job.get("tool_aliases", {}).get(name, name)
    if name not in session.catalog.specs:
        return False
    spec = session.resolve(name)
    dependencies = session.catalog._closure(name)
    if (not spec["bound"] or not spec["retry_safe"] or spec["writes"]
            or "guarded_contact" in spec["resources"]):
        return False
    return not any((entry.canonical or key) in {"verify_grasp", "check_holding", "get_gripper_feedback",
                                               "get_robot_state"}
                   for key, entry in dependencies.items() if entry)


def observation_tools(session, job):
    return [spec for spec in session.search() if independent(session, job, spec["name"])]


def _request_steps(supervisor, job, report):
    """Ask for observations only. Never install another plan over the failed operation."""
    session, advisor = supervisor.session, supervisor.advisor
    if advisor is None:
        return []
    specs = observation_tools(session, job)
    history = dict(holding_report=deepcopy(report), read_only=True, human_advice=active_advice(job),
                   remaining=deepcopy(job["steps"][job["position"]+1:]),
                   roles=session.cell.inventory.resolve_roles())
    if policy := active_policy(session.catalog, job):
        history["operator_tool_policy"] = policy
    for key in ("parameter_overrides", "holding_decisions", "operator_localization", "operator_update"):
        if job.get(key):
            history[key] = deepcopy(job[key])
    history["current_task_summary"] = current_summary(job)
    charge_request(job, "repair")
    session.log.event(job["id"], "reasoning_request", request_kind="repair", purpose="independent")
    record = suggestions.attach(session, job, history, "independent", specs)
    session._checkpoint(job)
    started = monotonic()
    if isinstance(advisor, ModelPlanner):
        from harness.planner.planning_context import capability_index
        plan = advisor.model(english_prompt(
            "The grasp was reported held. Plan only independent observations of the destination "
            "and geometry with stationary cameras. Use the latest confirmed destination and human guidance. "
            "No grasp, contact check, motion, writes or task verdict. "
            "Return JSON {steps:[{tool,args,as}]}, using only the supplied tools. If none apply return empty steps."),
            dict(task=deepcopy(job["task"]), history=history, tools=capability_index(specs)))
    else:
        plan = advisor.plan(deepcopy(job["task"]), specs, session.cell.inventory, history)
    suggestions.record_choice(session, job, record, plan, advisor, started)
    return plan.get("steps", []) if isinstance(plan, dict) else []


def _observe(supervisor, job, report, steps):
    """Outputs are local to this detour. They cannot overwrite existing motion inputs."""
    session = supervisor.session
    local = {}
    with observation_only(session, independent=True):
        for index, step in enumerate(steps):
            if not isinstance(step, dict) or not independent(session, job, step.get("tool")):
                break
            if session.log.load(job["id"])["signal"] or not active_report(session, job):
                break
            name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
            key = step.get("as", step["tool"])
            if not isinstance(key, str) or key in local:
                break
            roles = session.cell.inventory.resolve_roles(step.get("roles"))
            args = substitute(step.get("args", {}), {**local, "task": job["task"], "roles": roles})
            reader = Invocation(session, job, f"{report['path']}.independent.{index}",
                                search_scope={"target_id": step.get("target_id")})
            output = reader.invoke(name, args)
            if gaps_of(output):
                report["observation_gaps"] = list(gaps_of(output))
                break
            local[key] = output
            report["observations"][key] = dict(tool=name, result=compact(output))


def accept(supervisor, job, binding, source, *, steps=None, frame_id=None, only_report=False):
    session = supervisor.session
    from harness.grasp.manipulation import promote_report
    from harness.runtime.physical_state import remember
    old = active_report(session, job)
    if old and old["action_id"] == binding["action_id"] and old.get("source") in ("operator", source):
        return old.get("message", "Holding already confirmed. Preserve the grasp.")
    proof = promote_report(session, job, binding, source)
    report = dict(binding, source=source, status="reported_held", frame_id=frame_id,
                  epoch=session.log.latest_action(job["cell"]), version=job["version"],
                  observations={}, physical_proof=False)
    if proof:
        report.update(physical_proof=True, status="held", frame_id=proof.get("frame_id"),
                      observation_id=proof["observation_id"],
                      message=f"Accepted {source} holding on {binding['arm']} with matching visual motion. "
                              "Continue without repeating the grasp, lift or confirmation.")
    remember(job, report)
    job["holding_report"] = report
    session.log.event(job["id"], "holding_report", **report)
    session._checkpoint(job)
    if proof:
        return report["message"]
    # A previous failure must stay bound to its original step even if a
    # dependency reports a gap while inspecting the destination.
    original = job.pop("failure_origin", None)
    try:
        if only_report:
            steps = []
        elif not steps:
            tail = job["steps"][job["position"]+1:]
            steps = tail if tail and independent(session, job, tail[0].get("tool")) else []
        if not only_report and not steps and source == "operator":
            steps = _request_steps(supervisor, job, report)
        if isinstance(steps, list):
            _observe(supervisor, job, report, steps)
    except Exception as exc:
        report["observation_error"] = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        job.pop("failure_origin", None)
        if original is not None:
            job["failure_origin"] = original
    results = ", ".join(report["observations"]) or "none"
    message = (f"Accepted {source} holding report for {binding['arm']}. Independent observations: {results}. "
               "No grasp or lift repeated. Physical holding evidence remains pending.")
    if report.get("observation_error") or report.get("observation_gaps"):
        message += " " + str(report.get("observation_error") or report["observation_gaps"])
    report["message"] = message
    session.log.event(job["id"], "holding_observations", **report)
    return message


def operator_report(supervisor, job, request):
    session = supervisor.session
    previous = job.get("operator_update", {})
    if previous.get("decision") == "confirm":
        return session._finish(job, "WAITING_INPUT", "Confirm or discard the pending settings first.",
                               operator_reply=True)
    binding = trial(session, job)
    stage = job.get("manipulation", {}).get(binding["path"], {}) if binding else {}
    assessment = stage.get("latest_assessment", {})
    state = job.get("grasp_baselines", {}).get(binding["arm"], {}) if binding else {}
    failure = job.get("failure", {})
    cursor = path_of(job)
    prompt = dict(trial=binding, version=job["version"], path=cursor, assessment=assessment,
                  epoch=session.log.latest_action(job["cell"]), criteria=stage.get("review_criteria"),
                  error=failure.get("error"))
    update = dict(mode="report_holding", question=request["question"], version=job["version"], path=cursor)
    accepted = active_report(session, job)
    if accepted and binding and accepted["action_id"] == binding["action_id"]:
        update.update(decision="reported_held", message=accepted.get("message", "Holding already confirmed."))
    elif state.get("invalid_gaps"):
        detail = ", ".join(state["invalid_gaps"])
        update.update(decision="not_applied", message=f"Grasp invalidated by {detail}. No action issued.")
    elif not binding or state.get("lift"):
        update.update(decision="not_applied", message="No matching unresolved lift for this report. No action issued.")
    elif (previous.get("decision") == "holding_conflict" and previous.get("reply_to") == request["question"]
          and previous.get("prompt") == prompt):
        message = accept(supervisor, job, binding, "operator")
        update.update(decision="reported_held", message=message)
        if job["holding_report"]["physical_proof"]:
            request["mode"] = "execute"
            job["operator_update"] = update
            session.log.event(job["id"], "operator_command", **update)
            return None
    else:
        from harness.resilience.recovery_review import describe_failure
        cause = failure.get("error") or ", ".join(assessment.get("gaps", [])) or "holding unverified"
        cause = describe_failure(cause, failure.get("observation")).rstrip(".")
        message = (f"Operator reports holding on {binding['arm']}. E reports {cause}. "
                   "Reply 'confirm holding' again to accept it. Matching visual motion permits continuation "
                   "of the plan. Otherwise only independent observations are allowed. No repeated grasp or lift.")
        update.update(decision="holding_conflict", prompt=deepcopy(prompt), message=message)
    job["operator_update"] = update
    session.log.event(job["id"], "operator_command", **update)
    return session._finish(job, "WAITING_INPUT", update["message"], operator_reply=True)


def child_binding(session, job):
    binding = trial(session, job)
    if not binding or binding.get("phase") == "close":
        raise ValueError("The nested lift no longer matches the grasp.")
    return binding


def review_child(session, job, bound):
    """Use the normal recovery loop but never run the parent during a child-only review."""
    if trial(session, job) != bound:
        raise ValueError("The completed child lift changed.")
    with observation_only(session):
        ctx = Invocation(session, job, bound["path"] + ".review")
        obs = ctx.invoke("check_holding", dict(arm=bound["arm"], target=bound["target"]))
    session.log.event(job["id"], "child_lift_review", path=bound["path"], output=obs)
    if bound.get("phase") == "close" and obs.get("candidate") is True and not gaps_of(obs):
        return obs, ""
    if obs.get("held") is not True or gaps_of(obs):
        return obs, ", ".join(gaps_of(obs)) or "missing_confirmed_holding"
    return obs, ""
