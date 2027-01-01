"""Action-bound grasp reports and independent observations, separate from device proof."""
from __future__ import annotations

from copy import deepcopy
from time import monotonic

from harness.analysis.recommendation import context as suggestions
from harness.operator.directives import active_policy

from harness.planner.advice import active_advice, operator_instruction
from harness.planner.planning_context import current_summary
from harness.skills.compat_tools import image_upload_allowed
from harness.runtime.execution import Invocation, observation_only
from harness.resilience.failure_context import path_of
from harness.grasp.grasp_recovery import completed_lift, pending_close
from harness.runtime.journal import compact
from harness.planner.probe_contract import readonly
from harness.planner.planning import ModelPlanner, english_prompt, readonly_reply
from harness.planner.progress import BudgetSpent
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
    """A diagnostic record may outlive its geometry, never its closure."""
    report = job.get("holding_report")
    if not report or report.get("calibration") != session.cell.revision:
        return None
    from harness.runtime.physical_state import accepted
    row = accepted(session, job, report.get("arm"))
    if row and all(row.get(key) == report.get(key) for key in ("path", "action_id", "target", "close_id", "source")):
        return report
    if (report.get("accepted") or report.get("source") in ("operator", "model")
            or report.get("epoch") != session.log.latest_action(job["cell"])):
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


def accepted_report(session, job):
    """A current operator/model decision usable by the next operation."""
    from harness.runtime.physical_state import usable
    report = active_report(session, job)
    if report and usable(session, job, report["arm"]):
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


def _request_steps(supervisor, job, report, *, recovery=None):
    """Ask for observations only. Never install another plan over the failed operation."""
    session, advisor = supervisor.session, supervisor.advisor
    if (advisor is None or session.log.load(job["id"])["signal"] or not active_report(session, job)
            or session.log.outstanding(job["cell"]) or session.log.motion_lock(job["cell"])):
        return []
    specs = observation_tools(session, job)
    history = dict(holding_report=deepcopy(report), read_only=True, human_advice=active_advice(job),
                   remaining=deepcopy(job["steps"][job["position"]+1:]),
                   roles=session.cell.inventory.resolve_roles())
    context = dict(recovery or {})
    images = context.pop("images", [])
    allowed = image_upload_allowed(job, session.cell)
    history.update(observation_recovery=context, images=images if allowed else [],
                   image_upload_allowed=allowed, diagnosis=report.get("diagnosis", {}))
    history["operator_instruction"] = operator_instruction(job)
    if policy := active_policy(session.catalog, job):
        history["operator_tool_policy"] = policy
    for key in ("parameter_overrides", "holding_decisions", "operator_localization", "operator_update"):
        if job.get(key):
            history[key] = deepcopy(job[key])
    history["current_task_summary"] = current_summary(job)
    from harness.planner import request_log
    with request_log.attempt(session, job, "repair", history, purpose="independent",
                             model=getattr(advisor, "model", None)):
        record = suggestions.attach(session, job, history, "independent", specs)
        session._checkpoint(job)
        started = monotonic()
        if isinstance(advisor, ModelPlanner):
            from harness.planner.planning_context import capability_index
            from harness.planner.observation_policy import OBSERVATION_POLICY
            plan = readonly_reply(advisor.model, english_prompt(
                OBSERVATION_POLICY + "\n"
                "Preserve the reported grasp and original action. Diagnose the missing observations and plan "
                "independent measurements with stationary cameras. Latest human instructions take precedence. "
                "Use only live $names from observation_recovery.available or this plan. Other records are historical. "
                "Keep useful results and change failed methods. If the operator wrist has no better view, request "
                "the observer wrist for localization only, never for grasp review. The operator wrist can also help "
                "when the observer has no good view. Inspect observation_recovery.view_request and any attached "
                "alternate view first. Use capture_keyframe with arm set to the operator, then use this exposure's "
                "T_base_camera for operator-base geometry. Respect human camera constraints. Use "
                "discover_regions or measure_region on a fresh capture, or segment with box_xyxy from that same "
                "image. Never reuse a box on another image or treat a proposal as object identity or proof. "
                "No grasp, lift, contact check, motion, writes, settings, repeated confirmation or task verdict. "
                "Return JSON {steps:[{tool,args,as}]} using supplied tools only. If none apply return empty steps."),
                dict(task=request_log.task_view(job), history=history, tools=capability_index(specs)))
        else:
            plan = readonly(advisor.plan(request_log.task_view(job), specs, session.cell.inventory, history))
    suggestions.record_choice(session, job, record, plan, advisor, started)
    return plan.get("steps", []) if isinstance(plan, dict) else []


def accept(supervisor, job, binding, source, *, frame_id=None):
    """Record a decision once. Evidence recovery is independent of who reported it."""
    session = supervisor.session
    from harness.grasp.manipulation import promote_report
    from harness.runtime.physical_state import remember, decision_message
    old = active_report(session, job)
    if old and old["action_id"] == binding["action_id"] and old.get("source") in ("operator", source):
        return old
    proof = promote_report(session, job, binding, source)
    report = dict(binding, source=source, status="reported_held", frame_id=frame_id, accepted=True,
                  epoch=session.log.latest_action(job["cell"]), version=job["version"],
                  observations={}, physical_proof=False)
    report["message"] = decision_message(report, binding["arm"])
    if proof:
        report.update(physical_proof=True, status="held", frame_id=proof.get("frame_id"),
                      observation_id=proof["observation_id"],
                      message=f"Accepted {source} holding on {binding['arm']} with matching visual motion. "
                              "Continue without repeating the grasp, lift or confirmation.")
    remember(job, report)
    job["holding_report"] = report
    session.log.event(job["id"], "holding_report", **report)
    session._checkpoint(job)
    return report


def pending_report(session, job):
    report = active_report(session, job)
    if report and not report.get("physical_proof") and not accepted_report(session, job):
        return report


def _local_steps(session, job, report):
    """Use a queued read prefix, or refresh cameras from an interrupted observation plan."""
    steps = []
    for step in job["steps"][job["position"] + 1:]:
        if not independent(session, job, step.get("tool")):
            break
        steps.append(deepcopy(step))
    if steps:
        return steps
    # Legacy checkpoints contain compact metadata. Never reuse an old box,
    # image, mask index or generated pose on another exposure.
    cameras = set()
    for key, item in report.get("observations", {}).items():
        result = item.get("result")
        camera = result.get("camera") if isinstance(result, dict) else None
        if (item.get("tool") == "capture" and isinstance(camera, str) and camera not in cameras
                and independent(session, job, "capture")):
            steps.append({"tool": "capture", "args": {"camera": camera}, "as": key})
            cameras.add(camera)
    return steps


def recover(supervisor, job, report, *, steps=None, only_report=False):
    """Recover readings without advancing, replacing or overwriting the parent operation."""
    from harness.resilience.independent import observe
    session = supervisor.session
    original = job.pop("failure_origin", None)
    failure = job.get("failure", {})
    stage = job.get("manipulation", {}).get(report["path"], {})
    assessment = stage.get("latest_assessment", {})
    diagnosis = dict(action_id=report["action_id"], error=failure.get("error"),
                     assessment=assessment.get("assessment"), gaps=assessment.get("gaps", []),
                     previous_gaps=report.get("observation_gaps", []),
                     previous_error=report.get("observation_error"),
                     review=failure.get("review", {}).get("advice"))
    report["diagnosis"] = diagnosis
    session.log.event(job["id"], "holding_diagnosis", **diagnosis)
    try:
        if not only_report and pending_report(session, job):
            requested = isinstance(steps, list) and bool(steps)
            observe(supervisor, job, report, steps if requested else _local_steps(session, job, report),
                    request_steps=_request_steps if supervisor.advisor is not None else None,
                    require_plan=not requested)
    except BudgetSpent as exc:
        job["exhausted"] = exc.key
        report.update(observation_error=str(exc), observation_recovery=dict(status="budget"))
        session.log.event(job["id"], "budget_exhausted", key=exc.key, reason=str(exc))
    finally:
        job.pop("failure_origin", None)
        if original is not None:
            job["failure_origin"] = original
    state = report.get("observation_recovery", {})
    results = ", ".join(state.get("current", ())) or "none"
    message = (f"Retained {report['source']} holding report for {report['arm']}. "
               f"Current independent observations: {results}. No grasp or lift repeated. "
               "Physical holding evidence is still missing.")
    failed = report.get("observation_error") or ", ".join(report.get("observation_gaps", ()))
    cause = diagnosis.get("error")
    for detail in dict.fromkeys([cause, failed]):
        if detail:
            message += " " + str(detail)[:200].rstrip(".") + "."
    missing = [row.get("target_id") or row.get("args", {}).get("target")
               for row in state.get("pending_targets", {}).values()]
    labels = list(dict.fromkeys(item for item in missing if isinstance(item, str) and item))
    if labels:
        message += " Unresolved targets: " + ", ".join(labels)[:250] + "."
    if not only_report:
        message += " Restore the missing measurement or provide a different observation method."
        if report.get("phase") != "close":
            message += " Use 'recheck and continue' after the evidence changes."
        message += " No need to confirm holding again."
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
    elif ((previous.get("decision") == "holding_conflict" and previous.get("reply_to") == request["question"]
           and previous.get("prompt") == prompt) or
          (assessment.get("assessment") == "inconclusive" and assessment.get("contact") == "consistent"
           and previous.get("decision") != "holding_conflict")):
        report = accept(supervisor, job, binding, "operator")
        update.update(decision="reported_held", message=report.get("message", "Preserve the reported grasp."))
        job["operator_update"] = update
        session.log.event(job["id"], "operator_command", **update)
        # A completed lift with an inconclusive or conflicting view can be
        # measured again at its exact receipt path. A closure alone must never
        # start a new lift. Positive but unpaired samples need another method.
        refresh = (binding.get("phase") != "close" and binding["path"] == cursor
                   and failure.get("step", {}).get("tool") == "probe_lift"
                   and assessment.get("assessment") in ("contradicted", "inconclusive")
                   and state.get("recheck") == "lift_pending"
                   and not assessment.get("visual_support")
                   and not session.log.motion_lock(job["cell"]) and not session.log.outstanding(job["cell"]))
        if accepted_report(session, job) or refresh:
            request["mode"] = "execute"
            return None
        return supervisor._recover_report(job, report, operator_reply=True)
    else:
        from harness.resilience.recovery_review import describe_failure
        cause = failure.get("error") or ", ".join(assessment.get("gaps", [])) or "holding unverified"
        cause = describe_failure(cause, failure.get("observation")).rstrip(".")
        message = (f"Operator reports holding on {binding['arm']}. E reports {cause}. "
                   "Reply 'confirm holding' again to accept it. The decision preserves the recorded measurements "
                   "and completed actions. No repeated grasp or lift.")
        update.update(decision="holding_conflict", prompt=deepcopy(prompt), message=message)
    job["operator_update"] = update
    session.log.event(job["id"], "operator_command", **update)
    return session._finish(job, "WAITING_INPUT", update["message"], operator_reply=True)


def revoke(supervisor, job, request):
    """Withdraw a scoped decision without turning a correction into a motion command."""
    from harness.runtime.physical_state import decision
    from harness.grasp.manipulation import _grasp, _invalidate
    session = supervisor.session
    previous = job.get("operator_update", {})
    pending = previous.get("prompt", {}).get("trial") if previous.get("decision") == "holding_conflict" else None
    ctx = Invocation(session, job, path_of(job))
    arms = [arm for arm, state in job.get("grasp_baselines", {}).items()
            if _grasp(ctx, arm) is state and (decision(job, arm) or state.get("candidate") or state.get("lift"))]
    if pending:
        arms = [pending["arm"]]
    update = dict(mode="revoke_holding", question=request["question"], version=job["version"], path=path_of(job))
    if len(arms) != 1:
        update.update(decision="not_applied", message="No unique holding decision to revoke. No action issued.")
    else:
        arm = arms[0]
        state = job.get("grasp_baselines", {}).get(arm)
        if not state or (pending and state.get("action_id") != pending.get("close_id")):
            update.update(decision="not_applied", message="The original closure changed. No action issued.")
        else:
            _invalidate(ctx, arm, state, ["operator_reported_not_held"])
            state.setdefault("invalid_gaps", ["operator_reported_not_held"])
            if job.get("holding_report", {}).get("arm") == arm:
                job.pop("holding_report")
            row = decision(job, arm)
            if row:
                row.update(accepted=False, status="revoked", physical_proof=False)
            from harness.runtime.fact_store import FactStore
            store = FactStore(session, job)
            for key, value in list(job["facts"].items()):
                if (isinstance(value, dict) and value.get("arm") == arm and value.get("held") is True
                        and value.get("target") == state.get("target")):
                    store.invalidate(key)
            update.update(decision="revoked", arm=arm, close_id=state["action_id"],
                          message=f"Operator withdrew holding for {arm}. No action issued. Awaiting instructions.")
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
