"""Recovery decisions based on effect, observations and completed substeps."""
from __future__ import annotations

from copy import deepcopy
from inspect import Parameter

from harness.planner.exploration import digest, eligible
from harness.operator.directives import active_policy, camera_conflict, conflict
from harness.resilience.failure_context import make_failure, operator_incident, path_of, resolve_incident
from harness.resilience.viewpoint import view_request
from harness.runtime.observations import references
from harness.planner.progress import BudgetSpent, check_request, stage_of
from harness.validation.verification import gaps_of


_CHANGE_VIEW = {"reference_not_found", "reference_ambiguous", "reference_conflict",
                "direction_conflict", "ambiguous_instance"}


def clarify(session, job, plan, *, managed, source="model", reason=None):
    """Treat a planner question as input to the same arbitration in both APIs."""
    question = plan.get("question") or "The revised plan contains no new steps. Please provide guidance."
    job.pop("planning", None)
    job.update(clarification=question, question_from=source,
               clarification_context=dict(blocker=deepcopy(plan.get("blocker") or {}),
                                          deferred=deepcopy(plan.get("deferred_blockers") or []),
                                          unchanged=reason == "unchanged_plan"))
    session.log.event(job["id"], "clarification", reason=question, source=source)
    result = session._finish(job, "RECOVERING", question)
    if managed:
        return result
    from harness.resilience.supervision import Supervisor
    advisor = session.planner if source == "model" else None
    return Supervisor(session, wait=False, advisor=advisor)._recover(job, result)


def defer(session, job, reminders):
    """Keep future dependencies as planning context only. They grant no authority."""
    for reminder in reminders:
        if not isinstance(reminder, dict) or reminder.get("scope") != "future":
            continue
        pending = job.setdefault("deferred_blockers", [])
        if reminder not in pending:
            pending.append(deepcopy(reminder))
            session.log.event(job["id"], "decision_deferred", blocker=reminder, phase=job.get("phase"))


def clear_request(job, plan=None, session=None):
    """Called only after validating a reply. Retain spent correction signatures."""
    job.pop("recovery_request", None)
    job.pop("repair_question", None)
    failure = job.get("failure", {})
    if failure.pop("contract_error", None):
        failure.pop("request_failed", None)
    if plan and session and plan.get("steps"):
        defer(session, job, [plan.get("blocker"), *plan.get("deferred_blockers", ())])


def mark_contract_failure(job, failure, exc):
    """Keep the original incident and correction budget when R breaks the reply contract."""
    from harness.planner.probe_contract import ProbeContractError
    if not isinstance(exc, ProbeContractError):
        return
    failure["contract_error"] = dict(code=exc.code, reason=exc.reason)
    job["recovery_request"] = dict(kind="correct_reply", code=exc.code,
                                   instruction="Correct the rejected reply. " + exc.reason)


def revision_key(job, failure):
    """Deduplicate a targeted correction across paraphrases, aliases and restarts."""
    request = job.get("recovery_request") or {}
    view = job.get("viewpoint_request") or {}
    if request:
        purpose = [request["kind"], request.get("code")]
    elif view and failure.get("stalled_observation"):
        purpose = ["viewpoint", view.get("request_id")]
    else:
        return
    step = failure.get("step") or {}
    return digest([purpose, job.get("phase"), step.get("target_id"), step.get("feature"),
                   job.get("last_action_id"), view.get("request_id"),
                   job.get("answered_question", {}).get("id"),
                   [row.get("id") for row in job.get("human_advice", ()) if row.get("status") == "active"]])


def has_dispatch(job, actions):
    prefix = path_of(job)
    return any((a["path"] == prefix or a["path"].startswith(prefix + "."))
               and a["state"] != "NOT_SENT" for a in actions)


def holding_review_arm(job):
    """A feedback-only summary can be repaired with an observation of the same lifted object."""
    failure = job.get("failure", {})
    step = failure.get("step", {})
    if step.get("tool") != "verify_grasp" or step.get("args", {}).get("evidence") is not None:
        return
    if failure.get("error") != "missing_grasp_observation":
        return
    feedback = (failure.get("observation") or {}).get("feedback") or {}
    arm, token = feedback.get("arm"), feedback.get("observation_id")
    if not isinstance(arm, str) or not isinstance(token, str):
        return
    proof = job.get("evidence", {}).get(token, {})
    state = job.get("grasp_baselines", {}).get(arm, {})
    if (proof.get("arm") == arm and proof.get("held") is None and "target" in state
            and state.get("lift_path") and state.get("recheck") != "invalid"
            and feedback.get("held_target", state["target"]) == state["target"]):
        return arm


def retryable(session, job, *, advisor=False, operator_mode=None):
    """Is there another compatible local observation at the pending cursor?"""
    if holding_review_arm(job):
        return True
    failure = job.get("failure", {})
    if (job.get("planning") or not job["steps"] or failure.get("assessment_attempted")
            or failure.get("deterministic") or failure.get("same_input_blocked")
            or failure.get("recovery_stage") == "planning"):
        return False
    position = job["position"]
    if position == len(job["steps"]) and not job["task"].get("verification"):
        return False
    step = job["steps"][min(position, len(job["steps"])-1)]
    name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
    if name not in session.catalog.specs:
        return False
    observation = failure.get("observation")
    gaps = gaps_of(observation)
    # Spend the local repair on a fresh diagnostic view instead of repeating
    # a failed wrist search. The original input remains pinned for replanning.
    if (view_request(session, job) or {}).get("automatic"):
        return False
    # A new view or method is needed. Repeating the same input is not a repair.
    if (job.get("search_recovery") or any(gap in _CHANGE_VIEW for gap in gaps)
            or (advisor and failure.get("tool_request")) or failure.get("read_attempts", 0) >= 2):
        return False
    attempts = observation.get("attempts") if isinstance(observation, dict) else None
    if "target_not_found" in gaps and isinstance(attempts, list) and any(
            isinstance(attempt, dict) and attempt.get("purpose") == "proposal" for attempt in attempts):
        return False
    resolved = session.resolve(name)
    if position == len(job["steps"]) and operator_mode:
        return resolved["retry_safe"]
    # A partially executed skill re-enters the same receipt path to read new
    # evidence. A rejection before dispatch may repeat only its prerequisite.
    if job.get("reason", "").startswith(("QualityGap:", "MotionCheckGap:")):
        return True
    if resolved["writes"]:
        return (has_dispatch(job, session.log.actions(job["id"]))
                or session.catalog.specs[name].kind == "skill")
    return resolved["retry_safe"]


def alternatives(catalog, name, args, inventory, suggestions, *, roles=None):
    """An explicit sensor is binding. Otherwise try each sensor, then method variants."""
    spec = catalog.specs[name]
    parameters = catalog.input_signatures[name].parameters
    canonical = spec.canonical or name
    if (canonical == "check_holding" or canonical == "find_object" and args.get("frame") is not None
            or not spec.observation or "camera" not in parameters
            and not any(p.kind == Parameter.VAR_KEYWORD for p in parameters.values())):
        yield name, args
        return
    cameras = [args["camera"]] if args.get("camera") else inventory.candidates("camera")
    if canonical in ("measure", "inspect", "find_object", "preview") and not args.get("camera"):
        # Pixel windows and component indices belong to one image. A failed
        # selection may request a diagnostic view, never copy those arguments.
        if any(isinstance(selection, dict) and any(selection.get(k) is not None for k in
                ("roi", "component", "box_xyxy", "selected_mask"))
                for selection in (args, args.get("selector"), args.get("target"))):
            cameras = cameras[:1]
        if canonical == "find_object" and not args.get("arm"):
            operator = (roles or inventory.resolve_roles()).get("operator")
            if operator in inventory.candidates("arm"):
                args = dict(args, arm=operator)
    for tool in dict.fromkeys([name, *suggestions]):
        candidate = catalog.specs[tool]
        if candidate.effect != spec.effect or not candidate.observation:
            continue
        for camera in cameras or [None]:
            forwarded = dict(args, camera=camera)
            if tool != name:
                try:
                    catalog.input_signatures[tool].bind(**forwarded)
                except TypeError:
                    continue
            yield tool, forwarded


def read_key(session, job, step):
    """Match a failed read across plan versions, preserving scene and input changes."""
    name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
    if name not in session.catalog.specs or not session.resolve(name)["retry_safe"]:
        return None
    args = step.get("args", {})
    versions = {key: job.get("fact_versions", {}).get(key) for key in references(args)}
    return digest([session.catalog.specs[name].canonical or name, args, versions, step.get("roles"),
                   step.get("target_id"), step.get("scene"), step.get("alternatives"),
                   step.get("feature"), step.get("required_features"),
                   job.get("operator_scope", {}).get("question"),
                   session.log.latest_action(job["cell"])])


def exhausted_read(session, job, prior, step):
    """Replanning cannot make a failed static input new by renaming a result."""
    if not prior:
        return False
    if (prior.get("same_input_blocked") or prior.get("read_attempts", 0) >= 2 or
            job.get("search_recovery", {}).get("reason") == "segment_unavailable"):
        if prior.get("read_key") and prior["read_key"] == read_key(session, job, step):
            return True
    if prior.get("recovery_stage") != "capture":
        return False
    name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
    camera = step.get("args", {}).get("camera")
    if name not in ("capture", "capture_keyframe") or not isinstance(camera, str) or camera.startswith("$"):
        return False
    original = prior.get("step", {})
    if any(step.get(k) != original.get(k) for k in ("target_id", "scene", "roles")):
        return False
    if step.get("args", {}).get("arm") != original.get("args", {}).get("arm"):
        return False
    return any(r.get("camera") == camera and r.get("tool") in ("capture", "capture_keyframe") and
               r.get("reason") in ("OSError", "ConnectionError", "TimeoutError")
               for r in prior.get("attempted_reads", ()))


def common_prefix(previous, next_steps):
    """Keep a completed prefix when R returns a full replacement plan after an error."""
    count = 0
    for old, new in zip(previous, next_steps):
        if any(old.get(key) != new.get(key) for key in
               ("tool", "args", "as", "roles", "step_id", "target_id", "scene", "alternatives",
                "feature", "required_features", "local_probe", "when_true", "fresh", "optional_for")):
            break
        count += 1
    return count


def quality_satisfied(job, next_step):
    """True only when this successful step implements the original quality gate."""
    hold = job.get("quality_hold")
    if not hold:
        return True
    if any(next_step.get(k) != hold.get(k) for k in ("tool", "roles", "target_id", "scene", "alternatives",
                                                    "feature", "required_features")):
        return False
    if next_step.get("args") == hold.get("args"):
        return True
    # An unbound inspection can still select another camera under the same criteria.
    if (hold["tool"] in ("inspect", "inspect_region") and next_step.get("tool") == hold["tool"]
            and not hold.get("args", {}).get("camera") and not hold.get("roles")
            and not next_step.get("roles") and
            {k: v for k, v in next_step.get("args", {}).items() if k != "camera"}
            == {k: v for k, v in hold.get("args", {}).items() if k != "camera"}):
        return True
    return False


def keep_quality_check(job, steps, prefix, session=None):
    """Allow read-only evidence before a mandatory retry without replacing its inputs."""
    hold = job.get("quality_hold")
    if not hold:
        return
    protected = set(references(hold.get("args", {})))
    todo = list(protected)
    while todo:
        name = todo.pop()
        producer = job.get("sources", {}).get(name, {}).get("step", {})
        parents = set(job.get("fact_nodes", {}).get(name, {}).get("deps", {}))
        parents.update(references(producer.get("args", {})))
        for parent in parents:
            if parent not in protected:
                protected.add(parent)
                todo.append(parent)
    # A stop is always independent of measurement quality. Drop following
    # steps so a stop cannot be used to smuggle another command past the hold.
    if prefix < len(steps) and steps[prefix]["tool"] == "stop_motion":
        del steps[prefix + 1:]
        return
    changed_view = False
    for step in steps[prefix:]:
        if quality_satisfied(job, step):
            return
        name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
        if session is None or name not in session.catalog.specs:
            break
        key = step.get("as", step["tool"])
        if name == "probe_view" and not changed_view and key not in protected:
            state = dict(job.get("pose_attempts", {}))
            state.setdefault("target_id", hold.get("target_id"))
            if eligible(session, job, state, step):
                changed_view = True
                continue
        if not session.resolve(name)["retry_safe"]:
            break
        if key in protected:
            producer = job.get("sources", {}).get(key, {}).get("step")
            if not producer or not common_prefix([producer], [step]):
                break
    raise ValueError("Repeat the failed quality check first. You cannot skip it or relax the original thresholds.")


def repair_caps(job, stage):
    """Preserve legacy ceilings until a confirmed edit changes this category."""
    budget = job["task"].get("budget", {})
    if stage == "capture":
        # Camera acquisition may need a second revised view. Use the vision
        # ceilings, respecting a stricter capture-specific cap if present.
        caps = repair_caps(job, "vision")
        caps["total"] = min(caps["total"], budget.get("recovery_limits", {}).get("capture", caps["total"]))
        return caps
    adaptive = stage in ("vision", "geometry", "tool")
    default = budget.get(stage, 5) if adaptive and stage in job.get("operator_recovery_stages", ()) else 5
    cap = budget.get("max_recoveries", default)
    total = min(cap, budget.get("recovery_limits", {}).get(stage, cap))
    if adaptive:
        total = min(default, total, budget.get(stage, 5))
    model = budget.get("replans", budget.get("max_replans", total if adaptive else 1))
    return dict(total=total, local=budget.get("local_retries", 1), model=model)


def can_repair(used, caps, kind):
    """All repair paths spend the same total and per-kind allowances."""
    return used["local"] + used["model"] < caps["total"] and used[kind] < caps[kind]


def repair_state(job, catalog, failure=None):
    """One durable allowance per unresolved failure, shared by local and model repairs."""
    if failure is None:
        failure = job.get("failure", {})
    stage = failure.get("recovery_stage") or stage_of(job, catalog)
    owner = failure.get("owner", [None, stage])
    scoped = operator_incident(job, stage)
    key = failure.get("incident_id") or scoped or digest([stage, owner])
    active = job.setdefault("recovery_incidents", {})
    repairs = job.setdefault("repairs", {})
    ids = job.setdefault("repair_ids", {})
    if key not in active:
        # Adopt a legacy stage balance only for an existing autonomous incident.
        # A newly accepted operator command owns its own bounded recovery.
        prior = repairs.get(stage, {}) if not scoped and stage not in ids else {}
        active[key] = dict(stage=stage, owner=owner, used=dict(local=prior.get("local", 0),
                                                              model=prior.get("model", 0)))
    active[key]["owner"] = owner
    if failure.get("attempted_reads"):
        active[key]["attempted_reads"] = failure["attempted_reads"]
    if failure.get("category") in ("missing_depth", "missing_dependency", "stale_reference"):
        active[key]["root_error"] = failure["error"]
    if failure.get("path_failure"):
        path = failure["path_failure"]
        tried = active[key].setdefault("failed_routes", {})
        tried.update(path["routes"])
        path["distinct_routes"] = len(tried)
        path["failed_samples"] = sorted({row["failed_sample"] for row in tried.values()
                                          if type(row.get("failed_sample")) is int})
    used = active[key]["used"]
    ids[stage], repairs[stage] = key, used
    return used, repair_caps(job, stage)


def reserve_for_model(job, used, caps, available):
    """Leave one slot for a first R revision when a model can actually be called."""
    # An explicit single attempt belongs to E when it can perform a useful read.
    if (not available or used["model"] or not caps["model"] or caps["total"] < 2
            or sum(used.values()) + 1 < caps["total"]):
        return False
    try:
        check_request(job, "repair")
    except BudgetSpent:
        return False
    return True


def reserve_observation(job, catalog, step, name, error, result, *, advisor=False):
    """A second camera/method is a local repair, even inside a single tool step."""
    if name not in catalog.specs:
        return False
    failure = make_failure(job, catalog, step, error, result, preview=True)
    if failure["deterministic"] or failure["category"] == "controller_not_reached":
        return False
    used, caps = repair_state(job, catalog, failure)
    # max_read_methods controls alternatives within one step. local_retries
    # controls re-entering the step. Both draw on the incident's total.
    if sum(used.values()) >= caps["total"] or reserve_for_model(job, used, caps, advisor):
        return False
    used["local"] += 1
    return True


def reserve_revision(job, catalog, *, review_only=False):
    """Used by both the sustained supervisor and the nonblocking task API."""
    failure = job.get("failure", {})
    if failure.get("unchanged_plans", 0) >= 2:
        return False
    if not review_only and failure.get("category") == "controller_not_reached":
        return False
    used, caps = repair_state(job, catalog)
    if not can_repair(used, caps, "model"):
        return False
    tried = None
    targeted = revision_key(job, failure)
    if targeted and failure.get("incident_id"):
        incident = job["recovery_incidents"][failure["incident_id"]]
        tried = incident.setdefault("revision_requests", [])
        signature = targeted
        if signature in tried:
            return False
    elif failure.get("deterministic") and failure.get("category") != "image_payload":
        # A new model invocation must address new evidence or a changed attempt.
        # A cached exception alone does not justify a second identical request.
        args = failure["step"].get("args", {})
        versions = {key: job.get("fact_versions", {}).get(key) for key in references(args)}
        signature = failure["origin"].get("calculation_key") or digest([args, versions])
        incident = job["recovery_incidents"][failure["incident_id"]]
        tried = incident.setdefault("rejected_inputs", [])
        if signature in tried:
            return False
    try:
        check_request(job, "repair")
    except BudgetSpent:
        job["pending_revision"] = True
        raise
    job.pop("pending_revision", None)
    if tried is not None:
        tried.append(signature)
    used["model"] += 1
    job["replans"] += 1
    return True


def read_candidates(session, job, step, name, args, *, skip=()):
    """Yield bound, independent implementations of one read, without changing its inputs."""
    catalog, cell = session.catalog, session.cell
    if name not in catalog.specs:
        return
    source = session.resolve(name)
    if not source["retry_safe"] or "guarded_contact" in source["resources"]:
        return
    options = catalog.effect_providers(cell.inventory, equivalent_to=name, backend=cell.backend)["matches"]
    excluded = {key for key in (name, *skip) if key in catalog.specs}
    children = {spec.canonical or key for old in excluded for key, spec in catalog._closure(old).items() if spec}
    aliases = {catalog.specs[old].canonical or old for old in excluded}
    for other in options:
        method = other["name"]
        if ((other["canonical"] or method) in children or method in catalog.definitions
                or any((spec.canonical or key) in aliases for key, spec in catalog._closure(method).items() if spec)
                or not other["retry_safe"] or "guarded_contact" in other["resources"]
                or other["output"] != source["output"]
                or not set(other["side_effects"]) <= set(source["side_effects"])):
            continue
        if conflict(catalog, job, method, args=args, target_id=step.get("target_id"), candidate=True):
            continue
        try:
            catalog.input_signatures[method].bind(**args)
            if other["canonical"] and other["canonical"] != method:
                catalog.input_signatures[other["canonical"]].bind(**args)
        except (KeyError, TypeError):
            continue
        maximum = job.get("limits", {}).get("calls")
        if maximum is not None and job.get("calls", 0) >= maximum:
            return
        yield method, args


def read_options(session, job, step, name, args):
    """Try the existing choices first, then independent compatible reads on a repeat."""
    catalog, cell = session.catalog, session.cell
    previous = job.get("failure", {}).get("step", {})
    repeated = (not job.get("quality_hold") and previous.get("tool") == step["tool"]
                and all(previous.get(k) == step.get(k) for k in ("args", "roles", "target_id", "scene"))
                and session.resolve(name)["retry_safe"])
    tried, inputs = [], []
    policy = active_policy(catalog, job)
    excluded = None
    attempted = False
    for tool, kwargs in alternatives(catalog, name, args, cell.inventory, step.get("alternatives", []),
                                     roles=cell.inventory.resolve_roles(step.get("roles"))):
        if not args.get("camera") and (blocked := camera_conflict(policy, kwargs)):
            excluded = blocked
            continue
        issue = conflict(catalog, job, tool, args=kwargs, target_id=step.get("target_id"))
        if issue:
            if tool == name:
                raise ValueError(issue)
            continue
        attempted = True
        yield tool, kwargs
        # Record only completed attempts, even if the next option exceeds the budget.
        if repeated:
            if tool not in tried:
                tried.append(tool)
            job["read_methods_tried"] = tried
            if tool == name:
                inputs.append(kwargs)
    if excluded and not attempted:
        raise ValueError(excluded)
    if not tried:
        return
    originals = tuple(tried)
    for kwargs in inputs:
        for other, forwarded in read_candidates(session, job, step, name, kwargs, skip=originals):
            yield other, forwarded
            if other not in tried:
                tried.append(other)


def tool_request(session, job, name):
    """Ask the planner to fill the remaining evidence gap, never install a package here."""
    search = job.get("search_recovery")
    tried = job.pop("read_methods_tried", None)
    if not search and not tried:
        return None
    if search:
        name = search["tool"]
        tried = [*(tried or []), name]
        if "regions" in search or "fallback_error" in search:
            tried.append("discover_regions")
    extensions = [tool for tool in ("search_tools", "create_skill", "create_tool", "package_call")
                  if tool in session.catalog.specs and session.resolve(tool)["bound"]
                  and not conflict(session.catalog, job, tool)]
    effect = session.catalog.specs[name].effect
    policy = active_policy(session.catalog, job)
    instruction = ("Try an independent method. If needed, combine tools with create_skill or define a read-only computation with create_tool. "
                   "If a capability is still missing, describe the tool, inputs and outputs needed. Avoid identical retries.")
    if policy:
        instruction = ("Honor the operator's chosen method, target and exclusions. Obtain missing inputs or "
                       "report the missing capability. Do not substitute an incompatible method.")
    return dict(effect=effect, tried=list(dict.fromkeys(tried)), available=extensions,
                target_id=(search or job["failure"]["step"]).get("target_id"), reason=job["failure"]["error"],
                instruction=instruction)
