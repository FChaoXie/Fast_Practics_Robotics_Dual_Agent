"""Bind an operator's edits to the pending step without submitting any commands."""
from __future__ import annotations

from copy import deepcopy
import inspect
import json

from harness.motion.action_feedback import policy_for
from harness.registry.catalog import substitute
from harness.grasp.grasp_recovery import (LIFT_REVIEW_LIMITS, REVIEW_FIELDS, _lift_history, closure_width, completed_lift,
                             original_close,
                             review_limits, validate_lift_limits, validated_review_criteria)
from harness.runtime.journal import compact
from harness.runtime.observations import reference_paths
from harness.resilience.recovery import keep_quality_check, quality_satisfied
from harness.operator.parameter_policy import (FEEDBACK as _FEEDBACK, QUALITY, QUALITY_TOOLS, describe, matching,
                               register, set_input, validate_value)


# These ports forward options via **kwargs. Other tools must name each input.
_FORWARDED = {
    "speed_percent": {"move_j", "move_l", "move_relative", "adjust_view", "aim_camera", "acquire_view"},
    "effort_nm": {"set_gripper_width", "grasp_object"},
    "contact_effort_nm": {"set_gripper_width", "grasp_object"},
}
_RECHECK = {"probe_lift", "check_holding"}


def _inputs(catalog, tool, name, args):
    """Discover named inputs, aliases and data-only skill arguments without running the tool."""
    from harness.adapters.hardware import Piper
    from harness.perception import vision
    keys = set(args)
    for entry in (tool, name):
        keys.update(key for key, param in catalog.input_signatures[entry].parameters.items()
                    if param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD))
    keys.update(key for key, tools in _FORWARDED.items() if name in tools)
    keys.update(Piper.command_fields.get(name, ()))
    if name in QUALITY_TOOLS:
        keys.update(QUALITY)
    if name in ("measure", "inspect"):
        keys.update(set(inspect.signature(vision.measure_region).parameters) - {"frame"})
    definition = catalog.definitions.get(tool, {})
    keys.update(definition.get("defaults", {}))
    keys.update(ref.split(".")[1] for ref in reference_paths(definition) if ref.startswith("args."))
    return keys


def _current(session, job, step, name, key):
    args = step.get("args", {})
    inv = session.cell.inventory
    value = args.get(key)
    if value is None and key in QUALITY and name in QUALITY_TOOLS and isinstance(args.get("criteria"), dict):
        value = args["criteria"].get(key)
    if value is None and key == "effort_nm" and isinstance(args.get("grip_effort_mNm"), (int, float)):
        return args["grip_effort_mNm"] / 1000
    if value is None and key == "width_m" and name == "set_gripper_width":
        value = args.get("width")
    if value is None and name == "probe_lift" and key in LIFT_REVIEW_LIMITS:
        value = policy_for(session.cell, job["task"]).get(key, args.get("tolerance_m"))
        if key == "minimum_rise_m" and isinstance(args.get("lift_m"), (int, float)):
            rise = args.get("rise_tolerance_m", args.get("tolerance_m"))
            if isinstance(rise, (int, float)):
                value = min(rise, args["lift_m"] / 2)
    if value is None and key == "width_tol_m":
        return policy_for(session.cell, job["task"]).get(key, 0.)
    if value is None and name == "probe_grasp" and key == "tolerance_m":
        return policy_for(session.cell, job["task"]).get("grasp_localization_tol_m")
    try:
        bindings = {**job.get("facts", {}), "task": job["task"], "roles": inv.resolve_roles(step.get("roles"))}
        if isinstance(value, str) and value.startswith("$"):
            return substitute(value, bindings)
        if value is None and key in ("effort_nm", "speed_percent", "camera"):
            arm = inv.choose("arm", substitute(args.get("arm"), bindings))
            if key == "camera" and name in _RECHECK:
                return job.get("grasp_baselines", {}).get(arm, {}).get("camera")
            return inv.devices[arm].get(key)
    except (LookupError, ValueError, TypeError):
        return value
    if value is None:
        param = session.catalog.input_signatures[name].parameters.get(key)
        if param and param.default is not inspect.Parameter.empty:
            return param.default
        return session.catalog.definitions.get(name, {}).get("defaults", {}).get(key)
    return value


def _trial(session, job, step):
    """Resolve only grasp identity. Live receipt and contact checks belong to the skill."""
    inv = session.cell.inventory
    args = step.get("args", {})
    try:
        bindings = {**job.get("facts", {}), "task": job["task"], "roles": inv.resolve_roles(step.get("roles"))}
        arm = inv.choose("arm", substitute(args.get("arm"), bindings), gripper=True)
        target = substitute(args.get("target"), bindings)
    except (LookupError, TypeError) as exc:
        raise ValueError(f"Cannot resolve the pending grasp identity: {exc}") from exc
    if not isinstance(arm, str):
        raise ValueError("Cannot resolve the pending grasp arm.")
    trial = job.get("grasp_baselines", {}).get(arm, {})
    if (not trial.get("action_id") or trial.get("calibration") != session.cell.revision
            or (target is not None and compact(target) != trial.get("target"))):
        raise ValueError(f"No matching original grasp for {arm} and the pending target.")
    return arm, trial


def _describe(key, value):
    if key == "tolerance_m" and isinstance(value, (int, float)):
        return f"grasp localization {value * 1000:g} mm"
    if key == "contact_effort_nm":
        return f"{key}={value:g} Nm" if isinstance(value, (int, float)) else f"{key}=adaptive"
    if key in REVIEW_FIELDS and isinstance(value, (int, float)):
        return f"{key}={value * 1000:g} mm"
    if key in _FEEDBACK:
        return f"task.feedback_monitor.{key}={value}"
    return f"{key}={value}"


def apply_lift_review(session, job, step, path, values, *, confirmation=None, scope="auto"):
    """Edit the interpretation of future measurements for one completed trial."""
    from harness.runtime.execution import Invocation

    validate_lift_limits(values)
    arm, trial = _trial(session, job, step)
    stage = job.get("manipulation", {}).get(path, {})
    before = stage.get("before_lift", {})
    ctx = Invocation(session, job, path)
    receipt = completed_lift(ctx, arm, trial, path, stage)
    if (not receipt or trial.get("lift_path", path) != path or before.get("arm") != arm
            or before.get("target") != trial["target"] or before.get("calibration_version") != trial["calibration"]):
        raise ValueError("Cannot match the completed lift to the pending grasp.")
    original = stage.get("lift_criteria")
    if original:
        if original.get("close_id") != trial["action_id"]:
            raise ValueError("The original lift belongs to a different grasp.")
    else:
        # Legacy lifts used a single tolerance from the dispatched skill call.
        # Never infer a historical value from today's station defaults.
        row = next(_lift_history(ctx, path, receipt), None)
        args = json.loads(row[0]).get("args", {}) if row else {}
        original = dict.fromkeys(("co_motion_tolerance_m", "rise_tolerance_m"), args.get("tolerance_m"))
        if args.get("lift_m") is not None:
            original["lift_m"] = args["lift_m"]
        original["contact_effort_nm"] = args.get("contact_effort_nm")
    action_id = receipt["action_id"]
    policy = policy_for(session.cell, job["task"])
    limits = review_limits(stage, action_id, policy, trial, criteria=original)
    prior = validated_review_criteria(stage, action_id)
    proposed = {"action_id": action_id, **prior, **values}
    if "contact_effort_nm" in proposed:
        proposed["operator_confirmed"] = True
    # Validate the proposed observation criteria before touching the journal.
    review_limits(dict(stage, review_criteria=proposed), action_id, policy, trial, criteria=original)
    frozen = {k: v["original_nm" if k == "contact_effort_nm" else "original_m"] for k, v in limits.items()}
    current = {k: v["effective_nm" if k == "contact_effort_nm" else "effective_m"] for k, v in limits.items()}
    changes = {k: dict(current=current[k], requested=v) for k, v in values.items() if current[k] != v}
    report = dict(arm=arm, action_id=action_id, values=values, changes=changes,
                  dispatch_criteria=frozen, review_criteria={**current, **values})
    report["scope"] = scope or "auto"
    report["parameters"] = {k: describe("probe_lift", k, v, current[k],
                            "operator" if k in prior else "trial", scope or "auto", "lift")
                            for k, v in values.items()}
    if confirmation and any(confirmation.get(k) != v for k, v in report.items()):
        raise ValueError("The lift or its review settings changed. Specify the settings again.")
    note = (" The original measured load change is still required."
            if trial.get("threshold") is None and report["review_criteria"]["contact_effort_nm"] is not None
            else "")
    if changes and not confirmation:
        details = ", ".join(f"{_describe(k, current[k])} -> {_describe(k, values[k])}" for k in changes)
        report.update(decision="confirm", message=(
            f"Pending grasp recheck at {path}. {details}. Only fresh observations will use the new limits.{note} "
            "No settings changed or action issued. Reply 'confirm settings' to save only or "
            "'confirm execute once' to save and recheck without repeating the lift."))
        return report
    if changes:
        register(session, job, step, path, report)
        stage["review_criteria"] = proposed
    detail = ", ".join(_describe(k, v) for k, v in report["review_criteria"].items())
    report["message"] = f"Grasp recheck at {path} uses {detail}.{note} The recorded lift is unchanged."
    return report


def _expand_criteria(name, values):
    if "criteria" not in values or name not in QUALITY_TOOLS:
        return dict(values)
    criteria = values["criteria"]
    if not isinstance(criteria, dict) or not criteria or criteria.keys() - QUALITY:
        raise ValueError("Specify named quality criteria. Existing criteria must remain measurable.")
    result = {k: v for k, v in values.items() if k != "criteria"}
    if result.keys() & criteria.keys():
        raise ValueError("Specify each quality threshold only once.")
    from harness.operator.operator_commands import _parameter
    for key, value in criteria.items():
        result[key] = _parameter(key, value, "")[1] if isinstance(value, str) else value
    return result


def _source(session, job, args, name, key, feedback=False):
    if not feedback and (key in args or key in QUALITY and isinstance(args.get("criteria"), dict)
                         and key in args["criteria"]):
        return "step"
    fallback = "grasp_localization_tol_m" if name == "probe_grasp" and key == "tolerance_m" else key
    if fallback in job["task"].get("feedback_monitor", {}):
        return "task"
    if fallback in session.cell.config.get("feedback_monitor", {}):
        return "workcell"
    return "default"


def apply_parameters(session, job, step, path, values, *, review=False, confirmation=None,
                     scope="auto", recheck_close=False, staged=False):
    """Validate all fields before committing. A dry-run proposal has no effects."""
    if not values:
        return dict(message="No parameter changes.", values={})
    scope = scope or "auto"
    tool = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
    if tool not in session.catalog.specs:
        raise ValueError(f"Unknown pending tool: {tool}")
    name = session.catalog.specs[tool].canonical or tool
    station = session.cell.config.get("feedback_monitor", {})
    policy = policy_for(session.cell, job["task"])
    args = dict(step.get("args", {}))
    feedback, applied, changes, parameters = {}, {}, {}, {}
    report = dict(values=applied, changes=changes, scope=scope, parameters=parameters)
    localization = width_review = None
    inputs = _inputs(session.catalog, tool, name, args)
    values = _expand_criteria(name, values)
    if tool == "grip" and "width" in values:
        if "width_m" in values:
            raise ValueError("Choose one gripper width field.")
        values["width_m"] = values.pop("width")
    recheck = name in _RECHECK or recheck_close
    trial_fields = {"tolerance_m", "contact_effort_nm", "width_tol_m"}
    if recheck_close and (name != "probe_grasp" or values.keys() - trial_fields):
        raise ValueError("A completed close only accepts contact and localization review criteria.")
    if scope == "grasp" or recheck and values.keys() & trial_fields:
        if not recheck:
            raise ValueError("Grasp scope requires a pending review of an existing trial.")
        arm, trial = _trial(session, job, dict(step, args={**args, **values}))
        report.update(arm=arm, action_id=trial["action_id"])
        inputs.add("width_tol_m")
        if recheck_close or (review or staged) and values.keys() & {"width_tol_m", "contact_effort_nm"}:
            from harness.runtime.execution import Invocation
            if (trial.get("lift_path") or "grasp_rotation" not in trial or trial.get("recheck") == "invalid"
                    or not original_close(Invocation(session, job, path), arm, trial)):
                raise ValueError("A matching pre-lift trial close is required for this contact setting.")
    if "effort_nm" in values and "grip_effort_mNm" in values:
        raise ValueError("Choose one gripper torque unit.")
    active = matching(session, job, name, path)
    # A nested failure can expose settings not forwarded by the outer skill.
    # Restrict that exception to the recorded child and its interpretation fields.
    origin = job.get("failure", {}).get("origin", {})
    child_path, child_tool = origin.get("path", ""), origin.get("tool")
    child = None
    if (values.keys() - inputs - _FEEDBACK and child_path.startswith(path + ".")
            and child_tool in session.catalog.specs and not recheck_close):
        canonical = session.catalog.specs[child_tool].canonical or child_tool
        child_inputs = _inputs(session.catalog, child_tool, canonical, {})
        if not values.keys() - child_inputs and not values.keys() - (QUALITY | {"threshold"}):
            name, inputs, child = canonical, child_inputs, child_path
            active = matching(session, job, name, child_path)
            report["child_path"] = child
    if ("criteria" in args and isinstance(args["criteria"], str) and name in QUALITY_TOOLS
            and values.keys() & QUALITY and not child):
        raise ValueError("The criteria reference cannot be replaced by a partial object.")
    for key, value in values.items():
        if key not in inputs and key not in _FEEDBACK:
            label = "localization tolerance_m" if key == "tolerance_m" else key
            raise ValueError(f"{tool} does not accept {label}.")
        is_feedback = key in _FEEDBACK and key not in inputs
        current = _current(session, job, step if not child else {}, name, key)
        source = _source(session, job, args, name, key, is_feedback)
        if key in active:
            current, source = active[key]["value"], "operator"
        baseline_differs = False
        if key == "tolerance_m" and value == "original":
            if not recheck:
                raise ValueError("Specify the desired localization tolerance in mm.")
            value = trial.get("tolerance_m")
        validate_value(name, key, value, station=station, feedback=is_feedback and not (review or staged), current=current)
        kind = "input"
        if is_feedback:
            if key not in policy and key not in {"stable_s", "lift_observation_frames",
                                                  "grasp_localization_tol_m"}:
                raise ValueError(f"No station feedback setting for {key}.")
            kind = "feedback"
            if key not in active:
                current = policy.get(key)
            if scope in ("auto", "task"):
                feedback[key] = value
        elif key in ("width_tol_m", "contact_effort_nm") and recheck and (review or staged or recheck_close):
            kind = "contact"
            width_review = width_review or dict(trial.get("width_review", {}), close_id=trial["action_id"])
            if key == "width_tol_m":
                current = closure_width(trial, policy)
            else:
                minimum = max(policy.get(key, 0), trial.get("threshold") or 0)
                current = width_review.get(key, current if current is not None else minimum or "adaptive")
                width_review["operator_confirmed"] = True
                if not recheck_close and scope != "once":
                    args[key] = value
            source = "operator" if key in width_review else "trial"
            width_review[key] = value
        elif key == "tolerance_m" and recheck:
            kind = "localization"
            original = trial.get("tolerance_m")
            if original is None or "lift" in trial:
                raise ValueError("No original pre-lift localization tolerance is available.")
            localization = dict(path=path, arm=arm, action_id=trial["action_id"], tolerance_m=value)
            prior = job.get("operator_localization", {})
            if all(prior.get(k) == localization[k] for k in ("path", "arm", "action_id")):
                current, source = prior["tolerance_m"], "operator"
            elif current is None:
                current, source = original, "trial"
            else:
                baseline_differs = original != value
            if values[key] == "original" and isinstance(current, (float, int)) and current >= original:
                raise ValueError("The original tolerance is not larger. Specify the desired distance in mm.")
            report.update(requested_m=value, original_m=original)
        else:
            if key == "camera":
                inv = session.cell.inventory
                if not isinstance(value, str) or inv.choose("camera", value) not in inv.candidates("camera"):
                    raise ValueError(f"Unknown camera: {value}")
                if (current is not None and current != value and
                        name in {"adjust_view", "probe_view", "aim_camera", "look_at", "acquire_view", "activate_observe"}):
                    raise ValueError("Changing the moving camera requires a matching viewpoint plan.")
                if args.get("cameras") is not None:
                    raise ValueError("A single camera conflicts with this step's camera list.")
                value = inv.choose("camera", value)
                report["camera"] = value
            elif key == "effort_nm" and session.cell.inventory.platform == "piper" and value > 5:
                raise ValueError(f"Requested PiPER effort_nm={value} must be in [0, 5].")
            elif key == "contact_effort_nm":
                minimum = policy.get(key, 0)
                if recheck:
                    minimum = max(minimum, trial.get("threshold") or 0)
                if current is None:
                    current = minimum or "adaptive"
                if value < minimum and not ((review or staged) and name in {"probe_grasp", "pick_object", "pick_and_place"}):
                    raise ValueError(f"Requested contact_effort_nm={value} must be at least {minimum} Nm.")
            elif key == "tolerance_m" and name == "probe_grasp":
                report["requested_m"] = value
            if not child and (scope != "once" or staged and key not in args):
                set_input(name, args, key, value)
        if scope == "once" and kind == "input" and type(value) not in (int, float):
            raise ValueError("One-attempt overrides require a numeric parameter.")
        parameters[key] = describe(name, key, value, current, source, scope, kind)
        if key == "max_speed_rad_s" and is_feedback and key in station and value > station[key]:
            parameters[key]["dispatch_limit"] = station[key]
        applied[key] = value
        if (current != value or baseline_differs or scope != "auto" or
                review and kind in {"contact", "localization"} and source != "operator"):
            changes[key] = dict(current=compact(current), requested=value)
    if name == "probe_lift" and values.keys() & {"minimum_rise_m", "lift_m"}:
        distance = values.get("lift_m", args.get("lift_m"))
        minimum = values.get("minimum_rise_m", args.get("minimum_rise_m"))
        if isinstance(distance, (float, int)) and isinstance(minimum, (float, int)) and minimum >= distance:
            raise ValueError("minimum_rise_m must be smaller than lift_m.")
    hold = job.get("quality_hold")
    revising_hold = hold and quality_satisfied(job, step)
    if hold and not revising_hold:
        keep_quality_check(job, [dict(step, args=args), *job["steps"][job["position"] + 1:]], 0, session)
    if review and changes and (not confirmation or any(
            confirmation.get(k) != report.get(k) for k in
            ("values", "changes", "arm", "action_id", "original_m", "scope", "parameters", "child_path"))):
        details = []
        for key, change in changes.items():
            old = change["current"]
            previous = _describe(key, old) if old is not None else f"{key}=default"
            new = _describe(key, change["requested"])
            baseline = (f" (original {report['original_m'] * 1000:g} mm)"
                        if key == "tolerance_m" and "original_m" in report else "")
            details.append(f"{previous}{baseline} -> {new} ({parameters[key]['scope']})")
            if "dispatch_limit" in parameters[key]:
                details.append(f"Independent dispatch limit remains {station[key]:g} rad/s")
        report.update(decision="confirm", message=(
            f"Pending {tool} at {path}. " + ", ".join(details) +
            ". No settings changed or action issued. Reply 'confirm execute once' to apply and run this step "
            "or 'confirm settings' to save only."))
        return report
    if scope == "workcell" and not (staged or review and confirmation):
        raise ValueError("Workcell changes require explicit confirmation.")
    register(session, job, step, path, report, child=child, staged=staged)
    if feedback:
        job["task"].setdefault("feedback_monitor", {}).update(feedback)
    if width_review:
        trial["width_review"] = width_review
    if localization:
        job["operator_localization"] = localization
        report["effective_m"] = localization["tolerance_m"]
    if name == "probe_grasp" and "requested_m" in report:
        report["effective_m"] = report["requested_m"]
    if args != step.get("args", {}):
        step["args"] = args
        if revising_hold:
            job["quality_hold"] = deepcopy(step)
    report["message"] = "Applied " + ", ".join(_describe(k, v) for k, v in applied.items()) + "."
    return report
