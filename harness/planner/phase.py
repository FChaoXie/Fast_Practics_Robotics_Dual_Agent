"""End an optional visual survey when the next planned action has current evidence."""
import re

from harness.operator.directives import active_policy, conflict
from harness.planner.advice import active_advice
from harness.resilience.failure_context import path_of
from harness.runtime.batch import require_features, require_observation
from harness.runtime.observations import references
from harness.validation import completion
from harness.validation.verification import gaps_of


# Keep image delivery, quality checks, feedback and safety estimates in order.
_VIEWPOINTS = {"probe_view", "activate_observe"}
_ACQUISITIONS = {"measure", "measure_color_region_v1", "find_object"}
_READS = _ACQUISITIONS | {"measure_region", "mask_stats", "depth_stats", "locate"}


def _path(job, index):
    return path_of(dict(job, position=index))


def annotate(job, done):
    """Tell R which entries in the stable prefix produced no results."""
    skips = job.get("phase_skips", {})
    return [dict(step, skipped=True) if _path(job, i) in skips else step
            for i, step in enumerate(done)]


def _ready(session, job, facts, source, action):
    """Accept only a measured quality verdict from the immediately preceding acquisition."""
    name = source["tool"]
    key = source.get("as", name)
    criteria = source.get("args", {}).get("criteria")
    if (name not in {"inspect", "inspect_region", "find_object", *_VIEWPOINTS} or not isinstance(criteria, dict)
            or not any(criteria.get(k) is not None for k in (
                "min_pixels", "min_valid_pixels", "min_valid_fraction", "max_spread_m", "max_error_m"))
            or action.get("when_true") != f"${key}.quality.ok" or job.get("last") != key):
        return False
    node = job.get("fact_nodes", {}).get(key, {})
    record = completion.available(session, job).get(key, {})
    value = facts.get(key)
    if (record.get("kind") != "visual" or record.get("supplemental") or record.get("tool") != name
            or node.get("alias") or node.get("tool") != name or node.get("target_id") != action["target_id"]
            or node.get("path") != _path(job, job["position"] - 1)
            or node.get("feature") != source.get("feature", "center")
            or not isinstance(value, dict) or gaps_of(value)):
        return False
    frame = value.get("measurement", {}) if name in ("inspect", "inspect_region") else value
    if (not isinstance(frame, dict) or frame.get("stale") or gaps_of(frame)
            or not frame.get("frame_id") or frame["frame_id"] not in record.get("frames", ())
            or session._latest_exposures.get(frame.get("camera")) != frame["frame_id"]):
        return False
    if name in _VIEWPOINTS:
        # A viewpoint skill can move before measuring. Only its own completed
        # movement and the exposure following that exact receipt are usable.
        moved = session.log.has_dispatched_child(job["id"], node["path"])
        if name == "activate_observe" and value.get("moved") is not moved:
            return False
        if moved or name == "probe_view":
            receipt = value.get("receipt")
            if (not moved or not isinstance(receipt, dict) or receipt.get("state") != "COMPLETED"
                    or receipt.get("job_id") != job["id"] or not node.get("epoch")
                    or not str(receipt.get("path")).startswith(node["path"] + ".")
                    or receipt.get("action_id") != node["epoch"] or frame.get("last_action_id") != node["epoch"]):
                return False
    require_features(source, value)
    require_observation(session, job, action, facts)
    return True


def _uses(value, keys):
    # Cross-view evidence can also be passed as bare fact names.
    if isinstance(value, dict):
        return any(_uses(item, keys) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_uses(item, keys) for item in value)
    return isinstance(value, str) and (value in keys or bool(keys.intersection(references(value))))


def _repeated_after(session, step, remaining):
    """A different feature can wait only if R kept its independent acquisition after the action."""
    if (step["tool"] not in _ACQUISITIONS or not isinstance(step.get("target_id"), str)
            or not step["target_id"].strip() or {"frame", "evidence"}.intersection(step.get("args", {}))):
        return False
    for later in remaining:
        if later["tool"] == "replan" or session.resolve(later["tool"])["writes"]:
            break
        if (not later.get("optional_for") and "when_true" not in later
                and all(step.get(k) == later.get(k) for k in
                        ("tool", "target_id", "feature", "scene", "roles", "args"))):
            return True
    return False


def _optional(session, job, block, end, facts):
    policy = active_policy(session.catalog, job)
    required = set(job["task"].get("required_effects", ()))
    required.update(policy.get("required_tools", {}))
    required.update(policy.get("required_targets", {}))
    instructions = [job["task"]["goal"], *(row["text"] for row in active_advice(job))]
    action = job["steps"][end]
    keys = set()
    for step in block:
        name = step["tool"]
        key = step.get("as", name)
        if (name not in _READS or key in facts or key in job.get("fact_nodes", {}) or key in keys
                or any(step.get(k) for k in ("fresh", "evidence_needed", "alternatives", "probes",
                                             "local_probe", "when_true", "required_features"))
                or {"save", "criteria"}.intersection(step.get("args", {}))):
            return False
        if (step.get("target_id") != action["target_id"]
                or step.get("feature", "center") != action.get("feature", "center")):
            if not _repeated_after(session, step, job["steps"][end + 1:]):
                return False
        spec = session.resolve(name)
        if (not spec["bound"] or spec["writes"] or not spec["retry_safe"]
                or set(spec["side_effects"]) - {"file_optional", "vision_service"}
                or spec["effect"] in required or spec["canonical"] in policy.get("required_methods", {})
                or spec["canonical"] in policy.get("required_tools", {}).values()
                or any(re.search(rf"(?<![a-zA-Z_0-9]){re.escape(name)}(?![a-zA-Z_0-9])", text) for text in instructions)):
            return False
        keys.add(key)
    return not _uses([job["steps"][end:], job["task"], job.get("probes"), job.get("verification"),
                      job.get("verification_binding"), job.get("feedback_monitor")], keys)


def advance(session, job, facts):
    """Move the cursor only. Dispatch, condition checks and recovery stay with E."""
    steps, start = job["steps"], job["position"]
    if not 0 < start < len(steps):
        return False
    ident = steps[start].get("optional_for")
    if (not isinstance(ident, str) or not ident.strip() or job.get("plan_source") != "model"
            or any(job.get(k) for k in ("operator_scope", "failure", "quality_hold", "reobserve",
                                        "parameter_overrides", "return_plan"))
            or getattr(session, "observation_only", False) or session.pending_images.get(job["id"])):
        return False
    end = start
    while end < len(steps) and steps[end].get("optional_for") == ident:
        end += 1
    if (end == len(steps) or steps[end].get("step_id") != ident
            or sum(s.get("step_id") == ident for s in steps) != 1):
        return False
    source, action = steps[start - 1], steps[end]
    target = action.get("target_id")
    if (not isinstance(target, str) or not target.strip() or action.get("optional_for")
            or action["tool"] in ("stop_motion", "enable_arm") or session.log.motion_lock(job["cell"])
            or session.cell.inventory.dispatch_configuration_gap()):
        return False
    try:
        spec = session.resolve(action["tool"])
        if (source.get("target_id") != target or source.get("feature", "center") != action.get("feature", "center")
                or not spec["writes"] or not spec["bound"] or not _ready(session, job, facts, source, action)):
            return False
        for i in range(start - 1, end + 1):
            step = steps[i]
            path = _path(job, i)
            checked_view = i == start - 1 and step["tool"] in _VIEWPOINTS
            if (step.get("scene") != source.get("scene")
                    or step["tool"] in job.get("tool_aliases", {})
                    or session.log.has_receipt(job["id"], path)
                    or (not checked_view and session.log.has_dispatched_child(job["id"], path))
                    or conflict(session.catalog, job, step["tool"], target_id=step.get("target_id"),
                                args=step.get("args", {}), planning=True, candidate=True)):
                return False
        if not _optional(session, job, steps[start:end], end, facts):
            return False
    except (LookupError, ValueError, TypeError):
        # Invalid/missing inputs must take the normal execution and recovery path.
        return False
    paths = [_path(job, i) for i in range(start, end)]
    session.log.event(job["id"], "phase_advanced", step_id=ident, target_id=target,
                      evidence=action["when_true"], paths=paths, skipped=[s["tool"] for s in steps[start:end]])
    job.setdefault("phase_skips", {}).update(dict.fromkeys(paths, ident))
    job["position"] = end
    return True


def validate_contract(contract):
    if contract is None:
        return
    from harness.planner.probe_contract import InvalidPlan
    if (not isinstance(contract, dict) or not isinstance(contract.get("phase"), str)
            or not contract["phase"].strip() or not isinstance(contract.get("required_features", []), list)
            or not all(isinstance(k, str) and k for k in contract.get("required_features", []))
            or not isinstance(contract.get("evidence", {}), dict)
            or not all(isinstance(v, str) and v.startswith("$") and not v.startswith("$$")
                       for v in contract.get("evidence", {}).values())):
        raise InvalidPlan("Expected a phase name, required_features array and evidence references.")
    if (contract.get("action_scope") not in (None, "observe_only", "non_contact", "contact", "release", "task")
            or any(not isinstance(contract[k], str) or not contract[k].strip()
                   for k in ("feature", "target_id", "instance_id") if k in contract)
            or type(contract.get("stop_after", False)) is not bool):
        raise InvalidPlan("Use a known action_scope, named objective and boolean stop_after.")


def _measured(session, job, contract, feature, ref):
    """An R label, fitted center or remembered constant cannot establish a different feature."""
    import math
    from harness.runtime.observations import current
    from harness.registry.catalog import substitute
    if not isinstance(ref, str) or not ref.startswith("$") or ref.startswith("$$"):
        return
    key, _, path = ref[1:].partition(".")
    node = job.get("fact_nodes", {}).get(key, {})
    if (not current(job, key) or not node.get("observation_derived") or node.get("stale_input")
            or node.get("epoch") != session.log.latest_action(job["cell"])
            or node.get("calibration") != session.cell.revision
            or node.get("run_epoch") != job.get("run_epoch")
            or contract.get("target_id") and node.get("target_id") != contract["target_id"]
            or contract.get("instance_id") and (node.get("binding") or [None])[0] != contract["instance_id"]
            or feature not in path.split(".") and not (not path and node.get("feature") == feature)):
        return
    try:
        value = substitute(ref, job["facts"])
    except (ValueError, TypeError, LookupError):
        return
    source = job["facts"][key]
    if (isinstance(source, dict) and (gaps_of(source) or source.get("stale")
            or source.get("located") is False or (source.get("quality") or {}).get("ok") is False)):
        return
    if value is None or value is False or isinstance(value, (list, dict, str)) and not value:
        return
    if isinstance(value, float) and not math.isfinite(value):
        return
    if feature == "clearance_m" and (type(value) not in (float, int) or value <= 0):
        return
    return value


def status(session, job, contract=None):
    contract = job.get("phase_contract", {}) if contract is None else contract
    evidence = contract.get("evidence", {})
    required = contract.get("required_features", [])
    valid = {k: v for k, v in evidence.items() if _measured(session, job, contract, k, v) is not None}
    missing = [k for k in required if k not in valid]
    return dict(phase=contract.get("phase"), evidence=valid, missing_features=missing,
                action_scope=contract.get("action_scope"), stop_after=contract.get("stop_after", False))


def require_evidence(session, job, request, evidence):
    from harness.planner.probe_contract import ProbeContractError
    required = request.get("missing_features") or [request.get("feature")]
    if (not isinstance(evidence, dict) or not all(required)
            or status(session, job, dict(request, required_features=required, evidence=evidence))["missing_features"]):
        raise ProbeContractError("missing_feature", "Cite current measured evidence for each missing feature.")


def require_action(session, job, step):
    """Stage conditions narrow normal execution. Views and read-only previews remain available."""
    from harness.operator.motion_scope import CONTACT
    contract = job.get("phase_contract")
    if not contract or job.get("plan_source") != "model":
        return
    name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
    if name not in session.catalog.specs or not session.resolve(name)["writes"]:
        return
    name = session.catalog.specs[name].canonical or name
    if name in _VIEWPOINTS | {"aim_camera", "adjust_view", "stop_motion"}:
        return
    scope = contract.get("action_scope")
    if (scope == "observe_only" or scope == "non_contact" and name in CONTACT | {
            "pick_and_place", "place_object", "set_gripper_width", "probe_grasp", "pick_object"}):
        raise ValueError(f"phase_scope: {scope} excludes {name}")
    state = status(session, job)
    missing = state["missing_features"]
    if (scope == "non_contact" and name in ("align_objects", "probe_alignment", "move_l", "move_j",
            "move_relative", "rotate_relative") and "clearance_m" not in state["evidence"]):
        missing = [*missing, "clearance_m"]
    if missing:
        raise ValueError(f"missing_feature:{','.join(dict.fromkeys(missing))}")
    return list(state["evidence"].values())


def boundary(session, job, step, value):
    """A verified intermediate goal may end this authorization without completing the task."""
    if (step["tool"] not in ("probe_alignment", "align_objects") or not isinstance(value, dict)
            or value.get("aligned") is not True or gaps_of(value)):
        return
    contract = job.get("phase_contract", {})
    if not (active_policy(session.catalog, job).get("stop_after_alignment")
            or contract.get("stop_after") and contract.get("phase") in ("alignment", "non_contact_alignment")):
        return
    fields = ("error_m", "lateral_error_m", "longitudinal_error_m", "rotation_error_rad",
              "clearance_m", "uncertainty_m")
    report = {k: value.get(k) for k in fields}
    details = ", ".join(f"{k}={v if v is not None else 'unknown'}" for k, v in report.items())
    return dict(phase=contract.get("phase", "alignment"), residuals=report,
                message=f"Alignment verified. {details}. Stopped before further motion. Awaiting instructions.")
