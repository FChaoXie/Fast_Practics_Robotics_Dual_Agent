"""Current-task diagnostics and eligibility of conditional, read-only recovery methods."""
from harness.analysis.experience.motion import digest, preview, single_pose_ik
from harness.operator.directives import conflict
from harness.planner.feature_progress import feature_state
from harness.planner.phase import status as phase_status
from harness.registry.tool_contracts import variant
from harness.resilience.viewpoint import view_request
from .projection import fit, method


def scope(job, step):
    phase = job.get("phase_contract") or {}
    if not step.get("target_id") or step.get("target_id") != phase.get("target_id"):
        phase = {}
    required = step.get("required_features") or phase.get("required_features") or []
    feature = step.get("feature") or phase.get("feature") or (required[0] if len(required) == 1 else None)
    return feature, required


def comparable(job, step, row, args):
    feature, required = scope(job, step)
    old = row.get("feature")
    version = (job.get("phase_contract") or {}).get("criteria_version", job.get("criteria_version"))
    if feature == "location":
        feature = "center"
    return ((old == feature or old == "location" and feature == "center")
            and all(k in (feature, "location" if feature == "center" else feature) for k in required)
            and row.get("phase") in (None, job.get("phase"))
            and row.get("criteria") == digest(args.get("criteria"))
            and row.get("criteria_version") == version
            and row.get("criteria_id") == step.get("criteria_id", job["task"].get("criteria_id")))


def solved(session, job, step):
    contract = job.get("phase_contract") or {}
    feature, _ = scope(job, step)
    if (contract.get("target_id") and contract.get("target_id") == step.get("target_id")
            and feature in phase_status(session, job)["evidence"]):
        return True
    state = feature_state(job, step)
    if (state.get("satisfied") and not state.get("invalid")
            and state.get("epoch", [])[:2] == [job.get("run_epoch"), session.log.latest_action(job["cell"])]
            and set(state.get("frames", ())) & set(session._latest_exposures.values())):
        return True
    handoff = job.get("failure", {}).get("independent_observations", {}).get("handoff") or {}
    return (handoff.get("frame_id") and handoff.get("target_id") == step.get("target_id")
            and scope(job, step)[0] in ("center", "location")
            and session._latest_exposures.get(handoff.get("camera")) == handoff["frame_id"])


def _permitted(session, job, step, name, args, available, reasons):
    if name not in available or job.get("tool_aliases", {}).get(name, name) != name:
        reasons["permission"] += 1
        return False
    provider = session.resolve(name)
    if not provider["bound"] or provider["writes"] or not provider["retry_safe"]:
        reasons["unbound"] += 1
        return False
    if conflict(session.catalog, job, name, args=args, target_id=step.get("target_id"),
                variant=variant(name, args), candidate=True):
        reasons["operator"] += 1
        return False
    session.catalog.input_signatures[name].bind(**args)
    return True


def conditional(session, job, history, step, error, cases, available, reasons, limit, resolve):
    """Do not refresh inputs here. Only E may collect another observation."""
    failure = job.get("failure") or {}
    name = step.get("tool")
    raw = step.get("args", {})
    feature, required = scope(job, step)
    if not error or step != failure.get("step") or not feature or not step.get("target_id"):
        return
    if error == "no_feasible_candidate" and name == "plan_nearby":
        args = resolve(session, job, name, raw, step.get("roles"))
        out = failure.get("observation")
        if not args or not isinstance(out, dict) or not _permitted(session, job, step, name, args, available, reasons):
            return
        info = preview(args, out)
        if not single_pose_ik(info):
            return
        prior = (history.get("failure") or {}).get("path_failure") or {}
        if prior.get("distinct_targets") == 1 and (prior.get("seed_attempts") or prior.get("extra_seeds")):
            reasons["already_explained"] += 1
            return
        jobs = {c["job_id"] for c in cases if c["kind"] == "coverage"
                and c["version"] == session.catalog.specs[name].version and c["feature"] == feature
                and c.get("phase") in (None, job.get("phase")) and c["extra_seeds"] == info["extra_seeds"]}
        # Without independent history, this is a local diagnosis with no sample count.
        value = dict(risk=f"1 pose at zero tolerance, {info['extra_seeds']} extra IK seeds.")
        if jobs:
            value["n"] = len(jobs)
        return fit(value, limit), "default", "coverage", None
    if name != "find_object" or feature not in ("center", "location") or any(
            k not in ("center", "location") for k in required):
        return
    args = resolve(session, job, name, {k: v for k, v in raw.items() if k != "frame"}, step.get("roles"))
    if (not args or args.get("evidence") or not isinstance(args.get("target"), dict)
            or any(k in args for k in ("box_xyxy", "roi", "roi_xyxy", "component", "selected_mask"))):
        return
    target = args["target"]
    instance = job.get("visual_instances", {}).get(target.get("instance_id"))
    if (not instance or instance.get("calibration") != session.cell.revision
            or instance.get("target_id") not in (None, step["target_id"])
            or target != dict(instance_id=target["instance_id"], target=instance["target"])):
        reasons["stale_instance"] += 1
        return
    camera = args.get("camera") or (failure.get("origin") or {}).get("camera")
    inventory = session.cell.inventory
    if camera not in inventory.candidates("camera"):
        return
    if error == "stale_frame":
        arm = args.get("arm") or inventory.resolve_roles(step.get("roles")).get("operator")
        capture = dict(camera=camera, arm=arm, save=False)
        if (arm not in inventory.candidates("arm") or not raw.get("frame")
                or not _permitted(session, job, step, "capture_keyframe", capture, available, reasons)
                or not _permitted(session, job, step, name, dict(args, camera=camera), available, reasons)):
            return
        return fit(dict(tool="capture_keyframe", when="stale frame, keep ID"), limit), "default", "refresh", digest(camera)
    candidates = [c for c in cases if c["kind"] == "alternate_view" and c["canonical"] == name
                  and c["error"] == error and comparable(job, step, c, args)
                  and c["version"] == session.catalog.specs[name].version
                  and c["capture_version"] == session.catalog.specs["capture_keyframe"].version
                  and c["variant"] == "instance_ref" and c["stage"] == session.catalog.specs[name].recovery_stage
                  and c["observation"] is True and c["writes"] is False
                  and c["output"] == session.catalog.specs[name].output
                  and set(c["side_effects"]) == set(session.catalog.specs[name].side_effects)]
    if not candidates:
        return
    if any(c["reworked"] or c["outcome"] == "failed" for c in candidates):
        reasons["contradiction"] += 1
        return
    view = view_request(session, job)
    if (not view or not view["automatic"] or view["target"] != target or view["source_camera"] != camera
            or args.get("arm") not in (None, view["arm"])):
        reasons["no_permitted_view"] += 1
        return
    if [s["tool"] for s in view["steps"]] != ["capture_keyframe", name]:
        return
    if any(not _permitted(session, job, step, s["tool"], s["args"], available, reasons) for s in view["steps"]):
        return
    if any(s.get("tool") == name and s.get("target_id") == step["target_id"]
           and s.get("args", {}).get("camera") == view["camera"] for s in history.get("remaining", ())):
        reasons["planned"] += 1
        return
    for grade in ("passed", "used"):
        jobs = {c["job_id"] for c in candidates if c["grade"] == grade}
        if jobs:
            hint = method(name, "instance_ref", feature, len(jobs), grade, limit, alternate=True)
            return hint, "instance_ref", "alternate_view", digest(view["camera"])
