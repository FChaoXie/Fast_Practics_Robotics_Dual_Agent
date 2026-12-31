"""Task-local evidence counters and bounded selection from explicitly planned probes."""
import hashlib
import json
import math
import re

from harness.registry.catalog import substitute
from harness.validation.completion import requires_action
from harness.runtime.journal import compact
from harness.runtime.observations import references

from harness.registry.tool_contracts import ESTIMATES, PROBES, COMPUTE, CANONICAL

VOLATILE = {"color_device_frame_id", "depth_device_frame_id", "camera_stream_id", "keyframe_path",
            "color_device_time_s", "depth_device_time_s", "time_s", "time", "sdk_timestamp",
            "frame_id", "observation_id", "evaluations", "elapsed_ms", "stamp", "sync_id",
            "snapshot_id", "rgb", "depth"}


def digest(value):
    def data(x):
        if isinstance(x, dict):
            return {k: data(v) for k, v in x.items() if k not in VOLATILE}
        if isinstance(x, (tuple, list)):
            return [data(v) for v in x]
        return x
    return hashlib.sha256(json.dumps(data(compact(value)), sort_keys=True).encode()).hexdigest()


def _target(step):
    """target_id links different estimation methods without passing extra kwargs to tools."""
    args = step.get("args", {})
    if step.get("target_id"):
        return step["target_id"]
    if "part" in args or "first" in args or "fixture_xy" in args:
        return {k: args[k] for k in ("part", "target", "first", "second", "fixture_xy", "masks") if k in args}
    if "target" in args or "selector" in args:
        return args.get("target", args.get("selector"))
    return {k: args[k] for k in ("lower", "upper", "roi", "component", "mask", "cloud",
                                 "uv", "pixel", "pixel_a", "pixel_b", "uv_left", "uv_right",
                                 "masks") if k in args}


def _scene(job, step):
    args = step.get("args", {})
    # Cameras can differ for an explicitly associated target. Never merge two
    # unrelated image regions from different cameras just because both are red.
    sensor = None if step.get("target_id") else [step.get("roles"), args.get("camera"), args.get("arm")]
    return digest([job["task"].get("scene"), step.get("scene"), _target(step), sensor])


def _purpose(job, step):
    """A centroid, orientation and fitted line can all concern one physical object."""
    args = step.get("args", {})
    versions = job.get("fact_versions", {})
    # An exposure ID is not a new measurement question. Preserve versions for
    # non-camera inputs (e.g. a new CAD model or a corrected point set).
    inputs = {}
    for key in references(args):
        node = job.get("fact_nodes", {}).get(key, {})
        if node.get("frames"):
            source = job.get("sources", {}).get(key, {}).get("step", {})
            value = job.get("facts", {}).get(key)
            camera = value.get("camera") if isinstance(value, dict) else None
            inputs[key] = (camera, source.get("args", {}).get("camera"), node.get("scope"))
        elif key in versions:
            inputs[key] = versions[key]
    method = CANONICAL.get(step["tool"], step["tool"])
    return digest([method, step.get("roles"), args, inputs, step.get("evidence_needed")])


def _located(value):
    m = compact(value)
    if isinstance(m, list):
        return len(m) == 3 and all(type(x) in (float, int) for x in m)
    if not isinstance(m, dict):
        return False
    if "measurement" in m:
        return _located(m["measurement"])
    if "objects" in m:
        return len(m["objects"]) == 1 and _located(m["objects"][0])
    for key, size in (("point_base_m", 3), ("point_world_m", 3), ("point_camera_m", 3),
                      ("center", 3), ("pick_xy", 2), ("delta_m", 3), ("levels_m", 2)):
        xyz = m.get(key)
        if isinstance(xyz, list) and len(xyz) == size and all(type(x) in (float, int) for x in xyz):
            return True
    return _positive(m.get("median_m")) or type(m.get("left_m")) in (float, int)


def reset(job):
    for field in ("pose_attempts", "stagnation", "probe_guidance"):
        job.pop(field, None)


def observe(job, step, value, error, *, writes=False, epoch=None):
    name = step["tool"]
    rejected = error.startswith("MotionCheckGap: no_feasible_candidate")
    if name in PROBES or (writes and not rejected and not error.startswith("QualityGap:")):
        reset(job)
        return
    if name in ESTIMATES:
        scene = _scene(job, step)
        prior = job.get("pose_attempts", {})
        purpose = _purpose(job, step)
        same = scene == prior.get("scene") and epoch == prior.get("epoch") and purpose == prior.get("purpose")
        count = prior["count"] + 1 if same else 1
        job.pop("probe_guidance", None)
        state = dict(count=count, scene=scene, purpose=purpose, method=name, epoch=epoch, target=compact(_target(step)),
                     target_id=step.get("target_id"), located=_located(value), gap=bool(error))
        job["pose_attempts"] = job["stagnation"] = state
        return
    if name not in COMPUTE and not rejected and not error.startswith("QualityGap:"):
        job.pop("stagnation", None)
        return
    args = step.get("args", {})
    prior = job.get("pose_attempts", {})
    if (name in ("check_quality", "verify_view") and prior.get("count", 0) >= 2
            and prior.get("epoch") == epoch and args.get("measurement") == "$" + job.get("last", "")):
        job["stagnation"] = dict(prior, gap=bool(error))
        return
    scene = digest([_scene(job, step), args.get("measurement"), args.get("criteria")])
    current = digest([name, error or value])
    prev = job.get("stagnation", {})
    same = scene == prev.get("scene") and epoch == prev.get("epoch")
    # Pure previews and IK retain the old no-progress policy. A new feasible
    # path is progress, unlike small depth fluctuations at a fixed object.
    count = prev["count"] + 1 if same and (current == prev.get("result") or
                                         (error and prev.get("gap"))) else 1
    job["stagnation"] = dict(count=count, scene=scene, result=current, gap=bool(error), epoch=epoch,
                             target_id=step.get("target_id"), target=compact(_target(step)))


def needs_revision(job, step, session):
    """Before a third duplicate, return a physical plan to R. Preserve read-only jobs."""
    state = job.get("pose_attempts", {})
    if (job.get("plan_source") != "model" or job.get("quality_hold") or step["tool"] not in ESTIMATES
            or state.get("count", 0) < 2 or not state.get("located")
            or state.get("purpose") != _purpose(job, step)
            or state["scene"] != _scene(job, step) or not job.get("probe_guidance")):
        return False
    # A specific missing observation can justify additional measurement.
    reason = step.get("evidence_needed")
    if isinstance(reason, str) and reason.strip():
        return False
    if state.get("epoch") != session.log.latest_action(job["cell"]):
        return False
    if requires_action(job) or job.get("probes") or job["task"].get("probes"):
        return True
    outline = " ".join(str(line) for line in job.get("reference_outline", ()))
    names = set(re.findall(r"[a-zA-Z_]\w*", outline, re.ASCII))
    names.update(s["tool"] for s in job["steps"])
    return any(n in session.catalog.specs and session.resolve(n)["writes"] for n in names)


def eligible(session, job, state, probe):
    name = probe.get("tool")
    if name not in PROBES or probe.get("eligible", True) is not True:
        return False
    args = probe.get("args", {})
    if not isinstance(args, dict) or (probe.get("target_id") and probe["target_id"] != state.get("target_id")):
        return False
    if job.get("quality_hold") and name != "probe_view":
        return False
    if state.get("located") is False:
        return False  # No target evidence. Obtain observations before moving.
    try:
        if session:
            inv = session.cell.inventory
            if not session.resolve(name)["bound"]:
                return False
            roles = inv.resolve_roles(probe.get("roles"))
            args = substitute(args, {**job["facts"], "roles": roles, "task": job["task"]})
            if args.get("camera"):
                camera = inv.choose("camera", args["camera"])
                if camera not in inv.candidates("camera"):
                    return False
                if name == "probe_view" and inv.devices[camera].get("mounted_on") not in inv.candidates("arm"):
                    return False
            if args.get("arm") and inv.choose("arm", args["arm"]) not in inv.candidates("arm"):
                return False
        if name == "probe_view":
            from harness.perception.active_view import pose
            pose(args["T_base_camera"])
            return bool(args.get("camera"))
        if state.get("gap") or not args.get("target"):
            return False
        # A successful trial already has object-at-fingers evidence. After
        # repeated previews a lift can rely on it, subject to the live recheck.
        if name != "probe_lift" and (not state.get("located") or not state.get("target")):
            return False
        if not probe.get("target_id") and state.get("target") and state["target"] not in (
                args["target"], probe["args"].get("target")):
            return False
        if not _positive(args.get("tolerance_m")):
            return False
        if name == "probe_alignment":
            # Do not turn an unverified vertical correction into an insertion.
            return ("destination" in args and _positive(args.get("max_translation_m"))
                    and bool(args.get("axes", "xy")) and not set(args.get("axes", "xy")) - set("xy"))
        if session:
            from harness.runtime.execution import Invocation
            from harness.grasp.manipulation import _grasp, _worker
            ctx = Invocation(session, job, "probe_selection")
            arm = _worker(ctx, args.get("arm"))
            baseline = _grasp(ctx, arm)
            if name == "probe_grasp":
                # A suspended trial may still have the object between the jaws.
                # Do not automatically close again to repair a lost observation.
                return not baseline.get("candidate") and "grasp_rotation" not in baseline
            return (baseline.get("candidate") is True and baseline.get("target") == args["target"]
                    and "lift" not in baseline and _positive(args.get("lift_m")))
        return name != "probe_lift"
    except (LookupError, ValueError, TypeError, AttributeError):
        return False


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def schedule(job, step, index, *, retry=False, session=None, before_repeat=False):
    state = job.get("pose_attempts" if before_repeat else "stagnation", {})
    if state.get("count", 0) < 2:
        return
    if not retry and index < len(job["steps"]):
        upcoming = job["steps"][index]
        reason = upcoming.get("evidence_needed")
        if isinstance(reason, str) and reason.strip():
            return
        name = upcoming["tool"]
        if name in ESTIMATES and (state.get("purpose") != _purpose(job, upcoming)
                                  or state.get("scene") != _scene(job, upcoming)):
            return
        if name in (*PROBES, "check_quality", "verify_view") or (
                session and name in session.catalog.specs and session.resolve(name)["writes"]):
            return  # The next planned step already acts. Never displace a stop.
    blocked = session and (session.log.outstanding(session.cell.id) or session.log.motion_lock(session.cell.id))
    if blocked:
        instruction = "Resolve the pending receipt or motion lock before issuing another command."
    elif state.get("located") is False:
        instruction = "The target position is uncertain. Obtain a better view, confirm the target identity and check its depth."
    elif job.get("quality_hold"):
        instruction = "Propose only a constrained probe_view candidate, then repeat the measurement under the original criteria."
    else:
        instruction = ("After two estimates, propose a constrained view change, approach, test grasp or correction, then remeasure. "
                       "A test lift needs a grasp baseline for the same arm and target. Confirm the orientation before insertion.")
    job["probe_guidance"] = dict(count=state["count"], target=state.get("target"), method=state.get("method"),
                                 located=state.get("located"), instruction=instruction)
    options = step.get("probes") or job.get("probes") or job["task"].get("probes", [])
    if blocked or not isinstance(options, list):
        return
    for probe in options:
        if not isinstance(probe, dict) or not eligible(session, job, state, probe):
            continue
        key = digest([state["scene"], probe["tool"], probe.get("args"), probe.get("roles")])
        tried = job.setdefault("attempted_probes", [])
        if key in tried:
            continue
        tried.append(key)
        paths = job.get("paths", {})
        # Preserve pre-existing receipt ownership even when insertion precedes
        # the failed step. A retry must never accidentally own a probe's receipt.
        new_paths = {str(i+(i >= index)): paths.get(str(i), f"v{job['version']}/{i}")
                     for i in range(len(job["steps"]))}
        new_paths[str(index)] = f"v{job['version']}/probe-{len(tried)}"
        job["paths"] = new_paths
        inserted = dict(probe, local_probe=True)
        inserted.setdefault("as", "last_probe")
        job["steps"].insert(index, inserted)
        reset(job)
        return {"probe": probe["tool"], "scene": state["scene"], "attempts": state["count"],
                "retry_original": retry, "path": new_paths[str(index)]}
