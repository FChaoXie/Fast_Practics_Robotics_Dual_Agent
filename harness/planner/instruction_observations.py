"""Match one-time observation requests to executor evidence. Never authorize a write."""
from __future__ import annotations

import re

from harness.registry.tool_contracts import CATEGORY
from harness.runtime.observations import current


_BOTH = re.compile(
    r"check both arms(?:' current status| and confirm the current motion conditions)?"
    r"|(?:obtain|read) (?:fresh )?feedback from both arms(?: and verify that they are stationary and ready)?"
    r"|perform (?:fresh )?(?:read-only )?status checks on both arms"
    r"(?: using check_arm_status(?: with wait_for_reached=true)?)?"
    r"|use check_arm_status(?: with wait_for_reached=true)? to obtain fresh feedback from both arms"
    r"|(?:检查|核对|读取)(?:两臂|双臂|两个机械臂)(?:的)?(?:当前|最新)?(?:状态|反馈)")
_ONE_ARM = re.compile(
    r"(?:check|read) (?:the )?([\w-]+) arm(?:'s)? (?:current )?status"
    r"|(?:检查|读取|核对)(左|后|观察|执行)臂的?(?:当前|最新)?状态"
    r"|(?:use|run|call) check_arm_status with (?:arm=[\x22']?([\w-]+)[\x22']? and )?wait_for_reached=true")
_FRAMES = re.compile(
    r"(?P<after>after lifting, )?(?:capture|take|obtain|refresh) (?:a |an )?(?:fresh |new )?"
    r"(?:(?P<source>(?!visual )[\w-]+(?: wrist)?) (?:camera )?)?(?P<frame>images?|photos?|frames?|visual observations?|observations?)"
    r"(?: (?:from|using|with) (?:the )?(?P<camera>[\w-]+(?: wrist)?)(?: cameras?)?)?"
    r"|(?:用|使用)?(?P<cn>[a-z0-9_-]+|固定相机|左腕相机|后腕相机)?(?:重新|再)?(?:拍照|拍摄|采集)(?:一张)?(?:新的?|最新的?)?(?:图像|照片)?")
_HOLD = re.compile(
    r"(?:use |run |call )?check_holding(?: with arm=[\x22']?([\w-]+)[\x22']?"
    r"(?: and camera=[\x22']?([\w-]+)[\x22']?)?)?"
    r"(?: to revalidate the (?:existing|original|current) grasp"
    r"(?: using the original target, grasp baseline, and contact criteria)?)?"
    r"|revalidate the (?:existing|original|current) grasp"
    r"(?: using fresh visual observations, gripper width, measured effort, and the original grasp receipt)?"
    r"|(?:重新验证|复核|复查)(?:当前|已有|原有)?抓取(?:状态)?")
_READ = re.compile(
    r"(?:(?:run|call|execute|read) |(?:调用|执行|读取)\s*)([a-z][a-z0-9_]*)(?: once|一次)?"
    r"(?: (?:with |for |on )?(arm|camera|target_id)=[\x22']?([\w-]+)[\x22']?)?")
_CAPTURE = {"capture", "capture_keyframe", "capture_multi", "capture_after_move"}
_CAMERAS = {"固定相机": "fixed", "左腕相机": "left_wrist", "后腕相机": "rear_wrist"}
_ARMS = {"左": "left", "后": "rear", "观察": "observer", "执行": "operator"}


def _later(row, path):
    """Old journals have only the plan version. Same-version work needs a snapshot."""
    step = re.match(r"v(\d+)/", path or "")
    return bool(step and int(step[1]) > row.get("issued", {}).get("version", row.get("version", 0)))


def _readings(job, row, tools=None, *, existing=False):
    issued = row.get("issued", {})
    versions = issued.get("fact_versions")
    epoch = job.get("instruction_epoch", job.get("last_dispatch", {}).get(
        "action_id", job.get("last_action_id", issued.get("epoch"))))
    calibration = job.get("execution_profile", {}).get("calibration")
    for key, source in job.get("observation_sources", {}).items():
        tool = source.get("tool")
        if tools and tool not in tools:
            continue
        node = job.get("fact_nodes", {}).get(key, {})
        version = source.get("version")
        if not node or not version or node.get("tool") != tool or not node.get("observation_derived"):
            continue
        if versions is None:
            if not _later(row, node.get("path")):
                continue
        elif version <= versions.get(key, 0):
            # A current state question can reuse the last live exposure.
            # Explicit fresh reads and failed-search recovery always need new evidence.
            value = job.get("facts", {}).get(key)
            camera = value.get("camera") if isinstance(value, dict) else None
            if (not existing or not isinstance(camera, str) or version != versions.get(key)
                    or epoch != issued.get("epoch") or not value.get("frame_id")
                    or job.get("instruction_exposures", {}).get(camera) != value["frame_id"]):
                continue
        if (node.get("alias") or node.get("stale_input") or source.get("after_action") != epoch
                or node.get("epoch") != epoch or node.get("version") != version
                or node.get("status") not in ("valid", "frozen") or not isinstance(node.get("deps"), dict)
                or source.get("calibration") != node.get("calibration")
                or calibration and calibration != node.get("calibration")
                or source.get("dependencies", {}) != node.get("deps") or not current(job, key)):
            continue
        value = job["facts"][key]
        if (not isinstance(value, dict) or not value or value.get("stale") or value.get("gaps")
                or value.get("error") or value.get("ok") is False
                or isinstance(value.get("quality"), dict) and value["quality"].get("ok") is False):
            continue
        yield key, value, node, source


def _pending():
    return dict(scope="observation", status="pending")


def _done(readings, remaining=None):
    facts = {key: node["version"] for key, _, node, _ in readings}
    result = dict(scope="observation", status="completed",
                  receipt=dict(kind="observation", facts=facts, epoch=readings[0][2].get("epoch")))
    if remaining:
        result["remaining"] = remaining
    return result


def _captures(job, row, camera=None, count=1, *, after=False, tools=_CAPTURE):
    exposures = {}
    requested = set(job.get("camera_ids", ())) if camera in ("each", "all") else {camera} if camera else set()
    if camera and not requested:
        return []
    seen = set()
    for reading in _readings(job, row, tools):
        _, value, node, source = reading
        if source.get("kind") != "frame":
            continue
        if after and not any(r.get("kind") in ("trial", "transport") and r.get("receipt_id")
                             and r["receipt_id"] == node["epoch"] for r in row.get("closed_clauses", {}).values()):
            continue
        frames = value.values() if source["tool"] == "capture_multi" else (value,)
        for frame in frames:
            if not isinstance(frame, dict) or frame.get("stale") or frame.get("gaps"):
                continue
            if not frame.get("camera") or requested and frame["camera"] not in requested:
                continue
            fid = frame.get("frame_id")
            if (fid and fid not in row.get("issued", {}).get("frames", ())
                    and fid in source.get("frames", ()) and fid in node.get("frames", ())
                    and ("last_action_id" not in frame or (frame["last_action_id"] or None) == node["epoch"])):
                exposures[fid] = reading
                seen.add(frame["camera"])
                if len(exposures) >= count and requested <= seen:
                    return list(exposures.values())
    return []


def _arms(job, row, line, arms):
    if not arms or None in arms:
        return []
    wait = "wait_for_reached=true" in line
    stable = wait or "stationary and ready" in line or "motion conditions" in line
    found = {}
    for reading in _readings(job, row, {"check_arm_status"}):
        _, value, _, source = reading
        if (source.get("kind") != "feedback" or value.get("arm") not in arms or value.get("online") is not True
                or value.get("faults") or value.get("dispatch_blockers") or value.get("dispatch_ready") is False
                or wait and value.get("phase") != "controller_wait"
                or stable and not all(value.get(k) is True for k in ("controller_reached", "stable", "stationary"))):
            continue
        found[value["arm"]] = reading
    return list(found.values()) if found.keys() == arms else []


def _revalidate(job, row, arm, camera, *, supersedable):
    binding = row.get("gripper_binding", {})
    issued = row.get("issued", {}).get("grasps", {})
    roles = job.get("execution_profile", {}).get("roles", {})
    arm = roles.get(arm, arm) or binding.get("arm") or roles.get("operator")
    close = binding.get("close_id") or issued.get(arm)
    base = job.get("grasp_baselines", {}).get(arm, {})
    if (not close or close != base.get("action_id") or binding.get("arm", arm) != arm
            or base.get("calibration") != job.get("execution_profile", {}).get("calibration")
            or not base.get("target") or base.get("invalid_gaps") or base.get("recheck") == "invalid"):
        return _pending()
    for reading in _readings(job, row, {"check_holding"}):
        _, value, node, source = reading
        proof = job.get("evidence", {}).get(value.get("observation_id"), {})
        if (source.get("kind") == "skill" and proof.get("arm") == arm and proof.get("target") == base["target"]
                and proof.get("frame_id") in node.get("frames", ()) and proof.get("candidate") is True
                and proof.get("action_id") == node["epoch"] and proof.get("physical_proof") is not False
                and (not camera or proof.get("camera") == camera)):
            return _done([reading])
    # A later accepted decision resolves an old request to restore the candidate.
    # It cannot establish measured co-motion or satisfy a new inspection request.
    decision = job.get("holding_decisions", {}).get(arm, {})
    if (supersedable and decision.get("accepted") is True and decision.get("action_id")
            and decision.get("status") not in ("revoked", "observation_invalidated")
            and decision.get("target") == base["target"] and decision.get("close_id") == close
            and decision.get("calibration") == base.get("calibration") and _later(row, decision.get("path"))):
        return dict(scope="observation", status="expired", receipt=dict(
            kind="holding_decision", device=arm, close_id=close, receipt_id=decision["action_id"]))
    return _pending()


def evaluate(job, row, text):
    """Return a scoped evaluation, or None for an unsupported or continuing instruction."""
    line = " ".join(text.casefold().replace("`", "").split()).rstrip(".!。！;；")
    line = re.sub(r"^(?:\d+[.)、]\s*)?(?:(?:please |first, |请|首先，?))*", "", line)
    roles = job.get("execution_profile", {}).get("roles", {})
    # A bare "Use TOOL." selects a provider for the job. An explicit call
    # or a scoped revalidation has a separate completion condition.
    if line == "use check_holding":
        return
    combined = {
        "update the current robot states, capture fresh images, and re-evaluate the planned trajectory and inter-arm clearance":
            ("Re-evaluate the planned trajectory and inter-arm clearance.", True),
        "verify joint position stability and velocity feedback, then re-evaluate the complete trajectory and inter-arm clearance":
            ("Re-evaluate the complete trajectory and inter-arm clearance.", False),
        "check joint positions, velocities, controller arrival status, and feedback freshness": (None, False),
    }
    if line in combined:
        arms = {roles.get("operator"), roles.get("observer")}
        checks = _arms(job, row, "motion conditions", arms) if len(arms) == 2 else []
        remainder, images = combined[line]
        if not checks:
            return _pending()
        if images:
            frames = _captures(job, row, count=2)
            if not frames:
                return _pending()
            checks.extend(frames)
        return _done(checks, remainder)
    if hold := _HOLD.fullmatch(line):
        return _revalidate(job, row, *hold.groups(), supersedable="revalidate" in line or "抓取" in line)
    if arm := _ONE_ARM.fullmatch(line):
        name = arm[1] or _ARMS.get(arm[2]) or arm[3] or "operator"
        reads = _arms(job, row, line, {roles.get(name, name)})
        return _done(reads) if reads else _pending()
    head, _, tail = line.partition(" and refresh the alignment measurements")
    if head != line and tail:
        return
    both, _, images = head.partition(" and obtain fresh visual observations")
    if _BOTH.fullmatch(both) and not images:
        arms = {roles.get("operator"), roles.get("observer")}
        reads = _arms(job, row, both, arms) if len(arms) == 2 else []
        if not reads:
            return _pending()
        if both != head:
            captures = _captures(job, row, count=2)
            if not captures:
                return _pending()
            reads.extend(captures)
        return _done(reads, "Refresh the alignment measurements." if head != line else None)
    if frame := _FRAMES.fullmatch(line):
        camera = frame["camera"] or frame["cn"] or frame["source"]
        if frame["camera"] and frame["source"]:
            return
        if camera:
            camera = _CAMERAS.get(camera, camera.replace(" ", "_"))
        reads = _captures(job, row, camera, 2 if (frame["frame"] or "").endswith("s") else 1,
                          after=bool(frame["after"]))
        return _done(reads) if reads else _pending()
    if direct := _READ.fullmatch(line):
        name, field, device = direct.groups()
        if field == "arm":
            device = roles.get(device, device)
        if name == "check_holding":
            if field != "target_id":
                return _revalidate(job, row, device if field == "arm" else None,
                                   device if field == "camera" else None, supersedable=False)
            return
        if name in _CAPTURE and field in (None, "camera"):
            reads = _captures(job, row, device, tools={name})
            return _done(reads) if reads else _pending()
        if name == "check_arm_status" and field in (None, "arm"):
            reads = _arms(job, row, line, {device or roles.get("operator")})
            return _done(reads) if reads else _pending()
        if name in _CAPTURE or name in ("check_arm_status", "remember", "inspect_image"):
            return
        if name in CATEGORY and CATEGORY[name] not in ("feedback", "vision", "geometry"):
            return
        for reading in _readings(job, row, {name}):
            _, value, node, source = reading
            if source.get("kind") not in ("feedback", "visual") or source.get("supplemental"):
                continue
            if field and (node if field == "target_id" else value).get(field) != device:
                continue
            return _done([reading])
        if name in CATEGORY:
            return _pending()
