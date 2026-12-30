"""Goal-level evidence shared by E's local checks and R's read-only assessment."""
from __future__ import annotations

import re

from .catalog import substitute
from .verification import LOCAL_RULES, gaps_of, verify


def criteria(job):
    # Index 0 always represents the unedited request, even if R omitted a subgoal.
    return [job["task"]["goal"], *job.get("completion_criteria", [])]


def set_criteria(job, items):
    if not isinstance(items, list) or not all(isinstance(x, str) and x.strip() for x in items):
        raise ValueError("completion_criteria 须为非空条件组成的字符串数组")
    job["completion_criteria"] = list(dict.fromkeys(x.strip() for x in items))
    job["pending_criteria"] = criteria(job)


def local_checks(rule, verifiers, facts, last, evidence):
    """Only an absent implementation may defer to R. Failure of a known check is binding."""
    kind = rule["id"]
    if kind in verifiers:
        return verifiers[kind](rule, facts, last), []
    if kind == "all" and rule.get("rules"):
        gaps, missing = [], []
        for sub in rule["rules"]:
            errors, unknown = local_checks(sub, verifiers, facts, last, evidence)
            gaps.extend(errors)
            missing.extend(unknown)
        return gaps, missing
    if kind in LOCAL_RULES or kind == "all":
        return verify(rule, facts, last, evidence), []
    return [], [kind]


# Only a limited set of simple acquisition/computation requests may use an
# R-proposed predicate alone. Unclassified goals receive a separate review.
_READ = re.compile(r"^(?:请)?(?:测量|读取|观察|拍照|采集|查看|measure\b|read\b|inspect\b|capture\b)", re.I)
_CAPTURE_ONLY = re.compile(r"(?:请)?(?:拍照|拍一张照片|采集一帧图像|capture(?: (?:an? )?(?:image|frame))?)[。.]?", re.I)
_COMPUTE = re.compile(r"^(?:请)?(?:计算|解码|求解|decode\b|calculate\b|compute\b|solve\b)", re.I)
_TRANSFER = re.compile(
    r"抓起|夹起|拿起|提起|拾取|搬运|放入|放置|放到|装入|安装|安放|装配|插入|插到|插进|推入|拔出|"
    r"\b(?:pick|lift|place|insert|assemble|install|push|pull)\b", re.I)
_ACTION = re.compile(r"抓取|夹持|锁紧|移[至动到]|撤离|松开|释放|闭合|打开|旋转|拧紧|按压|"
                     r"\b(?:grasp|lock|move|release|rotate|press|open|close)\b", re.I)
_SPLIT = re.compile(r"并且?|然后|之后|再|[，、,;；。]|\b(?:then|and)\b", re.I)
_QUERY = re.compile(r"^(?:请)?(?:检查|确认|判断|识别|检测|核实|验证|inspect\b|check\b|verify\b)", re.I)
_FEEDBACK = {"get_joints", "get_joint_velocities", "get_end_pose", "get_tcp", "get_gripper",
             "get_gripper_feedback", "get_robot_state", "check_arm_status"}
_FRAMES = {"capture", "capture_keyframe", "capture_multi", "capture_after_move"}
_DERIVED = {"measure_region", "measure_assembly", "measure_end_levels", "check_ram_edges",
            "locate", "segment", "depth_stats", "mask_stats", "inspect_image", "get_depth", "get_rgb",
            "color_mask", "point_cloud", "cloud", "crop_cloud", "filter_cloud", "merge_clouds",
            "triangulate", "to_world", "cross_section", "estimate_obb", "fit_plane", "fit_line", "fit_circle", "cloud_stats", "height_profile"}
_ARRAYS = {"get_depth", "get_rgb", "color_mask", "point_cloud", "cloud", "crop_cloud", "filter_cloud",
           "merge_clouds", "cross_section"}
_SKILLS = {"grasp_object", "probe_grasp", "probe_lift", "pick_object", "place_object",
           "pick_and_place", "align_objects", "probe_alignment", "check_holding"}


def _operations(job):
    # A conservative backstop for explicit commands, not a semantic verifier.
    # In particular, observing an already installed part does not require moving it.
    for clause in _SPLIT.split(job["task"]["goal"]):
        clause = clause.strip()
        if not (_READ.match(clause) or _COMPUTE.match(clause) or _QUERY.match(clause)):
            yield clause


def requires_action(job):
    return any(_TRANSFER.search(x) or _ACTION.search(x) for x in _operations(job))


def prerequisites(job, actions):
    if requires_action(job) and not job.get("confirmed_actions"):
        return ["missing_confirmed_operation"]
    if any(_TRANSFER.search(x) for x in _operations(job)):
        if not any(a["state"] == "COMPLETED" and a["intent"]["operation"] in ("move_j", "move_l")
                   for a in actions):
            return ["missing_transfer_motion"]
    return []


def _key(job, rule):
    name = rule.get("value", "$last")[1:].split(".", 1)[0]
    return job.get("last") if name == "last" and name not in job["facts"] else name


def needs_review(job, rule, missing, available):
    if not rule or missing or job["task"].get("completion_criteria"):
        return True
    if rule != job.get("generated_rule"):
        return False
    if job.get("completion_criteria"):
        return True
    goal = job["task"]["goal"].strip()
    # A successful capture proves acquisition only. Keep raw frames out of
    # the evidence sent for visual judgements, even when upload is permitted.
    if _CAPTURE_ONLY.fullmatch(goal) and not job.get("confirmed_actions"):
        return not (rule["id"] == "measured" and
                    job.get("observation_sources", {}).get(_key(job, rule), {}).get("kind") == "frame")
    if _SPLIT.search(goal) or re.search(r"确认|确保|是否|检查|whether|verify", goal, re.I):
        return True
    key = _key(job, rule)
    if re.fullmatch(r"(?:open|close)(?: (?:the )?gripper)?|(?:打开|闭合)夹爪", goal, re.I):
        tool = available.get(key, {}).get("tool")
        width = tool == "get_gripper" or (tool == "get_gripper_feedback" and
                                          rule.get("value", "").endswith(".width_m"))
        return not (job.get("confirmed_actions") and width and rule["id"] in ("equals", "near"))
    if job.get("confirmed_actions") or requires_action(job):
        return True
    if _COMPUTE.match(goal):
        return rule["id"] not in ("near", "equals")
    return not (_READ.match(goal) and available.get(key, {}).get("kind") == "visual" and
                rule["id"] in ("measured", "region_quality_v1"))


def _derived_source(args, ledger, epoch, calibration):
    """Require the input itself to be a reference, not a literal with a borrowed frame ID."""
    def valid(ref):
        if not isinstance(ref, str) or not ref.startswith("$") or ref.startswith("$$"):
            return False
        name = ref[1:].split(".", 1)[0]
        row = ledger.get(name, {})
        return (row.get("kind") in ("frame", "visual", "array") and row.get("after_action") == epoch
                and row.get("calibration") == calibration)

    refs = []
    for field in ("frame", "views", "image", "depth", "cloud", "clouds", "mask", "frame_a", "frame_b",
                  "left", "right", "z"):
        value = args.get(field)
        if value is None:
            continue
        if field in ("views", "frame") and isinstance(value, dict):
            if any(k in value for k in ("rgb", "depth", "frame_id", "K")):
                return False
            refs.extend(value.values())
        elif field == "clouds" and isinstance(value, list):
            refs.extend(value)
        else:
            refs.append(value)
    def valid_masks(mapping):
        if isinstance(mapping, dict):
            return all(valid_masks(v) for v in mapping.values())
        return valid(mapping)

    return (bool(refs) and all(valid(ref) for ref in refs)
            and (args.get("masks") is None or valid_masks(args["masks"])))


def record(session, job, key, step, tool, value):
    """Bind trusted results to the action epoch and calibration, including through frame references."""
    ledger = job.setdefault("observation_sources", {})
    args = step.get("args", {})
    epoch = session.log.latest_action(job["cell"])
    metadata = dict(tool=tool, after_action=epoch, calibration=session.cell.revision)
    kind = None
    if tool in _FRAMES:
        kind = "frame"
    elif tool in _FEEDBACK:
        kind = "feedback"
    elif tool in _DERIVED:
        if _derived_source(args, ledger, epoch, session.cell.revision):
            kind = "image" if tool == "inspect_image" else "array" if tool in _ARRAYS else "visual"
            if kind == "image":
                metadata["image_id"] = value["id"]
            if session.catalog.specs[tool].effect == "measure_end_levels":
                metadata["supplemental"] = True
    elif tool in _SKILLS:
        if isinstance(value, dict) and value.get("observation_id") in job["evidence"]:
            kind = "skill"
    elif ((tool not in session.catalog.definitions and session.catalog.specs[tool].observation)
          or tool in ("probe_view", "activate_observe", "run_recipe")):
        kind = "visual"
    # A global, unsegmented depth summary alone cannot verify a manipulation.
    if tool in ("measure", "measure_color_region_v1", "inspect", "inspect_region", "measure_region") and not any(
            args.get(k) is not None for k in ("selector", "lower", "upper", "roi", "component", "mask")):
        metadata["supplemental"] = True
    ledger.pop(key, None)
    if kind and value is not None and not gaps_of(value):
        ledger[key] = dict(metadata, kind=kind)
    # A new sample can change the verdict. Never cache R's decision across steps.
    job.pop("assessment", None)
    if job.get("completion_criteria"):
        job["pending_criteria"] = criteria(job)


def available(session, job, images=()):
    """A frame ID or array shape alone conveys no visual content to R."""
    epoch = session.log.latest_action(job["cell"])
    delivered = {item["id"] for item in images}
    return {key: dict(row) for key, row in job.get("observation_sources", {}).items()
            if key in job["facts"] and row["after_action"] == epoch
            and row["calibration"] == session.cell.revision and row["kind"] not in ("frame", "array")
            and (row["kind"] != "image" or row["image_id"] in delivered)}


def current_effects(job, available):
    """Summarize live, locally witnessed effects, independent of plan length or model claims."""
    states = {"held": "grasp", "placed": "placed", "aligned": "aligned", "candidate": "grasp_candidate"}
    results = {}
    for key in available:
        record = job["facts"].get(key)
        if isinstance(record, dict):
            proof = job["evidence"].get(record.get("observation_id"), {})
            for field, label in states.items():
                if proof.get(field) is True:
                    results[key] = label
                    break
    return results


# A reference to metadata or a model hint alone cannot support even one condition.
_METADATA = {"arm", "camera", "frame_id", "frame_ids", "time_s", "stamp", "sdk_timestamp", "clock",
             "observation_id", "action_id", "last_action_id", "receipt", "calibration_version", "sync",
             "sync_id", "id", "shape", "array", "dtype", "gaps", "target", "destination", "offset_m",
             "R_base_goal", "source", "hints", "unknown", "selection", "status", "method", "frame"}


def _reference(ref, facts, sources):
    if not isinstance(ref, str) or not ref.startswith("$") or ref.startswith("$$"):
        return None
    name, *fields = ref[1:].split(".")
    if name not in sources or _METADATA.intersection(fields) or fields[-1:] == ["geometry"]:
        return None
    try:
        value = substitute(ref, facts)
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    if value is None or isinstance(value, dict) and ("array" in value or gaps_of(value)):
        return None
    if isinstance(value, (list, dict, str)) and not value:
        return None
    return sources[name]


def assessment_gaps(job, assessment, sources):
    """R supplies the semantic judgement. E owns coverage, evidence identity and freshness."""
    goals = criteria(job)
    job["pending_criteria"] = goals
    if not isinstance(assessment, dict) or not isinstance(assessment.get("checks"), list):
        return ["missing_structured_assessment"]
    gaps = []
    if assessment.get("success") is not True:
        gaps.append("goal_not_confirmed")
    transfer = any(_TRANSFER.search(x) for x in _operations(job))
    covered = set()
    for check in assessment["checks"]:
        index = check.get("criterion") if isinstance(check, dict) else None
        if type(index) is not int or not 0 <= index < len(goals) or index in covered:
            gaps.append("invalid_criterion")
            continue
        explanation = check.get("reason")
        if check.get("satisfied") is not True or not isinstance(explanation, str) or not explanation.strip():
            gaps.append(f"unconfirmed_criterion:{index}")
            continue
        refs = check.get("evidence")
        if not isinstance(refs, list) or not refs:
            gaps.append(f"missing_evidence:{index}")
            continue
        used = [_reference(ref, job["facts"], sources) for ref in refs]
        if not all(used):
            gaps.append(f"invalid_or_stale_evidence:{index}")
        elif index == 0 and transfer and not any(
                row["kind"] in ("skill", "image", "visual") and not row.get("supplemental") for row in used):
            gaps.append("missing_object_outcome_observation")
        else:
            covered.add(index)
    if gaps:
        covered.discard(0)
    job["pending_criteria"] = [goal for i, goal in enumerate(goals) if i not in covered]
    if len(covered) != len(goals):
        gaps.append("incomplete_goal_coverage")
    return gaps


def confirmed(actions):
    return sum(a["state"] == "COMPLETED" and a["intent"]["operation"] in
               ("move_l", "move_j", "set_gripper_width", "probe_contact") for a in actions)
