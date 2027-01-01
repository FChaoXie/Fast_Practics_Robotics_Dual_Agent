"""Goal-level evidence shared by E's local checks and R's read-only assessment."""
from __future__ import annotations

from copy import deepcopy
import re

from harness.registry.catalog import substitute
from harness.validation import process
from harness.validation.verification import LOCAL_RULES, gaps_of, measured_hold, verify
from harness.runtime.observations import current, references
from harness.registry.tool_contracts import DERIVED


def criteria(job):
    # Index 0 always represents the unedited request, even if R omitted a subgoal.
    return [job["task"]["goal"], *job.get("completion_criteria", [])]


def set_criteria(job, items):
    if not isinstance(items, list) or not all(isinstance(x, str) and x.strip() for x in items):
        raise ValueError("completion_criteria must be an array of nonempty strings.")
    job["completion_criteria"] = list(dict.fromkeys(x.strip() for x in items))
    _statuses(job)


def _statuses(job):
    # Indexing always starts at the original goal. Appending mandatory checks
    # cannot invalidate prior indices, but replacing text must lose its verdict.
    previous = job.get("criterion_status", [])
    rows = []
    for index, goal in enumerate(criteria(job)):
        kind = process.category(job, index, goal)
        if index < len(previous) and previous[index].get("text") == goal and previous[index].get("type") == kind:
            row = dict(previous[index])
        else:
            row = dict(criterion=index, text=goal, status="pending", evidence=[])
        row["type"] = kind
        row["requires"] = process.REQUIRES[row["type"]]
        rows.append(row)
    job["criterion_status"] = rows
    _publish_pending(job)
    return rows


def _publish_pending(job):
    job["pending_criteria"] = [r["text"] for r in job["criterion_status"] if r["status"] != "verified"]


def _refresh(job, epoch, revision):
    rows = _statuses(job)
    for row in rows:
        if row["status"] != "verified":
            continue
        for ref in row["evidence"]:
            if ref.startswith("@") and not process.matches(
                    job, row["text"], row["type"], job.get("process_witnesses", {}).get(ref, {})):
                row.update(status="stale", gap="process_mismatch:" + ref)
                break
        for key, version in row.get("versions", {}).items():
            source = job.get("observation_sources", {}).get(key)
            if (not source or source.get("version") != version or source.get("after_action") != epoch
                    or source.get("calibration") != revision or not current(job, key)
                    or job.get("fact_nodes", {}).get(key, {}).get("stale_input")):
                row.update(status="stale", gap="source_changed:" + key)
                break
    if any(row["status"] != "verified" for row in rows[1:]) and rows[0]["status"] == "verified":
        rows[0].update(status="pending", gap="incomplete_goal_coverage")
    _publish_pending(job)
    return rows


def progress_context(session, job, actions):
    """Review-only witnesses are never available to tool substitution or current state checks."""
    witnesses = process.collect(session, job, actions)
    rows = _refresh(job, session.log.latest_action(job["cell"]), session.cell.revision)
    return dict(process=witnesses, status=[{k: deepcopy(v) for k, v in row.items()
                                          if k not in ("text", "versions")} for row in rows])


def local_result(job, rule, gaps):
    """Record the original goal's local verdict, never certify uncited subgoals."""
    goal = _statuses(job)[0]
    goal.update(status="pending" if gaps else "verified",
                evidence=["$" + key for key in sorted(set(references(rule)))], versions={})
    goal["verifier"] = (rule or {}).get("id")
    if gaps:
        goal["gap"] = str(gaps[0])[:250]
    else:
        goal.pop("gap", None)
    _publish_pending(job)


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
_READ = re.compile(r"^(?:please\s+)?(?:measure|read|observe|inspect|capture|take a photo)\b", re.I)
_CAPTURE_ONLY = re.compile(r"(?:please\s+)?(?:take a photo|capture(?: (?:an? )?(?:image|frame|photo))?)\.?", re.I)
_COMPUTE = re.compile(r"^(?:please\s+)?(?:decode|calculate|compute|solve)\b", re.I)
_ASSEMBLY = re.compile(r"\b(?:install|insert|assemble|mount)\b|安装|插入|插到|插好|装配|装到|装入|装上", re.I)
_TRANSFER = re.compile(r"\b(?:pick|lift|carry|transfer|place|insert|assemble|install|mount|push|pull)\b|"
                       r"拾取|拿起|抓取|提起|搬运|移至|放置|放入|放到|推入|拉出", re.I)
_ACTION = re.compile(r"\b(?:grasp|grip|lock|move|withdraw|retract|release|rotate|tighten|press|open|close)\b|"
                     r"抓住|夹持|夹紧|松开|张开|闭合|移动|旋转|锁紧|按下|打开|关闭|撤离|对齐", re.I)
_SPLIT = re.compile(r"[,;，。；]|\.(?=\s+\S)|\b(?:then|and|afterwards)\b|然后|随后|接着|再(?=将|把|安装|插|放|拿|抓)|并且|并", re.I)
_QUERY = re.compile(r"^(?:(?:please\s+)?(?:inspect|check|verify|confirm|determine|identify|detect|"
                    r"do not|don't|never)\b|(?:请|帮我|只|仅|先)*(?:检查|确认|检测|测量|读取|观察|拍摄|"
                    r"判断|查看|验证|识别|计算|查询|禁止|勿|别|不要|无需|不需要))", re.I)


def _operations(job):
    # Explicit task intent belongs to the caller. Never take it from an R revision.
    for clause in _SPLIT.split(job["task"]["goal"]):
        clause = (clause or "").strip()
        if clause and not (_READ.match(clause) or _COMPUTE.match(clause) or _QUERY.match(clause)):
            yield clause


def intent(job):
    supplied = job["task"].get("intent")
    if supplied:
        return supplied
    clauses = list(_operations(job))
    for kind, pattern in (("assembly", _ASSEMBLY), ("transfer", _TRANSFER), ("action", _ACTION)):
        if any(pattern.search(x) for x in clauses):
            return kind
    return "observe"


def requires_action(job):
    return intent(job) != "observe"


_PLACE = re.compile(r"\b(?:place|transfer|deposit|drop|put down)\b|放置|放入|放到|放下|搬运", re.I)
_PICK = re.compile(r"\b(?:lift|pick|grasp)\b|抓取|拿起|拾取|提起", re.I)
_JAW = re.compile(r"\b(?:open|close)\b.{0,25}\b(?:jaw|gripper)s?\b|(?:开|闭合|松开|合上)夹爪|夹爪.{0,8}(?:打开|闭合|松开)", re.I)


def _outcome(job):
    clauses = list(_operations(job))
    if any(_PLACE.search(x) for x in clauses):
        return "placed"
    if any(_PICK.search(x) for x in clauses):
        return "held"
    return None


def _has_rule(rule, kind):
    if rule.get("id") == "all":
        return any(_has_rule(child, kind) for child in rule.get("rules", ()))
    return rule.get("id") == kind


_MOVES = ("move_j", "move_l")


def _process_gaps(job, actions, operation):
    """Match ordered effects to distinct receipts, even across replans and restarts."""
    constraints = job["task"].get("constraints", {})
    required = constraints.get("required_actions", [])
    if not isinstance(required, list):
        return ["invalid_required_actions"]
    roles = job.get("execution_profile", {}).get("roles", {})
    expected = []
    for index, item in enumerate(required):
        if (not isinstance(item, dict) or set(item) != {"operation", "arm"}
                or any(not isinstance(v, str) or not v.strip() for v in item.values())):
            return [f"invalid_required_action:{index}"]
        expected.append((roles.get(item["arm"], item["arm"]), item["operation"]))

    completed = [a for a in actions if a["state"] == "COMPLETED"]
    if (operation == "assembly" and roles.get("operator")
            and not any(op in (*_MOVES, "motion") for _, op in expected)):
        # The observer may move for a better picture. That motion alone
        # cannot stand in for an operation by the designated worker.
        expected.append((roles["operator"], "motion"))
    if not expected:
        return []
    matched = []
    widths = {}
    for action in completed:
        intent = action["intent"]
        arm, name = intent["device"], intent["operation"]
        release = False
        if name == "set_gripper_width":
            width = action.get("details", {}).get("feedback", {}).get("width_m")
            if width is None:
                width = intent.get("args", {}).get("width_m")
            previous = widths.get(arm)
            release = (type(width) in (int, float) and type(previous) in (int, float)
                       and width > previous)
            widths[arm] = width
        actor, effect = expected[len(matched)]
        if actor == arm and (name == effect or effect == "motion" and name in _MOVES
                             or effect == "release" and release):
            matched.append(dict(arm=arm, operation=effect, action_id=action["id"]))
            if len(matched) == len(expected):
                break
    job["process_evidence"] = matched
    if len(matched) != len(expected):
        actor, effect = expected[len(matched)]
        return [f"missing_required_action:{len(matched)}:{actor}:{effect}"]
    return []


def prerequisites(job, actions):
    job.pop("process_evidence", None)
    minimum = job["task"].get("constraints", {}).get("min_final_images", 0)
    if type(minimum) is not int or minimum < 0:
        return ["invalid_min_final_images"]
    operation = intent(job)
    if operation != "observe" and not job.get("confirmed_actions"):
        return ["missing_confirmed_operation"]
    if operation != "observe" and any(_JAW.search(x) for x in _operations(job)):
        if not any(a["state"] == "COMPLETED" and a["intent"]["operation"] == "set_gripper_width"
                   for a in actions):
            return ["missing_gripper_operation"]
    if operation in ("transfer", "assembly"):
        if not any(a["state"] == "COMPLETED" and a["intent"]["operation"] in _MOVES
                   for a in actions):
            return ["missing_transfer_motion"]
    return _process_gaps(job, actions, operation)


def require_assembly_criteria(job):
    """No model-supplied one-line test can remove the physical outcome checks."""
    if intent(job) != "assembly" or job.get("assembly_criteria"):
        return
    mandatory = ["Identify the requested part and its intended destination.",
                 "Verify the measured final position at that destination.",
                 "Verify the requested assembled state including any required locks or seating."]
    job["assembly_criteria"] = mandatory
    set_criteria(job, [*job.get("completion_criteria", ()), *mandatory])


def _key(job, rule):
    name = rule.get("value", "$last")[1:].split(".", 1)[0]
    return job.get("last") if name == "last" and name not in job["facts"] else name


def freshness_gaps(session, job, rule):
    """Only final observations must be live. Targets can refer to historical baselines."""
    if rule.get("id") == "all":
        return [gap for sub in rule.get("rules", ()) for gap in freshness_gaps(session, job, sub)]
    epoch = session.log.latest_action(job["cell"])
    nodes = job.get("fact_nodes", {})
    roots = list(references(rule["value"])) if "value" in rule else [job.get("last")]
    seen = set()
    while roots:
        name = roots.pop()
        if name == "last" and name not in nodes:
            name = job.get("last")
        if name in seen or name not in nodes:
            continue
        seen.add(name)
        node = nodes[name]
        spec = session.catalog.specs.get(node["tool"])
        if (node.get("frames") or node.get("observation_derived") or spec and (spec.evidence or spec.observation)):
            if (node.get("stale_input") or not current(job, name) or node.get("epoch") != epoch
                    or node.get("calibration") != session.cell.revision):
                return [f"stale_final_observation:{name}"]
        roots.extend(k for k in node.get("deps", {}) if k not in node.get("identity_deps", ()))
    return []


def needs_review(job, rule, missing, available):
    if (not rule or missing or job.get("completion_criteria") or job["task"].get("completion_criteria")
            or job["task"].get("constraints", {}).get("min_final_images")):
        return True
    if intent(job) == "assembly":
        return True
    if intent(job) == "transfer":
        required = {"placed": "placed", "held": "grasp"}.get(_outcome(job))
        if not required or not _has_rule(rule, required):
            return True
    if rule != job.get("generated_rule"):
        return False
    goal = job["task"]["goal"].strip()
    # A successful capture proves acquisition only. Keep raw frames out of
    # the evidence sent for visual judgements, even when upload is permitted.
    if _CAPTURE_ONLY.fullmatch(goal) and not job.get("confirmed_actions"):
        return not (rule["id"] == "measured" and
                    job.get("observation_sources", {}).get(_key(job, rule), {}).get("kind") == "frame")
    if _SPLIT.search(goal) or re.search(r"\b(?:confirm|ensure|whether|check|verify)\b", goal, re.I):
        return True
    key = _key(job, rule)
    if re.fullmatch(r"(?:open|close)(?: (?:the )?gripper)?", goal, re.I):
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
    # Literal coordinates are allowed as a requested sample location. If
    # calculated, their source (including the pose) must also be current.
    for field in ("uv", "uv_left", "uv_right", "pixel", "pixel_a", "pixel_b",
                  "T_world_camera", "T_reference_camera"):
        refs.extend("$" + key for key in references(args.get(field)))

    def valid_masks(mapping):
        if isinstance(mapping, dict):
            return all(valid_masks(v) for v in mapping.values())
        return valid(mapping)

    return (bool(refs) and all(valid(ref) for ref in refs)
            and (args.get("masks") is None or valid_masks(args["masks"])))


def supplemental(tool, args):
    """A proposal or unsegmented scene statistic cannot verify an object outcome."""
    if tool in ("preview", "discover_regions", "depth_stats", "mask_stats", "measure_end_levels"):
        return True
    if tool in ("probe_view", "activate_observe", "find_object"):
        return not args.get("target")
    if tool in ("measure", "inspect", "measure_region"):
        selector = args.get("selector")
        bounds = {**(selector if isinstance(selector, dict) else {}), **args}
        lower, upper = bounds.get("lower"), bounds.get("upper")
        return (lower is None or upper is None or
                (isinstance(lower, list) and isinstance(upper, list)
                 and lower == [0, 0, 0] and upper == [255, 255, 255]))
    return False


def record(session, job, key, step, tool, value):
    """Bind trusted results to the action epoch and calibration, including through frame references."""
    ledger = job.setdefault("observation_sources", {})
    args = step.get("args", {})
    node = job.get("fact_nodes", {}).get(key)
    epoch = node["epoch"] if node and "epoch" in node else session.log.latest_action(job["cell"])
    metadata = dict(tool=tool, after_action=epoch, calibration=session.cell.revision)
    if node:
        metadata.update(version=node["version"], dependencies=dict(node["deps"]), frames=list(node["frames"]))
    spec = session.catalog.specs[tool]
    kind = spec.evidence
    if tool in DERIVED:
        if not (_derived_source(args, ledger, epoch, session.cell.revision) and current(job, key)):
            kind = None
        elif kind == "image":
            metadata["image_id"] = value["id"]
        if any(ledger.get(parent, {}).get("supplemental") for parent in references(args)):
            metadata["supplemental"] = True
    elif kind == "skill":
        proof = job["evidence"].get(value.get("observation_id")) if isinstance(value, dict) else None
        if not proof:
            kind = None
        else:
            metadata["outcome"] = next((flag for flag in ("placed", "aligned", "held")
                                        if proof.get(flag) is True and (flag != "held" or measured_hold(proof))), None)
            if not metadata["outcome"]:
                metadata["supplemental"] = True
    elif kind == "recipe":
        fields = value.get("evidence_fields", {})
        selected = fields.get("result", {})
        kind = selected.get("kind")
        metadata.update(evidence_fields=fields, supplemental=selected.get("supplemental", True))
    if node and node.get("stale_input"):
        kind = None
    if supplemental(spec.canonical, args):
        metadata["supplemental"] = True
    if isinstance(value, dict) and isinstance(value.get("selection"), dict):
        if value["selection"].get("selected_index") is None:
            metadata["supplemental"] = True
    ledger.pop(key, None)
    if kind and value is not None and not gaps_of(value):
        ledger[key] = dict(metadata, kind=kind)
    # A final verdict is never reused. Display progress on unrelated criteria
    # until their own sources, calibration, or action epoch change.
    job.pop("assessment", None)
    if job.get("completion_criteria") or job.get("criterion_status"):
        _refresh(job, session.log.latest_action(job["cell"]), session.cell.revision)


def available(session, job, images=()):
    """A frame ID or array shape alone conveys no visual content to R."""
    epoch = session.log.latest_action(job["cell"])
    delivered = {item["id"] for item in images}
    return {key: dict(row) for key, row in job.get("observation_sources", {}).items()
            if current(job, key) and row["after_action"] == epoch
            and not job.get("fact_nodes", {}).get(key, {}).get("stale_input")
            and row.get("version") == job.get("fact_versions", {}).get(key)
            and row.get("dependencies", {}) == job.get("fact_nodes", {}).get(key, {}).get("deps", {})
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
                if proof.get(field) is True and (field != "held" or measured_hold(proof)):
                    results[key] = label
                    break
    return results


# A reference to metadata or a model hint alone cannot support even one condition.
_METADATA = {"arm", "camera", "frame_id", "frame_ids", "time_s", "stamp", "sdk_timestamp", "clock", "selected_index",
             "observation_id", "action_id", "last_action_id", "receipt", "calibration_version", "sync",
             "sync_id", "id", "shape", "array", "dtype", "gaps", "target", "destination", "offset_m",
             "T_camera_candidate", "T_base_camera", "T_world_camera", "R_base_goal", "source", "hints", "unknown", "selection", "selection_status", "status", "method", "frame"}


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
    row = sources[name]
    if row["kind"] == "image" and fields:
        return None  # Queue flags, filenames and dimensions are not the delivered image.
    if row["kind"] == "assembled" and fields not in ([], ["assembled"]):
        return None
    if "evidence_fields" in row:
        # Do not allow .verified, .task or .facts (the entire container) to
        # inherit the type of the last result. Only actual child outputs count.
        path = ".".join(fields[:2] if fields[:1] == ["facts"] else fields[:1]) or "result"
        source = row["evidence_fields"].get(path)
        if not source or source.get("kind") not in ("visual", "feedback"):
            return None
        row = {**row, **source}
    return row


def _object_outcome(job, row, ref, criterion):
    if row.get("supplemental"):
        return False
    if row["kind"] == "image":
        return True
    if row["kind"] == "assembled":
        # Only a trusted Python provider can declare this evidence category.
        value = job["facts"][ref[1:].split(".", 1)[0]]
        return isinstance(value, dict) and value.get("assembled") is True
    if job.get("assembly_criteria") and criterion == job["assembly_criteria"][-1]:
        # Pose/depth alone does not show engagement or a closed latch.
        return False
    required = _outcome(job)
    if row["kind"] == "skill":
        outcome = row.get("outcome")
        return (outcome == required if required else bool(outcome)) and (
            "." not in ref or ref.split(".", 1)[1] == outcome)
    if row["kind"] != "visual":
        return False
    value = substitute(ref, job["facts"])
    if required:
        # A single measured region cannot prove release at a particular destination or a lift.
        return False
    return isinstance(value, dict) and row["tool"] in (
        "measure_assembly", "find_object", "locate", "segment", "measure", "inspect", "measure_region")


def _identifies(job, row, ref):
    # The reviewer must see the objects. A scalar score, depth, readiness
    # flag, or final assembly boolean carries no identity on its own.
    if row.get("supplemental"):
        return False
    if row["kind"] == "image":
        return True
    value = substitute(ref, job["facts"])
    if row["kind"] == "assembled":
        return isinstance(value, dict) and bool(value.get("target") and value.get("destination"))
    if row["kind"] != "visual" or row["tool"] not in (
            "measure_assembly", "find_object", "locate", "segment", "measure", "inspect", "measure_region"):
        return False
    return isinstance(value, dict) or isinstance(value, list) and ref.endswith(".objects")


def assessment_gaps(job, assessment, sources):
    """Require full coverage in this assessment. Progress labels alone never authorize success."""
    goals = criteria(job)
    status = _statuses(job)
    if not isinstance(assessment, dict) or not isinstance(assessment.get("checks"), list):
        status[0].update(status="pending", gap="missing_structured_assessment")
        _publish_pending(job)
        return ["missing_structured_assessment"]
    gaps = []
    if assessment.get("success") is not True:
        gaps.append("goal_not_confirmed")
    transfer = intent(job) in ("transfer", "assembly")
    covered, seen, exposures = set(), set(), set()
    for check in assessment["checks"]:
        index = check.get("criterion") if isinstance(check, dict) else None
        if type(index) is not int or not 0 <= index < len(goals) or index in seen:
            gaps.append("invalid_criterion")
            continue
        seen.add(index)
        record = status[index]
        record.pop("verifier", None)
        kind = record["type"]
        refs = check.get("evidence")
        explanation = check.get("reason")
        record.update(evidence=[ref for ref in refs if isinstance(ref, str)] if isinstance(refs, list) else [],
                      versions={})
        record.pop("gap", None)
        record.pop("reason", None)
        gap = None
        state = "pending"
        if check.get("satisfied") is not True or not isinstance(explanation, str) or not explanation.strip():
            gap = "unconfirmed_criterion"
            if check.get("satisfied") is False and record["evidence"]:
                state = "conflict"
        elif not isinstance(refs, list) or not refs or not all(isinstance(r, str) for r in refs):
            gap = "missing_evidence"
        else:
            historic = [r for r in refs if r.startswith("@")]
            current_refs = [r for r in refs if not r.startswith("@")]
            used = [_reference(r, job["facts"], sources) for r in current_refs]
            if (any(not process.matches(job, goals[index], kind, job.get("process_witnesses", {}).get(ref, {}))
                    for ref in historic) or not all(used)):
                gap, state = "invalid_or_stale_evidence", "stale"
            elif kind in ("first_observation", "lift_pair") and not historic:
                gap = "missing_process_evidence"
            elif (kind == "identification" and goals[index] in job.get("assembly_criteria", ())
                  and not any(_identifies(job, row, ref) for row, ref in zip(used, current_refs))):
                gap = "missing_identification_observation"
            elif transfer and kind in ("goal", "final_pose", "assembled") and not any(
                    _object_outcome(job, row, ref, goals[index]) for row, ref in zip(used, current_refs)):
                gap = "missing_object_outcome_observation"
            else:
                covered.add(index)
                record.update(status="verified", versions={r[1:].split(".", 1)[0]: row.get("version")
                                                         for r, row in zip(current_refs, used)})
                # Process witnesses and aliases cannot inflate final exposure counts.
                if kind in ("goal", "assembled"):
                    for row in used:
                        if row["kind"] == "image" and not row.get("supplemental"):
                            exposures.update(row.get("frames", ()))
        if gap:
            record.update(status=state, gap=gap)
            if isinstance(explanation, str):
                record["reason"] = explanation[:250]
            gaps.append(f"{gap}:{index}")
    for index in sorted(set(range(len(goals))) - seen):
        row = status[index]
        # Missing review coverage blocks the final verdict without erasing
        # independent history that was already verified on an earlier pass.
        if not (row["status"] == "verified" and row["type"] in ("first_observation", "lift_pair")
                and row.get("evidence") and all(process.matches(
                    job, row["text"], row["type"], job.get("process_witnesses", {}).get(ref, {}))
                    for ref in row["evidence"])):
            row.update(status="pending", gap="missing_criterion")
        gaps.append(f"missing_criterion:{index}")
    minimum = job["task"].get("constraints", {}).get("min_final_images", 0)
    if len(exposures) < minimum:
        gaps.append(f"insufficient_final_images:{len(exposures)}/{minimum}")
    if gaps and status[0]["status"] == "verified" and (
            assessment.get("success") is not True or len(exposures) < minimum or "invalid_criterion" in gaps
            or all(row["status"] == "verified" for row in status[1:])):
        status[0].update(status="pending", gap="goal_not_confirmed")
    _publish_pending(job)
    if len(covered) != len(goals):
        gaps.append("incomplete_goal_coverage")
    return gaps


def confirmed(actions):
    return sum(a["state"] == "COMPLETED" and a["intent"]["operation"] in
               ("move_l", "move_j", "set_gripper_width", "probe_contact") for a in actions)
