"""Durable human guidance, scoped to a job and never used as observation evidence."""
from __future__ import annotations

from copy import deepcopy
import json
import re

from harness.operator import gripper_scope
from harness.planner import instruction_actions, instruction_budget, instruction_conditions, instruction_observations
from harness.validation import acceptance


_DIRECTIONS = {"lower_left", "lower_right", "upper_left", "upper_right", "left", "right", "above", "below"}
_DIRECTION = r"(?:(?:lower|upper|bottom|top)[\s_-]+)?(?:left|right)|above|below"
_BOARD = r"(?:the\s+)?(?:computer\s+)?motherboard"
_POSITION = re.compile(
    rf"\b(?P<before>{_DIRECTION})\b(?:\s+(?:corner|side|edge))?\s+(?:(?:of|on)\s+)?{_BOARD}\b"
    rf"|\b{_BOARD}(?:'s)?(?:\s+at\s+the)?[,\s]+(?P<after>{_DIRECTION})\b", re.I)
_CAMERA = re.compile(r"\b(fixed|(?:left|rear)(?:[\s_-]+arm)?[\s_-]+wrist)\b", re.I)
_RAM = re.compile(r"内存条|内存模组|\b(?:ram|dimms?|memory (?:sticks?|modules?))\b", re.I)
_NOT_MODULE = re.compile(r"插槽|卡扣|锁扣|缺口|\b(?:slots?|sockets?|latch(?:es)?|notch(?:es)?|clips?|retainers?)\b", re.I)
_ALIASES = ("RAM module", "DIMM", "RAM stick")


def is_memory_module(text):
    if not isinstance(text, str):
        return False
    text = text.replace("_", " ")
    return bool(_RAM.search(text)) and not _NOT_MODULE.search(text)


def target_aliases(target):
    """Return alternatives for a memory module, never for the slot that accepts it."""
    if not is_memory_module(target):
        return []
    return [name for name in _ALIASES if name.casefold() != target.strip().casefold()]


def target_key(target):
    return "ram" if is_memory_module(target) else " ".join(target.casefold().split())


_CN_DIRECTIONS = {"左下": "lower_left", "右下": "lower_right", "左上": "upper_left",
                  "右上": "upper_right", "左": "left", "右": "right", "上": "above", "下": "below"}
_CAMERA_NAMES = {"fixed": ["固定相机", "固定摄像头", "固定视角", "全局相机"],
                 "left_wrist": ["左腕", "左臂腕"], "rear_wrist": ["后腕", "后臂腕"]}


def _terms(job, group, defaults=None):
    mapping = {**(defaults or {}), **job.get("search_vocabulary", {}).get(group, {})}
    for name, aliases in mapping.items():
        if isinstance(aliases, list):
            for text in [name, *aliases]:
                if isinstance(text, str) and text.strip():
                    yield name, text


def _mentioned(job, text, group, defaults=None):
    matches = {key for key, alias in _terms(job, group, defaults) if alias.casefold() in text.casefold()}
    return next(iter(matches)) if len(matches) == 1 else None


def _configured_hint(job, text):
    """Recognize only named anchors, so unbound directions stay in the human note."""
    references = _terms(job, "references", {"computer motherboard": ["主板", "motherboard"]})
    matches = []
    for ref, alias in references:
        anchor = re.escape(alias)
        pattern = (rf"{anchor}\s*(?:的|偏)?\s*(?P<zh>左下|右下|左上|右上|左|右|上|下)(?:角|方|边|侧)?"
                   rf"|(?P<en>{_DIRECTION})\s+(?:(?:corner|side|edge)\s+)?(?:of|on)\s+(?:the\s+)?{anchor}\b")
        for found in re.finditer(pattern, text, re.I):
            matches.append((found.start(), ref, found))
    if not matches:
        return None
    _, reference, found = max(matches, key=lambda row: row[0])
    target = _mentioned(job, text, "targets")
    prefix = re.split(r"[,.?!;，。；]", text[:found.start()])[-1]
    failed = job.get("failure", {}).get("step", {}).get("args", {}).get("target")
    if not target:
        if _NOT_MODULE.search(prefix):
            return None
        if is_memory_module(prefix):
            target = "RAM module"
        elif isinstance(failed, str) and failed and not failed.startswith("$"):
            target = failed
        else:
            goal = job.get("task", {}).get("goal", "")
            target = _mentioned(job, goal, "targets") or ("RAM module" if _RAM.search(goal) else None)
    if not target or target == reference:
        return None
    direction = (_CN_DIRECTIONS.get(found["zh"]) or
                 re.sub(r"[\s_-]+", "_", found["en"].casefold()).replace("bottom", "lower").replace("top", "upper"))
    aliases = [alias for key, alias in _terms(job, "targets") if key == target]
    return dict(target=target, reference=reference, direction=direction, camera="",
                negative=bool(re.search(r"不在|不是|并非|\bnot\b|n't\b", prefix, re.I)),
                aliases=aliases or (list(_ALIASES[:2]) if is_memory_module(target) else []))


_INACTIVE = {"completed", "expired", "revoked", "superseded"}


def _active(job):
    return [row for row in job.get("human_advice", []) if row.get("status") not in _INACTIVE]


def clauses(text):
    """Preserve conditions and their consequences. Split independent imperatives only."""
    if text.lstrip().startswith(("{", "[", "/")):
        return [text]
    parts = []
    for part in re.split(r"(?<=[.?!;])\s+|(?<=[。？！；])\s*|\n\s*\n", text):
        if not part.strip():
            continue
        head, _, tail = part.rpartition("，")
        if head and acceptance.directive(tail) is not None and gripper_scope.classify(head):
            parts.extend((head.strip(), tail.strip()))
        elif re.match(r"^(?:请|先|首先)?(?:(?:检查|核对|读取)(?:双臂|两臂|两个机械臂)(?:的)?状态"
                      r"|保持(?:当前)?夹爪(?:状态|闭合))，", part.strip()):
            parts.extend(p.strip() for p in re.split(
                r"，(?=(?:保持(?:当前)?夹爪|如果|若|然后定位|再定位|禁止|不得|不要))", part) if p.strip())
        else:
            parts.append(part.strip())
    return parts


def _target_change(text):
    """Only an unqualified replacement of the same task goal supersedes a prior choice."""
    line = gripper_scope.normalize(text)
    change = re.fullmatch(
        r"(?:please )?(?:change|switch|update) (?:the )?target(?: from [\w -]+)? to ([\w -]+)"
        r"|(?:请)?(?:将|把)?目标(?:从[\w -]+)?(?:修改为|改为|换成|切换为)([\w -]+)", line)
    if change and not re.search(r"\b(?:and|or|if|until|not|never|unless|only)\b|禁止|保持|不得|如果|并|不要", line):
        return (change[1] or change[2]).strip()


def _overrides(job, row):
    """Retire only the corrected topic. Keep other clauses in the original answer."""
    changes = clauses(row["text"])
    target = any(_target_change(p) for p in changes)
    revoke = any(gripper_scope.classify(p) == "revoke" for p in changes)
    if not (target or revoke):
        return
    for old in _active(job):
        parts = clauses(old["text"])
        for i, part in enumerate(parts):
            if str(i) in old.get("closed_clauses", {}):
                continue
            kind = gripper_scope.classify(part)
            if target and _target_change(part):
                update = dict(scope="target", status="superseded")
            elif revoke and kind in gripper_scope.TEMPORARY | {"lock"}:
                update = dict(scope="grasp", status="revoked")
                if kind == "release_stop" and "insertion press" in gripper_scope.normalize(part):
                    update["remaining"] = "Stop before any insertion press."
            else:
                continue
            update["receipt"] = dict(kind="operator_update", question=row["id"])
            _apply(old, i, update)
        _finish_row(old, parts)
        clause_state(job, old)


def _stage_end(row, text):
    """A restriction on a particular review does not impose a global tool ban."""
    line = gripper_scope.normalize(text)
    if re.fullmatch(r"it is now [\w -]+(?: with [\w -]+)?, ready for grasping", line):
        receipt = next((v for v in row["closed_clauses"].values() if v.get("kind") == "grasp_request"), None)
        if receipt and not re.search(r"\b(?:never|without|avoid|not|must|until|stop)\b", line):
            return dict(scope="scene", status="expired", receipt=dict(
                kind="pickup_ended", receipt_id=receipt["receipt_id"], device=receipt["device"]))
    if line == "determine a safe transport clearance from fresh observations and validate the complete motion path":
        receipt = next((v for v in row["closed_clauses"].values() if v.get("kind") == "transport"), None)
        if receipt:
            return dict(scope="transport", status="expired", receipt=dict(
                kind="transport_ended", receipt_id=receipt["receipt_id"], device=receipt["device"]))
    if not re.fullmatch(r"do not perform a separate check_holding or verify_grasp call"
                        r"|do not repeatedly use [\w-]+ for revalidation"
                        r"|if (?:re)?validation fails, (?:report the measured error and preserve the current state"
                        r"|preserve the gripper state and report the specific failure to me)"
                        r"|use the [\w-]+ arm, [\w-]+ camera, original [\w-]+ instance, original grasp baseline and original grasp offset",
                        line):
        return
    # The positive lift must be in this answer and tied to this closure.
    bound = row.get("gripper_binding", {})
    proof = next((p for p in row.get("closed_clauses", {}).values() if p.get("kind") == "trial"
                  and p.get("close_id") and p["close_id"] == bound.get("close_id")
                  and p.get("device") == bound.get("arm")), None)
    if proof:
        return dict(scope="review", status="expired", receipt=dict(
            kind="review_ended", receipt_id=proof["receipt_id"], device=proof["device"]))


def _scope(text, row):
    if gripper_scope.classify(text) in gripper_scope.TEMPORARY:
        return "grasp"
    if choice := instruction_actions.request(text):
        return choice
    if row.get("search_hint"):
        return "search"
    if _target_change(text):
        return "target"
    return "task"


def clause_state(job, row):
    """Persist provenance outside the compact planner view, even after release or revocation."""
    identity = row.get("id")
    if not identity:
        return
    state = job.setdefault("instruction_state", {})
    for i, text in enumerate(clauses(row["text"])):
        key, marker = str(i), f"{identity}/{i}"
        closed = row.get("closed_clauses", {}).get(key)
        update = row.get("clause_updates", {}).get(key, {})
        evidence = closed or update.get("receipt")
        scope = update.get("scope") or _scope(text, row)
        status = update.get("status", row.get("status", "active"))
        if closed:
            status = closed.get("status", "completed")
        elif row.get("status") in _INACTIVE:
            status = row["status"]
        if scope == "grasp":
            expires = "verified_release"
        elif scope in ("task", "target"):
            expires = "revocation_or_task_end"
        elif scope == "budget":
            expires = "budget_boundary"
        else:
            expires = "matching_evidence"
        state[marker] = dict(question=identity, version=row.get("version"), text=text, status=status,
                             scope=scope, target=update.get("target") or (row.get("search_hint") or {}).get("target"),
                             expires=expires, gripper=row.get("gripper_binding") if scope == "grasp" else None,
                             replaced_by=row.get("replaced_by"), receipt=evidence)


def _apply(row, i, update):
    if not update:
        return
    key = str(i)
    row.setdefault("clause_updates", {})[key] = {k: v for k, v in update.items() if v is not None}
    if update["status"] in _INACTIVE:
        proof = dict(update.get("receipt") or {}, status=update["status"])
        if update.get("remaining"):
            proof["remaining"] = update["remaining"]
        row.setdefault("closed_clauses", {})[key] = proof


def _finish_row(row, parts):
    closed = row.get("closed_clauses", {})
    if len(closed) == len(parts) and parts and not any(c.get("remaining") for c in closed.values()):
        statuses = {c.get("status", "completed") for c in closed.values()}
        row["status"] = next(iter(statuses)) if len(statuses) == 1 else "completed"


def _evaluate(job, row, text, events):
    # A completed lift ends only this particular pre-lift exception.
    if gripper_scope.normalize(text) == "do not require complete insertion geometry before performing this transport lift":
        result = instruction_actions.evaluate(job, row, "Proceed with the transport lift.", events)
        if result["status"] == "completed":
            result["status"] = "expired"
        return result
    if gripper_scope.classify(text):
        return
    if target := instruction_conditions.review_target(text):
        return dict(scope="localization", status="uncertain", target=target)
    return (instruction_budget.evaluate(job, row, text)
            or instruction_actions.evaluate(job, row, text, events)
            or instruction_observations.evaluate(job, row, text)
            or instruction_conditions.evaluate(job, row, text))


def reconcile_advice(job, actions, *, session=None):
    """Update the effective instruction set after a read, write, reply or restart."""
    if not job.get("human_advice"):
        return
    if session is not None:
        instruction_budget.hydrate(session.log, job)
        job["instruction_epoch"] = session.log.latest_action(job["cell"])
        job["instruction_exposures"] = dict(getattr(session, "_latest_exposures", {}))
    else:
        job.pop("instruction_exposures", None)
        job["instruction_epoch"] = next((a["id"] for a in reversed(actions) if a["state"] != "NOT_SENT"), None)
    events = instruction_actions.index(job, actions)
    seen = {}
    for row in reversed(_active(job)):
        parts = clauses(row["text"])
        gripper_scope.bind(job, row, parts, actions)
        bound = row.get("gripper_binding", {})
        # Identical wording is not sufficient across different grasps or targets.
        identity = (row["text"], bound.get("arm"), bound.get("close_id"))
        if not row.get("search_hint") and identity in seen:
            row.update(status="superseded", replaced_by=seen[identity])
            continue
        seen[identity] = row.get("id")
        for i, text in enumerate(parts):
            if str(i) not in row.get("closed_clauses", {}):
                _apply(row, i, _evaluate(job, row, text, events))
            proof = row.get("closed_clauses", {}).get(str(i), {})
            if outcome := instruction_conditions.follow_up(job, row, proof):
                proof["follow_up"] = outcome
                proof.pop("remaining")
                row.get("clause_updates", {}).get(str(i), {}).pop("remaining", None)
        if row.get("closed_clauses"):
            for i, text in enumerate(parts):
                if str(i) not in row["closed_clauses"]:
                    _apply(row, i, _stage_end(row, text))
        _finish_row(row, parts)
    for row in job["human_advice"]:
        clause_state(job, row)


def _effective(row):
    closed = row.get("closed_clauses", {})
    updates = row.get("clause_updates", {})
    if not closed and not any(val.get("remaining") for val in updates.values()):
        return row["text"]
    return " ".join(filter(None, (
        closed[str(i)].get("remaining") if str(i) in closed else
        updates.get(str(i), {}).get("remaining") or text
        for i, text in enumerate(clauses(row["text"])) if not re.fullmatch(r"\d+[.)]", text))))


def active_advice(job):
    """Expose only effective clauses. Snapshots and receipts stay in the journal."""
    result = []
    for row in _active(job):
        entry = {k: deepcopy(v) for k, v in row.items() if k not in (
            "text", "closed_clauses", "clause_updates", "issued")}
        entry["text"] = _effective(row)
        if entry["text"]:
            result.append(entry)
    return result


def planner_advice(job):
    """Remove repeated guidance from R's context without changing policy order."""
    result = []
    for entry in reversed(active_advice(job)):
        # A resent message may append a new clause such as 'Continue'. Do
        # not merge across different devices, closures, searches or updates.
        if result and not entry.get("search_hint") and not result[-1].get("search_hint"):
            later = result[-1]
            if (entry.get("gripper_binding") == later.get("gripper_binding")
                    and clauses(later["text"])[:len(clauses(entry["text"]))] == clauses(entry["text"])):
                continue
        result.append(entry)
    return list(reversed(result))


def projected_answer(job, text, question=None):
    """Filter the same signed answer through every path that feeds R."""
    if not text or not isinstance(text, str):
        return text
    for row in reversed(job.get("human_advice", ())):
        if question and row.get("id") != question:
            continue
        if row["text"].strip() == text.strip():
            return None if row.get("status") in _INACTIVE else _effective(row) or None
    return text


def operator_instruction(job):
    text = projected_answer(job, job.get("advice"))
    if text and not text.lstrip().startswith("/"):
        return text
    completed = job.get("operator_update", {}).get("completed_instruction")
    if completed:
        return completed
    instructions = active_advice(job)
    return instructions[-1]["text"] if instructions else None


def review_requests(job):
    """Only bounded observation questions can be discharged with R's citations."""
    return [{"id": marker, "target": target} for marker, state in job.get("instruction_state", {}).items()
            if state["status"] not in _INACTIVE
            and (target := instruction_conditions.review_target(state["text"]))]


def review_replies(job, proposals, offered, presented):
    """Match a citation to a signed clause and the exact version E showed R."""
    if not isinstance(proposals, list) or not offered:
        return
    allowed = {p["id"]: p["target"] for p in offered}
    rows = {row.get("id"): row for row in _active(job)}
    for item in proposals:
        if not isinstance(item, dict) or set(item) != {"id", "fact"}:
            continue
        key, name = item["id"], item["fact"]
        if not isinstance(key, str) or not isinstance(name, str) or key not in allowed:
            continue
        if name not in presented or presented[name] != job.get("fact_versions", {}).get(name):
            continue
        identity, _, index = key.rpartition("/")
        row = rows.get(identity)
        if not row or not index.isdecimal() or index in row.get("closed_clauses", {}):
            continue
        parts = clauses(row["text"])
        if int(index) >= len(parts) or instruction_conditions.review_target(parts[int(index)]) != allowed[key]:
            continue
        result = instruction_conditions.evaluate(job, row, "Locate " + allowed[key], cited=name)
        if result and result["status"] == "completed":
            result["receipt"]["cited_by"] = "planner"
            _apply(row, int(index), result)
            _finish_row(row, parts)
            clause_state(job, row)


def _parse(job, text):
    """Support explicit JSON for any object. Interpret a common bench phrase locally."""
    if text.startswith("{"):
        try:
            hint = json.loads(text).get("search_hint")
        except (ValueError, RecursionError):
            return None
        if not isinstance(hint, dict) or not all(
                isinstance(hint.get(k), str) and hint[k].strip() for k in ("target", "reference", "direction")):
            return None
        aliases = hint.get("aliases", [])
        if (hint["direction"] not in _DIRECTIONS
                or not isinstance(hint.get("camera", ""), str)
                or not isinstance(aliases, list) or any(not isinstance(a, str) for a in aliases)):
            return None
        return dict(target=hint["target"].strip(), reference=hint["reference"].strip(),
                    direction=hint["direction"], camera=hint.get("camera", "").strip(),
                    aliases=[a.strip() for a in aliases if a.strip()])
    if re.search(r"[\u4e00-\u9fff]", text) or job.get("search_vocabulary"):
        configured = _configured_hint(job, text)
        if configured:
            return configured
    matches = list(_POSITION.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    prefix = re.split(r"[,.?!;]", text[:match.start()])[-1]
    if _NOT_MODULE.search(prefix):
        return None
    negative = bool(re.search(r"(?:\bnot|n't|\bnever)\s+(?:(?:at|in|on|to|the)\s+)*$", prefix, re.I))
    # A short reply such as "bottom left of the motherboard" inherits the current target.
    failed = job.get("failure", {}).get("step", {}).get("args", {}).get("target")
    goal = job.get("task", {}).get("goal", "")
    if is_memory_module(prefix) or is_memory_module(text):
        target = "RAM module"
    elif isinstance(failed, str) and failed.strip() and not failed.startswith("$"):
        target = failed
    elif _RAM.search(goal):
        target = "RAM module"
    else:
        return None
    if "motherboard" in target.casefold():
        return None
    named = _CAMERA.search(text)
    camera = re.sub(r"(?:[\s_-]+arm)?[\s_-]+wrist", "_wrist", named[1].casefold()) if named else ""
    direction = re.sub(r"[\s_-]+", "_", (match["before"] or match["after"]).casefold())
    direction = direction.replace("bottom", "lower").replace("top", "upper")
    return dict(target=target, reference="computer motherboard", direction=direction, negative=negative,
                camera=camera, aliases=list(_ALIASES[:2]) if is_memory_module(target) else [])


def remember_advice(job, event):
    """Called within the versioned journal transaction for a matched answer only."""
    text = event["text"].strip()
    if not text or text.startswith("/"):
        return
    entry = dict(id=event["question"], version=event["version"], text=text, status="active")
    if event.get("issued"):
        entry["issued"] = deepcopy(event["issued"])
    hint = _parse(job, text)
    if hint:
        prior = [row for row in _active(job) if row.get("search_hint")
                 and target_key(row["search_hint"]["target"]) == target_key(hint["target"])]
        cameras = job.get("camera_ids", [])
        aliases = {**_CAMERA_NAMES, **{k: [] for k in cameras if k not in _CAMERA_NAMES}}
        if not hint["camera"]:
            hint["camera"] = (_mentioned(job, text, "cameras", aliases)
                              or (prior[-1]["search_hint"]["camera"] if prior else "")
                              or job.get("search_vocabulary", {}).get("default_camera")
                              or ("fixed" if not cameras or "fixed" in cameras else cameras[0] if len(cameras) == 1 else ""))
        negative = hint.pop("negative", False)
        for row in prior:
            old = row["search_hint"]
            if old["camera"] == hint["camera"] and (not negative or
                    (old["direction"], old["reference"]) == (hint["direction"], hint["reference"])):
                row.update(status="superseded", replaced_by=entry["id"])
        if not negative:
            entry["search_hint"] = dict(hint, advice_id=entry["id"])
            event["search_hint"] = entry["search_hint"]
    gripper_scope.bind(job, entry, clauses(text))
    _overrides(job, entry)
    job.setdefault("human_advice", []).append(entry)
    clause_state(job, entry)


def search_hint(job, target, camera):
    """Do not transfer a direction in one camera image to a different viewpoint."""
    if not isinstance(target, str):
        return None
    for row in reversed(_active(job)):
        hint = row.get("search_hint")
        if hint and hint["camera"] == camera and target_key(target) in {
                target_key(name) for name in [hint["target"], *hint["aliases"]]}:
            return deepcopy(hint)
    return None


def record_search(job, hint, summary):
    """Link the last real search to the human answer without retaining images."""
    if not hint:
        return
    for row in reversed(_active(job)):
        if row["id"] == hint.get("advice_id"):
            fields = ("frame_id", "camera", "prompt", "selected_index", "gaps")
            roi = summary.get("roi_xyxy")
            row["last_search"] = {key: deepcopy(summary.get(key)) for key in fields}
            row["last_search"]["roi_xyxy"] = list(roi) if roi is not None else None
            row["attempts"] = row.get("attempts", 0) + 1
            row["status"] = "applied" if summary.get("selected_index") is not None else "unresolved"
            return
