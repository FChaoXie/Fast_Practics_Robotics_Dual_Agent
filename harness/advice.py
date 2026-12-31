"""Durable human guidance, scoped to a job and never used as observation evidence."""
from __future__ import annotations

from copy import deepcopy
import json
import re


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


def _active(job):
    return [row for row in job.get("human_advice", []) if row["status"] != "superseded"]


def active_advice(job):
    return deepcopy(_active(job))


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
    if text.startswith("/extend "):
        text = text.partition(" ")[2].strip()
    if not text or text.startswith("/"):
        return
    entry = dict(id=event["question"], version=event["version"], text=text, status="active")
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
    job.setdefault("human_advice", []).append(entry)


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
