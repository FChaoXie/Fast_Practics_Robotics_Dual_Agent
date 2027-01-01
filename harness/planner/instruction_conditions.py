"""Evidence boundaries for target-specific requests and conditional search advice."""
from __future__ import annotations

import math
import re

from harness.planner.instruction_observations import _readings

_TARGET = r"[\w-]+(?: [\w-]+){0,6}"
_LOCATE = re.compile(rf"(?:(?:please )?(?:locate|find the position of|localize) (?:the )?|(?:请|再|然后|重新)*定位)({_TARGET})", re.I)
_CONDITION = re.compile(
    rf"if (?:the )?({_TARGET}) (?:is hidden|is occluded|cannot be located|is not visible|localization fails), "
    r"(?:try another viewpoint|(?:use|try|request) (?:the )?(?:observer(?: arm)?|[\w-]+ camera)(?: for localization)?)"
    rf"|(?:如果|若)({_TARGET})(?:定位失败|被遮挡|不可见)[，,]?(?:请)?(?:切换视角|换视角|使用观察臂(?:观察|定位)?)", re.I)
_LOCATION = {"find_object", "inspect", "inspect_region", "probe_view", "activate_observe", "locate"}
_MARKER = re.compile(r"\b(?:and|or|only|never|not|then|unless|without|always|must)\b|[并且]|不得|不要|禁止|不许|只能|然后|必须", re.I)


def objective(text):
    """Only positive, bounded requests are eligible. Other prose stays authoritative."""
    line = " ".join(text.split()).rstrip(".。!！;；")
    if match := _CONDITION.fullmatch(line):
        return "condition", match[1] or match[2]
    if match := _LOCATE.fullmatch(line):
        if not _MARKER.search(match[1]):
            return "localization", match[1]


def _matches(job, name, node, value):
    def key(s):
        return re.sub(r"[\s_-]+", " ", s.casefold()).strip()
    aliases = {key(name)}
    for target, terms in job.get("search_vocabulary", {}).get("targets", {}).items():
        names = {key(s) for s in [target, *terms] if isinstance(s, str)}
        if key(name) in names:
            aliases |= names
    actual = node.get("target_id")
    if not actual:
        actual = value.get("target")
        if isinstance(actual, dict):
            actual = actual.get("target")
    return isinstance(actual, str) and key(actual) in aliases


def evaluate(job, row, text, *, cited=None):
    """R can nominate a supporting fact. Only E can verify its origin and content."""
    obj = objective(text)
    if not obj:
        return
    scope, target = obj
    state = dict(scope=scope, target=target, status="pending" if scope == "condition" else "active")
    reuse = scope == "localization" and "重新" not in text and not job.get("failure")
    for name, value, node, source in _readings(job, row, _LOCATION, existing=reuse):
        if (cited is not None and name != cited or source.get("kind") != "visual"
                or source.get("supplemental") or not _matches(job, target, node, value)):
            continue
        reading = value.get("measurement", value)
        if (not isinstance(reading, dict) or reading.get("gaps") or reading.get("stale")
                or not reading.get("frame_id") or reading["frame_id"] not in source.get("frames", ())
                or reading["frame_id"] not in node.get("frames", ())):
            continue
        point = reading.get("point_base_m")
        if (not isinstance(point, (tuple, list)) or len(point) != 3
                or not all(type(v) in (float, int) and math.isfinite(v) for v in point)):
            continue
        state.update(status="expired" if scope == "condition" else "completed",
                     receipt=dict(kind="target_localized", tool=source["tool"], facts={name: node["version"]},
                                  epoch=node["epoch"], frame_id=reading["frame_id"]))
        return state
    failure = job.get("failure", {})
    if scope == "condition" and _matches(job, target, failure.get("step", {}), {}):
        state["status"] = "active"
    return state


def review_target(text):
    """Question forms may describe an observation or a request for explanation.
    R can suggest a measurement for the former, never dispose of an imperative.
    """
    match = re.fullmatch(r"(?:where (?:is|can you see) (?:the )?|what is the position of (?:the )?)"
                         rf"({_TARGET})[?]?", " ".join(text.split()), re.I)
    if not match:
        match = re.fullmatch(rf"(?:请问)?({_TARGET})(?:在哪里|在哪儿|的位置在哪)[？?]?", text.strip())
    if match and not _MARKER.search(match[1]):
        return match[1]


def follow_up(job, row, first):
    """A second operation after a grasp needs its own matching outcome."""
    text = first.get("remaining")
    arm, close = first.get("device"), first.get("close_id")
    if not text or not arm or not close or first.get("kind") != "grasp_request":
        return
    match = re.fullmatch(r"(?:try to )?(align|place) (?:it|the (?:part|object)) (?:with|at|on) (?:the )?"
                         rf"({_TARGET})[.!]?", text, re.I)
    if not match or _MARKER.search(match[2]):
        return
    outcome = "aligned" if match[1].lower() == "align" else "placed"
    source_key = "grasp_baselines" if outcome == "aligned" else "released_grasps"
    baseline = job.get(source_key, {}).get(arm, {})
    if baseline.get("action_id") != close or not baseline.get("target"):
        return
    for name, value, node, source in _readings(job, row):
        if source.get("kind") != "skill" or source.get("supplemental") or source.get("outcome") != outcome:
            continue
        proof = job.get("evidence", {}).get(value.get("observation_id"), {})
        if (proof.get(outcome) is True and proof.get("arm") == arm and proof.get("target") == baseline["target"]
                and proof.get("calibration_version") == node["calibration"] and proof.get("action_id") == node["epoch"]
                and proof.get("frame_id") and proof["frame_id"] in node["frames"]
                and _matches(job, match[2], {}, {"target": proof.get("destination")})):
            return dict(kind=outcome, device=arm, facts={name: node["version"]}, epoch=node["epoch"])
