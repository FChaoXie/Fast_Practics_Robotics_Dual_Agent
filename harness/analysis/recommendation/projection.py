"""A closed vocabulary prevents historical payloads from becoming planner instructions."""
from __future__ import annotations

import re

from harness.runtime.journal import encode
from .ranking import MODES

BOUNDS = {"initial": 240, "resume": 160, "replan": 120, "repair": 96, "diagnosis": 96,
          "independent": 96, "review": 0, "image_batch": 0}
TOTAL = 1200
RISKS = {
    "target_not_found": "check target visibility",
    "instance_relocalization_required": "refresh instance on new frame",
    "missing_grasp_baseline": "check original lift receipt",
    "ambiguous_grasp": "use paired visual evidence",
    "object_not_at_gripper": "check target association",
    "no_feasible_candidate": "check candidate inputs",
    "inter_arm_feedback:*:moving": "check current arm feedback",
}
_ID = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]{0,63}")


def _cost(value):
    # JsonModel sends journal.encode. Include the comma, space and enclosing field.
    # One UTF-8 byte per token is a conservative ceiling for byte-level tokenizers.
    return len(encode({"x": 0, "task_experience": value}).encode()) - len(encode({"x": 0}).encode())


def _method(row):
    tool, mode = row["tool"], row["mode"]
    if not _ID.fullmatch(tool) or mode not in MODES:
        raise ValueError("Unsupported recommendation")
    entry = dict(tool=tool)
    if mode != "default":
        entry["mode"] = mode
    if mode == "box_xyxy":
        entry["when"] = "valid box on current frame"
    elif mode == "instance_ref":
        entry["when"] = "current instance reference"
    return entry


def project(ranked, *, stage, limit, risk=None, detail=False):
    """Drop whole optional pieces, never slice a method name, precondition or JSON value."""
    if not limit or not _ID.fullmatch(stage):
        return {}, 0
    warning = RISKS.get(risk)
    if ranked:
        top = ranked[0]
        advice = dict(stage=stage, **_method(top), evidence=f"{top['passed']}/{top['tasks']}")
        if warning:
            advice["risk"] = warning
        if len(ranked) > 1:
            advice["alternative"] = dict(**_method(ranked[1]), when_to_switch="same input failed twice")
        if detail:
            advice["statistics"] = [{key: r[key] for key in (
                "lower", "first_pass", "tasks", "unknown", "reworked", "retries", "paired", "p50_ms",
                "p90_ms", "interventions") if key in r} for r in ranked[:2]]
        for key in ("statistics", "alternative", "risk", None):
            if (cost := _cost(advice)) <= limit:
                return advice, cost
            advice.pop(key, None)
        # Retain the full provider and input condition under the smaller repair cap.
        compact = _method(top)
        if compact.get("mode") == "box_xyxy":
            compact["when"] = "valid live box"
        elif compact.get("mode") == "instance_ref":
            compact["when"] = "live instance"
        for item in (dict(compact, evidence=advice["evidence"]), compact):
            if (cost := _cost(item)) <= limit:
                return item, cost
    if warning:
        advice = dict(stage=stage, risk=warning)
        if (cost := _cost(advice)) <= limit:
            return advice, cost
    return {}, 0
