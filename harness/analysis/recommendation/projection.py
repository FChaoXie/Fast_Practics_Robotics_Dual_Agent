"""Only controlled method names, scopes and facts may enter an existing R request."""
import re

from harness.runtime.journal import encode
from .ranking import MODES

BOUNDS = dict(initial=96, resume=96, replan=96, repair=96, diagnosis=96,
              independent=0, review=0, image_batch=0)
TOTAL = 384
MAX_HINTS = 4
_ID = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]{0,63}")
_SCOPE = {"center": "center", "location": "center", "orientation": "orientation", "depth": "depth",
          "normal": "normal", "axis": "axis", "direction": "direction", "pose": "pose",
          "quality": "quality", "mask": "mask", "position": "position"}
_CONDITION = {"box_xyxy": "valid live box", "instance_ref": "live instance", "text": "text", "default": ""}


def _cost(value):
    return len(encode({"x": 0, "task_experience": value}).encode()) - len(encode({"x": 0}).encode())


def fit(value, limit):
    cost = _cost(value)
    return (value, cost) if cost <= limit else ({}, 0)


def method(tool, mode, feature, n, grade, limit, *, alternate=False):
    if not _ID.fullmatch(tool) or mode not in MODES:
        raise ValueError("Unsupported recommendation")
    scope = _SCOPE.get(feature)
    if not scope:
        return {}, 0
    condition = "new view, same ID" if alternate else _CONDITION[mode]
    return fit(dict(n=n, tool=tool, **{grade: ", ".join(filter(None, (scope, condition)))}), limit)


def project(ranked, *, stage, limit, risk=None, detail=False):
    """Formal rankings share the one-item budget. Never drop the input condition."""
    if not ranked and risk == "target_not_found":
        return fit(dict(risk="Check target visibility"), limit)
    if not ranked or not limit or not _ID.fullmatch(stage):
        return {}, 0
    top = ranked[0]
    tool, mode = top["tool"], top["mode"]
    if not _ID.fullmatch(tool) or mode not in MODES:
        raise ValueError("Unsupported recommendation")
    hint = dict(tool=tool, n=top["tasks"], passed=top["passed"])
    if _CONDITION[mode]:
        hint["when"] = _CONDITION[mode]
    if detail:
        hint["statistics"] = [{k: v for k, v in top.items() if k not in ("tool", "mode")}]
    return fit(hint, limit)
