"""Low-cardinality local tags. None of these labels constitutes an instruction."""
from __future__ import annotations

import re
import unicodedata

from harness.registry.tool_contracts import variant


# The order is intentional. A multi-stage assembly often includes inspection and transfer.
_INTENTS = {
    "disassembly": r"\b(?:disassemble|remove|unmount|uninstall|extract|disassembly|removal)\b|取出|拆卸|拆除",
    "assembly": r"\b(?:insert|install|assemble|fit into|mount|assembly|insertion)\b|插入|安装|装配",
    "transfer": r"\b(?:transfer|place|relocate|move .*? to)\b|搬运|放置|移至",
    "grasp": r"\b(?:pick|grasp|grip|lift)\b|抓取|夹取|试抬",
    "observe": r"\b(?:observe|inspect|measure|detect|localize|find|locate|segment|identify)\b|识别|分割|测量|观察|定位",
}
_RULES = {"aligned": "assembly", "placed": "transfer", "grasp": "grasp",
          "measured": "observe", "region_quality_v1": "observe"}


def _tag(value):
    if not isinstance(value, str):
        return None
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    return re.sub(r"[ -]+", "_", value) if re.fullmatch(r"[\w. -]{1,64}", value) else None


def classify(task):
    """Prefer an explicit family. Keep an unrecognized or contradictory task unranked."""
    supplied = task.get("task_family")
    if supplied:
        family = _tag(supplied)
        return dict(family=family, source="task_family", confidence=1.0 if family else 0.)
    intent = task.get("intent")
    rule = (task.get("verification") or {}).get("id")
    goal = unicodedata.normalize("NFKC", str(task.get("goal", ""))).casefold()
    # Infer the requested end effect from the lead clause, never incidental instructions.
    clause = re.split(r"[.。!?！？\n]", goal, 1)[0]
    inferred = next((key for key, pattern in _INTENTS.items() if re.search(pattern, clause)), None)
    if intent in _INTENTS:
        family, source, confidence = intent, "intent", .95
    elif rule in _RULES:
        family, source, confidence = _RULES[rule], "verification", .9
    else:
        family, source, confidence = inferred, "goal", .75
    if (not family or (intent in _INTENTS and rule in _RULES and _RULES[rule] != intent)
            or (source == "goal" and re.search(r"\b(?:don't|not|never)\b|禁止|不要|不得", clause))):
        return dict(family=None, source="unknown", confidence=0.)
    category = _tag(task.get("object_class"))
    if category:
        family = f"{family}.{category}"
    return dict(family=family, source=source, confidence=confidence)


def normalize_error(raw):
    """Normalize symbolic error codes only. Discard exception text and resource IDs."""
    text = str(raw or "")
    match = re.search(r"\binter_arm_feedback:[^:\s]+:([a-z_]+)", text)
    if match:
        return f"inter_arm_feedback:*:{match[1]}"
    if "max_position_embeddings" in text:
        return "prompt_too_long"
    if "camera stream busy" in text:
        return "camera_busy"
    body = re.sub(r"^(?:(?:[\w.]+(?:Error|Gap)|NotSent|repeated_failure):\s*)+", "", text)
    match = re.match(r"([a-z][a-z0-9_]{1,63})(?:$|:|,)", body)
    if match:
        return match[1]
    exc = re.match(r"([A-Za-z]+(?:Error|Gap)):", text)
    return exc[1] if exc else "unclassified"
