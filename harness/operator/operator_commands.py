"""Exact, versioned operator controls. Free-form guidance still belongs to R."""
from __future__ import annotations

import json
import math
import re


# Never interpret a substring in a question, a negation or a model message as "execute".
_EXECUTE = (r"(?:请)?(?:直接|继续|确认(?:继续)?)?"
            r"(?:执行(?:一次)?|(?:(?:please|confirm)\s+)?execute(?:\s+once)?|confirm\s+and\s+continue)")
_IDENTIFIER = r"[a-zA-Z_][a-zA-Z_0-9]*"
_FIELDS = {
    "最小上升高度": "minimum_rise_m", "抓取定位容差": "tolerance", "定位误差": "tolerance",
    "定位阈值": "tolerance", "定位容差": "tolerance", "抓取位置容差": "tolerance", "抓取容差": "tolerance",
    "阈值": "threshold", "容差": "tolerance", "相机": "camera",
    "力的阈值": "force", "力阈值": "force", "速度阈值": "max_speed_rad_s", "静止速度阈值": "max_speed_rad_s",
    "执行速度": "speed_percent", "力矩阈值": "contact_effort_nm", "接触力矩阈值": "contact_effort_nm",
    "夹爪力矩": "effort_nm", "位置容差": "position_tol_m",
    "共同运动容差": "co_motion_tolerance_m", "共同运动阈值": "co_motion_tolerance_m",
    "试抬高度容差": "rise_tolerance_m", "试抬高度阈值": "rise_tolerance_m",
    "夹爪开度容差": "width_tol_m", "开度容差": "width_tol_m", "开度阈值": "width_tol_m",
    "夹爪闭合容差": "width_tol_m", "夹爪闭合阈值": "width_tol_m", "夹爪开度阈值": "width_tol_m",
}
_UNITS = {
    "speed_percent": {"", "%"}, "max_speed_rad_s": {"", "rad/s"},
    "effort_nm": {"", "nm", "n·m"}, "contact_effort_nm": {"", "nm", "n·m"},
    "tolerance_m": {"", "m", "mm"}, "position_tol_m": {"", "m", "mm"}, "threshold": {""},
    "minimum_rise_m": {"", "m", "mm"}, "width_tol_m": {"", "m", "mm"},
    "co_motion_tolerance_m": {"", "m", "mm"}, "rise_tolerance_m": {"", "m", "mm"},
}
_KNOWN = {*_UNITS, "force", "camera", "tolerance"}
_DISTANCE = {"", "m", "mm"}
_NUMBER = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(mm|m|n·?m|毫米|rad|deg|ms|s|px)?", re.I)
_ASSIGN = re.compile(
    r"(?:请)?(?:把|将)?(?:扩大|提高|设置|修改|调整|增大|increase\s+|set\s+)?"
    r"(?P<key>" + _IDENTIFIER + "|" + "|".join(_FIELDS) + r")\s*"
    r"(?:从\s*\d+(?:\.\d+)?\s*(?:mm|m|毫米|n·?m)\s*)?"
    r"(?:=|:|：|设为|设置为|调到|调整[到为至]|扩大[到至]|提高到|修?改[为到至成]|为|到|至|to\s+)\s*"
    r"(?P<value>[\w$.+-]+)(?:\s*(?P<unit>rad/s|rad|deg|n·?m|mm|ms|m|s|px|%|毫米))?(?=\s|$)", re.I)


def _field(key):
    """Keep the exact case of tool parameters such as T_base_tcp."""
    return _FIELDS.get(key, key.lower() if key.lower() in _KNOWN else key)


def _finite(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Numeric values must be finite.")
    return value


def _parameter(key, raw, unit):
    if key == "force":
        if (unit or raw).lower().endswith(("nm", "n·m")):
            key = "contact_effort_nm"
        else:
            raise ValueError("Force in N cannot be converted to jaw torque. Use contact_effort_nm with Nm.")
    if key == "camera":
        if unit:
            raise ValueError("Expected a camera ID.")
        return key, raw
    # A physical distance needs a dimension. A SAM score never takes one.
    match = _NUMBER.fullmatch(raw)
    if not match and key not in _KNOWN and not unit:
        if raw.lower() in ("true", "false", "null"):
            return key, json.loads(raw.lower())
        if ((not key.endswith("_m") or raw.startswith("$")) and re.fullmatch(r"[a-zA-Z_$][\w.$-]*", raw)
                and raw.lower() not in ("nan", "inf", "infinity")):
            return key, raw
    if not match or (match[2] and unit):
        raise ValueError(f"Invalid value or units for {key}.")
    unit = (unit or match[2] or "").lower().replace("毫米", "mm")
    if key == "tolerance" or (key == "threshold" and unit in ("m", "mm")):
        if not unit:
            raise ValueError("Specify the distance in mm or m.")
        key = "tolerance_m"
    units = next((supported for suffix, supported in (
        ("_m", _DISTANCE), ("_rad", {"", "rad", "deg"}), ("_s", {"", "ms", "s"}), ("_px", {"", "px"})
    ) if key.endswith(suffix)), {""})
    if unit not in _UNITS.get(key, units):
        raise ValueError(f"Unsupported operator field or units for {key}.")
    value = _finite(match[1])
    if unit in ("mm", "ms"):
        value /= 1000
    elif unit == "deg":
        value = math.radians(value)
    elif not unit and re.fullmatch(r"[+-]?\d+", match[1]):
        value = int(match[1])
    if key == "speed_percent" and isinstance(value, float) and value.is_integer():
        value = int(value)
    return key, value


def _unique(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Specify {key} once.")
        fields[key] = value
    return fields


def _arguments(payload):
    """Read an argument object with tool-native JSON types, including poses and arrays."""
    args = json.loads(payload, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)
    if not isinstance(args, dict) or "steps" in args:
        raise ValueError("Expected a JSON object of tool arguments.")
    values = []
    for name, value in args.items():
        key = _field(name)
        if not re.fullmatch(_IDENTIFIER, key):
            raise ValueError("Expected a tool parameter name.")
        if key in _KNOWN or (key.endswith("_m") and isinstance(value, str)):
            if key == "camera" and not isinstance(value, str):
                raise ValueError("Expected a camera ID.")
            key, value = _parameter(key, str(value), "")
        values.append((key, value))
    return _unique(values)


def _parse_command(text):
    """Return None for prose. Only whole matched commands can take the local execution path."""
    # Never normalize punctuation in JSON strings, lists or nested dictionaries.
    text = text.strip().rstrip("。！!").strip()
    if not text or text.startswith("/") or re.match(r'^\{\s*"search_hint"\s*:', text):
        return None
    # The supervisor binds these labels to a completed closure or lift at the cursor.
    # They never authorize a first lift or confirm a different operation.
    label = " ".join(text.lower().split())
    if label.rstrip(".") in ("revoke holding", "not held", "object lost"):
        return dict(mode="revoke_holding", values={})
    if label in ("confirm holding", "confirm holding again", "i confirm the object is held",
                 "i confirm the object is held.", "已确认抓取", "再次确认抓取", "人工确认已抓住物体",
                 "已确认抓住物体",
                 "人工再次确认已经抓住物体", "再次确认已抓住物体", "我已确认抓住物体", "我确认已抓取"):
        return dict(mode="report_holding", values={})
    if label in ("recheck only", "recheck & continue", "recheck and continue"):
        return dict(mode="once" if label == "recheck only" else "execute", values={}, review_lift=True)
    head, brace, tail = text.partition("{")
    payload = brace + tail
    line = re.sub(r"[,，;；]+", " ", head).strip()
    line = re.sub(r"^(?:我)?已(?:经)?确认(?:现场)?安全\s*", "", line)
    if not payload and line.lower() in ("撤销提议", "取消修改", "discard changes"):
        return dict(mode="discard", values={})
    skip = re.fullmatch(
        r"(?P<confirm>确认|confirm\s+)?(?:跳过(?:这个检查|该项检查|该检查|此项检查|此检查|检查)?|skip(?:\s+check)?\b)"
        r"(?:\s*(?P<check>" + _IDENTIFIER + r"))?(?:\s*(?:并)?继续执行|\s+and continue)?", line, re.I)
    if not payload and skip:
        return dict(mode="confirm_skip" if skip["confirm"] else "skip", check=skip["check"], values={})
    if not payload and line.lower() in ("确认修改", "确认设置", "confirm settings"):
        return dict(mode="save", values={})
    if not payload and line.lower() in ("确认", "confirm"):
        return dict(mode="confirm", values={})
    prefix = re.match(_EXECUTE + r"(?=\s|$)", line, re.I)
    if prefix:
        line = line[prefix.end():].strip()
    suffix = None if prefix else re.search(r"(?:^|\s+(?:and\s+)?|并|并且|然后)" + _EXECUTE + "$", line, re.I)
    if suffix:
        line = line[:suffix.start()].strip()
    verb = prefix or suffix
    mode = ("once" if re.search("一次|once", verb[0], re.I) else "execute") if verb else "edit"
    if not payload and (line in ("扩大阈值", "扩大定位阈值", "扩大容差") or line.lower() == "increase tolerance"):
        return dict(mode=mode, values={"tolerance_m": "original"})
    selected = {}
    if prefix and not _ASSIGN.match(line):
        tool = re.match(_IDENTIFIER + r"(?=\s|$)", line)
        if tool:
            if tool[0].lower() in ("not", "no", "never", "nothing", "unless", "without", "only", "please"):
                return None
            selected["tool"] = tool[0]
            mode = "once"
            line = line[tool.end():].strip()
    if payload:
        if line and (verb or line.lower() != "set"):
            return dict(mode="error", message="Use one JSON argument object.") if verb else None
        try:
            values = _arguments(payload)
            if not selected and not values:
                raise ValueError("Specify at least one tool parameter.")
            return dict(mode=mode, values=values, **selected)
        except (ValueError, RecursionError, OverflowError) as exc:
            return dict(mode="error", message=f"Invalid operator arguments. {exc}")
    if not line and not verb:
        return None
    values = {}
    while line:
        match = _ASSIGN.match(line)
        if not match:
            # Malformed assignments must not become an implicit retry.
            if values or re.match(r"^(?:" + _IDENTIFIER + r"|定位阈值|速度阈值|阈值|容差|力矩阈值)\s*=", line, re.I):
                return dict(mode="error", message="Invalid operator settings. Specify field=value and units.")
            return None
        key = _field(match["key"])
        if key not in _KNOWN and "=" not in match[0]:
            return None
        try:
            key, value = _parameter(key, match["value"], match["unit"])
        except ValueError as exc:
            return dict(mode="error", message=str(exc))
        if key in values:
            return dict(mode="error", message=f"Specify {key} once.")
        values[key] = value
        line = line[match.end():].strip()
    return dict(mode=mode, values=values, **selected)


def parse_command(text):
    """Parse an explicit scope separately from native tool argument objects."""
    line = text.strip().rstrip("。！!").strip()
    if re.match(r'^\{\s*"tool_policy"\s*:', line):
        # Guidance passes through the same versioned advice channel as prose.
        # It is never interpreted as an argument edit or execution command.
        from harness.operator.directives import validate_policy
        try:
            policy = json.loads(text, object_pairs_hook=_unique)
            if set(policy) != {"tool_policy"}:
                raise ValueError("Submit tool_policy separately.")
            validate_policy(policy["tool_policy"])
        except (ValueError, RecursionError) as exc:
            return dict(mode="error", message=f"Invalid operator policy. {exc}")
        return None
    if line.lower() in ("explain conflict", "explain proposal", "解释冲突", "说明冲突"):
        return dict(mode="explain", values={})
    scope = re.match(r"^scope\s*=\s*([a-z_]+)\s+", line, re.I)
    if scope:
        line = line[scope.end():].strip()
        if scope[1].lower() not in {"once", "step", "stage", "grasp", "task", "workcell"}:
            return dict(mode="error", message="Invalid operator scope.")
    tolerance = re.fullmatch(
        r"(?:刚才的(?:位置|定位)判断太严格了[，, ]+)?(?:请)?允许\s*([\d.]+)\s*(mm|毫米|m)\s*的(?:抓取)?定位误差", line, re.I)
    if tolerance:
        line = f"tolerance={tolerance[1]}{tolerance[2]}"
    if not scope and re.fullmatch(
            r"(?:(?:我|人工)?(?:已(?:经)?|再次)?确认(?:已(?:经)?)?抓住(?:了)?[\w-]{1,32}"
            r"|I (?:have )?(?:visually )?confirm(?:ed)? (?:that )?the (?:object|part|item) is (?:held|grasped)\.?"
            r"(?: (?:please )?(?:continue|proceed)(?: to the next step)?\.?)?)"
            r"(?:[，,。 ]+(?:请)?(?:不要重复抓取和试抬[，, ]*)?(?:继续执行|直接执行下一步))?", line, re.I
    ) and not re.search(r"没|不(?!要重复)|否|吗|么|疑|可能|应该|假如|如果", line):
        return dict(mode="report_holding", values={})
    command = _parse_command(line)
    if command is None and not line.startswith("/") and not re.search(r"[?？]|不要|别改|不改|do not|don't|never", line, re.I):
        # Model suggestions always require a second, versioned operator reply.
        if (re.search(r"(?:放宽|改成|调低|提高|调高|设置|调整|允许|改为|修改|\b(?:set|change|adjust|raise|lower|relax)\b)", line, re.I)
                and re.search(r"\d", line) and re.search(r"容差|误差|阈值|精度|速度|力矩|开度|高度|tolerance|threshold|speed|effort|\w+_\w+", line, re.I)):
            command = dict(mode="interpret", text=line, values={})
    if scope:
        if not command or (not command.get("values") and command["mode"] != "interpret"):
            return dict(mode="error", message="A scope requires explicit settings.")
        command["scope"] = scope[1].lower()
    return command
