"""Translate E's tool contracts to JSON Schema for MCP tools/list."""
from copy import deepcopy

from dual_agent.artifacts import KINDS
from dual_agent.config import CONFIG
from dual_agent.contracts import OPS, SHAPES, TYPES
from dual_agent.tool_specs import TYPE_HELP
from dual_agent.toolmaking import IDENT


def _array(item, **bounds):
    return {"type": "array", "items": item, **bounds}


def _numbers(*shape):
    if not shape:
        return {"type": "number"}
    n, *rest = shape
    return _array(_numbers(*rest), minItems=n, maxItems=n)


def _object(properties, required):
    return {"type": "object", "properties": properties,
            "required": list(required), "additionalProperties": False}


def _field(kind):
    if kind in SHAPES:
        literal = _numbers(*SHAPES[kind])
        if len(SHAPES[kind]) == 2:
            return {"anyOf": [literal, _field("MatrixID")]}
        return literal
    if kind.endswith("ID"):
        prefix = "f" if kind == "FrameID" else "a"
        return {"type": "string", "pattern": f"^{prefix}_[0-9a-f]{{16}}$"}
    if kind == "Views":
        return {"type": "object", "minProperties": 1, "additionalProperties": _field("FrameID")}
    if kind == "Clouds":
        return _array(_field("CloudID"), minItems=2, maxItems=16)
    if kind in ("Matrix", "Points"):
        row = _numbers(3) if kind == "Points" else _array(_numbers(), minItems=1)
        handle = "CloudID" if kind == "Points" else "MatrixID"
        return {"anyOf": [_array(row, minItems=1), _field(handle)]}
    if kind in ("Boxes", "Pixels"):
        return _array(_numbers(4 if kind == "Boxes" else 2))
    if kind == "Arm":
        return {"type": "string", "enum": ["operator", "observer"]}
    if kind == "Names":
        return _array({"type": "string"})
    if kind == "Params":
        return {"anyOf": [
            {"type": "object", "maxProperties": 24, "additionalProperties": {"enum": sorted(TYPES)}},
            _array({"type": "string"}, uniqueItems=True, maxItems=24),
        ]}
    if kind == "Steps":
        when = _object({"left": {}, "op": {"enum": sorted(OPS)}, "right": {}},
                       ["left", "op", "right"])
        step = _object({"tool": {"type": "string"}, "args": {"type": "object"},
                        "as": {"type": "string", "pattern": f"^{IDENT.pattern}$"}, "when": when}, ["tool"])
        return _array(step, minItems=1)
    if kind == "Cases":
        case = _object({"args": {"type": "object"}, "expect": {}}, ["args", "expect"])
        return _array(case, minItems=1, maxItems=5)
    if kind == "Any":
        return {}
    return {"type": {"Text": "string", "Number": "number", "Int": "integer", "Object": "object"}[kind]}


def schema_for(name: str, contract: dict) -> dict:
    """Return an independent input schema. E still validates runtime data and permissions."""
    fields = contract["parameters"]
    defaults = contract.get("defaults", {})
    required = set(contract.get("required", fields.keys() - defaults.keys()))
    properties = {}
    for key, kind in fields.items():
        field = _field(kind)
        if name in ("segment", "locate") and key == "target":
            # The shared visual implementation only permits an empty target for depth.
            required.add(key)
            field.update(minLength=1, maxLength=CONFIG.vision.segment.max_target_chars, pattern=r"\S")
        elif name in ("segment", "locate", "depth") and key == "threshold":
            field.update(exclusiveMinimum=0, exclusiveMaximum=1)
        elif name in ("capture_multi", "capture_after_move") and key == "cameras":
            field.update(minItems=1, uniqueItems=True)
        elif name == "grip" and key == "arm":
            field.update(enum=["operator"])
        elif name == "grip" and key == "width":
            field.update(minimum=0, maximum=.07)
        elif name == "search_tools" and key == "limit":
            field.update(minimum=1, maximum=16)
        elif name == "execute_steps" and key == "steps":
            del field["items"]["properties"]["when"]
            field["maxItems"] = CONFIG.session.max_calls
        elif name in ("create_tool", "create_skill", "publish_tool") and key == "name":
            field.update(pattern=f"^{IDENT.pattern}$")
        elif name == "create_tool" and key == "outputs":
            field.update(additionalProperties={"enum": sorted(KINDS | {"scalar"})}, minProperties=1)
        if key in defaults and key not in required:
            if defaults[key] is None:
                field = {"anyOf": [field, {"type": "null"}]}
            field["default"] = deepcopy(defaults[key])
        properties[key] = dict(field, description=TYPE_HELP[kind])
    return _object(properties, (key for key in fields if key in required))
