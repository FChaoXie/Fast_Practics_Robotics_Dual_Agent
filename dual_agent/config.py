"""Load documented settings once per process, before any model or station is used."""
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace


CONFIG_PATH = Path(os.environ.get("DUAL_AGENT_CONFIG") or
                   Path(__file__).resolve().parents[1] / "config.json")

# Only validation rules live here. All runtime defaults come from the JSON file.
SCHEMA = {
    "monitor": {
        "enabled": "bool", "serve": "bool", "port": "port",
        "preview_width": "int", "jpeg_quality": "quality",
        "refresh_ms": "int", "pending_groups": "int",
    },
    "planner_retry": {"retries":"count","base_delay_s":"positive","total_wait_s":"positive"},
    "assembly_agent": {"max_requests":"int","max_calls":"int"},
    "session": {
        "memory_mb": "int", "candidates": "int", "max_calls": "int",
        "max_requests": "int", "image_side": "int", "max_skew_ms": "count",
        "reprojection_px": "positive",
    },
    "mission": {
        "max_questions": "count",
        "poll_interval_s": "positive",
        "max_advice_bytes": "int",
    },
    "planning": {
        "max_dynamic_choices": "int",
        "strict_rounds_left": "count",
        "max_plan_bytes": "int",
        "max_step_reply_bytes": "int",
        "max_replan_bytes": "int",
        "max_enriched_replan_bytes": "int",
    },
    "model": {
        "name": "text",
        "reasoning_effort": "text",
        "max_completion_tokens": "int",
        "tool_completion_tokens": "int",
        "https_timeout_s": "positive",
        "localhost_timeout_s": "positive",
    },
    "recovery": {
        "max_recoveries": "count",
        "max_replans": "count",
        "max_read_methods": "int",
        "strict_after_failures": "int",
        "retry_delay_s": "nonnegative",
        "service_recheck_delay_s": "nonnegative",
    },
    "recipes.measure": {
        "frame_max_age_s": "positive",
        "max_attempts": "int",
        "standard_red_min": "channel",
        "contrast_red_min": "channel",
        "red_green_min": "channel",
        "min_marker_pixels": "int",
        "max_marker_span_px": "int",
        "min_valid_fraction": "ratio",
    },
    "recipes.inspect": {
        "fine_min_valid_fraction": "ratio",
        "fine_max_spread_m": "nonnegative",
    },
    "recipes.preview": {
        "max_horizontal_residual_px": "nonnegative",
        "max_vertical_offset_px": "nonnegative",
        "ticket_ttl_s": "positive",
    },
    "recipes.reframe_sim": {
        "max_center_error_px": "nonnegative",
        "max_commands": "count",
    },
    "recipes.probe_sim": {
        "max_trials": "trials",
        "max_commands": "count",
        "force_max_age_s": "positive",
        "min_normal": "ratio",
        "max_abs_lateral": "ratio",
    },
    "vision.segment": {
        "threshold": "prob",
        "mask_threshold": "prob",
        "max_target_chars": "int",
    },
    "vision.depth": {
        "local_max_range_m": "nonnegative",
        "min_filled_pixels": "int",
    },
    "vision.locate": {
        "min_support_points": "int",
    },
    "service": {
        "rpc_timeout_s": "positive",
        "ready_timeout_s": "positive",
        "status_timeout_s": "positive",
    },
    "latency": {
        "sam3_reference_ms": "positive",
        "lingbot_reference_ms": "positive",
        "formula_ms": "positive",
        "python_min_ms": "positive",
        "python_slowdown": "positive",
        "baseline_runs": "int",
        "slow_runs": "int",
        "cooldown_s": "nonnegative",
    },
    "optimization": {
        "relative_tolerance": "nonnegative",
        "absolute_tolerance": "nonnegative",
        "benchmark_runs": "int",
        "max_time_ratio": "ratio",
    },
}


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"重复字段 {name}")
        result[name] = value
    return result


def _validate(value, rule):
    if rule == "bool":
        return type(value) is bool
    if rule in ("port","quality"):
        return type(value) is int and 1 <= value <= (65535 if rule=="port" else 95)
    if rule == "text":
        return isinstance(value, str) and bool(value.strip())
    if rule in ("count", "int", "channel", "trials"):
        if type(value) is not int:
            return False
        return {"count": value >= 0, "int": value > 0,
                "channel": 0 <= value <= 254, "trials": 1 <= value <= 4}[rule]
    if type(value) not in (int, float) or not math.isfinite(value):
        return False
    return {"positive": value > 0, "nonnegative": value >= 0,
            "ratio": 0 < value <= 1, "prob": 0 < value < 1}[rule]


def _keys(obj, expected, path):
    if not isinstance(obj, dict):
        raise ValueError(f"{path} 应为 JSON 对象")
    missing = set(expected) - obj.keys()
    extra = obj.keys() - set(expected) - {"_comment"}
    if missing:
        raise ValueError(f"{path} 缺少字段 {sorted(missing)}")
    if extra:
        raise ValueError(f"{path} 未知字段 {sorted(extra)}")


def _section(raw, path=""):
    if path not in SCHEMA:
        prefix = path + "." if path else ""
        children = {key[len(prefix):].split(".")[0] for key in SCHEMA if key.startswith(prefix)}
        _keys(raw, children, path or "config")
        return SimpleNamespace(**{key: _section(raw[key], prefix + key) for key in sorted(children)})
    _keys(raw, SCHEMA[path], path)
    values = {}
    for key, rule in SCHEMA[path].items():
        item = raw[key]
        name = f"{path}.{key}"
        _keys(item, {"value", "comment"}, name)
        if not isinstance(item["comment"], str):
            raise ValueError(f"{name}.comment 必须是字符串")
        if not _validate(item["value"], rule):
            raise ValueError(f"{name}.value 无效，要求 {rule}。{item['comment']}")
        values[key] = item["value"]
    return SimpleNamespace(**values)


def load_config(path=CONFIG_PATH):
    """Reject typos, missing fields and conflicting thresholds instead of silently falling back."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
        if isinstance(raw,dict):
            for section in ("monitor","assembly_agent","planner_retry"):
                if section not in raw:
                    defaults = Path(__file__).resolve().parents[1]/"config.json"
                    raw[section] = json.loads(defaults.read_text(encoding="utf8"))[section]
        config = _section(raw)
        measure = config.recipes.measure
        if measure.contrast_red_min > measure.standard_red_min:
            raise ValueError("recipes.measure.contrast_red_min 不能大于 standard_red_min")
        if config.recipes.inspect.fine_min_valid_fraction < measure.min_valid_fraction:
            raise ValueError("recipes.inspect.fine_min_valid_fraction 不能低于 measure.min_valid_fraction")
        if config.planning.max_enriched_replan_bytes < config.planning.max_replan_bytes:
            raise ValueError("planning.max_enriched_replan_bytes 不能低于 max_replan_bytes")
        return config
    except (OSError, ValueError, OverflowError) as exc:
        raise ValueError(f"配置文件 {path} 校验失败，{exc}") from exc


if __name__ == "__main__":
    try:
        load_config()
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(f"配置校验通过，共 {sum(map(len, SCHEMA.values()))} 项。{CONFIG_PATH}")
else:
    CONFIG = load_config()
