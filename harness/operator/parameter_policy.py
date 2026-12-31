"""Confirmed operator settings. The journal owns task state, never the planner."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time

from harness.runtime.journal import compact
from harness.planner.progress import tool_stage


QUALITY = frozenset({"min_pixels", "min_valid_pixels", "min_valid_fraction", "max_spread_m",
                     "max_error_m", "reference_m"})
QUALITY_TOOLS = frozenset({"check_quality", "inspect", "find_object", "probe_view", "acquire_view",
                           "activate_observe"})
FEEDBACK = frozenset({"max_speed_rad_s", "position_tol_m", "joint_tol_rad", "rotation_tol_rad",
                      "stable_samples", "stable_s", "timeout_s", "poll_s", "max_age_s",
                      "lift_observation_frames", "grasp_localization_tol_m"})
# Only interpretation settings are eligible for explicit cross-job persistence.
_GRASP = {"width_tol_m", "contact_effort_nm", "co_motion_tolerance_m", "rise_tolerance_m",
          "minimum_rise_m", "tolerance_m"}
_VISION = {"threshold", *QUALITY}
_POSITIVE = {"contact_effort_nm", "lift_m", "poll_s", "timeout_s", "max_age_s", "reference_m",
             "stable_samples", "lift_observation_frames", "attempts", "samples", "max_candidates"}
_INTEGERS = {"min_pixels", "min_valid_pixels", "speed_percent", "stable_samples", "samples",
             "attempts", "max_candidates", "lift_observation_frames", "grip_effort_mNm"}
_NUMERIC = FEEDBACK | _GRASP | _VISION | _INTEGERS | _POSITIVE | {
    "effort_nm", "width_m", "open_width_m", "approach_m", "rotation_tolerance_rad",
    "translation_tolerance_m", "max_joint_step_rad", "max_acceleration_rad_s2", "max_rotation_rad",
    "max_translation_m", "min_baseline_m", "max_center_error_px", "min_normal_n", "max_lateral_n"}
_SCOPES = {"auto", "once", "step", "stage", "grasp", "task", "workcell"}
_FEEDBACK_CONTEXT = ContextVar("fpma_operator_feedback", default=None)


def allowed_workcell(name, key):
    return (name in QUALITY_TOOLS and key in QUALITY - {"reference_m"}
            or name in {"segment", "locate", "depth"} and key == "threshold"
            or name in {"probe_grasp", "pick_object", "pick_and_place"} and key in {"tolerance_m", "width_tol_m", "contact_effort_nm"}
            or name == "probe_lift" and key in {"co_motion_tolerance_m", "rise_tolerance_m", "minimum_rise_m"})


def validate_value(name, key, value, *, station=None, feedback=False, current=None):
    """Check declared scalar semantics before either preview or commit."""
    if not key.isidentifier() or key.startswith("_"):
        raise ValueError(f"Invalid operator parameter {key}.")
    if key == "samples" and name not in {"check_motion", "plan_nearby", "preview_motion"}:
        return  # Custom tools can accept sample arrays rather than a sample count.
    if key in _NUMERIC:
        try:
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"Expected a finite, nonnegative {key}.")
        if key in _INTEGERS and type(value) is not int:
            raise ValueError(f"Expected integer {key}.")
        if key in _POSITIVE and value <= 0:
            raise ValueError(f"Expected positive {key}.")
        if key == "min_valid_fraction" and value > 1:
            raise ValueError("Expected min_valid_fraction in [0, 1].")
        if key == "threshold" and name in {"segment", "locate", "depth"} and not 0 < value < 1:
            raise ValueError(f"Use 0 < threshold < 1 for {name}.")
        if key == "speed_percent" and value > 100:
            raise ValueError("Expected speed_percent in [0, 100].")
        if key == "grip_effort_mNm" and value > 5000:
            raise ValueError("Expected grip_effort_mNm in [0, 5000].")
        if (key == "max_age_s" or feedback and key == "max_speed_rad_s") and key in (station or {}):
            if value > station[key]:
                raise ValueError(f"Requested {key}={value} exceeds the station limit {station[key]}.")
    elif type(current) is bool and type(value) is not bool:
        raise ValueError(f"Expected boolean {key}.")
    elif type(current) in (int, float) and not (isinstance(value, str) and value.startswith("$")):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Expected finite numeric {key}.")
    elif isinstance(current, dict) and not isinstance(value, dict) and not (
            isinstance(value, str) and value.startswith("$")):
        raise ValueError(f"Expected an object for {key}.")


def describe(name, key, value, current, source, scope, kind):
    if scope not in _SCOPES:
        raise ValueError(f"Unknown parameter scope {scope}.")
    if scope == "auto":
        scope = {"feedback": "task", "contact": "grasp", "lift": "grasp"}.get(kind, "step")
    if scope in {"task", "stage", "workcell", "grasp", "once"} and type(value) not in (float, int):
        raise ValueError(f"{scope} scope requires a numeric setting.")
    if scope == "workcell" and (kind != "input" or not allowed_workcell(name, key)):
        raise ValueError(f"{name}.{key} is not a persistent experience setting.")
    if scope == "grasp" and (key not in _GRASP or kind not in {"contact", "localization", "lift", "input"}):
        raise ValueError(f"{key} does not describe an existing grasp.")
    if kind in ("contact", "localization", "lift") and scope not in ("grasp", "step", "once"):
        raise ValueError("Existing trial settings require grasp, step or once scope.")
    if scope in {"stage", "task"} and kind != "feedback" and not (
            key in _GRASP | _VISION or key.endswith(("_tolerance_m", "_tol_rad", "_tol_m"))
            or key.startswith(("min_", "max_")) and key not in {"max_speed_rad_s", "max_acceleration_rad_s2",
                                                               "max_joint_step_rad"}):
        raise ValueError(f"{key} is specific to the current step. Use step or once scope.")
    unit = next((suffix[1:] for suffix in ("_rad_s2", "_rad_s", "_rad", "_nm", "_m", "_s", "_px")
                 if key.endswith(suffix)), "")
    unit = {"nm": "Nm", "rad_s": "rad/s", "rad_s2": "rad/s^2"}.get(unit, unit)
    unit = {"speed_percent": "%", "grip_effort_mNm": "mNm", "min_pixels": "px",
            "min_valid_pixels": "px"}.get(key, unit)
    return dict(tool=name, name=key, value=compact(value), current=compact(current), unit=unit,
                type=type(value).__name__, kind=kind, scope=scope, source=source)


def set_input(name, args, key, value):
    """Patch individual quality fields, preserving all unrelated criteria and references."""
    if key in QUALITY and name in QUALITY_TOOLS:
        if name == "check_quality" and (key in args or "criteria" not in args):
            args[key] = value
        else:
            criteria = args.get("criteria")
            if criteria is not None and not isinstance(criteria, dict):
                raise ValueError("Resolve the criteria reference before editing its fields.")
            args["criteria"] = {**(criteria or {}), key: value}
    else:
        if key == "effort_nm":
            args.pop("grip_effort_mNm", None)
        elif key == "grip_effort_mNm":
            args.pop("effort_nm", None)
        elif name == "set_gripper_width" and key == "width_m":
            args.pop("width", None)
        args[key] = value


def _step(job):
    pos = job.get("position", 0)
    steps = job.get("steps", [])
    return steps[pos] if 0 <= pos < len(steps) else {}


def _identity(step):
    args = step.get("args", {})
    target = step.get("target_id") or args.get("target") or args.get("measurement") or step.get("step_id")
    if not target:
        return None
    return compact([target, args.get("arm"), args.get("camera"), step.get("roles"), step.get("scene"),
                    args.get("destination"), step.get("as")])


def _phase(session, job, step):
    root = step.get("tool", "")
    return tool_stage(session.catalog, job.get("tool_aliases", {}).get(root, root))


def _matches(session, job, row, path, name):
    """Never use a matching parameter name alone as the identity of an operation."""
    if row["kind"] == "lift":
        return row["path"] == path and row["tool"] == name
    if row["kind"] != "feedback" and row["tool"] != name and not (
            row["kind"] == "localization" and row["scope"] == "grasp" and name in {"check_holding", "probe_lift"}):
        return False
    scope = row["scope"]
    if scope in ("workcell", "task"):
        return True
    if row.get("action_id") and row["kind"] != "lift":
        trial = job.get("grasp_baselines", {}).get(row.get("arm"), {})
        if trial.get("action_id") != row["action_id"]:
            return False
    if scope == "grasp":
        return bool(row.get("action_id"))
    step = _step(job)
    if scope == "stage":
        start, end = row["start"], job.get("position", 0)
        return (row["version"] == job.get("version") and start <= end
                and row["phase"] == _phase(session, job, step)
                and all(_phase(session, job, s) == row["phase"] for s in job.get("steps", [])[start:end]))
    if path == row["path"] or row["kind"] == "feedback" and path.startswith(row["path"] + "."):
        return True
    # Bind only interpretation criteria to an unresolved target if R replans.
    # Never replay a one-time choice, a tool input like a pose, or a finished step.
    return bool(scope == "step" and row["version"] != job.get("version") and row.get("identity")
                and row["identity"] == _identity(step) and row["name"] in _VISION | _GRASP
                and row["kind"] != "lift" and "." not in path and not row.get("child"))


def matching(session, job, name, path):
    result = {}
    for row in job.get("parameter_overrides", ()):
        if _matches(session, job, row, path, name):
            result[row["name"]] = row
    return result


def register(session, job, step, path, report, *, child=None, staged=False):
    """Store only validated edits. Keep their values separate from planner-supplied inputs."""
    rows = job.setdefault("parameter_overrides", [])
    history = job.setdefault("parameter_history", [])
    for key, info in report["parameters"].items():
        item = dict(info, path=child or path, version=job.get("version"), source="operator",
                    previous_source=info["source"], phase=_phase(session, job, step), time=time())
        if child:
            item["child"] = True
        if item["kind"] in ("contact", "lift", "localization") or item["scope"] == "grasp":
            if not report.get("arm") or not report.get("action_id"):
                raise ValueError("Grasp scope requires a matching trial and arm.")
            item.update(arm=report["arm"], action_id=report["action_id"])
        if item["scope"] == "stage":
            item["start"] = job.get("position", 0)
        if item["scope"] == "step":
            item["identity"] = _identity(step)
        if item["scope"] in ("once", "step") and item["kind"] in {"lift", "contact", "localization"}:
            if item["kind"] == "lift":
                previous = job.get("manipulation", {}).get(path, {}).get("review_criteria")
            elif item["kind"] == "contact":
                previous = job.get("grasp_baselines", {}).get(item["arm"], {}).get("width_review")
            else:
                previous = job.get("operator_localization")
            item["restore"] = deepcopy(previous)
        history.append(item.copy())
        if item["scope"] in ("workcell", "task"):
            rows[:] = [other for other in rows if (other["tool"], other["name"], other["scope"]) !=
                       (item["tool"], item["name"], item["scope"])]
        # Complex parameters and references remain native step arguments. Do
        # not re-substitute their literal strings after the fact store ran.
        if item["kind"] != "input" or type(item["value"]) in (int, float):
            if staged:
                item["_selected"] = True
            rows.append(item)


def resolve_arguments(session, job, tool, args, path):
    """Resolve after substitution, before hashing, logging and invoking any root or child."""
    if not job.get("parameter_overrides"):
        return args
    name = session.catalog.specs[tool].canonical or tool
    result = dict(args)
    for key, row in matching(session, job, name, path).items():
        if row["kind"] == "input":
            if row["scope"] == "grasp":
                try:
                    arm = session.cell.inventory.choose("arm", result.get("arm"), gripper=True)
                except (ValueError, LookupError):
                    continue
                if arm != row["arm"]:
                    continue
            set_input(name, result, key, row["value"])
        elif row["kind"] == "localization":
            # The unmodified tool tolerance is still needed by lift motion checks.
            previous = job.get("operator_localization", {})
            if previous.get("action_id") == row["action_id"] and previous.get("arm") == row["arm"]:
                job["operator_localization"] = dict(previous, path=path, tolerance_m=row["value"])
    return result


@contextmanager
def active_feedback(session, job, path, tool=None):
    """Scope transient settings to this invocation, never serialize them in a checkpoint."""
    if not job.get("parameter_overrides"):
        yield
        return
    name = (session.catalog.specs[tool].canonical or tool) if tool else ""
    settings = {}
    for key, row in matching(session, job, name, path).items():
        if row["kind"] == "feedback":
            settings[key] = row["value"]
        elif key == "contact_effort_nm" and name in {"probe_grasp", "pick_object", "pick_and_place"}:
            settings["_operator_contact_effort_nm"] = row["value"]
    parent = _FEEDBACK_CONTEXT.get()
    if parent and parent[0] is job["task"] and name in ("pick_object", "probe_grasp"):
        if "_operator_contact_effort_nm" in parent[1]:
            settings.setdefault("_operator_contact_effort_nm", parent[1]["_operator_contact_effort_nm"])
    token = _FEEDBACK_CONTEXT.set((job["task"], settings))
    try:
        yield
    finally:
        _FEEDBACK_CONTEXT.reset(token)


def active_settings(task):
    active = _FEEDBACK_CONTEXT.get()
    return active[1] if active and active[0] is task else {}


def rebind_parameters(job, old_path, new_path):
    """An inserted observation must not inherit one-attempt settings of the old cursor."""
    for row in job.get("parameter_overrides", []):
        if row.pop("_selected", False):
            if row["scope"] in ("step", "once", "stage"):
                row.update(path=new_path, version=job.get("version"))
                if row["scope"] == "stage":
                    row["start"] = job["position"]
        elif (row.get("path") == old_path and row["scope"] in ("step", "once")
              and len(job.get("steps", [])) > 1 and job["steps"][1]["tool"] != "replan"):
            row.update(path=job.get("paths", {}).get("1", f"v{job['version']}/1"), version=job["version"])


def reapply_quality(session, job, steps, prefix):
    """Reapply only approved fields before checking a replanned quality hold."""
    hold = job.get("quality_hold")
    if not hold or not job.get("parameter_overrides"):
        return
    tool = job.get("tool_aliases", {}).get(hold["tool"], hold["tool"])
    if tool not in session.catalog.specs:
        return
    name = session.catalog.specs[tool].canonical or tool
    if name not in QUALITY_TOOLS:
        return
    accepted = [r for r in job["parameter_overrides"] if r["tool"] == name and r["name"] in QUALITY
                and r["scope"] in ("step", "task", "workcell")
                and (r["scope"] != "step" or r.get("identity") == _identity(hold))]
    if not accepted:
        return
    for step in steps[prefix:]:
        if any(step.get(k) != hold.get(k) for k in ("tool", "roles", "target_id", "scene")):
            continue
        args = dict(step.get("args", {}))
        if isinstance(args.get("criteria"), str):
            continue
        for row in accepted:
            set_input(name, args, row["name"], row["value"])
        if args == hold.get("args"):
            step["args"] = args
            return


def _expire(job, include):
    records = job.get("parameter_overrides", [])
    for row in list(reversed(records)):
        if not include(row):
            continue
        records.remove(row)
        # Review-only fields live beside the recorded trial. Restore only the
        # field that expired, preserving unrelated later confirmations.
        if row["kind"] == "lift":
            storage = job.get("manipulation", {}).get(row["path"], {})
            key = "review_criteria"
        elif row["kind"] == "localization":
            storage, key = job, "operator_localization"
        elif row["kind"] == "contact":
            storage = job.get("grasp_baselines", {}).get(row["arm"], {})
            key = "width_review"
        else:
            continue
        existing = storage.get(key, {})
        if existing.get("action_id", existing.get("close_id")) != row["action_id"]:
            continue
        field = row["name"]
        if existing.get(field) != row["value"]:
            continue
        previous = row.get("restore") or {}
        if field in previous:
            existing[field] = previous[field]
        else:
            existing.pop(field, None)
        if field == "contact_effort_nm" and not previous.get("operator_confirmed"):
            existing.pop("operator_confirmed", None)
        if row["kind"] == "localization" or not existing.keys() - {"action_id", "close_id", "operator_confirmed"}:
            if previous and row["kind"] == "localization":
                storage[key] = previous
            else:
                storage.pop(key, None)


def consume_once(job, path):
    _expire(job, lambda row: row["scope"] == "once" and
            (row["path"] == path or row["path"].startswith(path + ".")))


def finish_step(job, path):
    """Expire unresolved-step bindings when their action has actually succeeded."""
    if not job.get("parameter_overrides"):
        return
    identity = _identity(_step(job))
    _expire(job, lambda r: r["scope"] == "step" and
            (r["path"] == path or r["path"].startswith(path + ".")
             or r["version"] != job.get("version") and identity and r.get("identity") == identity))


def _overlay(session):
    profile = session.cell.execution_profile()["fingerprint"]
    key = hashlib.sha256(f"{session.cell.id}:{profile}".encode()).hexdigest()[:24]
    return Path(session.library) / "operator-settings" / f"{key}.json"


def _snapshot(session):
    path = _overlay(session)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return [], ""
    payload = json.loads(data)
    profile = session.cell.execution_profile()["fingerprint"]
    if payload.get("cell") != session.cell.id or payload.get("profile") != profile:
        raise ValueError("The saved operator settings belong to another workcell profile.")
    rows = []
    for item in payload["settings"]:
        name, key, value = item["tool"], item["name"], item["value"]
        if name not in session.catalog.specs or not allowed_workcell(name, key):
            raise ValueError("Invalid saved experience setting.")
        validate_value(name, key, value)
        rows.append(dict(describe(name, key, value, None, "operator", "workcell", "input"), path=""))
    return rows, hashlib.sha256(data).hexdigest()


def load_workcell(session, job):
    """A new job snapshots the overlay. Resume uses its original journal snapshot."""
    if not getattr(session, "library", None):
        return
    rows, revision = _snapshot(session)
    if rows:
        job["parameter_overrides"] = rows
    if revision:
        job["workcell_policy_revision"] = revision


def commit_workcell(session, job):
    """Check the reviewed revision while locked and replace the sidecar atomically."""
    import fcntl
    path = _overlay(session)
    path.parent.mkdir(parents=True, exist_ok=True)
    items = [dict(tool=r["tool"], name=r["name"], value=r["value"])
             for r in job.get("parameter_overrides", ()) if r["scope"] == "workcell"]
    if not items:
        raise ValueError("No approved workcell experience setting.")
    data = json.dumps(dict(cell=session.cell.id, profile=session.cell.execution_profile()["fingerprint"],
                           settings=items), allow_nan=False, sort_keys=True, indent=2).encode()
    with path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _, actual = _snapshot(session)
        if actual != job.get("workcell_policy_revision", ""):
            raise ValueError("Workcell settings changed. Review the latest settings before confirming.")
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        try:
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    job["workcell_policy_revision"] = hashlib.sha256(data).hexdigest()
