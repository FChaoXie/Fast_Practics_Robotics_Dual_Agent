"""Give stateless planning calls a self-contained view of changes and live task values."""
from copy import deepcopy

import numpy as np

from harness.runtime.journal import encode
from harness.runtime.observations import current, live_input, references


# A compact view is for indexing older results. It is never an execution input.
_SUMMARY = {"id", "camera", "arm", "frame_id", "calibration_version", "last_action_id",
            "target", "target_id", "instance_ref", "selection_status", "selected_object", "count", "area_px",
            "bbox_px", "center_uv", "center", "point_world_m", "point_base_m", "median_m",
            "valid_fraction", "ok", "gaps", "error", "held", "placed", "aligned", "state"}


def _index(value, tool):
    row = {"summary_only": True, "tool": tool}
    if isinstance(value, dict):
        row.update({k: v for k, v in value.items() if k in _SUMMARY})
        row["fields"] = sorted(value)
    elif isinstance(value, list):
        row["length"] = len(value)
    return row


def project_arrays(value):
    """Summarize bulky numeric data only in model views. Keep live values intact for substitution."""
    if isinstance(value, dict):
        return {key: project_arrays(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        # Lists produced by a JSON wheel are not covered by journal.compact(ndarray).
        # Do not shorten catalogs, repeated structured results, motion poses or single 4x4 transforms.
        first, shape = value, []
        while isinstance(first, (list, tuple)) and first:
            shape.append(len(first))
            first = first[0]
        if (isinstance(first, (int, float)) and shape
                and (np.prod(shape, dtype=object) > 256 or
                     len(shape) == 3 and shape[-1] == 3 and shape[0] * shape[1] > 16)):
            try:
                array = np.asarray(value)
            except (TypeError, ValueError, OverflowError):
                array = None
            if array is not None and array.dtype.kind in "buif":
                kind = "image" if array.ndim == 3 and shape[-1] == 3 else "array"
                return dict(summary_only=True, shape=shape, dtype=str(array.dtype), kind=kind)
        return [project_arrays(v) for v in value]
    return value


def compact_history(history):
    """A second, smaller request after a rejection. Keep active instructions and all mandatory evidence."""
    required = set(history.get("completion", {}).get("evidence", {}))
    required.update(references([history.get("remaining"), history.get("failure")]))
    for key, value in history.get("facts", {}).items():
        if key not in required and len(encode(value)) > 256:
            history["facts"][key] = _index(value, "local")
    history["completed"] = history.get("completed", [])[-2:]
    history["previous"] = []
    history["request_repair"] = "Reduced context. Resolve the pending operation under the original constraints."


def project(job, history, *, session=None):
    """Keep exact live evidence and references, condense only redundant planning history."""
    previous = job.get("planned_fact_versions", {})
    nodes = job.get("fact_nodes", {})
    epoch = session.log.latest_action(job["cell"]) if session else None

    def usable(name):
        node = nodes.get(name, {})
        if not current(job, name):
            return False
        if node.get("identity_only"):
            return True
        return not node.get("stale_input") and (not session or not live_input(node) or
                (node.get("epoch") == epoch and node.get("calibration") == session.cell.revision))

    versions = {k: job.get("fact_versions", {}).get(k, 0) for k in job["facts"] if usable(k)}
    preview = history.get("last_motion_preview")
    if preview and not any(nodes.get(k, {}).get("path") == preview.get("path") for k in versions):
        history.pop("last_motion_preview", None)
    changed = [k for k, v in versions.items() if v != previous.get(k)]
    removed = sorted(set(previous) - versions.keys())
    needed = set(references([history["remaining"], history.get("failure"), job["task"].get("verification"),
                             job.get("probes"), job.get("quality_hold")]))
    needed.update(history.get("completion", {}).get("evidence", {}))
    needed.update((job.get("last"), *changed))
    facts = {}
    for name in versions:
        value = project_arrays(job["facts"][name])
        if name not in needed and len(encode(value)) > 640:
            value = _index(value, job.get("fact_tools", {}).get(name))
        facts[name] = deepcopy(value)
    history.update(facts=facts, fact_versions=versions, changed_facts=changed, removed_facts=removed)
    history["run_epoch"] = job.get("run_epoch")
    if session:
        history.update(action_epoch=epoch, calibration=session.cell.revision)
    unavailable = set(nodes).union(job.get("historical_facts", ()), job["facts"]) - versions.keys()
    if unavailable:
        history["unavailable_facts"] = {key: nodes.get(key, {}).get("status", "historical")
                                        if key not in job["facts"] else "stale" for key in sorted(unavailable)}
    if archive := job.get("historical_facts"):
        history["historical_facts"] = {
            key: dict(summary_only=True, **{k: row.get(k) for k in ("tool", "version", "run_epoch", "frames")})
            for key, row in archive.items() if key in needed or key in removed}
    if len(history["completed"]) > 8:
        history["completed_count"] = len(history["completed"])
        history["completed"] = history["completed"][-8:]
    if job.get("compact_request"):
        compact_history(history)
    return versions


def capability_index(specs):
    """Keep every callable discoverable without repeating docs and dependency trees."""
    rows = []
    for spec in specs:
        row = {key: spec[key] for key in ("name", "category", "signature", "writes", "bound",
                                          "effect", "resources") if key in spec}
        for key in ("observation", "effect_aliases", "side_effects", "missing", "output"):
            if spec.get(key):
                row[key] = spec[key]
        if spec.get("canonical") and spec["canonical"] != spec["name"]:
            row["canonical"] = spec["canonical"]
        if spec.get("kind") == "skill":
            row["kind"] = "skill"
        rows.append(row)
    return rows


def current_summary(job):
    """Summarize this checkpoint only. Completed lifts never imply a successful grasp."""
    stages = job.get("manipulation", {})
    trials = []
    for arm, baseline in job.get("grasp_baselines", {}).items():
        stage = stages.get(baseline.get("lift_path"), {})
        receipt = stage.get("lift", {})
        if receipt.get("state") != "COMPLETED" or not receipt.get("action_id"):
            continue
        trial = dict(arm=arm, path=baseline["lift_path"], receipt=receipt["action_id"],
                     action="lift completed, do not repeat", previously_measured_hold=bool(baseline.get("lift")),
                     missing_visual_series=not (baseline.get("lift") or stage.get("visual_review")))
        decision = job.get("holding_decisions", {}).get(arm, {})
        if (decision.get("accepted") and decision.get("close_id") == baseline.get("action_id")
                and decision.get("action_id") == receipt["action_id"] and not baseline.get("invalid_gaps")):
            trial.update(holding_decision="accepted", source=decision["source"],
                         physical_proof=decision.get("physical_proof", False),
                         next="Keep the grasp. Resume the first unfinished operation without a grasp review.")
        position = stage.get("before_lift", {}).get("position_check") or {}
        if position.get("source") == "operator":
            trial["original_trial_localization_m"] = position.get("tolerance_m")
        trials.append(trial)
    return dict(version=job.get("version"), completed_steps=job.get("position", 0),
                pending_error=job.get("failure", {}).get("error"), completed_lifts=trials)
