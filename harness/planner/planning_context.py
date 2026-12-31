"""Give stateless planning calls a self-contained view of changes and live task values."""
from copy import deepcopy

from harness.runtime.journal import encode
from harness.runtime.observations import current, references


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


def project(job, history):
    """Keep exact live evidence and references, condense only redundant planning history."""
    previous = job.get("planned_fact_versions", {})
    versions = {k: job.get("fact_versions", {}).get(k, 0) for k in job["facts"] if current(job, k)}
    changed = [k for k, v in versions.items() if v != previous.get(k)]
    removed = sorted(set(previous) - versions.keys())
    needed = set(references([history["remaining"], history.get("failure"), job["task"].get("verification")]))
    needed.update(history.get("completion", {}).get("evidence", {}))
    needed.update((job.get("last"), *changed))
    facts = {}
    for name in versions:
        value = job["facts"][name]
        if name not in needed and len(encode(value)) > 640:
            value = _index(value, job.get("fact_tools", {}).get(name))
        facts[name] = deepcopy(value)
    history.update(facts=facts, fact_versions=versions, changed_facts=changed, removed_facts=removed)
    if len(history["completed"]) > 8:
        history["completed_count"] = len(history["completed"])
        history["completed"] = history["completed"][-8:]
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
        position = stage.get("before_lift", {}).get("position_check") or {}
        if position.get("source") == "operator":
            trial["original_trial_localization_m"] = position.get("tolerance_m")
        trials.append(trial)
    return dict(version=job.get("version"), completed_steps=job.get("position", 0),
                pending_error=job.get("failure", {}).get("error"), completed_lifts=trials)
