"""Confirmed changes to the remaining task's accounting policy."""
from __future__ import annotations

from copy import deepcopy
from time import time

from harness.planner.progress import limits
from harness.resilience.recovery import repair_caps


_TOTALS = {"max_rounds": "rounds", "max_model_requests": "requests",
           "max_tool_calls": "calls", "max_human_requests": "human"}
_STAGES = {f"recovery_{stage}": stage for stage in ("vision", "geometry", "tool")}


def is_budget(values):
    return any(key in _TOTALS or key in _STAGES for key in values)


def _consumed(job, stage):
    """Each unresolved incident owns a separate allowance, including legacy balances."""
    balances = [sum(job.get("repairs", {}).get(stage, {}).values())]
    balances.extend(sum(row["used"].values()) for row in job.get("recovery_incidents", {}).values()
                    if row["stage"] == stage)
    if stage == "tool":
        balances.append(job.get("image_delivery", {}).get("retries", 0))
    return max(balances)


def apply_limits(job, values, scope="auto", confirmation=None):
    """Preview all settings together and commit only a still-current confirmation."""
    if scope not in ("task", "auto"):
        raise ValueError("Budget changes require task scope.")
    if not values or values.keys() - _TOTALS.keys() - _STAGES.keys():
        raise ValueError("Submit task budget changes separately from tool settings.")
    # limits() initializes missing checkpoint fields. Even this must wait for confirmation.
    budget = deepcopy(job["task"].get("budget", {}))
    staged = dict(job, task=dict(job["task"], budget=budget), limits=deepcopy(job.get("limits", {})),
                  operator_recovery_stages=list(job.get("operator_recovery_stages", [])))
    current = limits(staged)
    changes, details, parameters = {}, [], {}
    for name, value in values.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} requires a nonnegative integer.")
        if name in _STAGES:
            stage = _STAGES[name]
            old, used = repair_caps(job, stage)["total"], _consumed(job, stage)
            source = "operator" if stage in staged["operator_recovery_stages"] else "task"
            if stage not in staged["operator_recovery_stages"]:
                staged["operator_recovery_stages"].append(stage)
            budget[stage] = value
            caps = repair_caps(staged, stage)
            if caps["total"] != value:
                raise ValueError(f"{name} conflicts with max_recoveries or recovery_limits.{stage}. "
                                 f"The effective ceiling is {caps['total']}.")
            note = f"per incident, local retry limit {caps['local']}, model limit {caps['model']}"
        else:
            key = _TOTALS[name]
            old = current.get(key)
            source = "checkpoint" if key in job.get("limits", {}) else "task" if key in budget else "default"
            used = job.get("main_rounds", job.get("requests", 0)) if key == "rounds" else job.get(key, 0)
            current[key] = budget[key] = value
            note = "task total"
            if key == "requests":
                budget["include_review"] = True
                note = "including repair, diagnosis and review"
                # A newly confirmed total also includes the existing review slot.
                # Lowering it to the spent amount releases that slot, never adds one.
                if "review_reserved" in staged:
                    reserve = staged["review_reserved"]
                    if old is not None and "requests" in job["task"].get("budget", {}):
                        old += reserve
                    staged["review_reserved"] = min(reserve, max(0, value - used))
                    current[key] -= staged["review_reserved"]
                    note += f", {staged['review_reserved']} reserved for terminal review"
        if value < used:
            raise ValueError(f"{name} cannot be set below {used} already used.")
        changes[name] = dict(current=old, requested=value, used=used)
        parameters[name] = dict(name=name, tool="budget", value=value, current=old, unit="count", type="int",
                                kind="budget", scope="task", source=source, used=used)
        if name in _STAGES:
            parameters[name]["caps"] = caps
        details.append(f"{name} {old if old is not None else 'unlimited'} -> {value} ({used} used, {note})")
    report = dict(scope="task", values=dict(values), changes=changes, parameters=parameters)
    summary = "Task budget. " + ", ".join(details) + "."
    if "max_rounds" in values or values.keys() & _STAGES.keys():
        summary += " Model requests remain subject to the separate request budget."
    if confirmation is None:
        return dict(report, decision="confirm", message=(
            f"{summary} No settings changed or action issued. Reply 'confirm settings' to save."))
    if confirmation.get("decision") != "confirm" or any(confirmation.get(k) != v for k, v in report.items()):
        raise ValueError("The budget or its usage changed. Specify the settings again.")
    job["initial_budget"] = staged["initial_budget"]
    job["budget_sources"] = dict(staged.get("budget_sources", {}))
    job["task"]["budget"] = budget
    job["limits"] = current
    if "review_reserved" in staged:
        job["review_reserved"] = staged["review_reserved"]
    if staged["operator_recovery_stages"]:
        job["operator_recovery_stages"] = staged["operator_recovery_stages"]
    for item in parameters.values():
        job.setdefault("parameter_history", []).append(dict(
            item, version=job.get("version"), source="operator", previous_source=item["source"], time=time()))
    for name, key in _TOTALS.items():
        if name in values:
            job["budget_sources"][key] = "operator"
        if job.get("exhausted") == key and name in values and current[key] > changes[name]["used"]:
            job.pop("exhausted")
    return dict(report, message=summary)
