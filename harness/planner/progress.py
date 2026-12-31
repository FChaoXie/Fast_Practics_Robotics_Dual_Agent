"""Durable task budgets, planning progress and deterministic failure identities."""
from __future__ import annotations

from hashlib import sha256
import json
import numpy as np


class BudgetSpent(LookupError):
    def __init__(self, message, key="calls"):
        super().__init__(message)
        self.key = key


def limits(job):
    # Existing checkpoints may predate a budget dimension. Preserve extensions
    # already granted by the operator when filling any missing limits.
    current = job.setdefault("limits", {})
    budget = job.get("task", {}).get("budget", {})
    for key, default in (("requests", budget.get("rounds", 3)), ("calls", 64), ("captures", None), ("human", None)):
        current.setdefault(key, budget.get(key, default))
    if "rounds" in budget:
        current.setdefault("rounds", budget["rounds"])
    return current


def charge(job, key):
    maximum = limits(job)[key]
    used = job.get(key, 0)
    if maximum is not None and used >= maximum:
        raise BudgetSpent(f"{key} budget exhausted. Use /extend to increase it.", key)
    job[key] = used + 1


def check_request(job, purpose):
    """Preflight an attempt before reserving its incident slot. No model call is made."""
    if purpose not in ("main", "repair", "review", "diagnosis"):
        raise ValueError("Unknown model request purpose")
    current = limits(job)
    budget = job["task"].get("budget", {})
    if "main_rounds" not in job and job.get("requests"):
        # Preserve the counters and any existing price ceiling of a pre-split checkpoint.
        job["legacy_request_limit"] = True
    used = job.get("main_rounds", job.get("requests", 0))
    if purpose == "main" and current.get("rounds") is not None and used >= current["rounds"]:
        raise BudgetSpent("rounds budget exhausted. Use /extend to increase it.", "rounds")
    independent = (purpose == "repair" and "requests" not in budget and current["requests"] is not None
                   and not job.get("legacy_request_limit"))
    # Only explicitly reviewed category changes adjust implicit repair credit.
    # The main round counter and an explicit model request ceiling remain independent.
    reviewed = job.get("operator_recovery_stages", ())
    allowance = sum(budget.get(stage, 5) if stage in reviewed else 5
                    for stage in ("vision", "geometry", "tool"))
    if independent and job.get("request_counts", {}).get("repair", 0) >= allowance + job.get("extended_requests", 0):
        raise BudgetSpent("Repair request allowance exhausted. Use /extend to increase it.", "requests")
    extra = independent and job.get("repair_credit", 0) < allowance
    if current["requests"] is not None and job.get("requests", 0) >= current["requests"] + int(extra):
        raise BudgetSpent("requests budget exhausted. Use /extend to increase it.", "requests")
    return extra


def charge_request(job, purpose):
    """Reserve exactly one model request and, only for normal planning, one round."""
    used = job.get("main_rounds", job.get("requests", 0))
    # Without an explicit model cap, reserve the category allowances (default 3 x 5)
    # on demand for repairs only. A normal turn cannot spend unused repair credit.
    if check_request(job, purpose):
        current = limits(job)
        current["requests"] += 1
        job["repair_credit"] = job.get("repair_credit", 0) + 1
    charge(job, "requests")
    job["main_rounds"] = used + int(purpose == "main")
    job["request_kind"] = purpose
    counts = job.setdefault("request_counts", {})
    counts[purpose] = counts.get(purpose, 0) + 1


def extend(job, key=None):
    current = limits(job)
    if key is None:
        key = job.pop("exhausted", None)
    if key is not None and current[key] is not None:
        # An interrupted composite call needs room for its parent and children.
        # Never silently purchase additional model requests for a tool-limit issue.
        extra = max(8 if key == "calls" else 1, current[key])
        current[key] += extra
        if key == "requests":
            job["extended_requests"] = job.get("extended_requests", 0) + extra
        if (key == "rounds" and "requests" not in job["task"].get("budget", {})
                and current["requests"] is not None and not job.get("legacy_request_limit")):
            current["requests"] += extra


def _revision_limit(count, initial):
    # Round 2 alone can move the first prediction by ceil(20%), at least one.
    return max(1, (initial + 4) // 5) if count == 2 and initial else 0


def accepts_estimate(count, prior, value):
    if type(value) is not int or not max(1, count) <= value <= 9999:
        return False
    # A malformed first response might consume a request without establishing
    # the baseline. Its first valid replacement is not a revision.
    return prior is None or (count == 2 and abs(value - prior) <= _revision_limit(count, prior))


def _pace(window, count):
    """Percentage uses the same inclusive window as strict mode, without rounding at boundaries."""
    if window is None:
        return None, "unlimited", "No round limit is set. Proceed based on observations."
    remaining = min(window, max(0, window - count + 1))
    bands = (
        (80, "plan", "Plan and execute normally. State the observable result of each stage."),
        (50, "reuse", "Reuse valid observations and avoid duplicate captures and calculations."),
        (30, "act", "Once the target is roughly located, act within task constraints and remeasure."),
        (10, "unblock", "Explain each unmet criterion and its cause. Resolve critical blockers first."),
        (0, "finish", "Prioritize remaining critical steps and verification. Request specific human help if needed."),
    )
    for threshold, stage, message in bands:
        if remaining * 100 >= threshold * window and (window or not threshold):
            percent = round(remaining * 100 / window, 2) if window else 0
            return percent, stage, f"{percent:g}% remains including this round. {message}"


def reasoning(job, *, review_only=False):
    count = job.get("main_rounds", job.get("requests", 0))
    kind = job.get("request_kind", "main")
    estimate = job.get("expected_rounds")
    left = max(0, estimate - count) if estimate else None
    adjustment = _revision_limit(count, estimate) if kind == "main" else 0
    if review_only:
        instruction = "Review only the original goal and measured evidence. Leave the plan and round estimate unchanged."
    elif kind == "diagnosis":
        instruction = "Diagnose the pending feedback only. Keep the plan and estimate unchanged."
    elif kind != "main":
        instruction = ("This request does not consume a main round. Keep the round estimate unchanged."
                       if estimate else "Supply a first valid estimate only if replacing the initial plan.")
    elif estimate is None or count <= 1:
        instruction = "Supply estimated_rounds for total main planning rounds, including rounds already used."
    elif count == 2:
        instruction = (f"New evidence may justify changing estimated_rounds from {estimate} by up to "
                       f"{adjustment} in either direction. Omitted or out-of-range values retain the original estimate.")
    else:
        instruction = "The total round estimate is fixed. Omit estimated_rounds."
    if left == 0:
        instruction += " The estimated round count has been reached. Resolve verification gaps without skipping checks or resending actions."
    instruction += " Use the outline for reference only. Follow it where appropriate and adapt to evidence as conditions change."
    caps = limits(job)
    default = caps["requests"]
    if default is not None and "requests" not in job.get("task", {}).get("budget", {}):
        default -= job.get("repair_credit", 0)
    budget = caps.get("rounds", default)
    remaining = min(budget, max(0, budget-count+1)) if budget is not None else None
    # Only main planning rounds advance the ten-round window.
    window = budget if budget is not None else estimate
    urgent = window is not None and window - max(1, count) + 1 <= 10
    percent, pace, reminder = _pace(window, count)
    pending = job.get("pending_criteria", job.get("completion_criteria", []))
    observed = job.get("observed_effects", {})
    blocker = job.get("failure", {}).get("error", "")
    if review_only:
        reminder = f"{percent:g}% remains including this round." if percent is not None else ""
    if observed:
        reminder += " Observations confirm " + ", ".join(f"{key}={state}" for key, state in observed.items()) + "."
    if pending:
        reminder += " Still to verify — " + ", ".join(pending) + "."
    if blocker:
        reminder += f" The latest blocker was {blocker}."
    instruction = f"{reminder} Keep verification criteria intact and resolve outstanding receipts. {instruction}"
    if remaining is not None:
        rounds = f"{remaining} round remains" if remaining == 1 else f"{remaining} rounds remain"
        lead = (f"Only {rounds} including this one. Finish promptly." if urgent
                else f"{rounds} including this one. Plan accordingly.")
        if review_only:
            lead = f"{rounds} including this one."
        elif kind != "main":
            lead = f"Main planning round count remains at {count}. This request does not advance it."
        else:
            lead += " Probe within task constraints, adapt to feedback, avoid repeated previews, and retain required verification."
        instruction = f"{lead} {instruction}"
    paid = caps["requests"]
    requests_left = None if paid is None else max(0, paid - job.get("requests", 0))
    main_left = None if budget is None else max(0, budget - count)
    effective = [x for x in (main_left, requests_left) if x is not None]
    if requests_left is not None:
        instruction = (f"After this request, {requests_left} model requests remain under the current cap "
                       f"for planning, review, diagnosis and repair combined. Main-round progress follows. {instruction}")
    return dict(round=count, request_kind=kind, model_requests=job.get("requests", 0),
                requests_remaining=requests_left, request_counts=dict(job.get("request_counts", {})),
                effective_main_remaining=min(effective) if effective else None,
                request_pressure="strict" if requests_left is not None and requests_left < 10 else "normal",
                main_rounds=count, rounds_limit=budget, expected_rounds=estimate, rounds_left=left,
                remaining_percent=percent, pace=pace, pending_criteria=pending, observed_effects=observed,
                blocker=blocker, batch_completed=job.get("position", 0), batch_size=len(job.get("steps", [])),
                actions_confirmed=job.get("confirmed_actions", 0),
                captures=job.get("captures", 0), review_only=review_only,
                estimate_locked=count >= 3 and estimate is not None, estimate_revision_limit=adjustment,
                remaining_including_current=remaining, remaining_after_current=None if budget is None else max(0, budget-count),
                overrun=max(0, count - estimate) if estimate else 0,
                requests_limit=caps["requests"], round_instruction=instruction,
                severity="strict" if urgent else "normal")


def estimate(job, plan):
    if job.get("request_kind", "main") != "main" and job.get("expected_rounds") is not None:
        return
    count = job.get("main_rounds", job.get("requests", 0))
    value = plan.get("estimated_rounds")
    if accepts_estimate(count, job.get("expected_rounds"), value):
        job["expected_rounds"] = value
        job["estimated_at"] = count


def stage_of(job, catalog):
    if job.get("planning") or not job["steps"]:
        return "planning"
    if job["position"] >= len(job["steps"]):
        return "verification"
    name = job["steps"][job["position"]]["tool"]
    return tool_stage(catalog, job.get("tool_aliases", {}).get(name, name))


def tool_stage(catalog, name):
    spec = catalog.specs.get(name)
    return spec.recovery_stage if spec else "tool"


def calculation_key(catalog, name, args):
    """Hash actual array bytes, never the lossy shape-only representation in the log."""
    definition = catalog.definitions.get(name)
    if name not in catalog.pure or name in ("depth", "segment", "locate"):
        return None

    def array(value):
        if isinstance(value, np.ndarray) and not value.dtype.hasobject:
            return [value.dtype.str, value.shape, sha256(value.tobytes()).hexdigest()]
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError

    try:
        data = json.dumps([name, catalog.specs[name].version, definition, args],
                          default=array, sort_keys=True)
    except (ValueError, TypeError):
        return None
    return sha256(data.encode()).hexdigest()
