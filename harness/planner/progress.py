"""Durable task budgets, planning progress and deterministic failure identities."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import re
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
    if "initial_budget" not in job:
        job["initial_budget"] = deepcopy(budget)
        job["budget_sources"] = {
            key: ("checkpoint" if key in current and current[key] != budget.get(key)
                  else "explicit" if key in budget else "default")
            for key in ("requests", "rounds", "calls", "captures", "human")}
    for key, default in (("requests", budget.get("rounds", 3)), ("calls", 64), ("captures", None), ("human", None)):
        current.setdefault(key, budget.get(key, default))
    if "rounds" in budget:
        current.setdefault("rounds", budget["rounds"])
    return current


def effective_budget(job):
    """Project current limits for R without making an implicit cap explicit in the executor."""
    return {**deepcopy(job.get("task", {}).get("budget", {})), **limits(job)}


def budget_snapshot(job):
    return {key: dict(used=job.get("main_rounds", job.get("requests", 0)) if key == "rounds"
                      else job.get(key, 0), limit=cap) for key, cap in limits(job).items()}


def exhausted_limits(job):
    """Compute from actual usage even if R requested help before the next reservation."""
    return tuple(key for key, row in budget_snapshot(job).items()
                 if row["limit"] is not None and row["used"] >= row["limit"])


_RESOURCES = {
    "requests": r"\b(?:model|llm|api|(?<!human )(?<!operator )requests?)\b|模型|规划请求",
    "calls": r"\b(?:tools?|(?<!model )(?<!api )(?<!llm )calls)\b|工具",
    "captures": r"\bcaptures?\b|拍摄|采集",
    "rounds": r"\brounds?\b|主轮|主规划轮",
    "human": r"\b(?:human|operator)\b|人工",
}


def _quota_question(job, text):
    # A model can describe both an immediate budget hold and later task needs.
    # Match a quota request, never mere mention of a low balance.
    if not isinstance(text, str):
        return ()
    clauses = re.split(r"[.!;。！；\n]|(?<=[?？])", text.lower().split("budget usage:")[0])
    due = set(exhausted_limits(job))
    found = []
    for clause in clauses:
        # A legacy model prompt may ask for permission and funding in the same
        # sentence. Changing the balance must not answer the permission request.
        if ("?" in clause or "？" in clause) and re.search(
                r"\b(?:authorize|approve|allow|permit|confirm)\b.*\b(?:motion|move|grasp|lift|release|insert)\b"
                r"|\b(?:and|or) (?:move|grasp|lift|release|insert)\b|(?:批准|允许|授权|确认).*(?:动作|运动|抓取|释放|插入)", clause):
            return ()
        if not (re.search(r"\b(?:budget|quota|allowance|limit|credits?)\b|额度|预算|上限", clause)
                and re.search(r"\b(?:extend|increase|raise|add|exhausted|depleted|out of|reached)\b"
                              r"|扩容|增加|用尽|耗尽|用完|已达", clause)):
            if "?" in clause or "？" in clause:  # Another decision still requires a real reply.
                return ()
            continue
        for key, pattern in _RESOURCES.items():
            if key in due and key not in found and re.search(pattern, clause):
                found.append(key)
    return tuple(found)


def is_budget_question(job, text):
    return bool(_quota_question(job, text))


def budget_blockers(job):
    """An exhausted resource need not be required to run the next step."""
    waiting = job.get("budget_waiting_for")
    if waiting and job.get("question") == waiting["question"]:
        return tuple(waiting["keys"])
    due = exhausted_limits(job)
    marker = job.get("exhausted")
    deferred = job.get("deferred_question")
    if job.get("human_budget_blocked") and deferred and not _quota_question(job, deferred):
        # Legacy jobs sometimes kept the previous exhausted tool marker while
        # asking for a different decision. Only restore that decision.
        return ("human",)
    if job.get("clarification") and not _quota_question(job, job["clarification"]) and not job.get("budget_wait"):
        return ()
    # Reservations can fail before a cap, e.g. a paired probe + retreat needs two calls.
    if marker and limits(job).get(marker) is not None:
        blockers = [marker]
    else:
        blockers = list(_quota_question(job, job.get("clarification") or job.get("deferred_question")
                                        or job.get("reason")))
    if ("rounds" in blockers or ("requests" in blockers and not job.get("pending_revision")
                                 and "model" in (job.get("planning"), job.get("question_from"))
                                 and job.get("request_kind") == "main")):
        blockers.extend(key for key in ("rounds", "requests") if key in due and key not in blockers)
    if not blockers and job.get("human_budget_blocked") and "human" in due:
        blockers.append("human")
    return tuple(blockers)


def budget_prompt(job):
    counts = budget_snapshot(job)
    due, blockers = exhausted_limits(job), budget_blockers(job)
    rows = ", ".join(f"{k} {v['used']}/{v['limit']}" for k, v in counts.items() if v["limit"] is not None)
    return (f"Budget usage: {rows or 'unlimited'}. Exhausted: {', '.join(due) or 'none'}. "
            f"Blocking: {', '.join(blockers) or 'none'}. "
            "For a single blocker use /extend 20. For selected limits use e.g. /extend requests=20 calls=100.")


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


def parse_extension(text):
    """Return a default, a single increment, or validated named increments."""
    parts = text.strip().split()
    if not parts or parts[0] != "/extend":
        return None
    if len(parts) == 1:
        return {}
    amount = r"[1-9][0-9]{0,11}"
    if len(parts) == 2 and re.fullmatch(amount, parts[1]):
        return int(parts[1])
    values = {}
    for field in parts[1:]:
        key, _, value = field.partition("=")
        if key not in _RESOURCES or key in values or not re.fullmatch(amount, value):
            raise ValueError("Use /extend 20 or /extend requests=20 calls=100. Use each positive increment once.")
        values[key] = int(value)
    return values


def extend(job, key=None, *, increments=None):
    """Apply selected increments as one unit. Bare /extend never guesses among exhausted limits."""
    current = limits(job)
    if key is not None:
        increments = {key: max(8 if key == "calls" else 1, current[key])} if current.get(key) is not None else {}
        if not increments:
            return {}
    elif not increments or isinstance(increments, int):
        due, blocking = exhausted_limits(job), budget_blockers(job)
        choices = blocking if increments else (blocking or due)
        if len(choices) != 1 or (not increments and len(set(due) | set(blocking)) > 1):
            return {}
        selected = choices[0]
        increments = {selected: increments or max(8 if selected == "calls" else 1, current[selected])}
    if any(current.get(k) is None or type(v) is not int or v <= 0 for k, v in increments.items()):
        raise ValueError("Supply positive increments only for limits configured on this task.")
    changes = dict(increments)
    # A legacy implicit request allowance follows its round cap only for the
    # old single-dimension shorthand. Never alter unselected named dimensions.
    if (key == "rounds" and "requests" not in job["task"].get("budget", {})
            and current["requests"] is not None and not job.get("legacy_request_limit")):
        changes["requests"] = changes["rounds"]
    for name, extra in changes.items():
        current[name] += extra
        job.setdefault("budget_sources", {})[name] = "extension"
        if name == "requests":
            job["extended_requests"] = job.get("extended_requests", 0) + extra
    if job.get("exhausted") in changes and job["exhausted"] not in exhausted_limits(job):
        job.pop("exhausted")
    return changes


def _revision_limit(count, initial):
    # Round 2 alone can move the first prediction by ceil(20%), at least one.
    return max(1, (initial + 4) // 5) if count == 2 and initial else 0


def accepts_estimate(count, prior, value):
    if type(value) is not int or not max(1, count) <= value <= 9999:
        return False
    # A malformed first response might consume a request without establishing
    # the baseline. Its first valid replacement is not a revision.
    return prior is None or (count == 2 and abs(value - prior) <= _revision_limit(count, prior))


def _pace(left, window):
    """Percentages and reminders share a single post-reservation snapshot."""
    if window is None:
        return None, "unlimited", "No hard limit is set. Proceed based on observations."
    bands = (
        (80, "plan", "Plan and execute normally. State the observable result of each stage."),
        (50, "reuse", "Reuse valid observations and avoid duplicate captures and calculations."),
        (30, "act", "Advance when conditions are met, within task constraints, and remeasure."),
        (10, "unblock", "Resolve critical blockers first."),
        (0, "finish", "Prioritize required steps and verification."),
    )
    for threshold, stage, message in bands:
        if left * 100 >= threshold * window and (window or not threshold):
            percent = round(left * 100 / window, 2) if window else 0
            return percent, stage, message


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
    paid, budget = caps["requests"], caps.get("rounds")
    requests_left = None if paid is None else max(0, paid - job.get("requests", 0))
    main_left = None if budget is None else max(0, budget - count)
    # Repair-only credit increases used and cap together. It never adds a free main request.
    windows = [(n, cap) for n, cap in ((main_left, budget), (requests_left, paid)) if cap is not None]
    effective = min((n for n, _ in windows), default=None)
    urgent = (effective is not None and effective < 10) or left == 0
    percent, pace, reminder = _pace(*min(windows, default=(left, estimate)))
    if urgent:
        pace = "finish" if pace == "finish" or (effective is not None and effective <= 1) else "unblock"
        reminder = ("Finish promptly. State the next actionable gap, combine compatible steps and avoid "
                    "redundant observations. Preserve human restrictions, motion checks and verification.")
    pending = job.get("pending_criteria", job.get("completion_criteria", []))
    observed = job.get("observed_effects", {})
    blocker = job.get("failure", {}).get("error", "")
    if review_only or kind == "diagnosis":
        reminder = "Review the available evidence only." if review_only else "Diagnose only."
    if percent is not None:
        subject = "limiting budget" if windows else "estimate"
        reminder = f"{percent:g}% of the {subject} remains after this request. {reminder}"
    if observed:
        reminder += " Observations confirm " + ", ".join(f"{key}={state}" for key, state in observed.items()) + "."
    if pending:
        reminder += " Still to verify — " + ", ".join(pending) + "."
    if blocker:
        reminder += f" The latest blocker was {blocker}."
    instruction = f"{reminder} Keep verification criteria intact and resolve outstanding receipts. {instruction}"
    rounds = ("No separate main-round cap." if budget is None else
              f"Main rounds: {count}/{budget}, {main_left} remaining.")
    if estimate is not None:
        rounds += f" Estimated total: {estimate}, overrun: {max(0, count-estimate)}."
    if requests_left is not None:
        rounds += (f" After this request, {requests_left} model requests remain "
                   "for planning, review, diagnosis and repair combined.")
    if effective is not None:
        rounds += f" At most {effective} further main rounds are available."
    if not review_only and kind == "main":
        rounds += " Probe within task constraints, adapt to feedback and avoid repeated previews."
    instruction = f"{rounds} {instruction}"
    inclusive = (None if effective is None else
                 effective + int(kind == "main" and count > 0 and all(cap > 0 for _, cap in windows)))
    return dict(round=count, request_kind=kind, model_requests=job.get("requests", 0),
                requests_remaining=requests_left, request_counts=dict(job.get("request_counts", {})),
                effective_main_remaining=effective,
                request_pressure="strict" if requests_left is not None and requests_left < 10 else "normal",
                main_rounds=count, rounds_limit=budget, expected_rounds=estimate, rounds_left=left,
                remaining_percent=percent, pace=pace, pending_criteria=pending, observed_effects=observed,
                blocker=blocker, batch_completed=job.get("position", 0), batch_size=len(job.get("steps", [])),
                actions_confirmed=job.get("confirmed_actions", 0),
                captures=job.get("captures", 0), review_only=review_only,
                estimate_locked=count >= 3 and estimate is not None, estimate_revision_limit=adjustment,
                remaining_including_current=inclusive, remaining_after_current=effective,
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
