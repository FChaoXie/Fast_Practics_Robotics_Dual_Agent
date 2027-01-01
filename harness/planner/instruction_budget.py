"""A temporary read-only instruction belongs to the operator's original tool allowance."""
from __future__ import annotations

import json
import re


_BUDGET = r"(?:the )?tool(?:[- ]call)? (?:budget|quota|limit)"
_EXTENSION = re.compile(
    rf"(?:i (?:authorize|allow) you to |(?:please )?)(?:extend|increase) {_BUDGET}"
    rf"|i can only extend {_BUDGET} once all \d+ remaining (?:tool )?calls have been exhausted"
    rf"|once {_BUDGET} is exhausted, i will extend it(?: so you can continue the task)?"
    rf"|(?:keep (?:both )?arms stationary|(?:use )?read-only operations only) until "
    rf"(?:i extend {_BUDGET}|{_BUDGET} is (?:extended|increased))"
    r"|(?:请|我允许你|我授权你)?(?:增加|扩展|追加)工具(?:调用)?(?:额度|预算|次数)"
    r"|(?:在)?工具(?:调用)?(?:额度|预算|次数)(?:增加|扩展|追加)前(?:保持双臂静止|只做只读操作)")
_READS = r"read-only (?:operations|checks|observations|work)"
_EXAMPLE = r"(?:(?:target|visual|depth|robot state|pose|position|image) (?:localization|inspection|measurement|verification))"
_WINDOW = re.compile(
    rf"(?:please )?use (?:the )?remaining (\d{{1,12}}) (?:tool )?calls (?:to perform|for) (?:useful )?{_READS}"
    rf"(?:, such as {_EXAMPLE}(?:(?:, |,? and ){_EXAMPLE})*)?"
    rf"|(?:please )?(?:keep (?:both )?arms stationary|perform {_READS} only) for (?:the )?remaining "
    r"(\d{1,12}) (?:tool )?calls"
    r"|(?:请)?(?:用|使用|把|将)?剩余(?:的)?\s*(\d{1,12})\s*次工具调用(?:只做|仅做|只进行|仅进行|进行|用于|仅用于)?"
    r"只读(?:操作|检查|观测)")
_DURING = re.compile(r"keep (?:both |the )?arms stationary during this process|(?:在)?(?:此期间|此过程中)保持双臂静止")


def _plain(text):
    return " ".join(text.casefold().split()).rstrip(".!;。！；")


def _rule(row, text):
    line = _plain(text)
    if _EXTENSION.fullmatch(line):
        return "extension"
    if _DURING.fullmatch(line):
        from harness.planner.advice import clauses
        # "During this process" inherits only the immediately preceding
        # bounded read request. Never expire an independent stationary order.
        lines = [_plain(p) for p in clauses(row["text"])]
        if lines.count(line) != 1 or lines.index(line) == 0:
            return
        line = lines[lines.index(line) - 1]
    match = _WINDOW.fullmatch(line)
    if match:
        return int(next(value for value in match.groups() if value))


def evaluate(job, row, text):
    """No prose or unrelated quota payment can itself change the tool allowance."""
    rule = _rule(row, text)
    if rule is None:
        return
    issued = row.get("issued", {})
    old = issued.get("limits", {}).get("calls")
    used = job.get("calls", 0)
    limit = job.get("limits", {}).get("calls")
    state = dict(scope="budget", status="active")
    if rule == "extension":
        if type(old) is int and type(limit) is int and limit > old:
            state.update(status="completed", receipt=dict(kind="budget_extended", key="calls",
                                                         previous=old, limit=limit))
    else:
        start = issued.get("calls")
        if type(start) is int and rule > 0 and used >= start + rule:
            state.update(status="expired", receipt=dict(kind="budget_window_elapsed", key="calls",
                                                      start=start, end=start + rule, used=used))
    return state


def hydrate(log, job):
    """Recover old advice boundaries once from task-local events, without updating the journal."""
    from harness.planner.advice import clauses

    pending = {row["id"]: row for row in job.get("human_advice", ())
               if row.get("id") and "issued" not in row and
               any(_rule(row, part) is not None for part in clauses(row["text"]))}
    if not pending:
        return
    rows = log.db.execute(
        "SELECT seq,event FROM events WHERE job=? AND json_extract(event,'$.kind') IN "
        "('advice','progress','extend','operator_command') ORDER BY seq", (job["id"],))
    limits = {}
    calls = None
    for seq, raw in rows:
        event = json.loads(raw)
        kind = event["kind"]
        if kind == "progress":
            calls = event.get("calls", calls)
        elif kind == "extend":
            limits.update(event.get("limits", {}))
        elif kind == "operator_command":
            if event.get("decision") in ("edit", "execute", "once"):
                change = event.get("changes", {}).get("max_tool_calls", {})
                if type(change.get("requested")) is int:
                    limits["calls"] = change["requested"]
                    calls = change.get("used", calls)
        elif event.get("matched") and (row := pending.get(event.get("question"))):
            if event.get("version") != row.get("version") or event.get("text", "").strip() != row["text"].strip():
                continue
            row["issued"] = event.get("issued") or dict(seq=seq, version=row["version"], calls=calls,
                                                       limits=dict(limits))
            del pending[row["id"]]
            if not pending:
                break


def read_only(row, text):
    """Return true only for an explicit, still-projected motion restriction."""
    rule = _rule(row, text)
    return isinstance(rule, int) or (rule == "extension" and bool(re.search(
        r"stationary|read-only|静止|只读", _plain(text))))
