"""Optional final sign-off, separate from the physical evidence required for success."""
import re

_PROMPT = ("The evidence checks passed. You requested final human acceptance. "
           "Reply 'I accept the final result' to accept, or give a correction.")
_REQUIRE = re.compile(
    r"(?:(?:最后|最终)(?:的?验收)?)?(?:请|需要|要求|必须|需)(?:由)?(?:人工|我|操作员)(?:进行)?(?:最终)?验收"
    r"|(?:最后|最终)(?:的?验收)?(?:必须|需)?由(?:人工|我|操作员)(?:完成|确认)"
    r"|(?:请)?(?:等待|保留)(?:最终)?人工验收"
    r"|(?:please )?(?:require|wait for) (?:final )?(?:human|operator) (?:acceptance|approval|sign-off)"
    r"|(?:final )?(?:human|operator) (?:acceptance|approval|sign-off) is (?:required|mandatory)"
    r"|final acceptance requires (?:human|operator) approval", re.I)
_WAIVE = re.compile(
    r"(?:(?:最后|最终)(?:的?验收)?)?(?:无需|不需要|不必|取消|不一定(?:必须|需要)?)(?:由)?人工验收"
    r"|(?:final )?(?:human|operator) (?:acceptance|approval|sign-off) is (?:optional|not required)"
    r"|(?:please )?(?:waive|do not require) (?:final )?(?:human|operator) (?:acceptance|approval|sign-off)", re.I)
_ACCEPT = {"i accept the final result", "i approve the final result", "人工验收通过", "验收通过", "确认验收通过"}


def directive(text):
    """An acceptance preference applies only to sign-off, never to motion or evidence."""
    clause = text.strip().rstrip(".!。！；;")
    if _REQUIRE.fullmatch(clause):
        return True
    if _WAIVE.fullmatch(clause):
        return False


def required(job):
    """Only explicit task instructions and matched human replies can change this policy."""
    from harness.planner.advice import active_advice

    task = job["task"]
    need = task.get("constraints", {}).get("require_human_acceptance") is True
    for text in [task["goal"], *task.get("completion_criteria", ()),
                 *(row["text"] for row in active_advice(job))]:
        for clause in re.split(r"[。！；，,.!;\n]", text):
            choice = directive(clause)
            if choice is not None:
                need = choice
    return need


def request(session, job, assessment, approval):
    """Called only after a successful local or itemized verification, including on reply."""
    if not required(job):
        return
    scope = dict(epoch=session.log.latest_action(job["cell"]), version=job["version"],
                 calibration=session.cell.revision)
    if approval and approval["scope"] == scope:
        session.log.event(job["id"], "final_acceptance", question=approval["question"], **scope)
        return
    job["final_acceptance"] = dict(scope=scope, assessment=assessment)
    job["clarification"] = _PROMPT
    return session._finish(job, "WAITING_INPUT", _PROMPT)


def reply(session, job, advisor):
    """Reuse the versioned Journal.advise answer. No new plan or device call on approval."""
    from harness.operator import gripper_scope
    from harness.planner.advice import clauses
    from harness.runtime.fact_store import FactStore

    text = job["advice"].strip().casefold().rstrip(".!。！")
    if text in {"yes", "no", "continue", "ok", "是", "否", "继续", "不通过", "验收不通过"}:
        job["clarification"] = _PROMPT
        return session._finish(job, "WAITING_INPUT", _PROMPT, step_completed=True, notify=False)
    pending = job.pop("final_acceptance")
    # A policy-only reply can also delegate the release decision. It never
    # requests a motion. Any correction or other instruction still goes to R.
    parts = clauses(text)
    waived = (any(directive(p) is False for p in parts) and not required(job)
              and all(directive(p) is False or gripper_scope.classify(p) == "planner" for p in parts))
    if text not in _ACCEPT and not waived:
        return  # A correction or an explicit command goes through normal operator handling.
    answer = job.pop("answered_question", {})
    question = job.pop("question", None)
    job.pop("advice", None)
    approval = None
    if (text in _ACCEPT and question and answer.get("id") == question and answer.get("question") == _PROMPT
            and answer.get("epoch") == pending["scope"]["epoch"]
            and answer.get("answer", "").strip().casefold().rstrip(".!。！") == text):
        approval = dict(scope=pending["scope"], question=question)
    if pending["assessment"]:
        job["assessment"] = pending["assessment"]
    store = FactStore(session, job)
    return session._verify(job, store.facts, advisor, "RECOVERING", store, approval=approval)
