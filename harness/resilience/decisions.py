"""Persistent human decisions. Neither plan revisions nor command echoes are new questions."""
import re

from harness.planner.advice import projected_answer
from harness.planner.exploration import digest


def subject(text):
    """Normalize common requests without conflating different named objects or attributes."""
    words = re.findall(r"[\w-]+", text.casefold())
    stop = set("a an the what should shall which can could would do please tell me you to i we "
               "select choose specify prefer want for use using used is be need provide confirm "
               "like your would of this with our should kindly may need".split())
    tokens = sorted({w for w in words if w not in stop})
    return tokens or words


def decision_key(job, text, epoch):
    failure = job.get("failure", {})
    step = failure.get("step") or {}
    question = job.get("clarification")
    # Group related failures by the still-missing decision rather than by the
    # alias, exception string, plan path or tool chosen for the last retry.
    if question:
        need = ["question", subject(question)]
    elif failure.get("incident_id"):
        need = ["incident", failure["incident_id"], failure.get("category") if
                failure.get("recovery_stage") == "planning" else None]
    else:
        need = ["issue", failure.get("recovery_stage"), subject(text)]
    return digest([epoch, need, step.get("target_id"), step.get("feature"), step.get("required_features"),
                   job.get("phase"),
                   job.get("task", {}).get("scene")])


def answered(job, question, epoch):
    """Only a still-effective reply to this decision may suppress a new request."""
    reply = job.get("answered_question") or {}
    if (not reply.get("question") or reply.get("epoch", epoch) != epoch
            or subject(reply["question"]) != subject(question)
            or not projected_answer(job, reply.get("answer"), reply.get("id"))):
        return False
    requests = job.get("assistance_requests", {})
    return (reply.get("id") not in requests.values()
            or requests.get(decision_key(job, question, epoch)) == reply["id"])


def record_question(job, reason, epoch):
    key = decision_key(job, reason, epoch)
    prior = job.setdefault("assistance_requests", {}).get(key)
    if prior and not any(row.get("id") == prior and not projected_answer(job, row.get("text"), prior)
                         for row in job.get("human_advice", ())):
        return prior
    job["current_decision"] = key


def commit_question(job):
    key = job.pop("current_decision", None)
    if key:
        job["assistance_requests"][key] = job["question"]


def adjudicate(snapshot):
    """Choose the next recovery step without touching the journal, planner or hardware.

    A model's blocker describes its proposal. The evidence, authority and actual
    budget in this snapshot are supplied by the executor.
    """
    def choose(action, reason, *resources):
        return dict(action=action, reason=reason, resources=list(resources))

    if snapshot.get("signal"):
        return choose("CANCELLED" if snapshot["signal"] == "cancel" else "PAUSED", "control_signal")
    if snapshot.get("locked"):
        return choose("SAFETY_HOLD", "motion_lock")
    if snapshot.get("outstanding"):
        return choose("RECONCILE", "pending_receipt")
    if snapshot.get("boundary"):
        return choose("report", "stage_boundary")
    blocker = snapshot.get("blocker") or {}
    kind, future = blocker.get("kind"), blocker.get("scope") == "future"
    if snapshot.get("quota"):
        return choose("budget", "quota", *snapshot["quota"])
    if snapshot.get("answered"):
        if snapshot.get("revised") or snapshot.get("restricted"):
            return choose("suppress", "already_answered")
        return choose("revise", "apply_answer", "model")
    if snapshot.get("restricted") or snapshot.get("source") != "model":
        return choose("ask", "restricted_scope", "human")
    if not future and kind in {"permission", "choice", "safety", "acceptance"}:
        return choose("ask", kind, "human")
    if snapshot.get("pending_images"):
        return choose("revise", "evaluate_pending_images", "model")
    if snapshot.get("stale"):
        return choose("revise", "refresh_source", "model")
    if snapshot.get("path_failure") or kind == "path" and not future:
        return choose("revise", "different_path", "model")
    if snapshot.get("viewpoint") or snapshot.get("stalled"):
        return choose("revise", "new_view", "model")
    if future:
        return choose("revise", "current_stage_only", "model")
    if kind == "evidence" or blocker.get("missing") and not blocker.get("requires_human"):
        return choose("revise", "missing_evidence", "model")
    if snapshot.get("unchanged"):
        return choose("revise", "new_step", "model")
    return choose("ask", kind or "unresolved_decision", "human")


_GUIDANCE = {
    "apply_answer": "Apply history.answered_question. Continue the first unfinished step under that decision.",
    "evaluate_pending_images": "Inspect the supplied new evidence before deciding which input is missing.",
    "refresh_source": "Refresh missing or obsolete dependencies first. Rebind the same physical instance. "
                      "Do not copy old image coordinates or replay a completed action.",
    "different_path": "Use the failed samples to propose a different permitted waypoint or segmented path. "
                      "Check the full path. New IK seeds alone do not establish a different path.",
    "new_view": "Address the missing feature with a new authorized viewpoint candidate and remeasurement. "
                "Do not repeat a stationary calculation. If blocked, identify the exact remaining permission "
                "or input and the alternatives ruled out.",
    "current_stage_only": "Plan the next permitted step of the current stage. Defer the later decision.",
    "missing_evidence": "Use an independent permitted observation or computation to resolve the current gap. "
                        "Report any remaining blocker with evidence and rejected alternatives.",
    "new_step": "Supply a genuinely new executable next step. Do not repeat the completed prefix.",
}


def correction(reason, blocker, failure):
    request = dict(kind=reason, instruction=_GUIDANCE[reason])
    if blocker:
        request["blocker"] = blocker
    if failure.get("path_failure"):
        request["path_failure"] = failure["path_failure"]
    return request
