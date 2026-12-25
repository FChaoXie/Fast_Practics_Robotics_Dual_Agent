"""Last recovery step for persistent recipe missions. No actuator commands here."""
from .config import CONFIG
from .monitor import current
from .monitor.recorder import clean


def model_repair(reasoner,*,domain,status,reason,goal,progress,brief,can_retry,attempt):
    """Called after local recovery. R can request another verified pass or ask for help."""
    trace = current.get()
    if trace:
        trace.emit("local_check",message="本地恢复未完成任务",reason=reason)
    options = ["ask_human"]
    if can_retry:
        options.append("retry")
    if not reasoner.provider or attempt>=min(CONFIG.recovery.max_replans,CONFIG.recovery.max_recoveries):
        return None
    if str(reason).startswith(("planner_http_","planner_connect_","missing_openai_key","invalid_key_file")):
        return None
    context = dict(mode="task_recovery",domain=domain,status=status,reason=reason,
                   brief=brief,goal=goal,allowed=options,attempt=attempt+1,
                   human_hint=reasoner.hint,completed=progress.get("completed",[]),
                   remaining=progress.get("remaining",[]),
                   evidence=clean(progress.get("evidence",{})),
                   tried=progress.get("methods",{}))
    if trace:
        trace.emit("replan",message="本地恢复未解决，交给 R 选择修复方法",feedback=context)
    try:
        reply,_ = reasoner._request(context,reply_limit=2048)
    except Exception:
        return None
    if not isinstance(reply,dict) or reply.get("choice") not in options:
        return None
    key = "question" if reply["choice"]=="ask_human" else "hint"
    text = reply.get(key)
    if set(reply)!={"choice",key} or not isinstance(text,str) or not text.strip() or len(text)>300:
        return None
    return reply["choice"],clean(text)
