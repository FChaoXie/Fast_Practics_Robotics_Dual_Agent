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
    for key, default in (("requests", 3), ("calls", 64), ("captures", None), ("human", None)):
        current.setdefault(key, budget.get(key, default))
    return current


def charge(job, key):
    maximum = limits(job)[key]
    used = job.get(key, 0)
    if maximum is not None and used >= maximum:
        raise BudgetSpent(f"{key} 预算已用尽，请用 /extend 追加额度", key)
    job[key] = used + 1


def extend(job, key=None):
    current = limits(job)
    if key is None:
        key = job.pop("exhausted", None)
    if key is not None and current[key] is not None:
        # An interrupted composite call needs room for its parent and children.
        # Never silently purchase additional model requests for a tool-limit issue.
        current[key] += max(8 if key == "calls" else 1, current[key])


def _revision_limit(count, initial):
    # Round 2 alone can move the first prediction by ceil(20%), at least one.
    return max(1, (initial + 4) // 5) if count == 2 and initial else 0


def accepts_estimate(count, prior, value):
    if type(value) is not int or not count <= value <= 9999:
        return False
    # A malformed first response might consume a request without establishing
    # the baseline. Its first valid replacement is not a revision.
    return prior is None or (count == 2 and abs(value - prior) <= _revision_limit(count, prior))


def _pace(window, count):
    """Percentage uses the same inclusive window as strict mode, without rounding at boundaries."""
    if window is None:
        return None, "unlimited", "未设轮数上限，按现场证据推进。"
    remaining = min(window, max(0, window - count + 1))
    bands = (
        (80, "plan", "正常规划和执行，明确各阶段的可观测结果。"),
        (50, "reuse", "优先复用仍有效的观测，避免重复采集和计算。"),
        (30, "act", "减少重复计算，已有大致定位时推进符合约束的操作并复测。"),
        (10, "unblock", "逐项说明未完成条件和阻塞原因，优先解除关键阻塞。"),
        (0, "finish", "优先完成剩余关键步骤和验收，无法继续时提出具体人工协助请求。"),
    )
    for threshold, stage, message in bands:
        if remaining * 100 >= threshold * window and (window or not threshold):
            percent = round(remaining * 100 / window, 2) if window else 0
            return percent, stage, f"含本轮剩余 {percent:g}%。{message}"


def reasoning(job, *, review_only=False):
    count = job.get("requests", 0)
    estimate = job.get("expected_rounds")
    left = max(0, estimate - count) if estimate else None
    adjustment = _revision_limit(count, estimate)
    if review_only:
        instruction = "本轮只对照原始目标与实测证据复核，不修改计划或预计轮数。"
    elif estimate is None or count <= 1:
        instruction = "本轮须给出预计总模型请求轮数 estimated_rounds，含已用轮次。"
    elif count == 2:
        instruction = (f"本轮可根据新证据将 estimated_rounds 在 {estimate} 轮基础上增减至多 "
                       f"{adjustment} 轮。省略或超出范围则保留原估计。")
    else:
        instruction = "预计总轮数已冻结，请勿再提交 estimated_rounds。"
    if left == 0:
        instruction += "已达到预计轮数，优先补齐验收缺口，不能跳过验收或重发动作。"
    instruction += "全局大纲仅供参考。进展顺利时可沿用，现场与计划不符时须据实调整后续步骤。"
    budget = limits(job)["requests"]
    remaining = max(0, budget-count+1) if budget is not None else None
    # Count the current request in the ten-round window. Only use the
    # estimate when there is no hard request cap.
    window = budget if budget is not None else estimate
    urgent = window is not None and window - count + 1 <= 10
    percent, pace, reminder = _pace(window, count)
    pending = job.get("pending_criteria", job.get("completion_criteria", []))
    observed = job.get("observed_effects", {})
    blocker = job.get("failure", {}).get("error", "")
    if review_only:
        reminder = f"含本轮剩余 {percent:g}%。" if percent is not None else ""
    if observed:
        reminder += "当前有实测依据的结果：" + "、".join(f"{key}={state}" for key, state in observed.items()) + "。"
    if pending:
        reminder += "尚待核实：" + "、".join(pending) + "。"
    if blocker:
        reminder += f"最近阻塞：{blocker}。"
    instruction = reminder + "不可降低验收标准或跳过未确认回执。" + instruction
    if remaining is not None:
        lead = f"含本轮只剩 {remaining} 轮，请尽快完成任务。" if urgent else f"含本轮还有 {remaining} 轮，请合理安排。"
        if review_only:
            lead = f"含本轮剩余 {remaining} 轮。"
        else:
            lead += "鼓励按任务约束试探并根据反馈调整，避免反复预演，保留必要验收。"
        instruction = lead + instruction
    return dict(round=count, expected_rounds=estimate, rounds_left=left,
                remaining_percent=percent, pace=pace, pending_criteria=pending, observed_effects=observed,
                blocker=blocker, batch_completed=job.get("position", 0), batch_size=len(job.get("steps", [])),
                actions_confirmed=job.get("confirmed_actions", 0),
                captures=job.get("captures", 0), review_only=review_only,
                estimate_locked=count >= 3 and estimate is not None, estimate_revision_limit=adjustment,
                remaining_including_current=remaining, remaining_after_current=None if remaining is None else max(0,remaining-1),
                overrun=max(0, count - estimate) if estimate else 0,
                requests_limit=budget, round_instruction=instruction,
                severity="strict" if urgent else "normal")


def estimate(job, plan):
    count = job["requests"]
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
    if name.startswith("capture"):
        return "capture"
    if name in {"get_gripper", "get_gripper_feedback", "grasp_object", "grip", "set_width",
                "set_gripper_width", "verify_grasp", "probe_grasp", "check_holding", "pick_object",
                "probe_lift", "pick_and_place", "place_object"}:
        return "gripper"
    if name in {"check_quality", "verify_view", "measure", "inspect", "preview", "measure_region",
                "measure_assembly", "measure_end_levels", "find_object", "activate_observe", "probe_view", "check_ram_edges", "segment", "depth", "locate", "inspect_region"}:
        return "vision"
    if name in {"move_j", "move_l", "move_relative", "rotate_relative", "adjust_view",
                "acquire_view", "look_at", "plan_nearby", "probe_alignment", "align_objects", "check_motion",
                "probe_sim", "probe_contact", "reframe_sim"}:
        return "motion"
    if name in catalog.definitions:
        return "compute"
    return "geometry" if name in catalog.pure else "tool"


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
