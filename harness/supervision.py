"""Sustain one job across local recovery, model revision and human assistance."""
from __future__ import annotations

import json
import select
import sys
import time

from .planning import JsonModel, LocalPlanner, ModelPlanner
from .recovery import has_dispatch
from .progress import charge, extend, limits, reasoning, stage_of


class _OperatorPlan:
    """Human-supplied replacement steps are executed by the normal task runner."""
    operator = True

    def __init__(self, steps):
        self.steps = steps

    def plan(self, task, specs, inventory, history):
        return {"steps": self.steps, "outline": [s["tool"] for s in self.steps]}


class Supervisor:
    def __init__(self, session, *, advisor="auto", wait=True, console=False):
        self.session = session
        self.log = session.log
        if advisor == "auto":
            advisor = (ModelPlanner(JsonModel()) if isinstance(session.planner, LocalPlanner)
                       else session.planner)
        self.advisor = advisor
        self.wait = wait
        self.console = console

    def _note(self, job, strategy):
        self.log.event(job["id"], "recovery", strategy=strategy, reason=job.get("reason", ""),
                       stage=job.get("failure", {}).get("recovery_stage", stage_of(job, self.session.catalog)),
                       repairs=job.get("repairs", {}))

    def _retryable(self, job):
        if (job.get("planning") or not job["steps"] or job.get("failure", {}).get("assessment_attempted") or
                job.get("failure", {}).get("recovery_stage") == "planning"):
            return False
        position = job["position"]
        if position == len(job["steps"]) and not job["task"].get("verification"):
            return False
        step = job["steps"][min(position, len(job["steps"])-1)]
        name = step["tool"]
        if name not in self.session.catalog.specs:
            return False
        # A partially executed skill can re-enter the same receipt path to refresh
        # the observation following its write. A new command isn't a fresh reading.
        if job.get("reason", "").startswith(("QualityGap:", "MotionCheckGap:")):
            return True
        if self.session.resolve(name)["writes"]:
            if name in ("pick_object", "place_object", "pick_and_place", "activate_observe",
                        "align_objects", "probe_alignment", "probe_view", "probe_grasp", "probe_lift"):
                # These skills have named stages. Refresh failed prerequisites
                # locally, including when the first sensor read never arrived.
                return True
            return has_dispatch(job, self.log.actions(job["id"]))
        return True

    def _cycle(self, job, resumed):
        session = self.session
        advice = job.get("advice", "")
        if resumed and not advice and job.get("question") and job["status"] == "WAITING_INPUT":
            # Reattach to a budgeted question. Re-running the failed step on
            # reconnect could issue another request before the operator answers.
            return session._result(job)
        if job.get("human_budget_blocked"):
            if advice != "/extend":
                if job["status"] != "WAITING_INPUT":
                    job.update(status="WAITING_INPUT", reason="human 预算已用尽，请用 /extend 追加额度")
                    session._checkpoint(job)
                return session._result(job)
            extend(job, key="human")
            self.log.event(job["id"], "extend", limits=job["limits"])
            job.pop("human_budget_blocked")
            return session._finish(job, "WAITING_INPUT", job.pop("deferred_question"))
        job.pop("question", None)
        operator = None
        if advice:
            job["repairs"] = {}
            job.pop("failed_computations", None)
        if advice.startswith("/steps "):
            try:
                steps = json.loads(advice.split(" ", 1)[1])
                operator = _OperatorPlan(steps)
            except ValueError:
                job.pop("advice", None)
                return session._finish(job, "WAITING_INPUT", '请用 /steps 加 JSON 步骤数组')
        elif advice.startswith("/verify "):
            try:
                rule = json.loads(advice.split(" ", 1)[1])
                if not isinstance(rule, dict) or "id" not in rule:
                    raise ValueError
            except ValueError:
                job.pop("advice", None)
                return session._finish(job, "WAITING_INPUT", '请使用 /verify {"id":"measured"} 这样的格式')
            job["task"]["verification"] = rule
            job.pop("generated_rule", None)
            job.pop("advice", None)
        elif advice == "/retry":
            job.pop("advice", None)
        elif advice == "/extend" or advice.startswith("/extend "):
            extend(job)
            self.log.event(job["id"], "extend", limits=job["limits"])
            extra = job.pop("advice").partition(" ")[2].strip()
            pending = job.pop("pending_advice", "")
            if pending or extra:
                job["advice"] = " ".join(filter(None, (pending, extra)))
        # Human advice after a model question is routed directly back to R.
        # An offline operator can always repair the scene and request /retry.
        revision = (operator or self.advisor) if job.get("advice") else None
        if revision is None:
            job.pop("advice", None)
        result = session._drive(job, resumed=resumed, supervisor=self, revision=revision)
        budget = job["task"].get("budget", {})
        while result.status == "RECOVERING":
            signal = self.log.load(job["id"])["signal"]
            if signal:
                return session._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
            if job.get("planning") in ("model", "operator"):
                break
            stage = job.get("failure", {}).get("recovery_stage", stage_of(job, session.catalog))
            used = job.setdefault("repairs", {}).setdefault(stage, {"local": 0, "model": 0})
            if sum(used.values()) >= budget.get("max_recoveries", 5):
                break
            if used["local"] < budget.get("local_retries", 1) and self._retryable(job):
                used["local"] += 1
                self._note(job, "local_refresh")
                result = session._drive(job, resumed=True, supervisor=self)
                continue
            if self.advisor is None or used["model"] >= budget.get("replans", budget.get("max_replans", 1)):
                break
            used["model"] += 1
            self._note(job, "model_revision")
            job["replans"] += 1
            result = session._drive(job, resumed=True, supervisor=self, revision=self.advisor)
        if result.status != "RECOVERING":
            return result
        maximum = limits(job)["human"]
        if maximum is None or job.get("human", 0) < maximum:
            self._note(job, "human")
        reason = result.reason
        cause = job.get("failure", {}).get("error")
        if cause and cause != reason:
            reason = f"{cause}。{reason}"
        if not job["task"].get("verification"):
            reason += "。可用 /verify 加 JSON 补充任务验收条件"
        return session._finish(job, "WAITING_INPUT", reason)

    def _input(self):
        if self.console:
            try:
                if not select.select([sys.stdin], [], [], .25)[0]:
                    return None
                line = sys.stdin.readline()
                if line:
                    return line.strip()
            except (OSError, ValueError):
                pass
            # A detached terminal does not cancel a job or spend more model tokens.
            self.console = False
        time.sleep(.25)
        return None

    def _diagnose_pending(self, job, receipt):
        """R may explain missing feedback but it cannot acknowledge or repeat the command."""
        if (not isinstance(self.advisor, ModelPlanner) or not receipt.details.get("feedback")
                or self.log.motion_lock(job["cell"]) or self.log.load(job["id"])["signal"]):
            return ""
        seen = job.setdefault("diagnosed_actions", [])
        if receipt.action_id in seen:
            return job.get("feedback_advice", "")
        try:
            charge(job, "requests")
            seen.append(receipt.action_id)
            self.session._checkpoint(job)
            progress = reasoning(job)
            self.log.event(job["id"], "reasoning_request", **progress)
            result = self.advisor.model(
                '只诊断未决动作。只返回 JSON 对象，字段 advice 为现场核实建议。不得认定到位、重发、清错或下发动作。',
                dict(progress=progress, goal=job["task"]["goal"], action_id=receipt.action_id,
                     reference_outline=job.get("reference_outline", []),
                     feedback=receipt.details["feedback"]))
            text = str(result["advice"])
            self.log.event(job["id"], "feedback_advice", action_id=receipt.action_id, advice=text)
            job["feedback_advice"] = text
            self.session._checkpoint(job)
            return text
        except Exception as exc:
            self.log.event(job["id"], "feedback_advice_error", error=str(exc))
            return ""

    def _wait_for_reply(self, result):
        job_id = result.job_id
        reconcile = result.status == "RECONCILE"
        hold = result.status == "SAFETY_HOLD"
        advice = ""
        if reconcile:
            from .action_feedback import refresh_pending
            current = self.log.load(job_id)
            updated = refresh_pending(self.session, current)
            if updated and updated.state == "COMPLETED":
                return current
            if updated and updated.state == "IN_FLIGHT":
                advice = self._diagnose_pending(current, updated)
        if self.console:
            blocked = self.log.load(job_id).get("human_budget_blocked")
            if advice:
                print(f"R 的核实建议  {advice}", file=sys.stderr, flush=True)
            prompt = ("请核实回执并在另一终端使用 unlock-motion 解除软件锁" if hold else
                      "输入 /retry 重新读取本任务反馈，或在另一终端用 reconcile 核对回执" if reconcile else
                      f"仅接受 /extend，或在另一终端执行 advise {job_id} {result.version} "
                      f"{result.question_id} /extend" if blocked else
                      f"输入建议、/retry、/steps、/extend、/verify 或在另一终端执行 advise {job_id} "
                      f"{result.version} {result.question_id} '建议'")
            print(f"[{result.status}] {job_id} {result.reason}\n{prompt}，可用 /pause 或 /cancel。",
                  file=sys.stderr, flush=True)
        while True:
            current = self.log.load(job_id)
            if current["signal"] or current.get("advice"):
                return current
            if reconcile:
                if self.log.outstanding(current["cell"]) is None:
                    return current
            if hold and self.log.motion_lock(current["cell"]) is None:
                # Releasing a software hold never authorizes a new motion on its own.
                prompt = self.session._finish(current, "WAITING_INPUT", "锁已解除。确认可继续后输入 /retry")
                return self._wait_for_reply(prompt)
            line = self._input()
            if line in ("/cancel", "/pause"):
                self.log.signal(job_id, line[1:])
            elif line == "/retry" and reconcile:
                row = self.log.outstanding(current["cell"], job_id)
                if row and row["state"] == "IN_FLIGHT":
                    return current
            elif line and not reconcile and not hold:
                self.log.advise(job_id, result.version, result.question_id, line)

    def start(self, job, resumed=False):
        try:
            while True:
                try:
                    result = self._cycle(job, resumed)
                except Exception as exc:
                    # A failed plug-in should leave an actionable checkpoint, even if
                    # the recovery strategy itself couldn't complete.
                    job = self.log.load(job["id"])
                    job.pop("advice", None)
                    result = self.session._finish(job, "WAITING_INPUT", f"{type(exc).__name__}: {exc}")
                if not self.wait or result.status not in ("WAITING_INPUT", "RECONCILE", "SAFETY_HOLD"):
                    return result
                job = self._wait_for_reply(result)
                if job["signal"]:
                    status = "CANCELLED" if job["signal"] == "cancel" else "PAUSED"
                    return self.session._finish(job, status, job["signal"])
                job.pop("question", None)
                resumed = True
        except KeyboardInterrupt:
            self.log.signal(job["id"], "pause")
            return self.session._finish(self.log.load(job["id"]), "PAUSED", "keyboard interrupt")
