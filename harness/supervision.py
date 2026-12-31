"""Sustain one job across local recovery, model revision and human assistance."""
from __future__ import annotations

import json
import select
import sys
import time

from .planning import JsonModel, LocalPlanner, ModelPlanner, english_prompt
from .action_feedback import wait_for_controller
from .recovery import has_dispatch, repair_state, reserve_revision
from .progress import BudgetSpent, charge_request, extend, limits, reasoning, stage_of
from .verification import gaps_of


_CHANGE_VIEW = {"reference_not_found", "reference_ambiguous", "reference_conflict",
                "direction_conflict", "ambiguous_instance"}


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
        self.repairing = False

    def _note(self, job, strategy):
        failure = job.get("failure", {})
        self.log.event(job["id"], "recovery", strategy=strategy, reason=job.get("reason", ""),
                       stage=failure.get("recovery_stage", stage_of(job, self.session.catalog)),
                       incident_id=failure.get("incident_id"), origin=failure.get("origin"),
                       category=failure.get("category"),
                       repairs=job.get("repairs", {}))

    def _retryable(self, job):
        if (job.get("planning") or not job["steps"] or job.get("failure", {}).get("assessment_attempted") or
                job.get("failure", {}).get("deterministic") or
                job.get("failure", {}).get("recovery_stage") == "planning"):
            return False
        position = job["position"]
        if position == len(job["steps"]) and not job["task"].get("verification"):
            return False
        step = job["steps"][min(position, len(job["steps"])-1)]
        name = step["tool"]
        if name not in self.session.catalog.specs:
            return False
        # Repeating a conflicting identification needs a different observation
        # strategy. Leave transient capture/depth failures on the local retry path.
        observation = job.get("failure", {}).get("observation")
        gaps = gaps_of(observation)
        if (job.get("search_recovery") or any(gap in _CHANGE_VIEW for gap in gaps)
                or self.advisor is not None and job.get("failure", {}).get("tool_request")):
            return False
        attempts = observation.get("attempts") if isinstance(observation, dict) else None
        if "target_not_found" in gaps and isinstance(attempts, list) and any(
                isinstance(attempt, dict) and attempt.get("purpose") == "proposal" for attempt in attempts):
            # The advised region, synonyms and a possible tighter crop have
            # already been searched. Let the planner change the observation.
            return False
        # A partially executed skill can re-enter the same receipt path to refresh
        # the observation following its write. A new command isn't a fresh reading.
        if job.get("reason", "").startswith(("QualityGap:", "MotionCheckGap:")):
            return True
        resolved = self.session.resolve(name)
        if not resolved["writes"] and not resolved["retry_safe"]:
            return False
        if resolved["writes"]:
            if name in ("pick_object", "place_object", "pick_and_place", "activate_observe",
                        "align_objects", "probe_alignment", "probe_view", "probe_grasp", "probe_lift"):
                # These skills have named stages. Refresh failed prerequisites
                # locally, including when the first sensor read never arrived.
                return True
            return has_dispatch(job, self.log.actions(job["id"]))
        return True

    def _controller_ready(self, job, used, caps):
        """Observe once. Re-enter a guarded action only with proof it was never sent."""
        failure = job["failure"]
        origin = failure.get("origin", {})
        arm = origin.get("device")
        if not arm or used["local"] or not caps["local"]:
            return False
        used["local"] += 1
        self._note(job, "wait_for_controller")
        self.session._checkpoint(job)
        report = wait_for_controller(self.session, job, arm)
        failure["controller_wait"] = report
        if report.get("dispatch_ready") is not True or report.get("gaps"):
            return False
        return any(row["state"] == "NOT_SENT" and row["id"] == origin.get("action_id")
                   and row["path"] == origin.get("path") for row in self.log.actions(job["id"]))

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
                    job.update(status="WAITING_INPUT", reason="human budget exhausted. Use /extend to increase it.")
                    session._checkpoint(job)
                return session._result(job)
            extend(job, key="human")
            self.log.event(job["id"], "extend", limits=job["limits"])
            job.pop("human_budget_blocked")
            return session._finish(job, "WAITING_INPUT", job.pop("deferred_question"))
        job.pop("question", None)
        operator = None
        if advice and not advice.startswith("/extend"):
            # A specific intervention may reopen this incident, not every stage
            # or unrelated deterministic computation in the job.
            failure = job.get("failure", {})
            job.pop("pending_revision", None)
            if failure:
                used, _ = repair_state(job, session.catalog)
                used.update(local=0, model=0)
                incident = job["recovery_incidents"].get(failure.get("incident_id"), {})
                incident.pop("rejected_inputs", None)
                key = failure.get("origin", {}).get("calculation_key")
                job.get("failed_computations", {}).pop(key, None)
        if advice.startswith("/steps "):
            try:
                steps = json.loads(advice.split(" ", 1)[1])
                operator = _OperatorPlan(steps)
            except ValueError:
                job.pop("advice", None)
                return session._finish(job, "WAITING_INPUT", 'Use /steps followed by a JSON array of steps.')
        elif advice.startswith("/verify "):
            try:
                rule = json.loads(advice.split(" ", 1)[1])
                if not isinstance(rule, dict) or "id" not in rule:
                    raise ValueError
            except ValueError:
                job.pop("advice", None)
                return session._finish(job, "WAITING_INPUT", 'Use a verification rule such as /verify {"id":"measured"}.')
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
        if job.get("pending_revision") and advice.startswith("/extend"):
            if self.advisor is None:
                return session._finish(job, "WAITING_INPUT", "The pending revision requires an advisor or /steps.")
            if not reserve_revision(job, session.catalog):
                return session._finish(job, "WAITING_INPUT", "The pending repair needs operator guidance.")
            self._note(job, "model_revision")
            revision = self.advisor
        if revision is None:
            job.pop("advice", None)
        self.repairing = bool(revision and job.get("failure"))
        result = session._drive(job, resumed=resumed, supervisor=self, revision=revision)
        while result.status == "RECOVERING":
            signal = self.log.load(job["id"])["signal"]
            if signal:
                return session._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
            if job.get("planning") in ("model", "operator"):
                break
            used, caps = repair_state(job, session.catalog)
            if sum(used.values()) >= caps["total"]:
                break
            failure = job.get("failure", {})
            if failure.get("category") == "controller_not_reached":
                ready = self._controller_ready(job, used, caps)
                signal = self.log.load(job["id"])["signal"]
                if signal:
                    return session._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
                if self.log.motion_lock(job["cell"]):
                    return session._finish(job, "SAFETY_HOLD", result.reason)
                if self.log.outstanding(job["cell"]):
                    return session._finish(job, "RECONCILE", result.reason)
                if not ready:
                    break
                result = session._drive(job, resumed=True, supervisor=self)
                continue
            if used["local"] < caps["local"] and self._retryable(job):
                used["local"] += 1
                self._note(job, "local_refresh")
                result = session._drive(job, resumed=True, supervisor=self)
                continue
            try:
                if self.advisor is None or not reserve_revision(job, session.catalog):
                    break
            except BudgetSpent as exc:
                job["exhausted"] = exc.key
                self.log.event(job["id"], "budget_exhausted", key=exc.key, reason=str(exc))
                return session._finish(job, "WAITING_INPUT", str(exc))
            self._note(job, "model_revision")
            self.repairing = True
            result = session._drive(job, resumed=True, supervisor=self, revision=self.advisor)
        if result.status != "RECOVERING":
            return result
        maximum = limits(job)["human"]
        if maximum is None or job.get("human", 0) < maximum:
            self._note(job, "human")
        reason = result.reason
        cause = job.get("failure", {}).get("error")
        if cause and cause != reason:
            reason = f"{cause}. {reason}"
        failure = job.get("failure", {})
        if failure.get("category") == "controller_not_reached":
            arm = failure["origin"].get("device", "affected")
            reason += (f" Check {arm} controller readiness and any outstanding motion at the workcell. "
                       "No automatic controller reset or pose change. Enter /retry after resolving the condition.")
        elif failure.get("deterministic") and self.advisor is None:
            reason += " Prevented repeated_failure with identical inputs. Change the inputs or method."
        if not job["task"].get("verification"):
            reason += " Use /verify with a JSON object to add acceptance criteria."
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
            charge_request(job, "diagnosis")
            seen.append(receipt.action_id)
            self.session._checkpoint(job)
            progress = reasoning(job)
            self.log.event(job["id"], "reasoning_request", **progress)
            result = self.advisor.model(
                english_prompt("Diagnose the pending action only. Return a JSON object with field advice "
                               "describing what to check at the workcell. Do not declare the target reached, "
                               "resend a command, clear errors or issue actions."),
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
                print(f"R suggests checking the following. {advice}", file=sys.stderr, flush=True)
            prompt = ("Verify the receipt, then use unlock-motion in another terminal to release the software lock" if hold else
                      "Enter /retry for fresh feedback or run reconcile in another terminal" if reconcile else
                      f"Enter /extend or use another terminal to run advise {job_id} {result.version} "
                      f"{result.question_id} /extend" if blocked else
                      f"Enter guidance, /retry, /steps, /extend or /verify, or use another terminal to run advise {job_id} "
                      f"{result.version} {result.question_id} 'your guidance'")
            print(f"[{result.status}] {job_id} {result.reason}\n{prompt}. You can also use /pause or /cancel.",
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
                prompt = self.session._finish(current, "WAITING_INPUT", "The lock has been released. Enter /retry when ready to continue.")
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
