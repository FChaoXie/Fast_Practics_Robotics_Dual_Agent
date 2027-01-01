"""Sustain one job across local recovery, model revision and human assistance."""
from __future__ import annotations

from copy import deepcopy
import json
import select
import sys
import time

from harness.grasp import holding_reports
from harness.operator import operator_checks
from harness.resilience import decisions, recovery, recovery_review
from harness.planner.planning import JsonModel, LocalPlanner, ModelPlanner, english_prompt, readonly_reply
from harness.motion.action_feedback import wait_for_controller
from harness.grasp.grasp_recovery import has_lift_receipt
from harness.resilience.recovery import has_dispatch, path_of, repair_state, reserve_revision
from harness.planner.progress import BudgetSpent, budget_blockers, exhausted_limits, is_budget_question, limits, stage_of
from harness.planner import request_log
from harness.runtime.journal import StaleCheckpoint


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
        return recovery.retryable(self.session, job, advisor=self.advisor is not None,
                                  operator_mode=self._mode(job))

    @staticmethod
    def _mode(job):
        scope = job.get("operator_scope", {})
        if scope.get("version") == job["version"] and (
                scope.get("path") == path_of(job) or
                scope.get("verification") and job["position"] == len(job["steps"])):
            return scope.get("mode")

    def _review_only(self, job):
        # Operator steps and dispatched actions cannot be replaced by R's plan.
        return bool(self._mode(job) or job.get("plan_source") == "operator"
                    or job.get("failure", {}).get("origin", {}).get("source") == "operator"
                    or job.get("failure", {}).get("category") == "controller_not_reached"
                    or has_dispatch(job, self.log.actions(job["id"])))

    def _retry(self, job, *, observe=False):
        return self.session._drive(job, resumed=True, supervisor=self, operator_mode=self._mode(job),
                                   observe_path=path_of(job) if observe else None)

    def _diagnose(self, job, used):
        """Inspect existing state when retrying the operation itself cannot help."""
        failure = job["failure"]
        prefix = path_of(job)
        receipts = {row["path"]: row["state"] for row in self.log.actions(job["id"])
                    if row["path"] == prefix or row["path"].startswith(prefix + ".")}
        failure["local_diagnosis"] = dict(receipts=receipts, hint=failure.get("strategy_hint"),
                                         deterministic=failure.get("deterministic", False))
        used["local"] += 1
        self._note(job, "local_diagnosis")
        self.session._checkpoint(job)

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

    def _select_operation(self, job, update, selected, confirmation):
        """Preview a different registered operation, then install it through normal plan binding."""
        from harness.operator.parameter_policy import rebind_parameters
        from harness.operator.operator_parameters import apply_parameters
        from harness.resilience.recovery import keep_quality_check

        session = self.session
        name = job.get("tool_aliases", {}).get(selected, selected)
        if name not in session.catalog.specs:
            raise ValueError(f"Unknown tool {selected}.")
        spec = session.catalog.specs[name]
        canonical = spec.canonical or name
        values = update["requested"]
        remaining = job["steps"][job["position"]:]
        # Reuse an already planned, self-validating lift when a separate
        # read-only summary immediately precedes it. Do not invent lift data.
        item = operator_checks.offer(session, job) if canonical == "probe_lift" else None
        planned = remaining[1] if item and item["next_tool"] == selected else None
        new = deepcopy(planned) if planned else dict(tool=selected, args={})
        if not planned and canonical == "probe_lift" and "tolerance_m" in values:
            new["args"]["tolerance_m"] = values["tolerance_m"]
        staged = deepcopy(job)
        staged.pop("quality_hold", None)
        staged.pop("operator_localization", None)
        report = apply_parameters(session, staged, new, update["path"], values,
                                  scope=update["scope"], staged=True)
        update["proposal"] = dict(step=deepcopy(new), parameters=report.get("parameters", {}))
        if confirmation and confirmation.get("proposal") != update["proposal"]:
            raise ValueError("The proposed tool or effective parameters changed. Review it again.")
        session.catalog.input_signatures[name].bind(**new["args"])
        required = {"move_j": "q_rad", "move_l": "T_base_tcp", "set_gripper_width": "width_m"}.get(canonical)
        if required and required not in new["args"] and not (name == "grip" and "width" in new["args"]):
            raise ValueError(f"{selected} requires {required}.")
        retry_safe = session.resolve(name)["retry_safe"]
        if retry_safe:
            # An explicit new observation must not match a completed prefix
            # and accidentally advance directly to the following motion.
            new["step_id"] = "operator-" + update["question"]
        resume = bool(retry_safe and remaining)
        tail = remaining[2:] if planned else remaining if resume else [{"tool": "replan"}]
        steps = [new, *tail]
        keep_quality_check(job, steps, 0, session)
        if selected != "stop_motion" and (update["tool"] or values) and not confirmation:
            consequence = ("The lift will perform its own grasp revalidation." if planned else
                           "The pending step will remain queued." if resume else "The following step will be replan.")
            update.update(decision="confirm", values=values, parameters=report.get("parameters", {}), message=(
                f"Pending {update['tool']} at {update['path']}. Requested {selected} "
                f"{json.dumps({**new['args'], **values}, ensure_ascii=False)}. {consequence} "
                "No action issued. Reply 'confirm execute once' to run the requested operation "
                "or 'confirm settings' to save only."))
            return
        previous = job.get("operator_localization")
        # Keep the receipt matching rules, quality checks and normal step versioning.
        paused = session._plan(job, "Operator selected a different operation.", planner=_OperatorPlan(steps), managed=True)
        if paused or job["position"] != 0 or job["steps"][0]["tool"] != selected:
            raise ValueError(f"The requested {selected} did not produce a new pending step.")
        for key in ("grasp_baselines", "parameter_overrides", "parameter_history", "workcell_policy_revision"):
            if key in staged:
                job[key] = staged[key]
        rebind_parameters(job, update["path"], path_of(job))
        if "feedback_monitor" in staged["task"]:
            job["task"]["feedback_monitor"] = staged["task"]["feedback_monitor"]
        if staged.get("operator_localization"):
            job["operator_localization"] = dict(staged["operator_localization"], path=path_of(job))
        elif resume and previous and previous["path"] == update["path"]:
            # A read-only detour did not change the approved pending operation.
            job["operator_localization"] = dict(previous, path=path_of(dict(job, position=job["position"] + 1)))
        update.update(report, tool=selected, version=job["version"], path=path_of(job))

    def _interpret(self, job, request, tool):
        """R can only suggest fields. The operator must review the exact normalized values."""
        from harness.operator.operator_commands import _arguments
        if not isinstance(self.advisor, ModelPlanner):
            return dict(mode="error", message="Use explicit field=value and units to propose this setting.")
        try:
            context = dict(instruction=request["text"], tool=tool, current=job["steps"][job["position"]:][:1])
            with request_log.attempt(self.session, job, "repair", context, purpose="interpret", model=self.advisor.model):
                result = readonly_reply(self.advisor.model, english_prompt(
                    "Translate the user's proposed settings for the pending tool to JSON {values:{field:value}}. "
                    "Use explicit quantities and units only. No steps, execution, approval, scope or inference. "
                    "If underspecified, conditional or negated, return empty values."), context)
            if not isinstance(result, dict) or set(result) != {"values"} or not result["values"]:
                raise ValueError("No unambiguous parameter proposal.")
            values = _arguments(json.dumps(result["values"], allow_nan=False))
            return dict(mode="edit", values=values, interpreted=True)
        except BudgetSpent:
            job["pending_operator_request"] = deepcopy(request)
            raise
        except Exception as exc:
            return dict(mode="error", message=f"Specify field=value and units. {str(exc)[:160]}")

    def _operator(self, original, request):
        """Use the checkpointed cursor, preserving all nested receipt paths."""
        from harness.operator.operator_parameters import apply_lift_review, apply_parameters
        from harness.planner.exploration import digest
        from harness.operator.operator_limits import is_budget, apply_limits
        from harness.operator.parameter_policy import commit_workcell
        from harness.grasp.grasp_recovery import pending_close

        original.pop("advice", None)
        position = original["position"]
        if request["mode"] == "interpret":
            current = original["steps"][position:position+1]
            request.update(self._interpret(original, request, current[0]["tool"] if current else None))
        job = deepcopy(original)
        job["_operator_preview"] = True
        step = job["steps"][position] if position < len(job["steps"]) else None
        path = path_of(job)
        tool = step["tool"] if step else None
        mode, values = request["mode"], request.get("values", {})
        scope = request.get("scope", "auto")
        selected = request.get("tool", tool)
        previous = job.get("operator_update", {})
        if mode == "revoke_holding":
            return holding_reports.revoke(self, original, request)
        if mode == "report_holding" or (mode == "confirm" and previous.get("decision") == "holding_conflict"):
            return holding_reports.operator_report(self, original, request)
        if mode == "explain":
            if previous.get("decision") in ("confirm", "holding_conflict"):
                return self.session._finish(original, "WAITING_INPUT", previous["message"], operator_reply=True)
            mode = "error"
            request["message"] = "There is no pending conflict. Specify the requested setting."
        completed_trial = tool == "probe_lift" and has_lift_receipt(self.log.db, job["id"], path)
        nested_path = holding_reports.pending_path(job) if not completed_trial else None
        if request.get("review_lift") and not (completed_trial or nested_path):
            mode = "error"
            request["message"] = "Recheck requires a pending completed lift. No lift will be started."
        binding = digest([self.log.latest_action(job["cell"]), job.get("parameter_overrides", []),
                          job.get("workcell_policy_revision"), job.get("task", {}).get("feedback_monitor"),
                          job["steps"][position:position + 2], job.get("fact_versions", {}),
                          {arm: state.get("action_id") for arm, state in job.get("grasp_baselines", {}).items()}])
        # "Confirm" refers to the requested settings, never to an unnoticed fallback.
        same_step = (previous.get("version") == job["version"] and previous.get("path") == path
                     and previous.get("tool") == tool)
        if ((completed_trial or nested_path) and request.get("review_lift") and previous.get("decision") == "confirm"
                and same_step and previous.get("reply_to") == request["question"]):
            # A recheck label must neither approve nor discard a pending proposal.
            return self.session._finish(original, "WAITING_INPUT", (
                "Resolve the pending proposal first. Reply 'confirm settings' to save it or "
                "'discard changes' to keep the current settings. No action issued."), operator_reply=True)
        confirmation = None
        omission = None
        if mode in ("skip", "confirm_skip"):
            omission = operator_checks.offer(self.session, job)
            shown = job.get("skip_offer", {})
            proposed = previous.get("omission") if (previous.get("decision") == "confirm" and
                        previous.get("reply_to") == request["question"] and same_step and previous.get("binding") == binding) else None
            if not omission:
                failure = job.get("failure", {})
                detail = recovery_review.describe_failure(failure.get("error", ""), failure.get("observation"))
                mode = "error"
                request["message"] = (f"No redundant standalone check at {path} ({tool}). {detail} "
                                      "A retry retains built-in checks.")
            elif request.get("check") and request["check"] != tool:
                mode = "error"
                request["message"] = f"Requested {request['check']}, but the pending step is {tool} at {path}."
            elif mode == "confirm_skip" and (
                    shown == dict(omission, question=request["question"]) or proposed == omission):
                selected = omission["next_tool"]
                mode = "omit_once"
            else:
                mode = "propose_skip"
                selected = omission["next_tool"]
        if (previous.get("decision") == "confirm" and mode in ("save", "confirm", "once", "execute")
                and (not values or values == previous.get("values"))
                and ("scope" not in request or scope == previous.get("scope"))
                and ("tool" not in request or selected == previous["selected"])):
            if same_step and previous.get("binding") == binding and previous.get("reply_to") == request["question"]:
                confirmation = previous
                omission = previous.get("omission")
                selected = previous["selected"]
                values = previous.get("values", {})
                scope = previous.get("scope", "auto")
                if omission and mode == "save":
                    return self.session._finish(original, "WAITING_INPUT",
                        "A skip is not a setting. Reply 'confirm skip' or 'discard changes'.", operator_reply=True)
                if mode == "confirm":
                    mode = previous["mode"]
                elif mode == "save":
                    mode = "edit"
                elif mode == "execute" and previous["mode"] == "once":
                    mode = "once"
            else:
                mode = "error"
                request["message"] = "The pending proposal changed. Specify the settings again."
        if mode in ("save", "confirm"):
            mode = "error"
            request["message"] = "There is no pending proposal to confirm."
        if (same_step and mode in ("execute", "once") and not values and "tool" not in request
                and not request.get("review_lift")
                and previous.get("decision") == "not_applied" and previous.get("mode") != "error" and previous.get("mode") != "report_holding"):
            selected = previous["selected"]
            values = previous["requested"]
            scope = previous.get("scope", "auto")
            if not values and selected == tool:
                mode = "error"
                request["message"] = "Please correct the previous settings before confirming."
        if mode == "omit_once":
            mode = "once"
        request["mode"] = mode
        update = dict(tool=tool, path=path, question=request["question"], version=request["version"], mode=mode,
                      requested=values, decision=mode, selected=selected, binding=binding, scope=scope)
        if selected and (request.get("tool") == selected or confirmation and confirmation.get("named_tool") == selected):
            update["named_tool"] = selected
        try:
            if mode == "error":
                raise ValueError(request["message"])
            if mode == "discard":
                update["message"] = "Proposal discarded. The pending step is unchanged. No action issued."
            elif mode == "propose_skip":
                update.update(decision="confirm", mode="once", omission=omission,
                              message=operator_checks.describe(omission))
            elif omission:
                if operator_checks.offer(self.session, job) != omission:
                    raise ValueError("The check or its replacement has changed. Review the current step.")
                operator_checks.omit(job, omission)
                update.update(omitted=omission, version=job["version"], tool=selected, path=path_of(job),
                              message=f"Omitted standalone {tool} at {path}. No result was inferred.")
            elif is_budget(values):
                if selected != tool or mode != "edit":
                    raise ValueError("Submit budget changes separately. Use confirm settings to save.")
                update.update(apply_limits(job, values, scope, confirmation))
            elif selected != tool:
                self._select_operation(job, update, selected, confirmation)
            elif not step or tool == "replan":
                if tool == "replan" and mode == "execute" and not values:
                    return None
                raise ValueError("No pending tool step. Give the planner a specific next instruction.")
            elif confirmation and "review_criteria" in confirmation and not (completed_trial or nested_path):
                raise ValueError("The completed lift for this recheck is no longer available.")
            elif nested_path and request.get("review_lift") and mode == "once":
                update["review_child"] = holding_reports.child_binding(self.session, job)
            elif values and (completed_trial or nested_path):
                review_step = step
                if nested_path:
                    bound = holding_reports.child_binding(self.session, job)
                    review_step = dict(tool="probe_lift", args=dict(arm=bound["arm"], target=bound["target"]))
                update.update(apply_lift_review(self.session, job, review_step, nested_path or path,
                                                values, confirmation=confirmation, scope=scope))
                if nested_path and update["decision"] in ("execute", "once"):
                    # Running the outer skill here could also transport or release.
                    update["review_child"] = bound
                    request["mode"] = update["decision"] = "once"
            elif values and has_dispatch(job, self.log.actions(job["id"])):
                close = pending_close(self.session, job)
                if not close:
                    raise ValueError("An existing action receipt is bound to this step. Its parameters cannot be edited.")
                review_step = dict(tool="probe_grasp", args=dict(arm=close["arm"], target=close["target"]))
                update.update(apply_parameters(self.session, job, review_step, close["path"], values,
                    review=True, confirmation=confirmation, scope=scope, recheck_close=True))
                if close["path"] != path and update["decision"] in ("once", "execute"):
                    update["review_child"] = close
                    request["mode"] = update["decision"] = "once"
            elif values:
                update.update(apply_parameters(self.session, job, step, path, values,
                                               review=True, confirmation=confirmation, scope=scope))
            if request.get("interpreted") and update["decision"] != "confirm":
                update.update(decision="confirm", values=values, message=(
                    f"Proposed settings {values}. Review before replying 'confirm settings'. No action issued."))
            if update["decision"] == "edit":
                update["message"] += " Settings saved. No action issued."
            elif update["decision"] in ("execute", "once"):
                if update.get("review_child"):
                    kind = "close" if update["review_child"].get("phase") == "close" else "lift"
                    update["message"] = f"Rechecking the completed {kind} only. The parent operation remains pending."
                elif completed_trial and selected == tool:
                    detail = update.get("message", f"Rechecking the existing grasp at {path}.")
                    update["message"] = f"{detail} The completed lift will not be repeated."
                else:
                    update["message"] = f"Operator selected {selected} at {update['path']}. " + update.get("message", "")
            if update["decision"] in ("execute", "once", "edit"):
                if scope == "workcell" and values:
                    if not confirmation:
                        raise ValueError("A workcell edit requires a confirmed proposal.")
                    commit_workcell(self.session, job)
                if update.get("parameters") and job.get("fact_nodes"):
                    from harness.runtime.fact_store import FactStore
                    stale = FactStore(self.session, job).invalidate_settings(update["parameters"])
                    if stale:
                        update["invalidated"] = stale
                job.pop("_operator_preview")
                original.clear()
                original.update(job)
        except (ValueError, LookupError, TypeError, OSError) as exc:
            update.update(decision="not_applied", message=f"{exc} No action issued.")
        job = original
        job["operator_update"] = update
        self.log.event(job["id"], "operator_command", **update)
        if update["decision"] in ("edit", "not_applied", "confirm", "discard"):
            return self.session._finish(job, "WAITING_INPUT", update["message"], operator_reply=True)
        return None

    def _cycle(self, job, resumed):
        session = self.session
        advice = job.get("advice", "")
        if resumed and not advice and job.get("question") and job["status"] == "WAITING_INPUT":
            # Reattach to a budgeted question. Re-running the failed step on
            # reconnect could issue another request before the operator answers.
            return session._result(job)
        if resumed and not self.log.outstanding(job["cell"], job["id"]):
            from harness.runtime.fact_store import begin_run
            begin_run(session, job)
        if resumed and not advice and job["status"] == "RECOVERING":
            # A crash may separate the durable handoff from arbitration. The old
            # cursor is still intact and cannot stand in for a recovery decision.
            return self._recover(job, session._result(job))
        if advice.startswith("/extend"):
            continuation = job.pop("pending_extension", None)
            if not continuation:
                # Old checkpoints can contain uncommitted commands. Never treat
                # unvalidated suffixes as suggestions or issue a stale action.
                job.pop("advice", None)
                job.update(status="WAITING_INPUT", budget_notice="No extension receipt. Specify the limits again.")
                session._checkpoint(job)
                return session._result(job)
            job.pop("budget_notice", None)
            job.pop("human_budget_blocked", None)
            job.pop("budget_wait", None)
            original = job.pop("deferred_question", None)
            if continuation == "restore":
                job.pop("exhausted", None)
                return session._finish(job, "WAITING_INPUT", original)
            job.pop("clarification", None)
            job.pop("question_from", None)
            job["reason"] = "Budget updated. Resume the pending work within the existing operator scope."
        elif job.get("human_budget_blocked"):
            if job.get("operator_request"):
                response = self._operator(job, job.pop("operator_request"))
                if job["operator_update"]["decision"] != "edit" or limits(job)["human"] <= job.get("human", 0):
                    return response
                job.pop("human_budget_blocked")
                return session._finish(job, "WAITING_INPUT", job.pop("deferred_question"))
            if job["status"] != "WAITING_INPUT":
                job.update(status="WAITING_INPUT", reason="human budget exhausted. Use /extend to increase it.")
                session._checkpoint(job)
            return session._result(job)
        if job.get("final_acceptance") and advice:
            from harness.validation import acceptance
            result = acceptance.reply(session, job, self.advisor)
            if result is not None:
                return self._recover(job, result)
        reply_to = job.pop("question", None)
        if advice:
            job.pop("clarification_context", None)
            if advice != "/extend":
                recovery.clear_request(job)
        operator = None
        if advice and not advice.startswith("/extend") and not job.get("operator_request"):
            # A specific intervention may reopen this incident, not every stage
            # or unrelated deterministic computation in the job.
            failure = job.get("failure", {})
            job.pop("pending_revision", None)
            if failure and advice == "/retry":
                # A direct retry authorizes one new computation, not a fresh set of automatic retries.
                failure.pop("provider_unavailable", None)
                key = failure.get("origin", {}).get("calculation_key")
                job.get("failed_computations", {}).pop(key, None)
            if failure and advice != "/retry":
                used, _ = repair_state(job, session.catalog)
                # Repeating an answer cannot replenish this incident indefinitely.
                fingerprint = " ".join(advice.casefold().split())
                incident = job["recovery_incidents"].get(failure.get("incident_id"), {})
                seen = incident.setdefault("interventions", [])
                if fingerprint not in seen:
                    seen.append(fingerprint)
                    used.update(local=0, model=0)
                    failure.pop("provider_unavailable", None)
                    incident.pop("rejected_inputs", None)
                    key = failure.get("origin", {}).get("calculation_key")
                    job.get("failed_computations", {}).pop(key, None)
        request = job.pop("operator_request", None)
        if advice == "/extend" and job.get("pending_operator_request"):
            request = job.pop("pending_operator_request")
            advice = job["advice"] = request["text"]
        if request or (advice and not advice.startswith("/extend")):
            job.pop("operator_scope", None)
        if not request and advice and job.get("operator_update", {}).get("decision") == "confirm":
            # A different reply supersedes the proposal. Never let a later
            # confirmation or planner turn inherit its unapproved settings.
            job.pop("operator_update")
        if request and advice:
            response = self._operator(job, request)
            if response is not None:
                return response
            job.pop("pending_revision", None)
            key = job.get("failure", {}).get("origin", {}).get("calculation_key")
            job.get("failed_computations", {}).pop(key, None)
            if job["position"] < len(job["steps"]) and job["steps"][job["position"]]["tool"] != "replan":
                job["operator_scope"] = dict(mode=request["mode"], path=path_of(job), version=job["version"],
                                             question=request["question"])
                if request.get("review_lift") and request["mode"] == "execute":
                    job["operator_scope"]["continue_after_review"] = True
                named = job.get("operator_update", {}).get("named_tool")
                if named and request["mode"] == "once":
                    job["operator_scope"]["named_tool"] = named
                child = job.get("operator_update", {}).get("review_child")
                if child:
                    job["operator_scope"]["review_child"] = child
        elif advice.startswith("/steps "):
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
        elif advice == "/extend":
            job.pop("advice", None)
            pending = job.pop("pending_advice", "")
            if pending:
                job["advice"] = pending
        job.pop("skip_offer", None)
        pending = holding_reports.pending_report(session, job)
        if pending and not request and advice and not advice.startswith("/extend"):
            # Advice can steer a stationary observation plan, but must not
            # replace the failed cursor and its completed action receipts.
            pending["observation_request"] = reply_to
            if advice != "/retry":
                pending.get("observation_recovery", {}).pop("used", None)
            return self._recover_report(job, pending, steps=operator.steps if operator else None)
        # E applies the accepted constraints before consulting R. Do not allow
        # a reply or a budget change to replace an unresolved action.
        if reply_to and advice and not advice.startswith("/"):
            from harness.operator.directives import active_policy
            from harness.planner.advice import reconcile_advice
            reconcile_advice(job, self.log.actions(job["id"]), session=session)
            self.log.event(job["id"], "operator_applied", question=reply_to,
                           policy=active_policy(session.catalog, job), cursor=path_of(job))
            session._checkpoint(job)
        revision = (operator or self.advisor) if job.get("advice") else None
        pending_review = job.get("pending_revision") and advice.startswith("/extend") and self._review_only(job)
        if job.get("pending_revision") and advice.startswith("/extend") and not pending_review:
            if self.advisor is None:
                return session._finish(job, "WAITING_INPUT", "The pending revision requires an advisor or /steps.")
            if not reserve_revision(job, session.catalog):
                return session._finish(job, "WAITING_INPUT", "The pending repair needs operator guidance.")
            self._note(job, "model_revision")
            revision = self.advisor
        if revision is None:
            job.pop("advice", None)
        self.repairing = bool(revision and job.get("failure"))
        if pending_review:
            # The previous request ran out of budget after diagnosis. Resume at
            # the review itself, not by executing the failed step once more.
            result = session._finish(job, "RECOVERING", job["failure"]["error"])
        else:
            result = session._drive(job, resumed=resumed, supervisor=self, revision=revision,
                                    operator_mode=self._mode(job))
        return self._recover(job, result)

    def _observation_stop(self, job, reason=None):
        """Control signals and action reconciliation preempt observation and replanning."""
        session = self.session
        signal = self.log.load(job["id"])["signal"]
        if signal:
            return session._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
        if self.log.motion_lock(job["cell"]):
            return session._finish(job, "SAFETY_HOLD", "Observation interrupted by a motion lock.")
        if self.log.outstanding(job["cell"]):
            return session._finish(job, "RECONCILE", "Observation interrupted by an unresolved action.")
        if reason:
            return session._finish(job, "WAITING_INPUT", reason)

    def _siblings(self, job):
        from harness.resilience.independent import collect_siblings
        interrupted = collect_siblings(self, job)
        return self._observation_stop(job, interrupted)

    def _recover_report(self, job, decision, *, steps=None, operator_reply=False, only_report=False):
        """Finish an evidence-only detour after E and R, without asking for the same decision again."""
        session = self.session
        question = job.get("operator_scope", {}).get("question")
        if question and question != decision.get("observation_request"):
            decision["observation_request"] = question
            decision.get("observation_recovery", {}).pop("used", None)
        message = holding_reports.recover(self, job, decision, steps=steps, only_report=only_report)
        if stopped := self._observation_stop(job):
            return stopped
        state = decision.get("observation_recovery", {})
        if state.get("status") == "budget":
            message = state["blocker"]
            self.log.event(job["id"], "budget_exhausted", key=job["exhausted"], reason=message)
        elif state.get("status") == "interrupted" or not holding_reports.active_report(session, job):
            message = "The physical state changed during observation. Check the current workcell state."
        elif job.get("operator_update", {}).get("decision") == "reported_held":
            job["operator_update"]["message"] = message
        # A requested report is the answer to a command. Exhausting a subsequent
        # execution attempt is a new request for assistance, once per incident.
        response = (operator_reply or only_report or decision["source"] == "model"
                    or job.get("operator_update", {}).get("decision") == "reported_held" and bool(self._mode(job)))
        return self._wait_input(job, message, step_completed=response or state.get("status") == "budget",
                                operator_reply=operator_reply or bool(self._mode(job)))

    def _wait_input(self, job, reason, **options):
        """Only a newly committed question belongs in the human recovery ledger."""
        before = job.get("human", 0)
        result = self.session._finish(job, "WAITING_INPUT", reason, **options)
        if job.get("human", 0) > before:
            self._note(job, "human")
        return result

    def _clarification(self, job):
        """Arbitrate before converting a suggestion into an operator question."""
        from harness.validation.completion import requires_action
        session = self.session
        question = job["clarification"]
        context = job.pop("clarification_context", {})
        blocker = context.get("blocker") or {}
        source = job.get("question_from", "model")
        answer = job.get("answered_question") or {}
        answered = source == "model" and decisions.answered(job, question, self.log.latest_action(job["cell"]))
        failure = job.get("failure") or {}
        quota = budget_blockers(job) if is_budget_question(job, question) else ()
        if not quota and blocker.get("kind") == "budget" and blocker.get("scope") != "future":
            # R can name a resource, but the journal must independently confirm it.
            quota = tuple(k for k in exhausted_limits(job) if k in blocker.get("missing", ()))
        job.pop("question_from", None)
        snapshot = dict(source=source, answered=answered, revised=answer.get("revised"), quota=quota,
                        restricted=bool(self._review_only(job) or getattr(session, "observation_only", False)
                                        or holding_reports.pending_report(session, job)),
                        blocker=blocker, unchanged=context.get("unchanged") and requires_action(job),
                        pending_images=bool(session.pending_images.get(job["id"])),
                        stale=failure.get("root_category", failure.get("category")) in
                              ("stale_reference", "missing_dependency"),
                        viewpoint=bool(job.get("viewpoint_request")),
                        stalled=failure.get("stalled_observation") or failure.get("view_recoverable"),
                        path_failure=bool(failure.get("path_failure")))
        verdict = decisions.adjudicate(snapshot)
        self.log.event(job["id"], "clarification_checked", source=source, answered=answered,
                       incident_id=failure.get("incident_id"), **verdict)
        recovery.defer(session, job, [blocker, *context.get("deferred", ())])
        if verdict["action"] == "ask":
            return
        if verdict["action"] == "suppress":
            self.log.event(job["id"], "clarification_suppressed", original=answer["id"])
            return self._wait_input(job, "The reply is recorded. R supplied no new executable step. "
                                    "The current operation remains pending.", step_completed=True, notify=False)
        if verdict["action"] == "budget":
            job["exhausted"] = quota[0]
            if failure and source == "model":
                job["pending_revision"] = True
            return self._wait_input(job, question)

        # A clarification does not invalidate an earlier receipt or a failed
        # quality condition. Reserve the same incident for the targeted repair.
        if not failure:
            from harness.planner.exploration import digest
            key = digest(["clarification", job.get("phase"), self.log.latest_action(job["cell"]),
                          job["position"], verdict["reason"]])
            failure = job["failure"] = dict(incident_id=key, owner=["clarification", key],
                                             recovery_stage="planning", category="clarification",
                                             error="Unresolved planning decision", origin=dict(source=source))
        if answered:
            answer["revised"] = True
        job["recovery_request"] = decisions.correction(verdict["reason"], blocker, failure)
        job["repair_question"] = job.pop("clarification")
        job["reason"] = job["recovery_request"]["instruction"]
        self.log.event(job["id"], "directed_repair", request=job["recovery_request"],
                       incident_id=failure["incident_id"])
        return False

    def _recover(self, job, result):
        """Drive the same bounded recovery policy for blocking and nonblocking callers."""
        session = self.session
        capped = False
        while result.status == "RECOVERING":
            if stopped := self._observation_stop(job):
                return stopped
            job.pop("planning", None)
            if job.get("clarification"):
                decision = self._clarification(job)
                if decision is None:
                    break
                if decision:
                    return decision
            preserved = any(code in result.reason for code in ("holding_preserved:", "holding_already_confirmed:"))
            if preserved and not (holding_reports.pending_report(session, job)
                                  or holding_reports.accepted_report(session, job)):
                self.log.event(job["id"], "recovery_blocked", reason="holding_decision_unavailable")
                break
            used, caps = repair_state(job, session.catalog)
            if sum(used.values()) >= caps["total"]:
                capped = True
                self.log.event(job["id"], "recovery_blocked", reason="incident_budget", used=used, limits=caps)
                break
            failure = job.get("failure", {})
            if failure.get("request_failed"):
                if not used["local"] and recovery.can_repair(used, caps, "local") and caps["total"] > 1:
                    self._diagnose(job, used)
                if (failure.get("diagnostic", {}).get("category") == "transient"
                        and not failure.get("provider_unavailable") and not used["model"]):
                    # Retries remain visible in the normal request ledger. Never apply
                    # a network backoff to deterministic validation or safety failures.
                    time.sleep(.25)
                    if signal := self.log.load(job["id"])["signal"]:
                        return session._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
                if failure.get("provider_unavailable"):
                    self.log.event(job["id"], "recovery_blocked", reason=failure["provider_unavailable"],
                                   stage="model", diagnostic=failure.get("diagnostic", {}))
                    break
            pending = holding_reports.pending_report(session, job)
            review_only = bool(pending) or self._review_only(job)
            controller = failure.get("category") == "controller_not_reached"
            retryable = not (controller or preserved or failure.get("request_failed")
                             or job.get("recovery_request")) and self._retryable(job)
            if controller:
                ready = self._controller_ready(job, used, caps)
                signal = self.log.load(job["id"])["signal"]
                if signal:
                    return session._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
                if self.log.motion_lock(job["cell"]):
                    return session._finish(job, "SAFETY_HOLD", result.reason)
                if self.log.outstanding(job["cell"]):
                    return session._finish(job, "RECONCILE", result.reason)
                if ready:
                    result = self._retry(job)
                    continue
            elif (recovery.can_repair(used, caps, "local") and retryable
                  and not recovery.reserve_for_model(job, used, caps, self.advisor is not None)):
                used["local"] += 1
                self._note(job, "local_refresh")
                result = self._retry(job, observe=review_only and not self._mode(job))
                continue
            try:
                alternate = (recovery.view_request(session, job) or {}).get("automatic")
                if ((not failure.get("request_failed") or failure.get("contract_error"))
                        and (not review_only or alternate)
                        and (stopped := self._siblings(job))):
                    return stopped
                if ((review_only or preserved) and not used["local"]
                        and recovery.can_repair(used, caps, "local")):
                    self._diagnose(job, used)
                if not used["local"] and not failure.get("local_diagnosis"):
                    self.log.event(job["id"], "local_diagnosis", reason=failure.get("strategy_hint", result.reason),
                                   stage=failure.get("recovery_stage"), incident_id=failure.get("incident_id"))
                if self.advisor is None or not reserve_revision(job, session.catalog, review_only=review_only):
                    capped = self.advisor is not None and not recovery.can_repair(used, caps, "model")
                    block = ("advisor_unavailable" if self.advisor is None else
                             "incident_budget" if capped else "no_new_attempt")
                    self.log.event(job["id"], "recovery_blocked", stage="model", reason=block,
                                   used=used, limits=caps)
                    break
            except BudgetSpent as exc:
                job["exhausted"] = exc.key
                self.log.event(job["id"], "budget_exhausted", key=exc.key, reason=str(exc))
                return session._finish(job, "WAITING_INPUT", str(exc), operator_reply=bool(self._mode(job)),
                                       step_completed=bool(pending))
            self._note(job, "model_revision")
            self.repairing = True
            if review_only:
                path = path_of(job)
                # A transient sensor outage produced no usable observation.
                # R may authorize one fresh sample, never a repeated computation
                # or a write. This also applies after restoring a quota pause.
                fresh_read = (failure.get("read_key") and not failure.get("deterministic")
                              and failure.get("category") in ("OSError", "TimeoutError", "ConnectionError"))
                report = recovery_review.review(session, self.advisor, job, retryable or bool(fresh_read))
                if not pending and report.get("visual_grasp") == "held":
                    bound = holding_reports.trial(session, job)
                    state = job.get("grasp_baselines", {}).get(bound["arm"], {}) if bound else {}
                    if (bound and not state.get("invalid_gaps") and not state.get("lift")
                            and bound["action_id"] == report.get("action_id")):
                        steps = report.pop("observation_steps", [])
                        decision = holding_reports.accept(self, job, bound, "model", frame_id=report["frame_id"])
                        report.update(retry_observation=False)
                        if holding_reports.accepted_report(session, job):
                            report["advice"] = decision["message"]
                            result = self._retry(job, observe=True)
                            continue
                        return self._recover_report(job, decision, steps=steps, only_report=self._mode(job) == "once")
                if pending and self._mode(job) != "once" and report.get("observation_steps"):
                    return self._recover_report(job, pending, steps=report["observation_steps"])
                if not report["retry_observation"]:
                    break
                result = self._retry(job, observe=True)
                if result.status == "RECOVERING" and path_of(job) == path:
                    job["failure"]["review"] = report
                    break
                continue
            if failure.get("request_failed") and failure.get("origin", {}).get("review_only"):
                # Re-enter the read-only final review, never a motion-capable replanning call.
                result = session._drive(job, supervisor=self)
            else:
                result = session._drive(job, resumed=True, supervisor=self, revision=self.advisor)
        if result.status != "RECOVERING":
            return result
        pending = holding_reports.pending_report(session, job)
        if pending and self._mode(job) != "once":
            return self._recover_report(job, pending)
        reason = result.reason
        if job.get("repair_question"):
            job["clarification"] = job.pop("repair_question")
            reason = job["clarification"]
        cause = job.get("failure", {}).get("error")
        if cause and not reason.startswith(cause):
            reason = f"{cause}. {reason}"
        failure = job.get("failure", {})
        if capped:
            stage = failure.get("recovery_stage") or stage_of(job, session.catalog)
            reason += (f" Recovery stopped at the {stage} retry ceiling "
                       f"(total {sum(used.values())}/{caps['total']}, "
                       f"local {used['local']}/{caps['local']}, model {used['model']}/{caps['model']}).")
        attempted = failure.get("attempted_reads", [])
        if attempted:
            reads = ", ".join(dict.fromkeys(
                row["tool"] + ("@" + row["camera"] if isinstance(row.get("camera"), str) else "")
                for row in attempted))
            target = failure.get("step", {}).get("target_id")
            reason += f" Tried {reads}." + (f" Unresolved target: {target}." if target else "")
            if holding_reports.accepted_report(session, job):
                reason += " The holding decision stands. Preserve the gripper and completed actions."
        if failure.get("category") == "controller_not_reached":
            arm = failure["origin"].get("device", "affected")
            reason += (f" Check {arm} controller readiness and any outstanding motion at the workcell. "
                       "No automatic controller reset or pose change. Enter /retry after resolving the condition.")
        elif failure.get("deterministic") and self.advisor is None:
            reason += " Prevented repeated_failure with identical inputs. Change the inputs or method."
        report = failure.get("review", {})
        if report.get("error"):
            reason += f" Review unavailable. {report['error']}"
        elif report.get("advice"):
            reason += f" R review. {report['advice']}"
        if not job["task"].get("verification"):
            reason += " Use /verify with a JSON object to add acceptance criteria."
        return self._wait_input(job, reason, operator_reply=bool(self._mode(job)))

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
            from harness.planner.advice import active_advice, operator_instruction
            context = dict(goal=job["task"]["goal"], action_id=receipt.action_id,
                           operator_instruction=operator_instruction(job), human_advice=active_advice(job),
                           reference_outline=job.get("reference_outline", []), feedback=receipt.details["feedback"])
            with request_log.attempt(self.session, job, "diagnosis", context, model=self.advisor.model):
                seen.append(receipt.action_id)
                self.session._checkpoint(job)
                result = readonly_reply(self.advisor.model,
                    english_prompt("Diagnose the pending action only. Return a JSON object with field advice "
                                   "describing what to check at the workcell. Do not declare the target reached, "
                                   "resend a command, clear errors or issue actions."), context)
            text = str(result["advice"])
            self.log.event(job["id"], "feedback_advice", action_id=receipt.action_id, advice=text)
            job["feedback_advice"] = text
            self.session._checkpoint(job)
            return text
        except BudgetSpent as exc:
            # The outstanding receipt still owns the cursor. Do not turn a
            # diagnosis limit into permission to leave reconciliation.
            self.log.event(job["id"], "budget_exhausted", key=exc.key, reason=str(exc), purpose="diagnosis")
            return str(exc)
        except Exception as exc:
            self.log.event(job["id"], "feedback_advice_error", error=str(exc))
            return ""

    def _wait_for_reply(self, result):
        job_id = result.job_id
        reconcile = result.status == "RECONCILE"
        hold = result.status == "SAFETY_HOLD"
        advice = ""
        if reconcile:
            from harness.motion.action_feedback import refresh_pending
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
                      f"Enter /extend human=2 or use another terminal to run advise {job_id} {result.version} "
                      f"{result.question_id} /extend" if blocked else
                      f"Enter guidance, execute once, /retry, /steps, /extend 20, /extend calls=100 requests=20 or /verify, or use another terminal to run advise {job_id} "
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
                matched = self.log.advise(job_id, result.version, result.question_id, line)
                if line.strip().startswith("/extend") and self.console:
                    detail = self.log.load(job_id).get("budget_notice") if matched else None
                    print(detail or "Extension declined. Check the question, limits and positive increments.",
                          file=sys.stderr, flush=True)

    def start(self, job, resumed=False):
        try:
            while True:
                try:
                    result = self._cycle(job, resumed)
                except StaleCheckpoint:
                    raise
                except BudgetSpent as exc:
                    job["exhausted"] = exc.key
                    self.log.event(job["id"], "budget_exhausted", key=exc.key, reason=str(exc))
                    result = self.session._finish(job, "WAITING_INPUT", str(exc))
                except Exception as exc:
                    # Recover at most once from a failed recovery handler itself.
                    # Never replace a dispatched action or discard accepted instructions.
                    stopped = self._observation_stop(job)
                    if stopped:
                        result = stopped
                    else:
                        pending = self.session._exception(job, exc, self)
                        try:
                            result = self._recover(job, pending)
                        except StaleCheckpoint:
                            raise
                        except Exception as nested:
                            self.log.event(job["id"], "recovery_blocked", reason=type(nested).__name__)
                            result = self._observation_stop(job) or self.session._finish(
                                job, "WAITING_INPUT", f"Recovery unavailable: {type(nested).__name__}. {pending.reason}")
                if not self.wait or result.status not in ("WAITING_INPUT", "RECONCILE", "SAFETY_HOLD"):
                    return result
                job = self._wait_for_reply(result)
                if job["signal"]:
                    status = "CANCELLED" if job["signal"] == "cancel" else "PAUSED"
                    return self.session._finish(job, status, job["signal"])
                # The next cycle consumes the matching reply and its question together.
                resumed = True
        except KeyboardInterrupt:
            self.log.signal(job["id"], "pause")
            return self.session._finish(self.log.load(job["id"]), "PAUSED", "keyboard interrupt")
