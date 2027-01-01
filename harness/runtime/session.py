"""Platform-neutral R/E loop. Jobs own their plans, world facts and progress."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from uuid import uuid4
from time import monotonic
import os

import numpy as np

from harness.analysis.recommendation import context as suggestions, indexing
from harness.planner.advice import operator_instruction, planner_advice, projected_answer, reconcile_advice
from harness.planner.instruction_summary import summary as instruction_summary
from harness.operator import gripper_scope
from harness.operator.directives import active_policy, conflict, invalidate_conflicts
from harness.registry.catalog import substitute
from harness.runtime.cell import ROOT
from harness.skills.compat_tools import image_upload_allowed
from harness.runtime.execution import Invocation, observation_only
from harness.runtime.batch import BatchReads
from harness.validation import acceptance, completion
from harness.planner import advice as instructions, exploration, phase, planning_context, request_log
from harness.resilience import recovery, decisions
from harness.runtime.fact_store import FactStore, bind_plan, begin_run
from harness.runtime import plan_guard
from harness.runtime.journal import StaleCheckpoint
from harness.planner import probe_contract
from harness.runtime.observations import current
from harness.runtime.journal import ActionInterrupted, Journal, MotionLocked, Unresolved, compact
from harness.planner.planning import ImagePayloadTooLarge, InvalidPlan, JsonModel, LocalPlanner, ModelPlanner
from harness.planner.progress import (BudgetSpent, charge, estimate, limits, reasoning, tool_stage,
                                      is_budget_question, budget_prompt)
from harness.resilience.recovery import common_prefix, has_dispatch, keep_quality_check, path_of, read_options, tool_request
from harness.registry.tools import build_catalog
from harness.validation.verification import TaskResult, gaps_of, proposed_rule, verify


_NEXT_BATCH = object()


@dataclass
class TaskRequest:
    goal: str
    verification: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    required_effects: list = field(default_factory=list)
    args: dict = field(default_factory=dict)
    advice: dict = field(default_factory=dict)
    budget: dict = field(default_factory=dict)
    scene: str = ""
    probes: list = field(default_factory=list)
    feedback_monitor: dict = field(default_factory=dict)
    constraints: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    provider_inputs: dict = field(default_factory=dict)
    completion_criteria: list = field(default_factory=list)
    intent: str = ""
    search_vocabulary: dict = field(default_factory=dict)
    task_family: str = ""
    object_class: str = ""


class ToolSession:
    def __init__(self, cell, *, journal=None, planner=None, catalog=None,
                 on_pause=None, verifiers=None, library=None, review_model=None, planner_mode=None,
                 experience_mode=None):
        self.cell = cell
        self.log = journal or Journal()
        self.planner = planner or LocalPlanner()
        self.catalog = catalog or build_catalog()
        self.on_pause = on_pause
        self.planner_mode = planner_mode
        self.review_model = review_model
        if review_model is None and isinstance(planner, ModelPlanner) and type(planner.model) is JsonModel:
            self.review_model = planner.model
        self.verifiers = verifiers or {}
        self.library = library or ROOT / "runs" / "library"
        self._fact_cache = {}
        self._latest_exposures = {}
        self.pending_images = {}
        self.recovery_frames = {}
        self.search_failures = {}
        self.retry_frames = {}
        self.region_proposals = {}
        self.memory = {}
        self.active_job_id = None
        self._resume_planning = set()
        self._active_run_epochs = {}
        mode = experience_mode or os.environ.get("HARNESS_EXPERIENCE", "shadow")
        self.experience_mode = mode if mode in ("off", "shadow", "risks", "recommend") else "shadow"

    def create_skill(self, **definition):
        return self.catalog.skill({"version": "1.0.0", **definition})

    def search(self, query="", *, resolve=False, category=None):
        describe = self.resolve if resolve else self.catalog.describe
        return [describe(s.name) for s in self.catalog.search(query, category=category)]

    def resolve(self, name):
        return self.catalog.resolve(name, self.cell.inventory, backend=self.cell.backend)

    def _create(self, task):
        self.memory.clear()
        self.last_action_id = self.log.latest_action(self.cell.id) or ""
        job = dict(id=uuid4().hex, cell=self.cell.id, task=compact(task),
                   execution_profile=self.cell.execution_profile(),
                   camera_ids=self.cell.inventory.candidates("camera"),
                   camera_hosts={c: self.cell.inventory.devices[c].get("mounted_on")
                                 for c in self.cell.inventory.candidates("camera")},
                   planner_mode=self.planner_mode, status="RUNNING", version=0, steps=[], outline=[], position=0,
                   facts={}, sources={}, evidence={}, captures=0, replans=0,
                   definitions=deepcopy(self.catalog.definitions),
                   manifest={s.name: s.version for s in self.catalog.search()})
        # Only new jobs split their explicit total. Resuming never reallocates requests.
        budget = job["task"].get("budget", {})
        reserve = budget.get("review_requests", 0)
        if type(reserve) is not int or reserve not in (0, 1):
            raise ValueError("review_requests must be 0 or 1")
        cap = budget.get("requests")
        if reserve and cap is not None:
            reserve = min(cap, reserve)
            job["limits"] = {"requests": cap - reserve}
        job["review_reserved"] = reserve
        if job["task"].get("intent") not in (None, "", "observe", "action", "transfer", "assembly"):
            raise ValueError("Unknown task intent")
        job["search_vocabulary"] = {**self.cell.config.get("search_vocabulary", {}),
                                    **job["task"].get("search_vocabulary", {})}
        if job["task"].get("completion_criteria"):
            completion.set_criteria(job, job["task"]["completion_criteria"])
        from harness.operator.parameter_policy import load_workcell
        load_workcell(self, job)
        self.log.create(job)
        self._active_run_epochs[job["id"]] = job["run_epoch"]
        self.active_job_id = job["id"]
        self.log.event(job["id"], "start", goal=job["task"]["goal"], cell=self.cell.id,
                       devices=list(self.cell.inventory.devices), calibration=self.cell.revision)
        return job

    def _diagnose_read(self, job, step, error, value, *, direct=False):
        """Record local evidence for a one-shot caller without changing the returned value."""
        try:
            failure = job.get("failure") or recovery.make_failure(
                job, self.catalog, step, error, value, preview=True)
            origin = dict(failure.get("origin", {}))
            if direct and not job.get("failure_origin"):
                origin["path"] = "direct"
            self.log.event(job["id"], "local_diagnosis", error=error, origin=origin,
                           reason=failure.get("strategy_hint"), stage=failure.get("recovery_stage"),
                           receipts={row["path"]: row["state"] for row in self.log.actions(job["id"])})
        except Exception as exc:
            # Diagnostic metadata must never replace the underlying tool error.
            self.log.event(job["id"], "diagnostic_error", detail=str(exc)[:200])

    def call_tool(self, name, /, **args):
        """Interactive, single invocation. Return raw arrays or receipt, no task verdict."""
        job = self._create({"goal": name})
        try:
            value = Invocation(self, job, "direct").invoke(name, args)
        except ActionInterrupted as exc:
            self._finish(job, "WAITING_INPUT", str(exc))
            raise
        except Unresolved as exc:
            self._finish(job, "RECONCILE", str(exc))
            raise
        except Exception as exc:
            self._diagnose_read(job, dict(tool=name, args=args), str(exc), None, direct=True)
            self._finish(job, "FAILED", str(exc))
            raise
        if isinstance(value, dict) and (value.get("gaps") or value.get("ok") is False):
            self._diagnose_read(job, dict(tool=name, args=args), str(value.get("gaps") or "quality_failed"),
                                value, direct=True)
        self._finish(job, "RETURNED", "single invocation")
        return value

    def run_task(self, request):
        return self._drive(self._create(request))

    def run(self, brief, **options):
        """Sustained task execution. run_task() remains the nonblocking integration API."""
        from harness.resilience.supervision import Supervisor
        task = {"goal": brief} if isinstance(brief, str) else brief
        return Supervisor(self, **options).start(self._create(task))

    def follow(self, job_id, *, wait_for_reply=False, allow_seated_release=None, **options):
        from harness.resilience.supervision import Supervisor
        return self.resume(job_id, supervisor=Supervisor(self, **options), wait_for_reply=wait_for_reply,
                           allow_seated_release=allow_seated_release)

    def check_wait_for_reply(self, job_id):
        return self.log.waiting_question(job_id, self.cell.id, self.cell.execution_profile())

    def resume(self, job_id, *, supervisor=None, wait_for_reply=False, allow_seated_release=None):
        if allow_seated_release is not None and not wait_for_reply:
            raise ValueError("Scope a seated release to the current paused question.")
        if wait_for_reply and not supervisor:
            raise ValueError("Waiting for a reply requires a supervisor.")
        if wait_for_reply:
            job = self.log.reattach(job_id, self.cell.id, self.cell.execution_profile(),
                                    allow_seated_release=allow_seated_release)
        else:
            job = self.log.load(job_id)
        if job["cell"] != self.cell.id:
            raise LookupError(f"job belongs to {job['cell']}")
        self.active_job_id = job_id
        if self.planner_mode is not None:
            job["planner_mode"] = self.planner_mode
        if job["signal"] == "cancel":
            return self._finish(job, "CANCELLED", "cancel")
        if job["status"] in ("SUCCEEDED", "CANCELLED", "RETURNED"):
            return self._result(job)
        # Never snapshot the newly selected backend into an incompatible job.
        if job.get("execution_profile") != self.cell.execution_profile():
            pending = self.log.outstanding(self.cell.id, job_id)
            status = "RECONCILE" if pending else "WAITING_INPUT"
            return self._result(dict(job, status=status, reason=(
                "execution_profile_changed: resume with the original workcell configuration. "
                "For a new binding or legacy checkpoint, reconcile receipts and start a fresh plan.")))
        self.memory.clear()
        self.log.event(job_id, "resume", version=job["version"], prior_status=job["status"])
        self._resume_planning.add(job_id)
        indexing.schedule(self, job)
        self.last_action_id = self.log.latest_action(self.cell.id) or ""
        if "backend_state" in job:
            self.cell.backend.restore(job["backend_state"])
        awaiting_operator = job.get("question") and (
            job.get("operator_update", {}).get("reply_to") == job["question"]
            or job.get("skip_offer", {}).get("question") == job["question"])
        paused_question = (job["status"] == "PAUSED" and job.get("question")
                           and not job.get("advice") and job.get("signal") == "pause")
        if paused_question or (awaiting_operator and job["status"] == "PAUSED" and not job.get("advice")):
            job = self.log.reattach(job_id, self.cell.id, self.cell.execution_profile())
        elif not wait_for_reply:
            self.log.signal(job_id, "")
        # Reopening the integration API is not a reply. Preserve the original
        # token even for older R questions that predate the budget_wait flag.
        pending_question = (job.get("question") and job["status"] == "WAITING_INPUT"
                            and not job.get("advice") and (job.get("budget_wait")
                            or job.get("budget_waiting_for") or job.get("clarification") or job.get("phase_boundary")
                            or job.get("exhausted") or is_budget_question(job, job.get("reason"))))
        if (paused_question or pending_question) and supervisor is None:
            return self._result(job)
        if (job["status"] == "RECOVERING" or job.get("final_acceptance") or job.get("human_budget_blocked")
                or job.get("operator_request") or job.get("operator_scope")
                or job.get("pending_extension") or awaiting_operator) and supervisor is None:
            from harness.resilience.supervision import Supervisor
            supervisor = Supervisor(self, wait=False, advisor=None if isinstance(self.planner, LocalPlanner) else self.planner)
        if not wait_for_reply and not awaiting_operator and not (supervisor and job.get("question")
                and (paused_question or pending_question or job.get("advice") or job.get("pending_extension")
                     or limits(job)["human"] is not None)):
            job.pop("question", None)
        # Retain the user's exact declarative definitions across release switches.
        original = self.catalog
        self.catalog = deepcopy(original)
        for definition in job["definitions"].values():
            self.catalog.install(definition)
        try:
            if supervisor:
                return supervisor.start(job, resumed=True)
            return self._drive(job, resumed=True)
        finally:
            self.catalog = original

    def _attach_search_failure(self, job, history):
        """Attach the last failed task frame to recovery, without creating an R turn."""
        frame = self.search_failures.get(job["id"])
        if not frame or not job.get("failure"):
            return
        info = {k: frame[k] for k in ("camera", "frame_id", "target", "gaps")}
        history["sam3_failure_image"] = info
        if not history["image_upload_allowed"] or "rgb" not in frame:
            history["images_withheld"] = True
            info.update(status="withheld")
            return
        images = history.get("images", [])
        for item in images:
            if np.array_equal(item["rgb"], frame["rgb"]):
                info.update(status="attached", id=item["id"])
                return
        history["images"] = [*images, frame]
        info.update(status="attached", id=frame["id"])

    def _prepare_image_delivery(self, job, history):
        """Apply a smaller batch only after a provider has explicitly rejected this payload."""
        images = history.get("images", ())
        if not images:
            job.pop("image_delivery", None)
            return
        state = job.get("image_delivery")
        if not state:
            return
        limit = state.get("batch_size", len(images))
        remaining = max(0, len(images) - limit)
        if remaining:
            # An RGB recovery handle belongs to the request that can actually issue a plan.
            info = history.get("sam3_failure_image", {})
            if info.get("status") == "attached":
                images = sorted(images, key=lambda item: item["id"] == info["id"])
                info.update(status="pending")
            history["images"] = images[:limit]
        history["image_batch"] = dict(partial=bool(remaining), remaining=remaining,
                                      compression=state["compression"],
                                      summaries=deepcopy(state.get("summaries", [])))

    def _reduce_image_delivery(self, job, history, exc):
        """Retry only an explicitly rejected request, without changing the local pixel grid."""
        count = len(history.get("images", ()))
        if not count:
            return False
        state = job.setdefault("image_delivery", {"compression": "png"})
        if getattr(exc, "count_limit", False):
            maximum = getattr(exc, "max_images", None)
            if count == 1 or maximum == 0:
                return False
            state["batch_size"] = maximum if maximum and maximum < count else (count + 1) // 2
        elif count > 1 and state["compression"] != "png":
            state["batch_size"] = (count + 1) // 2
        elif state["compression"] == "png":
            state["compression"] = "jpeg-high"
        elif state["compression"] == "jpeg-high":
            state["compression"] = "jpeg-medium"
        else:
            return False
        self.log.event(job["id"], "image_delivery_retry", rejected=count,
                       batch_size=state.get("batch_size", count), compression=state["compression"])
        return True

    def _finish_image_delivery(self, job, history, plan):
        """A partial response is descriptive only. Keep remaining pixels for the next request."""
        if "images" not in history:
            return False
        if not history.get("image_batch", {}).get("partial"):
            self.pending_images.pop(job["id"], None)
            job.pop("image_delivery", None)
            return False
        ids = history["attached_image_ids"]
        pending = self.pending_images.get(job["id"], ())
        job["image_delivery"].setdefault("summaries", []).append(
            dict(image_ids=list(ids), summary=plan["image_summary"]))
        self.pending_images[job["id"]] = [item for item in pending if item["id"] not in ids]
        self.log.event(job["id"], "image_batch_reviewed", image_ids=ids,
                       remaining=history["image_batch"]["remaining"])
        return True

    def _plan(self, job, reason="", *, planner=None, managed=False, review_only=False, purpose="main"):
        if job.get("image_delivery"):
            purpose = "repair"
        elif review_only:
            purpose = "review"
        while True:
            try:
                result = self._plan_batch(job, reason, planner, managed, review_only, purpose)
            except (BudgetSpent, ActionInterrupted, Unresolved, MotionLocked):
                raise
            except Exception as exc:
                # The exception's origin is diagnostic state, never a lock on recovery.
                exc._fpma_planning = dict(source=job.get("planning", "model"), purpose=purpose,
                                          review_only=review_only)
                raise
            finally:
                job.pop("planning", None)
            if result is not _NEXT_BATCH:
                return result
            signal = self.log.load(job["id"])["signal"]
            if signal:
                return self._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
            purpose = "repair"

    def _plan_batch(self, job, reason, planner, managed, review_only, purpose):
        planner = planner or self.planner
        selected = None
        actions = self.log.actions(job["id"])
        job["confirmed_actions"] = completion.confirmed(actions)
        if job.get("human_advice"):
            from harness.validation.process import collect
            collect(self, job, actions)
            reconcile_advice(job, actions, session=self)
        done = job["steps"][:job["position"]]
        history = dict(facts=deepcopy(job["facts"]), previous=deepcopy(job["outline"]), reason=reason,
                       reference_outline=deepcopy(job.get("reference_outline", [])),
                       advice=projected_answer(job, job.get("advice")), human_advice=planner_advice(job),
                       roles=self.cell.inventory.resolve_roles(),
                       image_upload_allowed=image_upload_allowed(job, self.cell),
                       actions=actions, completed=phase.annotate(job, done),
                       failure=job.get("failure"), remaining=job["steps"][job["position"]:])
        if job.get("suspended_plan"):
            history["suspended_plan"] = deepcopy(job["suspended_plan"])
        if job.get("holding_report"):
            from harness.grasp.holding_reports import active_report
            report = active_report(self, job)
            # Migrate old decisions before copying them. Archived candidates and
            # their pixel indices are not current planner inputs after a restart.
            if report and report.get("accepted"):
                history["holding_report"] = {k: deepcopy(v) for k, v in report.items()
                                             if k not in ("observations", "observation_recovery")}
            else:
                history["holding_report"] = deepcopy(report)
        for field in ("parameter_overrides", "holding_decisions", "recovery_limits", "run_epoch",
                      "viewpoint_request", "recovery_request", "phase_contract", "deferred_blockers"):
            if job.get(field):
                history[field] = deepcopy(job[field])
        history["operator_instruction"] = operator_instruction(job)
        if job.get("phase_contract"):
            history["phase_status"] = phase.status(self, job)
        if job.get("instruction_state"):
            history["instruction_summary"] = instruction_summary(job)
            if not review_only and (requests := instructions.review_requests(job)):
                history["instruction_reviews"] = requests
        try:
            policy = active_policy(self.catalog, job)
        except ValueError as exc:
            raise InvalidPlan(f"Invalid operator policy. {exc}") from exc
        if policy:
            history["operator_tool_policy"] = policy
        if job.get("answered_question"):
            answer = deepcopy(job["answered_question"])
            answer["answer"] = projected_answer(job, answer.get("answer"), answer.get("id"))
            if answer["answer"] and ("epoch" not in answer or answer["epoch"] == self.log.latest_action(job["cell"])):
                history["answered_question"] = answer
        if job.get("operator_recovery_stages"):
            history["recovery_limits"] = {key: recovery.repair_caps(job, key)
                                          for key in job["operator_recovery_stages"]}
        history["grasp_baselines"] = {
            arm: {key: deepcopy(state[key]) for key in ("action_id", "target", "camera", "offset", "tolerance_m",
                                                        "threshold", "candidate", "recheck", "lift_path") if key in state}
            for arm, state in job.get("grasp_baselines", {}).items()}
        # Explain the effective rule after applying all scoped human replies.
        # This is planning context only. E still validates the actual evidence
        # and the single nested opening when R requests placement.
        for arm, baseline in history["grasp_baselines"].items():
            baseline["release_policy"] = gripper_scope.release_policy(job, policy, arm)
        if job.get("released_grasps"):
            history["released_grasps"] = deepcopy(job["released_grasps"])
        for arm, row in history.get("holding_decisions", {}).items():
            baseline = history["grasp_baselines"].get(arm)
            if baseline and row.get("accepted") and row.get("close_id") == baseline.get("action_id"):
                from harness.runtime.physical_state import usable
                if usable(self, job, arm):
                    baseline["previous_recheck"] = baseline.pop("recheck", None)
                    baseline["holding_decision"] = "accepted"
                else:
                    row["accepted"] = False
        station_feedback = self.cell.inventory.feedback_monitor
        if station_feedback:
            history["station_feedback"] = {k: station_feedback[k] for k in
                ("grasp_localization_tol_m", "co_motion_tolerance_m", "rise_tolerance_m",
                 "max_speed_rad_s", "position_tol_m", "contact_effort_nm", "width_tol_m", "minimum_rise_m")
                if k in station_feedback}
        if job.get("omitted_checks"):
            history["omitted_checks"] = deepcopy(job["omitted_checks"])
        if job.get("operator_localization"):
            history["operator_localization"] = deepcopy(job["operator_localization"])
        if job.get("operator_update"):
            history["operator_update"] = deepcopy(job["operator_update"])
        if job.get("images_withheld"):
            history["images_withheld"] = True
        if self.pending_images.get(job["id"]) and isinstance(planner, ModelPlanner):
            if history["image_upload_allowed"]:
                history["images"] = self.pending_images[job["id"]]
            else:
                self.pending_images.pop(job["id"], None)
                history["images_withheld"] = True
        if isinstance(planner, ModelPlanner) and not review_only:
            self._attach_search_failure(job, history)
            from harness.resilience.viewpoint import view_request
            if request := view_request(self, job):
                history["view_request"] = request
            if job.get("search_recovery"):
                history["search_recovery"] = deepcopy(job["search_recovery"])
            if job.get("failure", {}).get("tool_request"):
                history["tool_request"] = deepcopy(job["failure"]["tool_request"])
        if isinstance(planner, ModelPlanner):
            if isinstance(planner.model, JsonModel) and job["task"].get("budget", {}).get("include_review"):
                planner.model.allow_transport_retry = False
            self._prepare_image_delivery(job, history)
        history["attached_image_ids"] = [item["id"] for item in history.get("images", ())]
        job["planning"] = ("local" if isinstance(planner, LocalPlanner) else
                           "operator" if getattr(planner, "operator", False) is True else "model")
        online = job["planning"] == "model"
        if online:
            sources = completion.available(self, job, history.get("images", ()))
            job["observed_effects"] = completion.current_effects(job, sources)
            history["completion"] = dict(criteria=completion.criteria(job), review_only=review_only,
                                         require_human_acceptance=acceptance.required(job),
                                         evidence=sources, unimplemented=job.get("missing_verifiers", []))
            history["completion"].update(completion.progress_context(self, job, actions))
            history["repairs"] = deepcopy(job.get("repairs", {}))
        request = (request_log.attempt(self, job, purpose, history, review_only=review_only,
                                       model=getattr(planner, "model", None),
                                       advice_ids=[row["id"] for row in history["human_advice"]],
                                       sam3_failure_image=history.get("sam3_failure_image"))
                   if online else nullcontext())
        try:
            with request:
                recommendation = None
                specs = self.search(resolve=job["planning"] == "model" or bool(job["task"].get("required_effects")))
                if job["planning"] == "model":
                    history["probes_tried"] = len(job.get("attempted_probes", ()))
                    history["stagnation"] = job.get("stagnation")
                    history["probe_guidance"] = deepcopy(job.get("probe_guidance"))
                    for field in ("last_motion_check", "last_motion_preview", "last_dispatch", "last_controller_wait"):
                        history[field] = deepcopy(job.get(field))
                    history["verification_required"] = not bool(job["task"].get("verification"))
                    presented = planning_context.project(job, history, session=self)
                    if not review_only and not history.get("image_batch"):
                        entry = ("repair" if purpose == "repair" else "resume" if job["id"] in self._resume_planning
                                 else "initial" if job.get("main_rounds") == 1 else "replan")
                        if job["id"] in self._resume_planning:
                            history["current_task_summary"] = planning_context.current_summary(job)
                        self._resume_planning.discard(job["id"])
                        recommendation = suggestions.attach(self, job, history, entry, specs)
                    self._checkpoint(job)
                started = monotonic()
                task = request_log.task_view(job) if online else deepcopy(job["task"])
                plan = planner.plan(task, specs, self.cell.inventory, history)
                if online:
                    self.log.assert_current(job)
                    if not isinstance(planner, ModelPlanner):
                        probe_contract.validate(plan, specs, history, action=completion.requires_action(job))
                    # Validation is atomic with respect to the old plan, queued images,
                    # evidence bindings, answered question and candidate set.
                    if not review_only and not history.get("image_batch", {}).get("partial"):
                        checked_steps, checked_probes = plan_guard.bind(self, job, plan, presented)
                        phase.validate_contract(plan.get("phase_contract"))
                        request = history.get("viewpoint_request")
                        if request and plan.get("evidence_ready"):
                            phase.require_evidence(self, job, request, plan["evidence_ready"])
                        if not checked_steps and checked_probes:
                            staged = dict(job, steps=[dict(tool="replan")], position=0, paths={},
                                          probes=checked_probes, version=job["version"] + 1, plan_source="model")
                            if contract := plan.get("phase_contract"):
                                staged.update(phase_contract=contract, phase=contract["phase"])
                            selected = exploration.schedule_requested(self, staged, request, 0)
                            if not selected:
                                reasons = staged["probe_guidance"]["rejections"]
                                self.log.event(job["id"], "probe_rejected", reasons=reasons)
                                raise probe_contract.ProbeContractError("no_eligible_probe", str(reasons))
                            checked_steps = staged["steps"]
                            plan = dict(plan, steps=checked_steps)
                        elif (request and checked_probes and not any("step_ref" in p for p in checked_probes)
                              and not any(self.resolve(s["tool"])["writes"] for s in checked_steps
                                          if s["tool"] in self.catalog.specs)
                              and checked_steps[-1]["tool"] != "replan"):
                            checked_steps.append(dict(tool="replan"))
        except BudgetSpent:
            if job.get("advice"):
                job["pending_advice"] = job.pop("advice")
            raise
        except ImagePayloadTooLarge as exc:
            retries = job.get("image_delivery", {}).get("retries", 0)
            cap = recovery.repair_caps(job, "tool")["total"]
            if retries < cap and self._reduce_image_delivery(job, history, exc):
                job["image_delivery"]["retries"] = retries + 1
                self.log.event(job["id"], "recovery", strategy="reduce_image_delivery",
                               reason=str(exc), stage="planning", attempt=retries + 1)
                return _NEXT_BATCH
            raise
        steps = plan.get("steps", [])
        if not isinstance(steps, list) or any(
                not isinstance(step, dict) or not isinstance(step.get("tool"), str)
                or not isinstance(step.get("args", {}), dict) for step in steps):
            raise ValueError("A plan must contain an array of steps with a tool and optional args.")
        if policy and steps and not review_only:
            # Reject conflicting proposals before adopting their completion
            # criteria, probes or verification rule. Receipts remain immutable.
            existing = common_prefix(done, steps) if reason else 0
            preview = job.get("_operator_preview") and job["planning"] == "operator"
            for i, step in enumerate(steps[existing:]):
                issue = conflict(self.catalog, job, step["tool"], args=step.get("args"),
                                 target_id=step.get("target_id"), planning=True, selected=preview and i == 0)
                if issue:
                    spec = self.catalog.specs.get(step["tool"])
                    required = policy.get("required_tools", {}).get(spec.effect) if spec else None
                    if required in self.catalog.specs:
                        missing = self.resolve(required)["missing"]
                        if missing:
                            issue += f". Missing resources for {required}: {missing}."
                    raise InvalidPlan(issue)
        if online and not history.get("image_batch", {}).get("partial"):
            rule = None
            if not job["task"].get("verification") and plan.get("verification"):
                try:
                    rule = proposed_rule(plan["verification"])
                except (ValueError, KeyError, TypeError) as exc:
                    raise InvalidPlan(str(exc)) from exc
            if steps and not job["steps"] and plan.get("outline"):
                if plan.get("completion_criteria") and not job.get("completion_criteria"):
                    try:
                        completion.set_criteria(dict(job), plan["completion_criteria"])
                    except ValueError as exc:
                        raise InvalidPlan(str(exc)) from exc
        job.pop("compact_request", None)
        suggestions.record_choice(self, job, recommendation, plan, planner, started)
        if self._finish_image_delivery(job, history, plan):
            return _NEXT_BATCH
        if job["planning"] == "model":
            recovery.clear_request(job, plan, self)
            job["planned_fact_versions"] = dict(presented)
            if history.get("instruction_reviews") and plan.get("instruction_evidence"):
                job["instruction_epoch"] = self.log.latest_action(job["cell"])
                instructions.review_replies(job, plan["instruction_evidence"], history["instruction_reviews"], presented)
        job.pop("advice", None)
        failed = self.search_failures.pop(job["id"], None)
        attachment = history.get("sam3_failure_image", {})
        if failed and attachment.get("status") == "attached":
            self.retry_frames[job["id"]] = (attachment["id"], {key: failed[key] for key in ("rgb", "frame_id", "camera")})
        if job["planning"] == "model":
            if review_only and steps:
                job.pop("planning", None)
                self.log.event(job["id"], "assessment_rejected", reason="An assessment round cannot issue commands.")
                return
            if steps and not job["steps"] and plan.get("outline"):
                if plan.get("completion_criteria") and not job.get("completion_criteria"):
                    completion.set_criteria(job, plan["completion_criteria"])
                    self.log.event(job["id"], "completion_criteria", criteria=completion.criteria(job))
                job.setdefault("reference_outline", deepcopy(plan["outline"]))
            if rule:
                job["task"]["verification"] = deepcopy(rule)
                job["generated_rule"] = deepcopy(rule)
                self.log.event(job["id"], "verification_generated", rule=rule)
            if not review_only:
                estimate(job, plan)
                self.log.event(job["id"], "reasoning_estimate", **reasoning(job))
            if steps:
                completion.require_assembly_criteria(job)
            if plan.get("assessment"):
                self.log.event(job["id"], "model_assessment", assessment=plan["assessment"])
                if not steps and job["steps"] and (job["position"] == len(job["steps"]) or
                        (job["position"] + 1 == len(job["steps"]) and job["steps"][-1]["tool"] == "replan")):
                    job["assessment"] = dict(result=deepcopy(plan["assessment"]),
                                             sources=history["completion"]["evidence"])
            if review_only:
                job.pop("planning", None)
                return
            if not steps and (plan.get("verification") or plan.get("assessment")) and job["steps"]:
                if job["position"] + 1 == len(job["steps"]) and job["steps"][-1]["tool"] == "replan":
                    job["steps"].pop()
                if job["position"] == len(job["steps"]) and (job["task"].get("verification") or job.get("assessment")):
                    job.pop("planning", None)
                    self._checkpoint(job)
                    return None
            if steps:
                steps = checked_steps
            # Send the computed package result as part of the next reasoning
            # request. R need not issue a second tool call to receive its value.
            last_barrier = max((i for i, s in enumerate(steps) if s["tool"] == "replan"), default=-1)
            if any(s["tool"] == "package_call" or
                   (s["tool"] == "create_tool" and s.get("args", {}).get("packages"))
                   for s in steps[last_barrier+1:]):
                steps = [*steps, {"tool": "replan"}]
        if not steps:
            # Preserve the old cursor, facts and receipt paths while asking a question.
            if "question" not in plan and online:
                raise InvalidPlan("Supply executable steps or identify the specific missing decision.")
            question = plan.get("question", "No executable steps were provided.")
            if not isinstance(question, str) or not question.strip():
                raise InvalidPlan("A clarification needs a specific unresolved requirement.")
            if managed or online:
                return recovery.clarify(self, job, plan, managed=managed, source=job.get("planning", "model"))
            job.pop("planning", None)
            return self._finish(job, "WAITING_INPUT", question)
        if not selected and any("local_probe" in step for step in steps):
            raise InvalidPlan("local_probe is reserved for executor-selected probes")
        steps = bind_plan(steps, job)
        prefix = common_prefix(done, steps) if reason else 0
        prefix = FactStore(self, job).prefix(done, prefix)
        job["plan_input_versions"] = dict(job.get("fact_versions", {}))
        if prefix < len(steps) and steps[prefix]["tool"] == "replan" and reason == "observation available":
            # Local prefix comparison has already rejected R's unchanged answer.
            # Reissuing the same revision would consume another main round.
            self.log.event(job["id"], "recovery_blocked", reason="unchanged_plan", stage="model")
            return recovery.clarify(self, job, plan, managed=managed, reason="unchanged_plan")
        from harness.operator.parameter_policy import reapply_quality
        reapply_quality(self, job, steps, prefix)
        keep_quality_check(job, steps, prefix, self)
        old_paths = job.get("paths", {})
        paths = {}
        if reason:
            # Reuse only an identical prefix, or a continuation of the latest
            # dispatched step. An intervening write invalidates older receipts
            # as evidence for a new action (close, open, close).
            paths = {str(i): old_paths.get(str(i), f"v{job['version']}/{i}") for i in range(prefix)}
            latest = next((a for a in reversed(actions) if a["state"] != "NOT_SENT"), None)
            if latest:
                for j in range(job["position"], prefix-1, -1):
                    if j >= len(job["steps"]):
                        continue
                    old = old_paths.get(str(j), f"v{job['version']}/{j}")
                    if latest["path"] != old and not latest["path"].startswith(old+"."):
                        continue
                    prior = job["steps"][j]
                    for i in range(prefix, len(steps)):
                        step = steps[i]
                        if all(prior.get(k) == step.get(k) for k in ("tool", "args", "roles", "step_id")):
                            paths[str(i)] = old
                            break
                        if step["tool"] in self.catalog.specs and self.resolve(step["tool"])["writes"]:
                            break
                    break
        local_cleanup = (job["planning"] == "operator" and steps
                         and all(s["tool"] in ("remember", "inspect_image", "render_overlay") for s in steps)
                         and any(s["tool"] == "remember" for s in steps))
        if local_cleanup:
            # Save the parent's identity, not the large facts or mutable receipts.
            job["return_plan"] = dict(version=job["version"], position=job["position"],
                                      path=path_of(job), epoch=self.log.latest_action(job["cell"]),
                                      remaining=deepcopy(job["steps"][job["position"]:]),
                                      source=job.get("plan_source"))
        elif job["planning"] == "model":
            job.pop("suspended_plan", None)
        if online:
            job.pop("phase_boundary", None)
            job["probes"] = checked_probes
            job.pop("pending_probe_request", None)
            if checked_probes:
                pending = job.pop("viewpoint_request", None)
                if selected:
                    paths = staged["paths"]
                    job["attempted_probes"] = staged["attempted_probes"]
                    exploration.reset(job)
                    self.log.event(job["id"], "probe_selected", **selected)
                elif (pending and not any("step_ref" in p for p in checked_probes)
                      and not any(self.resolve(s["tool"])["writes"] for s in steps
                                  if s["tool"] in self.catalog.specs)):
                    job["pending_probe_request"] = pending
            if plan.get("phase_contract"):
                job["phase_contract"] = deepcopy(plan["phase_contract"])
                job["phase"] = plan["phase_contract"]["phase"]
        job["plan_purpose"] = "maintenance" if local_cleanup else "task"
        job["plan_source"] = job["planning"]
        job["version"] += 1
        job.update(steps=steps, position=prefix, paths=paths, outline=plan.get("outline", []))
        job["planned_image_ids"] = list(history.get("attached_image_ids", ())) if job["plan_source"] == "model" else []
        job.pop("planning", None)
        usage = getattr(getattr(planner, "model", None), "usage", None)
        self.log.event(job["id"], "plan", version=job["version"], plan=plan, reason=reason,
                       reused_steps=prefix, usage=usage if isinstance(usage, dict) else None)
        self._checkpoint(job)

    def _checkpoint(self, job):
        if job.get("_operator_preview"):
            return
        if hasattr(self.cell.backend, "snapshot"):
            job["backend_state"] = self.cell.backend.snapshot()
        self.log.save(getattr(job, "task_checkpoint", job))

    def _result(self, job):
        return TaskResult(job["id"], job["status"], job.get("reason", ""), job["version"],
                          compact(job["facts"]), tuple(self.log.actions(job["id"])), job.get("question"))

    def _finish(self, job, status, reason, *, operator_reply=False, step_completed=False, notify=True):
        job.update(status=status, reason=reason)
        job.pop("planning", None)
        if status != "RECOVERING":
            self.recovery_frames.pop(job["id"], None)
        if status in ("SUCCEEDED", "CANCELLED", "SAFETY_HOLD", "RECONCILE"):
            self.search_failures.pop(job["id"], None)
            self.retry_frames.pop(job["id"], None)
        if status == "WAITING_INPUT":
            job.pop("advice", None)
            job.pop("operator_request", None)
            job["question"] = uuid4().hex
            job.pop("skip_offer", None)
            if operator_reply:
                job["operator_update"]["reply_to"] = job["question"]
            # Replies to commands and settings are not new requests for help.
            assistance = not step_completed and (
                not operator_reply or job["operator_update"]["decision"] in ("once", "execute"))
            budget_wait = bool(job.get("exhausted") or is_budget_question(job, reason))
            if budget_wait:
                job["budget_wait"] = True
                assistance = False
                job["reason"] = reason = f"{reason} {budget_prompt(job)}"
            else:
                job.pop("budget_wait", None)
            if assistance:
                duplicate = decisions.record_question(job, reason, self.log.latest_action(job["cell"]))
                if duplicate:
                    # Keep an editable checkpoint but don't push or bill a paraphrase.
                    assistance = notify = False
                    self.log.event(job["id"], "assistance_suppressed", original=duplicate)
            try:
                if assistance:
                    charge(job, "human")
                    decisions.commit_question(job)
            except BudgetSpent as exc:
                # Keep the original question and any other exhausted dimension.
                # This token is for quota management only, never a user callback.
                job["human_budget_blocked"] = True
                job["deferred_question"] = reason
                job["reason"] = reason = f"{exc} Pending issue: {reason}"
                self.log.event(job["id"], "budget_exhausted", key="human", reason=reason)
            else:
                failure = job.get("failure", {})
                if assistance and failure.get("step"):
                    from harness.operator.operator_checks import describe, offer
                    item = offer(self, job)
                    if item and failure["step"]["tool"] == item["check"]:
                        job["skip_offer"] = dict(item, question=job["question"])
                        job["reason"] = reason = f"{reason} {describe(item)}"
                self.log.event(job["id"], "human_request" if assistance else "operator_response",
                               count=job.get("human", 0), question=job["question"])
        # This is a checkpointed supervisor phase, not a terminal failure.
        if status in ("RECOVERING", "WAITING_INPUT", "RECONCILE", "SAFETY_HOLD"):
            phase = {"RECOVERING": "LOCAL_OR_R", "WAITING_INPUT": "HUMAN",
                     "RECONCILE": "FEEDBACK", "SAFETY_HOLD": "LOCKED"}[status]
            if status == "WAITING_INPUT":
                if job.get("human_budget_blocked") or budget_wait:
                    phase = "BUDGET"
                elif not assistance:
                    phase = "OPERATOR_RESPONSE"
            self.log.event(job["id"], "recovery_state", phase=phase, position=job["position"], reason=reason)
        if status in ("SUCCEEDED", "CANCELLED"):
            job.pop("operator_scope", None)
            self._fact_cache.pop(job["id"], None)
            from harness.review import complete
            if hasattr(self.cell.backend, "snapshot"):
                job["backend_state"] = self.cell.backend.snapshot()
            complete(self, job, model=self.review_model)
            self.pending_images.pop(job["id"], None)
        else:
            self._checkpoint(job)
            self.log.event(job["id"], "result", status=status, reason=reason,
                           **{k: job.get(k, 0) for k in ("calls", "captures", "human", "requests")})
        if status in ("WAITING_INPUT", "PAUSED", "RECOVERING", "SAFETY_HOLD", "RECONCILE"):
            indexing.schedule(self, job)
        result = self._result(job)
        if status == "WAITING_INPUT" and notify and self.on_pause and not job.get("human_budget_blocked"):
            try:
                response = self.on_pause(result)
                if isinstance(response, dict) and isinstance(response.get("advice"), str):
                    self.log.advise(job["id"], result.version, result.question_id, response["advice"])
            except Exception as exc:
                self.log.event(job["id"], "callback_error", error=str(exc))
        return result

    def _run_step(self, job, step, facts, path=None, *, estimates=None, output_key=None,
                  refresh_method=None, pure_only=False, exact=False, snapshot=None, advisor=False):
        retry = self.retry_frames.get(job["id"])
        if not pure_only:
            job.pop("read_methods_tried", None)
            self.search_failures.pop(job["id"], None)
            job.pop("search_recovery", None)
        name = refresh_method or job.get("tool_aliases", {}).get(step["tool"], step["tool"])
        roles = self.cell.inventory.resolve_roles(step.get("roles"))
        bindings = {**facts, "roles": roles, "task": job["task"]}
        args = step.get("args", {})
        if name not in ("create_skill", "create_tool") or args.get("packages"):
            args = substitute(args, bindings)
        # A box returned by R belongs to the exact uploaded image. Reuse only
        # its RGB, once, on the corresponding segmentation step. Never substitute a new view.
        source = args.get("frame")
        if name == "segment" and isinstance(source, dict) and "recovery_image_id" in source:
            if not retry or source["recovery_image_id"] != retry[0] or args.get("box_xyxy") is None:
                raise LookupError("Provide the current failed image ID and prompt box. Capture a new frame if the image has expired.")
            args = dict(args, frame=retry[1])
        prefix = path or path_of(job)
        if (name == "verify_grasp" and not pure_only and job.get("failure", {}).get("step") == step
                and (arm := recovery.holding_review_arm(job))):
            # Keep verify_grasp a pure summary. Only fresh evidence issued by
            # check_holding for the original job, arm and instance can fill it.
            target = job["grasp_baselines"][arm]["target"]
            with observation_only(self):
                reader = Invocation(self, job, prefix + ".holding")
                proof = reader.invoke("check_holding", dict(arm=arm, target=target))
            if gaps_of(proof):
                return proof, ", ".join(gaps_of(proof))
            args = dict(args, evidence=proof)
        options = [(name, args)] if refresh_method or exact else read_options(self, job, step, name, args)
        error = ""
        result = None
        budget = job["task"].get("budget", {})
        for i, (method, kwargs) in enumerate(options):
            if i:
                if i >= budget.get("max_read_methods", 4):
                    break
                if not self.resolve(method)["retry_safe"] or not self.resolve(name)["retry_safe"]:
                    break
                if not recovery.reserve_observation(job, self.catalog, step, name, error, result, advisor=advisor):
                    break
                self.log.event(job["id"], "recovery", reason=error, camera=kwargs.get("camera"),
                               repairs=job.get("repairs", {}),
                               path=prefix, strategy="next_observation", method=method)
            job.pop("failure_origin", None)
            result = None
            try:
                collect = (method == "run_recipe" or method in self.catalog.definitions
                           and not self.resolve(method)["writes"])
                # Keep step metadata out of the tool arguments. Nested segment calls
                # inherit the identity only for the object named by their parent.
                scope = dict(scene=step.get("scene"), target_id=step.get("target_id"),
                             feature=step.get("feature", "center"),
                             target=kwargs.get("target", kwargs.get("selector")), method=method)
                if method in ("measure", "inspect", "preview"):
                    scope["target"] = {**(kwargs.get("selector") or {}),
                                       **{k: kwargs[k] for k in ("roi", "lower", "upper", "component") if k in kwargs}}
                invocation = Invocation(self, job, prefix, estimates=estimates if collect else None,
                                        search_scope=scope)
                invocation.snapshot = snapshot
                result = invocation.invoke(method, kwargs)
                from harness.resilience.viewpoint import missing_observation
                gaps = gaps_of(result) or missing_observation(self, job, step, result)
                if not gaps:
                    if not pure_only:
                        self.search_failures.pop(job["id"], None)
                        job.pop("search_recovery", None)
                        job.pop("read_methods_tried", None)
                    if output_key is not None:
                        job.setdefault("fact_tools", {})[output_key] = method
                    if (method == "segment" and isinstance(source, dict) and "recovery_image_id" in source
                            or self.resolve(method)["writes"]):
                        self.retry_frames.pop(job["id"], None)
                    return result, ""
                error = ", ".join(gaps)
            except (StaleCheckpoint, ActionInterrupted, Unresolved, MotionLocked, BudgetSpent):
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        return result, error

    def _probe_feedback(self, job, step, value, error, path, started):
        state = exploration.feature_state(job, step)
        measured = None
        if (isinstance(value, dict) and value.get("frame_id") in state.get("frames", ())
                and state.get("method") == step["tool"] and not state.get("invalid")
                and state.get("epoch", [])[:2] == [job.get("run_epoch"), self.log.latest_action(job["cell"])]
                and value.get("last_action_id") == (value.get("receipt") or {}).get("action_id")
                and (value.get("receipt") or {}).get("state") == "COMPLETED"):
            measured = state.get("satisfied")
        rows = [a for a in self.log.actions(job["id"]) if a["path"] == path or a["path"].startswith(path + ".")]
        sent = [a for a in rows if a["state"] != "NOT_SENT"]
        self.log.event(job["id"], "probe_feedback", path=path, probe=step["tool"],
                       candidate_id=step.get("candidate_id", step.get("step_id")), phase=job.get("phase"),
                       target_id=step.get("target_id"), feature=step.get("feature"),
                       camera=step.get("args", {}).get("camera"), error=error or None,
                       execution_success=bool(sent) and all(a["state"] == "COMPLETED" for a in sent),
                       evidence_progress=measured, elapsed_ms=round((monotonic() - started) * 1000, 2),
                       observation=compact(value))

    def _probe_proves_goal(self, job, facts):
        i = job["position"]
        if not i or i != len(job["steps"])-1 or job.get("quality_hold"):
            return False
        steps = job["steps"]
        if not steps[i-1].get("local_probe"):
            return False
        # A package request must always return its result to the planner.
        if any(s["tool"] == "package_call" or
               (s["tool"] == "create_tool" and s.get("args", {}).get("packages")) for s in steps):
            return False
        rule = job["task"].get("verification") or {}
        kind = rule.get("id")
        if kind not in ("grasp_candidate", "grasp", "aligned", "measured", "region_quality_v1"):
            return False
        if kind in self.verifiers or rule.get("value", "$"+job["last"]) != "$"+job["last"]:
            return False
        try:
            return not verify(rule, facts, facts[job["last"]], job["evidence"])
        except (KeyError, TypeError, ValueError, AttributeError):
            return False

    def _verify(self, job, facts, advisor, review, store, *, approval=None):
        """Run every applicable local predicate before considering a read-only R judgement."""
        from harness.validation.verification import generated_source_gaps

        actions = self.log.actions(job["id"])
        job["confirmed_actions"] = completion.confirmed(actions)
        last = facts.get(job.get("last"))
        asked = False
        while True:
            rule = job["task"].get("verification")
            gaps, missing = [], []
            if rule and job.get("generated_rule") == rule:
                gaps = generated_source_gaps(rule, job, bool(actions))
                if gaps:
                    job["task"].pop("verification", None)
                    job.pop("generated_rule", None)
            if rule and not gaps:
                effective = store.verification_rule(rule)
                gaps = completion.freshness_gaps(self, job, effective)
                if not gaps:
                    gaps, missing = completion.local_checks(effective, self.verifiers, facts, last, job["evidence"])
            job["missing_verifiers"] = missing
            assessment = job.pop("assessment", None)
            if not gaps:
                gaps = completion.prerequisites(job, actions)
            if gaps or not (assessment or completion.needs_review(job, rule, missing, completion.available(self, job))):
                break
            completion.require_assembly_criteria(job)
            if assessment:
                break
            images = self.pending_images.get(job["id"], ())
            if not image_upload_allowed(job, self.cell):
                images = ()
            if not completion.available(self, job, images):
                gaps = ["missing_fresh_observation"]
                break
            if asked or advisor is None or isinstance(advisor, LocalPlanner):
                gaps = ["Provide an executable verification rule or an itemized assessment by R based on workcell evidence."]
                break
            # Reuse the same budget, checkpointing, image permission and transport as planning.
            # Only the final response of an image delivery can contain a verdict.
            paused = self._plan(job, "Check every part of the original goal against actual observations.",
                                planner=advisor, review_only=True)
            if paused:
                return paused
            asked = True
            if rule:
                # An existing verdict must not cause a second invocation of a custom verifier.
                assessment = job.pop("assessment", None)
                if not assessment:
                    gaps = ["missing_structured_assessment"]
                break

        if not gaps and assessment:
            epoch = self.log.latest_action(job["cell"])
            sources = {key: row for key, row in assessment["sources"].items()
                       if current(job, key) and row["after_action"] == epoch and row["calibration"] == self.cell.revision
                       and job.get("observation_sources", {}).get(key) == row}
            gaps = completion.assessment_gaps(job, assessment["result"], sources)
        else:
            completion.local_result(job, rule, gaps)
        signal = self.log.load(job["id"])["signal"]
        if signal:
            return self._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
        pending = self.log.outstanding(self.cell.id, job["id"])
        if pending:
            return self._finish(job, "RECONCILE", f"{pending['state']} action {pending['id']}")
        self.log.event(job["id"], "verification", rule=rule, gaps=gaps, missing=missing,
                       criteria=completion.criteria(job), criteria_status=job.get("criterion_status", []))
        if gaps:
            job["failure"] = dict(error=", ".join(gaps), recovery_stage="verification",
                                  observation=compact(last), rule=rule,
                                  assessment_attempted=asked or bool(assessment))
            if assessment:
                job["failure"]["assessment"] = assessment["result"]
            return self._finish(job, review, ", ".join(gaps))
        job["pending_criteria"] = []
        job.pop("failure", None)
        waiting = acceptance.request(self, job, assessment, approval)
        if waiting:
            return waiting
        return self._finish(job, "SUCCEEDED", "All acceptance criteria have been met.")

    def _invalidate_interrupted(self, job, interrupted):
        if interrupted and job.get("last_interruption") != interrupted.action_id:
            # Keep every receipt and the immutable goal, invalidate the previous
            # scene, stages and cursor. /retry must never rebuild a stale plan.
            intent = next(row["intent"] for row in self.log.actions(job["id"]) if row["id"] == interrupted.action_id)
            job.update(last_interruption=interrupted.action_id, reobserve=True,
                       interrupted_device=intent["device"],
                       steps=[], paths={}, position=0, facts={}, sources={}, evidence={}, outline=[])
            for field in ("last", "fact_versions", "fact_nodes", "fact_tools", "assessment",
                          "grasp_baselines", "released_grasps", "manipulation", "visual_instances", "verification_binding", "holding_report", "holding_decisions",
                          "last_action_arm", "last_action_id", "image_delivery", "probe_guidance",
                          "planned_fact_versions", "planned_image_ids", "phase_skips", "failure", "pending_revision", "probes",
                          "observation_sources", "attempted_probes", "reobserved_version", "operator_localization", "operator_scope"):
                job.pop(field, None)
            for cache in (self._fact_cache, self.pending_images, self.retry_frames, self.search_failures):
                cache.pop(job["id"], None)
            exploration.reset(job)
            self.memory.clear()
            self.log.event(job["id"], "interruption", state=interrupted.state, action_id=interrupted.action_id)

    def _step_failure(self, job, reason, supervisor):
        """Hand a failed step to the existing loop, including nonblocking planners."""
        if supervisor:
            return self._finish(job, "RECOVERING", reason)
        from harness.resilience.supervision import Supervisor
        advisor = None if isinstance(self.planner, LocalPlanner) else self.planner
        budget = job["task"].get("budget", {})
        handler = Supervisor(self, wait=False, advisor=advisor)
        if advisor is None and not budget.get("local_retries"):
            # The one-shot local API has no implicit model. It can still switch
            # providers when a compatible, registered read is available.
            step = job["failure"]["step"]
            name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
            if (budget.get("max_read_methods", 4) < 2 or job.get("quality_hold") or not recovery.retryable(self, job)
                    or not next(recovery.read_candidates(self, job, step, name, step.get("args", {})), None)):
                self._diagnose_read(job, step, reason, None)
                if not handler._review_only(job) and (stopped := handler._siblings(job)):
                    return stopped
                return self._finish(job, "WAITING_INPUT", reason)
        result = self._finish(job, "RECOVERING", reason)
        if (advisor is not None and job["position"] and job["failure"].get("read_key")
                and "local_retries" not in budget):
            # A nonblocking caller expects a revision after a committed action.
            # Diagnose the prefix locally and pass its receipts to R. A failure
            # *inside* a dispatched skill instead re-enters its exact receipt path.
            actions = self.log.actions(job["id"])
            if completion.confirmed(actions) and not has_dispatch(job, actions):
                used, caps = recovery.repair_state(job, self.catalog)
                if (recovery.can_repair(used, caps, "local")
                        and recovery.can_repair(dict(used, local=used["local"] + 1), caps, "model")):
                    job["failure"]["completed_paths"] = [a["path"] for a in actions if a["state"] == "COMPLETED"]
                    handler._diagnose(job, used)
        return handler._recover(job, result)

    def _drive(self, job, resumed=False, *, supervisor=None, revision=None, operator_mode=None,
               observe_path=None):
        waiting = "RECOVERING" if supervisor else "WAITING_INPUT"
        review = "RECOVERING" if supervisor else "REVIEW"
        operator_request = bool(job.get("advice") or operator_mode)
        advisor = supervisor.advisor if supervisor else self.planner
        batch = BatchReads(advisor=advisor is not None and not isinstance(advisor, LocalPlanner))
        if resumed:
            begin_run(self, job)
        job.pop("planning", None)
        job.pop("budget_wait", None)
        job.pop("exhausted", None)
        job["status"] = "RUNNING"
        interrupted = self.log.interrupted_action(job["id"])
        self._invalidate_interrupted(job, interrupted)
        if resumed and not revision and job.get("human_advice"):
            # Legacy checkpoints can resume directly at a placement without
            # calling R. Bind old instructions before that placement can open.
            reconcile_advice(job, self.log.actions(job["id"]), session=self)
        if job.get("reobserve") and not revision and not job["steps"]:
            return self._finish(job, "WAITING_INPUT", f"{interrupted.state} action {interrupted.action_id}. "
                                "Use /steps to obtain fresh observations, then provide a new plan.")
        self._checkpoint(job)
        store = FactStore(self, job)
        facts = store.facts
        if resumed and not revision and job.get("quality_hold"):
            store.request_fresh(job["quality_hold"])
        if (resumed and not revision and job["position"] == len(job["steps"]) and job["steps"]
                and job.get("plan_purpose") != "maintenance"):
            # A missing goal observation can be refreshed without repeating an action.
            last = job["steps"][-1]
            if last["tool"] in self.catalog.specs and self.resolve(last["tool"])["retry_safe"]:
                job["position"] -= 1
        try:
            invalidate_conflicts(store)
            if resumed and self.log.outstanding(self.cell.id, job["id"]):
                from harness.motion.action_feedback import refresh_pending
                pending = refresh_pending(self, job)
                if pending and pending.state in ("ABORTED", "PARTIAL"):
                    raise ActionInterrupted(pending)
                if pending and pending.state == "IN_FLIGHT":
                    return self._finish(job, "RECONCILE", f"IN_FLIGHT action {pending.action_id}")
            if revision or not job["steps"] or (not supervisor and resumed and job.get("advice")
                                    and not isinstance(self.planner, LocalPlanner)
                                    and not has_dispatch(job, self.log.actions(job["id"]))):
                repairing = revision and (job.get("failure") or getattr(supervisor, "repairing", False))
                paused = self._plan(job, job.get("reason", ""), planner=revision, managed=bool(supervisor),
                                    purpose="repair" if repairing else "main")
                if paused:
                    return paused
            while job["position"] < len(job["steps"]):
                signal = self.log.load(job["id"])["signal"]
                if signal:
                    return self._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
                if not (operator_mode or observe_path) and phase.advance(self, job, facts):
                    self._checkpoint(job)
                    continue
                step = job["steps"][job["position"]]
                path = path_of(job)
                prior = job.get("failure", {})
                # A failed observation may follow a completed subcommand, including
                # on a checkpoint created by an older executor. Re-enter its exact
                # invocation tree without issuing a second command.
                replay = prior or (resumed and path in job.get("dispatch_bindings", {}))
                recovering_write = bool(replay and (self.log.has_receipt(job["id"], path)
                                        or self.log.has_dispatched_child(job["id"], path)))
                observing = recovering_write or path == observe_path
                if (not observing and not operator_mode and step["tool"] == "replan"
                        and (request := job.pop("pending_probe_request", None))):
                    if probe := exploration.schedule_requested(self, job, request, job["position"]):
                        self.log.event(job["id"], "probe_selected", **probe)
                        self._checkpoint(job)
                        continue
                    rejected = job["probe_guidance"]["rejections"]
                    job["viewpoint_request"] = dict(request, rejections=rejected)
                    self.log.event(job["id"], "probe_rejected", reasons=rejected)
                    raise probe_contract.ProbeContractError("no_eligible_probe", str(rejected))
                stalled = not (operator_mode or observing) and exploration.needs_revision(job, step, self)
                if stalled:
                    # A model revision may have supplied its first usable candidate.
                    probe = exploration.schedule(job, step, job["position"], session=self, before_repeat=True)
                    if probe:
                        self.log.event(job["id"], "probe_selected", **probe)
                        self._checkpoint(job)
                        continue
                if (supervisor and revision and not operator_request and not observing
                        and recovery.exhausted_read(self, job, prior, step)):
                    # Changing an alias or issuing a new plan does not change
                    # the evidence. Give R a chance to supply a real alternative.
                    prior["unchanged_plans"] = prior.get("unchanged_plans", 0) + 1
                    reason = "This read has already failed. Change the method, view or inputs."
                    self.log.event(job["id"], "repeated_failure", name=step["tool"], reason=reason)
                    return self._finish(job, "RECOVERING", reason)
                if step["tool"] == "replan" or stalled:
                    if not stalled and self._probe_proves_goal(job, facts):
                        # The normal final verifier below still owns the verdict.
                        job["steps"].pop()
                        self.log.event(job["id"], "local_goal_observed", source=job["last"])
                        continue
                    dynamic = supervisor.advisor if supervisor else self.planner
                    if dynamic is None or isinstance(dynamic, LocalPlanner):
                        return self._finish(job, waiting, "replan requires a planner that can revise the plan.")
                    reason = "observation available"
                    if stalled:
                        reason = job["probe_guidance"]["instruction"]
                        self.log.event(job["id"], "probe_revision", **job["probe_guidance"])
                        failure = recovery.make_failure(job, self.catalog, step, "stalled_observation", None)
                        failure.update(strategy_hint=reason)
                        job["failure"] = failure
                        self.log.event(job["id"], "failure", **failure)
                        return self._step_failure(job, reason, supervisor)
                    paused = self._plan(job, reason, planner=dynamic, managed=bool(supervisor),
                                        purpose="main")
                    if paused:
                        return paused
                    continue
                name = step.get("as", step["tool"])
                if step["tool"] == "remember":
                    name = step["args"]["name"]
                estimates = []
                job.pop("failure_origin", None)
                child = job.get("operator_scope", {}).get("review_child") if operator_mode == "once" else None
                calls_before = job.get("calls", 0)
                started = monotonic()
                try:
                    if child:
                        from harness.grasp.holding_reports import review_child
                        value, error = review_child(self, job, child)
                    else:
                        until = prior.get("resume_origin", prior.get("origin"))
                        frozen = plan_guard.receipt_arguments(job, path, step) if recovering_write else None
                        guard = observation_only(self, until=until if frozen is None else None) if observing else nullcontext()
                        from harness.perception.instance_recovery import instance_reviewer
                        with guard, instance_reviewer(supervisor.advisor if supervisor else self.planner):
                            if frozen is None and step["tool"] not in ("create_skill", "create_tool"):
                                step = store.prepare(step)
                            if not observing and step["tool"] != "stop_motion":
                                plan_guard.check_inputs(self, job, step)
                                if phase_inputs := phase.require_action(self, job, step):
                                    step = dict(step, depends_on=[*step.get("depends_on", []), *phase_inputs])
                                plan_guard.check_requested_step(self, job, step, path)
                                store.begin_refresh(name, step)
                            with plan_guard.prepared(self, job, step, facts) if not observing else nullcontext():
                                call = step if frozen is None else dict(step, args=frozen)
                                value, error = batch.run(self, job, call, facts, name, estimates,
                                                         exact=bool(operator_mode or observing))
                except (StaleCheckpoint, ActionInterrupted, Unresolved, MotionLocked, BudgetSpent):
                    raise
                except Exception as exc:
                    value, error = None, f"{type(exc).__name__}: {exc}"
                finally:
                    from harness.operator.parameter_policy import consume_once
                    if job.get("calls", 0) > calls_before:
                        consume_once(job, path)
                        if child:
                            consume_once(job, child["path"])
                pending = self.log.outstanding(self.cell.id, job["id"])
                if pending:
                    # Hold the cursor at the unconfirmed command. Re-entry will
                    # reuse a COMPLETED receipt or repeat only a confirmed NOT_SENT.
                    return self._finish(job, "RECONCILE", f"{pending['state']} action {pending['id']}")
                if child and not error:
                    message = ("Close candidate restored." if child.get("phase") == "close"
                               else "Holding evidence restored.") + " The parent operation remains pending."
                    job.pop("operator_scope", None)
                    job.pop("failure", None)
                    job["operator_update"].update(decision="reviewed", message=message)
                    self.log.event(job["id"], "operator_command", **job["operator_update"])
                    return self._finish(job, "WAITING_INPUT", message, operator_reply=True, step_completed=True)
                resolved = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
                writes = resolved in self.catalog.specs and self.resolve(resolved)["writes"]
                epoch = self.log.latest_action(job["cell"])
                if estimates:
                    exploration.observe_batch(job, step, estimates, error, epoch=epoch)
                else:
                    exploration.observe(job, step, value, error, writes=writes, epoch=epoch)
                if step.get("local_probe") or step["tool"] in probe_contract.PROBES:
                    self._probe_feedback(job, step, value, error, path, started)
                if error:
                    if error.startswith("NotDispatched: reobserve"):
                        return self._finish(job, "WAITING_INPUT", error)
                    if (step["tool"] in ("check_quality", "verify_view", "inspect", "inspect_region")
                            or step["tool"] == "find_object" and step.get("args", {}).get("criteria")
                            or estimates and isinstance(value, dict) and value.get("ok") is False
                            or error.startswith("QualityGap:")):
                        job.setdefault("quality_hold", deepcopy(step))
                    store.fail(name)
                    job["failure"] = recovery.make_failure(job, self.catalog, step, error, value)
                    if job.get("human_advice"):
                        reconcile_advice(job, self.log.actions(job["id"]), session=self)
                    key = recovery.read_key(self, job, step)
                    if key:
                        previous = prior.get("read_attempts", 0) if prior.get("read_key") == key else 0
                        job["failure"].update(read_key=key, read_attempts=previous + 1)
                    if child and prior.get("step") == step:
                        # The read-only review is outside the parent's invocation tree.
                        # Resume the parent only after its original failing child passes.
                        job["failure"]["resume_origin"] = prior.get("resume_origin", prior.get("origin"))
                    request = None if operator_mode else tool_request(self, job, resolved)
                    if request:
                        job["failure"]["tool_request"] = request
                        self.log.event(job["id"], "tool_request", **request)
                    dispatched = has_dispatch(job, self.log.actions(job["id"]))
                    if (operator_mode or observing or dispatched) and prior.get("step") == step:
                        initial = prior.get("initial_observation") or prior.get("observation")
                        if (isinstance(initial, dict) and
                                (not isinstance(value, dict) or initial.get("last_action_id") == value.get("last_action_id"))):
                            job["failure"]["initial_observation"] = initial
                    self.log.event(job["id"], "failure", **job["failure"])
                    if operator_mode or observing or dispatched:
                        from harness.resilience.recovery_review import describe_failure
                        return self._step_failure(job, describe_failure(error, value), supervisor)
                    probe = exploration.schedule(job, step, job["position"], retry=True, session=self)
                    if probe:
                        self.log.event(job["id"], "probe_selected", **probe)
                        self._checkpoint(job)
                        continue
                    return self._step_failure(job, error, supervisor)
                if step.get("local_probe") or (job.get("quality_hold") and step["tool"] == "probe_view"):
                    # Changing viewpoint does not satisfy the original criterion.
                    # Remeasure its read-only dependencies before retrying it.
                    if job.get("quality_hold"):
                        store.request_fresh(job["quality_hold"])
                    elif job["position"] + 1 < len(job["steps"]):
                        store.request_fresh(job["steps"][job["position"] + 1])
                elif recovery.quality_satisfied(job, step):
                    job.pop("quality_hold", None)
                alias = step["tool"] == "remember"
                store.publish(name, value, step, path_of(job), alias=alias,
                              method=job["fact_tools"].get(name))
                if alias and step.get("as") and step["as"] != name:
                    link = dict(tool="remember", args=dict(name=step["as"], value="$" + name))
                    store.publish(step["as"], value, link, path_of(job), alias=True)
                if job.get("reobserve") and not writes:
                    row = job.get("observation_sources", {}).get(name, {})
                    device = job["interrupted_device"]
                    same_arm = (row.get("kind") == "feedback" and isinstance(value, dict)
                                and (value.get("arm") == device or device in value))
                    if same_arm or row.get("kind") == "frame":
                        job["reobserved_version"] = job["version"]
                        job.pop("reobserve")
                job["last"] = name
                from harness.operator.parameter_policy import finish_step
                finish_step(job, path)
                job["position"] += 1
                if step.get("local_probe"):
                    job.pop("failed_computations", None)
                if job.get("human_advice"):
                    reconcile_advice(job, self.log.actions(job["id"]), session=self)
                if boundary := phase.boundary(self, job, step, value):
                    job.pop("failure", None)
                    job["phase_boundary"] = boundary
                    self.log.event(job["id"], "phase_boundary", path=path, **boundary)
                    return self._finish(job, "WAITING_INPUT", boundary["message"], step_completed=True)
                probe = None
                if not (operator_mode or observing or observe_path or phase.advance(self, job, facts)):
                    probe = exploration.schedule(job, step, job["position"], session=self)
                if probe:
                    self.log.event(job["id"], "probe_selected", **probe)
                recovery.resolve_incident(job, step)
                if writes and epoch != job.get("answered_question", {}).get("epoch"):
                    job.pop("answered_question", None)
                job.pop("failure", None)
                self.log.event(job["id"], "progress", tool=step["tool"], completed=job["position"],
                               planned=len(job["steps"]), requests=job.get("requests", 0),
                               calls=job.get("calls", 0))
                if operator_mode == "execute" and job.get("operator_scope", {}).get("continue_after_review"):
                    job["operator_update"]["completed_instruction"] = (
                        f"The operator's 'recheck and continue' was handled at {path}. "
                        "Continue only unfinished work. Never repeat the completed lift.")
                if operator_mode == "once" and job["position"] == len(job["steps"]):
                    # A negative final predicate must not grant R a new motion
                    # after the operator requested just one step.
                    job["operator_scope"]["verification"] = True
                else:
                    job.pop("operator_scope", None)
                self.recovery_frames.pop(job["id"], None)
                if operator_mode == "once" and job["position"] < len(job["steps"]):
                    message = f"{step['tool']} completed."
                    if (step["tool"] == "probe_lift" and value.get("held") is True
                            and value.get("measurement", {}).get("revalidated")):
                        from harness.resilience.recovery_review import describe_failure
                        message = describe_failure("Holding evidence restored. The lift was not repeated.",
                                                   value["measurement"])
                    return self._finish(job, "WAITING_INPUT", message + " Remaining steps are pending.",
                                        operator_reply=True, step_completed=True)
                self._checkpoint(job)
                tail = job["steps"][job["position"]:]
                if not tail or tool_stage(self.catalog, step["tool"]) != tool_stage(self.catalog, tail[0]["tool"]):
                    indexing.schedule(self, job)
                operator_mode = None
            pending = self.log.outstanding(self.cell.id, job["id"])
            if pending:
                return self._finish(job, "RECONCILE", f"{pending['state']} action {pending['id']}")
            advisor = supervisor.advisor if supervisor else self.planner
            if job.get("plan_purpose") == "maintenance":
                parent = job.pop("return_plan")
                job["plan_purpose"] = "continuation"
                job["plan_source"] = parent.get("source")
                job["suspended_plan"] = parent
                parent["same_epoch"] = parent["epoch"] == self.log.latest_action(job["cell"])
                parent["instruction"] = ("Cleanup completed. Continue the unfinished goal using current facts and "
                                         "existing receipts. Recheck dependencies before proposing further steps.")
                self.log.event(job["id"], "maintenance_complete", parent=parent["path"],
                               version=parent["version"], completed=job["position"])
                # Never authorize a stale parent write. Rebind the remainder from
                # current facts and immutable receipts at a planning boundary.
                job["steps"].append(dict(tool="replan", args={}))
                self._checkpoint(job)
                if advisor is None or isinstance(advisor, LocalPlanner):
                    return self._finish(job, "WAITING_INPUT", "Cleanup completed. Original work remains pending.",
                                        step_completed=True)
                return self._drive(job, supervisor=supervisor, revision=advisor)
            if job.get("reobserve"):
                return self._finish(job, "WAITING_INPUT", "Read feedback on the interrupted arm or capture a fresh frame.")
            if job.get("quality_hold"):
                return self._finish(job, waiting, "The original quality check is still outstanding.")
            return self._verify(job, facts, advisor, review, store)
        except StaleCheckpoint:
            # Another executor now owns this checkpoint. Never save the losing copy.
            return self._result(self.log.load(job["id"]))
        except ActionInterrupted as exc:
            self._invalidate_interrupted(job, exc.receipt)
            return self._finish(job, "WAITING_INPUT", str(exc))
        except Unresolved as exc:
            return self._finish(job, "RECONCILE", str(exc))
        except MotionLocked as exc:
            return self._finish(job, "SAFETY_HOLD", str(exc))
        except BudgetSpent as exc:
            job["exhausted"] = exc.key
            self.log.event(job["id"], "budget_exhausted", key=exc.key, reason=str(exc))
            from harness.grasp.holding_reports import pending_report
            return self._finish(job, "WAITING_INPUT", str(exc), step_completed=bool(pending_report(self, job)))
        except Exception as exc:
            if supervisor or hasattr(exc, "_fpma_planning"):
                return self._exception(job, exc, supervisor)
            return self._finish(job, review, f"{type(exc).__name__}: {exc}")

    def _exception(self, job, exc, supervisor):
        job.pop("planning", None)
        origin = getattr(exc, "_fpma_planning", {})
        stage = "planning" if origin or isinstance(exc, InvalidPlan) else "tool"
        diagnostic = getattr(exc, "diagnostic", {})
        category = diagnostic.get("category", type(exc).__name__)
        message = str(exc) if isinstance(exc, InvalidPlan) else f"{type(exc).__name__}: {exc}"
        if isinstance(exc, ImagePayloadTooLarge):
            message = f"Image delivery failed. {exc}"
        previous = job.get("failure", {})
        identity = exploration.digest([stage, "request" if origin else category,
                                       self.log.latest_action(job["cell"]), job.get("position")])
        # A provider outage during an existing repair must not mint a new
        # tool allowance or authorize replacement of a partially sent action.
        if previous.get("incident_id") and (origin.get("purpose") == "repair" or
                                            previous.get("request_failed") and origin.get("review_only")):
            failure = previous
            failure["request_error"] = message
        else:
            failure = dict(error=message, recovery_stage=stage, category=category, incident_id=identity,
                           owner=["request", stage], origin=origin)
        failure.update(diagnostic=diagnostic, request_failed=True)
        if origin.get("review_only"):
            failure["assessment_attempted"] = True
        if origin.get("purpose") == "repair" and (isinstance(exc, OSError) or
                                                    message.startswith("RuntimeError: Model connection failed")) and not diagnostic:
            failure["provider_unavailable"] = "repair_service_offline"
        elif isinstance(exc, ImagePayloadTooLarge) or category in ("unsupported_parameter", "credentials_or_quota"):
            failure["provider_unavailable"] = category
        elif origin and job.get("compact_request"):
            failure["provider_unavailable"] = "rejected_after_repair"
        elif origin and not isinstance(exc, InvalidPlan):
            job["compact_request"] = True
        recovery.mark_contract_failure(job, failure, exc)
        job["failure"] = failure
        self.log.event(job["id"], "failure", **failure)
        if supervisor:
            return self._finish(job, "RECOVERING", message)
        if isinstance(self.planner, ModelPlanner) or (isinstance(exc, probe_contract.ProbeContractError)
                and not isinstance(self.planner, LocalPlanner)):
            from harness.resilience.supervision import Supervisor
            handler = Supervisor(self, wait=False, advisor=self.planner)
            return handler._recover(job, self._finish(job, "RECOVERING", message))
        return self._finish(job, "WAITING_INPUT", message)


def run_task(request, context, **kwargs):
    return ToolSession(context, **kwargs).run_task(request)
