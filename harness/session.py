"""Platform-neutral R/E loop. Jobs own their plans, world facts and progress."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from uuid import uuid4

from .catalog import substitute
from .cell import ROOT
from .execution import Invocation
from . import completion, exploration
from .observations import references, transient
from .journal import Journal, MotionLocked, Unresolved, compact
from .planning import InvalidPlan, JsonModel, LocalPlanner, ModelPlanner
from .progress import BudgetSpent, charge, estimate, limits, reasoning, stage_of
from .recovery import alternatives, common_prefix, has_dispatch, keep_quality_check, path_of
from .tools import build_catalog
from .verification import TaskResult, gaps_of, proposed_rule, verify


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


class ToolSession:
    def __init__(self, cell, *, journal=None, planner=None, catalog=None,
                 on_pause=None, verifiers=None, library=None, review_model=None, planner_mode=None):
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
        self.pending_images = {}
        self.memory = {}
        self.active_job_id = None

    def create_skill(self, **definition):
        return self.catalog.skill({"version": "1.0.0", **definition})

    def search(self, query="", *, resolve=False):
        describe = self.resolve if resolve else self.catalog.describe
        return [describe(s.name) for s in self.catalog.search(query)]

    def resolve(self, name):
        return self.catalog.resolve(name, self.cell.inventory, backend=self.cell.backend)

    def _create(self, task):
        job = dict(id=uuid4().hex, cell=self.cell.id, task=compact(task),
                   planner_mode=self.planner_mode, status="RUNNING", version=0, steps=[], outline=[], position=0,
                   facts={}, sources={}, evidence={}, captures=0, replans=0,
                   definitions=deepcopy(self.catalog.definitions),
                   manifest={s.name: s.version for s in self.catalog.search()})
        if job["task"].get("completion_criteria"):
            completion.set_criteria(job, job["task"]["completion_criteria"])
        self.log.create(job)
        self.active_job_id = job["id"]
        self.log.event(job["id"], "start", goal=job["task"]["goal"], cell=self.cell.id,
                       devices=list(self.cell.inventory.devices), calibration=self.cell.revision)
        return job

    def call_tool(self, name, /, **args):
        """Interactive, single invocation. Return raw arrays or receipt, no task verdict."""
        job = self._create({"goal": name})
        try:
            value = Invocation(self, job, "direct").invoke(name, args)
        except Unresolved as exc:
            self._finish(job, "RECONCILE", str(exc))
            raise
        except Exception as exc:
            self._finish(job, "FAILED", str(exc))
            raise
        self._finish(job, "RETURNED", "single invocation")
        return value

    def run_task(self, request):
        return self._drive(self._create(request))

    def run(self, brief, **options):
        """Sustained task execution. run_task() remains the nonblocking integration API."""
        from .supervision import Supervisor
        task = {"goal": brief} if isinstance(brief, str) else brief
        return Supervisor(self, **options).start(self._create(task))

    def follow(self, job_id, **options):
        from .supervision import Supervisor
        return self.resume(job_id, supervisor=Supervisor(self, **options))

    def resume(self, job_id, *, supervisor=None):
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
        if job.get("last_action_id"):
            self.last_action_id = job["last_action_id"]
        if "backend_state" in job:
            self.cell.backend.restore(job["backend_state"])
        self.log.signal(job_id, "")
        if job.get("human_budget_blocked") and supervisor is None:
            from .supervision import Supervisor
            supervisor = Supervisor(self, wait=False, advisor=None)
        if not (supervisor and job.get("question") and limits(job)["human"] is not None):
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

    def _plan(self, job, reason="", *, planner=None, managed=False, review_only=False):
        planner = planner or self.planner
        actions = self.log.actions(job["id"])
        job["confirmed_actions"] = completion.confirmed(actions)
        done = job["steps"][:job["position"]]
        history = dict(facts=deepcopy(job["facts"]), previous=deepcopy(job["outline"]), reason=reason,
                       reference_outline=deepcopy(job.get("reference_outline", [])),
                       advice=job.get("advice"), actions=actions, completed=done,
                       failure=job.get("failure"), remaining=job["steps"][job["position"]:])
        if self.pending_images.get(job["id"]) and isinstance(planner, ModelPlanner):
            constraints = job["task"].get("constraints", {})
            if constraints.get("allow_image_upload", self.cell.config["platform"] != "piper"):
                history["images"] = self.pending_images[job["id"]]
            else:
                self.pending_images.pop(job["id"], None)
                history["images_withheld"] = True
        job["planning"] = ("local" if isinstance(planner, LocalPlanner) else
                           "operator" if getattr(planner, "operator", False) is True else "model")
        if job["planning"] == "model":
            try:
                charge(job, "requests")
            except BudgetSpent:
                if job.get("advice"):
                    job["pending_advice"] = job.pop("advice")
                raise
            sources = completion.available(self, job, history.get("images", ()))
            job["observed_effects"] = completion.current_effects(job, sources)
            history["completion"] = dict(criteria=completion.criteria(job), review_only=review_only,
                                         evidence=sources, unimplemented=job.get("missing_verifiers", []))
            history.update(progress=reasoning(job, review_only=review_only), repairs=deepcopy(job.get("repairs", {})))
            history["budget"] = {k: {"used": job.get(k, 0), "limit": v}
                                 for k, v in limits(job).items()}
            self.log.event(job["id"], "reasoning_request", **history["progress"])
        job.pop("advice", None)
        if job["planning"] == "model":
            self._checkpoint(job)
        specs = self.search(resolve=job["planning"] == "model" or bool(job["task"].get("required_effects")))
        if job["planning"] == "model":
            history["probes_tried"] = len(job.get("attempted_probes", ()))
            history["stagnation"] = job.get("stagnation")
            history["probe_guidance"] = deepcopy(job.get("probe_guidance"))
            history["last_motion_check"] = deepcopy(job.get("last_motion_check"))
            history["verification_required"] = not bool(job["task"].get("verification"))
        plan = planner.plan(deepcopy(job["task"]), specs, self.cell.inventory, history)
        if "images" in history:
            self.pending_images.pop(job["id"], None)
        steps = plan.get("steps", [])
        if not isinstance(steps, list) or any(
                not isinstance(step, dict) or not isinstance(step.get("tool"), str)
                or not isinstance(step.get("args", {}), dict) for step in steps):
            raise ValueError("规划结果必须是带 tool 和可选 args 的步骤数组")
        if job["planning"] == "model":
            if review_only and steps:
                job.pop("planning", None)
                self.log.event(job["id"], "assessment_rejected", reason="验收轮禁止下发动作")
                return
            rule = None
            if not job["task"].get("verification") and plan.get("verification"):
                try:
                    rule = proposed_rule(plan["verification"])
                except (ValueError, KeyError, TypeError) as exc:
                    raise InvalidPlan(str(exc)) from exc
            if steps and not job["steps"] and plan.get("outline"):
                if plan.get("completion_criteria") and not job.get("completion_criteria"):
                    try:
                        completion.set_criteria(job, plan["completion_criteria"])
                    except ValueError as exc:
                        raise InvalidPlan(str(exc)) from exc
                    self.log.event(job["id"], "completion_criteria", criteria=completion.criteria(job))
                job.setdefault("reference_outline", deepcopy(plan["outline"]))
            if rule:
                job["task"]["verification"] = deepcopy(rule)
                job["generated_rule"] = deepcopy(rule)
                self.log.event(job["id"], "verification_generated", rule=rule)
            if not review_only:
                estimate(job, plan)
                self.log.event(job["id"], "reasoning_estimate", **reasoning(job))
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
            if plan.get("probes") is not None:
                job["probes"] = plan["probes"]
            elif not job["task"].get("probes"):
                job.pop("probes", None)
            # Send the computed package result as part of the next reasoning
            # request. R need not issue a second tool call to receive its value.
            last_barrier = max((i for i, s in enumerate(steps) if s["tool"] == "replan"), default=-1)
            if any(s["tool"] == "package_call" or
                   (s["tool"] == "create_tool" and s.get("args", {}).get("packages"))
                   for s in steps[last_barrier+1:]):
                steps = [*steps, {"tool": "replan"}]
        if not steps:
            # Preserve the old cursor, facts and receipt paths while asking a question.
            question = plan.get("question", "缺少可执行步骤")
            self.log.event(job["id"], "clarification", reason=question)
            return self._finish(job, "RECOVERING" if managed else "WAITING_INPUT", question)
        prefix = common_prefix(done, steps) if reason else 0
        if prefix < len(steps) and steps[prefix]["tool"] == "replan" and reason == "observation available":
            return self._finish(job, "RECOVERING" if managed else "WAITING_INPUT",
                                "修订计划未提出新步骤，请补充建议")
        keep_quality_check(job, steps, prefix)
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
        job["plan_source"] = job["planning"]
        job["version"] += 1
        job.update(steps=steps, position=prefix, paths=paths, outline=plan.get("outline", []))
        job.pop("planning", None)
        usage = getattr(getattr(planner, "model", None), "usage", None)
        self.log.event(job["id"], "plan", version=job["version"], plan=plan, reason=reason,
                       reused_steps=prefix, usage=usage if isinstance(usage, dict) else None)
        self._checkpoint(job)

    def _checkpoint(self, job):
        if hasattr(self.cell.backend, "snapshot"):
            job["backend_state"] = self.cell.backend.snapshot()
        self.log.save(job)

    def _result(self, job):
        return TaskResult(job["id"], job["status"], job.get("reason", ""), job["version"],
                          compact(job["facts"]), tuple(self.log.actions(job["id"])), job.get("question"))

    def _finish(self, job, status, reason):
        job.update(status=status, reason=reason)
        if status == "WAITING_INPUT":
            job.pop("advice", None)
            job["question"] = uuid4().hex
            try:
                charge(job, "human")
            except BudgetSpent as exc:
                # Keep the original question and any other exhausted dimension.
                # This token is for quota management only, never a user callback.
                job["human_budget_blocked"] = True
                job["deferred_question"] = reason
                job["reason"] = reason = str(exc)
                self.log.event(job["id"], "budget_exhausted", key="human", reason=reason)
            else:
                self.log.event(job["id"], "human_request", count=job["human"], question=job["question"])
        # This is a checkpointed supervisor phase, not a terminal failure.
        if status in ("RECOVERING", "WAITING_INPUT", "RECONCILE", "SAFETY_HOLD"):
            phase = {"RECOVERING": "LOCAL_OR_R", "WAITING_INPUT": "HUMAN",
                     "RECONCILE": "FEEDBACK", "SAFETY_HOLD": "LOCKED"}[status]
            if status == "WAITING_INPUT" and job.get("human_budget_blocked"):
                phase = "BUDGET"
            self.log.event(job["id"], "recovery_state", phase=phase, position=job["position"], reason=reason)
        if status in ("SUCCEEDED", "CANCELLED"):
            from .review import complete
            if hasattr(self.cell.backend, "snapshot"):
                job["backend_state"] = self.cell.backend.snapshot()
            complete(self, job, model=self.review_model)
            self.pending_images.pop(job["id"], None)
        else:
            self._checkpoint(job)
            self.log.event(job["id"], "result", status=status, reason=reason)
        result = self._result(job)
        if status == "WAITING_INPUT" and self.on_pause and not job.get("human_budget_blocked"):
            try:
                response = self.on_pause(result)
                if isinstance(response, dict) and isinstance(response.get("advice"), str):
                    self.log.advise(job["id"], result.version, result.question_id, response["advice"])
            except Exception as exc:
                self.log.event(job["id"], "callback_error", error=str(exc))
        return result

    def _restore_inputs(self, job, step, facts, stale):
        for key in references(step.get("args", {})):
            if key not in stale:
                continue
            source = job["sources"][key]
            stale.remove(key)
            self._restore_inputs(job, source["step"], facts, stale)
            self.log.event(job["id"], "recovery", reason="new_frame_required",
                           strategy="refresh_input", variable=key)
            value, error = self._run_step(job, source["step"], facts, source["path"], output_key=key)
            if error:
                raise LookupError(error)
            facts[key] = value
            job["facts"][key] = compact(value)

    def _run_step(self, job, step, facts, path=None, *, estimates=None, output_key=None):
        name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
        roles = self.cell.inventory.bind(step.get("roles", {}))
        bindings = {**self.memory, **facts, "roles": roles, "task": job["task"]}
        args = step.get("args", {})
        if name not in ("create_skill", "create_tool") or args.get("packages"):
            args = substitute(args, bindings)
        prefix = path or path_of(job)
        options = alternatives(self.catalog, name, args, self.cell.inventory, step.get("alternatives", []))
        error = ""
        result = None
        budget = job["task"].get("budget", {})
        for i, (method, kwargs) in enumerate(options):
            if i:
                if i >= budget.get("max_read_methods", 4) or i > budget.get("max_recoveries", 5):
                    break
                if self.resolve(method)["writes"] or self.resolve(name)["writes"]:
                    break
                self.log.event(job["id"], "recovery", reason=error, camera=kwargs.get("camera"),
                               path=prefix, strategy="next_observation", method=method)
            try:
                collect = (method == "run_recipe" or method in self.catalog.definitions
                           and not self.resolve(method)["writes"])
                result = Invocation(self, job, prefix, estimates=estimates if collect else None).invoke(method, kwargs)
                gaps = gaps_of(result)
                if not gaps:
                    if output_key is not None:
                        job.setdefault("fact_tools", {})[output_key] = method
                        completion.record(self, job, output_key, step, method, result)
                    return result, ""
                error = ", ".join(gaps)
            except (Unresolved, MotionLocked, BudgetSpent):
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        return result, error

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

    def _verify(self, job, facts, advisor, review):
        """Run every applicable local predicate before considering a read-only R judgement."""
        from .verification import generated_source_gaps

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
                gaps, missing = completion.local_checks(rule, self.verifiers, facts, last, job["evidence"])
            job["missing_verifiers"] = missing
            assessment = job.pop("assessment", None)
            if gaps or not (assessment or completion.needs_review(job, rule, missing, completion.available(self, job))):
                break
            gaps = completion.prerequisites(job, actions)
            if gaps:
                break
            if assessment:
                break
            images = self.pending_images.get(job["id"], ())
            if not job["task"].get("constraints", {}).get("allow_image_upload", self.cell.config["platform"] != "piper"):
                images = ()
            if not completion.available(self, job, images):
                gaps = ["missing_fresh_observation"]
                break
            if asked or advisor is None or isinstance(advisor, LocalPlanner):
                gaps = ["缺少可执行的 verification 或基于现场证据的 R 逐项验收"]
                break
            # Reuse the same budget, checkpointing, image permission and transport as planning.
            # One request at most here. New observations/actions require normal recovery.
            self._plan(job, "请依据实际观测逐项复核原始目标", planner=advisor, review_only=True)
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
                       if row["after_action"] == epoch and row["calibration"] == self.cell.revision
                       and job.get("observation_sources", {}).get(key) == row}
            gaps = completion.assessment_gaps(job, assessment["result"], sources)
        signal = self.log.load(job["id"])["signal"]
        if signal:
            return self._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
        pending = self.log.outstanding(self.cell.id, job["id"])
        if pending:
            return self._finish(job, "RECONCILE", f"{pending['state']} action {pending['id']}")
        self.log.event(job["id"], "verification", rule=rule, gaps=gaps, missing=missing,
                       criteria=completion.criteria(job))
        if gaps:
            job["failure"] = dict(error=", ".join(gaps), recovery_stage="verification",
                                  observation=compact(last), rule=rule,
                                  assessment_attempted=asked or bool(assessment))
            if assessment:
                job["failure"]["assessment"] = assessment["result"]
            return self._finish(job, review, ", ".join(gaps))
        job["pending_criteria"] = []
        job.pop("failure", None)
        return self._finish(job, "SUCCEEDED", "验收条件已满足")

    def _drive(self, job, resumed=False, *, supervisor=None, revision=None):
        waiting = "RECOVERING" if supervisor else "WAITING_INPUT"
        review = "RECOVERING" if supervisor else "REVIEW"
        job.pop("planning", None)
        job["status"] = "RUNNING"
        self._checkpoint(job)
        facts = dict(job["facts"])
        stale = set(job["sources"]) if resumed else set()
        if resumed and not revision and job["position"] == len(job["steps"]) and job["steps"]:
            # A missing goal observation can be refreshed without repeating an action.
            last = job["steps"][-1]
            if last["tool"] in self.catalog.specs and not self.resolve(last["tool"])["writes"]:
                job["position"] -= 1
        try:
            if resumed and self.log.outstanding(self.cell.id, job["id"]):
                from .action_feedback import refresh_pending
                pending = refresh_pending(self, job)
                if pending and pending.state == "IN_FLIGHT":
                    return self._finish(job, "RECONCILE", f"IN_FLIGHT action {pending.action_id}")
            if revision or not job["steps"] or (not supervisor and resumed and job.get("advice")
                                    and not isinstance(self.planner, LocalPlanner)
                                    and not has_dispatch(job, self.log.actions(job["id"]))):
                paused = self._plan(job, job.get("reason", ""), planner=revision, managed=bool(supervisor))
                if paused:
                    return paused
            while job["position"] < len(job["steps"]):
                signal = self.log.load(job["id"])["signal"]
                if signal:
                    return self._finish(job, "CANCELLED" if signal == "cancel" else "PAUSED", signal)
                step = job["steps"][job["position"]]
                stalled = exploration.needs_revision(job, step, self)
                if stalled:
                    # A model revision may have supplied its first usable candidate.
                    probe = exploration.schedule(job, step, job["position"], session=self, before_repeat=True)
                    if probe:
                        self.log.event(job["id"], "probe_selected", **probe)
                        self._checkpoint(job)
                        continue
                if step["tool"] == "replan" or stalled:
                    if not stalled and self._probe_proves_goal(job, facts):
                        # The normal final verifier below still owns the verdict.
                        job["steps"].pop()
                        self.log.event(job["id"], "local_goal_observed", source=job["last"])
                        continue
                    dynamic = supervisor.advisor if supervisor else self.planner
                    if dynamic is None or isinstance(dynamic, LocalPlanner):
                        return self._finish(job, waiting, "replan 需要可修订的规划器")
                    reason = "observation available"
                    if stalled:
                        reason = job["probe_guidance"]["instruction"]
                        self.log.event(job["id"], "probe_revision", **job["probe_guidance"])
                    paused = self._plan(job, reason, planner=dynamic, managed=bool(supervisor))
                    if paused:
                        return paused
                    continue
                name = step.get("as", step["tool"])
                if step["tool"] == "remember":
                    name = step["args"]["name"]
                estimates = []
                try:
                    if step["tool"] not in ("create_skill", "create_tool"):
                        self._restore_inputs(job, step, facts, stale)
                    value, error = self._run_step(job, step, facts, estimates=estimates, output_key=name)
                except (Unresolved, MotionLocked, BudgetSpent):
                    raise
                except Exception as exc:
                    value, error = None, f"{type(exc).__name__}: {exc}"
                pending = self.log.outstanding(self.cell.id, job["id"])
                if pending:
                    # Hold the cursor at the unconfirmed command. Re-entry will
                    # reuse a COMPLETED receipt or repeat only a confirmed NOT_SENT.
                    return self._finish(job, "RECONCILE", f"{pending['state']} action {pending['id']}")
                resolved = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
                writes = resolved in self.catalog.specs and self.resolve(resolved)["writes"]
                epoch = self.log.latest_action(job["cell"])
                if estimates:
                    for method, args, measurement, gap in estimates:
                        exploration.observe(job, dict(step, tool=method, args=args), measurement, gap or error, epoch=epoch)
                else:
                    exploration.observe(job, step, value, error, writes=writes, epoch=epoch)
                if error:
                    if (step["tool"] in ("check_quality", "verify_view", "inspect", "inspect_region")
                            or step["tool"] == "find_object" and step.get("args", {}).get("criteria")
                            or estimates and isinstance(value, dict) and value.get("ok") is False
                            or error.startswith("QualityGap:")):
                        job["quality_hold"] = deepcopy(step)
                    facts.pop(name, None)
                    job["facts"].pop(name, None)
                    job["sources"].pop(name, None)
                    stage = "vision" if error.startswith("QualityGap:") else stage_of(job, self.catalog)
                    previous = job.get("failure", {})
                    repeated = previous.get("same_error", 0) if previous.get("error") == error else 0
                    job["failure"] = dict(step=step, error=error, observation=compact(value),
                                          recovery_stage=stage, same_error=repeated+1,
                                          severity="strict" if repeated else "warning")
                    self.log.event(job["id"], "failure", **job["failure"])
                    probe = exploration.schedule(job, step, job["position"], retry=True, session=self)
                    if probe:
                        self.log.event(job["id"], "probe_selected", **probe)
                        self._checkpoint(job)
                        continue
                    budget = job["task"].get("budget", {})
                    if supervisor or has_dispatch(job, self.log.actions(job["id"])):
                        # Re-enter this exact invocation tree on resume so every completed
                        # write is represented by its receipt, even inside a nested skill.
                        return self._finish(job, waiting, error)
                    if not isinstance(self.planner, LocalPlanner) and job["replans"] < budget.get("replans", 1):
                        job["replans"] += 1
                        paused = self._plan(job, error)
                        if paused:
                            return paused
                        continue
                    return self._finish(job, waiting, error)
                if step.get("local_probe"):
                    # Changing viewpoint does not satisfy the original criterion.
                    # Remeasure its read-only dependencies before retrying it.
                    stale.update(k for k, src in job["sources"].items()
                                 if not self.resolve(src["step"]["tool"])["writes"])
                else:
                    job.pop("quality_hold", None)
                stale.discard(name)
                # A standalone quality check needs new measurements on retry even
                # when its input was a compact scalar summary, not a pixel array.
                if transient(value) or (not writes and
                        (self.catalog.specs[resolved].observation or
                         estimates or resolved in exploration.ESTIMATES or resolved == "mask_stats")):
                    job["sources"][name] = dict(step=step, path=path_of(job))
                else:
                    job["sources"].pop(name, None)
                facts[name] = value
                job["facts"][name] = compact(value)
                if step["tool"] == "remember" and step.get("as"):
                    facts[step["as"]] = value
                    job["facts"][step["as"]] = compact(value)
                    if step["as"] != name:
                        job["fact_tools"][step["as"]] = "remember"
                        job["observation_sources"].pop(step["as"], None)
                job["last"] = name
                job["position"] += 1
                if step.get("local_probe"):
                    self.log.event(job["id"], "probe_feedback", probe=step["tool"], observation=compact(value))
                    job.pop("failed_computations", None)
                probe = exploration.schedule(job, step, job["position"], session=self)
                if probe:
                    self.log.event(job["id"], "probe_selected", **probe)
                job.pop("failure", None)
                self.log.event(job["id"], "progress", tool=step["tool"], completed=job["position"],
                               planned=len(job["steps"]), requests=job.get("requests", 0),
                               calls=job.get("calls", 0))
                self._checkpoint(job)
            pending = self.log.outstanding(self.cell.id, job["id"])
            if pending:
                return self._finish(job, "RECONCILE", f"{pending['state']} action {pending['id']}")
            advisor = supervisor.advisor if supervisor else self.planner
            return self._verify(job, facts, advisor, review)
        except Unresolved as exc:
            return self._finish(job, "RECONCILE", str(exc))
        except MotionLocked as exc:
            return self._finish(job, "SAFETY_HOLD", str(exc))
        except InvalidPlan as exc:
            job.pop("planning", None)
            job["failure"] = dict(error=str(exc), recovery_stage="planning")
            self.log.event(job["id"], "failure", **job["failure"])
            return self._finish(job, waiting, str(exc))
        except BudgetSpent as exc:
            job["exhausted"] = exc.key
            self.log.event(job["id"], "budget_exhausted", key=exc.key, reason=str(exc))
            return self._finish(job, "WAITING_INPUT", str(exc))
        except Exception as exc:
            return self._finish(job, review, f"{type(exc).__name__}: {exc}")


def run_task(request, context, **kwargs):
    return ToolSession(context, **kwargs).run_task(request)
