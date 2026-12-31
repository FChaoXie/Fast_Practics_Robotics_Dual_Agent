"""Session-local invocation tree. Every nested tool shares the job and the journal."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import time
from uuid import uuid4

import numpy as np

from harness.planner.exploration import ESTIMATES
from harness.operator.directives import conflict
from harness.validation.verification import SkillResult, gaps_of
from harness.skills.compat_tools import image_upload_allowed, record_artifacts, validate_frame_sources
from harness.runtime.observations import frame_metadata
from harness.planner.progress import calculation_key, charge, limits
from harness.runtime.journal import ActionInterrupted, INTERRUPTED_STATES, MotionLocked, Unresolved
from harness.registry.tool_contracts import NON_REPEATABLE
from harness.motion.action_feedback import MotionCheckGap, needs_dispatch_guard, needs_inter_arm, prepare, record_dispatch, refresh


@contextmanager
def observation_only(session, *, until=None, independent=False):
    """Allow an original composite to continue only after its failed child succeeds."""
    previous = getattr(session, "observation_only", False)
    previous_independent = getattr(session, "_independent_observations", False)
    session._independent_observations = previous_independent or independent
    target = getattr(session, "_observation_until", None)
    session.observation_only = True
    # An inner review can never release its enclosing restriction.
    session._observation_until = ((until.get("path"), until.get("tool"))
                                  if not previous and isinstance(until, dict) else None)
    try:
        yield
    finally:
        session.observation_only = previous
        session._independent_observations = previous_independent
        session._observation_until = target


def _remember_keyframe(ctx, frame):
    """Keep two recent RGB exposures in memory for review, without depth or disk I/O."""
    if not isinstance(frame, dict) or not image_upload_allowed(ctx.job, ctx.cell):
        return
    rgb, info = frame.get("rgb"), frame_metadata(frame)
    if (not info or info.get("stale") or not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size):
        return
    frames = ctx.session.recovery_frames.setdefault(ctx.job["id"], {})
    key = info["frame_id"]
    frames.pop(key, None)
    frames[key] = dict(info, id=uuid4().hex, kind="image", source="observation_recovery",
                       shape=list(rgb.shape), dtype="uint8", rgb=rgb.copy())
    if len(frames) > 2:
        frames.pop(next(iter(frames)))


class NotDispatched(Exception):
    pass


class QualityGap(Exception):
    """A fresh pre-motion observation was requested and did not pass."""


class Invocation:
    def __init__(self, session, job, path, *, estimates=None, search_scope=None):
        self.session, self.cell = session, session.cell
        self.job, self.path = job, path
        self.estimates = estimates
        self.search_scope = search_scope
        self.child = 0
        self.dispatch = {}

    def event(self, kind, **fields):
        self.session.log.event(self.job["id"], kind, **fields)

    def submit(self, device, name, args):
        self.dispatch = dict(device=device, operation=name)
        replay_only = getattr(self.session, "observation_only", False)
        if replay_only and not self.session.log.has_receipt(self.job["id"], self.path):
            raise NotDispatched(f"observation_only: no completed receipt for {name} at {self.path}")
        if name != "stop_motion":
            # A registered context handler can submit a primitive directly.
            issue = conflict(self.session.catalog, self.job, name, args=args,
                             target_id=(self.search_scope or {}).get("target_id"), path=self.path)
            if issue:
                raise NotDispatched(issue)
            if self.job.get("execution_profile") != self.cell.execution_profile():
                raise NotDispatched("execution_profile_changed")
            if self.job.get("reobserve") or self.job.get("reobserved_version") == self.job["version"]:
                raise NotDispatched("reobserve first and issue a new plan after the observation")
            required = self.job["task"].get("constraints", {}).get("required_capabilities", [])
            if required:
                from harness.motion.contact_effects import providers
                if not isinstance(required, list):
                    raise NotDispatched("required_capabilities must be an array")
                for role in required:
                    if role not in ("guarded_contact", "contact_preview") or device not in providers(
                            self.cell.inventory, self.cell.backend, role):
                        raise NotDispatched(f"missing_capability: {role} for {device}")
            guard = self.job["task"].get("constraints", {}).get("quality_before_motion")
            if guard is not None and not self.session.log.has_receipt(self.job["id"], self.path):
                if self.session.log.motion_lock(self.cell.id):
                    raise MotionLocked("The workcell is locked. An operator must check its state.")
                if not isinstance(guard, dict) or not guard.get("criteria"):
                    raise QualityGap("quality_before_motion requires explicit criteria")
                step = dict(tool="inspect", args=guard)
                value, error = self.session._run_step(self.job, step, {}, self.path + ".quality")
                self.event("quality_gate", operation=name, observation=value, error=error)
                if error:
                    gap = QualityGap(error)
                    if self.job.get("failure_origin"):
                        gap._fpma_origin = dict(self.job["failure_origin"], device=device)
                    raise gap
            if self.session.log.load(self.job["id"])["signal"] in ("pause", "cancel"):
                raise NotDispatched("operator control")
        guard = None
        if name != "stop_motion":
            log = self.session.log
            if log.motion_lock(self.cell.id):
                raise MotionLocked("The workcell is locked. An operator must check its state and release the software lock.")
            pending = log.outstanding(self.cell.id)
            if pending and (pending["job"] != self.job["id"] or pending["path"] != self.path):
                raise Unresolved(log._receipt(pending))
            from harness.runtime.physical_state import guard as check_holding_decision
            check_holding_decision(self, device, name)
            guard = prepare(self, device, name, args)
            if log.load(self.job["id"])["signal"]:
                raise NotDispatched("operator control")
        defaults = self.cell.inventory.devices[device]
        if name in ("move_l", "move_j") and "speed_percent" in defaults:
            args.setdefault("speed_percent", defaults["speed_percent"])
        if name == "set_gripper_width" and "effort_nm" in defaults and "grip_effort_mNm" not in args:
            args.setdefault("effort_nm", defaults["effort_nm"])
        intent = dict(device=device, operation=name, args=args, version=self.job["version"],
                      calibration=self.cell.revision)

        if replay_only:
            receipt = self.session.log.submit(self.cell.id, self.job["id"], self.path, intent,
                                              None, replay_only=True)
            if receipt is None:
                raise NotDispatched(f"observation_only: no completed receipt for {name} at {self.path}")
            # A receipt is historical evidence. Do not update the current arm
            # epoch, replace the latest dispatch, or invalidate newer evidence.
            return asdict(receipt)

        def send():
            # A concurrent NOT_SENT transition can make a former replay a new write.
            if guard is None and needs_dispatch_guard(self.cell, name):
                reason = "inter_arm_unchecked" if needs_inter_arm(self.cell, name) else "active_arm_unchecked"
                return dict(state="NOT_SENT", error=reason, dispatch_rejected=True)
            if guard is not None:
                try:
                    guard.recheck()
                except MotionCheckGap as exc:
                    return dict(state="NOT_SENT", error=str(exc), dispatch_rejected=True)
            if name != "stop_motion":
                if self.job.get("execution_profile") != self.cell.execution_profile():
                    return dict(state="NOT_SENT", error="execution_profile_changed")
                if self.session.log.motion_lock(self.cell.id) or self.session.log.load(self.job["id"])["signal"]:
                    return dict(state="NOT_SENT", error="operator control")
            return self.cell.backend.call(device, name, **args)

        receipt = self.session.log.submit(self.cell.id, self.job["id"], self.path, intent, send)
        record_dispatch(self.job, receipt, device, name)
        self.dispatch.update(action_id=receipt.action_id, dispatch_state=receipt.state)
        if receipt.state == "NOT_SENT" and (receipt.details.get("dispatch_rejected") or receipt.details.get("inter_arm_rejected")):
            reason = receipt.details["error"]
            self.job.setdefault("last_motion_check", {}).update(gaps=[reason], dispatch_rejected=True)
            self.event("inter_arm_rejected" if needs_inter_arm(self.cell, name) else "active_arm_rejected",
                       path=self.path, reason=reason)
            raise MotionCheckGap(reason)
        if receipt.state == "IN_FLIGHT" and name != "stop_motion":
            receipt = refresh(self.session, self.job, receipt)
            if receipt.state == "IN_FLIGHT" and self.path != "direct":
                # A nested read following the write would otherwise see an old observation.
                # The legacy interactive virtual spring reports interrupted
                # simulation attempts. No other composite may consume stale data.
                virtual_report = (self.path.startswith("direct.") and self.job["task"]["goal"] == "probe_sim"
                                  and self.cell.inventory.platform in ("sim", "mujoco"))
                if not virtual_report:
                    raise Unresolved(receipt)
        if receipt.state in INTERRUPTED_STATES:
            raise ActionInterrupted(receipt)
        if receipt.state == "NOT_SENT":
            raise NotDispatched(receipt.details.get("error", "NOT_SENT"))
        self.session.last_action_id = receipt.action_id
        if receipt.state == "COMPLETED":
            self.job.update(last_action_arm=device, last_action_id=receipt.action_id)
            if name == "set_gripper_width":
                from harness.runtime.physical_state import released
                released(self.job, device)
        # A fresh command changes the meaning of prior object observations on that arm.
        self.job["evidence"] = {key: value for key, value in self.job["evidence"].items()
                                if value["arm"] != device}
        return asdict(receipt)

    def call(self, name, /, **args):
        self.child += 1
        # Only read-only composites opt in. Collect one result at the outermost
        # estimation boundary (inspect -> measure -> measure_region counts once).
        collect = self.estimates is not None and name in ESTIMATES
        child = Invocation(self.session, self.job, f"{self.path}.{self.child}",
                           estimates=None if collect else self.estimates, search_scope=self.search_scope)
        result = child.invoke(name, args)
        if collect:
            self.estimates.append((name, args, result, ", ".join(gaps_of(result))))
        return result

    def invoke(self, name, args):
        from harness.operator.parameter_policy import active_feedback, resolve_arguments
        args = resolve_arguments(self.session, self.job, name, args, self.path)
        from harness.runtime.physical_state import invoking
        with active_feedback(self.session, self.job, self.path, name), invoking(self, name, args):
            return self._invoke(name, args)

    def _invoke(self, name, args):
        catalog = self.session.catalog
        spec = catalog.specs[name]
        target_id = (self.search_scope or {}).get("target_id")
        fields = dict(name=name, version=spec.version, path=self.path, args=args,
                      canonical=spec.canonical or name, effect=spec.effect, stage=spec.recovery_stage,
                      writes=spec.writes, observation=spec.observation, side_effects=spec.side_effects,
                      output_contract=spec.output, target_id=target_id)
        start = time.perf_counter()
        key = None
        try:
            issue = conflict(catalog, self.job, name, args=args, target_id=target_id, path=self.path)
            if issue:
                raise ValueError(issue)
            if getattr(self.session, "observation_only", False):
                # Check each actual child, including dynamically registered skills.
                # A guarded contact controller is opened before its nested moves.
                if getattr(self.session, "_independent_observations", False):
                    from harness.grasp.holding_reports import independent
                    if not independent(self.session, self.job, name, resolve_alias=False):
                        raise NotDispatched(f"independent observation cannot invoke {name}")
                if "guarded_contact" in spec.requires and self.session.log.has_dispatched_child(
                        self.job["id"], self.path):
                    raise NotDispatched("interrupted_contact_probe")
                if NON_REPEATABLE.intersection(spec.side_effects) or "guarded_contact" in spec.requires:
                    raise NotDispatched(f"observation_only: {name} has non-repeatable effects")
                if name == "capture_keyframe":
                    args = fields["args"] = dict(args, save=False)
            if (name in ("pick_object", "pick_and_place", "place_object")
                    and "calls" not in self.job["task"].get("budget", {})):
                # One recovery with an alternative grasp needs more than 64
                # nested operations. Do not expand explicit or paid R budgets.
                budget = limits(self.job)
                if budget["calls"] is not None:
                    budget["calls"] = max(128, budget["calls"])
            if self.path != "direct" and name != "stop_motion":
                charge(self.job, "calls")
                if self.job["task"].get("budget", {}).get("calls") is not None:
                    # Reserve the slot before entering a handler, including
                    # children of a skill interrupted before the next checkpoint.
                    self.session.log.save(self.job)
            validate_frame_sources(self.session, name, args)
            key = calculation_key(catalog, name, args) if self.path != "direct" else None
            cache = self.job.setdefault("failed_computations", {})
            if key and key in cache:
                self.event("repeated_failure", name=name, reason=cache[key])
                raise LookupError(f"repeated_failure: {cache[key]}")
            # A completed write in another job can arrive while the driver is
            # returning a sample. Never label that earlier sample with the new ID.
            reading = (bool(spec.observation or spec.evidence) and not spec.writes
                       and not any(s and s.writes for s in catalog._closure(name).values()))
            if reading:
                epoch = self.session.log.latest_action(self.cell.id)
                pending = self.session.log.outstanding(self.cell.id)
            try:
                output = catalog.handlers[name](self, **args)
            except (TypeError, ValueError, KeyError, IndexError, ArithmeticError) as exc:
                if key:
                    if len(cache) >= 128:
                        del cache[next(iter(cache))]
                    cache[key] = f"{type(exc).__name__}: {exc}"[:256]
                raise
            if reading:
                if self.session.log.latest_action(self.cell.id) != epoch and not gaps_of(output):
                    raise LookupError(f"stale_observation:{name}: workcell action changed during read")
                # Preserve the acquisition epoch across the gap before publication.
                self.session._read_stamp = (self.job["id"], self.path, name, epoch, pending is not None)
                if name in ("capture", "capture_keyframe"):
                    output["last_action_id"] = epoch or ""
                    self.session._latest_exposures[output.get("camera")] = output.get("frame_id")
            if name == "measure_region":
                from harness.resilience.search_recovery import recover_region
                recover_region(self, args.get("frame"), {k: v for k, v in args.items() if k != "frame"}, output)
            record_artifacts(self.session, name, args, output)
            fields["output"] = output
            gaps = tuple(gaps_of(output))
            previous = self.job.get("failure_origin", {})
            if gaps and not (previous.get("path", "").startswith(self.path + ".") and
                             any(gap in previous.get("gaps", ()) for gap in gaps)):
                origin = dict(tool=name, path=self.path, gaps=gaps, **self.dispatch)
                for field in ("arm", "camera"):
                    if isinstance(args.get(field), str):
                        origin[field] = args[field]
                self.job["failure_origin"] = fields["origin"] = origin
            if spec.kind == "skill":
                measured = output.get("measurement", output) if isinstance(output, dict) else {}
                measured = measured if isinstance(measured, dict) else {}
                evidence = tuple(filter(None, [measured.get("frame_id"), measured.get("action_id")]))
                status = "NEED_EVIDENCE" if gaps else ("PARTIAL" if "state" in measured else "VERIFIED")
                fields["skill"] = SkillResult(self.job["id"], self.path, name, spec.version,
                                              status, gaps, evidence)
            if not gaps and getattr(self.session, "observation_only", False):
                if name == "capture_keyframe":
                    _remember_keyframe(self, output)
                if ("." in self.path and not spec.writes and not self.dispatch
                        and getattr(self.session, "_observation_until", None) == (self.path, name)):
                    self.session.observation_only = False
            return output
        except Exception as exc:
            fields["error"] = f"{type(exc).__name__}: {exc}"
            # Preserve the leaf and its actual dispatch boundary through nested skills.
            # An unrelated exception raised later by a wrapper starts a new trace.
            origin = getattr(exc, "_fpma_origin", None) or getattr(exc.__cause__, "_fpma_origin", None)
            if not origin:
                origin = dict(tool=name, path=self.path, exception=type(exc).__name__,
                              detail=str(exc)[:320], **self.dispatch)
                for field in ("arm", "camera"):
                    if isinstance(args.get(field), str):
                        origin[field] = args[field]
                if isinstance(exc, (TypeError, ValueError, KeyError, IndexError, ArithmeticError)):
                    origin["deterministic"] = True
                if key:
                    origin["calculation_key"] = key
            exc._fpma_origin = self.job["failure_origin"] = fields["origin"] = origin
            raise
        finally:
            self.event("tool", elapsed_ms=1000*(time.perf_counter()-start), **fields)
