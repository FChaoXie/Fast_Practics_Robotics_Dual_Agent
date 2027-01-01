"""Session-local invocation tree. Every nested tool shares the job and the journal."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import time
from uuid import uuid4

import numpy as np

from harness.planner.exploration import ESTIMATES
from harness.operator.directives import active_policy, camera_conflict, conflict
from harness.validation.verification import SkillResult, gaps_of
from harness.skills.compat_tools import image_upload_allowed, record_artifacts, validate_frame_sources
from harness.runtime.observations import frame_metadata
from harness.planner.progress import calculation_key, charge, limits
from harness.runtime.journal import ActionInterrupted, INTERRUPTED_STATES, MotionLocked, Unresolved, compact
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


def _record_inputs(origin, args):
    """Carry the leaf view and identity through a wrapper, never its raw image arrays."""
    frame = args.get("frame")
    for field in ("arm", "camera"):
        value = args.get(field) or (frame.get(field) if isinstance(frame, dict) else None)
        if isinstance(value, str):
            origin[field] = value
    for field in ("target", "selector"):
        if isinstance(args.get(field), (str, dict)):
            origin[field] = compact(args[field])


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
        self.call_id = self.root_call_id = uuid4().hex
        self.parent_call_id = None
        self.region_context = None
        self.dispatch = {}

    def event(self, kind, **fields):
        self.session.log.event(self.job["id"], kind, **fields)

    def submit(self, device, name, args):
        self.dispatch = dict(device=device, operation=name)
        replay_only = getattr(self.session, "observation_only", False)
        if replay_only and not self.session.log.has_receipt(self.job["id"], self.path):
            raise NotDispatched(f"observation_only: no completed receipt for {name} at {self.path}")
        chain = getattr(self.session, "_dispatch_epoch", None)
        expected = (chain[1] if chain and chain[0] == self.job["id"]
                    else self.session.log.latest_action(self.cell.id)) if name != "stop_motion" else None
        if name != "stop_motion":
            # A registered context handler can submit a primitive directly.
            issue = conflict(self.session.catalog, self.job, name, args=dict(args, arm=device),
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
                latest = self.session.log.load(self.job["id"])
                if self.session.log.motion_lock(self.cell.id) or latest["signal"]:
                    return dict(state="NOT_SENT", error="operator control")
                if any(latest.get(k) != self.job.get(k) for k in ("run_epoch", "checkpoint_version")):
                    return dict(state="NOT_SENT", error="stale_checkpoint: executor changed before dispatch")
                if latest.get("human_advice") != self.job.get("human_advice"):
                    if issue := conflict(self.session.catalog, latest, name, args=dict(args, arm=device),
                                         target_id=(self.search_scope or {}).get("target_id"), path=self.path):
                        return dict(state="NOT_SENT", error=issue, dispatch_rejected=True)
            return self.cell.backend.call(device, name, **args)

        from harness.runtime.plan_guard import dispatch_inputs
        if name != "stop_motion":
            inputs = dispatch_inputs(self.session, self.job)
            if inputs:
                intent["input_versions"] = inputs
        receipt = self.session.log.submit(self.cell.id, self.job["id"], self.path, intent, send,
                                          checkpoint=self.job if name != "stop_motion" else None,
                                          expected_action=expected)
        # A completed child legitimately changes its own skill's scene. A replay
        # of an older child must not roll that scene back or absorb a peer's write.
        if (chain and chain[0] == self.job["id"] and receipt.state != "NOT_SENT"
                and self.session.log.latest_action(self.cell.id) == receipt.action_id):
            self.session._dispatch_epoch = (self.job["id"], receipt.action_id)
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
        child.root_call_id, child.parent_call_id = self.root_call_id, self.call_id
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
        fields = dict(name=name, version=spec.version, path=self.path, args=args, charged=False,
                      call_id=self.call_id, parent_call_id=self.parent_call_id, root_call_id=self.root_call_id,
                      operation_id=self.path.split(".")[0], run_epoch=self.job.get("run_epoch"),
                      phase=self.job.get("phase"),
                      criteria_version=(self.job.get("phase_contract") or {}).get(
                          "criteria_version", self.job.get("criteria_version")),
                      feature=(self.search_scope or {}).get("feature"),
                      canonical=spec.canonical or name, effect=spec.effect, stage=spec.recovery_stage,
                      writes=spec.writes, observation=spec.observation, side_effects=spec.side_effects,
                      output_contract=spec.output, target_id=target_id)
        start = time.perf_counter()
        key = None
        try:
            issue = conflict(catalog, self.job, name, args=args, target_id=target_id, path=self.path)
            if issue:
                raise ValueError(issue)
            if fields["canonical"] in ("capture", "capture_keyframe", "capture_multi"):
                policy = active_policy(catalog, self.job)
                if "allowed_cameras" in policy or "disabled_cameras" in policy:
                    inv = self.cell.inventory
                    if fields["canonical"] == "capture_multi":
                        cameras = args.get("cameras")
                        if cameras is None:
                            cameras = inv.candidates("camera")
                    else:
                        cameras = [args.get("camera")]
                    actual = [inv.choose("camera", key) for key in cameras]
                    if issue := camera_conflict(policy, dict(cameras=actual)):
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
                fields["charged"] = True
                if self.job["task"].get("budget", {}).get("calls") is not None:
                    # Reserve the slot before entering a handler, including
                    # children of a skill interrupted before the next checkpoint.
                    self.session.log.save(getattr(self.job, "task_checkpoint", self.job))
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
            canonical = spec.canonical or name
            if canonical in ("segment", "locate", "measure_region"):
                from harness.resilience.search_recovery import prepare_regions
                prepare_regions(self, args.get("frame"))
            try:
                output = catalog.handlers[name](self, **args)
            except (RuntimeError, OSError) as exc:
                # A provider outage can raise before the normal search result exists.
                # Keep the already computed proposals and the *same* exposure for R.
                if (canonical == "segment" and self.region_context is not None
                        and not isinstance(exc, (MotionLocked, ActionInterrupted, Unresolved))):
                    from harness.skills.compat_tools import stage_search_failure
                    frame = args.get("frame")
                    if isinstance(frame, dict) and frame.get("frame_id"):
                        stage_search_failure(self, frame, args.get("target"), ["segment_unavailable"])
                        self.job["search_recovery"] = dict(
                            tool=canonical, target_id=target_id, target=args.get("target"),
                            frame_id=frame["frame_id"], camera=frame.get("camera"),
                            reason="segment_unavailable", error=f"{type(exc).__name__}: {exc}"[:240],
                            instruction="Use a permitted method independent of segment on the current exposure. "
                                        "Region proposals alone do not identify the target.",
                            **compact(self.region_context))
                        self.event("search_recovery", path=self.path, **self.job["search_recovery"])
                raise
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
            if (canonical in ("segment", "locate", "measure_region") and self.region_context
                    and "regions" in self.region_context and isinstance(output, dict)):
                output = dict(output, region_proposals=self.region_context["regions"])
            record_artifacts(self.session, name, args, output)
            if canonical == "discover_regions" and args.get("roi_xyxy") is None:
                from harness.resilience.search_recovery import remember_regions
                remember_regions(self, args.get("frame"), output)
            fields["output"] = output
            gaps = tuple(gaps_of(output))
            previous = self.job.get("failure_origin", {})
            if gaps and not (previous.get("path", "").startswith(self.path + ".") and
                             any(gap in previous.get("gaps", ()) for gap in gaps)):
                origin = dict(tool=name, path=self.path, gaps=gaps, **self.dispatch)
                _record_inputs(origin, args)
                if target_id:
                    origin["target_id"] = target_id
                self.job["failure_origin"] = fields["origin"] = origin
            if spec.kind == "skill":
                measured = output.get("measurement", output) if isinstance(output, dict) else {}
                measured = measured if isinstance(measured, dict) else {}
                evidence = tuple(filter(None, [measured.get("frame_id"), measured.get("action_id")]))
                status = "NEED_EVIDENCE" if gaps else ("PARTIAL" if "state" in measured else "VERIFIED")
                if (not gaps and isinstance(output, dict) and output.get("physical_proof") is False
                        and output.get("holding_source") in ("operator", "model")):
                    status = "DECISION"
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
            if origin and not origin.get("path", "").startswith(self.path + "."):
                # Some drivers reuse an exception object. Only a descendant can
                # supply a leaf origin for this invocation, never an earlier read.
                origin = None
            if not origin:
                origin = dict(tool=name, path=self.path, exception=type(exc).__name__,
                              detail=str(exc)[:320], **self.dispatch)
                _record_inputs(origin, args)
                if target_id:
                    origin["target_id"] = target_id
                if isinstance(exc, (TypeError, ValueError, KeyError, IndexError, ArithmeticError)):
                    origin["deterministic"] = True
                if key:
                    origin["calculation_key"] = key
            exc._fpma_origin = self.job["failure_origin"] = fields["origin"] = origin
            raise
        finally:
            self.event("tool", elapsed_ms=1000*(time.perf_counter()-start), **fields)
