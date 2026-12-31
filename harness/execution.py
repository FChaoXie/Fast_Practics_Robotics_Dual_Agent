"""Session-local invocation tree. Every nested tool shares the job and the journal."""
from __future__ import annotations

from dataclasses import asdict
import time

from .exploration import ESTIMATES
from .verification import SkillResult, gaps_of
from .compat_tools import record_artifacts, validate_frame_sources
from .progress import calculation_key, charge, limits
from .journal import ActionInterrupted, INTERRUPTED_STATES, MotionLocked, Unresolved
from .action_feedback import MotionCheckGap, needs_dispatch_guard, needs_inter_arm, prepare, record_dispatch, refresh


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
        if name != "stop_motion":
            if self.job.get("execution_profile") != self.cell.execution_profile():
                raise NotDispatched("execution_profile_changed")
            if self.job.get("reobserve") or self.job.get("reobserved_version") == self.job["version"]:
                raise NotDispatched("reobserve first and issue a new plan after the observation")
            required = self.job["task"].get("constraints", {}).get("required_capabilities", [])
            if required:
                from .contact_effects import providers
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
        catalog = self.session.catalog
        spec = catalog.specs[name]
        fields = dict(name=name, version=spec.version, path=self.path, args=args)
        start = time.perf_counter()
        key = None
        try:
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
            try:
                output = catalog.handlers[name](self, **args)
            except (TypeError, ValueError, KeyError, IndexError, ArithmeticError) as exc:
                if key:
                    if len(cache) >= 128:
                        del cache[next(iter(cache))]
                    cache[key] = f"{type(exc).__name__}: {exc}"[:256]
                raise
            if name == "capture":
                output["last_action_id"] = self.session.log.latest_action(self.cell.id) or ""
            if name == "measure_region":
                from .search_recovery import recover_region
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
