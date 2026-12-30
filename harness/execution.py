"""Session-local invocation tree. Every nested tool shares the job and the journal."""
from __future__ import annotations

from dataclasses import asdict
import time

from .exploration import ESTIMATES
from .verification import SkillResult, gaps_of
from .compat_tools import record_artifacts, validate_frame_sources
from .progress import calculation_key, charge, limits
from .journal import MotionLocked, Unresolved
from .action_feedback import MotionCheckGap, needs_inter_arm, prepare, refresh


class NotDispatched(Exception):
    pass


class QualityGap(Exception):
    """A fresh pre-motion observation was requested and did not pass."""


class Invocation:
    def __init__(self, session, job, path, *, estimates=None):
        self.session, self.cell = session, session.cell
        self.job, self.path = job, path
        self.estimates = estimates
        self.child = 0

    def event(self, kind, **fields):
        self.session.log.event(self.job["id"], kind, **fields)

    def submit(self, device, name, args):
        if name != "stop_motion":
            guard = self.job["task"].get("constraints", {}).get("quality_before_motion")
            if guard is not None and not self.session.log.has_receipt(self.job["id"], self.path):
                if self.session.log.motion_lock(self.cell.id):
                    raise MotionLocked("工位已锁停，需先人工核对")
                if not isinstance(guard, dict) or not guard.get("criteria"):
                    raise QualityGap("quality_before_motion 需要明确的 criteria")
                step = dict(tool="inspect", args=guard)
                value, error = self.session._run_step(self.job, step, {}, self.path + ".quality")
                self.event("quality_gate", operation=name, observation=value, error=error)
                if error:
                    raise QualityGap(error)
            if self.session.log.load(self.job["id"])["signal"] in ("pause", "cancel"):
                raise NotDispatched("operator control")
        guard = None
        if name != "stop_motion":
            log = self.session.log
            if log.motion_lock(self.cell.id):
                raise MotionLocked("工位已锁停，需人工核实并解除软件锁")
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
            if guard is None and needs_inter_arm(self.cell, name):
                return dict(state="NOT_SENT", error="inter_arm_unchecked", inter_arm_rejected=True)
            if guard is not None:
                try:
                    guard.recheck()
                except MotionCheckGap as exc:
                    return dict(state="NOT_SENT", error=str(exc), inter_arm_rejected=True)
                if self.session.log.motion_lock(self.cell.id) or self.session.log.load(self.job["id"])["signal"]:
                    return dict(state="NOT_SENT", error="operator control")
            return self.cell.backend.call(device, name, **args)

        receipt = self.session.log.submit(self.cell.id, self.job["id"], self.path, intent, send)
        if receipt.state == "NOT_SENT" and receipt.details.get("inter_arm_rejected"):
            reason = receipt.details["error"]
            self.job.setdefault("last_motion_check", {}).update(gaps=[reason], dispatch_rejected=True)
            self.event("inter_arm_rejected", path=self.path, reason=reason)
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
                           estimates=None if collect else self.estimates)
        result = child.invoke(name, args)
        if collect:
            self.estimates.append((name, args, result, ", ".join(gaps_of(result))))
        return result

    def invoke(self, name, args):
        catalog = self.session.catalog
        spec = catalog.specs[name]
        fields = dict(name=name, version=spec.version, path=self.path, args=args)
        start = time.perf_counter()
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
                output["last_action_id"] = getattr(self.session, "last_action_id", "")
            record_artifacts(self.session, name, args, output)
            fields["output"] = output
            if spec.kind == "skill":
                gaps = tuple(gaps_of(output))
                measured = output.get("measurement", output) if isinstance(output, dict) else {}
                measured = measured if isinstance(measured, dict) else {}
                evidence = tuple(filter(None, [measured.get("frame_id"), measured.get("action_id")]))
                status = "NEED_EVIDENCE" if gaps else ("PARTIAL" if "state" in measured else "VERIFIED")
                fields["skill"] = SkillResult(self.job["id"], self.path, name, spec.version,
                                              status, gaps, evidence)
            return output
        except Exception as exc:
            fields["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.event("tool", elapsed_ms=1000*(time.perf_counter()-start), **fields)
