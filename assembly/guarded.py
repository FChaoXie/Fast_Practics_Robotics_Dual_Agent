"""Host-owned, single-flight physical motion. No robot SDK dependencies."""
from secrets import token_urlsafe
from threading import Event, Lock
from time import monotonic
from typing import Callable, Protocol

from .ports import ArmState


class MotionDriver(Protocol):
    """A device driver owns the opaque plan, feedback checks and stop protocol."""
    def blockers(self) -> list[str]: ...
    def limits(self) -> dict: ...
    def plan(self, states, action, arm, target, speed) -> tuple[dict, object]: ...
    def execute(self, plan, read: Callable, send: Callable) -> ArmState: ...
    def halt(self, read: Callable) -> dict: ...


class GuardedCell:
    """Separate read/preview and write authority. A stop never waits for a plan."""
    def __init__(self, cell, driver: MotionDriver, *, writable=False):
        if type(writable) is not bool or (writable and driver.blockers()):
            raise ValueError("physical_motion_not_ready")
        self.cell, self.driver = cell, driver
        self._writable = writable
        self._operation, self._io = Lock(), Lock()
        self._latched = Event()
        self._pending = self._stop_report = None

    @property
    def writable(self):
        return self._writable and not self._latched.is_set()

    def describe(self):
        return dict(self.cell.describe(), backend="guarded_hardware", read_only=not self.writable,
                    motion_latched=self._latched.is_set(), motion_blockers=self.driver.blockers(),
                    motion_limits=self.driver.limits())

    def states(self, roles=None):
        return self.cell.states(roles)

    def state(self, arm):
        return self.cell.state(arm)

    def capture(self):
        return self.cell.capture()

    def _check(self):
        if self._latched.is_set():
            raise RuntimeError("motion_stop_requested")

    def prepare(self, action, arm, target, speed, preview_only=True):
        with self._operation:
            self._pending = None
            self._check()
            if type(preview_only) is not bool or (not preview_only and not self.writable):
                raise ValueError("motion_not_authorized")
            report, plan = self.driver.plan(self.states(), action, arm, target, speed)
            self._check()
            if not preview_only:
                if plan is None or report.get("status") != "previewed":
                    raise ValueError("motion_blocked: " + report.get("error", "invalid_plan"))
                ticket = token_urlsafe(24)
                self._pending = ticket, monotonic() + 1., plan
                report = dict(report, ticket=ticket)
            return report

    def _send(self, command, *args):
        with self._io:
            self._check()
            command(*args)

    def commit(self, ticket):
        with self._operation:
            pending, self._pending = self._pending, None
            if (not self.writable or not pending or type(ticket) is not str
                    or ticket != pending[0] or monotonic() >= pending[1]):
                raise RuntimeError("invalid_or_expired_motion_ticket")
            try:
                receipt = self.driver.execute(pending[2], self.states, self._send)
                self._check()
                return receipt
            except BaseException as exc:
                report = self.stop_motion()
                if not isinstance(exc, Exception):
                    raise
                raise RuntimeError(f"{exc} (stop_confirmed={report['confirmed']})") from exc

    def stop_motion(self):
        self._latched.set()
        with self._io:
            if self._stop_report is None:
                result = dict(confirmed=False, halt_requested=[], errors=["read_only"])
                if self._writable:
                    try:
                        result = self.driver.halt(self.states)
                    except Exception as exc:
                        result = dict(confirmed=False, halt_requested=[], errors=[str(exc)])
                self._stop_report = dict(result, status="latched", restart_required=True)
            return self._stop_report.copy()

    def close(self):
        # Never close SDK handles while a transfer is in progress.
        if not self._operation.acquire(blocking=False):
            self.stop_motion()
            self._operation.acquire()
        try:
            with self._io:
                self._latched.set()
                self._pending = None
                self._writable = False
                self.cell.close()
        finally:
            self._operation.release()
