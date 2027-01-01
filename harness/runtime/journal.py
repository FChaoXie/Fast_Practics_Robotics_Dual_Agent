"""Job checkpoints and one durable action journal per workcell in SQLite."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import json
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

import numpy as np

from harness.planner.advice import remember_advice
from harness.planner.progress import (budget_blockers, budget_prompt, exhausted_limits,
                                      extend, limits, parse_extension)
from harness.runtime.cell import ROOT
from harness.operator.operator_commands import parse_command


def compact(value):
    if is_dataclass(value):
        return compact(asdict(value))
    if isinstance(value, np.ndarray):
        if value.size > 64:
            return {"array": list(value.shape), "dtype": str(value.dtype)}
        return compact(value.tolist())
    if isinstance(value, np.generic):
        return compact(value.item())
    if isinstance(value, dict):
        return {key: compact(item) for key, item in value.items() if key not in ("rgb", "depth") or not isinstance(item, np.ndarray)}
    if isinstance(value, (tuple, list)):
        return [compact(x) for x in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def encode(value):
    return json.dumps(compact(value), ensure_ascii=False, allow_nan=False)


def action_values(value):
    """Preserve numeric targets in full, even when an array exceeds log preview size."""
    if isinstance(value, np.ndarray):
        return action_values(value.tolist())
    if isinstance(value, dict):
        return {key: action_values(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [action_values(v) for v in value]
    return compact(value)


def same_action_value(a, b):
    """Match JSON structures, treating 0 and 0.0 alike but never False and 0."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(
            same_action_value(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(
            same_action_value(x, y) for x, y in zip(a, b))
    return isinstance(a, bool) == isinstance(b, bool) and a == b


@dataclass(frozen=True)
class ActionReceipt:
    action_id: str
    job_id: str
    path: str
    state: str
    details: dict


class Unresolved(Exception):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(f"{receipt.state} action {receipt.action_id} on job {receipt.job_id}")


class MotionLocked(Exception):
    """A cell-wide software hold. Only an explicit operator action can release it."""


class StaleCheckpoint(RuntimeError):
    """Another executor or operator has committed a newer job document."""


INTERRUPTED_STATES = ("ABORTED", "PARTIAL")
RECONCILIATION_OUTCOMES = ("COMPLETED", "NOT_SENT", *INTERRUPTED_STATES)
_UNBOUND = object()


class ActionInterrupted(RuntimeError):
    """A previously sent action was stopped before it achieved the requested effect."""

    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(f"{receipt.state} action {receipt.action_id}. "
                         "Reobserve the workcell and plan a new step. The old action cannot be retried.")


class Journal:
    def __init__(self, path=None):
        path = path or ROOT / "runs" / "tasks.sqlite3"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs(
              id TEXT PRIMARY KEY, cell TEXT, document TEXT, signal TEXT DEFAULT '');
            CREATE TABLE IF NOT EXISTS events(
              seq INTEGER PRIMARY KEY, job TEXT, event TEXT);
            CREATE INDEX IF NOT EXISTS events_by_job ON events(job,seq);
            CREATE INDEX IF NOT EXISTS jobs_by_cell ON jobs(cell);
            CREATE TABLE IF NOT EXISTS actions(
              id TEXT PRIMARY KEY, cell TEXT, job TEXT, path TEXT, state TEXT,
              intent TEXT, details TEXT, updated REAL, UNIQUE(cell,job,path));
            CREATE TABLE IF NOT EXISTS motion_locks(
              cell TEXT PRIMARY KEY, lock_id TEXT, job TEXT, created REAL);
            CREATE UNIQUE INDEX IF NOT EXISTS outstanding_motion ON actions(cell)
              WHERE state IN ('PENDING','UNKNOWN')
              AND COALESCE(json_extract(intent,'$.operation'),'') != 'stop_motion';
            DROP INDEX IF EXISTS outstanding;
        """)

    @classmethod
    def read_view(cls, connection):
        """Borrow a dashboard connection without creating tables or changing indexes."""
        view = cls.__new__(cls)
        view.db = connection
        connection.row_factory = sqlite3.Row
        return view

    def close(self):
        self.db.close()
        # Release the source first. Let the independent writer finish before a
        # caller removes a temporary ledger directory, without holding control.
        task = getattr(self, "_index_task", None)
        if task is not None:
            try:
                task.result(timeout=.5)
            except Exception:
                pass

    def event(self, job, kind, **fields):
        with self.db:
            self.db.execute("INSERT INTO events(job,event) VALUES(?,?)",
                            (job, encode(dict(time=time.time(), kind=kind, **fields))))

    def events(self, job, *, with_seq=False, through=None):
        """Optionally attach durable event numbers and stop at the terminal review snapshot."""
        rows = self.db.execute("SELECT seq,event FROM events WHERE job=? AND (? IS NULL OR seq<=?) ORDER BY seq",
                               (job, through, through))
        return [dict(json.loads(raw), seq=seq) if with_seq else json.loads(raw) for seq, raw in rows]

    def jobs(self):
        results = []
        for row in self.db.execute("SELECT document,signal FROM jobs ORDER BY rowid DESC"):
            doc = json.loads(row[0])
            results.append(dict(job_id=doc["id"], cell=doc["cell"], goal=doc["task"]["goal"],
                                status=doc["status"], version=doc["version"], signal=row[1]))
        return results

    def create(self, job):
        job.update(run_epoch=1, checkpoint_version=0)
        with self.db:
            self.db.execute("INSERT INTO jobs(id,cell,document) VALUES(?,?,?)",
                            (job["id"], job["cell"], encode(job)))

    def assert_current(self, job):
        """Check ownership without touching receipts or an independent control signal."""
        job = getattr(job, "task_checkpoint", job)
        row = self.db.execute(
            "SELECT coalesce(json_extract(document,'$.run_epoch'),0),"
            "coalesce(json_extract(document,'$.checkpoint_version'),0) FROM jobs WHERE id=?",
            (job["id"],)).fetchone()
        if row is None or tuple(row) != (job.get("run_epoch", 0), job.get("checkpoint_version", 0)):
            raise StaleCheckpoint(f"stale_checkpoint: reload job {job['id']} before continuing")

    def save(self, job, *, advance_run=False):
        """Compare and swap the entire checkpoint. Legacy documents start at (0, 0)."""
        job = getattr(job, "task_checkpoint", job)
        epoch = job.get("run_epoch", 0)
        version = job.get("checkpoint_version", 0)
        stamp = dict(run_epoch=epoch + int(advance_run), checkpoint_version=version + 1)
        with self.db:
            changed = self.db.execute(
                "UPDATE jobs SET document=? WHERE id=? AND "
                "coalesce(json_extract(document,'$.run_epoch'),0)=? AND "
                "coalesce(json_extract(document,'$.checkpoint_version'),0)=?",
                (encode({**job, **stamp}), job["id"], epoch, version))
            if changed.rowcount != 1:
                raise StaleCheckpoint(f"stale_checkpoint: reload job {job['id']} before continuing")
        job.update(stamp)

    def _operator_save(self, job):
        """Called only under BEGIN IMMEDIATE with a freshly loaded document."""
        job["checkpoint_version"] = job.get("checkpoint_version", 0) + 1
        self.db.execute("UPDATE jobs SET document=? WHERE id=?", (encode(job), job["id"]))

    def load(self, job_id):
        row = self.db.execute("SELECT document,signal FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return dict(json.loads(row[0]), signal=row[1])

    def signal(self, job_id, value):
        with self.db:
            self.db.execute("UPDATE jobs SET signal=? WHERE id=?", (value, job_id))
        self.event(job_id, "control", value=value)

    def waiting_question(self, job_id, cell, profile):
        """Check eligibility without clearing a signal, accepting advice or polling a device."""
        job = self.load(job_id)
        if job["cell"] != cell or job.get("execution_profile") != profile:
            raise ValueError("Use the original workcell configuration to reattach to a question.")
        paused = job["status"] == "PAUSED"
        if (job["status"] not in ("PAUSED", "WAITING_INPUT") or not job.get("question")
                or job["signal"] != ("pause" if paused else "")):
            raise ValueError("Reattachment requires a waiting or paused question with no conflicting signal.")
        if job.get("advice") or (job.get("pending_advice") and not job.get("budget_wait")):
            raise ValueError("The job already has pending advice.")
        if self.outstanding(cell) or self.motion_lock(cell):
            raise ValueError("The workcell is locked or has an unresolved action.")
        if paused:
            # A pause overwrote the displayed reason. Recover only the last waiting
            # result paired with this question, never an older operator prompt.
            rows = self.db.execute(
                "SELECT event FROM events WHERE job=? AND json_extract(event,'$.kind') "
                "IN ('human_request','operator_response','budget_exhausted','result') "
                "AND coalesce(json_extract(event,'$.status'),'')!='PAUSED' ORDER BY seq DESC LIMIT 2",
                (job_id,))
            events = [json.loads(row[0]) for row in rows]
            if len(events) != 2 or events[0].get("status") != "WAITING_INPUT":
                raise ValueError("Cannot recover the paused question.")
            result, request = events
            if job.get("human_budget_blocked"):
                matched = ((request["kind"] == "budget_exhausted" and request.get("key") == "human")
                           or (request["kind"] in ("human_request", "operator_response") and request.get("question") == job["question"]
                               and job.get("operator_update", {}).get("reply_to") == job["question"]))
            else:
                matched = request["kind"] in ("human_request", "operator_response") and request.get("question") == job["question"]
            if not matched:
                raise ValueError("Cannot verify the original paused question.")
            job.update(status="WAITING_INPUT", signal="", reason=result.get("reason"))
        if not job.get("reason"):
            raise ValueError("The original question is missing.")
        return job

    def reattach(self, job_id, cell, profile, *, allow_seated_release=None):
        # Serialize with advise, control signals, motion locks and action reservations.
        # Never erase a concurrent reply or cancellation with a subsequent signal reset.
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            job = self.waiting_question(job_id, cell, profile)
            previous = self.load(job_id)
            if allow_seated_release is not None:
                self._record_release_choice(job, allow_seated_release)
            if previous != job:
                self._operator_save(job)
                db.execute("UPDATE jobs SET signal='' WHERE id=?", (job_id,))
        return job

    def _record_release_choice(self, job, arm):
        """An explicit resume option is scoped to this closure. It never answers the pending question."""
        from harness.operator.gripper_scope import SEATED
        from harness.planner.advice import clause_state
        from harness.planner.instruction_budget import hydrate
        base = job.get("grasp_baselines", {}).get(arm, {})
        close = base.get("action_id")
        last = next((a for a in reversed(self.actions(job["id"])) if a["state"] == "COMPLETED"
                     and a["intent"].get("operation") == "set_gripper_width"
                     and a["intent"].get("device") == arm), None)
        if not close or not last or last["id"] != close:
            raise ValueError("The selected arm needs a current, receipted grasp.")
        identity = f"seated-{job['question']}-{close}"
        if any(row.get("id") == identity for row in job.get("human_advice", ())):
            return
        # Migrate old budget boundaries before the new policy is projected.
        hydrate(self, job)
        choice = dict(id=identity, version=job["version"], text=SEATED, status="active",
                      gripper_binding=dict(arm=arm, close_id=close))
        job.setdefault("human_advice", []).append(choice)
        clause_state(job, choice)
        event = dict(kind="operator_release_choice", time=time.time(), arm=arm, close_id=close,
                     version=job["version"], question=job["question"], text=SEATED)
        self.db.execute("INSERT INTO events(job,event) VALUES(?,?)", (job["id"], encode(event)))

    def _extend_budget(self, job, version, question, increments):
        """Commit validated increments and their receipt within advise's write transaction."""
        if (not question or job.get("question") != question or job["version"] != version
                or job.get("status") != "WAITING_INPUT" or job.get("signal")):
            return False
        # Bind the normalized command to the versioned prompt. A retried POST
        # or CLI reply cannot satisfy the next question or charge twice.
        command_id = encode([job["id"], version, question,
                             sorted(increments.items()) if isinstance(increments, dict) else increments])
        if command_id in job.get("budget_commands", []):
            return True
        if job.get("advice"):
            return False
        blockers = budget_blockers(job)
        previous = dict(limits(job))
        try:
            changes = extend(job, increments=increments)
        except ValueError:
            return False
        notice = ", ".join(f"{key} {previous[key]} -> {job['limits'][key]}" for key in changes)
        remaining = [k for k in blockers if k not in changes or k in exhausted_limits(job)]
        cleared = bool(blockers) and not remaining
        if remaining:
            job["budget_waiting_for"] = dict(question=question, keys=remaining)
        else:
            job.pop("budget_waiting_for", None)
        update = job.get("operator_update", {})
        if update.get("reply_to") == question and update.get("decision") in (
                "confirm", "holding_conflict", "edit", "discard", "not_applied"):
            cleared = False
        if changes:
            job.setdefault("budget_commands", []).append(command_id)
        if cleared:
            # Only the already authorized continuation may proceed. A deferred
            # human decision must be shown first, even if other limits changed.
            restore = job.get("human_budget_blocked") and blockers == ("human",)
            job["pending_extension"] = "restore" if restore else "resume"
            job["advice"] = "/extend"
        job["budget_notice"] = (notice or "Limits unchanged") + ". " + budget_prompt(job)
        self._operator_save(job)
        record = dict(kind="extend" if changes else "budget_status", time=time.time(),
                      command_id=command_id, version=version, question=question, changes=changes,
                      previous=previous, limits=job["limits"], continuation=job.get("pending_extension"))
        self.db.execute("INSERT INTO events(job,event) VALUES(?,?)", (job["id"], encode(record)))
        return True

    def advise(self, job_id, version, question, text):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            job = self.load(job_id)
            if text.strip().startswith("/extend"):
                try:
                    increments = parse_extension(text)
                except ValueError:
                    return False
                return increments is not None and self._extend_budget(job, version, question, increments)
            command = parse_command(text)
            quota = (command or {}).get("values", {})
            quota_reply = (command or {}).get("mode") in ("save", "confirm", "explain", "discard") and (
                set(job.get("operator_update", {}).get("requested", {})) == {"max_human_requests"})
            matched = (bool(text.strip()) and not job.get("advice")
                       and (not job.get("human_budget_blocked") or quota_reply
                            or (command or {}).get("mode") == "revoke_holding"
                            or (command is not None and command["mode"] == "edit" and set(quota) == {"max_human_requests"}))
                       and job.get("question") == question and job["version"] == version
                       and job.get("status") == "WAITING_INPUT")
            record = dict(kind="advice", time=time.time(), version=version,
                          question=question, matched=matched, text=text)
            if matched:
                # The same version can contain several questions and actions. Snapshot
                # the issue boundary in this transaction, before applying the answer.
                record["issued"] = dict(
                    version=version, epoch=self.latest_action(job["cell"]),
                    fact_versions=dict(job.get("fact_versions", {})), calls=job.get("calls", 0),
                    frames=sorted({frame for source in job.get("observation_sources", {}).values()
                                   for frame in source.get("frames", ()) if isinstance(frame, str)}),
                    limits=limits(dict(job, limits=dict(job.get("limits", {})))),
                    action_count=self.db.execute("SELECT count(*) FROM actions WHERE job=?", (job_id,)).fetchone()[0],
                    grasps={arm: base["action_id"] for arm, base in job.get("grasp_baselines", {}).items()
                            if base.get("action_id")})
                job["advice"] = text
                job.pop("budget_notice", None)
                job.pop("budget_waiting_for", None)
                job.get("operator_update", {}).pop("completed_instruction", None)
                clarification = job.get("clarification")
                if clarification and not job.get("human_budget_blocked"):
                    job.pop("clarification", None)
                    if command is None and not text.strip().startswith("/"):
                        job["answered_question"] = dict(id=question, question=clarification, answer=text,
                                                         epoch=record["issued"]["epoch"])
                if command is None:
                    remember_advice(job, record)
                else:
                    # One-shot commands must never become reusable instructions to R.
                    job["operator_request"] = dict(command, question=question, version=version)
                    record["command"] = command["mode"]
                self._operator_save(job)
            self.db.execute("INSERT INTO events(job,event) VALUES(?,?)", (job_id, encode(record)))
        return matched

    def actions(self, job):
        return [dict(row, details=json.loads(row["details"]), intent=json.loads(row["intent"]))
                for row in self.db.execute("SELECT * FROM actions WHERE job=? ORDER BY rowid", (job,))]

    def latest_action(self, cell):
        """A later dispatch in any job can invalidate a previous scene observation."""
        row = self.db.execute("SELECT id FROM actions WHERE cell=? AND state!='NOT_SENT' "
                              "ORDER BY rowid DESC LIMIT 1", (cell,)).fetchone()
        return row["id"] if row else None

    @staticmethod
    def _receipt(row):
        return ActionReceipt(row["id"], row["job"], row["path"], row["state"], json.loads(row["details"]))

    def outstanding(self, cell, job=None):
        return self.db.execute(
            "SELECT * FROM actions WHERE cell=? AND state IN ('PENDING','UNKNOWN','IN_FLIGHT')"
            " AND (? IS NULL OR job=?) ORDER BY rowid", (cell, job, job)).fetchone()

    def interrupted_action(self, job_id):
        """Return the most recently reconciled interruption, never an active command."""
        row = self.db.execute(
            "SELECT * FROM actions WHERE job=? AND state IN (?,?) ORDER BY updated DESC,rowid DESC LIMIT 1",
            (job_id, *INTERRUPTED_STATES)).fetchone()
        return self._receipt(row) if row else None

    def unconfirmed(self, cell):
        rows = self.db.execute(
            "SELECT id,job,state,intent FROM actions WHERE cell=? AND state IN "
            "('PENDING','UNKNOWN','IN_FLIGHT') ORDER BY rowid", (cell,))
        return [dict(id=row["id"], job=row["job"], state=row["state"],
                     device=json.loads(row["intent"]).get("device"),
                     operation=json.loads(row["intent"]).get("operation")) for row in rows]

    def has_receipt(self, job, path):
        return self.db.execute(
            "SELECT 1 FROM actions WHERE job=? AND path=? AND state != 'NOT_SENT'",
            (job, path)).fetchone() is not None

    def has_dispatched_child(self, job, path):
        """Match the original invocation subtree, never siblings with a shared prefix."""
        return self.db.execute(
            "SELECT 1 FROM actions WHERE job=? AND substr(path,1,?)=? AND state != 'NOT_SENT' LIMIT 1",
            (job, len(path)+1, path+".")).fetchone() is not None

    def motion_lock(self, cell):
        row = self.db.execute("SELECT * FROM motion_locks WHERE cell=?", (cell,)).fetchone()
        return dict(row) if row else None

    def unlock_motion(self, cell, lock_id, operator, evidence):
        """Clear only the software hold, without commanding a reset or enable."""
        if not operator.strip() or not evidence.strip():
            raise ValueError("Provide the operator's name and evidence from the workcell.")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            lock = self.motion_lock(cell)
            if not lock or lock["lock_id"] != lock_id:
                raise LookupError("The workcell lock ID does not match.")
            row = self.db.execute(
                "SELECT * FROM actions WHERE cell=? AND state IN ('PENDING','UNKNOWN','IN_FLIGHT')",
                (cell,)).fetchone()
            if row:
                raise Unresolved(self._receipt(row))
            record = dict(lock, operator=operator, evidence=evidence, kind="unlock", time=time.time())
            self.db.execute("DELETE FROM motion_locks WHERE cell=?", (cell,))
            self.db.execute("INSERT INTO events(job,event) VALUES(?,?)", (lock["job"], encode(record)))
        return record

    def submit(self, cell, job, path, intent, send, *, replay_only=False, checkpoint=None,
               expected_action=_UNBOUND):
        """Replay-only callers may read a matching completed receipt, never reserve a write."""
        # The reservation is committed before crossing the device boundary. A process
        # exit at that boundary leaves a PENDING action with an unknown outcome.
        uid = uuid4().hex
        stopping = intent.get("operation") == "stop_motion"
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            prior = self.db.execute("SELECT * FROM actions WHERE cell=? AND job=? AND path=?",
                                    (cell, job, path)).fetchone()
            if prior and prior["state"] != "NOT_SENT":
                if prior["state"] in ("PENDING", "UNKNOWN"):
                    raise Unresolved(self._receipt(prior))
                if prior["state"] in INTERRUPTED_STATES:
                    raise ActionInterrupted(self._receipt(prior))
                previous = json.loads(prior["intent"])
                if any(previous.get(k) != intent.get(k) for k in ("device", "operation", "calibration")):
                    raise ValueError("The device, operation or calibration changed for this action path. You cannot reuse its receipt.")
                # A plan revision may deliberately retain the same step. Only
                # that revision number is bookkeeping, not a command parameter.
                for key in ("version", "input_versions"):
                    previous.pop(key, None)
                current = action_values({k: v for k, v in intent.items() if k not in ("version", "input_versions")})
                if (replay_only or not stopping) and not same_action_value(previous, current):
                    raise ValueError("The target or parameters changed. You cannot reuse the old receipt. Plan a new action step.")
                if replay_only and prior["state"] != "COMPLETED":
                    raise Unresolved(self._receipt(prior))
                return self._receipt(prior)
            if replay_only:
                # Check again under the reservation lock. Reconciliation may
                # have changed a previously seen receipt to NOT_SENT.
                return None
            if stopping:
                # Stop requests may pass an unknown earlier motion. Keep its original
                # intent and receipt intact. Repeated stops invalidate stale unlock IDs.
                self.db.execute("INSERT OR REPLACE INTO motion_locks VALUES(?,?,?,?)",
                                (cell, uid, job, time.time()))
            else:
                lock = self.motion_lock(cell)
                if lock:
                    raise MotionLocked(f"Workcell {cell} is locked. An operator must verify its state and release software lock {lock['lock_id']}.")
                pending = self.outstanding(cell)
                if pending:
                    raise Unresolved(self._receipt(pending))
                if expected_action is not _UNBOUND and self.latest_action(cell) != expected_action:
                    raise ValueError("stale_action_input: workcell changed during motion preparation")
                if checkpoint is not None:
                    if checkpoint["id"] != job or checkpoint["cell"] != cell:
                        raise StaleCheckpoint("stale_checkpoint: action belongs to another task")
                    self.assert_current(checkpoint)
                    if intent.get("input_versions"):
                        from harness.runtime.observations import current
                        saved = self.load(job)
                        for key, version in intent["input_versions"].items():
                            if any(state.get("fact_versions", {}).get(key) != version or not current(state, key)
                                   for state in (checkpoint, saved)):
                                raise ValueError(f"stale_action_input: {key}")
            if prior:  # an explicitly unsent attempt remains available for audit
                self.db.execute("UPDATE actions SET path=path||':'||id WHERE id=?", (prior["id"],))
            self.db.execute("INSERT INTO actions VALUES(?,?,?,?,?,?,?,?)",
                            (uid, cell, job, path, "PENDING", encode(action_values(intent)), "{}", time.time()))
        try:
            data = send()
            state = data["state"]
            if state not in ("COMPLETED", "NOT_SENT", "IN_FLIGHT", "UNKNOWN"):
                state = "UNKNOWN"
        except Exception as exc:
            data = {"error": f"{type(exc).__name__}: {exc}"}
            state = "NOT_SENT" if getattr(exc, "state", None) == "NOT_SENT" else "UNKNOWN"
        with self.db:
            self.db.execute("UPDATE actions SET state=?,details=?,updated=? WHERE id=? AND state='PENDING'",
                            (state, encode(data), time.time(), uid))
            receipt = self._receipt(self.db.execute("SELECT * FROM actions WHERE id=?", (uid,)).fetchone())
        self.event(job, "action", receipt=receipt)
        if receipt.state in ("UNKNOWN", "PENDING"):
            raise Unresolved(receipt)
        if receipt.state in INTERRUPTED_STATES:
            raise ActionInterrupted(receipt)
        return receipt

    def record_feedback(self, receipt, data):
        """Conditionally commit evidence after waiting outside the write transaction."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT * FROM actions WHERE id=? AND job=?",
                                  (receipt.action_id, receipt.job_id)).fetchone()
            if row is None:
                raise LookupError("No such action")
            if row["state"] != "IN_FLIGHT" or self.motion_lock(row["cell"]):
                return self._receipt(row)
            feedback = data["feedback"]
            achieved = data.get("state") == "COMPLETED" and feedback.get("stable") is True and not feedback.get("gaps")
            status = "COMPLETED" if achieved else "IN_FLIGHT"
            details = dict(json.loads(row["details"]), feedback=feedback, state=status)
            now = time.time()
            self.db.execute("UPDATE actions SET state=?,details=?,updated=? WHERE id=? AND state='IN_FLIGHT'",
                            (status, encode(details), now, receipt.action_id))
            event = dict(kind="motion_feedback", time=now, action_id=receipt.action_id,
                         state=status, feedback=feedback)
            self.db.execute("INSERT INTO events(job,event) VALUES(?,?)", (receipt.job_id, encode(event)))
            return self._receipt(self.db.execute("SELECT * FROM actions WHERE id=?", (receipt.action_id,)).fetchone())

    def reconcile(self, uid, outcome, operator, evidence):
        if outcome not in RECONCILIATION_OUTCOMES or not operator.strip() or not evidence.strip():
            raise ValueError("Provide a valid receipt status, the operator's name and verification evidence.")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT * FROM actions WHERE id=?", (uid,)).fetchone()
            if row is None or row["state"] not in ("UNKNOWN", "PENDING", "IN_FLIGHT"):
                raise LookupError(f"no outstanding action {uid}")
            record = dict(operator=operator, evidence=evidence, previous=row["state"],
                          time=time.time(), outcome=outcome)
            data = dict(json.loads(row["details"]), reconciliation=record, state=outcome)
            self.db.execute("UPDATE actions SET state=?,details=?,updated=? WHERE id=?",
                            (outcome, encode(data), time.time(), uid))
            self.db.execute("INSERT INTO events(job,event) VALUES(?,?)", (row["job"], encode(
                dict(kind="reconcile", action_id=uid, **record))))
        return record
