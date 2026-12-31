"""Job checkpoints and one durable action journal per workcell in SQLite."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import json
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

import numpy as np

from .advice import remember_advice
from .cell import ROOT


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


INTERRUPTED_STATES = ("ABORTED", "PARTIAL")
RECONCILIATION_OUTCOMES = ("COMPLETED", "NOT_SENT", *INTERRUPTED_STATES)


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

    def close(self):
        self.db.close()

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
        with self.db:
            self.db.execute("INSERT INTO jobs(id,cell,document) VALUES(?,?,?)",
                            (job["id"], job["cell"], encode(job)))

    def save(self, job):
        with self.db:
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

    def advise(self, job_id, version, question, text):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            job = self.load(job_id)
            matched = (bool(text.strip()) and not job.get("advice")
                       and (not job.get("human_budget_blocked") or text == "/extend")
                       and job.get("question") == question and job["version"] == version
                       and job.get("status") == "WAITING_INPUT")
            record = dict(kind="advice", time=time.time(), version=version,
                          question=question, matched=matched, text=text)
            if matched:
                job["advice"] = text
                remember_advice(job, record)
                self.db.execute("UPDATE jobs SET document=? WHERE id=?", (encode(job), job_id))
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

    def submit(self, cell, job, path, intent, send):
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
                previous.pop("version", None)
                current = action_values({k: v for k, v in intent.items() if k != "version"})
                if not stopping and not same_action_value(previous, current):
                    raise ValueError("The target or parameters changed. You cannot reuse the old receipt. Plan a new action step.")
                return self._receipt(prior)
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
