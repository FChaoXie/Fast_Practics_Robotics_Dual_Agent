"""Loopback task dashboard. Preview pixels have no path into task facts or planner inputs."""
from __future__ import annotations

from contextlib import ExitStack, closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import sqlite3
import sys
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

from harness.motion.action_feedback import policy_for
from harness.runtime.cell import Workcell, read_cell
from harness.grasp.grasp_recovery import lift_receipt_id, review_limits
from harness.grasp.holding_reports import pending_path
from harness.runtime.journal import Journal
from harness.planner.progress import (budget_blockers, budget_snapshot, exhausted_limits,
                                      parse_extension, reasoning)
from harness.resilience.recovery import path_of

WEB = Path(__file__).resolve().parents[1] / "web"
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/app.css": ("app.css", "text/css")}
TERMINAL = {"CANCELLED", "SUCCEEDED", "RETURNED", "FAILED"}


def _brief(value, depth=0, *, full_text=False):
    """Bound nested event size. Never ship arrays, inline pictures or credentials to the page."""
    if depth >= 5:
        return "…"
    if isinstance(value, dict):
        skip = {"rgb", "depth", "masks", "image", "images", "pixels_rgb", "base64", "image_url",
                "api_key", "token", "password", "authorization", "data", "points", "cloud", "headers"}
        return {k: _brief(v, depth+1) for k, v in list(value.items())[:24] if k.lower() not in skip}
    if isinstance(value, list):
        return [_brief(v, depth+1) for v in value[:12]] + (["…"] if len(value) > 12 else [])
    if isinstance(value, str):
        text = value if full_text else value[:500]
        return "…" if "data:image/" in text.lower() else text
    return value


def _recent(db, job_id):
    events = []
    for seq, raw in db.execute("SELECT seq,event FROM events WHERE job=? ORDER BY seq DESC LIMIT 80", (job_id,)):
        event = json.loads(raw)
        kind = event.get("kind")
        if kind == "plan":
            event = {key: event.get(key) for key in ("time", "kind", "version", "reason", "usage")}
        events.append(dict(_brief(event), seq=seq))
    actions = [dict(id=row[0], state=row[1], updated=row[2], intent=_brief(json.loads(row[3])),
                    details=_brief(json.loads(row[4]))) for row in db.execute(
                        "SELECT id,state,updated,intent,details FROM actions WHERE job=? ORDER BY rowid DESC LIMIT 40",
                        (job_id,))]
    return events, actions


def _lift_summary(db, job, workcell):
    """Use the actual inner trial and its receipt, even outside the recent action window."""
    step = job["steps"][job["position"]]
    standalone = step["tool"] == "probe_lift"
    path = pending_path(job)
    if not path:
        if not standalone:
            return {}
        path = path_of(job)  # A legacy job may lack the saved stage.
    action_id = lift_receipt_id(db, job["id"], path)
    if not action_id:
        return dict(completed_lift=False)
    summary = dict(completed_lift=True, lift_path=path, direct_lift=standalone and path == path_of(job))
    stage = job.get("manipulation", {}).get(path, {})
    if (stage.get("lift") or {}).get("action_id") != action_id:
        return summary
    summary["lift_action_id"] = action_id
    assessment = stage.get("latest_assessment") or {}
    if assessment and assessment.get("action_id", action_id) == action_id:
        summary["latest_assessment"] = _brief({k: assessment.get(k) for k in ("visual_support", "contact", "assessment")})
    arm = stage.get("before_lift", {}).get("arm")
    trial = job.get("grasp_baselines", {}).get(arm, {})
    if trial.get("action_id") != stage.get("lift_criteria", {}).get("close_id"):
        trial = {}
    summary["can_report_holding"] = bool(trial and not trial.get("invalid_gaps") and not trial.get("lift"))
    report = job.get("holding_report") or {}
    if (summary["can_report_holding"] and report.get("action_id") == action_id
            and report.get("source") in ("operator", "model") and report.get("status") == "reported_held"
            and report.get("close_id", trial["action_id"]) == trial["action_id"]):
        latest = db.execute("SELECT id FROM actions WHERE cell=? AND state!='NOT_SENT' ORDER BY rowid DESC LIMIT 1",
                            (job["cell"],)).fetchone()
        if latest and report.get("epoch", action_id) == latest[0]:
            summary["holding_report"] = _brief({k: report.get(k) for k in ("source", "status", "message", "action_id")})
    try:
        policy = policy_for(workcell, job["task"]) if workcell else job["task"].get("feedback_monitor", {})
        summary["lift_review"] = review_limits(stage, action_id, policy, trial)
    except ValueError:
        pass  # Never display invalid or mismatched settings as applied.
    return summary


def _summary(db, job_id, cell, workcell=None):
    row = db.execute("SELECT document,signal FROM jobs WHERE id=? AND cell=?", (job_id, cell)).fetchone()
    if row is None:
        raise KeyError("No such task at this workcell")
    job = json.loads(row[0])
    events, actions = _recent(db, job_id)
    if workcell and "criterion_status" not in job and job.get("completion_criteria"):
        # Older archives predate per-criterion evidence. Derive the display from
        # receipts on the same read transaction. Never dispatch or save this view.
        from harness.validation import completion
        log = Journal.read_view(db)
        completion.progress_context(SimpleNamespace(log=log, cell=workcell), job, log.actions(job_id))
    progress = reasoning(job)
    steps = job.get("steps", [])
    goal = job["task"]["goal"]
    pending = job.get("pending_criteria")
    criteria = [goal, *job.get("completion_criteria", [])]
    fields = ("id", "version", "status", "reason", "position", "planning", "captures", "replans",
              "expected_rounds", "main_rounds", "request_counts", "last_motion_preview",
              "last_dispatch", "last_controller_wait", "question", "human_budget_blocked", "planner_mode", "failure",
              "probe_guidance", "pose_attempts", "observed_effects", "last_motion_check", "operator_update",
              "skip_offer", "parameter_overrides", "holding_decisions", "experience_tokens")
    # The operator needs every line of the current question to answer it.
    # Keep duplicate event text and nested diagnostics bounded.
    waiting = job.get("status") == "WAITING_INPUT"
    summary = {key: _brief(job[key], full_text=waiting and key == "reason") for key in fields if key in job}
    summary["parameter_history"] = _brief(job.get("parameter_history", [])[-8:])
    cursor = job.get("position", 0)
    if waiting and cursor < len(steps):
        summary.update(_lift_summary(db, job, workcell))
        if not summary.get("completed_lift"):
            from harness.grasp.grasp_recovery import pending_close
            # The dashboard has a read-only connection and no execution backend.
            if workcell and job.get("grasp_baselines"):
                log = Journal.read_view(db)
                binding = pending_close(SimpleNamespace(cell=workcell, log=log), job)
                if binding:
                    summary.update(pending_close=binding["action_id"], can_report_holding=True)
                    report = job.get("holding_report", {})
                    if report.get("action_id") == binding["action_id"]:
                        summary["holding_report"] = _brief(report)
    summary["criterion_status"] = [_brief(item) for item in job.get("criterion_status", [])]
    summary["budget_sources"] = job.get("budget_sources", {})
    summary.update(goal=goal, rounds_limit=progress["rounds_limit"], signal=row[1], events=events, actions=actions, advice_pending=bool(job.get("advice")),
                   outline=job.get("outline") or job.get("reference_outline", []),
                   reference=job.get("reference_outline", []),
                   steps=[{"name": s["tool"], "label": s.get("as"), "args": _brief(s.get("args", {}))}
                          for s in steps],
                   criteria=criteria, pending=criteria if pending is None else pending,
                   budgets=budget_snapshot(job), budget_notice=job.get("budget_notice", ""),
                   exhausted_limits=exhausted_limits(job), budget_blockers=budget_blockers(job),
                   effective_main_remaining=progress["effective_main_remaining"],
                   severity=progress["severity"], pace=progress["pace"], reminder=_brief(progress["round_instruction"]),
                   remaining_percent=progress["remaining_percent"])
    return summary


def _telemetry(backend, arm):
    """Use only cached samples from already attached PiPER ports. Never open a CAN bus here."""
    result = {"id": arm, "state": "idle"}
    if not hasattr(backend, "monitor_feedback"):
        return result
    try:
        data = backend.monitor_feedback(arm)
        for key, sample in data.items():
            age = time.time() - sample["sdk_timestamp"]
            if not 0 <= age <= 1:
                if result["state"] == "idle":
                    result["state"] = "stale"
                continue
            if key == "get_end_pose":
                matrix = sample["T_base_tcp"]
                result["xyz"] = [round(matrix[i][3] * 1000, 2) for i in range(3)]
            elif key == "get_gripper_feedback":
                result.update(width=round(sample["width_m"] * 1000, 2), effort=round(sample["effort_nm"], 3))
            elif key == "get_joints":
                result["joints"] = [round(math.degrees(v), 2) for v in sample["q_rad"]]
            result["state"] = "live"
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError, IndexError, KeyError, OSError, RuntimeError):
        return dict(id=arm, state="error")
    return result


class Dashboard:
    """Task and preview share a Workcell. Web threads never drive it or share its SQLite connection."""

    def __init__(self, journal, cell, port, *, session=None, cameras=False):
        path = journal.db.execute("PRAGMA database_list").fetchone()[2]
        if not path:
            raise ValueError("The dashboard requires a file-backed database.")
        self.path = Path(path)
        self.cell = cell
        self.session = session
        self.preview = None
        if cameras:
            from harness.monitoring.monitor_cameras import CameraMonitor
            self.preview = CameraMonitor(cell)
        self.port = port
        self.token = secrets.token_urlsafe(24)
        self.instance = secrets.token_hex(8)
        self.control_lock = threading.Lock()
        self.pause_requested = False
        self.paused = threading.Event()
        self.wake = threading.Event()
        self.finished = False
        self.last_sent = threading.Event()
        self.viewed = False

    def __enter__(self):
        server = ThreadingHTTPServer(("127.0.0.1", self.port), _Handler)
        self.server = server
        server.ui = self
        self.port = server.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        self.worker = threading.Thread(target=server.serve_forever, args=(.1,), daemon=True)
        try:
            if self.preview:
                self.preview.start()
            self.worker.start()
        except BaseException:
            server.server_close()
            if self.preview:
                self.preview.close()
            raise
        print(f"FPMA Dashboard  {self.url}/", file=sys.stderr, flush=True)
        return self

    def __exit__(self, *exc):
        self.finished = True
        self.server.shutdown()
        self.server.server_close()
        self.worker.join()
        if self.preview:
            self.preview.close()

    def run(self, task, job_id, options):
        session = self.session
        result = session.follow(job_id, **options) if job_id else session.run(task, **options)
        # A restart may reattach to a saved question once. Later UI resumes
        # belong to this process and should follow the usual pause semantics.
        options = dict(options)
        options.pop("wait_for_reply", None)
        options.pop("allow_seated_release", None)
        # Only a pause from this UI keeps the live process attached. Terminal
        # interrupts and --once retain their ordinary return semantics.
        while (result.status == "PAUSED" and result.reason == "pause" and self.pause_requested
               and options.get("wait", True)):
            self.wake.clear()
            self.paused.set()
            try:
                while not self.wake.wait(.25):
                    if session.log.load(result.job_id)["signal"] == "cancel":
                        break
            except KeyboardInterrupt:
                break
            finally:
                self.paused.clear()
            self.pause_requested = False
            result = session.follow(result.job_id, **options)
        self.finished = True
        if self.viewed:
            self.last_sent.wait(1.25)
        return result

    def snapshot(self, selected=None):
        cell = self.cell.id
        active = self.session.active_job_id if self.session else None
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=.35)) as db:
            db.execute("BEGIN")
            jobs = [dict(id=r[0], status=r[1], goal=r[2]) for r in db.execute(
                "SELECT id,json_extract(document,'$.status'),substr(json_extract(document,'$.task.goal'),1,60)"
                " FROM jobs WHERE cell=? ORDER BY rowid DESC LIMIT 50", (cell,))]
            current = selected or active or (jobs[0]["id"] if jobs and not self.session else None)
            job = _summary(db, current, cell, self.cell) if current else None
            locked = bool(db.execute("SELECT 1 FROM motion_locks WHERE cell=?", (cell,)).fetchone())
            pending = db.execute("SELECT count(*) FROM actions WHERE cell=? AND state IN "
                                 "('PENDING','IN_FLIGHT','UNKNOWN')", (cell,)).fetchone()[0]
        devices = self.cell.config["devices"]
        cameras = self.preview.status() if self.preview else [
            dict(id=d["id"], state="off", error="Live preview is off.") for d in devices if d["kind"] == "camera"]
        arms = [_telemetry(self.cell.backend, d["id"]) for d in devices if d["kind"] == "arm"]
        return dict(cell=cell, instance=self.instance, platform=self.cell.config["platform"], jobs=jobs, active_id=active,
                    task=job, cameras=cameras, arms=arms, locked=locked, outstanding=pending,
                    controls=bool(active and active == current and not self.finished),
                    resumable=self.paused.is_set() and not self.wake.is_set(),
                    mode="task" if self.session else "preview" if self.preview else "journal",
                    finished=self.finished)

    def control(self, data):
        """Only operate the attached job. No steps, verification edits, unlocks or device calls."""
        if not isinstance(data, dict):
            raise ValueError("Malformed request.")
        job_id = data.get("job")
        with self.control_lock:
            if not (self.session and job_id and job_id == self.session.active_job_id and not self.finished):
                raise ValueError("You can control only the task linked to this terminal.")
            with closing(Journal(self.path)) as log:
                # Advice performs its own versioned transaction. Signals must
                # lock the version check and write together, too.
                if data.get("action") != "advise":
                    log.db.execute("BEGIN IMMEDIATE")
                job = log.load(job_id)
                status, signal, op = job["status"], job["signal"], data.get("action")
                if (job["cell"] != self.cell.id or data.get("version") != job["version"]
                        or status in TERMINAL or signal == "cancel"):
                    raise ValueError("Task status changed. Refresh and try again.")
                if op == "advise" and not signal:
                    text = data.get("text")
                    if (not isinstance(text, str) or not 0 < len(text.strip()) <= 2000
                            or (text.strip().startswith("/") and text.strip() != "/retry"
                                and parse_extension(text) is None)):
                        raise ValueError("Enter a suggestion, /retry, /extend 20 or /extend requests=20 calls=100.")
                    if not data.get("question") or not log.advise(job_id, job["version"], data["question"], text.strip()):
                        raise ValueError("The question changed, already has a reply, or needs a budget extension.")
                    return
                if op == "resume" and self.paused.is_set() and status == "PAUSED" and signal == "pause":
                    if log.motion_lock(self.cell.id) or log.outstanding(self.cell.id):
                        raise ValueError("The workcell is locked or has a pending action receipt. Check the terminal first.")
                    if self.wake.is_set():
                        raise ValueError("Resume already requested.")
                    self.wake.set()
                    return
                if op not in ("pause", "cancel") or (op == "pause" and (signal or status == "PAUSED")):
                    raise ValueError("This action is unavailable in the current state.")
                if op == "pause":
                    self.pause_requested = True
                log.signal(job_id, op)
                if op == "cancel":
                    self.wake.set()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, mime, content):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; "
                         "object-src 'none'; base-uri 'none'; form-action 'none'")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status, value):
        self._send(status, "application/json; charset=utf-8", json.dumps(
            value, ensure_ascii=False, allow_nan=False).encode())

    def _local(self):
        ui = self.server.ui
        return self.headers.get("Host") == f"127.0.0.1:{ui.port}" and self.headers.get(
            "Sec-Fetch-Site", "none") in ("same-origin", "none")

    def do_GET(self):
        if not self._local():
            return self._json(403, {"error": "Local access only."})
        ui = self.server.ui
        route = urlsplit(self.path)
        try:
            if route.path in ASSETS:
                filename, mime = ASSETS[route.path]
                content = (WEB / filename).read_bytes()
                if route.path == "/":
                    content = content.replace(b"__TOKEN__", ui.token.encode()).replace(
                        b"__INSTANCE__", ui.instance.encode())
                return self._send(200, mime + "; charset=utf-8", content)
            if route.path == "/api/state":
                snap = ui.snapshot(parse_qs(route.query).get("job", [None])[0])
                self._json(200, snap)
                ui.viewed = True
                if snap["finished"]:
                    ui.last_sent.set()
                return
            if route.path.startswith("/camera/") and ui.preview:
                image = ui.preview.jpeg(unquote(route.path[len("/camera/"):]))
                if image:
                    return self._send(200, "image/jpeg", image)
                return self._send(204, "image/jpeg", b"")
        except KeyError:
            pass
        except sqlite3.Error:
            return self._json(503, {"error": "Task history is temporarily unavailable."})
        self._json(404, {"error": "Resource not found."})

    def do_POST(self):
        ui = self.server.ui
        if (not self._local() or self.path != "/api/control" or self.headers.get("Origin") != ui.url
                or self.headers.get("Content-Type") != "application/json"
                or self.headers.get("X-FPMA-Token") != ui.token):
            return self._json(403, {"error": "The request origin does not match. Reopen this page."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 12288:
                raise ValueError("Invalid request length.")
            self.connection.settimeout(3)
            ui.control(json.loads(self.rfile.read(size)))
        except (ValueError, KeyError, OSError) as exc:
            return self._json(409, {"error": str(exc)})
        except sqlite3.Error:
            return self._json(503, {"error": "Task history is temporarily unavailable."})
        self._json(200, {"ok": True})


def standalone(journal, platform, port, cameras):
    config, calibration = read_cell(platform)
    # A log-only view should not start a simulator, a CAN interface or a camera.
    backend = None if cameras and config["platform"] == "piper" else ExitStack()
    with Workcell(config, calibration, backend=backend) as cell:
        with Dashboard(journal, cell, port, cameras=cameras):
            try:
                threading.Event().wait()
            except KeyboardInterrupt:
                return {"closed": True}
