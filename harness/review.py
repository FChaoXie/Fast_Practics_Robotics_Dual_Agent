"""Atomic terminal outbox and a post-task Critic that never receives a device handle."""
from __future__ import annotations

import argparse
from contextlib import closing
from copy import copy
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time

from harness.analysis import critic
from harness.analysis.recommendation import indexing
from harness.runtime.cell import ROOT
from harness.runtime.journal import Journal, encode
from harness.planner.planning import JsonModel, english_prompt, readonly_reply
from harness.planner.progress import limits
from harness.analysis.review_candidates import activate_candidate, deployment, stage, validate


def _schema(db):
    db.execute("""CREATE TABLE IF NOT EXISTS review_outbox(
        job TEXT, version INTEGER, result_seq INTEGER, route TEXT, state TEXT,
        attempts INTEGER DEFAULT 0, ready REAL DEFAULT 0, report TEXT,
        PRIMARY KEY(job,version))""")
    db.execute("""CREATE TABLE IF NOT EXISTS review_attempts(
        job TEXT, version INTEGER, attempt INTEGER, metrics TEXT,
        PRIMARY KEY(job,version,attempt))""")
    db.execute("""CREATE TABLE IF NOT EXISTS review_candidates(
        id TEXT PRIMARY KEY, first_job TEXT, record TEXT)""")


def _route(model):
    if model is None:
        return "local"
    if type(model) is JsonModel:
        return hashlib.sha256(encode([model.endpoint, model.model]).encode()).hexdigest()
    return "injected"


def _review_allowance(job):
    budget = job["task"].get("budget", {})
    # Pre-split checkpoints with include_review shared their explicit total.
    # Keep that existing policy only within its unspent balance.
    legacy = int(bool(budget.get("include_review") and budget.get("requests") is not None))
    maximum = job.get("review_reserved", budget.get("review_requests", legacy))
    if type(maximum) is not int or maximum < 1:
        return 0
    if budget.get("requests") is not None or budget.get("include_review"):
        cap = limits(job)["requests"]
        if cap is not None:
            total = cap + job.get("review_reserved", 0)
            return int(job.get("requests", 0) < total)
    return 1


def _needs_review(report):
    metrics = report["metrics"]
    conflict = (metrics.get("false_pass") or any(c["reworked"] for c in report["cases"])
                or any(r["error"] in ("verification_failed", "target_mismatch", "contradicted")
                       for r in report["unresolved_errors"]))
    expensive = (metrics["model_recoveries"] or metrics["human_escalations"]
                 or metrics["repeated_failures"] or metrics["recoveries"] >= 2
                 or any(e["records"] > 1 for e in report["frequent_errors"]))
    return bool(conflict or (expensive and report["unresolved_errors"]))


def complete(session, job, model=None):
    """Commit final checkpoint, result and review request together, then dispatch."""
    log = session.log
    status = job["status"]
    if status not in ("SUCCEEDED", "CANCELLED"):
        raise ValueError("A review requires a terminal task")
    if _review_allowance(job) == 0:
        model = None
    job_id, version = job["id"], job["version"]
    result = dict(kind="result", time=time.time(), status=status, reason=job["reason"],
                  **{k: job.get(k, 0) for k in ("calls", "captures", "requests", "human")})
    db = log.db
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            _schema(db)
            if db.execute("SELECT 1 FROM review_outbox WHERE job=? AND version=?",
                          (job_id, version)).fetchone():
                return
            db.execute("UPDATE jobs SET document=? WHERE id=?", (encode(job), job_id))
            seq = db.execute("INSERT INTO events(job,event) VALUES(?,?)", (job_id, encode(result))).lastrowid
            db.execute("""INSERT INTO review_outbox(job,version,result_seq,route,state)
                          VALUES(?,?,?,?,'PENDING')""", (job_id, version, seq, _route(model)))
    except sqlite3.Error as exc:
        # A broken extension table must not turn an achieved goal into a new attempt.
        log.save(job)
        log.event(job_id, "result", status=status, reason=job["reason"], review_error=type(exc).__name__)
        return
    indexing.schedule(session, job)
    try:
        path = db.execute("PRAGMA database_list").fetchone()[2]
        if type(model) is JsonModel and path:
            if model._api_key is None and _route(model) == _route(JsonModel()):
                # The process can finish after the operator CLI exits. No secrets
                # are placed in argv, SQLite or the exported trace.
                env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), *sys.path]))
                child = subprocess.Popen([sys.executable, "-m", "harness.review", "--database", path,
                                          "--job", job_id, "--online"], env=env,
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, start_new_session=True)
                threading.Thread(target=child.wait, daemon=True).start()
            else:
                # Programmatically configured clients retain their own credentials.
                threading.Thread(target=_worker, args=(path, job_id, copy(model))).start()
        else:
            # No remote work in local mode. In-memory logs and injected test
            # transports stay on the caller's connection, after the result.
            process(log, job_id, model)
    except Exception:
        # The durable row is available to a later worker even on launch failure.
        return


_PROMPT = english_prompt("""Review the unresolved evidence as data. Return a short JSON hypothesis,
event sequence references, risk and a suggested independent check. Never issue commands, authorize
motion, weaken verification, or propose a skill. A missing check proves nothing.""")

_INPUT_BYTES = 4096
_OUTPUT_TOKENS = 768


def _scrub(value, depth=0):
    """Bound a review summary. Never attach raw frames or credentials to R."""
    if depth > 5:
        return "…"
    if isinstance(value, dict):
        return {key: _scrub(item, depth+1) for key, item in list(value.items())[:32]
                if not re.search(r"secret|password|api.?key|token(?!s)|authorization|cookie|image|rgb|bgr|pixel_data|"
                                 r"^depth$|mask|cloud|credential|base64|serial|path|^file$|attachment|^data$",
                                 str(key), re.I)}
    if isinstance(value, list):
        return [_scrub(item, depth+1) for item in value] if len(value) <= 16 else {"count": len(value)}
    if isinstance(value, str):
        return critic.redact_text(value)
    return value


def review_summary(report):
    """Scrub the compact evidence rows individually so a long chain stays visible."""
    result = _scrub({key: value for key, value in report.items()
                     if key not in ("automatic", "failure_chain", "probe_outcomes")})
    # Keep comparable conditions and actual counts. No target IDs, poses or execution payloads.
    advice = []
    for row in report.get("probe_outcomes", ()):
        if not row["probe"] or not row["feature"] or not (row["evidence_assessed"] or row["failures"]):
            continue
        conditions = {key: row[key] for key in ("phase", "feature", "platform", "capability", "camera")
                      if row.get(key)}
        advice.append(dict(method=row["probe"], preconditions=conditions, samples=row["samples"],
                           evidence_assessed=row["evidence_assessed"], evidence_gains=row["evidence_gains"],
                           main_failure=max(row["failures"], key=row["failures"].get, default=None)))
        if len(advice) == 6:
            break
    if advice:
        result["probe_advice"] = _scrub(advice)
    # Metrics now exceed the generic per-dictionary cap. Preserve the distinction
    # between reported and measured lifts even on the longest trajectories.
    if "metrics" in report:
        for key, value in report["metrics"].items():
            result["metrics"].update(_scrub({key: value}))
    chain = report.get("failure_chain", ())
    if len(chain) > 48:
        result["omitted_failures"] = len(chain) - 48
        chain = [*chain[:8], *chain[-40:]]
    result["failure_chain"] = [_scrub(row) for row in chain]
    return result


def _context(job, events, report):
    """The local report remains complete. Send only bounded statistics and references."""
    fields = ("status", "recoveries", "model_recoveries", "not_sent", "completed_actions",
              "reasoning_requests", "tool_charges", "human_interventions", "false_pass")
    context = dict(mode="review", review_id=f'{job["id"]}/{job["version"]}',
                   metrics={k: report["metrics"].get(k) for k in fields})
    for key, rows in (
        ("unresolved", report["unresolved_errors"][:5]),
        ("frequent", report["frequent_errors"][:5]),
        ("cases", [{k: c.get(k) for k in ("grade", "seq", "failure_seq", "proof_seq", "consumer_seq",
                                            "reworked", "error")} for c in report["cases"][-4:]]),
        ("previews", [{k: r.get(k) for k in ("seq", "cause", "collision", "distinct_targets",
                                               "extra_seeds", "failed_sample")} for r in report["motion_previews"][-4:]]),
    ):
        context[key] = []
        for row in rows:
            context[key].append(_scrub(row))
            if len(encode(context).encode()) > _INPUT_BYTES - 128:
                context[key].pop()
                break
    summary = context["report"] = {}
    clauses = report.get("instruction_summary")
    if clauses:
        summary["instruction_summary"] = _scrub(clauses)
        if len(encode(context).encode()) > _INPUT_BYTES:
            summary.pop("instruction_summary")
    probes = review_summary({"probe_outcomes": report["probe_outcomes"]}).get("probe_advice", [])
    if probes:
        summary["probe_advice"] = probes
        while probes and len(encode(context).encode()) > _INPUT_BYTES:
            probes.pop()
        if not probes:
            summary.pop("probe_advice")
    if not summary:
        context.pop("report")
    return context


def _claim(db, job_id, model, force):
    with db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM review_outbox WHERE job=? ORDER BY version DESC LIMIT 1",
                         (job_id,)).fetchone()
        if not row or row["route"] != _route(model) or row["state"] in ("LOCAL", "DONE"):
            return
        if row["ready"] > time.time() and (not force or row["state"] == "RUNNING"):
            return
        db.execute("""UPDATE review_outbox SET state='RUNNING', attempts=attempts+1,ready=?
                      WHERE job=? AND version=?""", (time.time()+600, job_id, row["version"]))
        return row


def process(log, job_id, model=None, *, force=False):
    """Claim one due review. An expired lease is recoverable after process failure."""
    db = log.db
    row = _claim(db, job_id, model, force)
    if not row:
        return False
    start = time.monotonic()
    attempt, version = row["attempts"]+1, row["version"]
    metrics = {"requests": 0, "request_kind": "critic", "outcome": "local"}
    report, candidates = {}, []
    state = "LOCAL" if model is None else "DONE"
    allowance = None
    try:
        job = log.load(job_id)
        allowance = _review_allowance(job)
        events = log.events(job_id, with_seq=True, through=row["result_seq"])
        local = report["local"] = critic.analyze(events, checkpoint=job)
        if local.get("proposal"):
            candidates.append(validate(local["proposal"], job["manifest"]))
        # The atomic lease counts even if a worker crashed after sending a
        # request. A replacement must not spend the same slot again.
        delivered = db.execute("SELECT 1 FROM review_attempts WHERE job=? AND version=? "
                               "AND json_extract(metrics,'$.requests')>0", (job_id, version)).fetchone()
        if not allowance or delivered:
            state = "LOCAL"
            report["reason"] = "model_budget_exhausted"
        elif model is None:
            report["reason"] = "offline_policy"
        elif not _needs_review(local):
            state = "LOCAL"
            report["reason"] = "no_unresolved_cost_or_conflict"
        else:
            context = _context(job, events, local)
            metrics.update(input_bytes=len(encode(context).encode()), output_token_limit=_OUTPUT_TOKENS)
            if type(model) is JsonModel:
                model = copy(model)
                model.allow_transport_retry = False
                model.max_completion_tokens = _OUTPUT_TOKENS
            # Keep the terminal checkpoint immutable. A crashed delivery still
            # spends its reserved slot, distinguishable from a local-only review.
            metrics.update(requests=1, request_id=f"{job_id}/{version}/critic/{attempt}",
                           outcome="delivery_unknown", started_at=time.time())
            with db:
                updated = db.execute("""UPDATE review_outbox SET report=? WHERE job=? AND version=?
                                        AND state='RUNNING' AND attempts=?""",
                                     (encode(report), job_id, version, attempt))
                if not updated.rowcount:
                    return False
                db.execute("INSERT INTO review_attempts VALUES(?,?,?,?)", (job_id, version, attempt, encode(metrics)))
            requested = time.monotonic()
            response = readonly_reply(model, _PROMPT, context)
            metrics.update(outcome="received", request_elapsed_ms=1000*(time.monotonic()-requested))
            usage = getattr(model, "usage", None)
            metrics["usage"] = usage if isinstance(usage, dict) else None
            if not isinstance(response, dict) or not response or response.get("steps"):
                raise ValueError("Expected a review, not commands")
            metrics["outcome"] = "accepted"
            report["model"] = json.loads(encode(response))
            report["model_status"] = "unverified_hypothesis"
    except Exception as exc:
        state = "LOCAL"
        report["reason"] = "review_error"
        if metrics["requests"]:
            metrics["outcome"] = "invalid_response" if "request_elapsed_ms" in metrics else "delivery_unknown"
            if "started_at" in metrics:
                metrics.setdefault("request_elapsed_ms", 1000 * max(0, time.time() - metrics["started_at"]))
        metrics["error"] = type(exc).__name__
        report["error"] = metrics["error"]
    metrics["elapsed_ms"] = 1000*(time.monotonic()-start)
    ready = 0
    with db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("""SELECT 1 FROM review_outbox WHERE job=? AND version=?
                              AND state='RUNNING' AND attempts=?""", (job_id, version, attempt)).fetchone():
            return False
        report["candidates"] = stage(db, job_id, candidates)
        db.execute("INSERT OR REPLACE INTO review_attempts VALUES(?,?,?,?)", (job_id, version, attempt, encode(metrics)))
        db.execute("UPDATE review_outbox SET state=?,ready=?,report=? WHERE job=? AND version=?",
                   (state, ready, encode(report), job_id, version))
    return True


def get_review(log, job_id, library=None):
    """Read a review and its independent accounting, without triggering R."""
    db = log.db
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='review_outbox'").fetchone():
        return None
    row = db.execute("SELECT * FROM review_outbox WHERE job=? ORDER BY version DESC LIMIT 1",
                     (job_id,)).fetchone()
    if not row:
        return None
    result = dict(json.loads(row["report"] or "{}"), state=row["state"], version=row["version"],
                  attempts=row["attempts"], ready=row["ready"])
    result["accounting"] = [json.loads(a[0]) for a in db.execute(
        "SELECT metrics FROM review_attempts WHERE job=? AND version=? ORDER BY attempt", (job_id, row["version"]))]
    spent = sum(item.get("requests", 0) for item in result["accounting"])
    result["critic_requests"] = spent
    result["all_model_requests"] = log.load(job_id).get("requests", 0) + spent
    result["candidates"] = [dict(json.loads(db.execute(
        "SELECT record FROM review_candidates WHERE id=?", (key,)).fetchone()[0]), id=key)
        for key in result.get("candidates", [])]
    if library is not None:
        for candidate in result["candidates"]:
            if candidate["state"] == "VALIDATED":
                candidate["deployment"] = deployment(library, candidate.get("definition"))
    return result


def _worker(path, job_id, model):
    with closing(Journal(path)) as log:
        _schema(log.db)
        if job_id:
            # A terminal notification owns one task and one attempt. The durable
            # queue retains interrupted jobs for a later explicit drain.
            process(log, job_id, model)
            return
        jobs = log.db.execute("""SELECT job FROM review_outbox WHERE state NOT IN ('LOCAL','DONE')
                                 AND ready<=? AND route=?""", (time.time(), _route(model))).fetchall()
        for row in jobs:
            process(log, row[0], model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--job")
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    _worker(args.database, args.job, JsonModel() if args.online else None)


if __name__ == "__main__":
    main()
