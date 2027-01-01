"""A derived index beside the journal. The only writable connection is to this index."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from statistics import median
import time

from .classification import classify
from .evidence import project
from .summary import summarize

_VERSION = 2
_CASES = "CREATE TABLE cases(job TEXT, effect TEXT, seq INTEGER, body TEXT, PRIMARY KEY(job,seq))"
_TABLES = {"summaries", "observations", "choices", "faults"}
_SCHEMA = """
CREATE TABLE summaries(job TEXT PRIMARY KEY, family TEXT, platform TEXT,
    through INTEGER, metadata TEXT, body TEXT);
CREATE INDEX by_family ON summaries(family,platform);
CREATE TABLE observations(job TEXT, seq INTEGER, body TEXT, PRIMARY KEY(job,seq));
CREATE TABLE choices(job TEXT, effect TEXT, seq INTEGER, body TEXT, PRIMARY KEY(job,seq));
CREATE INDEX by_effect ON choices(job,effect);
CREATE TABLE faults(job TEXT, error TEXT, records INTEGER, incidents INTEGER, PRIMARY KEY(job,error));
"""


def _source(journal):
    value = journal.db.execute("PRAGMA database_list").fetchone()[2]
    return Path(value).resolve() if value else None


def default_path(journal):
    source = _source(journal)
    if not source:
        return None
    if source.name == "tasks.sqlite3":
        return source.with_name("experience.sqlite3")
    stem = source.stem if source.suffix == ".sqlite3" else source.name
    return source.with_name(stem + ".experience.sqlite3")


def _encode(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


@contextmanager
def _open(path, *, journal=None, timeout_ms=100):
    writable = journal is not None
    if not path:
        raise ValueError("Provide an experience database for an in-memory journal.")
    path = Path(path).resolve()
    if writable:
        source = _source(journal)
        if source and (path == source or path.exists() and path.samefile(source)):
            raise ValueError("Experience cannot replace the source journal.")
        path.parent.mkdir(parents=True, exist_ok=True)
    uri = path.as_uri() + ("?mode=rwc" if writable else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True, timeout=timeout_ms / 1000)) as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if writable and not tables and not version:
            db.executescript("BEGIN IMMEDIATE;" + _SCHEMA + _CASES + f"; PRAGMA user_version={_VERSION}; COMMIT;")
        elif writable and version == 1 and tables == _TABLES:
            # Re-project legacy records from their original events, atomically.
            # The old projections lack consumer bindings and cannot certify use.
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(_CASES)
                db.execute(f"PRAGMA user_version={_VERSION}")
                for job_id, in db.execute("SELECT job FROM summaries").fetchall():
                    for table in _TABLES:
                        db.execute(f"DELETE FROM {table} WHERE job=?", (job_id,))
                    _update(journal, job_id, db)
                yield db
            return
        elif version != _VERSION or tables != _TABLES | {"cases"}:
            raise ValueError("Incompatible experience database.")
        with db:
            db.execute("BEGIN IMMEDIATE" if writable else "BEGIN")
            yield db


@contextmanager
def _snapshot(connection):
    own = not connection.in_transaction
    if own:
        connection.execute("BEGIN")
    try:
        yield
    finally:
        if own:
            connection.rollback()


def _update(journal, job_id, db):
    previous = db.execute("SELECT through,metadata,body FROM summaries WHERE job=?", (job_id,)).fetchone()
    through = previous[0] if previous else 0
    # Keep a consistent read snapshot only while fetching the new bytes. Do not
    # commit a caller's transaction or keep the workcell locked during analysis.
    with _snapshot(journal.db):
        job = journal.load(job_id)
        actions = dict(journal.db.execute("SELECT id,state FROM actions WHERE job=?", (job_id,)))
        tail = journal.db.execute(
            "SELECT seq,event FROM events WHERE job=? AND seq>? ORDER BY seq", (job_id, through)).fetchall()
        if through and not journal.db.execute(
                "SELECT 1 FROM events WHERE job=? AND seq=?", (job_id, through)).fetchone():
            raise ValueError("Journal history diverged. Rebuild this index from the current source.")
    task = job["task"]
    scene = task.get("scene_id") or task.get("scene") or None
    meta = dict(classify(task), job_id=job_id, platform=job.get("execution_profile", {}).get("platform"),
                scene=scene if isinstance(scene, (int, str)) else None, status=job["status"],
                version=job.get("version"), completed=job.get("position"),
                remaining=max(0, len(job.get("steps", ())) - job.get("position", 0)))
    metadata = _encode([meta, actions])
    new = [project(json.loads(raw), seq) for seq, raw in tail]
    if previous and not new and metadata == previous[1]:
        return json.loads(previous[2])
    prior = [json.loads(row[0]) for row in db.execute(
        "SELECT body FROM observations WHERE job=? ORDER BY seq", (job_id,))]
    db.executemany("INSERT INTO observations VALUES (?,?,?)",
                   ((job_id, e["seq"], _encode(e)) for e in new))
    rows = prior + new
    summary, choices = summarize(meta, rows, actions)
    db.execute("INSERT OR REPLACE INTO summaries VALUES (?,?,?,?,?,?)",
               (job_id, meta["family"], meta["platform"], rows[-1]["seq"] if rows else 0, metadata, _encode(summary)))
    db.execute("DELETE FROM choices WHERE job=?", (job_id,))
    db.executemany("INSERT INTO choices VALUES (?,?,?,?)",
                   ((job_id, c["effect"], c["seq"], _encode(c)) for c in choices))
    db.execute("DELETE FROM cases WHERE job=?", (job_id,))
    # This table has no coordinates, historical bindings, instance IDs or raw text.
    cases = [{k: v for k, v in c.items() if k not in ("instance", "target_id", "incident_id")}
             for c in summary["cases"]]
    cases.extend(dict(kind="coverage", effect=r["tool"], **{k: v for k, v in r.items() if k != "pose_key"})
                 for r in summary["motion_previews"] if r["risk"])
    db.executemany("INSERT INTO cases VALUES (?,?,?,?)",
                   ((job_id, c["effect"], c["seq"], _encode(c)) for c in cases))
    db.execute("DELETE FROM faults WHERE job=?", (job_id,))
    db.executemany("INSERT INTO faults VALUES (?,?,?,?)",
                   ((job_id, f["error"], f["records"], f["incidents"]) for f in summary["errors"]))
    return summary


def sync(journal, job_id, path=None):
    """Merge one checkpoint and its new evidence atomically. Replaying it is a no-op."""
    with _open(path or default_path(journal), journal=journal) as db:
        return _update(journal, job_id, db)


def rebuild(journal, path=None):
    """Replace this journal's complete index in one transaction, retaining it on error."""
    with _open(path or default_path(journal), journal=journal) as db:
        for table in _TABLES | {"cases"}:
            db.execute(f"DELETE FROM {table}")
        ids = journal.db.execute("SELECT id FROM jobs ORDER BY id").fetchall()
        return [_update(journal, job_id, db) for job_id, in ids]


def lookup(path, family, platform, *, exclude_job, effect=None, timeout_ms=100):
    """Fail closed on unavailable data. Never return local observations or raw parameters."""
    empty = dict(decisions=[], errors=[])
    if not family or not platform or not path or timeout_ms <= 0:
        return empty
    deadline = time.monotonic() + timeout_ms / 1000
    try:
        with _open(path, timeout_ms=timeout_ms) as db:
            db.set_progress_handler(lambda: time.monotonic() >= deadline, 500)
            params = (family, platform, exclude_job)
            where = " WHERE family=? AND platform=? AND job<>?"
            errors = [dict(error=k, records=r, incidents=i, jobs=j) for k, r, i, j in db.execute(
                "SELECT error,sum(records),sum(incidents),count(*) FROM summaries JOIN faults USING(job)"
                + where + " GROUP BY error ORDER BY sum(records) DESC,error", params)]
            query = "SELECT job, json_extract(metadata,'$[0].scene'),choices.body FROM summaries JOIN choices USING(job)"
            if effect:
                where += " AND effect=?"
                params += (effect,)
            cases = []
            for job, body in db.execute("SELECT job,cases.body FROM summaries JOIN cases USING(job)"
                                        + where + " ORDER BY job,seq", params):
                if time.monotonic() >= deadline:
                    return empty
                cases.append(dict(json.loads(body), job_id=job))
            decisions = []
            for job, scene, body in db.execute(query + where + " ORDER BY job,seq", params):
                if time.monotonic() >= deadline:
                    return empty
                c = json.loads(body)
                if c["reworked"] and c["outcome"] == "passed":
                    c["outcome"] = "failed"
                if not c["mixed"]:
                    decisions.append(dict(c, job_id=job, family=family, platform=platform, scene=scene))
            return dict(decisions=decisions, errors=errors, cases=cases) if time.monotonic() < deadline else empty
    except (sqlite3.Error, OSError, ValueError, KeyError, TypeError):
        return empty


def report(path, family=None, *, job_id=None):
    """Local audit report. Retrieval uses lookup(), not this human-facing data."""
    with _open(path) as db:
        jobs = [json.loads(row[0]) for row in db.execute(
            "SELECT body FROM summaries WHERE (? IS NULL OR family=?) AND (? IS NULL OR job=?) ORDER BY job",
            (family, family, job_id, job_id))]
        groups = defaultdict(list)
        for job in jobs:
            groups[(job["family"], job["platform"])].append(job)
        return dict(jobs=jobs, groups=[_group(db, key, cohort) for key, cohort in groups.items()])


def _group(db, key, cohort):
    errors = defaultdict(list)
    for job in cohort:
        for err in job["errors"]:
            errors[err["error"]].append(err)
    metrics = ("records", "incidents", "recovery_ms", "requests")
    facts = [dict(error=k, jobs=len(items), affected_rate=len(items) / len(cohort),
                  **{m: sum(item[m] for item in items) for m in metrics}) for k, items in errors.items()]
    top = {m: sorted(facts, key=lambda item: (-item[m], item["error"]))[:5]
           for m in (*metrics, "affected_rate")}
    return dict(family=key[0], platform=key[1], jobs=len(cohort), top=top, methods=_methods(db, cohort),
                independent_passes=sum(j["independent_success"] is True for j in cohort),
                unlabelled=sum(j["independent_success"] is None for j in cohort))


def _methods(db, cohort):
    """One vote per job, method and input category. Retain all retries and mixed cases."""
    fields = ("stage", "effect", "canonical", "version", "variant", "has_box", "nested",
              "role", "error", "feature", "phase", "criteria", "criteria_version", "criteria_id")
    groups = defaultdict(dict)
    for job in cohort:
        for body, in db.execute("SELECT body FROM choices WHERE job=? ORDER BY seq", (job["job_id"],)):
            c = json.loads(body)
            groups[tuple(c[f] for f in fields)].setdefault(job["job_id"], []).append(c)
    output = []
    for key, jobs in groups.items():
        first = [rows[0] for rows in jobs.values()]
        passed = [c for c in first if c["outcome"] == "passed" and not (c["mixed"] or c["reworked"])]
        times = sorted(r["elapsed_ms"] for r in passed if r["elapsed_ms"] is not None)
        known = sum(c["outcome"] != "unknown" and not c["mixed"] for c in first)
        total = len(first)
        output.append(dict(zip(fields, key), jobs=total, choices=sum(map(len, jobs.values())),
                           retries=sum(c["retries"] for rows in jobs.values() for c in rows),
                           passed=len(passed), first_pass=sum(not c["retries"] for c in passed),
                           pass_rate=len(passed) / known if known else None, known=known,
                           unknown=sum(c["outcome"] == "unknown" for c in first),
                           reworked=sum(c["reworked"] for c in first), mixed=sum(c["mixed"] for c in first),
                           p50_ms=median(times) if times else None,
                           p90_ms=times[(len(times) * 9 - 1) // 10] if times else None))
    return output
