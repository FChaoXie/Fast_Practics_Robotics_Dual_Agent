"""Coalesce stage snapshots on a separate read-only connection, outside control transactions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
from threading import Lock

from harness.runtime.journal import Journal

_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="critic-index")
_lock = Lock()
_pending = {}
_futures = {}


def _run(source):
    from harness.analysis import experience
    while True:
        with _lock:
            pending = _pending[source]
            if not pending:
                del _pending[source]
                del _futures[source]
                return
            job_id = pending.pop()
        try:
            db = sqlite3.connect(Path(source).as_uri() + "?mode=ro", uri=True, timeout=.05)
            try:
                view = Journal.read_view(db)
                experience.sync(view, job_id)
            finally:
                db.close()
        except Exception:
            # A later checkpoint or explicit rebuild can recover the derived copy.
            continue


def schedule(session, job):
    if getattr(session, "experience_mode", "off") == "off" or job.get("_operator_preview"):
        return
    try:
        source = session.log.db.execute("PRAGMA database_list").fetchone()[2]
        if not source:
            return
        with _lock:
            if source in _pending:
                _pending[source].add(job["id"])
            else:
                _pending[source] = {job["id"]}
                _futures[source] = _pool.submit(_run, source)
            session.log._index_task = _futures[source]
    except Exception:
        return
