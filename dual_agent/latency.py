"""Local timing policy for generated measurements and read-only vision telemetry."""
from contextlib import closing
import json
import math
import sqlite3
import statistics
import time

from .config import CONFIG
from .toolmaking import PythonTool, Tool

FORMULA_MS = CONFIG.latency.formula_ms
PYTHON_MIN_MS = CONFIG.latency.python_min_ms
PYTHON_SLOWDOWN = CONFIG.latency.python_slowdown
BASELINE_RUNS = CONFIG.latency.baseline_runs
SLOW_RUNS = CONFIG.latency.slow_runs
COOLDOWN_SECONDS = CONFIG.latency.cooldown_s
VISION_REFERENCE_MS = {"sam3": CONFIG.latency.sam3_reference_ms,
                       "lingbot_depth": CONFIG.latency.lingbot_reference_ms}
MEASUREMENT_SOURCES = {"rgb", "raw_depth", "segment", "depth", "locate", "state", "force"}


def vision_latency(name, elapsed_ms, *, method, attempts, cold):
    """Vision stages report latency only. Never send them through tool generation."""
    reference = VISION_REFERENCE_MS[name]
    if method == "checkpoint":
        status = "checkpoint"
    elif method != name or attempts != [name]:
        status = "recovery" if method else "failed"
    elif cold:
        status = "cold_start"
    else:
        status = "above_reference" if elapsed_ms >= reference else "normal"
    return dict(reference_ms=reference, status=status, policy="monitor_only")


def _size_bucket(nbytes):
    if not nbytes:
        return "scalar"
    if nbytes <= 1024**2:
        return "up_to_1MiB"
    if nbytes <= 16 * 1024**2:
        return "up_to_16MiB"
    return "over_16MiB"


def _record(db, tool, ms, input_bytes):
    version = tool.version()
    python = isinstance(tool, PythonTool)
    bucket = _size_bucket(input_bytes) if python else "all"
    info = dict(version=version, tool_kind="python" if python else "formula",
                input_group=bucket, per_call_ms=round(ms, 3),
                threshold_ms=None if python else FORMULA_MS)
    # Preserve previous one-shot claims, but never import old 100 ms streaks.
    db.execute("BEGIN IMMEDIATE")
    db.execute("CREATE TABLE IF NOT EXISTS samples(version TEXT PRIMARY KEY, slow INTEGER, attempted INTEGER)")
    if db.execute("SELECT 1 FROM samples WHERE version=? AND attempted=1", (version,)).fetchone():
        return dict(info, decision="already_attempted")
    db.execute("""CREATE TABLE IF NOT EXISTS latency_window(
        version TEXT, bucket TEXT, recent TEXT, PRIMARY KEY(version,bucket))""")
    row = db.execute("SELECT recent FROM latency_window WHERE version=? AND bucket=?", (version, bucket)).fetchone()
    if not python and ms < FORMULA_MS:
        # Frequent, fast formulas need no history. Only write to break a slow streak.
        if row:
            db.execute("DELETE FROM latency_window WHERE version=? AND bucket=?", (version, bucket))
        return dict(info, decision="observe", slow_runs=0)
    recent = json.loads(row[0]) if row else []
    baseline_runs = BASELINE_RUNS if python else 0
    # Skip the first Python run in each size group (package preparation and startup).
    if row or not python:
        recent = (recent + [ms])[-(baseline_runs + SLOW_RUNS):]
    db.execute("INSERT OR REPLACE INTO latency_window VALUES(?,?,?)", (version, bucket, json.dumps(recent)))
    if python and not row:
        return dict(info, decision="cold_start")
    if python:
        if len(recent) <= BASELINE_RUNS:
            return dict(info, decision="learning", baseline_samples=len(recent))
        # The runs being judged must not inflate their own reference.
        median = statistics.median(recent[:BASELINE_RUNS])
        info.update(baseline_ms=round(median, 3), threshold_ms=max(PYTHON_MIN_MS, PYTHON_SLOWDOWN * median))
    streak = 0
    for elapsed in reversed(recent[baseline_runs:]):
        if elapsed < info["threshold_ms"]:
            break
        streak += 1
    info["slow_runs"] = streak
    if streak < SLOW_RUNS:
        return dict(info, decision="observe")
    # A successful replacement gets a new hash. Limit requests across these versions as well.
    db.execute("CREATE TABLE IF NOT EXISTS optimization_requests(capability TEXT PRIMARY KEY, requested_at REAL)")
    capability = json.dumps([tool.source, sorted(dict(tool.outputs))])
    last = db.execute("SELECT requested_at FROM optimization_requests WHERE capability=?", (capability,)).fetchone()
    now = time.time()
    if last and now < last[0] + COOLDOWN_SECONDS:
        return dict(info, decision="cooldown", retry_after_s=math.ceil(last[0] + COOLDOWN_SECONDS - now))
    db.execute("INSERT OR REPLACE INTO optimization_requests VALUES(?,?)", (capability, now))
    db.execute("INSERT OR REPLACE INTO samples(version, slow, attempted) VALUES(?,?,1)", (version, streak))
    return dict(info, decision="optimize")


def eligible(store, tool, ms, *, input_bytes=0, log=None):
    """One real batch gives at most one observation, normalized per compute call."""
    if (type(tool) not in (Tool, PythonTool) or tool.source not in MEASUREMENT_SOURCES
            or not math.isfinite(ms) or ms < 0):
        return False
    store.path.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(store.path / "profile.sqlite")) as db, db:
        info = _record(db, tool, ms, input_bytes)
    if log:
        log("tool_latency", **info)
    return info["decision"] == "optimize"
