"""Offline trajectory analysis and explicit, versioned skill releases."""

from collections import Counter
from contextlib import contextmanager, closing
import json
from pathlib import Path
import sqlite3
from statistics import mean


def _inspection():
    # A portable template. Colors, camera IDs and acceptance criteria stay local.
    return {
        "name": "inspect_color_depth", "version": "1.0.0", "effect": "region_quality",
        "observation": True, "defaults": {"camera": None, "selector": {}, "criteria": {}},
        "steps": [
            {"tool": "measure", "as": "m",
             "args": {"camera": "$args.camera", "selector": "$args.selector"}},
            {"tool": "check_quality", "as": "q",
             "args": {"measurement": "$m", "criteria": "$args.criteria"}},
        ],
        "outputs": {"measurement": "$m", "quality": "$q"},
    }


def _metrics(events):
    kinds = Counter(event["kind"] for event in events)
    final = next((e for e in reversed(events) if e["kind"] == "result"), {})
    status = final.get("status")
    success = status == "SUCCEEDED"
    # Absence of independent labels is different from zero mistaken successes.
    label = final.get("ground_truth")
    stamps = [e["time"] for e in events if "time" in e]
    if stamps and "time" in final:
        stamps[-1] = final["time"]
    ms = (stamps[-1] - stamps[0]) * 1000 if len(stamps) > 1 else None
    captures = sum(e["kind"] == "tool" and e["name"] == "capture" for e in events)
    # Count observed trial outcomes rather than each nested skill returning
    # the same observation. A resumed invocation can reuse a receipt.
    trials = {}
    for event in events:
        if event["kind"] != "tool" or event.get("name") != "probe_lift":
            continue
        output = event.get("output")
        if isinstance(output, dict) and isinstance(output.get("receipt"), dict):
            action = output["receipt"].get("action_id")
            if action:
                trials[action] = output.get("held") is True and not output.get("gaps")
    return {
        "status": status, "success": success, "captures": captures,
        "planning_rounds": kinds["plan"], "reasoning_requests": kinds["reasoning_request"],
        "recoveries": kinds["recovery"], "reconciliations": kinds["reconcile"],
        "human_interventions": sum(e["kind"] == "advice" and e.get("matched") is True
                                   for e in events),
        "repeated_failures": kinds["repeated_failure"],
        "trial_lifts": len(trials), "verified_lifts": sum(trials.values()),
        "verified_lift_rate": mean(trials.values()) if trials else None,
        "recovered": success if kinds["recovery"] else None,
        "elapsed_ms": final.get("elapsed_ms", ms),
        "false_pass": success and not label if isinstance(label, bool) else None,
    }


def analyze(events):
    """Reduce one trace to metrics, evidence locations and offline suggestions."""
    first = None
    depth_issues = Counter()
    versions = Counter()
    measured = False
    for index, event in enumerate(events):
        kind = event["kind"]
        if kind not in ("tool", "recovery", "verification", "failure", "repeated_failure"):
            continue
        name = event.get("name", kind)
        if kind == "tool":
            versions[f"{name}@{event.get('version', '?')}"] += 1
        output = event.get("output") or {}
        if not isinstance(output, dict):
            continue
        measured |= name in ("measure", "measure_region", "measure_color_region_v1")
        gaps = output.get("gaps") or event.get("gaps") or []
        if event.get("error"):
            reason = "tool_error"
        elif gaps:
            reason = str(gaps[0])
        elif output.get("ok") is False:
            reason = "quality_failed"
        elif kind in ("recovery", "repeated_failure"):
            reason = str(event.get("reason", "recovery"))
        else:
            continue
        if first is None:
            first = {"index": index, "name": name, "reason": reason}
        if kind == "tool" and any(tag in str([reason, gaps]).lower()
               for tag in ("depth", "valid_fraction", "spread_m")):
            camera = (output.get("camera") or event.get("camera")
                      or (event.get("args") or {}).get("camera"))
            if camera is not None:
                depth_issues[str(camera)] += 1

    advice = []
    if depth_issues:
        advice.append({"effect": "region_depth_statistics",
                       "prefer": ["measure"],
                       "on_insufficient_depth": "切换到能看到同一目标的另一台相机，使用新帧复测。"})
    elif first:
        advice.append({"inspect_event": first["index"],
                       "note": "先核对首次异常的观测或回执，再判断是否需要替换工具。"})
    report = {"metrics": _metrics(events), "first_deviation": first,
              "tool_versions": dict(versions), "depth_issue_events": dict(depth_issues),
              "advice": advice}
    if measured:
        report["proposal"] = _inspection()
    return report


def _aggregate(traces):
    metrics = [_metrics(events) for events in traces]
    labels = [m["false_pass"] for m in metrics if m["false_pass"] is not None]
    result = {"runs": len(metrics), "labeled_runs": len(labels),
              "false_passes": sum(labels) if labels else None}
    for field, key in [("success", "success_rate"), ("captures", "mean_captures"),
                       ("planning_rounds", "mean_planning_rounds"), ("recoveries", "mean_recoveries"),
                       ("reasoning_requests", "mean_reasoning_requests"),
                       ("human_interventions", "mean_human_interventions"),
                       ("verified_lift_rate", "mean_verified_lift_rate"), ("recovered", "recovery_rate"),
                       ("elapsed_ms", "mean_elapsed_ms")]:
        values = [m[field] for m in metrics if m[field] is not None]
        result[key] = mean(values) if values else None
    return result


def compare(baseline, candidate):
    """Each argument is a sequence of event lists from matched experiments."""
    return {"baseline": _aggregate(baseline), "candidate": _aggregate(candidate)}


@contextmanager
def _database(root):
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / "releases.sqlite3")) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS skills(
                name TEXT, version TEXT, body TEXT, UNIQUE(name, version));
            CREATE TABLE IF NOT EXISTS activations(
                name TEXT, version TEXT, activated_at TEXT DEFAULT CURRENT_TIMESTAMP);
        """)
        yield db


def release(root, proposal):
    """Create one immutable version and activate it for subsequent sessions."""
    name, version = proposal["name"], proposal["version"]
    with _database(root) as db:
        db.execute("INSERT INTO skills VALUES (?, ?, ?)",
                   (name, version, json.dumps(proposal, ensure_ascii=False)))
        db.execute("INSERT INTO activations(name,version) VALUES (?, ?)", (name, version))
    return proposal


def revert(root, name, version=None):
    """Activate a named release, defaulting to the preceding published version."""
    with _database(root) as db:
        db.execute("BEGIN IMMEDIATE")
        if version is None:
            row = db.execute("""
                SELECT version, body FROM skills WHERE name=? AND rowid < (
                    SELECT s.rowid FROM skills s JOIN activations a USING (name,version)
                    WHERE a.name=? ORDER BY a.rowid DESC LIMIT 1
                ) ORDER BY rowid DESC LIMIT 1
            """, (name, name)).fetchone()
        else:
            row = db.execute("SELECT version, body FROM skills WHERE name=? AND version=?",
                             (name, version)).fetchone()
        if row is None:
            raise LookupError(f"No matching release for {name} ({version or 'previous'})")
        db.execute("INSERT INTO activations(name,version) VALUES (?,?)", (name, row[0]))
        return json.loads(row[1])


def load(root):
    """Read detached definitions. Existing sessions keep their own snapshots."""
    path = Path(root) / "releases.sqlite3"
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as db:
        return [json.loads(row[0]) for row in db.execute("""
            SELECT s.body FROM skills s JOIN activations a USING (name,version)
            WHERE a.rowid IN (SELECT max(rowid) FROM activations GROUP BY name)
            ORDER BY s.name
        """)]
