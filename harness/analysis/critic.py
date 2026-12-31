"""Offline trajectory analysis and explicit, versioned skill releases."""

from collections import Counter
from contextlib import contextmanager, closing
import json
from pathlib import Path
import re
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
    strategies = Counter(e.get("strategy", "other") for e in events if e["kind"] == "recovery")
    # Older journals recorded rebuilding each upstream input as a separate recovery.
    refreshes = strategies["refresh_input"] + kinds["fact_refresh"]
    recoveries = kinds["recovery"] - strategies["refresh_input"] - strategies["human"]
    requests = Counter(e.get("request_kind", "unclassified") for e in events if e["kind"] == "reasoning_request")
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
    trials, actions = {}, {}
    repeated, cached = 0, False
    for index, event in enumerate(events):
        # A cached computation can surface again as its parent step's failure.
        # Older histories only exposed same_error at the supervisor boundary.
        if event["kind"] == "repeated_failure":
            repeated += 1
            cached = True
        elif event["kind"] == "failure":
            if event.get("same_error", 0) > 1 and not cached:
                repeated += 1
            cached = False
        elif event["kind"] in ("progress", "plan", "result"):
            cached = False
        if event["kind"] in ("action", "motion_feedback", "reconcile"):
            row = event.get("receipt") or event
            state = row.get("state") or row.get("outcome")
            if state:
                actions[row.get("action_id") or index] = state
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
        "plan_revisions": max(0, kinds["plan"]-1), "request_counts": dict(requests),
        "main_rounds": None if requests["unclassified"] else requests["main"],
        "upstream_refreshes": refreshes, "frame_restores": kinds["frame_restored"],
        "recoveries": recoveries, "local_recoveries": recoveries-strategies["model_revision"],
        "model_recoveries": strategies["model_revision"], "recovery_events": kinds["recovery"],
        "human_escalations": strategies["human"],
        "reconciliations": kinds["reconcile"], "human_requests": kinds["human_request"],
        "not_sent": sum(state == "NOT_SENT" for state in actions.values()),
        "action_states": dict(Counter(actions.values())),
        "human_interventions": sum(e["kind"] == "advice" and e.get("matched") is True
                                   for e in events),
        "repeated_failures": repeated, "failed_computation_hits": kinds["repeated_failure"],
        "trial_lifts": len(trials), "verified_lifts": sum(trials.values()),
        "verified_lift_rate": mean(trials.values()) if trials else None,
        "recovered": success if recoveries else None,
        "elapsed_ms": final.get("elapsed_ms", ms),
        "false_pass": success and not label if isinstance(label, bool) else None,
    }


def redact_text(value):
    """Limit free text in review evidence. Never include raw credentials or local file locations."""
    return re.sub(r"(?i)(?:bearer\s+|sk-|(?:api.?key|authorization|secret|password|token|cookie|credential|serial)"
                  r"['\"]?\s*[:=]\s*['\"]?(?:bearer\s+)?)\S+|data:[^\s,]+,\S+|https?://\S+|"
                  r"/(?:media|mnt|home|root|tmp|workspace)/\S+", "[redacted]", str(value))[:350]


def _failure_chain(events):
    """Index fault evidence, including legacy nested calls that predate origin metadata."""
    rows, failures, receipts = [], {}, {}
    blocker = question = None
    for index, event in enumerate(events):
        kind = event["kind"]
        row = dict(index=index, kind=kind)
        if "seq" in event:
            row["seq"] = event["seq"]
        path = event.get("path")
        if kind == "tool":
            if path in receipts:
                receipts[path]["tool"] = event.get("name")
            # A new geometric candidate after rejection is evidence of following
            # guidance, never evidence that the rejected command was sent.
            output = event.get("output")
            if (isinstance(output, dict) and blocker and blocker.get("category") == "controller_not_reached"
                    and event.get("name") in ("check_motion", "plan_nearby", "check_arm_status")):
                row.update(tool=event["name"], arm=output.get("arm"))
                row.update({k: output[k] for k in ("reachable", "online", "motion_status",
                                                   "controller_reached", "dispatch_ready") if k in output})
                if output.get("inter_arm"):
                    row["min_distance_m"] = output["inter_arm"].get("min_distance_m")
                rows.append(row)
            error = event.get("error")
            if not error:
                continue
            # Nested calls finish inside-out. Preserve the first failing leaf.
            failures.setdefault(str(error), (event.get("name"), path, index))
            continue
        if kind in ("progress", "plan"):
            failures.clear()
            receipts.clear()
            continue
        if kind == "failure":
            origin = event.get("origin") or {}
            step = event.get("step") or {}
            error = str(event.get("error") or event.get("category") or "failure")
            tool, leaf_path, leaf_index = failures.get(error, (None, None, None))
            receipt = receipts.get(origin.get("path") or leaf_path, {})
            row.update(tool=origin.get("tool") or tool or step.get("tool"), parent=step.get("tool"),
                       stage=event.get("recovery_stage"), reason=redact_text(error),
                       category=event.get("category"), leaf_index=leaf_index,
                       action_id=origin.get("action_id") or receipt.get("action_id"),
                       state=origin.get("dispatch_state") or receipt.get("state"))
            if "controller_not_reached" in error:
                row.update(category="controller_not_reached", cause_stage="motion")
            failures.clear()
            receipts.clear()
            blocker = row
        elif kind == "recovery":
            if event.get("strategy") == "refresh_input":
                continue
            row.update(strategy=event.get("strategy"), stage=event.get("stage"))
        elif kind == "action":
            receipt = event.get("receipt") or {}
            row.update(action_id=receipt.get("action_id"), state=receipt.get("state"))
            if receipt.get("path"):
                receipts[receipt["path"]] = row
            error = (receipt.get("details") or {}).get("error")
            if error:
                row["reason"] = redact_text(error)
            if row["state"] in ("NOT_SENT", "UNKNOWN", "PENDING"):
                blocker = row
        elif kind == "inter_arm_recheck":
            row["reason"] = redact_text(event.get("reason", ""))
            row["feedback"] = {arm: {k: sample[k] for k in (
                "motion_status", "controller_reached", "speed_rad_s", "age_s", "moving_joints") if k in sample}
                for arm, sample in (event.get("feedback") or {}).items()}
            blocker = row
        elif kind in ("controller_wait", "motion_feedback", "reconcile"):
            feedback = event.get("report") or event.get("feedback") or {}
            row.update(action_id=event.get("action_id"), state=event.get("state") or event.get("outcome"))
            row.update({k: feedback[k] for k in ("arm", "online", "controller_reached", "stationary",
                                                 "dispatch_ready", "gaps") if k in feedback})
            if feedback.get("gaps"):
                row["reason"] = redact_text(", ".join(map(str, feedback["gaps"])))
                if kind == "controller_wait" and blocker and blocker.get("category") == "controller_not_reached":
                    blocker = dict(blocker, wait_result=row["reason"])
                else:
                    blocker = row
        elif kind == "advice" and event.get("matched"):
            row.update(text=redact_text(event.get("text", "")), matched=True)
        elif kind == "clarification":
            row["reason"] = redact_text(event.get("reason", ""))
            question = row
        elif kind in ("budget_exhausted", "assessment_rejected") or (kind == "verification" and event.get("gaps")):
            row["reason"] = redact_text(event.get("reason") or event.get("gaps") or kind)
            blocker = row
        elif kind == "result" and event.get("status") == "SUCCEEDED":
            blocker = question = None
            continue
        else:
            continue
        rows.append(row)
    return rows, blocker or question


def _frequent_errors(events):
    """Count reported failures separately from distinct IDs and execution receipts."""
    from .experience import normalize_error
    counts, identifiers, references = Counter(), {}, {}
    for index, event in enumerate(events):
        if event["kind"] != "failure":
            continue
        error = normalize_error(event.get("error") or event.get("category"))
        counts[error] += 1
        ids = identifiers.setdefault(error, set())
        if event.get("incident_id"):
            ids.add(str(event["incident_id"]))
        ref = references.setdefault(error, {"first_index": index})
        if "seq" in event:
            ref.setdefault("first_seq", event["seq"])
            ref["last_seq"] = event["seq"]
    return [dict(error=key, records=n, incident_ids=len(identifiers[key]), **references[key])
            for key, n in counts.most_common(5)]


def analyze(events):
    """Reduce one trace to metrics, evidence locations and offline suggestions."""
    first = None
    depth_issues = Counter()
    versions = Counter()
    measured = False
    for index, event in enumerate(events):
        kind = event["kind"]
        if kind == "recovery" and event.get("strategy") == "refresh_input":
            continue
        if first is None and kind == "action" and (event.get("receipt") or {}).get("state") in ("NOT_SENT", "UNKNOWN"):
            first = {"index": index, "name": kind, "reason": event["receipt"]["state"]}
            if "seq" in event:
                first["seq"] = event["seq"]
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
            first = {"index": index, "name": name, "reason": redact_text(reason)}
            if "seq" in event:
                first["seq"] = event["seq"]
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
                       "on_insufficient_depth": "Switch to another camera that sees the same target and measure a fresh frame."})
    elif first:
        advice.append({"inspect_event": first["index"],
                       "note": "Check the first abnormal observation or receipt before deciding whether to switch tools."})
    chain, blocker = _failure_chain(events)
    report = {"metrics": _metrics(events), "first_deviation": first,
              "failure_chain": chain, "final_blocker": blocker, "frequent_errors": _frequent_errors(events),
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
                       ("upstream_refreshes", "mean_upstream_refreshes"), ("plan_revisions", "mean_plan_revisions"),
                       ("local_recoveries", "mean_local_recoveries"), ("model_recoveries", "mean_model_recoveries"),
                       ("reasoning_requests", "mean_reasoning_requests"),
                       ("human_interventions", "mean_human_interventions"),
                       ("verified_lift_rate", "mean_verified_lift_rate"), ("recovered", "recovery_rate"),
                       ("elapsed_ms", "mean_elapsed_ms")]:
        values = [m[field] for m in metrics if m[field] is not None]
        result[key] = mean(values) if values else None
    return result


def compare(baseline, candidate, *, deadline_s=None, bootstrap=1000, seed=0):
    """Keep legacy self-reported metrics separate from independently timed trials."""
    from harness.analysis.evaluation import evaluate, trial_from_trace

    traces = {"baseline": list(baseline), "candidate": list(candidate)}
    result = {key: _aggregate(group) for key, group in traces.items()}
    groups = {key: [trial_from_trace(events) for events in group] for key, group in traces.items()}
    result["evaluation"] = evaluate(groups, deadline_s=deadline_s, bootstrap=bootstrap, seed=seed)
    return result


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
