"""An offline, read-only view of a single journal snapshot."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from html import escape
import json

from harness.analysis import critic


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f1f5f7;color:#143345;font:15px/1.65 system-ui,sans-serif;
  overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:28px 18px 56px}
header,section{border:1px solid #dbe4e7;border-radius:14px;padding:22px 26px;background:white}
header{background:#103244;color:white;border:0}
small,.note{font-size:13px;color:#557080}
header small{color:#b7d5df}
h1,h2,h3,p{margin:0 0 10px}
h1{font-size:clamp(21px,3vw,30px);line-height:1.4;margin:14px 0}
h2{font-size:19px}
h3{font-size:16px;color:#007264}
section{margin-top:16px}
.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}
.tag{display:inline-block;border-radius:5px;padding:2px 9px;background:#e5f4f1;color:#006657;font-size:13px}
.warn{background:#fff0da;color:#904300}
header .devices{margin:12px 0}
.device{display:inline-block;margin:3px 5px 3px 0;padding:2px 8px;border:1px solid #537487;border-radius:5px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(102px,1fr));gap:10px;
  padding-top:15px;border-top:1px solid #446272}
.stats b{display:block;font-size:23px;font-weight:600}
article+article{padding-top:16px;margin-top:12px;border-top:1px dashed #dbe4e7}
ol{margin:10px 0;padding-left:22px}
li::marker{color:#057665}
details{border-top:1px solid #e1e9eb;padding:8px 0}
summary{cursor:pointer}
summary:hover{color:#006657}
pre{font:13px/1.5 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;
  background:#f1f6f7;padding:14px;margin:8px 0;border-radius:6px}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;text-align:left;font-size:14px}
th,td{padding:9px 10px;border-bottom:1px solid #e1e9eb;vertical-align:top}
th{color:#4c6676;background:#f1f6f7;white-space:nowrap}
td{min-width:75px}
td small{display:block;max-width:280px}
.tag{white-space:nowrap}
.track{background:#e2f3f0;height:5px;margin:5px 0}
.track div{background:#008875;height:100%}
details small{margin-right:10px}
@media(max-width:600px){main{padding:12px 9px}section,header{padding:15px}.stats{grid-template-columns:repeat(2,1fr)}}
@media print{body{background:white;font-size:11pt}main{padding:0}header{background:white;color:#143345;
  border:1px solid #dbe4e7}header small{color:#557080}section{break-inside:avoid}tr,details{break-inside:avoid}}
"""


def _text(value):
    return "—" if value is None else escape(str(value))


def _details(title, payload):
    body = json.dumps(payload, indent=2, ensure_ascii=False)
    return f"<details><summary>{title}</summary><pre>{_text(body)}</pre></details>"


def _table(headers, rows):
    if not rows:
        return '<p class="note">No matching records.</p>'
    heading = "".join(f"<th>{name}</th>" for name in headers)
    data = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>"
                   for row in rows)
    return f'<div class="scroll"><table><thead><tr>{heading}</tr></thead><tbody>{data}</tbody></table></div>'


def _plans(plans):
    sections = []
    for n, event in enumerate(plans):
        plan = event["plan"]
        label = "Initial outline" if n == 0 else "Revised plan"
        title = f'{label} · v{_text(event.get("version"))}'
        outline = "".join(f"<li>{_text(item)}</li>" for item in plan.get("outline", []))
        steps = [[str(i), _text(s.get("tool")), _text(s.get("as")), _details("Arguments and roles", s)]
                 for i, s in enumerate(plan.get("steps", []), 1)]
        note = event.get("reason") or plan.get("question") or ""
        sections.append(f'<article><h3>{title}</h3><p>{_text(note)}</p><ol>{outline}</ol>'
                        + _table(["Step", "Tool or skill", "Output variable", "Call details"], steps) + "</article>")
    return "".join(sections) or '<p class="note">No planning events.</p>'


def _measurements(tools):
    # Nested measure/inspect steps often refer to the same observation.
    rows = {}
    for event in tools:
        output = event.get("output")
        if not isinstance(output, dict):
            continue
        m = output.get("measurement", output)
        if not isinstance(m, dict) or "median_m" not in m:
            continue
        camera, frame = m.get("camera"), m.get("frame_id")
        key = (camera, frame, str(m.get("bbox_px")), m.get("median_m"))
        valid = m.get("valid_fraction")
        median = m.get("median_m")
        spread = m.get("spread_m")
        gaps = (output.get("quality") or {}).get("gaps") or output.get("gaps") or m.get("gaps")
        rows[key] = [f"{_text(camera)}<small>{_text(frame)}</small>", _text(m.get("pixels")),
                     f"{valid:.1%}" if valid is not None else "—",
                     f"{median:.5f}" if median is not None else "—",
                     f"{spread:.5f}" if spread is not None else "—",
                     _text(", ".join(gaps)) if gaps else "—"]
    return _table(["Camera and frame ID", "Pixels", "Valid fraction", "Median depth (m)", "P90 − P10 (m)", "Missing evidence"],
                  list(rows.values()))


def _tool_summary(tools):
    counts = Counter((e["name"], e.get("version")) for e in tools)
    rows = []
    for (name, version), count in counts.most_common():
        width = 100 * count / len(tools)
        bar = f'<div class="track"><div style="width:{width:.2f}%"></div></div>'
        rows.append([_text(name), _text(version), str(count), f"{width:.1f}%{bar}"])
    return _table(["Name", "Version", "Calls", "Share of calls"], rows)


def _failures(report):
    def location(row):
        return f'#{_text(row["seq"])}' if "seq" in row else f'Index {_text(row["index"])}'

    def highlight(label, row):
        if not row:
            return ""
        name = row.get("tool") or row.get("name") or row["kind"]
        reason = row.get("reason") or row.get("state") or ""
        return f'<p><b>{label}</b> · {location(row)} · {_text(name)} · {_text(reason)}</p>'

    rows = []
    for row in report["failure_chain"]:
        detail = row.get("reason") or row.get("text") or row.get("strategy")
        if row.get("instruction_counts"):
            detail = ", ".join(f"{count} {_text(status)}" for status, count in row["instruction_counts"].items())
        elif row.get("feedback"):
            detail = _text(detail) + _details("Observed feedback", row["feedback"])
        elif row.get("kind") in ("tool", "controller_wait"):
            detail = _text(detail) + _details("Observation", row)
        else:
            detail = _text(detail)
        tool = row.get("tool") or row.get("arm")
        if row.get("parent") and row["parent"] != tool:
            tool = f'{row["parent"]} → {tool}'
        state = _text(row.get("state"))
        if row.get("action_id"):
            state += f'<small>{_text(row["action_id"])}</small>'
        rows.append([location(row), _text(row["kind"]), _text(tool), _text(row.get("stage")), detail, state])
    if not rows and not report["first_deviation"]:
        return ""
    return ('<section><h2>Failures, recovery and action evidence</h2>'
            + highlight("First deviation", report["first_deviation"])
            + highlight("Last recorded blocker", report["final_blocker"])
            + _details("Unresolved errors", report["unresolved_errors"])
            + _details("Verified alternatives and sample sizes", report["verified_alternatives"])
            + _table(["Event", "Record", "Tool or arm", "Logged stage", "Reason or response", "Receipt"], rows)
            + "</section>")


def _timeline(events, origin):
    labels = {"start": "Start", "plan": "Plan", "failure": "Failure", "tool": "Call",
              "action": "Receipt", "result": "Task status", "control": "Control", "recovery": "Recovery",
              "callback_error": "Callback error", "verification": "Verification", "reconcile": "Reconciliation",
              "advice": "Operator input", "candidate": "Candidate", "progress": "Progress",
              "reasoning_request": "Model request", "reasoning_estimate": "Estimated rounds", "unlock": "Operator unlock",
              "model_assessment": "R checks by criterion", "completion_criteria": "Completion criteria",
              "assessment_rejected": "Invalid assessment rejected", "probe_revision": "Revised probe",
              "quality_gate": "Pre-action check", "budget_exhausted": "Budget exhausted", "extend": "Budget extension",
              "repeated_failure": "Known computation error", "tool_request": "Tool request",
              "sam3_search": "Target search", "sam3_review": "SAM3 archive", "sam3_review_error": "Archive error",
              "search_recovery": "Region review", "stationary_feedback": "Stability check",
              "inter_arm_recheck": "Dual-arm check", "controller_wait": "Controller observation",
              "fact_refresh": "Input refresh", "frame_restored": "Frame restored"}
    lines = []
    for event in events:
        kind = event["kind"]
        title = _text(labels.get(kind, kind))
        problem = event.get("error") or kind in ("failure", "recovery", "callback_error")
        style = "tag warn" if problem else "tag"
        description = (event.get("name") or event.get("status") or event.get("reason")
                       or event.get("error") or "")
        if kind == "reasoning_request" and "pace" in event:
            remaining = event.get("remaining_percent")
            budget = f"{remaining:g}% remaining" if remaining is not None else "No round limit"
            description = f"Round {event['round']} · {budget} · {event['severity']} · {event['pace']}"
        if kind == "progress":
            description = f"{event.get('tool')} · {event.get('completed')}/{event.get('planned')}"
        if kind == "recovery":
            if event.get("strategy") == "refresh_input":
                title = "Input refresh"
            description = f"{event.get('strategy')} · {description}"
        if kind == "recovery" and event.get("camera"):
            description = f"{description} → {event['camera']}"
        elapsed = event.get("elapsed_ms")
        duration = f" · {elapsed:.2f} ms" if elapsed is not None else ""
        offset = f"+{event['time'] - origin:.3f} s" if "time" in event else ""
        sequence = f'#{_text(event["seq"])} · ' if "seq" in event else ""
        summary = (f'<small>{sequence}{offset}</small><span class="{style}">{title}</span> '
                   f'{_text(description)}<small>{duration}</small>')
        lines.append(_details(summary, event))
    return "".join(lines) or '<p class="note">No events yet.</p>'


def render(job, events, actions):
    """Return standalone HTML in English from Journal.load / events / actions values."""
    start = next((e for e in events if e["kind"] == "start"), {})
    tools = [e for e in events if e["kind"] == "tool"]
    plans = [e for e in events if e["kind"] == "plan"]
    report = critic.analyze(events, checkpoint=job)
    metrics = report["metrics"]
    devices = "".join(f'<span class="device">{_text(d)}</span>' for d in start.get("devices", []))
    times = [e["time"] for e in events if "time" in e]
    origin = times[0] if times else 0
    stamp = (datetime.fromtimestamp(origin, timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
             + " UTC+8" if times else "Timestamp unavailable")
    duration = f"{times[-1] - origin:.3f} s" if len(times) > 1 else "—"
    def seconds(name):
        value = metrics.get(name)
        return f"{value / 1000:.3f} s" if value is not None else "Unknown"
    stats = [("Wall time", duration), ("Active time", seconds("active_ms")),
             ("Paused", seconds("paused_ms")), ("Waiting for input", seconds("human_ms")),
             ("Model time", seconds("model_ms")), ("Tool time", seconds("tools_ms")),
             ("Capture time", seconds("capture_ms")), ("Other nested tool time", seconds("nested_tool_ms")),
             ("Other top-level tool time", seconds("root_tool_ms")),
             ("Controller time", seconds("motion_ms")), ("Reconciliation", seconds("reconcile_ms")),
             ("Plan versions", metrics["plan_versions"]),
             ("Main rounds", job.get("main_rounds", metrics["main_rounds"])), ("Model requests", job.get("requests", metrics["reasoning_requests"])),
             ("Tool and skill calls", len(tools)), ("Logical operations", metrics["logical_operations"]),
             ("Top-level calls", metrics["top_level_calls"]), ("Nested calls", metrics["nested_calls"]),
             ("Tool charges", job.get("calls", metrics["tool_charges"])),
             ("Captures", job.get("captures", metrics["captures"])), ("Valid exposures", metrics["valid_exposures"]),
             ("Input refreshes", metrics["upstream_refreshes"]), ("Local recoveries", metrics["local_recoveries"]),
             ("Model recoveries", metrics["model_recoveries"]), ("Human request events", metrics["human_events"]),
             ("Input wait events", metrics["waiting_events"]), ("Resume events", metrics["resume_events"]),
             ("Human charges", job.get("human", metrics["human_charges"])),
             ("Matched replies", metrics["human_interventions"]), ("Action records", len(actions)),
             ("Dispatched actions", metrics["dispatched_actions"]), ("Completed actions", metrics["completed_actions"]),
             ("Not sent", metrics["not_sent"]), ("Trial lifts", metrics["trial_lifts"]),
             ("Reported lifts", metrics["reported_lifts"]), ("Measured lifts", metrics["verified_lifts"])]
    cards = "".join(f"<div><small>{label}</small><b>{_text(value)}</b></div>" for label, value in stats)
    receipts = []
    for action in actions:
        intent = action.get("intent") or {}
        receipts.append([_text(intent.get("device")), _text(intent.get("operation")),
                         _text(action.get("path")), _text(action.get("state")),
                         _details(_text(action.get("id")), action)])
    task = job.get("task", {})
    goal = _text(task.get("goal") or start.get("goal") or job["id"])
    state = _text(job.get("status"))
    badge = "tag" if state == "SUCCEEDED" else "tag warn"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Task review · {goal}</title><style>{_STYLE}</style></head>
<body><main>
<header>
<div class="row"><small>Task review / {_text(job.get("cell"))} / {stamp}</small>
<span class="{badge}">{state}</span></div>
<h1>{goal}</h1><p>{_text(job.get("reason") or "")}</p>
<small>Task ID {_text(job["id"])}  ·  Calibration version {_text(start.get("calibration"))}</small>
<div class="devices">Devices {devices or "—"}</div>
<div class="stats">{cards}</div></header>
{_details("Model requests by purpose", metrics["request_counts"])}{_details("Model errors", metrics["request_failures"])}
{_details("Operator instruction outcomes at this checkpoint", report["instruction_summary"])}
{_failures(report)}
<section><h2>Plans and revisions</h2>{_plans(plans)}</section>
<section><h2>Measurements and verification</h2>{_measurements(tools)}
{_details("Criteria and cited evidence", job.get("criterion_status", []))}
{_details("Historical witnesses", job.get("process_witnesses", {}))}
{_details("Goal and verification rules", task)}{_details("Saved observations and step results", job.get("facts", {}))}</section>
<section><h2>Action receipts</h2>{_table(["Device", "Operation", "Step path", "Action status", "Action ID and details"], receipts)}
<p class="note">Several calls may use one observation or receipt. Only distinct completed receipts count toward multiple completions at a step.</p>
{_details("Reused evidence and steps with multiple completions", report["repetitions"])}
{_details("Dispatch attempts and feedback by step", report.get("action_steps", []))}</section>
<section><h2>Tool and skill calls</h2>{_tool_summary(tools)}</section>
<section><h2>Event timeline</h2><p class="note">Events appear in journal order. Expand a row to see errors, recovery attempts and raw event data. Each parent call includes the time spent on nested calls.</p>
{_timeline(events, origin)}</section>
</main></body></html>"""
