"""Operational counters for a single task. Event rows, charges and outcomes are separate."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import isfinite

WAITING = {"PAUSED", "WAITING_INPUT", "RECONCILE", "SAFETY_HOLD", "RECOVERING", "RUNNING", "PENDING",
           "RETURNED"}


def _number(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


def _distinct(events, key):
    seen = set()
    for e in events:
        value = e.get(key)
        # Missing IDs in older logs represent separate attempts, never one shared attempt.
        if value:
            if value in seen:
                continue
            seen.add(value)
        yield e


def request_events(events):
    return list(_distinct((e for e in events if e["kind"] == "reasoning_request"), "request_id"))


def _nested(event):
    return bool(event["parent_call_id"]) if "parent_call_id" in event else "." in (event.get("path") or "")


def _capture(event):
    return (event.get("canonical") or event.get("name")) in ("capture", "capture_keyframe")


def counts(events, final):
    requests = request_events(events)
    usage = Counter(e.get("request_kind", "unclassified") for e in requests)
    outcomes = list(_distinct((e for e in events if e["kind"] == "reasoning_result"), "request_id"))
    delivered = {e.get("request_id") for e in outcomes if e.get("request_id")}
    errors = Counter(e.get("error_type", "unknown") for e in outcomes if e.get("outcome") == "error")
    main = None if usage["unclassified"] else usage["main"]
    versions = len(list(_distinct((e for e in events if e["kind"] == "plan"), "version")))
    prompts = [e for e in events if e["kind"] == "human_request"]
    unique = list(_distinct(prompts, "question"))
    human = max((e["count"] for e in unique if type(e.get("count")) is int), default=None)
    tools = list(_distinct((e for e in events if e["kind"] == "tool"), "call_id"))
    top_level = [e for e in tools if not _nested(e)]
    operations = {("id", tool["operation_id"]) if tool.get("operation_id") else
                  ("legacy", tool.get("path") or n) for n, tool in enumerate(top_level)}
    charged = None
    if tools and all("charged" in e for e in tools):
        charged = sum(e["charged"] is True for e in tools)
    frames, attempts, nested = set(), set(), set()
    for index, tool in enumerate(tools):
        if not _capture(tool):
            continue
        out = tool.get("output")
        out = out if isinstance(out, dict) else {}
        frame = out.get("frame_id")
        if frame and not tool.get("error") and not out.get("gaps") and not out.get("stale"):
            frames.add(frame)
        # Capture and capture_keyframe delegate to each other on different backends.
        # A failed nested read can propagate without a frame ID. Count its leaf once.
        path = tool.get("path") or ""
        identifier = tool.get("call_id") or path
        if identifier and identifier in nested:
            nested.discard(identifier)
            continue
        if tool.get("parent_call_id"):
            nested.add(tool["parent_call_id"])
        elif "." in path and "call_id" not in tool:
            nested.add(path.rsplit(".", 1)[0])
        attempts.add(tool.get("capture_id") or frame or index)
    # Later snapshots supersede inference and include attempts interrupted before a tool result.
    captures = final.get("captures", len(attempts))
    return dict(plan_versions=versions, planning_rounds=main if requests else versions,
                main_rounds=main, plan_revisions=max(0, versions - 1),
                reasoning_requests=len(requests), request_counts=dict(usage), request_failures=dict(errors),
                unmatched_requests=sum(e.get("request_id") not in delivered for e in requests),
                model_charges=final.get("requests", len(requests)),
                tool_events=sum(e["kind"] == "tool" for e in events),
                top_level_calls=len(top_level), nested_calls=len(tools)-len(top_level),
                logical_operations=len(operations),
                root_calls=len(list(_distinct(top_level, "root_call_id"))), tool_charges=final.get("calls", charged),
                captures=captures, capture_attempts=captures, valid_exposures=len(frames),
                resume_events=sum(e["kind"] == "resume" for e in events),
                operator_responses=sum(e["kind"] == "operator_response" for e in events),
                waiting_events=sum(e["kind"] == "result" and e.get("status") == "WAITING_INPUT" for e in events),
                human_events=len(prompts), human_requests=len(unique), human_charges=final.get("human", human))


def _durations(intervals, start, end):
    """Sweep once. A parent duration includes its child and cannot be added to it."""
    ordered = ("paused", "human", "reconcile", "motion", "model", "capture", "nested_tool", "root_tool")
    changes = defaultdict(Counter)
    for kind, spans in intervals.items():
        for left, right in spans:
            left, right = max(left, start), min(right, end)
            if left < right:
                changes[left][kind] += 1
                changes[right][kind] -= 1
    durations, active, previous = Counter(), Counter(), start
    for instant in sorted(changes):
        for name in ordered:
            if active[name]:
                durations[name] += instant - previous
                break
        active.update(changes[instant])
        previous = instant
    return {k + "_ms": round(durations[k] * 1000, 3) for k in ordered}


def timing(events, final):
    """Distinguish waiting, computation and controller time. Never impute a missing resume."""
    stamps = [e["time"] for e in events if _number(e.get("time"))]
    end = final.get("time")
    active = final.get("status") in WAITING or not final.get("status")
    total = final.get("elapsed_ms")
    unknown = dict(paused_ms=None, human_ms=None, model_ms=None, motion_ms=None,
                   tools_ms=None, reconcile_ms=None, active_ms=None, wall_ms=None, first_action_ms=None,
                   capture_ms=None, nested_tool_ms=None, root_tool_ms=None,
                   elapsed_ms=None if active else total)
    if not _number(end) or len(stamps) < 2 or end < stamps[0]:
        return unknown
    first = stamps[0]
    wall = round((end-first) * 1000, 3)
    spans = defaultdict(list)
    waiting, pending, missing = {}, {}, set()
    requests, seen = {}, set()
    first_action = None
    def stop(kind, t):
        if kind in waiting:
            spans[kind].append((waiting.pop(kind), t))

    for e in events:
        name = e["kind"]
        t = e.get("time")
        if not _number(t) or t > end:
            continue
        if name == "result":
            kind = {"PAUSED": "paused", "WAITING_INPUT": "human", "RECONCILE": "reconcile"}.get(e.get("status"))
            if kind:
                waiting.setdefault(kind, t)
        elif name == "resume":
            stop("paused", t)
        elif name == "advice" and e.get("matched"):
            stop("human", t)
        elif name == "control" and e.get("value") in ("cancel", "resume"):
            stop("paused", t)
        if name in ("plan", "reasoning_request", "tool", "action"):
            for kind in ("paused", "human"):
                if kind in waiting:
                    missing.add(kind)
                    waiting.pop(kind)
        if name == "reasoning_request":
            if e.get("request_id"):
                requests.setdefault(e["request_id"], t)
            else:
                missing.add("model")
        if name in ("tool", "reasoning_result"):
            category = "capture" if _capture(e) else "nested_tool" if _nested(e) else "root_tool"
            if name == "reasoning_result":
                category = "model"
                if e.get("request_id") in seen:
                    continue
                seen.add(e.get("request_id"))
            ms = e.get("elapsed_ms")
            if _number(ms):
                spans[category].append((t - ms / 1000, t))
            elif category == "model" and e.get("request_id") in requests:
                spans[category].append((requests[e["request_id"]], t))
            else:
                missing.add(category)
        if name in ("action", "motion_feedback", "reconcile"):
            receipt = e.get("receipt") or e
            uid = receipt.get("action_id")
            state = receipt.get("state") or receipt.get("outcome")
            if name == "action" and state not in (None, "NOT_SENT"):
                if first_action is None:
                    first_action = t
                if uid and state in ("IN_FLIGHT", "PENDING", "UNKNOWN"):
                    pending.setdefault(uid, t)
                elif _number(e.get("elapsed_ms")):
                    spans["motion"].append((t-e["elapsed_ms"]/1000, t))
                else:
                    missing.add("motion")
            if state in ("COMPLETED", "NOT_SENT", "ABORTED", "PARTIAL"):
                if uid in pending:
                    spans["motion"].append((pending.pop(uid), t))
                if name in ("motion_feedback", "reconcile"):
                    stop("reconcile", t)
    for kind in list(waiting):
        stop(kind, end)
    if requests.keys() - seen:
        missing.add("model")
    if pending:
        missing.add("motion")
    measured = _durations(spans, first, end)
    # Determining overlap with a missing pause boundary would fabricate autonomous time.
    if missing.intersection(("human", "paused")):
        missing.update(("human", "paused"))
    for category in missing:
        measured[category + "_ms"] = None
    parts = ("capture_ms", "nested_tool_ms", "root_tool_ms")
    measured["tools_ms"] = (round(sum(measured[k] for k in parts), 3)
                            if all(measured[k] is not None for k in parts) else None)
    working = None if "human" in missing else round(wall - measured["paused_ms"] - measured["human_ms"], 3)
    return dict(measured, wall_ms=wall, active_ms=working,
                first_action_ms=None if first_action is None else round((first_action-first)*1000, 3),
                elapsed_ms=None if active else final.get("elapsed_ms", working))


def receipt_steps(events):
    """Group rejected attempts and eventual dispatch by logical path, preserving every receipt."""
    by_id, by_path, pending = {}, {}, set()
    for e in events:
        if e["kind"] == "result" and e.get("status") == "RECONCILE":
            # Old checkpoints only name the action in a free-form reason.
            # Never guess between two outstanding dispatches.
            uid = e.get("action_id")
            if not uid:
                ids = [key for key in pending if key in str(e.get("reason", "")).split()]
                if len(ids) == 1:
                    uid = ids[0]
                elif len(pending) == 1:
                    uid = next(iter(pending))
            if uid in pending and by_id[uid]["states"][-1] != "RECONCILE":
                by_id[uid]["states"].append("RECONCILE")
            continue
        if e["kind"] not in ("action", "motion_feedback", "reconcile"):
            continue
        row = e.get("receipt") or e
        uid, state = row.get("action_id"), row.get("state") or row.get("outcome")
        if not uid or not state:
            continue
        if uid not in by_id:
            attempt = by_id[uid] = dict(action_id=uid, states=[])
            key = row.get("path") or uid
            by_path.setdefault(key, []).append(attempt)
        attempt = by_id[uid]
        if state in ("IN_FLIGHT", "PENDING", "UNKNOWN"):
            pending.add(uid)
        else:
            pending.discard(uid)
        if not attempt["states"] or attempt["states"][-1] != state:
            attempt["states"].append(state)
    return [dict(path=path, attempts=attempts, state=attempts[-1]["states"][-1]) for path, attempts in by_path.items()]


def repetitions(events, steps):
    """Separate reusing an observation or receipt from multiple completed dispatches.

    Reusing an ID in different root calls is provable. A shared image, similar
    arguments, repeated feedback or a nested wrapper alone is insufficient.
    """
    references = defaultdict(dict)
    observed = {e["observation_id"] for e in events if e["kind"] == "manipulation_evidence"
                and isinstance(e.get("observation_id"), str)}
    completed = {a["action_id"] for step in steps for a in step["attempts"] if a["states"][-1] == "COMPLETED"}
    for index, event in enumerate(events):
        if event["kind"] != "tool" or _nested(event) or event.get("error"):
            continue
        root = event.get("root_call_id") or event.get("call_id")
        output = event.get("output")
        if not root or not isinstance(output, dict):
            continue
        receipt = output.get("receipt") or output
        action = receipt.get("action_id") if isinstance(receipt, dict) and receipt.get("state") == "COMPLETED" else None
        for kind, value, issued in (("observation", output.get("observation_id"), observed),
                                     ("receipt", action, completed)):
            if isinstance(value, str) and value and value in issued:
                location = {"seq": event["seq"]} if "seq" in event else {"index": index}
                references[kind, value].setdefault(root, location)
    counts, examples = Counter(), []
    for (kind, identity), roots in references.items():
        if len(roots) > 1:
            counts[kind] += 1
            if len(examples) < 4:
                examples.append(dict(kind=kind, id=identity, root_calls=len(roots),
                                     first=next(iter(roots.values())), last=next(reversed(roots.values()))))
    # A path can have several attempts due to NOT_SENT. Only independent
    # completed receipt IDs for the very same path support this finding.
    multiple = []
    for step in steps:
        ids = [a["action_id"] for a in step["attempts"] if a["action_id"] in completed]
        if len(ids) > 1:
            multiple.append(dict(path=step["path"], receipt_ids=ids[:4], count=len(ids)))
    return dict(reused_observation_ids=counts["observation"], reused_receipt_ids=counts["receipt"],
                multiple_completion_paths=len(multiple), reuse_examples=examples, completions=multiple[:4])
