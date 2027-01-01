"""Count method choices, receipts, failure episodes and independently accepted effects."""
from __future__ import annotations

from collections import Counter, defaultdict

from ..accounting import WAITING, timing
from .evidence import prepare
from .cases import extract


_HINTS = {
    "inter_arm_feedback:*:moving": "Compare timestamped joint speeds with dispatch and settling times.",
    "object_not_at_gripper": "Check target association, frame transforms and gripper observations.",
    "missing_grasp_baseline": "Trace the closure, baseline invalidation and prior lift receipt.",
    "no_feasible_candidate": "Separate absent planning inputs from rejected trajectories.",
    "instance_relocalization_required": "Check exposure changes and dependency invalidation.",
}
_FIELDS = ("seq", "canonical", "stage", "effect", "version", "variant", "has_box", "writes",
           "observation", "side_effects", "output", "nested", "feature", "phase", "criteria", "criteria_version")


def _delta(start, end):
    return round(1000 * (end - start), 3) if None not in (start, end) and start <= end else None


def _start(row):
    if row["time"] is not None and row["elapsed_ms"] is not None:
        return row["time"] - row["elapsed_ms"] / 1000


def _choices(rows):
    """Keep separate statistics for a method and for switching to it after a failure."""
    latest, choices = {}, []
    interventions = requests = tokens = 0
    for row in rows:
        interventions += row["kind"] == "advice" and row["matched"]
        requests += row["kind"] == "reasoning_request"
        tokens += row.get("tokens", 0) if row["kind"] == "plan" else 0
        if row["kind"] != "tool":
            continue
        key = (row["stage"], row["effect"], row["target_id"] or row["path"], row["arm"],
               row["nested"], row["feature"], row["phase"], row["instance"])
        method = (row["canonical"], row["version"], row["variant"], row["has_box"])
        previous = latest.get(key)
        recovering = previous and previous["outcome"] == "failed"
        if recovering and previous["_method"] == method:
            choice = previous
            choice["retries"] += 1
        else:
            choice = {k: row[k] for k in _FIELDS}
            choice.update(role="recovery" if recovering else "first",
                          error=previous["problem"] if recovering else None,
                          initial=row["outcome"], retries=0, mixed=False, criteria_changed=False,
                          _method=method, _start=previous["_end"] if recovering else _start(row),
                          _cost=previous["_end_cost"] if recovering else (interventions, requests, tokens),
                          _camera=previous["_camera"] if recovering else row["camera"],
                          _criteria=previous["_criteria"] if recovering else row["criteria"],
                          _label=previous["_label"] if recovering else row.get("criteria_id"),
                          _target=row["target_id"], _arm=row["arm"])
            choices.append(choice)
            latest[key] = choice
        before = choice["_cost"]
        # An unknown follow-up cannot erase a confirmed failure or imply success.
        outcome = row["outcome"]
        if choice["retries"] and outcome == "unknown":
            outcome = "failed"
        choice.update(criteria_id=row.get("criteria_id"), outcome=outcome, problem=row["problem"] or choice.get("problem"),
                      source=row["source"], proof_seq=row["proof_seq"], last_seq=row["seq"],
                      reworked=row["reworked"], interventions=interventions - before[0],
                      requests=requests - before[1], tokens=tokens - before[2],
                      elapsed_ms=_delta(choice["_start"], row["checked_at"]),
                      _end=row["checked_at"], _end_cost=(interventions, requests, tokens))
        if choice["_criteria"] != row["criteria"] or choice["_label"] != row.get("criteria_id"):
            choice["criteria_changed"] = True
        if choice["_camera"] != row["camera"] or choice["interventions"] or choice["criteria_changed"]:
            choice["mixed"] = True
        if outcome == "passed":
            choice["problem"] = None
    return choices


def _failures(rows, choices):
    """Group nested propagation without treating a legacy incident ID as a cause."""
    open_faults, episodes, solutions = {}, [], []
    accepted = defaultdict(list)
    for c in choices:
        if c["outcome"] == "passed" and not (c["reworked"] or c["criteria_changed"]):
            accepted[max(c["proof_seq"], c["last_seq"])].append(c)
    latest = None
    tools, action_paths, rejected = {}, {}, set()
    for row in rows:
        # Only charge the current failure. Unresolved older episodes retain their
        # evidence, but cannot all incur the same request or wall-clock interval.
        if latest:
            latest["requests"] += row["kind"] == "reasoning_request"
            latest["interventions"] += row["kind"] == "advice" and row["matched"]
            latest["tokens"] += row.get("tokens", 0) if row["kind"] == "plan" else 0
            latest["elapsed_ms"] += _delta(latest["_stamp"], row["time"]) or 0
            latest["_stamp"] = row["time"]
        if row["kind"] == "tool":
            tools[row["path"]] = row
        if row["kind"] == "action" and row.get("action_id") and row.get("path"):
            action_paths[row["action_id"]] = row["path"]
            if row["state"] == "NOT_SENT":
                rejected.add(row["action_id"])
        if (row["kind"] in ("action", "motion_feedback", "reconcile") and row["state"] == "COMPLETED"
                and row["action_id"] in action_paths):
            completed_path = action_paths[row["action_id"]]
            for key, fault in list(open_faults.items()):
                # A later dispatch at the same step resolves only a rejection of
                # that step. This does not certify grasp, placement or the task.
                old = fault.get("action_id")
                if old not in rejected or action_paths.get(old) != completed_path:
                    continue
                fault.update(recovered=True, end_seq=row["seq"], completed_action=row["action_id"])
                del open_faults[key]
                if fault is latest:
                    latest = None
        if row["kind"] == "failure":
            tool = tools.get(row["path"], {})
            for field in ("target_id", "arm", "action_id"):
                if not row[field]:
                    row[field] = tool.get(field)
            key = (row["error"], row["incident_id"] or row["path"] or row["seq"], row["tool"],
                   row["target_id"], row["arm"], row["action_id"])
            if key not in open_faults:
                fault = dict(row, records=0, effect=tool.get("effect"), last_seq=row["seq"],
                             uncertain=not row["incident_id"] or not row["path"],
                             recovered=False, requests=0, interventions=0, tokens=0, elapsed_ms=0)
                open_faults[key] = fault
                episodes.append(fault)
            fault = open_faults[key]
            latest = fault
            fault.update(records=fault["records"] + 1, last_seq=row["seq"], _stamp=row["time"])
        for c in accepted.get(row["seq"], ()):
            if not c["_target"] or c["nested"]:
                continue
            for key, fault in list(open_faults.items()):
                if ((fault["effect"], fault["target_id"], fault["arm"]) != (c["effect"], c["_target"], c["_arm"])
                        or fault.get("feature") and fault["feature"] != c["feature"]
                        or fault["last_seq"] >= c["last_seq"] or not (c["retries"] or c["role"] == "recovery")):
                    continue
                fault.update(recovered=True, end_seq=row["seq"])
                solutions.append(dict(failure_seq=fault["seq"], proof_seq=c["proof_seq"], effect=c["effect"],
                                      method=c["canonical"], variant=c["variant"],
                                      combined=c["mixed"] or bool(fault["interventions"])))
                del open_faults[key]
                if fault is latest:
                    latest = None
    for fault in episodes:
        fault.pop("_stamp")
    return episodes, solutions


def _errors(faults):
    grouped = defaultdict(list)
    for fault in faults:
        grouped[fault["error"]].append(fault)
    output = []
    for error, items in grouped.items():
        output.append(dict(error=error, records=sum(f["records"] for f in items), incidents=len(items),
                           incident_ids=len({f["incident_id"] for f in items if f["incident_id"]}),
                           uncertain=sum(f["uncertain"] for f in items),
                           requests=sum(f["requests"] for f in items),
                           recovered=sum(f["recovered"] for f in items),
                           recovery_ms=sum(f["elapsed_ms"] or 0 for f in items if f["recovered"]),
                           hypothesis=_HINTS.get(error, "Unresolved. Inspect the indexed evidence."),
                           first_seq=items[0]["seq"], last_seq=max(f["last_seq"] for f in items)))
    return sorted(output, key=lambda r: (-r["records"], r["first_seq"]))


def _recommendations(rows):
    """Separate suggestions, planner selection and observable execution by request."""
    current, result = None, []
    for row in rows:
        if row["kind"] == "reasoning_request":
            current = None
        if row["kind"] == "recommendation":
            current = dict(seq=row["seq"], request=row["request"], tokens=row["tokens"],
                           elapsed_ms=row["elapsed_ms"], tool=row["tool"], variant=row["variant"],
                           adopted=None, executed_seq=None, verified_gain=None, reserved_bytes=row["tokens"],
                           estimated_bytes=row["estimated_bytes"], blocked_by=row["blocked_by"],
                           channel=row["channel"], target_id=row["target_id"], feature=row["feature"],
                           camera=row["camera"], delivery="unknown" if row["delivery"] == "reserved" else row["delivery"])
            result.append(current)
        elif current and row["kind"] == "reasoning_result" and current["tokens"]:
            current.update(delivery="received" if row["delivery"] == "returned" else "unknown",
                           usage=row["usage"] or None)
        elif current and row["kind"] == "recommendation_result" and row["request"] == current["request"]:
            current["adopted"] = row["adopted"]
        elif (current and current["tokens"] and current["adopted"] and row["kind"] == "tool"
              and not row["nested"] and row["canonical"] == current["tool"] and row["variant"] == current["variant"]
              and current["target_id"] in (None, row["target_id"]) and current["feature"] in (None, row["feature"])
              and current["camera"] in (None, row["camera"])):
            current.update(executed_seq=row["seq"], outcome=row["outcome"], proof_seq=row["proof_seq"],
                           reworked=row["reworked"], verified_gain=None if row["outcome"] == "unknown" else
                           row["outcome"] == "passed" and not row["reworked"])
            current = None
    return result


def summarize(meta, rows, actions):
    """Return a local audit trail and the much narrower records eligible for retrieval."""
    prepare(rows)
    choices = _choices(rows)
    faults, solutions = _failures(rows, choices)
    blocker = max((f for f in faults if not f["recovered"]), key=lambda f: f["last_seq"], default=None)
    result = next((r for r in reversed(rows) if r["kind"] == "result"), {})
    status = meta["status"]
    passed = result.get("ground_truth")
    tools, stages, receipts = Counter(), {}, defaultdict(set)
    states, plan_seq = {}, None
    deviation = None
    for row in rows:
        kind = row["kind"]
        if kind == "plan":
            plan_seq = row["seq"]
        if kind in ("action", "motion_feedback", "reconcile") and row["action_id"] and row["state"]:
            states[row["action_id"]] = row["state"]
        if kind == "failure" or kind == "tool" and row["problem"]:
            deviation = deviation or dict(seq=row["seq"], tool=row.get("tool") or row.get("canonical"),
                                          error=row.get("error") or row.get("problem"))
        if kind != "tool":
            continue
        name = row["canonical"]
        tools[name] += 1
        if row["action_id"] and row["action_state"] == "COMPLETED":
            receipts[name].add(row["action_id"])
        if not row["nested"]:
            stage = stages.setdefault(row["stage"], dict(first_seq=row["seq"], tools=Counter(), effects=Counter(),
                                                        proof=[], failures=0, plan_seqs=[], tool_ms=0.0,
                                                        receipt_seqs=[], untimed=0))
            if plan_seq and plan_seq not in stage["plan_seqs"]:
                stage["plan_seqs"].append(plan_seq)
            if row["action_id"] and row["action_state"]:
                stage["receipt_seqs"].append(row["seq"])
            # Top-level calls are synchronous. The child span is included already.
            stage["tool_ms"] += row["elapsed_ms"] or 0
            stage["untimed"] += row["elapsed_ms"] is None
            stage["last_seq"] = row["seq"]
            stage["tools"][name] += 1
            stage["effects"][row["effect"]] += 1
            stage["failures"] += row["outcome"] == "failed"
            if row["proof_seq"] and row["outcome"] == "passed" and not row["reworked"]:
                stage["proof"].append(row["proof_seq"])
    states.update(actions)

    def seqs(kind):
        return [r["seq"] for r in rows if r["kind"] == kind and r.get("matched", True)]

    elapsed = timing(rows, result)
    summary = dict(meta, **extract(rows), events=len(rows), failures=sum(f["records"] for f in faults),
                   goal_seq=next(iter(seqs("start")), None),
                   incident_ids=len({f["incident_id"] for f in faults if f["incident_id"]}),
                   errors=_errors(faults), episodes=faults, verified_recoveries=solutions,
                   first_deviation=deviation, final_blocker=None if status == "SUCCEEDED" else blocker,
                   tool_calls=dict(tools), action_states=dict(Counter(states.values())),
                   completed_receipts={k: len(v) for k, v in receipts.items()}, stages=stages,
                   recommendation_seqs=seqs("recommendation"), recommendation_results=seqs("recommendation_result"),
                   recommendations=_recommendations(rows),
                   plan_seqs=seqs("plan"), correction_seqs=seqs("advice"), recovery_seqs=seqs("recovery"),
                   independent_success=(passed and status == "SUCCEEDED")
                   if type(passed) is bool and status and status not in WAITING else None,
                   wall_ms=elapsed["wall_ms"], active_ms=elapsed["active_ms"],
                   elapsed_ms=elapsed["elapsed_ms"] if status and status not in WAITING else None)
    return summary, [{k: v for k, v in c.items() if not k.startswith("_")} for c in choices]
