"""Project a journal into small local records without raw parameters or images."""
from __future__ import annotations

from hashlib import sha256
import json

from harness.registry.tool_contracts import contract
from .classification import normalize_error, variant


def _dict(value):
    return value if isinstance(value, dict) else {}


def _digest(value):
    if value is not None:
        return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def _tool(event):
    args, out = _dict(event.get("args")), _dict(event.get("output"))
    name = event.get("name", "")
    legacy = contract(name, pure=False)
    canonical = event.get("canonical") or legacy["canonical"]
    measure = _dict(out.get("measurement")) or out
    quality = _dict(out.get("quality"))
    gaps = out.get("gaps") or quality.get("gaps") or []
    problem = event.get("error") or (gaps[0] if gaps else None)
    if out.get("ok") is False or quality.get("ok") is False:
        problem = problem or "quality_failed"
    frame = measure.get("frame_id") or out.get("frame_id")
    frame_arg = _dict(args.get("frame")).get("frame_id")
    if (out.get("stale") or measure.get("stale") or _dict(args.get("frame")).get("stale")
            or frame_arg and frame and frame_arg != frame):
        problem = problem or "observation_mismatch"
    report_only = out.get("physical_proof") is False or out.get("holding_state") == "reported_held"
    receipt = _dict(out.get("receipt")) or out
    criteria = args.get("criteria")
    # A measurement must have a real frame, a task check and an identity. Plain
    # numbers, a returned mask, a closing receipt and an R assertion are unlabelled.
    checked = (canonical in ("inspect", "find_object") and frame and criteria
               and quality.get("ok") is True and not measure.get("gaps")
               and measure.get("median_m") is not None and measure.get("valid_pixels", 0))
    method = variant(canonical, args)
    ref = _dict(out.get("instance_ref") if canonical == "segment" else args.get("target"))
    return dict(path=event.get("path", ""), canonical=canonical, version=event.get("version"),
                effect=event.get("effect") or canonical, stage=event.get("stage") or legacy["recovery_stage"],
                variant=method, has_box=method == "box_xyxy" or event.get("has_box") is True,
                writes=event.get("writes"), observation=event.get("observation"),
                side_effects=event.get("side_effects"), output=event.get("output_contract"),
                target_id=event.get("target_id") or args.get("target_id"), returned_target=out.get("target_id"),
                arm=args.get("arm") or out.get("arm"),
                camera=_digest(args.get("camera") or measure.get("camera")), frame=frame or frame_arg,
                criteria=_digest(criteria), elapsed_ms=event.get("elapsed_ms"),
                instance=_digest(ref.get("instance_id")), source_frame=out.get("source_frame_id"),
                selected=out.get("selection_status") == "selected",
                action_id=receipt.get("action_id"), action_state=receipt.get("state"),
                observation_id=out.get("observation_id") if out.get("held") is True else None,
                held_target=_digest(out.get("target")) if out.get("held") is True else None,
                checked=bool(checked), report_only=report_only, problem=normalize_error(problem) if problem else None)


def project(event, seq):
    """Only a journal sequence is a stable reference across paused/terminal snapshots."""
    kind = event["kind"]
    row = dict(seq=seq, kind=kind, time=event.get("time"))
    if kind == "tool":
        row.update(_tool(event))
    elif kind == "plan":
        usage = event.get("usage") or {}
        plan = event.get("plan") or {}
        row.update(version=event.get("version"), steps=[
            {k: s[k] for k in ("tool", "target_id", "as") if k in s} for s in plan.get("steps", [])],
            tokens=usage.get("total_tokens") or ((usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0)))
    elif kind == "failure":
        origin, step = event.get("origin") or {}, event.get("step") or {}
        row.update(error=normalize_error(event.get("error") or event.get("category")),
                   incident_id=event.get("incident_id"), path=origin.get("path"),
                   tool=origin.get("tool") or step.get("tool"), action_id=origin.get("action_id"),
                   arm=origin.get("arm") or _dict(step.get("args")).get("arm"),
                   target_id=step.get("target_id"), stage=event.get("recovery_stage"))
    elif kind == "facts_invalidated":
        row.update(variables=[event.get("variable"), *event.get("affected", [])])
    elif kind == "stage_verification":
        row.update({k: event[k] for k in ("path", "tool_seq", "target_id", "source", "passed",
                                         "action_id", "frame_id", "criteria_id") if k in event})
    elif kind == "manipulation_evidence":
        row["held_target"] = _digest(event.get("target"))
        row.update({k: event.get(k) for k in ("held", "observation_id", "arm", "frame_id", "action_id",
                                              "previous_frame_id", "holding_source")})
    elif kind == "action":
        receipt = event.get("receipt") or {}
        row.update(action_id=receipt.get("action_id"), state=receipt.get("state"), path=receipt.get("path"))
    elif kind in ("motion_feedback", "reconcile"):
        row.update(action_id=event.get("action_id"), state=event.get("state") or event.get("outcome"))
    elif kind == "result":
        row.update(status=event.get("status"), ground_truth=event.get("ground_truth"))
    elif kind == "advice":
        row.update(matched=event.get("matched") is True)
    elif kind in ("recommendation", "recommendation_result"):
        hint = _dict(event.get("advice"))
        name = hint.get("tool")
        row.update(request=event.get("request"), elapsed_ms=event.get("elapsed_ms"),
                   tool=contract(name, pure=False)["canonical"] if name else None,
                   variant=hint.get("mode", "default"), tokens=event.get("tokens") or 0,
                   adopted=event.get("adopted"))
    elif kind == "recovery":
        row.update(strategy=event.get("strategy"))
    return row


def _verified(tool, label):
    """Require an independent source addressing exactly this attempt and target."""
    return (label.get("source") in ("simulator", "annotation", "independent", "verifier")
            and isinstance(label.get("passed"), bool)
            and tool.get("target_id") and tool["target_id"] == label.get("target_id")
            and tool["path"] and tool["path"] == label.get("path")
            and label.get("tool_seq", tool["seq"]) == tool["seq"]
            and label.get("frame_id", tool["frame"]) == tool["frame"]
            and label.get("action_id", tool["action_id"]) == tool["action_id"])


def prepare(rows):
    """Join post-checks to attempts before counting choices, including later corrections."""
    plans, facts, latest, proofs = {}, {}, {}, {}
    for row in rows:
        kind = row["kind"]
        if kind == "plan":
            for i, step in enumerate(row["steps"]):
                plans[f"v{row['version']}/{i}"] = step
        elif kind == "manipulation_evidence" and row["held"] is True and row["observation_id"]:
            proofs[row["observation_id"]] = row
        elif kind == "tool":
            root = row["path"].split(".", 1)[0]
            step = plans.get(root, {})
            row["nested"] = root != row["path"]
            row["target_id"] = row["target_id"] or step.get("target_id")
            if row["returned_target"] and row["target_id"] != row["returned_target"]:
                row["problem"] = row["problem"] or "target_mismatch"
            row.update(outcome="failed" if row["problem"] else "unknown", reworked=False,
                       checked_at=row["time"], proof_seq=None, source=None)
            latest[row["path"]] = row
            if step.get("as") and not row["nested"]:
                facts[step["as"]] = row
            if row["problem"] or row["report_only"] or not row["target_id"]:
                continue
            if row["checked"]:
                row.update(outcome="passed", source="measurement_quality", proof_seq=row["seq"])
            proof = proofs.get(row["observation_id"])
            if (proof and row["frame"] and row["frame"] == proof["frame_id"] and row["arm"] == proof["arm"]
                    and row["held_target"] and row["held_target"] == proof["held_target"]
                    and row["action_id"] and row["action_id"] == proof["action_id"]
                    and row["action_state"] in (None, "COMPLETED") and proof["seq"] < row["seq"]
                    and (proof["holding_source"] in ("device_target", "observed_lift")
                         or proof["previous_frame_id"] and proof["previous_frame_id"] != row["frame"])):
                row.update(outcome="passed", source="physical_evidence", proof_seq=proof["seq"])
                del proofs[row["observation_id"]]
        elif kind == "stage_verification":
            tool = latest.get(row.get("path"))
            if (tool and _verified(tool, row) and not tool["report_only"]
                    and not (tool["problem"] or tool.get("invalidated_at"))):
                if not row["passed"]:
                    tool.update(reworked=tool["outcome"] == "passed", problem="verification_failed")
                tool.update(outcome="passed" if row["passed"] else "failed", source=row["source"],
                            proof_seq=row["seq"], checked_at=row["time"], criteria_id=row.get("criteria_id"))
        elif kind == "facts_invalidated":
            for key in row["variables"]:
                old = facts.pop(key, None)
                if old is not None and old["outcome"] != "failed":
                    old.update(reworked=True, invalidated_at=row["seq"])
                    if old["source"] == "measurement_quality":
                        old.update(outcome="unknown")
    _link_instances(rows)


def _link_instances(rows):
    """A unique mask can earn credit for a later verified use of its exact reference."""
    sources = {}
    for row in rows:
        if row["kind"] != "tool" or not row["instance"] or not row["target_id"] or row["reworked"]:
            continue
        if row["canonical"] == "segment" and row["selected"] and row["frame"] and row["outcome"] == "unknown":
            sources[row["instance"], row["target_id"], row["frame"]] = row
        if (row["canonical"] == "find_object" and row["outcome"] == "passed"
                and row["frame"] and row["frame"] != row["source_frame"]):
            origin = sources.pop((row["instance"], row["target_id"], row["source_frame"]), None)
            if origin:
                origin.update(outcome="passed", source="verified_localization",
                              checked_at=row["checked_at"], proof_seq=row["proof_seq"])
