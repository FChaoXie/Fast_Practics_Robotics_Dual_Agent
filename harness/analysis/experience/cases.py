"""Reconstruct one evidence chain per handoff. Never award a vote to its child calls."""
from __future__ import annotations

from collections import defaultdict

from ..accounting import timing
from .motion import single_pose_ik


def _same(rows, *fields):
    return all(all(r.get(k) == rows[0].get(k) for r in rows[1:]) for k in fields)


def _chain(handoff, tools, failures, requests):
    # Even on older journals the producer, requested camera, exposure and
    # parent operation must be unique. Time proximity cannot identify a source.
    if (not handoff["binding"] or not handoff["target_id"] or not handoff["arm"]
            or not handoff["frame_id"] or handoff["feature"] != "center"
            or handoff["requested_feature"] not in ("center", "location")):
        return
    frame = [r for r in tools if r["frame"] == handoff["frame_id"]
             and _same([r, handoff], "target_id", "arm", "camera", "run_epoch")]
    outputs = [r for r in frame if r["point"] and r["consistent"] and r["nested"]]
    captures = [r for r in frame if r["canonical"] == "capture_keyframe" and r["stationary"]]
    if len(outputs) != 1 or len(captures) != 1:
        return
    producer, capture = outputs[0], captures[0]
    return _parent(producer, capture, tools, failures, requests, handoff["requested_feature"],
                   handoff["parent_path"], handoff["incident_id"])


def _parent(producer, capture, tools, failures, requests, feature, parent_path=None, incident_id=None):
    path = producer["operation"] or producer["path"].split(".")[0]
    if (not path or not producer["instance"] or not producer["calibration"]
            or producer["report_only"] or not producer["stationary"]
            or capture["seq"] >= producer["seq"] or capture["problem"] or capture["reworked"]
            or not _same([capture, producer], "epoch", "calibration", "operation", "phase")
            or not capture["path"].startswith(path + ".") or not producer["path"].startswith(path + ".")
            or parent_path not in (None, path)):
        return
    parents = [f for f in failures if f["path"] == path and f["target_id"] == producer["target_id"]
               and f["feature"] == feature and f["seq"] < capture["seq"]
               and incident_id in (None, f["incident_id"])]
    if not parents or len({(f["incident_id"], f["error"]) for f in parents}) != 1:
        return
    fault = parents[-1]
    origins = [r for r in tools if r["path"] == path and r["seq"] < fault["seq"]]
    if not origins:
        return
    origin = origins[-1]
    if (origin["problem"] != fault["error"] or not origin["frame"] or origin["frame"] == producer["frame"]
            or not origin["camera"] or origin["camera"] == producer["camera"]
            or origin["canonical"] != producer["canonical"]
            or fault["instance"] not in (None, producer["instance"])
            or not _same([origin, producer], "target_id", "instance", "arm", "epoch", "calibration", "phase",
                         "criteria", "criteria_version", "stage", "effect", "variant", "version", "run_epoch")):
        return
    views = [v for v in requests if fault["seq"] < v["seq"] < capture["seq"]
             and v["source_camera"] == origin["camera"] and v["reason"] == fault["error"]
             and v["parent_path"] in (None, path) and v["incident_id"] in (None, fault["incident_id"])
             and v["feature"] == fault["feature"] and _same([v, producer], "arm", "camera", "target_id", "run_epoch")]
    if len(views) == 1:
        return origin, fault, views[0], capture, producer


def _cost(rows, start, end):
    span = [r for r in rows if start["seq"] <= r["seq"] <= end["seq"]]
    requests = sum(r["kind"] == "reasoning_request" for r in span)
    tokens = [r["usage"].get("total_tokens") for r in span if r["kind"] == "reasoning_result"]
    ms = None
    if start["time"] is not None and end["time"] is not None:
        ms = round(1000 * (end["time"] - start["time"]), 3)
    waits = timing(span, end)
    return dict(requests=requests, elapsed_ms=ms, tools=sum(r["kind"] == "tool" for r in span),
                human_wait_ms=waits.get("human_ms"),
                interventions=sum(r["kind"] == "advice" and r["matched"] for r in span),
                tokens=sum(tokens) if len(tokens) == requests and None not in tokens else None)


def _case(chain, handoff_seq):
    origin, fault, view, capture, producer = chain
    case = dict(kind="alternate_view", grade="unknown", feature="center", field="point_base_m" if handoff_seq else None,
                seq=producer["seq"], path=producer["path"], parent_path=fault["path"],
                incident_id=fault["incident_id"], failure_seq=fault["seq"], origin_seq=origin["seq"],
                request_seq=view["seq"], capture_seq=capture["seq"], capture_version=capture["version"],
                handoff_seq=handoff_seq, consumer_seq=None, error=fault["error"],
                reworked=producer["reworked"] or producer["outcome"] == "failed",
                proof_seq=producer["proof_seq"], outcome=producer["outcome"],
                criteria_id=producer.get("criteria_id"))
    for k in ("stage", "effect", "canonical", "version", "variant", "criteria", "criteria_version",
              "phase", "target_id", "instance", "writes", "observation", "output", "side_effects"):
        case[k] = producer[k]
    return case


def extract(rows):
    tools, failures, views, cases, previews = [], [], [], [], []
    pending, seen = {}, set()
    stale = defaultdict(list)
    for row in rows:
        kind = row["kind"]
        if kind == "failure":
            failures.append(row)
        elif kind == "view_requested":
            views.append(row)
        elif kind == "observation_handoff":
            key = row["binding"]
            if key in seen:
                if key in pending:
                    pending[key][0]["reworked"] = True
                continue
            seen.add(key)
            chain = _chain(row, tools, failures, views)
            if not chain:
                continue
            origin, _, _, _, producer = chain
            case = _case(chain, row["seq"])
            if any(c["seq"] == producer["seq"] for c in cases):
                for c in cases:
                    if c["seq"] == producer["seq"]:
                        c["reworked"] = True
                continue
            cases.append(case)
            pending[key] = case, producer, origin
        elif kind == "facts_invalidated":
            for key in row["variables"]:
                if key in pending:
                    pending[key][0].update(reworked=True, revoked_seq=row["seq"])
        elif kind == "tool":
            tools.append(row)
            if row["preview"]:
                previews.append(dict(row["preview"], seq=row["seq"], tool=row["canonical"], version=row["version"],
                                     phase=row["phase"], stage=row["stage"], feature=row["feature"],
                                     risk=single_pose_ik(row["preview"])))
            if row["problem"] == "stale_frame" and row["frame"]:
                stale[row["target_id"], row["instance"], row["feature"], row["frame"]].append(row["seq"])
            for arg, key in row["bindings"].items():
                if key not in pending:
                    continue
                case, producer, origin = pending[key]
                if (case["consumer_seq"] or row["problem"] or row["reworked"]
                        or row["target_id"] != case["target_id"]
                        or row["run_epoch"] != producer["run_epoch"] or row["feature"] not in ("center", "location")
                        or row["read_points"].get(arg) != producer["point"]):
                    continue
                case.update(consumer_seq=row["seq"], **_cost(rows, origin, row))
            if row["publish"] in pending:
                pending.pop(row["publish"])
    # A failed alternate view normally produces no handoff at all. Keep it
    # as counterevidence only when its parent and capture can also be proven.
    linked = {c["seq"] for c in cases}
    for row in tools:
        if (not views or not row["nested"] or row["canonical"] != "find_object"
                or row["seq"] in linked or row["outcome"] != "failed" or not row["frame"]):
            continue
        captures = [c for c in tools if c["canonical"] == "capture_keyframe"
                    and _same([c, row], "frame", "camera", "arm", "target_id", "run_epoch")]
        if len(captures) != 1:
            continue
        for feature in ("center", "location"):
            chain = _parent(row, captures[0], tools, failures, views, feature)
            if chain:
                cases.append(_case(chain, None))
                break
    for case in cases:
        if case["consumer_seq"] and not case["reworked"] and not case["interventions"]:
            case["grade"] = "passed" if case["outcome"] == "passed" else "used"
    return dict(cases=cases, motion_previews=previews,
                stale_inputs=[dict(error="stale_frame", seqs=seqs) for seqs in stale.values()])
