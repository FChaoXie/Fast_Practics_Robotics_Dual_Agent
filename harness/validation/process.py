"""Historical task witnesses. These records never become executable facts or current observations."""
from __future__ import annotations

from copy import deepcopy
import json
import math
import re

from harness.validation.verification import measured_hold


_FIRST = re.compile(r"\bfirst\b.{0,40}\b(?:image|view|capture|observation|frame|photo)\b|"
                    r"\b(?:image|capture|frame)\b.{0,30}\bfirst\b|首次观测|首帧", re.I)
_PAIR = re.compile(r"\bco[- ]?motion\b|\bmove[sd]? together\b|\bmoves? with the gripper\b|共同运动|同步抬升", re.I)
_INSTALLED = re.compile(r"\b(?:latche?s?|seated|locked|engaged|assembled state)\b|锁紧|就位", re.I)
_POSE = re.compile(r"\b(?:position|alignment|orientation|pose)\b|位置|姿态|对齐", re.I)
REQUIRES = {
    "goal": "current goal evidence and all checks",
    "first_observation": "first valid exposure with matching camera and roles",
    "lift_pair": "same-target measured pre/post lift and completed receipt",
    "identification": "targeted observation",
    "pose": "current measured geometry",
    "state": "current state observation",
    "observation": "current observation",
    "final_pose": "current object pose at destination",
    "assembled": "current observed seating and locks",
}


def category(job, index, text):
    """Keep the mandatory criteria exact even if a task supplies additional semantic checks."""
    if not index:
        return "goal"
    assembly = job.get("assembly_criteria", ())
    if text in assembly and len(assembly) == 3:
        return ("identification", "final_pose", "assembled")[assembly.index(text)]
    if _FIRST.search(text):
        return "first_observation"
    if _PAIR.search(text):
        return "lift_pair"
    if _INSTALLED.search(text):
        return "state"
    if re.search(r"\bidentif(?:y|ies|ied|ication)\b|识别", text, re.I):
        return "identification"
    if _POSE.search(text):
        return "pose"
    return "observation"


def _first_capture(event):
    name = event.get("canonical") or event.get("name")
    if event.get("kind") != "tool" or name not in ("capture", "capture_keyframe") or event.get("error"):
        return
    value = event.get("output")
    if (isinstance(value, dict) and not value.get("gaps") and not value.get("stale")
            and value.get("camera") and value.get("frame_id")):
        return {k: value[k] for k in ("camera", "frame_id", "last_action_id", "calibration_version") if k in value}


def _paired_lift(event, completed, revision):
    before, after = event.get("previous_frame_id"), event.get("frame_id")
    motion = completed.get(event.get("action_id"), {})
    rise = event.get("lift_m")
    if (not before or not after or before == after or not measured_hold(event)
            or not event.get("observation_id") or type(rise) not in (int, float)
            or not math.isfinite(rise) or rise <= 0 or not event.get("target")
            or motion.get("operation") not in ("move_j", "move_l") or motion.get("device") != event.get("arm")
            or event.get("calibration_version") != revision):
        return
    return {k: event[k] for k in ("previous_frame_id", "frame_id", "arm", "camera", "action_id",
                                  "calibration_version", "lift_m", "target", "observation_id",
                                  "holding_source") if k in event}


def collect(session, job, actions):
    """Incremental, checkpointed scan also supports jobs created before process indexing existed."""
    completed = {row["id"]: row["intent"] for row in actions if row["state"] == "COMPLETED"}
    witnesses = job.setdefault("process_witnesses", {})
    db = session.log.db
    # The bound is taken first so a concurrent event cannot be skipped at the next refresh.
    last = db.execute("SELECT MAX(seq) FROM events WHERE job=?", (job["id"],)).fetchone()[0] or 0
    start = job.get("process_through", 0)
    if start < last:
        rows = db.execute("""SELECT seq,event FROM events WHERE job=? AND seq>? AND seq<=? AND
            (json_extract(event, '$.kind')='manipulation_evidence' OR
             (? AND json_extract(event, '$.kind')='tool' AND
              coalesce(json_extract(event, '$.canonical'),json_extract(event, '$.name'))
              IN ('capture','capture_keyframe')))
            ORDER BY seq""", (job["id"], start, last, "@first_observation" not in witnesses))
        for seq, raw in rows:
            event = json.loads(raw)
            if event["kind"] == "manipulation_evidence":
                pair = _paired_lift(event, completed, session.cell.revision)
                if pair:
                    witnesses.setdefault("@lift_" + event["action_id"], dict(type="lift_pair", seq=seq, **pair))
            elif "@first_observation" not in witnesses:
                first = _first_capture(event)
                if first:
                    witnesses["@first_observation"] = dict(type="first_observation", seq=seq, **first)
        job["process_through"] = last
    # The active closure is a prerequisite, not an independent witness of a lift.
    effects = job.setdefault("observed_effects", {})
    for arm, baseline in job.get("grasp_baselines", {}).items():
        effects.pop(arm + "_test_lift", None)
        effects.pop(arm + "_transport_motion", None)
        decision = job.get("holding_decisions", {}).get(arm, {})
        if not decision:
            # A directly measured lift needs no operator decision.
            proof = job.get("manipulation", {}).get(baseline.get("lift_path"), {}).get("lift", {})
            witness = witnesses.get("@lift_" + str(proof.get("action_id")), {})
            if not witness or witness.get("arm") != arm or witness.get("target") != baseline.get("target"):
                continue
            decision = dict(witness, physical_proof=True, close_id=baseline.get("action_id"))
        if (not (decision.get("accepted") or decision.get("physical_proof"))
                or decision.get("status") in ("revoked", "observation_invalidated")
                or baseline.get("invalid_gaps") or baseline.get("recheck") == "invalid"
                or not decision.get("close_id") or decision["close_id"] != baseline.get("action_id")
                or decision.get("target") != baseline.get("target")):
            continue
        index = next((i for i, a in enumerate(actions) if a["id"] == decision.get("action_id")
                      and a["state"] == "COMPLETED" and a["intent"]["device"] == arm), None)
        if index is None:
            continue
        later = [a for a in actions[index+1:] if a["state"] != "NOT_SENT" and a["intent"]["device"] == arm]
        if any(a["intent"]["operation"] == "set_gripper_width" for a in later):
            continue
        if decision.get("phase", "lift") != "close" and actions[index]["intent"]["operation"] in ("move_l", "move_j"):
            effects[arm + "_test_lift"] = "completed"
            if any(a["state"] == "COMPLETED" and a["intent"]["operation"] in ("move_l", "move_j") for a in later):
                effects[arm + "_transport_motion"] = "completed"
    return deepcopy(witnesses)


def matches(job, text, kind, witness):
    """Require the correct process type and actor. Semantic coverage is still decided by R."""
    if witness.get("type") != kind:
        return False
    roles = job.get("execution_profile", {}).get("roles", {})
    if kind == "first_observation":
        named = [camera for camera in job.get("camera_ids", ())
                 if re.search(r"(?<!\w)" + re.escape(camera) + r"(?!\w)", text, re.I)]
        if len(named) == 1 and named[0] != witness["camera"]:
            return False
        for role in ("operator", "observer"):
            actor = re.search(r"\b(\w+) arm is used as the (?:manipulation )?" + role + r"\b", text, re.I)
            if actor and actor[1].casefold() != str(roles.get(role, "")).casefold():
                return False
        return True
    if kind == "lift_pair":
        actor = witness.get("arm")
        if roles.get("operator") and roles["operator"] != actor:
            return False
        # A verified opening retires the live grasp. Its historical lift still
        # constrains which target and action may witness this process step.
        active = (job.get("grasp_baselines", {}).get(actor)
                  or job.get("released_grasps", {}).get(actor) or {})
        if active.get("target") and witness.get("target") != active["target"]:
            return False
        decision = job.get("holding_decisions", {}).get(actor) or {}
        if (decision.get("accepted") and decision.get("phase", "lift") == "lift"
                and decision.get("action_id") != witness.get("action_id")):
            return False
        current_lift = job.get("manipulation", {}).get(active.get("lift_path"), {}).get("lift", {})
        return not current_lift or current_lift.get("action_id") == witness.get("action_id")
    return False
