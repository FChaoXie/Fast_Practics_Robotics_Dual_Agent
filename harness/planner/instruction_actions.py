"""Match one-time requests to recorded physical actions, separately from their outcomes."""
from __future__ import annotations

import re

from harness.operator.gripper_scope import normalize

_PATH = re.compile(r"^v(\d+)/(?:probe-)?\d+(?=\.|$)")
_MOTION = {"move_l", "move_j"}
_PAIR = re.compile(r"\b(?:verify|confirm|check|observe)\b.*(?:moves? (?:together )?with|co[- ]motion|follows? the gripper)"
                   r"|(?:核验|检查|验证|确认).*(?:随动|共同运动|一起移动|同步运动)")
_RESTRICTION = re.compile(r"\b(?:never|not|no|without|avoid|until|unless|always|stop|must not)\b|[?？]|不要|禁止|不得|严禁|一直")
_GRASP = re.compile(r"^(?:after initial localization,?\s*)?(?:please )?(?:(?:first|now) )?(?:(?:attempt|try) to )?"
                    r"(?:grasp|pick up|perform (?:a |one )?trial grasp|(?:execute |use )?probe_grasp)\b"
                    r"|^(?:请)?(?:先|尝试|执行|进行|一次)*(?:抓取|试抓)")


def request(text):
    """Classify positive actions only. Never retire a prohibition with a receipt."""
    line = normalize(text)
    if (_RESTRICTION.search(line) or line.startswith(("{", "["))
            or re.fullmatch(r"(?:use |使用\s*)probe_(?:grasp|lift)", line)):
        return
    if (re.search(r"\b(?:perform|schedule|execute|attempt|allow|use)\b.*\b(?:probe_lift|test lift|trial lift)\b", line)
            or re.search(r"(?:^|就|则|后|，)(?:请|再|执行|进行|尝试|一次|单次|受控的?)*(?:试抬|试提|probe_lift)", line)):
        return "trial"
    if (re.search(r"\bproceed with (?:the )?transport lift\b|\braise (?:the )?\w+ arm\b.*\btransport", line)
            or re.search(r"^(?:请|先|进行|执行|一次)*(?:搬运抬升|运输抬升)", line)):
        return "transport"
    if _GRASP.search(line):
        return "grasp_request"
    if _PAIR.search(line):
        return "co_motion"


def _arm(job, row, text):
    roles = job.get("execution_profile", {}).get("roles", {})
    bound = row.get("gripper_binding", {}).get("arm")
    named = re.search(r"\b([\w-]+) (?:arm|gripper)\b", text, re.I)
    if named and named[1].lower() not in ("the", "current", "robot", "robotic", "a"):
        name = named[1].lower()
        return roles.get(name, name)
    for zh, key in (("左臂", "left"), ("右臂", "right"), ("后臂", "rear"), ("操作臂", "operator"), ("观察臂", "observer")):
        if zh in text:
            return roles.get(key, key)
    return bound or roles.get("operator")


def _close(row, arm):
    bound = row.get("gripper_binding", {})
    if bound.get("arm") == arm and bound.get("close_id"):
        return bound["close_id"]
    return row.get("issued", {}).get("grasps", {}).get(arm)


def _object_matches(text, target):
    """A positive grasp may name an object followed by an unfinished placement."""
    if isinstance(target, dict):
        target = target.get("target") or target.get("target_id")
    if not isinstance(target, str):
        return False
    noun = re.split(r"\b(?:and|then|with|using)\b|然后|并|再|，", normalize(text))[0]
    noun = _GRASP.sub("", noun).strip()
    noun = re.sub(r"^(?:the|this|a|an) ", "", noun).strip()
    if noun in ("", "it", "object", "part", "target", "目标", "物体"):
        return True
    from harness.planner.advice import target_key
    return target_key(noun) == target_key(target)


def _remainder(text):
    # Split a positive command at its outcome or next operation. Keep all
    # unknown conditions verbatim, including independent restrictions.
    # Conjunctions in the precondition or stated purpose precede the
    # action. Only project a suffix containing a separate request.
    start = re.search(r"\b(?:test lift|trial lift|probe_lift|transport lift)\b|试抬|试提", text, re.I)
    if start:
        text = text[start.end():]
    tail = re.search(r"\s+(?:and(?: then)?|then)\s+(.+)|(?:然后|并且|并|，再)(.+)", text, re.I)
    if tail:
        part = next(group.strip() for group in tail.groups() if group)
        if part.casefold().startswith("the original target instance"):
            return None
        if part.casefold().startswith("improve visibility of ") and "to obtain" in text.lower():
            return None
        return part[0].upper() + part[1:]
    return None


def index(job, actions):
    """Use physical receipt order, including auto-probes and nested skills."""
    paths = job.get("paths", {})
    steps = {paths.get(str(i), f"v{job.get('version', 0)}/{i}"): step
             for i, step in enumerate(job.get("steps", ()))}
    result, jaws = [], {}
    for n, action in enumerate(actions):
        path = action["path"]
        match = _PATH.match(path)
        if action["state"] == "NOT_SENT":
            continue
        intent = action["intent"]
        arm, op = intent.get("device"), intent.get("operation")
        if op == "set_gripper_width":
            jaws[arm] = action["id"]
        if not match or action["state"] != "COMPLETED":
            continue
        step = steps.get(match[0], {})
        tags = " ".join(str(step.get(k, "")) for k in ("step_id", "as")).lower()
        if op in _MOTION and (".lift." in path or step.get("tool") == "probe_lift"):
            kind = "trial"
        elif (op in _MOTION and path == match[0] and step.get("tool") == op
              and "transport" in tags and "lift" in tags):
            kind = "transport"
        elif op == "set_gripper_width" and ".close." in path:
            kind = "grasp_request"
        else:
            continue
        result.append(dict(kind=kind, device=arm, version=int(match[1]), index=n,
                           close_id=jaws.get(arm), receipt_id=action["id"]))
    return result


def _pair(job, event):
    witness = job.get("process_witnesses", {}).get("@lift_" + event["receipt_id"], {})
    return (witness.get("type") == "lift_pair" and witness.get("arm") == event["device"]
            and witness.get("action_id") == event["receipt_id"])


def evaluate(job, row, text, events):
    kind = request(text)
    if not kind:
        return
    arm = _arm(job, row, text)
    scope = "trial" if kind == "co_motion" else kind
    after = row.get("issued", {}).get("action_count")
    candidates = [a for a in events if a["kind"] == scope and (not arm or arm == a["device"])]
    if len({a["device"] for a in candidates}) > 1:
        return dict(scope=kind, status="uncertain")
    for event in candidates:
        device = event["device"]
        close = _close(row, device)
        if close and close != event["close_id"]:
            continue
        prior = (event["index"] < after if after is not None else event["version"] <= row.get("version", 0))
        if prior and not (close and scope in ("trial", "grasp_request")):
            continue
        if scope == "grasp_request":
            baseline = job.get("grasp_baselines", {}).get(device, {})
            held = job.get("holding_decisions", {}).get(device, {})
            if not (baseline.get("action_id") == event["receipt_id"] and not baseline.get("invalid_gaps")
                    and baseline.get("recheck") != "invalid" and _object_matches(text, baseline.get("target"))
                    and ((held.get("accepted") and held.get("status") not in ("revoked", "observation_invalidated")
                          and held.get("close_id") == event["receipt_id"] and held.get("target") == baseline.get("target"))
                         or baseline.get("lift") and baseline.get("candidate"))):
                continue
        evidence = {k: event[k] for k in ("kind", "device", "receipt_id", "close_id")}
        tail = _remainder(text)
        if kind == "co_motion" or (kind == "trial" and _PAIR.search(normalize(text))):
            if not _pair(job, event):
                # Keep the outstanding result distinct from the completed
                # command. The planner must never issue a second lift for it.
                evidence["gaps"] = ["missing_visual_co_motion"]
                msg = "Visual co-motion remains unverified for the completed lift. Review recorded evidence only."
                if "before " in text.lower():
                    msg = text if kind == "co_motion" else tail or msg
                return dict(scope="co_motion", status="uncertain", receipt=evidence, remaining=msg)
            evidence["kind"] = "measured_co_motion"
            tail = None
        return dict(scope=kind, status="completed", receipt=evidence, remaining=tail)
    return dict(scope=kind, status="pending" if kind in ("transport", "co_motion") and not candidates else "active")
