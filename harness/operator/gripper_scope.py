"""Bind preservation and no-repeat instructions to one physical grasp."""
from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar


SEATED = "R may choose to release the current grasp after verified seating only. Keep all press restrictions."
TEMPORARY = {"preserve", "no_repeat", "until_seated", "seated_only", "planner", "release_stop"}
_pregrasp = ContextVar("fpma_pregrasp", default=None)


@contextmanager
def preparing(ctx, stage, arm, width_m):
    """Identify the built-in pick preparation or trial close, never a free jaw command."""
    token = _pregrasp.set((ctx.job["id"], f"{ctx.path}.{stage}.1", arm, width_m))
    try:
        yield
    finally:
        _pregrasp.reset(token)


def normalize(text):
    return " ".join(re.sub(r"\\?`", "", text.casefold()).split()).strip(".!。！;；")


def classify(text):
    """A request not to replay an action is distinct from disabling its tool."""
    line = normalize(text)
    if line == SEATED.split(".")[0].casefold() or line == "确认就位后由r决定是否松爪":
        return "seated_only"
    if re.fullmatch(r"(?:是否)?保持(?:或者|还是|或)松开夹爪由\s*r\s*(?:推理的动作)?决定|"
                    r"由\s*r\s*决定是否松(?:开夹)?爪|"
                    r"r (?:decides?|may decide) whether to (?:keep holding or )?release (?:the )?(?:gripper|current grasp)", line):
        return "planner"
    if re.fullmatch(r"(?:please )?stop before (?:any )?(?:insertion press or )?release", line):
        return "release_stop"
    if re.fullmatch(r"(?:please )?(?:do not|don't) (?:open|release)(?: the gripper)? until "
                    r"(?:after insertion|(?:verified |confirmed )?seating|the (?:part|object) is seated)|"
                    r"(?:请)?(?:插入完成|完成插入|确认就位|就位)前(?:不要|禁止|不得)(?:松开夹爪|松爪)", line):
        return "until_seated"
    if re.fullmatch(r"(?:please )?(?:allow gripper changes|revoke (?:the )?gripper restriction)|"
                    r"(?:请)?(?:解除夹爪限制|允许改变夹爪状态)", line):
        return "revoke"
    if re.search(r"\b(?:never (?:open|release|reopen)|stop before .*release|"
                 r"(?:do not|don't) (?:open|release|reopen).*(?:until|without|under any circumstances)|"
                 r"(?:keep|hold|preserve).*gripper.*(?:until (?:i|manual|human)|at all times))\b|"
                 r"(?:始终|全程|严禁|未经(?:人工|我)(?:确认|允许)).*(?:夹爪|松爪|松开)", line):
        return "lock"
    if re.match(r"^(?:please )?(?:do not|don't|never) ", line):
        if (re.search(r"\b(?:regrasp|repeat (?:the )?(?:grasp|test lift|lift|probe_lift|probe_grasp))\b", line)
                or "gripper" in line and re.search(r"\b(reopen|open|reclose|release)\b", line)):
            return "preserve" if "gripper" in line else "no_repeat"
    if re.match(r"^(?:please )?(?:(?:preserve|maintain|keep) (?:the )?(?:current |accepted )?"
                r"(?:[\w-]+ )?(?:gripper (?:state|position|closed)|grasp))\b|"
                r"^(?:请)?(?:保持(?:当前)?夹爪(?:状态|闭合|$)|不要(?:打开|松开|重新闭合)夹爪)", line):
        return "preserve"
    if re.match(r"^(?:请)?(?:不要|禁止)(?:重复|再次)(?:执行\s*)?(?:试抬|试抓|抓取|probe_lift|probe_grasp)", line):
        return "no_repeat"


def trials(text):
    """Limit an explicit no-repeat request to the trial(s) it actually names."""
    line = normalize(text)
    names = []
    if re.search(r"\b(?:regrasp|grasp|probe_grasp)\b|试抓|抓取", line):
        names.append("probe_grasp")
    if re.search(r"\b(?:lift|probe_lift)\b|试抬", line):
        names.append("probe_lift")
    return names


def binding(job, row, actions=()):
    """Snapshot once, including on migration of old journals. Never bind to a later close."""
    if "gripper_binding" in row:
        return row["gripper_binding"]
    roles = job.get("execution_profile", {}).get("roles", {})
    bases = job.get("grasp_baselines", {})
    held = job.get("holding_decisions", {})
    arms = set(bases) | set(held) | set(roles.values())
    previous = {}
    for action in actions:
        match = re.match(r"v(\d+)/(?:probe-)?\d+", action["path"])
        if not match or int(match[1]) > row.get("version", 0) or action["state"] != "COMPLETED":
            continue
        arm = action["intent"].get("device")
        if arm and action["intent"].get("operation") == "set_gripper_width":
            previous[arm] = dict(close_id=action["id"])
        elif arm and ".lift." in action["path"]:
            previous.setdefault(arm, {})["lift_path"] = action["path"].rsplit(".lift.", 1)[0]
    arms.update(previous)
    scoped = [part for part in re.split(r"[.!。！;；]", row["text"]) if classify(part)]
    if not scoped:
        scoped = [row["text"]]
    named = [a for a in arms if re.search(rf"\b{re.escape(a)} (?:arm|gripper)\b", " ".join(scoped), re.I)]
    active = set(bases) | set(held) or set(previous)
    arm = (named[0] if len(named) == 1 else next(iter(active)) if len(active) == 1
           else roles.get("operator") if not active else None)
    base, report = bases.get(arm, {}), held.get(arm, {})
    close = base.get("action_id") or report.get("close_id")
    result = dict(arm=arm, close_id=close, lift_path=base.get("lift_path"))
    result.update(previous.get(arm, {}))
    return result


def bind(job, row, parts, actions=()):
    if "gripper_binding" not in row and any(classify(part) in TEMPORARY | {"lock"} for part in parts):
        row["gripper_binding"] = binding(job, row, actions)


def first_close(job, arm, close_id):
    """An instruction received before pickup follows the first matching closure."""
    from harness.planner.advice import clauses, clause_state

    for row in job.get("human_advice", ()):
        bound = row.get("gripper_binding")
        if (not bound or bound.get("close_id") or bound.get("arm") != arm
                or row.get("status", "active") != "active"):
            continue
        if any(classify(p) in ("until_seated", "release_stop") for p in clauses(row["text"])):
            bound["close_id"] = close_id
            clause_state(job, row)


def complete(job, arm, close_id, release_action_id):
    """Called only after checked placement and measured opening. Keep the signed text."""
    from harness.planner.advice import clauses, clause_state
    if not close_id:
        return
    for row in job.get("human_advice", ()):
        bound = row.get("gripper_binding", {})
        if (bound.get("arm") != arm or bound.get("close_id") != close_id or
                row.get("status") in ("completed", "revoked", "superseded")):
            continue
        parts = clauses(row["text"])
        for i, text in enumerate(parts):
            kind = classify(text)
            if kind in TEMPORARY:
                evidence = dict(kind="verified_release", device=arm, close_id=close_id,
                                receipt_id=release_action_id)
                if kind == "release_stop" and "insertion press" in normalize(text):
                    evidence["remaining"] = "Stop before any insertion press."
                row.setdefault("closed_clauses", {})[str(i)] = evidence
        closed = row.get("closed_clauses", {})
        if len(closed) == len(parts) and not any(c.get("remaining") for c in closed.values()):
            row["status"] = "completed"
        clause_state(job, row)


def _rules(job, scopes, arm, *, pregrasp=False):
    """Resolve once for the selected arm and closure, in human instruction order."""
    roles = job.get("execution_profile", {}).get("roles", {})
    if isinstance(arm, str) and arm.startswith("$roles."):
        arm = roles.get(arm[7:], arm)
    arm = roles.get(arm, arm) if isinstance(arm, str) else roles.get("operator")
    for i, rule in enumerate(scopes):
        if arm and not arm.startswith("$") and rule["arm"] and rule["arm"] != arm:
            continue
        key = rule["arm"] or arm
        base = job.get("grasp_baselines", {}).get(key, {})
        current = base.get("action_id") or job.get("holding_decisions", {}).get(key, {}).get("close_id")
        kind = rule["kind"]
        if kind == "planner" or (kind != "lock" and rule["close_id"] and current and current != rule["close_id"]):
            continue
        # A stop before release applies once a grasp exists. Preserving the
        # current jaw state or banning the tool still applies before pickup.
        if pregrasp and not current and not rule["close_id"] and kind in ("until_seated", "release_stop"):
            continue
        if kind in ("lock", "release_stop"):
            # A stop can be delegated to R. A continuing manual lock needs
            # an explicit exception for verified seating or a revocation.
            allowed = {"seated_only", "planner"} if kind == "release_stop" else {"seated_only"}
            exception = current and current == rule["close_id"] and any(
                later["kind"] in allowed and later["arm"] == key and later["close_id"] == current
                for later in scopes[i + 1:])
            kind = "until_seated" if exception else "lock"
        yield kind, rule, current, base.get("lift_path") or rule.get("lift_path")


def _release_mode(rules):
    kinds = {kind for kind, *_ in rules}
    if "lock" in kinds:
        return "blocked_by_operator"
    if kinds.intersection(("seated_only", "until_seated")):
        return "verified_seating_only"
    if "preserve" in kinds:
        return "verified_placement"


def release_policy(job, policy, arm):
    """Project restrictions to R without granting a release or certifying seating."""
    if {"place_object", "set_gripper_width"}.intersection(policy.get("disabled_tools", ())):
        return "blocked_by_operator"
    rules = _rules(job, policy.get("gripper_scopes", ()), arm)
    return _release_mode(rules) or "verified_placement"


def conflict(job, scopes, name, args, path, *, pregrasp_candidate=False):
    if name not in ("set_gripper_width", "probe_lift", "probe_grasp", "pick_object", "pick_and_place", "place_object"):
        return
    from harness.runtime.physical_state import placement_release

    pregrasp = name == "set_gripper_width" and (pregrasp_candidate or _pregrasp.get() == (
        job.get("id"), path, args.get("arm"), args.get("width_m")))
    rules = _rules(job, scopes, args.get("arm"), pregrasp=pregrasp)
    if name in ("set_gripper_width", "place_object"):
        mode = _release_mode(rules)
        if mode == "blocked_by_operator":
            return "operator_policy: explicit release restriction"
        if mode == "verified_seating_only" and (
                name == "place_object" and not args.get("release_evidence")
                or name == "set_gripper_width" and not placement_release(job, path, seated_only=True)):
            return "operator_policy: only verified release in place is permitted for this grasp"
        if mode == "verified_placement" and name == "set_gripper_width" and not placement_release(job, path):
            return "operator_policy: preserve the current gripper state until verified placement"
        return

    trial = "probe_lift" if name == "probe_lift" else "probe_grasp"
    for kind, rule, current, lifted in rules:
        if kind == "lock" or kind == "no_repeat" and trial not in rule["trials"]:
            continue
        if trial == "probe_lift" and lifted and path != lifted:
            return "operator_policy: the trial lift for this closure was already executed"
        if trial == "probe_grasp" and (current or lifted):
            return "operator_policy: do not repeat the existing grasp"
