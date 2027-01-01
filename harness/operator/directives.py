"""Evaluate explicit operator choices independently of planner and critic output."""
from __future__ import annotations

import json
import re

from harness.operator import gripper_scope, motion_scope
from harness.planner.advice import active_advice, clauses
from harness.planner import instruction_budget
from harness.validation import acceptance

from harness.registry.tool_contracts import CANONICAL, variant as input_variant


_MAPS = ("required_tools", "required_methods", "required_targets")
_CAMERAS = ("allowed_cameras", "disabled_cameras")
_CAMERA_RULE = re.compile(
    r"(?:please\s+)?(?P<rule>use only|only use|do not use|never use|disable)\s+"
    r"(?:the\s+)?(?:camera\s+)?(?P<camera>[\w.-]+?)(?:\s+camera)?[.!]?", re.I)
_MODES = {"default", "text", "box_xyxy", "instance_ref"}
_TRIAL = r"(?:probe_grasp(?:\s*试抓)?|试抓|probe_lift(?:\s*试抬)?|试抬)"
_TRIAL_PREFERENCE = re.compile(
    rf"{_TRIAL}(?:\s*(?:和|、|与)\s*{_TRIAL})?\s*我?并?没有(?:设置)?(?:人工)?(?:明确)?禁止"
    r"(?:[，,]\s*我(?:是)?鼓励尝试的?)?"
    r"|(?:我)?(?:是)?鼓励尝试的?"
    r"|(?:i )?(?:encourage|allow) (?:new )?(?:probe_grasp and probe_lift|trial grasps and test lifts)")
# Only complete, unqualified imperatives are binding. Never infer a ban from a
# question, a conditional, a tool result or a passage quoted by the planner.
_USE = re.compile(
    r"(?:please\s+|请)?(?P<verb>do not use\s+|don't use\s+|never use\s+|disable\s+|use\s+|"
    r"禁止使用|不要使用|使用)(?:tool\s+|工具)?\s*`?(?P<name>[a-z_]\w*)`?"
    r"(?:\s+(?:with|using)\s+(?P<mode>box prompts?|box_xyxy|text|instance_ref))?"
    r"(?:\s+for effect\s+(?P<effect>[a-z_]\w*))?[.!。！]?", re.I)


def validate_policy(policy):
    """A policy can constrain tool selection only, never set arguments or authorize a write."""
    if not isinstance(policy, dict) or not policy or policy.keys() - {*_MAPS, *_CAMERAS, "disabled_tools"}:
        raise ValueError("Specify tool, method, target or camera restrictions.")
    for key in _CAMERAS:
        names = policy.get(key, [])
        if not isinstance(names, list) or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError(f"{key} must be an array of camera names.")
    if set(policy.get("allowed_cameras", ())).intersection(policy.get("disabled_cameras", ())):
        raise ValueError("A camera cannot be both allowed and disabled.")
    banned = policy.get("disabled_tools", [])
    if not isinstance(banned, list) or any(not isinstance(k, str) or not k.isidentifier() for k in banned):
        raise ValueError("disabled_tools must be an array of tool names.")
    for field in _MAPS:
        items = policy.get(field, {})
        if not isinstance(items, dict):
            raise ValueError(f"{field} must be an object.")
        for key, value in items.items():
            if not isinstance(key, str) or not key.strip() or (
                    value is not None and (not isinstance(value, str) or not value.strip())):
                raise ValueError(f"Specify names or null in {field}.")
            if field == "required_methods" and value is not None and value not in _MODES:
                raise ValueError(f"Unknown input method {value}.")
            if field == "required_tools" and value is not None and not value.isidentifier():
                raise ValueError("Specify a tool name for each effect.")
    denied = {CANONICAL.get(name, name) for name in banned}
    chosen = {CANONICAL.get(name, name) for name in policy.get("required_tools", {}).values()}
    if "stop_motion" in denied or denied.intersection(chosen):
        raise ValueError("A required tool or stop_motion cannot be disabled.")


def _canonical(catalog, job, name):
    resolved = job.get("tool_aliases", {}).get(name, name)
    spec = catalog.specs.get(resolved)
    return (spec.canonical or resolved) if spec else resolved


def _advice(catalog, job, text):
    text = text.strip()
    camera = _CAMERA_RULE.fullmatch(text)
    if camera and camera["camera"] in job.get("camera_ids", ()):
        if "only" in camera["rule"].lower():
            return {"allowed_cameras": [camera["camera"]]}
        return {"ban_camera": camera["camera"]}
    if text.startswith("{"):
        try:
            data = json.loads(text)
            if isinstance(data, dict) and set(data) == {"tool_policy"}:
                validate_policy(data["tool_policy"])
                return data["tool_policy"]
        except (ValueError, RecursionError):
            pass
        return
    match = _USE.fullmatch(text)
    if not match:
        return
    name = _canonical(catalog, job, match["name"])
    if match["verb"].strip().casefold() not in ("use", "使用"):
        if not match["mode"] and not match["effect"] and name != "stop_motion":
            return {"ban": name}
        return
    effect = match["effect"]
    if not effect:
        if name not in catalog.specs:
            return
        effect = catalog.specs[name].effect
    result = {"required_tools": {effect: name}}
    if match["mode"]:
        mode = match["mode"].casefold()
        result["required_methods"] = {name: "box_xyxy" if mode.startswith("box") else mode}
    return result


def _resolve(catalog, job):
    task = job.get("task", {})
    explicit = task.get("constraints", {}).get("tool_policy")
    changes = []
    cameras = {key: task["constraints"][key] for key in _CAMERAS if key in task.get("constraints", {})}
    if cameras:
        validate_policy(cameras)
        changes.append(cameras)
    goal = task.get("goal", "")
    if explicit is not None:
        validate_policy(explicit)
        changes.append(explicit)
    uncertain = []
    scopes = []
    restrictions = {}
    entries = active_advice(job)
    if isinstance(goal, str) and goal.strip():
        entries.insert(0, dict(text=goal, goal=True))
    for entry in entries:
        for sentence in clauses(entry.get("text", "")):
            change = _advice(catalog, job, sentence)
            if change:
                if entry.get("goal"):
                    changes.insert(0, change)
                else:
                    changes.append(change)
                continue
            # Never infer motion permission from prose. These exact imperatives
            # narrow scope, including inside mixed instructions and nested calls.
            plain = gripper_scope.normalize(sentence).strip("，,")
            if motion_scope.update(restrictions, plain, human=not entry.get("goal"),
                                   roles=job.get("execution_profile", {}).get("roles", {})):
                continue
            if not entry.get("goal") and instruction_budget.read_only(entry, sentence):
                restrictions["read_only_window"] = True
                continue
            if acceptance.directive(plain) is not None or _TRIAL_PREFERENCE.fullmatch(plain):
                # These are preferences, not permission to dispatch, override a
                # tool ban, or treat an accepted closure as a new trial.
                continue
            if re.fullmatch(r"(?:请)?(?:不要|禁止)使用\s*package_call\s*放大(?:图像|图片)[。！]?", plain):
                restrictions["no_package_zoom"] = True
            elif re.fullmatch(r"(?:请)?(?:不要|禁止)(?:执行\s*)?(?:试抬|probe_lift)[。！]?", plain):
                changes.append({"ban": "probe_lift"})
            elif re.fullmatch(r"(?:请)?(?:不要|禁止)(?:执行\s*)?(?:试抓|probe_grasp)[。！]?", plain):
                changes.append({"ban": "probe_grasp"})
            elif re.fullmatch(r"(?:please )?(?:do not|never) use package_call (?:for image magnification|to (?:magnify|zoom|enlarge) images)", plain):
                restrictions["no_package_zoom"] = True
            elif re.fullmatch(r"(?:please )?(?:allow|permit) package_call for image magnification", plain):
                restrictions.pop("no_package_zoom", None)
            elif kind := gripper_scope.classify(plain):
                if kind == "revoke":
                    scopes.clear()
                else:
                    scope = dict(gripper_scope.binding(job, entry), kind=kind)
                    if kind == "no_repeat":
                        scope["trials"] = gripper_scope.trials(plain)
                    if scope in scopes:
                        scopes.remove(scope)
                    scopes.append(scope)
            elif not entry.get("goal"):
                uncertain.append((entry.get("version", 0), plain))
    if scopes:
        restrictions["gripper_scopes"] = scopes
        if any(s["kind"] not in ("no_repeat", "planner") for s in scopes):
            restrictions["preserve_gripper"] = True
    if restrictions:
        changes.append({})
    if not changes:
        return {}, uncertain
    bans = set()
    allowed, disabled = None, set()
    choices = {key: {} for key in _MAPS}
    for change in changes:
        if "allowed_cameras" in change:
            allowed = change["allowed_cameras"]
            disabled.difference_update(allowed)
        if "disabled_cameras" in change:
            disabled = set(change["disabled_cameras"])
        if "ban_camera" in change:
            disabled.add(change["ban_camera"])
        if "disabled_tools" in change:
            bans = {_canonical(catalog, job, k) for k in change["disabled_tools"]}
        if "ban" in change:
            bans.add(change["ban"])
        # A newer ban revokes an older request for that same provider.
        for effect, name in list(choices["required_tools"].items()):
            if name in bans:
                del choices["required_tools"][effect]
        for field in _MAPS:
            for key, value in change.get(field, {}).items():
                if field == "required_methods":
                    key = _canonical(catalog, job, key)
                if value is None:
                    choices[field].pop(key, None)
                    continue
                if field == "required_tools":
                    value = _canonical(catalog, job, value)
                    # Aliases installed after a reply can reveal an ambiguity.
                    # Preserve both restrictions until a later explicit correction.
                    if "disabled_tools" not in change:
                        bans.discard(value)
                choices[field][key] = value
    policy = {k: v for k, v in dict(choices, disabled_tools=sorted(bans), disabled_cameras=sorted(disabled)).items() if v}
    if allowed is not None:
        policy["allowed_cameras"] = list(allowed)
    policy.update(restrictions)
    return policy, uncertain


def camera_conflict(policy, args, *, planning=False):
    """Check concrete sources, including a frame supplied instead of a camera argument."""
    if not any(key in policy for key in _CAMERAS):
        return
    cameras = [args.get("camera")]
    if isinstance(args.get("cameras"), (tuple, list)):
        cameras.extend(args["cameras"])
    for key in ("frame", "frame_a", "frame_b", "left", "right", "image", "measurement"):
        if isinstance(args.get(key), dict):
            cameras.append(args[key].get("camera"))
    for camera in cameras:
        if not isinstance(camera, str) or planning and camera.startswith("$"):
            continue
        if (camera in policy.get("disabled_cameras", ()) or
                "allowed_cameras" in policy and camera not in policy["allowed_cameras"]):
            return f"operator_policy: camera {camera} is not permitted"


def active_policy(catalog, job):
    """Only task inputs and version-matched journal replies can create a rule."""
    return _resolve(catalog, job)[0]


def _target_matches(job, target, target_id, args, planning):
    if target_id is not None and target_id != target:
        return False
    # A planner-supplied label cannot legitimize a different literal object.
    # Explicitly configured synonyms are allowed. Check dynamic values at E.
    values = [args[k] for k in ("target", "instance_ref") if args.get(k) is not None]
    if not values:
        return target_id == target
    aliases = job.get("search_vocabulary", {}).get("targets", {}).get(target, ())
    for value in values:
        labels = [value]
        if isinstance(value, dict):
            labels = [value[k] for k in ("target_id", "target") if k in value] or [value.get("instance_id")]
        for label in labels:
            if not isinstance(label, str):
                return False
            if planning and label.startswith("$"):
                continue
            if label != target and not (isinstance(aliases, list) and label in aliases):
                return False
    return True


def _unresolved(job, name, args, uncertain):
    """Keep unresolved restrictions on their affected action, device and stage."""
    stationary = name in ("capture_keyframe", "discover_regions", "find_object")
    if not stationary and name not in ("probe_view", "probe_alignment", "probe_grasp", "probe_lift"):
        # Includes Critic suggestions and unconstrained tool substitutions.
        return True
    roles = job.get("execution_profile", {}).get("roles", {})
    arm = args.get("arm") or roles.get("operator")
    arm = roles.get(arm, arm) if isinstance(arm, str) else None
    # Only the effective clauses remain here. An unrelated later receipt
    # cannot terminate a read-only allowance or an operator restriction.
    for _, text in uncertain:
        if text in ("keep all press restrictions", "stop before any insertion press"):
            # The four automatic probes and stationary reads cannot perform
            # insertion. The press condition remains in the active instructions.
            continue
        if re.search(r"[?？]|constraint|restriction|禁止|不许|不要|不得|仅限|只能|必须|"
                     r"\b(?:only use|use only|must|prohibit|forbid|without my|wait for me|strictly)\b", text):
            return True
        if re.fullmatch(r"(?:please )?(?:do not|don't) (?:move|move or reset) (?:the )?[\w-]+ arm", text):
            if stationary or arm and arm in roles.values() and f"{arm} arm" not in text:
                continue
            return True
        if not re.search(r"\b(?:do not|don't|never|avoid|halt|stop|freeze|read.only|refrain|no|"
                         r"wait until|pause|forbidden|disallow|disabled|limited to)\b"
                         r"|(?:keep|remain|stay).*(?:stationary|still|fixed|motionless)", text):
            continue
        if stationary and re.match(r"^(?:keep|remain|stay).*(?:stationary|still|motionless)$", text):
            continue
        # A safety reminder, restriction on separate grasp reviews, or request
        # to stop reprocessing old images cannot bar a fresh localization.
        if re.fullmatch(r"(?:please )?do not (?:reuse outdated observations or bypass any safety checks|"
                        r"reset, disable, or override either arm|repeatedly call verify_grasp|"
                        r"perform a separate check_holding or verify_grasp call|"
                        r"repeatedly use [\w-]+ for revalidation|perform an unprotected insertion press)"
                        r"|avoid repetitive analysis of unchanged images", text):
            continue
        return True
    return False


def conflict(catalog, job, name, *, args=None, target_id=None, variant=None, candidate=False, planning=False,
             path=None, selected=False, _jaw_parent=None):
    """Return the reason a proposed or actual operation conflicts with an operator rule."""
    if name == "stop_motion":
        return
    policy, uncertain = _resolve(catalog, job)
    if candidate and uncertain and _unresolved(job, name, args or {}, uncertain):
        return "operator_guidance_unresolved"
    if not policy:
        return
    if issue := camera_conflict(policy, args or {}, planning=planning):
        return issue
    canonical = _canonical(catalog, job, name)
    if issue := motion_scope.conflict(job, policy, canonical, args or {}):
        return issue
    scope = job.get("operator_scope", {})
    # A named, confirmed one-shot choice supersedes only the older choice of
    # provider at this cursor. Its target and method still have to match.
    if (path and scope.get("mode") == "once" and scope.get("version") == job.get("version")
            and scope.get("named_tool") and scope.get("path")):
        requested = scope["named_tool"]
        alias = catalog.specs.get(requested)
        delegated = (alias and alias.name != name and alias.canonical == name
                     and name in alias.dependencies and path == scope["path"] + ".1")
        selected = (scope["path"] == path or delegated) and _canonical(catalog, job, requested) == canonical
    if not selected and _jaw_parent != "place_object" and policy.get("gripper_scopes"):
        if issue := gripper_scope.conflict(job, policy["gripper_scopes"], canonical, args or {}, path,
                                           pregrasp_candidate=_jaw_parent in ("probe_grasp", "pick_object")):
            return issue
    if policy.get("no_package_zoom") and canonical == "package_call":
        function = str((args or {}).get("entrypoint", "")).rsplit(":", 1)[-1].casefold()
        if function in {"zoom", "resize", "rescale", "pyrup", "enlarge", "affine_transform", "warpaffine",
                        "warp", "upsample", "repeat"}:
            return "operator_policy: package image magnification is disabled, use inspect_image"
    if not selected and canonical in policy.get("disabled_tools", ()):
        return f"operator_policy: {canonical} is disabled"
    spec = catalog.specs.get(canonical) or catalog.specs.get(name)
    if not spec:
        return
    if policy.get("read_only_window") and canonical != "stop_motion" and catalog.describe(spec.name)["writes"]:
        return "operator_policy: the current tool allowance is restricted to observations"
    effect = spec.effect
    required = policy.get("required_tools", {}).get(effect)
    if not selected and required and canonical != required:
        issue = " (not registered)" if required not in catalog.specs else ""
        return f"operator_policy: {effect} requires {required}{issue}, cannot substitute {canonical}"
    target = policy.get("required_targets", {}).get(effect)
    args = args or {}
    if target and not _target_matches(job, target, target_id, args, planning):
        return f"operator_policy: {effect} requires target_id={target} and a matching target"
    method = policy.get("required_methods", {}).get(canonical)
    unresolved = planning and any(isinstance(args.get(k), str) and args[k].startswith("$")
                                  for k in ("target", "box_xyxy", "instance_ref"))
    if method and not unresolved and (variant or input_variant(canonical, args)) != method:
        return f"operator_policy: {canonical} requires {method} input"
    if candidate:
        # A suggested wrapper may not conceal a disabled or incompatible child.
        # E checks the actual children, as some dependencies are conditional.
        for child in catalog._closure(name):
            if child != name and _canonical(catalog, job, child) != canonical:
                # A built-in grasp or placement owns specific jaw operations.
                # The actual child is checked again at its own dispatch path.
                jaw = _canonical(catalog, job, child) == "set_gripper_width"
                same_arm = canonical in ("probe_grasp", "pick_object", "pick_and_place", "place_object")
                reason = conflict(catalog, job, child, target_id=target_id,
                                  args={"arm": args.get("arm")} if same_arm else None,
                                  _jaw_parent=canonical if jaw else None)
                if reason:
                    return reason


def invalidate_conflicts(store):
    """Withdraw superseded live interpretations and descendants only, preserving receipts."""
    job, catalog = store.job, store.session.catalog
    if not job.get("advice") or not active_policy(catalog, job):
        return
    for key, node in store.nodes.items():
        name = node["tool"]
        if node.get("status") != "valid" or name not in catalog.specs or store.session.resolve(name)["writes"]:
            continue
        step = job.get("sources", {}).get(key, {}).get("step", {})
        if conflict(catalog, job, name, args=step.get("args"), target_id=node.get("target_id"), planning=True):
            changed = store.invalidate_policy(key)
            store.session.log.event(job["id"], "facts_invalidated", variable=key,
                                    reason="operator_policy", affected=sorted(changed))
