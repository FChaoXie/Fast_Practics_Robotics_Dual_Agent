"""Evaluate explicit operator choices independently of planner and critic output."""
from __future__ import annotations

import json
import re

from harness.registry.tool_contracts import CANONICAL, variant as input_variant


_MAPS = ("required_tools", "required_methods", "required_targets")
_MODES = {"default", "text", "box_xyxy", "instance_ref"}
# Only complete, unqualified imperatives are binding. Never infer a ban from a
# question, a conditional, a tool result or a passage quoted by the planner.
_USE = re.compile(
    r"(?:please\s+|请)?(?P<verb>do not use\s+|don't use\s+|never use\s+|disable\s+|use\s+|"
    r"禁止使用|不要使用|使用)(?:tool\s+|工具)?\s*`?(?P<name>[a-z_]\w*)`?"
    r"(?:\s+(?:with|using)\s+(?P<mode>box prompts?|box_xyxy|text|instance_ref))?"
    r"(?:\s+for effect\s+(?P<effect>[a-z_]\w*))?[.!。！]?", re.I)


def validate_policy(policy):
    """A policy can constrain tool selection only, never set arguments or authorize a write."""
    if not isinstance(policy, dict) or not policy or policy.keys() - {*_MAPS, "disabled_tools"}:
        raise ValueError("Specify required_tools, required_methods, required_targets or disabled_tools.")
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
    # A task goal consisting entirely of a tool directive is itself human input.
    goal = task.get("goal", "")
    if isinstance(goal, str) and _USE.fullmatch(goal.strip()):
        selection = _advice(catalog, job, goal)
        if selection:
            changes.append(selection)
    if explicit is not None:
        validate_policy(explicit)
        changes.append(explicit)
    uncertain = False
    for entry in job.get("human_advice", ()):
        if entry.get("status") == "superseded":
            continue
        change = _advice(catalog, job, entry.get("text", ""))
        if change:
            changes.append(change)
        else:
            # Free prose remains an instruction for R. C cannot safely infer
            # which parts of an unfamiliar correction restrict this decision.
            uncertain = True
    if not changes:
        return {}, uncertain
    bans = set()
    choices = {key: {} for key in _MAPS}
    for change in changes:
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
    return {k: v for k, v in dict(choices, disabled_tools=sorted(bans)).items() if v}, uncertain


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


def conflict(catalog, job, name, *, args=None, target_id=None, variant=None, candidate=False, planning=False,
             path=None, selected=False):
    """Return the reason a proposed or actual operation conflicts with an operator rule."""
    if name == "stop_motion":
        return
    policy, uncertain = _resolve(catalog, job)
    if candidate and uncertain:
        return "operator_guidance_unresolved"
    if not policy:
        return
    canonical = _canonical(catalog, job, name)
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
    if not selected and canonical in policy.get("disabled_tools", ()):
        return f"operator_policy: {canonical} is disabled"
    spec = catalog.specs.get(canonical) or catalog.specs.get(name)
    if not spec:
        return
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
                reason = conflict(catalog, job, child, target_id=target_id)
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
            changed = store.invalidate(key)
            store.session.log.event(job["id"], "facts_invalidated", variable=key,
                                    reason="operator_policy", affected=sorted(changed))
