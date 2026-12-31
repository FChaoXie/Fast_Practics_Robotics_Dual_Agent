"""Select hints for an existing R request without modifying planner capabilities or inputs."""
from __future__ import annotations

from collections import Counter
from inspect import Parameter
from time import monotonic

from harness.runtime.observations import current, references, reference_paths, frames_for
from harness.registry.tool_contracts import variant
from harness.registry.catalog import substitute
from .projection import project, BOUNDS, TOTAL, RISKS
from .ranking import select

VERSION = 1


def _inputs(session, job, name, args, roles=None):
    """Resolve references for eligibility only. Do not refresh a fact or invoke a tool."""
    paths = set(reference_paths(args))
    epoch = session.log.latest_action(job["cell"])
    for key in references(args):
        if key in ("roles", "task"):
            continue
        node = job.get("fact_nodes", {}).get(key, {})
        if (name == "find_object" and key + ".instance_ref" in paths
                and all(p == key + ".instance_ref" for p in paths if p.split(".")[0] == key)
                and node.get("tool") in ("segment", "locate") and current(job, key)):
            continue
        if (not current(job, key) or node.get("stale_input") or node.get("status") != "valid"
                or node.get("calibration") != session.cell.revision or node.get("epoch") != epoch):
            return None
    try:
        return substitute(args, {**job["facts"], "roles": session.cell.inventory.resolve_roles(roles),
                                 "task": job["task"]})
    except (LookupError, TypeError, ValueError):
        return None


def _exposure(session, job, step, raw, args):
    """Only consider a box tied to a live, unambiguous exposure in this executor."""
    frame = args.get("frame")
    if not isinstance(frame, dict):
        return False, False
    fid = frame.get("frame_id")
    camera = frame.get("camera")
    if (not fid or not camera or frame.get("stale") or frame.get("calibration_version") != session.cell.revision
            or (frame.get("last_action_id") or "") != (session.log.latest_action(job["cell"]) or "")):
        return False, False
    if session._latest_exposures.get(camera) != fid:
        return False, False
    nodes = job.get("fact_nodes", {})
    frames = [frames_for(nodes, p) for p in reference_paths(raw.get("frame"))]
    if not frames or any(ids != [fid] for ids in frames):
        return False, False
    live = next((item for _, item in session._fact_cache.get(job["id"], {}).values()
                 if isinstance(item, dict) and item.get("frame_id") == fid and "rgb" in item), None)
    if live is None:
        return False, False
    box = args.get("box_xyxy")
    bound = [frames_for(nodes, p) for p in reference_paths(raw.get("box_xyxy"))]
    if not bound and raw.get("box_xyxy") == step.get("args", {}).get("box_xyxy"):
        bound = list(step.get("_pixel_frames", {}).values())
    if not bound or any(ids != [fid] for ids in bound):
        return True, False
    h, w = live["rgb"].shape[:2]
    ready = (isinstance(box, (tuple, list)) and len(box) == 4 and all(type(v) in (int, float) for v in box)
             and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)
    return True, ready


def _goals(session, job, history, entry, rows, available):
    """Prioritize a known remaining effect. Never infer an action from past jobs."""
    task = job["task"]
    restricted = entry in ("independent", "diagnosis")
    steps = history.get("remaining", [])
    if entry in ("diagnosis", "repair"):
        failure = job.get("failure", {})
        failed = failure.get("step")
        origin = (failure.get("origin") or {}).get("tool")
        if origin in session.catalog.specs and failed and failed.get("tool") != origin:
            steps = [dict(tool=origin, target_id=failed.get("target_id")), *steps]
        elif failed:
            steps = [failed, *steps]
    for step in steps:
        name = step.get("tool")
        name = job.get("tool_aliases", {}).get(name, name)
        spec = session.catalog.specs.get(name)
        if spec and (not restricted or name in available):
            yield spec.effect, name, step
            return
    aliases = job.get("tool_aliases", {})
    done = (aliases.get(s["tool"], s["tool"]) for s in job["steps"][:job["position"]])
    completed = {session.catalog.specs[k].effect for k in done if k in session.catalog.specs}
    required = task.get("required_effects", [])
    if required:
        for effect in required:
            if effect not in completed:
                yield effect, None, dict(args=task.get("inputs", {}).get(effect, task.get("args", {})))
        return
    # Unstructured goals can support a single common initial read or an independent
    # observation. Other replans need a specified unfinished operation.
    if entry not in ("initial", "independent", "diagnosis"):
        return
    votes = Counter()
    seen = set()
    for row in rows:
        key = row["job_id"], row["effect"]
        if (key not in seen and not row["nested"] and row.get("writes") is False
                and row.get("observation") is True and row["outcome"] != "unknown"
                and row["canonical"] in available):
            votes[row["effect"]] += 1
            seen.add(key)
    for effect, count in votes.most_common(3):
        if count >= 3 and effect not in completed:
            yield effect, None, dict(args=task.get("inputs", {}).get(effect, task.get("args", {})))


def _eligible(session, job, step, providers, available, rows, reasons, deadline, *, independent=False):
    from harness.operator.directives import conflict
    allowed, eligible, condition = {}, [], None
    for spec in providers:
        name = spec["name"]
        canonical = spec["canonical"] or name
        key = canonical, spec["version"]
        if (name not in available or spec["writes"] or not spec["retry_safe"]
                or "guarded_contact" in spec["resources"] or spec["recovery_stage"] in ("gripper", "motion")):
            reasons["permission"] += 1
            continue
        raw = {**step.get("args", {}), **job["task"].get("provider_inputs", {}).get(name, {})}
        # The independent detour cannot import variables from the parent plan.
        if independent and set(references(raw)) - {"roles", "task"}:
            reasons["unavailable_reference"] += 1
            continue
        args = _inputs(session, job, canonical, raw, step.get("roles"))
        if args is None:
            reasons["stale_inputs"] += 1
            continue
        frame, box = _exposure(session, job, step, raw, args)
        if args.get("box_xyxy") is not None and not box:
            reasons["stale_box"] += 1
            continue
        target = args.get("target")
        instance = job.get("visual_instances", {}).get(target.get("instance_id")) if isinstance(target, dict) else None
        live_instance = (instance and instance.get("calibration") == session.cell.revision
                         and target == dict(instance_id=target["instance_id"], target=instance["target"]))
        signature = session.catalog.input_signatures.get(canonical)
        wrapper = session.catalog.input_signatures.get(name)
        if signature is None or wrapper is None:
            reasons["unknown_inputs"] += 1
            continue
        try:
            # Alias adapters often expose only **args. Their implementations
            # still delegate to the stricter canonical signature.
            if name != canonical:
                wrapper.bind(**args)
            bound = signature.bind(**args)
            # A wrapper's **region is passed through to measure_region. Checking
            # only the outer Python signature would accept invalid field names.
            if canonical in ("measure", "inspect", "preview"):
                region = {**(args.get("selector") or {}), **bound.arguments.get("region", {})}
                session.catalog.input_signatures["measure_region"].bind(frame=None, **region)
            inventory = session.cell.inventory
            for kind in ("arm", "camera"):
                if args.get(kind) is not None and inventory.choose(kind, args[kind]) not in inventory.candidates(kind):
                    raise LookupError(kind)
        except (TypeError, LookupError):
            reasons["invalid_input"] += 1
            continue
        params = signature.parameters
        if (any(p.default is Parameter.empty and p.kind not in (Parameter.VAR_KEYWORD, Parameter.VAR_POSITIONAL)
                and args.get(k) is None for k, p in params.items()) or "frame" in params and not frame):
            reasons["missing_input"] += 1
            continue
        if (conflict(session.catalog, job, name, args=args, target_id=step.get("target_id"),
                     variant=variant(canonical, args), candidate=True)):
            reasons["operator"] += 1
            continue
        for row in rows:
            if monotonic() >= deadline:
                raise TimeoutError
            if row["canonical"] != canonical:
                continue
            if (row["version"] != key[1] or row.get("writes") is not False
                    or row.get("observation") != spec["observation"]
                    or row.get("output") != spec["output"] or row.get("side_effects") is None
                    or set(row["side_effects"]) != set(session.catalog.specs[name].side_effects)):
                reasons["contract"] += 1
                continue
            mode = row["variant"]
            if (mode != variant(canonical, args) or mode == "box_xyxy" and (not box or "box_xyxy" not in params)
                    or mode == "instance_ref" and not live_instance
                    or mode == "text" and not isinstance(args.get("target"), str)):
                reasons["missing_input"] += 1
                continue
            if condition is not None and condition != box:
                reasons["incomparable_inputs"] += 1
                continue
            condition = box
            if key not in allowed or name == canonical:
                allowed[key] = name
            eligible.append(row)
    return eligible, allowed, bool(condition)


def _retrieve(session, job, history, entry, available, limit, start):
    from harness.analysis import experience
    family = experience.classify(job["task"])["family"]
    path = experience.default_path(session.log)
    reasons = Counter()
    result = dict(family=family, rank=[], filters=reasons, advice={}, tokens=0)
    if not family or not path or not path.is_file():
        reasons["unclassified" if not family else "empty"] += 1
        return result
    from harness.operator.directives import conflict
    if conflict(session.catalog, job, "", candidate=True):
        reasons["operator"] += 1
        return result
    first = next(_goals(session, job, history, entry, [], available), None)
    effect = first[0] if first and first[1] else None
    found = experience.lookup(path, family, session.cell.inventory.platform, effect=effect,
                              exclude_job=job["id"], timeout_ms=90)
    rows = found["decisions"]
    failure = job.get("failure", {})
    error = experience.normalize_error(failure["error"]) if failure.get("error") else None
    risk = next((e["error"] for e in found["errors"] if e["error"] == error and error in RISKS), None)
    failed = (failure.get("origin") or {}).get("tool") or (failure.get("step") or {}).get("tool")
    failed = session.catalog.specs.get(job.get("tool_aliases", {}).get(failed, failed))
    if entry == "independent" or job.get("holding_decisions") or job.get("holding_report"):
        risk = None
    for effect, equivalent, step in _goals(session, job, history, entry, rows, available):
        if monotonic() - start >= .1:
            raise TimeoutError
        providers = session.catalog.effect_providers(
            session.cell.inventory, effect=None if equivalent else effect,
            equivalent_to=equivalent, backend=session.cell.backend)
        reasons["unbound"] += len(providers["unbound"])
        matches = providers["matches"]
        if not matches:
            continue
        source = session.resolve(equivalent) if equivalent else matches[0]
        stage = source["recovery_stage"]
        matches = [p for p in matches if p["output"] == source["output"] and
                   p["recovery_stage"] == stage and p["side_effects"] == source["side_effects"]]
        compatible, allowed, box = _eligible(session, job, step, matches, available, rows, reasons,
                                             start + .1, independent=entry in ("diagnosis", "independent"))
        # An independent destination read is a first choice, even during grasp recovery.
        recovery_error = error if failed and failed.effect == source["effect"] and entry != "independent" else None
        ranked = select(compatible, allowed=allowed, stage=stage, effect=source["effect"],
                        has_box=box, error=recovery_error)
        if session.experience_mode == "risks":
            ranked = []
        warning = risk if recovery_error and not reasons["operator"] and any(
            p["name"] in available and p["retry_safe"] and not p["writes"] for p in matches) else None
        advice, cost = project(ranked, stage=stage, limit=limit, risk=warning)
        if advice:
            result.update(advice=advice, tokens=cost, rank=ranked)
            break
    if not result["tokens"]:
        reasons["no_applicable_evidence"] += 1
    return result


def attach(session, job, history, entry, specs):
    """Reserve once, before checkpointing the charged request. Failure leaves history intact."""
    mode = session.experience_mode
    if mode == "off" or entry not in BOUNDS or not BOUNDS[entry] or "task_experience" in history:
        return
    start = monotonic()
    try:
        budget = min(BOUNDS[entry], TOTAL - job.get("experience_tokens", 0))
        if budget <= 0:
            return
        record = _retrieve(session, job, history, entry, {s["name"] for s in specs}, budget, start)
        if monotonic() - start >= .1:
            raise TimeoutError
    except Exception as exc:
        record = dict(advice={}, tokens=0, filters={type(exc).__name__: 1})
    tokens = record.pop("tokens")
    record.update(entry=entry, request=job.get("requests", 0), mode=mode, version=VERSION,
                  elapsed_ms=round(1000*(monotonic()-start), 3), estimated_tokens=tokens,
                  tokens=0 if mode == "shadow" else tokens)
    try:
        session.log.event(job["id"], "recommendation", **record)
    except Exception:
        return
    if record["tokens"]:
        history["task_experience"] = record["advice"]
        job["experience_tokens"] = job.get("experience_tokens", 0) + tokens
    return record


def record_choice(session, job, record, plan, advisor, start):
    """A proposed method and an executed, verified result are different events."""
    if not record:
        return
    try:
        steps = plan.get("steps") or plan.get("observation_steps") or []
        selected = []
        for step in steps:
            name = step.get("tool")
            spec = session.catalog.specs.get(job.get("tool_aliases", {}).get(name, name))
            if spec:
                canonical = spec.canonical or spec.name
                args = step.get("args", {})
                resolved = _inputs(session, job, canonical, args, step.get("roles"))
                mode = variant(canonical, resolved) if resolved is not None else None
                selected.append(dict(tool=canonical, mode=mode))
        hint = record["advice"]
        planned = None
        if record["tokens"] and hint.get("tool"):
            tool = session.catalog.specs[hint["tool"]]
            planned = dict(tool=tool.canonical or tool.name, mode=hint.get("mode", "default")) in selected
        usage = getattr(getattr(advisor, "model", None), "usage", None)
        session.log.event(job["id"], "recommendation_result", request=record["request"], selected=selected,
                          adopted=planned, usage=usage if isinstance(usage, dict) else None,
                          elapsed_ms=round(1000*(monotonic()-start), 3))
    except Exception:
        # Optional telemetry must not convert a valid model reply into a failed task.
        return
