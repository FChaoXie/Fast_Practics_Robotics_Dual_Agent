"""Recovery decisions based on effect, observations and completed substeps."""
from __future__ import annotations

from .exploration import ESTIMATES, digest, eligible
from .failure_context import make_failure, resolve_incident
from .observations import references
from .progress import BudgetSpent, check_request, stage_of


def path_of(job):
    return job.get("paths", {}).get(str(job["position"]), f"v{job['version']}/{job['position']}")


def has_dispatch(job, actions):
    prefix = path_of(job)
    return any((a["path"] == prefix or a["path"].startswith(prefix + "."))
               and a["state"] != "NOT_SENT" for a in actions)


def alternatives(catalog, name, args, inventory, suggestions):
    """An explicit sensor is binding. Otherwise try each sensor, then method variants."""
    spec = catalog.specs[name]
    if not spec.observation:
        yield name, args
        return
    cameras = [args["camera"]] if args.get("camera") else inventory.candidates("camera")
    for tool in [name, *suggestions]:
        candidate = catalog.specs[tool]
        if candidate.effect != spec.effect or not candidate.observation:
            continue
        for camera in cameras or [None]:
            yield tool, dict(args, camera=camera)


def common_prefix(previous, next_steps):
    """Keep a completed prefix when R returns a full replacement plan after an error."""
    count = 0
    for old, new in zip(previous, next_steps):
        if any(old.get(key) != new.get(key) for key in
               ("tool", "args", "as", "roles", "step_id", "target_id", "scene", "alternatives", "local_probe")):
            break
        count += 1
    return count


def quality_satisfied(job, next_step):
    """True only when this successful step implements the original quality gate."""
    hold = job.get("quality_hold")
    if not hold:
        return True
    if any(next_step.get(k) != hold.get(k) for k in ("tool", "roles", "target_id", "scene", "alternatives")):
        return False
    if next_step.get("args") == hold.get("args"):
        return True
    # An unbound inspection can still select another camera under the same criteria.
    if (hold["tool"] in ("inspect", "inspect_region") and next_step.get("tool") == hold["tool"]
            and not hold.get("args", {}).get("camera") and not hold.get("roles")
            and not next_step.get("roles") and
            {k: v for k, v in next_step.get("args", {}).items() if k != "camera"}
            == {k: v for k, v in hold.get("args", {}).items() if k != "camera"}):
        return True
    return False


def keep_quality_check(job, steps, prefix, session=None):
    """Allow read-only evidence before a mandatory retry without replacing its inputs."""
    hold = job.get("quality_hold")
    if not hold:
        return
    protected = set(references(hold.get("args", {})))
    todo = list(protected)
    while todo:
        name = todo.pop()
        producer = job.get("sources", {}).get(name, {}).get("step", {})
        parents = set(job.get("fact_nodes", {}).get(name, {}).get("deps", {}))
        parents.update(references(producer.get("args", {})))
        for parent in parents:
            if parent not in protected:
                protected.add(parent)
                todo.append(parent)
    # A stop is always independent of measurement quality. Drop following
    # steps so a stop cannot be used to smuggle another command past the hold.
    if prefix < len(steps) and steps[prefix]["tool"] == "stop_motion":
        del steps[prefix + 1:]
        return
    changed_view = False
    for step in steps[prefix:]:
        if quality_satisfied(job, step):
            return
        name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
        if session is None or name not in session.catalog.specs:
            break
        key = step.get("as", step["tool"])
        if name == "probe_view" and not changed_view and key not in protected:
            state = dict(job.get("pose_attempts", {}))
            state.setdefault("target_id", hold.get("target_id"))
            if eligible(session, job, state, step):
                changed_view = True
                continue
        if not session.resolve(name)["retry_safe"]:
            break
        if key in protected:
            producer = job.get("sources", {}).get(key, {}).get("step")
            if not producer or not common_prefix([producer], [step]):
                break
    raise ValueError("Repeat the failed quality check first. You cannot skip it or relax the original thresholds.")


def repair_state(job, catalog, failure=None):
    """One durable allowance per unresolved failure, shared by local and model repairs."""
    if failure is None:
        failure = job.get("failure", {})
    stage = failure.get("recovery_stage") or stage_of(job, catalog)
    owner = failure.get("owner", [None, stage])
    key = failure.get("incident_id") or digest([stage, owner])
    active = job.setdefault("recovery_incidents", {})
    repairs = job.setdefault("repairs", {})
    ids = job.setdefault("repair_ids", {})
    if key not in active:
        # A legacy checkpoint only recorded a per-stage balance. Adopt it once.
        prior = repairs.get(stage, {}) if stage not in ids else {}
        active[key] = dict(stage=stage, owner=owner, used=dict(local=prior.get("local", 0),
                                                              model=prior.get("model", 0)))
    active[key]["owner"] = owner
    used = active[key]["used"]
    ids[stage], repairs[stage] = key, used
    budget = job["task"].get("budget", {})
    adaptive = stage in ("vision", "geometry", "tool")
    cap = budget.get("max_recoveries", 5)
    total = min(cap, budget.get("recovery_limits", {}).get(stage, cap))
    if adaptive:
        total = min(5, total, budget.get(stage, 5))
    model = budget.get("replans", budget.get("max_replans", total if adaptive else 1))
    local = budget.get("local_retries", 1)
    return used, dict(total=total, local=local, model=model)


def reserve_observation(job, catalog, step, name, error, result):
    """A second camera/method is a local repair, even inside a single tool step."""
    if name not in catalog.specs:
        return False
    failure = make_failure(job, catalog, step, error, result, preview=True)
    if failure["deterministic"] or failure["category"] == "controller_not_reached":
        return False
    used, caps = repair_state(job, catalog, failure)
    if sum(used.values()) >= caps["total"]:
        return False
    used["local"] += 1
    return True


def reserve_revision(job, catalog):
    """Used by both the sustained supervisor and the nonblocking task API."""
    failure = job.get("failure", {})
    if failure.get("category") == "controller_not_reached":
        return False
    used, caps = repair_state(job, catalog)
    if sum(used.values()) >= caps["total"] or used["model"] >= caps["model"]:
        return False
    tried = None
    if failure.get("deterministic") and failure.get("category") != "image_payload":
        # A new model invocation must address new evidence or a changed attempt.
        # A cached exception alone does not justify a second identical request.
        args = failure["step"].get("args", {})
        versions = {key: job.get("fact_versions", {}).get(key) for key in references(args)}
        signature = failure["origin"].get("calculation_key") or digest([args, versions])
        incident = job["recovery_incidents"][failure["incident_id"]]
        tried = incident.setdefault("rejected_inputs", [])
        if signature in tried:
            return False
    try:
        check_request(job, "repair")
    except BudgetSpent:
        job["pending_revision"] = True
        raise
    job.pop("pending_revision", None)
    if tried is not None:
        tried.append(signature)
    used["model"] += 1
    job["replans"] += 1
    return True


def _dependencies(catalog, method):
    seen, todo = set(), [method]
    while todo:
        current = todo.pop()
        if current not in seen:
            seen.add(current)
            todo.extend(catalog.specs[current].dependencies)
    return seen


def read_options(session, job, step, name, args):
    """Try the existing choices first, then independent compatible reads on a repeat."""
    catalog, cell = session.catalog, session.cell
    previous = job.get("failure", {}).get("step", {})
    spec = catalog.specs[name]
    repeated = (not job.get("quality_hold") and previous.get("tool") == step["tool"]
                and all(previous.get(k) == step.get(k) for k in ("args", "roles", "target_id", "scene"))
                and (spec.observation or name in catalog.pure or name in ESTIMATES or name == "segment")
                and session.resolve(name)["retry_safe"])
    tried, inputs = [], []
    for tool, kwargs in alternatives(catalog, name, args, cell.inventory, step.get("alternatives", [])):
        yield tool, kwargs
        # Record only completed attempts, even if the next option exceeds the budget.
        if repeated:
            if tool not in tried:
                tried.append(tool)
            job["read_methods_tried"] = tried
            if tool == name:
                inputs.append(kwargs)
    if not tried:
        return
    options = catalog.effect_providers(cell.inventory, equivalent_to=name, backend=cell.backend)["matches"]
    for alternative in options:
        other = alternative["name"]
        if other in tried or not alternative["retry_safe"] or other in catalog.definitions:
            continue
        # Wrappers around a failed provider cannot deliver an independent observation.
        if any(other in _dependencies(catalog, old) or old in _dependencies(catalog, other) for old in tried):
            continue
        signature = catalog.input_signatures.get(other)
        if signature is None:
            continue
        for kwargs in inputs:
            try:
                signature.bind(**kwargs)
            except TypeError:
                continue
            maximum = job.get("limits", {}).get("calls")
            if maximum is not None and job.get("calls", 0) >= maximum:
                return
            yield other, kwargs
            if other not in tried:
                tried.append(other)


def tool_request(session, job, name):
    """Ask the planner to fill the remaining evidence gap, never install a package here."""
    search = job.get("search_recovery")
    tried = job.pop("read_methods_tried", None)
    if not search and not tried:
        return None
    if search:
        name = search["tool"]
        tried = [*(tried or []), name]
        if "regions" in search or "fallback_error" in search:
            tried.append("discover_regions")
    extensions = [tool for tool in ("search_tools", "create_skill", "create_tool", "package_call")
                  if tool in session.catalog.specs and session.resolve(tool)["bound"]]
    return dict(effect=session.catalog.specs[name].effect, tried=list(dict.fromkeys(tried)), available=extensions,
                target_id=(search or job["failure"]["step"]).get("target_id"), reason=job["failure"]["error"],
                instruction="Try an independent method. If needed, combine tools with create_skill or define a read-only computation with create_tool. "
                            "If a capability is still missing, describe the tool, inputs and outputs needed. Avoid identical retries.")
