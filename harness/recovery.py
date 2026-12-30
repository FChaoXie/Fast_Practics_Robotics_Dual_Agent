"""Recovery decisions based on effect, observations and completed substeps."""
from __future__ import annotations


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
        if any(old.get(key) != new.get(key) for key in ("tool", "args", "as", "roles", "step_id")):
            break
        count += 1
    return count


def keep_quality_check(job, steps, prefix):
    """A revised plan may not delete an unresolved quality condition or its inputs."""
    hold = job.get("quality_hold")
    if not hold:
        return
    next_step = steps[prefix] if prefix < len(steps) else {}
    if all(next_step.get(k) == hold.get(k) for k in ("tool", "args", "roles")):
        return
    # An unbound inspection can still select another camera under the same criteria.
    if (hold["tool"] in ("inspect", "inspect_region") and next_step.get("tool") == hold["tool"]
            and not hold.get("args", {}).get("camera") and not hold.get("roles")
            and not next_step.get("roles") and
            {k: v for k, v in next_step.get("args", {}).items() if k != "camera"}
            == {k: v for k, v in hold.get("args", {}).items() if k != "camera"}):
        return
    raise ValueError("须先以原条件重新执行未通过的质量检查，不能跳过或降低阈值")
