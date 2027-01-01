"""Pin copied geometry, re-resolve symbolic inputs and freeze dispatch provenance."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy

from harness.registry.catalog import substitute
from harness.runtime.fact_store import StaleReference, bind_plan, identity_inputs
from harness.runtime.journal import action_values, same_action_value
from harness.runtime.observations import current, references, live_input
from harness.planner.probe_contract import InvalidPlan, ProbeContractError
from harness.registry.tool_contracts import PROBES

_COORDINATES = {"q_rad", "peer_q_rad", "seed_rad", "seeds_rad", "trajectory", "point", "xyz",
                "target_m", "eye_m", "position_m", "goal", "destination", "matrix", "center_m",
                "moving_points", "fixed_points", "source_ends", "reference_ends", "source_mark", "reference_mark",
                "delta_m", "rotvec_rad", "candidate_poses", "offsets_m", "R_base_goal"}


def _copied(value):
    if isinstance(value, list):
        return any(_copied(v) for v in value)
    if not isinstance(value, dict):
        return False
    for k, v in value.items():
        if (k in _COORDINATES or k.startswith("T_")) and isinstance(v, (list, tuple)):
            return True
        if _copied(v):
            return True
    return False


def _keys(step):
    return set(references([step.get("args"), step.get("when_true"), step.get("depends_on")])) - {"roles", "task"}


def _bind(session, job, row, presented):
    row = dict(row)
    row.pop("_snapshot", None)
    row.pop("_view_request", None)
    declared = row.get("depends_on", [])
    if not isinstance(declared, list) or not all(isinstance(r, str) and len(r) > 1
            and r.startswith("$") and not r.startswith("$$") for r in declared):
        raise InvalidPlan("depends_on must contain explicit $fact references.")
    if "step_ref" in row or row.get("tool") in ("stop_motion", "create_tool", "create_skill"):
        return row
    literal = _copied(row.get("args", {}))
    if literal or declared:
        # A number copied by R cannot follow a new version of its source.
        keys = set(references(declared))
        if literal and not keys:
            keys = {k for k in presented if live_input(job.get("fact_nodes", {}).get(k, {}))}
        if keys - presented.keys():
            raise InvalidPlan("A copied value must cite inputs from this request. Use a $reference for future values.")
        row["_snapshot"] = dict(run_epoch=job.get("run_epoch"), calibration=session.cell.revision,
                                epoch=session.log.latest_action(job["cell"]), literal=literal,
                                versions={k: presented[k] for k in sorted(keys)})
    return row


def bind(session, job, plan, presented):
    """Validate before accepting a reply. A step reference is never a second command."""
    steps = [_bind(session, job, s, presented) for s in plan.get("steps", [])]
    available = set(presented)
    refs = {p["step_ref"] for p in plan["probes"] if "step_ref" in p}
    request = job.get("viewpoint_request")
    for step in steps:
        if step.get("step_id") in refs:
            missing = _keys(step) - available
            if missing:
                raise ProbeContractError("invalid_probe_input", f"Missing action inputs: {sorted(missing)}.")
            if request and step["tool"] == "probe_view" and not plan.get("evidence_ready"):
                step["_view_request"] = deepcopy(request)
        available.add(step.get("as", step.get("tool")))
        if step.get("tool") == "remember":
            available.add(step.get("args", {}).get("name"))
        if "probes" in step:
            local = step["probes"]
            if not isinstance(local, list) or any(p not in plan["probes"] for p in local):
                raise ProbeContractError("invalid_probe_scope", "Declare each local probe at the top level too.")
            step["probes"] = [_bind(session, job, p, presented) for p in local]
    probes = []
    for raw in plan["probes"]:
        p = _bind(session, job, raw, presented)
        if "step_ref" not in p:
            name, args = p["tool"], p["args"]
            if name not in session.catalog.specs or name not in PROBES or not session.resolve(name)["bound"]:
                raise ProbeContractError("unavailable_probe", f"{name} is unavailable in this workcell.")
            try:
                session.catalog.input_signatures[name].bind(**args)
            except TypeError as exc:
                raise ProbeContractError("invalid_probe_args", str(exc)) from exc
            missing = _keys(p) - available
            if missing:
                raise ProbeContractError("invalid_probe_input", f"Missing references: {sorted(missing)}.")
            if name == "probe_view" and not args["camera"].startswith("$"):
                inv = session.cell.inventory
                try:
                    host = inv.devices[inv.choose("camera", args["camera"])].get("mounted_on")
                    if host not in inv.candidates("arm"):
                        raise ValueError
                except (LookupError, ValueError) as exc:
                    raise ProbeContractError("invalid_view_camera", "Use a mounted camera in this cell.") from exc
            p = bind_plan([p], job)[0]
        probes.append(p)
    return steps, probes


def check_inputs(session, job, step):
    for key, binding in step.get("_bindings", {}).items():
        if job.get("fact_nodes", {}).get(key, {}).get("binding") != binding:
            raise StaleReference(f"target_identity_changed: rebind {key} to the intended instance and reference")
    snapshot = step.get("_snapshot")
    if not snapshot:
        if (job.get("plan_source") == "model" and "resumed_plan_version" in job
                and job["resumed_plan_version"] == job.get("version") and _copied(step.get("args"))):
            raise StaleReference("stale_plan_input: legacy geometry needs current input provenance")
        return
    if snapshot.get("run_epoch") != job.get("run_epoch") or snapshot.get("calibration") != session.cell.revision:
        raise StaleReference("stale_plan_input: rebuild the copied value from current data after restart")
    for key, version in snapshot["versions"].items():
        node = job.get("fact_nodes", {}).get(key, {})
        if (not current(job, key) or job["fact_versions"].get(key) != version or node.get("stale_input")
                or live_input(node) and node.get("epoch") != session.log.latest_action(job["cell"])):
            raise StaleReference(f"stale_plan_input: refresh the source of the copied value {key}")


def versions(job, step):
    """Collect transitive dependencies, including the boolean gate and preview."""
    keys = list(_keys(step) | set(step.get("_snapshot", {}).get("versions", {})))
    result = {}
    while keys:
        key = keys.pop()
        if key in result or key not in job.get("fact_versions", {}):
            continue
        result[key] = job["fact_versions"][key]
        keys.extend(job.get("fact_nodes", {}).get(key, {}).get("deps", {}))
    return result


def check_requested_step(session, job, step, path):
    """A step reference is not permission to repeat a failed viewpoint."""
    request = step.get("_view_request")
    if not request:
        return
    from harness.planner.exploration import evaluate_candidate
    if (request.get("run_epoch") != job.get("run_epoch")
            or request.get("calibration") != session.cell.revision):
        raise StaleReference("stale_request: request a current view")
    decision = evaluate_candidate(session, job, request, step)
    if decision["status"] != "eligible":
        session.log.event(job["id"], "probe_rejected", path=path, reasons=[decision])
        raise ProbeContractError("no_eligible_probe", decision.get("reason", "Unusable planned view."))
    session.log.event(job["id"], "probe_selected", path=path, probe=step["tool"],
                      candidate_id=step["step_id"], target_id=step.get("target_id"),
                      feature=step.get("feature"), phase=job.get("phase"),
                      camera=decision.get("camera"), decision=decision)
    job.setdefault("attempted_probes", []).append(decision["key"])


def _command_values(value):
    """Keep trajectories lossless. Pixel buffers are never replay inputs."""
    if isinstance(value, dict):
        return {k: _command_values(v) for k, v in value.items() if k not in ("rgb", "depth")}
    if isinstance(value, (tuple, list)):
        return [_command_values(v) for v in value]
    return action_values(value)


def receipt_arguments(job, path, step):
    """Only recover the exact parent inputs for post-dispatch observation."""
    row = job.get("dispatch_bindings", {}).get(path)
    if (row and row["tool"] == step["tool"] and same_action_value(row["source"], step.get("args", {}))
            and row["roles"] == step.get("roles")):
        return deepcopy(row["args"])


def _check_measurements(session, job, step, epoch):
    """Do not let an intervening action turn measured geometry into a new command."""
    inputs = [step.get("args"), step.get("depends_on")]
    handles = set(identity_inputs(job, inputs, session.cell.revision))
    for key in set(references(inputs)) - {"roles", "task"} - handles:
        node = job.get("fact_nodes", {}).get(key, {})
        if live_input(node) and (not current(job, key) or node.get("stale_input")
                or node.get("epoch") != epoch or node.get("calibration") != session.cell.revision):
            raise StaleReference(f"stale_action_input: refresh {key} before planning motion")


@contextmanager
def prepared(session, job, step, facts=None):
    """Pass input versions to nested writes without altering tool arguments."""
    previous = getattr(session, "_dispatch_inputs", None)
    previous_epoch = getattr(session, "_dispatch_epoch", None)
    try:
        name = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
        if name != "stop_motion" and name in session.catalog.specs and session.resolve(name)["writes"]:
            session._dispatch_epoch = (job["id"], session.log.latest_action(job["cell"]))
            check_inputs(session, job, step)
            _check_measurements(session, job, step, session._dispatch_epoch[1])
            pinned = versions(job, step)
            if pinned:
                from harness.resilience.failure_context import path_of
                path = path_of(job)
                if (facts is not None and not session.log.has_receipt(job["id"], path)
                        and not session.log.has_dispatched_child(job["id"], path)):
                    roles = session.cell.inventory.resolve_roles(step.get("roles"))
                    source = step.get("args", {})
                    args = substitute(source, {**facts, "roles": roles, "task": job["task"]})
                    job.setdefault("dispatch_bindings", {})[path] = dict(
                        source=action_values(source), roles=step.get("roles"), tool=step["tool"],
                        args=_command_values(args))
                session._checkpoint(job)
            session._dispatch_inputs = (job["id"], pinned)
        yield
    finally:
        session._dispatch_inputs = previous
        session._dispatch_epoch = previous_epoch


def dispatch_inputs(session, job):
    active = getattr(session, "_dispatch_inputs", None)
    if not active or active[0] != job["id"]:
        return {}
    for key, version in active[1].items():
        if job.get("fact_versions", {}).get(key) != version or not current(job, key):
            raise StaleReference(f"stale_plan_input: {key} changed before dispatch")
    return active[1]
