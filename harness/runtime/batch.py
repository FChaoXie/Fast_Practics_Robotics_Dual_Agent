"""Short, explicitly planned operations. Never used by motion guards or nested skills."""
from copy import deepcopy
from time import monotonic

from harness.operator.directives import conflict
from harness.resilience.recovery import path_of
from harness.registry.catalog import substitute
from harness.runtime.observations import current


def require_features(step, value):
    """Match explicitly named fields on the observation or its measured region."""
    required = step.get("required_features", ())
    if not isinstance(required, (list, tuple)) or not all(isinstance(k, str) and k.strip() for k in required):
        raise ValueError("invalid_condition: required_features must be an array of field names")
    region = value.get("measurement") if isinstance(value, dict) else None
    for field in required:
        if not any(isinstance(row, dict) and row.get(field) is not None for row in (value, region)):
            raise ValueError(f"missing_feature:{field}")


def require_observation(session, job, step, facts):
    """An optional condition can veto a step. It cannot grant a capability or waive a guard."""
    if "when_true" not in step:
        return
    ref = step["when_true"]
    if not isinstance(ref, str) or not ref.startswith("$") or ref.startswith("$$"):
        raise ValueError("invalid_condition: expected a boolean observation reference")
    key = ref[1:].split(".", 1)[0]
    node = job.get("fact_nodes", {}).get(key, {})
    if (not node.get("observation_derived") or not current(job, key) or node.get("stale_input")
            or node.get("calibration") != session.cell.revision
            or node.get("epoch") != session.log.latest_action(job["cell"])
            or session.log.outstanding(job["cell"])):
        raise ValueError(f"missing_condition: refresh {ref} before continuing")
    if substitute(ref, facts) is not True:
        raise ValueError(f"condition_not_met: {ref}. Revise the observation or the remaining plan.")
    # Visual acquisitions request fields in their own output, including when
    # moving to a better view. A dependent manipulation needs its fields now.
    if "required_features" in step:
        tool = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
        if session.resolve(tool)["writes"] and session.catalog.specs[tool].evidence != "visual":
            require_features(step, facts.get(key))


class BatchReads:
    """One short-lived copy of each original q/dq sample in adjacent planner reads."""
    def __init__(self, *, advisor):
        self.advisor = advisor
        self.samples = {}

    def run(self, session, job, step, facts, name, estimates, exact):
        tool = step["tool"]
        path = path_of(job)
        if (tool != "stop_motion" and "when_true" in step and not session.log.has_receipt(job["id"], path)
                and not session.log.has_dispatched_child(job["id"], path)):
            require_observation(session, job, step, facts)
        args = step.get("args", {})
        eligible = (job.get("plan_source") == "model" and not exact and not job.get("failure")
                    and not job.get("operator_scope") and not job.get("reobserve")
                    and not job.get("quality_hold") and not job.get("parameter_overrides")
                    and not job.get("tool_aliases", {}).get(tool)
                    and tool in ("get_robot_state", "get_joints", "get_joint_velocities")
                    and not step.get("fresh") and not step.get("evidence_needed")
                    and not step.get("alternatives") and set(args) <= {"arm"}
                    and not session.log.outstanding(job["cell"]))
        if not eligible:
            self.samples.clear()
        else:
            epoch = session.log.latest_action(job["cell"])
            scope = (job["version"], epoch, session.cell.revision)
            if tool == "get_robot_state":
                start = monotonic()
                readings = {}
                value, error = session._run_step(job, step, facts, estimates=estimates, output_key=name,
                                                 snapshot=readings, advisor=self.advisor)
                if not error and session.log.latest_action(job["cell"]) == epoch:
                    for key, sample in readings.items():
                        self.samples[key] = (scope, start, name, job["fact_versions"].get(name, 0) + 1, sample)
                return value, error
            arm = args.get("arm")
            item = self.samples.pop((arm, tool), None) if isinstance(arm, str) else None
            if item:
                prior, start, source, version, value = item
                if (prior == scope and monotonic() - start < 0.2 and current(job, source)
                        and job["fact_versions"].get(source) == version
                        and not conflict(session.catalog, job, tool, args=args, path=path)
                        and not session.log.outstanding(job["cell"])
                        and epoch == session.log.latest_action(job["cell"])):
                    session._read_stamp = (job["id"], path, tool, epoch, False)
                    job["fact_tools"][name] = tool
                    session.log.event(job["id"], "snapshot_reused", path=path, source=source,
                                      version=version, arm=arm, name=tool, charged=False)
                    return deepcopy(value), ""
        return session._run_step(job, step, facts, estimates=estimates, output_key=name, exact=exact,
                                 advisor=self.advisor)
