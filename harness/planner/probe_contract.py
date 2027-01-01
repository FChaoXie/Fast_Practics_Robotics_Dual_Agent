"""R reply contracts. Validation must precede changes to the plan or evidence ledger."""
from __future__ import annotations

from collections import Counter
import math

from harness.registry.tool_contracts import PROBES


class InvalidPlan(ValueError):
    """R can repair this response without dispatching any of its steps."""


class ProbeContractError(InvalidPlan):
    def __init__(self, code, reason):
        self.code, self.reason = code, reason
        super().__init__(f"{code}: {reason}")


READ_ONLY = """This R response MUST include the top-level JSON field "probes":[].
This response is read-only. Do not propose or execute any physical action."""

PLANNING = """Every R response must explicitly include a top-level probes array, even a question.
For an action plan, recovery, or viewpoint_request give one or more relevant candidates.
For an ordinary motion already in steps, set its unique step_id and put {"step_ref":"that_id"}
in probes. This references the original action only. Do not duplicate it. For automatic trials give
tool, target_id, feature and args for probe_view, probe_alignment, probe_grasp or probe_lift.
Give a new wrist pose in the mounting arm base, a resolvable reference, or explicit pose computation.
Name the expected_gain and how to verify it. Repeating a stationary read is not a physical candidate.
A viewpoint_request requires a distinct matching probe_view (direct or via step_ref), or cite a map of features to $references in evidence_ready
and reference the next authorized action. If there is no legal candidate, return probes:[], a question
and blocker containing reason, missing and/or rejected (arrays of specific inputs or failed options),
kind (evidence, path, capability, permission, choice, acceptance, budget or safety), scope (current
or future) and requires_human. Keep independent permitted steps moving. Never invent a pose.
Put later issues in deferred_blockers (an array of blockers with scope "future").
For a pure observation task or a final assessment without actions, explicitly return probes:[].
Use only current history.facts. For a literal derived from a measurement, list the source $references
in the step's depends_on array. Prefer live $references for poses, previews and conditions.
When needed, give phase_contract with phase, target_id, feature, required_features, evidence (a map of
feature to current $fact.field), action_scope (observe_only, non_contact, contact, release or task) and
boolean stop_after. Non-contact manipulation needs measured clearance_m with uncertainty accounted for.
Use projected_clearance only with measured envelopes in one frame, including the full swept volume
for a path and an explicit uncertainty bound. Unseen surfaces remain unknown. compare_axial_offsets
can compare two ordered endpoint and marker hypotheses. It supplies no actual final alignment error.
A stage cannot supersede human instructions.
Distinguish observation, orientation, transport, non_contact_alignment, contact, release and verification.
For a human stop after alignment, stay non-contact, report current residuals and clearance and wait.
Do not delay permitted non-contact work for a future need for guarded contact or human assistance."""


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _require(ok, code, reason):
    if not ok:
        raise ProbeContractError(code, reason)


def _array(result):
    _require(isinstance(result, dict) and "probes" in result, "missing_probes",
             "Return an explicit top-level probes array in every R reply.")
    _require(isinstance(result["probes"], list), "invalid_probes", "probes must be an array.")
    return result["probes"]


def readonly(result):
    """Check the envelope before forwarding the business fields to a strict parser."""
    _require(not _array(result), "readonly_probes", "A read-only R reply requires probes=[].")
    return {k: v for k, v in result.items() if k != "probes"}


def _blocker(value):
    _require(isinstance(value, dict) and _text(value.get("reason")), "invalid_blocker",
             "Identify the specific blocker and its evidence.")
    for k in ("missing", "rejected"):
        rows = value.get(k, [])
        _require(isinstance(rows, list) and all(map(_text, rows)), "invalid_blocker", f"Expected {k} as strings.")
    _require(value.get("missing") or value.get("rejected"), "invalid_blocker",
             "List the missing inputs or the rejected alternatives.")
    _require(value.get("scope", "current") in ("current", "future") and
             value.get("kind", "evidence") in ("evidence", "permission", "choice", "capability",
                                               "path", "budget", "safety", "acceptance")
             and type(value.get("requires_human", False)) is bool, "invalid_blocker",
             "Invalid blocker kind, scope or requires_human.")


def _candidate(probe, steps, writes, request):
    _require(isinstance(probe, dict) and not any(str(k).startswith("_") or k == "local_probe"
                                                for k in probe), "invalid_probe", "Use a candidate object.")
    if "step_ref" in probe:
        ref = probe["step_ref"]
        matches = [s for s in steps if s.get("step_id") == ref]
        _require(_text(ref) and len(matches) == 1 and "args" not in probe and "tool" not in probe
                 and matches[0]["tool"] in writes and matches[0]["tool"] not in ("stop_motion", "enable_arm"),
                 "invalid_probe_ref", "step_ref must uniquely name an existing physical action.")
        return matches[0]
    tool, args = probe.get("tool"), probe.get("args")
    _require(_text(tool) and tool in PROBES and isinstance(args, dict) and args and probe.get("eligible", True) is True,
             "invalid_probe", "Provide a supported physical candidate and arguments or a step_ref.")
    _require(all(_text(probe.get(k)) for k in ("target_id", "feature", "expected_gain", "verify")),
             "invalid_probe", "Supply target_id, feature, expected_gain and verify for each automatic probe.")
    _require(not any(s["tool"] == tool and s.get("args") == args for s in steps),
             "duplicate_probe", "Reference a planned action by step_ref instead of duplicating it.")
    if tool == "probe_view":
        pose = args.get("T_base_camera")
        if not (_text(pose) and pose.startswith("$") and len(pose) > 1 and not pose.startswith("$$")):
            from harness.perception.active_view import pose as rigid
            try:
                rigid(pose)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ProbeContractError("invalid_view_pose", "Supply a valid T_base_camera or $reference.") from exc
        _require(_text(args.get("camera")), "invalid_view_camera", "Name a mounted camera.")
    else:
        _require(args.get("target"), "invalid_probe", "Missing target.")
        if tool == "probe_alignment":
            from harness.planner.exploration import _planar
            _require(_planar(args), "invalid_alignment", "Automatic alignment must be bounded and planar.")
        if tool == "probe_lift":
            lift = args.get("lift_m")
            _require(type(lift) in (float, int) and math.isfinite(lift) and lift > 0,
                     "invalid_probe", "A trial lift requires a positive lift_m.")
    return probe


def validate(result, specs, history, *, action=False):
    probes = _array(result)
    if history.get("image_batch", {}).get("partial") or history.get("completion", {}).get("review_only"):
        readonly(result)
        return
    steps = result.get("steps", [])
    _require(isinstance(steps, list) and all(isinstance(s, dict) and _text(s.get("tool"))
             and isinstance(s.get("args", {}), dict) and "local_probe" not in s for s in steps),
             "invalid_steps", "Expected a list of steps with tool names.")
    writes = {s["name"] for s in specs if s.get("writes")} | set(PROBES)
    physical = any(s["tool"] in writes and s["tool"] != "stop_motion" for s in steps)
    request = history.get("viewpoint_request") or {}
    if request and "request_id" in result:
        _require(result["request_id"] == request.get("request_id"), "stale_request",
                 "Respond to the current viewpoint request.")
    future = result.get("deferred_blockers", [])
    _require(isinstance(future, list), "invalid_blocker", "Expected an array of deferred blockers.")
    for item in future:
        _blocker(item)
        _require(item.get("scope") == "future", "invalid_blocker", "Defer only future issues.")
    blocked = "blocker" in result
    if blocked:
        _blocker(result["blocker"])
        _require(_text(result.get("question")) or steps, "invalid_blocker", "Specify the unresolved question.")
    if not probes:
        if "question" in result:
            _require(blocked and _text(result["question"]), "invalid_blocker",
                     "Identify the unresolved decision, missing evidence or rejected alternatives.")
        if not steps and not request and (result.get("assessment") or result.get("verification")):
            return
        _require(not physical and (not (action or request) or blocked or
                 (len(steps) == 1 and steps[0]["tool"] == "stop_motion")), "empty_probes",
                 "Include a new actionable candidate or document the missing inputs and rejected alternatives.")
        return
    candidates = [_candidate(p, steps, writes, request) for p in probes]
    refs = [p["step_ref"] for p in probes if "step_ref" in p]
    _require(len(set(refs)) == len(refs), "duplicate_probe", "Only reference an action once.")
    ids = [p["candidate_id"] for p in probes if "candidate_id" in p]
    _require(all(map(_text, ids)) and all(n == 1 for n in Counter(ids).values()), "invalid_probe_id",
             "Candidate IDs must be unique.")
    if request:
        matched = [c for c in candidates if all(not request.get(k) or request[k] == c.get(k)
                                                 for k in ("target_id", "feature"))]
        if not result.get("evidence_ready"):
            _require(any(c["tool"] == "probe_view" for c in matched), "unrelated_probes",
                     "Address the requested target and feature with a distinct physical probe_view.")
            if physical:
                first = next(s for s in steps if s["tool"] in writes and s["tool"] != "stop_motion")
                _require(first in matched and first["tool"] == "probe_view" and first.get("step_id") in refs,
                         "unrelated_probes", "Reference the matching view as the first planned motion.")
        else:
            _require(refs and isinstance(result["evidence_ready"], dict),
                     "missing_feature", "Cite current evidence and reference the next planned action.")
