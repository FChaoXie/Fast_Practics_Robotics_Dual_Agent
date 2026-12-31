"""Read-only R review of a failed operation, without replacing the operator's plan."""
from __future__ import annotations

from copy import deepcopy
from time import monotonic

from harness.analysis.recommendation import context as suggestions
from harness.operator.directives import active_policy
import json
from pathlib import Path

import numpy as np

from harness.planner.advice import active_advice
from harness.planner.planning_context import current_summary
from harness.skills.compat_tools import image_upload_allowed
from harness.planner.planning import ModelPlanner, english_prompt
from harness.planner.progress import charge_request, reasoning
from harness.resilience.recovery import path_of


def describe_failure(error, observation):
    """Show the measurement for the failing test, including independent lift criteria."""
    if not isinstance(observation, dict):
        return error
    parts = [error.rstrip(".")]
    assessment = observation.get("grasp_assessment") or {}
    if isinstance(assessment, dict) and assessment.get("samples", 0) >= 2:
        visual = {True: "supports holding", False: "contradicts holding", None: "inconclusive"}
        parts.append(f"Vision {visual.get(assessment.get('visual_support'), 'inconclusive')}, "
                     f"contact {assessment.get('contact', 'unknown')}")
    contact = observation.get("contact_check") or {}
    if (isinstance(contact, dict) and type(contact.get("width_m")) in (float, int)
            and type(contact.get("closed_limit_m")) in (float, int)):
        parts.append(f"Gripper opening {contact['width_m'] * 1000:.3f} mm, "
                     f"closed limit {contact['closed_limit_m'] * 1000:g} mm")
    if isinstance(contact, dict) and type(contact.get("contact_effort_nm")) in (float, int):
        measured = contact.get("effort_nm")
        if type(measured) in (float, int):
            parts.append(f"Measured effort {abs(measured):g} Nm, minimum {contact['contact_effort_nm']:g} Nm")
    for field, title in (("follow_check", "Co-motion"), ("stationary_check", "Between frames"),
                         ("holding_check", "Holding"), ("rise_check", "Rise"), ("position_check", "Position")):
        check = observation.get(field)
        if not isinstance(check, dict):
            continue
        delta, limit = check.get("error_m"), check.get("tolerance_m")
        if type(delta) in (float, int) and type(limit) in (float, int):
            parts.append(f"{title} error {delta * 1000:.3f} mm, tolerance {limit * 1000:g} mm")
        if field in ("follow_check", "stationary_check", "holding_check"):
            axes = check.get("lateral_error_m"), check.get("vertical_residual_m")
            if all(type(v) in (float, int) for v in axes):
                source = ("matched features" if check.get("method") == "features" else "mask median")
                parts[-1] += f" ({source}, XY {axes[0] * 1000:.3f} mm, Z {axes[1] * 1000:+.3f} mm)"
        if (field == "rise_check" and type(check.get("minimum_rise_m")) in (float, int)
                and type(check.get("rise_m")) in (float, int) and check["rise_m"] <= check["minimum_rise_m"]):
            parts.append(f"Observed rise {check['rise_m'] * 1000:.3f} mm must exceed "
                         f"{check['minimum_rise_m'] * 1000:g} mm")
        original, baseline = check.get("baseline_error_m"), check.get("baseline_tolerance_m")
        if type(original) in (float, int) and type(baseline) in (float, int):
            parts.append(f"Original offset error {original * 1000:.3f} mm, limit {baseline * 1000:g} mm")
    scatter = observation.get("repeatability")
    if isinstance(scatter, dict) and all(type(scatter.get(k)) in (float, int)
                                         for k in ("samples", "lateral_std_m", "vertical_std_m")):
        parts.append(f"Repeatability over {scatter['samples']} frames, "
                     f"XY std {scatter['lateral_std_m'] * 1000:.3f} mm, "
                     f"Z std {scatter['vertical_std_m'] * 1000:.3f} mm")
    return ". ".join(parts) + "." if len(parts) > 1 else error


def _images(session, job, observations):
    """Historical RGB is diagnostic only. Never load it as a live fact or a new reading."""
    if not image_upload_allowed(job, session.cell):
        return []
    root = (Path(session.library).parent / "keyframes" / job["id"]).resolve()
    frames = session.recovery_frames.get(job["id"], {})
    images = {}
    for phase, item in observations:
        if not isinstance(item, dict):
            continue
        frame_id, camera = item.get("frame_id"), item.get("camera")
        if not isinstance(frame_id, str) or not frame_id or not camera or frame_id in images:
            continue
        frame = frames.get(frame_id, {})
        rgb = frame.get("rgb") if (frame.get("camera") == camera
                                  and frame.get("calibration_version") == session.cell.revision
                                  and frame.get("last_action_id") == item.get("last_action_id")) else None
        if rgb is None and isinstance(item.get("keyframe_path"), str):
            try:
                path = Path(item["keyframe_path"]).resolve()
                if path.parent != root or path.suffix != ".npz":
                    continue
                with np.load(path, allow_pickle=False) as archive:
                    meta = json.loads(str(archive["metadata_json"]))
                    if (meta.get("frame_id") != frame_id or meta.get("camera") != camera
                            or meta.get("calibration_version") != session.cell.revision
                            or meta.get("last_action_id") != item.get("last_action_id")):
                        continue
                    rgb = archive["rgb"]
            except (OSError, KeyError, TypeError, ValueError, EOFError):
                continue
        if isinstance(rgb, np.ndarray) and rgb.ndim == 3 and rgb.shape[2] == 3:
            images[frame_id] = dict(id=frame_id, phase=phase, camera=camera, rgb=rgb)
    return list(images.values())


def review(session, advisor, job, retryable):
    """A review may request one fresh observation. Only E can produce a verified fact."""
    failure = job["failure"]
    path = path_of(job)
    actions = [row for row in session.log.actions(job["id"])
               if row["path"] == path or row["path"].startswith(path + ".")]
    stages = job.get("manipulation", {})
    before = [{k: v for k, v in s["before_lift"].items() if k != "tracking_features"} for key, s in stages.items()
              if (key == path or key.startswith(path + ".")) and "before_lift" in s]
    observations = [("before_lift", item) for item in before]
    obs = failure.get("observation") or {}
    assessment = obs.get("grasp_assessment") if isinstance(obs, dict) else None
    latest = obs.get("latest_observation", obs) if isinstance(obs, dict) else {}
    observations += [("initial", failure.get("initial_observation")), ("latest", latest)]
    from harness.grasp.grasp_recovery import pending_close
    close = pending_close(session, job) if not assessment else None
    history = dict(recovery_review=dict(path=path, read_only=True, can_retry_observation=retryable),
                   failure=deepcopy(failure), actions=actions, reason=job["reason"],
                   operator_update=deepcopy(job.get("operator_update")),
                   operator_localization=deepcopy(job.get("operator_localization")),
                   parameter_overrides=deepcopy(job.get("parameter_overrides", [])),
                   holding_decisions=deepcopy(job.get("holding_decisions", {})),
                   grasp_baselines=deepcopy(job.get("grasp_baselines", {})),
                   before_lift=deepcopy(before), repairs=deepcopy(job.get("repairs", {})),
                   image_upload_allowed=image_upload_allowed(job, session.cell))
    history["current_task_summary"] = current_summary(job)
    charge_request(job, "repair")
    session._checkpoint(job)
    try:
        history["images"] = _images(session, job, observations)
        history["human_advice"] = active_advice(job)
        if policy := active_policy(session.catalog, job):
            history["operator_tool_policy"] = policy
        allowed = []
        if close or isinstance(assessment, dict) and assessment.get("assessment") in ("visual_only", "inconclusive"):
            from harness.grasp.holding_reports import observation_tools
            from harness.planner.planning_context import capability_index
            allowed = observation_tools(session, job)
            history.update(roles=session.cell.inventory.resolve_roles(),
                           remaining=deepcopy(job["steps"][job["position"]+1:]),
                           observation_tools=capability_index(allowed))
        history["progress"] = reasoning(job, review_only=True)
        session.log.event(job["id"], "reasoning_request", **history["progress"],
                          attached_image_ids=[item["id"] for item in history["images"]],
                          image_upload_allowed=history["image_upload_allowed"])
        record = suggestions.attach(session, job, history, "diagnosis", allowed)
        if record and record["tokens"]:
            session._checkpoint(job)
        task = deepcopy(job["task"])
        started = monotonic()
        if isinstance(advisor, ModelPlanner):
            result = advisor.model(english_prompt(
                "Review the failed operation and the local recovery evidence only. Distinguish completed "
                "actions from missing observations. Explain the failing measurement and its own tolerance. "
                "Give priority to visual tracking of the same object across fresh images and measured TCP "
                "motion over an isolated effort reading. A saved pre-lift image is historical. "
                "Do not replace a plan, change a setting, declare task success or request motion. "
                "Return JSON {advice: string, retry_observation: boolean}. For an uncertain grasp with a "
                "latest image you may also return visual_grasp ('held', 'not_held' or 'uncertain') and "
                "frame_id of that image. For a positive visual report, observation_steps may contain "
                "independent read-only destination observations with tool, args and as from observation_tools. "
                "Use the latest confirmed destination and human guidance. No repeated grasp "
                "or lift. Request a fresh observation only if permitted and useful."), dict(task=task, history=history))
        else:
            result = advisor.plan(task, session.search(), session.cell.inventory, history)
        suggestions.record_choice(session, job, record, result, advisor, started)
        if not isinstance(result, dict):
            raise ValueError("Expected a review object")
        advice = result.get("advice") or result.get("question")
        report = dict(advice=advice if isinstance(advice, str) else "",
                      retry_observation=retryable and result.get("retry_observation") is True)
        verdict = result.get("visual_grasp")
        frame = result.get("frame_id")
        from harness.grasp.holding_reports import pending_path
        stage = stages.get(pending_path(job), {}) if assessment else {}
        matching_lift = (isinstance(assessment, dict) and assessment == stage.get("latest_assessment")
                         and assessment.get("action_id") == stage.get("lift", {}).get("action_id")
                         and assessment.get("review_frame_id") == frame
                         and assessment.get("assessment") in ("visual_only", "inconclusive"))
        matching_close = (close and isinstance(obs, dict) and obs.get("arm") == close["arm"]
                          and obs.get("target") == close["target"] and "ambiguous_grasp" in obs.get("gaps", []))
        action_id = assessment["action_id"] if matching_lift else close["action_id"] if matching_close else None
        if (action_id and isinstance(frame, str) and frame and frame == latest.get("frame_id")
                and action_id == latest.get("last_action_id") == session.log.latest_action(job["cell"])
                and frame in session.recovery_frames.get(job["id"], {})
                and any(i["phase"] == "latest" and i["id"] == frame for i in history["images"])
                and verdict in ("held", "not_held", "uncertain")):
            report.update(visual_grasp=verdict, frame_id=frame, action_id=action_id)
            if verdict == "held" and isinstance(result.get("observation_steps"), list):
                report["observation_steps"] = result["observation_steps"]
    except Exception as exc:
        report = dict(error=f"{type(exc).__name__}: {exc}", retry_observation=False)
    failure["review"] = report
    session.log.event(job["id"], "recovery_review", path=path, **report)
    session._checkpoint(job)
    return report
