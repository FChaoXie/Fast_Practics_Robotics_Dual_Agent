"""Recover an existing visual identity on one live RGB-D frame, without authorizing actions."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np

from harness.operator.directives import active_policy, conflict
from harness.perception import vision
from harness.perception.models.sam3_prompt import PromptTooLong
from harness.perception.instance_fusion import describe_instance, find_instance
from harness.planner.advice import active_advice, operator_instruction
from harness.planner.planning import ModelPlanner, english_prompt, readonly_reply
from harness.planner.progress import BudgetSpent
from harness.runtime.journal import ActionInterrupted, MotionLocked, Unresolved, compact

_reviewer = ContextVar("instance_reviewer", default=None)
_STOPS = (ActionInterrupted, MotionLocked, Unresolved, BudgetSpent)


@contextmanager
def instance_reviewer(advisor):
    """Use only the advisor chosen for this execution. Never initialize a provider in E."""
    token = _reviewer.set(advisor)
    try:
        yield
    finally:
        _reviewer.reset(token)


def appearance(frame, mask):
    try:
        return describe_instance(frame, mask)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, cv2.error):
        return None


def _legacy_appearance(ctx, target, frame):
    """An old review image can describe a part, but can never supply a current measurement."""
    job = ctx.job
    root = Path(ctx.session.library).parent / "sam3" / job["id"]
    for stage in job.get("manipulation", {}).values():
        before = stage.get("before_lift", {})
        if (before.get("target") != target or before.get("camera") != frame["camera"]
                or before.get("calibration_version") != ctx.cell.revision or not before.get("frame_id")
                or before.get("gaps") or not before.get("bbox_px")):
            continue
        for path in root.glob("*/metadata.json"):
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
                if (meta.get("job_id") != job["id"] or meta.get("target") != target["target"]
                        or any(meta.get(k) != before[k] for k in ("camera", "frame_id", "calibration_version"))
                        or meta.get("gaps")):
                    continue
                index = meta.get("selected_index")
                if type(index) is not int or index < 0 or index != before.get("selection", {}).get("selected_index"):
                    continue
                rgb = cv2.imread(str(path.with_name("original.png")))
                mask = cv2.imread(str(path.with_name(f"mask_{index:03d}.png")), cv2.IMREAD_GRAYSCALE)
                if rgb is None or mask is None or rgb.shape[:2] != mask.shape:
                    continue
                stats = vision.mask_stats(mask)
                if any(stats[k] != before.get(k) for k in ("bbox_px", "pixels", "centroid_px")):
                    continue
                return appearance({"rgb": rgb[:, :, ::-1].copy()}, mask != 0)
            except (OSError, ValueError, TypeError, KeyError, AttributeError, cv2.error):
                continue


def _live(ctx, frame):
    session = ctx.session
    return (not frame.get("stale") and not frame.get("gaps") and frame.get("pose_source") != "supplied_snapshot"
            and frame.get("calibration_version") == ctx.cell.revision
            and session._latest_exposures.get(frame["camera"]) == frame["frame_id"]
            and frame.get("last_action_id") == (session.log.latest_action(ctx.cell.id) or "")
            and not session.log.outstanding(ctx.cell.id) and not session.log.motion_lock(ctx.cell.id)
            and not session.log.load(ctx.job["id"])["signal"])


def _review(ctx, frame, target, box, diagnostics, *, candidates=None, allow_box=False):
    """R selects an existing measurement or pixels. It never supplies coordinates or holding."""
    from harness.planner.observation_policy import OBSERVATION_POLICY
    from harness.resilience import recovery
    from harness.skills.compat_tools import image_upload_allowed
    advisor = _reviewer.get()
    session, job = ctx.session, ctx.job
    if (not isinstance(advisor, ModelPlanner) or not image_upload_allowed(job, ctx.cell)
            or getattr(session, "_independent_observations", False) or not _live(ctx, frame)
            or ctx.path.startswith("direct") or job["position"] >= len(job["steps"])):
        return
    step = job["steps"][job["position"]]
    incident = recovery.make_failure(job, session.catalog, step, "instance_relocalization_required", None,
                                     preview=True)
    used, caps = recovery.repair_state(job, session.catalog, incident)
    if not recovery.can_repair(used, caps, "model"):
        return
    fid = frame["frame_id"]
    history = dict(instance_review=dict(**target, frame_id=fid, camera=frame["camera"],
                                        projected_box_xyxy=box, diagnostic=compact(diagnostics)),
                   human_advice=active_advice(job), operator_tool_policy=active_policy(session.catalog, job),
                   operator_instruction=operator_instruction(job), read_only=True, image_upload_allowed=True,
                   images=[dict(id=fid, frame_id=fid, camera=frame["camera"], rgb=frame["rgb"].copy())])
    scope = ctx.search_scope or {}
    history["instance_review"].update(target_id=scope.get("target_id"), feature=scope.get("feature", "center"))
    regions = (ctx.region_context or {}).get("regions")
    if regions and regions.get("frame_id") == fid:
        history["instance_review"]["regions"] = deepcopy(regions)
    if candidates:
        history["instance_review"]["candidates"] = compact(candidates)
    from harness.planner import request_log
    response = ""
    if candidates:
        response = ("Choose one current measured candidate only if its visible feature matches this instance. "
                    "Return {same_instance:true, instance_id, frame_id, evidence_id}. ")
    if allow_box:
        response += ("For a different visible region, return "
                     "{same_instance:true, instance_id, frame_id, box_xyxy:[x1,y1,x2,y2]} with a tight "
                     "end-exclusive box in original pixels. ")
    prompt = english_prompt(OBSERVATION_POLICY + "\n" +
        "Latest human instructions take precedence. Identify only the specified original instance on this "
        "fresh image. A projection predicts where to look and may include fingers, other parts or background. "
        "Use visible boundaries. If uncertain return {same_instance:false}. " + response +
        "Never infer holding, authorize actions or supply depth or a pose.")
    try:
        with request_log.attempt(session, job, "repair", history, purpose="instance_review", model=advisor.model):
            used["model"] += 1
            job["replans"] = job.get("replans", 0) + 1
            session._checkpoint(job)
            answer = readonly_reply(advisor.model, prompt, dict(task=request_log.task_view(job), history=history))
    except _STOPS:
        raise
    except Exception as exc:
        ctx.event("instance_review_failed", frame_id=fid, error=type(exc).__name__)
        return
    if (not isinstance(answer, dict) or answer.get("same_instance") is not True
            or answer.get("frame_id") != fid or answer.get("instance_id") != target["instance_id"]
            or not _live(ctx, frame)):
        return
    if candidates and "evidence_id" in answer:
        key = answer.get("evidence_id")
        if isinstance(key, str) and key in candidates:
            return key
        return
    if not allow_box or not box:
        return
    region = answer.get("box_xyxy")
    h, w = frame["rgb"].shape[:2]
    if (isinstance(region, list) and len(region) == 4 and all(type(x) is int for x in region)
            and 0 <= region[0] < region[2] <= w and 0 <= region[1] < region[3] <= h
            and max(region[0], box[0]) < min(region[2], box[2])
            and max(region[1], box[1]) < min(region[3], box[3])):
        return region


def _surfaces(ctx, frame):
    """Turn current depth-relief proposals into measured surfaces for a possible R selection."""
    from harness.perception.visual_candidates import _depth_relief
    from harness.perception.instance_fusion import _support
    regions = (ctx.region_context or {}).get("regions") or {}
    proposals = {tuple(c["box_xyxy"]) for c in regions.get("candidates", ())
                 if c["method"] == "depth_relief"}
    if (not proposals or regions.get("frame_id") != frame["frame_id"]
            or not isinstance(_reviewer.get(), ModelPlanner)
            or getattr(ctx.session, "_independent_observations", False)):
        return {}, {}
    measurements, masks = {}, {}
    depth = np.asarray(frame["depth"])
    focal = min(np.diag(frame["K"])[:2])
    for (x, y, w, h), _, local in _depth_relief(depth, keep_support=True):
        bounds = (x, y, x+w, y+h)
        if bounds not in proposals:
            continue
        crop = depth[y:y+h, x:x+w]
        median = vision.depth_stats(crop, local)["median_m"]
        if not median or not _support(crop, local, focal, median):
            continue
        mask = np.zeros_like(depth, dtype=bool)
        mask[y:y+h, x:x+w] = local
        point = np.median(vision.point_cloud(frame, mask), axis=0)
        key = f"surface_{len(masks)}"
        measurements[key] = dict(box_xyxy=list(bounds), point_camera_m=point.tolist(),
                                 **vision.depth_stats(depth, mask))
        masks[key] = mask
        if len(masks) == len(proposals):
            break
    return measurements, masks


def _alternative(ctx, frame, target, reference, box, failure):
    if not _live(ctx, frame):
        return
    camera = frame["camera"]
    descriptions = reference.setdefault("appearances", {})
    if camera not in descriptions and reference.get("arm"):
        saved = _legacy_appearance(ctx, target, frame)
        if saved:
            descriptions[camera] = saved
    source = dict(reference, appearance=descriptions.get(camera))
    mask, info = find_instance(frame, source, box)
    method = "local"
    if mask is None:
        candidates, masks = _surfaces(ctx, frame)
        if not candidates and not box:
            return
        reviewed = _review(ctx, frame, target, box, info, candidates=candidates, allow_box=bool(box))
        if isinstance(reviewed, str):
            mask, method = masks[reviewed], "reviewed_surface"
            info = dict(methods=["depth_relief", "depth_support", "model_review"],
                        evidence_id=reviewed, gaps=[])
        elif reviewed is not None:
            method = "model_assisted"
            mask, info = find_instance(frame, source, box, reviewed_box=reviewed)
    valid = mask is not None and not info.get("gaps") and _live(ctx, frame)
    ctx.event("instance_recovery", method=method, target=target, frame_id=frame["frame_id"],
              camera=camera, primary_gaps=failure, diagnostic=info, accepted=valid)
    if not valid:
        return
    mask = vision.binary_mask(mask, frame["depth"].shape)
    if not mask.any() or not vision.depth_stats(frame["depth"], mask)["valid_pixels"]:
        return
    # Carry forward appearance only. Never propagate a reviewed box or use the TCP as an observation.
    if not source.get("appearance"):
        descriptor = appearance(frame, mask)
        if descriptor:
            descriptions[camera] = descriptor
    return dict(masks=[mask], gaps=[], selection=dict(selected_index=0, reason=method,
                methods=info.get("methods", []), primary_gaps=failure))


def segment_policy(ctx, frame, reference, box):
    """Apply binding method and target choices even if another result is already available."""
    job, catalog = ctx.job, ctx.session.catalog
    args = dict(frame=frame, target=reference["target"], box_xyxy=box, threshold=reference["threshold"])
    policy = active_policy(catalog, job)
    target_id = (ctx.search_scope or {}).get("target_id")
    blocked = conflict(catalog, job, "segment", args=args, target_id=target_id)
    spec = catalog.specs.get("segment")
    disabled = not spec or "segment" in policy.get("disabled_tools", ())
    # Explicit method/target requirements remain binding. Disabling SAM alone permits other methods.
    effect = spec.effect if spec else "semantic_masks"
    required = (policy.get("required_tools", {}).get(effect) == "segment"
                or not disabled and policy.get("required_methods", {}).get("segment")
                or policy.get("required_targets", {}).get(effect) and blocked)
    if blocked and (not disabled or required):
        raise ValueError(blocked)
    return args, disabled, required


def match_instance(ctx, frame, target, reference, box):
    """Keep the original segment child slot stable even when the provider is disabled."""
    job = ctx.job
    args, disabled, required = segment_policy(ctx, frame, reference, box)
    previous = job.get("failure_origin")
    stamp = getattr(ctx.session, "_read_stamp", None)
    if box is None:
        ctx.child += 1
        result = dict(gaps=["projection_unavailable"])
    elif disabled:
        ctx.child += 1
        result = dict(gaps=["segment_disabled"])
    else:
        try:
            result = ctx.call("segment", **args)
        except (*_STOPS, PromptTooLong):
            raise
        except Exception as exc:
            if required or str(exc).startswith(("operator_policy:", "stale_observation:")):
                raise
            result = dict(gaps=["segment_unavailable"], detail=f"{type(exc).__name__}: {exc}"[:200])
    gaps = result.get("gaps", [])
    if not gaps:
        index = result.get("selection", {}).get("selected_index", 0 if len(result.get("masks", [])) == 1 else None)
        if index is not None and vision.depth_stats(frame["depth"], result["masks"][index])["valid_pixels"]:
            return result
        gaps = ["ambiguous_instance" if index is None else "missing_sensor_point"]
    if (required or not set(gaps) <= {"projection_unavailable", "segment_unavailable", "segment_disabled", "target_not_found",
                                      "ambiguous_instance", "missing_sensor_point", "no_valid_candidates"}
            or job["task"].get("budget", {}).get("max_read_methods", 4) < 2):
        return result
    job.pop("failure_origin", None)
    if previous is not None:
        job["failure_origin"] = previous
    ctx.session._read_stamp = stamp
    try:
        recovered = _alternative(ctx, frame, target, reference, box, gaps)
    except _STOPS:
        raise
    except Exception as exc:
        ctx.event("instance_recovery_error", frame_id=frame["frame_id"], detail=f"{type(exc).__name__}: {exc}"[:200])
        recovered = None
    if recovered:
        if job.get("search_recovery", {}).get("frame_id") == frame["frame_id"]:
            job.pop("search_recovery", None)
        return recovered
    # An inconclusive visual fit must leave a completed closure eligible for remeasurement.
    result["gaps"] = ["target_not_found"] if gaps == ["target_not_found"] else ["instance_relocalization_required"]
    result["primary_gaps"] = gaps
    return result
