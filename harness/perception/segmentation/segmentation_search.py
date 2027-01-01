"""Search a single exposure, keeping every mask in the original camera grid."""
import numpy as np

from harness.planner.advice import is_memory_module, record_search, search_hint, target_aliases
from harness.perception.segmentation.segmentation_candidates import evaluate_candidates, search_roi
from harness.perception.segmentation.segmentation_review import record_segmentation
from harness.perception.vision import mask_stats
from harness.perception.models.sam3_prompt import PromptTooLong, short_prompt


def _focus_roi(candidate, roi):
    """Pad a proposed box by one eighth on each side, inside the advised view."""
    x, y, w, h = candidate["bbox_px"]
    dx, dy = max(1, round(w / 8)), max(1, round(h / 8))
    return (max(roi[0], x - dx), max(roi[1], y - dy),
            min(roi[2], x + w + dx), min(roi[3], y + h + dy))


def segment_once(ctx, frame, target, prompt, threshold, predict, *, roi=None, reference=None, box=None,
                 direction=None, purpose="target", advice_id=None):
    """One prompt and threshold, including the existing contrast retry when necessary."""
    view = frame
    if box is not None:
        height, width = frame["rgb"].shape[:2]
        if (roi is not None or not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(n) is not int for n in box)
                or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
            raise ValueError("box_xyxy must be [x1,y1,x2,y2] in original image pixels, without a crop")
        view = dict(frame, sam3_box_xyxy=tuple(box))
    if roi is not None:
        x1, y1, x2, y2 = roi
        # Only the crop goes to the RGB predictor. Do not attach full-frame depth or K.
        view = {"rgb": np.ascontiguousarray(frame["rgb"][y1:y2, x1:x2])}
    try:
        prompt, budget = short_prompt(prompt, boxed=box is not None)
        (raw, scores, method, enhanced), cached = predict(view, prompt, threshold, roi)
    except PromptTooLong as exc:
        if ctx is not None:
            ctx.event("sam3_prompt", path=ctx.path, status="prompt_too_long", limit=exc.limit,
                      original_tokens=exc.length, attempts=exc.attempts, frame_id=frame.get("frame_id"))
        raise
    masks = []
    for small in raw:
        if roi is None:
            mask = small.copy()
        else:
            mask = np.zeros(frame["rgb"].shape[:2], dtype=bool)
            mask[y1:y2, x1:x2] = small
        masks.append(mask)
    scores = [float(score) for score in scores]
    objects = [dict(index=i, score=scores[i], **mask_stats(mask)) for i, mask in enumerate(masks)]
    selection = evaluate_candidates(frame, masks, scores, target,
                                    reference_mask=reference, direction=direction, roi=roi, box=box)
    gaps = [] if masks else ["target_not_found"]
    if purpose == "reference" and len(masks) != 1:
        gaps = ["reference_ambiguous" if masks else "reference_not_found"]
        selection.update(selected_index=None, reason=gaps[0])
    elif masks and selection["selected_index"] is None and (
            direction or reference is not None or box is not None
            or (getattr(ctx, "search_scope", None) or {}).get("target_id")):
        # A task step referring to one physical target must resolve its identity.
        # A standalone, untargeted enumeration can still inspect every candidate.
        gaps = [selection["reason"]]
    result = dict(camera=frame.get("camera"), frame_id=frame.get("frame_id"), target=target,
                  prompt=prompt, purpose=purpose, roi_xyxy=roi, box_xyxy=box, direction=direction, advice_id=advice_id,
                  masks=masks, scores=scores, objects=objects, selection=selection,
                  segment_method=method, gaps=gaps)
    if budget:
        result["prompt_budget"] = budget
        if ctx is not None:
            ctx.event("sam3_prompt", path=ctx.path, status="shortened", frame_id=frame.get("frame_id"), **budget)
    if ctx is not None:
        record_segmentation(ctx, frame, result, threshold, enhanced, cached)
    return result


def search(ctx, frame, target, threshold, predict, *, box_xyxy=None):
    """Use camera-specific advice first. Never transfer an image direction between views."""
    job = ctx.job if ctx is not None else {}
    hint = search_hint(job, target, frame.get("camera")) if box_xyxy is None else None
    aliases = target_aliases(target)
    vocabulary = job.get("search_vocabulary", {})
    for key, names in vocabulary.get("targets", {}).items():
        if isinstance(names, list) and target in [key, *names]:
            aliases = [key, *names, *aliases]
            break
    attempts = []
    advice_id = hint["advice_id"] if hint else None

    def run(label, prompt, *, cutoff=threshold, **options):
        result = segment_once(ctx, frame, label, prompt, cutoff, predict, advice_id=advice_id, **options)
        attempts.append(dict(prompt=result["prompt"], purpose=result["purpose"], threshold=cutoff,
                             roi_xyxy=result["roi_xyxy"], instances=len(result["masks"]),
                             selected_index=result["selection"]["selected_index"], reason=result["selection"]["reason"]))
        return result

    def finish(result):
        index = result["selection"]["selected_index"]
        # Publish only the final target. The reference and any low-threshold
        # proposals are intermediate search results and have no public binding.
        result["selected_mask"] = result["masks"][index] if index is not None else None
        result["selected_object"] = result["objects"][index] if index is not None else None
        result["selection_status"] = ("selected" if index is not None else
                                      "ambiguous" if "ambiguous" in result["selection"]["reason"] else "missing")
        result["attempts"] = attempts
        if result["gaps"]:
            result["next_observation"] = ("Clarify the reference object or change the viewpoint." if result["gaps"][0].startswith("reference_")
                                          else "Change the viewpoint or ask for an annotation before trying this search again.")
        if ctx is not None:
            summary = {k: result[k] for k in ("camera", "frame_id", "prompt", "roi_xyxy", "box_xyxy", "gaps")}
            summary["selected_index"] = result["selection"]["selected_index"]
            summary["selection_status"] = result["selection_status"]
            record_search(job, hint, summary)
            ctx.event("sam3_search", path=ctx.path, target=target, threshold=threshold,
                      advice_id=advice_id, attempts=attempts, **summary)
        return result

    if box_xyxy is not None:
        return finish(run(target, target, box=box_xyxy))
    reference = direction = roi = None
    goal = job.get("task", {}).get("goal", "").casefold()
    # Compare a loose module against the board in assembly tasks, even before a hint.
    if hint or (is_memory_module(target) and ("motherboard" in goal or "主板" in goal)):
        anchor = hint["reference"] if hint else "computer motherboard"
        found = run(anchor, anchor, purpose="reference")
        if not found["gaps"]:
            reference = found["masks"][0]
        if hint:
            if reference is None:
                # The search did not run. Never return the reference as a target mask.
                return finish(dict(found, target=target, purpose="target", masks=[], scores=[], objects=[],
                                   selection=dict(selected_index=None, reason=found["gaps"][0], candidates=[])))
            direction = hint["direction"]
            roi = search_roi(reference, direction)
            aliases = hint["aliases"] + aliases

    prompts = {}
    for text in [target, *aliases]:
        prompts.setdefault(text.strip().casefold(), text)
    for prompt in prompts.values():
        result = run(target, prompt, roi=roi, reference=reference, direction=direction)
        # An identity conflict needs another observation, not a more permissive synonym.
        if result["masks"]:
            break
    if hint and not result["masks"] and threshold == .5:
        # A weak hypothesis can point the camera search at a smaller crop. It
        # must never reach callers as an instance, mask, depth or grasp point.
        diagnostic = "RAM module" if is_memory_module(target) else hint["target"]
        proposal = run(target, diagnostic, cutoff=.1, purpose="proposal", roi=roi,
                       reference=reference, direction=direction)
        index = proposal["selection"]["selected_index"]
        if index is not None:
            focus = _focus_roi(proposal["objects"][index], roi)
            if focus != roi:
                prompt = "RAM" if is_memory_module(target) else target
                result = run(target, prompt, roi=focus, reference=reference, direction=direction)
    return finish(result)
