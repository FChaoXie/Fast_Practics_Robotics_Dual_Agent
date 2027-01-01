"""Frame-based SAM3 and LingBot-Depth adapters. Model imports happen on demand."""
from __future__ import annotations

from functools import cached_property, lru_cache, partial
import os
from pathlib import Path
import sys
from threading import RLock

import cv2
import numpy as np

from harness.perception import vision
from harness.perception.models.sam3_prompt import PromptTooLong, short_prompt
from harness.runtime.cell import ROOT
from harness.skills.compat_tools import stage_search_failure
from harness.resilience.search_recovery import recover_search
from harness.perception.segmentation.segmentation_search import search


def _model_root():
    return Path(os.environ.get("HARNESS_MODEL_ROOT", ROOT / "models"))


def _device(torch):
    return os.environ.get("HARNESS_VISION_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


class Sam3:
    """Transformers predictor backed only by the local SAM3 directory."""

    @cached_property
    def components(self):
        path = _model_root() / "sam3"
        for file in ("model.safetensors", "config.json", "processor_config.json", "tokenizer.json"):
            if not (path / file).is_file():
                raise FileNotFoundError(path / file)
        import torch
        from transformers import Sam3Model, Sam3Processor

        processor = Sam3Processor.from_pretrained(path, local_files_only=True)
        model = Sam3Model.from_pretrained(path, local_files_only=True, use_safetensors=True)
        return processor, model.eval().to(_device(torch))

    def __call__(self, frame, target, threshold):
        target, _ = short_prompt(target, boxed=frame.get("sam3_box_xyxy") is not None)
        processor, model = self.components
        import torch
        from PIL import Image

        image = Image.fromarray(frame["rgb"])
        box = frame.get("sam3_box_xyxy")
        prompts = {} if box is None else dict(input_boxes=[[list(box)]], input_boxes_labels=[[1]])
        with torch.inference_mode():
            inputs = processor(images=image, text=target, return_tensors="pt", **prompts).to(model.device)
            # Verify the exact tensor in case the installed processor adds further tokens.
            if "input_ids" in inputs:
                config = model.config
                limit = getattr(config, "detector_config", config).text_config.max_position_embeddings
                length = inputs["input_ids"].shape[-1]
                if length > limit:
                    raise PromptTooLong(length, limit, [dict(prompt=target[:256], tokens=length)])
            result = processor.post_process_instance_segmentation(
                model(**inputs), threshold=threshold, target_sizes=[(image.height, image.width)]
            )[0]
        # Transformers 5.3 returns already thresholded masks as torch.long.
        masks = result["masks"].detach().cpu().numpy()
        scores = result["scores"].detach().float().cpu().tolist()
        return _binary_masks(masks, len(scores), image.height, image.width), scores


def _binary_masks(masks, count, height, width):
    """Accept binary instance masks only, never logits or class labels."""
    if masks.shape == (count, 1, height, width):
        masks = masks[:, 0]
    # With zero detections Transformers skips interpolation to the input size.
    if count == 0 and masks.ndim == 3 and masks.shape[0] == 0:
        return np.empty((0, height, width), dtype=bool)
    if masks.shape != (count, height, width) or masks.dtype.kind not in "biu":
        raise ValueError("expected binary SAM3 masks on the input pixel grid")
    if masks.dtype != bool and np.any((masks != 0) & (masks != 1)):
        raise ValueError("expected only 0/1 in SAM3 masks")
    return masks.astype(bool, copy=False)


def _intrinsics(frame):
    """MDM consumes normalized intrinsics. The camera retains its pixel-space K."""
    if frame.get("K") is None:
        return None
    height, width = frame["rgb"].shape[:2]
    return np.asarray(frame["K"], dtype=np.float32) / np.array([[width], [height], [1]], dtype=np.float32)


def _metres(depth):
    z = np.asarray(depth, dtype=np.float32)
    return np.where(np.isfinite(z) & (z > 0), z, np.float32(0))


def _inputs(frame, *, depth=False):
    rgb = np.asarray(frame["rgb"])
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 2:
        raise ValueError("expected a non-empty RGB uint8 frame")
    clean = dict(frame, rgb=np.ascontiguousarray(rgb))
    if depth and frame.get("depth") is not None:
        z = np.asarray(frame["depth"])
        if z.shape != rgb.shape[:2] or z.dtype.kind != "f":
            raise ValueError("expected registered floating-point depth in metres")
        clean["depth"] = np.ascontiguousarray(_metres(z))
    if depth and frame.get("K") is not None:
        k = np.ascontiguousarray(frame["K"], dtype=np.float32)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k[2], [0, 0, 1])):
            raise ValueError("invalid RGB-D camera intrinsics")
        clean["K"] = k
    return clean


def _segment(segmenter, frame, target, threshold):
    """Retry weak contrast once, preserving the pixel grid and the original threshold."""
    clean = _inputs(frame)
    if not isinstance(target, str) or not target.strip() or not 0 < threshold < 1:
        raise ValueError("expected a text target and 0 < threshold < 1")
    rgb = clean["rgb"]
    enhanced = None
    method = "sam3"
    masks, scores = segmenter(clean, target, threshold)
    if not len(scores) and not len(masks):
        lo, hi = np.percentile(rgb, (2, 98))
        if 0 < hi - lo < 255:
            enhanced = np.clip((rgb.astype(np.float32) - lo) * (255 / (hi - lo)), 0, 255).astype(np.uint8)
            masks, scores = segmenter(dict(clean, rgb=enhanced), target, threshold)
            method = "contrast"
    masks = [np.asarray(mask) for mask in masks]
    scores = np.asarray(scores, dtype=float)
    if (scores.shape != (len(masks),) or not np.isfinite(scores).all()
            or np.any(scores < threshold) or np.any(scores > 1)
            or any(mask.shape != rgb.shape[:2] or mask.dtype != bool or not mask.any() for mask in masks)):
        raise ValueError("invalid segmentation predictions")
    return masks, scores, method, enhanced


def _fill_holes(raw, max_range_m=0.005):
    """One pass over interior holes. Four original neighbours must agree."""
    out = raw.copy()
    neighbours = [raw[:-2, 1:-1], raw[2:, 1:-1], raw[1:-1, :-2], raw[1:-1, 2:]]
    low = np.minimum.reduce(neighbours)
    use = (raw[1:-1, 1:-1] == 0) & (low > 0) & (np.maximum.reduce(neighbours) - low <= max_range_m)
    out[1:-1, 1:-1][use] = np.mean(neighbours, axis=0)[use]
    return out


def _refine(refiner, frame):
    clean = _inputs(frame, depth=True)
    raw = clean.get("depth")
    if raw is None:
        raw = np.zeros(clean["rgb"].shape[:2], dtype=np.float32)
    try:
        z = np.asarray(refiner(clean))
        if z.shape != raw.shape or z.dtype.kind != "f":
            raise ValueError("invalid model depth shape or type")
        z = _metres(z)
        if not z.any() or ((raw == 0).any() and not z[raw == 0].any()):
            raise ValueError("no missing depth filled")
    except (RuntimeError, ImportError, OSError, ValueError) as exc:
        # Expose partial evidence to the advisor, never silently substitute it for the model.
        estimate = _fill_holes(raw)
        method = "local_holes" if np.any(estimate > raw) else "raw"
        return estimate, method, f"depth_incomplete:{type(exc).__name__}"
    return np.where(z > 0, z, raw), "lingbot_depth", None


def _points(view, mask):
    try:
        return vision.point_cloud(view, mask), "point_cloud"
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        # Only the rectified pinhole model can use K^-1 directly.
        if view.get("K") is None or (view.get("D") is not None and np.any(view["D"])):
            raise
        v, u = np.nonzero(mask & (view["depth"] > 0))
        rays = np.linalg.solve(view["K"], np.vstack((u, v, np.ones_like(u))))
        return rays.T * view["depth"][v, u, None], "ray_projection"


def _single_frame_tokens(_module, inputs):
    """A one-frame batch has one attention block, needing no block-diagonal mask."""
    tokens, = inputs
    if isinstance(tokens, list):
        if len(tokens) != 1:
            raise ValueError("expected one RGB-D frame")
        return (tokens[0],)


class LingBotDepth:
    """Use the upstream MDM v2 implementation and an on-disk checkpoint."""

    @cached_property
    def model(self):
        import torch

        source = str(ROOT / ".vendor" / "lingbot-depth")
        if source not in sys.path:
            sys.path.append(source)
        from mdm.model.v2 import MDMModel
        from mdm.model.dinov2_rgbd.layers.block import XFORMERS_AVAILABLE

        path = _model_root() / "lingbot-depth" / "model.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        model = MDMModel.from_pretrained(str(path), local_files_only=True).eval().to(_device(torch))
        if model.device.type == "cpu" or not XFORMERS_AVAILABLE:
            # Use upstream dense SDPA after depth tokens have already been filtered.
            model.enable_pytorch_native_sdpa()
            model.encoder.backbone.blocks[0].register_forward_pre_hook(_single_frame_tokens)
        return model

    def __call__(self, frame):
        import torch

        model = self.model
        device = model.device
        rgb = np.ascontiguousarray(frame["rgb"])
        image = torch.tensor(rgb, dtype=torch.float32, device=device).permute(2, 0, 1) / 255
        raw = frame.get("depth")
        z = np.zeros(rgb.shape[:2], dtype=np.float32) if raw is None else _metres(raw)
        depth = torch.as_tensor(z, device=device)
        k = _intrinsics(frame)
        intrinsics = None if k is None else torch.as_tensor(k, device=device)[None]
        with torch.inference_mode():
            result = model.infer(image[None], depth_in=depth[None], intrinsics=intrinsics,
                                 use_fp16=device.type == "cuda" and torch.cuda.is_bf16_supported())
        return result["depth"].reshape(rgb.shape[:2]).float().cpu().numpy()


# Share weights, never observations, between task catalogs. Serialize loading
# and inference because the GPU and predictor instances are shared as well.
_model_lock = RLock()


@lru_cache(maxsize=1)
def _predictors(pid, root, device):
    return Sam3(), LingBotDepth()


def predict_local(op, frame=None, target=None, threshold=None, *, on_load_error=None):
    with _model_lock:
        sam, lingbot = _predictors(os.getpid(), _model_root().resolve(),
                                   os.getenv("HARNESS_VISION_DEVICE"))
        if op == "segment":
            return sam(frame, target, threshold)
        if op == "depth":
            return lingbot(frame)
        if op == "load":
            devices = {}
            for name, load in (("sam3", lambda: sam.components[1]),
                               ("lingbot-depth", lambda: lingbot.model)):
                try:
                    devices[name] = str(load().device)
                except Exception as exc:
                    if on_load_error is None:
                        raise
                    on_load_error(name, exc)
            return devices
        raise ValueError("unknown local vision operation")


def _predict(op, frame, target=None, threshold=None):
    from harness.perception.models.vision_service import request

    mode = os.getenv("HARNESS_VISION_SERVICE", "auto")
    if mode not in ("managed", "off", "auto", "required"):
        raise ValueError("HARNESS_VISION_SERVICE must be managed, auto, required or off")
    # A task injects its own managed predictor. One-off tools stay in process
    # when the caller exports managed globally.
    if mode in ("auto", "required"):
        result = request(_model_root(), op, frame, target, threshold)
        if result is not None:
            return result
        if mode == "required":
            raise RuntimeError("Start the local models with ./run.sh python -m tools.vision_server")
    return predict_local(op, frame, target, threshold)


def register(catalog, *, segmenter=None, refiner=None, predictor=None):
    """An injected segmenter returns (masks, scores). A refiner returns metric depth."""
    # These three tools share prediction caches. Replace them as a unit only
    # when the caller explicitly injects a new inference implementation.
    replace = any(provider is not None for provider in (segmenter, refiner, predictor))
    predictor = _predict if predictor is None else predictor
    segmenter = partial(predictor, "segment") if segmenter is None else segmenter
    refiner = partial(predictor, "depth") if refiner is None else refiner

    # Keep only two successful predictions (reference and target) on one
    # immutable snapshot. A frame ID alone is insufficient for replay data.
    snapshot = refined = None
    predictions = {}

    def select(frame):
        nonlocal snapshot, refined
        if snapshot is not frame:
            snapshot = frame
            predictions.clear()
            refined = None
        return {"camera": frame.get("camera"), "frame_id": frame.get("frame_id")}

    def predict(view, prompt, threshold, roi):
        key = (prompt, threshold, roi, view.get("sam3_box_xyxy"))
        if key in predictions:
            return predictions[key], True
        prediction = _segment(segmenter, view, prompt, threshold)
        if len(prediction[1]):
            if len(predictions) == 2:
                del predictions[next(iter(predictions))]
            predictions[key] = prediction
        return prediction, False

    @catalog.register("segment", "semantic_masks", context=True, replace=replace)
    def segment(ctx, frame, target, threshold=0.5, box_xyxy=None):
        """SAM3 text segmentation. Optional positive box [x1,y1,x2,y2] in original pixels.
        Use a short identifying noun phrase within the model's token limit including special tokens.
        Use selected_mask and selected_object for a unique target. Check selection_status and gaps.
        A selected boxed instance with measured depth, pose and calibration can provide instance_ref
        for find_object, pick_object, place_object and align_objects to relocalize on new frames.
        The masks, objects and scores arrays are local to this frame and candidate order may change.
        """
        if not isinstance(target, str) or not target.strip():
            raise ValueError("expected a text target")
        select(frame)
        try:
            result = search(ctx, frame, target, float(threshold), predict, box_xyxy=box_xyxy)
        except (RuntimeError, ImportError, OSError) as exc:
            gap = f"segment_incomplete:{type(exc).__name__}"
            stage_search_failure(ctx, frame, target, [gap])
            recover_search(ctx, frame, target, dict(selection=dict(selected_index=None, reason=gap)))
            raise
        recover_search(ctx, frame, target, result)
        if result["selection"]["selected_index"] is None:
            stage_search_failure(ctx, frame, target, result["gaps"] or [result["selection"]["reason"]])
        elif box_xyxy is not None:
            from harness.perception.active_view import register_instance
            register_instance(ctx, frame, result, float(threshold))
        return result

    @catalog.register("depth", "refined_depth", replace=replace)
    def depth(frame, target="", threshold=0.5):
        """LingBot-Depth RGB-D prediction in metres. Invalid predictions retain raw sensor depth."""
        nonlocal refined
        metadata = select(frame)
        prediction, method, error = refined if refined is not None else _refine(refiner, frame)
        if not error:
            refined = prediction, method, error
        raw = _metres(frame["depth"]) if frame.get("depth") is not None else np.zeros_like(prediction)
        filled = (raw == 0) & (prediction > 0)
        gaps = [error] if error else []
        if not raw.any():
            gaps.append("missing_sensor_depth")
        if not prediction.any():
            gaps.append("missing_depth")
        return dict(**metadata, depth=prediction.copy(), depth_method=method, filled_pixels=int(filled.sum()),
                    sensor_pixels=int(np.count_nonzero(raw)), gaps=gaps)

    @catalog.register("locate", "semantic_localization", context=True, kind="skill",
                      dependencies=("segment", "depth"), replace=replace)
    def locate(ctx, frame, target, threshold=0.5, box_xyxy=None):
        """Segment and refine one frame, optionally with its own original-pixel positive box.
        Check selection_status before using selected_object, selected_mask or instance_ref.
        Report each candidate's median 3D point where calibrated.
        """
        try:
            prompt = {} if box_xyxy is None else dict(box_xyxy=box_xyxy)
            instances = ctx.call("segment", frame=frame, target=target, threshold=threshold, **prompt)
        except PromptTooLong:
            raise
        except (RuntimeError, ImportError, OSError, ValueError) as exc:
            instances = dict(**select(frame), target=target, masks=[], scores=[], objects=[],
                             selected_object=None, selected_mask=None, selection_status="missing",
                             selection=dict(selected_index=None, reason="segment_incomplete", candidates=[]),
                             gaps=[f"segment_incomplete:{type(exc).__name__}"])
        estimate = ctx.call("depth", frame=frame)
        z = estimate["depth"]
        view = dict(frame, depth=z)
        raw = _metres(frame["depth"]) if frame.get("depth") is not None else np.zeros_like(z)
        for obj, mask in zip(instances["objects"], instances["masks"]):
            obj.update(vision.depth_stats(z, mask), point_camera_m=None)
            obj["sensor_measurement"] = vision.depth_stats(raw, mask)
            obj["raw_pixels"] = obj["sensor_measurement"]["valid_pixels"]
            obj["filled_pixels"] = obj["valid_pixels"] - obj["raw_pixels"]
            xyz, obj["projection_method"] = _points(view, mask)
            if len(xyz) >= 3:
                obj["point_camera_m"] = np.median(xyz, axis=0).tolist()
                if frame.get("T_world_camera") is not None:
                    transform = np.asarray(frame["T_world_camera"])
                    world = xyz @ transform[:3, :3].T + transform[:3, 3]
                    obj["point_world_m"] = np.median(world, axis=0).tolist()
            else:
                gap = "missing_intrinsics" if view.get("K") is None else "insufficient_support"
                if gap not in instances["gaps"]:
                    instances["gaps"].append(gap)
        instances.update({k: v for k, v in estimate.items() if k != "gaps"})
        instances["gaps"].extend(estimate["gaps"])
        if instances["objects"] and not any(o["valid_pixels"] for o in instances["objects"]):
            if not estimate["gaps"]:
                instances["gaps"].append("missing_target_depth")
        return instances
