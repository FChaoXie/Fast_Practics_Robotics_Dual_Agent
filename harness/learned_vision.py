"""Frame-based SAM3 and LingBot-Depth adapters. Model imports happen on demand."""
from __future__ import annotations

from functools import cached_property, lru_cache, partial
import os
from pathlib import Path
import sys
from threading import RLock

import cv2
import numpy as np

from . import vision
from .cell import ROOT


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
        processor, model = self.components
        import torch
        from PIL import Image

        image = Image.fromarray(frame["rgb"])
        with torch.inference_mode():
            inputs = processor(images=image, text=target, return_tensors="pt").to(model.device)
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
    method = "sam3"
    masks, scores = segmenter(clean, target, threshold)
    if not len(scores) and not len(masks):
        lo, hi = np.percentile(rgb, (2, 98))
        if 0 < hi - lo < 255:
            enhanced = np.clip((rgb.astype(np.float32) - lo) * (255 / (hi - lo)), 0, 255)
            masks, scores = segmenter(dict(clean, rgb=enhanced.astype(np.uint8)), target, threshold)
            method = "contrast"
    masks = [np.asarray(mask) for mask in masks]
    scores = np.asarray(scores, dtype=float)
    if (scores.shape != (len(masks),) or not np.isfinite(scores).all()
            or np.any(scores < threshold) or np.any(scores > 1)
            or any(mask.shape != rgb.shape[:2] or mask.dtype != bool or not mask.any() for mask in masks)):
        raise ValueError("invalid segmentation predictions")
    return masks, scores, method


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


def predict_local(op, frame=None, target=None, threshold=None):
    with _model_lock:
        sam, lingbot = _predictors(os.getpid(), _model_root().resolve(),
                                   os.getenv("HARNESS_VISION_DEVICE"))
        if op == "segment":
            return sam(frame, target, threshold)
        if op == "depth":
            return lingbot(frame)
        if op == "load":
            return {"sam3": str(sam.components[1].device),
                    "lingbot-depth": str(lingbot.model.device)}
        raise ValueError("unknown local vision operation")


def _predict(op, frame, target=None, threshold=None):
    from .vision_service import request

    mode = os.getenv("HARNESS_VISION_SERVICE", "auto")
    if mode not in ("off", "auto", "required"):
        raise ValueError("HARNESS_VISION_SERVICE must be auto, required or off")
    if mode != "off":
        result = request(_model_root(), op, frame, target, threshold)
        if result is not None:
            return result
        if mode == "required":
            raise RuntimeError("Start the local models with ./run.sh python -m tools.vision_server")
    return predict_local(op, frame, target, threshold)


def register(catalog, *, segmenter=None, refiner=None):
    """An injected segmenter returns (masks, scores). A refiner returns metric depth."""
    segmenter = partial(_predict, "segment") if segmenter is None else segmenter
    refiner = partial(_predict, "depth") if refiner is None else refiner

    # Reuse only the most recent immutable snapshot and prompt. A repeated frame
    # ID in a replay file must not associate a new image with a previous result.
    snapshot = None
    masks_and_scores = prompt = refined = None

    def select(frame):
        nonlocal snapshot, masks_and_scores, prompt, refined
        if snapshot is not frame:
            snapshot = frame
            masks_and_scores = prompt = refined = None
        return {"camera": frame.get("camera"), "frame_id": frame.get("frame_id")}

    @catalog.register("segment", "semantic_masks")
    def segment(frame, target, threshold=0.5):
        """SAM3 text segmentation. Output masks, scores and per-instance pixel statistics."""
        nonlocal masks_and_scores, prompt
        metadata = select(frame)
        if prompt != (target, threshold):
            masks_and_scores = _segment(segmenter, frame, target, float(threshold))
            prompt = (target, threshold) if len(masks_and_scores[1]) else None
        masks, scores, method = masks_and_scores
        masks = [np.array(mask, dtype=bool, copy=True) for mask in masks]
        scores = [float(score) for score in scores]
        objects = [dict(index=i, score=scores[i], **vision.mask_stats(mask))
                   for i, mask in enumerate(masks)]
        return dict(**metadata, target=target, masks=masks, scores=scores, objects=objects, segment_method=method,
                    gaps=[] if objects else ["target_not_found"])

    @catalog.register("depth", "refined_depth")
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
                      dependencies=("segment", "depth"))
    def locate(ctx, frame, target, threshold=0.5):
        """Segment and refine one frame. Report each instance's median 3D point where calibrated."""
        try:
            instances = ctx.call("segment", frame=frame, target=target, threshold=threshold)
        except (RuntimeError, ImportError, OSError, ValueError) as exc:
            instances = dict(**select(frame), target=target, masks=[], scores=[], objects=[],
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
