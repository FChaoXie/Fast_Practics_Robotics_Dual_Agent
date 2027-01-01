"""Tools shared by all platforms: robot status, observations and runtime composition."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import time
from types import SimpleNamespace
from uuid import uuid4
from weakref import ref as weakref

import cv2
import numpy as np

from harness.runtime.cell import ROOT, Inventory
from harness.runtime.observations import ImagePixels, exposure_groups, frame_metadata
from harness.perception.vision import binary_mask


def image_upload_allowed(job, cell):
    """Apply the task's explicit image policy at both queuing and delivery."""
    default = cell.config.get("allow_image_upload", True)
    return job["task"].get("constraints", {}).get("allow_image_upload", default) is True


def stage_search_failure(ctx, frame, target, gaps):
    """Retain just the current failed exposure, never a camera stream or a depth map."""
    if (ctx is None or ctx.path.split(".")[0] == "direct" or ctx.job.get("planner_mode") == "local"
            or not isinstance(frame, dict)):
        return
    rgb = frame.get("rgb")
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        return
    record = dict(camera=frame.get("camera"), frame_id=frame.get("frame_id"), target=target,
                  gaps=list(gaps), source="sam3_failure")
    if image_upload_allowed(ctx.job, ctx.cell):
        record.update(id=uuid4().hex, kind="image", shape=list(rgb.shape), dtype="uint8", rgb=rgb.copy())
    ctx.session.search_failures[ctx.job["id"]] = record


def _frames(session, obj):
    if isinstance(obj, dict):
        metadata = frame_metadata(obj)
        if metadata:
            yield metadata
            # A camera or replay provider can reuse its pixel buffer across exposures.
            # The frame wrapper identifies this exposure. Array identity is a fallback
            # for detached masks, RGB, depths and clouds, not a second camera stamp.
            if "rgb" in obj or "depth" in obj:
                return
        for value in obj.values():
            yield from _frames(session, value)
    elif isinstance(obj, ImagePixels):
        yield from obj.frames
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _frames(session, item)
    elif isinstance(obj, np.ndarray):
        record = getattr(session, "_lineage", {}).get(id(obj))
        if record and record[0]() is obj:
            yield from record[1]


def _arrays(value):
    if isinstance(value, np.ndarray):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _arrays(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _arrays(child)


def validate_frame_sources(session, name, args):
    """A mask from a different exposure is not aligned just because its shape matches."""
    # Direct diagnostic calls may intentionally compare historical captures, e.g. a
    # two-view overlay. Preserve both source IDs and refuse to measure that overlay.
    if name not in ("get_camera", "evaluate_view", "get_rgb", "get_depth", "render_overlay"):
        for group in exposure_groups(name, args):
            sources = list(_frames(session, group))
            if len({f["frame_id"] for f in sources}) > 1:
                raise ValueError("mixed_frame: use pixels, mask, depth and calibration from one exposure")
            if sources:
                epoch = session.log.latest_action(session.cell.id) or ""
                for frame in sources:
                    if (frame.get("stale") or frame.get("last_action_id", epoch) != epoch or
                            frame.get("calibration_version", session.cell.revision) != session.cell.revision):
                        raise ValueError(f"stale_frame: reacquire {frame.get('camera')} after action or calibration change")
    if name in ("measure_assembly", "measure_end_levels", "check_ram_edges"):
        views = args.get("views")
        if views is None:
            views = args.get("frame") or {}
            if "rgb" in views or "depth" in views:
                views = {views.get("camera"): views}
        for camera, frame in views.items():
            if (frame.get("stale") or frame.get("calibration_version", session.cell.revision) != session.cell.revision
                    or "last_action_id" in frame and frame["last_action_id"] != (session.log.latest_action(session.cell.id) or "")):
                raise ValueError(f"stale_frame: reacquire {camera} after the latest action")
            masks = (args.get("masks") or {}).get(frame.get("camera", camera))
            sources = {f["frame_id"] for f in _frames(session, (frame, masks))}
            if len(sources) > 1:
                raise ValueError(f"mixed_frame: inconsistent assembly mask for {camera}")


def record_artifacts(session, name, args, output):
    """Associate array identity with its sources without keeping whole frames alive."""
    lineage = session.__dict__.setdefault("_lineage", {})
    frames = None
    if name in ("measure_region", "mask_stats", "segment", "locate", "discover_regions") and isinstance(output, dict):
        # The task fact store also tracks these paths across journal checkpoints.
        # Direct calls and nested declarative skills pass detached lists instead.
        frames = list({f["frame_id"]: f for f in _frames(session, (output, args))}.values())
        if frames:
            for region in (output, *output.get("objects", ()), *output.get("candidates", ())):
                for key in ("centroid_px", "center_uv", "bbox_px", "box", "box_xyxy", "roi_xyxy"):
                    if isinstance(region.get(key), list):
                        region[key] = ImagePixels(region[key], frames)
    for arr in _arrays(output):
        key = id(arr)
        if key in lineage:
            continue
        if frames is None:
            frames = list({f["frame_id"]: f for f in _frames(session, (args, output))}.values())
        pointer = weakref(arr, lambda _, k=key: lineage.pop(k, None))
        lineage[key] = pointer, frames, name


def _rgb(image):
    if isinstance(image, dict):
        fields = [key for key in ("rgb", "result") if key in image]
        if len(fields) != 1 or image.get("gaps") or image.get("summary_only"):
            raise ValueError("image_contract: expected exactly one RGB source (rgb or result)")
        image = image[fields[0]]
    array = np.asarray(image)
    if (array.ndim != 3 or array.shape[-1] != 3 or not array.size or array.dtype.kind not in "uif"
            or not np.isfinite(array).all() or array.min() < 0 or array.max() > 255):
        raise ValueError("image_contract: expected a nonempty H x W x 3 RGB array in [0, 255]")
    return array.astype(np.uint8, copy=False)


def render_overlay(image, mask=None, boxes=(), points=()):
    """Draw an RGB copy with a mask, xyxy boxes, and (u,v) points."""
    rgb = _rgb(image).copy()
    if mask is not None:
        selected = binary_mask(mask, rgb.shape[:2])
        rgb[selected] = (rgb[selected].astype(float) + [30, 230, 100]) * .5
    for x1, y1, x2, y2 in np.rint(boxes).astype(int):
        cv2.rectangle(rgb, (x1, y1), (x2, y2), (255, 180, 0), 2)
    for x, y in np.rint(points).astype(int):
        cv2.circle(rgb, (x, y), 3, (255, 30, 90), -1)
    return rgb


def _array(ref):
    if isinstance(ref, dict):
        for key in ("rgb", "points", "points_m", "xyz", "depth", "mask"):
            if ref.get(key) is not None:
                return np.asarray(ref[key])
    return np.asarray(ref)


def _kind(array):
    if array.ndim == 3 and array.shape[-1] == 3:
        return "image"
    if array.dtype == bool:
        return "mask"
    if array.ndim == 2 and array.shape[1] == 3:
        return "cloud"
    return "array"


def _save(ref, root, fmt):
    array = _array(ref)
    kind = _kind(array)
    fmt = fmt or ("png" if kind in {"image", "mask"} else "npy")
    digest = sha256(str((array.shape, array.dtype)).encode() + array.tobytes()).hexdigest()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{digest}.{fmt}"
    if fmt == "png":
        pixels = (array.astype(np.uint8) * 255 if kind == "mask" else
                  cv2.cvtColor(array, cv2.COLOR_RGB2BGR) if kind == "image" else array)
        if not cv2.imwrite(str(path), pixels):
            raise OSError(str(path))
    elif fmt == "ply":
        xyz = array.reshape(-1, 3)
        header = (f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\n"
                  "property double x\nproperty double y\nproperty double z\nend_header")
        np.savetxt(path, xyz, header=header, comments="")
    elif fmt == "npy":
        np.save(path, array, allow_pickle=False)
    else:
        raise ValueError("Artifact formats: npy, png, ply")
    return {"path": str(path), "kind": kind, "shape": list(array.shape)}


def _define(ctx, definition):
    definition = deepcopy(definition)
    aliases = ctx.job.setdefault("tool_aliases", {})
    for step in definition.get("steps", ()):
        if step["tool"] in aliases:
            step.setdefault("as", step["tool"])
            step["tool"] = aliases[step["tool"]]
        if step["tool"] not in ctx.session.catalog.specs:
            raise ValueError(f"Unknown dependency: {step['tool']}")
    # Reuse a structurally identical local definition. Names alone are insufficient.
    catalog = ctx.session.catalog
    def semantics(item):
        return {k: v for k,v in item.items() if k not in ("name", "description", "version", "effect")
                and v is not None}
    for old_name, existing in catalog.definitions.items():
        if old_name != definition["name"] and semantics(existing) == semantics(definition):
            catalog._check_name(definition["name"])
            aliases[definition["name"]] = old_name
            ctx.event("tool_reuse", requested=definition["name"], local=old_name)
            return {"name": old_name, "version": existing["version"], "reused": True}
    spec = catalog.install(definition)
    aliases.pop(spec.name, None)
    ctx.job["definitions"][spec.name] = deepcopy(definition)
    ctx.job["manifest"][spec.name] = spec.version
    return {"name": spec.name, "version": spec.version}


def _sample(value):
    if isinstance(value, dict):
        if "sample" in value and "data" in value:
            dtype = {"mask": bool, "image": np.uint8}.get(value["sample"], float)
            return np.asarray(value["data"], dtype=dtype)
        return {k: _sample(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sample(x) for x in value]
    return value


def _equal(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(_equal(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list) and isinstance(actual, (tuple, list)):
        return len(expected) == len(actual) and all(_equal(a, b) for a, b in zip(actual, expected))
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "iuf" and b.dtype.kind in "iuf":
        return bool(np.allclose(a, b))
    return bool(np.array_equal(a, b))


class _Example:
    """An offline context containing only computation functions and composed definitions."""
    def __init__(self, catalog):
        self.cell = SimpleNamespace(inventory=Inventory({"devices": []}, {}))
        self.child = 0
        self.functions = {name: catalog.handlers[name] for name in catalog.pure | catalog.definitions.keys()}

    def call(self, name, /, **args):
        return self.functions[name](self, **args)


def _portable(catalog, name):
    """Check every branch, even if the test examples would skip a device call."""
    pending, seen = [name], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current in {"depth", "segment", "locate"}:
            return False  # Model weights are external state.
        if current in catalog.pure:
            continue
        if current not in catalog.definitions:
            return False
        pending.extend(catalog.specs[current].dependencies)
    return True


def register(catalog):
    catalog.register("render_overlay")(render_overlay)

    @catalog.register("get_tcp", context=True, dependencies=("get_end_pose",))
    def tcp(ctx, arm=None):
        """Read the current 4x4 base-to-TCP pose in metres."""
        return ctx.call("get_end_pose", arm=arm)["T_base_tcp"]

    @catalog.register("get_gripper", context=True, dependencies=("get_gripper_feedback",))
    def gripper(ctx, arm=None):
        """Read the measured opening in metres."""
        return ctx.call("get_gripper_feedback", arm=arm)["width_m"]

    @catalog.register("grip", "set_gripper_width", context=True, dependencies=("set_gripper_width",))
    def grip(ctx, width=None, arm=None, *, width_m=None, **options):
        """Command total jaw width in metres with width_m (legacy width). PiPER requires effort_nm."""
        if width is not None and width_m is not None and width != width_m:
            raise ValueError("width and width_m disagree")
        if width_m is None:
            width_m = width
        if width_m is None:
            raise ValueError("grip requires width_m or width")
        return ctx.call("set_gripper_width", arm=arm, width_m=width_m, **options)

    @catalog.register("get_robot_state", context=True, requires=("arm",))
    def state(ctx, arm=None):
        """Read q, dq, opening, TCP pose and host receipt time for one arm or all arms."""
        inventory = ctx.cell.inventory

        def one(key):
            angles = ctx.call("get_joints", arm=key)
            velocities = ctx.call("get_joint_velocities", arm=key)
            if getattr(ctx, "snapshot", None) is not None:
                ctx.snapshot[key, "get_joints"] = deepcopy(angles)
                ctx.snapshot[key, "get_joint_velocities"] = deepcopy(velocities)
            pose = ctx.call("get_tcp", arm=key)
            width = ctx.call("get_gripper", arm=key) if inventory.devices[key].get("gripper") else None
            return {"arm": key, "q": angles["q_rad"], "dq": velocities["qd_rad_s"],
                    "width": width, "base_T_tcp": pose, "stamp": time.time(), "clock": "host_receive"}

        if arm is not None:
            return one(inventory.choose("arm", arm))
        return {key: one(key) for key in inventory.candidates("arm")}

    @catalog.register("get_workcell", context=True)
    def workcell(ctx):
        """Describe configured devices, coordinate frames and motion tools without opening them."""
        cell = ctx.cell
        inv = cell.inventory
        cameras = inv.candidates("camera")
        tools = (ctx.session.resolve(k) for k in ctx.session.catalog.specs)
        motion = [spec for spec in tools if spec["writes"]]
        return {"workcell_id": cell.id, "platform": cell.config["platform"],
                "arms": inv.candidates("arm"), "cameras": cameras, "aliases": dict(inv.aliases),
                "joint_limits": {k: deepcopy(inv.devices[k].get("joint_limits"))
                                 for k in inv.candidates("arm")},
                "speed_limits": deepcopy(cell.config.get("speed_limits")),
                "mounts": {k: inv.devices[k].get("mounted_on") for k in cameras},
                "reference_frame": cell.frames.reference, "calibration_version": cell.revision,
                "devices": {name: {k: deepcopy(v) for k, v in d.items() if k != "samples"}
                            for name, d in inv.devices.items()},
                "motion_tools": [spec["name"] for spec in motion if spec["bound"]],
                "unbound_motion_tools": {spec["name"]: spec["missing"] for spec in motion if not spec["bound"]}}

    @catalog.register("evaluate_view", context=True)
    def evaluate(ctx, frame):
        """Report valid depth fraction, RGB standard deviation and action-relative age."""
        depth = frame.get("depth")
        valid = 0.
        if depth is not None and np.size(depth):
            d = np.asarray(depth)
            valid = float(np.mean(np.isfinite(d) & (d > 0)))
        stale = (frame["last_action_id"] != (ctx.session.log.latest_action(ctx.cell.id) or "")
                 if "last_action_id" in frame else None)
        return {"frame_id": frame.get("frame_id"), "valid_fraction": valid,
                "contrast": float(np.std(frame["rgb"])), "stale": stale}

    @catalog.register("compare_views", context=True, dependencies=("evaluate_view",))
    def compare(ctx, first, second):
        """Compare two frames. Positive change means more valid depth in the second."""
        a = ctx.call("evaluate_view", frame=first)
        b = ctx.call("evaluate_view", frame=second)
        return {"first": a, "second": b, "valid_fraction_change": b["valid_fraction"]-a["valid_fraction"]}

    @catalog.register("inspect_image", context=True)
    def inspect(ctx, image, crop_xyxy=None, scale=1):
        """Queue an RGB detail, optionally cropped on the source grid and enlarged for viewing only."""
        rgb = _rgb(image)
        height, width = rgb.shape[:2]
        box = [0, 0, width, height] if crop_xyxy is None else crop_xyxy
        if (not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(n) is not int for n in box)
                or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
            raise ValueError("crop_xyxy must be inside the source image")
        if type(scale) not in (float, int) or not 0 < scale <= 16:
            raise ValueError("scale must be positive and no greater than 16")
        rgb = rgb[box[1]:box[3], box[0]:box[2]]
        if scale != 1:
            h, w = (round(x * scale) for x in rgb.shape[:2])
            if min(h, w) < 1 or h * w > 16777216:
                raise ValueError("image_contract: choose a smaller crop or valid view dimensions")
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            rgb = rgb.copy()
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
            raise ValueError("Expected an RGB image")
        item = {"id": uuid4().hex, "kind": "image", "shape": list(rgb.shape),
                "dtype": str(rgb.dtype), "rgb": rgb}
        if crop_xyxy is not None or scale != 1:
            item.update(crop_xyxy=list(box), source_shape=[height, width, 3],
                        scale_xy=[rgb.shape[1] / (box[2]-box[0]), rgb.shape[0] / (box[3]-box[1])],
                        display_only=True)
        if not image_upload_allowed(ctx.job, ctx.cell):
            ctx.job["images_withheld"] = True
            return dict(item, upload_status="withheld", reason="allow_image_upload=false")
        pending = ctx.session.pending_images.setdefault(ctx.job["id"], [])
        sources = {f["frame_id"]: f for f in _frames(ctx.session, image)}
        if sources:
            item["source_frames"] = list(sources.values())
        for queued in pending:
            if np.array_equal(queued["rgb"], rgb):
                # Keep per-observation provenance separate from shared transport bytes.
                for frame in sources.values():
                    if frame not in queued.setdefault("source_frames", []):
                        queued["source_frames"].append(frame)
                return dict(item, id=queued["id"], upload_status="queued", duplicate=True)
        item["upload_status"] = "queued"
        pending.append(dict(item, source_frames=list(sources.values())))
        return item

    @catalog.register("artifact_source", context=True)
    def source(ctx, ref):
        """Trace an array, frame or derived result to all contributing frames."""
        array = _array(ref)
        record = getattr(ctx.session, "_lineage", {}).get(id(array))
        frames = {f["frame_id"]: f for f in _frames(ctx.session, ref)}
        return {"kind": _kind(array), "shape": list(array.shape), "dtype": str(array.dtype),
                "frames": list(frames.values()), "producer": record[2] if record else None}

    @catalog.register("save_artifact", context=True)
    def save(ctx, ref, fmt=None):
        """Export explicitly requested RGB, mask, depth or XYZ data in png, npy or ply format."""
        return _save(ref, ROOT / "runs" / "artifacts", fmt)

    @catalog.register("search_tools", context=True)
    def search(ctx, query="", limit=5, *, effect=None, equivalent_to=None, category=None):
        """Filter by category and search by keyword, exact effect, or equivalent_to for a matching read/write and observation contract.
        Exact lookups return available signatures in matches and missing dependencies in unbound. No tool is executed.
        """
        if type(limit) is not int or not 1 <= limit <= 16:
            raise ValueError("limit must be an integer in [1,16]")
        if effect is not None or equivalent_to is not None:
            if query:
                raise ValueError("Use query or exact effect matching, not both")
            result = ctx.session.catalog.effect_providers(
                ctx.cell.inventory, backend=ctx.cell.backend, effect=effect, equivalent_to=equivalent_to,
                category=category)
            result["matches"] = result["matches"][:limit]
            return result
        terms = set(query.lower().split())
        synonyms = {"pointcloud": "cloud", "viewpoint": "view", "jaw": "gripper",
                    "grasping": "grasp", "measurement": "measure", "end-effector": "tcp"}
        terms.update(synonyms[t] for t in terms.intersection(synonyms))
        matches = []
        for spec in ctx.session.catalog.search(category=category):
            text = f"{spec.effect} {spec.description} {spec.kind}".lower()
            score = sum(10 * (t == spec.name) + 3 * (t in spec.name) + (t in text) for t in terms)
            if not terms or score:
                matches.append((-score, spec.name))
        return {"matches": [ctx.session.resolve(k) for _, k in sorted(matches)[:limit]]}

    @catalog.register("describe_tool", context=True)
    def describe(ctx, name):
        """Get a tool signature, version, required resources and device bindings."""
        spec = ctx.session.resolve(name)
        if name in ctx.session.catalog.definitions:
            definition = deepcopy(ctx.session.catalog.definitions[name])
            spec["definition"] = definition
            params = definition.get("params") or {}
            spec["parameters"] = params if isinstance(params, dict) else dict.fromkeys(params, "Any")
            for binding in (definition.get("inputs") or {}).values():
                if isinstance(binding, dict) and binding.get("call_tool") in ("get_depth", "get_rgb"):
                    key = binding["args"]["frame"].split(".")[1]
                    spec["parameters"][key] = "FrameID"
        return spec

    @catalog.register("remember", context=True)
    def remember(ctx, name, value):
        """Bind a task-local $name at a top-level step. Within a skill use the step's 'as' binding."""
        # Only FactStore.publish may replace a task fact and retire its evidence.
        # Interactive calls have no task plan and expose the value in memory.
        if ctx.path == "direct":
            ctx.session.memory[name] = value
        return value

    @catalog.register("create_skill", context=True)
    def skill(ctx, name, steps, outputs=None, description="", params=None, effect=None,
              version="1.0.0", **options):
        """Define a portable skill. Use $args.x, $step and optional when={left,op,right}."""
        return _define(ctx, dict(options, name=name, steps=steps, outputs=outputs,
                                 description=description, params=params, effect=effect or name, version=version))

    @catalog.register("create_tool", context=True)
    def tool(ctx, name, expression=None, description="", params=None, effect=None,
             version="1.0.0", code=None, inputs=None, outputs=None, packages=None,
             entrypoint=None, args=(), kwargs=None, hashes=None):
        """Define numeric expressions or install a binary package function and return its result now."""
        if packages:
            if expression is not None or code is not None or not entrypoint:
                raise ValueError("For packages use entrypoint=module:function, args and kwargs without code")
            ctx.session.catalog._check_name(name)
            result = ctx.call("package_call", packages=packages, entrypoint=entrypoint,
                              args=args, kwargs=kwargs, hashes=hashes)
            # Register a task-local wrapper pinned to the exact resolved wheel set.
            steps = [dict(tool="package_call", args=dict(packages=packages, entrypoint=entrypoint,
                          args="$args.args", kwargs="$args.kwargs", hashes=result["wheels"]))]
            meta = _define(ctx, dict(name=name, version=version, effect=effect or name,
                           description=description or entrypoint, defaults={"args": [], "kwargs": {}}, steps=steps))
            return dict(result, **meta)
        if (expression is None) == (code is None):
            raise ValueError("Provide either expression or code")
        if code is not None:
            from harness.runtime.expressions import translate
            expression = translate(code, inputs or {})
        return _define(ctx, dict(name=name, expression=expression, description=description,
                                 params=params, inputs=inputs, outputs=outputs,
                                 effect=effect or name, version=version))

    @catalog.register("publish_tool", "candidate", context=True)
    def publish(ctx, name=None, cases=None, definition=None):
        """Record a candidate definition, or test and release a named computation using args/expect cases."""
        if definition is not None:
            ctx.event("candidate", definition=definition)
            return {"candidate": definition, "published": False}
        from harness.analysis import critic
        from harness.registry.tools import build_catalog

        proposal = ctx.session.catalog.definitions[name]
        root = ctx.session.library
        # Run the same portable definitions that a fresh process will load, with no open devices.
        detached = build_catalog(critic.load(root))
        detached.install(proposal)
        result = dict(name=name, version=proposal["version"], tests=0, published=False)
        if not cases:
            return dict(result, gaps=["missing_test_cases"])
        if not isinstance(cases, list) or len(cases) > 5:
            return dict(result, gaps=["expected_1_to_5_test_cases"])
        if not _portable(detached, name):
            return dict(result, gaps=["nonportable_dependency"])
        for i, case in enumerate(cases):
            try:
                actual = _Example(detached).call(name, **_sample(case["args"]))
                if not _equal(actual, _sample(case["expect"])):
                    return dict(result, gaps=[f"case_{i}_mismatch"], actual=actual)
            except Exception as exc:
                return dict(result, gaps=[f"case_{i}_error"], error=str(exc))
            result["tests"] += 1
        critic.release(root, proposal)
        result["published"] = True
        ctx.event("release", **result)
        return result
