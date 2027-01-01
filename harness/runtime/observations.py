"""Task observation lineage and transient value detection."""
import numpy as np

from harness.registry.tool_contracts import CATEGORY, SINGLE_FRAME_TOOLS


class ImagePixels(list):
    """Keep the exposure of detached pixel lists for direct and nested calls."""

    def __init__(self, coordinates, frames):
        super().__init__(coordinates)
        self.frames = frames


def frame_metadata(frame):
    """Only keep scalar identity and timing fields, never the pixel buffers."""
    frame_id = frame.get("frame_id")
    if isinstance(frame_id, np.ndarray) and frame_id.ndim == 0:
        frame_id = frame_id.item()
    if not isinstance(frame_id, (str, int)) or not frame_id:
        return
    fields = ("camera", "time_s", "clock", "sync", "sync_id", "stale", "calibration_version", "last_action_id")
    return dict(frame_id=str(frame_id), **{k: frame[k] for k in fields if k in frame})


def exposure_groups(name, args):
    """Each group must use a single exposure. A stereo pair has two independent groups."""
    if name in SINGLE_FRAME_TOOLS:
        yield args
    elif name == "triangulate":
        pairs = (("left", "uv_left"), ("right", "uv_right")) if args.get("left") is not None else (
            ("frame_a", "pixel_a"), ("frame_b", "pixel_b"))
        for frame, pixel in pairs:
            yield {frame: args.get(frame), pixel: args.get(pixel)}
    elif name == "to_pixel":
        # A registered world point may legitimately originate in another view.
        yield {key: args.get(key) for key in ("frame", "T_world_camera")}


def transient(value):
    if isinstance(value, np.ndarray):
        return True
    if isinstance(value, dict):
        return any(transient(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(transient(v) for v in value)
    return False


def reference_paths(value):
    """Keep the field path, e.g. views.left_wrist.depth, until provenance is resolved."""
    if isinstance(value, dict):
        for item in value.values():
            yield from reference_paths(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from reference_paths(item)
    elif isinstance(value, str) and value.startswith("$") and not value.startswith("$$"):
        yield value[1:]


def references(value):
    for path in reference_paths(value):
        yield path.split(".", 1)[0]


def frames_for(nodes, path):
    """Resolve the nearest frame-bearing ancestor, with a root fallback for older jobs."""
    key, _, field = path.partition(".")
    node = nodes.get(key, {})
    paths = node.get("frame_paths", {})
    while field:
        if field in paths:
            return paths[field]
        field = field.rpartition(".")[0]
    return node.get("frames", [])


def frame_paths(value, *, nodes=None, alias=None):
    """Index nested frames, including frame-less arrays grouped by a remember step."""
    paths = {}

    def visit(item, path, binding):
        if isinstance(binding, str) and binding.startswith("$") and not binding.startswith("$$"):
            frames = frames_for(nodes, binding[1:])
            if path and frames:
                paths[path] = frames
            # Copy the sub-tree as well. A second alias of a camera map may
            # contain only detached arrays, with no frame wrappers to re-index.
            source, _, field = binding[1:].partition(".")
            prefix = field + "." if field else ""
            for child, ids in nodes.get(source, {}).get("frame_paths", {}).items():
                if child.startswith(prefix):
                    relative = child[len(prefix):]
                    paths[f"{path}.{relative}" if path else relative] = ids
            return
        if isinstance(item, dict):
            source = frame_metadata(item)
            if source:
                paths[path] = [source["frame_id"]]
            pairs = item.items()
        elif isinstance(item, (tuple, list)):
            pairs = enumerate(item)
        else:
            return
        for key, child in pairs:
            sub = (binding.get(key) if isinstance(binding, dict) else
                   binding[key] if isinstance(binding, (tuple, list)) and isinstance(key, int) else None)
            if sub is not None or isinstance(child, (dict, tuple, list)):
                visit(child, f"{path}.{key}" if path else str(key), sub)

    visit(value, "", alias)
    return paths


def live_input(node):
    """Also recognize numeric readings and previews written by pre-epoch executors."""
    if node.get("identity_only"):
        return False
    return bool(node.get("observation_derived") or node.get("frames") or node.get("live_input")
                or CATEGORY.get(node.get("tool")) in ("feedback", "capture", "vision")
                or node.get("tool") in ("check_motion", "plan_nearby", "preview_motion", "preview_contacts",
                                        "check_trajectory", "check_inter_arm_collision", "get_transform",
                                        "preview", "preview_view", "inspect_image"))


def current(job, key, *, purpose="live"):
    """Validate every ancestor, including checkpoints that have no dependency ledger yet."""
    if purpose == "history":
        return key in job.get("historical_facts", {}) or key in job["facts"]
    if purpose != "live":
        raise ValueError("Unknown fact purpose")
    versions = job.get("fact_versions", {})
    nodes = job.get("fact_nodes", {})
    todo, seen = [key], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        if name not in job["facts"]:
            return False
        node = nodes.get(name)
        if node is None:
            if name in versions or job.get("run_epoch", 0) > 1:
                return False
            continue
        if live_input(node) and node.get("run_epoch") != job.get("run_epoch"):
            return False
        if node["status"] not in ("valid", "frozen") or node["version"] != versions.get(name):
            return False
        for parent, version in node["deps"].items():
            if version != versions.get(parent):
                return False
            todo.append(parent)
    return True
