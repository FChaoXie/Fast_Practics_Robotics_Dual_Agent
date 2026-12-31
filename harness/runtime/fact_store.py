"""Versioned task values. Never replay a device write to reconstruct an observation."""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np

from harness.validation import completion
from harness.registry.catalog import substitute
from harness.skills.compat_tools import record_artifacts
from harness.runtime.journal import compact
from harness.runtime.observations import current, exposure_groups, frame_paths, frames_for, reference_paths, references, transient
from harness.planner.progress import BudgetSpent, limits


class StaleReference(LookupError):
    """The plan needs new evidence or an explicit selection."""


_MASK = re.compile(r"^\$([^.]+)\.(masks|objects)\.(\d+)(\..*)?$")
# These readers have no external side effects and only use already supplied data.
_READERS = {"get_camera", "evaluate_view", "render_overlay", "get_rgb", "get_depth"}
_SNAPSHOTS = {"create_skill", "create_tool", "publish_tool", "package_call", "save_artifact"}
_FRAME_READERS = {"capture", "capture_keyframe", "capture_multi", "capture_after_move", "measure", "inspect",
                  "inspect_region", "find_object", "measure_color_region_v1"}
_PIXELS = {"box_xyxy", "roi_xyxy", "roi", "uv", "pixel", "pixel_a", "pixel_b", "uv_left", "uv_right"}


def _map(value, transform):
    if isinstance(value, dict):
        return {k: _map(v, transform) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_map(v, transform) for v in value]
    return transform(value) if isinstance(value, str) and value.startswith("$") else value


def bind_selection(step, facts, versions):
    """Preserve the meaning of an index selected by R on the version it actually saw."""
    if step.get("tool") in ("create_tool", "create_skill"):
        return step
    pins = dict(step.get("_candidate_versions", {}))

    def bind(ref):
        match = _MASK.fullmatch(ref)
        if not match:
            return ref
        key, field, number, suffix = match.groups()
        result = facts.get(key)
        if not isinstance(result, dict) or not isinstance(result.get("selection"), dict):
            return ref
        if key in pins and pins[key] != versions.get(key):
            raise StaleReference(f"candidate_version_changed: {key}. Select an instance on the current frame.")
        chosen = result["selection"].get("selected_index")
        if chosen == int(number):
            return f"${key}.selected_{field[:-1]}{suffix or ''}"
        # Explicit inspection of a different candidate is pinned to this version.
        pins[key] = versions.get(key)
        return ref

    args = _map(step.get("args", {}), bind)
    if args != step.get("args", {}) or pins:
        step = dict(step, args=args)
        if pins:
            step["_candidate_versions"] = pins
    return step


def _pin_pixels(step, nodes):
    """Literal pixel coordinates are values on a specific exposure, never live aliases."""
    if "_pixel_frames" in step:
        return step
    args = step.get("args", {})
    pins = {}
    for group in list(exposure_groups(step.get("tool"), args)) or [args]:
        if any(group.get(k) is not None and not any(frames_for(nodes, p) for p in reference_paths(group[k]))
               for k in _PIXELS):
            for path in reference_paths(group):
                frames = frames_for(nodes, path)
                if frames:
                    pins[path] = frames
    return dict(step, _pixel_frames=pins) if pins else step


def _scope(step):
    target = step.get("target_id")
    scene = step.get("scene")
    if step["tool"] in ("segment", "locate") and target is None:
        target = step.get("args", {}).get("target")
    return [target, scene] if target or scene else None


def bind_plan(steps, job):
    """A revision may repeat the producer of the same target before using its selected mask."""
    known = dict(job["facts"])
    result = []
    for step in steps:
        step = {k: v for k, v in step.items() if k not in ("_candidate_versions", "_pixel_frames")}
        step = _pin_pixels(step, job.get("fact_nodes", {}))
        result.append(bind_selection(step, known, job.get("fact_versions", {})))
        key = step.get("as", step["tool"])
        node = job.get("fact_nodes", {}).get(key, {})
        if not (_scope(step) and node.get("scope") == _scope(step) and node.get("tool") == step["tool"]):
            known.pop(key, None)
        if step["tool"] == "remember":
            known.pop(step.get("args", {}).get("name"), None)
    return result


def _select(value):
    if not isinstance(value, dict) or not isinstance(value.get("selection"), dict):
        return
    index = value["selection"].get("selected_index")
    for field in ("masks", "objects"):
        if field not in value:
            continue
        items = value.get(field, ())
        value["selected_" + field[:-1]] = (items[index] if type(index) is int and 0 <= index < len(items) else None)


def _reload_frame(session, job, summary):
    if not isinstance(summary, dict) or not summary.get("keyframe_path"):
        return
    # Restrict rehydration to this job's own numeric keyframes.
    folder = Path(session.library).parent / "keyframes" / job["id"]
    path = Path(summary["keyframe_path"])
    try:
        if path.resolve().parent != folder.resolve() or path.suffix != ".npz":
            return
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata_json"]))
            if any(meta.get(k) != summary.get(k) for k in ("frame_id", "camera", "calibration_version", "last_action_id")):
                return
            if meta.get("calibration_version") != session.cell.revision:
                return
            if meta.get("last_action_id", "") != (session.log.latest_action(job["cell"]) or ""):
                return
            frame = {**summary, "rgb": archive["rgb"], "depth": archive["depth"]}
            record_artifacts(session, "capture_keyframe", {}, frame)
            return frame
    except (OSError, ValueError, KeyError, EOFError):
        return


class FactStore:
    def __init__(self, session, job):
        self.session, self.job = session, job
        self.versions = job.setdefault("fact_versions", {})
        self.nodes = job.setdefault("fact_nodes", {})
        self.children = defaultdict(set)
        self.facts = dict(job["facts"])
        self.cache = session._fact_cache.setdefault(job["id"], {})
        self.missing = set()
        self.refresh = set()
        self.visiting = set()
        self.pending_refresh = set()
        for key, node in self.nodes.items():
            if "frame_paths" not in node and node["tool"] in ("capture_multi", "capture_after_move"):
                # A checkpoint from before nested frames were indexed still has their metadata.
                paths = frame_paths(job["facts"].get(key))
                node["frame_paths"] = paths
                node["frames"] = sorted(set(node.get("frames", ())).union(*paths.values()))
            for dep in node["deps"]:
                self.children[dep].add(key)
            if not current(job, key):
                self.facts.pop(key, None)
                self.missing.add(key)
            elif node.get("array"):
                cached = self.cache.get(key)
                if cached and cached[0] == node["version"]:
                    self.facts[key] = cached[1]
                else:
                    self.missing.add(key)
        self.missing.update(job["sources"].keys() - self.nodes.keys())

    def prefix(self, done, count):
        for i, step in enumerate(done[:count]):
            path = self.job.get("paths", {}).get(str(i), f"v{self.job['version']}/{i}")
            key = step.get("as", step["tool"])
            if step["tool"] == "remember":
                key = step["args"]["name"]
            node = self.nodes.get(key)
            if node and (node["path"] != path or not current(self.job, key)
                         or node.get("calibration", self.session.cell.revision) != self.session.cell.revision
                         or node.get("frames") and node.get("epoch") != self.session.log.latest_action(self.job["cell"])):
                # A receipt is the authority for a write. Do not rewind across it.
                if any(self.session.resolve(s["tool"])["writes"] for s in done[i:count]
                       if s["tool"] in self.session.catalog.specs):
                    continue
                return i
        return count

    def request_fresh(self, step):
        """Only resample observation roots used by this failed measurement."""
        def visit(key):
            if key in self.refresh:
                return
            src = self.job["sources"].get(key)
            if not src:
                return
            self.refresh.add(key)
            for parent in references(src["step"].get("args", {})):
                visit(parent)
        for key in references(step.get("args", {})):
            visit(key)

    def _drop(self, key):
        job = self.job
        self.cache.pop(key, None)
        self.facts.pop(key, None)
        old = job["facts"].pop(key, None)
        job.get("fact_tools", {}).pop(key, None)
        job.pop("assessment", None)
        row = job.get("observation_sources", {}).pop(key, {})
        image_id = row.get("image_id")
        if self.nodes.get(key, {}).get("tool") == "inspect_image" and isinstance(old, dict):
            image_id = old.get("id")
        if image_id and not any(self.nodes.get(k, {}).get("tool") == "inspect_image"
                                and isinstance(v, dict) and v.get("id") == image_id
                                for k, v in job["facts"].items()):
            images = self.session.pending_images.get(job["id"], [])
            images[:] = [x for x in images if x["id"] != image_id]
        self.missing.add(key)
        if key in self.nodes:
            if self.nodes[key].get("alias"):
                self.session.memory.pop(key, None)
            self.nodes[key]["status"] = "stale"

    def invalidate(self, key, *, include=True):
        todo, seen = [key], set()
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            if include or name != key:
                self._drop(name)
            todo.extend(self.children.get(name, ()))
        return seen - {key}

    def invalidate_settings(self, parameters):
        """Invalidate affected live interpretations and descendants, never action snapshots."""
        producers = {r["tool"] for r in parameters.values()
                     if r["scope"] in ("task", "workcell") and r["kind"] == "input"}
        dropped = set()
        if producers:
            for key, node in self.nodes.items():
                name = node["tool"]
                spec = self.session.catalog.specs.get(name)
                if (node.get("status") != "valid" or not spec or (spec.canonical or name) not in producers
                        or spec.writes or key not in self.job["sources"]):
                    continue
                dropped.add(key)
                dropped.update(self.invalidate(key))
        return sorted(dropped)

    def fail(self, key):
        self.invalidate(key)
        self.job["sources"].pop(key, None)
        if key in self.nodes:
            self.nodes[key]["status"] = "failed"

    def _observed(self, node):
        # Older checkpoints predate observation_derived.
        spec = self.session.catalog.specs.get(node["tool"])
        return bool(node.get("observation_derived") or node.get("frames") or
                    spec and (spec.evidence or spec.observation))

    def _instance_inputs(self, args):
        """Persisted instance identity can be read without replaying its source image."""
        fields = defaultdict(set)
        for path in reference_paths(args):
            key, _, field = path.partition(".")
            fields[key].add(field)
        for key, used in fields.items():
            if used != {"instance_ref"} or self.nodes.get(key, {}).get("tool") not in ("segment", "locate"):
                continue
            result = self.facts.get(key)
            token = result.get("instance_ref") if isinstance(result, dict) else None
            if not isinstance(token, dict) or not current(self.job, key):
                continue
            row = self.job.get("visual_instances", {}).get(token.get("instance_id"))
            if (row and row.get("calibration") == self.session.cell.revision and
                    token == dict(instance_id=token.get("instance_id"), target=row["target"])):
                yield key

    def publish(self, key, value, step, path, *, eager=True, alias=False, method=None):
        job, session = self.job, self.session
        name = method or job.get("tool_aliases", {}).get(step["tool"], step["tool"])
        contract = session.resolve(name)
        writes = contract["writes"]
        if self.nodes.get(key, {}).get("alias") and not alias:
            session.memory.pop(key, None)
        _select(value)
        step = _pin_pixels(step, self.nodes)
        args = step.get("args", {})
        current_epoch = epoch = session.log.latest_action(job["cell"])
        pending_read = False
        stamp = getattr(session, "_read_stamp", None)
        if stamp and stamp[:3] == (job["id"], path, name):
            epoch, pending_read = stamp[3:]
            session._read_stamp = None
        spec = session.catalog.specs[name]
        paths = frame_paths(value, nodes=self.nodes, alias=args.get("value") if alias else None)
        frames = {frame for ids in paths.values() for frame in ids}
        paths.pop("", None)
        # Freeze the evidence provenance before an in-place expression drops its dependency
        # edge. Renaming or calculating from an old measurement must never renew its age.
        parents = []
        # These readers obtain a new frame and use the persisted identity only to
        # relocalize. Keep its version edge for replacement, not for measurement age.
        identities = set(self._instance_inputs(args)) if name in ("find_object", "check_holding") else set()
        if not writes and name not in _FRAME_READERS and spec.evidence != "feedback":
            for ref in reference_paths(args):
                parent = ref.partition(".")[0]
                if parent in identities:
                    continue
                node = self.nodes.get(parent)
                if node and self._observed(node):
                    parents.append(node)
                    frames.update(frames_for(self.nodes, ref))
        if name == "to_pixel":
            # A world point may come from another camera. Its age still matters,
            # but the pixel coordinates belong to the destination grid only.
            frames = {f for ref in reference_paths(args.get("frame")) for f in frames_for(self.nodes, ref)}
        stale = pending_read or epoch != current_epoch or any(
            parent.get("stale_input") or parent.get("epoch") != epoch
            or parent.get("calibration") != session.cell.revision for parent in parents)
        changed = self.invalidate(key, include=False)
        deps = {k: self.versions[k] for k in references(args) if k in self.versions}
        # In-place transformations use the previous version as an immutable input.
        # A queued image must still lose its evidence when its source changes.
        # Keep its invalidation edges, but never re-queue it in ensure().
        snapshot = not alias and not contract["retry_safe"] and "image_queue" not in contract["side_effects"]
        frozen = writes or name in _SNAPSHOTS or snapshot or key in deps or bool(changed.intersection(deps))
        if frozen:
            deps = {}
        for dep in self.nodes.get(key, {}).get("deps", {}):
            self.children[dep].discard(key)
        for dep in deps:
            self.children[dep].add(key)
        self.versions[key] = version = self.versions.get(key, 0) + 1
        scopes = {k: self.nodes[k].get("scope") for k in deps if self.nodes[k].get("scope")}
        self.nodes[key] = dict(version=version, deps=deps, tool=name, path=path, array=transient(value),
                               epoch=epoch, calibration=session.cell.revision, stale_input=stale,
                               observation_derived=bool(parents or frames or spec.evidence or spec.observation),
                               scope=_scope(step), input_scopes=scopes,
                               frames=sorted(frames), frame_paths=paths, status="frozen" if frozen else "valid",
                               target_id=step.get("target_id"), alias=alias)
        if identities:
            self.nodes[key]["identity_deps"] = sorted(identities.intersection(deps))
        if not frozen and (deps or transient(value) or session.catalog.specs[name].observation or name in _FRAME_READERS):
            job["sources"][key] = dict(step=deepcopy(step), path=path)
        else:
            job["sources"].pop(key, None)
        self.facts[key] = value
        job["facts"][key] = compact(value)
        self.cache.pop(key, None)
        if self.nodes[key]["array"]:
            self.cache[key] = (version, value)
        self.refresh.discard(key)
        self.missing.discard(key)
        if alias:
            session.memory[key] = value
        job.setdefault("fact_tools", {})[key] = name
        completion.record(session, job, key, step, name, value)
        if isinstance(value, dict) and isinstance(value.get("selection"), dict):
            rule = job["task"].get("verification")
            if rule and key in references(rule):
                # Keep the original acceptance condition immutable. Bind only its variable paths.
                previous = job.get("verification_binding", {})
                check = (previous["step"] if previous.get("rule") == rule else dict(tool="verify", args=rule))
                if key not in check.get("_candidate_versions", {}):
                    job["verification_binding"] = dict(rule=deepcopy(rule),
                                                       step=bind_selection(check, self.facts, self.versions))
        if changed:
            session.log.event(job["id"], "facts_invalidated", variable=key, version=version, affected=sorted(changed))
            if eager:
                self._recompute(changed)
            elif self.visiting:
                self.pending_refresh.update(changed - self.visiting)

    def verification_rule(self, rule):
        bound = self.job.get("verification_binding", {})
        step = bound["step"] if bound.get("rule") == rule and rule else dict(tool="verify", args=rule or {})
        return self.prepare(step, pure_only=True)["args"]

    def _recompute(self, changed):
        # Rebuild cheap pure branches together. No I/O, planner submissions or motion here.
        for key in sorted(changed):
            try:
                self.ensure(key, pure_only=True)
            except (LookupError, ValueError, TypeError, IndexError) as exc:
                self.session.log.event(self.job["id"], "fact_deferred", variable=key, reason=str(exc))

    def prepare(self, step, *, pure_only=False):
        step = _pin_pixels(step, self.nodes)
        # Bind while the original selection is still available, before rehydration
        # can change its frame and candidate order.
        step = bind_selection(step, self.facts, self.versions)
        identities = set(self._instance_inputs(step.get("args", {})))
        for key in dict.fromkeys(references(step.get("args", {}))):
            if key not in identities:
                self.ensure(key, pure_only=pure_only)
        step = bind_selection(step, self.facts, self.versions)

        for path, frames in step.get("_pixel_frames", {}).items():
            if frames != frames_for(self.nodes, path):
                raise StaleReference(f"box_frame_changed: {path}. Supply coordinates for the current exposure.")

        def validate(ref):
            if ref.startswith("$$"):
                return ref
            parts = ref[1:].split(".")
            if len(parts) > 1 and parts[1] in ("selected_mask", "selected_object"):
                result = self.facts.get(parts[0])
                if not isinstance(result, dict) or result.get(parts[1]) is None:
                    raise StaleReference(f"selection_unresolved: {parts[0]}")
            return ref
        _map(step.get("args", {}), validate)
        name = step.get("tool")
        for group in exposure_groups(name, step.get("args", {})):
            refs = list(reference_paths(group))
            frames = {f for path in refs for f in frames_for(self.nodes, path)}
            if len(frames) > 1:
                raise StaleReference("mixed_frame: use matching frame, mask, transform and depth")
            if frames and name not in _READERS:
                epoch = self.session.log.latest_action(self.job["cell"])
                for path in refs:
                    node = self.nodes.get(path.partition(".")[0], {})
                    if frames_for(self.nodes, path) and (node.get("stale_input") or node.get("epoch") != epoch or
                            node.get("calibration") != self.session.cell.revision):
                        raise StaleReference(f"stale_frame: reacquire {path} after action or calibration change")
        return step

    def ensure(self, key, *, pure_only=False):
        if key not in self.missing and key not in self.refresh:
            return
        if key in self.visiting:
            raise StaleReference(f"cyclic_dependency: {key}")
        source = self.job["sources"].get(key)
        node = self.nodes.get(key, {})
        if not source:
            raise StaleReference(f"unavailable_input: {key}")
        step, path = source["step"], source["path"]
        name = node.get("tool", step["tool"])
        for parent, scope in node.get("input_scopes", {}).items():
            if self.nodes.get(parent, {}).get("scope") != scope:
                raise StaleReference(f"target_identity_changed: rebind {key} to the intended target")
        if name in _SNAPSHOTS or not node.get("alias") and not self.session.resolve(name)["retry_safe"]:
            raise StaleReference(f"explicit_step_required: {key}")
        if key not in self.refresh and node.get("status") == "valid" and name in _FRAME_READERS:
            frame = _reload_frame(self.session, self.job, self.facts.get(key))
            if frame is not None:
                self.cache[key] = (node["version"], frame)
                self.facts[key] = frame
                self.missing.discard(key)
                self.session.log.event(self.job["id"], "frame_restored", variable=key, frame_id=frame["frame_id"])
                return
        if (pure_only and not node.get("alias") and
                (name not in self.session.catalog.pure | _READERS or name in {"depth", "segment", "locate"})):
            raise StaleReference(f"deferred_read: {key}")
        if pure_only and not node.get("alias"):
            cap = limits(self.job)["calls"]
            if cap is not None and self.job.get("calls", 0) >= cap:
                raise BudgetSpent(f"Refreshing {key} needs a tool call. Use /extend to increase the limit.")
        self.visiting.add(key)
        try:
            step = self.prepare(step, pure_only=pure_only)
            if node.get("alias"):
                result = substitute(step["args"]["value"], self.facts)
            else:
                result, error = self.session._run_step(self.job, step, self.facts, path,
                                                       refresh_method=name, pure_only=pure_only)
                if error:
                    raise StaleReference(f"input_refresh_failed: {key}: {error}")
            self.publish(key, result, step, path, eager=False, alias=node.get("alias", False), method=name)
            self.session.log.event(self.job["id"], "fact_refresh", variable=key, version=self.versions[key])
        finally:
            self.visiting.remove(key)
            if not self.visiting:
                pending, self.pending_refresh = self.pending_refresh, set()
                if pending:
                    self._recompute(pending)
