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
from harness.runtime.observations import (current, exposure_groups, frame_paths, frames_for, live_input,
                                          reference_paths, references, transient)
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


def _inputs(step):
    pinned = ["$" + k for k in step.get("_snapshot", {}).get("versions", {})]
    return (step.get("args", {}), step.get("when_true"), step.get("depends_on", ()), pinned)


def _binding(step, result):
    """A target name alone cannot bind another physical instance or coordinate system."""
    row = result if isinstance(result, dict) else {}
    if isinstance(row.get("measurement"), dict):
        row = {**row, **row["measurement"]}
    token = row.get("instance_ref") or step.get("args", {}).get("target")
    instance = (token.get("instance_id") if isinstance(token, dict) else None) or row.get("instance_id")
    reference = row.get("reference_frame") or row.get("reference") or row.get("arm")
    if not reference and row.get("point_camera_m") is not None and row.get("point_base_m") is None:
        reference = row.get("camera")
    if not instance and not reference and not step.get("target_id"):
        return None
    return [instance, reference, step.get("feature", "center"), _scope(step)]


def _semantic(step, spec):
    """An explicit target/feature/output defines a live slot, independently of its alias."""
    target = step.get("target_id")
    if (not target or spec.writes or spec.category in ("feedback", "capture", "data", "planning")
            or spec.evidence == "image" or not (step.get("feature") or step.get("semantic_id"))):
        return
    return [step.get("scene"), target, step.get("feature", "center"),
            step.get("semantic_id") or spec.canonical or spec.name, step.get("sample_id")]


def bind_plan(steps, job):
    """A revision may repeat the producer of the same target before using its selected mask."""
    known = dict(job["facts"])
    result = []
    for step in steps:
        step = {k: v for k, v in step.items() if k not in ("_candidate_versions", "_pixel_frames", "_bindings")}
        step = _pin_pixels(step, job.get("fact_nodes", {}))
        bindings = {name: job.get("fact_nodes", {}).get(name, {}).get("binding")
                    for name in references(_inputs(step)) if name in known}
        if any(bindings.values()):
            step["_bindings"] = {k: v for k, v in bindings.items() if v}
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


def _reload_frame(session, job, summary, *, history=False):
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
            if not history and meta.get("calibration_version") != session.cell.revision:
                return
            if not history and meta.get("last_action_id", "") != (session.log.latest_action(job["cell"]) or ""):
                return
            frame = {**summary, "rgb": archive["rgb"], "depth": archive["depth"]}
            if history:
                return dict(frame, stale=True, historical=True)
            record_artifacts(session, "capture_keyframe", {}, frame)
            return frame
    except (OSError, ValueError, KeyError, EOFError):
        return


def _identity(job, value, revision):
    token = value.get("instance_ref") if isinstance(value, dict) else None
    if isinstance(token, dict) and token.get("instance_id"):
        row = job.get("visual_instances", {}).get(token["instance_id"])
        if (row and row.get("calibration") == revision and
                token == dict(instance_id=token["instance_id"], target=row.get("target"))):
            return deepcopy(token)


def identity_inputs(job, args, revision):
    """Only an explicit validated instance handle may outlive its source image."""
    fields = defaultdict(set)
    for path in reference_paths(args):
        key, _, field = path.partition(".")
        fields[key].add(field)
    for key, used in fields.items():
        if (used == {"instance_ref"} and job.get("fact_nodes", {}).get(key, {}).get("tool")
                in ("segment", "locate", "find_object") and current(job, key)
                and _identity(job, job["facts"].get(key), revision)):
            yield key


def _detach_identity(job, key, value, revision):
    node = job.get("fact_nodes", {}).get(key)
    if not node or node["tool"] not in ("segment", "locate", "find_object"):
        return
    token = _identity(job, value, revision)
    if token:
        # Preserve only the handle. Accessing any measurement still requires
        # resolving the original reader against a valid exposure.
        job["facts"][key] = dict(instance_ref=token)
        node.update(identity_only=True, status="frozen", stale_input=True, deps={},
                    frames=[], frame_paths={}, observation_derived=False, array=False)
        return token


def _archive(job, key):
    """Only the last displaced value is retained here. The journal keeps older events."""
    if key in job["facts"]:
        node = job.get("fact_nodes", {}).get(key, {})
        if not node.get("identity_only"):
            job.setdefault("historical_facts", {})[key] = dict(
                value=job["facts"][key], version=job.get("fact_versions", {}).get(key),
                tool=node.get("tool"), frames=node.get("frames", []), run_epoch=node.get("run_epoch"))


def _resume_viewpoint(session, job):
    """Keep the unresolved objective and attempt counts, never a pre-restart offer."""
    from harness.planner.exploration import digest
    pending = job.pop("pending_probe_request", None)
    prior = job.pop("viewpoint_request", None) or pending
    for field in ("pose_attempts", "stagnation", "probe_guidance", "observation_progress"):
        job.pop(field, None)
    for state in job.get("feature_progress", {}).values():
        # The trial count and failed-view history survive. An old success cannot
        # close a feature in the new scene until its evidence is measured again.
        fields = set(state.get("missing_features", ())) | set(state.get("evidence", ()))
        state.update(missing_features=sorted(fields), satisfied=False, evidence=[], exposures=[],
                     frames=[], hypotheses=[], reviews=[])
    if not prior:
        return
    job.pop("probes", None)
    epoch = job.get("run_epoch", 0) + 1
    contract = job.get("phase_contract") or {}
    if contract.get("target_id") != prior.get("target_id"):
        contract = {}
    request = {k: prior[k] for k in ("objective", "target_id", "instance_id", "feature", "scene_id",
                                     "need_joints", "count") if k in prior}
    fields = set(prior.get("missing_features") or ()) | set(contract.get("required_features", ()))
    if prior.get("feature"):
        fields.add(prior["feature"])
    request.update(phase=job.get("phase"), missing_features=sorted(fields),
                   calibration=session.cell.revision, run_epoch=epoch, epoch=session.log.latest_action(job["cell"]),
                   located=False, view_recoverable=True, refresh_required=True, frames=[], evidence=[],
                   instruction="Refresh the current scene, arm state and required features. "
                               "Supply a new authorized candidate or identify the specific missing input.")
    request["request_id"] = "view-" + digest([job["id"], request])[:20]
    job["viewpoint_request"] = request


def begin_run(session, job):
    """Claim a resumed job exactly once in this executor. No I/O against the workcell."""
    active = session.__dict__.setdefault("_active_run_epochs", {})
    identity = job["id"]
    if identity in active and active[identity] == job.get("run_epoch"):
        return False
    session.log.assert_current(job)
    nodes, ledger = job.get("fact_nodes", {}), job.get("observation_sources", {})
    changed = {key for key in job["facts"] if key not in nodes or live_input(nodes[key])
               or key in ledger or nodes[key].get("status") == "refreshing"}
    # Include aliases and pure descendants even on older checkpoints that have no
    # observation_derived flag. Keep the graph intact for on-demand reconstruction.
    while True:
        more = {k for k, node in nodes.items() if k not in changed and changed.intersection(node.get("deps", {}))}
        if not more:
            break
        changed.update(more)
    for key in changed:
        node = nodes.get(key)
        value = job["facts"].get(key)
        _archive(job, key)
        job["facts"].pop(key, None)
        ledger.pop(key, None)
        job.get("fact_tools", {}).pop(key, None)
        if node is None:
            continue
        node["status"] = "historical"
        _detach_identity(job, key, value, session.cell.revision)
    for path in list(job.get("relative_goals", {})):
        if not session.log.has_dispatched_child(identity, path) and not session.log.has_receipt(identity, path):
            job["relative_goals"].pop(path)
    if changed:
        job.pop("assessment", None)
        job.pop("observed_effects", None)
    for field in ("planned_image_ids", "image_delivery", "instruction_exposures",
                  "last_motion_preview", "last_motion_check", "last_controller_wait"):
        job.pop(field, None)
    _resume_viewpoint(session, job)
    job["resumed_plan_version"] = job.get("version", 0)
    session.log.save(job, advance_run=True)
    active[identity] = job["run_epoch"]
    for field in ("_fact_cache", "pending_images", "search_failures", "retry_frames", "recovery_frames"):
        getattr(session, field, {}).pop(identity, None)
    session.memory.clear()
    session.log.event(identity, "execution_resumed", run_epoch=job["run_epoch"],
                      historical=sorted(changed), checkpoint_version=job["checkpoint_version"])
    return True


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
            elif node.get("identity_only"):
                self.missing.add(key)
            elif node.get("array"):
                cached = self.cache.get(key)
                if cached and cached[0] == node["version"]:
                    self.facts[key] = cached[1]
                else:
                    self.missing.add(key)
        self.missing.update(job["sources"].keys() - self.nodes.keys())
        self.missing.update(job.get("historical_facts", {}).keys() - self.facts.keys())

    def prefix(self, done, count):
        for i, step in enumerate(done[:count]):
            path = self.job.get("paths", {}).get(str(i), f"v{self.job['version']}/{i}")
            key = step.get("as", step["tool"])
            if step["tool"] == "remember":
                key = step["args"]["name"]
            node = self.nodes.get(key)
            if node and (node["path"] != path or not current(self.job, key)
                         or node.get("calibration", self.session.cell.revision) != self.session.cell.revision
                         or node.get("identity_only")
                         or live_input(node) and node.get("epoch") != self.session.log.latest_action(self.job["cell"])):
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
            for parent in references(_inputs(src["step"])):
                visit(parent)
        for key in references(_inputs(step)):
            visit(key)

    def _other_names(self, key, step, spec):
        identity = _semantic(step, spec)
        if not identity:
            return []
        deps = set(references(_inputs(step)))
        return [name for name, node in self.nodes.items()
                if name != key and name not in deps and node.get("semantic") == identity
                and not node.get("alias") and not node.get("superseded_by")]

    def begin_refresh(self, key, step):
        """Commit unavailability *before* running a replacement reader or reserving its budget."""
        job = self.job
        tool = job.get("tool_aliases", {}).get(step["tool"], step["tool"])
        spec = self.session.catalog.specs.get(tool)
        if not spec or spec.writes or tool == "remember":
            return
        others = self._other_names(key, step, spec)
        old = [k for k in [key, *others] if k in job["facts"]]
        if not old:
            return
        # In-place calculations must finish reading the old values from their private
        # bindings. They can never be rebuilt by following a cycle on a later retry.
        consumed = set(references(_inputs(step)))
        snapshot = {k: self.facts[k] for k in consumed if k in self.facts}
        for name in old:
            _archive(job, name)
            self.invalidate(name)
            if name in self.nodes:
                self.nodes[name]["status"] = "refreshing"
            if name != key:
                job["sources"].pop(name, None)
        self.facts.update(snapshot)
        if key in old:
            job["sources"].pop(key, None)
        self.session._checkpoint(job)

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
        replacing_frame = self.nodes.get(key, {}).get("tool") in (
            "capture", "capture_keyframe", "capture_multi", "capture_after_move")
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            if include or name != key:
                old = self.facts.get(name)
                parents = self.nodes.get(name, {}).get("deps", {})
                self._drop(name)
                if (replacing_frame and name != key and
                        _detach_identity(self.job, name, old, self.session.cell.revision)):
                    for parent in parents:
                        self.children[parent].discard(name)
                    self.facts[name] = self.job["facts"][name]
            todo.extend(self.children.get(name, ()))
        return seen - {key}

    def invalidate_policy(self, key):
        """Remove barred observations, retaining only previously issued identity tokens.

        A new camera/tool restriction can invalidate a frame and its segmentation together.
        Requiring that segmentation to run again would make the original identity unusable.
        """
        saved = {}
        for name, node in self.nodes.items():
            if node.get("tool") not in ("segment", "locate", "find_object"):
                continue
            value = self.facts.get(name)
            ref = value.get("instance_ref") if isinstance(value, dict) else None
            if ref and name in identity_inputs(self.job, f"${name}.instance_ref", self.session.cell.revision):
                saved[name] = dict(instance_ref=deepcopy(ref))
        changed = self.invalidate(key)
        for name in saved.keys() & (changed | {key}):
            node = self.nodes[name]
            for parent in node["deps"]:
                self.children[parent].discard(name)
            node.update(deps={}, frames=[], frame_paths={}, array=False, status="frozen", identity_only=True,
                        stale_input=True, observation_derived=False)
            self.job["sources"].pop(name, None)
            self.facts[name] = self.job["facts"][name] = saved[name]
            self.missing.discard(name)
        return changed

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
        return bool(live_input(node) or
                    spec and (spec.evidence or spec.observation))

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
        inputs = _inputs(step)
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
        identities = (set(identity_inputs(job, args, session.cell.revision))
                      if name in ("find_object", "check_holding") else set())
        if not writes and name not in _FRAME_READERS and spec.evidence != "feedback":
            for ref in reference_paths(inputs):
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
        if key in self.facts and self.nodes.get(key) and live_input(self.nodes[key]):
            _archive(job, key)
        changed = self.invalidate(key, include=False)
        deps = {k: self.versions[k] for k in references(inputs) if k in self.versions}
        if name == "find_object" and isinstance(value, dict):
            # An existing measurement may be selected by ID or as an automatic
            # cross-view handoff. Invalidate its consumers on replacement too.
            frame_ids = value.get("frame_ids")
            if isinstance(frame_ids, (list, tuple)):
                frames.update(fid for fid in frame_ids if isinstance(fid, str) and fid)
            deps.update({k: self.versions[k] for k in value.get("measurement_inputs", ())
                         if k in self.versions})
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
        bindings = {k: self.nodes[k]["binding"] for k in deps if self.nodes[k].get("binding")}
        self.nodes[key] = dict(version=version, deps=deps, tool=name, path=path, array=transient(value),
                               epoch=epoch, run_epoch=job.get("run_epoch"), calibration=session.cell.revision, stale_input=stale,
                               observation_derived=bool(parents or frames or spec.evidence or spec.observation),
                               scope=_scope(step), input_scopes=scopes,
                               semantic=_semantic(step, spec), binding=_binding(step, value), input_bindings=bindings,
                               frames=sorted(frames), frame_paths=paths, status="frozen" if frozen else "valid",
                               target_id=step.get("target_id"), feature=step.get("feature", "center"), alias=alias)
        if identities:
            self.nodes[key]["identity_deps"] = sorted(identities.intersection(deps))
        if not frozen and (deps or transient(value) or live_input(self.nodes[key]) or name in _FRAME_READERS):
            job["sources"][key] = dict(step=deepcopy(step), path=path)
            if step.get("depends_on") and not step.get("_snapshot"):
                job["sources"][key]["depends_on_versions"] = {
                    k: deps[k] for k in references(step["depends_on"]) if k in deps}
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
        if not alias and not frozen:
            for old in self._other_names(key, step, spec):
                if old in job["facts"]:
                    _archive(job, old)
                changed.update(self.invalidate(old))
                old_node = self.nodes[old]
                old_node["superseded_by"] = key
                job["sources"].pop(old, None)
                if (not stale and old_node.get("binding") == self.nodes[key]["binding"]
                        and old_node.get("calibration") == session.cell.revision):
                    # Older symbolic references can follow this slot, but never
                    # copy an unbound pixel selection or a different instance.
                    link = dict(tool="remember", args=dict(name=old, value="$" + key),
                                target_id=step.get("target_id"), feature=step.get("feature", "center"),
                                scene=step.get("scene"))
                    self.publish(old, value, link, old_node["path"], alias=True, eager=False)
        rule = job["task"].get("verification")
        binding = self.nodes[key].get("binding")
        selection = isinstance(value, dict) and isinstance(value.get("selection"), dict)
        # Observations taken to reconcile an interrupted device are diagnostic.
        # A probe of a different arm must not bind the eventual acceptance test.
        if (binding or selection) and rule and not job.get("reobserve") and key in references(rule):
            # Keep the acceptance condition and the original physical identity immutable.
            previous = job.get("verification_binding", {})
            check = previous["step"] if previous.get("rule") == rule else dict(tool="verify", args=rule)
            if binding:
                check.setdefault("_bindings", {}).setdefault(key, deepcopy(binding))
            if selection and key not in check.get("_candidate_versions", {}):
                check = bind_selection(check, self.facts, self.versions)
            job["verification_binding"] = dict(rule=deepcopy(rule), step=check)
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

    def prepare(self, step, *, pure_only=False, purpose="live"):
        if purpose != "live":
            raise StaleReference("history is read-only: use ensure(key, purpose='history') for review")
        step = _pin_pixels(step, self.nodes)
        # Bind while the original selection is still available, before rehydration
        # can change its frame and candidate order.
        step = bind_selection(step, self.facts, self.versions)
        identities = set(identity_inputs(self.job, _inputs(step), self.session.cell.revision))
        for key in dict.fromkeys(references((step.get("args", {}), step.get("depends_on", ())))):
            if key not in identities:
                self.ensure(key, pure_only=pure_only)
        for key in references(step.get("when_true")):
            if key in self.job["sources"]:
                self.ensure(key, pure_only=pure_only)
        for key, binding in step.get("_bindings", {}).items():
            if self.nodes.get(key, {}).get("binding") != binding:
                raise StaleReference(f"target_identity_changed: rebind {key} to the intended instance and reference")
        if step.get("_snapshot") and not getattr(self.session, "observation_only", False):
            from harness.runtime.plan_guard import check_inputs
            check_inputs(self.session, self.job, step)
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

    def ensure(self, key, *, pure_only=False, purpose="live"):
        if purpose == "history":
            saved = self.job.get("historical_facts", {}).get(key)
            value = deepcopy(saved["value"] if saved else self.job["facts"][key])
            return _reload_frame(self.session, self.job, value, history=True) or value
        if purpose != "live":
            raise ValueError("Unknown fact purpose")
        if key in self.nodes and not current(self.job, key):
            self.missing.add(key)
            self.facts.pop(key, None)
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
        for parent, version in source.get("depends_on_versions", {}).items():
            if self.versions.get(parent) != version or not current(self.job, parent):
                raise StaleReference(f"stale_literal: rebuild {key} using the new {parent}")
        for parent, scope in node.get("input_scopes", {}).items():
            if self.nodes.get(parent, {}).get("scope") != scope:
                raise StaleReference(f"target_identity_changed: rebind {key} to the intended target")
        if name in _SNAPSHOTS or not node.get("alias") and not self.session.resolve(name)["retry_safe"]:
            raise StaleReference(f"explicit_step_required: {key}")
        if (key not in self.refresh and current(self.job, key)
                and node.get("status") == "valid" and name in _FRAME_READERS):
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
            for parent, binding in node.get("input_bindings", {}).items():
                if self.nodes.get(parent, {}).get("binding") != binding:
                    raise StaleReference(f"target_identity_changed: rebind {key} to the intended instance and reference")
            if key in self.refresh:
                self.begin_refresh(key, step)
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
