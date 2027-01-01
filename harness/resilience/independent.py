"""Bounded stationary observations while a task step or a physical proof remains unresolved."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from uuid import uuid4

import numpy as np

from harness.operator.directives import conflict
from harness.planner.advice import search_hint
from harness.planner.exploration import digest
from harness.planner.feature_progress import reasons
from harness.planner.progress import BudgetSpent, check_request, limits, tool_stage
from harness.registry.catalog import substitute
from harness.resilience import recovery
from harness.resilience.viewpoint import missing_observation, view_request
from harness.runtime.execution import Invocation, observation_only
from harness.runtime.journal import ActionInterrupted, MotionLocked, Unresolved, compact
from harness.runtime.observations import ImagePixels, current, exposure_groups, frame_metadata, references
from harness.skills.compat_tools import image_upload_allowed
from harness.validation.verification import gaps_of


class _Interrupted(RuntimeError):
    pass


class _ReadJob(dict):
    """Isolate read-side search state, including during nested call-budget checkpoints."""

    def __init__(self, job):
        limits(job)
        super().__init__(job)
        self.parent = job
        for key in ("failure_origin", "search_recovery", "search_misses", "failed_computations"):
            self.pop(key, None)
        self["visual_instances"] = {}
        self["human_advice"] = deepcopy(job.get("human_advice", []))

    @property
    def task_checkpoint(self):
        self.sync_counters()
        return self.parent

    def sync_counters(self):
        for key in ("calls", "captures"):
            if key in self:
                self.parent[key] = self[key]


_STOPS = (ActionInterrupted, MotionLocked, Unresolved, _Interrupted)
_PIXELS = ("box_xyxy", "roi_xyxy", "roi", "uv", "pixel", "pixel_a", "pixel_b", "uv_left", "uv_right")
_SEARCH = {"segment", "locate", "find_object", "measure", "inspect", "measure_region"}


def _frames(obj):
    if isinstance(obj, dict):
        if frame_metadata(obj) and isinstance(obj.get("rgb"), np.ndarray):
            yield obj
        else:
            for child in obj.values():
                yield from _frames(child)
    elif isinstance(obj, (tuple, list)):
        for child in obj:
            yield from _frames(child)


class _Observations:
    """Private bindings and search state. The task owns the counters and the journal."""

    def __init__(self, supervisor, job, report, *, task_batch=False):
        self.task_batch = task_batch
        self.session, self.job, self.report = supervisor.session, job, report
        self.catalog = self.session.catalog
        self.live, self.deps = {}, {}
        self.scratch = _ReadJob(job)
        self.seen_images, self.attempted = set(), {}
        self.count, self.completed = 0, 0
        previous = report.get("observation_recovery", {})
        self.state = report["observation_recovery"] = dict(
            status="running", completed=0, used=previous.get("used", {}), round=0)
        self.records = report.setdefault("observations", {})
        self.failures = []
        self.other_view = None
        self.handoff = None
        self.stage = None
        self.targets = self.state["pending_targets"] = previous.get("pending_targets", {})
        if not self.targets and "target_not_found" in report.get("observation_gaps", ()):
            self.targets["legacy"] = dict(tool="", args={}, error="target_not_found", gaps=["target_not_found"])

    def check(self):
        from harness.grasp.holding_reports import active_report
        log, job = self.session.log, self.job
        signal = log.load(job["id"])["signal"]
        if signal or log.outstanding(job["cell"]) or log.motion_lock(job["cell"]):
            raise _Interrupted(signal or "unresolved controller action")
        if self.task_batch:
            if (log.latest_action(job["cell"]) != self.report["epoch"]
                    or self.session.cell.revision != self.report["calibration"]):
                raise _Interrupted("scene changed during independent observations")
            return
        if active_report(self.session, job) is not self.report or self.report.get("physical_proof"):
            raise _Interrupted("holding report changed")

    @contextmanager
    def isolated(self, args):
        # Copy only the selected track. A failed read cannot change its footprint,
        # last exposure, appearance, the outer failure or the physical baseline.
        target = args.get("target")
        if isinstance(target, dict) and isinstance(target.get("instance_id"), str):
            token = target["instance_id"]
            row = self.job.get("visual_instances", {}).get(token)
            if (isinstance(row, dict) and row.get("target") == target.get("target")
                    and row.get("calibration") == self.session.cell.revision):
                self.scratch["visual_instances"].setdefault(token, deepcopy(row))
        self.scratch.pop("failure_origin", None)
        self.scratch.pop("search_recovery", None)
        caches = (self.session.search_failures, self.session.recovery_frames)
        key = self.job["id"]
        saved = [cache.pop(key, None) for cache in caches]
        stamp = getattr(self.session, "_read_stamp", None)
        try:
            yield
        finally:
            self.scratch.sync_counters()
            self.session._read_stamp = stamp
            for cache, value in zip(caches, saved):
                cache.pop(key, None)
                if value is not None:
                    cache[key] = value

    def current(self, frame):
        info = frame_metadata(frame)
        return (info and not info.get("stale") and not gaps_of(frame)
                and info.get("last_action_id", "") == (self.report["epoch"] or "")
                and info.get("calibration_version", self.report["calibration"]) == self.report["calibration"]
                and self.session._latest_exposures.get(info.get("camera")) == frame["frame_id"])

    def validate(self, name, raw, args):
        for frame in _frames(args):
            if not self.current(frame):
                raise ValueError("stale_frame: use the latest local exposure")
        frame = args.get("frame")
        if frame is not None and isinstance(frame, dict):
            if not isinstance(raw.get("frame"), str) or not self.current(frame):
                raise ValueError("unavailable_frame: reference a current local capture")
        # E checks ImagePixels, masks and arrays, including detached region boxes.
        # A literal box can only describe an exposure supplied to this R round.
        for group in list(exposure_groups(name, args)) or [args]:
            for field in _PIXELS:
                value = group.get(field)
                if value is None or isinstance(value, ImagePixels):
                    continue
                views = list(_frames(group))
                if len(views) != 1 or views[0]["frame_id"] not in self.seen_images:
                    raise ValueError(f"box_frame_changed: bind {field} to the reviewed frame")
        if name in ("capture", "capture_keyframe", "find_object") and "save" in args:
            args["save"] = False

    def reserve(self, stage, kind):
        # A report detour inherits its interrupted operation's failure budget.
        # A different repair category is scoped to the same incident, not a
        # fresh set of allowances for each camera or tool suggested by R.
        failure = self.job.get("failure", {})
        incident = failure.get("incident_id")
        if incident or self.task_batch:
            if stage != failure.get("recovery_stage"):
                failure = dict(failure, recovery_stage=stage, incident_id=digest([incident, stage]))
            used, caps = recovery.repair_state(self.job, self.catalog, failure)
            self.state["used"][stage] = used
        else:
            used = self.state["used"].setdefault(stage, dict(local=0, model=0))
            caps = recovery.repair_caps(self.job, stage)
        if not recovery.can_repair(used, caps, kind):
            return False
        self.check()
        maximum = limits(self.job)["calls"]
        if maximum is not None and self.job.get("calls", 0) >= maximum:
            raise BudgetSpent("calls budget exhausted. Use /extend to increase it.")
        if kind == "model":
            check_request(self.job, "repair")
            self.job["replans"] = self.job.get("replans", 0) + 1
        used[kind] += 1
        return True

    def options(self, step, name, args):
        from harness.grasp.holding_reports import independent
        if self.job["task"].get("budget", {}).get("max_read_methods", 4) < 2:
            return
        # Never transplant a box, mask, arm pose or camera-specific operator hint.
        frame = args.get("frame")
        outage = self.scratch.get("search_recovery", {}).get("reason") == "segment_unavailable"
        if (not outage and name in ("segment", "locate") and isinstance(frame, dict) and isinstance(args.get("target"), str)
                and args.get("box_xyxy") is None and not search_hint(self.job, args["target"], frame["camera"])):
            for other in _frames(self.live):
                if self.current(other) and other["camera"] != frame["camera"]:
                    yield name, dict(args, frame=other)
        if (self.catalog.specs[name].observation and not args.get("camera") and not args.get("poses")
                and frame is None and not args.get("evidence")):
            inventory = self.session.cell.inventory
            for tool, inputs in recovery.alternatives(self.catalog, name, args, inventory, [],
                                                      roles=inventory.resolve_roles(step.get("roles"))):
                if inputs.get("camera") != inventory.choose("camera", None):
                    yield tool, inputs
        for tool, inputs in recovery.read_candidates(self.session, self.job, step, name, args):
            if independent(self.session, self.job, tool, resolve_alias=False):
                yield tool, inputs

    def failure(self, step, key, name, error, *, gaps=(), **detail):
        row = {"tool": name, "as": key, "args": compact(step.get("args", {})), "error": str(error)[:300],
               "target_id": step.get("target_id"), "gaps": list(gaps) or reasons(error), **detail}
        for field in ("feature", "required_features", "scene"):
            if step.get(field):
                row[field] = step[field]
        if step.get("roles"):
            row["roles"] = step["roles"]
        self.failures.append(row)
        self.session.log.event(self.job["id"], "independent_observation_failure", **row)

    def target_result(self, step, key, name):
        # A replacement camera, view score or set of proposals is useful context
        # for R, but does not establish that a requested object has been found.
        if name not in _SEARCH:
            return
        args = step.get("args", {})
        if name in ("measure", "measure_region", "inspect") and not any(
                field in args for field in ("selector", "component", "lower", "upper", "roi")):
            return
        for target, row in list(self.targets.items()):
            old = row.get("target_id") or row["args"].get("target")
            new = step.get("target_id") or args.get("target")
            if (row.get("feature") and row.get("feature") != step.get("feature")
                    or row.get("required_features") and
                    missing_observation(self.session, self.job, row, self.live.get(key))):
                continue
            if target == "legacy" or old == new and (old or key == row.get("as")):
                self.targets.pop(target)

    def invoke(self, step, key, name, args, *, local=False):
        scope = dict(target_id=step.get("target_id"), scene=step.get("scene"), method=name,
                     feature=step.get("feature"), required_features=step.get("required_features"),
                     target=args.get("target", args.get("selector")))
        signature = digest([scope, args, [frame["frame_id"] for frame in _frames(args)]])
        if signature in self.attempted:
            if not local:
                prior = self.attempted[signature]
                self.failure(step, key, name, prior["error"], gaps=prior["gaps"], repeated=True)
            return False
        if local and not self.reserve(tool_stage(self.catalog, name), "local"):
            return False
        self.check()
        self.count += 1
        path = f"{self.report['path']}.independent.{self.count}"
        with self.isolated(args):
            reader = Invocation(self.session, self.scratch, path, search_scope=scope)
            output = None
            try:
                output = reader.invoke(name, args)
                gaps = gaps_of(output) or missing_observation(self.session, self.job, step, output)
                if isinstance(output, dict) and (output.get("ok") is False or output.get("quality", {}).get("ok") is False):
                    gaps = gaps or ["quality_failed"]
                if output is None:
                    gaps = ["missing_observation"]
                if not gaps and any(not self.current(frame) for frame in _frames(output)):
                    gaps = ["stale_frame"]
                error = ", ".join(gaps)
            except (BudgetSpent, *_STOPS):
                raise
            except Exception as exc:
                error, gaps = f"{type(exc).__name__}: {exc}", []
            proposals = self.regions(reader, output, key, step, args)
            if error:
                self.failure(step, key, name, error, gaps=gaps, local=local, region_proposals=proposals,
                             origin=compact(self.scratch.get("failure_origin")),
                             search=compact(self.scratch.get("search_recovery")),
                             frames=[frame_metadata(f) for f in _frames(args)])
                self.attempted[signature] = self.failures[-1]
                return False
        self.check()
        self.prune()
        self.deps[key] = self.sources(step, args)
        self.live[key] = output
        self.records[key] = dict(tool=name, result=compact(output))
        if proposals and "regions" not in proposals:
            self.records[key]["region_proposals"] = proposals
        self.target_result(step, key, name)
        self.completed += 1
        self.state["completed"] = self.completed
        return True

    def sources(self, step, args):
        raw = step.get("args", {})
        deps = set(references(raw))
        # A successful alternate camera must depend on its actual exposure.
        if isinstance(args.get("frame"), dict):
            deps.difference_update(references(raw.get("frame")))
            deps.update(k for k, value in self.live.items() if any(f is args["frame"] for f in _frames(value)))
        return deps

    def prune(self):
        for key in list(self.live):
            if any(not self.current(frame) for frame in _frames(self.live.get(key))):
                self.invalidate(key)

    def regions(self, reader, output, key, step, args):
        """Expose E's actual proposals on a live frame, never as a successful identification."""
        info = dict(getattr(reader, "region_context", None) or {})
        if isinstance(output, dict) and output.get("region_proposals"):
            info.setdefault("regions", output["region_proposals"])
        regions, frame = info.get("regions"), args.get("frame")
        if (isinstance(regions, dict) and not gaps_of(regions) and isinstance(frame, dict)
                and regions.get("frame_id") == frame.get("frame_id") and self.current(frame)):
            for alias in self.live:
                saved = self.records[alias]
                if saved["tool"] == "discover_regions" and saved["result"].get("frame_id") == frame["frame_id"]:
                    return compact(dict(info, binding=alias))
            label = key + "_regions"
            if label not in self.live:
                self.live[label] = regions
                self.records[label] = dict(tool="discover_regions", result=compact(regions))
                self.deps[label] = self.sources(step, args)
                info["binding"] = label
        return compact(info)

    def invalidate(self, key):
        pending = [key]
        while pending:
            old = pending.pop()
            self.live.pop(old, None)
            self.deps.pop(old, None)
            pending.extend(k for k, parents in self.deps.items() if old in parents)

    def batch(self, steps):
        from harness.grasp.holding_reports import independent
        seen = set()
        for step in steps:
            self.check()
            if not isinstance(step, dict) or not isinstance(step.get("tool"), str):
                self.failure({}, "", "", "invalid observation step")
                continue
            name = self.job.get("tool_aliases", {}).get(step["tool"], step["tool"])
            key = step.get("as", step["tool"])
            if not isinstance(key, str) or not key or key in ("roles", "task") or key in seen:
                self.failure(step, "", name, "invalid or duplicate observation name")
                continue
            seen.add(key)
            self.invalidate(key)
            start = len(self.failures)
            try:
                if name in self.catalog.specs and not independent(self.session, self.job, name, resolve_alias=False):
                    spec = self.session.resolve(name)
                    if not spec["bound"] and spec["retry_safe"]:
                        self.failure(step, key, name, "unavailable_tool")
                    else:
                        self.session.log.event(self.job["id"], "independent_observation_blocked", tool=name)
                    continue
                raw = step.get("args", {})
                roles = self.session.cell.inventory.resolve_roles(step.get("roles"))
                bindings = {**self.live, "task": self.job["task"], "roles": roles}
                # A persistent identity is not a previous image, mask, index or pose.
                target = raw.get("target") if isinstance(raw, dict) else None
                if isinstance(target, str) and target.startswith("$") and target.endswith(".instance_ref"):
                    parent = target[1:].partition(".")[0]
                    fact = self.job.get("facts", {}).get(parent)
                    if (parent not in bindings and current(self.job, parent)
                            and isinstance(fact, dict) and "instance_ref" in fact):
                        bindings[parent] = dict(instance_ref=deepcopy(fact["instance_ref"]))
                missing = set(references(raw)) - bindings.keys()
                if missing:
                    # The failed producer owns this repair. Never run a downstream
                    # consumer with a previous value or charge it a second retry.
                    self.failure(step, key, name, f"missing_dependency: {sorted(missing)}",
                                 gaps=["missing_dependency"], blocked_by=sorted(missing))
                    continue
                args = substitute(raw, bindings)
                if not isinstance(args, dict) or name not in self.catalog.specs:
                    raise ValueError("unknown tool or invalid arguments")
                self.validate(name, raw, args)
                if issue := conflict(self.catalog, self.job, name, args=args, target_id=step.get("target_id")):
                    raise ValueError(issue)
                if self.invoke(step, key, name, args):
                    continue
                if self.task_batch:
                    # The main incident owns retries and plan revision for task steps.
                    continue
                maximum = self.job["task"].get("budget", {}).get("max_read_methods", 4)
                for index, (tool, inputs) in enumerate(self.options(step, name, args), start=1):
                    if index >= maximum:
                        break
                    if conflict(self.catalog, self.job, tool, args=inputs, target_id=step.get("target_id"),
                                candidate=True):
                        continue
                    if self.invoke(step, key, tool, inputs, local=True):
                        del self.failures[start:]
                        break
            except (BudgetSpent, *_STOPS):
                raise
            except Exception as exc:
                self.failure(step, key, name, f"{type(exc).__name__}: {exc}")

    def other_wrist(self, request):
        """Collect one static view per incident. It never clears a pinned source or quality gate."""
        if not request or self.other_view:
            return
        self.other_view = request
        if not request["automatic"]:
            return
        self.check()
        steps = request["steps"]
        needs_pose = any(row["tool"] == "find_object" for row in steps)
        frame = next((f for f in _frames(self.live) if self.current(f) and f["camera"] == request["camera"]
                      and (not needs_pose or f.get("arm") == request["arm"]
                           and f.get("T_base_camera") is not None)), None)
        if any(row["as"] in self.live for row in steps):
            return
        stage = self.job.get("failure", {}).get("recovery_stage") if self.task_batch else None
        if not self.reserve(stage or "vision", "local"):
            return
        attempts = self.job.setdefault("view_attempts", {})
        seen = attempts.setdefault(request["scope"], [])
        for camera in (request["source_camera"], request["camera"]):
            if camera not in seen:
                seen.append(camera)
        if len(attempts) > 64:
            del attempts[next(iter(attempts))]
        self.session.log.event(self.job["id"], "view_requested", camera=request["camera"],
                               parent_path=self.report["path"], run_epoch=self.job.get("run_epoch"),
                               incident_id=self.job.get("failure", {}).get("incident_id"),
                               arm=request["arm"], source_camera=request["source_camera"],
                               target_id=request.get("target_id"), feature=request["feature"], reason=request["reason"])
        for row in steps:
            if frame is not None and row["tool"] == "capture_keyframe":
                self.live[row["as"]] = frame
                self.records[row["as"]] = dict(tool=row["tool"], result=compact(frame))
                continue
            args = substitute(row["args"], self.live)
            if not self.invoke(row, row["as"], row["tool"], args):
                break
            if row["tool"] == "find_object":
                self.handoff = self.publish_location(request, row, args)
                if self.handoff:
                    self.state["handoff"] = self.handoff

    def publish_location(self, request, row, args):
        """Commit only one measured result after validating its exposure and reference frame."""
        from harness.perception.active_view import pose, xyz
        from harness.runtime.fact_store import FactStore
        frame, result = args["frame"], self.live[row["as"]]
        session, job = self.session, self.job
        target = request["target"]
        if (not isinstance(result, dict) or result.get("target") != target or not self.current(frame)
                or frame.get("calibration_version") != session.cell.revision
                or frame.get("pose_source") not in ("stationary_bracket", "simulator_snapshot")
                or not result.get("quality", {}).get("ok") or gaps_of(result)
                or any(frame.get(key) != result.get(key) for key in
                       ("camera", "arm", "frame_id", "calibration_version", "last_action_id"))
                or any(result.get(key) != request[key] for key in ("camera", "arm"))):
            return
        if isinstance(target, dict) and "instance_id" in target:
            track = job.get("visual_instances", {}).get(target["instance_id"], {})
            if (result.get("instance_ref") != target or track.get("target") != target["target"]
                    or track.get("calibration") != session.cell.revision
                    or track.get("target_id") and request.get("target_id")
                    and track["target_id"] != request["target_id"]):
                return
        try:
            transform = pose(frame.get("T_base_camera"))
            rotation = transform[:3, :3]
            p = rotation @ xyz(result.get("point_camera_m")) + transform[:3, 3]
            if (not np.allclose(p, xyz(result.get("point_base_m")), rtol=0, atol=1e-8)
                    or not np.allclose(transform, pose(result.get("T_base_camera")), rtol=0, atol=1e-8)):
                return
            value = dict(result, observation_handoff=True)
            for kind in ("axis", "normal", "direction"):
                if result.get(kind + "_camera") is not None:
                    direction = rotation @ xyz(result[kind + "_camera"])
                    if not np.linalg.norm(direction):
                        return
                    if kind + "_base" in result and not np.allclose(direction, xyz(result[kind + "_base"])):
                        return
                    value[kind + "_base"] = direction.tolist()
            if result.get("T_camera_object") is not None:
                measured = transform @ pose(result["T_camera_object"])
                if "T_base_object" in result and not np.allclose(measured, pose(result["T_base_object"])):
                    return
                value["T_base_object"] = measured.tolist()
        except (TypeError, ValueError, np.linalg.LinAlgError):
            return
        self.check()
        # The source in the fact graph can reacquire this same camera, never
        # a reference into the private batch or a previous exposure's pixels.
        key = "alternate_location_" + uuid4().hex[:12]
        source = dict(row, args={k: v for k, v in args.items() if k != "frame"})
        source["as"] = key
        value.pop("region_proposals", None)
        fields = ("facts", "sources", "fact_nodes", "fact_versions", "fact_tools", "observation_sources")
        staged = dict(job, **{k: dict(job.get(k, {})) for k in fields})
        FactStore(session, staged).publish(key, compact(value), source, self.report["path"] + ".alternate")
        self.check()
        if not self.current(frame) or staged["fact_nodes"][key]["stale_input"]:
            return
        job.update({k: staged[k] for k in fields})
        job.pop("assessment", None)
        for field in ("pending_criteria", "criterion_status"):
            if field in staged:
                job[field] = staged[field]
        handoff = dict(binding=key, frame_id=frame["frame_id"], camera=frame["camera"], arm=frame["arm"],
                       target_id=request.get("target_id"), feature="center", requested_feature=request["feature"],
                       instruction="Use $" + key + ".point_base_m for this target only. "
                                   "A position cannot replace missing orientation, a pinned view or a grasp decision.")
        self.session.log.event(job["id"], "observation_handoff", parent_path=self.report["path"],
                          incident_id=job.get("failure", {}).get("incident_id"), run_epoch=job.get("run_epoch"),
                          **handoff)
        return handoff

    def context(self):
        self.prune()
        images = {}
        if image_upload_allowed(self.job, self.session.cell):
            for frame in _frames(self.live):
                rgb = frame["rgb"]
                if (self.current(frame) and rgb.dtype == np.uint8 and rgb.ndim == 3
                        and rgb.shape[2] == 3 and rgb.size):
                    images[frame["frame_id"]] = dict(frame_metadata(frame), kind="image", id=uuid4().hex,
                        source="independent", rgb=rgb.copy(), shape=list(rgb.shape), dtype="uint8")
        self.seen_images = set(images)
        return dict(failures=deepcopy(self.failures), round=self.state["round"], images=list(images.values()),
                    view_request=deepcopy(self.other_view), handoff=deepcopy(self.handoff),
                    available={k: deepcopy(self.records[k]) for k in self.live},
                    instruction="Diagnose these failed observations. Supply a changed, independent replacement "
                    "using only $available_name references from this round. Reuse live frames for candidate boxes. "
                    "A proposed region alone has no identity. No writes, contact checks, grasp or lift.")

    def run(self, supervisor, steps, request_steps, require_plan):
        plans = set()
        require_plan = require_plan and request_steps is not None
        while isinstance(steps, list) and (steps or require_plan) and digest(steps) not in plans:
            plans.add(digest(steps))
            self.failures = []
            before, calls = self.completed, self.count
            self.batch(steps)
            self.check()
            for row in list(self.failures):
                if self.other_view:
                    break
                self.other_wrist(view_request(self.session, self.job, failure=row))
            for row in self.failures:
                if (isinstance(row["args"], dict) and ("target_not_found" in row["gaps"] or
                        row["tool"] in _SEARCH and ("target" in row["args"] or row.get("target_id")))):
                    target = row.get("target_id") or row["args"].get("target") or row["as"]
                    if not row.get("blocked_by"):
                        self.targets[digest([target, row.get("feature"), row.get("required_features")])] = row
            for row in self.targets.values():
                if row not in self.failures:
                    self.failures.append(row)
            if not self.failures:
                if self.completed > before and not require_plan:
                    self.state.update(status="complete")
                    self.report.pop("observation_error", None)
                    self.report.pop("observation_gaps", None)
                    return
                if not require_plan:
                    break
            else:
                roots = [row for row in self.failures if not row.get("blocked_by")] or self.failures
                failed = roots[0]["tool"]
                self.stage = self.stage or (tool_stage(self.catalog, failed) if failed else "vision")
                gaps = list(dict.fromkeys(g for row in roots for g in row["gaps"]))
                self.report["observation_gaps"] = gaps or ["independent_observation_failed"]
                self.report["observation_error"] = roots[0]["error"]
                if calls == self.count and any(row.get("repeated") for row in self.failures):
                    break
            require_plan = False
            if not request_steps or not self.reserve(self.stage or "vision", "model"):
                break
            self.state["round"] += 1
            context = self.context()
            self.check()
            steps = request_steps(supervisor, self.job, self.report, recovery=context)
            self.check()
        self.state.update(status="exhausted", blocker=self.report.get("observation_error") or "no viable observation")


def observe(supervisor, job, report, steps, *, request_steps=None, require_plan=False) -> None:
    """Execute the detour without mutating the interrupted plan or supplying grasp evidence."""
    run = _Observations(supervisor, job, report)
    with observation_only(supervisor.session, independent=True):
        try:
            run.run(supervisor, steps, request_steps, require_plan)
        except BudgetSpent as exc:
            job["exhausted"] = exc.key
            run.state.update(status="budget", blocker=str(exc))
        except _STOPS as exc:
            run.state.update(status="interrupted", blocker=str(exc))
        except Exception as exc:
            report["observation_error"] = f"{type(exc).__name__}: {exc}"[:300]
            run.state.update(status="exhausted", blocker=report["observation_error"])
        finally:
            run.prune()
            run.state["current"] = list(run.live)
            # Persist the completed diagnostic after any nested budget reservation.
            if run.count and job["task"].get("budget", {}).get("calls") is not None:
                supervisor.session.log.save(job)


def _remember_attempts(job, failure, rows):
    """Make failed sibling cameras visible to both R and the next plan revision."""
    attempts = list(failure.get("attempted_reads", ()))
    for row in rows:
        origin = row.get("origin") or {}
        args = row.get("args")
        camera = origin.get("camera") or (args.get("camera") if isinstance(args, dict) else None)
        if (row.get("tool") in ("capture", "capture_keyframe") and isinstance(args, dict)
                and isinstance(args.get("camera"), str) and not args["camera"].startswith("$")):
            camera = args["camera"]
        if not camera:
            camera = next((f.get("camera") for f in row.get("frames", ()) if f and f.get("camera")), None)
        if not isinstance(camera, str) or camera.startswith("$"):
            continue
        tool = origin.get("tool") or row.get("tool")
        if row.get("tool") in ("capture", "capture_keyframe"):
            tool = row["tool"]
        reason = origin.get("exception") or row["error"].split(":", 1)[0].split(",", 1)[0][:80]
        attempt = dict(tool=tool, camera=camera, reason=reason)
        if attempt not in attempts:
            attempts.append(attempt)
    if attempts:
        failure["attempted_reads"] = attempts[-12:]
        incident = job.get("recovery_incidents", {}).get(failure.get("incident_id"))
        if incident is not None:
            incident["attempted_reads"] = failure["attempted_reads"]


def collect_siblings(supervisor, job):
    """Collect diagnostics and any vetted alternate localization without advancing the cursor."""
    from harness.grasp.holding_reports import independent
    from harness.runtime.fact_store import FactStore
    from harness.planner.planning import ModelPlanner

    session = supervisor.session
    failure = job.get("failure", {})
    step = failure.get("step") or {}
    if not step or "independent_observations" in failure:
        return
    request = view_request(session, job)
    batch = []
    # A failed nested view may request help without opening any path beyond
    # the interrupted write, an operator command or a mandatory quality gate.
    read_ahead = (not job.get("quality_hold") and not job.get("operator_scope")
                  and independent(session, job, step.get("tool")))
    attempted = {recovery.read_key(session, job, step)} if read_ahead else set()
    failed_cameras = {row["camera"] for row in failure.get("attempted_reads", ())
                      if row.get("tool") in ("capture", "capture_keyframe") and isinstance(row.get("camera"), str)}
    for other in (job["steps"][job["position"] + 1:] if read_ahead else []):
        # A new action, explicit replan or guarded check is an ordering boundary.
        if not independent(session, job, other.get("tool")):
            break
        args = other.get("args") or {}
        if (other["tool"] in ("capture", "capture_keyframe") and isinstance(args, dict)
                and isinstance(args.get("camera"), str) and args["camera"] in failed_cameras):
            continue
        signature = recovery.read_key(session, job, other)
        if signature in attempted:
            continue
        attempted.add(signature)
        batch.append(other)
    if not batch and not (request and request["automatic"]):
        return
    report = dict(path=recovery.path_of(job), calibration=session.cell.revision,
                  epoch=session.log.latest_action(job["cell"]))
    run = _Observations(supervisor, job, report, task_batch=True)
    store = FactStore(session, job)
    needed = {key for item in batch for key in references(item.get("args"))}
    needed.discard(step.get("as", step["tool"]))
    for key in needed:
        if key in store.facts and key not in store.missing:
            run.live[key] = store.facts[key]
            run.records[key] = dict(tool=store.nodes.get(key, {}).get("tool"), result=compact(store.facts[key]))
    inherited = dict(run.records)
    with observation_only(session, independent=True):
        try:
            run.batch(batch)
            if request and run.failures:
                _remember_attempts(job, failure, run.failures)
                request = view_request(session, job)
            run.other_wrist(request)
            run.check()
        except BudgetSpent:
            raise
        except _STOPS as exc:
            return str(exc)
        except (TypeError, LookupError, ValueError, ArithmeticError) as exc:
            # Bad diagnostic inputs must reach R without changing the primary
            # error or bypassing cancellation, locks and the tool-call budget.
            run.failure(step, "diagnostic", step["tool"], f"{type(exc).__name__}: {exc}")
        finally:
            run.prune()
            _remember_attempts(job, failure, run.failures)
            summary = dict(successes={k: run.records[k] for k in run.live if inherited.get(k) is not run.records[k]},
                           failures=run.failures, read_only=True, handoff=run.handoff,
                           instruction="Only the handoff binding in task facts is reusable directly. Other results "
                                       "are diagnostics. Change the method or reference if these views fail.")
            failure["independent_observations"] = summary
            session.log.event(job["id"], "independent_observations", **summary)
            session._checkpoint(job)
    if isinstance(supervisor.advisor, ModelPlanner) and image_upload_allowed(job, session.cell):
        frames = {f["frame_id"] for key in summary["successes"] for f in _frames(run.live[key])}
        if frames:
            queue = session.pending_images.setdefault(job["id"], [])
            queued = {image.get("frame_id") for image in queue}
            queue.extend(image for image in run.context()["images"] if image["frame_id"] in frames - queued)
