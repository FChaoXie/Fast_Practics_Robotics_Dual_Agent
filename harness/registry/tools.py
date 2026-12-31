"""Built-ins use only SI quantities and the workcell ports. No task-specific routing."""
from __future__ import annotations

from uuid import uuid4

import numpy as np

from harness.skills import assembly_tools, cloud_tools, compat_tools, virtual_skills
from harness.perception import geometry, vision
from harness.motion import kinematics, movement_tools
from harness.perception.models import learned_vision
from harness.registry.catalog import Catalog
from harness.registry.tool_contracts import direct_held_arms


def quality(measurement, criteria=None, **options):
    """Evaluate depth evidence using the requested criteria."""
    return vision.check_quality(measurement, **{**(criteria or {}), **options})


def preview_view(measurement, offset_m=None):
    """Express a candidate view in the current optical frame, without moving a device."""
    target = measurement.get("point_camera_m")
    result = dict(camera=measurement["camera"], frame_id=measurement["frame_id"],
                  measurement=measurement, gaps=list(measurement["gaps"]))
    if target is not None:
        eye = np.zeros(3) if offset_m is None else np.asarray(offset_m)
        result["T_camera_candidate"] = geometry.look_at(eye, target, up=[0, -1, 0])
    elif not result["gaps"]:
        result["gaps"].append("missing_point")
    return result


def verify_grasp(feedback, evidence=None):
    """Summarize supplied evidence only. Use check_holding to collect new grasp observations."""
    # A negative device observation cannot be replaced by a plan's assertion.
    held = feedback.get("held")
    if held is not False:
        held = (evidence or {}).get("held", held)
    return {"feedback": feedback, "held": held,
            "holding_state": "held" if held is True else "empty" if held is False else "unknown",
            "observation_id": (evidence or feedback).get("observation_id"),
            "gaps": [] if held is True else ["grasp_empty" if held is False else "missing_grasp_observation"]}


def _port(catalog, name, signature, *, writes=False, gripper=False, effect=None):
    notes = {
        "move_j": "Joint positions in radians. PiPER uses speed_percent.",
        "move_l": "Absolute base-to-TCP in metres. PiPER uses speed_percent, nearby accepts explicit plan_nearby tolerances.",
        "set_gripper_width": "Opening in metres. PiPER uses effort_nm. Does not confirm a grasp.",
        "get_end_pose": "Read T_base_link6 and T_base_tcp in metres.",
        "get_joints": "Read q_rad in device joint order.",
        "get_joint_velocities": "Read qd_rad_s, radians per second.",
        "enable_arm": "Send an explicit drive enable request.",
        "get_gripper_feedback": "Read width_m and any available device feedback.",
    }
    @catalog.register(name, effect, context=True, writes=writes, signature=signature,
                      description=notes[name], requires=("gripper" if gripper else "arm",))
    def operation(ctx, arm=None, **args):
        inv = ctx.cell.inventory
        needs = {"gripper": True} if gripper else {}
        key = inv.choose("arm", arm, **needs)
        if key not in inv.candidates("arm", **needs):
            raise LookupError(f"No compatible arm for {name}: {key}")
        if writes:
            required = {"move_j": "q_rad", "move_l": "T_base_tcp", "set_gripper_width": "width_m"}.get(name)
            if required and args.get(required) is None:
                raise ValueError(f"{name} requires {required}")
            # Aliases are normalized at the public boundary. Do not let an
            # adapter silently ignore a second target for a different operation.
            targets = {"q", "q_rad", "base_T_tcp", "T_base_tcp", "target", "width", "width_m"}
            conflicting = (targets & args.keys()) - {required}
            if conflicting:
                raise ValueError(f"Conflicting {name} target fields: {sorted(conflicting)}")
            if name == "enable_arm" and args:
                raise ValueError(f"Unsupported {name} parameters: {sorted(args)}")
            if inv.devices[key].get("driver") == "piper":
                from harness.adapters.hardware import Piper
                Piper.validate_options(name, args)
            if name == "set_gripper_width" and "grip_effort_mNm" in args:
                raw = args.pop("grip_effort_mNm")
                if isinstance(raw, bool):
                    raise ValueError("grip_effort_mNm must be numeric")
                effort = raw / 1000.
                if "effort_nm" in args and args["effort_nm"] != effort:
                    raise ValueError("effort_nm and grip_effort_mNm disagree")
                args["effort_nm"] = effort
            return ctx.submit(key, name, args)
        if args:
            raise ValueError(f"Unsupported {name} parameters: {sorted(args)}")
        result = dict(ctx.cell.backend.call(key, name, **args), arm=key)
        if name == "get_gripper_feedback":
            from harness.grasp.manipulation import note_gripper_feedback
            note_gripper_feedback(ctx, key, result)
            token = uuid4().hex
            result["observation_id"] = token
            ctx.job["evidence"][token] = {"arm": key, "held": result.get("held")}
        return result


def build_catalog(definitions=(), *, vision_predict=None):
    c = Catalog()
    for fn in (vision.mask_stats, vision.depth_stats, vision.color_mask, vision.measure_region,
               vision.point_cloud, vision.deproject, vision.project, vision.triangulate,
               geometry.solve_ik,
               geometry.solve_fk, geometry.relative_pose,
               preview_view, verify_grasp):
        c.register(fn.__name__)(fn)
    c.register("check_quality")(quality)
    c.register("get_rgb", description="Read H×W×3 RGB uint8 pixels from one captured frame.")(lambda frame: frame["rgb"])
    c.register("get_depth", description="Read H×W depth in metres from one captured frame.")(lambda frame: frame["depth"])
    @c.register("get_camera", context=True)
    def camera_info(ctx, frame):
        """Read intrinsics, image shape, time, pose and action-relative age from the same exposure."""
        info = {k: v for k, v in frame.items() if k not in ("rgb", "depth")}
        image = frame.get("rgb")
        if image is not None:
            info["shape"] = list(image.shape[:2])
        info.update(name=frame.get("camera"), stamp=frame.get("time_s"), group=frame.get("sync_id"),
                    stale=frame["last_action_id"] != (ctx.session.log.latest_action(ctx.cell.id) or "")
                    if "last_action_id" in frame else None)
        return info

    c.register("transform_point", description="Apply T_target_source (4×4) to a source xyz point in metres.")(lambda matrix, point: (np.asarray(matrix) @ np.r_[point, 1.])[:3].tolist())
    c.register("compose_transforms", description="Multiply T_A_B by T_B_C to obtain T_A_C.")(lambda first, second: (np.asarray(first) @ second).tolist())
    c.register("invert_transform", description="Invert 4×4 T_A_B to return T_B_A.")(lambda matrix: np.linalg.inv(matrix).tolist())

    @c.register("get_transform", context=True)
    def transform(ctx, source, target=None, poses=None, frame=None):
        """T_target_source at a supplied pose snapshot. Static extrinsics need no arm reads."""
        def resolve(name):
            aliases = ctx.cell.inventory.aliases
            for suffix in ("_tcp", "_base", "_link6"):
                if name.endswith(suffix):
                    arm = name.removesuffix(suffix)
                    return aliases.get(arm, arm) + suffix
            return aliases.get(name, name)
        target = resolve(target) if target else ctx.cell.frames.reference
        return ctx.cell.frames.lookup(target, resolve(source), poses=poses, frame=frame).tolist()

    @c.register("capture", "rgbd_frame", context=True, requires=("camera",), observation=True)
    def capture(ctx, camera=None, poses=None, stable=False, save=False, arm=None):
        """Acquire RGB-D. PiPER wrists and stable=True use a stationary pose bracket. save=True retains one local keyframe."""
        inv = ctx.cell.inventory
        key = inv.choose("camera", camera)
        wrist = inv.devices[key].get("mounted_on") in inv.candidates("arm")
        if inv.platform == "piper" and arm is None:
            arm = ctx.job.get("last_action_arm")
        if stable or save or (inv.platform == "piper" and (wrist or arm is not None)):
            return ctx.call("capture_keyframe", camera=camera, arm=arm, save=save)
        from harness.planner.progress import charge
        charge(ctx.job, "captures")
        frame = ctx.cell.capture(camera)
        if poses is not None:
            frame["T_world_camera"] = ctx.cell.frames.lookup("world", frame["camera"], poses=poses).tolist()
            frame["pose_source"] = "supplied_snapshot"
        return frame

    @c.register("capture_multi", context=True, dependencies=("capture",))
    def capture_multi(ctx, cameras=None, poses=None):
        """Return a camera-to-frame map. Any failed camera adds top-level gaps. Frames are not synchronized."""
        cameras = ctx.cell.inventory.candidates("camera") if cameras is None else cameras
        if not cameras:
            return dict(gaps=["missing_camera"])
        views = {key: ctx.call("capture", camera=key, poses=poses) for key in cameras}
        failed = {key: frame.get("gaps") or ["missing_frame_id"] for key, frame in views.items()
                  if frame.get("gaps") or not frame.get("frame_id")}
        if failed:
            # Retain the leaf's original gap so the invocation tree can recover the failing camera.
            return dict(views, gaps=list(dict.fromkeys(g for gaps in failed.values() for g in gaps)),
                        failed_cameras=failed)
        return views

    @c.register("measure", "region_depth_statistics", context=True, kind="skill",
                dependencies=("capture", "measure_region"), observation=True)
    def measure(ctx, camera=None, selector=None, **region):
        """Read one camera. Selector fields are lower/upper RGB, roi [x,y,w,h] and component."""
        frame = ctx.call("capture", camera=camera)
        return ctx.call("measure_region", frame=frame, **{**(selector or {}), **region})

    @c.register("inspect", "region_quality", context=True, kind="skill", observation=True,
                dependencies=("measure", "check_quality"))
    def inspect(ctx, camera=None, selector=None, criteria=None, **region):
        """Measure a region and report quality and gaps from the same frame."""
        m = ctx.call("measure", camera=camera, selector=selector, **region)
        q = ctx.call("check_quality", measurement=m, criteria=criteria)
        return dict(measurement=m, quality=q, gaps=q["gaps"])

    @c.register("preview", "view_candidate", context=True, kind="skill", observation=True,
                dependencies=("measure", "preview_view"))
    def preview(ctx, camera=None, selector=None, offset_m=None):
        """Measure and generate an optical view candidate. No motor commands."""
        m = ctx.call("measure", camera=camera, selector=selector)
        return ctx.call("preview_view", measurement=m, offset_m=offset_m)

    for name in ("get_joints", "get_joint_velocities", "get_end_pose", "get_gripper_feedback"):
        _port(c, name, "(arm=None)", gripper=name == "get_gripper_feedback")
    _port(c, "move_j", "(q_rad, arm=None, **options)", writes=True)
    _port(c, "move_l", "(T_base_tcp, arm=None, **options)", writes=True)
    _port(c, "set_gripper_width", "(width_m, arm=None, **options)", writes=True, gripper=True)
    _port(c, "enable_arm", "(arm=None)", writes=True)

    @c.register("move_relative", context=True, kind="skill",
                dependencies=("get_end_pose", "relative_pose", "move_l"))
    def move_relative(ctx, delta_m=None, arm=None, rotvec_rad=None, center_m=None,
                      reference="base", T_base_reference=None, **options):
        """Translate and/or rotate the current TCP in a specified frame."""
        return movement_tools.relative_move(ctx, delta_m, arm, rotvec_rad, center_m,
                                            reference, T_base_reference, options)

    @c.register("capture_after_move", context=True, kind="skill", dependencies=("capture", "capture_multi"))
    def capture_after_move(ctx, receipt=None, camera=None, cameras=None, poses=None):
        """Pass a receipt for a single frame and its timing evidence, or cameras for a fresh view map."""
        if cameras is not None or receipt is None:
            return ctx.call("capture_multi", cameras=cameras if cameras is not None else ([camera] if camera else None),
                            poses=poses)
        frame = ctx.call("capture", camera=camera, poses=poses)
        if frame.get("gaps") or not frame.get("frame_id"):
            return dict(frame=frame, action_id=receipt["action_id"], gaps=frame.get("gaps") or ["missing_frame_id"])
        return {"frame": frame, "action_id": receipt["action_id"],
                "completion_reported": receipt["state"] == "COMPLETED",
                "exposure_after_completion": True if receipt["state"] == "COMPLETED"
                and frame.get("clock") == "simulation" else None}

    @c.register("acquire_view", context=True, kind="skill",
                dependencies=("adjust_view", "capture_after_move", "measure_region", "check_quality"))
    def acquire(ctx, camera, T_base_camera, selector=None, criteria=None, current=None, **options):
        """Reuse a sufficient view or change a wrist viewpoint and collect new evidence."""
        if current is not None:
            if (current.get("camera") != ctx.cell.inventory.choose("camera", camera) or
                    current.get("stale") or current.get("calibration_version") != ctx.cell.revision or
                    current.get("last_action_id") != (ctx.session.log.latest_action(ctx.cell.id) or "")):
                return dict(moved=False, gaps=["stale_frame"])
            if quality(current, criteria)["ok"]:
                return dict(measurement=current, moved=False, gaps=[])
        receipt = ctx.call("adjust_view", camera=camera, T_base_camera=T_base_camera, **options)
        acquired = ctx.call("capture_after_move", camera=camera, receipt=receipt)
        if acquired.get("gaps"):
            return dict(acquired, receipt=receipt)
        measured = ctx.call("measure_region", frame=acquired["frame"], **(selector or {}))
        q = ctx.call("check_quality", measurement=measured, criteria=criteria)
        return dict(measurement=measured, receipt=receipt, quality=q, gaps=q["gaps"],
                    exposure_after_completion=acquired["exposure_after_completion"])

    @c.register("grasp_object", context=True, kind="skill", requires=("direct_held",),
                dependencies=("set_gripper_width", "get_gripper_feedback", "verify_grasp"))
    def grasp(ctx, width_m, arm=None, **options):
        """Close only with direct held feedback. Check dispatched before any retry.
        PiPER needs probe_grasp then probe_lift. A width measurement alone cannot verify a grasp.
        """
        key = ctx.cell.inventory.choose("arm", arm, gripper=True)
        if key not in direct_held_arms(ctx.cell.inventory):
            return dict(arm=key, held=None, holding_state="unknown", dispatched=False,
                        gaps=["missing_direct_held_feedback"],
                        next_steps=["probe_grasp", "probe_lift", "check_holding"])
        receipt = ctx.call("set_gripper_width", width_m=width_m, arm=key, **options)
        feedback = ctx.call("get_gripper_feedback", arm=key)
        result = ctx.call("verify_grasp", feedback=feedback)
        if result["held"] is None:
            result["next_steps"] = ["check_holding"]
        return dict(result, receipt=receipt, dispatched=True, arm=key)

    for alias, original in (("measure_color_region_v1", "measure"), ("inspect_region", "inspect"),
                            ("rotate_relative", "move_relative"), ("set_width", "set_gripper_width"),
                            ("verify_view", "check_quality")):
        _alias(c, alias, original)
    assembly_tools.register(c)
    learned_vision.register(c, predictor=vision_predict)
    cloud_tools.register(c)
    compat_tools.register(c)
    kinematics.register(c)
    from harness.registry import extensions
    from harness.planner import recipes
    from harness.grasp import manipulation
    from harness.motion import motion_planner
    from harness.perception import visual_candidates
    visual_candidates.register(c)
    motion_planner.register(c)
    manipulation.register(c)

    extensions.register(c)
    recipes.register(c)
    movement_tools.register(c)
    virtual_skills.register(c)
    for definition in definitions:
        c.install(definition)
    return c


def _alias(catalog, alias, original):
    spec = catalog.specs[original]
    @catalog.register(alias, spec.effect, context=True, kind=spec.kind, dependencies=(original,),
                      description=spec.description, signature=spec.signature, observation=spec.observation)
    def mapped(ctx, **args):
        return ctx.call(original, **args)
