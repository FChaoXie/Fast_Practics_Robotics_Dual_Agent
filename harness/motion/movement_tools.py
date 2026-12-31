"""Motion argument compatibility, optical aiming and optional geometric previews."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from time import time

import numpy as np
from scipy.spatial.transform import Rotation

from harness.perception import geometry
from harness.motion.contact_effects import providers
from harness.runtime.execution import Invocation
from harness.runtime.journal import Unresolved, action_values, same_action_value


def frozen_target(ctx, kind, request, compute):
    """Resolve relative input once for each actual dispatch, including nested writes."""
    saved = ctx.job.setdefault("relative_goals", {})
    previous = saved.get(ctx.path)
    request = action_values(dict(kind=kind, **request))
    if previous is not None and ctx.session.log.has_dispatched_child(ctx.job["id"], ctx.path):
        if not same_action_value(previous["request"], request):
            raise ValueError("The relative motion parameters changed. You cannot reuse the prior receipt. Plan a new action step.")
        # Skipping observation calls must not shift the child receipt path.
        ctx.child = previous["child"]
        return deepcopy(previous["target"])
    target = action_values(compute())
    saved[ctx.path] = dict(request=request, target=target, child=ctx.child)
    # Commit before leaving the process for a write. A failed preparation
    # or an explicit NOT_SENT may safely sample a new starting pose.
    ctx.session._checkpoint(ctx.job)
    return deepcopy(target)


def relative_move(ctx, delta_m, arm, rotvec_rad, center_m, reference, T_base_reference, options):
    arm = ctx.cell.inventory.choose("arm", arm)
    params = dict(delta_m=delta_m, reference=reference, center_m=center_m,
                  rotvec_rad=rotvec_rad, T_base_reference=T_base_reference)

    def compute():
        pose = ctx.call("get_end_pose", arm=arm)
        return ctx.call("relative_pose", T_base_tcp=pose["T_base_tcp"], **params)

    goal = frozen_target(ctx, "move_relative", dict(arm=arm, **params), compute)
    return ctx.call("move_l", arm=arm, T_base_tcp=goal, **options)


def absolute_view(ctx, camera, T_base_camera, options):
    """Freeze the actual TCP target, even when mount geometry uses live poses."""
    inv = ctx.cell.inventory
    camera = inv.choose("camera", camera)
    arm = inv.devices[camera]["mounted_on"]

    def compute():
        if hasattr(ctx.cell.backend, "camera_mount"):
            mount = ctx.cell.backend.camera_mount(camera)
        else:
            mount = ctx.call("get_transform", target=camera, source=f"{arm}_tcp")
        return np.asarray(T_base_camera) @ mount

    request = dict(arm=arm, camera=camera, T_base_camera=T_base_camera)
    goal = frozen_target(ctx, "adjust_view_absolute", request, compute)
    return ctx.call("move_l", arm=arm, T_base_tcp=goal, **options)


def _names(catalog, name, aliases):
    """Adapt old input names without adding another action path to the journal."""
    previous = catalog.handlers[name]
    spec = catalog.specs[name]
    alt = ", ".join(f"{a}→{b}" for a, b in aliases.items())
    catalog.specs[name] = replace(spec, description=f"{spec.description} Aliases: {alt}.")

    def invoke(ctx, **options):
        if name in ("move_j", "move_l"):
            # A provider may return a target object rather than the raw matrix/vector.
            for field in dict.fromkeys((*aliases, *aliases.values())):
                if isinstance(options.get(field), dict):
                    options[field] = options[field][aliases.get(field, field)]
        for old, new in aliases.items():
            if old in options:
                value = options.pop(old)
                if new in options and not same_action_value(action_values(options[new]), action_values(value)):
                    raise ValueError(f"Conflicting {name} parameters: {old} and {new}")
                options.setdefault(new, value)
        return previous(ctx, **options)

    catalog.handlers[name] = invoke


def _reference_to_base(ctx, arm, pose, reference):
    """Map a target from the supplied frame into the chosen arm base."""
    inv = ctx.cell.inventory
    base = f"{arm}_base"
    if reference in ("base", base):
        return np.eye(4)
    if reference == "operator_base" and "operator" not in inv.aliases:
        reference = ctx.cell.frames.reference
    suffix = next((s for s in ("_base", "_tcp", "_link6") if reference.endswith(s)), "")
    poses = {arm: pose}
    if suffix:
        owner = inv.choose("arm", reference.removesuffix(suffix))
        reference = owner + suffix
        # MuJoCo supplies world poses through the arm port. Static extrinsics
        # already express the base-to-base relationship on a calibrated bench.
        if owner != arm and (suffix != "_base" or "T_world_base" in pose):
            poses[owner] = ctx.call("get_end_pose", arm=owner)
    else:
        reference = inv.aliases.get(reference, reference)
    return np.asarray(ctx.call("get_transform", target=base, source=reference, poses=poses))


def _view_arm(inv, arm):
    if arm is not None or "observer" in inv.aliases or "observer" in inv.devices:
        selected = inv.choose("arm", arm or "observer")
        if selected in inv.candidates("arm"):
            return selected
        raise LookupError(f"No observer arm {selected}")
    mounted = {inv.devices[c].get("mounted_on") for c in inv.candidates("camera")}
    choices = mounted.intersection(inv.candidates("arm"))
    if len(choices) != 1:
        raise LookupError("Specify arm or camera for the observation")
    return choices.pop()


def _wrist_owner(inv, arm, camera):
    """For a camera motion, both selectors must identify the same moving arm."""
    if camera is None:
        key = _view_arm(inv, arm)
        return key, inv.choose("camera", mounted_on=key)
    camera = inv.choose("camera", camera)
    if camera not in inv.candidates("camera"):
        raise LookupError(f"Not a configured camera: {camera}")
    key = inv.devices[camera].get("mounted_on")
    if key not in inv.candidates("arm"):
        raise ValueError(f"Camera {camera} is not mounted on a configured arm")
    if arm is not None and inv.choose("arm", arm) != key:
        raise ValueError(f"Conflicting camera motion: {camera} is mounted on {key}, not {arm}")
    return key, camera


def _point_camera(ctx, xyz, arm, camera, up, reference, options):
    key, camera = _wrist_owner(ctx.cell.inventory, arm, camera)
    request = dict(arm=key, camera=camera, xyz=xyz, up=up, reference=reference)
    desired, target = frozen_target(ctx, "look_at", request,
                                    lambda: _aim_target(ctx, key, camera, xyz, up, reference))
    receipt = ctx.call("adjust_view", camera=camera, T_base_camera=desired, **options)
    return dict(receipt, camera=camera, arm=key, T_base_camera_goal=desired, target_base_m=target)


def _aim_target(ctx, key, camera, xyz, up, reference):
    pose = ctx.call("get_end_pose", arm=key)
    if hasattr(ctx.cell.backend, "camera_mount"):
        T_camera_tcp = ctx.cell.backend.camera_mount(camera)
    else:
        T_camera_tcp = ctx.call("get_transform", target=camera, source=f"{key}_tcp")
    current = pose["T_base_tcp"] @ np.linalg.inv(T_camera_tcp)
    transform = _reference_to_base(ctx, key, pose, reference)
    target = transform[:3, :3] @ xyz + transform[:3, 3]
    direction = target - current[:3, 3]
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-6:
        raise ValueError("Expected a finite target separated from the camera")
    if up is None:
        # A single optical ray leaves roll unobserved. Choose the smallest turn
        # from the existing camera, preserving roll when already pointing at it.
        direction = direction / np.linalg.norm(direction)
        forward = current[:3, 2]
        quaternion = np.r_[np.cross(forward, direction), 1 + forward @ direction]
        if np.linalg.norm(quaternion) < 1e-9:
            raise ValueError("Opposite viewing direction, specify up to resolve camera roll")
        desired = current.copy()
        desired[:3, :3] = Rotation.from_quat(quaternion).as_matrix() @ current[:3, :3]
        desired = desired.tolist()
    else:
        desired = ctx.call("propose_view", eye_m=current[:3, 3], target_m=target,
                           up=transform[:3, :3] @ up)
    return desired, target.tolist()


def _preview(ctx, action, arm, target, speed, samples, trajectory_steps, settle_steps,
             require_contacts=False):
    """Read-only geometry with an optional, isolated contact rollout."""
    from harness.adapters.mujoco import Mujoco

    if target is None:
        raise ValueError("preview_motion requires an explicit target for an action")
    inv = ctx.cell.inventory
    needs = {"gripper": True} if action in ("grip", "set_gripper_width") else {}
    candidates = providers(inv, ctx.cell.backend, "contact_preview")
    if candidates:
        arm = inv.choose("arm", arm, **needs)
    if require_contacts and arm not in candidates:
        return dict(status="unavailable", gaps=["missing_contact_preview"])
    count = 2 if samples is None else samples
    angle = None
    if action == "move_l":
        start = np.asarray(ctx.call("get_tcp", arm=arm))
        end = np.asarray(target["T_base_tcp"] if isinstance(target, dict) else target)
        path = geometry.preview_motion(start, end, count)
        distance = float(np.linalg.norm(end[:3, 3] - start[:3, 3]))
        angle = float(Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).magnitude())
        unit = "m"
    elif action == "move_j":
        start = np.asarray(ctx.call("get_joints", arm=arm)["q_rad"])
        end = np.asarray(target["q_rad"] if isinstance(target, dict) else target)
        path = np.linspace(start, end, count).tolist()
        distance = float(np.max(np.abs(end - start)))
        unit = "rad"
    elif action in ("grip", "set_gripper_width"):
        start = ctx.call("get_gripper", arm=arm)
        end = target["width_m"] if isinstance(target, dict) else target
        path = np.linspace(start, end, count).tolist()
        distance = abs(end - start)
        unit = "m"
    else:
        raise KeyError(action)
    result = {"status": "geometry_only", "samples": count, "path": path, "stamp": time(),
              "phase": "preview", "dispatch_ready": None, "completion_confirmed": None,
              "distance": distance, "unit": unit, "rotation_rad": angle,
              "duration_s": distance / speed if speed and (distance or not angle) else None}
    if arm in candidates:
        check = ctx.cell.backend.preview_contacts(arm, action, end, trajectory_steps, settle_steps)
        if (not isinstance(check, dict) or check.get("arm") != arm or not isinstance(check.get("contacts"), list)
                or type(check.get("samples")) is not int or check["samples"] <= 0):
            return dict(result, gaps=["invalid_contact_preview"])
        if check.get("gaps"):
            return dict(result, gaps=check["gaps"])
        result["contact_check"] = dict(check, virtual=True)
        result["status"] = "mujoco_sampled" if isinstance(ctx.cell.backend, Mujoco) else "twin_sampled"
    return result


def register(catalog):
    @catalog.register("stop_motion", context=True, writes=True, requires=("arm",))
    def stop(ctx, arm=None):
        """Latch workcell writes and request stop on all configured arms or the selected arm.
        Physical standstill requires independent verification. No automatic reset or enable.
        """
        inv = ctx.cell.inventory
        arms = inv.candidates("arm")
        if arm is not None:
            selected = inv.choose("arm", arm)
            if selected not in arms:
                raise LookupError(f"Not a configured arm: {arm}")
            arms = [selected]
        if not arms:
            raise LookupError("No arm to stop")
        receipts = {}
        failure = None
        for index, key in enumerate(arms):
            # A failed or uncertain request on one port must not suppress another.
            action = Invocation(ctx.session, ctx.job, f"{ctx.path}.stop.{index}")
            try:
                receipts[key] = action.submit(key, "stop_motion", {})
            except Exception as exc:
                if failure is None or isinstance(exc, Unresolved):
                    failure = exc
        if failure is not None:
            raise failure
        lock = ctx.session.log.motion_lock(ctx.cell.id)
        return dict(status="latched" if lock else "released", restart_required=bool(lock),
                    lock_id=lock["lock_id"] if lock else None, receipts=receipts,
                    physical_stop_confirmed=False)

    _names(catalog, "move_j", {"q": "q_rad", "target": "q_rad"})
    _names(catalog, "move_l", {"base_T_tcp": "T_base_tcp", "target": "T_base_tcp"})
    _names(catalog, "move_relative", {"delta": "delta_m", "rotvec": "rotvec_rad"})
    _names(catalog, "rotate_relative", {"rotvec": "rotvec_rad"})

    @catalog.register("adjust_view", context=True, kind="skill", requires=("wrist_camera",),
                      dependencies=("get_joints", "move_j", "get_transform", "move_l"))
    def adjust(ctx, camera=None, T_base_camera=None, delta_rad=None, arm=None, **options):
        """Move a wrist camera using either T_base_camera or delta_rad. arm must own camera."""
        if (T_base_camera is None) == (delta_rad is None):
            raise ValueError("Specify exactly one of T_base_camera or delta_rad")
        if delta_rad is not None and camera is None:
            # Legacy joint-only request, no optical transform is involved.
            arm = _view_arm(ctx.cell.inventory, arm)
        else:
            arm, camera = _wrist_owner(ctx.cell.inventory, arm, camera)
        if delta_rad is None:
            return absolute_view(ctx, camera, T_base_camera, options)

        def compute():
            q = list(ctx.call("get_joints", arm=arm)["q_rad"])
            q[0] += delta_rad
            return q

        q = frozen_target(ctx, "adjust_view", dict(arm=arm, delta_rad=delta_rad), compute)
        return ctx.call("move_j", arm=arm, q_rad=q, **options)

    # Keep legacy effect requests read-only. Only an explicit compatibility
    # call may use the old overloaded tool, and new writes use aim_camera.
    catalog.register("propose_view", "look_at", effect_aliases=("propose_view",))(geometry.look_at)

    @catalog.register("aim_camera", context=True, kind="skill",
                      dependencies=("get_end_pose", "propose_view", "adjust_view"))
    def aim_camera(ctx, xyz, arm=None, camera=None, up=None, reference="operator_base", **options):
        """Move a wrist camera to face xyz in reference. If specified, arm must own camera."""
        if xyz is None or {"eye_m", "target_m"}.intersection(options):
            raise ValueError("aim_camera requires xyz. Use propose_view for eye_m and target_m.")
        return _point_camera(ctx, xyz, arm, camera, up, reference, options)

    @catalog.register("look_at", "legacy_look_at", context=True, kind="skill",
                      dependencies=("aim_camera",))
    def aim(ctx, eye_m=None, target_m=None, up=None, *, xyz=None, arm=None,
            camera=None, reference="operator_base", **options):
        """Compatibility only. Prefer propose_view for geometry or aim_camera for physical motion."""
        if xyz is None:
            if (eye_m is None or target_m is None or arm is not None or camera is not None
                    or options or reference != "operator_base"):
                raise ValueError("Geometry requires eye_m and target_m without motion parameters.")
            return geometry.look_at(eye_m, target_m, (0, 0, 1) if up is None else up)
        if eye_m is not None or target_m is not None:
            raise ValueError("Do not mix look_at geometry and motion parameters.")
        # Retain the original child receipt path for interrupted legacy plans.
        return _point_camera(ctx, xyz, arm, camera, up, reference, options)

    @catalog.register("preview_motion", context=True)
    def preview(ctx, start=None, end=None, samples=None, *, action=None, arm=None,
                target=None, speed=None, trajectory_steps=200, settle_steps=180):
        """Interpolate poses or preview move_j, move_l or grip. MuJoCo samples contacts on a private state."""
        if action is None:
            return geometry.preview_motion(start, end, samples)
        return _preview(ctx, action, arm, target, speed, samples, trajectory_steps, settle_steps)

    @catalog.register("preview_contacts", context=True, requires=("contact_preview",))
    def preview_contacts(ctx, action, target, arm=None, trajectory_steps=200, settle_steps=180):
        """Preview contact pairs in a separate simulation. Report a gap if no workcell digital twin is available. Predicted contacts cannot establish physical contact."""
        return _preview(ctx, action, arm, target, None, None, trajectory_steps, settle_steps,
                        require_contacts=True)
