"""Portable built-in contracts. Categories are search facets, never permissions."""
from __future__ import annotations

CATEGORIES = {
    "feedback": "工位与设备反馈",
    "capture": "相机与图像采集",
    "vision": "目标识别与观测质量",
    "transforms": "坐标变换与投影",
    "geometry": "点云、几何拟合与装配测量",
    "planning": "运动学、预演与规划",
    "viewpoint": "视角计算与主动观察",
    "control": "设备控制与基础运动",
    "manipulation": "抓取、对齐、放置与探触",
    "data": "可视化、数据传递与保存",
    "extensions": "工具发现、配方与扩展",
}

_MEMBERS = {
    "feedback": (
        "get_workcell get_robot_state get_joints get_joint_velocities get_end_pose get_tcp "
        "get_gripper_feedback get_gripper check_arm_status"
    ),
    "capture": (
        "capture capture_keyframe capture_multi capture_after_move get_camera get_rgb get_depth"
    ),
    "vision": (
        "color_mask mask_stats depth_stats measure_region segment depth locate discover_regions "
        "find_object measure measure_color_region_v1 inspect inspect_region check_quality "
        "verify_view evaluate_view compare_views"
    ),
    "transforms": (
        "get_transform transform_point transform_points compose_transforms invert_transform "
        "relative_pose deproject project triangulate to_world to_pixel"
    ),
    "geometry": (
        "point_cloud cloud crop_cloud merge_clouds filter_cloud cloud_stats cross_section "
        "height_profile fit_line fit_plane fit_circle estimate_obb estimate_alignment "
        "estimate_clearance projected_clearance compare_axial_offsets measure_assembly measure_end_levels check_ram_edges"
    ),
    "planning": (
        "solve_ik solve_fk robot_ik robot_fk placement_pose preview_motion preview_contacts "
        "check_joint_limits check_trajectory check_inter_arm_collision check_motion plan_nearby"
    ),
    "viewpoint": (
        "preview preview_view propose_view aim_camera look_at adjust_view acquire_view probe_view "
        "activate_observe reframe_sim"
    ),
    "control": (
        "enable_arm stop_motion move_j move_l move_relative rotate_relative set_gripper_width "
        "set_width grip"
    ),
    "manipulation": (
        "grasp_object verify_grasp probe_grasp probe_lift check_holding pick_object place_object "
        "pick_and_place probe_alignment align_objects probe_sim probe_contact"
    ),
    "data": (
        "render_overlay inspect_image artifact_source save_artifact remember"
    ),
    "extensions": (
        "search_tools describe_tool list_tasks describe_task run_recipe create_skill create_tool "
        "publish_tool package_call"
    ),
}

# These operations combine quantities on one image grid. Fused clouds and
# comparisons of before/after observations deliberately have no such constraint.
SINGLE_FRAME_TOOLS = frozenset({
    "depth_stats", "point_cloud", "cloud", "mask_stats", "measure_region", "deproject",
    "get_camera", "evaluate_view", "get_rgb", "get_depth", "render_overlay", "to_world",
    "color_mask", "segment", "locate", "depth", "discover_regions",
})

PROBES = ("probe_view", "probe_alignment", "probe_grasp", "probe_lift")
# Count the estimate, not capture, segmentation, depth refinement or cloud construction.
# E.g. capture -> segment -> cloud -> estimate_obb is one localization attempt.
ESTIMATES = {"find_object", "locate", "measure", "measure_region", "measure_color_region_v1",
             "inspect", "inspect_region", "measure_assembly", "check_ram_edges", "measure_end_levels",
             "fit_line", "fit_plane", "fit_circle", "estimate_obb", "cloud_stats", "depth_stats",
             "triangulate", "to_world", "deproject"}
COMPUTE = {"projected_clearance", "compare_axial_offsets", "preview", "preview_view", "preview_motion", "plan_nearby", "check_motion",
           "evaluate_view", "compare_views", "solve_fk", "solve_ik", "robot_fk", "robot_ik",
           "propose_view", "relative_pose", "check_quality", "verify_view",
           "check_joint_limits", "check_trajectory", "check_inter_arm_collision"}

_FEEDBACK = {"get_joints", "get_joint_velocities", "get_end_pose", "get_tcp", "get_gripper",
             "get_gripper_feedback", "get_robot_state", "check_arm_status"}
_FRAMES = {"capture", "capture_keyframe", "capture_multi", "capture_after_move"}
DERIVED = {"measure_region", "measure_assembly", "measure_end_levels", "check_ram_edges",
            "depth", "locate", "segment", "depth_stats", "mask_stats", "inspect_image", "get_depth", "get_rgb",
            "color_mask", "point_cloud", "cloud", "crop_cloud", "filter_cloud", "merge_clouds",
            "triangulate", "to_world", "cross_section", "estimate_obb", "fit_plane", "fit_line", "fit_circle", "cloud_stats", "height_profile"}
_ARRAYS = {"depth", "get_depth", "get_rgb", "color_mask", "point_cloud", "cloud", "crop_cloud", "filter_cloud",
           "merge_clouds", "cross_section"}
_SKILLS = {"grasp_object", "probe_grasp", "probe_lift", "pick_object", "place_object",
           "pick_and_place", "align_objects", "probe_alignment", "check_holding"}


CATEGORY = {name: group for group, names in _MEMBERS.items() for name in names.split()}
if sum(len(names.split()) for names in _MEMBERS.values()) != len(CATEGORY):
    raise RuntimeError("Each built-in must have exactly one category")

CANONICAL = {
    "set_width": "set_gripper_width", "grip": "set_gripper_width",
    "measure_color_region_v1": "measure", "inspect_region": "inspect",
    "check_ram_edges": "measure_end_levels", "verify_view": "check_quality",
    "rotate_relative": "move_relative",
}
# Effects may be conditional, e.g. capture(save=True). A delivery queues an
# image locally. The planner applies upload policy before transport.
_EFFECTS = {
    "capture": ("file_optional",), "capture_keyframe": ("file_optional",),
    "save_artifact": ("file",), "inspect_image": ("image_queue",),
    "remember": ("memory",), "publish_tool": ("registry", "file"),
    "create_tool": ("registry", "file", "network", "subprocess"),
    "create_skill": ("registry",), "package_call": ("file", "network", "subprocess"),
    "segment": ("vision_service",), "depth": ("vision_service",),
    "run_recipe": ("file_optional",),
}
NON_REPEATABLE = frozenset({"file", "registry", "memory", "image_queue", "network", "subprocess"})
_STAGES = {"capture": "capture", "vision": "vision", "geometry": "geometry",
           "planning": "geometry", "transforms": "geometry", "manipulation": "gripper",
           "control": "motion", "viewpoint": "motion"}
_STAGE_OVERRIDE = {
    **dict.fromkeys(("get_gripper", "get_gripper_feedback", "set_gripper_width"), "gripper"),
    **dict.fromkeys(("measure_assembly", "measure_end_levels", "preview", "activate_observe",
                     "probe_view", "preview_view"), "vision"),
    **dict.fromkeys(("probe_alignment", "align_objects", "probe_sim", "probe_contact"), "motion"),
    "propose_view": "geometry", "mask_stats": "geometry", "depth_stats": "geometry",
}
_EVIDENCE = {**dict.fromkeys(_FEEDBACK, "feedback"), **dict.fromkeys(_FRAMES, "frame"),
             **dict.fromkeys(DERIVED, "visual"), **dict.fromkeys(_ARRAYS, "array"),
             **dict.fromkeys(_SKILLS, "skill"),
             **dict.fromkeys(("measure", "inspect", "find_object", "probe_view", "activate_observe",
                              "preview", "discover_regions"), "visual"),
             "inspect_image": "image", "run_recipe": "recipe"}
_OUTPUTS = {
    "grasp_object": "held evidence required", "probe_grasp": "candidate only",
    "probe_lift": "trial lift evidence", "check_holding": "candidate or verified held",
    "grip": "width_m command receipt", "set_gripper_width": "width_m command receipt",
    "point_cloud": "xyz m, camera by default", "cloud": "xyz m, world by default",
    "to_world": "xyz m, world", "to_pixel": "pixel uv", "get_depth": "H x W depth m",
    "move_j": "receipt, input rad", "move_l": "receipt, input T_base_tcp m",
    "propose_view": "computed pose only", "aim_camera": "motion receipt",
    "look_at": "legacy dual mode, use propose_view or aim_camera",
    "reframe_sim": "can move physical hardware",
}


def variant(name, args):
    """A registered input kind, never a target, pixel value or threshold."""
    target = args.get("target")
    if args.get("box_xyxy") is not None:
        return "box_xyxy"
    if args.get("instance_ref") is not None or isinstance(target, dict) and target.get("instance_id"):
        return "instance_ref"
    if name in {"segment", "locate"} or name == "find_object" and isinstance(target, str):
        return "text"
    return "default"


def direct_held_arms(inventory):
    """Drivers exposing width alone must use trial lifts instead of legacy grasp."""
    default = inventory.platform not in ("piper", "mujoco")
    return [key for key in inventory.candidates("arm", gripper=True)
            if inventory.devices[key].get("held_feedback", default) is True
            or inventory.devices[key].get("held_target_feedback") is True]


def contract(name, *, pure, writes=False):
    canonical = CANONICAL.get(name, name)
    category = CATEGORY.get(name, "extensions")
    default = "geometry" if pure else "tool"
    stage = _STAGE_OVERRIDE.get(canonical, _STAGES.get(category, default))
    effects = _EFFECTS.get(canonical, ()) + (("device",) if writes else ())
    return dict(category=category, canonical=canonical, recovery_stage=stage,
                evidence=_EVIDENCE.get(canonical), side_effects=effects,
                output=_OUTPUTS.get(canonical, ""))
