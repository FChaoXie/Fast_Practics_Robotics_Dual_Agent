# 工具与技能目录

在项目根目录执行 `./run.sh python -B -m tools.report_capabilities` 更新本表。
“有”仅表示静态依赖匹配。“缺”表示静态配置不足，或能力需要运行时后端确认。按作用比较工位见[效果说明](effects.md)。
此表不连接任何设备，也无法推断固件支持情况、现场效果或某次任务的验收结论。纯计算工具的输入由调用方提供。

| 名称 | 效果 | 写设备 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|
| `mask_stats` | mask_stats | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `depth_stats` | depth_stats | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `color_mask` | color_mask | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `measure_region` | measure_region | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `point_cloud` | point_cloud | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `deproject` | deproject | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `project` | project | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `triangulate` | triangulate | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `measure_end_levels` | measure_end_levels | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `measure_assembly` | measure_assembly | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `solve_ik` | solve_ik | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `solve_fk` | solve_fk | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `look_at` | look_at | 是 | 有 | 缺 | 缺 | 有 | 有 | 有 |
| `relative_pose` | relative_pose | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `preview_motion` | preview_motion | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `preview_view` | preview_view | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `verify_grasp` | verify_grasp | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `check_quality` | check_quality | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `get_rgb` | get_rgb | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `get_depth` | get_depth | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `get_camera` | get_camera | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `transform_point` | transform_point | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `compose_transforms` | compose_transforms | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `invert_transform` | invert_transform | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `get_transform` | get_transform | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `capture` | rgbd_frame | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `capture_multi` | capture_multi | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `measure` | region_depth_statistics | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `inspect` | region_quality | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `preview` | view_candidate | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `get_joints` | get_joints | 否 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `get_joint_velocities` | get_joint_velocities | 否 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `get_end_pose` | get_end_pose | 否 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `get_gripper_feedback` | get_gripper_feedback | 否 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `move_j` | move_j | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `move_l` | move_l | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `set_gripper_width` | set_gripper_width | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `enable_arm` | enable_arm | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `move_relative` | move_relative | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `capture_after_move` | capture_after_move | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `acquire_view` | acquire_view | 是 | 有 | 缺 | 缺 | 有 | 有 | 有 |
| `grasp_object` | grasp_object | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `measure_color_region_v1` | region_depth_statistics | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `inspect_region` | region_quality | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `rotate_relative` | move_relative | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `set_width` | set_gripper_width | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `check_ram_edges` | measure_end_levels | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `propose_view` | look_at | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `verify_view` | check_quality | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `segment` | semantic_masks | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `depth` | refined_depth | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `locate` | semantic_localization | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `to_world` | to_world | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `to_pixel` | to_pixel | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `cloud` | cloud | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `transform_points` | transform_points | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `crop_cloud` | crop_cloud | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `merge_clouds` | merge_clouds | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `filter_cloud` | filter_cloud | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `cloud_stats` | cloud_stats | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `cross_section` | cross_section | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `height_profile` | height_profile | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `fit_line` | fit_line | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `fit_plane` | fit_plane | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `estimate_obb` | estimate_obb | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `fit_circle` | fit_circle | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `estimate_alignment` | estimate_alignment | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `estimate_clearance` | estimate_clearance | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `render_overlay` | render_overlay | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `get_tcp` | get_tcp | 否 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `get_gripper` | get_gripper | 否 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `grip` | grip | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `get_robot_state` | get_robot_state | 否 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `get_workcell` | get_workcell | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `evaluate_view` | evaluate_view | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `compare_views` | compare_views | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `inspect_image` | inspect_image | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `artifact_source` | artifact_source | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `save_artifact` | save_artifact | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `search_tools` | search_tools | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `describe_tool` | describe_tool | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `remember` | remember | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `create_skill` | create_skill | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `create_tool` | create_tool | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `publish_tool` | candidate | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `robot_fk` | robot_fk | 否 | 缺 | 缺 | 缺 | 缺 | 有 | 有 |
| `robot_ik` | robot_ik | 否 | 缺 | 缺 | 缺 | 缺 | 有 | 有 |
| `check_arm_status` | check_arm_status | 否 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `check_joint_limits` | check_joint_limits | 否 | 缺 | 缺 | 缺 | 缺 | 有 | 有 |
| `check_trajectory` | check_trajectory | 否 | 缺 | 缺 | 缺 | 缺 | 有 | 有 |
| `check_inter_arm_collision` | check_inter_arm_collision | 否 | 缺 | 缺 | 缺 | 缺 | 缺 | 有 |
| `check_motion` | check_motion | 否 | 缺 | 缺 | 缺 | 缺 | 有 | 有 |
| `plan_nearby` | plan_nearby | 否 | 缺 | 缺 | 缺 | 缺 | 有 | 有 |
| `placement_pose` | placement_pose | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `capture_keyframe` | capture_keyframe | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `find_object` | find_object | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `probe_view` | probe_view | 是 | 有 | 缺 | 缺 | 有 | 有 | 有 |
| `activate_observe` | activate_observe | 是 | 有 | 缺 | 缺 | 有 | 有 | 有 |
| `probe_grasp` | probe_grasp | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `probe_lift` | probe_lift | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `check_holding` | check_holding | 否 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `probe_alignment` | probe_alignment | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `align_objects` | align_objects | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `pick_object` | pick_object | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `place_object` | place_object | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `pick_and_place` | pick_and_place | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `package_call` | package_call | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `list_tasks` | list_tasks | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `describe_task` | describe_task | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `run_recipe` | run_recipe | 否 | 有 | 有 | 有 | 有 | 有 | 有 |
| `stop_motion` | stop_motion | 是 | 有 | 缺 | 有 | 有 | 有 | 有 |
| `adjust_view` | adjust_view | 是 | 有 | 缺 | 缺 | 有 | 有 | 有 |
| `preview_contacts` | preview_contacts | 否 | 缺 | 缺 | 有 | 有 | 缺 | 缺 |
| `reframe_sim` | reframe_sim | 是 | 有 | 缺 | 缺 | 有 | 有 | 有 |
| `probe_sim` | contact_probe | 是 | 有 | 缺 | 有 | 有 | 缺 | 缺 |
| `probe_contact` | contact_probe | 是 | 缺 | 缺 | 缺 | 缺 | 缺 | 缺 |

## 输入签名

### `mask_stats(mask)`

Count nonzero pixels and report centroid, inclusive box and xywh bounding box in pixels.

### `depth_stats(depth, mask=None)`

Summarize measured depth only. Keep invalid pixels in the denominator.

### `color_mask(image, lower, upper)`

Inclusive bounds in RGB order.

### `measure_region(frame, lower=None, upper=None, roi=None, component=None)`

Measure a single component. An ambiguous selection reports a gap.

### `point_cloud(frame, mask=None, T_reference_camera=None)`

Nx3 observed points in the camera frame, or a supplied reference frame.

### `deproject(pixel, depth_m, K, D=None)`

Convert one distorted pixel and its optical Z to the optical frame.

### `project(point, K, D=None)`

Project one optical-frame point to a distorted RGB image.

### `triangulate(frame_a=None, pixel_a=None, frame_b=None, pixel_b=None, static_scene=False, *, left=None, right=None, uv_left=None, uv_right=None)`

Midpoint of the shortest segment connecting two observed world-space rays.

### `measure_end_levels(frame=None, first=None, second=None, reference=None, T_reference_camera=None, *, views=None, fixture_xy=None, static_scene=False, masks=None, geometry=None, axis_xy=(1.0, 0.0))`

单帧用 frame,first,second,reference 测两区高度。多视角用 views 沿参考系 axis_xy（默认 X）
测两端 Z 高度和绝对差 difference_mm。优先传 masks={机位: 工件掩码}。fixture_xy 和 geometry
中的 length_m、width_m、source 均可省略，缺省按实测可见范围取样，兼容 ram_length_m、slot_width_m。
掩码取选定实例的二维数组，如 $seg.masks.0。仅为测量，无法确认两端是否完整可见、插入或锁定。

### `measure_assembly(frame=None, part=None, target=None, reference='camera', T_reference_camera=None, *, views=None, static_scene=False, masks=None, geometry=None)`

单帧用 frame,part,target 选择器测位移。多视角用 views，part 可省略。返回可见表面中心
pick_xyz_m、fixture_xyz_m 和 delta_m，不代表抓点或完整位姿。可传每机位的 T_reference_camera
和 masks={机位: {pick: 掩码, fixture: 掩码}}。可选 geometry 中的 pick_height_m、fixture_height_m
是参考系内的高度提示，兼容 ram_height_m、board_height_m。source 标注来源。优先传实例掩码。
无掩码时按水平桌面上的两层点云估计候选，不能确认身份。旧 peg/lpeg 可退回颜色候选。
掩码取选定实例的二维数组，如 $seg.masks.0。非同步图像只有在静态场景下才适合融合。

### `solve_ik(dh, T_base_tcp, seed_rad, T_end_tcp=None, *, convention='standard', bounds_rad=None)`

Local DH fit, optional [lower, upper] bounds. For configured PiPER use robot_ik.

### `solve_fk(dh, q_rad, T_end_tcp=None, *, convention='standard')`

Explicit DH rows [a_m, alpha_rad, d_m, theta_offset_rad]. For configured PiPER use robot_fk.

### `look_at(eye_m=None, target_m=None, up=None, *, xyz=None, arm=None, camera=None, reference='operator_base', **options)`

eye_m + target_m computes a pose only. xyz aims a wrist with minimal turn unless up is given.

### `relative_pose(T_base_tcp, delta_m=None, rotvec_rad=None, center_m=None, reference='base', T_base_reference=None)`

Rotate about a point, then translate. Inputs share the initial reference frame.

### `preview_motion(start=None, end=None, samples=None, *, action=None, arm=None, target=None, speed=None, trajectory_steps=200, settle_steps=180)`

Interpolate poses or preview move_j, move_l or grip. MuJoCo samples contacts on a private state.

### `preview_view(measurement, offset_m=None)`

Express a candidate view in the current optical frame, without moving a device.

### `verify_grasp(feedback, evidence=None)`

Report independent object evidence separately from the gripper opening.

### `check_quality(measurement, criteria=None, **options)`

Evaluate depth evidence using the requested criteria.

### `get_rgb(frame)`

Read H×W×3 RGB uint8 pixels from one captured frame.

### `get_depth(frame)`

Read H×W depth in metres from one captured frame.

### `get_camera(frame)`

Read intrinsics, image shape, time, pose and action-relative age from the same exposure.

### `transform_point(matrix, point)`

Apply T_target_source (4×4) to a source xyz point in metres.

### `compose_transforms(first, second)`

Multiply T_A_B by T_B_C to obtain T_A_C.

### `invert_transform(matrix)`

Invert 4×4 T_A_B to return T_B_A.

### `get_transform(source, target=None, poses=None, frame=None)`

T_target_source at a supplied pose snapshot. Static extrinsics need no arm reads.

### `capture(camera=None, poses=None, stable=False, save=False, arm=None)`

Acquire RGB-D. PiPER wrists and stable=True use a stationary pose bracket. save=True retains one local keyframe.

### `capture_multi(cameras=None, poses=None)`

Collect individually timestamped frames, without claiming synchronization.

### `measure(camera=None, selector=None, **region)`

Read one camera. Selector fields are lower/upper RGB, roi [x,y,w,h] and component.

### `inspect(camera=None, selector=None, criteria=None, **region)`

Measure a region and report quality and gaps from the same frame.

### `preview(camera=None, selector=None, offset_m=None)`

Measure and generate an optical view candidate. No motor commands.

### `get_joints(arm=None)`

Read q_rad in device joint order.

### `get_joint_velocities(arm=None)`

Read qd_rad_s, radians per second.

### `get_end_pose(arm=None)`

Read T_base_link6 and T_base_tcp in metres.

### `get_gripper_feedback(arm=None)`

Read width_m and any available device feedback.

### `move_j(q_rad, arm=None, **options)`

Joint positions in radians. PiPER uses speed_percent. Aliases: q→q_rad, target→q_rad.

### `move_l(T_base_tcp, arm=None, **options)`

Absolute base-to-TCP in metres. PiPER uses speed_percent, nearby accepts explicit plan_nearby tolerances. Aliases: base_T_tcp→T_base_tcp, target→T_base_tcp.

### `set_gripper_width(width_m, arm=None, **options)`

Opening in metres. PiPER uses effort_nm. Does not confirm a grasp.

### `enable_arm(arm=None)`

Send an explicit drive enable request.

### `move_relative(delta_m=None, arm=None, rotvec_rad=None, center_m=None, reference='base', T_base_reference=None, **options)`

Translate and/or rotate the current TCP in a specified frame. Aliases: delta→delta_m, rotvec→rotvec_rad.

### `capture_after_move(receipt=None, camera=None, cameras=None, poses=None)`

Pass a receipt for a single frame and its timing evidence, or cameras for a fresh view map.

### `acquire_view(camera, T_base_camera, selector=None, criteria=None, current=None, **options)`

Reuse a sufficient view or change a wrist viewpoint and collect new evidence.

### `grasp_object(width_m, arm=None, **options)`

Issue a width command and record the subsequent observation separately.

### `measure_color_region_v1(camera=None, selector=None, **region)`

Read one camera. Selector fields are lower/upper RGB, roi [x,y,w,h] and component.

### `inspect_region(camera=None, selector=None, criteria=None, **region)`

Measure a region and report quality and gaps from the same frame.

### `rotate_relative(delta_m=None, arm=None, rotvec_rad=None, center_m=None, reference='base', T_base_reference=None, **options)`

Translate and/or rotate the current TCP in a specified frame. Aliases: rotvec→rotvec_rad.

### `set_width(width_m, arm=None, **options)`

Opening in metres. PiPER uses effort_nm. Does not confirm a grasp.

### `check_ram_edges(frame=None, first=None, second=None, reference=None, T_reference_camera=None, *, views=None, fixture_xy=None, static_scene=False, masks=None, geometry=None, axis_xy=(1.0, 0.0))`

单帧用 frame,first,second,reference 测两区高度。多视角用 views 沿参考系 axis_xy（默认 X）
测两端 Z 高度和绝对差 difference_mm。优先传 masks={机位: 工件掩码}。fixture_xy 和 geometry
中的 length_m、width_m、source 均可省略，缺省按实测可见范围取样，兼容 ram_length_m、slot_width_m。
掩码取选定实例的二维数组，如 $seg.masks.0。仅为测量，无法确认两端是否完整可见、插入或锁定。

### `propose_view(eye_m, target_m, up=(0, 0, 1))`

Optical frame in a reference frame. The +Z axis points at the target.

### `verify_view(measurement, criteria=None, **options)`

Evaluate depth evidence using the requested criteria.

### `segment(frame, target, threshold=0.5)`

SAM3 text segmentation. Output masks, scores and per-instance pixel statistics.

### `depth(frame, target='', threshold=0.5)`

LingBot-Depth RGB-D prediction in metres. Invalid predictions retain raw sensor depth.

### `locate(frame, target, threshold=0.5)`

Segment and refine one frame. Report each instance's median 3D point where calibrated.

### `to_world(frame, uv, z=None, T_world_camera=None)`

用原图 [u,v] 像素和光轴深度 z（米）反投影到世界系。省略 z 时读取对应像素。

### `to_pixel(frame, xyz, T_world_camera=None)`

将世界系三维点投影到原图，返回包含镜头畸变的 [u,v] 浮点像素。

### `cloud(frame, mask=None, depth=None, T_world_camera=None)`

由帧生成世界系 N×3 点云。可指定同帧掩码、补全深度、曝光时相机位姿。

### `transform_points(points, matrix)`

利用 4×4 位姿 T_target_source 把源系 N×3 点云变换到目标系。

### `crop_cloud(cloud, lower, upper)`

按 XYZ 闭区间 [lower, upper] 裁剪点云，保留原始顺序。

### `merge_clouds(clouds)`

按输入顺序拼接已配准到同一坐标系的多视角点云。

### `filter_cloud(cloud, sigma=3.5)`

对紧凑目标点云按到中位点的距离做单侧 MAD 离群点过滤。

### `cloud_stats(cloud)`

点云高度和范围统计。按 XYZ 返回中心、上下界、跨度和 5、50、95 分位。

### `cross_section(cloud, axis, center, thickness)`

以给定坐标为中心提取指定总厚度的点云截面。axis 为 X=0、Y=1、Z=2。

### `height_profile(cloud, axis=0, bins=12)`

沿 X=0 或 Y=1 等宽分箱，返回每箱中心、点数和高度分位数。空箱高度为 null。

### `fit_line(cloud)`

正交最小二乘拟合直线，返回中心、单位长轴及点到轴线的均方根距离。

### `fit_plane(cloud)`

拟合平面 normal·xyz + offset = 0，返回单位法向、中心和正交残差。

### `estimate_obb(cloud)`

PCA 有向包围盒。axes 的行是主轴，size_m 是各轴对应的边长。

### `fit_circle(cloud)`

三维圆周或圆弧的平面拟合与圆拟合。残差含离面误差和径向误差。

### `estimate_alignment(source, target)`

计算目标相对源点的偏移 delta_m、三维距离 distance_m 和水平距离 xy_m。

### `estimate_clearance(outer_m, inner_m)`

输入孔内径和销外径，求直径差和径向间隙，负值表示几何干涉。

### `render_overlay(image, mask=None, boxes=(), points=())`

Draw an RGB copy with a mask, xyxy boxes, and (u,v) points.

### `get_tcp(arm=None)`

Read the current 4x4 base-to-TCP pose in metres.

### `get_gripper(arm=None)`

Read the measured opening in metres.

### `grip(width, arm=None, **options)`

Command total jaw width in metres. PiPER requires effort_nm.

### `get_robot_state(arm=None)`

Read q, dq, opening, TCP pose and host receipt time for one arm or all arms.

### `get_workcell()`

Describe configured devices, coordinate frames and motion tools without opening them.

### `evaluate_view(frame)`

Report valid depth fraction, RGB standard deviation and action-relative age.

### `compare_views(first, second)`

Compare two frames. Positive change means more valid depth in the second.

### `inspect_image(image)`

Attach an RGB image to the next planner turn for this job.

### `artifact_source(ref)`

Trace an array, frame or derived result to all contributing frames.

### `save_artifact(ref, fmt=None)`

Export explicitly requested RGB, mask, depth or XYZ data in png, npy or ply format.

### `search_tools(query='', limit=5, *, effect=None, equivalent_to=None)`

按中英文 query 检索，或用 effect 精确匹配作用、equivalent_to 按原工具的作用和读写/观测属性查找。
精确查询返回本工位可绑定的 matches（含签名）和缺依赖的 unbound，仅查询，不执行。

### `describe_tool(name)`

Get a tool signature, version, required resources and device bindings.

### `remember(name, value)`

Bind value to a session variable referenced with $name.

### `create_skill(name, steps, outputs=None, description='', params=None, effect=None, version='1.0.0', **options)`

Define a portable skill. Use $args.x, $step and optional when={left,op,right}.

### `create_tool(name, expression=None, description='', params=None, effect=None, version='1.0.0', code=None, inputs=None, outputs=None, packages=None, entrypoint=None, args=(), kwargs=None, hashes=None)`

Define numeric expressions or install a binary package function and return its result now.

### `publish_tool(name=None, cases=None, definition=None)`

Record a candidate definition, or test and release a named computation using args/expect cases.

### `robot_fk(arm, q_rad)`

PiPER FK, no I/O. Use get_joints.q_rad as-is. Returns T_base_link6 and T_base_tcp in metres. Check gaps.

### `robot_ik(arm, T_base_tcp, seed_rad)`

PiPER IK, no I/O. Use base-to-TCP in metres and get_joints.q_rad seed. Returns calibrated radian candidate, residuals and gaps. No path check.

### `check_arm_status(arm=None, max_age_s=None, timeout_s=None, poll_s=None)`

Read status and fault flags. PiPER age, wait and poll seconds can be specified
just for this observation. Simulation reports joint readability only.

### `check_joint_limits(arm, q_rad)`

Check six calibrated PiPER joint positions in radians against SDK nominal limits.

### `check_trajectory(arm, path_rad, max_joint_step_rad=None, times_s=None, max_speed_rad_s=None, max_acceleration_rad_s2=None)`

Inspect 6-axis joint limits and optional step, speed and acceleration bounds.
Provide one timestamp per sample for speed and acceleration. Radians, seconds.

### `check_inter_arm_collision(arm, path_rad, peer_q_rad)`

Offline capsule clearance for one or more corrected 6-axis poses and a fixed
peer pose. Metres, radians. No hardware reads. An empty gaps list passes the model.

### `check_motion(arm, operation, args, seed_rad=None, samples=7, max_joint_step_rad=None, times_s=None, max_speed_rad_s=None, max_acceleration_rad_s2=None, peer_q_rad=None, **options)`

Read-only sampled PiPER move_j/move_l preview. Omit seed_rad to use current joints.
Pass peer_q_rad to check inter-arm clearance. Without it, collision_checked is false.
For speed or acceleration checks provide times_s, one timestamp per sample.

### `plan_nearby(arm, T_base_tcp, seed_rad=None, translation_tolerance_m=None, rotation_tolerance_rad=None, samples=7, max_joint_step_rad=None, max_candidates=25, seeds_rad=(), times_s=None, max_speed_rad_s=None, max_acceleration_rad_s2=None, peer_q_rad=None)`

Read-only PiPER line IK. Base xyz or rotation-vector tolerances are per-axis
bounds or scalar radii. No changes unless allowed. Pass peer_q_rad for inter-arm checks.

### `placement_pose(T_base_destination, T_tcp_object=None, *, T_base_tcp=None, T_base_object=None, T_destination_object=None, approach_offset_m=None)`

Compute a TCP goal without motion. Supply T_tcp_object or simultaneous T_base_tcp and
T_base_object during a rigid grasp. T_destination_object defaults to identity. Optional
approach_offset_m is in destination axes. Check reachability separately before moving.

### `capture_keyframe(camera=None, arm=None, save=True)`

Capture one stationary RGB-D frame and arm pose. save=True writes one local NPZ, no upload.
arm selects the base frame. For another arm's wrist both arms are observed.

### `find_object(target, camera=None, arm=None, criteria=None, save=False)`

Locate one instance from an RGB selector (lower/upper, roi, component) or SAM text.
Return sensor-depth median point_camera_m, point_base_m when calibrated, pose and quality.
save=True keeps one local RGB-D keyframe. No image upload.

### `probe_view(camera, T_base_camera, target=None, criteria=None, speed_percent=None, save=False, nearby=None)`

Move a wrist to T_base_camera in its own base, wait for completion and remeasure locally.

### `activate_observe(target, camera, candidate_poses=(), criteria=None, offsets_m=(), speed_percent=None, save=False, nearby=None)`

Recheck quality locally, rank and try permitted wrist poses until quality passes.
candidate_poses are T_base_camera. offsets_m are permitted base xyz shifts from the first view.

### `probe_grasp(target, width_m=0.0, tolerance_m=None, arm=None, camera=None, effort_nm=None, contact_effort_nm=None, grasp_offset_m=(0, 0, 0), save=False)`

Trial close at current TCP. Defaults to zero width and measured load increase vs pre-close.
Optional contact_effort_nm overrides adaptive torque detection. Verify target at TCP. Candidate only.

### `probe_lift(target, lift_m, tolerance_m, width_m=None, arm=None, camera=None, contact_effort_nm=None, grasp_offset_m=(0, 0, 0), speed_percent=None, save=False)`

Trial lift along base +Z after a successful probe_grasp on this arm and target.
Require fresh width/effort and visual co-motion across the lift.
Omit width_m and contact_effort_nm to reuse trial grasp settings.

### `check_holding(target=None, tolerance_m=None, arm=None, camera=None, width_m=None, contact_effort_nm=None, grasp_offset_m=None, save=False)`

Read live width, measured torque and target position. Reuse a matching trial grasp.
Report held only after observed lift and fresh follow-up. Never command a motion.

### `probe_alignment(target, destination, tolerance_m, arm=None, camera=None, axes='xy', offset_m=(0, 0, 0), speed_percent=None, save=False, *, target_markers=(), destination_markers=(), R_base_goal=None, rotation_tolerance_rad=None, max_rotation_rad=None, max_translation_m=None, min_baseline_m=None)`

One align_objects step, then remeasure. Set max_translation_m for a bounded probe.
Rotation requires target_markers, a direction reference, angular tolerance and both step limits.

### `align_objects(target, destination, tolerance_m, arm=None, camera=None, axes='xy', offset_m=(0, 0, 0), speed_percent=None, attempts=2, save=False, *, target_markers=(), destination_markers=(), R_base_goal=None, rotation_tolerance_rad=None, max_rotation_rad=None, max_translation_m=None, min_baseline_m=None)`

Align a rigidly held target to a landmark or base xyz. Remeasure after every step.
Optional target_markers: one additional visual selector for yaw or two for 3D (+X, XY plane).
Supply matching destination_markers or a 3x3 R_base_goal and rotation_tolerance_rad,
max_rotation_rad and max_translation_m. Keep directed landmarks visible and distinct.

### `pick_object(target, open_width_m=None, width_m=0.0, approach_m=None, lift_m=None, tolerance_m=None, arm=None, camera=None, speed_percent=None, effort_nm=None, contact_effort_nm=None, grasp_offset_m=(0, 0, 0), rotation=None, nearby=None, save_keyframes=(), retry_candidates=())`

Locate, open, approach from base +Z, remeasure, close, trial lift and verify co-motion.
target is an RGB selector or text. grasp_offset_m maps observed point to TCP in base axes.
Optional 3x3 rotation. Only confirmed empty grips may use retry_candidates with new
grasp_offset_m or rotation. Omit openings and torque threshold for device-based inference.

### `place_object(target, destination, open_width_m=None, approach_m=None, tolerance_m=None, width_m=None, arm=None, camera=None, speed_percent=None, effort_nm=None, contact_effort_nm=None, grasp_offset_m=(0, 0, 0), place_offset_m=(0, 0, 0), nearby=None, save_keyframes=())`

Recheck held object, approach, verify co-motion, lower, release and withdraw along base +Z.
destination is object xyz in arm base or a visual landmark. Add place_offset_m to that point.
Verify open fingers and two fresh observations within tolerance_m after withdrawal.

### `pick_and_place(target, destination, open_width_m=None, width_m=0.0, approach_m=None, lift_m=None, tolerance_m=None, arm=None, camera=None, speed_percent=None, effort_nm=None, contact_effort_nm=None, grasp_offset_m=(0, 0, 0), place_offset_m=(0, 0, 0), rotation=None, nearby=None, save_keyframes=(), retry_candidates=())`

Pick and verify, then place and recheck locally. Supply approach_m, lift_m and tolerance_m.
Omit open_width_m, width_m and contact_effort_nm for device range and relative load detection.

### `package_call(packages, entrypoint, args=(), kwargs=None, hashes=None)`

Resolve binary packages, run module:public_function once in isolation. JSON args/kwargs, returns result and SHA-256 wheel lock. No device operations.

### `list_tasks()`

Names and goals available to run_recipe. No device I/O.

### `describe_task(task)`

Inspect one registered task's inputs, steps/effects and acceptance rule.

### `run_recipe(task, camera=None, arm=None)`

Run and verify one read-only template in this job. task: inspect, measure, preview, check_part_depth, check_fixture_depth, compare_regions, joint_observation. Optional camera or arm ID. Returns result, facts, gaps.

### `stop_motion(arm=None)`

Latch workcell writes and request stop on all configured arms or the selected arm.
Physical standstill requires independent verification. No automatic reset or enable.

### `adjust_view(camera=None, T_base_camera=None, delta_rad=None, arm=None, **options)`

Send a wrist camera pose, or add delta_rad to the arm's first joint. PiPER uses speed_percent.

### `preview_contacts(action, target, arm=None, trajectory_steps=200, settle_steps=180)`

独立仿真预演接触对。缺少工位数字孪生时报告缺口。预测不能作为真机接触证据。

### `reframe_sim(camera, T_base_camera, selector=None, target_px=None, candidate_poses=(), max_center_error_px=None, **options)`

按显式 T_base_camera 调腕机并重拍。target_px 默认图像中心。
真机和仿真均可追加至多三个 candidate_poses，按顺序尝试直至满足 max_center_error_px 和深度要求。

### `probe_sim(arm, T_base_probe, T_base_retreat, contact, candidate_poses=(), min_normal_n=None, max_lateral_n=None, **options)`

探触、采样、回退和复核释放。contact 可用只读接触工具或仿真弹簧参数。
仿真可另给至多三个 candidate_poses。仅确认释放后，按侧向反馈从未试位置中重选。
min_normal_n 与 max_lateral_n 分别验收法向力与侧向力模长。

### `probe_contact(arm, T_base_probe, T_base_retreat, candidate_poses=(), min_normal_n=None, max_lateral_n=None)`

真机受控探触、回退并实测释放。需工位独立保护控制器和标定力传感器。
只接受显式候选位姿。min_normal_n、max_lateral_n 是验收阈值，不能替代控制器限值。
