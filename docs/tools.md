# 工具与技能目录

内置 120 个调用名称，按 11 个功能类别组织。类别用于检索，所有任务都可跨类组合工具。
在项目根目录执行 `./run.sh python -B -m tools.report_capabilities` 可从注册表重新生成本文档。
下表仅解析配置，不打开驱动。✓ 表示满足静态依赖，缺项显示缺少的资源。静态绑定无法确认设备在线、算法精度或任务完成。
副作用列包含依赖项可能产生的影响。device 表示可能写设备，file_optional 包括按选项保存的关键帧，image_queue 表示图片入队，上传还要满足任务策略。
vision_service 表示可能使用视觉服务。registry、memory、file、network、subprocess 分别表示注册表变更、任务变量、文件、网络或子进程。
证据列表示允许登记的来源类型。最终验收还要检查具体字段、时间、标定、图像交付和目标匹配。参见[架构说明](architecture.md)。

| 工位 | 静态可绑定 | 可绑定且可能写设备 |
|---|---:|---:|
| sim | 111 | 25 |
| replay | 77 | 0 |
| mujoco | 104 | 17 |
| mujoco_dual | 111 | 24 |
| piper_left | 115 | 23 |
| piper | 116 | 23 |

## 1. 工位与设备反馈 · 9

用 `--category feedback` 或 `search_tools(category="feedback")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `get_workcell` | 本名 | get_workcell | tool | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `get_robot_state` | 本名 | get_robot_state | tool | feedback | — | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `get_joints` | 本名 | get_joints | tool | feedback | — | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `get_joint_velocities` | 本名 | get_joint_velocities | tool | feedback | — | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `get_end_pose` | 本名 | get_end_pose | tool | feedback | — | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `get_tcp` | 本名 | get_tcp | tool | feedback | — | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `get_gripper_feedback` | 本名 | get_gripper_feedback | gripper | feedback | — | ✓ | gripper | ✓ | ✓ | ✓ | ✓ |
| `get_gripper` | 本名 | get_gripper | gripper | feedback | — | ✓ | gripper | ✓ | ✓ | ✓ | ✓ |
| `check_arm_status` | 本名 | check_arm_status | tool | feedback | — | ✓ | arm | ✓ | ✓ | ✓ | ✓ |

### 输入与输出

#### `get_workcell()`

Describe configured devices, coordinate frames and motion tools without opening them.

#### `get_robot_state(arm=None)`

Read q, dq, opening, TCP pose and host receipt time for one arm or all arms.

#### `get_joints(arm=None)`

Read q_rad in device joint order.

#### `get_joint_velocities(arm=None)`

Read qd_rad_s, radians per second.

#### `get_end_pose(arm=None)`

Read T_base_link6 and T_base_tcp in metres.

#### `get_tcp(arm=None)`

Read the current 4x4 base-to-TCP pose in metres.

#### `get_gripper_feedback(arm=None)`

Read width_m and any available device feedback.

#### `get_gripper(arm=None)`

Read the measured opening in metres.

#### `check_arm_status(arm=None, max_age_s=None, timeout_s=None, poll_s=None, wait_for_reached=False)`

Read one fresh status. timeout_s bounds data freshness waits by default.
Set wait_for_reached=true to observe fresh arrival and standstill for a full PiPER window.
This never commands the arm or confirms a receipt. Simulation has no controller signal.


## 2. 相机与图像采集 · 7

用 `--category capture` 或 `search_tools(category="capture")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `capture` | 本名 | rgbd_frame | capture | frame | file_optional | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `capture_keyframe` | 本名 | capture_keyframe | capture | frame | file_optional | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `capture_multi` | 本名 | capture_multi | capture | frame | file_optional | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `capture_after_move` | 本名 | capture_after_move | capture | frame | file_optional | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `get_camera` | 本名 | get_camera | capture | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `get_rgb` | 本名 | get_rgb | capture | array | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `get_depth` | 本名 | get_depth | capture | array | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### 输入与输出

#### `capture(camera=None, poses=None, stable=False, save=False, arm=None)`

Acquire RGB-D. PiPER wrists and stable=True use a stationary pose bracket. save=True retains one local keyframe.

#### `capture_keyframe(camera=None, arm=None, save=True)`

Capture one stationary RGB-D frame and arm pose. save=True writes one local NPZ, no upload.
arm selects the base frame. For another arm's wrist both arms are observed.

#### `capture_multi(cameras=None, poses=None)`

Return a camera-to-frame map. Any failed camera adds top-level gaps. Frames are not synchronized.

#### `capture_after_move(receipt=None, camera=None, cameras=None, poses=None)`

Pass a receipt for a single frame and its timing evidence, or cameras for a fresh view map.

#### `get_camera(frame)`

Read intrinsics, image shape, time, pose and action-relative age from the same exposure.

#### `get_rgb(frame)`

Read H×W×3 RGB uint8 pixels from one captured frame.

#### `get_depth(frame)`

Read H×W depth in metres from one captured frame.

H x W depth m


## 3. 目标识别与观测质量 · 17

用 `--category vision` 或 `search_tools(category="vision")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `color_mask` | 本名 | color_mask | vision | array | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `mask_stats` | 本名 | mask_stats | geometry | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `depth_stats` | 本名 | depth_stats | geometry | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `measure_region` | 本名 | measure_region | vision | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `segment` | 本名 | semantic_masks | vision | visual | vision_service | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `depth` | 本名 | refined_depth | vision | array | vision_service | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `locate` | 本名 | semantic_localization | vision | visual | vision_service | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `discover_regions` | 本名 | region_proposals | vision | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `find_object` | 本名 | find_object | vision | visual | file_optional, vision_service | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `measure` | 本名 | region_depth_statistics | vision | visual | file_optional | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `measure_color_region_v1` | measure | region_depth_statistics | vision | visual | file_optional | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `inspect` | 本名 | region_quality | vision | visual | file_optional | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `inspect_region` | inspect | region_quality | vision | visual | file_optional | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `check_quality` | 本名 | check_quality | vision | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `verify_view` | check_quality | check_quality | vision | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `evaluate_view` | 本名 | evaluate_view | vision | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `compare_views` | 本名 | compare_views | vision | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### 输入与输出

#### `color_mask(image, lower, upper)`

Inclusive bounds in RGB order.

#### `mask_stats(mask)`

Count pixels in a binary mask and report centroid, inclusive box and xywh bounding box.

#### `depth_stats(depth, mask=None)`

Summarize measured depth only. Keep invalid pixels in the denominator.

#### `measure_region(frame, lower=None, upper=None, roi=None, component=None)`

Measure a single component. An ambiguous selection reports a gap.

#### `segment(frame, target, threshold=0.5, box_xyxy=None)`

SAM3 text segmentation. Optional positive box [x1,y1,x2,y2] in original pixels.
Use selected_mask and selected_object for a unique target. Check selection_status and gaps.
A selected boxed instance with measured depth, pose and calibration can provide instance_ref
for find_object, pick_object, place_object and align_objects to relocalize on new frames.
The masks, objects and scores arrays are local to this frame and candidate order may change.

#### `depth(frame, target='', threshold=0.5)`

LingBot-Depth RGB-D prediction in metres. Invalid predictions retain raw sensor depth.

#### `locate(frame, target, threshold=0.5, box_xyxy=None)`

Segment and refine one frame, optionally with its own original-pixel positive box.
Check selection_status before using selected_object, selected_mask or instance_ref.
Report each candidate's median 3D point where calibrated.

#### `discover_regions(frame, roi_xyxy=None)`

Propose unclassified boxes from local depth relief and RGB contours without SAM.

Input and output boxes use original image [x1,y1,x2,y2] pixels, end exclusive.
Inspect the evidence before using a box prompt. No identity or grasp is verified.

#### `find_object(target, camera=None, arm=None, criteria=None, save=False)`

Locate one instance from an RGB selector, SAM text, or $seg.instance_ref.
A reference reprojects the measured footprint and runs SAM again on the new frame.
Return sensor-depth median point_camera_m, point_base_m when calibrated, pose and quality.
save=True keeps one local RGB-D keyframe. No image upload.

#### `measure(camera=None, selector=None, **region)`

Read one camera. Selector fields are lower/upper RGB, roi [x,y,w,h] and component.

#### `measure_color_region_v1(camera=None, selector=None, **region)`

Read one camera. Selector fields are lower/upper RGB, roi [x,y,w,h] and component.

#### `inspect(camera=None, selector=None, criteria=None, **region)`

Measure a region and report quality and gaps from the same frame.

#### `inspect_region(camera=None, selector=None, criteria=None, **region)`

Measure a region and report quality and gaps from the same frame.

#### `check_quality(measurement, criteria=None, **options)`

Evaluate depth evidence using the requested criteria.

#### `verify_view(measurement, criteria=None, **options)`

Evaluate depth evidence using the requested criteria.

#### `evaluate_view(frame)`

Report valid depth fraction, RGB standard deviation and action-relative age.

#### `compare_views(first, second)`

Compare two frames. Positive change means more valid depth in the second.


## 4. 坐标变换与投影 · 11

用 `--category transforms` 或 `search_tools(category="transforms")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `get_transform` | 本名 | get_transform | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `transform_point` | 本名 | transform_point | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `transform_points` | 本名 | transform_points | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `compose_transforms` | 本名 | compose_transforms | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `invert_transform` | 本名 | invert_transform | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `relative_pose` | 本名 | relative_pose | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `deproject` | 本名 | deproject | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `project` | 本名 | project | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `triangulate` | 本名 | triangulate | geometry | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `to_world` | 本名 | to_world | geometry | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `to_pixel` | 本名 | to_pixel | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### 输入与输出

#### `get_transform(source, target=None, poses=None, frame=None)`

T_target_source at a supplied pose snapshot. Static extrinsics need no arm reads.

#### `transform_point(matrix, point)`

Apply T_target_source (4×4) to a source xyz point in metres.

#### `transform_points(points, matrix)`

Transform an N×3 point cloud from the source to the target frame with the 4×4 pose T_target_source.

#### `compose_transforms(first, second)`

Multiply T_A_B by T_B_C to obtain T_A_C.

#### `invert_transform(matrix)`

Invert 4×4 T_A_B to return T_B_A.

#### `relative_pose(T_base_tcp, delta_m=None, rotvec_rad=None, center_m=None, reference='base', T_base_reference=None)`

Rotate about a point, then translate. Inputs share the initial reference frame.

#### `deproject(pixel, depth_m, K, D=None)`

Convert one distorted pixel and its optical Z to the optical frame.

#### `project(point, K, D=None)`

Project one optical-frame point to a distorted RGB image.

#### `triangulate(frame_a=None, pixel_a=None, frame_b=None, pixel_b=None, static_scene=False, *, left=None, right=None, uv_left=None, uv_right=None)`

Midpoint of the shortest segment connecting two observed world-space rays.

#### `to_world(frame, uv, z=None, T_world_camera=None)`

Back-project an original pixel [u,v] to world coordinates using optical depth z in metres. If omitted, read z at that pixel.

xyz m, world

#### `to_pixel(frame, xyz, T_world_camera=None)`

Project a 3D world point to floating-point pixel coordinates [u,v] in the original image, including lens distortion.

pixel uv


## 5. 点云、几何拟合与装配测量 · 19

用 `--category geometry` 或 `search_tools(category="geometry")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `point_cloud` | 本名 | point_cloud | geometry | array | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `cloud` | 本名 | cloud | geometry | array | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `crop_cloud` | 本名 | crop_cloud | geometry | array | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `merge_clouds` | 本名 | merge_clouds | geometry | array | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `filter_cloud` | 本名 | filter_cloud | geometry | array | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `cloud_stats` | 本名 | cloud_stats | geometry | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `cross_section` | 本名 | cross_section | geometry | array | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `height_profile` | 本名 | height_profile | geometry | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `fit_line` | 本名 | fit_line | geometry | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `fit_plane` | 本名 | fit_plane | geometry | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `fit_circle` | 本名 | fit_circle | geometry | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `estimate_obb` | 本名 | estimate_obb | geometry | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `estimate_alignment` | 本名 | estimate_alignment | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `estimate_clearance` | 本名 | estimate_clearance | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `projected_clearance` | 本名 | projected_clearance | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `compare_axial_offsets` | 本名 | compare_axial_offsets | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `measure_assembly` | 本名 | measure_assembly | vision | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `measure_end_levels` | 本名 | measure_end_levels | vision | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `check_ram_edges` | measure_end_levels | measure_end_levels | vision | visual | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### 输入与输出

#### `point_cloud(frame, mask=None, T_reference_camera=None)`

Nx3 camera or reference points. Use one aligned binary mask ($seg.selected_mask) or omit for the whole image.

xyz m, camera by default

#### `cloud(frame, mask=None, depth=None, T_world_camera=None)`

Build an N×3 world point cloud from a frame. Optionally supply a mask from the same frame, completed depth and the camera pose at exposure.

xyz m, world by default

#### `crop_cloud(cloud, lower, upper)`

Crop points to the inclusive XYZ bounds [lower, upper], preserving their original order.

#### `merge_clouds(clouds)`

Concatenate point clouds from multiple views in input order after registration to a common frame.

#### `filter_cloud(cloud, sigma=3.5)`

Filter a compact target cloud with a one-sided MAD test on distance from the median point.

#### `cloud_stats(cloud)`

Return the point cloud centre, bounds, span and 5th, 50th and 95th percentiles along each XYZ axis.

#### `cross_section(cloud, axis, center, thickness)`

Extract a point cloud cross-section of the specified total thickness about the given coordinate. Use axis 0 for X, 1 for Y or 2 for Z.

#### `height_profile(cloud, axis=0, bins=12)`

Bin points at equal intervals along X (0) or Y (1). Return each bin centre, count and height percentiles, with null heights for empty bins.

#### `fit_line(cloud)`

Fit a line by orthogonal least squares. Return the centre, unit direction and RMS distance to the line.

#### `fit_plane(cloud)`

Fit the plane normal·xyz + offset = 0. Return its unit normal, centre and orthogonal residual.

#### `fit_circle(cloud)`

Fit a plane and circle to a 3D ring or arc. Report out-of-plane and radial residuals.

#### `estimate_obb(cloud)`

Compute an oriented bounding box with PCA. Rows of axes are the principal axes, and size_m gives the corresponding side lengths.

#### `estimate_alignment(source, target)`

Compute the offset delta_m from source to target, the 3D distance distance_m and the horizontal distance xy_m.

#### `estimate_clearance(outer_m, inner_m)`

Compute diametral and radial clearance from the bore and pin diameters. Negative values indicate interference.

#### `projected_clearance(moving_points, fixed_points, normal, uncertainty_m)`

Project two measured N×3 envelopes in one frame onto the fixed-to-moving normal.
Supply swept samples for a path. Returns the signed lower bound for the supplied samples
only. This calculation cannot check unseen surfaces or certify a trajectory.

#### `compare_axial_offsets(source_ends, source_mark, reference_ends, reference_mark, uncertainty_m, tolerance_m)`

Compare end correspondences after hypothetical centering. Order both measured endpoint
pairs in the same intended direction. Use metres and a combined offset error bound.
An ambiguous outcome never selects an orientation or authorizes motion.

#### `measure_assembly(frame=None, part=None, target=None, reference='camera', T_reference_camera=None, *, views=None, static_scene=False, masks=None, geometry=None)`

Measure displacement in one frame with part and target selectors, or pass views for multiple cameras.
With views, part is optional. The visible surface centres pick_xyz_m and fixture_xyz_m and their
difference delta_m do not establish a grasp point or a full pose. Supply T_reference_camera per view
and prefer masks={camera: {pick: mask, fixture: mask}} with a 2D array per instance, e.g. $seg.selected_mask.
Optional geometry hints pick_height_m and fixture_height_m use reference-frame heights and accept
the aliases ram_height_m and board_height_m. Identify their origin in source. Without masks, two
height layers above a level table provide candidates of unknown identity. Legacy peg and lpeg modes
can use colour candidates. Fuse unsynchronised images only for a static scene.

#### `measure_end_levels(frame=None, first=None, second=None, reference=None, T_reference_camera=None, *, views=None, fixture_xy=None, static_scene=False, masks=None, geometry=None, axis_xy=(1.0, 0.0))`

Measure the heights of two regions using frame, first, second and reference. With multiple views,
measure the two end heights along the reference axis_xy (default X) and their absolute difference_mm.
Prefer masks={camera: part_mask} with a 2D array for the selected instance, e.g. $seg.selected_mask.
The fixture_xy argument and geometry fields length_m, width_m and source are optional. By default,
sample the visible extent. The aliases ram_length_m and slot_width_m are supported.
Measurements alone cannot confirm full visibility of both ends, insertion or locking.

#### `check_ram_edges(frame=None, first=None, second=None, reference=None, T_reference_camera=None, *, views=None, fixture_xy=None, static_scene=False, masks=None, geometry=None, axis_xy=(1.0, 0.0))`

Measure the heights of two regions using frame, first, second and reference. With multiple views,
measure the two end heights along the reference axis_xy (default X) and their absolute difference_mm.
Prefer masks={camera: part_mask} with a 2D array for the selected instance, e.g. $seg.selected_mask.
The fixture_xy argument and geometry fields length_m, width_m and source are optional. By default,
sample the visible extent. The aliases ram_length_m and slot_width_m are supported.
Measurements alone cannot confirm full visibility of both ends, insertion or locking.


## 6. 运动学、预演与规划 · 12

用 `--category planning` 或 `search_tools(category="planning")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `solve_ik` | 本名 | solve_ik | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `solve_fk` | 本名 | solve_fk | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `robot_ik` | 本名 | robot_ik | geometry | — | — | kinematic_arm | kinematic_arm | kinematic_arm | kinematic_arm | ✓ | ✓ |
| `robot_fk` | 本名 | robot_fk | geometry | — | — | kinematic_arm | kinematic_arm | kinematic_arm | kinematic_arm | ✓ | ✓ |
| `placement_pose` | 本名 | placement_pose | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `preview_motion` | 本名 | preview_motion | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `preview_contacts` | 本名 | preview_contacts | geometry | — | — | contact_preview | contact_preview | ✓ | ✓ | contact_preview | contact_preview |
| `check_joint_limits` | 本名 | check_joint_limits | geometry | — | — | kinematic_arm | kinematic_arm | kinematic_arm | kinematic_arm | ✓ | ✓ |
| `check_trajectory` | 本名 | check_trajectory | geometry | — | — | kinematic_arm | kinematic_arm | kinematic_arm | kinematic_arm | ✓ | ✓ |
| `check_inter_arm_collision` | 本名 | check_inter_arm_collision | geometry | — | — | inter_arm | inter_arm | inter_arm | inter_arm | inter_arm | ✓ |
| `check_motion` | 本名 | check_motion | geometry | — | — | kinematic_arm | kinematic_arm | kinematic_arm | kinematic_arm | ✓ | ✓ |
| `plan_nearby` | 本名 | plan_nearby | geometry | — | — | kinematic_arm | kinematic_arm | kinematic_arm | kinematic_arm | ✓ | ✓ |

### 输入与输出

#### `solve_ik(dh, T_base_tcp, seed_rad, T_end_tcp=None, *, convention='standard', bounds_rad=None)`

Local DH fit, optional [lower, upper] bounds. For configured PiPER use robot_ik.

#### `solve_fk(dh, q_rad, T_end_tcp=None, *, convention='standard')`

Explicit DH rows [a_m, alpha_rad, d_m, theta_offset_rad]. For configured PiPER use robot_fk.

#### `robot_ik(arm, T_base_tcp, seed_rad)`

PiPER IK, no I/O. Use base-to-TCP in metres and get_joints.q_rad seed. Returns calibrated radian candidate, residuals and gaps. No path check.

#### `robot_fk(arm, q_rad)`

PiPER FK, no I/O. Use get_joints.q_rad as-is. Returns T_base_link6 and T_base_tcp in metres. Check gaps.

#### `placement_pose(T_base_destination, T_tcp_object=None, *, T_base_tcp=None, T_base_object=None, T_destination_object=None, approach_offset_m=None)`

Compute a TCP goal without motion. Supply T_tcp_object or simultaneous T_base_tcp and
T_base_object during a rigid grasp. T_destination_object defaults to identity. Optional
approach_offset_m is in destination axes. Check reachability separately before moving.

#### `preview_motion(start=None, end=None, samples=None, *, action=None, arm=None, target=None, speed=None, trajectory_steps=200, settle_steps=180)`

Interpolate poses or preview move_j, move_l or grip. MuJoCo samples contacts on a private state.

#### `preview_contacts(action, target, arm=None, trajectory_steps=200, settle_steps=180)`

Preview contact pairs in a separate simulation. Report a gap if no workcell digital twin is available. Predicted contacts cannot establish physical contact.

#### `check_joint_limits(arm, q_rad)`

Check six calibrated PiPER joint positions in radians against SDK nominal limits.

#### `check_trajectory(arm, path_rad, max_joint_step_rad=None, times_s=None, max_speed_rad_s=None, max_acceleration_rad_s2=None)`

Inspect 6-axis joint limits and optional step, speed and acceleration bounds.
Provide one timestamp per sample for speed and acceleration. Radians, seconds.

#### `check_inter_arm_collision(arm, path_rad, peer_q_rad)`

Offline capsule clearance for one or more corrected 6-axis poses and a fixed
peer pose. Metres, radians. No hardware reads. An empty gaps list passes the model.

#### `check_motion(arm, operation, args, seed_rad=None, samples=7, max_joint_step_rad=None, times_s=None, max_speed_rad_s=None, max_acceleration_rad_s2=None, peer_q_rad=None, **options)`

Geometry only. This never establishes dispatch readiness. Omit seed_rad to use current joints.
Pass peer_q_rad to check inter-arm clearance. Without it, collision_checked is false.
For speed or acceleration checks provide times_s, one timestamp per sample.

#### `plan_nearby(arm, T_base_tcp, seed_rad=None, translation_tolerance_m=None, rotation_tolerance_rad=None, samples=7, max_joint_step_rad=None, max_candidates=25, seeds_rad=(), times_s=None, max_speed_rad_s=None, max_acceleration_rad_s2=None, peer_q_rad=None)`

Geometry only, independent of controller readiness. Base xyz or rotation-vector tolerances are per-axis
bounds or scalar radii. No changes unless allowed. Pass peer_q_rad for inter-arm checks.


## 7. 视角计算与主动观察 · 10

用 `--category viewpoint` 或 `search_tools(category="viewpoint")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `preview` | 本名 | view_candidate | vision | visual | file_optional | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `preview_view` | 本名 | preview_view | vision | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `propose_view` | 本名 | look_at | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `aim_camera` | 本名 | aim_camera | motion | — | device | ✓ | wrist_camera, arm | wrist_camera | ✓ | ✓ | ✓ |
| `look_at` | 本名 | legacy_look_at | motion | — | device | ✓ | wrist_camera, arm | wrist_camera | ✓ | ✓ | ✓ |
| `adjust_view` | 本名 | adjust_view | motion | — | device | ✓ | wrist_camera, arm | wrist_camera | ✓ | ✓ | ✓ |
| `acquire_view` | 本名 | acquire_view | motion | — | device, file_optional | ✓ | wrist_camera, arm | wrist_camera | ✓ | ✓ | ✓ |
| `probe_view` | 本名 | probe_view | vision | visual | device, file_optional, vision_service | ✓ | wrist_camera, arm | wrist_camera | ✓ | ✓ | ✓ |
| `activate_observe` | 本名 | activate_observe | vision | visual | device, file_optional, vision_service | ✓ | wrist_camera, arm | wrist_camera | ✓ | ✓ | ✓ |
| `reframe_sim` | 本名 | reframe_sim | motion | — | device, file_optional | ✓ | wrist_camera, arm | wrist_camera | ✓ | ✓ | ✓ |

### 输入与输出

#### `preview(camera=None, selector=None, offset_m=None)`

Measure and generate an optical view candidate. No motor commands.

#### `preview_view(measurement, offset_m=None)`

Express a candidate view in the current optical frame, without moving a device.

#### `propose_view(eye_m, target_m, up=(0, 0, 1))`

Optical frame in a reference frame. The +Z axis points at the target.

computed pose only

#### `aim_camera(xyz, arm=None, camera=None, up=None, reference='operator_base', **options)`

Move a wrist camera to face xyz in reference. If specified, arm must own camera.

motion receipt

#### `look_at(eye_m=None, target_m=None, up=None, *, xyz=None, arm=None, camera=None, reference='operator_base', **options)`

Compatibility only. Prefer propose_view for geometry or aim_camera for physical motion.

legacy dual mode, use propose_view or aim_camera

#### `adjust_view(camera=None, T_base_camera=None, delta_rad=None, arm=None, **options)`

Move a wrist camera using either T_base_camera or delta_rad. arm must own camera.

#### `acquire_view(camera, T_base_camera, selector=None, criteria=None, current=None, **options)`

Reuse a sufficient view or change a wrist viewpoint and collect new evidence.

#### `probe_view(camera, T_base_camera, target=None, criteria=None, speed_percent=None, save=False, nearby=None)`

Move a wrist to T_base_camera in its own base, wait for completion and remeasure locally.

#### `activate_observe(target, camera, candidate_poses=(), criteria=None, offsets_m=(), speed_percent=None, save=False, nearby=None)`

Recheck quality locally, rank and try permitted wrist poses until quality passes.
candidate_poses are T_base_camera. offsets_m are permitted base xyz shifts from the first view.

#### `reframe_sim(camera, T_base_camera, selector=None, target_px=None, candidate_poses=(), max_center_error_px=None, **options)`

Reposition the wrist camera using T_base_camera and capture a fresh image. target_px defaults
to the image centre. On hardware or in simulation, supply up to three additional candidate_poses.
Try them in order until the view meets max_center_error_px and the depth requirements.

can move physical hardware


## 8. 设备控制与基础运动 · 9

用 `--category control` 或 `search_tools(category="control")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `enable_arm` | 本名 | enable_arm | motion | — | device | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `stop_motion` | 本名 | stop_motion | motion | — | device | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `move_j` | 本名 | move_j | motion | — | device | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `move_l` | 本名 | move_l | motion | — | device | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `move_relative` | 本名 | move_relative | motion | — | device | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `rotate_relative` | move_relative | move_relative | motion | — | device | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `set_gripper_width` | 本名 | set_gripper_width | gripper | — | device | ✓ | gripper | ✓ | ✓ | ✓ | ✓ |
| `set_width` | set_gripper_width | set_gripper_width | gripper | — | device | ✓ | gripper | ✓ | ✓ | ✓ | ✓ |
| `grip` | set_gripper_width | set_gripper_width | gripper | — | device | ✓ | gripper | ✓ | ✓ | ✓ | ✓ |

### 输入与输出

#### `enable_arm(arm=None)`

Send an explicit drive enable request.

#### `stop_motion(arm=None)`

Latch workcell writes and request stop on all configured arms or the selected arm.
Physical standstill requires independent verification. No automatic reset or enable.

#### `move_j(q_rad, arm=None, **options)`

Joint positions in radians. PiPER uses speed_percent. Aliases: q→q_rad, target→q_rad.

receipt, input rad

#### `move_l(T_base_tcp, arm=None, **options)`

Absolute base-to-TCP in metres. PiPER uses speed_percent, nearby accepts explicit plan_nearby tolerances. Aliases: base_T_tcp→T_base_tcp, target→T_base_tcp.

receipt, input T_base_tcp m

#### `move_relative(delta_m=None, arm=None, rotvec_rad=None, center_m=None, reference='base', T_base_reference=None, **options)`

Translate and/or rotate the current TCP in a specified frame. Aliases: delta→delta_m, rotvec→rotvec_rad.

#### `rotate_relative(delta_m=None, arm=None, rotvec_rad=None, center_m=None, reference='base', T_base_reference=None, **options)`

Translate and/or rotate the current TCP in a specified frame. Aliases: rotvec→rotvec_rad.

#### `set_gripper_width(width_m, arm=None, **options)`

Opening in metres. PiPER uses effort_nm. Does not confirm a grasp.

width_m command receipt

#### `set_width(width_m, arm=None, **options)`

Opening in metres. PiPER uses effort_nm. Does not confirm a grasp.

width_m command receipt

#### `grip(width=None, arm=None, *, width_m=None, **options)`

Command total jaw width in metres with width_m (legacy width). PiPER requires effort_nm.

width_m command receipt


## 9. 抓取、对齐、放置与探触 · 12

用 `--category manipulation` 或 `search_tools(category="manipulation")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `grasp_object` | 本名 | grasp_object | gripper | skill | device | ✓ | direct_held, gripper | direct_held | direct_held | direct_held | direct_held |
| `verify_grasp` | 本名 | verify_grasp | gripper | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `probe_grasp` | 本名 | probe_grasp | gripper | skill | device, file_optional, vision_service | ✓ | gripper | ✓ | ✓ | ✓ | ✓ |
| `probe_lift` | 本名 | probe_lift | gripper | skill | device, file_optional, vision_service | ✓ | arm, gripper | ✓ | ✓ | ✓ | ✓ |
| `check_holding` | 本名 | check_holding | gripper | skill | file_optional, vision_service | ✓ | gripper | ✓ | ✓ | ✓ | ✓ |
| `pick_object` | 本名 | pick_object | gripper | skill | device, file_optional, vision_service | ✓ | arm, gripper | ✓ | ✓ | ✓ | ✓ |
| `place_object` | 本名 | place_object | gripper | skill | device, file_optional, vision_service | ✓ | arm, gripper | ✓ | ✓ | ✓ | ✓ |
| `pick_and_place` | 本名 | pick_and_place | gripper | skill | device, file_optional, vision_service | ✓ | arm, gripper | ✓ | ✓ | ✓ | ✓ |
| `probe_alignment` | 本名 | probe_alignment | motion | skill | device, file_optional, vision_service | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `align_objects` | 本名 | align_objects | motion | skill | device, file_optional, vision_service | ✓ | arm | ✓ | ✓ | ✓ | ✓ |
| `probe_sim` | 本名 | contact_probe | motion | — | device | ✓ | simulation, arm | ✓ | ✓ | simulation | simulation |
| `probe_contact` | 本名 | contact_probe | motion | — | device | guarded_contact | guarded_contact, arm | guarded_contact | guarded_contact | guarded_contact | guarded_contact |

### 输入与输出

#### `grasp_object(width_m, arm=None, **options)`

Close only with direct held feedback. Check dispatched before any retry.
PiPER needs probe_grasp then probe_lift. A width measurement alone cannot verify a grasp.

held evidence required

#### `verify_grasp(feedback, evidence=None)`

Summarize supplied evidence only. Use check_holding to collect new grasp observations.

#### `probe_grasp(target, width_m=0.0, tolerance_m=None, arm=None, camera=None, effort_nm=None, contact_effort_nm=None, grasp_offset_m=(0, 0, 0), save=False, width_tol_m=None)`

Trial close at current TCP. Defaults to zero width and measured load increase vs pre-close.
For a new close, `contact_effort_nm` specifies a measured torque minimum.
`width_tol_m` sets the contact interpretation boundary above the requested
opening. The motion receipt retains its original station checks. Verify target at TCP. Candidate only.

candidate only

#### `probe_lift(target, lift_m, tolerance_m, width_m=None, arm=None, camera=None, contact_effort_nm=None, grasp_offset_m=None, speed_percent=None, save=False, co_motion_tolerance_m=None, rise_tolerance_m=None)`

Trial lift along base +Z after a successful probe_grasp on this arm and target.
Require fresh width/effort and visual co-motion across the lift.
A visual-only pre-lift loss needs two fresh matching samples before dispatch.
Re-enter a completed lift at its original path to check the grasp with fresh
observations. The lift cannot be sent twice for that same closure. The original
criteria stay in the receipt history. An operator may confirm co-motion,
rise error, jaw opening and measured contact torque limits for
[new observations](manipulation.md#changing-the-criteria-for-a-fresh-review).
The original closing baseline and required load change remain in force.
RGB-D streams with device counters or clocks default to three observations.
Omit width_m and contact_effort_nm to reuse trial grasp settings.

trial lift evidence

#### `check_holding(target=None, tolerance_m=None, arm=None, camera=None, width_m=None, contact_effort_nm=None, grasp_offset_m=None, save=False)`

Read live width, measured torque and target position. Reuse a matching trial grasp.
Report held after an observed lift and fresh follow-up or target-aware device feedback.
Recheck a visual-only loss before or after the lift with at least two fresh observations. Never command a motion.
An [operator or model holding report](manipulation.md#reporting-a-grasp-while-physical-evidence-is-pending)
can advance independent observation without another grasp recheck. A report
alone cannot authorize transport, release or insertion.

candidate or verified held

#### `pick_object(target, open_width_m=None, width_m=0.0, approach_m=None, lift_m=None, tolerance_m=None, arm=None, camera=None, speed_percent=None, effort_nm=None, contact_effort_nm=None, grasp_offset_m=(0, 0, 0), rotation=None, nearby=None, save_keyframes=(), retry_candidates=(), width_tol_m=None)`

Locate, open, approach from base +Z, remeasure, close, trial lift and verify co-motion.
target is an RGB selector, text or $seg.instance_ref. grasp_offset_m maps observed point to TCP in base axes.
Optional 3x3 rotation. Only confirmed empty grips may use retry_candidates with new
grasp_offset_m or rotation. Omit openings and torque threshold for device-based inference.

#### `place_object(target, destination, open_width_m=None, approach_m=None, tolerance_m=None, width_m=None, arm=None, camera=None, speed_percent=None, effort_nm=None, contact_effort_nm=None, grasp_offset_m=None, place_offset_m=(0, 0, 0), nearby=None, save_keyframes=())`

Recheck held object, approach, verify co-motion, lower, release and withdraw along base +Z.
Require a verified lift or fresh independent target-aware device evidence.
destination is object xyz in arm base, a visual landmark or $seg.instance_ref. Add place_offset_m.
Verify open fingers and two fresh observations within tolerance_m after withdrawal.

#### `pick_and_place(target, destination, open_width_m=None, width_m=0.0, approach_m=None, lift_m=None, tolerance_m=None, arm=None, camera=None, speed_percent=None, effort_nm=None, contact_effort_nm=None, grasp_offset_m=(0, 0, 0), place_offset_m=(0, 0, 0), rotation=None, nearby=None, save_keyframes=(), retry_candidates=(), width_tol_m=None)`

Pick and verify, then place and recheck locally. Supply approach_m, lift_m and tolerance_m.
Omit open_width_m, width_m and contact_effort_nm for device range and relative load detection.

#### `probe_alignment(target, destination, tolerance_m, arm=None, camera=None, axes='xy', offset_m=(0, 0, 0), speed_percent=None, save=False, *, target_markers=(), destination_markers=(), R_base_goal=None, rotation_tolerance_rad=None, max_rotation_rad=None, max_translation_m=None, min_baseline_m=None)`

One align_objects step, then remeasure. Set max_translation_m for a bounded probe.
Rotation requires target_markers, a direction reference, angular tolerance and both step limits.

#### `align_objects(target, destination, tolerance_m, arm=None, camera=None, axes='xy', offset_m=(0, 0, 0), speed_percent=None, attempts=2, save=False, *, target_markers=(), destination_markers=(), R_base_goal=None, rotation_tolerance_rad=None, max_rotation_rad=None, max_translation_m=None, min_baseline_m=None)`

Align a verified held object or a configured rigid marker to a landmark or base xyz.
Use an RGB selector, text or $seg.instance_ref. Recheck attachment and alignment after every step.
Optional target_markers: one additional visual selector for yaw or two for 3D (+X, XY plane).
Supply matching destination_markers or a 3x3 R_base_goal and rotation_tolerance_rad,
max_rotation_rad and max_translation_m. Keep directed landmarks visible and distinct.

#### `probe_sim(arm, T_base_probe, T_base_retreat, contact, candidate_poses=(), min_normal_n=None, max_lateral_n=None, **options)`

Probe, sample contact, retreat and verify release. Supply a read-only tool or simulated spring
parameters for contact. In simulation, supply up to three additional candidate_poses.
Once release is confirmed, select an untried pose using lateral feedback. Check normal force
against min_normal_n and lateral force magnitude against max_lateral_n.

#### `probe_contact(arm, T_base_probe, T_base_retreat, candidate_poses=(), min_normal_n=None, max_lateral_n=None)`

Probe under controlled contact on hardware, retreat and measure release. Requires an independent
protective controller and a calibrated force sensor. Supply explicit candidate poses only.
The acceptance thresholds min_normal_n and max_lateral_n do not replace controller limits.


## 10. 可视化、数据传递与保存 · 5

用 `--category data` 或 `search_tools(category="data")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `render_overlay` | 本名 | render_overlay | geometry | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `inspect_image` | 本名 | inspect_image | tool | image | image_queue | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `artifact_source` | 本名 | artifact_source | tool | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `save_artifact` | 本名 | save_artifact | tool | — | file | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `remember` | 本名 | remember | tool | — | memory | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### 输入与输出

#### `render_overlay(image, mask=None, boxes=(), points=())`

Draw an RGB copy with a mask, xyxy boxes, and (u,v) points.

#### `inspect_image(image)`

Queue an RGB image for planning when permitted. Identical pixels in this queue share an attachment ID.

#### `artifact_source(ref)`

Trace an array, frame or derived result to all contributing frames.

#### `save_artifact(ref, fmt=None)`

Export explicitly requested RGB, mask, depth or XYZ data in png, npy or ply format.

#### `remember(name, value)`

Bind a task-local $name at a top-level step. Within a skill use the step's 'as' binding.


## 11. 工具发现、配方与扩展 · 9

用 `--category extensions` 或 `search_tools(category="extensions")` 检索。

| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | sim | replay | mujoco | mujoco_dual | piper_left | piper |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `search_tools` | 本名 | search_tools | tool | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `describe_tool` | 本名 | describe_tool | tool | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `list_tasks` | 本名 | list_tasks | tool | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `describe_task` | 本名 | describe_task | tool | — | — | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `run_recipe` | 本名 | run_recipe | tool | recipe | file_optional | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `create_skill` | 本名 | create_skill | tool | — | registry | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `create_tool` | 本名 | create_tool | tool | — | file, network, registry, subprocess | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `publish_tool` | 本名 | candidate | tool | — | file, registry | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `package_call` | 本名 | package_call | tool | — | file, network, subprocess | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

### 输入与输出

#### `search_tools(query='', limit=5, *, effect=None, equivalent_to=None, category=None)`

Filter by category and search by keyword, exact effect, or equivalent_to for a matching read/write and observation contract.
Exact lookups return available signatures in matches and missing dependencies in unbound. No tool is executed.

#### `describe_tool(name)`

Get a tool signature, version, required resources and device bindings.

#### `list_tasks()`

Names and goals available to run_recipe. No device I/O.

#### `describe_task(task)`

Inspect one registered task's inputs, steps/effects and acceptance rule.

#### `run_recipe(task, camera=None, arm=None)`

Run and verify one read-only template in this job. task: inspect, measure, preview, check_part_depth, check_fixture_depth, compare_regions, joint_observation. Optional camera or arm ID. Returns result, facts, gaps.

#### `create_skill(name, steps, outputs=None, description='', params=None, effect=None, version='1.0.0', **options)`

Define a portable skill. Use $args.x, $step and optional when={left,op,right}.

#### `create_tool(name, expression=None, description='', params=None, effect=None, version='1.0.0', code=None, inputs=None, outputs=None, packages=None, entrypoint=None, args=(), kwargs=None, hashes=None)`

Define numeric expressions or install a binary package function and return its result now.

#### `publish_tool(name=None, cases=None, definition=None)`

Record a candidate definition, or test and release a named computation using args/expect cases.

#### `package_call(packages, entrypoint, args=(), kwargs=None, hashes=None)`

Resolve binary packages, run module:public_function once in isolation. JSON args/kwargs, returns result and SHA-256 wheel lock. No device operations.
