# 本地感知、试探与抓放

R 给出目标、容差、可选动作和所需关键帧。E 在同一任务内取证、试探和复测。下表中的技能在真机、逻辑仿真和 MuJoCo 共用同一注册表和执行路径。每项结果的 `gaps` 列出缺少的证据。任务最终是否成功由独立验收器判断。

| 技能 | 输入重点 | 本地行为 |
|---|---|---|
| `capture_keyframe` | `camera`、`arm`、`save` | 拍摄一组 RGB-D 和对应臂位姿，默认保存到本地 |
| `find_object` | `target`、可选 `criteria` | 对一个可区分的实例，用传感器深度求三维中位点。标定可用时返回 `point_base_m` |
| `activate_observe` | `target`、腕机、`candidate_poses` 或 `offsets_m` | 先评估当前观测。失败时从许可的候选中选择下一视角，移动后按原判据复测 |
| `probe_view` | 腕机和 `T_base_camera` | 实际移动到一个指定观察位，完成后拍摄并测量 |
| `placement_pose` | 目标框架与物体在 TCP 中的位姿 | 纯计算目标 TCP 位姿和可选的接近位姿 |
| `probe_alignment` | `target`、`destination`、`tolerance_m`，可选方向特征 | 依据实测偏差做至多一次校正并复测 |
| `align_objects` | 同上，可指定 `axes` 和 `attempts` | 默认沿基座 xy 校正，支持三维位置、偏航角和完整姿态的闭环校正 |
| `probe_grasp` | Target at the current TCP, `tolerance_m` | Try a grasp and record a candidate. Use a trial lift if needed. Reuse a matching accepted holding decision. |
| `probe_lift` | 同臂同目标的有效试夹基线、目标、`lift_m` 和容差 | 重新获取夹持证据，再沿基座 +Z 试提，确认工件跟随夹爪上升 |
| `check_holding` | 同一任务中可沿用刚才的试抓参数 | 仅重测。试提之前只报告候选，试提后结合共移结果复核持物状态 |
| `pick_object` | 目标、接近高度、试提高度和容差 | 定位、张爪、预抓、重定位纠偏、接近、试夹、试提 |
| `place_object` | Target, placement point, approach height and tolerance | Transport, lower, release, withdraw and check the placement. With [release_evidence](operator-control.md#one-decision-per-grasp), verify and release in place without moving the arm. |
| `pick_and_place` | 抓取及放置参数 | 只有试提证据通过才进入放置，输出最近的放置证据和抓取帧标识 |

## 一次抓放如何配置

以下对象可作为计划中的一步。数据来自离线测试夹具，仅用于理解参数。真实工位应根据观测和任务设置抓取面偏置、接近方向、试提高度和定位容差。任务描述无需给出夹爪开度或力矩阈值。

```json
{
  "tool": "pick_and_place",
  "as": "transfer",
  "args": {
    "arm": "left",
    "camera": "fixed",
    "target": {"lower": [200, 0, 0], "upper": [255, 50, 50]},
    "destination": [0.015, 0.006, 0.4],
    "approach_m": 0.04,
    "lift_m": 0.02,
    "tolerance_m": 0.001,
    "speed_percent": 30,
    "effort_nm": 1.0,
    "save_keyframes": ["localize", "test_lift", "after_place"]
  }
}
```

对应的任务验收字段可写作 `"verification": {"id": "placed", "value": "$transfer", "arm": "left"}`。只做抓取时使用 `grasp`，仅试夹使用 `grasp_candidate`，对齐使用 `aligned`。可指定 `target` 核对选择器。验收通过 `observation_id` 查询当前任务的受信证据。同臂后续命令会使旧持物证据失效。

- `target` 可填 RGB 阈值、ROI 和连通域选择器，也可用文字调用本地 SAM 分割。文字分割得到多个实例时返回歧义。位姿估计使用实测深度，测到的点对应物体可见表面。视图中有多个相同物体时需先约束实例范围。
- `arm` 选定目标坐标的基座。抓放默认使用工位的 `operator`。优先选能够在各阶段观测目标的相机。固定相机、操作腕机和另一台臂上的观察腕机均可使用，前提是相应的标定链齐全。
- `grasp_offset_m` 是从观测点到 TCP 的基座系三维偏移。`rotation` 为可选的基座到 TCP 的 3×3 旋转矩阵，省略时保持初始朝向。接近与撤爪沿基座 Z 轴。抓放时沿用固定偏移，物体转向后需要重新换算该偏移。
- `destination` 可以直接给基座系三维坐标，也可以是另一视觉目标。目标观测点最终应到达该坐标加 `place_offset_m`。如选取的是支撑面，应考虑物体可见点与支撑面的高度差。工具按三维点位置、松爪及撤爪后两次观测的稳定性验收，无法单独证明整个物体轮廓落入区域、支撑面承重或机械装配已锁定。
- `tolerance_m` 用于视觉定位、随动误差和放置误差。试提和撤爪应产生大于这一容差的可辨识变化。选取适合对象的 `lift_m` 与 `approach_m`。这些输入没有自动转成允许的邻域搜索半径。
- 可选的 `nearby` 为 `plan_nearby` 允许的参数。在已配置该运动学模型的工位，它用于预抓位、放置上方的途经点或观察位。接触点、试提和最终放置仍依据任务目标。双臂 PiPER 下的抓放动作共用[臂间胶囊检测](inter_arm.md)。检测不包含环境和抓起的物体。

## 从物体目标位姿计算 TCP 位姿

`place_object` 按目标点加偏移放置，保持搬运起始朝向。若需要改变朝向，可先用纯计算工具 `placement_pose`。记 B、D、O、TCP 分别为操作臂基座、目标框架、物体和工具坐标系，变换矩阵的平移量用米。

\[
{}^{B}T_{TCP}^{*} = {}^{B}T_D\,{}^{D}T_O^{*}\,({}^{TCP}T_O)^{-1}
\]

- 传入 `T_base_destination` 及物体相对目标的期望位姿 `T_destination_object`。省略后者表示目标框架就是期望的物体框架。
- 抓取关系可直接提供 `T_tcp_object`，也可传入刚性抓持期间同一时刻、同一基座下的 `T_base_tcp` 和 `T_base_object`。发生滑移时需要重测。单个三维点无法确定刚体朝向。
- 返回 `T_tcp_object`、`T_base_object_goal`、`T_base_tcp`。若给出目标框架中的 `approach_offset_m`，则另算同朝向的 `T_base_approach`，否则为 `null`。工具不推测插入方向，不调用设备或检查可达性。可把结果用于 `check_motion`、后续运动规划和视觉复测。

## 用同帧特征对齐位置与姿态

`target` 是随臂刚性运动的可见特征，作为物体坐标系原点。`destination` 是另一个视觉特征或基座系三维点。`axes` 决定校正物体原点的哪些平移分量，默认 `xy`，全位置用 `xyz`。目标平移偏置 `offset_m` 沿基座轴。只给这两个点时，不估计角度。

| 目标 | `target_markers` 中的附加特征 | 同步测量的方向 |
|---|---|---|
| 偏航角 | 一处可稳定区分的端点 | 从原点到端点在基座 XY 面的有向投影 |
| 完整姿态 | 有序的两处特征 | 从原点到第一点定义 +X，第二点在物体 XY 面的 +Y 一侧，三点确定右手系 |

每个附加特征可用 RGB 选择器或文字描述，须能在同一 RGB-D 帧中分别辨认。可选择物体自身的缺口、角点或标记。每次复测都重新定位。目标方向用对应的 `destination_markers` 给出，支持视觉选择器或基座系点。已知目标朝向时也可改用 3×3 旋转矩阵 `R_base_goal`。偏航模式仅比较它的第一列在基座 XY 面的投影。基线或第二点到 X 轴的距离过小会返回方向证据不足，`min_baseline_m` 默认沿用 `tolerance_m`，另排除数值上退化的方向。两端有歧义时，先换视或寻找能区分正反的特征。

下例使用合成夹具上的两处颜色标记，校正偏航角并保持指定的平面位置。数字仅演示接口。

```json
{
  "tool": "align_objects",
  "args": {
    "arm": "left",
    "camera": "fixed",
    "target": {"lower": [255, 0, 0], "upper": [255, 0, 0]},
    "target_markers": [{"lower": [0, 255, 0], "upper": [0, 255, 0]}],
    "destination": [0.01, 0, 0.5],
    "destination_markers": [[0.01, 0.02, 0.5]],
    "tolerance_m": 0.0005,
    "rotation_tolerance_rad": 0.02,
    "max_translation_m": 0.004,
    "max_rotation_rad": 0.2,
    "attempts": 10
  }
}
```

角度模式需给出 `rotation_tolerance_rad` 和两个单步上限。每步计算最短旋转，以实测物体原点为旋转中心求 TCP 目标，将偏心带来的 TCP 位移也计入 `max_translation_m`。这限制了相邻目标的差值，实际轨迹由运动控制器执行。纯平移也可指定 `max_translation_m`。

每次 `move_l` 都沿用运动检查、回执和恢复路径。新帧中选定轴上的位置误差范数 `error_m` 和所要求的转角误差 `rotation_error_rad` 均达标后才签发 `aligned` 证据，角度模式记录 `rotation_mode` 为 `yaw` 或 `xyz`。超差项未改善、帧过旧或达到次数上限时停止纠偏，保留缺口。对齐只能证明这些可见特征在指定容差内。后续插入、就位、锁定或释放仍需各自的证据。

对上例可指定 `"verification": {"id":"aligned","axes":"xy","destination":[0.01,0,0.5],"rotation_mode":"yaw","tolerance_m":0.0005,"rotation_tolerance_rad":0.02}`。E 从台账核实这些字段，单纯的平移成功不能通过该角度要求。

离线测试可运行 `./run.sh python -B -m unittest tests.motion.test_alignment`，覆盖偏心旋转、跨 ±π 的偏航修正、三维姿态、退化标记、旧帧及中断恢复。

## 无开度和力矩先验时的持物判断

1. 张爪目标按显式 `open_width_m`、设备配置 `gripper_range_m` 上限、驱动读取的 `sdk_range_m` 上限依次选择。SDK 行程是配置值，不能证明机械限位或指尖间隙。无行程信息时可沿用抓取前已张开的实测开度。放置沿用本次抓取的张开目标，独立放置可回查试夹前的开度。若没有可用的张开依据，返回 `missing_gripper_open_range`。
2. 试夹以 `width_m=0` 为默认空闭合目标，允许显式设置。PiPER 发令前采集张爪反馈，动作回执将这一参考值与本次闭合绑定。默认要求实际开度相对张开时减小，仍比闭合目标大，两个差值均超过开度容差，并且实测力矩绝对值比闭合前增大。监测器检查反馈时序、稳定性和使能状态。未核实的回执、过期基线、仅有开度或力矩增大都不足以证明抓取。
3. 视觉要求目标实测点加 `grasp_offset_m` 后落在 TCP 的 `tolerance_m` 范围内。这用作目标位于指间的近似判断，依赖抓取偏置和标定。试夹成功只签发 `candidate`。沿基座 +Z 小幅试提后，目标上升量须与试提高度一致，且三维位移与 TCP 一致，才签发 `held`。测量结果包含 `gripper_before`、`effort_change_nm`、`width_residual_m` 和新反馈。
4. `check_holding()` 不发运动命令。它复用同一任务或同一会话连续直接调用中的试抓参数，读取新的视觉、力矩和开度，结合试提证据返回 `candidate`、`held`、`empty` 或 `unknown`。若夹爪已再次发令、标定变化或实测不再符合试提结果，旧试提证据不能单独证明仍持物。

自动调度和显式调用 `probe_lift` 都要求 `probe_grasp` 已签发同臂同目标的试夹候选。E 查验标定版本、工位台账中该臂最后一次实际发出的夹爪指令及其完成回执。再次开合、空夹或失去夹持证据后旧候选失效。仅有闭合记录、模型给出的力矩阈值或 `held=true` 文本均不能授权试提。自动调度还会跳过已经成功试提的候选。

`effort_nm` 控制下发力矩，PiPER 工位默认 1.0 N·m，与 1000 mN·m 对应。可选 `contact_effort_nm` 用于显式指定实测力矩幅值判据，未收到人工确认时按原工位和任务策略取较大值。人工确认后，本次抓取的判读采用确认值。未给定时使用上述相对变化，不推断手腕六维接触力。夹爪摩擦、形变及视觉遮挡仍可能造成误判。逻辑仿真和现有 MuJoCo 适配器仅上报开度，单靠这项反馈无法验收持物。

### Rechecking a suspended grasp before a test lift

After a successful `probe_grasp`, a visual localization failure such as
`object_not_at_gripper` suspends the candidate and rejects the lift. The executor
keeps the original close receipt, target, offset and contact criteria. It never
reopens or recloses the jaws to repair this observation.

1. For a read-only review, call `check_holding` with the original arm. Omitting
   the target reuses the saved target, including its instance ID. Prefer the
   original calibrated camera.
2. A suspended trial needs two independent stationary observations. Both must
   satisfy the original contact checks and the active localization criteria
   with advancing frames and gripper timestamps. A new action on the grasping
   arm prevents recovery.
3. A successful review returns `candidate=true` and `held=null`. A planned
   `probe_lift` can perform the same review internally before its normal motion
   checks. Only measured co-motion during the lift can confirm this trial.

An initial close that never qualified, lost load, a fault or an unverifiable
old checkpoint cannot qualify through this pre-lift path. A completed lift
has its own observation procedure below. A genuine
`missing_grasp_baseline` still blocks the lift. `verify_grasp` only summarizes
existing evidence. It cannot refresh the measurements.

For older checkpoints, the executor checks the recorded trial result, original
action and subsequent evidence in this job. It requires a documented visual
loss without contrary contact evidence. Historical observations never count as
the two fresh samples.

Each hardware camera session has a `camera_stream_id`. After a restart, both
frame counters can reset together. To reproject a saved instance on the same
camera, the executor accepts that reset when the new stream has a distinct ID,
the frame is new and both color and depth device timestamps advance. This also
works for older checkpoints missing a stream ID. A new host timestamp alone
cannot establish freshness. The executor still needs two new observations
from the reopened camera to restore a suspended grasp candidate.

### Restoring holding evidence after a completed lift

This procedure applies to any object and arm with a matching trial. The
executor uses the original target instance, arm, gripper baseline, grasp
offset, calibrated camera and the completed close and lift receipts. A lift
receipt proves motion completion. The object may still have `held=null`.

When visual evidence is missing, re-entering the original `probe_lift` or
calling `check_holding` can restore it. For RGB-D cameras with device counters
or clocks on both streams, E takes three stationary observations after a lift
and three on a recheck. Other adapters keep their original one post-lift
observation and two on a recheck. Set `feedback_monitor.lift_observation_frames`
to a positive integer in a task or station to change the count. A recheck
always needs at least two new observations. Each must pass against the
pre-lift measurement and the new frames must agree with each other.
The archived frames serve only as references. Recovery does not open,
close or lift again. Lost load, a changed grasp, conflicting arm commands
or an unverifiable receipt cannot be resolved by replaying old images.

When the measured jaw opening is at or below the closed limit while feedback
still indicates load, E reports `ambiguous_grasp`. This reading clears the
holding evidence. For a completed lift it preserves the reference for a
fresh check. All new readings must pass. If the image is usable, the report
also includes the independent co-motion and rise errors.

A successful observation produces a new evidence ID. A pending placement
or alignment can then take its own current measurement and continue.
This also applies inside `pick_object` and `pick_and_place`. A standalone
`verify_grasp` remains a summary. When it lacks a positive result from
a job-bound feedback sample on a lifted target, local recovery can supply
fresh `check_holding` evidence for the same trial.

| Report field | Measurement |
|---|---|
| `contact_check` | Measured and requested openings, closed limit, measured torque, contact criterion and any contact error |
| `position_check` | Object location relative to the gripper and original grasp offset |
| `follow_check` | Distance between the observed object and its predicted point after the measured TCP motion |
| `stationary_check` | Motion of the object relative to the first frame in the stationary series, compensated for measured TCP motion |
| `repeatability` | Sample standard deviations for that series, plus the raw mask centers and the largest inter-frame tracking error |
| `holding_check` | Subsequent comparison against the confirmed post-lift observation |
| `rise_check` | Observed vertical displacement and its deviation from the requested lift |
| `review_limits` | Original and effective error tolerances for this completed lift |
| `grasp_assessment` | Visual support, contact state, frame IDs, worst observed errors and unresolved gaps |

#### Feature tracking and repeatability

E extracts local corners from the interior of the selected object mask and
uses measured camera depth to obtain their positions in the arm base frame.
Patches stay in the local checkpoint. Mutual appearance matches and preserved
distances between points determine correspondences independently of the
permitted error. At least four distributed inliers are needed to use features.
If the reference lacks depth, texture or reliable matches, E compares mask
medians and records the fallback. An old reference can therefore use a median
for the original lift and features between new observations.

The signed median displacement reports the typical offset of matched points.
The motion test uses the larger of its magnitude and the median individual
point error so opposing displacements cannot cancel out. The report keeps
the uncorrected mask-center error, inlier count and 90th percentile error.
`lateral_error_m` is the XY norm in the arm base. `vertical_residual_m` is
signed Z and `vertical_error_m` is its magnitude. The independent location
test still compares the observed mask center with the grasp offset.

For at least two comparable frames, E computes per-axis sample standard
deviations with denominator n − 1, combines X and Y in quadrature, and
reports Z separately. If any pair lacks features, the entire scatter estimate
uses mask medians. Small scatter can coexist with a systematic position error.
The estimate does not widen thresholds or average away a failed sample.

#### Changing the criteria for a fresh review

For new trials, `co_motion_tolerance_m` and `rise_tolerance_m` can be
set on `probe_lift`, then fall back to task and station `feedback_monitor`
settings, then to the original `tolerance_m`. The executor saves these
criteria at dispatch. A localization override does not change either one.

For a new `probe_grasp`, `pick_object` or `pick_and_place`, `width_tol_m`
sets the jaw opening tolerance for this trial. The closed boundary is the
requested jaw opening plus this tolerance. The station's controller receipt
and width stability checks keep their own settings. `contact_effort_nm`
sets a minimum measured torque magnitude in Nm. `effort_nm` sets drive torque.

Before lifting, a pending `check_holding` or `probe_lift` can also receive
an operator width edit for an existing candidate. It is bound to that close
and used for fresh contact readings. An empty or unverified original close
cannot become a candidate from a setting. Once the lift runs, its effective
width is recorded with the other original lift criteria.

For an unresolved completed lift, including a matched lift inside another
skill, request one or more review settings in a single reply. This example
shows the syntax only. Choose values from the calibrated workcell.

```text
width_tol_m=1mm contact_effort_nm=0.3Nm co_motion_tolerance_m=5mm rise_tolerance_m=4mm
```

Inspect the proposed values. Reply `confirm settings` to save without
observing or `confirm execute once` to save and recheck the lift only.
For a pending `probe_lift`, `recheck and continue` allows later steps on success.
The override belongs to the completed action ID in `review_criteria`.
It applies only to fresh measurements of that trial, including after restart.
It cannot alter the original `lift_criteria`, motion request, pre-lift
reference or receipt. A later trial starts with its own settings. A confirmed
contact criterion takes precedence over the trial and station interpretation defaults. If the original grasp
used an adaptive load change, adding a numeric minimum preserves that test.

New trials use `minimum_rise_m` with a default of the smaller of the rise
tolerance and half the requested travel. Legacy trials preserve their original minimum.
Changing the allowed height error does not change this minimum. The separate
stationary consistency check uses the smaller of the original grasp tolerance
and the effective co-motion tolerance. A change to co-motion cannot resolve
ambiguous contact, lost load, duplicate images or localization errors.

An older checkpoint without saved lift criteria must document the original
observation and a visual-only rejection. If an earlier executor invalidated a
trial with saved criteria after an ambiguous reading, E can reopen observations
when the recorded exposure, feedback timestamp and trial history match. A later
loss of contact disqualifies the trial. A `missing_grasp_baseline` message
alone cannot recover it. If the operator confirmed a localization setting before that lift,
the original observation records the effective value.

At a pending completed lift, `recheck and continue` resolves the original trial and
continues the task on success. `recheck only` leaves later steps pending.
E reuses a matching accepted decision when permitted. For an unresolved trial
whose fresh observations still disagree, E reports the
separate measurements and asks R for a read-only review when available.

#### Reporting a grasp while physical evidence is pending

For a matching unresolved close or lift, finish or discard any settings proposal,
then send `confirm holding`. E describes any conflict. Confirm that same observation
once in reply. The confirmation is bound to the task, trial, settings and assessment.
R can report `visual_grasp` with the latest image ID actually supplied for review.

Visual tracking takes priority when the jaw opening is ambiguous. A supported
series can produce a measured holding decision and resume the plan without another
confirmation, closure or lift. A scoped decision can also resolve holding while
preserving `physical_proof=false`. Later operations still require their own
measurements and checks. See [operator control](operator-control.md)
for the conditions, scopes and limits.

### Operator settings for a pending step

Enter a complete reply to the current question. Use spaces between assignments.
The examples below illustrate the command syntax. Choose values for the task
and the calibrated workcell.

For a new trial close, set `feedback_monitor.grasp_localization_tol_m` in the
workcell file to supply a default in metres. The task can provide the same field
for its own precision requirements. The explicit `probe_grasp.tolerance_m`
argument takes precedence over both. An existing grasp retains the original
trial value for diagnostics. Changing a running job uses the versioned replies
below and leaves the workcell file unchanged.

| Example | Scope |
|---|---|
| `execute once get_joints {"arm":"rear"}` | Request a read-only operation before the pending step. |
| `execute once probe_lift lift_m=10mm` | Propose a new lift distance for the pending step. It will run at most once after a conflicting value is confirmed. |
| `camera=left_wrist` | Select a configured camera on a compatible step. A change to a planned camera motion requires a new viewpoint plan. |
| `tolerance=5mm` or `tolerance_m=0.005` | Set the visual grasp location tolerance for a pending pre-lift `probe_lift` or `check_holding`, bound to the original arm, target and closure. |
| `co_motion_tolerance_m=5mm` | Set the motion error tolerance on a new trial or request a fresh review limit for a completed trial. |
| `rise_tolerance_m=4mm` | Set the allowed error in measured vertical travel. |
| `width_tol_m=1mm` | Set the closed boundary relative to the requested opening on a new grasp or fresh lift review. |
| `increase tolerance` | Request the original trial tolerance when it is larger than the current one. Otherwise specify the desired distance. |
| `threshold=0.65` | Set the unitless segmentation score for `segment` or `locate` to a value strictly between 0 and 1. |
| `speed_percent=15` | Set the commanded speed on a supported step as an integer percentage. |
| `effort_nm=0.7Nm` | Set the gripper torque command on a compatible tool. |
| `contact_effort_nm=0.3Nm` | Set the measured contact torque criterion. Confirmed trial criteria replace empirical defaults. Force in newtons cannot be substituted for torque. |
| `max_speed_rad_s=0.01rad/s` | Set the stationary joint speed criterion. Dispatch readiness has an independent limit. |
| `position_tol_m=1mm` | Set the task's TCP position feedback tolerance. This is separate from visual grasp localization. |

These examples also apply to the terminal. Use `discard changes` to withdraw
a proposal, or send a replacement. A named command that matches the current
step inherits omitted arguments. Supply the required arguments for a different
operation. A read-only detour keeps the pending step. A new action normally
leaves a replan pending so that its effects can be taken into account.

When a standalone check fails and the next scheduled operation covers it,
E can offer to omit that one step in the failure report. For example, if the
report names `verify_grasp` and the following `probe_lift`, reply
`confirm skip verify_grasp` or `确认跳过 verify_grasp`. This removes the
standalone summary and attempts the planned lift once. The dashboard also
shows both tool names in the confirmation dialog. If no option was shown,
`skip check` requests a review without dispatching an action.

The executor checks the original arm, target and trial when determining
whether the separate review is redundant. It keeps checks whose outputs
are needed later. The same mechanism can combine an unused joint limit
diagnostic with a read-only trajectory check covering the same joint
configuration. The confirmation applies only to the displayed question and
step pair. The journal records `omitted_checks` and retains the following
step's receipt path. No successful observation is inferred. Built-in
feedback, contact, motion and receipt checks still run.

For example, suppose the pending step uses 3 mm and the original trial uses
4 mm. A reply of `tolerance=5mm` presents the conflicting settings for review
and sends no motion. Reply `confirm settings` (`确认修改`) to save only, or
`confirm execute once` (`确认执行一次`) to save and attempt the step once.
After saving only, `execute once` (`执行一次`) runs the pending step separately.

The confirmed 5 mm applies to both visual distances, one measured using the
step's grasp offset and one using the original offset adjusted for rotation.
The saved trial remains unchanged. A measured error of 5.57 mm still exceeds
5 mm. The lift's co-motion and rise tests retain their original tolerances.
Contact, controller, collision and receipt checks still apply. The
`position_check` result records the measured errors and limits in metres.

Run `./run.sh python -B -m unittest tests.grasp.test_grasp_recovery tests.grasp.test_post_lift_recovery tests.resilience.test_recovery_review` for offline tests.

## 停稳取帧与保存

真机先通过 `wait_still` 检查相关臂的状态、关节速度及新鲜位姿。拍照请求要求驱动丢弃一组缓冲帧，再取一组 RGB-D。随后再次取得稳定反馈。任务的 `feedback_monitor` 覆盖工位中对应字段。PiPER 默认要求连续 3 组新反馈，最大年龄 0.3 秒，最大速度 0.02 rad/s，超时 10 秒。工位位置、角度和开度容差分别为 2 mm、1° 和 1 mm。若配置 `position_tol_m` 或 `rotation_tol_rad`，同步核对拍摄前后 TCP 的位置差、转角差。结果中的 `pose_delta` 保存实际差值。该流程是停稳前后取样，无法证明相机曝光和 CAN 位姿使用同一硬件时钟，也无法排除曝光前仍存在多组旧缓冲帧。

当相机装在同一执行臂上，物体点坐标按下式换算。

\[
{}^B p_O={}^B T_{\mathrm{TCP}}\;{}^{\mathrm{TCP}} T_C\;{}^C p_O
\]

观察臂与执行臂不同时，程序同时读取两臂，使用已标定的基座间变换。调用 `capture_keyframe(save=True)` 或 `capture(stable=True, save=True)` 可将当前帧写入 `runs/keyframes/<JOB_ID>/` 下的一个 NPZ 文件。自定义技能库时，目录位于该库的同级。保存内容包括 RGB、米制原始深度、可用的内外参、TCP 位姿和 `metadata_json`。元数据含前后姿态、可用的设备帧号、标定版本和关联动作。用 `numpy.load(path, allow_pickle=False)` 读取。

其他技能在本地处理图像，SAM3 搜索失败进入 R 重规划时默认附带失败帧 RGB，可设置 `constraints.allow_image_upload=false` 关闭。抓放的 `save_keyframes` 可选 `localize`、`approach`、`grasp`、`test_lift`、`after_place`。不会自动调用 `inspect_image` 或上传相机流。复测时分别比较同一相机的彩色和深度帧号。无帧号时，若 SDK 有对应流的设备时戳，则用它识别重复或倒退的帧。不同设备之间不直接比较时钟。

## 主动观察与恢复

`activate_observe` 先检查一次当前视角。未通过时，若已有粗略三维点，则在候选相机位姿中优先选择能把点投影到光轴附近的视角。缺测时按候选与当前相机位置的基线排序。`offsets_m` 指相机所属臂基座系中相对初始视角允许的平移，有三维目标时会重新对准目标。运动预检报告 `no_feasible_candidate` 时记录该索引并尝试下一候选。若已发令，中断恢复时保持原先选择。状态异常、未收到新关节反馈和未知回执均交给上层恢复。每次实际换位后重新测量并按原条件判断。

每个写入阶段在台账中有稳定路径和冻结的绝对目标。未发令便中断时，恢复后重采对应前置证据。已发令则保留用于比对的历史基线，依靠原动作回执恢复，不重复闭合或抬升。未知回执不能触发下一个动作。试夹、试提和放置分别在不同阶段重新签发证据。空夹、未跟随、旧反馈或目标随退爪离开均不能通过相应验收。

离线回归可运行 `/usr/bin/python3 -B -m unittest tests.grasp.test_manipulation`。测试通过程序化夹具模拟像素、力矩、空夹、夹持、延迟确认和失落，并以真实配置验证工位绑定。普通 `sim` 中的目标不会随夹爪运动，不能用它模拟完整搬运。测试没有连接硬件，也没有验证抓取精度、实时性或真机重复成功率。

## 可复现的离线演示

在项目根目录运行以下命令。演示使用 `ToolSession.run_task`、内存台账和随动合成夹具，不访问设备或网络。模拟器将目标投影为一个红色像素，并在预抓阶段把目标平移 4 mm 以验证二次定位。

```bash
./run.sh python examples/pick_place_offline.py
```

| 场景 | 动作数 | 采集帧数 | 试提次数 | 结果 |
|---|---:|---:|---:|---|
| 直接成功 | 9 | 11 | 1 | 放置验收通过 |
| 明确空夹，无其他候选 | 4 | 4 | 0 | 保留恢复状态，未搬运 |
| 首次空夹，有一个备用候选 | 13 | 16 | 1 | 重定位，换用备用抓点，放置验收通过 |

三个场景均省略 `open_width_m`、`width_m` 和 `contact_effort_nm`，都不请求模型。演示验证控制流程与判断逻辑，不能预测真实夹爪的夹持力、轨迹可达性或实物成功率。

另有测试将合成状态流接入 PiPER 的反馈确认和停稳拍照逻辑，未接入硬件、运动学预检或真实分割模型。在以 RGB 选择器定位目标、以坐标指定放置点的示例中，一次抓放使用 45 次工具调用。改用文字目标并以离线掩码替代分割推理，使用 56 次。首次空夹后重试一次分别使用 62 和 78 次。任务的 64 次默认工具预算可覆盖这两种一次成功的示例。重试、主动换位和额外步骤会增加用量，工具调用与访问 R 分开计数。

`pick_object` 和 `pick_and_place` 默认不重复开夹。若明确提供 `retry_candidates`，每项只能指定新的 `grasp_offset_m` 或 `rotation`。演示中的参数为 `"retry_candidates": [{"grasp_offset_m": [0.002, 0, 0]}]`。仅当唯一缺口是空闭合、有两次不同帧的观测、夹爪开度达到空闭合位置且两次实测力矩幅值均未高于张爪基线（如有显式判据，则均低于该值），才用下一个候选重新定位、张爪、对准和试夹。持物不明、开度受阻、反馈过期、疑似滑脱或试提失败均不能触发自动重开。放置使用实际抓取成功的偏置。重试仍计入任务已有的调用预算，演示显式设置了 `budget.calls=120`。
