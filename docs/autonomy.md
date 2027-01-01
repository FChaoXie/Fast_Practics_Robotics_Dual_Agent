# FPMA 自主执行与验证

## 从哪里开始

在项目根目录可直接跑下面的离线示例。它们不访问真机，也不请求在线模型。第一条使用可随夹爪运动的合成目标，第二条把合成设备接到 PiPER 工位配置，运行标定坐标变换、逐点逆解、反馈确认与放置验收。第三条演示一次调用现成任务。

```bash
./run.sh python -B examples/pick_place_offline.py
./run.sh python -B -m unittest -v tests.adapters.test_piper_closed_loop
./run.sh call run_recipe --platform sim --args '{"task":"check_part_depth"}'
```

使用同一套 CLI 运行真机任务。下面两条是**现场使用示例**。第一条读取机械臂状态。第二条让 R 规划，可能使真机移动并产生模型费用。请将描述中的目标、目标位置和容差替换为与现场一致的条件。工位名 `piper` 使用双臂，`piper_left` 只使用左臂。

```bash
./run.sh run --platform piper --task joint_observation --planner local
./run.sh run --platform piper --goal 'Use the left arm to place the red block at the center of the blue marker. Release it, withdraw the gripper, and measure again.'
```

上面的自然语言没有指定夹爪开度和力矩阈值，R 需要根据场景和可用测量提供目标选择方式、接近高度、试提高度、抓点和验收容差。物体可见表面中位点与合适的两指抓点可能有偏差。核对 `grasp_offset_m`、末端朝向和合适的任务容差，见[抓放示例](manipulation.md)。未进行真机操作或精度验收。

## R、E 和 C 各自做什么

1. R 读取当前设备、工具签名、说明、依赖、版本和读写属性，给出总计划、步骤及可用的试探。未给出验收条件时，R 提供适用的 `verification`，缺少本地实现时可选 `{"id":"model"}`。有本地步骤的任务可先由 E 运行，在缺少验收规则时补问 R。R 不能改写用户给出的规则。
2. E 依次执行，按需要在本地拍照、定位和修正。三维点与位姿只取自有来源的观测。用 `--max-rounds` 或 `budget.rounds` 限制主规划轮，用 `--max-model-requests` 限制模型访问总次数。修复不消耗主轮，实际模型访问和工具调用仍计数。未明确设置本地工具预算时，抓放任务将 `budget.calls` 从 64 扩到 128，便于空夹复测和换点重抓。
3. E 检查测量误差、目标是否持有、放置后是否稳定等。`grasp_candidate` 表示试夹有依据，`grasp` 要求持物证据，`placed`、`aligned` 要求相应的现场观测。复核轮只接受基于观测的 `assessment`。未通过时，后续规划轮再提出修正步骤。R 的文字声明、`remember` 赋值和提交命令本身不能作为 R 生成的完成判据。
4. 视觉、几何和工具故障各有独立修复额度，每个故障本地和 R 合计最多 5 次。修复无效或需要人确认时，任务保留在数据库等待建议。`/retry` 用于复测，`/extend` 追加用尽的预算。只有显式取消才标记 `CANCELLED`。暂停、锁停、未决回执各自保留状态。进程故障或掉电后用 `resume` 续行，不能保证设备故障自动修好。
5. 成功或显式取消时，C 自动生成复盘、提交摘要、验证可回放的候选并记录版本。自动复盘独立记录用量，显式设置模型总上限后只能使用剩余额度。`./run.sh critic JOB_ID` 用于查询。候选不会自动替换正在使用的真机技能。详见[复盘和版本管理](critic.md)。

`--planner local` 不调用 R，缺少必要规则或证据时保留问题。在线 CLI 默认 `auto`。`resume` 会继承已记录的模式。`run_task()`、`--once` 和 `wait=False` 是非阻塞接口。常驻入口是 `run`、`resume`、`ToolSession.run()` 和 `follow()`。详见[恢复说明](recovery.md)。

## 内存条任务的大纲示例

下面展示 R 首轮回复中的规划字段。大纲描述全程，`steps` 只列本轮能执行的部分。示例没有定义插入验收器，不能当作已验证的真机装配任务直接使用。

```json
{
  "estimated_rounds": 12,
  "completion_criteria": [
    "The module is in the designated slot with its notch aligned to the key.",
    "Both ends reach the required depth relative to the seating reference.",
    "Both latches are locked.",
    "The module stays seated after the gripper opens and withdraws."
  ],
  "verification": {"id": "model"},
  "outline": [
    "Use get_workcell and get_robot_state to check available arms, cameras, joints and jaw openings.",
    "Use capture_multi to collect initial views and check timestamps and calibration.",
    "Use segment and find_object to localize the module and determine a grasp approach.",
    "Use check_motion and pick_object for a new grasp, or continue with the accepted grasp.",
    "After a checked transport lift, use segment and probe_view as needed to locate the specified slot, key and latches.",
    "Use placement_pose with the measured grasp and slot frames, then check_motion to preview the approach.",
    "Use move_l to approach the slot and align_objects to correct and remeasure position and orientation.",
    "Use capture_keyframe to check the notch and slot orientation. Request assistance if controlled insertion or feedback is unavailable.",
    "Use measure_end_levels to check both ends, then capture_multi and segment to check the depth reference and latches.",
    "After seating, use place_object with release_evidence to open in place, move_l to withdraw and capture_keyframe to verify seating and locks."
  ],
  "steps": [
    {"tool": "get_workcell", "as": "cell"},
    {"tool": "get_robot_state", "as": "state"},
    {"tool": "capture_multi", "as": "views"},
    {"tool": "replan"}
  ]
}
```

每轮提示都会说明大纲仅供参考，进展顺利时可以沿用，现场与计划不符时须依据实测调整。E 持续提供 `history.reference_outline`、上一版大纲、已完成和剩余步骤、观测与回执。首份可执行计划每项至少引用一个已注册的工具或技能，并给出用途。检查能发现纯工具名、纯泛化步骤和缺少估计，无法证明文字描述完整覆盖目标。格式错误不会派发该批动作，持续模式可在额度内请求修正。纯澄清、本地计划的局部修复和单独补交验收条件不必重写首轮计划。命令行与 Python 的 `ModelPlanner` 默认执行相同检查。仅在兼容旧版仅返回步骤的响应函数时，可显式指定 `require_plan=False`。

预计轮数按主规划轮计算，包含当前主轮。第 2 个主轮最多变动首估的 20%，向上取整且至少一轮，越界的修订会忽略，执行步骤保留。第 3 个主轮起已有估计锁定。第一份回复格式错误时，后续仍要补齐首次有效估计。修复、只读验收和未决动作诊断不改变已有预估，也不推进主轮。每轮的 `history.progress.round` 和 `model_requests` 分别表示当前主轮与累计前台模型访问数。

Pacing uses the smaller remaining allowance for main rounds and model requests after the current reservation. Fewer than ten remaining opportunities or reaching the estimate triggers `strict`. The estimate does not cap the task. 未指定两个上限时初始前台额度为 3，每次实际访问模型修复可按需补 1 个名额，全任务最多额外补 15 个。明确设置模型访问上限后不自动补额。详见[预算与日志](recovery.md#预算与日志)。

### 五档进度提醒

The remaining percentage uses the limiting resource after reservation. With a cap of 30, round 21 leaves 9, or 30%. The table gives the base pace. Under strict pressure the pace changes to `unblock` or `finish`. If both limits are absent, the estimate provides a reference when available. Verification and dispatch conditions still apply.

| 剩余比例 | `pace` | E 对 R 的要求 |
|---|---|---|
| ≥80% | `plan` | 按计划开展工作，明确可观测结果 |
| ≥50% 且 <80% | `reuse` | 优先复用尚有效的观测 |
| ≥30% 且 <50% | `act` | 减少重复计算，推进有约束的实际操作 |
| ≥10% 且 <30% | `unblock` | 说明未完成条件和阻塞原因，优先解除关键阻塞 |
| <10% | `finish` | 保留关键步骤和验收，必要时提出具体协助请求 |

`batch_completed` 和 `batch_size` 表示当前批次进度，`actions_confirmed` 记录已确认的运动及夹爪指令数。`observed_effects` 汇总当前仍有台账证据的试夹、持物、对齐和放置结果。`pending_criteria` 列出待核实的目标，`blocker` 给出最近的错误。新观测会使先前的模型判断需要重新核对。预算百分比不能代表物理任务完成度。只读验收轮不请求新计划或动作，不因轮数紧张降低证据要求。

### 尺寸未知时如何继续

任务可以只描述目标。R 优先采集、分割和测量，缺参数时可省略整个 `geometry`，也可以只补有依据的参考量，注明 `source="model"`。工具分别返回 `geometry.hints`、`geometry.unknown`、`geometry.observed`。模型提供的尺寸不能替代实测。多视角输入需要有效外参和时间对应关系，确定静止时才可用 `static_scene=true`。只有单帧时可先用选择器形式测位移或两区高度。

- `measure_assembly(views=...)` 可省略 `part`，返回表面中心 `pick_xyz_m`、`fixture_xyz_m` 和 `delta_m`，仍须确定方向和实际抓点。兼容 `part="ram"`，支持每机位 `pick` 和 `fixture` 二值掩码，可提示 `ram_height_m`、`board_height_m`。核实目标后用 `$seg.selected_mask` 引用选中的二维掩码。重拍可能改变编号，需重新核对[对应目标与帧](learned_vision.md#跟踪目标与重新拍摄)。无掩码时根据占主要区域的水平支承面及两个可分离高度层返回候选，不能仅凭高低区分指定槽和相邻槽。
- 通用 `measure_end_levels` 支持传 `axis_xy` 指定长轴方向。兼容入口 `check_ram_edges` 可接收每机位的内存条掩码，`fixture_xy`、`ram_length_m`、`slot_width_m` 均可省略。缺省沿参考系 X 轴按可见范围取样，遮挡或偏转可能使该范围与实际端点不同。返回 `measured_only` 只表示取得两端样本。

### E 如何判断成功

先检查本任务是否还有未决动作、步骤是否执行完毕，再核对验收条件。`COMPLETED` 表示一条动作已获确认，`SUCCEEDED` 才表示任务验收通过。E 和 R 有以下分工。

1. **保持原目标。** 任务文件或命令行指定的 `verification` 优先，R 无法改写。若需要逐项复核，可另给 `completion_criteria` 字符串数组。没有预填时，R 可在首份计划提出条件，后续修订不能删改。复核列表第 0 项始终是原始自然语言目标，其余逐条列出，独立于可改动的大纲。
2. **E 先执行本地规则。** 已有规则中的任何失败都不可由 R 推翻，包括嵌套 `all` 中的已知子项。用户明确给出的本地规则决定验收范围，过宽的人工规则仍可能导致误判。简单读数可直接按有实测来源的模型规则判定。对于复合物理目标，R 提出的 `measured` 等弱规则即使通过，也要复核原始目标。
3. **本地缺少规则或对应验收器时请 R 推理。** `verification.id="model"` 也可显式选择这一方式。E 把原始目标、条件、事实、回执和可引用来源送给 R。每次只读复核占一次模型请求，共用前台预算，不能派发动作。若计划以 `replan` 结尾，R 已在该轮根据最新观测交付完整评估，则无需再请求。遇到明确的操作目标没有已确认操作、转移目标没有运动或根本没有可引用证据时，先报告缺口，避免浪费一次复核请求。不会为凑动作数而生成动作。
4. **E 校验 R 的引用。** 每个条件都需要 `satisfied=true`、非空理由和真实引用，且总判定为 `success=true`。引用须来自本任务、匹配当前标定，且观测后同一台账下工位没有新的设备写入。可用来源列在 `history.completion.evidence`。未发送给 R 的图像、帧号、几何先验、`remember`、计划位姿、指令回执和工具自报文字均不能独立作为物理结果。只测两端等高或仅有夹爪读数不能证明装配。E 会在模型返回后复查取消、暂停以及回执状态。
5. **证据不足继续恢复。** 模型否决或缺少引用会记录 `failure`、`pending_criteria` 和 `verification` 事件。持续模式可以补测、重新规划或等待人工。离线模式不访问模型，不能自行验收时保留任务。用 `./run.sh events JOB` 查看模型提出的条件、引用及未通过原因。

例如，任务为“核实夹爪开度是否达到 20 mm”，有一条附加条件“实测开度为 20 mm”。若 `get_gripper_feedback` 已返回 `feedback.width_m=0.020`，R 可按以下格式复核。这样的明确数值条件一般可直接用 `near` 在 E 本地检查。

```json
{
  "assessment": {
    "success": true,
    "checks": [
      {"criterion": 0, "satisfied": true, "evidence": ["$feedback.width_m"], "reason": "实测开度 0.020 m，达到原目标。"},
      {"criterion": 1, "satisfied": true, "evidence": ["$feedback.width_m"], "reason": "换算为 20 mm，与指定值相符。"}
    ]
  }
}
```

动作意图识别使用中英文常见操作词和分句，不能覆盖任意自然语言。引用有效也不能保证模型对物体身份、遮挡或锁紧状态的解释一定正确。建议在有可测阈值时提供明确规则，必要时用 `ToolSession(verifiers=...)` 注册工位已有的验收方法。这里没有为某一种零件新增专用验收器。

## 运动、视觉与试探

- 双臂 PiPER 发令前会复核操作臂和另一臂的反馈。几何预演通过仅表明找到候选，控制器仍可能未就绪。遇到 `controller_not_reached` 时先只读等待，按[控制器恢复规则](recovery.md#先复测再问模型最后请人处理)核对回执。两种 PiPER 工位采用 `speed_percent=30` 和 `effort_nm=1.0`，后者等于 `grip_effort_mNm=1000`。这个数字是命令值，不能当作已测到的力矩或夹持成立的依据。
- 关节范围来自 SDK，直线运动按路径逐点求逆解。相邻步长、速度、加速度上限由工位 `motion_checks.trajectory` 或任务 `constraints.trajectory` 给出。没有时间序列不能据速度百分比推断实际关节速度。未配置连续性上限会报告实测或预演统计，不自行设置超限阈值。
- `plan_nearby` 只计算。`move_l` 可携带 `nearby` 明确允许的平移和旋转范围，E 先尝试原目标再搜索，保留所选目标供后续核实。抓放技能只把邻域传给允许调整的接近阶段。最终接触点和验收目标不会随预演漂移。默认不改变目标。双臂 PiPER 的每个可行候选还要通过[臂间胶囊检测](inter_arm.md)。环境不参与检查。
- `feedback_monitor` 的默认值为 3 组新鲜反馈、最大年龄 0.3 秒、最大速度 0.02 rad/s、关节误差 0.5°、TCP 位置和角度误差 2 mm 与 1°、开度误差 1 mm、每次观察最多 10 秒。可在工位或任务的同名字段中覆盖。核实与动作有关的指标，详见[运动反馈](motion_feedback.md)。
- `IN_FLIGHT` 只说明调用已返回。嵌套技能也等原动作核实，超时后保留原编号。相对动作沿用首次实际发出的绝对目标。同一路径下的指令参数、设备或标定变更会转入恢复。R 需要真正再次执行同参数动作时，应以新的 `step_id` 标明新步骤。`PENDING`、`UNKNOWN` 或锁停时，模型无权代签回执、复位或解锁。
- 腕机、显式关键帧及同一任务中动作完成后的固定相机在拍摄前后采集停稳位姿，丢弃一次缓冲读取后抓取图像。`capture_keyframe(save=True)` 或选择 `save_keyframes` 阶段才保存 RGB-D 关键帧。图像与位姿同存于本地 NPZ。[SAM3 分割复盘](learned_vision.md#分割复盘)独立保存本地 RGB 与掩码。没有硬件同步信号，不能证明曝光时刻绝对对齐。PiPER 默认允许任务附图，SAM3 失败进入 R 重规划时自动附带该帧 RGB。显式 `inspect_image` 仍可使用，任务可用 `constraints.allow_image_upload=false` 禁用两种附图。监控流不参与。

### 如何区分漏检和重复定位

没有任何目标掩码时，执行端使用独立的 [搜索失败计数](learned_vision.md#连续漏检如何换工具)。同一相机下，同一物体在不同轮次或不同帧改写描述后仍可通过步骤顶层的 `target_id` 关联。未指定时按已知别名或描述关联。执行端会记录 `search_recovery`，工具不足时用 `tool_request` 告诉 R 已试过什么、失败原因和可用的扩展工具。R 可以组合技能、创建只读工具或说明仍需哪种能力。仅收到请求不代表已创建工具，查看后续 `tool` 事件确认。

### R reply contract

E chooses the request mode. Every R response includes a top-level JSON array named `probes`.
The same rule applies to custom planners. Local task files, direct operator commands and critic C
have separate interfaces. An invalid reply consumes its request quota and cannot replace the plan.

| Request | Required response |
| --- | --- |
| Action plan, continuation or motion repair | Include an eligible candidate or a unique `step_ref` to a physical action in this batch. |
| Stalled observation | Answer `history.viewpoint_request` with a distinct `probe_view` for the requested target and feature. Alternatively cite current measured fields in `evidence_ready` and reference the next action. |
| No legal action | Send `probes: []` with a `blocker` containing a reason, missing inputs or rejected options, kind, scope and whether human input is required. Include a specific question when requesting a decision. |
| Observation-only task, image summary, diagnosis, settings interpretation, final or post-task review | Explicitly include `probes: []`. A review cannot substitute or authorize an active motion. |

A fragment for an already planned action uses `"probes": [{"step_ref": "adjust"}]`.
The referenced step has `"step_id": "adjust"`. Only the original step executes, with its own prerequisites.
For an independent view proposal, R can supply the following fragment after producing a current
optical goal and a boolean preview. Its references are illustrative.

```json
{
  "probes": [{
    "candidate_id": "view-b",
    "tool": "probe_view",
    "target_id": "fixture",
    "feature": "edge",
    "args": {"camera": "$sensor", "T_base_camera": "$optical_goal"},
    "when_true": "$preview.reachable",
    "expected_gain": "Expose the hidden end of the edge.",
    "verify": "Locate both endpoints in the next exposure."
  }]
}
```

A phase can name a target, instance, feature, required measurement fields and an `evidence` map from
each field to its live reference. A `phase_contract` with `action_scope` set to `non_contact` requires
positive measured `clearance_m` for manipulation motion. Inter-arm collision checks alone cannot
supply this field. If the operator requires stopping after alignment, E reports available residuals,
marks missing values unknown and waits. A later need for contact assistance can be listed in
`deferred_blockers` with scope `future`. Task-wide capability requirements remain in force.

E distinguishes a completed movement from evidence gained on the new exposure. Compare
`probe_selected`, `probe_feedback` and the original action receipt. A recovery question enters
local, model and human arbitration. Each correction consumes the applicable budget. Stop, pause,
pending receipts and the operator's current instructions retain priority throughout recovery.

### When E stops measuring and acts

R should schedule the shortest batch for the current operation. For instance, a checked grasp or transport lift can proceed before the slot key and latch locations are known. Alignment and insertion still require their own geometry, capabilities and feedback.

- **Current evidence is sufficient.** A planned action may use `when_true="$reading.quality.ok"` and list measurement fields in `required_features`. The preceding `inspect`, `inspect_region`, `find_object`, `probe_view` or `activate_observe` must use explicit criteria. Match `target_id`, `feature` and `scene` to the action. Give the action a unique `step_id`. E can skip redundant intervening reads marked `optional_for` with that ID. A preview of a different feature or target also needs an independent, unconditional acquisition under another name after the action. E records `phase_advanced` and checks the action again at dispatch. Skipped reads produce no facts.
- **Two observations yield no progress.** E tracks each target, instance, scene and requested feature across methods and replans until the workcell changes. A newly measured axis, another useful view or the first passing quality check counts as progress. Renaming a variable or repeating a measurement with slightly different pixels does not. Complementary measurements, required checks, queued image reviews and already planned actions retain their order.
- **A probe is authorized.** E uses the step, plan or task `probes` list in that order. An explicit scope may narrow the candidate set. A malformed reply cannot withdraw an earlier plan or dispatch its probes. E prefers the smallest eligible XY correction with a positive `max_translation_m`, then an observer or operator wrist view. If a target is occluded or missing, only a `probe_view` with the matching `target_id` and a known independent wrist pose can reacquire it. E checks the real moving arm, device restrictions, outstanding receipts and motion protections. A failed quality gate must pass again after the view changes.
- **A new trial is appropriate.** R can plan `probe_grasp` or `probe_lift` directly as soon as their prerequisites are met. E can also select them from authorized candidates. A test lift needs a live candidate on the same arm and target. A completed closure or lift cannot be replayed to resolve uncertainty. A verified opening permits a new trial, even for the same object. See [operator controls](operator-control.md#one-decision-per-grasp).
- **No candidate fits.** E sends a targeted `history.viewpoint_request` with missing evidence and rejection reasons. R can propose a new view. E rechecks eligibility before dispatch. Read-only recovery never initiates motion. Missing geometry cannot authorize contact.

#### Example of a current-stage decision

This excerpt uses the synthetic red sample already at the open fingers in the offline grasp fixture. Its single-pixel image and example tolerances are specific to that fixture.

```json
[
  {"tool": "find_object", "as": "reading", "target_id": "part",
   "args": {"camera": "fixed", "arm": "left", "target": {"lower": [200,0,0], "upper": [255,50,50]},
            "criteria": {"min_valid_pixels": 1}}},
  {"tool": "measure", "as": "extra", "target_id": "part", "optional_for": "trial",
   "args": {"camera": "fixed", "selector": {"lower": [200,0,0], "upper": [255,50,50]}}},
  {"tool": "probe_grasp", "step_id": "trial", "target_id": "part",
   "when_true": "$reading.quality.ok", "required_features": ["point_base_m"],
   "args": {"camera": "fixed", "arm": "left", "target": {"lower": [200,0,0], "upper": [255,50,50]},
            "tolerance_m": 0.01}}
]
```

When the measured position is present and the quality check passes, E records `phase_advanced` and goes straight to the planned trial. The trial still verifies the target at the fingers. Failure to obtain a valid candidate prevents a lift. A release restriction such as `Do not release the gripper until after insertion.` allows this initial trial and protects the subsequent grasp.

## 一个可执行的本地试探示例

下面是合成工位的计划。`sim` 中腕机光学系与 TCP 重合，单位矩阵用于测试调度，不是现场观察位。两次预演结果相同时 E 插入换视，使用新的帧验收。在 PiPER 上观察位必须从该臂基座和实际腕机安装关系求出。

```bash
./run.sh python -B - <<'PYTHON'
from contextlib import closing
import numpy as np
from harness import Journal, ToolSession, Workcell, read_cell
pose = np.eye(4).tolist()
calc = {"tool": "preview_motion", "args": {"start": pose, "end": pose, "samples": 2}}
probe = {"tool": "probe_view", "args": {"camera": "left_wrist", "T_base_camera": pose}}
task = {"goal": "换视后获得目标测量", "steps": [calc, calc, {"tool": "replan"}],
        "probes": [probe], "verification": {"id": "measured", "value": "$last_probe"}}
with Workcell(*read_cell("sim")) as cell, closing(Journal(":memory:")) as log:
    result = ToolSession(cell, journal=log).run(task, advisor=None, wait=False)
    print(result.status, len(result.actions), log.load(result.job_id).get("requests", 0))
PYTHON
```

预期输出 `SUCCEEDED 1 0`，分别为验收状态、动作数和模型请求数。

## 七个可直接调用的任务和四级工具扩展

R 可以调用 `list_tasks`、`describe_task` 查询，并用一个 `run_recipe(task=...)` 在当前任务内执行及验收。已有七项是 `inspect`、`measure`、`preview`、`check_part_depth`、`check_fixture_depth`、`compare_regions` 和 `joint_observation`。它们都是观测类任务。新抓放、换视与对齐技能可独立调用，见[全目录](tools.md)。

| 级别 | 入口 | 用途 |
|---|---|---|
| 1 | `search_tools`、`describe_tool`、`run_recipe` | 复用已有工具、技能和任务 |
| 2 | `create_skill` | 用已有能力组成可恢复的分支与步骤 |
| 3 | `create_tool(expression=...)` | 本地可检查的表达式或数值代码子集 |
| 4 | `package_call`、`create_tool(packages=...)` | 本次就解析包、调用函数和返回结果，后者还注册锁定版本的临时工具 |

同一任务中，结构相同的声明式定义可复用旧实现和别名。不同算法是否等效仍需 R 对照说明判断。`package_call` 示例输入如下。

```json
{"packages":["idna==3.10"],"entrypoint":"idna:decode","args":["xn--bcher-kva.de"]}
```

本地 wheel 目录默认为 `.vendor/wheels`。在线模式缺包时通过 pip 从 PyPI 获取二进制 wheel，解析依赖、记录 SHA-256，在临时目录安装，再由 Linux 子进程调用。可用 `packages.wheelhouse`、`packages.offline` 配置来源。仅接受可序列化的输入和输出，不接收任意下载地址、源代码构建或设备对象。运行环境需支持 Landlock 和 libseccomp，包进程不持有模型密钥和运动端口。隔离不能替代第三方包来源审查。缺失依赖、版本冲突或子进程异常会报告给恢复流程。

当在线 R 在计划里请求一个包时，E 自动将结果带入下一次规划的 `history.facts`。正常继续规划时计一个主轮，R 无需重复下发调用。自动复盘开销见[任务预算](recovery.md#预算与日志)。
