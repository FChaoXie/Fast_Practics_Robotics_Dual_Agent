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
    "工件位于指定插槽，缺口朝向正确",
    "相对就位参照，两端均达到所需深度",
    "两侧卡扣都已锁定",
    "夹爪已释放，机械臂撤离后工件仍稳定"
  ],
  "verification": {"id": "model"},
  "outline": [
    "使用 get_workcell 和 get_robot_state 核对可用双臂、相机、关节及夹爪开度。",
    "使用 capture_multi 采集多路图像，核对时间和标定信息。",
    "使用 segment 逐机位区分内存条、指定槽和卡扣，必要时用 probe_view 换视角辨认缺口。",
    "使用 measure_assembly 融合实例点云，取得抓取和插槽候选位置，用 point_cloud 复核方向。",
    "使用 check_motion 检查抓取路径，使用 pick_object 试夹、试提并核实物体随夹爪移动。",
    "抓稳后用 placement_pose 按实测抓取关系和插槽坐标系生成接近位姿和目标 TCP，使用 check_motion 预演。",
    "使用 move_l 移到槽上方，使用 align_objects 根据可见方向特征修正位置和姿态，复测两种残差。",
    "使用 capture_keyframe 核对缺口和槽方向。仅在有适用插入控制与反馈的工位执行插入，缺少能力时交给恢复流程。",
    "使用 measure_end_levels 测两端高度，使用 capture_multi 和 segment 核验深度参照与两个卡扣状态。",
    "确认可释放后用 set_gripper_width 松开，用 move_l 撤离，再用 capture_keyframe 复核指定槽、就位深度和锁扣。"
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

督促优先按主轮上限计算，未指定时参考原模型请求上限，均无限制时参考预估轮数。含当前主轮剩余 10 轮以内为 `strict`，此前为 `normal`。未指定两个上限时初始前台额度为 3，每次实际访问模型修复可按需补 1 个名额，全任务最多额外补 15 个。明确设置模型访问上限后不自动补额。详见[预算与日志](recovery.md#预算与日志)。

### 五档进度提醒

`history.progress.remaining_percent` 按含当前主轮的剩余轮数除以用于督促的总轮数计算。没有已知总轮数时不显示百分比。分档使用未舍入的比例，`severity` 按最后十轮独立判断。默认三轮都是 `strict`，百分比依次约为 100%、66.67% 和 33.33%。用 30 轮时，第 21 轮剩余 10 轮，约为 33.33%，此时是 `strict` 和 `act`。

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

### 两次定位后如何推进

- R 可以直接给出试探步骤。已经具备执行条件时无需等待两轮。E 也会从步骤、当前计划或任务的 `probes` 中选择未尝试的合格候选。已有明确的下一条动作、停止或质量检查时先执行原步骤。
- `find_object`、`locate`、`measure`、`measure_assembly`、`measure_end_levels`、`estimate_obb`、`fit_plane` 等计入定位。单纯拍照、分割和构建点云不计。跨方法、跨机位估计同一物体时，要在每个步骤和候选的顶层给相同 `target_id`，例如 `{"tool":"estimate_obb","target_id":"part_A","args":{"cloud":"$points"}}`。没有标识时按选择器和设备等信息关联。当前只跟踪最近一个目标，目标、场景或工位动作变化后重新累计。
- 只有同一目标、同一目的、同一方法和相同输入版本的估计才累计重复次数。两次重复且已有粗定位时，才考虑计划中的受限试探。点云统计、包围盒估计、直线拟合分别提供不同证据，可以依次完成。显式说明缺失证据的 `evidence_needed` 优先。只读组合技能和 `run_recipe` 汇总内部估计，外层测量和其内部实现不重复计数。写入型技能遵循自身回执和闭环逻辑。预演与运动学计算保留连续两次结果相同或连续失败时的判定。
- 换视、近距观察使用 `probe_view` 和腕机观察位。自动 `probe_alignment` 限于平面纠偏并要求正的 `max_translation_m`。角度纠偏还须满足[方向特征与限幅要求](manipulation.md)。`probe_grasp` 在现有 TCP 处试夹，`probe_lift` 需要同臂同目标的有效试夹基线。质量检查未过只允许合格换视并按原条件复测。目标完全未知先补证，回执未知先对账，插入方向未知不能尝试下压。`probe_sim` 和 `probe_contact` 只可显式规划。
- 若没有可用候选，E 在 `history.probe_guidance` 中说明原因。模型操作计划对已粗定位的同一目标第三次重复估计前，E 会请求 R 变更策略。若确有具体缺失证据，可在该步骤顶层写非空的 `evidence_needed` 说明原因。纯观测任务保留按需重复测量的能力。无法推进时进入恢复，系统不自行编造运动坐标。
- PiPER 的夹爪开度、力矩变化和视觉定位共同建立试夹基线。只有随后试提观察到目标随 TCP 共移，才确认持物。`held=False` 表示空夹，`held=null` 表示证据不足。详见[试夹与试提](manipulation.md)。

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
