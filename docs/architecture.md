# 架构与扩展方法

## Project layout

The public CLI and worker entry points stay in `harness/`. Internal imports use the domain packages below. The old flat import paths refer to the same module objects for compatibility with existing scripts. Tests mirror these domains under `tests/`. The operator tests live in `tests/operator_controls/` to avoid shadowing the Python standard library.

| Package | Responsibility |
|---|---|
| `runtime` | Workcells, invocation trees, the journal, fact dependencies and per-arm decisions |
| `planner` | R, planning context, human advice, progress and exploration |
| `operator` | Command parsing, proposals, scoped parameters, budgets and optional check omissions |
| `resilience` | Supervisor, incident recovery and read-only model review |
| `grasp` | Contact and visual assessment, trial restoration and manipulation |
| `motion` | Kinematics, controller feedback, trajectory and collision checks |
| `perception` | Views, geometry and keyframes, with `models` and `segmentation` subpackages |
| `registry`, `skills` | Tool contracts, extension runtime, portable skills and aliases |
| `validation` | Process requirements, observation lineage and outcome verification |
| `monitoring`, `web` | Dashboard, camera previews and browser assets |
| `analysis` | Diagnostics, reports and Critic candidates |
| `adapters` | Synthetic, MuJoCo and hardware backends |

See [operator control](operator-control.md) for parameter precedence and grasp recovery.
Run the offline suite from the project root with `./run.sh python -B -m unittest discover -s tests -t .`.

## 从任务到结果

```mermaid
flowchart TD
    A["任务目标与验收"] --> R["R 规划与修订"]
    S["工具与技能规格"] --> R
    S --> E["E 执行步骤"]
    R --> E
    B["工位资源与标定"] --> E
    E --> D["仿真、回放或真机"]
    D --> V["独立验收"]
    V -->|缺少验收器| Q["R 按原目标逐项引用观测"]
    Q -->|E 核验覆盖与来源| V
    V -->|证据不足| H["补观测或等待回复"]
    H -->|修订| R
    V -->|验收完成| F["任务结果"]
    E --> J["事件与动作台账"]
    J --> C["C 离线分析"]
    C --> P["候选与独立评测"]
    P -->|显式发布| S
```

| 模块 | 职责 |
|---|---|
| `harness/runtime/cell.py` | 读取工位清单、匹配角色、计算静态与动态坐标变换、装配后端 |
| `harness/registry/tool_contracts.py`、`harness/registry/catalog.py` | 存放版本化规格、效果索引、组合步骤和参数引用。设备对象由会话提供 |
| `harness/registry/tools.py` | 注册单个工具和组合技能，绑定通用设备接口 |
| `harness/planner/planning.py` | 本地规划、模型请求和修订。首轮大纲与每次修订单独记录 |
| `harness/runtime/session.py` | 推进步骤，保存已确认事实、失败信息、输入来源、待答问题和验收结果 |
| `harness/runtime/execution.py` | 执行顶层及嵌套调用，记录版本、耗时、设备写入和技能结果 |
| `harness/runtime/journal.py` | SQLite 持久化，提交前落盘、回执、对账、操作建议和控制信号 |
| `harness/validation/completion.py`、`harness/planner/progress.py` | 固定原目标和完成条件，核验 R 逐项判断的观测来源，按模型预算与现场进度督促 |
| `harness/validation/verification.py` | 按原任务或 R 补充的验收条件评估独立反馈，可注册新的验收器 |
| `harness/resilience/recovery.py`、`harness/runtime/observations.py` | 换相机、替代测量、续行、重采及相同计划前缀复用 |
| `harness/motion/action_feedback.py`、`harness/motion/feedback_monitor.py`、`harness/motion/motion_planner.py` | 动作前在本地检查，发令后核对目标和状态 |
| `harness/perception/keyframes.py`、`harness/perception/active_view.py`、`harness/grasp/manipulation.py`、`harness/motion/alignment.py`、`harness/planner/exploration.py` | 停稳取图、近距离复测、换视、试夹、试提、抓放和试探调度 |
| `harness/planner/recipes.py`、`harness/runtime/expressions.py`、`harness/registry/extensions.py` | 内置任务、声明式计算和独立 Python 包调用 |
| `harness/analysis/critic.py`、`harness/review.py`、`harness/analysis/review_candidates.py` | 终态自动复盘、离线验证、版本发布和回退 |

## 执行与验收约定

### 选择能力

[目录](tools.md)按功能分成 11 类，兼容名称只列一次。任务、配方与技能均可跨类调用。选择入口时先看 `effect`、`canonical`、`bound` 和 `missing`，再检查签名、单位、参考系与副作用。设备写入、文件保存、图片入队、网络、子进程、变量和注册表变更分别记录。组合技能继承依赖的写入与副作用。自动重试和依赖重算会排除不可重复的操作。停止指令独立于普通运动和测量质量条件。

```bash
./run.sh catalog --platform piper --category manipulation
./run.sh catalog --platform mujoco_dual --compare-with piper --category viewpoint
```

R 每轮收到全部名称的简表，按需用 `describe_tool(name)` 读取完整契约，用 `search_tools(category="vision")` 找候选。脚本可用 `session.search(category="geometry", resolve=True)`。扩展默认归入 `extensions`，也可在定义中指定已有类别。注册同名 Python 函数时必须显式选择 `replace=True`。向注册表添加内置名称后同步更新 `harness/registry/tool_contracts.py`，重新生成目录并运行分类测试。

| 意图 | 建议入口 | 执行边界 |
| --- | --- | --- |
| 计算相机姿态 | `propose_view` | 仅计算。旧效果名 `look_at` 仍匹配只读实现 |
| 转动腕机 | `aim_camera` 或 `adjust_view` | 兼容名 `look_at(xyz=...)` 和 `reframe_sim` 也可能移动实体设备 |
| 指定夹爪开度 | `set_gripper_width(width_m=...)` | `set_width` 与 `grip` 共享效果，回执只能说明指令执行情况 |
| 试夹和试提 | `probe_grasp` 后接 `probe_lift` | 候选夹持不足以开始搬运。直接持物反馈缺失时，旧技能 `grasp_object` 返回缺口 |
| 放置或持物对齐 | `place_object`、`align_objects` | 要求同臂同目标的有效持物证据。预持物需设备明确支持 `held_target_feedback` 且反馈新鲜，刚性标记由臂配置 `rigid_markers` 指定 |
| 使用已选实例 | `segment` 或带框 `locate`，再引用 `$seg.instance_ref` | 像素框绑定原曝光。标识只用于新帧重定位，不会把旧掩膜或旧坐标视作当前值 |

### 任务证据

任务可显式指定 `intent` 为 `observe`、`action`、`transfer` 或 `assembly`。省略时使用中英文动作短语推断，复杂目标建议同时写明 `completion_criteria` 和可执行的 `verification`。意图描述验收要求，不授予设备权限。R 的修订无法覆盖原始目标。每个 `run_recipe` 结果按具体子工具标记证据类型，关节和末端反馈只能证明设备状态。

- 最终观测使用 `value`，需要是最后相关动作之后产生的有效值。比较基线可写在 `target`。跨任务只通过调用方明确传入的 `task.inputs` 等数据共享常量，现场观测须重取。`remember` 在当前任务内生效。
- `placed` 可指定 `arm`、`target`、`destination`、`destination_m`、`place_offset_m` 和 `tolerance_m`。执行器核对释放后两次测量与目标的偏差以及二者间的稳定性。`destination_m` 用操作臂基座系的米表示。
- 装配验收单列对象与目的地、最终位置和装配状态。最后一项需要当前请求实际收到的有效图像或受信任 Python 扩展声明的 `evidence="assembled"` 且返回 `assembled=True`。图片内容由 R 判断，交付及新鲜度由 E 核对。未允许上传且缺本地状态证据时保留缺口。
- 同一次曝光的像素、掩膜、深度、外参必须对应。多相机按子路径记录帧，任一必需相机失败会阻断后续依赖步骤。跨视角请显式使用重投影或配准，不能复用旧像素。手工重新输入的裸数值无法自动恢复来源。
- 连续重拍相同问题不会重置估计次数。明确更换方法或补充新的 `evidence_needed` 可以继续测量。质量门槛失败时，修订可提出一个满足候选条件的腕机 `probe_view`，之后重新采样并执行原条件。没有候选不会自动生成物理动作。

### 续跑和迁移

物理工位 ID 用于共享互锁。断点还保存执行配置指纹，覆盖后端类型、角色、设备顺序、标定和运动检查。指纹不符或老断点缺指纹时，不恢复后端快照或执行原计划。先核对未决回执，使用原配置恢复，或建立新任务重新绑定与观测。配置相同仍不能证明现场未发生变化。

`ABORTED` 和 `PARTIAL` 均保留原记录。续跑会清除旧计划和相关现场事实。`/retry` 无权重发原动作。先通过 `/steps` 提供只读反馈或采集步骤，下一批计划再基于新证据决定动作。`NOT_SENT` 只用于确认未发送的情况。未决回执与软件锁的处理见[恢复说明](recovery.md)。

通用角色层支持按资源匹配。当前 PiPER 胶囊检查只支持一条运动臂与一条静止对臂，多于两臂或双臂缺模型时明确拒发。普通动作不自动改用另一台设备。任务若要求特定能力，可设置 `constraints.required_capabilities`，目前支持 `guarded_contact` 和 `contact_preview`。它在普通发令前检查所选臂是否具备该能力，真实探触仍需显式 `probe_contact`。

`search_vocabulary` 可在任务或工位中配置。例如下列配置可将“手眼相机里，开关在工装右上角”解析为相机限定的搜索建议。未能解析的文字仍交给 R，建议本身不能用作验收证据。

```json
{
  "search_vocabulary": {
    "targets": {"switch": ["开关"]},
    "references": {"fixture": ["工装"]},
    "cameras": {"left_wrist": ["手眼相机"]},
    "default_camera": "left_wrist"
  }
}
```

## 新增任务

复用现有能力只需新建一份任务 JSON。下面的任务可以在有彩色和深度输入的工位运行。示例选择红色区域，目标数值可按工件和观测要求另行定义。

```json
{
  "goal": "测量一个红色区域",
  "required_effects": ["region_depth_statistics"],
  "args": {"selector": {"lower":[150,0,0],"upper":[255,100,100]}},
  "verification": {"id": "measured"}
}
```

多阶段任务可直接使用 `steps`。例如 [compare_regions](../tasks/compare_regions.json) 在同一帧上测工件与夹具，避免依赖两张图同时曝光。工具只接收帧、选择器和参考系。

- 每个步骤使用 `tool`、可选 `as`、`args`、`roles`。引用 `$名称.字段` 取得先前结果，`$roles.角色` 取得本步骤设备。设备分配优先处理选择最少的角色，同一步不同角色独占，后续步骤可以复用设备。要持续使用上一阶段的臂，可以传 `$joints.arm`。
- `alternatives` 可以列出相同效果和参数语义的其他观测方法。未固定相机时先逐台取图，再尝试替代方法。明确指定机位时保留该选择。
- `advice/任务名.json` 可以为按效果检索的任务设置 `prefer` 顺序。删除建议不影响目录。任务中的 `budget.captures` 可用于限制实验采集次数。不填时自动换机按现有相机列表遍历。视觉、几何和通用工具每个独立故障默认最多修复五次，本地与模型共享该额度。其他阶段的模型修订默认一次，可用 `budget.replans` 进一步限制。模型主动提出的下一轮 `replan` 属于正常规划。
- `verification` 支持 `region_quality_v1`、`measured`、`grasp`、`grasp_candidate`、`placed`、`aligned`、`view_candidate`、`present`、`near`、`equals` 和嵌套的 `all`。默认读取上一步结果。用 `value` 指定已有观测，例如 `"$reading.width_m"`。数值误差容差 `atol` 仅在执行后验收该结果时使用。没有本地实现时，可用 `{"id":"model"}` 让 R [按条件逐项复核](autonomy.md#e-如何判断成功)。新规则可以传给 `ToolSession(verifiers={"自定义ID": fn})`，函数接收 `rule, facts, last`，返回缺口列表。验收条件应指向独立反馈，避免把期望值或指令本身作为观测。

## 新增工具和技能

在工程根目录可直接运行下面的例子。注册纯函数不需要修改任务分发器，也不需要额外的模型请求。

```python
from contextlib import closing
from harness import Journal, ToolSession, Workcell, build_catalog, read_cell

catalog = build_catalog()

@catalog.register("to_mm", "millimetres")
def to_mm(metres):
    return 1000 * metres

catalog.skill({
    "name": "depth_in_mm", "effect": "measured_depth_mm",
    "version": "1.0.0", "observation": True,
    "steps": [
        {"tool": "measure", "as": "m",
         "args": {"camera": "$args.camera", "selector": "$args.selector"}},
        {"tool": "to_mm", "as": "d", "args": {"metres": "$m.median_m"}}
    ],
    "outputs": {"depth_mm": "$d", "frame_id": "$m.frame_id"}
})
with Workcell(*read_cell("sim")) as cell, closing(Journal(":memory:")) as db:
    s = ToolSession(cell, catalog=catalog, journal=db)
    print(s.call_tool("depth_in_mm", camera="fixed", selector={"roi": [2,2,8,6]}))
```

可用 `catalog.install(definition)` 安装声明式组合或纯计算表达式。表达式示例见 [euclidean_distance.json](../examples/euclidean_distance.json)。跨进程重启会恢复已保存的声明式定义，自己编写的 Python 函数仍需在新进程注册。

## 新增机型或执行后端

把驱动实现成 `call(device_id, operation, **args)` 和 `close()`，传给 `Workcell(config, calibration, backend=...)`。复用现有硬件宿主时只需向 `Hardware(..., factories=...)` 增加设备工厂。任务、目录和验收逻辑保持不变。自定义端口可以通过以下方式绑定。

```python
@catalog.register("read_temperature", "temperature_c", context=True, requires=("arm",))
def temperature(ctx, arm):
    return ctx.cell.backend.call(arm, "read_temperature")

@catalog.register("set_output", "output_submission", context=True, writes=True, requires=("arm",))
def set_output(ctx, arm, channel, value):
    return ctx.submit(arm, "set_output", {"channel": channel, "value": value})
```

涉及设备写入的扩展使用 `ctx.submit`，其他组合通过 `ctx.call` 进入相同的嵌套记录流程。驱动能确认未发出时返回 `NOT_SENT`，已交给驱动但没有到位证据时返回 `IN_FLIGHT`，得到完成回执时返回 `COMPLETED`，提交期间通信异常会作为 `UNKNOWN` 记录。

## 续行语义

持续入口、分阶段预算、质量条件和人工指令见[恢复说明](recovery.md)。

数据库用工位、任务、计划版本和嵌套步骤路径标识一次提交。重复进入同一路径时核对设备、操作、标定和命令参数。相对运动和视角目标在首次下发前转换并持久化。R 在失败后重新给出完整计划时复用相同的已完成前缀。模型改变步骤、顺序或参数后产生新的意图，系统无法从语义上识别所有等价动作。数据库能保证所记录的提交逻辑，不能保证硬件只产生一次物理效果。

`PENDING` 表示一次提交已经登记、结果仍未落盘。进程崩溃后，状态与未知回执一样保留，其他任务读操作不受影响。`IN_FLIGHT` 表示 SDK 已接受调用，未把它当成回执丢失，也不会凭它判定到位。台账只在使用同一个数据库和工位 ID 的进程间协调。

## 手册实施对照

| 章节 | 实际交付 | 尚需现场条件或后续实现 |
|---|---|---|
| 00 | 空目录新建独立项目，新增独立测试 | 未移植旧仓库命令、轨迹和场景 |
| 01–03 | 动作、技能和任务结果分层，跨进程对账，统一会话 | 同工位共享未决动作与软件锁，硬件停机仍需独立核实 |
| 04–05 | 可搜索规格、嵌套依赖、角色回溯、相机序列号与坐标图 | 不做启动前安全检查、票据和自动授权分级 |
| 06–07 | 工件与夹具共享测量、质量与候选视角，支持深度和相对几何 | 真机成对探触需要专用控制器和实测力反馈，当前 PiPER 工位缺失。RAM 装配仍需独立验收 |
| 08 | E 本地恢复、R 修订、人工回复、离线报告和断点续行 | 暂停在步骤间生效，没有实时网页控制台 |
| 09–10 | 逻辑仿真、回放、MuJoCo、PiPER 与 RGB-D 适配器，共用工具签名 | 厂商 SDK、实录、现场握持与轨迹没有实机验收 |
| 11 | 自动 C、独立的 R 复盘、离线候选验证、版本发布和回退 | 发布由显式操作触发，未实现自动实验集群 |
| 12 | 跨平台测试与自动生成能力表 | 测试结果不表示已覆盖旧代码所有工具或所有物理机型 |
