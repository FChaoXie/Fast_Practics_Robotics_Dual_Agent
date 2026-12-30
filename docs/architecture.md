# 架构与扩展方法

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
| `harness/cell.py` | 读取工位清单、匹配角色、计算静态与动态坐标变换、装配后端 |
| `harness/catalog.py` | 存放版本化规格、效果索引、组合步骤和参数引用。设备对象由会话提供 |
| `harness/tools.py` | 注册单个工具和组合技能，绑定通用设备接口 |
| `harness/planning.py` | 本地规划、模型请求和修订。首轮大纲与每次修订单独记录 |
| `harness/session.py` | 推进步骤，保存已确认事实、失败信息、输入来源、待答问题和验收结果 |
| `harness/execution.py` | 执行顶层及嵌套调用，记录版本、耗时、设备写入和技能结果 |
| `harness/journal.py` | SQLite 持久化，提交前落盘、回执、对账、操作建议和控制信号 |
| `harness/completion.py`、`progress.py` | 固定原目标和完成条件，核验 R 逐项判断的观测来源，按模型预算与现场进度督促 |
| `harness/verification.py` | 按原任务或 R 补充的验收条件评估独立反馈，可注册新的验收器 |
| `harness/recovery.py`、`observations.py` | 换相机、替代测量、续行、重采及相同计划前缀复用 |
| `harness/action_feedback.py`、`feedback_monitor.py`、`motion_planner.py` | 动作前在本地检查，发令后核对目标和状态 |
| `harness/keyframes.py`、`active_view.py`、`manipulation.py`、`alignment.py`、`exploration.py` | 停稳取图、近距离复测、换视、试夹、试提、抓放和试探调度 |
| `harness/recipes.py`、`expressions.py`、`extensions.py` | 内置任务、声明式计算和独立 Python 包调用 |
| `harness/critic.py`、`review.py`、`review_candidates.py` | 终态自动复盘、离线验证、版本发布和回退 |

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
- `advice/任务名.json` 可以为按效果检索的任务设置 `prefer` 顺序。删除建议不影响目录。任务中的 `budget.captures` 可用于限制实验采集次数。不填时自动换机按现有相机列表遍历。模型失败修订默认一次，可用 `budget.replans` 修改。模型主动提出的下一轮 `replan` 属于正常规划。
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
