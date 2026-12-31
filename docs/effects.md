# 仿真和真机如何按作用对照

## 离线检查

在项目根目录运行以下命令。它们读取目录、工位配置和标定文件，不打开相机或机械臂。

```bash
./run.sh catalog --platform sim --compare-with piper
./run.sh catalog --platform mujoco_dual --compare-with piper --query contact_probe
./run.sh catalog --platform piper --query preview_contacts
```

第一条命令列出源工位能绑定的作用，第二条聚焦接触试探，第三条查看目标工位对应的能力要求。
比较按 `effect`、是否写设备、是否支持观测替换分组。工具名称可以不同。同一作用有多个实现时，
`source_tools` 和 `target_tools` 列出两端可绑定的工具，`unbound` 给出目标端其他候选缺少的资源。
目标端没有对应实现时，作用进入 `missing_effects`。结果中的 `source` 和 `target` 是平台类型，
例如单臂和双臂 MuJoCo 都显示为 `mujoco`。

`scope=bindings` 只说明声明的资源和依赖是否匹配。它无法验证工位在线状态、标定误差、
夹具与工件是否匹配、动作可达性、动态工具实现质量或任务成功率。比较结果不会阻止其他任务启动。

| 作用 | 仿真实现 | 默认 PiPER 工位 |
| --- | --- | --- |
| 获取 RGB-D、复拍和区域测量 | `capture`、`capture_after_move`、`measure` | 通过真机相机获取帧。曝光与运动完成的时间关系以实际返回值为准 |
| 调整腕机视角和复测 | `reframe_sim` | 安装腕机时可复用。按实际图像中心误差、深度与新帧判断 |
| 移动、夹取、试提和对齐 | `move_l`、`probe_grasp`、`probe_lift`、`probe_alignment` | 通过现有执行链使用真机状态、动作回执和观测。夹爪负载只参与夹持判断 |
| 几何路径预览 | `preview_motion` | 提供几何预览。双臂执行前另有臂间胶囊检查 |
| 预测环境、自碰与臂间接触对 | MuJoCo 的 `preview_contacts` | 缺少与工位匹配的数字孪生，返回 `missing_contact_preview` |
| 探触、回退、验证释放并按反馈重选 | `probe_sim` | 对应 `probe_contact`。缺少独立保护控制器及标定力传感器，返回 `missing_guarded_contact` |

## 任务如何选择实现

R 可以用 `search_tools(equivalent_to="probe_sim")` 查询原工具在当前工位的对应实现。也可以直接
用 `search_tools(effect="contact_probe")` 查作用。两种查询都返回已绑定的 `matches`（含名称、签名、
设备、依赖和写入属性）以及缺少资源的 `unbound`，不会调用候选。普通 `query` 仍用于关键词搜索。
在默认 PiPER 上，探触查询会得到空的 `matches`。安装了符合下文接口的控制器后可得到 `probe_contact`。
不能从仿真器继承探触参数或接触读数。

本地计划用 `required_effects` 声明作用。E 对照注册时的写入和观测属性筛选本工位实现，
再在匹配的候选中应用 `advice.prefer`。例如，动态技能即使声明与只读测量相同的作用，
只要它依赖运动指令，就不能凭偏好顺序替代只读测量。新定义仅声明接触类作用且没有相应
设备或提供者依赖时也不会得到绑定。

通用参数来自 `inputs.<作用名>`，该项缺省时用 `args`。绑定后才将 `provider_inputs.<工具名>`
中显式给出的参数按顶层键补入或覆盖。这样一份任务可以在不同工位调用不同接口。下面是一个只读示例。

```json
{
  "goal": "测量固定相机中的红色区域",
  "required_effects": ["region_depth_statistics"],
  "inputs": {"region_depth_statistics": {"selector": {"lower": [150, 0, 0], "upper": [255, 100, 100]}}},
  "provider_inputs": {"measure": {"camera": "fixed"}, "measure_color_region_v1": {"camera": "fixed"}},
  "verification": {"id": "measured"}
}
```

探触任务可共用经过工位适配的参数，将虚拟模型只放到 `provider_inputs.probe_sim.contact`。
真实 `probe_contact` 不接受该参数。工位基座、TCP、目标或方向变化时必须重新求出所需位姿。
离线测试 `tests/registry/test_portable_effects.py` 演示同一任务在仿真和控制器替身上分别调用两个接口。

旧任务的 `"required_effects": ["probe_sim"]` 只匹配原仿真技能。
显式 `steps` 不会自动把一条仿真动作翻译成真机写入。两次视觉尝试后也不会自动生成接触动作。

对内存条装配而言，`contact_observed` 和 `release_observed` 只回答这次试探是否测到接触、回退后是否解除接触。
它们不能证明内存条已插入指定槽，也不能替代释放工件后的两端高度与卡扣复检。

## 接入已具备相应能力的工位

默认 PiPER 后端没有以下两个接口。仅修改 JSON 不会启用它们。集成方可用
`Workcell(config, calibration, backend=...)` 注入经过工位验证的后端，使用
`session.resolve("probe_contact")` 查看运行时绑定，或调用
`session.catalog.compare_effects(source_inventory, cell.inventory, target_backend=cell.backend)`
检查两端的接口覆盖。离线 CLI 没有注入自定义后端，仍会报告这两项缺失。

### 只读接触预测

对接了数字孪生的臂在设备条目声明 `contact_preview=true`。后端的
`preview_contacts(arm, action, target, trajectory_steps, settle_steps)` 只能在独立场景预演，
需根据当前工位几何、关节与工件状态初始化，返回与 MuJoCo 一致的 `arm`、`samples`、`contacts`
及可选诊断字段。调用失败或缺少接触表时，显式请求该作用会报告缺口。
`contact_check.virtual=true` 标识预测，不能用作实测力或装配完成证据。

### 真实受控探触

工位须已有运动学模型、运动检查和到位反馈监测。设备条目中的 `guarded_contact` 对象提供
`sensor_id` 及工位定义的 `speed_percent`，不从任务接受控制器参数。后端接口约定如下。

1. `guarded_contact(arm=..., T_base_probe=..., T_base_retreat=..., speed_percent=...)` 返回上下文管理器。
   控制器负责审查完整探触与回退路径、全程独立保护和拒绝不允许的写入。反馈丢失、进程中断、
   到位超时或异常退出时，独立控制器必须能保持保护状态。上下文和采样函数不得自行发出动作。
2. 控制器的 `sample(phase=..., action_id=..., after_s=...)` 在 `before`、`probe`、`return` 三个时点
   提供新读数。首帧 `action_id` 为空，后两帧与对应完成回执绑定。
   `time_s` 使用主机时间基准，须晚于 `after_s` 且不超过工位 `max_age_s`。
   读数须包含匹配的 `arm`、`sensor_id`、`action_id` 及 `source="force_torque"`、
   `virtual=false`、`calibrated=true`、`guard_active=true`、`gaps=[]`、布尔值 `contact`、
   非负法向力 `normal_n` 和二维侧向力 `lateral_n`。可附带平面修正建议 `suggested_delta_xy_m`。
3. 首帧须确认无接触。两次移动分别经原有 `move_l` 发送并独立记录，沿用运动检查、已有锁、
   未决回执和稳定到位监测。探触后未得到有效读数时不盲退。只有测得释放才可从给定候选中
   选择下一个目标。`min_normal_n` 与 `max_lateral_n` 只用于判定试探结果。
4. 发出动作前保存本次试探的路径。未证实释放时，即使恢复任务或换了规划路径，
   同一任务也不会再次发起探触。未决回执仍需核对。软件记录的作用范围仅限当前任务，
   故障保持与跨任务联锁由独立控制器负责。控制器缺失时不可用夹爪力矩、虚拟弹簧或插值位姿代替。

协议的离线测试见 `tests/motion/test_contact_effects.py`。其中的控制器替身只验证调度、读数校验和异常分支，
没有连接真实工位。
