# 任务恢复和视觉质量检查

`./run.sh run`、`./run.sh resume`、`ToolSession.run()` 和 `ToolSession.follow()` 是持续执行入口。失败时保留任务，直至独立验收通过、操作者暂停或取消。模型、终端或现场条件暂不可用时，不会自动判失败退出。硬件掉电、进程被杀、解释器崩溃或数据库不可写会中断进程。重新启动后可查询已保存的进度，再显式恢复。

`--once`、`wait=False`、`run_task()`、`call_tool()` 是给诊断和非阻塞调用者的接口。单次调用会返回状态或抛出工具异常。不要把它们当作常驻控制进程。

`resume` 未指定 `--planner` 时继承原命令行任务的规划模式。旧任务未记录模式时仍按 `auto` 处理。

## 先复测，再问模型，最后请人处理

1. E 记录失败步骤、实际观测和回执。如果没有指定相机，按工位配置尝试其他相机及步骤中声明的同效果观测方法。指定了相机时保留该绑定。需要新的测量时，按数据来源重采再计算。模型缺失时可以保留原始深度等部分结果，仍有缺口时不能通过验收。
2. 本地恢复无效时，默认 `auto` 将已执行步骤、失败原因、工具、结构化观测和剩余任务交给 R。模型可提出新的步骤或问题。重规划不能删掉已失败的质量检查或降低其阈值。首份 R 执行计划须有 `estimated_rounds`。第二轮允许微调，第三轮起冻结已有预估。实际额度独立计数。若模型服务不可用会带上原始问题等待人工。
3. 在 `WAITING_INPUT`，可直接向原终端输入建议。等待时不轮询模型。关闭标准输入后仍可通过另一终端的 `advise` 回复，原进程会自动读取。同一问题只接受一个匹配的答复，回复必须绑定任务、计划版本和问题编号。等待时不要再启动第二个同任务的 `resume` 进程。
4. `RECONCILE` 和 `SAFETY_HOLD` 是独立处理的例外。动作结果未确认或工位锁停时，普通建议和模型都不能继续发动作。确认结果后从原步骤续行。解除软件锁后仍须明确回复 `/retry` 或显式恢复任务。

## 从仿真验证

以下两条命令都无需访问模型或硬件。

```bash
./run.sh run --platform replay --planner local --task check_part_depth
./run.sh run --platform sim --planner local --task examples/quality_guard.json
```

第一次测试会先读到深度缺失的图，再换到 `alternate` 相机。第二次在仿真中观察红色参考面，根据已知 0.400 m 的深度验收，再改变左臂的模拟夹爪开度并读取反馈。示例内的参考值和阈值只适用于此合成工位。实际工位必须按目标、视角和参考量测设定。

| 指标 | 意义 |
|---|---|
| `min_pixels` | 选区像素总数下限，含无效深度 |
| `min_valid_pixels` | 选区内有限正深度像素数下限 |
| `min_valid_fraction` | 有效像素数除以选区总数，范围 0 到 1 |
| `max_spread_m` | 有效深度的 P90 减 P10 上限，米 |
| `reference_m` 和 `max_error_m` | 同一相机光轴下已知参考深度与实测中位数的绝对差上限，米。缺参考时不能通过该项 |

单独的 `check_quality` 返回 `ok` 和 `gaps`。当它是任务步骤或组合技能的前置步骤时，失败会阻断后续步骤。只有 `verification` 写在任务末尾时，它只能做事后验收。若要求每一条新动作都先采集并检查原始深度，在任务里配置 [quality_before_motion 示例](../examples/quality_guard.json)。此检查在设备提交前执行，覆盖嵌套技能、夹爪和使能，停止命令始终可请求。它不对已下发的轨迹作实时干预。仿真成对探触不能与逐条动作前的重拍要求组合。

不同视角通常需要不同的参考深度，使用 `reference_m` 时应明确指定相机。掩码有效率、深度离散度、补洞数量都不能证明绝对精度。单个参考深度仅能检验光轴 Z 方向的该项偏差，无法证明整套手眼标定、三维位置或抓取精度。语义定位可对 `objects[i].sensor_measurement` 检查原始传感器证据。

## 等待时能做什么

| 输入 | 作用 |
|---|---|
| `/retry` | 已处理外部状况，重新进入原步骤。已完成的同路径动作复用回执 |
| `/steps [{"tool":"measure","args":{"camera":"fixed"}}]` | 人工指定后续步骤，离线也能用，仍受未完成的质量检查和工位锁限制 |
| `/verify {"id":"measured"}` | 由操作者给出任务验收条件。该操作不会自动判定成功 |
| `/extend` | 只增加耗尽项的额度，可在后面附加建议。普通建议不会自动续费或增加总额度 |
| `/pause`、`/cancel` | 暂停调度或主动取消。Ctrl+C 尝试保存为暂停，不代表设备停机 |

```bash
./run.sh jobs
./run.sh status JOB
./run.sh events JOB
./run.sh advise JOB VERSION QUESTION '/retry'
./run.sh resume JOB --platform replay
```

若原进程仍在等待，执行 `advise` 后无需执行最后一行。原进程已结束时，最后一行的工位应换成原工位。Python 的 `on_pause(result)` 可直接返回 `{"advice": "/retry"}`，也可另行写入绑定的问题答复。不要在答复中粘贴密钥。

## 预算与日志

`run` 的参数覆盖任务文件对应项，其他项保留。各项都接受非负整数。续跑继承累计用量和已追加额度。

| 启动参数 | 任务字段 | 计数方法 |
|---|---|---|
| `--max-model-requests` | `budget.requests` 并开启 `budget.include_review` | 前台规划、重规划、R 逐项验收、未决动作诊断和自动在线复盘共用上限。显式上限下，传输失败也消耗一次，不再自动重发。 |
| `--max-tool-calls` | `budget.calls` | 调用工具或技能及其每个子调用均计一次，包含本地重试。规划指令 `replan` 不算工具调用，`stop_motion` 不受调用上限约束。 |
| `--max-human-requests` | `budget.human` | 每个新建人工问题计一次，默认不限。等待、轮询、回复、软件锁及独立的回执对账不扣次数。 |

`./run.sh status JOB` 可查看 `limits`、前台 `requests`、`calls`、`human`、`reference_outline` 与 `expected_rounds`，没有使用的计数可能尚未出现。自动复盘开销在 `./run.sh critic JOB` 的 `automatic.accounting` 中。原有只填 `budget.requests` 的 JSON 保持前台计数方式。

人工额度也用尽时，任务保持 `WAITING_INPUT`，`human_budget_blocked=true`。系统暂存原问题，不再调用人工回调。此时只允许管理额度、暂停或取消。输入 `/extend` 追加人工名额后才发出原问题。若原问题是工具或模型额度不足，需对该问题再回复一次 `/extend`，避免一次授权同时购买不同额度。等待期间不会重复执行动作。

`budget.requests` 默认 3，`budget.calls` 默认 64，包含嵌套调用。未显式设置时，进入 `pick_object`、`place_object` 或 `pick_and_place` 会把本地调用额度扩到 128，以容纳复测和备用抓点。`budget.captures` 默认不单独限次。每个阶段默认可本地刷新一次、请求一次纠错，分别由 `budget.local_retries` 和 `budget.replans` 配置。`budget.max_recoveries` 默认 5，约束该阶段两类修复的合计。`budget.max_read_methods` 默认 4，约束一次只读尝试的候选数。任务总预算会跨计划修订和人工建议累计。用尽后保存问题，`/extend` 使该项额度翻倍，工具调用至少增加 8 次，便于重新进入嵌套步骤。已知的纯计算异常按版本和完整输入最多缓存 128 条，同一输入报告 `repeated_failure`。通信错误和动作不作为确定性计算缓存。

## 设备回执和软件锁

`PENDING` 指已登记、结果尚未落盘，`UNKNOWN` 指发送结果未知，`IN_FLIGHT` 指厂商调用返回但未确认执行结果。三者均阻止同工位新写入，停止请求例外。PiPER 会对普通 `IN_FLIGHT` 自动核实。持续运行时先尝试再次读取原动作的反馈，仍缺证据则可由在线 R 给出诊断建议。输入 `/retry` 可以重读该任务的在途反馈。模型不能代签回执。实际记录确认已完成时使用 `COMPLETED`，只有确认未发出才能用 `NOT_SENT`。仍在执行的发送过程不得提前对账。对 `PENDING` 应首先确认原发送进程已停止。

```bash
./run.sh motion-lock --platform piper
./run.sh reconcile ACTION COMPLETED --operator 姓名 --evidence '核实后的实际依据'
./run.sh unlock-motion --platform piper LOCK_ID --operator 姓名 --evidence '已核实现场状态'
```

最后一行只用于已锁停且所有动作均已核清的工位，不会复位或使能硬件。软件锁作用于共享相同 SQLite 数据库和工位 ID 的进程，无法阻止工位外部其他控制器发令。参见[硬件说明](hardware.md)。
