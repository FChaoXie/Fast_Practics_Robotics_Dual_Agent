# 进度监督与分层异常恢复

默认启用，沿用 Robot_Agent 环境和现有常驻视觉服务。自主入口为 [DualAgent.run](dual_agent/system.py) 和 [CLI](dual_agent/__main__.py)。无需启动额外的监督进程。

## R 的预计轮数和逐轮提醒

[ReasoningRounds](dual_agent/supervision.py) 统计向 R 发出的请求。规划、建议动作、异常重选、工具设计和修复共用一个计数器。E 在本地执行技能、采样或回退，不消耗 R 的轮数。新任务从第 1 轮开始。同一次 `run` 的暂停和恢复、修改建议后的重新规划都沿用这个计数器。新的单次诊断调用和重新启动进程会重新计数。

1. R 第一次收到任务时，在原有回复里同时提供 `estimated_rounds`，表示预计总轮数，包含当前轮。例如 `{"choice":"probe_sim","estimated_rounds":4}`。
2. 第二次实际请求带上首轮估计及当前信息，请 R 确认或修正。第二轮漏报时保留首轮的有效值。只需调用一次的任务直接完成。系统不单独发起估算请求。
3. 从第三轮起沿用已有估算。R 即使在后续回复中填写轮数，E 也不会据此推迟目标。首两轮接受不小于当前轮数、至多 9999 的整数。若没有有效值，在尚未绑定技能的第二轮先用已知的 2 次请求作为临时参考。进入执行阶段后用本地技能数作为参考，并标明来源。纯本地任务和命中缓存的任务可在 0 次模型请求下完成。

每次发给 R 的请求都有 `round_instruction`、`round`、`expected_rounds` 和 `rounds_left`。预计总数未知时先请 R 估计。本轮后的剩余轮数为 `max(0, expected_rounds - round)`。剩余 10 轮及以内时提高至 `strict`，已有的 `critical` 级别保持不变。恰好到达目标时提示这是预计的最后一轮，超出后标明超出数量。催促不会触发退出、增加动作权限或修改验收条件。

例如，第 3 轮时预计共需 13 轮，E 会附上以下提醒。

> 现在是第 3 轮。你预计需要在 13 轮内完成任务，请根据实际情况合理分配轮数。本轮后只剩下 10 轮。请在保证安全和任务成功率的情况下，尽快完成任务。

报告中的 `progress.reasoning` 提供 `initial_estimate`、`estimated_at`（最近采纳估计的轮次）、`expected_rounds`、`estimate_source`（模型 `model`、本地参考 `local` 或待估计 `pending`）、`round`、`rounds_left` 和 `overrun`。`progress_plan` 记录进入执行阶段时的估计。此后可在 `reasoning_request` 事件里查看实际提示词，`reasoning_estimate` 记录前两轮中执行期间收到的估算。

## E 如何计算本地技能进度

[ExecuteAgent](dual_agent/execution.py) 先绑定已注册流程，再建立 [ProgressSupervisor](dual_agent/supervision.py)。每个技能开始时记录方法与轮次，结束时按实际证据验收。监督器随技能事件同步运行。它不在后台中断卡死的 Python 函数，也不以模型声称“已完成”作为依据。

本地技能使用 `progress.rounds` 和 `progress.expected_rounds`。以 `locate` 为例，预计执行 3 个技能，依次验收分割、深度和投影。主技能的一次尝试算一轮，局部重试或切换方法各加一轮。复用已验证检查点不增加轮次，底层数组运算、普通日志写入和模型推理不计入技能轮次。每次显式续跑单独计数，同一 job 的事件历史保留。

| 监督信号 | E 的处理 |
|---|---|
| 正常验收 | 写入 `progress` 事件，列出已完成阶段、证据、下一阶段和验收标准。涉及移动时另向 R 发送动作建议请求 |
| `warning` | 指明当前错误和允许的唯一局部修复，或列出可以提供新证据的候选工具 |
| `strict` | 连续两次没有新增验收结果、同阶段同类错误达到两次，或报错时已到预计轮数。只让 R 在本轮允许的方案里选择。原样重试只允许一次，后续须换方法或先验证服务状态 |
| `critical` | 当前阶段没有剩余合法方案、缺少必要条件或动作效果不明。记录具体缺口和处置要求。视觉任务仍继续可独立完成的阶段 |

预计轮数用于发现延迟。超过预计轮数仍会完成可执行的验收。默认每次执行最多增加 5 次恢复尝试，每次受保护的工具调用最多尝试 4 种策略，最多 2 次恢复决策交给 R。超过 R 的调用预算后由 E 选择已注册的首选方案。模拟拍摄、动作提交还有各自的上限。

## E 如何要求 R 纠偏

[ReasoningAgent.replan](dual_agent/reasoning.py) 接收阶段、证据、错误和可用方法。可直接选择下一步，或在确有缺口时申请额外计算。异常回复由 E 记录并使用本轮已审核的只读首选方案。配置与模型请求详见 [ASTRA.md](ASTRA.md)。

以下节选自两次深度通信失败时的监督字段，省略了时间和代码位置等信息。

~~~json
{
  "stage": "refine",
  "severity": "strict",
  "code": "service_or_transport",
  "same_error": 2,
  "completed": ["segment"],
  "evidence": {"segment": {"instances": 1}},
  "missing": ["refine", "project"],
  "tried": ["lingbot_depth", "retry_read"],
  "allowed": ["local_holes", "service_recheck"],
  "recommended": "local_holes",
  "instruction": "仅在局部深度一致的区域补小孔，独立标记插值来源和降级状态。",
  "required": "深度尺寸匹配、存在有限正值；有空洞时至少补回一个像素，保持原始有效量测。",
  "if_miss": "保留已确认结果，根据本次反馈重新计算并尝试下一候选方法。"
}
~~~

R 在前两轮的回复示例为 `{"choice":"local_holes","estimated_rounds":3}`。后续轮次只需 `{"choice":"local_holes"}`。如果该方法没有补回任何像素，E 不计成功，还会检查是否可以进行 `service_recheck`。

## 哪些异常可以自动恢复

| 层次 | 触发情况 | 实际动作和边界 |
|---|---|---|
| 1 诊断 | 只读工具抛出 Python 异常、返回无效数组或证据不足 | 记录根因分类、异常类型、出错文件行号、方法和阶段。可提取模块名与 errno。仅能据可用信息分类，不能保证定位所有程序缺陷 |
| 2 局部修复 | 短暂通信故障、普通运行错误、接口或类型错误 | 临时只读故障最多原样重试一次。支持规范化的模型调用可改用连续数组、标准标量与关键字参数，再校验输出 |
| 3 更换工具 | 缺包、内存不足、连续错误、无目标或投影失败 | 跳过无效的反复重试。依次评估注册的备用实现、局部深度插值、对比度预处理、独立射线投影等适用方案。NPZ 压缩失败可改用非压缩保存 |
| 4 复查与部分交付 | 两次通信失败或某个视觉阶段不可用 | 有常驻服务时可独立查询一次状态，检查服务身份后再读当前工具。分割失败时仍能算深度。深度失败时仍可用原始有效量测做部分几何统计 |
| 5 断点续跑 | 仍缺依赖、证据不足或只能降级 | 可写入时保存证据、报告与任务状态。修复外部条件后同一视觉 job 显式续跑，只复用已通过验收且完整的结果 |
| 动作保护 | 模拟动作已下发但超时、回执不明、工位保护或占用 | 不进入自动重发。`RECONCILE` 需要先核对动作效果，`SAFETY_HOLD` 和 `WAIT_HANDOFF` 保留保护与交接流程 |

[视觉实现](dual_agent/vision_tools.py) 保持同一目标词、阈值和相机内参。局部插值仅使用上下左右四个原始有效邻居，最大深度差须不超过 0.005 米。不会跨边界传播估计，不能代替深度模型。插值单列为 `depth_interpolated_m`，融合图保留传感器有效量测。缺少三个支持点的实例不能通过投影验收。

`segment_alt(rgb, label, threshold)` 和 `refine_alt(frame)` 为可选的本地适配器。新增计算工具可以申请独立的二进制依赖并在隔离进程中执行 Python，详见 [ASTRA.md](ASTRA.md)。设备故障、无效输入、进程崩溃和存储不可用仍有可能需要外部处理。

## 运行与续跑

~~~bash
conda activate Robot_Agent
cd /home/casia/python_project/Fast_Practics_Agent_System/DualRobotAgent
python -m dual_agent vision --task locate --sample 0 --target floor --threshold 0.35 --job demo-view
~~~

- `OBSERVED` 表示视觉阶段均通过。`VERIFIED_SIM` 仅表示模拟任务验收通过。
- `DEGRADED` 表示有降级结果，`REVIEW_PENDING` 表示观测证据不足，`WAITING_FOR_INPUT` 表示当前自动恢复路径已用尽。三者都不算成功。自主入口进入 `PAUSED` 并等待，详见[自主执行流程](AUTONOMY.md)。`--once` 诊断模式返回当前快照，未完成时退出码为 2。
- 如果使用了 `--once` 获得上述三类未完成的视觉任务，修复后可运行以下命令。Python 调用对应 `agents.observe(frame, task="locate", target="floor", threshold=.35, job="demo-view", resume=True)`。

~~~bash
python -m dual_agent vision --task locate --sample 0 --target floor --threshold 0.35 --job demo-view --resume
~~~

保持输入数组、内参、任务、目标、阈值、模型目录和任务描述一致。更换输入应另开 job。检查点校验失败或服务实例变化时重新计算受影响的视觉证据。模拟任务在自主进程里从已确认状态重新规划。进程突然退出留下的 `RUNNING` 任务需核对，不自动接管。

任务报告位于 `runs/<job>/report.json`，数组位于 `evidence.npz`。查看 `progress.remaining`、`first_errors`、`methods`、`recovery_count`、`last_advice` 和 `advice_resolved`。最后一条建议是历史记录，正常恢复成功后不应再次执行它。`events` 保留 `supervisor → replan_reply → recovery → progress` 等事件。完整日志入 SQLite，R 只收到当轮摘要。

## 本机验证

~~~bash
python -m unittest discover
python tools/verify_recovery.py
python tools/verify_models.py
~~~

Ubuntu 的 Robot_Agent 环境下 早期版本 66 项逻辑测试全部通过。[故障注入脚本](tools/verify_recovery.py) 在客户端模拟深度工具缺包，保留 SAM3 分割结果。脚本解除模拟故障并显式续跑，再注入两次超时。此样例没有满足插值条件的孔洞，E 自动复查服务并恢复深度调用。最后补回 1513 个像素，状态为 `OBSERVED`。SAM3 与 LingBot-Depth 各完成一次实际推理。测试没有卸载包、停止服务或连接真实机械臂。

本机可查看[恢复摘要](runs/recovery-c80e939dc9/recovery.json)、[逐轮记录](runs/recovery-c80e939dc9/report.json)和[两个独立客户端的正常路径记录](runs/resident-20261224T012754Z-2b0888.json)。这些文件属于本机运行产物，重新执行验证脚本会生成独立的新任务。
