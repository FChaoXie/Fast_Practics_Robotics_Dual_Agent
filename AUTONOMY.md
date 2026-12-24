# 自主动作、力觉试探和暂停续行

## 只给目标即可运行

~~~bash
conda activate Robot_Agent
cd /home/casia/python_project/Fast_Practics_Agent_System/DualRobotAgent
python -m dual_agent sim --brief "根据力觉找到稳定接触位置" --sensor bad_depth
~~~

`--sensor bad_depth` 用于复现深度完全缺失，可省略。配置密钥后，`--brief` 默认使用 GPT-6.3 Astra High。传入 `--planner local` 可离线复现实验。任务描述、反馈摘要和补充建议可能发送给模型。使用新运动控制策略时见 [ASTRA.md](ASTRA.md)。

[实测摘要](runs/autonomy-c40d4d38a6/summary.json)中，图像提供了水平方向，深度无有效值。第一次在模拟位置 3 试探，法向响应 0.5，侧向偏差 −1。E 采样后退回，重新观察并修正候选位置。第二次在位置 2 得到法向响应 1.0、侧向偏差 0。系统确认回退并完成。共四次模拟提交，零次人类咨询。可查看[逐轮事件](runs/autonomy-c40d4d38a6/auto.json)。

## 原先限制了哪些动作

| 位置 | 调整后的职责 |
|---|---|
| [R 提示词](dual_agent/reasoning.md) | 明确要求根据已有方向先提出小范围、可回退的尝试，反馈不符合预期时更新候选 |
| [ReasoningAgent.plan 与 next_action](dual_agent/reasoning.py) | 模拟域可选择 `reframe_sim` 和 `probe_sim`，并按 E 的现场反馈给出 `move_view`、`probe` 或 `adjust_probe` |
| [ExecuteAgent](dual_agent/execution.py) | 接受本地或 chat 规划的模拟动作，按当前能力分派，用户只需给目标 |
| [ProgressSupervisor](dual_agent/supervision.py) | 发送 `motion_request`，包括建议、当前依据、预期反馈和 `on_miss`。记录 `motion_proposal`。工具异常的后备尝试写入 `if_miss` |
| [视觉测量](dual_agent/perception.py) | 有目标且深度缺失时保留像素方向，三维值为空。粗定位也可以用于移动视角或模拟试探 |
| [本地技能](dual_agent/runtime.py) | 验证动作回执、读取力反馈、先退回再重算。接触期间的采样与回退都由本地程序执行 |
| [接口](dual_agent/ports.py) 与 [模拟器](dual_agent/sim.py) | 用带状态版本和采样时间的 `ForceSample` 表示反馈。模拟器的接触位置与视觉位置可以不同 |
| [任务循环](dual_agent/autonomy.py) | 管理 `RUNNING → PAUSED → RUNNING → COMPLETED`，只有 E 在缺少推进条件时才请求人类建议 |

## R 和 E 如何协作

1. R 选择完整流程，E 绑定当前任务和工位。文本端点发生异常时，先尝试本地已注册的流程。
2. 有可用方向时先给出尝试。观测完全空白或目标冲突时，E 请求 R 选择换视角，逐个检查剩余的离散视角。
3. E 发送 `mode=next_action`。例如首次尝试时推荐 `probe`，附带图像精度、当前起点、候选位置、以往反馈和失败后的处理。R 可返回 `{"choice":"probe"}`。E 核对最新状态并预留往返次数。
4. 本地技能执行试探，读取当前状态对应的力样本，再退回起点并检查释放状态。若采样抛出 Python 异常，在状态明确且工位条件满足时也执行配对回退。回执未知时转入核对。
5. 若偏差仍存在，E 用新画面、上一次候选与有符号的侧向反馈重新计算。R 看到新的候选、反馈和已试位置，再建议 `adjust_probe`。四个模拟候选每个最多试一次，反馈缺乏方向时选择尚未试过的位置。
6. 接触流程以力反馈和回退状态为完成依据。工具重选和动作试探分别计数。低层回退无需模型逐步批准。

模拟力是无量纲响应，数值和离散位置只用于验证控制流程。`sim` 使用虚拟工位，`vision` 使用真实图像和常驻模型，只产生观测与动作建议。视觉信息不足时 `next_action.scope=proposal_only`。单张图像未接入实时机械臂或力传感器。项目没有向 JAKA、Piper 真机下发动作。

## 只有需要补充条件时才联系人工

正常入口等待任务完成。以下示例刻意让所有模拟视角均为空，观察自动方案耗尽后的行为。选择未使用过的任务 ID。

~~~bash
python -m dual_agent sim --brief "根据力反馈试探接触位置" --sensor empty --job demo-touch
~~~

等待出现 `PAUSED`，在同一项目目录的另一个 Ubuntu 终端运行以下命令。若使用了 `--runs`，两个终端应使用相同目录。

~~~bash
python -m dual_agent status --job demo-touch
python -m dual_agent advise --job demo-touch --advice "画面更新，依据当前方向和力觉继续" --sensor partial
~~~

第一个终端保持运行，接到建议后自动重新规划。`--sensor partial` 表示模拟环境恢复到部分深度可见。视觉任务可用 `--target` 修正目标词。每轮只接收一条待处理建议，单次运行最多主动询问两次，达到上限后仍保持等待并可接收建议。嵌入式模拟工位的观测条件改变或交接就绪时可自动唤醒。未接入外部聊天通知渠道。

父任务 ID 保持不变。重新规划模拟任务时依据当前状态分配独立的执行 ID，避免与先前提交号冲突。视觉输入未变时复用可验证的检查点。`missions.sqlite` 保存状态、建议和执行 ID，`simulation.sqlite` 和 `vision.sqlite` 保存执行事件。`RECONCILE` 的不明确动作结果和 `SAFETY_HOLD` 的设备保护需要独立核对，文字建议无法解除。进程被外部终止、解释器崩溃或数据库不可用时，等待循环无法继续运行。

## Python 与验证

~~~python
from dual_agent.system import DualAgent
from dual_agent.sim import VirtualStation

agent = DualAgent()
result = agent.run("依据力觉试探目标",
                   station=VirtualStation(sensor="partial"),
                   on_pause=print)
print(result["progress"]["evidence"]["probe_cycle"])
~~~

`DualAgent.run` 为持续执行入口，首次启动可用 `job=` 自定义 ID。`agent.control.status(job)` 和 `agent.control.advise(job, "新建议")` 可在另一个线程或进程使用。`simulate`、`observe` 和 CLI 的 `--once` 供单轮诊断，返回当前状态。工具异常恢复详见 [RECOVERY.md](RECOVERY.md)。

~~~bash
python -m unittest discover
python tools/verify_autonomy.py
~~~

本机 81 项测试通过。独立进程验证覆盖自主执行、保留暂停进程和另一个终端提供建议后继续。测试使用本地规则和模拟的文本模型回复，未调用外部大模型。每次验证写入独立的 `runs/autonomy-*/` 目录。
