# DualRobotAgent · 任务级规划与本地技能执行

**[Ubuntu 24.04 安装与复现](UBUNTU.md)** · 可先运行离线双臂仿真，按需添加视觉模型和在线规划。

[所有持续任务的分层恢复、暂停与人工建议](TASK_RECOVERY.md)

[双 PiPER 自主装配、运动预检与离线 RAM 测试](ASSEMBLY_AGENT.md)

[双 PiPER 真机标定、只读预检、受控运动与其他机型接入](PIPER_BACKEND.md)

本机真机入口使用本仓库的 `.venv`，无需设置 `PYTHONPATH`。运行 `./piper.sh --check` 离线检查，`./piper.sh --cameras` 只读检查三机与双臂。新环境请按[硬件安装步骤](PIPER_BACKEND.md#在新机器上创建环境)安装。

[三相机快照、模型轮次与执行监控](MONITOR.md) · [本机监控页面](http://127.0.0.1:8878/)

[工具会话、技能复用、视觉数据与性能验证](SESSION.md) · [会话规划提示词](dual_agent/session.md)

[MuJoCo 双 PiPER 主动视觉装配台与测试指南](assembly/README.md) · [三相机和机器人安装参数](assembly/rig.json)

[GPT-6.3 Astra High、按需建工具和隔离执行指南](ASTRA.md)

[查看 R 提示词原文、自建工具流程与示例](TOOLMAKING.md)

[自主执行、力觉试探与暂停续行](AUTONOMY.md) · [进度监督、异常恢复与断点续跑](RECOVERY.md) · [常驻视觉服务](SERVICE.md)

下文命令在仓库根目录执行。建议将仓库克隆为 `DualRobotAgent`，可选视觉权重默认放在同级的 `model/`。

## 参数配置

统一修改项目根目录 [config.json](config.json)。每个分类有中文说明，每项的 `value` 是实际值，`comment` 解释含义、单位和边界。保留 JSON 的双引号和逗号格式，不要添加 `//`。进入项目目录后可用 `python -m dual_agent.config` 校验，不启动模型。未知键、缺失项、重复键和无效阈值会报错。

| 分类 | 常用参数 |
|---|---|
| `monitor` | 监控启用、只读服务、预览尺寸、JPEG 质量、刷新周期和排队上限 |
| `session` | 工具候选、请求和调用预算、内存、图像尺寸、同步和重投影阈值 |
| `mission` | `max_questions` 限制同一持续任务主动向人提问的次数，默认 2。设 0 不主动提问，仍可用 status / advise。需要执行后立即返回时用 --once |
| `planning`、`model` | 调度选择次数、提醒轮数、上下文大小、模型名、推理强度、输出预算与网络超时 |
| `recovery` | 恢复总额度、向 R 重选方法的次数、只读尝试上限与等待间隔。与人工提问分别计数 |
| `recipes.measure`、`recipes.inspect` | 目标像素、弱光识别、帧有效期、深度有效率和离散程度 |
| `recipes.preview`、`recipes.reframe_sim` | 候选视角容差、票据有效期、居中误差及动作预算。动态调度和终态核验共用同一居中阈值 |
| `recipes.probe_sim` | 虚拟力阈值、样本有效期、试探次数、动作预算。仿真位置共四个，法向与侧向响应均无量纲 |
| `vision.segment`、`vision.depth`、`vision.locate` | 实例和掩码阈值、局部插值、最少补全像素、反投影支持点数 |
| `service`、`latency`、`optimization` | 服务超时、性能监测、优化触发条件与数值对照 |

例如，将 `mission.max_questions.value` 从 2 改为 5 就允许同一任务主动提问五次。提问额度耗尽不会自动跳过保护状态，也不会自动结束等待。修改 `recipes.reframe_sim.max_center_error_px.value` 会同时影响跳过移动的判断与验收。

每个 Python 进程启动时读取一次配置。修改后重新启动调用程序，使用新的 job ID，旧 ID 可能直接返回旧记录。常驻服务的掩码阈值或目标词上限变动后，需执行 `python -m dual_agent.service restart`。显式传入的 `--threshold` 或 Python `threshold` 优先于配置。测试其他设置可将环境变量 `DUAL_AGENT_CONFIG` 指向完整 JSON 文件，systemd 服务使用自己的启动环境。密钥仍使用原凭据机制。注册步骤、设备权限、运动回执检查和回退保护仍在代码中。

## 1. 快速运行

**当前默认使用同一个常驻视觉服务**。命令行与 Python 共享权重，详见 [服务管理与任务恢复边界](SERVICE.md)。首次部署也可用 `--backend inprocess` 单进程运行视觉任务。

在 Ubuntu 终端运行。已配置密钥时，`--brief` 默认使用 OpenAI GPT-6.3 Astra，推理强度为 high，会产生 API 调用和费用。离线使用请加 `--planner local`。

~~~bash
conda activate Robot_Agent
cd "$HOME/python_project/Fast_Practics_Agent_System/DualRobotAgent"
export MUJOCO_GL=egl
python -m dual_agent.config
python -m dual_agent sim --planner local --task reframe_sim --no-monitor
python -m assembly peg --mode scan
python -m tools.run_assembly --task ram --planner offline --allow-motion --no-monitor
~~~

完成 [Ubuntu 视觉环境配置](UBUNTU.md) 后，`doctor` 检查包、GPU 和文件存在性。`python -m dual_agent.service status` 查看实际服务。`python tools/verify_models.py` 用两个独立客户端调用同一个进程，检查权重复用、非空掩码、数据形状、有效量测保持和空洞补全。该测试使用官方公开样例，无需相机或控制器。

### 可选的混合调度

默认按照 `ALL` 中的固定流程执行。加 `--dynamic` 后，R 可以在组合技能和单步之间切换。需要相同结果且不用中途判断时优先用技能，E 在本地连续执行多个步骤。若只需要一次测量或深度检查，可以直接指定 `measure` 或 `check_depth`。示例使用本地规则，无需文本模型。

~~~bash
python -m dual_agent sim --task reframe_sim --sensor transient --dynamic --planner local --once
python -m dual_agent vision --task locate --sample 0 --target floor --threshold 0.35 --dynamic --planner local --once
~~~

若要由文本模型逐步选择，使用 `--dynamic --planner chat` 配合 `--task` 或 `--brief`，可能产生多次 API 调用。Python 的 `DualAgent.run()`、`simulate()` 和 `observe()` 均支持 `dynamic=True`，提供者由构造函数设置。

查看 `plan.choices` 中的决策和 `plan.steps` 中展开的步骤。例如先选 `preview` 再选 `reframe_sim`，E 会汇总测量和预检证据，随后只做必要的移动与验证。实际模型请求轮数见 `progress.reasoning.round`。具体约束、深度检查及恢复见[命令行手册](CLI_GUIDE.md#逐步动态规划)、[调度器](dual_agent/dynamic.py)和[逐步决策提示词](dual_agent/dynamic.md)。

## 2. 架构

~~~mermaid
flowchart TD
    A[任务描述或已注册任务] --> R[Reasoning Agent 选择任务级流程]
    R --> P[Plan 技能白名单与输入检查]
    P --> E[Execute Agent 本地调度与验收]
    E --> G[Progress Supervisor 核实阶段证据与剩余轮数]
    G --> F[分层恢复与只读工具筛选]
    F -->|结合反馈提出下一步尝试| R
    F -->|局部修复| E
    E --> S[模拟技能与设备端口]
    E --> V[只读视觉技能]
    V --> M1[SAM3 文本分割]
    V --> M2[LingBot-Depth 深度预测]
    M1 --> T[按实例计算几何证据]
    M2 --> T
    S --> L[SQLite 台账与反馈]
    T --> L
    L --> Q[验收结果或复核原因]
~~~

| 部件 | 文件 | 职责 |
|---|---|---|
| R | [reasoning.py](dual_agent/reasoning.py)、[提示词](dual_agent/reasoning.md) | 选择任务流程和下一步动作。工具故障时每次执行最多两次工具重选，试探建议单独计数 |
| 进度监督与恢复 | [supervision.py](dual_agent/supervision.py) | 按证据确认进展，诊断异常，记录重复失败，限制重试并给出下一步要求 |
| E | [execution.py](dual_agent/execution.py) | 校验计划、分配执行路径、保存证据；执行器本身不请求模型生成行动代码 |
| 可复用入口 | [system.py](dual_agent/system.py) | run 持续执行任务，simulate 和 observe 提供单次诊断结果，control 接收建议 |
| 视觉后端 | [vision_tools.py](dual_agent/vision_tools.py) | 本地权重加载、数据检查、实例分割、深度补全、相机坐标统计 |
| 本地技能 | [runtime.py](dual_agent/runtime.py)、[perception.py](dual_agent/perception.py) | 模拟流程的粗精判断、帧缓存、有限降级、预检和动作验收 |
| 设备端口 | [ports.py](dual_agent/ports.py)、[sim.py](dual_agent/sim.py) | 只提供模拟设备实现，模拟技能使用简单颜色标记，不消耗大模型推理 |
| 日志 | [journal.py](dual_agent/journal.py) | SQLite 任务状态、事件和写入去重，回执不明时阻止再次提交 |
| 测试 | [tests](tests)、[真实模型测试](tools/verify_models.py) | 逻辑与模型推理分开验证，常规测试不依赖 CUDA |

### 设计取舍

- R 在首次请求中估计完成任务所需的总轮数，第二次请求时复核。E 在每轮发送提示，剩余 10 轮及以内时严格催促。超出预计轮数仍继续执行。查看 [R 的轮数与本地技能计数](RECOVERY.md) 和 [优化工具的结果容差](ASTRA.md)。
- R 给任务级方案，E 用本地函数推进。移动和试探任务由 R 提出动作，E 本地处理预检、力反馈、回退和重算。工具异常时 E 指出缺失信息、下一次尝试和未奏效时的备选策略。
- 显式任务可以直接指定。自然语言请求优先复用已有工具。有明确能力缺口时可设计公式、Python 算法或模拟运动策略，E 对公式按单次 100 ms 判断，对 Python 按相似输入的历史速度判断。SAM3 和 LingBot-Depth 仅监测耗时。详见 [分类计时与优化规则](ASTRA.md)。
- 真实感知与模拟控制隔离。真实掩码、估计深度和三维统计都不会触发机械臂动作。无 JAKA、Piper 的 SDK 写入、人工协作许可、自动重启或外部通知渠道。

## 3. 视觉任务的执行流程

以“分割并定位地面”为例。

1. 指定任务、图像来源与 `--target floor`。目标词作为 SAM3 输入，R 不为目标生成坐标。系统检查可用输入。只有 RGB 时只允许分割。
2. R 选择 `locate` 时执行 `segment → refine → project`。自建工具复用需要的前置步骤，Python 计算运行在单独的 Linux 隔离进程。
3. E 验证帧、单位、相机内参，记录输入指纹和 job。真实视觉仅可访问给定的本地文件或调用方传入的数组。
4. SAM3 从 `model/sam3/` 加载 Transformers 版 `model.safetensors`、分词器和配置。输出每个实例的掩码及分数，保留实例分离。目录中的 `sam3.pt` 为另一种权重格式，本后端不需要同时加载。
5. LingBot-Depth 从 `model/lingbot-depth/model.pt` 加载官方 MDM。RGB 转为 0–1 张量，原始深度统一为米，缺失处送入 0，K 按图像宽高归一化。保留完整预测，另生成仅填原始空洞的融合结果。
6. 对每个实例分别使用原始和融合深度反投影，取有效三维点的逐轴中位数。无匹配或证据不足返回 REVIEW_PENDING，不合并多个目标的中心。
7. 写入 `runs/vision.sqlite`、`runs/<job>/report.json` 和 `evidence.npz`。正常结果为 OBSERVED，代表产生观测，不能解释为物理任务成功。

若工具异常，先做局部恢复再继续独立阶段。降级为 DEGRADED，工具仍不可用时为 WAITING_FOR_INPUT。自主入口先尝试恢复，再原地等待新条件或建议。单次诊断流程可以在修复后加 `--resume --job 原任务ID`，详见[恢复说明与实测](RECOVERY.md)。

### 单个工具与自己的数据

~~~bash
python -m dual_agent vision --task segment --sample 0 --target floor --threshold 0.35
python -m dual_agent vision --task depth --sample 0
python -m dual_agent vision --task locate --sample 0 --target floor --threshold 0.35
~~~

~~~bash
python -m dual_agent vision --task segment --rgb scene.png --target "box"
python -m dual_agent vision --task locate --rgb scene.png --depth depth.png --K K.txt --units-per-m 1000 --target "box"
~~~

后两条需换成自己的文件。输入 RGB 和深度必须同步、去畸变并对齐到同一像素网格。`K.txt` 是三行三列的像素内参，形如 `[[fx,0,cx],[0,fy,cy],[0,0,1]]`，用空格分隔、不含方括号。深度为毫米 PNG 用 1000，米制浮点 .npy 用 1。提供绝对路径或相对于工作目录的路径。没有有效原始深度时不做补全。单张图像无法建立可靠的机器人基座位姿。

服务端使用 CUDA，客户端默认 auto。如需显式选择不同设备或模型目录，先停止服务并使用 `--backend inprocess`。避免重复占用显存。分割默认阈值 0.5，阈值只用于候选筛选。`--job` 可指定唯一 ID，重复 ID 同一输入返回历史状态，不重复执行；不同绑定拒绝复用。更换权重后重启服务并使用新的任务 ID。

### 给其他程序或 Agent 调用

~~~python
from dual_agent.system import DualAgent
from dual_agent.vision_tools import RGBD

agents = DualAgent(device="auto")
frame = RGBD.sample(0)
observation = agents.observe(frame, brief="三维定位", target="floor", threshold=0.35)
print(observation["status"], observation["objects"])
# 显式调用深度工具，复用已经加载的模型
depth = agents.observe(frame, task="depth")
print(depth["evidence"])
~~~

相机程序可以构造 `RGBD(rgb_uint8, depth_float_m, K_pixels)`。只有 RGB 时使用 `RGBD(rgb_uint8,None,None)` 和 `task="segment"`。不要在执行中修改数组。不同终端命令和新建的 DualAgent 默认复用同一服务。大批量输入应管理结果留存，默认每项真实视觉任务都会保存 NPZ。

| NPZ 字段 | 说明 |
|---|---|
| masks、scores | SAM3 的 N×H×W 布尔掩码及 N 个分数 |
| depth_raw_m | 输入深度，保留原始无效值 |
| depth_predicted_m | 深度后端预测，默认使用 LingBot，实际方法见 progress.methods |
| depth_interpolated_m | 仅在本地插值降级时出现，与模型预测分开 |
| filled、depth_fused_m | 来自模型的像素掩码，以及仅在原始无效处采用预测的深度 |
| intrinsics | 以像素计的原始内参 |

字段由请求决定。可用 `numpy.load(path,allow_pickle=False)` 读取。`median_raw_camera_m` 与 `median_fused_camera_m` 是相机系可见表面统计值，既没有手眼外参也没有碰撞信息。raw_pixels 很少时，尤其要检查估计占比与遮挡。

## 4. 模拟运动路径

~~~bash
python -m dual_agent sim --task inspect
python -m dual_agent sim --task preview
python -m dual_agent sim --task reframe_sim
python -m dual_agent sim --task reframe_sim --split
python -m dual_agent sim --task reframe_sim --occupied
~~~

R 可以自主选择 `reframe_sim` 和 `probe_sim`。虚拟相机有四个离散视角。系统观察标记、计算候选视角、复用同帧测量、验证质量和预检票据，再提交给模拟器。整段模式在本地检查各路点，拆分模式每段重拍并验证目标；最终另取新帧核对是否居中。`VERIFIED_SIM` 只代表仿真检查通过。

`--fault lost` 等故障注入测试请指定独立 `--runs` 目录。结果不明的写入会在该模拟数据库中保持锁定，后续任务转 RECONCILE。`WAIT_HANDOFF`、`SAFETY_HOLD`、`BLOCKED`、`REVIEW_PENDING` 分别代表等待交接、保护暂停、缺少条件和待复核。默认进程保持等待。仅诊断参数 `--once` 会返回当前快照和退出码 2。

真实硬件迁移应新建品牌适配器，逐层验证传感器同步、单位、外参、受控轨迹、独立保护链路和结果验收。当前离散 slot 仅用于测试，不能映射到厂商运动命令。

## 5. 可选的文本规划器

默认 `auto` 在项目根目录存在 `api_key.txt` 时使用官方端点和指定模型，否则使用本地规则。`--planner local` 强制使用本地规则。显式 `--planner chat` 支持 `DUAL_CHAT_URL`、`DUAL_CHAT_MODEL` 与独立的 `DUAL_CHAT_KEY`。项目文件密钥只给官方 HTTPS 端点使用。API 请求可能包含任务、工具签名、数值摘要、人工建议、设计和修复上下文。图片与深度数组留在本地。敏感内容应从任务和建议中移除。详见 [ASTRA.md](ASTRA.md)。

## 6. 环境与来源

仿真依赖见 [requirements-sim.txt](requirements-sim.txt)，包含视觉功能的完整版本见 [requirements-ubuntu.txt](requirements-ubuntu.txt)。第三方推理代码与模型权重需按 [Ubuntu 复现指南](UBUNTU.md) 单独准备。

- [SAM3 Transformers 文档](https://huggingface.co/docs/transformers/model_doc/sam3) 对应本地文本分割后端。
- [LingBot-Depth 官方代码](https://github.com/robbyant/lingbot-depth/tree/f3a237e434ae987bc38281476d6cfb5df3e4d739) 提供 MDM 和示例数据。使用前请核对本地模型和仓库随附的许可条件。
