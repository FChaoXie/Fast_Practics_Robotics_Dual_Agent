# GPT-6.3 Astra High 与按需扩展

## 当前接入方式

项目根目录的 `api_key.txt` 保存单行项目密钥。文件已加入忽略清单，本机权限为 0600。项目文件密钥仅用于 OpenAI 官方 HTTPS 接口。使用 Chat Completions 的 `model="gpt-6.3-astra"`、`reasoning_effort="high"` 与 `store=false`。参数可查阅 [官方模型说明](https://developers.openai.com/api/docs/models/gpt-6.3-astra) 和 [推理指南](https://developers.openai.com/api/docs/guides/reasoning)。

- `--brief` 默认通过 `auto` 选择模型，配置文件存在时使用 Astra High，无文件时走本地规则。`DualAgent()` 的默认规划器也采用此策略。常规 CLI 显式 `--task` 直接选择内置流程。
- `--planner local` 或 `DualAgent(planner="local")` 使用本地规则。历史工具库仍可复用已有工具，若需要重新准备依赖，可能访问 PyPI。
- 显式 `--planner chat` 可以使用独立环境变量指定兼容服务。该服务只读取 `DUAL_CHAT_KEY`，不会收到本项目密钥。自然语言规划异常时，自主任务入口可以尝试本地已注册流程。
- 模型请求会产生 API 费用。输入包含任务、动作反馈摘要、已有工具签名、补充建议和设计修复信息。完整图像、深度图和点云在本地计算。任务记录、生成程序和版本保存在本地。

~~~bash
conda activate Robot_Agent
cd /home/casia/python_project/Fast_Practics_Agent_System/DualRobotAgent
python -m dual_agent vision --sample 0 --target floor --threshold 0.35 --brief "计算目标掩码的像素外接框宽高比"
python -m dual_agent sim --brief "在模拟工位按 0、2、1、3 的顺序搜索接触位置，接触成功后回退并结束"
~~~

## 何时允许创建工具

[规划器](dual_agent/reasoning.py) 先查相同任务的已验证缓存，然后向 R 提供当前领域的内置能力和最多 12 个可复用数据工具的签名。模拟运动策略仅按相同任务与输入能力复用。创建过程由 [准入与性能判断](dual_agent/creation.py) 和 [工具校验器](dual_agent/toolmaking.py) 约束。

**路径一，缺少能力**

R 需要说明现有功能缺什么，并给出具体输出字段。例如以下回复请求补充统计检验。

~~~json
{
  "choice": "create_tool",
  "estimated_rounds": 2,
  "basis": "missing",
  "requires": ["w_stat", "p_value"],
  "reason": "现有图像工具可提供红通道像素，缺少正态性检验统计量和显著性概率。"
}
~~~

E 对比已知输出和工具签名。已有结果能覆盖需求、缺少理由、仅返回 review 或以提速为由自行申请的请求，均不会直接进入新建流程。公式优先。Python 工具可用函数、循环、类、矩阵算法及包。R 对任务语义和字段名的理解仍会影响判断，名称相同、单位不同的测量需要区分输出名。

**路径二，测得重复性能瓶颈**

E 按工具的实际实现选择计时规则。下表是 [latency.py](dual_agent/latency.py) 里的默认值。它们只决定是否申请性能优化或如何记录耗时。调用超时限制保持原状。

| 对象 | 默认参考值 | E 的处理 |
|---|---|---|
| 自建公式 | 每次计算 100 ms | 同一版本连续 3 批达到或超过阈值才申请优化 |
| 隔离执行的 Python 算法 | 1 秒和历史中位数的 2 倍取较大值 | 分输入规模比较，连续 3 批达到或超过动态阈值才申请优化 |
| SAM3 | 2 秒 | 只监测分割阶段，超出参考值也不申请创建工具 |
| LingBot-Depth | 1 秒 | 只监测深度阶段，超出参考值也不申请创建工具 |
| 运动、路径控制和回合反馈 | 无 | 不参加速度优化和重复跑分 |

**计时范围**　一次实际调用处理一批数据，E 单独累计 `compute` 时间，再除以这一批中的调用次数，每批只记一次样本。输入整理、获取掩码、深度补全、提取坐标和模型设计时间均不计入申请判定。比如一批有 20 个实例，每个计算 8 ms，整批计算共 160 ms，按 8 ms 判断。用 SAM3 掩码计算宽高比时，只有宽高比计算参与公式计时。

**Python 基线**　按工具版本和每次计算的平均数组字节数分组。分组为无数组、至多 1 MiB、超过 1 MiB 且至多 16 MiB、超过 16 MiB。每组首次成功执行不计入，减少首次准备依赖的干扰。之后用最近 8 批中的前 5 批建立中位数基线，再判断最后 3 批。进程启动、数据传递和导入库等固定开销包含在 Python 单次时间内。例如基线为 1.5 秒，阈值为 3 秒。工具稳定运行在 1.5 秒不会触发优化。

**申请频率**　每个版本最多申请一次。相同输入来源和输出字段集合在同一工具库中跨版本共享 24 小时的申请间隔。从发起优化请求时计时，即使候选未通过也生效。能力缺失时创建工具和运行报错后的修复仍可独立进行。记录保存在 `generated_tools/profile.sqlite`，旧版本已发起的申请继续有效，旧的连续慢调用计数不沿用。

**替换标准**　满足条件后才请 R 设计候选。E 对同一批输入执行 3 组新旧对照，每次逐行、逐字段比较本次任务的初始输出。全部通过且新版中位耗时至少缩短 20% 才写入缓存，供后续调用。这一步比较整批本地耗时，包括同样的输入整理过程。其余情况继续使用原版。

**查看记录**　`tool_result` 事件记录整批耗时 `elapsed_ms`、计算耗时 `compute_ms` 与每次计算均值 `per_call_ms`。开启模型且工具参与评估时，`tool_latency` 说明分组、判定和可用的基线及门槛。`decision=optimize` 表示本次获得申请资格。`already_attempted` 和 `cooldown` 分别表示此版本已申请过和跨版本间隔未到。视觉阶段另见 [常驻模型耗时](SERVICE.md)。

### 如何判断结果一致

[计算工具比较函数](dual_agent/creation.py) 要求输出非空、行数相同、对应行的字段名集合相同、每个数都是有限值。逐项使用 `math.isclose` 比较，允许的最大差值为下式。

~~~text
abs(x - y) <= max(1e-6, 1e-4 * max(abs(x), abs(y)))
~~~

相对容差从 `1e-6` 调至 `1e-4`（0.01%），绝对容差从 `1e-8` 调至 `1e-6`，均放宽 100 倍。绝对容差使用各输出字段的原始单位。以 100 为基准，100.005 能通过，100.02 超差。接近零时，0 与 0.0000008 能通过。任何一项超差都保留原工具，任务继续。`tool_gate` 事件记录本次容差，`tool_optimization_skipped` 的 `numerical_mismatch` 记录出错版本和对照次数。这项检查只对当前样本生效，不能证明算法在其他输入上等价。它不改变运动、力觉、视觉测量或任务完成标准。

## 执行边界

- [工具设计提示词](dual_agent/tool_builder.md) 和 [主提示词](dual_agent/reasoning.md) 分别服务于实现与规划。表达式可用已有原语。Python 工具提供 `compute(s, a)`，其中 s 是标量字典，a 是 NumPy 数组字典。输出为 1 至 32 个具名有限数值。代码上限 24576 字节，输入数组总量上限 512 MiB。
- [工具运行器](dual_agent/worker.py) 使用 Robot_Agent 的 Python 3.10，在 Ubuntu / WSL 里启动 Bubblewrap。每次调用独立进程，清空父进程环境，只挂载解释器、库、运行代码和当前输入。运行时限制网络、进程创建和系统调用，CPU 14 秒、墙钟 22 秒、地址空间 3 GiB。隔离初始化失败时返回工具错误。全新机器可先运行 `python tools/setup_worker.py`，使用 Ubuntu 仓库软件包和本机 apt 索引中的校验值。
- 依赖由 E 通过 pip 从 PyPI 解析公开二进制 wheel，支持包名或精确版本。已有兼容包直接复用，新增依赖固定版本和 SHA-256 后安装至 `$CONDA_PREFIX/share/dualrobot-tools/<依赖标识>/site/`，对应目录的 `lock.txt` 保存版本和摘要。没有创建虚拟环境。无法兼容已有包、需要源码编译或超出依赖数量上限时，返回错误供 R 修正。
- 真实相机输入可通过 `rgb`、`segment`、`raw_depth`、`depth`、`locate` 进行本地图像分析。`state`、`force` 对应模拟工位。纯计算工具失败时可以修订实现，再用相同数据计算。计算成功不代表物理动作完成。
- `route` 定义模拟视角的分段步长和下个位置。`motion` 定义模拟接触试探的搜索次序，可用上次法向、侧向反馈与已尝试位置选择新候选。策略返回数值建议，E 检查有效位置、运动能力和当前状态，负责提交、采样、回退及核对回执。策略只有通过模拟执行验证后才进入复用库。当前仍没有接入 JAKA 或 Piper 真机，也没有开放生成代码直接连接设备的接口。

## 本机验证

| 实验 | 结果 |
|---|---|
| [真实模型轮数估计](runs/astra-rounds-d248ae93/summary.json) | 模拟力觉任务首轮预计 4 轮，第二轮确认，第三轮完成并退回。后两轮均收到严格催促 |
| [真实模型生成公式](runs/astra-formula-831a1d9f/summary.json) | 合成图像的红色通道最大值减绿色通道均值为 93.5 |
| [真实模型生成 Python](runs/astra-stats-b4e1d711/summary.json) | 自动准备 SciPy 1.15.3，Shapiro-Wilk 统计量约 0.955129，p 值约 0.020617，第二次复用 |
| [真实模型设计运动策略](runs/astra-motion-a4f485b3/summary.json) | 虚拟工位按新策略先尝试 0 再尝试 2，4 次提交，回退完成 |

以上实测使用合成输入，运行产物位于本机 runs。`python -m unittest discover` 运行离线回归测试，覆盖准入、隔离、策略约束和基准对比。重新运行以下任一命令会调用真实 API。

~~~bash
python tools/verify_astra.py formula
python tools/verify_astra.py stats
python tools/verify_astra.py motion
python tools/verify_astra.py rounds
~~~
