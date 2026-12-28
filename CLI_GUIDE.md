# DualRobotAgent 命令行参数手册

适用于 [dual_agent/__main__.py](dual_agent/__main__.py) 的 `main(argv=None)`。以下命令均在 `DualRobotAgent/` 目录、已安装依赖的 Python 环境中执行。

## 运行参数的默认值

见 [config.json](config.json) 和 [配置说明](README.md#参数配置)。修改对应项的 `value` 后运行 `python -m dual_agent.config` 校验，再启动新任务。本手册中的数值是随项目提供的初始值。显式 `--threshold` 优先于配置。人工提问次数由 `mission.max_questions` 决定，设为 0 仍会等待新条件或建议。需要单次结果可加 `--once`。

## 快速选择

| 我想做什么 | 命令 |
|---|---|
| 查看所有参数 | `python -m dual_agent --help` |
| 检查依赖、CUDA 和模型文件 | `python -m dual_agent doctor` |
| 快速检查虚拟工位 | `python -m dual_agent sim --task inspect --once` |
| 离线执行自然语言仿真任务 | `python -m dual_agent sim --brief "根据力反馈试探接触位置" --planner local` |
| 使用内置样本做视觉定位 | `python -m dual_agent vision --sample 0 --task locate --target floor --once` |
| 查询任务进度 | `python -m dual_agent status --job demo-touch` |

**想在仿真中给 Agent 提建议，请保留默认持续运行模式，指定 `--job`，等任务进入 `PAUSED` 后在第二个终端发送建议。** 详见[双终端示例](#双终端示例)。

## 1. 如何读这段 argparse 代码

- `main(argv=None)` 默认读取命令行参数。程序内部也可以调用 `main(["sim", "--task", "inspect", "--once"])`。
- `ArgumentParser(description=...)` 创建解析器，说明文字会出现在帮助页。`parse_args(argv)` 解析后生成 `args`，如 `--contact-slot` 对应 `args.contact_slot`。
- `mode` 是必填位置参数，每条命令只能选择一个。其他参数以 `--` 开头。
- `choices` 限制取值，`type` 负责转换类型，`default` 指定省略时的值。`type=Path` 只转换为路径对象，文件是否存在由后续代码检查。
- `action="store_true"` 表示布尔开关，省略为假，写出为真。例如写 `--once`，无需追加 `True`。
- `add_mutually_exclusive_group()` 让 `--task` 和 `--brief` 互斥。入口代码进一步要求 `sim` 和 `vision` 必须二选一。

## 2. mode 运行模式

| 取值 | 作用 | 需要的参数 |
|---|---|---|
| `doctor` | 输出 Python、依赖版本、CUDA、GPU 和关键文件大小 | 无需任务 |
| `sim` | 在合成图像和模拟力反馈构成的虚拟工位执行任务，不控制真机 | `--task` 或 `--brief` |
| `vision` | 对内置样本或外部图像执行本地视觉推理 | 任务及图像输入，部分任务还需目标词和深度 |
| `status` | 读取指定任务的当前状态 | `--job` |
| `advise` | 向等待建议的任务提交一条提示 | `--job` 和 `--advice` |

这五种模式共用一个参数解析器。命令能通过解析，不代表每个参数都会生效。例如 `sim --advice "…"` 不会投递建议，只有 `advise` 分支会读取 `--advice`。

## 3. 任务、规划和执行方式

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--task` | 未指定 | 直接选择下表中的预定义任务 |
| `--brief` | 未指定 | 用自然语言描述目标，交给规划器处理 |
| `--planner` | `auto` | 选择处理 `--brief` 的规划器，支持 `auto`、`local`、`chat` |
| `--dynamic` | 关闭 | sim 或 vision 按证据选择组合技能或单步，优先复用技能，默认保持原流程 |
| `--once` | 关闭 | 调用一次 `executor.execute()`，输出本次执行快照后退出 |
| `--job` | 新任务自动生成 | 指定任务 ID。查询、建议和恢复时使用原 ID，新实验建议换一个 ID |
| `--runs` | `DualRobotAgent/runs/` | 保存任务状态与运行记录的目录。跨终端操作必须指向同一目录 |
| `--resume` | 关闭 | 恢复符合条件的未完成只读视觉任务，需用 `vision --job 原ID` 并保持原任务和输入一致 |
| `--advice` | 未指定 | 给暂停任务的非空短建议，UTF-8 编码最多 384 字节，每次只允许一条待处理建议 |

### 可选任务

| 模式 | `--task` | 执行内容 |
|---|---|---|
| sim | `inspect` | 测量并检查观测质量 |
| sim | `preview` | 测量并检查候选视角，不执行视角移动 |
| sim | `reframe_sim` | 测量、移动到候选视角、验证画面 |
| sim | `probe_sim` | 测量、执行模拟探触、验证回撤 |
| vision | `segment` | 根据目标词进行分割 |
| vision | `depth` | 优化深度图 |
| vision | `locate` | 分割、按需优化深度并投影到三维空间 |
| sim | `measure` | 仅在动态模式下单独测量。不会移动或试探 |
| vision | `check_depth` | 仅在动态模式下单独统计有效与缺失深度像素，不运行视觉模型 |

### 如何选择规划器

- `auto` 在项目根目录存在 `api_key.txt` 时选择官方模型服务，否则使用本地规则。**使用 `--brief` 时可能产生 API 费用。**
- `local` 强制使用本地规则。离线测试可显式指定 `--planner local`。
- `chat` 需要 `--brief` 或 `--dynamic`。可通过 `DUAL_CHAT_URL`、`DUAL_CHAT_MODEL`、`DUAL_CHAT_KEY` 配置聊天服务。详见 [ASTRA.md](ASTRA.md)。

CLI 指定 `--task` 时直接绑定任务目标，默认走本地决策。显式组合 `--task --dynamic --planner chat` 才会让模型逐步选技能。`--planner` 控制任务规划，`--backend` 控制视觉模型在哪里运行，两者独立。

### 逐步动态规划

`--dynamic` 控制技能和单步的选择，`--once` 控制是否跳过外层等待。默认仍走固定流程。混合模式保留原有任务验收标准，R 在都能满足目标且无需中间判断时优先选组合技能。E 在本地展开，复用已有结果。只有一个合法选项时由 E 自动推进。模型提示词见 `dual_agent/dynamic.md`。

1. 自然语言请求使用 `mode=route_dynamic`。同一回复决定目标和首次选择，`{"choice":"locate"}` 默认执行完整定位，`{"choice":"locate","first":"segment"}` 则先做分割，看完反馈再决定。首选项必须来自 `initial[目标]`。指定 `--task` 可跳过目标路由。
2. 后续请求使用 `mode=choose_step`。E 给出 `skills`（组合技能和还需执行的步骤）、`steps`（单步）、`allowed`、`recommended`、累计历史及 `evidence`。R 返回一个 `choice`，按原协议另附轮数估算。选择 `preview` 可一次拿到测量和预检证据，随后选 `reframe_sim` 只执行剩余必要步骤。预检票据仍须在提交前重新核验。
3. `--task measure` 允许只做仿真测量，`--task check_depth` 可只统计深度覆盖。已有的 `segment` 和 `depth` 可分别单独分割和预测深度。投影需要掩码及深度证据，运动仍需要现场状态、权限、预检和回执。不可把含依赖的动作直接当作独立命令。

~~~bash
python -m dual_agent sim --task measure --dynamic --once --planner local
python -m dual_agent vision --sample 0 --task check_depth --dynamic --once --planner local
python -m dual_agent sim --task reframe_sim --slot 0 --dynamic --once --planner local
python -m dual_agent sim --task reframe_sim --sensor transient --dynamic --once --planner local
python -m dual_agent sim --brief "调整视角让目标居中" --dynamic --planner chat --once
~~~

最后一条可能产生 API 费用。Python 示例为 `DualAgent(planner="local").simulate(task="reframe_sim", dynamic=True)`。Python 下如需模型，可在创建 DualAgent 时指定 planner="chat" 或注入 provider。

- 仿真任务先测量。可重新测量、增加质量检查或预检。重拍会使旧帧缓存失效。居中时可以跳过移动，仍需 verify_frame。inspect 和 preview 保持只读。probe_cycle 内部继续处理试探建议、力反馈和成对回退，完成后须 verify_return。
- 视觉分割和补深度可换序。check_depth 统计整帧无效深度数。locate 确认无空洞时允许用原始深度直接投影，此时没有 depth_predicted_m。缺失深度时须先尝试 refine。预测失败允许保留部分几何结果，不能据此宣告成功。depth 任务始终需要 refine。单张视觉输入不触发模拟运动。
- 新建工具与 ToolPlan 仍按工具来源及计算契约执行。模型不能直接提交步骤数组。每次执行最多 12 次调度选择（整套技能占一次），和轮数估计、命令上限及局部恢复预算分别统计。非法决策停止本次调度，仿真返回 BLOCKED，视觉保存可用证据并返回 WAITING_FOR_INPUT。持续运行模式下可能等待建议。
- `plan.choices` 记录调度选择，`plan.steps` 是展开后实际下发的步骤。事件 `step_choice` 记录候选、类别与来源（route / chat / local / forced），`step_dispatch` 将步骤关联到选择。验收结果看 `progress.completed`，实际 R 请求次数看 `progress.reasoning.round`，不等于步骤数量。组合探触技能自行完成本地力反馈循环。异常恢复、补充建议和工具设计仍可能额外请求模型。切换固定与动态模式请换 job，视觉续跑须保持原模式和输入。

### --once 到底执行几次

| 调用方式 | 入口 | 任务暂时无法推进时 |
|---|---|---|
| 省略 `--once` | `executor.run()` | 尝试恢复，必要时进入 `PAUSED` 等待新条件或建议 |
| 添加 `--once` | `executor.execute()` | 返回本次诊断快照，进程退出，不持续等待建议 |

一次 `execute()` 可以包含多个工具调用和仿真动作。`--once` 不限定模型推理次数或机器人动作数。对 `sim` 和 `vision`，入口收到 `VERIFIED_SIM` 或 `OBSERVED` 时返回退出码 0，其他结果返回 2。

## 4. 仿真参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--split` | 关闭 | 默认允许将经过检查的多段路线合并提交。开启后每次只能提交到相邻槽位的移动，便于观察分步执行 |
| `--slot` | 3 | 视觉目标居中的槽位，取 0～3。它不设置工位起点 |
| `--contact-slot` | 自动计算 | 隐藏的模拟接触位置，取 0～3。默认取 `slot - 1`，当 `slot=0` 时取 1 |
| `--sensor` | `normal` | 设置模拟相机条件。给暂停的仿真任务发送建议时也可修改 |
| `--occupied` | 关闭 | 将工位设为已占用，测试动作被阻止时的行为 |
| `--fault` | 无 | 注入一种模拟故障，检查异常处理和状态核对 |

### --sensor 相机条件

| 取值 | 模拟效果 |
|---|---|
| `normal` | 目标可见，目标区域有深度 |
| `partial` | 部分目标区域缺失深度 |
| `bad_depth` | 目标可见，全部深度无效 |
| `dim` | 降低目标亮度 |
| `empty` | 画面中没有目标，也没有有效深度 |
| `ambiguous` | 增加第二个同色候选目标 |
| `transient` | 首次采集深度无效，后续恢复 |

### --fault 故障注入

| 取值 | 模拟效果 |
|---|---|
| `timeout` | 提交动作后抛出超时异常 |
| `lost` | 动作已执行，返回结果未知 |
| `false_ack` | 返回完成回执，但工位没有实际移动 |
| `blocked` | 路径预检不通过 |
| `changed` | 预检后场景版本变化，原凭据失效 |
| `interrupted` | 移动途中从槽位 1 继续前进时模拟工位异常，动作中断 |

故障测试建议使用独立的 `--runs` 目录。结果不明的操作可能在模拟数据库中保留锁定状态，影响同目录后续任务。

```bash
python -m dual_agent sim --task reframe_sim --split --slot 3 --once
python -m dual_agent sim --task reframe_sim --fault lost --runs runs/test-lost --once
```

## 5. 视觉输入与模型参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--model-root` | 环境变量 `ROBOT_MODEL_ROOT`，否则项目根目录下的 `model/` | 本地模型权重根目录，也供 `doctor` 检查 |
| `--backend` | `service` | `vision` 默认使用本地常驻服务，`inprocess` 在当前进程加载视觉模型 |
| `--device` | `auto` | 视觉模型计算设备，可选 `auto`、`cuda`、`cpu`。已有服务的设备设置见 [SERVICE.md](SERVICE.md) |
| `--sample` | 未指定 | 使用内置 LingBot 样本，编号 0～7。不能与 `--rgb`、`--depth`、`--K` 混用 |
| `--rgb` | 未指定 | 外部彩色图路径。不使用 `--sample` 时必填 |
| `--depth` | 未指定 | 与彩色图对齐的深度图路径，搭配 `--K` 使用 |
| `--K` | 未指定 | 3×3 相机内参矩阵文本文件，参数名中的 K 必须大写 |
| `--units-per-m` | 1000 | 外部深度图每米对应的原始单位数，须为有限正数。原始值除以此数得到米，毫米输入用 1000 |
| `--target` | 未指定 | SAM3 分割目标词，如 `floor`。也可在 `advise` 中修正暂停视觉任务的目标词 |
| `--threshold` | 0.5 | 分割候选筛选阈值，严格大于 0 且小于 1 |

### 外部文件怎么搭配

| 任务 | 必需参数 |
|---|---|
| `segment` | `--rgb`、`--target` |
| `depth` | `--rgb`、`--depth`、`--K` |
| `locate` | `--rgb`、`--depth`、`--K`、`--target` |

使用 `--sample` 时，样本提供图像、深度和内参。`segment` 与 `locate` 仍需要 `--target`。以下第二条命令中的路径请替换为实际文件。

```bash
python -m dual_agent vision --task depth --sample 0 --once

python -m dual_agent vision --task locate --target floor \
    --rgb data/rgb.png --depth data/depth.png --K data/intrinsics.txt \
    --units-per-m 1000 --threshold 0.5 --once
```

## 双终端示例

**终端 1** 启动仿真并保持运行。这里用空画面模拟观测缺失，方便测试等待人工建议的流程。请使用未用过的任务 ID。

```bash
python -m dual_agent sim --brief "根据力反馈试探接触位置" \
    --planner local --sensor empty --job demo-touch
```

**终端 2** 进入同一项目目录，先查询状态。

```bash
python -m dual_agent status --job demo-touch
```

等状态为 `PAUSED` 且没有待处理建议时，发送提示，并把模拟相机恢复为部分深度可见。

```bash
python -m dual_agent advise --job demo-touch \
    --advice "画面已更新，请结合当前方向和力反馈继续" --sensor partial
```

如果只想提供文字，省略 `--sensor partial` 即可，模拟画面条件会保持原样。任务处于 `RUNNING` 时不能插入建议，文字也不能解除保护状态或替代未确认的执行回执。若终端 1 指定了 `--runs`，终端 2 的两条命令都要指定相同目录。

## 源码索引

- [命令入口与参数校验](dual_agent/__main__.py) · [规划器与视觉任务](dual_agent/reasoning.py) · [仿真任务定义](dual_agent/runtime.py)
- [虚拟工位与故障注入](dual_agent/sim.py) · [任务暂停和人工建议](dual_agent/autonomy.py) · [视觉数据加载](dual_agent/vision_tools.py)
- [自主执行说明](AUTONOMY.md) · [任务恢复说明](RECOVERY.md)
