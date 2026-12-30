# Fast Practics Multi Agent

面向多机械臂的任务执行框架。任务只描述目标、输入和验收规则。R 生成完整大纲和步骤，E 绑定设备、执行、取证、恢复，C 根据历史轨迹提出改进建议。三个角色都使用同一套工具规格。结构化任务优先在本地执行，在线模式在需要规划、补充验收、恢复或任务后复盘时请求模型。需要完全离线时选 `--planner local`。

本项目依据重构手册独立实现。旧 GitHub 项目的执行器、脚本、资产和测试没有复制进来。当前交付覆盖离线执行、真实 MuJoCo 渲染和一组真机适配器。尚未进行现场真机验收。

[自主执行与使用示例](docs/autonomy.md) · [运动检查与自动核实](docs/motion_feedback.md) · [主动观察和抓放](docs/manipulation.md) · [任务后复盘](docs/critic.md)

## 先运行一个会自行恢复的任务

本机在项目根目录运行 `./run.sh` 即可。它自动选择 Anaconda 的 `$HOME/anaconda3/envs/Robot_Agent/bin/python`，并在进程内加载本项目的 `.vendor/` 依赖。无需先激活环境，也不依赖其他 Conda 环境的包。本次安装受工作区写入权限限制，单独运行 `conda activate Robot_Agent` 不会加载这份项目依赖。自定义脚本请用 `./run.sh python 脚本.py`。

```bash
cd /media/casia101/28A65E74A65E430C/python_project/Fast_Practics_Multi_Agent
./run.sh doctor --platform piper
./run.sh run --platform replay --task check_part_depth --planner local
```

第一条项目命令只读取 PiPER 工位和本地依赖信息。第二条完全离线。

预期结果为 `SUCCEEDED`。第一次取图缺少深度，E 自动切到 `alternate`，测到 48 个有效像素和约 0.400 m 深度。整个过程只规划一次，采集两次，零次动作。可打开[本次实测报告](docs/replay_example.html)查看逐步记录。

本机项目依赖包含 MuJoCo。以下任务使用离屏渲染，`feedback.json` 在模拟器内调节夹爪并独立核对开度。

```bash
./run.sh run --platform mujoco --task check_part_depth
./run.sh run --platform mujoco --task check_fixture_depth
./run.sh run --platform mujoco_dual --task examples/dual_observe.json
./run.sh run --platform mujoco --task examples/feedback.json
./run.sh python -m unittest discover -v
```

### 检查或迁移运行环境

本机的 Linux x86_64、CPython 3.10 环境已配好。以下命令分别检查项目的 68 个包、检查两个模型的所有文件、用样例做真实推理。均不连接机械臂和相机。

```bash
bash tools/install_robot_agent.sh --python "$HOME/anaconda3/envs/Robot_Agent/bin/python" --check --bundled
./run.sh python tools/download_weights.py --check
./run.sh python -m tools.check_vision
```

如要在另一台同平台机器上独立安装，保留项目的 `.vendor/wheels/`、`.vendor/lingbot-depth/` 和有权限使用的 `models/`。这些目录不会随 Git 自动复制。请勿复制密钥。以下命令适用于新建的空环境，会将依赖写入目标环境。当前机器不需要重新安装。

```bash
conda create -n Robot_Agent python=3.10 pip
conda activate Robot_Agent
bash tools/install_robot_agent.sh --python "$CONDA_PREFIX/bin/python" --offline
python -m harness doctor --platform piper
```

只有源码时可省略 `--offline` 从 PyPI 安装锁定版本，再按[模型说明](docs/learned_vision.md)安装权重和 MDM 源码。其他 Python 环境可通过 `HARNESS_PYTHON` 显式指定。未指定且本机项目依赖缺失时，启动器会依次尝试旧的 `lerobot` 和系统 Python。只需核心功能时可用 `python -m pip install -e .`。

## 同一个入口切换工位

| 平台 | 设备 | 主要用途 |
|---|---|---|
| `sim` | 6 轴、7 轴各一条，固定相机与腕机 | 内存状态与合成帧，验证编排。关节与笛卡尔状态相互独立 |
| `replay` | 零臂，两路输入 | 复现缺深度、换机和续行，可换成录制的 NPZ |
| `mujoco` | 演示六轴臂、夹爪、俯视相机 | 动力学、图像、深度、位姿和反馈 |
| `mujoco_dual` | 6 轴与 7 轴双臂、双腕机、固定相机 | 异构资源和视角切换 |
| `piper_left` | 左 PiPER、左腕 Gemini 305、固定 D435i | 单臂部署，`gemini305` 指向左腕 |
| `piper` | 左、后 PiPER，两台 Gemini 305，一台 D435i | 实际工位的双臂配置，SDK 在首次访问设备时加载 |

`--platform` 也可直接给工位 JSON 路径。切换平台无需修改规划器或任务。当前 116 个名称均可搜索，含别名。双臂 PiPER 有 113 项满足静态依赖，单臂有 112 项。双臂胶囊检测需要两条臂，虚拟接触技能 `probe_sim` 只供仿真使用。按作用检查跨工位覆盖可用 `./run.sh catalog --platform mujoco_dual --compare-with piper`。双臂 MuJoCo 的 102 类作用中，双 PiPER 可静态匹配 100 类，缺少实测探触和接触预演，详见[效果和反馈](docs/effects.md)。已对照原项目 GitHub main 快照 `9674f16`，58 个初始工具加 5 个相关技能名称均已注册。具体差异见[原工具和恢复流程对照](docs/main_parity.md)。实际执行依赖设备是否具备相应功能。例如零臂回放没有机械臂回执，单独固定相机无法执行腕机移动。工位清单能描述现有资源，不能证明硬件在线或动作已经完成。

```bash
./run.sh catalog --platform piper --query view
./run.sh call get_transform --platform piper --args '{"target":"left_base","source":"fixed"}'
./run.sh call measure --platform sim --args '{"camera":"fixed","roi":[2,2,8,6]}'
./run.sh run --platform sim --task preview
./run.sh run --platform sim --task compare_regions
```

前两条只读取本地配置。完整的[自动生成工具目录](docs/tools.md)列出了签名和设备依赖。增加工具后执行 `/usr/bin/python3 -m tools.report_capabilities` 刷新此表。

## 读取工位并确认本机依赖

读取配置只传工位名或 JSON 路径，例如 `read_cell("piper")`、`read_cell("piper_left")`。创建工位的基本字段是 `workcell_id`、`platform`、`devices`。标定路径相对工位 JSON 解析。设备条目、相机内参、坐标系和 CAN 标识见[参数表](docs/hardware.md)。

```bash
./run.sh doctor --platform piper
./run.sh call get_workcell --platform piper
bash tools/install_piper.sh --check
bash tools/install_cameras.sh --check
/usr/bin/python3 tools/download_weights.py --check
```

这些命令均不打开硬件。前两条读取配置和本机模块信息，后续命令分别核对驱动接口和模型文件。项目本地已安装 PiPER、python-can、RealSense 和 Orbbec SDK。SAM3、LingBot-Depth 两套权重和推理依赖已在项目内安装，完整步骤见[模型下载与验证](docs/learned_vision.md)。`.vendor/`、`models/` 和密钥文件均在 Git 忽略清单中。

## PiPER 与标定

双臂工位 `piper` 默认启用[臂间胶囊检测](docs/inter_arm.md)。E 对每条关节或直线运动检查路径，夹爪开合检查当前姿态，发令前复核两臂反馈。单臂 `piper_left` 没有对侧读数，不能用于防范留在工位内的后臂。离线测速可运行 `./run.sh python -m tools.benchmark_inter_arm`。

当前两臂按报告的固件 `S-V1.9-1` 配置，使用松灵改进 DH 表和 `dh_is_offset=1`。正逆解优先用 `robot_fk` 与 `robot_ik`。直接传 `get_joints.q_rad`，无需手填连杆参数。运行 `./run.sh python -m tools.check_piper_dh` 可离线检查[分臂配置](configs/piper_kinematics.json)。模型、实测对照方法及误差来源见[几何与逆解](docs/geometry.md)。

[双臂配置](configs/piper.json)与[单臂配置](configs/piper_left.json)共享[标定原文](configs/calibration_results.json)和工位 ID。相机按序列号绑定，机械臂按 USB-CAN 转接器序列号寻找通道。默认世界系与 `left_base` 重合。控制器默认返回原始关节角及法兰位姿。两组腕机外参推导的 TCP 沿法兰局部 Z 轴平移 0.1425 m，只计算一次。若控制器已使用校正角或 TCP 反馈，按[硬件接入说明](docs/hardware.md)修改坐标语义。

下列命令会实际打开固定相机。相机已接入且解释器中有 RealSense SDK 时，可以独立使用，不需要机械臂反馈。

```bash
./run.sh call capture --platform piper --args '{"camera":"fixed"}' --save-frame fixed.npz
./run.sh run --platform piper --task inspect
```

真机和仿真共享动作接口。PiPER 两臂采用 `speed_percent=30` 和 `effort_nm=1.0`，调用时可覆盖。SDK 返回 `IN_FLIGHT` 后，E 按工位或任务配置自动读取新鲜反馈，确认到位后继续。超时保留原动作编号并进入对账。当前没有完成真机轨迹和标定精度验收。软件锁停与暂停调度均不能替代现场的硬件安全措施。

## 视觉质量与自主恢复

`run` 和 `resume` 默认依次执行本地恢复、模型修订、人工等待。等待时不反复请求模型。原终端可以输入建议或 `/retry`，也可用另一终端的 `advise` 回复。停止调度用 `/pause`，明确取消才用 `/cancel`。诊断时可加 `--once`，或调用 Python 的 `run_task()` 只返回当前状态。持续执行使用 `ToolSession.run()`。

`check_quality` 可检查区域总像素、原始有效深度数量和比例、P90−P10 离散度，以及相对于已知参考深度的绝对偏差。任务步骤中出现缺口时停止后续执行，重采并复测。需要每次写设备前强制检查，可按[仿真示例](examples/quality_guard.json)提供 `constraints.quality_before_motion`。阈值取决于任务，不能将深度离散度或填洞率当作毫米级定位精度。详见[任务恢复、预算与质量参数](docs/recovery.md)。

```bash
./run.sh run --platform sim --task examples/quality_guard.json --planner local
```

## 查看、暂停和续行

开始后可用 `jobs` 查询 `job_id`。任务、命令和事件保存在项目 `runs/tasks.sqlite3`，关闭终端后仍可读取。下面的 `JOB`、`VERSION`、`QUESTION`、`ACTION` 需换成实际记录中的值。

```bash
./run.sh jobs
./run.sh status JOB
./run.sh events JOB
./run.sh report JOB runs/report.html
./run.sh pause JOB
./run.sh advise JOB VERSION QUESTION '请改用另一台能看到目标的相机'
./run.sh resume JOB --platform replay
./run.sh cancel JOB
```

- `pause` 与 `cancel` 是步骤之间的调度信号，不会中断已交给设备的指令。硬件急停独立于会话。
- `WAITING_INPUT` 表示需要补充信息或观测。人工建议绑定任务、版本和问题编号。可用 `/steps` 提供后续步骤，`/extend` 补充用尽的预算，`/verify` 补充验收条件。建议本身不能证明动作或目标达成。
- 单次诊断的 `REVIEW` 表示没有独立验收依据或验收未通过。定位、夹持、装配各自需要对应证据。工具返回和模型文字不直接决定任务成功。
- `RECONCILE` 表示命令已登记而结果未确认，包含 `PENDING`、`UNKNOWN` 和 `IN_FLIGHT`。同一工位的新写入暂缓，停止请求除外。其他工位、只读调用和查询仍可用。同一物理工位要共享数据库和 `workcell_id`。
- `SAFETY_HOLD` 表示软件锁停。可用 `./run.sh motion-lock --platform piper` 查询锁编号和未确认动作。解除方式见[硬件说明](docs/hardware.md)。
- 对账先查 `status` 和实际设备记录。已证实完成时使用 `./run.sh reconcile ACTION COMPLETED --operator 姓名 --evidence '实际核对依据'`。只有已证实未发出才用 `NOT_SENT`，之后续行可能再次提交。保留原回执与对账依据。
- 恢复时使用原工位配置。回放、逻辑仿真和 MuJoCo 保存各自状态。真机只恢复任务进度，不会把机械臂移回历史姿态。图像数组按需重采。

## 接入模型与改进技能

默认 `--planner auto` 以本地步骤或所需效果开局，必要时让模型修订。纯文字目标或 `--planner model` 由模型首轮规划。通过 `HARNESS_MODEL` 指定账号可访问的模型。当前沿用主分支默认名称 `gpt-6.3-astra`，能否调用取决于账号权限和网络。默认 OpenAI 接口按 `HARNESS_API_KEY`、`OPENAI_API_KEY`、密钥文件的顺序读取密钥。密钥文件默认为项目根目录的单行 `apikey.txt`，可用 `HARNESS_API_KEY_FILE` 指定项目外的私密文件。指定其他 `HARNESS_ENDPOINT` 时仅使用显式配置的 `HARNESS_API_KEY`，项目密钥文件不会发往自定义地址。不要在建议、日志或命令中粘贴密钥。本机挂载盘仍显示密钥权限为 777，建议在多人环境中改用外部私密凭据。

模型请求可能产生费用。未指定模型总上限时，连接重置、超时、TLS 意外中断或响应截断时最多重发一次，重发有重复计费的可能。模型会收到任务描述、工具规格、设备摘要、结构化观测、回执和人工建议。任务调用 `inspect_image` 才会排队添加原始 RGB 图像。真机默认不附图，需要时由任务持有人设置 `constraints.allow_image_upload=true`。离线模式不会发出模型请求。`./run.sh doctor --platform piper --check-api` 可额外发起只读模型信息查询，不发送任务或图片。

```bash
./run.sh run --platform sim --planner model --goal '测量红色工件的深度' --verification '{"id":"measured"}'
./run.sh critic JOB --output runs/review.json
./run.sh critic JOB --model --output runs/model_review.json
```

### 首轮计划与预算

```bash
./run.sh run --platform sim --goal '测量红色区域深度并核对有无有效观测' \
  --max-model-requests 30 --max-tool-calls 200 --max-human-requests 3
```

R 的第一份可执行计划须包含每项带工具名和用途的完整大纲，以及预计总轮数。第二轮可以微调，第三轮起冻结预估。每轮都提醒 R 依据现场调整，原大纲保存在 `reference_outline`。上例中第 1 至 20 轮为 `normal`，第 21 至 30 轮为 `strict`。原有默认前台预算为 3 轮，均为 `strict`。E 同时按剩余模型额度的 80%、50%、30%、10% 分档提醒，给出当前有效证据、未确认目标和最近阻塞。详见[五档进度提醒](docs/autonomy.md#五档进度提醒)。

- [验收](docs/autonomy.md#e-如何判断成功)保留原目标与首份完成条件。E 先核验已知规则，缺少合适验收器时由 R 逐项给出观测引用和理由，再由 E 复查来源。两端高度差只作为测量。
- [主动试探](docs/autonomy.md#两次定位后如何推进)支持按 `target_id` 关联点云和深度定位。两次估计后优先选择合格试探并根据实测调整。
- [放置与角度对齐](docs/manipulation.md)支持 `placement_pose` 计算抓取偏移下的 TCP 目标，`align_objects` 可按可见特征闭环修正偏航或三维姿态。

三项上限均可设为零。模型总上限包括规划、逐项验收、诊断及自动在线复盘，显式设置后关闭隐式传输重试。工具计数包括嵌套调用，停止请求例外。人工按新问题计数，用尽时保留原问题，等待 `/extend`。默认值、计数与续跑规则见[预算与日志](docs/recovery.md#预算与日志)。内存条任务无需预填尺寸，见[含工具的大纲和验收边界](docs/autonomy.md#内存条任务的大纲示例)。

任务成功或明确取消后自动触发 C。`auto` 和 `model` 在模型额度允许时将脱敏摘要交给 R 复盘。`local` 只做本地复盘。`critic JOB` 用于查看记录，`--model` 在缺少已保存的模型结果时可能额外调用模型。候选和验证状态见 `automatic.candidates`。`publish_tool(definition=...)` 写入候选事件。按名称发布纯计算工具时需提供测试用例，通过后进入版本库。

```bash
./run.sh release examples/euclidean_distance.json
./run.sh call point_distance --args '{"a_m":[0,0,0],"b_m":[0.03,0.04,0]}'
./run.sh activate-candidate CANDIDATE_ID
./run.sh revert inspect_color_depth --version 1.0.0
```

发布命令接受单独的声明式组合、纯计算表达式，或带顶层 `proposal` 的报告。每个名称和版本只发布一次。自动复盘产生的候选仅在离线验证通过、显式激活后投入使用。离线版本记录与工位台账分开，切换版本不清空动作历史。

## 继续开发

- [架构、扩展方法和手册实施对照](docs/architecture.md)
- [视觉测量](docs/vision.md) · [几何与逆解](docs/geometry.md) · [MuJoCo 模型](docs/mujoco.md)
- [真实驱动与坐标约定](docs/hardware.md) · [Critic 和对照实验](docs/critic.md)

MuJoCo 的 `preview_motion` 可使用独立模拟状态检查采样轨迹接触，其他后端只提供几何预演。目前采用串行步骤。未实现同步多臂联合轨迹、力控探测、外部相机曝光硬同步或完整工业装配场景。演示臂是独立建模的机械臂，不能替代 PiPER 的实机运动学验证。
