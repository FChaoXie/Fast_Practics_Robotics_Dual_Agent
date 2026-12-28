# 双 PiPER 真机执行后端接入步骤

本机已配置好本项目的 `.venv`。从仓库根目录运行 [piper.sh](piper.sh) 即可使用 [实机入口](tools/run_piper_real.py)。脚本清理外部 Python 搜索路径，保留规划代理变量。双臂、固件校验、三相机采集、RGB-D 配准、标定文件与监控全部使用本仓库。仿真仍使用 [run_assembly.py](tools/run_assembly.py)。

## 日常使用

以下命令不申请写权限、不查询固件、不调用在线模型。

```bash
./piper.sh --check       # 离线检查本地 SDK 版本、三机标定和工位配置
./piper.sh               # 被动读取双臂
./piper.sh --cameras     # 双臂与三机，只输出状态与画面质量
./piper.sh --preview     # 预检两臂当前关节角，不发运动指令
```

在线观察任务示例（会向规划模型发送任务和工具反馈，可能产生费用）：

```bash
./piper.sh --cameras --brief "采集主相机画面，报告有效深度比例"
```

`./start_ram.sh` 会申请真实运动权限。这个快捷脚本保留原有权限范围，不额外开启向在线模型发送图像。原先的长命令可用 `./piper.sh` 加相同参数替换，运动与发图各自显式授权。尚未做接触装配验收，当前姿态预检通过也不能证明后续轨迹或接触装配可行。

## 在新机器上创建环境

在 Ubuntu x86_64 使用 Python 3.10、对应的 venv 组件、Git、iproute2，以及设备所需的 USB 和 CAN 访问权限。已配置的本机无需重建。相机 SDK 需要 NumPy 1.x，避免将硬件依赖安装到使用 NumPy 2.x 的模型环境中。

```bash
python3.10 -m venv .venv
.venv/bin/python -I -m pip install --upgrade pip
.venv/bin/python -I -m pip install -r requirements-piper.txt
.venv/bin/python -I -m pip check
./piper.sh --check
```

[requirements-piper.txt](requirements-piper.txt) 固定设备 SDK、Python CAN、NumPy 和 OpenCV 版本。PiPER SDK 固定到 0.7.0a1 对应提交。模型推理由[本机视觉服务](SERVICE.md)承担，在 `Robot_Agent` 环境加载本项目 `model/` 下的权重。自定义 `ROBOT_MODEL_ROOT` 时客户端和服务必须一致。`--check` 的 `local_runtime` 展示实际解释器、包版本与分辨率，缺失的包显示为 null。离线检查不打开任何设备。

默认输出 JSON，`workcell.motion_tools` 为空。加 `--brief` 才会请求在线规划器，发送任务、设备信息和工具反馈，可能产生费用。传图片还需显式指定 `--cameras --allow-images`。单独加 `--brief` 仍为只读。每次调用使用独立临时目录，不恢复历史工具。

### 真机任务与监控

带 `--brief` 的新任务默认接入本机 Agent 监控。打开终端打印的「本次任务」链接，可锁定本次记录。也可在已有监控页刷新一次，选择「跟随最新任务」。网页只用于查看，任务是否具有运动权限由宿主和会话共同决定。页面显示本次授权、模型轮次、工具调用、网络重试、采集快照和运动预检结果。双臂数据来自本轮反馈和运动回执，等待模型时不会额外轮询。看到「运动已授权」仍须逐次通过运动预检。

任务与下方 `--watch` 在 `runs/piper_live/episodes` 分别保存记录。监控开启时，事件和已采集的相机预览保留在本机，可能包含现场信息。传图给模型另需 `--allow-images`。用 `--no-monitor` 关闭本次任务记录。无任务的普通读取和一次性预检默认不记录。任务工具工作目录仍在退出时清理。

真机和仿真共用 `config.json` 的 `assembly_agent.max_requests`、`assembly_agent.max_calls`。用 `--max-requests`、`--max-calls` 在本次任务覆盖正整数预算。模型请求的网络重试不重放已执行的工具。真机不自动追加预算。

HTTPS 规划请求使用启动终端的 `HTTPS_PROXY`（或 `https_proxy`），缺省时取 `ALL_PROXY`。本机 HTTP 代理使用 `http://地址:端口` 格式，通过 CONNECT 建立到规划服务的 TLS 隧道。支持 `NO_PROXY`，回环规划器直接连接。若配置了不支持的代理协议，程序报错，不自动绕过代理。监控页面不经过规划代理。修改环境后需在同一终端启动新进程，勿重复启动或恢复旧的运动任务。

### 独立只读监控

```bash
./piper.sh --watch --cameras
```

打开终端打印的本机网址。此模式禁止运动授权和在线任务，约每秒刷新双臂状态及当前关节角预检。三机画面为未同步的启动快照，采集后释放相机。省略 `--cameras` 可只读双臂。运行记录位于 `runs/piper_live/episodes`，其中 `live.json` 只保留最新反馈。超过 6 秒未更新时标记中断。前台运行时按 Ctrl+C 停止。若通过当前用户的临时服务启动，可用 `systemctl --user stop dualagent-piper-preview.service` 结束本次监控，视觉常驻服务独立运行。

### 在自己的程序中读取

```python
from tempfile import TemporaryDirectory
from assembly.piper_host import open_station
from dual_agent.system import DualAgent

with TemporaryDirectory() as runs, open_station() as cell:
    agent = DualAgent(planner="local", runs=runs)
    with agent.session(cell, on_pause=None) as session:
        both = session.call_tool("get_robot_state")
        # 同一批次的两臂末端，分别在自己的基座下
        a = both["operator"]["base_T_end"]
        b = both["observer"]["base_T_end"]
        # 独立调用会重新读取
        jaw = session.call_tool("get_gripper_feedback", arm="operator")
        pose = session.call_tool("get_end_pose", arm="observer")
        right = session.call_tool("get_transform", source="right_wrist", target="operator_base")
        print(a, b, jaw, pose, right)
```

### 文件和函数分工

| 入口 | 负责的工作 |
|---|---|
| [assembly/ports.py](assembly/ports.py) | `ArmFeedback.read(roles)`、`ArmState`、`GripperFeedback`、`CameraSource.capture()`、`Frame` 定义通用数据。`GuardedWorkcell` 单独定义运动接口 |
| [assembly/hardware.py](assembly/hardware.py) | `HardwareCell.states/state/describe/capture` 校验数据、计算已标定 TCP，按逻辑角色组合不同型号的臂和相机 |
| [assembly/piper_feedback.py](assembly/piper_feedback.py) | `discover/verify_ports` 识别总线，`PiperFeedback.read` 被动采集，`decode` 转成 SI，`piper_cell` 组合当前工位 |
| [assembly/piper_cameras.py](assembly/piper_cameras.py) 和 [标定加载器](assembly/piper_calibration.py) | `open_cameras/PiperCameras.capture` 使用[本地采集](assembly/piper_streams.py)和[本地 RGB-D 配准](dual_agent/rgbd_registration.py)。`operator_T_camera` 仅使用当前工位校验过的外参。不会导入旧任务配置 |
| [assembly/bindings.py](assembly/bindings.py) | `session_access` 按宿主创建的具体类型决定只读、相机和受控运动能力，设备自报的名称不能授权 |
| [dual_agent/system.py](dual_agent/system.py)、[session.py](dual_agent/session.py) | `DualAgent.session` 建会话，`ToolSession._register/_dispatch/call_tool` 执行权限检查。不要用会创建虚拟工位的 `DualAgent.run` 代替 |
| [dual_agent/motion.py](dual_agent/motion.py) | `Motion.register`、`pack` 与 `get_*` 工具。运动侧 `_target/_run` 调用受控驱动的 `prepare/commit`。只有宿主创建的受控工位可获得该权限 |
| [dual_agent/session_vision.py](dual_agent/session_vision.py) | `capture_multi/get_camera/intrinsics` 校验同步与外参，约束 `to_world/to_pixel/cloud/triangulate` |
| [工具规格](dual_agent/tool_specs.py)、[参数校验](dual_agent/contracts.py)、[注册表](dual_agent/registry.py) | `SPECS`、`Contracts.bind`、`ToolRegistry.resolve/catalog` 管理类型、访问和发现。关节向量按臂的 dof 校验 |
| [恢复](dual_agent/session_recovery.py)、[规划器](dual_agent/reasoning.py)、[真机提示词](dual_agent/prompts/hardware.md) | `SessionRun.context` 读取现场反馈。`ChatPlanner.choose_images` 选用独立实机提示。不注册[仿真专用测量](dual_agent/sim_measurements.py)，不读取历史技能或旧任务工具 |
| [监控](web/dual_monitor/app.js) | `renderArms` 分别显示末端、已知 TCP、关节和夹爪反馈。仅显示记录到的数据，不自行轮询设备 |

完整工具参数见[工具参考](TOOL_REFERENCE.md)。每次读取使用新的 SocketCAN 接收队列，内核时间戳换算到主机单调时钟。取最新完整数据，快速反馈组内和双臂时间差限制为 20 ms，单次采集最长约 350 ms，另计接口查询开销。该输入适用于观测，不能代替运动期间的实时监控。关节速度由连续角度差分估算。缺帧、过期或时钟异常时拒绝返回旧值。

当前固定相机可用 `to_world`。两台腕机提供独立 RGB-D，调用 `capture(camera=...)` 逐台获取。时间戳标为 `host_batch_received`，禁止同步三角测量。`get_transform` 可查询 `left_wrist`、`right_wrist`、`observer_base`、`observer_end` 相对 A 基座的当前变换。不能把当前位姿补到过去的曝光帧。

### 接入其他机型

1. 实现 `ArmFeedback.read(roles)`，一次返回以角色为键的 `ArmState` 字典。由适配器处理协议、时钟、数据新鲜度、单位及原始故障码，不向会话暴露设备句柄。
2. 用 `HardwareCell(feedback, {"operator": ArmSpec("型号", 7)})` 组合七轴单臂。双臂再加 `observer`。按实际情况传 `operator_T_base` 和 `end_T_tcp`。已有真实 TCP 反馈可直接填 `ArmState.base_T_tcp`。未知值传 `None`。相机独立注入，不要求机械臂驱动导入相机 SDK。
3. 复用 `DualAgent.session` 和通用查询工具，无需改规划器。运行 `python -m unittest tests.test_hardware`，其中含七轴替代驱动和无运动授权测试。写控制须单独实现受控协议并接入宿主，不能给反馈提供方添加同名方法来获得权限。

## 联调步骤

## 1. 核对本机环境与反馈

```bash
.venv/bin/python -E -s -m dual_agent.config
.venv/bin/python -E -s -m dual_agent.service status
.venv/bin/python -E -s -m assembly.piper_calibration
.venv/bin/python -E -s -m unittest tests.test_piper_local tests.test_piper_calibration tests.test_hardware tests.test_piper_motion
.venv/bin/python -E -s -m tools.verify_piper_sdk
ip -details link show type can
./piper.sh --preview
```

SDK 回归使用假总线并禁止创建 CAN 套接字。预览请检查两臂各自的 `preview_motion`，遇到 `blocked` 先核对原因。使能与控制模式是独立字段。写驱动要求两臂均已在 CAN MOVE_J、无故障且驱动状态合格。每次启动重新读取状态。

| 角色 | 识别依据 | 历史枚举结果 |
|---|---|---|
| A 执行臂 `operator` | CAN 适配器 `0023001F4648570B20303731` | `can0` |
| B 观察臂 `observer` | CAN 适配器 `003300285246571220393733` | `can1` |
| 固定机 `main` | RealSense SDK 序列号 `337122072504` | D435i，旧接口名 `head` |
| A 腕机 `left_wrist` | `CV2B9610004M` | Gemini 305 |
| B 腕机 `right_wrist` | `CV2B9610000F` | Gemini 305 |

按适配器序列号发现端口，检查两路均为 1 Mbps，现场确认适配器与机械臂的物理连接。设备缺失、重复或对应关系不明时拒绝写入。不要以端口编号推断角色。

## 2. 核对标定与单位

入口自动加载项目根目录的 [result.json](result.json)，不需要复制矩阵。加载器检查三台相机序列号、七对正逆矩阵、旋转、齐次末行与参考闭环，和已验收的 A 臂、三相机原始文件交叉核对。所有变换均为列向量，平移由 mm 转为 m。用 `PiperCalibration().transforms_m` 按原名获取全部 14 个矩阵，`scope` 给出各自用途。

| 矩阵组，包含两个方向 | 数量 | 用途 |
|---|---:|---|
| `end_A ↔ wrist_A`、`base_A ↔ D435i` | 4 | 当前可用于坐标查询。将 A 腕图像变换到基座还须曝光配对 |
| `end_B ↔ wrist_B`、`base_B ↔ D435i` | 4 | 直接用于右腕相机位姿、双基座转换和双臂路径几何计算 |
| `D435i_ref ↔ A_ref`、`D435i_ref ↔ B_ref`、`B_ref ↔ A_ref` | 6 | 只核对标定时的相对姿态，不能补作换姿后的外参 |

采用 `目标系_T_来源系` 和列向量。全局坐标系取 A 基座。每臂状态和 `move_l` 的目标都用该臂自身基座。

```text
base_i_T_tcp_i = base_i_T_end_i × end_i_T_tcp_i
base_A_T_left_wrist(t) = base_A_T_end_A(t) × end_A_T_left_wrist
base_A_T_right_wrist(t) = base_A_T_base_B × base_B_T_end_B(t) × end_B_T_right_wrist
base_A_T_base_B = base_A_T_main × inverse(base_B_T_main)
tcp_i_T_camera = inverse(end_i_T_tcp_i) × end_i_T_camera
```

1. 用 [PiperCalibration](assembly/piper_calibration.py) 读取 A 手眼与固定相机外参。确认安装未变化。分别标定两臂实际工具的 `end_T_tcp`，验证工具轴方向和位置。CAN 末端位姿不能直接替代夹持点。
2. B 臂坐标计算直接用根目录的两对矩阵，不依赖验收标签，也不回退到历史参考姿态。真机写入由 [设备入口](assembly/piper_host.py) 单独判断。现场验收应核对[原始记录](assembly/calibration/piper/README.md)与本次安装。仅修改标签无法证明实机精度。
3. 不混入旧项目 `geometry.py` 导入时加载的 `BASE` 或旧相机外参。[Sensors](dual_agent/session_vision.py) 在缺少曝光配对位姿时保留单帧图像和深度，拒绝基座系投影。
4. 统一曝光、CAN 反馈及运动回执的时钟，按曝光时刻配对或插值末端位姿。输出对齐 RGB 的深度、实际分辨率下的 K 和采集时外参。当前多路时差上限由 `session.max_skew_ms` 指定，默认 20 ms。无法证明同步时只返回合格单帧，不使用跨视角三角定位。旧快照只能用于回放。

验收用独立标定目标进行重投影和多姿态复测，报告误差、最差样本与时间差。不要用实验中的内存条位置作为标定基准。

## 3. 填写实际设备参数

[rig_real.json](assembly/rig_real.json) 仅放机型和工位约束。空值表示缺少实测或复核资料。`--check` 的 `static_blockers` 列出具体字段。只修改 `reviewed` 无法开通写入。

| 字段 | 当前设置与含义 |
|---|---|
| `end_T_tcp_m` | 两臂均采用[松灵原装夹爪名义 TCP](https://github.com/agilexrobotics/agx_arm_ros/blob/ros2/docs/tcp_offset/TCP_OFFSET.md#L55-L68)，沿末端局部 +Z 平移 0.1425 m，旋转为单位阵。尚未实测指尖偏差 |
| `workspace_in_operator_m` | 可选。当前未加矩形工作区，仍检查关节限位、逆解及连杆间距 |
| `min_link_distance_m` | 可选。省略时沿用 0.10 m 连杆中心线间距，采样另留 8 mm 余量 |
| `joint_rate_percent`、`joint_speed_limit_rad_s`、`tcp_speed_limit_m_s` | 初始档位 1%，估计上限 0.10 rad/s 和 0.010 m/s。三者没有固定换算关系。`speed_basis=estimated` 可用于估算，写入要求同一档位有对应实测结果 |
| `grip_min_width_m`、`max_width_m` | 两臂夹爪总开口均限制在 0–70 mm。两臂原始反馈保留，超限时拦截。仅 A 开放夹爪控制 |
| `grip_effort_mNm`、`grip_max_feedback_Nm` | [官方 V3 示例](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/demo/V3/piper_ctrl_gripper.py#L10-L28)的指令扭矩为 1000 mN·m。[夹爪反馈协议](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/piper_msgs/msg_v3/feedback/arm_feedback_gripper.py#L23-L34)未指定本任务的停机阈值。项目要求反馈上限至少覆盖指令值，且至多为 1.0 N·m，当前配置为 1.0 N·m。该组合未验证用于内存条，夹爪扭矩无法测量轴向插入力 |
| `reviewed` | 设备、标定、控制模式、停止措施和参数经现场复核后才能置 true |

静态检查以本次启动读取的 `static_blockers` 为准。只读预检在反馈合格且几何计算通过时可返回 `geometry_checked=true` 和采样点数，仍有写入限制时不生成可执行计划。

## 4. 了解预检和停止的范围

[GuardedCell](assembly/guarded.py) 管理独占动作、一次性内部票据和会话锁停。另接其他机型时实现同文件的 `MotionDriver`，由宿主组合对应的反馈与执行驱动。PiPER 的运动学、限位和 SDK 依赖分别在 [路径规划](assembly/piper_path.py)、[运动驱动](assembly/piper_motion.py) 和 [设备入口](assembly/piper_host.py) 中。

| 工具 | 真机语义 |
|---|---|
| `preview_motion` | 无写入。参数或几何违规时拒绝，状态不合格时返回 blocked 和原因。previewed 仅说明通过该次采样检查，duration_s 为运动时间估计，不含逐段等待 |
| `move_j` | 接受本臂六个关节角 rad，分段量化成千分之一度，逐段等到反馈稳定 |
| `move_l` | 接受本臂基座下 4×4 TCP 位姿。按 1 mm 和 0.5° 上限插值，连续求逆解，检查量化后路径及中点，用关节小段近似直线。没有连续直线精度保证 |
| `grip` | 仅 A，输入总开度 m。要求已使能且处于宽度模式。遇到阻挡未达到目标开度时按未确认处理，不能据此认定抓取成功 |
| `stop_motion` | 锁存本会话并分别请求两臂快速停止。依据间隔至少 50 ms 的新鲜反馈检查急停码、关节角和速度、夹爪开度稳定性。arm_and_gripper_stable 按臂报告。confirmed=false 表示未确认双臂与夹爪停止，须现场立即处置。不会自动松爪、恢复或重试 |

独立预览不发票据。实际动作会重新规划，内部票据 1 秒内只能提交一次。提交时复读两臂，执行时检查每段反馈、另一臂漂移、夹爪状态和到位误差。关节和 TCP 速度会按相邻反馈批次计算，无法检测两次采样之间的所有瞬时峰值。发送异常、采样超速、超时或执行中失去确认会尝试双臂锁停。宿主可从独立线程调用 `session.stop_motion()`，不经过模型请求或会话调度锁。软件停止依赖总线和进程，不能代替现场独立急停。锁停后须现场检查，程序不会自动解除急停。

几何检查为采样的连杆、腕机和工具中心线近似，未建模工件与周围障碍物。反馈按段轮询，不具备硬实时防护。当前没有腕机曝光与关节同步，也没有轴向接触力观测。不能凭预检通过就认定接触装配可安全执行。

## 5. 接入与授权

先完成只读检查，再用 `--preview` 验证。以下示例只预览现场读取的当前关节角。

```python
from assembly.piper_host import open_station
from dual_agent.system import DualAgent
from tempfile import TemporaryDirectory

with TemporaryDirectory() as runs, open_station(preview=True) as cell:
    with DualAgent(planner="local", runs=runs, monitor=False).session(cell) as session:
        q = session.call_tool("get_joints", arm="operator")
        print(session.call_tool("preview_motion", action="move_j", arm="operator", target=q))
```

实机写入必须由宿主显式在 `open_station` 与 `agent.session` 两端授权 `allow_motion=True`。CLI 对应 `--allow-motion`，要求同次指定非空 `--brief`，会向在线规划器发送任务并可能执行物理动作。统一使用 `./piper.sh`。预览与写入互斥。当前静态条件未通过时在相机、CAN 和在线模型之前拒绝。

通过静态检查后，宿主取得本机跨进程互斥锁（保留历史锁名以阻止旧控制端并发写入，不要求其他仓库存在），要求双臂反馈新鲜、已使能、无故障、静止且已在 CAN MOVE_J 模式。仅写入入口调用本项目 [query_firmware](assembly/piper_firmware.py) 查询固件，校验端口和 S-V1.9-1，并使用本机 [PiPER SDK](https://github.com/agilexrobotics/piper_sdk) 0.7.0a1 的 V3 接口。使用同进程适配器，模型不持有 SDK 句柄。驱动不主动退出示教、不使能关节、不回零。

## 6. 保证 Agent 独立完成实验

只给任务目标“将内存条插入对应插槽并核验结果”、设备能力、标定和实时观测。让 Agent 自主选择通用视觉与计算工具，估计工件和插槽的位姿、尺寸、方向及缺口，决定抓取点、开度、路径、对齐、插入和复核方式。不要在配置、提示词、技能、人工建议或错误恢复中提供答案。

- 在真机注册表排除 `measure_assembly`、`check_ram_edges`、`dimm_step`、固定观察点及预设装配技能。检查 [规划器](dual_agent/reasoning.py) 拼接的 [会话示例](dual_agent/session.md) 和 [仿真提示](dual_agent/prompts/)，为真机使用无任务解法的独立提示。禁用自动高度候选 `Motion._reachable`，把预检拒绝原因交给 Agent 重新计算。
- 每次评测使用新的运行目录，禁用跨实验技能恢复。检查首轮请求、搜索和详情、失败反馈、技能嵌套调用都无法取得专用工具或历史答案。现场人员可以中止实验，若提供任务提示，应单独标记为人工辅助。
- 分开记录动作回执与任务验收。开度和扭矩只能辅助判断夹持。不能由动作到位推断已插入，不能由图像直接证明电气连接。证据不足时记录未确认，保留原始观测供独立复核。

## 7. 按顺序联调

1. **假设备回归**。覆盖未授权、陈旧反馈、票据过期或复用、两臂初态变化、通信中断、停止并发、非法工具与历史数据泄漏。验证失败后不重发。
2. **双臂只读**。同时记录双臂状态、三机时间、有效深度和标定版本，核对总线发送增量为零。检查视觉服务可以处理本地帧。
3. **纯预览**。用独立测试目标生成候选路径，核对关节、TCP、双臂距离及拒绝原因。再次确认预览无写入。
4. **现场受控空载**。完成现场复核后，逐臂验证运动方向、实际速度、到位误差、另一臂静止和中止行为。再测试双臂交替运动，最后测试夹爪。此阶段不用内存条。
5. **独立评测**。先用非生产测试件验证接触阶段的停止与复核机制。正式实验重新开空白会话，禁用固定任务策略，记录工具、观测、预检、回执和人工接管。任何标定、停止能力或状态反馈不满足条件时，保留只读或预览模式。
