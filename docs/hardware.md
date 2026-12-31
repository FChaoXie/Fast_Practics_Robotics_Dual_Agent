# PiPER 双臂和三路 RGB-D 的接入

工位清单在 `configs/piper.json`，通过相对路径引用 `configs/calibration_results.json`。只加载清单或创建 `Workcell` 不打开设备。第一次请求设备数据或提交命令时，`Hardware` 才导入这台设备对应的 SDK 并建立连接。在同一会话内，重复调用复用这个连接。退出会话时按打开顺序的逆序释放连接。

## 读取工位配置

`read_cell(name)` 只接收一个工位名或已有的 JSON 路径，返回配置和标定两个字典。双臂用 `piper`，单左臂用 `piper_left`。下列命令只读取配置与设备别名，不联网、不加载 SDK、不连接硬件。

```bash
/usr/bin/python3 - <<'PY'
from harness.cell import Inventory, read_cell

config, calibration = read_cell("piper")
inventory = Inventory(config, calibration)
print(config["workcell_id"], config["platform"])
print(inventory.candidates("arm"), inventory.candidates("camera"))
print(inventory.aliases)
PY
```

| 参数 | 何时需要 | 含义 |
|---|---|---|
| `workcell_id`、`platform`、`devices` | 创建工位 | 同一物理工位共用 ID 与台账。真机后端填 `piper`，设备按数组排列 |
| `calibration` | 引用外部标定时 | 路径相对于工位文件。未配置时标定字典为空 |
| `motion_checks.inter_arm` | 双 PiPER 发令前 | 读取[胶囊模型和臂间间距设置](inter_arm.md)，路径相对于工位 JSON，只有运动和开合夹爪时需要另一臂反馈 |
| `kinematics_file` | 使用内置 PiPER 运动学时 | 相对工位文件的路径，按臂 ID 指定固件和名义模型。见[参数表和检查方法](geometry.md)。与设备内联 `kinematics` 二选一 |
| `reference_frame`、`frames`、`aliases` | 可选 | 参考系默认 `world`，可补充静态变换和角色别名 |
| `id`、`kind`、`driver` | 每个真机设备 | 用唯一 ID 关联标定。`kind` 取 `arm` 或 `camera`，驱动名见下文 |
| `dof`、`gripper` | 机械臂能力描述 | PiPER 配置为 6 轴，带夹爪时填 `true` |
| `can_name` 或 `usb_can_serial` | 首次打开机械臂 | CAN 接口名优先。可从标定的 `arms.<id>` 取转接器序列号。命中多个接口时需显式指定 `can_name` |
| `serial`、`size`、`mounted_on` | 首次打开相机和绑定腕机时 | 前两项分别为相机序列号、彩色图像宽高。腕机用 `mounted_on` 标明所属臂，固定相机省略 |
| `K`、`D`、`transforms_m`、`joint_offset_deg` | 几何测量或坐标换算 | 相机内参、畸变、米制外参及按臂排列的角度补偿。缺少对应外参时不能推断腕机世界位姿 |

工位加载无需提供速度、夹爪力矩、模型权重或 API 密钥。动作参数在调用时单独确定。

## 设备与依赖

| 设备 ID | 设备 | 标定中的地址 | Python 包 |
|---|---|---|---|
| `left` | 左臂 PiPER，piper_new | USB-CAN 0023001F4648570B20303731 | `piper-sdk` |
| `rear` | 后臂 PiPER，piper_old | USB-CAN 003300285246571220393733 | `piper-sdk` |
| `left_wrist` | 左腕 Gemini 305，gemini305_2 | CV2B9610000F | `pyorbbecsdk2` |
| `rear_wrist` | 后腕 Gemini 305，gemini305 | CV2B9610004M | `pyorbbecsdk2` |
| `fixed` | 固定 D435i，d435i | 337122072504 | `pyrealsense2` |

按需在项目使用的 Python 环境中安装对应包。PiPER 位姿换算使用 SciPy。Orbbec SDK v2 的安装包名为 `pyorbbecsdk2`，导入名为 `pyorbbecsdk`。Gemini 336L 只用于监控，没有放入几何标定链。若单臂模型把左腕画面称为 `gemini305`，在模型输入端将这个槽位映射到 `left_wrist`。双臂工位仍保留原采集别名。

PiPER 适配器使用厂商 V2 协议接口。第一次打开某台臂时，适配器通过 Linux 的 `/sys/class/net` 查找该 USB-CAN 转接器对应的 SocketCAN 接口。CAN 网络配置和固件配置由宿主管理。SDK 的 `ConnectPort()` 使用厂商默认值，可能发出固件和电机参数查询。

### 离线核对 PiPER SDK

项目启动脚本优先加载 `.vendor/piper`。在新 Python 进程中直接调用真机适配器也优先使用这一目录。已有 `.vendor/wheels` 时，自检会将两个缓存包的 SHA-256 与 [piper-sdk 0.6.2](https://pypi.org/project/piper-sdk/0.6.2/) 和 [python-can 4.6.1](https://pypi.org/project/python-can/4.6.1/) 发布值比较，并核对安装后的 Python 文件、导入路径和接口。无缓存时只检查导入路径、版本和方法。

```bash
bash tools/install_piper.sh --check
```

仅在需要重新安装时使用 `bash tools/install_piper.sh --offline .vendor/wheels`。本机离线包中的 `wrapt` 适配 Linux x86-64、CPython 3.10。不同 Python 版本或平台需要同环境重新准备依赖包。以上两种操作均不实例化机械臂接口。

### 离线核对相机 SDK

`run.sh` 将项目目录 `.vendor/cameras` 放入导入路径。直接在 Python 中使用本项目的相机适配器时，首次访问也会自动查找这一目录，无需手动设置 `PYTHONPATH`。已经导入过其他 SDK 版本的解释器应先重启。执行 `bash tools/install_cameras.sh --check` 可检查导入路径、版本、接口和枚举，不创建设备对象。

在 Linux x86-64、glibc 2.27 或以上的 CPython 3.10 环境中，可将以下两个官方 wheel 放入 `.vendor/wheels`，用 `bash tools/install_cameras.sh --offline` 校验 SHA-256 并重建项目内相机依赖。脚本不会联网或升级所选解释器已有的 NumPy。

- [pyrealsense2 2.59.2.11152](https://pypi.org/project/pyrealsense2/2.59.2.11152/#files) 的 `cp310-cp310-manylinux1_x86_64` 包。
- [pyorbbecsdk2 2.1.4](https://pypi.org/project/pyorbbecsdk2/2.1.4/#files) 的 `cp310-cp310-manylinux_2_27_x86_64` 包。

## 按设备接入

在设备列表中保留需要的条目即可。仅采集固定相机时无需安装机械臂 SDK。以下调用确实会打开固定相机，不发送机械臂命令。

```python
from harness.cell import Workcell, read_cell

with Workcell(*read_cell("piper")) as cell:
    frame = cell.capture("fixed")
    print(frame["camera"], frame["rgb"].shape, frame["depth"].shape)
```

相机按序列号选择，沿用标定的 640×480 彩色流及原始内参、畸变系数。深度以米输出，对齐至彩色视图。D435i 通过 RealSense align 做对齐，Gemini 305 通过 Orbbec AlignFilter 做软件对齐。默认帧率为 30，可在相机条目中设置 `fps`。Orbbec 的 `color_format` 默认采用 `RGB`，另支持 `BGR`、`MJPG`、`YUYV`。实际可选流格式由固件和 SDK 决定。

帧中的 `time_s` 表示主机收到并转换该帧的时刻。没有跨相机曝光同步或与机械臂同一时刻的位姿。固定相机可以从外参换算至世界坐标，腕部相机需要单独提供曝光对应的臂位姿才能进行该换算。

## 机械臂命令语义

| 操作 | 输入或返回 | 适配器处理 |
|---|---|---|
| `get_joints` | `q_rad` | SDK 原始毫度转弧度，按所属臂加零位补偿 |
| `get_joint_velocities` | `qd_rad_s` | 读取六个电机的高速反馈，单位为 rad/s |
| `get_end_pose` | `T_base_link6`、`T_base_tcp` | 使用控制器反馈位姿和工具安装变换 |
| `get_gripper_feedback` | `width_m`、`effort_nm` | 开度为米，反馈力矩为 N·m |
| `enable_arm` | 无参数 | 独立发送一次六关节使能请求，不随连接调用 |
| `stop_motion` | 可选 `arm` | 锁定整工位的后续写入。对指定臂或所有已配置臂分别请求停止 |
| `move_j` | `q_rad`、`speed_percent` | 目标减去相应零位补偿，转毫度后发送 MOVE J |
| `move_l` | `T_base_tcp`、`speed_percent` | 目标转换到控制器使用的末端坐标后发送 MOVE L |
| `set_gripper_width` | `width_m`、`effort_nm` | 发送夹爪开度、力矩和夹爪使能位，不重设零点 |

`speed_percent` 是 0 至 100 的厂商速度百分比整数，不能从米每秒直接换算。`effort_nm` 是夹爪力矩，按 SDK 的 0 至 5 范围编码。两者可通过具体调用给出，或在对应机械臂的设备条目里设置。两套 PiPER 工位的默认值为 `speed_percent=30`、`effort_nm=1.0`。夹爪命令也接受 `grip_effort_mNm=1000`，单位换算后相同。适配器在发送前校验协议字段、有限数值和齐次位姿矩阵。通过格式检查并不能证明轨迹可达或无碰撞。

默认控制器的关节读写均使用原始角度。若控制器读写已经使用校正角，配置 `"joint_coordinates": "corrected"`，避免再次补偿。控制器的笛卡尔反馈与控制直接使用其自身运动学模型，外部关节补偿不会更新固件的 FK 或 IK。请区分关节校正结果和控制器报告的笛卡尔位姿。

控制器默认报告和接收法兰位姿，即 `"pose_frame": "link6"`。如果控制器已经设定工具偏移并报告和接收 TCP 位姿，改用 `"pose_frame": "tcp"`。姿态按固定轴 XYZ 欧拉角转换，旋转矩阵为 `Rz @ Ry @ Rx`。适配器从同一腕部相机的两组标定外参计算 `T_link6_tcp = T_link6_wrist @ inv(T_tcp_wrist)`，两臂均为沿法兰局部 Z 轴正向平移 0.1425 m。其他安装方式也可在设备条目中提供 `T_link6_tcp`。

`adjust_view` 和 `look_at(xyz=...)` 会通过 `observer` 定位观察臂。没有这个别名时自动选择唯一带腕机的臂，多个候选需指定 `arm` 或 `camera`。`look_at` 接收 `xyz` 时默认保持相机位置并以最小转角对准目标，目标与视线完全反向时需提供 `up` 消除滚转歧义。仅计算候选视角可用 `propose_view(eye_m, target_m)`。

SDK 的读取接口取最近一次反馈。首次 CAN 反馈尚未到达时，暂时没有对应测量值。SDK 调用返回后记录 `IN_FLIGHT` 和 `delivery_confirmed=false`。SDK 可能只通过日志报告 CAN 写入失败，回执不能证明控制器收到指令、机械臂到位或物体已被夹住。设备打开失败和指令构造错误属于 `NOT_SENT`。SDK 写入过程中的异常原样交给执行层，不在适配器内重试。退出会话只释放 SDK 连接。

E 在 SDK 发令后监测分包时间、反馈速度、目标误差与开度。普通动作自动确认后沿用原动作编号继续。未决动作先读反馈，核实前不重复下发。详见[运动检查](motion_feedback.md)。腕机按[停稳关键帧流程](manipulation.md)取图。

## 锁停和人工核对

`stop_motion` 的 `status=latched` 表示本工位的 SQLite 软件锁已生效。共享同一台账和工位 ID 的其他进程也不能再通过执行层提交运动、夹爪或使能指令。读取和停止请求仍可使用。锁覆盖整个工位，但设备停止请求只发往选定的臂。省略 `arm` 时依次处理当前配置里的全部机械臂，单臂工位不会自动发现另一台臂。一个端口报错时继续尝试其余端口，并保留各自的回执。

PiPER 端口仅请求 `EmergencyStop(0x01)`，回执中的 `physical_stop_confirmed=false` 明确表示未证实实体静止。软件锁无法撤回在途指令、抢占已经执行的设备调用或约束台账之外的控制器。请依照现场安全规程使用硬件急停和独立反馈。MuJoCo 在调用边界保留当前关节位置并清零模拟速度，该模拟行为无法验证实体停机性能。

核实所有未结动作后，按动作编号分别执行人工对账，再通过最新的 `lock_id`、核对人及依据解除软件锁。普通任务建议、重启进程、模型重规划均不会解锁。解除软件锁也不会向控制器发送复位、使能或继续轨迹的命令。

用 `./run.sh motion-lock --platform piper` 查看锁编号，用 `./run.sh status JOB` 查看对应任务的回执。完成现场核对后，将以下占位符换成对应工位的实际记录。

```bash
./run.sh unlock-motion --platform piper LOCK_ID --operator 姓名 --evidence '现场核对记录'
```

## 接入其他驱动

向 `Hardware(config, calibration, factories={"my_driver": Driver})` 注入驱动工厂，在对应设备条目设置 `"driver": "my_driver"`。驱动接受 `(device, calibration)`，实现 `call(operation, **args)` 与 `close()`。将实例传给 `Workcell(config, calibration, backend=...)` 后，该设备与已接入的设备共用工具、任务和恢复流程。

## 已验证范围

本机在 2026 年 12 月 29 日核对了两个相机 wheel 的 SHA-256，均与上面 PyPI 发布页一致。系统 Python 3.10 和 `lerobot` 环境分别通过静态自检，涵盖 RealSense 15 项与 Orbbec 29 项方法或枚举属性。检查内容包括序列号选机、流配置、彩色与深度对齐、帧访问、深度单位及停止采集。两个环境均在不预设 `PYTHONPATH` 的独立进程中成功通过适配器加载本项目的 PiPER、RealSense 和 Orbbec SDK。自检只读取 Python 模块和类定义，没有枚举设备或启动相机。

`python -m unittest tests.adapters.test_hardware` 使用替代 SDK 和临时目录验证地址绑定、惰性加载、端口复用、零位补偿、位姿换算、相机对齐接口、单位及回执分类。没有连接实体设备。固件版本、V3 专用夹爪协议、实际 RGB-D 流组合、曝光时序和运动效果尚未实测。

接口资料可查阅 [PiPER SDK](https://github.com/agilexrobotics/piper_sdk)、[PiPER 协议版本说明](https://github.com/agilexrobotics/piper_sdk/blob/master/CHANGELOG%28ZH%29.MD)、[Orbbec 对齐示例](https://github.com/orbbec/pyorbbecsdk/blob/v2-main/examples/beginner/03_color_and_depth_aligned.py) 和 [RealSense 对齐示例](https://github.com/realsenseai/librealsense/blob/master/wrappers/python/examples/align-depth2color.py)。
