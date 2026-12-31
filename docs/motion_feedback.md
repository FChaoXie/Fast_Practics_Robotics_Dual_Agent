# PiPER 运动预演与反馈确认

## 哪些动作会触发检查

普通任务启动时，这组工具不会扫描全工位。单独调用下表工具只读取数据或计算，读取状态会打开指定机械臂的 SDK 连接。纯预演只要提供起始关节角就可以完全离线进行。

`piper` 和 `piper_left` 工位启用 `motion_checks.enabled`。发令前，E 对本次操作的机械臂读取在线和故障状态。对 `move_j` 和 `move_l`，E 还会取得新鲜的起始关节反馈，检查名义关节限位、采样路径及已配置的轨迹约束。双臂 `piper` 对运动和开合夹爪还要检查两臂间距，读取两臂状态。失败原因写入任务事件，未通过的动作不会下发。`stop_motion` 不等待这些检查。恢复时，已有回执的动作继续核对原目标。

| 工具 | 输入 | 能判断的内容 |
|---|---|---|
| `check_arm_status` | `arm`，可单独指定 `max_age_s`、`timeout_s`、`poll_s`、`wait_for_reached` | PiPER 控制模式、运动状态、控制器错误、驱动故障、各轴使能、反馈新鲜度。仿真返回关节状态能否读取，驱动故障和使能留空 |
| `check_joint_limits` | `arm, q_rad` | 六轴关节距 SDK 名义上下限的余量及超限关节编号 |
| `check_trajectory` | `arm, path_rad`，可选相邻关节步长、时间、速度和加速度 | 逐样本关节范围、最大关节变化量、超限位置和带时间的运动统计 |
| `check_inter_arm_collision` | `arm, path_rad, peer_q_rad` | 双臂工位，完全离线，按静止对臂计算一个姿态或一段关节路径的胶囊净距 |
| `check_motion` | `arm, operation, args`，可选 `seed_rad` | `move_j` 的关节直线采样，或 `move_l` 的笛卡尔插值和逐点逆解 |
| `plan_nearby` | `arm, T_base_tcp`，可选 `seed_rad` 和任务容差 | 原位姿或允许邻域内首个通过采样检查的候选，以及前面失败的原因 |

`check_motion` 和 `plan_nearby` 省略 `seed_rad` 时读取指定机械臂的关节状态。关节输入与 `get_joints.q_rad` 一致，使用校正后的弧度值。限位来源是项目内 piper-sdk 0.6.2 的 `C_PiperParamManager`。函数先将设备限位转换到相同坐标约定，避免把零位补偿重复加到关节角上。现场控制器若设有另一组限位，需另行核对。

## 允许改变目标的范围

在已配置 PiPER 运动学的工位，`move_l` 的 `nearby` 字段可请求 E 在本地搜索。未请求这一功能时，常规指令仍使用原目标。搜索先检查指定目标，再按单轴、组合方向试半径的一半和全部。单一标量代表欧氏半径，三元数组代表各轴双向最大绝对偏差。单位为米和弧度，平移与旋转向量均相对于**所选机械臂基座**。一个轴取零时，目标不会主动沿该轴改变。两组容差均缺省时只检查原目标。

`samples` 是每条路径包含首尾的预演样本数，默认 7。`max_candidates` 是单次计算的候选数预算，默认 25，包含原目标。搜索优先以上一采样点的解为初值，失败才尝试 `seeds_rad` 中的附加初值和限位中点。某一段未找到解时，`failed_sample` 记录其下标。所有已试候选均失败时，`reachable` 为 `null`，结果不含可下发的目标。若受候选数预算限制，还会有 `search_truncated=true`。局部搜索失败不能证明目标在物理上不可达。

下面的示例仅调用数学模型，不会打开设备。给定名义模型接近伸展极限的一组关节角，将目标沿 X 外移 5 mm，然后给出 X 方向 ±14 mm 的**示例任务容差**。这组模拟量仅用于复现单元测试。

```python
import numpy as np
from harness import Workcell, read_cell
from harness.kinematics import robot_fk
from harness.motion_planner import plan_nearby

with Workcell(*read_cell("piper")) as cell:
    q = [0., 3., -2.8, 0., .5, 0.]
    goal = np.array(robot_fk(cell, "left", q)["T_base_tcp"])
    goal[0, 3] += .005
    result = plan_nearby(cell, "left", goal, q, samples=3,
                         translation_tolerance_m=[.014, 0., 0.])
    print(result["candidates"])
```

该样例中，名义路径第一个中间点逆解失败。首个可行候选相对目标沿 X 偏移 −7 mm。它保留 Y、Z 和姿态，不能据此断言原任务已完成。抓放或装配仍需用对象和目标之间的实际误差独立验收。

## 如何区分未到位和实际运动

PiPER 的 `motion_status=1` 表示控制器尚未报告到达指定点。它与六轴实测速度分别记录为 `controller_reached` 和 `qd_rad_s`。仅有未到位标记不会产生 `moving`。拍摄前后及双臂检查使用已有工位反馈参数，未添加启动预检。

默认调用 `check_arm_status` 时，`timeout_s` 限制获取新鲜状态和驱动反馈的等待时间。收到首组新鲜包便返回。单次读取不包含完整的静止窗口，`stationary` 为 `null`。控制器状态缺包、过期或未定义时，`controller_reached` 为 `null`，不会沿用旧值。

显式设置 `wait_for_reached=true` 后，系统只读观察状态、驱动、速度和关节角。只有连续新鲜包同时满足控制器到位、驱动使能、CAN 控制模式、无故障和静稳条件，才会报告 `dispatch_ready=true`。此处 `readiness_scope=controller_only`，只代表本臂反馈允许再次进入完整检查。持续静止又未到位时，可同时看到 `stationary=true`、`controller_reached=false` 和 `dispatch_ready=false`。仿真缺少控制器信号时会明确返回不可用。

控制器在双臂发令前拒绝动作时，恢复流程只在该动作回执明确为 `NOT_SENT` 且等待成功后，才重新走原有检查并尝试下发。等待不会启用、复位、停止机械臂或确认在途动作。任务中的暂停、取消、工位锁止或未对账动作会中断等待。

任务快照分别记录 `last_motion_preview`（几何候选）、`last_motion_check`（发令前检查）、`last_controller_wait`（只读观察）和 `last_dispatch`（动作回执）。`reachable=true` 与 `NOT_SENT` 可以同时成立。对已发动作，只有原回执更新到 `COMPLETED` 才会报告 `completion_confirmed=true`。

以下命令只读打开任务日志，列出各臂最早及最后观测、静稳未到位次数、几何预演、发令前拒绝及动作回执。它不会连接工位或改写 SQLite 数据。历史记录不能说明此刻的真机状态，也不能还原日志中缺失的控制器目标。

```bash
./run.sh python -m tools.motion_history JOB_ID
```

| 场景 | 处理方式 |
|---|---|
| 关键帧拍摄 | 前后分别读取新鲜的状态、关节、速度和位姿。速度达标且窗口内关节变化在原有容差内时，未到位也可判为静止。原有拍摄前后位姿比较仍生效 |
| 双臂检查的对臂 | 已到位时沿用原有单次读取。未到位时按既有 `stable_samples` 等待连续新反馈，稳定后用实际关节角做胶囊测距。发令前仍复读两臂并核对漂移 |
| 本次发令的主动臂与已下发运动 | 主动臂发令前的到位要求保留。先前运动的完成确认仍要求控制器到位、实测误差和稳定窗口均符合原要求。未到位单独报告 `controller_not_reached` |

复盘时看 `stationary_feedback` 的 `before` 和 `after`、`motion_check` 或 `gripper_collision_check` 的 `report.peer_feedback`，以及发令前被拒时的 `inter_arm_recheck`。速度超限对应 `moving_joints`，窗口关节漂移对应 `joint_position_changed` 和 `changed_joints`，关节号从 1 开始。分包过期、重复、时间倒退和数据不全分开记录。仅有历史状态码无法反推当时速度。

## 连续性、速度与加速度

`check_trajectory` 用 `path_rad` 的每行表示一个六轴姿态。`violations` 和 `jumps` 的每项对应“采样点下标、关节编号”。下标从 0 开始，关节从 1 开始。未传 `max_joint_step_rad` 时会报告步长，`continuous` 留空。提供步长上限后，才给出相邻样本是否满足该条件的结论。

传入严格递增且与路径等长的 `times_s` 后，可从相邻角度差和时间差计算分段有符号角速度。相邻分段中点的速度差除以中点时间差，得到角加速度估计。`peak_speed_rad_s` 和 `peak_acceleration_rad_s2` 是逐轴绝对峰值。若指定 `max_speed_rad_s` 或 `max_acceleration_rad_s2`，工具才对这些峰值作超限判断。上述三种上限各自接受单一数值或六元数组。缺少时间时不推算速度，少于三个采样点时不推算加速度。

`check_motion` 和 `plan_nearby` 可直接接受这些参数。独立调用时，`times_s` 应有 `samples` 个时间戳。两种运动都用对应的关节路径检查。直线运动会逐候选检查每条成功逆解的路径，并将超限的轨迹统计写入 `candidates`。发令前，E 从工位的 `motion_checks.trajectory` 和任务的 `constraints.trajectory` 读取参数，并按时间戳个数设置预演采样数。指定了速度或加速度上限却没有提供时间，会得到 `missing_trajectory_times`。这些时间只用于预演，不会改写控制器的时序。

双臂工位的 `check_motion` 和 `plan_nearby` 可传 `peer_q_rad` 检查臂间胶囊距离。省略时仅预演单臂运动学，`collision_checked=false`。E 下发运动时自动读取对侧关节并检查所有运动学可行的候选，见[双臂检查说明](inter_arm.md)。控制器实际路径可能与预演不同。未加入单臂自碰和环境碰撞检测。现场设置的 `speed_percent=30` 是 SDK 控制比例，无法直接换算成轨迹时间、关节速度或 TCP 速度。

## PiPER 的证据窗口

工位与任务可通过 `feedback_monitor` 配置读数判据。任务中提供的字段会覆盖工位同名字段。自动动作确认需要 `enabled=true`。未启用时仍保留原有的在途回执，停稳取帧则单独需要停稳读数判据。

两份现场配置均启用了自动动作确认。连续 3 组新反馈必须各自合格，每个必需分包的年龄最多 0.3 秒。轮询间隔为 0.01 秒，每次检查最长 10 秒。关节目标最大单轴偏差为 0.5°，停稳速度上限为 0.02 rad/s，TCP 最大平移偏差为 2 mm、旋转偏差为 1°，夹爪开度容差为 1 mm。停稳速度用于判断动作结束，不能作为整段运动的速度上限。

| 字段 | 用途 |
|---|---|
| `timeout_s`、`poll_s` | 每次本地观察的最长等候时间和轮询间隔，单位秒 |
| `max_age_s` | 最新一组反馈里每个必需分包允许的最大接收年龄，单位秒 |
| `stable_samples`、可选 `stable_s` | 连续合格且时间推进的样本数，以及可选的最短稳定持续时间 |
| `max_speed_rad_s` | 关节运动、直线运动或拍摄前后，判断停稳时各轴绝对速度的上限 |
| `joint_tol_rad` | `move_j` 的最大单轴角度误差 |
| `position_tol_m`、`rotation_tol_rad` | `move_l` 的 TCP 平移距离与相对旋转角容差 |
| `width_tol_m` | 夹爪开度误差和稳定窗口内的开度变化范围 |
| 可选 `contact_effort_nm` | 用实测力矩区分受阻闭合与尚未闭合，可在试夹动作中显式给出。动作与已合并的策略同时给出时取较大者 |

发令后，适配器记录最后一次 SDK 写调用返回的主机时间。监视器只读反馈。普通动作达到规定的目标并稳定，才会提交完成证据。使能要求六轴驱动均报告已使能。运动同时读取控制器到位标记、故障、模式、六轴驱动速度与相应的目标误差。

### 自适应闭合

夹爪的命令参数 `effort_nm=1.0` 相当于 `grip_effort_mNm=1000`，实际反馈力矩可能不同。`get_gripper_feedback.sdk_range_m` 提供 SDK 本地配置的行程上下限，标准小夹爪默认 [0, 0.07] 米。它不能证明实际安装的夹爪型号或现场机械限位。旧 SDK 缺少该接口时返回 `null`。

省略动作的 `contact_effort_nm` 时，驱动在调用 `GripperCtrl` 前读取一次缓存，把当时的开度、实测力矩、驱动状态和接收时间保存到回执的 `details.gripper_before`。这份基线随原动作保留，后续复核不会拿闭合后的数据重新建立基线。抓取流程先张开夹爪，以便获得空载参照。单次读数本身无法证明空载。

| `details.feedback` 字段 | 完成所需的证据 |
|---|---|
| `closure=target_reached` | 新开度落在目标容差内且保持稳定，适用于张开和空夹闭合 |
| `closure=load_detected`，`load_source=change_from_baseline` | 未指定力矩判据。发令前基线有效且新鲜。实测开度比基线减少超过开度容差，仍比闭合目标大超过容差，绝对力矩高于基线。记录 `closed_by_m` 和 `load_increase_nm` |
| `closure=load_detected`，`load_source=contact_effort_nm` | 设置了显式力矩判据。开度仍大于闭合目标和容差之和，绝对力矩达到所设判据。自适应比较不会放宽显式判据 |

完成时必须有驱动已使能、无故障、多个时间推进的样本，以及同一判定下的稳定开度。基线缺失、过期或显示故障时不能自适应确认受阻闭合。力矩较空载增加也可能由摩擦或碰到环境造成。`load_detected` 只记录受阻闭合，是否持物还要结合试抬和视觉跟踪判断。

### 反馈分包与时间戳

SDK 的组合读数只保留最后一个分包的时间。适配器首次执行监控读取时在原 SDK 解析回调后记录各个 CAN ID 的接收时间，关闭时还原。没有创建第二个 CAN 连接。分包缺失、时间过旧、读数重复、时钟倒退都不能新积累合格样本。状态读取没有设置 `max_age_s` 时，只能报告已有读数，无法判定在线。刚连接时如果没有给等待时间，首个样本可能不完整。

| CAN ID | 使用的读数 |
|---|---|
| `0x2A1` | 控制器运行模式、故障、到位状态 |
| `0x2A2–0x2A4` | 法兰或已配置的 TCP 位姿，毫米的千分之一、度的千分之一 |
| `0x2A5–0x2A7` | 每包两个关节角，度的千分之一 |
| `0x2A8` | 开度、力矩和夹爪驱动状态 |
| `0x251–0x256` | 六轴驱动高速反馈，按本地 SDK 每单位 0.001 rad/s 读取有符号 16 位 `motor_speed` |
| `0x261–0x266` | 六轴低速反馈，含使能和故障位 |

SDK V2 位姿原码每个单位对应 1 μm 或 0.001°，分辨率足以表示配置中的 2 mm 和 1°。位姿先按安装变换转换到 TCP，再比较平移距离及相对旋转角。速度原码 ±20 对应 ±0.02 rad/s。软件使用 SDK 报告的驱动器速度，没有另乘减速比。协议分辨率不能代表实际定位精度或速度测量误差。

控制器处于故障状态、停机请求、反馈不足、任务取消或超时均不会自动转成成功，也不触发重发或复位。主机接收时间可以用来判断读数是否更新，不能证明控制器收到了某个特定指令。相机丢弃一次缓存读取后再拍摄，尽量记录设备帧号和时间。停稳前后的位姿证据无法证明曝光时刻与机器人时钟硬同步。

## 离线回归

```bash
./run.sh python -B -m unittest tests.motion.test_motion_feedback
```

测试覆盖模型限位、局部可达候选、姿态锁定、两种运动的非均匀采样、反馈重复和缺包、停稳、故障、空夹、受阻闭合和不确定回执。厂商 SDK 可用时，还向其 V2 解析器传入合成报文核对单位和时间分组。此项禁止构造 CAN 端口。以上测试不代表现场通信频率、设备停止距离或抓放精度已经验收。
