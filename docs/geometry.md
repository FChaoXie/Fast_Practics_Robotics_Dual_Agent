# 视角和运动学计算

`harness.geometry` 的函数只计算几何量，输入和输出可直接用 JSON 表示。长度用米，角度用弧度。变换矩阵按列向量左乘，`T_A_B` 将 B 系坐标变到 A 系。

## 从观察点计算相机姿态

`look_at(eye_m, target_m, up)` 返回 `T_reference_camera`。观察点和目标点在同一参考系中表示。光学系 X 向图像右方，Y 向下，Z 从观察点指向目标点。`up` 提供图像上方的参考方向，默认沿参考系的正 Z 轴。视线与该方向平行时，绕视线的滚转角无法由它决定，函数改用最接近垂直视线的参考坐标轴确定滚转角。观察点与目标点重合时视线无定义。

对腕部相机，若当前任务用基座作参考系，期望 TCP 姿态可以按下式计算。

```python
import numpy as np
from harness.geometry import look_at, relative_pose

T_base_camera = look_at([0.32, -0.1, 0.47], [0.30, 0.1, 0.03])

def camera_to_tcp(T_base_camera, T_tcp_camera):
    return (np.asarray(T_base_camera) @ np.linalg.inv(T_tcp_camera)).tolist()
```

实际使用时按腕机选择 `T_left_tcp_left_wrist` 或 `T_rear_tcp_rear_wrist`。这两个矩阵已包含 TCP 与法兰的偏移。

## 计算相对位姿

`relative_pose` 输出新的 `T_base_tcp`。输入的旋转向量按右手定则定义，方向为旋转轴，长度为转角。函数先绕选定中心旋转，再沿初始参考系各轴平移。

| 参数 | 坐标约定 |
| --- | --- |
| `reference="base"` | 平移、旋转轴、中心都在基座系表示 |
| `reference="tcp"` | 使用动作开始时 TCP 的坐标轴和原点 |
| `T_base_reference` | 提供其他参考系的完整位姿，例如工件系或相机系。显式矩阵优先 |
| `center_m` | 旋转中心在参考系中的坐标。省略时绕当前 TCP 原点旋转 |

```python
start = np.eye(4)
start[:3, 3] = [0.32, 0, 0.3]
translated = relative_pose(start, delta_m=[0, 0, 0.02], reference="tcp")
orbited = relative_pose(start, rotvec_rad=[0, 0, np.pi / 2], center_m=[0, 0, 0])
```

第一项把 TCP 沿自身 Z 轴平移 20 mm。第二项将 TCP 绕基座 Z 轴旋转 90°，原点从 `[0.32, 0, 0.3]` 移到 `[0, 0.32, 0.3]`。

## PiPER 的配置与调用

`piper` 和 `piper_left` 共享 [piper_kinematics.json](../configs/piper_kinematics.json)。左臂和后臂均按提供的固件 `S-V1.9-1` 配置。[松灵版本说明](https://github.com/agilexrobotics/piper_ros/blob/noetic/README%28EN%29.md) 以 `S-V1.6-3` 为分界，含该版本及更新固件用 `dh_is_offset=1`，更早版本用 `0`。这是 SDK 的名义几何选择，不会修改控制器固件。每臂可单独配置。模型设置和标定共同参与工位版本摘要。

[松灵 SDK](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/kinematics/piper_fk.py) 使用改进 DH。每行依次乘 `Tx(a) Rx(alpha) Rz(q + theta0) Tz(d)`。下表为 `dh_is_offset=1`，便于对照，角度以度展示。[实现](../harness/motion/kinematics.py) 内部使用米、弧度。

| 关节 | a 前一轴 (m) | α 前一轴 (°) | d (m) | θ₀ (°) |
| --- | ---: | ---: | ---: | ---: |
| J1 | 0 | 0 | 0.123 | 0 |
| J2 | 0 | −90 | 0 | −172.22 |
| J3 | 0.28503 | 0 | 0 | −102.78 |
| J4 | −0.02198 | 90 | 0.25075 | 0 |
| J5 | 0 | −90 | 0 | 0 |
| J6 | 0 | 90 | 0.091 | 0 |

旧版只将 J2、J3 的 θ₀ 换成 −174.22°、−100.78°。对同一组关节角，两版法兰位置相差约 9.95 mm。把新版表逐行交给标准 DH 公式时，零位法兰会偏离正确解约 373.24 mm。这两项都是计算对照。

### 关节角与工具坐标

1. `get_joints.q_rad` 是校正角。默认适配器读取时加上各臂 `joint_offset_deg` 对应的弧度值，`move_j` 下发时扣除一次。如果设备本身使用校正角，配置 `joint_coordinates="corrected"`。不要给模型输入再加 2° 或再加零位补偿。
2. `robot_fk(arm, q_rad)` 返回该臂基座下的法兰与 TCP 位姿。当前 `T_link6_tcp` 由腕机两组外参推得，沿法兰局部 Z 正向 142.5 mm。使用 `T_base_tcp` 后无需再加夹爪长度。后臂输出以 `rear_base` 为参考，使用世界坐标目标前应先换系。
3. `robot_ik(arm, T_base_tcp, seed_rad)` 用同一套模型、工具和 SDK 名义关节限位做局部拟合。初值优先使用该臂 `get_joints.q_rad`。位置残差超过 0.01 mm 或旋转残差超过 0.0001 rad 时返回 `ik_residual_too_large`。这只衡量数值拟合。局部失败不能证明目标绝对不可达，拟合成功也没有验证碰撞、现场限位或实物精度。
4. 固件字段无法识别时返回 `unknown_piper_firmware`，固件与模型标志冲突时拒绝计算。`gaps` 非空时不要执行该候选。`get_end_pose` 和 `move_l` 继续使用控制器的笛卡尔模型，外部关节补偿不会重写控制器的位姿。

### 离线自检和实测对照

以下命令不打开设备。输入的全零向量是模型关节角。对应法兰中心为 `[56.127512, 0, 213.266268]` mm，TCP 为 `[198.085257, 0, 225.685961]` mm。原始编码器零值经补偿后通常不同。

```bash
./run.sh python -m tools.check_piper_dh
./run.sh --database :memory: call robot_fk --platform piper --args '{"arm":"left","q_rad":[0,0,0,0,0,0]}'
./run.sh python -m unittest tests.motion.test_piper_kinematics -v
```

仅在需要核对现场固件时使用 `./run.sh python -m tools.check_piper_dh --read-firmware`。它会打开 CAN、发送 SDK 初始化查询并读取版本，不使能、不发送运动、不改配置。可选 `--arm left` 或 `--arm rear`。`reported_firmware` 为实际读数，`same_nominal_model` 比较版本所对应的 DH 分支。

如有独立实测数据，可运行 `./run.sh python -m tools.check_piper_dh --samples measurements.json`。文件是 JSON 数组，每个元素对应同一静止姿态的一次测量。各字段如下。

| 字段 | 内容 |
| --- | --- |
| `arm` | `left` 或 `rear` |
| `q_raw_rad` | J1 至 J6 的六个原始反馈角，弧度，不能直接填已校正的 `get_joints.q_rad` |
| `tcp_base_m` | 独立测量的 TCP 中心在该臂基座下的三个坐标，米 |

每臂的 `tcp_position_error` 分别报告不使用补偿与使用补偿的位置误差中位数、P90、最大值和样本数。应覆盖实际作业区域与不同腕部姿态，保留未参与拟合的数据做验证。控制器回报或同一模型生成的参考点只能检查内部一致性。该命令不会改写补偿值，也不测量姿态误差或抓取成功率。

## 已知 DH 参数时求正逆运动学

默认使用 `convention="standard"`，每个旋转关节一行 `[a_m, alpha_rad, d_m, theta_offset_rad]`。按基座到末端的顺序相乘，单行变换为

\[
R_z(q_i+\theta_{0,i})\; T_z(d_i)\; T_x(a_i)\; R_x(\alpha_i).
\]

`T_end_tcp` 将工具坐标变换到最后一个 DH 坐标系。省略时将该末端坐标系作为 TCP。标定文件给出了腕机外参、基座变换和关节零位补偿，不能单独推导连杆几何。以下使用一个平面双关节算例用于验证计算。

```python
from harness.geometry import solve_fk, solve_ik

dh = [[0.25, 0, 0, 0], [0.15, 0, 0, 0]]
goal = solve_fk(dh, [0.3, -0.2])
fit = solve_ik(dh, goal, seed_rad=[0, 0])
print(fit["q_rad"], fit["position_error_m"], fit["rotation_error_rad"])
```

逆解从给定的关节初值进行局部最小二乘拟合，残差由位置差和相对姿态的旋转向量组成，分别以米和弧度直接参与计算。多解情况下初值可影响所得候选。输出包含关节角、拟合出的实际位姿、位置与旋转误差、求值次数。目标不可达时也返回候选及对应残差，计算本身不会移动设备。
