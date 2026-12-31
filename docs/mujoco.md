# MuJoCo 仿真工位

`configs/mujoco.json` 默认使用现场独立的演示场景。工作台上有一块可移动的红色工件、一块固定的蓝色夹具、一条六轴串联臂、平行夹爪和一台俯视相机。几何尺寸与动力学参数只用于仿真示例。PiPER 的实测标定数据留在真机配置中。

## 本机运行

在项目根目录执行以下命令。该环境已包含 MuJoCo 2.3.7、NumPy、SciPy 和 OpenCV。

```bash
/home/casia101/anaconda3/envs/lerobot/bin/python -m unittest tests.adapters.test_mujoco -v
```

在新环境中可以安装 `mujoco==2.3.7 numpy scipy opencv-python`。示例在 Linux 上通过 EGL 离屏渲染。若需切换上下文，在导入 MuJoCo 前设置 `MUJOCO_GL`，环境变量优先于配置中的 `gl`。

用同一套感知函数读取一帧并计算红色区域的三维位置。

```python
from harness.cell import Workcell, read_cell
from harness.vision import measure_region

with Workcell(*read_cell("mujoco")) as cell:
    frame = cell.capture("fixed")
    result = measure_region(frame, lower=[150, 0, 0], upper=[255, 100, 100])
    print(result["median_m"], result["point_world_m"])
```

初始场景的工件上表面离相机约 0.900 m，区域中心世界坐标约为 `[0.38, -0.17, 0.05]` m。将两个 RGB 边界换成 `[0, 0, 150]` 和 `[100, 100, 255]` 可测蓝色夹具，深度约为 0.914 m。

## 增减仿真设备

内建场景按 `devices` 动态生成。添加以下两个设备可同时使用一条七轴臂和它的腕部相机。末端没有夹爪也能读关节、读位姿或移动。

```json
[
  {"id":"aux","kind":"arm","dof":7,"gripper":false,"pos":[0,0.38,0]},
  {"id":"aux_eye","kind":"camera","mounted_on":"aux","size":[320,240]}
]
```

`pos` 使用米，`quat` 使用 MuJoCo 的 wxyz 顺序。臂的安装位姿相对世界系，腕机安装位姿相对对应法兰。相机支持 `fovy` 垂直视场角，单位为度。渲染结果采用 OpenCV 光学系，X 向右、Y 向下、Z 向前。RGB 和深度对应同一场景状态，深度值是以米计的光轴 Z 坐标。每次采集有唯一的 `frame_id`。同一会话中仿真时间不变时，多台相机共用 `sync_id`。

## 替换为自己的 MJCF

将工位顶层的 `model_path` 设为 MJCF 路径。相对路径从工位配置所在目录解析。此时直接读取模型中的物体、相机和机械臂，`devices` 用来给模型中的部件起稳定的逻辑名称。按接口中的关节顺序填写 `joints`，再按相同顺序填写对应的 `actuators`。二者在 XML 中可以任意排序。

```json
{
  "platform": "mujoco",
  "workcell_id": "custom_lab",
  "gl": "egl",
  "model_path": "scenes/bench.xml",
  "reference_frame": "world",
  "devices": [
    {
      "id": "arm", "kind": "arm", "dof": 3, "gripper": true,
      "base": "robot_base", "flange": "tool_plate", "tcp": "tool_center",
      "joints": ["yaw","shoulder","elbow"],
      "actuators": ["drive_yaw","drive_shoulder","drive_elbow"],
      "finger_joints": ["slide_left","slide_right"],
      "finger_actuators": ["motor_left","motor_right"]
    },
    {"id": "overhead", "kind": "camera", "camera_name": "cam_top", "size": [320,240]}
  ]
}
```

`base` 对应 body，`flange` 和 `tcp` 对应 site，`camera_name` 对应透视 camera。相机内参从图像尺寸和垂直视场角推导，假设主点居中且像素为正方形。臂的每一轴对应一个 hinge 和一个直接位置控制执行器。夹爪按平移关节正方向张开，各指行程相加得到开度。耦合手指、非单位传动比、电流控制和偏心投影模型需要在适配器中加入相应映射。

## 在独立仿真状态中预演接触

以下命令只在 MuJoCo 双臂场景中预演操作臂转动，保留原工位状态和仿真时钟，不产生动作回执。

```bash
HARNESS_PYTHON=/home/casia101/anaconda3/envs/lerobot/bin/python \
  ./run.sh call preview_motion --platform mujoco_dual \
  --args '{"action":"move_j","arm":"operator","target":[1.57,0,0,0,0,0],"samples":3}'
```

指定 `move_j`、`move_l`、`grip` 或 `set_gripper_width` 和明确的 `target` 时，MuJoCo 返回 `status=mujoco_sampled`。预演使用单独的 `MjData` 和与执行器相同的控制轨迹。顶层 `samples` 控制几何插值路径的显示点数，`speed` 只用于几何耗时估计。物理仿真由 `trajectory_steps`、`settle_steps` 和场景时间步长决定。其他后端仍返回 `geometry_only`。仅提供起终位姿的调用仍只计算插值。

| `contact_check` 字段 | 说明 |
|---|---|
| `samples`、`interval_s`、`duration_s` | 初始状态及每个积分步后的接触采样数、采样间隔和仿真时长。默认共 381 次，含初始 1 次、轨迹 200 步和保持 180 步 |
| `contacts` | 按刚性几何体 ID 对汇总仅涉及被预演臂的接触。根据工位配置的基座子树将接触归为环境 `environment`、同臂 `self` 和其他机械臂 `other_arm` |
| `new_pairs` | 初始时没有、在后续采样中首次出现的接触对数量 |
| `predicted` | 预演结束时的关节、TCP 位姿或夹爪开度。该字段可用于检查执行跟踪误差 |

每对接触带有 `initial` 和 `finger_contact`，并记录 `first_step`、`last_step`、出现的采样次数及最小有符号间距 `min_distance_m`。例如，闭合夹爪在初始状态就可能有两指接触，抓取也可能主动接触工件。调用方应按任务判别，工具不会据此自动判定失败。接触表受场景几何体、接触过滤、裕量和离散时间步长影响，不覆盖柔性体接触。没有记录到接触不能证明连续轨迹无碰撞，也不能据此判断真机安全。

## 结果的含义

- `get_joints`、`get_joint_velocities` 分别按关节的 qpos 和 DOF 地址读取，单位为 rad 和 rad/s。自由工件的位姿或其他臂不会混入读数。
- `get_end_pose` 同时返回基座系下的 TCP 和法兰位姿，以及世界系下的基座位姿。演示臂的 TCP 沿法兰局部 Z 轴平移 0.07 m。
- `move_j` 和 `set_gripper_width` 线性插值生成关节参考，实际关节状态由物理引擎积分。默认每次生成 200 个参考点，再保持终点参考 180 个仿真步。
- `move_l` 对 TCP 位置作直线插值，姿态沿相对旋转轴插值，用阻尼雅可比逆解生成关节参考。接触、奇异位形或目标超出工作空间都可能使实测轨迹偏离参考直线。
- `COMPLETED` 表示本次积分已结束。`observed` 保存本次末端或夹爪的实际反馈。目标到达、夹持是否成立和装配是否成功分别由任务验收判断。

## 跨进程续行

`snapshot()` 使用 MuJoCo 的 `mj_getState` 读取积分所需的状态，返回可序列化为 JSON 的字典。它包括仿真时间、自由工件和机械臂的位置与速度、执行器内部状态、控制输入、外力及求解器热启动信息。用相同的模型和 MuJoCo 版本新建仿真实例后，`restore(state)` 通过 `mj_setState` 还原这些量，再计算 TCP、相机等派生位姿。恢复过程不推进仿真时钟。

下面是后端层的独立示例，两个实例之间只传递 JSON。

```python
import json
from harness.adapters.mujoco import Mujoco
from harness.cell import read_cell

first = Mujoco(*read_cell("mujoco"))
first.call("left", "set_gripper_width", width_m=0.03)
payload = json.dumps(first.snapshot())
first.close()

second = Mujoco(*read_cell("mujoco"))
second.restore(json.loads(payload))
print(second.call("left", "get_gripper_feedback"))
second.close()
```

快照只描述模拟器的动态状态。场景模型、设备配置、渲染上下文和历史图像均不在里面。重新采集生成新的帧 ID 和同步分组。任务进度与动作回执由会话单独记录。真机不会通过这些 API 改写关节或物体状态。

`camera_mount("aux_eye")` 依据相机设备的 `mounted_on` 找到对应机械臂，直接从模型求出 `T_camera_tcp`。它适用于刚性安装的腕部相机，不需要渲染图像。示例里的位置执行器在初始时已工作，因此 `enable_arm` 返回 `already_enabled=true`，不推进仿真时间。
