# 双 PiPER 主动视觉装配台

本页的装配动作限 MuJoCo 仿真。[真机独立入口](../PIPER_BACKEND.md)支持只读反馈、预检和受控运动驱动。当前真机配置禁止写入。软件锁停无法代替硬件急停。请勿把示例动作序列接到实机。

## 搭建与复现

按 [Ubuntu 复现指南](../UBUNTU.md) 安装仿真依赖，激活 Robot_Agent 后在项目根目录运行。模型已随模块放在 assets/piper，来源、提交号、MIT 许可见该目录。无需启动视觉模型服务或在线大模型。

```bash
cd "$HOME/python_project/Fast_Practics_Agent_System/DualRobotAgent"
PY=python
export MUJOCO_GL=egl
# 新环境安装时执行 "$PY" -m pip install -r assembly/requirements.txt
"$PY" -m assembly peg --mode scan
"$PY" -m assembly peg --mode attempt --clearance-mm 1
"$PY" -m assembly peg --mode attempt --clearance-mm 0.1
"$PY" -m assembly lpeg --mode attempt
"$PY" -m assembly ram --mode attempt
"$PY" -m unittest -v assembly.test_cell
TMPDIR=/dev/shm "$PY" -m unittest discover -s tests
```

- capture 只采三路同步帧。scan 为默认模式，实际驱动 observer 的第一个关节运动 0.14 rad，再拍摄。固定相机不动，执行臂相机保持安装位姿。两个角色的腕部相机名分别为 left_wrist 与 right_wrist。
- attempt 为独立视觉基线。根据两腕校正 RGB 和深度提取颜色区域，用已知桌面平面、零件尺寸与顶面高度筛点，估算平面中心后抓取、搬运、分段下降。仅适用于示例朝向、颜色及摆放范围。它不读取物体位姿，不执行大模型规划。默认轴向固定，只随机平移。观察臂换视角在 scan 中测试，attempt 中使用两腕初始视角。停止或释放均需复核，不能按进程返回码判成功。
- --seed 选择摆放及深度噪声种子，默认 42。--ideal-depth 关闭噪声和量化，用作对照。--rig 指定 rig.json 的副本。--out 指定新目录。--realtime 在等待外部决策期间继续推进物理时间，按墙钟尽力同步，不保证实时性。默认按指令推进，适合可重复调试，等待推理时会暂停。
- runs 下每个阶段保存 preview.jpg，三台相机各保存 rgb.png、depth_m.npy、intrinsics.txt、frame.json。深度是米制光轴 Z，0 表示无效，使用 RGBD.load 读取 NPY 时要设 units_per_m=1。时间戳是模拟秒数。
- 采集和真实控制调用必须从受信的宿主发出。新工具只接收选定传感器数据。仿真子进程只提供白名单方法，未提供模型、碰撞 ID、物体真值或成功标志。此隔离用于接口分工，不是防恶意代码的安全边界。盲测时种子、场景源文件和离线测评器都不提供给规划器。

## 接入 DualRobotAgent

```python
from assembly.client import Sim

def run():
    with Sim("peg", realtime=True) as cell:
        f = cell.capture()["right_wrist"]
        rgbd = f.rgbd()  # 可传给 agent.observe(rgbd, task="segment", target="peg")
        # u,v 取自视觉工具的有效目标像素，单像素仅代表可见表面
        # xyz = f.point(u, v)
        q = cell.state("observer").q
        q[0] += 0.08
        cell.move_j("observer", q)
        updated = cell.capture()

if __name__ == "__main__":
    run()
```

ports.Workcell 是接口边界，调用者依赖 state、capture、move_j、move_l、grip、close。运动目标用各臂自身基座系，Frame.point 返回操作臂基座系。state.q 单位 rad，width 是夹爪总开度 m。move_l 使用 4x4 齐次矩阵，旋转部分为 TCP 到基座的旋转。调用观察臂 MoveL 前须左乘观察臂基座变换的逆。后续 UR3 或 Isaac 后端实现同一接口，各自提供机型、关节、TCP、工具、传感器及控制适配。不要直接把 PiPER 的关节号、夹爪或增益复制给其他型号。

## 相机、标定与控制

[双 PiPER 实测标定与快照读取](calibration/piper/README.md) 使用独立的离线入口 `python -m assembly.piper_calibration`。根目录 result.json 中的 8 个手眼和基座矩阵直接用于双臂坐标计算，6 个参考姿态矩阵用于闭环核对。以下 rig.json 用于仿真。

rig.json 全部位移用 m，角度用 rad。A_T_B 将 B 中的列向量转换到 A。布置值仅为示例。当前世界系选择执行臂基座系，其 operator_T_base 必须保持单位阵。更换标定请按以下顺序进行。

1. 核对 [松灵模型](https://github.com/agilexrobotics/piper_ros) 与真机版本、关节正方向、零位、夹爪宽度与法兰到 TCP 偏移。使用真实台架尺寸填写观察臂 operator_T_base。
2. 相机分别设置 tcp_T_camera 或固定的 operator_T_camera。相机约定为 OpenCV 光学坐标，右、下、前。若手眼给出 flange_T_camera，先计算 inv(flange_T_tcp) 乘 flange_T_camera。输入格式为 [x,y,z,roll,pitch,yaw]，旋转为 Rz Ry Rx。改变安装位置后同步调整 scene.py 支架碰撞体。
3. 在各相机项中增加 K 数组 [fx,fy,cx,cy]，取实际分辨率和校正模式下的 RGB 内参。缺省按视场角估算。三路默认为 1280x800，名义最高 30 Hz 成组采样，按请求渲染，没有承诺吞吐。腕部使用 [Gemini 305](https://www.orbbec.com/gemini-305/) 的 18 mm 基线、88°×65° 深度视场，全局使用 [Gemini 336L](https://www.orbbec.com/products/stereo-vision-camera/gemini-336l/) 的 95 mm 基线、90°×65° 深度视场。两者采用 94°×68° RGB 视场。深度近似为已对齐 RGB 的渲染 Z，加视场裁剪、量化、边缘空洞及与距离平方相关的噪声。未复现红外主动双目、畸变、反射、曝光、多机干扰与延迟。
4. 用实测相机对同一标定板采多帧，检查重投影残差和跨臂坐标偏差。腕部坐标链为 operator_T_base × FK(q曝光) × flange_T_tcp × tcp_T_camera × [Z K⁻¹(u,v,1),1]。仿真用同一参数生成物理安装和估算外参，因此零偏差只说明代码自洽。真实迁移需另加误差并实测。
5. MoveJ 用限速限加速度的平滑关节轨迹，MoveL 做直线平移与旋转插值，沿路径预求 IK 后通过有限力矩关节伺服执行。抓取依靠摩擦和重力，没有把零件绑定到夹爪。参考 [PiPER SDK](https://github.com/agilexrobotics/piper_sdk) 的关节与直线运动语义。速度、增益、阻尼、力矩限幅和偏置补偿均为仿真近似，未复刻 CAN 时序与固件。实测多组空载及负载阶跃响应、跟踪误差、开度与夹持力后再辨识。没有六维力传感器输入。

## 碰撞与验收

peg 为直径 10 mm、长度 44 mm 的圆销，孔由 128 个切向壁面组成。0.1 mm 表示直径差，单边 50 μm。lpeg 截面为 16×12 mm 减去 10×6 mm 缺角。ram 为简化的直立 DIMM、供料支撑、缺口、导向槽、弹性端片，无完整卡扣锁止、电触点和 PCB 弯曲模型。内部接触时间步 0.25 ms，有限刚度会有数值穿透。仅排除每台臂的底座与第一连杆的相邻自碰撞。

test_cell.py 为独立离线评估，包含 40/60 μm 静态偏心量规、居中及偏置释放、三相机与运动核验、默认种子 RAM 和 1 mm 圆销感知装配。量规能分辨孔沿不等于动态精度达到 50 μm。正式评价应扫间隙、偏角、接触速度、摩擦、标定误差和时间步，记录穿透峰值、最终装配深度、滑动和失败率。切勿按单次松爪或命令成功认定装配完成。
