# 双 PiPER 实测标定

实时与离线入口共用根目录 [result.json](../../../result.json)。`PiperCalibration.transforms_m` 按原名保存 14 个矩阵，`scope` 区分 8 个运行时变换和 6 个参考姿态变换。A 臂和三相机原始文件用于交叉核对。执行 `python -m tools.run_piper_real --check` 可查看各矩阵的适用范围和全部静态阻塞项。

[离线加载程序](../../piper_calibration.py) 使用 A 基座作为操作臂坐标系。A 为 operator，B 为 observer。原始标定使用列向量，矩阵名的目标系在前，来源系在后。JSON 中的平移为毫米，程序返回的矩阵平移为米，旋转保持不变。源文件中的绝对路径仅用于追溯，加载不依赖标定目录。

|项目相机|硬件与序列号|当前可用范围|
|---|---|---|
|main，快照目录 head|D435i · 337122072504|固定机到 A 基座。固定机与 A 基座相对安装须与标定时一致|
|left_wrist|Gemini 305 · CV2B9610004M|A 腕机到 A 的 CAN 末端，另需曝光对应的 A 末端反馈|
|right_wrist|Gemini 305 · CV2B9610000F|使用 B 手眼、B 的 CAN 末端和双基座变换。将图像投影到 A 基座还需与曝光对应的 B 末端反馈|

## 640×480 实时配准

[camera_intrinsics.json](camera_intrinsics.json) 只包含三机序列号、运行时内参、畸变、深度单位和各机内部深度到彩色的刚体变换。变换平移为毫米，加载时转换到米，深度单位为每计数对应的米数。固定机使用 [head_calibration.json](head_calibration.json) 中验收过的运行时裁剪内参。手眼和双基座外参只采用项目根目录的 `result.json`。不同分辨率的归档内参不替代运行时内参。

## 文件与原始数据

原目录为 `~/Documents/2026-12-26_双PiPER标定/`。下表前四份文件为原始 JSON 副本。B 的复算文件仅记录未通过的原因，未参与任何矩阵拟合。

|文件|原目录下的路径|
|---|---|
|[A 臂手眼](arm_a.json)|`04_A臂手眼标定/离线求解_20261227_143655_393718/result.json`|
|[固定姿态三相机关系](rig_reference.json)|`03_三相机多姿态标定/离线求解_20261226_164527_866988/result.json`|
|[B 臂误差](b_validation.json)|`10_移板手眼标定/B臂/批次_20261227_151117_529939/双相机误差_第06至20组_20261227_152127_186159/误差.json`|
|[B 臂复算状态](b_solve.json)|`10_移板手眼标定/B臂/批次_20261227_151117_529939/复算_20261227_154510_357764/result.json`|

[B 腕机到 D435i 的固定姿态矩阵](b_reference.json) 使用上述 B 批次中第 6–16 组拟合，第 17–20 组留出。第 1–5 组已排除。两路各自用原标定内参和 15 mm 标称格长求板位姿，再以每组等权的共同角点三维距离拟合刚体变换，逐分量使用 soft_l1 损失，尺度 1 mm。记录中同时保留了该批次的 B 末端位姿。15 组末端位姿相同，因此不能由这些数据独立确定 B 腕机到 B 末端的矩阵。

## 固定机械臂、移动标定板的复算

[复算数据与矩阵](moving_board_recheck.json) 仅供离线检查。A 臂用 04 批次通过验证的固定机到 A 基座外参作基准，移板第 1–16 组拟合，第 17–20 组留出。手眼平移与原 A 矩阵相差 1.284 mm，旋转相差 0.311°。移板留出 RMS 为 1.128 mm，回放 04 批次的四个换姿留出组得到 1.622 mm。程序核对 result.json 与 arm_a.json 的矩阵一致性。


## 离线使用

在仓库根目录激活本地硬件环境后运行。第二条命令可选，需要已有的本地 RGB-D 快照（含 status.json）。

```bash
source .venv/bin/activate
python -m assembly.piper_calibration
python -m assembly.piper_calibration --snapshot runs/local-snapshot
python -m unittest discover -s tests -p test_piper_calibration.py
```

```python
from assembly.piper_calibration import PiperCalibration, load_snapshot

cal = PiperCalibration()
views = load_snapshot("runs/local-snapshot")
base_A_T_main = cal.operator_T_camera("main")
# 以下输入来自 A 臂标定第 17 组，仅示范历史姿态的坐标计算。
base_A_T_wrist_A = cal.operator_T_camera(
    "left_wrist", can_A_mm_deg=[358.722, -107.949, 314.183, 178.987, 16.849, 167.129]
)
```

`cal.frame(camera, serial, rgbd, stamp, can_A_mm_deg=...)` 校验设备并构造项目的 `assembly.ports.Frame`。A 末端输入顺序为 x、y、z、rx、ry、rz，单位 mm 和度，旋转顺序 Rz Ry Rx。CAN 末端不能替代已标定的工具 TCP。不得将示例姿态用于其他时刻的图像。快照无硬件同步，加载程序不会自动用读图后的关节反馈生成世界位姿。

`load_snapshot` 读取实际矫正后的 intrinsics.txt 和米制深度，不会把标定时高分辨率的原始内参套到 640×480 图像上。三机批次的六个矩阵仅对应 12 月 26 日采集时的固定腕姿。B 单独移板批次的参考姿态与三机批次不同。两批次不能混用或替代手眼矩阵。

## 验证范围

根目录 `result.json` 中 B 臂的两组矩阵与 2026-12-27 16:27:59 离线诊断报告相同。原报告的 `diagnostic_only` 为 true，`metrics.passed` 为 true。



