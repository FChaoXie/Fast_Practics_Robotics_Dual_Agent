# 与原项目 main 的能力对照

2026 年 12 月 29 日核对 GitHub [main · 9674f16](https://github.com/FChaoXie/Fast_Practics_Robotics_Dual_Agent/tree/9674f163c5e043094610d3ec128e39468840f5ab)。本地对照资料为同一提交的 `TOOL_REFERENCE.md`、`TASK_RECOVERY.md`、`RECOVERY.md`、`AUTONOMY.md`、`dual_agent/` 和 `portable_demo/main.csv`。

**原有 63 个名称都在新目录中。** 新项目使用独立实现，共 118 个内置名称，含别名。六个工位都可以查询这些名称。能否执行取决于设备、输入、模型与动作状态。真机尚需逐项验收。

| 核对范围 | 原有名称 | 已注册且有处理函数 |
|---|---:|---:|
| 旧双臂 MuJoCo 初始目录 | 58 | 58 |
| 旧 VirtualStation 初始目录 | 30 | 30 |
| 旧目录外的单步 `measure` | 1 | 1 |
| 去重合计 | 63 | 63 |

两份初始目录共享 26 个名称。虚拟工位多出 `inspect`、`preview`、`reframe_sim`、`probe_sim`。旧的 `measure` 是动态调度单步，在两份初始目录中均未注册。新项目将这五项都作为技能提供。以上计数不含用户后续发布的定义。

## 如何核对

以下命令在项目根目录运行，读取工位配置、注册表和测试夹具，不打开真机。完整名称及参数见[工具目录](tools.md)。`catalog` 输出的 `missing` 仅表示配置中缺少的依赖，不能验证设备在线、模型文件完整或运动可达。

```bash
./run.sh catalog --platform mujoco_dual --compare-with piper
./run.sh catalog --platform piper --query contact_probe
/usr/bin/python3 -m unittest tests.registry.test_main_catalog tests.registry.test_compat_tools tests.registry.test_cloud_tools \
    tests.registry.test_assembly_tools tests.registry.test_virtual_skills tests.motion.test_movement_tools \
    tests.perception.test_learned_vision tests.resilience.test_recovery tests.resilience.test_supervision
```

## 旧调用迁移

任务仍可通过 `$变量.字段` 传递结果。原先的 `FrameID`、`ArtifactID` 字符串不能跨项目复用。新会话传递帧字典和 NumPy 数组，SQLite 只保留事件摘要和可恢复的输入来源。需要完整数组时使用 `save_artifact` 或 `--save-frame`。

| 场景 | 新接口和重要差异 |
|---|---|
| 多机采集 | `capture_multi`、`capture_after_move` 均可取多机图。真机按路采集，主机收帧时间不能证明曝光同步或在运动完成之后。使用 `receipt` 读取单次运动后观测时还需核对 `completion_reported` 与 `exposure_after_completion`。 |
| 统计与质量 | `mask_stats` 的 `box` 为含端点的边界，`bbox_px` 为左上角及宽高。`depth_stats` 可省略掩码，给出有效数、P05、P95 和 P90−P10。`evaluate_view` 比较全图，`check_quality` 按任务要求评估目标区。 |
| 标定与几何 | `cloud`、`to_world`、`to_pixel` 使用曝光对应的 `T_world_camera`。双 PiPER 配置的世界系与左臂基座重合。已知来源冲突的掩码与深度会被拒绝。三角测量要求同一同步组或明确静态场景，返回 `xyz`、`error_px`、`ray_gap_m`。任务自行指定误差上限。 |
| 语义与点云 | `segment`、`depth`、`locate` 对应 SAM3、LingBot-Depth 和联合定位。模型需分别安装及验证，详见[视觉依赖](learned_vision.md)。点云裁剪、合并、过滤、截面、轮廓及拟合通过数组直接衔接。合并前须先统一坐标系。 |
| 装配 | `measure_assembly` 用单帧选择器或多视角 `views` 测位移。多视角无需预填类别、尺寸或颜色，优先用各机位实例掩码。无掩码时按水平工作台的可分离高度层给候选。旧 peg/lpeg 在高度不可分时可退回演示颜色。通用 `measure_end_levels` 和兼容名 `check_ram_edges` 支持指定纵轴 `axis_xy`。已知运动前旧图会被拒绝。两端等高不能说明插入完成。见[测量说明](vision.md)。 |
| 状态与动作 | `get_joints` 通过 `q_rad` 返回关节角。兼容 `move_j(q=...)`、`move_l(base_T_tcp=...)`、`grip(width=...)`、`adjust_view(delta_rad=...)`。`look_at(xyz=...)` 会请求腕机运动，纯计算用 `propose_view`。PiPER 需要 `speed_percent` 或 `effort_nm`，不把旧速度值直接换算为百分比。 |
| 预演与停止 | MuJoCo 的 `preview_motion(action,arm,target)` 在独立状态逐步检查环境、自碰和臂间接触。离散结果见 `contact_check`，不能证明连续路径无碰撞。其他后端的 `geometry_only` 只检查几何路径。双 PiPER 的执行层另外进行[臂间胶囊检测](inter_arm.md)。`stop_motion` 锁定同台账下整工位的后续写入，无参数时向全部已配置臂发出停止请求，`arm` 可限定目标臂。PiPER 请求不证明实际静止，处置与解锁见[硬件说明](hardware.md)。 |
| 工具创建 | `create_skill` 支持条件分支与多项输出。子步骤报告证据缺口时停止后续步骤。`create_tool` 支持声明式表达式和 `compute(s,a)` 数值子集，可通过 `get_rgb`、`get_depth` 绑定已有帧。`package_call` 可临时解析、安装并在隔离进程调用二进制 Python 包。详见[四级扩展](autonomy.md)。 |
| 复用与发布 | `publish_tool(definition=...)` 仅保留候选。命名发布用 `name` 和 1 至 5 组 `args/expect` 样例，在无设备的目录验证。即使测试跳过某分支，其中含设备操作也不能通过纯计算发布。版本切换与历史任务互相独立。 |
| 模型复核 | 每轮 RGB 图片无固定张数上限。默认允许 `inspect_image` 和分割失败后自动附图，任务可设置 `constraints.allow_image_upload=false` 禁用。服务拒绝过大请求时在模型预算内[压缩或分批](learned_vision.md#模型服务拒绝过大请求时)。只在本机验证可选 `--planner local`。 |

## 任务恢复

- CLI 的 `run` 和 `resume` 以及 Python 的 `ToolSession.run` 和 `follow` 是持续任务入口。默认依次执行本地修复、模型修订和人工等待。只读工具可重采或在设备未指定时换机。没有可用模型、预算用尽或仍缺证据时保存问题并等待。显式 `--once`、`call_tool` 和 `run_task` 保留单次返回方式。
- 任务预算累计模型请求、工具调用、人工求助及采集次数，按阶段记录本地修复和模型修订。相同输入的确定性计算错误最多缓存 128 个。人工可用 `/retry`、`/extend`、`/steps` 或 `/verify`，也可从其他终端使用 `advise`。暂停、取消和命令核对分别处理。
- `check_quality` 返回的缺口会阻断组合技能的后续动作。需要对每项运动重新检查时，在任务中配置 `constraints.quality_before_motion` 及其 `criteria`。没有已知参考值时，深度离散度无法证明毫米级绝对精度。缺少阈值时系统不会代为选择精度要求。
- 视觉推理可做输入规范化、对比度重试、原始深度小孔插值和无畸变备用射线投影。联合定位可保留部分观测，未满足要求仍报告缺口。本地推理直接加载模型，未移植旧常驻服务实例的身份复查流程。
- 提交意图和回执按工位及步骤记录。未决动作优先对账，锁停需另行核对，文字建议无法解锁。恢复依赖可用的台账和执行进程，系统掉电或进程被终止后需显式恢复。

真机和仿真共享 `run_recipe` 和四个实测试探技能。换视多候选使用 `activate_observe`，抓放使用 `pick_and_place`。详见[本地感知、试探与抓放](manipulation.md)。

## 多视角重试和接触

跨平台复用按作用、设备写入属性和观测类型比较。使用 `search_tools(equivalent_to="probe_sim")` 查看当前工位的等效候选。任务可以用 `required_effects` 选择作用，`provider_inputs` 分别指定不同接口的参数。真机使用独立的 `probe_contact` 实现 `contact_probe`，需要工位受保护控制器与标定力反馈。`preview_contacts` 需要接触场景预演能力。当前 PiPER 工位均缺失，详见[作用覆盖与限制](effects.md)。

`reframe_sim` 可在真机和仿真中为初始 `T_base_camera` 追加至多三个 `candidate_poses`，结合 `max_center_error_px` 与区域深度依次复测。原先的离散槽位已改为调用者显式给出的 4×4 位姿。

`probe_sim` 使用模拟后端的 TCP 反馈、虚拟弹簧或只读采样函数。每次尝试前先核算探触和回退所需的调用额度。收到完成回执后采样，确认释放后才允许从剩余候选中按反馈选下一项。可用 `min_normal_n` 与 `max_lateral_n` 验收。未收到动作回执时优先核对。该技能不向 PiPER 发送虚拟探触，也不与需要每次运动前重新拍照的约束组合。

以下示例只使用内存仿真器，先在 X 偏离 10 mm 处探触，回退后选择偏差更小的候选。两个探触各有一次回退，预期最终候选索引为 2、共四次写入。

```bash
/usr/bin/python3 - <<'PY'
from contextlib import closing
import numpy as np
from harness import Journal, ToolSession, Workcell, read_cell

def pose(x, z):
    t = np.eye(4)
    t[:3, 3] = [x, 0, z]
    return t.tolist()

with Workcell(*read_cell("sim")) as cell, closing(Journal(":memory:")) as log:
    session = ToolSession(cell, journal=log)
    result = session.call_tool(
        "probe_sim", arm="left", T_base_probe=pose(.010, .013), T_base_retreat=pose(.010, .030),
        contact={"plane_z_m": .015, "stiffness_n_m": 500.,
                 "center_xy_m": [0, 0], "lateral_stiffness_n_m": 10.},
        candidate_poses=[pose(.009, .013), pose(0, .013)], min_normal_n=.5, max_lateral_n=.01)
    print(result["candidate"], result["gaps"], len(cell.backend.writes))
PY
```
