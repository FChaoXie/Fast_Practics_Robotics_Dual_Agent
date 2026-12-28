# 通过 MCP 控制双臂仿真

每次 stdio 连接启动一台 MuJoCo 双 PiPER 工位。客户端负责观察和决策，服务端负责检查参数、预检运动、执行和记录。服务端不配置语言模型，也不需要 API 密钥。

## 工具定义

内置工具统一定义在 [robot_mcp/tools](robot_mcp/tools/)。每个文件中的 `TOOLS` 声明工具名、参数类型、返回值、说明和调用示例。[目录入口](robot_mcp/tools/__init__.py) 汇总各组，运行时根据权限和设备能力筛选。

| 类别 | 定义文件 | 代表工具 |
| --- | --- | --- |
| 工位与状态 | [workcell.py](robot_mcp/tools/workcell.py) | `get_robot_state`、`preview_motion` |
| 相机与视角 | [camera.py](robot_mcp/tools/camera.py) | `capture_multi`、`compare_views` |
| 视觉感知 | [perception.py](robot_mcp/tools/perception.py) | `segment`、`depth`、`locate` |
| 坐标转换 | [coordinates.py](robot_mcp/tools/coordinates.py) | `to_world`、`triangulate` |
| 点云 | [point_cloud.py](robot_mcp/tools/point_cloud.py) | `region`、`crop_cloud`、`cloud_stats` |
| 几何分析 | [geometry.py](robot_mcp/tools/geometry.py) | `fit_plane`、`estimate_obb` |
| 双臂运动 | [motion.py](robot_mcp/tools/motion.py) | `move_l`、`grip`、`look_at` |
| 装配测量 | [assembly.py](robot_mcp/tools/assembly.py) | `measure_assembly`、`check_ram_edges` |
| 数据与可视化 | [artifacts.py](robot_mcp/tools/artifacts.py) | `render_overlay`、`save_artifact` |
| 工具与技能 | [skills.py](robot_mcp/tools/skills.py) | `create_skill`、`publish_tool`、`execute_steps` |

修改工具说明或示例时，只需编辑对应的分类文件。参数默认值由 [注册表](dual_agent/registry.py) 从实际函数签名读取，[schema.py](robot_mcp/schema.py) 生成 MCP 输入规范。新增工具还需在执行层绑定实现。

## 启动

在项目根目录准备好 [仿真环境](UBUNTU.md)，使用 Python 3.11 及以上版本。将 `STORE` 指向数据目录，`ROBOT_PREFIX` 指向已有 Python 环境。已经激活目标环境时可以省略 `ROBOT_PREFIX`。

```bash
export PROJECT="$PWD"
export STORE="$HOME/dualrobot-data"
export ROBOT_PREFIX="$CONDA_PREFIX"
python -m pip install --target "$STORE/env/mcp" -r requirements-mcp.txt
bash tools/ram_sim.sh --live --images --generic
```

最后一条命令运行交互式 MCP 客户端。在终端逐行输入以下命令即可查询工位、采集图像并查看工具列表。

```text
list
get_workcell
capture_multi
search_tools {"query":"点云"}
quit
```

[项目级 Codex 配置](.codex/config.toml) 通过 `bash tools/ram_sim.sh --mcp` 启动同一个服务。使用已信任的项目，启动 Codex 前设置以上环境变量。默认只允许观察和计算。需要控制仿真时，在服务器的 `args` 中增加 `--allow-motion`，重启连接。也可从终端启动允许动作的客户端。

```bash
bash tools/ram_sim.sh --live --task ram --images --generic --allow-motion
```

| 选项 | 效果 |
| --- | --- |
| `--task ram\|peg\|lpeg` | 选择场景。默认 ram，初始位置随机，可用 `--seed` 复现 |
| `--images` | 在相机工具的 MCP 响应里附带 JPEG 预览。未开启时只返回引用及测量 |
| `--generic` | 不注册 `measure_assembly` 和 `check_ram_edges`，用于通用工具实验 |
| `--allow-motion` | 开放移动、夹爪和锁停工具。仅限仿真 |

## 调用约定

用 `tools/list` 查询当前权限下的参数和工具。用 `tools/call` 调用，返回值位于 `structuredContent.result`。当 `isError` 为真时，检查 `error` 和可选的 `step_index`、`candidates`。候选位姿仍须重新预检。失去运动回执时不要重发动作。

默认提供 50 个内置 MCP 工具，启用 `--allow-motion` 后为 59 个。`--generic` 在两种模式下各减少 2 个。以上数量不含自定义工具。

- 长度用米，角度用弧度。`move_l` 接受所选机械臂基座系的 4×4 TCP 位姿。点云默认使用操作臂基座系。
- RGB-D、点云和矩阵留在本地。用当前连接中的 `f_` 和 `a_` 引用访问。移动后用 `capture_after_move` 重拍，原图尺寸及拍摄时外参由 `get_camera` 返回。
- `execute_steps` 在 E 内依次执行，返回最后一步的值。用小写字母开头的 `as` 命名中间结果，后续以 `$名称` 引用。任一步失败会跳过后续步骤，已完成动作不会撤销。
- `create_skill` 组合已有工具，`create_tool` 在隔离进程中执行数值计算。新定义会更新工具列表。使用 `publish_tool` 和独立样例验证后，纯计算工具可在同一个 `STORE` 下跨会话复用。Python 计算需要 Linux、bubblewrap 和 libseccomp。
- `segment`、`depth`、`locate` 需要单独准备本地模型。权重目录为 `$STORE/weights/sam3` 和 `$STORE/weights/lingbot-depth`，详见 [视觉环境](UBUNTU.md)。

只读工具 `region(frame, lo, hi)` 在上述各模式下均可直接使用，无需 `create_skill`。它使用已有帧的原始深度，在 `operator_base` 系中按 XYZ 闭区间裁剪，单位为米。结果包含区域统计 `stats` 和点云引用 `roi`（CloudID）。

例如，向 `execute_steps` 传入以下参数，采集主相机画面并测量其中一个区域。

```json
{
  "steps": [
    {"tool": "capture", "args": {"camera": "main"}, "as": "view"},
    {"tool": "region", "args": {"frame": "$view", "lo": [0.2, -0.15, 0], "hi": [0.45, 0.15, 0.1]}}
  ]
}
```

运行记录写入 `$STORE/runs/<场景>-mcp-*/`。关闭连接后才保存轨迹和 RAM 几何评估。几何通过只表示仿真位姿满足测试容差，未验证锁扣或电气连接。
