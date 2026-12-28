# DualAgent 工具会话

外部客户端请按 [MCP 接入指南](MCP.md) 连接、发现和调用工具。可用工具以当前连接的 `tools/list` 返回为准。会话对象和执行器由服务进程持有，旧版 Python 工具入口已退役。

本文说明内置规划器和本地执行器的工作方式。以下计划片段是内置规划器的输出。工具的参数、返回值、坐标系和限制见[工具参考](TOOL_REFERENCE.md)。

## 首轮全局任务步骤

任务需要 R 规划时，内置在线规划器在首轮同一条回复中给出 `global_plan` 和本轮指令。全局步骤通常为 3 至 5 个短句，允许 1 至 8 条，每条最多 64 字。最后一步说明如何核验结果。终端和监控页的首轮卡片会显示已通过校验的计划。

```json
{
  "global_plan": ["定位内存条和插槽", "抓取并对齐", "分段插入并复拍核验"],
  "estimated_rounds": 8,
  "steps": [{"tool": "capture_multi", "as": "views"}],
  "continue": true
}
```

E 仅执行 `steps`。后续请求携带初始计划供 R 参考，实际动作根据观测动态选择。内置规划器漏填或格式错误时拒绝本批次，按现有纠错预算补齐。直接复用本地只读技能时不额外请求 R。自定义规划器也会收到计划要求，旧版可选返回，设置 `require_global_plan = True` 可开启强制检查。

同一会话中，R 可以选择技能、组合既有工具或定义 Python 计算。E 持有传感器、数组、权限和调用预算。任务级的证据保存与恢复策略不变。

## 离线试用

在项目根目录运行以下命令。脚本会启动 MuJoCo 双 PiPER 插销场景、采集三相机图像，用本地预设回复验证调度，并在临时目录测量 PNG 导出。脚本退出后删除该临时目录。无需模型密钥。

```bash
MUJOCO_GL=egl python -m tools.verify_session
```

## 内部计划中的变量

一次任务中的嵌套分派共用工具预算。每步可以用 as 命名结果，省略时写入 last。顶层变量跨轮次可用，技能内部变量局部有效，技能默认返回最后一步，也可用 outputs 返回多项。用 `$变量.字段.0` 取列表元素，用 `$args.参数` 取形参。可用 remember 命名保存小结果。变量最多 128 项，每项最多 64 KiB。新定义默认只在本会话有效，显式验证发布后可在同一 runs 根目录复用。已有 generated_tools 中通过校验的视觉计算工具在会话开始时加载，同名版本会附带版本号。

## 让 R 自主规划

[装配指南](ASSEMBLY_AGENT.md) 说明如何为内置规划器配置模型和运动权限。会话提示词见 [session.md](dual_agent/session.md)。内置规划器使用 JSON 文本传递决策。

- E 在本地按名称、关键词匹配、技能类型和使用次数排序。首轮和后续轮次都列出内置操作的类型、用途和返回值，最相关的三项另附说明与示例。扩展工具默认列前 16 个候选，不附工具源码。名称和中文描述应写清目标与输出。筛选可能漏掉同义表达，已知名称可直接调用。
- 一次回复可包含多个步骤。`continue` 和 `inspect_image` 可请求下一轮。普通任务默认上限 3 次规划、64 次工具分派。自动恢复无法继续或达到预算时暂停，保留已完成步骤，详见[分层恢复与人工建议](TASK_RECOVERY.md)。
- R 显式给出 reuse=true，且首轮计划只有定义和最后一次无参技能调用，E 才考虑缓存原文到技能的映射。技能必须以采集开始，输入来自本次局部变量或常量。允许内置读取和检查通过的无额外包计算。禁止自动重复导出、看图或运动。后续相同原文可直接调用技能，每次仍重新采集。其他情况显式调用技能也可跳过规划。
- 默认禁止向 R 发图。装配命令使用 `--allow-images` 授权后，R 才能按需请求查看选中的图像。每轮最多 3 张缩略图，默认最长边 768，JPEG 有损。原图尺寸放在 original_shapes。精细几何要用原始矩阵和标定参数。启用外部模型后，请注意图片、任务文字和变量摘要会发往配置的服务。
- 会话统计中的 requests 记录规划请求数，calls 包括工具及嵌套分派，captures 统计相机批次，vision_hits 表示视觉中间结果复用，writes 只统计显式导出的新文件。视觉模型调用和 Python 工作进程耗时另计。

## 图像、空间与导出

| 工具 | 输入与返回值 |
|---|---|
| capture / capture_multi | 传 camera 或 cameras。可选 main、left_wrist、right_wrist。返回帧 ID 或相机名到帧 ID 的字典。一次调用底层 capture，单相机选择也可能渲染全部相机。 |
| get_camera / get_rgb / get_depth | 用同一个 frame 取得 K、operator_T_camera、时间戳、尺寸等，或 RGB、深度数据 ID。 |
| segment / depth / locate | 复用原视觉后端。分割和定位需 frame、target，可传 threshold。返回 masks、scores、objects 或融合 depth。相同帧、目标及阈值可复用分割，同一帧可复用深度。新帧重新测量。 |
| to_world / to_pixel | frame、uv 和可选光轴深度 z 转执行臂基座 XYZ，或 frame、xyz 转像素。未传 z 时用整数像素读取原始深度。 |
| triangulate | left、right 为同组帧 ID，uv_left、uv_right 为匹配像素。返回 xyz、error_px。检查时间、基线、正深度和重投影误差。 |
| cloud / transform_points | frame 加可选 mask、depth 得到基座系点云 ID。points 和 matrix 分别为 N×3 点和 4×4 刚体变换，可传列表或数据 ID。 |
| region | 只读。传入已有帧 `frame` 和 XYZ 边界 `lo`、`hi`，在 `operator_base` 下按米制闭区间裁剪原始深度点云，返回 `stats` 和 `roi`（CloudID）。无需创建技能。 |
| render_overlay | image 加可选布尔 mask、boxes（xyxy）、points（uv），返回新 RGB ID。 |
| save_artifact | ref 加可选 fmt。图像和掩码默认 PNG，其余默认 NPY，点云支持二进制 PLY。返回本地文件路径。 |

例如，要检查 SAM3 分割结果，可先从同一帧获取掩码和 RGB 引用，再生成叠加图。有多个匹配时，先核对目标身份。请从当前连接公布的工具中选择相应操作。

帧 ID 以 f_ 开头，数据 ID 以 a_ 开头。默认数组容量 256 MiB，最多 1024 项，按最近访问淘汰，旧引用失效时明确报错。该容量不包括临时计算、模型显存或进程开销。导出到 runs/artifacts 下各自的会话目录，同一数据和格式复用文件。不同帧像素有变化时仍需重新编码和写入。长期留存建议仅导出关键帧、异常和验收结果。

## 执行边界

机器人适配器只需提供 [Frame 协议](assembly/ports.py) 对应的 capture。外参随采集冻结，坐标变换使用 K、光轴深度和当时的 operator_T_camera，长度为米。适配器负责时间同步、深度对齐和从 TCP 与手眼标定计算外参。会话检查时间差，无法替代硬件同步。没有读取物体位姿的接口。阈值通过不代表达到 0.1 mm 精度。

执行器按权限校验工具和依赖。新工具计算之前，E 先解析输入并校验其来源。隔离代码只能处理数值标量和数组，返回标量、image、depth、mask、matrix 或 cloud，数组合计最多 32 MiB。输入输出优先通过共享内存临时文件传递，空间不足时可使用临时目录。声明 packages 沿用原有依赖流程，首次获取缺失包可能联网和写入依赖缓存。工具创建权限由服务端控制。

## 一次返回多项测量

内置技能可以先用 `cloud_stats` 获取点云统计，再仅在点数达到 30 时调用 `fit_plane`，最后通过 `outputs` 一次返回跨度、高度与拟合结果。

when 支持标量 eq、ne、lt、le、gt、ge 比较。跳过的步骤写入 null，同名历史值不会被返回。条件不会执行嵌套调用。可在一个批次内用 capture、cloud、crop_cloud 和该技能取得基座系测量。统计量只代表选中的点，拟合前仍须排除桌面和背景。

`artifact_source(ref)` 追踪当前会话数组的拍摄帧、相机、同步组、时间和可用性。仅唯一、未过期的原始 RGB 或深度句柄能自动找回帧。融合结果保留全部来源。自建计算按全部输入记录来源，无法判定代码实际使用了哪些像素。用不同帧的掩码与深度配对会被拒绝。

## 跨任务复用

发布需提供说明和 1 至 5 个独立样例，完整输出逐项相等才写入 `runs/session_library/<name>.json`。合成数组可用 `{"sample":"cloud","data":[[1,2,3]]}` 表示。样例与定义会落盘，只使用可保存的合成数据。验证数组与现场缓存隔离。每份文件至多 32 KiB，启动时按文件名读取前 32 份，核对版本摘要和当前权限，重跑样例。需要 create_tool 或 create_skill 以及 publish_tool 权限。校验失败会跳过。摘要仅用于发现内容变化。只从可信本地目录加载。清理 runs 时请保留 session_library。

仅支持无额外包的隔离计算和由内置几何工具组成的纯计算技能。不能发布相机采集、运动、历史帧或依赖会话变量的流程。加载验证耗用本地计算时间，不访问 R。相同结构的定义复用现有函数，其余按中英文关键词提示相近能力，不保证判断任意算法是否等价。

MuJoCo 会话默认只读，运动须单独授权。权限和预检见 [装配指南](ASSEMBLY_AGENT.md)。本功能没有接入真实机器人。

参数及中文注释见 [config.json](config.json) 的 session。外部 DUAL_AGENT_CONFIG 也需包含该组。测试见 [test_session.py](tests/test_session.py) 和 [verify_session.py](tools/verify_session.py)。
