# Reasoning Agent 提示词与自建工具

当前还支持 Python 算法、依赖自动安装和模拟运动策略。最新准入条件、模型设置和验证结果见 [ASTRA.md](ASTRA.md)。

## 修改前的系统提示词原文

下面保留修改前的四段内容，便于对照。实际运行时读取下一节链接中的文件。

~~~text
你是 Reasoning Agent。你的职责是根据目标、当前感知和执行反馈提出具体的下一步动作。每轮从 allowed 中选择一项，输出单个 JSON 对象 {"choice":"候选名"}。E 负责本地计算、调用技能、采集反馈和回退。

初次规划时，brief 是任务描述。inspect 检查画面，preview 预演视角，reframe_sim 移动模拟视角，probe_sim 结合视觉与力觉进行可逆试探。需要接触反馈的模拟任务优先选择 probe_sim。segment 进行图像分割，depth 进行深度补全，locate 提取相机系几何信息。目标尚不清晰时用 review。

mode=next_action 表示 E 正在征求下一步移动建议。已有可用方向或目标区域时，即使深度不完整，也优先提出一次可逆尝试。probe 根据初步估计试探并采集力反馈。adjust_probe 在回退后结合最新观测和力偏差改算候选位置，再试一次。move_view 调整视角采集新信息。综合 evidence、已尝试的位置、剩余次数和 on_miss 决定下一步。视觉只能说明候选方向，接触任务的进展取决于实际力觉反馈。proposal_only 表示本轮只提交建议，simulation 表示由本地模拟器执行。

mode=recover 表示 E 正在处理工具异常。结合阶段、已取得的证据、首次与本轮错误、已试方法和剩余预算，优先尝试能带来新证据的方法。strict 时依据上次结果调整策略。
~~~

## 当前生效的提示词

下表展示决策内容。前两次实际模型请求还要求在同一 JSON 顶层增加 `estimated_rounds`，例如 `{"choice":"probe_sim","estimated_rounds":4}`。E 会先取出轮数，再校验选择或工具定义。每次请求的 `round_instruction` 随进度变化，详见 [轮数规则](RECOVERY.md)。

| 场景 | 系统提示词 | R 的回复 |
|---|---|---|
| 任务路由、移动建议、异常恢复 | [reasoning.md](dual_agent/reasoning.md) | 已有技能返回 `{"choice":"候选名"}`，需要额外计算时可选择 `create_tool` |
| 设计或修改工具 | [tool_builder.md](dual_agent/tool_builder.md) | 给出名称、数据源、输出字段和公式，或说明当前输入不足并返回 `{"choice":"review"}` |

[ChatPlanner.choose](dual_agent/reasoning.py) 在任务和工具设计阶段分别使用主提示词和工具设计提示词。配置 `api_key.txt` 时，`--brief` 默认使用 GPT-6.3 Astra High。已有任务通过 `choice` 选择，缺少能力时提供 `basis=missing`、`requires` 与 `reason`，创建前进行检查。

## 一个原来无法完整回答的请求

~~~bash
conda activate Robot_Agent
cd /home/casia/python_project/Fast_Practics_Agent_System/DualRobotAgent
python -m dual_agent vision --sample 0 --target floor --threshold 0.35 \
  --brief "计算每个目标的像素外接框、宽高比和掩码占比"
~~~

仅分割会得到掩码和分数。现在 R 可以生成下面这份工具定义，E 复用 SAM3 的输出，在每个实例上独立计算。宽高的单位是像素，覆盖率是掩码像素数除以全图像素数。

~~~json
{
  "name": "region_geometry",
  "source": "segment",
  "outputs": {
    "left": "min(u)",
    "top": "min(v)",
    "width_px": "max(u)-left+1",
    "height_px": "max(v)-top+1",
    "aspect_ratio": "width_px/height_px",
    "coverage": "area_px/(w*h)"
  }
}
~~~

[本机样例结果](runs/toolmaking-bf9cbeef55/summary.json)中，两个独立客户端得到相同版本的工具。左上角为 (114, 68)，宽 498、高 412、宽高比约 1.209、覆盖率约 45.80%。结果通过直接读取掩码交叉检查。可运行 `python tools/verify_toolmaking.py` 生成新的验证记录。

## 可以组合哪些数据

| 来源 | 可用数据 |
|---|---|
| `rgb` | 图像宽高和三个像素通道 |
| `segment` | 每个实例的掩码坐标、通道值、面积和分数 |
| `raw_depth`、`depth` | 输入深度或融合后的有效深度，单位米，附带像素内参 |
| `locate` | 每个实例的有效三维点及图像坐标，三维点位于相机坐标系 |
| `state`、`force` | 虚拟工位位置、状态或模拟法向和侧向响应 |
| `feedback` | 当前动作建议或恢复阶段的数值摘要，按实际拥有的字段开放 |

在 `next_action` 或 `recover` 中，存在可用数值摘要时，R 可返回 `{"choice":"create_tool","need":"计算上次法向和侧向反馈的合力幅值"}`。若有这两个字段，设计公式可写为 `hypot(previous_force_normal,previous_force_lateral)`。E 把 `derived` 结果交回 R 选择下一步。每轮动作或恢复请求最多插入一次这样的计算，试探期间的采样和回退仍由原有本地技能负责。

## 怎样验证和复用

1. [工具解释器](dual_agent/toolmaking.py) 检查输入来源、输出顺序、字段、公式长度和支持的运算。支持四则运算、标量数学函数和数组统计。模型只提供数据定义，无文件、网络、进程或设备控制接口。
2. 工具定义有误时，R 最多再设计一次。执行时出现除零等计算错误，可以在相同输入和输出字段上修正一次。E 复用已有感知结果。生成工具无法补足缺失的相机、力传感器、标定参数或真机驱动。
3. 成功计算后将公式和版本存到 `runs/generated_tools/`。相同需求和相同输入能力可跨进程复用，重新检查定义并使用当前数据重新计算。更改 `--runs` 会切换工具库。历史 job 的幂等规则不变，对新观测使用新 job。
4. 结果在 `tool_result.rows` 中，顺序与实例索引一致。`tool_result.reused` 标记是否复用公式。日志记录 `tool_attempt`、`tool_error`、`tool_result`。校验能够发现不支持的输入、非法表达式和非有限结果，公式是否准确表达业务需求仍需用已知样例复核。

`--planner local` 可使用本地公式组合。配置模型后可生成其他公式及 Python 实现。早期公式样例使用本地规则，新增真实模型测试见 [ASTRA.md](ASTRA.md)。
