# 双 PiPER 受控装配会话

在 DualRobotAgent 根目录使用现有 Robot_Agent Python。所有命令仅连接 MuJoCo。原来的 `python -m assembly ram --mode attempt` 是固定本地基线。以下入口把规划回复、技能和可见反馈交给相同的 E 分派器。

## 运行

```bash
# 本地固定测试。使用相机测量结果和预先编写的 RAM 策略，不访问在线模型
MUJOCO_GL=egl python -m tools.run_assembly --task ram --planner offline --allow-motion --monitor

# 项目配置的在线规划器自主选工具与动作。将向模型服务发送任务和选中的图片
MUJOCO_GL=egl python -m tools.run_assembly --task ram --planner auto --allow-motion --allow-images --monitor --brief "将内存条插入对应插槽并复核两端，视角不足时优先移动观察臂"

# 只读模式，不提供运动工具
MUJOCO_GL=egl python -m tools.run_assembly --task peg --brief "描述双臂分工并采集初始画面" --monitor
```

- `--task` 只选择场景和缺省任务文字。auto 或 chat 由实际提供方决定步骤。auto 没有可用模型时会明确退出。offline 只接受 ram 默认实验，模拟 R，便于重复测试，不反映真实模型的规划质量。去掉 --allow-motion 时该脚本只观察。
- `--allow-motion` 和 `--allow-images` 分开授权。仅在使用 inspect_image 时传图。命令行默认开启只读网页，可用 --no-monitor 关闭。输出默认在 runs/episodes。--max-requests、--max-calls 覆盖 config.json 的 assembly_agent 预算，当前默认 30 和 128。普通工具会话继续采用 session 预算。
- `--seed` 控制工件初始扰动及传感器噪声。离线示例用 seed 42 测试。预算耗尽、夹持异常、预检拒绝或执行异常不会让控制器自行重放整批。出现 REVIEW 时必须复核。

## 在线规划返回 HTTP 429 时

如果出现 `credit_balance_exhausted` 或 `insufficient_quota`，请检查当前 API 密钥所属组织的余额、额度有效期和项目限额。明确的额度或计费错误会暂停等待，增加 `--max-requests` 无法解决这类问题。修复后可在原终端输入 /retry。重启命令会新建仿真会话。

临时限流时，规划器优先遵循服务端的等待时间。没有有效提示时从 2 秒开始指数退避并加入随机延迟。默认每轮最多追加 3 次 HTTP 请求，累计等待不超过 90 秒，网络耗时另计。可在 `config.json` 的 `planner_retry` 中调整。重试会重发本轮相同的请求内容，包括已获授权的图片，不重复执行之前的工具或机械臂动作。监控页按规划轮次显示 HTTP 尝试次数。`--max-requests` 限制规划轮数，如需关闭额外尝试可将 `planner_retry.retries.value` 设为 0。

## 预检诊断

直线运动连续逆解失败时，有 preview_motion 权限且恢复启用的会话会在原姿态上下 5、15、35、70 mm 搜索，最多尝试八次，找到两个候选即结束。每次预检计入总工具预算，预留一次调用。反馈的 preview_candidates 不含执行票据。改变高度可能干涉工件，只可作为待评估的接近位置，后续动作必须重新预检。碰撞拒绝附首次冲突的设备部件名和采样位置。运行中外部物体接触仅报告类别，不返回仿真物体位姿。

## 工具计算失败时

`ToolSession.run` 遇到可纠正的工具异常会中断当前批次，跳过剩余步骤，并把错误反馈给 R。监控页的「重规划」事件列出失败工具、已完成步数和跳过步数。自建 Python 工具的反馈还可包括出错行号、字段、标量键名和数组尺寸。输入中的坐标列表、标定矩阵和深度图在 `compute(s,a)` 的 `a` 中。每个 `scalar` 输出只允许一个有限数值。

在线装配使用[公共分层恢复流程](TASK_RECOVERY.md)。已授权运动时，模型请求的工具批次完成后须明确给出最终结论。只读会话允许直接返回技能测量结果。未决事项可用 ask_human 请求人工帮助。自动纠错用完后保存现场并等待建议。

## 程序接口

```python
from assembly.client import Sim
from dual_agent.system import DualAgent

def main():
    agent = DualAgent(planner="local", monitor=True)
    with Sim("ram") as cell, agent.session(cell, allow_motion=True) as s:
        first = s.call_tool("capture_multi")
        s.create_skill(name="reobserve", steps=[
            {"tool":"adjust_view","args":{"delta_rad":0.10}},
            {"tool":"capture_after_move"}])
        second = s.call_tool("reobserve")
        print(s.call_tool("compare_views", first=first["right_wrist"], second=second["right_wrist"]))

if __name__ == "__main__":
    main()
```

装配会话仅信任受控的 assembly.client.Sim。其他相机适配器保持只读。设备协议见 assembly/ports.py。配置和标定来自 assembly/rig.json，角色、相机关系、速度、限位和实测状态在每轮会话上下文提供，受宿主白名单约束。提示词在 dual_agent/prompts。决策摘要可选，包含 goal、observation、uncertainty、reason、strategy、expected_result。旧的 steps 和 answer 结构仍可使用。

| 工具 | 用法 |
|---|---|
| get_workcell、get_robot_state | 能力描述，单臂或双臂 q、dq、TCP、开口和时间 |
| get_joints、get_tcp、get_gripper | 分别读取关节弧度、当前臂基座下 TCP 矩阵、夹爪总开口 m |
| get_transform(source,target) | 返回 target_T_source。支持两臂的 _base、_tcp 和三个相机名。历史图像外参使用 get_camera(frame) |
| preview_motion(action,arm,target,speed) | 对 move_j、move_l、grip 预检，target 依次为六角度数组、4×4 矩阵或开口，不执行 |
| move_j、move_l、grip | 指定 arm 与 q、base_T_tcp 或 width。observer 禁止抓取 |
| move_relative、rotate_relative | 使用各自基座下的 delta_m 或轴角向量 rotvec_rad，需同步授权 move_l |
| adjust_view、look_at | 调整观察臂第一关节或令观察相机朝向执行臂基座下的测量点，分别依赖 move_j、move_l |
| capture_after_move | 运动完成后显式请求采集，依赖 capture_multi。旧帧仍可对比，get_camera 标记 stale |
| evaluate_view、compare_views | 深度有效率与对比度，仅作视角质量参考 |
| measure_assembly | 使用同步双腕 RGB-D、颜色和轴对齐几何先验测量平面中心。适用于本仿真台初始摆放 |
| check_ram_edges | 从同步相机的有效深度反投影，在原视觉定位的插槽两端筛选绿色上沿，取每路高度的 95 分位再做跨视角中值。至少需要两路，不判定锁扣、电气接通或精度等级 |
| stop_motion | 锁停受控运动，须重建仿真。宿主在另一个线程可直接调 s.stop_motion()，无需等待会话锁 |

## 执行边界

- E 只接受显式步骤。自建技能可调获准动作，自建 Python 工具可生成数值候选但不能借输入依赖隐含运动。运动技能不进入自动复用。先前步骤已经完成时，单个预检失败不会撤销那些动作。
- 驱动先创建候选路径，在无工件的模型中采样检查双臂、相机外壳、机器人自身、工作台和观察臂最低高度。凭证不能由 R 获取。提交时复查两臂状态，仅执行同一条路径。运行中对跟踪异常和非预期接触进行中止与锁停。执行臂指尖可与工件及夹具接触。采样检查不能保证任意轨迹无碰撞，未对抓持物外形或未知工件做预知式避碰。
- 运动回执只说明仿真执行情况。历史帧用采集时的外参，物体位置仅通过图像和深度获取。监控不增加渲染或模型请求。离线脚本中的接近高度、开口范围、方向和压入步长仅适用于简化的轴对齐试验场景，不可用于真实设备。
- 回归验证可运行 `MUJOCO_GL=egl python -m unittest assembly.test_agent assembly.test_cell` 以及 `python -m unittest discover -s tests`。
