# DualAgent 任务监控

监控使用本机只读页面。三路图像来自任务已经执行的采集。机械臂移动时只记录运动和时间，页面保留原图并提示“移动后待采集”。采集完成后按组更新，可暂停跟随、拖动历史进度、放大和查看轮次。

新装配会话在相机下方显示双臂最近的状态和预检结果。右侧按轮展示公开的目标、证据、待确认项、选择依据、策略和预期结果。使用方法见 [装配指南](ASSEMBLY_AGENT.md)。

## 快速启动

在项目根目录、已有 Robot_Agent 环境执行。终端打印网页地址，默认 [http://127.0.0.1:8878/](http://127.0.0.1:8878/)，端口被其他服务占用时顺延。浏览器关闭不影响任务。

```bash
# MuJoCo 双 PiPER 观察臂换位，实际采集两次，规划回复由离线脚本提供
MUJOCO_GL=egl python -m tools.verify_monitor

# 实际装配台扫描，默认开启监控，本地脚本不请求模型
MUJOCO_GL=egl python -m assembly peg --mode scan

# 禁用该次监控
MUJOCO_GL=egl python -m assembly ram --mode scan --no-monitor

# 旧版虚拟工位，显示已有执行事件，没有三相机图像
python -m dual_agent sim --task reframe_sim --planner local --once --monitor

# 单独启动历史查看器，--runs 指向包含 episodes/ 的目录
python -m tools.view_dual_agent --runs runs --port 8878
```

## Python 会话

```python
from assembly.client import Sim
from dual_agent.system import DualAgent

def main():
    agent = DualAgent(planner="local", monitor=True)
    with Sim("peg") as cell, agent.session(cell, title="观察臂换位") as s:
        first = s.call_tool("capture_multi")
        q = cell.state("observer").q.copy()
        q[0] += 0.14
        cell.move_j("observer", q)  # 仅限 MuJoCo 演示
        second = s.call_tool("capture_multi")
        print(first, second, s.stats())

if __name__ == "__main__":
    main()
```

使用已配置的模型时，切换为 `planner="auto"` 并用 `s.run(...)` 下达任务。传入 `allow_images=True` 才允许 R 按需查看图像，监控开关不改变该授权。会话可用 `monitor=True/False` 单独覆盖，建议用 with 或最后调用 s.close() 排空写入队列。界面中的模型回复只取可见结果，不展示私有推理。已结束表示程序结束，不是装配成功判定。

## 数据和性能

- 记录入口为 `ToolSession` 的采集操作和 `python -m assembly` 的原有快照点。单独调用底层 `Sim.capture()` 不自动加入历史。当前装配台一次返回三路，监控保存该批已有 RGB 预览。传感器只返回部分视角时，其余视角显示为空。
- 模型请求、工具调用和采集分别计数。记录包含相对时间、传感器时间、轮次、父子调用、参数与输出摘要、错误、缓存复用、观察臂和操作臂运动。点击执行行可查阅详情。模型输入图、叠加图单独查看，不会替换相机快照。
- 页面只读取 `runs/episodes/<运行编号>/events.jsonl` 和 `frames/*.jpg`。显示原始分辨率，预览按配置缩小。历史图像不依赖 ArtifactStore 缓存，不能代替原始 RGB-D 测量。监控不更改原任务自己的证据保存、机器人执行或模型策略。
- 任务通过有界队列发给后台线程，由独立写入进程压缩和保存。超出待传输上限时跳过预览并记录提示。进程启动、关闭排空及 CPU 和磁盘竞争仍有开销。页面按增量读取事件，只请求所选快照。任务未调用相机时，网页不会触发渲染。
- [config.json](config.json) 的 monitor 组管理端口、JPEG 质量、预览宽度、轮询周期和队列上限。普通 Agent 默认不开启，装配台命令行默认开启。设 serve 为 false 可以只记录，之后单独启动网页。
- 本机只读服务不提供机器人控制接口。运行记录可能含有任务文本、代码、图像和输出，注意限制 runs 目录访问。结果按任务保留，无自动清理。停止后台服务不影响记录，稍后可以单独重启。
