# SAM3 与 LingBot-Depth 常驻服务

服务由 Ubuntu 用户级 systemd 管理，使用 Robot_Agent 的 Python 和 GPU 预热两套权重。正常使用 CLI 的 vision 或 Python 的 DualAgent.observe 时，不需要每次启动模型进程。没有设置强制开机占用 GPU；当前用户服务处于运行状态时会一直占用显存。关闭 WSL、用户会话终止或服务重启会释放进程，下次需要重新预热。服务未运行时，默认客户端首次推理自动请求启动，最长等候预热约 600 秒。

## 管理

~~~bash
conda activate Robot_Agent
cd /home/casia/python_project/Fast_Practics_Agent_System/DualRobotAgent
python -m dual_agent.service status
python -m dual_agent vision --sample 0 --task locate --target floor --threshold 0.35
journalctl --user -u dualrobot-vision.service -n 30 --no-pager
~~~

启动、重启和停用分别是 `python -m dual_agent.service start`、`python -m dual_agent.service restart`、`python -m dual_agent.service stop`。停用可释放显存，下一条默认视觉请求会再次拉起服务。预热期间 systemd 可能显示 active，但只有 status 返回 ready 的模型统计才代表套接字已就绪。首次部署已链接服务文件；迁移时使用 `systemctl --user link "$PWD/dualrobot-vision.service"` 后运行 `systemctl --user daemon-reload`，先核对 unit 中的路径。当前没有修改系统级启动设置。

- 权重仅由本地服务加载。进程以用户身份运行，使用 `/run/user/<uid>/dualrobot-vision/models.sock`，目录权限 0700，套接字权限 0600。串行执行，输入为图像数组、深度、K 与目标提示，不接收 Python 代码、任意文件路径或设备控制命令。
- 每次推理请求都重新计算现场结果，复用的是权重。客户端仍负责写 SQLite、NPZ 和 JSON。服务端有请求大小限制，未接入网络 API。服务配置不符或通信失败时不会悄悄退回本地重复加载。
- 若更换权重，先更新配置，再重启服务，重建持有旧会话的 Python 客户端，并使用新任务 ID。中途切换进程会使正在执行的请求失败，避免将两个服务实例的结果拼成一个联合观测。
- 仅在刻意调试时用 `--backend inprocess` 或 `DualAgent(backend="inprocess")`。直接使用 `LocalModels` 同样是进程内加载。不要与常驻服务同时启动额外 GPU 模型副本。

## 验收结果

[两次独立客户端的实际记录](runs/resident-20261224T010558Z-084ad8.json)。服务 PID 142896，两个客户端 PID 143502 和 143568；两次联合调用后 SAM3、LingBot-Depth 各加载一次、各完成两次用户请求，预热调用不计入用户请求。两次均检测到一个实例，补全 1513 个像素，融合结果保留传感器有效深度。

| 项目 | 第一个客户端 | 第二个客户端 |
|---|---:|---:|
| SAM3 调用含本地通信 | 0.890 s | 0.583 s |
| LingBot-Depth 调用含本地通信 | 0.270 s | 0.266 s |
| 命令完整耗时，含进程启动与写盘 | 4.792 s | 1.987 s |

本次服务预热约 148 秒，未计入两个客户端的耗时。上述为同一公开样例的两次测量，不能代表稳定吞吐。`python tools/verify_models.py` 可复测正常推理，`python tools/verify_recovery.py` 可复测故障处理，`python -m unittest discover` 运行完整逻辑测试。

## 区分模型耗时和工具计算耗时

`timing_ms` 记录客户端测得的整个阶段耗时，含本地通信和结果处理。`model_latency` 标注 `reference_ms`、`status` 和 `policy`。SAM3 的参考值为 2000 ms，LingBot-Depth 为 1000 ms。模型采用 `monitor_only`，达到参考值时记录 `above_reference`，不触发建工具、额外推理或重试。客户端启动服务并等待预热或进程内首次加载权重时标记 `cold_start`。复用检查点、恢复或阶段失败会分别标注，便于区分。

用同一公开样例和同一个常驻进程做了四次联合观测。两套模型的加载次数始终各为 1，每次均得到 1 个实例，补全 1513 个像素。下表是此次小样本实测，不能据此判断延迟波动的原因。

| 记录 | SAM3 阶段 | LingBot-Depth 阶段 |
|---|---:|---:|
| [前两次](runs/resident-20261224T030022Z-c7cd2b.json) | 1713.9 ms、798.6 ms | 9486.7 ms、258.4 ms |
| [后两次](runs/resident-20261224T030048Z-d60627.json) | 889.4 ms、596.2 ms | 257.3 ms、289.0 ms |

首次深度阶段超过参考值，任务仍然正常完成。基于这些结果计算新指标时，单独评估 [派生工具的计算速度](ASTRA.md)。

## 任务监督和异常恢复

[分层恢复与进度监督](RECOVERY.md)默认启用。ExecuteAgent 把反馈、证据缺口、可选的尝试与失败后的替代方法交给 ReasoningAgent。自主入口优先修复工具，确实无法继续时保留证据，等待建议或新条件。参见[自主运行说明](AUTONOMY.md)。

systemd 负责服务进程的生命周期。客户端在重复通信异常后可独立查询服务状态，同一实例才允许继续组合已有观测。服务已更换时，续跑会丢弃旧模型的检查点并重新计算。模拟动作效果不明时先核实回执。
