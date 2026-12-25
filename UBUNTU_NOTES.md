# 原生 Ubuntu 24.04 复现注意事项

[返回安装步骤](UBUNTU.md) · 静态审阅基线 [91bc8ec](https://github.com/FChaoXie/Fast_Practics_Robotics_Dual_Agent/tree/91bc8ec954b8c6c06d507e2d35b42cc64fa021d3)

**结论**　仓库包含离线双 PiPER 仿真的入口、机器人资产、依赖清单和可选视觉服务配置。原指南的参考平台是 WSL2。仓库没有随附目标机的安装日志和运行结果，本次仅核对文件，原生 Ubuntu 上的实际复现状态待确认。基本仿真、视觉推理、模型规划和装配成功需要分别记录。

## 先选复现目标

| 目标 | 可以作为证据的内容 | 不能由该证据推断的内容 |
|---|---|---|
| 本地调度 | 第 3 节首条命令返回 `VERIFIED_SIM` | MuJoCo、GPU 或在线推理可用 |
| 双臂与相机 | 扫描生成三路 RGB、米制深度和内参，换位前后观察相机位置有变化 | 使用了独显、SAM3 或第三台机械臂 |
| 离线 RAM 流程 | 观察、抓取、搬运、释放和末次复核的记录齐全 | 大模型自主决策、卡扣锁定或电气连接成功 |
| 本地视觉 | 自检显示 CUDA 可用，样例返回 `OBSERVED`，并核对实际方法、掩码和深度输出 | 常驻服务已经复用或在线模型已接入 |
| 常驻服务 | 两个客户端的服务实例一致，调用次数增加、加载次数不增加 | 每次推理延迟相同 |
| 在线规划 | 核对实际规划器、成功的请求回复、工具调用及对应反馈 | 只读请求通过就能完成装配 |

本仓库的仿真后端是 MuJoCo。RoCo 的 Isaac Sim / PhysX 场景、独立适配脚本、真机驱动和第三台视觉臂不在本指南验收范围。仅复现本项目不需要安装 Isaac Sim。

## 从 WSL 迁移时优先核对

1. **路径与版本**　Linux 区分大小写。保留 `UBUNTU.md` 和 `assembly/assets/piper/*.STL` 的实际大小写。[场景加载器](assembly/scene.py) 按大写扩展名查找网格。建议在 Linux 本地文件系统重新克隆，按第 2 节重建环境，避免直接搬用旧 Conda 目录、缓存或旧用户服务的绝对路径。离线仿真不依赖视觉子模块，若递归下载失败，主仓库完整时仍可先完成离线部分。
2. **依赖可获得性**　两个 requirements 文件固定了版本，未打包安装介质。`--only-binary=:all:` 要求每项都有适用于当前 Python、架构和包索引的 wheel。无法解析时先记录缺包名称、版本、Python 版本以及索引来源，检查镜像是否同步。不要在同一个环境随意升级 NumPy、MuJoCo 或单独替换 torch。若更换版本组合，记录差异并分开报告。安装 GPU 依赖之后仍应保留离线阶段的版本记录。
3. **隔离执行**　[setup_worker.py](tools/setup_worker.py) 自检运行的是沙箱内的 `/usr/bin/true`。这只能确认命名空间启动。实际 [Python 工具](dual_agent/worker.py) 还要挂载当前解释器、`sys.prefix/lib` 和 x86_64 动态加载器，并由 [worker_main.py](dual_agent/worker_main.py) 加载 `libseccomp.so.2`。单独记录沙箱异常，避免把它误诊为渲染故障。无需为此关闭系统安全策略。
4. **渲染与计算**　`nvidia-smi`、PyTorch CUDA 和 MuJoCo EGL 分别检查驱动、张量计算与图形上下文。CUDA 正常仍可能无法创建 EGL 上下文。切换 `MUJOCO_GL` 后重新启动 Python 进程。使用 OSMesa 时标记为软件渲染，不和 GPU 数据混算。显存有限时先分开运行相机扫描和进程内视觉，再评估联合峰值。避免同时启动常驻服务和进程内权重副本。
5. **配置一致性**　[配置加载器](dual_agent/config.py) 优先读取 `DUAL_AGENT_CONFIG`。若设置过，确认实际文件路径。第 5 节服务模板填入了 `ROBOT_MODEL_ROOT`，不会自动复制终端中的自定义 `DUAL_AGENT_CONFIG`。需要自定义配置时给用户服务显式设置相同绝对路径，重新加载 unit 并重启服务。[服务客户端](dual_agent/service.py) 会核对模型目录、设备与掩码阈值。更换配置后先排除旧服务仍在运行的情况。

## 三个容易误判的结果

**运行结束但显示 REVIEW。** [OfflineRAM](tools/run_assembly.py) 在正常末步也会返回 `REVIEW`，因为图像无法证明卡扣锁定。若最后记录是预检拒绝、抓取异常或未执行释放，归为流程中断。若完成释放和复拍，记录为“离线流程跑通，装配待复核”。检查输出中的具体原因，不能只看进程退出码或 `FINISHED`。

**找不到会话日志。** [open_trace](dual_agent/monitor/recorder.py) 在 `--no-monitor` 下不创建会话追踪。第 3 节的 RAM 示例需要保留追踪时改用 `--monitor`，记录终端 JSON 的 `job` 和 `run`。若 `run` 为空，查看监控初始化错误。扫描命令自行保存的图像与会话追踪分开管理。[verify_session](tools/verify_session.py) 使用临时目录与模拟规划器，只验证调度和数据复用。

**doctor 成功但视觉不可用。** [doctor](dual_agent/__main__.py) 的正常退出码取决于三个文件大小，CUDA 状态另列。第 4 节的哈希只覆盖两份主权重。还要保留 SAM3 配置、处理器和分词器，并核对 LingBot 子模块的 `examples/0/` 下有 `rgb.png` 或 `rgb.jpg`、`raw_depth.png` 和 `intrinsics.txt`。[常驻服务](dual_agent/service.py) 预热也要读取这个样例。若正常任务入口进入暂停，诊断时可对第 4 节的只读视觉命令加 `--once`，保留单次失败原因和 `progress.methods`，区分原始模型与备用方法。

## 建议随复现结果保留的记录

以下为目标机可选的只读信息采集命令，本次审阅未执行。不要把密钥、完整环境变量、含认证信息的索引 URL 或私人图像提交到仓库。

~~~bash
git rev-parse HEAD
git submodule status -- vendor/lingbot-depth
uname -m
cat /etc/os-release
command -v python
python --version
python -m pip --version
python -m pip list --format=freeze
printf 'MUJOCO_GL=%s\n' "${MUJOCO_GL:-未显式设置}"
~~~

视觉子模块在本次基线固定为 `f3a237e434ae987bc38281476d6cfb5df3e4d739`。子模块状态前缀 `-` 表示未初始化，`+` 表示当前检出版本与主仓库记录不符。复现其他提交时以该提交记录的版本为准。

每次实验记录主仓库与子模块提交、配置差异、依赖版本、渲染方式、驱动与显存、任务、随机种子、规划器、图像与运动权限、最终状态、失败阶段以及证据目录。与 WSL 对照时保持相同的参数与种子，分别列出冷启动和后续耗时。未验证项保留为空，避免把没有执行的功能记为通过。
