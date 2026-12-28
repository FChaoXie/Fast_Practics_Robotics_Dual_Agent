# DualRobotAgent 本机安装与验证

2026-12-27，Ubuntu 22.04.5 x86_64。主仓库提交 `9674f163c5e043094610d3ec128e39468840f5ab`，LingBot-Depth 子模块提交 `f3a237e434ae987bc38281476d6cfb5df3e4d739`。未改动仓库跟踪文件。下述动作全部在仿真中执行，没有向 PiPER 发送指令，也没有调用付费在线规划。

## 进入环境

```bash
cd ~/Documents/project/Fast_Practics_Robotics_Dual_Agent
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Robot_Agent
python -m dual_agent.config
python -m dual_agent sim --planner local --task reframe_sim --no-monitor
python -m assembly peg --mode scan --no-monitor
```

默认 Conda 源未提供参考环境中的 Python 3.10.22，实际使用 3.10.20。已逐一核对 requirements-ubuntu.txt 中的 69 项版本，pip check 通过。[安装版本清单](test-results/installed.txt)

激活 Robot_Agent 会临时清空 PYTHONPATH，隔离系统 ROS 的包，并设置 PYTHONNOUSERSITE=1、MUJOCO_GL=egl、OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=2 和当前项目的 model 目录。终端出现覆盖 PYTHONPATH 的提示属预期行为。完成后用 `conda deactivate` 退出。

系统 bubblewrap 0.6.1 缺少 --size，已用上游 v0.11.0 源码在 .agent_runtime 中构建 bwrap，现有工具会优先选用它。没有替换系统程序。该目录和本报告仅保存在本机。

## 仿真与测试

|检查|结果|
|---|---|
|配置与隔离|81 项配置通过，Worker namespace self-test passed|
|[本地规划](test-results/local.log)|VERIFIED_SIM|
|[三相机扫描](runs/piper-peg-20261227-152556-981938/scan/preview.jpg)|主相机与双腕相机在换位前后共 6 份 1280×800 RGB-D，均已核对尺寸、有效深度和内外参格式。观察相机位移 27.257 mm|
|[会话复用](test-results/session.log)|两次运行共发出一次模拟规划请求，三路采集与重复保存检查通过|
|[离线 RAM](test-results/ram.log)|6 轮、39 次工具调用、5 次采集。释放后复拍，两端高度差 0.067 mm，终态 REVIEW，不能据此确认卡扣锁定|
|[主测试](test-results/final-tests.log)|223 项通过|
|[装配测试](test-results/final-assembly.log)|6 项通过，合计 229 项通过|

## 可选视觉模块

重启后已在内核 6.8.0-163-generic 验证 RTX 4070 SUPER、驱动 595.112.07 和 PyTorch 2.6.0+cu124。CUDA 矩阵乘法通过。运行 `bash .agent_runtime/check_cuda.sh` 可复测。官方样例中，SAM3 含加载用时 4.14 秒，LingBot-Depth 含加载用时 3.68 秒，补齐 1513 个空洞。前述 MuJoCo 仿真是在重启前用 llvmpipe 软件渲染完成的。

### SAM3 离线分割

已从 Hugging Face 官方 facebook/sam3 下载项目指定的 Transformers 版本 `3c879f39826c281e95690f02c7821c4de09afae7` 到 [model/sam3](model/sam3/)。共 8 个模型文件，主权重 `model.safetensors` 为 3,439,938,512 字节，SHA-256 已核对，与安装指南一致。未下载项目不使用的 sam3.pt。

[环境诊断](test-results/doctor-sam3.log) 已找到两套权重。[CPU 离线分割测试](test-results/sam3-cpu.json) 返回 OBSERVED，方法为 sam3，未降级。样例 0 的 floor 提示得到 1 个 640×480 掩码，覆盖 140694 个像素，模型评分 0.9807，耗时约 11.77 秒。未启动常驻服务。

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 python -m dual_agent vision --backend inprocess --device cpu --planner local --sample 0 --task segment --target floor --threshold 0.35 --once --no-monitor
```

### CPU 深度补全

`model/lingbot-depth/model.pt` 为独立文件，SHA-256 与安装指南一致。迁移后请重新激活 Robot_Agent，让 ROBOT_MODEL_ROOT 指向本仓库的 model 目录。上游模型的嵌套张量路径依赖 CUDA，在本机直接用原始入口运行 CPU 深度推理会失败。使用下面的本地启动脚本可以按样本独立执行 PyTorch 注意力，保留原始深度掩码。此改动只作用于该脚本启动的进程。

```bash
python .agent_runtime/depth_cpu.py --sample 0
```

[样例结果](test-results/depth-cpu.json) 为 OBSERVED，实际方法为 lingbot_depth，没有降级到插值。CPU 用时约 44.5 秒。已核对 640×480 输出，305687 个有效深度值全部保留，1513 个空洞全部由模型预测值补齐。PyTorch 在 CPU 上自动关闭了不支持的 float32 自动混合精度。该样例检验了推理和融合流程，未评估深度真值误差。

### 重跑离线测试

```bash
python tools/setup_worker.py
python -m unittest discover -s tests
python -m unittest -v assembly.test_agent assembly.test_cell
python -m tools.verify_session
python -m tools.run_assembly --task ram --planner offline --allow-motion --no-monitor
```

最后一条命令只允许 MuJoCo 内的模拟运动。
