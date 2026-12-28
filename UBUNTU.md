# DualRobotAgent 在 Ubuntu 上的安装与复现

[原生 Ubuntu 迁移注意事项与分项验收](UBUNTU_NOTES.md) · 先区分环境可用、流程跑通与装配成功。

面向 Ubuntu 24.04 x86_64，使用 Bash 和 Conda 独立环境。参考环境为 Ubuntu 24.04 / WSL2、Python 3.10.22、MuJoCo 3.3.7。项目支持模拟工位和双 PiPER 仿真。这里的操作不会连接真机。

**迁移时先看这里**　只运行双臂仿真，完成第 1 至 3 节即可。需要本地视觉时，另行复制原机的 `model/sam3/` 和 `model/lingbot-depth/`，并完成第 4 节。测试源码和验证脚本均保留，运行测试是可选的。旧测试记录、缓存、权重和密钥不会随克隆迁移。

| 想运行的功能 | 按顺序完成 | 需要准备 |
| --- | --- | --- |
| 本地规划、三相机扫描、双 PiPER 离线 RAM 装配 | 第 1 至 3 节 | 无需模型权重、API 密钥或 NVIDIA 显卡 |
| SAM3 分割与 LingBot-Depth 深度补全 | 再完成第 4 节 | NVIDIA 驱动、两套权重、第三方源码 |
| 多进程共享同一套视觉模型 | 再完成第 5 节 | 可用的用户级 systemd |
| 在线模型自主规划 | 第 1 至 3 节和第 6 节 | 可用的模型服务。调用本地视觉工具时另需第 4 节 |

## 1. 准备系统与仓库

在新机器上执行。如果已安装 Conda，跳过安装 Conda 的步骤。项目运行和安装 Python 包均使用普通用户。

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates bubblewrap libseccomp2 \
  libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglfw3 libglib2.0-0t64 libgomp1
```

若还没有 Conda，可按 [Miniconda 的 Linux 安装说明](https://www.anaconda.com/docs/getting-started/miniconda/install/linux) 安装到 `$HOME/miniconda3`。新 Bash 终端中如提示找不到 conda 或无法 activate，先执行下列命令。其他安装路径请相应调整。

```bash
source "$HOME/miniconda3/etc/profile.d/conda.sh"
```

选择空的目标目录。仓库根目录下直接包含 `dual_agent/`、`assembly/`、`tools/`、`web/` 和 `config.json`，无需下载 Fast-RUA 或 Benchmark。

```bash
mkdir -p "$HOME/python_project/Fast_Practics_Agent_System"
cd "$HOME/python_project/Fast_Practics_Agent_System"
git clone --recurse-submodules https://github.com/FChaoXie/Fast_Practics_Robotics_Dual_Agent.git DualRobotAgent
cd DualRobotAgent
git rev-parse HEAD
```

记录上面输出的提交号可便于以后检出相同版本。已克隆的仓库只需进入目录。下文命令均在仓库根目录执行。

## 2. 创建离线仿真环境

首次执行 `conda create`。若已存在同名环境，想要全新复现时可换一个名字，后面激活时保持一致。隔离计算工具会挂载当前解释器和 `sys.prefix/lib`，建议使用独立 Conda 环境。

```bash
conda create -y -n Robot_Agent python=3.10.22 pip
conda activate Robot_Agent
python -m pip install --only-binary=:all: -r requirements-sim.txt
python -m pip check
python tools/setup_worker.py
python -m dual_agent.config
```

`requirements-sim.txt` 固定仿真和工具所用的 Python 依赖。安装需要联网，后面的离线示例不调用在线模型。看到 `Worker namespace self-test passed` 和“配置校验通过”表示隔离启动与配置解析可用。如果发生权限错误，参见第 7 节。

## 3. 从最小检查到完整双臂会话

新开终端后重新进入项目根目录，激活环境并设置渲染后端。以下命令一次运行一条。

```bash
cd "$HOME/python_project/Fast_Practics_Agent_System/DualRobotAgent"
conda activate Robot_Agent
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2

python -m dual_agent sim --planner local --task reframe_sim --no-monitor
python -m assembly peg --mode scan
python -m tools.run_assembly --task ram --planner offline --allow-motion --no-monitor
```

- 第一条 Python 命令使用本地规划器，检查输出中的 `VERIFIED_SIM`。
- 第二条驱动观察臂换位并采集三路 RGB-D。查看终端输出目录中的图像、深度和标定。换位后会显示 `observer camera displacement`。
- 第三条通过离线脚本执行 RAM 会话。脚本依据观测给出步骤，`--allow-motion` 允许仿真运动。终态出现 `REVIEW` 时需复查图像与记录，进程正常退出并不等于已经完成物理装配。去掉运动授权可做只读采集。
- 查看监控时将 `--no-monitor` 换成 `--monitor`，按终端打印的地址访问本机网页，默认端口为 8878。

**回归检查**可分组运行。测试源码保留在仓库，之前的运行记录没有随仓库分发。

```bash
python -m unittest discover -s tests
python -m unittest -v assembly.test_agent assembly.test_cell
python -m tools.verify_session
```

在磁盘同步较慢的 WSL 上，若 `df -h /dev/shm` 显示空间充足，可用 `TMPDIR=/dev/shm python -m unittest discover -s tests`。新任务数据默认写入 `runs/`，工具会话通常在 `runs/episodes/<任务号>/`。查看 `events.jsonl`、动作回执和图像，保留失败与中断记录。

## 4. 可选的本地 GPU 视觉

只运行第 3 节时可以跳过。参考环境使用 RTX 4070、PyTorch 2.6.0、CUDA 12.4 运行库、torchvision 0.21.0、xformers 0.0.29.post2、Transformers 5.3.0。先在目标机器确认驱动和显卡可见。完整依赖文件包含仿真依赖，安装体积较大。

```bash
nvidia-smi
python -m pip install --only-binary=:all: -r requirements-ubuntu.txt
python -m pip check
python -c 'import torch; print(torch.__version__,torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

原始 `requirements.txt` 只列部分直接依赖。此处使用完整的 [Ubuntu 依赖版本](requirements-ubuntu.txt)。若要更换 CUDA 组合，参考 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/)，同时核对 torchvision 和 xformers 的版本。

**第三方推理代码和样例**。第 1 节的递归克隆会获取 [LingBot-Depth](https://github.com/robbyant/lingbot-depth/tree/f3a237e434ae987bc38281476d6cfb5df3e4d739) 子模块，供程序导入 `mdm` 和读取 `examples/0`。若之前只克隆了主仓库，请在项目根目录执行下面的命令。GitHub 网页下载的 ZIP 不包含子模块内容，建议用 Git 克隆。

```bash
git submodule update --init --recursive -- vendor/lingbot-depth
test -f vendor/lingbot-depth/mdm/model/v2.py
```

**准备权重**。根目录为仓库同级的 `model/`，也可以用 `ROBOT_MODEL_ROOT` 指向现有的绝对路径。以下两种方法选一种。保留 SAM3 的配置、处理器与分词器文件。这个接口加载 `model.safetensors`，不需要额外复制 `sam3.pt`。

```text
Fast_Practics_Agent_System/
├── DualRobotAgent/
│   ├── config.json
│   └── vendor/lingbot-depth/mdm/
└── model/
    ├── sam3/
    │   ├── model.safetensors
    │   ├── config.json
    │   ├── processor_config.json
    │   ├── tokenizer.json
    │   └── 其他分词器文件
    └── lingbot-depth/model.pt
```

**方法 A**　已有权重时，把原机的两个模型子目录复制到上述位置。也可以直接挂载原有模型目录，然后在需要使用它的每个终端设置 `export ROBOT_MODEL_ROOT="/实际绝对路径/model"`。

**方法 B**　重新下载时，先用自己的账户在 [SAM3 模型页](https://huggingface.co/facebook/sam3) 申请访问，确认获准后按 [Hugging Face CLI 指南](https://huggingface.co/docs/huggingface_hub/en/guides/cli) 登录。深度模型使用 [LingBot-Depth 预训练版](https://huggingface.co/robbyant/lingbot-depth-pretrain-vitl-14)。以下为本环境对应的固定版本。

```bash
export ROBOT_MODEL_ROOT="$(dirname "$PWD")/model"
mkdir -p "$ROBOT_MODEL_ROOT"/{sam3,lingbot-depth}
hf auth login
hf download facebook/sam3 --revision 3c879f39826c281e95690f02c7821c4de09afae7 \
  model.safetensors config.json processor_config.json tokenizer.json tokenizer_config.json \
  special_tokens_map.json vocab.json merges.txt --local-dir "$ROBOT_MODEL_ROOT/sam3"
hf download robbyant/lingbot-depth-pretrain-vitl-14 model.pt \
  --revision 8a4b1682b966eced55a0edf5d2d8ac9b0db50740 --local-dir "$ROBOT_MODEL_ROOT/lingbot-depth"
```

**核对权重完整性**。下列摘要对应上面的固定版本。复制后应看到两项均为 OK，换用其他版本时需要重新核对。

```bash
(
  cd "${ROBOT_MODEL_ROOT:-$(dirname "$PWD")/model}" || exit 1
  sha256sum --check - <<'SHA256'
6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a  sam3/model.safetensors
6ab1da5822e4fea712202616d1f3b683ce4b2f7f82ea58fb3f5ebd7cfae9c0e0  lingbot-depth/model.pt
SHA256
)
```

**检查并推理**。先用进程内模式，便于发现路径、CUDA 或依赖错误。显存紧张时避免与常驻服务同时加载两份权重。

```bash
python -m dual_agent doctor
python -m dual_agent vision --backend inprocess --device cuda --planner local \
  --sample 0 --task locate --target floor --threshold 0.35 --no-monitor
```

检查 `doctor` 返回的 `cuda` 以及 `file_sizes`，三个文件都应有大小。第二条才执行样例分割、深度补全和定位。输出 `OBSERVED` 表示完成观测。只装仿真环境时不需要运行 `doctor`，该命令会导入 PyTorch。

## 5. 可选的常驻视觉服务

命令行 `vision` 默认连接同一用户的服务。第 4 节的进程内模式无需 systemd。使用常驻服务前应确认 `systemctl --user` 可用，当前激活的是完整环境。下面用模板生成当前用户的服务文件，自动填入实际的工作目录、解释器和模型路径。若已有同名服务，先检查原配置，脚本会拒绝覆盖。建议路径只使用字母、数字、下划线、点、斜杠和短横线。

```bash
python - <<'PY'
from pathlib import Path
import os, re, sys
repo = Path.cwd()
models = Path(os.environ.get("ROBOT_MODEL_ROOT", repo.parent / "model")).resolve()
unit = Path.home() / ".config/systemd/user/dualrobot-vision.service"
unit.parent.mkdir(parents=True, exist_ok=True)
for p in (repo, sys.executable, models):
    assert re.fullmatch(r"[a-zA-Z0-9_./-]+", str(p)), p
text = (repo / unit.name).read_text()
text = re.sub(r"(?m)^WorkingDirectory=.*$", f"WorkingDirectory={repo}", text)
text = re.sub(r"(?m)^ExecStart=.*$", f"ExecStart={sys.executable} -u -m dual_agent.service serve", text)
text = text.replace("[Service]", f"[Service]\nEnvironment=ROBOT_MODEL_ROOT={models}")
with unit.open("x") as out:
    out.write(text)
print(unit)
PY
systemctl --user daemon-reload
python -m dual_agent.service start
python -m dual_agent.service status
```

首次加载可能较慢。状态就绪后执行 `python tools/verify_models.py` 检查两个客户端是否复用服务。用 `journalctl --user -u dualrobot-vision.service -n 50 --no-pager` 排查启动问题。停用时运行 `python -m dual_agent.service stop`。更换权重路径时需同步更新服务文件和终端环境，重新加载配置并重启服务。

## 6. 可选的在线规划

离线 RAM 示例使用预设策略。若要由模型根据反馈自主决策，请先核对 [config.json](config.json) 中的 `model.name.value` 与 `model.reasoning_effort.value` 是否适用于所用账号。模型名称只是项目配置，实际访问权限取决于服务。在线请求可能传送任务文本、工具信息和反馈，并产生费用。

使用项目内置的官方端点时，在根目录创建仅自己可读的 `api_key.txt`。下面的命令通过隐藏输入读取单行密钥，文件已存在会停止。不要把密钥写进命令行、文档或 Git。

```bash
python - <<'PY'
import getpass, os
key = getpass.getpass("API key: ").strip()
if not key:
    raise SystemExit("未输入密钥")
fd = os.open("api_key.txt", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
with os.fdopen(fd, "w") as f:
    f.write(key + "\n")
PY
python -m tools.run_assembly --task ram --planner auto --monitor --brief "采集三路图像并报告当前装配状态"
```

上例只读。如需仿真运动，加 `--allow-motion`。允许模型接收图像时另加 `--allow-images`。显式指定 `--planner chat` 可配合 `DUAL_CHAT_URL`、`DUAL_CHAT_MODEL` 和 `DUAL_CHAT_KEY` 使用兼容服务。详见 [装配会话](ASSEMBLY_AGENT.md)、[工具清单](TOOL_REFERENCE.md) 和 [会话说明](SESSION.md)。

## 7. 常见问题

| 现象 | 排查方法 |
| --- | --- |
| `ModuleNotFoundError` | 检查 `pwd`、`which python`、`python -m pip --version`，使用仓库根目录和同一个 Conda 环境 |
| EGL 初始化失败 | 先检查系统图形库。需要软件渲染时安装 `sudo apt-get install libosmesa6`，在新进程前设置 `export MUJOCO_GL=osmesa` 再运行扫描。图形后端要在导入 MuJoCo 前设置 |
| `isolated_worker_unavailable` 或命名空间权限错误 | 执行 `command -v bwrap`、`python tools/setup_worker.py`，检查系统用户命名空间及 AppArmor 日志。使用管理员允许的隔离配置，保留沙箱保护 |
| 模型下载返回 401 或 403 | 在对应模型页核对授权和登录账户，或使用本地已有的授权模型副本 |
| `doctor` 查不到模型 | 核对 `ROBOT_MODEL_ROOT` 是否指向两个模型目录的共同父目录，并检查 `vendor/lingbot-depth/mdm/model/v2.py` |
| 连接不到视觉套接字 | 先用 `--backend inprocess` 验证，再排查服务用户、模型路径、环境和显存 |
| 在线请求超时或返回 429 | 查看 [装配规划与重试](ASSEMBLY_AGENT.md)，检查端点、授权和配额。用离线命令分开验证仿真 |
| 双臂任务停在 `REVIEW` | 检查实际夹持、释放后的图像和执行记录。该状态需要人工复核 |

仓库保留测试程序、机器人 URDF、STL 和[资产来源](assembly/assets/piper/SOURCE.md)。模型权重、第三方工作副本、密钥、运行缓存和实验数据由用户在本地单独维护。
