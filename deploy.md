# FPMA 双 PiPER 工位部署

## 1. 在原主机打包

停止旧主机上的任务、监控和模型服务。将下方的 `U盘卷标` 换成实际挂载目录，在项目根目录执行。已有的 `runs/` 会随同工位台账一起迁移。

```bash
USB="/media/$USER/U盘卷标"
files=(run.sh harness tools configs tasks advice docs examples tests pyproject.toml requirement.txt README.md .vendor/wheels .vendor/lingbot-depth)
if [ -d runs ]; then files+=(runs); fi
tar --exclude=__pycache__ -cf "$USB/fpma.tar" "${files[@]}"
```

在 U 盘上备齐以下文件。SAM3 的配套文件可从原项目 `models/sam3/` 补齐。新主机已安装 RealSense 的 USB 规则时可跳过第三项。

- `models/sam3/` 下放置 `model.safetensors`、`config.json`、`processor_config.json`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`vocab.json`、`merges.txt`。
- `models/lingbot-depth/model.pt`。
- 将 [RealSense 官方 USB 规则](https://github.com/realsenseai/librealsense/blob/master/config/99-realsense-libusb.rules) 的原始文件保存为 U 盘根目录的 `99-realsense-libusb.rules`。

## 2. 在新主机安装运行环境

使用 Ubuntu x86_64、Bash 和 Conda。使用 NVIDIA GPU 时先安装显卡驱动，确认 `nvidia-smi` 能列出显卡。以下命令使用全新的项目目录和 Conda 环境。

```bash
USB="/media/$USER/U盘卷标"
sudo apt-get update
sudo apt-get install -y iproute2 usbutils libusb-1.0-0 libgl1 libglib2.0-0 libgomp1
mkdir -p "$HOME/Fast_Practics_Multi_Agent"
cd "$HOME/Fast_Practics_Multi_Agent"
tar -xf "$USB/fpma.tar"
chmod +x run.sh
conda create -y -n Robot_Agent python=3.10 pip
conda activate Robot_Agent
conda env config vars set HARNESS_PYTHON="$CONDA_PREFIX/bin/python"
conda activate Robot_Agent
bash tools/install_robot_agent.sh --python "$CONDA_PREFIX/bin/python" --offline
./run.sh python tools/download_weights.py --from-dir "$USB/models"
```

确认 `sam3` 和 `lingbot-depth` 均输出 `SHA-256 OK`。之后可从本机项目的 `models/` 加载两套权重。

## 3. 接入三台相机与两台机械臂

安装相机 USB 规则。已安装 RealSense 规则时跳过第二条命令。

```bash
sudo install -m 0644 "$CONDA_PREFIX/lib/python3.10/site-packages/pyorbbecsdk/shared/99-obsensor-libusb.rules" /etc/udev/rules.d/
sudo install -m 0644 "$USB/99-realsense-libusb.rules" /etc/udev/rules.d/
sudo udevadm control --reload-rules
```

将三台相机重新接入 USB 3 端口，接入两个 USB-CAN 转接器。按实物核对 `configs/calibration_results.json` 中的设备绑定。

| 工位 ID | 设备 | 当前序列号 | 配置字段 |
|---|---|---|---|
| `left` | 左臂 PiPER 的 USB-CAN | `0023001F4648570B20303731` | `arms.left.usb_can_serial` |
| `rear` | 后臂 PiPER 的 USB-CAN | `003300285246571220393733` | `arms.rear.usb_can_serial` |
| `left_wrist` | 左腕 Gemini 305 | `CV2B9610000F` | `cameras.left_wrist.serial` |
| `rear_wrist` | 后腕 Gemini 305 | `CV2B9610004M` | `cameras.rear_wrist.serial` |
| `fixed` | 固定 RealSense D435i | `337122072504` | `cameras.fixed.serial` |

仅更换主机且安装位置未变时保留现有标定。更换相机、改变相机或两臂基座位置、改变工具安装时，在执行运动前更新对应内外参、双臂基座变换和 TCP 标定。当前标定使用 640 × 480 彩色流。

在两臂空闲且没有其他控制程序运行时，按序列号配置两个 CAN 接口。重启或重新插拔后若接口未启用，重新执行此段。

```bash
sudo modprobe gs_usb
./run.sh python - <<'PY'
import subprocess
from harness.adapters.hardware import _can_name
from harness.cell import read_cell

_, calibration = read_cell("piper")
ports = {arm: _can_name(calibration["arms"][arm]["usb_can_serial"]) for arm in ("left", "rear")}
if len(set(ports.values())) != 2:
    raise SystemExit("请核对两台 USB-CAN 的序列号")
for arm, port in ports.items():
    print(arm, port, flush=True)
    for args in (["down"], ["type", "can", "bitrate", "1000000"], ["up"]):
        subprocess.run(["sudo", "ip", "link", "set", "dev", port, *args], check=True)
PY
ip -details link show type can
```

## 4. Configure local vision

PiPER `run` and `resume` start a private vision worker by default. SAM3 and LingBot-Depth load in the background while the task starts. The worker stays active while the command waits for input. It exits with the task command. If you previously exported `HARNESS_VISION_SERVICE=required`, restore the default in the same terminal.

```bash
unset HARNESS_VISION_SERVICE
```

Use `./run.sh python -m tools.vision_server --status` only to inspect an independently started shared server. A managed task leaves any such server running. See [vision service modes](docs/learned_vision.md#vision-service-modes) for shared and in-process inference.

## 5. 启动监控与任务

For an optional preview, close any other camera applications. Run the command below and open the [local Dashboard](http://127.0.0.1:8765/) to check the fixed and both wrist cameras.

```bash
cd "$HOME/Fast_Practics_Multi_Agent"
conda activate Robot_Agent
./run.sh dashboard --platform piper --cameras
```

Press Ctrl+C to close the standalone preview. From the project directory, run this inspection task to capture a frame and check depth without moving the arms.

```bash
./run.sh run --platform piper --planner local --task inspect --dashboard
```

使用在线规划器前，在任务终端输入可用模型 ID 和密钥。每次启动或续行任务时，在原来的 `./run.sh run` 或 `./run.sh resume` 命令末尾加 `--dashboard`。在同一浏览器地址查看任务与三路画面，无需另开独立预览。

```bash
read -rp '模型 ID > ' HARNESS_MODEL
read -rsp 'API Key > ' HARNESS_API_KEY
printf '\n'
export HARNESS_MODEL HARNESS_API_KEY
```
