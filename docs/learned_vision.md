# SAM3 分割和 LingBot-Depth 深度补全

三个工具都接收 `capture` 产生的同一份帧字典。仿真、回放和真机共用接口。模型按需加载，仅从本地读取。加载工位、列出工具或使用传统视觉时不会加载模型或连接外部服务。

| 工具 | 输入 | 返回 |
|---|---|---|
| `segment` | `frame`、`target`，可选 `threshold` | SAM3 布尔掩码列表 `masks`、置信度 `scores`、逐实例统计 `objects`、分割方式 `segment_method` |
| `depth` | `frame` | 米制光轴深度 `depth`、方法 `depth_method`、原始有效像素 `sensor_pixels`、新增有效像素 `filled_pixels`、缺口 `gaps` |
| `locate` | 与 `segment` 相同 | 合并上述结果。每个实例含补全后的深度统计、原始深度统计 `sensor_measurement`、原始有效像素 `raw_pixels` 和新增有效像素 `filled_pixels`，标定和点数充分时给出可见点三维中位数 |

## 本机安装与实测

2026-12-29 在本项目验证了 [LingBot-Depth 权重](https://huggingface.co/robbyant/lingbot-depth-pretrain-vitl-14) 和 [MDM 固定版本](https://github.com/Robbyant/lingbot-depth/tree/f3a237e434ae987bc38281476d6cfb5df3e4d739)。项目的 `models/lingbot-depth/model.pt` 共 1,284,841,262 字节，SHA-256 为 `6ab1da5822e4fea712202616d1f3b683ce4b2f7f82ea58fb3f5ebd7cfae9c0e0`。源码和官方样例 0 位于 `.vendor/lingbot-depth/`，与大文件一样由 Git 忽略。

本机使用 Anaconda 的 `Robot_Agent` 解释器，Python 3.10.22、PyTorch 2.7.1、Torchvision 0.22.1、Transformers 5.3.0。依赖位于项目 `.vendor/`，执行 `./run.sh python` 会自动带入。两套模型均只从项目读取。GPU 驱动当前不可用，验证使用 CPU。

[Meta SAM3 固定版本](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7) 的 `models/sam3/model.safetensors` 共 3,439,938,512 字节。7 份文本文件在浏览器中直接显示，已按显示的原文格式在本地保存。分词器使用 OpenCLIP 的相同 BPE 表进行序列化。所有文件的 SHA-256 均与该版本核对，摘要记录在 `tools/download_weights.py`。无需额外下载 `sam3.pt`。

在项目根目录运行以下命令。它使用官方示例 0 的 640 × 480 RGB、原始深度和内参，先分割地面，再对同一帧调用 `locate`。首次启动需加载模型，随磁盘和 CPU 速度可能需要几分钟。测试不打开相机、不控制机械臂，也不调用远端 API。

```bash
HARNESS_VISION_DEVICE=cpu ./run.sh python -m tools.check_vision
```

本机实测分割地面置信度 0.98065，掩码 140,694 像素。原始整帧有 305,687 个有效深度，新增 1,513 个，其中 80 个位于该掩码内。相机系可见点中位数约为 (0.129, 0.387, 2.122) m。两步合计约 148 秒，含首次模型加载，不含 Python 和 PyTorch 导入时间。返回的 `gaps` 为空。

图像分割使用 `Sam3Model`，权重的完整配置标记为 `sam3_video`。后处理将已经阈值化的 0/1 整数掩码转成布尔数组。CPU 下 MDM 使用 PyTorch SDPA，保留过滤后的深度令牌，无需 xFormers。样例推理只能检验工具链，不能证明实际工位的定位精度。

## 安装与检查

运行 `--check` 会核对本地权重及全部配套文件的 SHA-256，缺失时返回非零退出码。它不测试模型推理、设备或相机。

```bash
./run.sh python tools/download_weights.py --model lingbot-depth --check
./run.sh python tools/download_weights.py --model sam3 --check
```

[SAM3 官方仓库](https://huggingface.co/facebook/sam3) 管理访问许可。使用已获得授权的 Hugging Face 账号登录，按终端提示输入其访问令牌。下载器使用 Hugging Face 自己的凭据，不读取项目的 `apikey.txt`。以下命令仅供需要重新下载时使用。

```bash
./run.sh python -m huggingface_hub.cli.hf auth login
./run.sh python tools/download_weights.py --model sam3
```

可选 `--model both` 同时处理两个模型。使用浏览器从[固定版本](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7)下载时，把 `model.safetensors`、`config.json`、`processor_config.json`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`vocab.json`、`merges.txt` 放进同一目录，例如 `~/下载/sam3`。以下导入命令不联网，不会使用未通过 SHA-256 核对的权重替换原文件。

```bash
/usr/bin/python3 tools/download_weights.py --model sam3 --from-dir "$HOME/下载/sam3"
```

在新机器上可从浏览器下载 [MDM 官方源码 ZIP](https://codeload.github.com/Robbyant/lingbot-depth/zip/f3a237e434ae987bc38281476d6cfb5df3e4d739) 和同版本的 `model.pt` 到同一目录。以下命令只适用于尚未安装 MDM 的工位。若已有源码目录，去掉 `--mdm-zip` 及其路径。

```bash
/usr/bin/python3 tools/download_weights.py --model lingbot-depth --from-dir "$HOME/下载" \
  --mdm-zip "$HOME/下载/lingbot-depth-f3a237e434ae987bc38281476d6cfb5df3e4d739.zip"
```

新机器上的运行环境安装步骤见[项目说明](../README.md)。项目提供了已锁定版本及安装包哈希的 `tools/robot_agent_requirements.txt`。

默认权重根目录为项目的 `models/`，用 `HARNESS_MODEL_ROOT` 指定其他目录。推理优先使用可用的 CUDA，可用 `HARNESS_VISION_DEVICE` 选择 `cpu` 或 `cuda:1` 等。MDM 内参由像素单位换算成按宽高归一化的形式，不改变原始帧。

## 结果验收与恢复

- `segment` 默认实例置信度下限为 0.5。未检出目标时，若颜色有可拉伸范围，在同一像素网格上拉伸对比度后再试一次，保持目标文字和阈值不变。仍为空时报告 `target_not_found`，保留多个实例供调用方判断。
- `depth` 验证 RGB、米制浮点深度对齐关系及可用内参。正常时优先返回有效模型值，预测无效处保留有效原始值。读取原始深度可用 `get_depth`。原始深度全部缺失时报告 `missing_sensor_depth`。
- 模型缺失、推理失败或未补回任何缺失像素时，尝试对四个原始邻居都有有效深度且极差不超过 0.005 m 的孤立孔洞做一次插值。结果标记为 `local_holes` 或 `raw`，保留 `depth_incomplete` 缺口供任务继续恢复。插值范围为旧项目的局部修复参数，与任务验收容差分开设置。
- `locate` 的分割与深度阶段独立。分割器不可用时仍保留深度，深度模型不可用时可保留原始几何和分割，缺口不会被这些部分结果清除。常规反投影失败时，仅对已校正且无畸变的图像尝试内参逆矩阵射线投影。每个目标至少需要 3 个有效点才能计算相机系三维中位数 `point_camera_m`。若帧含外参，再计算 `point_world_m`。该点代表可见表面，物体中心或抓取位姿需要另外估计。
- 要验收原始深度覆盖率，在任务里将 `$parts.objects.0.sensor_measurement` 传给 `check_quality`。对整个 `$parts.objects.0` 验收时，统计覆盖率包含模型补全像素。两类统计都无法独立证明毫米级定位精度。

## 已有 RGB-D 帧联合推理

完成 SAM3 和深度模型安装后，以下示例可读取 `call capture --save-frame fixed.npz` 保存的帧。检查缺口后再保存可用输出。

```bash
./run.sh python - <<'PY'
from contextlib import closing
import numpy as np
from harness import Journal, ToolSession, Workcell, read_cell

with np.load("fixed.npz") as data:
    frame = {k: v.item() if v.ndim == 0 else v for k, v in data.items()}
with Workcell(*read_cell("replay")) as cell, closing(Journal(":memory:")) as db:
    session = ToolSession(cell, journal=db)
    result = session.call_tool("locate", frame=frame, target="RAM module")
    print(result["objects"], result["gaps"])
    if not result["gaps"]:
        np.savez_compressed("located.npz", depth=result["depth"], masks=result["masks"])
PY
```

在任务步骤中把 `capture` 结果标为 `photo`，随后用 `{"tool":"locate","as":"parts","args":{"frame":"$photo","target":"RAM module"}}`。可将 `$parts.depth` 与选定实例的 `$parts.masks.0` 传给 `depth_stats`。

## 更换推理实现

调用 `harness.learned_vision.register(catalog, segmenter=my_segment, refiner=my_depth)`。前者签名为 `(frame, target, threshold)`，返回布尔掩码与分数两个序列，后者签名为 `(frame)`，返回 H×W 米制浮点深度数组。每份目录仅缓存最近一帧、一个目标与阈值的有效结果。帧字典按不可变快照处理，修改图像应生成新帧字典。

离线接口测试用 `./run.sh python -m unittest tests.test_learned_vision tests.test_download_weights -v`。测试注入模拟预测器，验证像素坐标与米制单位换算、同帧复用、异常恢复和跨工具引用。
