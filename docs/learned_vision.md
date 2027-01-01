# SAM3 分割和 LingBot-Depth 深度补全

All three tools accept the frame dictionary returned by `capture` in simulation, replay and hardware sessions. Models load from local files. Reading a workcell configuration or listing tools does not start a vision worker.

| 工具 | 输入 | 返回 |
|---|---|---|
| `segment` | `frame`、`target`，可选 `threshold`、`box_xyxy` | 选中实例的 `selected_mask`、`selected_object` 和选择状态 `selection_status`，另保留 `masks`、`scores`、`objects`、`segment_method`、`selection` 和 `attempts` |
| `depth` | `frame` | 米制光轴深度 `depth`、方法 `depth_method`、原始有效像素 `sensor_pixels`、新增有效像素 `filled_pixels`、缺口 `gaps` |
| `locate` | `frame`、`target`，可选 `threshold` | 合并上述结果。每个实例含补全后的深度统计、原始深度统计 `sensor_measurement`、原始有效像素 `raw_pixels` 和新增有效像素 `filled_pixels`，标定和点数充分时给出可见点三维中位数 |

## Vision service modes

Set `HARNESS_VISION_SERVICE` on the task command to choose how vision requests run.

| Mode | Behavior |
|---|---|
| `managed` | The default for CLI `run` and `resume` on Linux. A private worker loads SAM3 and LingBot-Depth in the background while the task starts. The first vision request waits if loading is still in progress. |
| `auto` | Try the shared local server, then use the task process if the server is unavailable. |
| `required` | Send inference requests to the shared local server. Requests fail if it is unavailable. |
| `off` | Run inference in the task process on demand. |

The managed worker stays available while the CLI is open, including human input waits and Dashboard pauses. When the command exits, including after `--once` or Ctrl+C, the worker exits too. A later `resume` starts a fresh worker. If the worker disconnects during a request, the task retries once with a new worker and falls back to in-process inference if the connection fails again.

The shared server is optional. Start it separately with `./run.sh python -m tools.vision_server` for `auto` or `required`. Managed tasks use the current project code and leave independently started servers running, so both can occupy GPU memory.

Use `./run.sh python -m tools.vision_server --status` to inspect the shared server. To retire a manually started server, run `./run.sh python -m tools.vision_server --stop` from the same project with the same model directory. This works from a new terminal, including for older servers that lack box prompts. Neither command targets managed workers. If the shell previously exported `HARNESS_VISION_SERVICE=required`, set it to `managed` for subsequent tasks.

## 分割复盘

默认情况下，每次任务调用 `segment` 返回结果后，执行端会在本地更新 `runs/sam3/<JOB_ID>/index.html`。用浏览器打开该文件可按调用顺序比较各轮结果。保留同级子目录，页面通过相对路径读取图片。指定 `--library` 时，`sam3` 位于技能库目录的上一级。仿真、回放、真机、常驻推理服务和嵌套调用（如 `locate`、文字目标的 `find_object`）使用同一份保存逻辑。

| 文件 | 复盘用途 |
|---|---|
| `original.png` | 输入 RGB 原图，未检出时也保留 |
| `crop.png` | 局部搜索的实际输入，原图裁剪坐标记录在 `roi_xyxy`，右、下边界不含在内 |
| `contrast.png` | 仅在做过对比度重试时保存，内容为实际送入第二次推理的图像 |
| `overlay.png` | 在原图标注实例掩码、框、编号和分数。重叠时以单独的掩码为准 |
| `mask_000.png` | 与输入同尺寸的单通道掩码，前景 255，背景 0 |
| `cutout_000.png` | 在原图上按掩码抠图，按 `bbox_px=[x,y,w,h]` 裁剪，背景透明 |
| `metadata.json` | 任务、轮次、调用路径、相机、帧号、提示词、阈值、裁剪区域、选择依据、建议编号、分割方式、缓存命中和缺口 |

实例从 000 开始，编号对应 `masks` 的下标。未检出时不生成掩码和抠图。局部搜索仍在叠加图中标出实际裁剪框。模型抛错且没有返回预测时，查任务的工具异常记录。任务事件 `sam3_review` 指向结果目录，`sam3_review_error` 记录留存故障。图像写入失败不会清除有效预测。缓存命中也按此次调用单独归档。

### 跟踪目标与重新拍摄

同一物体在两张图中可能分别排在索引 1 和 0。用相同的步骤级 `target_id` 标明物理目标，把 `$seg.selected_mask` 传给掩码统计、点云和装配工具，把 `$seg.selected_object` 用于读取相应实例的统计。数字索引只描述单次输出中的候选顺序。对新图重新确认物体、槽位及提示框，尤其要区分整排插槽与指定单槽。

| `selection_status` | 可用结果 |
|---|---|
| `selected` | 选中一项候选。还需按任务核查身份、几何和质量条件 |
| `ambiguous` | 参照物或目标不唯一。两个选中字段均为空。指定 `target_id` 的分割会触发恢复，未指定目标编号的普通枚举仍可查看候选 |
| `missing` | 本次没有可用候选。检查 `gaps` 及排除理由后调整方法 |

框提示仍使用原图像素。新帧上的掩码、深度、内参和变换应来自匹配的观测。分割失败帧的 RGB 可以用于重试提示框，不能代替新的深度观测。

如果人工仅补充原图中的方位，优先在同一帧重新搜索。若人工移动过物体或要求重新拍摄，修订计划应为 `capture` 指定新的 `step_id`，保留原变量名，再基于新图定位。例如 `{"tool":"capture","step_id":"after_operator_move_1","as":"photo","args":{"camera":"fixed"}}`。这样即使计划前缀中的相机和变量名一样，也会执行本次采集。

本功能只保存本地 RGB 复盘资料，不改变上传策略。它与 RGB-D 关键帧的 `save` 开关独立，默认不自动清理。需要关闭时在**任务进程**的启动命令前加 `HARNESS_SAVE_SAM3=0`。已有任务日志如仅保留掩码形状，无法恢复当时的像素。

## 按人工建议搜索

在等待人工答复时输入 `The RAM module is at the lower left of the motherboard.`，系统会在同一任务之后的固定相机搜索中先定位主板。可以指定 `left wrist camera` 或 `rear wrist camera`。未指定时沿用该目标最近一次方位提示的机位，首次默认 `fixed`。同一目标、同一机位的新方位替代旧方位。输入 `In the fixed camera, the RAM module is not at the lower left of the motherboard.` 可撤销该机位的这条线索。本地方位解析使用英文，其他建议作为原文保留给 R。其他目标也可使用结构化答复，示例如下。

```json
{"search_hint":{"target":"part","reference":"tray","direction":"below","camera":"side","aliases":["metal strip"]}}
```

- 每次搜索的 `sam3_search` 事件记录相机、帧号、建议 ID、各次实际提示词及区域。规划输入 `history.human_advice` 包含历轮有效建议，`last_search` 记录最近一次对应的搜索。原文、提示和模型得分都无法代替实际测量。
- `selection.selected_index` 从 0 开始，原始候选顺序不变。判据比较候选与同区域参照物的掩码交并比（至少 0.8 标记近乎重合）、指定方向、原始深度分布及旋转矩形长宽比。多个内存条候选竞争时，长宽比至少为 2 的优先。缺少深度时不凭空生成深度证据。以上为视觉判断经验值，未改变机械臂参数。
- 参照物找不到或不唯一、候选仍有歧义时，查看 `gaps` 和 `selection.candidates`，换视角或请求人工标注。文字目标的 `find_object` 只用选中的实例和原始深度。需要所有候选时可查看 `segment` 的 `objects` 及 `masks`。
- 有明确方位提示且默认阈值 0.5 的局部搜索全部漏检时，对任意物体增加一次诊断搜索。诊断阈值 0.1 的结果标为 `purpose=proposal`，仅用唯一候选的外接框确定更小的搜索区域，按宽高各外扩八分之一。新区域按 0.5 重新分割。内存条有专用同义词，其他物体使用提示中的目标名诊断并用原描述复查。复查失败仍返回未检出。指定其他阈值的搜索不会触发此分支。

## 连续漏检如何换工具

双臂工位的 `operator=rear`，`observer=left`。本机终端可运行第一条命令只读左腕相机。第二条对之前保存的 RGB-D 帧执行同一搜索流程。两种诊断均使用本地模型，不发运动命令、不请求 R。

```bash
./run.sh python -m tools.capture_sam3
./run.sh python -m tools.capture_sam3 --replay-frame outputs/sam3/b4636be92c6a4d64825282299934a3dd/frame.npz
```

1. 每个任务按方法、物体、相机、场景和动作阶段记录 `search_misses`。同一目标在不同轮次换描述或图像变量时，沿用步骤顶层的 `target_id`。没有 ID 时，按已知同义词、同机位人工提示或归一化的目标文本、颜色选择器关联。相机独立计数，成功清除对应记录。一次对比度重试不计为两次搜索。
2. Each eligible object search starts with a local full-frame `discover_regions` pass. This covers text, box, colour and instance searches in `segment`, `locate`, `measure_region`, `measure`, `find_object` and nested skills. `color_mask` alone is a pixel operation. The same camera exposure, task, calibration and action epoch can share proposals. A new exposure gets new proposals. A tool ban, an unavailable provider or a hard budget can prevent this optional pass. It consumes one tool call when computed and does not capture another frame. Clean searches return `region_proposals` without opening a recovery incident. Repeated misses or conflicting selections also expose the proposals in `search_recovery`.
3. `discover_regions` 使用局部深度起伏、灰度边缘和轮廓生成候选框。没有深度时仍可用图像轮廓。框采用原图像素 `[x1,y1,x2,y2)`。传统工具 `measure_region` 的 `roi` 则是 `[x,y,width,height]`。候选的 `identity_confirmed=false`，不能直接当作抓取点。上面的单帧诊断会用第一个候选框额外试一次 SAM3，单独记录为 `region_preview`，原始漏检结果保留。
4. 正式任务在 R 可用且有预算时按恢复流程重新规划。默认允许对 SAM3 失败附图，颜色测量只提供结构化结果。任务级 `constraints.allow_image_upload=false` 优先于工位配置。每次规划可附任意数量的显式图片和失败帧，同一队列中像素完全相同的图片共用一个附件 ID。检查事件 `reasoning_request.sam3_failure_image` 与 `attached_image_ids`，确认本次准备的附图。网络异常时，这些字段不能证明模型已收到。监控流和深度图不自动发送。
5. 若本次已附图，R 可在修订计划中调用 `segment`，使用 `frame={"recovery_image_id":"本轮图片ID"}` 和 `box_xyxy` 对同一 RGB 图重新分割。该引用只供本次复查。跨进程恢复、新帧定位和三维测量需重新取证，不能把旧掩码与新深度拼接。另可在普通任务帧上显式给框。
6. 对只读观测、位置估计和纯计算，同一工具、参数、角色、目标 ID 及场景的步骤再次失败且已声明的备选用尽后，E 按相同作用、输入参数、可用设备和读写属性查找独立实现。保留显式相机，不把包装别名当新方法。缺少可用实现、替代方法失败或只能得到未确认区域时，`tool_request` 记录尝试、所需能力和可用扩展机制。R 收到请求后可复用工具、组合 `create_skill`、用 `create_tool` 创建只读计算，或明确报告缺口。发出请求本身不会安装新包、执行新动作或放宽原有质量条件。

使用正提示框时，`prompt_box_fraction` 表示掩码中落在框内的像素占该掩码面积的比例。低于一半的掩码标记为 `outside_prompt_box`，避免选择仅与框边缘相交的大块背景。该比例与模型分数分开记录，不改变 SAM3 的分数阈值。

### 模型服务拒绝过大请求时

默认用原分辨率 PNG 一次上传。服务明确拒绝过大负载（如 HTTP 413）后，执行端可用较小的 JPEG 表示重试，原图尺寸、原始像素和 SAM3 输入保持不变。如果服务明确拒绝图片数量，或压缩后仍无法接收全部图片，则分批发送。每次实际请求都受模型访问预算约束，补发使用恢复请求。

中间批次仅收集 `image_summary`，不能下发动作或判定任务完成。最后一批保留失败原图，提供之前批次的描述以辅助规划。摘要不能充当原图验收证据。查看 `image_delivery_retry` 与 `image_batch_reviewed` 事件可核对分批过程。单张图压缩后仍被拒绝时会明确报错。待发像素仅在当前进程内保留。

## 离线重放

在已安装 SAM3 的项目环境中运行下列命令。第一条固定原图和区域，逐项比较 RAM stick、RAM module 与 0.5、0.1 的四种组合。第二条按人工提示重放实际自动搜索。二者都只使用本地 RGB 图和本地权重，不连接相机、机械臂或在线模型。可替换 `photo` 为其他任务的 `original.png`，同时指定对应的相机名称。示例中的固定坐标仅用于复现实验。

```bash
photo=outputs/cameras-20261230-163725-kCth/fixed.png
./run.sh python -m tools.replay_sam3 "$photo" --reference 'computer motherboard' --direction lower_left --roi 235 220 382 348
./run.sh python -m tools.replay_sam3 "$photo" --camera fixed --target 'RAM stick' --advice 'Lower left of the motherboard'
```

命令结束时会打印 `outputs/sam3/<编号>/index.html` 的完整路径。手动对照另存 `comparison.json`，自动搜索另存 `result.json`。实际工位验证记录见[内存条任务复盘](ram_run_review.md)。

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

- `segment` 默认实例置信度下限为 0.5。未检出目标时，若颜色有可拉伸范围，在同一像素网格上拉伸对比度后再试一次，保持目标文字和阈值不变。内存条还会尝试同义词和上文的局部复查。搜索全部为空时报告 `target_not_found`，保留多个实例供调用方判断。
- `depth` 验证 RGB、米制浮点深度对齐关系及可用内参。正常时优先返回有效模型值，预测无效处保留有效原始值。读取原始深度可用 `get_depth`。原始深度全部缺失时报告 `missing_sensor_depth`。
- 模型缺失、推理失败或未补回任何缺失像素时，尝试对四个原始邻居都有有效深度且极差不超过 0.005 m 的孤立孔洞做一次插值。结果标记为 `local_holes` 或 `raw`，保留 `depth_incomplete` 缺口供任务继续恢复。插值范围为旧项目的局部修复参数，与任务验收容差分开设置。
- `locate` 的分割与深度阶段独立。分割器不可用时仍保留深度，深度模型不可用时可保留原始几何和分割，缺口不会被这些部分结果清除。常规反投影失败时，仅对已校正且无畸变的图像尝试内参逆矩阵射线投影。每个目标至少需要 3 个有效点才能计算相机系三维中位数 `point_camera_m`。若帧含外参，再计算 `point_world_m`。该点代表可见表面，物体中心或抓取位姿需要另外估计。
- 要验收原始深度覆盖率，在任务里将 `$parts.selected_object.sensor_measurement` 传给 `check_quality`。对整个 `$parts.selected_object` 验收时，统计覆盖率包含模型补全像素。两类统计都无法独立证明毫米级定位精度。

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

在任务步骤中把 `capture` 结果标为 `photo`，随后用 `{"tool":"locate","as":"parts","target_id":"ram_module","args":{"frame":"$photo","target":"RAM module"}}`。确认 `selection_status=selected` 且无缺口后，可将 `$parts.depth` 与 `$parts.selected_mask` 传给 `depth_stats`。

## 更换推理实现

调用 `harness.learned_vision.register(catalog, segmenter=my_segment, refiner=my_depth)`。前者签名为 `(frame, target, threshold)`，返回布尔掩码与分数两个序列，后者签名为 `(frame)`，返回 H×W 米制浮点深度数组。每份目录仅缓存最近一帧、一个目标与阈值的有效结果。帧字典按不可变快照处理，修改图像应生成新帧字典。

离线接口测试用 `./run.sh python -m unittest tests.perception.test_learned_vision tests.perception.test_download_weights -v`。测试注入模拟预测器，验证像素坐标与米制单位换算、同帧复用、异常恢复和跨工具引用。
