# 视觉测量

`harness.vision` 是一组离线纯函数，使用调用者提供的同一帧完成选区、测深和几何计算。仿真、回放和真机共用这些函数，采集由适配器负责。

动作前检查、已知参考深度的误差要求及失败恢复参见[质量参数](recovery.md)。

## 一个可复现的例子

在项目根目录执行以下 Python 片段。

```python
import numpy as np
from harness.vision import measure_region, check_quality

rgb = np.zeros((20, 30, 3), dtype=np.uint8)
rgb[3:9, 10:18] = [190, 50, 30]
frame = dict(rgb=rgb, depth=np.full((20, 30), 0.4),
             K=[[100., 0., 15.], [0., 100., 10.], [0., 0., 1.]],
             D=[], camera="top", frame_id="frame-1")
m = measure_region(frame, lower=[160, 0, 0], upper=[255, 90, 90])
print(m["pixels"], m["median_m"], m["point_camera_m"])
print(check_quality(m, min_pixels=8, min_valid_fraction=.85, max_spread_m=.005))
```

本例选中 48 个像素，深度中位数为 0.4 m。例中的三个判据只用于评价这份测量，函数没有预设验收阈值。删除它们后，`check_quality(m)` 只报告是否有可归属于单个选区的深度证据。通过这项检查无法证明物体装配完成或抓取成功。

## 帧和选区

- `rgb` 是 H×W×3 的 RGB 图。使用 OpenCV 读取 BGR 文件时应先转换通道。对齐的 `depth` 是米制光轴深度，尺寸为 H×W。空洞、非正值和非有限数不参与深度统计。
- `K`、`D` 是与当前图像分辨率和畸变状态匹配的 OpenCV 内参和畸变系数。对已去畸变图像使用对应的新内参和空畸变系数。光学系 X 向右，Y 向下，Z 向前。
- `measure_region(frame, lower=None, upper=None, roi=None, component=None)` 默认使用整幅图。上下限包含边界。`roi=[x,y,w,h]` 指定像素区域。命中多个分离的八连通域时返回 `ambiguous_component`。可用 ROI 缩小范围，或以 `component=0` 选择面积最大的一块，数字按面积降序从零计数，同面积按上边缘、左边缘顺序排列。颜色相同且相接的两个目标需要额外分割。
- `color_mask(image, lower, upper)` 返回布尔数组。`mask_stats(mask)` 返回像素数、质心与外框。`depth_stats(depth, mask)` 的 `valid_fraction` 以掩码内全部像素为分母，`spread_m` 为有效深度的第 90 和第 10 百分位之差。
- `point_camera_m` 是有效点云三轴的坐标中位数。仅当帧含采集时刻的 `T_world_camera` 才会给出对应的世界坐标。缺少深度时保留二维选区结果，缺少内参时仍可统计原始深度。
- 测量保留 `frame_id`、`camera`、`time_s`、`clock`、`sync` 和 `calibration_version`，证据缺口记录在 `gaps` 中。

## 几何结果的含义

| 调用 | 数据含义 |
| --- | --- |
| `project(point, K, D=None)` | 光学系三维点投影到 RGB 像素 [u,v] |
| `deproject(pixel, depth_m, K, D=None)` | 去除像素畸变，用光轴深度反投影到光学系 |
| `point_cloud(frame, mask=None, T_reference_camera=None)` | 按行排列的 N×3 可见点。可传入从光学系到参考系的变换，缺少内参或有效深度时返回空数组 |
| `measure_assembly(frame, part, target, reference="camera", T_reference_camera=None)` | 目标减零件的二维质心差 `delta_px`，以及有测深证据时的三轴位移 `delta_m`。不估算旋转 |
| `measure_end_levels(frame, first, second, reference, T_reference_camera=None)` | 分别把两端点云转换到参考系，对 Z 取中位数。`delta_m` 等于第二端减第一端。是否齐平、是否锁定由任务分别验收 |
| `triangulate(frame_a, pixel_a, frame_b, pixel_b, static_scene=False)` | 已匹配像素对应两条世界系射线最短连线的中点，附两射线间距 `ray_gap_m`。间距不能直接当作定位误差 |

`part`、`target`、`first` 和 `second` 都是选区字典，接受 RGB 范围、ROI、连通域序号，还可用 `bounds_m=[[xmin,ymin,zmin],[xmax,ymax,zmax]]` 指定参考系下的空间范围。使用工件坐标系定义端区时传入 `reference="part"` 和对应帧的 `T_reference_camera`。选择 `reference="world"` 时可直接使用帧内的 `T_world_camera`。

三角化需要各自曝光时刻的世界外参。相同的非空 `sync_id` 表示适配器已经标注两帧属于同一曝光组。对于分时拍摄且已知目标静止的场景，调用者可明确传入 `static_scene=True`。同一次批量读取无法证明同步曝光。时间对应关系未知、射线平行或无正向交会时，结果保留证据缺口。

## 通用多视角测量

工具目录中的 `measure_assembly` 和 `measure_end_levels` 还接受 `views`。融合需要至少两路不同机位、
同一参考系下的外参以及有效深度。缺少同步关系时仅在已确认场景静止的情况下设置
`static_scene=true`。单帧时可使用上表中的选区接口。

- `measure_assembly(views=...)` 可以省略 `part` 和 `geometry`。优先传
  `masks={机位: {pick: 工件掩码, fixture: 目标掩码}}`。每个掩码取自对应帧的单个实例。
  缺少掩码时，算法假设主要区域是水平支承面，在上方寻找可分离的两层点云。默认取较高层作工件候选。
  只有旧 `part="peg"` 或 `"lpeg"` 在高度不可分且有 RGB 时才尝试演示配色。结果的 `selection`
  区分 `instance_masks`、`height_candidates` 与 `legacy_color_candidates`。候选身份需要另行确认。
- `pick_xyz_m` 和 `fixture_xyz_m` 以可见点的 XY 包围框中心和 Z 中位数组合，`delta_m` 等于后者减前者。
  遮挡或视角变化会移动这些中心。它们不提供物体朝向、TCP 抓取关系或插入深度。
- `measure_end_levels(views=..., axis_xy=[0,1])` 沿参考系 Y 轴测量两端高度。默认方向是 X 轴。
  方向来自现场证据，输入可为任意非零二维向量。可传 `masks={机位: 工件掩码}` 和 `fixture_xy`。
  缺省用各机位共同的可见范围取样。每机位分别取两端 Z 的第 95 百分位，再跨机位取中位数。
  `delta_m` 等于正向端减负向端，`difference_mm` 是绝对差。调换轴方向只改变有符号差的正负。
  `status="measured_only"` 表示得到了两端样本，遮挡可能使样本偏离实际端点。
- 可选 `geometry` 接受以米为单位的 `pick_height_m`、`fixture_height_m`、`length_m`、`width_m`，
  分别兼容旧 `ram_height_m`、`board_height_m`、`ram_length_m`、`slot_width_m`。
  R 提供的参考量标记 `source="model"`。高度仅帮助区分两个候选层，长宽仅用于两端取样。
  输入、未知量和实测值分别见 `geometry.hints`、`unknown` 和 `observed`。旧 `part="ram"` 与
  `check_ram_edges` 保留原字段名。没有足够观测时保留 `gaps`，不会用估计尺寸补造读数。
