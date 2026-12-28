# DualAgent 会话工具参考

本页列出双 PiPER MuJoCo 工位和[实机会话](PIPER_BACKEND.md)的工具。运行时还会按设备、白名单、运动和图像授权过滤。用 `describe_tool` 查询当前会话的实际签名。示例里的 `$变量` 必须先绑定到当前任务的可靠结果。专用装配测量仅用于仿真。

## 输入类型

- **FrameID**　单次拍摄快照 f_，绑定原始图像、深度及曝光时标定
- **Views**　同组相机名到 FrameID 的映射
- **ArtifactID**　会话内只读数组句柄 a_，不可跨会话引用
- **ImageID**　uint8 RGB 图像 H×W×3 的 a_ 句柄
- **DepthID**　米制光轴深度浮点矩阵 H×W 的 a_ 句柄，零表示缺测
- **CloudID**　非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标
- **MaskID**　H×W 布尔掩码 a_ 句柄，真值为选中像素
- **MatrixID**　数值矩阵 a_ 句柄
- **Transform**　4×4 齐次刚体变换或 MatrixID，右手旋转，平移 m
- **Matrix**　非空二维数值数组或 MatrixID
- **Matrix3**　3×3 有限数值矩阵或 MatrixID
- **Clouds**　2 到 16 个 CloudID，须同坐标系
- **Points**　非空 N×3 XYZ 或 CloudID
- **Pixel**　原图 [u,v]，单位像素，左上角为原点
- **Pixels**　原图 [u,v] 列表
- **Boxes**　原图 [左,上,右,下] 像素框列表
- **Vec2**　两个有限数值
- **Vec3**　三个有限数值
- **Vec6**　六个有限数值
- **JointVector**　关节数组，长度取对应机械臂的 `dof`
- **Arm**　operator 操作臂或 observer 主动视觉臂
- **Int**　整数，不能为布尔值
- **Number**　有限实数，不能为布尔值
- **Text**　字符串
- **Names**　字符串列表
- **Any**　由工具按上下文校验
- **Object**　JSON 对象
- **Steps**　有序工具步骤列表
- **Params**　形参名与类型的映射，兼容旧名称列表
- **Cases**　1 到 5 个含 args 与 expect 的独立样例

## 采集、标定和视觉

### `capture`　新拍一路 RGB-D

返回 `FrameID`。camera 取自工位相机名。返回 f_ 帧句柄，包含同次拍摄的彩色、对齐深度与标定。不要用于跨次同步。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| camera | Text | 必填 | 字符串 |

```json
{"tool": "capture", "args": {"camera": "main"}}
```

### `capture_multi`　同步拍摄多路 RGB-D

返回 `Views`。省略 cameras 选择全部。相机名不可重复，超出 max_skew_ms 拒绝。返回相机名到 FrameID 的映射。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cameras | Names | `None` | 字符串列表 |

```json
{"tool": "capture_multi", "args": {"cameras": ["main", "left_wrist", "right_wrist"]}}
```

### `get_camera`　读取曝光时标定

返回 `K,operator_T_camera,stamp,stamp_source,synchronized,group,shape,stale,name`。K 为 3×3 像素内参，外参为相机到操作臂基座 4×4，shape=[高,宽]。stale 表示运动前旧帧。外参为 null 时无法进行基座系测量。未同步的多路设备只能单独调用 capture。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| frame | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |

```json
{"tool": "get_camera", "args": {"frame": "$views.main"}}
```

### `get_rgb`　读取原帧 RGB

返回 `ImageID`。返回 uint8 H×W×3，RGB 通道顺序。不会重新拍摄，查看图片用 inspect_image。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| frame | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |

```json
{"tool": "get_rgb", "args": {"frame": "$views.main"}}
```

### `get_depth`　读取原始对齐深度

返回 `DepthID`。返回浮点 H×W，相机光轴深度 m，零表示缺失。需要补全时调用 depth。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| frame | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |

```json
{"tool": "get_depth", "args": {"frame": "$views.main"}}
```

### `to_world`　像素反投影至 operator_base

返回 `XYZ[m]`。[u,v] 是原图列、行。省略 z 时要求整像素且深度有效，显式 z 是正的光轴距离 m。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| frame | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |
| uv | Pixel | 必填 | 原图 [u,v]，单位像素，左上角为原点 |
| z | Number | `None` | 有限实数，不能为布尔值 |

```json
{"tool": "to_world", "args": {"frame": "$views.main", "uv": [320, 240]}}
```

### `to_pixel`　基座三维点投影到原图

返回 `Pixel`。xyz 为 operator_base 下米制坐标。相机后方点拒绝，结果可在视野外，索引前核对边界。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| frame | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |
| xyz | Vec3 | 必填 | 三个有限数值 |

```json
{"tool": "to_pixel", "args": {"frame": "$views.main", "xyz": "$point"}}
```

### `triangulate`　同步双视图三角测量

返回 `xyz,error_px`。左右帧同组且有基线，像素必须对应同一物理点。返回基座坐标 m 与最大重投影误差 px，退化或误差超限拒绝。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| left | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |
| right | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |
| uv_left | Pixel | 必填 | 原图 [u,v]，单位像素，左上角为原点 |
| uv_right | Pixel | 必填 | 原图 [u,v]，单位像素，左上角为原点 |

```json
{"tool": "triangulate", "args": {"left": "$views.left_wrist", "right": "$views.right_wrist", "uv_left": "$p", "uv_right": "$q"}}
```

### `cloud`　深度反投影为基座点云

返回 `CloudID`。自动用原帧 K 和 operator_T_camera 计算 N×3 XYZ 米制点云。默认原深度，可传同帧融合深度和布尔掩码。跳过 z≤0，空集应改视角。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| frame | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |
| mask | MaskID | `None` | H×W 布尔掩码 a_ 句柄，真值为选中像素 |
| depth | DepthID | `None` | 米制光轴深度浮点矩阵 H×W 的 a_ 句柄，零表示缺测 |

```json
{"tool": "cloud", "args": {"frame": "$views.main", "mask": "$seg.masks.0"}}
```

### `transform_points`　批量变换点云坐标系

返回 `CloudID`。points 是 CloudID 或 N×3 坐标，matrix 是目标系_T_源系 4×4 刚体变换或其 MatrixID。输出保持输入顺序。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| points | Points | 必填 | 非空 N×3 XYZ 或 CloudID |
| matrix | Transform | 必填 | 4×4 齐次刚体变换或 MatrixID，右手旋转，平移 m |

```json
{"tool": "transform_points", "args": {"points": "$pc", "matrix": "$T"}}
```

### `segment`　语义分割目标掩码

返回 `masks[],scores[],objects[]`。返回 MaskID 列表、置信度与面积，先核对实例。分割时必须给目标短语 target，阈值在 (0,1)。需要视觉服务。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| frame | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |
| target | Text | `''` | 字符串 |
| threshold | Number | `0.5` | 有限实数，不能为布尔值 |

```json
{"tool": "segment", "args": {"frame": "$views.main", "target": "RAM module"}}
```

### `depth`　补全融合深度

返回 `depth:DepthID`。忽略 target，返回米制深度句柄，缺失处不能当表面。分割时必须给目标短语 target，阈值在 (0,1)。需要视觉服务。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| frame | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |
| target | Text | `''` | 字符串 |
| threshold | Number | `0.5` | 有限实数，不能为布尔值 |

```json
{"tool": "depth", "args": {"frame": "$views.main"}}
```

### `locate`　联合分割和深度定位

返回 `masks[],scores[],objects[],depth`。复用同帧分割与融合深度。需要基座点云再调 cloud。分割时必须给目标短语 target，阈值在 (0,1)。需要视觉服务。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| frame | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |
| target | Text | `''` | 字符串 |
| threshold | Number | `0.5` | 有限实数，不能为布尔值 |

```json
{"tool": "locate", "args": {"frame": "$views.main", "target": "RAM module"}}
```

### `render_overlay`　绘制可视化叠图

返回 `ImageID`。复制原图后叠加同尺寸布尔掩码、矩形列表 [x1,y1,x2,y2] 和原图像素点列表。不会改变原图。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| image | ImageID | 必填 | uint8 RGB 图像 H×W×3 的 a_ 句柄 |
| mask | MaskID | `None` | H×W 布尔掩码 a_ 句柄，真值为选中像素 |
| boxes | Boxes | `()` | 原图 [左,上,右,下] 像素框列表 |
| points | Pixels | `()` | 原图 [u,v] 列表 |

```json
{"tool": "render_overlay", "args": {"image": "$rgb", "points": [[20, 30]]}}
```

### `inspect_image`　下一轮让 R 看图片

返回 `id,kind,shape,dtype`。需图像外发授权，每轮至多三张。输入原图或叠图 ID，缩略图坐标需还原到原图。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| image | ImageID | 必填 | uint8 RGB 图像 H×W×3 的 a_ 句柄 |

```json
{"tool": "inspect_image", "args": {"image": "$overlay"}}
```


## 视觉统计与空间几何

### `color_mask`　RGB 颜色阈值分割

返回 `MaskID`。按 RGB 通道闭区间筛选像素，范围 0..255，无匹配报空。不能代替材质或语义判断。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| image | ImageID | 必填 | uint8 RGB 图像 H×W×3 的 a_ 句柄 |
| lower | Vec3 | 必填 | 三个有限数值 |
| upper | Vec3 | 必填 | 三个有限数值 |

```json
{"tool": "color_mask", "args": {"image": "$rgb", "lower": [0, 80, 0], "upper": [90, 255, 90]}}
```

### `mask_stats`　掩码面积、质心与包围框

返回 `area_px,center_uv,box`。按所有真像素统计，box 为含端点的 [u最小,v最小,u最大,v最大]，质心可能落在空洞。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| mask | MaskID | 必填 | H×W 布尔掩码 a_ 句柄，真值为选中像素 |

```json
{"tool": "mask_stats", "args": {"mask": "$mask"}}
```

### `depth_stats`　统计有效深度

返回 `count,median_m,p05_m,p95_m`。可选同帧布尔掩码。忽略零深度，返回相机光轴深度分位数，非基座高度。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| depth | DepthID | 必填 | 米制光轴深度浮点矩阵 H×W 的 a_ 句柄，零表示缺测 |
| mask | MaskID | `None` | H×W 布尔掩码 a_ 句柄，真值为选中像素 |

```json
{"tool": "depth_stats", "args": {"depth": "$d", "mask": "$mask"}}
```

### `crop_cloud`　按 XYZ 区域裁剪点云

返回 `CloudID`。沿当前坐标轴取闭区间，lower 与 upper 是 XYZ 米值。空集需调整边界。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cloud | CloudID | 必填 | 非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标 |
| lower | Vec3 | 必填 | 三个有限数值 |
| upper | Vec3 | 必填 | 三个有限数值 |

```json
{"tool": "crop_cloud", "args": {"cloud": "$pc", "lower": "$lo", "upper": "$hi"}}
```

### `merge_clouds`　拼接多视角点云

返回 `CloudID`。输入 2 到 16 个已变换到同一坐标系的点云。仅堆叠，不做配准、去重或运动补偿。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| clouds | Clouds | 必填 | 2 到 16 个 CloudID，须同坐标系 |

```json
{"tool": "merge_clouds", "args": {"clouds": ["$left", "$right"]}}
```

### `filter_cloud`　抑制点云离群点

返回 `CloudID`。按距坐标中位点的半径剔除超过中位数加 sigma 倍稳健标准差的点。默认 3.5，适合紧凑单目标。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cloud | CloudID | 必填 | 非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标 |
| sigma | Number | `3.5` | 有限实数，不能为布尔值 |

```json
{"tool": "filter_cloud", "args": {"cloud": "$pc"}}
```

### `cloud_stats`　点云范围与高度分位数

返回 `count,center,lower,upper,span,p05,p50,p95`。全部向量按 XYZ 排列，center 为均值，span 为极差。p95.2 是 Z 高度 95 分位，单位 m。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cloud | CloudID | 必填 | 非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标 |

```json
{"tool": "cloud_stats", "args": {"cloud": "$pc"}}
```

### `cross_section`　提取点云截面

返回 `CloudID`。axis=0/1/2 对应 X/Y/Z。保留距中心坐标不超过厚度一半的点，单位 m。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cloud | CloudID | 必填 | 非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标 |
| axis | Int | 必填 | 整数，不能为布尔值 |
| center | Number | 必填 | 有限实数，不能为布尔值 |
| thickness | Number | 必填 | 有限实数，不能为布尔值 |

```json
{"tool": "cross_section", "args": {"cloud": "$pc", "axis": 2, "center": "$z", "thickness": 0.002}}
```

### `height_profile`　沿长度统计高度轮廓

返回 `bins[],range_m`。沿 X=0 或 Y=1 等宽分 2..128 段，各段返回中心 at_m、count、Z 高度 p50_m 和 p95_m，空段高度为 null。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cloud | CloudID | 必填 | 非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标 |
| axis | Int | `0` | 整数，不能为布尔值 |
| bins | Int | `12` | 整数，不能为布尔值 |

```json
{"tool": "height_profile", "args": {"cloud": "$pc", "axis": 0, "bins": 12}}
```

### `fit_plane`　最小二乘拟合平面

返回 `center,normal,offset,rms_m`。至少三个非共线点，方程 normal·xyz+offset=0。返回单位法向和正交残差，先裁出单个平面。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cloud | CloudID | 必填 | 非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标 |

```json
{"tool": "fit_plane", "args": {"cloud": "$pc"}}
```

### `fit_line`　估计直线与长轴方向

返回 `center,axis,rms_m`。至少两个不同点，主成分单位方向符号任意。rms_m 为点到轴线均方根距离。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cloud | CloudID | 必填 | 非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标 |

```json
{"tool": "fit_line", "args": {"cloud": "$pc"}}
```

### `estimate_obb`　主成分有向包围盒

返回 `center,axes,size_m`。至少三个非共线点。axes 各行是由主到次的单位轴，size_m 同序。对称物体朝向可能不稳定。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cloud | CloudID | 必填 | 非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标 |

```json
{"tool": "estimate_obb", "args": {"cloud": "$pc"}}
```

### `fit_circle`　拟合圆孔或圆柱截面

返回 `center,normal,radius_m,rms_m`。输入已提取的三维圆周边缘点，至少三个非共线点。投影到拟合平面再代数拟合，残差含离面误差。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cloud | CloudID | 必填 | 非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标 |

```json
{"tool": "fit_circle", "args": {"cloud": "$rim"}}
```

### `estimate_alignment`　估计三维对齐偏差

返回 `delta_m,distance_m,xy_m`。同一坐标系中目标减源点，返回三维距离及水平误差。只计算几何差，不发运动。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| source | Vec3 | 必填 | 三个有限数值 |
| target | Vec3 | 必填 | 三个有限数值 |

```json
{"tool": "estimate_alignment", "args": {"source": "$part.center", "target": "$slot.center"}}
```

### `estimate_clearance`　计算圆孔插销间隙

返回 `diametral_m,radial_m`。输入孔内径与销外径 m，径向间隙为直径差的一半，负值意味着干涉。未计入测量误差。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| outer_m | Number | 必填 | 有限实数，不能为布尔值 |
| inner_m | Number | 必填 | 有限实数，不能为布尔值 |

```json
{"tool": "estimate_clearance", "args": {"outer_m": "$hole_d", "inner_m": "$peg_d"}}
```


## 工位和装配测量

### `get_robot_state`　读取机械臂状态

返回 `q,dq,width,base_T_tcp,stamp`。arm 可取 operator 或 observer。省略返回两臂字典。关节 rad、rad/s，夹爪宽度及 TCP 平移 m。实机还可返回 `base_T_end`、`status`、`gripper` 和 `dq_source`，无法测得或缺少标定的字段为 null。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| arm | Arm | `None` | operator 操作臂或 observer 主动视觉臂 |

```json
{"tool": "get_robot_state", "args": {"arm": "operator"}}
```

### `get_joints`　读取关节角

返回 `JointVector`，单位 rad。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| arm | Arm | 必填 | operator 操作臂或 observer 主动视觉臂 |

```json
{"tool": "get_joints", "args": {"arm": "operator"}}
```

### 实机附加查询

以下三个工具均需传入 `arm`，取 `operator` 或 `observer`。

| 工具 | 返回值 | 含义 |
|---|---|---|
| `get_end_pose` | 4×4 `base_T_end` | 本臂基座下 CAN 末端位姿，平移 m，未叠加工具偏移 |
| `get_joint_velocities` | `dq,source,stamp` | 各关节 rad/s，`finite_difference` 表示差分估计 |
| `get_gripper_feedback` | `mode,width_m,angle_rad,torque_nm,enabled,fault_bits,stamp` | 模式、开度或角度、扭矩、使能与故障位。夹爪扭矩不代表轴向力 |

### `get_tcp`　读取本臂基座下 TCP 位姿

未标定时返回错误 `tcp_calibration_unavailable`。只需本臂末端时可使用 `get_end_pose`。

返回 `Transform`。查询当前设备反馈。跨臂比较位置须先变换到同一基座，夹爪开度不能证明抓取成功。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| arm | Arm | 必填 | operator 操作臂或 observer 主动视觉臂 |

```json
{"tool": "get_tcp", "args": {"arm": "operator"}}
```

### `get_gripper`　读取夹爪开度

返回 `Number[m]`。查询当前设备反馈。跨臂比较位置须先变换到同一基座，夹爪开度不能证明抓取成功。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| arm | Arm | 必填 | operator 操作臂或 observer 主动视觉臂 |

```json
{"tool": "get_gripper", "args": {"arm": "operator"}}
```

### `get_workcell`　查询双臂工位及权限

返回 `workcell`。包括 arms、cameras、mounts 和 motion_tools。实机腕部安装矩阵以 `wrist_mount_frame` 标明参考系。只提供设备标定，不提供工件真值。


```json
{"tool": "get_workcell", "args": {}}
```

### `get_transform`　查询当前坐标系变换

返回 `Transform`。返回 target_T_source，目标默认 operator_base。输入相机名或 operator/observer 的 _tcp、_base、实机 _end 名称。旧帧必须用 get_camera。未标定双基座时，B 臂末端需指定 target 为 observer_base。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| source | Text | 必填 | 字符串 |
| target | Text | `'operator_base'` | 字符串 |

```json
{"tool": "get_transform", "args": {"source": "left_wrist"}}
```

### `preview_motion`　仅预检轨迹与碰撞

返回 `status,samples,duration_s,stamp`。真机 blocked 时查看 blockers，duration_s 可为空。move_j 给六关节 rad，move_l 给本臂 4×4 TCP，grip 给开度 m。速度分别 rad/s 或 m/s。预检不考虑工件，不下发动作。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| action | Text | 必填 | 字符串 |
| arm | Arm | 必填 | operator 操作臂或 observer 主动视觉臂 |
| target | Any | 必填 | 由工具按上下文校验 |
| speed | Number | `None` | 有限实数，不能为布尔值 |

```json
{"tool": "preview_motion", "args": {"action": "move_l", "arm": "operator", "target": "$pose"}}
```

### `evaluate_view`　评估视角质量

返回 `valid_fraction,contrast,stale`。返回正深度占比、RGB 标准差及是否早于运动。不保证目标可见。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| frame | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |

```json
{"tool": "evaluate_view", "args": {"frame": "$views.main"}}
```

### `compare_views`　比较两帧质量

返回 `first,second,valid_fraction_change`。变化量为第二帧有效深度比例减第一帧，正值表示全图提高，仍需检查目标区域。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| first | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |
| second | FrameID | 必填 | 单次拍摄快照 f_，绑定原始图像、深度及曝光时标定 |

```json
{"tool": "compare_views", "args": {"first": "$views.main", "second": "$views.right_wrist"}}
```

### `capture_after_move`　按运动回执重拍

返回 `Views`。需已有成功运动回执和 capture_multi 权限。每路时间戳必须不早于回执，失败应检查回执或重新拍摄。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| cameras | Names | `None` | 字符串列表 |

```json
{"tool": "capture_after_move", "args": {}}
```

### `measure_assembly`　估计内存条或插销及插槽中心

返回 `pick_xy,fixture_xy,frame`。part 取 ram、peg、lpeg。需要同组新鲜双腕图，在轴对齐实验台测量 operator_base 的 XY 米值，未测高度与姿态。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| views | Views | 必填 | 同组相机名到 FrameID 的映射 |
| part | Text | 必填 | 字符串 |

```json
{"tool": "measure_assembly", "args": {"views": "$views", "part": "ram"}}
```

### `check_ram_edges`　检查内存条两端高度差

返回 `status,per_view_m,left_m,right_m,difference_mm`。fixture_xy 为插槽中心 m。至少两个新鲜同步视角可见两端才返回 measured_only 和高度，insufficient_views 需重拍。不能单凭平齐断言插入。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| views | Views | 必填 | 同组相机名到 FrameID 的映射 |
| fixture_xy | Vec2 | 必填 | 两个有限数值 |

```json
{"tool": "check_ram_edges", "args": {"views": "$views", "fixture_xy": "$measure.fixture_xy"}}
```


## 受控运动

实机仅在单独授权后开放 move_j、move_l、grip、stop_motion。PiPER 的 move_l 用关节小段近似 TCP 直线，速度参数表示允许上限。stop_motion 额外返回 confirmed、halt_requested 和 errors。未确认双臂停止时须立即现场检查。

### `move_j`　关节运动

返回 `status,actual,preflight,requires_observation`。q 为六关节目标 rad，速度 rad/s。需授权和显式步骤，E 重新预检。成功只表示收到回执，随后重新采集。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| arm | Arm | 必填 | operator 操作臂或 observer 主动视觉臂 |
| q | JointVector | 必填 | 长度与对应机械臂关节数一致 |
| speed | Number | `0.4` | 有限实数，不能为布尔值 |

```json
{"tool": "move_j", "args": {"arm": "observer", "q": "$joints"}}
```

### `move_l`　直线移动 TCP

返回 `status,actual,preflight,requires_observation`。目标是本臂基座下 4×4 刚体位姿，平移 m，速度 m/s。需授权和显式步骤，E 重新预检。成功只表示收到回执，随后重新采集。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| arm | Arm | 必填 | operator 操作臂或 observer 主动视觉臂 |
| base_T_tcp | Transform | 必填 | 4×4 齐次刚体变换或 MatrixID，右手旋转，平移 m |
| speed | Number | `0.03` | 有限实数，不能为布尔值 |

```json
{"tool": "move_l", "args": {"arm": "operator", "base_T_tcp": "$pose"}}
```

### `move_relative`　相对平移 TCP

返回 `status,actual,preflight,requires_observation`。本臂基座 XYZ 增量 m，速度 m/s。禁止重放。需授权和显式步骤，E 重新预检。成功只表示收到回执，随后重新采集。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| arm | Arm | 必填 | operator 操作臂或 observer 主动视觉臂 |
| delta_m | Vec3 | 必填 | 三个有限数值 |
| speed | Number | `0.03` | 有限实数，不能为布尔值 |

```json
{"tool": "move_relative", "args": {"arm": "operator", "delta_m": "$offset"}}
```

### `rotate_relative`　相对旋转 TCP

返回 `status,actual,preflight,requires_observation`。基座系旋转向量 rad，左乘当前姿态，速度传给直线规划器。需授权和显式步骤，E 重新预检。成功只表示收到回执，随后重新采集。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| arm | Arm | 必填 | operator 操作臂或 observer 主动视觉臂 |
| rotvec_rad | Vec3 | 必填 | 三个有限数值 |
| speed | Number | `0.03` | 有限实数，不能为布尔值 |

```json
{"tool": "rotate_relative", "args": {"arm": "observer", "rotvec_rad": "$rotation"}}
```

### `grip`　控制执行臂夹爪

返回 `status,actual,preflight,requires_observation`。仅 operator，width 是总开口 m，过小可能指尖互撞。需授权和显式步骤，E 重新预检。成功只表示收到回执，随后重新采集。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| arm | Arm | 必填 | operator 操作臂或 observer 主动视觉臂 |
| width | Number | 必填 | 有限实数，不能为布尔值 |

```json
{"tool": "grip", "args": {"arm": "operator", "width": "$gap"}}
```

### `adjust_view`　调整观察臂视角

返回 `status,actual,preflight,requires_observation`。只改变 observer 第一关节，增量 rad，速度 rad/s。需授权和显式步骤，E 重新预检。成功只表示收到回执，随后重新采集。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| delta_rad | Number | 必填 | 有限实数，不能为布尔值 |
| speed | Number | `0.3` | 有限实数，不能为布尔值 |

```json
{"tool": "adjust_view", "args": {"delta_rad": "$angle"}}
```

### `look_at`　观察臂对准目标

返回 `status,actual,preflight,requires_observation`。xyz 为 operator_base 下目标 m，保持相机位置调整光轴，速度 m/s。需授权和显式步骤，E 重新预检。成功只表示收到回执，随后重新采集。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| xyz | Vec3 | 必填 | 三个有限数值 |
| speed | Number | `0.03` | 有限实数，不能为布尔值 |

```json
{"tool": "look_at", "args": {"xyz": "$point"}}
```

### `stop_motion`　锁停机械臂

返回 `status,restart_required`。仅授权后显式调用。锁停后本会话不得恢复动作，需现场检查并重新启动。


```json
{"tool": "stop_motion", "args": {}}
```


## 会话、检索与复用

### `artifact_source`　追踪原始相机帧

返回 `kind,shape,dtype,frames,producer`。返回来源 FrameID 列表及相机名、时间戳、同步组和可用性。多帧融合禁止任意选一帧，已淘汰请重拍。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| ref | ArtifactID | 必填 | 会话内只读数组句柄 a_，不可跨会话引用 |

```json
{"tool": "artifact_source", "args": {"ref": "$pc"}}
```

### `create_skill`　组合多步技能与条件分支

返回 `name`。步骤可用 when={left,op,right} 比较标量。outputs 为名称到局部变量引用的映射，省略返回最后一步，跳过处返回 null。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| name | Text | 必填 | 字符串 |
| steps | Steps | 必填 | 有序工具步骤列表 |
| description | Text | `''` | 字符串 |
| params | Params | `None` | 形参名与类型的映射，兼容旧名称列表 |
| outputs | Object | `None` | JSON 对象 |

```json
{"tool": "create_skill", "args": {"name": "snapshot", "steps": [{"tool": "capture_multi", "as": "v"}], "outputs": {"views": "$v"}}}
```

### `create_tool`　创建隔离计算工具

返回 `name`。优先复用。params 用名称到类型映射，inputs 绑定 $args 或获准只读调用。compute(s,a) 返回声明的 scalar 或数组字典。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| name | Text | 必填 | 字符串 |
| code | Text | 必填 | 字符串 |
| outputs | Object | 必填 | JSON 对象 |
| inputs | Object | 必填 | JSON 对象 |
| params | Params | `None` | 形参名与类型的映射，兼容旧名称列表 |
| packages | Names | `None` | 字符串列表 |
| description | Text | `''` | 字符串 |

```json
{"tool": "create_tool", "args": {"name": "peak", "params": {"x": "CloudID"}, "inputs": {"p": "$args.x"}, "outputs": {"z": "scalar"}, "code": "def compute(s,a):\n    return {'z': np.max(a['p'][:,2])}"}}
```

### `describe_tool`　查询完整工具说明

返回 `contract`。返回参数类型、必填项、默认值、功能限制、输出及调用示例。只接受已授权名称。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| name | Text | 必填 | 字符串 |

```json
{"tool": "describe_tool", "args": {"name": "cloud"}}
```

### `publish_tool`　验证并持久化纯计算定义

返回 `name,version,tests`。每例给 args 和 expect，核对完整输出。可用 {sample:cloud,data:[[1,2,3]]} 表示合成数组。限无包、无外部状态的纯计算或纯技能。重启后在当前权限内重新验证，禁止固化图像和设备动作。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| name | Text | 必填 | 字符串 |
| cases | Cases | 必填 | 1 到 5 个含 args 与 expect 的独立样例 |

```json
{"tool": "publish_tool", "args": {"name": "double_value", "cases": [{"args": {"x": 2}, "expect": {"y": 4}}]}}
```

### `remember`　保存会话变量

返回 `value`。name 是合法标识符，value 是小型 JSON 或句柄。后续用 $名字 读取，不跨会话。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| name | Text | 必填 | 字符串 |
| value | Any | 必填 | 由工具按上下文校验 |

```json
{"tool": "remember", "args": {"name": "goal", "value": "$point"}}
```

### `save_artifact`　显式导出数据到本地

返回 `path`。只按用户要求保存。所有类型可选 npy，图像和掩码默认 png，点云可选 ply。同格式重复导出复用文件。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| ref | ArtifactID | 必填 | 会话内只读数组句柄 a_，不可跨会话引用 |
| fmt | Text | `None` | 字符串 |

```json
{"tool": "save_artifact", "args": {"ref": "$pc", "fmt": "ply"}}
```

### `search_tools`　按能力检索获准工具

返回 `matches[]`。中英文关键词或工具名，按相关度返回说明、参数与输出。默认 5 条，上限 16。不调用模型。

| 参数 | 类型 | 必填或默认值 | 输入说明 |
| --- | --- | --- | --- |
| query | Text | 必填 | 字符串 |
| limit | Int | `5` | 整数，不能为布尔值 |

```json
{"tool": "search_tools", "args": {"query": "点云 分位数 高度"}}
```
