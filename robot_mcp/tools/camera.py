"""RGB-D capture, calibration and view quality."""
from ._base import tool


CAPTURE = {
    "capture": tool(
        "camera:Text", "FrameID", "新拍一路 RGB-D",
        "camera 取自工位相机名。返回 f_ 帧句柄，包含同次拍摄的彩色、对齐深度与标定。不要用于跨次同步。",
        camera="main",
    ),
    "capture_multi": tool(
        "cameras:Names", "Views", "同步拍摄多路 RGB-D",
        "省略 cameras 选择全部。相机名不可重复，超出 max_skew_ms 拒绝。返回相机名到 FrameID 的映射。",
        cameras=["main", "left_wrist", "right_wrist"],
    ),
    "get_camera": tool(
        "frame:FrameID", "K,operator_T_camera,stamp,group,shape,stale,name", "读取曝光时标定",
        "K 为 3×3 像素内参，外参为相机到操作臂基座 4×4，shape=[高,宽]。stale 表示运动前旧帧。",
        frame="$views.main",
    ),
    "get_rgb": tool(
        "frame:FrameID", "ImageID", "读取原帧 RGB",
        "返回 uint8 H×W×3，RGB 通道顺序。不会重新拍摄，查看图片用 inspect_image。",
        frame="$views.main",
    ),
    "get_depth": tool(
        "frame:FrameID", "DepthID", "读取原始对齐深度",
        "返回浮点 H×W，相机光轴深度 m，零表示缺失。需要补全时调用 depth。",
        frame="$views.main",
    ),
}

VIEW_TOOLS = {
    "evaluate_view": tool(
        "frame:FrameID", "valid_fraction,contrast,stale", "评估视角质量",
        "返回正深度占比、RGB 标准差及是否早于运动。不保证目标可见。",
        frame="$views.main",
    ),
    "compare_views": tool(
        "first:FrameID second:FrameID", "first,second,valid_fraction_change", "比较两帧质量",
        "变化量为第二帧有效深度比例减第一帧，正值表示全图提高，仍需检查目标区域。",
        first="$views.main", second="$views.right_wrist",
    ),
    "capture_after_move": tool(
        "cameras:Names", "Views", "按运动回执重拍",
        "需已有成功运动回执和 capture_multi 权限。每路时间戳必须不早于回执，失败应检查回执或重新拍摄。",
    ),
}

TOOLS = {**CAPTURE, **VIEW_TOOLS}
