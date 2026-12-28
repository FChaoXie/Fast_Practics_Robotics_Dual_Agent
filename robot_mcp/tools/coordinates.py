"""Pixel projection, triangulation and rigid transforms."""
from ._base import tool


TOOLS = {
    "to_world": tool(
        "frame:FrameID uv:Pixel z:Number", "XYZ[m]", "像素反投影至 operator_base",
        "[u,v] 是原图列、行。省略 z 时要求整像素且深度有效，显式 z 是正的光轴距离 m。",
        frame="$views.main", uv=[320, 240],
    ),
    "to_pixel": tool(
        "frame:FrameID xyz:Vec3", "Pixel", "基座三维点投影到原图",
        "xyz 为 operator_base 下米制坐标。相机后方点拒绝，结果可在视野外，索引前核对边界。",
        frame="$views.main", xyz="$point",
    ),
    "triangulate": tool(
        "left:FrameID right:FrameID uv_left:Pixel uv_right:Pixel", "xyz,error_px", "同步双视图三角测量",
        "左右帧同组且有基线，像素必须对应同一物理点。返回基座坐标 m 与最大重投影误差 px，退化或误差超限拒绝。",
        left="$views.left_wrist", right="$views.right_wrist", uv_left="$p", uv_right="$q",
    ),
    "transform_points": tool(
        "points:Points matrix:Transform", "CloudID", "批量变换点云坐标系",
        "points 是 CloudID 或 N×3 坐标，matrix 是目标系_T_源系 4×4 刚体变换或其 MatrixID。输出保持输入顺序。",
        points="$pc", matrix="$T",
    ),
}
