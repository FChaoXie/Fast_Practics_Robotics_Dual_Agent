"""Geometric fitting, alignment and clearances."""
from ._base import tool


TOOLS = {
    "fit_plane": tool(
        "cloud:CloudID", "center,normal,offset,rms_m", "最小二乘拟合平面",
        "至少三个非共线点，方程 normal·xyz+offset=0。返回单位法向和正交残差，先裁出单个平面。",
        cloud="$pc",
    ),
    "fit_line": tool(
        "cloud:CloudID", "center,axis,rms_m", "估计直线与长轴方向",
        "至少两个不同点，主成分单位方向符号任意。rms_m 为点到轴线均方根距离。",
        cloud="$pc",
    ),
    "estimate_obb": tool(
        "cloud:CloudID", "center,axes,size_m", "主成分有向包围盒",
        "至少三个非共线点。axes 各行是由主到次的单位轴，size_m 同序。对称物体朝向可能不稳定。",
        cloud="$pc",
    ),
    "fit_circle": tool(
        "cloud:CloudID", "center,normal,radius_m,rms_m", "拟合圆孔或圆柱截面",
        "输入已提取的三维圆周边缘点，至少三个非共线点。投影到拟合平面再代数拟合，残差含离面误差。",
        cloud="$rim",
    ),
    "estimate_alignment": tool(
        "source:Vec3 target:Vec3", "delta_m,distance_m,xy_m", "估计三维对齐偏差",
        "同一坐标系中目标减源点，返回三维距离及水平误差。只计算几何差，不发运动。",
        source="$part.center", target="$slot.center",
    ),
    "estimate_clearance": tool(
        "outer_m:Number inner_m:Number", "diametral_m,radial_m", "计算圆孔插销间隙",
        "输入孔内径与销外径 m，径向间隙为直径差的一半，负值意味着干涉。未计入测量误差。",
        outer_m="$hole_d", inner_m="$peg_d",
    ),
}
