"""Image segmentation, depth estimation and pixel statistics."""
from ._base import tool


def _visual(returns, purpose, notes, **example):
    return tool(
        "frame:FrameID target:Text threshold:Number", returns, purpose,
        notes + "分割时必须给目标短语 target，阈值在 (0,1)。需要视觉服务。",
        **example,
    )


TOOLS = {
    "segment": _visual(
        "masks[],scores[],objects[]", "语义分割目标掩码",
        "返回 MaskID 列表、置信度与面积，先核对实例。",
        frame="$views.main", target="RAM module",
    ),
    "depth": _visual(
        "depth:DepthID", "补全融合深度",
        "忽略 target，返回米制深度句柄，缺失处不能当表面。",
        frame="$views.main",
    ),
    "locate": _visual(
        "masks[],scores[],objects[],depth", "联合分割和深度定位",
        "复用同帧分割与融合深度。需要基座点云再调 cloud。",
        frame="$views.main", target="RAM module",
    ),
    "color_mask": tool(
        "image:ImageID lower:Vec3 upper:Vec3", "MaskID", "RGB 颜色阈值分割",
        "按 RGB 通道闭区间筛选像素，范围 0..255，无匹配报空。不能代替材质或语义判断。",
        image="$rgb", lower=[0, 80, 0], upper=[90, 255, 90],
    ),
    "mask_stats": tool(
        "mask:MaskID", "area_px,center_uv,box", "掩码面积、质心与包围框",
        "按所有真像素统计，box 为含端点的 [u最小,v最小,u最大,v最大]，质心可能落在空洞。",
        mask="$mask",
    ),
    "depth_stats": tool(
        "depth:DepthID mask:MaskID", "count,median_m,p05_m,p95_m", "统计有效深度",
        "可选同帧布尔掩码。忽略零深度，返回相机光轴深度分位数，非基座高度。",
        depth="$d", mask="$mask",
    ),
}
