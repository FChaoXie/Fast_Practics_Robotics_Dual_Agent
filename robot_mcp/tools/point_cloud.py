"""Point cloud reconstruction, regions and profiles."""
from ._base import tool


TOOLS = {
    "cloud": tool(
        "frame:FrameID mask:MaskID depth:DepthID", "CloudID", "深度反投影为基座点云",
        "自动用原帧 K 和 operator_T_camera 计算 N×3 XYZ 米制点云。默认原深度，可传同帧融合深度和布尔掩码。跳过 z≤0，空集应改视角。",
        frame="$views.main", mask="$seg.masks.0",
    ),
    "region": tool(
        "frame:FrameID lo:Vec3 hi:Vec3", "stats,roi:CloudID", "测量指定三维区域的点云",
        "用原帧深度在执行臂基座系中按 XYZ 闭区间 [lo, hi] 裁剪，单位 m。返回 cloud_stats 统计和裁剪后的点云引用，空区域报错。",
        frame="$views.main", lo=[0.24, -0.06, 0.01], hi=[0.4, -0.04, 0.04],
    ),
    "crop_cloud": tool(
        "cloud:CloudID lower:Vec3 upper:Vec3", "CloudID", "按 XYZ 区域裁剪点云",
        "沿当前坐标轴取闭区间，lower 与 upper 是 XYZ 米值。空集需调整边界。",
        cloud="$pc", lower="$lo", upper="$hi",
    ),
    "merge_clouds": tool(
        "clouds:Clouds", "CloudID", "拼接多视角点云",
        "输入 2 到 16 个已变换到同一坐标系的点云。仅堆叠，不做配准、去重或运动补偿。",
        clouds=["$left", "$right"],
    ),
    "filter_cloud": tool(
        "cloud:CloudID sigma:Number", "CloudID", "抑制点云离群点",
        "按距坐标中位点的半径剔除超过中位数加 sigma 倍稳健标准差的点。默认 3.5，适合紧凑单目标。",
        cloud="$pc",
    ),
    "cloud_stats": tool(
        "cloud:CloudID", "count,center,lower,upper,span,p05,p50,p95", "点云范围与高度分位数",
        "全部向量按 XYZ 排列，center 为均值，span 为极差。p95.2 是 Z 高度 95 分位，单位 m。",
        cloud="$pc",
    ),
    "cross_section": tool(
        "cloud:CloudID axis:Int center:Number thickness:Number", "CloudID", "提取点云截面",
        "axis=0/1/2 对应 X/Y/Z。保留距中心坐标不超过厚度一半的点，单位 m。",
        cloud="$pc", axis=2, center="$z", thickness=0.002,
    ),
    "height_profile": tool(
        "cloud:CloudID axis:Int bins:Int", "bins[],range_m", "沿长度统计高度轮廓",
        "沿 X=0 或 Y=1 等宽分 2..128 段，各段返回中心 at_m、count、Z 高度 p50_m 和 p95_m，空段高度为 null。",
        cloud="$pc", axis=0, bins=12,
    ),
}
