"""Overlay images, provenance, exports and session variables."""
from ._base import tool


TOOLS = {
    "render_overlay": tool(
        "image:ImageID mask:MaskID boxes:Boxes points:Pixels", "ImageID", "绘制可视化叠图",
        "复制原图后叠加同尺寸布尔掩码、矩形列表 [x1,y1,x2,y2] 和原图像素点列表。不会改变原图。",
        image="$rgb", points=[[20, 30]],
    ),
    "save_artifact": tool(
        "ref:ArtifactID fmt:Text", "path", "显式导出数据到本地",
        "只按用户要求保存。所有类型可选 npy，图像和掩码默认 png，点云可选 ply。同格式重复导出复用文件。",
        ref="$pc", fmt="ply",
    ),
    "artifact_source": tool(
        "ref:ArtifactID", "kind,shape,dtype,frames,producer", "追踪原始相机帧",
        "返回来源 FrameID 列表及相机名、时间戳、同步组和可用性。多帧融合禁止任意选一帧，已淘汰请重拍。",
        ref="$pc",
    ),
    "remember": tool(
        "name:Text value:Any", "value", "保存会话变量",
        "name 是合法标识符，value 是小型 JSON 或句柄。后续用 $名字 读取，不跨会话。",
        name="goal", value="$point",
    ),
}

# The embedded planner requests a separate image turn. MCP returns images directly.
INTERNAL = {
    "inspect_image": tool(
        "image:ImageID", "id,kind,shape,dtype", "下一轮让 R 看图片",
        "需图像外发授权，每轮至多三张。输入原图或叠图 ID，缩略图坐标需还原到原图。",
        image="$overlay",
    ),
}
