"""Shared parameter vocabulary for built-in and session-defined tools."""


def tool(fields, returns, purpose, notes, /, **example):
    return {
        "parameters": dict(field.split(":") for field in fields.split()),
        "returns": returns,
        "purpose": purpose,
        "notes": notes,
        "example": example,
    }


TYPE_HELP = {
    "FrameID": "单次拍摄快照 f_，绑定原始图像、深度及曝光时标定",
    "Views": "同组相机名到 FrameID 的映射",
    "ArtifactID": "会话内只读数组句柄 a_，不可跨会话引用",
    "ImageID": "uint8 RGB 图像 H×W×3 的 a_ 句柄",
    "DepthID": "米制光轴深度浮点矩阵 H×W 的 a_ 句柄，零表示缺测",
    "CloudID": "非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标",
    "MaskID": "H×W 布尔掩码 a_ 句柄，真值为选中像素",
    "MatrixID": "数值矩阵 a_ 句柄",
    "Transform": "4×4 齐次刚体变换或 MatrixID，右手旋转，平移 m",
    "Matrix": "非空二维数值数组或 MatrixID",
    "Matrix3": "3×3 有限数值矩阵或 MatrixID",
    "Clouds": "2 到 16 个 CloudID，须同坐标系",
    "Points": "非空 N×3 XYZ 或 CloudID",
    "Pixel": "原图 [u,v]，单位像素，左上角为原点",
    "Pixels": "原图 [u,v] 列表",
    "Boxes": "原图 [左,上,右,下] 像素框列表",
    "Vec2": "两个有限数值",
    "Vec3": "三个有限数值",
    "Vec6": "六个有限数值",
    "Arm": "operator 操作臂或 observer 主动视觉臂",
    "Int": "整数，不能为布尔值",
    "Number": "有限实数，不能为布尔值",
    "Text": "字符串",
    "Names": "字符串列表",
    "Any": "由工具按上下文校验",
    "Object": "JSON 对象",
    "Steps": "有序工具步骤列表",
    "Params": "形参名与类型的映射，兼容旧名称列表",
    "Cases": "1 到 5 个含 args 与 expect 的独立样例"
}
