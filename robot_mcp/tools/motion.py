"""Guarded arm, gripper and active camera motion."""
from ._base import tool


def _move(fields, purpose, notes, **example):
    return tool(
        fields, "status,actual,preflight,requires_observation", purpose,
        notes + "需授权和显式步骤，E 重新预检。成功只表示收到回执，随后重新采集。",
        **example,
    )


TOOLS = {
    "move_j": _move(
        "arm:Arm q:Vec6 speed:Number", "关节运动",
        "q 为六关节目标 rad，速度 rad/s。",
        arm="observer", q="$joints",
    ),
    "move_l": _move(
        "arm:Arm base_T_tcp:Transform speed:Number", "直线移动 TCP",
        "目标是本臂基座下 4×4 刚体位姿，平移 m，速度 m/s。",
        arm="operator", base_T_tcp="$pose",
    ),
    "move_relative": _move(
        "arm:Arm delta_m:Vec3 speed:Number", "相对平移 TCP",
        "本臂基座 XYZ 增量 m，速度 m/s。禁止重放。",
        arm="operator", delta_m="$offset",
    ),
    "rotate_relative": _move(
        "arm:Arm rotvec_rad:Vec3 speed:Number", "相对旋转 TCP",
        "基座系旋转向量 rad，左乘当前姿态，速度传给直线规划器。",
        arm="observer", rotvec_rad="$rotation",
    ),
    "grip": _move(
        "arm:Arm width:Number", "控制执行臂夹爪",
        "仅 operator，width 是总开口 m，过小可能指尖互撞。",
        arm="operator", width="$gap",
    ),
    "adjust_view": _move(
        "delta_rad:Number speed:Number", "调整观察臂视角",
        "只改变 observer 第一关节，增量 rad，速度 rad/s。",
        delta_rad="$angle",
    ),
    "look_at": _move(
        "xyz:Vec3 speed:Number", "观察臂对准目标",
        "xyz 为 operator_base 下目标 m，保持相机位置调整光轴，速度 m/s。",
        xyz="$point",
    ),
    "stop_motion": tool(
        "", "status,restart_required", "锁停机械臂",
        "仅授权后显式调用。锁停后本会话不得恢复动作，需现场检查并重新启动。",
    ),
}
