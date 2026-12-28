"""Robot state, coordinate frames and motion previews."""
from ._base import tool


_FEEDBACK = "查询当前设备反馈。跨臂比较位置须先变换到同一基座，夹爪开度不能证明抓取成功。"

TOOLS = {
    "get_robot_state": tool(
        "arm:Arm", "q,dq,width,base_T_tcp,stamp", "读取机械臂状态",
        "arm 可取 operator 或 observer。省略返回两臂字典。关节 rad、rad/s，夹爪宽度及 TCP 平移 m。",
        arm="operator",
    ),
    "get_joints": tool("arm:Arm", "Vec6[rad]", "读取关节角", _FEEDBACK, arm="operator"),
    "get_tcp": tool("arm:Arm", "Transform", "读取本臂基座下 TCP 位姿", _FEEDBACK, arm="operator"),
    "get_gripper": tool("arm:Arm", "Number[m]", "读取夹爪开度", _FEEDBACK, arm="operator"),
    "get_workcell": tool(
        "", "workcell", "查询双臂工位及权限",
        "返回 arms、cameras、mounts、joint_limits、速度上限和 motion_tools。只提供设备标定，不提供工件真值。",
    ),
    "get_transform": tool(
        "source:Text target:Text", "Transform", "查询当前坐标系变换",
        "返回 target_T_source，目标默认 operator_base。输入相机名或 operator/observer 的 _tcp、_base 名称。旧帧必须用 get_camera。",
        source="left_wrist",
    ),
    "preview_motion": tool(
        "action:Text arm:Arm target:Any speed:Number", "status,samples,duration_s,stamp", "仅预检轨迹与碰撞",
        "move_j 给六关节 rad，move_l 给本臂 4×4 TCP，grip 给开度 m。速度分别 rad/s 或 m/s。预检不考虑工件，不下发动作。",
        action="move_l", arm="operator", target="$pose",
    ),
}
