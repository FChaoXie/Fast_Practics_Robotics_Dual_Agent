"""Single source for run-time argument types, discovery and the Chinese reference."""
SPECS = {}
TYPE_HELP = {
    "FrameID":"单次拍摄快照 f_，绑定原始图像、深度及曝光时标定",
    "Views":"同组相机名到 FrameID 的映射",
    "ArtifactID":"会话内只读数组句柄 a_，不可跨会话引用",
    "ImageID":"uint8 RGB 图像 H×W×3 的 a_ 句柄",
    "DepthID":"米制光轴深度浮点矩阵 H×W 的 a_ 句柄，零表示缺测",
    "CloudID":"非空 N×3 点云 a_ 句柄，默认 operator_base 米制坐标",
    "MaskID":"H×W 布尔掩码 a_ 句柄，真值为选中像素",
    "MatrixID":"数值矩阵 a_ 句柄",
    "Transform":"4×4 齐次刚体变换或 MatrixID，右手旋转，平移 m",
    "Matrix":"非空二维数值数组或 MatrixID",
    "Matrix3":"3×3 有限数值矩阵或 MatrixID",
    "Clouds":"2 到 16 个 CloudID，须同坐标系",
    "Points":"非空 N×3 XYZ 或 CloudID",
    "Pixel":"原图 [u,v]，单位像素，左上角为原点",
    "Pixels":"原图 [u,v] 列表",
    "Boxes":"原图 [左,上,右,下] 像素框列表",
    "Vec2":"两个有限数值", "Vec3":"三个有限数值", "Vec6":"六个有限数值",
    "Arm":"operator 操作臂或 observer 主动视觉臂",
    "JointVector":"关节角数组，长度由工位中对应臂的 dof 指定，单位 rad",
    "Int":"整数，不能为布尔值", "Number":"有限实数，不能为布尔值",
    "Text":"字符串", "Names":"字符串列表", "Any":"由工具按上下文校验",
    "Object":"JSON 对象", "Steps":"有序工具步骤列表",
    "Params":"形参名与类型的映射，兼容旧名称列表",
    "Cases":"1 到 5 个含 args 与 expect 的独立样例"
}


def spec(name, fields, result, purpose, notes, /, **example):
    types = dict(pair.split(":") for pair in fields.split())
    SPECS[name] = dict(parameters=types, returns=result, purpose=purpose, notes=notes,
                       example=dict(tool=name, args=example))


F = "$views.main"
spec("capture","camera:Text","FrameID","新拍一路 RGB-D",
     "camera 取自工位相机名。返回 f_ 帧句柄，包含同次拍摄的彩色、对齐深度与标定。不要用于跨次同步。", camera="main")
spec("capture_multi","cameras:Names","Views","同步拍摄多路 RGB-D",
     "省略 cameras 选择全部。未同步的相机只能单路采集。超出 max_skew_ms 拒绝。返回相机名到 FrameID 的映射。",
     cameras=["main","left_wrist","right_wrist"])
spec("capture_after_move","cameras:Names","Views","按运动回执重拍",
     "需已有成功运动回执和 capture_multi 权限。每路时间戳必须不早于回执，失败应检查回执或重新拍摄。")
spec("get_camera","frame:FrameID","K,operator_T_camera,stamp,stamp_source,synchronized,group,shape,stale,name","读取帧标定与时间来源",
     "K 为 3×3 像素内参，外参为相机到操作臂基座 4×4，null 时仅有相机系数据。stale 表示运动前旧帧。",frame=F)
spec("get_rgb","frame:FrameID","ImageID","读取原帧 RGB",
     "返回 uint8 H×W×3，RGB 通道顺序。不会重新拍摄，查看图片用 inspect_image。",frame=F)
spec("get_depth","frame:FrameID","DepthID","读取原始对齐深度",
     "返回浮点 H×W，相机光轴深度 m，零表示缺失。需要补全时调用 depth。",frame=F)
spec("to_world","frame:FrameID uv:Pixel z:Number","XYZ[m]","像素反投影至 operator_base",
     "[u,v] 是原图列、行。省略 z 时要求整像素且深度有效，显式 z 是正的光轴距离 m。",frame=F,uv=[320,240])
spec("to_pixel","frame:FrameID xyz:Vec3","Pixel","基座三维点投影到原图",
     "xyz 为 operator_base 下米制坐标。相机后方点拒绝，结果可在视野外，索引前核对边界。",frame=F,xyz="$point")
spec("triangulate","left:FrameID right:FrameID uv_left:Pixel uv_right:Pixel","xyz,error_px","同步双视图三角测量",
     "左右帧同组且有基线，像素必须对应同一物理点。返回基座坐标 m 与最大重投影误差 px，退化或误差超限拒绝。",
     left="$views.left_wrist",right="$views.right_wrist",uv_left="$p",uv_right="$q")
spec("cloud","frame:FrameID mask:MaskID depth:DepthID","CloudID","深度反投影为基座点云",
     "自动用原帧 K 和 operator_T_camera 计算 N×3 XYZ 米制点云。默认原深度，可传同帧融合深度和布尔掩码。跳过 z≤0，空集应改视角。",frame=F,mask="$seg.masks.0")
spec("transform_points","points:Points matrix:Transform","CloudID","批量变换点云坐标系",
     "points 是 CloudID 或 N×3 坐标，matrix 是目标系_T_源系 4×4 刚体变换或其 MatrixID。输出保持输入顺序。",points="$pc",matrix="$T")
for name, result, purpose, note in [
    ("segment","masks[],scores[],objects[]","语义分割目标掩码","返回 MaskID 列表、置信度与面积，先核对实例。"),
    ("depth","depth:DepthID","补全融合深度","忽略 target，返回米制深度句柄，缺失处不能当表面。"),
    ("locate","masks[],scores[],objects[],depth","联合分割和深度定位","复用同帧分割与融合深度。需要基座点云再调 cloud。")]:
    spec(name,"frame:FrameID target:Text threshold:Number",result,purpose,
         note+"分割时必须给目标短语 target，阈值在 (0,1)。需要视觉服务。",frame=F,**({} if name=="depth" else {"target":"object"}))
spec("render_overlay","image:ImageID mask:MaskID boxes:Boxes points:Pixels","ImageID","绘制可视化叠图",
     "复制原图后叠加同尺寸布尔掩码、矩形列表 [x1,y1,x2,y2] 和原图像素点列表。不会改变原图。",image="$rgb",points=[[20,30]])
spec("inspect_image","image:ImageID","id,kind,shape,dtype","下一轮让 R 看图片",
     "需图像外发授权，每轮至多三张。输入原图或叠图 ID，缩略图坐标需还原到原图。",image="$overlay")
spec("save_artifact","ref:ArtifactID fmt:Text","path","显式导出数据到本地",
     "只按用户要求保存。所有类型可选 npy，图像和掩码默认 png，点云可选 ply。同格式重复导出复用文件。",ref="$pc",fmt="ply")
spec("artifact_source","ref:ArtifactID","kind,shape,dtype,frames,producer","追踪原始相机帧",
     "返回来源 FrameID 列表及相机名、时间戳、同步组和可用性。多帧融合禁止任意选一帧，已淘汰请重拍。",ref="$pc")
spec("remember","name:Text value:Any","value","保存会话变量",
     "name 是合法标识符，value 是小型 JSON 或句柄。后续用 $名字 读取，不跨会话。",name="goal",value="$point")
spec("get_workcell","","workcell","查询双臂工位及权限",
     "返回 arms、cameras、mounts 和 motion_tools。设备能力与标定以实际返回为准，null 表示不可用。")
spec("get_robot_state","arm:Arm","q,dq,width,base_T_tcp,stamp","读取机械臂状态",
     "省略 arm 返回各臂字典。关节 rad、rad/s，宽度及平移 m。实机可含 base_T_end、status、gripper、dq_source。缺测为 null。",arm="operator")
spec("get_end_pose","arm:Arm","Transform","读取本臂基座下的末端位姿",
     "返回 base_T_end，平移 m。末端坐标系与夹持工具 TCP 需通过标定关联。",arm="operator")
spec("get_joint_velocities","arm:Arm","dq,source,stamp","读取关节速度与来源",
     "单位 rad/s，finite_difference 为根据带时间戳的关节角估计。",arm="operator")
spec("get_gripper_feedback","arm:Arm","width_m,torque_nm,angle_rad,mode,enabled,fault_bits,stamp","读取夹爪反馈",
     "开度 m、扭矩 N·m、角度 rad。缺测或开度模式不适用时对应值为 null。夹爪扭矩不能表示轴向插入力。",arm="operator")
for name, result, purpose in [("get_joints","JointVector","读取关节角"),("get_tcp","Transform","读取本臂基座下 TCP 位姿"),("get_gripper","Number[m]","读取夹爪开度")]:
    spec(name,"arm:Arm",result,purpose,"查询当前设备反馈。跨臂比较位置须先变换到同一基座，夹爪开度不能证明抓取成功。",arm="operator")
spec("get_transform","source:Text target:Text","Transform","查询当前坐标系变换",
     "返回 target_T_source，目标默认 operator_base。输入相机名或臂的 _tcp、_base、实机 _end 名称。旧帧必须用 get_camera。",source="left_wrist")
spec("evaluate_view","frame:FrameID","valid_fraction,contrast,stale","评估视角质量",
     "返回正深度占比、RGB 标准差及是否早于运动。不保证目标可见。",frame=F)
spec("compare_views","first:FrameID second:FrameID","first,second,valid_fraction_change","比较两帧质量",
     "变化量为第二帧有效深度比例减第一帧，正值表示全图提高，仍需检查目标区域。",first=F,second="$views.right_wrist")
spec("measure_assembly","views:Views part:Text","pick_xy,fixture_xy,frame","估计内存条或插销及插槽中心",
     "part 取 ram、peg、lpeg。需要同组新鲜双腕图，在轴对齐实验台测量 operator_base 的 XY 米值，未测高度与姿态。",views="$views",part="ram")
spec("check_ram_edges","views:Views fixture_xy:Vec2","status,per_view_m,left_m,right_m,difference_mm","检查内存条两端高度差",
     "fixture_xy 为插槽中心 m。至少两个新鲜同步视角可见两端才返回 measured_only 和高度，insufficient_views 需重拍。不能单凭平齐断言插入。",views="$views",fixture_xy="$measure.fixture_xy")
spec("preview_motion","action:Text arm:Arm target:Any speed:Number","status,samples,duration_s,stamp","仅预检轨迹与碰撞",
     "move_j 给关节数组 rad，move_l 给本臂 4×4 TCP，grip 给开度 m。速度分别 rad/s 或 m/s。预检不考虑工件，不下发动作。实机 blocked 时查看 blockers。",action="move_l",arm="operator",target="$pose")
for name,fields,purpose,note,args in [
    ("move_j","arm:Arm q:JointVector speed:Number","关节运动","q 为各关节目标 rad，速度 rad/s。",dict(arm="observer",q="$joints")),
    ("move_l","arm:Arm base_T_tcp:Transform speed:Number","直线移动 TCP","目标是本臂基座下 4×4 刚体位姿，平移 m，速度 m/s。",dict(arm="operator",base_T_tcp="$pose")),
    ("move_relative","arm:Arm delta_m:Vec3 speed:Number","相对平移 TCP","本臂基座 XYZ 增量 m，速度 m/s。禁止重放。",dict(arm="operator",delta_m="$offset")),
    ("rotate_relative","arm:Arm rotvec_rad:Vec3 speed:Number","相对旋转 TCP","基座系旋转向量 rad，左乘当前姿态，速度传给直线规划器。",dict(arm="observer",rotvec_rad="$rotation")),
    ("grip","arm:Arm width:Number","控制执行臂夹爪","仅 operator，width 是总开口 m，过小可能指尖互撞。",dict(arm="operator",width="$gap")),
    ("adjust_view","delta_rad:Number speed:Number","调整观察臂视角","只改变 observer 第一关节，增量 rad，速度 rad/s。",dict(delta_rad="$angle")),
    ("look_at","xyz:Vec3 speed:Number","观察臂对准目标","xyz 为 operator_base 下目标 m，保持相机位置调整光轴，速度 m/s。",dict(xyz="$point"))]:
    spec(name,fields,"status,actual,preflight,requires_observation",purpose,
         note+"需授权和显式步骤，E 重新预检。成功只表示收到回执，随后重新采集。",**args)
spec("stop_motion","","status,restart_required","锁停机械臂","仅授权后显式调用。锁停后本会话不得恢复动作，需现场检查并重新启动。实机 confirmed 为假时未确认双臂停止。")
spec("search_tools","query:Text limit:Int","matches[]","按能力检索获准工具",
     "中英文关键词或工具名，按相关度返回说明、参数与输出。默认 5 条，上限 16。不调用模型。",query="点云 分位数 高度")
spec("describe_tool","name:Text","contract","查询完整工具说明",
     "返回参数类型、必填项、默认值、功能限制、输出及调用示例。只接受已授权名称。",name="cloud")
spec("create_tool","name:Text code:Text outputs:Object inputs:Object params:Params packages:Names description:Text","name","创建隔离计算工具",
     "优先复用。params 用名称到类型映射，inputs 绑定 $args 或获准只读调用。compute(s,a) 返回声明的 scalar 或数组字典。",name="peak",params={"x":"CloudID"},inputs={"p":"$args.x"},outputs={"z":"scalar"},code="def compute(s,a):\n    return {'z': np.max(a['p'][:,2])}")
spec("create_skill","name:Text steps:Steps description:Text params:Params outputs:Object","name","组合多步技能与条件分支",
     "步骤可用 when={left,op,right} 比较标量。outputs 为名称到局部变量引用的映射，省略返回最后一步，跳过处返回 null。",name="snapshot",steps=[dict(tool="capture_multi", **{"as":"v"})],outputs={"views":"$v"})
spec("publish_tool","name:Text cases:Cases","name,version,tests","验证并持久化纯计算定义",
     "每例给 args 和 expect，核对完整输出。可用 {sample:cloud,data:[[1,2,3]]} 表示合成数组。限无包、无外部状态的纯计算或纯技能。重启后在当前权限内重新验证，禁止固化图像和设备动作。",name="double_value",cases=[dict(args={"x":2},expect={"y":4})])
