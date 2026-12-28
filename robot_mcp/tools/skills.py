"""Tool discovery, creation, publication and batch execution."""
from ._base import tool


TOOLS = {
    "search_tools": tool(
        "query:Text limit:Int", "matches[]", "按能力检索获准工具",
        "中英文关键词或工具名，按相关度返回说明、参数与输出。默认 5 条，上限 16。不调用模型。",
        query="点云 分位数 高度",
    ),
    "describe_tool": tool(
        "name:Text", "contract", "查询完整工具说明",
        "返回参数类型、必填项、默认值、功能限制、输出及调用示例。只接受已授权名称。",
        name="cloud",
    ),
    "create_tool": tool(
        "name:Text code:Text outputs:Object inputs:Object params:Params packages:Names description:Text",
        "name", "创建隔离计算工具",
        "优先复用。params 用名称到类型映射，inputs 绑定 $args 或获准只读调用。compute(s,a) 返回声明的 scalar 或数组字典。",
        name="peak",
        params={"x": "CloudID"},
        inputs={"p": "$args.x"},
        outputs={"z": "scalar"},
        code="def compute(s,a):\n    return {'z': np.max(a['p'][:,2])}",
    ),
    "create_skill": tool(
        "name:Text steps:Steps description:Text params:Params outputs:Object", "name", "组合多步技能与条件分支",
        "步骤可用 when={left,op,right} 比较标量。outputs 为名称到局部变量引用的映射，省略返回最后一步，跳过处返回 null。",
        name="snapshot", steps=[{"tool": "capture_multi", "as": "v"}], outputs={"views": "$v"},
    ),
    "publish_tool": tool(
        "name:Text cases:Cases", "name,version,tests", "验证并持久化纯计算定义",
        "每例给 args 和 expect，核对完整输出。可用 {sample:cloud,data:[[1,2,3]]} 表示合成数组。限无包、无外部状态的纯计算或纯技能。重启后在当前权限内重新验证，禁止固化图像和设备动作。",
        name="double_value", cases=[{"args": {"x": 2}, "expect": {"y": 4}}],
    ),
    "execute_steps": tool(
        "steps:Steps", "last", "按顺序执行显式步骤",
        "as 使用小写标识符，后续参数引用 $变量。返回末步结果，失败中止，已完成动作不回滚。",
        steps=[{"tool": "get_workcell"}],
    ),
}
