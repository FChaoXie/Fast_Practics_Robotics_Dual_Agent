"""Fixture-specific measurements omitted in generic mode."""
from ._base import tool


TOOLS = {
    "measure_assembly": tool(
        "views:Views part:Text", "pick_xy,fixture_xy,frame", "估计内存条或插销及插槽中心",
        "part 取 ram、peg、lpeg。需要同组新鲜双腕图，在轴对齐实验台测量 operator_base 的 XY 米值，未测高度与姿态。",
        views="$views", part="ram",
    ),
    "check_ram_edges": tool(
        "views:Views fixture_xy:Vec2", "status,per_view_m,left_m,right_m,difference_mm", "检查内存条两端高度差",
        "fixture_xy 为插槽中心 m。至少两个新鲜同步视角可见两端才返回 measured_only 和高度，insufficient_views 需重拍。不能单凭平齐断言插入。",
        views="$views", fixture_xy="$measure.fixture_xy",
    ),
}
