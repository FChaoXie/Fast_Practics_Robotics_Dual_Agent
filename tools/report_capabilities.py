"""Generate the reference from actual registrations without instantiating drivers."""
from harness import build_catalog, read_cell
from harness.cell import ROOT, Inventory


def render():
    catalog = build_catalog()
    names = ["sim", "replay", "mujoco", "mujoco_dual", "piper_left", "piper"]
    inventory = [Inventory(*read_cell(name)) for name in names]
    rows = [
        "# 工具与技能目录", "",
        "在项目根目录执行 `./run.sh python -B -m tools.report_capabilities` 更新本表。",
        "“有”仅表示静态依赖匹配。“缺”表示静态配置不足，或能力需要运行时后端确认。按作用比较工位见[效果说明](effects.md)。",
        "此表不连接任何设备，也无法推断固件支持情况、现场效果或某次任务的验收结论。纯计算工具的输入由调用方提供。",
        "", "| 名称 | 效果 | 写设备 | " + " | ".join(names) + " |",
        "|---|---|---|" + "---|" * len(names),
    ]
    for spec in catalog.search():
        info = [catalog.resolve(spec.name, inv) for inv in inventory]
        fields = [f"`{spec.name}`", spec.effect, "是" if info[0]["writes"] else "否"]
        fields += ["有" if item["bound"] else "缺" for item in info]
        rows.append("| " + " | ".join(fields) + " |")
    rows.extend(["", "## 输入签名", ""])
    for spec in catalog.search():
        rows.extend([f"### `{spec.name}{spec.signature}`", "", spec.description, ""])
    return "\n".join(rows)


if __name__ == "__main__":
    (ROOT / "docs" / "tools.md").write_text(render(), encoding="utf-8")
