"""Generate the reference from actual registrations without instantiating drivers."""
from harness import build_catalog, read_cell
from harness.cell import ROOT, Inventory
from harness.tool_contracts import CATEGORIES, CATEGORY


def render():
    catalog = build_catalog()
    names = ["sim", "replay", "mujoco", "mujoco_dual", "piper_left", "piper"]
    inventory = {name: Inventory(*read_cell(name)) for name in names}
    if set(catalog.specs) != set(CATEGORY):
        raise ValueError(f"Unclassified or missing built-in tools: {set(catalog.specs) ^ set(CATEGORY)}")
    entries = {key: {name: catalog.resolve(key, inv) for name, inv in inventory.items()}
               for key in CATEGORY}
    rows = [
        "# 工具与技能目录", "",
        f"内置 {len(entries)} 个调用名称，按 {len(CATEGORIES)} 个功能类别组织。类别用于检索，所有任务都可跨类组合工具。",
        "在项目根目录执行 `./run.sh python -B -m tools.report_capabilities` 可从注册表重新生成本文档。",
        "下表仅解析配置，不打开驱动。✓ 表示满足静态依赖，缺项显示缺少的资源。静态绑定无法确认设备在线、算法精度或任务完成。",
        "副作用列包含依赖项可能产生的影响。device 表示可能写设备，file_optional 包括按选项保存的关键帧，image_queue 表示图片入队，上传还要满足任务策略。",
        "vision_service 表示可能使用视觉服务。registry、memory、file、network、subprocess 分别表示注册表变更、任务变量、文件、网络或子进程。",
        "证据列表示允许登记的来源类型。最终验收还要检查具体字段、时间、标定、图像交付和目标匹配。参见[架构说明](architecture.md)。",
        "", "| 工位 | 静态可绑定 | 可绑定且可能写设备 |", "|---|---:|---:|",
    ]
    for name in names:
        bound = [item[name] for item in entries.values() if item[name]["bound"]]
        rows.append(f"| {name} | {len(bound)} | {sum(row['writes'] for row in bound)} |")
    for index, (category, title) in enumerate(CATEGORIES.items(), 1):
        group = [key for key, group_id in CATEGORY.items() if category == group_id]
        rows.extend(["", f"## {index}. {title} · {len(group)}", "",
                     f"用 `--category {category}` 或 `search_tools(category=\"{category}\")` 检索。", "",
                     "| 名称 | 规范入口 | effect | 恢复阶段 | 证据 | 可能副作用 | " + " | ".join(names) + " |",
                     "|---|---|---|---|---|---|" + "---|" * len(names)])
        for key in group:
            info = entries[key]
            row = info["sim"]
            fields = [f"`{key}`", row["canonical"] if row["canonical"] != key else "本名",
                      row["effect"], row["recovery_stage"], row["evidence"] or "—",
                      ", ".join(row["side_effects"]) or "—"]
            fields += ["✓" if item["bound"] else ", ".join(item["missing"]) for item in info.values()]
            rows.append("| " + " | ".join(fields) + " |")
        rows.extend(["", "### 输入与输出", ""])
        for key in group:
            spec = catalog.specs[key]
            rows.extend([f"#### `{key}{spec.signature}`", "", spec.description, ""])
            if spec.output:
                rows.extend([spec.output, ""])
    return "\n".join(rows)


if __name__ == "__main__":
    (ROOT / "docs" / "tools.md").write_text(render(), encoding="utf-8")
