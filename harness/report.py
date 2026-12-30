"""An offline, read-only view of a single journal snapshot."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from html import escape
import json


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f1f5f7;color:#143345;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;
  overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:28px 18px 56px}
header,section{border:1px solid #dbe4e7;border-radius:14px;padding:22px 26px;background:white}
header{background:#103244;color:white;border:0}
small,.note{font-size:13px;color:#557080}
header small{color:#b7d5df}
h1,h2,h3,p{margin:0 0 10px}
h1{font-size:clamp(21px,3vw,30px);line-height:1.4;margin:14px 0}
h2{font-size:19px}
h3{font-size:16px;color:#007264}
section{margin-top:16px}
.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}
.tag{display:inline-block;border-radius:5px;padding:2px 9px;background:#e5f4f1;color:#006657;font-size:13px}
.warn{background:#fff0da;color:#904300}
header .devices{margin:12px 0}
.device{display:inline-block;margin:3px 5px 3px 0;padding:2px 8px;border:1px solid #537487;border-radius:5px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(102px,1fr));gap:10px;
  padding-top:15px;border-top:1px solid #446272}
.stats b{display:block;font-size:23px;font-weight:600}
article+article{padding-top:16px;margin-top:12px;border-top:1px dashed #dbe4e7}
ol{margin:10px 0;padding-left:22px}
li::marker{color:#057665}
details{border-top:1px solid #e1e9eb;padding:8px 0}
summary{cursor:pointer}
summary:hover{color:#006657}
pre{font:13px/1.5 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;
  background:#f1f6f7;padding:14px;margin:8px 0;border-radius:6px}
.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;text-align:left;font-size:14px}
th,td{padding:9px 10px;border-bottom:1px solid #e1e9eb;vertical-align:top}
th{color:#4c6676;background:#f1f6f7;white-space:nowrap}
td{min-width:75px}
td small{display:block;max-width:280px}
.stats small,.tag{white-space:nowrap}
.track{background:#e2f3f0;height:5px;margin:5px 0}
.track div{background:#008875;height:100%}
details small{margin-right:10px}
@media(max-width:600px){main{padding:12px 9px}section,header{padding:15px}.stats{grid-template-columns:repeat(2,1fr)}}
@media print{body{background:white;font-size:11pt}main{padding:0}header{background:white;color:#143345;
  border:1px solid #dbe4e7}header small{color:#557080}section{break-inside:avoid}tr,details{break-inside:avoid}}
"""


def _text(value):
    return "—" if value is None else escape(str(value))


def _details(title, payload):
    body = json.dumps(payload, indent=2, ensure_ascii=False)
    return f"<details><summary>{title}</summary><pre>{_text(body)}</pre></details>"


def _table(headers, rows):
    if not rows:
        return '<p class="note">本次没有相关记录。</p>'
    heading = "".join(f"<th>{name}</th>" for name in headers)
    data = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>"
                   for row in rows)
    return f'<div class="scroll"><table><thead><tr>{heading}</tr></thead><tbody>{data}</tbody></table></div>'


def _plans(plans):
    sections = []
    for n, event in enumerate(plans):
        plan = event["plan"]
        label = "首轮大纲" if n == 0 else "计划修订"
        title = f'{label} · v{_text(event.get("version"))}'
        outline = "".join(f"<li>{_text(item)}</li>" for item in plan.get("outline", []))
        steps = [[str(i), _text(s.get("tool")), _text(s.get("as")), _details("参数和角色", s)]
                 for i, s in enumerate(plan.get("steps", []), 1)]
        note = event.get("reason") or plan.get("question") or ""
        sections.append(f'<article><h3>{title}</h3><p>{_text(note)}</p><ol>{outline}</ol>'
                        + _table(["顺序", "工具或技能", "输出变量", "调用定义"], steps) + "</article>")
    return "".join(sections) or '<p class="note">本次没有规划事件。</p>'


def _measurements(tools):
    # Nested measure/inspect steps often refer to the same observation.
    rows = {}
    for event in tools:
        output = event.get("output")
        if not isinstance(output, dict):
            continue
        m = output.get("measurement", output)
        if not isinstance(m, dict) or "median_m" not in m:
            continue
        camera, frame = m.get("camera"), m.get("frame_id")
        key = (camera, frame, str(m.get("bbox_px")), m.get("median_m"))
        valid = m.get("valid_fraction")
        median = m.get("median_m")
        spread = m.get("spread_m")
        gaps = (output.get("quality") or {}).get("gaps") or output.get("gaps") or m.get("gaps")
        rows[key] = [f"{_text(camera)}<small>{_text(frame)}</small>", _text(m.get("pixels")),
                     f"{valid:.1%}" if valid is not None else "—",
                     f"{median:.5f}" if median is not None else "—",
                     f"{spread:.5f}" if spread is not None else "—",
                     _text(", ".join(gaps)) if gaps else "—"]
    return _table(["相机与帧 ID", "像素数", "有效比例", "深度中位数 (m)", "分位差 (m)", "证据缺口"],
                  list(rows.values()))


def _tool_summary(tools):
    counts = Counter((e["name"], e.get("version")) for e in tools)
    rows = []
    for (name, version), count in counts.most_common():
        width = 100 * count / len(tools)
        bar = f'<div class="track"><div style="width:{width:.2f}%"></div></div>'
        rows.append([_text(name), _text(version), str(count), f"{width:.1f}%{bar}"])
    return _table(["名称", "版本", "调用次数", "占全部调用"], rows)


def _timeline(events, origin):
    labels = {"start": "开始", "plan": "规划", "failure": "失败", "tool": "调用",
              "action": "回执", "result": "任务状态", "control": "控制", "recovery": "恢复",
              "callback_error": "回调异常", "verification": "验收", "reconcile": "对账",
              "advice": "人工建议", "candidate": "候选", "progress": "进度",
              "reasoning_request": "模型请求", "reasoning_estimate": "轮数估计", "unlock": "人工解锁",
              "model_assessment": "R 逐项验收", "completion_criteria": "目标条件",
              "assessment_rejected": "拒绝越权验收", "probe_revision": "试探修订",
              "quality_gate": "动作前复测", "budget_exhausted": "预算用尽", "extend": "追加预算",
              "repeated_failure": "已知计算错误"}
    lines = []
    for event in events:
        kind = event["kind"]
        title = _text(labels.get(kind, kind))
        problem = event.get("error") or kind in ("failure", "recovery", "callback_error")
        style = "tag warn" if problem else "tag"
        description = (event.get("name") or event.get("status") or event.get("reason")
                       or event.get("error") or "")
        if kind == "reasoning_request" and "pace" in event:
            remaining = event.get("remaining_percent")
            budget = f"剩余 {remaining:g}%" if remaining is not None else "未设轮数上限"
            description = f"第 {event['round']} 轮 · {budget} · {event['severity']} · {event['pace']}"
        if kind == "progress":
            description = f"{event.get('tool')} · {event.get('completed')}/{event.get('planned')}"
        if kind == "recovery":
            description = f"{event.get('strategy')} · {description}"
        if kind == "recovery" and event.get("camera"):
            description = f"{description} → {event['camera']}"
        elapsed = event.get("elapsed_ms")
        duration = f" · {elapsed:.2f} ms" if elapsed is not None else ""
        offset = f"+{event['time'] - origin:.3f} s" if "time" in event else ""
        summary = (f'<small>{offset}</small><span class="{style}">{title}</span> '
                   f'{_text(description)}<small>{duration}</small>')
        lines.append(_details(summary, event))
    return "".join(lines) or '<p class="note">当前没有事件。</p>'


def render(job, events, actions):
    """Return standalone Chinese HTML from Journal.load / events / actions values."""
    start = next((e for e in events if e["kind"] == "start"), {})
    tools = [e for e in events if e["kind"] == "tool"]
    plans = [e for e in events if e["kind"] == "plan"]
    recoveries = sum(e["kind"] == "recovery" for e in events)
    devices = "".join(f'<span class="device">{_text(d)}</span>' for d in start.get("devices", []))
    times = [e["time"] for e in events if "time" in e]
    origin = times[0] if times else 0
    stamp = (datetime.fromtimestamp(origin, timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
             + " UTC+8" if times else "时间未记录")
    duration = f"{times[-1] - origin:.3f} s" if len(times) > 1 else "—"
    stats = [("记录跨度", duration), ("计划版本", len(plans)), ("模型请求", job.get("requests", 0)), ("工具与技能调用", len(tools)),
             ("采集次数", job.get("captures", 0)), ("恢复次数", recoveries), ("动作记录", len(actions))]
    cards = "".join(f"<div><small>{label}</small><b>{_text(value)}</b></div>" for label, value in stats)
    receipts = []
    for action in actions:
        intent = action.get("intent") or {}
        receipts.append([_text(intent.get("device")), _text(intent.get("operation")),
                         _text(action.get("path")), _text(action.get("state")),
                         _details(_text(action.get("id")), action)])
    task = job.get("task", {})
    goal = _text(task.get("goal") or start.get("goal") or job["id"])
    state = _text(job.get("status"))
    badge = "tag" if state == "SUCCEEDED" else "tag warn"
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>作业回看 · {goal}</title><style>{_STYLE}</style></head>
<body><main>
<header>
<div class="row"><small>作业回看　/　{_text(job.get("cell"))}　/　{stamp}</small>
<span class="{badge}">{state}</span></div>
<h1>{goal}</h1><p>{_text(job.get("reason") or "")}</p>
<small>任务 ID　{_text(job["id"])}　 ·　 标定版本　{_text(start.get("calibration"))}</small>
<div class="devices">工位设备　{devices or "—"}</div>
<div class="stats">{cards}</div></header>
<section><h2>规划与修订</h2>{_plans(plans)}</section>
<section><h2>测量证据与验收</h2>{_measurements(tools)}
{_details("任务目标与验收规则", task)}{_details("已保存的观测和步骤结果", job.get("facts", {}))}</section>
<section><h2>动作回执</h2>{_table(["设备", "操作", "步骤路径", "动作状态", "动作 ID 与详情"], receipts)}</section>
<section><h2>工具与技能调用</h2>{_tool_summary(tools)}</section>
<section><h2>执行时间线</h2><p class="note">按事件写入顺序排列，展开查看异常、恢复及原始记录。嵌套调用的耗时包含在外层调用中。</p>
{_timeline(events, origin)}</section>
</main></body></html>"""
