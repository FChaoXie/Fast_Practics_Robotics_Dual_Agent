"""One command line for all platforms and offline workflows."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from . import critic
from .cell import ROOT, Inventory, Workcell, read_cell, read_json
from .journal import Journal, compact
from .planning import JsonModel, ModelPlanner, model_review
from .session import ToolSession
from .tools import build_catalog
from .recipes import load_task


def _count(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("次数必须为非负整数")
    return value


def _run_task(args):
    task = load_task(args.task) if args.task else {"goal": args.goal}
    if args.verification:
        task["verification"] = args.verification
    for key in ("requests", "calls", "human"):
        value = getattr(args, key, None)
        if value is not None:
            task.setdefault("budget", {})[key] = value
            if key == "requests":
                task["budget"]["include_review"] = True
    return task


def parser():
    p = argparse.ArgumentParser(description="跨工位机器人任务与执行记录")
    p.add_argument("--database", help="SQLite 记录位置，默认项目 runs/tasks.sqlite3")
    p.add_argument("--library", default=ROOT / "runs" / "library", help="独立技能版本目录")
    subs = p.add_subparsers(dest="cmd", required=True)
    doctor = subs.add_parser("doctor", help="离线检查工位、依赖和权重大小，不打开硬件")
    doctor.add_argument("--platform", default="sim")
    doctor.add_argument("--check-api", action="store_true", help="额外读取 OpenAI 模型信息，不发送任务")
    monitor = subs.add_parser("dashboard", help="本机查看工位任务记录，可单独预览相机")
    monitor.add_argument("--platform", default="piper")
    monitor.add_argument("--port", type=int, default=8765, help="本机网页端口，默认 8765")
    monitor.add_argument("--cameras", action="store_true", help="单独打开相机预览，执行任务时改用 run --dashboard")
    for cmd in ("run", "resume", "call", "catalog"):
        sp = subs.add_parser(cmd)
        sp.add_argument("--platform", default="sim", help="sim / replay / mujoco / piper 或工位 JSON 路径")
        if cmd in ("run", "resume"):
            sp.add_argument("--dashboard", action="store_true", help="开启本机实时监控，画面仅供本机查看")
            sp.add_argument("--dashboard-port", type=int, default=8765, help="本机监控端口，默认 8765")
            sp.add_argument("--planner", choices=("auto", "local", "model"),
                            default="auto" if cmd == "run" else None,
                            help="auto 先本地恢复再请求模型，local 完全离线，model 首轮由模型规划")
            sp.add_argument("--once", action="store_true", help="需要人工时只保存状态并返回")
        if cmd == "run":
            group = sp.add_mutually_exclusive_group(required=True)
            group.add_argument("--task", help="任务名或 JSON 路径")
            group.add_argument("--goal", help="自然语言目标，auto 自动调用模型规划")
            sp.add_argument("--verification", type=json.loads)
            sp.add_argument("--max-model-requests", "--max-llm-calls", "--max-model-calls",
                            dest="requests", type=_count, help="模型请求总上限，含诊断与自动复盘")
            sp.add_argument("--max-tool-calls", dest="calls", type=_count,
                            help="工具调用上限，含技能内的嵌套调用")
            sp.add_argument("--max-human-requests", "--max-human-calls", dest="human", type=_count,
                            help="新建人工问题上限，耗尽后保留任务等待追加额度")
        if cmd == "resume":
            sp.add_argument("job")
        if cmd == "call":
            sp.add_argument("name")
            sp.add_argument("--args", type=json.loads, default={})
            sp.add_argument("--save-frame", type=Path, help="把 capture 结果保存为 .npz")
        if cmd == "catalog":
            sp.add_argument("--query", default="")
            sp.add_argument("--compare-with", help="按作用比较目标工位的工具覆盖情况，仅检查静态配置")
    for cmd in ("status", "events", "pause", "cancel", "advise", "critic", "report"):
        sp = subs.add_parser(cmd)
        sp.add_argument("job")
        if cmd == "advise":
            sp.add_argument("version", type=int)
            sp.add_argument("question")
            sp.add_argument("text")
        if cmd == "critic":
            sp.add_argument("--model", action="store_true")
            sp.add_argument("--output", type=Path)
        if cmd == "report":
            sp.add_argument("file", type=Path)
    subs.add_parser("jobs")
    for cmd in ("motion-lock", "unlock-motion"):
        sp = subs.add_parser(cmd)
        sp.add_argument("--platform", required=True)
        if cmd == "unlock-motion":
            sp.add_argument("lock_id")
            sp.add_argument("--operator", required=True)
            sp.add_argument("--evidence", required=True)
    rec = subs.add_parser("reconcile")
    rec.add_argument("action_id")
    rec.add_argument("outcome", choices=("COMPLETED", "NOT_SENT"))
    rec.add_argument("--operator", required=True)
    rec.add_argument("--evidence", required=True)
    subs.add_parser("activate-candidate").add_argument("candidate_id")
    subs.add_parser("release").add_argument("file")
    rev = subs.add_parser("revert")
    rev.add_argument("name")
    rev.add_argument("--version")
    return p


def execute(args):
    cmd = args.cmd
    if cmd == "release":
        data = read_json(args.file)
        return critic.release(args.library, data.get("proposal", data))
    if cmd == "revert":
        return critic.revert(args.library, args.name, args.version)
    catalog = build_catalog(critic.load(args.library))
    if cmd == "doctor":
        from .diagnostics import diagnose
        return diagnose(args.platform, catalog, args.check_api)
    if cmd == "catalog":
        inventory = Inventory(*read_cell(args.platform))
        if args.compare_with:
            return catalog.compare_effects(inventory, Inventory(*read_cell(args.compare_with)), args.query)
        return [catalog.resolve(s.name, inventory) for s in catalog.search(args.query)]
    with closing(Journal(args.database)) as db:
        if cmd == "dashboard":
            from .dashboard import standalone
            return standalone(db, args.platform, args.port, args.cameras)
        if cmd == "activate-candidate":
            from .review import activate_candidate
            return activate_candidate(db, args.library, args.candidate_id)
        if cmd in ("motion-lock", "unlock-motion"):
            config, _ = read_cell(args.platform)
            cell_id = config["workcell_id"]
            if cmd == "unlock-motion":
                return db.unlock_motion(cell_id, args.lock_id, args.operator, args.evidence)
            return dict(cell=cell_id, lock=db.motion_lock(cell_id),
                        outstanding=db.unconfirmed(cell_id))
        if cmd == "jobs":
            return db.jobs()
        if cmd == "status":
            job = db.load(args.job)
            return dict(job, actions=db.actions(args.job), motion_lock=db.motion_lock(job["cell"]))
        if cmd == "events":
            return db.events(args.job)
        if cmd in ("pause", "cancel"):
            db.signal(args.job, cmd)
            return db.load(args.job)
        if cmd == "advise":
            return {"matched": db.advise(args.job, args.version, args.question, args.text)}
        if cmd == "reconcile":
            return db.reconcile(args.action_id, args.outcome, args.operator, args.evidence)
        if cmd == "report":
            from .report import render
            html = render(db.load(args.job), db.events(args.job), db.actions(args.job))
            args.file.write_text(html, encoding="utf-8")
            return {"report": str(args.file.resolve())}
        if cmd == "critic":
            from .review import get_review
            report = critic.analyze(db.events(args.job))
            report["automatic"] = get_review(db, args.job, args.library)
            saved = report["automatic"] or {}
            if args.model and saved.get("model"):
                report["model"] = saved["model"]
            elif args.model:
                report["model"] = model_review(JsonModel(), report,
                                               [catalog.describe(s.name) for s in catalog.search()])
            if args.output:
                args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            return report
        mode = getattr(args, "planner", "local")
        task = _run_task(args) if cmd == "run" else {}
        if cmd == "resume":
            saved = db.load(args.job)
            mode = mode or saved.get("planner_mode") or "auto"
            task = saved["task"]
        elif mode == "auto" and getattr(args, "goal", None):
            mode = "model"  # Keep first-round planning on resume, even after a budget hold.
        capped = task.get("budget", {}).get("include_review", False)
        advisor = None if mode == "local" else ModelPlanner(
            JsonModel(allow_transport_retry=not capped), require_plan=True)
        planner = advisor if mode == "model" else None
        options = dict(advisor=advisor, wait=not getattr(args, "once", False), console=True)
        with Workcell(*read_cell(args.platform)) as cell:
            if mode == "local" and cmd in ("run", "resume"):
                cell.config.setdefault("packages", {})["offline"] = True
            session = ToolSession(cell, journal=db, planner=planner, catalog=catalog, library=args.library,
                                  review_model=advisor.model if advisor else None, planner_mode=mode)
            if getattr(args, "dashboard", False):
                from .dashboard import Dashboard
                with Dashboard(db, cell, args.dashboard_port, session=session, cameras=True) as ui:
                    return ui.run(task, getattr(args, "job", None), options)
            if cmd == "resume":
                return session.follow(args.job, **options)
            if cmd == "call":
                result = session.call_tool(args.name, **args.args)
                if args.save_frame:
                    np.savez_compressed(args.save_frame, **{k: v for k, v in result.items() if v is not None})
                return result
            return session.run(task, **options)


def main():
    args = parser().parse_args()
    try:
        result = execute(args)
    except Exception as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from exc
    print(json.dumps(compact(result), ensure_ascii=False, indent=2, allow_nan=False))
