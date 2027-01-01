"""One command line for all platforms and offline workflows."""
from __future__ import annotations

import argparse
from contextlib import closing, ExitStack
import json
import sqlite3
from pathlib import Path

import numpy as np

from harness.analysis import critic
from harness.runtime.cell import ROOT, Inventory, Workcell, read_cell, read_json
from harness.runtime.journal import Journal, RECONCILIATION_OUTCOMES, compact
from harness.managed_vision import ManagedVision
from harness.planner.planning import JsonModel, ModelPlanner
from harness.runtime.session import ToolSession
from harness.registry.tool_contracts import CATEGORIES
from harness.registry.tools import build_catalog
from harness.planner.recipes import load_task


def _count(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("The limit must be a nonnegative integer")
    return value


def _run_task(args):
    task = load_task(args.task) if args.task else {"goal": args.goal}
    if args.task_family:
        task["task_family"] = args.task_family
    if args.review_requests is not None:
        task.setdefault("budget", {})["review_requests"] = args.review_requests
    if args.verification:
        task["verification"] = args.verification
    for key in ("requests", "rounds", "calls", "human"):
        value = getattr(args, key, None)
        if value is not None:
            task.setdefault("budget", {})[key] = value
            if key == "requests":
                task["budget"]["include_review"] = True
    return task


def parser():
    p = argparse.ArgumentParser(description="Run robot tasks across workcells and inspect their execution records.")
    p.add_argument("--database", help="SQLite journal path, defaults to runs/tasks.sqlite3 under the project root")
    p.add_argument("--library", default=ROOT / "runs" / "library", help="Directory for versioned skills")
    subs = p.add_subparsers(dest="cmd", required=True)
    doctor = subs.add_parser("doctor", help="Check workcell configuration, dependencies and weight file sizes offline without opening hardware")
    doctor.add_argument("--platform", default="sim")
    doctor.add_argument("--check-api", action="store_true", help="Also query OpenAI model information without sending a task")
    monitor = subs.add_parser("dashboard", help="Inspect workcell records locally, with optional camera previews")
    monitor.add_argument("--platform", default="piper")
    monitor.add_argument("--port", type=int, default=8765, help="Local dashboard port, defaults to 8765")
    monitor.add_argument("--cameras", action="store_true", help="Open standalone camera previews. For active tasks use run --dashboard")
    experience = subs.add_parser("experience", help="Query or rebuild local Critic summaries without opening devices")
    experience.add_argument("--family")
    experience.add_argument("--job")
    experience.add_argument("--rebuild", action="store_true", help="Replace the derived index from a read-only journal")
    for cmd in ("run", "resume", "call", "catalog"):
        sp = subs.add_parser(cmd)
        sp.add_argument("--platform", default="sim", help="sim, replay, mujoco, piper or a workcell JSON path")
        if cmd in ("run", "resume"):
            sp.add_argument("--experience", choices=("off", "shadow", "risks", "recommend"),
                            help="Optional local Critic context. Default: shadow (log without sending)")
            sp.add_argument("--dashboard", action="store_true", help="Show the live dashboard with local-only camera previews")
            sp.add_argument("--dashboard-port", type=int, default=8765, help="Local dashboard port, defaults to 8765")
            sp.add_argument("--planner", choices=("auto", "local", "model"),
                            default="auto" if cmd == "run" else None,
                            help="auto tries local recovery first, local stays offline, model uses model planning from the first round")
            sp.add_argument("--once", action="store_true", help="Save state and return when human input is needed")
        if cmd == "run":
            group = sp.add_mutually_exclusive_group(required=True)
            group.add_argument("--task", help="Task name or JSON path")
            group.add_argument("--goal", help="Natural-language goal. In auto mode the model plans the task")
            sp.add_argument("--task-family", help="Stable family label for local Critic comparisons")
            sp.add_argument("--max-review-requests", dest="review_requests", type=_count, choices=(0, 1),
                            help="Reserve one optional terminal review within the total request cap. Default 0")
            sp.add_argument("--verification", type=json.loads)
            sp.add_argument("--max-rounds", dest="rounds", type=_count,
                            help="Main planning rounds only. Repairs, diagnostics and reviews use no main rounds")
            sp.add_argument("--max-model-requests", "--max-llm-calls", "--max-model-calls",
                            dest="requests", type=_count, help="Total model request limit, including diagnostics and automatic reviews")
            sp.add_argument("--max-tool-calls", dest="calls", type=_count,
                            help="Tool call limit, including nested skill calls")
            sp.add_argument("--max-human-requests", "--max-human-calls", dest="human", type=_count,
                            help="Limit new requests for human input. When exhausted, preserve task state until the limit is extended")
        if cmd == "resume":
            sp.add_argument("job")
            sp.add_argument("--allow-seated-release", metavar="ARM",
                            help="With --wait-for-reply, let R decide on verified release in place for this grasp only")
            sp.add_argument("--wait-for-reply", action="store_true",
                            help="Reattach to an unanswered question without retrying or checking actions")
        if cmd == "call":
            sp.add_argument("name")
            sp.add_argument("--args", type=json.loads, default={})
            sp.add_argument("--save-frame", type=Path, help="Save the capture result as an .npz file")
        if cmd == "catalog":
            sp.add_argument("--query", default="")
            sp.add_argument("--category", choices=(*CATEGORIES, *CATEGORIES.values()),
                            help="Restrict tools and effect comparisons to one catalog category")
            sp.add_argument("--compare-with", help="Compare tool coverage by effect with another workcell using static configuration only")
    for cmd in ("status", "events", "pause", "cancel", "advise", "critic", "report"):
        sp = subs.add_parser(cmd)
        sp.add_argument("job")
        if cmd == "advise":
            sp.add_argument("version", type=int)
            sp.add_argument("question")
            sp.add_argument("text", nargs="+", help="Reply to the current prompt. "
                            "Use /extend 20 for one blocking limit or /extend requests=20 calls=100.")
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
    rec.add_argument("outcome", choices=RECONCILIATION_OUTCOMES,
                     help="Use ABORTED or PARTIAL for a sent action that ended without reaching its goal")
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
    if cmd == "experience":
        from harness.analysis import experience
        path = Path(args.database or ROOT / "runs" / "tasks.sqlite3").resolve()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
            log = Journal.read_view(connection)
            index = experience.default_path(log)
            if args.rebuild or not index.exists():
                experience.rebuild(log)
            elif args.job:
                experience.sync(log, args.job)
            return experience.report(index, args.family, job_id=args.job)
    if cmd == "release":
        data = read_json(args.file)
        return critic.release(args.library, data.get("proposal", data))
    if cmd == "revert":
        return critic.revert(args.library, args.name, args.version)
    vision = ManagedVision.for_task() if cmd in ("run", "resume") else None
    catalog = build_catalog(critic.load(args.library), vision_predict=vision.predict if vision else None)
    if cmd == "doctor":
        from harness.analysis.diagnostics import diagnose
        return diagnose(args.platform, catalog, args.check_api)
    if cmd == "catalog":
        inventory = Inventory(*read_cell(args.platform))
        if args.compare_with:
            return catalog.compare_effects(inventory, Inventory(*read_cell(args.compare_with)), args.query,
                                           category=args.category)
        return [catalog.resolve(s.name, inventory) for s in catalog.search(args.query, category=args.category)]
    with closing(Journal(args.database)) as db:
        if cmd == "dashboard":
            from harness.monitoring.dashboard import standalone
            return standalone(db, args.platform, args.port, args.cameras)
        if cmd == "activate-candidate":
            from harness.review import activate_candidate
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
            text = args.text if isinstance(args.text, str) else " ".join(args.text)
            matched = db.advise(args.job, args.version, args.question, text)
            reply = {"matched": matched}
            if text.strip().startswith("/extend"):
                reply["budget_notice"] = (db.load(args.job).get("budget_notice") if matched else
                                          "Extension declined. Check the question, limits and positive increments.")
            return reply
        if cmd == "reconcile":
            return db.reconcile(args.action_id, args.outcome, args.operator, args.evidence)
        if cmd == "report":
            from harness.analysis.report import render
            html = render(db.load(args.job), db.events(args.job, with_seq=True), db.actions(args.job))
            args.file.write_text(html, encoding="utf-8")
            return {"report": str(args.file.resolve())}
        if cmd == "critic":
            from harness.review import get_review, process
            report = critic.analyze(db.events(args.job, with_seq=True), checkpoint=db.load(args.job))
            report["automatic"] = get_review(db, args.job, args.library)
            saved = report["automatic"] or {}
            if args.model:
                # Never create a second route around the terminal claim or task ceiling.
                if saved.get("state") in ("PENDING", "RUNNING", "RETRY"):
                    process(db, args.job, JsonModel(allow_transport_retry=False))
                    saved = report["automatic"] = get_review(db, args.job, args.library)
                if saved.get("model"):
                    report["model"] = saved["model"]
                else:
                    report["model_status"] = saved.get("reason") or saved.get("state") or "no_terminal_review"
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
        attach = cmd == "resume" and getattr(args, "wait_for_reply", False)
        if getattr(args, "allow_seated_release", None) is not None:
            if not attach:
                raise ValueError("--allow-seated-release requires --wait-for-reply")
            options["allow_seated_release"] = args.allow_seated_release
        with ExitStack() as stack:
            if vision and not attach:
                stack.enter_context(vision)
            cell = stack.enter_context(Workcell(*read_cell(args.platform)))
            if mode == "local" and cmd in ("run", "resume"):
                cell.config.setdefault("packages", {})["offline"] = True
            session = ToolSession(cell, journal=db, planner=planner, catalog=catalog, library=args.library,
                                  review_model=advisor.model if advisor else None, planner_mode=mode,
                                  experience_mode=getattr(args, "experience", None))
            if attach:
                # Reject before starting camera previews or the vision worker.
                # follow repeats the check under the journal write lock.
                session.check_wait_for_reply(args.job)
                options["wait_for_reply"] = True
                if vision and options["wait"]:
                    stack.enter_context(vision)
            if getattr(args, "dashboard", False):
                from harness.monitoring.dashboard import Dashboard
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
