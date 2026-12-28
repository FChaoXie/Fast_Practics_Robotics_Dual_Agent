"""Run the project's guarded OfflineRAM policy, then audit its recorded trajectory."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco

from assembly.client import Sim
from assembly.recording import audit
from dual_agent.config import CONFIG
from dual_agent.execution import ExecuteAgent
from dual_agent.reasoning import ReasoningAgent
from dual_agent.session import _ToolSession
from dual_agent.vision_tools import LocalModels


def run(root, seed):
    from tools.run_assembly import OfflineRAM

    # This offline run has no human mailbox. _ToolSession can run without SQLite
    # random writes, which are unsupported by the object-storage mount.
    trajectory = root / "trajectory.npz"
    executor = ExecuteAgent(root, LocalModels(), reasoner=ReasoningAgent(OfflineRAM()))
    cell = Sim("ram", seed=seed, recording=trajectory)
    with cell, patch.object(CONFIG.monitor, "serve", False), _ToolSession(
        executor, cell, title=f"RAM · OfflineRAM · seed {seed}", allow_motion=True,
        max_calls=CONFIG.assembly_agent.max_calls, max_requests=CONFIG.assembly_agent.max_requests,
        monitor=True, on_pause=None,
    ) as session:
        if not session.trace:
            raise RuntimeError("Monitor unavailable")
        trace = session.trace.path
        result = session.run("将内存条插入对应插槽并检查两端")
        stats = session.stats()
        edges = session.state.variables.get("edges", {})
    rows = [json.loads(line) for line in (trace / "events.jsonl").read_text().splitlines()]
    moves = [e for e in rows if e["kind"] == "motion"]
    checks = [e for e in rows if e["kind"] == "preflight"]
    snapshots = [e["views"] for e in rows if e["kind"] == "snapshot"]
    images = [trace / "frames" / v["file"] for group in snapshots for v in group.values() if "file" in v]
    guarded = len(checks) == len(moves) and all(
        p["status"] == "previewed" and p["parent"] == m["parent"] and p["id"] < m["id"]
        and "error" not in m for p, m in zip(checks, moves))
    measured = (edges.get("status") == "measured_only" and len(edges["per_view_m"]) >= 2
                and edges["difference_mm"] < 1
                and all(abs(edges[k] - .035) < .0015 for k in ("left_m", "right_m")))
    complete = (rows[-1]["kind"] == "end" and len(images) == 3 * stats["captures"]
                and all(p.is_file() for p in images))
    report = dict(seed=seed, planner="OfflineRAM", mujoco=mujoco.__version__, python=sys.executable,
                  gl=os.getenv("MUJOCO_GL"), result=result, stats=stats, edges=edges,
                  vision_pass=measured, motions=len(moves), preflights=len(checks),
                  guarded=guarded, audit=audit(trajectory), episode=str(trace.relative_to(root)),
                  camera_images=len(images), log_complete=complete)
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (root / "result.json").write_text(output + "\n", encoding="utf-8")
    print(output)
    return measured and guarded and complete and report["audit"]["pose_pass"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video", action="store_true", help="Render a video from the recorded poses")
    args = parser.parse_args()
    if mujoco.__version__ != "3.3.7":
        parser.error("Expected the project-local MuJoCo 3.3.7. Start with bash tools/ram_sim.sh")
    root = Path(os.environ["STORE"]) / "runs" / f"ram-{datetime.now():%Y%m%d-%H%M%S-%f}-seed{args.seed}"
    root.mkdir(parents=True, exist_ok=False)
    print(root, flush=True)
    passed = run(root, args.seed)
    if args.video:
        from tools.ram_replay import render
        render(root)
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
