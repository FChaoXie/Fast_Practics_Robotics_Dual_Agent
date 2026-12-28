"""One stdio connection owns one simulated workcell and artifact cache."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import sys

import anyio

from assembly.client import Sim
from dual_agent.config import CONFIG
from dual_agent.execution import ExecuteAgent
from dual_agent.session import _ToolSession
from dual_agent.tool_specs import SPECS
from dual_agent.vision_tools import LocalModels
from .server import serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["ram", "peg", "lpeg"], default="ram")
    parser.add_argument("--allow-motion", action="store_true")
    parser.add_argument("--images", action="store_true", help="Return camera previews to the MCP client")
    parser.add_argument("--generic", action="store_true", help="Exclude fixture-specific measurements")
    parser.add_argument("--seed", type=int, help="Randomized when omitted")
    parser.add_argument("--store", type=Path, default=os.environ.get("STORE"), required=not os.getenv("STORE"))
    args = parser.parse_args()

    store = args.store.resolve()
    os.environ["STORE"] = str(store)
    root = store / "runs" / f"{args.task}-mcp-{datetime.now():%Y%m%d-%H%M%S-%f}"
    seed = args.seed if args.seed is not None else secrets.randbits(31)
    trajectory = root / "trajectory.npz"
    models = LocalModels(store / "weights")
    executor = ExecuteAgent(root, models)
    allowed = set(SPECS) - {"inspect_image"}
    if args.generic:
        allowed -= {"measure_assembly", "check_ram_edges"}

    CONFIG.monitor.serve = False
    print(f"Run: {root}", file=sys.stderr, flush=True)
    with Sim(args.task, seed=seed, recording=trajectory) as cell, _ToolSession(
        executor, cell, allowed=allowed, title=f"MCP · {args.task}", library_root=store,
        allow_motion=args.allow_motion, monitor=True, on_pause=None, memory_mb=512,
    ) as session:
        trace = session.trace.path
        anyio.run(serve, session, args.images)

    from assembly.recording import audit

    events = [json.loads(line) for line in (trace / "events.jsonl").read_text().splitlines()]
    checks = {e["parent"] for e in events if e["kind"] == "preflight" and e["status"] == "previewed"}
    moves = [e for e in events if e["kind"] == "motion"]
    result = dict(
        planner="mcp", task=args.task, seed=seed, episode=str(trace.relative_to(root)),
        model_provider=None, stats=session.stats(), motions=len(moves),
        guarded=all(m["parent"] in checks and "error" not in m for m in moves),
    )
    if args.task == "ram":
        result["audit"] = audit(trajectory)
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
