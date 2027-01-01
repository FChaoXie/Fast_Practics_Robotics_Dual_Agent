"""Branchable, synthetic Critic smoke experiment. No devices, services or model."""
import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from harness.analysis.evaluation import evaluate
from harness.analysis.recommendation import project, select
from harness.analysis.recommendation.projection import fit, method
from harness.analysis.recommendation.ranking import singleton
from harness.registry.catalog import Catalog
from harness.runtime.cell import Inventory

_FAMILIES = ("localization", "pick_place", "assembly", "inspection")
_CASES = ("clean", "clutter", "occluded", "recapture", "missing_sensor",
          "tool_error", "operator_revision", "calibration_bias")
_STAGE = "localization"
_EFFECT = "synthetic_center"


def _catalog():
    catalog = Catalog()

    @catalog.register("blob_center", _EFFECT, observation=True)
    def centroid(frame, target):
        return _center(frame > 0)

    @catalog.register("color_center", _EFFECT, observation=True, requires=("color",))
    def color(frame, target):
        return _center(frame == target)

    return catalog


def _center(mask):
    pixels = np.argwhere(mask)
    if not pixels.size:
        return None
    point = np.rint(pixels.mean(axis=0)).astype(int)
    return point if mask[tuple(point)] else None


def _observe(case, seed):
    """Truth is stored separately. Tools see a small labelled 2-D image only."""
    rng = Random(seed)
    target = 2 if case == "operator_revision" else 1
    frame = np.zeros((96, 96), np.uint8)
    truth = {}
    for k, offset in ((1, 20), (2, 65)):
        x, y = offset + rng.randrange(6), offset + rng.randrange(6)
        truth[k] = np.array([x, y])
        if k == 2 and case in ("clean", "calibration_bias"):
            continue
        bias = 6 if case == "calibration_bias" else 0
        frame[x-4+bias:x+5+bias, y-4:y+5] = k
        if case == "occluded":
            frame[x-4:x-1, y-4:y+5] = 0
    return frame, target, truth[target]


def _freeze(catalog):
    """Paired method trials on distinct earlier scenes, never updated during evaluation."""
    rows = {family: [] for family in _FAMILIES}
    for family in rows:
        for i, case in enumerate(_CASES):
            if case == "missing_sensor":
                continue
            frame, target, truth = _observe(case, i)
            for method in catalog.specs:
                start = perf_counter()
                point = catalog.handlers[method](None, frame=frame, target=target)
                if case == "tool_error":
                    point = None
                passed = point is not None and np.linalg.norm(point - truth) <= 3
                scene = f"training/{family}/{i}"
                rows[family].append(dict(job_id=scene + "/" + method, scene=scene, seq=1,
                                         canonical=method, version=catalog.specs[method].version,
                                         stage=_STAGE, effect=_EFFECT, variant="default", has_box=False,
                                         role="first", error=None, nested=False, retries=0,
                                         outcome="passed" if passed else "failed",
                                         elapsed_ms=1000 * (perf_counter() - start),
                                         reworked=False, interventions=0, missing=point is None))
    return rows


def _advice(group, history, available, *, clutter):
    if group == "A":
        return {}, 0
    options = dict(allowed=available, stage=_STAGE, effect=_EFFECT)
    cold = len({r["job_id"] for r in history}) == 1
    if cold:
        # A paired synthetic fixture has two labelled read-only choices in one job.
        # Clutter is visible in the current frame without consulting ground truth.
        if not clutter:
            return {}, 0
        choice = singleton(history, **options, error=None, has_box=False)
        if group == "B" or not choice:
            if any(r["canonical"] == "blob_center" and r["missing"] for r in history):
                return fit(dict(n=1, risk="Blob center missed in clutter."), 96)
            return {}, 0
        tool, mode, n = choice
        compact, cost = method(tool, mode, "center", n, "passed", 96)
        if group == "D":
            return fit(dict(compact, statistics=[{k: r[k] for k in ("canonical", "outcome", "elapsed_ms")}
                                                  for r in history]), 4096)
        return compact, cost
    risk = "target_not_found" if sum(r["missing"] for r in history) >= 2 else None
    ranked = [] if group == "B" else select(history, **options)
    return project(ranked, stage=_STAGE, limit=4096 if group == "D" else 96, risk=risk, detail=group == "D")


def _simulate(family, point, truth, resume):
    """Run a point-mass state transition. The verifier reads state, never the planner's verdict."""
    if point is None:
        return False, []
    distance = float(np.linalg.norm(point - truth))
    if family == "pick_place":
        held = resume or distance <= 3
        placed_at = point if resume else np.array([80, 80])
        goal = truth if resume else np.array([80, 80])
        good = held and np.linalg.norm(placed_at - goal) <= 3
        return bool(good), ["place"] if resume else ["grasp", "place"]
    if family == "assembly":
        aligned = distance <= 1
        return aligned, ["align"]
    if family == "inspection":
        return distance <= 4, []
    return distance <= 3, []


def _run(catalog, group, history, family, case, seed):
    resume = case == "resume"
    start = perf_counter()
    frame, target, truth = _observe(case, seed)
    devices = [] if case == "missing_sensor" else [{"id": "sim", "kind": "color"}]
    inventory = Inventory({"devices": devices, "platform": "synthetic"}, {})
    initialized = perf_counter() - start
    matches = catalog.effect_providers(inventory, effect=_EFFECT)["matches"]
    available = {(s["canonical"], s["version"]): s["name"] for s in matches}
    query_start = perf_counter() - start
    advice, cost = _advice(group, history, available, clutter=bool((frame == 2).any()))
    query_end = perf_counter() - start

    # The same deterministic policy sees only its allowed context in every arm.
    # A warning shortens the retry policy. Explicit switch conditions take precedence.
    preferred = advice.get("tool")
    methods = list(available.values())
    if preferred in methods:
        methods.remove(preferred)
        methods.insert(0, preferred)
    calls, spans = [], []
    point = None
    for attempt in range(3):
        method = methods[0]
        calls.append(method)
        begin = perf_counter() - start
        if case == "recapture" and attempt == 0:
            # A stale exposure is invalid even if a method returned a plausible estimate.
            frame, target, truth = _observe(case, seed + 1)
        elif case != "tool_error" or attempt:
            point = catalog.handlers[method](None, frame=frame, target=target)
        spans.append([begin, perf_counter() - start])
        if point is not None:
            break
        early_switch = advice.get("risk") and "alternative" not in advice
        if len(methods) > 1 and (early_switch or attempt):
            methods.reverse()
    status = "SUCCEEDED" if point is not None else "FAILED"
    label, actions = _simulate(family, point, truth, resume)
    elapsed = perf_counter() - start
    switched = len(set(calls)) > 1
    source = f"held-out/{family}/{case}"
    return dict(scene=source, seed=seed, source=source, status=status, ground_truth=label,
                task_family=family, platform="synthetic", difficulty="clean" if case == "clean" else "perturbed",
                temperature="warm", start_mode="resume" if resume else "new", elapsed_s=elapsed,
                intervals=dict(vision=[[0, initialized]], tools=spans, recovery=spans[1:],
                               critic=[[query_start, query_end]] if group != "A" else []),
                query_ms=[1000 * (query_end - query_start)] if group != "A" else [],
                opportunities=1, recommended=int(bool(preferred)), adopted=int(preferred == calls[0]),
                choices=1, first_passes=int(len(calls) == 1 and label), switches=int(switched),
                recovered=int(switched and label), rework=len(calls)-1, actions=len(actions),
                model_requests=0, input_tokens=0, output_tokens=0, critic_tokens=0,
                experience_bytes=cost, critic_token_upper_bound=cost, methods=calls, simulated_actions=actions, target=target)


def pilot(*, cold_start=False):
    catalog = _catalog()
    frozen = _freeze(catalog)
    if cold_start:
        # Freeze one earlier job from one family. No test seed contributes to the index.
        family = "pick_place"
        frozen = {family: [dict(r, job_id=r["scene"]) for r in frozen[family]
                           if r["scene"] == f"training/{family}/{_CASES.index('clutter')}"]}
    groups = {g: [] for g in "ABCD"}
    for family_index, family in enumerate(frozen):
        cases = _CASES + ("resume",) if family == "pick_place" else _CASES
        for index, case in enumerate(cases):
            for seed in (101 + 30 * family_index + 2 * index, 102 + 30 * family_index + 2 * index):
                offset = len(groups["A"]) % 4
                for g in "ABCD"[offset:] + "ABCD"[:offset]:
                    groups[g].append(_run(catalog, g, frozen[family], family, case, seed))
    return dict(groups=groups, deadline_s=1,
                training_sources=sorted({row["scene"] for rows in frozen.values() for row in rows}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="External paired JSON trials instead of the synthetic pilot")
    parser.add_argument("--cold-start", action="store_true", help="Freeze a single synthetic training job")
    parser.add_argument("--raw", action="store_true", help="Print input trial records instead of the report")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8")) if args.input else pilot(cold_start=args.cold_start)
    if args.raw:
        print(json.dumps(data, allow_nan=False))
        return
    report = evaluate(data["groups"], deadline_s=data.get("deadline_s"),
                      training_sources=data.get("training_sources", ()), bootstrap=args.bootstrap, seed=args.seed)
    if not args.input:
        report["scope"] = ("Synthetic policy and image processing only. Wall time is local CPU work. "
                           "No R model, robot, camera, network or production speed claim.")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
