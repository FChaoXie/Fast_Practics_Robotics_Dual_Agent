"""Allow R to request one of the shared task templates inside the existing job."""
from pathlib import Path

from harness.registry.catalog import substitute
from harness.validation.completion import supplemental
from harness.runtime.cell import ROOT, read_json
from harness.runtime.journal import compact
from harness.planner.planning import LocalPlanner
from harness.validation.verification import gaps_of, verify


TASKS = ("inspect", "measure", "preview", "check_part_depth", "check_fixture_depth",
         "compare_regions", "joint_observation")


def load_task(name, *, registered=False):
    if registered and name not in TASKS:
        raise LookupError(f"Unknown registered recipe: {name}")
    path = Path(name)
    if registered or not path.is_file():
        path = ROOT / "tasks" / f"{name}.json"
    task = read_json(path)
    advice = ROOT / "advice" / path.name
    if advice.is_file() and path.resolve().parent == ROOT / "tasks":
        task.setdefault("advice", read_json(advice))
    return task


def register(catalog):
    @catalog.register("list_tasks", context=True)
    def list_tasks(ctx):
        """Names and goals available to run_recipe. No device I/O."""
        return {key: load_task(key, registered=True)["goal"] for key in TASKS}

    @catalog.register("describe_task", context=True)
    def describe_task(ctx, task):
        """Inspect one registered task's inputs, steps/effects and acceptance rule."""
        return load_task(task, registered=True)

    @catalog.register("run_recipe", context=True, kind="skill",
                      description="Run and verify one read-only template in this job. task: " +
                                  ", ".join(TASKS) + ". Optional camera or arm ID. Returns result, facts, gaps.")
    def run(ctx, task, camera=None, arm=None):
        spec = load_task(task, registered=True)
        inv = ctx.cell.inventory
        specs = ctx.session.search(resolve=bool(spec.get("required_effects")))
        plan = LocalPlanner().plan(spec, specs, inv, {})
        facts, fields = {}, {}
        if not plan["steps"]:
            raise LookupError(plan.get("question", task))
        for step in plan["steps"]:
            name = step["tool"]
            if name not in {"capture", "measure_assembly", "get_end_pose", "get_joints",
                            "inspect", "measure", "preview", "inspect_region", "measure_color_region_v1"}:
                raise ValueError(f"Unexpected recipe step: {name}")
            roles = inv.bind(step.get("roles", {}))
            args = substitute(step.get("args", {}), {**facts, "roles": roles})
            if camera and name in ("capture", "inspect", "measure", "preview", "inspect_region", "measure_color_region_v1"):
                args["camera"] = camera
            if arm and name in ("get_end_pose", "get_joints"):
                args["arm"] = arm
            last = ctx.call(name, **args)
            key = step.get("as", name)
            facts[key] = last
            provider = catalog.specs[name]
            fields["result"] = fields["facts." + key] = dict(
                tool=provider.canonical, kind=provider.evidence, supplemental=supplemental(provider.canonical, args))
            gaps = gaps_of(last)
            if gaps:
                break
        else:
            gaps = verify(spec["verification"], facts, last, ctx.job["evidence"])
        ctx.event("recipe", task=task, gaps=gaps, verification=spec["verification"])
        return dict(task=task, result=last, facts=compact(facts), evidence_fields=fields,
                    verified=not gaps, gaps=list(gaps))
