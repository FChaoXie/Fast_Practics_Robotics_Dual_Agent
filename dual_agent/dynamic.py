"""Choose a registered skill or a single step. Only E expands and dispatches it."""
from .config import CONFIG

# Additional read-only goals that make sense without previous in-memory results.
SIM_SINGLE = {"measure": ("measure",)}
VISION_SINGLE = {"check_depth": ("check_depth",)}


def single_goals(allowed):
    goals = {}
    if "inspect" in allowed:
        goals.update(SIM_SINGLE)
    if "depth" in allowed:
        goals.update(VISION_SINGLE)
    return goals


def first_choices(goal):
    """The first choice can be folded into natural-language routing."""
    if goal == "locate":
        return ["locate", "segment", "check_depth", "refine"]
    if goal == "depth":
        return ["refine", "check_depth"]
    if goal in ("reframe_sim", "probe_sim"):
        return [goal, "measure", "preview", "inspect"]
    if goal in ("preview", "inspect"):
        return [goal, "measure"]
    return [goal]


class StepRejected(Exception):
    pass


class DynamicSteps:
    # Limit model-selected units, independent of the local motion/recovery budgets.
    limit = CONFIG.planning.max_dynamic_choices

    def __init__(self, reasoner, goal, brief, first=None):
        self.reasoner = reasoner
        self.goal = goal
        self.brief = brief
        self.first = first
        self.history = []
        self.choices = []

    def choose(self, progress, steps, skills, state, errors=None):
        allowed = [*skills, *steps]
        if len(self.choices) >= self.limit:
            raise StepRejected("dynamic_step_limit")
        if self.first is not None:
            choice, self.first = self.first, None
            source = "route"
        elif len(allowed) == 1:
            choice, source = allowed[0], "forced"
        else:
            context = dict(mode="choose_step", goal=self.goal, brief=self.brief,
                           allowed=allowed, recommended=allowed[0], state=state,
                           skills=skills, steps=steps, history=list(self.history),
                           choices=list(self.choices), evidence=dict(progress.evidence),
                           errors=dict(errors or {}), steps_left=self.limit-len(self.choices))
            try:
                choice = self.reasoner.choose_step(context)
            except Exception as exc:
                progress.log("step_rejected", error_type=type(exc).__name__)
                if not getattr(self.reasoner,"supervised",False):
                    raise StepRejected("invalid_step_reply") from exc
                choice = None
            source = "chat" if self.reasoner.provider else "local"
            if getattr(self.reasoner,"supervised",False) and (not isinstance(choice,str) or choice not in allowed):
                # Only take a missing read stage locally. Never infer permission to move.
                choice = next((x for x in steps if x in ("measure","check_depth","segment","refine",
                               "project","check_quality","verify_frame","verify_return") and x not in self.history),None)
                if choice is not None:
                    source = "local_recovery"
                    progress.log("recovery",stage=choice,strategy="authorized_read")
                elif self.reasoner.provider and progress.charge_replan("planning"):
                    try:
                        choice = self.reasoner.choose_step(dict(context,repair="previous choice invalid; choose only from allowed"))
                    except Exception as exc:
                        raise StepRejected("invalid_step_reply") from exc
        if not isinstance(choice, str) or choice not in allowed:
            progress.log("step_rejected", allowed=allowed)
            raise StepRejected("step_not_allowed")
        self.choices.append(choice)
        progress.log("step_choice", step=choice, allowed=allowed, index=len(self.choices),
                     unit_type="skill" if choice in skills else "step", source=source)
        return skills.get(choice, (choice,))

    def dispatch(self, progress, step):
        self.history.append(step)
        progress.log("step_dispatch", step=step, choice=self.choices[-1], index=len(self.choices))
        return step

    def simulation(self, progress, station, recipes):
        """Offer only skills compatible with the goal. Never repeat a completed write."""
        goal = self.goal
        terminal = (SIM_SINGLE.get(goal) or recipes[goal])[-1]
        measured = moved = probed = False
        while True:
            skills = {}
            if probed:
                steps = ["verify_return"]
            elif moved and goal == "reframe_sim":
                steps = ["verify_frame", "measure"]
            elif not measured:
                steps = ["measure"]
                if goal != "measure":
                    skills[goal] = recipes[goal]
                if goal in ("reframe_sim", "probe_sim"):
                    skills.update(preview=recipes["preview"], inspect=recipes["inspect"])
            else:
                observation = progress.evidence["measure"]
                centered = observation["center_error_px"] <= CONFIG.recipes.reframe_sim.max_center_error_px
                if goal == "reframe_sim":
                    steps = ["verify_frame" if centered else "follow_view"]
                    if not centered:
                        skills[goal] = recipes[goal][1:]
                elif goal == "probe_sim":
                    skills[goal] = recipes[goal][1:]
                    steps = ["probe_cycle"]
                    if not moved and not centered:
                        steps.append("follow_view")
                else:
                    steps = [terminal]
                if "preview" in station.capabilities and "check_view" not in steps:
                    steps.append("check_view")
                if observation["precision"] == "fine" and "check_quality" not in steps:
                    steps.append("check_quality")
                steps.append("measure")
            batch = self.choose(progress, steps, skills,
                                {"domain": "sim", "slot": station.snapshot().slot})
            for step in batch:
                if step == "follow_view" and progress.evidence["measure"]["center_error_px"] <= CONFIG.recipes.reframe_sim.max_center_error_px:
                    continue
                yield self.dispatch(progress, step)
                # Control returns here only after the executor confirmed the step.
                if step == terminal:
                    return
                if step == "measure":
                    measured = True
                    if (self.choices[-1] == "reframe_sim" and self.history.count("measure") == 1
                            and progress.evidence["measure"]["precision"] == "bearing"):
                        yield self.dispatch(progress, "measure")
                elif step == "follow_view":
                    moved, measured = True, False
                elif step == "probe_cycle":
                    probed = True

    def vision(self, progress, result, missing):
        """Recompute the remaining work on one immutable frame after each decision."""
        seen = set()
        while True:
            steps = []
            if self.goal in ("segment", "locate") and "segment" not in seen:
                steps.append("segment")
            if self.goal in ("depth", "locate", "check_depth") and "refine" not in seen:
                if "check_depth" not in seen:
                    steps.append("check_depth")
                if self.goal != "check_depth":
                    steps.append("refine")
            if self.goal == "depth" and "refine" in steps:
                steps = ["refine"] + [s for s in steps if s != "refine"]
            if self.goal == "locate" and "segment" in progress.completed:
                if "refine" in seen or result.get("raw_missing") == 0:
                    steps.insert(0, "project")
            if not steps:
                return
            skills = {}
            if self.goal == "locate" and not missing:
                tail = [s for s in ("segment", "check_depth", "refine") if s in steps]
                if result.get("raw_missing") == 0 and "refine" in tail:
                    tail.remove("refine")
                if tail:
                    skills["locate"] = (*tail, "project")
            state = {"domain": "vision", "shape": result["shape"]}
            for step in self.choose(progress, steps, skills, state, missing):
                if step == "refine" and result.get("raw_missing") == 0 and self.choices[-1] == "locate":
                    continue
                yield self.dispatch(progress, step)
                seen.add(step)
                if step == "project":
                    return
                if step in missing or step in progress.degraded:
                    # Stop the batch. Independent or partial work can still proceed.
                    break
