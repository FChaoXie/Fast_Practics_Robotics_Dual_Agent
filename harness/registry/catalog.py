"""Portable tool descriptions and declarative skills. No SDK instances live here."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import inspect
import operator

from harness.registry.tool_contracts import (CATEGORIES, ESTIMATES, NON_REPEATABLE, PROBES, SINGLE_FRAME_TOOLS,
                             contract, direct_held_arms)

_COMPARISONS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
                "<=": operator.le, ">": operator.gt, ">=": operator.ge,
                "eq": operator.eq, "ne": operator.ne, "lt": operator.lt,
                "le": operator.le, "gt": operator.gt, "ge": operator.ge}


@dataclass(frozen=True)
class Spec:
    name: str
    effect: str
    signature: str
    description: str
    version: str = "1.0.0"
    kind: str = "tool"
    requires: tuple = ()
    dependencies: tuple = ()
    writes: bool = False
    observation: bool = False
    effect_aliases: tuple = ()
    category: str = "extensions"
    canonical: str = ""
    recovery_stage: str = "tool"
    evidence: str | None = None
    side_effects: tuple = ()
    output: str = ""


def effect_candidates(specs, effect, *, source=None):
    """Keep the registered read/write and observation contract even if unbound here."""
    rows = [s for s in specs if s["effect"] == effect or effect in s.get("effect_aliases", ())]
    if not rows:
        return []
    if source is None:
        # Built-ins are registered before user definitions. A preference for a
        # later provider must not turn a read-only request into a device write.
        source = rows[0]
    restricted = NON_REPEATABLE.intersection(source.get("side_effects", ()))
    return [row for row in rows
            if row["effect"] == source["effect"]
            and NON_REPEATABLE.intersection(row.get("side_effects", ())) == restricted
            and all(row.get(key, False) == source.get(key, False) for key in ("writes", "observation"))]


def substitute(value, bindings, *, skipped=()):
    if isinstance(value, dict):
        return {key: substitute(v, bindings, skipped=skipped) for key, v in value.items()}
    if isinstance(value, list):
        return [substitute(v, bindings, skipped=skipped) for v in value]
    if isinstance(value, tuple):
        return tuple(substitute(v, bindings, skipped=skipped) for v in value)
    if isinstance(value, str) and value.startswith("$"):
        if value.startswith("$$"):
            return value[1:]
        if value[1:].split(".", 1)[0] in skipped:
            return None
        item = bindings
        for key in value[1:].split("."):
            item = item[int(key)] if isinstance(item, (list, tuple)) else item[key]
            # Nested skills and recipe bindings bypass the top-level fact store.
            # Letting a null mask reach point_cloud would select the entire frame.
            if item is None and key in ("selected_mask", "selected_object"):
                raise ValueError(f"selection_unresolved: {value}")
        return item
    return value


class Catalog:
    def __init__(self):
        self.specs = {}
        self.handlers = {}
        self.input_signatures = {}
        self.definitions = {}
        self.pure = set()

    def register(self, name, effect=None, *, context=False, signature=None, description=None, replace=False, **meta):
        """Register a pure callable, or a handler whose first argument is the invocation."""
        def add(fn):
            if name in self.specs and not replace:
                raise ValueError(f"Duplicate tool registration: {name}")
            fields = {**contract(name, pure=not context, writes=meta.get("writes")), **meta}
            if fields["category"] not in CATEGORIES:
                raise ValueError(f"Unknown category: {fields['category']}")
            sig = inspect.signature(fn)
            if context:
                sig = sig.replace(parameters=list(sig.parameters.values())[1:])
            self.specs[name] = Spec(name, effect or name, signature or str(sig),
                                    description or inspect.getdoc(fn) or name, **fields)
            # The invocation adapter for pure functions accepts **kw even when
            # the underlying implementation requires specific inputs.
            self.input_signatures[name] = sig
            self.handlers[name] = fn if context else lambda ctx, **kw: fn(**kw)
            if context or fields.get("writes") or fields["side_effects"]:
                self.pure.discard(name)
            else:
                self.pure.add(name)
            return fn
        return add

    def _check_name(self, name):
        if (not isinstance(name, str) or not name.isidentifier() or name == "replan"
                or name in self.specs and name not in self.definitions):
            raise ValueError(f"Invalid or reserved tool name: {name}")

    def install(self, definition):
        if "expression" in definition:
            self._check_name(definition["name"])
            from harness.runtime.expressions import install
            install(self, deepcopy(definition))
            return self.specs[definition["name"]]
        return self.skill(definition)

    def skill(self, definition):
        body = deepcopy(definition)
        name = body["name"]
        self._check_name(name)
        if not isinstance(body["steps"], list) or not body["steps"]:
            raise ValueError("A skill requires a non-empty list of steps")
        dependencies = tuple(step["tool"] for step in body["steps"])
        for step in body["steps"]:
            if step["tool"] in ("create_tool", "create_skill", "publish_tool"):
                raise ValueError("Nested registration is not supported")
            condition = step.get("when")
            if condition is not None and (not isinstance(condition, dict)
                    or set(condition) != {"left", "op", "right"} or condition["op"] not in _COMPARISONS):
                raise ValueError("Invalid skill condition")
        # A later version must not turn its own dependency into a recursive call.
        todo, seen = list(dependencies), set()
        while todo:
            entry = todo.pop()
            if entry == name:
                raise ValueError("Recursive skill definition")
            if entry in self.specs and entry not in seen:
                seen.add(entry)
                todo.extend(self.specs[entry].dependencies)
                if body.get("observation") and self.specs[entry].writes:
                    raise ValueError("An observation cannot submit commands")
        if body.get("category", "extensions") not in CATEGORIES:
            raise ValueError("Unknown tool category")
        self.definitions[name] = body

        @self.register(name, body["effect"], kind="skill", context=True, replace=True,
                       category=body.get("category", "extensions"), recovery_stage="compute",
                       dependencies=dependencies, version=body["version"],
                       description=body.get("description", str(body["steps"])),
                       observation=body.get("observation", False))
        def compose(ctx, **args):
            from harness.validation.verification import gaps_of

            local = {"args": {**body.get("defaults", {}), **args}}
            skipped = set()
            result = None
            for step in body["steps"]:
                local["roles"] = ctx.cell.inventory.resolve_roles(step.get("roles"))
                condition = substitute(step.get("when"), local)
                key = step.get("as", step["tool"])
                if condition and not _COMPARISONS[condition["op"]](condition["left"], condition["right"]):
                    # A skipped step still owns a journal path on subsequent attempts.
                    ctx.child += 1
                    skipped.update((key, "last"))
                    local[key] = local["last"] = result = None
                    continue
                skipped.difference_update((key, "last"))
                result = ctx.call(step["tool"], **substitute(step.get("args", {}), local))
                local[key] = local["last"] = result
                # Never hide failed checks behind a later step or a custom output selector.
                gaps = gaps_of(result)
                if gaps:
                    # The outer skill is classified as a write. Surface failure of
                    # its read-only prerequisite so E can retry that observation.
                    if (getattr(ctx, "job", {}).get("steps") and ctx.session.resolve(name)["writes"]
                            and not ctx.session.resolve(step["tool"])["writes"]):
                        from harness.runtime.execution import QualityGap
                        raise QualityGap(f"{key}: {', '.join(gaps)}")
                    return dict(result, gaps=list(gaps), failed_step=key)
            return result if body.get("outputs") is None else substitute(body["outputs"], local, skipped=skipped)
        return self.specs[name]

    def search(self, query="", effect=None, *, category=None):
        return [s for s in self.specs.values()
                if (effect is None or effect == s.effect or effect in s.effect_aliases)
                and (category is None or category in (s.category, CATEGORIES[s.category]))
                and query.lower() in f"{s.name} {s.effect} {s.description}".lower()]

    def _closure(self, name):
        todo, seen = [name], {}
        while todo:
            key = todo.pop()
            if key in seen:
                continue
            entry = self.specs.get(key)
            seen[key] = entry
            if entry is not None:
                todo.extend(entry.dependencies)
        return seen

    def describe(self, name):
        return self._describe(name, self._closure(name))

    def _describe(self, name, dependencies):
        spec = self.specs[name]
        fields = asdict(spec)
        effects = {effect for entry in dependencies.values() if entry for effect in entry.side_effects}
        writes = any(entry and entry.writes for entry in dependencies.values())
        if writes:
            effects.add("device")
        fields.update(writes=writes, side_effects=tuple(sorted(effects)),
                      retry_safe=not writes and not effects.intersection(NON_REPEATABLE),
                      single_frame=name in SINGLE_FRAME_TOOLS, estimate=name in ESTIMATES, probe=name in PROBES)
        if not spec.effect_aliases:
            fields.pop("effect_aliases")
        return fields

    def effect_providers(self, inventory, *, effect=None, equivalent_to=None, backend=None, category=None):
        """Resolve an effect or a tool's contract on this cell without invoking any provider."""
        if (effect is None) == (equivalent_to is None):
            raise ValueError("Choose either effect or equivalent_to")
        source = None
        if equivalent_to is not None:
            source = self.resolve(equivalent_to, inventory, backend=backend)
            effect = source["effect"]
        matches, unbound = [], {}
        rows = [self.resolve(s.name, inventory, backend=backend) for s in self.search(effect=effect)]
        for row in effect_candidates(rows, effect, source=source):
            if category is not None and category not in (row["category"], CATEGORIES[row["category"]]):
                continue
            if row["bound"]:
                matches.append(row)
            else:
                unbound[row["name"]] = row["missing"]
        return dict(effect=effect, equivalent_to=equivalent_to, matches=matches, unbound=unbound)

    def compare_effects(self, source, target, query="", *, source_backend=None, target_backend=None, category=None):
        """Compare bound providers, preserving the observation and write contracts."""
        def providers(inventory, backend):
            groups = {}
            for spec in self.specs.values():
                row = self.resolve(spec.name, inventory, backend=backend)
                key = (spec.effect, row["writes"], spec.observation,
                       tuple(sorted(NON_REPEATABLE.intersection(row["side_effects"]))))
                groups.setdefault(key, {})[spec.name] = row["missing"]
            return groups

        origin = providers(source, source_backend)
        destination = providers(target, target_backend)
        names = {s.name for s in self.search(query, category=category)}
        rows = []
        for (effect, writes, observation, effects), tools in origin.items():
            active = [name for name, gaps in tools.items() if not gaps]
            if not active or names.isdisjoint(tools):
                continue
            options = destination[effect, writes, observation, effects]
            rows.append(dict(effect=effect, writes=writes, observation=observation, source_tools=active,
                             target_tools=[name for name, gaps in options.items() if not gaps],
                             unbound={name: gaps for name, gaps in options.items() if gaps}))
        missing = [row["effect"] for row in rows if not row["target_tools"]]
        return dict(source=source.platform, target=target.platform, scope="bindings",
                    matched=len(rows) - len(missing), missing_effects=missing, effects=rows)

    def resolve(self, name, inventory, *, backend=None):
        """Explain device bindings on demand. This is a query, never a startup gate."""
        dependencies = self._closure(name)
        devices, missing = {}, []
        for key, spec in dependencies.items():
            if spec is None:
                missing.append(key)
                continue
            for role in spec.requires:
                if role in ("simulation", "guarded_contact", "contact_preview"):
                    from harness.motion.contact_effects import providers
                    devices[role] = providers(inventory, backend, role)
                elif role == "wrist_camera":
                    arms = inventory.candidates("arm")
                    devices[role] = [c for c in inventory.candidates("camera")
                                     if inventory.devices[c].get("mounted_on") in arms]
                elif role == "direct_held":
                    devices[role] = direct_held_arms(inventory)
                elif role == "gripper":
                    devices[role] = inventory.candidates("arm", gripper=True)
                elif role == "kinematic_arm":
                    devices[role] = [arm for arm in inventory.candidates("arm")
                                     if inventory.devices[arm].get("kinematics")]
                elif role == "inter_arm":
                    arms = inventory.candidates("arm")
                    devices[role] = arms if inventory.inter_arm and len(arms) == 2 else []
                else:
                    devices[role] = inventory.candidates(role)
        missing += [role for role, pool in devices.items() if not pool]
        if dependencies.keys() & {"move_j", "move_l", "set_gripper_width"}:
            gap = inventory.dispatch_configuration_gap()
            if gap:
                missing.append(gap)
        # A user-defined expression/skill cannot supply contact sensing or a
        # physical scene model by merely declaring the same effect string.
        effect = self.specs[name].effect
        if effect == "contact_probe" and not ({"simulation", "guarded_contact"} & devices.keys()):
            missing.append("contact_provider")
        if effect == "preview_contacts" and "contact_preview" not in devices:
            missing.append("contact_preview")
        return {**self._describe(name, dependencies), "resources": devices,
                "missing": missing, "bound": not missing}
