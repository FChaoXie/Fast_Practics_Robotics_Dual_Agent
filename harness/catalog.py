"""Portable tool descriptions and declarative skills. No SDK instances live here."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import inspect
import operator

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


def effect_candidates(specs, effect, *, source=None):
    """Keep the registered read/write and observation contract even if unbound here."""
    rows = [s for s in specs if s["effect"] == effect or effect in s.get("effect_aliases", ())]
    if not rows:
        return []
    if source is None:
        # Built-ins are registered before user definitions. A preference for a
        # later provider must not turn a read-only request into a device write.
        source = rows[0]
    return [row for row in rows if row["effect"] == source["effect"] and all(
        row.get(key, False) == source.get(key, False) for key in ("writes", "observation"))]


def substitute(value, bindings, *, skipped=()):
    if isinstance(value, dict):
        return {key: substitute(v, bindings, skipped=skipped) for key, v in value.items()}
    if isinstance(value, list):
        return [substitute(v, bindings, skipped=skipped) for v in value]
    if isinstance(value, str) and value.startswith("$"):
        if value.startswith("$$"):
            return value[1:]
        if value[1:].split(".", 1)[0] in skipped:
            return None
        item = bindings
        for key in value[1:].split("."):
            item = item[int(key)] if isinstance(item, (list, tuple)) else item[key]
        return item
    return value


class Catalog:
    def __init__(self):
        self.specs = {}
        self.handlers = {}
        self.definitions = {}
        self.pure = set()

    def register(self, name, effect=None, *, context=False, signature=None, description=None, **meta):
        """Register a pure callable, or a handler whose first argument is the invocation."""
        def add(fn):
            sig = inspect.signature(fn)
            if context:
                sig = sig.replace(parameters=list(sig.parameters.values())[1:])
            self.specs[name] = Spec(name, effect or name, signature or str(sig),
                                    description or inspect.getdoc(fn) or name, **meta)
            self.handlers[name] = fn if context else lambda ctx, **kw: fn(**kw)
            if context:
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
            from .expressions import install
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
        self.definitions[name] = body

        @self.register(name, body["effect"], kind="skill", context=True,
                       dependencies=dependencies, version=body["version"],
                       description=body.get("description", str(body["steps"])),
                       observation=body.get("observation", False))
        def compose(ctx, **args):
            from .verification import gaps_of

            local = {"args": {**body.get("defaults", {}), **args}}
            skipped = set()
            result = None
            for step in body["steps"]:
                local["roles"] = ctx.cell.inventory.bind(step.get("roles", {}))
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
                        from .execution import QualityGap
                        raise QualityGap(f"{key}: {', '.join(gaps)}")
                    return dict(result, gaps=list(gaps), failed_step=key)
            return result if body.get("outputs") is None else substitute(body["outputs"], local, skipped=skipped)
        return self.specs[name]

    def search(self, query="", effect=None):
        return [s for s in self.specs.values()
                if (effect is None or effect == s.effect or effect in s.effect_aliases)
                and query.lower() in f"{s.name} {s.effect} {s.description}".lower()]

    def describe(self, name):
        spec = self.specs[name]
        fields = asdict(spec)
        if not spec.effect_aliases:
            fields.pop("effect_aliases")
        return fields

    def effect_providers(self, inventory, *, effect=None, equivalent_to=None, backend=None):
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
            if row["bound"]:
                matches.append(row)
            else:
                unbound[row["name"]] = row["missing"]
        return dict(effect=effect, equivalent_to=equivalent_to, matches=matches, unbound=unbound)

    def compare_effects(self, source, target, query="", *, source_backend=None, target_backend=None):
        """Compare bound providers, preserving the observation and write contracts."""
        def providers(inventory, backend):
            groups = {}
            for spec in self.specs.values():
                row = self.resolve(spec.name, inventory, backend=backend)
                key = (spec.effect, row["writes"], spec.observation)
                groups.setdefault(key, {})[spec.name] = row["missing"]
            return groups

        origin = providers(source, source_backend)
        destination = providers(target, target_backend)
        names = {s.name for s in self.search(query)}
        rows = []
        for (effect, writes, observation), tools in origin.items():
            active = [name for name, gaps in tools.items() if not gaps]
            if not active or names.isdisjoint(tools):
                continue
            options = destination[effect, writes, observation]
            rows.append(dict(effect=effect, writes=writes, observation=observation, source_tools=active,
                             target_tools=[name for name, gaps in options.items() if not gaps],
                             unbound={name: gaps for name, gaps in options.items() if gaps}))
        missing = [row["effect"] for row in rows if not row["target_tools"]]
        return dict(source=source.platform, target=target.platform, scope="bindings",
                    matched=len(rows) - len(missing), missing_effects=missing, effects=rows)

    def resolve(self, name, inventory, *, backend=None):
        """Explain device bindings on demand. This is a query, never a startup gate."""
        todo, visited, devices, writes, missing = [name], set(), {}, False, []
        while todo:
            key = todo.pop()
            if key in visited:
                continue
            visited.add(key)
            if key not in self.specs:
                missing.append(key)
                continue
            spec = self.specs[key]
            todo.extend(spec.dependencies)
            writes |= spec.writes
            for role in spec.requires:
                if role in ("simulation", "guarded_contact", "contact_preview"):
                    from .contact_effects import providers
                    devices[role] = providers(inventory, backend, role)
                elif role == "wrist_camera":
                    arms = inventory.candidates("arm")
                    devices[role] = [c for c in inventory.candidates("camera")
                                     if inventory.devices[c].get("mounted_on") in arms]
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
        # A user-defined expression/skill cannot supply contact sensing or a
        # physical scene model by merely declaring the same effect string.
        effect = self.specs[name].effect
        if effect == "contact_probe" and not ({"simulation", "guarded_contact"} & devices.keys()):
            missing.append("contact_provider")
        if effect == "preview_contacts" and "contact_preview" not in devices:
            missing.append("contact_preview")
        return {**self.describe(name), "writes": writes, "resources": devices,
                "missing": missing, "bound": not missing}
