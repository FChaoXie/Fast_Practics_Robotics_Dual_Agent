"""Compare independent choices with the same outcome contract and available inputs."""
from __future__ import annotations

from collections import defaultdict
from math import ceil, isfinite, sqrt
from statistics import mean, median

MIN_JOBS = 3
MODES = frozenset(("default", "text", "box_xyxy", "instance_ref"))


def _lower(passed, total):
    z = 1.96
    p = passed / total
    return (p + z*z/(2*total) - z*sqrt((p*(1-p)+z*z/(4*total))/total)) / (1+z*z/total)


def _passed(row):
    return row["outcome"] == "passed" and not row.get("reworked")


def _summarize(tool, mode, choices):
    known = [r for r in choices if r["outcome"] in ("passed", "failed")]
    successes = [r for r in known if _passed(r)]
    if len(known) < MIN_JOBS or not successes:
        return
    times = defaultdict(list)
    for row in successes:
        ms = row.get("elapsed_ms")
        if row.get("scene") and type(ms) in (float, int) and isfinite(ms) and ms >= 0:
            times[row["scene"]].append(ms)
    passed = len(successes)
    first = sum(not r.get("retries") for r in successes)
    return dict(tool=tool, mode=mode, passed=passed, tasks=len(known),
                first_pass=first, lower=_lower(passed, len(known)), first_lower=_lower(first, len(known)),
                unknown=len(choices)-len(known), reworked=sum(bool(r.get("reworked")) for r in known),
                retries=mean(r.get("retries", 0) for r in known),
                interventions=mean(r.get("interventions", 0) for r in known),
                requests=mean(r.get("requests", 0) for r in known),
                reported_tokens=mean(r.get("tokens", 0) for r in known) if all(
                    not r.get("requests") or r.get("tokens") for r in known) else None,
                times={scene: median(values) for scene, values in times.items()})


def select(rows, *, allowed, stage, effect, has_box=False, error=None):
    """Input rows must already be scoped to the same family, platform and compatible providers."""
    groups = defaultdict(dict)
    for r in sorted(rows, key=lambda row: row["seq"]):
        tool = allowed.get((r["canonical"], r["version"]))
        if (not tool or r["stage"] != stage or r["effect"] != effect
                or r.get("nested") or r.get("mixed") or r.get("criteria_changed")
                or r.get("writes") or r.get("has_box") is not has_box
                or r["role"] != ("recovery" if error else "first")
                or r.get("error") != error or r["variant"] not in MODES
                or r["variant"] == "box_xyxy" and not has_box):
            continue
        # The first choice is fixed before looking at its outcome. Never mine a later success.
        groups[tool, r["variant"]].setdefault(r["job_id"], r)
    ranked = [summary for (tool, mode), jobs in groups.items()
              if (summary := _summarize(tool, mode, list(jobs.values())))]
    if not ranked:
        return []
    common = set.intersection(*(set(r["times"]) for r in ranked)) if len(ranked) > 1 else set()
    for r in ranked:
        times = r.pop("times")
        paired = sorted(times[scene] for scene in common)
        r.update(paired=len(paired), p50_ms=median(paired) if paired else None,
                 p90_ms=paired[ceil(.9*len(paired))-1] if paired else None)

    comparable_tokens = all(r["reported_tokens"] is not None for r in ranked)

    def key(r):
        return (-r["lower"], -r["first_lower"], r["unknown"]/(r["unknown"]+r["tasks"]),
                r["reworked"]/r["tasks"], r["p50_ms"], r["p90_ms"], r["interventions"], r["retries"],
                r["requests"], r["reported_tokens"] if comparable_tokens else None)

    ranked.sort(key=key)
    if len(ranked) > 1 and key(ranked[0]) == key(ranked[1]):
        return []
    return ranked[:2]


def singleton(rows, allowed, *, stage, effect, error, has_box):
    """Separate cold-start evidence from the Wilson ranking. No tie breaking by event order."""
    methods = defaultdict(list)
    for row in rows:
        name = allowed.get((row["canonical"], row["version"]))
        if (not name or row["stage"] != stage or row["effect"] != effect
                or row.get("nested") or row.get("mixed") or row.get("criteria_changed")
                or row["role"] != ("recovery" if error else "first")
                or row.get("error") != error or row.get("has_box") is not has_box):
            continue
        methods[name, row["variant"]].append(row)
    candidates = []
    for (name, mode), group in methods.items():
        known = {r["job_id"] for r in group if r["outcome"] != "unknown"}
        if len(known) >= MIN_JOBS:
            # A formal tie must not fall through to an arbitrary singleton.
            return
        if (known and all(r["outcome"] != "failed" and not r.get("reworked")
                          and not r.get("interventions") and not r.get("retries") for r in group)):
            candidates.append((name, mode, len(known)))
    if len(candidates) == 1:
        return candidates[0]
