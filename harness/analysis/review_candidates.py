"""Validate declarative proposals against fixed, device-free fixtures."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from harness.analysis import critic
from harness.runtime.cell import Workcell, read_cell
from harness.runtime.journal import Journal, compact
from harness.validation.verification import gaps_of


# No code, downloads, external services, robot commands, or user-provided
# implementations in the automatic replay. Other skills stay unverified.
_REPLAY = {"capture", "measure", "measure_region", "check_quality", "inspect",
           "preview_view", "preview", "verify_grasp", "relative_pose", "look_at",
           "project", "deproject", "solve_fk", "mask_stats", "depth_stats"}
_FIELDS = {"name", "version", "effect", "description", "defaults", "observation",
           "steps", "outputs", "expression"}


def _replay(catalog, name, cases):
    from harness.runtime.session import ToolSession

    results = []
    for case in cases:
        config, calibration = read_cell("replay")
        if config["platform"] != "replay":
            raise ValueError("Replay fixture changed")
        with closing(Journal(":memory:")) as log, Workcell(config, calibration) as cell:
            session = ToolSession(cell, journal=log, catalog=catalog)
            outcome = session.call_tool(name, **case["args"])
            if "expect_gap" in case:
                passed = case["expect_gap"] in gaps_of(outcome)
            else:
                actual = compact(outcome)
                for field in case.get("path", []):
                    actual = actual[field]
                expected = case["expected"]
                passed = (not gaps_of(outcome) and
                          json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True))
            results.append({"case": len(results) + 1, "passed": passed})
    return results


def _fixtures():
    # Positive, negative, and changed target. E's normal verification is
    # intentionally not replaced by any assertion supplied by R.
    for camera, channel in [("alternate", 0), ("fixed", 0), ("alternate", 2)]:
        lower, upper = [0] * 3, [100] * 3
        lower[channel], upper[channel] = 150, 255
        args = dict(camera=camera, selector=dict(lower=lower, upper=upper),
                    criteria=dict(min_pixels=8, min_valid_fraction=.85))
        if camera == "fixed":
            yield dict(args=args, expect_gap="missing_depth")
        else:
            yield dict(args=args, path=["quality", "ok"], expected=True)


def validate(proposal, manifest, tests=None):
    """Return a versioned staging record, never a live catalog entry."""
    from harness.registry.tools import build_catalog

    if not isinstance(proposal, dict):
        return {"state": "QUARANTINED", "error": "expected a JSON definition"}
    body = {k: v for k, v in proposal.items() if k in _FIELDS}
    body.setdefault("version", "1.0.0")
    result = dict(definition=body, state="CANDIDATE", checks=[], dependencies={})
    try:
        if not all(isinstance(body.get(k), str) and body[k] for k in ("name", "effect", "version")):
            raise ValueError("Invalid proposal metadata")
        if set(proposal) - _FIELDS - {"tests"} or ("steps" in body) == ("expression" in body):
            raise ValueError("Only a declarative skill or numeric expression is supported")
        name = body["name"]
        catalog = build_catalog()
        spec = catalog.install(body)
        result["parent_version"] = manifest.get(name)
        if len(spec.dependencies) > 24 or "capture" in spec.dependencies:
            # Direct capture also supports saving files. Allow it only when
            # called by known observation handlers with fixed arguments.
            return dict(result, reason="requires independent scenario validation")
        dependencies = result["dependencies"]
        pending = list(spec.dependencies)
        while pending:
            key = pending.pop()
            if key in dependencies:
                continue
            dep = catalog.specs[key]
            dependencies[key] = dep.version
            if dep.writes or key not in _REPLAY:
                return dict(result, reason="requires independent scenario validation")
            if manifest.get(key) != dep.version:
                return dict(result, reason="foreground dependency unavailable or changed")
            pending.extend(dep.dependencies)
        fixtures = list(_fixtures()) if body == critic._inspection() else []
        supplied = proposal.get("tests") or tests or []
        if not isinstance(supplied, list) or len(supplied) > 12:
            raise ValueError("Invalid test cases")
        cases = fixtures + supplied
        if not cases:
            return dict(result, reason="no offline test cases")
        checks = _replay(catalog, name, cases)
        result.update(checks=checks, scope="replay", independent_cases=len(fixtures), tests=supplied)
        result["state"] = "VALIDATED" if all(c["passed"] for c in checks) else "QUARANTINED"
    except Exception as exc:
        result.update(state="QUARANTINED", error=type(exc).__name__)
    return result


def stage(db, job, proposals):
    """Insert immutable evidence once, retaining references from all source jobs."""
    ids = []
    for record in proposals:
        data = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
        key = hashlib.sha256(data.encode()).hexdigest()
        if key in ids:
            continue
        ids.append(key)
        db.execute("INSERT OR IGNORE INTO review_candidates(id,first_job,record) VALUES(?,?,?)",
                   (key, job, data))
    return ids


def activate_candidate(log, root, candidate_id):
    """Explicit operator action. Normal releases and rollbacks remain immutable."""
    from harness.registry.tools import build_catalog

    row = log.db.execute("SELECT record FROM review_candidates WHERE id=?", (candidate_id,)).fetchone()
    if not row:
        raise LookupError("Unknown review candidate")
    record = json.loads(row[0])
    if record["state"] != "VALIDATED":
        raise ValueError("Candidate has not passed offline validation")
    catalog = build_catalog(critic.load(root))
    for key, version in record["dependencies"].items():
        if catalog.specs[key].version != version:
            raise ValueError("Revalidate against the installed dependencies")
    catalog.install(record["definition"])
    return critic.release(root, record["definition"])


def deployment(root, definition):
    """Keep immutable validation evidence separate from mutable deployment state."""
    path = Path(root) / "releases.sqlite3"
    if not path.is_file() or not definition:
        return {"state": "UNPUBLISHED"}
    name, version = definition.get("name"), definition.get("version")
    with closing(sqlite3.connect(path)) as db:
        row = db.execute("SELECT body FROM skills WHERE name=? AND version=?", (name, version)).fetchone()
        if not row:
            return {"state": "UNPUBLISHED"}
        if json.loads(row[0]) != definition:
            return {"state": "VERSION_CONFLICT"}
        history = [r[0] for r in db.execute(
            "SELECT version FROM activations WHERE name=? ORDER BY rowid", (name,))]
    idx = history.index(version)
    rollback = history[idx-1] if idx else None
    if history[-1] == version:
        state = "ACTIVE"
    elif history[-1] in history[:idx]:
        state = "ROLLED_BACK"
    else:
        state = "SUPERSEDED"
    return dict(state=state, active_version=history[-1], rollback_version=rollback)
