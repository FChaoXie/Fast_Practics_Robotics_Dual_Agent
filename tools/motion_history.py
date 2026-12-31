"""Explain motion decisions offline from a read-only snapshot of an FPMA journal."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def _reading(seq, sample):
    fields = ("online", "enabled", "ctrl_mode", "mode_feed", "teach_status", "motion_status",
              "controller_reached", "stationary", "dispatch_ready", "arm_status", "err_code",
              "faults", "age_s", "qd_rad_s", "speed_rad_s", "moving_joints", "changed_joints",
              "stable_samples", "gaps")
    return dict(seq=seq, **{key: sample[key] for key in fields if key in sample})


def motion_history(database, job_id):
    """Never create tables, instantiate the hardware backend, or change a receipt."""
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone():
            raise LookupError(f"Unknown job: {job_id}")
        arms, previews, rejections, attempts = {}, [], {}, {}
        for seq, raw in db.execute("SELECT seq,event FROM events WHERE job=? ORDER BY seq", (job_id,)):
            event = json.loads(raw)
            kind, path = event.get("kind"), event.get("path")
            if kind == "tool" and event.get("name") in ("check_arm_status", "check_motion", "plan_nearby"):
                kind, report = event["name"], event.get("output") or {}
            else:
                report = event.get("report") or {}
            if kind in ("arm_status", "check_arm_status", "stationary_feedback", "controller_wait"):
                arm = report.get("arm") or event.get("arm")
                if not arm:
                    continue
                reading = _reading(seq, report)
                summary = arms.setdefault(arm, dict(first=reading, stationary_windows=0,
                                                    stationary_without_arrival=0))
                if kind == "stationary_feedback" and report.get("stable") is True:
                    reading["stationary"] = True
                    summary["stationary_windows"] += 1
                    if report.get("controller_reached") is False:
                        summary["stationary_without_arrival"] += 1
                summary["last"] = reading
                if report.get("controller_reached") is False:
                    summary.setdefault("first_not_reached_seq", seq)
            elif kind in ("check_motion", "plan_nearby", "motion_check", "nearby_search",
                          "gripper_collision_check") and report:
                previews.append(dict(seq=seq, path=path, source=kind, arm=report.get("arm"),
                                     reachable=report.get("reachable"), gaps=report.get("gaps"),
                                     min_distance_m=(report.get("inter_arm") or {}).get("min_distance_m")))
            elif kind == "inter_arm_recheck":
                rejections[path] = dict(reason=event.get("reason"), feedback={
                    arm: _reading(seq, row) for arm, row in event.get("feedback", {}).items()})
            elif kind == "action":
                receipt = event["receipt"]
                # On retry the journal archives an old NOT_SENT path. Its event path is immutable.
                attempts[receipt["action_id"]] = dict(seq=seq, initial_state=receipt["state"],
                                                      recheck=rejections.pop(receipt["path"], None))
        actions = []
        for uid, state, raw, details in db.execute(
                "SELECT id,state,intent,details FROM actions WHERE job=? ORDER BY rowid", (job_id,)):
            intent, result = json.loads(raw), json.loads(details)
            actions.append(dict(action_id=uid, arm=intent.get("device"), operation=intent.get("operation"),
                                state=state, error=result.get("error"), completion_confirmed=state == "COMPLETED",
                                **attempts.get(uid, {})))
        return dict(job=job_id, historical=True, arms=arms, previews=previews, actions=actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--database", type=Path, default=Path(__file__).resolve().parents[1] / "runs/tasks.sqlite3")
    args = parser.parse_args()
    try:
        report = motion_history(args.database, args.job)
    except (sqlite3.Error, LookupError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
