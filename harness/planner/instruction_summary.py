"""Read-only, bounded projection of operator instruction outcomes for R and C."""
from collections import Counter
import re


_CLOSED = {"completed", "expired", "superseded", "revoked"}
_MISSING = {"pending", "uncertain", "unresolved"}
_STATES = _CLOSED | _MISSING | {"active", "applied"}


def records(job):
    """Use the clause ledger. Keep older answer-level records at their original granularity."""
    replies = {row["id"]: row for row in job.get("human_advice", ()) if row.get("id")}
    seen = set()
    for key, row in job.get("instruction_state", {}).items():
        identity = row.get("question") or key.rsplit("/", 1)[0]
        seen.add(identity)
        reply = replies.get(identity, {})
        status = row.get("status")
        # Search results and supersession can predate a ledger refresh.
        searched = row.get("scope") == "search" and reply.get("status") in ("applied", "unresolved")
        if status not in _CLOSED and (reply.get("status") in _CLOSED or searched):
            status = reply["status"]
        yield identity, dict(row, status=status if status in _STATES else "unknown",
                             last_search=reply.get("last_search") or row.get("last_search"))
    for identity, reply in replies.items():
        if identity not in seen:
            status = reply.get("status")
            yield identity, dict(reply, status=status if status in _STATES else "unknown",
                                 scope="search" if reply.get("search_hint") else "reply")


def _code(value):
    # Never forward free-form instructions, receipt payloads, or literal target descriptions.
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.:-]{1,64}", value):
        return value


def _entry(row):
    receipt = row.get("receipt") or {}
    gripper = row.get("gripper") or {}
    item = dict(scope=_code(row.get("scope")) or "unknown")
    if tool := _code(receipt.get("tool") or row.get("tool")):
        item["tool"] = tool
    elif kind := _code(receipt.get("kind") or row.get("kind")):
        item["kind"] = kind
    if arm := _code(receipt.get("device") or receipt.get("arm") or row.get("arm") or gripper.get("arm")):
        item["arm"] = arm
    if ref := _code(receipt.get("receipt_id") or receipt.get("action_id")):
        item["receipt_id"] = ref
    if row["status"] in _MISSING:
        item["status"] = row["status"]
        gaps = row.get("gaps") or receipt.get("gaps") or (row.get("last_search") or {}).get("gaps")
        if isinstance(gaps, (tuple, list)) and (codes := [gap for gap in gaps if _code(gap)]):
            item["gaps"] = codes[:2]
    return item


def summary(job):
    """Counts cover every clause. Recent outcomes are history, never action grants."""
    counts = Counter()
    result = {}
    for _, row in records(job):
        status = row["status"]
        counts[status] += 1
        if status in ("completed", "expired") and (row.get("receipt") or {}).get("remaining"):
            result["remaining_clauses"] = result.get("remaining_clauses", 0) + 1
        group = "unresolved" if status in _MISSING else status
        if group not in ("completed", "expired", "unresolved"):
            continue
        items = result.setdefault(group, [])
        entry = _entry(row)
        # One motion can end several preconditions in the same stage.
        # Keep one reference per scope and receipt so repeated prerequisites
        # cannot displace an unrelated budget or holding outcome.
        items[:] = [old for old in items if old != entry and not (
            group == "expired" and entry.get("receipt_id")
            and entry["receipt_id"] == old.get("receipt_id") and old["scope"] == entry["scope"])]
        items.append(entry)
        del items[:-4]
    if counts:
        result["counts"] = dict(counts)
    return result
