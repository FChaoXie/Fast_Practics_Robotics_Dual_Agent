"""Exercise the durable dispatch boundary with callbacks and fresh Python processes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from harness.adapters.hardware import NotSent
from harness.runtime.cell import ROOT
from harness.runtime.journal import ActionInterrupted, Journal, Unresolved


def _worker(path, scenario):
    """Run in a separate interpreter, with no shared Python locks or SQLite handles."""
    journal = Journal(path)
    if scenario == "crash":
        # Terminate after reserving the action, before a receipt can be committed.
        journal.submit("A", "first", "0", {}, lambda: os._exit(29))
    else:
        result = {}
        for cell, job in [("A", "first"), ("A", "second"), ("B", "independent")]:
            try:
                result[job] = journal.submit(
                    cell, job, "0", {}, lambda: {"state": "COMPLETED"}
                ).state
            except Unresolved as exc:
                result[job] = [exc.receipt.action_id, exc.receipt.state]
        print(json.dumps(result))
    journal.close()


class JournalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "events.sqlite3"
        self.log = Journal(self.path)
        self.addCleanup(lambda: self.log.close())

    def restart(self):
        self.log.close()
        self.log = Journal(self.path)

    def child(self, scenario):
        return subprocess.run(
            [sys.executable, "-c",
             "import sys; from tests.runtime.test_journal import _worker; _worker(*sys.argv[1:])",
             str(self.path), scenario],
            cwd=ROOT, capture_output=True, text=True, timeout=20,
        )

    def test_second_process_sees_pending_intent_during_first_send(self):
        results = []

        def first_send():
            results.append(self.child("probe"))
            return {"state": "COMPLETED"}

        receipt = self.log.submit("A", "first", "0", {}, first_send)
        self.assertEqual(results[0].returncode, 0, results[0].stderr)
        blocked = [receipt.action_id, "PENDING"]
        self.assertEqual(json.loads(results[0].stdout), {
            "first": blocked, "second": blocked, "independent": "COMPLETED"})
        self.assertEqual(self.log.actions("second"), [])
        self.assertEqual(self.log.actions("first")[0]["state"], "COMPLETED")

    def test_abrupt_process_exit_requires_reconciliation_even_after_reopen(self):
        crashed = self.child("crash")
        self.assertEqual(crashed.returncode, 29, crashed.stderr)
        self.restart()
        pending, = self.log.actions("first")
        self.assertEqual(pending["state"], "PENDING")
        send = Mock(return_value={"state": "COMPLETED"})
        with self.assertRaises(Unresolved) as error:
            self.log.submit("A", "second", "0", {}, send)
        self.assertEqual(error.exception.receipt.action_id, pending["id"])
        send.assert_not_called()
        self.log.reconcile(pending["id"], "NOT_SENT", "operator", "no request in device log")
        self.restart()
        retry = self.log.submit("A", "first", "0", {}, send)
        send.assert_called_once_with()
        self.assertNotEqual(retry.action_id, pending["id"])
        self.assertEqual([a["state"] for a in self.log.actions("first")],
                         ["NOT_SENT", "COMPLETED"])

    def test_same_step_after_restart_reuses_receipt_and_later_step_can_run(self):
        send = Mock(return_value={"state": "COMPLETED", "sequence": 108})
        job = {"id": "first", "cell": "A", "version": 1, "cursor": 0}
        self.log.create(job)
        first = self.log.submit("A", "first", "1/0", {"device": "alpha"}, send)
        # Crash window between the durable receipt and the job checkpoint.
        self.restart()
        resumed = self.log.load("first")
        self.assertEqual(resumed["cursor"], 0)
        self.assertEqual(self.log.submit("A", "first", "1/0", {"device": "alpha"}, send),
                         first)
        send.assert_called_once_with()
        resumed["cursor"] += 1
        self.log.save(resumed)
        self.restart()
        self.assertEqual(self.log.load("first")["cursor"], 1)
        second = self.log.submit("A", "first", "1/1", {"device": "alpha"}, send)
        self.assertNotEqual(first.action_id, second.action_id)
        self.assertEqual(send.call_count, 2)
        self.assertEqual(len(self.log.events("first")), 2)

    def test_lost_receipt_survives_restart_and_advice_then_manual_confirmation(self):
        self.log.create({"id": "first", "cell": "A", "version": 3,
                         "status": "WAITING_INPUT", "question": "q1"})
        lost = Mock(side_effect=OSError("receipt lost"))
        with self.assertRaises(Unresolved) as error:
            self.log.submit("A", "first", "0", {}, lost)
        receipt = error.exception.receipt
        self.assertEqual(receipt.state, "UNKNOWN")
        self.assertIn("receipt lost", receipt.details["error"])
        self.restart()
        self.assertTrue(self.log.advise("first", 3, "q1", "Done"))
        self.log.signal("first", "resume")
        for job in ("first", "second"):
            with self.assertRaises(Unresolved) as pending:
                self.log.submit("A", job, "0", {}, lost)
            self.assertEqual(pending.exception.receipt, receipt)
        lost.assert_called_once_with()
        record = self.log.reconcile(receipt.action_id, "COMPLETED", "op7", "log #33")
        self.assertEqual(record["previous"], "UNKNOWN")
        self.restart()
        self.assertEqual(self.log.actions("first")[0]["details"]["reconciliation"], record)
        event = self.log.events("first")[-1]
        self.assertEqual((event["kind"], event["operator"], event["evidence"]),
                         ("reconcile", "op7", "log #33"))
        replay = self.log.submit("A", "first", "0", {}, lost)
        self.assertEqual((replay.action_id, replay.state), (receipt.action_id, "COMPLETED"))
        lost.assert_called_once_with()
        with self.assertRaises(LookupError):
            self.log.reconcile(receipt.action_id, "NOT_SENT", "op8", "conflicting reply")
        next_job = self.log.submit("A", "second", "0", {}, lambda: {"state": "COMPLETED"})
        self.assertEqual(next_job.state, "COMPLETED")

    def test_not_sent_is_audited_and_allows_another_attempt(self):
        for cell in ("exception", "receipt"):
            with self.subTest(cell=cell):
                first = (Mock(side_effect=NotSent("construction failed")) if cell == "exception"
                         else Mock(return_value={"state": "NOT_SENT", "error": "no target"}))
                result = self.log.submit(cell, cell, "step", {"candidate": 1}, first)
                self.assertEqual(result.state, "NOT_SENT")
                self.restart()
                success = self.log.submit(cell, cell, "step", {"candidate": 2},
                                          lambda: {"state": "COMPLETED"})
                self.assertNotEqual(result.action_id, success.action_id)
                self.assertEqual([(row["intent"]["candidate"], row["state"])
                                  for row in self.log.actions(cell)],
                                 [(1, "NOT_SENT"), (2, "COMPLETED")])

    def test_in_flight_preserves_dispatch_without_inferring_completion(self):
        send = Mock(return_value={"state": "IN_FLIGHT"})
        first = self.log.submit("A", "first", "0", {}, send)
        self.restart()
        self.assertEqual(self.log.submit("A", "first", "0", {}, send), first)
        self.assertEqual(first.state, "IN_FLIGHT")
        self.log.reconcile(first.action_id, "COMPLETED", "reviewer", "controller #14")
        final = self.log.submit("A", "first", "0", {}, send)
        self.assertEqual(final.state, "COMPLETED")
        send.assert_called_once_with()

    def test_interruption_is_terminal_nonrepeatable_and_preserves_stop_lock(self):
        for outcome in ("ABORTED", "PARTIAL"):
            with self.subTest(outcome=outcome):
                job = cell = outcome
                intent = {"operation": "move_j", "device": "left"}
                send = Mock(return_value={"state": "IN_FLIGHT", "sent_at_s": 2.})
                original = self.log.submit(cell, job, "v1/0", intent, send)
                stop = self.log.submit(cell, job, "stop", {"operation": "stop_motion"},
                                       lambda: {"state": "COMPLETED"})
                self.log.reconcile(original.action_id, outcome, "test", "Stopped before reaching the target")
                self.restart()
                interruption = self.log.interrupted_action(job)
                self.assertEqual(interruption.state, outcome)
                self.assertEqual(interruption.details["sent_at_s"], 2.)
                self.assertEqual(interruption.details["reconciliation"]["previous"], "IN_FLIGHT")
                self.assertIsNone(self.log.outstanding(cell))
                self.assertEqual(self.log.motion_lock(cell)["lock_id"], stop.action_id)
                self.log.unlock_motion(cell, stop.action_id, "test", "Stopped and verified")
                with self.assertRaises(ActionInterrupted):
                    self.log.submit(cell, job, "v1/0", intent, send)
                with self.assertRaises(LookupError):
                    self.log.reconcile(original.action_id, "NOT_SENT", "test", "Incorrect")
                send.assert_called_once_with()

    def test_checkpoint_edits_do_not_overwrite_external_control(self):
        self.log.create({"id": "first", "cell": "A", "version": 2,
                         "status": "WAITING_INPUT", "question": "q2"})
        local = self.log.load("first")
        other = Journal(self.path)
        self.addCleanup(other.close)
        other.signal("first", "pause")
        self.log.save(local)
        self.assertEqual(self.log.load("first")["signal"], "pause")
        self.assertFalse(other.advise("first", 1, "q2", "stale plan"))
        self.assertFalse(other.advise("first", 2, "q1", "stale question"))
        self.assertNotIn("advice", self.log.load("first"))
        self.assertTrue(other.advise("first", 2, "q2", "use second camera"))
        self.assertEqual(self.log.load("first")["advice"], "use second camera")
