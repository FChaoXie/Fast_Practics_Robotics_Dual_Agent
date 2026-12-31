from copy import deepcopy
from html.parser import HTMLParser
import unittest

from harness.runtime.cell import ROOT, Workcell, read_cell, read_json
from harness.runtime.journal import Journal
from harness.analysis.report import render
from harness.runtime.session import ToolSession


class Page(HTMLParser):
    """Collect visible text and tags without launching a browser."""

    def __init__(self, source):
        super().__init__()
        self.tags, self.words, self.resources = [], [], []
        self.feed(source)
        self.close()
        self.text = " ".join(self.words)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.resources.extend(v for k, v in attrs if k in ("src", "href"))

    def handle_data(self, data):
        self.words.append(data)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.journal = Journal(":memory:")
        self.addCleanup(self.journal.close)

    def page(self, job_id):
        inputs = (self.journal.load(job_id), self.journal.events(job_id),
                  self.journal.actions(job_id))
        before = deepcopy(inputs)
        html = render(*inputs)
        self.assertIn('<html lang="en">', html)
        self.assertIn("Task review", html)
        self.assertEqual(inputs, before)
        self.assertEqual(html, render(*inputs))
        page = Page(html)
        self.assertNotIn("script", page.tags)
        self.assertFalse(page.resources)
        return page

    def test_real_journal_with_recovery_and_measurement(self):
        with Workcell(*read_cell("replay")) as cell:
            result = ToolSession(cell, journal=self.journal).run_task(
                read_json(ROOT / "tasks" / "check_part_depth.json"))
        page = self.page(result.job_id)
        for word in [result.job_id, "SUCCEEDED", "Initial outline", "inspect", "fixed", "alternate",
                     "missing_depth", "Recovery", "0.40000", "100.0%", "Captures", "Tool and skill calls"]:
            self.assertIn(word, page.text)
        self.assertIn("details", page.tags)
        self.assertEqual(page.words.count("0.40000"), 1)  # multiple calls, one valid frame

    def test_completed_command_keeps_unverified_task_status(self):
        with Workcell(*read_cell("sim")) as cell:
            result = ToolSession(cell, journal=self.journal).run_task({
                "goal": "Verify the grasp",
                "steps": [{"tool": "set_gripper_width", "args": {"width_m": .016}}],
                "verification": {"id": "grasp"}
            })
        page = self.page(result.job_id)
        self.assertIn("REVIEW", page.text)
        self.assertIn("COMPLETED", page.text)
        self.assertIn("missing_grasp_observation", page.text)
        self.assertIn(result.actions[0]["id"], page.text)

    def test_revision_order_and_offline_escaping(self):
        payload = '</title><script>1</script><img src="external">'
        job = {"id": "abc", "status": "WAITING_INPUT", "task": {"goal": payload}}
        events = [{"kind": "start", "time": 100., "devices": [payload, "third", "fourth", "fifth"]},
                  {"kind": "plan", "version": 1, "plan": {"outline": ["Take the first image"]}},
                  {"kind": "failure", "error": payload},
                  {"kind": "plan", "version": 2, "reason": "Switch cameras",
                   "plan": {"outline": ["Capture another image"], "steps": [{"tool": payload}]}},
                  {"kind": "result", "time": 102.5}]
        page = Page(render(job, events, []))
        self.assertIn(payload, page.text)
        self.assertNotIn("script", page.tags)
        self.assertNotIn("img", page.tags)
        self.assertFalse(page.resources)
        self.assertIn("fifth", page.text)
        self.assertIn("2.500 s", page.text)
        self.assertLess(page.text.index("Take the first image"), page.text.index("Capture another image"))
        self.assertIn("Revised plan", page.text)

    def test_early_snapshot_without_any_events(self):
        page = Page(render({"id": "started", "status": "RUNNING"}, [], []))
        self.assertIn("RUNNING", page.text)
        self.assertIn("No events yet", page.text)

    def test_rejected_motion_and_prior_error_are_both_visible(self):
        events = [dict(kind="tool", seq=100, name="segment", output=dict(gaps=["target_not_found"])),
                  dict(kind="recovery", seq=101, strategy="refresh_input"),
                  dict(kind="failure", seq=102, error="controller_not_reached", step=dict(tool="probe_view"),
                       origin=dict(tool="move_l", action_id="original-id", dispatch_state="NOT_SENT")),
                  dict(kind="advice", seq=103, matched=True, text="<img>"),
                  dict(kind="result", seq=104, status="CANCELLED", reason="cancel")]
        page = Page(render({"id": "example", "status": "CANCELLED"}, events, []))
        for item in ("First deviation", "#100", "Last recorded blocker", "#102", "probe_view → move_l",
                     "original-id", "NOT_SENT", "Input refreshes", "Matched replies"):
            self.assertIn(item, page.text)
        self.assertNotIn("img", page.tags)


if __name__ == "__main__":
    unittest.main()
