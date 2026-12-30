from copy import deepcopy
from html.parser import HTMLParser
import unittest

from harness.cell import ROOT, Workcell, read_cell, read_json
from harness.journal import Journal
from harness.report import render
from harness.session import ToolSession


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
        for word in [result.job_id, "SUCCEEDED", "首轮大纲", "inspect", "fixed", "alternate",
                     "missing_depth", "恢复", "0.40000", "100.0%", "采集次数", "工具与技能调用"]:
            self.assertIn(word, page.text)
        self.assertIn("details", page.tags)
        self.assertEqual(page.words.count("0.40000"), 1)  # multiple calls, one valid frame

    def test_completed_command_keeps_unverified_task_status(self):
        with Workcell(*read_cell("sim")) as cell:
            result = ToolSession(cell, journal=self.journal).run_task({
                "goal": "夹持确认",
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
                  {"kind": "plan", "version": 1, "plan": {"outline": ["先拍摄"]}},
                  {"kind": "failure", "error": payload},
                  {"kind": "plan", "version": 2, "reason": "换相机",
                   "plan": {"outline": ["补拍"], "steps": [{"tool": payload}]}},
                  {"kind": "result", "time": 102.5}]
        page = Page(render(job, events, []))
        self.assertIn(payload, page.text)
        self.assertNotIn("script", page.tags)
        self.assertNotIn("img", page.tags)
        self.assertFalse(page.resources)
        self.assertIn("fifth", page.text)
        self.assertIn("2.500 s", page.text)
        self.assertLess(page.text.index("先拍摄"), page.text.index("补拍"))
        self.assertIn("计划修订", page.text)

    def test_early_snapshot_without_any_events(self):
        page = Page(render({"id": "started", "status": "RUNNING"}, [], []))
        self.assertIn("RUNNING", page.text)
        self.assertIn("当前没有事件", page.text)


if __name__ == "__main__":
    unittest.main()
