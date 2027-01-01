"""Exercise the dashboard handler and SQLite protocol with no sockets or SDKs."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from harness import Journal, Workcell, read_cell
from harness.cli import parser
from harness.monitoring.dashboard import Dashboard, _Handler, _telemetry


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Journal(Path(tmp.name) / "Task #1.sqlite3")
        self.addCleanup(self.db.close)
        self.backend = Mock(spec=["close", "monitor_feedback", "monitor_rgb"])
        self.backend.monitor_feedback.return_value = {}
        self.cell = Workcell(*read_cell("piper"), backend=self.backend)
        self.session = SimpleNamespace(active_job_id="active", log=self.db)
        self.ui = Dashboard(self.db, self.cell, 8765, session=self.session)
        self.ui.url = "http://127.0.0.1:8765"
        self.job = dict(id="active", cell=self.cell.id, status="RUNNING", version=2,
                        task=dict(goal="Measure the part", budget=dict(requests=30, calls=120, human=3)),
                        requests=21, captures=2, position=1,
                        outline=["Use capture to observe the part"], completion_criteria=["A valid observation is available"],
                        steps=[{"tool": "capture", "args": {"camera": "fixed"}}])
        self.db.create(self.job)
        self.db.create(dict(self.job, id="older", version=1))
        self.db.create(dict(self.job, id="other", cell="other-cell"))

    def request(self, path, post=None, **overrides):
        """Pass HTTP/1.0 bytes through the real parser, header checks and handler."""
        method = "GET" if post is None else "POST"
        body = json.dumps(post).encode() if post is not None else b""
        headers = {"Host": "127.0.0.1:8765", "Sec-Fetch-Site": "same-origin"}
        if method == "POST":
            headers.update({"Origin": self.ui.url, "Content-Type": "application/json",
                            "Content-Length": str(len(body)), "X-FPMA-Token": self.ui.token})
        headers.update(overrides)
        raw = f"{method} {path} HTTP/1.0\r\n" + "".join(
            f"{k}: {v}\r\n" for k, v in headers.items() if v is not None) + "\r\n"
        response = BytesIO()
        conn = SimpleNamespace(makefile=lambda *args: BytesIO(raw.encode() + body),
                               sendall=response.write, settimeout=lambda timeout: None)
        _Handler(conn, ("127.0.0.1", 40000), SimpleNamespace(ui=self.ui))
        head, data = response.getvalue().split(b"\r\n\r\n", 1)
        lines = head.decode().split("\r\n")
        result = dict(line.split(": ", 1) for line in lines[1:])
        self.assertEqual(int(result["Content-Length"]), len(data))
        self.assertEqual(result["Cache-Control"], "no-store")
        return int(lines[0].split()[1]), result, data

    def submit(self, action, **kwargs):
        post = {"job": "active", "version": 2, "action": action, **kwargs}
        return self.request("/api/control", post)[0]

    def test_page_and_camera_stream_are_separate_and_local(self):
        code, headers, html = self.request("/")
        self.assertEqual(code, 200)
        self.assertIn(b'<html lang="en">', html)
        self.assertIn(b'Workcell monitor', html)
        self.assertIn(self.ui.token.encode(), html)
        self.assertNotIn(b"__TOKEN__", html)
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertEqual(self.request("/camera/fixed")[0], 404)
        self.ui.preview = Mock()
        self.ui.preview.jpeg.side_effect = {"fixed": b"jpeg-only", "left_wrist": None}.__getitem__
        code, headers, data = self.request("/camera/fixed")
        self.assertEqual((code, headers["Content-Type"], data), (200, "image/jpeg", b"jpeg-only"))
        self.assertEqual(self.request("/camera/left_wrist")[0], 204)
        self.assertEqual(self.request("/camera/unknown")[0], 404)
        for key, value in (("Host", "other-host"), ("Sec-Fetch-Site", "cross-site")):
            self.assertEqual(self.request("/camera/fixed", **{key: value})[0], 403)
        self.backend.monitor_rgb.assert_not_called()

    def test_state_is_station_scoped_and_excludes_pixels(self):
        self.db.event("active", "reasoning_request", round_instruction="Next step")
        self.db.event("active", "tool", result={"rgb": [[["private"]]], "depth": ["private"],
                      "headers": {"Authorization": "private"}, "frame_id": "f"})
        self.db.event("other", "tool", result="private")
        self.db.submit(self.cell.id, "active", "0", dict(device="left", operation="move_l"),
                       lambda: {"state": "IN_FLIGHT"})
        code, _, raw = self.request("/api/state")
        self.assertEqual(code, 200)
        self.assertNotIn(b"private", raw)
        self.assertNotIn(self.ui.token.encode(), raw)
        state = json.loads(raw)
        self.assertEqual([j["id"] for j in state["jobs"]], ["older", "active"])
        self.assertTrue(state["controls"])
        self.assertEqual(state["outstanding"], 1)
        task = state["task"]
        self.assertEqual(task["id"], "active")
        self.assertEqual(task["actions"][0]["state"], "IN_FLIGHT")
        self.assertEqual(task["severity"], "strict")
        self.assertEqual(task["budgets"]["requests"], {"used": 21, "limit": 30})
        self.assertIn("9 model requests remain", task["reminder"])
        self.assertIn("Finish promptly", task["reminder"])
        self.assertEqual(self.request("/api/state?job=other")[0], 404)
        state = json.loads(self.request("/api/state?job=older")[2])
        self.assertEqual(state["task"]["id"], "older")
        self.assertFalse(state["controls"])
        self.assertEqual(self.submit("cancel", job="older", version=1), 409)
        self.assertEqual(self.db.load("older")["signal"], "")

    def test_preview_and_journal_have_no_task_controls(self):
        self.ui.session = None
        self.assertEqual(self.ui.snapshot()["mode"], "journal")
        self.assertEqual(self.submit("pause"), 409)
        preview = Dashboard(self.db, self.cell, 8765, cameras=True)
        self.addCleanup(preview.preview.close)
        state = preview.snapshot()
        self.assertEqual(state["mode"], "preview")
        self.assertEqual([c["id"] for c in state["cameras"]], ["fixed", "left_wrist", "rear_wrist"])
        self.assertFalse(state["controls"])
        self.backend.monitor_rgb.assert_not_called()

    def test_waiting_question_is_complete_only_in_task_reason(self):
        question = ("请核对以下位置。\n\n" + "".join(
            f"  第{i}项，请确认目标和参照物之间的位置关系。\n" for i in range(80)
        ) + "\n最后，请选择左侧或右侧的目标？")
        self.db.save(dict(self.db.load("active"), status="WAITING_INPUT", question="q2", reason=question,
                          failure={"error": question, "api_key": "private"}, facts={"raw": "private"}))
        self.db.event("active", "plan", reason=question, steps=["private"])
        code, _, raw = self.request("/api/state")
        self.assertEqual(code, 200)
        state = json.loads(raw)
        task = state["task"]
        self.assertEqual(task["question"], "q2")
        self.assertEqual(task["reason"], question)
        self.assertEqual(task["failure"], {"error": question[:500]})
        self.assertEqual(task["events"][0]["reason"], question[:500])
        self.assertTrue(all("reason" not in item for item in state["jobs"]))
        self.assertNotIn(b"private", raw)

        self.db.save(dict(self.db.load("active"), status="FAILED", reason=question))
        self.assertEqual(json.loads(self.request("/api/state")[2])["task"]["reason"], question[:500])

    def test_waiting_reason_still_filters_inline_images_and_nested_payloads(self):
        image = "data:image/png;base64,private"
        for reason in (image, "问题说明\n" * 150 + image):
            with self.subTest(embedded=reason != image):
                self.db.save(dict(self.db.load("active"), status="WAITING_INPUT", question="q2", reason=reason))
                raw = self.request("/api/state")[2]
                self.assertNotIn(b"private", raw)
                self.assertEqual(json.loads(raw)["task"]["reason"], "…")
        self.db.save(dict(self.db.load("active"), status="WAITING_INPUT", question="q2",
                          reason={"message": "长" * 600, "headers": {"token": "private"}, "image": image}))
        self.assertEqual(self.ui.snapshot()["task"]["reason"], {"message": "长" * 500})

    def test_origin_token_and_content_type_required_for_control(self):
        post = dict(action="cancel", job="active", version=2)
        for key, value in (("Origin", None), ("Origin", "https://outside.invalid"),
                           ("X-FPMA-Token", "wrong"), ("Content-Type", "text/plain"),
                           ("Sec-Fetch-Site", "cross-site"), ("Host", "outside.invalid")):
            self.assertEqual(self.request("/api/control", post, **{key: value})[0], 403)
        self.assertEqual(self.submit("cancel", version=1), 409)
        self.assertEqual(self.submit("unlock"), 409)
        self.assertEqual(self.db.load("active")["signal"], "")

    def test_advise_requires_current_question_and_rejects_arbitrary_steps(self):
        self.db.save(dict(self.db.load("active"), status="WAITING_INPUT", question="q2"))
        self.assertEqual(self.submit("advise", text="Collect another observation", question="q1"), 409)
        self.assertEqual(self.submit("advise", text="/steps []", question="q2"), 409)
        self.assertEqual(self.submit("advise", text="Collect another observation", question="q2"), 200)
        self.assertEqual(self.submit("advise", text="/retry", question="q2"), 409)
        self.assertEqual(self.db.load("active")["advice"], "Collect another observation")

    def test_legacy_quota_question_uses_live_budget_no_duplicate_or_suffix_history(self):
        text = "The planning request budget is exhausted (80/80). Can you extend the request budget?"
        self.db.save(dict(self.db.load("active"), status="WAITING_INPUT", version=2, question="q", reason=text, clarification=text,
                          requests=80, limits=dict(requests=80, human=40, calls=1500), calls=1232, human=25,
                          main_rounds=40, expected_rounds=26, planning="model"))
        task = self.ui.snapshot()["task"]
        self.assertIsNone(task["rounds_limit"])
        self.assertIn("0 further main rounds", task["reminder"])
        self.assertNotIn("41 rounds", task["reminder"])
        self.assertEqual((task["severity"], task["effective_main_remaining"]), ("strict", 0))
        self.assertEqual(task["budget_blockers"], ("requests",))
        for bad in ("/extend -1", "/extend requests=2 requests=3", "/extend calls=2 human=0",
                    "/extend 10 and move", "/extend calls=2 captures=1", "/extend NaN"):
            self.assertEqual(self.submit("advise", text=bad, question="q"), 409)
            self.assertEqual(self.db.load("active")["limits"]["calls"], 1500)
        self.assertEqual(self.submit("advise", text="/extend 20", question="wrong"), 409)
        for _ in range(2):
            self.assertEqual(self.submit("advise", text="/extend 20", question="q"), 200)
        current = self.db.load("active")
        self.assertEqual(current["limits"]["requests"], 100)
        self.assertEqual(current["initial_budget"]["requests"], 30)
        self.assertEqual(current.get("human_advice", []), [])
        self.assertEqual(current["pending_extension"], "resume")
        self.assertEqual(current["human"], 25)
        self.assertEqual(len([e for e in self.db.events("active") if e["kind"] == "extend"]), 1)
        current = self.ui.snapshot()["task"]
        self.assertIn("20 model requests remain", current["reminder"])
        self.assertEqual(current["severity"], "strict")  # over the original estimate
        self.assertEqual(current["budget_blockers"], ())
        self.backend.monitor_rgb.assert_not_called()

    def test_extension_cannot_answer_a_different_human_question(self):
        self.db.save(dict(self.db.load("active"), status="WAITING_INPUT", question="q", clarification="Which part?",
                          reason="Which part?", requests=30))
        self.assertEqual(self.submit("advise", text="/extend requests=1", question="q"), 200)
        current = self.db.load("active")
        self.assertEqual(current["limits"]["requests"], 31)
        self.assertEqual(current["question"], "q")
        self.assertEqual(current["clarification"], "Which part?")
        self.assertNotIn("advice", current)
        self.assertNotIn("pending_extension", current)
        self.assertEqual(self.submit("advise", text="the first part", question="q"), 200)

    def test_pause_resume_cancel_only_signal_bound_session(self):
        self.assertEqual(self.submit("pause"), 200)
        self.assertEqual(self.db.load("active")["signal"], "pause")
        self.assertEqual(self.submit("resume"), 409)
        self.db.save(dict(self.db.load("active"), status="PAUSED"))
        self.ui.paused.set()
        self.assertEqual(self.submit("resume"), 200)
        self.assertTrue(self.ui.wake.is_set())
        self.assertEqual(self.submit("resume"), 409)
        self.assertEqual(self.submit("cancel"), 200)
        self.assertEqual(self.db.load("active")["signal"], "cancel")
        self.assertEqual(self.submit("pause"), 409)
        self.assertFalse(self.backend.mock_calls)

    def test_outstanding_action_disallows_resume(self):
        self.assertEqual(self.submit("pause"), 200)
        self.db.save(dict(self.db.load("active"), status="PAUSED"))
        self.ui.paused.set()
        self.db.submit(self.cell.id, "older", "0", dict(operation="move_j"),
                       lambda: {"state": "IN_FLIGHT"})
        self.assertEqual(self.submit("resume"), 409)
        self.assertFalse(self.ui.wake.is_set())

    @patch("harness.dashboard.time.time", return_value=100.)
    def test_telemetry_omits_stale_or_nonfinite_readings(self, clock):
        self.backend.monitor_feedback.return_value = {
            "get_joints": dict(sdk_timestamp=98., q_rad=[1.])}
        self.assertEqual(_telemetry(self.backend, "left"), dict(id="left", state="stale"))
        self.backend.monitor_feedback.return_value.update({
            "get_gripper_feedback": dict(sdk_timestamp=99.9, width_m=.018, effort_nm=.123)})
        self.assertEqual(_telemetry(self.backend, "left"),
                         dict(id="left", state="live", width=18., effort=.123))
        self.backend.monitor_feedback.return_value["get_joints"] = dict(sdk_timestamp=100., q_rad=[float("nan")])
        self.assertEqual(_telemetry(self.backend, "left")["state"], "error")

    def test_cli_camera_access_is_opt_in(self):
        cli = parser()
        self.assertFalse(cli.parse_args(["dashboard"]).cameras)
        self.assertTrue(cli.parse_args(["dashboard", "--cameras"]).cameras)
        for command in (["run", "--goal", "Measure"], ["resume", "abc"]):
            self.assertFalse(cli.parse_args(command).dashboard)
            args = cli.parse_args([*command, "--dashboard", "--dashboard-port", "8989"])
            self.assertTrue(args.dashboard)
            self.assertEqual(args.dashboard_port, 8989)

    def test_operator_pause_and_resume_do_not_reissue_completed_command(self):
        from concurrent.futures import ThreadPoolExecutor
        from harness import ToolSession
        with Workcell(*read_cell("sim")) as cell:
            session = ToolSession(cell, journal=self.db)
            ui = Dashboard(self.db, cell, 8765, session=session)
            task = dict(goal="Adjust the left gripper", steps=[
                dict(tool="set_gripper_width", args={"arm": "left", "width_m": .02}),
                dict(tool="get_gripper_feedback", args={"arm": "left"}, **{"as": "reading"})],
                verification=dict(id="equals", value="$reading.width_m", target=.02))
            original = cell.backend.call

            def pause_after_write(device, operation, **kwargs):
                result = original(device, operation, **kwargs)
                if operation == "set_gripper_width" and len(cell.backend.writes) == 1:
                    ui.control(dict(job=session.active_job_id, version=1, action="pause"))
                return result

            def resume():
                try:
                    self.assertTrue(ui.paused.wait(4))
                    info = ui.snapshot()
                    self.assertEqual(info["task"]["status"], "PAUSED")
                    self.assertTrue(info["resumable"])
                    ui.control(dict(job=info["task"]["id"], version=1, action="resume"))
                finally:
                    ui.wake.set()

            cell.backend.call = pause_after_write
            with ThreadPoolExecutor(max_workers=1) as pool:
                operator = pool.submit(resume)
                result = ui.run(task, None, {"advisor": None, "wait": True})
                operator.result()
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            self.assertEqual(len(result.actions), 1)
            self.assertEqual(len(cell.backend.writes), 1)
            self.assertFalse(ui.snapshot()["controls"])

    def test_explicit_feedback_and_browser_asset_contract(self):
        import re
        code, headers, html = self.request("/")
        self.assertEqual(code, 200)
        self.assertIn("img-src 'self' blob:", headers["Content-Security-Policy"])
        self.assertIn(self.ui.instance.encode(), html)
        self.assertIn(self.ui.instance.encode(), self.request("/api/state")[2])
        css, js = self.request("/app.css"), self.request("/app.js")
        self.assertEqual((css[0], js[0]), (200, 200))
        ids = set(re.findall(rb'id="([^"]+)"', html))
        references = set(re.findall(rb"(?:by|text|show|badge)\('([^']+)'", js[2]))
        self.assertFalse(references - ids)
        self.assertEqual(self.request("/../configs/piper.json")[0], 404)
