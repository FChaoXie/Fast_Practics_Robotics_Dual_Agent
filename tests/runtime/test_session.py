from tests.replies import human_choice
import tempfile
from pathlib import Path
import unittest

from harness import Journal, ToolSession, Workcell, read_cell, build_catalog, critic
from harness.runtime.cell import ROOT, read_json
from harness.cli import execute, load_task, parser
from harness.planner.planning import ModelPlanner
from tests.resilience.test_recovery import FaultBench, jaw_steps


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.db = Journal(self.root / "tasks.db")
        self.addCleanup(self.db.close)

    def session(self, platform="sim", **options):
        cell = Workcell(*read_cell(platform))
        self.addCleanup(cell.backend.close)
        return ToolSession(cell, journal=self.db, **options)

    def test_new_process_reacquires_arrays_and_retains_cursor(self):
        task = load_task("compare_regions")
        r = self.session("replay").run_task(task)
        self.assertEqual(r.status, "WAITING_INPUT")
        self.assertNotIn("rgb", r.facts["image"])
        s = self.session("replay")
        final = s.resume(r.job_id)
        self.assertEqual(final.status, "SUCCEEDED", final.reason)
        self.assertNotEqual(r.facts["image"]["frame_id"], final.facts["image"]["frame_id"])
        self.assertEqual(s.cell.backend.counts["fixed"], 2)
        self.assertEqual(self.db.load(r.job_id)["captures"], 2)

    def test_completed_step_prefix_reused_during_revision(self):
        s = self.session()
        bench = FaultBench(*read_cell("sim"))
        s.cell.backend = bench
        bench.bad_frames = 1
        steps = [dict(jaw_steps("left", .016)[0], step_id="adjust"),
                 dict(tool="measure", args=dict(camera="fixed"))]
        s.planner = ModelPlanner(lambda system, data: dict(probes=[dict(step_ref="adjust")], steps=steps, estimated_rounds=2,
                outline=["Adjust the opening with set_gripper_width and remeasure depth with measure"]))
        result = s.run_task(dict(goal="Observe changes in gripper width", verification={"id": "measured"}))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.version, 2)
        self.assertEqual(len(bench.writes), 1)
        plans = [e for e in self.db.events(result.job_id) if e["kind"] == "plan"]
        self.assertEqual([p["reused_steps"] for p in plans], [0, 1])

    def test_old_grasp_evidence_invalidated_by_new_command(self):
        s = self.session()
        s.cell.backend = FaultBench(*read_cell("sim"))
        s.cell.backend.holding = True
        r = s.run_task(dict(goal="Grasp", steps=[
            dict(tool="get_gripper_feedback", args={"arm": "left"}, **{"as":"old"}),
            jaw_steps("left", .04)[0]], verification={"id": "grasp", "value": "$old"}))
        self.assertEqual(r.status, "REVIEW")

    def test_local_catalog_is_independent_of_task_and_platform(self):
        s = self.session()
        catalog = s.catalog
        self.assertEqual(s.search(), self.session("replay").search())
        self.assertFalse(self.session("replay").resolve("move_relative")["bound"])
        self.assertTrue(s.resolve("rotate_relative")["writes"])
        self.assertFalse(s.resolve("preview")["writes"])
        for t in ["measure", "inspect", "preview"]:
            task = load_task(t)
            task.update(id="unseen", advice={"prefer": ["unrelated"]})
            result = s.run_task(task)
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            self.assertFalse(result.actions)
        self.assertEqual(len(s.cell.backend.writes), 0)
        self.assertEqual(len(catalog.search(effect="region_quality")), 2)

    def test_planner_can_request_feedback_and_use_prior_facts(self):
        inputs = []
        def model(prompt, data):
            inputs.append(data)
            if not data["history"]["facts"]:
                return dict(probes=[], outline=["Read joint angles with get_joints", "Verify the end effector pose with get_end_pose"],
                            estimated_rounds=2, steps=[dict(tool="get_joints"), dict(tool="replan")])
            return dict(probes=[], steps=[dict(tool="get_end_pose", args={"arm": "$get_joints.arm"})])
        s = self.session(planner=ModelPlanner(model))
        result = s.run_task(dict(goal="Inspect the same arm", verification={"id": "present", "value": "$get_end_pose.T_base_tcp"}))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(len(inputs), 2)
        self.assertEqual(inputs[1]["history"]["facts"]["get_joints"]["arm"], "left")
        self.assertEqual(result.version, 2)

    def test_one_shot_advice_reaches_r_and_does_not_verify_by_itself(self):
        def model(prompt, context):
            if not context["history"]["advice"]:
                return human_choice("Which camera?")
            return {"probes": [], "outline":["Use measure to read depth from the selected camera"], "estimated_rounds":2,
                    "steps": [{"tool":"measure","args":{"camera":context["history"]["advice"]}}]}
        s = self.session(planner=ModelPlanner(model))
        first = s.run_task(dict(goal="Measure", verification={"id": "measured"}))
        self.assertEqual(first.status, "WAITING_INPUT")
        self.db.advise(first.job_id, first.version, first.question_id, "fixed")
        last = s.resume(first.job_id)
        self.assertEqual(last.status, "SUCCEEDED", last.reason)
        self.assertEqual(last.facts["measure"]["camera"], "fixed")

    def test_versioned_critic_candidate_works_on_an_unseen_target(self):
        first = self.session("replay").run_task(load_task("check_part_depth"))
        definition = critic.analyze(self.db.events(first.job_id))["proposal"]
        critic.release(self.root, definition)
        s = self.session("replay", catalog=build_catalog(critic.load(self.root)))
        task = load_task("check_fixture_depth")
        task["advice"] = {"prefer":[definition["name"]]}
        result = s.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.facts["step1"]["measurement"]["camera"], "alternate")
        self.assertEqual(self.db.load(result.job_id)["steps"][0]["tool"], definition["name"])

    def test_compute_tool_is_portable(self):
        definition = read_json(ROOT / "examples/euclidean_distance.json")
        for platform in ("sim", "replay"):
            s = self.session(platform, catalog=build_catalog([definition]))
            self.assertEqual(s.call_tool("point_distance", a_m=[0,0,0], b_m=[0,3,4]), 5)
            self.assertFalse(s.resolve("point_distance")["writes"])

    def test_pause_resume_preserves_sim_state_and_cancel_does_not_repeat(self):
        s = self.session()
        @s.catalog.register("pause_here", context=True)
        def pause(ctx):
            ctx.session.log.signal(ctx.job["id"], "pause")
            return {}
        steps = jaw_steps("left", .016)
        task = dict(goal="Gripper width", steps=[steps[0], {"tool": "pause_here"}, steps[1]],
                    verification={"id":"equals","value":"$reading.width_m","target":.016})
        r = s.run_task(task)
        self.assertEqual(r.status, "PAUSED")
        resumed = self.session().resume(r.job_id)
        self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
        self.assertEqual(r.actions, resumed.actions)
        r = s.run_task(task)
        self.db.signal(r.job_id, "cancel")
        self.assertEqual(self.session().resume(r.job_id).status, "CANCELLED")

    def test_cli_frame_export_and_replay(self):
        import json
        def cli(*items):
            return execute(parser().parse_args(["--database",str(self.root/"cli.db"),*items]))
        frame = cli("call", "capture", "--save-frame", str(self.root/"pic.npz"))
        config = {"workcell_id":"other","platform":"replay",
                  "devices":[{"id":"desk", "kind":"camera","samples":["pic.npz"]}]}
        path = self.root/"replay.json"
        path.write_text(json.dumps(config))
        result = cli("run","--platform",str(path),"--task","measure")
        self.assertEqual(result.status, "SUCCEEDED")
        self.assertEqual(result.facts["step1"]["frame_id"],frame["frame_id"])
        self.assertEqual(cli("jobs")[0]["job_id"], result.job_id)
        report = self.root/"report.html"
        cli("report",result.job_id,str(report))
        self.assertIn("SUCCEEDED",report.read_text())
