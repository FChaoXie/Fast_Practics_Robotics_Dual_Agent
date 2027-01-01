"""Integration tests use only synthetic feedback, fixture wheels and in-memory journals."""
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import tempfile

import numpy as np

from tests.piper_fixture import read_test_cell
from harness import ToolSession, Workcell, Journal, read_cell
from harness.adapters.synthetic import Sim
from harness.runtime.cell import ROOT
from harness.registry.extensions import invoke_package
from harness.planner.planning import ModelPlanner
from harness.review import get_review
from harness.motion.kinematics import robot_fk


def stationary_feedback(device, streams, left_joints):
    """Keep the observer at model zero throughout each simulated left-arm motion."""
    now = time.time()
    joints = {"left": left_joints, "rear": [0.] * 6}[device]
    rows = {
        "get_arm_status": dict(ctrl_mode=1, motion_status=0, arm_status=0, faults=[]),
        "get_arm_drives": dict(enabled=[True] * 6, faults=[], packet_timestamps=[now] * 6),
        "get_joints": dict(q_rad=joints, packet_timestamps=[now] * 3),
        "get_joint_velocities": dict(qd_rad_s=[0.] * 6, packet_timestamps=[now] * 6),
    }
    return {name: dict(rows[name], sdk_timestamp=now) for name in streams}


class Autonomy(unittest.TestCase):
    def setUp(self):
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.session = ToolSession(self.cell, journal=self.db, library=Path(self.directory.name)/"lib")
        self.cell.config["packages"] = {"offline": True}

    def test_registered_templates_in_both_inventories(self):
        for platform in ("sim", "piper", "piper_left"):
            fake = Sim(*read_cell("sim"))
            with Workcell(*read_cell(platform), backend=fake) as cell:
                session = ToolSession(cell, journal=self.db)
                recipes = session.call_tool("list_tasks")
                self.assertEqual(len(recipes), 7)
                for task in recipes:
                    info = session.call_tool("describe_task", task=task)
                    self.assertIn("verification", info)
                    result = session.call_tool("run_recipe", task=task)
                    self.assertTrue(result["verified"], result)
                self.assertFalse(fake.writes)
                with self.assertRaises(LookupError):
                    session.call_tool("run_recipe", task="../configs/piper")

    def test_generate_when_missing_then_verify_and_review_locally(self):
        plan = Mock(return_value=dict(probes=[], outline=["Use measure to read and check the depth"], estimated_rounds=1,
                                      steps=[{"tool":"measure"}], verification={"id":"measured"}))
        self.session.planner = ModelPlanner(plan)
        review = Mock(return_value={"probes": [], "advice": "test"})
        self.session.review_model = review
        result = self.session.run("inspect part", wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertTrue(plan.call_args.args[1]["history"]["verification_required"])
        self.assertEqual(self.db.load(result.job_id)["requests"], 1)
        self.assertEqual(get_review(self.db,result.job_id)["state"],"LOCAL")
        self.session.resume(result.job_id)
        review.assert_not_called()
        self.assertIn("resources",plan.call_args.args[1]["catalog"][0])

    def test_missing_verification_from_advisor_without_reissue(self):
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = dict(probes=[], verification={"id":"equals", "value":"$feedback.width_m", "target":.023})
        steps = [dict(tool="set_gripper_width", args=dict(width_m=.023)),
                 {"tool":"get_gripper_feedback", "as":"feedback"}]
        r = self.session.run(dict(goal="open", steps=steps), advisor=advisor, wait=False)
        self.assertEqual(r.status,"SUCCEEDED",r.reason)
        advisor.plan.assert_called_once()
        self.assertEqual(len(r.actions),1)

    def test_model_cannot_replace_supplied_verdict(self):
        plan = Mock(return_value=dict(probes=[], outline=["Use measure to read and check the depth"], estimated_rounds=1,
                                      steps=[{"tool":"measure"}], verification={"id":"measured"}))
        self.session.planner = ModelPlanner(plan)
        r = self.session.run(dict(goal="grasp",verification=dict(id="grasp")),wait=False)
        self.assertEqual(r.status,"WAITING_INPUT",r.reason)
        self.assertEqual(self.db.load(r.job_id)["task"]["verification"],dict(id="grasp"))
        self.assertIsNone(get_review(self.db, r.job_id))

    def test_generated_verification_requires_real_evidence(self):
        for step, rule in [
            (dict(tool="remember", args=dict(name="ok", value=True)),
             dict(id="equals", value="$ok", target=True)),
            (dict(tool="set_gripper_width", args=dict(width_m=.01)),
             dict(id="present", value="$set_gripper_width")),
        ]:
            with self.subTest(step=step):
                step["step_id"] = "trial"
                candidate = (dict(step_ref="trial") if step["tool"] != "remember" else
                             dict(tool="probe_view", target_id="part", feature="center",
                                  expected_gain="New projection", verify="Measure part center",
                                  args=dict(camera="left_wrist", T_base_camera=np.eye(4).tolist())))
                plan = Mock(return_value=dict(probes=[candidate], outline=[f"Use {step['tool']} to record evidence for verification"],
                                              estimated_rounds=1, steps=[step], verification=rule))
                self.session.planner = ModelPlanner(plan)
                r = self.session.run("grasp", advisor=None, wait=False)
                self.assertEqual(r.status, "WAITING_INPUT", r.reason)
                self.assertIn("verification_requires_independent_observation", r.reason)

    def test_revision_after_open_can_close_again(self):
        close = dict(tool="set_gripper_width", args=dict(arm="left", width_m=.01))
        for field in ("as", "step_id"):
            with self.subTest(field=field):
                plan = Mock(side_effect=[
                    dict(probes=[dict(step_ref="first")], outline=["Cycle the gripper with set_gripper_width and verify the opening with get_gripper_feedback"],
                         estimated_rounds=2, steps=[{**close, "step_id":"first", field:"first"}, dict(tool="set_gripper_width",
                          args=dict(arm="left", width_m=.06)), dict(tool="replan")]),
                    dict(probes=[dict(step_ref="second")], steps=[{**close, "step_id":"second",field:"second"}, dict(tool="get_gripper_feedback", args=dict(arm="left"))])])
                self.session.planner = ModelPlanner(plan)
                r = self.session.run(dict(goal="close again", verification=dict(id="equals",
                                     value="$get_gripper_feedback.width_m", target=.01)), wait=False)
                self.assertEqual(r.status, "SUCCEEDED", r.reason)
                self.assertEqual([a["intent"]["args"]["width_m"] for a in r.actions], [.01,.06,.01])

    def test_resume_remembers_local_only(self):
        from harness.cli import execute, parser
        root = Path(self.directory.name)
        task = root/"task.json"
        task.write_text('{"goal":"read", "steps":[{"tool":"get_joints"}]}')
        args = ["--database", str(root/"test.db"), "--library", str(root/"library")]
        run = execute(parser().parse_args(args+["run","--task",str(task),"--planner","local","--once"]))
        self.assertEqual(run.status, "WAITING_INPUT")
        with patch("harness.cli.JsonModel", side_effect=AssertionError("unexpected model")):
            r = execute(parser().parse_args(args+["resume",run.job_id,"--once"]))
        self.assertEqual(r.status, "WAITING_INPUT")

    def test_probe_once_when_two_previews_repeat(self):
        step = dict(tool="preview_motion", args=dict(start=np.eye(4).tolist(),end=np.eye(4).tolist(),samples=2))
        probe = dict(tool="probe_view", args=dict(camera="left_wrist", T_base_camera=np.eye(4).tolist()))
        self.cell.backend.camera_mount = lambda camera: np.eye(4)
        r = self.session.run_task(dict(goal="test", scene="fixture", steps=[step,step],
                                       probes=[probe],verification={"id":"present","value":"$last_probe.frame_id"}))
        self.assertEqual(r.status,"SUCCEEDED",r.reason)
        events = self.db.events(r.job_id)
        self.assertEqual([e["probe"] for e in events if e["kind"]=="probe_selected"],["probe_view"])
        self.assertEqual(len(self.cell.backend.writes),1)
        self.assertFalse(any(e["kind"]=="reasoning_request" for e in events))

    def test_new_goal_not_suppressed(self):
        task = dict(goal="new", steps=[dict(tool="relative_pose", args=dict(T_base_tcp=np.eye(4).tolist(),
                        delta_m=[i,0,0])) for i in (.01,.02)],
                    probes=[dict(tool="probe_lift")],verification={"id":"present"})
        result = self.session.run_task(task)
        self.assertEqual(result.status,"SUCCEEDED",result.reason)
        self.assertFalse(result.actions)

    def test_reuse_identical_computations_by_requested_name(self):
        steps = [dict(tool="create_tool", args=dict(name=name, expression={"op":"mul","values":["$args.x",2]}))
                 for name in ["first_fn","second_fn"]]
        steps.append(dict(tool="second_fn",args=dict(x=2)))
        r=self.session.run_task(dict(goal="compute",steps=steps,verification=dict(id="equals",target=4)))
        self.assertEqual(r.status,"SUCCEEDED",r.reason)
        self.assertNotIn("second_fn",self.session.catalog.specs)
        self.assertTrue(any(e["kind"]=="tool_reuse" for e in self.db.events(r.job_id)))

    def test_no_package_urls_or_shell_input(self):
        for pkg in ("--target=/tmp/x", "https://example.test", "../wheel", "idna;pwd"):
            with self.assertRaises(ValueError):
                invoke_package(pkg,"idna:decode",offline=True)

    def test_offline_package_result_returns_to_model(self):
        # Pin the actual local 3.x fixture. Never resolve missing packages online.
        wheels = sorted((ROOT / ".vendor/wheels").glob("idna-3.*-py3-none-any.whl"))
        if not wheels:
            self.skipTest("optional offline idna 3.x wheel")
        self.cell.config["packages"] = {"offline": True}
        package = "idna==" + wheels[0].name.split("-")[1]
        plan=Mock(side_effect=[
            {"probes": [], "outline":["Use package_call to decode the domain name and check the output"], "estimated_rounds":2,
             "steps":[{"tool":"package_call","as":"out","args":dict(packages=[package],
                      entrypoint="idna:decode", args=["xn--bcher-kva.de"])}]},
            {"probes": [], "steps":[], "verification":dict(id="equals",value="$out.result",target="bücher.de")}])
        self.session.planner=ModelPlanner(plan)
        r=self.session.run("decode", wait=False)
        self.assertEqual(r.status,"SUCCEEDED",r.reason)
        self.assertEqual(plan.call_count,2)
        self.assertEqual(plan.call_args.args[1]["history"]["facts"]["out"]["result"],"bücher.de")
        self.assertFalse(r.actions)

    def test_nearby_only_uses_selected_pose(self):
        config,cal=read_test_cell("piper")
        spy=Mock(spec=["call","close"])
        q=[0.,3.,-2.8,0.,.5,0.]
        def reply(device,op,**kw):
            if op=="get_feedback":
                return stationary_feedback(device, kw["streams"], q)
            self.assertEqual(device, "left")
            return {"state":"COMPLETED"}
        spy.call.side_effect=reply
        with Workcell(config,cal,backend=spy) as cell:
            session=ToolSession(cell,journal=self.db)
            target=np.array(robot_fk(cell,"left",q)["T_base_tcp"])
            target[0,3]+=.005
            result=session.call_tool("move_l",arm="operator",T_base_tcp=target.tolist(),
                       nearby={"translation_tolerance_m":[.014,0,0],"samples":3})
            self.assertEqual(result["state"],"COMPLETED")
            self.assertEqual(sum(c.args[1]=="move_l" for c in spy.call.call_args_list), 1)
            self.assertEqual(spy.call.call_args.kwargs["speed_percent"],30)
            moved=np.array(spy.call.call_args.kwargs["T_base_tcp"])
            self.assertNotEqual(moved[0,3],target[0,3])
            np.testing.assert_allclose(moved[1:],target[1:])
            session.call_tool("set_gripper_width",arm="left",width_m=.015,grip_effort_mNm=800)
            self.assertEqual(spy.call.call_args.kwargs["effort_nm"],.8)

    def test_unqualified_feedback_reads_the_configured_operator(self):
        spy = Mock(spec=["call", "close"])
        spy.call.return_value = dict(q_rad=[0.] * 6)
        with Workcell(*read_cell("piper"), backend=spy) as cell:
            session = ToolSession(cell, journal=self.db)
            self.assertEqual(session.call_tool("get_joints")["arm"], "rear")
            self.assertEqual(session.call_tool("get_joints", arm="observer")["arm"], "left")
            self.assertEqual([c.args for c in spy.call.call_args_list],
                             [("rear", "get_joints"), ("left", "get_joints")])

    def test_feedback_completion_monitored_before_progress(self):
        cfg,cal=read_cell("piper")
        spy=Mock(spec=["call","close"])
        policy=dict(enabled=True, stable_samples=2,max_age_s=.25,timeout_s=.5,poll_s=.002,
                    max_speed_rad_s=.01,joint_tol_rad=.002)
        def response(device,name,**kw):
            if name=="move_j":
                return {"state":"IN_FLIGHT","sent_at_s":time.time()}
            if name=="get_joints":
                return dict(q_rad=[0.]*6)
            self.assertEqual(name,"get_feedback")
            return stationary_feedback(device, kw["streams"], [0.] * 6)
        spy.call.side_effect=response
        with Workcell(cfg,cal,backend=spy) as cell:
            session=ToolSession(cell,journal=self.db)
            result=session.run_task(dict(goal="observe",feedback_monitor=policy,
                     steps=[dict(tool="move_j",args=dict(arm="left",q_rad=[0.]*6)),
                            dict(tool="get_joints",args=dict(arm="left"))],
                     verification=dict(id="present",value="$get_joints.q_rad")))
            self.assertEqual(result.status,"SUCCEEDED",result.reason)
            self.assertEqual(result.actions[0]["state"],"COMPLETED")
            self.assertTrue(result.actions[0]["details"]["feedback"]["stable"])
            calls = spy.call.call_args_list
            self.assertEqual([c.args for c in calls[-4:]],
                             [("left", "move_j"), ("left", "get_feedback"),
                              ("left", "get_feedback"), ("left", "get_joints")])
            before = calls[:-4]
            self.assertEqual({c.args for c in before},
                             {("left", "get_feedback"), ("rear", "get_feedback")})
            for arm in ("left", "rear"):
                streams = {s for c in before if c.args[0] == arm for s in c.kwargs["streams"]}
                self.assertIn("get_joints", streams)
                self.assertIn("get_arm_status", streams)
                if arm == "rear":
                    self.assertIn("get_joint_velocities", streams)

    def test_explicit_empty_cannot_be_overridden_by_a_claim(self):
        result = self.session.call_tool("verify_grasp", feedback={"held": False},
                                        evidence={"held": True})
        self.assertIs(result["held"], False)
        self.assertEqual(result["gaps"], ["grasp_empty"])

    def test_no_lift_on_explicit_negative_and_no_reissue_when_recovering(self):
        from tests.resilience.test_recovery import FaultBench
        device = FaultBench(*read_cell("sim"))
        device.holding = False
        self.cell.backend = device
        steps = [{"tool":"grasp_object","args":{"arm":"left","width_m":0.}},
                 {"tool":"move_j","args":{"arm":"left","q_rad":[.1]*6}}]
        r=self.session.run(dict(goal="hold",steps=steps,verification={"id":"grasp"}),advisor=None,wait=False)
        self.assertEqual(r.status, "WAITING_INPUT")
        self.assertIn("grasp_empty",r.reason)
        self.assertEqual([op for _,op,_ in device.writes],["set_gripper_width"])

    def test_legacy_grasp_does_not_sample_pending_motion(self):
        original=self.cell.backend.call
        operations=[]
        def respond(arm,op,**args):
            operations.append(op)
            if op=="set_gripper_width":
                return {"state":"IN_FLIGHT"}
            return original(arm,op,**args)
        self.cell.backend.call=respond
        r=self.session.run_task(dict(goal="hold",steps=[{"tool":"grasp_object","args":{"width_m":0.}}]))
        self.assertEqual(r.status,"RECONCILE")
        self.assertEqual(operations,["set_gripper_width"])

    def test_only_selected_arm_checked_and_no_write_on_fault_or_limit(self):
        for case in ("controller_fault","joint_limits_exceeded","joint_step_exceeded"):
            config,cal=read_test_cell("piper")
            spy=Mock(spec=["call","close"])
            q=[0.,.5,-.8,0.,0.,0.]
            def reply(device,op,**kw):
                self.assertEqual(device,"left")
                self.assertEqual(op,"get_feedback")
                rows = stationary_feedback(device, kw["streams"], q)
                if case == "controller_fault" and "get_arm_status" in rows:
                    rows["get_arm_status"]["faults"] = [case]
                return rows
            spy.call.side_effect=reply
            with Workcell(config,cal,backend=spy) as cell:
                s=ToolSession(cell,journal=self.db)
                spy.call.assert_not_called()
                goal=[5. if case=="joint_limits_exceeded" else 1.,*q[1:]]
                task=dict(goal="test precommand",constraints={"trajectory":{"max_joint_step_rad":.05}},
                          steps=[{"tool":"move_j","args":dict(arm="operator",q_rad=goal)}])
                result=s.run(task,advisor=None,wait=False)
                self.assertEqual(result.status,"WAITING_INPUT", result.reason)
                self.assertIn(case,result.reason)
                self.assertFalse(result.actions)
                self.assertEqual({c.args[1] for c in spy.call.call_args_list},{"get_feedback"})

    def test_foreground_timeout_recovered_by_feedback_no_second_write(self):
        config,cal=read_cell("piper")
        spy=Mock(spec=["call","close"])
        q=[0.,.5,-.8,0.,0.,0.]
        def reply(device,op,**kw):
            if op=="get_feedback":
                return stationary_feedback(device, kw["streams"], q)
            self.assertEqual(device, "left")
            if op=="move_j":
                return {"state":"IN_FLIGHT", "sent_at_s":time.time()}
            return {"q_rad":q}
        spy.call.side_effect=reply
        with Workcell(config,cal,backend=spy) as cell:
            s=ToolSession(cell,journal=self.db)
            task=dict(goal="feedback", steps=[dict(tool="move_j",args={"arm":"left","q_rad":q}),
                      {"tool":"get_joints","args":{"arm":"left"}}],
                      verification=dict(id="near",target=q,value="$get_joints.q_rad",atol=.001))
            with patch("harness.action_feedback.confirm_action", side_effect=[
                {"state":"IN_FLIGHT","feedback":{"stable":False,"gaps":["feedback_timeout"]}},
                {"state":"COMPLETED","feedback":{"stable":True,"gaps":[]}}]):
                pending=s.run(task,advisor=None,wait=False)
                self.assertEqual(pending.status,"RECONCILE")
                result=s.follow(pending.job_id,advisor=None,wait=False)
            self.assertEqual(result.status,"SUCCEEDED",result.reason)
            self.assertEqual(sum(c.args[1]=="move_j" for c in spy.call.call_args_list),1)

    def test_recovery_model_cannot_sign_a_pending_receipt(self):
        from harness.resilience.supervision import Supervisor
        from harness.runtime.journal import ActionReceipt
        job = self.session._create({"goal": "diagnose"})
        model = Mock(return_value={"probes": [], "advice": "inspect feedback", "state":"COMPLETED",
                                   "steps":[{"tool":"move_j"}]})
        supervisor = Supervisor(self.session, advisor=ModelPlanner(model))
        def unresolved():
            return {"state": "IN_FLIGHT", "feedback": {"stable": False, "gaps":["feedback_timeout"]}}
        row = self.db.submit(self.cell.id, job["id"], "v1/0", {"operation":"move_j"}, unresolved)
        self.assertIsInstance(row, ActionReceipt)
        for _ in range(2):
            self.assertEqual(supervisor._diagnose_pending(job, row), "inspect feedback")
        model.assert_called_once()
        self.assertEqual(self.db.outstanding(self.cell.id)["state"], "IN_FLIGHT")
        self.assertFalse(self.cell.backend.writes)

    def test_strict_last_ten_rounds_and_no_duplicate_explicit_probe(self):
        from harness.planner.progress import reasoning
        for n, level in [(11, "normal"), (10,"strict"), (1,"strict")]:
            info = reasoning({"requests": 13-n, "task":{"budget":{"requests":12}}})
            self.assertEqual(info["remaining_including_current"], n)
            self.assertEqual(info["severity"], level)
            self.assertIn(f"At most {n-1} further main rounds", info["round_instruction"])
        step = dict(tool="preview_motion", args=dict(start=np.eye(4).tolist(),end=np.eye(4).tolist(),samples=2))
        probe = dict(tool="probe_view", args=dict(camera="left_wrist", T_base_camera=np.eye(4).tolist()))
        self.cell.backend.camera_mount = lambda camera: np.eye(4)
        r = self.session.run_task(dict(goal="test", steps=[step,step,probe],
                                  probes=[probe],verification={"id":"present","value":"$probe_view.frame_id"}))
        self.assertEqual(r.status,"SUCCEEDED",r.reason)
        self.assertEqual(len(self.cell.backend.writes),1)

    def test_adaptive_grasp_default_budget_and_explicit_budget(self):
        from examples.pick_place_offline import Bench, example_task
        for budget in ({}, {"calls":1}):
            self.cell.backend = Bench()
            self.cell.backend.fault = "empty_once"
            task = example_task(retry=True)
            task["budget"] = budget
            result = self.session.run_task(task)
            saved = self.db.load(result.job_id)
            self.assertEqual(saved["limits"]["requests"],3)
            if not budget:
                self.assertEqual(result.status, "SUCCEEDED", result.reason)
                self.assertGreater(saved["calls"],64)
            else:
                self.assertEqual(result.status, "WAITING_INPUT")
                self.assertEqual(saved["calls"],1)
                self.assertFalse(result.actions)

    def test_reused_tool_inside_new_skill(self):
        steps = [dict(tool="create_tool", args=dict(name=name, expression={"op":"mul","values":["$args.x",2]}))
                 for name in ["dbl","dbl_copy"]]
        steps += [dict(tool="create_skill", args=dict(name="composed",steps=[
                       dict(tool="dbl_copy",args=dict(x="$args.x"))],outputs="$dbl_copy")),
                  dict(tool="composed",args=dict(x=5))]
        r = self.session.run_task(dict(goal="compute",steps=steps,verification=dict(id="equals",target=10)))
        self.assertEqual(r.status,"SUCCEEDED",r.reason)
        self.assertEqual(self.session.resolve("composed")["dependencies"], ("dbl",))

    def test_verifiable_local_probe_avoids_one_more_model_request(self):
        step = dict(tool="preview_motion", args=dict(start=np.eye(4).tolist(), end=np.eye(4).tolist(),samples=2))
        probe = dict(tool="probe_view", args=dict(camera="left_wrist", T_base_camera=np.eye(4).tolist()))
        advisor = Mock(spec=["plan"])
        result = self.session.run(dict(goal="inspect", steps=[step, step, dict(tool="replan")],
                probes=[probe], verification={"id":"measured","value":"$last_probe"}), advisor=advisor, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertTrue(result.facts["last_probe"]["frame_id"])
        self.assertEqual(len(result.actions),1)
        advisor.plan.assert_not_called()

    def test_new_view_remeasures_prior_failed_quality_condition(self):
        original = self.cell.backend.call
        def capture(arm, op, **kwargs):
            result = original(arm,op,**kwargs)
            if op == "capture" and not self.cell.backend.writes:
                result["depth"][:] = .6
            return result
        self.cell.backend.call = capture
        criteria = dict(reference_m=.4, max_error_m=.001)
        steps = [dict(tool="measure", args=dict(camera="left_wrist",
                 selector={"lower":[200,0,0],"upper":[255,50,50]})),
                 dict(tool="check_quality",args=dict(measurement="$measure",criteria=criteria))]
        probe = dict(tool="probe_view",args=dict(camera="left_wrist",T_base_camera=np.eye(4).tolist()))
        result = self.session.run(dict(goal="quality",steps=steps,probes=[probe],
                        verification=dict(id="region_quality_v1",value="$measure",criteria=criteria)),
                        advisor=None,wait=False)
        self.assertEqual(result.status,"SUCCEEDED",result.reason)
        self.assertEqual(len(result.actions),1)
        self.assertGreaterEqual(self.cell.backend.counts["left_wrist"],4)
        self.assertNotIn("quality_hold", self.db.load(result.job_id))
