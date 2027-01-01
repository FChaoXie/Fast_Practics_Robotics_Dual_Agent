"""Offline fault injection for recovery accounting, causal routing and action replay."""
import unittest
from unittest.mock import Mock, patch

from harness import Journal, ToolSession, Workcell, read_cell
from harness.motion.action_feedback import MotionCheckGap
from harness.cli import _run_task, parser
from harness.planner.progress import BudgetSpent, charge_request, estimate, extend, reasoning
from harness.resilience.recovery import (common_prefix, keep_quality_check, make_failure, quality_satisfied,
                              repair_state, reserve_revision, resolve_incident)


class RecoveryAccounting(unittest.TestCase):
    def test_cli_and_paid_limit_are_independent(self):
        task = _run_task(parser().parse_args(["run", "--goal", "observe", "--max-rounds", "14",
                                              "--max-model-requests", "6"]))
        job = {"task": task}
        charge_request(job, "main")
        estimate(job, {"probes": [], "estimated_rounds": 10})
        for purpose in ("repair", "repair", "diagnosis", "review"):
            charge_request(job, purpose)
            info = reasoning(job)
            self.assertEqual((info["round"], info["remaining_including_current"], info["severity"]),
                             (1, 6 - job["requests"], "strict"))
            self.assertEqual(info["rounds_limit"], 14)
        charge_request(job, "main")
        estimate(job, {"probes": [], "estimated_rounds": 12})
        self.assertEqual(job["expected_rounds"], 12)
        with self.assertRaises(BudgetSpent) as exc:
            charge_request(job, "repair")
        self.assertEqual(exc.exception.key, "requests")
        self.assertEqual((job["requests"], job["main_rounds"]), (6, 2))

    def test_default_credit_is_finite_and_never_funds_a_normal_round(self):
        job = {"task": {}}
        for _ in range(3):
            charge_request(job, "main")
        for _ in range(15):
            charge_request(job, "repair")
        self.assertIsNone(reasoning(job)["rounds_limit"])
        self.assertEqual(reasoning(job)["effective_main_remaining"], 0)
        self.assertEqual((job["requests"], job["main_rounds"]), (18, 3))
        for purpose in ("repair", "main"):
            with self.assertRaises(BudgetSpent):
                charge_request(job, purpose)
        old = {"task": {}, "requests": 3, "limits": {"requests": 3}}
        with self.assertRaises(BudgetSpent):
            charge_request(old, "repair")

    def test_exhausted_repair_allowance_does_not_consume_unused_main_allowance(self):
        job = {"task": {}}
        for _ in range(15):
            charge_request(job, "repair")
        with self.assertRaises(BudgetSpent):
            charge_request(job, "repair")
        for _ in range(3):
            charge_request(job, "main")
        self.assertEqual(job["main_rounds"], 3)
        extend(job, "requests")
        charge_request(job, "repair")
        self.assertEqual(job["main_rounds"], 3)

    def test_round_hold_and_extension_do_not_raise_explicit_model_limit(self):
        job = {"task": {"budget": {"rounds": 1, "requests": 8}}}
        charge_request(job, "main")
        for _ in range(3):
            charge_request(job, "repair")
        with self.assertRaises(BudgetSpent) as exc:
            charge_request(job, "main")
        self.assertEqual(exc.exception.key, "rounds")
        self.assertEqual(job["requests"], 4)
        extend(job, "rounds")
        charge_request(job, "main")
        self.assertEqual((job["main_rounds"], job["limits"]["requests"]), (2, 8))


class IncidentTests(unittest.TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.session = ToolSession(self.cell, journal=self.log)
        self.catalog = self.session.catalog

    def test_independent_allowances_and_partial_resolution(self):
        job = self.session._create({"goal": "inspect"})
        failures = []
        for tool, target, stage in (("segment", "part", "vision"), ("segment", "slot", "vision"),
                                    ("mask_stats", "part", "geometry"), ("inspect_image", "part", "tool")):
            step = {"tool": tool, "target_id": target}
            job["failure"] = make_failure(job, self.catalog, step, "no_result", None)
            self.assertEqual(job["failure"]["recovery_stage"], stage)
            used, caps = repair_state(job, self.catalog)
            self.assertEqual((caps["total"], used["local"], used["model"]), (5, 0, 0))
            used["local"] += 1
            for _ in range(4):
                self.assertTrue(reserve_revision(job, self.catalog))
            self.assertFalse(reserve_revision(job, self.catalog))
            failures.append(job["failure"])
        self.log.save(job)
        job = self.log.load(job["id"])
        resolve_incident(job, failures[0]["step"])
        for index, failure in enumerate(failures):
            job["failure"] = failure
            self.assertEqual(reserve_revision(job, self.catalog), index == 0)

    def test_alternate_observations_share_the_incident_allowance(self):
        calls = []

        @self.catalog.register("read_signal", context=True, observation=True)
        def read(ctx, camera):
            calls.append(camera)
            return dict(gaps=["no_signal"])

        advisor = Mock(spec=["plan"])
        task = dict(goal="Observe", steps=[dict(tool="read_signal")], budget={"max_recoveries": 1})
        result = self.session.run(task, advisor=advisor, wait=False)
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0], calls[1])
        self.assertEqual(self.log.load(result.job_id)["repairs"]["tool"], dict(local=1, model=0))
        advisor.plan.assert_not_called()

    def test_stage_caps_and_legacy_limits_use_the_stricter_allowance(self):
        budget = dict(vision=0, geometry=2, tool=8, max_recoveries=7, replans=4)
        job = self.session._create(dict(goal="Observe", budget=budget))
        for tool, expected in (("segment", 0), ("mask_stats", 2), ("inspect_image", 4)):
            job["failure"] = make_failure(job, self.catalog, {"tool": tool}, "no_result", None)
            for _ in range(expected):
                self.assertTrue(reserve_revision(job, self.catalog))
            self.assertFalse(reserve_revision(job, self.catalog))
        self.assertEqual(repair_state(job, self.catalog)[1]["total"], 5)

    def test_invalid_argument_does_not_reacquire_from_another_camera(self):
        calls = []

        @self.catalog.register("read_invalid", context=True, observation=True)
        def read(ctx, camera):
            calls.append(camera)
            raise TypeError("missing selector")

        result = self.session.run(dict(goal="Measure", steps=[dict(tool="read_invalid")]),
                                  advisor=None, wait=False)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertEqual(len(calls), 1)

    def test_model_repeating_invalid_input_gets_no_second_identical_repair(self):
        compute = Mock(side_effect=ValueError("invalid argument"))
        self.catalog.register("reject")(compute)
        plan = dict(probes=[], steps=[dict(tool="reject", args={"input": 1})])
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = plan
        result = self.session.run(dict(goal="Check", **plan), advisor=advisor, wait=False)
        self.assertEqual(result.status, "WAITING_INPUT")
        advisor.plan.assert_called_once()
        compute.assert_called_once()

    def test_repair_after_deterministic_failure_requires_changed_method_or_input(self):
        compute = Mock(side_effect=ValueError("bad shape"))
        self.catalog.register("bad_shape")(compute)
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = dict(probes=[], steps=[{"tool": "get_joints"}])
        result = self.session.run({"goal": "Inspect", "steps": [{"tool": "bad_shape"}],
                                   "verification": {"id": "present", "value": "$get_joints.q_rad"}},
                                  advisor=advisor, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(compute.call_count, 1)
        history = advisor.plan.call_args.args[-1]
        self.assertTrue(history["failure"]["deterministic"])
        self.assertEqual(history["progress"]["request_kind"], "repair")
        self.assertEqual(history["progress"]["main_rounds"], 0)
        self.assertEqual(history["repairs"]["geometry"], {"local": 0, "model": 1})

    def test_five_model_revisions_then_human_without_main_round(self):
        self.catalog.register("inspect_part", context=True)(lambda ctx, angle: dict(gaps=["no_result"]))
        def attempt(i):
            return {"tool": "inspect_part", "target_id": "part", "args": {"angle": i}}
        advisor = Mock(spec=["plan"])
        advisor.plan.side_effect = [dict(probes=[], steps=[attempt(i)]) for i in range(1, 6)]
        task = dict(goal="Measure", steps=[attempt(0)], budget={"local_retries": 0})
        result = self.session.run(task, advisor=advisor, wait=False)
        self.assertEqual(result.status, "WAITING_INPUT")
        job = self.log.load(result.job_id)
        self.assertEqual((advisor.plan.call_count, job["requests"], job["main_rounds"]), (5, 5, 0))
        self.assertEqual(job["repairs"]["tool"], dict(local=0, model=5))
        self.assertEqual(job["human"], 1)
        self.assertFalse(result.actions)

    def test_model_budget_hold_preserves_the_next_repair_and_does_not_rerun_the_failure(self):
        read = Mock(return_value=dict(gaps=["no_signal"]))
        self.catalog.register("read_signal", context=True)(read)
        task = dict(goal="Observe", steps=[dict(tool="read_signal")],
                    budget={"requests": 0, "local_retries": 0},
                    verification={"id": "present", "value": "$get_joints.q_rad"})
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = dict(probes=[], steps=[dict(tool="get_joints")])
        blocked = self.session.run(task, advisor=advisor, wait=False)
        job = self.log.load(blocked.job_id)
        self.assertEqual(job["exhausted"], "requests")
        self.assertEqual(job["repairs"]["tool"], dict(local=0, model=0))
        advisor.plan.assert_not_called()
        self.assertTrue(self.log.advise(blocked.job_id, blocked.version, blocked.question_id, "/extend"))
        result = self.session.follow(blocked.job_id, advisor=advisor, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        read.assert_called_once()
        advisor.plan.assert_called_once()
        job = self.log.load(blocked.job_id)
        self.assertEqual((job["main_rounds"], job["requests"], job["replans"]), (0, 1, 1))

    def test_failure_leaf_routes_controller_wait_without_repeating_view_command(self):
        guard = Mock()
        guard.recheck.side_effect = MotionCheckGap("inter_arm_feedback:left:controller_not_reached")
        self.catalog.register("observe_surface", context=True, writes=True)(
            lambda ctx: ctx.call("move_l", arm="left", T_base_tcp=self.cell.backend.arms["left"]["T_base_tcp"]))
        advisor = Mock(spec=["plan"])
        task = dict(goal="Observe", steps=[dict(tool="observe_surface", target_id="part")])
        with patch("harness.execution.prepare", return_value=guard), patch(
                "harness.supervision.wait_for_controller", return_value=dict(
                    dispatch_ready=False, gaps=["controller_not_reached"])) as wait:
            result = self.session.run(task, advisor=advisor, wait=False)
        job = self.log.load(result.job_id)
        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(job["failure"]["recovery_stage"], "motion")
        self.assertEqual(job["failure"]["origin"]["tool"], "move_l")
        self.assertEqual(job["failure"]["origin"]["path"], "v1/0.1")
        self.assertEqual(job["repairs"], {"motion": dict(local=1, model=1)})
        self.assertEqual([a["state"] for a in result.actions], ["NOT_SENT"])
        guard.recheck.assert_called_once()
        wait.assert_called_once()
        self.assertFalse(self.cell.backend.writes)
        advisor.plan.assert_called_once()
        self.assertFalse(advisor.plan.call_args.args[-1]["recovery_review"]["can_retry_observation"])

    def test_only_confirmed_unsent_can_reenter_after_positive_feedback(self):
        guard = Mock()
        guard.recheck.side_effect = [MotionCheckGap("inter_arm_feedback:left:controller_not_reached"), None]
        task = dict(goal="Move", steps=[dict(tool="move_l", args=dict(arm="left",
                    T_base_tcp=self.cell.backend.arms["left"]["T_base_tcp"]))],
                    verification=dict(id="equals", value="$move_l.state", target="COMPLETED"))
        with patch("harness.execution.prepare", return_value=guard), patch(
                "harness.supervision.wait_for_controller", return_value=dict(dispatch_ready=True, gaps=[])):
            result = self.session.run(task, advisor=None, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual([a["state"] for a in result.actions], ["NOT_SENT", "COMPLETED"])
        self.assertEqual(guard.recheck.call_count, 2)
        self.assertEqual(len(self.cell.backend.writes), 1)

    def test_quality_gate_allows_observation_but_not_overwriting_its_input(self):
        measure = dict(tool="measure", args={"camera": "fixed"}, **{"as": "sample"})
        check = dict(tool="check_quality", args=dict(measurement="$sample", min_pixels=12))
        job = dict(quality_hold=check, sources={"sample": {"step": measure}})
        extra = dict(tool="get_joints")
        keep_quality_check(job, [extra, measure, check], 0, self.session)
        self.assertFalse(quality_satisfied(job, extra))
        self.assertTrue(quality_satisfied(job, check))
        for steps in ([extra], [{**extra, "as": "sample"}, check], [dict(tool="move_j"), check],
                      [extra, dict(tool="check_quality", args=dict(measurement="$sample", min_pixels=1))]):
            with self.assertRaisesRegex(ValueError, "cannot skip"):
                keep_quality_check(job, steps, 0, self.session)
        self.assertEqual(common_prefix([measure], [{**measure, "target_id": "other"}]), 0)
