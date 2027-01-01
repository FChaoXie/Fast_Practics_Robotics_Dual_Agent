"""Offline end-to-end tests for shared recovery entry points and read contracts."""
from unittest import TestCase
from unittest.mock import Mock

from harness import Journal, ToolSession, Workcell, read_cell
from harness.resilience.recovery import can_repair, read_candidates, read_key


def sample(angle=0, output="reading"):
    return {"tool": "sample", "target_id": "part", "args": {"angle": angle}, "as": output}


class ReadPolicyTests(TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.session = ToolSession(self.cell, journal=self.log)
        self.catalog = self.session.catalog
        self.calls = []
        self.task = dict(goal="Count samples", steps=[sample()],
                         verification=dict(id="equals", value="$reading.count", target=4))

        @self.catalog.register("sample", "part_count", context=True)
        def read(ctx, angle):
            self.calls.append(("sample", angle))
            return dict(count=4) if angle == 5 else dict(gaps=["not_visible"])

    def stages(self, result):
        return [event["strategy"] for event in self.log.events(result.job_id) if event["kind"] == "recovery"]

    def test_nonblocking_model_repairs_locally_then_replans_with_the_same_incident(self):
        model = Mock(spec=["plan"])
        model.plan.side_effect = [dict(probes=[], steps=[sample()]), dict(probes=[], steps=[sample(5)])]
        self.session.planner = model
        result = self.session.run_task(self.task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.calls, [("sample", 0)] * 2 + [("sample", 5)])
        self.assertEqual(self.stages(result), ["local_refresh", "model_revision"])
        history = model.plan.call_args.args[-1]
        self.assertEqual(history["failure"]["read_attempts"], 2)
        self.assertEqual(history["failure"]["tool_request"]["tried"], ["sample"])
        self.assertEqual(history["repairs"]["tool"], dict(local=1, model=1))
        self.assertFalse(result.actions)

    def test_nonblocking_local_switch_checks_operational_and_output_contracts(self):
        def register(name, **metadata):
            @self.catalog.register(name, "part_count", context=True, **metadata)
            def read(ctx, angle):
                self.calls.append((name, angle))
                return dict(count=4)
        register("same", canonical="sample")
        register("wrapper", dependencies=("sample",))
        register("wrapped_alias", dependencies=("same",))
        register("bad_output", output="unrelated_measurement")
        register("unsafe_write", writes=True)
        register("incompatible_effects", side_effects=("filesystem",))
        register("unavailable", requires=("absent_capability",))
        register("other")
        self.catalog.register("missing_input", "part_count")(lambda angle, calibration: {})
        result = self.session.run_task(self.task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.calls, [("sample", 0)] * 2 + [("other", 0)])
        self.assertEqual(self.stages(result), ["local_refresh", "next_observation"])
        self.assertFalse(result.actions)

    def test_one_shot_does_not_activate_a_model_or_override_the_selected_reader(self):
        self.catalog.register("other", "part_count")(lambda angle: dict(count=4))
        self.task["constraints"] = dict(tool_policy=dict(required_tools=dict(part_count="sample")))
        result = self.session.run_task(self.task)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertEqual(self.calls, [("sample", 0)])
        self.assertFalse(self.stages(result))
        self.assertEqual(self.session.call_tool("sample", angle=0), dict(gaps=["not_visible"]))
        self.assertEqual(len(self.calls), 2)

    def test_camera_free_observation_preserves_the_declared_signature(self):
        self.catalog.register("pressure", observation=True)(lambda port: dict(count=port))
        self.task["steps"] = [{"tool": "pressure", "args": {"port": 4}, "as": "reading"}]
        result = self.session.run(self.task, wait=False, advisor=None)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(result.facts["reading"], {"count": 4})

    def test_repeated_model_answer_rejected_before_third_read_then_corrected(self):
        advisor = Mock(spec=["plan"])
        advisor.plan.side_effect = [dict(probes=[], steps=[sample(output="alias")]), dict(probes=[], steps=[sample(5)])]
        result = self.session.run(self.task, advisor=advisor, wait=False)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.calls, [("sample", 0)] * 2 + [("sample", 5)])
        self.assertEqual(self.stages(result), ["local_refresh", "model_revision", "model_revision"])
        self.assertEqual(advisor.plan.call_args.args[-1]["failure"]["unchanged_plans"], 1)

    def test_repeating_plans_are_bounded_and_ask_once(self):
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = dict(probes=[], steps=[sample()])
        self.task["budget"] = dict(local_retries=4, replans=5)
        result = self.session.run(self.task, advisor=advisor, wait=False)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertEqual(self.calls, [("sample", 0)] * 2)
        self.assertEqual(self.stages(result), ["local_refresh", "model_revision", "model_revision", "human"])
        self.assertEqual(self.log.load(result.job_id)["human"], 1)
        self.assertFalse(result.actions)

    def test_new_fact_versions_change_the_input_even_under_the_same_name(self):
        job = self.session._create(self.task)
        step = sample("$sensor.angle")
        key = read_key(self.session, job, step)
        self.assertEqual(key, read_key(self.session, job, sample("$sensor.angle", "renamed")))
        job["fact_versions"] = {"sensor": 2}
        self.assertNotEqual(key, read_key(self.session, job, step))
        self.assertIsNone(read_key(self.session, job, dict(tool="set_gripper_width")))
        self.assertFalse(list(read_candidates(self.session, job, {}, "set_gripper_width", {})))

    def test_total_and_kind_limits_and_explicit_nonblocking_local_budget(self):
        caps = dict(local=1, model=2, total=2)
        self.assertFalse(can_repair(dict(local=1, model=0), caps, "local"))
        self.assertTrue(can_repair(dict(local=1, model=0), caps, "model"))
        self.assertFalse(can_repair(dict(local=1, model=1), caps, "model"))
        result = self.session.run_task(dict(self.task, budget=dict(local_retries=1)))
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertEqual(self.calls, [("sample", 0)] * 2)
        self.assertEqual(self.stages(result), ["local_refresh", "human"])

    def test_nonblocking_reads_collect_only_unaffected_siblings_before_a_write(self):
        self.task["steps"].extend([dict(tool="sample", args=dict(angle="$reading.angle"), **{"as": "blocked"}),
                                   sample(5, "other"), dict(tool="set_gripper_width", args=dict(arm="left", width_m=.02)),
                                   sample(6, "after")])
        result = self.session.run_task(self.task)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertEqual(self.calls, [("sample", 0), ("sample", 5)])
        self.assertFalse(result.actions)
        job = self.log.load(result.job_id)
        diagnostic = job["failure"]["independent_observations"]
        self.assertIn("other", diagnostic["successes"])
        self.assertIn("missing_dependency", diagnostic["failures"][0]["error"])
        self.assertFalse(job["facts"])
        self.assertEqual(job["position"], 0)

    def test_planner_sees_sibling_reads_without_advancing_the_plan(self):
        self.task["steps"].append(sample(5, "other"))
        model = Mock(spec=["plan"])
        model.plan.side_effect = [dict(probes=[], steps=self.task["steps"]), dict(probes=[], steps=[sample(5)])]
        self.session.planner = model
        result = self.session.run_task(self.task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        history = model.plan.call_args.args[-1]
        diag = history["failure"]["independent_observations"]
        self.assertEqual(diag["successes"]["other"]["result"]["count"], 4)
        self.assertNotIn("other", history["facts"])
        self.assertEqual(self.calls, [("sample", 0), ("sample", 0), ("sample", 5), ("sample", 5)])
