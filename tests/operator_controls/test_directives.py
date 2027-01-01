"""Operator priority across selection, replanning, nested execution and recovery."""
from tests.replies import human_choice
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import Mock

from harness import Journal, ToolSession, Workcell, read_cell
from harness.operator.directives import active_policy, conflict
from harness.operator.operator_commands import parse_command
from harness.operator.operator_parameters import apply_parameters
from harness.operator.parameter_policy import resolve_arguments
from harness.resilience.recovery import read_options
from harness.runtime.execution import Invocation, NotDispatched


class OperatorPriorities(TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        cell = Workcell(*read_cell("sim"))
        self.addCleanup(cell.backend.close)
        self.session = ToolSession(cell, journal=self.log)
        self.catalog = self.session.catalog
        self.calls = []

        @self.catalog.register("reader_a", "scan", observation=True)
        def first(camera=None):
            self.calls.append("reader_a")
            return {"ok": True}

        @self.catalog.register("reader_b", "scan", observation=True)
        def second(camera=None):
            self.calls.append("reader_b")
            return {"ok": True}

    def task(self, **policy):
        return dict(goal="Inspect the fixture", required_effects=["scan"],
                    constraints={"tool_policy": policy}, advice={"prefer": ["reader_a"]},
                    verification=dict(id="equals", value="$step1.ok", target=True))

    def test_local_effect_choice_precedes_preferences_and_reports_missing_provider(self):
        task = self.task(required_tools={"scan": "reader_b"})
        result = self.session.run_task(task)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.calls, ["reader_b"])
        task["constraints"]["tool_policy"]["required_tools"]["scan"] = "missing_reader"
        result = self.session.run_task(task)
        self.assertEqual(result.status, "WAITING_INPUT")
        self.assertIn("missing_reader", result.reason)
        self.assertEqual(self.calls, ["reader_b"])
        self.assertEqual(result.actions, ())

    def test_newest_matched_instruction_survives_reconnect_and_beats_a_conflicting_plan(self):
        advisor = Mock(spec=["plan"])
        advisor.plan.side_effect = [
            human_choice("Choose the scan method."),
            {"probes": [], "steps": [{"tool": "reader_a", "as": "step1"}]},
            {"probes": [], "steps": [{"tool": "reader_b", "as": "step1"}]},
        ]
        self.session.planner = advisor
        result = self.session.run_task(self.task(disabled_tools=["reader_b"]))
        self.assertFalse(self.log.advise(result.job_id, result.version, "old", "Use reader_a."))
        self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, "Use reader_b."))
        state = self.session.resume(result.job_id)
        self.assertEqual(state.status, "WAITING_INPUT", state.reason)
        self.assertIn("requires reader_b", state.reason)
        self.assertEqual(self.calls, [])
        self.assertTrue(self.log.advise(state.job_id, state.version, state.question_id, "Proceed."))
        resumed = ToolSession(self.session.cell, catalog=self.catalog, journal=self.log, planner=advisor)
        result = resumed.resume(state.job_id)
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual(self.calls, ["reader_b"])
        history = advisor.plan.call_args.args[-1]
        self.assertEqual(history["operator_tool_policy"], {"required_tools": {"scan": "reader_b"}})
        self.assertEqual([row["text"] for row in history["human_advice"]], ["Use reader_b.", "Proceed."])

    def test_alias_and_nested_and_dynamic_calls_cannot_escape_bans(self):
        job = self.session._create(self.task(disabled_tools=["set_width", "reader_a"]))
        self.session.create_skill(name="wrapped", effect="nested", steps=[{"tool": "grip", "args": {"width": .01}}])
        job["tool_aliases"] = {"renamed": "reader_a"}
        self.assertIn("disabled", conflict(self.catalog, job, "renamed"))
        self.assertIn("disabled", conflict(self.catalog, job, "wrapped", candidate=True))
        self.assertIsNone(conflict(self.catalog, job, "stop_motion"))
        with self.assertRaisesRegex(ValueError, "set_gripper_width is disabled"):
            Invocation(self.session, job, "v1/0").invoke("wrapped", {})
        self.assertFalse(self.session.cell.backend.writes)
        self.assertEqual(self.log.actions(job["id"]), [])
        self.assertEqual(job["failure_origin"]["path"], "v1/0.1")

    def test_explicit_one_shot_only_supersedes_provider_for_its_own_call(self):
        advisor = Mock(spec=["plan"])
        advisor.plan.return_value = human_choice("Choose a method.")
        self.session.planner = advisor
        result = self.session.run_task(self.task(disabled_tools=["reader_b"]))
        self.assertTrue(self.log.advise(result.job_id, result.version, result.question_id, "execute once reader_b"))
        state = self.session.follow(result.job_id, advisor=None, wait=False)
        self.assertEqual(self.calls, ["reader_b"])
        self.assertEqual(state.status, "WAITING_INPUT")
        job = self.log.load(state.job_id)
        self.assertNotIn("operator_scope", job)
        self.assertIn("disabled", conflict(self.catalog, job, "reader_b", path="v1/1"))
        job.update(operator_scope=dict(mode="once", named_tool="reader_b", version=job["version"], path="v1/1"))
        self.assertIn("disabled", conflict(self.catalog, job, "reader_b", path="v1/1.1"))
        self.assertIn("disabled", conflict(self.catalog, job, "reader_b", candidate=True))

    def test_confirmed_alias_remains_bound_to_one_delegation(self):
        job = dict(task=self.task(disabled_tools=["set_gripper_width"]), version=3,
                   operator_scope=dict(mode="once", named_tool="grip", version=3, path="v3/5"))
        self.assertIsNone(conflict(self.catalog, job, "grip", path="v3/5"))
        self.assertIsNone(conflict(self.catalog, job, "set_gripper_width", path="v3/5.1"))
        self.assertTrue(conflict(self.catalog, job, "set_gripper_width", path="v3/5.2"))
        self.assertTrue(conflict(self.catalog, dict(job, version=4), "set_gripper_width", path="v3/5.1"))

    def test_recovery_filters_both_planned_and_discovered_alternatives(self):
        step = dict(tool="reader_b", alternatives=["reader_a"])
        job = dict(task=self.task(required_tools={"scan": "reader_b"}), failure=dict(step=step))
        methods = list(read_options(self.session, job, step, "reader_b", {"camera": "fixed"}))
        self.assertEqual(methods, [("reader_b", {"camera": "fixed"})])
        self.assertNotIn("reader_a", job["read_methods_tried"])
        self.assertEqual(self.calls, [])

    def test_method_and_target_are_checked_again_after_substitution(self):
        rules = {"required_methods": {"segment": "box_xyxy"},
                 "required_targets": {"semantic_masks": "designated"}}
        job = self.session._create(self.task(**rules))
        for variant, target in (("text", "designated"), ("box_xyxy", "different")):
            self.assertTrue(conflict(self.catalog, job, "segment", target_id=target,
                                     candidate=True, variant=variant))
        self.assertIsNone(conflict(self.catalog, job, "segment", target_id="designated",
                                   candidate=True, variant="box_xyxy"))
        reader = Invocation(self.session, job, "v1/1", search_scope={"target_id": "designated"})
        with self.assertRaisesRegex(ValueError, "box_xyxy"):
            reader.invoke("segment", {"target": "designated", "box_xyxy": None})
        self.assertEqual(job.get("calls", 0), 0)
        self.assertEqual(self.log.actions(job["id"]), [])

    def test_target_label_cannot_disguise_wrong_literal_or_rebound_variable(self):
        job = self.session._create(self.task(required_targets={"semantic_masks": "new"}))
        job["search_vocabulary"]["targets"] = {"new": ["new description"]}
        def check(value, planning=False):
            return conflict(self.catalog, job, "segment", args={"target": value},
                            target_id="new", planning=planning)
        self.assertIn("matching target", check("prior"))
        self.assertIsNone(check("new description"))
        self.assertIsNone(check("$obj.target", planning=True))
        self.assertIn("matching target", check({"target": "prior"}))
        self.assertIn("matching target", check({"target_id": "new", "target": "prior"}))
        self.assertIsNone(check({"target": "new"}))

    def test_missing_named_tool_does_not_restore_previous_default(self):
        job = dict(task={}, human_advice=[{"text": "Use missing_reader for effect scan."}])
        reason = conflict(self.catalog, job, "reader_a")
        self.assertIn("missing_reader (not registered)", reason)
        self.assertIsNone(conflict(self.catalog, job, "get_workcell"))
        job["human_advice"].append({"text": "Use reader_b."})
        self.assertIsNone(conflict(self.catalog, job, "reader_b"))

    def test_direct_submission_cannot_hide_disabled_primitive(self):
        @self.catalog.register("direct_primitive", context=True, writes=True)
        def custom(ctx):
            return ctx.submit("left", "set_gripper_width", {"width_m": .02})
        job = self.session._create(self.task(disabled_tools=["grip"]))
        with self.assertRaisesRegex(NotDispatched, "set_gripper_width is disabled"):
            Invocation(self.session, job, "v1/0").invoke("direct_primitive", {})
        self.assertEqual(self.log.actions(job["id"]), [])
        self.assertFalse(self.session.cell.backend.writes)

    def test_correction_invalidates_only_affected_live_inputs_and_descendants(self):
        from harness.runtime.fact_store import FactStore
        from harness.operator.directives import invalidate_conflicts
        job = self.session._create(dict(goal="Check an observation"))
        store = FactStore(self.session, job)
        store.publish("reading", {"ok": True}, dict(tool="reader_a", target_id="old"), "v1/0")
        store.publish("derived", True, dict(tool="remember", args={"value": "$reading.ok"}), "v1/1", alias=True)
        store.publish("unrelated", {"ok": True}, dict(tool="get_workcell"), "v1/2")
        job.update(advice="Use reader_b.", human_advice=[{"text": "Use reader_b."}])
        invalidate_conflicts(store)
        self.assertEqual(set(job["facts"]), {"unrelated"})
        self.assertEqual(job["fact_nodes"]["reading"]["status"], "stale")
        self.assertEqual(job["fact_nodes"]["derived"]["status"], "stale")
        self.assertEqual(self.log.actions(job["id"]), [])

    def test_explicit_rules_merge_by_field_without_creating_confirmation_or_unrelated_authority(self):
        first = self.task(required_tools={"scan": "reader_a"}, required_targets={"scan": "prior"})
        answer = json.dumps({"tool_policy": {"required_tools": {"scan": "reader_b"},
                                            "required_targets": {"scan": "new"}}})
        self.assertIsNone(parse_command(answer))
        job = dict(task=first, human_advice=[{"text": answer, "status": "active"},
                                            {"text": "Do not use inspect."}])
        self.assertEqual(active_policy(self.catalog, job), {
            "required_tools": {"scan": "reader_b"}, "required_targets": {"scan": "new"},
            "disabled_tools": ["inspect"]})
        self.assertIsNone(conflict(self.catalog, job, "reader_b", target_id="new"))
        self.assertIn("disabled", conflict(self.catalog, job, "inspect_region"))
        self.assertIsNone(conflict(self.catalog, {"task": {}}, "inspect_region"))
        for bad in ('{"tool_policy":{"execute":true}}', '{"tool_policy":{"disabled_tools":["stop_motion"]}}',
                    '{"tool_policy":{"required_tools":{"scan":"reader_a"},"disabled_tools":["reader_a"]}}',
                    '{"tool_policy":{"required_tools":{"scan":"grip"},"disabled_tools":["set_width"]}}'):
            self.assertEqual(parse_command(bad)["mode"], "error")

    def test_ambiguous_prose_withholds_experience_and_does_not_create_a_binding(self):
        for text in ("Can I use reader_a?", "Do not use reader_b if no frame is available.",
                     "If no other reader works, use reader_a."):
            job = dict(task={}, human_advice=[dict(text=text, status="active")])
            before = deepcopy(job)
            self.assertIsNone(conflict(self.catalog, job, "reader_b"))
            self.assertTrue(conflict(self.catalog, job, "reader_b", candidate=True))
            self.assertEqual(job, before)

    def test_legacy_width_alias_does_not_override_confirmed_value(self):
        step = dict(tool="grip", args={"width": .01})
        job = dict(task={}, steps=[step], version=1, position=0, facts={})
        change = apply_parameters(self.session, job, step, "v1/0", {"width_m": .02}, review=True)
        self.assertEqual(change["changes"]["width_m"]["current"], .01)
        self.assertEqual(step["args"], {"width": .01})
        apply_parameters(self.session, job, step, "v1/0", change["values"], review=True, confirmation=change)
        self.assertEqual(resolve_arguments(self.session, job, "grip", {"width": .01}, "v1/0"),
                         {"width_m": .02})
        self.assertEqual(self.calls, [])

    def test_trial_preferences_and_sign_off_are_not_motion_bans(self):
        job = self.session._create(dict(goal="Locate the target"))
        job["human_advice"] = [dict(text=r"`probe_grasp` 试抓和\`probe_lift\` 试抬我并没有设置人工明确禁止；我是鼓励尝试的，"),
                               dict(text="是否保持或者松开夹爪由R推理的动作决定，最后的验收不一定必须人工验收")]
        self.assertNotIn("disabled_tools", active_policy(self.catalog, job))
        for name in ("probe_grasp", "probe_lift", "probe_alignment", "probe_view"):
            self.assertIsNone(conflict(self.catalog, job, name, args=dict(arm="left"), candidate=True))
        job["human_advice"].append(dict(text="禁止试抓。Do not use probe_lift."))
        self.assertEqual(active_policy(self.catalog, job)["disabled_tools"], ["probe_grasp", "probe_lift"])
        for name in ("probe_grasp", "probe_lift"):
            self.assertIn("disabled", conflict(self.catalog, job, name, candidate=True))

    def test_trial_repetition_is_specific_to_requested_trial_and_closure(self):
        job = self.session._create(dict(goal="Locate the target"))
        job["grasp_baselines"] = dict(left=dict(action_id="A"))
        job["human_advice"] = [dict(text="Do not repeat probe_lift.",
                                    gripper_binding=dict(arm="left", close_id="A"))]
        self.assertIsNone(conflict(self.catalog, job, "probe_grasp", candidate=True))
        self.assertIsNone(conflict(self.catalog, job, "probe_lift", candidate=True))
        job["grasp_baselines"]["left"]["lift_path"] = "v5/probe-1"
        self.assertIn("already executed", conflict(self.catalog, job, "probe_lift", candidate=True))
        self.assertIsNone(conflict(self.catalog, job, "probe_lift", path="v5/probe-1"))
        job["human_advice"][0]["text"] = "不要重复试抓。"
        self.assertIsNone(conflict(self.catalog, job, "probe_lift", candidate=True))
        self.assertIn("existing grasp", conflict(self.catalog, job, "probe_grasp", candidate=True))
        job["grasp_baselines"]["left"] = dict(action_id="B")
        self.assertIsNone(conflict(self.catalog, job, "probe_grasp", candidate=True))

    def test_built_in_candidate_keeps_its_arm_and_checks_child_bans(self):
        job = self.session._create(dict(goal="Transfer the sample"))
        job["grasp_baselines"] = dict(left=dict(action_id="A"))
        job["human_advice"] = [dict(text="Preserve the current gripper state.")]
        for tool, arm in (("probe_grasp", "rear"), ("probe_grasp", "$roles.observer"),
                          ("place_object", "left")):
            self.assertIsNone(conflict(self.catalog, job, tool, args=dict(arm=arm), candidate=True))
        self.assertTrue(conflict(self.catalog, job, "probe_grasp", args=dict(arm="left"), candidate=True))
        self.assertTrue(conflict(self.catalog, job, "set_gripper_width", args=dict(arm="left")))
        job["human_advice"].append(dict(text="Disable set_gripper_width."))
        self.assertIn("disabled", conflict(self.catalog, job, "place_object", args=dict(arm="left"), candidate=True))

    def test_migration_binds_executor_selected_trials_to_the_exact_old_receipt(self):
        from harness.planner.advice import reconcile_advice
        job = self.session._create(dict(goal="Transfer the sample"))
        job["human_advice"] = [dict(id="q", version=3, text="Preserve the current gripper state.")]
        def action(path, operation):
            return dict(path=path, id=path, state="COMPLETED", intent=dict(operation=operation, device="left"))
        reconcile_advice(job, [action("v2/probe-1.close.1", "set_gripper_width"),
                               action("v3/probe-2.lift.1", "move_l"),
                               action("v4/probe-3.close.1", "set_gripper_width")])
        self.assertEqual(job["human_advice"][0]["gripper_binding"],
                         dict(arm="left", close_id="v2/probe-1.close.1", lift_path="v3/probe-2"))
