"""Operator policy regression tests using isolated snapshots and no devices."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from harness import Workcell, build_catalog, read_cell
from harness.motion.action_feedback import policy_for
from harness.operator.operator_parameters import apply_parameters
from harness.operator.parameter_policy import (active_feedback, commit_workcell, consume_once, finish_step,
                                      load_workcell, resolve_arguments)


class ParameterPolicyTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.cell = Workcell(*read_cell("piper"), backend=object())
        self.session = SimpleNamespace(cell=self.cell, library=Path(root.name), catalog=build_catalog())
        self.path = "v1/0"
        self.step = dict(tool="segment", target_id="part", args=dict(frame="$scene", target="part", threshold=.7))
        self.job = dict(id="test", position=0, version=1, task={}, steps=[self.step], facts={})

    def edit(self, values, scope="auto"):
        before = deepcopy(self.job)
        proposal = apply_parameters(self.session, self.job, self.step, self.path, values,
                                    scope=scope, review=True)
        self.assertEqual(proposal["decision"], "confirm")
        self.assertEqual(before, self.job)
        report = apply_parameters(self.session, self.job, self.step, self.path, proposal["values"],
                                  scope=scope, review=True, confirmation=proposal)
        self.assertNotIn("decision", report)
        return report

    def resolve(self, tool="segment", args=None, path=None):
        return resolve_arguments(self.session, self.job, tool, args or {"threshold": .8}, path or self.path)

    def test_criteria_patch_never_drops_unedited_fields(self):
        criteria = dict(min_pixels=120, min_valid_fraction=.4, max_error_m=.003, reference_m=.42)
        self.step.update(tool="inspect", args=dict(criteria=criteria, camera="fixed"))
        self.job["quality_hold"] = deepcopy(self.step)
        report = self.edit({"criteria": {"min_pixels": 100, "max_error_m": "4mm"}})
        self.assertEqual(self.step["args"]["criteria"], dict(criteria, min_pixels=100, max_error_m=.004))
        self.assertEqual(self.step, self.job["quality_hold"])
        self.assertEqual(report["changes"]["min_pixels"]["current"], 120)
        self.assertEqual(report["parameters"]["max_error_m"]["unit"], "m")
        self.assertEqual(report["parameters"]["max_error_m"]["source"], "step")
        self.assertEqual(self.job["parameter_history"][-1]["source"], "operator")
        for bad in ({"criteria": {"invalid": 2}}, {"min_pixels": True}, {"min_valid_fraction": 1.01},
                    {"criteria": {"min_pixels": 3}, "min_pixels": 5}, {"min_valid_pixels": -1}):
            before = deepcopy(self.job)
            with self.assertRaises(ValueError):
                apply_parameters(self.session, self.job, self.step, self.path, bad, review=True)
            self.assertEqual(self.job, before)

    def test_named_option_wins_over_nested_criterion_and_is_editable(self):
        self.step.update(tool="check_quality", args=dict(measurement="$m", criteria={"min_pixels": 70},
                                                         min_pixels=90))
        report = self.edit({"criteria": {"min_pixels": 61}})
        self.assertEqual(report["changes"]["min_pixels"]["current"], 90)
        self.assertEqual(self.step["args"]["min_pixels"], 61)
        self.assertEqual(self.step["args"]["measurement"], "$m")

    def test_target_specific_step_survives_replanning_only_until_success(self):
        self.edit({"threshold": .5})
        self.job["version"] = 2
        self.step["args"].update(threshold=.85, target="description modified by R")
        self.assertEqual(self.resolve(path="v2/0")["threshold"], .5)
        self.step["target_id"] = "different"
        self.assertEqual(self.resolve(path="v2/0")["threshold"], .8)
        self.step["target_id"] = "part"
        finish_step(self.job, "v2/0")
        self.assertEqual(self.resolve(path="v3/0")["threshold"], .8)

    def test_once_reverts_to_planner_and_task_propagates_to_nested_tools(self):
        self.edit({"threshold": .35}, "once")
        self.assertEqual(self.resolve()["threshold"], .35)
        self.assertEqual(self.step["args"]["threshold"], .7)
        consume_once(self.job, self.path)
        self.assertEqual(self.resolve()["threshold"], .8)
        self.edit({"threshold": .6}, "task")
        self.job["version"] = 2
        self.assertEqual(self.resolve(path="v2/5.7")["threshold"], .6)
        self.assertEqual(self.resolve("locate", path="v2/5.7")["threshold"], .8)
        self.assertEqual(self.job["parameter_history"][0]["value"], .35)

    def test_nested_failure_edits_a_single_child_not_its_parent_or_siblings(self):
        self.step.update(tool="inspect", args=dict(camera="fixed"))
        self.job["failure"] = dict(origin=dict(tool="segment", path="v1/0.2"))
        self.edit({"threshold": .64})
        self.assertEqual(self.step["args"], {"camera": "fixed"})
        self.assertEqual(self.resolve(path="v1/0.2")["threshold"], .64)
        self.assertEqual(self.resolve(path="v1/0.3")["threshold"], .8)

    def test_stage_respects_root_phase_and_plan_version(self):
        self.edit({"threshold": .4}, "stage")
        self.assertEqual(self.resolve(path="v1/1.3")["threshold"], .4)
        self.step["tool"] = "move_l"
        self.assertEqual(self.resolve(path="v1/2.3")["threshold"], .8)
        self.job["version"] = 2
        self.step["tool"] = "segment"
        self.assertEqual(self.resolve(path="v2/0")["threshold"], .8)

    def test_feedback_scope_is_context_local_and_dispatch_caps_are_independent(self):
        before = deepcopy(self.cell.config["feedback_monitor"])
        edits = dict(joint_tol_rad=.02, rotation_tol_rad=.03, position_tol_m=.004,
                     stable_samples=5, timeout_s=6, poll_s=.02, max_speed_rad_s=.03)
        report = self.edit(edits, "once")
        self.assertEqual(report["parameters"]["max_speed_rad_s"]["dispatch_limit"], .02)
        self.assertEqual(self.job["task"], {})
        with active_feedback(self.session, self.job, self.path, "segment"):
            self.assertEqual(policy_for(self.cell, self.job["task"]), dict(before, **edits))
            self.assertEqual(policy_for(self.cell, {}), before)
            with active_feedback(self.session, self.job, self.path + ".1", "capture"):
                self.assertEqual(policy_for(self.cell, self.job["task"]), dict(before, **edits))
        self.assertEqual(policy_for(self.cell, self.job["task"]), before)
        consume_once(self.job, self.path)
        self.edit(edits, "task")
        self.assertEqual(policy_for(self.cell, self.job["task"]), dict(before, **edits))
        self.assertEqual(self.cell.config["feedback_monitor"], before)
        for bad in ({"max_age_s": 3}, {"stable_samples": 0}, {"timeout_s": 0}, {"poll_s": 0},
                    {"motion_checks": False}, {"stable_samples": 2.1}, {"max_speed_rad_s": float("nan")}):
            with self.assertRaises(ValueError):
                apply_parameters(self.session, self.job, self.step, self.path, bad, review=True)

    def test_confirmed_empirical_contact_keeps_the_dispatch_criterion(self):
        self.cell.config["feedback_monitor"]["contact_effort_nm"] = .3
        self.step.update(tool="probe_grasp", args=dict(arm="rear", target="part", contact_effort_nm=.4))
        self.edit({"contact_effort_nm": .2})
        with active_feedback(self.session, self.job, self.path, "probe_grasp"):
            policy = policy_for(self.cell, self.job["task"])
            self.assertEqual(policy["_operator_contact_effort_nm"], .2)
            self.assertEqual(policy["contact_effort_nm"], .3)
        self.assertNotIn("_operator_contact_effort_nm", policy_for(self.cell, self.job["task"]))
        self.assertNotIn("_operator_contact_effort_nm", policy_for(self.cell,
                         {"feedback_monitor": {"_operator_contact_effort_nm": .05}}))

    def test_explicit_workcell_snapshot_is_atomic_and_conflict_checked(self):
        old = deepcopy(self.cell.config)
        stale = deepcopy(self.job)
        self.edit({"threshold": .42}, "workcell")
        self.assertEqual(list(self.session.library.iterdir()), [])
        commit_workcell(self.session, self.job)
        other = deepcopy(stale)
        load_workcell(self.session, other)
        self.assertEqual(resolve_arguments(self.session, other, "segment", {"threshold": .6}, "v2/1"),
                         {"threshold": .42})
        self.assertEqual(old, self.cell.config)
        stale["parameter_overrides"] = deepcopy(self.job["parameter_overrides"])
        stale["parameter_overrides"][0]["value"] = .61
        with self.assertRaisesRegex(ValueError, "changed"):
            commit_workcell(self.session, stale)
        self.step.update(tool="move_l", args={"arm": "rear", "speed_percent": 20})
        with self.assertRaisesRegex(ValueError, "persistent"):
            apply_parameters(self.session, self.job, self.step, self.path, {"speed_percent": 30},
                             scope="workcell", review=True)

    def test_replanned_quality_hold_preserves_operator_fields_but_not_changed_inputs(self):
        from harness.operator.parameter_policy import reapply_quality
        from harness.resilience.recovery import keep_quality_check
        self.step.update(tool="check_quality", args=dict(
            measurement="$sample", criteria={"min_pixels": 90, "max_spread_m": .001}))
        self.job["quality_hold"] = deepcopy(self.step)
        old = deepcopy(self.step)
        self.edit({"criteria": {"min_pixels": 70}})
        revised = [deepcopy(old)]
        reapply_quality(self.session, self.job, revised, 0)
        self.assertEqual(revised[0], self.job["quality_hold"])
        keep_quality_check(self.job, revised, 0, self.session)
        changed = [deepcopy(old)]
        changed[0]["args"]["measurement"] = "$another_sample"
        reapply_quality(self.session, self.job, changed, 0)
        self.assertEqual(changed[0]["args"]["criteria"]["min_pixels"], 90)
        with self.assertRaises(ValueError):
            keep_quality_check(self.job, changed, 0)

    def test_invocation_and_reopened_journal_consume_once_on_actual_execution(self):
        from harness import Journal, ToolSession
        journal = Journal(":memory:")
        self.addCleanup(journal.close)
        samples = []
        catalog = self.session.catalog

        @catalog.register("inspect_sample", context=True)
        def inspect_sample(ctx, threshold=.8):
            sample = (threshold, policy_for(ctx.cell, ctx.job["task"])["timeout_s"])
            samples.append(sample)
            return dict(gaps=[] if threshold < .65 else ["low_confidence"])

        def session():
            return ToolSession(self.cell, journal=journal, catalog=catalog, library=self.session.library)

        task = dict(goal="Test thresholds", steps=[dict(tool="inspect_sample", args={"threshold": .8}),
                    dict(tool="inspect_sample", args={"threshold": .81}, **{"as": "again"})],
                    verification=dict(id="present", value="$inspect_sample"))
        result = session().run_task(task)
        self.assertEqual(result.status, "WAITING_INPUT")
        initial = list(samples)

        def reply(result, text):
            self.assertTrue(journal.advise(result.job_id, result.version, result.question_id, text))
            return session().follow(result.job_id, wait=False)

        proposal = reply(result, "scope=once threshold=0.6 timeout_s=5")
        self.assertEqual(journal.load(result.job_id)["operator_update"]["decision"], "confirm")
        saved = reply(proposal, "confirm settings")
        self.assertEqual(samples, initial)
        self.assertEqual(len(journal.load(result.job_id)["parameter_overrides"]), 2)
        done = reply(saved, "execute once")
        self.assertEqual(samples, initial + [(.6, 5)])
        self.assertEqual(journal.load(result.job_id)["parameter_overrides"], [])
        reply(done, "execute once")
        self.assertEqual(samples[-1], (.81, 10))
        self.assertEqual(journal.actions(result.job_id), [])
