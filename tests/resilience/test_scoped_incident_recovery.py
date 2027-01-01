"""Operator recovery accounting, with no model or device connections."""
from unittest import TestCase
from unittest.mock import Mock, patch

from harness import Journal, ToolSession, Workcell, read_cell
from harness.resilience.recovery import make_failure, path_of, repair_state, reserve_revision


class ScopedIncidentTests(TestCase):
    def setUp(self):
        self.log = Journal(":memory:")
        self.addCleanup(self.log.close)
        self.cell = Workcell(*read_cell("sim"))
        self.addCleanup(self.cell.backend.close)
        self.session = ToolSession(self.cell, journal=self.log)
        self.catalog = self.session.catalog

    def test_changed_symptom_does_not_inherit_old_exhausted_review(self):
        step = dict(tool="probe_lift", target_id="sample", step_id="review",
                    args=dict(arm="rear", camera="fixed", target="sample", lift_m=.012, tolerance_m=.003))
        responses = [dict(gaps=[code], held=None) for code in
                     ("object_did_not_follow", "ambiguous_grasp", "missing_grasp_baseline")]
        probe = Mock(side_effect=responses)
        reviewer = Mock(spec=["plan"])
        reviewer.plan.return_value = dict(probes=[], advice="Check the recorded measurements.")
        with patch.dict(self.catalog.handlers, probe_lift=lambda ctx, **kw: probe(ctx, **kw)):
            first = self.session.run_task(dict(goal="Inspect the sample", steps=[step]))
            self.assertEqual(first.status, "WAITING_INPUT")
            job = self.log.load(first.job_id)
            job.update(version=46, position=3)
            prior = dict(step, step_id="old", args=dict(step["args"], camera="left_wrist"))
            old = make_failure(job, self.catalog, prior, "missing_grasp_baseline", {})
            original = job["failure"]
            job["failure"] = old
            used, _ = repair_state(job, self.catalog)
            used["local"] += 1
            self.assertTrue(reserve_revision(job, self.catalog))
            self.assertFalse(reserve_revision(job, self.catalog))
            job.update(version=52, position=0, failure=original)
            self.log.save(job)
            self.assertTrue(self.log.advise(first.job_id, 52, first.question_id, "execute"))
            result = self.session.follow(first.job_id, advisor=reviewer, wait=False)

        self.assertEqual(result.status, "WAITING_INPUT", result.reason)
        self.assertEqual(probe.call_count, 3)
        reviewer.plan.assert_called_once()
        history = reviewer.plan.call_args.args[-1]
        self.assertTrue(history["recovery_review"]["read_only"])
        self.assertEqual(history["failure"]["category"], "missing_grasp_baseline")
        self.assertEqual(history["repairs"]["gripper"], dict(local=1, model=1))
        stages = [e for e in self.log.events(first.job_id) if e["kind"] == "recovery"]
        self.assertEqual([e["strategy"] for e in stages], ["local_refresh", "model_revision", "human"])
        self.assertEqual(len({e["incident_id"] for e in stages}), 1)
        self.assertNotEqual(stages[0]["incident_id"], old["incident_id"])
        saved = self.log.load(first.job_id)
        self.assertEqual(saved["recovery_incidents"][old["incident_id"]]["used"], dict(local=1, model=1))
        self.assertFalse(result.actions)

    def test_alias_and_restart_cannot_replenish_operator_local_or_model_limits(self):
        job = self.session._create(dict(goal="Inspect", budget=dict(max_recoveries=2)))
        job["operator_scope"] = dict(mode="once", question="q", path=path_of(job), version=job["version"])
        job["repairs"] = {"tool": dict(local=1, model=1)}  # Old stage-only checkpoint.
        self.catalog.register("sensor_a", context=True)(lambda ctx: None)
        self.catalog.register("sensor_b", context=True)(lambda ctx: None)
        first = make_failure(job, self.catalog, dict(tool="sensor_a"), "bad_sample", {})
        used, _ = repair_state(job, self.catalog, first)
        self.assertEqual(used, dict(local=0, model=0))
        used["local"] += 1
        self.log.save(job)
        job = self.log.load(job["id"])
        step = dict(tool="sensor_b")
        job["failure"] = make_failure(job, self.catalog, step, "invalid_depth", {})
        self.assertEqual(first["incident_id"], job["failure"]["incident_id"])
        self.assertTrue(reserve_revision(job, self.catalog))
        job["failure"] = make_failure(job, self.catalog, step, "bad_sample", {})
        self.assertFalse(reserve_revision(job, self.catalog))
        job["operator_scope"]["question"] = "q2"
        job["failure"] = make_failure(job, self.catalog, step, "bad_sample", {})
        self.assertEqual(repair_state(job, self.catalog)[0], dict(local=0, model=0))

    def test_deterministic_input_and_autonomous_revision_keep_existing_deduplication(self):
        job = self.session._create(dict(goal="Compute", budget=dict(replans=4)))
        step = dict(tool="mask_stats", target_id="fixture", args={"mask": []})
        stale = make_failure(job, self.catalog, step, "ValueError: empty", None)
        job["version"] += 1
        job["failure"] = make_failure(job, self.catalog, step, "ValueError: empty", None)
        self.assertEqual(stale["incident_id"], job["failure"]["incident_id"])
        job["operator_scope"] = dict(mode="execute", question="q", path=path_of(job), version=job["version"])
        job["failure"] = make_failure(job, self.catalog, step, "ValueError: empty", None)
        self.assertTrue(reserve_revision(job, self.catalog))
        self.log.save(job)
        job = self.log.load(job["id"])
        job["failure"] = make_failure(job, self.catalog, step, "ValueError: empty", None)
        self.assertFalse(reserve_revision(job, self.catalog))
        self.assertEqual(job["failure"]["same_error"], 2)
