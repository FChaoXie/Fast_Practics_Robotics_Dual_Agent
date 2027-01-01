"""Replay synthetic evidence through the persistent Critic and actual planning hook."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from harness import Journal, ToolSession, Workcell, read_cell
from harness.analysis import experience
from harness.analysis.experience.motion import preview, single_pose_ik
from harness.analysis.recommendation import context
from harness.analysis.recommendation.projection import _cost
from harness.runtime.journal import encode


class ColdStart(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Journal(Path(tmp.name) / "tasks.sqlite3")
        self.addCleanup(self.log.close)
        config, calibration = read_cell("sim")
        config["devices"].append(dict(id="second", kind="camera", mounted_on="rear"))
        self.cell = Workcell(config, calibration)
        self.addCleanup(self.cell.backend.close)
        self.session = ToolSession(self.cell, journal=self.log, library=Path(tmp.name) / "skills",
                                   experience_mode="recommend")
        self.task = dict(goal="Inspect a connector", task_family="inspection")
        self.source = self.session._create(self.task)["id"]
        self.ref = dict(instance_id="current", target="connector")
        self.step = dict(tool="find_object", feature="center", target_id="goal",
                         args=dict(camera="left_wrist", arm="left", target=self.ref))
        self.job = self.session._create(self.task)
        self.job.update(failure=dict(step=self.step, error="instance_relocalization_required"),
                        visual_instances={"current": dict(target="connector", calibration=self.cell.revision,
                                                          target_id="goal")})
        self.specs = self.session.search()

    def event(self, kind, **fields):
        self.log.event(self.source, kind, **fields)

    def tool(self, name, path, args, output, **fields):
        spec = self.session.catalog.specs[name]
        self.event("tool", name=name, canonical=name, path=path, operation_id=path.split(".")[0],
                   target_id="old_id", stage=spec.recovery_stage, effect=spec.effect, version=spec.version,
                   writes=spec.writes, observation=spec.observation, side_effects=spec.side_effects,
                   output_contract=spec.output, args=args, output=output, **fields)

    def build(self, *, changed=False, use=True, failed=False):
        ref = dict(instance_id="past", target="private object")
        error = "instance_relocalization_required"
        self.tool("find_object", "v1/0", dict(arm="base", camera="a", target=ref),
                  dict(gaps=[error], calibration_version="revision", frame_id="old"))
        self.event("failure", step=dict(tool="find_object", feature="center", target_id="old_id"),
                   origin=dict(path="v1/0", target=ref), error=error, incident_id="problem")
        self.event("view_requested", feature="center", target_id="old_id", camera="b", arm="base",
                   source_camera="a", reason=error)
        frame = dict(camera="b", arm="base", frame_id="fresh", calibration_version="revision",
                     pose_source="simulator_snapshot")
        self.tool("capture_keyframe", "v1/0.independent.1", dict(arm="base", camera="b"), frame)
        if changed:
            ref = dict(ref, instance_id="different")
        if failed:
            self.tool("find_object", "v1/0.independent.2", dict(arm="base", camera="b", target=ref, frame=frame),
                      dict(frame, gaps=[error], quality=dict(ok=False)))
            return experience.sync(self.log, self.source)
        point = [.1234, .2, .3]
        self.tool("find_object", "v1/0.independent.2", dict(arm="base", camera="b", target=ref, frame=frame),
                  dict(frame, point_base_m=point, instance_ref=ref, quality=dict(ok=True)))
        self.event("observation_handoff", binding="temporary", target_id="old_id", feature="center",
                   requested_feature="center", camera="b", frame_id="fresh", arm="base")
        self.event("plan", version=2, plan=dict(steps=[dict(tool="transform_point", feature="center",
                   target_id="old_id", args=dict(point="$temporary.point_base_m"))]))
        if use:
            self.tool("transform_point", "v2/0", dict(point=point), {})
        return experience.sync(self.log, self.source)

    def attach(self, entry="repair", **history):
        record = context.attach(self.session, self.job, history, entry, self.specs)
        if record["tokens"]:
            self.assertEqual(_cost(history["task_experience"]), record["reserved_bytes"])
            self.assertLessEqual(record["tokens"], 96)
        else:
            self.assertNotIn("task_experience", history)
        self.assertFalse(self.cell.backend.writes)
        return record

    def test_used_without_acceptance_and_durable_decision(self):
        case, = self.build()["cases"]
        self.assertEqual((case["grade"], case["outcome"]), ("used", "unknown"))
        self.assertEqual(experience.rebuild(self.log)[0 if self.source < self.job["id"] else 1]["cases"], [case])
        self.job["holding_decisions"] = {"left": {"accepted": True}}
        self.job["human_advice"] = [dict(text="Do not move the rear arm.")]
        self.session.experience_mode = "shadow"
        shadow = self.attach()
        expected = dict(tool="find_object", used="center, new view, same ID", n=1)
        self.assertEqual(shadow["advice"], expected, shadow)
        self.assertEqual(shadow["blocked_by"], "shadow")
        self.session.experience_mode = "risks"
        self.assertFalse(self.attach()["tokens"])
        self.session.experience_mode = "recommend"
        first = self.attach()
        self.assertEqual(first["advice"], expected)
        self.assertEqual(first["rank"], [])
        self.assertNotIn("private", encode(first))
        self.assertNotIn(".1234", encode(first))
        self.log.save(self.job)
        self.job = self.log.load(self.job["id"])
        self.job["failure"]["step"]["as"] = "renamed"
        self.assertEqual(self.attach("resume")["blocked_by"], "duplicate")
        self.assertEqual(self.job["experience_tokens"], first["tokens"])

    def test_no_credit_for_plan_without_consumer_or_different_value(self):
        self.assertEqual(self.build(use=False)["cases"][0]["grade"], "unknown")
        self.assertFalse(self.attach()["tokens"])
        self.tool("transform_point", "v2/0", dict(point=[.1, .2, .3]), {})
        self.assertEqual(experience.sync(self.log, self.source)["cases"][0]["grade"], "unknown")

    def test_a_failed_alternate_without_handoff_blocks_cherry_picking(self):
        self.build()
        self.source = self.session._create(self.task)["id"]
        case, = self.build(failed=True)["cases"]
        self.assertIsNone(case["handoff_seq"])
        self.assertEqual(case["outcome"], "failed")
        self.assertEqual(self.attach()["blocked_by"], "contradiction")

    def test_changed_identity_is_never_linked(self):
        self.assertFalse(self.build(changed=True)["cases"])
        self.assertFalse(self.attach()["tokens"])

    def test_scope_filters_and_revocation(self):
        self.build()
        for feature in ("orientation", "insertion", "key"):
            self.step["feature"] = feature
            self.assertFalse(self.attach()["tokens"])
        self.step["feature"] = "center"
        self.job["task"]["constraints"] = dict(disabled_cameras=["second", "fixed"])
        self.assertFalse(self.attach()["tokens"])
        self.job["task"].pop("constraints")
        self.job["human_advice"] = [dict(text="Do not use capture_keyframe")]
        self.assertFalse(self.attach()["tokens"])
        self.job.pop("human_advice")
        self.step["args"]["criteria"] = dict(min_valid_pixels=5)
        self.assertFalse(self.attach()["tokens"])
        self.step["args"].pop("criteria")
        self.job["visual_instances"]["current"]["calibration"] = "old"
        self.assertFalse(self.attach()["tokens"])
        self.job["visual_instances"]["current"]["calibration"] = self.cell.revision
        self.event("facts_invalidated", variable="temporary")
        case, = experience.sync(self.log, self.source)["cases"]
        self.assertTrue(case["reworked"])
        self.assertFalse(self.attach()["tokens"])

    def test_stale_frame_and_limit_stop_at_four_even_with_room(self):
        self.job["failure"]["error"] = "stale_frame"
        self.step["args"]["frame"] = "$missing"
        prior = self.attach()
        self.assertEqual(prior["advice"]["tool"], "capture_keyframe")
        self.assertEqual(self.attach()["blocked_by"], "duplicate")
        for i in range(3):
            self.job["phase"] = str(i)
            self.assertTrue(self.attach()["tokens"])
        self.assertLess(self.job["experience_tokens"], 384)
        self.job["phase"] = "other"
        self.assertEqual(self.attach()["blocked_by"], "budget")

    def test_single_verified_case_and_conflicting_label(self):
        self.tool("measure", "v1/0", {}, {}, feature="depth")
        self.event("stage_verification", target_id="old_id", path="v1/0", passed=True, source="simulator")
        experience.sync(self.log, self.source)
        self.job.pop("failure")
        self.job["task"].update(required_effects=["region_depth_statistics"], feature="depth", target_id="goal")
        self.assertEqual(self.attach("initial")["advice"], dict(tool="measure", n=1, passed="depth"))
        self.event("stage_verification", target_id="old_id", path="v1/0", passed=False, source="simulator")
        experience.sync(self.log, self.source)
        self.assertEqual(self.attach("initial")["advice"], {})

    def test_preview_coverage_is_not_collision_and_does_not_copy_inputs(self):
        args = dict(arm="left", translation_tolerance_m=0, rotation_tolerance_rad=0,
                    T_base_tcp=[[.1234]], seeds_rad=[[0]*6]*4, samples=65, max_candidates=25)
        out = dict(collision_checked=False, gaps=["no_feasible_candidate"], candidates=[
            dict(delta_m=[0]*3, rotvec_rad=[0]*3, gaps=["ik_solution_not_found"], failed_sample=44)])
        self.tool("plan_nearby", "v1/0", args, out, feature="orientation")
        sample, = experience.sync(self.log, self.source)["motion_previews"]
        self.assertEqual((sample["cause"], sample["failed_sample"], sample["collision"]), ("ik", 44, "unchecked"))
        self.assertTrue(single_pose_ik(sample))
        self.assertFalse(single_pose_ik(preview(dict(args, rotation_tolerance_rad=.1), out)))
        self.assertEqual(preview({}, dict(collision_checked=True, gaps=["inter_arm_clearance"]))["collision"], "failed")
        self.job["failure"] = dict(step=dict(tool="plan_nearby", feature="orientation", args=deepcopy(args),
                                              target_id="goal"), error="no_feasible_candidate", observation=out)
        self.session.experience_mode = "risks"
        with patch.object(self.session, "resolve", return_value=dict(bound=True, writes=False, retry_safe=True)):
            record = self.attach()
            self.assertEqual(record["advice"], dict(n=1, risk="1 pose at zero tolerance, 4 extra IK seeds."), record)
            self.assertNotIn("1234", encode(record["advice"]))
            self.assertFalse(self.attach(failure=dict(path_failure=dict(distinct_targets=1, seed_attempts=4)))["advice"])

    def test_new_job_has_no_online_review_and_operator_limit_includes_reservation(self):
        from harness.operator.operator_limits import apply_limits
        from harness.planner.progress import check_request, BudgetSpent
        from harness.review import _review_allowance
        self.assertEqual(_review_allowance(self.job), 0)
        job = self.session._create(dict(self.task, budget=dict(requests=5, review_requests=1)))
        job["requests"] = 2
        for total, execution, reserved in ((4, 3, 1), (2, 2, 0)):
            proposal = apply_limits(job, {"max_model_requests": total})
            apply_limits(job, {"max_model_requests": total}, confirmation=proposal)
            self.assertEqual(job["limits"]["requests"], execution)
            self.assertEqual(_review_allowance(job), reserved)
        with self.assertRaises(BudgetSpent):
            check_request(job, "repair")

    def test_unknown_delivery_is_charged_without_claiming_adoption(self):
        from harness.analysis.evaluation import trial_from_trace
        self.build()
        self.job["requests"] = 1
        self.log.event(self.job["id"], "reasoning_request", request_id="one")
        record = self.attach()
        self.log.save(self.job)
        self.log.event(self.job["id"], "reasoning_result", request_id="one", outcome="error")
        self.job = self.log.load(self.job["id"])
        self.assertEqual(self.attach("resume")["blocked_by"], "duplicate")
        trial = trial_from_trace(self.log.events(self.job["id"]))
        self.assertEqual(trial["experience_bytes"], record["reserved_bytes"])
        self.assertEqual((trial["delivery_unknown"], trial["delivered"], trial["recommended"]), (1, 0, 0))

    def test_rebuild_legacy_index_preserves_the_journal(self):
        import sqlite3
        path = experience.default_path(self.log)
        self.build()
        events = self.log.events(self.source)
        with sqlite3.connect(path) as db:
            db.execute("DROP TABLE cases")
            db.execute("PRAGMA user_version=1")
            db.execute("UPDATE observations SET body='{}'")
        upgraded = experience.sync(self.log, self.source)
        self.assertEqual(upgraded["cases"][0]["grade"], "used")
        self.assertEqual(self.log.events(self.source), events)
        self.assertEqual(experience.sync(self.log, self.source), upgraded)

    def test_verification_and_retraction_change_the_same_record(self):
        self.build()
        label = dict(path="v1/0.independent.2", target_id="old_id", source="simulator", frame_id="fresh")
        self.event("stage_verification", passed=True, **label)
        case, = experience.sync(self.log, self.source)["cases"]
        self.assertEqual(case["grade"], "passed")
        self.assertIn("passed", self.attach()["advice"])
        self.event("stage_verification", passed=False, **label)
        case, = experience.sync(self.log, self.source)["cases"]
        self.assertEqual(case["grade"], "unknown")
        self.assertEqual(self.attach()["blocked_by"], "contradiction")
