"""Offline Critic evidence, applicability, authority and request accounting."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from harness import Journal, ToolSession, Workcell, read_cell
from harness.analysis import experience
from harness.analysis.recommendation import context, project, select
from harness.analysis.recommendation.projection import BOUNDS, TOTAL
from harness.planner.planning import ModelPlanner
from harness.runtime.journal import encode


def row(i, tool="measure", **extra):
    return dict(dict(seq=i, job_id=str(i), scene=str(i), canonical=tool, version="1", variant="default",
                     role="first", stage="vision", effect="depth", outcome="passed", elapsed_ms=i,
                     has_box=False, error=None, nested=False), **extra)


def rank(rows, **kw):
    return select(rows, allowed={("measure", "1"): "measure", ("other", "1"): "other"},
                  stage="vision", effect="depth", **kw)


class RankTests(TestCase):
    def test_only_independent_jobs_and_first_choices_count(self):
        rows = [row(1), row(2), row(3, outcome="unknown"), row(4, version="2"), row(5, nested=True),
                row(6, role="recovery", error="bad"), row(7, mixed=True), row(8, job_id="3")]
        self.assertEqual(rank(rows), [])
        choice, = rank(rows + [row(9, outcome="failed"), row(10, job_id="9")])
        self.assertEqual((choice["passed"], choice["tasks"], choice["unknown"]), (2, 3, 1))
        self.assertTrue(0 < choice["lower"] < 2/3)

    def test_recovery_is_specific_to_the_same_error_and_inputs(self):
        rows = [row(i, role="recovery", error="bad", has_box=True, variant="box_xyxy") for i in range(3)]
        self.assertFalse(rank(rows, has_box=True))
        self.assertFalse(rank(rows, error="bad"))
        self.assertFalse(rank(rows, error="other", has_box=True))
        self.assertEqual(rank(rows, error="bad", has_box=True)[0]["mode"], "box_xyxy")

    def test_reliability_before_paired_latency_and_no_arbitrary_tie(self):
        a = [row(i, elapsed_ms=50) for i in range(3)]
        b = [row(i, "other", elapsed_ms=50) for i in range(3)]
        self.assertEqual(rank(a+b), [])
        for r in b:
            r["elapsed_ms"] = 30
        top = rank(a+b)[0]
        self.assertEqual((top["tool"], top["paired"], top["p90_ms"]), ("other", 3, 30))
        b[0]["reworked"] = True
        self.assertEqual(rank(a+b)[0]["tool"], "measure")

    def test_projection_cost_includes_wrapper_and_never_drops_preconditions(self):
        ranked = [dict(tool="segment", mode="box_xyxy", passed=3, tasks=5),
                  dict(tool="other", mode="default", passed=3, tasks=5)]
        for limit in BOUNDS.values():
            advice, tokens = project(ranked, stage="vision", limit=limit, risk="target_not_found")
            self.assertLessEqual(tokens, limit)
            if not advice:
                self.assertEqual(tokens, 0)
                continue
            before = dict(operator_instruction="Keep the current target.")
            actual = len(encode(dict(before, task_experience=advice)).encode()) - len(encode(before).encode())
            self.assertEqual(tokens, actual)
            if "tool" in advice:
                self.assertIn(advice["when"], ("valid box on current frame", "valid live box"))
        self.assertRaises(ValueError, project, [dict(ranked[0], tool="move X")], stage="vision", limit=240)


class RequestTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = Journal(self.root / "test.sqlite3")
        self.addCleanup(self.log.close)
        self.s = ToolSession(Workcell(*read_cell("sim")), journal=self.log, library=self.root/"library",
                             experience_mode="recommend")
        spec = self.s.catalog.specs["measure"]
        self.task = dict(goal="Measure the part.", task_family="inspect.parts", required_effects=[spec.effect])
        for _ in range(3):
            jid = self.s._create(self.task)["id"]
            self.log.event(jid, "tool", name=spec.name, canonical=spec.canonical, version=spec.version,
                           stage=spec.recovery_stage, effect=spec.effect, target_id="part", path="v1/0",
                           output_contract=spec.output, writes=spec.writes, side_effects=spec.side_effects,
                           observation=spec.observation, args={}, output={})
            self.log.event(jid, "stage_verification", path="v1/0", target_id="part", passed=True, source="simulator")
        experience.rebuild(self.log)
        self.job = self.s._create(self.task)
        self.specs = self.s.search()
        self.history = dict(operator_instruction="Use the calibrated camera.", actions=[dict(state="COMPLETED")])

    def attach(self, entry="initial"):
        return context.attach(self.s, self.job, self.history, entry, self.specs)

    def test_actual_request_shadow_recommend_and_single_charge(self):
        original = deepcopy(self.history)
        self.s.experience_mode = "off"
        self.assertIsNone(self.attach())
        self.s.experience_mode = "shadow"
        shadow = self.attach()
        self.assertEqual(shadow["advice"].get("tool"), "measure", shadow)
        self.assertEqual(shadow["tokens"], 0)
        self.assertEqual(original, self.history)
        self.s.experience_mode = "recommend"
        self.assertTrue(self.attach()["tokens"])
        used = self.job["experience_tokens"]
        self.assertIsNone(self.attach())
        self.assertEqual(self.job["experience_tokens"], used)
        self.assertEqual(self.history.pop("task_experience"), shadow["advice"])
        self.assertEqual(self.history, original)
        self.job["experience_tokens"] = TOTAL - 1
        self.log.save(self.job)
        self.job = self.log.load(self.job["id"])
        self.assertFalse(self.attach("resume")["tokens"])
        self.assertEqual(self.history, original)

    def test_independent_read_skips_ineligible_motion_and_unrelated_failure(self):
        self.job["failure"] = dict(error="ambiguous_grasp", step=dict(tool="probe_lift"))
        self.history["remaining"] = [dict(tool="move_l"), dict(tool="measure")]
        self.specs = [s for s in self.specs if s["name"] == "measure"]
        record = self.attach("independent")
        self.assertEqual(record["advice"], {})
        self.assertEqual(record["reserved_bytes"], 0)
        self.assertNotIn("task_experience", self.history)

    def test_restricted_retrieval_cannot_import_parent_inputs_or_grant_execution(self):
        self.job["facts"]["camera"] = "fixed"
        self.job["fact_nodes"] = {"camera": dict(status="valid", version=1, deps={},
                                                calibration=self.s.cell.revision, epoch=None)}
        self.job["fact_versions"] = {"camera": 1}
        self.history["remaining"] = [dict(tool="measure", args={"camera": "$camera"})]
        record = self.attach("diagnosis")
        self.assertFalse(record["tokens"])
        self.assertTrue(record["filters"]["unavailable_reference"])
        for args in ({"unsupported_arg": 1}, {"selector": {"bad_field": True}}, {"camera": "missing_device"}):
            self.history["remaining"] = [dict(tool="measure", args=args)]
            self.assertFalse(self.attach()["tokens"])

    def test_new_operator_ban_withdraws_advice_on_next_request(self):
        self.assertTrue(self.attach()["tokens"])
        previous = self.job["experience_tokens"]
        self.job["human_advice"] = [dict(text="Do not use measure")]
        self.history = {"operator_instruction": "Do not use measure"}
        self.assertFalse(self.attach("resume")["tokens"])
        self.assertNotIn("task_experience", self.history)
        self.assertEqual(self.job["experience_tokens"], previous)
        self.assertEqual(self.log.actions(self.job["id"]), [])

    def test_authority_missing_providers_and_unrecognized_operator_text(self):
        for text in ("Do not use measure", "Use a fresh reference first and retain the selected part."):
            self.job["human_advice"] = [dict(text=text)]
            self.assertFalse(self.attach()["tokens"])
        self.job.pop("human_advice")
        self.specs = []
        self.assertFalse(self.attach("independent")["tokens"])
        self.assertNotIn("task_experience", self.history)

    def test_missing_corrupt_timed_out_or_non_planning_entry_is_optional(self):
        original = deepcopy(self.history)
        with patch.object(experience, "lookup", side_effect=TimeoutError):
            self.assertEqual(self.attach()["tokens"], 0)
        index = experience.default_path(self.log)
        index.write_bytes(b"invalid")
        self.assertFalse(self.attach()["tokens"])
        index.unlink()
        self.assertFalse(self.attach()["tokens"])
        for entry in ("review", "image_batch", "waiting"):
            self.assertIsNone(self.attach(entry))
        self.assertEqual(self.history, original)
        self.assertNotIn("experience_tokens", self.job)

    def test_real_planner_receives_a_single_bounded_suggestion_and_records_choice(self):
        model = Mock(return_value=dict(probes=[], outline=["Use measure to determine part depth."], estimated_rounds=1,
                                       steps=[dict(tool="measure")], verification=dict(id="measured")))
        self.s._plan(self.job, planner=ModelPlanner(model))
        model.assert_called_once()
        history = model.call_args.args[1]["history"]
        self.assertEqual(history["task_experience"]["tool"], "measure")
        events = self.log.events(self.job["id"])
        self.assertEqual(len([e for e in events if e["kind"] == "recommendation"]), 1)
        result, = [e for e in events if e["kind"] == "recommendation_result"]
        self.assertTrue(result["adopted"])
        self.assertEqual(self.log.load(self.job["id"])["experience_tokens"], self.job["experience_tokens"])

    def test_recommendation_never_reuses_a_box_after_another_exposure(self):
        s, j = self.s, self.job
        spec = s.resolve("segment")
        frame = dict(camera="fixed", frame_id="f1", calibration_version=s.cell.revision, last_action_id="")
        j.update(facts={"img": frame}, fact_versions={"img": 1},
                 fact_nodes={"img": dict(version=1, run_epoch=j.get("run_epoch"), deps={}, calibration=s.cell.revision, status="valid",
                                         frames=["f1"], epoch=self.log.latest_action(j["cell"]))})
        s._fact_cache[j["id"]] = {"img": (1, dict(frame, rgb=np.zeros((10, 10, 3))))}
        s._latest_exposures["fixed"] = "f1"
        step = dict(tool="segment", args=dict(frame="$img", target="part", box_xyxy=[1, 1, 5, 5]),
                    _pixel_frames={"img": ["f1"]})
        candidate = row(1, "segment", version=spec["version"], writes=False, observation=spec["observation"],
                        variant="box_xyxy", output=spec["output"], side_effects=s.catalog.specs["segment"].side_effects)

        def check():
            reasons = Counter()
            rows, _, _ = context._eligible(s, j, step, [spec], {"segment"}, [candidate], reasons, monotonic()+1)
            return rows, reasons

        rows, reasons = check()
        self.assertTrue(rows, reasons)
        s._latest_exposures["fixed"] = "f2"
        self.assertFalse(check()[0])
        s._latest_exposures["fixed"] = "f1"
        step["_pixel_frames"]["img"] = ["older"]
        self.assertFalse(check()[0])
