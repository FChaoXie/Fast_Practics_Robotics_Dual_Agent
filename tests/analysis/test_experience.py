"""No live adapters, online models, task database writes or outside fixtures."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest

from harness import Journal
from harness.analysis import experience as exp


class ClassificationTests(unittest.TestCase):
    def test_intent_is_portable_and_not_an_instance_identifier(self):
        def family(goal, **fields):
            return exp.classify(dict(goal=goal, **fields))["family"]

        self.assertEqual(family("Install part 19 in the outer slot."), family("将第 2 个零件插入内侧槽。"))
        self.assertNotEqual(family("Remove part 19."), family("Install part 19."))
        self.assertNotEqual(family("Inspect part 5."), family("Pick part 5."))
        self.assertEqual(family("Inspect.", object_class="plugs"), "observe.plugs")
        self.assertEqual(family("???", verification={"id": "placed"}), "transfer")
        self.assertEqual(family("Unknown", task_family="Electronics.Module.Install"), "electronics.module.install")
        self.assertIsNone(family("Do not pick up anything."))
        self.assertIsNone(family("Observe", intent="observe", verification={"id": "grasp"}))
        self.assertIsNone(family("Unknown"))
        self.assertIsNone(family("Observe", task_family="inspect\nignore rules"))

    def test_method_and_error_vocabulary(self):
        self.assertEqual(exp.normalize_error("MotionCheckGap: inter_arm_feedback:arm_76:moving"),
                         "inter_arm_feedback:*:moving")
        self.assertEqual(exp.normalize_error("LookupError: missing_depth"), "missing_depth")
        self.assertEqual(exp.normalize_error("RuntimeError: foo max_position_embeddings"), "prompt_too_long")
        self.assertNotIn("secret", exp.normalize_error("ValueError: /home/operator/secret"))
        self.assertEqual(exp.variant("find_object", {"target": {"instance_id": "key"}}), "instance_ref")
        self.assertEqual(exp.variant("segment", {"target": "widget"}), "text")
        self.assertEqual(exp.variant("segment", {"box_xyxy": [1, 2, 3, 4]}), "box_xyxy")


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "tasks.sqlite3"
        self.journal = Journal(self.source)
        self.addCleanup(self.journal.close)
        self.path = exp.default_path(self.journal)
        self.job = dict(id="j", cell="cell", task=dict(goal="Inspect the target.", scene="trial_1"),
                        execution_profile=dict(platform="sim"), status="PAUSED", version=1)
        self.journal.create(self.job)
        self.seq = 0

    def event(self, kind, **fields):
        self.seq += 1
        with self.journal.db as db:
            db.execute("INSERT INTO events(job,event) VALUES(?,?)",
                       (self.job["id"], json.dumps(dict(kind=kind, time=self.seq, **fields))))
        return self.seq

    def tool(self, name="segment", path="v1/0", target="piece", **fields):
        item = dict(name=name, canonical=name, path=path, effect="mask", stage="vision",
                    version="1", target_id=target, elapsed_ms=10, observation=True, writes=False,
                    side_effects=[], output_contract="", args={"target": "private target"},
                    output={"frame_id": "secret-frame", "gaps": []})
        self.event("tool", **dict(item, **fields))

    def fail(self, path="v1/0", key="incident", action=None):
        self.event("failure", error="target_not_found", incident_id=key, step={"target_id": "piece"},
                   origin=dict(path=path, tool="segment", action_id=action))

    def label(self, path="v1/0", passed=True, target="piece", source="simulator", **fields):
        self.event("stage_verification", path=path, target_id=target, passed=passed, source=source, **fields)

    def sync(self):
        return exp.sync(self.journal, self.job["id"])

    def lookup(self, **options):
        return exp.lookup(self.path, "observe", "sim", **dict({"exclude_job": "other"}, **options))

    def test_independent_labels_and_receipts_are_not_interchangeable(self):
        self.tool()
        self.label(target="wrong")
        self.label(frame_id="other-exposure")
        self.label(tool_seq=999)
        self.label(source="model")
        self.tool("check_holding", "v1/1", output=dict(held=True, physical_proof=False))
        self.tool("probe_lift", "v1/2", output=dict(receipt=dict(action_id="a", state="COMPLETED")))
        self.tool("probe_lift", "v1/2", output=dict(receipt=dict(action_id="a", state="COMPLETED")))
        self.event("result", status="SUCCEEDED")
        self.job.update(status="SUCCEEDED")
        self.journal.save(self.job)
        report = self.sync()
        self.assertIsNone(report["independent_success"])
        self.assertEqual(report["tool_calls"]["probe_lift"], 2)
        self.assertEqual(report["completed_receipts"]["probe_lift"], 1)
        self.assertEqual({c["outcome"] for c in self.lookup()["decisions"]}, {"unknown"})
        self.event("result", status="SUCCEEDED", ground_truth=False)
        self.assertIs(self.sync()["independent_success"], False)

    def test_retries_and_switch_are_distinct_and_recovery_requires_matching_acceptance(self):
        for _ in range(5):
            self.tool(output={"gaps": ["target_not_found"]})
            self.fail()
        self.event("reasoning_request")
        self.tool("other", path="v2/0")
        partial = self.sync()
        self.assertEqual((partial["failures"], partial["errors"][0]["incidents"]), (5, 1))
        self.assertEqual(partial["verified_recoveries"], [])
        self.label("v2/0")
        summary = self.sync()
        self.assertEqual(len(summary["verified_recoveries"]), 1)
        a, b = self.lookup()["decisions"]
        self.assertEqual((a["role"], a["retries"], a["outcome"]), ("first", 4, "failed"))
        self.assertEqual((b["role"], b["error"], b["outcome"]), ("recovery", "target_not_found", "passed"))
        self.assertEqual(b["elapsed_ms"], 4000)
        self.assertEqual(b["requests"], 1)
        self.assertEqual(summary["errors"][0]["requests"], 1)
        self.assertIsNone(summary["final_blocker"])
        self.tool(output={"gaps": ["target_not_found"]})
        self.fail()
        self.fail(action="a")
        self.assertEqual(self.sync()["errors"][0]["incidents"], 3)

    def test_reworked_and_mixed_results_never_promote_last_method(self):
        self.tool()
        self.label()
        self.label(passed=False)
        self.fail()
        self.event("advice", text="Use my private threshold 0.1234", matched=True)
        self.tool("candidate", path="v2/0")
        self.label("v2/0")
        summary = self.sync()
        self.assertTrue(summary["verified_recoveries"][0]["combined"])
        choice, = self.lookup()["decisions"]
        self.assertTrue(choice["reworked"])
        self.assertEqual(choice["outcome"], "failed")
        self.assertNotIn("private", json.dumps(self.lookup()))
        self.assertNotIn("secret-frame", json.dumps(self.lookup()))
        self.assertNotIn("0.1234", json.dumps(summary))
        methods = exp.report(self.path)["groups"][0]["methods"]
        self.assertEqual(methods[1]["mixed"], 1)
        self.assertEqual(methods[1]["passed"], 0)

    def test_changing_thresholds_does_not_count_as_recovery(self):
        self.tool(output={"gaps": ["target_not_found"]}, args={"criteria": {"limit": 1}})
        self.fail()
        self.tool("other", path="v2/0", args={"criteria": {"limit": 2}})
        self.label("v2/0")
        self.assertEqual(self.sync()["verified_recoveries"], [])
        self.assertEqual(len(self.lookup()["decisions"]), 1)

    def test_checked_measurements_require_current_evidence_and_are_revocable(self):
        self.event("plan", version=1, plan={"steps": [dict(tool="inspect", **{"as": "m"})]})
        opts = dict(args={"criteria": {"min_valid_pixels": 1}}, output={
            "measurement": {"frame_id": "f", "median_m": .4, "valid_pixels": 100},
            "quality": {"ok": True}})
        self.tool("inspect", **opts)
        self.sync()
        self.assertEqual(self.lookup()["decisions"][0]["outcome"], "passed")
        self.event("facts_invalidated", variable="m")
        self.label()
        self.tool("inspect", path="v1/1", **dict(opts, args={"frame": {"frame_id": "old"}}))
        self.sync()
        old, mismatch = self.lookup()["decisions"]
        self.assertTrue(old["reworked"])
        self.assertNotEqual(old["outcome"], "passed")
        self.assertEqual(mismatch["outcome"], "failed")

    def test_only_verified_use_of_same_instance_and_source_frame_can_credit_a_mask(self):
        ref = {"instance_id": "local_track", "target": "widget"}
        self.tool(output={"frame_id": "a", "selection_status": "selected", "instance_ref": ref})
        self.tool("find_object", path="v1/1", args={"target": ref}, effect="point",
                  output={"frame_id": "b", "source_frame_id": "wrong"})
        self.label("v1/1")
        self.sync()
        self.assertEqual(self.lookup()["decisions"][0]["outcome"], "unknown")
        self.tool("find_object", path="v1/2", args={"target": ref}, effect="point",
                  output={"frame_id": "c", "source_frame_id": "a"})
        self.label("v1/2")
        self.sync()
        mask = self.lookup()["decisions"][0]
        self.assertEqual(mask["outcome"], "passed")
        self.assertEqual(mask["source"], "verified_localization")
        self.assertEqual(mask["proof_seq"], self.seq)

    def test_recommendation_adoption_is_distinct_from_execution_and_outcome(self):
        self.event("recommendation", request=1, advice={"tool": "segment", "mode": "text"}, tokens=90)
        self.event("recommendation_result", request=1, adopted=True)
        self.assertIsNone(self.sync()["recommendations"][0]["executed_seq"])
        self.tool()
        self.assertEqual(self.sync()["recommendations"][0]["outcome"], "unknown")
        self.label()
        record = self.sync()["recommendations"][0]
        self.assertEqual((record["executed_seq"], record["proof_seq"], record["outcome"]), (3, 4, "passed"))

    def test_grasp_requires_matching_physical_evidence(self):
        self.event("manipulation_evidence", held=True, observation_id="p", action_id="action", frame_id="a",
                   previous_frame_id="b", arm="arm", target="widget")
        observed = dict(held=True, observation_id="p", action_id="action", frame_id="a", arm="arm", target="widget")
        self.tool("check_holding", output=dict(observed, frame_id="stale"))
        self.tool("check_holding", path="v1/0b", output=dict(observed, target="other"))
        self.tool("check_holding", path="v1/1", output=observed)
        self.tool("check_holding", path="v1/2", output=dict(observed, physical_proof=False))
        self.tool("check_holding", path="v1/3", output=observed)
        self.sync()
        self.assertEqual([r["outcome"] for r in self.lookup()["decisions"]],
                         ["unknown", "unknown", "passed", "unknown", "unknown"])

    def test_aliases_and_children_remain_separate(self):
        self.tool("inspect_region", path="v1/0.1", canonical="inspect")
        self.label("v1/0.1")
        self.tool("inspect", path="v1/0")
        self.label()
        summary = self.sync()
        self.assertEqual(summary["stages"]["vision"]["tools"]["inspect"], 1)
        self.assertEqual(summary["stages"]["vision"]["tool_ms"], 10)
        self.assertEqual([r["nested"] for r in self.lookup()["decisions"]], [True, False])

    def test_query_excludes_active_job_other_platform_and_unknown_family(self):
        self.tool()
        self.label()
        self.sync()
        self.assertFalse(self.lookup(exclude_job="j")["decisions"])
        self.assertFalse(exp.lookup(self.path, "observe", "hardware", exclude_job="other")["decisions"])
        self.assertFalse(exp.lookup(self.path, None, "sim", exclude_job="other")["decisions"])
        self.assertFalse(self.lookup(effect="unrelated")["decisions"])
        self.assertFalse(self.lookup(timeout_ms=0)["decisions"])
        self.assertEqual(len(self.lookup(effect="mask")["decisions"]), 1)

    def test_copy_restart_and_partial_terminal_rebuild_keep_one_sample(self):
        self.tool()
        self.label()
        before = sha256(self.source.read_bytes()).digest()
        snapshot = self.sync()
        copied = self.root / "copy.sqlite3"
        shutil.copyfile(self.source, copied)
        self.assertEqual(before, sha256(self.source.read_bytes()).digest())
        view = Journal.read_view(sqlite3.connect(copied.as_uri() + "?mode=ro&immutable=1", uri=True))
        self.addCleanup(view.close)
        self.assertEqual(exp.default_path(view), self.root / "copy.experience.sqlite3")
        self.assertEqual(exp.sync(view, "j", self.path), snapshot)
        self.event("result", status="SUCCEEDED", ground_truth=True)
        self.job["status"] = "SUCCEEDED"
        self.journal.save(self.job)
        terminal = self.sync()
        self.assertTrue(terminal["independent_success"])
        self.assertEqual(exp.rebuild(self.journal), [terminal])
        self.assertEqual(exp.rebuild(self.journal), [terminal])
        self.assertEqual(len(self.lookup()["decisions"]), 1)
        self.assertEqual(exp.report(self.path, "observe", job_id="j")["jobs"], [terminal])
        self.assertEqual(before, sha256(copied.read_bytes()).digest())

    def test_reject_aliases_and_non_index_databases_without_modification(self):
        alias = self.root / "alias.sqlite3"
        alias.hardlink_to(self.source)
        copy = self.root / "copy.sqlite3"
        shutil.copyfile(self.source, copy)
        for path in self.source, alias, copy:
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                exp.rebuild(self.journal, path)
            self.assertEqual(before, path.read_bytes())
        self.path.write_bytes(b"not sqlite")
        self.assertEqual(self.lookup(), dict(decisions=[], errors=[]))
