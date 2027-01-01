import unittest

from harness import critic
from harness.analysis.evaluation import evaluate, union_seconds


def trial(scene="scene", time=2, **changes):
    return dict(dict(status="SUCCEEDED", elapsed_s=time, ground_truth=True, scene=scene, seed=7), **changes)


def paired(a, c, **kw):
    return evaluate({"A": a, "C": c}, deadline_s=10, bootstrap=100, **kw)["cohorts"][0]


class EvaluationTests(unittest.TestCase):
    def test_single_source_cold_start_keeps_same_trials_and_short_context(self):
        from tools.offline_experiment import pilot

        frozen = pilot(cold_start=True)
        self.assertEqual(len(frozen["training_sources"]), 1)
        self.assertEqual(len(evaluate(**frozen, bootstrap=10)["cohorts"]), 2)
        groups = frozen["groups"]
        self.assertTrue(any(r["recommended"] for r in groups["C"]))
        for a, b, c, d in zip(*(groups[k] for k in "ABCD")):
            self.assertEqual(len({(r["scene"], r["seed"]) for r in (a, b, c, d)}), 1)
            self.assertEqual(a["experience_bytes"], 0)
            self.assertEqual(b["recommended"], 0)
            self.assertEqual(c["methods"], d["methods"])
            self.assertLessEqual(c["experience_bytes"], 96)
            self.assertLessEqual(c["experience_bytes"], d["experience_bytes"])

    def test_pilot_policy_branches_without_training_leakage_or_redoing_the_grasp(self):
        from tools.offline_experiment import pilot

        frozen = pilot()
        groups = frozen["groups"]
        report = evaluate(**frozen, bootstrap=10)
        self.assertEqual(len(report["cohorts"]), 2)
        self.assertEqual(set(groups), set("ABCD"))
        self.assertTrue(any(a["methods"] != c["methods"] for a, c in zip(groups["A"], groups["C"])))
        self.assertTrue(any(b["methods"] != a["methods"] for a, b in zip(groups["A"], groups["B"])))
        for c, d in zip(groups["C"], groups["D"]):
            self.assertEqual(c["methods"], d["methods"])
            self.assertLessEqual(c["critic_token_upper_bound"], 160 if c["start_mode"] == "resume" else 240)
            self.assertLessEqual(c["critic_token_upper_bound"], d["critic_token_upper_bound"])
        for group, rows in groups.items():
            for row in rows:
                self.assertEqual(row["model_requests"], 0)
                if group in ("A", "B"):
                    self.assertEqual(row["recommended"], 0)
                if row["start_mode"] == "resume":
                    self.assertNotIn("grasp", row["simulated_actions"])
                if row["scene"].endswith("operator_revision"):
                    self.assertEqual(row["target"], 2)
                if row["scene"].endswith("missing_sensor"):
                    self.assertNotIn("color_center", row["methods"])

    def test_false_success_missing_labels_and_cancellations_never_get_fast_times(self):
        a = [trial("good", 10), trial("late", 11), trial("missing", 1, ground_truth=None),
             trial("wrong", 1, ground_truth=False), trial("cancel", .1, status="CANCELLED"),
             trial("timeout", 1, status="TIMEOUT"), trial("error", 1, status="FAILED")]
        report = paired(a, [])
        group = report["groups"]["A"]
        self.assertEqual(group["mean_capped_s"], 10)
        self.assertEqual(group["independent_success_rate"], 1 / 7)
        self.assertEqual((group["timeouts"], group["cancellations"], group["false_successes"],
                          group["missing_labels"], group["failures"]), (2, 1, 1, 1, 6))
        self.assertFalse(group["complete_labels_and_clocks"])
        pair = report["comparisons"]["C_vs_A"]
        self.assertEqual(pair["unpaired_baseline"], 7)
        self.assertIsNone(pair["median_saved_s"])
        self.assertIsNone(pair["success_rate_delta"])

    def test_paired_by_scene_seed_and_stratum_never_by_position(self):
        a = [trial("x", 8), trial("y", 2), trial("z", 5), trial("new", 1)]
        c = [trial("y", 3), trial("z", 1, ground_truth=False), trial("x", 1),
             trial("new", 4, seed=8), trial("x", 1, platform="other")]
        p = paired(a, c)["comparisons"]["C_vs_A"]
        self.assertEqual((p["pairs"], p["both_successes"]), (3, 2))
        self.assertEqual(p["baseline"]["p50_s"], 5)
        self.assertEqual(p["candidate"]["p90_s"], 2.8)
        self.assertEqual(p["median_saved_s"], 3)
        self.assertAlmostEqual(p["success_rate_delta"], -1/3)
        self.assertEqual(p["success_rate_delta_ci95"], paired(a, c)["comparisons"]["C_vs_A"]["success_rate_delta_ci95"])

    def test_one_scene_multiple_seeds_no_independent_interval(self):
        a = [trial(seed=k) for k in range(20)]
        p = paired(a, a)["comparisons"]["C_vs_A"]
        self.assertEqual((p["pairs"], p["independent_scenes"]), (20, 1))
        self.assertIsNone(p["success_rate_delta_ci95"])
        self.assertIsNone(p["median_saved_ci95_s"])

    def test_aggregate_family_rates_and_separate_resume_and_cold_runs(self):
        a = [trial("x", task_family="inspect"), trial("y", task_family="inspect"),
             trial("z", task_family="move", status="CANCELLED"),
             trial("x", task_family="inspect", start_mode="resume"),
             trial("x", task_family="inspect", temperature="cold")]
        result = evaluate({"A": a}, deadline_s=10)
        self.assertEqual(len(result["cohorts"]), 3)
        r = next(r for r in result["cohorts"] if r["groups"]["A"]["trials"] == 3)
        self.assertAlmostEqual(r["groups"]["A"]["independent_success_rate"], 2/3)
        self.assertEqual(r["family_macro"]["A"]["independent_success_rate"], .5)

    def test_wait_and_nested_tool_time_are_interval_unions(self):
        a = [trial(time=9, intervals={"human": [[1, 4], [6, 7]], "pause": [[2, 5]],
                                      "tools": [[1, 2], [0, 3], [7, 11]]}, query_ms=[1, 2, 3],
                   opportunities=3, recommended=2, adopted=1, recovered=1, switches=2,
                   choices=4, first_passes=1, critic_tokens=10)]
        s = paired(a, a)["groups"]["A"]
        self.assertEqual((s["mean_wait_s"], s["mean_waits"], s["mean_autonomous_s"]), (5, 3, 4))
        self.assertEqual(s["mean_tools_s"], 5)
        self.assertEqual(s["query_p95_ms"], 2.9)
        self.assertEqual(s["coverage"], 2/3)
        self.assertEqual(s["adoption"], .5)
        self.assertEqual(s["first_pass_rate"], .25)
        self.assertEqual(s["recovery_rate"], .5)
        self.assertIsNone(s["mean_model_requests"])
        with self.assertRaises(ValueError):
            union_seconds([[2, 1]], 1)

    def test_bad_deadline_or_keys_and_overlapping_holdout_are_rejected(self):
        for row in (trial(ground_truth="true"), trial(time=float("nan")), trial(time=-1),
                    trial(deadline_s=3)):
            with self.assertRaises(ValueError):
                paired([row], [trial()])
        with self.assertRaises(ValueError):
            paired([trial(), trial()], [])
        with self.assertRaises(ValueError):
            paired([trial(source="training")], [], training_sources={"training"})
        with self.assertRaises(ValueError):
            evaluate({"A": [trial(deadline_s=1)], "C": [trial(deadline_s=2)]})

    def test_critic_compare_preserves_legacy_reporting(self):
        def trace(label):
            return [dict(kind="result", status="SUCCEEDED", elapsed_ms=250, ground_truth=label,
                         evaluation={"scene": "x", "seed": 0})]
        result = critic.compare([trace(False)], [trace(True)], deadline_s=.25)
        self.assertEqual(result["baseline"]["success_rate"], 1)
        self.assertEqual(result["candidate"]["mean_elapsed_ms"], 250)
        pair = result["evaluation"]["cohorts"][0]["comparisons"]["candidate_vs_baseline"]
        self.assertEqual(pair["success_rate_delta"], 1)
        self.assertIsNone(pair["median_saved_s"])

    def test_logged_adoption_and_usage_remain_distinct_from_outcomes(self):
        trace = [dict(kind="reasoning_request"),
                 dict(kind="recommendation", elapsed_ms=2, tokens=90, request=1, advice={"tool": "read"}),
                 dict(kind="recommendation_result", request=1, adopted=True,
                      usage={"prompt_tokens": 300, "completion_tokens": 34}),
                 dict(kind="result", status="CANCELLED", elapsed_ms=300, ground_truth=True,
                      evaluation={"status": "SUCCEEDED"})]
        report = critic.compare([trace], [], deadline_s=1)["evaluation"]["cohorts"][0]
        group = report["groups"]["baseline"]
        self.assertEqual(group["independent_success_rate"], 0)
        self.assertEqual(group["adoption"], 1)
        self.assertEqual(group["mean_total_tokens"], 334)
        self.assertEqual(group["mean_critic_token_upper_bound"], 90)
        self.assertIsNone(group["mean_critic_tokens"])


if __name__ == "__main__":
    unittest.main()
