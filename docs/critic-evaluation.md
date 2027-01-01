# Offline comparison of Critic advice

The evaluator keeps independent task acceptance separate from the planner's reported outcome. It never dispatches tools or changes a workcell configuration.

## Synthetic pilot

Run from the repository root with the project Python environment.

```bash
./run.sh python -m tools.offline_experiment
./run.sh python -m tools.offline_experiment --cold-start
./run.sh python -m tools.offline_experiment --raw > /tmp/fpma-trials.json
./run.sh python -m tools.offline_experiment --input /tmp/fpma-trials.json
```

The runner freezes results from a separate set of generated images before testing. It queries the real catalog, ranking and projection functions with two synthetic observation tools. A deterministic policy chooses a method and can retry or switch based on its observed output. A separate check compares the final state with the known geometry. Each policy sees the same target revisions, sensor availability, three-attempt budget and one-second deadline. Conditions include clutter, partial occlusion, an invalidated observation, a missing sensor, a failed observation, a changed target and calibration bias. The four groups run in rotating order. The runner covers localization, point-mass pick and place, alignment and inspection. Resumes start with the object held and omit the grasp.

- A receives the original local retry policy.
- B also receives a short warning based on the training failures.
- C receives one filtered recommendation or warning of at most 96 UTF-8 bytes.
- D preserves C's visible decisions and adds aggregate evidence for this offline experiment only.

### Single-source comparison

The `--cold-start` fixture freezes one synthetic pick-and-place job with two independently checked read methods on a cluttered image. Test seeds are held out. The deterministic policy sees whether clutter is present and which methods are available. A and B omit the method suggestion. C and D use the same singleton selection, and only D includes detailed evidence. The evaluation separates 16 starts and two resumes. Inspect the false-pass count before interpreting any reduction in retries. This fixture does not establish a production benefit.

### Earlier warm run under the previous budgets

Each group had 32 held-out scenes and two seeds per scene. The time columns include Python initialization of the individual synthetic scene, ranking, image processing, policy actions and independent checks. The capped cost assigns the full second to each unsuccessful trial. All 47 successful trials were common to the four groups.

| Group | Verified | False passes | Retries per trial | P50 / P90 ms | Mean capped cost s | Mean optional context upper bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 47/64 | 9 | 1.500 | 0.116 / 0.121 | 0.265705 | 0 |
| B | 47/64 | 9 | 0.875 | 0.107 / 0.114 | 0.265701 | 81 |
| C | 47/64 | 9 | 0.500 | 0.156 / 0.171 | 0.265743 | 198.25 |
| D | 47/64 | 9 | 0.500 | 0.216 / 0.232 | 0.265786 | 586.25 |

Eight trials failed with a missing sensor. Eight biased estimates and one occluded estimate passed the policy's check and failed independent verification. Every group had zero timeouts, cancellations, missing labels, human waits, model requests and billed tokens. C's ranking and projection P95 was 0.093 ms. Two additional resumes of one scene passed in each group. The resume sample has too few independent scenes for an interval.

| Comparison | Verified rate change in percentage points (95% interval) | Median paired saving in ms (95% interval) |
| --- | ---: | ---: |
| C vs A | 0 [0, 0] | −0.054 [−0.056, −0.038] |
| C vs B | 0 [0, 0] | −0.062 [−0.064, −0.046] |
| C vs D | 0 [0, 0] | +0.058 [+0.056, +0.061] |

C used fewer retries and took longer than A in this run. The experiment measures local code paths in a small fixture. There is no model inference, simulator dynamics, device I/O, service initialization, SQLite retrieval or physical acceptance in these times. Wall times vary with system load. Further tests with a fixed local model, calibrated simulator, cold starts and held-out scenes are needed before drawing conclusions about production performance. Predeclare sample counts, deadlines, allowable success-rate loss and minimum meaningful time improvement for those tests.

## Checkpoint replay and lookup measurements

These are separate checks from the four-group pilot. The replay used a temporary SQLite backup, a backend that rejects device calls, a mocked dashboard and vision lifecycle, and a test planner. The worker stopped the test at the restored input question or at the first subsequent planning decision. A dispatch trap and a before-and-after journal checksum checked for side effects.

| Branch | Observed behavior |
|---|---|
| Paused question reattachment | Same pending question and plan cursor. No new model, tool or operator request. |
| Repeated operator report, missing visual series | Report accepted on the second matching reply. Independent geometry succeeded, a proposed gripper command did not execute, and another report did not repeat the observation. |
| Failed fresh observation | An unresolved measurement retained the bound operator report. No physical proof was issued. |
| Observation-only review with consistent synthetic inputs | Three synthetic measurements moved with the recorded lift. The cursor advanced one step and waited for the operator. |
| Review and continue with the same synthetic inputs | One mock planning request saw the completed lift, the original operator tolerance and all eleven active instructions. |

The journal contained 17 action records before and after each branch. There were no device calls or dispatches. Synthetic measurements bypassed image acquisition and gripper readout. They test the evidence and control flow only. The real workcell's current grasp, scene, service availability and assembly outcome remain unknown.

A warm benchmark of 100 lookups on the five-job backup measured 0.090 ms P95 for database retrieval alone. No historical choice in the matching cohort qualified. In a separate three-job synthetic database with verified outcomes, 100 warm calls to the recommendation retriever, including filtering, ranking and projection, measured 0.413 ms P95. Neither benchmark includes event logging, planner inference or index construction. Rebuilding the five-job index took 186 ms in this run. The background worker performs index updates outside the planning request.

## External trial format

Use `--input` with a JSON object. The following example abbreviates the groups to one pair.

```json
{
  "deadline_s": 60,
  "training_sources": ["train-1"],
  "groups": {
    "A": [
      {"source":"holdout-1","scene":"s1","seed":4,"status":"SUCCEEDED","ground_truth":true,"elapsed_s":24.2}
    ],
    "C": [
      {"source":"holdout-1","scene":"s1","seed":4,"status":"CANCELLED","ground_truth":false,"elapsed_s":3.1}
    ]
  }
}
```

Assign every trial before running, including cancellations, failures, missing labels and timeouts. Keep the same source and scene identifiers for aliases of one scenario. Freeze the training set and advice version. When a training-source list is supplied, an absent or overlapping source raises an error. The outer runner must enforce the split by time and prevent held-out results from entering the frozen database.

- Measure `elapsed_s` with one monotonic clock from the outer entry to final verification. Include initialization, retries, waits and pauses. Provide a positive deadline globally or per pair. Only `SUCCEEDED` with an independent boolean `ground_truth=true` within the deadline earns a verified success. All other trials incur the deadline cost. Check `missing_labels`, `missing_clocks`, `incomplete_pairs` and unpaired counts before interpreting comparisons.
- Separate `start_mode` (new or resume) and `temperature` (cold or warm). Within a cohort, pairs match on `scene`, `seed`, `task_family`, `difficulty` and `platform`. The report includes strata, all trials and equally weighted family means. Duplicate pair keys and inconsistent paired deadlines are errors.
- Supply `intervals` with arrays of start/end seconds from the same origin. Keys include `human`, `pause`, `tools`, `model`, `vision`, `recovery` and `critic`. Autonomous time subtracts the union of waits and pauses. Overlapping spans within each category count once. Never add these categories together. Report `async_review_s` separately.
- Optional measurements include `actions`, `rework`, `model_requests`, `input_tokens`, `output_tokens`, `critic_tokens`, `critic_token_upper_bound`, `query_ms` (array), `opportunities`, `recommended`, `adopted`, `choices`, `first_passes`, `switches` and `recovered`. Incomplete cost fields produce null means.
- Success change is candidate minus baseline. Time saved is baseline minus candidate on jointly successful pairs. The 95% percentile intervals use 1,000 resamples of whole scenes by default. Repeated seeds stay together. A single independent scene has no interval. An empty joint-success set has no time estimate.

Python callers can use `harness.analysis.evaluation.evaluate(groups, deadline_s=60)` directly. Existing `critic.compare(baseline, candidate, deadline_s=60)` keeps the original aggregates and adds `evaluation.cohorts`. For event traces, attach independent metadata to the final result in `evaluation`. The reader accepts explicit `elapsed_s` or `elapsed_ms` and keeps the executor's original status. An untouched historical trajectory cannot establish an independent label or a deadline.
