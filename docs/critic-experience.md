# Critic experience and tool selection

C indexes local evidence about comparable tool choices. R plans with the current task, the latest operator instructions and current observations. E checks the chosen tool, inputs and actual effects. A recommendation cannot dispatch a command, set a parameter, release a grasp, verify the task or authorize a retry.

## Choosing a mode

Set `--experience` on `run` or `resume`. The command line overrides `HARNESS_EXPERIENCE`. With neither set, FPMA uses `shadow`. Changing modes leaves the task and all previously spent budgets intact.

| Mode | Effect |
|---|---|
| `off` | Skip background experience indexing and recommendation lookup for this session. The existing event journal and terminal review still operate. |
| `shadow` | Build the local index and log what would have been suggested. Send no experience to R. |
| `risks` | Allow a structured risk fact without recommending a tool. |
| `recommend` | Attach at most one compatible method or one warning to an existing request. |

The [offline comparison](critic-evaluation.md) explains the default. The synthetic pilot did not establish a completion-time or success-rate benefit. Detailed group D is available only in the offline experiment.

## Inspecting a task or family

Run these commands from the repository root. Replace `JOB_ID` with a real job identifier. The experience commands open the task journal for reading and write only its derived index. No worker, camera, robot or model is needed.

```bash
./run.sh experience --rebuild --family assembly
./run.sh experience --job JOB_ID
./run.sh critic JOB_ID
```

For an isolated copy, pass `--database /path/to/tasks.sqlite3` **before** the subcommand. The default journal uses a sibling `experience.sqlite3`. A named journal such as `trial.sqlite3` uses `trial.experience.sqlite3`. A memory-only journal has no automatic disk index. Rebuild once to include jobs created before this feature. A family query reads the latest available index. An individual query updates its selected job. On the first write to a v1 index, C replays its indexed jobs from the journal in one transaction. An explicit rebuild includes all jobs. An incompatible or unreadable index suppresses optional hints.

The asynchronous writer coalesces checkpoints, reads new events by sequence number and recomputes the changed job's summary in a transaction. Paused tasks and terminal tasks share one entry per job. Compare `goal_seq`, `plan_seqs`, `correction_seqs`, stages, failure episodes and recovery evidence with the original event sequence. Counter fields distinguish tool calls, unique completed receipts, failure records, recorded incident IDs and inferred episodes. A single fault can surface at several levels. Suggested causes are hypotheses until supported by evidence.

`groups[].top` presents up to five errors by records, grouped incidents, affected-job rate, recovered time and request cost. `groups[].methods` retains support, retries, unknowns, mixed cases and rework. The per-job `recommendations` list distinguishes an offer, its adoption by the planner, execution and subsequent verification. The original recommendation event includes candidate scores, filtering reasons, mode, lookup latency and reserved context. A missing measurement is unknown.

## Eligibility and evidence

- Set `task_family` in a task or `run --task-family` for reproducible group boundaries. Otherwise the classifier uses intent, verification, goal and optional `object_class`. Uncertain classification yields no suggestion. Distinct platforms and unknown legacy platforms stay separate. The current job is excluded.
- Use the registered effect, output contract, canonical tool, version, input type, available resources and permitted effects at each request. The first implementation limits online suggestions to retry-safe non-actuating tools. Read-only reviews restrict the set further. Tools absent from the recommendation remain available through the normal catalog subject to E's rules.
- Candidates using an image box require a matching current live frame. An instance must be registered for the current calibration. Historical inputs never supply a new frame, pose, box, target, threshold, receipt or authorization.
- Rank first choices separately from recovery choices for a particular error. Nested calls do not receive another independent vote. Each method needs at least three jobs with known outcomes and at least one verified success. Count the first choice in each job. Retain failures, unknown outcomes and rework. Compare conservative 95% Wilson lower bounds, first-pass results, coverage, rework and successful-stage times on common scenes. Use retries, interventions and reported costs to break remaining ties. A tie for first yields no tool choice. All scores describe the observed sample.
- A returned mask, completed command or planner assertion alone provides no success label. Sources include an observed quality check with matching identity, verified reuse of an instance on a new frame, matched physical evidence or an independent stage label. Compare methods with matching inputs and acceptance criteria in held-out experiments before enabling recommendations. The index cannot infer every scene condition, contact state or occlusion from old records.
- Optional labels can be recorded by a trusted test fixture or independent evaluator. Match the actual tool path, sequence number and target. Include the current frame and action identifiers when applicable. Keep held-out evaluations separate from training data.

```python
journal.event(job_id, "stage_verification", source="simulator", passed=verified,
              path=tool_event["path"], tool_seq=tool_event["seq"],
              target_id=tool_event["target_id"], frame_id=verified_frame_id)
```

## Single-job cases

C keeps the formal ranking separate from cold-start advice. For a first choice, a compatible independently checked method may be suggested before the three-job threshold. Conflicting outcomes, rework or a tied ranking suppress this fallback. A natural-language goal alone supplies no feature or input contract.

For alternate stationary localization, C links the failed operation, incident, requested view, capture, measured point, handoff and executed consumer. The plan must read the exact handoff field and the resolved value must agree. Frame, base, calibration, target, instance and run must be consistent. Later invalidations or negative labels withdraw the conclusion. The local case keeps event references. The compact suggestion contains no old inputs.

- `used` describes a measured center that a later operation consumed. Its original `unknown` label remains outside statistics. It cannot establish orientation, precision, grasp or contact.
- `passed` describes a validated feature, or a count for a formal ranking. `n` counts distinct source jobs.
- `when` describes a prerequisite such as refreshing a stale exposure while retaining the instance.
- `risk` describes an observed search limitation. The current job can diagnose a single endpoint at zero tolerance with several IK seeds even when there is no independent sample. C omits the sample count in that case. An IK failure before a collision check leaves collision status unchecked.

Check `jobs[].cases`, `motion_previews`, `stale_inputs` and `recommendations` in the experience report. Review the original journal for numerical inputs. A recommendation event records the filtering reasons and any reservation. A returned model request confirms delivery. An interrupted request consumes its reservation conservatively. Adoption, execution and independent verification are separate outcomes.

## Operator decisions and recovery

[Operator controls](operator-control.md) describes explicit tool choices, bans, input methods, target restrictions, setting scopes and version-matched replies. C checks the actual proposed tool and its dependencies. A movement restriction can still permit a stationary camera. Unresolved relevant restrictions suppress optional advice. Use the documented commands or structured policy for deterministic enforcement. General prose still requires interpretation.

Reattaching an unanswered question does not request a plan. The next actual planning request receives a summary of the current checkpoint. A recorded lift and proof of holding are separate. An accepted operator report can survive an inconclusive observation for that same trial. Evidence of loss, a different closure or incompatible calibration cannot be treated as supporting it. Missing physical proof permits independent observations and geometry only. Those outputs stay separate from motion inputs.

## Cost and failure behavior

Only the optional `history.task_experience` field consumes the recommendation allowance. R receives at most one current-stage choice. The counter reserves a conservative UTF-8 byte ceiling on the serialized increase, including the field name and surrounding JSON syntax. It is separate from the provider's reported usage for the full request. The counter persists across restarts.

| Request | Maximum added UTF-8 bytes |
|---|---:|
| Initial, resume, replan, repair or diagnosis | 96 |
| Independent observation, waiting, image batches or final assessment | 0 |
| Cumulative per task | 384 and at most four reservations |

A decision fingerprint covers the task, stage, objective, instance, feature, failure and evidence. Replanning, renaming a variable and restarting do not reset it. Shadow decisions reserve zero bytes. The legacy `experience_tokens` field records bytes. Use provider usage for actual whole-request tokens.

The lookup deadline is 90 ms within a 100 ms selection budget. Missing data, over-budget suggestions and failed lookups leave the request without optional advice. Controls, evidence and acceptance criteria retain their independent paths.

Terminal review defaults to local processing. See [terminal review](critic.md) for the explicit one-request reservation and accounting.
