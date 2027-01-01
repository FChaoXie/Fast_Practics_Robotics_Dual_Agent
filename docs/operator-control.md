# Operator control and holding decisions

## Replying to a pending question

Use a whole command in the terminal or dashboard. Begin with the settings. The examples below illustrate the syntax, with no recommendation for physical values.

```text
scope=grasp width_tol_m=1.2mm contact_effort_nm=0.2Nm
```

Review the displayed tool, trial, old values, new values and scope. Use one of the following replies.

| Reply | Effect |
|---|---|
| `explain conflict` | Redisplay the open proposal without changing it. |
| `confirm settings` | Save the proposed values, keeping the operation paused. |
| `discard changes` | Leave the current inputs and trial intact. |
| `confirm execute once` | Save and attempt the pending step. A matching completed lift is only reviewed. |
| `recheck only` | Resolve the pending trial using its matching decision or a fresh review. Leave later steps pending. |
| `recheck and continue` | Recheck the same trial. A successful check authorizes the rest of the plan to resume, including eligible actions. |
| `confirm holding` | Report that the current gripper holds the current object. When E identifies a conflict, review it once and confirm the same trial. The plan may resume. |
| `revoke holding` | Withdraw the unique matching decision or pending candidate and invalidate dependent holding facts. No motion is issued. |
| `confirm skip verify_grasp` | Accept a matching, offered omission when the next operation performs the same check and no result is needed later. |

Each reply must match the job, version and question. A settings confirmation also depends on the pending operation, facts, grasp IDs and current workcell action. A replacement proposal needs its own approval. Changing a field cannot edit a past action or its receipt.

Explicit assignments and common English or Chinese commands are parsed locally. For more complex parameter changes, a configured R can suggest candidate values. Its response only populates a proposal. A malformed or ambiguous setting can be submitted again using explicit units. General task advice remains separate.

## When a human instruction ends

Each matched answer keeps its signed text, job, question and plan version. E also records the current action count, grasp IDs, observation versions and budgets. A change of plan, restart or pause does not end an instruction.

E reviews the individual clauses after observations, actions, failures and operator replies, before choosing another probe and before planning. It records the reason for each transition in `instruction_state`. The states are `pending`, `active`, `uncertain`, `completed`, `expired`, `superseded` and `revoked`. A single reply can have clauses in different states.

| Operator request | Evidence that changes the instruction |
|---|---|
| Check both arms and refresh the alignment measurements. | Current feedback from both assigned arms completes the status check. Alignment remains pending. |
| Perform a single test lift and verify visual co-motion. | A matching completed lift receipt ends the action. E needs the paired visual evidence to confirm co-motion. A missing observation cannot justify a repeat lift. |
| Use the remaining 8 calls for read-only observations. | The window ends after those 8 tool calls. Changing the model or human budget has no effect. |
| If the fixture is hidden, try another viewpoint. | A current measured position for that fixture ends the search condition. The request itself supplies no motion permissions. |
| Change the target to box B. | The new choice supersedes an earlier explicit target change. Independent restrictions remain effective. |
| Preserve the current gripper state. | The checked placement records the matching closure and actual opening. See [one decision per grasp](#one-decision-per-grasp). |

An explicit request for a fresh image needs a new exposure. A current position question may reuse a live measurement only for the matching action epoch, target and calibration. R can cite a named observation in the next ordinary plan. E rejects stale, unrelated and unsupported citations. Unrecognized guidance remains visible to R. No model response can revoke a human restriction.

The planner receives the effective clauses and a short `instruction_summary` of outcomes and evidence gaps. The full text and original receipts stay in the journal. C reports instruction outcomes separately from repeated dispatches. If a result remains unresolved, try local recovery, then R diagnosis, then ask for the outstanding human decision.

## Resolving parameters

For the matching field and scope, confirmed settings override planner arguments, executor defaults and empirical station settings. The resolver runs after argument substitution at each tool invocation, including nested calls and aliases. It validates named arguments against the tool contract and can update individual quality fields without erasing the other criteria. A task or workcell edit invalidates matching live interpretation results and their dependants. Historical actions remain frozen.

| Prefix | Lifetime |
|---|---|
| `scope=once` | One attempted operation. A settings preview consumes nothing. |
| `scope=step` | The unresolved step. Eligible target-bound criteria follow the same target through replanning. |
| `scope=stage` | Contiguous steps of the same phase in this plan version. |
| `scope=grasp` | A specific arm and recorded closure or lift. |
| `scope=task` | Compatible calls in this job, including after restart. |
| `scope=workcell` | Supported interpretation defaults in a separate profile-specific file under the session library's `operator-settings` directory. New jobs load the file. Existing jobs retain their snapshots. |

Without a prefix the executor selects step scope for normal tool inputs, task scope for feedback defaults and grasp scope for trial contact or lift reviews. Step inputs may include native JSON arrays and objects. Broader scopes are restricted to compatible numeric criteria. Workcell persistence is limited to registered visual quality, segmentation and grasp criteria. It never persists a raw movement command. A concurrent workcell edit invalidates an older proposal.

The review fields `tolerance_m`, `co_motion_tolerance_m`, `rise_tolerance_m` and `minimum_rise_m` represent localization, relative displacement error, vertical travel error and minimum observed rise respectively. For new lifts the default minimum rise is the smaller of the rise tolerance and half of the requested travel. A review cannot retroactively change travel. A confirmed `contact_effort_nm` is a measured jaw torque criterion. The command field is `effort_nm`. Force in N cannot be substituted for torque in Nm.

Controller fault state, missing or stale feedback, incomplete receipts, stop locks, dispatch readiness and collision checks retain their independent meanings. For example, a relaxed stationary observation threshold can coexist with a stricter dispatch limit, which the proposal identifies. An operator decision cannot supply a missing measurement or a device acknowledgement.

## One decision per grasp

1. E identifies the arm, target, closure, calibration and any completed lift. For legacy tasks, the journal must identify the same trial.
2. E evaluates visual tracking, lateral and vertical residuals, rise and co-motion across fresh observations. Jaw feedback is evaluated separately. Three consistent paired observations can resolve an ambiguous opening with supporting load evidence. A fault or explicit loss of contact invalidates the proof.
3. Operator or R confirmation can complete a supported two-frame review. R must cite the exact latest image supplied to it. A confirmed decision reuses its original evidence token across re-entry, including inside a larger skill.
4. A matching accepted decision can satisfy the holding prerequisite even when `physical_proof=false`. The recorded residuals remain unchanged. Explicit measured grasp verification still needs a measurement. Subsequent operations require their own current geometry, feedback and permissions.
5. A new plan cannot silently reopen or reclose the gripper or schedule another trial over the same decision. A verified placement can release the part. Motion requires refreshed geometry. Release, a new closure, loss of contact or an operator correction ends the previous decision's scope.

R chooses whether to hold or release. A temporary instruction such as `Preserve the current gripper state.` protects one arm and closure. Seating alone never triggers an opening. To keep holding, R leaves the gripper unchanged. To release an already seated part, R calls `place_object` with `release_evidence` such as `{"seated_view":"view","position":"found"}`. Use the names of current observations. E checks the evidence and measured opening before retiring the temporary instruction. Withdrawal and final inspection are separate steps.

The current grasp's `release_policy` in `history.grasp_baselines` distinguishes verified placement, verified release in place and an explicit operator restriction. For a paused task with a separate stop before release, add `--wait-for-reply --allow-seated-release ARM` to the resume command to let R choose a verified release in place for that arm's current grasp. This option leaves any restriction on pressing and the pending question intact. An instruction to avoid repeating a trial does not disable new trials after release.

## Budgets and completion

Submit budget changes separately, for example `scope=task recovery_vision=7 recovery_geometry=5 recovery_tool=5`, followed by `confirm settings`. Repairs default to five per incident in each of these categories. Explicit task-wide ceilings and per-stage caps remain visible. Counters are retained across edits and restarts. Main rounds, total model requests, tool calls and human requests can be edited with `max_rounds`, `max_model_requests`, `max_tool_calls` and `max_human_requests`. A paid request ceiling includes repair requests. The three repair categories do not consume main rounds.

A task may specify ordered `constraints.required_actions` entries with `arm` and `operation`, plus `constraints.min_final_images` for distinct post-action exposures. A matching receipt is counted once. These constraints supplement the goal's outcome checks. A planner assertion, a movement by an observer, or several aliases for one frame cannot replace the required work and outcome observations.

Final human sign-off is optional by default. Set `constraints.require_human_acceptance` to `true` to request it after all evidence checks pass. Answer the resulting question with `I accept the final result`, give a correction or waive sign-off with `Human approval is optional.` A waiver leaves every evidence requirement in force.

## Binding tool choices to a task

Use a complete reply such as `Use reader_b for effect scan.`, `Do not use reader_a.` or `Use segment with box prompts.` to guide the next plan and future revisions of this job. The short form `Use reader_b.` infers the effect from a registered tool. Include the effect if the provider might be missing. A missing required provider remains a missing capability. Other providers cannot silently replace it. R may collect prerequisite inputs while keeping the requirement.

For several requirements, put the following object in the task's `constraints`, or send the entire object as a reply to the current question.

```json
{
  "tool_policy": {
    "required_tools": {"semantic_masks": "segment"},
    "required_methods": {"segment": "box_xyxy"},
    "required_targets": {"semantic_masks": "designated_part"},
    "disabled_tools": ["inspect_region"]
  }
}
```

These rules apply throughout the current job, including resume. The example limits **all** calls for the semantic mask effect to a single target. Omit `required_targets` when that effect must cover multiple objects. Use the exact catalog effect and tool names. The scheduler and E resolve aliases before checking each provider. E checks children of composite tools and local recovery choices. The planner retains the full tool catalog.

- `required_tools` pins an effect to a provider. `required_methods` constrains that provider's input kind to `default`, `text`, `box_xyxy` or `instance_ref`. Include both fields to pin a provider and a method together.
- `required_targets` constrains an effect to a target ID. Any explicit target argument must agree with it, including after variable substitution. List alternate literal labels under `search_vocabulary.targets` using the required ID as the key.
- `allowed_cameras` and `disabled_cameras` accept lists of device IDs. For example, `{"tool_policy":{"allowed_cameras":["left_wrist","fixed"]}}` permits those two sources. A whole reply such as `Use only camera left_wrist.` restricts recovery and ordinary reads to that device.
- A later matched instruction supersedes the corresponding older choice. Set a map entry to `null` to remove just that requirement. `disabled_tools` replaces the exclusion list. An empty list clears it. A later individual ban adds one exclusion and withdraws an older requirement for that provider. A later explicit selection restores that provider.
- A policy reply follows the ordinary advice and replanning flow. It grants no missing motion approval, changes no parameters, supplies no evidence and cannot disable `stop_motion`. A later explicitly named `execute once` instruction changes the provider only for that command and its direct alias. Target and input requirements still apply. Use `confirm settings` to save a parameter proposal without executing.
- General prose remains available to R verbatim. The deterministic checks recognize only the structured policy and whole supported directives. C withholds tool suggestions when active free-form guidance cannot be matched safely. No tool history or planner output can create an operator rule.
