# 任务恢复和视觉质量检查

`./run.sh run`、`./run.sh resume`、`ToolSession.run()` 和 `ToolSession.follow()` 是持续执行入口。失败时保留任务，直至独立验收通过、操作者暂停或取消。模型、终端或现场条件暂不可用时，不会自动判失败退出。硬件掉电、进程被杀、解释器崩溃或数据库不可写会中断进程。重新启动后可查询已保存的进度，再显式恢复。

`--once`、`wait=False`、`run_task()`、`call_tool()` 是给诊断和非阻塞调用者的接口。单次调用会返回状态或抛出工具异常。不要把它们当作常驻控制进程。

`resume` 未指定 `--planner` 时继承原命令行任务的规划模式。旧任务未记录模式时仍按 `auto` 处理。

## 先复测，再问模型，最后请人处理

1. E 记录出错的外层步骤、底层工具路径、设备、错误类别和回执。短暂的采集或测量异常可以本地复测。没有绑定相机时也可换相机，绑定时保留原机位。参数、维度或索引错误直接要求修正输入，避免用多次重拍处理同一计算错误。依赖失效时先核对目标和帧版本，保留仍有效的观测。
2. 需要改变策略时，在线模式把失败上下文、已完成和剩余步骤、观测与回执交给 R。质量检查失败后可先补充只读观测，再按原条件复测。补充步骤不能覆盖受保护的输入、放宽阈值或跳过原检查。若需要外部信息或模型服务不可用，保存问题并等待人工。
3. 在 `WAITING_INPUT`，可直接向原终端输入建议。等待时不轮询模型。关闭标准输入后仍可通过另一终端的 `advise` 回复，原进程会自动读取。同一问题只接受一个匹配的答复，回复必须绑定任务、计划版本和问题编号。等待时不要再启动第二个同任务的 `resume` 进程。
4. `RECONCILE` 和 `SAFETY_HOLD` 是独立处理的例外。动作结果未确认或工位锁停时，普通建议和模型都不能继续发动作。确认结果后从原步骤续行。解除软件锁后仍须明确回复 `/retry` 或显式恢复任务。

例如，`probe_view` 内的 `move_l` 因 `controller_not_reached` 被拒发时，事件归入 `motion`，不扣视觉修复次数。持续模式先按工位反馈策略进行一次有时间上限的只读等待。只有原路径的同一动作明确为 `NOT_SENT`、反馈确认已就绪，才重新进入完整发令检查。反馈仍异常时保留问题，不改位姿反复试发，不自动复位、使能或解锁。其他任务的未决回执和工位锁仍生效。详见[运动反馈](motion_feedback.md)。

### Operator commands and completed actions

Sustained execution uses the same recovery order for operator replies,
registered tools, nested skills and task plans. The `recovery` events show
`local_refresh`, `local_diagnosis` or `wait_for_controller`, followed by
`model_revision` when needed, then `human` if the problem remains.
A successful local recovery needs no review. Existing recovery budgets,
model availability, motion locks and unresolved receipts still apply.

Each accepted operator command has its own recovery counts for the original
step and stage. A changed error or a restarted executor within that command
keeps the counts. A new reply to a later question does not inherit an earlier
command's exhausted review allowance. Task-wide limits still apply.

For an operator command or a partially dispatched step, R can diagnose
the failure and request a fresh observation. The executor ignores replacements
of the original action, settings and claims of success in that review. It can reuse matching
completed receipts inside the original skill, resume unfinished children
after the failed observation succeeds and publish new measured evidence.
The separate `recovery_review` event records the response or service error.
The image upload setting applies to task keyframes used for review.
Monitoring feeds stay local.

A failed read can leave independent measurements in the same batch. E skips
missing dependencies and collects the remaining safe reads up to a write,
guarded check or plan boundary. R receives these diagnostics in
`failure.independent_observations`. They never advance the task cursor.
Nonblocking tasks with an advisor use the same recovery loop. Without an
advisor, local recovery uses configured retries and available compatible
readers. The raw `call_tool` interface keeps its single-invocation contract
and returns the original data or error with local diagnostics in the journal.

A settings preview, requested pause or report response is logged as
`operator_response`. A new assistance request uses `human_request`.
Restoring either question after pause keeps its original identifier. Explicit
task limits, operator restrictions and unresolved action receipts still apply.

A confirmed `execute once` keeps its one-step scope throughout recovery.
Use `execute` to continue the remaining plan after recovery. Restoring an
unanswered question with `--wait-for-reply` does not start a recovery attempt.
See [holding evidence](manipulation.md#restoring-holding-evidence-after-a-completed-lift).

### Resuming after a holding decision

1. Reattach to the existing question with `--wait-for-reply`. On
   `recheck and continue`, E matches the original arm, instance, calibration,
   closure and completed lift. An old report requires a corresponding decision
   and receipts. A successful reuse logs `holding_decision_reused`. The original
   `probe_lift` tool can appear once while E reads its receipt. It sends no lift.
2. An accepted decision satisfies the holding prerequisite for that closure.
   It preserves the measured residuals and `physical_proof`. Explicit grasp
   verification still needs its own physical evidence. A report cannot
   establish a destination pose, a missing orientation or task completion.
3. R checks the arms and requests fresh views. E can collect stationary
   alternatives after occlusion, a missing feature or a failed read. A step
   can name required output fields in `required_features`. The observer locates
   the target. It never decides whether the operator is holding it. If the
   observer lacks a usable view, the operator wrist can also search. Only a
   normal authorized plan can move an arm aside. Reacquire after motion.
4. To use a left wrist exposure in the rear arm base, request
   `capture_keyframe(camera="left_wrist", arm="rear", save=False)`. Use its
   `T_base_camera` for camera points and only its rotation for directions.
   A base result needs no further transformation. Pixel selections belong
   to one exposure. A verified alternate binding appears under
   `history.failure.independent_observations.handoff.binding`. An explicit
   camera requirement or quality gate still governs its original step.
5. If segmentation is unavailable, use current depth or geometric measurements.
   Supply a persistent instance, a matching `target_id`, the current frame
   and measured fact names to `find_object`. For example, use
   `target="$selected.instance_ref", frame="$current", evidence=["center"]`
   for a centre from a bounded `measure_region`. Omit `evidence` for automatic
   discovery. Every explicitly named input must qualify. Use a top-level
   `feature` for other landmarks so endpoints cannot supply the centre.
   A masked or cropped point cloud can be fitted in camera, world or operator
   coordinates. Keep the calibration reference tied to the capture, such as
   `matrix="$current.T_base_camera"` in `transform_points`.
6. Several fits to one depth frame count as one source. Use applicable task
   limits in `evidence_limits`, including `agreement_m` for centres and
   `max_ray_gap_m` and `max_error_px` for triangulation. E can use a uniquely
   associated measurement. R can select a current candidate by `evidence_id`
   if the identity is ambiguous. A line axis is unsigned. An insertion that
   needs a keyed orientation must still locate the distinguishing feature.

On failure E records the attempted methods and cameras. R gets the unresolved
requirement and any usable independent observations. Only a remaining decision
goes back to the operator. A matched answer reopens recovery for that issue.
When the human budget is exhausted, `WAITING_INPUT` shows the deferred issue
without a new callback. An explicit `/extend human=1` restores that question for an
answer. Reconnecting alone never increases the budget.

Run the archived regression from the repository root. It copies a matching
paused SQLite checkpoint to a temporary directory and uses scripted model
replies. The tests skip if the checkpoint, configuration or needed frame is
unavailable. Device calls, action submission and networking are blocked.

```bash
HARNESS_VISION_SERVICE=off HF_HUB_OFFLINE=1 ./run.sh python -m unittest -v tests.resilience.test_archived_observation_resume
```

The fixed regressions use an in-memory or temporary simulation journal. For the
optional v64 regression, point `FPMA_OFFLINE_ARCHIVE` at a closed SQLite backup.
The test opens that backup as immutable and writes only to a second temporary copy.
It prevents real device calls, action submission and model network access.

```bash
HARNESS_VISION_SERVICE=off HF_HUB_OFFLINE=1 ./run.sh python -B -m unittest -v \
  tests.resilience.test_architecture_replay tests.resilience.test_archived_v64
```

## 从仿真验证

以下两条命令都无需访问模型或硬件。

```bash
./run.sh run --platform replay --planner local --task check_part_depth
./run.sh run --platform sim --planner local --task examples/quality_guard.json
```

第一次测试会先读到深度缺失的图，再换到 `alternate` 相机。第二次在仿真中观察红色参考面，根据已知 0.400 m 的深度验收，再改变左臂的模拟夹爪开度并读取反馈。示例内的参考值和阈值只适用于此合成工位。实际工位必须按目标、视角和参考量测设定。

| 指标 | 意义 |
|---|---|
| `min_pixels` | 选区像素总数下限，含无效深度 |
| `min_valid_pixels` | 选区内有限正深度像素数下限 |
| `min_valid_fraction` | 有效像素数除以选区总数，范围 0 到 1 |
| `max_spread_m` | 有效深度的 P90 减 P10 上限，米 |
| `reference_m` 和 `max_error_m` | 同一相机光轴下已知参考深度与实测中位数的绝对差上限，米。缺参考时不能通过该项 |

单独的 `check_quality` 返回 `ok` 和 `gaps`。当它是任务步骤或组合技能的前置步骤时，失败会阻断后续步骤。只有 `verification` 写在任务末尾时，它只能做事后验收。若要求每一条新动作都先采集并检查原始深度，在任务里配置 [quality_before_motion 示例](../examples/quality_guard.json)。此检查在设备提交前执行，覆盖嵌套技能、夹爪和使能，停止命令始终可请求。它不对已下发的轨迹作实时干预。仿真成对探触不能与逐条动作前的重拍要求组合。

不同视角通常需要不同的参考深度，使用 `reference_m` 时应明确指定相机。掩码有效率、深度离散度、补洞数量都不能证明绝对精度。单个参考深度仅能检验光轴 Z 方向的该项偏差，无法证明整套手眼标定、三维位置或抓取精度。语义定位可对 `objects[i].sensor_measurement` 检查原始传感器证据。

## 等待时能做什么

| 输入 | 作用 |
|---|---|
| `/retry` | 已处理外部状况，重新进入原步骤。已完成的同路径动作复用回执 |
| `/steps [{"tool":"measure","args":{"camera":"fixed"}}]` | 人工指定后续步骤，离线也能用，仍受未完成的质量检查和工位锁限制 |
| `/verify {"id":"measured"}` | 由操作者给出任务验收条件。该操作不会自动判定成功 |
| `/extend` | Apply the default increment only when one resource is unambiguous. Otherwise display the current limits. |
| `/extend 20` | Add 20 to the single blocking limit. |
| `/extend requests=20 calls=100 human=2` | Apply named positive increments atomically. Specify `rounds` or `captures` separately if needed. Send guidance separately. |
| `/pause`、`/cancel` | 暂停调度或主动取消。Ctrl+C 尝试保存为暂停，不代表设备停机 |

```bash
./run.sh jobs
./run.sh status JOB
./run.sh events JOB
./run.sh advise JOB VERSION QUESTION '/retry'
./run.sh resume JOB --platform replay
```

若原进程仍在等待，执行 `advise` 后无需执行最后一行。原进程已结束时，最后一行的工位应换成原工位。Python 的 `on_pause(result)` 可直接返回 `{"advice": "/retry"}`，也可另行写入绑定的问题答复。不要在答复中粘贴密钥。

## 预算与日志

`run` 的参数覆盖任务文件对应项，其他项保留。各项都接受非负整数。续跑继承累计用量和已追加额度。

| 启动参数 | 任务字段 | 计数方法 |
|---|---|---|
| `--max-rounds` | `budget.rounds` | 限制主规划轮。常规首次规划、取得新观测后正常进入下一轮各计一次。本地修复、R 修订、只读验收、等待和诊断均不扣主轮。 |
| `--max-model-requests` | `budget.requests` 并开启 `budget.include_review` | 前台规划、重规划、R 逐项验收、未决动作诊断和自动在线复盘共用上限。显式上限下，传输失败也消耗一次，不再自动重发。 |
| `--max-tool-calls` | `budget.calls` | 调用工具或技能及其每个子调用均计一次，包含本地重试。规划指令 `replan` 不算工具调用，`stop_motion` 不受调用上限约束。 |
| `--max-human-requests` | `budget.human` | 每个新建人工问题计一次，默认不限。等待、轮询、回复、软件锁及独立的回执对账不扣次数。 |

`./run.sh status JOB` 可查看 `main_rounds`、前台模型访问数 `requests`、分类计数 `request_counts`、工具数 `calls`、人工问题数 `human`、上限 `limits` 和主轮预估 `expected_rounds`。没有使用的计数可能尚未出现。每条 `reasoning_request` 的 `request_kind` 为 `main`、`repair`、`review` 或 `diagnosis`。自动复盘开销在 `./run.sh critic JOB` 的 `automatic.accounting` 中。只填 `budget.requests` 的旧 JSON 仍限制前台模型访问。

未配置模型请求上限时，前台初始额度取 `budget.rounds`，两者都省略时为 3。每次实际发起模型修复请求时，系统按需补一个请求名额，整项任务最多额外补 15 个，累计记在 `repair_credit`。本地复测不增加请求额度。**修复仍可能产生模型费用。** 显式设置 `--max-model-requests` 或 `budget.requests` 后不再补额，设为 0 可禁用前台模型请求。已有请求记录的旧断点保留原额度，并用历史请求数作为主轮计数起点。

例如，`--max-rounds 30 --max-model-requests 45` 允许最多 30 轮主规划，所有计入上限的访问合计最多 45 次。完成第 3 轮后，本地修复一次、R 修订两次，主轮仍为 3，模型访问从 3 增至 5，工具调用另计。任一适用上限耗尽都会等待人工，不能通过重规划或重启绕过。

A quota hold does not consume the human assistance budget. Partial extensions
keep the blocked operation pending. Retrying the same extension on the same
question is idempotent. If a new decision needs a human slot, the deferred
question is restored after that slot becomes available. An extension grants
neither motion permission nor an answer to an unrelated decision.

The default `calls` limit is 64 including nested calls. Without an explicit
limit, complex pick and place skills may raise it to 128. Captures have no
separate default cap. A bare extension doubles one unambiguous exhausted
limit, adding at least 8 calls or at least 1 unit for other dimensions.

### Short plans and measurements

An optional step field `when_true` takes a boolean reference such as
`$inspection.ok`. Missing, stale or false observations stop the dependent
operation and enter recovery. An expression cannot confer motion authority.
A queued stop retains priority. Adjacent model-planned joint queries may reuse
a matching `get_robot_state` sample once within 200 ms of acquisition. Use
`fresh=true` on the step for a separate sample. This optimization does not
serve dispatch guards or nested operations. A `snapshot_reused` event identifies
the source and version. Tool charges apply to actual calls.

An operator cleanup consisting of `remember` with optional image inspection
or overlays returns the unfinished goal and remaining steps to planning.
Only the original task can reach final verification. Past motion receipts,
reported holding and measured co-motion remain distinct evidence. A paused
job has no terminal success verdict.

### 每个故障如何计数

任务文件可配置以下字段，省略时视觉、几何、工具各按每个独立故障最多 5 次处理。

```json
{"budget": {"vision": 5, "geometry": 5, "tool": 5, "max_recoveries": 5}}
```

- 故障由阶段、目标、设备和错误类别等信息区分。首次失败不扣修复次数，同一个故障的本地刷新、备用观测和 R 修订共享额度。例如一次本地复测后，最多还可请求四次模型修订。人工作答只重新开放当前问题，其他未解决故障继续保留计数。单纯 `/extend` 不重置故障。
- `budget.max_recoveries` 限制每个故障的修复总数。`budget.vision`、`budget.geometry`、`budget.tool` 及 `budget.recovery_limits` 中的对应值均可下调，各约束取较小值。三类默认上限各为 5。人工确认后可以调整各类别额度，仍需满足任务显式设置的总上限。详见[人工设置](operator-control.md)。其他阶段保留各自的恢复规则。
- `budget.local_retries` 控制主管重新进入原步骤的次数，默认 1。`budget.max_read_methods` 控制单次只读步骤的候选数，默认 4。第二个及后续候选也扣本地修复额度。`budget.replans` 可进一步限制每个故障的模型修订次数。遇到需要人工确认的控制器状态、重复的确定性错误、服务不可用或明确的人工问题时，可以提前等待。
- 查看 `failure.origin`、`failure.category` 和 `failure.incident_id` 区分触发位置和故障。断点里的 `recovery_incidents` 保存未解决问题，`repairs` 显示各阶段最近活动的计数。恢复事件中单纯刷新依赖的 `refresh_input` 不额外扣一次故障修复。纯计算错误按实现版本和完整输入缓存，最多 128 条。重复输入命中时记录 `repeated_failure`。通信异常与真实动作不进入该计算缓存。

## 设备回执和软件锁

`PENDING` 指已登记、结果尚未落盘，`UNKNOWN` 指发送结果未知，`IN_FLIGHT` 指厂商调用返回但未确认执行结果。三者均阻止同工位新写入，停止请求例外。PiPER 会对普通 `IN_FLIGHT` 自动核实。持续运行时先尝试再次读取原动作的反馈，仍缺证据则可由在线 R 给出诊断建议。输入 `/retry` 可以重读该任务的在途反馈。模型不能代签回执。实际记录确认已完成时使用 `COMPLETED`，只有确认未发出才能用 `NOT_SENT`。仍在执行的发送过程不得提前对账。对 `PENDING` 应首先确认原发送进程已停止。

```bash
./run.sh motion-lock --platform piper
./run.sh reconcile ACTION COMPLETED --operator 姓名 --evidence '核实后的实际依据'
./run.sh unlock-motion --platform piper LOCK_ID --operator 姓名 --evidence '已核实现场状态'
```

最后一行只用于已锁停且所有动作均已核清的工位，不会复位或使能硬件。软件锁作用于共享相同 SQLite 数据库和工位 ID 的进程，无法阻止工位外部其他控制器发令。参见[硬件说明](hardware.md)。


## 预算与恢复边界

`reasoning_request` 中的 `remaining_including_current` 只表示主规划进度。`requests_remaining` 表示当前访问上限减去已使用的请求，`effective_main_remaining` 取剩余主轮与可用访问次数中的较小值。未显式限制总访问时，符合条件的修复请求仍按原有独立额度计费。核验、诊断和修复分别计入 `request_counts`。

动作已发送但中止时，对账可使用 `ABORTED` 或 `PARTIAL`，需提供操作人和依据。旧路径不能再次提交，先观测再另行规划。配置切换、任务变量和证据失效规则见[架构说明](architecture.md#执行与验收约定)。
