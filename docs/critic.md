# 任务结束后的自动复盘和候选技能

[Local experience, evidence and budgets](critic-experience.md) · [Offline comparisons](critic-evaluation.md)

## 触发条件与计费

执行器把 `SUCCEEDED` 或 `CANCELLED`、最终事件和复盘请求放进同一个 SQLite 事务，使用任务 ID 和结束版本去重。一次人工等待、暂停、恢复、动作对账或 `call` 工具调用均不会触发终态复盘。重新打开同一已结束任务不会重发复盘请求。

C produces a local report even when all execution requests have been spent. New jobs default to zero online review requests. For an optional online review, use `--max-review-requests 1` with a model-enabled planner. With `--max-model-requests 100`, execution gets 99 requests and the review gets at most one. A task with no explicit overall ceiling keeps the normal execution allowance. Changing a total through operator controls includes any existing reservation.

C uses the reservation only for unresolved problems with repeated failures, significant recovery work or conflicting evidence. The online input contains bounded statistics and evidence references, with up to 4,096 bytes of context and a 768-token completion limit on the built-in client. The local report retains the full evidence. A model response is an unverified hypothesis and cannot register a skill, update an acceptance label or trigger actions.

Legacy jobs with an existing shared review allowance can spend only the remaining total. Reattachment does not enlarge that total. `--planner local` remains offline.

## 查看结果和恢复后台工作

```bash
./run.sh jobs
./run.sh critic JOB_ID
```

The plain command reads the report. `critic JOB_ID --model` reuses the saved response or attempts the same due, authorized queue entry. It cannot open a new review slot. Inspect `automatic.accounting` for the reserved request, outcome, elapsed time and reported usage. A worker records its claim before delivery. A timeout or uncertain delivery preserves the local report and prevents a second paid attempt.

通常无需干预。如需单独处理积压的队列，在同一模型配置下执行以下命令。省略 `--online` 时只处理到期的离线任务。

```bash
./run.sh python -m harness.review --database runs/tasks.sqlite3 --online
```

## 候选验证与版本

Local rule-based candidates retain their validation records in `review_candidates`. Online hypotheses are excluded. Activation still requires a separate explicit command.

| 状态 | 含义 |
| --- | --- |
| `CANDIDATE` | 需要独立场景、缺少测试或依赖已变化。运动技能和外部包不会进入自动回放 |
| `VALIDATED` | 在固定离线回放或给定单测上通过，结论仅适用于所列样例 |
| `QUARANTINED` | 定义无效、执行异常或样例失败，不能通过候选激活入口发布 |

内置颜色深度候选在独立的回放工位测试红色工件、缺失深度和蓝色夹具。普通声明式计算候选可附 `tests` 数组，单项含 `args`、`expected`，可加 `path` 列表选择输出字段或用 `expect_gap` 验证失败分支。`independent_cases` 区分内置独立样例和模型自己编写的测试。测试不连接 PiPER，也不证明新动作在现场能够成功。

人工确认候选后可以显式发布。同名同版本不可覆盖，发布前会再核对依赖版本。若有历史版本，可按版本回退。通过 `get_review(log, job_id, library)` 可读取 `deployment` 中的当前激活状态、冲突和回退点。

```bash
./run.sh activate-candidate CANDIDATE_ID
./run.sh revert SKILL_NAME --version PREVIOUS_VERSION
```

## 读一条执行轨迹

```python
from harness.journal import Journal
from harness import critic

log = Journal()
try:
    events = log.events("替换为实际任务 ID", with_seq=True)
finally:
    log.close()

report = critic.analyze(events)
print(report["first_deviation"], report["final_blocker"], report["metrics"])
```

- `first_deviation` 返回首个可定位的异常事件下标、工具名和原因。一次失败后成功换相机，仍会保留最初的异常。
- `failure_chain` 按事件顺序保留故障和处理经过。旧版没有记录底层工具时，复盘会对照同一错误的嵌套调用及回执路径。每条记录都带任务内下标，使用 `with_seq=True` 时还带全局事件号。取消任务会保留最近记录的技术阻塞点 `final_blocker`，成功时该字段为空。
- `metrics.upstream_refreshes` 包括新版 `fact_refresh` 和旧版 `refresh_input`。`recoveries` 仅统计本地恢复和模型恢复。查看 `plan_revisions`、`human_requests` 和 `human_interventions` 可以分别获取计划修订、人工请求和匹配答复的次数。`request_counts` 按用途统计模型请求，旧记录缺失用途时标为 `unclassified`。
- `depth_issue_events` 按相机统计深度相关异常事件。一个异常可能同时产生测量、验收和恢复事件。实际采集次数见 `metrics.captures`。
- `tool_versions` 统计每个工具版本的调用次数。`advice` 给出后续任务可参考的建议。观察到区域测量时，`proposal` 会包含将测量和质量检查串联的模板。它不继承原任务的机位、颜色或验收值。
- 候选 `inspect_color_depth` 接收 `camera`、`selector`、`criteria`，输出 `measurement` 和 `quality`。调用方以实际观测和任务验收规则判断结果。分析器目前只提议这一类组合，未识别的故障会提供定位线索。

## 对照实验

`critic.compare(baseline, candidate)` 的两个参数各为一组执行轨迹，每条轨迹均为事件列表。应使用相同任务、输入、初始场景和预算，并将未用于生成候选的工位留作独立测试。

```python
baseline = [[{"kind": "result", "status": "REVIEW", "ground_truth": False}]]
candidate = [[{"kind": "result", "status": "SUCCEEDED", "ground_truth": True}]]
print(critic.compare(baseline, candidate))
```

实验报告包含样本量、成功率、平均采集次数、平均规划轮数、平均恢复次数和平均耗时。`verified_lift_rate` 通过动作回执去重，统计有回执的试提中确认持物的比例。`recovery_rate` 为有恢复记录的任务中最终通过验收的比例。没有对应分母时返回空值。优先使用最终事件的 `elapsed_ms`，否则使用首末时间戳之差，这可能包含等待人工回复的时间。`ground_truth` 由独立评测者提供，表示该任务是否确实达标。只有提供该布尔标签的样本才会计入 `labeled_runs`，完全没有标注时 `false_passes` 返回空值。

## 发布和回退

```python
from tempfile import TemporaryDirectory

with TemporaryDirectory() as root:
    proposal = critic.analyze([{"kind": "tool", "name": "measure", "version": "1"}])["proposal"]
    critic.release(root, proposal)
    snapshot = critic.load(root)
    critic.release(root, dict(proposal, version="1.1.0"))
    critic.revert(root, proposal["name"])
    assert critic.load(root) == snapshot
```

示例使用临时目录。实际发布时把 `root` 替换为项目的发布目录。每个目录拥有独立的 `releases.sqlite3`，与工位命令记录分开。每次显式发布只新增一个版本，相同名称和版本不能覆盖。回退以同名技能的发布顺序为准，也可用 `critic.revert(root, name, version)` 指定历史版本。`critic.load(root)` 取得每个技能当前活动版本的独立副本。已载入的会话继续使用原来的定义。
