# 任务结束后的自动复盘和候选技能

[Local experience, evidence and budgets](critic-experience.md) · [Offline comparisons](critic-evaluation.md)

## 触发条件与计费

执行器把 `SUCCEEDED` 或 `CANCELLED`、最终事件和复盘请求放进同一个 SQLite 事务，使用任务 ID 和结束版本去重。一次人工等待、暂停、恢复、动作对账或 `call` 工具调用均不会触发终态复盘。重新打开同一已结束任务不会重发复盘请求。

本地 C 从本次任务的事件中找出首次偏差、相关工具版本、重复失败、人工介入和验收结果。在线模式下，C 将脱敏后的摘要、事件序号、目标、验收条件和工具版本送给 R，要求解释原因、给出证据、复用建议、收益、风险、回退建议和候选测试。长轨迹保留首尾片段、首次偏差以及中间的故障、底层工具、回执、恢复决策和已匹配的人工建议，并注明省略条数。不会附上原始图像。R 的响应只进入复盘和离线验证，不会提交新动作。

- `--planner local` 只做本地复盘。离线结果为 `LOCAL`，不会在下次联机时自动上传。
- 命令行的 `--planner auto`（默认）与 `--planner model` 都配置在线复盘，在额度允许时，前台只执行本地步骤也可能触发在线复盘。常规 `JsonModel` 和文件数据库使用独立进程，调用端可直接返回。Python 可通过 `ToolSession(..., review_model=callable)` 注入独立模型。内存台账和注入的普通函数在结果提交后同步处理。
- 执行阶段的 `reasoning_requests` 单独统计实际规划请求，`planning_rounds` 包含本地规划。复盘耗时、向 R 请求次数及服务返回的令牌用量保存在 `automatic.accounting`。默认复盘独立计量，前台的一次逻辑请求可能包含传输层重试。
- 指定 `run --max-model-requests N` 或设置 `budget.include_review=true` 时，自动复盘只能使用前台剩余额度。每次领取在线复盘任务占用一个名额，包括可能已经发送过的中断请求。显式命令行上限关闭传输层隐式重试。无额度时保留本地复盘，状态为 `LOCAL`，原因为 `model_budget_exhausted`。另行手动执行 `critic JOB --model` 属于单独请求，不受本次运行额度限制。

## 查看结果和恢复后台工作

```bash
./run.sh jobs
./run.sh critic JOB_ID
```

普通 `critic` 命令只查看结果，任务结束时不需要手动调用。`automatic` 中的 `local` 是规则报告，`model` 是 R 的答复，`candidates` 是待评审的候选。状态 `PENDING`、`RUNNING`、`RETRY`、`DONE` 分别表示排队、处理中、稍后重试和在线复盘完成。旧任务或未结束的任务没有终态复盘记录。

Automatic review defaults to one online attempt. Set `run --max-review-requests 0` for local analysis only. A positive value above one permits additional attempts subject to the global cap. A lost response or an expired ten-minute lease still spends its attempt. Explicitly permitted retries use exponential backoff. The worker disables implicit transport retries.

通常无需干预。如需单独处理积压的队列，在同一模型配置下执行以下命令。省略 `--online` 时只处理到期的离线任务。

```bash
./run.sh python -m harness.review --database runs/tasks.sqlite3 --online
```

## 候选验证与版本

C 和 R 的候选进入台账的 `review_candidates`，内容相同且验证记录相同的候选共享 ID。候选和发布目录分开管理。控制器和正在运行的会话不会自动加载新版本。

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
