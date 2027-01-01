# FPMA 变量更新、恢复与离线验证

## Execution epochs and live values

A new job starts with an empty fact store. A dashboard reattachment preserves the existing
question. An executor that actually resumes an existing job claims a new `run_epoch` once.
The journal compares the job ID, execution epoch and `checkpoint_version` on save and dispatch.
A late callback cannot overwrite a newer snapshot. Receipts stay attached to their action IDs.

- Prefer symbolic references to measurements, including inside nested arguments and `when_true`.
  On refresh the old branch becomes unavailable first. Pure descendants can be recomputed.
  Missing measurements remain unavailable until acquisition succeeds.
- Identify equivalent outputs with `target_id`, `feature` and, when tools differ, a common
  `semantic_id`. Use distinct `sample_id` values for independent exposures in a multi-view estimate.
  A different instance or reference frame requires an explicit new association.
- If a plan copies measured numbers, include the exact source references in `depends_on`.
  The copy is pinned to those versions. Regenerate it after a dependency changes. An unbound
  legacy model pose needs a new plan on restart. Pixel coordinates belong to one exposure.
- Inspect `history.fact_versions`, `history.unavailable_facts` and the action intent's
  `input_versions` to trace the command. The history area keeps the most recent archived value
  per name for review. It supplies no live evidence. Existing holding decisions, operator
  restrictions, action receipts and spent quotas survive restarts.

## 从一次内存条定位失败看恢复的边界

历史任务 `6f8fb6456504498d9b75bfef48baf609` 中，左腕第一次选择的槽位位于候选列表索引 1。后腕分割失败后，旧执行器刷新了左腕的输入，新分割只剩索引 0。后续步骤仍读取 `$slot4_left_seg.masks.1`，导致越界。即使手动改成 0，也无法保证以后索引 0 一直代表同一物体。

以下是对原任务已保存的四组掩膜进行离线回放的结果。每次把原分割结果写回相同变量，第一次登记面积和别名，之后由执行器更新两层依赖。回放只验证已有候选被选中后的数据传递，不能证明原分割一定对应正确的物理插槽。

| 原工具事件序号 | 候选数 | 原记录选择的索引 | 重算面积与别名值，像素 |
|---|---:|---:|---:|
| 776 | 2 | 1 | 2699 |
| 838 | 1 | 0 | 2876 |
| 869 | 1 | 0 | 2883 |
| 967 | 1 | 0 | 2546 |

同一任务中，左臂早在事件 704 就有未到位反馈。12 个静稳采样窗口中，控制器仍未报告到位。事件 1009、1022 的两次回执为 `NOT_SENT`。旧日志把外层换视失败归为视觉问题，实际阻塞发生在 `probe_view → adjust_view → move_l` 发令检查。事件 1054 的另一个候选通过几何预演，事件 1087 中左臂仍未到位。历史记录没有控制器先前跟踪的完整目标，无法由这些数据判断硬件未到位的根因。

可从项目根目录只读检查已存在的任务记录。该命令只读数据库，不连接控制器。

```bash
./run.sh python -m tools.motion_history 6f8fb6456504498d9b75bfef48baf609
```

## 如何编写能随上游更新的步骤

```json
[
  {"tool":"capture_keyframe","as":"left_frame","args":{"camera":"left_wrist","save":true}},
  {"tool":"segment","as":"slot","target_id":"slot4","args":{"frame":"$left_frame","target":"DIMM slot"}},
  {"tool":"mask_stats","as":"slot_stats","args":{"mask":"$slot.selected_mask"}},
  {"tool":"remember","args":{"name":"slot_area","value":"$slot_stats.pixels"}}
]
```

示例仅展示变量引用。实际任务需要用证据确定四号槽。给步骤写 `target_id` 只能关联目标，不能替代身份确认。

- 任务中的 `$变量.字段` 描述依赖。写入同名变量时，先撤下所有受影响的旧值和验收来源，再按依赖顺序更新别名和本地纯计算。已经复制为数字的常量没有可追溯的引用关系。
- 需要重新分割、读设备或补充证据的分支会先失效，再在有需要时恢复。失效期间不向 R 暴露旧值。对不同物体、不同场景或跨帧像素框，必须重新绑定。显式检查某个非选中候选时，索引只在原分割版本内有效。
- 设备动作、发布、落盘等有外部影响的结果保留为历史快照。变量刷新不能改变已经发生的动作或自动重发命令。
- 同进程优先使用原始数组。重启后可从本任务目录恢复仍匹配帧、相机、标定和动作记录的 RGB-D 关键帧。普通未保存帧无法凭日志里的形状还原像素，确需用到时才重新采集。现场已改变时，用新的 `step_id` 明确要求重拍，再按新图定位。
- 保留同一待处理目标的 `target_id`，区分不同物体或操作。补充方位信息后可以继续在原图搜索。不要通过改名绕过同一故障的次数限制。

## 二十项架构检查

| 序号 | 执行原则 | 主要验证位置 |
|---:|---|---|
| 1 | 计划记录输入版本，原图像素框不能换帧使用 | test_fact_store |
| 2 | 上游改写时同步多层引用、别名和纯计算 | test_fact_store |
| 3 | 只刷新受影响的观测分支 | test_fact_store、test_advice |
| 4 | 缓存和已保存关键帧优先，跨进程核对来源 | test_fact_store、test_session |
| 5 | 错误参数不触发换相机，已知相同异常不重复计算 | test_incident_recovery |
| 6 | 嵌套失败保留最底层工具、设备、路径和回执 | test_incident_recovery |
| 7 | 视觉、几何、通用工具各最多 5 次，本地与 R 合计 | test_incident_recovery |
| 8 | 按独立故障登记，改计划不自动获得新额度 | test_incident_recovery |
| 9 | 人工干预只重置当前问题，累计调用数保留 | test_incident_recovery、test_managed_recovery |
| 10 | 分开显示几何可行、控制器就绪、发送和完成 | test_motion_history、test_motion_feedback |
| 11 | 分开等待新鲜反馈和等待实际到位 | test_motion_feedback |
| 12 | 对同一物体的点云统计、包围盒和直线拟合分别累计 | test_exploration |
| 13 | 试探候选和普通执行共享默认角色与显式绑定 | test_exploration |
| 14 | 允许只读补证，保留原质量条件和输入保护 | test_incident_recovery、test_exploration |
| 15 | 区分存在候选和已确定目标，空选择不可作为整图掩膜 | test_segmentation_search、test_fact_store |
| 16 | 复用计划前缀时检查目标、场景、依赖和来源 | test_incident_recovery、test_session |
| 17 | 验收追溯父变量版本、动作和标定 | test_fact_store、test_completion |
| 18 | 刷新、恢复、重规划、人工求助分别计数 | test_critic、test_auto_review |
| 19 | 复盘保留首次偏差、故障链、最终阻塞和关键回执 | test_motion_history、test_auto_review |
| 20 | 保留当前证据和引用，压缩未变化的大结果与已完成历史 | test_fact_store、test_recovery |

## 运行与检查

`--max-rounds` 控制主规划进度。`--max-model-requests` 限制实际请求，费用控制优先。未设置请求总上限时，默认每项任务额外提供最多 15 次模型修复请求，按使用量增加。额度不足时保留任务等待人工处理。上传图片没有应用层张数上限，服务端拒绝超大请求时才压缩或分批。分批的中间答复只有描述权，不能下发动作或确认验收。

```bash
./run.sh python -B -m unittest discover -s tests
```

详细规则见[任务恢复](recovery.md)、[运动反馈](motion_feedback.md)、[视觉服务与候选选择](learned_vision.md)和[自主执行](autonomy.md)。
