# 双 PiPER 的臂间胶囊检测

双臂工位 [piper.json](../configs/piper.json) 默认启用。采用现有的工位台账串行发令，假定每次只有一条臂运动，另一条臂保持静止。单臂工位 `piper_left` 没有对侧读数。即使后臂断电或静止，只要它仍在左臂工作范围内，单臂配置就无法防范与它的碰撞。

## 发令流程

1. `Invocation.submit` 在新写入时调用 `action_feedback.prepare`。移动、相对移动、观察换位、抓放、恢复步骤和自定义技能通过同一个动作入口。纯查询、拍照、使能、停止和核对原动作回执不触发胶囊计算。
2. `move_j` 对已校正关节角插值。`move_l` 在设备下发坐标系中插值，默认使用法兰，配置 `pose_frame=tcp` 时使用 TCP。每个姿态转换至 TCP 后求 IK。双臂检查的直线路径至少取 7 个 IK 样本，平移步长至多 25 mm，姿态步长至多 10°。加密时保留原始时间节点用于已有速度和加速度检查。
3. 通过运动学检查后读取对臂当前关节、速度、控制器状态和驱动故障。只在同一条指令的邻域搜索中共用对臂快照。若任务明确允许 `nearby`，碰撞候选会被跳过，继续在给定容差内寻找候选。未授权时不改变目标。夹爪开合只检查当前双臂姿态，使用覆盖 0–70 mm 全行程的手指包络。
4. 完成动作台账占位后，在 SDK 写入前再读取两臂反馈，复核两臂停稳、状态新鲜、无故障，且相对计算时的几何位移上界之和在预留余量内。这一步不重复求 IK。复核失败记录 `NOT_SENT`，不会伪造已发令或已完成的回执。碰撞模型或状态缺失时禁止相关动作，停止命令不依赖胶囊模型。

## 模型和参数

[胶囊参数](../configs/piper_capsules.json) 的端点和半径使用米。每臂包括基座、六个连杆、夹爪主体、两指和 Gemini 305 腕机，共 11 个胶囊。用当前改进 DH 和双臂基座标定把所有胶囊置于 `left_base`。每个姿态测试 121 对，并保留最接近的部件名称。关节角用 `get_joints.q_rad`，不再加零位补偿。

本体和夹爪采用[松灵 PiPER 对应版本碰撞网格](https://github.com/agilexrobotics/piper_ros/tree/ac41fcbcdda598f01b51cf6175ed9a24d0dacadc/src/piper_description)。夹爪的每根手指分别包住开闭两端的所有网格顶点。若有同版本的原始模型，可运行 `./run.sh python -m tools.fit_piper_capsules /path/to/src/piper_description` 复核。运行时只需 JSON。腕机按[厂商公布的外形](https://www.orbbec.com/gemini-305/)及标定光心包络，假设光心在机身内。支架、线缆、携带物和其他附件未建模。

| 工位参数 | 当前值 | 含义 |
|---|---:|---|
| `min_clearance_m` | 0.030 | 预留的臂间净距 |
| `max_drift_m` | 0.005 | 从计算到发令期间，两臂关节变化可能带来的胶囊位移上界之和 |
| `max_samples` | 2049 | 每条候选的胶囊采样预算，耗尽仍未判定时拒绝下发 |

以上为初始工程设置，尚未通过现场制动距离、标定精度和跟踪误差验证。规划时需要净距严格大于两项距离之和，即 35 mm。发令前复核允许的变化上界为 5 mm。模型和间距参数都计入工位版本。修改前应核对未完成的动作，版本变化会影响旧回执的自动核对。

对一段关节线性插值，令每个关节到下游胶囊轴线端点的最大距离上界为 `reach[j]`。取 `L = sum(abs(delta_q[j]) * reach[j])`，两端净距为 `da` 和 `db`。由三角不等式，区间净距下界为 `(da + db - L) / 2`。若不能据此确定整段满足间距，则递归检查中点。这个界仅针对预测的关节折线。直线 IK 分支、实际控制器插值、反馈延迟和外部指令都可能产生偏差。

## 离线使用

以下命令均不连接设备。示例中的零角度只是数学输入。

```bash
./run.sh --database :memory: call check_inter_arm_collision --platform piper \
  --args '{"arm":"left","path_rad":[[0,0,0,0,0,0]],"peer_q_rad":[0,0,0,0,0,0]}'
./run.sh python -m tools.benchmark_inter_arm --repeats 1000
./run.sh python -m unittest tests.motion.test_capsules tests.motion.test_inter_arm tests.adapters.test_piper_closed_loop
```

`check_motion` 和 `plan_nearby` 同时提供 `seed_rad` 与 `peer_q_rad` 可离线复现双臂预演。省略对侧角度时只报告单臂运动学。实际执行不信任任务传入的对侧姿态。单独的 `preview_motion` 保持原来的后端语义。

查看任务的 `motion_check`、`nearby_search` 或 `gripper_collision_check` 事件。报告中的 `inter_arm.min_distance_m` 是已评估样本的最小有符号净距，负值表示包络重叠。`pair` 按运动臂、对臂排序。`path_fraction` 表示样本在预测路径中的比例，不能直接换算成时间。`samples` 含自适应补点。`elapsed_ms` 只统计该候选的几何计算，不含模型初始化、IK、CAN、日志和下发。判定应检查 `gaps`，单独的 `collision_checked=true` 仅说明做过检查。

| 事件或错误 | 含义 |
|---|---|
| `inter_arm_collision` / `inter_arm_clearance` | 包络重叠或净距不够，拒绝该候选 |
| `inter_arm_sample_budget` | 采样预算内未能确认间距 |
| `inter_arm_configuration` / `inter_arm_feedback` | 模型、标定、对臂状态或反馈缺失，或对臂仍在运动 |
| `inter_arm_state_changed` / `inter_arm_stale_snapshot` | 发令前检测到位移过大或反馈过期，需从当前状态重新计算 |

检查仅覆盖经过 Harness 的双臂串行动作。直接调用 SDK、手动拖动、两个控制源同时驱动机械臂及同步双臂轨迹均不在覆盖范围内。未加入自碰、环境检查或在途实时制动。模型检查不能替代工位的硬件安全保护。
