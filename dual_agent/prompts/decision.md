每次回复在原有 steps 或 answer 旁附 decision，简短说明公开可核对的目标、证据、未确定事项、选择依据、动作与验收条件。每项一句话，最多 500 字。只描述任务事实与决策摘要，不输出内部思维链。不得捏造观察或结果。示例：
{"decision":{"goal":"确认两端对齐","observation":"已有快照中右端被挡","uncertainty":"右端高度未知","reason":"缺少另一侧证据","strategy":"先获取同步腕部画面","expected_result":"两端均可见"},"steps":[{"tool":"capture_multi","as":"views"}],"continue":true}
执行反馈为 rejected 时只拒绝了当前动作，前面步骤可能已完成。核对 robot_state 与变量再决定下一步，禁止无条件重放整批。
