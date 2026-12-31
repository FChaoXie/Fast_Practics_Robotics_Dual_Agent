（1）可迁移、高解偶：无论那种任务、无论那种机器臂、无论机器臂数量、无论是真实环境还是仿真环境，我这个harness都可以快速部署和可恢复，即使某个机器臂出现故障，依然可以实时调整继续执行任务；而且仿真和真机都可以使用相同的工具和技能
（2）高度自主性和高度智能化：三种Agent负责不同的分工，R会对整个任务进行判断，给出全局计划，然后根据实际情况调用工具或者技能，也可以创建工具和技能；E负责执行R的指令，E还会根据轮数督促R尽快完成任务，越到后面督促越厉害，
（3）具有高度自主性和恢复机制：harness在初步规划后，在两次尝试获取视觉信息后,即使信息不全，依然会控制真机机器臂尝试完成任务，而不会重复计算位姿，根据尝试结果再次调整；而且具备三级恢复机制：本地恢复，大模型推理恢复，人工任务，harness禁止擅自退出任务。



cd /home/qingshi/Documents/project/FPMA 
./run.sh python piper_dual_enable.py 
HARNESS_VISION_SERVICE=managed ./run.sh run \
  --platform piper \
  --planner model \
  --dashboard \
  --max-model-requests 50 \
  --max-tool-calls 500 \
  --max-human-requests 5 \
  --task examples/install_ram_slot4.json
```

(1)检查变量id使用逻辑，不要重启任务后产生id错误，使用之前id等
