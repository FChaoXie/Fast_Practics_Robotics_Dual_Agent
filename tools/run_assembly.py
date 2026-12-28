"""Run an R/E session on MuJoCo only. The optional offline planner is a scripted test."""
import argparse
from contextlib import ExitStack
from dual_agent.handoff import HumanGate
from dual_agent.reasoning import PlanError
from dual_agent.session_recovery import reason_for
import json
from pathlib import Path
import sys
from assembly.client import Sim
from dual_agent.config import CONFIG
from dual_agent.system import DualAgent


def step(tool,key,**args):
    return {"tool":tool,"as":key,"args":args}


def linear(xy,z,speed=.05):
    x,y = xy
    pose = [[-1,0,0,x],[0,1,0,y],[0,0,-1,z],[0,0,0,1]]
    return step("move_l","move",arm="operator",base_T_tcp=pose,speed=speed)


class OfflineRAM:
    """Fixture-specific test policy. Receives the same JSON feedback as a provider."""
    model = "离线脚本 · RAM"
    require_global_plan = True
    def choose(self,context_json):
        ctx = json.loads(context_json)
        n = ctx["round"]
        state = ctx["variables"]
        def send(goal,observed,reason,strategy,expect,steps=None,answer=None):
            decision = dict(goal=goal,observation=observed,reason=reason,strategy=strategy,
                uncertainty="需要图像或人工复核装配结果",expected_result=expect)
            reply = {"decision":decision}
            if n==1:
                reply["global_plan"] = (
                    ["同步观察并定位内存条和插槽","抓取并检查夹持状态","对齐插槽并分段压入",
                     "释放后复拍两端，核验装配状态"] if "adjust_view" in ctx["builtins"] else
                    ["同步采集三路图像","检查视角质量并报告只读观测结果"])
            if n<=2:
                reply["estimated_rounds"] = 6
            if answer is not None:
                reply["answer"] = answer
            else:
                reply.update(steps=steps)
                reply["continue"] = True
            return json.dumps(reply,ensure_ascii=False)

        if ctx["feedback"] and isinstance(ctx["feedback"],dict):
            return send("中止并复核",str(ctx["feedback"]),"预检未通过","停止提交运动","检查状态",
                        answer="REVIEW · 预检拒绝，未重试")
        shot = step("capture_after_move","views")
        if n==1:
            return send("建立初始观测","尚无快照","先观察操作区","采集三路 RGB-D","获得初始视图",
                  [step("capture_multi","start"),step("evaluate_view","quality",frame="$start.right_wrist")])
        if n==2:
            info = state["quality"]
            if "adjust_view" in ctx["builtins"] and (ctx["calls_left"]<37 or ctx["requests_left"]<5):
                raise ValueError("离线装配需要至少 39 次工具预算和 6 轮规划")
            if "adjust_view" not in ctx["builtins"]:
                return send("只读检查",str(info),"无运动授权","保留快照","人工复核",answer="只读采集已完成")
            return send("从侧面重新测量",str(info),"验证观察臂换位并保持执行臂静止",
                "观察臂转动后采集并定位","获得抓取点与插槽中心的平面坐标",
                [step("adjust_view","view_motion",delta_rad=.10),shot,
                 step("measure_assembly","centers",views="$views",part="ram")])
        centers = state["centers"]
        pick,slot = centers["pick_xy"],centers["fixture_xy"]
        if n==3:
            return send("夹取内存条","抓取中心 XY 为 %.2f、%.2f mm"%(pick[0]*1000,pick[1]*1000),"双腕测量给出了抓取中心","下探、闭合、抬升并复拍",
                "检查夹爪实际开口",[linear(pick,.081),linear(pick,.019),
                  step("grip","grasp",arm="operator",width=.0006),linear(pick,.075),shot])
        operator = ctx["robot_state"]["operator"]
        width = operator["width"]
        if n in (4,5) and not .0016<=width<=.006:
            return send("停止搬运",str(width),"夹爪开口异常","保留现状","复核抓取",
                        answer="REVIEW · 抓取状态异常")
        if n==4:
            return send("移动至插槽上方",f"夹爪开口 {width*1000:.2f} mm","开口符合测试工件范围",
                "沿测得的插槽中心接近","检查接近位置",[linear(slot,.075),linear(slot,.033),shot])
        if n==5:
            return send("分段压入并释放","插槽中心 XY 为 %.2f、%.2f mm"%(slot[0]*1000,slot[1]*1000),"夹持状态仍符合范围","按测试台尺寸分段直线下降",
                "释放后重新采集",
                [linear(slot,.033-.0005*i,.009) for i in range(1,19)]+[
                    step("grip","released",arm="operator",width=.035),linear(slot,.075),shot,
                    step("check_ram_edges","edges",views="$views",fixture_xy=slot)])
        edges = state["edges"]
        summary = ("左右上沿 %.2f / %.2f mm，高度差 %.3f mm" %
                   (edges["left_m"]*1000,edges["right_m"]*1000,edges["difference_mm"])
                   if edges["status"]=="measured_only" else "可见边缘不足，无法测量两端高度")
        return send("复核装配",summary,"画面不能证明卡扣锁定","保留最终三路画面",
                    "独立验收入槽状态",answer="REVIEW · "+summary+"，需复核入槽状态")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=("ram","lpeg","peg"),required=True)
    p.add_argument("--brief")
    p.add_argument("--planner",choices=("auto","chat","offline"),default="auto")
    p.add_argument("--monitor",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--allow-motion",action="store_true")
    p.add_argument("--allow-images",action="store_true")
    p.add_argument("--runs",type=Path,default=Path(__file__).resolve().parents[1]/"runs")
    p.add_argument("--max-requests",type=int,default=CONFIG.assembly_agent.max_requests)
    p.add_argument("--max-calls",type=int,default=CONFIG.assembly_agent.max_calls)
    p.add_argument("--seed",type=int,default=42)
    args = p.parse_args()
    offline = args.planner=="offline"
    if offline and (args.task!="ram" or args.brief):
        p.error("offline 只支持固定 RAM 测试，指定任务描述请用 auto 或 chat")
    if min(args.max_calls,args.max_requests)<1:
        p.error("预算必须为正整数")
    goal = args.brief or {"ram":"将内存条插入对应插槽并检查两端",
                         "peg":"将圆柱插销插入圆孔","lpeg":"将 L 型插销插入对应插槽"}[args.task]
    gate = HumanGate(domain="assembly")
    try:
        with ExitStack() as stack:
            while True:
                try:
                    agent = DualAgent(runs=args.runs,planner="local" if offline else args.planner,
                                      provider=OfflineRAM() if offline else None,monitor=args.monitor)
                    gate.control = agent.control
                    if agent.reasoning.provider is None:
                        raise PlanError("未配置规划模型，请检查项目根目录的 api_key.txt")
                    break
                except Exception as exc:
                    gate(dict(phase="init",reason=reason_for(exc)))
            gate.publish("RUNNING")
            print("装配任务",gate.job,file=sys.stderr,flush=True)
            while True:
                try:
                    cell = stack.enter_context(Sim(args.task,seed=args.seed))
                    break
                except Exception as exc:
                    gate(dict(phase="sim_init",reason=reason_for(exc)))
            while True:
                try:
                    s = stack.enter_context(agent._session(cell,
                        title=("离线脚本" if offline else "Agent")+" · "+goal,allow_images=args.allow_images,
                        allow_motion=args.allow_motion,max_calls=args.max_calls,max_requests=args.max_requests,
                        on_pause=None if offline else gate))
                    break
                except Exception as exc:
                    gate(dict(phase="session_init",reason=reason_for(exc)))
            result = s.run(goal)
            if offline:
                gate.publish("FINISHED",stats=s.stats())
            print(json.dumps(dict(result=result,stats=s.stats(),job=gate.job,
                                  run=str(s.trace.path) if s.trace else None),
                             ensure_ascii=False,indent=2))
    except KeyboardInterrupt:
        gate.publish("CANCELLED")
        print("已由操作员取消任务",file=sys.stderr)


if __name__=="__main__":
    main()
