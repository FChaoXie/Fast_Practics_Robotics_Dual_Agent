"""Opt-in live integration. Uses the requested official model and synthetic inputs only."""
import json
from pathlib import Path
import sys
from uuid import uuid4
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dual_agent.reasoning import ChatPlanner,MODEL,EFFORT
from dual_agent.system import DualAgent
from dual_agent.vision_tools import RGBD
from dual_agent.sim import VirtualStation

def run(case):
    dest=ROOT/"runs"/("astra-"+case+"-"+uuid4().hex[:8])
    provider=ChatPlanner(official=True)
    agent=DualAgent(runs=dest,provider=provider,backend="inprocess")
    report=dict(model=MODEL,reasoning_effort=EFFORT,case=case)
    if case=="stats":
        frame=RGBD(np.arange(192,dtype=np.uint8).reshape(8,8,3),None,None)
        brief="对全图红通道的所有像素做 Shapiro-Wilk 正态性检验。需要 scipy.stats.shapiro 标准实现，输出 w_stat 和 p_value。"
        out=agent.observe(frame,brief=brief,job="run")
        report.update(status=out["status"],result=out.get("tool_result"),
                      errors=[e for e in out.get("events",[]) if e["event"] in ("tool_error","tool_unavailable")])
        if out["status"]=="OBSERVED":
            row=out["tool_result"]["rows"][0]
            assert 0<row["w_stat"]<=1 and 0<=row["p_value"]<=1
            again=agent.observe(frame,brief=brief,job="repeat")
            report["cached"]=again["tool_result"]["reused"]
            assert report["cached"] and again["tool_result"]["rows"]==[row]
    elif case=="rounds":
        station=VirtualStation(sensor="bad_depth",target_slot=3,contact_slot=2)
        out=agent.simulate(brief="根据当前画面和力觉试探，找到稳定接触位置并退回。",station=station,job="run")
        report.update(status=out["execution"]["status"],
                      reminders=[e["round_instruction"] for e in out["events"]
                                 if e["event"]=="reasoning_request"],
                      returned=not station.state.extended and station.state.slot==0)
    elif case=="motion":
        station=VirtualStation(sensor="bad_depth",target_slot=3,contact_slot=2)
        brief="在模拟工位试探接触，用新搜索策略按 0、2、1、3 的固定顺序依次选择尚未试过的位置，接触成功即结束。现有的侧向修正不符合该顺序。"
        out=agent.simulate(brief=brief,station=station,job="run")
        report.update(status=out["execution"]["status"],submissions=len(station.sent),
                      candidates=[e["candidate"] for e in out["events"] if e["event"]=="motion_policy"],
                      returned=not station.state.extended and station.state.slot==0)
    elif case=="formula":
        frame=RGBD(np.arange(192,dtype=np.uint8).reshape(8,8,3),None,None)
        out=agent.observe(frame,job="run",brief="用公式计算全图红通道最大值与绿色通道平均值的差，输出 red_green_diff。")
        report.update(status=out["status"],result=out.get("tool_result"))
        assert abs(out["tool_result"]["rows"][0]["red_green_diff"]-93.5)<1.e-6
    else:
        raise ValueError("stats / motion / formula / rounds")
    report["reasoning"]=out["progress"]["reasoning"]
    report["model_match"]=str(provider.last_model).startswith(MODEL)
    report["basis"]=(out["plan"].get("admission") or {}).get("basis")
    report["packages"]=out["plan"].get("tool",{}).get("packages",[])
    (dest/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(dest/"summary.json")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    assert report["model_match"]
    if case=="rounds":
        summary=report["reasoning"]
        assert report["status"]=="VERIFIED_SIM" and report["returned"]
        assert summary["initial_estimate"] and summary["estimated_at"]==2
        assert summary["round"]>=2 and len(report["reminders"])==summary["round"]-1
        return
    assert report["basis"]=="missing"
    if case=="motion":
        assert report["status"]=="VERIFIED_SIM" and report["candidates"]==[0,2] and report["returned"]
    else:
        assert report["status"]=="OBSERVED"

if __name__=="__main__":
    run(sys.argv[1])
