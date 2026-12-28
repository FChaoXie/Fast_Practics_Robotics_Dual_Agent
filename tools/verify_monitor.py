"""End-to-end example using MuJoCo and scripted replies. No online requests, no hardware."""
import json

from assembly.client import Sim
from dual_agent.system import DualAgent
from dual_agent.monitor.server import state


class OfflinePlanner:
    model = "离线模拟回复"

    def __init__(self):
        self.requests = 0

    def choose(self,context_json):
        self.requests += 1
        steps = []
        if self.requests==1:
            steps.append(dict(tool="create_skill",args=dict(name="observe_table",
                description="同步采集三路画面，提取主视角图像",steps=[
                    {"tool":"capture_multi","as":"views"},
                    dict(tool="get_rgb",args=dict(frame="$views.main"))])))
        steps.extend([{"tool":"observe_table","as":"rgb"},
                      {"tool":"inspect_image","args":{"image":"$rgb"}}])
        return json.dumps(dict(steps=steps,estimated_rounds=self.requests+1))

    def choose_images(self,context_json,images):
        self.requests += 1
        assert len(images)==1 and images[0].startswith("data:image/jpeg")
        return json.dumps(dict(answer="已收到换位后的主视角预览，保留两组快照供对照。"
            if self.requests==4 else "已收到初始主视角预览，保留当前快照作为对照。"))


def main():
    planner = OfflinePlanner()
    agent = DualAgent(provider=planner,monitor=True)
    with Sim("peg") as cell, agent._session(cell,allow_images=True,title="观察臂换位复核 · 离线演示") as s:
        path = s.trace.path
        s.run("采集三路画面，查看主相机的初始视角")
        q = cell.state("observer").q
        q[0] += .14
        cell.move_j("observer",q)
        s.run("观察臂已换位，重新采集三路画面并查看主视角")
        assert s.stats()["captures"]==2
        assert s.stats()["requests"]==planner.requests==4
    events = state(path.parent,path.name)["events"]
    captures = [e for e in events if e["kind"]=="snapshot"]
    assert len(captures)==2 and len([e for e in events if e["kind"]=="motion"])==1
    assert [e["turn"] for e in events if e["kind"]=="reply"]==[1,2,3,4]
    for shot in captures:
        assert len(shot["views"])==3
        for view in shot["views"].values():
            assert (path/"frames"/view["file"]).stat().st_size>0
    print(path)


if __name__=="__main__":
    main()
