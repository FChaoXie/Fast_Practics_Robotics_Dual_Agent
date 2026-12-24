"""Exercise checkpoint recovery with real resident models and a client-only fault."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
from uuid import uuid4
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dual_agent.system import DualAgent
from dual_agent.vision_tools import RGBD
from dual_agent.service import rpc,endpoint

def run():
    agents=DualAgent(planner="local")
    client=agents.execution.models
    job="recovery-"+uuid4().hex[:10]
    frame=RGBD.sample(0)
    def locate(resume=False):
        return agents.observe(frame,task="locate",target="floor",threshold=.35,job=job,resume=resume)
    # Fail only the local client method. The live service and weights are unchanged.
    with patch.object(client,"segment",wraps=client.segment) as segment:
        with patch.object(client,"refine",side_effect=ModuleNotFoundError(name="example_backend")) as fail:
            first=locate()
        assert fail.call_count==1 and first["status"] in {"WAITING_FOR_INPUT","DEGRADED"},first["status"]
        assert first["progress"]["completed"]==["segment"]
        assert first["partial_geometry"]
        assert any(x["event"]=="replan_reply" and x["choice"]=="local_holes" for x in first["events"])
        original=client.refine
        def temporary_timeout(frame):
            if depth.call_count<=2:
                raise TimeoutError("injected local timeout")
            return original(frame)
        with patch.object(client,"refine",side_effect=temporary_timeout) as depth:
            final=locate(resume=True)
        assert (segment.call_count,depth.call_count)==(1,3)
        strict=next(x for x in final["events"] if x["event"]=="supervisor" and x["severity"]=="strict"
                    and x["same_error"]==2)
        assert strict["recommended"]=="local_holes"
        assert any(x["event"]=="service_ready" for x in final["events"])
        assert final["progress"]["methods"]["refine"]=="service_recheck"
    assert first["service"]==final["service"]
    assert final["status"]=="OBSERVED" and not final["progress"]["remaining"]
    assert final["progress"]["methods"]["segment"]=="checkpoint"
    with np.load(final["evidence"],allow_pickle=False) as z:
        valid=np.isfinite(frame.depth_m)&(frame.depth_m>0)
        np.testing.assert_array_equal(z["depth_fused_m"][valid],frame.depth_m[valid])
    service=rpc(endpoint(),{"op":"status"})[0]
    assert service["instance"]==final["service"]["instance"]
    assert service["loads"]=={"sam3":1,"lingbot":1}
    summary=dict(job=job,first_status=first["status"],first_error=first["note"],timeouts=2,
                 severity=strict["severity"],choice=strict["recommended"],
                 first_filled=first["filled_pixels"],completed=first["progress"]["completed"],
                 remaining=first["progress"]["remaining"],final_status=final["status"],
                 final_filled=final["filled_pixels"],methods=final["progress"]["methods"],
                 sam3_calls=segment.call_count,lingbot_calls=depth.call_count-2,loads=service["loads"],
                 pid=service["pid"],report=str(ROOT/"runs"/job/"report.json"))
    summary_path=ROOT/"runs"/job/"recovery.json"
    summary_path.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(summary_path)
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    run()
