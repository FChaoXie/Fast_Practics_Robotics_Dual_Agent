"""Real model smoke test for creation and independent-client reuse."""
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dual_agent.system import DualAgent
from dual_agent.vision_tools import RGBD

def main():
    frame=RGBD.sample(0)
    root=ROOT/"runs"/("toolmaking-"+uuid4().hex[:10])
    brief="计算每个目标的像素外接框、宽高比和掩码占比"
    summary=[]
    for i in range(2):
        job="create" if not i else "reuse"
        agent=DualAgent(planner="local",runs=root)
        report=agent.observe(frame,brief=brief,target="floor",threshold=.35,job=job)
        assert report["status"]=="OBSERVED",report.get("note")
        tool=report["tool_result"]
        assert tool["reused"]==bool(i)
        with np.load(report["evidence"],allow_pickle=False) as evidence:
            masks=evidence["masks"]
            assert len(masks)==len(tool["rows"])>0
            for row,mask in zip(tool["rows"],masks):
                y,x=np.where(mask)
                width=int(np.ptp(x))+1
                height=int(np.ptp(y))+1
                assert row["left"]==x.min() and row["top"]==y.min()
                assert (row["width_px"],row["height_px"])==(width,height)
                assert np.isclose(row["aspect_ratio"],width/height)
                assert np.isclose(row["coverage"],mask.mean())
        summary.append(dict(job=job,service=report["service"],**tool))
    assert summary[0]["version"]==summary[1]["version"]
    dest=root/"summary.json"
    dest.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(dest)
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
