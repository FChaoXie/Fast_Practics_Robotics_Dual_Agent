"""Verify inference through two separate clients of the same resident process."""
from pathlib import Path
import json
import sys
import subprocess
import time
from datetime import datetime, timezone
from uuid import uuid4
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dual_agent.service import endpoint, rpc, wait_ready, systemctl

def run():
    systemctl("start","--no-block")
    initial=wait_ready(endpoint())
    expected={"pid":initial["pid"],"instance":initial["instance"]}
    assert initial["loads"]=={"sam3":1,"lingbot":1}
    prefix="resident-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")+uuid4().hex[:6]
    data=[]
    for i in range(2):
        job=prefix+"-"+str(i)
        args=[sys.executable,"-m","dual_agent","vision","--sample","0","--target","floor",
              "--threshold","0.35","--job",job,"--planner","local","--brief","联合分割与三维定位"]
        started=time.monotonic()
        process=subprocess.Popen(args,cwd=ROOT,stdout=subprocess.PIPE,text=True)
        stdout,_=process.communicate(timeout=300)
        elapsed=time.monotonic()-started
        assert process.returncode==0, stdout
        report=json.loads(stdout)
        assert report["service"]==expected and report["status"]=="OBSERVED"
        assert report["instances"]>0 and report["filled_pixels"]>0
        for name in ("sam3","lingbot_depth"):
            latency=report["model_latency"][name]
            assert latency["policy"]=="monitor_only"
            assert latency["status"] in {"normal","above_reference"}
        assert not any(e.get("basis")=="faster" for e in report["events"])
        with np.load(report["evidence"],allow_pickle=False) as z:
            raw=z["depth_raw_m"]
            valid=np.isfinite(raw)&(raw>0)
            assert np.array_equal(z["depth_fused_m"][valid],raw[valid])
            assert not (valid & z["filled"]).any()
            assert z["masks"].shape[1:]==raw.shape and z["masks"].any()
            assert np.isfinite(z["depth_predicted_m"][z["filled"]]).all()
        data.append(dict(client_pid=process.pid,job=job,wall_s=round(elapsed,3),
                         model_latency=report["model_latency"],
                         rpc_ms=report["timing_ms"],instances=report["instances"],
                         filled_pixels=report["filled_pixels"],**expected))
    final=rpc(endpoint(),{"op":"status"})[0]
    assert initial["instance"]==final["instance"] and final["loads"]==initial["loads"]
    assert data[0]["client_pid"]!=data[1]["client_pid"]
    for name,n in initial["calls"].items():
        assert final["calls"][name]>=n+2
    summary={"before":initial,"after":final,"runs":data}
    path=ROOT/"runs"/(prefix+".json")
    path.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(path)
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    run()
