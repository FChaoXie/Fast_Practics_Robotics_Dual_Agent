"""Verify an autonomous run plus a paused CLI receiving a second process's advice."""
import json
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dual_agent.autonomy import MissionControl

def main():
    runs=ROOT/"runs"/("autonomy-"+uuid4().hex[:10])
    control=MissionControl(runs)
    def command(mode,job,*args):
        return [sys.executable,"-m","dual_agent",mode,"--planner","local","--runs",str(runs),"--job",job,*args]
    def invoke(*args):
        return json.loads(subprocess.check_output(command(*args),cwd=ROOT,timeout=25,text=True))
    brief="根据现有方向和力觉找到稳定接触位置"
    result=invoke("sim","auto","--brief",brief,"--sensor","bad_depth")
    assert result["execution"]["status"]=="VERIFIED_SIM"
    assert control.status("auto")["questions"]==0
    assert result["progress"]["evidence"]["probe_cycle"]["tried"]==[3,2]
    (runs/"auto.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    proc=subprocess.Popen(command("sim","waiting","--brief",brief,"--sensor","empty"),
                          cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        deadline=time.monotonic()+20
        while time.monotonic()<deadline and proc.poll() is None:
            try:
                if control.status("waiting")["state"]=="PAUSED":
                    break
            except ValueError:
                pass
            time.sleep(.1)
        state=invoke("status","waiting")
        assert state["state"]=="PAUSED" and state["questions"]==1 and proc.poll() is None
        assert invoke("advise","waiting","--advice","画面已更新，结合方向和力觉继续。",
                      "--sensor","partial")["queued"]
        stdout,stderr=proc.communicate(timeout=25)
        assert proc.returncode==0,stderr
        after=json.loads(stdout)
        assert after["mission_job"]=="waiting" and after["execution"]["status"]=="VERIFIED_SIM"
        assert control.status("waiting")["state"]=="COMPLETED"
        (runs/"resumed.json").write_text(json.dumps(after,ensure_ascii=False,indent=2),encoding="utf8")
        summary=dict(automatic=dict(**result["progress"]["evidence"],questions=0),
                     paused=dict(state=state["state"],worker_alive=True,pid=proc.pid,
                                 resumed=control.status("waiting")))
        (runs/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
        print(runs/"summary.json")
        print(json.dumps(summary,indent=2))
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)

if __name__=="__main__":
    main()
