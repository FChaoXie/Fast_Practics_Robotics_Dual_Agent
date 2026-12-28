"""Offline integration and timing sample. Run from the project root with -m tools.verify_session."""
import json
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from assembly.client import Sim
from dual_agent.system import DualAgent
from dual_agent.config import CONFIG


class OfflinePlanner:
    """Only exercises message construction and scheduling, not model quality."""
    def choose(self, context_json):
        req = json.loads(context_json)
        self.candidates = list(req["candidates"])
        assert self.candidates[0]=="overview"
        return json.dumps({"steps":[{"tool":"overview"}],"reuse":True,"estimated_rounds":1})


def timed(fn, n):
    elapsed = []
    for _ in range(n):
        start = perf_counter()
        fn()
        elapsed.append((perf_counter()-start)*1000)
    return round(median(elapsed),4)


def main():
    provider = OfflinePlanner()
    with TemporaryDirectory() as tmp, Sim("peg") as cell:
        s = DualAgent(provider=provider,runs=tmp)._session(cell)
        steps = [{"tool":"capture_multi","as":"views"},
                 {"tool":"get_rgb","args":{"frame":"$views.main"}}]
        brief = "同步采集主视角"
        s._call_tool("create_skill",name="overview",steps=steps,description=brief)
        one = timed(lambda:s.registry.catalog(brief),100)
        for i in range(100):
            s._call_tool("create_skill",name=f"other_{i}",steps=steps,description="示例")
        many = timed(lambda:s.registry.catalog(brief),100)
        a = s.run(brief)
        b = s.run(brief)
        assert a!=b and s.stats()["requests"]==1 and s.stats()["captures"]==2
        assert len(provider.candidates)<=CONFIG.session.candidates
        frames = s._call_tool("capture_multi")
        assert set(frames)=={"main","left_wrist","right_wrist"}
        depth = s._call_tool("get_depth",frame=frames["main"])
        assert s.artifacts.get(depth).shape==s.artifacts.get(a).shape[:2]
        assert not s.artifacts.root.exists()
        access = timed(lambda:s._call_tool("get_rgb",frame=frames["main"]),100)
        save = lambda:s._call_tool("save_artifact",ref=a)
        first = timed(save,1)
        repeat = timed(save,100)
        assert s.stats()["writes"]==1
        print(json.dumps(dict(cameras=sorted(frames),rgb=s.artifacts.describe(a)["shape"],
            skills=101,candidates=len(provider.candidates),requests_for_two_runs=s.stats()["requests"],
            catalog_1_ms=one,catalog_101_ms=many,get_rgb_ms=access,first_png_ms=first,
            repeated_save_ms=repeat,stats=s.stats()),indent=2))


if __name__=="__main__":
    main()
