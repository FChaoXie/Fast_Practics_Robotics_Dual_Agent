"""Fixture-specific visual baselines registered only for the simulated assembly cell."""
import numpy as np

from .toolmaking import ToolError


class SimMeasurements:
    def __init__(self, session, array):
        self.session = session
        self._array = array

    def check_ram_edges(self,views,fixture_xy):
        """Measure two visible top edges using calibrated depth. No success oracle."""
        for tool in ("get_camera","get_depth","get_rgb"):
            self.session.registry.resolve(tool)
        x,y = self._array(fixture_xy,(2,))
        sensors = self.session.sensors
        groups,heights = set(),{}
        for name,ref in views.items():
            meta = sensors.get_camera(ref)
            if meta["name"]!=name or meta["stale"]:
                raise ToolError("wrong_or_stale_view")
            groups.add(meta["group"])
            f = sensors.data(ref)
            r,g,b = np.moveaxis(f.rgb,2,0)
            v,u = np.where((g>1.25*b)&(g>1.5*r)&(f.depth_m>0))
            k,t = sensors.intrinsics(ref)
            rays = np.linalg.solve(k,np.stack([u,v,np.ones_like(u)]))
            p = (rays*f.depth_m[v,u]).T @ t[:3,:3].T + t[:3,3]
            ends = []
            for sign in (-1,1):
                dx = sign*(p[:,0]-x)
                top = p[(dx>.038)&(dx<.064)&(abs(p[:,1]-y)<.004)&(p[:,2]>.016),2]
                if len(top)>=30:
                    ends.append(float(np.percentile(top,95)))
            if len(ends)==2:
                heights[name] = ends
        if len(groups)!=1:
            raise ToolError("different_capture_groups")
        if len(heights)<2:
            return dict(status="insufficient_views",per_view_m=heights)
        left,right = np.median(list(heights.values()),axis=0)
        return dict(status="measured_only",left_m=float(left),right_m=float(right),
                    difference_mm=float(1000*abs(left-right)),per_view_m=heights)

    def measure_assembly(self,views,part):
        """Existing axis-aligned bench estimator. Use synchronized measured RGB-D only."""
        from assembly.demo import patches
        from assembly.ports import Frame
        if part not in ("ram","peg","lpeg"):
            raise ToolError("unsupported_part")
        for tool in ("get_camera","get_depth","get_rgb"):
            self.session.registry.resolve(tool)
        frames,groups = {},set()
        for name in ("left_wrist","right_wrist"):
            if name not in views:
                raise ToolError("need_both_wrists")
            f = views[name]
            meta = self.session.sensors.get_camera(f)
            if meta["name"]!=name or meta["stale"]:
                raise ToolError("wrong_or_stale_view")
            groups.add(meta["group"])
            data = self.session.sensors.data(f)
            frames[name] = Frame(data.rgb,data.depth_m,data.K,meta["stamp"],np.array(meta["operator_T_camera"]))
        if len(groups)!=1:
            raise ToolError("different_capture_groups")
        start,target = patches(frames,part)
        return dict(pick_xy=start.tolist(),fixture_xy=target.tolist(),frame="operator_base")
