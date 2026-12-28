"""Validate resolved values inside E, before entering a worker or driver."""
import math
import operator
import numpy as np

from .artifacts import KINDS
from .session_vision import rigid
from .toolmaking import ToolError


IDS = {k.title()+"ID":k for k in KINDS}
SHAPES = dict(Pixel=(2,),Vec2=(2,),Vec3=(3,),Vec6=(6,),Transform=(4,4),Matrix3=(3,3))
TYPES = set(IDS)|set(SHAPES)|set("""
FrameID ArtifactID Points Views Clouds Arm Text Number Int Any Matrix
Pixels Boxes Names Object Steps Params Cases JointVector
""".split())
OPS = dict(eq=operator.eq,ne=operator.ne,lt=operator.lt,le=operator.le,
           gt=operator.gt,ge=operator.ge)


def walk(obj):
    if isinstance(obj,dict):
        for v in obj.values():
            yield from walk(v)
    elif isinstance(obj,list):
        for v in obj:
            yield from walk(v)
    else:
        yield obj


def condition(rule, resolve=None):
    if (not isinstance(rule,dict) or set(rule)!={"left","op","right"} or
            not isinstance(rule["op"],str) or rule["op"] not in OPS or
            any(isinstance(v,(dict,list)) for v in rule.values())):
        raise ToolError("invalid_condition")
    if resolve is None:
        return
    a,b = resolve(rule["left"]),resolve(rule["right"])
    if any(type(x) not in (str,bool,int,float,type(None)) for x in (a,b)):
        raise ToolError("expected_scalar_condition")
    if rule["op"] not in ("eq","ne") and any(type(x) not in (int,float) for x in (a,b)):
        raise ToolError("expected_numeric_condition")
    return OPS[rule["op"]](a,b)


def parameter_types(registry,params,definition):
    types = dict(params) if isinstance(params,dict) else dict.fromkeys(params,"Any")
    if any(not isinstance(t,str) or t not in TYPES for t in types.values()):
        raise ToolError("invalid_parameter_type")

    def visit(value):
        if isinstance(value,list):
            for obj in value:
                visit(obj)
        if isinstance(value,dict):
            name = value.get("call_tool",value.get("tool"))
            args = value.get("args",{})
            if isinstance(name,str) and isinstance(args,dict) and name in registry.entries:
                for k,t in registry.resolve(name).contract["parameters"].items():
                    v = args.get(k)
                    if not isinstance(v,str) or not v.startswith("$args.") or v[6:] not in types:
                        continue
                    old = types[v[6:]]
                    if t=="Any" or old==t or (t=="ArtifactID" and old in IDS):
                        continue
                    if old=="Any" or (old=="ArtifactID" and t in IDS):
                        types[v[6:]] = t
                    elif (old,t) not in (("Int","Number"),("CloudID","Points"),("MatrixID","Transform"),("Vec6","JointVector")):
                        raise ToolError("conflicting_parameter_types_"+v[6:])
            for obj in value.values():
                visit(obj)
    visit(definition)
    return types


def check_array(t,x,store):
    if isinstance(x,str):
        x = store.get(x,"cloud" if t=="Points" else "matrix")
    try:
        a = np.asarray(x)
    except (TypeError,ValueError,OverflowError):
        return False
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        return False
    if t=="Matrix":
        return a.ndim==2 and a.size>0
    if t=="JointVector":
        return a.ndim==1 and a.size>0
    if t in ("Points","Boxes","Pixels"):
        return a.ndim==2 and a.shape[1]==dict(Points=3,Boxes=4,Pixels=2)[t] and len(a)>0
    if a.shape!=SHAPES[t]:
        return False
    if t=="Transform":
        rigid(a)
    return True


class Contracts:
    def __init__(self,session):
        self.s = session
        self.store = session.artifacts
        self.stack = []

    def sources(self,value):
        frames = set()
        for v in walk(value):
            if isinstance(v,str):
                if v in self.s.sensors.frames:
                    frames.add(v)
                frames.update(self.store.origins.get(v,()))
        return frames

    def finish(self,name,result):
        frames = self.stack[-1]
        for v in walk(result):
            if isinstance(v,str) and v in self.store.items and v not in self.store.origins:
                self.store.origins[v] = tuple(sorted(frames))
                self.store.producers[v] = name
        if len(self.stack)>1:
            self.stack[-2].update(frames | self.sources(result))

    def artifact_source(self,ref):
        info = self.store.describe(ref)
        rows = []
        for fid in self.store.origins.get(ref,()):
            row = self.s.sensors.frames.get(fid,{})
            live = all(row.get(k) in self.store.items for k in ("rgb","depth"))
            rows.append(dict(frame=fid,camera=row.get("name"),stamp=row.get("stamp"),
                             group=row.get("group"),available=live,
                             stale=self.s.sensors.get_camera(fid)["stale"] if live else None))
        return dict(info,frames=rows,producer=self.store.producers.get(ref,"external"))

    def frame(self,x):
        sensors = self.s.sensors
        if not isinstance(x,str):
            raise ToolError("expected_FrameID")
        if x.startswith("a_"):
            origins = self.store.origins.get(x,())
            if len(origins)==1:
                fid = origins[0]
                row = sensors.frames.get(fid,{})
                if x in (row.get("rgb"),row.get("depth")) and not sensors.get_camera(fid)["stale"]:
                    if self.s.trace:
                        self.s.trace.emit("local_retry",name="FrameID",message="按原始句柄找回唯一有效拍摄帧")
                    return fid
            raise ToolError("expected_FrameID_use_artifact_source")
        sensors._frame(x)
        return x

    def check(self,t,x):
        if t=="Any":
            return x
        if t=="FrameID":
            return self.frame(x)
        if t=="Views" and isinstance(x,dict) and x:
            result = {k:self.frame(v) for k,v in x.items()}
            if any(self.s.sensors.frames[f]["name"]!=k for k,f in result.items()):
                raise ToolError("wrong_or_stale_view")
            return result
        if t in IDS or t=="ArtifactID":
            if isinstance(x,str) and x.startswith("f_"):
                raise ToolError("expected_"+t+"_use_get_rgb_or_get_depth")
            a = self.store.get(x,IDS.get(t))
            if t=="DepthID" and not np.any(a>0):
                raise ToolError("invalid_depth")
            return x
        if t=="Clouds" and isinstance(x,list) and 2<=len(x)<=16:
            return [self.check("CloudID",v) for v in x]
        if t in SHAPES or t in ("Points","Matrix","Pixels","Boxes","JointVector"):
            if t in ("Boxes","Pixels") and isinstance(x,list) and not x:
                return x
            if check_array(t,x,self.store):
                if isinstance(x,str) and t not in ("Points","Transform","Matrix","Matrix3"):
                    return self.store.get(x,"matrix").tolist()
                return x
        elif t=="Names" and isinstance(x,list) and all(isinstance(k,str) for k in x):
            return x
        elif t=="Params" and type(x) in (dict,list):
            return x
        elif t=="Object" and isinstance(x,dict):
            return x
        elif t in ("Cases","Steps") and isinstance(x,list):
            return x
        elif t=="Text" and isinstance(x,str):
            return x
        elif t=="Arm" and x in ("operator","observer"):
            return x
        elif t=="Int" and type(x) is int:
            return x
        elif t=="Number" and type(x) in (float,int) and math.isfinite(x):
            return x
        raise ToolError("expected_"+t)

    def bind(self,name,entry,args):
        contract = entry.contract
        out = {}
        for k,x in args.items():
            t = contract["parameters"].get(k,"Any")
            if x is None and k in contract["defaults"] and contract["defaults"][k] is None:
                out[k] = None
                continue
            try:
                out[k] = self.check(t,x)
            except ToolError as exc:
                exc.field,exc.expected = k,t
                raise
        if name in ("cloud","depth_stats","render_overlay"):
            groups = [self.sources(v) for k,v in out.items() if k in ("frame","image","mask","depth")]
            if len(set().union(*groups))>1:
                raise ToolError("mixed_frame_artifacts")
        if name not in ("create_tool","create_skill"):
            self.stack[-1].update(self.sources(out))
        return out
