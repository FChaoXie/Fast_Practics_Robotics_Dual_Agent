"""Read-only derived tools. Expressions are interpreted, never compiled or imported."""
import ast
from dataclasses import dataclass
import hashlib
import json
import math
import operator
from pathlib import Path
import re
from uuid import uuid4

import numpy as np

from .journal import encode

class ToolError(ValueError):
    pass

# (upstream skills, scalar inputs, array inputs). Names never resolve to Python objects.
SOURCES={
    "rgb": ((), "w h", "r g b"),
    "segment": (("segment",),"w h score area_px","u v r g b"),
    "raw_depth": ((),"w h fx fy cx cy","z"),
    "depth": (("refine",),"w h fx fy cx cy","z"),
    "locate": (("segment","refine","project"),"w h score area_px fx fy cx cy","u v x y z"),
    "state": ((),"slot extended healthy occupied permit",""),
    "force": ((),"slot extended normal lateral",""),
    "motion": (("measure","probe_cycle","verify_return"),
               "start visual attempt previous normal lateral", "tried"),
    "route": (("measure","follow_view","verify_frame"),"current goal max_step offset_px step",""),
}
POLICIES={"motion":"candidate","route":"waypoint"}
SIM_SOURCES={"state","force",*POLICIES}
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
SCALAR={"abs":(abs,1),"sqrt":(math.sqrt,1),"hypot":(math.hypot,2),"atan2":(math.atan2,2),
        "lower":(min,2),"upper":(max,2)}
REDUCE={"min":np.min,"max":np.max,"mean":np.mean,"median":np.median,"std":np.std,"count":np.size}
IDENT=re.compile(r"[a-z][a-z0-9_]{0,39}")

def catalog(sources):
    return {s:dict(scalars=SOURCES[s][1],arrays=SOURCES[s][2]) for s in sorted(sources)}

def values_from_feedback(feedback):
    fields={}
    def collect(d,prefix=""):
        for name,value in d.items():
            key=prefix+name
            if len(fields)>=16 or not IDENT.fullmatch(key):
                continue
            if isinstance(value,dict):
                collect(value,key+"_")
            elif type(value) in (float,int,bool) and math.isfinite(value):
                fields[key]=float(value)
    collect(feedback.get("evidence",{}))
    return fields

def scalar(x):
    if type(x) not in (float,int) or not math.isfinite(x) or abs(x)>1e15:
        raise ToolError("expected_finite_bounded_scalar")
    return float(x)

def expression(node,inputs,arrays,cache,check=False):
    def read(n):
        return expression(n,inputs,arrays,cache,check)
    if isinstance(node,ast.Constant):
        return scalar(node.value)
    if isinstance(node,ast.Name) and node.id in inputs:
        return scalar(inputs[node.id])
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        number=read(node.operand)
        return -number if isinstance(node.op,ast.USub) else number
    if isinstance(node,ast.BinOp) and type(node.op) in OPS:
        a,b=read(node.left),read(node.right)
        return 1. if check else scalar(OPS[type(node.op)](a,b))
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
        name=node.func.id
        if name in SCALAR:
            fn,arity=SCALAR[name]
            if len(node.args)!=arity:
                raise ToolError("wrong_arity_"+name)
            args=[read(a) for a in node.args]
            return 1. if check else scalar(fn(*args))
        if name in REDUCE and len(node.args)==1 and isinstance(node.args[0],ast.Name):
            field=node.args[0].id
            if field not in arrays:
                raise ToolError("unknown_array_"+field[:40])
            if check:
                return 1.
            key=(name,field)
            if key not in cache:
                a=arrays[field]
                if not a.size:
                    raise ToolError("missing_samples_"+field)
                cache[key]=scalar(float(REDUCE[name](a)))
            return cache[key]
    if isinstance(node,ast.Name):
        raise ToolError("unknown_scalar_"+node.id[:40])
    raise ToolError("unsupported_expression_"+type(node).__name__)

@dataclass(frozen=True)
class Tool:
    name: str
    source: str
    outputs: tuple

    def spec(self):
        return dict(name=self.name,source=self.source,outputs=dict(self.outputs))

    def steps(self):
        return SOURCES[self.source][0]+(() if self.source in POLICIES else ("compute",))

    def version(self):
        return hashlib.sha256(encode(self.spec()).encode()).hexdigest()[:16]

    def compute(self,inputs,arrays):
        output={}
        cache={}
        for name,formula in self.outputs:
            try:
                tree=ast.parse(formula,mode="eval")
                output[name]=expression(tree.body,{**inputs,**output},arrays,cache)
            except ToolError:
                raise
            except (ArithmeticError,ValueError,TypeError) as exc:
                raise ToolError(name+"_"+type(exc).__name__) from exc
        return output

@dataclass(frozen=True)
class PythonTool(Tool):
    code: str
    packages: tuple

    def spec(self):
        return dict(name=self.name,source=self.source,kind="python",code=self.code,
                    packages=list(self.packages),outputs=list(dict(self.outputs)))

    def compute(self,inputs,arrays):
        from .worker import run_python
        return run_python(self.code,self.packages,tuple(dict(self.outputs)),inputs,arrays)

def validate_python(spec,sources):
    from .worker import requirements
    if set(spec)!={"name","source","kind","code","packages","outputs"}:
        raise ToolError("python_schema")
    name,src,code,names=(spec[k] for k in ("name","source","code","outputs"))
    if not isinstance(name,str) or not IDENT.fullmatch(name) or not isinstance(src,str) or src not in sources:
        raise ToolError("invalid_python_source")
    if (not isinstance(names,list) or not 1<=len(names)<=32 or
        any(not isinstance(k,str) or not IDENT.fullmatch(k) for k in names) or len(set(names))!=len(names)):
        raise ToolError("expected_unique_output_names")
    if src in POLICIES and names!=[POLICIES[src]]:
        raise ToolError("expected_policy_output_"+POLICIES[src])
    if not isinstance(code,str) or not 1<=len(code.encode())<=24576:
        raise ToolError("python_size")
    # Python compilation and execution occur exclusively inside the worker.
    if not re.search(r"(?m)^def compute\s*\(",code):
        raise ToolError("expected_compute_function")
    return PythonTool(name,src,tuple((k,"") for k in names),code,requirements(spec["packages"]))

def validate(spec,sources,fields=()):
    if isinstance(spec,dict) and spec.get("kind")=="python":
        return validate_python(spec,sources)
    if not isinstance(spec,dict) or set(spec)!={"name","source","outputs"}:
        raise ToolError("expected_name_source_outputs")
    name,source,outputs=spec["name"],spec["source"],spec["outputs"]
    if not isinstance(name,str) or not IDENT.fullmatch(name):
        raise ToolError("invalid_tool_name")
    if not isinstance(source,str) or source not in sources or source in POLICIES:
        raise ToolError("unavailable_source")
    if not isinstance(outputs,dict) or not 1<=len(outputs)<=10:
        raise ToolError("expected_1_to_10_outputs")
    if source=="feedback":
        inputs=dict.fromkeys(fields,1.)
        arrays=set()
    else:
        _,nums,vectors=SOURCES[source]
        inputs=dict.fromkeys(nums.split(),1.)
        arrays=set(vectors.split())
    total=0
    for key,formula in outputs.items():
        if (not isinstance(key,str) or not IDENT.fullmatch(key) or key in inputs
                or key in arrays or key in REDUCE or key in SCALAR):
            raise ToolError("invalid_output_name")
        if not isinstance(formula,str) or not 1<=len(formula)<=180 or not formula.isascii():
            raise ToolError("invalid_formula")
        try:
            tree=ast.parse(formula,mode="eval")
        except (SyntaxError,ValueError,RecursionError) as exc:
            raise ToolError("invalid_expression_"+key) from exc
        nodes=list(ast.walk(tree))
        total+=len(nodes)
        if total>240:
            raise ToolError("formula_budget")
        expression(tree.body,inputs,arrays,{},check=True)
        if not any(isinstance(n,ast.Name) and (n.id in inputs or n.id in arrays) for n in nodes):
            raise ToolError("measurement_required_"+key)
        inputs[key]=1.
    return Tool(name,source,tuple(outputs.items()))

def visual_inputs(tool,frame,arrays):
    """Yield per-instance values. Raw depth and fused depth are deliberately distinct."""
    h,w=frame.rgb.shape[:2]
    if h*w>4096*3072:
        raise ToolError("image_size_limit")
    nums={"w":w,"h":h}
    if tool.source=="rgb":
        yield nums,dict(zip("rgb",np.moveaxis(frame.rgb,2,0)))
        return
    if tool.source!="segment":
        k=frame.K
        nums.update(fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2]))
        d=frame.depth_m if tool.source=="raw_depth" else arrays["depth_fused_m"]
        valid=np.isfinite(d)&(d>0)
        if tool.source!="locate":
            yield nums,{"z":d[valid]}
            return
    masks=arrays["masks"]
    if not len(masks) or len(masks)>128 or masks.size>64000000:
        raise ToolError("instance_budget")
    for m,score in zip(masks,arrays["scores"]):
        v,u=np.nonzero(m)
        vec={"u":u,"v":v}
        if tool.source=="segment":
            vec.update(zip("rgb",frame.rgb[m].T))
        else:
            rows,cols=np.nonzero(valid&m)
            z=d[rows,cols]
            vec.update(z=z,x=(cols-nums["cx"])*z/nums["fx"],y=(rows-nums["cy"])*z/nums["fy"])
        yield dict(nums,score=float(score),area_px=len(u)),vec

class ToolStore:
    """Store formulas only. The exact need and available input contract identify a cache entry."""
    def __init__(self,root):
        self.path=Path(root)/"generated_tools"

    def entry(self,brief,sources,fields):
        key=encode([1,brief.strip(),sorted(sources),sorted(fields)])
        return self.path/(hashlib.sha256(key.encode()).hexdigest()+".json")

    def get(self,brief,sources,fields=()):
        return self._load(self.entry(brief,sources,fields),sources,fields)

    def _load(self,path,sources,fields):
        try:
            if path.is_symlink() or path.stat().st_size>65536:
                return None
            record=json.loads(path.read_text(encoding="utf8"))
            tool=validate(record["spec"],sources,fields)
            return tool if tool.version()==record["version"] else None
        except (ValueError,TypeError,KeyError,OSError,RecursionError):
            return None

    def library(self,sources,*,limit=12):
        # Expose only data-tool signatures. Motion always needs an exact mission binding.
        candidates={}
        paths = self.path.glob("*.json")
        for path in (sorted(paths) if limit is None else paths):
            tool=self._load(path,set(sources)-{*POLICIES,"feedback"},())
            if tool:
                candidates[tool.version()]=tool
            if limit is not None and len(candidates)>=limit:
                break
        return candidates

    def put(self,brief,sources,tool,fields=()):
        self.path.mkdir(exist_ok=True,parents=True)
        dest=self.entry(brief,sources,fields)
        temp=self.path/(uuid4().hex+".tmp")
        try:
            with temp.open("x",encoding="utf8") as f:
                f.write(encode(dict(version=tool.version(),spec=tool.spec()))+"\n")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)

def local_design(brief,sources):
    """Compose supported offline measurements. Free-form design uses a provider."""
    s=brief.lower()
    channels={"r":("红通道","红色通道"),"g":("绿通道","绿色通道"),"b":("蓝通道","蓝色通道")}
    statistics={"mean":("均值","平均值"),"median":("中位数",),"std":("标准差",),
                "min":("最小值",),"max":("最大值",)}
    stats=[fn for fn,words in statistics.items() if any(k in s for k in words)]
    colors=[ch for ch,words in channels.items() if any(k in s for k in words)]
    if "rgb" in sources and stats and colors:
        per_object=any(k in s for k in ("目标","物体","掩码","实例"))
        source="segment" if per_object else "rgb"
        output={ch+"_"+fn:f"{fn}({ch})" for ch in colors for fn in stats}
        if source in sources and len(output)<=10:
            return dict(name="channel_statistics",source=source,outputs=output)
    if "segment" in sources and any(k in s for k in ("像素框","包围框","外接框","宽高比","掩码占比","bbox")):
        return dict(name="region_geometry",source="segment",outputs={
            "left":"min(u)","top":"min(v)","width_px":"max(u)-left+1","height_px":"max(v)-top+1",
            "aspect_ratio":"width_px/height_px","coverage":"area_px/(w*h)"})
    if "raw_depth" in sources and any(k in s for k in ("有效深度比例","深度有效率","深度缺失率")):
        return dict(name="depth_quality",source="raw_depth",outputs={
            "valid_ratio":"count(z)/(w*h)","missing_ratio":"1-valid_ratio","median_m":"median(z)"})
    if "rgb" in sources and any(k in s for k in ("平均亮度","平均灰度","亮度均值")):
        return dict(name="brightness",source="rgb",outputs={
            "luma":"0.299*mean(r)+0.587*mean(g)+0.114*mean(b)"})
    if "force" in sources and any(k in s for k in ("合力大小","合力幅值","合力模长")):
        return dict(name="force_magnitude",source="force",outputs={"magnitude":"hypot(normal,lateral)"})
    return None
