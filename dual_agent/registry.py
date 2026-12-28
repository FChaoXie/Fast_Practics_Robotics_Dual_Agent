"""Per-session registrations. Catalog search is local, permission checks are independent."""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
import inspect
import re

from .tool_specs import SPECS, TYPE_HELP
from .config import CONFIG
from .journal import encode
from .toolmaking import IDENT, ToolError


def identifier(name):
    if not isinstance(name,str) or not IDENT.fullmatch(name):
        raise ToolError("invalid_name")
    return name


def tokens(text):
    text = text.lower()
    return (
        set(re.findall("[a-z0-9]+",text)) | set(re.findall(r"(?=([\u4e00-\u9fff]{2}))",text)))


@dataclass
class Entry:
    fn: object
    signature: str
    summary: str
    kind: str
    uses: int = 0
    contract: dict = field(default_factory=dict)
    terms: set = field(default_factory=set)


class ToolRegistry:
    def __init__(self, allowed):
        self.entries = {}
        self.hidden = set()
        self.allowed = None if allowed is None else frozenset(allowed)

    def add(self, name, fn, summary="", kind="builtin", signature=None, *, types=None, returns=None):
        identifier(name)
        if kind in ("skill","python"):
            from .motion import ACTIONS,QUERIES,VISION
            if name in (*ACTIONS,*QUERIES,*VISION):
                raise ToolError("reserved_device_tool")
        if name in self.entries or name in ("args","call_tool"):
            raise ToolError("duplicate_or_reserved_name")
        if not isinstance(summary,str) or len(summary)>192:
            raise ToolError("invalid_description")
        if signature is None:
            signature = str(inspect.signature(fn))
        contract = deepcopy(SPECS.get(name)) if kind=="builtin" else None
        if contract is None:
            if kind=="cached":
                types = {"frame":"FrameID","target":"Text"}
            contract = dict(parameters=types or {}, returns=returns or "result",
                            purpose=summary or name,notes=summary,example=dict(tool=name,args={
                                k:"$"+k for k in types or {}}))
        defaults = {k:p.default for k,p in inspect.signature(fn).parameters.items()
                    if p.default is not inspect.Parameter.empty and k in contract["parameters"]}
        contract.update(defaults=defaults,required=[k for k in contract["parameters"] if k not in defaults])
        summary = contract["purpose"]
        self.entries[name] = Entry(fn,signature,summary,kind,contract=contract,
                                   terms=tokens(name+" "+summary+" "+contract["notes"]))

    def resolve(self,name):
        item = self.entries.get(identifier(name))
        if item is None or (self.allowed is not None and name not in self.allowed and
                            item.kind not in ("python","skill")):
            raise ToolError("tool_denied_"+name)
        return item

    def describe_tool(self,name):
        item = self.resolve(name)
        if name in self.hidden:
            raise ToolError("tool_denied_"+name)
        help_text = {k:TYPE_HELP[t] for k,t in item.contract["parameters"].items()}
        return deepcopy(dict(name=name,kind=item.kind,signature=item.signature,
                             parameter_help=help_text,**item.contract))

    def _ranked(self,query):
        if not isinstance(query,str) or len(query)>8192:
            raise ToolError("invalid_query")
        terms = tokens(query)
        for aliases in ("点云 反投影 unproject cloud xyz", "统计 分位 percentile stats",
                        "平面 plane", "掩码 mask", "圆孔 圆柱 圆周 circle", "拟合 fit",
                        "轮廓 profile", "插槽 内存 ram 装配", "夹爪 抓取 grip", "裁剪 crop roi",
                        "对齐 alignment", "预检 可达 preview", "深度 depth"):
            if terms.intersection(aliases.split()):
                terms.update(aliases.split())
        ranked = []
        for name,item in self.entries.items():
            if name in self.hidden:
                continue
            try:
                self.resolve(name)
            except ToolError:
                continue
            exact = bool(re.search(r"(?<![a-z0-9_])"+re.escape(name)+r"(?![a-z0-9_])",query.lower()))
            weight = 3*len(terms & tokens(name+" "+item.summary))+len(terms & item.terms)
            ranked.append(((exact,weight,item.kind=="skill",item.uses),name))
        return sorted(ranked,reverse=True)

    def search_tools(self,query,limit=5):
        if type(limit) is not int or not 1<=limit<=16:
            raise ToolError("invalid_search_limit")
        return [self.describe_tool(n) for score,n in self._ranked(query)
                if score[0] or score[1]][:limit]

    def catalog(self, query):
        base,candidates,details = {},{},{}
        for score,name in self._ranked(query):
            item = self.entries[name]
            c = item.contract
            fields = ",".join(k+":"+v+("="+str(c["defaults"][k]) if k in c["defaults"] else "")
                              for k,v in c["parameters"].items())
            sig = "("+fields+")" if fields else item.signature
            summary = sig+" → "+str(c["returns"])+" "+item.summary
            if item.kind=="builtin":
                base[name] = summary
            elif len(candidates)<CONFIG.session.candidates:
                candidates[name] = item.kind+" "+summary
            else:
                continue
            if len(details)<3 and (score[0] or score[1]):
                details[name] = dict(notes=c["notes"],example=c["example"])
        return dict(builtins=base,candidates=candidates,tool_details=details)


@dataclass
class SessionState:
    variables: OrderedDict = field(default_factory=OrderedDict)
    requests: int = 0
    calls: int = 0

    def remember(self,name,value):
        identifier(name)
        if name=="args" or len(encode(value).encode())>65536:
            raise ToolError("invalid_variable_or_use_artifact")
        self.variables[name] = deepcopy(value)
        self.variables.move_to_end(name)
        if len(self.variables)>128:
            self.variables.popitem(last=False)

    def lookup(self, expr, local):
        head,*path = expr[1:].split(".")
        try:
            obj = local[head] if head in local else self.variables[head]
            for key in path:
                obj = obj[int(key)] if isinstance(obj,list) and key.isdigit() else obj[key]
            return deepcopy(obj)
        except (KeyError,TypeError,IndexError,ValueError) as exc:
            raise ToolError("unknown_variable_"+expr[:80]) from exc

    def summary(self):
        def small(value,depth=0):
            if depth>3:
                return "..."
            if isinstance(value,list):
                # A joint vector must not silently lose axes on a seven-axis arm.
                if len(value)<=32 and all(type(x) in (int,float) for x in value):
                    return value.copy()
                return [small(x,depth+1) for x in value[:6]]
            if isinstance(value,dict):
                return {k:small(v,depth+1) for k,v in list(value.items())[:10]}
            return value[:180] if isinstance(value,str) else value
        out = {}
        for key in reversed(self.variables):
            out[key] = small(self.variables[key])
            if len(encode(out).encode())>6000:
                out.pop(key)
                break
        return out
