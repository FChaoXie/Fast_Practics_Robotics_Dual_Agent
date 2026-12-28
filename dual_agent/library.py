"""Opt-in, versioned, self-tested local definitions. No pickle or host execution."""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from .artifacts import KINDS, ArtifactStore

from .contracts import walk
from .geometry import GEOMETRY
from .registry import identifier
from .toolmaking import ToolError


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def fingerprint(definition):
    return digest({k:v for k,v in definition.items() if k not in ("name","description")})


class Failures:
    """Bounded deterministic failure memo. Never store arrays, exceptions or tracebacks."""
    def __init__(self):
        self.items = OrderedDict()

    def check(self,key):
        if key in self.items:
            reason,info = self.items[key]
            exc = ToolError(reason)
            exc.__dict__.update(deepcopy(info),repeated=True)
            raise exc

    def remember(self,key,exc):
        if str(exc).startswith(("worker_IndexError","worker_KeyError","worker_ValueError",
                "worker_TypeError","worker_ZeroDivisionError","worker_Invalid","worker_output_mismatch",
                "expected_","invalid_array","invalid_depth","empty_selection","degenerate_geometry",
                "invalid_geometry","bad_array_header","invalid_input_array","invalid_output_types")):
            self.items[key] = (str(exc),{k:getattr(exc,k) for k in ("schema","field","line") if hasattr(exc,k)})
            if len(self.items)>128:
                self.items.popitem(last=False)


class Library:
    def __init__(self, session, root=None):
        self.s = session
        self.root = Path(root or session.executor.root) / "session_library"
        self.definitions = {}
        self.known = {}
        self.notes = []
        self.skipped = []

    def register(self,kind,fn,signature,types,returns,definition):
        name = definition["name"]
        summary = definition.get("description","")
        key = fingerprint(definition)
        same = self.known.get(key)
        if same:
            fn = self.s.registry.resolve(same).fn
        self.s.registry.add(name,fn,summary,kind,signature,types=types,returns=returns)
        self.definitions[name] = deepcopy(definition)
        self.known.setdefault(key,name)
        text = name+" "+summary
        if kind=="python" and "get_depth" in str(definition["inputs"]):
            text += " cloud"
        matches = [m["name"] for m in self.s.registry.search_tools(text,6) if m["name"]!=name]
        if same or matches:
            self.notes.append(dict(name=name,reused=same,related=matches[:4]))
            self.notes = self.notes[-5:]

    def _validate(self,d,cases):
        name = identifier(d["name"])
        if (d.get("packages") or not isinstance(cases,list) or not 1<=len(cases)<=5
                or not isinstance(d.get("description"),str) or not d["description"].strip()):
            raise ToolError("need_pure_documented_tool_and_cases")
        def contains_call(value):
            if isinstance(value,dict):
                return "call_tool" in value or any(contains_call(x) for x in value.values())
            return isinstance(value,list) and any(contains_call(x) for x in value)
        if contains_call(cases) or any(isinstance(x,str) and x.startswith(("$","a_","f_")) for x in walk(cases)):
            raise ToolError("nonportable_case")
        bound = {"args"}
        def pure(v):
            if isinstance(v,dict):
                if "call_tool" in v and v["call_tool"] not in GEOMETRY:
                    raise ToolError("nonportable_dependency")
                for x in v.values():
                    pure(x)
            elif isinstance(v,list):
                for x in v:
                    pure(x)
            elif isinstance(v,str):
                if v.startswith(("a_","f_")) or v.startswith("$") and v[1:].split(".")[0] not in bound:
                    raise ToolError("nonportable_reference")
        if "steps" in d:
            for step in d["steps"]:
                if step["tool"] not in GEOMETRY:
                    raise ToolError("nonportable_dependency")
                pure(step)
                bound.add(step.get("as","last"))
            pure(d.get("outputs"))
        else:
            pure(d["inputs"])
        for case in cases:
            if not isinstance(case,dict) or set(case)!={"args","expect"} or not isinstance(case["args"],dict):
                raise ToolError("invalid_validation_case")
        return name

    def _fixture(self,value):
        # Numeric synthetic fixtures enable tests of typed array tools without
        # persisting session handles, sensor data references or host file names.
        if isinstance(value,dict) and set(value)=={"sample","data"}:
            kind = value["sample"]
            if kind not in KINDS:
                raise ToolError("invalid_sample")
            arr = np.asarray(value["data"])
            if kind=="image":
                if arr.dtype.kind not in "iu" or arr.min()<0 or arr.max()>255:
                    raise ToolError("expected_rgb8")
                arr = arr.astype("u1")
            if kind=="depth":
                arr = arr.astype("f")
            return self.s.artifacts.put(kind,arr)
        return value

    def _match(self,actual,expected):
        if isinstance(actual,str) and actual in self.s.artifacts.items:
            return (isinstance(expected,dict) and set(expected)=={"sample","data"}
                    and self.s.artifacts.items[actual][0]==expected["sample"]
                    and np.array_equal(self.s.artifacts.get(actual),expected["data"]))
        if isinstance(actual,dict):
            return (isinstance(expected,dict) and actual.keys()==expected.keys()
                    and all(self._match(actual[k],expected[k]) for k in actual))
        if isinstance(actual,list):
            return (isinstance(expected,list) and len(actual)==len(expected)
                    and all(self._match(v,w) for v,w in zip(actual,expected)))
        return actual==expected and isinstance(actual,bool)==isinstance(expected,bool)

    def _verify(self,d,cases):
        name = self._validate(d,cases)
        s = self.s
        # Only pure geometry and sandbox workers are allowed here. Keep their
        # temporary arrays separate so tests cannot evict a live camera frame.
        original = s.artifacts
        s.artifacts = s.geometry.store = s.contracts.store = ArtifactStore(s.executor.root)
        try:
            self._cases(name,cases)
        finally:
            s.artifacts = s.geometry.store = s.contracts.store = original
        return name

    def _cases(self,name,cases):
        for case in cases:
            args = {k:self._fixture(v) for k,v in case["args"].items()}
            result = self.s._dispatch(name,args,{})
            if not self._match(result,case["expect"]):
                raise ToolError("validation_mismatch")

    def publish_tool(self,name,cases):
        self.s.registry.resolve(name)
        if name not in self.definitions:
            raise ToolError("expected_session_definition")
        d = self.definitions[name]
        record = dict(format=1,definition=d,cases=cases)
        version = digest(record)
        data = json.dumps(dict(record,version=version),ensure_ascii=False,allow_nan=False).encode()
        if len(data)>32768:
            raise ToolError("definition_too_large")
        self._verify(d,cases)
        self.root.mkdir(parents=True,exist_ok=True)
        tmp = self.root/(uuid4().hex+".tmp")
        try:
            tmp.write_bytes(data)
            tmp.replace(self.root/(name+".json"))
        finally:
            tmp.unlink(missing_ok=True)
        return dict(name=name,version=version,tests=len(cases))

    def restore(self):
        if not self.root.is_dir():
            return
        s = self.s
        for path in sorted(self.root.glob("*.json"))[:32]:
            name = path.stem
            if name in s.registry.entries:
                continue
            try:
                size = path.stat().st_size
                if path.is_symlink() or size > 32768:
                    raise ToolError("invalid_library_file")
                raw = path.read_bytes()
                if len(raw) != size:
                    raise ToolError("inconsistent_library_read")
                record = json.loads(raw)
                version = record.pop("version")
                if version!=digest(record) or record["format"]!=1:
                    raise ToolError("invalid_version")
                d,cases = record["definition"],record["cases"]
                if self._validate(d,cases)!=name:
                    raise ToolError("name_mismatch")
                create = "create_skill" if "steps" in d else "create_tool"
                s.registry.resolve(create)
                s.registry.resolve("publish_tool")
                s._budget = s.max_calls
                s._dispatch(create,d,{})
                self._verify(d,cases)
            except Exception:
                s.registry.entries.pop(name,None)
                s._reads.discard(name)
                self.definitions.pop(name,None)
                self.known = {k:v for k,v in self.known.items() if v!=name}
                self.skipped.append(name)
            finally:
                s._budget = 0
        self.notes.clear()
