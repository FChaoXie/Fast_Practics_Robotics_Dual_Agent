"""Opt-in, E-owned batches. R sends plans, never callables or host file names."""
from copy import deepcopy
from functools import partial
import inspect
import time
from threading import RLock
from uuid import uuid4
import numpy as np

from .artifacts import ArtifactStore, KINDS
from .config import CONFIG
from .contracts import Contracts, condition, parameter_types
from .geometry import GEOMETRY, Geometry
from .library import Library, Failures, digest, fingerprint
from .tool_specs import SPECS
from .handoff import HumanGate
from .monitor import open_trace, scoped, traced_call
from .journal import encode
from .reasoning import ReasoningAgent, VISUAL, PlanError
from .motion import Motion, ACTIONS, QUERIES, VISION
from .registry import SessionState, ToolRegistry, identifier
from .runtime import RECIPES
from .session_vision import Sensors
from .session_recovery import SessionRun, transient_read
from .sim import VirtualStation
from .toolmaking import ToolError, validate_python, visual_inputs, scalar


class ToolSession:
    def __init__(self, executor, cell=None, *, lock=None, allowed=None, station=None,
                 allow_images=False, memory_mb=None, monitor=None, title="DualAgent 会话",
                 allow_motion=False, max_requests=None, max_calls=None, on_pause="auto",
                 monitor_root=None):
        self.on_pause = on_pause
        self._run_state = None
        if station is not None and (type(station) is not VirtualStation or cell is not None):
            raise ToolError("simulation_station_only")
        self.executor, self.station = executor, station
        self.lock = lock or RLock()
        self.artifacts = ArtifactStore(executor.root, memory_mb)
        self.sensors = Sensors(cell,self.artifacts,executor.models)
        self.state = SessionState()
        self.registry = ToolRegistry(allowed)
        self.reasoner = ReasoningAgent(executor.reasoner.provider)
        self.contracts = Contracts(self)
        self.failures = Failures()
        self.library = Library(self)
        self.trace = None
        self.allow_images = allow_images
        if not allow_images:
            self.registry.hidden.add("inspect_image")
        self._pending = []
        self._budget = 0
        self._active = []
        self._routes = {}
        self._reusable = set()
        self._reads = {"capture","capture_multi","get_camera","get_rgb","get_depth","cloud",
                       "to_world","to_pixel","triangulate","transform_points","render_overlay",*VISUAL}
        from assembly.bindings import session_access
        self.access = session_access(cell)
        self.physical = bool(self.access and self.access.physical)
        self.max_calls = CONFIG.session.max_calls if max_calls is None else max_calls
        self.max_requests = CONFIG.session.max_requests if max_requests is None else max_requests
        if any(type(n) is not int or n<1 for n in (self.max_requests,self.max_calls)):
            raise ToolError("invalid_session_budget")
        self._binding = 0
        self.motion = None
        if type(allow_motion) is not bool:
            raise ToolError("invalid_motion_permission")
        if allow_motion and not (self.access and self.access.guarded):
            raise ToolError("motion_requires_guarded_backend")
        if allow_motion and self.physical and not cell.writable:
            raise ToolError("physical_motion_not_authorized")
        if self.access:
            self.motion = Motion(self,cell,allow_motion,self.access)
            self.motion.register()
        self._register(cell if not self.access or self.access.capture else None)
        self._reads.update(GEOMETRY)
        if not self.physical:
            self.library.restore()
        self.state.calls = 0
        self._reads.intersection_update(self.registry.entries)
        # Hardware tasks share the viewer with --watch, never its tools or working data.
        self.trace = open_trace(monitor_root if monitor_root is not None else executor.root,title,monitor)
        if self.trace and hasattr(cell,"watch_motion"):
            cell.watch_motion(self.trace)
        if self.trace and self.motion:
            try:
                self.trace.emit("arms",states=self.motion.get_robot_state(),workcell=self.motion.get_workcell(),
                                max_requests=self.max_requests,max_calls=self.max_calls)
            except BaseException:
                self.close("failed")
                raise

    def stop_motion(self):
        """Out-of-band host stop, including while another thread waits on a trajectory."""
        if not self.motion or not self.motion.enabled:
            raise ToolError("motion_not_authorized")
        return self.motion.stop_motion()

    def close(self,status="ended"):
        if self.motion:
            self.motion.enabled = False
        if self.trace:
            if hasattr(self.sensors.cell,"watch_motion"):
                self.sensors.cell.watch_motion(None)
            self.trace.close(status)
            self.trace = None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close("cancelled" if isinstance(exc[1],KeyboardInterrupt) else "failed" if exc[0] else "ended")

    def _register(self,cell):
        add = self.registry.add
        self.geometry = geometry = Geometry(self.artifacts)
        for name in GEOMETRY:
            add(name,getattr(geometry,name))
        add("artifact_source",self.contracts.artifact_source)
        add("describe_tool",self.registry.describe_tool)
        add("search_tools",self.registry.search_tools)
        if not self.physical:
            add("publish_tool",self.library.publish_tool)
        if cell is not None:
            for name in ("capture","capture_multi","get_camera","get_rgb","get_depth",
                         "to_world","to_pixel","triangulate","cloud"):
                add(name,getattr(self.sensors,name))
            for name in VISUAL:
                add(name,partial(self.sensors.visual,name))
            sources = ("rgb","segment","locate","depth","raw_depth")
            legacy = {} if self.physical else self.executor.reasoner.store.library(sources,limit=None)
            for tool in legacy.values():
                name = tool.name
                if name in self.registry.entries or name in SPECS or name in (
                    "call_tool","args","create_skill","create_tool","inspect_image","transform_points",
                    "render_overlay","save_artifact","remember",*ACTIONS,*QUERIES,*VISION,*RECIPES):
                    name = name[:23]+"_"+tool.version()
                if name not in self.registry.entries:
                    summary = tool.source+" "+" ".join(dict(tool.outputs))
                    add(name,partial(self._legacy,tool),summary[:192],"cached","(frame,target='')")
        add("transform_points",self.sensors.transform_points)
        add("render_overlay",self.sensors.render_overlay)
        add("inspect_image",self._inspect)
        add("save_artifact",self.artifacts.save)
        add("remember",self._remember)
        add("create_tool",self._create_tool)
        add("create_skill",self._create_skill)
        if self.station is not None:
            for name in RECIPES:
                add(name,partial(self._simulate,name),"virtual station only",signature="()")

    def _simulate(self,name):
        # Only canonical recipes. The existing E owns previews, fresh state and receipts.
        from .execution import ExecuteAgent
        local = ExecuteAgent(self.executor.root,self.executor.models,reasoner=ReasoningAgent())
        plan = local.reasoner.plan("",RECIPES,name)
        report = local.execute(uuid4().hex,plan,station=self.station)
        result = report["execution"]
        if result["status"] not in ("VERIFIED_SIM","OBSERVED","PREVIEWED"):
            raise ToolError("simulation_stopped_"+result["status"])
        return result

    def _legacy(self,tool,frame,target=""):
        data = self.sensors.data(frame)
        arrays = {}
        if tool.source in VISUAL:
            v = self._dispatch(tool.source,dict(frame=frame,target=target),{})
            if "masks" in v:
                arrays.update(masks=np.stack([self.artifacts.get(r) for r in v["masks"]]),
                              scores=v["scores"])
            if "depth" in v:
                arrays["depth_fused_m"] = self.artifacts.get(v["depth"])
        return [tool.compute(s,a) for s,a in visual_inputs(tool,data,arrays)]

    def _remember(self,name,value):
        self.state.remember(name,value)
        return value

    def _inspect(self,image):
        if not self.allow_images:
            raise ToolError("image_sharing_disabled")
        if len(self._pending)>=3:
            raise ToolError("too_many_images")
        info = self.artifacts.describe(image)
        if info["kind"]!="image":
            raise ToolError("expected_rgb8")
        self._pending.append(image)
        return info

    def _resolve(self,value,scope):
        if isinstance(value,str) and value.startswith("$"):
            return self.state.lookup(value,scope)
        if isinstance(value,list):
            return [self._resolve(x,scope) for x in value]
        if isinstance(value,dict):
            if "call_tool" in value:
                if set(value)-{"call_tool","args"}:
                    raise ToolError("bad_nested_call")
                self._binding += 1
                try:
                    return self._dispatch(value["call_tool"],value.get("args",{}),scope)
                finally:
                    self._binding -= 1
            return {k:self._resolve(v,scope) for k,v in value.items()}
        return value

    @traced_call
    def _dispatch(self,name,args,scope):
        entry = self.registry.resolve(name)
        if name in ACTIONS and (self._binding or not self.motion or not self.motion.enabled):
            raise ToolError("motion_requires_explicit_step")
        if name in self._active or len(self._active)>=8:
            raise ToolError("recursive_or_deep_tool")
        if not isinstance(args,dict) or self._budget<=0:
            raise ToolError("bad_arguments_or_call_budget")
        self._budget -= 1
        self.state.calls += 1
        self._active.append(name)
        self.contracts.stack.append(set())
        try:
            try:
                inspect.signature(entry.fn).bind(**args)
            except TypeError as exc:
                raise ToolError("invalid_arguments") from exc
            if name not in ("create_skill","create_tool","publish_tool"):
                args = self._resolve(args,scope)
            if name=="publish_tool" and self._binding:
                raise ToolError("nested_registration")
            args = self.contracts.bind(name,entry,args)
            key = digest([name,args]) if name in GEOMETRY else None
            if key:
                self.failures.check(key)
            try:
                result = entry.fn(**args)
            except Exception as failure:
                if key and isinstance(failure,ToolError):
                    self.failures.remember(key,failure)
                # Reuse resolved inputs only. Never re-run a skill or its dependencies.
                if (not self._run_state or not transient_read(name,entry,failure) or
                        not self._run_state.local_retry(name,"只读操作暂时失败，使用已解析参数重试一次")):
                    raise
                time.sleep(CONFIG.recovery.retry_delay_s)
                result = entry.fn(**args)
            if (self.on_pause and self._run_state and name=="check_ram_edges"
                    and isinstance(result,dict) and result.get("status")=="insufficient_views"):
                raise ToolError("insufficient_views")
            if self._run_state:
                self._run_state.completed.append(name)
            self.contracts.finish(name,result)
            entry.uses += 1
            return deepcopy(result)
        except Exception as exc:
            if not hasattr(exc,"tool_path"):
                exc.tool_path = self._active.copy()
            raise
        finally:
            self.contracts.stack.pop()
            self._active.pop()

    def _steps(self,steps,scope,top=False):
        if not isinstance(steps,list) or not 1<=len(steps)<=self.max_calls:
            raise ToolError("invalid_steps")
        for index,step in enumerate(steps):
            if top and self._run_state:
                self._run_state.index = index
            fields = {"tool","args","as"} if top else {"tool","args","as","when"}
            if not isinstance(step,dict) or set(step)-fields or "tool" not in step:
                raise ToolError("invalid_step")
            key = identifier(step.get("as","last"))
            if key=="args":
                raise ToolError("reserved_variable")
            try:
                if "when" in step and not condition(step["when"],lambda x:self._resolve(x,scope)):
                    result = None
                else:
                    result = self._dispatch(step["tool"],step.get("args",{}),scope)
            except ToolError as exc:
                if top:
                    exc.step_index = index
                raise
            if top:
                self.state.remember(key,result)
            else:
                scope[key] = result
        return result

    def _check_definition(self, value):
        if isinstance(value,dict):
            if "call_tool" in value:
                name = value["call_tool"]
                self.registry.resolve(name)
                if name in ACTIONS:
                    raise ToolError("motion_requires_explicit_step")
                if name in ("create_tool","create_skill","publish_tool"):
                    raise ToolError("nested_registration")
            for obj in value.values():
                self._check_definition(obj)
        elif isinstance(value,list):
            for obj in value:
                self._check_definition(obj)

    def _read_only(self,v,bound):
        if isinstance(v,dict):
            if "call_tool" in v and v["call_tool"] not in self._reads:
                return False
            return all(self._read_only(x,bound) for x in v.values())
        if isinstance(v,list):
            return all(self._read_only(x,bound) for x in v)
        if isinstance(v,str):
            if v.startswith("$"):
                return v[1:].split(".")[0] in bound
            return not v.startswith(("a_","f_"))
        return True

    def _fresh_read(self,steps):
        # Automatic replay is narrower than direct, explicit skill invocation.
        bound = set()
        for step in steps:
            if step["tool"] not in self._reads or not self._read_only(step,bound):
                return False
            bound.add(step.get("as","last"))
        first = steps[0]["tool"]
        return (first in ("capture","capture_multi") and self.registry.resolve(first).kind=="builtin")

    def _create_skill(self,name,steps,description="",params=None,outputs=None):
        if not isinstance(steps,list) or not 1<=len(steps)<=self.max_calls:
            raise ToolError("invalid_skill")
        for step in steps:
            if (not isinstance(step,dict) or set(step)-{"tool","as","args","when"} or "tool" not in step
                    or not isinstance(step.get("args",{}),dict)
                    or identifier(step.get("as","last"))=="args"):
                raise ToolError("invalid_step")
            self.registry.resolve(step["tool"])
            if "when" in step:
                condition(step["when"])
            if step["tool"] in ("create_tool","create_skill","publish_tool"):
                raise ToolError("nested_registration")
        self._check_definition(steps)
        if outputs is not None:
            bound = {step.get("as","last") for step in steps}
            if not isinstance(outputs,dict) or not 1<=len(outputs)<=32:
                raise ToolError("invalid_skill_outputs")
            for key,v in outputs.items():
                identifier(key)
                if not isinstance(v,str) or not v.startswith("$") or v[1:].split(".")[0] not in bound:
                    raise ToolError("invalid_skill_output_reference")
        params = parameter_types(self.registry,self._params(params),steps)
        definition = dict(name=name,params=params,steps=steps,description=description,outputs=outputs)
        def skill(**args):
            if set(args)!=set(params):
                raise ToolError("skill_arguments")
            scope = {"args":args}
            result = self._steps(steps,scope)
            if outputs is None:
                return result
            return {k:None if scope[v[1:].split(".")[0]] is None else self._resolve(v,scope)
                    for k,v in outputs.items()}
        replay = not params and self._fresh_read(steps)
        self.library.register("skill",skill,"("+",".join(params)+")",params,outputs or "last",definition)
        if replay:
            self._reusable.add(name)
        return name

    @staticmethod
    def _params(params):
        if params is None:
            return []
        if (not isinstance(params,(list,dict)) or len(params)>24 or
                not all(isinstance(x,str) for x in params) or len(set(params))!=len(params)):
            raise ToolError("invalid_parameters")
        keys = [identifier(x) for x in params]
        return params if isinstance(params,dict) else keys

    def _create_tool(self,name,code,outputs,inputs,params=None,packages=None,description=""):
        from .worker import run_python
        if not isinstance(outputs,dict) or any(not isinstance(v,str) or v not in KINDS|{"scalar"}
                                               for v in outputs.values()):
            raise ToolError("invalid_output_types")
        if not isinstance(inputs,dict) or not 1<=len(inputs)<=32:
            raise ToolError("invalid_inputs")
        for key in inputs:
            identifier(key)
        self._check_definition(inputs)
        spec = validate_python(dict(name=name,source="inputs",kind="python",code=code,
                                    packages=[] if packages is None else packages,
                                    outputs=list(outputs)),{"inputs"})
        params = parameter_types(self.registry,self._params(params),inputs)
        definition = dict(name=name,params=params,code=code,outputs=outputs,inputs=inputs,
                          packages=packages or [],description=description)
        version = fingerprint(definition)
        def compute(**args):
            if set(args)!=set(params):
                raise ToolError("tool_arguments")
            # Nested calls are resolved by E, before entering the isolated interpreter.
            values, arrays, literal_lists = {}, {}, {}
            resolved = self._resolve(inputs,{"args":args})
            self.contracts.stack[-1].update(self.contracts.sources(resolved))
            cache_key = digest([version,resolved])
            self.failures.check(cache_key)
            try:
                return evaluate(resolved,values,arrays,literal_lists)
            except ToolError as exc:
                self.failures.remember(cache_key,exc)
                raise

        def evaluate(resolved,values,arrays,literal_lists):
            for key,x in resolved.items():
                if isinstance(x,str):
                    arr = self.artifacts.get(x)
                    if self.artifacts.items[x][0]=="depth" and not np.any(arr>0):
                        raise ToolError("invalid_depth")
                    arrays[key] = arr
                elif isinstance(x,list):
                    try:
                        arr = np.asarray(x)
                    except (TypeError,ValueError,OverflowError) as exc:
                        raise ToolError("invalid_input_array") from exc
                    if not arr.size or arr.ndim>3 or arr.dtype.kind not in "bifu" or not np.isfinite(arr).all():
                        raise ToolError("invalid_input_array")
                    arrays[key] = arr
                    if 0<arr.size<=64 and arr.ndim<=2:
                        literal_lists[key] = x
                else:
                    values[key] = scalar(x)
            try:
                try:
                    result = run_python(spec.code,spec.packages,tuple(outputs),values,arrays,array_output=True)
                except ToolError as first:
                    # Only mirror small numeric literals, never handles, images or arbitrary keys.
                    # Inputs and tool dependencies were already resolved and cannot be replayed.
                    if not (self.on_pause and self._run_state and self._budget and
                            str(first).startswith("worker_KeyError_") and
                            getattr(first,"field",None) in literal_lists and
                            self._run_state.local_retry(name,"同名数值列表兼容读取")):
                        raise
                    result = run_python(spec.code,spec.packages,tuple(outputs),
                                        {**values,**literal_lists},arrays,array_output=True)
            except ToolError as exc:
                exc.schema = dict(scalars=list(values),arrays={k:list(a.shape) for k,a in arrays.items()},
                                  outputs=outputs)
                raise
            fields = []
            for k,kind in outputs.items():
                if kind=="scalar":
                    result[k] = scalar(result[k])
                else:
                    a = result[k]
                    if not isinstance(a,np.ndarray):
                        raise ToolError("invalid_array")
                    if kind=="matrix" and a.ndim!=2:
                        raise ToolError("expected_matrix_2d")
                    if kind=="depth" and not np.any(a>0):
                        raise ToolError("invalid_depth")
                    fields.append(k)
            refs = self.artifacts.put_many((outputs[k],result[k]) for k in fields)
            result.update(zip(fields,refs))
            return result
        signature = "("+",".join(params)+")->"+encode(outputs)
        self.library.register("python",compute,signature,params,outputs,definition)
        if not spec.packages and self._read_only(inputs,{"args"}):
            self._reads.add(name)
        return name

    def execute(self,steps):
        """Explicit local batch, including tool definitions. Zero reasoning requests."""
        with self.lock, scoped(self.trace,"本地工具调用"):
            self._budget = self.max_calls
            self._pending.clear()
            return self._steps(deepcopy(steps),{},top=True)

    def call_tool(self,tool,**args):
        if tool=="inspect_image" and "brief" in args:
            return self.inspect_image(**args)
        return self.execute([dict(tool=tool,args=args)])

    def create_skill(self,**definition):
        return self.call_tool("create_skill",**definition)

    def create_tool(self,**definition):
        return self.call_tool("create_tool",**definition)

    def stats(self):
        return dict(requests=self.state.requests,calls=self.state.calls,captures=self.sensors.reads,
                    vision_hits=self.sensors.hits,writes=self.artifacts.writes,
                    memory_bytes=self.artifacts.bytes,evictions=self.artifacts.evictions)

    def inspect_image(self, image, brief):
        """Single multimodal request when the caller already has an image."""
        if not self.allow_images:
            raise ToolError("image_sharing_disabled")
        return self.run(brief, image=image)

    def run(self, brief, *, image=None):
        """Plan a batch, then only consult R again for explicit feedback or inspection."""
        if not isinstance(brief,str) or not brief.strip() or len(brief.encode())>4096:
            raise PlanError("invalid_session_brief")
        if not self.reasoner.provider and brief not in self._routes:
            raise PlanError("use_call_tool_or_configure_planner")
        with self.lock, scoped(self.trace,brief):
            self._budget = self.max_calls
            self._pending.clear()
            original = self.on_pause
            if original=="auto":
                from .autonomy import MissionControl
                self.on_pause = HumanGate(MissionControl(self.executor.root))
            gate = self.on_pause if isinstance(self.on_pause,HumanGate) else None
            if gate:
                gate.trace = self.trace
                gate.publish("RUNNING")
            self._run_state = SessionRun(self,brief)
            try:
                result = self._run_state.run(image)
                if gate:
                    gate.publish("FINISHED",stats=self.stats())
                return result
            except KeyboardInterrupt:
                if gate:
                    gate.publish("CANCELLED")
                raise
            except Exception as exc:
                if not gate:
                    raise
                from .session_recovery import reason_for
                try:
                    gate(dict(phase="unhandled",reason=reason_for(exc),locked=True))
                except KeyboardInterrupt:
                    gate.publish("CANCELLED")
                    raise
                raise
            finally:
                self._run_state = None
                self.on_pause = original
