"""Task routing, next-motion suggestions and recovery choices."""
from dataclasses import dataclass,field,replace
from pathlib import Path
from base64 import b64encode
import json
import http.client
import os
import time
from .config import CONFIG
from .monitor import monitored_request
from .rate_limit import post_json, LimitError
from .creation import Admission,BUILTIN,missing,optimize
from urllib.parse import unquote, urlsplit
from urllib.request import getproxies_environment, proxy_bypass_environment
from .journal import encode
from .dynamic import first_choices, single_goals
from .runtime import RECIPES,no_duplicates
from .supervision import ReasoningRounds
from .toolmaking import (Tool,ToolError,validate,catalog,local_design,values_from_feedback,
                         SIM_SOURCES)

VISUAL = {
    "segment": ("segment",),
    "depth": ("refine",),
    "locate": ("segment","refine","project")
}
ALL={**RECIPES,**VISUAL}
CONTACT_WORDS=("试探","力觉","力反馈","受力","探触","接触","触碰","探测","probe","force feedback")

def wants_contact(brief):
    return any(w in brief.lower() for w in CONTACT_WORDS)

@dataclass(frozen=True)
class Plan:
    recipe: str
    steps: tuple[str,...]
    source: str
    payload_bytes: int
    reasoning: ReasoningRounds=field(default_factory=ReasoningRounds,kw_only=True,hash=False)

@dataclass(frozen=True)
class RoutedPlan(Plan):
    """A model selected both the goal and its initial skill/step in one request."""
    first: str

@dataclass(frozen=True)
class ToolPlan(Plan):
    tool: Tool
    sources: tuple
    build_errors: tuple
    need: str
    admission: Admission|None=None

class PlanError(ValueError):
    pass

KEY_FILE=Path(__file__).resolve().parents[1]/"api_key.txt"
OPENAI_URL="https://api.openai.com/v1/chat/completions"
MODEL=CONFIG.model.name
EFFORT=CONFIG.model.reasoning_effort

def _planner_connection(cfg):
    """Create a fresh connection per attempt. TLS and API credentials belong to the origin."""
    host, port = cfg.hostname, cfg.port
    local = host in ("localhost", "127.0.0.1", "::1")
    if cfg.scheme == "http" and local:
        return http.client.HTTPConnection(host, port, timeout=CONFIG.model.localhost_timeout_s)
    if cfg.scheme != "https":
        raise PlanError("https_or_localhost_required")
    timeout = CONFIG.model.https_timeout_s
    proxies = getproxies_environment()
    proxy = proxies.get("https") or proxies.get("all")
    if not proxy or local or proxy_bypass_environment(f"{host}:{port or 443}", proxies):
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    # HTTPS_PROXY=http://... uses HTTP CONNECT, then verified TLS to the planner.
    # Never downgrade a TLS/SOCKS proxy or silently fall back to a direct connection.
    try:
        endpoint = urlsplit(proxy if "://" in proxy else "http://" + proxy)
        if (endpoint.scheme != "http" or not endpoint.hostname or endpoint.port == 0
                or endpoint.path not in ("", "/") or endpoint.query or endpoint.fragment):
            raise ValueError
        client = http.client.HTTPSConnection(endpoint.hostname, endpoint.port or 80, timeout=timeout)
    except (ValueError, http.client.InvalidURL):
        raise PlanError("planner_connect_invalid_proxy · 请使用 http://host:port 的 CONNECT 代理") from None
    headers = {}
    if endpoint.username is not None:
        login = unquote(endpoint.username) + ":" + unquote(endpoint.password or "")
        headers["Proxy-Authorization"] = "Basic " + b64encode(login.encode()).decode("ascii")
    client.set_tunnel(host, port or 443, headers=headers)
    return client

def planner_provider(mode="auto"):
    if mode=="local":
        return None
    if mode=="auto":
        return ChatPlanner(official=True) if KEY_FILE.is_file() else None
    if mode=="chat":
        return ChatPlanner()
    raise PlanError("unknown_planner")

class ChatPlanner:
    """The project credential is used exclusively with OpenAI's HTTPS endpoint."""
    require_global_plan = True

    def __init__(self,*,official=False):
        self.official=official or not os.getenv("DUAL_CHAT_URL")
        self.model=MODEL if self.official else os.environ["DUAL_CHAT_MODEL"]
        self.last_model=None

    def choose(self,context_json):
        return self.choose_images(context_json, ())

    def choose_images(self, context_json, images):
        cfg=urlsplit(OPENAI_URL if self.official else os.environ["DUAL_CHAT_URL"])
        if cfg.username or cfg.password or cfg.fragment or cfg.query or not cfg.hostname:
            raise PlanError("invalid_endpoint")
        if cfg.scheme!="https" and not (cfg.scheme=="http" and cfg.hostname in {"localhost","127.0.0.1","::1"}):
            raise PlanError("https_or_localhost_required")
        prompt=Path(__file__).with_name("reasoning.md").read_text(encoding="utf8")
        mode=json.loads(context_json).get("mode")
        if mode=="task_recovery":
            prompt=Path(__file__).with_name("recovery.md").read_text(encoding="utf8")
        elif mode=="build_tool":
            prompt=Path(__file__).with_name("tool_builder.md").read_text(encoding="utf8")
        elif mode in ("choose_step", "route_dynamic"):
            prompt+="\n"+Path(__file__).with_name("dynamic.md").read_text(encoding="utf8")
        elif mode=="session":
            context=json.loads(context_json)
            folder = Path(__file__).with_name("prompts")
            if context.get("session_kind")=="hardware":
                prompt=(folder/"hardware.md").read_text(encoding="utf8")
            else:
                prompt=Path(__file__).with_name("session.md").read_text(encoding="utf8")
                parts = ["decision"]
                if context.get("workcell"):
                    parts.extend(["embodiment","active_vision","motion"])
                prompt += "\n"+"\n".join((folder/(part+".md")).read_text(encoding="utf8") for part in parts)
        content=context_json
        if images:
            if mode!="session":
                raise PlanError("unsupported_image_context")
            content=[{"type":"text","text":context_json}]
            for uri in images:
                content.append({"type":"image_url","image_url":{"url":uri}})
        body={"model":self.model,"messages":[
            {"role":"system","content":prompt},{"role":"user","content":content}],
            "stream":False}
        if self.official:
            body.update(reasoning_effort=EFFORT,store=False,
                        max_completion_tokens=(CONFIG.model.tool_completion_tokens if mode in ("build_tool","session")
                                               else CONFIG.model.max_completion_tokens))
        payload=encode(body)
        headers={"Content-Type":"application/json"}
        if self.official:
            if not KEY_FILE.is_file() or KEY_FILE.is_symlink():
                raise PlanError("missing_openai_key")
            key=KEY_FILE.read_text(encoding="utf-8-sig").strip()
            if not key or any(c.isspace() for c in key):
                raise PlanError("invalid_key_file")
            headers["Authorization"]="Bearer "+key
        elif os.getenv("DUAL_CHAT_KEY"):
            headers["Authorization"]="Bearer "+os.environ["DUAL_CHAT_KEY"]
        try:
            data=post_json(lambda:_planner_connection(cfg),
                           cfg.path or "/",payload.encode(),headers)
        except LimitError as exc:
            raise PlanError(str(exc)) from exc
        self.last_model=data.get("model")
        message=data["choices"][0]["message"]
        if message.get("tool_calls") or message.get("refusal"):
            raise PlanError("no_valid_choice")
        return message["content"]

class ReasoningAgent:
    def __init__(self,provider=None):
        self.provider=provider
        self.hint=""
        self.store=None
        self.tool_log=None
        self.rounds=ReasoningRounds()

    @monitored_request
    def _request(self,payload,*,reply_limit=CONFIG.planning.max_step_reply_bytes,error="invalid_replan",images=()):
        request=self.rounds.prompt(payload)
        data=encode(request)
        size=len(data.encode())
        self.rounds.max_context_bytes=max(self.rounds.max_context_bytes,size)
        if self.tool_log:
            self.tool_log("reasoning_request",mode=request.get("mode","plan"),
                          **self.rounds.summary(),round_instruction=request["round_instruction"],
                          severity=request.get("severity","normal"))
        raw=self.provider.choose_images(data,images) if images else self.provider.choose(data)
        if not isinstance(raw,str) or len(raw.encode())>reply_limit:
            if error=="tool_response_size":
                raise ToolError(error)
            raise PlanError(error)
        # Unwrap only a single complete fenced JSON reply. Never extract a plan from prose.
        if payload.get("mode")=="session" or getattr(self,"supervised",False):
            lines=raw.strip().splitlines()
            if len(lines)>=3 and lines[0].strip().lower() in ("```json","```") and lines[-1].strip()=="```":
                raw="\n".join(lines[1:-1])
        response=self.rounds.accept(json.loads(raw,object_pairs_hook=no_duplicates))
        if self.tool_log and request["request_estimate"]:
            self.tool_log("reasoning_estimate",**self.rounds.summary())
        return response,size

    def design(self,need,sources,*,admission,fields=(),previous=None,error=None,errors=None):
        if admission.basis not in ("missing","faster") or not admission.requested:
            raise PlanError("tool_evidence_required")
        errors=[] if errors is None else errors
        if self.provider is None:
            spec=local_design(need,sources)
            if not spec or previous:
                raise PlanError("tool_design_unavailable")
            return validate(spec,sources,fields)
        inputs=({"feedback":{"scalars":" ".join(fields),"arrays":""}} if fields else catalog(sources))
        for _ in range(2 if previous is None else 1):
            spec=None
            request=dict(mode="build_tool",need=need,sources=inputs,basis=admission.basis,
                         requires=admission.requested,reason=admission.reason)
            if error:
                request.update(error=error,previous=previous)
            try:
                spec,_=self._request(request,reply_limit=32768,error="tool_response_size")
                if spec=={"choice":"review"}:
                    raise PlanError("tool_inputs_missing")
                tool=validate(spec,sources,fields)
                if not set(admission.requested)<=dict(tool.outputs).keys():
                    raise ToolError("missing_requested_fields")
                if (("candidate" in admission.requested)!=(tool.source=="motion") or
                        ("waypoint" in admission.requested)!=(tool.source=="route")):
                    raise ToolError("motion_contract")
                return tool
            except PlanError:
                raise
            except ToolError as exc:
                error=str(exc)[:96]
                previous=None
                if isinstance(spec,dict) and len(encode(spec))<31000:
                    previous=spec
            except Exception as exc:
                error="invalid_tool_reply_"+type(exc).__name__
                previous=None
            errors.append(error)
        raise PlanError("tool_validation_failed_"+errors[-1])

    def compute(self,tool,need,sources,make_inputs,log,*,fields=(),cached=False):
        """Repair against the same observations. Recompute only the derived quantities."""
        for attempt in range(2):
            log("tool_attempt",name=tool.name,version=tool.version(),source=tool.source,
                cached=cached and not attempt,attempt=attempt+1)
            try:
                start=time.perf_counter()
                rows=[]
                compute_seconds=0.
                input_bytes=0
                for nums,arrays in make_inputs():
                    # Iterating the input generator can itself extract masks and project points.
                    input_bytes+=sum(a.nbytes for a in arrays.values())
                    before=time.perf_counter()
                    rows.append(tool.compute(nums,arrays))
                    compute_seconds+=time.perf_counter()-before
                elapsed=(time.perf_counter()-start)*1000
                if not rows:
                    raise ToolError("no_inputs")
            except ToolError as exc:
                log("tool_error",reason=str(exc),name=tool.name)
                if attempt or self.provider is None:
                    raise
                gate=Admission("missing",tuple(dict(tool.outputs)),"Repair failed capability")
                fixed=self.design(need,[tool.source],fields=fields,previous=tool.spec(),error=str(exc),admission=gate)
                if tuple(dict(fixed.outputs))!=tuple(dict(tool.outputs)):
                    raise ToolError("repair_changed_outputs")
                tool=fixed
                continue
            per_call_ms=1000*compute_seconds/len(rows)
            best=optimize(self,tool,need,make_inputs,rows,per_call_ms,log,input_bytes=input_bytes/len(rows))
            if self.store and (not cached or attempt or best!=tool):
                try:
                    self.store.put(need,sources,best,fields)
                except OSError as exc:
                    log("tool_cache_error",error_type=type(exc).__name__)
            log("tool_result",name=tool.name,version=tool.version(),rows=len(rows),elapsed_ms=round(elapsed,3),
                compute_ms=round(1000*compute_seconds,3),per_call_ms=round(per_call_ms,3))
            return dict(name=tool.name,version=tool.version(),source=tool.source,rows=rows,
                        reused=cached and not attempt)

    def choose_step(self, context):
        """One choice from E's current offer. Never accept a model-supplied sequence."""
        if self.provider is None:
            return context["recommended"]
        if self.hint:
            context = dict(context, human_hint=self.hint)
        reply, _ = self._request(context, error="invalid_step_reply")
        if not isinstance(reply, dict) or set(reply) != {"choice"}:
            raise PlanError("invalid_step_reply")
        return reply["choice"]

    def next_action(self,feedback):
        """Choose a skill. Coordinates, tool calls and feedback processing belong to E."""
        options=feedback["allowed"]
        if self.provider is None:
            if "move_view" in options and any(w in self.hint for w in ("换视角","换位观察")):
                return "move_view"
            return feedback["recommended"]
        payload={**feedback,"human_hint":self.hint} if self.hint else feedback
        return self._choice(payload,options)

    def replan(self,advice):
        """E owns the task and offers only alternatives that are available now."""
        options=advice["allowed"]
        if self.provider is None:
            return advice["recommended"]
        payload={key:advice[key] for key in (
            "stage","severity","code","cause","round","expected_rounds","stalled","same_error","evidence",
            "first_error","error_type","rounds_left","overrun",
            "completed","missing","tried","required","allowed","recommended",
            "instruction","if_miss","recoveries_left")}
        payload["mode"]="recover"
        return self._choice(payload,options)

    def _choice(self,payload,options):
        fields=values_from_feedback(payload)
        offered=list(options)
        if fields and self.store:
            offered.append("create_tool")
        decision=self._ask_choice(dict(payload,allowed=offered),CONFIG.planning.max_replan_bytes)
        if (isinstance(decision,dict) and set(decision)=={"choice","need","basis","requires","reason"}
                and decision["choice"]=="create_tool" and "create_tool" in offered):
            need=decision["need"]
            if not isinstance(need,str) or not need.strip() or len(need.encode())>300:
                raise PlanError("invalid_tool_request")
            sources=("feedback",)
            log=self.tool_log or (lambda *a,**k:None)
            try:
                cached=self.store.get(need,sources,fields)
                if not cached:
                    gate=missing(decision,(),extra=fields)
                    log("tool_gate",basis=gate.basis,requires=gate.requested,reason=gate.reason)
                tool=cached or self.design(need,sources,fields=fields,admission=gate)
                result=self.compute(tool,need,sources,lambda:[(fields,{})],log,
                                    fields=fields,cached=bool(cached))
                extra={"derived":result["rows"][0]}
            except (PlanError,ToolError) as exc:
                extra={"tool_error":str(exc)[:96]}
                log("tool_unavailable",reason=extra["tool_error"])
            decision=self._ask_choice(dict(payload,**extra),CONFIG.planning.max_enriched_replan_bytes)
        if not isinstance(decision,dict) or set(decision)!={"choice"} or decision["choice"] not in options:
            raise PlanError("invalid_replan")
        return decision["choice"]

    def _ask_choice(self,payload,limit):
        # Bound the original evidence separately from the fixed-size round reminder.
        if len(encode(payload).encode())>limit:
            raise PlanError("replan_context_limit")
        return self._request(payload)[0]

    @staticmethod
    def choose(context_json):
        data=json.loads(context_json)
        text=data["brief"].lower()
        candidates=[]
        dictionary={
            "probe_sim":CONTACT_WORDS,
            "reframe_sim":("移动","换视角","调整视角","换位","对准","居中","reframe","move"),
            "measure":("只测量","仅测量","measure"),
            "check_depth":("检查深度覆盖","检查深度有效","check_depth"),
            "inspect":("质量","检查画面","inspect","画面检查"),
            "preview":("预检","preview"),
            "segment":("分割","segment","掩码"),
            "depth":("补全","refine","深度修复","depth"),
            "locate":("三维","定位","3d","locate","联合"),
        }
        for recipe,keywords in dictionary.items():
            if recipe in data["allowed"] and any(k in text for k in keywords):
                candidates.append(recipe)
        if "check_depth" in candidates:
            candidates=["check_depth"]
        elif "probe_sim" in candidates:
            candidates=["probe_sim"]
        elif wants_contact(text) and "segment" in data["allowed"]:
            candidates=["locate" if "locate" in data["allowed"] else "segment"]
        elif "preview" in candidates:
            candidates=["preview"]
        elif "locate" in candidates or set(candidates)=={"segment","depth"}:
            candidates=["locate"]
        choice=candidates[0] if len(candidates)==1 else "review"
        if choice not in data["allowed"]:
            choice="review"
        return encode({"choice":choice})

    def plan(self,brief,allowed,recipe=None,*,rounds=None,dynamic=False):
        self.rounds=rounds or ReasoningRounds()
        plan=self._plan(brief,allowed,recipe,dynamic)
        return replace(plan,reasoning=replace(self.rounds))

    def _plan(self,brief,allowed,recipe,dynamic):
        single = single_goals(allowed) if dynamic else {}
        if recipe is not None:
            if recipe in single:
                return Plan(recipe,single[recipe],"explicit",0)
            if recipe not in allowed or recipe not in ALL:
                raise PlanError("recipe_not_allowed")
            return Plan(recipe,ALL[recipe],"explicit",0)
        base=set(allowed).intersection(ALL)
        sources=(SIM_SOURCES if base.intersection(RECIPES) else
                 base|{"rgb"}|({"raw_depth"} if "depth" in base else set()))
        sources=tuple(sorted(sources))
        options=sorted(base)+["create_tool","review"]
        request={"brief":brief,"allowed":options}
        size=len(encode(request).encode())
        if not brief.strip() or size>CONFIG.planning.max_plan_bytes:
            raise PlanError("brief_missing_or_too_large")
        if dynamic:
            options.extend(single)
            if self.provider:
                request.update(mode="route_dynamic",
                               initial={goal:first_choices(goal) for goal in sorted(base | set(single))})
        cached=self.store.get(brief,sources) if self.store else None
        if cached:
            return ToolPlan("derived",cached.steps(),"cache",0,cached,sources,(),brief)
        library=self.store.library(sources) if self.store else {}
        def reuse(item):
            self.store.put(brief,sources,item)
            return ToolPlan("derived",item.steps(),"cache",size,item,sources,(),brief)
        if library and self.provider:
            options.append("reuse_tool")
            signatures=[dict(version=v,name=t.name,source=t.source,outputs=list(dict(t.outputs)))
                        for v,t in library.items()]
            request["tools"]=signatures
        try:
            local=local_design(brief,sources) if not self.provider else None
            if local:
                matching=next((t for t in library.values() if local==t.spec()),None)
                if matching:
                    return reuse(matching)
                response=dict(choice="create_tool",basis="missing",requires=list(local["outputs"]),
                              reason="Requested local metric is absent from built-in outputs")
            elif self.provider:
                response,size=self._request(request,error="invalid_response")
            else:
                response=json.loads(self.choose(encode(request)),object_pairs_hook=no_duplicates)
            if dynamic and isinstance(response,dict) and response.get("choice") in base | set(single):
                goal = response["choice"]
                steps = single.get(goal) or ALL[goal]
                if self.provider:
                    starts = first_choices(goal)
                    first = response.get("first", starts[0])
                    if set(response) - {"choice", "first"} or first not in starts:
                        raise PlanError("invalid_initial_choice")
                    return RoutedPlan(goal,steps,"chat",size,first)
                if goal in single:
                    return Plan(goal,steps,"local",size)
            if isinstance(response,dict) and response.get("choice")=="reuse_tool":
                if set(response)!={"choice","version"} or response["version"] not in library:
                    raise PlanError("unknown_tool_version")
                return reuse(library[response["version"]])
            if (not isinstance(response,dict) or response.get("choice") not in options or
                set(response)!=({"choice","basis","requires","reason"}
                                if response.get("choice")=="create_tool" else {"choice"})):
                raise PlanError("invalid_choice")
        except PlanError:
            raise
        except Exception as exc:
            raise PlanError("planner_failed_"+type(exc).__name__) from None
        choice=response["choice"]
        if choice=="create_tool":
            try:
                gate=missing(response,base)
            except ToolError as exc:
                if str(exc)=="already_available":
                    for existing in ("segment","depth","locate","inspect","preview"):
                        if existing in base and set(response["requires"])<=BUILTIN[existing]:
                            return Plan(existing,ALL[existing],"builtin",size)
                raise PlanError("tool_gate_"+str(exc)) from exc
            matches=[t for t in library.values() if set(gate.requested)<=dict(t.outputs).keys()]
            if len(matches)==1 and not local:
                return reuse(matches[0])
            errors=[]
            tool=self.design(brief,sources,errors=errors,admission=gate)
            return ToolPlan("derived",tool.steps(),"chat" if self.provider else "local",
                            size,tool,sources,tuple(errors),brief,gate)
        if choice=="review":
            raise PlanError("review_needed")
        return Plan(choice,ALL[choice],"chat" if self.provider else "local",size)
