"""Evidence-based progress and bounded, read-only recovery shared by both executors."""
from collections import Counter
from dataclasses import dataclass
from time import monotonic, sleep
import traceback
from .config import CONFIG

RECOVERY = CONFIG.recovery
CRITERIA = {
    "compute": "基于本轮真实输入计算每个输出字段，确认结果均为有限数值。",
    "segment": "同一帧、目标和阈值下至少一个非空布尔掩码，尺寸匹配且分数有限。",
    "refine": f"深度尺寸匹配、存在有限正值，保留有效量测。有空洞时至少补回 {CONFIG.vision.depth.min_filled_pixels} 个像素或补齐全部空洞。",
    "project": f"逐实例计算相机系坐标，每个实例使用至少 {CONFIG.vision.locate.min_support_points} 个有效支持点，分别保留各目标的结果。",
    "measure": "取得同一快照的有效测量，冲突时换视角分辨目标。",
    "check_quality": "用当前帧量化精度并标明可用方向。",
    "check_view": "候选视角及其绑定快照的预检均有效。",
    "follow_view": "每段核实回执和实际位置，剩余距离严格减少，最终到达目标。",
    "verify_frame": f"使用有效终态帧确认中心误差不超过 {CONFIG.recipes.reframe_sim.max_center_error_px} 像素。",
    "probe_cycle": "用最新力觉判断试探效果，每次采样后退回已确认起点，偏差用于更新候选。",
    "verify_return": "核对回退后的位置、探头状态及力反馈记录。",
    "observe": "重新核验观测质量与快照，依据观测选择下一步尝试。",
    "save": "证据及报告均成功持久化，记录保存结果。",
    "preflight": "工位健康、无人占用、能力完整且快照与任务绑定一致。",
    "final_check": "终态快照匹配，当前帧仍有效，所有必需阶段通过验收。",
}
MOTION={
    "probe":("已有初步方向，先尝试一次可回退的探触，用力反馈补充视觉。",
             "读取当前试探位置的法向与侧向反馈。"),
    "adjust_probe":("已退回起点，结合新观测和上次力偏差重新计算，尝试新位置。",
                    "比较新旧力反馈，确认是否满足接触条件。"),
    "move_view":("尝试移动视角，用新画面补充目标方向和范围。",
                 "获取新帧并比较目标方向和定位质量。"),
}
DIRECTIVES = {
    "retry_read": "保留已有进度，先尝试重读当前工具一次。",
    "service_recheck": "先独立查询常驻服务状态。确认服务可用、实例一致后仅补做当前读取一次，否则保留检查点。",
    "normalize": "保持数据含义不变，改用连续数组、标准标量与已注册的关键字签名。",
    "refresh": "废弃旧观测，仅重新采集一次，并重新核对设备与场景版本。",
    "contrast": "同帧改用已注册的对比度方法，保持相同目标和阈值。",
    "segment_alt": "改用已注册的备用分割器，仍须满足同一目标及置信度要求。",
    "refine_alt": "改用已注册的备用深度后端，保留原始量测和来源。",
    "local_holes": "仅在局部深度一致的区域补小孔，独立标记插值来源和降级状态。",
    "raw_geometry": "只用有效原始深度计算几何信息，保留未完成的深度阶段。",
    "ray_projection": "改用独立的相机射线反投影算法，以同一组内参复核。",
    "repair": "保留已有证据并定位缺口，尝试用可用信号继续推进。",
    "check_storage": "核实目录权限及可用空间，复用内存结果再次尝试写入。",
    "reconcile": "先核对动作回执与当前状态，以确认后的位姿作为下一步起点。",
    "hold": "请工位或操作员确认保护与交接状态，条件就绪后再规划下一步。",
    "review": "根据现有证据推荐一次可逆的观测或试探，结合结果更新判断。",
    "save_plain": "保留内存中的原始结果，改用不压缩的 NPZ 保存并校验，复用当前推理结果。",
}

def diagnose(exc):
    code=getattr(exc,"code",None)
    if isinstance(code,str) and code in CAUSES:
        return code
    if isinstance(exc,(ModuleNotFoundError,ImportError,FileNotFoundError)):
        return "dependency_missing"
    if isinstance(exc,(TimeoutError,ConnectionError)) or type(exc).__name__=="ServiceError":
        return "service_or_transport"
    if isinstance(exc,(TypeError,AttributeError,KeyError,IndexError)):
        return "interface_or_type"
    if isinstance(exc,(ValueError,ArithmeticError,AssertionError)):
        return "invalid_result"
    if isinstance(exc,MemoryError) or type(exc).__name__=="OutOfMemoryError" or (
            isinstance(exc,RuntimeError) and "out of memory" in str(exc).lower()):
        return "resource_pressure"
    if isinstance(exc,OSError):
        return "io_error"
    return "python_error"

CAUSES={
    "derived_tool_failed":"自建工具计算未通过。保留已完成的观测，检查公式、数据范围及可用输入。",
    "dependency_missing":"缺包、权重或依赖文件不可用；同一工具原样重试无效。",
    "service_or_transport":"只读服务或通信异常，先重新连接现有模型。",
    "configuration_mismatch":"核对常驻服务设备及权重目录，匹配已加载的模型。",
    "service_changed":"检测到跨进程结果，用同一服务实例重新获取视觉证据。",
    "interface_or_type":"核对输入类型、数组布局、返回结构和函数签名。",
    "invalid_result":"数据或结果不满足约束，必须重新校验形状、单位及有限值。",
    "resource_pressure":"资源不足，尝试低开销工具。",
    "no_detection":"本轮无符合阈值的实例，可尝试改变视角获取新线索。",
    "no_completion":"本轮没有补全任何缺失像素。",
    "insufficient_support":"有效点数不足以定位所有目标。",
    "no_target":"当前方法未检出目标，换方法或换证据。",
    "no_depth":"缺少可靠量测，尝试使用图像方向或力觉反馈辅助定位。",
    "coarse_only":"已有粗方向，但还没有达到精度要求。",
    "stale_frame":"输入帧与当前状态不匹配。",
    "io_error":"读取或写入异常，复核路径、权限和可用空间。",
    "python_error":"只读计算出现异常，结合异常类型和代码位置选择备用实现。",
    "ambiguous":"存在多个冲突观测，必须补充能区分目标的证据。",
    "no_progress":"候选路径没有缩短剩余距离，退回上次确认位置后重算。",
    "occupied":"工位处于占用状态。",
    "unverified_effect":"回执、目标或现场状态未能相互印证。",
}

REPAIR_GUIDE={
    "dependency_missing":"核对 Robot_Agent 中的缺失模块和本地权重路径，修复后只重做缺失阶段。",
    "service_or_transport":"检查常驻服务状态和日志，服务可用后复用同一任务输入。",
    "interface_or_type":"校对工具签名、数组 dtype 和返回字段，修正适配器后复验。",
    "invalid_result":"对照验收条件定位异常尺寸、数值或置信度，修正数据来源后复验。",
    "resource_pressure":"检查本进程显存或内存占用，确认资源可用再续跑。",
    "no_detection":"保持目标词和阈值，尝试从新视角观察，换帧后使用新任务 ID。",
    "no_completion":"核查深度配准与缺失区域覆盖，保留原始深度及已通过的掩码。",
    "insufficient_support":"核验每个实例的有效点数，尝试依据目标区域换位观察或结合力觉试探。",
}

class EvidenceIssue(Exception):
    def __init__(self,code):
        self.code=code
        super().__init__(code)

class NeedsRepair(Exception):
    def __init__(self,stage,code):
        self.stage,self.code=stage,code
        super().__init__(f"{stage}: {code}")

@dataclass
class ReasoningRounds:
    """One turn per outbound R request. The forecast never authorizes or ends a skill."""
    round: int=0
    initial_estimate: int|None=None
    expected_rounds: int|None=None
    estimated_at: int|None=None
    local_reference: int|None=None
    max_context_bytes: int=0

    def summary(self):
        goal=self.expected_rounds or self.local_reference
        return dict(round=self.round,expected_rounds=goal,max_context_bytes=self.max_context_bytes,
                    estimate_source="model" if self.expected_rounds else ("local" if goal else "pending"),
                    initial_estimate=self.initial_estimate,estimated_at=self.estimated_at,
                    rounds_left=max(0,goal-self.round) if goal else None,
                    overrun=max(0,self.round-goal) if goal else 0)

    def prompt(self,payload):
        self.round+=1
        # Tool design can precede skill binding. Use the two known requests as
        # a provisional reference when the initial planning reply had no estimate.
        if self.round==2 and self.expected_rounds is None and self.local_reference is None:
            self.local_reference=2
        state=self.summary()
        goal,left=state["expected_rounds"],state["rounds_left"]
        message=f"现在是第 {self.round} 轮。"
        if goal:
            origin="你预计" if self.expected_rounds else "按本地参考值，预计"
            message+=f"{origin}需要在 {goal} 轮内完成任务，请根据实际情况合理分配轮数。"
        request=dict(payload,round=self.round,expected_rounds=goal,rounds_left=left,
                     overrun=state["overrun"],estimate_source=state["estimate_source"],
                     request_estimate=self.round<=2)
        if left is not None and left <= CONFIG.planning.strict_rounds_left:
            if request.get("severity")!="critical":
                request["severity"]="strict"
            if state["overrun"]:
                message+=f"已超出预计 {state['overrun']} 轮，继续推进任务。"
            elif left==0:
                message+="本轮是预计的最后一轮。"
            else:
                message+=f"本轮后只剩下 {left} 轮。"
            message+="请在保证安全和任务成功率的情况下，尽快完成任务。"
        if self.round<=2:
            action="复核或修正" if self.expected_rounds else "估计"
            message+=f"请{action}完成整个任务的总轮数，在 JSON 顶层返回 estimated_rounds（正整数，含本轮及已用轮数）。"
            if not goal:
                message+="请根据实际情况合理分配轮数。"
        if payload.get("request_global_plan"):
            message+="本次回复必须附顶层 global_plan，用 1 至 8 个简短的字符串按顺序概括整个任务的实施步骤，最后一步说明如何验收。"
        request["round_instruction"]=message
        return request

    def accept(self,response):
        # Round metadata is separate from the validated action or tool definition.
        if isinstance(response,dict):
            estimate=response.pop("estimated_rounds",None)
            if self.round in (1,2) and type(estimate) is int and self.round<=estimate<=9999:
                if self.round==1:
                    self.initial_estimate=estimate
                self.expected_rounds=estimate
                self.estimated_at=self.round
        return response

class ProgressSupervisor:
    """Operational rounds are local skill attempts, never LLM thought counts."""
    def __init__(self,steps,log,*,extra=None,now=monotonic,reasoning=None):
        self.steps=tuple(steps)
        self.log=log
        self.now=now
        self.started=now()
        self.goal_rounds=len(steps)
        self.reasoning=reasoning or ReasoningRounds()
        self.reasoning.local_reference=self.goal_rounds
        # Preserve a caller's explicit global cap. Normal missions isolate stages.
        self.shared_limit = extra is not None
        self.extra = RECOVERY.max_recoveries if extra is None else extra
        self.stage_recoveries = Counter()
        self.stage_replans = Counter()
        self.completed=[]
        self.tried={}
        self.repeats=Counter()
        self.stalled=0
        self.rounds=0
        self.recoveries=0
        self.replans=0
        self.alerts=[]
        self.methods={}
        self.evidence={}
        self.degraded=[]
        self.proposals=[]
        self.failures={}
        self.log("progress_plan",steps=self.steps,expected_rounds=self.goal_rounds,
                 recovery_allowance=self.extra,reasoning=self.reasoning.summary())

    def remaining_recovery(self,stage):
        used = self.recoveries if self.shared_limit else self.stage_recoveries[stage]
        return max(0,self.extra-used)

    def charge_recovery(self,stage):
        self.stage_recoveries[stage] += 1
        self.recoveries += 1

    def charge_replan(self,stage):
        if self.stage_replans[stage]>=min(self.extra,RECOVERY.max_replans):
            return False
        self.stage_replans[stage] += 1
        self.replans += 1
        return True

    def begin(self,stage,method):
        self.rounds+=1
        self.tried.setdefault(stage,[]).append(method)
        self.log("attempt",stage=stage,method=method,round=self.rounds)

    def confirm(self,stage,method,**evidence):
        if stage not in self.completed:
            self.completed.append(stage)
            self.stalled=0
        self.methods[stage]=method
        self.evidence[stage]=evidence
        remaining=self.remaining()
        next_step=next((s for s in remaining if s not in self.degraded),None)
        self.log("progress",stage=stage,method=method,completed=[s for s in self.completed if s not in self.degraded],
                 evidence=evidence,remaining=remaining,next_stage=next_step,
                 next_required=CRITERIA.get(next_step),over_budget=self.rounds>self.goal_rounds,
                 elapsed_ms=round((self.now()-self.started)*1000,1))

    def remaining(self):
        return [s for s in self.steps if s not in self.completed or s in self.degraded]

    def advise(self,stage,code,allowed,exc=None,final=False):
        allowed=list(allowed)
        self.failures.setdefault(stage,code)
        self.stalled+=1
        self.repeats[(stage,code)]+=1
        count=self.repeats[(stage,code)]
        severity="critical" if final else ("strict" if max(self.stalled, count) >= RECOVERY.strict_after_failures or
                                           self.rounds>=self.goal_rounds else "warning")
        missing=self.remaining()
        method=allowed[0]
        root=self.failures[stage]
        instruction=DIRECTIVES[method]
        if method=="repair":
            instruction=REPAIR_GUIDE.get(root,instruction)
        tried=list(self.tried.get(stage,[]))
        where=None
        if exc is not None and exc.__traceback__:
            f=traceback.extract_tb(exc.__traceback__)[-1]
            where=f"{f.filename.replace(chr(92),'/').split('/')[-1]}:{f.lineno}:{f.name}"
        detail={}
        if isinstance(exc,ImportError) and exc.name and str(exc.name).replace(".","").isidentifier():
            detail["module"]=str(exc.name)[:80]
        if isinstance(exc,OSError) and isinstance(exc.errno,int):
            detail["errno"]=exc.errno
        msg=dict(stage=stage,severity=severity,code=code,first_error=root,detail=detail,evidence=dict(self.evidence),
                 error_type=type(exc).__name__ if exc else None,location=where,
                 cause=CAUSES.get(code,"当前阶段的退出证据尚未满足。"),
                 round=self.rounds,expected_rounds=self.goal_rounds,
                 rounds_left=max(0,self.goal_rounds-self.rounds),
                 overrun=max(0,self.rounds-self.goal_rounds),
                 recoveries_left=self.remaining_recovery(stage),stalled=self.stalled,
                 same_error=count,completed=[s for s in self.completed if s not in self.degraded],missing=missing,tried=tried,
                 required=CRITERIA.get(stage,"核对任务约束与实际结果。"),
                 allowed=allowed,recommended=method,
                 instruction=instruction,
                 if_miss="保留已确认结果，根据本次反馈重新计算并尝试下一候选方法。",
                 elapsed_ms=round((self.now()-self.started)*1000,1))
        self.alerts.append(msg)
        self.log("supervisor",**msg)
        return msg

    def propose(self,reasoner,stage,options,evidence,*,attempt=1,remaining=1,scope="simulation"):
        recommended=options[0]
        instruction,expected=MOTION[recommended]
        on_miss=("根据新视角重新估计方向，再选择下一次移动。" if recommended=="move_view"
                 else "采样后先退回已确认位置，再结合新画面和力偏差计算下一候选。")
        feedback=dict(mode="next_action",scope=scope,stage=stage,attempt=attempt,
                      attempts_left=remaining,round=self.rounds,expected_rounds=self.goal_rounds,
                      evidence=evidence,allowed=list(options),recommended=recommended,
                      instruction=instruction,expected=expected,on_miss=on_miss)
        self.log("motion_request",**feedback)
        try:
            choice=reasoner.next_action(feedback) if reasoner else recommended
            if choice not in options:
                raise ValueError("unregistered_motion")
        except Exception as exc:
            self.log("motion_reply_rejected",error_type=type(exc).__name__,fallback=recommended)
            choice=recommended
        instruction,expected=MOTION[choice]
        proposal=dict(action=choice,stage=stage,scope=scope,attempt=attempt,
                      instruction=instruction,expected=expected,
                      on_miss=on_miss if choice!="move_view" else "结合新帧重新估计方向。")
        self.proposals.append(proposal)
        self.log("motion_proposal",**proposal)
        return proposal

    def summary(self):
        return {"expected_rounds":self.goal_rounds,"rounds":self.rounds,
                "reasoning":self.reasoning.summary(),
                "elapsed_ms":round((self.now()-self.started)*1000,1),
                "recoveries_left":self.remaining_recovery((self.remaining() or ["done"])[0]),
                "stage_recoveries":dict(self.stage_recoveries),"stage_replans":dict(self.stage_replans),
                "completed":[s for s in self.completed if s not in self.degraded],"remaining":self.remaining(),
                "evidence":dict(self.evidence),"over_budget":self.rounds>self.goal_rounds,
                "methods":dict(self.methods),"degraded":list(self.degraded),
                "first_errors":dict(self.failures),
                "motion_proposals":len(self.proposals),
                "last_proposal":self.proposals[-1] if self.proposals else None,
                "recovery_count":self.recoveries,"replans":self.replans,"no_progress":self.stalled,
                "last_advice":self.alerts[-1] if self.alerts else None,
                "advice_resolved":bool(self.alerts) and not self.remaining() and self.stalled==0}

class RecoveryManager:
    """Only trusted read-only callables belong here. No delivery, motion or database retries."""
    def __init__(self,progress,reasoner=None):
        self.p=progress
        self.reasoner=reasoner

    def select(self,msg):
        allowed=msg["allowed"]
        if (len(allowed)==1 or self.reasoner is None or not self.reasoner.provider
                or not self.p.charge_replan(msg['stage'])):
            return allowed[0]
        try:
            choice=self.reasoner.replan(msg)
            if choice not in allowed:
                raise ValueError("invalid recovery choice")
            self.p.log("replan_reply",stage=msg["stage"],choice=choice)
            return choice
        except Exception as exc:
            # An invalid advisory response gets no authority over local policies.
            self.p.log("replan_rejected",stage=msg["stage"],error_type=type(exc).__name__,
                       policy=allowed[0])
            return allowed[0]

    def read(self,stage,method,primary,*,alternatives=None,normalize=None,repairable=(),
             nested=False,evidence=None,degraded=(),probe=None):
        """One primary, at most one local repair and two distinct backup methods."""
        tried=set()
        alternatives=alternatives or {}
        action=primary
        original=method
        root=None
        transport_failed=False
        p=self.p
        def checked_read():
            sleep(RECOVERY.service_recheck_delay_s)
            probe()
            p.log("service_ready",stage=stage)
            return primary()
        while True:
            tried.add(method)
            if not nested or method!=original:
                p.begin(stage,method)
            try:
                value=action()
            except Exception as exc:
                if isinstance(exc,repairable):
                    raise
                code=diagnose(exc)
                if root is None or (root in ("no_detection","no_completion","insufficient_support")
                                    and not isinstance(exc,EvidenceIssue)):
                    root=code
                local=None
                if method==original:
                    if code in ("interface_or_type","invalid_result") and normalize:
                        local=("normalize",normalize)
                    elif code in ("python_error","io_error","service_or_transport") and stage!="save":
                        local=("retry_read",primary)
                options={name:fn for name,fn in alternatives.items() if name not in tried}
                if method=="retry_read" and code=="service_or_transport":
                    transport_failed=True
                if (probe and transport_failed and "service_recheck" not in tried
                        and code in ("service_or_transport","no_completion","no_detection")):
                    options["service_recheck"]=checked_read
                if code not in ("no_detection","no_target"):
                    options.pop("contrast",None)
                if code=="insufficient_support":
                    options.pop("ray_projection",None)
                if not p.remaining_recovery(stage) or len(tried) >= RECOVERY.max_read_methods:
                    local,options=None,{}
                if local:
                    method,action=local
                    p.advise(stage,code,[method],exc)
                elif options:
                    feedback=p.advise(stage,code,list(options),exc)
                    # Use the best registered fallback locally before paying for advice.
                    # A model only arbitrates remaining choices after local attempts failed.
                    method=next(iter(options)) if stage=="save" or len(tried)==1 else self.select(feedback)
                    action=options[method]
                else:
                    p.advise(stage,code,["check_storage" if stage=="save" else "repair"],exc,final=True)
                    raise NeedsRepair(stage,root) from exc
                p.charge_recovery(stage)
                p.log("recovery",stage=stage,reason=code,strategy=method)
                if method=="retry_read":
                    sleep(RECOVERY.retry_delay_s)
                continue
            if not nested:
                if method in degraded:
                    p.degraded.append(stage)
                p.confirm(stage,method,**(evidence(value) if evidence else {}))
            return value
