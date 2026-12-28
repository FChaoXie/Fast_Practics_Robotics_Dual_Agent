"""Decide which failed session steps can be replanned. Never retry a batch here."""
from collections import deque, defaultdict
from .geometry import GEOMETRY
from .motion import ACTIONS, QUERIES, VISION
import http.client
import json
import sys

from .config import CONFIG
from .monitor.recorder import clean
from .reasoning import PlanError
from .toolmaking import ToolError
from .supervision import diagnose, ReasoningRounds
from .motion import Rejected

# Library callers without a human handoff keep their original fail-closed contract.
_CORRECTABLE = frozenset("""
invalid_arguments tool_arguments skill_arguments invalid_parameters invalid_inputs
invalid_input_array invalid_output_types expected_finite_bounded_scalar
expected_unique_output_names invalid_output_name expected_compute_function
duplicate_or_reserved_name worker_output_mismatch invalid_array expected_rgb8
expected_boolean_mask expected_xyz expected_depth_metres artifact_type_mismatch
unknown_or_evicted_artifact unknown_frame evicted_frame wrong_or_stale_view
different_capture_groups need_both_wrists invalid_depth outside_image
integer_pixel_required_for_depth point_behind_camera behind_camera
degenerate_baseline reprojection_error depth_size mask_size invalid_cameras
expected_rigid_transform unsynchronized_capture too_many_images
unsynchronized_sources_use_single_capture tcp_calibration_unavailable
base_calibration_unavailable camera_extrinsics_unavailable gripper_width_unavailable
joint_velocity_unavailable end_pose_unavailable gripper_feedback_unavailable
""".split())


def stage(name,phase="steps"):
    if phase!="steps":
        return phase
    if name in ("grip","get_gripper","get_gripper_feedback"):
        return "gripper"
    if name in (*ACTIONS,*QUERIES):
        return "motion"
    if name in ("capture","capture_multi","capture_after_move","get_depth","get_rgb","get_camera"):
        return "sensing"
    if name in (*VISION,"segment","depth","locate","inspect_image"):
        return "vision"
    if name in (*GEOMETRY,"cloud","to_world","to_pixel","triangulate","transform_points"):
        return "geometry"
    return "computation"


def correctable(exc):
    reason = str(exc)
    if isinstance(exc,Rejected):
        return reason not in ("motion_stop_requested","motion_fault_latched")
    return reason in _CORRECTABLE or reason.startswith(("worker_","unknown_variable_","expected_","invalid_geometry","empty_selection","degenerate_geometry","mixed_frame_artifacts","validation_mismatch"))


def feedback_for(exc,steps,index):
    step = steps[index]
    path = getattr(exc,"tool_path",[step["tool"]])
    info = dict(status="tool_error",reason=reason_for(exc),tool=path[-1],tool_path=path,
                failed_step=index+1,completed_steps=index,skipped_steps=len(steps)-index-1,
                previous_steps_may_have_completed=True)
    info["recent_completed_tools"] = [s["tool"] for s in steps[max(0,index-12):index]]
    if "as" in step:
        info["unwritten_variable"] = step["as"]
    # The planner is stateless. Return its variable references, never resolved pixels.
    info["references"] = {k:v for k,v in list(step.get("args",{}).items())[:24]
                          if len(k)<=40 and isinstance(v,str) and v.startswith("$") and len(v)<=128}
    if isinstance(exc,Rejected):
        info.update(status="rejected",rejected_action_executed=False)
    if hasattr(exc,"candidates"):
        info["preview_candidates"] = exc.candidates
    if getattr(exc,"repeated",False):
        info["repeated_failure"] = True
        info["action_required"] = "已跳过重复计算。请更换参数、采集新数据或采用其他工具。"
    if hasattr(exc,"expected"):
        info.update(field=exc.field,expected=exc.expected)
    if hasattr(exc,"schema"):
        info.update(exc.schema)
        info["hint"] = ("compute(s,a) 中 s 仅存单个数值，数值列表、坐标、矩阵和深度均从 a 读取。"
                        "scalar 每个字段只能返回一个有限数值。请用新名称定义修正版或改用其他工具。")
        if hasattr(exc,"field"):
            info["field"] = exc.field
        if hasattr(exc,"line"):
            info["line"] = exc.line
        # Only return code the planner supplied in this batch, never host tool source.
        for previous in steps[:index]:
            args = previous.get("args",{})
            if previous["tool"]=="create_tool" and args.get("name")==path[-1]:
                info["code"] = str(args.get("code",""))[:3200]
                break
    return info


def transient_read(name,entry,exc):
    return (CONFIG.recovery.max_recoveries>0 and CONFIG.recovery.max_read_methods>1
            and entry.kind=="builtin" and name in {
                "capture","capture_multi","capture_after_move","get_camera","get_depth","get_rgb",
                "segment","locate","depth","get_robot_state","get_tcp","get_gripper","get_joints",
                "get_end_pose","get_joint_velocities","get_gripper_feedback"}
            and (isinstance(exc,(ConnectionError,TimeoutError)) or
                 str(exc)=="unsynchronized_capture" or type(exc).__name__=="ServiceError"))


def split_plan(answer, *, required, previous):
    """Separate the advisory outline before validating any executable batch."""
    if not isinstance(answer,dict):
        raise PlanError("invalid_session_reply")
    if "global_plan" not in answer:
        if required and previous is None:
            raise PlanError("missing_global_plan")
        return previous,validate_answer(answer)
    reply = dict(answer)
    plan = reply.pop("global_plan")
    if (not isinstance(plan,list) or not 1<=len(plan)<=8 or
            any(not isinstance(x,str) or not 1<=len(x.strip())<=64 or
                len(x.strip().splitlines())!=1 for x in plan)):
        raise PlanError("invalid_global_plan")
    plan = [x.strip() for x in plan]
    if previous is not None and plan!=previous:
        raise PlanError("unexpected_global_plan_change")
    return plan,validate_answer(reply)


def validate_answer(answer):
    if not isinstance(answer,dict):
        raise PlanError("invalid_session_reply")
    answer = dict(answer)
    if "decision" in answer:
        decision = answer.pop("decision")
        fields = {"goal","observation","uncertainty","reason","strategy","expected_result"}
        if (not isinstance(decision,dict) or set(decision)-fields or
                any(not isinstance(v,str) or len(v)>500 for v in decision.values())):
            raise PlanError("invalid_decision_summary")
    for key in ("answer","ask_human"):
        if set(answer)=={key} and isinstance(answer[key],str) and answer[key].strip():
            return answer
    if "steps" not in answer or set(answer)-{"steps","continue","reuse"}:
        raise PlanError("invalid_session_plan")
    if any(type(answer.get(k,False)) is not bool for k in ("continue","reuse")):
        raise PlanError("invalid_session_flags")
    return answer


def reason_for(exc):
    # Untrusted exception messages can include data or transport credentials.
    if isinstance(exc,(ToolError,PlanError)):
        return clean(str(exc))[:420]
    if isinstance(exc,json.JSONDecodeError):
        return "invalid_json"
    return type(exc).__name__+" / "+diagnose(exc)


def alternative_tools(catalog,tool):
    choices = {"capture","capture_multi","get_camera","get_depth","to_world","get_rgb",
               "triangulate","measure_assembly","inspect_image","create_tool"}
    if tool in ("move_l","move_j","grip","adjust_view","look_at"):
        choices = {"get_robot_state","preview_motion","capture_multi","evaluate_view"}
    return sorted(choices.intersection(catalog.get("builtins",{}))-{tool})+list(catalog.get("candidates",{}))[:3]


class SessionRun:
    """One live task. An intervention returns to planning, never to a motion command."""
    def __init__(self,session,brief):
        self.s = session
        self.brief = brief
        self.left = session.max_requests
        self.repair_limit = min(CONFIG.recovery.max_recoveries,CONFIG.recovery.max_replans)
        self.repairs = defaultdict(lambda:self.repair_limit)
        self.completed = deque(maxlen=12)
        self.feedback = None
        self.advice = ""
        self.steps = None
        self.index = 0
        self.catalog = {}
        self.phase = "context"
        self.turn = 0
        self.global_plan = None
        # Older scripted providers may return only steps. Built-in planners opt in.
        self.require_plan = getattr(session.reasoner.provider,"require_global_plan",False) is True
        self.local_left = defaultdict(lambda:CONFIG.recovery.max_recoveries)

    def local_retry(self,name,message):
        if not self.local_left[stage(name)] or not self.s._budget or CONFIG.recovery.max_read_methods<2:
            return False
        self.local_left[stage(name)] -= 1
        self.s._budget -= 1
        self.s.state.calls += 1
        if self.s.trace:
            self.s.trace.emit("local_retry",name=name,message=message)
        return True

    def pause(self,reason,*,locked=False):
        s = self.s
        if not s.on_pause:
            raise PlanError(reason)
        f = self.feedback if isinstance(self.feedback,dict) else {}
        extend = self.left<=0 or s._budget<=0
        info = dict(reason=reason,phase=self.phase,locked=locked,needs_extension=extend,
                    completed=list(self.completed),failed_tool=f.get("tool"),skipped_steps=f.get("skipped_steps",0),
                    requests_left=self.left,calls_left=s._budget,max_requests=s.max_requests,max_calls=s.max_calls)
        while True:
            reply = s.on_pause(info)
            if locked or (extend and reply.get("extend") is not True):
                continue
            if extend:
                self.left += s.max_requests
                s._budget += s.max_calls
            if reply.get("advice"):
                self.advice = reply["advice"]
            bucket = f.get("recovery_stage",self.phase)
            self.repairs.pop(bucket,None)
            self.local_left.pop(bucket,None)
            self.feedback = dict(f,human_review=True,reason=reason)
            return

    def context(self):
        s = self.s
        focus = self.feedback if isinstance(self.feedback,dict) else {}
        query = self.brief+" "+str(focus.get("tool",""))+" "+str(focus.get("reason",""))[:300]
        self.catalog = s.registry.catalog(query)
        if s.library.notes:
            self.catalog["reuse_checks"] = s.library.notes.copy()
        if not s.allow_images:
            self.catalog["builtins"].pop("inspect_image",None)
        context = dict(mode="session",brief=self.brief,**self.catalog,variables=s.state.summary(),
                       feedback=self.feedback,images=s._pending.copy(),calls_left=s._budget,
                       requests_left=self.left,recent_completed_tools=list(self.completed))
        context["request_global_plan"] = self.global_plan is None and (self.turn==0 or self.require_plan)
        if self.global_plan is not None:
            context["global_plan"] = self.global_plan
        if self.advice:
            context["human_advice"] = self.advice
        if s.physical:
            context["session_kind"] = "hardware"
        if s.motion:
            if "get_workcell" in self.catalog["builtins"]:
                context["workcell"] = s.motion.get_workcell()
            if "get_robot_state" in self.catalog["builtins"]:
                context["robot_state"] = s.motion.get_robot_state()
                if s.physical and s.trace:
                    s.trace.emit("arm_sample", states=context["robot_state"])
            context["last_motion_stamp"] = s.motion.last
        self.phase = "images"
        if s._pending and not callable(getattr(s.reasoner.provider,"choose_images",None)):
            raise PlanError("vision_provider_required")
        images = [s.sensors.inspect_image(ref) for ref in s._pending]
        if images:
            context["original_shapes"] = {r:s.artifacts.describe(r)["shape"] for r in s._pending}
        return context,images

    def failed(self,exc):
        s = self.s
        reason = reason_for(exc)
        interactive = s.on_pause is not None
        if not interactive and not (isinstance(exc,ToolError) and correctable(exc)):
            raise exc
        locked = bool(s.motion and (s.motion.unconfirmed or s.motion.stopped))
        locked = locked or reason.startswith(("motion_interrupted","motion_stop_requested",
            "motion_fault_latched","invalid_driver_preview","untrusted_driver","simulation_stopped_"))
        if self.phase=="images":
            s._pending.clear()
        feedback = dict(status="tool_error" if self.phase=="steps" else "planner_error",
                        phase=self.phase,reason=reason,previous_steps_may_have_completed=True)
        if self.phase=="steps" and isinstance(self.steps,list) and self.index<len(self.steps):
            step = self.steps[self.index]
            if (isinstance(step,dict) and isinstance(step.get("tool"),str)
                    and isinstance(step.get("args",{}),dict) and len(self.steps)<=s.max_calls):
                feedback.update(feedback_for(exc,self.steps,self.index))
            else:
                feedback.update(failed_step=self.index+1,completed_steps=self.index,
                                skipped_steps=len(self.steps)-self.index-1)
        if self.phase=="request" and isinstance(self.feedback,dict):
            # A bad reply or a connection error must not erase the original tool evidence.
            original = self.feedback.get("original")
            if original is None and self.feedback.get("status")!="planner_error":
                original = self.feedback
            if original:
                feedback["original"] = original
        bucket = stage(feedback.get("tool"),self.phase)
        feedback["recovery_stage"] = bucket
        choices = alternative_tools(self.catalog,feedback.get("tool"))
        if bucket in ("geometry","computation"):
            choices = [n for n in ("artifact_source","cloud","crop_cloud","cloud_stats","height_profile",
                                  "describe_tool","search_tools") if n in self.catalog.get("builtins",{})
                       and n!=feedback.get("tool")] + choices
        feedback["alternatives"] = choices
        feedback["local_recovery"] = "已检查本地修复和可用替代，未获得有效结果"
        if s.trace:
            s.trace.emit("local_check",message=feedback["local_recovery"],phase=self.phase)
        self.feedback = feedback
        detail = reason
        if "line" in feedback:
            detail += f"，代码第 {feedback['line']} 行"
        if "field" in feedback:
            detail += f"，字段 {feedback['field']}"
        if "failed_step" in feedback:
            detail = (f"第 {self.turn} 轮第 {feedback['failed_step']} 步 {feedback.get('tool','')} "
                      f"失败 ({detail})，跳过后续 {feedback['skipped_steps']} 步")
        if locked:
            self.pause(detail,locked=True)
            return
        if self.phase=="context" or (self.phase=="request" and (
                reason.startswith(("planner_http_","planner_connect_","invalid_endpoint","invalid_key_file","missing_openai_key",
                                   "https_or_localhost_required")) or isinstance(exc,(OSError,http.client.HTTPException)))):
            self.pause(detail)
            return
        rejected = isinstance(exc,Rejected) and not interactive
        if not self.left or not s._budget or (not rejected and not self.repairs[bucket]):
            limit = "规划轮数" if not self.left else "工具调用" if not s._budget else "工具纠错"
            message = detail+" · "+limit+"预算已用尽"
            if not interactive:
                raise ToolError(message) from exc
            self.pause(message)
            return
        if not rejected:
            self.repairs[bucket] -= 1
        feedback["tool_repairs_left"] = self.repairs[bucket]
        message = detail+"，交给 R 重新规划"
        if s.trace:
            s.trace.emit("replan",message=message,feedback=feedback)
        print(message,file=sys.stderr,flush=True)

    def run(self,image):
        s = self.s
        # A session can serve several independent tasks.
        s.reasoner.rounds = ReasoningRounds()
        if image is None and self.brief in s._routes:
            name = s._routes[self.brief]
            if s.trace:
                s.trace.emit("reuse",name=name)
            self.phase,self.steps = "steps",[{"tool":name}]
            try:
                return s._steps(self.steps,{},top=True)
            except Exception as exc:
                s._routes.pop(self.brief,None)
                self.failed(exc)
        if image is not None:
            self.phase = "images"
            try:
                s._dispatch("inspect_image",{"image":image},{})
            except Exception as exc:
                self.failed(exc)
        if not s.reasoner.provider:
            raise PlanError("use_call_tool_or_configure_planner")
        while True:
            # A final text report consumes a planning turn but no tool calls.
            if not self.left:
                self.pause("session_request_budget · 规划轮数已用尽")
            if s.motion and (s.motion.stopped or s.motion.unconfirmed):
                self.pause("motion_stop_requested",locked=True)
            self.phase,self.steps,self.index = "context",None,0
            try:
                try:
                    context,images = self.context()
                except (TimeoutError,ConnectionError):
                    if self.phase!="context" or CONFIG.recovery.max_read_methods<2 or not CONFIG.recovery.max_recoveries:
                        raise
                    if s.trace:
                        s.trace.emit("local_retry",message="重新读取工位和机械臂状态")
                    context,images = self.context()
                self.phase = "request"
                self.left -= 1
                self.turn += 1
                s.state.requests += 1
                answer,_ = s.reasoner._request(context,reply_limit=32768,images=images)
                plan,answer = split_plan(answer,required=self.require_plan,previous=self.global_plan)
                if self.global_plan is None and plan is not None:
                    self.global_plan = plan
                    if s.trace:
                        s.trace.emit("global_plan",steps=plan)
                    print("全局任务步骤 · "+" → ".join(clean(plan)),file=sys.stderr,flush=True)
                s._pending.clear()
                if "steps" in answer:
                    self.phase,self.steps = "steps",answer["steps"]
                    result = s._steps(self.steps,{},top=True)
            except Exception as exc:
                self.failed(exc)
                continue
            if s.motion and (s.motion.stopped or s.motion.unconfirmed) and s.on_pause:
                self.pause("motion_stop_requested",locked=True)
            if "ask_human" in answer:
                self.pause(clean(answer["ask_human"])[:500])
                continue
            if "answer" in answer:
                value = answer["answer"]
                if s.on_pause and value.strip().startswith(("REVIEW","无法继续","无法完成","需要人工协助","需要人工介入")):
                    self.pause(clean(value)[:500])
                    continue
                return value
            if s.motion and s.motion.enabled and s.on_pause and not s._pending and not answer.get("continue"):
                # A tool receipt is not a task verdict. Ask R to verify or explicitly conclude.
                self.feedback = dict(status="batch_executed",require_conclusion=True,
                                     last_tool=self.steps[-1]["tool"],already_executed=True)
                continue
            if not s._pending and not answer.get("continue"):
                steps = self.steps
                name = steps[-1]["tool"]
                if (answer.get("reuse") is True and s.station is None and self.turn==1
                        and not images and name in s._reusable
                        and not steps[-1].get("args") and not steps[-1].get("as")
                        and all(x["tool"] in ("create_skill","create_tool") for x in steps[:-1])):
                    s._routes[self.brief] = name
                return result
            self.feedback = "batch_executed"
