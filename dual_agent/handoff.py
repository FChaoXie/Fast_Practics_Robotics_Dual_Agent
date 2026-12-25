"""Human handoff for all supervised tasks. Never execute text as a command."""
import select
import sys
import time
from uuid import uuid4

from .config import CONFIG
from .monitor.recorder import clean


class Cancelled(KeyboardInterrupt):
    """The operator explicitly ended this job."""


class HumanGate:
    def __init__(self,control=None,*,domain="session",job=None):
        self.domain = domain
        self.control = control
        self.job = job or domain+"-"+uuid4().hex[:12]
        self.questions = 0
        self.trace = None

    def publish(self,state,**fields):
        if self.control is not None:
            try:
                self.control.publish(self.job,state,domain=self.domain,questions=self.questions,**fields)
            except Exception as exc:
                print("任务状态写入失败",type(exc).__name__,file=sys.stderr)
                self.control = None

    def _terminal(self):
        if sys.stdin is None:
            return None
        try:
            if select.select([sys.stdin],[],[],0)[0]:
                return sys.stdin.readline().strip() or None
        except (OSError,ValueError,AttributeError,TypeError):
            return None

    def wait_for_mission(self,ready,locked):
        """One interface for legacy jobs, terminal suggestions and mailbox replies."""
        while True:
            reply = self.control.wait(self.job,lambda:True)
            if reply.get("advice"):
                if reply["advice"]=="/cancel":
                    raise Cancelled()
                return reply
            if ready():
                return {"advice":"","automatic":True}
            text = self._terminal()
            if text=="/cancel":
                raise Cancelled()
            if (text and not locked and len(text.encode())<=CONFIG.mission.max_advice_bytes
                    and clean(text)==text):
                return {"advice":"" if text=="/retry" else text}
            time.sleep(CONFIG.mission.poll_interval_s)

    def _read(self):
        # Poll both the local terminal and the existing 'dual_agent advise' mailbox.
        while True:
            text = self._terminal()
            if text:
                return text
            if self.control is None:
                time.sleep(CONFIG.mission.poll_interval_s)
                continue
            try:
                reply = self.control.wait(self.job,lambda:True)
                if reply.get("advice"):
                    return reply["advice"]
            except Exception as exc:
                print("读取建议失败",type(exc).__name__,file=sys.stderr)
                self.control = None
            time.sleep(CONFIG.mission.poll_interval_s)

    def __call__(self,info):
        info = clean(info)
        locked = info.get("locked",False)
        budget = info.get("needs_extension",False)
        ask = not locked and self.questions < CONFIG.mission.max_questions
        if ask:
            self.questions += 1
        action = ("保护锁定，禁止继续运动。输入 /cancel 结束本次会话。"
                  if locked else
                  f"输入 /extend 追加 {info['max_requests']} 轮与 {info['max_calls']} 次工具额度，可在其后附建议。"
                  if budget else "输入建议，或修复后输入 /retry。")
        if not locked:
            action += " 输入 /cancel 取消。"
        message = f"任务暂停 · {info['reason']} · {action} 任务号 {self.job}"
        print(message,file=sys.stderr,flush=True)
        if info.get("completed"):
            print("近期已完成",", ".join(info["completed"]),file=sys.stderr)
        if info.get("failed_tool"):
            print("出错工具",info["failed_tool"],"已跳过",info["skipped_steps"],"步",file=sys.stderr)
        if "requests_left" in info:
            print("剩余规划轮数",info["requests_left"],"剩余工具次数",info["calls_left"],file=sys.stderr,flush=True)
        if self.trace:
            self.trace.emit("pause",message=message,job=self.job,**info)
        if ask:
            print("请提供继续任务所需的条件或操作建议。不要输入密钥。",file=sys.stderr,flush=True)
        while True:
            self.publish("PAUSED",message=message,**info)
            text = self._read()
            if text=="/cancel":
                raise Cancelled()
            extend = text.split(maxsplit=1)[:1]==["/extend"]
            if (not text or locked or (budget and not extend) or (extend and not budget)
                    or len(text.encode())>CONFIG.mission.max_advice_bytes or clean(text)!=text):
                print("未恢复，请检查输入。",action,file=sys.stderr,flush=True)
                continue
            advice = text[len("/extend"):].strip() if extend else "" if text=="/retry" else text
            self.publish("RUNNING")
            if self.trace:
                self.trace.emit("resume",message="已收到人工反馈，核对当前状态后继续",job=self.job)
            return dict(advice=advice,extend=extend)
