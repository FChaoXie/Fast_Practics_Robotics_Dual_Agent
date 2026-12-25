"""Observe existing execution paths without owning robot or model operations."""
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from uuid import uuid4

from ..config import CONFIG

current = ContextVar("episode", default=None)
_SECRET = re.compile(r"sk-[\w-]{10,}|Bearer\s+\S+|(?:api[_-]?key|token|password|authorization)['\"]?\s*[:=]\s*['\"]?[^\s,'\"}]+", re.I)
_HIDDEN = re.compile(r"^(?:api[_-]?key|authorization|token|password|secret|reasoning|thinking|analysis|messages|system_prompt|prompt|chain_of_thought)$", re.I)
CAMERAS = ("main","left_wrist","right_wrist")


def clean(value, depth=0):
    if depth>7:
        return "…"
    if isinstance(value,dict):
        return {str(k)[:80]:clean(v,depth+1) for k,v in list(value.items())[:48]
                if not _HIDDEN.match(str(k))}
    if isinstance(value,(list,tuple)):
        return [clean(v,depth+1) for v in value[:40]]
    if value is None or isinstance(value,(bool,int,float)):
        return value
    if isinstance(value,str):
        return "[image]" if value.startswith("data:image") else _SECRET.sub("[redacted]", value[:8192])
    return "<"+type(value).__name__+">"


def child_env():
    return {k:os.environ[k] for k in ("PATH","LANG","HOME","LD_LIBRARY_PATH") if k in os.environ}


def start_viewer(root):
    from .server import ensure
    return ensure(root,CONFIG.monitor.port,CONFIG.monitor.refresh_ms,child_env())


class Trace:
    def __init__(self, root, title):
        cfg = CONFIG.monitor
        parent = Path(root).resolve()/"episodes"
        self.path = parent/(datetime.now().strftime("%Y%m%d-%H%M%S-%f-")+uuid4().hex[:8])
        (self.path/"frames").mkdir(parents=True)
        self.url = None
        if cfg.serve:
            try:
                self.url = start_viewer(parent)
                print("DualAgent Monitor  "+self.url,file=sys.stderr,flush=True)
            except Exception as exc:
                print("监控页面未启动，保留本地记录",type(exc).__name__,file=sys.stderr)
        self.bus = queue.Queue(maxsize=4096)
        self.slots = threading.BoundedSemaphore(cfg.pending_groups)
        self.worker = subprocess.Popen([sys.executable,"-I","-u",str(Path(__file__).with_name("writer.py")),
            str(self.path),str(cfg.preview_width),str(cfg.jpeg_quality)],stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,env=child_env(),bufsize=256*1024)
        self.failed = self.closed = False
        self.skipped = self.turn = self.requests = self.seq = self.batch = 0
        self.stack = []
        self.t0 = time.monotonic()
        self.sender = threading.Thread(target=self._send,daemon=True,name="monitor-feed")
        self.sender.start()
        atexit.register(self.close)
        self.emit("start",title=title,started=datetime.now().isoformat(timespec="seconds"),pid=os.getpid())

    def _send(self):
        try:
            with self.worker.stdin as out:
                while True:
                    item = self.bus.get()
                    if item is None:
                        break
                    row,buffers = item
                    out.write(row)
                    for data in buffers:
                        out.write(data)
                    out.flush()
                    if buffers:
                        self.slots.release()
                    # Release any large sensor buffers before waiting for the next event.
                    item = buffers = data = None
        except Exception as exc:
            self.failed = True
            print("监控记录中断",type(exc).__name__,file=sys.stderr)

    def emit(self,kind,*,pixels=None,**fields):
        if self.failed or self.closed:
            return None
        held = False
        try:
            self.seq += 1
            event = dict(id=self.seq,kind=kind,turn=self.turn,batch=self.batch,
                         t=round(time.monotonic()-self.t0,5),**clean(fields))
            if self.stack:
                event["parent"] = self.stack[-1]
            buffers = []
            if pixels:
                held = self.slots.acquire(blocking=False)
                if held:
                    event["_buffers"] = {}
                    for cam,im in pixels.items():
                        h,w,c = im.shape
                        if cam not in CAMERAS or c!=3 or str(im.dtype)!="uint8":
                            raise ValueError("invalid preview")
                        # Keep a reference to immutable captures, copy only reusable sensor buffers.
                        buf = memoryview(im)
                        buffers.append(buf.cast("B") if buf.readonly and buf.c_contiguous else im.tobytes())
                        event["_buffers"][cam] = [w,h]
                else:
                    event["warning"] = "预览队列已满，本组仅保留采集记录"
            if self.skipped:
                event["skipped"] = self.skipped
            line = json.dumps(event,ensure_ascii=False,allow_nan=False).encode()+b"\n"
            self.bus.put_nowait((line,buffers))
            self.skipped = 0
            return self.seq
        except Exception:
            if held:
                self.slots.release()
            self.skipped += 1
            return None

    def snapshot(self,frames,label="",refs=None,stored=None):
        try:
            views,pixels = {},{}
            for cam in CAMERAS:
                if cam not in frames:
                    continue
                f = frames[cam]
                views[cam] = dict(stamp=float(f.stamp),shape=list(f.rgb.shape[:2]),
                                  frame=(refs or {}).get(cam))
                pixels[cam] = (stored or {}).get(cam,f.rgb)
            if views:
                self.emit("snapshot",views=views,label=label,pixels=pixels)
        except Exception:
            self.emit("warning",warning="未能生成预览")

    def single(self,rgb,label,ref=None):
        try:
            self.emit("image" if ref else "snapshot",label=label,ref=ref,
                      views={"main":{"shape":list(rgb.shape[:2])}},pixels={"main":rgb})
        except Exception:
            self.emit("warning",warning="图像预览不可用")

    def close(self,status="ended"):
        if self.closed:
            return
        atexit.unregister(self.close)
        self.emit("end",status=status)
        self.closed = True
        try:
            if not self.failed:
                self.bus.put(None,timeout=1)
            self.sender.join(timeout=4)
            self.worker.wait(timeout=4)
            if self.failed or self.worker.returncode or self.skipped:
                print("监控记录不完整",self.path,file=sys.stderr)
        except (queue.Full,subprocess.TimeoutExpired,OSError):
            self.worker.kill()
            self.worker.wait()
            print("监控写入未完成",self.path,file=sys.stderr)


def open_trace(root,title,enabled=None):
    if not (CONFIG.monitor.enabled if enabled is None else enabled):
        return None
    try:
        return Trace(root,title)
    except Exception as exc:
        print("监控不可用",type(exc).__name__,file=sys.stderr)
        return None


@contextmanager
def scoped(trace,title):
    if trace is None:
        yield
        return
    token = current.set(trace)
    trace.batch += 1
    trace.emit("task",title=title)
    try:
        yield
    except KeyboardInterrupt:
        trace.emit("cancel",message="操作员已取消任务")
        raise
    except BaseException as exc:
        trace.emit("error",error=str(exc) or type(exc).__name__)
        raise
    else:
        trace.emit("done")
    finally:
        trace.turn = 0
        current.reset(token)


@contextmanager
def episode(root,title,enabled=None,frame=None):
    trace = open_trace(root,title,enabled)
    try:
        with scoped(trace,title):
            if trace and frame is not None:
                trace.single(frame.rgb,"输入图像")
            yield trace
    finally:
        if trace:
            trace.close("cancelled" if isinstance(sys.exc_info()[1],KeyboardInterrupt) else "failed" if sys.exc_info()[0] else "ended")


def monitored_request(fn):
    @wraps(fn)
    def request(self,payload,**kw):
        trace = current.get()
        if not trace:
            return fn(self,payload,**kw)
        trace.requests += 1
        trace.turn = trace.requests
        trace.emit("request",mode=payload.get("mode","plan"),model=getattr(self.provider,"model",None)
                   or type(self.provider).__name__,images=payload.get("images",[]),
                   feedback=payload.get("feedback"),goal=payload.get("brief") or payload.get("need"))
        start = time.perf_counter()
        try:
            response,size = fn(self,payload,**kw)
        except BaseException as exc:
            trace.emit("reply",error=str(exc) or type(exc).__name__,ms=elapsed(start))
            raise
        trace.emit("reply",result=response,ms=elapsed(start),request_bytes=size,
                   estimate=self.rounds.expected_rounds)
        return response,size
    return request


def elapsed(start):
    return round(1000*(time.perf_counter()-start),3)


def traced_call(fn):
    @wraps(fn)
    def call(self,name,args,scope):
        trace = current.get()
        if not trace:
            return fn(self,name,args,scope)
        item = self.registry.entries.get(name) if isinstance(name,str) else None
        ref = trace.emit("call",name=name,args=args,category=item.kind if item else "unknown")
        trace.stack.append(ref)
        start = time.perf_counter()
        before = self.sensors.hits
        try:
            result = fn(self,name,args,scope)
        except BaseException as exc:
            trace.emit("return",error=str(exc) or type(exc).__name__,ms=elapsed(start))
            raise
        else:
            trace.emit("return",result=result,ms=elapsed(start),hits=self.sensors.hits-before)
            if name in ("render_overlay","inspect_image"):
                try:
                    image = result if name=="render_overlay" else result["id"]
                    trace.single(self.artifacts.items[image][1],name,image)
                except Exception:
                    trace.emit("warning",warning="图像引用不可用")
            return result
        finally:
            trace.stack.pop()
    return call
