"""Same-user Unix socket for SAM3 + LingBot. No remote paths, pickle or TCP."""
import argparse
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
import uuid
import numpy as np
from .config import CONFIG
from .vision_tools import LocalModels, RGBD

UNIT="dualrobot-vision.service"
MAX_BYTES=192*1024*1024
MAX_PIXELS=4096*3072
MAX_HEADER=8192

class ServiceError(RuntimeError):
    @property
    def code(self):
        return {"ModuleNotFoundError":"dependency_missing","ImportError":"dependency_missing",
                "FileNotFoundError":"dependency_missing","OutOfMemoryError":"resource_pressure",
                "TypeError":"interface_or_type","AttributeError":"interface_or_type",
                "KeyError":"interface_or_type","invalid_masks":"invalid_result","RuntimeError":"python_error",
                "service_configuration_mismatch":"configuration_mismatch",
                "service_changed":"service_changed"}.get(str(self),"service_or_transport")

def endpoint():
    return Path(f"/run/user/{os.getuid()}/dualrobot-vision/models.sock")

def _read(conn,n):
    if n<0 or n>MAX_BYTES:
        raise ValueError("invalid_payload_size")
    buf=bytearray(n)
    view=memoryview(buf)
    while view:
        m=conn.recv_into(view)
        if not m:
            raise ServiceError("incomplete_response")
        view=view[m:]
    return buf

def _send(conn,meta,body=b""):
    if len(body)>MAX_BYTES:
        raise ValueError("payload_too_large")
    data=json.dumps(dict(meta,size=len(body)),allow_nan=False).encode()
    if len(data)>MAX_HEADER:
        raise ValueError("metadata_too_large")
    conn.sendall(struct.pack("!I",len(data))+data)
    if body:
        conn.sendall(body)

def _header(conn):
    length,=struct.unpack("!I",_read(conn,4))
    if not 0<length<=MAX_HEADER:
        raise ValueError("invalid_header_length")
    meta=json.loads(_read(conn,length))
    if not isinstance(meta,dict) or type(meta.get("size")) is not int:
        raise ValueError("invalid_header")
    if not 0<=meta["size"]<=MAX_BYTES:
        raise ValueError("invalid_size")
    return meta

def rpc(path,meta,body=b"",timeout=CONFIG.service.rpc_timeout_s):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(str(path))
        _send(conn,meta,body)
        reply=_header(conn)
        if not reply.get("ok"):
            raise ServiceError(reply.get("error","invalid_result"))
        return reply,_read(conn,reply["size"])

def systemctl(*args):
    return subprocess.run(["systemctl","--user",*args,UNIT],timeout=20,
                          check=True,capture_output=True,text=True)

def wait_ready(path,timeout=CONFIG.service.ready_timeout_s):
    deadline=time.monotonic()+timeout
    while True:
        try:
            return rpc(path,{"op":"status"},timeout=CONFIG.service.status_timeout_s)[0]
        except (FileNotFoundError,ConnectionRefusedError):
            if time.monotonic()>=deadline:
                raise ServiceError("warmup_timeout")
            if systemctl("show","-p","ActiveState","--value").stdout.strip() in ("failed","inactive"):
                raise ServiceError("service_not_running: journalctl --user -u "+UNIT)
            time.sleep(1)

class ServiceModels:
    """LocalModels-compatible client. Only connect on an actual inference request."""
    def __init__(self,model_root=None,device="auto",*,path=None,autostart=True):
        base=LocalModels(model_root,device)
        self.home,self.device=base.home,base.device
        self.path=Path(path) if path else endpoint()
        self.autostart=autostart
        self.instance=None
        self.pid=None
        self.last_cold_start=False

    def current_instance(self):
        return rpc(self.path,{"op":"status"},timeout=CONFIG.service.status_timeout_s)[0]["instance"]

    def _call(self,meta,body):
        self.last_cold_start=False
        if self.instance is None:
            try:
                try:
                    info=rpc(self.path,{"op":"status"})[0]
                except (FileNotFoundError,ConnectionRefusedError):
                    if not self.autostart:
                        raise ServiceError("service_not_running")
                    self.last_cold_start=True
                    systemctl("start","--no-block")
                    info=wait_ready(self.path)
            except (OSError,subprocess.SubprocessError) as exc:
                raise ServiceError("cannot_connect_to_vision_service") from exc
            # Older workers used a fixed 0.5 mask cutoff. Do not silently use stale settings.
            if (str(self.home)!=info["home"] or self.device not in ("auto",info["device"])
                    or info.get("mask_threshold", 0.5) != CONFIG.vision.segment.mask_threshold):
                raise ServiceError("service_configuration_mismatch")
            self.instance,self.pid,self.device=info["instance"],info["pid"],info["device"]
        try:
            result,data=rpc(self.path,{**meta,"instance":self.instance},body)
        except ServiceError:
            # Re-check service identity/configuration on the next read.
            self.instance=None
            raise
        except OSError as exc:
            self.instance=None
            raise ServiceError("service_unavailable_no_local_fallback") from exc
        if result.get("instance")!=self.instance:
            self.instance=None
            raise ServiceError("service_changed")
        return result,data

    def segment(self,rgb,label,threshold=CONFIG.vision.segment.threshold):
        RGBD(rgb,None,None).check(False)
        h,w=rgb.shape[:2]
        if h*w>MAX_PIXELS:
            raise ValueError("input_too_large")
        res,raw=self._call(dict(op="sam3",h=h,w=w,label=label,threshold=threshold),rgb.tobytes())
        n=res["count"]
        if len(raw)!=4*n+(h*w*n+7)//8:
            raise ServiceError("invalid_masks")
        scores=np.frombuffer(raw,dtype="<f4",count=n).copy()
        bits=np.frombuffer(raw,dtype="u1",offset=4*n)
        masks=np.unpackbits(bits,count=n*h*w).view(bool).reshape(n,h,w)
        return masks,scores

    def refine(self,frame):
        frame.check(True)
        h,w=frame.depth_m.shape
        if h*w>MAX_PIXELS:
            raise ValueError("input_too_large")
        body=frame.rgb.tobytes()+frame.depth_m.astype("<f4",copy=False).tobytes()
        _,data=self._call(dict(op="lingbot",h=h,w=w,K=frame.K.tolist()),body)
        return np.frombuffer(data,dtype="<f4").reshape(h,w)

class Worker:
    def __init__(self,models):
        self.models=models
        self.instance=uuid.uuid4().hex
        self.counts={"sam3":0,"lingbot":0}
        self.start=time.monotonic()
        self.warm_ms={}
        self.loads={"sam3":0,"lingbot":0}

    def warm(self,frame):
        for name,fn in (("sam3",lambda:self.models.segment(frame.rgb,"floor",.35)),
                        ("lingbot",lambda:self.models.refine(frame))):
            print("Loading",name,flush=True)
            t=time.monotonic()
            fn()
            self.loads[name]+=1
            self.warm_ms[name]=round(1000*(time.monotonic()-t),1)
            print("Ready",name,self.warm_ms[name],"ms",flush=True)

    def status(self):
        return dict(pid=os.getpid(),instance=self.instance,device=self.models.device,
                    home=str(self.models.home),calls=self.counts,loads=self.loads,warm_ms=self.warm_ms,
                    mask_threshold=CONFIG.vision.segment.mask_threshold,
                    uptime_s=round(time.monotonic()-self.start,2))

    def dispatch(self,conn):
        meta=_header(conn)
        op=meta["op"]
        if op=="status":
            _send(conn,dict(ok=True,**self.status()))
            return
        if op not in self.counts or meta.get("instance")!=self.instance:
            raise ValueError("bad_operation_or_expired_session")
        h,w=meta["h"],meta["w"]
        if (type(h)!=int or type(w)!=int or not 2<=min(h,w) or max(h,w)>8192
                or h*w>MAX_PIXELS or meta["size"]!=h*w*(3 if op=="sam3" else 7)):
            raise ValueError("invalid_dimensions")
        raw=_read(conn,meta["size"])
        rgb=np.frombuffer(raw,dtype="u1",count=h*w*3).reshape(h,w,3)
        extra={}
        if op=="sam3":
            masks,scores=self.models.segment(rgb,meta["label"],meta["threshold"])
            if masks.size>MAX_BYTES:
                raise ValueError("too_many_instances")
            extra["count"]=len(scores)
            result=scores.astype("<f4",copy=False).tobytes()+np.packbits(masks).tobytes()
        else:
            depth=np.frombuffer(raw,dtype="<f4",offset=h*w*3).reshape(h,w)
            K=np.asarray(meta["K"],dtype=np.float32)
            result=self.models.refine(RGBD(rgb,depth,K)).astype("<f4",copy=False).tobytes()
        self.counts[op]+=1
        _send(conn,dict(ok=True,instance=self.instance,**extra),result)

def serve():
    import fcntl
    path=endpoint()
    path.parent.mkdir(mode=0o700,exist_ok=True)
    if path.parent.stat().st_uid!=os.getuid() or path.parent.stat().st_mode&0o077:
        raise ServiceError("invalid_runtime_directory")
    with (path.parent/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.is_socket():
            path.unlink()
        worker=Worker(LocalModels(device="cuda"))
        worker.warm(RGBD.sample(0))
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
            listener.bind(str(path))
            path.chmod(0o600)
            listener.listen(8)
            print("READY",worker.status(),flush=True)
            while True:
                conn,_=listener.accept()
                with conn:
                    conn.settimeout(45)
                    _,uid,_=struct.unpack("3i",conn.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                    if uid!=os.getuid():
                        continue
                    try:
                        worker.dispatch(conn)
                    except Exception as exc:
                        print("Request failed:",type(exc).__name__,str(exc)[:180],flush=True)
                        try:
                            _send(conn,dict(ok=False,error=type(exc).__name__))
                        except OSError:
                            pass

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["serve","start","restart","stop","status"])
    a=parser.parse_args().action
    if a=="serve":
        serve()
        return
    try:
        if a=="stop":
            systemctl("stop")
            return
        if a=="status":
            print(json.dumps(rpc(endpoint(),{"op":"status"},timeout=CONFIG.service.status_timeout_s)[0],indent=2))
        else:
            systemctl(a,"--no-block")
            print(json.dumps(wait_ready(endpoint()),indent=2))
    except (OSError,ServiceError,subprocess.SubprocessError) as exc:
        print(f"{exc}. Check systemctl --user status {UNIT}",file=sys.stderr)
        sys.exit(1)

if __name__=="__main__":
    main()
