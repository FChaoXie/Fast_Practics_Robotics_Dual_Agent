"""One private simulator per connection. Only whitelisted requests enter the child."""
from multiprocessing import get_context
from pathlib import Path
import os
import json
import time
from threading import RLock
import numpy as np


def serve(conn, options, realtime, stop):
    os.environ.setdefault('MUJOCO_GL','egl')
    engine = None
    try:
        recording = options.pop("recording")
        if recording:
            from .recording import RecordingEngine
            engine = RecordingEngine(recording, **options)
        else:
            from .backend import Engine
            engine = Engine(**options)
        engine.guard.stop = stop
        methods = {name:getattr(engine,name) for name in
                   ('state','capture','move_j','move_l','grip','advance')}
        methods.update(describe=engine.guard.describe,prepare=engine.guard.prepare,commit=engine.guard.commit)
        conn.send((True,None))
        mark = time.monotonic()
        while True:
            if realtime:
                # Keep simulating while the policy is thinking or consuming images.
                ready = conn.poll(.005)
                now = time.monotonic()
                steps = int((now-mark)/engine.dt)
                if steps:
                    for _ in range(steps):
                        engine._tick()
                    mark += steps*engine.dt
                if not ready:
                    continue
            op,args = json.loads(conn.recv_bytes(4096))
            if op == 'close':
                return
            try:
                start = engine.d.time
                value = methods[op](*args)
                if realtime:
                    mark += engine.d.time-start
                    time.sleep(max(0,mark-time.monotonic()))
                conn.send((True,value))
            except (KeyError, ValueError, TypeError, RuntimeError) as ex:
                conn.send((False,str(ex)))
    except EOFError:
        pass
    except Exception as ex:
        conn.send((False,repr(ex)))
    finally:
        if engine:
            engine.close()
        conn.close()


class Sim:
    def __init__(self, task="peg", *, rig=None, seed=42, jitter=.005, noise=True, realtime=False, clearance_mm=None,
                 recording=None):
        ctx = get_context('spawn')
        self._motion_trace = None
        self._lock = RLock()
        self._stop = ctx.Event()
        self._port, child = ctx.Pipe()
        opts = dict(task=task, rig=Path(rig) if rig else None, seed=seed, jitter=jitter, noise=noise,
                    clearance_mm=clearance_mm, recording=recording)
        self._worker = ctx.Process(target=serve,args=(child,opts,realtime,self._stop),daemon=True)
        self._worker.start()
        child.close()
        self._receive()

    def _receive(self):
        ok,value = self._port.recv()
        if not ok:
            raise RuntimeError(value)
        return value

    def watch_motion(self,trace):
        self._motion_trace = trace

    def _call(self, op,*args):
        with self._lock:
            return self._exchange(op,*args)

    def _exchange(self,op,*args):
        trace = self._motion_trace if op in ("move_j","move_l","grip") else None
        start = time.monotonic()
        if trace:
            trace.emit("moving",name=op,arm=args[0])
        try:
            self._port.send_bytes(json.dumps([op,args],allow_nan=False).encode())
            value = self._receive()
        except Exception as exc:
            if trace:
                trace.emit("motion",name=op,arm=args[0],error=str(exc))
            raise
        if trace:
            trace.emit("motion",name=op,arm=args[0],ms=round(1000*(time.monotonic()-start),2),
                       q=value.q.tolist(),width=value.width,stamp=value.stamp,
                       base_T_tcp=value.base_T_tcp.tolist())
        return value

    def stop_motion(self):
        """Latch a stop for guarded commands without waiting on the command pipe."""
        self._stop.set()

    def describe(self):
        return self._call("describe")

    def prepare(self,action,arm,target,speed,preview_only=True):
        return self._call("prepare",action,arm,target,speed,preview_only)

    def commit(self,ticket):
        return self._call("commit",ticket)

    def state(self, arm):
        return self._call('state',arm)

    def capture(self):
        return self._call('capture')

    def move_j(self, arm, q, speed=.4):
        return self._call('move_j',arm,np.asarray(q).tolist(),speed)

    def move_l(self, arm, base_T_tcp, speed=.03):
        return self._call('move_l',arm,np.asarray(base_T_tcp).tolist(),speed)

    def grip(self, arm, width):
        return self._call('grip',arm,width)

    def advance(self, seconds):
        self._call('advance',seconds)

    def close(self):
        if self._port.closed:
            return
        if self._worker.is_alive():
            try:
                self._port.send_bytes(b'["close",[]]')
            except BrokenPipeError:
                pass
        self._port.close()
        self._worker.join(5)
        if self._worker.is_alive():
            self._worker.terminate()
            self._worker.join()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()
