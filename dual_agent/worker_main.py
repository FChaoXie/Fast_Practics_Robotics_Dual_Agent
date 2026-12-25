"""Standalone entry point mounted in the disposable Linux worker only."""
import ctypes
import errno
import json
import math
import os
import resource
import sys
import traceback


def restrict():
    for key,limit in ((resource.RLIMIT_CORE,0),(resource.RLIMIT_CPU,14),
                      (resource.RLIMIT_AS,3*1024**3),(resource.RLIMIT_NOFILE,64),
                      (resource.RLIMIT_FSIZE,34*1024**2 if "--arrays" in sys.argv else 128*1024)):
        resource.setrlimit(key,(limit,limit))
    lib=ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    lib.seccomp_load.argtypes=[ctypes.c_void_p]
    ctx=lib.seccomp_init(0x7fff0000)
    if not ctx:
        raise RuntimeError("seccomp_init")
    for name in ("socket","socketpair","connect","execve","execveat","fork","vfork","clone","clone3",
                 "mount","umount2","unshare","setns","ptrace","bpf","keyctl","perf_event_open",
                 "process_vm_readv","process_vm_writev","io_uring_setup"):
        nr=lib.seccomp_syscall_resolve_name(name.encode())
        if nr>=0 and lib.seccomp_rule_add(ctx,0x50000|errno.EPERM,nr,0):
            raise RuntimeError("seccomp_rule")
    if lib.seccomp_load(ctx):
        raise RuntimeError("seccomp_load")


class InvalidScalar(TypeError):
    pass


def main():
    restrict()
    sys.path.extend(["/packages","/opt/python/lib/python%d.%d/site-packages"%sys.version_info[:2]])
    import numpy as np
    with open("/input/request.json",encoding="utf8") as f:
        request=json.load(f)
    with np.load("/input/data.npz",allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    namespace={"__name__":"generated_tool","np":np,"math":math}
    exec(compile(request["code"],"generated_tool.py","exec"),namespace)
    result=namespace["compute"](request["values"],arrays)
    if not isinstance(result,dict):
        raise TypeError("result")
    if "--arrays" in sys.argv:
        scalars, meta, blocks = {}, {}, []
        for k,v in result.items():
            if isinstance(v,np.ndarray) and v.ndim:
                if v.dtype.kind not in "buif" or v.ndim>3 or not v.size:
                    raise TypeError("array")
                meta[k] = [v.dtype.str, list(v.shape)]
                if v.nbytes + sum(map(len,blocks)) > 32*1024**2:
                    raise ValueError("output too large")
                blocks.append(v.tobytes())
            else:
                if isinstance(v,(dict,list,tuple)):
                    raise InvalidScalar(k)
                scalars[k] = float(v)
        head = json.dumps(dict(result=scalars,arrays=meta),allow_nan=False).encode()
        return head+b"\n"+b"".join(blocks)
    return {k:float(v) for k,v in result.items()}


if __name__=="__main__":
    # Return one bounded JSON reply. Debug prints stay inside the worker.
    output=os.dup(1)
    os.dup2(2,1)
    try:
        value=main()
        payload=value if isinstance(value,bytes) else json.dumps({"result":value},allow_nan=False).encode()
    except BaseException as exc:
        frames=[f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename=="generated_tool.py"]
        info={"error":type(exc).__name__,"line":frames[-1] if frames else 0}
        if isinstance(exc,(KeyError,InvalidScalar)) and exc.args and type(exc.args[0]) is str:
            info["field"]=exc.args[0][:40]
        if isinstance(exc,ImportError):
            info["module"]=exc.name
        payload=json.dumps(info).encode()
    with os.fdopen(output,"wb") as stream:
        stream.write(payload)
