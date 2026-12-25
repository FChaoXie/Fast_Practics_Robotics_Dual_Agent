"""Prepare binary dependencies locally and execute a numeric tool in a separate Linux namespace."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

from .toolmaking import ToolError,scalar

ROOT=Path(__file__).resolve().parents[1]
PKG_ROOT=Path(sys.prefix)/"share"/"dualrobot-tools"
REQ=re.compile(r"([a-zA-Z0-9][a-zA-Z0-9_.-]{0,62})(?:==([0-9][a-zA-Z0-9_.]{0,31}))?")
ENV={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8","PIP_CONFIG_FILE":"/dev/null",
     "PYTHONNOUSERSITE":"1","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}

def requirements(values):
    if not isinstance(values,list) or len(values)>8:
        raise ToolError("expected_package_list")
    for value in values:
        if not isinstance(value,str) or not REQ.fullmatch(value):
            raise ToolError("expected_pypi_name_or_pin")
    return tuple(sorted(set(values)))

def pip(work,*args):
    cmd=[sys.executable,"-I","-m","pip","--isolated","--disable-pip-version-check","--no-input",
         "--no-cache-dir","--timeout","15","--retries","1",*args]
    try:
        r=subprocess.run(cmd,env={**ENV,"HOME":str(work)},cwd=work,stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise ToolError("pip_timeout") from exc
    if r.returncode:
        raise ToolError("pip_"+args[0]+"_failed")

def prepare_packages(packages):
    import fcntl
    requested=requirements(list(packages))
    missing=[]
    for entry in requested:
        name,pin=REQ.fullmatch(entry).groups()
        try:
            version=importlib.metadata.version(name)
            if pin and version!=pin:
                raise ToolError("existing_package_version_conflict_"+name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(entry)
    if not missing:
        return None
    key=hashlib.sha256(json.dumps([sys.version,missing]).encode()).hexdigest()
    PKG_ROOT.mkdir(mode=0o700,parents=True,exist_ok=True)
    dest=PKG_ROOT/key
    with (PKG_ROOT/(key+".lock")).open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (dest/"lock.txt").is_file():
            return dest/"site"
        with tempfile.TemporaryDirectory(dir=PKG_ROOT) as tmp:
            w=Path(tmp)
            idx=["--index-url","https://pypi.org/simple","--only-binary=:all:"]
            pip(w,"install","--dry-run","--report","report.json",*idx,*missing)
            records=json.loads((w/"report.json").read_text())["install"]
            if not 1<=len(records)<=24:
                raise ToolError("wheel_count")
            pins=[]
            for item in records:
                info=item["download_info"]
                u=urlsplit(info["url"])
                if u.scheme!="https" or u.hostname!="files.pythonhosted.org" or not u.path.endswith(".whl"):
                    raise ToolError("expected_pypi_wheel")
                digest=info["archive_info"]["hashes"]["sha256"]
                name=item["metadata"]["name"]
                version=item["metadata"]["version"]
                pin=name+"=="+version
                if not REQ.fullmatch(pin) or not re.fullmatch("[a-f0-9]{64}",digest):
                    raise ToolError("invalid_wheel_metadata")
                try:
                    if importlib.metadata.version(name)!=version:
                        raise ToolError("dependency_version_conflict_"+name)
                except importlib.metadata.PackageNotFoundError:
                    pass
                pins.append(pin+" --hash=sha256:"+digest)
            (w/"lock.txt").write_text("\n".join(pins)+"\n")
            pip(w,"install","--target",str(w/"site"),"--no-compile","--no-deps",
                "--require-hashes",*idx,"-r","lock.txt")
            w.rename(dest)
    return dest/"site"

def launcher():
    exe=ROOT/".agent_runtime"/"bwrap"
    if not exe.is_file():
        exe=shutil.which("bwrap")
    if sys.platform!="linux" or not exe:
        raise ToolError("isolated_worker_unavailable")
    return str(exe)

def run_python(code,packages,names,values,arrays,*,array_output=False):
    import numpy as np
    exe=launcher()
    if any(not isinstance(x,np.ndarray) or x.dtype.kind not in "buif" for x in arrays.values()):
        raise ToolError("invalid_array")
    if sum(a.nbytes for a in arrays.values())>512*1024**2:
        raise ToolError("array_budget")
    try:
        deps=prepare_packages(packages)
    except (OSError,KeyError,TypeError,ValueError) as exc:
        if isinstance(exc,ToolError):
            raise
        raise ToolError("package_setup_failed") from exc
    # Prefer RAM-backed IPC; no persistent image or point cloud is created.
    space = sum(a.nbytes for a in arrays.values()) + 36*1024**2
    shm = "/dev/shm" if array_output and Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free>space else None
    with tempfile.TemporaryDirectory(dir=shm) as tmp, tempfile.TemporaryFile(dir=shm) as reply:
        data=Path(tmp)
        np.savez(data/"data.npz",**arrays)
        (data/"request.json").write_text(json.dumps(dict(code=code,values=values),allow_nan=False))
        cmd=[exe,"--unshare-all","--die-with-parent","--new-session","--cap-drop","ALL",
             "--clearenv","--setenv","LANG","C.UTF-8","--setenv","HOME","/tmp",
             "--setenv","OPENBLAS_NUM_THREADS","1","--setenv","OMP_NUM_THREADS","1",
             "--setenv","MKL_NUM_THREADS","1","--ro-bind","/usr/lib/x86_64-linux-gnu","/lib/x86_64-linux-gnu",
             "--ro-bind","/lib64/ld-linux-x86-64.so.2","/lib64/ld-linux-x86-64.so.2",
             "--ro-bind",sys.executable,"/opt/python/bin/python",
             "--ro-bind",sys.prefix+"/lib","/opt/python/lib",
             "--ro-bind",str(Path(__file__).with_name("worker_main.py")),"/worker.py",
             "--ro-bind",tmp,"/input","--dev","/dev","--size","33554432","--tmpfs","/tmp"]
        if deps:
            cmd.extend(["--ro-bind",str(deps),"/packages"])
        cmd.extend(["--chdir","/tmp","--remount-ro","/","/opt/python/bin/python","-I","-S","-B","/worker.py"])
        if array_output:
            cmd.append("--arrays")
        p=subprocess.Popen(cmd,cwd=tmp,env=ENV,close_fds=True,stdin=subprocess.DEVNULL,
                           stdout=reply,stderr=subprocess.DEVNULL,start_new_session=True)
        try:
            p.wait(timeout=22)
        except subprocess.TimeoutExpired as exc:
            p.kill()
            p.wait()
            raise ToolError("worker_timeout") from exc
        reply.seek(0)
        raw=reply.readline(16385) if array_output else reply.read(16385)
        if p.returncode or not raw or len(raw)>16384:
            raise ToolError("isolated_worker_failed_"+str(p.returncode))
        try:
            response=json.loads(raw)
            if not isinstance(response,dict):
                raise ToolError("invalid_worker_output")
            if "error" in response:
                reason=str(response["error"])+"_"+str(response.get("line"))+"_"+str(response.get("module",""))
                failure=ToolError("worker_"+re.sub("[^A-Za-z0-9_.]","",reason)[:96])
                line=response.get("line")
                if type(line) is int and 0<line<=len(code.splitlines()):
                    failure.line=line
                field=response.get("field")
                if isinstance(field,str) and (field in values or field in arrays or field in names):
                    failure.field=field
                raise failure
            row=response.get("result")
            if array_output:
                from .artifacts import read_packet
                return read_packet(reply, row, response.get("arrays"), names)
            if not isinstance(row,dict) or set(row)!=set(names):
                raise ToolError("worker_output_mismatch")
            return {key:scalar(value) for key,value in row.items()}
        except (ValueError,OverflowError,RecursionError) as exc:
            if isinstance(exc,ToolError):
                raise
            raise ToolError("invalid_worker_json") from exc
