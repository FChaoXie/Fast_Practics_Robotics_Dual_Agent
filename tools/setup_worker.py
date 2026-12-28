"""Get the local Ubuntu worker launcher without sudo or an extra Python environment."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import tempfile
import urllib.request
import os

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/".agent_runtime"

def setup():
    launcher=BASE/"bwrap"
    BASE.mkdir(exist_ok=True,mode=0o700)
    if not launcher.exists() and not shutil.which("bwrap"):
        records=subprocess.check_output(["apt-cache","show","bubblewrap"],text=True)
        record=dict(line.split(": ",1) for line in records.split("\n\n")[0].splitlines() if ": " in line)
        rel=record["Filename"]
        if not rel.startswith("pool/main/b/bubblewrap/") or ".." in rel:
            raise RuntimeError("Unexpected distribution package")
        with tempfile.TemporaryDirectory(dir=BASE) as folder:
            temp=Path(folder)
            with urllib.request.urlopen("https://archive.ubuntu.com/ubuntu/"+rel,timeout=25) as r:
                body=r.read(2048*1024)
            if hashlib.sha256(body).hexdigest()!=record["SHA256"]:
                raise RuntimeError("Ubuntu package checksum mismatch")
            (temp/"bubblewrap.deb").write_bytes(body)
            subprocess.run(["dpkg-deb","-x",str(temp/"bubblewrap.deb"),str(temp/"usrfiles")],check=True)
            binary=temp/"usrfiles/usr/bin/bwrap"
            binary.chmod(0o700)
            os.replace(binary,launcher)
    exe=str(launcher) if launcher.is_file() else shutil.which("bwrap")
    subprocess.run([exe,"--version"],check=True)
    subprocess.run([exe,"--unshare-all","--die-with-parent","--new-session","--cap-drop","ALL",
                    "--ro-bind","/usr","/usr","--symlink","usr/lib","/lib","--symlink","usr/lib64","/lib64",
                    "--clearenv","/usr/bin/true"],check=True)
    print("Worker namespace self-test passed")

if __name__=="__main__":
    setup()
