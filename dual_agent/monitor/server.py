"""Small read-only loopback server. No robot, model, or task imports."""
import argparse
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import select
import subprocess
import sys
import time
from urllib.parse import urlsplit,parse_qs

PROJECT = Path(__file__).resolve().parents[2]
WEB = PROJECT/"web"/"dual_monitor"
RUN = re.compile(r"\d{8}-\d{6}-\d{6}-[0-9a-f]{8}")
FRAME = re.compile(r"\d+-(?:left_wrist|right_wrist|main)\.jpg")
STATIC = {"/":"text/html","/app.js":"text/javascript","/style.css":"text/css"}


def identity(root):
    return "dual-monitor-v1-"+hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:20]


def runs(root):
    if not root.is_dir():
        return []
    return sorted((p.name for p in root.iterdir() if RUN.fullmatch(p.name)
                   and not p.is_symlink() and p.is_dir()),reverse=True)


def state(root,run="",offset=0):
    names = runs(root)
    if not names:
        return dict(runs=[],events=[],run="",offset=0)
    run = run or names[0]
    if run not in names:
        raise FileNotFoundError
    path = root/run/"events.jsonl"
    if path.is_symlink():
        raise FileNotFoundError
    events = []
    more = reset = False
    if path.is_file():
        size = path.stat().st_size
        if not 0 <= offset <= size:
            offset,reset = 0,True
        with path.open("rb") as f:
            f.seek(offset)
            for _ in range(256):
                line = f.readline(2**20)
                if not line.endswith(b"\n"):
                    break
                offset = f.tell()
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
            else:
                more = offset<size
    result = dict(runs=names,run=run,offset=offset,events=events,more=more,reset=reset)
    # The read-only hardware watcher atomically replaces this bounded sample.
    live = root/run/"live.json"
    if live.is_file() and not live.is_symlink():
        try:
            with live.open("rb") as f:
                data = json.loads(f.read(65536))
            if not isinstance(data,dict) or not 0 <= time.time()-live.stat().st_mtime < 6:
                raise ValueError
            result["live"] = data
        except (OSError,ValueError):
            result["live"] = dict(error="现场反馈已中断，请检查只读采集进程")
    return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send(self,data,mime="application/json",status=200):
        if not isinstance(data,bytes):
            data = json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",mime if mime=="image/jpeg" else mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","private, max-age=3600" if mime=="image/jpeg" else "no-store")
        self.send_header("Content-Security-Policy","default-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.send_header("Cross-Origin-Resource-Policy","same-origin")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            if self.headers.get("Host","").split(":")[0] not in ("127.0.0.1","localhost"):
                return self.send({},status=403)
            url = urlsplit(self.path)
            q = parse_qs(url.query)
            root = self.server.root
            run = q.get("run",[""])[0]
            if url.path in STATIC:
                p = WEB/(url.path[1:] or "index.html")
                return self.send(p.read_bytes(),STATIC[url.path])
            if url.path=="/api/health":
                return self.send(dict(service=identity(root)))
            if url.path=="/api/state":
                body = state(root,run,int(q.get("offset",[0])[0]))
                return self.send(dict(body,refresh=self.server.interval))
            if url.path=="/api/frame":
                name = q.get("name",[""])[0]
                if not RUN.fullmatch(run) or not FRAME.fullmatch(name):
                    raise ValueError
                folder = root/run/"frames"
                p = folder/name
                if not any(x.is_symlink() for x in (root/run,folder,p)):
                    return self.send(p.read_bytes(),"image/jpeg")
            raise FileNotFoundError
        except (BrokenPipeError,ConnectionResetError):
            pass
        except ValueError:
            self.send({},status=400)
        except OSError:
            self.send({},status=404)


def bind(root,port,interval):
    srv = ThreadingHTTPServer(("127.0.0.1",port),Handler)
    srv.root = Path(root).resolve()
    srv.interval = max(200,interval)
    return srv


def matching(root,port):
    c = HTTPConnection("127.0.0.1",port,timeout=.3)
    try:
        c.request("GET","/api/health")
        return json.loads(c.getresponse().read(512)).get("service")==identity(root)
    except Exception:
        return False
    finally:
        c.close()


def ensure(root,port,interval,env):
    if matching(root,port):
        return f"http://127.0.0.1:{port}/"
    proc = subprocess.Popen([sys.executable,"-I",__file__,"--runs",str(root.parent),"--port",
                             str(port),"--refresh",str(interval)],env=env,start_new_session=True,
                            stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    with proc.stdout as pipe:
        if select.select([pipe],[],[],4)[0]:
            line = pipe.readline(128).decode().strip()
            if re.fullmatch(r"http://127\.0\.0\.1:\d+/",line):
                return line
    proc.terminate()
    proc.wait()
    raise RuntimeError("monitor unavailable")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=PROJECT/"runs")
    p.add_argument("--port",type=int,default=8878)
    p.add_argument("--refresh",type=int,default=500)
    args = p.parse_args()
    root = args.runs.resolve()/"episodes"
    for port in range(args.port,min(args.port+8,65536)):
        try:
            srv = bind(root,port,args.refresh)
        except OSError:
            if matching(root,port):
                print(f"http://127.0.0.1:{port}/",flush=True)
                return
            continue
        with srv:
            print(f"http://127.0.0.1:{srv.server_port}/",flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    p.error("no available port")


if __name__=="__main__":
    main()
