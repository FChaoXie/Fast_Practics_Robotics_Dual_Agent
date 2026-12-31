"""Run an offline SAM3 and LingBot-Depth process for multiple CLI tasks."""
import argparse
import errno
import json
import os
from pathlib import Path
import signal
import socketserver
import sys
import time

from harness.cell import ROOT
from harness.learned_vision import _model_root, predict_local
from harness.vision_service import InferenceHandler, address, request


def _stop_shared(pid):
    """Stop the verified socket peer, including servers started before --stop existed."""
    if type(pid) is not int or pid <= 1 or pid == os.getpid():
        raise PermissionError("Invalid shared vision server PID")
    proc = Path("/proc") / str(pid)
    fd = None
    try:
        if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            fd = os.pidfd_open(pid)
        command = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        if command[-2:] != [b"-m", b"tools.vision_server"] or not (proc / "cwd").samefile(ROOT):
            raise PermissionError(f"PID {pid} is not this project's shared vision server")
        if fd is None:  # Some Conda Python builds omit os.pidfd_open.
            os.kill(pid, signal.SIGTERM)
        else:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while (proc / "cmdline").read_bytes():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Shared vision server {pid} has not exited yet")
            time.sleep(.05)
    except (FileNotFoundError, ProcessLookupError):
        if proc.exists():
            raise
    finally:
        if fd is not None:
            os.close(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Keep SAM3 and LingBot-Depth loaded locally for reuse across tasks.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true", help="Check this project's shared service without loading models")
    action.add_argument("--stop", action="store_true", help="Stop only this project's manually started shared service")
    args = parser.parse_args(argv)
    if not sys.platform.startswith("linux"):
        parser.error("The persistent service requires Linux")
    root = _model_root()
    if args.status or args.stop:
        try:
            result = request(root)
            if result is None:
                print("No shared vision service found for this project", file=sys.stderr)
                return 0 if args.stop else 1
            if args.stop:
                _stop_shared(result["pid"])
                print(f"Stopped shared vision server {result['pid']}")
            else:
                print(json.dumps(result, ensure_ascii=False))
            return 0
        except (OSError, RuntimeError) as exc:
            print(f"Could not {'stop' if args.stop else 'inspect'} the shared vision service: {exc}", file=sys.stderr)
            return 2
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        # Reserve this project before loading either model. A concurrent start
        # must not allocate a duplicate set of GPU tensors.
        with socketserver.UnixStreamServer(address(root), InferenceHandler) as server:
            print("Loading local model weights from", root, flush=True)
            server.predict = predict_local
            server.status = {"pid": os.getpid(), "models": predict_local("load")}
            print("READY", json.dumps(server.status, ensure_ascii=False), flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        print("The vision service for this project is already running. Use --status to inspect it.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
