"""One offline vision worker per running CLI task, with a private pair of pipes."""
from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import threading

from harness.perception.models import learned_vision
from harness.perception.models.vision_service import VisionDisconnected, _TIMEOUT, _dispatch, _send_header, exchange_frames


class _Pipes:
    """Adapt raw file descriptors to the existing framed vision protocol."""

    def __init__(self, reader, writer, *, client=False):
        self.reader, self.writer = reader, writer
        self.client = client
        if client:
            # The worker may still be loading weights when the first image arrives.
            os.set_blocking(writer, False)

    def _wait(self, fd, event):
        if self.client:
            poll = select.poll()
            poll.register(fd, event)
            if not poll.poll(_TIMEOUT * 1000):
                raise TimeoutError("No response from managed vision worker")

    def recv_into(self, dest):
        self._wait(self.reader, select.POLLIN)
        return os.readv(self.reader, [dest])

    def sendall(self, data):
        view = memoryview(data).cast("B")
        while view:
            self._wait(self.writer, select.POLLOUT)
            view = view[os.write(self.writer, view):]


def _log(message):
    print(f"FPMA vision: {message}", file=sys.stderr, flush=True)


class ManagedVision:
    """Start loading on entry. Only inference waits for the worker to be ready."""

    def __init__(self):
        self.process = None
        self._reader = None
        self._stream = None
        self._lock = threading.Lock()

    @classmethod
    def for_task(cls):
        if sys.platform.startswith("linux") and os.getenv("HARNESS_VISION_SERVICE", "managed") == "managed":
            return cls()
        return None

    def _start(self):
        self._reader, writer = os.pipe()
        try:
            # Only this child inherits the result pipe. Model stdout must never
            # contaminate either the binary protocol or the CLI's JSON output.
            self.process = subprocess.Popen(
                [sys.executable, "-m", "harness.managed_vision", str(os.getpid()), str(writer)],
                stdin=subprocess.PIPE, stdout=2, bufsize=0, pass_fds=(writer,),
                start_new_session=True,
                env=dict(os.environ, HF_HUB_OFFLINE="1", HARNESS_VISION_SERVICE="off"),
            )
        finally:
            os.close(writer)
        self._stream = _Pipes(self._reader, self.process.stdin.fileno(), client=True)
        _log(f"started task worker {self.process.pid}, loading local models in the background")

    def _stop(self):
        child = self.process
        if self._reader is not None:
            os.close(self._reader)
            self._reader = None
        self._stream = None
        if child is not None:
            child.stdin.close()
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            _log(f"released task worker {child.pid}")
            self.process = None

    def __enter__(self):
        try:
            self._start()
        except OSError as exc:
            self._stop()
            _log(f"cannot start worker ({exc}), using in-process inference")
        except BaseException:
            self._stop()
            raise
        return self

    def __exit__(self, *exc):
        self._stop()

    def predict(self, op, frame, target=None, threshold=None):
        with self._lock:
            if self.process is not None:
                for attempt in range(2):
                    try:
                        if attempt:
                            self._start()
                        return exchange_frames(self._stream, op, frame, target, threshold)
                    except OSError as exc:
                        # A transport error invalidates the stream. Model errors
                        # arrive as RuntimeError and must reach normal task recovery.
                        self._stop()
                        action = "retrying with a new worker" if not attempt else "using in-process inference"
                        _log(f"worker unavailable ({exc}), {action}")
            return learned_vision.predict_local(op, frame, target, threshold)


def _preload_error(model, error):
    _log(f"could not preload {model} ({error}), will retry on demand")


def _serve(parent_pid, writer):
    import ctypes

    # Linux PR_SET_PDEATHSIG covers hard exits even while the child is loading
    # weights. Check for a parent that exited before this signal was armed.
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot monitor the task process")
    if os.getppid() != parent_pid:
        return
    stream = _Pipes(0, writer)
    models = learned_vision.predict_local("load", on_load_error=_preload_error)
    status = {"pid": os.getpid(), "models": models}
    _log(f"worker {os.getpid()} loaded {models}")
    while True:
        try:
            _dispatch(stream, learned_vision.predict_local, status)
        except VisionDisconnected:
            return
        except Exception as exc:
            try:
                _send_header(stream, error=f"{type(exc).__name__}: {str(exc)[:512]}")
            except BrokenPipeError:
                return


if __name__ == "__main__":
    _serve(int(sys.argv[1]), int(sys.argv[2]))
