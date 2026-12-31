"""Local dashboard thumbnails. No session, tool, journal or model connection."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from math import isfinite
from threading import Event, Lock, Thread
from time import monotonic


def _encode(rgb):
    from PIL import Image

    with Image.fromarray(rgb) as image:
        if image.mode != "RGB":
            raise ValueError("Expected RGB data")
        image.thumbnail((800, 600))
        output = BytesIO()
        image.save(output, "JPEG", quality=80)
        return output.getvalue(), image.width, image.height


@dataclass
class _Frame:
    state: str = "starting"
    stamp: float | None = None
    sequence: int = 0
    data: bytes | None = None
    width: int = 0
    height: int = 0
    error: str = ""


class CameraMonitor:
    """One bounded, display-only slot per camera, shared across browser tabs.

    The workcell owns the drivers. Shut this monitor down before closing the
    workcell. Never advance a replay, simulation or task capture to fill a slot.
    """

    def __init__(self, cell, fps=5):
        if not isfinite(fps) or not 0 < fps <= 30:
            raise ValueError("The preview frame rate must be greater than 0 and at most 30 fps.")
        self._period = 1 / fps
        self._stale = max(2., 3 * self._period)
        self._backend = cell.backend
        self._frames = {k: _Frame() for k in cell.inventory.candidates("camera")}
        if cell.config["platform"] != "piper" or not callable(getattr(cell.backend, "monitor_rgb", None)):
            for frame in self._frames.values():
                frame.state = "unsupported"
                frame.error = "This backend does not provide a separate camera preview."
        self._lock = Lock()
        self._stop = Event()
        self._workers = []
        self._started = None

    def start(self):
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("The monitor is closed.")
            if self._started is None:
                self._started = monotonic()
                for camera, frame in self._frames.items():
                    if frame.state == "starting":
                        worker = Thread(target=self._watch, args=(camera,), daemon=True,
                                        name=f"preview-{camera}")
                        worker.start()
                        self._workers.append(worker)
        return self

    def _watch(self, camera):
        while not self._stop.is_set():
            start = monotonic()
            interval = self._period
            try:
                rgb = self._backend.monitor_rgb(camera)
                if rgb is not None:
                    stamp = monotonic()
                    data, width, height = _encode(rgb)
                    with self._lock:
                        if not self._stop.is_set():
                            n = self._frames[camera].sequence + 1
                            self._frames[camera] = _Frame("live", stamp, n, data, width, height)
            except Exception as exc:
                # One unavailable camera must not stall or terminate the other feeds.
                interval = max(1., interval)
                with self._lock:
                    if not self._stop.is_set():
                        self._frames[camera] = _Frame("error", sequence=self._frames[camera].sequence,
                                                      error=f"{type(exc).__name__}: {str(exc)[:140]}")
            finally:
                rgb = None
            self._stop.wait(max(.01, start + interval - monotonic()))

    def _state(self, frame, now):
        since = frame.stamp if frame.stamp is not None else self._started
        if frame.state in ("starting", "live") and since is not None and now - since > self._stale:
            return "stale"
        return frame.state

    def status(self):
        with self._lock:
            now = monotonic()
            return [dict(id=key, state=self._state(frame, now), sequence=frame.sequence,
                         width=frame.width, height=frame.height, error=frame.error,
                         age_s=round(now - frame.stamp, 3) if frame.stamp is not None else None)
                    for key, frame in self._frames.items()]

    def jpeg(self, camera):
        with self._lock:
            frame = self._frames[camera]
            return frame.data if self._state(frame, monotonic()) == "live" else None

    def close(self):
        self._stop.set()
        with self._lock:
            for key in self._frames:
                self._frames[key] = _Frame("closed")
        # SDK startup on a disconnected camera can block. Its per-device lock
        # keeps a late driver call from racing with Hardware.close().
        deadline = monotonic() + .4
        for worker in self._workers:
            worker.join(timeout=max(0., deadline - monotonic()))
