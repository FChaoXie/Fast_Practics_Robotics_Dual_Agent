"""Offline trajectory recording. The controller never receives simulator poses."""
from io import BytesIO

import numpy as np

from .backend import Engine


class RecordingEngine(Engine):
    def __init__(self, destination, **kwargs):
        self.destination = destination
        self.samples = []
        super().__init__(**kwargs)
        self.samples.append((self.d.time, self.d.qpos.copy()))
        self.next_frame = self.d.time + 1 / 60

    def _tick(self):
        super()._tick()
        if self.samples and self.d.time >= self.next_frame:
            self.samples.append((self.d.time, self.d.qpos.copy()))
            self.next_frame += 1 / 60

    def close(self):
        try:
            if self.d.time > self.samples[-1][0]:
                self.samples.append((self.d.time, self.d.qpos.copy()))
            times, positions = zip(*self.samples)
            buf = BytesIO()
            np.savez(buf, time=times, qpos=positions, fixture=self.d.body("fixture").xpos.copy())
            self.destination.write_bytes(buf.getvalue())
        finally:
            super().close()


def audit(path):
    # Same offline pose checks as assembly.test_cell. No inputs to the planner.
    with np.load(path, allow_pickle=False) as data:
        final = data["qpos"][-1, -7:]
        delta = 1000 * (final[:2] - data["fixture"][:2])
        elapsed = data["time"][-1] - data["time"][0]
    xy, z, qw = float(np.linalg.norm(delta)), float(final[2] * 1000), abs(float(final[3]))
    return dict(elapsed_sim_s=float(elapsed), xy_error_mm=xy, center_z_mm=z,
                abs_qw=qw, pose_pass=xy < .6 and abs(z - 19.5) <= .1 and qw > .999)
