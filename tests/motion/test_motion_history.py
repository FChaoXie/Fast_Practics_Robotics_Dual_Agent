"""Historical diagnostics require only the journal and never open a device."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from harness.runtime.journal import Journal
from tools.motion_history import motion_history


class MotionHistory(unittest.TestCase):
    def test_preserve_all_rejected_attempts_without_replaying_any_command(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bench.sqlite3"
            with closing(Journal(path)) as log:
                log.create(dict(id="job", cell="cell"))
                sample = dict(motion_status=1, controller_reached=False, speed_rad_s=0., stable=True)
                log.event("job", "stationary_feedback", arm="left", report=sample)
                for age in (.03, .04):
                    log.event("job", "inter_arm_recheck", path="v1/0",
                              feedback={"left": dict(sample, age_s=age)}, reason="controller_not_reached")
                    log.submit("cell", "job", "v1/0", dict(device="left", operation="move_l"),
                               lambda: dict(state="NOT_SENT", error="controller_not_reached"))
                log.event("job", "tool", name="plan_nearby", path="v2/1",
                          output=dict(arm="left", reachable=True, inter_arm=dict(min_distance_m=.065)))
            contents = path.read_bytes()
            report = motion_history(path, "job")
            self.assertEqual(report["arms"]["left"]["stationary_without_arrival"], 1)
            self.assertEqual([a["recheck"]["feedback"]["left"]["age_s"] for a in report["actions"]],
                             [.03, .04])
            self.assertTrue(all(a["state"] == "NOT_SENT" for a in report["actions"]))
            self.assertEqual(report["previews"][0]["min_distance_m"], .065)
            self.assertEqual(contents, path.read_bytes())
            with self.assertRaises(LookupError):
                motion_history(path, "missing")
            absent = path.with_name("missing.sqlite3")
            with self.assertRaises(sqlite3.OperationalError):
                motion_history(absent, "job")
            self.assertFalse(absent.exists())
