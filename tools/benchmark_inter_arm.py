"""Offline CPU latency of dual PiPER capsule checks. No CAN reads or writes."""
import argparse
import platform
from time import perf_counter_ns

import numpy as np

from harness import read_cell, Workcell
from harness.kinematics import robot_fk
from harness.motion_planner import check_motion


class Offline:
    def call(self, *args, **kwargs):
        raise AssertionError("Benchmark must not access devices")

    def close(self):
        pass


def benchmark(repeats):
    with Workcell(*read_cell("piper"), backend=Offline()) as cell:
        start = perf_counter_ns()
        model = cell.inter_arm
        print(f"Python {platform.python_version()} NumPy {np.__version__} "
              f"one-time model setup {(perf_counter_ns()-start)/1e6:.3f} ms")
        q = np.array([.1, 1., -1.2, .3, .5, .25])
        peer = np.zeros(6)
        target = q + .02
        goal = robot_fk(cell, "left", target)["T_base_tcp"]
        # Synthetic poses close to the clearance threshold, not robot commands.
        p = np.array([-.62041735, 1.44943906, -1.05129116, .15189339, .17374943, 0.])
        r = np.array([.283405, 1.40292821, -.86010834, -.31231609, -.3502131, 0.])
        offset = np.eye(6)[0]
        small = np.linspace(q, target, 7)
        tight = np.linspace(p-1.25*offset, p-.55*offset, 7)
        crossing = np.stack([p-.95*offset, p+.95*offset])
        print("case                  runs  samples   p50 ms   p95 ms   decision")

        def measure(name, fn, n):
            for _ in range(min(10, n)):
                fn()
            times = []
            for _ in range(n):
                t = perf_counter_ns()
                result = fn()
                times.append((perf_counter_ns()-t)/1e6)
            p50, p95 = np.percentile(times, [50, 95])
            report = result.get("inter_arm", result)
            status = ",".join(result["gaps"]) or "clear"
            print(f"{name:20s} {n:5d} {report['samples']:8d} {p50:8.3f} {p95:8.3f}   {status}")

        measure("single_pose", lambda: model.check("left", small[:1], peer), repeats)
        measure("seven_poses", lambda: model.check("left", small, peer), repeats)
        measure("tight_clearance", lambda: model.check("left", tight, r), repeats)
        measure("midpoint_collision", lambda: model.check("left", crossing, r), repeats)
        measure("move_j_with_checks", lambda: check_motion(
            cell, "left", "move_j", {"q_rad": target}, seed_rad=q, peer_q_rad=peer), repeats)
        measure("move_l_with_ik", lambda: check_motion(
            cell, "left", "move_l", {"T_base_tcp": goal}, seed_rad=q, peer_q_rad=peer),
            max(1, repeats//10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=500)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    benchmark(args.repeats)
