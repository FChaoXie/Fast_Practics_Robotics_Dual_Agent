"""End-to-end visual alignment on a synthetic, rigidly attached RGB-D triad."""
from unittest import TestCase

import numpy as np
from scipy.spatial.transform import Rotation

from examples.pick_place_offline import Bench
from harness import Journal, ToolSession, Workcell, read_cell
from harness.validation.verification import verify


def selector(rgb):
    return dict(lower=rgb, upper=rgb)


ORIGIN, X, XY, REF, REF_X = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [0, 255, 255]]


def rigid(xyz, angles):
    t = np.eye(4)
    t[:3, 3] = xyz
    t[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    return t


class MarkerBench(Bench):
    def __init__(self):
        super().__init__()
        self.tcp[2, 3] = .5
        self.points = [[.01, 0., 0.], [.03, 0., 0.], [.01, .02, 0.]]
        self.reference = []
        self.fixed = self.tcp.copy()

    def call(self, device, operation, **args):
        if operation != "capture":
            return super().call(device, operation, **args)
        self.frames += 1
        rgb = np.zeros((400, 400, 3), dtype=np.uint8)
        depth = np.zeros((400, 400))
        tcp = self.fixed if self.fault == "stuck" else self.tcp
        points = [(tcp @ np.r_[p, 1.])[:3] for p in self.points]
        for p, color in zip(points + self.reference, [ORIGIN, X, XY, REF, REF_X]):
            u, v = np.rint(np.array(p[:2]) * 2000 / p[2] + 200).astype(int)
            rgb[v, u], depth[v, u] = color, p[2]
        return dict(rgb=rgb, depth=depth, K=[[2000, 0, 200], [0, 2000, 200], [0, 0, 1]],
                    frame_id=str(self.frames), color_device_frame_id=self.frames,
                    depth_device_frame_id=1 if self.fault == "stale" else self.frames,
                    T_world_camera=np.eye(4))


class AlignmentTests(TestCase):
    def setUp(self):
        self.device = MarkerBench()
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        config, calibration = read_cell("sim")
        # The synthetic triad is bolted to the tool, not a grasped object.
        config["devices"][0]["rigid_markers"] = [selector(ORIGIN)]
        cell = Workcell(config, calibration, backend=self.device)
        self.session = ToolSession(cell, journal=self.db)
        self.args = dict(target=selector(ORIGIN), destination=[.01, 0., .5], tolerance_m=.0005,
                         target_markers=[selector(X)], R_base_goal=rigid([0]*3, [0, 0, 90])[:3, :3].tolist(),
                         max_translation_m=.03, max_rotation_rad=np.pi / 2, rotation_tolerance_rad=.02)

    def task(self, **changes):
        return self.session.run_task(dict(goal="align rigid markers",
            steps=[dict(tool="align_objects", args=dict(self.args, **changes))],
            verification=dict(id="aligned")))

    def test_grasp_composition_and_destination_local_approach(self):
        call = self.session.call_tool
        fixture = rigid([.2, -.05, .1], [0, 0, 90])
        grasp = rigid([.03, 0., .02], [15, -10, 30])
        tcp = rigid([.1, .2, .4], [-25, 10, 30])
        offset = rigid([.003, .001, -.005], [0, 45, 0])
        args = dict(T_base_destination=fixture, T_destination_object=offset, approach_offset_m=[.04, 0., 0.])
        for desc in (dict(T_tcp_object=grasp), dict(T_base_tcp=tcp, T_base_object=tcp @ grasp)):
            out = call("placement_pose", **args, **desc)
            goal = np.asarray(out["T_base_tcp"])
            np.testing.assert_allclose(goal @ grasp, fixture @ offset, atol=1e-12)
            np.testing.assert_allclose(np.asarray(out["T_base_approach"])[:3, 3] - goal[:3, 3],
                                       [0., .04, 0.], atol=1e-12)
        for invalid in ({}, dict(T_base_tcp=tcp), dict(T_tcp_object=grasp, T_base_tcp=tcp),
                        dict(T_tcp_object=np.diag([1, 1, -1, 1]))):
            with self.assertRaises(ValueError):
                call("placement_pose", **args, **invalid)
        self.assertEqual(self.device.frames, 0)
        self.assertFalse(self.device.writes)

    def test_yaw_about_observed_pivot_and_angle_limit(self):
        out = self.task(max_rotation_rad=np.pi / 4)
        self.assertEqual(out.status, "SUCCEEDED", out.reason)
        self.assertEqual(len(out.actions), 2)
        self.assertEqual(self.device.frames, 3)
        for i, (_, args) in enumerate(self.device.writes, 1):
            tcp = np.asarray(args["T_base_tcp"])
            np.testing.assert_allclose(tcp @ [.01, 0., 0., 1.], [.01, 0., .5, 1.], atol=.0002)
            self.assertAlmostEqual(Rotation.from_matrix(tcp[:3, :3]).magnitude(), i * np.pi/4, delta=.01)
        result = out.facts["align_objects"]
        proof = self.db.load(out.job_id)["evidence"][result["observation_id"]]
        self.assertEqual(proof["rotation_mode"], "yaw")
        self.assertLessEqual(proof["rotation_error_rad"], .02)

    def test_held_offset_rotates_with_the_gripper(self):
        self.session.cell.inventory.devices["left"].pop("rigid_markers")
        call = self.session.call_tool
        args = dict(target=selector(ORIGIN), arm="left", camera="fixed", tolerance_m=.0005)
        self.assertTrue(call("probe_grasp", **args, grasp_offset_m=[-.01, 0, 0])["candidate"])
        self.assertTrue(call("probe_lift", **args, lift_m=.02)["held"])
        aligned = call("align_objects", **dict(self.args, arm="left", camera="fixed"))
        self.assertTrue(aligned["aligned"], aligned["gaps"])
        recheck = call("check_holding", **args)
        self.assertTrue(recheck["held"], recheck["gaps"])
        np.testing.assert_allclose(recheck["measurement"]["grasp_offset_m"], [0., -.01, 0.], atol=.0002)

    def test_aligned_rule_demands_requested_orientation_from_journal(self):
        out = self.task()
        value = out.facts["align_objects"]
        evidence = self.db.load(out.job_id)["evidence"]
        rule = dict(id="aligned", destination=self.args["destination"], axes="xy",
                    rotation_mode="yaw", tolerance_m=.0005, rotation_tolerance_rad=.02)
        self.assertFalse(verify(rule, {}, value, evidence))
        for wrong in (dict(rotation_mode="xyz"), dict(axes="xyz"), dict(destination=[0, 0, 0])):
            self.assertTrue(verify(dict(rule, **wrong), {}, value, evidence))
        # Even a forged successful result cannot add angles to an XY-only observation.
        proof = evidence[value["observation_id"]]
        proof.pop("rotation_error_rad")
        self.assertTrue(verify(rule, {}, dict(value, rotation_error_rad=0), evidence))

    def test_marker_destination_with_wrapped_yaw(self):
        self.device.tcp = rigid([0., 0., .5], [0, 0, 175])
        self.device.reference = [[.015, .02, .5], [-.005, .01825, .5]]
        out = self.task(R_base_goal=None, destination=selector(REF), destination_markers=[selector(REF_X)],
                        max_translation_m=.04)
        self.assertEqual(out.status, "SUCCEEDED", out.reason)
        self.assertEqual(len(out.actions), 1)
        step = self.device.tcp[:3, :3] @ rigid([0]*3, [0, 0, 175])[:3, :3].T
        self.assertAlmostEqual(Rotation.from_matrix(step).as_rotvec()[2], np.deg2rad(10), delta=.02)

    def test_full_pose_from_three_points(self):
        target = rigid([.008, -.01, .51], [30, -20, 25])
        out = self.task(axes="xyz", destination=target[:3, 3].tolist(),
                        target_markers=[selector(X), selector(XY)], R_base_goal=target[:3, :3].tolist(),
                        max_translation_m=.05)
        self.assertEqual(out.status, "SUCCEEDED", out.reason)
        self.assertEqual(out.facts["align_objects"]["rotation_mode"], "xyz")
        np.testing.assert_allclose(self.device.tcp @ rigid([.01, 0., 0.], [0]*3), target, atol=1e-10)

    def test_probe_caps_tcp_translation_including_lever_arm(self):
        out = self.session.call_tool("probe_alignment", **dict(self.args, max_translation_m=.004))
        self.assertEqual(len(self.device.writes), 1)
        self.assertEqual(self.device.frames, 2)
        self.assertLessEqual(np.linalg.norm(self.device.tcp[:3, 3]-[0., 0., .5]), .004)
        self.assertGreater(out["rotation_error_rad"], .02)
        self.assertEqual(out["gaps"], ["alignment_not_reached"])
        self.assertNotIn("observation_id", out)

    def test_no_guess_for_missing_collinear_or_static_source_points(self):
        for invalid in (dict(target_markers=[]), dict(target_markers=[[1., 0., .5]]),
                        dict(R_base_goal=np.diag([1, 1, -1])), dict(max_rotation_rad=0),
                        dict(max_translation_m=None), dict(rotation_tolerance_rad=float("nan"))):
            with self.assertRaises(ValueError):
                self.session.call_tool("align_objects", **dict(self.args, **invalid))
        result = self.task(target_markers=[selector([100, 50, 125])])
        self.assertNotEqual(result.status, "SUCCEEDED")
        self.device.points[2] = [.04, 0., 0.]
        result = self.task(target_markers=[selector(X), selector(XY)])
        self.assertIn("unobservable_target_orientation", result.reason)
        self.assertFalse(self.device.writes)

    def test_nonmoving_object_or_stale_depth_stops_after_one_command(self):
        for fault, reason in (("stuck", "alignment_not_reached"), ("stale", "missing_new_frame")):
            self.device.__init__()
            self.device.fault = fault
            result = self.task(attempts=4)
            self.assertIn(reason, result.reason)
            self.assertEqual(len(result.actions), 1)

    def test_resume_reuses_rotation_receipt_and_remeasures(self):
        self.device.fault = "pending"
        out = self.task()
        self.assertEqual(out.status, "RECONCILE", out.reason)
        self.assertEqual(self.device.frames, 1)
        self.db.reconcile(out.actions[0]["id"], "COMPLETED", "test", "synthetic")
        self.device.fault = ""
        resumed = self.session.resume(out.job_id)
        self.assertEqual(resumed.status, "SUCCEEDED", resumed.reason)
        self.assertEqual(self.device.frames, 2)
        self.assertEqual(len(self.device.writes), 1)
