"""Effect resolution and guarded probe contract. All feedback in this file is a test double."""
from contextlib import contextmanager
from time import time
from unittest import TestCase

from harness import Journal, ToolSession, Workcell, build_catalog, read_cell
from harness.runtime.cell import Inventory
from harness.runtime.execution import Invocation
from harness.motion.kinematics import robot_fk


class ControllerDouble:
    joints = [.1, 1., -.9, .2, .25, .3]

    def __init__(self):
        self.guarded = False
        self.commands = []
        self.samples = []
        self.overrides = {}
        self.drop_receipt = False

    @contextmanager
    def guarded_contact(self, arm, T_base_probe, T_base_retreat, speed_percent):
        self.guarded = True
        try:
            yield self
        finally:
            self.guarded = False

    def sample(self, phase, action_id, after_s):
        self.samples.append((phase, action_id))
        contact = phase == "probe"
        reading = dict(source="force_torque", sensor_id="test", arm="left", virtual=False,
                       calibrated=True, guard_active=self.guarded, contact=contact, gaps=[],
                       action_id=action_id, time_s=time(), normal_n=1. if contact else 0.,
                       lateral_n=[.2 if contact and len(self.commands) == 1 else 0., 0.])
        return {**reading, **self.overrides.get(phase, {})}

    def call(self, device, operation, **args):
        if operation == "get_feedback":
            rows = dict(get_arm_status=dict(faults=[], arm_status=0, motion_status=0, ctrl_mode=1),
                        get_arm_drives=dict(enabled=[True]*6, faults=[]),
                        get_joints=dict(q_rad=self.joints),
                        get_joint_velocities=dict(qd_rad_s=[0.]*6),
                        get_end_pose=dict(T_base_tcp=self.commands[-1] if self.commands else None))
            return {key: dict(rows[key], sdk_timestamp=time()) for key in args["streams"]}
        if operation == "get_joints":
            return dict(q_rad=self.joints)
        if operation != "move_l" or not self.guarded:
            raise AssertionError("unexpected write")
        self.commands.append(args["T_base_tcp"])
        if self.drop_receipt:
            raise OSError("test command outcome unknown")
        return dict(state="IN_FLIGHT", sent_at_s=time())

    def preview_contacts(self, arm, action, target, trajectory_steps, settle_steps):
        return dict(arm=arm, contacts=[], samples=trajectory_steps+settle_steps+1)

    def close(self):
        pass


class ContactEffects(TestCase):
    def setUp(self):
        config, calibration = read_cell("piper_left")
        config["feedback_monitor"].update(poll_s=.001, timeout_s=.05)
        config["devices"][0].update(guarded_contact={"sensor_id": "test", "speed_percent": 1},
                                    contact_preview=True)
        self.driver = ControllerDouble()
        self.cell = Workcell(config, calibration, backend=self.driver)
        self.db = Journal(":memory:")
        self.addCleanup(self.db.close)
        self.session = ToolSession(self.cell, journal=self.db)
        self.probe = dict(arm="operator", T_base_probe=self.pose(.01), T_base_retreat=self.pose(0.))

    def pose(self, offset):
        joints = list(self.driver.joints)
        joints[0] += offset
        return robot_fk(self.cell, "left", joints)["T_base_tcp"]

    def test_compare_by_effect_preserves_unavailable_capabilities(self):
        catalog = build_catalog()
        source = Inventory(*read_cell("mujoco_dual"))
        report = catalog.compare_effects(source, Inventory(*read_cell("piper")))
        self.assertCountEqual(report["missing_effects"], ["contact_probe", "preview_contacts"])
        report = catalog.compare_effects(source, self.cell.inventory, "contact_probe",
                                         target_backend=self.driver)
        self.assertEqual(report["effects"][0]["source_tools"], ["probe_sim"])
        self.assertEqual(report["effects"][0]["target_tools"], ["probe_contact"])
        self.assertEqual(report["missing_effects"], [])

    def test_legacy_required_effect_is_simulation_only(self):
        task = dict(goal="Probe contact in legacy simulation.", required_effects=["probe_sim"],
                    inputs={"probe_sim": dict(self.probe, contact="reader")},
                    verification=dict(id="equals", value="$step1.release_observed", target=True))
        self.assertEqual([s.name for s in self.session.catalog.search(effect="probe_sim")], ["probe_sim"])
        rejected = self.session.run_task(task)
        self.assertIn("probe_sim", rejected.reason)
        self.assertFalse(self.driver.commands)
        with Workcell(*read_cell("sim")) as cell:
            session = ToolSession(cell, journal=self.db)

            @session.catalog.register("reader")
            def reader(arm):
                return {"virtual": False, "contact": len(cell.backend.writes) == 1}

            result = session.run_task(task)
            self.assertEqual(result.status, "SUCCEEDED", result.reason)
            self.assertEqual(self.db.load(result.job_id)["steps"][0]["tool"], "probe_sim")
            self.assertTrue(result.facts["step1"]["virtual"])

    def test_no_backend_cannot_enable_with_settings_or_contact_arguments(self):
        with Workcell(self.cell.config, self.cell.calibration) as cell:
            session = ToolSession(cell, journal=self.db)
            self.assertFalse(session.resolve("probe_contact")["bound"])
            self.assertIn("missing_guarded_contact", session.call_tool("probe_contact", **self.probe)["gaps"])
            preview = session.call_tool("preview_contacts", action="move_j", target=self.driver.joints)
            self.assertIn("missing_contact_preview", preview["gaps"])
            self.assertFalse(cell.backend._open)
        with self.assertRaises(TypeError):
            self.session.call_tool("probe_contact", **self.probe, contact={"virtual": False})
        self.assertFalse(self.driver.commands)

    def test_local_effect_uses_real_provider_and_records_both_receipts(self):
        result = self.session.run_task(dict(goal="Check contact release.", required_effects=["contact_probe"],
                                            args=self.probe, verification=dict(
                                                id="equals", value="$step1.release_observed", target=True)))
        self.assertEqual(result.status, "SUCCEEDED", result.reason)
        self.assertEqual([r["state"] for r in result.actions], ["COMPLETED"]*2)
        self.assertEqual(self.driver.samples, [("before", None), ("probe", result.actions[0]["id"]),
                                                ("return", result.actions[1]["id"])])
        self.assertFalse(result.facts["step1"]["virtual"])
        self.assertTrue(result.facts["step1"]["contact_observed"])
        self.assertFalse(self.driver.guarded)

    def test_retry_only_after_release(self):
        trial = self.session.call_tool("probe_contact", **self.probe, max_lateral_n=.1,
                                       candidate_poses=[self.pose(.02)])
        self.assertEqual(trial["gaps"], [])
        self.assertEqual(trial["previous_trials"][0]["gaps"], ["max_lateral_n"])
        self.assertEqual(len(self.driver.commands), 4)
        self.driver.overrides = {"return": {"contact": True}}
        trial = self.session.call_tool("probe_contact", **self.probe, candidate_poses=[self.pose(.02)])
        self.assertIn("release_not_observed", trial["gaps"])
        self.assertEqual(len(self.driver.commands), 6)

    def test_initial_feedback_must_be_valid(self):
        for change in ({"virtual": True}, {"calibrated": False}, {"time_s": 0},
                       {"source": "gripper"}, {"guard_active": False}, {"sensor_id": "other"},
                       {"normal_n": float("nan")}, {"lateral_n": [0]}, {"gaps": ["offline"]}):
            with self.subTest(change=change):
                self.driver.overrides = {"before": change}
                with self.assertRaises(LookupError):
                    self.session.call_tool("probe_contact", **self.probe)
        self.assertFalse(self.driver.commands)

    def test_invalid_feedback_after_probe_prevents_blind_motion_and_replay(self):
        self.driver.overrides = {"probe": {"action_id": "wrong"}}
        result = self.session.run_task(dict(goal="test", steps=[dict(tool="probe_contact", args=self.probe)]))
        self.assertIn("invalid_guarded_contact", result.reason)
        self.driver.overrides = {}
        resumed = self.session.resume(result.job_id)
        self.assertIn("interrupted_contact_probe", resumed.reason)
        changed = Invocation(self.session, self.db.load(result.job_id), "v2/1")
        trial = changed.invoke("probe_contact", dict(self.probe, T_base_probe=self.pose(.02)))
        self.assertIn("interrupted_contact_probe", trial["gaps"])
        self.assertEqual(len(self.driver.commands), 1)

    def test_no_bypass_of_cell_hold_or_task_policy(self):
        task = dict(goal="test", steps=[dict(tool="probe_contact", args=self.probe)])
        limited = self.session.run_task(dict(task, feedback_monitor={"enabled": False}))
        self.assertFalse(limited.actions)
        self.db.submit(self.cell.id, limited.job_id, "held", {"operation": "stop_motion"},
                       lambda: {"state": "COMPLETED"})
        result = self.session.call_tool("probe_contact", **self.probe)
        self.assertIn("contact_probe_blocked", result["gaps"])
        self.assertTrue(self.db.motion_lock(self.cell.id))
        self.assertFalse(self.driver.commands)
        self.assertFalse(self.driver.samples)

    def test_unknown_receipt_and_insufficient_budget(self):
        task = dict(goal="test", steps=[dict(tool="probe_contact", args=self.probe)])
        limited = self.session.run_task(dict(task, budget={"calls": 2}))
        self.assertFalse(limited.actions)
        self.driver.drop_receipt = True
        result = self.session.run_task(task)
        self.assertEqual(result.status, "RECONCILE")
        self.assertEqual(len(self.driver.commands), 1)
        self.assertFalse(self.driver.guarded)

    def test_digital_twin_preview_is_virtual_and_read_only(self):
        preview = self.session.call_tool("preview_contacts", action="move_j", target=self.driver.joints)
        self.assertEqual(preview["status"], "twin_sampled")
        self.assertTrue(preview["contact_check"]["virtual"])
        self.assertFalse(self.driver.commands)
