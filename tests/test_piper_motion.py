"""Offline dual station. No CAN, vendor SDK, model calls or camera streams."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout, nullcontext
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from assembly.guarded import GuardedCell
from assembly.piper import pose
from assembly.piper_calibration import PiperCalibration, RESULT
from assembly.piper_feedback import ADAPTERS, piper_cell
from assembly.piper_host import _check_sends, configuration, open_station
from assembly.piper_motion import PiperMotion, load_profile
from assembly.piper_path import links, near
from assembly.ports import ArmState, GripperFeedback
from dual_agent.system import DualAgent
from dual_agent.toolmaking import ToolError

OP, OBS = "operator", "observer"


class CalibrationTests(unittest.TestCase):
    def test_launch_reports_station_errors_before_models_or_hardware(self):
        from tools import run_piper_real as cli
        err = StringIO()
        args = ["run_piper_real", "--allow-motion", "--cameras", "--brief", "test"]
        doc = json.loads(RESULT.read_text())
        doc["validation"] = {"arm_B": "false"}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"result.json"
            path.write_text(json.dumps(doc))
            cal = PiperCalibration(result=path)
            with patch("sys.argv", args), redirect_stderr(err), \
                    patch.object(cli,"PiperCalibration",return_value=cal), \
                    patch.object(cli,"DualAgent") as agent, \
                    patch.object(cli,"open_station") as station, \
                    patch("assembly.piper_cameras.open_cameras") as cams:
                with self.assertRaises(SystemExit) as outcome:
                    cli.main()
        self.assertEqual(outcome.exception.code, 2)
        for term in ("physical_motion_blocked", "result.json", "标定验收记录"):
            self.assertIn(term, err.getvalue())
        self.assertNotIn("grip_max_feedback_Nm",err.getvalue())
        self.assertNotIn("end_T_tcp_m", err.getvalue())
        self.assertNotIn("usage:", err.getvalue())
        for start in (agent,station,cams):
            start.assert_not_called()

    def test_all_scopes_and_both_directions(self):
        c = PiperCalibration()
        raw = json.loads(RESULT.read_text())["transforms"]
        self.assertEqual(set(c.transforms_m), set(raw))
        scopes = list(c.scope.values())
        self.assertEqual([scopes.count(s) for s in ("operational","reference_only")], [8,6])
        for key, data in raw.items():
            dest, src = key[2:].split("_from_")
            np.testing.assert_allclose(c.transforms_m[key][:3,3], np.array(data)[:3,3]/1000)
            np.testing.assert_allclose(c.transforms_m[key] @ c.transforms_m[f"T_{src}_from_{dest}"],
                                       np.eye(4), atol=1e-8)
        np.testing.assert_allclose(c.base_A_T_base_B @ c.base_B_T_base_A, np.eye(4), atol=1e-8)
        base, wrist = c.observer_mounts()
        np.testing.assert_allclose(base, c.operator_T_main @ c.transforms_m["T_D435i_from_base_B"])
        np.testing.assert_allclose(wrist, c.transforms_m["T_end_B_from_wrist_B"])
        actual = c.operator_T_camera("right_wrist", can_B_mm_deg=[100,0,0,0,0,0])
        np.testing.assert_allclose(actual, base @ pose([.1,0,0]) @ wrist, atol=1e-8)

    def test_b_acceptance_uses_validation_only(self):
        doc = json.loads(RESULT.read_text())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"result.json"
            doc["validation"] = {"arm_B": "false"}
            doc["selection"] = {"arm_B": "离线诊断矩阵"}
            path.write_text(json.dumps(doc))
            self.assertFalse(PiperCalibration(result=path).b_validated_for_motion)
            doc.update(validation={"arm_B":"accepted"})
            path.write_text(json.dumps(doc))
            cal = PiperCalibration(result=path)
            self.assertTrue(cal.b_validated_for_motion)
            np.testing.assert_allclose(cal.observer_mounts()[1], cal.transforms_m["T_end_B_from_wrist_B"])
            doc["transforms"]["T_base_B_from_D435i"][1][3] += 1
            path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                PiperCalibration(result=path)

    def test_host_denies_write_before_opening_devices(self):
        doc = json.loads(RESULT.read_text())
        doc["validation"] = {"arm_B": "false"}
        with TemporaryDirectory() as tmp, \
                patch("assembly.piper_host.PiperFeedback") as bus, \
                patch("assembly.piper_host._writers") as sdk:
            path = Path(tmp)/"result.json"
            path.write_text(json.dumps(doc))
            cal = PiperCalibration(result=path)
            report = configuration(cal,load_profile())
            self.assertEqual(len(report["tools"]),5)
            self.assertFalse(report["write_enabled"])
            with self.assertRaisesRegex(ValueError,"arm_B_hand_eye"):
                with open_station(allow_motion=True, calibration=cal):
                    self.fail("opened")
            bus.assert_not_called()
            sdk.assert_not_called()

    def test_new_b_calibration_uses_its_own_end_pose(self):
        doc = json.loads(RESULT.read_text())
        doc["selection"] = {"arm_B":"synthetic test only"}
        doc["validation"] = {"arm_B":"accepted"}
        for src, dest, xyz in (("wrist_B","end_B",[0,0,20]), ("D435i","base_B",[40,0,0])):
            t = pose(xyz)
            doc["transforms"][f"T_{dest}_from_{src}"] = t.tolist()
            doc["transforms"][f"T_{src}_from_{dest}"] = np.linalg.inv(t).tolist()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"result.json"
            path.write_text(json.dumps(doc))
            cal = PiperCalibration(result=path)
        t = cal.operator_T_camera("right_wrist",can_B_mm_deg=[100,0,0,0,0,0])
        np.testing.assert_allclose(t,cal.operator_T_main @ pose([.06,0,.02]), atol=1e-8)
        cell = piper_cell(feedback=object(),calibration=cal)
        np.testing.assert_allclose(cell.describe()["mounts"]["right_wrist"],pose([0,0,.02]))

    def test_sdk_silent_failure_is_propagated(self):
        bus = Mock()
        send = bus.SendCanMessage
        send.side_effect = [bus.CAN_STATUS.SEND_MESSAGE_SUCCESS, bus.CAN_STATUS.SEND_MESSAGE_FAILED]
        with ExitStack() as stack:
            _check_sends(stack,bus)
            bus.SendCanMessage(1,bytes(8))
            with self.assertRaisesRegex(OSError,"piper_can_send_failed"):
                bus.SendCanMessage(1,bytes(8))
        self.assertIs(bus.SendCanMessage,send)


def fake_profile():
    cfg = load_profile()
    cfg.update(reviewed=True, joint_rate_percent=2, speed_basis="measured",
               joint_speed_limit_rad_s=.2, tcp_speed_limit_m_s=.02,
               max_width_m={OP:.0333, OBS:.07},
               grip_effort_mNm=100, grip_max_feedback_Nm=.2, grip_min_width_m=.002,
               min_link_distance_m=.1,
               workspace_in_operator_m={r:[[-2.,-2.,-2.],[2.,2.,2.]] for r in ADAPTERS},
               end_T_tcp_m={r:pose([0.,0.,.05]).tolist() for r in ADAPTERS})
    return cfg


class FakeBus:
    def __init__(self):
        self.now, self.step = 100., .15
        self.q = {r:np.deg2rad([0.,60.,-45.,0.,45.,0.]) for r in ADAPTERS}
        self.width = {r:.021 for r in ADAPTERS}
        self.ctrl, self.stale, self.torque = 1, 0., .01
        self.halted = set()
        self.sdk = {r:self.writer(r) for r in ADAPTERS}

    def writer(self, role):
        sdk = Mock(spec=["EmergencyStop","JointCtrl","GripperCtrl_V3","MotionCtrl_2"])
        def joints(*ticks):
            self.q[role] = np.deg2rad(np.array(ticks)/1000)
        def grip(width, torque, mode, zero):
            self.width[role] = width/1e6
        sdk.JointCtrl.side_effect = joints
        sdk.GripperCtrl_V3.side_effect = grip
        sdk.EmergencyStop.side_effect = lambda code: self.halted.add(role)
        return sdk

    def read(self, roles):
        batch = {}
        self.now += self.step
        now = self.now-self.stale
        for r in roles:
            status = dict(ctrl_mode=self.ctrl, mode_feedback=1, teach_status=0,
                          arm_status=int(r in self.halted), error_code=0, drive_flags=[64]*6,
                          motion_status=0, enabled=True)
            batch[r] = ArmState(self.q[r], np.zeros(6), self.width[r], None, now,
                                base_T_end=links(self.q[r])[-1], status=status,
                                gripper=GripperFeedback("width",now,self.torque,enabled=True,fault_bits=0))
        return batch


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        tmp = self.stack.enter_context(TemporaryDirectory())
        self.agent = DualAgent(planner="local", runs=tmp, monitor=False)
        self.bus = FakeBus()
        self.stack.enter_context(patch("assembly.piper_motion.monotonic", side_effect=lambda:self.bus.now))
        self.cfg = fake_profile()
        self.cal = Mock()
        self.cal.operator_T_main = self.cal.end_A_T_left_wrist = np.eye(4)
        self.cal.observer_mounts.return_value = (pose([1.2,0,0]),np.eye(4))
        self.ro = piper_cell(feedback=self.bus, calibration=self.cal, end_T_tcp=self.cfg["end_T_tcp_m"])
        self.driver = PiperMotion(self.ro,self.cfg,self.bus.sdk)
        self.cell = GuardedCell(self.ro,self.driver,writable=True)
        self.addCleanup(self.cell.close)
        self.q = self.bus.q[OP].copy()
        self.q[0] += np.deg2rad(1.)
        self.sdk = self.bus.sdk[OP]

    def session(self, cell=None, write=True):
        return self.stack.enter_context(self.agent.session(cell or self.cell, allow_motion=write))

    def ticket(self):
        return self.cell.prepare("move_j",OP,self.q,.4,False)["ticket"]

    def test_task_uses_shared_viewer_and_isolated_tools(self):
        from dual_agent.config import CONFIG
        from dual_agent.monitor.server import state
        from tools import run_piper_real as cli
        contexts = []
        def choose(request):
            contexts.append(json.loads(request))
            if len(contexts)==4:
                return json.dumps({"answer":"ok"})
            return json.dumps({"steps":[{"tool":"get_joints","args":{"arm":OP}}],"continue":True})
        provider = Mock(choose=choose, model="offline")
        args = ["run_piper_real","--allow-motion","--brief","检查反馈"]
        output = StringIO()
        with TemporaryDirectory() as folder, patch.object(cli,"MONITOR_RUNS",Path(folder)), \
                patch("sys.argv",args), patch.object(CONFIG.monitor,"serve",False), \
                patch("dual_agent.system.planner_provider",return_value=provider), \
                patch.object(cli,"configuration",return_value={"static_blockers":[]}), \
                patch.object(cli,"open_station",return_value=nullcontext(self.cell)) as station, \
                redirect_stdout(output), redirect_stderr(StringIO()):
            cli.main()
            self.assertTrue(station.call_args.kwargs["allow_motion"])
            self.assertEqual(json.loads(output.getvalue()),"ok")
            budget = CONFIG.assembly_agent
            self.assertEqual([row["requests_left"] for row in contexts],
                             [budget.max_requests-i for i in range(4)])
            self.assertEqual(contexts[0]["calls_left"],budget.max_calls)
            self.assertIn("move_j",contexts[0]["builtins"])
            self.assertEqual([p.name for p in Path(folder).iterdir()],["episodes"])
            data=state(Path(folder)/"episodes")
            self.assertNotIn("live",data)
            events=data["events"]
            self.assertIn("运动已授权",events[0]["title"])
            arms=next(e for e in events if e["kind"]=="arms")
            self.assertEqual(arms["max_requests"],budget.max_requests)
            self.assertEqual(arms["max_calls"],budget.max_calls)
            self.assertEqual(events[-1]["kind"],"end")
            self.assertEqual(sum(e["kind"]=="request" for e in events),4)
            self.assertEqual(sum(e["kind"]=="arm_sample" for e in events),4)
            self.assertEqual(sum(e["kind"]=="call" for e in events),3)
            self.assertFalse(any(sdk.mock_calls for sdk in self.bus.sdk.values()))

    def test_task_can_disable_recording_and_reduce_budget(self):
        from tools import run_piper_real as cli
        args=["run_piper_real","--brief","检查","--no-monitor","--max-requests","2","--max-calls","8"]
        with patch("sys.argv",args), patch.object(cli,"DualAgent") as agent, \
                patch.object(cli,"open_station",return_value=nullcontext(self.ro)) as station, \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            agent.return_value.session.return_value.__enter__.return_value.run.return_value="ok"
            cli.main()
            options=agent.return_value.session.call_args.kwargs
            self.assertEqual((options["max_requests"],options["max_calls"]),(2,8))
            self.assertFalse(agent.call_args.kwargs["monitor"])
            self.assertFalse(station.call_args.kwargs["allow_motion"])
            self.assertFalse(options["allow_motion"])

    def test_preview_is_read_only_and_blocked_by_default(self):
        ro = piper_cell(feedback=self.bus, end_T_tcp=load_profile()["end_T_tcp_m"])
        cell = GuardedCell(ro, PiperMotion(ro,load_profile()))
        with self.assertRaises(ToolError):
            self.session(cell)
        s = self.session(cell,False)
        self.assertIn("preview_motion",s.registry.entries)
        self.assertFalse(set(("move_j","move_l","grip","stop_motion")) & s.registry.entries.keys())
        self.bus.ctrl = 2
        self.bus.width[OP] = .085
        report = s.call_tool("preview_motion",action="move_j",arm=OP,target=self.q.tolist())
        self.assertEqual(report["status"],"blocked")
        self.assertIn("operator:requires_can_move_j",report["blockers"])
        self.assertIn("operator:gripper_width_exceeds_limit",report["blockers"])
        self.assertNotIn("operator:max_width_m",report["blockers"])
        self.assertNotIn("operator:gripper_feedback",report["blockers"])
        self.assertNotIn("arm_B_hand_eye_and_base_unvalidated",report["blockers"])
        self.assertNotIn("arm_B_transform_missing",report["blockers"])
        self.assertNotIn("ticket",report)
        self.assertFalse(self.sdk.mock_calls)

    def test_stroke_does_not_extend_command_preset(self):
        self.cfg["max_width_m"][OP] = .085
        self.bus.width[OP] = .085
        driver = PiperMotion(self.ro, self.cfg)
        self.assertIn("operator:max_width_m", driver.blockers())
        with self.assertRaisesRegex(ValueError,"grip_range"):
            driver.plan(self.ro.states(),"grip",OP,.085,None)

    def test_nominal_tcp_and_both_software_opening_limits(self):
        cfg = load_profile()
        cal = PiperCalibration()
        report = configuration(cal,cfg)
        self.assertEqual(set(report["static_blockers"]), set())
        self.assertEqual(report["motion_limits"]["speed_basis"],"measured")
        self.assertEqual(report["motion_limits"]["grip_max_feedback_basis"],"measured")
        self.assertEqual(report["motion_limits"]["grip_max_feedback_Nm"],1.)
        self.assertEqual(report["motion_limits"]["max_width_m"],{OP:.07,OBS:.07})
        self.assertEqual(report["motion_limits"]["operator_grip_m"],[0.,.07])
        self.assertEqual(report["motion_limits"]["min_link_distance_m"],.1)
        self.assertEqual(len(report["transforms_m"]),14)
        np.testing.assert_allclose(report["arms"][OBS]["operator_T_base"], cal.base_A_T_base_B)
        np.testing.assert_allclose(report["mounts"]["right_wrist"], cal.end_B_T_right_wrist)
        cell = piper_cell(feedback=self.bus, calibration=cal, end_T_tcp=cfg["end_T_tcp_m"])
        driver = PiperMotion(cell,cfg)
        np.testing.assert_allclose(driver.geometry.bases[OBS], cal.base_A_T_base_B)
        np.testing.assert_allclose(driver.geometry.cameras[OBS], cal.end_B_T_right_wrist)
        for role in ADAPTERS:
            s = cell.state(role)
            np.testing.assert_allclose(s.base_T_tcp, s.base_T_end @ pose([0.,0.,.1425]))
            for width in (.07, .070001):
                self.bus.width[role] = width
                samples = cell.states()
                self.assertEqual(samples[role].width,width)
                checks, _ = driver.plan(samples,"move_j",OP,self.q,.4)
                self.assertEqual(role+":gripper_width_exceeds_limit" in checks.get("blockers", []),width>.07)
            self.bus.width[role] = .021
        for width in (0., .07):
            self.assertEqual(driver._target(OP,"grip",width,None),width)
        for width in (-.000001,.070001):
            with self.assertRaisesRegex(ValueError,"grip_range"):
                driver._target(OP,"grip",width,None)
        self.assertFalse(self.sdk.mock_calls)

    def test_default_geometry_keeps_collision_guards(self):
        self.cfg.pop("workspace_in_operator_m")
        self.cfg.pop("min_link_distance_m")
        driver = PiperMotion(self.ro,self.cfg)
        self.assertFalse(driver.blockers())
        report,_ = driver.plan(self.ro.states(),"move_j",OP,self.q,.4)
        self.assertEqual(report["status"],"previewed")
        driver.geometry.bases[OBS] = np.eye(4)
        with self.assertRaisesRegex(ValueError,"link_clearance"):
            driver.plan(self.ro.states(),"move_j",OP,self.q,.4)
        self.cfg["min_link_distance_m"] = 0
        self.assertIn("min_link_distance_m",PiperMotion(self.ro,self.cfg).blockers())

    def test_estimates_cannot_be_used_as_verified_speeds(self):
        self.cfg["speed_basis"] = "estimated"
        driver = PiperMotion(self.ro,self.cfg,self.bus.sdk)
        self.assertEqual(driver.blockers(),["speed_profile_unverified"])
        with self.assertRaisesRegex(ValueError,"physical_motion_not_ready"):
            GuardedCell(self.ro,driver,writable=True)

    def test_five_tools_si_conversion_and_feedback(self):
        s = self.session()
        self.assertEqual(set(s.call_tool("get_workcell")["motion_tools"]),
                         {"move_j","move_l","grip","stop_motion"})
        self.assertNotIn("look_at",s.registry.entries)
        report = s.call_tool("preview_motion",action="move_j",arm=OP,target=self.q.tolist())
        self.assertEqual(report["status"],"previewed")
        self.assertNotIn("ticket",report)
        self.assertFalse(self.sdk.mock_calls)
        r = s.call_tool("move_j",arm=OP,q=self.q.tolist())
        self.assertEqual(r["status"],"completed")
        self.sdk.MotionCtrl_2.assert_called_once_with(1,1,2,0)
        self.sdk.JointCtrl.assert_called_with(1000,60000,-45000,0,45000,0)
        g = s.call_tool("grip",arm=OP,width=.016)
        self.sdk.GripperCtrl_V3.assert_called_once_with(16000,100,1,0)
        self.assertEqual(g["actual"]["width"],.016)
        goal = self.ro.state(OBS).base_T_tcp.copy()
        goal[0,3] += .003
        r = s.call_tool("move_l",arm=OBS,base_T_tcp=goal.tolist())
        self.assertGreater(self.bus.sdk[OBS].JointCtrl.call_count,1)
        self.assertTrue(near(goal,np.array(r["actual"]["base_T_tcp"]),.00015))
        self.assertTrue(s.call_tool("stop_motion")["confirmed"])
        self.assertEqual(self.bus.halted,set(ADAPTERS))
        self.assertEqual(s.call_tool("get_workcell")["motion_tools"],[])
        with self.assertRaises(ToolError):
            s.call_tool("move_j",arm=OP,q=self.q.tolist())

    def test_rejected_targets_do_not_write(self):
        for args in [("move_j", OP, [99]*6, .4), ("move_j", OP, self.q, .01),
                     ("grip",OBS,.01,None), ("grip",OP,.04,None), ("grip",OP,.001,None),
                     ("move_l",OP, np.zeros((4,4)),.03),
                     ("move_l",OP, pose([2,2,2]),.03)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.cell.prepare(*args,False)
        self.assertFalse(self.sdk.mock_calls)

    def test_ticket_invalidation_and_expiry(self):
        ticket = self.ticket()
        self.cell.prepare("move_j",OP,self.q,.4,True)
        with self.assertRaises(RuntimeError):
            self.cell.commit(ticket)
        with patch("assembly.guarded.monotonic", side_effect=[0.,2.]):
            with self.assertRaises(RuntimeError):
                self.cell.commit(self.ticket())
        self.assertFalse(self.sdk.mock_calls)
        ticket = self.ticket()
        self.cell.commit(ticket)
        with self.assertRaises(RuntimeError):
            self.cell.commit(ticket)

    def test_drift_or_stale_feedback_blocks_send_and_latches(self):
        ticket = self.ticket()
        self.bus.q[OBS][0] += .1
        with self.assertRaisesRegex(RuntimeError,"drift"):
            self.cell.commit(ticket)
        self.sdk.JointCtrl.assert_not_called()
        self.assertEqual(self.bus.halted,set(ADAPTERS))
        self.assertFalse(self.cell.writable)

    def test_reject_old_or_overloaded_samples(self):
        self.bus.stale, self.bus.torque = .5, .3
        report = self.cell.prepare("move_j",OP,self.q,.4)
        self.assertIn("operator:stale_feedback",report["blockers"])
        self.assertIn("gripper_torque",report["blockers"])
        self.assertFalse(self.sdk.mock_calls)

    def test_fault_interrupts_without_retry(self):
        self.sdk.JointCtrl.side_effect = OSError("can_failure")
        with self.assertRaisesRegex(RuntimeError,"can_failure"):
            self.cell.commit(self.ticket())
        self.assertEqual(self.sdk.JointCtrl.call_count,1)
        self.assertEqual(self.bus.halted,set(ADAPTERS))
        self.assertFalse(self.cell.writable)

    def test_tcp_overspeed_interlocks_even_with_zero_in_batch_dq(self):
        self.bus.step = .01
        goal = self.ro.state(OP).base_T_tcp.copy()
        goal[0,3] += .003
        ticket = self.cell.prepare("move_l", OP, goal, .03, False)["ticket"]
        with self.assertRaisesRegex(RuntimeError,"tcp_speed_exceeded"):
            self.cell.commit(ticket)
        self.assertEqual(self.sdk.JointCtrl.call_count,1)
        self.assertEqual(self.bus.halted,set(ADAPTERS))

    def test_stop_does_not_claim_a_moving_gripper_is_stationary(self):
        read = self.bus.read
        def moving(roles):
            self.bus.width[OP] += .0004
            return read(roles)
        self.bus.read = moving
        report = self.session().stop_motion()
        self.assertFalse(report["confirmed"])
        self.assertFalse(report["arm_and_gripper_stable"][OP])
        self.sdk.GripperCtrl_V3.assert_not_called()

    def test_replayed_receipt_cannot_confirm_arrival(self):
        self.bus.step = .01
        previous = self.bus.read(tuple(ADAPTERS))
        self.sdk.JointCtrl.side_effect = lambda *args: setattr(self.bus,"read",lambda roles:previous)
        with patch.object(self.driver,"halt",return_value=dict(confirmed=False,errors=["offline"])):
            with self.assertRaisesRegex(RuntimeError,"replayed_feedback"):
                self.cell.commit(self.ticket())
        self.assertFalse(self.cell.writable)
        self.assertEqual(self.sdk.JointCtrl.call_count,1)

    def test_read_only_host_preview_never_opens_sdk(self):
        from tools.run_piper_real import _sample
        with patch("assembly.piper_host.PiperFeedback",return_value=self.bus), \
                patch("assembly.piper_host._writers") as sdk, open_station(preview=True) as cell:
            report = cell.prepare("move_j",OP,self.q,.4)
            self.assertEqual(report["status"],"previewed")
            self.assertFalse(cell.writable)
            sample = _sample(self.session(cell,False).motion)
            self.assertEqual(set(sample["states"]),set(ADAPTERS))
            self.assertTrue(all(r["status"]=="previewed" and "ticket" not in r
                                for r in sample["checks"].values()))
            sdk.assert_not_called()
            self.assertEqual(cell.describe()["motion_limits"]["operator_grip_m"],[0.,.070])

    def test_stop_reports_both_arms_on_one_failure(self):
        self.sdk.EmergencyStop.side_effect = OSError("disconnected")
        with patch.object(self.bus,"read",side_effect=TimeoutError("lost_feedback")):
            r = self.session().stop_motion()
        self.assertFalse(r["confirmed"])
        self.assertIn("dual_stop_unconfirmed",r["errors"])
        self.bus.sdk[OBS].EmergencyStop.assert_called_once_with(1)
        self.assertFalse(self.cell.writable)

    def test_stop_outside_operation_lock(self):
        started, resume = Event(), Event()
        original = self.bus.read
        def delayed(roles):
            if self.sdk.JointCtrl.called and not started.is_set():
                started.set()
                resume.wait(2.)
            return original(roles)
        self.bus.read = delayed
        s = self.session()
        errors = []
        def run():
            try:
                s.call_tool("move_j",arm=OP,q=self.q.tolist())
            except ToolError as exc:
                errors.append(str(exc))
        worker = Thread(target=run)
        worker.start()
        try:
            self.assertTrue(started.wait(2.))
            self.assertTrue(s.stop_motion()["confirmed"])
        finally:
            resume.set()
            worker.join(2.)
        self.assertFalse(worker.is_alive())
        self.assertTrue(errors)
        self.assertEqual(self.sdk.JointCtrl.call_count,1)

    def test_geometric_limits(self):
        self.driver.geometry.boxes[OP] = [[0.,0.,0.],[.01,.01,.01]]
        with self.assertRaisesRegex(ValueError,"outside_workspace"):
            self.ticket()
        self.driver.geometry.boxes[OP] = self.cfg["workspace_in_operator_m"][OP]
        self.driver.geometry.bases[OBS] = np.eye(4)
        with self.assertRaisesRegex(ValueError,"link_clearance"):
            self.ticket()
        self.assertFalse(self.sdk.mock_calls)
