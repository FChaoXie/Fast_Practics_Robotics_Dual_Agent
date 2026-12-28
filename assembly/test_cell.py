"""Offline validation only. Direct scene access here never supplies an action or observation."""
import unittest
import numpy as np
import mujoco as mj
from .backend import Engine
from .client import Sim
from .demo import patches


class Checks(unittest.TestCase):
    def test_registration(self):
        with Sim('peg') as cell:
            views = cell.capture()
            self.assertEqual(set(views),{'main','left_wrist','right_wrist'})
            self.assertEqual(len({f.stamp for f in views.values()}),1)
            self.assertFalse(hasattr(cell,'model'))
            with self.assertRaises(RuntimeError):
                cell._call('object_pose')
            with self.assertRaises(RuntimeError):
                cell.move_j('operator',[9]*6)
            self.assertEqual(len(patches(views,'peg')),2)
            for f in views.values():
                f.rgbd().check(True)
                self.assertEqual(f.depth_m.shape,(800,1280))
                v,u = np.argwhere(f.depth_m>0)[1000]
                np.testing.assert_allclose(f.project(f.point(u,v)),[u,v],atol=1e-5)
            q = cell.state('observer').q
            q[0]+=.12
            moved = cell.move_j('observer',q)
            np.testing.assert_allclose(moved.q,q,atol=.002)
            after = cell.capture()
            for name in ('main','left_wrist'):
                np.testing.assert_allclose(views[name].operator_T_camera,after[name].operator_T_camera,atol=1e-5)
            self.assertGreater(np.linalg.norm(views['right_wrist'].operator_T_camera[:3,3]-
                                              after['right_wrist'].operator_T_camera[:3,3]),.01)
            self.assertFalse(np.array_equal(after['right_wrist'].rgb,views['right_wrist'].rgb))

    def test_fk_and_linear(self):
        e = Engine('ram',noise=False)
        self.addCleanup(e.close)
        goal = e.state('operator').base_T_tcp.copy()
        goal[2,3] -= .01
        np.testing.assert_allclose(e.move_l('operator',goal).base_T_tcp,goal,atol=1e-4)
        self.assertAlmostEqual(e.grip('operator',.014).width,.014,places=4)
        fs=e.capture()
        for name,f in fs.items():
            cam=e.d.camera(name)
            np.testing.assert_allclose(f.operator_T_camera[:3,3],cam.xpos,atol=1e-7)
            np.testing.assert_allclose(f.operator_T_camera[:3,:3] @ np.diag([1,-1,-1]),
                                       cam.xmat.reshape(3,3),atol=1e-7)

    def test_passive_fit_and_rejection(self):
        # Independent fixture gauge: release under gravity, then let the solver settle.
        for task in ('peg','lpeg','ram'):
            e = Engine(task,jitter=0)
            self.addCleanup(e.close)
            d,m = e.d,e.m
            self.assertEqual(m.neq,0)
            self.assertEqual(m.nu,16)
            for offset in (0.,.003):
                ram = task=='ram'
                z = .027 if ram else .045
                d.qpos[-7:] = [.331,.054+offset,z,1,0,0,0]
                d.qvel[-6:] = 0
                d.qacc_warmstart[:] = 0
                mj.mj_forward(m,d)
                e.advance(.15)
                actual = d.qpos[-5]
                print(task,'offset mm',1000*offset,'settled height mm',round(actual*1000,4))
                if not offset:
                    self.assertAlmostEqual(actual,.0195 if ram else .022,delta=.00005)
                else:
                    self.assertGreater(actual,.022 if ram else .032)
                    self.assertLess(actual,z+.001)

    def test_sensor_only_cycle(self):
        # Nothing from the evaluator is passed to the controller.
        from .demo import attempt
        for task in ('ram','peg'):
            e = Engine(task,clearance_mm=1)
            self.addCleanup(e.close)
            stages = []
            attempt(e,task,e.capture(),stages.append)
            self.assertEqual(stages,['lift','above','released'])
            self.assertAlmostEqual(e.d.qpos[-5],.0195 if task=='ram' else .022,delta=.0001)
            self.assertLess(np.linalg.norm(e.d.qpos[-7:-5]-e.d.body('fixture').xpos[:2]),.0006)
            self.assertGreater(abs(e.d.qpos[-4]),.999)
            print(task, 'post-release z mm', round(e.d.qpos[-5]*1000,4))

    def test_hole_gauge(self):
        e = Engine('peg',jitter=0)
        self.addCleanup(e.close)
        for offset,inside in ((.00004,True),(.00006,False)):
            e.d.qpos[-7:] = [.331+offset,.054,.033,1,0,0,0]
            mj.mj_forward(e.m,e.d)
            self.assertEqual(e.d.ncon==0,inside)


if __name__=='__main__':
    unittest.main()
