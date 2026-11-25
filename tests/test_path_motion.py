"""离线规划、通信故障与界面回归；绝不构造真实Bus。"""
import dataclasses
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import initialize_robot as init
import path_motion as pm
import cart_motion as cm
import gait_motion as gm


class JointDirectionTests(unittest.TestCase):
    """独立矩阵核对用户指定方向；不启动控制器、仿真或串口。"""
    def setUp(self):
        self.model = cm.Kinematics()
        self.p = json.loads((pm.ROOT/'matlab_sim/data/four_leg_mdh.json').read_text(encoding='utf-8'))

    @staticmethod
    def rotation(axis, angle):
        c, s = np.cos(angle), np.sin(angle)
        r = np.eye(4)
        r[:3, :3] = ([[1, 0, 0], [0, c, -s], [0, s, c]] if axis == 'x'
                     else [[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return r

    def frames(self, leg, q):
        p = self.p
        t = self.rotation('z', np.deg2rad(p['mount_yaw_deg'][leg])) @ self.rotation('x', np.pi)
        t[:3, 3] = p['hip_positions_mm'][leg]
        frames = [t.copy()]
        for j in range(4):
            a, d = np.eye(4), np.eye(4)
            a[0, 3], d[2, 3] = p['mdh_a_mm'][j], p['mdh_d_mm'][j]
            theta = p['mdh_joint_sign'][j]*q[j]+p['mdh_theta_offset_deg'][j]
            t = (t @ self.rotation('x', np.deg2rad(p['mdh_alpha_deg'][j])) @ a
                 @ self.rotation('z', np.deg2rad(theta)) @ d)
            frames.append(t.copy())
        tool = np.eye(4)
        tool[:3, 3] = p['tool_translation_mm']
        tool[:3, :3] = p['tool_rotation_matrix']
        frames.append(t @ tool)
        return frames

    def test_measured_physical_center_distances_and_nominal_floor(self):
        for leg in range(4):
            for q in ([0,0,0,0],[20,-40,65,90]):
                f=self.frames(leg,q)
                j3=f[3][:3,3]-10*f[3][:3,2]
                self.assertAlmostEqual(np.linalg.norm(j3-f[2][:3,3]),90.5)
                self.assertAlmostEqual(np.linalg.norm(f[4][:3,3]-j3),72.)
                self.assertAlmostEqual(np.linalg.norm(f[5][:3,3]-f[4][:3,3]),172.)
        zero=self.model.fk(1,np.zeros(4))[2]
        self.assertAlmostEqual(zero-60,cm.cart_defaults('rod_task')['ground_z_mm'])
        self.assertAlmostEqual(zero,self.p['planar_motion']['ground_z_mm'])
        # At the current shifted X580 / rod Z180 the shorter arm cannot reach.
        self.assertFalse(self.model.ik_candidates(1,np.array([580.,144.,180.]),np.zeros(4),
                         np.full(4,-360.),np.full(4,360.)))

    def test_four_leg_encoder_polarity_round_trip(self):
        expected = np.ones((4, 4))
        expected[:, 1] = -1
        np.testing.assert_array_equal(self.model.encoder_sign, expected)
        for k, ids in enumerate(init.LEGS.values()):
            targets = dict(init.TARGETS)
            targets[ids[1]] -= 16
            targets[ids[2]] += 16
            np.testing.assert_allclose(self.model.angles(targets)[k, 1:3], [1.40625, 1.40625])
            q = self.model.angles(targets)[k]
            restored = np.rint(self.model.zero[k]+self.model.encoder_sign[k]*q/pm.TICK_DEG).astype(int)
            np.testing.assert_array_equal(restored, [targets[i] for i in ids])
        for q3, tick in ((30., 2389), (-30., 1707), (0., 2048)):
            targets = dict(init.TARGETS)
            targets[8] = round(self.model.zero[1, 2]+self.model.encoder_sign[1, 2]*q3/pm.TICK_DEG)
            self.assertEqual(targets[8], tick)
            self.assertAlmostEqual(self.model.angles(targets)[1, 2], q3, delta=pm.TICK_DEG/2)
        bounds = np.sort(self.model.encoder_sign[1, 2]*(np.array([1240, 3071])-2048)*pm.TICK_DEG)
        np.testing.assert_allclose(bounds, [-71.015625, 89.912109375])

    def test_zero_axes_preserved_and_q1_q4_clockwise(self):
        for k, phi in enumerate(self.p['mount_yaw_deg']):
            angle = np.deg2rad(phi)
            u, v, down = np.array([np.cos(angle), np.sin(angle), 0]), np.array([-np.sin(angle), np.cos(angle), 0]), np.array([0, 0, -1])
            zero = self.frames(k, np.zeros(4))
            for j, axes in ((2, [down, -u, v]), (3, [u, down, v]), (4, [-u, v, down]), (5, [u, down, v])):
                np.testing.assert_allclose(zero[j][:3, :3], np.column_stack(axes), atol=1e-12)
            q1 = self.frames(k, [10, 0, 0, 0])
            radial = q1[2][:3, 3]-q1[1][:3, 3]
            np.testing.assert_allclose(radial, 97*np.array([np.cos(angle-np.deg2rad(10)), np.sin(angle-np.deg2rad(10)), 0]), atol=1e-10)
            q4 = self.frames(k, [0, 0, 0, 10])
            np.testing.assert_allclose(q4[-1][:3, :3], self.rotation('z', np.deg2rad(-10))[:3, :3] @ zero[-1][:3, :3], atol=1e-12)
            np.testing.assert_allclose(q4[-1][:3, 3], zero[-1][:3, 3], atol=1e-12)

    def test_fk_and_ik_match_independent_mdh_with_continuous_turns(self):
        for k in range(4):
            for q in (np.array([20., 25., -50., 90.]), np.array([725., 25., -50., 450.])):
                tcp = self.frames(k, q)[-1][:3, 3]
                np.testing.assert_allclose(self.model.fk_pose(k, q), self.frames(k, q)[-1], atol=1e-9)
                np.testing.assert_allclose(self.model.fk(k, q), tcp, atol=1e-9)
                result = self.model.ik(k, tcp, q, q, q)
                np.testing.assert_allclose(result, q, atol=1e-7)
                spun = q.copy(); spun[3] += 73
                np.testing.assert_allclose(self.frames(k, spun)[-1][:3, 3], tcp, atol=1e-9)

    def test_steering_negates_joint_angle_not_mount_angle(self):
        cfg = pm.settings()
        np.testing.assert_allclose(pm.rolling_headings(np.zeros(4), cfg), (cfg.phi+180)%360-180)
        for heading in (0, 90, -90, 180):
            q4 = pm.steering_targets(np.deg2rad(heading), np.zeros(4), cfg)
            np.testing.assert_allclose((cfg.phi-q4-heading+180)%360-180, 0, atol=1e-10)
            np.testing.assert_allclose((pm.rolling_headings(q4, cfg)-heading+180)%360-180, 0, atol=1e-10)
        self.assertEqual(pm.steering_increment(np.deg2rad(20), cfg), -20)

    def test_tcp_yz_swap_and_forward_axis_in_both_tasks(self):
        cfg = pm.settings()
        rotation = np.array(self.p['tool_rotation_matrix'])
        np.testing.assert_array_equal(rotation.T @ rotation, np.eye(3))
        self.assertAlmostEqual(np.linalg.det(rotation), 1.)
        for k in range(4):
            for q in ([0, 0, 0, 0], [20, 25, -50, 90], [725, -35, 70, 450]):
                frames = self.frames(k, q)
                old_axes, new_axes = frames[4][:3, :3], frames[5][:3, :3]
                np.testing.assert_allclose(new_axes, old_axes[:, [0, 2, 1]]*[-1, 1, 1], atol=1e-12)
                np.testing.assert_allclose(frames[5][:3, 3], frames[4][:3, 3]+172*old_axes[:, 2], atol=1e-10)
                np.testing.assert_allclose(self.model.fk_pose(k, q), frames[5], atol=1e-9)
            for heading in (0, 90, -90, 180):
                q4 = pm.steering_targets(np.deg2rad(heading), np.zeros(4), cfg)[k]
                pose = self.model.fk_pose(k, [0, 0, 0, q4])
                np.testing.assert_allclose(pose[:3, 0], [np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading)), 0], atol=1e-12)
                np.testing.assert_allclose(pose[:3, 1], [0, 0, -1], atol=1e-12)


class CartIKBranchTests(unittest.TestCase):
    """固定输入的逆解/限位计算回归，不启动控制器或运动仿真。"""
    def setUp(self):
        self.model = cm.Kinematics()
        self.start = np.array([0., 0., 0., 360.])
        # 2026-10-25实测L2限位；J4保留已存在的连续圈数。
        raw = np.array([[1039, 929, 1240, -1048575], [3106, 3270, 3071, 1048575]])
        self.lower, self.upper = np.sort(
            (raw-self.model.zero[1])*self.model.encoder_sign[1]*pm.TICK_DEG, axis=0)
        foot = self.model.fk(1, self.start)
        grip = np.array([620., 90., -159.5])
        direction = foot-grip
        direction[1] = 0
        direction /= np.linalg.norm(direction)
        near, end = grip+100*direction, grip+50*direction
        # 两段同一分支，保留开爪处的公共连接点。
        self.points = np.vstack((np.linspace(foot, near, 401), np.linspace(near, end, 101)[1:]))

    def test_whole_path_avoids_greedy_limit_dead_end(self):
        previous = self.start
        jumped = False
        for point in self.points:
            q = self.model.ik(1, point, previous, self.lower, self.upper)
            if np.max(abs(q-previous)) > 15:
                jumped = True
                break
            previous = q
        self.assertTrue(jumped, '记录中的逐点最近解应能复现分支跳变')
        path = self.model.ik_path(1, self.points, self.start, self.lower, self.upper)
        np.testing.assert_allclose(path[0], self.start)
        self.assertTrue(np.all(path >= self.lower) and np.all(path <= self.upper))
        self.assertLessEqual(float(np.max(abs(np.diff(path, axis=0)))), 15)
        np.testing.assert_array_equal(path[:, 3], np.full(len(path), 360.))
        self.assertTrue(np.all(path[:, 2] >= -1e-7))
        for q, point in zip(path, self.points):
            np.testing.assert_allclose(self.model.fk(1, q), point, atol=1e-6)

    def test_rejects_when_all_fixed_branches_fail_limits(self):
        upper = self.upper.copy()
        upper[2] = 0  # 关闭能贯穿的正肘分支，剩余分支会碰到J2上限。
        with self.assertRaisesRegex(ValueError, '未找到可贯穿'):
            self.model.ik_path(1, self.points, self.start, self.lower, upper)

    def test_large_sample_jump_is_not_accepted(self):
        with self.assertRaisesRegex(ValueError, '相邻目标变化'):
            self.model.ik_path(1, self.points[[0, -1]], self.start, self.lower, self.upper)

    def test_start_must_match_supplied_posture(self):
        points = self.points.copy()
        points[0, 0] += 1
        with self.assertRaisesRegex(ValueError, '起点与当前姿态'):
            self.model.ik_path(1, points, self.start, self.lower, self.upper)


class CartDownwardGraspTests(unittest.TestCase):
    """只检查实际限位下的路径数学和几何判据，不运行控制器或运动仿真。"""
    @classmethod
    def setUpClass(cls):
        cls.model = cm.Kinematics()
        cls.config = cm.cart_defaults()
        cls.initial = dict(init.TARGETS)
        cls.initial.update(zip(init.WHEEL_IDS, (1509, 992, 1374, 3385, 3156, 719, 302, 18)))
        cls.rows = {i: dict(min=0, max=4095, mode=cm.CART_OPERATING_MODES[i]) for i in init.ALL_IDS}
        for leg in init.LEGS.values():
            for i, limits in zip(leg[:3], ((1039, 3106), (929, 3223), (1240, 3071))):
                cls.rows[i].update(min=limits[0], max=limits[1])
        cls.rows[7]['max'] = 3270
        cls.stages = cm.build_plan(cls.config, cls.initial, cls.rows, cls.model)

    def test_height_units_stage_order_and_continuity(self):
        self.assertEqual(cm.handle_axis_z(self.config), -157.)
        self.assertEqual([s.kind for s in self.stages],
                         ['lift', 'approach', 'open', 'insert']*2+['steer', 'push'])
        previous = self.initial
        for stage in self.stages:
            self.assertEqual(stage.sample(0), previous)
            for t in np.linspace(0, stage.duration, 51):
                target = stage.sample(t)
                for i in init.ALL_IDS:
                    lo, hi = init.initialization_bounds(i, self.rows[i])
                    self.assertTrue(lo <= target[i] <= hi)
                if stage.kind == 'lift':
                    point = self.model.fk(stage.leg, self.model.angles(target)[stage.leg])
                    self.assertGreaterEqual(cm.rod_distance(point, self.config), 99.)
            previous = stage.goal
        for stage in self.stages:
            if stage.kind == 'approach':
                self.assertAlmostEqual(stage.tcp_goal[2]-self.config['ground_z_mm'], 395.)
            if stage.kind == 'insert':
                start = self.model.fk(stage.leg, self.model.angles(stage.sample(0))[stage.leg])
                self.assertGreater(start[2], stage.tcp_goal[2])
                self.assertAlmostEqual(stage.tcp_goal[2]-self.config['ground_z_mm'], 345.)
                g = cm.capture_geometry(self.model, stage.leg, self.model.angles(stage.goal)[stage.leg], self.config, 60.)
                self.assertTrue(g['ok'])
                self.assertGreater(g['handle_tcp_mm'][0], 0.)

    def test_wrong_semicircle_and_below_handle_are_rejected(self):
        stage = next(s for s in self.stages if s.kind == 'insert')
        q = self.model.angles(stage.goal)[stage.leg]
        wrong = q.copy(); wrong[3] -= 180
        self.assertFalse(cm.capture_geometry(self.model, stage.leg, wrong, self.config, 60.)['ok'])
        below_config = dict(self.config, handle_axis_height_mm=355.)
        self.assertFalse(cm.capture_geometry(self.model, stage.leg, q, below_config, 60.)['ok'])
        controller = object.__new__(cm.CartController)
        controller.model, controller.config = self.model, self.config
        controller.io = SimpleNamespace(cfg=SimpleNamespace(radius=60.))
        feedback = {i: dict(position=v) for i, v in stage.goal.items()}
        self.assertTrue(controller.endpoint_ok(stage, feedback))
        j4 = tuple(init.LEGS.values())[stage.leg][3]
        feedback[j4]['position'] -= 2048
        self.assertFalse(controller.endpoint_ok(stage, feedback))


class GaitPlanningTests(unittest.TestCase):
    """纯数学规划回归：不构造通信对象或运行运动仿真。"""
    def setUp(self):
        self.model = cm.Kinematics()
        self.initial = dict(init.TARGETS)
        self.initial.update(zip(init.WHEEL_IDS, (9701, -3105, -6818, 7481, 7252, -3377, 8494, -4078)))
        # 保留不同J4连续圈数，轮爪值及限位来自已记录的实机配置。
        for k, i in enumerate(init.J4_IDS):
            self.initial[i] += (k-2)*4096
        self.rows = {i: dict(min=0, max=4095, mode=gm.GAIT_OPERATING_MODES[i]) for i in init.ALL_IDS}
        for leg in init.LEGS.values():
            for i, bounds in zip(leg[:3], ((1039, 3106), (929, 3223), (1240, 3071))):
                self.rows[i].update(min=bounds[0], max=bounds[1])
        self.rows[7]['max'] = 3270

    def test_diagonal_ground_anchors_lift_and_step(self):
        nominal = np.array([self.model.fk(k, q) for k, q in enumerate(self.model.angles(self.initial))])
        config = dict(gm.DEFAULTS, crouch_mm=1., cycles=2)
        points, cuts = gm.foot_path(config, nominal)
        np.testing.assert_allclose(points[0], nominal)
        np.testing.assert_allclose(points[-1], nominal+[0., 0., 1.])
        for phase, (start, end) in enumerate(zip(cuts[:-1], cuts[1:])):
            swing = list(gm.DIAGONAL_PAIRS[phase % 2])
            support = list(gm.DIAGONAL_PAIRS[1-phase % 2])
            u = np.linspace(0., 1., end-start+1)
            body_x = config['stride_mm']/2*(phase+gm.smooth_step(u))
            world_x = points[start:end+1, :, 0]+body_x[:, None]
            # 支撑脚地面坐标固定，摆动两脚地面前进20 mm；不是锁死关节。
            np.testing.assert_allclose(world_x[:, support],
                                       np.broadcast_to(world_x[0, support], (len(u), 2)))
            np.testing.assert_allclose(world_x[-1, swing]-world_x[0, swing], 20.)
            lift = points[start:end+1, :, 2]-nominal[:, 2]-1.
            np.testing.assert_allclose(lift[:, support], 0.)
            np.testing.assert_allclose(lift[len(u)//2, swing], 50.)
            np.testing.assert_allclose(lift[[0, -1]], 0.)
            np.testing.assert_allclose(points[start:end+1, :, 1],
                                       np.broadcast_to(nominal[:, 1], (len(u), 4)))
        np.testing.assert_allclose(points[cuts[-1], :, 0]+40.-nominal[:, 0], 40.)

    def test_full_plan_limits_timing_and_held_continuous_values(self):
        stages = gm.build_gait_plan(gm.DEFAULTS, self.initial, self.rows, self.model)
        self.assertEqual(len(stages), 5)
        self.assertEqual(stages[0].kind, 'align')
        self.assertEqual(stages[1].kind, 'open')
        self.assertEqual(stages[2].geometry_config['crouch_mm'], 1.)
        opened = {i: self.initial[i]+math.floor(55/pm.TICK_DEG) for i in init.WHEEL_IDS}
        previous = self.initial
        for index, stage in enumerate(stages):
            self.assertEqual(stage.sample(0), previous)
            speed = 2*cm.HALF_SPEED if stage.kind == 'open' else cm.JOINT_SPEED*gm.GAIT_SPEED_SCALE
            accel = cm.JOINT_ACCEL*.5*(4 if stage.kind == 'open' else gm.GAIT_SPEED_SCALE**2)
            for curve in stage.curves:
                self.assertLessEqual(pm.derivative_max(curve, 1)*pm.TICK_DEG/stage.duration, speed+1e-8)
                self.assertLessEqual(pm.derivative_max(curve, 2)*pm.TICK_DEG/stage.duration**2, accel+1e-8)
            for t in np.linspace(0, stage.duration, 101):
                target = stage.sample(t)
                if index >= 2:
                    for i in init.WHEEL_IDS:
                        self.assertEqual(target[i], opened[i])
                if index >= 1:
                    for k, q in enumerate(self.model.angles(target)):
                        axis = self.model.fk_pose(k, q)[:3, 0]
                        self.assertGreater(axis[0], 0.)
                        self.assertLess(abs(math.degrees(math.atan2(axis[1], axis[0]))), 1.)
                for i in init.ALL_IDS:
                    lo, hi = init.initialization_bounds(i, self.rows[i])
                    self.assertTrue(lo <= target[i] <= hi)
            previous = stage.goal
        for i in init.J4_IDS:
            self.assertLessEqual(abs(stages[0].goal[i]-self.initial[i]), 2048)

    def test_explicit_zero_crouch_path_rejected_without_auto_search(self):
        with self.assertRaises(ValueError):
            gm._build_gait_plan(gm.DEFAULTS, self.initial, self.rows, self.model)

    def test_phase_end_requires_heading_as_well_as_position(self):
        stages = gm.build_gait_plan(gm.DEFAULTS, self.initial, self.rows, self.model)
        controller = object.__new__(gm.GaitController)
        controller.model = self.model
        stage = stages[-1]
        rows = {i: dict(position=p) for i, p in stage.goal.items()}
        self.assertTrue(controller.endpoint_ok(stage, rows))
        rows[init.J4_IDS[0]]['position'] += 200
        result = controller.endpoint_status(stage, rows)
        self.assertLess(result['error_mm'], 3.)
        self.assertFalse(result['heading_ok'])
        self.assertFalse(result['ok'])

    def test_device_limit_and_mode_failures_rejected(self):
        self.rows[0].update(min=self.initial[0], max=self.initial[0])
        with self.assertRaises(ValueError):
            gm.build_gait_plan(gm.DEFAULTS, self.initial, self.rows, self.model)
        self.rows[0]['mode'] = 4
        with self.assertRaisesRegex(ValueError, '模式'):
            gm.build_gait_plan(gm.DEFAULTS, self.initial, self.rows, self.model)

    def test_invalid_parameters_rejected_before_connection(self):
        for changes in ({'cycles': 1.5}, {'lift_mm': float('nan')}, {'period_s': 2.01},
                        {'stride_mm': 0}, {'cycles': 20, 'period_s': 30, 'dt_s': .005}):
            with self.assertRaises(ValueError):
                gm.validate_config(dict(gm.DEFAULTS, **changes))

    def test_gait_tcp_stays_strict_cart_accepts_20mm_and_checks_capture(self):
        controller = object.__new__(gm.GaitController)
        controller.model = self.model
        nominal = np.array([self.model.fk(k, q) for k, q in enumerate(self.model.angles(self.initial))])
        rows = {i: dict(position=p) for i, p in self.initial.items()}
        stage = SimpleNamespace(tcp_goal=nominal)
        self.assertTrue(controller.endpoint_ok(stage, rows))
        for leg in init.LEGS.values():
            rows[leg[2]]['position'] += 50
            self.assertFalse(controller.endpoint_ok(stage, rows))
            rows[leg[2]]['position'] -= 50
        cart = object.__new__(cm.CartController)
        cart.model = self.model
        cart.config = cm.cart_defaults()
        self.assertTrue(cart.endpoint_ok(SimpleNamespace(tcp_goal=None), rows))
        self.assertTrue(cart.endpoint_ok(SimpleNamespace(tcp_goal=nominal[1], leg=1, kind='lift', geometry_config=None), rows))
        for error in (4., 13.4, 20.):
            self.assertTrue(cart.endpoint_ok(SimpleNamespace(tcp_goal=nominal[1]+[error, 0, 0], leg=1, kind='lift', geometry_config=None), rows))
        self.assertFalse(cart.endpoint_ok(SimpleNamespace(tcp_goal=nominal[1]+[20.01, 0, 0], leg=1, kind='lift', geometry_config=None), rows))
        cart.config = cm.cart_defaults()
        cart.config.update(near_handle_x_mm=nominal[1, 0]+70, center_y_mm=nominal[1, 1],
                           ground_z_mm=nominal[1, 2]-cart.config['handle_axis_height_mm'])
        cart.io = SimpleNamespace(cfg=SimpleNamespace(radius=60.))
        status = cart.endpoint_status(SimpleNamespace(tcp_goal=nominal[1], leg=1, kind='insert', geometry_config=None), rows)
        self.assertEqual(status['error_mm'], 0.)
        self.assertFalse(status['capture_ok'])
        self.assertFalse(status['ok'])


class AsyncLogTests(unittest.TestCase):
    """注入磁盘阻塞/失败，仅验证日志线程；不连接设备或模拟运动。"""
    def test_blocked_disk_does_not_block_producer_and_close_drains_in_order(self):
        entered, release = threading.Event(), threading.Event()
        file = Mock()
        def write(text):
            entered.set()
            if not release.wait(2):
                raise TimeoutError('test disk gate')
            return len(text)
        file.write.side_effect = write
        log = cm.AsyncTextLog(SimpleNamespace(open=lambda *a, **kw: file))
        try:
            log.write('first\n')
            self.assertTrue(entered.wait(1))
            log.write('second\n')
            log.flush()
            self.assertEqual(log.pending.qsize(), 2)
        finally:
            release.set()
            log.close()
        self.assertEqual([c.args[0] for c in file.write.call_args_list], ['first\n', 'second\n'])
        file.flush.assert_called_once()
        file.close.assert_called_once()

    def test_disk_failure_is_visible_to_producer_and_close(self):
        file = Mock()
        file.write.side_effect = OSError('disk unavailable')
        log = cm.AsyncTextLog(SimpleNamespace(open=lambda *a, **kw: file))
        log.write('record')
        log.worker.join(timeout=1)
        self.assertFalse(log.worker.is_alive())
        with self.assertRaisesRegex(RuntimeError, '后台日志写入失败'):
            log.write('next')
        with self.assertRaisesRegex(RuntimeError, '后台日志写入失败'):
            log.close()

    def test_queue_full_is_reported_without_discarding_accepted_records(self):
        entered, release = threading.Event(), threading.Event()
        file = Mock()
        def write(text):
            entered.set()
            if not release.wait(2):
                raise TimeoutError('test disk gate')
        file.write.side_effect = write
        log = cm.AsyncTextLog(SimpleNamespace(open=lambda *a, **kw: file), capacity=1)
        try:
            log.write('first')
            self.assertTrue(entered.wait(1))
            log.write('second')
            with self.assertRaisesRegex(RuntimeError, '队列上限'):
                log.write('third')
        finally:
            release.set()
            log.close()
        self.assertEqual([c.args[0] for c in file.write.call_args_list], ['first', 'second'])


class CartCycleGuardTests(unittest.TestCase):
    """只测控制周期状态机；不连接设备、不运行轨迹仿真。"""
    def test_single_delay_requires_three_fresh_cycles(self):
        guard = cm.CartCycleGuard()
        self.assertTrue(guard.observe(1., .1))
        self.assertFalse(guard.observe(1.406, .406))
        for now in (1.506, 1.606, 1.706):
            self.assertFalse(guard.observe(now, .1))
        self.assertFalse(guard.holding)
        self.assertTrue(guard.observe(1.806, .1))

    def test_repeated_delays_abort_and_reset_recovery_count(self):
        guard = cm.CartCycleGuard()
        self.assertFalse(guard.observe(1., .4))
        guard.observe(1.1, .1)
        guard.observe(1.2, .1)
        self.assertFalse(guard.observe(1.6, .4))
        self.assertEqual(guard.stable, 0)
        with self.assertRaisesRegex(RuntimeError, '累计3次'):
            guard.observe(2., .4)

    def test_severe_delay_aborts_at_boundary(self):
        guard = cm.CartCycleGuard()
        self.assertTrue(guard.observe(1., .3))
        with self.assertRaisesRegex(RuntimeError, '严重超时'):
            guard.observe(1.75, .75)

    def test_old_delays_expire(self):
        guard = cm.CartCycleGuard()
        guard.observe(1., .4)
        guard.observe(2., .4)
        self.assertFalse(guard.observe(12.1, .4))
        self.assertEqual(len(guard.delays), 1)


class CartOpeningPhaseTests(unittest.TestCase):
    """开爪实测误差的静态判据回归，不启动控制循环或串口。"""
    def setUp(self):
        self.initial = {i: 2048 for i in cm.IDS}
        self.targets = dict(self.initial)
        self.targets.update({10: 2218, 11: 2218})
        self.rows = {i: dict(position=self.targets[i], torque=1, error=0,
                             mode=cm.CART_OPERATING_MODES[i], drive=0, watchdog=50,
                             min=0, max=4095) for i in cm.IDS}
        self.stage = SimpleNamespace(kind='open', leg=1, active=(10, 11))
        self.controller = object.__new__(cm.CartController)
        self.controller.released_ids = set()
        self.controller.io = SimpleNamespace(operating_modes=cm.CART_OPERATING_MODES,
                                             initial_rows=self.rows)

    def test_rod_120_degree_opening_is_l2_only_and_rotation_is_closed(self):
        self.controller.opening_limits_by_leg = {'L2':120.}
        c = cm.cart_defaults('rod_task')
        for phase in ('rotated', 'opened', 'rotated', 'restored'):
            offsets = cm.rod_wheel_offsets(c,phase)
            for i in (10,11):
                self.targets[i] = self.initial[i]+round(offsets[i]/cm.TICK_DEG)
                self.rows[i]['position'] = self.targets[i]
            self.controller.check(self.rows,self.targets,self.initial,self.stage)
        for i in (4,5):
            self.targets[i] = self.initial[i]+round(60/cm.TICK_DEG)
            self.rows[i]['position'] = self.targets[i]
        with self.assertRaisesRegex(RuntimeError,'L1推车开合相位异常'):
            self.controller.check(self.rows,self.targets,self.initial,self.stage)
        # Existing gait-specific limits remain independent from this L2 override.
        self.controller.max_opening_deg = 120.
        self.controller.check(self.rows,self.targets,self.initial,self.stage)

    def test_recorded_rotation_lag_has_motion_margin_but_must_settle(self):
        self.targets.update({10:self.initial[10]-624,11:self.initial[11]+624})
        for i in self.rows:
            self.rows[i]['position'] = self.targets[i]
        self.rows[10]['position'] += 6
        self.rows[11]['position'] -= 23
        stage = SimpleNamespace(kind='rod_rotate',leg=1,active=(10,11),goal=self.targets,tcp_goal=None)
        self.controller.check(self.rows,self.targets,self.initial,stage)
        self.assertFalse(self.controller.endpoint_status(stage,self.rows)['ok'])
        self.rows[11]['position'] += 1
        self.assertTrue(self.controller.endpoint_status(stage,self.rows)['ok'])
        self.rows[11]['position'] -= 1
        with self.assertRaisesRegex(RuntimeError,'L2推车开合相位异常'):
            self.controller.check(self.rows,self.targets,self.initial,None)
        for kind in ('rod_rotate','rod_restore'):
            stage.kind = kind
            for sign in (-1,1):
                self.rows[10]['position'] = self.targets[10]+sign*22
                self.rows[11]['position'] = self.targets[11]+sign*23
                self.controller.check(self.rows,self.targets,self.initial,stage)
                self.rows[11]['position'] += sign
                with self.assertRaisesRegex(RuntimeError,'L2推车开合相位异常'):
                    self.controller.check(self.rows,self.targets,self.initial,stage)

    def test_rod_open_recorded_static_midpath_residual_can_resume_with_lead_guard(self):
        self.controller.config = cm.cart_defaults('rod_task')
        targets = {4:1123,5:2654}
        rows = {i:dict(position=targets[i]-18,velocity=0,velocity_trajectory=0,
                       position_trajectory=targets[i],device_goal=targets[i]) for i in targets}
        stage = SimpleNamespace(kind='open',leg=0,active=(4,5),goal={4:1168,5:2699})
        normal = (48,44)
        self.assertEqual(cm.opening_phase_error(stage,rows,targets),36)
        self.assertEqual(self.controller.opening_follow_thresholds(stage,rows,targets),(56,55))
        # Small next targets fit; sending the final targets directly is still rejected.
        self.assertLessEqual(cm.opening_phase_error(stage,rows,{4:1125,5:2656}),cm.OPEN_PHASE_LEAD_TICKS)
        self.assertGreater(cm.opening_phase_error(stage,rows,stage.goal),cm.OPEN_PHASE_LEAD_TICKS)
        for key,value in (('velocity',1),('velocity_trajectory',1),('position_trajectory',1122),('device_goal',1122)):
            old=rows[4][key];rows[4][key]=value
            self.assertEqual(self.controller.opening_follow_thresholds(stage,rows,targets),normal)
            rows[4][key]=old
        rows[4]['position']=targets[4]-35
        rows[5]['position']=targets[5]+1
        self.assertEqual(self.controller.opening_follow_thresholds(stage,rows,targets),normal)
        for i in targets:
            targets[i]=stage.goal[i]
            rows[i].update(position=targets[i]-22,device_goal=targets[i],position_trajectory=targets[i])
        self.assertEqual(self.controller.opening_follow_thresholds(stage,rows,targets),(57,56))
        stage.kind='rod_close'
        self.assertEqual(self.controller.opening_follow_thresholds(stage,rows,targets),normal)

    def test_recorded_42_tick_residual_has_room_for_small_candidate(self):
        self.controller.config=cm.cart_defaults('rod_task')
        targets={4:1153,5:2684}
        rows={i:dict(position=targets[i]-21,velocity=0,velocity_trajectory=0,
                     device_goal=targets[i],position_trajectory=targets[i]) for i in targets}
        stage=SimpleNamespace(kind='open',leg=0,active=(4,5),goal={4:1168,5:2699})
        self.assertEqual(cm.opening_phase_error(stage,rows,targets),42)
        self.assertEqual(self.controller.opening_follow_thresholds(stage,rows,targets),(56,55))
        limit=self.controller.opening_candidate_limit(stage,rows,targets)
        self.assertEqual(limit,55)
        self.assertLessEqual(cm.opening_phase_error(stage,rows,{4:1154,5:2685}),limit)
        self.assertGreater(cm.opening_phase_error(stage,rows,{4:1160,5:2691}),limit)
        self.assertGreater(cm.opening_phase_error(stage,rows,stage.goal),limit)
        rows[4]['velocity']=1
        self.assertEqual(self.controller.opening_candidate_limit(stage,rows,targets),52)
        stage.kind='rod_close'
        self.assertEqual(self.controller.opening_candidate_limit(stage,rows,targets),52)

    def test_rod_five_degree_hard_boundary_does_not_change_legacy(self):
        self.controller.config=cm.cart_defaults('rod_task')
        self.assertEqual(self.controller.phase_tolerance_ticks,56)
        self.assertLessEqual(56*cm.TICK_DEG,5.)
        self.assertGreater(57*cm.TICK_DEG,5.)
        for i in (10,11):
            self.rows[i]['position']=self.targets[i]-28
        self.controller.check(self.rows,self.targets,self.initial,self.stage)
        self.rows[11]['position']-=1
        with self.assertRaisesRegex(RuntimeError,'L2推车开合相位异常'):
            self.controller.check(self.rows,self.targets,self.initial,self.stage)
        self.controller.config=cm.cart_defaults()
        self.assertEqual(self.controller.phase_tolerance_ticks,45)

    def test_combined_lag_triggers_before_individual_pause(self):
        self.rows[10]['position'] -= 18
        self.rows[11]['position'] -= 19
        phase = cm.opening_phase_error(self.stage, self.rows, self.targets)
        self.assertGreaterEqual(phase, cm.OPEN_PHASE_PAUSE_TICKS)
        self.assertLess(phase, cm.OPEN_PHASE_TOLERANCE_TICKS)
        self.assertTrue(all(abs(self.targets[i]-self.rows[i]['position']) < cm.FOLLOW_PAUSE_TICKS
                            for i in self.stage.active))
        candidate = dict(self.targets)
        candidate[10] += 3
        candidate[11] += 3
        self.assertGreater(cm.opening_phase_error(self.stage, self.rows, candidate),
                           cm.OPEN_PHASE_LEAD_TICKS)

    def test_recorded_25_tick_lag_passes_and_four_degree_boundary(self):
        self.rows[10]['position'] -= 11
        self.rows[11]['position'] -= 14
        self.assertEqual(cm.opening_phase_error(self.stage, self.rows, self.targets), 25)
        self.controller.check(self.rows, self.targets, self.initial, self.stage)
        self.assertLess(25, cm.OPEN_PHASE_RESUME_TICKS)
        self.rows[10]['position'] = self.targets[10]-22
        self.rows[11]['position'] = self.targets[11]-23
        self.assertLessEqual(45*cm.TICK_DEG, 4.)
        self.assertGreater(46*cm.TICK_DEG, 4.)
        # 开爪结束后的保持仍接受同一相位容差。
        for stage in (self.stage, None, SimpleNamespace(kind='insert', active=())):
            self.controller.check(self.rows, self.targets, self.initial, stage)
        self.rows[10]['position'] -= 1
        with self.assertRaisesRegex(RuntimeError, 'L2推车开合相位异常'):
            self.controller.check(self.rows, self.targets, self.initial, self.stage)

    def test_closed_pair_keeps_original_phase_limit(self):
        self.targets = dict(self.initial)
        for i in self.rows:
            self.rows[i]['position'] = self.targets[i]
        self.rows[10]['position'] += 8
        self.rows[11]['position'] += 8
        self.controller.check(self.rows, self.targets, self.initial, None)
        self.rows[11]['position'] += 1
        with self.assertRaisesRegex(RuntimeError, 'L2推车开合相位异常'):
            self.controller.check(self.rows, self.targets, self.initial, None)

    def test_common_rotation_cancels_and_other_stages_are_unaffected(self):
        self.rows[10]['position'] -= 10
        self.rows[11]['position'] += 10
        self.assertEqual(cm.opening_phase_error(self.stage, self.rows, self.targets), 0)
        self.rows[11]['position'] -= 30
        self.assertEqual(cm.opening_phase_error(None, self.rows, self.targets), 0)
        self.assertEqual(cm.opening_phase_error(SimpleNamespace(kind='push'),
                                               self.rows, self.targets), 0)


class GaitOpeningTailTests(unittest.TestCase):
    """静态开爪末段判据；重现L3每侧剩3 tick、残差17/18 tick，不运行运动循环。"""
    def setUp(self):
        self.controller = object.__new__(gm.GaitController)
        self.targets = {i: 2048 for i in init.ALL_IDS}
        self.goal = dict(self.targets)
        for i in init.WHEEL_IDS:
            self.goal[i] += 3
        self.rows = {i: dict(position=self.targets[i], velocity=0, velocity_trajectory=0,
                             device_goal=self.targets[i], position_trajectory=self.targets[i])
                     for i in init.ALL_IDS}
        self.rows[23]['position'] -= 17
        self.rows[22]['position'] -= 18
        self.stage = SimpleNamespace(kind='open', leg=-1, active=init.WHEEL_IDS, goal=self.goal)
        self.normal = (cm.OPEN_PHASE_PAUSE_TICKS, cm.OPEN_PHASE_RESUME_TICKS)

    def policy(self):
        return self.controller.opening_follow_thresholds(self.stage, self.rows, self.targets)

    def test_recorded_static_residual_can_finish_inside_original_lead_limit(self):
        self.assertEqual(cm.opening_phase_error(self.stage, self.rows, self.targets), 35)
        self.assertEqual(cm.opening_phase_error(self.stage, self.rows, self.goal), 41)
        self.assertEqual(self.policy(), (42, 41))
        # 纯决策查询，不发送目标或修改输入。
        self.assertEqual(self.targets[23], 2048)
        self.assertEqual(self.goal[23], 2051)
        self.assertIn('L3（ID23/22）', cm.opening_phase_detail(self.stage, self.rows, self.targets))
        self.assertIn('静止残差', cm.opening_phase_detail(self.stage, self.rows, self.targets))

    def test_midpath_other_stages_and_cart_keep_original_policy(self):
        self.goal[4] += 2  # 剩余5 tick。
        self.assertEqual(self.policy(), self.normal)
        self.goal[4] -= 2
        self.stage.kind = 'close'
        self.assertEqual(self.policy(), self.normal)
        self.stage.kind, self.stage.leg = 'open', 2
        self.assertEqual(self.policy(), self.normal)
        self.stage.leg = -1
        cart = object.__new__(cm.CartController)
        self.assertEqual(cart.opening_follow_thresholds(self.stage, self.rows, self.targets), self.normal)

    def test_moving_unfinished_or_missing_internal_feedback_not_accepted(self):
        for key, value in (('velocity', 1), ('velocity_trajectory', 1),
                           ('position_trajectory', 2047), ('device_goal', 2047)):
            old = self.rows[23][key]
            self.rows[23][key] = value
            self.assertEqual(self.policy(), self.normal)
            self.rows[23][key] = old
        self.rows[23].pop('position_trajectory')
        self.assertEqual(self.policy(), self.normal)

    def test_future_target_must_fit_existing_phase_and_single_joint_limits(self):
        self.rows[22]['position'] -= 1  # 最终相位误差42，仍不能越过41 tick下发门槛。
        self.assertEqual(self.policy(), self.normal)
        self.rows[22]['position'] = 2048  # 单侧超差不能被另一侧相消掩盖。
        self.rows[23]['position'] = self.goal[23]-35
        self.assertLess(cm.opening_phase_error(self.stage, self.rows, self.goal), 41)
        self.assertEqual(self.policy(), self.normal)

    def test_already_sent_endpoint_uses_existing_four_degree_boundary(self):
        self.targets.update(self.goal)
        for i in init.ALL_IDS:
            self.rows[i].update(position=self.targets[i], device_goal=self.targets[i],
                                position_trajectory=self.targets[i])
        self.rows[23]['position'] -= 22
        self.rows[22]['position'] -= 23
        self.assertEqual(self.policy(), (46, 45))
        self.rows[22]['position'] -= 1
        self.assertEqual(self.policy(), self.normal)


class PathToleranceTests(unittest.TestCase):
    """仅检查回读判据边界，不连接串口、不规划或模拟运动。"""
    def setUp(self):
        self.targets = {i: 2048 for i in init.ALL_IDS}
        self.rows = {i: dict(position=2048, velocity=0, torque=1, mode=4,
                            drive=0, error=0, watchdog=50) for i in init.ALL_IDS}

    def test_hold_accepts_34_ticks_rejects_35_for_every_joint(self):
        for i in init.ALL_IDS:
            for sign in (-1, 1):
                with self.subTest(id=i, sign=sign):
                    rows = {j: dict(row) for j, row in self.rows.items()}
                    # 成对反向偏差保持闭合相位，独立验证各关节位置门槛。
                    for left, right in init.WHEEL_PAIRS.values():
                        if i in (left, right):
                            other = right if i == left else left
                            rows[other]['position'] -= sign*34
                    rows[i]['position'] += sign*34
                    pm.check_feedback(rows, self.targets, self.targets)
                    rows[i]['position'] += sign
                    with self.assertRaisesRegex(RuntimeError, '保持误差超过34'):
                        pm.check_feedback(rows, self.targets, self.targets)

    def test_travel_35_waits_34_needs_three_stopped_samples(self):
        for i in pm.MOVING_IDS:
            with self.subTest(id=i):
                follower = pm.TravelFollower()
                rows = {j: dict(row) for j, row in self.rows.items()}
                rows[i]['position'] += 35
                self.assertEqual(follower.update(rows, self.targets, 0), (0., 'wait'))
                rows[i]['position'] -= 1
                rows[i]['velocity'] = 2
                self.assertEqual(follower.update(rows, self.targets, 1), (0., None))
                rows[i]['velocity'] = 0
                for now in (2, 3):
                    self.assertEqual(follower.update(rows, self.targets, now), (0., None))
                    self.assertTrue(follower.waiting)
                self.assertEqual(follower.update(rows, self.targets, 4), (0., 'resume'))
                self.assertFalse(follower.waiting)

    def test_id22_residual_recovers_but_outside_tolerance_stalls(self):
        follower = pm.TravelFollower()
        self.rows[22]['position'] += 35
        follower.update(self.rows, self.targets, 0)
        self.rows[22]['position'] = self.targets[22]+12
        for now in (11, 12):
            self.assertEqual(follower.update(self.rows, self.targets, now), (0., None))
        self.assertEqual(follower.update(self.rows, self.targets, 13), (0., 'resume'))
        self.rows[22]['position'] = self.targets[22]+35
        follower.update(self.rows, self.targets, 14)
        with self.assertRaisesRegex(RuntimeError, 'ID22滚动等待10s'):
            follower.update(self.rows, self.targets, 25)

    def test_phase_watchdog_and_dynamic_hard_stop_remain_active(self):
        self.rows[22]['position'] += 17
        with self.assertRaisesRegex(RuntimeError, '闭合相位'):
            pm.check_feedback(self.rows, self.targets, self.targets, travelling=True)
        self.rows[22]['position'] = self.targets[22]
        self.rows[22]['watchdog'] = 255
        with self.assertRaisesRegex(RuntimeError, '状态检查失败'):
            pm.check_feedback(self.rows, self.targets, self.targets, travelling=True)
        self.rows[22]['watchdog'] = 50
        self.rows[22]['position'] += 49
        with self.assertRaisesRegex(RuntimeError, '动态偏差超过中止阈值48'):
            pm.check_feedback(self.rows, self.targets, self.targets, travelling=True)


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.cfg = pm.settings()

    def test_straight_timing_and_endpoints(self):
        plan = pm.make_plan([[0, 0], [50, 0], [100, 0]], [0, 0], self.cfg)
        np.testing.assert_allclose(plan.sample(0)[0], [0, 0], atol=1e-9)
        np.testing.assert_allclose(plan.sample(plan.duration)[0], [100, 0], atol=1e-9)
        self.assertLessEqual(plan.peak_wheel_speed, self.cfg.wheel_speed+1e-9)
        self.assertGreater(plan.peak_wheel_speed, self.cfg.wheel_speed*.96)
        self.assertAlmostEqual(float(plan.travel(0, 1)), 0, delta=.001)
        self.assertAlmostEqual(float(plan.travel(plan.duration, 1)), 0, delta=.001)
        self.assertGreaterEqual(float(np.min(plan.travel(np.linspace(0, plan.duration, 500), 1))), -1e-9)

    def test_curve_tangency_continuity_and_limits(self):
        u = np.linspace(0, 2.3*math.pi, 250)
        raw = np.c_[100*np.sin(u), 100*(1-np.cos(u))]
        plan = pm.make_plan(raw, [0, 0], self.cfg)
        ts = np.linspace(0, plan.duration, 20000)
        s = plan.travel(ts)
        tangent = plan.curve(s, 1)
        headings = plan.angle(ts)
        actual = np.arctan2(tangent[:, 1], tangent[:, 0])
        error = np.arctan2(np.sin(headings-actual), np.cos(headings-actual))
        self.assertLess(np.max(abs(error)), np.deg2rad(.5))
        self.assertLessEqual(pm.derivative_max(plan.angle, 1), np.deg2rad(self.cfg.steer_speed))
        self.assertLessEqual(pm.derivative_max(plan.angle, 2), np.deg2rad(1))
        self.assertLessEqual(pm.derivative_max(plan.travel, 2), self.cfg.radius*np.deg2rad(1))
        self.assertGreater(plan.heading[-1]-plan.heading[0], 2*math.pi)
        q0 = pm.steering_targets(plan.heading[0], np.zeros(4), self.cfg)
        for heading in headings[::500]:
            q = q0+pm.steering_increment(heading-plan.heading[0], self.cfg)
            world = self.cfg.phi+self.cfg.rolling_heading_offset+self.cfg.steering_heading_sign*q
            np.testing.assert_allclose(np.cos(np.deg2rad(world)), np.cos(heading), atol=1e-12)
            np.testing.assert_allclose(np.sin(np.deg2rad(world)), np.sin(heading), atol=1e-12)

    def test_multiturn_wheels_keep_exact_phase_and_j123(self):
        anchors, _ = init.initialization_targets()
        for l, r in init.WHEEL_PAIRS.values():
            anchors[l] += 4096*10
            anchors[r] -= 4096*10
        last = anchors
        for distance in np.linspace(0, 1000, 100):
            out = pm.motion_targets(anchors, [10, 20, 730, -500], distance, self.cfg)
            for l, r in init.WHEEL_PAIRS.values():
                self.assertEqual(out[l]+out[r], anchors[l]+anchors[r])
                self.assertGreaterEqual(out[l], last[l])
                self.assertLessEqual(out[r], last[r])
            for ids in init.LEGS.values():
                for i in ids[:3]:
                    self.assertEqual(out[i], init.TARGETS[i])
            last = out
        self.assertGreater(out[4], 4095)
        with self.assertRaises(ValueError):
            pm.motion_targets(anchors, [1e9]*4, 0, self.cfg)

    def test_invalid_starts_and_cusps(self):
        for raw in ([[1, 0], [10, 0], [20, 0]], [[0, 0]]*3,
                    [[0, 0], [math.nan, 2], [3, 4]], [[0, 0], [100, 0], [0, 0]]):
            with self.assertRaises(ValueError):
                pm.make_plan(raw, [0, 0], self.cfg)

    def test_alignment_uses_nearest_continuous_branch(self):
        q = pm.steering_targets(np.deg2rad(-179), [720, 710, 680, 690], self.cfg)
        self.assertLessEqual(max(abs(q-[720, 710, 680, 690])), 180)
        duration = pm.alignment_duration(q-[720, 710, 680, 690], self.cfg)
        self.assertLessEqual(max(abs(q-[720, 710, 680, 690]))*1.875/duration, self.cfg.steer_speed+1e-10)

    def test_feedback_faults(self):
        sim = pm.Simulation()
        targets = sim.initialize(threading.Event())
        for key, value in [('mode', 3), ('torque', 0), ('error', 4), ('watchdog', 255), ('drive', 1)]:
            rows = sim.read()
            rows[4][key] = value
            with self.assertRaises(RuntimeError):
                pm.check_feedback(rows, targets, targets)
        rows = sim.read()
        rows[4]['position'] += 9
        rows[5]['position'] += 9
        with self.assertRaisesRegex(RuntimeError, '相位'):
            pm.check_feedback(rows, targets, targets)
        rows = sim.read()
        rows[1]['position'] += 35
        with self.assertRaisesRegex(RuntimeError, '保持'):
            pm.check_feedback(rows, targets, targets)

    def test_cancel_prevents_initialization_writes(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            init.check_cancel(cancel)


class RecordingSimulation(pm.Simulation):
    def __init__(self):
        self.sent = []
        self.closed = False
        self.fail = False

    def send(self, targets):
        self.sent.append(dict(targets))
        super().send(targets)

    def read(self):
        if self.fail:
            raise RuntimeError('injected communication failure')
        return super().read()

    def close(self):
        self.closed = True
        return []


class ControllerTests(unittest.TestCase):
    def pump(self, ctl, predicate, timeout=6):
        end = time.monotonic()+timeout
        seen = []
        while time.monotonic() < end:
            ctl.heartbeat()
            try:
                e = ctl.events.get(timeout=.02)
                seen.append(e)
                if predicate(e):
                    return e
            except queue.Empty:
                pass
        self.fail(f'controller timeout: {seen[-5:]}')

    def test_motion_hold_pause_and_failure_cleanup(self):
        cfg = dataclasses.replace(pm.settings(), phi=np.zeros(4), wheel_speed=100, wheel_accel=500,
                                  steer_speed=100, steer_accel=500)
        io = RecordingSimulation()
        ctl = pm.Controller(cfg, backend=io)
        ctl.start()
        try:
            self.pump(ctl, lambda e: e.get('state') == 'ready')
            plan = pm.make_plan([[0, 0], [10, 0], [20, 0]], [0, 0], cfg)
            ctl.commands.put(plan)
            self.pump(ctl, lambda e: e.get('state') == 'running')
            ctl.pause.set()
            self.pump(ctl, lambda e: e.get('kind') == 'telemetry' and e.get('paused') and e.get('stopped'))
            before = dict(io.targets)
            self.pump(ctl, lambda e: e.get('kind') == 'telemetry')
            self.assertEqual(before, io.targets)
            ctl.pause.clear()
            self.pump(ctl, lambda e: e.get('state') == 'ready')
            np.testing.assert_allclose(ctl.position, [20, 0], atol=1e-9)
            self.assertFalse(io.closed)  # completion holds torque/session
            io.fail = True
            self.pump(ctl, lambda e: e.get('kind') == 'released')
            self.assertTrue(io.closed)
        finally:
            ctl.stop.set()
            ctl.thread.join(3)
        self.assertFalse(ctl.thread.is_alive())


    def test_ui_heartbeat_loss_closes_session(self):
        io = RecordingSimulation()
        ctl = pm.Controller(pm.settings(), backend=io)
        ctl.start()
        self.pump(ctl, lambda e: e.get('state') == 'ready')
        ctl.last_ui -= 3
        ctl.thread.join(2)
        self.assertTrue(io.closed)
        self.assertFalse(ctl.thread.is_alive())

    def test_alignment_keeps_wheels_still_and_stop_releases(self):
        cfg = dataclasses.replace(pm.settings(), steer_speed=100, steer_accel=500)
        io = RecordingSimulation()
        ctl = pm.Controller(cfg, backend=io)
        ctl.start()
        try:
            self.pump(ctl, lambda e: e.get('state') == 'ready')
            anchors = dict(io.targets)
            ctl.commands.put(pm.make_plan([[0, 0], [10, 0], [20, 0]], [0, 0], cfg))
            self.pump(ctl, lambda e: e.get('state') == 'running')
            self.assertTrue(io.sent)
            for targets in io.sent:
                for i in init.WHEEL_IDS:
                    self.assertEqual(targets[i], anchors[i])
            expected = pm.steering_targets(0, np.zeros(4), cfg)
            actual = [(io.targets[i]-cfg.zero[k, 3])*pm.TICK_DEG for k, i in enumerate(pm.J4_IDS)]
            np.testing.assert_allclose(actual, expected, atol=pm.TICK_DEG/2)
        finally:
            ctl.stop.set()
            ctl.thread.join(3)
        self.assertTrue(io.closed)
        self.assertFalse(ctl.thread.is_alive())


class CompactFeedbackContractTests(unittest.TestCase):
    """只检查反馈字段覆盖及缓存边界，不模拟运动或连接设备。"""

    def test_receive_exception_keeps_segment_timing_without_false_success(self):
        io = pm.Hardware(pm.settings(), 'UNCONNECTED', 1000000)
        io.last_read_timing = {'segments': []}
        io.status_packets = Mock()
        io.reader = Mock(data_dict={}, txPacket=Mock(return_value=0),
                         rxPacket=Mock(side_effect=OSError('USB receive failed')))
        bus = SimpleNamespace(port_name='UNCONNECTED', sdk=SimpleNamespace(COMM_SUCCESS=0), port=Mock())
        with self.assertRaisesRegex(OSError, 'USB receive failed'):
            io._read_port(bus, (12,), 64, 83)
        timing, = io.last_read_timing['segments']
        self.assertFalse(timing['complete'])
        self.assertIsNone(timing['result'])
        self.assertGreaterEqual(timing['tx_ms'], 0)
        self.assertGreaterEqual(timing['rx_ms'], 0)
        io.reader.txPacket.assert_called_once()
        io.reader.rxPacket.assert_called_once()

    def test_every_field_fits_entirely_in_one_window(self):
        windows = (*pm.FEEDBACK_WINDOWS, pm.CONFIG_WINDOW)
        fields = {k: init.FIELDS[k] for k in
                  ('mode', 'drive', 'offset', 'torque', 'error', 'watchdog', 'position', 'velocity')}
        fields.update(cm.CART_DIAGNOSTIC_FIELDS)
        for name, (address, size) in fields.items():
            with self.subTest(field=name):
                self.assertTrue(any(start <= address and address+size <= start+length
                                    for start, length in windows))
        for name in ('mode', 'drive', 'torque', 'error', 'watchdog', 'position', 'velocity'):
            address, size = fields[name]
            self.assertTrue(any(start <= address and address+size <= start+length
                                for start, length in pm.FEEDBACK_WINDOWS))

    def test_failed_subread_never_returns_partial_or_cached_dynamic_state(self):
        io = pm.Hardware(pm.settings(), 'UNCONNECTED', 1000000)
        io.ids = (12,)
        io.config_cache = {12: {'offset': 0}}
        io.config_read_at = time.monotonic()
        io.offsets = {12: 0}
        io.readers = [(None, (12,), None, None, start, length)
                      for start, length in pm.FEEDBACK_WINDOWS]
        with patch.object(io, '_read_port', side_effect=[{12: {'mode': 4, 'drive': 0}},
                                                       RuntimeError('missing torque packet')]):
            with self.assertRaisesRegex(RuntimeError, 'missing torque packet'):
                io.read()
        self.assertTrue(io.rx_pending)
        self.assertEqual(io.config_cache, {12: {'offset': 0}})
        self.assertFalse(io.last_read_timing['complete'])
        self.assertGreaterEqual(io.last_read_timing['total_ms'], 0)


class InitializationReadDiagnosticsTests(unittest.TestCase):
    """仅检查状态包解码及诊断数据；不启动串口、控制器或运动仿真。"""
    def test_block_snapshot_signed_fields(self):
        bus = object.__new__(init.Bus)
        data = bytearray(136)
        expected = dict(model=1100, drive=0, mode=4, offset=-156, velocity_limit=167,
                        max=3270, min=929, torque=0, status_return=2, error=0,
                        watchdog=0, velocity=-3, position=-2048)
        for key, (address, size) in init.FIELDS.items():
            data[address:address+size] = (expected[key] & ((1 << (8*size))-1)).to_bytes(size, 'little')
        with patch.object(bus, 'read_block', return_value=bytes(data)) as read:
            self.assertEqual(bus.snapshot((7,)), {7: expected})
            read.assert_called_once_with(7, 0, 136)

    def test_block_short_or_wrong_id_packet_rejected(self):
        # 不允许将短状态包或另一ID的回包解码成零值。
        for packet in ([255,255,253,0,7,4,0,0x55,0,0,0],
                       [255,255,253,0,8,4,0,0x55,0,0,0]):
            bus = object.__new__(init.Bus)
            bus.read_diagnostics = []
            bus.sdk = SimpleNamespace(COMM_SUCCESS=0, COMM_RX_CORRUPT=-1)
            bus.packet = SimpleNamespace(readTx=lambda *args: 0, rxPacket=lambda port: (packet, 0),
                                         getTxRxResult=lambda result: str(result))
            bus.port = SimpleNamespace(setPacketTimeoutMillis=lambda ms: None,
                                       ser=SimpleNamespace(reset_input_buffer=lambda: None))
            with patch.object(init.time, 'sleep'):
                with self.assertRaisesRegex(RuntimeError, '连续3次失败'):
                    bus.read_block(7, 0, 136)
            self.assertEqual(len(bus.read_diagnostics), 3)

    def test_pending_includes_position_or_velocity_and_preserves_feedback(self):
        targets = {1: 1024, 2: 2048, 7: 1024}
        positions = {1: 1033, 2: 2048, 7: 1032}
        velocities = {1: 0, 2: 2, 7: 1}
        result = init.initialization_diagnostics('回零', targets, positions, velocities, 20., 20.)
        self.assertEqual(result['pending_ids'], [1, 2])
        self.assertEqual(result['errors'], {1: -9, 2: 0, 7: -8})
        self.assertEqual(result['positions'], positions)
        positions[1] = 0
        self.assertEqual(result['positions'][1], 1033)


class WriteAcknowledgementTests(unittest.TestCase):
    """仅验证协议应答和不重发约束，不连接设备或执行运动仿真。"""
    def bus(self, raw, result=0):
        bus = object.__new__(init.Bus)
        bus.sdk = SimpleNamespace(COMM_SUCCESS=0, COMM_RX_CORRUPT=-3002)
        bus.packet = SimpleNamespace(writeTxOnly=Mock(return_value=0),
                                     rxPacket=Mock(return_value=(raw, result)),
                                     getTxRxResult=str, getRxPacketError=str)
        bus.port = SimpleNamespace(setPacketTimeoutMillis=Mock(), is_using=False,
                                   ser=SimpleNamespace(reset_input_buffer=Mock()))
        bus.read = Mock(return_value=0)
        return bus

    def test_write_waits_explicit_budget_then_verifies_register(self):
        bus = self.bus([255,255,253,0,1,4,0,0x55,0,0,0])
        bus.write(1, 64, 1, 0)
        bus.packet.writeTxOnly.assert_called_once_with(bus.port, 1, 64, 1, [0])
        bus.port.setPacketTimeoutMillis.assert_called_once_with(init.REGISTER_READ_TIMEOUT_MS)
        bus.read.assert_called_once_with(1, 64, 1)

    def test_missing_corrupt_wrong_id_and_read_ack_stop_without_resending(self):
        packets = [([], -3001), ([], -3002),
                   ([255,255,253,0,2,4,0,0x55,0,0,0], 0),
                   ([255,255,253,0,1,8,0,0x55,0,0,0,0,0,0,0], 0),
                   ([255,255,253,0,1,4,0,0x55,128,0,0], 0)]
        for raw, result in packets:
            with self.subTest(raw=raw, result=result):
                bus = self.bus(raw, result)
                with patch.object(init.time, 'sleep'):
                    with self.assertRaises(RuntimeError) as caught:
                        bus.write(1, 64, 1, 0)
                bus.packet.writeTxOnly.assert_called_once()
                bus.read.assert_not_called()
                bus.port.ser.reset_input_buffer.assert_called_once()
                self.assertEqual(caught.exception.communication['operation'], 'write')
                self.assertEqual(caught.exception.communication['address'], 64)


class FakeBus:
    """寄存器级假设备，目标立即跟随；禁止构造真实SDK串口。"""
    def __init__(self, port, baud):
        targets, refs = init.initialization_targets()
        self.regs, self.writes = {}, []
        self.released = False
        self.closed = False
        self.port = SimpleNamespace(closePort=self.close, setPacketTimeoutMillis=lambda ms: None,
                                    ser=SimpleNamespace(reset_input_buffer=lambda: None))
        self.packet = SimpleNamespace(getTxRxResult=lambda value: str(value))
        self.sdk = SimpleNamespace(COMM_SUCCESS=0, GroupSyncRead=lambda *args: FakeReader(self))
        for i in init.ALL_IDS:
            row = dict(model=1000 if i % 6 >= 3 else 1100, mode=4, drive=0,
                       offset=refs.get(i, {}).get('offset', 0), velocity_limit=100,
                       velocity=0, position=targets[i], min=0, max=4095,
                       torque=1, error=0, watchdog=0, status_return=2)
            self.regs[i] = {address: row[key] for key, (address, _) in init.FIELDS.items()}

    def read(self, i, address, size):
        return self.regs[i].get(address, 0)

    def write(self, i, address, size, value):
        self.writes.append((i, address, value))
        self.regs[i][address] = value
        if address == 116:
            self.regs[i][132] = value

    def group(self, address, size, values):
        for i, value in values.items():
            self.write(i, address, size, value)

    def snapshot(self, ids):
        return {i: {key: self.read(i, address, size) for key, (address, size) in init.FIELDS.items()}
                for i in ids}

    def release(self, ids):
        self.released = True
        self.group(64, 1, {i: 0 for i in ids})
        return []

    def close(self):
        self.closed = True


class BeforeMotionTarget(Exception):
    """模式配置顺序检查在首次目标写入前停止，不执行运动仿真。"""


class ModeRegisterBus(FakeBus):
    def __init__(self, initial_mode, *, stuck_mode=None, stuck_torque=None):
        super().__init__('UNCONNECTED', 3000000)
        self.stuck_mode, self.stuck_torque = stuck_mode, stuck_torque
        self.mode_reads = set()
        for r in self.regs.values():
            r[11] = initial_mode

    def read(self, i, address, size):
        if address == 11:
            self.mode_reads.add(i)
        return super().read(i, address, size)

    def write(self, i, address, size, value):
        if address == 116:
            raise BeforeMotionTarget()
        if (address == 11 and i == self.stuck_mode) or (address == 64 and i == self.stuck_torque):
            self.writes.append((i, address, value))
            return
        super().write(i, address, size, value)


class ModeContractTests(unittest.TestCase):
    """仅检查模式寄存器契约与写入顺序；不运行轨迹或模拟舵机运动。"""
    def configure(self, bus, modes):
        targets, refs = init.initialization_targets()
        init.initialize(bus, bus.snapshot(init.ALL_IDS), 3, targets=targets,
                        wheel_refs=refs, operating_modes=modes)

    def test_double_initialization_speed_requires_explicit_task_limit(self):
        targets, refs = init.initialization_targets()
        bus = ModeRegisterBus(4)
        with self.assertRaises(ValueError):
            init.initialize(bus,bus.snapshot(init.ALL_IDS),20,targets=dict(targets),wheel_refs=refs)
        self.assertFalse(bus.writes)
        with self.assertRaises(BeforeMotionTarget):
            init.initialize(bus,bus.snapshot(init.ALL_IDS),20,targets=dict(targets),wheel_refs=refs,
                            wheel_speed=10,speed_limit_deg_s=20,operating_modes=cm.CART_OPERATING_MODES)
        self.assertEqual(bus.regs[7][112],min(14,bus.snapshot([7])[7]['velocity_limit']))
        self.assertEqual(bus.regs[10][112],min(7,bus.snapshot([10])[10]['velocity_limit']))

    def test_task_modes_configured_and_read_before_first_target(self):
        for hardware, start_mode in ((pm.Hardware, 3), (cm.CartHardware, 4)):
            with self.subTest(task=hardware.__name__):
                io = hardware(pm.settings(), 'UNCONNECTED', 3000000)
                bus = ModeRegisterBus(start_mode)
                with self.assertRaises(BeforeMotionTarget):
                    self.configure(bus, io.operating_modes)
                expected = {i: (3 if hardware is cm.CartHardware and i in init.POSITION_MODE_IDS else 4)
                            for i in init.ALL_IDS}
                self.assertEqual({i: bus.regs[i][11] for i in init.ALL_IDS}, expected)
                self.assertEqual(bus.mode_reads, set(init.ALL_IDS))
                self.assertTrue(all(bus.regs[i][64] == 0 for i in init.ALL_IDS))
                self.assertFalse(any(a == 116 or (a == 64 and v == 1) for _, a, v in bus.writes))

    def test_mode_write_not_applied_blocks_target_and_enable(self):
        bus = ModeRegisterBus(3, stuck_mode=23)
        with self.assertRaisesRegex(RuntimeError, 'ID23模式回读不一致'):
            self.configure(bus, pm.PATH_OPERATING_MODES)
        self.assertFalse(any(a == 116 or (a == 64 and v == 1) for _, a, v in bus.writes))

    def test_unconfirmed_torque_off_blocks_all_mode_writes(self):
        bus = ModeRegisterBus(3, stuck_torque=7)
        with self.assertRaisesRegex(RuntimeError, 'ID7未确认卸力'):
            self.configure(bus, pm.PATH_OPERATING_MODES)
        self.assertFalse(any(a in (11, 116) or (a == 64 and v == 1) for _, a, v in bus.writes))

    def test_incomplete_mode_table_rejected_before_write(self):
        bus = ModeRegisterBus(3)
        with self.assertRaises(ValueError):
            self.configure(bus, {7: 4})
        self.assertFalse(bus.writes)

    def test_runtime_checks_use_selected_task_not_shared_default(self):
        targets, _ = init.initialization_targets()
        rows = {i: dict(position=v, velocity=0, torque=1, mode=4, drive=0, error=0, watchdog=50)
                for i, v in targets.items()}
        pm.check_feedback(rows, targets, targets)
        rows[7]['mode'] = 3
        with self.assertRaisesRegex(RuntimeError, '状态检查失败'):
            pm.check_feedback(rows, targets, targets)
        for i in init.ALL_IDS:
            rows[i]['mode'] = cm.CART_OPERATING_MODES[i]
        pm.check_feedback(rows, targets, targets, operating_modes=cm.CART_OPERATING_MODES)
        rows[7]['mode'] = 4
        with self.assertRaisesRegex(RuntimeError, '状态检查失败'):
            pm.check_feedback(rows, targets, targets, operating_modes=cm.CART_OPERATING_MODES)


class FakeReader:
    def __init__(self, bus):
        self.bus = bus
        self.ids = []
        self.data_dict = {}
        self.truncate = False

    def addParam(self, i):
        self.ids.append(i)
        return True

    def txPacket(self):
        return 0

    def rxPacket(self):
        self.data_dict = {i: [0]*(125 if self.truncate else 126) for i in self.ids}
        return 0

    def isAvailable(self, *args):
        return True

    def getData(self, i, address, size):
        return self.bus.read(i, address, size) & ((1 << (size*8))-1)


class HardwareTests(unittest.TestCase):
    def test_reuses_initialization_no_post_init_torque_or_mode_reset(self):
        io = pm.Hardware(pm.settings(), 'FAKE', 3000000)
        with patch.object(init, 'Bus', FakeBus), patch.object(init.time, 'sleep'):
            targets = io.initialize(threading.Event())
        bus = io.bus
        self.assertFalse(any(address == 11 for _, address, _ in bus.writes))  # already mode4
        for left, right in init.WHEEL_PAIRS.values():
            self.assertEqual(bus.regs[left][112], 4)
            self.assertEqual(bus.regs[right][112], 4)
        for i in pm.J4_IDS:
            self.assertEqual(bus.regs[i][112], math.ceil(pm.settings().steer_speed/pm.VELOCITY_UNIT))
        rows = io.read()
        pm.check_feedback(rows, targets, targets)
        index = len(bus.writes)
        out = pm.motion_targets(targets, [34, -34, 146, -146], 400, pm.settings())
        io.send(out)
        self.assertTrue(all(address == 116 for _, address, _ in bus.writes[index:]))
        self.assertTrue(all(i in pm.MOVING_IDS for i, _, _ in bus.writes[index:]))
        io.reader.truncate = True
        with self.assertRaisesRegex(RuntimeError, '长度'):
            io.read()
        self.assertEqual(io.close(), [])
        self.assertTrue(bus.closed and bus.released)
        self.assertTrue(all(bus.regs[i][98] == 0 and bus.regs[i][64] == 0 for i in init.ALL_IDS))

    def test_read_only_failure_does_not_release_existing_torque(self):
        io = pm.Hardware(pm.settings(), 'FAKE', 3000000)
        event = threading.Event()
        event.set()
        with patch.object(init, 'Bus', FakeBus), self.assertRaises(InterruptedError):
            io.initialize(event)
        io.close()
        self.assertFalse(io.bus.writes)
        self.assertFalse(io.bus.released)
        self.assertTrue(io.bus.closed)


@unittest.skipUnless(os.environ.get('ROBOT_TEST_TK') == '1', 'set ROBOT_TEST_TK=1 for hidden GUI smoke test')
class GuiTests(unittest.TestCase):
    def test_draw_from_robot_preview_and_reject_wrong_start(self):
        import tkinter as tk
        from path_canvas import PathCanvas
        root = tk.Tk()
        root.withdraw()
        try:
            app = PathCanvas(root)
            root.update_idletasks()
            app.state = 'ready'
            app.pen_down(SimpleNamespace(x=10000, y=10000))
            self.assertFalse(app.drawing)
            p = app.to_screen([0, 0])[0]
            app.pen_down(SimpleNamespace(x=p[0], y=p[1]))
            self.assertTrue(app.drawing)
            for point in ([10, 0], [20, 2], [40, 5]):
                x, y = app.to_screen(point)[0]
                app.pen_move(SimpleNamespace(x=x, y=y))
            app.pen_up(SimpleNamespace(x=x, y=y))
            self.assertIsNotNone(app.plan)
            np.testing.assert_allclose(app.plan.raw[0], [0, 0])
            self.assertEqual(str(app.buttons['execute']['state']), 'normal')
        finally:
            root.destroy()

class RodTaskContractTests(unittest.TestCase):
    def test_pose_editor_updates_measurement_without_bypassing_precheck(self):
        import cart_push
        app = object.__new__(cart_push.CartApp)
        app.config = cm.cart_defaults('rod_task')
        original = dict(app.config['rod_l1_pose_measurement'])
        app.controller = None
        app.pose_summary = Mock()
        values = dict(front_connection_height_mm='330',rear_connection_height_mm='390',connection_span_mm='330')
        app.set_l1_pose_measurement(values)
        with self.assertRaises(ValueError):
            cm.precheck_l1_pose_reach(app.config)
        app.set_l1_pose_measurement(dict(values,front_connection_height_mm='400',rear_connection_height_mm='400'))
        self.assertEqual(cm.rod_l1_pose_reference(app.config)['pitch_deg'],0.)
        self.assertEqual(app.config['rod_l1_z_compensation_mm'],70.)
        self.assertEqual(original,cm.cart_defaults('rod_task')['rod_l1_pose_measurement'])
        before = app.config
        with self.assertRaises(ValueError):
            app.set_l1_pose_measurement(dict(values,front_connection_height_mm='nan'))
        self.assertIs(app.config,before)
        app.controller = SimpleNamespace(thread=SimpleNamespace(is_alive=lambda:True))
        with self.assertRaises(ValueError):
            app.set_l1_pose_measurement(values)
        self.assertIs(app.config,before)

    def test_l1_pitch_transforms_both_axes_and_preserves_l2_reference(self):
        c = dict(cm.cart_defaults('rod_task'),near_handle_x_mm=500.,center_y_mm=-20.)
        pose = cm.rod_l1_pose_reference(c)
        self.assertAlmostEqual(pose['pitch_deg'],10.304846468766033)
        self.assertEqual(pose['origin_height_mm'],360.)
        # Measured connection spacing must not replace the shared hip-axis spacing.
        self.assertEqual(cm.Kinematics().hips[0,0]-cm.Kinematics().hips[2,0],378.)
        corrected = cm.with_l1_pose_reference(c)
        actual, command = cm.rod_centers_body(corrected,0)
        self.assertAlmostEqual(cm.rod_command_axis_z(corrected,0),command[2])
        np.testing.assert_allclose(pose['body_to_level'] @ actual,[500.,-20.,220.],atol=1e-9)
        np.testing.assert_allclose(pose['body_to_level'] @ command,[500.,-20.,290.],atol=1e-9)
        self.assertLess(command[0],actual[0])
        self.assertGreater(command[2],actual[2])
        np.testing.assert_allclose(cm.rod_centers_body(corrected,1),cm.rod_centers_body(c,1))
        self.assertNotIn('_l1_rod_physical_body_mm',c)
        self.assertEqual(cm.with_l1_pose_reference(corrected),corrected)
        # World rise30/retract10 must be rotated, not applied as body +Z/-X.
        rise = cm.rod_level_vector_to_body(corrected,[-10.,0.,30.])
        np.testing.assert_allclose(pose['body_to_level'] @ rise,[-10.,0.,30.],atol=1e-9)
        shifted = cm.translated_rod_config(corrected,rise)
        for before,after in zip(cm.rod_centers_body(corrected,0),cm.rod_centers_body(shifted,0)):
            np.testing.assert_allclose(after+rise,before,atol=1e-9)
        self.assertAlmostEqual(shifted['_rod_pose_origin_height_mm'],390.)

    def test_current_measured_l1_pose_does_not_block_controller_creation(self):
        c = cm.cart_defaults('rod_task')
        controller = cm.CartController(c)
        self.assertIsNone(controller.io.bus)
        self.assertIsNone(controller.l1_plan_blocked_reason)
        with self.assertRaisesRegex(ValueError,'405.56'):
            cm.precheck_l1_pose_reach(c)
        # Removing empirical compensation still does not make this placement reachable.
        with self.assertRaises(ValueError):
            cm.precheck_l1_pose_reach(dict(c,rod_l1_z_compensation_mm=0.))
        cm.precheck_l1_pose_reach(dict(c,left_only=True))
        for key,value in (('connection_span_mm',0),('front_connection_height_mm',float('nan')),
                          ('rear_connection_height_mm',True),('origin_height_offset_mm',101)):
            changed=dict(c,rod_l1_pose_measurement=dict(c['rod_l1_pose_measurement'],**{key:value}))
            with self.assertRaises(ValueError):
                cm.validate_config(changed)

    def test_capture_geometry_uses_corrected_l1_center(self):
        c = dict(cm.cart_defaults('rod_task'),near_handle_x_mm=420.,center_y_mm=-20.)
        c['rod_l1_pose_measurement'] = dict(c['rod_l1_pose_measurement'],front_connection_height_mm=380.,rear_connection_height_mm=400.)
        corrected = cm.with_l1_pose_reference(c)
        physical, command = cm.rod_centers_body(corrected,0)
        point = command+np.array([0.,-90.,0.])
        model = cm.Kinematics()
        q = model.ik(0,point,np.array([-34.,-150.,40.,0.]),
                     np.array([-88.,-193.,-71.,0.]),np.array([92.,8.,89.,0.]))
        result = cm.capture_geometry(model,0,q,corrected,60.)
        self.assertTrue(result['ok'])
        np.testing.assert_allclose(result['command_rod_center_body_mm'],command)
        np.testing.assert_allclose(result['physical_rod_center_body_mm'],physical)
        self.assertAlmostEqual(result['assumed_z_compensation_mm'],70.)

    def test_synthetic_tilted_reference_full_plan_keeps_grasp_anchors(self):
        # Synthetic higher, less tilted body: exercise the reachable code path,
        # NOT a claim that this posture has been achieved on the robot.
        c = cm.cart_defaults('rod_task')
        c['rod_l1_pose_measurement'] = dict(c['rod_l1_pose_measurement'],
                                         front_connection_height_mm=420.,rear_connection_height_mm=440.)
        model = cm.Kinematics()
        initial = dict(init.TARGETS)
        initial.update(zip(init.WHEEL_IDS,(1509,992,1374,3385,3156,719,302,18)))
        rows = {i:dict(min=0,max=4095,mode=cm.CART_OPERATING_MODES[i]) for i in init.ALL_IDS}
        for ids in init.LEGS.values():
            for i,limits in zip(ids[:3],((1039,3106),(929,3223),(1240,3071))):
                rows[i].update(min=limits[0],max=limits[1])
        rows[7]['max'] = 3270
        plan = cm.build_plan(c,initial,rows,model)
        self.assertEqual(plan[-1].kind,'dual_support_body')
        self.assertTrue(plan[-2].gate)
        self.assertFalse(any(s.kind=='push' for s in plan))
        self.assertTrue(all('_rod_body_to_level' not in s.geometry_config for s in plan if s.leg==1))
        capture = next(s for s in plan if s.kind=='rod_capture' and s.leg==0)
        approach = next(s for s in plan if s.kind=='rod_lift_spread' and s.leg==0)
        rotation = np.asarray(capture.geometry_config['_rod_body_to_level'])
        np.testing.assert_allclose(rotation @ (capture.tcp_goal-approach.tcp_goal),[-10.,0.,30.],atol=1e-8)
        previous = initial
        for stage in plan:
            self.assertLessEqual(max(abs(stage.sample(0)[i]-previous[i]) for i in initial),1)
            previous = stage.goal
        support = plan[-1]
        q0 = model.angles(support.sample(0))
        start = np.array([model.fk(k,q0[k]) for k in range(4)])
        for time_at in np.linspace(0,support.duration,31):
            target = support.sample(time_at)
            q = model.angles(target)
            delta = start-np.array([model.fk(k,q[k]) for k in range(4)])
            self.assertLess(np.max(np.linalg.norm(delta-delta.mean(axis=0),axis=1)),2.)
            for k in (0,1):
                left,right = tuple(init.WHEEL_PAIRS.values())[k]
                self.assertLessEqual(abs(target[left]+target[right]-support.goal[left]-support.goal[right]),1)
        # Body rise is world/level vertical; claws' world proxies remain anchored.
        np.testing.assert_allclose(rotation @ (start-support.tcp_goal).mean(axis=0),[0.,-20.,5.],atol=.5)

        # An unreachable L1 must preserve the exact L2 prefix of a full plan,
        # including the two-claw spacing constraint (not the left_only variant).
        controller = cm.CartController(cm.cart_defaults('rod_task'))
        controller.io.initial_rows = rows
        left_plan = controller.make_plan(initial)
        self.assertEqual(controller.terminal_state,'l1_blocked')
        self.assertIn('405.56',controller.l1_plan_blocked_reason)
        self.assertIsNone(controller.io.bus)
        self.assertEqual((left_plan[-1].kind,left_plan[-1].leg),('rod_close',1))
        self.assertFalse(any(s.kind in ('support_body','dual_support_body') or s.leg==0 for s in left_plan))
        self.assertEqual(left_plan[-1].gate,controller.done_text)
        for left,full in zip(left_plan,plan):
            self.assertEqual(left.goal,full.goal)
            self.assertEqual(left.duration,full.duration)
            for fraction in (0.,.25,.5,.75,1.):
                self.assertEqual(left.sample(left.duration*fraction),full.sample(full.duration*fraction))
        good_controller = cm.CartController(c)
        good_controller.io.initial_rows = rows
        self.assertEqual(good_controller.make_plan(initial)[-1].kind,'dual_support_body')
        self.assertEqual(good_controller.terminal_state,'done')
        self.assertIsNone(good_controller.l1_plan_blocked_reason)
        # Prefix failures cannot be hidden as a right-leg-only issue.
        with patch.object(cm,'build_plan',side_effect=ValueError('L2 invalid')) as build:
            with self.assertRaisesRegex(ValueError,'L2 invalid'):
                controller.make_plan(initial)
            self.assertEqual(build.call_count,1)
        with patch.object(cm,'build_plan',side_effect=[left_plan,RuntimeError('unexpected')]):
            with self.assertRaisesRegex(RuntimeError,'unexpected'):
                controller.make_plan(initial)

    def test_front_height_compensation_is_independent_and_translates_with_body(self):
        c = cm.cart_defaults('rod_task')
        self.assertEqual(cm.rod_command_axis_z(c, 1), 240.)
        self.assertEqual(cm.rod_command_axis_z(c, 0), 250.)
        changed = dict(c, rod_l1_z_compensation_mm=65.)
        self.assertEqual(cm.rod_command_axis_z(changed, 0), 245.)
        self.assertEqual(cm.rod_command_axis_z(changed, 1), 240.)
        shifted = cm.translated_rod_config(c, [0., -20., 5.])
        for leg in (0, 1):
            self.assertEqual(cm.rod_command_axis_z(shifted, leg), cm.rod_command_axis_z(c, leg)-5.)
        for key in ('rod_l1_z_compensation_mm', 'rod_dual_support_raise_mm'):
            for value in (-1., float('nan'), True, 71.):
                with self.assertRaises(ValueError):
                    cm.validate_config(dict(c, **{key:value}))

    def test_dual_support_endpoint_checks_both_grasps_and_closed_phases(self):
        controller = object.__new__(cm.CartController)
        controller.model = cm.Kinematics()
        controller.config = cm.cart_defaults('rod_task')
        controller.io = SimpleNamespace(cfg=SimpleNamespace(radius=60.))
        positions = {i:2048 for i in cm.IDS}
        rows = {i:dict(position=v) for i,v in positions.items()}
        q = controller.model.angles(positions)
        tcp = np.array([controller.model.fk(k,q[k]) for k in range(4)])
        stage = SimpleNamespace(kind='dual_support_body', goal=positions,
                                geometry_config=controller.config, tcp_goal=tcp)
        with patch.object(cm, 'capture_geometry', return_value={'ok':True}) as geometry:
            self.assertTrue(controller.endpoint_status(stage,rows)['ok'])
            self.assertEqual([call.args[1] for call in geometry.call_args_list], [0,1])
            for servo in (4,10):
                rows[servo]['position'] += 17
                self.assertFalse(controller.endpoint_status(stage,rows)['ok'])
                rows[servo]['position'] -= 17
            stage.tcp_goal = tcp+np.array([31.,0.,0.])
            endpoint = controller.endpoint_status(stage,rows)
            self.assertFalse(endpoint['ok'])
            self.assertTrue(cm.can_hold_endpoint_precision(stage,[],endpoint))
        stage.tcp_goal = tcp
        for bad_leg in (0,1):
            with patch.object(cm, 'capture_geometry', side_effect=lambda model,k,*args: {'ok':k != bad_leg}):
                endpoint = controller.endpoint_status(stage,rows)
                self.assertFalse(endpoint['ok'])
                self.assertFalse(endpoint['capture_ok'])

    def test_upright_opening_follows_body_z_and_preserves_opening(self):
        model=cm.Kinematics()
        for leg,pair in ((0,(4,5)),(1,(10,11))):
            initial={pair[0]:1374,pair[1]:-711}
            previous=-90.
            for q in (np.zeros(4),np.array([43.57,-82.99,-62.74,0.]),
                      np.array([43.88,-105.49,-42.29,0.]),np.array([51.99,-93.68,-58.01,360.])):
                for opening in (0.,120.):
                    values={i:initial[i]+opening/2/cm.TICK_DEG for i in pair}
                    targets,angle=cm.upright_claw_targets(model,leg,q,values,initial,previous)
                    actual=(targets[pair[0]]-initial[pair[0]]-targets[pair[1]]+initial[pair[1]])*cm.TICK_DEG/2
                    physical_angle=actual+model.claw_opening_zero_deg[leg]
                    direction=model.fk_pose(leg,q)[:3,:3] @ np.array([np.cos(np.deg2rad(physical_angle)),np.sin(np.deg2rad(physical_angle)),0.])
                    np.testing.assert_allclose(direction,[0,0,1],atol=1e-10)
                    self.assertAlmostEqual(sum(targets.values())-sum(initial.values()),opening/cm.TICK_DEG)
                    self.assertLessEqual(abs(angle-previous),180.)
                    previous=angle
            self.assertAlmostEqual(cm.upright_claw_angle(model,leg,np.zeros(4),-90),-90-model.claw_opening_zero_deg[leg])
        # User-observed L2 initialization: opening is body -Z, not TCP +X.
        self.assertEqual(model.claw_opening_zero_deg[1],90.)
        np.testing.assert_allclose(model.fk_pose(1,np.zeros(4))[:3,1],[0,0,-1],atol=1e-12)
        with self.assertRaises(ValueError):
            cm.upright_claw_angle(model,1,np.array([34.,-80.,-60.,45.]),0.)

    def test_reference_posture_uses_feasible_negative_elbow_and_keeps_contact(self):
        c=cm.cart_defaults('rod_task')
        model=cm.Kinematics()
        ref=np.asarray(c['rod_l2_reference_q_deg'])
        lower=np.array([-88.68,-197.4,-71.,-720.])
        upper=np.array([92.99,8.35,89.912,720.])
        self.assertLess(ref[2],lower[2])  # Demonstration is NOT a legal command.
        for point,body_height,x,center_y,contact in (
                ([510.,90.,190.],400,500,40,False),
                ([500.,90.,230.],400,500,40,True),
                ([480.,50.,220.],410,480,0,True)):
            candidates=[v for _,v in model.ik_candidates(1,np.array(point),ref,lower,upper) if v[2]<0]
            self.assertTrue(candidates)
            q=min(candidates,key=lambda v:sum((v-ref)**2))
            self.assertTrue(np.all(q>=lower) and np.all(q<=upper))
            np.testing.assert_allclose(model.fk(1,q),point,atol=1e-6)
            self.assertEqual(q[3],0.)
            if contact:
                geometry=dict(c,near_handle_x_mm=x,center_y_mm=center_y,
                              rod_body_origin_height_after_prepare_mm=body_height)
                self.assertTrue(cm.capture_geometry(model,1,q,geometry,60.)['ok'])
        self.assertGreaterEqual(130.-(-50.),2*60+2*cm.CART_TCP_TOLERANCE_MM)

    def test_left_j1_settles_early_while_lift_continues(self):
        start=np.array([0.,-20.,30.,0.])
        end=np.array([34.,-190.,80.,0.])
        fraction=cm.cart_defaults('rod_task')['rod_l2_j1_finish_fraction']
        np.testing.assert_allclose(cm.rod_lift_joint_pose(start,end,0,fraction),start)
        np.testing.assert_allclose(cm.rod_lift_joint_pose(start,end,1,fraction),end)
        middle=cm.rod_lift_joint_pose(start,end,.4,fraction)
        ratios=(middle[:3]-start[:3])/(end[:3]-start[:3])
        self.assertGreater(ratios[0],ratios[1])
        self.assertGreater(ratios[1],0)
        settled=cm.rod_lift_joint_pose(start,end,fraction,fraction)
        self.assertAlmostEqual(settled[0],end[0])
        self.assertGreater(abs(settled[1]-end[1]),.01)
        self.assertAlmostEqual(cm.rod_lift_joint_pose(start,end,.9,fraction)[0],end[0])
        # Right leg keeps concurrent equal progress, J4 remains fixed.
        right=cm.rod_lift_joint_pose(start,end,.5)
        np.testing.assert_allclose(right,(start+end)/2)
        self.assertEqual(middle[3],0)

    def test_support_recovery_preserves_world_rod_and_has_right_targets(self):
        c=cm.cart_defaults('rod_task')
        prepared=dict(c,near_handle_x_mm=500.,center_y_mm=40.)
        recovered=cm.translated_rod_config(prepared,np.array([20.,40.,10.]))
        self.assertEqual(prepared['near_handle_x_mm'],500.)
        self.assertEqual(recovered['near_handle_x_mm'],480.)
        self.assertEqual(recovered['center_y_mm'],0.)
        self.assertEqual(recovered['rod_body_origin_height_after_prepare_mm'],410.)
        self.assertEqual(cm.rod_command_axis_z(recovered),230.)
        self.assertEqual(recovered['rod_z_compensation_mm'],60.)
        model=cm.Kinematics()
        lower=np.array([-88.68,-193.27,-71.,-720.])
        upper=np.array([92.99,8.35,89.912,720.])
        seed=np.array([-40.,-170.,60.,0.])
        for x,z in ((490.,230.-c['rod_right_final_rise_mm']),(480.,230.)):
            choices=model.ik_candidates(0,np.array([x,-90.,z]),seed,lower,upper)
            self.assertTrue(any(v[2]>=0 and v[3]==0 for _,v in choices))
        left=model.ik(1,np.array([480.,104.,230.]),np.array([34.,-164.,35.,0.]),
                      lower,upper)
        self.assertTrue(cm.capture_geometry(model,1,left,recovered,60.)['ok'])

    def test_support_endpoint_requires_left_geometry_and_closed_phase(self):
        controller=object.__new__(cm.CartController)
        controller.model=cm.Kinematics()
        controller.config=cm.cart_defaults('rod_task')
        controller.io=SimpleNamespace(cfg=SimpleNamespace(radius=60.))
        positions={i:2048 for i in cm.IDS}
        rows={i:dict(position=v) for i,v in positions.items()}
        q=controller.model.angles(positions)
        stage=SimpleNamespace(kind='support_body',goal=positions,
                              geometry_config=controller.config,
                              tcp_goal=np.array([controller.model.fk(k,q[k]) for k in range(4)]))
        with patch.object(cm,'capture_geometry',return_value={'ok':True}):
            self.assertTrue(controller.endpoint_status(stage,rows)['ok'])
            original=stage.tcp_goal.copy()
            for error,accepted,hold in ((8.34,True,False),(10.,True,False),(30.,True,False),(30.1,False,True),(40.1,False,False)):
                stage.tcp_goal=original+np.array([error,0.,0.])
                endpoint=controller.endpoint_status(stage,rows)
                self.assertEqual(endpoint['ok'],accepted)
                self.assertEqual(cm.can_hold_endpoint_precision(stage,[],endpoint),hold)
                self.assertFalse(cm.can_hold_endpoint_precision(stage,[7],endpoint))
            stage.tcp_goal=original
            rows[10]['position']+=17
            self.assertFalse(controller.endpoint_status(stage,rows)['ok'])
        rows[10]['position']-=17
        with patch.object(cm,'capture_geometry',return_value={'ok':False}):
            self.assertFalse(controller.endpoint_status(stage,rows)['ok'])

    def test_cart_tcp_thirty_mm_boundary_and_geometry_are_independent(self):
        controller = object.__new__(cm.CartController)
        controller.model = cm.Kinematics()
        controller.config = cm.cart_defaults('rod_task')
        controller.io = SimpleNamespace(cfg=SimpleNamespace(radius=60.))
        positions = {i:2048 for i in cm.IDS}
        positions.update({6:2435,7:3056,8:2981,9:2046})
        rows = {i:dict(position=v) for i,v in positions.items()}
        actual = controller.model.fk(1,controller.model.angles(positions)[1])
        for kind in ('probe','rod_lift_spread','rod_lift','rod_approach','rod_capture','rod_close','rod_restore'):
            stage = SimpleNamespace(kind=kind,leg=1,tcp_goal=None,geometry_config=None,goal=positions)
            for error,accepted in ((5.2,True),(6.91,True),(10.,True),(11.97,True),(30.,True),(30.001,False)):
                stage.tcp_goal = actual+np.array([error,0.,0.])
                with patch.object(cm,'capture_geometry',return_value={'ok':True}):
                    result = controller.endpoint_status(stage,rows)
                self.assertEqual(result['tolerance_mm'],30.)
                self.assertEqual(result['ok'],accepted)
                self.assertEqual(cm.can_hold_endpoint_precision(stage,[],result),not accepted and kind != "probe")
            if kind in ('rod_capture','rod_close','rod_restore'):
                stage.tcp_goal = actual.copy()
                with patch.object(cm,'capture_geometry',return_value={'ok':False}):
                    self.assertFalse(controller.endpoint_status(stage,rows)['ok'])
        stage = SimpleNamespace(kind='rod_capture')
        endpoint = dict(error_mm=10.1,tolerance_mm=10.,capture_ok=True)
        self.assertFalse(cm.can_hold_endpoint_precision(stage,[7],endpoint))
        for error in (20.1,float('nan')):
            self.assertFalse(cm.can_hold_endpoint_precision(stage,[],dict(endpoint,error_mm=error)))

    def test_continue_does_not_ask_for_precision_override(self):
        import cart_push
        app = object.__new__(cart_push.CartApp)
        app.continue_button = Mock()
        app.controller = SimpleNamespace(commands=queue.Queue())
        with patch.object(cart_push.messagebox,'askyesno') as ask:
            app.advance()
        ask.assert_not_called()
        self.assertEqual(app.controller.commands.get_nowait(),'continue')

    def test_both_front_pairs_rotate_open_close_with_separate_encoder_ids(self):
        c = cm.cart_defaults('rod_task')
        self.assertFalse(c['left_only'])
        self.assertEqual(c['rod_precontact_x_offset_mm'],10)
        self.assertEqual(c['rod_final_rise_mm'],40)
        self.assertEqual(c['rod_capture_z_offset_mm']-c['rod_final_rise_mm'],-50)
        self.assertEqual(cm.rod_command_axis_z(c)+c['rod_capture_z_offset_mm'],230)
        # Claws are already open at this closer approach point.
        self.assertEqual(c['rod_precontact_z_offset_mm'],-50)
        for leg,pair in ((0,(4,5)),(1,(10,11))):
            self.assertEqual(cm.rod_wheel_offsets(c,'rotated',leg),dict(zip(pair,(-90,90))))
            self.assertEqual(cm.rod_wheel_offsets(c,'opened',leg),dict(zip(pair,(-30,150))))
            controller = object.__new__(cm.CartController)
            stage = SimpleNamespace(kind='rod_rotate',leg=leg,goal={i:2048 for i in pair})
            rows = {i:dict(position=2048) for i in pair}
            self.assertTrue(controller.endpoint_status(stage,rows)['ok'])
            rows[pair[0]]['position'] += 17
            self.assertFalse(controller.endpoint_status(stage,rows)['ok'])

    def test_z_compensation_keeps_physical_rod_geometry_and_is_bounded(self):
        c=cm.cart_defaults('rod_task')
        self.assertEqual(cm.handle_axis_z(c),180.)
        self.assertEqual(cm.rod_command_axis_z(c),240.)
        self.assertEqual(c['handle_axis_height_mm'],580.)
        self.assertEqual(c['near_handle_x_mm']+c['body_back_mm'],500.)
        for value in (-1,71,True,float('nan')):
            with self.assertRaises(ValueError):
                cm.validate_config(dict(c,rod_z_compensation_mm=value))
        self.assertEqual(cm.rod_command_axis_z(dict(c,rod_z_compensation_mm=0)),180.)
        model=cm.Kinematics()
        right_y=c['center_y_mm']+c['body_right_mm']+c['rod_balance_extra_right_mm']+c['rod_l1_grip_y_offset_mm']
        for leg,y,max_j2 in ((1,144.,3270),(0,right_y,3223)):
            lower=np.array([-88.68,-(max_j2-1024)*cm.TICK_DEG,-71.,-720.])
            upper=np.array([92.99,8.35,89.912,720.])
            seed=np.array([model.phi[leg],-170.,70.,0.])
            for z in (160.,240.):
                choices=model.ik_candidates(leg,np.array([500.,y,z]),seed,lower,upper)
                self.assertTrue(any(q[2]>=0 for _,q in choices))

    def test_balance_and_clearance_configuration_is_bounded(self):
        c=cm.cart_defaults('rod_task')
        self.assertEqual(c['body_back_mm']+c['rod_balance_extra_back_mm'],20)
        self.assertEqual(c['body_right_mm']+c['rod_balance_extra_right_mm'],40)
        self.assertEqual(c['rod_right_clearance_mm'],30)
        self.assertEqual(c['probe_lift_mm'],40)
        self.assertEqual(c['rod_capture_speed_scale'],2)
        for key,value in (('rod_right_clearance_mm',0),('probe_lift_mm',41),
                          ('rod_capture_speed_scale',4),('rod_balance_extra_right_mm',100)):
            with self.assertRaises(ValueError):
                cm.validate_config(dict(c,**{key:value}))

    def test_dimensions_and_unchanged_preparation(self):
        rod, old = cm.cart_defaults('rod_task'), cm.cart_defaults()
        cm.validate_config(rod)
        self.assertEqual([rod[k] for k in ('near_handle_x_mm', 'handle_axis_height_mm',
                                          'width_mm', 'handle_diameter_mm')], [480,580,300,22.5])
        for key in ('body_lower_mm','body_back_mm','body_right_mm'):
            self.assertEqual(rod[key], old[key])
        self.assertEqual(rod['body_speed_mm_s'],2*old['body_speed_mm_s'])
        self.assertEqual(rod['motion_speed_scale'],2*old['motion_speed_scale'])
        # Preparation-only contract is unaffected by the rejected L1 placement.
        controller = cm.CartController(dict(rod,left_only=True))
        self.assertEqual(controller.io.initialization_speed,20.)
        self.assertEqual(controller.io.initialization_wheel_speed,10.)
        self.assertEqual(controller.io.initialization_speed_limit,20.)
        self.assertIsNone(controller.io.bus)

    def test_axis_signs_j1_heading_and_fixed_multiturn_j4(self):
        model = cm.Kinematics()
        q = np.array([model.phi[1], -160., 70., 360.])
        tick = model.zero[1]+model.encoder_sign[1]*q/cm.TICK_DEG
        self.assertGreater(tick[1], model.zero[1,1])
        self.assertGreater(tick[2], model.zero[1,2])
        self.assertEqual(tick[3],6144)
        self.assertAlmostEqual(model.fk(1,q)[1],144.)

    def test_measured_body_height_and_centered_capture(self):
        model = cm.Kinematics()
        c = dict(cm.cart_defaults('rod_task'), near_handle_x_mm=550, center_y_mm=20, ground_z_mm=-442, rod_z_compensation_mm=0)
        self.assertEqual(cm.handle_axis_z(c),180)
        point = np.array([550.,144.,180.])
        options = model.ik_candidates(1,point,np.array([34.,-170.,70.,360.]),
                                      np.array([-90.,-195.,-71.,-720.]),np.array([93.,8.,89.,720.]))
        self.assertTrue(options)
        q = next(q for _,q in options if q[2]>0)
        self.assertTrue(cm.capture_geometry(model,1,q,c,60)['ok'])
        legacy = dict(c,cart_profile='legacy',ground_z_mm=180-580)
        self.assertFalse(cm.capture_geometry(model,1,q,legacy,60)['ok'])

    def test_wheel_rotation_open_close_restore_offsets(self):
        c = cm.cart_defaults('rod_task')
        self.assertEqual(cm.rod_wheel_offsets(c,'rotated'),{10:-90,11:90})
        self.assertEqual(cm.rod_wheel_offsets(c,'opened'),{10:-30,11:150})
        self.assertEqual(cm.rod_wheel_offsets(c,'restored'),{10:0,11:0})
        self.assertEqual(sum(cm.rod_wheel_offsets(c,'opened').values()),120)
        with self.assertRaises(ValueError):
            cm.l2_opening_deltas(dict(c,cart_profile='legacy'))



class L2EncoderAdjustmentTests(unittest.TestCase):
    def setUp(self):
        self.initial = {i: 2048 for i in cm.IDS}
        self.initial.update({10: 1374, 11: -711})
        self.targets = dict(self.initial)
        self.rows = {i: dict(min=1039, max=3106, mode=3) for i in cm.IDS}
        for i in (9, 10, 11):
            self.rows[i] = dict(min=0, max=4095, mode=4)

    def test_bad_commands_leave_original_targets_unchanged(self):
        before = dict(self.targets)
        for request in ({6: 3107}, {6: 1038}, {0: 2050}, {6: 2049.5},
                        {6: 2305}, {10: 1373}, {}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                cm.encoder_adjustment_stage(request, self.targets, self.initial, self.rows)
            self.assertEqual(self.targets, before)

    def test_only_requested_l2_changes_and_negative_ticks_are_preserved(self):
        stage = cm.encoder_adjustment_stage({6: 2100, 10: 1384, 11: -721},
                                           self.targets, self.initial, self.rows)
        self.assertEqual(stage.sample(0), self.targets)
        self.assertEqual(stage.sample(stage.duration)[11], -721)
        self.assertEqual(set(stage.active), {6, 10, 11})
        for i in cm.IDS:
            if i not in stage.active:
                self.assertEqual(stage.sample(stage.duration)[i], self.targets[i])
        for k, i in enumerate(cm.IDS):
            limit = cm.HALF_SPEED if i in init.WHEEL_IDS else cm.JOINT_SPEED
            self.assertLessEqual(cm.derivative_max(stage.curves[k], 1)*cm.TICK_DEG/stage.duration, limit)

    def test_phase_limit_and_device_limit_endpoints(self):
        self.targets[6] = 3000
        stage = cm.encoder_adjustment_stage({6: 3106}, self.targets, self.initial, self.rows)
        self.assertEqual(stage.goal[6], 3106)
        self.targets[10] += 650
        with self.assertRaisesRegex(ValueError, '相位'):
            cm.encoder_adjustment_stage({10: self.targets[10]+40}, self.targets, self.initial, self.rows)

    def test_mode4_does_not_wrap_and_custom_j4_limit_is_respected(self):
        self.targets[9] = 4090
        stage = cm.encoder_adjustment_stage({9: 4100}, self.targets, self.initial, self.rows)
        self.assertEqual(stage.goal[9], 4100)
        self.rows[9] = dict(min=1000, max=3000, mode=4)
        with self.assertRaisesRegex(ValueError, '超过限位'):
            cm.encoder_adjustment_stage({9: 4100}, self.targets, self.initial, self.rows)

    def test_encoder_widgets_start_disabled_and_invalid_text_never_queues(self):
        import tkinter as tk
        from cart_push import CartApp
        root = tk.Tk()
        root.withdraw()
        try:
            with patch.object(cm, 'CartHardware', side_effect=AssertionError('No hardware in UI check')):
                app = CartApp(root, 'UNUSED', 1000000, adjust_l2=True)
                self.assertEqual(set(app.encoder_values), set(range(6, 12)))
                self.assertTrue(all(str(w['state']) == 'disabled' for w in app.encoder_widgets))
                self.assertFalse(app.config['release_l2_after_prepare'])
                app.controller = SimpleNamespace(stop=threading.Event(), commands=queue.Queue())
                app.set_encoder_enabled(True)
                app.encoder_values[6].set('not an integer')
                app.apply_encoder([6])
                self.assertTrue(app.controller.commands.empty())
                self.assertTrue(app.encoder_ready)
                app.end()
                self.assertFalse(app.encoder_ready)
                self.assertTrue(app.controller.stop.is_set())
        finally:
            root.destroy()


if __name__ == '__main__':
    unittest.main()
