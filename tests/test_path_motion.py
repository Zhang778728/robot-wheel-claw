"""离线规划、通信故障与界面回归；绝不构造真实Bus。"""
import dataclasses
import json
import math
import os
from pathlib import Path
import queue
import sys
import tempfile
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
import cart_obstacle as co
import cart_push as cp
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
        self.assertAlmostEqual(zero-60,cm.cart_defaults()['ground_z_mm'])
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
    """当前共享连杆模型下的连续逆解契约；不依赖旧车摆位。"""
    def setUp(self):
        self.model=cm.Kinematics()
        self.start=np.array([0.,0.,0.,360.])
        raw=np.array([[1039,929,1240,-1048575],[3106,3270,3071,1048575]])
        self.lower,self.upper=np.sort((raw-self.model.zero[1])*self.model.encoder_sign[1]*pm.TICK_DEG,axis=0)
        start=self.model.fk(1,self.start)
        end=self.model.fk(1,np.array([30.,-30.,50.,360.]))
        self.points=np.linspace(start,end,401)

    def test_continuous_branch_matches_fk_and_retains_wrist_turn(self):
        path=self.model.ik_path(1,self.points,self.start,self.lower,self.upper)
        self.assertTrue(np.all(path >= self.lower) and np.all(path <= self.upper))
        self.assertLessEqual(np.max(abs(np.diff(path,axis=0))),15.)
        np.testing.assert_array_equal(path[:,3],np.full(len(path),360.))
        for q,point in zip(path,self.points):
            np.testing.assert_allclose(self.model.fk(1,q),point,atol=1e-6)

    def test_reject_impossible_elbow_limits(self):
        lower,upper=self.lower.copy(),self.upper.copy()
        lower[2]=upper[2]=0.
        with self.assertRaisesRegex(ValueError,'未找到可贯穿'):
            self.model.ik_path(1,self.points,self.start,lower,upper)

    def test_reject_large_sample_jump(self):
        with self.assertRaisesRegex(ValueError,'相邻目标变化'):
            self.model.ik_path(1,self.points[[0,-1]],self.start,self.lower,self.upper)

    def test_start_must_match_supplied_posture(self):
        self.points[0,0]+=1.
        with self.assertRaisesRegex(ValueError,'起点与当前姿态'):
            self.model.ik_path(1,self.points,self.start,self.lower,self.upper)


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
        self.rows[23]['offset'] = -100
        self.rows[22]['offset'] = -199
        for leg in init.LEGS.values():
            for i, bounds in zip(leg[:3], ((1039, 3106), (929, 3223), (1240, 3071))):
                self.rows[i].update(min=bounds[0], max=bounds[1])
        self.rows[7]['max'] = 3270

    def test_diagonal_ground_anchors_lift_and_step(self):
        nominal = np.array([self.model.fk(k, q) for k, q in enumerate(self.model.angles(self.initial))])
        config = dict(gm.DEFAULTS, crouch_mm=1., cycles=2)
        points, cuts = gm.foot_path(config, nominal)
        np.testing.assert_allclose(points[0], nominal)
        self.assertEqual(gm.transition_samples(config), 12)
        previous = np.zeros(4)
        for phase, (start, end) in enumerate(zip(cuts[:-1], cuts[1:])):
            swing = list(gm.DIAGONAL_PAIRS[phase % 2])
            support = list(gm.DIAGONAL_PAIRS[1-phase % 2])
            self.assertEqual(end-start, 50)
            u = np.clip((np.arange(51)-12)/38, 0., 1.)
            endpoint = np.full(4, -10.)
            endpoint[swing] = 10.
            segment = points[start:end+1]
            np.testing.assert_allclose(segment[:13], np.broadcast_to(segment[0], (13,4,3)))
            np.testing.assert_allclose(segment[:, :, 0]-nominal[:, 0],
                                       previous+gm.smooth_step(u[:, None])*(endpoint-previous), atol=1e-10)
            previous = endpoint
            body_x = (10. if phase == 0 else 20.)*gm.smooth_step(u)
            world_x = points[start:end+1, :, 0]+body_x[:, None]
            # 与 Walker 一致，起步半步由零偏移出发，之后按完整步长。
            np.testing.assert_allclose(world_x[:, support],
                                       np.broadcast_to(world_x[0, support], (len(u), 2)))
            np.testing.assert_allclose(world_x[-1, swing]-world_x[0, swing], 20. if phase == 0 else 40.)
            lift = points[start:end+1, :, 2]-nominal[:, 2]-1.
            np.testing.assert_allclose(lift[:, support], 0.)
            np.testing.assert_allclose(lift[31, swing], 18.)
            np.testing.assert_allclose(lift[[0, -1]], 0.)
            np.testing.assert_allclose(points[start:end+1, :, 1],
                                       np.broadcast_to(nominal[:, 1], (len(u), 4)))
        np.testing.assert_allclose(points[cuts[-1], :, 0]-nominal[:, 0], [-10.,10.,10.,-10.])

    def test_l3_readback_keeps_multiturn_and_rejects_mismatched_reference(self):
        targets = gm.opened_targets(self.initial, self.rows)
        self.assertEqual((targets[23], targets[22]), (3563+4096, 1443-4096))
        ref = dict(self.initial)
        ref.update({23:3156, 22:719})
        targets = gm.opened_targets(ref, self.rows)
        self.assertEqual((targets[23], targets[22]), (3563, 1443))
        ref[22] += 1
        with self.assertRaisesRegex(ValueError, '闭合基准'):
            gm.opened_targets(ref, self.rows)
        self.rows[23]['offset'] += 1
        with self.assertRaisesRegex(ValueError, '偏移'):
            gm.opened_targets(self.initial, self.rows)

    def test_full_plan_limits_timing_and_held_continuous_values(self):
        stages = gm.build_gait_plan(gm.DEFAULTS, self.initial, self.rows, self.model)
        self.assertEqual(len(stages), 5)
        self.assertEqual(stages[0].kind, 'align')
        self.assertEqual(stages[1].kind, 'open')
        self.assertEqual(stages[2].geometry_config['crouch_mm'], 1.)
        self.assertEqual([bool(s.gate) for s in stages], [True, True, True, False, False])
        bases = stages[0].geometry_config['j4_base_deg']
        start = self.model.angles(stages[0].goal)
        for k, q in enumerate(start):
            # 用独立 FK 检查双爪中心差是否平行于该腿俯仰轴。
            pair = self.model.fk_pose(k, q)[:3, :3] @ [52.464085, 0., 10.092718]
            yaw = math.radians(self.model.phi[k]-q[0])
            pitch_axis = np.array([-math.sin(yaw), math.cos(yaw), 0.])
            self.assertGreater(abs(pair @ pitch_axis)/np.linalg.norm(pair),
                               math.cos(math.radians(.05)))
        opened = {i: self.initial[i]+math.floor(55/pm.TICK_DEG) for i in init.WHEEL_IDS}
        opened.update({23: self.initial[23]+407, 22: self.initial[22]+724})
        previous = self.initial
        for index, stage in enumerate(stages):
            self.assertEqual(stage.sample(0), previous)
            speed = gm.OPEN_SPEED_SCALE*cm.HALF_SPEED if stage.kind == 'open' else cm.JOINT_SPEED*gm.GAIT_SPEED_SCALE
            accel = cm.JOINT_ACCEL*.5*(gm.OPEN_SPEED_SCALE**2 if stage.kind == 'open' else gm.GAIT_SPEED_SCALE**2)
            if index >= 3:
                self.assertAlmostEqual(stage.curves[0].x[12], .24)
                self.assertEqual(stage.sample(.24*stage.duration), previous)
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
                        self.assertLess(abs(q[3]-gm.paired_j4(q, bases[k])), 1.)
                for i in init.ALL_IDS:
                    lo, hi = init.initialization_bounds(i, self.rows[i])
                    self.assertTrue(lo <= target[i] <= hi)
            previous = stage.goal
        for i in init.J4_IDS:
            self.assertLessEqual(abs(stages[0].goal[i]-self.initial[i]), 2048)

    def test_j4_pad_trim_tracks_pitch_and_preserves_branch(self):
        base = gm.paired_base(0, 0., -180., 180.)
        self.assertAlmostEqual(gm.paired_j4([0., 20., -20.], base), base)
        for bend in (-14., 14.):
            q = np.array([37., bend-4., 4., base])
            def height_difference(angle):
                q[3] = angle
                vertical = self.model.fk_pose(0, q)[2, :3]
                low = (gm._PAD_VERTICES @ vertical).min(axis=1)
                return abs(low[0]-low[1])
            corrected = gm.paired_j4(q, base)
            self.assertLess(height_difference(corrected), height_difference(base))
            self.assertAlmostEqual(gm.paired_j4(q, base+360.), corrected+360.)
            self.assertAlmostEqual(gm.paired_j4(q, base+180.),
                                   gm.paired_j4([0., -bend, 0.], base)+180.)
        with self.assertRaises(ValueError):
            gm.paired_base(0, 0., -10., 10.)
        with self.assertRaises(ValueError):
            gm.paired_j4([0., 60., 20.], base)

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
        rows[init.J4_IDS[0]]['position'] += 67  # 约5.89°，只检查几何朝向判据
        result = controller.endpoint_status(stage, rows)
        self.assertEqual(result['heading_tolerance_deg'], 6.)
        self.assertTrue(result['ok'])
        rows[init.J4_IDS[0]]['position'] += 3  # 约6.15°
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

    def test_gait_tcp_tolerance_stays_independent(self):
        controller = object.__new__(gm.GaitController)
        controller.model = self.model
        nominal = np.array([self.model.fk(k, q) for k, q in enumerate(self.model.angles(self.initial))])
        rows = {i: dict(position=p) for i, p in self.initial.items()}
        stage = SimpleNamespace(tcp_goal=nominal)
        self.assertTrue(controller.endpoint_ok(stage, rows))
        for k in range(4):
            for error, expected in ((7.34, True), (15., True), (15.01, False)):
                stage.tcp_goal = nominal.copy()
                stage.tcp_goal[k, 0] += error
                result = controller.endpoint_status(stage, rows)
                self.assertEqual(result['tolerance_mm'], 15.)
                self.assertEqual(result['ok'], expected)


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


class CartPacketHoldTests(unittest.TestCase):
    """核对收包错误分类、人工确认队列及按钮状态，不启动控制循环或串口。"""

    def test_only_receive_loss_is_retryable(self):
        sdk = SimpleNamespace(COMM_RX_TIMEOUT=-3001, COMM_RX_CORRUPT=-3002)
        # 实验三张爪阶段，ID13声明13字节而只收到10字节。
        failure = dict(expected_id=13, result=-3002, reason='incomplete_status_packet',
                       received_bytes=10, declared_packet_bytes=13, packet_error=0)
        for change in ({}, dict(reason='crc_mismatch', received_bytes=13),
                       dict(reason='sdk_receive_failure', received_bytes=4),
                       dict(reason='sdk_receive_failure', received_bytes=0, result=-3001)):
            self.assertTrue(pm.StatusPacketLoss.matches(dict(failure, **change), sdk))
        for change in (dict(packet_error=128), dict(reason='unexpected_status_id'),
                       dict(reason='status_length_mismatch'), dict(expected_id=None),
                       dict(reason='transmit_or_group_receive_failure'), dict(result=0)):
            self.assertFalse(pm.StatusPacketLoss.matches(dict(failure, **change), sdk))
        self.assertTrue(co.ObstacleController.recover_packet_loss)
        self.assertTrue(cm.CartController.recover_packet_loss)
        self.assertFalse(gm.GaitController.recover_packet_loss)

    def test_only_current_confirmation_restores_original_state(self):
        for controller in (co.ObstacleController('UNCONNECTED', 1000000),
                           cm.CartController(cm.push_defaults(), 'UNCONNECTED'),
                           cm.CartController(cm.push_defaults(staged=True), 'UNCONNECTED')):
            with self.subTest(task=controller.plan_method, staged=controller.config.get('staged_support')):
                self.check_confirmations(controller)

    def check_confirmations(self, controller):
        for state in ('planning', 'moving', 'paused', 'waiting', 'align_ready', 'push_ready', 'done'):
            original = dict(state=state, stage_kind='open', stage_leg=-1, text='双前爪')
            hold = cm.PacketHold(original)
            for command in ('continue', 'resume', 'align', 'push', 'roll', 'switch_gait', 'stride'):
                controller.commands.put(command)
            for sample in range(3):
                self.assertFalse(hold.confirm_if_stable(controller, True, []))
                self.assertEqual(hold.token is not None, sample == 2)
            old = hold.token
            controller.commands.put(('confirm_link', old))
            self.assertFalse(hold.confirm_if_stable(controller, False, [4]))
            self.assertIsNone(hold.token)
            for _ in range(3):
                self.assertFalse(hold.confirm_if_stable(controller, True, []))
            self.assertNotEqual(old, hold.token)
            controller.commands.put(('confirm_link', old))
            self.assertFalse(hold.confirm_if_stable(controller, True, []))
            controller.commands.put(('confirm_link', hold.token))
            self.assertTrue(hold.confirm_if_stable(controller, True, []))
            self.assertEqual(controller.task_state, original)
            self.assertTrue(controller.commands.empty())
        self.assertIsNone(controller.io.bus)

    def test_link_button_excludes_motion_commands(self):
        for window, actions in ((cp.CartApp, ('align', 'push')), (co.ObstacleApp, ('posture', 'second', 'roll'))):
            with self.subTest(window=window.__name__):
                app = object.__new__(window)
                app.controller = SimpleNamespace(stop=threading.Event(), commands=queue.Queue())
                app.torque, app.joint_status = Mock(), Mock()
                buttons = {name: {} for name in ('link', 'continue', 'pause', *actions)}
                for name, values in buttons.items():
                    setattr(app, name+'_button', SimpleNamespace(configure=values.update))
                app.state_controls(dict(state='link_retry'))
                self.assertTrue(all(b['state'] == 'disabled' for b in buttons.values()))
                for moving, label in ((True, '确认稳定，继续本段'), (False, '确认通信，返回等待')):
                    ready = dict(state='link_ready', token=7, moving=moving)
                    app.state_controls(ready)
                    self.assertEqual(buttons['link'], dict(state='normal', text=label))
                    self.assertTrue(all(b['state'] == 'disabled' for k,b in buttons.items() if k != 'link'))
                    app.state_controls(dict(state='link_stabilizing'))
                    app.confirm_link()
                    self.assertTrue(app.controller.commands.empty())
                    app.state_controls(dict(ready, token=8))
                    app.confirm_link()
                    app.confirm_link()
                    self.assertEqual(app.controller.commands.get_nowait(), ('confirm_link', 8))
                    self.assertTrue(app.controller.commands.empty())
                    self.assertEqual(buttons['link']['state'], 'disabled')


class ObstacleControlTests(unittest.TestCase):
    """只核对编码器目标、设备配置及界面状态，不启动运动或串口。"""
    def test_turning_inner_outer_and_staggered_wheels(self):
        ratio, steer = pm.turning_wheels([0.,.001,-.001], [[0,-200],[0,200]])
        np.testing.assert_allclose(ratio, [[1,1],[1.2,.8],[.8,1.2]])
        np.testing.assert_allclose(steer, 0.)
        ratio, steer = pm.turning_wheels([.001], [[8,-200],[-8,200]])
        np.testing.assert_allclose(ratio*np.cos(steer), [[1.2,.8]])
        np.testing.assert_allclose(ratio*np.sin(steer), [[.008,-.008]])
        with self.assertRaises(ValueError):
            pm.turning_wheels([.005], [[0,-200],[0,200]])

    def test_rear_zero_and_wrist_turns(self):
        initial, _ = init.initialization_targets()
        initial[21] += 4096
        initial[15] -= 4096
        model = cm.Kinematics()
        poses = co.start_targets(cm.cart_defaults()['obstacle_start'], initial, model)
        for pose in poses:
            self.assertTrue(all(pose[i] == initial[i] for i in co.REAR_JOINTS + co.REAR_WHEELS))
            self.assertEqual((pose[21]-initial[21],pose[15]-initial[15]),(387,-387))
            self.assertLess(max(map(abs,co.rear_errors(model,model.angles(pose)))),cm.TICK_DEG)
        self.assertEqual({i for i in cm.IDS if poses[2][i] != poses[1][i]}, {4,10})

    def test_device_speed_and_manual_commands(self):
        ctl = co.ObstacleController('UNCONNECTED',1000000)
        self.assertEqual(ctl.io.initialization_speed,2*init.INITIALIZE_SPEED_DEG_S)
        self.assertEqual(ctl.io.initialization_wheel_speed,2*init.WHEEL_SPEED_DEG_S)
        self.assertEqual(ctl.config['push_speedup'],2)
        self.assertIsNone(ctl.io.bus)
        self.assertEqual(ctl.manual_commands, ('adjust_posture', 'second_posture', 'roll'))
        self.assertEqual(co.POSTURE_DEG, {1:204., 7:204., 2:168., 8:168.})
        self.assertEqual(set(co.SECOND_TICKS), set(init.IDS))
        self.assertTrue(set(co.SECOND_TICKS).isdisjoint(init.WHEEL_IDS))
        for command in ('roll', 'drive_path', 'switch_gait', 'stride', 'adjust_posture'):
            with self.subTest(command=command), self.assertRaises(ValueError):
                ctl.manual_plan(command, SimpleNamespace(kind='adjust_posture'), {}, {}, False)

    def test_second_posture_requires_first_endpoint(self):
        ctl = co.ObstacleController('UNCONNECTED', 1000000)
        ctl.endpoint_ok = Mock(return_value=True)
        ctl.posture = SimpleNamespace(kind='adjust_posture', goal={1:2321})
        ctl.second = SimpleNamespace(kind='second_posture', goal=co.SECOND_TICKS)
        close = SimpleNamespace(kind='close', goal={1:3072})
        for stage, paused in ((close, False), (ctl.posture, True), (ctl.second, False)):
            with self.assertRaises(ValueError):
                ctl.manual_plan('second_posture', stage, stage.goal, {}, paused)
        self.assertEqual(ctl.manual_plan('adjust_posture', close, close.goal, {}, False), [ctl.posture])
        ctl.endpoint_ok.return_value = False
        with self.assertRaises(ValueError):
            ctl.manual_plan('second_posture', ctl.posture, ctl.posture.goal, {}, False)
        ctl.endpoint_ok.return_value = True
        self.assertEqual(ctl.manual_plan('second_posture', ctl.posture, ctl.posture.goal, {}, False),
                         [ctl.second])

    def planned_controller(self):
        # 故障记录中的初始圈数和位置限位。只计算指令曲线，不连接设备。
        initial, _ = init.initialization_targets()
        initial.update({9:-2048, 11:-711, 16:4398, 22:714})
        limits = {i:(1039,3106) for i in (0,6,12,18)}
        limits.update({1:(929,3300), 2:(1115,3114), 7:(929,3270), 8:(1081,3114),
                       13:(929,3223), 14:(1240,3114), 19:(929,3223), 20:(1240,3114)})
        ctl = co.ObstacleController('UNCONNECTED', 1000000)
        ctl.io.initial_rows = {
            i:dict(min=limits.get(i,(0,4095))[0], max=limits.get(i,(0,4095))[1],
                   mode=mode, velocity_limit=128)
            for i,mode in cm.CART_OPERATING_MODES.items()}
        ctl.io.base_profiles = {i:5 if i in init.IDS else 2 if i < 12 else 3 for i in cm.IDS}
        ctl.io.rotate_profiles = ctl.io.base_profiles.copy()
        ctl.make_plan(initial)
        return ctl

    def test_pitch_preflight_device_limits(self):
        ctl = self.planned_controller()
        stage = ctl.second
        self.assertIsNone(ctl.io.bus)
        self.assertLess(stage.duration, 80.)
        peak = max(cm.derivative_max(curve, 1)*cm.TICK_DEG/stage.duration for curve in stage.curves)
        self.assertGreater(peak, 2.)
        self.assertLessEqual(peak, 3.)
        self.assertEqual(stage.goal[7], 1088)
        self.assertLess(max(abs(co.SECOND_TICKS[i]-v) for i,v in co.REFERENCE_TICKS.items())*cm.TICK_DEG, 1.)
        self.assertEqual(stage.sample(0), ctl.posture.goal)
        self.assertEqual(stage.sample(stage.duration), stage.goal)
        self.assertGreaterEqual(stage.sample(stage.duration*69/160)[2], 1115+48)
        ranges = stage.geometry_config['planned_tick_ranges']
        for i in init.POSITION_MODE_IDS:
            low, high = init.initialization_bounds(i, ctl.io.initial_rows[i])
            self.assertGreaterEqual(ranges[i][0], low+48-1e-7)
            self.assertLessEqual(ranges[i][1], high-48+1e-7)
        for i in init.WHEEL_IDS:
            np.testing.assert_allclose(ranges[i], [ctl.posture.goal[i]]*2)

    def test_second_posture_pacing_and_hold(self):
        ctl = co.ObstacleController('UNCONNECTED', 1000000)
        stage = SimpleNamespace(kind='second_posture')
        self.assertEqual(ctl.follow_pacing(SimpleNamespace(kind='adjust_posture'), {7:34}), (1., {}))
        self.assertEqual(ctl.follow_pacing(stage, {7:28}), (1., {7:34}))
        self.assertEqual(ctl.follow_pacing(stage, {7:31}), (.5, {7:34}))
        pace, limits = ctl.follow_pacing(stage, {7:34})
        self.assertEqual(pace, .2)
        self.assertEqual(cm.FOLLOW_PAUSE_TICKS, 35)
        guard = cm.LeadGuard()
        targets, goal = {7:1198}, {7:1088}
        def blocked(t, error=34):
            return guard.observe(t, limits, {7:error}, targets, targets, goal)
        self.assertFalse(blocked(0.))
        self.assertFalse(blocked(1., 32))
        self.assertFalse(blocked(2.))
        self.assertFalse(blocked(3.9))
        self.assertTrue(blocked(4.))
        self.assertFalse(guard.can_resume({7:dict(position=1230, velocity=0)}, targets))
        self.assertFalse(guard.can_resume({7:dict(position=1229, velocity=2)}, targets))
        self.assertTrue(guard.can_resume({7:dict(position=1229, velocity=0)}, targets))
        guard = cm.LeadGuard()
        for t in (0., 3.):
            self.assertFalse(guard.observe(t, limits, {7:34}, goal, goal, goal))

    def test_curve_limit_between_knots_and_midpoint(self):
        # 两端和中点都在 1 tick，区间内却跌破 0。
        curves = [cm.CubicHermiteSpline([0.,1.], [1.,1.], [-16.,-16.] if i == 0 else [0.,0.])
                  for i in cm.IDS]
        stage = SimpleNamespace(kind='position', name='限位检查', curves=curves, tick_offsets=None)
        rows = {i:dict(min=0,max=4095,mode=mode) for i,mode in cm.CART_OPERATING_MODES.items()}
        with self.assertRaisesRegex(ValueError, 'ID0'):
            co.check_curve_limits(stage, rows)

    def test_pitch_endpoint_geometry(self):
        # 仅核对标定坐标系中的两个静态终点，不生成运动或打开串口。
        model = cm.Kinematics()
        start = {0:1512, 1:2321, 2:1911, 3:2048, 6:2584, 7:2321, 8:1911, 9:1991,
                 18:2048, 19:1024, 20:2048, 21:2435, 12:2048, 13:1252, 14:2048, 15:1661}
        self.assertEqual(set(co.HAND_DEG), set(co.SECOND_TICKS))
        rot = co.pitch_frame(1.)
        q0, q1 = model.angles(start), model.angles(co.SECOND_TICKS)
        first = np.array([model.fk(k, q) for k, q in enumerate(q0)])
        second = np.array([model.fk(k, q) for k, q in enumerate(q1)]) @ rot
        displacement = second - first
        displacement -= displacement[:2].mean(axis=0)
        np.testing.assert_allclose(displacement[:2], 0., atol=.5)
        np.testing.assert_allclose(displacement[2:, 1:], 0., atol=.5)
        for k in (2, 3):
            axle = rot.T @ model.fk_pose(k, q1[k])[:3, 2]
            self.assertLess(abs(axle[0]), .002)

    def test_manual_roll_holds_grip_and_continues_from_previous_turn(self):
        ctl = self.planned_controller()
        stage = ctl.second
        rows = {i:dict(position=v, velocity=0) for i,v in stage.goal.items()}
        for prev, paused in ((ctl.posture, False), (stage, True)):
            with self.assertRaises(ValueError):
                ctl.manual_plan('roll', prev, prev.goal, rows, paused)
        for i, delta in ((7, 35), (16, 20), (21, 100)):
            bad = {**rows, i:dict(position=stage.goal[i]+delta, velocity=0)}
            with self.assertRaises(ValueError):
                ctl.manual_plan('roll', stage, stage.goal, bad, False)
        for _ in range(2):
            held = stage.goal.copy()
            stage, = ctl.manual_plan('roll', stage, held, rows, False)
            self.assertEqual(stage.kind, 'rear_roll')
            self.assertAlmostEqual(stage.duration, 54.83386429667568 / 3, places=3)
            profiles = cm.stage_profiles(ctl.io.base_profiles, ctl.io.rotate_profiles,
                                         stage.kind, stage.leg, stage.geometry_config, ctl.io.initial_rows)
            self.assertEqual({i for i in cm.IDS if profiles[i] != ctl.io.base_profiles[i]}, set(co.REAR_WHEELS))
            self.assertTrue(all(profiles[i] == 9 for i in co.REAR_WHEELS))
            self.assertEqual(stage.sample(0.), held)
            self.assertEqual(set(stage.active), {16,17,22,23})
            self.assertEqual(stage.sample(stage.duration), stage.goal)
            for t in np.linspace(0., stage.duration, 81):
                point = stage.sample(t)
                self.assertTrue(all(point[i] == ctl.second.goal[i] for i in cm.IDS if i not in co.REAR_WHEELS))
                for leg in co.REAR:
                    a,b = init.WHEEL_PAIRS[leg]
                    self.assertEqual(point[a]+point[b], held[a]+held[b])
            self.assertEqual({i:stage.goal[i]-held[i] for i in stage.active},
                             {23:1086, 22:-1086, 16:-1086, 17:1086})
            rows = {i:dict(position=v, velocity=0) for i,v in stage.goal.items()}
            rows[16]['velocity'] = 3
            self.assertTrue(ctl.endpoint_ok(stage, rows))
            with self.assertRaises(ValueError):
                ctl.manual_plan('roll', stage, stage.goal, rows, False)
            rows[16]['velocity'] = 0
        self.assertIsNone(ctl.io.bus)

    def test_roll_only_after_second_posture_or_completed_roll(self):
        app = object.__new__(co.ObstacleApp)
        buttons = {key:{} for key in ('posture','second','roll','continue','pause','link')}
        for key, values in buttons.items():
            setattr(app,key+'_button',SimpleNamespace(configure=values.update))

        def enabled(kind, state):
            app.state_controls(dict(state=state, stage_kind=kind))
            return {k for k,v in buttons.items() if v['state']=='normal'}

        self.assertEqual(enabled('open','waiting'), {'continue'})
        self.assertEqual(enabled('close','moving'), {'pause'})
        self.assertEqual(enabled('close','done'), {'posture'})
        self.assertEqual(enabled('adjust_posture','moving'), {'pause'})
        self.assertEqual(enabled('adjust_posture','paused'), {'continue'})
        self.assertEqual(enabled('adjust_posture','done'), {'second'})
        self.assertEqual(enabled('second_posture','moving'), {'pause'})
        self.assertEqual(enabled('second_posture','paused'), {'continue'})
        self.assertEqual(enabled('second_posture','done'), {'roll'})
        self.assertEqual(enabled('rear_roll','moving'), {'pause'})
        self.assertEqual(enabled('rear_roll','paused'), {'continue'})
        self.assertEqual(enabled('rear_roll','done'), {'roll'})


class CartTrialTests(unittest.TestCase):
    """独立推车试验的逆解、分段补偿与限速契约。仅使用固定参数，不开串口。"""
    def test_wheel_cylinder_separation(self):
        a, b = np.eye(4), np.eye(4)
        for center, gap in [([0,0,53],5), ([0,0,52],4), ([125,0,0],5), ([124,0,0],4)]:
            b[:3,3] = center
            self.assertAlmostEqual(cm.wheel_cylinder_gap(a,b,60,24),gap)
        b[:3,:3] = [[0,0,1],[0,1,0],[-1,0,0]]
        b[:3,3] = [0,0,89]
        self.assertAlmostEqual(cm.wheel_cylinder_gap(a,b,60,24),5)
        self.assertAlmostEqual(cm.wheel_cylinder_gap(b,a,60,24),5)

    def test_push_speedup_respects_device_limit(self):
        base = {0:9, 1:9, 10:4}
        rows = {i:dict(velocity_limit=limit) for i,limit in [(0,15),(1,25),(10,30)]}
        cfg = dict(cm.push_defaults(), push_speedup=2)
        cm.validate_config(cfg)
        self.assertEqual(cm.stage_profiles(base,base,'encoder_move',-1,cfg,rows), {0:15,1:18,10:8})
        self.assertEqual(cm.stage_profiles(base,base,'body',-1,cm.push_defaults(),rows), base)
        with self.assertRaises(ValueError):
            cm.validate_config(dict(cfg,push_speedup=2.1))

    def test_encoder_step_uses_absolute_degrees(self):
        current = {0: 1295, 1: 1477, 3: 2048, 4: 1509}
        self.assertEqual(cm.encoder_step_target(0, 113.82, 115, current), 1308)
        self.assertEqual(cm.encoder_step_target(1, None, 135, current), 1536)
        self.assertEqual(cm.encoder_step_target(3, 180, 540, current), 6144)
        self.assertEqual(cm.encoder_step_target(4, None, -90, current), -1024)
        for args in [(0, 114, 115), (3, -180, 181), (0, None, 113.82),
                     (0, None, math.nan), (24, None, 30), (True, None, 30)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                cm.encoder_step_target(*args, current)

    def test_encoder_group_targets(self):
        initial = {i: 2048 for i in cm.IDS}
        current = dict(initial)
        current[0] = 1295
        one = (0, 113.82, 115)
        group = [one, (1, None, 135), (3, 180, 540)]
        expected = {0: 1308, 1: 1536, 3: 6144}
        self.assertEqual(cm.encoder_step_targets(one, current, initial), {0: 1308})
        self.assertEqual(cm.encoder_step_targets(group, current, initial), expected)
        self.assertEqual(cm.encoder_step_targets(group[::-1], current, initial), expected)
        self.assertEqual(current[0], 1295)
        for bad in ([], [one, one], [one, (1, 90, 135)], [one, (2, 120)]):
            with self.subTest(step=bad), self.assertRaises(ValueError):
                cm.encoder_step_targets(bad, current, initial)

    def test_encoder_group_checks_combined_opening(self):
        initial = {i: 2048 for i in cm.IDS}
        pair = [(4, None, 90), (5, None, 270)]
        self.assertEqual(cm.encoder_step_targets(pair, initial, initial), {4: 1024, 5: 3072})
        for bad in ([pair[0]], [(4, None, 250), (5, None, 250)], [(22, None, 250)]):
            with self.subTest(step=bad), self.assertRaises(ValueError):
                cm.encoder_step_targets(bad, initial, initial)
        stage = SimpleNamespace(kind='encoder_move', leg=-1, active=(0, 4, 5, 10))
        self.assertEqual([leg for leg, _ in cm.opening_pairs(stage)], ['L1', 'L2'])

    def test_l2_preclose_is_relative_to_id8_only(self):
        # 已记录的首次下摆终点。J3从2594 tick继续，J1/J2/J4不动。
        start = np.array([489., -2048., 546., 0.])*cm.TICK_DEG
        for staged in (False, True):
            c = cm.push_defaults(staged)
            self.assertEqual(c['l2_preclose_j3_deg'], 10.)
            target = cm.l2_preclose_target(start, c['l2_preclose_j3_deg'])
            np.testing.assert_array_equal((target-start)/cm.TICK_DEG, [0,0,114,0])
            self.assertEqual(2048+target[2]/cm.TICK_DEG, 2708)
            self.assertEqual(2048+start[2]/cm.TICK_DEG, 2594)
            np.testing.assert_array_equal(cm.l2_preclose_target(start, 0.), start)
            for invalid in (-1., math.nan, .01):
                with self.assertRaises(ValueError):
                    cm.validate_config(dict(c, l2_preclose_j3_deg=invalid))

    def test_l2_preclose_records_geometry_and_checks_phase(self):
        controller = cm.CartController.__new__(cm.CartController)
        controller.model = cm.Kinematics()
        controller.io = SimpleNamespace(cfg=cm.settings())
        goal = {i:2048 for i in cm.IDS}
        goal.update({6:2537, 7:3072, 8:2708, 10:2594, 11:3226})
        tcp = controller.model.fk(1, controller.model.angles(goal)[1])
        cfg = dict(cm.push_defaults(), _top_initial_wheel_ticks=[1374,3385])
        for kind in ('rod_capture', 'rod_close'):
            stage = cm.Stage('L2', kind, 1, [], 1, goal, (), tcp_goal=tcp, geometry_config=cfg)
            rows = {i:dict(position=v) for i,v in goal.items()}
            with patch.object(cm, 'capture_geometry', return_value=dict(ok=False)):
                cfg['_capture_j3_compensation_applied_deg'] = 0.
                self.assertFalse(controller.endpoint_status(stage, rows)['ok'])
                cfg['_capture_j3_compensation_applied_deg'] = 10.
                status = controller.endpoint_status(stage, rows)
                self.assertTrue(status['ok'])
                self.assertFalse(status['grasp_geometry']['ok'])
                self.assertFalse(status['grasp_geometry']['model_capture_gate_enforced'])
                rows[10]['position'] += 17
                self.assertFalse(controller.endpoint_status(stage, rows)['ok'])

    def test_cart_push_stops_before_l1_grasp(self):
        for staged in (False, True):
            with self.subTest(staged=staged):
                c = cm.push_defaults(staged)
                self.assertTrue(c['upright_grasp'])
                self.assertFalse(c['l1_grasp_enabled'])
                self.assertEqual(c['push_distance_mm'], 0)
                cm.validate_config(dict(c, l1_fold_j1_deg=120))
                with self.assertRaises(ValueError):
                    cm.validate_config(dict(c, push_distance_mm=1))
                with self.assertRaises(ValueError):
                    cm.validate_config(dict(c, **({'support_rise_mm': 9} if staged else {'l1_lift_gather_height_mm': 41})))

    def test_trial_configuration_isolated(self):
        import cart_trial as trial
        before=cm.push_defaults()
        c=trial.configuration()
        self.assertTrue(c['l1_grasp_enabled'])
        self.assertEqual(c['rod_z_compensation_mm'],0)
        self.assertEqual(c['trial_z'],[[0.,0.]]*5)
        self.assertEqual(c['trial_speed'],4)
        self.assertEqual(c['push_distance_mm'],0)
        self.assertTrue(trial.TrialController.recover_packet_loss)
        self.assertEqual(cm.push_defaults(),before)
        for key,value in (('z1_l2',math.nan),('z2_l2',1000)):
            with self.assertRaises(ValueError):
                trial.configuration(z={key:value})

    def test_calibration_label_modes(self):
        import cart_trial as t
        data = (2, [1., 4.], [220., 220.])
        x = t.calibration_labels(*data, [("实测机身系Z","218.5"), ("剩余高度差","-1")])
        self.assertEqual([p["target_mm"] for p in x.values()], [2.5, 3.])
        x = t.calibration_labels(*data, [("仅记录",""), ("已验证总量","3")])
        self.assertEqual([p["target_mm"] for p in x.values()], [None, 3.])
        for invalid in [("仅记录","0"), ("实测机身系Z",""), ("剩余高度差","nan"), ("已验证总量","inf")]:
            with self.assertRaises(ValueError):
                t.calibration_labels(*data, [invalid, ("仅记录","")])

    def test_calibration_storage_and_leave_one_run_out(self):
        import cart_trial as t
        t.TrialController.output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=t.TrialController.output_dir) as folder:
            def save(session, x, y):
                record = dict(session=str(session), step=7, labels={"z1_l2": dict(features=x, target_mm=y)})
                return t.save_calibration(Path(folder), "A", record)
            with self.assertRaises(ValueError):
                t.save_calibration(Path(folder), "../invalid", {})
            save(0, [1., 2.], 500)
            save("unknown", [0., 0.], None)
            for i, (a, b) in enumerate(((1,2),(2,4),(-1,1),(2,-1),(4,3),(0,6))):
                path, fits = save(i, [a,b], 3 + .5*a - .2*b)
                self.assertEqual(fits["z1_l2"]["n"], i+1)
                if i < 5:
                    self.assertEqual(fits["z1_l2"]["model"], "phase_mean")
            fit = json.loads(path.read_text(encoding="utf8"))["fits"]["z1_l2"]
            np.testing.assert_allclose(fit["coefficients"], [3,.5,-.2])
            self.assertLess(fit["loo_mae_mm"], 1e-8)
            for fn in (lambda n: [n,2*n], lambda n: [n,n*n]):
                result = t.fit_calibration([dict(features=fn(n),target_mm=1.) for n in range(8)])
                self.assertEqual(result["model"], "phase_mean")

    def test_per_leg_corrections_and_limits(self):
        import cart_trial as trial
        c=trial.configuration(z=dict(z1_l2=2,z2_l2=4,z3_l1=3,z3_l2=6,
                                     z4_l1=4,z4_l2=3,z5_l1=5,z5_l2=5),distance=100)
        controller=trial.TrialController(c,'UNCONNECTED',1000000)
        _,refs=init.initialization_targets()
        rows={i:dict(zip(('min','max'),trial.CAD['position_limits_ticks'].get(str(i),[0,4095])),
                     mode=cm.CART_OPERATING_MODES[i],offset=refs.get(i,{}).get('offset',0),
                     velocity_limit=15) for i in cm.IDS}
        controller.io.initial_rows=rows
        controller.io.base_profiles={i:9 if i not in init.WHEEL_IDS else 4 for i in cm.IDS}
        controller.io.rotate_profiles=dict(controller.io.base_profiles)
        stages=controller.make_plan(trial.ZERO)
        self.assertEqual(len(stages),18)
        self.assertGreaterEqual(sum(s.duration for s in stages),sum(trial.CAD['reference_seconds'])/4-1e-6)
        prev=trial.ZERO
        for s in stages:
            self.assertEqual(s.sample(0),prev)
            self.assertEqual(s.sample(s.duration),s.goal)
            self.assertTrue(s.gate)
            self.assertLessEqual(max(s.geometry_config['_trial_profile_velocity'].values()),15)
            for spline in s.curves:
                self.assertLessEqual(pm.derivative_max(spline,1)*cm.TICK_DEG/s.duration,15*cm.VELOCITY_UNIT)
                self.assertLessEqual(pm.derivative_max(spline,2)*cm.TICK_DEG/s.duration**2,54.)
            feedback={i:dict(r,position=s.goal[i],velocity=0,torque=1,error=0,drive=0,watchdog=50)
                      for i,r in rows.items()}
            controller.check(feedback,s.goal,trial.ZERO,s)
            self.assertTrue(controller.endpoint_ok(s,feedback))
            prev=s.goal
        z0=trial.ROD+trial.PARAMS[6]-trial.HEIGHT
        for index,k,expected in ((6,1,12),(10,1,4),(13,0,3),(13,1,6),(15,0,4),(16,0,5)):
            pose=trial.KIN.angles(stages[index].goal)[k]
            self.assertAlmostEqual(trial.KIN.fk(k,pose)[2]-z0,expected,delta=.8)
            self.assertAlmostEqual(controller.cal_refs[index+1][k],z0+(10 if index==6 else 0),delta=.8)
        controller.config["cal_batch"]="A"
        controller.last_timing={"cycle_s":.1}
        for phase,step in enumerate(trial.CAL_STEPS):
            s=stages[step-1]
            controller.emit("state",state="waiting",text="test")
            feedback={i:dict(r,position=s.goal[i],velocity=0,torque=1,error=0,drive=0,watchdog=50,
                             current_raw=-10,device_goal=s.goal[i],velocity_trajectory=0,
                             position_trajectory=s.goal[i]) for i,r in rows.items()}
            for n in range(trial.CAL_FRAMES):
                controller.last_feedback={"monotonic_s":n*.1}
                controller.last_joints=cm.joint_diagnostics(feedback,s.goal)
                controller.check(feedback,s.goal,trial.ZERO,s)
            number,frames=controller.cal_window
            self.assertEqual((number,len(frames)),(step,trial.CAL_FRAMES))
            labels=trial.calibration_labels(phase,c["trial_z"][phase],controller.cal_refs[step],
                                            [("剩余高度差","1")]*2)
            sample=trial.calibration_sample("test",step,frames,labels,c)
            json.dumps(sample,allow_nan=False)
            self.assertEqual(len(sample["frames"][0]["encoder_deg"]),24)
            self.assertAlmostEqual(sample["frames"][0]["current_a"][7],-.0269)
            q=trial.KIN.angles(s.goal)[1]
            for j,feature in enumerate(list(labels.values())[-1]["features"],1):
                h=np.eye(4)[j]*np.degrees(1e-5)
                derivative=(trial.KIN.fk(1,q+h)[2]-trial.KIN.fk(1,q-h)[2])/2e-5
                self.assertAlmostEqual(feature,-.0269*derivative)
            feedback[0]["velocity"]=2
            controller.check(feedback,s.goal,trial.ZERO,s)
            self.assertEqual(controller.cal_window,(step,()))
            feedback[0]["velocity"]=0
            controller.check(feedback,s.goal,trial.ZERO,s)
            controller.emit("state",state="link_retry",text="test")
            controller.check(feedback,s.goal,trial.ZERO,s)
            self.assertEqual(controller.cal_window,(None,()))
        cm.next_push(stages[-1],stages[-2].goal,rows,1)
        self.assertIsNone(controller.io.bus)


class CartOpeningPhaseTests(unittest.TestCase):
    """推车5°相位保护、闭合保护与步态4°保护独立；不访问串口。"""
    def setUp(self):
        self.initial={i:2048 for i in cm.IDS}
        self.targets=dict(self.initial)
        self.targets.update({10:2218,11:2218})
        self.rows={i:dict(position=self.targets[i],torque=1,error=0,mode=cm.CART_OPERATING_MODES[i],
                          drive=0,watchdog=50,min=0,max=4095) for i in cm.IDS}
        self.stage=SimpleNamespace(kind='rod_rotate',leg=1,active=(9,10,11),geometry_config=None)
        self.controller=object.__new__(cm.CartController)
        self.controller.io=SimpleNamespace(operating_modes=cm.CART_OPERATING_MODES,initial_rows=self.rows)
        self.controller.opening_limits_by_leg={'L2':120.}

    def test_five_degree_boundary_and_gait_independence(self):
        self.assertEqual(self.controller.phase_tolerance_ticks,56)
        for i in (10,11):self.rows[i]['position']=self.targets[i]-28
        self.controller.check(self.rows,self.targets,self.initial,self.stage)
        self.rows[11]['position']-=1
        with self.assertRaisesRegex(RuntimeError,'L2推车开合相位异常'):
            self.controller.check(self.rows,self.targets,self.initial,self.stage)
        gait=object.__new__(gm.GaitController)
        self.assertEqual(gait.phase_tolerance_ticks,45)

    def test_only_l2_can_open_120_degrees(self):
        for i in (10,11):
            self.targets[i]=self.initial[i]+round(60/cm.TICK_DEG)
            self.rows[i]['position']=self.targets[i]
        self.controller.check(self.rows,self.targets,self.initial,self.stage)
        for i in (4,5):
            self.targets[i]=self.initial[i]+round(60/cm.TICK_DEG)
            self.rows[i]['position']=self.targets[i]
        with self.assertRaisesRegex(RuntimeError,'L1推车开合相位异常'):
            self.controller.check(self.rows,self.targets,self.initial,self.stage)

    def test_closed_hold_keeps_16_tick_phase_limit(self):
        self.targets=dict(self.initial)
        for i in self.rows:self.rows[i]['position']=self.targets[i]
        self.rows[10]['position']+=8;self.rows[11]['position']+=8
        self.controller.check(self.rows,self.targets,self.initial,None)
        self.rows[11]['position']+=1
        with self.assertRaisesRegex(RuntimeError,'L2推车开合相位异常'):
            self.controller.check(self.rows,self.targets,self.initial,None)

    def test_differential_rotation_cancels_in_opening_phase(self):
        self.rows[10]['position']-=10;self.rows[11]['position']+=10
        self.assertEqual(cm.opening_phase_error(self.stage,self.rows,self.targets),0)
        self.rows[11]['position']-=30
        self.assertEqual(cm.opening_phase_error(self.stage,self.rows,self.targets),30)

    def test_candidate_limit_and_recovery_hysteresis(self):
        self.assertEqual(self.controller.opening_follow_thresholds(self.stage,self.rows,self.targets),(48,44))
        self.assertEqual(self.controller.opening_candidate_limit(self.stage,self.rows,self.targets),52)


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
        self.assertEqual(cart.opening_follow_thresholds(self.stage, self.rows, self.targets), (48, 44))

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


class RightGraspContractTests(unittest.TestCase):
    """配置隔离、读回路由和速度选择；不运行轨迹或访问串口。"""
    def test_speed_requests_cap_without_changing_hardware_limits(self):
        rows={4:dict(velocity_limit=10),10:dict(velocity_limit=15)}
        self.assertEqual(cm.stage_profiles({4:2,10:2},{4:2,10:10},'rod_rotate',1,{'pre_l1_speed_scale':3},rows),{4:6,10:15})
        self.assertEqual(rows[10]['velocity_limit'],15)
        self.assertEqual(cm.bounded_profiles({4:.1},rows),{4:1})
        with self.assertRaisesRegex(ValueError,'ID4'):
            cm.bounded_profiles({4:3},{4:dict(velocity_limit=0)})

    def test_pre_l1_speed_scale_restores_at_l1_lift(self):
        self.assertEqual(cm.pre_l1_stage_speed_scale({'pre_l1_speed_scale':9}),9)
        self.assertEqual(cm.pre_l1_stage_speed_scale({'pre_l1_speed_scale':3}),3)
        self.assertEqual(cm.pre_l1_stage_speed_scale({'pre_l1_speed_scale':3,'_l1_grasp_stage':True}),1)
        self.assertEqual(cm.pre_l1_stage_speed_scale({}),1)

    def test_l1_extra_lift_does_not_raise_capture_reference(self):
        config=cm.cart_defaults()
        initial={i:1000+i for i in init.ALL_IDS}
        result=cm.right_grasp_config(config,initial,initial)
        self.assertEqual(result['rod_z_compensation_mm'],config['rod_z_compensation_mm'])
        self.assertEqual(result['l1_extra_z_mm'],50)

    def test_l2_contact_residuals_do_not_block_but_hardware_faults_do(self):
        controller=cm.CartController(cm.cart_defaults())
        initial,_=init.initialization_targets()
        controller.io.initial_rows={i:dict(min=0,max=4095,mode=cm.CART_OPERATING_MODES[i]) for i in init.ALL_IDS}
        rows={i:dict(position=tick,torque=1,error=0,mode=cm.CART_OPERATING_MODES[i],
                     drive=0,watchdog=50) for i,tick in initial.items()}
        rows[6]['position']+=100
        rows[10]['position']+=100
        stage=cm.Stage('support','body',-1,[],1,initial,(),geometry_config={'_l2_contact_hold':True})
        controller.check(rows,initial,initial,stage)
        with self.assertRaisesRegex(RuntimeError,'偏离'):
            controller.check(rows,initial,initial,None)
        rows[6]['error']=1
        with self.assertRaisesRegex(RuntimeError,'状态异常'):
            controller.check(rows,initial,initial,stage)

    def test_dual_plan_auto_left_and_coordinated_support(self):
        # 只核对指令数学关系，不连接设备、不执行机器人运动。
        config=cm.cart_defaults()
        model=cm.Kinematics()
        initial,refs=init.initialization_targets()
        rows={i:dict(min=0,max=4095,mode=cm.CART_OPERATING_MODES[i],velocity_limit=180)
              for i in init.ALL_IDS}
        for leg,ids in init.LEGS.items():
            for i,bounds in zip(ids[:3],((1039,3106),(929,3223),(1240,3071))):
                rows[i].update(min=bounds[0],max=bounds[1])
        for i in (2,8): rows[i]['min']=1115
        rows[7]['max']=3270
        for i,ref in refs.items(): rows[i]['offset']=ref['offset']
        plan=cm.build_plan(config,initial,rows,model)
        first=next(n for n,s in enumerate(plan) if (s.geometry_config or {}).get('_l1_grasp_stage'))
        self.assertTrue(all(not s.gate for s in plan[:first]))
        left,wrist,lift=plan[first:first+3]
        self.assertEqual(left.kind,'body')
        self.assertEqual(wrist.kind,'support_wrist')
        before=model.angles(plan[first-1].goal)
        after=model.angles(left.goal)
        for k in range(4):
            np.testing.assert_allclose(model.fk(k,after[k])+[0,20,0],model.fk(k,before[k]),atol=1.)
        self.assertAlmostEqual(wrist.geometry_config['_l2_support_j4_delta_deg'],-5.)
        self.assertEqual(set(i for i in init.ALL_IDS if wrist.goal[i]!=left.goal[i]),{9})
        self.assertTrue(all(i not in s.active for s in plan[first:] for i in (6,7,8,9,10,11)))
        start=wrist.goal
        body_shift=np.asarray(lift.geometry_config['_l1_body_shift_mm'])
        np.testing.assert_allclose(body_shift[:2],[10,0])
        self.assertAlmostEqual(body_shift[2],10,delta=.2)
        entry=model.fk(0,np.asarray(lift.geometry_config['_capture_start_q']))
        self.assertAlmostEqual(lift.tcp_goal[2],entry[2])
        self.assertEqual([s.kind for s in plan[first+2:]],['rod_top_lift','rod_rotate','rod_capture','rod_close'])
        # 起步先内收上抬；外绕与靠杆都在同一阶段，高点直接张爪。
        gather_fraction=lift.geometry_config['_l1_gather_fraction']
        gather_q=model.angles(lift.sample(gather_fraction*lift.duration))[0]
        gather_start=model.fk(0,model.angles(start)[0])
        gather=model.fk(0,gather_q)
        np.testing.assert_allclose(gather-gather_start,[-20,20,30],atol=1.)
        self.assertLess(np.linalg.norm(gather[:2]),np.linalg.norm(gather_start[:2]))
        # 固定基准：改前同配置高点Z=315.4237，最大水平伸出约596 mm。
        self.assertAlmostEqual(lift.tcp_goal[2],315.423673,places=4)
        self.assertLess(lift.geometry_config['_l1_lift_peak_horizontal_mm'],500.)
        self.assertEqual(lift.geometry_config['l1_vertical_until_height_mm'],550)
        self.assertEqual(lift.geometry_config['l1_lift_max_forward_mm'],120)
        early_forward=[]
        for at in np.linspace(0.,lift.duration,501):
            all_q=model.angles(lift.sample(at))
            pose=all_q[0]
            point,frame,forward,height=cm.l1_lift_metrics(model,pose,at/lift.duration,lift.geometry_config,gather_start)
            self.assertLessEqual(point[2],lift.tcp_goal[2]+1.)
            self.assertLess(np.max(np.linalg.norm(model.joint_centers(0,pose)[:,:2],axis=1)),500.)
            if height<550:
                early_forward.append(forward)
                self.assertLessEqual(forward,120.)
            for k in (1,2,3):
                self.assertGreaterEqual(cm.leg_pair_clearance(model,all_q,0,k,60),5.)
        self.assertTrue(early_forward)
        self.assertAlmostEqual(max(early_forward),lift.geometry_config['_l1_early_forward_max_mm'],delta=1.)
        for at in np.linspace(0.,gather_fraction,21):
            point=model.fk(0,model.angles(lift.sample(at*lift.duration))[0])
            self.assertLessEqual(point[0],gather_start[0]+1.)
            self.assertGreaterEqual(point[1],gather_start[1]-1.)
            self.assertGreaterEqual(point[2],gather_start[2]-1.)
        for fraction in np.linspace(0.,1.,11):
            q=model.angles(lift.sample(fraction*lift.duration))
            start_q=model.angles(start)
            displacement=cm.l1_body_displacement(lift.geometry_config,fraction)
            np.testing.assert_allclose(model.fk(1,q[1])+displacement,model.fk(1,start_q[1]),atol=1.)
            for k in (2,3):
                self.assertAlmostEqual(model.fk(k,q[k])[2]+displacement[2],model.fk(k,start_q[k])[2],delta=1.)
                if fraction<=.5:
                    self.assertAlmostEqual(q[k,2],start_q[k,2],delta=.1)
                if fraction>=.5:
                    yaw=np.deg2rad(model.phi[k]-q[k,0])
                    np.testing.assert_allclose([np.cos(yaw),np.sin(yaw)],[0,-1 if k==2 else 1],atol=.002)
        final_rear=model.angles(lift.goal)
        for k in (2,3):
            self.assertAlmostEqual(final_rear[k,2],0.,delta=.1)
            self.assertLess(abs(final_rear[k,1]),2.)
        # 50 mm未叠加在最终抓点；初始580-400+60+24=264。
        self.assertAlmostEqual(plan[-1].geometry_config['_nominal_capture_mm'][2]+body_shift[2],264)
        left_open=next(s for s in plan if s.leg==1 and s.kind=='rod_rotate')
        right_open=next(s for s in plan if s.leg==0 and s.kind=='rod_rotate')
        self.assertLessEqual(abs((right_open.goal[4]+right_open.goal[5]-initial[4]-initial[5])
                               -(left_open.goal[10]+left_open.goal[11]-initial[10]-initial[11])),1)
        def direction(stage,left,right,leg):
            angle=((stage.goal[left]-initial[left])-(stage.goal[right]-initial[right]))*cm.TICK_DEG/2
            a=np.deg2rad(angle+model.claw_opening_zero_deg[leg])
            return model.fk_pose(leg,model.angles(stage.goal)[leg])[:3,:3]@np.array([np.cos(a),np.sin(a),0.])
        self.assertGreater(direction(right_open,4,5,0)@(direction(left_open,10,11,1)*[1,-1,1]),np.cos(np.deg2rad(10)))
        capture=next(s for s in plan if s.leg==0 and s.kind=='rod_capture')
        self.assertEqual(capture.geometry_config['_capture_j3_compensation_applied_deg'],0)
        self.assertTrue(capture.geometry_config['_l1_j3_only_capture'])
        self.assertAlmostEqual((capture.goal[2]-right_open.goal[2])*cm.TICK_DEG,15.,delta=cm.TICK_DEG)
        for t in np.linspace(0,capture.duration,21):
            sample=capture.sample(t)
            for servo in init.ALL_IDS:
                if servo!=2:
                    self.assertEqual(sample[servo],right_open.goal[servo])
        previous=initial
        for stage in plan:
            self.assertEqual(stage.sample(0),previous)
            if stage.leg==0 and stage.kind.startswith('rod_'):
                for at in np.linspace(0.,stage.duration,31):
                    self.assertGreaterEqual(cm.front_leg_clearance(model,model.angles(stage.sample(at)),cm.settings().radius),5.)
            previous=stage.goal

    def test_front_leg_capsule_geometry_and_segment_distances(self):
        # 相交、平行、退化为点的线段，防止净空函数漏掉中段交叉。
        a=np.array([[0.,0.,0.],[0.,0.,0.],[1.,1.,0.]])
        b=np.array([[2.,0.,0.],[2.,0.,0.],[1.,1.,0.]])
        c=np.array([[1.,-1.,0.],[0.,3.,0.],[0.,0.,0.]])
        d=np.array([[1.,1.,0.],[2.,3.,0.],[2.,0.,0.]])
        np.testing.assert_allclose(cm.segment_distances(a,b,c,d),[0.,3.,1.])
        model=cm.Kinematics()
        for leg in range(4):
            for q in ([0.,0.,0.,0.],[35.,-110.,-40.,-5.]):
                joints=model.joint_centers(leg,q)
                np.testing.assert_allclose(np.linalg.norm(np.diff(joints,axis=0),axis=1),[97.,90.5,72.,172.],atol=1e-8)

    def test_fast_profiles_restore_before_l1_moves(self):
        hardware=cm.CartHardware.__new__(cm.CartHardware)
        hardware.initial_rows={i:dict(velocity_limit=100) for i in init.ALL_IDS}
        hardware.base_profiles={4:2,5:2,10:2,11:2}
        hardware.rotate_profiles={4:2,5:2,10:10,11:10}
        hardware.current_profiles=dict(hardware.base_profiles)
        hardware.bus=Mock()
        hardware.read=Mock(return_value={i:dict(profile_velocity=v*3) for i,v in hardware.rotate_profiles.items()})
        hardware.select_stage_profiles(SimpleNamespace(kind='rod_rotate',leg=1,geometry_config={'pre_l1_speed_scale':3}))
        self.assertEqual(hardware.current_profiles,{4:6,5:6,10:30,11:30})
        hardware.read.return_value={i:dict(profile_velocity=v) for i,v in hardware.base_profiles.items()}
        hardware.select_stage_profiles(SimpleNamespace(kind='rod_top_lift',leg=0,geometry_config={'pre_l1_speed_scale':3,'_l1_grasp_stage':True}))
        self.assertEqual(hardware.current_profiles,hardware.base_profiles)
        hardware.bus.group.assert_called_with(112,4,hardware.base_profiles)

    def test_l1_config_reuses_l2_compensation_with_independent_zero(self):
        c=cm.cart_defaults()
        c.update(_capture_start_q=[1,2,3,4],_capture_j3_compensation_applied_deg=20)
        initial={i:1000+i for i in init.ALL_IDS}
        held={i:2000+i for i in init.ALL_IDS}
        result=cm.right_grasp_config(c,initial,held)
        self.assertEqual(result['rod_opening_mode'],'model')
        self.assertEqual(result['rod_capture_j3_extra_deg'],c['rod_capture_j3_extra_deg'])
        self.assertEqual(result['_capture_j3_compensation_applied_deg'],0)
        self.assertEqual(result['rod_top_rotate_speed_scale'],c['rod_top_rotate_speed_scale'])
        self.assertEqual(result['_top_initial_wheel_ticks'],[initial[4],initial[5]])
        self.assertEqual(result['_held_l2_targets'],{str(i):held[i] for i in (6,7,8,9,10,11)})
        self.assertNotIn('_capture_start_q',result)
        self.assertEqual(c['_capture_j3_compensation_applied_deg'],20)

    def test_endpoint_checks_selected_leg_pair(self):
        controller=cm.CartController.__new__(cm.CartController)
        controller.model=Mock()
        controller.model.angles.return_value=np.zeros((4,4))
        controller.model.fk.return_value=np.zeros(3)
        controller.model.fk_pose.return_value=np.eye(4)
        controller.model.claw_opening_zero_deg=np.zeros(4)
        controller.io=SimpleNamespace(cfg=SimpleNamespace(radius=60.))
        goal={i:1000+i for i in init.ALL_IDS}
        config=dict(rod_opening_mode='measured_ticks',_top_initial_wheel_ticks=[1004,1005],
                    rod_opening_measured_ticks={'4':1004,'5':1005},rod_top_direction_tolerance_deg=10)
        stage=cm.Stage('L1 close','rod_close',0,[],1,goal,(),tcp_goal=np.zeros(3),geometry_config=config)
        rows={i:dict(position=goal[i]) for i in init.ALL_IDS}
        rows[10]['position']+=400
        with patch.object(cm,'capture_geometry',return_value=dict(ok=True)):
            self.assertTrue(controller.endpoint_status(stage,rows)['ok'])
            rows[4]['position']+=17
            self.assertFalse(controller.endpoint_status(stage,rows)['ok'])

    def test_l1_opening_does_not_use_l2_fivefold_profiles(self):
        hardware=cm.CartHardware.__new__(cm.CartHardware)
        hardware.initial_rows={i:dict(velocity_limit=100) for i in init.ALL_IDS}
        hardware.base_profiles={4:1,5:1,10:1,11:1}
        hardware.rotate_profiles={4:1,5:1,10:5,11:5}
        hardware.current_profiles=dict(hardware.base_profiles)
        hardware.bus=Mock()
        hardware.read=Mock(return_value={i:dict(profile_velocity=v) for i,v in hardware.rotate_profiles.items()})
        hardware.select_stage_profiles(SimpleNamespace(kind='rod_rotate',leg=0))
        hardware.bus.group.assert_not_called()
        hardware.select_stage_profiles(SimpleNamespace(kind='rod_rotate',leg=1))
        hardware.bus.group.assert_called_once_with(112,4,{10:5,11:5})


class MeasuredOpeningTests(unittest.TestCase):
    def test_measured_pose_tracks_initialization_whole_turn_branches(self):
        config = dict(rod_opening_measured_ticks={'10':2594,'11':3226},
                      rod_opening_measured_offsets={'10':-410,'11':0},
                      rod_opening_reference_closed_ticks={'10':1374,'11':3385})
        rows = {10:dict(offset=-410,min=0,max=4095,mode=4),
                11:dict(offset=0,min=0,max=4095,mode=4)}
        for lturn,rturn in ((0,-1),(1,0),(-2,3),(0,0)):
            initial={10:1374+4096*lturn,11:3385+4096*rturn}
            target=cm.measured_opening_targets(config,initial,rows)
            self.assertEqual(target,{10:2594+4096*lturn,11:3226+4096*rturn})
            self.assertEqual(sum(target.values())-sum(initial.values()),1061)
        with self.assertRaisesRegex(ValueError,'整圈'):
            cm.measured_opening_targets(config,{10:1375,11:3385},rows)
        for shift in (0,-4096):
            for residual in (-2,-init.PHASE_TOLERANCE):
                initial={10:1374,11:3385+shift+residual}
                self.assertEqual(cm.measured_opening_targets(config,initial,rows),{10:2594,11:3226+shift})
        for residual in (1,-init.PHASE_TOLERANCE-1):
            with self.assertRaisesRegex(ValueError,'整圈'):
                cm.measured_opening_targets(config,{10:1374,11:3385+residual},rows)

    def test_targets_use_unchanged_absolute_encoder_coordinates(self):
        config = dict(rod_opening_measured_ticks={'10':2594,'11':3226},
                      rod_opening_measured_offsets={'10':-410,'11':0})
        initial = {10:1374,11:3385}
        rows = {10:dict(offset=-410,min=0,max=4095,mode=4),
                11:dict(offset=0,min=0,max=4095,mode=4)}
        self.assertEqual(cm.measured_opening_targets(config,initial,rows),{10:2594,11:3226})
        rows[10]['offset'] = 0
        with self.assertRaisesRegex(ValueError,'Offset'):
            cm.measured_opening_targets(config,initial,rows)

    def test_stale_closed_phase_is_rejected(self):
        config = dict(rod_opening_measured_ticks={'10':2594,'11':3226},
                      rod_opening_measured_offsets={'10':-410,'11':0})
        rows = {10:dict(offset=-410,min=0,max=4095,mode=4),
                11:dict(offset=0,min=0,max=4095,mode=4)}
        for initial in ({10:4000,11:4000},{10:0,11:0}):
            with self.assertRaisesRegex(ValueError,'开合相位'):
                cm.measured_opening_targets(config,initial,rows)


class RodTopDownTests(unittest.TestCase):
    """Pure planning/readback-contract tests: no serial connection or robot simulation."""
    @classmethod
    def setUpClass(cls):
        cls.model = cm.Kinematics()
        # 固定回归基准，避免现场手动调参改变测试输入。
        cls.config = dict(cm.cart_defaults(),pre_l1_speed_scale=1,l1_grasp_enabled=False,near_handle_x_mm=330,rod_capture_mode="linear",rod_opening_mode="model",rod_capture_j3_extra_deg=0,l1_inward_during_l2_lift_deg=0,rod_top_capture_offset_mm=24,rod_opening_forward_tilt_deg=30,
                          rod_top_grip_y_offset_mm=50,rod_top_side_offset_mm=180,
                          rod_top_capture_x_offset_mm=-2)
        cls.initial = dict(init.TARGETS)
        cls.initial.update(zip(init.WHEEL_IDS,(1509,992,1374,3385,3156,719,302,18)))
        cls.rows = {i:dict(min=0,max=4095,mode=cm.CART_OPERATING_MODES[i]) for i in init.ALL_IDS}
        for ids in init.LEGS.values():
            for i,limits in zip(ids[:3],((1039,3106),(929,3223),(1240,3071))):
                cls.rows[i].update(min=limits[0],max=limits[1])
        cls.rows[7]['max'] = 3270
        cls.rows[8]['min'] = 1115  # 用户授权且已实机回读的新下限。
        cls.controller = cm.CartController(cls.config)
        cls.controller.io.initial_rows = cls.rows
        # 数学回归直接提供限位；设备速度档位只会在真实初始化后建立。
        cls.plan = cm.build_plan(cls.config,cls.initial,cls.rows,cls.model)

    def test_direction_free_wrist_continuity_and_support_targets(self):
        self.assertIsNone(self.controller.io.bus)
        self.assertEqual(self.controller.terminal_state,'done')
        self.assertEqual([s.kind for s in self.plan],['body']*3+[
            'rod_top_lift','rod_top_traverse','rod_top_traverse','rod_rotate','rod_capture','rod_close'])
        previous = self.initial
        anchor = self.plan[2].goal
        wrist = []
        for stage in self.plan:
            self.assertEqual(stage.sample(0),previous)
            feedback = {i:dict(position=tick) for i,tick in stage.goal.items()}
            self.assertTrue(self.controller.endpoint_status(stage,feedback)['ok'],stage.name)
            for t in np.linspace(0.,stage.duration,31):
                value = stage.sample(t)
                for i in init.ALL_IDS:
                    lo,hi = init.initialization_bounds(i,self.rows[i])
                    self.assertTrue(lo <= value[i] <= hi)
                    if stage.kind != 'body' and i not in range(6,12):
                        self.assertEqual(value[i],anchor[i])
                if stage.kind in ('rod_capture','rod_close'):
                    q = self.model.angles(value)[1]
                    wrist.append(q[3])
                    motor = ((value[10]-self.initial[10])-(value[11]-self.initial[11]))*cm.TICK_DEG/2
                    angle = np.deg2rad(motor+self.model.claw_opening_zero_deg[1])
                    opening = self.model.fk_pose(1,q)[:3,:3] @ np.array([np.cos(angle),np.sin(angle),0.])
                    # 独立核对：与朝下夹角为30°，且朝+X侧，不要求全局Y为0。
                    self.assertAlmostEqual(-opening[2],np.cos(np.deg2rad(30.)),delta=.003)
                    self.assertGreater(opening[0],.4)
            previous = stage.goal
        self.assertEqual(np.ptp(wrist),0.)
        self.assertEqual(previous[10]+previous[11],self.initial[10]+self.initial[11])

    def test_above_bar_clearance_and_downward_descent(self):
        approach,descent = self.plan[-3:-1]
        np.testing.assert_allclose(approach.tcp_goal,[350.,90.,320.])
        np.testing.assert_allclose(descent.tcp_goal,[348.,90.,264.])
        points = np.array([self.model.fk(1,self.model.angles(descent.sample(t))[1])
                           for t in np.linspace(0.,descent.duration,81)])
        self.assertLess(np.max(np.diff(points[:,2])),.5) # encoder quantisation
        progress=(320.-points[:,2])/56.
        self.assertLess(np.max(abs(points[:,0]-(350.-2*progress))),1.)
        self.assertLess(np.max(abs(points[:,1]-90.)),1.)
        geometry = cm.capture_geometry(self.model,1,self.model.angles(descent.goal)[1],descent.geometry_config,60.)
        self.assertTrue(geometry['ok'])
        self.assertAlmostEqual(geometry['assumed_z_compensation_mm'],60.)

    def test_wrist_fixed_and_claws_closed_through_detour(self):
        for stage in self.plan:
            for t in np.linspace(0.,stage.duration,41):
                value=stage.sample(t)
                self.assertEqual(value[9],self.initial[9])
                if stage.kind in ('body','rod_top_lift','rod_top_traverse'):
                    self.assertEqual(value[10],self.initial[10])
                    self.assertEqual(value[11],self.initial[11])
        rotate=next(s for s in self.plan if s.kind=='rod_rotate')
        np.testing.assert_allclose(rotate.tcp_goal,self.plan[-2].tcp_goal+[2.,0.,56.])
        self.assertEqual(set(rotate.active),{10,11})

    def test_fivefold_scale_only_changes_high_rotation_timing(self):
        baseline=cm.build_plan(dict(self.config,rod_top_rotate_speed_scale=1),
                               self.initial,self.rows,self.model)
        for slow,fast in zip(baseline,self.plan):
            self.assertEqual(slow.goal,fast.goal)
            self.assertAlmostEqual(slow.duration/fast.duration,5. if fast.kind=='rod_rotate' else 1.)
            for fraction in np.linspace(0.,1.,21):
                self.assertEqual(slow.sample(slow.duration*fraction),fast.sample(fast.duration*fraction))

    def test_stage_device_speed_switch_and_restore(self):
        from unittest.mock import Mock
        io=object.__new__(cm.CartHardware)
        io.base_profiles={i:2 for i in init.ALL_IDS}
        io.rotate_profiles=dict(io.base_profiles)
        io.rotate_profiles.update({i:10 for i in (10,11)})
        io.current_profiles=dict(io.base_profiles)
        io.initial_rows={i:dict(velocity_limit=100) for i in init.ALL_IDS}
        io.bus=Mock()
        registers=dict(io.base_profiles)
        def write(address,size,changed):
            self.assertEqual((address,size),(112,4))
            registers.update(changed)
        io.bus.group.side_effect=write
        io.read=lambda:{i:dict(profile_velocity=v) for i,v in registers.items()}
        io.select_stage_profiles(self.plan[6])
        io.bus.group.assert_called_with(112,4,{10:10,11:10})
        io.select_stage_profiles(self.plan[7])
        io.bus.group.assert_called_with(112,4,{10:2,11:2})
        self.assertEqual(registers,io.base_profiles)
        io.read=lambda:{i:dict(profile_velocity=2) for i in init.ALL_IDS}
        with self.assertRaisesRegex(RuntimeError,'回读不一致'):
            io.select_stage_profiles(self.plan[6])

    def test_reject_unreachable_placement_and_invalid_clearance(self):
        with self.assertRaisesRegex(ValueError,'不可达'):
            cm.build_plan(dict(self.config,near_handle_x_mm=480),self.initial,self.rows,self.model)
        with self.assertRaisesRegex(ValueError,'净空'):
            cm.validate_config(dict(self.config,rod_top_clearance_mm=75))

    def test_readback_opening_direction_not_just_tcp_position(self):
        stage = self.plan[-3]
        feedback = {i:dict(position=tick) for i,tick in stage.goal.items()}
        baseline = self.controller.endpoint_status(stage,feedback)
        self.assertTrue(baseline['ok'])
        feedback[10]['position'] += round(30/cm.TICK_DEG)
        feedback[11]['position'] -= round(30/cm.TICK_DEG)
        result = self.controller.endpoint_status(stage,feedback)
        self.assertFalse(result['ok'])
        self.assertFalse(result['capture_ok'])
        self.assertAlmostEqual(result['error_mm'],baseline['error_mm'])
        self.assertGreater(result['grasp_geometry']['opening_target_error_deg'],20.)

    def test_tcp_tolerance_does_not_bypass_above_bar_clearance(self):
        stage = self.plan[-3]
        goal_q = self.model.angles(stage.goal)[1]
        q = self.model.ik(1,stage.tcp_goal-[0.,0.,8.],goal_q,
                          np.array([-88.,-197.,-71.,-180.]),np.array([93.,8.,90.,180.]))
        value = dict(stage.goal)
        for j,i in enumerate(init.LEGS['L2']):
            value[i] = round(self.model.zero[1,j]+self.model.encoder_sign[1,j]*q[j]/cm.TICK_DEG)
        feedback = {i:dict(position=tick) for i,tick in value.items()}
        result = self.controller.endpoint_status(stage,feedback)
        self.assertLess(result['error_mm'],cm.CART_TCP_TOLERANCE_MM)
        self.assertLess(result['grasp_geometry']['rod_clearance_margin_mm'],0.)
        self.assertFalse(result['ok'])

    def test_lowered_endpoint_respects_authorized_j3_limit(self):
        self.assertAlmostEqual(282.-self.plan[-2].tcp_goal[2],18.)
        minimum=min(s.sample(s.duration*t)[8] for s in self.plan for t in np.linspace(0.,1.,101))
        self.assertGreaterEqual(minimum,1115)
        self.assertEqual(self.plan[-2].goal[8],1126)
        with self.assertRaisesRegex(ValueError,'限位'):
            cm.build_plan(dict(self.config,rod_top_capture_offset_mm=20),self.initial,self.rows,self.model)
        rows={i:dict(r) for i,r in self.rows.items()}
        rows[8]['min']=1240
        with self.assertRaisesRegex(ValueError,'限位'):
            cm.build_plan(self.config,self.initial,rows,self.model)

    def test_leftward_grip_path_keeps_support_and_j3_margin(self):
        config=dict(self.config,rod_top_grip_y_offset_mm=100,rod_top_side_offset_mm=130,
                    rod_top_capture_offset_mm=26,rod_opening_forward_tilt_deg=45)
        plan=cm.build_plan(config,self.initial,self.rows,self.model)
        np.testing.assert_allclose(plan[-2].tcp_goal,[348.,140.,266.])
        # 最初四足准备及外高点保留，只重排高位绕回与接入路径。
        for old,new in zip(self.plan[:4],plan[:4]):
            self.assertEqual(old.goal,new.goal)
        minimum=4095
        for stage in plan:
            feedback={i:dict(position=v) for i,v in stage.goal.items()}
            self.assertTrue(self.controller.endpoint_status(stage,feedback)['ok'],stage.name)
            for fraction in np.linspace(0,1,101):
                value=stage.sample(stage.duration*fraction)
                minimum=min(minimum,value[8])
                for i in init.ALL_IDS:
                    lo,hi=init.initialization_bounds(i,self.rows[i])
                    self.assertTrue(lo<=value[i]<=hi)
                    if stage.kind!='body' and i not in range(6,12):
                        self.assertEqual(value[i],plan[2].goal[i])
                self.assertEqual(value[9],self.initial[9])
        self.assertEqual(minimum,1131)
        self.assertLess(abs(self.model.angles(plan[-2].goal)[1,0]-self.model.phi[1]),2.)
        # 不能只移抓点仍沿用20 mm高度；继续由真实设备限位拒绝。
        with self.assertRaisesRegex(ValueError,'限位'):
            cm.build_plan(dict(config,rod_top_capture_offset_mm=20),self.initial,self.rows,self.model)

    def test_wrist_locked_at_initialization_is_sufficient(self):
        rows = {i:dict(row) for i,row in self.rows.items()}
        rows[9].update(min=2048,max=2048)
        plan=cm.build_plan(self.config,self.initial,rows,self.model)
        self.assertTrue(all(stage.goal[9]==2048 for stage in plan))


if __name__ == '__main__':
    unittest.main()
