"""实验三实机入口。人工搭杆、下半爪合拢，两次调姿与每段后轮行走分别确认。"""
import argparse
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

import cart_motion as cart
from cart_push import CartApp
from gait_motion import joint_limits
import initialize_robot as init


FRONT = ('L1', 'L2')
REAR = ('L3', 'L4')
REAR_WHEELS = tuple(i for leg in REAR for i in init.WHEEL_PAIRS[leg])
REAR_JOINTS = tuple(i for leg in REAR for i in init.LEGS[leg][:3])
SPEEDUP = 2.
ROLL_SPEEDUP = 3.  # 仅第6步，主机轨迹和后轮 Profile Velocity 同步提速
OUTPUT = cart.ROOT / 'matlab_sim/output/cart_obstacle'
POSTURE_DEG = {1: 204., 7: 204., 2: 168., 8: 168.}  # Wizard 绝对编码器角
POSTURE_SPEED = 2.0  # 原调姿峰值，°/s，实机按 SPEEDUP 提速。
# 手摆实测的 Wizard 角度，含超限值，只用于对照，禁止作为直接下发目标。
HAND_DEG = {
    0: 128, 1: 77, 2: 90, 3: 185, 6: 226, 7: 80, 8: 90, 9: 175,
    18: 230, 19: 172, 20: 242, 21: 175, 12: 140, 13: 198, 14: 248, 15: 179,
}
# hardware_1798884029617073000 卸力前最后一次回读，ID9 取等效单圈。
# 以此拟合 16 轴，约束双前轮心、后轮随动和轮轴方向。运行时 J4 沿用当前圈。
REFERENCE_TICKS = {
    0: 1499, 1: 1082, 2: 1163, 3: 2103, 6: 2595, 7: 1088, 8: 1164, 9: 1993,
    18: 2308, 19: 1973, 20: 2794, 21: 2175, 12: 1793, 13: 2223, 14: 2791, 15: 1925,
}
PITCH_CHANGE_DEG = 24.5
SECOND_TICKS = {
    0: 1502, 1: 1088, 2: 1163, 3: 2103,
    6: 2599, 7: 1088, 8: 1168, 9: 1993,
    18: 2298, 19: 1968, 20: 2796, 21: 2173,
    12: 1797, 13: 2215, 14: 2802, 15: 1924,
}
SECOND_SPEED = 3.0  # °/s，第二段不叠加公共提速倍率
PITCH_ARC_MM = 30.  # 调姿中段前轮心相对机身的最大纵向补偿
POSTURE_MARGIN = cart.FOLLOW_HARD_ERROR_TICKS


def start_targets(pose, initial, model=None):
    """沿用原抬臂和张爪姿态。搭杆时每对舵机依次对应下、上半爪。"""
    if any(initial[i] != init.TARGETS[i] for i in init.POSITION_MODE_IDS) or any(
            (initial[i] - init.TARGETS[i]) % 4096 for i in init.J4_IDS):
        raise ValueError('直达姿态必须从公共初始化的关节零位开始')

    def ticks(key, leg, count):
        values = pose[key][leg]
        if len(values) != count or any(type(v) is not int for v in values):
            raise ValueError(f'{leg} 的 {key} 需要 {count} 个整数刻度')
        return values

    aligned = dict(initial)
    for leg in FRONT:
        ids = init.LEGS[leg]
        for i, delta in zip(ids, ticks('joint_delta_ticks', leg, 4)):
            if abs(delta) > 2048:
                raise ValueError(f'ID{i}直达转角超过180°')
            aligned[i] += delta
    # 两后腿前三轴保持公共零位，只转J4。按本次初始化实际圈数选择最近轮平面。
    model = model if model is not None else cart.Kinematics()
    q = model.angles(initial)
    for k, leg in enumerate(REAR, 2):
        wrist = init.LEGS[leg][3]
        angle, _ = cart.rear_alignment(model, k, q[k])
        aligned[wrist] += round((angle-q[k, 3])*model.encoder_sign[k, 3]/cart.TICK_DEG)
    opened, held = dict(aligned), dict(aligned)
    calibrated, _ = init.initialization_targets()
    for leg in FRONT:
        reference = ticks('front_reference_closed_ticks', leg, 2)
        opening = ticks('front_open_delta_ticks', leg, 2)
        closing = ticks('front_hold_delta_ticks', leg, 2)
        # 第17步原双侧行程相等，将总行程转给下半爪，保持原目标开度。
        if not (0 < sum(opening) * cart.TICK_DEG <= 120 and 0 <= sum(closing) <= 1
                and opening[0] - closing[0] == opening[1] - closing[1] > 0):
            raise ValueError(f'{leg}张合相位或开口方向与第17步不一致')
        travel = sum(opening) - sum(closing)
        closing = (opening[0] - travel, opening[1])
        for j, i in enumerate(init.WHEEL_PAIRS[leg]):
            # wheel_stages 令左半爪精确回正，右侧可能保留最多16 tick负余差。
            # 张开时消除初始化余差，上半爪之后保持同一多圈目标。
            residual = (initial[i] - reference[j] + 2048) % 4096 - 2048
            minimum = -init.PHASE_TOLERANCE if j == 1 else 0
            if calibrated[i] != reference[j] or not minimum <= residual <= 0:
                raise ValueError(f'ID{i}初始化闭合基准与第17步不在同一等效正位')
            if max(abs(opening[j] - residual), abs(closing[j] - residual)) > 2048:
                raise ValueError(f'ID{i}半爪目标偏离初始化超过半圈')
            opened[i] += opening[j] - residual
            held[i] += closing[j] - residual
    return aligned, opened, held


def rear_errors(model, q):
    """两后轮轴方向相反，轮平面均应平行于机身X轴。"""
    return [(cart.rear_heading(model, k, q[k]) + 90.) % 180. - 90. for k in (2, 3)]


def pitch_frame(fraction):
    """第一次调姿坐标系到抬头后机身系的旋转，不含平移。"""
    angle = np.deg2rad(PITCH_CHANGE_DEG * fraction)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rolling_signs(model, q, cfg):
    """按抬头后的模型轮轴在地面参考系中的方向，选择闭轮前进符号。"""
    signs = {}
    for k, leg in enumerate(REAR, 2):
        axis = pitch_frame(1.).T @ model.fk_pose(k, q[k])[:3, 2]
        if not np.isfinite(axis).all() or np.hypot(*axis[:2]) < 1.e-6:
            raise ValueError(f'{leg}轮轴方向不确定')
        if abs(axis[0]) > abs(axis[1])*np.tan(np.deg2rad(3.)):
            raise ValueError(f'{leg}模型轮向偏差超过3°')
        signs[leg] = int(cfg.left_sign[k]) * (1 if axis[1] > 0 else -1)
    return signs


def follow_rear_wheel(model, k, points, frames, start, lower, upper, radius):
    """后轮半爪保持。根据轮架转角估计轮心前后位移，近似薄轮纯滚动。"""
    lower = lower.copy()
    lower[2] = max(0., lower[2])  # 从伸直位进入实测的正屈膝分支
    travel = np.zeros(len(points))
    for _ in range(8):
        path = model.ik_path(k, points + travel[:, None] * frames[:, :, 0], start, lower, upper)
        # J4 使轮轴垂直于参考系前进方向，并选择最靠近原位的等效分支。
        axes = np.array([[model.fk_pose(k, [*q[:3], a])[:3, 2] for a in (0., 90.)]
                         for q in path])
        x0, x90 = np.einsum('nij,nj->in', axes, frames[:, :, 0])
        if np.any(np.hypot(x0, x90) < 1e-6):
            raise ValueError(f'L{k+1}后轮朝向无确定解')
        wrist = np.rad2deg(np.arctan2(-x0, x90))
        path[:, 3] = wrist + 180. * np.rint((start[3] - wrist) / 180.)
        path[0] = start
        # 轮架 X 轴在参考系 XZ 平面内的俯仰增量决定闭轮滚动距离。
        radial = np.array([model.fk_pose(k, q)[:3, 0] for q in path])
        world = np.einsum('nji,nj->ni', frames, radial)
        angle = np.unwrap(np.arctan2(world[:, 2], world[:, 0]))
        estimate = -radius * (angle - angle[0])
        if np.max(abs(estimate - travel)) < .25:
            return path
        travel = estimate
    raise ValueError(f'L{k+1}后轮随动位移未收敛，禁止二次调姿')


def second_posture_samples(model, start, rows, radius):
    """以第一段两前爪为参考抬头。四腿沿同一俯仰进度逆解，后轮允许前后移动。"""
    goal = start.copy()
    for i, tick in SECOND_TICKS.items():
        if i in init.J4_IDS:
            tick += 4096 * round((start[i] - tick) / 4096)
        goal[i] = tick
    bounds = {i: init.initialization_bounds(i, rows[i]) for i in init.IDS}
    for i in init.POSITION_MODE_IDS:
        lo, hi = bounds[i]
        if not lo + POSTURE_MARGIN <= goal[i] <= hi - POSTURE_MARGIN:
            raise ValueError(f'ID{i}抬头目标与实读限位余量不足 {POSTURE_MARGIN} tick，核对标定')
    q0, q1 = model.angles(start), model.angles(goal)
    p0, p1 = (np.array([model.fk(k, q) for k, q in enumerate(pose)]) for pose in (q0, q1))
    t = cart.smooth_fraction(np.linspace(0., 1., 161))
    frames = np.array([pitch_frame(f) for f in t])
    a, b = p0[:2].mean(axis=0), p1[:2].mean(axis=0)
    center = a + t[:, None] * (b - a)
    # 直线过渡会使前臂在中段过度屈肘。让机身相对抓点稍后移，再回到
    # 原拟合终点。四腿使用同一个机身变换，t²(1-t) 在 2/3 处达到 4/27。
    center[:, 0] += PITCH_ARC_MM * (27. / 4.) * t**2 * (1. - t)
    samples = [start.copy() for _ in t]
    for k, ids in enumerate(init.LEGS.values()):
        lo, hi = joint_limits(model, k, bounds)
        points = center + frames @ (p0[k] - a)
        points[0] = p0[k]
        if k < 2:
            path = model.ik_path(k, points, q0[k], lo, hi)
            path[:, 3] = q0[k, 3] + t * (q1[k, 3] - q0[k, 3])
        else:
            path = follow_rear_wheel(model, k, points, frames, q0[k], lo, hi, radius)
        # 平滑吸收终点刻度取整及轮架近似产生的小量差异，拒绝不匹配的初态。
        residual = q1[k] - path[-1]
        if max(abs(residual)) > 1.:
            raise ValueError(f'L{k+1}抬头逆解偏离拟合姿态超过 1°')
        path += t[:, None] * residual
        if np.max(abs(np.diff(path, axis=0))) > cart.IK_MAX_STEP_DEG:
            raise ValueError(f'L{k+1}抬头关节轨迹不连续')
        ticks = model.zero[k] + path * model.encoder_sign[k] / cart.TICK_DEG
        for sample, values in zip(samples, ticks):
            sample.update(zip(ids, values))
    samples[0], samples[-1] = start.copy(), goal
    return samples


def check_curve_limits(stage, rows):
    """检查最终下发样条的所有分段端点和区间内极值，单位为编码器 tick。"""
    ranges = {}
    for i, curve in zip(cart.IDS, stage.curves, strict=True):
        if not np.isfinite(curve.c).all():
            raise ValueError(f'{stage.name} ID{i}曲线系数非有限值')
        # SciPy 将恒定区间的导数零点表示为区间起点及 NaN。
        roots = curve.derivative().roots(extrapolate=False)
        points = np.r_[curve.x, roots[np.isfinite(roots)]]
        values = curve(points) + (stage.tick_offsets or {}).get(i, 0)
        low, high = init.initialization_bounds(i, rows[i])
        margin = POSTURE_MARGIN if stage.kind == 'second_posture' and i in init.POSITION_MODE_IDS else 0
        lower, upper = low + margin, high - margin
        if not np.isfinite(values).all() or values.min() < lower - 1e-7 or values.max() > upper + 1e-7:
            raise ValueError(f'{stage.name} ID{i}整段范围 {values.min():.2f}～{values.max():.2f} tick，'
                             f'实读限位 {low}～{high} tick，要求余量 {margin} tick')
        ranges[i] = [float(values.min()), float(values.max())]
    return ranges


class ObstacleController(cart.CartController):
    uses_rod_plan = False
    plan_method = 'lower_claw_two_manual_postures'
    manual_commands = ('adjust_posture', 'second_posture', 'roll')
    planning_text = '正在预检抬臂、张合爪和两次独立调姿。'
    output_dir = OUTPUT
    opening_limits_by_leg = dict(L1=120., L2=120., L3=110., L4=110.)
    ready_text = '预检通过。确认外部支撑可靠、车杆在运动范围外、四腿周围净空充足，再开始抬臂。'
    done_text = '合爪已到位，24台保持。请确认双爪抓稳、机身支撑和运动空间充足，点击“4 调整姿势”后才会调姿。'

    def __init__(self, port, baud):
        pose = cart.cart_defaults()['obstacle_start']
        pose.update(push_speedup=SPEEDUP, initialization_speed_scale=SPEEDUP)
        super().__init__(pose, port, baud)
        if self.model.model_id != pose['model_id']:
            raise ValueError('共享运动学模型与第17步参考计划不一致，请核对姿态')
        self.io.operating_modes = dict(cart.CART_OPERATING_MODES)
        self.io.initialization_speed = init.INITIALIZE_SPEED_DEG_S * SPEEDUP
        self.io.initialization_wheel_speed = init.WHEEL_SPEED_DEG_S * SPEEDUP
        self.io.initialization_speed_limit = self.io.initialization_speed

    def make_plan(self, initial):
        aligned, opened, held = start_targets(self.config, initial, self.model)
        q = self.model.angles(aligned)
        if not np.allclose(q[:2, 1], -180.) or max(map(abs, rear_errors(self.model, q))) > cart.TICK_DEG:
            raise ValueError('第17步目标的双前臂J2或后轮转向与直立对正姿态不符')
        points = np.array([self.model.fk(k, p) for k, p in enumerate(q)])
        rows = self.io.initial_rows
        profiles = dict(_base_profiles=self.io.base_profiles, _rotate_profiles=self.io.rotate_profiles,
                        push_speedup=self.config['push_speedup'])
        stages, current = [], initial
        for name, kind, goal, gate in (
            ('双臂同步抬升，后腿前三轴保持零位，仅J4对正X轴', 'position', aligned, ''),
            ('双前爪同步张开', 'open', opened,
             '双前爪已张开并保持。放入车杆，确认两侧均已入爪、双手离开轮爪后再合爪。'),
            ('下半爪 ID4、ID10 同步合拢，上半爪 ID5、ID11 保持', 'close', held, ''),
        ):
            samples = [{i: current[i] + (goal[i] - current[i]) * t for i in cart.IDS}
                       for t in cart.smooth_fraction(np.linspace(0., 1., 101))]
            stage = cart.interpolate_cart_stage(name, kind, -1, current, samples, rows, profiles,
                                                self.motion_speed_scale, gate=gate, tcp=points)
            if kind == 'close' and set(stage.active) != {4, 10}:
                raise ValueError('合爪阶段仅允许 ID4、ID10 改变目标')
            self.check_path(stage, initial)
            stages.append(stage)
            current = stage.goal

        # 在规划线程预检，但不放入自动阶段队列。仅由独立调姿命令取出。
        goal = held.copy()
        goal.update({i: round(deg / cart.TICK_DEG) for i, deg in POSTURE_DEG.items()})
        samples = [{i: held[i] + (goal[i] - held[i]) * t for i in cart.IDS}
                   for t in cart.smooth_fraction(np.linspace(0., 1., 101))]
        points = np.array([self.model.fk(k, p) for k, p in enumerate(self.model.angles(goal))])
        posture = cart.interpolate_cart_stage(
            '调整姿势：ID1、7 → 204°，ID2、8 → 168°', 'adjust_posture', -1,
            held, samples, rows, profiles, POSTURE_SPEED / cart.JOINT_SPEED, tcp=points)
        if set(posture.active) != set(POSTURE_DEG):
            raise ValueError('调姿只允许改变 ID1、2、7、8 的目标')
        self.check_path(posture, initial)
        self.posture = posture
        samples = second_posture_samples(self.model, posture.goal, rows, self.io.cfg.radius)
        q = self.model.angles(samples[-1])
        if max(map(abs, rear_errors(self.model, q))) > 3.:
            raise ValueError('抬头后轮方向超出机身坐标系 3° 容差')
        points = np.array([self.model.fk(k, p) for k, p in enumerate(q)])
        second = cart.interpolate_cart_stage(
            '第二次调姿：前腿屈肘、机身抬头，后腿随动', 'second_posture', -1,
            posture.goal, samples, rows, dict(profiles, push_speedup=1.),
            SECOND_SPEED / cart.JOINT_SPEED, tcp=points)
        if (second.sample(0.) != posture.goal or second.sample(second.duration) != samples[-1]
                or not set(second.active) <= SECOND_TICKS.keys()):
            raise ValueError('二次调姿目标不连续或改变了轮爪目标')
        second.geometry_config.update(pitch_change_deg=PITCH_CHANGE_DEG, reference_ticks=REFERENCE_TICKS,
                                      pitch_arc_mm=PITCH_ARC_MM)
        self.check_path(second, initial)
        self.second = second
        self.ready_text += (f' 抬臂和张爪计划共{sum(s.duration for s in stages[:2]):.1f}秒。'
                            f'第二次调姿计划{second.duration:.1f}秒，J1～J3全程预留至少{POSTURE_MARGIN} tick。')
        return stages

    def follow_pacing(self, stage, errors):
        if stage.kind != 'second_posture':
            return super().follow_pacing(stage, errors)
        # ID7 负载偏差接近 3° 时减小四腿共同时间步，限制下一条指令的预计误差。
        limit = cart.CART_POSITION_TOLERANCE_TICKS
        return max(.20, min(1., (limit - errors[7]) / 6.)), {7: limit}

    def roll_stage(self, held):
        # 只在收到行走指令后按当前多圈目标规划一段，不累加实测跟随误差。
        if any(held[i] != self.second.goal[i] for i in cart.IDS if i not in REAR_WHEELS):
            raise ValueError('第二次调姿目标已变化，禁止行走')
        signs = rolling_signs(self.model, self.model.angles(held), self.io.cfg)
        samples = cart.rear_push_samples(held, signs, cart.PUSH_STEP_MM, self.io.cfg.radius)
        profiles = dict(_base_profiles=self.io.base_profiles, _rotate_profiles=self.io.rotate_profiles,
                        push_speedup=1., rear_roll_speedup=ROLL_SPEEDUP, _rear_drive_sign=signs)
        stage = cart.interpolate_cart_stage(
            f'保持调姿，后轮前进 {cart.PUSH_STEP_MM} mm', 'rear_roll', -1,
            held, samples, self.io.initial_rows, profiles, cart.CART_SPEED_SCALE * ROLL_SPEEDUP,
            tcp=self.second.tcp_goal)
        if stage.sample(0.) != held or set(stage.active) != set(REAR_WHEELS):
            raise ValueError('行走起点或驱动轴不符')
        for leg in REAR:
            left, right = init.WHEEL_PAIRS[leg]
            if (held[left]+held[right] != self.second.goal[left]+self.second.goal[right]
                    or stage.goal[left]+stage.goal[right] != held[left]+held[right]
                    or (stage.goal[left]-held[left])*signs[leg] <= 0):
                raise ValueError(f'{leg}闭轮相位或前进方向不符')
        stage.geometry_config['planned_tick_ranges'] = check_curve_limits(stage, self.io.initial_rows)
        return stage

    def endpoint_ok(self, stage, rows):
        if stage.kind != 'rear_roll':
            return super().endpoint_ok(stage, rows)
        # 共享循环在滚动中每轮调用，不能在此要求正在转动的轮子已经停稳。
        q = self.model.angles({i:r['position'] for i,r in rows.items()})
        try:
            return (max(map(abs, rear_errors(self.model, q))) <= 3.
                    and rolling_signs(self.model, q, self.io.cfg) == stage.geometry_config['_rear_drive_sign'])
        except ValueError:
            return False

    def manual_plan(self, command, stage, targets, rows, paused):
        if paused or (stage.kind, command) not in (
                ('close', 'adjust_posture'), ('adjust_posture', 'second_posture'),
                ('second_posture', 'roll'), ('rear_roll', 'roll')):
            raise ValueError('必须按顺序分别确认调姿，暂停时只能恢复当前段。')
        if targets != stage.goal or not self.endpoint_ok(stage, rows):
            raise ValueError('当前姿态或停稳回读未达标，保持等待。请核对夹持和支撑。')
        if command == 'adjust_posture':
            self.done_text = ('第一次调姿到位，24台保持。第二段将屈肘抬头，后轮可前后移动。'
                              '须可靠承托并允许机身俯仰，确认车杆无卡阻、轮下净空后再点第5步。')
            return [self.posture]
        if command == 'roll':
            if not self.endpoint_status(stage, rows)['ok']:
                raise ValueError('姿态、闭轮相位或停稳未达标，禁止行走')
            roll = self.roll_stage(targets)
            if not self.endpoint_ok(roll, rows):
                raise ValueError('后轮方向未对正，禁止行走')
            self.done_text = '本段行走结束，保持姿态。请确认支撑、夹持和前方净空，再点击行走。'
            return [roll]
        self.done_text = '第二次调姿到位，保持等待。确认后轮接地、车轮可滚动、支撑可靠且前方净空，再点击行走。'
        return [self.second]

    def front_lateral_gap(self, q, radius):
        """调姿时沿机身 Y 轴检查两前腿的分离间隙，单位 mm。"""
        inner = []
        for k, sign in ((0, -1), (1, 1)):
            centers = self.model.joint_centers(k, q[k])
            # 连杆沿用 leg_pair_clearance 的 25 mm 胶囊。轮爪采用 cart_mujoco
            # 的半厚 24 mm 圆柱，TCP 的 Z 轴为轮轴，投影包含整个轮缘。
            ny = min(1., abs(self.model.fk_pose(k, q[k])[1, 2]))
            extent = 24. * ny + radius * np.sqrt(1. - ny**2)
            inner.append(min(np.min(sign * centers[:, 1]) - 25.,
                             sign * centers[-1, 1] - extent))
        return sum(inner)

    def check_path(self, stage, initial):
        stage.geometry_config['planned_tick_ranges'] = check_curve_limits(stage, self.io.initial_rows)
        radius = self.io.cfg.radius
        zero = self.model.angles(initial)
        ground = min(self.model.fk(k, p)[2] for k, p in enumerate(zero)) - radius
        knots = stage.curves[0].x
        for t in stage.duration * np.sort(np.r_[knots, (knots[1:]+knots[:-1])/2]):
            sample = stage.sample(t)
            cart.check_cart_limits(stage.name, sample, self.io.initial_rows, upright=True)
            if stage.kind == 'second_posture':
                if any(sample[i] != self.posture.goal[i] for i in init.WHEEL_IDS):
                    raise ValueError('二次调姿禁止改变八个半爪的目标')
            elif any(sample[i] != initial[i] for i in REAR_JOINTS):
                raise ValueError('准备或调姿改变了后腿前三轴的初始化目标')
            if any(sample[i] != initial[i] for i in REAR_WHEELS):
                raise ValueError('准备阶段禁止改变后轮半爪目标')
            for leg in FRONT:
                phase = sum(sample[i] - initial[i] for i in init.WHEEL_PAIRS[leg])
                if not 0 <= phase * cart.TICK_DEG <= 120:
                    raise ValueError(f'{leg}开合轨迹越界')
            if stage.kind not in ('position', 'adjust_posture', 'second_posture'):
                continue  # 张合阶段只改变半爪。
            q = self.model.angles(sample)
            for k, p in enumerate(q):
                if self.model.fk(k, p)[2] - radius < ground - 1.:
                    raise ValueError(f'L{k+1}轮爪模型包络低于名义地面')
                for j in range(k):
                    if stage.kind in ('adjust_posture', 'second_posture') and (j, k) == (0, 1):
                        gap = self.front_lateral_gap(q, radius)
                    else:
                        gap = cart.leg_pair_clearance(self.model, q, j, k, radius)
                    if gap < 5.:
                        raise ValueError(f'{stage.name}：L{j+1}与L{k+1}模型间距不足5 mm')

    def endpoint_status(self, stage, rows):
        q = self.model.angles({i: rows[i]['position'] for i in cart.IDS})
        points = np.array([self.model.fk(k, p) for k, p in enumerate(q)])
        error = float(np.max(np.linalg.norm(points - stage.tcp_goal, axis=1)))
        limits = [3., 3.]
        heading = rear_errors(self.model, q)
        heading_ok = all(abs(a) <= limit for a, limit in zip(heading, limits))
        tolerance = cart.CART_TCP_TOLERANCE_MM
        phases = {leg: abs(sum(rows[i]['position'] - stage.goal[i] for i in init.WHEEL_PAIRS[leg]))
                  for leg in (*FRONT, *REAR)}
        # 等待放杆时也要复核单轴误差，两半爪相反方向的偏差会在相位和中抵消。
        pending = [i for i in cart.IDS if abs(rows[i]['velocity']) > 1 or
                   abs(rows[i]['position'] - stage.goal[i]) > cart.CART_POSITION_TOLERANCE_TICKS]
        ok = (not pending and error <= tolerance and heading_ok
              and all(p <= init.PHASE_TOLERANCE for p in phases.values()))
        return dict(ok=ok, error_mm=error, tolerance_mm=tolerance,
                    heading_ok=heading_ok, heading_deg=heading, heading_limits_deg=limits,
                    phase_error_ticks=phases, unsettled_ids=pending, capture_ok=True)

    def continue_blocked(self, stage, rows):
        if not stage.gate:
            return
        status = self.endpoint_status(stage, rows)
        if status['ok']:
            return
        details = []
        for i in status['unsettled_ids']:
            v = rows[i]['velocity']
            error = rows[i]['position'] - stage.goal[i]
            if abs(v) > 1:
                details.append(f'ID{i}速度回读{v}，要求绝对值≤1')
            if abs(error) > cart.CART_POSITION_TOLERANCE_TICKS:
                details.append(f'ID{i}位置误差{error:+d} tick')
        if not status['heading_ok']:
            details.append('后轮方向超差')
        if status['error_mm'] > status['tolerance_mm']:
            details.append(f'轮心误差{status["error_mm"]:.2f} mm')
        if not details:
            details.append('轮爪相位超差')
        return dict(text='、'.join(details)+'。保持当前目标，检查稳定后再确认。', endpoint=status)


class ObstacleApp(CartApp):
    def __init__(self, root, port, baud):
        self.root, self.port, self.baud = root, port, baud
        self.controller, self.closing, self.error = None, False, ''
        self.stage_kind, self.state = None, 'idle'
        root.title('轮爪机器人 · 实验三 · 合爪、调姿与后轮行走【实机】')
        root.geometry('1120x790')
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='抬臂张爪 → 人工搭杆 → 合爪保持 → 两次手动调姿 → 点击行走',
                  font=('', 13)).pack(anchor='w', pady=(0, 10))
        for text in (
            '抬臂时后腿 J1～J3 保持零位，仅 J4 对正。调姿完成后保持力矩并持续回读。',
            '合爪仅 ID4、ID10 各收约93.2°，ID5、ID11 保持张开目标。请先空载核对上下方向和行程。',
            '全程承托机身并防倾。先移开车杆，等提示张开到位再搭杆，双手离开后确认合爪。',
            '第4步仅调整 ID1、7 至 204° 和 ID2、8 至 168°，双爪会向内靠近。到位后保持等待。',
            '第5步前腿屈肘、机身抬头，后轮可前后随动。八个半爪保持目标。须外部承托、防倾并留足活动空间。',
            f'第6步每次点击行走 {cart.PUSH_STEP_MM} mm（指令距离）。先确认小车解锁、后轮接地、支撑可随动、前方无障碍。',
            '无力、倾角和打滑反馈。运行中单次丢包先冻结目标，重读稳定后人工确认。结束、Esc、关窗或持续故障会尝试卸力。'):
            ttk.Label(frame, text=text, wraplength=1020).pack(anchor='w', pady=2)
        self.entries = []
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x', pady=(12, 0))
        self.init_button = ttk.Button(buttons, text='1 初始化并预检', command=self.initialize)
        self.continue_button = ttk.Button(buttons, text='2 抬臂并张开双爪', command=self.advance, state='disabled')
        self.posture_button = ttk.Button(buttons, text='4 调整姿势', state='disabled',
                                         command=lambda: self.drive_command('adjust_posture'))
        self.second_button = ttk.Button(buttons, text='5 再次调整姿势', state='disabled',
                                        command=lambda: self.drive_command('second_posture'))
        self.roll_button = ttk.Button(buttons, text=f'6 行走 {cart.PUSH_STEP_MM} mm', state='disabled',
                                      command=lambda: self.drive_command('roll'))
        self.pause_button = ttk.Button(buttons, text='暂停并保持', command=lambda: self.drive_command('pause'),
                                       state='disabled')
        self.end_button = ttk.Button(buttons, text='结束并卸力', command=self.end, state='disabled')
        for button in (self.init_button, self.continue_button, self.posture_button, self.second_button,
                       self.roll_button, self.pause_button, self.end_button):
            button.pack(side='left', padx=3)
        self.build_link_button(buttons)
        self.build_monitor(frame, frame, OUTPUT.name)
        self.status.set('尚未连接。请先可靠承托机身，点击初始化后会驱动实机。')

    def initialize(self):
        try:
            self.controller = ObstacleController(self.port, self.baud)
        except Exception as exc:
            messagebox.showerror('合爪准备参数错误', str(exc))
            return
        self.error = ''
        self.init_button.configure(state='disabled')
        self.end_button.configure(state='normal')
        self.torque.set('实测力矩待回读')
        self.joint_status.set('初始化中，表内旧读数不代表当前状态')
        self.controller.start()

    def update_drive_buttons(self, state):
        ready = state == 'done' and self.stage_kind == 'close'
        self.posture_button.configure(state='normal' if ready else 'disabled')
        second_ready = state == 'done' and self.stage_kind == 'adjust_posture'
        self.second_button.configure(state='normal' if second_ready else 'disabled')
        roll_ready = state == 'done' and self.stage_kind in ('second_posture', 'rear_roll')
        self.roll_button.configure(state='normal' if roll_ready else 'disabled')
        self.pause_button.configure(state='normal' if state == 'moving' else 'disabled')

    def update_actions(self):
        label = None
        if self.paused:
            label = '确认稳定，恢复本段'
        elif self.state == 'waiting':
            label = {None: '2 抬臂并张开双爪', 'open': '3 车杆已放好，确认合爪'}.get(self.stage_kind)
        self.continue_button.configure(text=label or '确认后继续', state='normal' if label else 'disabled')
        self.drive_controls(self.state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=init.DEFAULT_PORT)
    parser.add_argument('--baud', type=int, default=1000000)
    args = parser.parse_args()
    root = tk.Tk()
    ObstacleApp(root, args.port, args.baud)
    root.mainloop()


if __name__ == '__main__':
    main()
