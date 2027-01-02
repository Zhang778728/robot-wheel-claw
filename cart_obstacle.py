"""实验三实机入口。手动调姿后连续滚动，向前对正后同步张开两后爪。"""
import argparse
from dataclasses import replace
import math
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

import cart_motion as cart
from cart_push import CartApp
import gait_motion as gait
import initialize_robot as init
import path_motion as path
from path_canvas import DrawingSurface


FRONT = ('L1', 'L2')
REAR = ('L3', 'L4')
FRONT_IDS = tuple(i for leg in FRONT for i in (*init.LEGS[leg], *init.WHEEL_PAIRS[leg]))
REAR_WHEELS = tuple(i for leg in REAR for i in init.WHEEL_PAIRS[leg])
REAR_JOINTS = tuple(i for leg in REAR for i in init.LEGS[leg][:3])
REAR_WRISTS = tuple(init.LEGS[leg][3] for leg in REAR)
SPEEDUP = 2.
OUTPUT = cart.ROOT / 'matlab_sim/output/cart_obstacle'
TRANSFER_Z_TOLERANCE_MM = 1.5
TURN = 4096
POSTURE_DEG = {1: 204., 7: 204., 2: 168., 8: 168.}  # Wizard 绝对编码器角
POSTURE_SPEED = 2.0  # 原调姿峰值，°/s，实机按 SPEEDUP 提速。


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


def rear_travel(targets, origin, signs):
    """弯道允许内外轮行程不同，每只轮爪仍须保持闭合相位和连续圈数。"""
    if any(targets[i] != origin[i] for i in cart.IDS if i not in REAR_WHEELS):
        raise ValueError('支撑姿态或后轮转向未回到直行目标')
    progress = []
    for leg in REAR:
        a, b = [(targets[i]-origin[i])*signs[i] for i in init.WHEEL_PAIRS[leg]]
        if a != b or a < 0:
            raise ValueError(f'{leg}闭合相位或累计行程异常')
        progress.append(int(a))
    return tuple(progress)


def roll_ticks(targets, origin, signs):
    """仅在两侧相位相同时，才能等距离向前滚到开口同时朝下。"""
    a, b = rear_travel(targets, origin, signs)
    if (a-b) % TURN:
        raise ValueError('转弯后两轮相位不同，等距前进不能同时对正，已禁止切换爪式')
    return max(a,b)


class PathStage(cart.Stage):
    def sample(self, elapsed):
        t = min(self.duration, max(0., elapsed))
        cfg = self.geometry_config
        targets = dict(cfg['origin'])
        for k, leg in enumerate(REAR):
            ticks = round(float(self.curves[k](t))/cart.TICK_DEG)
            for i in init.WHEEL_PAIRS[leg]:
                targets[i] += cfg['signs'][i]*ticks
            targets[REAR_WRISTS[k]] += round(float(self.curves[k+2](t))/cart.TICK_DEG)
        return targets


class RollStage(cart.Stage):
    """单一整刻度进度同时驱动四轴。加速、匀速、减速均用已获准的轨迹时间。"""
    def sample(self, elapsed):
        cfg = self.geometry_config
        t = min(self.duration, max(0., elapsed))
        ramp, rate = cfg['ramp_s'], cfg['ticks_per_s']
        if t < ramp:
            pos = .5*rate*t*t/ramp
        elif t < self.duration-ramp:
            pos = rate*(t-.5*ramp)
        else:
            pos = cfg['travel_ticks']-.5*rate*(self.duration-t)**2/ramp
        remaining = cfg['travel_ticks']-round(pos)
        result = dict(self.goal)
        for i, sign in cfg['signs'].items():
            result[i] -= sign*remaining
        return result


class ObstacleController(cart.CartController):
    uses_rod_plan = False
    plan_method = 'lower_claw_posture_rear_drive'
    manual_commands = ('adjust_posture', 'roll', 'switch_gait', 'stride', 'drive_path')
    planning_text = '正在预检搭杆、调姿、后轮滚动和已启用的后爪步态。'
    output_dir = OUTPUT
    opening_limits_by_leg = dict(L1=120., L2=120., L3=110., L4=110.)
    ready_text = '预检通过。确认外部支撑可靠、车杆在运动范围外、四腿周围净空充足，再开始抬臂。'
    done_text = '合爪已到位，24台保持。请确认双爪抓稳、机身支撑和运动空间充足，点击“4 调整姿势”后才会调姿。'

    def __init__(self, port, baud, pad_drop_mm=None):
        pose = cart.cart_defaults()['obstacle_start']
        pose.update(continuous_roll=True, push_speedup=SPEEDUP, initialization_speed_scale=SPEEDUP)
        if pad_drop_mm is not None and (set(pad_drop_mm) != set(REAR) or
                any(not math.isfinite(v) or v <= 0 for v in pad_drop_mm.values())):
            raise ValueError('请分别填写L3、L4张爪后爪底向下增加的正数毫米值，或两项都留空仅滚动')
        pose['pad_drop_mm'] = pad_drop_mm
        super().__init__(pose, port, baud)
        if self.model.model_id != pose['model_id']:
            raise ValueError('共享运动学模型与第17步参考计划不一致，请核对姿态')
        self.io.operating_modes = dict(cart.CART_OPERATING_MODES)
        self.io.initialization_speed = init.INITIALIZE_SPEED_DEG_S * SPEEDUP
        self.io.initialization_wheel_speed = init.WHEEL_SPEED_DEG_S * SPEEDUP
        self.io.initialization_speed_limit = self.io.initialization_speed
        self.config['roll_speed_deg_s'] = cart.REAR_SPEED*self.motion_speed_scale*SPEEDUP
        self.gait_error = ''
        self.pending_path = None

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
        # 轮式、爪式一律从调姿后的实际量化目标接续，固定两条前腿全部12轴。
        self.held = posture.goal
        self.drive_text = '调姿完成。确认抓稳、后轮接地、前方净空和防倾支撑后再选择驱动方式。'
        self.signs = {}
        for k, leg in enumerate(REAR, 2):
            sign = int(self.io.cfg.left_sign[k])*cart.rear_alignment(self.model, k, q[k])[1]
            left, right = init.WHEEL_PAIRS[leg]
            self.signs.update({left:sign, right:-sign})
        # 留下一整圈多圈坐标余量用于张爪。连续滚动到最后一个完整正位即保持。
        room = []
        for i, sign in self.signs.items():
            lo, hi = init.initialization_bounds(i, rows[i])
            room.append(hi-self.held[i] if sign > 0 else self.held[i]-lo)
        self.max_roll_ticks = (min(room)//TURN-1)*TURN
        if self.max_roll_ticks <= 0:
            raise ValueError('后轮本次多圈坐标余量不足，不能连续滚动')
        self.roll_template = self.rolling_stage(self.held, self.max_roll_ticks, 'rear_roll')
        try:
            self.prepare_gait(self.held, rows)
        except ValueError as exc:
            # 单独记录步态不可用的原因，允许用户继续用已预检的滚动模式。
            self.gait_error = str(exc)
            self.ready_text += ' 后爪蹬地不可用。' + self.gait_error
            self.drive_text += ' 后爪蹬地不可用。' + self.gait_error
        self.ready_text += f' 实机提速目标{SPEEDUP:g}倍，抬臂和张爪计划共{sum(s.duration for s in stages[:2]):.1f}秒。'
        return stages

    def rolling_stage(self, start, ticks, kind):
        used = max(rear_travel(start, self.held, self.signs))
        if not 0 <= ticks <= self.max_roll_ticks-used:
            raise ValueError('前进量超出后轮剩余多圈范围')
        goal = dict(start)
        for i, sign in self.signs.items():
            goal[i] += sign*ticks
        cart.check_cart_limits('后轮滚动', goal, self.io.initial_rows, upright=True)
        profiles = cart.stage_profiles(self.io.base_profiles, self.io.rotate_profiles,
                                       kind, -1, self.config, self.io.initial_rows)
        # 四轴共用最慢一台的速度。短距离对正采用三角速度曲线，零距离只停稳核对。
        accel = cart.JOINT_ACCEL*(self.motion_speed_scale*SPEEDUP)**2/2/cart.TICK_DEG
        vmax = min(self.config['roll_speed_deg_s'],
                   min(profiles[i] for i in REAR_WHEELS)*cart.VELOCITY_UNIT/1.05)/cart.TICK_DEG
        speed = min(vmax, math.sqrt(ticks*accel))
        ramp = speed/accel if ticks else .25
        duration = ticks/speed+ramp if ticks else 2*ramp
        cfg = dict(push_speedup=SPEEDUP, signs=self.signs, travel_ticks=ticks,
                   ticks_per_s=speed, ramp_s=ramp)
        name = ('后轮持续向前滚动，点击暂停保持' if kind == 'rear_roll' else
                f'双后轮向前对正 {ticks*math.tau*self.io.cfg.radius/TURN:.1f} mm')
        stage = RollStage(name, kind, -1, [], duration, goal, REAR_WHEELS,
                          tcp_goal=self.posture.tcp_goal, geometry_config=cfg)
        if stage.sample(0.) != start or stage.sample(duration) != goal:
            raise ValueError('后轮滚动起止目标不连续')
        return stage

    def plan_path(self, raw, smoothing, start):
        """由画板后台线程预检。只使用本会话初始化回读和已经停住的目标快照。"""
        used = rear_travel(start, self.held, self.signs)
        rows = self.io.initial_rows
        profiles = cart.stage_profiles(self.io.base_profiles, self.io.rotate_profiles,
                                       'path_drive', -1, self.config, rows)
        scale = self.motion_speed_scale*SPEEDUP
        def speed(ids, requested):
            return min(requested,min(profiles[i] for i in ids)*cart.VELOCITY_UNIT/1.05)
        cfg = replace(self.io.cfg,
                      wheel_speed=speed(REAR_WHEELS,self.config['roll_speed_deg_s']),
                      steer_speed=speed(REAR_WRISTS,cart.JOINT_SPEED*scale),
                      wheel_accel=min(self.io.cfg.wheel_accel,cart.JOINT_ACCEL*scale**2),
                      steer_accel=min(self.io.cfg.steer_accel,cart.JOINT_ACCEL*scale**2))
        centers = self.posture.tcp_goal[2:,:2]
        plan = path.make_turning_plan(raw,cfg,centers,smoothing)
        metadata = dict(origin=dict(start), signs=dict(self.signs), push_speedup=SPEEDUP)
        stage = PathStage(f'推车轨迹 {plan.arc[-1]:.1f} mm，航向变化 {math.degrees(plan.yaw[-1]):+.1f}°',
                          'path_drive', -1, plan.axes, float(plan.times[-1]), {},
                          REAR_WHEELS+REAR_WRISTS, tcp_goal=self.posture.tcp_goal,
                          geometry_config=metadata)
        stage.goal = stage.sample(stage.duration)
        if stage.sample(0.) != start:
            raise ValueError('轨迹起点与保持目标不一致')
        # 四条曲线在各节点之间均单调，检查所有节点的范围即可覆盖中间目标。
        for k, leg in enumerate(REAR):
            last = round(float(plan.axes[k](stage.duration))/cart.TICK_DEG)
            if used[k]+last > self.max_roll_ticks:
                raise ValueError(f'{leg}本次多圈余量不足，请缩短路线')
            i = REAR_WRISTS[k]
            lo, hi = init.initialization_bounds(i,rows[i])
            wrist = start[i]+np.rint(plan.axes[k+2](plan.times)/cart.TICK_DEG)
            if not np.all((wrist>=lo) & (wrist<=hi)):
                raise ValueError(f'{leg}转向目标超出本次设备限位')
        cart.check_cart_limits(stage.name,stage.goal,rows,upright=True)
        rear_travel(stage.goal,self.held,self.signs)
        return plan, stage

    def check_fixed_front(self, stage):
        if any(i in stage.active or stage.goal[i] != self.held[i] or
               np.any(stage.curves[cart.IDS.index(i)].c[:-1]) or
               np.any(stage.curves[cart.IDS.index(i)].c[-1] != self.held[i]) for i in FRONT_IDS):
            raise ValueError(f'{stage.name}改变了前腿或前爪目标')

    def prepare_gait(self, held, rows):
        if self.config['pad_drop_mm'] is None:
            raise ValueError('未填两后爪的实测下伸量，本次仅支持滚动。')
        # 本次初始化正位已由现场确认朝下，实际滚动后只平移完整圈。
        calibrated, _ = init.initialization_targets()
        self.zero = dict(held)
        for leg in REAR:
            left, right = init.WHEEL_PAIRS[leg]
            residual = (held[right] - calibrated[right] + 2048) % 4096 - 2048
            if (held[left] - calibrated[left]) % 4096 or not -init.PHASE_TOLERANCE <= residual <= 0:
                raise ValueError(f'{leg}闭合基准与轮爪标定不一致')
            self.zero[right] -= residual
        self.rear_open, self.rear_prep = self.paired_transfer(held, rows)
        current = self.rear_prep.goal
        # 两侧张爪落脚的轮心高度可不同。后续步态以这两个目标为起点，不再重复预弯。
        plan = gait.build_gait_plan(dict(gait.DEFAULTS, cycles=2), current, rows, self.model, rear_only=True)
        profiles = cart.stage_profiles(self.io.base_profiles, self.io.rotate_profiles,
                                       'gait', -1, self.config, rows)
        for stage in plan:
            self.check_fixed_front(stage)
            if stage.sample(0.) != current:
                raise ValueError('后腿步态分段目标不连续')
            current = stage.goal
            # 使用原步态相位和路径，时长匹配本任务的速度倍率和当次设备档位。
            stage.geometry_config = dict(stage.geometry_config, push_speedup=SPEEDUP)
            stage.duration *= max(1., gait.GAIT_SPEED_SCALE / (self.motion_speed_scale*SPEEDUP))
            for i in stage.active:
                peak = cart.derivative_max(stage.curves[cart.IDS.index(i)], 1) * cart.TICK_DEG
                stage.duration = max(stage.duration, 1.05 * peak / (profiles[i] * cart.VELOCITY_UNIT))
        self.start_gait, self.repeat_gait = plan[:-2], plan[-2:]
        if self.start_gait[-1].goal != self.repeat_gait[-1].goal:
            raise ValueError('后腿步态未形成可重复周期')

    def paired_transfer(self, held, rows):
        """先仅开四个半爪，单独确认后才允许双后腿同步预弯和转腕。"""
        q0 = self.model.angles(held)
        nominal = np.array([self.model.fk(k, q) for k, q in enumerate(q0)])
        metadata = dict(_base_profiles=self.io.base_profiles, _rotate_profiles=self.io.rotate_profiles,
                        push_speedup=SPEEDUP, opened_legs=REAR)
        opened = gait.opened_targets(self.zero, rows, legs=REAR)
        u = cart.smooth_fraction(np.linspace(0., 1., 101))
        samples = [dict(held) for _ in u]
        for n, sample in enumerate(samples):
            for i in REAR_WHEELS:
                sample[i] += (opened[i]-held[i])*u[n]
        opening = cart.interpolate_cart_stage(
            'L3、L4 同步张爪，全部腿关节保持', 'rear_open', -1, held, samples, rows,
            metadata, self.motion_speed_scale, tcp=nominal,
            gate='两后爪已张开，关节仍保持轮式姿态。需要迈步时先承托机身并让双后爪卸载，确认有同步屈腿和转腕净空。')
        if set(opening.active) != set(REAR_WHEELS) or opening.goal != opened:
            raise ValueError('同步张爪只可改变四个后半爪目标')
        self.check_fixed_front(opening)
        for t in opening.curves[0].x:
            target = opening.sample(t*opening.duration)
            cart.check_cart_limits(opening.name, target, rows, upright=True)
            for leg in REAR:
                pair = init.WHEEL_PAIRS[leg]
                phase = sum(target[i]-self.zero[i] for i in pair)
                if not -init.PHASE_TOLERANCE <= phase <= 110/cart.TICK_DEG:
                    raise ValueError(f'{leg}同步张爪相位超限')

        paths = np.tile(nominal, (len(u), 1, 1))
        bases = [None]*4
        samples = [dict(opened) for _ in u]
        for k, leg in enumerate(REAR, 2):
            ids = init.LEGS[leg]
            lower, upper = gait.joint_limits(self.model, k, {
                i: init.initialization_bounds(i, rows[i]) for i in ids})
            paths[:, k, 2] += u*self.config['pad_drop_mm'][leg]
            poses = self.model.ik_path(k, paths[:, k], q0[k], lower, upper)
            bases[k] = gait.paired_base(k, q0[k, 3], lower[3], upper[3])
            for n, pose in enumerate(poses):
                pose[3] = q0[k, 3]+u[n]*(gait.paired_j4(pose, bases[k])-q0[k, 3])
                for j, i in enumerate(ids):
                    samples[n][i] = self.model.zero[k,j]+self.model.encoder_sign[k,j]*pose[j]/cart.TICK_DEG
        prep = cart.interpolate_cart_stage(
            '步态准备：双后腿同步屈腿和转腕，保持张爪', 'rear_prep', -1, opened, samples, rows,
            dict(metadata, j4_base_deg=tuple(bases)), self.motion_speed_scale, tcp=paths[-1],
            gate='步态准备到位。确认两后爪接地承重、两前爪抓稳、机身稳定且防倾支撑可靠，再开始蹬地。')
        self.check_fixed_front(prep)
        if set(prep.active).intersection(REAR_WHEELS):
            raise ValueError('步态准备不得改变半爪目标')
        knots = prep.curves[0].x
        for t in np.sort(np.r_[knots, (knots[1:]+knots[:-1])/2]):
            target = prep.sample(t*prep.duration)
            cart.check_cart_limits(prep.name, target, rows, upright=True)
            q = self.model.angles(target)
            index = np.interp(t, knots, np.arange(len(paths)))
            a, b = math.floor(index), math.ceil(index)
            expected = paths[a]+(paths[b]-paths[a])*(index-a)
            for k in (2, 3):
                if np.linalg.norm(self.model.fk(k, q[k])-expected[k]) > 1.:
                    raise ValueError(f'L{k+1}步态准备偏离竖直路径超过1 mm')
                if any(cart.leg_pair_clearance(self.model, q, k, j, self.io.cfg.radius)<5.
                       for j in range(k)):
                    raise ValueError(f'L{k+1}步态准备腿间模型间距不足5 mm')
        return opening, prep

    def offset_stage(self, stage, offsets):
        """平移后轮半爪的连续坐标，腿关节曲线及前爪保持不变。"""
        goal = dict(stage.goal)
        for i in REAR_WHEELS:
            goal[i] += offsets[i]
            lo, hi = init.initialization_bounds(i, self.io.initial_rows[i])
            if not lo <= goal[i] <= hi:
                raise ValueError(f'ID{i}步态目标超出本次多圈限位')
        metadata = dict(stage.geometry_config)
        if 'l3_open_ticks' in metadata:
            metadata['l3_open_ticks'] = {i: metadata['l3_open_ticks'][i]+offsets[i] for i in gait.L3_OPEN}
        return replace(stage, tick_offsets=dict(offsets), goal=goal, geometry_config=metadata)

    def shifted_gait(self, templates, offsets):
        if any(offsets[left] % 4096 or offsets[left] + offsets[right] != 0
               for left, right in (init.WHEEL_PAIRS[leg] for leg in REAR)):
            raise ValueError('后轮多圈分支或开合相位与步态不符')
        return [self.offset_stage(stage, offsets) for stage in templates]

    def switch_gait(self, targets):
        if self.gait_error:
            raise ValueError(self.gait_error)
        forward = roll_ticks(targets, self.held, self.signs)
        index = self.rolling_stage(targets, (-forward) % TURN, 'roll_index')
        index.gate = ('双后轮已停在初始化正位。目视核对两侧开口朝地，固定小车并外部承托机身，'
                      '确认两爪张开空间充足，再同步张爪。')
        offsets = {i: index.goal[i]-self.held[i] for i in REAR_WHEELS}
        batch = [index] + self.shifted_gait([self.rear_open, self.rear_prep, *self.start_gait], offsets)
        previous = targets
        for stage in batch:
            if stage.sample(0.) != previous or stage.sample(stage.duration) != stage.goal:
                raise ValueError(f'{stage.name}切换目标不连续')
            previous = stage.goal
        return batch

    def manual_plan(self, command, stage, targets, rows, paused):
        if not paused and targets != stage.goal:
            raise ValueError('保持目标与上一段终点不一致')
        if not self.endpoint_status(replace(stage, goal=targets), rows)['ok']:
            raise ValueError('请检查姿态、轮爪相位和停稳回读，再重新确认。')
        if command == 'adjust_posture' and not paused and stage.kind == 'close':
            self.done_text = self.drive_text
            return [self.posture]
        if command == 'stride' and stage.kind == 'gait' and not stage.gate and not paused:
            offsets = {i: targets[i] - self.repeat_gait[-1].goal[i] for i in REAR_WHEELS}
            return self.shifted_gait(self.repeat_gait, offsets)
        if not ((stage.kind in ('adjust_posture','path_drive') and not paused)
                or (stage.kind == 'rear_roll' and paused)):
            raise ValueError('请先完成手动调姿或暂停连续滚动')
        if command == 'drive_path':
            new = self.pending_path
            self.pending_path = None
            if new is None or new.sample(0.) != targets:
                raise ValueError('轨迹预览起点已变化，请重新预览')
            a, b = rear_travel(new.goal,self.held,self.signs)
            self.done_text = '轨迹完成，已保持。核对实际朝向、夹持和净空后可再画线或直行。'
            if (a-b)%TURN:
                self.done_text += ' 两后轮相位不同，无法等距对正切换爪式。'
            return [new]
        if command == 'roll' and not paused:
            self.done_text = '已到本次多圈滚动边界，保持当前目标。请承托机身后结束本次运行。'
            if targets == self.held:
                return [self.roll_template]
            remaining = self.max_roll_ticks-max(rear_travel(targets,self.held,self.signs))
            if remaining <= 0:
                raise ValueError('后轮本次多圈滚动余量已用尽')
            return [self.rolling_stage(targets,remaining,'rear_roll')]
        if command == 'switch_gait':
            batch = self.switch_gait(targets)
            self.done_text = 'L3、L4已交替蹬地一周期，保持落脚姿态。确认稳定后可再蹬一周期。'
            return batch
        raise ValueError('当前阶段不能执行该动作')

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
        radius = self.io.cfg.radius
        zero = self.model.angles(initial)
        ground = min(self.model.fk(k, p)[2] for k, p in enumerate(zero)) - radius
        knots = stage.curves[0].x
        for t in stage.duration * np.sort(np.r_[knots, (knots[1:]+knots[:-1])/2]):
            sample = stage.sample(t)
            cart.check_cart_limits(stage.name, sample, self.io.initial_rows, upright=True)
            if any(sample[i] != initial[i] for i in REAR_JOINTS):
                raise ValueError('准备或调姿改变了后腿前三轴的初始化目标')
            if any(sample[i] != initial[i] for leg in REAR for i in init.WHEEL_PAIRS[leg]):
                raise ValueError('准备阶段禁止改变后轮半爪目标')
            for leg in FRONT:
                phase = sum(sample[i] - initial[i] for i in init.WHEEL_PAIRS[leg])
                if not 0 <= phase * cart.TICK_DEG <= 120:
                    raise ValueError(f'{leg}开合轨迹越界')
            if stage.kind not in ('position', 'adjust_posture'):
                continue  # 张合阶段只改变半爪。
            q = self.model.angles(sample)
            for k, p in enumerate(q):
                if self.model.fk(k, p)[2] - radius < ground - 1.:
                    raise ValueError(f'L{k+1}轮爪模型包络低于名义地面')
                for j in range(k):
                    if stage.kind == 'adjust_posture' and (j, k) == (0, 1):
                        gap = self.front_lateral_gap(q, radius)
                    else:
                        gap = cart.leg_pair_clearance(self.model, q, j, k, radius)
                    if gap < 5.:
                        raise ValueError(f'{stage.name}：L{j+1}与L{k+1}模型间距不足5 mm')

    def check(self, rows, targets, initial, stage):
        if stage and stage.kind in ('rear_open', 'rear_prep', 'gait'):
            # 两只后爪共用初始化闭合标定。整圈差动不改变相位和。
            initial = dict(initial)
            for leg in REAR:
                initial.update({i: self.zero[i] for i in init.WHEEL_PAIRS[leg]})
                error = sum(rows[i]['position'] - targets[i] for i in init.WHEEL_PAIRS[leg])
                if abs(error) > cart.OPEN_PHASE_TOLERANCE_TICKS:
                    raise RuntimeError(f'{leg}后爪相位误差{error} tick，超过步态4°容差')
        super().check(rows, targets, initial, stage)

    def opening_follow_thresholds(self, stage, rows, targets):
        if stage.kind == 'rear_open':
            return cart.OPEN_PHASE_PAUSE_TICKS, cart.OPEN_PHASE_RESUME_TICKS
        return super().opening_follow_thresholds(stage, rows, targets)

    def opening_candidate_limit(self, stage, rows, targets):
        if stage.kind == 'rear_open':
            return cart.OPEN_PHASE_LEAD_TICKS
        return super().opening_candidate_limit(stage, rows, targets)

    def endpoint_ok(self, stage, rows):
        if stage.kind == 'path_drive':
            # 入弯时与当前已下发轮向比，不能误用整段终点的直行方向。
            actual = self.model.angles({i:rows[i]['position'] for i in cart.IDS})
            desired = self.model.angles(self.last_feedback['targets'])
            return all(abs((cart.rear_heading(self.model,k,actual[k])-
                            cart.rear_heading(self.model,k,desired[k])+180)%360-180) <= 3.
                       for k in (2,3))
        if stage.kind in cart.ROLLING_KINDS:
            # 推行中和暂停恢复时只核对轮向，不能拿尚未到达的滚动终点要求停稳。
            return super().endpoint_status(stage, rows)['heading_ok']
        return super().endpoint_ok(stage, rows)

    def endpoint_status(self, stage, rows):
        q = self.model.angles({i: rows[i]['position'] for i in cart.IDS})
        points = np.array([self.model.fk(k, p) for k, p in enumerate(q)])
        error = float(np.max(np.linalg.norm(points - stage.tcp_goal, axis=1)))
        metadata = stage.geometry_config or {}
        bases = metadata.get('j4_base_deg')
        limits = [3., 3.]
        opened = metadata.get('opened_legs', REAR if bases else ())
        height_error = 0.
        if bases:
            limits = [gait.GAIT_HEADING_TOLERANCE_DEG]*2
            heading = [float(q[k, 3]-gait.paired_j4(q[k], bases[k])) for k in (2,3)]
            if stage.kind == 'rear_prep':
                height_error = float(np.max(abs(points[2:, 2]-stage.tcp_goal[2:, 2])))
        else:
            heading = rear_errors(self.model, q)
        heading_ok = all(abs(a) <= limit for a, limit in zip(heading, limits))
        tolerance = gait.GAIT_TCP_TOLERANCE_MM if bases else cart.CART_TCP_TOLERANCE_MM
        phases = {leg: abs(sum(rows[i]['position'] - stage.goal[i] for i in init.WHEEL_PAIRS[leg]))
                  for leg in (*FRONT, *REAR)}
        # 等待放杆时也要复核单轴误差，两半爪相反方向的偏差会在相位和中抵消。
        pending = [i for i in cart.IDS if abs(rows[i]['velocity']) > 1 or
                   abs(rows[i]['position'] - stage.goal[i]) > cart.CART_POSITION_TOLERANCE_TICKS]
        ok = (not pending and error <= tolerance and heading_ok and height_error <= TRANSFER_Z_TOLERANCE_MM
              and all(p <= (cart.OPEN_PHASE_TOLERANCE_TICKS if leg in opened else init.PHASE_TOLERANCE)
                      for leg, p in phases.items()))
        return dict(ok=ok, error_mm=error, tolerance_mm=tolerance,
                    heading_ok=heading_ok, heading_deg=heading, heading_limits_deg=limits,
                    transfer_z_error_mm=height_error if stage.kind == 'rear_prep' else None,
                    transfer_z_limit_mm=TRANSFER_Z_TOLERANCE_MM,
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
        if (status['transfer_z_error_mm'] or 0.) > status['transfer_z_limit_mm']:
            details.append(f'后轮高度误差{status["transfer_z_error_mm"]:.2f} mm')
        if not details:
            details.append('轮爪相位超差')
        return dict(text='、'.join(details)+'。保持当前目标，检查稳定后再确认。', endpoint=status)


class CartPathWindow(DrawingSurface):
    """复用画笔，只向现有推车会话提交预检过的一段，不另开串口或初始化。"""
    marker_label = '后轮中点指令'

    def __init__(self, owner):
        self.owner = owner
        self.root = root = tk.Toplevel(owner.root)
        root.title('推车轨迹 · 四万向轮 · 随曲线转向')
        root.geometry('1080x740')
        self.state = 'ready'
        self.session = self.stage = self.offset = None
        self.result = queue.Queue()
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill='x')
        self.buttons = {}
        for key, label, callback in (
                ('preview','平滑预览',self.preview), ('execute','执行推车轨迹',self.execute),
                ('pause','暂停并保持',self.pause), ('clear','清除重画',self.clear),
                ('reset','图纸100%',self.reset_zoom), ('end','结束并卸力',owner.end)):
            self.buttons[key] = ttk.Button(bar,text=label,command=callback)
            self.buttons[key].pack(side='left',padx=3)
        ttk.Label(bar,text='平滑尺度 / mm').pack(side='left',padx=6)
        self.smoothing = tk.StringVar(value='80')
        self.smooth_box = ttk.Spinbox(bar,from_=0,to=200,increment=10,width=6,
                                     textvariable=self.smoothing,command=self.refresh_smoothing)
        self.smooth_box.pack(side='left')
        self.smooth_box.bind('<Return>',lambda _: self.refresh_smoothing())
        self.smoothing.trace_add('write',self.invalidate)
        for text in (
                '从橙点沿 +X 起笔，左键画线、右键平移、滚轮缩放。每条路线以当前后轮中点为原点，首切线自动对齐车头。',
                '灰线为手绘，蓝线为后轮中点计划，紫线为双前爪轮心中点估计，绿色为已发指令。无定位反馈，请为车体转弯留足空间。'):
            ttk.Label(root,text=text,padding=(10,3),wraplength=1020).pack(anchor='w')
        self.status = tk.StringVar(value='可先画线。实机调姿完成或直行暂停后，请重新预览并核对蓝线，再执行。')
        self.details = tk.StringVar()
        for txt in (self.status,self.details):
            ttk.Label(root,textvariable=txt,padding=(10,4),wraplength=1020).pack(anchor='w')
        self.canvas = tk.Canvas(root,background='#f7f9fc',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True,padx=10,pady=8)
        self.setup_drawing(root)
        root.protocol('WM_DELETE_WINDOW',self.hide)
        root.bind('<Escape>',lambda _: owner.end())
        self.update_buttons()
        root.after(100,self.poll)

    def invalidate(self, *_):
        if self.state == 'ready':
            self.stage = self.plan = None
            self.details.set('')
            self.update_buttons()
            self.draw()

    def clear(self):
        if self.state == 'ready':
            self.position = np.zeros(2)
            self.stage = self.session = None
            self.details.set('')
            self.status.set('请从橙点沿当前车头方向重新画线。')
            super().clear()

    def pen_down(self, event):
        if self.state == 'ready' and self.trace:
            self.status.set('上段已完成，点击“清除重画”以当前车头建立新图纸。')
            return
        super().pen_down(event)
        if self.drawing:
            self.stage = None
            self.details.set('')
            self.draw()

    def draw(self):
        super().draw()
        if self.plan is None:
            return
        self.polyline(self.plan.offset_path(self.offset),fill='#9856b3',width=2)
        idx = max(0,len(self.trace)-1)
        angle = self.plan.yaw[idx]
        p = self.to_screen(self.position)[0]
        end = p+32*np.array([math.cos(angle),-math.sin(angle)])
        self.canvas.create_line(*p,*end,arrow='last',width=3,fill='#d97706')

    def current(self):
        return (self.stage is not None and self.session is self.owner.controller
                and self.owner.path_ready() and
                self.session.last_feedback['targets'] == self.stage.geometry_config['origin'])

    def update_buttons(self):
        free = self.state == 'ready' and not self.drawing
        active = (self.state == 'driving' and self.owner.state in ('moving','paused')
                  and self.owner.drive_state == self.owner.state)
        enabled = dict(preview=free and len(self.raw)>=3 and not self.trace,
                       execute=free and self.current(),clear=free,reset=True,
                       pause=active,end=self.owner.controller is not None)
        for key,b in self.buttons.items():
            b.configure(state='normal' if enabled[key] else 'disabled')
        self.buttons['pause'].configure(text='确认恢复' if self.owner.state=='paused' else '暂停并保持')
        self.smooth_box.configure(state='normal' if free and not self.trace else 'disabled')

    def preview(self):
        if self.state != 'ready' or self.trace or self.drawing:
            return
        try:
            smoothing = float(self.smoothing.get())
        except ValueError:
            self.status.set('请输入 0～200 mm 的平滑尺度。')
            return
        self.stage = self.plan = None
        self.state = 'planning'
        self.status.set('正在核对曲率、内外轮行程和转腕限速…')
        self.update_buttons()
        raw = np.asarray(self.raw).copy()
        ctl = self.owner.controller if self.owner.path_ready() else None
        start = dict(ctl.last_feedback['targets']) if ctl else None

        def work():
            try:
                if ctl:
                    plan, stage = ctl.plan_path(raw,smoothing,start)
                    points = ctl.posture.tcp_goal
                else:
                    # 预览只做几何计算，不能用于直接发送。执行前必须按本次回读重算。
                    model = cart.Kinematics()
                    initial, _ = init.initialization_targets()
                    held = start_targets(cart.cart_defaults()['obstacle_start'],initial,model)[2]
                    held.update({i:round(deg/cart.TICK_DEG) for i,deg in POSTURE_DEG.items()})
                    points = np.array([model.fk(k,q) for k,q in enumerate(model.angles(held))])
                    cfg = replace(path.settings(),wheel_speed=cart.REAR_SPEED*cart.CART_SPEED_SCALE*SPEEDUP,
                                  steer_speed=cart.JOINT_SPEED*cart.CART_SPEED_SCALE*SPEEDUP)
                    plan = path.make_turning_plan(raw,cfg,points[2:,:2],smoothing)
                    stage = None
                offset = points[:2,:2].mean(axis=0)-points[2:,:2].mean(axis=0)
                self.result.put((ctl,plan,stage,offset))
            except Exception as exc:
                self.result.put(exc)
        threading.Thread(target=work,name='cart-path-preview',daemon=True).start()

    def execute(self):
        if self.state != 'ready' or not self.current():
            self.status.set('会话或起点已变化，请在调姿完成或直行暂停后重新预览。')
            return
        self.state = 'queued'
        self.session.pending_path = self.stage
        self.status.set('轨迹已提交，正在复核实机停稳和夹持姿态。')
        self.owner.drive_command('drive_path')
        self.update_buttons()

    def pause(self):
        if (self.state == 'driving' and self.owner.state in ('moving','paused')
                and self.owner.drive_state == self.owner.state):
            self.owner.drive_command('pause' if self.owner.state=='moving' else 'resume')
            self.update_buttons()

    def hide(self):
        if self.state == 'queued' or (self.state == 'driving' and self.owner.state == 'moving'):
            self.owner.drive_command('pause')
        self.root.withdraw()

    def observe(self, event):
        if self.state not in ('queued','driving'):
            return
        state = event['state']
        self.status.set(event.get('text',''))
        if state.startswith('link_'):
            self.status.set('通信恢复期间保持目标，请在主窗口核对并确认。')
        elif event.get('stage_kind') != 'path_drive' or self.session.pending_path is not None:
            self.session.pending_path = None
            self.state = 'ready'
        elif state == 'done' and self.state == 'driving':
            self.show_progress(1.)
            self.state, self.stage = 'ready', None
        elif state in ('moving','paused'):
            self.state = 'driving'
        else:
            self.state = 'ready'
        self.update_buttons()

    def show_progress(self, fraction):
        n = np.searchsorted(self.plan.times, self.plan.times[-1]*fraction,side='right')
        self.trace = self.plan.points[:max(1,n)].tolist()
        self.position = self.plan.points[max(0,n-1)]
        self.draw()

    def poll(self):
        if self.state == 'planning' and not self.result.empty():
            result = self.result.get_nowait()
            self.state = 'ready'
            if isinstance(result,Exception):
                self.status.set(str(result))
                self.details.set('')
            else:
                self.session,self.plan,self.stage,self.offset = result
                p = self.plan
                self.status.set(('实机预检通过。确认抓持、支撑及转弯空间后可执行。' if self.current() else
                                 '仅几何预览。调姿完成或直行暂停后请重新预览。')+
                                f' 图纸旋转 {-p.initial_angle:+.1f}° 对齐车头。')
                self.details.set(f'中点路线 {p.arc[-1]:.1f} mm，航向变化 {math.degrees(p.yaw[-1]):+.1f}°，'
                                 f'计划 {p.times[-1]:.1f} s，轮速峰值 {p.peak_speed:.2f}°/s，'
                                 f'J4 峰值 {p.peak_steer:.2f}°/s。')
            self.draw()
        if self.state in ('queued','driving') and (self.owner.controller is not self.session
                or self.session.stop.is_set() or not self.session.thread.is_alive()):
            self.state,self.stage = 'ready',None
            self.status.set('会话已停止，请在主窗口核对卸力与故障信息。')
        if self.root.state() != 'withdrawn':
            self.update_buttons()
        self.root.after(150,self.poll)


class ObstacleApp(CartApp):
    def __init__(self, root, port, baud):
        self.root, self.port, self.baud = root, port, baud
        self.controller, self.closing, self.error = None, False, ''
        self.stage_kind, self.stage_leg, self.state = None, None, 'idle'
        self.paused = self.switch_pending = False
        self.path_window = None
        self.drive_state = 'idle'
        root.title('轮爪机器人 · 实验三 · 搭杆、轮式与爪式推车【实机】')
        root.geometry('1120x900')
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='抬臂张爪 → 人工搭杆 → 合爪保持 → 手动调姿 → 直线、手绘轨迹或爪式蹬地',
                  font=('', 13)).pack(anchor='w', pady=(0, 10))
        for text in (
            '合爪仅 ID4、ID10 各收约93.2°，ID5、ID11 保持张开目标。请先空载核对上下方向和行程。',
            '全程承托机身并防倾。先移开车杆，等提示张开到位再搭杆，双手离开后确认合爪。',
            '调姿只改变 ID1、7 至 204° 和 ID2、8 至 168°。双爪会向内靠近，须核对杆上滑移空间和支撑。',
            '连续滚动需手动暂停。切换先向前对正，最多接近一圈。目视确认朝下并外部承托后再同步开爪。屈腿和转腕另行确认。',
            '无力、倾角和打滑反馈。运行中单次丢包先冻结目标，重读稳定后人工确认。结束、Esc、关窗或持续故障会尝试卸力。'):
            ttk.Label(frame, text=text, wraplength=1020).pack(anchor='w', pady=2)
        pads = ttk.Frame(frame)
        pads.pack(fill='x', pady=(10, 0))
        ttk.Label(pads, text='张爪后爪底比闭轮底部低多少 / mm').pack(side='left')
        self.pad_drop, self.entries = {}, []
        for leg, side in (('L3', '右后'), ('L4', '左后')):
            ttk.Label(pads, text=f'{leg} {side}').pack(side='left', padx=(12, 4))
            self.pad_drop[leg] = tk.StringVar()
            field = ttk.Entry(pads, textvariable=self.pad_drop[leg], width=7)
            field.pack(side='left')
            self.entries.append(field)
        ttk.Label(pads, text='填实测正值，两项留空只滚动。').pack(side='left', padx=10)
        drive = ttk.Frame(frame)
        drive.pack(fill='x', pady=(10, 0))
        self.roll_button = ttk.Button(drive, text='直线持续滚动', command=lambda: self.drive_command('roll'),
                                      state='disabled')
        self.switch_button = ttk.Button(drive, text='准备切换爪式', command=self.switch, state='disabled')
        self.roll_button.pack(side='left', padx=3)
        ttk.Button(drive,text='轨迹画板',command=self.open_path).pack(side='left',padx=3)
        self.switch_button.pack(side='left', padx=3)
        self.travel = tk.StringVar(value='累计前进指令 0 mm')
        ttk.Label(drive, textvariable=self.travel).pack(side='left', padx=12)
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x', pady=(12, 0))
        self.init_button = ttk.Button(buttons, text='1 初始化并预检', command=self.initialize)
        self.continue_button = ttk.Button(buttons, text='2 抬臂并张开双爪', command=self.advance, state='disabled')
        self.posture_button = ttk.Button(buttons, text='4 调整姿势', state='disabled',
                                         command=lambda: self.drive_command('adjust_posture'))
        self.pause_button = ttk.Button(buttons, text='暂停并保持', command=lambda: self.drive_command('pause'),
                                       state='disabled')
        self.end_button = ttk.Button(buttons, text='结束并卸力', command=self.end, state='disabled')
        for button in (self.init_button, self.continue_button, self.posture_button,
                       self.pause_button, self.end_button):
            button.pack(side='left', padx=3)
        self.build_link_button(buttons)
        self.build_monitor(frame, frame, OUTPUT.name)
        self.status.set('尚未连接。请先可靠承托机身，点击初始化后会驱动实机。')

    def initialize(self):
        try:
            values = {leg: field.get().strip() for leg, field in self.pad_drop.items()}
            if any(values.values()) and not all(values.values()):
                raise ValueError('请同时填写L3和L4的下伸量，或两项都留空仅滚动')
            drops = {leg: float(v) for leg, v in values.items()} if all(values.values()) else None
            self.controller = ObstacleController(self.port, self.baud, pad_drop_mm=drops)
        except Exception as exc:
            messagebox.showerror('越障准备参数错误', str(exc))
            return
        self.error = ''
        self.stage_kind = self.stage_leg = None
        self.switch_pending = self.paused = False
        self.travel.set('累计前进指令 0 mm')
        for entry in self.entries:
            entry.configure(state='disabled')
        self.init_button.configure(state='disabled')
        self.end_button.configure(state='normal')
        self.torque.set('实测力矩待回读')
        self.joint_status.set('初始化中，表内旧读数不代表当前状态')
        self.controller.start()

    def open_path(self):
        if self.path_window is None:
            self.path_window = CartPathWindow(self)
        self.path_window.root.deiconify()
        self.path_window.root.lift()

    def path_ready(self):
        ctl = self.controller
        return (ctl is not None and not self.switch_pending and self.drive_state == self.state
                and ((self.state == 'done' and self.stage_kind in ('adjust_posture','path_drive'))
                     or (self.state == 'paused' and self.stage_kind == 'rear_roll'))
                and not ctl.stop.is_set() and ctl.thread.is_alive() and ctl.last_feedback is not None)

    def state_controls(self, event):
        super().state_controls(event)
        if getattr(self,'path_window',None) is not None:
            self.path_window.observe(event)

    def drive_command(self, command):
        self.continue_button.configure(state='disabled')
        super().drive_command(command)

    def roll_progress(self):
        ctl = self.controller
        a,b = rear_travel(ctl.last_feedback['targets'],ctl.held,ctl.signs)
        mm = math.tau*ctl.io.cfg.radius/TURN
        return .5*(a+b)*mm, ((-a)%TURN)*mm if (a-b)%TURN == 0 else None

    def update_joints(self, joints, timestamp):
        super().update_joints(joints, timestamp)
        if joints and self.stage_kind == 'path_drive' and self.path_window is not None:
            if self.path_window.state == 'driving':
                self.path_window.show_progress(float(self.progress['value'])/100.)
            self.travel.set('推车转向中，轨迹画板显示指令进度' if self.state == 'moving' else self.status.get()[:40])
        if joints and self.stage_kind in ('rear_roll','roll_index'):
            try:
                distance, remaining = self.roll_progress()
            except ValueError:
                return  # 界面消费上一段回读时，控制线程可能已开始开爪。
            info = '两轮相位不同，禁止同步对正' if remaining is None else f'向前对正还需 {remaining:.1f} mm'
            self.travel.set(f'平均轮程指令 {distance:.1f} mm，{info}（未测实际位移）')

    def update_drive_buttons(self, state):
        self.drive_state = state
        rolling = self.stage_kind == 'rear_roll' and state in ('moving', 'paused')
        ready = state == 'done' and self.stage_kind in ('adjust_posture','path_drive')
        self.posture_button.configure(state='normal' if state == 'done' and self.stage_kind == 'close' else 'disabled')
        can_switch = (ready or rolling) and not self.controller.gait_error
        if can_switch and getattr(self.controller,'last_feedback',None):
            try:
                can_switch = self.roll_progress()[1] is not None
            except ValueError:
                can_switch = False
        self.roll_button.configure(state='normal' if ready and not self.switch_pending else 'disabled')
        self.switch_button.configure(text='取消切换' if self.switch_pending else '准备切换爪式',
                                     state='normal' if can_switch else 'disabled')
        self.pause_button.configure(text='暂停滚动并保持' if self.stage_kind in cart.ROLLING_KINDS else '暂停并保持',
                                    state='normal' if state == 'moving' else 'disabled')

    def switch(self):
        self.switch_pending = not self.switch_pending
        if self.switch_pending and self.state == 'moving':
            self.drive_command('pause')
            return
        self.update_actions()
        if not self.switch_pending:
            self.status.set('已取消切换，保持当前目标。')

    def advance(self):
        if self.switch_pending and self.state in ('paused', 'done'):
            self.switch_pending = False
            self.continue_button.configure(state='disabled')
            self.drive_command('switch_gait')
        elif self.state == 'done' and self.stage_kind == 'gait':
            self.continue_button.configure(state='disabled')
            self.drive_command('stride')
        else:
            super().advance()

    def update_actions(self):
        if self.state.startswith('link_'):
            self.switch_pending = False
        label = None
        if self.switch_pending and self.state in ('paused', 'done'):
            try:
                _, remaining = self.roll_progress()
            except ValueError as exc:
                self.status.set(str(exc))
            else:
                if remaining is None:
                    self.switch_pending = False
                    self.status.set('两轮相位不同，不能等距对正。')
                else:
                    self.status.set(f'保持中。仅向前滚动约 {remaining:.1f} mm 对正，确认前方净空及支撑可靠。到位后单独确认开爪。')
                    label = '确认向前对正' if remaining else '已在正位，核对停稳'
        elif self.paused:
            label = '继续向前滚动' if self.stage_kind == 'rear_roll' else '确认稳定，恢复本段'
        elif self.state == 'waiting':
            label = {None: '2 抬臂并张开双爪', 'open': '3 车杆已放好，确认合爪',
                     'roll_index': '确认朝下及承托，双爪同步张开',
                     'rear_open': '确认已卸载，双腿同步屈腿和转腕',
                     'rear_prep': '确认双爪承重，开始蹬地'
                     }.get(self.stage_kind, '确认稳定，继续')
        elif self.state == 'done' and self.stage_kind == 'gait':
            label = '再蹬地一周期'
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
