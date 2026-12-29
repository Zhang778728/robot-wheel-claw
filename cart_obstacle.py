"""实验三实机入口。第17步持杆后手动滚动推车，遇阻可切换为双后爪交替蹬地。"""
import argparse
from dataclasses import replace
import math
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

import cart_motion as cart
from cart_push import CartApp
import gait_motion as gait
import initialize_robot as init


FRONT = ('L1', 'L2')
REAR = ('L3', 'L4')
FRONT_IDS = tuple(i for leg in FRONT for i in (*init.LEGS[leg], *init.WHEEL_PAIRS[leg]))
REAR_WHEELS = tuple(i for leg in REAR for i in init.WHEEL_PAIRS[leg])
OUTPUT = cart.ROOT / 'matlab_sim/output/cart_obstacle'
APPROACH_MM = 3.  # 预计接地前暂停，核对实际间隙


def start_targets(pose, initial):
    """按本次初始化圈数重建第17步。关节顺序为J1～J4，半爪顺序为左、右。"""
    if any(initial[i] != init.TARGETS[i] for i in init.POSITION_MODE_IDS) or any(
            (initial[i] - init.TARGETS[i]) % 4096 for i in init.J4_IDS):
        raise ValueError('直达姿态必须从公共初始化的关节零位开始')

    def ticks(key, leg, count):
        values = pose[key][leg]
        if len(values) != count or any(type(v) is not int for v in values):
            raise ValueError(f'{leg} 的 {key} 需要 {count} 个整数刻度')
        return values

    aligned = dict(initial)
    for leg, ids in init.LEGS.items():
        for i, delta in zip(ids, ticks('joint_delta_ticks', leg, 4)):
            if abs(delta) > 2048:
                raise ValueError(f'ID{i}直达转角超过180°')
            aligned[i] += delta
    opened, held = dict(aligned), dict(aligned)
    calibrated, _ = init.initialization_targets()
    for leg in FRONT:
        reference = ticks('front_reference_closed_ticks', leg, 2)
        opening = ticks('front_open_delta_ticks', leg, 2)
        closing = ticks('front_hold_delta_ticks', leg, 2)
        # 原计划的奇数开度在两侧各收530.5 tick，取整后允许1 tick闭合余差。
        if not (0 < sum(opening) * cart.TICK_DEG <= 120 and 0 <= sum(closing) <= 1
                and opening[0] - closing[0] == opening[1] - closing[1] > 0):
            raise ValueError(f'{leg}张合相位或开口方向与第17步不一致')
        for j, i in enumerate(init.WHEEL_PAIRS[leg]):
            # wheel_stages 令左半爪精确回正，右侧可能保留最多16 tick负余差。
            # 张开时平滑消除这部分余差，保持原整圈，合爪终点仍取第17步的基准。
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


class ObstacleController(cart.CartController):
    uses_rod_plan = False
    manual_commands = ('roll', 'switch_gait', 'stride')
    plan_method = 'direct_cart_step_17'
    planning_text = '正在预检第17步、后轮滚动和双后腿步态。'
    output_dir = OUTPUT
    opening_limits_by_leg = dict(L1=120., L2=120., L3=110., L4=110.)
    ready_text = '预检通过。确认外部支撑可靠、车杆在运动范围外、四腿周围净空充足，再开始抬臂。'
    done_text = '第17步到位，24台保持。确认双爪抓稳、后轮接地、前方净空后，点击后轮滚动。'

    def __init__(self, port, baud, distance=cart.PUSH_STEP_MM, pad_drop_mm=None):
        if not math.isfinite(distance) or not 1 <= distance <= cart.PUSH_STEP_MM:
            raise ValueError(f'每次滚动距离须为1～{cart.PUSH_STEP_MM} mm')
        pose = cart.cart_defaults()['obstacle_start']
        pose['push_distance_mm'] = distance
        if pad_drop_mm is not None and (set(pad_drop_mm) != set(REAR) or
                any(not math.isfinite(v) or v <= 0 for v in pad_drop_mm.values())):
            raise ValueError('请分别填写L3、L4张爪后爪底向下增加的正数毫米值，或两项都留空仅滚动')
        pose['pad_drop_mm'] = pad_drop_mm
        super().__init__(pose, port, baud)
        if self.model.model_id != pose['model_id']:
            raise ValueError('共享运动学模型与第17步参考计划不一致，请核对姿态')
        self.io.operating_modes = dict(cart.CART_OPERATING_MODES)
        self.gait_error = ''
        self.roll_number = 0

    def make_plan(self, initial):
        # 初始队列只放三段。滚动和蹬地另行预检，合爪后必须收到人工指令。
        aligned, opened, held = start_targets(self.config, initial)
        q = self.model.angles(aligned)
        if not np.allclose(q[:2, 1], -180.) or max(map(abs, rear_errors(self.model, q))) > cart.TICK_DEG:
            raise ValueError('第17步目标的双前臂J2或后轮转向与直立对正姿态不符')
        points = np.array([self.model.fk(k, p) for k, p in enumerate(q)])
        rows = self.io.initial_rows
        profiles = dict(_base_profiles=self.io.base_profiles, _rotate_profiles=self.io.rotate_profiles)
        stages, current = [], initial
        for name, kind, goal, gate in (
            ('双臂同步抬升，后腿展开并对正J4', 'position', aligned, ''),
            ('双前爪同步张开', 'open', opened,
             '双前爪已张开并保持。放入车杆，确认两侧均已入爪、双手离开轮爪后再合爪。'),
            ('双前爪同步合拢，保持第17步姿态', 'close', held, ''),
        ):
            samples = [{i: current[i] + (goal[i] - current[i]) * t for i in cart.IDS}
                       for t in cart.smooth_fraction(np.linspace(0., 1., 101))]
            stage = cart.interpolate_cart_stage(name, kind, -1, current, samples, rows, profiles,
                                                self.motion_speed_scale, gate=gate, tcp=points)
            self.check_path(stage, initial, len(samples))
            stages.append(stage)
            current = stage.goal
        self.held = held
        distance = self.config['push_distance_mm']
        signs = {leg: int(self.io.cfg.left_sign[k]) * cart.rear_alignment(self.model, k, q[k])[1]
                 for k, leg in enumerate(REAR, 2)}
        samples = cart.rear_push_samples(held, signs, distance, self.io.cfg.radius)
        self.roll_template = cart.interpolate_cart_stage(
            f'双后轮滚动 {distance:g} mm', 'rear_push', -1, held, samples, rows,
            profiles, self.motion_speed_scale, tcp=points)
        self.check_fixed_front(self.roll_template)
        try:
            self.prepare_gait(held, rows)
        except ValueError as exc:
            # 单独记录步态不可用的原因，允许用户继续用已预检的滚动模式。
            self.gait_error = str(exc)
            self.ready_text += ' 后爪蹬地不可用。' + self.gait_error
            self.done_text += ' 后爪蹬地不可用。' + self.gait_error
        return stages

    def check_fixed_front(self, stage):
        if any(i in stage.active or stage.goal[i] != self.held[i] or
               np.any(stage.curves[cart.IDS.index(i)].c[:-1]) or
               np.any(stage.curves[cart.IDS.index(i)].c[-1] != self.held[i]) for i in FRONT_IDS):
            raise ValueError(f'{stage.name}改变了前腿或前爪目标')

    def prepare_gait(self, held, rows):
        if self.config['pad_drop_mm'] is None:
            raise ValueError('未填两后爪的实测下伸量，本次仅支持滚动。')
        # 预检时保留闭轮初始圈数，实际切换在每条腿抬起后单独回正。
        calibrated, _ = init.initialization_targets()
        self.zero = dict(held)
        for leg in REAR:
            left, right = init.WHEEL_PAIRS[leg]
            residual = (held[right] - calibrated[right] + 2048) % 4096 - 2048
            if (held[left] - calibrated[left]) % 4096 or not -init.PHASE_TOLERANCE <= residual <= 0:
                raise ValueError(f'{leg}闭合基准与轮爪标定不一致')
            self.zero[right] -= residual
        self.transfers = {}
        current = dict(held)
        for k, leg in enumerate(REAR, 2):
            stages = self.leg_transfer(k, leg, current, rows)
            self.transfers[leg] = stages
            current = stages[-1].goal
        # 两侧张爪落脚的轮心高度可不同。后续步态以这两个目标为起点，不再重复预弯。
        plan = gait.build_gait_plan(dict(gait.DEFAULTS, cycles=2), current, rows, self.model, rear_only=True)
        profiles = cart.bounded_profiles(self.io.base_profiles, rows)
        for stage in plan:
            self.check_fixed_front(stage)
            if stage.sample(0.) != current:
                raise ValueError('后腿步态分段目标不连续')
            current = stage.goal
            # 使用原步态相位和路径，时长匹配本任务的速度倍率和当次设备档位。
            stage.duration *= max(1., gait.GAIT_SPEED_SCALE / self.motion_speed_scale)
            for i in stage.active:
                peak = cart.derivative_max(stage.curves[cart.IDS.index(i)], 1) * cart.TICK_DEG
                stage.duration = max(stage.duration, 1.05 * peak / (profiles[i] * cart.VELOCITY_UNIT))
        self.start_gait, self.repeat_gait = plan[:-2], plan[-2:]
        if self.start_gait[-1].goal != self.repeat_gait[-1].goal:
            raise ValueError('后腿步态未形成可重复周期')

    def leg_transfer(self, k, leg, start, rows):
        """单腿切换模板。离地后的轮子回正量要等滚动停下才能确定。"""
        ids = init.LEGS[leg]
        pair = init.WHEEL_PAIRS[leg]
        prior = REAR[:k-2]
        lower, upper = gait.joint_limits(self.model, k, {
            i: init.initialization_bounds(i, rows[i]) for i in ids})
        q0 = self.model.angles(start)
        nominal = np.array([self.model.fk(j, p) for j, p in enumerate(q0)])
        drop = self.config['pad_drop_mm'][leg]
        # 爪底向下多伸出d，接地时轮心须比原闭轮位置高d。在此基础上另留张爪空间。
        lift = drop + gait.DEFAULTS['lift_mm']
        u = cart.smooth_fraction(np.linspace(0., 1., 81))
        heights = np.r_[lift*u, lift+(drop+APPROACH_MM-lift)*u[1:], drop+APPROACH_MM*(1-u[1:])]
        points = nominal[k] + heights[:, None] * np.array([0., 0., 1.])
        poses = self.model.ik_path(k, points, q0[k], lower, upper)
        base = gait.paired_base(k, q0[k, 3], lower[3], upper[3])
        bases = [None] * 4
        if prior:
            bases[2] = self.transfers['L3'][-1].geometry_config['j4_base_deg'][2]
        stages, current = [], dict(start)
        metadata = dict(transfer_leg=leg, reset_legs=prior, opened_legs=prior,
                        j4_base_deg=tuple(bases), pad_drop_mm=drop,
                        _base_profiles=self.io.base_profiles, _rotate_profiles=self.io.rotate_profiles)

        def jtargets(p):
            value = dict(current)
            for j, i in enumerate(ids):
                value[i] = self.model.zero[k, j] + self.model.encoder_sign[k, j]*p[j]/cart.TICK_DEG
            return value

        def append(label, kind, samples, path, gate=''):
            nonlocal current
            tcp = nominal.copy()
            tcp[k] = path[-1]
            stage = cart.interpolate_cart_stage(f'{leg} {label}', kind, k, current, samples, rows,
                                                metadata, self.motion_speed_scale, gate=gate, tcp=tcp)
            self.check_fixed_front(stage)
            # 对实际插值曲线的节点及中点复核轮心、J4、腿间包络和设备坐标。
            for t in np.linspace(0., 1., 2*len(samples)-1):
                target = stage.sample(t*stage.duration)
                cart.check_cart_limits(stage.name, target, rows, upright=True)
                q = self.model.angles(target)
                index = t*(len(path)-1)
                a, b = math.floor(index), math.ceil(index)
                expected = path[a] + (path[b]-path[a])*(index-a)
                if np.linalg.norm(self.model.fk(k, q[k])-expected) > 1.:
                    raise ValueError(f'{stage.name}轮心偏离竖直路径超过1 mm')
                if kind in ('open', 'rear_near', 'rear_land') and abs(q[k, 3]-gait.paired_j4(q[k], base)) > 1.:
                    raise ValueError(f'{stage.name}的J4偏离步态方向超过1°')
                if any(cart.leg_pair_clearance(self.model, q, k, j, self.io.cfg.radius) < 5.
                       for j in range(4) if j != k):
                    raise ValueError(f'{stage.name}腿间模型间距不足5 mm')
            stages.append(stage)
            current = dict(stage.goal)

        n = len(u)-1
        append(f'闭轮竖直抬升 {lift:g} mm', 'rear_lift',
               [jtargets(p) for p in poses[:n+1]], points[:n+1],
               f'{leg}抬升目标到位。确认该轮实际离地、回正和张爪空间充足、支撑侧稳定，再继续。')
        # 仅改变工作腿的参考圈。现场在抬腿和转向之间插入这条腿的差动回正。
        current.update({i: self.zero[i] for i in pair})
        for p in poses[n:]:
            p[3] = gait.paired_j4(p, base)
        bases[k] = base
        metadata.update(reset_legs=prior+(leg,), j4_base_deg=tuple(bases))
        append('悬空转向至J4-A', 'align', [dict(current), jtargets(poses[n])], points[n:n+1])
        metadata.update(opened_legs=prior+(leg,))
        opened = gait.opened_targets(current, rows, legs=(leg,))
        append('悬空张爪', 'open', [dict(current), opened], points[n:n+1])
        append('下放至预计接地前', 'rear_near',
               [jtargets(p) for p in poses[n:2*n+1]], points[n:2*n+1],
               f'{leg}预计距地 {APPROACH_MM:g} mm。确认仍有下放余量后继续，若已触地或受阻请勿继续下压。')
        gate = ('确认L3爪底已接地并能承重、机身稳定，再抬L4。悬空、打滑或倾斜时不要继续。'
                if k == 2 else '确认两后爪接地承重、双前爪抓稳、防倾可靠，解除推车止挡后再蹬地。')
        append(f'落脚，轮心比闭轮高 {drop:g} mm', 'rear_land',
               [jtargets(p) for p in poses[2*n:]], points[2*n:], gate)
        return stages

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
        offsets = {i: targets[i]-self.held[i] for i in REAR_WHEELS}
        batch = []
        for k, leg in enumerate(REAR, 2):
            left, right = init.WHEEL_PAIRS[leg]
            if offsets[left] + offsets[right] != 0:
                raise ValueError(f'{leg}滚动期间闭合相位目标发生变化')
            lift, *following = self.transfers[leg]
            lift = self.offset_stage(lift, offsets)
            batch.append(lift)
            # 抬起后才更换该腿的圈数分支。另一腿保持滚动停点或上次张爪落脚点。
            rest = dict(lift.goal)
            shift = 4096 * round(offsets[left] / 4096)
            offsets.update({left: shift, right: -shift})
            for i in (left, right):
                rest[i] = self.zero[i] + offsets[i]
                if abs(rest[i] - lift.goal[i]) > 2048 + init.PHASE_TOLERANCE:
                    raise ValueError(f'ID{i}后轮回正行程异常')
            cart.check_cart_limits(f'{leg}回正', rest, self.io.initial_rows, upright=True)
            batch.append(cart.interpolate_cart_stage(
                f'{leg}悬空就近回正', 'rephase', k, lift.goal, [dict(lift.goal), rest],
                self.io.initial_rows, lift.geometry_config, self.motion_speed_scale, tcp=lift.tcp_goal))
            batch.extend(self.offset_stage(s, offsets) for s in following)

        previous = targets
        for stage in batch:
            leg = stage.geometry_config['transfer_leg']
            moving = (*init.LEGS[leg], *init.WHEEL_PAIRS[leg])
            if stage.sample(0.) != previous or stage.sample(stage.duration) != stage.goal:
                raise ValueError(f'{stage.name}切换目标不连续')
            for i, curve in zip(cart.IDS, stage.curves):
                if i in moving:
                    continue
                offset = (stage.tick_offsets or {}).get(i, 0)
                if (i in stage.active or stage.goal[i] != previous[i] or np.any(curve.c[:-1])
                        or np.any(curve.c[-1]+offset != previous[i])):
                    raise ValueError(f'{stage.name}不允许改变支撑侧或前腿ID{i}')
            previous = stage.goal
        walking = self.shifted_gait(self.start_gait, offsets)
        if walking[0].sample(0.) != previous:
            raise ValueError('两侧落脚点与蹬地起点不连续')
        return batch + walking

    def manual_plan(self, command, stage, targets, rows, paused):
        if not self.endpoint_status(replace(stage, goal=targets), rows)['ok']:
            raise ValueError('请检查姿态、轮爪相位和停稳回读，再重新确认。')
        if command == 'stride' and stage.kind == 'gait' and not stage.gate and not paused:
            offsets = {i: targets[i] - self.repeat_gait[-1].goal[i] for i in REAR_WHEELS}
            return self.shifted_gait(self.repeat_gait, offsets)
        if stage.kind not in ('close', 'rear_push') or (paused and stage.kind != 'rear_push'):
            raise ValueError('请先完成第17步或当前蹬地周期')
        if command == 'roll' and not paused:
            roll = cart.next_push(self.roll_template, targets, self.io.initial_rows, self.roll_number + 1)
            self.roll_number += 1
            return [roll]
        if command == 'switch_gait':
            batch = self.switch_gait(targets)
            self.done_text = 'L3、L4已交替蹬地一周期，保持落脚姿态。确认稳定后可再蹬一周期。'
            return batch
        raise ValueError('当前阶段不能执行该动作')

    def check_path(self, stage, initial, count):
        radius = self.io.cfg.radius
        zero = self.model.angles(initial)
        ground = min(self.model.fk(k, p)[2] for k, p in enumerate(zero)) - radius
        for t in np.linspace(0., stage.duration, 2 * count - 1):
            sample = stage.sample(t)
            cart.check_cart_limits(stage.name, sample, self.io.initial_rows, upright=True)
            if any(sample[i] != initial[i] for leg in REAR for i in init.WHEEL_PAIRS[leg]):
                raise ValueError('准备阶段禁止改变后轮半爪目标')
            for leg in FRONT:
                phase = sum(sample[i] - initial[i] for i in init.WHEEL_PAIRS[leg])
                if not 0 <= phase * cart.TICK_DEG <= 120:
                    raise ValueError(f'{leg}开合轨迹越界')
            if stage.kind != 'position':
                continue  # 其余两段只改变半爪，腿部包络与本段终点一致。
            q = self.model.angles(sample)
            for k, p in enumerate(q):
                if self.model.fk(k, p)[2] - radius < ground - 1.:
                    raise ValueError(f'L{k+1}轮爪模型包络低于名义地面')
                for j in range(k):
                    if cart.leg_pair_clearance(self.model, q, j, k, radius) < 5.:
                        raise ValueError(f'L{j+1}与L{k+1}直达路径模型间距不足5 mm')

    def check(self, rows, targets, initial, stage):
        if stage and (stage.geometry_config or {}).get('j4_base_deg'):
            # 分别更新已经回正的腿，尚未抬起的闭轮仍保留本次初始化的相位基准。
            initial = dict(initial)
            for leg in stage.geometry_config.get('reset_legs', REAR):
                initial.update({i: self.zero[i] for i in init.WHEEL_PAIRS[leg]})
            for leg in stage.geometry_config.get('opened_legs', REAR):
                error = sum(rows[i]['position'] - targets[i] for i in init.WHEEL_PAIRS[leg])
                if abs(error) > cart.OPEN_PHASE_TOLERANCE_TICKS:
                    raise RuntimeError(f'{leg}后爪相位误差{error} tick，超过步态4°容差')
        super().check(rows, targets, initial, stage)

    def opening_follow_thresholds(self, stage, rows, targets):
        if stage.kind == 'open' and (stage.geometry_config or {}).get('transfer_leg'):
            pair = init.WHEEL_PAIRS[stage.geometry_config['transfer_leg']]
            return gait.opening_thresholds(stage, rows, targets, pair)
        return super().opening_follow_thresholds(stage, rows, targets)

    def opening_candidate_limit(self, stage, rows, targets):
        if stage.kind == 'open' and (stage.geometry_config or {}).get('j4_base_deg'):
            return cart.OPEN_PHASE_LEAD_TICKS
        return super().opening_candidate_limit(stage, rows, targets)

    def endpoint_ok(self, stage, rows):
        if stage.kind == 'rear_push':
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
            # 一腿仍处于滚动姿态时不能对它应用另一腿的J4-A和开爪判据。
            goal = self.model.angles(stage.goal)
            heading = []
            for k in (2, 3):
                reference = goal[k, 3]
                if bases[k] is not None:
                    reference = gait.paired_j4(q[k], bases[k])
                    limits[k-2] = gait.GAIT_HEADING_TOLERANCE_DEG
                heading.append(float(q[k, 3]-reference))
            if metadata.get('transfer_leg'):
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
        ok = (not pending and error <= tolerance and heading_ok and height_error <= APPROACH_MM/2
              and all(p <= (cart.OPEN_PHASE_TOLERANCE_TICKS if leg in opened else init.PHASE_TOLERANCE)
                      for leg, p in phases.items()))
        return dict(ok=ok, error_mm=error, tolerance_mm=tolerance,
                    heading_ok=heading_ok, heading_deg=heading, heading_limits_deg=limits,
                    transfer_z_error_mm=height_error if metadata.get('transfer_leg') else None,
                    transfer_z_limit_mm=APPROACH_MM/2,
                    phase_error_ticks=phases, unsettled_ids=pending, capture_ok=True)

    def continue_blocked(self, stage, rows):
        if stage.gate and not self.endpoint_ok(stage, rows):
            return dict(text='姿态、轮向、开度或停稳回读未达标，保持当前目标。检查后重新确认。')


class ObstacleApp(CartApp):
    def __init__(self, root, port, baud):
        self.root, self.port, self.baud = root, port, baud
        self.controller, self.closing, self.error = None, False, ''
        self.switch_pending = False
        self.stage_kind, self.state = None, 'idle'
        root.title('轮爪机器人 · 实验三 · 滚动推车与后爪蹬地【实机】')
        root.geometry('1120x790')
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='第17步双爪持杆 → 后轮滚动 → 遇阻切换 L3、L4 交替蹬地',
                  font=('', 13)).pack(anchor='w', pady=(0, 10))
        for text in (
            '第17步后双前腿和前爪目标固定。J1～J3模式3，J4和轮爪模式4。每次点击滚动一段或蹬地一周期。',
            '初次抬臂前须承托机身，先移开车杆。滚动时点击切换会先暂停。切换时固定推车并做好防倾保护。',
            'L4支撑，L3先抬起回正、张爪、落脚。确认L3实际承重后才抬L4。触地过早、悬空或侧倾时勿继续。',
            '无力、倾角和打滑反馈。暂停保持力矩，结束、Esc、关窗或故障会尝试卸力。'):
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
        ttk.Label(drive, text=f'每次滚动距离 / mm（1～{cart.PUSH_STEP_MM}）').pack(side='left')
        self.distance = tk.StringVar(value=str(cart.PUSH_STEP_MM))
        entry = ttk.Entry(drive, textvariable=self.distance, width=7)
        entry.pack(side='left', padx=8)
        self.entries.append(entry)
        self.roll_button = ttk.Button(drive, text='后轮滚动', command=lambda: self.drive_command('roll'),
                                      state='disabled')
        self.switch_button = ttk.Button(drive, text='切换到步态蹬地', command=self.switch, state='disabled')
        self.roll_button.pack(side='left', padx=3)
        self.switch_button.pack(side='left', padx=3)
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x', pady=(12, 0))
        self.init_button = ttk.Button(buttons, text='1 初始化并预检', command=self.initialize)
        self.continue_button = ttk.Button(buttons, text='2 抬臂并张开双爪', command=self.advance, state='disabled')
        self.pause_button = ttk.Button(buttons, text='暂停并保持', command=lambda: self.drive_command('pause'),
                                       state='disabled')
        self.end_button = ttk.Button(buttons, text='结束并卸力', command=self.end, state='disabled')
        for button in (self.init_button, self.continue_button, self.pause_button, self.end_button):
            button.pack(side='left', padx=3)
        self.build_monitor(frame, frame, OUTPUT.name)
        self.status.set('尚未连接。请先可靠承托机身，点击初始化后会驱动实机。')

    def initialize(self):
        try:
            values = {leg: field.get().strip() for leg, field in self.pad_drop.items()}
            if any(values.values()) and not all(values.values()):
                raise ValueError('请同时填写L3和L4的下伸量，或两项都留空仅滚动')
            drops = {leg: float(v) for leg, v in values.items()} if all(values.values()) else None
            self.controller = ObstacleController(self.port, self.baud, float(self.distance.get()), drops)
        except Exception as exc:
            messagebox.showerror('越障准备参数错误', str(exc))
            return
        self.error = ''
        self.switch_pending = False
        self.roll_button.configure(text=f'后轮滚动 {self.controller.config["push_distance_mm"]:g} mm')
        for entry in self.entries:
            entry.configure(state='disabled')
        self.init_button.configure(state='disabled')
        self.end_button.configure(state='normal')
        self.torque.set('实测力矩待回读')
        self.joint_status.set('初始化中，表内旧读数不代表当前状态')
        self.controller.start()

    def drive_controls(self, state):
        rolling = self.stage_kind == 'rear_push' and state in ('moving', 'paused')
        ready = state in ('done', 'push_ready') and self.stage_kind in ('close', 'rear_push')
        can_switch = (ready or rolling) and not self.controller.gait_error
        self.roll_button.configure(state='normal' if ready and not self.switch_pending else 'disabled')
        self.switch_button.configure(text='取消切换' if self.switch_pending else '切换到步态蹬地',
                                     state='normal' if can_switch else 'disabled')
        self.pause_button.configure(state='normal' if state == 'moving' else 'disabled')

    def switch(self):
        self.switch_pending = not self.switch_pending
        if self.switch_pending and self.state == 'moving':
            self.drive_command('pause')
            return
        self.update_actions()
        if not self.switch_pending:
            self.status.set('已取消切换，保持当前目标。')

    def advance(self):
        if self.switch_pending:
            self.switch_pending = False
            self.continue_button.configure(state='disabled')
            self.drive_command('switch_gait')
        elif self.state == 'done' and self.stage_kind == 'gait':
            self.continue_button.configure(state='disabled')
            self.drive_command('stride')
        else:
            super().advance()

    def state_controls(self, event):
        self.state = event['state']
        self.stage_kind = event.get('stage_kind')
        self.paused = self.state == 'paused'
        self.stage_leg = event.get('stage_leg')
        self.update_actions()

    def update_actions(self):
        label = None
        if self.switch_pending:
            self.status.set('保持中。固定推车并做好防倾保护。确认L4可靠支撑，双前爪抓稳，再抬L3。未走完的滚动段将取消。')
            label = '确认L4支撑，抬L3'
        elif self.paused:
            label = '确认稳定，恢复本段'
        elif self.state == 'waiting':
            leg = 'L3' if self.stage_leg == 2 else 'L4'
            label = {None: '2 抬臂并张开双爪', 'open': '3 车杆已放好，确认合爪',
                     'rear_lift': f'确认{leg}离地，回正并张爪',
                     'rear_near': f'确认有间隙，{leg}落脚',
                     'rear_land': '确认L3承重，抬L4' if leg == 'L3' else '确认双爪承重，开始蹬地'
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
