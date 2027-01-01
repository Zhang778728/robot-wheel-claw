"""实验三实机入口。抬臂张爪、人工搭杆、下半爪合拢，人工确认后调姿。"""
import argparse
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

import cart_motion as cart
from cart_push import CartApp
import initialize_robot as init


FRONT = ('L1', 'L2')
REAR = ('L3', 'L4')
OUTPUT = cart.ROOT / 'matlab_sim/output/cart_obstacle'
POSTURE_DEG = {1: 204., 7: 204., 2: 168., 8: 168.}  # Wizard 绝对编码器角
POSTURE_SPEED = 2.0  # 规划轨迹峰值上限，°/s


def start_targets(pose, initial):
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


class ObstacleController(cart.CartController):
    uses_rod_plan = False
    plan_method = 'lower_claw_manual_posture'
    manual_commands = ('adjust_posture',)
    planning_text = '正在预检抬臂、张爪、合爪和手动调姿路径。'
    output_dir = OUTPUT
    opening_limits_by_leg = dict(L1=120., L2=120., L3=110., L4=110.)
    ready_text = '预检通过。确认外部支撑可靠、车杆在运动范围外、四腿周围净空充足，再开始抬臂。'
    done_text = '合爪已到位，24台保持。请确认双爪抓稳、机身支撑和运动空间充足，点击“4 调整姿势”后才会调姿。'

    def __init__(self, port, baud):
        pose = cart.cart_defaults()['obstacle_start']
        super().__init__(pose, port, baud)
        if self.model.model_id != pose['model_id']:
            raise ValueError('共享运动学模型与第17步参考计划不一致，请核对姿态')
        self.io.operating_modes = dict(cart.CART_OPERATING_MODES)

    def make_plan(self, initial):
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
            ('下半爪 ID4、ID10 同步合拢，上半爪 ID5、ID11 保持', 'close', held, ''),
        ):
            samples = [{i: current[i] + (goal[i] - current[i]) * t for i in cart.IDS}
                       for t in cart.smooth_fraction(np.linspace(0., 1., 101))]
            stage = cart.interpolate_cart_stage(name, kind, -1, current, samples, rows, profiles,
                                                self.motion_speed_scale, gate=gate, tcp=points)
            if kind == 'close' and set(stage.active) != {4, 10}:
                raise ValueError('合爪阶段仅允许 ID4、ID10 改变目标')
            self.check_path(stage, initial, len(samples))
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
        self.check_path(posture, initial, len(samples))
        self.posture = posture
        return stages

    def manual_plan(self, command, stage, targets, rows, paused):
        if command != 'adjust_posture' or paused or stage.kind != 'close':
            raise ValueError('只能在合爪完成并保持时调整姿势。')
        if targets != stage.goal or not self.endpoint_ok(stage, rows):
            raise ValueError('合爪姿态或停稳回读未达标，请核对夹持和支撑后再点击调整姿势。')
        self.done_text = '调姿完成，24台保持并持续回读。请核对机身姿态和夹持状态。'
        return [self.posture]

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
        if stage.gate and not self.endpoint_ok(stage, rows):
            return dict(text='姿态、轮向、开度或停稳回读未达标，保持当前目标。检查后重新确认。')


class ObstacleApp(CartApp):
    def __init__(self, root, port, baud):
        self.root, self.port, self.baud = root, port, baud
        self.controller, self.closing, self.error = None, False, ''
        self.stage_kind, self.state = None, 'idle'
        root.title('轮爪机器人 · 实验三 · 合爪与手动调姿【实机】')
        root.geometry('1120x790')
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='抬臂张爪 → 人工搭杆 → 合爪保持 → 点击调整姿势',
                  font=('', 13)).pack(anchor='w', pady=(0, 10))
        for text in (
            '合爪仅 ID4、ID10 各收约93.2°，ID5、ID11 保持张开目标。请先空载核对上下方向和行程。',
            '全程承托机身并防倾。先移开车杆，等提示张开到位再搭杆，双手离开后确认合爪。',
            '调姿只改变 ID1、7 至 204° 和 ID2、8 至 168°。双爪会向内靠近，须核对杆上滑移空间和支撑。',
            '无力、倾角和打滑反馈。运行中单次丢包先冻结目标，重读稳定后人工确认。结束、Esc、关窗或持续故障会尝试卸力。'):
            ttk.Label(frame, text=text, wraplength=1020).pack(anchor='w', pady=2)
        self.entries = []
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
