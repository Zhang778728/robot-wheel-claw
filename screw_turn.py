"""墙面拧螺丝实机入口。默认点击初始化后连接，--prepare 在点击初始化后连续运动至右后平移。"""
import argparse
import math
import tkinter as tk
from tkinter import ttk

import cart_motion as cart
from cart_push import CartApp
from initialize_robot import DEFAULT_PORT


CYCLES = 5      # 总圈数
BACK_MM = 10.0  # 圈间后撤距离（mm）

# ID9 腕关节。只改 HOME 即可同时调整初始化、抓紧前保持和松爪回正的位置。
HOME_ID9_DEG = 180.00  # 回正角度（°），按标定圈填写
TURN_ID9_DEG = -180.00  # 每次抓紧后相对 HOME 的编码器转角（°）
TURN_END_ID9_DEG = HOME_ID9_DEG + TURN_ID9_DEG  # 拧转终点，默认 0°，自动计算

# ID10、ID11 两半爪的标定圈角度（°），不用手动加减整圈。
OPEN_ID10_DEG = 150.76
OPEN_ID11_DEG = 327.51
GRIP_ID10_DEG = 139.21
GRIP_ID11_DEG = 330.05


def screw_steps(model, current, rolling):
    x, back = wheel_targets(model, current, rolling)

    def wrist(start, end):
        # 两个端点一起平移到初始化选定的圈，保留指定转角和方向。
        shift = (current[9] - round(HOME_ID9_DEG / cart.TICK_DEG)) * cart.TICK_DEG
        return (9, start + shift, end + shift)

    # 两个半爪可在不同圈，各次抓放沿用同一组偏移。
    offsets = cart.l2_claw_turn_offsets(current)
    open10 = OPEN_ID10_DEG + offsets[10]*cart.TICK_DEG
    open11 = OPEN_ID11_DEG + offsets[11]*cart.TICK_DEG
    grip10 = GRIP_ID10_DEG + offsets[10]*cart.TICK_DEG
    grip11 = GRIP_ID11_DEG + offsets[11]*cart.TICK_DEG

    # (舵机ID,起点,终点)，单位为编码器绝对角度（°）。None 接上一段目标。
    # 外层逐项确认，内层 [] 同步执行。各腿按 J1/J2/J3/J4/左半爪/右半爪 排列。
    # L1 右前 0/1/2/3/4/5        L2 左前 6/7/8/9/10/11
    # L3 右后 18/19/20/21/23/22  L4 左后 12/13/14/15/16/17
    encoder_steps = [
        [(3,None,x[3]),(21,None,x[21]),(15,None,x[15])], # 仅 L1、L3、L4 沿 X 轴对正
        [(6,None,220.00),(7,None,92.01),(8,None,94.99)], # 拧螺丝动作准备
        [(10,None,open10),(11,None,open11)], # L2预先张爪
    ]
    for n in range(1, CYCLES+1):
        encoder_steps += [
            [(10,open10,grip10),(11,open11,grip11)], # L2闭合抓螺丝
            wrist(HOME_ID9_DEG, TURN_END_ID9_DEG), # 抓紧后拧转
            [(10,grip10,open10),(11,grip11,open11)], # 松爪
            wrist(TURN_END_ID9_DEG, HOME_ID9_DEG), # 确认松爪后回正
        ]
        if n < CYCLES:
            b = back(n) # 第n次后撤的绝对角度
            encoder_steps += [
                [(4,None,b[4]),(5,None,b[5]),       # L1 右前
                 (23,None,b[23]),(22,None,b[22]),   # L3 右后
                 (16,None,b[16]),(17,None,b[17])],  # L4 左后，三轮同步后撤
            ]

    # 已对正的轴无需重复下发，执行器不接受零位移动作。
    encoder_steps[0] = [m for m in encoder_steps[0] if round(m[2]/cart.TICK_DEG) != current[m[0]]]
    return encoder_steps if encoder_steps[0] else encoder_steps[1:]


def wheel_targets(model, current, rolling):
    """仅计算 L1、L3、L4 三个支撑轮的转向和后撤目标。"""
    tick = cart.TICK_DEG
    poses = model.angles(current)
    x, signs = {}, {}
    for k, (leg, ids) in enumerate(cart.init.LEGS.items()):
        if leg == 'L2':
            continue
        angle, sense = cart.rear_alignment(model, k, poses[k])
        x[ids[3]] = round(float(model.zero[k,3]+model.encoder_sign[k,3]*angle/tick))*tick
        signs[leg] = int(rolling.left_sign[k])*sense

    def back(n):
        distance_ticks = round(math.degrees(n*BACK_MM/rolling.radius)/tick)
        targets = {}
        for leg in ('L1', 'L3', 'L4'):
            left, right = cart.init.WHEEL_PAIRS[leg]
            delta = -signs[leg]*distance_ticks
            targets[left] = (current[left]+delta)*tick
            targets[right] = (current[right]-delta)*tick
        return targets

    return x, back


class ScrewController(cart.CartController):
    task_name = '墙面拧螺丝'
    config_key = 'screw_turn'
    output_dir = cart.ROOT / 'matlab_sim/output/screw_turn'
    uses_rod_plan = False
    motion_speed_scale = 3.  # 轨迹和实机 Profile Velocity 共用，公共初始化独立限速
    opening_limits_by_leg = cart.CART_OPENING_LIMITS_DEG
    planning_text = '正在预检四足下蹲、右后平移和手写动作。'
    done_text = '右后平移目标到位，动作表为空，24台保持力矩。请核对实际支撑，卸力前先承托机身。'

    def __init__(self, config, port, baud):
        cart.validate_ranges(config, cart.BODY_RANGES)
        if type(CYCLES) is not int or CYCLES < 1 or not math.isfinite(BACK_MM) or BACK_MM <= 0:
            raise ValueError('圈数须为正整数，后撤距离须为正数')
        angles = (HOME_ID9_DEG, OPEN_ID10_DEG, OPEN_ID11_DEG, GRIP_ID10_DEG, GRIP_ID11_DEG)
        if not all(math.isfinite(a) and 0 <= a < 360 for a in angles):
            raise ValueError('HOME、OPEN、GRIP 请填写 0° 到小于 360° 的标定圈角度')
        if not -360 <= TURN_ID9_DEG < 0 or not round(TURN_ID9_DEG/cart.TICK_DEG):
            raise ValueError('ID9 拧转角须为负数，至少一个刻度，最多一圈')
        if (round(GRIP_ID10_DEG/cart.TICK_DEG) + round(GRIP_ID11_DEG/cart.TICK_DEG)
                >= round(OPEN_ID10_DEG/cart.TICK_DEG) + round(OPEN_ID11_DEG/cart.TICK_DEG)):
            raise ValueError('GRIP 的合计开度须小于 OPEN，请核对两个半爪的目标角度')
        super().__init__(config, port, baud)
        self.io.initial_j4_ticks[9] = round(HOME_ID9_DEG/cart.TICK_DEG)
        self.wrist_home_tick = None

    def make_plan(self, initial):
        self.wrist_home_tick = initial[9]
        if (initial[9] - self.io.initial_j4_ticks[9]) % 4096:
            raise ValueError('ID9 初始化位置与 HOME 设置不一致，请核对角度')
        # 墙面任务的手写角度按实测值执行，名义地面间隙仅写入计划日志。
        c = dict(self.config, encoder_ground_log_only=True, _base_profiles=self.io.base_profiles,
                 _rotate_profiles=self.io.rotate_profiles)
        stages = cart.build_plan(c, initial, self.io.initial_rows, self.model,
                                 after_shift_steps=lambda current, rolling: screw_steps(
                                     self.model, current, rolling))
        # 抓紧前不允许任何阶段改变 ID9，包括下蹲、平移和支撑轮对正。
        for stage in stages:
            if 9 in stage.active or stage.goal[9] != initial[9]:
                raise ValueError(f'{stage.name} 在抓紧前改变了 ID9 初始化位置')
            if 'L2' in stage.geometry_config.get('_encoder_closing_legs', ()):
                break
        if c.get('prepare'):
            if [s.kind for s in stages[:2]] != ['body', 'body'] or (len(stages) > 2 and not stages[1].gate):
                raise ValueError('准备阶段或手写动作确认点不符合预期，拒绝自动执行')
            stages[0].gate = ''
            self.ready_text = '预检通过，按启动参数执行下蹲和右后平移，完成后保持。'
        else:
            self.ready_text = '预检通过。确认四足着地、机身有防倾支撑、墙面间隙充足后继续下蹲。'
        if len(stages) > 2:
            stages[1].gate = '右后平移到位，24台保持。确认防倾承托可靠、三个支撑轮可转向、L2可离地后再继续。' + stages[1].gate
        cycle = 0
        for prev, stage in zip(stages, stages[1:]):
            axes = set(stage.active)
            if axes == {10, 11} and 'L2' in stage.geometry_config['_encoder_closing_legs']:
                cycle += 1
                action, prompt = '抓紧', '确认螺丝在爪内且已对中'
            elif axes == {9} and stage.goal[9] < prev.goal[9]:
                action, prompt = '拧转', '确认已抓紧、方向正确且线束有余量'
            elif axes == {10, 11} and cycle:
                action, prompt = '松爪', '拧转到位，ID9 保持。确认可以松爪'
            elif axes == {9}:
                action, prompt = '空爪回正', '确认轮爪已完全脱离螺丝，线束可反转'
            elif axes == {4, 5, 23, 22, 16, 17}:
                action, prompt = '后撤', f'确认 L2 已脱离、三轮着地且后方可撤 {BACK_MM:g} mm'
            else:
                continue
            stage.name = f'第 {cycle}/{CYCLES} 圈 · {action} · {stage.name}'
            prev.gate = f'{prompt}。点击继续执行「{stage.name}」。'
        if stages[-1].kind == 'encoder_move':
            self.done_text = f'{stages[-1].name} 已到位，保持力矩。请人工核对螺丝状态，卸力前先承托机身。'
        return stages

    def continue_blocked(self, stage, rows):
        # 等待人工确认时负载可能变化，转腕前再次核对两半爪是否仍在目标位置。
        if set(stage.active) == {10, 11}:
            for i in (10, 11):
                if (abs(rows[i]['position']-stage.goal[i]) > cart.CART_POSITION_TOLERANCE_TICKS
                        or abs(rows[i]['velocity']) > 1):
                    return dict(text=f'ID{i} 尚未在目标位置停稳，保持当前目标。确认轮爪状态后再继续。')
        return super().continue_blocked(stage, rows)


class ScrewApp(CartApp):
    show_encoder_angles = True

    def __init__(self, root, port, baud, *, prepare=False):
        self.root, self.port, self.baud = root, port, baud
        self.controller, self.closing, self.error, self.state = None, False, '', 'idle'
        self.entries = []
        self.prepare = prepare
        self.start_after_plan = False
        defaults = cart.cart_defaults()
        self.config = {key: defaults[key] for key in (*cart.BODY_RANGES, 'ground_z_mm')}
        self.config.update(motion_speed_scale=ScrewController.motion_speed_scale)

        root.title('轮爪机器人 · 墙面拧螺丝【实机】')
        root.geometry('1160x700')
        frame = ttk.Frame(root, padding=12)
        frame.pack(fill='both', expand=True)
        c = self.config
        ttk.Label(frame, font=('', 13), text=(
            f'公共初始化 → 动作 {c["motion_speed_scale"]:g} 倍 · 下蹲 {c["body_lower_mm"]:g} mm → 后移 {c["body_back_mm"]:g} mm、'
            f'右移 {c["body_right_mm"]:g} mm → 三个支撑轮对正 X → 拧 {CYCLES} 圈，圈间后撤 {BACK_MM:g} mm → 松爪回正'
        )).pack(anchor='w', pady=(0, 8))
        ttk.Label(frame, text='手写动作的名义地面间隙仅记录。逐段确认支撑及地面、墙面净空。初始化前须可靠承托，结束、Esc、关窗或严重故障会尝试卸力。').pack(anchor='w', pady=(0, 8))
        ttk.Label(frame, text=(
            f'标定圈角度  ID9 回正 {HOME_ID9_DEG:.2f}°，每次拧转 {TURN_ID9_DEG:+g}°'
            f'    ID10 / ID11 张开 {OPEN_ID10_DEG:.2f}° / {OPEN_ID11_DEG:.2f}°'
            f'，抓紧 {GRIP_ID10_DEG:.2f}° / {GRIP_ID11_DEG:.2f}°'
        )).pack(anchor='w')
        self.wrist_status = tk.StringVar(value='等待 ID9 回读。拧转、松爪、空爪回正均需逐段确认。')
        ttk.Label(frame, textvariable=self.wrist_status, font=('', 11, 'bold')).pack(anchor='w', pady=(4, 8))
        self.build_cart_buttons(frame, allow_push=False)
        self.build_monitor(frame, frame, ScrewController.output_dir.name)
        self.status.set('尚未连接。点击初始化将驱动实机，J1～J3 用模式 3，J4 和轮爪用模式 4。')
        if prepare:
            self.status.set('自动准备模式。点击初始化后将连续下蹲、右后平移，到位保持。')

    def make_controller(self):
        self.wrist_status.set('等待本次 ID9 初始化和回读')
        self.start_after_plan = self.prepare
        controller = ScrewController(dict(self.config, prepare=self.start_after_plan), self.port, self.baud)

        self.prepare = False
        return controller

    def update_joints(self, joints, timestamp):
        super().update_joints(joints, timestamp)
        if not joints or self.controller.wrist_home_tick is None:
            return
        wrist = next(j for j in joints if j['id'] == 9)
        angle = wrist['actual_tick'] * cart.TICK_DEG
        delta = (wrist['actual_tick'] - self.controller.wrist_home_tick) * cart.TICK_DEG
        self.wrist_status.set(
            f'ID9 最近回读 {angle:.2f}°    相对回正位 {delta:+.2f}°    拧转终点 {TURN_ID9_DEG:+g}°    '
            f'距拧转终点 {abs(TURN_ID9_DEG-delta):.2f}°（编码器角度）')

    def state_controls(self, event):
        super().state_controls(event)
        if self.start_after_plan and self.state == 'waiting' and self.stage_kind is None:
            self.start_after_plan = False
            self.advance()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=DEFAULT_PORT)
    parser.add_argument('--baud', type=int, default=1000000)
    parser.add_argument('--prepare', action='store_true',
                        help='点击初始化后连续下蹲、右后平移并保持，须提前确认支撑和净空')
    args = parser.parse_args()
    root = tk.Tk()
    ScrewApp(root, args.port, args.baud, prepare=args.prepare)
    root.mainloop()


if __name__ == '__main__':
    main()
