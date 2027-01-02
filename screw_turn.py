"""墙面拧螺丝实机入口。默认点击初始化后连接，--prepare 在点击初始化后连续运动至右后平移。"""
import argparse
import math
import tkinter as tk
from tkinter import ttk

import cart_motion as cart
from cart_push import CartApp
from initialize_robot import DEFAULT_PORT


CYCLES = 2      # 总圈数
BACK_MM = 10.0  # 圈间后撤距离（mm）


def screw_steps(model, current, rolling, direction):
    x, back = wheel_targets(model, current, rolling)
    home = x[9]  # 四轮对正后的 ID9 绝对角度，保留圈数
    turned = home + direction*360.00  # 顺时针方向在窗口选择

    # (舵机ID,起点,终点)，单位为编码器绝对角度（°）。None 接上一段目标。
    # 外层逐项确认，内层 [] 同步执行。各腿按 J1/J2/J3/J4/左半爪/右半爪 排列。
    # L1 右前 0/1/2/3/4/5        L2 左前 6/7/8/9/10/11
    # L3 右后 18/19/20/21/23/22  L4 左后 12/13/14/15/16/17
    encoder_steps = [
        [(3,None,x[3]),(9,None,x[9]),(21,None,x[21]),(15,None,x[15])], # 四轮沿X轴对正
        (7,None,125.00), # L2先抬起离地
        [(6,None,220.00),(7,None,92.01),(8,None,94.99)], # 拧螺丝动作准备
        [(10,120.76,150.76),(11,None,327.51)], # L2轮爪张开到约60°
    ]
    for n in range(1, CYCLES+1):
        encoder_steps += [
            [(10,150.76,142.21),(11,327.51,323.05)], # L2闭合抓螺丝
            (9,home,turned), # 顺时针旋转一圈
            [(10,142.21,150.76),(11,323.05,327.51)], # 松爪
            (9,turned,home), # 腕关节反转回正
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
    """由平移后的姿态计算各转向轴和支撑轮的多圈绝对目标。"""
    tick = cart.TICK_DEG
    poses = model.angles(current)
    x, signs = {}, {}
    for k, (leg, ids) in enumerate(cart.init.LEGS.items()):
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
        if config.get('direction') not in (-1, 1):
            raise ValueError('请先核实并选择从机器人看向墙面的顺时针方向')
        if type(CYCLES) is not int or CYCLES < 1 or not math.isfinite(BACK_MM) or BACK_MM <= 0:
            raise ValueError('圈数须为正整数，后撤距离须为正数')
        super().__init__(config, port, baud)

    def make_plan(self, initial):
        c = dict(self.config, _base_profiles=self.io.base_profiles,
                 _rotate_profiles=self.io.rotate_profiles)
        stages = cart.build_plan(c, initial, self.io.initial_rows, self.model,
                                 after_shift_steps=lambda current, rolling: screw_steps(
                                     self.model, current, rolling, c['direction']))
        if c.get('prepare'):
            if [s.kind for s in stages[:2]] != ['body', 'body'] or (len(stages) > 2 and not stages[1].gate):
                raise ValueError('准备阶段或手写动作确认点不符合预期，拒绝自动执行')
            stages[0].gate = ''
            self.ready_text = '预检通过，按启动参数执行下蹲和右后平移，完成后保持。'
        else:
            self.ready_text = '预检通过。确认四足着地、机身有防倾支撑、墙面间隙充足后继续下蹲。'
        if len(stages) > 2:
            stages[1].gate = '右后平移到位，24台保持。确认防倾承托可靠、四轮可转向、L2可离地后再继续。' + stages[1].gate
        for prev, stage in zip(stages, stages[1:]):
            if set(stage.active) == {9}:
                action = ('确认抓紧、顺时针方向和腕部线束整圈余量' if abs(stage.goal[9]-stages[1].goal[9]) > 2048
                          else '确认轮爪已完全脱离螺丝，线束可反转回正')
                prev.gate = action + '。' + prev.gate
            elif set(stage.active) == {4, 5, 23, 22, 16, 17}:
                prev.gate = f'确认L2已脱离、三轮着地且后方可撤 {BACK_MM:g} mm。' + prev.gate
            elif set(stage.active) == {10, 11} and stage.goal[10] < prev.goal[10]:
                prev.gate = '确认螺丝仍在爪内且对中后再抓紧。' + prev.gate
        if stages[-1].kind == 'encoder_move':
            self.done_text = f'{stages[-1].name} 已到位，保持力矩。请人工核对螺丝状态，卸力前先承托机身。'
        return stages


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
            f'右移 {c["body_right_mm"]:g} mm → 四轮对正 X → 拧 {CYCLES} 圈，圈间后撤 {BACK_MM:g} mm → 松爪回正'
        )).pack(anchor='w', pady=(0, 8))
        ttk.Label(frame, text='逐段确认。程序不测实际重心、墙面间隙和接触力。初始化前须可靠承托，结束、Esc、关窗或严重故障会尝试卸力。').pack(anchor='w', pady=(0, 8))
        self.direction = tk.IntVar(value=0)
        row = ttk.Frame(frame)
        row.pack(anchor='w')
        ttk.Label(row, text='已核实顺时针方向（机器人看向墙面）').pack(side='left')
        for sign, label in ((1, 'ID9 增加 360°'), (-1, 'ID9 减少 360°')):
            button = ttk.Radiobutton(row, text=label, variable=self.direction, value=sign)
            button.pack(side='left')
            self.entries.append(button)
        self.build_cart_buttons(frame, allow_push=False)
        self.build_monitor(frame, frame, ScrewController.output_dir.name)
        self.status.set('尚未连接。点击初始化将驱动实机，J1～J3 用模式 3，J4 和轮爪用模式 4。')
        if prepare:
            self.status.set('自动准备模式。选择方向并点击初始化后将连续下蹲、右后平移，到位保持。')

    def make_controller(self):
        self.start_after_plan = self.prepare
        controller = ScrewController(dict(self.config, prepare=self.start_after_plan, direction=self.direction.get()), self.port, self.baud)

        self.prepare = False
        return controller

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
                        help='选择方向并点击初始化后连续下蹲、右后平移并保持，须提前确认支撑和净空')
    args = parser.parse_args()
    root = tk.Tk()
    ScrewApp(root, args.port, args.baud, prepare=args.prepare)
    root.mainloop()


if __name__ == '__main__':
    main()
