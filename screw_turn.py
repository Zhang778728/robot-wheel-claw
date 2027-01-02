"""墙面拧螺丝实机入口。默认点击初始化后连接，--prepare 将直接初始化并运动至右后平移。"""
import argparse
import tkinter as tk
from tkinter import ttk

import cart_motion as cart
from cart_push import CartApp
from initialize_robot import DEFAULT_PORT


# 在这里填写右后平移完成后的动作。空表表示保持，带行首注释的示例不执行。
# (舵机ID, 起点, 终点)，单位为编码器绝对角度（°），多圈轴保留圈数。
# None 接上一段目标，数字起点用于核对。外层列表逐项确认，内层 [] 同步执行。
# 按 J1/J2/J3/J4/左半爪/右半爪 排列：
# L1 右前 0/1/2/3/4/5       L2 左前 6/7/8/9/10/11
# L3 右后 18/19/20/21/23/22  L4 左后 12/13/14/15/16/17
encoder_steps = [
    # L2先单独屈起J2，让轮爪离地，再转向墙面。直接三轴同步会在起步时压向地面。
    (7, None, 125.00),
    [(6,None,220.00),(7,None,92.01),(8,None,94.99)], #拧螺丝动作准备
    # ID11的闭合目标随本次回正相位略有变化，沿用上一目标，保留ID10圈数检查。
    [(10,120.76,150.76),(11,None,327.51)], # L2 轮爪张开到约60°
    [(10,150.76,142.21),(11,327.51,323.05)], #L2闭合抓螺丝
    # (0, None, 165.00),                           # 单轴
    # [(1, None, 130.00), (2, None, 236.43)],     # 两轴同步
    # [(1, 130.00, 132.00), (2, 236.43, 234.00)], # 核对上一步终点
]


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
        if not isinstance(config['encoder_steps'], list):
            raise ValueError('encoder_steps 须为列表，不追加动作请填 []')
        super().__init__(config, port, baud)

    def make_plan(self, initial):
        c = dict(self.config, _base_profiles=self.io.base_profiles,
                 _rotate_profiles=self.io.rotate_profiles)
        stages = cart.build_plan(c, initial, self.io.initial_rows, self.model,
                                 after_shift_steps=c['encoder_steps'])
        if c.get('prepare'):
            if [s.kind for s in stages[:2]] != ['body', 'body'] or (len(stages) > 2 and not stages[1].gate):
                raise ValueError('准备阶段或手写动作确认点不符合预期，拒绝自动执行')
            stages[0].gate = ''
            self.ready_text = '预检通过，按启动参数执行下蹲和右后平移，完成后保持。'
        else:
            self.ready_text = '预检通过。确认四足着地、机身有防倾支撑、墙面间隙充足后继续下蹲。'
        if len(stages) > 2:
            stages[1].gate = '右后平移到位，24台保持。确认防倾承托可靠、L2可以离地后再继续。' + stages[1].gate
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
        self.config.update(motion_speed_scale=ScrewController.motion_speed_scale, encoder_steps=encoder_steps)

        root.title('轮爪机器人 · 墙面拧螺丝【实机】')
        root.geometry('1160x700')
        frame = ttk.Frame(root, padding=12)
        frame.pack(fill='both', expand=True)
        c = self.config
        ttk.Label(frame, font=('', 13), text=(
            f'公共初始化 → 动作 {c["motion_speed_scale"]:g} 倍 · 下蹲 {c["body_lower_mm"]:g} mm → 后移 {c["body_back_mm"]:g} mm、'
            f'右移 {c["body_right_mm"]:g} mm → 手写动作 {len(encoder_steps)} 组 → 保持'
        )).pack(anchor='w', pady=(0, 8))
        ttk.Label(frame, text='逐段确认。程序不测实际重心、墙面间隙和接触力。初始化前须可靠承托，结束、Esc、关窗或严重故障会尝试卸力。').pack(anchor='w', pady=(0, 8))
        self.build_cart_buttons(frame, allow_push=False)
        self.build_monitor(frame, frame, ScrewController.output_dir.name)
        self.status.set('尚未连接。点击初始化将驱动实机，J1～J3 用模式 3，J4 和轮爪用模式 4。')
        if prepare:
            self.status.set('已指定自动准备。即将初始化并执行下蹲、右后平移，到位保持。')
            self.init_button.configure(state='disabled')
            root.after_idle(self.initialize)

    def make_controller(self):
        self.start_after_plan = self.prepare
        self.prepare = False  # 再次点击初始化时恢复逐段确认
        return ScrewController(dict(self.config, prepare=self.start_after_plan), self.port, self.baud)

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
                        help='直接驱动实机，初始化后连续下蹲、右后平移并保持，须提前确认支撑和净空')
    args = parser.parse_args()
    root = tk.Tk()
    ScrewApp(root, args.port, args.baud, prepare=args.prepare)
    root.mainloop()


if __name__ == '__main__':
    main()
