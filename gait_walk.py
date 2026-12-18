"""实机 J4-A 对角短步窗口。公共初始化及预检后，分阶段确认转向、开爪、预弯和迈步。"""
import argparse
from initialize_robot import DEFAULT_PORT, WHEEL_PAIRS
import tkinter as tk
from tkinter import ttk, messagebox

from cart_push import CartApp
from cart_motion import JOINT_NAMES
from gait_motion import (DEFAULTS, GaitController, validate_config, L3_OPEN, TICK_DEG,
                         GAIT_TCP_TOLERANCE_MM, GAIT_HEADING_TOLERANCE_DEG)


class GaitApp(CartApp):
    """共用已有诊断表、事件刷新、心跳与关闭卸力；参数及入口属于步态任务。"""
    def __init__(self, root, port, baud):
        self.root, self.port, self.baud = root, port, baud
        self.controller, self.closing, self.error = None, False, ''
        self.config = dict(DEFAULTS)
        root.title('轮爪机器人 · J4-A 双爪贴地优先 · +X 对角短步【实机】')
        root.geometry('1160x820')
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill='both', expand=True)
        for text in ('初始化及预检 → 闭爪转向 → 四腿同步开爪 → 预弯 → L1/L4 与 L2/L3 对角交替 → 保持站姿',
                     'J4-A 按每条腿的俯仰轴对齐双爪，随腿姿微调。+X 是行走方向，四个轮爪不要求平行。',
                     'J1～J3 模式3，J4及轮爪模式4。L3按实测位置张开约99.4°，其他腿约109.9°。预弯填0自动搜索0～20 mm。',
                     '初始化会驱动真机。先可靠支撑并留足转向空间。转向、开爪、预弯后各暂停一次，确认实物再继续。',
                     '爪底采用CAD估计，未测足力、离地高度或机身姿态。若开爪方向异常、单爪悬空或干涉，勿继续。',
                     '默认采用 MuJoCo 固定反馈组参数。名义周期按实机限速延长。'
                     f'换相检查轮心误差≤{GAIT_TCP_TOLERANCE_MM:g} mm、J4-A误差≤{GAIT_HEADING_TOLERANCE_DEG:g}°及关节到位停稳。'):
            ttk.Label(frame, text=text, wraplength=1100).pack(anchor='w', pady=2)
        fields = ttk.Frame(frame)
        fields.pack(fill='x', pady=10)
        self.values, self.entries = {}, []
        for n, (key, label) in enumerate((('stride_mm', '名义步长 / mm'), ('lift_mm', '轮心抬升 / mm'),
                                         ('crouch_mm', '预弯 / mm（0自动）'), ('cycles', '完整周期数'),
                                         ('period_s', '名义周期 / s'), ('duty', '名义支撑占空比（0.51～0.85）'))):
            row, col = divmod(n, 3)
            ttk.Label(fields, text=label).grid(row=row, column=col*2, padx=6, pady=5)
            var = tk.StringVar(value=str(self.config[key]))
            self.values[key] = var
            entry = ttk.Entry(fields, textvariable=var, width=10)
            entry.grid(row=row, column=col*2+1, padx=6)
            self.entries.append(entry)
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x')
        self.init_button = ttk.Button(buttons, text='1 初始化并预检', command=self.initialize)
        self.continue_button = ttk.Button(buttons, text='2 确认稳定 / 继续下一阶段', command=self.advance, state='disabled')
        self.end_button = ttk.Button(buttons, text='结束并卸力', command=self.end, state='disabled')
        for button in (self.init_button, self.continue_button, self.end_button):
            button.pack(side='left', padx=3)
        self.status = tk.StringVar(value='尚未连接。默认执行1个完整周期，打开窗口不会驱动设备。')
        self.torque = tk.StringVar(value='实测力矩：尚未读取')
        self.joint_status = tk.StringVar(value='等待实测回读；误差=目标−实测')
        self.l3_readout = tk.StringVar(value=f'L3 标定位置：左 ID23 = {L3_OPEN[23][1]} tick，右 ID22 = {L3_OPEN[22][1]} tick。按本次闭合圈数平移。')
        for var in (self.status, self.torque, self.l3_readout, self.joint_status):
            ttk.Label(frame, textvariable=var, wraplength=1100).pack(anchor='w', pady=5)
        self.progress = ttk.Progressbar(frame, maximum=100)
        self.progress.pack(fill='x', pady=8)
        joint_frame = ttk.Frame(frame)
        joint_frame.pack(fill='x')
        columns = ('name', 'id', 'mode', 'goal', 'actual', 'error', 'degrees', 'velocity', 'current', 'pwm', 'voltage')
        self.joints = ttk.Treeview(joint_frame, columns=columns, show='headings', height=8)
        for col, label in zip(columns, ('腿/关节', 'ID', '模式', '目标tick', '实测tick', '误差tick',
                                        '误差°', '速度°/s', '电流A', 'PWM%', '电压V')):
            self.joints.heading(col, text=label)
            self.joints.column(col, width=110 if col == 'name' else 75, anchor='center')
        scroll = ttk.Scrollbar(joint_frame, orient='vertical', command=self.joints.yview)
        self.joints.configure(yscrollcommand=scroll.set)
        self.joints.pack(side='left', fill='x', expand=True)
        scroll.pack(side='right', fill='y')
        self.joints.tag_configure('large_error', foreground='#b00020')
        for i, (leg, side, joint) in JOINT_NAMES.items():
            self.joints.insert('', 'end', iid=str(i), values=(f'{side}{leg}/{joint}', i, *(['—']*9)))
        self.detail = tk.Text(frame, height=12, state='disabled', wrap='word')
        self.detail.pack(fill='both', expand=True, pady=8)
        ttk.Label(frame, text='日志：matlab_sim/output/diagonal_gait/；Esc或结束按钮中止并确认卸力。').pack(anchor='w')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<Escape>', lambda _: self.end())
        root.after(50, self.poll)

    def update_joints(self, joints, timestamp):
        super().update_joints(joints, timestamp)
        if not joints:
            return
        by_id = {j['id']: j for j in joints}
        if all(i in by_id for i in WHEEL_PAIRS['L3']):
            parts = []
            for side, i in zip(('左', '右'), WHEEL_PAIRS['L3']):
                j = by_id[i]
                target = j['host_goal_tick']
                actual = j['actual_tick']
                parts.append(f'{side} ID{i} {target} → {actual} tick（{actual*TICK_DEG:.2f}°）')
            self.l3_readout.set('L3 最近目标 → 回读：'+'，'.join(parts))

    def initialize(self):
        try:
            config = dict(self.config)
            config.update({key: float(var.get()) for key, var in self.values.items()})
            validate_config(config)
            self.controller = GaitController(config, self.port, self.baud)
        except Exception as exc:
            messagebox.showerror('步态参数错误', str(exc))
            return
        self.error = ''
        self.l3_readout.set('L3 等待本次实机回读')
        self.joint_status.set('初始化中：表内旧数值不是本次回读')
        for entry in self.entries:
            entry.configure(state='disabled')
        self.init_button.configure(state='disabled')
        self.end_button.configure(state='normal')
        self.controller.start()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=DEFAULT_PORT)
    parser.add_argument('--baud', type=int, default=1000000)
    args = parser.parse_args()
    root = tk.Tk()
    GaitApp(root, args.port, args.baud)
    root.mainloop()


if __name__ == '__main__':
    main()
