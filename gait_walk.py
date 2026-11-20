"""实机对角短步窗口：先公共初始化与预检，再点击开始步态。"""
import argparse
from initialize_robot import DEFAULT_PORT
import tkinter as tk
from tkinter import ttk, messagebox

from cart_push import CartApp
from cart_motion import JOINT_NAMES
from gait_motion import DEFAULTS, GaitController, validate_config


class GaitApp(CartApp):
    """共用已有诊断表、事件刷新、心跳与关闭卸力；参数及入口属于步态任务。"""
    def __init__(self, root, port, baud):
        self.root, self.port, self.baud = root, port, baud
        self.controller, self.closing, self.error = None, False, ''
        self.config = dict(DEFAULTS)
        root.title('轮爪机器人 · +X对角短步【实机】')
        root.geometry('1160x820')
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill='both', expand=True)
        for text in ('公共初始化 → 轮爪朝向沿+X → 四腿左右各开55° → 必要预弯 → L1/L4与L2/L3交替 → 保持站姿',
                     '默认轮心抬升50 mm、每只脚地面落点前进20 mm。支撑脚按地面不滑规划，腿部关节配合机身前进。',
                     'J1～J3模式3，J4及轮爪模式4。保留左右间距，J4补偿腿姿保持朝向；轮爪保持110°开度、不滚动。',
                     '预弯填0时自动搜索0～20 mm的可行值。初始化和起步转向/开爪需可靠外部支撑。',
                     '50 mm是轮心相对支撑高度的抬升；无爪尖接触、机身定位或防倾倒闭环，不能保证真实离地间隙或稳定行走。',
                     '关节9°/s、9°/s²约束重定时。落地目标到位≤3 mm、朝向≤3°且停稳后自动换相，名义周期不是实际周期。'):
            ttk.Label(frame, text=text, wraplength=1100).pack(anchor='w', pady=2)
        fields = ttk.Frame(frame)
        fields.pack(fill='x', pady=10)
        self.values, self.entries = {}, []
        for n, (key, label) in enumerate((('stride_mm', '地面落点前进 / mm'), ('lift_mm', '轮心抬升 / mm'),
                                         ('crouch_mm', '预弯 / mm（0自动）'), ('cycles', '完整周期数'),
                                         ('period_s', '名义周期 / s'))):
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
        self.continue_button = ttk.Button(buttons, text='2 开始步态', command=self.advance, state='disabled')
        self.end_button = ttk.Button(buttons, text='结束并卸力', command=self.end, state='disabled')
        for button in (self.init_button, self.continue_button, self.end_button):
            button.pack(side='left', padx=3)
        self.status = tk.StringVar(value='尚未连接。默认执行1个完整周期，打开窗口不会驱动设备。')
        self.torque = tk.StringVar(value='实测力矩：尚未读取')
        self.joint_status = tk.StringVar(value='等待实测回读；误差=目标−实测')
        for var in (self.status, self.torque, self.joint_status):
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
