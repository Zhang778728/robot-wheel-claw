"""L2 拧螺母 · 实机入口，启动界面不打开串口。"""
from collections import deque
import json
import math
import queue
import tkinter as tk
from tkinter import messagebox, ttk
import time

from nut_motion import (ARRIVAL_TICKS, AXIS_LIMIT_MM, AXIS_READY_SAMPLES, CALIBRATION, CURRENT_METHOD,
                        CROSS_GRIP, FAST_TIMING, FREE_JAW_SPEED, Controller, HIGH, OUTPUT, STEPS, Setup, height_window,
                        JAW_PHASE_LIMIT, JAW_READY_SAMPLES, TRIM_TRIGGER, TRIM_GOAL,
                        TRIM_STEP, TRIM_MAX_STEPS, TRIM_BUDGET)
from path_motion import settings

# 空值必须按现场填写，不用样例代替设备保护值。
FIELDS = (
    ('x', '轴线 X · 前 mm', '340'), ('y', '轴线 Y · 左 mm', '40'),
    ('z', '螺母中心离地 mm', '10'), ('top', '螺杆顶离地 mm', '40'),
    ('clearance', '撤离净空 mm', '5'), ('heading', '十字夹持轴 °', '0'),
    ('opening', '预张总开度 °', '60'),
    ('neutral_tick', 'J4 无扭转零位 tick', ''),
    ('cable_min', '线束负向下限 °', ''), ('cable_max', '线束正向上限 °', ''),
    ('claw_trip', '半爪保护上限 mA', ''), ('wrist_trip', 'J4 保护上限 mA', ''),
    ('pitch', '每圈上升 mm', ''), ('remaining', '可用螺纹 mm', ''),
    ('speed', 'J4 峰值 °/s', '2'), ('target', '目标圈数 / 高度', ''))
TURN_KEYS = ('pitch', 'remaining', 'speed', 'target')


class App:
    def __init__(self, root):
        self.root = root
        self.radius = settings().radius
        self.controller = None
        self.fields, self.inputs = {}, []
        self.samples = deque(maxlen=160)
        self.feet = self.predicted = self.cal = None
        self.token = 0
        self.axis_token = None
        self.exit_after = self.paused = False
        self.status = tk.StringVar(value=f'回零、跟随及到位误差 ≤{ARRIVAL_TICKS} tick，回零和动作终点需连续三轮停稳')
        self.detail = tk.StringVar(value='首次使用请先核对高级设置，再进行电流标定。')
        self.calc = tk.StringVar()
        self.run_text = tk.StringVar(value='等候实测回读')
        self.jaw_readout = tk.StringVar(value='实测总张角  —\n目标总张角  —')
        self.jaw_read_time = None
        self.balance_text = tk.StringVar(value='支撑三角形 · 预检后显示')
        self.cal_text = tk.StringVar()
        self.summary = tk.StringVar(value='未连接')
        self.progress = tk.StringVar(value='等待初始化')
        self.port = tk.StringVar(value='COM7')
        self.pace = tk.StringVar(value='加快')
        self.auto_trim = tk.BooleanVar(value=True)
        self.cal_pace = None
        self.direction = tk.StringVar(value='俯视逆时针')
        self.by = tk.StringVar(value='圈数')
        self.fields = {key: tk.StringVar(value=value) for key, _, value in FIELDS}
        self.labels = {key: label for key, label, _ in FIELDS}
        root.title('轮爪机器人   /   L2 十字螺母控制 · 支持低位试夹')
        root.geometry(f'{min(990,root.winfo_screenwidth()-25)}x{min(755,root.winfo_screenheight()-75)}')
        root.minsize(886, 665)
        root.protocol('WM_DELETE_WINDOW', self.close)
        style = ttk.Style()
        style.theme_use('clam')
        font = 'Microsoft YaHei UI'
        paper, bg, ink, teal = '#ffffff', '#eef3f5', '#1b3443', '#08675f'
        style.configure('.', font=(font, 10), foreground=ink, background=bg)
        style.configure('TButton', background=paper, bordercolor='#cddadd', lightcolor=paper,
                        darkcolor=paper, padding=(9, 5), focuscolor='none')
        style.map('TButton', background=[('disabled', '#e8eeef'), ('active', '#d8eeea')],
                  foreground=[('disabled', '#788b94')])
        for name, color, active in [('Go', teal, '#08504d'), ('Stop', '#ae3e31', '#8a3026')]:
            style.configure(name+'.TButton', background=color, foreground=paper,
                            bordercolor=color, lightcolor=color, darkcolor=color)
            style.map(name+'.TButton', background=[('disabled', '#e8eeef'), ('active', active)])
        style.configure('Card.TFrame', background=paper)
        style.configure('Card.TLabel', background=paper)
        style.configure('Muted.TLabel', foreground='#476674', background=paper, font=(font, 9))
        style.configure('Section.TLabel', font=(font, 11, 'bold'), background=paper)
        style.configure('Title.TLabel', font=(font, 15, 'bold'), foreground=teal)
        style.configure('Headline.TLabel', font=(font, 11, 'bold'), foreground=teal, background=paper)
        style.configure('TNotebook.Tab', padding=(16, 5))
        style.map('TNotebook.Tab', background=[('selected', paper)], foreground=[('selected', teal)])
        style.configure('Treeview', rowheight=24, background=paper, fieldbackground=paper)
        main = ttk.Frame(root, padding=(16, 10))
        main.pack(fill='both', expand=True)
        toolbar = ttk.Frame(main)
        toolbar.pack(fill='x')
        ttk.Label(toolbar, text='L2   十字螺母', style='Title.TLabel').pack(side='left', padx=(0, 16))
        self.start = ttk.Button(toolbar, text='初始化', command=self.initialize, style='Go.TButton')
        self.start.pack(side='left')
        self.home = ttk.Button(toolbar, text='恢复零位', command=lambda: self.initialize(home_only=True))
        self.home.pack(side='left', padx=6)
        ttk.Button(toolbar, text='卸力退出', command=self.close).pack(side='right')
        self.release = ttk.Button(toolbar, text='卸力并断开', state='disabled', command=self.disconnect)
        self.release.pack(side='right', padx=6)
        ttk.Label(toolbar, textvariable=self.summary).pack(side='right', padx=8)

        status = ttk.Frame(main, padding=(12, 7), style='Card.TFrame')
        status.pack(fill='x', pady=(9, 5))
        ttk.Label(status, textvariable=self.jaw_readout, style='Headline.TLabel', justify='right',
                  anchor='e', width=19).pack(side='right', padx=(8, 0))
        ttk.Label(status, textvariable=self.status, style='Headline.TLabel', wraplength=625).pack(anchor='w')
        ttk.Label(status, textvariable=self.detail, style='Muted.TLabel', wraplength=625).pack(anchor='w')
        self.actions = ttk.Frame(main)
        self.actions.pack(fill='x', pady=(0, 4))
        footer = ttk.Frame(main)
        footer.pack(side='bottom', fill='x', pady=(8, 0))
        self.calibrate = ttk.Button(footer, text='电流标定', command=lambda: self.initialize(calibration=True))
        self.calibrate.pack(side='left')
        ttk.Label(footer, textvariable=self.progress).pack(side='left', padx=10)
        self.stop = ttk.Button(footer, text='停止', command=self.abort, style='Stop.TButton', state='disabled')
        self.stop.pack(side='right')
        self.hold = ttk.Button(footer, text='暂停', command=self.toggle, state='disabled')
        self.hold.pack(side='right', padx=6)
        self.auto = ttk.Button(footer, text='自动执行', style='Go.TButton', state='disabled',
                               command=lambda: self.command('自动执行'))
        self.auto.pack(side='right')

        self.tabs = ttk.Notebook(main)
        self.tabs.pack(fill='both', expand=True)
        self.basic, self.advanced, monitor = (ttk.Frame(self.tabs, padding=8) for _ in range(3))
        for frame, text in [(self.basic, '操作'), (self.advanced, '高级设置'), (monitor, '实时监测')]:
            self.tabs.add(frame, text=text)
        left = ttk.Frame(self.basic)
        left.pack(side='left', fill='both', expand=True, padx=(0, 8))
        right = ttk.Frame(self.basic)
        right.pack(side='right', fill='both', expand=True)
        position = self.card(left, '螺母位置')
        self.grip_view = tk.Canvas(position, height=158, width=162, bg='#f3f7f4', highlightthickness=0)
        self.grip_view.pack(side='right', padx=(6, 0))
        self.fields['heading'].trace_add('write', self.draw_grip)
        self.draw_grip()
        form = ttk.Frame(position, style='Card.TFrame')
        form.pack(side='left', fill='both', expand=True)
        for key, label in [('x', 'X 前方 mm'), ('y', 'Y 左侧 mm'), ('z', '螺母中心高 mm'), ('opening', '张爪角度 °')]:
            self.row(form, label, self.fields[key], width=9)
        turn = self.card(left, '拧螺母设置', gap=8)
        self.row(turn, '每圈上升 mm', self.fields['pitch'])
        self.row(turn, '旋转圈数 / 高度', self.fields['target'], selector=self.by)
        self.row(turn, '旋转速度 °/s', self.fields['speed'])
        self.row(turn, '旋转方向', self.direction, ('俯视逆时针', '俯视顺时针'))
        ttk.Label(turn, textvariable=self.calc, style='Muted.TLabel').pack(anchor='w', pady=(5, 0))

        motion = self.card(right, '动作控制')
        self.steps = {}
        for n, name in enumerate(STEPS, 1):
            btn = ttk.Button(motion, text=f'0{n}     {name}', state='disabled',
                             command=lambda action=name: self.command(action))
            btn.pack(fill='x', pady=3, ipady=3)
            self.steps[name] = btn
        ttk.Label(motion, text='分步执行时按顺序点亮。自动执行仍需现场确认。',
                  style='Muted.TLabel', wraplength=315).pack(anchor='w', pady=(6, 0))
        readings = self.card(right, '任务反馈', gap=8)
        ttk.Label(readings, textvariable=self.cal_text, style='Muted.TLabel',
                  wraplength=315).pack(anchor='w', pady=3)
        self.brief = tk.StringVar(value='等待实机连接')
        self.height_hint = tk.StringVar()
        ttk.Label(readings, textvariable=self.height_hint, style='Muted.TLabel', foreground='#a14224',
                  wraplength=315).pack(anchor='w')
        ttk.Label(readings, textvariable=self.brief, style='Card.TLabel',
                  wraplength=315).pack(anchor='w', pady=3)
        side = self.card(self.advanced, '设备与摆位', side='left')
        limits = self.card(self.advanced, '线束与电流保护', side='right')
        self.row(side, '串口 · 1 Mbps', self.port)
        self.row(side, '动作速度', self.pace, ('加快', '原速'))
        self.advanced_keys = ('top', 'clearance', 'heading', 'remaining', 'neutral_tick',
                              'cable_min', 'cable_max', 'claw_trip', 'wrist_trip')
        for key in self.advanced_keys:
            self.row(side if key in self.advanced_keys[:4] else limits, self.labels[key], self.fields[key])
        ttk.Label(side, text='俯视时，所夹凸臂沿前后填 0°，沿左右填 90°。\n'
                  '首次试夹无需填写可用螺纹和拧转参数。\n'
                  f'加快档缩短移重心、抬腿及回程用时。高位空载开合每侧最高 {FREE_JAW_SPEED:g}°/s。'
                  '点动和夹持速度不变。换档后需重新标定电流。', style='Muted.TLabel',
                  wraplength=350).pack(anchor='w', pady=10)
        ttk.Label(limits, text='按 J4 编码器方向填写线束角。每次上机核对无扭转零位。\n'
                  '电流上限用于停机保护，接触阈值由试夹实测。', style='Muted.TLabel',
                  wraplength=350).pack(anchor='w', pady=10)
        trim = ttk.Checkbutton(limits, text='轴偏自动补偿（仅杆顶上方）', variable=self.auto_trim)
        trim.pack(anchor='w')
        self.inputs.append(trim)
        ttk.Label(limits, style='Muted.TLabel', wraplength=350,
                  text=f'触发 {TRIM_TRIGGER:g} mm，目标 ≤{TRIM_GOAL:g} mm，保护 {AXIS_LIMIT_MM:g} mm。\n'
                       f'每步 ≤{TRIM_STEP:g} mm，最多 {TRIM_MAX_STEPS} 次，累计 ≤{TRIM_BUDGET:g} mm。'
                  ).pack(anchor='w', pady=5)
        ttk.Label(monitor, textvariable=self.run_text, wraplength=810).pack(anchor='w')
        top = ttk.Frame(monitor)
        top.pack(fill='x', pady=6)
        self.map = tk.Canvas(top, height=158, width=225, bg='#eef6f6', highlightthickness=0)
        self.map.pack(side='left', padx=(0, 6))
        self.chart = tk.Canvas(top, height=158, bg='#f1f5fa', highlightthickness=0)
        self.chart.pack(fill='x', expand=True)
        ttk.Label(monitor, textvariable=self.balance_text, wraplength=810).pack(anchor='w')
        area = ttk.Frame(monitor)
        area.pack(fill='both', expand=True, pady=4)
        cols = ('关节', 'ID', '模式', '力矩', '目标', '实测', '误差', '°/s', 'mA', '报警')
        self.table = ttk.Treeview(area, columns=cols, show='headings', height=7)
        for c, width in zip(cols, (85, 35, 38, 38, 68, 68, 44, 52, 58, 40)):
            self.table.column(c, anchor='center', width=width, minwidth=32)
            self.table.heading(c, text=c)
        sb = ttk.Scrollbar(area, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.table.pack(fill='both', expand=True)
        records = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(records, text='试夹记录')
        self.trial_title = tk.StringVar()
        self.history = ttk.Button(records, text='查看最近试夹日志', command=self.latest_trials)
        self.history.pack(anchor='w')
        ttk.Label(records, textvariable=self.trial_title, style='Section.TLabel', wraplength=800).pack(anchor='w', pady=6)
        cols = ('记录项目', '第一次', '第二次')
        self.trial_table = ttk.Treeview(records, columns=cols, show='headings', height=9)
        for c, width in zip(cols, (285, 180, 180)):
            self.trial_table.column(c, anchor='center', width=width)
            self.trial_table.heading(c, text=c)
        self.trial_table.pack(fill='x')
        ttk.Label(records, text='双侧数据按 ID10 / ID11 排列。电流为绝对值均值，点动末段不一定是首次接触瞬间。\n'
                  '总开度是两半爪的开度之和。模型倾角相对机身计算，未测量机身相对地面的倾斜。\n'
                  '标定任务只试夹和复位。保存标定、撤回并断开后，通过「初始化」进入正式拧转。',
                  style='Muted.TLabel', wraplength=790).pack(anchor='w', pady=10)
        self.show_trials([], '等待试夹')
        self.load()
        for var in [self.by, self.pace, *self.fields.values()]:
            var.trace_add('write', self.calculate)
        self.calculate()
        self.poll()

    @staticmethod
    def card(parent, title, gap=0, side='top'):
        group = ttk.Frame(parent, style='Card.TFrame', padding=(13, 9))
        group.pack(fill='both', expand=True, side=side, pady=(gap, 0), padx=(0, 6 if side == 'left' else 0))
        ttk.Label(group, text=title, style='Section.TLabel').pack(anchor='w', pady=(0, 5))
        return group

    def row(self, form, label, var, options=None, width=14, selector=None):
        line = ttk.Frame(form, style='Card.TFrame')
        line.pack(fill='x', pady=2)
        if selector is not None:
            select = ttk.Combobox(line, textvariable=selector, state='readonly', width=12,
                                  values=('圈数', '上升高度 mm'))
            select.pack(side='left')
            self.inputs.append(select)
        else:
            ttk.Label(line, text=label, style='Card.TLabel').pack(side='left', padx=(0, 6))
        widget = (ttk.Combobox(line, textvariable=var, values=options, state='readonly', width=width)
                  if options else ttk.Entry(line, textvariable=var, width=width, justify='right'))
        widget.pack(side='right')
        self.inputs.append(widget)

    def draw_grip(self, *_):
        """固定俯视摆位参考。只画接触关系，不把照片比例用作实物尺寸。"""
        c = self.grip_view
        c.delete('all')
        c.create_text(81, 12, text='初始摆位 · 前 ↑', fill='#21414f')
        try:
            angle = float(self.fields['heading'].get())
            if not -180 <= angle <= 180:
                raise ValueError
        except ValueError:
            c.create_text(81, 80, text='请填 ±180° 内的角度')
            return
        co, si = math.cos(math.radians(angle)), math.sin(math.radians(angle))

        def xy(x, y):
            return 81+co*x+si*y, 78-si*x+co*y

        cross = [(-12,-34), (12,-34), (12,-12), (34,-12), (34,12), (12,12),
                 (12,34), (-12,34), (-12,12), (-34,12), (-34,-12), (-12,-12)]
        c.create_polygon(*[xy(x, y) for x, y in cross], fill='#40b986', outline='#117653')
        c.create_oval(73, 70, 89, 86, fill='#f3f7f4', outline='#117653')
        # 上侧台阶包住凸臂右肩。另一端只标接触面，不推测背面结构。
        c.create_line(xy(-8,-37), xy(15,-37), xy(15,-15), xy(33,-15),
                      width=5, fill='#ce452b', joinstyle='miter')
        c.create_line(xy(-10,37), xy(10,37), width=5, fill='#263848')
        for sign in (-1, 1):
            c.create_line(xy(0,sign*55), xy(0,sign*41), arrow='last', fill='#153849', width=2)
        c.create_text(81, 145, text=f'夹持轴 {angle:g}° · 示意', fill='#21414f')

    def latest_trials(self):
        """仅供查看。旧版仅在 rejected 事件中保留完整试夹。"""
        if self.controller:
            return
        try:
            for path in sorted(OUTPUT.glob('hardware_*.events.log'), reverse=True):
                trials = []
                with path.open(encoding='utf-8') as stream:
                    for line in stream:
                        if '"trial"' not in line and '"rejected"' not in line:
                            continue
                        event = json.loads(line)
                        if event['kind'] == 'trial':
                            trials.append(event['trial'])
                        elif event['kind'] == 'rejected' and event.get('trials'):
                            trials = event['trials']
                if trials:
                    self.show_trials(trials, f'历史记录 · 仅查看，不用于控制 · {path.name}')
                    return
            self.show_trials([], '未找到试夹记录')
        except (OSError, ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as exc:
            self.show_trials([], f'无法读取试夹记录，{exc}')

    def show_trials(self, trials, title):
        self.trials = trials
        self.trial_title.set(title)
        table = self.trial_table
        table.delete(*table.get_children())

        def currents(samples):
            return ' / '.join(f'{sum(abs(s["ma"][k]) for s in samples)/len(samples):.2f}'
                              for k in (0, 1))

        labels = ('总开度 °', '轮心目标 mm', '轮心回算 mm', '目标位置 tick', '实测位置 tick',
                  '轴偏 mm', '模型倾角 °', '最后点动末 3 帧 |电流| mA', '记录后 12 帧 |电流| mA')
        columns = []
        for t in trials:
            columns.append((f'{t["opening"]:.3f}', f'{t["command_height"]:.1f}', f'{t["height"]:.3f}',
                            ' / '.join(map(str, t['targets'])) if 'targets' in t else '—',
                            ' / '.join(map(str, t.get('position', t['hold'][0]['position']))),
                            f'{t["radial"]:.3f}' if 'radial' in t else '—',
                            f'{t["tilt"]:.3f}' if 'tilt' in t else '—', currents(t['onset']), currents(t['hold'])))
        for index, label in enumerate(labels):
            table.insert('', 'end', values=(label, *(col[index] for col in columns)))

    def load(self):
        self.cal = None
        try:
            data = json.loads(CALIBRATION.read_text(encoding='utf-8'))
            if data.get('signature', {}).get('grip') != CROSS_GRIP or 'wrist_phase' not in data:
                self.cal_text.set('请按十字螺母的台阶位置重新试夹标定。')
                return
            if not data.get('result'):
                self.cal_text.set('上次标定未通过，请重新测量')
                return
            if data['signature'].get('current_method') != CURRENT_METHOD:
                self.cal_text.set('已分开检测接触和保持电流，请重新试夹标定。')
                return
            timing = data['signature'].get('timing')
            if timing not in (None, FAST_TIMING):
                self.cal_text.set('轮爪开合速度曲线或采样周期已变更，请重新标定电流。')
                return
            self.cal_pace = '加快' if timing == FAST_TIMING else '原速'
            self.pace.set(self.cal_pace)
            self.auto_trim.set(data.get('settings', {}).get('auto_trim', True) is True)
            for key, value in data.get('settings', {}).items():
                if key in self.fields and key not in TURN_KEYS:
                    self.fields[key].set(str(value))
            self.show_trials(data['trials'], '上次保存的标定')
            self.show_cal(data['result'])
            self.detail.set('已读取十字螺母标定，请核对工件、线束零位和保护值。')
        except FileNotFoundError:
            self.cal_text.set('尚无实测标定，正式拧转已锁定。')
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.cal_text.set(f'无法读取标定，{exc}')

    def show_cal(self, cal):
        height = float(self.fields['z'].get())+cal['offset']
        limits = ' / '.join(f'{s["threshold"]:.1f}' for s in cal['sides'])
        hold = ' / '.join(f'{s["hold_threshold"]:.1f}' for s in cal['sides'])
        self.cal_text.set(f'ID10 / 11 接触 {limits} mA，保持 {hold} mA\n夹持轮心高度 {height:.1f} mm')
        self.cal = cal
        if self.pace.get() != self.cal_pace:
            self.cal_text.set(f'电流标定适用于「{self.cal_pace}」档。请切回该档或重新标定。')

    def calculate(self, *_):
        self.height_hint.set('')
        try:
            z, top, gap = (float(self.fields[k].get()) for k in ('z','top','clearance'))
            low, height, guided = height_window(z, top, gap, self.radius, self.cal['offset'] if self.cal else None)
            upper = HIGH-gap
            if not low <= height <= upper:
                self.height_hint.set(f'轮心估计 {height:g} mm，需在 {low:g}～{upper:g} mm 内')
            elif guided and not self.cal:
                self.height_hint.set(f'低位试夹 · 轮心先停在 {height:g} mm，再点动至最低 {low:g} mm')
        except (ValueError, OverflowError):
            pass
        if self.cal:
            try:
                self.show_cal(self.cal)
            except ValueError:
                self.cal_text.set('请填写夹持高度')
        try:
            pitch, target = (float(self.fields[k].get()) for k in ('pitch', 'target'))
            turns = target if self.by.get() == '圈数' else target/pitch
            self.calc.set(f'目标 {turns:.4f} 圈   ·   上升 {turns*pitch:.3f} mm')
        except (ValueError, ZeroDivisionError):
            self.calc.set('首次标定可跳过拧转参数' if not self.cal else '填写导程和目标后自动换算')

    def setup(self, calibration):
        values = {}
        for key, label, _ in FIELDS:
            if calibration and key in TURN_KEYS:
                values[key] = 0.
                continue
            try:
                values[key] = (int if key == 'neutral_tick' else float)(self.fields[key].get())
            except ValueError:
                self.tabs.select(self.advanced if key in self.advanced_keys else self.basic)
                raise ValueError(f'请正确填写「{label}」') from None
        target = values.pop('target')
        if not calibration and self.by.get() != '圈数':
            if values['pitch'] <= 0:
                raise ValueError('请填写正导程')
            target /= values['pitch']
        if not calibration and not self.cal:
            raise ValueError('正式拧转前须先标定')
        if not calibration and self.pace.get() != self.cal_pace:
            self.tabs.select(self.advanced)
            raise ValueError(self.cal_text.get())
        cfg = Setup(**values, calibrate=calibration, clockwise=self.direction.get() == '俯视顺时针',
                    turns=target, fast=self.pace.get() == '加快', auto_trim=self.auto_trim.get())
        cfg.validate()
        low, height, _ = height_window(cfg.z, cfg.top, cfg.clearance, self.radius,
                                       None if calibration else self.cal['offset'])
        upper = HIGH-values['clearance']-target*values['pitch']
        if not low <= height <= upper:
            self.tabs.select(self.basic)
            raise ValueError(f'轮心目标 {height:g} mm，预检区间 {low:g}～{upper:g} mm。'
                             '请核对实物安装高度、预留净空和上升行程。')
        return cfg

    def initialize(self, *, home_only=False, calibration=False):
        if self.controller:
            return
        port = self.port.get().strip()
        if not port:
            self.tabs.select(self.advanced)
            messagebox.showerror('串口为空', '请选择机器人实际连接的串口')
            return
        try:
            calibration = not home_only and (calibration or not self.cal)
            cfg = None if home_only else self.setup(calibration)
            controller = Controller(cfg, port)
        except (ValueError, OSError) as exc:
            messagebox.showerror('无法初始化', str(exc))
            return
        action = '恢复零位' if home_only else ('电流标定' if calibration else '初始化')
        prompt = ('四腿将直接回机械零位，四对轮爪闭合并回正。不会先松爪或避障。\n'
                  '请确认已脱离螺杆和工件，线束允许回腕。独立回零不使用拧转任务参数。\n'
                  if home_only else '请确认已核对 J4 无扭转零位和线束范围。\n')
        if cfg:
            if calibration:
                prompt += '本轮只试夹和复位，不拧转。保存标定并撤回、断开后再初始化正式任务。\n'
            if cfg.fast:
                prompt += '长行程采用加快曲线，加减速更快。试抬、点动、夹持和拧转速度不变。\n'
            if cfg.auto_trim:
                prompt += (f'已启用轴偏自动补偿。下降时三腿可能水平移动机身，累计最多 {TRIM_BUDGET:g} mm。'
                           '请确认夹具固定、杆顶上方横移空间充足。\n')
            prompt += (f'动作速度「{self.pace.get()}」档。回零速度不变。\n'
                       f'J4 零位 {cfg.neutral_tick} tick，线束 {cfg.cable_min:g}° 至 {cfg.cable_max:g}°。'
                       f'半爪 / J4 保护 {cfg.claw_trip:g} / {cfg.wrist_trip:g} mA。\n')
        if not messagebox.askokcancel(f'{action} · {port}',
                prompt+'将卸力、配置模式、上力并回零。确认整机可靠承托、供电合规、运动范围无干涉且可紧急断电。'
                '\n回零中停止将触发卸力。到位后 24 台保持力矩。', default='cancel'):
            return
        self.controller = controller
        self.tabs.select(self.basic)
        self.summary.set(f'{port} · 连接中')
        self.progress.set(action)
        self.brief.set('等候 24 台回读')
        self.samples.clear()
        self.jaw_read_time = None
        self.jaw_readout.set('实测总张角  —\n目标总张角  —')
        if calibration:
            self.show_trials([], '本轮标定 · 等待记录接触')
        self.feet = self.predicted = None
        self.map.delete('all')
        self.chart.delete('all')
        self.table.delete(*self.table.get_children())
        self.status.set(f'正在{action} · {port} · 回零误差要求 ≤{ARRIVAL_TICKS} tick')
        self.detail.set('回零期间停止会卸力。')
        self.run_text.set('等候 24 台回读')
        self.balance_text.set('独立回零 · 不执行试抬、试夹或拧转' if home_only else '待预检')
        self.start.config(state='disabled')
        self.history.config(state='disabled')
        self.calibrate.config(state='disabled')
        self.home.config(state='disabled')
        for w in self.inputs:
            w.state(['disabled'])
        self.stop.configure(state='normal')
        self.release.configure(state='normal')
        self.exit_after = False
        controller.last_ui = time.monotonic()
        controller.thread.start()

    def clear_actions(self):
        for btn in [*self.steps.values(), self.auto]:
            btn.config(state='disabled')
        for w in self.actions.winfo_children():
            w.destroy()

    def command(self, cmd):
        if self.controller and not self.paused and not self.controller.abort.is_set() and not self.controller.quit.is_set():
            self.controller.commands.put((self.token, cmd))
            self.clear_actions()

    def toggle(self):
        ctrl = self.controller
        if not ctrl or ctrl.quit.is_set() or ctrl.abort.is_set():
            return
        if self.axis_token is not None:
            if self.axis_token:
                ctrl.commands.put((self.axis_token, '低速继续'))
                self.axis_token = 0
                self.hold.configure(text='复核中', state='disabled')
                self.progress.set('正在重新核对轴偏和停稳状态')
            return
        self.paused = not self.paused
        self.hold.configure(text='继续' if self.paused else '暂停')
        (self.controller.pause.set if self.paused else self.controller.pause.clear)()
        if self.paused:
            self.before_pause = self.progress.get()
            self.progress.set('已暂停，保持最后目标')
        else:
            self.progress.set(self.before_pause)

    def abort(self):
        if self.controller:
            self.controller.abort.set()
            self.clear_actions()
            self.hold.config(state='disabled')
            self.stop.config(state='disabled')

    def disconnect(self, exit_after=False):
        if self.controller and messagebox.askyesno('确认卸力', '24 台卸力后将失去支撑和夹持。已承托机器人及工件？'):
            self.exit_after = exit_after
            self.controller.quit.set()
            self.clear_actions()
            self.status.set('正在卸力，等待回读')
            self.release.configure(state='disabled')

    def close(self):
        if self.controller:
            self.disconnect(True)
        else:
            self.root.destroy()

    def draw(self, e):
        c = self.chart
        c.delete('all')
        width = max(c.winfo_width(), 250)
        scale = max(10., max(abs(v) for pair in self.samples for v in pair))
        if self.predicted:
            scale = max(scale, max(s['threshold'] for s in self.predicted['sides']))
        c.create_text(8, 12, anchor='w', text=f'半爪 |电流|   0～{scale:.0f} mA    最近 160 次回读')
        for k, color in enumerate(('#087978', '#bc5910')):
            x = 10+k*125
            c.create_text(x, 34, fill=color, anchor='w', text=f'ID{10+k}   {abs(self.samples[-1][k]):.1f} mA')
            if self.predicted:
                y = 148-98*self.predicted['sides'][k]['threshold']/scale
                c.create_line(8, y, width-6, y, fill=color, dash=(4, 4))
            pts = [(width-8-j*(width-16)/159, 148-98*abs(p[k])/scale)
                   for j, p in enumerate(reversed(self.samples))]
            if len(pts) > 1:
                c.create_line(*pts, fill=color, width=2)
        if 'body' not in e or self.feet is None:
            return
        c = self.map
        c.delete('all')

        def xy(p):
            return 112-.21*p[1], 80-.21*p[0]
        c.create_polygon(*[xy(self.feet[k]) for k in (0, 3, 2)], fill='#cde6dc', outline='#418477')
        for k, p in enumerate(self.feet):
            c.create_text(*xy(p), text=f'L{k+1}', fill='#21414f')
        x, y = xy(e['body'])
        c.create_oval(x-4, y-4, x+4, y+4, fill='#ce4a21')
        c.create_text(8, 12, anchor='w', text='前 ↑')
        c.create_text(8, 145, anchor='w', text='左 ←')
        self.balance_text.set(f'重心模型 X {e["body"][0]:+.1f} / Y {e["body"][1]:+.1f} mm    '
                              f'三腿裕量 {e["margin"]:.1f} mm    支撑残差 {e["residual"]:.2f} mm')
        self.run_text.set(f'轮心离地 {e["height"]:.1f} mm    总张角 {e["opening"]:.2f}°    '
                          f'轴偏 {e["radial"]:.3f} / {AXIS_LIMIT_MM:g} mm    模型倾角 {e["tilt"]:.2f}°    J4 线束 {e["cable"]:+.1f}°\n'
                          f'累计 {e["turn"]:.2f}° / {e["turn"]/360:.4f} 圈    '
                          f'回算上升 {e["rise"]:.2f} mm    同步误差 {e["sync"]:+.2f} mm\n'
                          f'对中误差 X {e["axis_error"][0]:+.2f} / Y {e["axis_error"][1]:+.2f} mm    '
                          f'补偿目标 X {e["shift"][0]:+.2f} / Y {e["shift"][1]:+.2f} mm    '
                          f'累计 {e["trim_used"]:.2f} mm · {e["trim_steps"]}/{TRIM_MAX_STEPS} 次')

    def event(self, e):
        kind = e['kind']
        if kind in ('axis_wait', 'axis_resume'):
            if self.controller.quit.is_set() or self.controller.abort.is_set():
                return
            self.clear_actions()
            if kind == 'axis_wait':
                ready = e['count'] == AXIS_READY_SAMPLES
                self.axis_token = e['serial'] if ready else 0
                self.status.set('轴偏保护暂停 · 保持当前目标，等待手动继续')
                self.progress.set(f'对轴并停稳 {e["count"]}/{AXIS_READY_SAMPLES}')
                self.hold.configure(text='继续（低速）', state='normal' if ready else 'disabled')
                self.axis_detail(e['radial'])
            else:
                self.axis_token = None
                self.paused = False
                self.status.set(e['stage'])
                self.detail.set('已通过复核，从暂停位置低速继续。轴偏再次超限会重新暂停。')
                self.progress.set(f'本段下降速度 {e["scale"]:.0%}')
                self.hold.configure(text='暂停', state='normal')
        elif kind == 'state':
            if self.axis_token is not None:
                self.axis_token = None
                self.hold.configure(text='暂停', state='disabled')
                if self.detail.get().startswith('当前轴偏'):
                    self.detail.set('已退出轴偏恢复，不能继续此段动作。')
            self.status.set(e['text'])
            self.token = e['serial']
            self.clear_actions()
            if self.controller.quit.is_set():
                return
            phase = e['phase']
            if phase:
                label = '自动' if e['automatic'] else ('标定' if self.controller.cfg.calibrate else '分步')
                self.progress.set(f'{label} · {self.pace.get()} · {phase}/4   {STEPS[phase-1]}')
            for idx, btn in enumerate(self.steps.values(), 1):
                btn.config(style='Go.TButton' if idx == phase else 'TButton')
            for action in (() if self.controller.abort.is_set() else e['actions']):
                if action in self.steps:
                    self.tabs.select(self.basic)
                    self.steps[action].config(state='normal')
                elif action == '自动执行':
                    self.auto.config(state='normal')
                else:
                    ttk.Button(self.actions, text=action, width=0 if len(e['actions']) > 5 else -9,
                               command=lambda a=action: self.command(a)).pack(
                        side='left', padx=2)
            if not e['actions'] and ('已停止' in e['text'] or '四足回中' in e['text']):
                self.progress.set('已停止' if '已停止' in e['text'] else '完成 · 零位保持')
                self.hold.config(state='disabled')
                self.stop.config(state='disabled')
        elif kind == 'homed':
            self.progress.set('零位保持')
            self.clear_actions()
            self.status.set('已恢复零位 · 四腿回零，四对轮爪闭合回正，24 台保持力矩')
            self.detail.set(f'到位复核最大误差 {e["worst"]} tick。结束时先承托整机，再点「卸力并断开」。')
            self.stop.config(state='disabled')
        elif kind == 'initialized':
            self.progress.set('自动预检中')
            self.hold.config(state='normal')
            self.detail.set('公共初始化结束。暂停保持最后目标，停止后不可续跑。')
        elif kind == 'plan':
            self.feet, self.predicted = e['feet'], e['calibration']
            if e['low_mode'] and self.controller.cfg.calibrate:
                self.detail.set(f'低位试夹 · 轮心先停 {e["height"]:g} mm，点动下限 {e["low"]:g} mm。'
                                '爪尖净空需目视确认。')
            else:
                self.detail.set(f'夹持轮心 {e["height"]:.1f} mm    J4 对准 {e["align"]} → 终点 {e["end"]} tick'
                                f'    拧转限速 {e["speed"]:.2f}°/s')
        elif kind == 'trim':
            self.detail.set('高位水平补偿已撤销' if e['restoring'] else
                            f'已补偿 {e["trim_steps"]} 次，累计 {e["trim_used"]:.2f} mm。正在复核轴偏。')
        elif kind == 'trial':
            self.show_trials(self.trials + [e['trial']], f'本轮试夹 · 已记录 {e["number"]} / 2 次，尚未保存标定')
        elif kind == 'calibration':
            self.trial_title.set('本轮标定已保存')
            self.cal_pace = self.pace.get()
            self.show_cal(e['result'])
            self.calculate()
            self.detail.set(e['text'])
        elif kind == 'rejected':
            self.trial_title.set('本轮标定未通过 · ' + e['text'])
            self.cal = None
            self.calculate()
            self.cal_text.set('标定失败，请重新测量')
            self.detail.set(e['text'])
        elif kind in ('notice', 'error'):
            self.detail.set(e['text'])
        elif kind == 'released':
            self.clear_actions()
            self.axis_token = None
            self.controller = None
            self.jaw_read_time = None
            self.jaw_readout.set('实测总张角  —\n目标总张角  —')
            self.paused = False
            self.hold.config(text='暂停', state='disabled')
            self.stop.config(state='disabled')
            self.release.config(state='disabled')
            self.start.config(state='normal')
            self.history.config(state='normal')
            self.calibrate.config(state='normal')
            self.home.config(state='normal')
            self.summary.set('未连接')
            self.progress.set('等待初始化')
            self.brief.set('已断开')
            for btn in self.steps.values():
                btn.config(style='TButton')
            for w in self.inputs:
                w.state(['!disabled'])
            self.status.set('已确认卸力，串口已断开' if e['changed'] else '连接结束，未写入设备')
            self.run_text.set('已断开，下表为最后一次有效回读')
            if e['failed']:
                self.status.set(f'卸力或清理未确认 ID {e["failed"]}')
                messagebox.showerror('未确认卸力', self.status.get()+'，保持外部支撑并检查供电')
            elif self.exit_after:
                self.closed = True
                self.root.destroy()
            self.exit_after = False

    def axis_detail(self, radial):
        hint = ('目视确认螺杆对中、爪尖无干涉、整机平稳后点击「继续（低速）」。'
                if self.axis_token else f'等待轴偏 ≤{AXIS_LIMIT_MM:g} mm、各轴误差 ≤{ARRIVAL_TICKS} tick 且停稳。')
        self.detail.set(f'当前轴偏 {radial:.3f} mm。{hint}')

    def poll(self):
        live = None
        ctrl = self.controller
        try:
            if ctrl:
                ctrl.last_ui = time.monotonic()
                while True:
                    try:
                        e = ctrl.events.get_nowait()
                    except queue.Empty:
                        break
                    if e['kind'] == 'live':
                        live = e
                        currents = {j['id']: j['current_a']*1000 for j in e['joints']}
                        self.samples.append((currents[10], currents[11]))
                    else:
                        self.event(e)
                if live and self.controller:
                    if 'opening' in live:
                        self.jaw_read_time = live['read_time']
                        self.jaw_readout.set(f'实测总张角  {live["opening"]:.2f}°\n'
                                             f'目标总张角  {live["target_opening"]:.2f}°')
                    if self.axis_token is not None and 'radial' in live:
                        self.axis_detail(live['radial'])
                    enabled = sum(j['torque'] == 1 for j in live['joints'])
                    self.summary.set(f'{self.port.get()} · 上力 {enabled}/24')
                    current = self.samples[-1]
                    info = f'半爪电流 {current[0]:.1f} / {current[1]:.1f} mA'
                    if 'height' in live and ctrl.cfg.calibrate:
                        info += f'\n轮心回算 {live["height"]:.1f} mm   估计离地 {live["height"]-self.radius:.1f} mm'
                    elif 'turn' in live:
                        info += f'\n累计 {live["turn"]/360:.3f} 圈   上升 {live["rise"]:.2f} mm'
                    if 'jaw_phase' in live:
                        rate = live['jaw_scale']
                        follow = (f'等待跟随 {live["jaw_ready"]}/{JAW_READY_SAMPLES}' if not rate
                                  else f'开合倍率 {rate:.0%}')
                        info += f'\n开合相位 {live["jaw_phase"]}/{JAW_PHASE_LIMIT} tick · {follow}'
                    self.brief.set(info)
                    if self.controller.home_only:
                        error = max(abs(j['error_tick']) for j in live['joints'])
                        self.run_text.set(f'力矩开启 {enabled}/24    当前最大误差 {error} tick')
                    for j in live['joints']:
                        iid = str(j['id'])
                        vals = (j['leg']+' '+j['joint'], iid, j['mode'], j['torque'], j['host_goal_tick'],
                                j['actual_tick'], j['error_tick'], f'{j["velocity_deg_s"]:.1f}',
                                f'{1000*j["current_a"]:.1f}', j['hardware_error'])
                        if self.table.exists(iid):
                            self.table.item(iid, values=vals)
                        else:
                            self.table.insert('', 'end', iid=iid, values=vals)
                    self.draw(live)
                if self.jaw_read_time is not None and time.monotonic()-self.jaw_read_time > 1.:
                    self.jaw_readout.set('实测总张角  —\n等待回读')
                    self.jaw_read_time = None
        except Exception:
            if self.controller:
                self.controller.abort.set()
            raise
        finally:
            if not getattr(self, 'closed', False) and self.root.winfo_exists():
                self.root.after(80, self.poll)


if __name__ == '__main__':
    window = tk.Tk()
    app = App(window)
    try:
        window.mainloop()
    finally:
        if app.controller:
            app.controller.quit.set()
            app.controller.thread.join()
