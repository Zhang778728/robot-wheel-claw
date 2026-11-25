"""独立推车实机界面。运行仅打开窗口，点击初始化才连接设备。"""
import argparse
from initialize_robot import DEFAULT_PORT
import queue
import time
import tkinter as tk
from tkinter import ttk, messagebox

from cart_motion import (CartController, cart_defaults, validate_config, rod_l1_pose_reference, JOINT_NAMES,
                         CART_POSITION_TOLERANCE_DEG, CART_POSITION_TOLERANCE_TICKS,
                         CART_TCP_TOLERANCE_MM, OPEN_PHASE_TOLERANCE_DEG, ROD_OPEN_PHASE_TOLERANCE_DEG,
                         L2_ENCODER_IDS, ENCODER_MAX_STEP_TICKS)

class CartApp:
    def __init__(self, root, port, baud, prepare_l2=False, prepare_hold=False, adjust_l2=False, legacy_cart=False):
        self.root, self.port, self.baud = root, port, baud
        self.controller = None
        self.closing = False
        self.error = ''
        # Default entry uses the user-specified rod task; the completed old sequence remains opt-in.
        self.config = cart_defaults('photo_cart' if (prepare_l2 or prepare_hold or adjust_l2) else ('legacy' if legacy_cart else 'rod_task'))
        self.config['prepare_l2_teaching'] = prepare_l2 or prepare_hold or adjust_l2
        self.config['release_l2_after_prepare'] = not (prepare_hold or adjust_l2)
        self.config['encoder_adjustment'] = adjust_l2
        self.prepare_hold = prepare_hold or adjust_l2
        self.adjust_l2 = adjust_l2
        rod_mode = self.config.get('cart_profile') == 'rod_task'
        self.encoder_widgets, self.encoder_values, self.encoder_actual, self.encoder_bounds = [], {}, {}, {}
        self.encoder_targets, self.encoder_generation, self.encoder_ready = {}, None, False
        root.title('轮爪机器人 · 双前腿依次接杆 / J4保持【实机】' if rod_mode else '轮爪机器人 · 左前腿完整接入流程【实机】')
        if prepare_l2:
            root.title('L2手动示教准备 · 下蹲/右后移后仅L2卸力【实机】')
        if prepare_hold:
            root.title('抬左前臂前保持 · 两段准备后24台全部上力【实机】')
        if adjust_l2:
            root.title('L2编码器调节 · 抬臂前准备后24台保持【实机】')
        root.geometry('1160x960' if not adjust_l2 else '1160x940')
        frame = ttk.Frame(root, padding=16)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text=('初始化 → 下蹲 → 右后平移 → 24台保持 → 手动调节L2编码器' if adjust_l2 else
                              ('下蹲/右后移 → 左腿抬臂开爪接入 → 左后偏置/L2支撑 → 右腿抬臂开爪接入 → 确认双爪抓稳 → 后腿协调/机身回中 → 保持' if rod_mode else '下蹲 → 右后平移 → L2试抬 → 侧外抬高并开爪 → 把手上方 → 下抓 → 闭爪保持')),
                  font=('', 13)).pack(anchor='w', pady=(0, 12))
        ttk.Label(frame, text=('可靠支撑后初始化；自动完成下蹲、右后移，保持全部力矩。调节目标只在点击应用或±按钮后发送。' if adjust_l2 else '初始化时可靠支撑；到位后放稳，再开始抬腿。当前TCP作为轮爪中心。')).pack(anchor='w')
        if not adjust_l2:
            ttk.Label(frame, text='TCP新轴：零位+X为前进方向、+Y向下、+Z沿轮轴；后轮沿TCP +X对齐推行方向。').pack(anchor='w')
        ttk.Label(frame, text='运行模式：J1～J3为Position（3）；J4和轮爪为Extended Position（4）。初始化时设置并回读。').pack(anchor='w')
        if not adjust_l2:
            ttk.Label(frame, text=f'推车关节允许误差：{CART_POSITION_TOLERANCE_DEG:g}°（≤{CART_POSITION_TOLERANCE_TICKS} tick）；模型TCP到位容差≤{CART_TCP_TOLERANCE_MM:g} mm。').pack(anchor='w')
        if not adjust_l2:
            ttk.Label(frame, text=f'开爪及张开保持时，两侧合计相位允许误差≤{(ROD_OPEN_PHASE_TOLERANCE_DEG if rod_mode else OPEN_PHASE_TOLERANCE_DEG):g}°。').pack(anchor='w')
        if not adjust_l2:
            ttk.Label(frame, text=('左腿参考采集姿势、J3负向弯曲；J1在80%进度提前对准抓点，J2/J3同时抬臂；支撑复位时允许J1协调转动；右腿朝杆内侧抓点；两腿J4保持初始化。' if rod_mode else f'恢复左前腿7阶段流程；倍率默认{self.config["motion_speed_scale"]:g}。闭爪完成保持24台力矩，不抬右前腿。')).pack(anchor='w')
        if not adjust_l2:
            ttk.Label(frame, text=(f'杆：X{self.config["near_handle_x_mm"]:g}、Y{self.config["center_y_mm"]:g}、离地{self.config["handle_axis_height_mm"]:g}、长{self.config["width_mm"]:g}、直径{self.config["handle_diameter_mm"]:g} mm；机身原点离地参考值{self.config["rod_body_origin_height_after_prepare_mm"]:g} mm（非实时测量），杆Z={self.config["handle_axis_height_mm"]-self.config["rod_body_origin_height_after_prepare_mm"]:g} mm。'  if rod_mode else '旧车默认：X=620 mm、轴高295 mm、管径约5 mm；轮爪侧外绕行，参数须与实物一致。')).pack(anchor='w')
        if rod_mode:
            ttk.Label(frame, text=f'实验Z补偿：L2={self.config["rod_z_compensation_mm"]:g} mm，L1={self.config["rod_l1_z_compensation_mm"]:g} mm；各自补偿均需通过逆解，不代表实物高度。').pack(anchor='w')
            pose = rod_l1_pose_reference(self.config)
            if pose is not None:
                self.pose_summary = tk.StringVar()
                self.refresh_pose_summary()
                ttk.Label(frame, textvariable=self.pose_summary, wraplength=1000).pack(anchor='w')
            ttk.Label(frame, text=f'持杆支撑调整、停靠、接入及合爪：TCP位置误差≤{CART_TCP_TOLERANCE_MM:g} mm自动接受，不弹误差确认；阶段继续仍由你确认。').pack(anchor='w')
        fields = ttk.Frame(frame)
        fields.pack(fill='x', pady=12)
        self.values, self.entries = {}, []
        labels = [('grip_half_spacing_mm', '抓点半间距 / mm'),
                  ('capture_axis_distance_mm', '下抓后轮心高于把手 / mm'),
                  ('body_lower_mm', '先下蹲 / mm'), ('body_back_mm', '机身后移 / mm（正值向后）'),
                  ('body_right_mm', '机身右移 / mm（正值向右）'), ('body_speed_mm_s', '机身移动速度 / mm/s'),
                  ('probe_lift_mm', 'L2试抬高度 / mm'), ('motion_speed_scale', '运动倍率 / 0.1～4' if rod_mode else '运动倍率 / 0.1～2'),
                  ('tcp_speed_mm_s', '接近与下抓基准速度 / mm/s'),
                  ('preopen_raise_mm', '张开前轮心额外抬高 / mm')]
        if not (prepare_l2 or prepare_hold or adjust_l2):
            labels = [('near_handle_x_mm', '把手 X / mm'), ('center_y_mm', '小车中心 Y / mm'),
                      ('handle_diameter_mm', '圆管直径 / mm'),
                      ('handle_axis_height_mm', '把手轴线离地高度 / mm')] + labels
        if rod_mode:
            labels = [(key, label) for key, label in labels if key in ('body_lower_mm', 'body_back_mm', 'body_right_mm', 'body_speed_mm_s', 'motion_speed_scale')]
            labels.extend([('rod_z_compensation_mm','L2实验Z补偿 / mm（0～70）'),
                           ('rod_l1_z_compensation_mm','L1实验Z补偿 / mm（0～70）'),
                           ('rod_dual_support_raise_mm','双爪支撑后机身升高 / mm（0～5）')])
            labels.extend([('rod_balance_extra_back_mm','额外后移 / mm'),('rod_balance_extra_right_mm','额外右移 / mm'),('rod_right_clearance_mm','右腿开爪前抬高 / mm'),('rod_capture_speed_scale','接入倍率 / 0.1～2')])
        if adjust_l2:
            labels = []  # Preparation uses the existing fixed defaults; only L2 ticks are editable here.
        for n, (key, label) in enumerate(labels):
            row, col = divmod(n, 2)
            ttk.Label(fields, text=label).grid(row=row, column=col*2, sticky='w', padx=6, pady=5)
            var = tk.StringVar(value=str(self.config[key]))
            self.values[key] = var
            entry = ttk.Entry(fields, textvariable=var, width=13)
            entry.grid(row=row, column=col*2+1, padx=6)
            self.entries.append(entry)
        if rod_mode and self.config.get('rod_l1_pose_measurement'):
            pose_button = ttk.Button(fields,text='修改L1接入姿态测量…',command=self.edit_l1_pose)
            pose_button.grid(row=(len(labels)+1)//2,column=0,columnspan=4,sticky='w',padx=6,pady=4)
            self.entries.append(pose_button)
        if not adjust_l2:
            ttk.Label(frame, text=('L2闭爪离地并连续抬臂，在较高位置转向机身+Z，随上抬逐渐张爪，到接近点时各开60°；之后随抬臂/支撑调整同步补偿轮爪转角，保持开口朝+Z（L2已按初始化开口朝−Z修正零位）；最后连续上抬40 mm并回缩10 mm（接近点提高30 mm，最终高度不变）。左爪抓稳后：三足着地、L2持杆，低速移至左后偏置并保留下蹲，完成后确认。右腿连续离地、转向朝上并张爪，到接近点时各开60°，确认后再上抬30 mm并回缩10 mm接入；双爪抓稳确认后，后轮接地点保持，机身低速回中并小幅升高，双前爪协调持杆，到位保持。' if rod_mode else f'左臂抬高中ID10张开60°，ID11保持；轮心高于扶手100 mm＋额外抬高量（默认{100+self.config["preopen_raise_mm"]:g} mm）→ 下抓到位后ID10闭合。几何接入不等于已夹紧或能够承重。'),
                      wraplength=850).pack(anchor='w')
        ttk.Label(frame, text='人工确认前请检查前爪接触、机身支撑和运动空间；程序没有接触力或稳定性反馈。',
                  wraplength=850).pack(anchor='w', pady=(2, 10))
        ttk.Label(frame, text='运动参数仅能在新会话初始化前修改；结束/Esc会卸力，先承托机身。',
                  wraplength=1000).pack(anchor='w')
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x')
        self.init_button = ttk.Button(buttons, text='1 初始化并预检', command=self.initialize)
        self.init_button.pack(side='left', padx=3)
        self.continue_button = ttk.Button(buttons, text='2 确认稳定 / 继续下一阶段', command=self.advance, state='disabled')
        self.continue_button.pack(side='left', padx=3)
        self.end_button = ttk.Button(buttons, text='结束并卸力', command=self.end, state='disabled')
        self.end_button.pack(side='left', padx=3)
        self.status = tk.StringVar(value='尚未连接。使用已保存的小车配置。')
        ttk.Label(frame, textvariable=self.status, wraplength=850, font=('', 11)).pack(anchor='w', pady=12)
        self.torque = tk.StringVar(value='实测力矩：尚未读取')
        ttk.Label(frame, textvariable=self.torque).pack(anchor='w')
        self.progress = ttk.Progressbar(frame, maximum=100)
        self.progress.pack(fill='x', pady=8)
        if adjust_l2:
            panel = ttk.LabelFrame(frame, text='L2原始编码器目标 / tick（准备完成后开放，输入越限仅拒绝，不卸力）', padding=6)
            panel.pack(fill='x', pady=4)
            for col, title in enumerate(('舵机', '实测tick', '目标tick', '设备坐标范围', '执行', '减小', '增大')):
                ttk.Label(panel, text=title).grid(row=0, column=col, padx=8)
            for row, i in enumerate(L2_ENCODER_IDS, 1):
                label = f'J{i-5}' if i<10 else ('左轮爪' if i==10 else '右轮爪')
                ttk.Label(panel, text=f'{label} / ID{i}').grid(row=row, column=0, sticky='w')
                self.encoder_actual[i] = tk.StringVar(value='—')
                self.encoder_values[i] = tk.StringVar(value='')
                self.encoder_bounds[i] = tk.StringVar(value='等待回读')
                ttk.Label(panel, textvariable=self.encoder_actual[i]).grid(row=row, column=1)
                entry = ttk.Entry(panel, textvariable=self.encoder_values[i], width=12, state='disabled')
                entry.grid(row=row, column=2, padx=8, pady=2)
                self.encoder_widgets.append(entry)
                ttk.Label(panel, textvariable=self.encoder_bounds[i]).grid(row=row, column=3, padx=8)
                for col, title, action in ((4, '应用', lambda servo=i: self.apply_encoder([servo])),
                                           (5, '−', lambda servo=i: self.nudge_encoder(servo, -1)),
                                           (6, '+', lambda servo=i: self.nudge_encoder(servo, 1))):
                    button = ttk.Button(panel, text=title, width=6, command=action, state='disabled')
                    button.grid(row=row, column=col, padx=3)
                    self.encoder_widgets.append(button)
            self.encoder_step = tk.StringVar(value='10')
            ttk.Label(panel, text='±步长 / tick').grid(row=7, column=0)
            step = ttk.Entry(panel, textvariable=self.encoder_step, width=8, state='disabled')
            step.grid(row=7, column=1)
            self.encoder_widgets.append(step)
            apply_all = ttk.Button(panel, text='应用六项目标', command=lambda: self.apply_encoder(L2_ENCODER_IDS), state='disabled')
            apply_all.grid(row=7, column=2, columnspan=2, pady=4)
            self.encoder_widgets.append(apply_all)
            ttk.Label(panel, text=f'每次每轴最多{ENCODER_MAX_STEP_TICKS} tick；模式4保留负数/多圈值。轮爪合计开度保留0～60°限制。').grid(row=8, column=0, columnspan=7, sticky='w')
        self.joint_status = tk.StringVar(value='关节诊断：等待实测回读；误差=目标−实测，tick为编码器刻度')
        ttk.Label(frame, textvariable=self.joint_status).pack(anchor='w')
        joint_frame = ttk.Frame(frame)
        joint_frame.pack(fill='x', pady=4)
        columns = ('name', 'id', 'mode', 'goal', 'actual', 'error', 'degrees', 'velocity', 'current', 'pwm', 'voltage')
        self.joints = ttk.Treeview(joint_frame, columns=columns, show='headings', height=3 if adjust_l2 else 5)
        headings = ('腿/关节', 'ID', '模式', '目标tick', '实测tick', '误差tick', '误差°', '速度°/s', '电流A', 'PWM%', '电压V')
        for col, title in zip(columns, headings):
            self.joints.heading(col, text=title)
            self.joints.column(col, width=110 if col == 'name' else 75, anchor='center')
        scroll = ttk.Scrollbar(joint_frame, orient='vertical', command=self.joints.yview)
        self.joints.configure(yscrollcommand=scroll.set)
        self.joints.pack(side='left', fill='x', expand=True)
        scroll.pack(side='right', fill='y')
        self.joints.tag_configure('large_error', foreground='#b00020')
        for i, (leg, side, joint) in JOINT_NAMES.items():
            self.joints.insert('', 'end', iid=str(i), values=(f'{side}{leg}/{joint}', i, *(['—']*9)))
        self.detail = tk.Text(frame, height=3 if adjust_l2 else 6, state='disabled', wrap='word')
        self.detail.pack(fill='both', expand=True)
        ttk.Label(frame, text='日志：matlab_sim/output/cart_push/；结束后先确认卸力结果，再关闭。').pack(anchor='w', pady=(8, 0))
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<Escape>', lambda _: self.end())
        root.after(50, self.poll)

    def append(self, text):
        self.detail.configure(state='normal')
        self.detail.insert('end', text+'\n')
        self.detail.see('end')
        self.detail.configure(state='disabled')

    def set_encoder_enabled(self, enabled):
        self.encoder_ready = bool(enabled)
        for widget in self.encoder_widgets:
            widget.configure(state='normal' if enabled else 'disabled')

    def apply_encoder(self, ids):
        if not self.encoder_ready or not self.controller or self.controller.stop.is_set():
            return
        try:
            values = {i: int(self.encoder_values[i].get().strip()) for i in ids}
        except ValueError:
            self.status.set('编码器目标必须为整数tick；未发送，保持原目标，不卸力。')
            return
        self.set_encoder_enabled(False)
        self.controller.commands.put(dict(kind='encoder', targets=values, generation=self.encoder_generation))

    def nudge_encoder(self, servo, direction):
        if not self.encoder_ready:
            return
        try:
            step = int(self.encoder_step.get())
            if not 1 <= step <= ENCODER_MAX_STEP_TICKS:
                raise ValueError
        except ValueError:
            self.status.set(f'步长须为1～{ENCODER_MAX_STEP_TICKS}整数tick；保持原目标，不卸力。')
            return
        self.encoder_values[servo].set(str(self.encoder_targets[servo]+direction*step))
        self.apply_encoder([servo])

    def update_joints(self, joints, timestamp):
        if not joints:
            return
        def number(value, places=2):
            return '—' if value is None else f'{value:.{places}f}'
        for j in joints:
            if j['id'] in self.encoder_actual:
                self.encoder_actual[j['id']].set(str(j['actual_tick']))
            values = (f'{j["side"]}{j["leg"]}/{j["joint"]}', j['id'], j['mode'],
                      j['host_goal_tick'], j['actual_tick'], f'{j["error_tick"]:+d}',
                      number(j['error_deg']), number(j['velocity_deg_s']),
                      number(j['current_a'], 3), number(j['pwm_percent']), number(j['voltage_v'], 1))
            self.joints.item(str(j['id']), values=values,
                             tags=('large_error',) if abs(j['error_tick']) > CART_POSITION_TOLERANCE_TICKS else ())
        self.joint_status.set(f'最近回读时间 {timestamp:.2f}s（单调时钟）；误差=目标−实测；向下滚动查看后腿，超过{CART_POSITION_TOLERANCE_TICKS} tick标红')

    def refresh_pose_summary(self):
        pose = rod_l1_pose_reference(self.config)
        if pose is None:
            self.pose_summary.set('L1姿态参考未启用。')
            return
        measured = self.config['rod_l1_pose_measurement']
        self.pose_summary.set(f'L1姿态参考：前{measured["front_connection_height_mm"]:g} / 后{measured["rear_connection_height_mm"]:g} mm，'
                              f'前倾{pose["pitch_deg"]:.2f}°，原点高度暂按{pose["origin_height_mm"]:g} mm；非实时测量。')

    def set_l1_pose_measurement(self, values):
        if self.controller and self.controller.thread and self.controller.thread.is_alive():
            raise ValueError('任务运行或保持期间不能改姿态参考；请结束当前会话后修改。')
        measured = dict(self.config['rod_l1_pose_measurement'])
        for key in ('front_connection_height_mm','rear_connection_height_mm','connection_span_mm'):
            measured[key] = float(values[key])
        candidate = dict(self.config,rod_l1_pose_measurement=measured)
        rod_l1_pose_reference(candidate)
        # Updating a measurement does not bypass the independent reach/IK checks.
        self.config = candidate
        self.refresh_pose_summary()

    def edit_l1_pose(self):
        if self.controller and self.controller.thread and self.controller.thread.is_alive():
            return
        dialog = tk.Toplevel(self.root)
        dialog.title('L1抬臂/接入阶段的姿态测量')
        dialog.transient(self.root)
        panel = ttk.Frame(dialog,padding=16)
        panel.pack(fill='both',expand=True)
        ttk.Label(panel,text='填写L1抬臂/接入时的参考测量，不是初始化高度。\n程序不会自动检测托架或机身姿态；不要为了通过预检填写虚拟高度。',
                  wraplength=540).grid(row=0,column=0,columnspan=2,sticky='w',pady=(0,10))
        values = {}
        labels = (('front_connection_height_mm','前腿J1连接机身处离地 / mm'),
                  ('rear_connection_height_mm','后腿J1连接机身处离地 / mm'),
                  ('connection_span_mm','上述两个测量处前后距离 / mm'))
        for row,(key,label) in enumerate(labels,1):
            ttk.Label(panel,text=label).grid(row=row,column=0,sticky='w',pady=5)
            values[key] = tk.StringVar(value=str(self.config['rod_l1_pose_measurement'][key]))
            ttk.Entry(panel,textvariable=values[key],width=14).grid(row=row,column=1,padx=10)
        ttk.Label(panel,text='高度中点暂作机身原点高度参考；测量处间距不替代J1轴心距。\n仅应用到当前窗口的新会话；初始化时仍会检查是否可达。',
                  wraplength=540).grid(row=4,column=0,columnspan=2,sticky='w',pady=10)
        def apply():
            try:
                self.set_l1_pose_measurement({key:var.get() for key,var in values.items()})
            except (ValueError,TypeError) as exc:
                messagebox.showerror('测量参数错误',str(exc),parent=dialog)
                return
            dialog.destroy()
        buttons = ttk.Frame(panel)
        buttons.grid(row=5,column=0,columnspan=2,sticky='e')
        ttk.Button(buttons,text='应用测量值',command=apply).pack(side='left',padx=5)
        ttk.Button(buttons,text='取消',command=dialog.destroy).pack(side='left')
        dialog.grab_set()

    def initialize(self):
        try:
            c = dict(self.config)
            c.update({key: float(var.get()) for key, var in self.values.items()})
            # 参数基本合法性在连接设备前检查，完整IK在初始化后用设备限位预检。
            validate_config(c)
            self.controller = CartController(c, self.port, self.baud)
        except Exception as exc:
            messagebox.showerror('参数错误', str(exc))
            return
        self.error = ''
        self.set_encoder_enabled(False)
        self.encoder_generation = None
        self.joint_status.set('新会话初始化中：表内已有数值是上一会话记录，尚未获得新回读')
        for entry in self.entries:
            entry.configure(state='disabled')
        self.init_button.configure(state='disabled')
        self.end_button.configure(state='normal')
        self.controller.start()

    def advance(self):
        self.continue_button.configure(state='disabled')
        self.controller.commands.put('continue')

    def end(self):
        self.set_encoder_enabled(False)
        if self.controller:
            self.controller.stop.set()
            self.continue_button.configure(state='disabled')
            self.status.set('正在结束并确认卸力……')

    def close(self):
        if self.controller and self.controller.thread and self.controller.thread.is_alive():
            self.closing = True
            self.end()
        else:
            self.root.destroy()

    def poll(self):
        if self.controller:
            self.controller.last_ui = time.monotonic()
            while True:
                try:
                    e = self.controller.events.get_nowait()
                except queue.Empty:
                    break
                kind = e['kind']
                if kind == 'state':
                    if e['state'] != 'done':
                        self.set_encoder_enabled(False)
                    self.status.set(e['text'])
                    self.append(e['text'])
                    self.continue_button.configure(text='2 确认稳定 / 继续下一阶段',
                                                   state='normal' if e['state'] == 'waiting' else 'disabled')
                    if self.prepare_hold and e['state'] == 'waiting' and not self.closing and not self.controller.stop.is_set():
                        self.advance()
                elif kind == 'notice':
                    self.status.set(e['text'])
                    self.append(e['text'])
                elif kind == 'encoder_ready':
                    self.encoder_generation = e['generation']
                    self.encoder_targets = e['targets']
                    for i in L2_ENCODER_IDS:
                        self.encoder_values[i].set(str(e['targets'][i]))
                        self.encoder_actual[i].set(str(e['actual'][i]))
                        self.encoder_bounds[i].set(f"{e['bounds'][i][0]} ～ {e['bounds'][i][1]}")
                    self.set_encoder_enabled(not self.controller.stop.is_set() and not self.closing)
                elif kind == 'encoder_rejected':
                    self.status.set(e['text'])
                    self.append(e['text'])
                    self.set_encoder_enabled(e['ready'] and not self.controller.stop.is_set() and not self.closing)
                elif kind == 'plan':
                    if e.get('l1_plan_blocked_reason'):
                        self.append('L2流程保留；L1及后续暂不可执行：'+e['l1_plan_blocked_reason'])
                    for n, stage in enumerate(e['stages'], 1):
                        self.append(f'{n}. {stage["name"]}：计划{stage["seconds"]:.1f}s'
                                    +('；完成后人工确认' if stage['gate'] else ''))
                    self.append('限位取自实机寄存器；预检不包含机械碰撞与支撑稳定性判定。')
                elif kind == 'telemetry':
                    self.torque.set(f'实测力矩：{e["enabled"]}/24 开启')
                    self.progress['value'] = e['progress']*100
                    self.update_joints(e.get('joints'), e['monotonic_s'])
                elif kind == 'joint_snapshot':
                    self.update_joints(e['joints'], e['monotonic_s'])
                    self.append(e['reason']+'：'+e['text'])
                elif kind == 'joint_summary':
                    self.append(f'关节诊断结束，共{e["samples"]}轮回读；各关节峰值与最低电压已写入events.log。')
                elif kind == 'error':
                    self.set_encoder_enabled(False)
                    self.joint_status.set('任务异常：表内为最近完整回读，不能视为当前状态；详见日志时间戳')
                    self.error = e['text']
                    self.status.set('中止：'+self.error)
                    self.append(self.error)
                elif kind == 'released':
                    self.set_encoder_enabled(False)
                    self.joint_status.set('任务已结束：表内保留结束前最后回读，不代表卸力后的实时位置')
                    if e['failed']:
                        text = f'卸力/清理未确认ID：{e["failed"]}'
                    elif e['changed']:
                        text = '全部24舵机已回读确认卸力'
                        self.torque.set('实测力矩：0/24 开启（已确认卸力）')
                    else:
                        text = '未写入设备，原有力矩状态未改变'
                    self.status.set((self.error+'；' if self.error else '')+text)
                    self.append(text)
                    self.continue_button.configure(state='disabled')
                    self.end_button.configure(state='disabled')
                    self.init_button.configure(state='normal')
                    for entry in self.entries:
                        entry.configure(state='normal')
                    if self.closing:
                        self.root.destroy()
                        return
        self.root.after(50, self.poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=DEFAULT_PORT)
    parser.add_argument('--baud', type=int, default=1000000)
    parser.add_argument('--prepare-l2', action='store_true', help='仅执行原下蹲及右后移，完成后L2卸力、其余18台保持')
    parser.add_argument('--prepare-hold', action='store_true', help='自动执行原下蹲及右后移后，24台全部上力保持；需可靠支撑')
    parser.add_argument('--legacy-cart', action='store_true', help='使用11月11日旧车左前腿流程')
    parser.add_argument('--adjust-l2', action='store_true', help='两段准备后24台保持，开放L2六台编码器调节')
    parser.add_argument('--initialize', action='store_true', help='窗口打开后开始初始化，后续阶段保留人工确认')
    args = parser.parse_args()
    root = tk.Tk()
    if sum((args.prepare_l2, args.prepare_hold, args.adjust_l2, args.legacy_cart))>1:
        parser.error('准备、编码器调节与旧车模式不能同时使用')
    app = CartApp(root, args.port, args.baud, args.prepare_l2, args.prepare_hold, args.adjust_l2, args.legacy_cart)
    if args.initialize:
        root.after(300, app.initialize)
    root.mainloop()


if __name__ == '__main__':
    main()
