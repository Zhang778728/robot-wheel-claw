"""独立推车实机界面。运行仅打开窗口，点击初始化才连接设备。"""
import argparse
from initialize_robot import DEFAULT_PORT
import queue
import time
import tkinter as tk
from tkinter import ttk, messagebox

from cart_motion import (CartController, push_defaults, validate_config, JOINT_NAMES,
                         PUSH_STEP_MM, PUSH_SPEED_SCALE,
                         CART_POSITION_TOLERANCE_DEG, CART_POSITION_TOLERANCE_TICKS,
                         CART_TCP_TOLERANCE_MM, ROD_OPEN_PHASE_TOLERANCE_DEG)

class CartApp:
    """推车的人机界面：读输入、展示回读、发送阶段确认；不在GUI线程直接驱动舵机。

    轨迹计算和执行在cart_motion.CartController中。调整参数时优先修改下方
    labels对应的配置键或cart_geometry.json默认值，不要改表格显示的实测值。
    """
    link_button = None  # 独立步态窗口只共用阶段确认和监测。

    def __init__(self, root, port, baud, staged=False):
        self.root, self.port, self.baud = root, port, baud
        self.state = 'idle'
        self.controller = None
        self.closing = False
        self.error = ''
        # 唯一配置对应当前L2顶部套杆。这里只打开窗口，点击初始化才连接设备。
        self.config = push_defaults(staged)
        root.title('轮爪机器人 · '+('分段承重' if staged else '双爪抓杆')+'与后轮推车【实机】')
        root.geometry('1160x960')
        controls=ttk.Frame(root,padding=10)
        controls.pack(side='top',fill='x')
        # 参数及交互面板较多，小屏幕使用滚动容器，避免控制按钮落在窗口外。
        canvas=tk.Canvas(root,highlightthickness=0)
        page_scroll=ttk.Scrollbar(root,orient='vertical',command=canvas.yview)
        canvas.configure(yscrollcommand=page_scroll.set)
        page_scroll.pack(side='right',fill='y')
        canvas.pack(side='left',fill='both',expand=True)
        frame = ttk.Frame(canvas,padding=16)
        page=canvas.create_window((0,0),window=frame,anchor='nw')
        frame.bind('<Configure>',lambda _:canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>',lambda e:canvas.itemconfigure(page,width=e.width))
        heading=('分段承重 · L2抓杆 → 四腿协调 → L1两次试抬 → 内收接杆 → 调姿 → 后轮推车'
                 if staged else 'L2抓杆 → 后腿准备 → L1内收接杆 → 双前腿直立承重 → 后轮推车')
        ttk.Label(frame,text=heading,font=('',13)).pack(anchor='w',pady=(0,12))
        ttk.Label(frame,text='L1、L2各自搭杆时J2从约−182°转至−180°，对应连杆2沿机身+Z。推行时两侧J2均保持−180°。').pack(anchor='w')
        ttk.Label(frame,text='初始化时可靠支撑；当前TCP为轮爪中心。机身+X前、+Y左、+Z上。').pack(anchor='w')
        ttk.Label(frame,text='运行模式：J1～J3为Position（3）；J4和轮爪为Extended Position（4），配置后回读确认。').pack(anchor='w')
        ttk.Label(frame,text=f'关节误差≤{CART_POSITION_TOLERANCE_DEG:g}°（{CART_POSITION_TOLERANCE_TICKS} tick）；模型TCP容差≤{CART_TCP_TOLERANCE_MM:g} mm；仍检查接入几何。').pack(anchor='w')
        ttk.Label(frame,text=f'两半爪合计相位误差≤{ROD_OPEN_PHASE_TOLERANCE_DEG:g}°；开口相对设定方向偏差≤{self.config["rod_top_direction_tolerance_deg"]:g}°。').pack(anchor='w')
        if staged:
            ttk.Label(frame,text='全程外部防倾支撑。L2合爪后暂停。L1先接地，后轮名义落点固定，试抬后停两次，前倾勿继续。').pack(anchor='w')
            ttk.Label(frame,text='分段模式跳过旧电机读数复现。').pack(anchor='w')
        else:
            ttk.Label(frame,text='L2合爪后先左移20 mm、J4反转5°；后腿准备时，L2保持抓点、L1同步内收。').pack(anchor='w')
        ttk.Label(frame,text='L1优先内收。默认−30°方案不可行时可能向右大幅外摆至J1 +25°，须有外部防倾支撑并留足右侧净空。').pack(anchor='w')
        ttk.Label(frame,text='靠杆后J1保持镜像角，J2和J3配合搭杆。前伸限幅使用模型估算高度。').pack(anchor='w')
        if not staged:
            ttk.Label(frame,text='L3 J1朝−Y、L4 J1朝+Y，J2/J3/J4回初始化；L1抬起后后腿保持该目标。').pack(anchor='w')
        ttk.Label(frame,text=f'杆沿机身Y、中心Y={self.config["center_y_mm"]:g}、长{self.config["width_mm"]:g}、直径{self.config["handle_diameter_mm"]:g} mm；杆X及高度以下方输入为准。').pack(anchor='w')
        ttk.Label(frame,text='Z补偿是实验假设；新受力方向尚未标定。机身前倾时，机身−Z不等于世界竖直向下。').pack(anchor='w')
        ttk.Label(frame,text='两侧张爪后和合爪前分别暂停。核对杆已入爪、无干涉后再继续。J2目标与两端限位均须留出48 tick。').pack(anchor='w')
        if self.config.get('rod_opening_mode') == 'measured_ticks':
            ticks = self.config['rod_opening_measured_ticks']
            ttk.Label(frame,text=f'实测张开姿态：ID10={ticks["10"]}、ID11={ticks["11"]} tick（按初始化圈数匹配等效目标）；下摆时保持，45°及各开60°设置不生效。').pack(anchor='w')
        fields=ttk.Frame(frame)
        fields.pack(fill='x',pady=12)
        self.values,self.entries={},[]
        # 左项是实际配置键，右项是显示标签。GUI改动仅用于本次会话；
        # 永久默认值修改cart_geometry.json。A/B/C/D点的含义见README。
        labels=[('near_handle_x_mm','初始杆X（实物须一致）/ mm'),
                ('handle_axis_height_mm','实测杆轴离地 / mm'),
                ('rod_body_origin_height_after_prepare_mm','准备后原点离地 / mm'),
                ('rod_top_grip_y_offset_mm','L2抓点相对杆中心Y / mm'),
                ('l1_inward_during_l2_lift_deg','L2抬起时L1朝+X收拢 / °'),
                ('body_lower_mm','先下蹲 / mm'),('body_back_mm','机身后移 / mm'),
                ('body_right_mm','机身右移 / mm'),('body_speed_mm_s','机身移动速度 / mm/s'),
                ('pre_l1_speed_scale','L1接杆前额外倍率 / 1～9'),
                ('motion_speed_scale','运动倍率 / 0.1～4'),('rod_z_compensation_mm','L2实验Z补偿 / mm（0～70）'),
                ('rod_balance_extra_back_mm','额外后移 / mm'),('rod_balance_extra_right_mm','额外右移 / mm'),
                ('rod_capture_speed_scale','下降倍率 / 0.1～2'),
                ('rod_opening_forward_tilt_deg','开口朝下向+X偏角 / °')]
        if self.config.get('rod_opening_mode') == 'measured_ticks':
            labels = [(key,label) for key,label in labels if key != 'rod_opening_forward_tilt_deg']
        labels.extend([('l1_lift_retract_mm','L1起步后收 / mm'),
                       ('l1_lift_inward_mm','L1起步向左靠近 / mm'),
                       ('l1_lift_gather_height_mm','L1收臂时离地抬高 / mm'),
                       ('l1_vertical_until_height_mm','L1高位靠杆参考离地 / mm'),
                       ('l1_lift_max_forward_mm','L1低位前伸上限 / mm'),
                       ('l1_fold_j1_deg','L1抬高首选J1角 / °'),
                       ('l1_body_left_mm','L1抬臂前机身左移 / mm'),
                       ('l2_support_j4_deg','L2 J4反转幅度 / °')])
        if staged:
            labels=[('support_back_mm','承重时机身后移 / mm'),
                    ('support_rise_mm','承重时机身抬高 / mm'),
                    ('trial_lift_mm','L1首次试抬 / mm（再到10）'),
                    ('support_pitch_deg','合爪后机头上调 / °（0关闭）')]+[
                        pair for pair in labels if pair[0]!='pre_l1_speed_scale']
        for n,(key,label) in enumerate(labels):
            row,col=divmod(n,3)
            ttk.Label(fields,text=label).grid(row=row,column=col*2,sticky='w',padx=6,pady=5)
            var=tk.StringVar(value=str(self.config[key]))
            self.values[key]=var
            entry=ttk.Entry(fields,textvariable=var,width=13)
            entry.grid(row=row,column=col*2+1,padx=6)
            self.entries.append(entry)
        drive=ttk.Frame(controls)
        drive.pack(fill='x')
        ttk.Label(drive,text='每次推车距离 / mm').pack(side='left')
        self.values['push_distance_mm']=tk.StringVar(value=str(self.config['push_distance_mm']))
        entry=ttk.Entry(drive,textvariable=self.values['push_distance_mm'],width=7)
        entry.pack(side='left',padx=6)
        self.entries.append(entry)
        ttk.Label(drive,text=f'初始化前填写 1～{PUSH_STEP_MM}，填 0 仅抓杆。推行速度 {PUSH_SPEED_SCALE:g} 倍，每点一次推一段。').pack(side='left')
        ttk.Label(controls,text='无接触力、倾角和打滑反馈。运行中单次丢包先保持目标，重读停稳后须人工确认。结束、Esc、关窗或严重故障会尝试卸力，须提前承托机身。',wraplength=1000).pack(anchor='w',pady=(2,10))
        self.build_cart_buttons(controls)
        self.build_monitor(frame, controls, 'cart_push')

    def build_cart_buttons(self, controls):
        buttons = ttk.Frame(controls)
        buttons.pack(fill='x')
        self.init_button = ttk.Button(buttons, text='1 初始化并预检', command=self.initialize)
        self.init_button.pack(side='left', padx=3)
        self.continue_button = ttk.Button(buttons, text='2 确认稳定 / 继续下一阶段', command=self.advance, state='disabled')
        self.continue_button.pack(side='left', padx=3)
        self.align_button=ttk.Button(buttons,text='3 后轮对正',state='disabled',
                                     command=lambda:self.drive_command('align'))
        self.push_button=ttk.Button(buttons,text='4 推车前进',state='disabled',
                                    command=lambda:self.drive_command('push'))
        self.pause_button=ttk.Button(buttons,text='暂停并保持',state='disabled',
                                     command=lambda:self.drive_command('pause'))
        for button in (self.align_button,self.push_button,self.pause_button):
            button.pack(side='left',padx=3)
        self.end_button = ttk.Button(buttons, text='结束并卸力', command=self.end, state='disabled')
        self.end_button.pack(side='left', padx=3)
        self.build_link_button(buttons)

    def build_link_button(self, buttons):
        self.link_token = None
        self.link_button = ttk.Button(buttons, text='确认通信恢复', command=self.confirm_link, state='disabled')
        self.link_button.pack(side='left', padx=(28, 3))

    def build_monitor(self, frame, controls, log_folder):
        """共用实机回读、界面心跳和结束卸力，任务按钮由各入口创建。"""
        self.status = tk.StringVar(value='尚未连接。使用已保存的小车配置。')
        ttk.Label(controls, textvariable=self.status, wraplength=850, font=('', 11)).pack(anchor='w', pady=12)
        self.torque = tk.StringVar(value='实测力矩：尚未读取')
        ttk.Label(frame, textvariable=self.torque).pack(anchor='w')
        self.progress = ttk.Progressbar(frame, maximum=100)
        self.progress.pack(fill='x', pady=8)
        self.joint_status = tk.StringVar(value='关节诊断：等待实测回读；误差=目标−实测，tick为编码器刻度')
        ttk.Label(frame, textvariable=self.joint_status).pack(anchor='w')
        joint_frame = ttk.Frame(frame)
        joint_frame.pack(fill='x', pady=4)
        columns = ('name', 'id', 'mode', 'goal', 'actual', 'error', 'degrees', 'velocity', 'current', 'pwm', 'voltage')
        self.joints = ttk.Treeview(joint_frame, columns=columns, show='headings', height=5)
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
        self.detail = tk.Text(frame, height=6, state='disabled', wrap='word')
        self.detail.pack(fill='both', expand=True)
        ttk.Label(frame, text=f'日志保存在 matlab_sim/output/{log_folder}/，结束后先确认卸力结果，再关闭。').pack(anchor='w', pady=(8, 0))
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.bind('<Escape>', lambda _: self.end())
        self.root.after(50, self.poll)

    def append(self, text):
        self.detail.configure(state='normal')
        self.detail.insert('end', text+'\n')
        self.detail.see('end')
        self.detail.configure(state='disabled')


    def update_joints(self, joints, timestamp):
        if not joints:
            return
        def number(value, places=2):
            return '—' if value is None else f'{value:.{places}f}'
        for j in joints:
            values = (f'{j["side"]}{j["leg"]}/{j["joint"]}', j['id'], j['mode'],
                      j['host_goal_tick'], j['actual_tick'], f'{j["error_tick"]:+d}',
                      number(j['error_deg']), number(j['velocity_deg_s']),
                      number(j['current_a'], 3), number(j['pwm_percent']), number(j['voltage_v'], 1))
            self.joints.item(str(j['id']), values=values,
                             tags=('large_error',) if abs(j['error_tick']) > CART_POSITION_TOLERANCE_TICKS else ())
        self.joint_status.set(f'最近回读时间 {timestamp:.2f}s（单调时钟）；误差=目标−实测；向下滚动查看后腿，超过{CART_POSITION_TOLERANCE_TICKS} tick标红')


    def initialize(self):
        try:
            c = dict(self.config)
            c.update({key: float(var.get()) for key, var in self.values.items()})
            c['l1_grasp_enabled'] = True
            c['auto_l2_sequence'] = True
            # 参数基本合法性在连接设备前检查，完整IK在初始化后用设备限位预检。
            validate_config(c)
            self.controller = CartController(c, self.port, self.baud)
        except Exception as exc:
            messagebox.showerror('参数错误', str(exc))
            return
        self.error = ''
        distance=c['push_distance_mm']
        self.push_button.configure(text=f'4 推车前进 {distance:g} mm' if distance else '推车已关闭')
        self.joint_status.set('新会话初始化中：表内已有数值是上一会话记录，尚未获得新回读')
        for entry in self.entries:
            entry.configure(state='disabled')
        self.init_button.configure(state='disabled')
        self.end_button.configure(state='normal')
        self.controller.start()

    def drive_command(self, command):
        self.drive_controls('pending')
        self.controller.commands.put(command)

    def confirm_link(self):
        if self.state == 'link_ready' and self.link_token is not None and not self.controller.stop.is_set():
            self.drive_command(('confirm_link', self.link_token))

    def drive_controls(self, state):
        if self.link_button is None:
            return
        if state != 'link_ready':
            self.link_token = None
            self.link_button.configure(state='disabled', text='确认通信恢复')
        self.update_drive_buttons(state)

    def update_drive_buttons(self, state):
        for button,enabled in ((self.align_button,'align_ready'),(self.push_button,'push_ready'),
                               (self.pause_button,'moving')):
            button.configure(state='normal' if state==enabled else 'disabled')

    def state_controls(self, event):
        self.state = event['state']
        self.stage_kind = event.get('stage_kind')
        self.stage_leg = event.get('stage_leg')
        self.paused = self.state == 'paused'
        if self.state == 'link_retry':
            self.torque.set('通信中断，力矩状态待重新回读')
            self.joint_status.set('表内为丢包前最后一次完整回读，当前状态待核对')
        if self.state == 'link_ready' and not self.controller.stop.is_set():
            self.link_token = event['token']
            label = '确认稳定，继续本段' if event['moving'] else '确认通信，返回等待'
            self.link_button.configure(text=label, state='normal')
        self.update_actions()

    def update_actions(self):
        self.continue_button.configure(text='确认稳定 / 恢复本段' if self.paused else '2 确认稳定 / 继续下一阶段',
                                       state='normal' if self.state in ('waiting','paused') else 'disabled')
        self.drive_controls(self.state)

    def advance(self):
        self.continue_button.configure(state='disabled')
        self.controller.commands.put('resume' if getattr(self,'paused',False) else 'continue')

    def end(self):
        if self.controller:
            self.controller.stop.set()
            self.drive_controls('stopping')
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
                    self.status.set(e['text'])
                    self.append(e['text'])
                    self.state_controls(e)
                elif kind == 'notice':
                    self.status.set(e['text'])
                    self.append(e['text'])
                elif kind == 'plan':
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
                    self.drive_controls('error')
                    self.continue_button.configure(state='disabled')
                    self.joint_status.set('任务异常：表内为最近完整回读，不能视为当前状态；详见日志时间戳')
                    self.error = e['text']
                    self.status.set('中止：'+self.error)
                    self.append(self.error)
                elif kind == 'released':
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
                    self.drive_controls('released')
                    self.init_button.configure(state='normal')
                    for entry in self.entries:
                        entry.configure(state='normal')
                    if self.closing:
                        self.root.destroy()
                        return
        self.root.after(50, self.poll)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',default=DEFAULT_PORT)
    parser.add_argument('--baud',type=int,default=1000000)
    parser.add_argument('--staged',action='store_true',help='分段承重，L1分步试抬，双爪抓稳后可手动推车')
    parser.add_argument('--initialize',action='store_true',help='打开后初始化；点击开始后L2自动接杆，随后进入L1')
    args=parser.parse_args()
    root=tk.Tk()
    app=CartApp(root,args.port,args.baud,staged=args.staged)
    if args.initialize:
        root.after(300,app.initialize)
    root.mainloop()


if __name__ == '__main__':
    main()
