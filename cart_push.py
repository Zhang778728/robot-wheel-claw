"""独立推车实机界面。运行仅打开窗口，点击初始化才连接设备。"""
import argparse
from initialize_robot import DEFAULT_PORT
import queue
import time
import tkinter as tk
from tkinter import ttk, messagebox

from cart_motion import (CartController, cart_defaults, validate_config, JOINT_NAMES,
                         CART_POSITION_TOLERANCE_DEG, CART_POSITION_TOLERANCE_TICKS,
                         CART_TCP_TOLERANCE_MM, ROD_OPEN_PHASE_TOLERANCE_DEG)

class CartApp:
    """推车的人机界面：读输入、展示回读、发送阶段确认；不在GUI线程直接驱动舵机。

    轨迹计算和执行在cart_motion.CartController中。调整参数时优先修改下方
    labels对应的配置键或cart_geometry.json默认值，不要改表格显示的实测值。
    """
    def __init__(self, root, port, baud):
        self.root, self.port, self.baud = root, port, baud
        self.controller = None
        self.closing = False
        self.error = ''
        # 唯一配置对应当前L2顶部套杆。这里只打开窗口，点击初始化才连接设备。
        self.config = cart_defaults()
        root.title('轮爪机器人 · L2抓杆 → L1接杆 / 不推行【实机】')
        root.geometry('1160x960')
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
        ttk.Label(frame,text='一次开始 → 准备及L2自动抓杆 → 先左移/转腕 → L1抬臂/机身前移 → L1接杆 → 双爪保持',font=('',13)).pack(anchor='w',pady=(0,12))
        ttk.Label(frame,text='初始化时可靠支撑；当前TCP为轮爪中心。机身+X前、+Y左、+Z上。').pack(anchor='w')
        ttk.Label(frame,text='运行模式：J1～J3为Position（3）；J4和轮爪为Extended Position（4），配置后回读确认。').pack(anchor='w')
        ttk.Label(frame,text=f'关节误差≤{CART_POSITION_TOLERANCE_DEG:g}°（{CART_POSITION_TOLERANCE_TICKS} tick）；模型TCP容差≤{CART_TCP_TOLERANCE_MM:g} mm；仍检查接入几何。').pack(anchor='w')
        ttk.Label(frame,text=f'两半爪合计相位误差≤{ROD_OPEN_PHASE_TOLERANCE_DEG:g}°；开口相对设定方向偏差≤{self.config["rod_top_direction_tolerance_deg"]:g}°。').pack(anchor='w')
        ttk.Label(frame,text='L2合爪后先左移20 mm，再将J4反转5°，L1抬起时累计前移10 mm。').pack(anchor='w')
        ttk.Label(frame,text='L1先内收上抬，允许提前外绕；低位限制前伸。到高点直接张爪、J3搭杆，不另走两段平移。').pack(anchor='w')
        ttk.Label(frame,text='55 cm为模型估算高度，非实时测高；缩短水平伸出不等于侧移很小，请核对外侧运动空间。').pack(anchor='w')
        ttk.Label(frame,text='L1收臂抬高时，后腿先朝机身±Y岔开，再将J3伸至0°；J2配合接地、L2配合机身升高。').pack(anchor='w')
        ttk.Label(frame,text=f'杆沿机身Y、中心Y={self.config["center_y_mm"]:g}、长{self.config["width_mm"]:g}、直径{self.config["handle_diameter_mm"]:g} mm；杆X及高度以下方输入为准。').pack(anchor='w')
        ttk.Label(frame,text='Z补偿是实验假设；新受力方向尚未标定。机身前倾时，机身−Z不等于世界竖直向下。').pack(anchor='w')
        ttk.Label(frame,text=f'接入模式：{self.config.get("rod_capture_mode","linear")}；J3主导时自动计算预抓点，J1保持，J2限幅配合；杆X必须按实物填写。').pack(anchor='w')
        ttk.Label(frame,text=f'L2追加J3补偿{self.config.get("rod_capture_j3_extra_deg",0):g}°；L1张开后仅转J3共{self.config["l1_capture_j3_deg"]:g}°，其余关节保持，再确认入杆并合爪。').pack(anchor='w')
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
                ('rod_top_clearance_mm','旧直线模式顶部高度 / mm'),
                ('rod_top_retreat_mm','高位靠机身退距 / mm'),
                ('rod_top_side_offset_mm','L2侧向绕行偏移 / mm'),
                ('rod_top_capture_offset_mm','套杆后轮心高于杆 / mm'),
                ('rod_top_grip_y_offset_mm','抓点相对杆中心Y / mm'),
                ('l1_inward_during_l2_lift_deg','L2抬起时L1朝+X收拢 / °'),
                ('body_lower_mm','先下蹲 / mm'),('body_back_mm','机身后移 / mm'),
                ('body_right_mm','机身右移 / mm'),('body_speed_mm_s','机身移动速度 / mm/s'),
                ('pre_l1_speed_scale','L1接杆前额外倍率 / 1～9'),
                ('motion_speed_scale','运动倍率 / 0.1～4'),('rod_z_compensation_mm','L2实验Z补偿 / mm（0～70）'),
                ('rod_balance_extra_back_mm','额外后移 / mm'),('rod_balance_extra_right_mm','额外右移 / mm'),
                ('rod_capture_speed_scale','下降倍率 / 0.1～2'),
                ('rod_capture_j2_max_deg','J3接入时J2最大配合角 / °'),
                ('rod_capture_j3_extra_deg','L2 J3下摆追加补偿 / °'),
                ('rod_opening_forward_tilt_deg','开口朝下向+X偏角 / °')]
        if self.config.get('rod_opening_mode') == 'measured_ticks':
            labels = [(key,label) for key,label in labels if key != 'rod_opening_forward_tilt_deg']
        labels.extend([('l1_grip_y_offset_mm','L1抓点相对杆中心Y / mm'),
                       ('l1_extra_z_mm','L1额外高度补偿 / mm'),
                       ('l1_lift_retract_mm','L1起步后收 / mm'),
                       ('l1_lift_inward_mm','L1起步向左靠近 / mm'),
                       ('l1_lift_gather_height_mm','L1收臂时离地抬高 / mm'),
                       ('l1_vertical_until_height_mm','L1前伸限幅至估算离地 / mm'),
                       ('l1_lift_max_forward_mm','L1低位前伸上限 / mm'),
                       ('l1_capture_j3_deg','L1张开后J3搭杆总角度 / °'),
                       ('l1_body_left_mm','L1抬臂前机身左移 / mm'),
                       ('l1_body_forward_mm','L1抬臂时机身前移 / mm'),('l2_support_j4_deg','L2 J4反转幅度 / °')])
        for n,(key,label) in enumerate(labels):
            row,col=divmod(n,3)
            ttk.Label(fields,text=label).grid(row=row,column=col*2,sticky='w',padx=6,pady=5)
            var=tk.StringVar(value=str(self.config[key]))
            self.values[key]=var
            entry=ttk.Entry(fields,textvariable=var,width=13)
            entry.grid(row=row,column=col*2+1,padx=6)
            self.entries.append(entry)
        ttk.Label(frame,text='L2准备、绕行、转爪、下降及合爪自动衔接。原前段倍率3改为9；实际速度仍受设备能力及跟随误差约束。',wraplength=1000).pack(anchor='w')
        ttk.Label(frame,text='先左移、转腕，再随L1抬起前移，L2和后腿协调；额外Z只用于抬腿绕行。程序不测接触力、质心或滑动。参数初始化前修改。结束/Esc会卸力，先承托机身。',wraplength=1000).pack(anchor='w',pady=(2,10))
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
        ttk.Label(frame, text='日志：matlab_sim/output/cart_push/；结束后先确认卸力结果，再关闭。').pack(anchor='w', pady=(8, 0))
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<Escape>', lambda _: self.end())
        root.after(50, self.poll)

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
                    self.status.set(e['text'])
                    self.append(e['text'])
                    self.continue_button.configure(text='2 确认稳定 / 继续下一阶段',
                                                   state='normal' if e['state'] == 'waiting' else 'disabled')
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
    parser.add_argument('--initialize',action='store_true',help='打开后初始化；点击开始后L2自动接杆，随后进入L1')
    args=parser.parse_args()
    root=tk.Tk()
    app=CartApp(root,args.port,args.baud)
    if args.initialize:
        root.after(300,app.initialize)
    root.mainloop()


if __name__ == '__main__':
    main()
