"""L2塑料十字螺母实机窗口：公共初始化、接触检测、逆时针一圈与4.5 mm升程。"""
import argparse
from dataclasses import fields as config_fields
import math
import queue
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import initialize_robot as init
from cart_motion import Kinematics, JOINT_NAMES
from path_motion import settings
from nut_motion import NutController, NutConfig, thread_rise
from nut_safety import current_a, spec
from pathlib import Path


class NutApp:
    def __init__(self, root, port, baud):
        self.root, self.port, self.baud = root, port, baud
        self.controller = None
        self.closing = False
        self.pending = None
        self.error = ''
        root.title('L2拧塑料十字螺母 · 实机 · 分段旋松与三腿升程')
        root.geometry('1120x920')
        canvas = tk.Canvas(root, highlightthickness=0)
        scrollbar = ttk.Scrollbar(root, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        frame = ttk.Frame(canvas, padding=12)
        window = canvas.create_window((0, 0), window=frame, anchor='nw')
        frame.bind('<Configure>', lambda _: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(window, width=e.width))
        texts = [
            '实机流程：初始化 → 限位预检 → 空载准备/升程检查 → 放入工件 → 双侧接触/稳定性验证 → 人工确认分段旋转',
            '工件顶部23 mm、底部13 mm；夹持中心默认18 mm。XYZ以地面上机身原点投影为原点，+X前、+Y左、+Z上。',
            'J1～J3模式3，J4/轮爪模式4；初始化完成后24台保持力矩。12°/s为本次中等速度设定，首尾缓速。',
            '夹点低于轮心的距离不是工件厚度。必须实测；若夹点在轴线侧方，先调到同轴，程序不补偿径向偏心。',
            '电流+停滞只检测阻力，不证明夹牢/承重。没有视觉或倾角反馈：工件跟转、轴向窜动、滑移及倾斜须观察并按Esc停止。',
            '已填偏低试夹初值：两爪接触0.08 A、各自中止0.20 A，J4中止0.30 A；仅软件阈值，未标定夹力，不是硬件限流。',
            '初始化配置及结束/故障会卸力，请保持外部可靠承托。先退出其他占用串口的程序。',
            '普通暂停保留健康支撑监测；等待/暂停最多120秒，超时仍走原卸力保护。模式5仅独立验证接口，正式任务仍为模式3/4。',
        ]
        for n, text in enumerate(texts):
            ttk.Label(frame, text=text, wraplength=1050,
                      font=('', 11 if n == 0 else 10)).pack(anchor='w', pady=3)
        fields = ttk.Frame(frame)
        fields.pack(fill='x', pady=8)
        model = Kinematics()
        nominal_height = -model.fk(0, [0, 0, 0, 0])[2]+settings().radius
        defaults = {f.name: f.default for f in config_fields(NutConfig)}
        definitions = [
            ('body_height_mm', '初始化原点离地/mm（填实测）', f'{nominal_height:.3f}'),
            ('grip_drop_mm', '夹持中心低于轮心/mm（必填）', ''),
            ('grip_height_mm', '翼侧面夹持中心离地/mm', '18'),
            ('swept_down_mm', '轮心以下最低包络/mm', str(settings().radius)),
            ('speed_deg_s', '腕速上限/°每秒（初始化前设）', '12'),
            ('opening_deg', '两爪合计张开角/°', '80'),
            ('opening_rotation_deg', '开口整体转角/°', '0'),
            ('contact_left_a', 'ID10接触电流/A（试夹初值）', str(defaults['contact_left_a'])),
            ('contact_right_a', 'ID11接触电流/A（试夹初值）', str(defaults['contact_right_a'])),
            ('max_left_a', 'ID10中止电流/A（试夹初值）', str(defaults['max_left_a'])),
            ('max_right_a', 'ID11中止电流/A（试夹初值）', str(defaults['max_right_a'])),
            ('max_wrist_a', 'J4中止电流/A（试夹初值）', str(defaults['max_wrist_a'])),
            ('sync_tolerance_mm', '支撑模型同步容差/mm', '0.6'),
            ('lead_mm', '实测导程/mm每圈', '4.5'),
            ('angle_deg', '单段角度/°：5/10/30/90/180/360', '360'),
            ('total_angle_deg', '本次总角度上限/°（≤360）', '360'),
            ('remaining_engagement_mm', '实测剩余有效啮合长度/mm', ''),
            ('engagement_reserve_mm', '保留啮合余量/mm', '1'),
        ]
        self.values, self.entries = {}, {}
        self.field_labels = {key: label for key, label, _ in definitions}
        for n, (key, label, value) in enumerate(definitions):
            row, col = divmod(n, 3)
            ttk.Label(fields, text=label).grid(row=row*2, column=col, sticky='w', padx=8, pady=2)
            var = tk.StringVar(value=value)
            self.values[key] = var
            entry = ttk.Entry(fields, textvariable=var, width=30)
            entry.grid(row=row*2+1, column=col, sticky='w', padx=8, pady=3)
            self.entries[key] = entry
        self.measured = tk.BooleanVar(value=False)
        ttk.Checkbutton(frame, text='已核对实测原点高度、夹持偏移及全圈最低包络，并了解电流是待验证的试夹初值',
                        variable=self.measured).pack(anchor='w', pady=5)
        self.lead_confirmed=tk.BooleanVar(value=False)
        self.direction_confirmed=tk.BooleanVar(value=False)
        self.trial=tk.BooleanVar(value=True)
        self.trial_confirmed=tk.BooleanVar(value=False)
        for label,var in (('已实测导程并核对剩余啮合长度',self.lead_confirmed),
                          ('已独立确认负向编码器为旋松方向，线路和机构允许本次转角',self.direction_confirmed),
                          ('受限低电流试验（取消勾选则必须加载已验证标定）',self.trial),
                          ('人工确认受限试验：夹力未标定，不允许自动持续加紧',self.trial_confirmed)):
            ttk.Checkbutton(frame,text=label,variable=var).pack(anchor='w')
        calibration_bar=ttk.Frame(frame)
        calibration_bar.pack(fill='x',pady=4)
        self.calibration_path=tk.StringVar(value='')
        ttk.Entry(calibration_bar,textvariable=self.calibration_path,width=72).pack(side='left')
        self.load_calibration_button=ttk.Button(calibration_bar,text='选择标定JSON',command=self.choose_calibration)
        self.load_calibration_button.pack(side='left')
        self.calibration_button=ttk.Button(calibration_bar,text='独立标定文件工具',command=self.calibration_tools)
        self.calibration_button.pack(side='left')
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x', pady=6)
        self.init_button = ttk.Button(buttons, text='1 公共初始化', command=self.initialize)
        self.init_button.pack(side='left', padx=4)
        self.plan_button = ttk.Button(buttons, text='2 预检并显示摆位', state='disabled', command=self.plan)
        self.plan_button.pack(side='left', padx=4)
        self.continue_button = ttk.Button(buttons, text='3 确认当前阶段并继续', state='disabled', command=self.advance)
        self.continue_button.pack(side='left', padx=4)
        self.stop_button = ttk.Button(buttons, text='结束并卸力 / Esc', state='disabled', command=self.end)
        self.stop_button.pack(side='left', padx=4)
        self.pause_button=ttk.Button(buttons,text='普通暂停',state='disabled',command=self.pause)
        self.pause_button.pack(side='left',padx=4)
        self.resume_button=ttk.Button(buttons,text='恢复暂停',state='disabled',command=self.resume)
        self.resume_button.pack(side='left',padx=4)
        self.status = tk.StringVar(value=f'尚未连接 {port}；打开窗口不会自动运动。')
        self.geometry = tk.StringVar(value='摆位XY等待本次实机限位预检；优先尝试J1=0°、J2=−30°、J3=30°。')
        self.torque = tk.StringVar(value='力矩状态：尚未回读')
        self.calibration_status=tk.StringVar(value='标定：待测；实际限流未验证；目标夹持力不可用')
        self.sync_status=tk.StringVar(value='腕角/模型升程：尚无反馈')
        self.external_status=tk.StringVar(value='IMU、螺母角度/高度、机身位移、测力：不可用（未接入传感器）')
        for var in (self.status, self.geometry, self.torque,self.calibration_status,self.sync_status,self.external_status):
            ttk.Label(frame, textvariable=var, wraplength=1040).pack(anchor='w', pady=5)
        columns = ('name', 'mode', 'torque', 'position', 'goal', 'error', 'current', 'velocity', 'temperature', 'voltage')
        self.table = ttk.Treeview(frame, columns=columns, show='headings', height=7)
        for col, title in zip(columns, ('腿/关节', '模式', '力矩', '回读tick', '目标tick', '误差tick', '电流A', '速度°/s', '温度°C', '电压V')):
            self.table.heading(col, text=title)
            self.table.column(col, width=100, anchor='center')
        self.table.pack(fill='x', pady=5)
        for i in init.ALL_IDS:
            leg, _, joint = JOINT_NAMES[i]
            self.table.insert('', 'end', iid=str(i), values=(f'{leg}/{joint}/ID{i}', *['—']*9))
        self.details = tk.Text(frame, height=8, state='disabled', wrap='word')
        self.details.pack(fill='both', expand=True)
        ttk.Label(frame, text='日志：matlab_sim/output/nut_turn/；保留原始24台回读、目标、接触判据和阶段记录。').pack(anchor='w')
        root.bind('<Escape>', lambda _: self.end())
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(50, self.poll)

    def append(self, text):
        self.details.configure(state='normal')
        self.details.insert('end', text+'\n')
        self.details.see('end')
        self.details.configure(state='disabled')

    def initialize(self):
        try:
            if self.controller and self.controller.thread and self.controller.thread.is_alive():
                raise ValueError('上一控制/日志线程尚未退出')
            speed = float(self.values['speed_deg_s'].get())
            if not math.isfinite(speed) or not 1 <= speed <= 18:
                raise ValueError('腕速须在1～18°/s内')
            for child in self.root.winfo_children():
                if isinstance(child, tk.Toplevel):
                    child.destroy()
            self.controller = NutController(self.port, self.baud, speed)
            self.error = ''
            self.init_button.configure(state='disabled')
            self.stop_button.configure(state='normal')
            self.entries['speed_deg_s'].configure(state='disabled')
            self.calibration_button.configure(state='disabled')
            self.load_calibration_button.configure(state='disabled')
            self.controller.start()
        except Exception as exc:
            messagebox.showerror('初始化未启动', str(exc))

    def numeric_values(self):
        """按界面字段名报告缺项/无效值，不替实测参数填默认数字。"""
        texts = {key: var.get().strip() for key, var in self.values.items()}
        missing = [self.field_labels[key] for key, value in texts.items() if not value]
        if missing:
            raise ValueError('请填写以下参数：\n'+'\n'.join(missing))
        values = {}
        for key, value in texts.items():
            try:
                number = float(value)
            except ValueError:
                raise ValueError(f'“{self.field_labels[key]}”请输入数字，单位已标在字段名中') from None
            if not math.isfinite(number):
                raise ValueError(f'“{self.field_labels[key]}”必须是有限数值')
            values[key] = number
        return values

    def plan(self):
        try:
            if not self.measured.get():
                raise ValueError('请先核对实测尺寸及试夹设置，再勾选确认')
            config = NutConfig(**self.numeric_values(),
                lead_confirmed=self.lead_confirmed.get(),direction_confirmed=self.direction_confirmed.get(),
                trial_mode=self.trial.get(),trial_confirmed=self.trial_confirmed.get(),
                calibration_path=self.calibration_path.get())
            config.validate_execution()
            self.controller.commands.put(('plan', config))
            self.plan_button.configure(state='disabled')
        except Exception as exc:
            messagebox.showerror('参数尚不完整', str(exc))

    def advance(self):
        if self.pending == 'continue':
            self.controller.commands.put(('continue', None))
            self.pending = None
            self.continue_button.configure(state='disabled')

    def pause(self):
        if self.controller:
            self.controller.request_pause()
            self.pause_button.configure(state='disabled')

    def resume(self):
        if self.controller:
            self.controller.pause.clear()
            self.resume_button.configure(state='disabled')

    def choose_calibration(self):
        path=filedialog.askopenfilename(title='选择审核后的标定JSON',filetypes=[('JSON','*.json')])
        if path:
            self.calibration_path.set(path)

    def calibration_tools(self):
        if self.controller and self.controller.thread and self.controller.thread.is_alive():
            return
        from nut_calibration import create_template,analyze,OUTPUT
        win=tk.Toplevel(self.root)
        win.title('独立电流标定 · 文件工具 · 不连接硬件')
        ttk.Label(win,text='创建待测模板或分析已有采集CSV。真实单段采集使用CalibrationSession接口，\n'
                  '需独立确认运动范围、承托和带载限流；本窗口不初始化或拧螺母。').pack(padx=12,pady=12)
        def create():
            try:
                directory=OUTPUT/f'pending_{time.time_ns()}'
                create_template(directory)
                messagebox.showinfo('已创建待测模板',str(directory),parent=win)
            except Exception as exc:
                messagebox.showerror('模板错误',str(exc),parent=win)
        def process():
            path=filedialog.askopenfilename(parent=win,filetypes=[('CSV','*.csv')])
            if path:
                try:
                    result=analyze(path)
                    messagebox.showinfo('分析完成',str(result),parent=win)
                except Exception as exc:
                    messagebox.showerror('分析错误',str(exc),parent=win)
        ttk.Button(win,text='创建新待测目录',command=create).pack(pady=5)
        ttk.Button(win,text='分析原始CSV',command=process).pack(pady=5)

    def end(self):
        if self.controller:
            self.controller.stop.set()
            self.pending = None
            self.continue_button.configure(state='disabled')
            self.plan_button.configure(state='disabled')
            self.pause_button.configure(state='disabled')
            self.resume_button.configure(state='disabled')
            self.status.set('停止推进，正在卸力并确认……')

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
                if 'text' in e:
                    self.status.set(e['text'])
                    self.append(e['text'])
                if kind == 'waiting':
                    self.pending = e['command']
                    self.plan_button.configure(state='normal' if self.pending == 'plan' else 'disabled')
                    self.continue_button.configure(state='normal' if self.pending == 'continue' else 'disabled')
                elif kind == 'initialized':
                    self.pause_button.configure(state='normal')
                elif kind == 'paused':
                    self.resume_button.configure(state='normal')
                    self.continue_button.configure(state='disabled')
                elif kind == 'resumed':
                    self.pause_button.configure(state='normal')
                    self.continue_button.configure(state='normal' if self.pending=='continue' else 'disabled')
                elif kind == 'plan':
                    self.geometry.set(e['text']+'；原点投影及夹具标记需固定，机身不做水平平移。')
                    for entry in self.entries.values():
                        entry.configure(state='disabled')
                    self.calibration_status.set(f'标定状态：{e["calibration_status"]}；量化路径误差峰值{e["quantization_peak_mm"]:.4f} mm；实际限流仍需独立验证')
                    if e['micro_rise_below_model_error']:
                        self.append('本段理论升程小于模型量化误差，不能用编码器结果验收真实微小升程。')
                elif kind == 'error':
                    self.error = e['text']
                    self.torque.set('反馈失效/异常，表内仅保留最近完整读数')
                elif kind == 'telemetry':
                    self.torque.set(f'本轮实测力矩：{sum(r["torque"] == 1 for r in e["rows"].values())}/24')
                    for i, row in e['rows'].items():
                        leg, _, joint = JOINT_NAMES[i]
                        self.table.item(str(i), values=(f'{leg}/{joint}/ID{i}', row['mode'], row['torque'],
                            row['position'], e['targets'][i], e['targets'][i]-row['position'],
                            f'{current_a(row["model"],row["current_raw"]):+.3f}',
                            f'{row["velocity"]*spec(row["model"]).velocity_unit_deg_s:+.2f}',
                            row['temperature_c'],f'{row["input_voltage_raw"]*.1:.1f}'))
                    sync=e.get('sync',{})
                    if sync:
                        self.sync_status.set(f'腕目标/回读 {sync["wrist_target_angle_deg"]:.2f}/{sync["wrist_actual_angle_deg"]:.2f}°；'
                            f'三腿模型升程 {sync["support_estimated_rise_mm"]} mm；同步误差{sync["e_sync_mm"]:.3f} mm；'
                            f'TCP模型位置 {sync["tcp_estimated_position_mm"]} mm；状态 {e["safety_state"]}')
                    if e.get('contact'):
                        self.calibration_status.set('接触有效阈值/状态：'+str(e['contact'])+'；保持区间/目标：'+str(e.get('hold_bands',{}))+'；夹持力未自动推算')
                    external=e.get('external',{})
                    self.external_status.set('外部传感器：'+(str(external) if external.get('valid') else '不可用/过期；不能以模型值替代'))
                elif kind == 'released':
                    text = (f'卸力/清理未确认ID：{e["failed"]}' if e['failed'] else
                            '24台已回读确认卸力' if e['mutated'] else '未写入设备，连接已清理')
                    self.status.set((self.error+'；' if self.error else '')+text)
                    self.append(text)
                    self.torque.set(text+'；表内为停止前最后回读')
                    self.init_button.configure(state='disabled')
                    for button in (self.plan_button, self.continue_button, self.stop_button,self.pause_button,self.resume_button):
                        button.configure(state='disabled')
                    for entry in self.entries.values():
                        entry.configure(state='normal')
                elif kind == 'finished':
                    self.append('控制及日志分析收尾完成。')
                    self.init_button.configure(state='normal')
                    self.calibration_button.configure(state='normal')
                    self.load_calibration_button.configure(state='normal')
            if self.closing and self.controller.thread and not self.controller.thread.is_alive():
                self.root.destroy()
                return
        self.root.after(50, self.poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=init.DEFAULT_PORT)
    parser.add_argument('--baud', type=int, default=1000000)
    args = parser.parse_args()
    root = tk.Tk()
    NutApp(root, args.port, args.baud)
    root.mainloop()


if __name__ == '__main__':
    main()
