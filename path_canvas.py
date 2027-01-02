"""二维画笔实机任务入口：python path_canvas.py。

直接进入实机界面；点击初始化后，由控制模块调用公共初始化函数。
"""
from dataclasses import replace
import math
import argparse
import queue
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from path_motion import (Controller, DEFAULT_SMOOTHING_MM, make_plan, settings,
                         PATH_POSITION_TOLERANCE_DEG, VELOCITY_UNIT)
from initialize_robot import DEFAULT_PORT, LEGS, WHEEL_PAIRS, POSITION_TOLERANCE


DRAWING_TO_REAL = 10.0  # 图纸毫米 -> 实机毫米；内部规划始终使用实机毫米。


class DrawingSurface:
    """只处理画布和鼠标交互。预览、提交和实机连接由所属任务管理。"""
    marker_label = '基座实机'

    def setup_drawing(self, root):
        self.position = np.zeros(2)
        self.center = np.zeros(2)
        self.base_scale = root.winfo_fpixels('1m') / DRAWING_TO_REAL
        self.scale = self.base_scale  # 像素/实机毫米，100%按系统DPI显示图纸尺寸。
        self.raw, self.trace = [], []
        self.plan = None
        self.drawing = False
        self.pan_origin = None
        self.canvas.bind('<Configure>', lambda _: self.draw())
        self.canvas.bind('<ButtonPress-1>', self.pen_down)
        self.canvas.bind('<B1-Motion>', self.pen_move)
        self.canvas.bind('<ButtonRelease-1>', self.pen_up)
        self.canvas.bind('<ButtonPress-3>', self.pan_down)
        self.canvas.bind('<B3-Motion>', self.pan_move)
        self.canvas.bind('<MouseWheel>', self.zoom)

    def to_screen(self, points):
        p = np.atleast_2d(points)
        origin = np.array([self.canvas.winfo_width()/2, self.canvas.winfo_height()/2])
        return (p-self.center)*[self.scale, -self.scale]+origin

    def to_world(self, x, y):
        origin = np.array([self.canvas.winfo_width()/2, self.canvas.winfo_height()/2])
        return (np.array([x, y])-origin)/[self.scale, -self.scale]+self.center

    def polyline(self, points, **style):
        if len(points) > 1:
            pts = np.asarray(points)
            # Rendering decimation only; the control plan retains all points.
            pts = pts[np.unique(np.r_[np.arange(0, len(pts), max(1, len(pts)//4000)), len(pts)-1])]
            self.canvas.create_line(*self.to_screen(pts).ravel().tolist(), **style)

    def draw(self):
        c = self.canvas
        c.delete('all')
        w, h = c.winfo_width(), c.winfo_height()
        lo = self.to_world(0, h)
        hi = self.to_world(w, 0)
        step = 10**np.ceil(np.log10(50/self.scale))
        for x in np.arange(np.floor(lo[0]/step)*step, hi[0]+step, step):
            px = self.to_screen([x, 0])[0, 0]
            c.create_line(px, 0, px, h, fill='#dce2eb')
            c.create_text(px+3, h-12, text=f'{x/(10*DRAWING_TO_REAL):g}', anchor='sw', fill='#64748b')
        for y in np.arange(np.floor(lo[1]/step)*step, hi[1]+step, step):
            py = self.to_screen([0, y])[0, 1]
            c.create_line(0, py, w, py, fill='#dce2eb')
            c.create_text(5, py-2, text=f'{y/(10*DRAWING_TO_REAL):g}', anchor='sw', fill='#64748b')
        ox, oy = self.to_screen([0, 0])[0]
        c.create_line(0, oy, w-15, oy, fill='#7c8b9c', width=2, arrow='last')
        c.create_line(ox, h, ox, 15, fill='#7c8b9c', width=2, arrow='last')
        c.create_text(w-65, 18, text='图纸 X / cm →', fill='#334155')
        c.create_text(60, 18, text='↑ 图纸 Y / cm', fill='#334155')
        ruler = 10 * DRAWING_TO_REAL * self.scale
        c.create_line(20, 45, 20+ruler, 45, fill='#334155', width=2)
        for x in (20, 20+ruler):
            c.create_line(x, 40, x, 50, fill='#334155', width=2)
        c.create_text(20, 58, anchor='nw', fill='#334155',
                      text=f'图纸1 cm = 实机10 cm | 视图{self.scale/self.base_scale:.0%}')
        self.polyline(self.raw, fill='#9ca3af', width=2)
        if self.plan is not None:
            self.polyline(self.plan.points, fill='#2563eb', width=3)
        self.polyline(self.trace, fill='#16a34a', width=3)
        px, py = self.to_screen(self.position)[0]
        c.create_oval(px-7, py-7, px+7, py+7, fill='#f59e0b', outline='#7c2d12', width=2)
        c.create_text(px+12, py-12, anchor='sw', text=f'{self.marker_label} ({self.position[0]:.1f}, {self.position[1]:.1f}) mm', fill='#7c2d12')

    def pen_down(self, event):
        if self.state != 'ready':
            return
        if np.linalg.norm(self.to_screen(self.position)[0]-[event.x, event.y]) > 16:
            self.status.set('请从橙色机器人圆点按下鼠标开始画线。')
            return
        self.raw = [self.position.copy()]
        self.plan = None
        self.drawing = True
        self.status.set('正在画线，松开鼠标后生成平滑预览。')
        self.update_buttons()

    def pen_move(self, event):
        if self.drawing and len(self.raw) < 20000:
            p = self.to_world(event.x, event.y)
            if np.linalg.norm(p-self.raw[-1])*self.scale >= 2:
                self.raw.append(p)
                self.draw()

    def pen_up(self, event):
        if self.drawing:
            self.pen_move(event)
            self.drawing = False
            self.preview()

    def pan_down(self, event):
        self.pan_origin = (event.x, event.y, self.center.copy())

    def pan_move(self, event):
        if self.pan_origin is not None and not self.drawing:
            x, y, center = self.pan_origin
            self.center = center-(np.array([event.x-x, event.y-y])/[self.scale, -self.scale])
            self.draw()

    def zoom(self, event):
        if self.drawing:
            return
        before = self.to_world(event.x, event.y)
        self.scale = float(np.clip(self.scale*(1.2 if event.delta > 0 else 1/1.2),
                                   self.base_scale*.25, self.base_scale*8))
        self.center += before-self.to_world(event.x, event.y)
        self.draw()

    def reset_zoom(self):
        if not self.drawing:
            self.scale = self.base_scale
            self.draw()

    def refresh_smoothing(self):
        if self.state == 'ready' and not self.drawing and len(self.raw) >= 3:
            self.preview()

    def clear(self):
        if self.state == 'ready':
            self.raw, self.plan, self.trace = [], None, []
            self.draw()
            self.update_buttons()


class PathCanvas(DrawingSurface):
    def __init__(self, root, hardware=True, port=DEFAULT_PORT, baud=1000000, legs=None, speed_limit=None):
        if not hardware:
            raise ValueError('画轨迹入口仅用于实机，不提供离线仿真模式')
        root._path_app = self
        self.root, self.hardware, self.port, self.baud = root, hardware, port, baud
        self.cfg = settings(legs)
        if speed_limit is not None:
            if not math.isfinite(speed_limit) or speed_limit < VELOCITY_UNIT:
                raise ValueError("速度上限无效")
            ceiling = math.floor(speed_limit/VELOCITY_UNIT)*VELOCITY_UNIT
            self.cfg = replace(self.cfg, steer_speed=min(self.cfg.steer_speed, ceiling),
                               wheel_speed=min(self.cfg.wheel_speed, ceiling))
        self.legs = {leg: LEGS[leg] for leg in self.cfg.legs}
        self.servo_count = len(self.legs)*6
        self.controller = None
        self.state = 'disconnected'
        self.closing = False
        self.error_text = ''
        root.title('轮爪机器人 · XY画笔轨迹【实机：'+','.join(self.legs)+'】')
        root.geometry('1180x850')
        root.minsize(850, 600)
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill='x')
        self.buttons = {}
        for name, label, command in [
            ('init', '1 初始化', self.initialize), ('preview', '2 平滑预览', self.preview),
            ('execute', '3 执行轨迹', self.execute), ('pause', '暂停 / 继续', self.pause),
            ('clear', '清除轨迹', self.clear), ('end', '结束并卸力', self.end)]:
            b = ttk.Button(bar, text=label, command=command)
            b.pack(side='left', padx=4)
            self.buttons[name] = b
        ttk.Label(bar, text='平滑尺度 mm').pack(side='left', padx=(12, 3))
        self.smoothing = tk.StringVar(value=f'{DEFAULT_SMOOTHING_MM:g}')
        self.smooth_box = ttk.Spinbox(bar, from_=0, to=20, increment=1, width=5,
                                     textvariable=self.smoothing, command=self.refresh_smoothing)
        self.smooth_box.pack(side='left')
        self.smooth_box.bind('<Return>', lambda _: self.refresh_smoothing())
        self.smooth_box.bind('<FocusOut>', lambda _: self.refresh_smoothing())
        ttk.Button(bar, text='图纸100%', command=self.reset_zoom).pack(side='left', padx=4)
        mode = ('实机：'+','.join(self.legs)+'，共'+str(self.servo_count)+'个舵机，全部模式4。'
                + ('双腿诊断须始终可靠支撑；其余腿不操作、不监测，原有力矩状态不变。'
                   if self.servo_count < 24 else '初始化时设置并回读，可靠支撑，到位后放到地面再执行。'))
        ttk.Label(root, text=mode, padding=(12, 4), foreground='#a44b00').pack(anchor='w')
        ttk.Label(root, text=f'初始化到位：≤{POSITION_TOLERANCE*360/4096:.2f}°并停稳；'
                            f'完成后轨迹关节容差：{PATH_POSITION_TOLERANCE_DEG:g}°；轮爪闭合相位单独检查。',
                  padding=(12, 4)).pack(anchor='w')
        ttk.Label(root, text='轮心 Z 按共享MDH零位计算  |  沿TCP +X滚动；零位+Y向下、+Z沿轮轴  |  机身朝向固定；左键画线、右键拖动、滚轮缩放',
                  padding=(12, 4)).pack(anchor='w')
        self.canvas = tk.Canvas(root, background='#f7f9fc', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=10, pady=8)
        self.status = tk.StringVar(value='点击初始化后，从机器人圆点画出运动路径。')
        self.details = tk.StringVar(value=f'轮半径{self.cfg.radius:g} mm；轮爪目标≤{self.cfg.wheel_speed:g}°/s；'
                                          f'J4≤{self.cfg.steer_speed:g}°/s、加速度≤{self.cfg.steer_accel:g}°/s²。')
        ttk.Label(root, textvariable=self.status, padding=(12, 5), wraplength=1100).pack(anchor='w')
        ttk.Label(root, textvariable=self.details, padding=(12, 5), wraplength=1100).pack(anchor='w')
        self.torque_status = tk.StringVar(value='所选舵机力矩：尚未连接读取')
        ttk.Label(root, textvariable=self.torque_status, padding=(12, 5), wraplength=1100).pack(anchor='w')
        self.voltage_status = tk.StringVar(value='所选舵机电压：尚未读取')
        ttk.Label(root, textvariable=self.voltage_status, padding=(12, 5)).pack(anchor='w')
        self.direction_status = tk.StringVar(value='预计滚动方向（编码器换算）：尚未读取')
        ttk.Label(root, textvariable=self.direction_status, padding=(12, 5), wraplength=1100).pack(anchor='w')
        ttk.Label(root, text='灰：手绘线   蓝：将执行的平滑线   绿：已发送轨迹   橙点：机身原点XY指令估计（非定位实测）',
                  padding=(12, 5)).pack(anchor='w')
        self.setup_drawing(root)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<Escape>', lambda _: self.end())
        self.update_buttons()
        root.after(50, self.poll)

    def initialize(self):
        if self.controller is not None:
            return
        self.controller = Controller(self.cfg, self.hardware, self.port, self.baud)
        self.state = 'initializing'
        self.controller.start()
        self.update_buttons()

    def preview(self):
        if self.state != 'ready':
            return
        try:
            smoothing = float(self.smoothing.get())
            if not 0 <= smoothing <= 20:
                raise ValueError('平滑尺度需为0～20 mm')
            self.plan = make_plan(self.raw, self.position, self.cfg, smoothing)
            self.status.set(f'轨迹就绪，请点击“3 执行轨迹”：实机{self.plan.length:.1f} mm'
                            f'（图纸{self.plan.length/(10*DRAWING_TO_REAL):.2f} cm），'
                            f'滚动约{self.plan.duration:.1f}s（另加起始J4对齐）。')
            self.details.set(f'计划峰值：轮爪{self.plan.peak_wheel_speed:.2f}°/s，J4 {self.plan.peak_steer_speed:.2f}°/s；弯道局部减速，平缓段加速。')
        except Exception as exc:
            self.plan = None
            self.status.set(str(exc))
        self.draw()
        self.update_buttons()

    def execute(self):
        if self.state == 'ready' and self.plan is not None:
            self.state = 'queued'
            self.controller.pause.clear()
            self.trace = [self.position.copy()]
            self.controller.commands.put(self.plan)
            self.status.set('轨迹已提交；先对齐J4，再滚动。')
            self.update_buttons()

    def pause(self):
        if self.controller is not None and self.state in ('queued', 'aligning', 'running'):
            if self.controller.pause.is_set():
                self.controller.pause.clear()
                self.status.set('正在平滑恢复速度。')
            else:
                self.controller.pause.set()
                self.status.set('正在减速暂停；到停后保持全部力矩。紧急结束请按Esc或结束按钮。')

    def end(self):
        if self.controller is not None:
            self.controller.stop.set()
            self.state = 'stopping'
            self.status.set('正在结束并尝试卸力所选舵机，请支撑机器人。')
            self.update_buttons()

    def close(self):
        if self.controller is None or not self.controller.thread.is_alive():
            self.root.destroy()
        else:
            self.closing = True
            self.end()

    def update_buttons(self):
        enabled = dict(init=self.controller is None, preview=self.state == 'ready' and len(self.raw) >= 3,
                       execute=self.state == 'ready' and self.plan is not None and not self.drawing,
                       pause=self.state in ('queued', 'aligning', 'running'), clear=self.state == 'ready',
                       end=self.controller is not None and self.state not in ('released', 'disconnected'))
        for name, button in self.buttons.items():
            button.configure(state='normal' if enabled[name] else 'disabled')
        self.smooth_box.configure(state='normal' if self.state == 'ready' else 'disabled')

    def poll(self):
        telemetry = None
        if self.controller is not None:
            self.controller.heartbeat()
            while True:
                try:
                    event = self.controller.events.get_nowait()
                except queue.Empty:
                    break
                kind = event['kind']
                if kind == 'telemetry':
                    telemetry = event
                elif kind == 'torque':
                    values = event['values']
                    legs = [f'{leg}：{sum(values[i] == 1 for i in (*ids, *WHEEL_PAIRS[leg]))}/6'
                            for leg, ids in self.legs.items()]
                    off = [i for i, value in values.items() if value != 1]
                    self.torque_status.set(f'实机力矩回读：{event["enabled"]}/{self.servo_count} 开启  |  '
                                           +'  '.join(legs)+(f'  未开启ID：{off}' if off else ''))
                elif kind == 'state':
                    if event['state'] == 'ready' and self.state in ('running', 'aligning', 'queued'):
                        self.plan = None
                        self.raw = []
                    self.state = event['state']
                    self.status.set(event['text'])
                    self.update_buttons()
                elif kind == 'error':
                    self.error_text = event['text']
                    self.status.set('执行中止：'+event['text'])
                elif kind == 'notice':
                    self.status.set(event['text'])
                elif kind == 'released':
                    self.state = 'released'
                    failed = event['failed']
                    if failed:
                        msg = '无法确认卸力/清理的ID：'+str(failed)
                    elif not self.hardware:
                        msg = '离线仿真已结束。'
                    elif event.get('changed'):
                        msg = '所选舵机已确认卸力。'
                        self.torque_status.set(f'实机力矩回读：0/{self.servo_count} 开启（已确认卸力）')
                    else:
                        msg = '本次未写入设备，原有力矩状态未改变。'
                    self.status.set((self.error_text+'；' if self.error_text else '')+msg)
                    if failed:
                        self.torque_status.set('力矩状态未完整确认，未确认ID：'+str(failed))
                    self.update_buttons()
                    if failed:
                        reason = ('原始原因：'+self.error_text+'\n\n') if self.error_text else ''
                        messagebox.showwarning('设备状态未确认', reason+msg+'。请支撑机器人并检查设备连接。')
                    if self.closing:
                        self.root.destroy()
                        return
            if telemetry is not None:
                voltages = telemetry.get('voltage_v', {})
                if voltages:
                    self.voltage_status.set('电压回读：'+'  '.join(
                        f'{leg} {min(voltages[i] for i in (*ids, *WHEEL_PAIRS[leg])):.1f}～'
                        f'{max(voltages[i] for i in (*ids, *WHEEL_PAIRS[leg])):.1f} V'
                        for leg, ids in self.legs.items()))
                self.position = np.asarray(telemetry['xy'])
                headings = np.asarray(telemetry['heading_world_deg'])
                spread = float(np.max(abs((headings[:, None]-headings[None, :]+180)%360-180)))
                directions = '  '.join(f'{leg} {angle:.1f}°' for leg, angle in zip(self.legs, headings))
                note = '；起步对齐中允许不同向' if telemetry['phase'] in ('align', 'align_settle') else ''
                self.direction_status.set(f'预计滚动方向（最后编码器回读换算）：{directions}  |  最大差{spread:.2f}°{note}')
                if telemetry['phase'] in ('travel', 'end_settle'):
                    if not self.trace or np.linalg.norm(self.position-self.trace[-1]) > .2:
                        self.trace.append(self.position.copy())
                if telemetry.get('recovering') and self.state in ('aligning', 'running'):
                    self.status.set('调度延迟保护：冻结轨迹、保持所选舵机力矩；确认停稳后平滑继续。')
                elif telemetry.get('follow_waiting') and self.state == 'running':
                    errors = telemetry['follow_errors']
                    worst = max(errors, key=errors.get)
                    self.status.set(f'滚动等待跟随：ID{worst}误差{errors[worst]} tick  |  '
                                    '所选舵机保持力矩，收敛并停稳后自动继续。')
                elif telemetry['paused'] and telemetry['stopped'] and self.state in ('aligning', 'running'):
                    self.status.set('已暂停，保持力矩。点击暂停/继续可沿当前轨迹恢复。')
                elif telemetry.get('alignment_waiting') and self.state == 'aligning':
                    errors = telemetry['alignment_errors']
                    detail = '  '.join(f'{leg} {errors[ids[3]]*360/4096:.2f}°' for leg, ids in self.legs.items())
                    self.status.set(f'对齐等待跟随：{detail}  |  所选舵机保持力矩，跟上后自动继续。')
                elif not telemetry['paused'] and self.state in ('aligning', 'running'):
                    progress = telemetry.get('progress')
                    if telemetry['phase'] == 'align' and progress is not None:
                        self.status.set(f'J4对齐中：{100*progress:.1f}%  |  所选舵机保持力矩，轮爪待对齐完成后滚动。')
                    elif telemetry['phase'] == 'travel' and progress is not None:
                        note = ('跟随调速中' if telemetry.get('follow_scale', 1.) < 1. else '实机滚动中')
                        self.status.set(f'{note}：{100*progress:.1f}%  |  '
                                        f'进度倍率{telemetry.get("speed_scale", 1.):.0%}；所选舵机保持力矩。')
                self.draw()
        self.root.after(50, self.poll)


def launch(hardware=True, port=DEFAULT_PORT, baud=1000000, initialize=False, legs=None, speed_limit=None):
    root = tk.Tk()
    try:
        app = PathCanvas(root, hardware, port, baud, legs=legs, speed_limit=speed_limit)
        if initialize:
            root.after(300, app.initialize)
        root.mainloop()
    except KeyboardInterrupt:
        app = getattr(root, '_path_app', None)
        if app and app.controller:
            app.controller.stop.set()
            app.controller.thread.join(timeout=10)
    finally:
        # Normal window close waits for the worker; interpreter shutdown also
        # must not abandon an initialized controller.
        app = getattr(root, '_path_app', None)
        if app and app.controller and app.controller.thread.is_alive():
            app.controller.stop.set()
            app.controller.thread.join(timeout=10)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware', action='store_true',
                        help='兼容旧命令；现在默认就是实机模式')
    parser.add_argument('--initialize', action='store_true', help='打开界面后立即初始化；机器人须已可靠支撑')
    parser.add_argument('--port', default=DEFAULT_PORT, help='默认单板COM8承载全部ID；双板可指定COM7,COM8')
    parser.add_argument('--baud', type=int, default=1000000, help='波特率，默认1000000')
    parser.add_argument('--legs', nargs='+', choices=tuple(LEGS), default=None,
                        help='只控制指定腿，例如 --legs L1 L2；省略时保留四腿任务')
    args = parser.parse_args(argv)
    launch(hardware=True, port=args.port, baud=args.baud, initialize=args.initialize, legs=args.legs)


if __name__ == '__main__':
    main()
