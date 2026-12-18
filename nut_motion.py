"""L2拧螺母实机任务；复用公共初始化、共享运动学及串口回读，不提供仿真入口。"""
from collections import deque
from dataclasses import dataclass, asdict, replace, fields
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import threading
import time
import traceback

import numpy as np

import initialize_robot as init
from cart_motion import Kinematics, AsyncTextLog, CART_DIAGNOSTIC_FIELDS
from path_motion import Hardware, settings, TICK_DEG, VELOCITY_UNIT
from nut_safety import (spec, current_a, WholeBodyMonitor, SafetyMachine, SafetyState,
                        Fault, ExternalMeasurements)
from nut_calibration import DynamicBaseline, validate_profile, validate_conditions, software_hash

IDS = init.ALL_IDS
PAIR = init.WHEEL_PAIRS['L2']
WRIST = init.LEGS['L2'][3]
SUPPORT = (0, 2, 3)
PERIOD = .05
CURRENT_UNIT = .00269  # 公共初始化确认轮爪/J4型号1000（XH430-W350）。
OUTPUT = Path(__file__).resolve().parent / 'matlab_sim/output/nut_turn'


@dataclass(frozen=True)
class NutConfig:
    body_height_mm: float  # 初始化零位下，机身模型原点的实测离地高度。
    grip_drop_mm: float  # 夹持中心在轮心正下方的实测距离；径向偏心必须另行消除。
    # 用户要求先填偏低的试夹初值；未标定夹力，仅作软件检测/中止阈值。
    # 不写Goal Current或EEPROM，不保证采样间瞬时电流受限，初始化不使用这些值。
    contact_left_a: float = .08
    contact_right_a: float = .08
    max_left_a: float = .20
    max_right_a: float = .20
    max_wrist_a: float = .30
    grip_height_mm: float = 18.
    swept_down_mm: float = 60.  # 实际开度/全圈姿态的最低包络；默认共享轮半径。
    lead_mm: float = 4.5
    angle_deg: float = 360.
    speed_deg_s: float = 12.
    opening_deg: float = 80.
    opening_rotation_deg: float = 0.
    sync_tolerance_mm: float = .6
    total_angle_deg: float = 360.  # 总行程上限；angle_deg为每次人工确认的一段。
    rotation_sign: int = -1  # 旋松时编码器方向，保留项目负向约定。
    lead_confirmed: bool = False
    direction_confirmed: bool = False
    remaining_engagement_mm: float = 0.  # 必须实测，0表示待测。
    engagement_reserve_mm: float = 1.  # 试验软件余量，非实测螺纹安全界限。
    trial_mode: bool = True
    trial_confirmed: bool = False
    calibration_path: str = ''
    contact_delta_a: float = .02  # 历史试夹增量，待动态标定。
    contact_duration_s: float = .5
    contact_stall_ticks: int = 3
    single_contact_timeout_s: float = 4.
    grip_stable_s: float = 1.
    hold_timeout_s: float = 120.
    wrist_accel_deg_s2: float = 6.
    axial_speed_mm_s: float = .15
    axial_accel_mm_s2: float = .10
    axial_step_mm: float = .01
    correction_limit_mm: float = .20
    correction_timeout_s: float = 3.

    def validate(self):
        for key, value in asdict(self).items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f'{key}必须是有限数值')
        for key in ('lead_confirmed', 'direction_confirmed', 'trial_mode', 'trial_confirmed'):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f'{key}必须为布尔值')
        if not 13 < self.grip_height_mm < 23:
            raise ValueError('夹持中心应处于翼厚范围13～23 mm内部，默认18 mm')
        if not 200 <= self.body_height_mm <= 600 or not 0 <= self.grip_drop_mm <= 150:
            raise ValueError('请核对实测机身原点高度与夹持中心低于轮心的距离')
        if not 0 < self.swept_down_mm <= 150:
            raise ValueError('最低包络必须是实测正距离，不能用零值绕过地面检查')
        if self.grip_height_mm+self.grip_drop_mm < self.swept_down_mm+1:
            raise ValueError('轮心高度不足以容纳轮爪最低包络和1 mm间隙；请重新测量夹点或抬高夹具')
        if not 1 <= self.speed_deg_s <= 18 or not .01 <= self.lead_mm <= 20:
            raise ValueError('腕速1～18°/s，导程0.01～20 mm/rev；范围仅为输入检查')
        if self.angle_deg not in (5, 10, 30, 90, 180, 360) or not self.angle_deg <= self.total_angle_deg <= 360:
            raise ValueError('分段角取5/10/30/90/180/360°，总行程不能超过360°')
        if type(self.rotation_sign) is not int or self.rotation_sign not in (-1, 1):
            raise ValueError('旋转编码器方向须为±1')
        if not 10 <= self.opening_deg <= 120 or abs(self.opening_rotation_deg) > 90:
            raise ValueError('总开度10～120°，开口转角−90～90°')
        if not .1 <= self.sync_tolerance_mm <= 1:
            raise ValueError('模型同步误差容差应在0.1～1 mm内；不能代替外部测量')
        for contact, ceiling in zip(self.contacts, self.ceilings):
            if not 0 < contact < ceiling:
                raise ValueError('两爪接触电流须大于0且低于各自中止电流；默认值是待验证的试夹初值')
        if self.max_wrist_a <= 0:
            raise ValueError('J4中止电流必须大于0')
        bounds = dict(contact_delta_a=(.001,.05), contact_duration_s=(.3,2),
                      contact_stall_ticks=(1,3), single_contact_timeout_s=(.5,4),
                      grip_stable_s=(1,5), hold_timeout_s=(5,120), wrist_accel_deg_s2=(.1,6),
                      axial_speed_mm_s=(.001,.225), axial_accel_mm_s2=(.001,.2),
                      axial_step_mm=(.0001,.01), correction_limit_mm=(0,.2),
                      correction_timeout_s=(.5,3), remaining_engagement_mm=(0,1000),
                      engagement_reserve_mm=(.1,10))
        for name, (lo, hi) in bounds.items():
            if not lo <= getattr(self, name) <= hi:
                raise ValueError(f'{name}须在{lo}～{hi}内；来源/单位见参数说明')
        if self.trial_mode and (max(self.contacts) > .08 or max(self.ceilings) > .20 or self.max_wrist_a > .30):
            raise ValueError('未标定试夹不能提高历史电流阈值')

    def validate_execution(self):
        self.validate()
        if not self.lead_confirmed or not self.direction_confirmed:
            raise ValueError('实测导程和空载旋松方向尚未确认')
        if self.rotation_sign != -1:
            raise ValueError('正向编码器仅供离线测试；正式入口不自动执行反转')
        if self.remaining_engagement_mm < thread_rise(self.total_angle_deg, self.lead_mm)+self.engagement_reserve_mm:
            raise ValueError('剩余有效啮合长度不足或尚未实测')
        if self.trial_mode and not self.trial_confirmed:
            raise ValueError('低电流受限试验须人工确认，不能作为已标定自动夹持')
        if not self.trial_mode and not self.calibration_path:
            raise ValueError('正式自动夹持需要已验证标定配置')

    @property
    def contacts(self):
        return self.contact_left_a, self.contact_right_a

    @property
    def ceilings(self):
        return self.max_left_a, self.max_right_a


def thread_rise(angle_deg, lead_mm=4.5):
    """累计旋松角→理想轴向位移，mm；负角仅供离线方向测试，无取模。"""
    if not math.isfinite(angle_deg) or not math.isfinite(lead_mm) or lead_mm <= 0:
        raise ValueError('累计角必须有限，导程必须为正')
    return lead_mm*angle_deg/360.


def thread_position(p0, angle_deg, lead_mm=4.5, axis=(0, 0, 1)):
    origin, u = np.asarray(p0, float), np.asarray(axis, float)
    if origin.shape != (3,) or u.shape != (3,) or not np.isfinite([origin, u]).all() or not np.isclose(np.linalg.norm(u), 1.):
        raise ValueError('螺纹原点及单位轴向量无效')
    return origin+u*thread_rise(angle_deg, lead_mm)


def wrist_angle(zero_tick, actual_tick, direction=-1):
    if direction not in (-1, 1):
        raise ValueError('编码器方向须为±1')
    return direction*(actual_tick-zero_tick)*TICK_DEG


class SyncCoordinator:
    """腕角反馈驱动升程；有限纠偏不依赖两边同时冻结后自行恢复。

    腕角只前进；升程允许在correction_limit_mm内回调，不允许反转螺母。
    所有输出仍须经过IK、量化、设备限位及回读保护。
    """
    def __init__(self, config, angle=0., rise=0., quantization_mm=0.):
        self.c, self.angle, self.rise = config, angle, rise
        self.angular_speed = self.axial_speed = 0.
        self.quantization_mm = quantization_mm
        self.blocked_s = 0.
        self.mode = 'advance'

    def update(self, actual_angle, support_rise, wrist_error, support_error, endpoint, dt):
        if not all(math.isfinite(v) for v in (actual_angle,support_rise,wrist_error,support_error,endpoint,dt)) or not 0 < dt <= .1:
            raise Fault('sync_input','同步反馈/周期无效')
        theory = thread_rise(actual_angle,self.c.lead_mm)
        error = support_rise-theory
        if abs(error) > 2*self.c.sync_tolerance_mm:
            raise Fault('sync_error','轴向同步误差超过中止阈值')
        ready = wrist_error <= 8 and support_error <= 8 and abs(error) <= self.c.sync_tolerance_mm
        self.mode = 'advance' if ready else 'correct'
        if not ready:
            self.blocked_s += dt
            if self.blocked_s > self.c.correction_timeout_s:
                raise Fault('sync_stall','有限纠偏未恢复同步，停止腕转及升程')
        else:
            self.blocked_s = 0.
        if ready:
            vmax = min(self.c.speed_deg_s, math.sqrt(2*self.c.wrist_accel_deg_s2*max(0,endpoint-self.angle)))
            self.angular_speed = min(vmax,self.angular_speed+self.c.wrist_accel_deg_s2*dt)
            proposed = min(endpoint,self.angle+self.angular_speed*dt,actual_angle+1.5)
            self.angle = max(self.angle,proposed)
        else:
            self.angular_speed = 0.  # 保护性冻结不承诺机械加速度连续。
        # 实际腕角为主参考；前馈最多1.5°的理论升程，不按墙钟累计抬升。
        feedforward = min(thread_rise(max(0,self.angle-actual_angle),self.c.lead_mm),
                          thread_rise(1.5,self.c.lead_mm)) if ready else 0.
        deadband = max(.01,self.quantization_mm)
        correction = -float(np.clip(error,-self.c.correction_limit_mm,self.c.correction_limit_mm)) if abs(error)>deadband else 0.
        desired = float(np.clip(theory+feedforward+correction,0.,thread_rise(endpoint,self.c.lead_mm)))
        speed = float(np.clip((desired-self.rise)/dt,-self.c.axial_speed_mm_s,self.c.axial_speed_mm_s))
        speed = float(np.clip(speed,self.axial_speed-self.c.axial_accel_mm_s2*dt,
                              self.axial_speed+self.c.axial_accel_mm_s2*dt))
        step = float(np.clip(speed*dt,-self.c.axial_step_mm,self.c.axial_step_mm))
        if abs(step) > abs(desired-self.rise) or step*(desired-self.rise) < 0:
            step = desired-self.rise if step*(desired-self.rise) >= 0 else 0.
        self.axial_speed = step/dt
        self.rise = float(np.clip(self.rise+step,0.,thread_rise(endpoint,self.c.lead_mm)))
        return dict(angle_deg=self.angle,rise_mm=self.rise,e_sync_mm=error,
                    correction_mm=correction,state=self.mode,theoretical_rise_mm=theory)


def support_pose(reference_feet, current_feet):
    """固定接点假设下三点刚体配准，返回机身相对夹持参考的R/t和拟合残差。

    这是编码器+模型估计，不是IMU姿态；轮滚动/滑动时假设失效。
    """
    a,b = np.asarray(current_feet,float),np.asarray(reference_feet,float)
    ac,bc = a.mean(0),b.mean(0)
    if np.linalg.matrix_rank(a-ac,tol=1e-8) < 2:
        raise Fault('support_geometry','三支撑点退化，不能估计姿态')
    u,_,vt=np.linalg.svd((a-ac).T@(b-bc))
    rotation=vt.T@np.diag([1,1,np.linalg.det(vt.T@u.T)])@u.T
    translation=bc-rotation@ac
    residual=np.linalg.norm(a@rotation.T+translation-b,axis=1)
    return rotation,translation,residual


class NutHardware(Hardware):
    operating_modes = {i: (3 if i in init.POSITION_MODE_IDS else 4) for i in IDS}
    diagnostic_fields = dict(CART_DIAGNOSTIC_FIELDS, realtime_tick=(120, 2),
                             temperature_limit=(31, 1), max_voltage=(32, 2), min_voltage=(34, 2))

    def prepare_reader(self, rows):
        self.initial_rows = {i: dict(r) for i, r in rows.items()}
        for i, row in self.initial_rows.items():
            spec(row['model'])
            for key, address, size in (('temperature_limit',31,1),('max_voltage',32,2),
                                       ('min_voltage',34,2),('current_limit',38,2),('firmware',6,1)):
                row[key] = self.bus.read(i, address, size)
        self.sequence = 0
        super().prepare_reader(rows)

    def read(self):
        began = time.monotonic()
        rows = super().read()
        self.sequence = getattr(self, 'sequence', 0)+1
        for i, row in rows.items():
            row.update(_sequence=self.sequence, _sample_monotonic_s=began,
                       model=self.initial_rows[i]['model'])
        return rows

    def initialize(self, cancel):
        anchors = super().initialize(cancel)
        # 不使用推车倍率，不改变初始化速度，不写EEPROM限速或限位。
        self.moving_ids = tuple(IDS)
        profiles = {i: math.ceil((self.cfg.steer_speed if i == WRIST else
                                 2. if i in init.WHEEL_IDS else 6.)/VELOCITY_UNIT)
                    for i in IDS}
        for i, value in profiles.items():
            if value > self.initial_rows[i]['velocity_limit']:
                raise RuntimeError(f'ID{i}本次任务速度超过设备Velocity Limit')
        self.bus.group(112, 4, profiles)
        rows = self.read()
        if any(rows[i]['profile_velocity'] != profiles[i] for i in IDS):
            raise RuntimeError('任务Profile Velocity回读不一致')
        self.initial_rows = {i: dict(r, mode=rows[i]['mode'])
                             for i, r in self.initial_rows.items()}
        return anchors


def joint_bounds(model, rows):
    lower, upper = np.zeros((4, 4)), np.zeros((4, 4))
    for k, ids in enumerate(init.LEGS.values()):
        for j, i in enumerate(ids):
            # 模式3尊重原始硬限位，不把4095转换为4096。
            lo, hi = ((rows[i]['min'], rows[i]['max']) if j < 3 else
                      init.initialization_bounds(i, rows[i]))
            lower[k, j], upper[k, j] = np.sort(
                model.encoder_sign[k, j]*(np.array([lo, hi])-model.zero[k, j])*TICK_DEG)
    return lower, upper


def encode(model, q, anchors):
    result = dict(anchors)
    for k, ids in enumerate(init.LEGS.values()):
        for j, i in enumerate(ids):
            result[i] = int(round(model.zero[k, j]+q[k, j]/(model.encoder_sign[k, j]*TICK_DEG)))
    return result


@dataclass
class NutPlan:
    squat: np.ndarray
    approach: np.ndarray
    rise: np.ndarray
    body_before_mm: float
    axis_xy: np.ndarray
    target_q: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    quantization_peak_mm: float


def build_plan(c, initial, rows, model, checkpoint=None):
    """设备限位内搜索竖直J4姿态，并检查下蹲、接入和完整4.5 mm支撑升程。

    不模拟设备。运行时仅使用本次实机初始化参考与回读限位；采样预检不等于
    全机碰撞/稳定性证明。工件在接入姿态完成后才放入，避免盲目下降到夹具。
    """
    c.validate()
    q0 = model.angles(initial)
    if np.max(abs(q0[:, :3])) > .2:
        raise ValueError('须先完成公共初始化零位')
    lower, upper = joint_bounds(model, rows)
    feet = np.array([model.fk(k, q0[k]) for k in range(4)])
    if np.max(abs(feet[:, 2]+c.body_height_mm-settings().radius)) > 5:
        raise ValueError('实测机身原点高度与初始化轮心/轮半径不符超过5 mm，请核对原点和地面')
    errors = []
    last_check = time.monotonic()
    def keep_alive():
        nonlocal last_check
        if checkpoint is not None and time.monotonic()-last_check >= .15:
            checkpoint()
            last_check = time.monotonic()
    # 优先沿用用户计划的J1=0,J2=-30,J3=30；必要时更弯曲以留升程余量。
    for bend in (30., 35., 40., 45., 50., 55., 60.):
        keep_alive()
        try:
            target = q0[1].copy()
            target[:3] = (0., -bend, bend)
            if np.any(target[:3] < lower[1, :3]+2) or np.any(target[:3] > upper[1, :3]-2):
                raise ValueError('L2候选关节余量不足2°')
            tcp = model.fk(1, target)
            height = c.grip_height_mm+c.grip_drop_mm-tcp[2]
            drop = c.body_height_mm-height
            full_rise = thread_rise(c.total_angle_deg, c.lead_mm)
            if not full_rise+2 <= drop <= 80:
                raise ValueError('下蹲量不能为完整升程留出2 mm余量，或超过80 mm')
            u = np.linspace(0., 1., max(201, math.ceil(drop/.25)+1))
            squat = np.repeat(q0[None], len(u), axis=0)
            for k in range(4):
                keep_alive()
                points = feet[k]+np.column_stack((np.zeros(len(u)), np.zeros(len(u)), drop*u))
                squat[:, k] = model.ik_path(k, points, q0[k], lower[k], upper[k])
            approach = np.repeat(squat[-1][None], 301, axis=0)
            start_tcp = model.fk(1,squat[-1,1])
            points = start_tcp+np.linspace(0,1,301)[:,None]*(tcp-start_tcp)
            approach[:,1] = model.ik_path(1,points,squat[-1,1],lower[1],upper[1])
            if np.max(abs(approach[-1,1]-target)) > 1e-3:
                raise ValueError('空间接入路径不能连续到达指定竖直构型')
            # 轮爪包络保守检查，不能替代夹具和臂杆实测净空。
            for q in approach:
                keep_alive()
                # 起点仍可能接地；允许原接地点零间隙，终点另由配置要求1 mm。
                if model.fk(1, q[1])[2]+height < c.swept_down_mm-1e-6:
                    raise ValueError('L2接入路径的轮爪最低包络接近/穿过地面')
            rise = np.repeat(approach[-1][None], max(81, math.ceil(c.total_angle_deg)+1), axis=0)
            z = np.linspace(0., full_rise, len(rise))
            for k in SUPPORT:
                keep_alive()
                base = model.fk(k, rise[0, k])
                points = base-np.column_stack((np.zeros(len(z)), np.zeros(len(z)), z))
                rise[:, k] = model.ik_path(k, points, rise[0, k], lower[k], upper[k])
                if (np.any(rise[:, k, :3] < lower[k, :3]+2) or
                        np.any(rise[:, k, :3] > upper[k, :3]-2)):
                    raise ValueError(f'L{k+1}支撑升程关节余量不足2°')
            # J4正机械角沿朝下轴旋转，俯视逆时针对应负360°，保留多圈编码器。
            wrist_end = target[3]+c.rotation_sign*c.total_angle_deg
            if not lower[1, 3] <= wrist_end <= upper[1, 3]:
                raise ValueError('J4整圈超过本次设备/软件位置限位，不能取模或取消限位')
            # 对量化路径检查竖直轴及三腿预计升程误差，覆盖整段而非只验终点。
            ref = np.array([model.fk(k, model.angles(encode(model, rise[0], initial))[k])
                            for k in SUPPORT])
            peak = 0.
            for index, q in enumerate(rise):
                keep_alive()
                actual = model.angles(encode(model, q, initial))
                shift = ref-np.array([model.fk(k, actual[k]) for k in SUPPORT])
                peak = max(peak, float(np.max(np.linalg.norm(shift-[0, 0, z[index]], axis=1))))
                if peak > c.sync_tolerance_mm:
                    raise ValueError('编码器量化已超过所设模型同步容差')
            axis = model.fk_pose(1, target)[:3, 1]
            if axis[2] > -.999:
                raise ValueError('J4朝下轴未对齐竖直方向')
            return NutPlan(squat, approach, rise, height, tcp[:2], target, lower, upper, peak)
        except ValueError as exc:
            errors.append(f'{bend:g}°: {exc}')
    raise ValueError('没有满足本次实机限位的完整路径：'+'；'.join(errors))


class ContactDetector:
    """单侧：持续电流上升+位置停滞+确有闭合误差，排除空行程末端。"""
    def __init__(self, start, closed, baseline, noise, threshold, *, motor_id=10,
                 dynamic=None, delta_a=.02, duration_s=.5, stall_ticks=3, require_dynamic=False):
        self.start, self.closed = start, closed
        self.input_threshold, self.baseline, self.noise = threshold, baseline, noise
        self.motor_id, self.dynamic, self.delta_a = motor_id, dynamic, delta_a
        self.duration_s, self.stall_ticks = duration_s, stall_ticks
        self.require_dynamic = require_dynamic
        self.threshold = max(threshold, baseline+max(delta_a, 4*noise))
        self.source = 'static_trial_fallback'
        self.peak_speed = 0.
        self.last_time = None
        self.samples = deque()

    def update(self, now, row, goal):
        if self.last_time is not None and (now <= self.last_time or now-self.last_time > .2):
            self.samples.clear()
            self.last_time = now
            return False
        self.last_time = now
        self.peak_speed = max(self.peak_speed, abs(row['velocity'])*VELOCITY_UNIT)
        estimate = (self.dynamic.estimate(self.motor_id,(row['position']-self.closed)*TICK_DEG,
                                         abs(row['velocity'])*VELOCITY_UNIT,'close')
                    if self.dynamic else None)
        if estimate:
            self.threshold = max(self.input_threshold,estimate['p95_a']+self.delta_a)
            self.source = estimate['source']
        elif self.require_dynamic:
            raise Fault('calibration_coverage', f'ID{self.motor_id}超出动态基线覆盖域')
        self.samples.append((now, row['position'], abs(current_a(1000,row['current_raw'])),
                             abs(row['velocity']), self.threshold))
        while len(self.samples) > 1 and self.samples[1][0] <= now-self.duration_s:
            self.samples.popleft()
        if now-self.samples[0][0] < self.duration_s or len(self.samples) < 4:
            return False
        values = list(self.samples)
        return (self.start-row['position'] >= 4 and row['position']-self.closed > 12
                and row['position']-goal >= 4
                and self.peak_speed >= VELOCITY_UNIT
                and max(v[1] for v in values)-min(v[1] for v in values) <= self.stall_ticks
                and all(v[2] >= v[4] and v[3]*VELOCITY_UNIT < self.peak_speed for v in values))


class NutController:
    """单线程独占总线；GUI只发命令，等待人工时仍回读24台并喂看门狗。"""
    def __init__(self, port, baud, speed=12., *, backend=None, external_provider=None):
        self.io = backend or NutHardware(replace(settings(), wheel_speed=2., steer_speed=speed), port, baud)
        self.model = Kinematics()
        self.commands, self.events = queue.Queue(), queue.Queue()
        self.stop = threading.Event()
        self.last_ui = time.monotonic()
        self.thread = None
        self.c = None
        self.held = False
        self.log = None
        self.phase = '初始化'
        self.last_cycle = None
        self.last_telemetry = 0.
        self.pause = threading.Event()
        self.paused_seconds = 0.
        self.safety = SafetyMachine()
        self.monitor = None
        self.feedback_at = None
        self.external = ExternalMeasurements(external_provider)
        self.sync = {}
        self.contact_info = {}
        self.hold_bands = {}
        self.calibration = None
        self.experiment_dir = None
        self.reference = None
        self.cumulative_target_deg = 0.
        self.last_send_s = 0.

    def is_set(self):
        return self.stop.is_set() or time.monotonic()-self.last_ui > 2

    def emit(self, kind, **values):
        event = dict(kind=kind, phase=self.phase, monotonic_s=time.monotonic(),
                     timestamp_utc=datetime.now(timezone.utc).isoformat(), **values)
        self.events.put(event)
        if self.log:
            self.log.write(json.dumps(event, ensure_ascii=False)+'\n')

    def report_torque(self, rows):
        self.emit('notice', text=f'初始化实测力矩 {sum(r["torque"] == 1 for r in rows.values())}/24')

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=False)
        self.thread.start()

    def bounds(self, i):
        row = self.io.initial_rows[i]
        return ((row['min'], row['max']) if i in init.POSITION_MODE_IDS else
                init.initialization_bounds(i, row))

    def send(self, targets):
        if self.is_set():
            raise InterruptedError('停止请求或界面心跳中断')
        if set(targets) != set(IDS):
            raise ValueError('目标必须包含全部24台')
        if self.feedback_at is None or time.monotonic()-self.feedback_at > .3:
            raise Fault('stale_feedback', '下发前反馈已过期')
        for i, tick in targets.items():
            lo, hi = self.bounds(i)
            if not lo <= tick <= hi:
                raise RuntimeError(f'ID{i}目标超出本次回读限位')
        began = time.monotonic()
        self.io.send(targets)
        self.last_send_s = time.monotonic()-began
        self.targets = dict(targets)

    def active_time(self):
        return time.monotonic()-self.paused_seconds

    def request_pause(self):
        self.pause.set()

    def _read_tick(self):
        if self.is_set():
            raise InterruptedError('停止请求或界面心跳中断')
        began = time.monotonic()
        if self.last_cycle is not None and began-self.last_cycle > .75:
            raise RuntimeError('控制周期超过750 ms，终止腕转与抬升')
        cycle_s = None if self.last_cycle is None else began-self.last_cycle
        self.last_cycle = began
        rows = self.io.read()
        read_s = time.monotonic()-began
        record = dict(kind='sample', phase=self.phase, monotonic_s=began,
                      timestamp_utc=datetime.now(timezone.utc).isoformat(),
                      targets=dict(self.targets), rows=rows, cycle_s=cycle_s, read_s=read_s,
                      previous_send_s=self.last_send_s, communication_timing=getattr(self.io,'last_read_timing',{}),
                      safety_state=self.safety.state.value, contact=self.contact_info,
                      external=self.external.read(time.monotonic()))
        # 保留触发故障的完整回读，不能先抛异常而丢失证据。
        self.log.write(json.dumps(record, ensure_ascii=False)+'\n')
        if read_s > .3:
            raise Fault('communication', '本轮完整回读超过300 ms')
        self.monitor.check(rows, self.targets, time.monotonic())
        self.feedback_at = began
        if self.c:
            if self.held:
                for i in PAIR:
                    limit = (self.calibration or {}).get('motors',{}).get(str(i),{}).get('max_force_n')
                    if limit is not None:
                        force = record['external'].get('grip_force_n')
                        if force is None or force >= limit:
                            raise Fault('grip_force', '已启用测力保护，但测力不可用或达到上限')
                    current = abs(current_a(self.io.initial_rows[i]['model'], rows[i]['current_raw']))
                    band = self.hold_bands[i]
                    if current < band['min_a']:
                        self.low_since[i] = self.low_since.get(i, began)
                        if began-self.low_since[i] >= .5:
                            raise Fault('grip_loss', f'ID{i}保持电流持续低于实际接触/标定保持下限')
                    else:
                        self.low_since.pop(i, None)
                    if abs(rows[i]['position']-self.grip_positions[i]) > 8:
                        raise Fault('grip_loss', f'ID{i}夹爪位置漂移超过8 tick')
                    if current > band['max_a']:
                        raise Fault('grip_overload', f'ID{i}超过稳定夹持工作区间')
        if began-self.last_telemetry >= .2:
            self.events.put(dict(kind='telemetry', rows=rows, targets=dict(self.targets),
                                 safety_state=self.safety.state.value, feedback_valid=True,
                                 external=record['external'], sync=self.sync, contact=self.contact_info,hold_bands=self.hold_bands))
            self.last_telemetry = began
        self.rows = rows
        self.stop.wait(max(0., PERIOD-(time.monotonic()-began)))
        return rows

    def tick(self):
        rows = self._read_tick()
        if self.pause.is_set():
            started = time.monotonic()
            previous = dict(self.targets)
            state = self.safety.state
            self.safety.transition(SafetyState.PAUSED, '人工普通暂停', healthy=True)
            held = {i: rows[i]['position'] for i in IDS}
            if self.held:
                held.update({i: previous[i] for i in PAIR})  # 有限夹持预紧不继续加紧。
            self.send(held)  # 取消设备尚未走完的关节目标；不是继续推进路径。
            self.emit('paused', text='普通暂停：已取消剩余关节目标，继续全身监测；确认后恢复或结束卸力')
            while self.pause.is_set():
                rows = self._read_tick()
                if time.monotonic()-started > (self.c.hold_timeout_s if self.c else 120.):
                    raise Fault('hold_timeout', '普通暂停超过允许保持时间，按原保护流程退出')
            self.paused_seconds += time.monotonic()-started
            self.safety.transition(state, '人工恢复', healthy=True)
            # 原目标只允许在仍然相近时恢复；不将长时间漂移补成突然追赶。
            if any(abs(previous[i]-rows[i]['position']) > 12 for i in IDS):
                raise Fault('resume_distance', '暂停后目标距离超过12 tick，不能自动恢复')
            self.send(previous)
            self.emit('resumed', text='恢复原有受限目标，不补走暂停时间')
        return rows

    def gate(self, text, command='continue'):
        # 清掉上一阶段双击，避免跨越尚未显示的确认。
        while not self.commands.empty():
            self.commands.get_nowait()
        self.emit('waiting', text=text, command=command)
        began = self.active_time()
        while True:
            self.tick()
            if self.active_time()-began > (self.c.hold_timeout_s if self.c else 120.):
                raise Fault('hold_timeout', '人工等待超过120秒/配置保持时间，停止任务')
            try:
                name, value = self.commands.get_nowait()
            except queue.Empty:
                continue
            if name == command:
                self.emit('notice', text='已收到本阶段确认')
                return value

    def move(self, name, samples, speed=5.):
        """执行预检后的关节采样路径，所有轴共同按最差回读冻结进度。"""
        self.phase = name
        self.emit('notice', text=name)
        start = dict(self.targets)
        knots = [encode(self.model, q, start) for q in samples]
        # 包含相邻变化的总行程，不能只按端点计算速度。
        variation = max(sum(abs(b[i]-a[i]) for a, b in zip(knots, knots[1:]))
                        for i in init.IDS)*TICK_DEG
        duration = max(2., 1.875*variation/speed)
        elapsed, stable = 0., 0
        deadline = self.active_time()+duration*4+20
        while True:
            rows = self.tick()
            if self.active_time() > deadline:
                raise RuntimeError(name+'跟随超时')
            error = max(abs(rows[i]['position']-self.targets[i]) for i in IDS)
            if elapsed >= duration:
                stable = stable+1 if error <= 8 and all(abs(r['velocity']) <= 1 for r in rows.values()) else 0
                if stable >= 3:
                    return
            if error > 12:
                continue
            elapsed = min(duration, elapsed+PERIOD)
            u = elapsed/duration
            s = u**3*(10-15*u+6*u*u)*(len(samples)-1)
            index = min(int(s), len(samples)-2)
            q = samples[index]+(samples[index+1]-samples[index])*(s-index)
            self.send(encode(self.model, q, start))

    def move_claws(self, end):
        self.phase = '空载调整开口及张爪'
        start = dict(self.targets)
        duration = max(2., 1.875*max(abs(end[i]-start[i]) for i in PAIR)*TICK_DEG/2.)
        elapsed, stable = 0., 0
        deadline = self.active_time()+duration*3+15
        while True:
            rows = self.tick()
            if self.active_time() > deadline:
                raise RuntimeError('张爪超时')
            error = max(abs(rows[i]['position']-self.targets[i]) for i in IDS)
            if elapsed >= duration:
                stable = stable+1 if error <= 8 and all(abs(rows[i]['velocity']) <= 1 for i in PAIR) else 0
                if stable >= 3:
                    return
            if error > 12:
                continue
            elapsed = min(duration, elapsed+PERIOD)
            u = elapsed/duration
            blend = u**3*(10-15*u+6*u*u)
            targets = dict(start)
            targets.update({i: round(start[i]+(end[i]-start[i])*blend) for i in PAIR})
            self.send(targets)

    def grip(self):
        self.phase = '采集张爪静止电流基线'
        samples = {i: [] for i in PAIR}
        until = time.monotonic()+1.
        while time.monotonic() < until:
            rows = self.tick()
            for i in PAIR:
                samples[i].append(abs(rows[i]['current_raw'])*CURRENT_UNIT)
        start = {i: rows[i]['position'] for i in PAIR}
        detectors = {i: ContactDetector(start[i], self.closed[i], float(np.mean(samples[i])),
                                        float(np.std(samples[i])), threshold, motor_id=i,
                                        dynamic=DynamicBaseline(self.calibration) if self.calibration else None,
                                        delta_a=(self.calibration['motors'][str(i)]['contact_delta_a']
                                                 if not self.c.trial_mode else self.c.contact_delta_a),
                                        duration_s=self.c.contact_duration_s, stall_ticks=self.c.contact_stall_ticks,
                                        require_dynamic=not self.c.trial_mode)
                     for i, threshold in zip(PAIR, self.c.contacts)}
        for i, ceiling in zip(PAIR, self.c.ceilings):
            if detectors[i].threshold >= ceiling:
                raise RuntimeError(f'ID{i}空载基线已使接触判据达到中止电流，请重标定')
        self.emit('contact_baseline', detectors={i: dict(threshold=d.threshold,
                  baseline=float(np.mean(samples[i]))) for i, d in detectors.items()})
        self.phase = '低速闭合：分别检测两侧接触'
        detected, first = set(), None
        goals = {i: float(self.targets[i]) for i in PAIR}
        deadline = self.active_time()+self.c.opening_deg/2+20
        while len(detected) < 2:
            rows = self.tick()
            now = time.monotonic()
            if self.active_time() > deadline or (first is not None and now-first > self.c.single_contact_timeout_s):
                raise RuntimeError('合爪超时或单侧受阻超过4秒，不能确认为双侧夹持')
            target = dict(self.targets)
            for i in PAIR:
                if i in detected:
                    if abs(rows[i]['position']-self.contact_info[i]['position_tick']) > 8:
                        raise Fault('grip_loss', '先接触侧在另一侧接近期间发生位置漂移')
                    continue
                if rows[i]['position']-self.closed[i] <= 12:
                    raise RuntimeError(f'ID{i}接近空爪闭合终点，未识别有效接触')
                contact = detectors[i].update(now, rows[i], self.targets[i])
                if detectors[i].threshold >= self.c.ceilings[PAIR.index(i)]:
                    raise Fault('calibration_coverage', f'ID{i}动态接触阈值达到中止电流，不能自动增大')
                self.contact_info[i] = dict(detected=contact, effective_threshold_a=detectors[i].threshold,
                    baseline_source=detectors[i].source, position_tick=rows[i]['position'],
                    current_a=current_a(self.io.initial_rows[i]['model'],rows[i]['current_raw']),
                    contact_monotonic_s=now if contact else None)
                if contact:
                    detected.add(i)
                    first = now if first is None else first
                    self.emit('notice', text=f'ID{i}持续电流上升且位置停滞；停止该侧继续闭合')
                    continue
                # 最多领先实测12 tick，防止堵转时不断累加更深的闭合目标。
                goals[i] = max(float(self.closed[i]), float(rows[i]['position']-12),
                               goals[i]-2.*PERIOD/TICK_DEG)
                target[i] = round(goals[i])
            self.send(target)
        self.grip_positions = {i: rows[i]['position'] for i in PAIR}
        self.low_since = {}
        self.hold_bands = {i: (dict(min_a=max(0.,detectors[i].threshold-self.c.contact_delta_a/2),
                                   max_a=self.c.ceilings[PAIR.index(i)], target_a=None,
                                   source='restricted_trial_effective_threshold') if self.c.trial_mode else
                              dict(min_a=self.calibration['motors'][str(i)]['hold_min_a'],
                                   max_a=self.calibration['motors'][str(i)]['hold_max_a'],
                                   target_a=self.calibration['motors'][str(i)]['hold_target_a'],
                                   source='validated_calibration')) for i in PAIR}
        self.emit('contact', positions=self.grip_positions, effective=self.contact_info,
                  contact_time_difference_s=abs(self.contact_info[10]['contact_monotonic_s']-
                                                self.contact_info[11]['contact_monotonic_s']),
                  hold_bands=self.hold_bands,
                  text='双侧接触检测完成，进入稳定夹持建立/验证阶段')
        self.held = self.c.trial_mode
        if self.c.trial_mode:
            self.gate('未标定夹力：仅保持现有有限预紧，禁止自动加紧。人工确认受限试夹后进行稳定性检查')
        self.establish_grip()
        self.held = True
        self.emit('grip_stable', hold_bands=self.hold_bands,
                  text='夹持电流区间和位置稳定性检查通过；工件夹持状态仍需独立确认')

    def establish_grip(self):
        self.phase = '稳定夹持建立与验证'
        stable_since, deadline, last_adjust = None, self.active_time()+10., -math.inf
        first = dict(self.targets)
        while True:
            rows = self.tick()
            now = time.monotonic()
            if self.active_time() > deadline:
                raise Fault('grip_unstable','夹持稳定性验证超时，未进入旋转')
            stable, goals = True, dict(self.targets)
            for i in PAIR:
                band = self.hold_bands[i]
                amps = abs(current_a(self.io.initial_rows[i]['model'],rows[i]['current_raw']))
                if abs(rows[i]['position']-self.grip_positions[i]) > 8 or amps > band['max_a']:
                    raise Fault('grip_unstable',f'ID{i}夹持建立期间位置漂移或负载超限')
                stable = stable and band['min_a'] <= amps <= band['max_a'] and abs(rows[i]['velocity']) <= 1
                if not self.c.trial_mode and amps < band['target_a'] and now-last_adjust >= .2:
                    candidate = goals[i]-1
                    if first[i]-candidate > 8 or rows[i]['position']-candidate > 12 or candidate <= self.closed[i]+12:
                        raise Fault('grip_budget','达到已验证夹持建立的软件行程预算，拒绝持续加紧')
                    goals[i] = candidate
            if goals != self.targets:
                self.send(goals)
                last_adjust = now
                stable = False
            if stable:
                stable_since = now if stable_since is None else stable_since
                if now-stable_since >= self.c.grip_stable_s:
                    return
            else:
                stable_since = None

    def prepare_reference(self, plan):
        if self.reference is not None:
            return
        rows = self.tick()
        baseline = {i:r['position'] for i,r in rows.items()}
        base_q = self.model.angles(baseline)
        axis = self.model.fk_pose(1,base_q[1])[:3,1]
        if axis[2] > -math.cos(math.radians(1.)):
            raise Fault('axis','夹持参考J4模型轴线偏离竖直超过1°')
        feet = np.array([self.model.fk(k,base_q[k]) for k in SUPPORT])
        maximum = thread_rise(self.c.total_angle_deg,self.c.lead_mm)
        z = np.linspace(0.,maximum,max(81,math.ceil(self.c.total_angle_deg)+1))
        rise = np.repeat(base_q[None],len(z),axis=0)
        for n,k in enumerate(SUPPORT):
            self.tick()
            rise[:,k] = self.model.ik_path(k,feet[n]-np.column_stack((z*0,z*0,z)),
                                          base_q[k],plan.lower[k],plan.upper[k])
            if np.any(rise[:,k,:3] < plan.lower[k,:3]+2) or np.any(rise[:,k,:3] > plan.upper[k,:3]-2):
                raise Fault('joint_margin',f'L{k+1}实际参考升程关节余量不足2°')
        peak = 0.
        for n,sample in enumerate(rise):
            if n % 20 == 0:
                self.tick()
            quantized = self.model.angles(encode(self.model,sample,baseline))
            shifts = feet-np.array([self.model.fk(k,quantized[k]) for k in SUPPORT])
            peak=max(peak,float(np.max(np.linalg.norm(shifts-[0,0,z[n]],axis=1))))
        if peak > self.c.sync_tolerance_mm:
            raise Fault('quantization','接触后量化误差超过模型同步容差')
        zero=baseline[WRIST]
        end=zero+self.c.rotation_sign*round(self.c.total_angle_deg/TICK_DEG)
        if not self.bounds(WRIST)[0] <= end <= self.bounds(WRIST)[1]:
            raise Fault('wrist_limit','实际腕角参考的总行程超过设备限位')
        self.reference=dict(zero=zero,feet=feet,baseline=baseline,base_q=base_q,
            grip_origin=self.model.fk(1,base_q[1])+axis*self.c.grip_drop_mm,
            targets=dict(self.targets),rise=rise,z=z,quantization_peak_mm=peak)
        self.emit('thread_reference',zero_tick=zero,baseline=baseline,
            grip_origin_mm=self.reference['grip_origin'].tolist(),quantization_peak_mm=peak,
            segment_rise_mm=thread_rise(self.c.angle_deg,self.c.lead_mm),
            micro_rise_below_model_error=thread_rise(self.c.angle_deg,self.c.lead_mm)<=peak,
            text='建立一次原始螺纹参考；后续分段不清零角度或升程')

    def turn(self, plan):
        self.prepare_reference(plan)
        ref=self.reference
        endpoint=min(self.c.total_angle_deg,self.cumulative_target_deg+self.c.angle_deg)
        self.phase=f'旋松累计{self.cumulative_target_deg:g}° → {endpoint:g}°'
        self.safety.transition(SafetyState.MOVING,self.phase)
        coordinator=SyncCoordinator(self.c,self.cumulative_target_deg,
                                    thread_rise(self.cumulative_target_deg,self.c.lead_mm),
                                    ref['quantization_peak_mm'])
        deadline=self.active_time()+(endpoint-self.cumulative_target_deg)/self.c.speed_deg_s*4+30
        stable=0
        rejected_since=None
        previous=self.active_time()
        pauses=self.paused_seconds
        while True:
            rows=self.tick()
            now=self.active_time()
            if now>deadline:
                raise Fault('turn_timeout','分段旋转跟随超时')
            if pauses!=self.paused_seconds:
                coordinator.angular_speed=coordinator.axial_speed=0.
                pauses=self.paused_seconds
            dt=max(.001,min(PERIOD,now-previous))
            previous=now
            q=self.model.angles({i:r['position'] for i,r in rows.items()})
            current_feet=np.array([self.model.fk(k,q[k]) for k in SUPPORT])
            shifts=ref['feet']-current_feet
            rotation,translation,residual=support_pose(ref['feet'],current_feet)
            axis=rotation@self.model.fk_pose(1,q[1])[:3,1]
            axis_error=math.degrees(math.acos(float(np.clip(-axis[2],-1,1))))
            grip=rotation@(self.model.fk(1,q[1])+self.model.fk_pose(1,q[1])[:3,1]*self.c.grip_drop_mm)+translation
            angle=wrist_angle(ref['zero'],rows[WRIST]['position'],self.c.rotation_sign)
            theory=thread_rise(angle,self.c.lead_mm)
            tcp_error=grip-ref['grip_origin']-[0,0,theory]
            spread=float(np.ptp(shifts[:,2]))
            if (axis_error>1. or spread>self.c.sync_tolerance_mm or
                    max(residual)>self.c.sync_tolerance_mm or
                    np.linalg.norm(translation[:2])>self.c.sync_tolerance_mm or
                    np.max(abs(tcp_error))>2*self.c.sync_tolerance_mm):
                raise Fault('tcp_sync','模型TCP三向/轴线/三支撑腿一致性检查失败')
            wrist_error=abs(rows[WRIST]['position']-self.targets[WRIST])
            support_error=max(abs(rows[i]['position']-self.targets[i])
                              for k in SUPPORT for i in tuple(init.LEGS.values())[k][:3])
            old_angle,old_rise=coordinator.angle,coordinator.rise
            step=coordinator.update(angle,float(shifts[:,2].mean()),wrist_error,support_error,endpoint,dt)
            self.sync=dict(wrist_target_angle_deg=wrist_angle(ref['zero'],self.targets[WRIST],self.c.rotation_sign),
                wrist_actual_angle_deg=angle,theoretical_rise_mm=theory,
                support_target_rise_mm=coordinator.rise,support_estimated_rise_mm=shifts[:,2].tolist(),
                body_estimated_translation_mm=translation.tolist(),body_estimated_rotation=rotation.tolist(),
                tcp_estimated_position_mm=grip.tolist(),tcp_error_mm=tcp_error.tolist(),
                support_spread_mm=spread,axis_error_deg=axis_error,e_sync_mm=step['e_sync_mm'],
                sync_state=step['state'],correction_mm=step['correction_mm'],
                quantization_peak_mm=ref['quantization_peak_mm'])
            external=self.external.read(time.monotonic())
            self.emit('sync',**self.sync,external=external)
            if (coordinator.angle>=endpoint-1e-9 and abs(angle-endpoint)<=8*TICK_DEG
                    and abs(shifts[:,2].mean()-thread_rise(endpoint,self.c.lead_mm))<=self.c.sync_tolerance_mm
                    and wrist_error<=8 and support_error<=8 and all(abs(rows[i]['velocity'])<=1 for i in init.IDS)):
                stable+=1
                if stable>=3:
                    self.cumulative_target_deg=endpoint
                    self.safety.transition(SafetyState.SEGMENT_DONE,'本段模型目标完成')
                    self.emit('segment_complete',cumulative_target_deg=endpoint,**self.sync,
                              text='本段腕角/模型目标完成；工件真实角度和升程需独立测量')
                    return
            else:
                stable=0
            coordinate=step['rise_mm']/ref['z'][-1]*(len(ref['rise'])-1)
            index=min(int(coordinate),len(ref['rise'])-2)
            desired=ref['rise'][index]+(ref['rise'][index+1]-ref['rise'][index])*(coordinate-index)
            targets=encode(self.model,desired,ref['targets'])
            for i in init.LEGS['L2'][:3]:
                targets[i]=ref['targets'][i]
            targets[WRIST]=ref['zero']+self.c.rotation_sign*round(step['angle_deg']/TICK_DEG)
            # 多轴一次组写；单个候选不得远离本轮实际反馈。
            if any(abs(targets[i]-rows[i]['position'])>12 for i in init.IDS):
                coordinator.angle,coordinator.rise=old_angle,old_rise
                coordinator.angular_speed=coordinator.axial_speed=0.
                rejected_since=now if rejected_since is None else rejected_since
                if now-rejected_since>self.c.correction_timeout_s:
                    raise Fault('sync_stall','量化目标持续超过12 tick跟随预算，停止纠偏')
                continue
            rejected_since=None
            self.send(targets)

    def run(self):
        try:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            source = getattr(self.io,'data_source','hardware')
            self.experiment_dir = OUTPUT / f'{source}_{time.time_ns()}'
            self.experiment_dir.mkdir()
            path = self.experiment_dir/'raw_log.jsonl'
            self.log = AsyncTextLog(path)
            metadata=dict(data_source=source,software_sha256=software_hash(),
                          initialization_modes=self.io.operating_modes,
                          calibration_status='pending',hardware_models={},task_config=None)
            config_file=self.experiment_dir/'experiment_config.json'
            config_file.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
            self.emit('notice', text=f'日志：{path}')
            self.initial = self.io.initialize(self)
            self.targets = dict(self.initial)
            self.monitor = WholeBodyMonitor(self.io.initial_rows,self.io.operating_modes,self.initial)
            self.safety.transition(SafetyState.READY,'公共初始化完成')
            metadata['hardware_models']={str(i):r['model'] for i,r in self.io.initial_rows.items()}
            metadata['hardware_initial_rows']=self.io.initial_rows
            config_file.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
            self.last_cycle = None
            self.emit('initialized', text='公共初始化完成，24台保持力矩；核对实测尺寸及试夹电流后预检')
            while True:
                c = self.gate('等待实测几何与试夹设置，点击“预检并显示摆位”', 'plan')
                try:
                    c.validate_execution()
                    calibration = None
                    if c.calibration_path:
                        calibration=validate_profile(json.loads(Path(c.calibration_path).read_text(encoding='utf-8-sig')),
                            require_validated=not c.trial_mode,actual_models={i:r['model'] for i,r in self.io.initial_rows.items()})
                        if not c.trial_mode:
                            validate_conditions(calibration,c,self.io.operating_modes)
                        if calibration.get('source') == 'mock' and source != 'mock':
                            raise ValueError('Mock标定不能用于真实硬件')
                    for i, ceiling in zip((*PAIR, WRIST), (*c.ceilings, c.max_wrist_a)):
                        if ceiling > self.rows[i]['current_limit']*CURRENT_UNIT:
                            raise ValueError(f'ID{i}中止电流超过设备Current Limit')
                    # 规划在纯计算线程执行，硬件线程持续组读，不让单次IK阻塞看门狗。
                    results=queue.Queue()
                    def planning():
                        try:
                            results.put(build_plan(c,self.initial,self.io.initial_rows,self.model))
                        except Exception as exc:
                            results.put(exc)
                    threading.Thread(target=planning,name='nut-plan',daemon=True).start()
                    while results.empty():
                        self.tick()
                    plan=results.get_nowait()
                    if isinstance(plan,Exception):
                        raise plan
                    if abs(c.speed_deg_s-self.io.cfg.steer_speed) > 1e-9:
                        raise ValueError('腕速必须与初始化前设置一致；改速度请结束并重新初始化')
                    break
                except ValueError as exc:
                    self.emit('notice', text='预检未通过，保持初始化姿态：'+str(exc))
            self.c = c
            self.calibration=calibration
            policies={str(i):dict(p) for i,p in (calibration or {}).get('motors',{}).items()
                      if p.get('status')=='validated'}
            for i,ceiling in zip((*PAIR,WRIST),(*c.ceilings,c.max_wrist_a)):
                policies.setdefault(str(i),{})['peak_a']=min(ceiling,policies.get(str(i),{}).get('peak_a') or ceiling)
            self.monitor.policies=policies
            metadata.update(task_config=asdict(c),calibration_status=(calibration or {}).get('status','pending'),
                            calibration_snapshot=calibration,load_policies=policies,
                            quantization_peak_mm=plan.quantization_peak_mm,
                            external_sensors='unavailable' if self.external.provider is None else 'provider_configured')
            config_file.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
            self.tick()
            self.emit('plan', config=asdict(c), xy=plan.axis_xy.tolist(),
                      quantization_peak_mm=plan.quantization_peak_mm,
                      micro_rise_below_model_error=thread_rise(c.angle_deg,c.lead_mm)<=plan.quantization_peak_mm,
                      calibration_status=metadata['calibration_status'],
                      body_height_mm=plan.body_before_mm, q=plan.target_q.tolist(),
                      text=f'夹具轴线X={plan.axis_xy[0]:.2f}, Y={plan.axis_xy[1]:.2f} mm；'
                           f'夹点Z={c.grip_height_mm:g} mm；准备后机身原点高{plan.body_before_mm:.2f} mm')
            self.gate('先保持目标区域无工件，确认全路径、地面净空及可靠承托，再继续准备')
            self.move('四腿固定名义轮心下蹲，预留升程', plan.squat)
            self.move('L2空载移到竖直轴夹持姿态', plan.approach)
            full_rise=thread_rise(c.total_angle_deg,c.lead_mm)
            self.gate(f'确认L1/L3/L4支撑与防倾承托，继续做空载{full_rise:g} mm升程检查')
            self.move(f'三支撑腿空载抬升{full_rise:g} mm', plan.rise, speed=3.)
            self.gate('观察固定标记确认无横移、倾斜或支撑轮滚动；继续回到夹持起始高度')
            self.move('空载回到起始高度', plan.rise[::-1], speed=3.)
            rot = self.c.opening_rotation_deg/TICK_DEG
            self.closed = {PAIR[0]: self.initial[PAIR[0]]+round(rot),
                           PAIR[1]: self.initial[PAIR[1]]-round(rot)}
            opened = {i: v+round(self.c.opening_deg/(2*TICK_DEG)) for i, v in self.closed.items()}
            self.move_claws(opened)
            self.gate('按显示的XY摆放并固定下件，两相对翼位于爪内；核对夹点高度、同轴、净空后继续低速合爪')
            self.grip()
            while self.cumulative_target_deg < c.total_angle_deg:
                next_angle=min(c.total_angle_deg,self.cumulative_target_deg+c.angle_deg)
                self.gate(f'确认工件跟转、夹持稳定及啮合余量；下一段到累计{next_angle:g}°，不重置螺纹参考')
                self.turn(plan)
            self.phase = '完成并保持'
            self.emit('notice', text='保持24台力矩并继续监测；先承托再按结束卸力。不会自动松爪或反转复位。')
            self.gate('任务指令完成，独立验收工件后先承托再结束卸力；保持超过设定时限会按保护流程退出','finish')
        except InterruptedError as exc:
            self.emit('notice', text=str(exc))
        except Exception as exc:
            # 禁止发生异常后仍按累计腕角继续推进支撑目标。
            code=getattr(exc,'code','unclassified')
            self.safety.transition(SafetyState.LOCAL_FAULT if code in ('grip_loss','grip_unstable','sync_stall')
                                   else SafetyState.EMERGENCY,str(exc))
            try:
                self.emit('error', text=str(exc), fault_code=code,safety_state=self.safety.state.value,
                          feedback_valid=False,traceback=traceback.format_exc())
            except Exception:
                self.events.put(dict(kind='error', text=str(exc)))
        finally:
            self.stop.set()
            self.safety.transition(SafetyState.RELEASING,'沿用原保护退出策略，需要机械承托')
            try:
                failed = self.io.close()
            except Exception as exc:
                failed = list(IDS)
                self.events.put(dict(kind='error', text=f'卸力清理异常：{exc}'))
            self.safety.transition(SafetyState.UNCONFIRMED if failed else SafetyState.RELEASED)
            try:
                self.emit('released',failed=failed,mutated=self.io.mutated,safety_state=self.safety.state.value)
            except Exception as exc:
                self.events.put(dict(kind='released',failed=failed,mutated=self.io.mutated,log_error=str(exc)))
            if self.log:
                try:
                    self.log.close()
                except Exception as exc:
                    self.events.put(dict(kind='error', text=f'日志收尾失败：{exc}'))
            if self.experiment_dir and (self.experiment_dir/'raw_log.jsonl').exists():
                try:
                    from nut_analysis import export_experiment
                    export_experiment(self.experiment_dir)
                except Exception as exc:
                    self.events.put(dict(kind='error',text=f'卸力后的分析导出失败，保留原始JSONL：{exc}'))
            self.events.put(dict(kind='finished'))
