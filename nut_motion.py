"""L2 竖直螺杆任务。只有 Controller.run 的工作线程接触串口。"""
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path as FilePath
import queue
import threading
import time
import traceback

import numpy as np
from scipy.interpolate import PchipInterpolator

import initialize_robot as init
from cart_motion import (AsyncTextLog, CartCycleGuard, CartHardware, JointRecorder, JOINT_NAMES,
                         Kinematics, joint_diagnostics)
from path_motion import TICK_DEG, VELOCITY_UNIT, check_feedback, settings

ROOT = FilePath(__file__).resolve().parent / 'matlab_sim'
OUTPUT = ROOT / 'output/nut_turn'
CALIBRATION = ROOT / 'data/nut_calibration.json'
IDS = init.ALL_IDS
MODES = {i: 3 if i in init.POSITION_MODE_IDS else 4 for i in IDS}
SUPPORT = (0, 2, 3)
PAIR = init.WHEEL_PAIRS['L2']
WRIST = init.LEGS['L2'][3]
LEG_IDS = tuple(init.LEGS.values())
PERIOD = .08
FAST_PERIOD = .10  # 加快档按两次组读开始时间计时，包含通信耗时。
FAST_TIMING = 'read_start_100ms_jaw_cruise_v2'
FREE_JAW_SPEED = 1.25  # 高位空载，每侧 °/s，仍受设备档位限制
JAW_RAMP = .15         # 加速、减速各占总时间的比例
JAW_PHASE_LIMIT = init.PHASE_TOLERANCE  # 公共硬保护 16 tick 保持不变
JAW_WAIT = JAW_PHASE_LIMIT-4
JAW_RESUME = JAW_WAIT-4
JAW_READY_SAMPLES = 3
JAW_WAIT_SECONDS = 6.
TRAVEL_RAMP = 1./3     # 长行程加速、匀速、减速各占三分之一
SMOOTH_PEAK = 1.875    # 五次 smooth 的最大导数
# 软件预检和跟随公差，非机械安全范围。单位 mm、度、tick。
MIN_MARGIN = 20.
HIGH = 130.
NORMAL_LOW = 90.
GROUND_GAP = 5.  # 低位夹持时以轮半径估计最低点，保留名义地面间隙。
TRIAL_OFFSET = 50.
SYNC_ERROR = 1.5
CURRENT_UNIT_MA = 2.69
CONTACT_SAMPLES = 3
JAW_JOG_DEG = 2  # 两半爪的总开度步长
ARRIVAL_TICKS = 20
AXIS_LIMIT_MM = 3.5
AXIS_READY_SAMPLES = 5
RESUME_SCALE = .5
TRIM_TRIGGER = 2.
TRIM_GOAL = 1.5
TRIM_GAIN = .3
TRIM_STEP = .5
TRIM_BUDGET = 3.
TRIM_MAX_STEPS = 6
TRIM_SPEED = .5  # 水平补偿指令峰值 mm/s
SUPPORT_JOINTS = tuple(i for k in SUPPORT for i in LEG_IDS[k][:3])
CROSS_GRIP = 'cross_opposite_arms_step_v1'
CURRENT_METHOD = 'travel_contact_hold_v1'
STEPS = ('抬腿张爪', '下降夹紧', '旋转上升', '松爪复位')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def height_window(z, top, clearance, radius, measured_offset=None):
    """返回轴向规划下限、首次点动起点或已标定夹持高度、低位标志。"""
    low_mode = z+TRIAL_OFFSET < NORMAL_LOW
    floor = radius+max(GROUND_GAP, clearance)
    lower = floor if low_mode else max(NORMAL_LOW, floor)
    if measured_offset is not None:
        return lower, z+measured_offset, low_mode
    # 低位时不拿未测偏距直接下探。先在杆顶上方等待观察，再由操作者点动。
    start = math.ceil(top+radius+clearance) if low_mode else z+TRIAL_OFFSET
    return lower, start, low_mode


@dataclass(frozen=True)
class Setup:
    x: float
    y: float
    z: float
    top: float
    clearance: float
    opening: float
    heading: float
    neutral_tick: int
    cable_min: float
    cable_max: float
    claw_trip: float
    wrist_trip: float
    pitch: float
    turns: float
    speed: float
    remaining: float
    clockwise: bool
    calibrate: bool
    fast: bool = True
    auto_trim: bool = True

    @property
    def rise(self):
        return self.turns*self.pitch

    @property
    def rotation(self):
        return (1 if self.clockwise else -1)*self.turns*360

    def cable(self, tick):
        angle = (tick-self.neutral_tick)*TICK_DEG
        require(self.cable_min <= angle <= self.cable_max,
                f'J4 相对线束零位 {angle:.2f}° 超出允许范围')
        return angle

    def validate(self):
        require(all(math.isfinite(v) for v in asdict(self).values()), '所有参数必须有限')
        require(0 < self.z < self.top and self.clearance > 0, '检查螺母高度、杆顶和净空')
        require(self.top+self.clearance+settings().radius <= HIGH,
                '杆顶过高，130 mm 轮心撤离高度无法满足轮半径和净空')
        require(2 < self.opening <= 120 and -180 <= self.heading <= 180,
                '总开度须在 (2,120]°，十字夹持轴角度在 ±180° 内')
        require(self.cable_min <= 0 <= self.cable_max and self.cable_min < self.cable_max
                and init.EXTENDED_BOUNDS[0] <= self.neutral_tick <= init.EXTENDED_BOUNDS[1],
                '线束角度区间须包含无扭转零位，核对零位原始 tick')
        require(self.claw_trip > 0 and self.wrist_trip > 0, '必须填写实物允许的电流保护上限')
        if self.calibrate:
            require(self.turns == 0, '标定任务不得拧转')
            radius = settings().radius
            low, start, guided = height_window(self.z, self.top, self.clearance, radius)
            require(not guided or low <= self.z+radius, '地面净空大于螺母中心高度，当前爪形假设下无法试夹')
            require(low <= start <= HIGH-self.clearance, '试夹起点超出轮心可用区间')
        else:
            require(self.pitch > 0 and self.turns > 0 and self.speed > 0 and
                    abs(self.rotation) >= TICK_DEG and self.rise < min(self.remaining, self.top-self.z),
                    '检查导程、圈数、转速及剩余螺纹，结束后螺母必须仍在杆上')

    def signature(self, model, rows):
        result = dict(grip=CROSS_GRIP, current_method=CURRENT_METHOD, model=model.model_id,
                    opening=self.opening, heading=self.heading,
                    x=self.x, y=self.y, z=self.z,
                    devices=[[i, rows[i]['model'], rows[i]['offset']] for i in (*PAIR, WRIST)])
        if self.fast:
            result['timing'] = FAST_TIMING  # 电流样本及连续接触判定依赖采样节奏。
        if self.z+TRIAL_OFFSET < NORMAL_LOW:
            result.update(low_pose='vertical_72', top=self.top, clearance=self.clearance)
        return result


class HomeHardware(CartHardware):
    """本任务独立回零只用公共初始化、组读和保持，不建立拧转配置。"""
    operating_modes = MODES
    initialization_arrival_tolerance = ARRIVAL_TICKS
    motion_speed_scale = 1.

    def __init__(self, port):
        super().__init__(replace(settings(), wheel_speed=1.374, steer_speed=3.), port, 1000000)


class NutHardware(HomeHardware):
    def __init__(self, cfg, port):
        super().__init__(port)
        self.task = cfg

    def prepare_reader(self, rows):
        # 公共初始化前拦截回正路径超线束范围的情形。
        for i in (*PAIR, WRIST):
            require(rows[i]['model'] == 1000, f'ID{i} 型号与本任务电流单位标定不符')
        self.task.cable(rows[WRIST]['position'])
        self.task.cable(init.initialization_branch_targets(rows, init.TARGETS)[WRIST])
        super().prepare_reader(rows)

    def read(self):
        # 公共初始化在首次写入前和回零过程中也会调用本入口。
        rows = super().read()
        self.task.cable(rows[WRIST]['position'])
        for i in (*PAIR, WRIST):
            limit = self.task.wrist_trip if i == WRIST else self.task.claw_trip
            require(limit <= rows[i]['current_limit']*CURRENT_UNIT_MA,
                    f'ID{i} 软件保护值超过设备电流上限，请核对 mA')
            if abs(rows[i]['current_raw'])*CURRENT_UNIT_MA >= limit:
                raise RuntimeError(f'ID{i} 电流达到实物保护上限，终止任务')
        return rows


def support_margin(feet, body):
    """三角形按 L1→L4→L3 逆时针。只计算机身原点假设下的静态投影。"""
    tri = feet[[0, 3, 2], :2]
    edge = np.roll(tri, -1, axis=0)-tri
    delta = body[:2]-tri
    return float(np.min((edge[:, 0]*delta[:, 1]-edge[:, 1]*delta[:, 0])
                        / np.linalg.norm(edge, axis=1)))


def smooth(u):
    return u**3*(10+u*(-15+6*u))


def cruise_progress(u, ramp):
    """两端余弦加减速，中间匀速。最大导数为 1/(1-ramp)。"""
    t = min(u, 1.-u)
    if t < ramp:
        distance = .5*(t-ramp/math.pi*math.sin(math.pi*t/ramp))
    else:
        distance = t-.5*ramp
    fraction = distance/(1.-ramp)
    return fraction if u <= .5 else 1.-fraction


def jaw_progress(u):
    return cruise_progress(u, JAW_RAMP)


def travel_progress(u):
    return cruise_progress(u, TRAVEL_RAMP)


def travel_timing(duration, fast):
    """只换时间曲线。按新旧峰值导数之比缩短计划用时，保留关节速度限制。"""
    if not fast or duration < 3.:
        return duration, smooth
    return duration/((1.-TRAVEL_RAMP)*SMOOTH_PEAK), travel_progress


def jog_targets(height, low, high, low_mode):
    """按同一组已检查的目标生成按钮和执行指令，低位末段只允许精调。"""
    targets = {}
    for step in (1, -1, -5, -10):
        end = height+step
        if not low <= end <= high or (low_mode and step < -1 and end < low+10):
            continue
        label = '上移' if step > 0 else '下移'
        targets[f'{label} {abs(step)} mm'] = end
    return targets


def jaw_jog_ticks(open_ticks, index):
    """从预张目标按累计角度取整，往返同一档始终落在相同的编码器目标上。"""
    return open_ticks - round(index * JAW_JOG_DEG / (2 * TICK_DEG))


def jaw_jog_actions(open_ticks, history):
    """history 从预张档 0 开始。撤回展示实际运动方向，不跨越本次试夹。"""
    index = history[-1]
    actions = {}
    if jaw_jog_ticks(open_ticks, index+1) > 0:
        actions[f'收爪 {JAW_JOG_DEG}°'] = index+1
    if index > 0:
        actions[f'张爪 {JAW_JOG_DEG}°'] = index-1
    if len(history) > 1:
        direction = '张爪' if history[-2] < index else '收爪'
        actions[f'撤回上一步（{direction}）'] = history[-2]
    return actions


class Path:
    """共用全轴连续 tick 曲线，基准时长按五次时间缩放计算。"""
    def __init__(self, name, samples, rates):
        self.name = name
        u = np.linspace(0., 1., len(samples))
        values = np.array([[p[i] for i in IDS] for p in samples])
        self.curve = PchipInterpolator(u, values, axis=0)
        # 在每段端点及一阶导数极值处精确限制峰值速度。
        a, b, c, _ = self.curve.c
        width = np.diff(u)[:, None]
        root = np.clip(np.divide(-b, 3*a, out=np.zeros_like(b), where=a != 0), 0., width)
        vmax = np.maximum.reduce([abs(c), abs((3*a*width+2*b)*width+c),
                                  abs((3*a*root+2*b)*root+c)])
        self.duration = max(.6, float(np.max(vmax/rates))*TICK_DEG*SMOOTH_PEAK)

    def at(self, u):
        return dict(zip(IDS, np.rint(self.curve(u)).astype(int).tolist()))


class Plan:
    """使用本次初始化的连续零位和设备限位，向上取正肘角分支。"""
    def __init__(self, cfg, model, initial, rows, profiles):
        self.cfg, self.model, self.initial = cfg, model, initial
        self.bounds = {i: init.initialization_bounds(i, rows[i]) for i in IDS}
        self.rates = np.array([min(profiles[i]*VELOCITY_UNIT,
                                   1. if i in PAIR else 3.) for i in IDS])
        self.free_jaw_speed = min(FREE_JAW_SPEED, *(profiles[i]*VELOCITY_UNIT for i in PAIR))
        self.speed = min(cfg.speed, self.rates[IDS.index(WRIST)])
        self.radius = settings().radius
        self.home = model.angles(initial)
        require(np.max(abs(self.home[:, :3])) < 1e-7, '须从公共初始化零位预检')
        self.feet = np.array([model.fk(k, q) for k, q in enumerate(self.home)])
        self.origin = self.radius-self.feet[1, 2]
        self.lower, self.upper = np.empty((2, 4, 4))
        for k, ids in enumerate(LEG_IDS):
            for j, i in enumerate(ids):
                angles = (np.array(self.bounds[i])-model.zero[k, j])*model.encoder_sign[k, j]*TICK_DEG
                self.lower[k, j], self.upper[k, j] = sorted(angles)
        # 按实物摆位反求平移，避免把四舍五入后的偏移再当硬约束。
        self.work = np.array([54., -82., 82., self.home[1, 3]])
        p = model.fk(1, self.work)
        self.offset = np.array([cfg.x, cfg.y, HIGH-self.origin])-p
        require(max(self.offset[:2]) <= 0, '该摆位要求机身向前或向左偏移，请返回推荐摆位')
        self.margin = support_margin(self.feet, self.offset)
        require(self.margin >= MIN_MARGIN+1, f'三腿支撑裕量不足，当前 {self.margin:.1f} mm')
        self.open_ticks = math.floor(cfg.opening/(2*TICK_DEG))
        self.signature = cfg.signature(model, rows)
        self.cal = None
        taught_phase = None
        if not cfg.calibrate:
            require(CALIBRATION.exists(), '先完成两次实测标定')
            data = json.loads(CALIBRATION.read_text(encoding='utf-8'))
            require(data.get('signature') == self.signature, '请按当前十字凸臂、开度、位置和硬件重新试夹')
            require(data.get('result'), '上次标定未通过，须重新实测')
            taught_phase = data.get('wrist_phase')
            require(type(taught_phase) is int and 0 <= taught_phase < 4096,
                    '缺少十字台阶试夹时的 J4 朝向，须重新标定')
            self.cal = calibrate(data['empty'], data['trials'], cfg)
        self.low, self.height, self.low_mode = height_window(
            cfg.z, cfg.top, cfg.clearance, self.radius, self.cal['offset'] if self.cal else None)
        self.align = self.wrist_target(taught_phase)
        self.end = self.align+round(cfg.rotation/TICK_DEG)
        require(self.low <= self.height and self.height+cfg.rise <= HIGH-cfg.clearance,
                '夹持、上升和撤离行程不够，请调整螺母高度或圈数')
        self.build()

    def wrist_target(self, taught_phase=None):
        # TCP +X 对准所选两个相对凸臂的连线。首次允许交换两端，不换到另一对臂。
        # 标定后只比较相位，保留两半爪各自接触的台阶。发送的目标始终保留多圈坐标。
        a = self.model.phi[1]-self.work[0]-self.cfg.heading
        choices = []
        for n in range(-2, 3):
            tick = self.initial[WRIST]+round((a+180*n)/TICK_DEG)
            if taught_phase is not None and (tick-self.initial[WRIST]) % 4096 != taught_phase:
                continue
            try:
                for t in (tick, tick+round(self.cfg.rotation/TICK_DEG)):
                    self.cfg.cable(t)
                    lo, hi = self.bounds[WRIST]
                    require(lo <= t <= hi, 'J4 限位')
                choices.append(tick)
            except ValueError:
                continue
        require(choices, '按指定凸臂及试夹朝向对准、拧转会超出 J4 线束或设备行程')
        return min(choices, key=lambda t: abs(t-self.initial[WRIST]))

    def pose(self, body, *, lift=0., arm=None):
        q = self.home.copy()
        for k in range(4):
            if k == 1 and arm is not None:
                q[k] = arm
                continue
            point = self.feet[k]-body
            if k == 1:
                point[2] += lift
            candidates = self.model.ik_candidates(k, point, self.home[k], self.lower[k], self.upper[k])
            # 径向正支、解析式中肘角取负，对应机械 q3 >= 0。
            match = dict(candidates).get((0, 1))
            require(match is not None, f'L{k+1} 该姿态无连续限位内解，机身位移 {body.round(2)}')
            q[k] = match
        return q

    def axial_pose(self, height, shift):
        arm = self.work.copy()
        if self.low_mode:
            # 高位 82° 渐变为低位 72°，减小支撑腿下蹲量。保持 q2+q3=0，
            # 由三腿抵消弯曲产生的水平偏移，轮心始终位于螺杆轴线上。
            u = min(1., (HIGH-height)/(HIGH-NORMAL_LOW))
            arm[2] -= 10.*smooth(u)
            arm[1] = -arm[2]
        body = np.array([self.cfg.x, self.cfg.y, height-self.origin])-self.model.fk(1, arm)
        body[:2] += shift
        return self.pose(body, arm=arm)

    def encode(self, q):
        out = dict(self.initial)
        for k, ids in enumerate(LEG_IDS):
            out.update(zip(ids, self.model.zero[k]+q[k]*self.model.encoder_sign[k]/TICK_DEG))
        return out

    def estimate(self, ticks):
        q = self.model.angles(ticks)
        points = np.array([self.model.fk(k, q[k]) for k in range(4)])
        shifts = (self.feet-points)[list(SUPPORT)]
        body = shifts.mean(axis=0)
        world = points+body
        world[:, 2] += self.origin
        return (body, world, support_margin(self.feet, body), float(np.max(
            np.linalg.norm(shifts-body, axis=1))), float(abs(q[1, 1]+q[1, 2])))

    def check_ticks(self, ticks):
        require(ticks.keys() == self.initial.keys(), '目标必须覆盖 24 台')
        for i, t in ticks.items():
            lo, hi = self.bounds[i]
            require(lo <= t <= hi, f'ID{i} 位置 {t} 超出 {lo}…{hi}')
        self.cfg.cable(ticks[WRIST])
        phase = sum(ticks[i]-self.initial[i] for i in PAIR)
        require(0 <= phase <= 2*self.open_ticks, '半爪目标超出张开范围')

    def check_axial(self, ticks, height, shift):
        """补偿改变的是机身平移目标。保护距离始终相对原螺杆中心。"""
        self.check_ticks(ticks)
        _, world, margin, residual, tilt = self.estimate(ticks)
        tcp = world[1]
        radial = tcp[:2]-[self.cfg.x, self.cfg.y]
        require(residual < 1. and margin >= MIN_MARGIN, '轴向路径支撑残差或裕量超限')
        require(tcp[2] >= self.low-.6, '量化后的轮心高度低于预留净空')
        require(np.linalg.norm(radial-shift) < 1. and np.linalg.norm(radial) <= AXIS_LIMIT_MM
                and tilt < .2 and abs(tcp[2]-height) < 1., '轴向路径对轴、倾角或高度误差过大')
        for k in SUPPORT:
            require(np.linalg.norm(world[k]-tcp) > 2*self.radius+5, '轴向路径轮爪间距不足')
            require(np.linalg.norm(world[k, :2]-[self.cfg.x, self.cfg.y])
                    > self.radius+self.cfg.clearance, '支撑轮与螺杆过近')

    def path(self, name, poses, *, supported=False, shift=None):
        path = Path(name, [self.encode(q) for q in poses], self.rates)
        last = None
        for u in np.linspace(0., 1., 2*len(poses)-1):
            ticks = path.at(u)
            if last:
                require(max(abs(ticks[i]-last[i]) for i in IDS)*TICK_DEG < 5,
                        name+' 逆解不连续')
            last = ticks
            if shift is not None:
                self.check_axial(ticks, self.low+(HIGH-self.low)*u, shift)
                continue
            self.check_ticks(ticks)
            body, world, margin, residual, tilt = self.estimate(ticks)
            tcp = world[1]
            require(residual < 1. and tcp[2] >= self.radius-1., name+' 支撑或地面残差过大')
            if supported:
                require(margin >= MIN_MARGIN, name+' 支撑裕量不足')
            else:
                home = self.feet[1]+[0, 0, self.origin]
                require(np.linalg.norm(tcp-home) < 1., name+' 四足平移不一致')
            require(min(np.linalg.norm(world[k]-tcp) for k in SUPPORT) > 2*self.radius+5,
                    name+' 轮爪间距不足')
            radial = np.linalg.norm(tcp[:2]-[self.cfg.x, self.cfg.y])
            for k in SUPPORT:
                require(np.linalg.norm(world[k, :2]-[self.cfg.x, self.cfg.y])
                        > self.radius+self.cfg.clearance, name+' 支撑轮与螺杆过近')
            distance = math.hypot(radial, max(0., tcp[2]-self.cfg.top))
            require(distance >= self.radius+self.cfg.clearance-.6, name+' 与螺杆净空不足')
        return path

    def build(self):
        u = np.linspace(0., 1., 101)
        lower = self.offset*[0, 0, 1]
        squat = [self.pose(lower*t*t) for t in u]
        shift = [self.pose(lower+(self.offset-lower)*t) for t in u]
        trial = [self.pose(self.offset, lift=6*t) for t in u]
        raised = self.work.copy()
        raised[0] = trial[-1][1, 0]
        lift = [self.pose(self.offset, arm=trial[-1][1]*(1-t)+raised*t) for t in u]
        swing = [self.pose(self.offset, arm=raised*(1-t)+self.work*t) for t in u]
        self.prep = [self.path('下蹲', squat), self.path('重心右后移', shift)]
        self.trial = self.path('试抬 6 mm', trial, supported=True)
        self.lift = self.path('抬至撤离高度', lift, supported=True)
        self.swing = self.path('移至螺杆轴线', swing, supported=True)
        self.track = self.nominal_track = self.axial_track(np.zeros(2))
        require(self.track.at(1.) == self.swing.at(1.), '轴向升降与对准姿态不连续')
        # 其余段为单调的独立轴运动，预检端点笛卡尔积和反向撤离的整段 J4 分支。
        for wrist in (self.initial[WRIST], self.align, self.end):
            for opening in (0, self.open_ticks):
                ticks = self.track.at(1.)
                ticks[WRIST] = wrist
                ticks.update({i: self.initial[i]+opening for i in PAIR})
                self.check_ticks(ticks)
        require(self.prep[0].at(0.) == self.initial, '预检起点偏离初始化')
        self.max_height = HIGH-self.cfg.clearance

    def axial_track(self, shift):
        require(np.linalg.norm(shift) <= TRIM_BUDGET+1e-8, '补偿位移超限')
        vertical = [self.axial_pose(h, shift) for h in np.linspace(self.low, HIGH, 161)]
        return self.path('轴向升降', vertical, supported=True, shift=shift)

    def axial(self, height, wrist, jaws, *, track=None):
        require(self.low-1e-7 <= height <= HIGH+1e-7, '轮心高度超出已检区间')
        ticks = (self.track if track is None else track).at((height-self.low)/(HIGH-self.low))
        ticks[WRIST] = wrist
        ticks.update(jaws)
        return ticks


def contact_window(positions, velocities):
    """低速下原始速度常为零，必须同时检查编码器位置是否趋于稳定。"""
    return (len(positions) >= CONTACT_SAMPLES and not any(velocities)
            and max(positions)-min(positions) <= 1)


def calibrate(empty, trials, cfg):
    """以原始回读重新生成判据，不信任文件里缓存的阈值。"""
    require(len(trials) >= 2, '至少需要两次独立试夹')
    heights = np.array([t['height'] for t in trials], float)
    openings = np.array([t['opening'] for t in trials], float)
    low, _, _ = height_window(cfg.z, cfg.top, cfg.clearance, settings().radius)
    require(np.ptp(heights) <= 1, '两次回算夹持高度差超过 1 mm')
    taught = heights
    if cfg.z+TRIAL_OFFSET < NORMAL_LOW:
        # 低位复用已验证的点动指令，避免把编码器量化及跟随残差再次加到下一次指令。
        taught = np.array([t['command_height'] for t in trials], float)
        require(np.max(abs(heights-taught)) <= SYNC_ERROR and np.ptp(taught) <= 1,
                '回算高度与点动目标不一致，请核对机身是否滑移')
        require(np.all(taught-cfg.z <= settings().radius), '夹持偏距超过轮半径假设，请核对爪尖和高度')
    require(np.all((taught >= low) & (taught <= HIGH-cfg.clearance)), '试夹高度不在轴向行程内')
    require(np.ptp(openings) <= 3 and np.all((openings > 2) & (openings < cfg.opening-2)),
            '两次接触开度不一致或过于接近行程端点')
    result = dict(offset=float(taught.mean()-cfg.z), feedback_offset=float(heights.mean()-cfg.z),
                  window=[float(openings.min()-2), float(openings.max()+2)], sides=[])
    for k, i in enumerate(PAIR):
        def column(samples, field, count):
            values = np.array([abs(s[field][k]) for s in samples], float)
            require(len(values) >= count and np.isfinite(values).all(), f'ID{i} 标定样本不足')
            return values

        rest = column(empty['rest'], 'ma', 8)
        free = column(empty['motion'], 'ma', 10)
        # 1°/s 低于速度寄存器的一档。用有方向的实际行程和多次位移验证空载收爪。
        positions = np.array([s['position'][k] for s in empty['motion']], float)
        travel = positions[0]-positions[-1]
        expected = math.floor(cfg.opening/(2*TICK_DEG))
        require(np.isfinite(positions).all() and travel >= .8*expected
                and np.count_nonzero(np.diff(positions) < 0) >= 3,
                f'ID{i} 空载实测收爪 {travel:g} tick，预期约 {expected} tick，请检查开合行程')
        onset = [column(t['onset'], 'ma', CONTACT_SAMPLES) for t in trials]
        hold = [column(t['hold'], 'ma', 8) for t in trials]
        lo, hi = result['window']
        local = [s for s in empty['motion'] if lo <= s['opening'] <= hi]
        local_free = column(local, 'ma', 10)
        for t in trials:
            for stage in ('onset', 'hold'):
                samples = t[stage]
                require(all(lo <= s['opening'] <= hi for s in samples),
                        f'ID{i} 接触或保持开度超出试夹范围')
                require(contact_window([s['position'][k] for s in samples],
                                       [s['speed'][k] for s in samples]), f'ID{i} 接触或夹持未停稳')
        baseline = float(np.median(free))
        # 接触须超过整段空载上界。夹稳后仅在标定开度内，以静止和同开度空载上界复核。
        ceiling = float(max(rest.max(), free.max()))
        floor = float(min(v.min() for v in onset))
        hold_ceiling = float(max(rest.max(), local_free.max()))
        hold_floor = float(min(v.min() for v in hold))
        require(max(v.max() for v in onset+hold+[rest, free]) < cfg.claw_trip,
                f'ID{i} 样本达到当前保护值，检查夹持配置')
        require(floor-ceiling >= 2*CURRENT_UNIT_MA-1e-9,
                f'ID{i} 空载上界 {ceiling:.1f} 与接触下界 {floor:.1f} mA 未充分分离，重新标定')
        require(hold_floor-hold_ceiling >= 2*CURRENT_UNIT_MA-1e-9,
                f'ID{i} 同开度空载及静止上界 {hold_ceiling:.1f} 与保持下界 {hold_floor:.1f} mA 未充分分离')
        threshold = (floor+ceiling)/2
        result['sides'].append(dict(id=i, base=baseline, rest=float(np.median(rest)),
                                    noise=float(np.std(free)), ceiling=ceiling,
                                    delta=threshold-baseline, threshold=threshold,
                                    hold_threshold=(hold_floor+hold_ceiling)/2,
                                    hold_ceiling=hold_ceiling, travel_ticks=float(travel)))
    return result


class Halt(Exception):
    """停止任务，仍有可靠通信时继续保持和监测，不能恢复轨迹。"""


def jaw_phase(targets, actual):
    """与公共轮爪相位检查使用相同的有符号误差之和。"""
    return abs(sum(targets[i]-actual[i] for i in PAIR))


@dataclass
class JawFollow:
    """每个开合动作独立计时，两半爪共用进度，等待期间不累积下一步。"""
    scale: float = 1.
    ready: int = 0
    waited: float = 0.

    def hold(self):
        self.scale = 0.
        self.ready = 0

    def observe(self, phase, dt):
        if phase >= JAW_WAIT:
            self.hold()
        if dt <= 0:
            self.ready = 0
            return
        if self.scale == 0:
            self.waited += dt
            self.ready = self.ready+1 if phase <= JAW_RESUME else 0
            if self.ready < JAW_READY_SAMPLES:
                if self.waited >= JAW_WAIT_SECONDS:
                    raise Halt(f'L2 轮爪等待跟随 {JAW_WAIT_SECONDS:g} 秒未恢复，当前相位误差 {phase} tick')
                return
            self.ready = 0
            self.waited = 0.
            self.scale = .25
            return
        # 8、9、10、11 tick 对应 80%、60%、40%、20%。减速立即生效，恢复逐步提速。
        limit = (JAW_WAIT-phase)/(JAW_WAIT-JAW_RESUME+1)
        self.scale = min(1., limit, self.scale+min(dt, FAST_PERIOD))

    def permits(self, targets, actual):
        if jaw_phase(targets, actual) > JAW_WAIT:
            self.hold()
        return self.scale > 0.


def axis_settled(radial, rows, targets):
    """对轴恢复必须同时满足位置与停稳条件，不能只看轮心估计值。"""
    return radial <= AXIS_LIMIT_MM and all(
        abs(rows[i]['position']-targets[i]) <= ARRIVAL_TICKS and rows[i]['velocity'] == 0
        for i in IDS)


def trim_increment(error, used, steps):
    """误差方向为螺杆中心减去轮心。按走过的总路程计量，反向也消耗预算。"""
    distance = float(np.linalg.norm(error))
    if not math.isfinite(distance) or distance <= TRIM_GOAL:
        raise Halt('轴偏补偿输入无效或已在目标区间内')
    if distance > AXIS_LIMIT_MM:
        raise Halt('轴偏超过保护值，禁止横移')
    step = min(distance*TRIM_GAIN, TRIM_STEP, TRIM_BUDGET-used)
    if steps >= TRIM_MAX_STEPS or step <= 1e-6:
        raise Halt('轴偏补偿已达次数或行程上限，请检查夹具对中与支撑')
    return error*(step/distance)


class Controller:
    def __init__(self, cfg, port):
        self.cfg = cfg
        self.home_only = cfg is None
        if self.home_only:
            self.io = HomeHardware(port)
        else:
            cfg.validate()
            self.model = Kinematics()
            self.io = NutHardware(cfg, port)
        self.events, self.commands = queue.Queue(), queue.Queue()
        self.quit, self.abort, self.pause = threading.Event(), threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self.run, name='nut-hardware', daemon=False)
        self.last_ui = time.monotonic()
        self.stage = '初始化'
        self.phase = 0
        self.automatic = False
        self.serial = 0
        self.log = self.joints = self.plan = None
        self.guard = CartCycleGuard()
        self.jaw_follow = None
        self.lifted = self.axial_active = self.gripping = self.stopped = False
        self.turn_zero = None
        self.loss = 0
        self.turn = self.rise = self.sync = 0.
        self.last = self.read_started = self.elapsed = 0.
        self.fast = not self.home_only and cfg.fast
        self.shift = np.zeros(2)
        self.trim_used = 0.
        self.trim_steps = 0

    def is_set(self):
        return (self.quit.is_set() or time.monotonic()-self.last_ui > 2.
                or (self.abort.is_set() and self.stage == '初始化'))

    def report_torque(self, rows):
        """公共初始化进度回调，只显示本轮已读到的目标和反馈。"""
        targets = {i: rows[i]['device_goal'] for i in IDS}
        self.emit('live', joints=joint_diagnostics(rows, targets))

    def emit(self, kind, **info):
        if self.log and kind != 'live':
            self.log.write(json.dumps(dict(time=time.time(), kind=kind, **info),
                                      ensure_ascii=False, default=str)+'\n')
            if kind != 'sample':
                self.log.flush()
        if kind != 'sample':
            self.events.put(dict(kind=kind, **info))

    def state(self, text, actions=(), *, jaws=False):
        self.jaw_follow = JawFollow() if jaws else None
        self.serial += 1
        self.stage = text
        self.elapsed = 0.
        self.emit('state', text=text, actions=actions, serial=self.serial,
                  phase=self.phase, automatic=self.automatic)

    def gate(self, text, *actions):
        self.state(text, actions or ('确认',))
        while True:
            self.cycle()
            try:
                token, cmd = self.commands.get_nowait()
            except queue.Empty:
                continue
            if token == self.serial and cmd in (actions or ('确认',)):
                self.emit('decision', text=f'{text} → {cmd}')
                self.serial += 1
                return cmd

    def begin_phase(self, number, prompt):
        """分步仅允许启动下一段。自动执行仅略过启动步骤，保留实物确认。"""
        self.phase = number
        if number == 1:
            options = (STEPS[0],) if self.cfg.calibrate else (STEPS[0], '自动执行')
            self.automatic = self.gate(prompt, *options) == '自动执行'
        elif not self.automatic:
            self.gate(prompt, STEPS[number-1])

    def sample(self):
        return dict(ma=[round(self.rows[i]['current_raw']*CURRENT_UNIT_MA, 3) for i in PAIR],
                    speed=[self.rows[i]['velocity'] for i in PAIR],
                    position=[self.actual[i] for i in PAIR], opening=self.opening)

    def feedback(self, *, descending=False, axis_wait=False):
        self.rows = self.io.read()
        now = time.monotonic()
        dt, self.last = now-self.last, now
        good = self.guard.observe(now, dt)
        self.actual = {i: r['position'] for i, r in self.rows.items()}
        self.opening = sum(self.actual[i]-self.initial[i] for i in PAIR)*TICK_DEG
        # 只对 L2 动态开度使用本次目标作为相位参考。
        anchors = dict(self.initial)
        anchors.update({i: self.targets[i] for i in PAIR})
        phase = jaw_phase(self.targets, self.actual)
        try:
            check_feedback(self.rows, self.targets, anchors, operating_modes=MODES)
        except RuntimeError as exc:
            if phase > JAW_PHASE_LIMIT:
                # 公共检查先于常规采样，单独保留触发保护的这一帧。
                self.emit('jaw_fault', stage=self.stage, phase_ticks=phase,
                          targets=[self.targets[i] for i in PAIR], **self.sample())
                raise RuntimeError(f'{exc}。L2 开合误差 {phase}/{JAW_PHASE_LIMIT} tick，'
                                   +self.jaw_errors()) from exc
            raise
        for i, r in self.rows.items():
            lo, hi = init.initialization_bounds(i, self.io.initial_rows[i])
            if not lo <= r['position'] <= hi or r['profile_velocity'] != self.io.current_profiles[i]:
                raise RuntimeError(f'ID{i} 位置越限或速度配置发生变化')
            if r['device_goal'] != self.targets[i]:
                raise RuntimeError(f'ID{i} 目标寄存器与已发指令不一致')
        max_open = 0. if self.home_only else self.cfg.opening
        if not -JAW_PHASE_LIMIT*TICK_DEG <= self.opening <= max_open+JAW_PHASE_LIMIT*TICK_DEG:
            raise RuntimeError('L2 实测开度越界')
        data = {}
        if self.plan:
            body, world, margin, residual, tilt = self.plan.estimate(self.actual)
            self.tilt = tilt
            self.height = float(world[1, 2])
            self.axis_error = np.array([self.cfg.x, self.cfg.y])-world[1, :2]
            self.radial = radial = float(np.linalg.norm(self.axis_error))
            if self.turn_zero is not None:
                zero, start = self.turn_zero
                self.turn = (self.actual[WRIST]-zero)*TICK_DEG*(1 if self.cfg.clockwise else -1)
                self.rise = self.height-start
                self.sync = self.rise-self.cfg.pitch*self.turn/360.
            data = dict(body=body.tolist(), margin=margin, residual=residual, tilt=tilt,
                        radial=radial, height=self.height, turn=self.turn, rise=self.rise,
                        axis_error=self.axis_error.tolist(), shift=self.shift.tolist(),
                        trim_steps=self.trim_steps, trim_used=self.trim_used,
                        sync=self.sync, cable=self.cfg.cable(self.actual[WRIST]))
            if not self.stopped:
                if not all(map(math.isfinite, (radial, margin, residual, tilt, self.height, self.sync))):
                    raise Halt('支撑或对轴回算无效')
                if residual > 4 or (self.lifted and margin < MIN_MARGIN):
                    raise Halt('支撑腿位移不一致或重心裕量不足')
                if self.axial_active and (tilt > 1 or abs(self.sync) > SYNC_ERROR
                                          or (radial > AXIS_LIMIT_MM and not descending)):
                    self.emit('notice', text=f'轴偏 {radial:.3f} / {AXIS_LIMIT_MM:g} mm，倾角 {tilt:.3f} / 1°，'
                              f'同步误差 {abs(self.sync):.3f} / {SYNC_ERROR:g} mm（回算 / 上限）')
                    raise Halt('轴线、倾角或旋转升降同步误差超限')
                if self.axial_active and self.height < self.plan.low-SYNC_ERROR:
                    raise Halt('轮心回算高度过低，检查爪尖离地间隙')
                if self.gripping:
                    lo, hi = self.plan.cal['window']
                    weak = any(abs(m) < s['hold_threshold'] for m, s in zip(
                        self.sample()['ma'], self.plan.cal['sides']))
                    self.loss = self.loss+1 if weak else 0
                    if self.loss >= CONTACT_SAMPLES or not lo <= self.opening <= hi:
                        raise Halt('夹持电流下降或开度漂移，疑似夹持丢失')
        waiting = False
        if self.jaw_follow is not None:
            try:
                self.jaw_follow.observe(phase, dt if good and not self.pause.is_set() else 0.)
            except Halt:
                self.emit('notice', text=self.jaw_errors())
                raise
            waiting = self.jaw_follow.scale == 0
            data.update(jaw_phase=phase, jaw_scale=self.jaw_follow.scale,
                        jaw_ready=self.jaw_follow.ready, jaw_wait_s=self.jaw_follow.waited)
        joints = joint_diagnostics(self.rows, self.targets)
        self.joints.record(joints, now, self.stage, self.elapsed, axis_wait or self.pause.is_set(), not good or waiting)
        self.emit('sample', stage=self.stage, **self.sample(), **data)
        self.emit('live', joints=joints, opening=self.opening, read_time=now,
                  target_opening=sum(self.targets[i]-self.initial[i] for i in PAIR)*TICK_DEG, **data)
        return dt if good else 0.

    def jaw_errors(self):
        return '，'.join(f'ID{i} 目标 {self.targets[i]} / 实测 {self.actual[i]} / '
                         f'误差 {self.targets[i]-self.actual[i]:+d} tick' for i in PAIR)

    def read_cycle(self, *, fast=False, descending=False, axis_wait=False):
        due = self.read_started+FAST_PERIOD if fast else self.last+PERIOD
        self.quit.wait(max(0., due-time.monotonic()))
        if self.is_set():
            raise InterruptedError('结束或界面心跳丢失')
        if self.abort.is_set() and not self.stopped:
            raise Halt('人工停止')
        self.read_started = time.monotonic()
        return self.feedback(descending=descending, axis_wait=axis_wait)

    def wait_for_axis(self):
        """只保持已发送目标。不改变轨迹时间，旧的继续请求不能跨越异常帧。"""
        count = 0
        self.serial += 1
        self.emit('axis_wait', serial=self.serial, count=count, radial=self.radial, stage=self.stage)
        while True:
            requested = False
            if count == AXIS_READY_SAMPLES:
                try:
                    requested = self.commands.get_nowait() == (self.serial, '低速继续')
                except queue.Empty:
                    pass
            # 必须在收到请求之后重新组读。倾角、离地高度、电流、通信等仍按原规则中止。
            dt = self.read_cycle(descending=True, axis_wait=True)
            valid = dt > 0 and axis_settled(self.radial, self.rows, self.targets)
            if requested and valid and not self.abort.is_set() and not self.is_set():
                self.pause.clear()
                self.serial += 1
                self.emit('axis_resume', stage=self.stage, elapsed=self.elapsed,
                          radial=self.radial, scale=RESUME_SCALE)
                return
            new_count = min(count+1, AXIS_READY_SAMPLES) if valid else 0
            if new_count != count:
                count = new_count
                self.serial += 1
                self.emit('axis_wait', serial=self.serial, count=count, radial=self.radial, stage=self.stage)

    def cycle(self, *, moving=False, precise=False, descending=False):
        """加快档只在动作及采样时按组读起点计时。慢帧、暂停和延迟恢复不补跑。"""
        while True:
            fast = moving and self.fast and not self.pause.is_set()
            dt = self.read_cycle(fast=fast, descending=descending)
            if descending and self.radial > AXIS_LIMIT_MM:
                self.wait_for_axis()
                return None  # 恢复确认帧不推进轨迹
            if dt and (not self.pause.is_set() or self.stopped):
                return min(dt, FAST_PERIOD if fast and not precise else PERIOD)

    def send(self, targets):
        self.plan.check_ticks(targets)
        if self.is_set():
            raise InterruptedError('结束')
        if self.abort.is_set():
            raise Halt('人工停止')
        if self.pause.is_set():
            return False
        if self.jaw_follow is not None and not self.jaw_follow.permits(targets, self.actual):
            return False
        self.io.send(targets)
        self.targets = dict(targets)
        return True

    def move(self, name, duration, sample, collect=None, *, precise=False, descending=False,
             trim_height=None, lateral=False, progress=smooth, jaws=False):
        self.state(name, jaws=jaws)
        stable = 0
        lag = 0.
        scale = 1.
        trigger = 0
        original_track = self.plan.track
        require(sample(0.) == self.targets, name+' 与前段目标不连续')
        while stable < 3:
            dt = self.cycle(moving=True, precise=precise or collect is not None, descending=descending)
            if dt is None:
                stable, lag, scale, trigger = 0, 0., min(scale, RESUME_SCALE), 0
                continue
            jaw_scale = self.jaw_follow.scale if jaws else 1.
            if not jaw_scale:
                stable = 0
                continue
            if lateral and self.height < self.clear_height:
                raise Halt('横移时轮心回算高度不足，停止补偿')
            if trim_height is not None:
                height = trim_height(progress(self.elapsed/duration))
                clear = min(height, self.height) >= self.clear_height+SYNC_ERROR
                trigger = trigger+1 if clear and self.radial >= TRIM_TRIGGER else 0
                if trigger >= 3:
                    saved = self.elapsed
                    self.correct_axis(height)
                    self.state(name)
                    self.elapsed = saved
                    stable, lag, trigger = 0, 0., 0
                    scale = min(scale, RESUME_SCALE, original_track.duration/self.plan.track.duration)
                    self.emit('notice', text='轴偏已复核，保留补偿量，当前段低速下降')
                    continue
            worst = max(IDS, key=lambda i: abs(self.actual[i]-self.targets[i]))
            error = abs(self.actual[worst]-self.targets[worst])
            blocked_goal = None
            if collect is not None and self.elapsed > 0:
                collect.append(self.sample())
            if self.elapsed >= duration:
                stable = stable+1 if error <= ARRIVAL_TICKS and all(
                    not row['velocity'] for row in self.rows.values()) else 0
            elif error <= ARRIVAL_TICKS:
                t = min(duration, self.elapsed+dt*scale*jaw_scale)
                goal = sample(progress(t/duration))
                lead = max(IDS, key=lambda i: abs(self.actual[i]-goal[i]))
                if abs(self.actual[lead]-goal[lead]) > ARRIVAL_TICKS:
                    worst, blocked_goal = lead, goal[lead]
                elif self.send(goal):
                    self.elapsed = t
                    lag = 0.
                    continue
            lag += dt
            if lag > 6 and stable < 3:
                reason = '跟随超时'
                if blocked_goal is not None:
                    reason = '下一步目标超前，等待超时'
                elif self.elapsed >= duration and error <= ARRIVAL_TICKS:
                    reason = '未连续三轮停稳'
                    if not stable:
                        worst = max(IDS, key=lambda i: abs(self.rows[i]['velocity']))
                leg, side, joint = JOINT_NAMES[worst]
                target = self.targets[worst] if blocked_goal is None else blocked_goal
                actual = self.actual[worst]
                label = '目标' if blocked_goal is None else '下一目标（未发送）'
                self.emit('notice', text=(
                    f'{side}腿 {leg} {joint}（ID{worst}）  {label} {target}，实测 {actual}，'
                    f'误差 {target-actual:+d} tick（要求 ≤{ARRIVAL_TICKS} tick），'
                    f'速度读数 {self.rows[worst]["velocity"]}'))
                raise Halt(f'{name} {reason}')

    def follow(self, path, reverse=False, wrist=None):
        def sample(u):
            ticks = path.at(1-u if reverse else u)
            if wrist is not None:
                ticks[WRIST] = wrist
            return ticks
        duration, progress = travel_timing(path.duration, self.fast and path is not self.plan.trial)
        self.move(('④ 返回 · ' if reverse else '① ')+path.name, duration, sample, progress=progress)

    def single(self, name, changes, collect=None):
        before = dict(self.targets)
        delta = {i: t-before[i] for i, t in changes.items()}
        travel = max(map(abs, delta.values()))*TICK_DEG
        progress = smooth
        if self.fast and set(delta) == set(PAIR) and travel >= 3.:
            # 仅长行程使用匀速段。低位松爪和空载标定仍按原低速峰值。
            free = (self.command_height == HIGH and self.height >= self.clear_height
                    and collect is None and not self.gripping)
            speed = self.plan.free_jaw_speed if free else min(self.plan.rates[IDS.index(i)] for i in PAIR)
            progress = jaw_progress
            duration = travel/(speed*(1.-JAW_RAMP))
        else:
            duration = max(.6, max(abs(v)*TICK_DEG*SMOOTH_PEAK/self.plan.rates[IDS.index(i)]
                                    for i, v in delta.items()))
            if self.fast and set(delta) == {WRIST} and not self.gripping and self.command_height == HIGH:
                duration, progress = travel_timing(duration, self.height >= self.clear_height)
        def sample(u):
            return {**before, **{i: before[i]+round(v*u) for i, v in delta.items()}}
        self.move(name, duration, sample, collect, precise=self.command_height < HIGH,
                  progress=progress, jaws=set(delta) == set(PAIR))

    def jaws(self, ticks):
        return {i: self.initial[i]+ticks for i in PAIR}

    @property
    def clear_height(self):
        return self.cfg.top+self.plan.radius+self.cfg.clearance

    def settled_axis_error(self):
        """冻结下降，取连续停稳帧的有符号中值，摩擦或量化抖动不直接变成指令。"""
        values = []
        elapsed = 0.
        while len(values) < AXIS_READY_SAMPLES:
            dt = self.read_cycle(descending=True)
            if self.radial > AXIS_LIMIT_MM:
                self.wait_for_axis()
                values.clear()
                continue
            if self.pause.is_set() or not dt:
                values.clear()
                continue
            elapsed += dt
            if elapsed > 6:
                raise Halt('轴偏补偿等待停稳超时')
            if not axis_settled(self.radial, self.rows, self.targets):
                values.clear()
                continue
            values.append(self.axis_error)
        return np.median(values, axis=0)

    def shift_support(self, height, shift, track, *, restoring=False):
        """原地平移三条支撑腿的机身端，L2 和全部轮爪、J4 目标保持不动。"""
        before = dict(self.targets)
        jaws = {i: before[i] for i in PAIR}
        target = self.plan.axial(height, before[WRIST], jaws, track=track)
        require(all(target[i] == before[i] for i in IDS if i not in SUPPORT_JOINTS),
                '补偿目标会改变非支撑关节，禁止横移')
        delta = {i: target[i]-before[i] for i in SUPPORT_JOINTS}
        require(any(delta.values()), '补偿量小于编码器分辨率')
        initial = self.shift.copy()
        length = float(np.linalg.norm(shift-initial))
        duration = SMOOTH_PEAK*max(length/TRIM_SPEED, max(
            abs(v)*TICK_DEG/self.plan.rates[IDS.index(i)] for i, v in delta.items()))

        def sample(u):
            ticks = {**before, **{i: before[i]+round(u*v) for i, v in delta.items()}}
            self.plan.check_axial(ticks, height, initial+u*(shift-initial))
            return ticks

        # 先核对量化过渡，再逐帧检查实际下发的中间目标。
        for u in np.linspace(0., 1., 2*max(map(abs, delta.values()))+1):
            sample(u)
        label = '④ 高位平滑撤销水平补偿' if restoring else f'② 轴偏自动补偿 · 第 {self.trim_steps+1} 次'
        self.move(label, duration, sample, precise=True, descending=not restoring, lateral=True)
        self.plan.track = track
        self.shift = shift
        if not restoring:
            self.trim_steps += 1
            self.trim_used += length
        self.emit('trim', stage=label, shift=shift.tolist(), trim_steps=self.trim_steps,
                  trim_used=self.trim_used, height=height, restoring=restoring)

    def correct_axis(self, height):
        self.state('② 保持下降高度，复核轴偏')
        error = self.settled_axis_error()
        distance = float(np.linalg.norm(error))
        if distance < TRIM_TRIGGER:
            return
        while distance > TRIM_GOAL:
            step = trim_increment(error, self.trim_used, self.trim_steps)
            shift = self.shift+step
            self.state('② 正在预检补偿后的升降和撤离路径')
            track = self.checked_compute(lambda: self.plan.axial_track(shift), descending=True)
            # 解算期间始终组读；移动前拒绝已失效的方向或没有净空的目标。
            fresh = self.settled_axis_error()
            baseline = float(np.linalg.norm(fresh))
            if baseline <= TRIM_GOAL:
                return
            require(min(height, self.height) >= self.clear_height+SYNC_ERROR,
                    '杆顶净空不足，禁止水平补偿')
            require(np.linalg.norm(fresh-step) < baseline and np.linalg.norm(fresh-error) < TRIM_STEP,
                    '补偿方向或幅值已变化，请检查支撑和对中')
            self.shift_support(height, shift, track)
            error = self.settled_axis_error()
            distance = float(np.linalg.norm(error))
            self.emit('notice', text=f'第 {self.trim_steps} 次补偿，轴偏 {baseline:.3f} → {distance:.3f} mm')
            if distance >= baseline:
                raise Halt('补偿后轴偏未减小，禁止继续补偿，请检查支撑、滑移和实物对中')

    def vertical(self, name, end, turn=False):
        start = self.command_height
        wrist = self.targets[WRIST]
        jaws = {i: self.targets[i] for i in PAIR}
        delta = self.plan.end-wrist if turn else 0
        duration = max(.6, abs(end-start)/(HIGH-self.plan.low)*self.plan.track.duration,
                       abs(delta)*TICK_DEG*SMOOTH_PEAK/self.plan.speed if turn else 0.)
        if self.plan.low_mode and min(start, end) < NORMAL_LOW:
            duration = max(duration, SMOOTH_PEAK*abs(end-start)/2.)  # 低位峰值不超过 2 mm/s
        def sample(u):
            return self.plan.axial(start+(end-start)*u, wrist+round(delta*u), jaws)
        descending = (self.phase == 2 and self.axial_active and end < start and not turn
                      and not self.gripping and self.turn_zero is None
                      and jaws == self.jaws(self.plan.open_ticks))
        # 仅整段张爪下降或撤离使用匀速段，所有点动及带载同步拧转保留原曲线。
        travel = (self.fast and not turn and not self.gripping and abs(end-start) > 10.
                  and jaws == self.jaws(self.plan.open_ticks))
        duration, progress = travel_timing(duration, travel)
        self.move(name, duration, sample, precise=True, descending=descending, progress=progress,
                  trim_height=(lambda u: start+(end-start)*u) if descending and self.cfg.auto_trim else None)
        self.command_height = end
        if abs(self.height-end) > SYNC_ERROR:
            raise Halt(name+' 轮心高度未到位')

    def samples(self, count):
        values = []
        for _ in range(count):
            self.cycle(moving=True, precise=True)
            values.append(self.sample())
        return values

    def measure(self):
        """仅在开爪、螺杆上方净空满足时空载采样。每次试夹单独人工点动。"""
        self.gate('② 确认爪下方空载且无干涉，采集静止与空载收爪电流', '空载采集')
        empty = dict(rest=self.samples(12), motion=[])
        self.single('② 空载低速收爪', self.jaws(0), empty['motion'])
        self.single('② 重新张开', self.jaws(self.plan.open_ticks))
        self.gate('② 确认中心孔与螺杆同轴，爪口跨过两端凸臂，台阶能避开横臂后再下降')
        self.vertical('② 下降至杆顶上方等候点动' if self.plan.low_mode else '② 下降至试夹候选高度',
                      self.plan.height)
        trials, last_step, history = [], [], [0]
        while len(trials) < 2:
            opened = all(self.targets[i] == self.initial[i]+self.plan.open_ticks for i in PAIR)
            jogs = jog_targets(self.command_height, self.plan.low, self.plan.max_height,
                               self.plan.low_mode) if opened else {}
            can_grip = not self.plan.low_mode or self.command_height <= self.cfg.z+self.plan.radius
            jaw_actions = jaw_jog_actions(self.plan.open_ticks, history) if can_grip else {}
            choices = list(jaw_actions)
            if opened:
                choices.extend(jogs)
                choices.append('放弃并撤离')
            else:
                choices.append('重新张开')
                if len(last_step) >= CONTACT_SAMPLES:
                    choices.append('记录接触')
            prompt = (f'② 第 {len(trials)+1} 次试夹，轮心目标 {self.command_height:.1f} mm，'
                      f'下限 {self.plan.low:g} mm。')
            if opened:
                if '下移 1 mm' not in jogs:
                    prompt += '已到下限，够不到请撤离。'
                elif self.plan.low_mode and '下移 5 mm' not in jogs:
                    prompt += '接近下限，仅可下移 1 mm，请先看爪尖间隙。'
                else:
                    prompt += '先观察爪尖和横臂间隙，再点动。'
            elif last_step:
                prompt += '确认台阶贴合、两端夹稳且未顶住横臂后记录。'
            else:
                prompt += '已张爪，请重新点动收爪后再记录接触。'
            cmd = self.gate(prompt, *choices)
            if cmd == '放弃并撤离':
                self.emit('notice', text='本次未保存标定，保持张爪等待撤离')
                return
            if cmd in jogs:
                self.vertical(f'② 开爪微调 · {cmd} 至 {jogs[cmd]:g} mm', jogs[cmd])
                history = [0]
                last_step = []
            elif cmd == '重新张开':
                self.single('② 张开', self.jaws(self.plan.open_ticks))
                history = [0]
                last_step = []
            elif cmd in jaw_actions:
                index = jaw_actions[cmd]
                closing = index > history[-1]
                ticks = jaw_jog_ticks(self.plan.open_ticks, index)
                last_step = []
                self.single(f'② {cmd}', self.jaws(ticks), last_step if closing else None)
                if cmd.startswith('撤回'):
                    history.pop()
                else:
                    history.append(index)
            elif cmd == '记录接触':
                self.state('② 记录接触及保持电流')
                trials.append(dict(height=self.height, command_height=self.command_height,
                                   targets=[self.targets[i] for i in PAIR],
                                   position=[self.actual[i] for i in PAIR],
                                   radial=self.radial, tilt=self.tilt,
                                   opening=self.opening, approach=last_step,
                                   onset=last_step[-CONTACT_SAMPLES:], hold=self.samples(12)))
                self.emit('trial', number=len(trials), trial=trials[-1])
                self.single('② 释放样件', self.jaws(self.plan.open_ticks))
                history = [0]
                last_step = []
        try:
            result = calibrate(empty, trials, self.cfg)
        except ValueError as exc:
            self.emit('rejected', text=str(exc), empty=empty, trials=trials)
            # 同一工件的新样本与空载重叠时，旧结果不可再用于自动夹持。
            if CALIBRATION.exists():
                old = json.loads(CALIBRATION.read_text(encoding='utf-8'))
                if old.get('signature') == self.plan.signature:
                    self.save_calibration(dict(old, result=None, rejection=str(exc)))
            self.gate(f'标定不通过，{exc}。当前已张爪，请确认撤离', '撤离')
            return
        data = dict(signature=self.plan.signature, empty=empty, trials=trials, result=result,
                    wrist_phase=(self.plan.align-self.initial[WRIST]) % 4096,
                    settings={k: v for k, v in asdict(self.cfg).items()
                              if k not in ('pitch', 'turns', 'speed', 'remaining', 'clockwise', 'calibrate')})
        msg = '，'.join(f'ID{s["id"]} 接触 {s["threshold"]:.2f}、保持 {s["hold_threshold"]:.2f} mA'
                       for s in result['sides'])
        self.gate(f'实测 {msg}，偏距 {result["offset"]:.1f} mm。保存后撤回，本轮不拧转', '保存标定')
        self.save_calibration(data)
        self.emit('calibration', result=result, text=f'已保存 {msg}')

    @staticmethod
    def save_calibration(data):
        tmp = CALIBRATION.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        tmp.replace(CALIBRATION)

    def grip(self):
        self.state('② 低速收爪，分别检测两侧接触', jaws=True)
        windows = [[], []]
        contact = [False, False]
        lo, hi = self.plan.cal['window']
        elapsed = progress = 0.
        # 每侧最多约 1°/s，检测到电流上升即冻结该侧，避免在消抖期间继续挤压。
        while not all(contact):
            dt = self.cycle(moving=True, precise=True)
            elapsed += dt
            if elapsed > self.cfg.opening+8 or self.opening < lo:
                raise Halt('夹持超时或小于有效开度仍未双侧接触')
            # 等待时仍逐帧判定接触和失夹，只冻结新目标，不积攒补发步数。
            if self.jaw_follow.scale:
                progress += dt*self.jaw_follow.scale/TICK_DEG
            else:
                progress = 0.
            step = min(1, int(progress))
            progress -= step
            goal = dict(self.targets)
            for k, i in enumerate(PAIR):
                side = self.plan.cal['sides'][k]
                ma = abs(self.rows[i]['current_raw'])*CURRENT_UNIT_MA
                if contact[k]:
                    if ma < side['hold_threshold'] or self.opening > hi:
                        raise Halt(f'ID{i} 单侧夹持电流或开度异常')
                elif ma >= side['threshold']:
                    if self.opening > hi:
                        raise Halt(f'ID{i} 在有效开度前提前受阻')
                    windows[k].append((self.actual[i], self.rows[i]['velocity']))
                    windows[k] = windows[k][-CONTACT_SAMPLES:]
                    contact[k] = contact_window(*zip(*windows[k]))
                else:
                    windows[k].clear()
                    if abs(goal[i]-self.actual[i]) <= 3:
                        goal[i] -= step
            if abs((goal[PAIR[0]]-self.initial[PAIR[0]])-(goal[PAIR[1]]-self.initial[PAIR[1]])) > 8:
                raise Halt('单侧接触后补偿超过 8 tick')
            if sum(goal[i]-self.initial[i] for i in PAIR)*TICK_DEG < lo:
                raise Halt('收爪目标达到实测开度下界，未确认双侧接触')
            self.send(goal)
        self.gripping = True
        self.gate('② 双侧接触。目视确认台阶已贴合缺口、无顶爪，再核对转向与剩余行程', '确认夹牢')

    def execute(self):
        p = self.plan
        self.begin_phase(1, f'预检通过，后移 {-p.offset[0]:.1f} / 右移 {-p.offset[1]:.1f} mm，'
                           f'裕量 {p.margin:.1f} mm。确认四足着地及外部防倾支撑后启动')
        for path in p.prep:
            self.follow(path)
        self.gate('① 确认三腿支撑、重心和防倾装置，允许试抬 L2', '试抬')
        self.lifted = True
        self.follow(p.trial)
        self.gate('① 已试抬，确认平稳且摆动区无干涉')
        self.follow(p.lift)
        self.follow(p.swing)
        self.command_height = HIGH
        self.axial_active = True
        if self.height < self.cfg.top+self.cfg.clearance+p.radius:
            raise Halt('回算高度未满足杆顶净空')
        self.single('① 对准十字螺母的两个相对凸臂', {WRIST: p.align})
        self.single('① 张开轮爪', self.jaws(p.open_ticks))
        if self.cfg.calibrate:
            self.begin_phase(2, '张爪到位。启动第二步后先空载采集，再手动试夹')
            self.measure()
            self.begin_phase(4, '试夹结束，已张爪。标定不拧转，直接进入复位')
        else:
            self.gate('① 确认螺杆居中，夹爪对准试夹时的两个凸臂，台阶有下降净空')
            self.begin_phase(2, '已确认对位。启动第二步，竖直下降并检测接触')
            self.vertical('② 竖直下降', p.height)
            self.grip()
            self.begin_phase(3, '已确认夹牢。启动第三步，同步旋转上升')
            # 人工确认后再用新回读核实夹持，避免在失夹消抖期间发出旋转目标。
            for _ in range(CONTACT_SAMPLES):
                self.cycle(moving=True, precise=True)
                if self.loss:
                    raise Halt('拧转前双侧保持电流不足，请检查台阶贴合及夹持状态')
            self.turn_zero = self.actual[WRIST], self.height
            self.vertical('③ 同步拧转上升', p.height+self.cfg.rise, True)
            if abs(self.turn-abs(self.cfg.rotation)) > 17*TICK_DEG:
                raise Halt('转角未到位')
            self.gate('④ 已停止。确认螺母仍留在杆上并可自行保持', '确认松爪')
            self.begin_phase(4, '已确认可松爪。启动第四步，松爪并撤回')
            self.gripping = False
            self.turn_zero = None
            self.single('④ 松爪', self.jaws(p.open_ticks))
        self.gate('④ 确认已松开且无挂卡，允许上提')
        self.vertical('④ 竖直撤离', HIGH)
        if self.height < self.cfg.top+self.cfg.clearance+p.radius:
            raise Halt('撤离高度未满足杆顶净空')
        self.gate('④ 确认整个爪已高于杆顶，可以闭爪并侧撤')
        if np.any(self.shift):
            self.shift_support(HIGH, np.zeros(2), p.nominal_track, restoring=True)
        self.axial_active = False
        self.single('④ 高位闭爪', self.jaws(0))
        self.follow(p.swing, reverse=True, wrist=self.targets[WRIST])
        self.single('④ 离开杆后按原始圈数回腕', {WRIST: self.initial[WRIST]})
        self.follow(p.lift, reverse=True)
        self.follow(p.trial, reverse=True)
        self.gate('④ 确认 L2 已可靠着地，允许回中')
        self.lifted = False
        for path in reversed(p.prep):
            self.follow(path, reverse=True)
        self.state('动作结束，四足回中，保持 24 台力矩。支撑后卸力退出')
        self.stopped = True

    def checked_compute(self, build, *, descending=False):
        """后台求解时由串口线程保持监测，不占用通信看门狗的时限。"""
        result = queue.Queue()

        def compute():
            try:
                result.put(build())
            except Exception as exc:
                result.put(exc)

        threading.Thread(target=compute, daemon=True).start()
        while True:
            self.cycle(descending=descending)
            try:
                plan = result.get_nowait()
            except queue.Empty:
                continue
            if isinstance(plan, Exception):
                raise Halt(f'预检失败，{plan}')
            return plan

    def preflight(self):
        self.state('正在预检全程，请等待')
        self.plan = plan = self.checked_compute(lambda: Plan(
            self.cfg, self.model, self.initial, self.io.initial_rows, self.io.current_profiles))
        self.emit('plan', feet=plan.feet.tolist(), offset=plan.offset.tolist(),
                  margin=plan.margin, height=plan.height, calibration=plan.cal,
                  low=plan.low, low_mode=plan.low_mode,
                  align=plan.align, end=plan.end, speed=plan.speed)

    def run(self):
        failed = []
        try:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            stem = OUTPUT / f'hardware_{time.time_ns()}'
            self.log = AsyncTextLog(stem.with_suffix('.events.log'))
            self.joints = JointRecorder(stem.with_suffix('.joints.csv'))
            self.emit('config', setup=None if self.home_only else asdict(self.cfg),
                      home_only=self.home_only, port=self.io.port, modes=MODES)
            self.initial = self.io.initialize(self)
            self.targets = dict(self.initial)
            self.read_started = self.last = time.monotonic()
            if self.home_only:
                self.cycle()
                worst = max(abs(self.actual[i]-self.initial[i]) for i in IDS)
                if worst > ARRIVAL_TICKS or any(abs(r['velocity']) > 1 for r in self.rows.values()):
                    raise RuntimeError(f'零位复核未通过，最大位置误差 {worst} tick 或仍在运动')
                self.stopped = True
                self.stage = '零位保持'
                self.emit('homed', worst=worst, initial=self.initial)
            else:
                self.emit('initialized', initial=self.initial, devices=self.io.initial_rows)
                try:
                    self.preflight()
                    self.execute()
                except (Halt, ValueError) as exc:
                    self.stopped = True
                    self.state(f'已停止，保持最后目标，禁止续跑。{exc}。请承托后卸力')
            while True:
                self.cycle()
        except InterruptedError as exc:
            self.emit('notice', text=str(exc))
        except Exception as exc:
            self.events.put(dict(kind='error', text=str(exc)))
            if self.log:
                self.emit('error', text=str(exc), trace=traceback.format_exc(),
                          communication=self.io.last_read_failure)
        finally:
            try:
                failed = self.io.close()
            except Exception as exc:
                failed = list(IDS)
                self.events.put(dict(kind='error', text=f'卸力清理异常，{exc}'))
            for logger in (self.joints, self.log):
                if logger:
                    try:
                        logger.close()
                    except Exception as exc:
                        self.events.put(dict(kind='error', text=f'日志关闭异常，{exc}'))
            self.events.put(dict(kind='released', failed=failed, changed=self.io.mutated))
