"""|sin| 对角步态实机规划。导入不连接串口，复用公共初始化与现有监控循环。"""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline

import initialize_robot as init
from cart_motion import (CartController, Stage, IDS, ROOT, TICK_DEG,
                         JOINT_SPEED, JOINT_ACCEL, HALF_SPEED, derivative_max)

# 本任务显式指定；不继承上一次任务或公共初始化默认模式。
GAIT_SPEED_SCALE = 3.0
GAIT_OPERATING_MODES = {i: (3 if i in init.POSITION_MODE_IDS else 4) for i in IDS}
DEFAULTS = dict(stride_mm=80., lift_mm=20., crouch_mm=20., cycles=1,
                period_s=2., prep_s=1.5, dt_s=.02, overlap=.05, prep_lift_mm=2.)


def validate_config(config):
    if set(config) != set(DEFAULTS):
        raise ValueError('步态参数字段不完整或包含未知字段')
    ranges = dict(stride_mm=(10, 400), lift_mm=(0, 80), crouch_mm=(8, 80),
                  cycles=(1, 20), period_s=(.5, 30), prep_s=(.5, 10),
                  dt_s=(.005, .1), overlap=(0, .2), prep_lift_mm=(0, 10))
    for key, (lo, hi) in ranges.items():
        value = float(config[key])
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'{key} 必须在 {lo}～{hi} 范围内')
    if int(config['cycles']) != config['cycles']:
        raise ValueError('周期数必须是整数')
    for key in ('period_s', 'prep_s'):
        if abs(config[key]/config['dt_s']-round(config[key]/config['dt_s'])) > 1e-8:
            raise ValueError(f'{key} 必须是采样间隔的整数倍')
    if config['period_s']/config['dt_s']*(.5-config['overlap']) < 4:
        raise ValueError('摆动相至少需要4个采样间隔')
    if config['prep_s']/config['dt_s'] < 4:
        raise ValueError('起步过渡至少需要4个采样间隔')
    count = (2*config['prep_s']+config['cycles']*config['period_s'])/config['dt_s']+1
    if count > 12001:
        raise ValueError('单次步态最多12001个规划点，请减少周期数或增大采样间隔')


def foot_path(config, nominal):
    """与 MATLAB plan_diagonal_gait 相同的机身坐标轮心轨迹；返回含端点数组。"""
    validate_config(config)
    c = config
    nc, np_ = round(c['period_s']/c['dt_s']), round(c['prep_s']/c['dt_s'])
    cycles = int(c['cycles'])
    offsets = np.array([0., .5, .5, 0.])
    h = (.5+c['overlap'])*c['stride_mm']/2

    def relative(phase):
        p = (phase+offsets) % 1
        swing = p < .5-c['overlap']
        swing_s = p/(.5-c['overlap'])
        support_s = (p-(.5-c['overlap']))/(.5+c['overlap'])
        shape = (1+(.5-c['overlap'])/(.5+c['overlap']))/(2*math.pi)
        x = np.where(swing, -h+2*h*(swing_s-shape*np.sin(2*math.pi*swing_s)),
                     h-2*h*support_s)
        z = c['crouch_mm']+np.where(swing, c['lift_mm']*abs(np.sin(math.pi*swing_s)), 0.)
        return x, z

    x0, _ = relative(0.)
    points = []
    for index in range(2*np_+cycles*nc+1):
        target = np.array(nominal, dtype=float, copy=True)
        if index < np_ or index >= np_+cycles*nc:
            s = index/np_ if index < np_ else 1-(index-np_-cycles*nc)/np_
            blend = 10*s**3-15*s**4+6*s**5
            target[:, 0] += x0*blend
            target[:, 2] += c['crouch_mm']*blend+c['prep_lift_mm']*math.sin(math.pi*s)**2
        else:
            x, z = relative(((index-np_) % nc)/nc)
            target[:, 0] += x
            target[:, 2] += z
        points.append(target)
    return np.asarray(points), (np_, np_+cycles*nc)


def build_gait_plan(config, initial, rows, model):
    """只做数学预检。限位必须由调用方传入本次实机回读，不读取仿真限位。"""
    validate_config(config)
    q0 = model.angles(initial)
    if np.max(abs(q0[:, :3])) > 1e-8:
        raise ValueError('步态必须先完成公共初始化，J1～J3处于机械零位')
    if any(rows[i]['mode'] != GAIT_OPERATING_MODES[i] for i in IDS):
        raise ValueError('步态设备模式与任务模式表不一致')
    bounds = {i: init.initialization_bounds(i, rows[i]) for i in IDS}
    for i in IDS:
        if not bounds[i][0] <= initial[i] <= bounds[i][1]:
            raise ValueError(f'ID{i}初始化目标超出本次设备坐标限位')
    closed_initial = dict(initial)
    initial = dict(initial)
    # 正位两侧编码器同增代表对称张开；向下取整避免量化超出110度。
    half_ticks = math.floor(55 / TICK_DEG)
    for i in init.WHEEL_IDS:
        initial[i] += half_ticks
        if not bounds[i][0] <= initial[i] <= bounds[i][1]:
            raise ValueError(f'ID{i}正位开爪目标超出本次设备坐标限位')
    nominal = np.array([model.fk(k, q) for k, q in enumerate(q0)])
    points, cuts = foot_path(config, nominal)
    joints = np.zeros((len(points), 4, 4))
    for k, ids in enumerate(init.LEGS.values()):
        lower, upper = np.sort((np.array([bounds[i] for i in ids])-model.zero[k, :, None])*model.encoder_sign[k, :, None], axis=1).T*TICK_DEG
        joints[:, k, :] = model.ik_path(k, points[:, k, :], q0[k], lower, upper)

    values = np.tile([initial[i] for i in IDS], (len(points), 1)).astype(float)
    for k, ids in enumerate(init.LEGS.values()):
        for j, i in enumerate(ids[:3]):
            values[:, IDS.index(i)] = model.zero[k, j]+model.encoder_sign[k, j]*joints[:, k, j]/TICK_DEG
    # J4及8个半爪全程保持正位张开后的连续编码器值，不取模、不滚动。
    values[0] = values[-1] = [initial[i] for i in IDS]
    stages = []
    # 八个半爪共享时间参数；任意一腿跟随等待会冻结整个阶段。
    goal = dict(initial)
    curves, duration = [], 1.
    for i in IDS:
        curve = CubicHermiteSpline([0., 1.], [closed_initial[i], goal[i]], [0., 0.])
        duration = max(duration, derivative_max(curve, 1)*TICK_DEG/HALF_SPEED,
                       math.sqrt(derivative_max(curve, 2)*TICK_DEG/(JOINT_ACCEL*.5)))
        curves.append(curve)
    stages.append(Stage('四腿同步正位左右各张开55°（2倍速）', 'open', -1, curves,
                        duration*1.05/2., goal, tuple(init.WHEEL_IDS), tcp_goal=nominal.copy()))
    for name, start, end in zip(('起步下蹲与足端过渡', '|sin| 对角交替步态', '收尾返回机械零位'),
                                (0, *cuts), (*cuts, len(points)-1)):
        samples = values[start:end+1]
        u = np.linspace(0., 1., len(samples))
        curves, duration = [], (end-start)*config['dt_s']
        for col, i in enumerate(IDS):
            slopes = PchipInterpolator(u, samples[:, col]).derivative()(u)
            slopes[0] = slopes[-1] = 0.
            curve = CubicHermiteSpline(u, samples[:, col], slopes)
            # 检查连续多项式的全部极值；不能只检查离散节点。
            roots = curve.derivative().roots(extrapolate=False)
            at = np.r_[u, roots[np.isfinite(roots) & (roots >= 0) & (roots <= 1)]]
            lo, hi = bounds[i]
            if np.min(curve(at)) < lo-1e-7 or np.max(curve(at)) > hi+1e-7:
                raise ValueError(f'{name} ID{i}插值曲线越过设备限位')
            duration = max(duration, derivative_max(curve, 1)*TICK_DEG/JOINT_SPEED,
                           math.sqrt(derivative_max(curve, 2)*TICK_DEG/(JOINT_ACCEL*.5)))
            curves.append(curve)
        active = tuple(i for col, i in enumerate(IDS) if np.ptp(samples[:, col]) > 1e-8)
        goal = {i: int(round(samples[-1, col])) for col, i in enumerate(IDS)}
        stage = Stage(name, 'gait', -1, curves, duration*1.05/GAIT_SPEED_SCALE, goal, active,
                      tcp_goal=points[end].copy())
        # 节点及中点验证量化后的FK；这是离散几何预检，不是接触/稳定性验证。
        for t in np.linspace(0., 1., 2*len(samples)-1):
            target = stage.sample(t*stage.duration)
            if any(not bounds[i][0] <= target[i] <= bounds[i][1] for i in IDS):
                raise ValueError(f'{name}编码器量化目标超限')
            q = model.angles(target)
            location = t*(len(samples)-1)
            left = min(int(location), len(samples)-2)
            desired = ((1-(location-left))*points[start+left]
                       +(location-left)*points[start+left+1])
            for k in range(4):
                if np.linalg.norm(model.fk(k, q[k])-desired[k]) > 1.:
                    raise ValueError(f'{name} L{k+1}插值/量化偏离轮心路径超过1 mm')
        stages.append(stage)
    return stages


class GaitController(CartController):
    max_opening_deg = 110.
    motion_speed_scale = GAIT_SPEED_SCALE
    output_dir = ROOT / 'matlab_sim/output/diagonal_gait'
    task_name = '对角步态'
    ready_text = '初始化与全路径预检完成，24舵机保持。放稳后点击“开始步态”。'
    done_text = '步态指令完成，腿部已返回初始目标、轮爪保持110°张开，24舵机保持；实际行走距离未测量'

    def __init__(self, config, port=init.DEFAULT_PORT, baud=1000000):
        validate_config(config)
        super().__init__(config, port, baud)
        self.io.operating_modes = dict(GAIT_OPERATING_MODES)
        self.io.wheel_profile_speed = 2.*HALF_SPEED

    def make_plan(self, initial):
        return build_gait_plan(self.config, initial, self.io.initial_rows, self.model)

    def endpoint_status(self, stage, rows):
        q = self.model.angles({i: rows[i]['position'] for i in IDS})
        points = np.array([self.model.fk(k, q[k]) for k in range(4)])
        errors = np.linalg.norm(points-stage.tcp_goal, axis=1)
        return dict(ok=bool(np.all(errors <= 3.)), error_mm=float(np.max(errors)),
                    errors_mm=errors.tolist(), tolerance_mm=3., capture_ok=True,
                    actual_mm=points.tolist(), target_mm=np.asarray(stage.tcp_goal).tolist())

    def check(self, rows, targets, initial, stage):
        super().check(rows, targets, initial, stage)
