"""沿+X的对角短步实机规划。导入不连接串口，复用公共初始化与监控循环。"""
import math

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline

import initialize_robot as init
from cart_motion import (CartController, Stage, IDS, ROOT, TICK_DEG,
                         JOINT_SPEED, JOINT_ACCEL, HALF_SPEED, derivative_max,
                         CART_POSITION_TOLERANCE_TICKS, OPEN_PHASE_LEAD_TICKS,
                         OPEN_PHASE_TOLERANCE_TICKS, opening_phase_error)

# 本任务显式指定；不继承上一次任务或公共初始化默认模式。
GAIT_SPEED_SCALE = 3.0
GAIT_OPERATING_MODES = {i: (3 if i in init.POSITION_MODE_IDS else 4) for i in IDS}
DEFAULTS = dict(stride_mm=20., lift_mm=50., crouch_mm=0., cycles=1,
                period_s=2., prep_s=1.5, dt_s=.02)
DIAGONAL_PAIRS = ((0, 3), (1, 2))  # L1/L4、L2/L3；与共享leg_order一致。
AUTO_CROUCH_MAX_MM = 20
OPEN_TAIL_TICKS = 4  # 每半爪剩余≤0.352°时才评估有条件的开爪收尾。


def validate_config(config):
    if set(config) != set(DEFAULTS):
        raise ValueError('步态参数字段不完整或包含未知字段')
    ranges = dict(stride_mm=(10, 400), lift_mm=(0, 80), crouch_mm=(0, 80),
                  cycles=(1, 20), period_s=(.5, 30), prep_s=(.5, 10),
                  dt_s=(.005, .1))
    for key, (lo, hi) in ranges.items():
        value = float(config[key])
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'{key} 必须在 {lo}～{hi} 范围内')
    if int(config['cycles']) != config['cycles']:
        raise ValueError('周期数必须是整数')
    for key in ('period_s', 'prep_s'):
        if abs(config[key]/config['dt_s']-round(config[key]/config['dt_s'])) > 1e-8:
            raise ValueError(f'{key} 必须是采样间隔的整数倍')
    half_samples = config['period_s']/(2*config['dt_s'])
    if abs(half_samples-round(half_samples)) > 1e-8 or half_samples < 4:
        raise ValueError('每个对角相必须包含至少4个整数采样间隔')
    if config['prep_s']/config['dt_s'] < 4:
        raise ValueError('起步过渡至少需要4个采样间隔')
    count = (config['prep_s']+config['cycles']*config['period_s'])/config['dt_s']+1
    if count > 12001:
        raise ValueError('单次步态最多12001个规划点，请减少周期数或增大采样间隔')


def smooth_step(u):
    """起终点速度和加速度为零的共同相位进度。"""
    return u**3*(10+u*(-15+6*u))


def foot_path(config, nominal):
    """机身坐标轮心轨迹及各相边界；此处crouch_mm必须已解析为具体值。

    stride_mm是每只脚相邻两次落点的地面前进量。每半周期机身理想前进
    stride/2，摆动脚在地面坐标前进stride，支撑脚保持地面坐标不变。
    Y始终保留原左右间距。最终保持步态站姿，不全机回零或复位落脚点。
    这只是无滑移假设下的轮心几何；没有机身定位或爪尖接触闭环。
    """
    validate_config(config)
    c = config
    nh = round(c['period_s']/(2*c['dt_s']))
    np_ = round(c['prep_s']/c['dt_s'])
    points = []
    for u in np.linspace(0., 1., np_+1):
        target = np.array(nominal, dtype=float, copy=True)
        target[:, 2] += c['crouch_mm']*smooth_step(u)
        points.append(target)
    cuts = [np_]
    ground_x = np.zeros(4)
    body_x = 0.
    for phase in range(2*int(c['cycles'])):
        swing = list(DIAGONAL_PAIRS[phase % 2])
        for u in np.linspace(0., 1., nh+1)[1:]:
            blend = smooth_step(u)
            target = np.array(nominal, dtype=float, copy=True)
            target[:, 0] += ground_x-(body_x+c['stride_mm']/2*blend)
            target[swing, 0] += c['stride_mm']*blend
            target[:, 2] += c['crouch_mm']
            # 中点抬高lift，落地时垂直速度/加速度均为零。
            target[swing, 2] += c['lift_mm']*64*u**3*(1-u)**3
            points.append(target)
        ground_x[swing] += c['stride_mm']
        body_x += c['stride_mm']/2
        cuts.append(len(points)-1)
    return np.asarray(points), tuple(cuts)


def face_forward(model, leg, q, previous, lower, upper):
    """从完整FK姿态求J4，使TCP +X在机身XY平面的投影朝+X。

    腿部弯曲时不能套用零位phi-q4；不要求也不声称轮爪俯仰保持水平。
    保留当前连续圈数，拒绝退化投影及限位外目标。
    """
    a = model.fk_pose(leg, np.r_[q[:3], 0.])[:3, 0]
    b = model.fk_pose(leg, np.r_[q[:3], 90.])[:3, 0]
    angle = math.atan2(-a[1], b[1])
    axis = a*math.cos(angle)+b*math.sin(angle)
    if abs(axis[0]) < 1e-6:
        raise ValueError(f'L{leg+1}当前腿姿不能确定沿+X的轮爪朝向')
    if axis[0] < 0:
        angle += math.pi
    base = math.degrees(angle)
    lo = math.ceil((lower-base-1e-9)/360)
    hi = math.floor((upper-base+1e-9)/360)
    if lo > hi:
        raise ValueError(f'L{leg+1}朝+X的J4目标超出设备限位')
    turns = min(hi, max(lo, round((previous-base)/360)))
    return base+360*turns


def build_gait_plan(config, initial, rows, model):
    """0预弯时从0..20 mm按1 mm递增找整条路径可行值；不更改实机限位。"""
    validate_config(config)
    candidates = range(AUTO_CROUCH_MAX_MM+1) if config['crouch_mm'] == 0 else (config['crouch_mm'],)
    last_error = None
    for crouch in candidates:
        try:
            return _build_gait_plan(dict(config, crouch_mm=float(crouch)), initial, rows, model)
        except ValueError as exc:
            last_error = exc
    raise ValueError(f'步态全路径预检失败（预弯请求{config["crouch_mm"]:g} mm，'
                     f'0表示自动搜索0～{AUTO_CROUCH_MAX_MM} mm）：{last_error}') from last_error


def _build_gait_plan(config, initial, rows, model):
    """纯数学预检；调用方提供本次实机限位，不读取仿真限位。"""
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
    nominal = np.array([model.fk(k, q) for k, q in enumerate(q0)])
    joint_bounds = []
    aligned = dict(initial)
    for k, ids in enumerate(init.LEGS.values()):
        lower, upper = np.sort((np.array([bounds[i] for i in ids])-model.zero[k, :, None])*model.encoder_sign[k, :, None], axis=1).T*TICK_DEG
        joint_bounds.append((lower, upper))
        q4 = face_forward(model, k, q0[k], q0[k, 3], lower[3], upper[3])
        aligned[ids[3]] = round(model.zero[k, 3]+model.encoder_sign[k, 3]*q4/TICK_DEG)
        if not bounds[ids[3]][0] <= aligned[ids[3]] <= bounds[ids[3]][1]:
            raise ValueError(f'L{k+1}朝向量化目标超限')
    q0 = model.angles(aligned)
    initial = dict(aligned)
    # 正位两侧编码器同增代表对称张开；向下取整避免量化超出110度。
    half_ticks = math.floor(55 / TICK_DEG)
    for i in init.WHEEL_IDS:
        initial[i] += half_ticks
        if not bounds[i][0] <= initial[i] <= bounds[i][1]:
            raise ValueError(f'ID{i}正位开爪目标超出本次设备坐标限位')
    points, cuts = foot_path(config, nominal)
    joints = np.zeros((len(points), 4, 4))
    for k, ids in enumerate(init.LEGS.values()):
        lower, upper = joint_bounds[k]
        joints[:, k, :] = model.ik_path(k, points[:, k, :], q0[k], lower, upper)
        previous = q0[k, 3]
        for q in joints[:, k, :]:
            q[3] = face_forward(model, k, q, previous, lower[3], upper[3])
            if abs(q[3]-previous) > 15:
                raise ValueError(f'L{k+1}J4相邻朝向目标超过15°，拒绝跳变')
            previous = q[3]

    values = np.tile([initial[i] for i in IDS], (len(points), 1)).astype(float)
    for k, ids in enumerate(init.LEGS.values()):
        for j, i in enumerate(ids):
            values[:, IDS.index(i)] = model.zero[k, j]+model.encoder_sign[k, j]*joints[:, k, j]/TICK_DEG
    # 八个半爪保持开度不滚动；J4随腿姿补偿朝向。终点保持步态站姿。
    values[0] = [initial[i] for i in IDS]
    stages = []
    metadata = dict(crouch_mm=config['crouch_mm'], ground_step_mm=config['stride_mm'],
                    wheel_center_lift_mm=config['lift_mm'], heading_axis='TCP +X XY projection',
                    check_heading=True, ground_contact_measured=False)
    curves, duration = [], config['prep_s']
    for i in IDS:
        curve = CubicHermiteSpline([0., 1.], [closed_initial[i], aligned[i]], [0., 0.])
        duration = max(duration, derivative_max(curve, 1)*TICK_DEG/(JOINT_SPEED*GAIT_SPEED_SCALE),
                       math.sqrt(derivative_max(curve, 2)*TICK_DEG/(JOINT_ACCEL*GAIT_SPEED_SCALE**2*.5)))
        curves.append(curve)
    stages.append(Stage('四个轮爪朝向沿机身+X（保留左右间距）', 'align', -1,
                        curves, duration*1.05, aligned, tuple(init.J4_IDS),
                        tcp_goal=nominal.copy(), geometry_config=metadata))
    # 八个半爪共享时间参数；任意一腿跟随等待会冻结整个阶段。
    goal = dict(initial)
    curves, duration = [], 1.
    for i in IDS:
        curve = CubicHermiteSpline([0., 1.], [aligned[i], goal[i]], [0., 0.])
        duration = max(duration, derivative_max(curve, 1)*TICK_DEG/HALF_SPEED,
                       math.sqrt(derivative_max(curve, 2)*TICK_DEG/(JOINT_ACCEL*.5)))
        curves.append(curve)
    stages.append(Stage('四腿同步正位左右各张开55°（2倍速）', 'open', -1, curves,
                        duration*1.05/2., goal, tuple(init.WHEEL_IDS), tcp_goal=nominal.copy(),
                        geometry_config=metadata))
    names = [f'起步预弯{config["crouch_mm"]:g} mm（保留落脚间距）']
    for phase in range(2*int(config['cycles'])):
        pair, support = ('L1/L4', 'L2/L3') if phase % 2 == 0 else ('L2/L3', 'L1/L4')
        names.append(f'第{phase//2+1}周期：{pair}摆动，{support}支撑')
    for name, start, end in zip(names, (0, *cuts[:-1]), cuts):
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
                      tcp_goal=points[end].copy(), geometry_config=metadata)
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
                axis = model.fk_pose(k, q[k])[:3, 0]
                if abs(math.degrees(math.atan2(axis[1], axis[0]))) > 1.:
                    raise ValueError(f'{name} L{k+1}插值/量化朝向偏离+X超过1°')
        stages.append(stage)
    return stages


class GaitController(CartController):
    max_opening_deg = 110.
    motion_speed_scale = GAIT_SPEED_SCALE
    output_dir = ROOT / 'matlab_sim/output/diagonal_gait'
    task_name = '对角步态'
    ready_text = '初始化与全路径预检完成，24舵机保持。放稳后点击“开始步态”。'
    done_text = '步态指令完成，保持步态站姿、轮爪110°张开及+X朝向，24舵机保持；实际行走距离未测量'

    def __init__(self, config, port=init.DEFAULT_PORT, baud=1000000):
        validate_config(config)
        super().__init__(config, port, baud)
        self.io.operating_modes = dict(GAIT_OPERATING_MODES)
        self.io.wheel_profile_speed = 2.*HALF_SPEED

    def make_plan(self, initial):
        return build_gait_plan(self.config, initial, self.io.initial_rows, self.model)

    def opening_follow_thresholds(self, stage, rows, targets):
        """只处理四爪开合的静止末段残差，不修改硬容差或直接跳到最终目标。

        内部轨迹和实测速度均已停稳、全部最终单关节误差仍≤3°时，
        剩余每侧≤4 tick且最终相位误差≤原41 tick下发门槛，才允许
        沿原曲线收尾。全部目标发完后采用原45 tick终点相位容差。
        仍由公共循环连续三轮确认、从零倍率恢复，并逐次检查新目标超前量。
        """
        normal = super().opening_follow_thresholds(stage, rows, targets)
        if (stage is None or stage.kind != 'open' or stage.leg != -1
                or set(stage.active) != set(init.WHEEL_IDS)):
            return normal
        if any(not 0 <= stage.goal[i]-targets[i] <= OPEN_TAIL_TICKS for i in init.WHEEL_IDS):
            return normal
        if any(rows[i]['velocity'] != 0 or rows[i].get('velocity_trajectory') != 0
               or rows[i].get('position_trajectory') != targets[i]
               or rows[i].get('device_goal') != targets[i]
               or abs(stage.goal[i]-rows[i]['position']) > CART_POSITION_TOLERANCE_TICKS
               for i in init.WHEEL_IDS):
            return normal
        sent_final = all(targets[i] == stage.goal[i] for i in init.WHEEL_IDS)
        limit = OPEN_PHASE_TOLERANCE_TICKS if sent_final else OPEN_PHASE_LEAD_TICKS
        if opening_phase_error(stage, rows, stage.goal) > limit:
            return normal
        return limit+1, limit

    def endpoint_status(self, stage, rows):
        q = self.model.angles({i: rows[i]['position'] for i in IDS})
        points = np.array([self.model.fk(k, q[k]) for k in range(4)])
        errors = np.linalg.norm(points-stage.tcp_goal, axis=1)
        headings = [math.degrees(math.atan2(axis[1], axis[0]))
                    for k in range(4) for axis in [self.model.fk_pose(k, q[k])[:3, 0]]]
        check_heading = (getattr(stage, 'geometry_config', None) or {}).get('check_heading', False)
        heading_ok = not check_heading or max(map(abs, headings)) <= 3.
        return dict(ok=bool(np.all(errors <= 3.) and heading_ok), error_mm=float(np.max(errors)),
                    errors_mm=errors.tolist(), tolerance_mm=3., capture_ok=True,
                    heading_deg=headings, heading_ok=heading_ok,
                    actual_mm=points.tolist(), target_mm=np.asarray(stage.tcp_goal).tolist())

    def check(self, rows, targets, initial, stage):
        super().check(rows, targets, initial, stage)
