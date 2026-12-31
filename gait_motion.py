"""沿 +X 的实机对角短步，J4-A 按每腿的俯仰轴对齐双爪并补偿爪底高差。"""
import math
import time

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline

import initialize_robot as init
from cart_motion import (CartController, Stage, IDS, ROOT, TICK_DEG,
                         JOINT_SPEED, JOINT_ACCEL, HALF_SPEED, derivative_max,
                         CART_POSITION_TOLERANCE_TICKS, OPEN_PHASE_LEAD_TICKS,
                         OPEN_PHASE_TOLERANCE_TICKS, opening_phase_error)

# 本任务显式指定；不继承上一次任务或公共初始化默认模式。
GAIT_SPEED_SCALE = 8.0  # 腿/J4 24°/s、64°/s²，独立于公共初始化和推车。
GAIT_TCP_TOLERANCE_MM = 15.0
GAIT_HEADING_TOLERANCE_DEG = 6.0
OPEN_SPEED_SCALE = 4.0  # 各半爪最多 5.496°/s，不跟随腿部倍率。
# 2026-12-15 COM8，按用户指定的当前姿态连续10次静止回读。仅用于本任务。
# ID -> (闭合基准, 实测张开位置, Homing Offset)，单位 tick。
L3_OPEN = {23: (3156, 3563, -100), 22: (719, 1443, -199)}
GAIT_OPERATING_MODES = {i: (3 if i in init.POSITION_MODE_IDS else 4) for i in IDS}
# 对应 gait.scripts.demo feedback 的 NOM。三轴机身补偿均为零。
DEFAULTS = dict(stride_mm=40., lift_mm=18., crouch_mm=0., cycles=1,
                period_s=1., duty=.62, prep_s=1.5, dt_s=.01)
DIAGONAL_PAIRS = ((0, 3), (1, 2))  # L1/L4、L2/L3；与共享leg_order一致。
AUTO_CROUCH_MAX_MM = 20
OPEN_TAIL_TICKS = 4  # 每半爪剩余≤0.352°时才评估有条件的开爪收尾。


def validate_config(config):
    if set(config) != set(DEFAULTS):
        raise ValueError('步态参数字段不完整或包含未知字段')
    ranges = dict(stride_mm=(10, 400), lift_mm=(0, 80), crouch_mm=(0, 80),
                  cycles=(1, 20), period_s=(.5, 30), prep_s=(.5, 10),
                  dt_s=(.005, .1), duty=(.51, .85))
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
    overlap = transition_samples(config)
    if overlap < 1 or round(half_samples)-overlap < 4:
        raise ValueError('全支撑过渡至少1个采样间隔，摆动至少4个采样间隔')
    if config['prep_s']/config['dt_s'] < 4:
        raise ValueError('起步过渡至少需要4个采样间隔')
    count = (config['prep_s']+config['cycles']*config['period_s'])/config['dt_s']+1
    if count > 12001:
        raise ValueError('单次步态最多12001个规划点，请减少周期数或增大采样间隔')


def transition_samples(config):
    return round((config['duty']-.5)*config['period_s']/config['dt_s'])


def smooth_step(u):
    """起终点速度和加速度为零的共同相位进度。"""
    return u**3*(10+u*(-15+6*u))


def foot_path(config, nominal):
    """机身坐标轮心轨迹及各相边界；此处crouch_mm必须已解析为具体值。

    对齐仿真 Walker.begin_half/tick 的相对轨迹。第一半步从零起步，
    稳态机身系端点为 ±S/4。保留实机轮心中立点，不移植仿真爪尖绝对坐标。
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
    overlap = transition_samples(c)
    previous = np.zeros(4)
    for phase in range(2*int(c['cycles'])):
        swing = list(DIAGONAL_PAIRS[phase % 2])
        endpoint = np.full(4, -c['stride_mm']/4.)
        endpoint[swing] *= -1
        for tick in range(1, nh+1):
            u = max(0., (tick-overlap)/(nh-overlap))
            target = np.array(nominal, dtype=float, copy=True)
            target[:, 0] += previous+(endpoint-previous)*smooth_step(u)
            target[:, 2] += c['crouch_mm']
            # 中点抬高lift，落地时垂直速度/加速度均为零。
            target[swing, 2] += c['lift_mm']*64*u**3*(1-u)**3
            points.append(target)
        previous = endpoint
        cuts.append(len(points)-1)
    return np.asarray(points), tuple(cuts)


# WheelClaw_RL/Deformed_Quadruped_Walk 的固定张开爪几何代理（毫米）。
# 坐标同 j4_orientation.frame：Y 沿 J4 向下，Z 沿同心4轮轴，X=Y×Z。
# 取 FootCollision_0 减 _1 的中心差投影到 XZ，及两半凸包在微调
# 范围内可能最低的顶点（原点在 J4）。它们不是实机实测触点或关节零位。
_PAIR_XZ = (52.464085, 10.092718)
_PAD_VERTICES = np.array([
    [[50.03185, 187.61818, 14.8], [50.03185, 187.61818, -.2], [55.02267, 178.42710, -10.2]],
    [[-50.31664, 187.18389, -15.2], [-50.31664, 187.18389, -.2], [-55.22771, 177.94995, 9.8]],
])
# 实机 fk_pose 在自身俯仰平面内的径向分量为 x cos(q4) + z sin(q4)。
# 令其为零，双爪中心差即平行于该腿俯仰轴。J1 只旋转整个平面。
_BASE_RAD = math.atan2(-_PAIR_XZ[0], _PAIR_XZ[1])
_BENDS = np.linspace(-1.25, 1.25, 251)


def _pad_trim_table():
    """用实机 MDH 角定义重算 A 组等高微调。仅生成几何表，不依赖 MuJoCo。"""
    # fk_pose 的 bend=q2+q3，不能套用仿真 q2-q3 或直接抄四腿角度。
    s, c = np.sin(_BENDS), np.cos(_BENDS)
    x, y, z = np.moveaxis(_PAD_VERTICES, -1, 0)

    def difference(turn):
        wrist = (_BASE_RAD+turn)[:, None, None]
        radial = x*np.cos(wrist)+z*np.sin(wrist)
        height = -s[:, None, None]*radial-c[:, None, None]*y
        low = height.min(axis=2)
        return low[:, 0]-low[:, 1]

    trim = np.zeros_like(_BENDS)
    for _ in range(4):
        error = difference(trim)
        slope = (difference(trim+.0001)-error)*1e4
        # 仿真中阻尼 0.000002 m² 在此为 2 mm²。接近竖直时抑制微调。
        trim = np.clip(trim-error*slope/(slope*slope+2.), -.10, .10)
    return np.rad2deg(trim*np.minimum(1., abs(s)/.11)**2)


_TRIM_DEG = _pad_trim_table()


def paired_base(leg, previous, lower, upper):
    """仅在起步选择最近的合法半圈分支，不能为满足限位额外绕圈。"""
    base = math.degrees(_BASE_RAD)
    nearest = round((previous-base)/180.)
    options = [base+180*n for n in range(nearest-1, nearest+2)]
    valid = [a for a in options if lower <= a <= upper and abs(a-previous) <= 180.]
    if not valid:
        raise ValueError(f'L{leg+1}在本次设备限位及起步半圈内无双爪对齐解')
    return min(valid, key=lambda a: abs(a-previous))


def paired_j4(q, base):
    """实机机械角，单位度。相差半圈时爪面径向项反号，不能复用同号补偿。"""
    branch = round((base-math.degrees(_BASE_RAD))/180.)
    bend = math.radians(q[1]+q[2])*(-1 if branch % 2 else 1)
    if not math.isfinite(bend) or abs(bend) > _BENDS[-1]:
        raise ValueError('腿部俯仰超出双爪几何表范围，拒绝外推')
    return base+float(np.interp(bend, _BENDS, _TRIM_DEG))


def opened_targets(aligned, rows, *, legs=None):
    """保留初始化实际圈数。L3分别采用实测目标，其他腿仍为对称开爪。"""
    if init.WHEEL_PAIRS['L3'] != tuple(L3_OPEN):
        raise ValueError('L3左右舵机映射与实测记录不符')
    targets = dict(aligned)
    legs = tuple(init.WHEEL_PAIRS) if legs is None else legs
    for i in (i for leg in legs for i in init.WHEEL_PAIRS[leg]):
        if i in L3_OPEN:
            closed, opened, offset = L3_OPEN[i]
            shift = aligned[i]-closed
            if rows[i]['offset'] != offset or shift % 4096:
                raise ValueError(f'L3 ID{i}偏移或闭合基准与实测记录不符，拒绝套用')
            targets[i] = opened+shift
        else:
            targets[i] += math.floor(55/TICK_DEG)
        lo, hi = init.initialization_bounds(i, rows[i])
        if not lo <= targets[i] <= hi:
            raise ValueError(f'ID{i}正位开爪目标超出本次设备坐标限位')
    for leg in legs:
        opening = sum(targets[i]-aligned[i] for i in init.WHEEL_PAIRS[leg])*TICK_DEG
        if not 0 < opening <= 110:
            raise ValueError(f'{leg}目标开度{opening:.2f}°不在步态范围内')
    return targets


def _timed_path(samples, nominal_s, overlap):
    """共用一个时间轴。按每段三次曲线的导数上界分配时间，再校核全局极值。"""
    v = JOINT_SPEED*GAIT_SPEED_SCALE/TICK_DEG
    a = .5*JOINT_ACCEL*GAIT_SPEED_SCALE**2/TICK_DEG
    widths = np.full(len(samples)-1, 1./(len(samples)-1))
    best = None
    for _ in range(8):
        if overlap:
            # 非均匀重定时只调整摆动内部，保留每半周期的全支撑占比。
            frac = overlap/len(widths)
            widths[:overlap] = 1./len(widths)
            widths[overlap:] *= (1.-frac)/widths[overlap:].sum()
        u = np.r_[0., np.cumsum(widths)]
        u /= u[-1]
        slopes = PchipInterpolator(u, samples).derivative()(u)
        slopes[0] = slopes[-1] = 0.
        curve = CubicHermiteSpline(u, samples, slopes)
        c3, c2, c1, _ = curve.c
        h = np.diff(u)[:, None]
        # 每个区间速度极值只可能在两端或加速度为零处。加速度为线性。
        root = np.divide(-c2, 3*c3, out=np.zeros_like(c2), where=c3 != 0)
        root = np.clip(root, 0., h)
        peak_v = np.maximum(np.maximum(abs(slopes[:-1]), abs(slopes[1:])),
                            abs(c1+root*(2*c2+3*c3*root)))
        peak_a = np.maximum(abs(2*c2), abs(2*c2+6*c3*h))
        need = np.maximum(peak_v/v, np.sqrt(peak_a/a)).max(axis=1)
        seconds = max(nominal_s, float(need.max()))
        if best is None or seconds < best[0]:
            best = seconds, u, slopes
        if seconds <= nominal_s:
            break
        # 阻尼更新，平滑相邻段，防止单点尖峰决定整个半步的时长。
        scale = np.sqrt(np.maximum(need/seconds, .25))
        widths *= np.convolve(np.pad(scale, 1, mode='edge'), [.25, .5, .25], mode='valid')
        widths /= widths.sum()
    duration, u, slopes = best
    curves = [CubicHermiteSpline(u, col, slope) for col, slope in zip(samples.T, slopes.T)]
    for curve in curves:
        duration = max(duration, derivative_max(curve, 1)/v,
                       math.sqrt(derivative_max(curve, 2)/a))
    return curves, u, duration*1.05


def build_gait_plan(config, initial, rows, model, *, rear_only=False):
    """四腿入口自动搜索预弯。推车从两后爪各自的落脚姿态直接起步。"""
    validate_config(config)
    if rear_only:
        return _build_gait_plan(dict(config, crouch_mm=0.), initial, rows, model, rear_only=True)
    candidates = range(AUTO_CROUCH_MAX_MM+1) if config['crouch_mm'] == 0 else (config['crouch_mm'],)
    last_error = None
    for crouch in candidates:
        try:
            return _build_gait_plan(dict(config, crouch_mm=float(crouch)), initial, rows, model,
                                    rear_only=rear_only)
        except ValueError as exc:
            last_error = exc
    raise ValueError(f'步态全路径预检失败（预弯请求{config["crouch_mm"]:g} mm，'
                     f'0表示自动搜索0～{AUTO_CROUCH_MAX_MM} mm）：{last_error}') from last_error


def joint_limits(model, k, bounds):
    """本次设备坐标范围换算为各腿的机械角范围，保留J4圈数。"""
    ids = tuple(init.LEGS.values())[k]
    ticks = np.array([bounds[i] for i in ids]) - model.zero[k, :, None]
    return np.sort(ticks * model.encoder_sign[k, :, None], axis=1).T * TICK_DEG


def _build_gait_plan(config, initial, rows, model, *, rear_only=False):
    """纯数学预检；调用方提供本次实机限位，不读取仿真限位。"""
    validate_config(config)
    if not np.allclose(model.tool_rotation, [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]):
        raise ValueError('TCP工具系与J4-A爪底几何约定不一致，请先核对标定')
    q0 = model.angles(initial)
    moving = (2, 3) if rear_only else (0, 1, 2, 3)
    legs = tuple(f'L{k+1}' for k in moving)
    if not rear_only and np.max(abs(q0[:, :3])) > 1e-8:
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
    bases = [None] * 4
    aligned = dict(initial)
    for k, ids in enumerate(init.LEGS.values()):
        lower, upper = joint_limits(model, k, bounds)
        joint_bounds.append((lower, upper))
        if k not in moving:
            continue
        base = paired_base(k, q0[k, 3], lower[3], upper[3])
        bases[k] = base
        q4 = paired_j4(q0[k], base)
        if rear_only:
            if abs(q4 - q0[k, 3]) > 1.:
                raise ValueError(f'L{k+1}落脚姿态未对正步态J4，不能起步')
            continue
        aligned[ids[3]] = round(model.zero[k, 3]+model.encoder_sign[k, 3]*q4/TICK_DEG)
        if not bounds[ids[3]][0] <= aligned[ids[3]] <= bounds[ids[3]][1]:
            raise ValueError(f'L{k+1}朝向量化目标超限')
    q0 = model.angles(aligned)
    if not rear_only:
        initial = opened_targets(aligned, rows, legs=legs)
    points, cuts = foot_path(config, nominal)
    if rear_only:
        # 保留两侧独立落脚高度，双臂不参加对角摆动及J4补偿。
        points[:, :2] = nominal[:2]
    joints = np.zeros((len(points), 4, 4))
    for k in moving:
        lower, upper = joint_bounds[k]
        joints[:, k, :] = model.ik_path(k, points[:, k, :], q0[k], lower, upper)
        previous = q0[k, 3]
        for q in joints[:, k, :]:
            q[3] = paired_j4(q, bases[k])
            if not lower[3] <= q[3] <= upper[3]:
                raise ValueError(f'L{k+1}双爪等高微调超出本次J4限位')
            if abs(q[3]-previous) > 15:
                raise ValueError(f'L{k+1}J4相邻朝向目标超过15°，拒绝跳变')
            previous = q[3]

    values = np.tile([initial[i] for i in IDS], (len(points), 1)).astype(float)
    for k, ids in enumerate(init.LEGS.values()):
        if k not in moving:
            continue
        for j, i in enumerate(ids):
            values[:, IDS.index(i)] = model.zero[k, j]+model.encoder_sign[k, j]*joints[:, k, j]/TICK_DEG
    # 八个半爪保持开度不滚动；J4随俯仰微调。终点保持步态站姿。
    values[0] = [initial[i] for i in IDS]
    if rear_only:
        values[cuts[0]] = values[0]
    stages = []
    metadata = dict(crouch_mm=config['crouch_mm'], ground_step_mm=config['stride_mm'],
                    wheel_center_lift_mm=config['lift_mm'], j4_policy='A_paired_pads',
                    j4_base_deg=bases, leg_order=list(init.LEGS),
                    nominal_duty=config['duty'], l3_open_ticks={i:initial[i] for i in L3_OPEN},
                    open_speed_deg_s=HALF_SPEED*OPEN_SPEED_SCALE, ground_contact_measured=False)
    if not rear_only:
        curves, duration = [], config['prep_s']
        for i in IDS:
            curve = CubicHermiteSpline([0., 1.], [closed_initial[i], aligned[i]], [0., 0.])
            duration = max(duration, derivative_max(curve, 1)*TICK_DEG/(JOINT_SPEED*GAIT_SPEED_SCALE),
                           math.sqrt(derivative_max(curve, 2)*TICK_DEG/(JOINT_ACCEL*GAIT_SPEED_SCALE**2*.5)))
            curves.append(curve)
        stages.append(Stage('J4-A 闭爪转向，按各腿俯仰轴对齐', 'align', -1,
                            curves, duration*1.05, aligned, tuple(init.LEGS[leg][3] for leg in legs),
                            gate='转向到位。保持外部支撑，确认四爪开合空间和线束余量，再继续张开。异常时结束卸力。',
                            tcp_goal=nominal.copy(), geometry_config=metadata))
        # 参与开爪的半爪共享时间参数，任意一腿跟随等待会冻结整个阶段。
        goal = dict(initial)
        curves, duration = [], 1.
        for i in IDS:
            curve = CubicHermiteSpline([0., 1.], [aligned[i], goal[i]], [0., 0.])
            duration = max(duration, derivative_max(curve, 1)*TICK_DEG/HALF_SPEED,
                           math.sqrt(derivative_max(curve, 2)*TICK_DEG/(JOINT_ACCEL*.5)))
            curves.append(curve)
        stages.append(Stage('四腿同步开爪，L3 按实测位置张开', 'open', -1, curves,
                            duration*1.05/OPEN_SPEED_SCALE, goal, tuple(i for leg in legs for i in init.WHEEL_PAIRS[leg]), tcp_goal=nominal.copy(),
                            gate='开爪到位。确认各腿双爪朝下、方向正确、无干涉，再继续预弯。单侧翘起或开口异常请停止。',
                            geometry_config=metadata))
    names = [f'起步预弯{config["crouch_mm"]:g} mm（保留落脚间距）']
    for phase in range(2*int(config['cycles'])):
        pair, support = ('L1/L4', 'L2/L3') if phase % 2 == 0 else ('L2/L3', 'L1/L4')
        if rear_only:
            names.append('L4抬腿前摆，L3蹬地' if phase % 2 == 0 else 'L3抬腿前摆，L4蹬地')
        else:
            names.append(f'第{phase//2+1}周期：{pair}摆动，{support}支撑')
    for name, start, end in zip(names, (0, *cuts[:-1]), cuts):
        if rear_only and start == 0:
            continue
        samples = values[start:end+1]
        overlap = transition_samples(config) if start else 0
        curves, u, duration = _timed_path(samples, (end-start)*config['dt_s'], overlap)
        for i, curve in zip(IDS, curves):
            # 检查连续多项式的全部极值；不能只检查离散节点。
            roots = curve.derivative().roots(extrapolate=False)
            at = np.r_[u, roots[np.isfinite(roots) & (roots >= 0) & (roots <= 1)]]
            lo, hi = bounds[i]
            if np.min(curve(at)) < lo-1e-7 or np.max(curve(at)) > hi+1e-7:
                raise ValueError(f'{name} ID{i}插值曲线越过设备限位')
        active = tuple(i for col, i in enumerate(IDS) if np.ptp(samples[:, col]) > 1e-8)
        goal = {i: int(round(samples[-1, col])) for col, i in enumerate(IDS)}
        stage = Stage(name, 'gait', -1, curves, duration, goal, active,
                      tcp_goal=points[end].copy(), geometry_config=metadata)
        if start == 0:
            stage.gate = '预弯到位。确认四足均匀支撑、双爪均能贴地且有防倾保护，再继续迈步。后续各相自动切换。'
        # 节点及中点验证量化后的FK；这是离散几何预检，不是接触/稳定性验证。
        for t in np.sort(np.r_[u, (u[:-1]+u[1:])/2]):
            target = stage.sample(t*stage.duration)
            if any(not bounds[i][0] <= target[i] <= bounds[i][1] for i in IDS):
                raise ValueError(f'{name}编码器量化目标超限')
            q = model.angles(target)
            location = np.interp(t, u, np.arange(len(u)))
            left = min(int(location), len(samples)-2)
            desired = ((1-(location-left))*points[start+left]
                       +(location-left)*points[start+left+1])
            for k in moving:
                if np.linalg.norm(model.fk(k, q[k])-desired[k]) > 1.:
                    raise ValueError(f'{name} L{k+1}插值/量化偏离轮心路径超过1 mm')
                if abs(q[k, 3]-paired_j4(q[k], bases[k])) > 1.:
                    raise ValueError(f'{name} L{k+1}插值/量化偏离J4-A目标超过1°')
        stages.append(stage)
    return stages


def opening_thresholds(stage, rows, targets, wheel_ids):
    """只处理参与步态的轮爪开合的静止末段残差，不修改硬容差或直接跳到最终目标。

    内部轨迹和实测速度均已停稳、全部最终单关节误差仍≤3°时，
    剩余每侧≤4 tick且最终相位误差≤原41 tick下发门槛，才允许
    沿原曲线收尾。全部目标发完后采用原45 tick终点相位容差。
    仍由公共循环连续三轮确认、从零倍率恢复，并逐次检查新目标超前量。
    """
    normal = OPEN_PHASE_TOLERANCE_TICKS-8, OPEN_PHASE_TOLERANCE_TICKS-12
    if stage is None or stage.kind != 'open' or set(stage.active) != set(wheel_ids):
        return normal
    selected = init.WHEEL_IDS if stage.leg == -1 else tuple(init.WHEEL_PAIRS.values())[stage.leg]
    if set(wheel_ids) != set(selected):
        return normal
    if any(not 0 <= stage.goal[i]-targets[i] <= OPEN_TAIL_TICKS for i in wheel_ids):
        return normal
    if any(rows[i]['velocity'] != 0 or rows[i].get('velocity_trajectory') != 0
           or rows[i].get('position_trajectory') != targets[i]
           or rows[i].get('device_goal') != targets[i]
           or abs(stage.goal[i]-rows[i]['position']) > CART_POSITION_TOLERANCE_TICKS
           for i in wheel_ids):
        return normal
    sent_final = all(targets[i] == stage.goal[i] for i in wheel_ids)
    limit = OPEN_PHASE_TOLERANCE_TICKS if sent_final else OPEN_PHASE_LEAD_TICKS
    if opening_phase_error(stage, rows, stage.goal) > limit:
        return normal
    return limit+1, limit


class GaitController(CartController):
    recover_packet_loss = False  # 独立步态入口没有通信恢复确认流程。
    max_opening_deg = 110.
    motion_speed_scale = GAIT_SPEED_SCALE
    output_dir = ROOT / 'matlab_sim/output/diagonal_gait'
    task_name = '对角步态'
    done_text = '对角步态指令完成，L3保持实测目标，其他腿约110°，24舵机保持。未测量接触或实际行走距离。'

    def __init__(self, config, port=init.DEFAULT_PORT, baud=1000000):
        validate_config(config)
        super().__init__(config, port, baud)
        self.io.operating_modes = dict(GAIT_OPERATING_MODES)
        self.io.wheel_profile_speed = OPEN_SPEED_SCALE*HALF_SPEED
        self._cycle_starts = set()
        self._cycle_start_s = None

    def make_plan(self, initial):
        stages = build_gait_plan(self.config, initial, self.io.initial_rows, self.model)
        delta = self.model.angles(stages[0].goal)[:, 3]-self.model.angles(initial)[:, 3]
        turns = '，'.join(f'{leg} {a:+.1f}°' for leg, a in zip(init.LEGS, delta))
        cycle = stages[3].duration+stages[4].duration
        self._cycle_starts = {s.name for s in stages[3::2]}
        self.ready_text = (f'J4-A 预检通过。首周期计划 {cycle:.2f} s（另计跟随与停稳）。'
                           f'转向 {turns}。确认支撑和净空后继续。')
        return stages

    def emit(self, kind, **values):
        # 取控制线程的阶段边界，排除前三段及人工等待，保留跟随和停稳时间。
        if kind == 'state':
            start = values.get('state') == 'moving' and values.get('text') in self._cycle_starts
            if start or values.get('state') == 'done':
                now = time.monotonic()
                if self._cycle_start_s is not None:
                    elapsed = now-self._cycle_start_s
                    values['cycle_wall_s'] = elapsed
                    values['text'] += f' 已完成周期实测 {elapsed:.2f} s（含跟随与停稳）。'
                self._cycle_start_s = now if start else None
        super().emit(kind, **values)

    def opening_follow_thresholds(self, stage, rows, targets):
        return opening_thresholds(stage, rows, targets, init.WHEEL_IDS)

    def endpoint_status(self, stage, rows):
        q = self.model.angles({i: rows[i]['position'] for i in IDS})
        points = np.array([self.model.fk(k, q[k]) for k in range(4)])
        errors = np.linalg.norm(points-stage.tcp_goal, axis=1)
        # 保留整圈误差。用实测腿姿重算J4-A参考，不能拿机身+X作到位判据。
        status = dict(ok=bool(np.all(errors <= GAIT_TCP_TOLERANCE_MM)), error_mm=float(np.max(errors)),
                      errors_mm=errors.tolist(), tolerance_mm=GAIT_TCP_TOLERANCE_MM, capture_ok=True,
                      actual_mm=points.tolist(), target_mm=np.asarray(stage.tcp_goal).tolist())
        if not hasattr(stage, 'geometry_config'):
            return status  # 单独查询轮心精度，无运动阶段。
        bases = (stage.geometry_config or {}).get('j4_base_deg', ())
        if len(bases) != 4 or not np.all(np.isfinite(bases)):
            raise ValueError('J4-A阶段缺少有效的四腿起步分支')
        refs = [paired_j4(q[k], base) for k, base in enumerate(bases)]
        headings = (q[:, 3]-refs).tolist()
        heading_ok = max(map(abs, headings)) <= GAIT_HEADING_TOLERANCE_DEG
        status.update(ok=status['ok'] and heading_ok, heading_deg=headings,
                      heading_tolerance_deg=GAIT_HEADING_TOLERANCE_DEG,
                      heading_ok=heading_ok, j4_ref_deg=refs, j4_measured_deg=q[:, 3].tolist())
        return status

    def check(self, rows, targets, initial, stage):
        super().check(rows, targets, initial, stage)
