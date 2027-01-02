"""二维平移轨迹规划与串口执行。无GUI依赖；导入模块不会连接设备。

机械 q1..q3 保持初始化零位；J4方向通过共用X/Y映射计算，起步、连续增量与回读显示保持一致。
轮爪以相反编码器增量保持闭合。机身位置只有指令积分估计，无定位反馈。
"""
from dataclasses import dataclass
import csv
import json
import math
from pathlib import Path
import queue
import threading
import time
import traceback

import numpy as np
from scipy.interpolate import CubicSpline, CubicHermiteSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

import initialize_robot as init

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'matlab_sim/output/planar_motion'
PERIOD = 0.05
PATH_OPERATING_MODES = {i: 4 for i in init.ALL_IDS}
DEFAULT_SMOOTHING_MM = 6.0
TICK_DEG = 360 / 4096
VELOCITY_UNIT = 0.229 * 6
# 每段接收显式保留200 ms预算；全轮控制周期仍有300 ms故障阈值。
# PERIOD只是目标，不保证达到20 Hz；实际各段耗时写入通信计时。
SYNC_READ_TIMEOUT_MS = 200
# 模式、力矩/报警、运动遥测每轮新读；配置另行低频核验。
FEEDBACK_WINDOWS = ((10, 2), (64, 83))
CONFIG_WINDOW = (20, 24)  # 偏移及PWM/电流上限；PID已由64～146逐轮读取。
CONFIG_READ_PERIOD = 2.0
PATH_POSITION_TOLERANCE_DEG = 3.0
# 向下取整：34 tick约2.99°，35 tick已超过3°。仅用于初始化后的任务。
PATH_POSITION_TOLERANCE_TICKS = math.floor(PATH_POSITION_TOLERANCE_DEG/TICK_DEG)
ALIGN_WAIT_TICKS = PATH_POSITION_TOLERANCE_TICKS
ALIGN_RESUME_TICKS = PATH_POSITION_TOLERANCE_TICKS
ALIGN_LEAD_TICKS = PATH_POSITION_TOLERANCE_TICKS+4  # 边界处仍留有新目标推进余量。
ALIGN_STALL_SECONDS = 10
J4_IDS = tuple(ids[3] for ids in init.LEGS.values())
MOVING_IDS = J4_IDS + init.WHEEL_IDS
# 滚动回读门控：减速起点/等待/恢复/新目标超前量。均为软件策略，非机械限位。
TRAVEL_LIMITS = {i: (24, PATH_POSITION_TOLERANCE_TICKS+1,
                     PATH_POSITION_TOLERANCE_TICKS, PATH_POSITION_TOLERANCE_TICKS+4)
                 for i in MOVING_IDS}
TRAVEL_HARD_ERROR = 48
TRAVEL_STALL_SECONDS = 10
TRAVEL_WAIT_SECONDS = 30
DIAGNOSTIC_FIELDS = {'position_d_gain': (80, 2), 'position_i_gain': (82, 2),
                     'position_p_gain': (84, 2), 'feedforward_2': (88, 2),
                     'feedforward_1': (90, 2), 'profile_acceleration': (108, 4),
                     'profile_velocity': (112, 4), 'device_goal': (116, 4),
                     'moving_status': (123, 1), 'pwm_raw': (124, 2),
                     'current_raw': (126, 2), 'velocity_trajectory': (136, 4),
                     'position_trajectory': (140, 4), 'input_voltage_raw': (144, 2),
                     'temperature_c': (146, 1)}
TRACE_FIELDS = ('device_goal', 'position_trajectory', 'velocity_trajectory',
                'pwm_raw', 'current_raw', 'moving_status')


class TravelFollower:
    """只调节全机共用的轨迹时间；等待时固定目标，让设备内环收敛。"""
    def __init__(self):
        self.waiting = False
        self.errors = {}
        self.settled = 0

    def update(self, rows, targets, now):
        moving_ids = tuple(i for i in MOVING_IDS if i in targets)
        self.errors = {i: abs(rows[i]['position']-targets[i]) for i in moving_ids}
        transition = None
        if not self.waiting and any(self.errors[i] >= TRAVEL_LIMITS[i][1] for i in moving_ids):
            self.waiting, self.since, self.settled = True, now, 0
            self.best = dict(self.errors)
            self.progress = {i: now for i in moving_ids}
            transition = 'wait'
        if self.waiting:
            for i, error in self.errors.items():
                if error <= TRAVEL_LIMITS[i][2]:
                    self.progress[i], self.best[i] = now, error
                elif error <= self.best[i]-2:
                    self.progress[i], self.best[i] = now, error
                elif now-self.progress[i] > TRAVEL_STALL_SECONDS:
                    static_residual = (rows[i]['velocity'] == 0
                                       and rows[i].get('velocity_trajectory') == 0
                                       and rows[i].get('position_trajectory') == targets[i])
                    detail = ('内部轨迹已到目标，静止残余偏差未收敛' if static_residual
                              else '跟随偏差无有效改善')
                    raise RuntimeError(f'ID{i}滚动等待{TRAVEL_STALL_SECONDS}s误差无有效改善：'
                                       f'{error} tick；{detail}，需核查负载与跟踪响应')
            held = all(self.errors[i] <= TRAVEL_LIMITS[i][2]
                       and abs(rows[i]['velocity']) <= 1 for i in moving_ids)
            self.settled = self.settled+1 if held else 0
            if self.settled >= 3:
                self.waiting = False
                return 0., 'resume'
            if now-self.since > TRAVEL_WAIT_SECONDS:
                raise RuntimeError(f'滚动跟随等待超过{TRAVEL_WAIT_SECONDS}s仍未收敛：{self.errors} tick')
            return 0., transition
        # 最落后的关节决定全机时间倍率；不分别补偿左右轮目标，保持闭合相位。
        scale = min(max(0., min(1., (wait-self.errors[i])/(wait-slow)))
                    for i, (slow, wait, _, _) in TRAVEL_LIMITS.items() if i in targets)
        return scale, transition


@dataclass(frozen=True)
class Settings:
    radius: float
    wheel_speed: float
    wheel_accel: float
    steer_speed: float
    steer_accel: float
    yaw: float
    phi: np.ndarray
    zero: np.ndarray
    left_sign: np.ndarray
    ground: float
    rolling_heading_offset: float
    steering_heading_sign: int
    j4_swap_xy: bool
    legs: tuple = tuple(init.LEGS)


def settings(legs=None):
    legs = tuple(init.LEGS) if legs is None else tuple(legs)
    if not legs or len(set(legs)) != len(legs) or any(leg not in init.LEGS for leg in legs):
        raise ValueError("测试腿名称无效或重复")
    indices = [list(init.LEGS).index(leg) for leg in legs]
    data = json.loads((ROOT / 'matlab_sim/data/four_leg_mdh.json').read_text(encoding='utf-8-sig'))
    cfg = data['planar_motion']
    zero = np.array(data['encoder_zero_ticks'], dtype=int)
    expected = np.array([[init.TARGETS[i] for i in ids] for ids in init.LEGS.values()])
    if zero.shape != (4, 4) or not np.array_equal(zero, expected):
        raise ValueError('MATLAB编码器零位与初始化目标不一致，不能规划实机转向')
    if (data['mdh_a_mm'] != [0, 97, 90.5, 0] or not np.allclose(data['mdh_d_mm'], [0, 0, 10, math.sqrt(72**2-10**2)], rtol=0, atol=1e-9)
            or data['mdh_alpha_deg'] != [0, 90, 0, -90]
            or data['mdh_joint_sign'] != [1, 1, 1, 1]
            or data['mdh_theta_offset_deg'] != [0, 90, -90, 180]
            or data['tool_translation_mm'] != [0, 0, 172]
            or data.get('tool_rotation_matrix') != [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]
            or cfg.get('rolling_forward_axis_tcp') != [1, 0, 0]
            or data['ticks_per_turn'] != 4096):
        raise ValueError('运动学定义已改变，需要重新核对零位滚动方向')
    vals = [cfg[k] for k in ('wheel_radius_mm', 'wheel_speed_deg_s', 'wheel_accel_deg_s2',
                             'steer_speed_deg_s', 'steer_accel_deg_s2')]
    if not all(math.isfinite(v) and v > 0 for v in vals):
        raise ValueError('半径、速度和加速度必须为正数')
    # 手绘任务的时间缩放：速度×s、加速度×s²；不改变公共初始化或MATLAB基准参数。
    scale = cfg.get('path_speed_scale', 1.0)
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0:
        raise ValueError('手绘任务速度倍率必须为有限正数')
    vals = [vals[0], vals[1]*scale, vals[2]*scale**2, vals[3]*scale, vals[4]*scale**2]
    if not all(math.isfinite(v) and v > 0 for v in vals):
        raise ValueError('倍率后的速度和加速度必须为有限正数')
    if abs(cfg['ground_z_mm']+data['mdh_a_mm'][2]+data['mdh_d_mm'][3]+data['tool_translation_mm'][2]) > 1e-9 or cfg['body_yaw_deg'] != 0:
        raise ValueError('本入口轮心平面须与共享模型零位高度一致，机身初始方向须为0')
    sign = np.asarray(cfg['left_forward_sign'], dtype=float)
    phi = np.asarray(data['mount_yaw_deg'], dtype=float)
    if (sign.shape != (4,) or not np.all(np.isin(sign, [-1, 1]))
            or phi.shape != (4,) or not np.isfinite(phi).all()):
        raise ValueError('四腿方向参数无效')
    offset = float(cfg['rolling_heading_offset_deg'])
    if not math.isfinite(offset):
        raise ValueError('滚动方向偏置必须为有限角度')
    # q1..q4=0时，J4在安装朝向u/v/w中的旋转为diag(-1,1,-1)。
    # 从共享TCP工具旋转和前进轴导出方向；v5新TCP+X等于旧TCP-X。
    forward = (np.diag([-1., 1., -1.]) @ np.asarray(data['tool_rotation_matrix'])
               @ np.asarray(cfg['rolling_forward_axis_tcp']))
    if abs(forward[2]) > 1e-9 or np.linalg.norm(forward[:2]) < 1e-9:
        raise ValueError('TCP前进轴在零位必须位于机身XY平面')
    offset += math.degrees(math.atan2(forward[1], forward[0]))
    steering_sign = cfg['steering_heading_sign']
    if steering_sign not in (-1, 1):
        raise ValueError('滚动转向符号必须为±1')
    swap_xy = cfg['j4_swap_xy']
    if type(swap_xy) is not bool:
        raise ValueError('J4平面X/Y互换设置必须为布尔值')
    return Settings(*vals, cfg['body_yaw_deg'], phi[indices], zero[indices], sign[indices], cfg['ground_z_mm'], offset, steering_sign, swap_xy, legs)


def derivative_max(spline, order):
    """分段三次多项式的一/二阶导数最大绝对值（包含内部极值）。"""
    c = spline.c
    widths = np.diff(spline.x)
    if order == 2:
        return float(np.max(np.abs(np.r_[2*c[1], 6*c[0]*widths+2*c[1]])))
    vals = [c[2], 3*c[0]*widths**2+2*c[1]*widths+c[2]]
    root = np.divide(-c[1], 3*c[0], out=np.zeros_like(c[1]), where=abs(c[0]) > 1e-20)
    good = (root > 0) & (root < widths)
    vals.append((3*c[0]*root**2+2*c[1]*root+c[2])[good])
    return float(np.max(np.abs(np.concatenate(vals))))


@dataclass
class Plan:
    raw: np.ndarray
    points: np.ndarray
    time: np.ndarray
    distance: np.ndarray
    heading: np.ndarray
    curve: object
    travel: object
    angle: object
    length: float
    duration: float
    peak_wheel_speed: float
    peak_steer_speed: float

    def sample(self, elapsed):
        t = float(np.clip(elapsed, 0, self.duration))
        s = float(self.travel(t))
        return self.curve(s), float(self.angle(t)), s

    def save(self, path):
        np.savez_compressed(path, raw=self.raw, smoothed=self.points, time=self.time,
                            distance=self.distance, heading_rad=self.heading,
                            ground_z_mm=json.loads((ROOT / 'matlab_sim/data/four_leg_mdh.json').read_text(encoding='utf-8-sig'))['planar_motion']['ground_z_mm'], position_kind='command estimate')


def make_plan(raw, start, cfg=None, smoothing_mm=DEFAULT_SMOOTHING_MM, *, smoothing_limit=20):
    """去重、平滑、按弧长重采样；按局部曲率限速，前后扫描限制加减速。

    平滑后仍保留起终点。尖点/回折导致导数接近0时拒绝，不猜测切线。
    为暂停变速预留一半加速度预算。所有输出角度保持连续，不取模。
    """
    cfg = cfg or settings()
    if not math.isfinite(smoothing_mm) or not 0 <= smoothing_mm <= smoothing_limit:
        raise ValueError(f'平滑尺度需为0～{smoothing_limit:g} mm')
    p = np.asarray(raw, dtype=float)
    start = np.asarray(start, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not 3 <= len(p) <= 20000 or not np.isfinite(p).all():
        raise ValueError('轨迹需要至少3个有限坐标点，最多20000点')
    if np.linalg.norm(p[0]-start) > 1e-6:
        raise ValueError('轨迹必须从当前机器人圆点出发')
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.1]
    p = p[keep]
    if len(p) < 3:
        raise ValueError('轨迹太短，请重新画线')
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if not 5 <= arc[-1] <= 10000:
        raise ValueError('轨迹长度需在5～10000 mm之间')
    u = np.linspace(0, arc[-1], max(4, int(arc[-1]/2)+1))
    knots = np.column_stack([np.interp(u, arc, p[:, j]) for j in range(2)])
    if smoothing_mm > 0:
        # 短线按总长限制尺度；端点奇对称延拓后再滤波，避免nearest模式
        # 把端点向内拖动、再强行拉回时在起步/终点附近制造局部弯折。
        sigma = min(smoothing_mm, arc[-1]/6)/(u[1]-u[0])
        padding = min(len(knots)-1, max(1, math.ceil(4*sigma)))
        extended = np.vstack((2*knots[0]-knots[1:padding+1][::-1], knots,
                              2*knots[-1]-knots[-padding-1:-1][::-1]))
        knots = gaussian_filter1d(extended, sigma, axis=0, mode='nearest')[padding:-padding]
    knots[0], knots[-1] = p[0], p[-1]
    spline = CubicSpline(u, knots, bc_type='natural')
    ud = np.linspace(0, u[-1], max(100, int(u[-1]/0.2)+1))
    dense = spline(ud)
    if np.min(np.linalg.norm(spline(ud, 1), axis=1)) < 0.03:
        raise ValueError('轨迹含急回折/尖点，切线不稳定，请将转角画圆滑些')
    arcd = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    ss = np.linspace(0, arcd[-1], max(100, int(arcd[-1]/0.25)+1))
    # 在原平滑曲线上求点，避免线性插值XY再拟合产生微小折角，
    # 随后被J4角加速度约束放大成整条路线的过度减速。
    xy = spline(PchipInterpolator(arcd, ud)(ss))
    curve = CubicSpline(ss, xy, bc_type='natural')
    h = np.unwrap(np.arctan2(curve(ss, 1)[:, 1], curve(ss, 1)[:, 0]))
    if np.max(abs(np.diff(h))) > np.deg2rad(15):
        raise ValueError('轨迹局部转角过急，请重画圆滑曲线')
    length = float(ss[-1])
    heading_curve = CubicSpline(ss, h)
    # theta_dot = theta_s*v; theta_ddot = theta_ss*v² + theta_s*a。
    # 一半加速度预算留给暂停/恢复，剩下一半在转向两项之间分配。
    vmax = cfg.radius*np.deg2rad(cfg.wheel_speed)
    accel = cfg.radius*np.deg2rad(cfg.wheel_accel)*0.5
    angular_accel = np.deg2rad(cfg.steer_accel)*0.5
    ds = np.diff(ss)
    # 各弧长小段内heading三次多项式导数的精确极值。
    c = heading_curve.c
    curvature = np.maximum(abs(c[2]), abs(3*c[0]*ds**2+2*c[1]*ds+c[2]))
    roots = np.divide(-c[1], 3*c[0], out=np.zeros_like(ds), where=abs(c[0]) > 1e-20)
    roots = np.clip(roots, 0, ds)
    curvature = np.maximum(curvature, abs(3*c[0]*roots**2+2*c[1]*roots+c[2]))
    curvature_change = np.maximum(abs(2*c[1]), abs(6*c[0]*ds+2*c[1]))
    segment_speed = np.minimum(vmax, np.deg2rad(cfg.steer_speed)/np.maximum(curvature, 1e-12))
    segment_speed = np.minimum(segment_speed, np.sqrt(angular_accel*0.5/np.maximum(curvature_change, 1e-12)))
    segment_accel = np.minimum(accel, angular_accel*0.5/np.maximum(curvature, 1e-12))
    speeds = np.r_[segment_speed[0], np.minimum(segment_speed[:-1], segment_speed[1:]), segment_speed[-1]]
    speeds[0] = speeds[-1] = 0.
    # 前向约束加速、反向提前刹车；弯道后允许再次加速到巡航值。
    for i in range(len(ds)):
        speeds[i+1] = min(speeds[i+1], math.sqrt(speeds[i]**2+2*segment_accel[i]*ds[i]))
    for i in range(len(ds)-1, -1, -1):
        speeds[i] = min(speeds[i], math.sqrt(speeds[i+1]**2+2*segment_accel[i]*ds[i]))
    times = np.r_[0., np.cumsum(2*ds/(speeds[:-1]+speeds[1:]))]
    distance, angles = ss, h
    angular_speeds = heading_curve(ss, 1)*speeds
    # Hermite固定位置和速度：相邻段速度连续，起终点速度为0。
    travel = CubicHermiteSpline(times, distance, speeds)
    angle = CubicHermiteSpline(times, angles, angular_speeds)
    # 对最终时间多项式（包括采样点之间）做精确极值校验；
    # 若插值引入额外峰值，仅作必要的保守时间修正。
    factor = max(1, derivative_max(angle, 1)/np.deg2rad(cfg.steer_speed),
                 math.sqrt(derivative_max(angle, 2)/np.deg2rad(cfg.steer_accel*0.5)),
                 derivative_max(travel, 1)/(cfg.radius*np.deg2rad(cfg.wheel_speed)),
                 math.sqrt(derivative_max(travel, 2)/(cfg.radius*np.deg2rad(cfg.wheel_accel*0.5))))
    factor = factor*1.02 if factor > 1+1e-6 else max(1., factor)*(1+1e-8)
    times *= factor
    if times[-1] > 7200:
        raise ValueError('路线过于急转或过长，平滑限速后超过2小时，请简化轨迹')
    travel = CubicHermiteSpline(times, distance, speeds/factor)
    angle = CubicHermiteSpline(times, angles, angular_speeds/factor)
    return Plan(p, xy, times, distance, angles, curve, travel, angle, length, float(times[-1]),
                np.rad2deg(derivative_max(travel, 1)/cfg.radius),
                np.rad2deg(derivative_max(angle, 1)))


@dataclass
class TurningPlan:
    """后轮中点的局部路线。第 0、1 列分别对应 L3、L4，角度在机身系展开。"""
    points: np.ndarray
    yaw: np.ndarray
    arc: np.ndarray
    times: np.ndarray
    axes: tuple
    initial_angle: float
    peak_speed: float
    peak_steer: float

    def offset_path(self, offset):
        x, y = offset
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return self.points + np.column_stack((c*x-s*y, s*x+c*y))


def turning_wheels(curvature, centers):
    """单位中点弧长下，刚体上每个轮心的速度分量是 (1-κy, κx)。"""
    centers = np.asarray(centers, dtype=float)
    k = np.asarray(curvature, dtype=float)[:, None]
    if centers.shape != (2, 2) or not np.isfinite(centers).all() or not np.isfinite(k).all():
        raise ValueError('后轮中心或曲率无效')
    x, y = (centers-centers.mean(axis=0)).T
    forward, lateral = 1-k*y, k*x
    if np.any(forward <= 0):
        raise ValueError('弯道太急，内轮需停止或反转。请加大转弯半径或增大平滑尺度。')
    return np.hypot(forward, lateral), np.arctan2(lateral, forward)


def make_turning_plan(raw, cfg, rear_xy, smoothing_mm):
    """复用画笔的平滑和限速。整体旋转使首切线对准当前车头，不原地扭转小车。"""
    plan = make_plan(raw, np.zeros(2), cfg, smoothing_mm, smoothing_limit=200)
    h0 = float(plan.heading[0])
    c, s = math.cos(h0), math.sin(h0)
    points = plan.points @ np.array([[c, -s], [s, c]])
    arc = plan.distance
    vel, acc = plan.curve(arc, 1), plan.curve(arc, 2)
    curvature = (vel[:,0]*acc[:,1]-vel[:,1]*acc[:,0])/np.sum(vel**2, axis=1)
    curvature[[0,-1]] = 0.  # 自然样条的首尾曲率为零，J4回到直行分支。
    ratio, direction = turning_wheels(curvature, rear_xy)
    increments = .5*(ratio[1:]+ratio[:-1])*np.diff(arc)[:,None]
    wheel_deg = np.rad2deg(np.vstack((np.zeros(2),np.cumsum(increments, axis=0)))/cfg.radius)
    steer_deg = steering_increment(direction, cfg)
    # 两轮行程和两个腕角使用同一时钟。单调插值防止倒滚，端点速度为零。
    axes, peaks, factor = [], [], 1.
    for j, values in enumerate(np.column_stack((wheel_deg,steer_deg)).T):
        t = plan.time
        slopes = PchipInterpolator(t, values)(t, 1)
        slopes[[0,-1]] = 0.
        curve = CubicHermiteSpline(t, values, slopes)
        peak = derivative_max(curve, 1)
        speed, accel = ((cfg.wheel_speed,cfg.wheel_accel) if j < 2 else
                        (cfg.steer_speed,cfg.steer_accel))
        factor = max(factor, peak/speed, math.sqrt(2*derivative_max(curve,2)/accel))
        axes.append((values, slopes))
        peaks.append(peak)
    times = plan.time*factor
    if not np.isfinite(times).all() or times[-1] > 7200:
        raise ValueError('后轮差速及转腕限速后超出两小时，请简化并平滑曲线')
    curves = tuple(CubicHermiteSpline(times, values, slopes/factor) for values,slopes in axes)
    return TurningPlan(points,plan.heading-h0,arc,times,curves,math.degrees(h0),
                       max(peaks[:2])/factor,max(peaks[2:])/factor)


def j4_direction_swap(angle_deg, cfg):
    """平面方向(x,y)->(y,x)，即90°-角度；保留展开角，不把多圈目标取模。"""
    return 90.0-angle_deg if cfg.j4_swap_xy else angle_deg


def steering_base(heading_rad, cfg):
    """方向映射的逆解，返回未选圈的J4角；只作用于J4滚动转向。"""
    body_heading = np.rad2deg(heading_rad)-cfg.yaw
    return cfg.steering_heading_sign*(j4_direction_swap(body_heading, cfg)-cfg.phi-cfg.rolling_heading_offset)


def steering_targets(heading_rad, previous_q4, cfg):
    first = steering_base(heading_rad, cfg)
    return first+360*np.round((np.asarray(previous_q4)-first)/360)


def steering_increment(delta_rad, cfg):
    """交换X/Y会反转角增量符号；对齐和连续曲线必须使用同一映射。"""
    return cfg.steering_heading_sign*(-1 if cfg.j4_swap_xy else 1)*np.rad2deg(delta_rad)


def rolling_headings(q4_deg, cfg):
    """由编码器机械角反算预计滚动方向，正逆映射使用相同的X/Y互换。"""
    # 正负号只作用于关节变量；安装角是机身系中的固定角，不能一起取反。
    body_heading = cfg.phi+cfg.rolling_heading_offset+cfg.steering_heading_sign*np.asarray(q4_deg)
    return (cfg.yaw+j4_direction_swap(body_heading, cfg)+180)%360-180


def alignment_duration(delta, cfg):
    delta = float(np.max(abs(delta)))
    # Quintic smoothstep peaks: s'=1.875, |s''|=10/sqrt(3).
    return max(PERIOD, 1.875*delta/cfg.steer_speed,
               math.sqrt((10/math.sqrt(3))*delta/(cfg.steer_accel*0.5)))


def motion_targets(anchors, q4, distance, cfg):
    result = dict(anchors)
    for k, i in enumerate(init.LEGS[leg][3] for leg in cfg.legs):
        result[i] = int(cfg.zero[k, 3])+round(float(q4[k])/TICK_DEG)
    ticks = round(float(distance)/cfg.radius*180/math.pi/TICK_DEG)
    for k, (left, right) in enumerate(init.WHEEL_PAIRS[leg] for leg in cfg.legs):
        delta = int(cfg.left_sign[k])*ticks
        result[left] = anchors[left]+delta
        result[right] = anchors[right]-delta
    if any(not init.EXTENDED_BOUNDS[0] <= v <= init.EXTENDED_BOUNDS[1] for v in result.values()):
        raise ValueError('连续多圈目标超出模式4寄存器范围；不自动回绕')
    return result


def check_feedback(rows, targets, anchors, *, steering=False, aligning=False, travelling=False,
                   operating_modes=None):
    """模式、力矩、故障及运动状态必须由本轮完整读取；不复用旧采样。"""
    if set(rows) != set(targets) or set(anchors) != set(targets):
        raise RuntimeError('反馈、目标和初始参考ID集合不一致')
    modes = PATH_OPERATING_MODES if operating_modes is None else operating_modes
    bad = {i: {k: rows[i][k] for k in ('torque', 'error', 'mode', 'drive', 'watchdog')}
           for i in targets if (rows[i]['torque'] != 1 or rows[i]['error']
                                    or rows[i]['mode'] != modes[i] or rows[i]['drive'] != 0
                                    or rows[i]['watchdog'] != 50)}
    if bad:
        raise RuntimeError(f'{len(targets)}舵机状态检查失败（torque=1；要求模式={modes}；'
                           f'error=0、drive=0、watchdog=50）：{bad}')
    for i in targets:
        r = rows[i]
        tolerance = PATH_POSITION_TOLERANCE_TICKS
        if travelling and i in MOVING_IDS:
            tolerance = TRAVEL_HARD_ERROR
        # 起步对齐的J4采用回读门控推进与停滞超时，允许等实际关节跟上。
        # 滚动动态跟随另有减速/等待门控；这里保留明显偏离的硬中止阈值。
        if not (aligning and i in J4_IDS) and abs(r['position']-targets[i]) > tolerance:
            reason = ('动态偏差超过中止阈值' if travelling and i in MOVING_IDS
                      else '跟随或保持误差超过')
            raise RuntimeError(f'ID{i} {reason}{tolerance} tick：'
                               f'目标{targets[i]}，实测{r["position"]}，力矩{r["torque"]}')
        if not init.EXTENDED_BOUNDS[0] <= r['position'] <= init.EXTENDED_BOUNDS[1]:
            raise RuntimeError(f'ID{i} 实测多圈位置越界')
    for leg, (l, r) in init.WHEEL_PAIRS.items():
        if l not in targets and r not in targets:
            continue
        if abs(rows[l]['position']+rows[r]['position']-anchors[l]-anchors[r]) > init.PHASE_TOLERANCE:
            raise RuntimeError(f'{leg} 左右闭合相位偏离，停止执行')


class StatusPacketLoss(RuntimeError):
    """同步读已发出，但接收超时、截断或 CRC 错。调用方默认仍中止。"""

    @staticmethod
    def matches(failure, sdk):
        # 只对明确的收包错误开放重读。发送失败、设备报警、错序和有效包格式异常不重试。
        if failure.get('expected_id') is None or failure.get('packet_error'):
            return False
        result = failure.get('result')
        if failure.get('reason') == 'sdk_receive_failure':
            # 收到不足7字节时连长度字段都不全，SDK也会返回接收损坏。
            size = failure.get('received_bytes', -1)
            return ((result == sdk.COMM_RX_TIMEOUT and size == 0)
                    or (result == sdk.COMM_RX_CORRUPT and 0 < size < 7))
        return (failure.get('reason') in ('incomplete_status_packet', 'crc_mismatch')
                and result == sdk.COMM_RX_CORRUPT)


class StatusPacketReader:
    """仅包装组读接收；沿用SDK拆包/CRC，保留其原先丢弃的错误细节。"""
    def __init__(self, packet, sdk, start_address=10):
        self.packet, self.sdk = packet, sdk
        self.start_address = start_address
        self.reset()

    def __getattr__(self, name):
        return getattr(self.packet, name)

    def reset(self):
        self.failure = None
        self.received_ids = []
        self.started = time.perf_counter()

    def readRx(self, port, dxl_id, length):
        raw, result = init.receive_status_packet(self.packet, port)
        data = list(raw or [])
        reason = None
        error = 0
        if result != self.sdk.COMM_SUCCESS:
            reason = 'sdk_receive_failure'
        elif len(data) < 11:
            reason = 'short_status_header'
        elif data[4] != dxl_id:
            # 同步读按请求ID顺序回复；错序/迟到包不丢弃后继续拼成一次新采样。
            reason = 'unexpected_status_id'
        elif data[8]:
            # SDK GroupSyncRead.rxPacket原来直接丢弃readRx的error返回值。
            error = data[8]
            reason = 'device_status_error'
        # SDK removeStuffing会更新包头长度并前移数据，但不缩短Python列表；
        # 尾部可能保留填充前的字节。以CRC通过后的声明长度为准。
        elif len(data) < length+11 or data[5]+256*data[6] != length+4:
            reason = 'status_length_mismatch'
        if reason is not None:
            detail = dict(reason=reason, expected_id=dxl_id,
                          received_ids=list(self.received_ids), result=int(result),
                          elapsed_ms=round((time.perf_counter()-self.started)*1000, 3),
                          received_bytes=len(data), expected_payload_bytes=length,
                          packet_hex=bytes(data[:160]).hex(' '), packet_error=error)
            # Alert状态包仍可携带完整控制表；仅在SDK校验成功、ID及长度
            # 均匹配时提取报警证据，绝不把这轮数据作为有效控制反馈。
            if (result == self.sdk.COMM_SUCCESS and len(data) >= length+11
                    and data[4] == dxl_id and data[5]+256*data[6] == length+4):
                payload = data[9:9+length]
                start = self.start_address
                if start <= 70 < start+length:
                    detail['hardware_error_status'] = payload[70-start]
                if start <= 144 and start+length >= 147:
                    detail['input_voltage_v'] = (payload[144-start]+256*payload[145-start])*.1
                    detail['temperature_c'] = payload[146-start]
            if len(data) >= 7:
                detail['packet_id_unverified'] = data[4]
                declared = data[5]+256*data[6]+7
                detail['declared_packet_bytes'] = declared
                # 失败时SDK未去字节填充；仅对完整原始帧重新核对CRC。
                # 成功包已去填充，不能再用其末尾原始CRC校验去填充后的数据。
                if (result != self.sdk.COMM_SUCCESS and len(data) == declared
                        and declared >= 11 and data[:4] == [255, 255, 253, 0]):
                    crc = data[-2]+256*data[-1]
                    computed = self.packet.updateCRC(0, data, len(data)-2)
                    detail.update(crc_received=crc, crc_computed=computed,
                                  crc_matches=crc == computed)
                    if crc != computed:
                        detail['reason'] = 'crc_mismatch'
                elif result != self.sdk.COMM_SUCCESS and len(data) < declared:
                    detail['reason'] = 'incomplete_status_packet'
            self.failure = detail
            return [], (result if result != self.sdk.COMM_SUCCESS
                        else self.sdk.COMM_RX_CORRUPT), error
        self.received_ids.append(dxl_id)
        return data[9:9+length], result, error


class Hardware:
    """单个工作线程独占串口。初始化后保留力矩，期间不切模式。"""
    operating_modes = PATH_OPERATING_MODES
    diagnostic_fields = DIAGNOSTIC_FIELDS

    def __init__(self, cfg, port, baud):
        self.cfg, self.port, self.baud = cfg, port, baud
        self.ids = tuple(i for leg in cfg.legs for i in (*init.LEGS[leg], *init.WHEEL_PAIRS[leg]))
        self.moving_ids = tuple(i for i in MOVING_IDS if i in self.ids)
        self.operating_modes = init.resolve_operating_modes(self.operating_modes)
        self.initial_j4_ticks = {}  # 任务指定的转腕初始角，沿用公共选圈、限位和回读校验
        self.bus = None
        self.mutated = False
        self.watchdog_set = False
        self.rx_pending = False
        self.last_sent = {}
        self.last_read_failure = None
        self.last_read_timing = {}

    def initialize(self, cancel):
        began = time.monotonic()
        def progress(text, **detail):
            elapsed = time.monotonic()-began
            if callable(getattr(cancel, 'emit', None)):
                cancel.emit('notice', text=f'初始化 {elapsed:.1f}秒｜{text}',
                            initialization=dict(total_elapsed_s=elapsed, **detail))
            if detail.get('state') is not None and callable(getattr(cancel, 'report_torque', None)):
                cancel.report_torque(detail['state'])
        progress('连接串口，读取所选舵机初始状态')
        self.bus = init.Bus(self.port, self.baud)
        targets, refs = init.initialization_targets()
        for i, ticks in self.initial_j4_ticks.items():
            if i not in J4_IDS or i not in self.ids or type(ticks) is not int:
                raise ValueError(f'无效的 J4 初始化目标 ID{i}：{ticks!r}')
            targets[i] = ticks
        targets = {i: targets[i] for i in self.ids}
        refs = {i: ref for i, ref in refs.items() if i in self.ids}
        if set(targets) != set(self.ids):
            raise RuntimeError('初始化目标必须包含全部所选舵机，拒绝部分初始化')
        rows = self.bus.snapshot(self.ids)
        progress('初始状态读取完成，校验目标与模式要求')
        targets = init.initialization_branch_targets(rows, targets)
        closed, upright, _ = init.wheel_stages({i: r['position'] for i, r in rows.items()}, refs)
        targets.update(closed)
        init.validate(rows, 180, targets, refs, operating_modes=self.operating_modes)
        for i in closed:
            init.check_position(i, closed[i], rows[i], 180, upright)
        units = {i: math.ceil((self.cfg.steer_speed if i in J4_IDS else self.cfg.wheel_speed)/VELOCITY_UNIT)
                 for i in self.moving_ids}
        for i, value in units.items():
            if rows[i]['velocity_limit'] < value:
                limit = rows[i]['velocity_limit']
                raise RuntimeError(f'ID{i} Velocity Limit不足以跟随设定轨迹：'
                                   f'设备上限{limit}档（{limit*VELOCITY_UNIT:.3f}°/s），'
                                   f'当前配置需要{value}档（{value*VELOCITY_UNIT:.3f}°/s）')
        init.check_cancel(cancel)
        # 在任何力矩/目标写入前验证整机组读，避免到位后才发现监测不可用。
        self.prepare_reader(rows)
        self.read()
        progress('所选舵机状态组读已通过，开始配置')
        init.check_cancel(cancel)
        self.mutated = True
        targets = init.initialize(self.bus, rows, getattr(self, 'initialization_speed', init.INITIALIZE_SPEED_DEG_S),
                                  targets=targets, wheel_refs=refs, cancel=cancel,
                                  wheel_speed=getattr(self, 'initialization_wheel_speed', init.WHEEL_SPEED_DEG_S), read_state=self.read,
                                  speed_limit_deg_s=getattr(self, 'initialization_speed_limit', 10.),
                                  operating_modes=self.operating_modes, progress=progress)
        progress('回零完成，配置轨迹速度与通信看门狗')
        for i, value in units.items():
            init.check_cancel(cancel)
            # Nonzero device ceiling; host position slope sets nominal speeds.
            # 保留初始化已使用的设备加速度档位。主机按任务倍率后的加速度规划，
            # 不再叠加更慢的设备加速度滤波，减少连续小目标的跟随滞后。
            self.bus.write(i, 108, 4, init.PROFILE_ACCELERATION)
            self.bus.write(i, 112, 4, value)
        self.watchdog_set = True
        for i in self.ids:
            init.check_cancel(cancel)
            self.bus.write(i, 98, 1, 50)  # 1 second; active through drawing/holding.
        check_feedback(self.read(), targets, targets, operating_modes=self.operating_modes)
        self.last_sent = dict(targets)
        progress('初始化全部完成，保持所选舵机力矩')
        return targets

    def prepare_reader(self, rows):
        self.offsets = {i: rows[i]['offset'] for i in self.ids}
        self.readers = []
        self.config_cache = {}
        self.config_read_at = None
        for bus, ids in self.bus.routes(self.ids):
            for start, length in (*FEEDBACK_WINDOWS, CONFIG_WINDOW):
                packets = StatusPacketReader(bus.packet, bus.sdk, start)
                reader = bus.sdk.GroupSyncRead(bus.port, packets, start, length)
                for i in ids:
                    if not reader.addParam(i):
                        raise RuntimeError(f'无法为ID{i}建立状态组读')
                self.readers.append((bus, ids, packets, reader, start, length))

    def read(self):
        began = time.monotonic()
        self.last_read_timing = dict(segments=[], complete=False)
        clock_started = time.perf_counter()
        try:
            rows = self._read_cycle(began)
            self.last_read_timing['complete'] = True
            return rows
        finally:
            self.last_read_timing['total_ms'] = (time.perf_counter()-clock_started)*1000

    def _read_cycle(self, began):
        refresh = (self.config_read_at is None or
                   began-self.config_read_at >= CONFIG_READ_PERIOD)
        self.last_read_timing['config_refresh'] = refresh
        rows = {i: dict(self.config_cache.get(i, {})) for i in self.ids}
        self.rx_pending = True
        for bus, ids, packets, reader, start, length in self.readers:
            if (start, length) == CONFIG_WINDOW and not refresh:
                continue
            self.status_packets, self.reader = packets, reader
            for i, values in self._read_port(bus, ids, start, length).items():
                rows[i].update(values)
        if refresh:
            fields = dict(offset=init.FIELDS['offset'], **self.diagnostic_fields)
            self.config_cache = {i: {k: rows[i][k] for k, (a, n) in fields.items()
                                     if CONFIG_WINDOW[0] <= a and a+n <= sum(CONFIG_WINDOW)}
                                 for i in self.ids}
            self.config_read_at = began
        for i in self.ids:
            rows[i]['config_age_s'] = time.monotonic()-self.config_read_at
            if rows[i]['offset'] != self.offsets[i]:
                raise RuntimeError(f'ID{i} Homing Offset变化')
        self.rx_pending = False
        return rows

    def _read_port(self, bus, ids, start, length):
        # 不沿用上轮数据；分开发送与接收，覆盖SDK偏短的自动超时。
        self.last_read_failure = None
        self.status_packets.reset()
        self.reader.last_result = False
        for i in ids:
            self.reader.data_dict[i] = []
        self.rx_pending = True
        timing = dict(port=bus.port_name, address=start, size=length, count=len(ids),
                      tx_ms=0., rx_ms=0., result=None, complete=False)
        self.last_read_timing['segments'].append(timing)
        began = time.perf_counter()
        try:
            result = self.reader.txPacket()
        finally:
            timing['tx_ms'] = (time.perf_counter()-began)*1000
        timing['result'] = int(result)
        if result == bus.sdk.COMM_SUCCESS:
            bus.port.setPacketTimeoutMillis(SYNC_READ_TIMEOUT_MS)
            began = time.perf_counter()
            timing['result'] = None  # 接收抛异常时不能保留发送成功码冒充收取成功。
            try:
                result = self.reader.rxPacket()
                timing['result'] = int(result)
            finally:
                timing['rx_ms'] = (time.perf_counter()-began)*1000
        if result != bus.sdk.COMM_SUCCESS:
            missing = [i for i in ids if len(self.reader.data_dict.get(i, [])) != length]
            self.last_read_failure = dict(self.status_packets.failure or
                                          {'reason': 'transmit_or_group_receive_failure'},
                                          port=bus.port_name, address=start, size=length,
                                          uncollected_ids=missing)
            failed_id = self.last_read_failure.get('expected_id')
            detail = (f'；读取ID{failed_id}时中止' if failed_id is not None else '')
            error = self.last_read_failure.get('packet_error', 0)
            if error:
                detail += '；设备应答错误：'+bus.packet.getRxPacketError(error)
                status = self.last_read_failure.get('hardware_error_status')
                if status is not None:
                    detail += f'；Hardware Error Status(70)={status}'
                    if status & 1:
                        detail += '（输入电压报警）'
                voltage = self.last_read_failure.get('input_voltage_v')
                if voltage is not None:
                    detail += f'；该报警包电压{voltage:.1f}V'
            lost = StatusPacketLoss.matches(self.last_read_failure, bus.sdk)
            exception = StatusPacketLoss if lost else RuntimeError
            raise exception('状态同步读取失败：'+('设备返回报警状态包' if error else bus.packet.getTxRxResult(result))
                            +detail+'；本轮剩余数据未采齐，不能据此判断其他舵机掉线。详见events.log')
        rows = {}
        fields = {k: init.FIELDS[k] for k in ('mode', 'drive', 'offset', 'torque', 'error',
                                             'watchdog', 'position', 'velocity')}
        fields.update(self.diagnostic_fields)
        fields = {k: (a, n) for k, (a, n) in fields.items()
                  if start <= a and a+n <= start+length}
        for i in ids:
            if (not self.reader.isAvailable(i, start, length)
                    or len(self.reader.data_dict.get(i, [])) != length):
                raise RuntimeError(f'ID{i} 状态包缺失或长度异常')
            rows[i] = {k: self.reader.getData(i, address, size) for k, (address, size) in fields.items()}
            for key in ('offset', 'position', 'velocity', 'device_goal',
                        'position_trajectory', 'velocity_trajectory'):
                if key in rows[i]:
                    rows[i][key] = init.signed(rows[i][key])
            for key in ('pwm_raw', 'current_raw', 'goal_pwm', 'goal_current'):
                if key in rows[i] and rows[i][key] >= 32768:
                    rows[i][key] -= 65536
        timing['complete'] = True
        return rows

    def send(self, targets):
        # 量化后未改变的目标不反复重写，避免反复触发设备内部轨迹重规划。
        if set(targets) != set(self.ids):
            raise ValueError('发送目标必须恰好覆盖所选舵机')
        changed = {i: targets[i] for i in self.moving_ids if self.last_sent.get(i) != targets[i]}
        if changed:
            self.bus.group(116, 4, changed)
            self.last_sent.update(changed)

    def close(self):
        failed = []
        if self.bus is not None:
            try:
                if self.rx_pending:
                    # 失败批次可能还有迟到包。先广播停止，再排空接收缓冲，
                    # 防止旧状态包被后续卸力回读误认为新应答。
                    if self.mutated:
                        try:
                            self.bus.group(64, 1, {i: 0 for i in self.ids})
                        except Exception as exc:
                            print(f'通信异常后的卸力广播未确认：{exc}', flush=True)
                    try:
                        time.sleep(SYNC_READ_TIMEOUT_MS/1000)
                        # SDK clearPort()只flush输出，不会清除输入。
                        self.bus.port.ser.reset_input_buffer()
                    except Exception as exc:
                        print(f'清除迟到状态包失败：{exc}', flush=True)
                if self.mutated:
                    failed = self.bus.release(self.ids)
                if self.watchdog_set:
                    for i in self.ids:
                        try:
                            self.bus.write(i, 98, 1, 0)
                        except Exception:
                            if i not in failed:
                                failed.append(i)
            finally:
                self.bus.port.closePort()
        return failed


class Simulation:
    """离线指令预览，理想跟随；不声称模拟真实摩擦、滑移或舵机动态。"""
    def initialize(self, cancel):
        init.check_cancel(cancel)
        self.targets, _ = init.initialization_targets()
        return dict(self.targets)

    def read(self):
        return {i: dict(position=q, velocity=0, torque=1, mode=4, drive=0, error=0, watchdog=50)
                for i, q in self.targets.items()}

    def send(self, targets):
        self.targets = dict(targets)

    def close(self):
        return []


class Controller:
    """GUI通过队列与事件通信；不在GUI回调中读写串口。"""
    def __init__(self, cfg, hardware=True, port=init.DEFAULT_PORT, baud=1000000, backend=None):
        self.cfg = cfg
        self.ids = tuple(i for leg in cfg.legs for i in (*init.LEGS[leg], *init.WHEEL_PAIRS[leg]))
        self.j4_ids = tuple(init.LEGS[leg][3] for leg in cfg.legs)
        self.moving_ids = self.j4_ids + tuple(i for leg in cfg.legs for i in init.WHEEL_PAIRS[leg])
        self.io = backend or (Hardware(cfg, port, baud) if hardware else Simulation())
        self.hardware = hardware
        self.commands, self.events = queue.Queue(), queue.Queue()
        self.stop = threading.Event()
        self.pause = threading.Event()
        self.last_ui = time.monotonic()
        self.thread = None
        self.position = np.zeros(2)
        self.event_log = None
        self.last_torque = None

    def report_torque(self, rows):
        torque = {i: int(rows[i]['torque']) for i in self.ids}
        if torque != self.last_torque:
            self.last_torque = torque
            self.emit('torque', values=torque, enabled=sum(v == 1 for v in torque.values()))

    def heartbeat(self):
        self.last_ui = time.monotonic()

    def is_set(self):
        return self.stop.is_set() or time.monotonic()-self.last_ui > 2

    def start(self):
        self.thread = threading.Thread(target=self._run, name='robot-control', daemon=False)
        self.thread.start()

    def emit(self, kind, **values):
        if kind != 'telemetry':
            record = json.dumps(dict(time=time.time(), kind=kind, **values), ensure_ascii=False)
            try:
                print(record, flush=True)
            except OSError:
                pass
            if self.event_log is not None:
                try:
                    self.event_log.write(record+'\n')
                    self.event_log.flush()
                except OSError:
                    pass  # 诊断日志故障不能阻断设备退出清理。
        self.events.put(dict(kind=kind, **values))

    def _run(self):
        log = None
        last_feedback = None
        try:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            session = f'{"hardware" if self.hardware else "simulation"}_{time.time_ns()}'
            self.event_log = (OUTPUT / f'{session}.events.log').open('w', encoding='utf-8')
            self.emit('state', state='initializing', text='手绘模式：所选舵机设为Extended Position=4，回读确认后初始化')
            targets = self.io.initialize(self)
            rows = self.io.read()
            self.report_torque(rows)
            check_feedback(rows, targets, targets)
            self.emit('controller_settings', values={i: {k: rows[i].get(k) for k in DIAGNOSTIC_FIELDS}
                                                     for i in self.moving_ids},
                      travel_limits=TRAVEL_LIMITS, hard_error_ticks=TRAVEL_HARD_ERROR,
                      position_tolerance_deg=PATH_POSITION_TOLERANCE_DEG,
                      position_tolerance_ticks=PATH_POSITION_TOLERANCE_TICKS,
                      motion_limits=dict(wheel_speed_deg_s=self.cfg.wheel_speed,
                                         wheel_accel_deg_s2=self.cfg.wheel_accel,
                                         steer_speed_deg_s=self.cfg.steer_speed,
                                         steer_accel_deg_s2=self.cfg.steer_accel),
                      initialization_targets=targets,
                      expected_modes={i: PATH_OPERATING_MODES[i] for i in self.ids},
                      actual_modes={i: rows[i]['mode'] for i in self.ids},
                      rolling_left_sign=dict(zip(self.cfg.legs, map(int, self.cfg.left_sign))))
            self.emit('state', state='ready', text='初始化完成，所选舵机模式4已回读确认，全部保持力矩；请从圆点画轨迹')
            anchors = dict(targets)
            plan = None
            phase, elapsed, speed_scale = 'idle', 0., 0.
            settled = 0
            settling_since = None
            recovering, recovery_settled, recovery_since, overruns = False, 0, None, 0
            alignment_waiting, alignment_best_error, alignment_progress_time = False, 0, None
            follower = TravelFollower()
            last = time.monotonic()
            log = (OUTPUT / f'{session}.csv').open('w', newline='', encoding='utf-8')
            writer = csv.writer(log)
            writer.writerow(['monotonic_s', 'phase', 'command_x_mm', 'command_y_mm', 'path_s_mm',
                             *[f'goal_{i}' for i in self.moving_ids], *[f'actual_{i}' for i in self.moving_ids],
                             *[f'velocity_raw_{i}' for i in self.moving_ids],
                             *[f'torque_{i}' for i in self.ids],
                             *[f'voltage_v_{i}' for i in self.ids],
                             *[f'feedback_goal_{i}' for i in self.moving_ids],
                             *[f'{key}_{i}' for key in TRACE_FIELDS for i in self.moving_ids],
                             'config_age_s', 'communication_timing_json',
                             'speed_scale', 'follow_scale', 'follow_waiting'])
            while not self.is_set():
                begin = time.monotonic()
                rows = self.io.read()
                feedback_targets = dict(targets)  # 本次回读对应之前已发送的目标。
                last_feedback = dict(monotonic_s=time.monotonic(), phase=phase,
                                     targets=feedback_targets, rows=rows)
                self.report_torque(rows)
                dt = time.monotonic()-last
                last = time.monotonic()
                if dt > 0.3:
                    overruns += 1
                    if overruns >= 3:
                        raise RuntimeError('连续三轮控制周期超过300 ms，停止执行')
                    self.emit('notice', text=f'调度延迟{dt*1000:.0f} ms，冻结轨迹时间并保持力矩；不追赶目标')
                    if phase in ('align', 'travel'):
                        if not recovering:
                            recovery_since = time.monotonic()
                        recovering, recovery_settled = True, 0
                        speed_scale = 0.
                    dt = 0.  # 已发生的空白时间永不积分到下一条运动指令。
                else:
                    overruns = 0
                check_feedback(rows, targets, anchors, steering=phase != 'idle',
                               aligning=phase in ('align', 'align_settle'),
                               travelling=phase in ('travel', 'end_settle'))
                if recovering:
                    held = all(abs(rows[i]['velocity']) <= 1 for i in self.moving_ids)
                    recovery_settled = recovery_settled+1 if held else 0
                    if recovery_settled >= 3:
                        recovering = False
                        dt = 0.
                        self.emit('notice', text='连续三轮回读已停稳，保持所选舵机力矩，平滑恢复轨迹')
                    elif time.monotonic()-recovery_since > 10:
                        raise RuntimeError('调度延迟后等待停稳超时')
                try:
                    command = self.commands.get_nowait()
                except queue.Empty:
                    command = None
                if command is not None:
                    if phase != 'idle':
                        raise RuntimeError('运动期间不能替换轨迹')
                    plan = command
                    if np.linalg.norm(plan.raw[0]-self.position) > 1e-6:
                        raise RuntimeError('新轨迹起点与当前指令估计位置不一致')
                    current_q = np.array([(targets[i]-self.cfg.zero[k, 3])*TICK_DEG for k, i in enumerate(self.j4_ids)])
                    aligned = steering_targets(plan.heading[0], current_q, self.cfg)
                    align_time = alignment_duration(aligned-current_q, self.cfg)
                    anchors = dict(targets)
                    # Preflight the whole continuous branch against mode-4 bounds.
                    for angle in (float(plan.heading.min()), float(plan.heading.max())):
                        motion_targets(anchors, aligned+steering_increment(angle-plan.heading[0], self.cfg), plan.length, self.cfg)
                    plan.save(OUTPUT / 'last_plan.npz')
                    phase, elapsed, speed_scale = 'align', 0., 0.
                    alignment_waiting = False
                    follower = TravelFollower()
                    self.emit('state', state='aligning', text=f'轮爪静止，J4按回读对齐起始切线（计划{align_time:.1f}s，另加跟随等待）')
                alignment_errors = {i: abs(rows[i]['position']-targets[i]) for i in self.j4_ids}
                if phase == 'align':
                    error = max(alignment_errors.values())
                    if not alignment_waiting and error > ALIGN_WAIT_TICKS:
                        alignment_waiting = True
                        alignment_best_error, alignment_progress_time = error, time.monotonic()
                        speed_scale = 0.
                        self.emit('notice', text=f'J4对齐等待跟随：误差{alignment_errors} tick；保持当前目标及所选舵机力矩')
                    if alignment_waiting:
                        if error <= ALIGN_RESUME_TICKS:
                            alignment_waiting = False
                            dt = 0.  # 等待时间不累加到轨迹，避免恢复时追赶。
                            self.emit('notice', text='所选J4已跟上当前目标，继续对齐；所选舵机力矩保持开启')
                        elif error <= alignment_best_error-2:
                            alignment_best_error, alignment_progress_time = error, time.monotonic()
                        elif time.monotonic()-alignment_progress_time > ALIGN_STALL_SECONDS:
                            raise RuntimeError(f'J4对齐等待{ALIGN_STALL_SECONDS}s仍无有效进展，可能卡滞；误差{alignment_errors} tick')
                follow_scale = 1.
                if phase == 'travel':
                    follow_scale, transition = follower.update(rows, targets, time.monotonic())
                    if follower.waiting:
                        speed_scale = 0.
                    if transition == 'wait':
                        self.emit('notice', text=f'滚动等待跟随：误差{follower.errors} tick；'
                                  '固定当前目标，保持所选舵机力矩', feedback=last_feedback)
                    elif transition == 'resume':
                        dt, speed_scale = 0., 0.
                        self.emit('notice', text='滚动关节连续三轮已跟上并停稳，保持力矩，从零倍率继续')
                if (phase in ('align', 'travel') and not recovering
                        and not alignment_waiting and not follower.waiting):
                    # Time dilation keeps q, qdot continuous on pause/resume.
                    rate = min(self.cfg.steer_accel/(2*self.cfg.steer_speed),
                               self.cfg.wheel_accel/(2*self.cfg.wheel_speed))
                    desired = 0. if self.pause.is_set() else follow_scale
                    new_scale = float(np.clip(desired, speed_scale-rate*dt, speed_scale+rate*dt))
                    next_elapsed = elapsed+dt*(speed_scale+new_scale)/2
                    speed_scale = new_scale
                    if phase == 'align':
                        def alignment_goal(at_time):
                            u = min(1., at_time/align_time)
                            blend = 10*u**3-15*u**4+6*u**5
                            return motion_targets(anchors, current_q+blend*(aligned-current_q), 0, self.cfg)
                        # 只缩短本轮沿原对齐曲线的推进量，四腿共用进度。
                        # 限制新目标的超前量，避免较长控制周期一次跨过等待阈值。
                        next_elapsed = min(next_elapsed, align_time)
                        candidate = alignment_goal(next_elapsed)
                        if any(abs(candidate[i]-rows[i]['position']) > ALIGN_LEAD_TICKS for i in self.j4_ids):
                            lo, hi = elapsed, next_elapsed
                            for _ in range(20):
                                middle = (lo+hi)/2
                                candidate = alignment_goal(middle)
                                if all(abs(candidate[i]-rows[i]['position']) <= ALIGN_LEAD_TICKS for i in self.j4_ids):
                                    lo = middle
                                else:
                                    hi = middle
                            next_elapsed = lo
                        elapsed = next_elapsed
                        u = min(1., elapsed/align_time)
                        targets = alignment_goal(elapsed)
                        if u == 1:
                            phase, settled, settling_since = 'align_settle', 0, time.monotonic()
                            speed_scale = 0.
                    else:
                        def travel_goal(at_time):
                            _, angle, travel_distance = plan.sample(at_time)
                            return motion_targets(anchors, aligned+steering_increment(angle-plan.heading[0], self.cfg),
                                                  travel_distance, self.cfg)
                        next_elapsed = min(next_elapsed, plan.duration)
                        candidate = travel_goal(next_elapsed)
                        if any(abs(candidate[i]-rows[i]['position']) > TRAVEL_LIMITS[i][3]
                               for i in self.moving_ids):
                            # 全机只缩短共同进度，不修改几何路径和左右相反的滚动增量。
                            lo, hi = elapsed, next_elapsed
                            for _ in range(20):
                                middle = (lo+hi)/2
                                candidate = travel_goal(middle)
                                if all(abs(candidate[i]-rows[i]['position']) <= TRAVEL_LIMITS[i][3]
                                       for i in self.moving_ids):
                                    lo = middle
                                else:
                                    hi = middle
                            next_elapsed = lo
                            speed_scale = 0.  # 反馈裁剪后重新起步，不保留虚假的推进速度。
                        elapsed = next_elapsed
                        self.position, heading, distance = plan.sample(elapsed)
                        targets = motion_targets(anchors, aligned+steering_increment(heading-plan.heading[0], self.cfg), distance, self.cfg)
                        if elapsed >= plan.duration:
                            phase, settled, settling_since = 'end_settle', 0, time.monotonic()
                            speed_scale = 0.
                    init.check_cancel(self)
                    self.io.send(targets)
                elif phase in ('align_settle', 'end_settle'):
                    at_goal = all(abs(rows[i]['position']-targets[i]) <= PATH_POSITION_TOLERANCE_TICKS
                                  and abs(rows[i]['velocity']) <= 1
                                  for i in self.moving_ids)
                    settled = settled+1 if at_goal else 0
                    if settled >= 3 and not self.pause.is_set():
                        if phase == 'align_settle':
                            phase, elapsed, speed_scale = 'travel', 0., 0.
                            self.emit('state', state='running', text='沿平滑轨迹同向平移；机身朝向固定')
                        else:
                            phase = 'idle'
                            self.emit('state', state='ready', text='轨迹完成，全部保持力矩；可从当前圆点继续画线')
                    elif not at_goal and time.monotonic()-settling_since > 10:
                        raise RuntimeError('到位等待超时')
                distance_now = float(plan.travel(min(elapsed, plan.duration))) if plan is not None and phase in ('travel', 'end_settle') else 0
                writer.writerow([time.monotonic(), phase, *self.position, distance_now,
                                 *[targets[i] for i in self.moving_ids], *[rows[i]['position'] for i in self.moving_ids],
                                 *[rows[i]['velocity'] for i in self.moving_ids],
                                 *[rows[i]['torque'] for i in self.ids],
                                 *[rows[i]['input_voltage_raw']*.1 for i in self.ids],
                                 *[feedback_targets[i] for i in self.moving_ids],
                                 *[rows[i].get(key, '') for key in TRACE_FIELDS for i in self.moving_ids],
                                 max(rows[i].get('config_age_s', 0) for i in self.ids),
                                 json.dumps(getattr(self.io, 'last_read_timing', {}), separators=(',', ':')),
                                 speed_scale, follow_scale, follower.waiting])
                log.flush()
                self.emit('telemetry', xy=self.position.copy(), phase=phase,
                          voltage_v={i: rows[i]['input_voltage_raw']*.1 for i in self.ids},
                          paused=self.pause.is_set(), stopped=speed_scale == 0,
                          recovering=recovering,
                          alignment_waiting=alignment_waiting,
                          alignment_errors=alignment_errors,
                          follow_waiting=follower.waiting, follow_errors=follower.errors,
                          follow_scale=follow_scale, speed_scale=speed_scale,
                          progress=(min(1., elapsed/align_time) if phase == 'align' else
                                    min(1., elapsed/plan.duration) if phase == 'travel' else None),
                          q4=[(targets[i]-self.cfg.zero[k, 3])*TICK_DEG for k, i in enumerate(self.j4_ids)],
                          heading_world_deg=rolling_headings(
                              [(rows[i]['position']-self.cfg.zero[k, 3])*TICK_DEG
                               for k, i in enumerate(self.j4_ids)], self.cfg).tolist())
                self.stop.wait(max(0, PERIOD-(time.monotonic()-begin)))
            if not self.stop.is_set():
                raise RuntimeError('界面心跳中断，结束运动并卸力')
        except InterruptedError:
            self.emit('state', state='stopping', text='已中断初始化/运动，正在卸力')
        except Exception as exc:
            detail = getattr(exc, 'communication', None) or getattr(self.io, 'last_read_failure', None)
            if detail is None:
                detail = getattr(getattr(self.io, 'bus', None), 'last_read_failure', None)
            self.emit('error', text=str(exc), traceback=traceback.format_exc(),
                      communication_timing=getattr(self.io, 'last_read_timing', {}),
                      last_complete_feedback=last_feedback,
                      initialization_feedback=getattr(exc, 'initialization_feedback', None),
                      **({'communication': detail} if detail is not None else {}))
        finally:
            try:
                failed = self.io.close()
            except Exception as exc:
                failed = list(self.ids)
                self.emit('error', text=f'退出清理异常：{exc}')
            if log is not None:
                try:
                    log.close()
                except OSError as exc:
                    self.emit('error', text=f'日志关闭失败：{exc}')
            self.emit('released', failed=failed, changed=getattr(self.io, 'mutated', False))
            if self.event_log is not None:
                try:
                    self.event_log.close()
                except OSError:
                    pass
                self.event_log = None
