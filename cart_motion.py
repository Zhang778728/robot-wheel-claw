"""推车实机任务：共享MDH/初始化/通信，逐阶段IK与人工接触确认。

导入不连接设备。姿态、碰撞、接触力和机身定位没有传感器闭环。
"""
from dataclasses import dataclass, replace
import csv
import json
import math
from pathlib import Path
import queue
import threading
import time
import traceback

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline

import initialize_robot as init
from path_motion import (Hardware, settings, TICK_DEG, VELOCITY_UNIT,
                         derivative_max, TRACE_FIELDS, DIAGNOSTIC_FIELDS, steering_base)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'matlab_sim/output/cart_push'
IDS = init.ALL_IDS
CART_OPERATING_MODES = {i: (3 if i in init.POSITION_MODE_IDS else 4) for i in IDS}
INDEX = {i: k for k, i in enumerate(IDS)}
JOINT_SPEED = 3.0
JOINT_ACCEL = 1.0
HALF_SPEED = 1.374
REAR_SPEED = 2.0
CART_SPEED_SCALE = 2.0  # 仅推车；步态保留1倍，初始化使用公共独立速度。
PERIOD = .1
CART_POSITION_TOLERANCE_DEG = 3.0
CART_TCP_TOLERANCE_MM = 20.0
# 向下取整，34 tick约2.99°；35 tick已超过用户要求的3°。
CART_POSITION_TOLERANCE_TICKS = math.floor(CART_POSITION_TOLERANCE_DEG/TICK_DEG)
FOLLOW_PAUSE_TICKS = CART_POSITION_TOLERANCE_TICKS+1
# 保留4 tick的新目标余量，避免恰好在容差边界时无法推进也不进入等待。
FOLLOW_LEAD_TICKS = CART_POSITION_TOLERANCE_TICKS+4
FOLLOW_HARD_ERROR_TICKS = 48
FOLLOW_RESUME_SAMPLES = 3
OPEN_PHASE_TOLERANCE_DEG = 4.0
# 向下取整：45 tick约3.955°，46 tick已超过4°。
OPEN_PHASE_TOLERANCE_TICKS = math.floor(OPEN_PHASE_TOLERANCE_DEG/TICK_DEG)
OPEN_PHASE_PAUSE_TICKS = OPEN_PHASE_TOLERANCE_TICKS-8
OPEN_PHASE_RESUME_TICKS = OPEN_PHASE_TOLERANCE_TICKS-12
OPEN_PHASE_LEAD_TICKS = OPEN_PHASE_TOLERANCE_TICKS-4
IK_MAX_STEP_DEG = 15.0
CYCLE_PAUSE_SECONDS = .3
CYCLE_ABORT_SECONDS = .75  # 早于设备1秒看门狗；设备状态仍必须逐轮通过检查。
CYCLE_REPEAT_WINDOW_SECONDS = 10.
CYCLE_MAX_DELAYS = 3
CART_DIAGNOSTIC_FIELDS = dict(DIAGNOSTIC_FIELDS, pwm_limit=(36, 2), current_limit=(38, 2),
                              goal_pwm=(100, 2), goal_current=(102, 2),
                              input_voltage_raw=(144, 2), temperature_c=(146, 1))
CART_TRACE_FIELDS = TRACE_FIELDS + ('pwm_limit', 'current_limit', 'goal_pwm', 'goal_current',
                                    'input_voltage_raw', 'temperature_c',
                                    'position_p_gain', 'position_i_gain', 'position_d_gain')

JOINT_NAMES = {}
for _leg, _side in (('L1', '右前'), ('L2', '左前'), ('L3', '右后'), ('L4', '左后')):
    for _j, _id in enumerate(init.LEGS[_leg], 1):
        JOINT_NAMES[_id] = (_leg, _side, f'J{_j}')
    for _name, _id in zip(('左半爪', '右半爪'), init.WHEEL_PAIRS[_leg]):
        JOINT_NAMES[_id] = (_leg, _side, _name)


def joint_diagnostics(rows, targets):
    """同一轮回读与此前已发送目标比较；不使用本轮尚未发送的新目标。"""
    result = []
    for i in IDS:
        r = rows[i]
        leg, side, joint = JOINT_NAMES[i]
        error = targets[i]-r['position']
        item = dict(id=i, leg=leg, side=side, joint=joint, host_goal_tick=targets[i],
                    actual_tick=r['position'], error_tick=error, error_deg=error*TICK_DEG,
                    mode=r['mode'], torque=r['torque'], hardware_error=r['error'],
                    config_age_s=r.get('config_age_s'),
                    velocity_raw=r['velocity'], velocity_deg_s=r['velocity']*VELOCITY_UNIT)
        # 缺失字段保持为空，不用0伪造旧日志中没有采集的电压/温度。
        item.update({key: r.get(key) for key in CART_DIAGNOSTIC_FIELDS})
        for name, source, factor in (('current_a', 'current_raw', .00269),
                                      ('pwm_percent', 'pwm_raw', .113),
                                      ('voltage_v', 'input_voltage_raw', .1)):
            item[name] = r[source]*factor if source in r else None
        item['profile_lag_tick'] = (r['device_goal']-r['position_trajectory']
                                    if 'device_goal' in r and 'position_trajectory' in r else None)
        item['servo_error_tick'] = (r['position_trajectory']-r['position']
                                    if 'position_trajectory' in r else None)
        item['goal_mismatch_tick'] = targets[i]-r['device_goal'] if 'device_goal' in r else None
        result.append(item)
    return result


class AsyncTextLog:
    """有界队列隔离磁盘延迟；控制线程不等写盘，退出卸力后再排空。

    队列满或写盘失败会显式报错，不丢弃记录来掩盖故障。
    """
    def __init__(self, path, *, encoding='utf-8', newline=None, capacity=4096):
        self.file = path.open('w', encoding=encoding, newline=newline)
        self.pending = queue.Queue(maxsize=capacity)
        self.error = None
        self.closed = False
        self.worker = threading.Thread(target=self._run, name='cart-log-writer', daemon=True)
        self.worker.start()

    def _run(self):
        try:
            while True:
                item = self.pending.get()
                if item is None:
                    break
                operation, text = item
                if operation == 'write':
                    self.file.write(text)
                else:
                    self.file.flush()
        except Exception as exc:
            self.error = exc
        finally:
            try:
                self.file.close()
            except Exception as exc:
                self.error = self.error or exc

    def _put(self, item):
        if self.error is not None:
            raise RuntimeError(f'后台日志写入失败：{self.error}') from self.error
        if self.closed:
            raise RuntimeError('日志已关闭')
        try:
            self.pending.put_nowait(item)
        except queue.Full as exc:
            raise RuntimeError('日志写盘积压达到队列上限，停止任务以保留诊断记录') from exc

    def write(self, text):
        self._put(('write', text))
        return len(text)

    def flush(self):
        self._put(('flush', None))

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.worker.is_alive() and self.error is None:
            try:
                self.pending.put(None, timeout=5)
            except queue.Full as exc:
                raise RuntimeError('日志关闭超时，记录可能尚未全部落盘') from exc
        self.worker.join(timeout=5)
        if self.worker.is_alive():
            raise RuntimeError('日志写盘尚未结束，记录可能不完整')
        if self.error is not None:
            raise RuntimeError(f'后台日志写入失败：{self.error}') from self.error


class JointRecorder:
    """每轮24关节明细和会话峰值；仅使用已有回读，不增加串口操作。"""
    def __init__(self, path):
        self.file = AsyncTextLog(path, newline='', encoding='utf-8-sig')
        self.writer = None
        self.peaks = {}
        self.samples = 0

    def record(self, joints, now, stage, elapsed, manual_wait, follow_wait):
        context = dict(monotonic_s=now, stage=stage, elapsed_s=elapsed,
                       manual_wait=manual_wait, follow_wait=follow_wait)
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=[*context, *joints[0]])
            self.writer.writeheader()
        for j in joints:
            self.writer.writerow(dict(context, **j))
            p = self.peaks.setdefault(j['id'], dict(id=j['id'], leg=j['leg'], side=j['side'],
                                                    joint=j['joint'], max_error_tick=-1,
                                                    max_current_a=None, max_pwm_percent=None,
                                                    min_voltage_v=None, max_temperature_c=None))
            if abs(j['error_tick']) > p['max_error_tick']:
                p.update(max_error_tick=abs(j['error_tick']), error_stage=stage,
                         error_at_s=now, error_goal_tick=j['host_goal_tick'],
                         error_actual_tick=j['actual_tick'])
            for dest, source, use_min in (('max_current_a', 'current_a', False),
                                          ('max_pwm_percent', 'pwm_percent', False),
                                          ('min_voltage_v', 'voltage_v', True),
                                          ('max_temperature_c', 'temperature_c', False)):
                v = j[source]
                if v is not None:
                    if source in ('current_a', 'pwm_percent'):
                        v = abs(v)
                    p[dest] = v if p[dest] is None else (min if use_min else max)(p[dest], v)
        self.samples += 1
        self.file.flush()

    def close(self):
        self.file.close()


def follow_resume_tolerance(servo_id):
    """推车任务初始化后的各关节统一采用3°位置容差。"""
    return CART_POSITION_TOLERANCE_TICKS


def opening_phase_error(stage, rows, targets):
    """开爪两侧误差之和；闭合/滚动阶段继续使用原有独立相位保护。"""
    if stage is None or stage.kind != 'open':
        return 0
    pairs = tuple(init.WHEEL_PAIRS.values())
    selected = pairs if stage.leg == -1 else (pairs[stage.leg],)
    return max(abs(targets[left]+targets[right]-rows[left]['position']-rows[right]['position'])
               for left, right in selected)


class CartCycleGuard:
    """短暂延迟冻结轨迹；恢复轮也不推进，不把丢失的墙钟时间补到轨迹上。"""
    def __init__(self):
        self.holding = False
        self.stable = 0
        self.delays = []

    def observe(self, now, interval):
        if not math.isfinite(interval) or interval < 0:
            raise RuntimeError('推车控制周期读数无效')
        self.delays = [t for t in self.delays if now-t <= CYCLE_REPEAT_WINDOW_SECONDS]
        if interval >= CYCLE_ABORT_SECONDS:
            raise RuntimeError(f'推车控制周期严重超时：{interval*1000:.0f} ms（上限750 ms），停止执行')
        if interval > CYCLE_PAUSE_SECONDS:
            self.delays.append(now)
            self.holding, self.stable = True, 0
            if len(self.delays) >= CYCLE_MAX_DELAYS:
                raise RuntimeError('推车控制周期10秒内累计3次超过300 ms，停止执行')
            return False
        if self.holding:
            self.stable += 1
            if self.stable >= FOLLOW_RESUME_SAMPLES:
                self.holding = False
            return False
        return True


def cart_defaults():
    c = json.loads((ROOT / 'matlab_sim/data/cart_geometry.json').read_text(encoding='utf-8-sig'))
    c['ground_z_mm'] = -452.
    return c


def validate_config(c):
    for key, value in c.items():
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError(f'{key}必须为有限数')
    radius = settings().radius
    if (not c['tcp_is_claw_center'] or not 0 < c['near_handle_x_mm'] <= 1500
            or not 0 < c['handle_axis_height_mm'] <= 1500
            or abs(c['center_y_mm']) > 1000
            or not 0 < c['handle_diameter_mm'] < 20
            or not 0 < c['grip_half_spacing_mm'] < c['width_mm']/2-c['handle_diameter_mm']
            or c['open_distance_mm'] != 100 or c['claw_half_open_deg'] != 30
            or not 0 < c['capture_axis_distance_mm'] < radius-c['handle_diameter_mm']/2
            or not 0 <= c['push_distance_mm'] <= 500
            or not 0 < c['tcp_speed_mm_s'] <= 20):
        raise ValueError('检查小车X（0～1500 mm）、Y（±1000 mm）、抓点间距、管径、接入距离及推行距离（0～500 mm）；这些是输入范围，不代表可达空间')


class Kinematics:
    """MATLAB ik_four_leg_position的解析式，参数来自同一MDH文件。"""
    def __init__(self):
        settings()  # 校验原始MDH与编码器零位。
        p = json.loads((ROOT / 'matlab_sim/data/four_leg_mdh.json').read_text(encoding='utf-8-sig'))
        self.model_id = p['model_id']
        self.tool_rotation = np.array(p['tool_rotation_matrix'], dtype=float)
        self.zero = np.array(p['encoder_zero_ticks'])
        self.encoder_sign = np.asarray(p['encoder_joint_sign'], dtype=float)
        if self.encoder_sign.shape != (4, 4) or not np.isin(self.encoder_sign, [-1, 1]).all():
            raise ValueError('编码器到机械角符号必须是4×4的±1矩阵')
        self.hips = np.array(p['hip_positions_mm'], dtype=float)
        self.phi = np.array(p['mount_yaw_deg'], dtype=float)
        self.a1, self.a2 = p['mdh_a_mm'][1:3]
        # v3零位z3朝+v；沿用旧解析形式时，其有符号横向参数为-d3。
        self.b = -p['mdh_d_mm'][2]
        self.length = p['mdh_d_mm'][3]+p['tool_translation_mm'][2]

    def rotation(self, leg):
        c, s = np.cos(np.deg2rad(self.phi[leg])), np.sin(np.deg2rad(self.phi[leg]))
        return np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.]])

    def fk(self, leg, q):
        # v4中q1俯视顺时针；J2/J3仍沿+v，解析辅助角均取机械角的相反数。
        q1, q2, q3 = -np.deg2rad(q[:3])
        rho = self.a1+self.a2*np.sin(q2)+self.length*np.sin(q2+q3)
        x = rho*np.cos(q1)+self.b*np.sin(q1)
        y = rho*np.sin(q1)-self.b*np.cos(q1)
        z = -self.a2*np.cos(q2)-self.length*np.cos(q2+q3)
        return self.hips[leg]+self.rotation(leg) @ np.array([x, -y, -z])

    def angles(self, targets):
        return np.array([[self.encoder_sign[k, j]*(targets[i]-self.zero[k, j])*TICK_DEG
                          for j, i in enumerate(ids)] for k, ids in enumerate(init.LEGS.values())])

    def fk_pose(self, leg, q):
        """轮心完整位姿：位置沿用解析FK，姿态包含共享的J4到TCP旋转。"""
        gamma = np.deg2rad(self.phi[leg]-q[0])
        bend, wrist = np.deg2rad(q[1]+q[2]), np.deg2rad(180+q[3])
        def rz(a):
            c, s = np.cos(a), np.sin(a)
            return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        c, s = np.cos(bend), np.sin(bend)
        ry = np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])
        pose = np.eye(4)
        pose[:3, :3] = rz(gamma) @ ry @ np.diag([1., -1., -1.]) @ rz(wrist) @ self.tool_rotation
        pose[:3, 3] = self.fk(leg, q)
        return pose

    def ik_candidates(self, leg, point, previous, lower, upper):
        """返回带径向/肘分支标识的限位内解；不提前丢弃暂时较远的分支。"""
        p = self.rotation(leg).T @ (point-self.hips[leg])
        x, y, z = p[0], -p[1], -p[2]
        radial = x*x+y*y-self.b*self.b
        candidates = []
        if radial < -1e-8 or not lower[3] <= previous[3] <= upper[3]:
            return candidates
        for radial_branch, rho in enumerate((math.sqrt(max(0., radial)), -math.sqrt(max(0., radial)))):
            q1 = math.atan2(y, x)+math.atan2(self.b, rho)
            u, v = rho-self.a1, -z
            cosine = (u*u+v*v-self.a2**2-self.length**2)/(2*self.a2*self.length)
            if abs(cosine) > 1+1e-10:
                continue
            if abs(abs(cosine)-1) < 16*np.finfo(float).eps:
                cosine = float(np.sign(cosine))
            elbow = math.acos(np.clip(cosine, -1., 1.))
            for elbow_branch, q3 in enumerate((elbow, -elbow)):
                q2 = math.atan2(u, v)-math.atan2(self.length*math.sin(q3),
                                               self.a2+self.length*math.cos(q3))
                q = np.rad2deg([-q1, -q2, -q3])
                lo = np.ceil((lower[:3]-q-1e-9)/360)
                hi = np.floor((upper[:3]-q+1e-9)/360)
                if np.any(lo > hi):
                    continue
                turns = np.clip(np.round((previous[:3]-q)/360), lo, hi)
                candidate = np.r_[q+360*turns, previous[3]]
                if np.any(candidate < lower-1e-9) or np.any(candidate > upper+1e-9):
                    continue
                candidate = np.clip(candidate, lower, upper)
                if np.linalg.norm(self.fk(leg, candidate)-point) < 1e-6:
                    candidates.append(((radial_branch, elbow_branch), candidate))
        return candidates

    def ik(self, leg, point, previous, lower, upper):
        candidates = self.ik_candidates(leg, point, previous, lower, upper)
        if not candidates:
            raise ValueError(f'L{leg+1}设备限位内无逆解：{np.round(point, 2).tolist()} mm')
        return min((q for _, q in candidates), key=lambda q: np.sum((q-previous)**2))

    def ik_path(self, leg, points, previous, lower, upper):
        """预检整条采样路径的固定分支，选能从原姿态连续走到终点的一支。

        起点肘部伸直时保留两支；不在途中切换到另一肘形，不放宽限位或步长。
        这是固定解析分支的离散预检，不证明采样间或其他路径一定可行。
        """
        points, previous = np.asarray(points, dtype=float), np.asarray(previous, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or not np.isfinite(points).all()):
            raise ValueError('逆解路径必须包含有限XYZ采样点')
        if (np.any(previous < lower) or np.any(previous > upper)
                or np.linalg.norm(self.fk(leg, previous)-points[0]) > 1e-6):
            raise ValueError(f'L{leg+1}逆解路径起点与当前姿态或设备限位不一致')
        paths = {branch: ([previous.copy()], 0.)
                 for branch, q in self.ik_candidates(leg, points[0], previous, lower, upper)
                 if np.max(abs(q-previous)) <= 1e-6}
        if not paths:
            raise ValueError(f'L{leg+1}起点没有与当前姿态连续的逆解分支')
        for index, point in enumerate(points[1:], 1):
            remaining = {}
            reasons = []
            for branch, (path, cost) in paths.items():
                candidates = dict(self.ik_candidates(leg, point, path[-1], lower, upper))
                candidate = candidates.get(branch)
                if candidate is None:
                    reasons.append(f'{branch}无设备限位内解')
                    continue
                delta = candidate-path[-1]
                if np.max(abs(delta)) > IK_MAX_STEP_DEG:
                    reasons.append(f'{branch}相邻目标变化{np.max(abs(delta)):.2f}°')
                    continue
                path.append(candidate)
                remaining[branch] = (path, cost+float(delta @ delta))
            if not remaining:
                raise ValueError(f'L{leg+1}整段预检未找到可贯穿的固定逆解分支：'
                                 f'采样{index+1}/{len(points)}，TCP={np.round(point, 2).tolist()} mm；'
                                 +'；'.join(reasons)+'。请检查摆位与模型，未放宽设备限位或15°步长保护')
            paths = remaining
        return np.asarray(min(paths.values(), key=lambda item: item[1])[0])


@dataclass
class Stage:
    name: str
    kind: str
    leg: int
    curves: list
    duration: float
    goal: dict
    active: tuple
    gate: str = ''
    tcp_goal: object = None

    def sample(self, elapsed):
        u = float(np.clip(elapsed/self.duration, 0, 1))
        return {i: int(round(float(self.curves[k](u)))) for k, i in enumerate(IDS)}


def handle_axis_z(c):
    return c['ground_z_mm']+c['handle_axis_height_mm']


def rod_distance(point, c):
    radius = c['handle_diameter_mm']/2
    closest = np.array([c['near_handle_x_mm'],
                        np.clip(point[1], c['center_y_mm']-c['width_mm']/2+radius,
                                c['center_y_mm']+c['width_mm']/2-radius),
                        handle_axis_z(c)])
    return float(np.linalg.norm(point-closest))


def capture_geometry(model, leg, q, c, radius):
    """有限杆轴与轮爪平面的交点须在TCP +X半圆内；不代表接触或承重。"""
    pose = model.fk_pose(leg, q)
    point, rotation = pose[:3, 3], pose[:3, :3]
    center = np.array([c['near_handle_x_mm'], c['center_y_mm'], handle_axis_z(c)])
    normal_y = float(rotation[1, 2])
    height = float(point[2]-center[2])
    if abs(normal_y) < 1e-6:
        return dict(ok=False, height_above_handle_mm=height, handle_tcp_mm=None)
    along = -float(rotation[:, 2] @ (center-point))/normal_y
    local = rotation.T @ (center+np.array([0., along, 0.])-point)
    # 斜截管截面的最大半径，保守覆盖倾斜产生的椭圆。
    tube = c['handle_diameter_mm']/2/abs(normal_y)
    ok = (height >= 0 and abs(along)+c['handle_diameter_mm']/2 <= c['width_mm']/2
          and local[0] >= tube and np.linalg.norm(local[:2])+tube < radius)
    return dict(ok=bool(ok), height_above_handle_mm=height, handle_tcp_mm=local.tolist())


def build_plan(c, initial, rows, model, *, speed_scale=CART_SPEED_SCALE):
    """用实机回读限位预检全部阶段；不读取MATLAB仿真限位，不访问串口。"""
    validate_config(c)
    if not math.isfinite(speed_scale) or speed_scale <= 0:
        raise ValueError('推车速度倍率必须为有限正数')
    rolling = settings()
    radius = rolling.radius
    q = model.angles(initial)
    if np.max(abs(q[:, :3])) > 1e-8:
        raise ValueError('推车必须从初始化机械零位开始')
    feet = np.array([model.fk(k, q[k]) for k in range(4)])
    if np.max(abs(feet[:, 2]-radius-c['ground_z_mm'])) > 1:
        raise ValueError('地面须与零位TCP减轮半径一致：当前应为-452 mm')
    lower, upper = np.zeros((4, 4)), np.zeros((4, 4))
    for k, ids in enumerate(init.LEGS.values()):
        for j, i in enumerate(ids):
            lo, hi = init.initialization_bounds(i, rows[i])
            lower[k, j], upper[k, j] = np.sort(model.encoder_sign[k, j]*(np.array([lo, hi])-model.zero[k, j])*TICK_DEG)
    stages, current = [], dict(initial)
    signs = settings().left_sign

    def append(name, kind, leg, samples, minimum=1., gate='', tcp=None, origin=None):
        nonlocal current
        u = np.linspace(0., 1., len(samples))
        values = np.array([[sample[i] for i in IDS] for sample in samples], dtype=float)
        curves, duration = [], max(1., minimum)
        for j, i in enumerate(IDS):
            slopes = PchipInterpolator(u, values[:, j]).derivative()(u)
            slopes[0] = slopes[-1] = 0.
            spline = CubicHermiteSpline(u, values[:, j], slopes)
            curves.append(spline)
            speed = (HALF_SPEED if kind == 'open' else REAR_SPEED) if i in init.WHEEL_IDS else JOINT_SPEED
            duration = max(duration, derivative_max(spline, 1)*TICK_DEG/speed,
                           math.sqrt(derivative_max(spline, 2)*TICK_DEG/(JOINT_ACCEL*.5)))
        duration *= 1.05/speed_scale
        active = tuple(i for j, i in enumerate(IDS) if np.ptp(values[:, j]) > 1e-8)
        goal = {i: int(round(samples[-1][i])) for i in IDS}
        stage = Stage(name, kind, leg, curves, duration, goal, active, gate, tcp)
        # PCHIP节点导数的Hermite段保持单调；检查节点和中点的坐标及量化后TCP。
        for at in np.linspace(0, duration, 2*len(samples)-1):
            check = stage.sample(at)
            for i in IDS:
                bounds = init.initialization_bounds(i, rows[i])
                if not bounds[0] <= check[i] <= bounds[1]:
                    raise ValueError(f'{name} ID{i}目标超出设备坐标限位')
            if kind in ('approach', 'insert'):
                point = model.fk(leg, model.angles(check)[leg])
                segment = tcp-origin
                fraction = np.clip(np.dot(point-origin, segment)/np.dot(segment, segment), 0, 1)
                if np.linalg.norm(point-(origin+fraction*segment)) > 1.:
                    raise ValueError(f'{name}编码器量化后TCP偏离直线超过1 mm')
                if kind == 'approach' and rod_distance(point, c) < 99.:
                    raise ValueError(f'{name}在张开前越过100 mm边界')
                pose = model.fk_pose(leg, model.angles(check)[leg])
                below = np.array([c['near_handle_x_mm'], point[1], handle_axis_z(c)])-point
                if point[2] < handle_axis_z(c) or float(pose[:3, 0] @ below) <= 0:
                    raise ValueError(f'{name}须从把手上方向下接入TCP +X半圆')
            if kind == 'lift' and rod_distance(model.fk(leg, model.angles(check)[leg]), c) < 99.:
                raise ValueError(f'{name}闭合抬升路径越过100 mm把手边界')
        if kind == 'insert' and not capture_geometry(model, leg, model.angles(goal)[leg], c, radius)['ok']:
            raise ValueError(f'{name}杆截面未进入TCP +X半圆或轮心低于把手')
        stages.append(stage)
        current = goal

    def cartesian_points(start, end):
        count = max(81, math.ceil(np.linalg.norm(end-start))+1)
        u = np.linspace(0, 1, count)
        blend = 35*u**4-84*u**5+70*u**6-20*u**7
        return start+(end-start)*blend[:, None]

    def cartesian(name, kind, leg, start, end, joint_path, gate=''):
        nonlocal q
        samples = []
        for next_q in joint_path:
            goal = dict(current)
            for j, i in enumerate(tuple(init.LEGS.values())[leg]):
                goal[i] = model.zero[leg, j]+model.encoder_sign[leg, j]*next_q[j]/TICK_DEG
            samples.append(goal)
        q[leg] = joint_path[-1]
        append(name, kind, leg, samples, 2.2*np.linalg.norm(end-start)/c['tcp_speed_mm_s'], gate, end, start)

    pregrasp, capture = {}, {}
    for leg in (1, 0):  # L2左前 -> L1右前
        grip = np.array([c['near_handle_x_mm'], c['center_y_mm']+(1 if leg == 1 else -1)*c['grip_half_spacing_mm'],
                         handle_axis_z(c)])
        if rod_distance(feet[leg], c) <= 100:
            raise ValueError('初始TCP已太靠近圆杆，请调整小车X位置')
        pregrasp[leg] = grip+np.array([0., 0., c['open_distance_mm']])
        capture[leg] = grip+np.array([0., 0., c['capture_axis_distance_mm']])
        outside = pregrasp[leg].copy()
        outside[1] = c['center_y_mm']+(1 if leg == 1 else -1)*(c['width_mm']/2+c['open_distance_mm'])
        # J4翻转180°后TCP +X朝向下方把手；选最近的连续等效角。
        seed = q[leg].copy()
        turns_lo = math.ceil((lower[leg, 3]-180)/360)
        turns_hi = math.floor((upper[leg, 3]-180)/360)
        if turns_lo > turns_hi:
            raise ValueError(f'L{leg+1} J4限位内无向下抓取朝向')
        seed[3] = 180+360*np.clip(math.floor((seed[3]-180)/360+.5), turns_lo, turns_hi)
        approach_points = cartesian_points(outside, pregrasp[leg])
        insert_points = cartesian_points(pregrasp[leg], capture[leg])
        paths = []
        for _, lifted in model.ik_candidates(leg, outside, seed, lower[leg], upper[leg]):
            u = np.linspace(0., 1., 501)
            blend = 35*u**4-84*u**5+70*u**6-20*u**7
            lift_path = q[leg]+(lifted-q[leg])*blend[:, None]
            if min(rod_distance(model.fk(leg, v), c) for v in lift_path) < 100:
                continue
            try:
                joined = model.ik_path(leg, np.vstack((approach_points, insert_points[1:])),
                                       lifted, lower[leg], upper[leg])
            except ValueError:
                continue
            paths.append((float(np.sum((lifted-q[leg])**2)), lift_path, joined))
        if not paths:
            raise ValueError(f'L{leg+1}侧外抬高、上方接近及下抓路径无贯穿的设备限位内解；请调整小车摆位')
        _, lift_path, joint_path = min(paths, key=lambda p: p[0])
        samples = []
        for next_q in lift_path:
            goal = dict(current)
            for j, i in enumerate(tuple(init.LEGS.values())[leg]):
                goal[i] = model.zero[leg, j]+model.encoder_sign[leg, j]*next_q[j]/TICK_DEG
            samples.append(goal)
        append(f'L{leg+1}从把手侧外方抬高并转向下抓', 'lift', leg, samples, tcp=outside)
        split = len(approach_points)
        cartesian(f'L{leg+1}移至把手正上方100 mm', 'approach', leg, outside, pregrasp[leg], joint_path[:split])
        samples = []
        for u in np.linspace(0, 1, 81):
            b = 35*u**4-84*u**5+70*u**6-20*u**7
            goal = dict(current)
            for i in tuple(init.WHEEL_PAIRS.values())[leg]:
                goal[i] += 30*b/TICK_DEG  # 开合正号+ / +，与滚动正负号独立。
            samples.append(goal)
        append(f'L{leg+1}左右半爪各张开30°', 'open', leg, samples)
        gate = ('确认左前爪与把手接触、能够支撑且机身稳定，再抬右前腿。' if leg == 1
                else '确认双前爪均接触、支撑稳定，再对齐后轮。')
        cartesian(f'L{leg+1}用TCP +X半圆向下抓入把手', 'insert', leg, pregrasp[leg], capture[leg], joint_path[split-1:], gate)
    goal_q = q.copy()
    for leg in (2, 3):
        base = steering_base(0.0, rolling)[leg]
        lo, hi = math.ceil((lower[leg, 3]-base)/360), math.floor((upper[leg, 3]-base)/360)
        if lo > hi:
            raise ValueError('后轮J4限位内无+X方向解')
        goal_q[leg, 3] = base+360*np.clip(round((q[leg, 3]-base)/360), lo, hi)
    samples = []
    for u in np.linspace(0, 1, 161):
        b = 35*u**4-84*u**5+70*u**6-20*u**7
        goal = dict(current)
        for leg in (2, 3):
            i = tuple(init.LEGS.values())[leg][3]
            goal[i] = model.zero[leg, 3]+model.encoder_sign[leg, 3]*(q[leg, 3]+b*(goal_q[leg, 3]-q[leg, 3]))/TICK_DEG
        samples.append(goal)
    append('后轮L3/L4对齐+X', 'steer', -1, samples,
           gate='确认后轮方向、双前爪接触和机身支撑稳定，再开始推车。')
    if c['push_distance_mm'] > 0:
        samples = []
        for u in np.linspace(0, 1, 201):
            b = 35*u**4-84*u**5+70*u**6-20*u**7
            goal = dict(current)
            roll = c['push_distance_mm']*b/radius*180/math.pi/TICK_DEG
            for leg in (2, 3):
                left, right = tuple(init.WHEEL_PAIRS.values())[leg]
                goal[left] += signs[leg]*roll
                goal[right] -= signs[leg]*roll
            samples.append(goal)
        append('后轮推进，双前爪保持', 'push', -1, samples)
    return stages


class CartHardware(Hardware):
    """复用已有初始化和组读，只扩展任务所需的24关节目标发送。"""
    operating_modes = CART_OPERATING_MODES
    diagnostic_fields = CART_DIAGNOSTIC_FIELDS
    motion_speed_scale = CART_SPEED_SCALE

    def prepare_reader(self, rows):
        self.initial_rows = rows
        super().prepare_reader(rows)

    def initialize(self, cancel):
        targets = super().initialize(cancel)
        profiles = {i: math.ceil((HALF_SPEED if i in init.WHEEL_IDS[:4] else
                                 REAR_SPEED if i in init.WHEEL_IDS else JOINT_SPEED)
                                *self.motion_speed_scale/VELOCITY_UNIT)
                    for i in IDS}
        if hasattr(self, 'wheel_profile_speed'):
            profiles.update({i: math.ceil(self.wheel_profile_speed/VELOCITY_UNIT)
                             for i in init.WHEEL_IDS})
        if any(profiles[i] > self.initial_rows[i]['velocity_limit'] for i in IDS):
            raise RuntimeError('设备速度上限不足以执行推车参数')
        init.check_cancel(cancel)
        self.bus.group(112, 4, profiles)
        rows = self.read()
        if any(rows[i]['profile_velocity'] != profiles[i] for i in IDS):
            raise RuntimeError('推车速度配置回读不一致')
        self.initial_rows = {i: dict(r, mode=rows[i]['mode']) for i, r in self.initial_rows.items()}
        return targets

    def send(self, targets):
        changed = {i: targets[i] for i in IDS if self.last_sent.get(i) != targets[i]}
        if changed:
            self.bus.group(116, 4, changed)
            self.last_sent.update(changed)


class CartController:
    # 其他独立任务复用通信/监控循环，通过这些钩子提供自身规划和文案。
    output_dir = OUTPUT
    task_name = '推车'
    ready_text = '全部阶段预检完成。确认小车摆位、机器人已放稳，再开始左前腿L2。'
    done_text = '推车指令完成，24舵机保持力矩；实际位移未测量'
    motion_speed_scale = CART_SPEED_SCALE

    def make_plan(self, initial):
        return build_plan(self.config, initial, self.io.initial_rows, self.model,
                          speed_scale=self.motion_speed_scale)

    def endpoint_ok(self, stage, rows):
        return self.endpoint_status(stage, rows)['ok']

    def endpoint_status(self, stage, rows):
        """返回同一到位判据的数值依据；TCP位置由编码器和模型推算。"""
        if stage.tcp_goal is None:
            return dict(ok=True, error_mm=None, capture_ok=True)
        q = self.model.angles({i: rows[i]['position'] for i in IDS})
        point = self.model.fk(stage.leg, q[stage.leg])
        error = float(np.linalg.norm(point-stage.tcp_goal))
        capture_ok = True
        geometry = {}
        if stage.kind == 'approach':
            pose = self.model.fk_pose(stage.leg, q[stage.leg])
            below = np.array([self.config['near_handle_x_mm'], point[1], handle_axis_z(self.config)])-point
            capture_ok = bool(point[2] >= handle_axis_z(self.config) and pose[:3, 0] @ below > 0)
        if stage.kind == 'insert':
            geometry = capture_geometry(self.model, stage.leg, q[stage.leg], self.config, self.io.cfg.radius)
            capture_ok = geometry['ok']
        return dict(ok=error <= CART_TCP_TOLERANCE_MM and capture_ok,
                    error_mm=error, tolerance_mm=CART_TCP_TOLERANCE_MM,
                    actual_mm=point.tolist(), target_mm=np.asarray(stage.tcp_goal).tolist(),
                    capture_ok=capture_ok, grasp_geometry=geometry)

    def __init__(self, config, port=init.DEFAULT_PORT, baud=1000000):
        self.config = dict(config)
        self.events, self.commands = queue.Queue(), queue.Queue()
        self.stop = threading.Event()
        self.last_ui = time.monotonic()
        self.model = Kinematics()
        self.io = CartHardware(replace(settings(), wheel_speed=REAR_SPEED*self.motion_speed_scale,
                                      steer_speed=JOINT_SPEED*self.motion_speed_scale), port, baud)
        self.io.motion_speed_scale = self.motion_speed_scale
        self.event_log = None
        self.last_feedback = None
        self.thread = None
        self.last_joints = []
        self.last_endpoint = None

    def snapshot_joints(self, reason):
        if self.last_joints:
            front = [j for j in self.last_joints if j['leg'] in ('L1', 'L2') and j['joint'].startswith('J')]
            text = '；'.join(f'{j["side"]}{j["joint"]}/ID{j["id"]}：'
                            f'{j["actual_tick"]}→{j["host_goal_tick"]}，差{j["error_tick"]:+d} tick'
                            for j in front)
            self.emit('joint_snapshot', reason=reason, text=text, joints=self.last_joints,
                      monotonic_s=self.last_feedback['monotonic_s'], stage=self.last_feedback['stage'])

    def is_set(self):
        return self.stop.is_set() or time.monotonic()-self.last_ui > 2

    def emit(self, kind, **values):
        event = dict(kind=kind, **values)
        if kind != 'telemetry' and self.event_log:
            try:
                self.event_log.write(json.dumps(dict(time=time.time(), **event), ensure_ascii=False)+'\n')
                self.event_log.flush()
            except (OSError, RuntimeError) as exc:
                event['log_error'] = str(exc)  # 日志失败不阻断退出卸力及界面状态通知。
        self.events.put(event)

    def start(self):
        self.thread = threading.Thread(target=self.run, name=f'{self.task_name}-hardware', daemon=False)
        self.thread.start()

    def check(self, rows, targets, initial, stage):
        for i in IDS:
            r = rows[i]
            if r['torque'] != 1 or r['error'] or r['mode'] != self.io.operating_modes[i] or r['drive'] or r['watchdog'] != 50:
                raise RuntimeError(f'ID{i}状态异常：期望mode={self.io.operating_modes[i]}，'
                                   f'实测mode={r["mode"]}、torque={r["torque"]}、'
                                   f'error={r["error"]}、drive={r["drive"]}、watchdog={r["watchdog"]}')
            lo, hi = init.initialization_bounds(i, self.io.initial_rows[i])
            if not lo-8 <= r['position'] <= hi+8:
                raise RuntimeError(f'ID{i}实测位置超出本次设备坐标限位')
            if abs(r['position']-targets[i]) > (FOLLOW_HARD_ERROR_TICKS if stage and i in stage.active
                                               else CART_POSITION_TOLERANCE_TICKS):
                raise RuntimeError(f'ID{i}偏离当前{self.task_name}目标：目标{targets[i]}，实测{r["position"]}')
        for leg, (left, right) in init.WHEEL_PAIRS.items():
            actual = rows[left]['position']+rows[right]['position']-initial[left]-initial[right]
            expected = targets[left]+targets[right]-initial[left]-initial[right]
            # 张开后的接入、保持和推车沿用开爪容差，避免换阶段回落到16 tick。
            # 闭合轮爪（含步态）的原有相位保护仍独立保留。
            tolerance = OPEN_PHASE_TOLERANCE_TICKS if expected != 0 else 16
            if not -16 <= actual <= getattr(self, 'max_opening_deg', 60.)/TICK_DEG+16 or abs(actual-expected) > tolerance:
                raise RuntimeError(f'{leg}推车开合相位异常：实测{actual*TICK_DEG:.2f}°，目标{expected*TICK_DEG:.2f}°')

    def run(self):
        log = None
        joint_log = None
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            stem = self.output_dir / f'hardware_{time.time_ns()}'
            self.event_log = AsyncTextLog(stem.with_suffix('.events.log'))
            self.emit('state', state='initializing', text=f'{self.task_name}模式：J1～J3设Position=3，J4/轮爪设Extended Position=4；回读确认后初始化')
            initial = targets = self.io.initialize(self)
            mode_rows = self.io.read()
            self.emit('configuration', **{('cart' if self.task_name == '推车' else 'gait'): self.config}, initial_targets=initial,
                      kinematics_model_id=self.model.model_id,
                      encoder_joint_sign=self.model.encoder_sign.tolist(),
                      tool_rotation_matrix=self.model.tool_rotation.tolist(),
                      initial_tcp_poses=[self.model.fk_pose(k, q).tolist()
                                         for k, q in enumerate(self.model.angles(initial))],
                      expected_modes=self.io.operating_modes,
                      motion_speed_scale=self.motion_speed_scale,
                      logging_backend='bounded_async',
                      log_s_meaning='diagnostics_serialization_and_enqueue',
                      motion_limits=dict(joint_speed_deg_s=JOINT_SPEED*self.motion_speed_scale,
                                         joint_accel_deg_s2=JOINT_ACCEL*self.motion_speed_scale**2,
                                         half_speed_deg_s=HALF_SPEED*self.motion_speed_scale,
                                         rear_speed_deg_s=REAR_SPEED*self.motion_speed_scale),
                      position_tolerance_deg=CART_POSITION_TOLERANCE_DEG,
                      position_tolerance_ticks=CART_POSITION_TOLERANCE_TICKS,
                      follow_pause_ticks=FOLLOW_PAUSE_TICKS,
                      follow_lead_ticks=FOLLOW_LEAD_TICKS,
                      follow_hard_error_ticks=FOLLOW_HARD_ERROR_TICKS,
                      cycle_pause_seconds=CYCLE_PAUSE_SECONDS,
                      cycle_abort_seconds=CYCLE_ABORT_SECONDS,
                      cycle_repeat_window_seconds=CYCLE_REPEAT_WINDOW_SECONDS,
                      cycle_max_delays=CYCLE_MAX_DELAYS,
                      actual_modes={i: mode_rows[i]['mode'] for i in IDS},
                      controller_settings={i: {k: mode_rows[i][k] for k in CART_DIAGNOSTIC_FIELDS}
                                           for i in IDS},
                      device_limits={i: [r['min'], r['max']] for i, r in self.io.initial_rows.items()},
                      rolling_left_sign=settings().left_sign.tolist())
            # 规划阶段保持组读/看门狗心跳；计算线程不接触设备。
            result = queue.Queue()
            def plan_worker():
                try:
                    result.put(self.make_plan(initial))
                except Exception as exc:
                    result.put(exc)
            planner = threading.Thread(target=plan_worker, daemon=True)
            planner.start()
            self.check(mode_rows, targets, initial, None)
            self.emit('state', state='planning', text='初始化完成，J1～J3模式3、J4/轮爪模式4已回读确认，24舵机保持；正在预检全部阶段逆解和设备限位')
            stages, stage, index = None, None, -1
            waiting, elapsed, scale, settled = True, 0., 0., 0
            catch_since, best, progress, settling_since = None, None, None, None
            phase_best, phase_progress = 0, 0.
            catch_settled = 0
            cycle_guard = CartCycleGuard()
            previous_log_seconds = previous_send_seconds = 0.
            last = time.monotonic()
            log = AsyncTextLog(stem.with_suffix('.csv'), newline='')
            joint_log = JointRecorder(stem.with_suffix('.joints.csv'))
            self.emit('notice', text=f'关节诊断日志：{stem.with_suffix(".joints.csv")}；误差=目标−实测')
            last_joint_ui = -math.inf
            last_endpoint_notice = -math.inf
            writer = csv.writer(log)
            writer.writerow(['monotonic_s', 'stage', 'elapsed_s', 'manual_wait',
                             'cycle_s', 'read_s', 'previous_log_s', 'previous_send_s',
                             *[f'feedback_goal_{i}' for i in IDS], *[f'actual_{i}' for i in IDS],
                             *[f'velocity_{i}' for i in IDS], *[f'torque_{i}' for i in IDS],
                             *[f'{key}_{i}' for key in CART_TRACE_FIELDS for i in IDS]])
            while not self.is_set():
                begin = time.monotonic()
                rows = self.io.read()
                now = time.monotonic()
                dt, last = now-last, now
                self.last_timing = dict(cycle_s=dt, read_s=now-begin,
                                        previous_log_s=previous_log_seconds,
                                        previous_send_s=previous_send_seconds)
                previous_send_seconds = 0.
                self.last_feedback = dict(monotonic_s=now, stage=stage.name if stage else '等待/规划',
                                          targets=targets, rows=rows)
                log_begin = time.monotonic()
                self.last_joints = joint_diagnostics(rows, targets)
                joint_log.record(self.last_joints, now, self.last_feedback['stage'], elapsed,
                                 waiting, catch_since is not None)
                writer.writerow([now, stage.name if stage else '', elapsed, waiting,
                                 dt, now-begin, previous_log_seconds, self.last_timing['previous_send_s'],
                                 *[targets[i] for i in IDS], *[rows[i]['position'] for i in IDS],
                                 *[rows[i]['velocity'] for i in IDS], *[rows[i]['torque'] for i in IDS],
                                 *[rows[i].get(key, '') for key in CART_TRACE_FIELDS for i in IDS]])
                log.flush()
                previous_log_seconds = time.monotonic()-log_begin
                self.last_timing.update(log_s=previous_log_seconds,
                                        feedback_age_s=time.monotonic()-now)
                # 故障回读先入有界写盘队列，卸力后排空；控制线程不等待磁盘。
                self.check(rows, targets, initial, stage if not waiting else None)
                cycle_ready = True
                if stage is not None and not waiting:
                    was_holding = cycle_guard.holding
                    interval = max(dt, self.last_timing['feedback_age_s'])
                    cycle_ready = cycle_guard.observe(now, interval)
                    if not cycle_ready:
                        scale, dt, settled = 0., 0., 0
                        if interval > CYCLE_PAUSE_SECONDS:
                            self.emit('notice', text=f'{self.task_name}控制周期延迟{interval*1000:.0f} ms；保持当前目标，等待连续三轮正常回读',
                                      timing=self.last_timing)
                        elif was_holding and not cycle_guard.holding:
                            self.emit('notice', text='控制周期连续三轮恢复正常；从零时间倍率继续，不补走延迟时间',
                                      timing=self.last_timing)
                if stages is None and not result.empty():
                    stages = result.get_nowait()
                    if isinstance(stages, Exception):
                        raise stages
                    self.emit('plan', branch_selection='whole_leg_fixed_radial_elbow',
                              stages=[dict(name=s.name, seconds=s.duration, gate=s.gate,
                                           goal_ticks=s.goal,
                                           tcp_goal_mm=None if s.tcp_goal is None else s.tcp_goal.tolist())
                                      for s in stages])
                    self.emit('state', state='waiting', text=self.ready_text)
                try:
                    command = self.commands.get_nowait()
                except queue.Empty:
                    command = None
                if command == 'continue' and stages is not None and waiting and index < len(stages)-1:
                    index += 1
                    stage = stages[index]
                    waiting, elapsed, scale, settled = False, 0., 0., 0
                    catch_since = settling_since = None
                    self.emit('state', state='moving', text=stage.name)
                    dt = 0.
                if stage is not None and not waiting and cycle_ready:
                    errors = {i: abs(rows[i]['position']-targets[i]) for i in stage.active}
                    phase_error = opening_phase_error(stage, rows, targets)
                    if catch_since is None and (any(e >= FOLLOW_PAUSE_TICKS for e in errors.values())
                                                or phase_error >= OPEN_PHASE_PAUSE_TICKS):
                        catch_since, best, progress, scale = now, dict(errors), {i: now for i in errors}, 0.
                        phase_best, phase_progress = phase_error, now
                        catch_settled = 0
                        self.emit('notice', text='等待当前阶段关节跟上，固定目标并保持24个力矩'
                                  +(f'；开爪两侧合计误差{phase_error} tick，恢复要求≤{OPEN_PHASE_RESUME_TICKS} tick'
                                    if stage.kind == 'open' else ''))
                        self.snapshot_joints('开始等待跟随')
                    if catch_since is not None:
                        for i, error in errors.items():
                            if error <= follow_resume_tolerance(i) or error <= best[i]-2:
                                best[i], progress[i] = error, now
                            elif now-progress[i] > 10:
                                raise RuntimeError(f'ID{i}{self.task_name}阶段保持目标10秒仍未收敛：{error} tick'
                                                   f'（中途恢复须≤{follow_resume_tolerance(i)} tick）')
                        if stage.kind == 'open':
                            if phase_error <= OPEN_PHASE_RESUME_TICKS or phase_error <= phase_best-2:
                                phase_best, phase_progress = phase_error, now
                            elif now-phase_progress > 10:
                                raise RuntimeError(f'开爪相位保持目标10秒仍未收敛：{phase_error} tick'
                                                   f'（恢复须≤{OPEN_PHASE_RESUME_TICKS} tick）')
                        ready = (all(e <= follow_resume_tolerance(i) and abs(rows[i]['velocity']) <= 1
                                     for i, e in errors.items())
                                 and phase_error <= OPEN_PHASE_RESUME_TICKS)
                        catch_settled = catch_settled+1 if ready else 0
                        if catch_settled >= FOLLOW_RESUME_SAMPLES:
                            catch_since, dt = None, 0.
                            self.emit('notice', text='跟随误差连续三轮满足中途恢复条件，从零时间倍率继续；阶段终点仍单独检查')
                            self.snapshot_joints('满足中途恢复条件')
                        elif now-catch_since > 30:
                            raise RuntimeError(f'{self.task_name}阶段跟随等待超时')
                    if catch_since is None and elapsed < stage.duration:
                        # 半数加速度留给时间倍率恢复；反馈冻结不承诺连续加速度。
                        new_scale = min(1., scale+dt*JOINT_ACCEL*self.motion_speed_scale/(2*JOINT_SPEED))
                        proposed = min(stage.duration, elapsed+dt*(scale+new_scale)/2)
                        candidate = stage.sample(proposed)
                        if (any(abs(candidate[i]-rows[i]['position']) > FOLLOW_LEAD_TICKS for i in stage.active)
                                or opening_phase_error(stage, rows, candidate) > OPEN_PHASE_LEAD_TICKS):
                            scale = 0.
                        else:
                            init.check_cancel(self)
                            feedback_age = time.monotonic()-now
                            if feedback_age > CYCLE_PAUSE_SECONDS:
                                raise RuntimeError(f'下发目标前回读已过期{feedback_age*1000:.0f} ms，停止执行')
                            elapsed, scale, targets = proposed, new_scale, candidate
                            send_begin = time.monotonic()
                            self.io.send(targets)
                            previous_send_seconds = time.monotonic()-send_begin
                    elif elapsed >= stage.duration:
                        if settling_since is None:
                            settling_since = now
                        pending = [i for i in stage.active
                                   if abs(rows[i]['position']-targets[i]) > CART_POSITION_TOLERANCE_TICKS
                                   or abs(rows[i]['velocity']) > 1]
                        endpoint = self.endpoint_status(stage, rows)
                        at_goal = not pending and endpoint['ok']
                        settled = settled+1 if at_goal else 0
                        self.last_endpoint = dict(stage=stage.name, monotonic_s=now,
                                                  pending_joint_ids=pending, stable_samples=settled,
                                                  **endpoint)
                        detail = ('关节误差及停稳已达标' if not pending else f'关节待到位/停稳ID：{pending}')
                        if endpoint['error_mm'] is not None:
                            detail += (f'；模型TCP误差{endpoint["error_mm"]:.2f} mm'
                                       f'（要求≤{endpoint["tolerance_mm"]:g} mm）')
                        if not endpoint['capture_ok']:
                            detail += '；接入几何条件未满足'
                        if settled >= 3:
                            self.snapshot_joints('阶段到位：'+stage.name)
                            if stage.gate or index == len(stages)-1:
                                waiting = True
                                self.emit('state', state='done' if index == len(stages)-1 else 'waiting',
                                          text=stage.gate if index < len(stages)-1 else self.done_text)
                            else:
                                index += 1
                                stage = stages[index]
                                elapsed, scale, settled = 0., 0., 0
                                catch_since = settling_since = None
                                self.emit('state', state='moving', text=stage.name)
                        elif now-settling_since > 20:
                            raise RuntimeError(f'阶段到位确认超过20秒：{detail}；停止执行')
                        elif now-last_endpoint_notice >= 1:
                            self.emit('notice', text=f'{stage.name}：指令已发完，等待到位；{detail}；'
                                      f'连续达标{settled}/3轮', endpoint=self.last_endpoint)
                            last_endpoint_notice = now
                self.emit('telemetry', enabled=sum(r['torque'] == 1 for r in rows.values()),
                          progress=elapsed/stage.duration if stage else 0.,
                          joints=self.last_joints if now-last_joint_ui >= .5 else None,
                          monotonic_s=now)
                if now-last_joint_ui >= .5:
                    last_joint_ui = now
                self.stop.wait(max(0., PERIOD-(time.monotonic()-begin)))
            if not self.stop.is_set():
                raise RuntimeError('界面心跳中断')
        except InterruptedError:
            self.emit('notice', text='用户中止，正在卸力')
        except Exception as exc:
            self.snapshot_joints('异常前最近完整回读（通信异常时可能不是当前状态）')
            self.emit('error', text=str(exc), traceback=traceback.format_exc(),
                      timing=getattr(self, 'last_timing', None),
                      feedback=self.last_feedback,
                      endpoint=self.last_endpoint,
                      initialization_feedback=getattr(exc, 'initialization_feedback', None),
                      communication=getattr(exc, 'communication', None) or self.io.last_read_failure
                                    or getattr(self.io.bus, 'last_read_failure', None))
        finally:
            try:
                failed = self.io.close()
            except Exception as exc:
                failed = list(IDS)
                self.events.put(dict(kind='error', text=f'卸力清理异常：{exc}'))
            try:
                self.emit('released', failed=failed, changed=self.io.mutated)
            finally:
                try:
                    if joint_log:
                        self.emit('joint_summary', samples=joint_log.samples,
                                  joints=list(joint_log.peaks.values()))
                finally:
                    for sink in (joint_log, log, self.event_log):
                        if sink is not None:
                            try:
                                sink.close()
                            except Exception as exc:
                                self.events.put(dict(kind='error', text=f'卸力后日志收尾失败：{exc}'))
