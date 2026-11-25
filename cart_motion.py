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
ROD_LIFT_SPREAD_SPEEDUP = 5.0
REAR_SPEED = 2.0
CART_SPEED_SCALE = 2.0  # 仅推车；步态保留1倍，初始化使用公共独立速度。
L2_ENCODER_IDS = tuple(range(6, 12))
ENCODER_MAX_STEP_TICKS = 256


def encoder_adjustment_stage(request, targets, initial, rows):
    """Validate a manual command before any write; invalid input leaves holding unchanged."""
    if not isinstance(request, dict) or not request or any(type(i) is not int or i not in L2_ENCODER_IDS for i in request):
        raise ValueError('只能调节L2的ID6～11')
    goal = dict(targets)
    for i, value in request.items():
        if type(value) is not int:
            raise ValueError(f'ID{i}编码器目标必须为整数tick')
        lo, hi = init.initialization_bounds(i, rows[i])
        if not lo <= value <= hi:
            raise ValueError(f'ID{i}目标{value} tick超过限位[{lo}, {hi}]，无法达到；保持原目标，不卸力')
        if abs(value-targets[i]) > ENCODER_MAX_STEP_TICKS:
            raise ValueError(f'ID{i}单次调节超过{ENCODER_MAX_STEP_TICKS} tick，请分次调整；保持原目标，不卸力')
        goal[i] = value
    phase = goal[10]+goal[11]-initial[10]-initial[11]
    if not 0 <= phase <= 60/TICK_DEG:
        raise ValueError('ID10/11合计开合相位超过0～60°任务范围，无法达到；保持原目标，不卸力')
    active = tuple(i for i in IDS if goal[i] != targets[i])
    if not active:
        raise ValueError('目标未改变，继续保持')
    duration = 1.
    curves = []
    for i in IDS:
        delta = abs(goal[i]-targets[i])*TICK_DEG
        speed = HALF_SPEED if i in init.WHEEL_IDS else JOINT_SPEED
        duration = max(duration, 1.5*delta/speed, math.sqrt(12*delta/JOINT_ACCEL))
        curves.append(CubicHermiteSpline([0., 1.], [targets[i], goal[i]], [0., 0.]))
    return Stage('L2编码器手动调节', 'encoder', 1, curves, duration*1.05, goal, active)
PERIOD = .1
CART_POSITION_TOLERANCE_DEG = 3.0
CART_TCP_TOLERANCE_MM = 30.0
ROD_PRECISION_HOLD_MARGIN_MM = 10.0
# 向下取整，34 tick约2.99°；35 tick已超过用户要求的3°。
CART_POSITION_TOLERANCE_TICKS = math.floor(CART_POSITION_TOLERANCE_DEG/TICK_DEG)
FOLLOW_PAUSE_TICKS = CART_POSITION_TOLERANCE_TICKS+1
# 保留4 tick的新目标余量，避免恰好在容差边界时无法推进也不进入等待。
FOLLOW_LEAD_TICKS = CART_POSITION_TOLERANCE_TICKS+4
FOLLOW_HARD_ERROR_TICKS = 48
FOLLOW_RESUME_SAMPLES = 3
ROD_OPEN_PHASE_TOLERANCE_DEG = 5.0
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
    """开合两侧误差之和；滚动阶段继续使用原有独立相位保护。"""
    if stage is None or stage.kind not in ('open', 'close', 'lift_open', 'rod_lift_spread', 'encoder', 'rod_close', 'rod_rotate', 'rod_restore'):
        return 0
    pairs = tuple(init.WHEEL_PAIRS.values())
    selected = pairs if stage.leg == -1 else (pairs[stage.leg],)
    return max(abs(targets[left]+targets[right]-rows[left]['position']-rows[right]['position'])
               for left, right in selected)


def opening_phase_detail(stage, rows, targets):
    """最差一对的实际残差；供等待/超时报错显示，不改变判据。"""
    pairs = list(init.WHEEL_PAIRS.items())
    selected = pairs if stage.leg == -1 else (pairs[stage.leg],)
    leg, (left, right) = max(selected, key=lambda item: abs(
        sum(targets[i]-rows[i]['position'] for i in item[1])))
    errors = [targets[i]-rows[i]['position'] for i in (left, right)]
    held = all(rows[i]['velocity'] == 0 and rows[i].get('velocity_trajectory') == 0
               and rows[i].get('position_trajectory') == targets[i]
               and rows[i].get('device_goal') == targets[i] for i in (left, right))
    return (f'{leg}（ID{left}/{right}）两侧误差{errors[0]:+d}/{errors[1]:+d} tick；'
            + ('内部轨迹已到当前目标、静止残差' if held else '尚需跟随收敛'))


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


def cart_defaults(profile='legacy'):
    c = json.loads((ROOT / 'matlab_sim/data/cart_geometry.json').read_text(encoding='utf-8-sig'))
    rod = c.pop('rod_task', None)
    photo = c.pop('photo_cart', None)
    if profile not in ('legacy', 'photo_cart', 'rod_task'):
        raise ValueError('未知小车配置')
    shared = json.loads((ROOT / 'matlab_sim/data/four_leg_mdh.json').read_text(encoding='utf-8-sig'))
    c['ground_z_mm'] = -(shared['mdh_a_mm'][2]+shared['mdh_d_mm'][3]+shared['tool_translation_mm'][2]+shared['planar_motion']['wheel_radius_mm'])
    # 2026-11-11：用hardware_1794377111015854500实测限位完成7阶段预检。
    # 原15 mm下蹲失败；10 mm通过不等于接触稳定性已经验证。
    c.update(body_lower_mm=10., body_back_mm=20., body_right_mm=20.,
             body_speed_mm_s=6., probe_lift_mm=10., motion_speed_scale=2.,
             left_only=True)
    if profile == 'photo_cart':
        c.update(photo)
        c.update(cart_profile=profile, motion_speed_scale=1.)
    if profile == 'rod_task':
        c.update(rod)
        c.update(cart_profile=profile)  # Preserve existing preparation speeds and offsets.
    return c


def validate_config(c):
    for key, value in c.items():
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError(f'{key}必须为有限数')
    radius = settings().radius
    l2_opening_deltas(c)
    if c.get('cart_profile') == 'rod_task':
        if c.get('initialization_speed_scale', 1.) not in (1., 2.):
            raise ValueError('推车初始化倍率仅支持1或2')
        for key, lo, hi in (('rod_balance_extra_back_mm',0,20),('rod_balance_extra_right_mm',0,30),
                            ('rod_balance_speed_mm_s',.5,12),('rod_right_clearance_mm',20,50),
                            ('rod_capture_speed_scale',.1,2),
                            ('rod_right_final_rise_mm',20,80),('rod_l2_j1_finish_fraction',.6,1.),
                            ('rod_l1_prepare_back_mm',0,30),('rod_l1_prepare_left_mm',0,30),
                            ('rod_l1_prepare_crouch_mm',5,20),('rod_l1_unload_speed_mm_s',.5,3),
                            ('rod_l1_trial_mm',5,10), ('rod_l1_z_compensation_mm',0,70),
                            ('rod_dual_support_raise_mm',0,5)):
            value=c.get(key)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f'{key}须在{lo}～{hi}范围内')
        compensation = c.get('rod_z_compensation_mm',0.)
        if isinstance(compensation,bool) or not isinstance(compensation,(int,float)) or not math.isfinite(compensation) or not 0 <= compensation <= 70:
            raise ValueError('Z方向实验补偿必须在0～70 mm，且仍须通过完整限位预检')
        rod_l1_pose_reference(c)  # Validate measured references, even before opening a port.
        if c.get('rod_axis_body') != [0, 1, 0] or c.get('l2_j4_hold_initial') is not True:
            raise ValueError('当前杆任务仅支持横杆沿机身Y方向，且J4保持初始化位置')
        if not 0 < c['rod_body_origin_height_after_prepare_mm'] < c['handle_axis_height_mm']:
            raise ValueError('新杆任务须填写准备姿态下实测机身原点离地高度')
        reference = np.asarray(c.get('rod_l2_reference_q_deg'), dtype=float)
        if reference.shape != (4,) or not np.isfinite(reference).all() or reference[2] >= 0 or reference[3] != 0:
            raise ValueError('L2姿势参考须为四个有限关节角，J3负向弯曲，J4保持初始化')
        if c['rod_rotate_id10_deg'] != -90 or c['rod_rotate_id11_deg'] != 90 or c['rod_final_rise_mm'] != 40:
            raise ValueError('当前参考姿势流程要求ID10转-90°、ID11转+90°及L2末段上升40 mm')
        if c['rod_capture_x_offset_mm'] != 0 or c['rod_capture_z_offset_mm'] != -10:
            raise ValueError('L2实验接入目标须位于补偿杆轴下10 mm，X偏移为0')
        if (c['rod_precontact_x_offset_mm'] != 10 or c['rod_precontact_z_offset_mm'] != -50
                or c['rod_capture_z_offset_mm']-c['rod_precontact_z_offset_mm'] != c['rod_final_rise_mm']):
            raise ValueError('L2接近点须为杆前10 mm、补偿杆轴下50 mm，连续上抬40 mm')
        for name in ('rod_precontact_x_offset_mm', 'rod_precontact_z_offset_mm',
                     'rod_capture_x_offset_mm', 'rod_capture_z_offset_mm'):
            if not isinstance(c[name], (float, int)) or not math.isfinite(c[name]):
                raise ValueError(f'{name}须为有限毫米数')
    usable = c.get('handle_usable_length_mm', c['width_mm'])
    if c.get('cart_profile') == 'photo_cart':
        if c.get('approach_route', 'side') not in ('side', 'near_side'):
            raise ValueError('未知把手接近路径')
        if c.get('approach_route') == 'near_side' and not 0 < c.get('near_side_standoff_mm', 130) <= 300:
            raise ValueError('靠机器人一侧接近点的水平退距须在0～300 mm之间（不含0），仍须通过完整路径预检')
        if not c.get('geometry_confirmed'):
            raise ValueError('请实测并确认新车摆位、把手轴高、最大外宽、管径和居中的可抓直段；580/320 mm仅为商品图总高/外宽')
        if not 0 < usable <= c['width_mm']:
            raise ValueError('可抓直段长度须大于0且不超过外宽；不计黄色接头、弯角和篮筐连接件')
    if not 0 <= c['claw_side_motor_width_mm'] <= 100:
        raise ValueError('轮爪单侧舵机外伸尺寸应在0～100 mm之间')
    if not 0 <= c['preopen_raise_mm'] <= 100:
        raise ValueError('张开前轮心额外抬高应在0～100 mm之间')
    for key, lo, hi in (('body_lower_mm', 1., 60.), ('body_back_mm', 0., 80.),
                        ('body_right_mm', 0., 80.), ('body_speed_mm_s', .5, 20. if c.get('cart_profile') == 'rod_task' else 10.),
                        ('probe_lift_mm', 2., 40. if c.get('cart_profile') == 'rod_task' else 30.), ('motion_speed_scale', .1, 4. if c.get('cart_profile') == 'rod_task' else 2.)):
        if not lo <= c[key] <= hi:
            raise ValueError(f'{key}应在{lo:g}～{hi:g}之间；这是输入范围，不是实机安全范围')
    if (not c['tcp_is_claw_center'] or not 0 < c['near_handle_x_mm'] <= 1500
            or not 0 < c['handle_axis_height_mm'] <= 1500
            or abs(c['center_y_mm']) > 1000
            or not 0 < c['handle_diameter_mm'] < 2*radius
            or not 0 < c['grip_half_spacing_mm'] < usable/2-c['handle_diameter_mm']
            or c['open_distance_mm'] != 100 or c['claw_half_open_deg'] != 30
            or (c.get('cart_profile') != 'rod_task' and not 0 < c['capture_axis_distance_mm'] < radius-c['handle_diameter_mm']/2)
            or not 0 <= c['push_distance_mm'] <= 500
            or not 0 < c['tcp_speed_mm_s'] <= 20):
        raise ValueError('检查小车X（0～1500 mm）、Y（±1000 mm）、抓点间距、管径、接入距离及推行距离（0～500 mm）；这些是输入范围，不代表可达空间')
    if c.get('cart_profile') == 'photo_cart':
        # Triangle-inequality rejection only; passing does not establish IK or safety.
        model = Kinematics()
        reach = abs(model.a1)+abs(model.a2)+abs(model.b)+abs(model.length)
        moved = dict(c, near_handle_x_mm=c['near_handle_x_mm']+c['body_back_mm'],
                     center_y_mm=c['center_y_mm']+c['body_right_mm'],
                     ground_z_mm=c['ground_z_mm']+c['body_lower_mm'])
        for leg in ((1,) if c.get('left_only', False) else (1, 0)):
            approach, above, _ = cart_grasp_points(moved, leg)
            for label, point in (('抬臂接近', approach), ('把手上方', above)):
                distance = float(np.linalg.norm(point-model.hips[leg]))
                if distance > reach:
                    raise ValueError(f'新车L{leg+1}{label}目标距髋部{distance:.1f} mm，超过杆长上界{reach:g} mm；请重新测量/调整摆位。此检查在连接设备前拒绝，不自动降低越障高度')


class Kinematics:
    """MATLAB ik_four_leg_position的解析式，参数来自同一MDH文件。"""
    def __init__(self):
        settings()  # 校验原始MDH与编码器零位。
        p = json.loads((ROOT / 'matlab_sim/data/four_leg_mdh.json').read_text(encoding='utf-8-sig'))
        self.model_id = p['model_id']
        self.tool_rotation = np.array(p['tool_rotation_matrix'], dtype=float)
        self.claw_opening_zero_deg = np.array([p.get('claw_opening_zero_tcp_deg',{}).get(f'L{k+1}',0.) for k in range(4)],dtype=float)
        if not np.isfinite(self.claw_opening_zero_deg).all():
            raise ValueError('轮爪开口安装零位必须为有限角度')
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
    geometry_config: object = None

    def sample(self, elapsed):
        u = float(np.clip(elapsed/self.duration, 0, 1))
        return {i: int(round(float(self.curves[k](u)))) for k, i in enumerate(IDS)}


def can_hold_endpoint_precision(stage, pending, endpoint):
    """Only a stopped, bounded model-position residual may wait without fault cleanup."""
    error = endpoint.get('error_mm')
    return (stage.kind in ('support_body', 'dual_support_body', 'rod_unload_lift', 'rod_lift', 'rod_open_lift', 'rod_lift_spread', 'rod_approach', 'rod_capture_step', 'rod_capture', 'rod_close', 'rod_restore')
            and not pending and endpoint.get('capture_ok', False)
            and isinstance(error, (float, int)) and math.isfinite(error)
            and endpoint.get('tolerance_mm', math.inf) < error <= endpoint['tolerance_mm']+ROD_PRECISION_HOLD_MARGIN_MM)


def handle_axis_z(c):
    if c.get('cart_profile') == 'rod_task':
        # Measured after squat/body shift; independent of nominal ground used for preparation.
        return c['handle_axis_height_mm']-c['rod_body_origin_height_after_prepare_mm']
    return c['ground_z_mm']+c['handle_axis_height_mm']


def rod_command_axis_z(c, leg=1):
    """Command proxy body Z; use rod_centers_body for the physical/command XYZ pair."""
    if leg == 0 and '_l1_rod_command_body_mm' in c:
        return float(c['_l1_rod_command_body_mm'][2])
    compensation = c.get('rod_l1_z_compensation_mm', c.get('rod_z_compensation_mm',0.)) if leg == 0 else c.get('rod_z_compensation_mm',0.)
    return handle_axis_z(c)+(compensation if c.get('cart_profile') == 'rod_task' else 0.)


def rod_l1_pose_reference(c):
    """Estimated L1-stage pitch only; connection-point spacing is NOT hip spacing.

    The mounting-point midpoint is a provisional origin-height datum. No roll,
    live attitude feedback or load-dependent pose evolution is inferred here.
    """
    measurement = c.get('rod_l1_pose_measurement')
    if measurement is None:
        return None  # Older logs retain their original horizontal-frame interpretation.
    if not isinstance(measurement, dict) or not isinstance(measurement.get('enabled'), bool):
        raise ValueError('L1姿态测量必须包含布尔enabled字段')
    values = []
    for key in ('front_connection_height_mm', 'rear_connection_height_mm', 'connection_span_mm', 'origin_height_offset_mm'):
        value = measurement.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError(f'L1姿态测量{key}必须为有限毫米数')
        values.append(float(value))
    front, rear, span, offset = values
    if min(front,rear,span) <= 0 or abs(offset) > 100:
        raise ValueError('L1安装点高度、间距须为正；原点高度偏置须在±100 mm内')
    if not measurement['enabled']:
        return None
    # User supplied an approximate connection-point separation; treat it as
    # horizontal separation, explicitly recorded as an estimate in the config.
    pitch = math.atan2(rear-front, span)
    if abs(math.degrees(pitch)) > 20:
        raise ValueError('L1估计俯仰超过20°，不适用当前小倾角规划')
    cosine, sine = math.cos(pitch), math.sin(pitch)
    rotation = np.array([[cosine,0.,sine],[0.,1.,0.],[-sine,0.,cosine]])
    return dict(body_to_level=rotation, pitch_deg=math.degrees(pitch),
                origin_height_mm=(front+rear)/2+offset)


def rod_centers_body(c, leg=1):
    """Physical center and independently compensated command proxy, in body XYZ."""
    if leg == 0 and '_l1_rod_physical_body_mm' in c:
        return (np.array(c['_l1_rod_physical_body_mm'],dtype=float),
                np.array(c['_l1_rod_command_body_mm'],dtype=float))
    physical = np.array([c['near_handle_x_mm'], c['center_y_mm'], handle_axis_z(c)])
    command = physical.copy()
    command[2] = rod_command_axis_z(c,leg)
    return physical, command


def with_l1_pose_reference(c):
    """Activate once, on entering L1. Preserve L2's already-established proxy."""
    if '_l1_rod_physical_body_mm' in c:
        return dict(c)
    pose = rod_l1_pose_reference(c)
    if pose is None:
        return dict(c)
    result = dict(c)
    level = np.array([c['near_handle_x_mm'],c['center_y_mm'],
                      c['handle_axis_height_mm']-pose['origin_height_mm']])
    compensation = np.array([0.,0.,c['rod_l1_z_compensation_mm']])
    result['_l1_rod_physical_body_mm'] = (pose['body_to_level'].T @ level).tolist()
    result['_l1_rod_command_body_mm'] = (pose['body_to_level'].T @ (level+compensation)).tolist()
    result['_rod_body_to_level'] = pose['body_to_level'].tolist()
    result['_rod_pose_origin_height_mm'] = pose['origin_height_mm']
    result['_rod_estimated_pitch_deg'] = pose['pitch_deg']
    return result


def rod_level_vector_to_body(c, vector):
    return np.asarray(c.get('_rod_body_to_level',np.eye(3))).T @ np.asarray(vector,dtype=float)


def check_rod_reach(model, leg, point, c):
    relative = np.asarray(point)-model.hips[leg]
    radial = math.sqrt(max(0., float(relative[0]**2+relative[1]**2-model.b**2)))
    required = math.hypot(radial-model.a1, relative[2])
    reach = model.a2+model.length
    if required > reach+1e-6:
        context = ''
        if leg == 0 and '_rod_estimated_pitch_deg' in c:
            context = (f'；L1前倾估计{c["_rod_estimated_pitch_deg"]:.2f}°，'
                       f'原点高度暂按安装点中点{c["_rod_pose_origin_height_mm"]:g} mm，'
                       f'额外Z补偿{c["rod_l1_z_compensation_mm"]:g} mm，'
                       f'机身系目标{np.round(point,1).tolist()} mm')
        raise ValueError(f'L{leg+1}杆轴目标超出实测连杆几何范围：需要{required:.2f} mm，'
                         f'两段最大伸展{reach:.2f} mm{context}；须调整摆位/支撑姿态并重新测量，不能放宽误差接入')


def precheck_l1_pose_reach(c):
    """Geometry-only check before hardware initialization; full device IK still follows."""
    if c.get('cart_profile') != 'rod_task' or c.get('left_only',False) or c.get('prepare_l2_teaching',False):
        return
    if rod_l1_pose_reference(c) is None:
        return
    prepared = dict(c, near_handle_x_mm=c['near_handle_x_mm']+c['rod_l1_prepare_back_mm'],
                    center_y_mm=c['center_y_mm']-c['rod_l1_prepare_left_mm'])
    prepared = with_l1_pose_reference(prepared)
    _, point = rod_centers_body(prepared,0)
    point[1] += c['rod_l1_grip_y_offset_mm']
    check_rod_reach(Kinematics(),0,point,prepared)


def l2_opening_deltas(c):
    """Encoder-positive opening offsets from each half's initial closed tick."""
    left = c.get('l2_open_id10_delta_deg', 60.)
    right = c.get('l2_open_id11_delta_deg', 0.)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in (left, right)) or not 0 <= left+right <= (120 if c.get('cart_profile') == 'rod_task' else 60):
        raise ValueError('L2轮爪参数必须为有限角度，ID10与ID11增量合计须在任务开度范围内（新杆120°，旧任务60°）')
    return {10: float(left), 11: float(right)}


def rod_wheel_offsets(c, phase, leg=1):
    """Raw encoder angle increments, relative to this session's original closed ticks."""
    left, right = tuple(init.WHEEL_PAIRS.values())[leg]
    if leg not in (0, 1):
        raise ValueError('杆接入仅支持两条前腿')
    rotated = {left: float(c['rod_rotate_id10_deg']), right: float(c['rod_rotate_id11_deg'])}
    if phase == 'rotated':
        return rotated
    if phase == 'opened':
        base = l2_opening_deltas(c)
        opening = {left:base[10],right:base[11]}
        return {i: rotated[i]+opening[i] for i in rotated}
    if phase == 'restored':
        return {left: 0., right: 0.}
    raise ValueError('未知轮爪阶段')


def upright_claw_angle(model, leg, q, previous_deg):
    """In-plane opening bisector angle, unwrapped near its previous command.

    TCP axes are not physical opening axes. Subtract the independently
    calibrated opening zero before converting to differential encoder angles.
    """
    rotation = model.fk_pose(leg, q)[:3, :3]
    local_up = rotation.T @ np.array([0., 0., 1.])
    if abs(local_up[2]) > 1e-6:
        raise ValueError('当前J4姿态使+Z不在轮爪平面内，不能仅靠轮爪转动保持朝上')
    angle = math.degrees(math.atan2(local_up[1], local_up[0]))-model.claw_opening_zero_deg[leg]
    return angle+360*round((previous_deg-angle)/360)


def upright_claw_targets(model, leg, q, values, initial, previous_deg):
    left, right = tuple(init.WHEEL_PAIRS.values())[leg]
    opening = ((values[left]-initial[left])+(values[right]-initial[right]))/2
    angle = upright_claw_angle(model, leg, q, previous_deg)
    return {left:initial[left]+opening+angle/TICK_DEG,
            right:initial[right]+opening-angle/TICK_DEG}, angle


def cart_grasp_points(c, leg):
    """World placement already expressed in the current body frame."""
    side = 1 if leg == 1 else -1
    grip = np.array([c['near_handle_x_mm'], c['center_y_mm']+side*c['grip_half_spacing_mm'],
                     handle_axis_z(c)])
    above = grip+np.array([0., 0., c['open_distance_mm']+c['preopen_raise_mm']])
    approach = above.copy()
    if c.get('approach_route', 'side') == 'near_side':
        # Stay on the robot side of the handle before advancing above it.
        # This is a Cartesian approach offset, not the lateral motor envelope.
        # Excessive retreat folds J3 past its measured limit on the taller cart.
        approach[0] -= c.get('near_side_standoff_mm', c['open_distance_mm']+c['claw_side_motor_width_mm'])
    else:
        approach[1] = c['center_y_mm']+side*(c['width_mm']/2+c['open_distance_mm']+c['claw_side_motor_width_mm'])
    return approach, above, grip+np.array([0., 0., c['capture_axis_distance_mm']])


def rod_distance(point, c, leg=1):
    radius = c['handle_diameter_mm']/2
    closest, _ = rod_centers_body(c,leg)
    closest[1] = np.clip(point[1], closest[1]-c['width_mm']/2+radius,
                        closest[1]+c['width_mm']/2-radius)
    return float(np.linalg.norm(point-closest))


def capture_geometry(model, leg, q, c, radius):
    """有限杆轴与轮爪平面的交点须在TCP +X半圆内；不代表接触或承重。"""
    pose = model.fk_pose(leg, q)
    point, rotation = pose[:3, 3], pose[:3, :3]
    physical_center, center = rod_centers_body(c,leg)
    normal_y = float(rotation[1, 2])
    height = float(point[2]-center[2])
    if abs(normal_y) < 1e-6:
        return dict(ok=False, height_above_handle_mm=height, handle_tcp_mm=None)
    along = -float(rotation[:, 2] @ (center-point))/normal_y
    local = rotation.T @ (center+np.array([0., along, 0.])-point)
    # 斜截管截面的最大半径，保守覆盖倾斜产生的椭圆。
    tube = c['handle_diameter_mm']/2/abs(normal_y)
    height_ok = c.get('cart_profile') == 'rod_task' or height >= 0
    ok = (height_ok and abs(along)+c['handle_diameter_mm']/2 <= c.get('handle_usable_length_mm', c['width_mm'])/2
          and (c.get('cart_profile') == 'rod_task' or local[0] >= tube)
          and np.linalg.norm(local[:2])+tube < radius)
    return dict(ok=bool(ok), height_above_handle_mm=height, handle_tcp_mm=local.tolist(),
                assumed_z_compensation_mm=float(np.linalg.norm(center-physical_center)),
                physical_rod_axis_z_mm=float(physical_center[2]), command_rod_axis_z_mm=float(center[2]),
                physical_rod_center_body_mm=physical_center.tolist(), command_rod_center_body_mm=center.tolist())


def rod_lift_joint_pose(start, end, progress, j1_finish_fraction=1.):
    """Concurrent smooth joint motion; J1 may settle before the other joints."""
    u = np.full(4, np.clip(progress, 0., 1.))
    u[0] = np.clip(progress/j1_finish_fraction, 0., 1.)
    blend = 35*u**4-84*u**5+70*u**6-20*u**7
    return np.asarray(start)+(np.asarray(end)-np.asarray(start))*blend


def translated_rod_config(c, body_delta):
    """固定世界杆/地面，换算平移后的机身坐标；不改变实验下垂补偿。"""
    dx, dy, dz = np.asarray(body_delta, dtype=float)
    result = dict(c)
    result['near_handle_x_mm'] -= dx
    result['center_y_mm'] -= dy
    result['ground_z_mm'] -= dz
    result['rod_body_origin_height_after_prepare_mm'] += dz
    for key in ('_l1_rod_physical_body_mm','_l1_rod_command_body_mm'):
        if key in result:
            result[key] = (np.asarray(result[key])-np.asarray(body_delta)).tolist()
    if '_rod_pose_origin_height_mm' in result:
        result['_rod_pose_origin_height_mm'] += float((np.asarray(result['_rod_body_to_level']) @ np.asarray(body_delta))[2])
    return result


def build_plan(c, initial, rows, model, *, speed_scale=None, diagnostics=None, stop_after_l2=False):
    """用实机回读限位预检全部阶段；不读取MATLAB仿真限位，不访问串口。"""
    validate_config(c)
    if not stop_after_l2:
        precheck_l1_pose_reach(c)
    if speed_scale is None:
        speed_scale = c['motion_speed_scale']
    if not math.isfinite(speed_scale) or speed_scale <= 0:
        raise ValueError('推车速度倍率必须为有限正数')
    rolling = settings()
    radius = rolling.radius
    q = model.angles(initial)
    if np.max(abs(q[:, :3])) > 1e-8:
        raise ValueError('推车必须从初始化机械零位开始')
    feet = np.array([model.fk(k, q[k]) for k in range(4)])
    if np.max(abs(feet[:, 2]-radius-c['ground_z_mm'])) > 1:
        raise ValueError('名义地面须与共享模型零位TCP减轮半径一致')
    lower, upper = np.zeros((4, 4)), np.zeros((4, 4))
    for k, ids in enumerate(init.LEGS.values()):
        for j, i in enumerate(ids):
            lo, hi = init.initialization_bounds(i, rows[i])
            lower[k, j], upper[k, j] = np.sort(model.encoder_sign[k, j]*(np.array([lo, hi])-model.zero[k, j])*TICK_DEG)
    stages, current = [], dict(initial)
    upright_legs = set()
    signs = settings().left_sign

    def append(name, kind, leg, samples, minimum=1., gate='', tcp=None, origin=None):
        nonlocal current
        for k in sorted(upright_legs):
            left, right = tuple(init.WHEEL_PAIRS.values())[k]
            previous = ((current[left]-initial[left])-(current[right]-initial[right]))*TICK_DEG/2
            for sample in samples:
                wheel_targets, previous = upright_claw_targets(model,k,model.angles(sample)[k],sample,initial,previous)
                sample.update(wheel_targets)
        u = np.linspace(0., 1., len(samples))
        values = np.array([[sample[i] for i in IDS] for sample in samples], dtype=float)
        curves, duration = [], max(1., minimum)
        for j, i in enumerate(IDS):
            slopes = PchipInterpolator(u, values[:, j]).derivative()(u)
            slopes[0] = slopes[-1] = 0.
            spline = CubicHermiteSpline(u, values[:, j], slopes)
            curves.append(spline)
            speed = (HALF_SPEED if kind in ('open', 'close', 'lift_open', 'rod_lift_spread', 'rod_close', 'rod_rotate', 'rod_restore') else REAR_SPEED) if i in init.WHEEL_IDS else JOINT_SPEED
            duration = max(duration, derivative_max(spline, 1)*TICK_DEG/speed,
                           math.sqrt(derivative_max(spline, 2)*TICK_DEG/(JOINT_ACCEL*.5)))
        stage_scale = min(speed_scale,c['rod_capture_speed_scale']) if kind in ('rod_capture_step','rod_capture') and c.get('cart_profile') == 'rod_task' else speed_scale
        if kind == 'rod_lift_spread':
            stage_scale *= ROD_LIFT_SPREAD_SPEEDUP
        if kind == 'rod_unload_lift':
            stage_scale = 1.
        duration *= 1.05/stage_scale
        active = tuple(i for j, i in enumerate(IDS) if np.ptp(values[:, j]) > 1e-8)
        goal = {i: int(round(samples[-1][i])) for i in IDS}
        stage = Stage(name, kind, leg, curves, duration, goal, active, gate, tcp, dict(c))
        # PCHIP节点导数的Hermite段保持单调；检查节点和中点的坐标及量化后TCP。
        for at in np.linspace(0, duration, 2*len(samples)-1):
            check = stage.sample(at)
            for k in upright_legs:
                left, right = tuple(init.WHEEL_PAIRS.values())[k]
                angle = ((check[left]-initial[left])-(check[right]-initial[right]))*TICK_DEG/2
                expected = upright_claw_angle(model,k,model.angles(check)[k],angle)
                if abs(expected-angle) > 1.:
                    raise ValueError(f'{name}量化轨迹的L{k+1}开口朝向偏差超过1°')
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
            if kind in ('lift', 'lift_open') and rod_distance(model.fk(leg, model.angles(check)[leg]), c) < 99.:
                raise ValueError(f'{name}闭合抬升路径越过100 mm把手边界')
            if kind.startswith('rod_'):
                actual_q = model.angles(check)[leg]
                point = model.fk(leg, actual_q)
                if check[tuple(init.LEGS.values())[leg][3]] != initial[tuple(init.LEGS.values())[leg][3]]:
                    raise ValueError('杆任务不允许J4离开初始化多圈目标')
                if point[2]-radius < c['ground_z_mm']-1:
                    raise ValueError(f'{name}轮心包络低于地面')
                if kind == 'rod_lift_spread':
                    left_id, right_id = tuple(init.WHEEL_PAIRS.values())[leg]
                    dl = check[left_id]-initial[left_id]
                    dr = check[right_id]-initial[right_id]
                    height = point[2]-radius-c['ground_z_mm']
                    if abs(dl-dr)>2 and height < 79.:
                        raise ValueError(f'{name}轮爪过早开始转向，请检查离地轨迹')
                    if dl+dr > 2:
                        angle = (dl-dr)*TICK_DEG/2
                        if height < 159. or abs(upright_claw_angle(model,leg,actual_q,angle)-angle)>1.:
                            raise ValueError(f'{name}张爪轨迹未满足模型离地高度或朝上条件')
                    elif rod_distance(point,c,leg) <= radius+c['handle_diameter_mm']/2:
                        raise ValueError(f'{name}闭爪抬臂轨迹过于靠近杆')
                if kind in ('rod_lift','rod_unload_lift') and rod_distance(point, c, leg) <= radius+c['handle_diameter_mm']/2:
                    raise ValueError(f'{name}未开爪抬臂时轮爪包络进入杆，请调整收臂参数')
                if kind in ('rod_approach', 'rod_capture_step', 'rod_capture'):
                    segment = tcp-origin
                    fraction = np.clip(np.dot(point-origin, segment)/np.dot(segment, segment), 0, 1)
                    if np.linalg.norm(point-(origin+fraction*segment)) > 1.:
                        raise ValueError(f'{name}编码器量化后TCP偏离接入直线超过1 mm')
                    if point[2] > rod_centers_body(c,leg)[1][2]+1.:
                        raise ValueError(f'{name}上升超过杆轴目标')
        if kind in ('insert', 'rod_capture', 'rod_close', 'rod_restore') and not capture_geometry(model, leg, model.angles(goal)[leg], c, radius)['ok']:
            raise ValueError(f'{name}杆截面未满足杆长、轮爪平面及包络条件')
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
        tcp_speed = c['rod_l1_unload_speed_mm_s'] if kind == 'rod_unload_lift' else c['tcp_speed_mm_s']
        append(name, kind, leg, samples, 2.2*np.linalg.norm(end-start)/tcp_speed, gate, end, start)

    # 世界系接地点固定、机身无旋转的轮心位置约束。不是接触/姿态闭环。
    # 零位腿伸直，先下蹲再平移，避免直接水平平移要求腿伸长。
    original_feet = feet.copy()
    displacement = np.zeros(3)
    def move_body(name, target, gate, speed=None, held_left=False, held_both=False):
        nonlocal q, feet, displacement
        held = (0, 1) if held_both else ((1,) if held_left else ())
        offsets = cartesian_points(displacement, target)
        paths = [model.ik_path(k, original_feet[k]-offsets, q[k], lower[k], upper[k])
                 for k in range(4)]
        samples = []
        for n in range(len(offsets)):
            goal = dict(current)
            for k, ids in enumerate(init.LEGS.values()):
                for j, i in enumerate(ids):
                    goal[i] = model.zero[k, j]+model.encoder_sign[k, j]*paths[k][n, j]/TICK_DEG
            samples.append(goal)
        feet = original_feet-target
        # append会除以speed_scale；抵消该项，使机身速度参数不被倍率放大。
        minimum = 2.2*np.linalg.norm(target-displacement)/(c['body_speed_mm_s'] if speed is None else speed)*speed_scale
        append(name, 'dual_support_body' if held_both else ('support_body' if held_left else 'body'),
               -1, samples, minimum, gate, feet.copy())
        if held:
            stages[-1].geometry_config = translated_rod_config(c, target-displacement)
        for at in np.linspace(0., stages[-1].duration, 2*len(offsets)-1):
            actual_q = model.angles(stages[-1].sample(at))
            actual = np.array([model.fk(k, actual_q[k]) for k in range(4)])
            inferred = original_feet-actual
            if np.max(np.linalg.norm(inferred-inferred.mean(axis=0), axis=1)) > 2.:
                raise ValueError(f'{name}量化后四足不能满足共同机身平移（偏差>2 mm）')
            if held:
                sample = stages[-1].sample(at)
                held_wheels = {i for k in held for i in tuple(init.WHEEL_PAIRS.values())[k]}
                if any(sample[i] != current[i] for i in init.WHEEL_IDS if i not in held_wheels):
                    raise ValueError('支撑调整须保持着地轮爪编码器目标')
                sample_config = translated_rod_config(c, inferred.mean(axis=0)-displacement)
                for k in held:
                    left, right = tuple(init.WHEEL_PAIRS.values())[k]
                    wrist = tuple(init.LEGS.values())[k][3]
                    if sample[wrist] != initial[wrist] or abs(sample[left]+sample[right]-current[left]-current[right]) > 1:
                        raise ValueError(f'支撑调整须保持L{k+1}闭合相位与J4')
                    if not capture_geometry(model, k, actual_q[k], sample_config, radius)['ok']:
                        raise ValueError(f'{name}调整过程中L{k+1}杆截面不满足接入几何')
        q = np.array([path[-1] for path in paths])
        displacement = target.copy()

    move_body('四足着地下蹲', np.array([0., 0., -c['body_lower_mm']]),
              '下蹲完成并保持。确认四足着地、机身平稳，再进行右后平移。')
    move_body('四足着地机身向右后平移',
              np.array([-c['body_back_mm'], -c['body_right_mm'], -c['body_lower_mm']]),
              ('右后平移完成并保持。确认机身稳定，再收起左前腿并使J1朝+X。'
               if c.get('cart_profile') == 'rod_task' else
               '右后平移完成并保持。确认机身稳定，再小幅试抬左前腿。'))
    if c.get('prepare_l2_teaching', False):
        return stages
    if c.get('cart_profile') == 'rod_task':
        balanced = np.array([-c['body_back_mm']-c['rod_balance_extra_back_mm'],
                             -c['body_right_mm']-c['rod_balance_extra_right_mm'], -c['body_lower_mm']])
        if np.linalg.norm(balanced-displacement) > 1e-6:
            move_body('四足着地额外右后预偏置，为左腿接入做准备',balanced,
                      '预偏置到位。确认机身稳定、支撑可靠后再试抬左腿；没有倾角/接触反馈，不能据此认定重心安全。',
                      speed=c['rod_balance_speed_mm_s'])
    # 输入摆位相对初始机身；后续把手和地面均转换到平移后的机身系。
    c = dict(c)
    c['near_handle_x_mm'] -= displacement[0]
    c['center_y_mm'] -= displacement[1]
    c['ground_z_mm'] -= displacement[2]
    if c.get('cart_profile') == 'rod_task':
        # L2 closes first; coordinated body recovery precedes L1 lift.
        for leg in ((1,) if c.get('left_only', False) else (1, 0)):
            if leg == 0:
                c = with_l1_pose_reference(c)
            name = f'L{leg+1}'
            ids = tuple(init.LEGS.values())[leg]
            fixed = q[leg].copy()
            fixed[0] = model.phi[leg]
            fixed[3] = model.angles(initial)[leg,3]
            # Reference is a posture preference, never an executable unchecked pose.
            if leg == 1:
                fixed = np.asarray(c['rod_l2_reference_q_deg'],dtype=float).copy()
                fixed[3] = model.angles(initial)[leg,3]
                gamma = math.radians(model.phi[leg]-fixed[0])
                if abs(math.cos(gamma)) < .1:
                    raise ValueError('L2参考转向与杆方向接近平行，无法选取抓点')
                grip_y = (model.hips[leg,1]+(c['near_handle_x_mm']-model.hips[leg,0])*math.tan(gamma)
                          -model.b/math.cos(gamma))
                if not c.get('left_only', False):
                    # Leave room for the other claw's 60 mm model envelope and
                    # both endpoints' accepted position residuals.
                    right_y = c['center_y_mm']+c['rod_l1_grip_y_offset_mm']
                    grip_y = max(grip_y, right_y+2*radius+2*CART_TCP_TOLERANCE_MM)
            else:
                grip_y = c['center_y_mm']+c['rod_l1_grip_y_offset_mm']
            _, rod = rod_centers_body(c,leg)
            rod[1] = grip_y
            if leg == 1:
                # Shorten L2's rise without raising its existing approach point.
                rod[2] += c['rod_capture_z_offset_mm']
            if abs(grip_y-c['center_y_mm'])+c['handle_diameter_mm']/2 >= c['handle_usable_length_mm']/2:
                raise ValueError(f'{name}抓点超过杆有效直段')
            check_rod_reach(model,leg,rod,c)
            final_rise = c['rod_final_rise_mm'] if leg == 1 else c['rod_right_final_rise_mm']
            # Start 10 mm forward, then retract while rising to the unchanged rod axis.
            before = rod+rod_level_vector_to_body(c,[c['rod_precontact_x_offset_mm'],0.,-final_rise])
            choices = [v for _,v in model.ik_candidates(leg,before,fixed,lower[leg],upper[leg])
                       if abs(v[3]-fixed[3]) < 1e-6
                       and ((leg == 1 and v[2] < 0)
                            or (leg != 1 and v[1] <= q[leg,1]+1e-6 and v[2] >= q[leg,2]-1e-6))]
            if not choices:
                raise ValueError(f'{name}杆下{final_rise:g} mm位置没有指定分支的设备限位内解')
            pre_q = min(choices,key=lambda v:float(np.sum((v-(fixed if leg == 1 else q[leg]))**2)))
            closed = {i:current[i] for i in tuple(init.WHEEL_PAIRS.values())[leg]}
            def lift_to_before():
                nonlocal q
                start_q = q[leg].copy()
                path = []
                start = model.fk(leg,start_q)
                clearance = c['probe_lift_mm'] if leg == 1 else c['rod_right_clearance_mm']
                clear = start+np.array([0.,0.,clearance])
                lift = model.ik_path(leg,cartesian_points(start,clear),start_q,lower[leg],upper[leg])
                path.extend(lift[:-1])
                start_q = lift[-1]
                # Closed departure flows into the approach without a stage gate.
                # Rotation and spreading start only at greater model clearance.
                rotate_height = start[2]+80.
                open_height = rotate_height+80.
                if before[2] <= open_height:
                    raise ValueError(f'{name}接近点高度不足以完成离地转向和随抬臂张爪')
                previous_angle = 0.
                left_id, right_id = tuple(init.WHEEL_PAIRS.values())[leg]
                for u in np.linspace(0.,1.,501):
                    path.append(rod_lift_joint_pose(start_q, pre_q, u,
                                c['rod_l2_j1_finish_fraction'] if leg == 1 else 1.))
                samples = []
                for next_q in path:
                    value = dict(current)
                    for j,servo in enumerate(ids):
                        value[servo] = model.zero[leg,j]+model.encoder_sign[leg,j]*next_q[j]/TICK_DEG
                    value[ids[3]] = initial[ids[3]]
                    z = model.fk(leg,next_q)[2]
                    turn = np.clip((z-rotate_height)/(open_height-rotate_height),0.,1.)
                    spread = np.clip((z-open_height)/(before[2]-open_height),0.,1.)
                    previous_angle = upright_claw_angle(model,leg,next_q,previous_angle)
                    angle = previous_angle*turn**2*(3.-2.*turn)
                    half = 60.*spread**2*(3.-2.*spread)
                    value[left_id] = closed[left_id]+(angle+half)/TICK_DEG
                    value[right_id] = closed[right_id]+(-angle+half)/TICK_DEG
                    samples.append(value)
                label = f'{name}连续抬臂、转向朝上并各开60°至接近点'
                kind = 'rod_lift_spread'
                append(f'{label}（模型Z={before[2]:g} mm）',kind,leg,samples,
                       gate=f'{name}杆下停靠目标到位。实测确认与杆对齐、旋转空间及支撑，核对实际高度后再继续；模型不感知杆移动，补偿是实验假设。',
                       tcp=before)
                q[leg] = pre_q.copy()

            lift_to_before()

            def wheel_segment(label, phase, kind, gate=''):
                offsets = rod_wheel_offsets(c,phase,leg)
                left, right = tuple(init.WHEEL_PAIRS.values())[leg]
                previous = ((current[left]-initial[left])-(current[right]-initial[right]))*TICK_DEG/2
                angle = upright_claw_angle(model,leg,q[leg],previous)
                opening = l2_opening_deltas(c) if phase == 'opened' else {10:0.,11:0.}
                offsets = {left:angle+opening[10],right:-angle+opening[11]}
                start = dict(current)
                samples = []
                for u in np.linspace(0.,1.,81):
                    blend = 35*u**4-84*u**5+70*u**6-20*u**7
                    value = dict(start)
                    for servo in closed:
                        target = closed[servo]+offsets[servo]/TICK_DEG
                        value[servo] += (target-start[servo])*blend
                    samples.append(value)
                append(label,kind,leg,samples,gate=gate,
                       tcp=model.fk(leg,q[leg]) if kind == 'rod_close' else None)

            upright_legs.add(leg)
            path=model.ik_path(leg,cartesian_points(before,rod),q[leg],lower[leg],upper[leg])
            cartesian(f'{name}连续上抬{final_rise:g} mm并沿-X回缩10 mm接入',
                      'rod_capture',leg,before,rod,path,
                      f'{name}接入目标到位。确认杆已进入爪内且机身稳定，再合爪。')
            wheel_segment(f'{name}合爪并保持朝上，不转回','rotated','rod_close',
                          ('左爪闭合目标到位。确认确已抓稳并可靠支撑；核对移动后的杆与右腿预定抓点，'
                           '若不一致不要继续。确认后先协调后腿伸展与L2支撑姿态，L1暂时着地。'
                           if leg == 1 else '双爪闭合目标到位。确认两爪实际抓稳、车杆可承力、后轮未滑动，再继续后腿与机身协调调整。'))
            if leg == 1 and stop_after_l2:
                # Preserve the two-leg grasp-point layout. Do not use left_only,
                # which changes L2's grip point by removing inter-claw clearance.
                return stages
            if leg == 1 and not c.get('left_only', False):
                # Replace only the lifted leg's old ground anchor with its rod TCP.
                # L1 and both rear feet retain their original world contacts.
                original_feet[1] = model.fk(1, q[1])+displacement
                # Keep three ground contacts and the held rod while shifting away
                # from L1. Retain bend so the rear legs can translate the body.
                target = np.array([-c['rod_l1_prepare_back_mm'],c['rod_l1_prepare_left_mm'],
                                   -c['rod_l1_prepare_crouch_mm']])
                delta = target-displacement
                move_body('L2持杆、三足着地向左后方调整，为L1卸载', target,
                          '左后偏置目标到位。确认L2抓稳、杆未被拉动、三足未滑动、机身稳定，再开始L1连续抬臂和开爪。',
                          speed=c['rod_l1_unload_speed_mm_s'], held_left=True)
                c = translated_rod_config(c, delta)
        if not c.get('left_only', False):
            # Anchor both grasp proxies and both rear ground contacts in world coordinates.
            # This is a commanded translation, not measured load or balance feedback.
            original_feet[0] = model.fk(0, q[0])+displacement
            target = displacement+rod_level_vector_to_body(c,[0., -displacement[1], c['rod_dual_support_raise_mm']])
            move_body('双爪持杆、后腿协调伸展，机身回中并小幅升高', target,
                      '支撑调整到位，24台保持力矩；检查双爪及后轮支撑，不自动推行。',
                      speed=c['rod_l1_unload_speed_mm_s'], held_both=True)
        return stages
    probe = feet[1]+np.array([0., 0., c['probe_lift_mm']])
    probe_path = model.ik_path(1, cartesian_points(feet[1], probe), q[1], lower[1], upper[1])
    cartesian('左前腿L2小幅试抬', 'probe', 1, feet[1], probe, probe_path,
              '试抬完成并保持。确认无左前倾倒趋势，再抬臂接近；若不稳，不要继续。')
    feet[1] = probe

    pregrasp, capture = {}, {}
    for leg in (1, 0):  # L2左前 -> L1右前
        closed_targets = {i: current[i] for i in tuple(init.WHEEL_PAIRS.values())[leg]}
        if rod_distance(feet[leg], c) <= 100:
            raise ValueError('初始TCP已太靠近圆杆，请调整小车X位置')
        pregrasp_height = c['open_distance_mm']+c['preopen_raise_mm']
        outside, pregrasp[leg], capture[leg] = cart_grasp_points(c, leg)
        route_label = '靠机器人一侧' if c.get('approach_route', 'side') == 'near_side' else '侧外方'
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
        candidates = model.ik_candidates(leg, outside, seed, lower[leg], upper[leg])
        failures = []
        if not candidates:
            failures.append(f'抬臂接近点{np.round(outside, 1).tolist()} mm没有设备限位内逆解')
        for branch, lifted in candidates:
            u = np.linspace(0., 1., 501)
            blend = 35*u**4-84*u**5+70*u**6-20*u**7
            lift_path = q[leg]+(lifted-q[leg])*blend[:, None]
            min_clearance = min(rod_distance(model.fk(leg, v), c) for v in lift_path)
            if min_clearance < 100:
                failures.append(f'分支{branch}抬臂路径距把手管表面最小{min_clearance:.1f} mm，小于100 mm')
                if diagnostics is not None:
                    diagnostics.append(dict(branch=list(branch), leg=leg+1,
                        q_start=q.copy(), q_path=lift_path.copy(),
                        minimum_bar_clearance_mm=min_clearance,
                        body_offset_mm=displacement.copy(),
                        approach_point=outside.copy(), above_point=pregrasp[leg].copy(),
                        capture_point=capture[leg].copy()))
                continue
            try:
                joined = model.ik_path(leg, np.vstack((approach_points, insert_points[1:])),
                                       lifted, lower[leg], upper[leg])
            except ValueError as exc:
                failures.append(f'分支{branch}接近/下抓失败：{exc} '
                                f'（采样点索引0～{len(approach_points)-1}为接近，之后为下抓）')
                continue
            paths.append((float(np.sum((lifted-q[leg])**2)), lift_path, joined))
        if not paths:
            raise ValueError(f'L{leg+1}{route_label}抬臂、上方接近及下抓路径预检失败；'
                             +'；'.join(failures))
        _, lift_path, joint_path = min(paths, key=lambda p: p[0])
        samples = []
        for n, next_q in enumerate(lift_path):
            goal = dict(current)
            for j, i in enumerate(tuple(init.LEGS.values())[leg]):
                goal[i] = model.zero[leg, j]+model.encoder_sign[leg, j]*next_q[j]/TICK_DEG
            if leg == 1:
                u = n/(len(lift_path)-1)
                b = 35*u**4-84*u**5+70*u**6-20*u**7
                # L2 opening location: change each half's encoder-angle offset in configuration.
                for servo_id, delta_deg in l2_opening_deltas(c).items():
                    goal[servo_id] = closed_targets[servo_id]+delta_deg*b/TICK_DEG
            samples.append(goal)
        append(f'L{leg+1}从把手{route_label}抬高并转向下抓'+('，ID10同步张开60°、ID11保持' if leg == 1 else ''),
               'lift_open' if leg == 1 else 'lift', leg, samples,
               gate='抬臂完成并保持。确认机身稳定、篮筐和接头无干涉，再移到把手上方。', tcp=outside)
        split = len(approach_points)
        cartesian(f'L{leg+1}移至把手正上方{pregrasp_height:g} mm', 'approach', leg, outside, pregrasp[leg], joint_path[:split],
                  gate=('已到把手上方，ID10保持张开60°、ID11保持原位。确认扶手对准开口，再下抓。' if leg == 1
                        else '已到把手上方并保持。核对实际对准位置和机身稳定性，再张开轮爪。'))
        if leg != 1:
            samples = []
            for u in np.linspace(0, 1, 81):
                b = 35*u**4-84*u**5+70*u**6-20*u**7
                goal = dict(current)
                for i in tuple(init.WHEEL_PAIRS.values())[leg]:
                    goal[i] += 30*b/TICK_DEG
                samples.append(goal)
            append(f'L{leg+1}左右半爪各张开30°', 'open', leg, samples,
                   gate='轮爪张开完成并保持。确认扶手位于抓取开口下方，再下抓。')
        gate = ('确认左前爪与把手接触、能够支撑且机身稳定，再抬右前腿。' if leg == 1
                else ('双前爪接入完成，保持并监测；确认接触和支撑稳定。' if c.get('capture_only', False)
                      else '确认双前爪均接触、支撑稳定，再对齐后轮。'))
        cartesian(f'L{leg+1}用TCP +X半圆向下抓入把手', 'insert', leg, pregrasp[leg], capture[leg], joint_path[split-1:])
        # 接入到位后自动闭爪；返回本腿开爪前的实际整数目标，避免量化累计。
        samples = []
        for u in np.linspace(0, 1, 81):
            b = 35*u**4-84*u**5+70*u**6-20*u**7
            goal = dict(current)
            for i, closed in closed_targets.items():
                goal[i] += (closed-current[i])*b
            samples.append(goal)
        append(f'L{leg+1}抓入后闭合轮爪'+('（仅ID10回到原位，ID11保持）' if leg == 1 else ''), 'close', leg, samples,
               gate=gate, tcp=capture[leg])
        if leg == 1 and c['left_only']:
            return stages
    if c.get('capture_only', False):
        return stages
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


def export_cart_collision_path(log_path, output_path, sample_period=.1):
    """Export current planned targets for MATLAB; reads recorded limits, never opens hardware.

    Body offsets during preparation are inferred from the mean stationary-wheel
    constraint. Subsequent stages retain that offset. This is a kinematic audit,
    not measured body motion or a contact simulation.
    """
    if not math.isfinite(sample_period) or sample_period <= 0:
        raise ValueError('sample_period must be positive')
    events = [json.loads(line) for line in Path(log_path).read_text(encoding='utf-8-sig').splitlines()]
    event = next(e for e in events if e.get('kind') == 'configuration' and 'cart' in e)
    initial = {int(k): v for k, v in event['initial_targets'].items()}
    rows = {int(k): dict(min=v[0], max=v[1], mode=event['actual_modes'][k])
            for k, v in event['device_limits'].items()}
    config, model = cart_defaults(event['cart'].get('cart_profile', 'legacy')), Kinematics()
    diagnostics = []
    try:
        stages = build_plan(config, initial, rows, model, diagnostics=diagnostics)
    except ValueError as exc:
        if not diagnostics:
            raise
        # Rejected candidates are visualization-only, never returned as executable stages.
        candidates = []
        for entry in diagnostics:
            frames = []
            for at in range(0, len(entry['q_path']), 5):
                q = entry['q_start'].copy()
                q[entry['leg']-1] = entry['q_path'][at]
                offset = entry['body_offset_mm']
                tcp = np.array([model.fk(k, q[k]) for k in range(4)])+offset
                frames.append(dict(q_deg=q.tolist(), body_offset_mm=offset.tolist(),
                                   tcp_world_mm=tcp.tolist()))
            candidates.append(dict(branch=entry['branch'], leg=entry['leg'], frames=frames,
                minimum_bar_clearance_mm=entry['minimum_bar_clearance_mm'],
                intended_waypoints_world_mm=[(entry[key]+entry['body_offset_mm']).tolist()
                    for key in ('approach_point', 'above_point', 'capture_point')]))
        payload = dict(source_log=str(Path(log_path).resolve()), config=config,
                       model_id=model.model_id, executable=False, rejection=str(exc),
                       rejected_candidates=candidates)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        return output
    nominal = np.array([model.fk(k, q) for k, q in enumerate(model.angles(initial))])
    frames, offset, elapsed = [], np.zeros(3), 0.
    for index, stage in enumerate(stages):
        for t in np.linspace(0., stage.duration, max(2, math.ceil(stage.duration/sample_period)+1)):
            targets = stage.sample(t)
            q = model.angles(targets)
            tcp = np.array([model.fk(k, q[k]) for k in range(4)])
            if stage.kind in ('body', 'support_body', 'dual_support_body'):
                supports = [2, 3] if stage.kind == 'dual_support_body' else ([0, 2, 3] if stage.kind == 'support_body' else [0, 1, 2, 3])
                offset = np.mean((nominal-tcp)[supports], axis=0)
            frames.append(dict(time_s=elapsed+float(t), stage_index=index+1,
                               q_deg=q.tolist(), body_offset_mm=offset.tolist(),
                               tcp_world_mm=(tcp+offset).tolist(),
                               claw_half_deg=[[(targets[i]-initial[i])*TICK_DEG for i in pair]
                                              for pair in init.WHEEL_PAIRS.values()]))
        elapsed += stage.duration
    payload = dict(source_log=str(Path(log_path).resolve()), config=config,
                   model_id=model.model_id, sample_period_s=sample_period,
                   stages=[dict(name=s.name, kind=s.kind, leg=s.leg+1,
                                duration_s=s.duration) for s in stages], frames=frames)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    return output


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
        self.normal_profiles = profiles
        self.lift_profile_ids = ()
        self.initial_rows = {i: dict(r, mode=rows[i]['mode']) for i, r in self.initial_rows.items()}
        return targets

    def select_lift_profiles(self, stage):
        if stage.kind == 'rod_lift_spread':
            changes = {}
            for i in stage.active:
                peak = derivative_max(stage.curves[INDEX[i]], 1)*TICK_DEG/stage.duration
                requested = math.ceil(peak/VELOCITY_UNIT)
                if requested > self.normal_profiles[i]:
                    changes[i] = min(requested, self.initial_rows[i]['velocity_limit'])
            self.lift_profile_ids = tuple(changes)
        else:
            changes = {i:self.normal_profiles[i] for i in self.lift_profile_ids}
            self.lift_profile_ids = ()
        if changes:
            self.bus.group(112, 4, changes)
            feedback = self.read()
            if any(feedback[i]['profile_velocity'] != v for i,v in changes.items()):
                raise RuntimeError('L2接近阶段速度切换回读不一致')

    def send(self, targets):
        changed = {i: targets[i] for i in IDS if i not in getattr(self, 'released_ids', ())
                   and self.last_sent.get(i) != targets[i]}
        if changed:
            self.bus.group(116, 4, changed)
            self.last_sent.update(changed)


class CartController:
    # 其他独立任务复用通信/监控循环，通过这些钩子提供自身规划和文案。
    output_dir = OUTPUT
    task_name = '推车'
    ready_text = '左前腿接入路径预检完成。确认四足着地、外部防倾支撑到位，再开始下蹲与重心转移调试。'
    done_text = '左前爪接入及闭合目标已到位，24舵机保持力矩；不再抬右前腿。实际夹持、承重及稳定性须人工确认。'
    motion_speed_scale = CART_SPEED_SCALE

    def make_plan(self, initial):
        self.l1_plan_blocked_reason = None
        self.terminal_state = 'done'
        if (self.config.get('cart_profile') == 'rod_task'
                and not self.config.get('left_only',False)
                and not self.config.get('prepare_l2_teaching',False)):
            # Validate the unchanged L2 prefix first. Any L2 failure still aborts;
            # a failure confined to the subsequent plan cannot disable that prefix.
            left_stages = build_plan(self.config,initial,self.io.initial_rows,self.model,
                                     speed_scale=self.motion_speed_scale,stop_after_l2=True)
            try:
                return build_plan(self.config,initial,self.io.initial_rows,self.model,
                                  speed_scale=self.motion_speed_scale)
            except ValueError as exc:
                self.l1_plan_blocked_reason = str(exc)
                self.terminal_state = 'l1_blocked'
                self.ready_text = ('L2接入路径已独立通过预检，可执行左腿流程；'
                                   'L1及后续方案未通过，完成L2合爪后保持，不进入右腿准备或抬臂。')
                self.done_text = ('L2合爪目标到位，24台保持并持续监测；请确认左爪实际夹持。'
                                  'L1及后续方案未通过预检，禁止下一阶段；原因：'+str(exc))
                left_stages[-1].gate = self.done_text
                return left_stages
        return build_plan(self.config, initial, self.io.initial_rows, self.model,
                          speed_scale=self.motion_speed_scale)

    @property
    def phase_tolerance_ticks(self):
        degrees = (ROD_OPEN_PHASE_TOLERANCE_DEG
                   if getattr(self,'config',{}).get('cart_profile') == 'rod_task'
                   else OPEN_PHASE_TOLERANCE_DEG)
        return math.floor(degrees/TICK_DEG)

    def opening_follow_thresholds(self, stage, rows, targets):
        """默认中途等待滞回；任务可在既有硬容差内细化终点收敛。"""
        normal = self.phase_tolerance_ticks-8, self.phase_tolerance_ticks-12
        if (getattr(self, 'config', {}).get('cart_profile') != 'rod_task'
                or stage is None or stage.kind != 'open' or stage.leg not in (0, 1)):
            return normal
        pair = tuple(init.WHEEL_PAIRS.values())[stage.leg]
        if set(stage.active) != set(pair):
            return normal
        # A stopped servo may retain a small position residual. Resume only along
        # the original opening curve; candidate goals still obey the lead guard.
        if any(stage.goal[i] < targets[i]
               or rows[i]['velocity'] != 0 or rows[i].get('velocity_trajectory') != 0
               or rows[i].get('position_trajectory') != targets[i]
               or rows[i].get('device_goal') != targets[i]
               or abs(targets[i]-rows[i]['position']) > CART_POSITION_TOLERANCE_TICKS
               for i in pair):
            return normal
        sent_final = all(targets[i] == stage.goal[i] for i in pair)
        limit = self.phase_tolerance_ticks if sent_final else self.phase_tolerance_ticks-1
        if opening_phase_error(stage, rows, targets) > limit:
            return normal
        return limit+1, limit

    def opening_candidate_limit(self, stage, rows, targets):
        """Stopped rod-opening residuals may advance with one tick of hard-limit margin."""
        if (getattr(self, 'config', {}).get('cart_profile') == 'rod_task'
                and stage is not None and stage.kind == 'open' and stage.leg in (0, 1)
                and self.opening_follow_thresholds(stage, rows, targets)[1] >= self.phase_tolerance_ticks-1):
            return self.phase_tolerance_ticks-1
        return self.phase_tolerance_ticks-4

    def endpoint_ok(self, stage, rows):
        return self.endpoint_status(stage, rows)['ok']

    def endpoint_status(self, stage, rows):
        """返回同一到位判据的数值依据；TCP位置由编码器和模型推算。"""
        if stage.kind == 'rod_rotate':
            left,right = tuple(init.WHEEL_PAIRS.values())[stage.leg]
            phase_error = abs(rows[left]['position']+rows[right]['position']
                              -stage.goal[left]-stage.goal[right])
            return dict(ok=phase_error <= 16, error_mm=None, capture_ok=phase_error <= 16,
                        closed_phase_error_tick=phase_error)
        if stage.tcp_goal is None:
            return dict(ok=True, error_mm=None, capture_ok=True)
        q = self.model.angles({i: rows[i]['position'] for i in IDS})
        if stage.kind in ('body', 'support_body', 'dual_support_body'):
            actual = np.array([self.model.fk(k, q[k]) for k in range(4)])
            errors = np.linalg.norm(actual-stage.tcp_goal, axis=1)
            capture_ok = True
            held = (0, 1) if stage.kind == 'dual_support_body' else ((1,) if stage.kind == 'support_body' else ())
            for k in held:
                left, right = tuple(init.WHEEL_PAIRS.values())[k]
                geometry_ok = capture_geometry(self.model, k, q[k], stage.geometry_config, self.io.cfg.radius)['ok']
                phase = abs(rows[left]['position']+rows[right]['position']-stage.goal[left]-stage.goal[right])
                capture_ok = capture_ok and geometry_ok and phase <= 16
            tolerance = CART_TCP_TOLERANCE_MM
            return dict(ok=bool(np.all(errors <= tolerance) and capture_ok), error_mm=float(max(errors)),
                        tolerance_mm=tolerance, capture_ok=capture_ok, errors_mm=errors.tolist(),
                        actual_mm=actual.tolist(), target_mm=stage.tcp_goal.tolist())
        geometry_config = stage.geometry_config or self.config
        point = self.model.fk(stage.leg, q[stage.leg])
        error = float(np.linalg.norm(point-stage.tcp_goal))
        capture_ok = True
        geometry = {}
        if stage.kind == 'approach':
            pose = self.model.fk_pose(stage.leg, q[stage.leg])
            below = np.array([geometry_config['near_handle_x_mm'], point[1], handle_axis_z(geometry_config)])-point
            capture_ok = bool(point[2] >= handle_axis_z(geometry_config) and pose[:3, 0] @ below > 0)
        if stage.kind in ('insert', 'close', 'rod_capture', 'rod_close', 'rod_restore'):
            geometry = capture_geometry(self.model, stage.leg, q[stage.leg], geometry_config, self.io.cfg.radius)
            capture_ok = geometry['ok']
        if stage.kind in ('close', 'rod_close', 'rod_restore'):
            left, right = tuple(init.WHEEL_PAIRS.values())[stage.leg]
            phase_error = abs(rows[left]['position']+rows[right]['position']
                              -stage.goal[left]-stage.goal[right])
            geometry['closed_phase_error_tick'] = phase_error
            capture_ok = capture_ok and phase_error <= 16
        tolerance = CART_TCP_TOLERANCE_MM
        return dict(ok=error <= tolerance and capture_ok,
                    error_mm=error, tolerance_mm=tolerance,
                    actual_mm=point.tolist(), target_mm=np.asarray(stage.tcp_goal).tolist(),
                    capture_ok=capture_ok, grasp_geometry=geometry)

    def __init__(self, config, port=init.DEFAULT_PORT, baud=1000000):
        self.config = dict(config)
        self.released_ids = set()
        self.l1_plan_blocked_reason = None
        self.terminal_state = 'done'
        if config.get('cart_profile') == 'rod_task':
            self.opening_limits_by_leg = {'L2': 120., 'L1': 120.}
            self.ready_text = '双前腿接杆预检完成：左腿先接入并保持，人工核对后右腿接入；J4保持。确认可靠支撑后开始准备动作。'
            self.done_text = '双爪接入及后腿/机身支撑调整目标已到位，24台保持，不自动推行；请检查实际夹持与支撑。'
        self.encoder_generation = 0
        if config.get('encoder_adjustment', False) and (not config.get('prepare_l2_teaching')
                or config.get('release_l2_after_prepare', True)):
            raise ValueError('编码器调节必须使用两段准备后全机保持模式')
        if config.get('prepare_l2_teaching', False):
            self.ready_text = '准备动作预检完成。确认四足着地、机身有可靠支撑，再开始下蹲。'
            self.done_text = '下蹲及右后平移完成；L2六舵机已确认卸力，其他18台保持并持续监测。可在承托L2的情况下手动摆姿态。'
            if not config.get('release_l2_after_prepare', True):
                self.done_text = '下蹲及右后平移完成，停在抬左前臂之前；24台舵机全部上力保持并持续监测。'
        if self.task_name == '推车':
            validate_config(self.config)
            self.motion_speed_scale = config['motion_speed_scale']
        self.events, self.commands = queue.Queue(), queue.Queue()
        self.stop = threading.Event()
        self.last_ui = time.monotonic()
        self.model = Kinematics()
        self.io = CartHardware(replace(settings(), wheel_speed=REAR_SPEED*self.motion_speed_scale,
                                      steer_speed=JOINT_SPEED*self.motion_speed_scale), port, baud)
        self.io.motion_speed_scale = self.motion_speed_scale
        if config.get('cart_profile') == 'rod_task':
            initialization_scale = config.get('initialization_speed_scale', 1.)
            self.io.initialization_speed = init.INITIALIZE_SPEED_DEG_S*initialization_scale
            self.io.initialization_wheel_speed = init.WHEEL_SPEED_DEG_S*initialization_scale
            self.io.initialization_speed_limit = 10.*initialization_scale
        self.event_log = None
        self.last_feedback = None
        self.thread = None
        self.last_joints = []
        self.last_endpoint = None

    def emit_encoder_ready(self, targets, rows):
        self.encoder_generation += 1
        self.emit('encoder_ready', generation=self.encoder_generation,
                  targets={i: targets[i] for i in L2_ENCODER_IDS},
                  actual={i: rows[i]['position'] for i in L2_ENCODER_IDS},
                  bounds={i: init.initialization_bounds(i, self.io.initial_rows[i]) for i in L2_ENCODER_IDS})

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
            expected_torque = 0 if i in self.released_ids else 1
            if r['torque'] != expected_torque or r['error'] or r['mode'] != self.io.operating_modes[i] or r['drive'] or r['watchdog'] != 50:
                raise RuntimeError(f'ID{i}状态异常：期望mode={self.io.operating_modes[i]}，'
                                   f'实测mode={r["mode"]}、torque={r["torque"]}、'
                                   f'error={r["error"]}、drive={r["drive"]}、watchdog={r["watchdog"]}')
            lo, hi = init.initialization_bounds(i, self.io.initial_rows[i])
            if not lo-8 <= r['position'] <= hi+8:
                raise RuntimeError(f'ID{i}实测位置超出本次设备坐标限位')
            if i not in self.released_ids and abs(r['position']-targets[i]) > (FOLLOW_HARD_ERROR_TICKS if stage and i in stage.active
                                               else CART_POSITION_TOLERANCE_TICKS):
                raise RuntimeError(f'ID{i}偏离当前{self.task_name}目标：目标{targets[i]}，实测{r["position"]}')
        for leg, (left, right) in init.WHEEL_PAIRS.items():
            if left in self.released_ids and right in self.released_ids:
                continue
            actual = rows[left]['position']+rows[right]['position']-initial[left]-initial[right]
            expected = targets[left]+targets[right]-initial[left]-initial[right]
            # 张开后的接入、保持和推车沿用开爪容差，避免换阶段回落到16 tick。
            # 闭合轮爪（含步态）的原有相位保护仍独立保留。
            closing = stage is not None and stage.kind in ('close', 'rod_close', 'rod_restore') and stage.leg == tuple(init.WHEEL_PAIRS).index(leg)
            rotating = (stage is not None and stage.kind in ('rod_rotate', 'rod_restore', 'rod_lift_spread')
                        and stage.leg == tuple(init.WHEEL_PAIRS).index(leg))
            tolerance = self.phase_tolerance_ticks if expected != 0 or closing or rotating else 16
            # Counter-rotation has zero commanded opening but transient differential lag.
            # Endpoint checks still require the original closed-phase accuracy before holding.
            margin = self.phase_tolerance_ticks if rotating else 16
            if not -margin <= actual <= getattr(self, 'opening_limits_by_leg', {}).get(leg, getattr(self, 'max_opening_deg', 60.))/TICK_DEG+margin or abs(actual-expected) > tolerance:
                raise RuntimeError(f'{leg}推车开合相位异常：实测{actual*TICK_DEG:.2f}°，目标{expected*TICK_DEG:.2f}°；'
                                   f'误差{abs(actual-expected)} tick，当前容差{tolerance} tick，边界余量{margin} tick')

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
                             'cycle_s', 'read_s', 'previous_log_s', 'previous_send_s', 'communication_timing_json',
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
                                 json.dumps(getattr(self.io, 'last_read_timing', {}), separators=(',', ':')),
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
                              l1_plan_blocked_reason=getattr(self,'l1_plan_blocked_reason',None),
                              stages=[dict(name=s.name, seconds=s.duration, gate=s.gate,
                                           goal_ticks=s.goal,
                                           tcp_goal_mm=None if s.tcp_goal is None else s.tcp_goal.tolist(),
                                           geometry_config=s.geometry_config)
                                      for s in stages])
                    self.emit('state', state='waiting', text=self.ready_text)
                try:
                    command = self.commands.get_nowait()
                except queue.Empty:
                    command = None
                if isinstance(command, dict) and command.get('kind') == 'encoder':
                    ready = (self.config.get('encoder_adjustment', False) and stages is not None
                             and waiting and index == len(stages)-1 and not self.released_ids)
                    try:
                        if not ready or command.get('generation') != self.encoder_generation:
                            raise ValueError('尚未完成准备、正在运动或调节请求已过期；保持原目标')
                        manual = encoder_adjustment_stage(command.get('targets'), targets, initial,
                                                          self.io.initial_rows)
                    except ValueError as exc:
                        self.emit('encoder_rejected', text=str(exc), ready=ready)
                    else:
                        # Reuse the existing following, timing, endpoint and fault guards.
                        stages.append(manual)
                        index = len(stages)-1
                        stage = manual
                        waiting, elapsed, scale, settled = False, 0., 0., 0
                        catch_since = settling_since = None
                        dt = 0.
                        self.encoder_generation += 1
                        self.emit('state', state='moving', text=manual.name)
                        self.emit('encoder_command', targets=manual.goal, duration_s=manual.duration)
                if command == 'continue' and stages is not None and waiting and index < len(stages)-1:
                    index += 1
                    stage = stages[index]
                    if stage.kind == 'rod_lift_spread' or getattr(self.io,'lift_profile_ids',()):
                        self.io.select_lift_profiles(stage)
                    waiting, elapsed, scale, settled = False, 0., 0., 0
                    catch_since = settling_since = None
                    self.emit('state', state='moving', text=stage.name)
                    dt = 0.
                if stage is not None and not waiting and cycle_ready:
                    errors = {i: abs(rows[i]['position']-targets[i]) for i in stage.active}
                    phase_error = opening_phase_error(stage, rows, targets)
                    phase_pause, phase_resume = self.opening_follow_thresholds(stage, rows, targets)
                    if catch_since is None and (any(e >= FOLLOW_PAUSE_TICKS for e in errors.values())
                                                or phase_error >= phase_pause):
                        catch_since, best, progress, scale = now, dict(errors), {i: now for i in errors}, 0.
                        phase_best, phase_progress = phase_error, now
                        catch_settled = 0
                        self.emit('notice', text='等待当前阶段关节跟上，固定目标并保持24个力矩'
                                  +(f'；开合两侧合计误差{phase_error} tick，恢复要求≤{phase_resume} tick；'
                                    +opening_phase_detail(stage, rows, targets)
                                    if stage.kind in ('open', 'close', 'lift_open', 'rod_lift_spread', 'rod_close', 'rod_rotate', 'rod_restore') else ''))
                        self.snapshot_joints('开始等待跟随')
                    if catch_since is not None:
                        for i, error in errors.items():
                            if error <= follow_resume_tolerance(i) or error <= best[i]-2:
                                best[i], progress[i] = error, now
                            elif now-progress[i] > 10:
                                raise RuntimeError(f'ID{i}{self.task_name}阶段保持目标10秒仍未收敛：{error} tick'
                                                   f'（中途恢复须≤{follow_resume_tolerance(i)} tick）')
                        if stage.kind in ('open', 'close', 'lift_open', 'rod_lift_spread', 'encoder', 'rod_close', 'rod_rotate', 'rod_restore'):
                            if phase_error <= phase_resume or phase_error <= phase_best-2:
                                phase_best, phase_progress = phase_error, now
                            elif now-phase_progress > 10:
                                raise RuntimeError(f'开合相位保持目标10秒仍未收敛：{phase_error} tick'
                                                   f'（恢复须≤{phase_resume} tick）；'
                                                   +opening_phase_detail(stage, rows, targets))
                        ready = (all(e <= follow_resume_tolerance(i) and abs(rows[i]['velocity']) <= 1
                                     for i, e in errors.items())
                                 and phase_error <= phase_resume)
                        catch_settled = catch_settled+1 if ready else 0
                        if catch_settled >= FOLLOW_RESUME_SAMPLES:
                            catch_since, dt = None, 0.
                            self.emit('notice', text='跟随误差连续三轮满足恢复条件，从零时间倍率继续；阶段终点仍单独检查',
                                      opening_phase_error_ticks=phase_error,
                                      opening_phase_resume_ticks=phase_resume)
                            self.snapshot_joints('满足中途恢复条件')
                        elif now-catch_since > 30:
                            raise RuntimeError(f'{self.task_name}阶段跟随等待超时')
                    if catch_since is None and elapsed < stage.duration:
                        # 半数加速度留给时间倍率恢复；反馈冻结不承诺连续加速度。
                        new_scale = min(1., scale+dt*JOINT_ACCEL*self.motion_speed_scale/(2*JOINT_SPEED))
                        proposed = min(stage.duration, elapsed+dt*(scale+new_scale)/2)
                        candidate = stage.sample(proposed)
                        if (any(abs(candidate[i]-rows[i]['position']) > FOLLOW_LEAD_TICKS for i in stage.active)
                                or opening_phase_error(stage, rows, candidate) > self.opening_candidate_limit(stage, rows, targets)):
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
                                   if abs(rows[i]['position']-targets[i]) >
                                   (8 if stage.kind == 'encoder' else CART_POSITION_TOLERANCE_TICKS)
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
                        if 'heading_ok' in endpoint:
                            detail += f'；轮爪朝向最大偏差{max(map(abs, endpoint["heading_deg"])):.2f}°（要求≤3°）'
                        if not endpoint['capture_ok']:
                            detail += '；接入几何条件未满足'
                        if settled >= 3:
                            self.snapshot_joints('阶段到位：'+stage.name)
                            if (index == len(stages)-1 and self.config.get('prepare_l2_teaching', False)
                                    and self.config.get('release_l2_after_prepare', True)
                                    and not self.released_ids):
                                released = set(init.LEGS['L2']) | set(init.WHEEL_PAIRS['L2'])
                                for servo_id in sorted(released):
                                    self.io.bus.write(servo_id, 64, 1, 0)
                                confirmed = self.io.read()
                                if any(confirmed[i]['torque'] != (0 if i in released else 1) for i in IDS):
                                    raise RuntimeError('L2卸力/其他18台保持力矩回读不符合要求')
                                self.released_ids = released
                                self.io.released_ids = released
                                self.check(confirmed, targets, initial, None)
                                rows = confirmed
                                self.emit('teaching_ready', released_ids=sorted(released),
                                          torque={i: rows[i]['torque'] for i in IDS})
                            if stage.gate or index == len(stages)-1:
                                waiting = True
                                self.emit('state', state=getattr(self,'terminal_state','done') if index == len(stages)-1 else 'waiting',
                                          text=stage.gate if index < len(stages)-1 else
                                          ('L2编码器调节到位，24台保持；可继续调节。' if stage.kind == 'encoder' else self.done_text))
                                if index == len(stages)-1 and self.config.get('encoder_adjustment', False):
                                    self.emit_encoder_ready(targets, rows)
                            else:
                                index += 1
                                stage = stages[index]
                                elapsed, scale, settled = 0., 0., 0
                                catch_since = settling_since = None
                                self.emit('state', state='moving', text=stage.name)
                        elif now-settling_since > 20 and not at_goal:
                            # A newly passing sample must get its remaining stable
                            # confirmations even when the original deadline elapsed.
                            if can_hold_endpoint_precision(stage, pending, endpoint):
                                # Keep this stage at its final target; continue commands are
                                # ignored because waiting stays False. All readback/fault
                                # checks and explicit stop/heartbeat handling remain active.
                                if now-last_endpoint_notice >= 1:
                                    self.emit('state', state='precision_hold',
                                              text=f'到位精度未达标，保持当前目标并持续监测：{detail}；'
                                                   '超过到位容差不自动接受，保持并禁止下一步；设备及几何保护仍有效。',
                                              stage_index=index, endpoint=self.last_endpoint)
                                    last_endpoint_notice = now
                            else:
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
                      communication_timing=getattr(self.io, 'last_read_timing', {}),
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
