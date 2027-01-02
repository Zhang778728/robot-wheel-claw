"""推车实机任务：共享MDH/初始化/通信，主入口在L2持杆和支撑转移到位后保持。

导入不连接设备。姿态、碰撞、接触力和机身定位没有传感器闭环。

阅读顺序（顶部抓杆）：
  cart_defaults / validate_config：读参数、检查参数含义；
  Kinematics：编码器 ↔ 关节角 ↔ 轮心位置/姿态；
  build_plan：生成途经点和完整关节轨迹；
  opening_target_direction / claw_direction_targets：到杆上方后，半爪开口朝下并向+X偏转；
  CartController.endpoint_status / run：实测回读判定和逐阶段执行。
距离均为毫米，公开关节角均为度，tick为编码器原始刻度；
numpy三角函数内部使用弧度。机身+X向前、+Y向左、+Z向上。
"""
from dataclasses import dataclass, replace
import csv
from itertools import count
import json
import math
from pathlib import Path
import queue
import threading
import time
import traceback

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline
from scipy.ndimage import gaussian_filter1d

import initialize_robot as init
from path_motion import (Hardware, settings, TICK_DEG, VELOCITY_UNIT,
                         StatusPacketLoss, SYNC_READ_TIMEOUT_MS,
                         derivative_max, TRACE_FIELDS, DIAGNOSTIC_FIELDS)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'matlab_sim/output/cart_push'
IDS = init.ALL_IDS
CART_OPERATING_MODES = {i: (3 if i in init.POSITION_MODE_IDS else 4) for i in IDS}
CART_OPENING_LIMITS_DEG = {'L1':120., 'L2':120., 'L3':60., 'L4':60.}
JOINT_SPEED = 3.0
JOINT_ACCEL = 1.0
HALF_SPEED = 1.374
REAR_SPEED = 2.0
PUSH_STEP_MM = 100
ROLLING_KINDS = ('rear_push', 'rear_roll', 'roll_index', 'path_drive')
PUSH_SPEED_SCALE = 3.
CART_SPEED_SCALE = 2.0  # 仅推车；步态保留1倍，初始化使用公共独立速度。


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


@dataclass
class LeadGuard:
    """下一步受限持续两秒时锁住整组进度，避免在跟随阈值附近反复启停。"""
    since: float | None = None
    axis: int | None = None
    resume_limit: int = 0

    def observe(self, now, limits, errors, targets, candidate, goal):
        blocked = next((i for i, limit in limits.items()
                        if errors[i] >= limit and candidate[i] == targets[i] != goal[i]), None)
        if blocked is None:
            self.since = None
        elif self.since is None:
            self.since = now
        elif now - self.since >= 2.:
            self.axis = blocked
            self.resume_limit = limits[blocked] - 3
        return self.axis is not None

    def can_resume(self, rows, targets):
        i = self.axis
        return i is None or (abs(rows[i]['position'] - targets[i]) <= self.resume_limit
                             and abs(rows[i]['velocity']) <= 1)


def opening_pairs(stage):
    """手写同步动作只跟踪本组参与的半爪对。"""
    if stage is None:
        return ()
    if stage.kind == 'rear_open':
        return tuple((leg, init.WHEEL_PAIRS[leg]) for leg in ('L3', 'L4'))
    if stage.kind == 'encoder_move':
        return tuple((leg, pair) for leg, pair in init.WHEEL_PAIRS.items()
                     if any(i in stage.active for i in pair))
    if stage.kind not in ('open', 'close', 'rod_close', 'rod_rotate'):
        return ()
    pairs = tuple(init.WHEEL_PAIRS.items())
    return pairs if stage.leg == -1 else (pairs[stage.leg],)


def opening_phase_error(stage, rows, targets):
    """开合两侧误差之和；滚动阶段继续使用原有独立相位保护。"""
    selected = opening_pairs(stage)
    if not selected:
        return 0
    return max(abs(targets[left]+targets[right]-rows[left]['position']-rows[right]['position'])
               for _, (left, right) in selected)


def opening_phase_detail(stage, rows, targets):
    """最差一对的实际残差；供等待/超时报错显示，不改变判据。"""
    leg, (left, right) = max(opening_pairs(stage), key=lambda item: abs(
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


def cart_defaults():
    """读取唯一的L2顶部抓杆配置；GUI编辑不写回默认文件，导入不连接设备。"""
    c = json.loads((ROOT / 'matlab_sim/data/cart_geometry.json').read_text(encoding='utf-8-sig'))
    shared = json.loads((ROOT / 'matlab_sim/data/four_leg_mdh.json').read_text(encoding='utf-8-sig'))
    # 名义地面用于准备动作；杆高度另用实测机身原点高度换算。
    c['ground_z_mm'] = -(shared['mdh_a_mm'][2]+shared['mdh_d_mm'][3]+shared['tool_translation_mm'][2]+shared['planar_motion']['wheel_radius_mm'])
    return c


def staged_cart_defaults():
    """分段试验单独启用，不改旧实测读数或原入口。"""
    return dict(cart_defaults(), staged_support=True, final_front_pose_file=None,
                support_back_mm=2., support_rise_mm=7., trial_lift_mm=3.,
                support_pitch_deg=.3, push_distance_mm=0.,
                pre_l1_speed_scale=1., initialization_speed_scale=1.)


def push_defaults(staged=False):
    """普通和分段推车均停在支撑转移后。独立试验另行启用L1接杆。"""
    c=staged_cart_defaults() if staged else cart_defaults()
    return dict(c,upright_grasp=True,l1_grasp_enabled=False,final_front_pose_file=None,push_distance_mm=0.,
                rod_top_grip_y_offset_mm=62.,rod_capture_j3_extra_deg=0.,
                l2_preclose_j3_deg=10.0,  # L2 合爪前仅 J3（ID8）再向下转的度数，填 0 跳过
                l1_capture_j3_deg=24.,pre_l1_speed_scale=1.)


BODY_RANGES = dict(body_lower_mm=(1,60), body_back_mm=(0,80), body_right_mm=(0,80),
                   body_speed_mm_s=(.5,20), motion_speed_scale=(.1,4))


def validate_ranges(c, ranges):
    for key, (lo, hi) in ranges.items():
        value = c.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'{key}须在{lo}～{hi}范围内')


def validate_config(c):
    """连接设备前检查输入；范围不是实机安全证明，完整路径还须用回读限位预检。"""
    ranges = dict(BODY_RANGES, near_handle_x_mm=(1,1500),center_y_mm=(-1000,1000),
                  handle_axis_height_mm=(1,1500),width_mm=(1,1000),handle_usable_length_mm=(1,1000),
                  handle_diameter_mm=(1,100),rod_body_origin_height_after_prepare_mm=(1,1500),
                  rod_z_compensation_mm=(0,70),
                  rod_balance_extra_back_mm=(0,20),rod_balance_extra_right_mm=(0,30),
                  rod_balance_speed_mm_s=(.5,12),rod_capture_speed_scale=(.1,2),
                  rod_l2_j1_finish_fraction=(.6,1),tcp_speed_mm_s=(1,20),
                  rod_top_clearance_mm=(75,120),rod_top_retreat_mm=(60,180),
                  rod_top_capture_offset_mm=(5,45),rod_top_grip_y_offset_mm=(-100,100),
                  rod_top_capture_x_offset_mm=(-20,20),
                  rod_top_side_offset_mm=(100,260),rod_top_direction_tolerance_deg=(1,15),
                  rod_top_rotate_speed_scale=(1,5),rod_opening_forward_tilt_deg=(0,45))
    if c.get('upright_grasp') and (c.get('final_front_pose_file') or 'l1_grasp_enabled' not in c
                                  or c.get('rod_capture_mode')!='j3_dominant' or c.get('rod_capture_j3_extra_deg')):
        raise ValueError('直立搭杆须明确是否启用L1，使用J3主导接杆，不能叠加历史J3补偿或旧姿态复现')
    if 'push_speedup' in c:
        ranges['push_speedup']=(1,2)
    if 'push_distance_mm' in c:
        ranges['push_distance_mm']=(0,PUSH_STEP_MM)
    if c.get('staged_support'):
        if not (c.get('upright_grasp') or c.get('l1_grasp_enabled')) or c.get('final_front_pose_file'):
            raise ValueError('分段承重须使用直立搭杆或双爪流程，并关闭旧实测姿态复现')
        ranges.update(support_back_mm=(0,10), support_rise_mm=(1,8), trial_lift_mm=(1,5),
                      push_distance_mm=(0,PUSH_STEP_MM))
        if c.get('l1_grasp_enabled'):
            ranges.update(support_pitch_deg=(0,1), l1_lift_gather_height_mm=(11,40))
        if c.get('pre_l1_speed_scale') != 1 or c.get('initialization_speed_scale') != 1:
            raise ValueError('分段试验禁用初始化和前段额外加速')
    validate_ranges(c, ranges)
    if 0 < c.get('push_distance_mm',0) < 1:
        raise ValueError(f'每次推车距离须为0（关闭）或1～{PUSH_STEP_MM} mm')
    if c.get('push_distance_mm') and not c.get('l1_grasp_enabled'):
        raise ValueError('后轮推车需要双前爪抓杆流程')
    if c.get('cart_profile') != 'rod_top' or c.get('rod_axis_body') != [0,1,0]:
        raise ValueError('当前仅支持L2从顶部接入沿机身Y方向的横杆')
    if c.get('initialization_speed_scale') not in (1.,2.):
        raise ValueError('初始化倍率仅支持1或2')
    if c['rod_body_origin_height_after_prepare_mm'] >= c['handle_axis_height_mm']:
        raise ValueError('杆轴须高于准备后的机身原点')
    if c['handle_usable_length_mm'] > c['width_mm']:
        raise ValueError('可抓直段不能超过杆长')
    radius=settings().radius
    if c['rod_top_clearance_mm'] <= radius+c['handle_diameter_mm']/2+5:
        raise ValueError('顶部净空须覆盖轮爪半径、管半径和5 mm模型余量')
    if c['rod_top_capture_offset_mm']+c['handle_diameter_mm']/2 >= radius:
        raise ValueError('套杆轮心偏距与管半径之和须小于轮爪半径')
    inward = c.get('l1_inward_during_l2_lift_deg', 0.)
    if isinstance(inward,bool) or not isinstance(inward,(int,float)) or not math.isfinite(inward) or not 0 <= inward <= 35:
        raise ValueError('L1同步向+X收拢角须在0～35°范围内（不是实机安全范围）')
    if c.get('rod_capture_mode','linear') not in ('linear','j3_dominant'):
        raise ValueError('接入模式须为linear或j3_dominant')
    if c.get('rod_capture_mode') == 'j3_dominant':
        allowance = c.get('rod_capture_j2_max_deg')
        if isinstance(allowance,bool) or not isinstance(allowance,(int,float)) or not math.isfinite(allowance) or not 0 <= allowance <= 5:
            raise ValueError('J3主导接入时J2最大配合角须在0～5°范围内')
    extra = c.get('rod_capture_j3_extra_deg',0.)
    if isinstance(extra,bool) or not isinstance(extra,(int,float)) or not math.isfinite(extra) or not 0 <= extra <= 20:
        raise ValueError('J3实机追加补偿角须在0～20°范围内')
    if extra and c.get('rod_capture_mode') != 'j3_dominant':
        raise ValueError('J3追加补偿仅用于j3_dominant模式')
    drop = c.get('l2_preclose_j3_deg', 0.)
    if isinstance(drop, bool) or not isinstance(drop, (int, float)) or not math.isfinite(drop) or not 0 <= drop < 360:
        raise ValueError('L2合爪前J3下摆角须为非负有限值，且小于一圈')
    if drop and not round(drop/TICK_DEG):
        raise ValueError('L2合爪前J3下摆不足半个编码器刻度，填0可跳过')
    if c.get('rod_opening_mode','model') not in ('model','measured_ticks'):
        raise ValueError('轮爪张开模式须为model或measured_ticks')
    if c.get('rod_opening_mode') == 'measured_ticks':
        for key in ('rod_opening_measured_ticks','rod_opening_measured_offsets','rod_opening_reference_closed_ticks'):
            values = c.get(key)
            if not isinstance(values,dict) or set(values) != {'10','11'} or any(type(v) is not int for v in values.values()):
                raise ValueError(f'{key}须包含ID10/11的整数记录')
    if not isinstance(c.get('l1_grasp_enabled',False),bool):
        raise ValueError('l1_grasp_enabled须为布尔值')
    if not isinstance(c.get('auto_l2_sequence',False),bool):
        raise ValueError('auto_l2_sequence须为布尔值')
    if c.get('l1_grasp_enabled',False):
        for key,lo,hi in (('l1_grip_y_offset_mm',-130,-20),):
            value=c.get(key)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f'{key}须在{lo}～{hi}范围内')
    before_l1 = c.get('pre_l1_speed_scale',1.)
    if isinstance(before_l1,bool) or not isinstance(before_l1,(int,float)) or not math.isfinite(before_l1) or not 1 <= before_l1 <= 9:
        raise ValueError('L1接杆前额外速度倍率须在1～9范围内')
    bounds = dict(l1_body_left_mm=30, l2_support_j4_deg=10)
    if not c.get('staged_support') or c.get('l1_grasp_enabled'):
        bounds.update(l1_lift_retract_mm=30, l1_lift_inward_mm=30, l1_lift_gather_height_mm=40)
    if c.get('l1_grasp_enabled'):
        bounds.update(l1_extra_z_mm=70, l1_capture_j3_deg=30,
                      l1_vertical_until_height_mm=800, l1_lift_max_forward_mm=300)
        fold_j1=c.get('l1_fold_j1_deg',-30.)
        if isinstance(fold_j1,bool) or not isinstance(fold_j1,(int,float)) or not math.isfinite(fold_j1) or not -90 <= fold_j1 <= 90:
            raise ValueError('L1抬高阶段J1目标须为−90～90°的有限机械角')
    for key, high in bounds.items():
        value=c.get(key,0.)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0 <= value <= high:
            raise ValueError(f'{key}须在0～{high}范围内；这是实验调整范围，不是稳定性保证')
    l2_opening_deltas(c)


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
        self.forearm = p['mdh_d_mm'][3]

    def rotation(self, leg):
        c, s = np.cos(np.deg2rad(self.phi[leg])), np.sin(np.deg2rad(self.phi[leg]))
        return np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.]])

    def fk(self, leg, q):
        """正运动学：一条腿的机械角q[0:4] → 机身系轮心XYZ（mm）。

        J4轴线穿过轮心，转J4不移动轮心，所以这里仅使用J1～J3。
        安装偏角、髋位置和连杆长度均来自共享MDH，不能用它们充当高度补偿。
        """
        # v4中q1俯视顺时针；J2/J3仍沿+v，解析辅助角均取机械角的相反数。
        q1, q2, q3 = -np.deg2rad(q[:3])
        rho = self.a1+self.a2*np.sin(q2)+self.length*np.sin(q2+q3)
        x = rho*np.cos(q1)+self.b*np.sin(q1)
        y = rho*np.sin(q1)-self.b*np.cos(q1)
        z = -self.a2*np.cos(q2)-self.length*np.cos(q2+q3)
        return self.hips[leg]+self.rotation(leg) @ np.array([x, -y, -z])

    def angles(self, targets):
        # 编码器不是机械角本身：先减零位，再乘方向符号和每tick角度。
        # 特别是J2方向与其余部分轴不同，不能直接拿tick增减当顺/逆时针。
        return np.array([[self.encoder_sign[k, j]*(targets[i]-self.zero[k, j])*TICK_DEG
                          for j, i in enumerate(ids)] for k, ids in enumerate(init.LEGS.values())])

    def joint_centers(self, leg, q):
        """机身系J1/J2/J3/J4/轮心，用于两前腿连杆包络检查。

        与FK共用实测MDH尺寸；J3到J4含10 mm横向偏置，不能用直线总长替代。
        这里只给出轴心骨架，不是实测外壳网格。
        """
        gamma, q2, bend = np.deg2rad([self.phi[leg]-q[0],q[1],q[1]+q[2]])
        radial=np.array([np.cos(gamma),np.sin(gamma),0.])
        tangent=np.array([-np.sin(gamma),np.cos(gamma),0.])
        j2=self.hips[leg]+self.a1*radial
        j3=j2-self.a2*np.sin(q2)*radial+[0.,0.,-self.a2*np.cos(q2)]
        axis=-np.sin(bend)*radial+np.array([0.,0.,-np.cos(bend)])
        j4=j3-self.b*tangent+self.forearm*axis
        return np.array([self.hips[leg],j2,j3,j4,self.fk(leg,q)])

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
        # 先按目标XYZ解J1～J3，保留previous[3]中的J4。
        # 顶部方案随后单独求J4；此函数没有强求完整六维末端位姿。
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
    tick_offsets: dict = None

    def sample(self, elapsed):
        u = float(np.clip(elapsed/self.duration, 0, 1))
        values={i: int(round(float(self.curves[k](u)))) for k, i in enumerate(IDS)}
        if self.tick_offsets:
            for i,offset in self.tick_offsets.items():
                values[i]+=offset
        return values


def rear_push_samples(held, signs, distance, radius):
    """只让两对闭合后轮差动滚动，所有腿关节和前爪保持各自的原目标。"""
    samples = []
    for t in smooth_fraction(np.linspace(0., 1., 81)):
        value = dict(held)
        for leg in ('L3', 'L4'):
            left, right = init.WHEEL_PAIRS[leg]
            ticks = signs[leg]*math.degrees(t*distance/radius)/TICK_DEG
            value[left] += ticks
            value[right] -= ticks
        samples.append(value)
    return samples


def next_push(template, held, limits, number):
    """平移已预检的单段单调曲线，始终接续上段目标，不回零或累加回读误差。"""
    wheels=set(init.WHEEL_PAIRS['L3']+init.WHEEL_PAIRS['L4'])
    if template.kind!='rear_push' or set(template.active)!=wheels:
        raise ValueError('后轮推车模板必须只驱动两对后轮')
    start=template.sample(0.)
    offsets={i:held[i]-start[i] for i in wheels}
    if any(held[i]!=start[i] or template.goal[i]!=start[i] for i in IDS if i not in wheels):
        raise ValueError('支撑姿态目标已变化，禁止续推')
    goal=dict(held)
    for leg in ('L3','L4'):
        left,right=init.WHEEL_PAIRS[leg]
        if offsets[left]+offsets[right]!=0:
            raise ValueError(f'{leg}闭合相位已变化，禁止续推')
        for i in (left,right):
            goal[i]=template.goal[i]+offsets[i]
            lo,hi=init.initialization_bounds(i,limits[i])
            if not (lo<=held[i]<=hi and lo<=goal[i]<=hi):
                raise ValueError(f'ID{i}下一段超出设备位置范围，禁止续推')
    return replace(template, name=f'第{number}段 · {template.name}',goal=goal,tick_offsets=offsets)


def can_hold_endpoint_precision(stage, pending, endpoint):
    """Only a stopped, bounded model-position residual may wait without fault cleanup."""
    error = endpoint.get('error_mm')
    return (stage.kind in ('rod_top_lift','rod_top_traverse','rod_capture','rod_close')
            and not pending and endpoint.get('capture_ok', False)
            and isinstance(error, (float, int)) and math.isfinite(error)
            and endpoint.get('tolerance_mm', math.inf) < error <= endpoint['tolerance_mm']+ROD_PRECISION_HOLD_MARGIN_MM)


def handle_axis_z(c):
    """真实杆轴的机身Z参考：杆离地高度减准备后实测原点离地高度。"""
    return c['handle_axis_height_mm']-c['rod_body_origin_height_after_prepare_mm']


def rod_command_axis_z(c):
    """指令代理杆轴Z；实验补偿不等于真实杆改变高度。"""
    return handle_axis_z(c)+c['rod_z_compensation_mm']


def rod_centers_body(c):
    """返回实物参考杆中心、加了实验补偿的指令代理杆中心（机身XYZ，mm）。"""
    physical=np.array([c['near_handle_x_mm'],c['center_y_mm'],handle_axis_z(c)])
    command=physical.copy()
    command[2]=rod_command_axis_z(c)
    return physical,command


def check_rod_reach(model, leg, point, c):
    """先用连杆几何排除距离超限；通过仍不等于设备限位内有整段逆解。"""
    relative=np.asarray(point)-model.hips[leg]
    radial=math.sqrt(max(0.,float(relative[0]**2+relative[1]**2-model.b**2)))
    required=math.hypot(radial-model.a1,relative[2])
    reach=model.a2+model.length
    if required > reach+1e-6:
        raise ValueError(f'L{leg+1}目标超出实测连杆几何范围：需要{required:.2f} mm，'
                         f'两段最大伸展{reach:.2f} mm；请调整实物摆位，不能放宽误差接入')


def l2_opening_deltas(c):
    """两半爪相对闭合状态的张开角（度），每侧0～60°。"""
    values={10:c.get('l2_open_id10_delta_deg'),11:c.get('l2_open_id11_delta_deg')}
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0 <= v <= 60 for v in values.values()):
        raise ValueError('L2两半爪各自张开量须为0～60°')
    return values


def opening_target_direction(model, leg, q, c):
    """从朝下方向，在实际轮爪平面内向机身+X侧偏转指定角度。

    J4仍固定初始化；爪平面可能与机身XZ平面有夹角，因此不能同时强求
    全局Y分量为0。配置偏角是轮爪平面内的转角，+X分量为正；不转J4。
    仅在杆上方转开口、下降和合爪阶段调用，绕行期间不追踪方向。
    """
    normal = model.fk_pose(leg,q)[:3,2]
    down = np.array([0.,0.,-1.])
    down -= normal*float(normal@down)
    length = np.linalg.norm(down)
    if length < 1e-6:
        raise ValueError('当前轮爪平面无法定义朝下基准')
    down /= length
    forward = np.cross(normal,down)
    if forward[0] < 0:
        forward = -forward
    tilt = math.radians(c['rod_opening_forward_tilt_deg'])
    if abs(forward[0]) < 1e-6 and abs(tilt) > 1e-8:
        raise ValueError('当前轮爪平面无法向机身+X侧偏转')
    return math.cos(tilt)*down+math.sin(tilt)*forward


def claw_direction_angle(model, leg, q, previous_deg, direction, tolerance_deg):
    """将机身系目标方向投影到轮爪平面，返回半爪差动角（不是J4角）。

    TCP的XY是爪平面；方向须在给定角度容差内。减去安装零位，再选最近
    的整圈等效角，防止跨过±180°时突然绕一整圈。
    """
    local = model.fk_pose(leg,q)[:3,:3].T @ direction
    if abs(local[2]) > math.sin(math.radians(tolerance_deg))+1e-6:
        raise ValueError('杆方向不在当前轮爪平面内，需调整J4或途经点')
    angle = math.degrees(math.atan2(local[1],local[0]))-model.claw_opening_zero_deg[leg]
    return angle+360*round((previous_deg-angle)/360)


def claw_direction_targets(model, leg, q, values, initial, previous_deg, c):
    """保持开度，仅补偿配置要求的开口方向；两侧增量之和为开度，差为整体转角。"""
    left,right = tuple(init.WHEEL_PAIRS.values())[leg]
    opening = ((values[left]-initial[left])+(values[right]-initial[right]))/2
    angle = claw_direction_angle(model,leg,q,previous_deg,opening_target_direction(model,leg,q,c),
                                 c['rod_top_direction_tolerance_deg'])
    return {left:initial[left]+opening+angle/TICK_DEG,
            right:initial[right]+opening-angle/TICK_DEG},angle


def top_rod_clearance(point, c, radius):
    """轮爪球包络与杆的间距余量（mm），同时检查实物参考杆和补偿代理杆。

    正值表示距离大于“轮半径+管半径+5 mm”。只用于尚未套杆的阶段；
    下降套杆时杆本来就要进入轮爪包络，改用capture_geometry检查。
    不包含臂杆、舵机外壳、篮筐或变形，所以不是全机器人碰撞证明。
    """
    distances = []
    for center in rod_centers_body(c):
        nearest = center.copy()
        nearest[1] = np.clip(point[1],center[1]-c['width_mm']/2,center[1]+c['width_mm']/2)
        distances.append(np.linalg.norm(point-nearest)-radius-c['handle_diameter_mm']/2-5.)
    return float(min(distances))


def capture_geometry(model, leg, q, c, radius):
    """有限杆与轮爪平面的交点须在轮心下方及轮爪包络内；不代表实际接触。"""
    pose=model.fk_pose(leg,q)
    point,rotation=pose[:3,3],pose[:3,:3]
    physical,center=rod_centers_body(c)
    normal_y=float(rotation[1,2])
    height=float(point[2]-center[2])
    if abs(normal_y) < 1e-6:
        return dict(ok=False,height_above_handle_mm=height,handle_tcp_mm=None)
    along=-float(rotation[:,2] @ (center-point))/normal_y
    local=rotation.T @ (center+np.array([0.,along,0.])-point)
    # 斜穿时管截面是椭圆，用最大半径保守检查，不能只用原管半径。
    tube=c['handle_diameter_mm']/2/abs(normal_y)
    ok=(height >= tube and abs(along)+c['handle_diameter_mm']/2 <= c['handle_usable_length_mm']/2
        and np.linalg.norm(local[:2])+tube < radius)
    return dict(ok=bool(ok),height_above_handle_mm=height,handle_tcp_mm=local.tolist(),
                assumed_z_compensation_mm=float(np.linalg.norm(center-physical)),
                physical_rod_center_body_mm=physical.tolist(),command_rod_center_body_mm=center.tolist())


def rod_lift_joint_pose(start, end, progress, j1_finish_fraction=1.):
    """Concurrent smooth joint motion; J1 may settle before the other joints."""
    u = np.full(4, np.clip(progress, 0., 1.))
    u[0] = np.clip(progress/j1_finish_fraction, 0., 1.)
    blend = 35*u**4-84*u**5+70*u**6-20*u**7
    return np.asarray(start)+(np.asarray(end)-np.asarray(start))*blend


def l2_claw_turn_offsets(initial, reference=None):
    """把 L2 标定圈上的姿态平移到本次闭合正位所在圈，返回两轴各自的整圈 tick 偏移。"""
    pair = init.WHEEL_PAIRS['L2']
    calibrated, _ = init.initialization_targets()
    if reference is None:
        reference = calibrated
    offsets = {}
    for i in pair:
        shift = initial[i] - reference[i]
        offsets[i] = round(shift / 4096) * 4096
        residual = shift - offsets[i]
        # wheel_stages 将左侧对正，右侧可能保留闭合附近的负相位误差。
        if residual and (i != pair[1] or not -init.PHASE_TOLERANCE <= residual < 0
                         or any(reference[j] != calibrated[j] for j in pair)):
            raise ValueError(f'ID{i}初始化闭合基准与实测记录相差整圈外 {residual:+d} tick，请核对标定')
    return offsets


def measured_opening_targets(c, initial, rows):
    """实测姿态映射到本次初始化整圈分支；不改变物理方向或开合相位。"""
    targets = {i:c['rod_opening_measured_ticks'][str(i)] for i in (10,11)}
    reference = c.get('rod_opening_reference_closed_ticks')
    if reference is not None:
        offsets = l2_claw_turn_offsets(initial, {i: reference[str(i)] for i in targets})
    for i in targets:
        if rows[i].get('offset') != c['rod_opening_measured_offsets'][str(i)]:
            raise ValueError(f'ID{i} Homing Offset与实测张开记录不一致，拒绝套用编码器目标')
        if reference is not None:
            targets[i] += offsets[i]
        low,high = init.initialization_bounds(i,rows[i])
        if not low <= targets[i] <= high:
            raise ValueError(f'ID{i}实测张开目标超出设备坐标限位')
    opening = (targets[10]+targets[11]-initial[10]-initial[11])*TICK_DEG
    if not 0 < opening <= 120:
        raise ValueError(f'实测张开目标相对本次初始化的开合相位为{opening:.2f}°，须在0～120°内')
    return targets


def bounded_profiles(requested, rows):
    """限制设备Profile Velocity，不写Velocity Limit，也不使用0（无速度限制）。"""
    result = {}
    for i,value in requested.items():
        limit = rows[i]['velocity_limit']
        if not isinstance(limit,(int,float)) or not math.isfinite(limit) or limit < 1:
            raise ValueError(f'ID{i}设备Velocity Limit={limit}无可用非零速度')
        result[i] = min(max(1,math.ceil(value)),int(limit))
    return result


def stage_profiles(base, rotate, kind, leg, config, rows):
    source = rotate if kind == 'rod_rotate' and leg == 1 else base
    if kind == 'rear_roll' and 'rear_roll_speedup' in config:
        source = dict(base)
        for leg_name in ('L3', 'L4'):
            for i in init.WHEEL_PAIRS[leg_name]:
                source[i] *= config['rear_roll_speedup']
    extra = pre_l1_stage_speed_scale(config) * config.get('push_speedup', 1.)
    if 'trial_speed' in config:
        # 独立试验按每台设备实读上限限制 RAM 档位，静态设备限位不变。
        source = base
        extra = config['trial_speed']
    return bounded_profiles({i:value*extra for i,value in source.items()},rows)


def pre_l1_stage_speed_scale(config):
    """只加速初始化后的准备及L2阶段，L1抬起及之后恢复原速度。"""
    return 1. if config.get('_l1_grasp_stage',False) else config.get('pre_l1_speed_scale',1.)


def right_grasp_config(c, initial, held):
    """L1沿用L2动作参数，半爪目标随后按镜像方向和本腿零位换算。"""
    result = dict(c)
    for key in ('_capture_start_q','_capture_end_q','_capture_nominal_q'):
        result.pop(key,None)
    result.update(_l1_grasp_stage=True,_l2_contact_hold=not (c.get('staged_support') or c.get('upright_grasp')),rod_opening_mode='model',rod_capture_mode='j3_dominant',
                  _capture_j3_compensation_applied_deg=0.,
                  rod_top_rotate_speed_scale=c['rod_top_rotate_speed_scale'],rod_opening_forward_tilt_deg=c['rod_opening_forward_tilt_deg'])
    # 额外50 mm只加在L1抬腿/绕行高点，接杆终点沿用原Z补偿。
    left,right = init.WHEEL_PAIRS['L1']
    result['_top_initial_wheel_ticks'] = [initial[left],initial[right]]
    result['_held_l2_targets'] = {str(i):held[i] for i in (*init.LEGS['L2'],*init.WHEEL_PAIRS['L2'])}
    return result


def upright_l2_targets(model, grip_y, wrist):
    """沿用原45°抓点的J1方位，第一段下摆仍止于48°。"""
    radial=model.a1+model.length*math.sin(math.radians(45.))
    ratio=(grip_y-model.hips[1,1])/math.hypot(radial,model.b)
    if abs(ratio)>1.:
        raise ValueError('直立搭杆时L2横向抓点不可达')
    heading=math.asin(ratio)+math.atan2(model.b,radial)
    yaw=model.phi[1]-math.degrees(heading)
    return np.array([yaw,-182.,22.,wrist]), np.array([yaw,-180.,48.,wrist])


def l2_preclose_target(start, degrees):
    """从上一段量化机械角出发，只有L2 J3沿下摆正方向增加。"""
    target = start.copy()
    target[2] += round(degrees/TICK_DEG)*TICK_DEG
    return target


def compensated_capture_target(entry, final, extra):
    """只给J3追加沿原下摆方向的补偿，不修改原数组或J1/J2/J4。"""
    target = np.array(final,dtype=float,copy=True)
    swing = final[2]-entry[2]
    if extra and abs(swing) < 1e-8:
        raise ValueError('J3没有原下摆方向，不能追加补偿')
    target[2] += math.copysign(extra,swing)
    return target


def j3_capture_candidates(model, leg, end, previous, lower, upper, c, radius):
    """以套杆终点反推预抓姿态；J1固定，J2最多配合指定角，J3主导。"""
    options = []
    limit = c['rod_capture_j2_max_deg']
    for branch, final in model.ik_candidates(leg,end,previous,lower,upper):
        for d2 in np.unique(np.r_[0.,np.linspace(-limit,limit,11)]):
            for d3 in np.r_[np.arange(-60.,-4.,2.),np.arange(6.,61.,2.)]:
                if abs(d3) < 2*abs(d2):
                    continue
                start = final+np.array([0.,d2,d3,0.])
                if np.any(start < lower) or np.any(start > upper):
                    continue
                point = model.fk(leg,start)
                if point[2] < end[2]+5 or top_rod_clearance(point,c,radius) < 1.:
                    continue
                # 对线性关节段求高度导数；拒绝先下冲再抬回的候选。
                angles = start+np.linspace(0.,1.,81)[:,None]*(final-start)
                dz = (model.a2*np.sin(np.deg2rad(angles[:,1]))*(-d2)
                      +model.length*np.sin(np.deg2rad(angles[:,1]+angles[:,2]))*(-d2-d3))
                if np.max(dz) > 1e-6:
                    continue
                options.append((abs(d2),abs(d3),branch,start,final,point))
    options.sort(key=lambda item: item[:2])
    return options


def segment_distances(a, b, c, d):
    """批量线段最短距离：四组端点投影，再加入落在两线段内的公垂线。"""
    u,v,w=b-a,d-c,a-c
    uu,vv,uv=np.sum(u*u,axis=-1),np.sum(v*v,axis=-1),np.sum(u*v,axis=-1)
    def point_segment(p,x,y):
        delta=y-x
        length2=np.sum(delta*delta,axis=-1)
        t=np.clip(np.sum((p-x)*delta,axis=-1)/np.maximum(length2,1e-15),0.,1.)
        return np.linalg.norm(p-x-t[...,None]*delta,axis=-1)
    distances=np.minimum.reduce([point_segment(a,c,d),point_segment(b,c,d),
                                 point_segment(c,a,b),point_segment(d,a,b)])
    uw,vw=np.sum(u*w,axis=-1),np.sum(v*w,axis=-1)
    denom=uu*vv-uv*uv
    s=(uv*vw-vv*uw)/np.maximum(denom,1e-15)
    t=(uu*vw-uv*uw)/np.maximum(denom,1e-15)
    interior=(denom>1e-12)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
    return np.minimum(distances,np.where(interior,np.linalg.norm(w+s[...,None]*u-t[...,None]*v,axis=-1),np.inf))


def front_leg_clearance(model, q, wheel_radius):
    """L1/L2轮爪球与连杆胶囊的最小表面间距，单位mm。

    连杆暂用25 mm半径包络（含关节），并非已测外壳尺寸；只检查两前腿，
    不覆盖车架/机身，也不能感知持杆滑移。预检留5 mm模型间隙。
    """
    return leg_pair_clearance(model,q,0,1,wheel_radius)


def wheel_cylinder_gap(pose_a, pose_b, radius, half_width):
    """圆柱在两根轮轴及轮心连线上的投影间隔，取最大值作为净距下界，单位 mm。"""
    delta = pose_b[:3,3] - pose_a[:3,3]
    a, b = pose_a[:3,2], pose_b[:3,2]
    directions = np.array([a, b, delta / max(np.linalg.norm(delta), 1e-12)])
    cosines = np.clip(abs(directions @ np.column_stack((a,b))), 0., 1.)
    extents = half_width*cosines + radius*np.sqrt(1.-cosines**2)
    return float(np.max(abs(directions @ delta)-extents.sum(axis=1)))


def leg_pair_clearance(model, q, first, second, wheel_radius, *, front_cylinders=False):
    """复用同一连杆/轮爪包络，检查向后收臂时L1与后腿的间距。"""
    left,right=model.joint_centers(first,q[first]),model.joint_centers(second,q[second])
    # 每腿4个连杆胶囊，另加轮心处退化线段作为轮爪球。
    a,b=np.vstack((left[:-1],left[-1])),np.vstack((left[1:],left[-1]))
    c,d=np.vstack((right[:-1],right[-1])),np.vstack((right[1:],right[-1]))
    # 手写前腿动作中，两前轮爪用已确认的轴向半宽。轮爪对连杆仍用外接球。
    cylinders = front_cylinders and {first,second} == {0,1}
    half_width = 24.
    radii=np.array([25.,25.,25.,25.,math.hypot(wheel_radius,half_width) if cylinders else wheel_radius])
    distance=segment_distances(a[:,None,:],b[:,None,:],c[None,:,:],d[None,:,:])
    gaps = distance-radii[:,None]-radii[None,:]
    if cylinders:
        gaps[-1,-1] = wheel_cylinder_gap(model.fk_pose(first,q[first]), model.fk_pose(second,q[second]),
                                        wheel_radius,half_width)
    return float(np.min(gaps))


def smooth_fraction(value):
    u=np.clip(np.asarray(value,dtype=float),0.,1.)
    return 35*u**4-84*u**5+70*u**6-20*u**7


def l1_body_displacement(config, fraction):
    """返回L1阶段的机身平移XYZ；后腿提前准备后该阶段保持零位移。"""
    shift=np.asarray(config['_l1_body_shift_mm'])
    t=np.asarray(fraction,dtype=float)
    value=smooth_fraction(t)[...,None]*shift
    value[...,2]=smooth_fraction(2*t-1)*shift[2]
    return value


def l1_config_at(config, fraction):
    """以最终机身系参数反推抬腿途中的杆/地面，避免升高后重复Z补偿。"""
    remaining=np.asarray(config['_l1_body_shift_mm'])-l1_body_displacement(config,fraction)
    return dict(config,near_handle_x_mm=config['near_handle_x_mm']+remaining[0],
                center_y_mm=config['center_y_mm']+remaining[1],ground_z_mm=config['ground_z_mm']+remaining[2],
                rod_body_origin_height_after_prepare_mm=config['rod_body_origin_height_after_prepare_mm']-remaining[2])


def rear_ready_pose(model, leg, start, initial):
    """后腿J1朝机身±Y，J2/J3/J4取本次公共初始化目标。"""
    yaw=-90. if leg==2 else 90.
    j1=(model.phi[leg]-yaw+180.)%360.-180.
    j1+=360.*round((start[0]-j1)/360.)
    pose=model.angles(initial)[leg].copy()
    pose[0]=j1
    return pose


def l1_lift_metrics(model, pose, fraction, config, origin):
    """统一计算前伸和估算离地高度；前伸包含机身同时前移的贡献。

    高度不是传感器触发：模型轮心Z + 当前原点离地 - 实验Z补偿。
    50 mm额外高点补偿已包含在轨迹终点，不能在这里再加一次。
    """
    point=model.fk(0,pose)
    frame=l1_config_at(config,fraction)
    forward=point[0]+l1_body_displacement(config,fraction)[0]-origin[0]
    height=point[2]+frame['rod_body_origin_height_after_prepare_mm']-config['rod_z_compensation_mm']
    return point,frame,float(forward),float(height)


def compact_lift_candidates(model, start, high, branch, lower, upper, config, current, support_paths, radius):
    """先内收上抬，再用折肘路线接近高点；整段结束后直接张爪。

    折肘保持内收角，抬高时J1转到配置角，越杆时允许短暂避让，再直接镜像L2。
    候选先比较低位外绕幅度，再比较所有
    L1关节轴心/轮心距机身原点的水平距离峰值，优先避免手臂大幅向前展开。
    这不是质量加权的力矩/质心计算，也不代表全局最优或实物不会倾倒。
    候选中的机械角是折肘途经姿态，不是绕过限位的编码器指令。每次均按
    本次设备限位、移动的机身/杆、L2包络检查；最终量化轨迹由append复查。
    """
    gathered=config.get('_l1_gather_completed',False)
    origin=np.asarray(config['_l1_gather_start_mm']) if gathered else model.fk(0,start)
    gather=origin+np.array([-config['l1_lift_retract_mm'],config['l1_lift_inward_mm'],
                           config['l1_lift_gather_height_mm']])
    first=(np.array([start]) if gathered else
           model.ik_path(0,origin+smooth_fraction(np.linspace(0.,1.,101))[:,None]*(gather-origin),start,lower,upper))
    ends=dict(model.ik_candidates(0,high,start,lower,upper))
    if branch not in ends:
        return
    # 原逆解提供张爪高度和J2/J3。镜像以持杆阶段L2的机械角为准，
    # 用新姿态重算轮心，避免仍以旧抓点的XY检查到位。
    end=ends[branch].copy()
    end[0]=-support_paths[1][-1,0]
    high=model.fk(0,end)
    base=model.angles(current)
    def make_path(waypoints, outer):
        result=[first]
        blend=smooth_fraction(np.linspace(0.,1.,101 if gathered else 81))[1:,None]
        for segment,(a,b) in enumerate(zip(waypoints,waypoints[1:])):
            poses=a+blend*(b-a)
            if segment==3 or (outer and segment==2):
                # 靠杆时先让J2/J3抬过杆端，J1沿同一方向平滑跟进，避免扫过杆。
                poses[:,0]=a[0]+blend[:,0]**4*(b[0]-a[0])
            result.append(poses)
        return np.vstack(result)  # 501点，与支撑腿进度一一对应；不增加人工阶段。
    def inspect(path, indices):
        peak,early_forward,outward=0.,0.,0.
        for n in indices:
            pose=path[n]
            if np.any(pose<lower) or np.any(pose>upper):
                return None
            point,frame,forward,height=l1_lift_metrics(model,pose,n/500.,config,origin)
            # 为编码器量化留1 mm前伸余量；append仍按配置上限复查。
            if height<config['l1_vertical_until_height_mm']+1.:
                if forward>config['l1_lift_max_forward_mm']-1.:
                    return None
                early_forward=max(early_forward,forward)
                outward=max(outward,origin[1]-point[1])
            if point[2]>high[2]+.5 or point[2]-radius<frame['ground_z_mm']-.5:
                return None
            full=base.copy()
            full[0]=pose
            for k in (1,2,3):
                full[k]=support_paths[k][n]
            if (min(leg_pair_clearance(model,full,0,k,radius) for k in (1,2,3))<7
                    or top_rod_clearance(point,frame,radius)<2):
                return None
            peak=max(peak,float(np.max(np.linalg.norm(model.joint_centers(0,pose)[:,:2],axis=1))))
        return peak,early_forward,outward
    candidates=[]
    yaw=config.get('l1_fold_j1_deg',-30.)
    # 先检查原高位保持路线。−30°越杆时额外尝试伸肘，按外绕角从小到大检查。
    crossings=[(yaw,-163.,22.)]
    if yaw==-30.:
        crossings.extend([(-22.,-150.,5.),(-21.5,-147.,0.),(-21.,-144.,-5.),(-20.5,-143.,-7.)])
    # 已完成试抬和内收时，允许在折肘状态先向右转，再抬肩。
    # 回转推迟到伸肘越杆时，避免低位前伸。仅用于默认角，原路线优先。
    profiles=[(False,83.),(False,88.)]
    if gathered and yaw==-30. and config.get('upright_grasp'):
        profiles.append((True,88.))
    for cross in crossings:
        for outer,fold in profiles:
            for shoulder in ((-188.,-186.,-180.) if config.get('upright_grasp') else (-166.,-180.,-190.)):
                approach=(-164.,4.) if config.get('upright_grasp') else (-135.,-40.)
                tuck=(25.,-55.) if outer else (first[-1,0],-106.)
                waypoints=np.array([first[-1],[*tuck,fold,start[3]],
                                    [25. if outer else yaw,shoulder,fold,start[3]],[*cross,start[3]],
                                    [end[0],*approach,start[3]],end])
                if np.any(waypoints<lower) or np.any(waypoints>upper):
                    continue
                path=make_path(waypoints,outer)
                metrics=inspect(path,range(0,501,10))
                if metrics is not None:
                    candidates.append((outer,cross[0]-yaw,metrics[2],metrics[0],path,waypoints))
    candidates.sort(key=lambda item:item[:4])
    for outer,_,_,_,path,waypoints in candidates:
        metrics=inspect(path,range(501))
        if metrics is None:
            continue
        peak,forward,outward=metrics
        yield path,end,high,dict(_l1_gather_start_mm=origin.tolist(),
                                _l1_gather_target_mm=gather.tolist(),_l1_gather_fraction=0. if gathered else .2,
                                _l1_outer_lift=outer,
                                _l1_fold_waypoints_deg=waypoints.tolist(),
                                _l1_lift_height_ceiling_mm=float(high[2]+1.),
                                _l1_lift_peak_horizontal_mm=peak,
                                _l1_early_forward_max_mm=forward,
                                _l1_early_outward_mm=outward)


def recorded_front_targets(c, initial, rows):
    """前腿全部轴复现最后一次实测值，仅将超限值限制到当次有效边界。"""
    filename=c.get('final_front_pose_file')
    if not filename or not c.get('l1_grasp_enabled',False):
        return None
    path=(ROOT/filename).resolve()
    if not path.is_relative_to((ROOT/'matlab_sim/data').resolve()):
        raise ValueError('最终姿态文件须位于matlab_sim/data')
    record=json.loads(path.read_text(encoding='utf-8-sig'))
    if record.get('schema_version')!=1 or record.get('source')!='hardware_read_only':
        raise ValueError('最终姿态必须来自实际硬件只读采集')
    targets={}
    for name in ('L1','L2'):
        joints=init.LEGS[name]
        for i in (*joints,*init.WHEEL_PAIRS[name]):
            saved=record['servos'].get(str(i),{})
            if saved.get('leg')!=name or type(saved.get('position_tick')) is not int:
                raise ValueError(f'最终姿态缺少{name}/ID{i}有效实测位置')
            if any(saved.get(key)!=rows[i][key] for key in ('model','drive','offset')):
                raise ValueError(f'ID{i}型号/方向/Offset与最终姿态采集时不一致')
            lo,hi=init.initialization_bounds(i,rows[i])
            if CART_OPERATING_MODES[i]==3:
                lo,hi=rows[i]['min'],rows[i]['max']
            # 保留模式4连续轴的有效多圈边界；不把原始读数取模为单圈。
            targets[i]=min(hi,max(lo,saved['position_tick']))
    return targets


def rear_heading(model, leg, pose):
    """轮平面与水平面的交线，有向角相对机身+X。包括J1、屈膝和J4。"""
    axis = model.fk_pose(leg, pose)[:3, 2]
    if np.linalg.norm(axis[:2]) < 1.e-6:
        raise ValueError('后轮轴接近竖直，无法确定滚动方向')
    return math.degrees(math.atan2(-axis[0], axis[1]))


def rear_alignment(model, leg, pose):
    """解轮轴X分量为零的最近J4角。反向对齐时同步反转滚动符号。"""
    x0, x90 = (model.fk_pose(leg, [*pose[:3], a])[0, 2] for a in (0., 90.))
    angle = math.degrees(math.atan2(-x0, x90))
    angle += 180.*round((pose[3]-angle)/180.)
    heading = rear_heading(model, leg, [*pose[:3], angle])
    return angle, (1 if abs(heading) < 90 else -1)


def timed_curves(stage, profiles, *, accel=54., speed_cap=math.inf):
    """保留相同几何节点和单调性。按各轴速度需求重分配时间，再解析检查三次曲线极值。"""
    u = stage.curves[0].x
    deg = TICK_DEG
    # 约 140 ms 的读周期预算，给 38 tick 超前量保留余量。运行时仍逐轮检查。
    vmax = np.array([min(profiles[j] * VELOCITY_UNIT, 36 * deg / 0.14, speed_cap) for j in IDS])
    slopes = np.array([curve(u, 1) for curve in stage.curves])
    density = np.max(abs(slopes) * deg / vmax[:, None], axis=0)
    best = (math.inf, None, None)
    for blend in (0.0, 0.5, 0.8, 0.94):
        rel = 1 - blend + blend * gaussian_filter1d(density, max(2.0, len(u) * 0.012)) / max(density.mean(), 1e-8)
        t = np.r_[0.0, np.cumsum(np.diff(u) * (rel[1:] + rel[:-1]) / 2)]
        rel /= t[-1]
        t /= t[-1]
        curves = []
        duration = 0.5
        for j, curve in enumerate(stage.curves):
            # 斜率限制为两侧割线的 3 倍，避免重定时过冲。
            values = curve(u)
            sec = abs(np.diff(values) / np.diff(t))
            cap = 3 * np.r_[0, np.minimum(sec[1:], sec[:-1]), 0]
            s = CubicHermiteSpline(t, values, np.clip(slopes[j] / rel, -cap, cap))
            curves.append(s)
            duration = max(
                duration, derivative_max(s, 1) * deg / vmax[j], math.sqrt(derivative_max(s, 2) * deg / accel)
            )
        if duration < best[0]:
            best = duration, curves, t
    duration, stage.curves, t = best
    stage.geometry_config["_time_knots"] = t.tolist()
    stage.duration = duration * 1.05


def interpolate_cart_stage(name, kind, leg, current, samples, rows, config, speed_scale,
                           *, minimum=1., gate='', tcp=None):
    """把全轴采样点变为限速轨迹。调用方还需核对设备限位和各任务的几何约束。"""
    c = config
    # 上段终点已经量化。将起点1～2 tick的差分平滑衰减到0，而不是只改
    # 第一个采样点；单点硬改会制造很大的局部加速度，导致整段被迫变慢。
    u = np.linspace(0., 1., len(samples))
    correction = {i:current[i]-samples[0][i] for i in IDS}
    for at,sample in zip(u,samples):
        fade = 1-(35*at**4-84*at**5+70*at**6-20*at**7)
        for i in IDS:
            sample[i] += correction[i]*fade
    values = np.array([[sample[i] for i in IDS] for sample in samples], dtype=float)
    if kind == 'rod_close' and c.get('push_speedup', 1.) > 1.:
        # 总开度为奇数 tick 时两侧终点落在半刻度。先按原目标舍入，再平滑分配
        # 至多半刻度的尾差，避免样条末端浮点误差把同一目标舍入到相邻刻度。
        values += smooth_fraction(u)[:,None] * (np.rint(values[-1])-values[-1])
    curves, duration = [], max(1., minimum)
    for j, i in enumerate(IDS):
        slopes = PchipInterpolator(u, values[:, j]).derivative()(u)
        slopes[0] = slopes[-1] = 0.
        spline = CubicHermiteSpline(u, values[:, j], slopes)
        curves.append(spline)
        speed = (HALF_SPEED if kind in ('open','rear_open','close','rod_close','rod_rotate','encoder_move') else REAR_SPEED) if i in init.WHEEL_IDS else JOINT_SPEED
        duration = max(duration, derivative_max(spline, 1)*TICK_DEG/speed,
                       math.sqrt(derivative_max(spline, 2)*TICK_DEG/(JOINT_ACCEL*.5)))
    stage_scale = min(speed_scale,c['rod_capture_speed_scale']) if kind == 'rod_capture' else speed_scale
    # 仅杆上方转开口/张爪缩短到原时长的1/5，其他阶段不乘该倍率。
    if kind == 'rod_rotate':
        stage_scale *= c['rod_top_rotate_speed_scale']
    stage_scale *= pre_l1_stage_speed_scale(c)
    if kind in ('support_transfer','trial_lift','gather','pitch_trim','rear_push','rear_align','upright_hold'):
        stage_scale = min(stage_scale, 1.)
    if kind == 'rear_push':
        stage_scale *= PUSH_SPEED_SCALE
    duration *= 1.05/stage_scale
    active = tuple(i for j, i in enumerate(IDS) if np.ptp(values[:, j]) > 1e-8)
    requested_duration = duration
    planned_profiles = None
    if '_base_profiles' in c:
        planned_profiles = stage_profiles(c['_base_profiles'],c['_rotate_profiles'],kind,leg,c,rows)
    for j,i in enumerate(IDS):
        if i not in active:
            continue
        profile = planned_profiles[i] if planned_profiles is not None else rows[i].get('velocity_limit')
        if profile is not None:
            if profile < 1:
                raise ValueError(f'ID{i}设备无可用非零速度')
            duration = max(duration,1.05*derivative_max(curves[j],1)*TICK_DEG/(profile*VELOCITY_UNIT))
    stage_config = dict(c,_speed_duration_requested_s=requested_duration,
                        _speed_duration_actual_s=duration,
                        _speed_retained_fraction=requested_duration/duration)
    if duration > requested_duration*1.01:
        name += f'（按设备上限降至请求速度的{requested_duration/duration:.0%}）'
    goal = {i: int(round(samples[-1][i])) for i in IDS}
    stage = Stage(name, kind, leg, curves, duration, goal, active, gate, tcp, stage_config)
    boost = c.get('push_speedup', 1.)
    if boost > 1. and planned_profiles is not None:
        # 每段先按真实档位和速度、加速度上限分配时间，再逐节点复核几何。
        # 机身、转腕、下摆等原有时间预算也按请求倍率缩短，不改变初始化。
        scale = speed_scale * boost
        timed_curves(stage, planned_profiles, accel=min(54., JOINT_ACCEL*scale**2/2),
                     speed_cap=JOINT_SPEED*scale)
        # 原动作时长不含回读停稳。现场每轮约 0.11s，单段至少三轮；
        # 为跟随和停稳预留时间，仍服从上面求出的速度、加速度最短时长。
        budget = requested_duration / boost
        if kind != 'encoder_move':
            reserve = min(.15*budget, .36 + .08*budget, 1.) * (boost-1.)
            budget -= reserve
        stage.duration = max(stage.duration, budget)
        stage_config.update(_speed_duration_requested_s=budget,
                            _speed_duration_actual_s=stage.duration,
                            _speed_retained_fraction=budget/stage.duration,
                            _planned_profiles=planned_profiles)
        for at, expected in ((0., current), (stage.duration, goal)):
            actual = stage.sample(at)
            mismatch = {i:(actual[i],expected[i]) for i in IDS if actual[i] != expected[i]}
            if mismatch:
                raise ValueError(f'{name} 提速后起止目标不连续，实际与预期 tick {mismatch}')
    return stage


def check_cart_limits(name, check, rows, upright):
    for i in IDS:
        if upright and i in (1, 7):
            # 前腿 J2 直接使用设备回读的上下限，跟随误差仅在运行中检查。
            lo, hi = rows[i]['min'], rows[i]['max']
        else:
            lo, hi = init.initialization_bounds(i, rows[i])
        if not lo <= check[i] <= hi:
            raise ValueError(f'{name} ID{i}目标超出设备坐标限位，'
                             f'检查点 {check[i]} tick（{check[i]*TICK_DEG:.2f}°），'
                             f'允许 {lo}～{hi} tick（{lo*TICK_DEG:.2f}°～{hi*TICK_DEG:.2f}°）')


def build_plan(c, initial, rows, model, *, speed_scale=None, upright_targets=None,
               after_shift_steps=None):
    """用实机回读限位预检。传入 after_shift_steps 列表时，右后平移后只接该表，空表即保持。"""
    # 这里只生成计划，不发运动指令。initial是此次初始化完成后的tick，
    # rows包含此次设备限位；返回Stage列表，执行由Controller.run负责。
    shift_only = after_shift_steps is not None
    log_ground_only = shift_only and c.get('encoder_ground_log_only') is True
    if shift_only:
        validate_ranges(c, BODY_RANGES)
    else:
        validate_config(c)
    staged = c.get('staged_support', False)
    upright = c.get('upright_grasp', False)
    drop = c.get('l2_preclose_j3_deg', 0.) if upright and upright_targets is None and not c['l1_grasp_enabled'] else 0.
    if speed_scale is None:
        speed_scale = c['motion_speed_scale']
    if not math.isfinite(speed_scale) or speed_scale <= 0:
        raise ValueError('运动速度倍率必须为有限正数')
    rolling = settings()
    radius = rolling.radius
    q = model.angles(initial)
    if np.max(abs(q[:, :3])) > 1e-8:
        raise ValueError('四足下蹲必须从初始化机械零位开始')
    feet = np.array([model.fk(k, q[k]) for k in range(4)])
    if np.max(abs(feet[:, 2]-radius-c['ground_z_mm'])) > 1:
        raise ValueError('名义地面须与共享模型零位TCP减轮半径一致')
    lower, upper = np.zeros((4, 4)), np.zeros((4, 4))
    for k, ids in enumerate(init.LEGS.values()):
        for j, i in enumerate(ids):
            lo, hi = init.initialization_bounds(i, rows[i])
            lower[k, j], upper[k, j] = np.sort(model.encoder_sign[k, j]*(np.array([lo, hi])-model.zero[k, j])*TICK_DEG)
    stages, current = [], dict(initial)
    aimed_legs = set()
    if not shift_only:
        final_front = recorded_front_targets(c,initial,rows)
        direction_tolerance = c['rod_top_direction_tolerance_deg']
        measured_targets = (measured_opening_targets(c,initial,rows)
                            if c.get('rod_opening_mode') == 'measured_ticks' else None)

    def append(name, kind, leg, samples, minimum=1., gate='', tcp=None, origin=None):
        nonlocal current
        # samples是全24轴目标序列，未运动的腿也保持同一目标。
        # 先补偿半爪方向，再做插值/限速/量化预检，保证检查的就是将发送的轨迹。
        # gate非空：到位后等待用户确认；空字符串：通过到位检查后自动接下一段。
        for k in sorted(aimed_legs):
            left, right = tuple(init.WHEEL_PAIRS.values())[k]
            previous = ((current[left]-initial[left])-(current[right]-initial[right]))*TICK_DEG/2
            for sample in samples:
                wheel_targets, previous = claw_direction_targets(model,k,model.angles(sample)[k],sample,initial,previous,c)
                sample.update(wheel_targets)
        # L2已经实机验证，前段自动衔接；保留内部路径和到位检查，不再逐段弹确认。
        if (not shift_only and c.get('auto_l2_sequence',False) and not c.get('_l1_grasp_stage',False)
                and not (staged and kind == 'rod_close') and not (upright and kind in ('rod_rotate','rod_capture','rod_close'))):
            gate = ''
        stage = interpolate_cart_stage(name, kind, leg, current, samples, rows, c, speed_scale,
                                       minimum=minimum, gate=gate, tcp=tcp)
        name, duration, goal = stage.name, stage.duration, stage.goal
        if kind == 'encoder_move':
            moving_legs = [k for k, ids in enumerate(init.LEGS.values()) if any(i in stage.active for i in ids)]
            stage.geometry_config['_encoder_closing_legs'] = [
                side for side, (a,b) in opening_pairs(stage) if goal[a]+goal[b] < current[a]+current[b]]
        if c.get('_l2_contact_hold') and kind!='recorded_front_pose':
            stage.active = tuple(i for i in stage.active if i not in (*init.LEGS['L2'], *init.WHEEL_PAIRS['L2']))
        # PCHIP节点导数的Hermite段保持单调；检查节点和中点的坐标及量化后TCP。
        # 重定时后节点不等距，保留原始路径参数供协调和净空检查。
        grid = np.linspace(0., 1., 2*len(samples)-1)
        knots = stage.curves[0].x
        for progress, at in zip(grid, duration*np.interp(grid, np.linspace(0.,1.,len(knots)), knots)):
            check = stage.sample(at)
            for k in aimed_legs:
                left, right = tuple(init.WHEEL_PAIRS.values())[k]
                angle = ((check[left]-initial[left])-(check[right]-initial[right]))*TICK_DEG/2
                expected = claw_direction_angle(model,k,model.angles(check)[k],angle,opening_target_direction(model,k,model.angles(check)[k],c),direction_tolerance+.2)
                if abs(expected-angle) > 1.:
                    raise ValueError(f'{name}量化轨迹的L{k+1}开口朝向偏差超过1°')
            check_cart_limits(name, check, rows, upright)
            if kind == 'encoder_move':
                actual = model.angles(check)
                for k in moving_legs:
                    ground_gap = model.fk(k, actual[k])[2]-radius-c['ground_z_mm']
                    if ground_gap < -1. and not log_ground_only:
                        raise ValueError(f'{name} 进度{at/duration:.1%}，L{k+1} 轮爪最低点低于名义地面'
                                         f'{-ground_gap:.2f} mm，请调整过渡动作')
                    if shift_only:
                        cfg = stage.geometry_config
                        cfg['_min_ground_gap_mm'] = min(cfg.get('_min_ground_gap_mm', math.inf), float(ground_gap))
                        cfg['_end_ground_gap_mm'] = float(ground_gap)
                    for j in range(4):
                        if j == k or (j in moving_legs and j < k):
                            continue
                        gap = leg_pair_clearance(model,actual,k,j,radius,front_cylinders=True)
                        if not math.isfinite(gap) or gap < 5.:
                            raise ValueError(f'{name} 进度{at/duration:.1%}，L{k+1}/L{j+1} '
                                             f'模型间距 {gap:.2f} mm，要求至少 5 mm')
                        if gap < stage.geometry_config.get('_min_gap_mm', math.inf):
                            stage.geometry_config.update(_min_gap_mm=gap, _gap_legs=f'L{k+1}/L{j+1}')
            if kind in ('support_transfer','trial_lift','gather','pitch_trim','rear_align','rear_push','upright_hold'):
                actual=model.angles(check)
                if upright and kind in ('upright_hold','rear_align','rear_push'):
                    if not all(capture_geometry(model,k,actual[k],c,radius)['ok'] for k in (0,1)):
                        raise ValueError('直立承重阶段轮爪与杆的模型接入条件不满足')
                for k in range(4):
                    if any(leg_pair_clearance(model,actual,k,j,radius)<5. for j in range(k+1,4)):
                        raise ValueError(f'{name}腿间模型包络间距不足5 mm')
                    if kind == 'rear_push' and k >= 2:
                        left_id,right_id=tuple(init.WHEEL_PAIRS.values())[k]
                        if check[left_id]+check[right_id] != initial[left_id]+initial[right_id]:
                            raise ValueError('后轮滚动时闭合相位发生变化')
            if kind=='recorded_front_pose':
                actual=model.angles(check)
                for front in (0,1):
                    if model.fk(front,actual[front])[2]-radius<c['ground_z_mm']-1.:
                        raise ValueError('复现实测最终姿态时前爪模型包络低于地面')
                    for other in range(front+1,4):
                        if leg_pair_clearance(model,actual,front,other,radius)<5.:
                            raise ValueError('复现实测最终姿态时腿部模型包络间距不足5 mm')
            if kind == 'rear_ready':
                actual=model.angles(check)
                before=np.asarray(c['_rear_prepare_start_q'])
                rise=min(model.fk(k,before[k])[2]-model.fk(k,actual[k])[2] for k in (2,3))
                for front in (0,1):
                    gather=(smooth_fraction(progress)*np.asarray(c['_l1_prepare_gather_mm']) if front==0 else np.zeros(3))
                    if np.linalg.norm(model.fk(front,actual[front])+[0.,0.,rise]-model.fk(front,before[front])-gather)>2.:
                        raise ValueError('后腿准备时前腿名义接点协调误差超过2 mm')
                    for rear in (2,3):
                        if leg_pair_clearance(model,actual,front,rear,radius)<5.:
                            raise ValueError('后腿准备时前后腿模型包络间距不足5 mm')
            if upright and kind.startswith('rod_') and leg==1:
                actual=model.angles(check)
                if any(leg_pair_clearance(model,actual,1,k,radius)<5. for k in (0,2,3)):
                    raise ValueError(f'{name}L2与其余腿的模型包络间距不足5 mm')
            if kind.startswith('rod_'):
                point=model.fk(leg,model.angles(check)[leg])
                if c.get('_l1_grasp_stage',False):
                    held = c['_held_l2_targets']
                    # 机身平移时L2关节必须配合，不能再冻结四关节编码器。
                    # 半爪仍保持合拢；支撑轮心在世界系的位置另行核对。
                    if any(check[i] != held[str(i)] for i in init.WHEEL_PAIRS['L2']):
                        raise ValueError('L1接杆期间L2合爪目标发生变化')
                    margin=front_leg_clearance(model,model.angles(check),radius)
                    if margin < 5:
                        raise ValueError(f'{name}进度{at/duration:.0%}：L1/L2连杆或轮爪模型包络间距不足5 mm（{margin:.1f} mm）')
                clearance_config = l1_config_at(c,at/duration) if c.get('_l1_grasp_stage',False) and kind=='rod_top_lift' else c
                if point[2]-radius < clearance_config['ground_z_mm']-1:
                    raise ValueError(f'{name}轮心包络低于地面')
                if c.get('_l1_grasp_stage',False) and kind == 'rod_top_lift':
                    if min(leg_pair_clearance(model,model.angles(check),0,k,radius) for k in (2,3))<5:
                        raise ValueError('L1向后外侧收臂时与后腿模型包络间距不足5 mm')
                    if point[2]>c['_l1_lift_height_ceiling_mm']:
                        raise ValueError('L1收臂路径超过当前补偿高点，不能靠额外加高绕过干涉')
                    fraction = at/duration
                    _,_,forward,height=l1_lift_metrics(model,model.angles(check)[leg],fraction,c,
                                                       np.asarray(c['_l1_gather_start_mm']))
                    if height<c['l1_vertical_until_height_mm'] and forward>c['l1_lift_max_forward_mm']:
                        raise ValueError(f'L1低位前伸{forward:.1f} mm超过{c["l1_lift_max_forward_mm"]:g} mm上限')
                    displacement_at=l1_body_displacement(c,fraction)
                    for support in (1,2,3):
                        reference=(np.asarray(c['_l1_support_points_mm'][0])-displacement_at if support==1 else
                                   model.fk(support,support_q[support]))
                        if np.linalg.norm(model.fk(support,model.angles(check)[support])-reference)>2.:
                            raise ValueError('L1抬腿期间支撑点协调误差超过2 mm')
                if kind in ('rod_top_lift','rod_top_traverse','rod_rotate') and top_rod_clearance(point,clearance_config,radius) < 0:
                    raise ValueError(f'{name}轮爪包络过近杆轴，需调整绕行点或实物摆位')
                if kind == 'rod_capture':
                    if c.get('rod_capture_mode','linear') == 'j3_dominant':
                        actual_q = model.angles(check)[leg]
                        first = np.asarray(c['_capture_start_q'])
                        last = np.asarray(c['_capture_end_q'])
                        nominal = np.asarray(c.get('_capture_nominal_q',last))
                        distances = []
                        for a,b in ((first,nominal),(nominal,last)):
                            segment = b-a
                            length2 = float(segment@segment)
                            fraction = np.clip(float((actual_q-a)@segment/length2),0,1) if length2 > 1e-12 else 0.
                            distances.append(np.linalg.norm(actual_q-(a+fraction*segment)))
                        if min(distances) > .25:
                            raise ValueError('J3接入量化轨迹偏离关节路径超过0.25°')
                        if abs(actual_q[0]-first[0]) > .15 or abs(actual_q[1]-first[1]) > c['rod_capture_j2_max_deg']+.15:
                            raise ValueError('J3接入时J1/J2超出配合范围')
                        height_limit=c['_l1_j3_path_max_z_mm'] if c.get('_l1_j3_only_capture',False) else origin[2]
                        if point[2] > height_limit+1.:
                            raise ValueError('J3接入越过预抓高度')
                    else:
                        segment=tcp-origin
                        fraction=np.clip(np.dot(point-origin,segment)/np.dot(segment,segment),0,1)
                        if np.linalg.norm(point-(origin+fraction*segment)) > 1.:
                            raise ValueError('下降量化轨迹偏离接入直线超过1 mm')
                    if point[2] < tcp[2]-1.:
                        raise ValueError('顶部下降轨迹越过套杆终点')
        empirical_capture=bool(c.get('_capture_j3_compensation_applied_deg',0.) or c.get('_l1_j3_only_capture',False))
        if kind in ('rod_capture','rod_close') and not empirical_capture and not capture_geometry(model,leg,model.angles(goal)[leg],c,radius)['ok']:
            raise ValueError(f'{name}杆截面未满足杆长、轮爪平面及包络条件')
        stages.append(stage)
        current = goal

    def append_encoder_steps(steps):
        for step in steps:
            targets = encoder_step_targets(step, current, initial)
            moves = '、'.join(f'ID{i} {current[i]*TICK_DEG:.2f}°→{target*TICK_DEG:.2f}°'
                             for i, target in targets.items())
            name = f'第{len(stages)+1}段 编码器{"同步" if len(targets)>1 else ""} {moves}'
            if shift_only:
                stages[-1].gate = f'下一步为{name}。核对支撑、转动方向及与墙面和螺丝的间隙后再确认。'
            elif set(targets) == {4, 5} and targets[4]+targets[5] < current[4]+current[5]:
                stages[-1].gate = f'下一步为{name}。确认杆已进入L1轮爪、L2仍抓稳且支撑可靠，再合爪。'
            else:
                stages[-1].gate = f'下一步为{name}。核对抓持、支撑、转动方向和净空后再确认。'
            # 共用同一进度和同一段时长，最慢轴决定整组用时。仅 append 一次。
            samples = []
            for u in smooth_fraction(np.linspace(0., 1., 81)):
                value = dict(current)
                for i, target in targets.items():
                    value[i] = current[i] + (target-current[i])*u
                samples.append(value)
            append(name, 'encoder_move', -1, samples)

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
        tcp_speed = c['tcp_speed_mm_s']
        append(name, kind, leg, samples, 2.2*np.linalg.norm(end-start)/tcp_speed, gate, end, start)

    # 世界系接地点固定、机身无旋转的轮心位置约束。不是接触/姿态闭环。
    # 零位腿伸直，先下蹲再平移，避免直接水平平移要求腿伸长。
    original_feet = feet.copy()
    displacement = np.zeros(3)
    def move_body(name, target, gate, speed=None):
        nonlocal q, feet, displacement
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
        # 保留机身线速度上限，即使关节倍率提高也不跳过这一时长约束。
        minimum = 2.2*np.linalg.norm(target-displacement)/(c['body_speed_mm_s'] if speed is None else speed)*speed_scale
        append(name,'body',-1,samples,minimum,gate,feet.copy())
        for at in np.linspace(0., stages[-1].duration, 2*len(offsets)-1):
            actual_q = model.angles(stages[-1].sample(at))
            actual = np.array([model.fk(k, actual_q[k]) for k in range(4)])
            inferred = original_feet-actual
            if np.max(np.linalg.norm(inferred-inferred.mean(axis=0), axis=1)) > 2.:
                raise ValueError(f'{name}量化后四足不能满足共同机身平移（偏差>2 mm）')
        q = np.array([path[-1] for path in paths])
        displacement = target.copy()

    move_body('四足着地下蹲', np.array([0., 0., -c['body_lower_mm']]),
              '下蹲完成并保持。确认四足着地、机身平稳，再进行右后平移。')
    move_body('四足着地机身向右后平移',
              np.array([-c['body_back_mm'], -c['body_right_mm'], -c['body_lower_mm']]),
              '' if shift_only else '右后平移完成并保持。确认机身稳定，再准备左腿顶部接入。')
    if shift_only:
        # 手写动作以平移末端的24轴目标起步，地面高度换算到下蹲后的机身系。
        c = dict(c, ground_z_mm=c['ground_z_mm']-displacement[2])
        # 允许任务按平移后的实际规划终点生成绝对角度表，仍逐组预检。
        if callable(after_shift_steps):
            after_shift_steps = after_shift_steps(dict(current), rolling)
        append_encoder_steps(after_shift_steps)
        return stages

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
    # ---------- 顶部路径：A侧外高点 → B靠机身高点 → C杆上方 → D套杆终点 ----------
    # 此处c已经换算到准备后的机身坐标；不能再重复叠加20 mm后移。
    # rod是加了实验下垂补偿的“指令代理杆”，不是实物杆的重新测量值。
    leg, ids = 1, tuple(init.LEGS.values())[1]
    left, right = tuple(init.WHEEL_PAIRS.values())[1]
    c['_top_initial_wheel_ticks'] = [initial[left],initial[right]]
    _, rod = rod_centers_body(c)
    # 抓点是杆上的可调位置，不是杆中心。默认相对杆中心向左35 mm：
    # 准备后抓点Y75；侧绕偏移130使A在Y205。
    # 这是限位内路径候选，不是重心优化；其他三腿继续保持准备姿态。
    rod[1] += c['rod_top_grip_y_offset_mm']
    if abs(rod[1]-c['center_y_mm'])+c['handle_diameter_mm']/2 >= c['handle_usable_length_mm']/2:
        raise ValueError('顶部抓点超出杆有效直段')
    above = rod+np.array([0.,0.,c['rod_top_clearance_mm']])
    near = above-np.array([c['rod_top_retreat_mm'],0.,0.])
    outside = near+np.array([0.,c['rod_top_side_offset_mm'],0.])
    # 合爪前终点：X正值向前、负值向机身回缩；C到D沿斜直线下降，同时完成X偏移。
    # X偏移改变轮心目标，不移动杆的模型坐标。Z偏距仍由你单独设置。
    capture = rod+np.array([c['rod_top_capture_x_offset_mm'],0.,c['rod_top_capture_offset_mm']])
    # 上面四行是最直接的路径调参位置：above=C、near=B、outside=A、capture=D。
    # D仍高于杆轴，因为杆应位于轮爪下半部，不需要轮心与杆轴重合。
    candidate_routes = []
    if upright:
        entry, final = upright_l2_targets(model, rod[1], q[1,3])
        # 独立试验和 MuJoCo 仍使用各自提供的显式候选。
        if upright_targets is not None:
            entry, final = (np.array([*angles, q[1,3]]) for angles in upright_targets['L2'])
        outer=entry.copy()
        outer[0]=-10.
        candidate_routes.append(('直立',outer,model.fk(1,outer),None,model.fk(1,entry),entry,final))
    elif c.get('rod_capture_mode','linear') == 'j3_dominant':
        options = j3_capture_candidates(model,leg,capture,q[leg],lower[leg],upper[leg],c,radius)
        for _,_,branch,entry_q,final_q,entry_point in options:
            if c.get('l1_grasp_enabled',False) and compensated_capture_target(
                    entry_q,final_q,c.get('rod_capture_j3_extra_deg',0.))[2]>=0:
                continue  # 不让不满足后续配合方向的分支耗尽24个候选名额。
            via = entry_point-np.array([c['rod_top_retreat_mm'],0.,0.])
            outer = via+np.array([0.,c['rod_top_side_offset_mm'],0.])
            outer_solutions = dict(model.ik_candidates(leg,outer,q[leg],lower[leg],upper[leg]))
            if branch in outer_solutions:
                candidate_routes.append((branch,outer_solutions[branch],outer,via,entry_point,entry_q,final_q))
            if len(candidate_routes) >= 24:
                break
        if not candidate_routes:
            raise ValueError('当前杆位和设备限位内未找到J3主导接入候选（J1固定，J2小幅配合）；未改变摆位或放宽限位')
    else:
        for label, point in (('侧外高点',outside),('靠机身高点',near),('杆上方',above),('套杆终点',capture)):
            try:
                check_rod_reach(model,leg,point,c)
            except ValueError as exc:
                raise ValueError(f'L2顶部{label}不可达：{exc}') from exc
        candidates = model.ik_candidates(leg,outside,q[leg],lower[leg],upper[leg])
        candidates.sort(key=lambda item: float(np.sum((item[1]-q[leg])**2)))
        candidate_routes = [(branch,pose,outside,near,above,None,None) for branch,pose in candidates]
    # 一个点有解不够：先试同一分支能否贯穿A→B→C→D。
    # 失败只换候选关节分支，不暗改杆的位置、净空、补偿或设备限位。
    count, anchor, start_q = len(stages), dict(current), q[leg].copy()
    reasons = []
    nominal_capture = capture.copy()
    for branch, near_q, outside, near, above, entry_q, final_q in candidate_routes:
        del stages[count:]
        current, q[leg] = dict(anchor), start_q.copy()
        aimed_legs.clear()
        capture = nominal_capture.copy()
        c['_capture_j3_compensation_applied_deg'] = 0.
        try:
            if upright:
                # 已到杆上方，保持肩肘角，绕J1转至抓点，不穿过伸直奇异位。
                near=outside
                traverse=near_q+smooth_fraction(np.linspace(0.,1.,161))[:,None]*(entry_q-near_q)
            else:
                side_path = model.ik_path(leg,cartesian_points(outside,near),near_q,lower[leg],upper[leg])
                traverse = model.ik_path(leg,cartesian_points(near,above),side_path[-1],lower[leg],upper[leg])
            if entry_q is None:
                descent = model.ik_path(leg,cartesian_points(above,capture),traverse[-1],lower[leg],upper[leg])
            else:
                if np.max(abs(traverse[-1]-entry_q)) > .01:
                    raise ValueError('预抓姿态与接入分支不连续')
                extra = c.get('rod_capture_j3_extra_deg',0.)
                nominal_q = final_q.copy()
                final_q = compensated_capture_target(entry_q,nominal_q,extra)
                if np.any(final_q < lower[leg]) or np.any(final_q > upper[leg]):
                    raise ValueError(f'J3追加{extra:g}°后的目标超出设备限位，未裁剪补偿角')
                capture = model.fk(leg,final_q)
                c['_capture_j3_compensation_applied_deg'] = extra
                u = np.linspace(0.,1.,161)
                blend = 35*u**4-84*u**5+70*u**6-20*u**7
                # 保留原下摆路径，再仅追加J3；不能重排原段J2/J3的配合比例。
                descent = entry_q+blend[:,None]*(nominal_q-entry_q)
                if extra:
                    extension = nominal_q+blend[:,None]*(final_q-nominal_q)
                    descent = np.vstack((descent,extension[1:]))
                c['_capture_nominal_q'] = nominal_q.tolist()
                heights = np.array([model.fk(leg,pose)[2] for pose in descent])
                if np.max(np.diff(heights)) > 1e-6:
                    raise ValueError('J3补偿后的路径不是持续下摆，未执行')
                c['_capture_start_q'],c['_capture_end_q'] = entry_q.tolist(),final_q.tolist()

            samples = []
            # L2抬起期间同步收拢L1 J1；按机身偏航判断方向，不能直接固定tick符号。
            l1_id = init.LEGS['L1'][0]
            l1_start_q = model.angles(anchor)[0,0]
            l1_yaw = (model.phi[0]-l1_start_q+180)%360-180
            inward = c.get('l1_inward_during_l2_lift_deg', 0.)
            l1_delta_q = math.copysign(inward,l1_yaw)
            l1_delta_tick = model.encoder_sign[0,0]*l1_delta_q/TICK_DEG
            # 准备姿态到A：插值关节角，让轮心自然走曲线，避免强求直线。
            # 闭爪、J4暂保持；整条曲线仍在append里检查地面和杆包络。
            for u in np.linspace(0.,1.,501):
                next_q = rod_lift_joint_pose(start_q,near_q,u,c['rod_l2_j1_finish_fraction'])
                value = dict(current)
                for j, servo in enumerate(ids):
                    value[servo] = model.zero[leg,j]+model.encoder_sign[leg,j]*next_q[j]/TICK_DEG
                blend = 35*u**4-84*u**5+70*u**6-20*u**7
                value[l1_id] = anchor[l1_id]+l1_delta_tick*blend
                samples.append(value)
            append(f'L2闭爪绕到左侧外高点，L1 J1同步朝+X收拢{abs(l1_delta_q):g}°','rod_top_lift',leg,samples,
                   gate='侧外高点到位，L1收拢后保持。确认支撑和实际离地及与杆净空，再闭爪绕至杆上方。',tcp=outside)
            # 绕行只约束位置：J4全程保持初始化机械角0°，半爪闭合、编码器保持。
            # 不要求侧方的开口追踪杆，否则会为一个尚不需要满足的方向约束大幅转腕。
            for path in ((traverse,descent) if upright else (side_path,traverse,descent)):
                path[:,3] = start_q[3]
            q[leg] = near_q.copy()
            if not upright:
                cartesian('L2闭爪高位绕回，J4保持初始化','rod_top_traverse',leg,outside,near,side_path)
            cartesian('L2闭爪移至预抓点，J4保持初始化','rod_top_traverse',leg,near,above,traverse,
                      '预抓点到位。确认轮心位置及转爪净空，再调整开口并张开；绕行期间不追踪杆方向。')
            # J3模式C为反推的预抓点；先以朝下为基准，在爪平面内向+X侧偏转。
            # J2/J3已经形成抬臂姿态，无须为朝下另外倾斜手臂或转动J4。
            angle = (claw_direction_angle(model,leg,q[leg],0.,opening_target_direction(model,leg,q[leg],c),direction_tolerance)
                     if measured_targets is None else 0.)
            start = dict(current)
            opening = l2_opening_deltas(c)
            samples = []
            for u in np.linspace(0.,1.,81):
                blend = 35*u**4-84*u**5+70*u**6-20*u**7
                value = dict(start)
                if measured_targets is not None:
                    for servo in (left,right):
                        value[servo] = start[servo]+(measured_targets[servo]-start[servo])*blend
                else:
                    value[left] += (angle+opening[10])*blend/TICK_DEG
                    value[right] += (-angle+opening[11])*blend/TICK_DEG
                samples.append(value)
            opening_name = (f'L2转到实测张开姿态：ID10={measured_targets[10]}、ID11={measured_targets[11]} tick'
                            if measured_targets is not None else
                            f'L2预抓点开口向+X偏{c["rod_opening_forward_tilt_deg"]:g}°并各开60°（{c["rod_top_rotate_speed_scale"]:g}倍速），J4保持初始化')
            opening_gate = ('已到实测张开位置，下摆期间保持两个半爪编码器目标。确认开口和杆位置、无干涉，再下摆。'
                            if measured_targets is not None else
                            f'开口已从朝下向+X侧偏转{c["rod_opening_forward_tilt_deg"]:g}°。确认实物开口和杆的相对位置、无干涉，再下降。')
            if upright and upright_targets is None:
                opening_gate = (f'L2下摆计划 J3机械角{final_q[2]:g}°，轮心机身系'
                                f'X={capture[0]:.1f}、Z={capture[2]:.1f} mm。'+opening_gate)
            append(opening_name,'rod_rotate',leg,samples,gate=opening_gate,tcp=above)
            if measured_targets is None:
                aimed_legs.add(leg)
            capture_name = (f'L2 J3主导下摆套杆：J1保持，J2变化{descent[-1,1]-descent[0,1]:+.2f}°，J3变化{descent[-1,2]-descent[0,2]:+.2f}°'
                            if entry_q is not None else f'L2下降{above[2]-capture[2]:g} mm套杆，X同步偏移{capture[0]-above[0]:+g} mm')
            cartesian(capture_name,'rod_capture',leg,
                      above,capture,descent,
                      (f'L2首次下摆到位。确认前下方净空、杆位和支撑后，仅J3再下摆{drop:g}°，轮爪保持张开。' if drop else
                       f'J3已追加实机补偿{c["_capture_j3_compensation_applied_deg"]:g}°，仅表示运动目标到位；确认实际杆已进入爪内且支撑稳定，再合爪。'
                       if c.get('_capture_j3_compensation_applied_deg',0.) else
                       '下降目标到位。J4保持初始化；确认杆已进入爪内且支撑稳定，再合爪。'))
            if drop:
                first = model.angles(current)[leg]
                last = l2_preclose_target(first, drop)
                if np.any(last < lower[leg]) or np.any(last > upper[leg]):
                    raise ValueError(f'L2合爪前J3再下摆{drop:g}°超出设备限位')
                path = first + smooth_fraction(np.linspace(0., 1., 81))[:, None]*(last-first)
                if np.any(np.diff([model.fk(leg, pose)[2] for pose in path]) > 1e-6):
                    raise ValueError('L2合爪前J3追加段未持续向下')
                capture = model.fk(leg, last)
                # 原下摆已独立预检。仅追加段和合爪沿用实机补偿判据，杆截面结果用于提示和记录。
                geometry = capture_geometry(model, leg, last, c, radius)
                if not geometry['ok']:
                    stages[-1].gate += (f' 注意：追加终点不满足模型套杆条件，轮心相对补偿杆轴高度'
                                        f'{geometry["height_above_handle_mm"]:+.1f} mm。')
                c.update(_capture_start_q=first.tolist(), _capture_nominal_q=last.tolist(),
                         _capture_end_q=last.tolist(), _capture_j3_compensation_applied_deg=drop)
                cartesian(f'L2合爪前仅J3（ID8）再下摆{drop:g}°', 'rod_capture', leg,
                          model.fk(leg, first), capture, path,
                          'L2追加下摆到位。确认杆已进入爪内、支撑稳定，再合爪。')
                if stages[-1].active != (ids[2],):
                    raise ValueError('L2合爪前追加段只能移动J3，请核对实测张爪模式')
            start = dict(current)
            samples = []
            # 合爪只消除开度；append仍保留朝下并向+X偏转的整体转角，不转回初始化开口。
            for u in np.linspace(0.,1.,81):
                blend = 35*u**4-84*u**5+70*u**6-20*u**7
                value = dict(start)
                # 消除已量化张开目标的实际总相位，避免每段舍入累积留下1 tick。
                half_open_ticks = (start[left]+start[right]-initial[left]-initial[right])/2
                value[left] -= half_open_ticks*blend
                value[right] -= half_open_ticks*blend
                samples.append(value)
            append('L2顶部合爪并保持，其他三腿支撑','rod_close',leg,samples,
                   gate=('L2合爪到位。确认防倾支撑可靠、车把固定、L2抓稳、L1仍接地，再左移和转腕。'
                         if staged or upright else 'L2合爪目标到位。下一步将抬L1；请确认L2实际抓稳且能承重、车体不滑动、外部支撑可靠，再继续。'
                         if c.get('l1_grasp_enabled',False) else
                         'L2合爪目标到位，24台保持；请检查实际抓稳与承重，不自动推行。'),tcp=capture)
            if not upright and c.get('l1_grasp_enabled',False) and model.angles(current)[1,2]>=0:
                raise ValueError('L2此肘分支不能用于后续J2正向、J3反向保持抓点，改选其他限位内分支')
            break
        except ValueError as exc:
            reasons.append(f'分支{branch}：{exc}')
    else:
        raise ValueError('L2顶部整段路径未通过；'+('；'.join(reasons) if reasons else '绕行高点没有设备限位内逆解'))
    # 旧的单爪流程止于合爪。直立路线还要完成左移、转腕和支撑转移。
    if not upright and not c.get('l1_grasp_enabled',False):
        return stages

    l2_config = c
    c = right_grasp_config(c,initial,current)
    aimed_legs.clear()
    # L1仍在地面，先协调四个轮心，使机身向左平移。
    before = model.angles(current)
    shift_left = np.array([0.,c.get('l1_body_left_mm',20.),0.])
    offsets = cartesian_points(np.zeros(3),shift_left)
    anchors = np.array([model.fk(k,before[k]) for k in range(4)])
    paths = [model.ik_path(k,anchors[k]-offsets,before[k],lower[k],upper[k]) for k in range(4)]
    samples=[]
    for n in range(len(offsets)):
        value=dict(current)
        for k,joints in enumerate(init.LEGS.values()):
            for j,servo in enumerate(joints):
                value[servo]=model.zero[k,j]+model.encoder_sign[k,j]*paths[k][n,j]/TICK_DEG
        samples.append(value)
    c['center_y_mm'] -= shift_left[1]
    append(f'L2持杆，机身先左移{shift_left[1]:g} mm','body',-1,samples,
           minimum=2.2*np.linalg.norm(shift_left)/c['body_speed_mm_s']*speed_scale,
           tcp=anchors-shift_left)

    # 用户实机确认此前+5°转反，本版明确使用机械角-5°。
    pose=model.angles(current)[1]
    target=pose.copy()
    target[3]-=c.get('l2_support_j4_deg',5.)
    c['_l2_support_j4_delta_deg']=float(target[3]-pose[3])
    samples=[]
    for progress in np.linspace(0.,1.,81):
        blend=35*progress**4-84*progress**5+70*progress**6-20*progress**7
        value=dict(current)
        value[9]+=model.encoder_sign[1,3]*(target[3]-pose[3])*blend/TICK_DEG
        samples.append(value)
    append(f'L2 J4按实机修正方向反转{c["l2_support_j4_deg"]:g}°','support_wrist',1,samples,minimum=5.*speed_scale,
           gate='确认L1及两后轮接地、L2无滑动，下一步四腿协调后移抬身，L1仍接地。' if staged else '')

    def coordinated_step(name, kind, target_at, gate, minimum):
        """由本段实际量化起点规划四轮心。保持爪相位、J4和不动腿全部目标。"""
        start=model.angles(current)
        points=np.array([model.fk(k,p) for k,p in enumerate(start)])
        u=np.linspace(0.,1.,81)
        desired=np.array([target_at(points,t) for t in smooth_fraction(u)])
        samples=[dict(current) for _ in u]
        for k,ids in enumerate(init.LEGS.values()):
            if np.max(abs(desired[:,k]-points[k]))<1e-8:
                continue
            path=model.ik_path(k,desired[:,k],start[k],lower[k],upper[k])
            if not upright and kind=='support_transfer' and k==1:
                delta=np.diff(path,axis=0)
                if np.any(delta[:,1]<-1e-6) or np.any(delta[:,2]>1e-6):
                    raise ValueError('后移过大，L2无法保持J2正向及J3反向，请减小承重后移量')
            for sample,pose in zip(samples,path):
                for j,i in enumerate(ids[:3]):
                    sample[i]=model.zero[k,j]+model.encoder_sign[k,j]*pose[j]/TICK_DEG
        append(name,kind,-1,samples,minimum=minimum,gate=gate,tcp=desired[-1])
        stage=stages[-1]
        for t in np.linspace(0.,1.,2*len(u)-1):
            actual=model.angles(stage.sample(t*stage.duration))
            expected=target_at(points,smooth_fraction(t))
            if any(np.linalg.norm(model.fk(k,p)-expected[k])>2. for k,p in enumerate(actual)):
                raise ValueError(f'{name}量化轮心偏差超过2 mm')

    def finish_grasp():
        pitch=c['support_pitch_deg'] if staged else 0.
        distance=c.get('push_distance_mm',0.)
        if pitch:
            def tilt(points,t):
                # 绕两后轮轮心连线作逆向坐标变换，保持两后轮和双前爪的名义空间位置。
                axis=points[3]-points[2]
                axis=axis/np.linalg.norm(axis)
                r=points-points[2]
                a=math.radians(t*pitch)
                return (points[2]+math.cos(a)*r+math.sin(a)*np.cross(axis,r)
                        +(1.-math.cos(a))*np.outer(r@axis,axis))
            coordinated_step(f'双爪持杆，机头名义上调{pitch:g}°','pitch_trim',tilt,
                             '确认双爪稳定后再调整J2至竖直。' if upright else '确认双爪稳定、机身姿态合适，再转动后轮J4。',5.)
        if upright:
            # 机身平移和调姿期间L2通过逆解维持抓点。最后将肩轴回到竖直，
            # 前臂指向原轮心，在固定J1、J2下使轮心位移最小。
            held=model.angles(current)
            target=dict(current)
            for k,leg in enumerate(('L1','L2')):
                p=model.fk(k,held[k])
                horizontal=np.linalg.norm(p[:2]-model.hips[k,:2])
                radial=math.sqrt(horizontal**2-model.b**2)-model.a1
                elbow=math.degrees(math.atan2(radial,p[2]-model.a2))
                for j,angle in ((1,-180.),(2,elbow)):
                    i=init.LEGS[leg][j]
                    target[i]=round(model.zero[k,j]+model.encoder_sign[k,j]*angle/TICK_DEG)
            adjusted=model.angles(target)
            drift=[np.linalg.norm(model.fk(k,held[k])-model.fk(k,adjusted[k])) for k in (0,1)]
            if max(drift)>6.:
                raise ValueError('双爪直立调整的模型轮心偏移超过6 mm，请核对车把位置')
            c['_upright_drift_mm']=list(map(float,drift))
            samples=[{i:v+(target[i]-v)*t for i,v in current.items()}
                     for t in smooth_fraction(np.linspace(0.,1.,81))]
            append('双爪持杆，J2竖直向上，J3配合','upright_hold',-1,samples,minimum=5.,
                   gate='双爪姿态到位。确认稳定后再对正后轮。')
        if distance == 0:
            return
        c['_l2_contact_hold']=False
        pose=model.angles(current)
        align=dict(current)
        signs={}
        for k in (2,3):
            angle,sense=rear_alignment(model,k,pose[k])
            leg=f'L{k+1}'
            align[init.LEGS[leg][3]]=model.zero[k,3]+model.encoder_sign[k,3]*angle/TICK_DEG
            signs[leg]=int(rolling.left_sign[k])*sense
        c['_rear_drive_sign']=signs
        blend=smooth_fraction(np.linspace(0.,1.,81))
        samples=[{i:v+(align[i]-v)*t for i,v in current.items()} for t in blend]
        append('双前爪保持，后轮J4就近对正前进方向','rear_align',-1,samples,
               gate=f'后轮已对正。确认双爪承重稳定、小车解锁、防倾支撑和前方净空后，点击推车前进{distance:g} mm。')
        samples=rear_push_samples(current,signs,distance,radius)
        append(f'后轮同步推车{distance:g} mm','rear_push',-1,samples,gate='本段结束，保持并等待推车指令。')

    # L2已经到达预抓点并完成抓持。先独立完成后腿调整，到位后才允许L1抬起。
    before=model.angles(current)
    if not staged:
        rear_targets={k:rear_ready_pose(model,k,before[k],initial) for k in (2,3)}
        rear_blends=smooth_fraction(np.linspace(0.,1.,161))
        rear_paths={k:before[k]+rear_blends[:,None]*(target-before[k]) for k,target in rear_targets.items()}
        # 后腿回零的竖直投影决定机身升高；两前腿协调保持名义世界接点。
        rises=np.array([min(model.fk(k,before[k])[2]-model.fk(k,rear_paths[k][n])[2]
                           for k in (2,3)) for n in range(len(rear_blends))])
        offsets=np.zeros((len(rises),3))
        offsets[:,2]=rises
        gather=np.array([-c['l1_lift_retract_mm'],c['l1_lift_inward_mm'],c['l1_lift_gather_height_mm']])
        front_paths={k:model.ik_path(k,model.fk(k,before[k])-offsets+
                                   (rear_blends[:,None]*gather if k==0 else 0.),before[k],lower[k],upper[k]) for k in (0,1)}
        # 按现有模型方向，L2机械J2增加、J3减少；量化轨迹还要核对抓点保持。
        l2_steps=np.diff(front_paths[1],axis=0)
        if not upright and (np.any(l2_steps[:,1]<-1e-6) or np.any(l2_steps[:,2]>1e-6)):
            raise ValueError('L2抓点保持路径未满足J2正向、J3反向的配合要求')
        samples=[]
        for n,blend in enumerate(rear_blends):
            value=dict(current)
            for k in range(4):
                pose=(front_paths if k<2 else rear_paths)[k][n]
                for j,servo in enumerate(tuple(init.LEGS.values())[k]):
                    value[servo]=model.zero[k,j]+model.encoder_sign[k,j]*pose[j]/TICK_DEG
            samples.append(value)
        c['ground_z_mm']-=rises[-1]
        c['rod_body_origin_height_after_prepare_mm']+=rises[-1]
        c['_rear_prepare_body_rise_mm']=float(rises[-1])
        c['_rear_prepare_start_q']=before.tolist()
        c['_l1_prepare_gather_mm']=gather.tolist()
        c['_l1_gather_start_mm']=(model.fk(0,before[0])-[0.,0.,rises[-1]]).tolist()
        c['_l1_gather_completed']=True
        c['_l1_rear_j1_delta_deg']={f'L{k+1}':float(rear_targets[k][0]-before[k,0]) for k in (2,3)}
        append('L2保持抓点反向配合J2/J3，L1同步内收，后腿回准备姿态','rear_ready',-1,samples,
               gate='后腿准备及L1内收目标到位。确认后轮支撑，再继续L1折肘抬臂。' if c['l1_grasp_enabled'] else '')

    else:
        # 后轮保持地面锚点，靠机身后移使支点相对前移，避免锁轮横拖。
        back,rise=c['support_back_mm'],c['support_rise_mm']
        displacement=np.array([-back,0.,rise])
        c['near_handle_x_mm']+=back
        c['ground_z_mm']-=rise
        c['rod_body_origin_height_after_prepare_mm']+=rise
        coordinated_step(f'L1保持接地，机身后移{back:g} mm、抬高{rise:g} mm','support_transfer',
                         lambda p,t:p-displacement*t,
                         f'确认机身无前倾、L2抓稳且后轮接地。下一步L1仅试抬{c["trial_lift_mm"]:g} mm。'
                         if c['l1_grasp_enabled'] else '',6.)

    # cart_push.py 的接续点。current 是重心转移末端的 24 轴量化目标。
    if not c['l1_grasp_enabled']:
        # 普通模式支撑转移之后，每个 (舵机ID, 起点编码器角度, 终点编码器角度) 是一个单轴动作。
        # 把多个动作放在同一对 [ ] 中即为一步同步动作。组与组之间分别确认。
        # 单位为度，绝对读数，保留圈数。起点填 None 自动接上一目标，填数字则校验是否一致。
        # ID 顺序为 J1/J2/J3/J4/左半爪/右半爪：
        # L1  0/1/2/3/4/5     L2  6/7/8/9/10/11
        # L3 18/19/20/21/23/22   L4 12/13/14/15/16/17
        encoder_steps = [
            #让L1从重心转移之后的动作开始，L1向外侧绕的部分
            (0, None, 165.00),
            [(1,None,130.00),(2,None,236.43)],
            [(1,130.00,211.00),(2,236.43,263.321)],
            [(1,211.00,290.00),(2,263.321,206.00)],
            (0, 165.00,125.79),
            # L1 张爪。ID4、ID5 从初始化闭合正位同步转到开口姿态。
            [(4, 132.63, 239.77), (5, 87.19, 73.30)],
            # L1 入杆。ID0 保持 125.79°，两半爪保持张开。
            [(1, 290.00, 270.00), (2, 206.00, 225.97)],
            # L1 闭爪。确认杆已入爪、L2 仍抓稳后再执行。
            [(4, 239.77, 193.18), (5, 73.30, 26.72)],
        ]
        # 带行首注释的示例不执行，分段模式不执行这张表。
        if staged:
            return stages
        append_encoder_steps(encoder_steps)
        return stages

    # 独立双爪试验复用L2接杆时的配合角及实际开度/方向。
    l2_rotate = next(stage for stage in stages if stage.leg==1 and stage.kind=='rod_rotate')
    l2_open_q = model.angles(l2_rotate.goal)[1]
    l2_motor_angle = ((l2_rotate.goal[10]-initial[10])-(l2_rotate.goal[11]-initial[11]))*TICK_DEG/2
    physical_angle = math.radians(l2_motor_angle+model.claw_opening_zero_deg[1])
    l2_open_direction = model.fk_pose(1,l2_open_q)[:3,:3]@np.array([math.cos(physical_angle),math.sin(physical_angle),0.])
    mirrored_direction = l2_open_direction*np.array([1.,-1.,1.])
    l2_half_open_ticks = (l2_rotate.goal[10]+l2_rotate.goal[11]-initial[10]-initial[11])/2
    l2_capture_step = (np.asarray(l2_config['_capture_nominal_q'])-np.asarray(l2_config['_capture_start_q'])
                       if l2_config.get('rod_capture_mode')=='j3_dominant' else None)

    if staged:
        origin=model.fk(0,model.angles(current)[0])
        c['_l1_gather_start_mm']=origin.tolist()
        gather=np.array([-c['l1_lift_retract_mm'],c['l1_lift_inward_mm'],c['l1_lift_gather_height_mm']])
        def lift_to(offset):
            def target(points,t):
                result=points.copy()
                result[0]+=t*(origin+offset-points[0])
                return result
            return target
        for height in (c['trial_lift_mm'],10.):
            coordinated_step(f'L1竖直试抬至{height:g} mm','trial_lift',lift_to([0.,0.,height]),
                             '观察机身前端、L2抓点和后轮。若前倾或滑动，勿继续，先用外部支撑承托。',5.)
        coordinated_step('L1向内后收，L2和后轮保持','gather',lift_to(gather),
                         '确认支撑稳定，再进行L1折肘抬臂。',8.)
        c['_l1_gather_completed']=True

    support_q = model.angles(current)
    support_points = [model.fk(k,support_q[k]) for k in (1,2,3)]
    c['_l1_support_points_mm'] = [p.tolist() for p in support_points]
    # 后腿保持准备姿态；取消原来随L1同步伸腿、抬升及前移的机身轨迹。
    shift=np.zeros(3)
    c['_l1_body_shift_mm']=shift.tolist()
    c['near_handle_x_mm']-=shift[0]
    c['center_y_mm']-=shift[1]
    c['ground_z_mm']-=shift[2]
    c['rod_body_origin_height_after_prepare_mm']+=shift[2]
    support_u=np.linspace(0.,1.,501)
    support_paths={1:model.ik_path(1,support_points[0]-l1_body_displacement(c,support_u),
                                   support_q[1],lower[1],upper[1])}
    for k in (2,3):
        support_paths[k]=np.repeat(support_q[k][None,:],len(support_u),axis=0)
        if np.any(support_paths[k]<lower[k]) or np.any(support_paths[k]>upper[k]):
            raise ValueError(f'L{k+1}侧向岔开/伸展超出设备限位')
    c['_l1_rear_final_q_deg']={f'L{k+1}':support_paths[k][-1].tolist() for k in (2,3)}
    leg,ids = 0,tuple(init.LEGS['L1'])
    left,right = init.WHEEL_PAIRS['L1']
    _,rod = rod_centers_body(c)
    rod[1] += c['l1_grip_y_offset_mm']
    if abs(rod[1]-c['center_y_mm'])+c['handle_diameter_mm']/2 >= c['handle_usable_length_mm']/2:
        raise ValueError('L1抓点超出杆有效直段；L2动作参数未改动')
    capture = rod+np.array([c['rod_top_capture_x_offset_mm'],0.,c['rod_top_capture_offset_mm']])
    q = model.angles(current)
    count,anchor,start_q = len(stages),dict(current),q[leg].copy()
    if upright:
        entry=np.array([-support_q[1,0],-182.,22.,start_q[3]])
        final=entry.copy()
        final[1:3]=[-180.,46.]
        if upright_targets is not None:
            entry[1:3],final[1:3]=upright_targets['L1']
        options=[(2.,24.,(0,1),entry,final,model.fk(0,entry))]
    else:
        options = j3_capture_candidates(model,leg,capture,start_q,lower[leg],upper[leg],c,radius)
    # 优先复现L2下摆时J2/J3的配合角，再按本腿的位置与限位选择分支。
    if l2_capture_step is not None:
        options.sort(key=lambda item:float(np.linalg.norm((item[4]-item[3])[1:3]-l2_capture_step[1:3])))
    reasons = []
    nominal_capture=capture.copy()
    for _,_,branch,entry_q,final_q,above in options:
        upright_end=final_q[1:3].copy() if upright else None
        # 靠杆XY合并进抬臂；保留旧外绕高点的Z，不再到高点后另平移/下降。
        high = above if upright else above+np.array([0.,0.,c.get('l1_extra_z_mm',0.)])
        swing=math.copysign(c['l1_capture_j3_deg'],final_q[2]-entry_q[2])
        candidates=compact_lift_candidates(model,start_q,high,branch,lower[leg],upper[leg],c,anchor,support_paths,radius)
        for lift_path,outer_q,outside,selection in candidates:
            del stages[count:]
            current = dict(anchor)
            q = model.angles(anchor)
            aimed_legs.clear()
            c.update(selection)
            try:
                # 高点直接张开，直立方案从这里协调J2和J3搭杆。
                entry_q=outer_q.copy()
                above=outside.copy()
                final_q=entry_q.copy()
                final_q[2]+=swing
                if upright:
                    final_q[1:3]=upright_end
                nominal_q=final_q.copy()
                if np.any(final_q<lower[leg]) or np.any(final_q>upper[leg]):
                    raise ValueError('L1搭杆目标超过设备限位')
                capture=model.fk(leg,final_q)
                c['_capture_j3_compensation_applied_deg']=0.
                c['_l1_j3_only_capture']=not upright
                c['_l1_capture_j3_signed_deg']=swing
                c['_capture_start_q'],c['_capture_end_q'] = entry_q.tolist(),final_q.tolist()
                c['_capture_nominal_q'] = nominal_q.tolist()
                c['_nominal_capture_mm']=nominal_capture.tolist()
                c['_mirrored_l2_open_direction']=mirrored_direction.tolist()
                u = np.linspace(0.,1.,161)
                blend = 35*u**4-84*u**5+70*u**6-20*u**7
                descent = entry_q+blend[:,None]*(nominal_q-entry_q)
                # 单独转J3是圆弧，可能先微升再下降，不再强制原J2/J3配合的单调Z。
                # 仍要求终点不高于起点，并在量化预检中核对该圆弧的高度包络。
                if capture[2]>above[2]+1.:
                    raise ValueError('L1指定J3转角的终点反而升高，请调整搭杆角度')
                c['_l1_j3_path_max_z_mm']=max(model.fk(leg,pose)[2] for pose in descent)
                samples=[]
                for n,progress in enumerate(np.linspace(0.,1.,501)):
                    pose=lift_path[n]
                    value=dict(current)
                    for j,servo in enumerate(ids):
                        value[servo]=model.zero[leg,j]+model.encoder_sign[leg,j]*pose[j]/TICK_DEG
                    for support in (1,2,3):
                        for j,servo in enumerate(tuple(init.LEGS.values())[support]):
                            value[servo]=model.zero[support,j]+model.encoder_sign[support,j]*support_paths[support][n,j]/TICK_DEG
                    samples.append(value)
                crossing=selection['_l1_fold_waypoints_deg'][3][0]
                lift_name=('L1折肘外摆至J1 +25°后抬肩' if selection['_l1_outer_lift'] else
                           f'L1折肘保持内收角，抬高至J1 {c["l1_fold_j1_deg"]:g}°')
                append(f'{lift_name}，越杆{crossing:g}°后镜像L2靠杆（{outer_q[0]:+.2f}°）','rod_top_lift',leg,samples,
                       gate='L1高点到位。确认L2承重、后腿接地、轮爪与杆有净空，下一步直接张爪。',tcp=outside)
                q[leg]=outer_q.copy()
                # 以L2实测开口在机身中的方向做左右镜像，转换到L1爪平面。
                # 开度也取L2实际目标差，不能硬写成另一套各60°动作。
                angle=claw_direction_angle(model,leg,q[leg],0.,mirrored_direction,direction_tolerance)
                start=dict(current)
                open_targets={left:initial[left]+angle/TICK_DEG+l2_half_open_ticks,
                              right:initial[right]-angle/TICK_DEG+l2_half_open_ticks}
                c['rod_opening_mode']='measured_ticks'
                c['rod_opening_measured_ticks']={str(i):int(round(v)) for i,v in open_targets.items()}
                samples=[]
                for fraction in blend:
                    value=dict(start)
                    for i in (left,right):
                        value[i]+=(open_targets[i]-start[i])*fraction
                    samples.append(value)
                append('L1复现L2镜像开口方向和开度','rod_rotate',leg,samples,
                       gate='L1张开到位，核对实际开口与杆位置后继续搭杆。',tcp=above)
                # 以张开阶段的量化关节目标为起点，保持J1/J4。
                actual_entry=model.angles(current)[leg]
                actual_end=actual_entry.copy()
                actual_end[2]+=swing
                if upright:
                    actual_end[1:3]=final_q[1:3]
                c['_capture_start_q']=actual_entry.tolist()
                c['_capture_end_q']=c['_capture_nominal_q']=actual_end.tolist()
                descent=actual_entry+blend[:,None]*(actual_end-actual_entry)
                capture=model.fk(leg,actual_end)
                c['_l1_j3_path_max_z_mm']=max(model.fk(leg,pose)[2] for pose in descent)
                cartesian('L1搭杆，J2转至−180°，J3协同下摆' if upright else f'L1保持J1/J2/J4，仅J3下摆{swing:+g}°搭杆',
                          'rod_capture',leg,model.fk(leg,actual_entry),capture,descent,
                          'L1接杆目标到位。人工确认杆已进入L1轮爪、L2仍抓稳，再合爪。')
                start=dict(current)
                samples=[]
                half_open=(start[left]+start[right]-initial[left]-initial[right])/2
                for fraction in blend:
                    value=dict(start)
                    value[left]-=half_open*fraction
                    value[right]-=half_open*fraction
                    samples.append(value)
                append('L1合爪保持，双前爪抓杆' if staged or c.get('push_distance_mm') else 'L1合爪保持，双前爪抓杆，不推行','rod_close',leg,samples,
                       gate=(('双爪合拢。确认两处实际抓稳、外部支撑可靠，再'+
                              (f'上调机头{c["support_pitch_deg"]:g}°。' if c['support_pitch_deg'] else '调整承重姿态。'))
                             if staged else '确认双爪实际抓稳，再将两条连杆2调整至竖直向上。' if upright
                             else '双前爪目标到位。下一步复现最后一次前腿实测姿态，超限轴取限位边界；确认后继续。'
                             if final_front is not None else
                             '双前爪目标到位并保持，请确认实际抓持；本任务不推行。'),tcp=capture)
                if final_front is not None:
                    # 最终复现阶段不再按L2接触保持忽略其跟随误差。
                    c['_l2_contact_hold']=False
                    c['_final_front_pose_targets']={str(i):v for i,v in final_front.items()}
                    start=dict(current)
                    samples=[]
                    for fraction in smooth_fraction(np.linspace(0.,1.,161)):
                        value=dict(start)
                        for i,target in final_front.items():
                            value[i]+=(target-start[i])*fraction
                        samples.append(value)
                    append('前腿全部轴复现最后一次实测姿态，超限轴取限位','recorded_front_pose',-1,samples,
                           gate='前腿最后一次实测姿态目标到位并保持，超限轴已取设备限位边界。')
                finish_grasp()
                if selection['_l1_outer_lift']:
                    stages[count-1].gate=(
                        f'L1将向右外摆至J1 +25°，低位轮心相对起点向右约{selection["_l1_early_outward_mm"]:.0f} mm。'
                        '有右翻风险！确认外部防倾支撑可靠、右侧净空充足、L2抓稳且后轮接地后才可继续。')
                return stages
            except ValueError as exc:
                reasons.append(str(exc))
    raise ValueError('L1接杆路径预检失败，未开始运动；'+('；'.join(reasons[:6]) if reasons else
                     f'J1抬高目标{c.get("l1_fold_j1_deg",-30.):g}°及镜像靠杆路径在当前前伸上限、设备限位及模型净空约束下无可行候选'))



def encoder_step_target(servo_id, start_deg, end_deg, current):
    """编码器绝对角度直接转 tick，起点只用于核对，不另发跳转指令。"""
    if type(servo_id) is not int or servo_id not in IDS:
        raise ValueError(f'编码器步骤的舵机ID无效：{servo_id!r}')

    def ticks(deg):
        if (type(deg) not in (int, float) or not math.isfinite(deg)
                or not init.EXTENDED_BOUNDS[0]*TICK_DEG <= deg <= init.EXTENDED_BOUNDS[1]*TICK_DEG):
            raise ValueError(f'ID{servo_id} 编码器角度无效：{deg!r}')
        return round(deg/TICK_DEG)

    previous = current[servo_id]
    if start_deg is not None and ticks(start_deg) != previous:
        raise ValueError(f'ID{servo_id} 起点 {start_deg}° 与上一目标 {previous*TICK_DEG:.2f}°'
                         f'（{previous} tick）不一致，请核对起点和圈数')
    target = ticks(end_deg)
    if target == previous:
        raise ValueError(f'ID{servo_id} 起止角对应同一刻度 {previous} tick，请检查或删除重复步骤')
    return target


def encoder_step_targets(step, current, initial):
    """单个三元组或一组同步三元组，全部以同一份上段目标校验。"""
    moves = step if isinstance(step, list) else [step]
    if not moves:
        raise ValueError('编码器同步组不能为空')
    targets = {}
    for move in moves:
        if not isinstance(move, tuple) or len(move) != 3:
            raise ValueError(f'每个动作须写成 (ID, 起点角度或None, 终点角度)，收到 {move!r}')
        i, start, end = move
        target = encoder_step_target(i, start, end, current)
        if i in targets:
            raise ValueError(f'同一同步组内 ID{i} 重复，请分成两步')
        targets[i] = target
    # 同时改两半爪时用整组终点计算开度，不能把其中一侧当作静止。
    for leg, (left, right) in init.WHEEL_PAIRS.items():
        if left in targets or right in targets:
            opening = sum(targets.get(i, current[i])-initial[i] for i in (left, right))
            limit = CART_OPENING_LIMITS_DEG[leg]
            if not 0 <= opening*TICK_DEG <= limit:
                angles = '、'.join(f'ID{i} 闭合基准 {initial[i]*TICK_DEG:.2f}° → 目标 '
                                   f'{targets.get(i, current[i])*TICK_DEG:.2f}°' for i in (left, right))
                raise ValueError(f'{leg} 两半爪合计开度 {opening*TICK_DEG:.2f}° 超出 0～{limit:g}°，'
                                 f'{angles}，请核对圈数和目标')
    return targets


class PacketHold:
    """一次丢包只重读一次。确认只解除通信暂停，不代表操作员已通过原动作的确认点。"""
    _tokens = count(1)  # 不依赖系统时钟精度，每次重新开放确认都使用新编号。

    def __init__(self, previous):
        self.previous = previous
        self.stable = 0
        self.token = None
        self.waiting_for_stability = False

    def retry(self, controller, targets, last):
        io = controller.io
        failure = io.last_read_failure
        controller.emit('state', state='link_retry', communication=failure,
                        communication_timing=io.last_read_timing, targets=targets,
                        previous_state=self.previous['state'],
                        text=f"读取 ID{failure['expected_id']} 丢包，已冻结目标。正在重新读取全部24台，"
                             "请保持支撑，勿接触机构。")
        # 不重发目标，不拼接失败批次。给迟到包留出接收窗口，再清除所有端口的输入。
        controller.stop.wait(SYNC_READ_TIMEOUT_MS / 1000)
        init.check_cancel(controller)
        io.bus.port.ser.reset_input_buffer()
        io.config_read_at = None  # 强制重读偏移、设备上限和所有动态段。
        if time.monotonic() - last >= CYCLE_ABORT_SECONDS:
            raise RuntimeError('丢包后已超过控制周期上限，停止恢复')
        rows = io.read()  # 再次失败直接交给原故障处理。
        if set(rows) != set(IDS) or not io.last_read_timing['config_refresh']:
            raise RuntimeError('通信恢复时未完成全部24台和配置段回读')
        return rows

    def observe(self, controller, rows, targets, stage, timely):
        # 进这里前已执行完整的任务检查，包括力矩、报警、模式、看门狗、限位和开合相位。
        mismatch = [i for i in IDS if rows[i]['device_goal'] != targets[i]
                    or rows[i]['profile_velocity'] != controller.io.current_profiles[i]]
        if mismatch:
            raise RuntimeError(f'通信恢复时设备目标或速度配置不一致，禁止继续，ID {mismatch}')
        pending = [i for i in IDS if abs(rows[i]['velocity']) > 1
                   or rows[i]['velocity_trajectory'] != 0 or rows[i]['position_trajectory'] != targets[i]
                   or abs(rows[i]['position']-targets[i]) > follow_resume_tolerance(i)]
        ready = timely and not pending
        if opening_pairs(stage):
            _, threshold = controller.opening_follow_thresholds(stage, rows, targets)
            ready = ready and opening_phase_error(stage, rows, targets) <= threshold
        if stage and stage.kind in ROLLING_KINDS:
            ready = ready and controller.endpoint_ok(stage, rows)
        return self.confirm_if_stable(controller, ready, pending)

    def confirm_if_stable(self, controller, ready, pending):
        # 重读时丢弃旧的继续、推车及切换请求。只接受本次稳定后界面发回的确认。
        confirmed = False
        while True:
            try:
                command = controller.commands.get_nowait()
            except queue.Empty:
                break
            if self.token is not None and command == ('confirm_link', self.token):
                confirmed = True
        self.stable = self.stable+1 if ready else 0
        if not ready:
            self.token = None
        if self.token is None and not self.waiting_for_stability:
            self.waiting_for_stability = True
            controller.emit('state', state='link_stabilizing', pending_ids=pending,
                            text='24台已重新读全，保持目标，等待连续三轮回读正常、姿态稳定。')
        if self.stable >= FOLLOW_RESUME_SAMPLES and self.token is None:
            self.waiting_for_stability = False
            self.token = next(self._tokens)
            moving = self.previous['state'] == 'moving'
            action = '确认后继续'+self.previous['text'] if moving else '确认后返回原等待状态'
            controller.emit('state', state='link_ready', token=self.token, moving=moving,
                            text=f'24台连续{FOLLOW_RESUME_SAMPLES}轮回读正常并停稳。请检查支撑和净空，{action}。')
        if confirmed and self.token is not None:
            init.check_cancel(controller)
            controller.emit('notice', text='通信已人工确认，恢复丢包前的任务状态。', confirmed_token=self.token)
            controller.emit('state', **self.previous)
            return True
        return False


class CartHardware(Hardware):
    """复用已有初始化和组读，只扩展任务所需的24关节目标发送。"""
    operating_modes = CART_OPERATING_MODES
    diagnostic_fields = CART_DIAGNOSTIC_FIELDS
    motion_speed_scale = CART_SPEED_SCALE

    def prepare_reader(self, rows):
        if getattr(self,'final_front_pose_config',None):
            targets,_=init.initialization_targets()
            targets=init.initialization_branch_targets(rows,{i:v for i,v in targets.items() if i in rows})
            recorded_front_targets(self.final_front_pose_config,targets,rows)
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
        self.base_profiles = dict(profiles)
        self.rotate_profiles = dict(profiles)
        # 只提高L2两半爪的设备速度天花板；J4保持初始化；主机仍逐点限速、检查跟随。
        for i in init.WHEEL_PAIRS['L2']:
            self.rotate_profiles[i] = math.ceil(profiles[i]*getattr(self,'rotate_speed_scale',1.))
        profiles = bounded_profiles(profiles,self.initial_rows)
        init.check_cancel(cancel)
        self.bus.group(112, 4, profiles)
        rows = self.read()
        if any(rows[i]['profile_velocity'] != profiles[i] for i in IDS):
            raise RuntimeError('推车速度配置回读不一致')
        self.current_profiles = dict(profiles)
        self.initial_rows = {i: dict(r, mode=rows[i]['mode']) for i, r in self.initial_rows.items()}
        return targets


    def select_stage_profiles(self, stage):
        """阶段切换时同步设备上限；张爪结束后的下一段恢复普通上限。

        只缩短主机曲线而不改设备Profile Velocity，电机仍会被原速度限住。
        主机时长与此处档位共用回读上限；只写变化项，并核对回读。
        """
        desired = stage_profiles(self.base_profiles,self.rotate_profiles,stage.kind,stage.leg,
                                 getattr(stage,'geometry_config',None) or {},self.initial_rows)
        changed = {i:v for i,v in desired.items() if self.current_profiles[i] != v}
        if not changed:
            return
        self.bus.group(112,4,changed)
        rows = self.read()
        if any(rows[i]['profile_velocity'] != v for i,v in changed.items()):
            raise RuntimeError('阶段速度配置回读不一致，停止执行')
        self.current_profiles = dict(desired)

    def send(self, targets):
        changed = {i: targets[i] for i in IDS if self.last_sent.get(i) != targets[i]}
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
    plan_method = 'whole_leg_fixed_radial_elbow'
    planning_text = '正在预检全部阶段逆解和设备限位'
    # 独立准备任务复用推车的控制与监测，但有自己的配置和轨迹。
    uses_rod_plan = True
    manual_commands = ()
    recover_packet_loss = True

    def follow_pacing(self, stage, errors):
        """返回共同时间倍率上限和指定轴更严格的下一步误差上限。"""
        return 1., {}

    def make_plan(self, initial):
        """预检当前L2顶部套杆流程，返回可逐阶段执行的计划。"""
        config = dict(self.config,_base_profiles=dict(self.io.base_profiles),
                      _rotate_profiles=dict(self.io.rotate_profiles))
        stages = build_plan(config,initial,self.io.initial_rows,self.model,
                            speed_scale=self.motion_speed_scale)
        if stages[-1].kind == 'encoder_move':
            self.done_text = f'{stages[-1].name} 已到位，保持力矩。卸力前先承托机身。'
        if 'push_speedup' in config:
            planned = sum(stage.duration for stage in stages)
            self.ready_text = (f'提速目标 {config["push_speedup"]:g}×，{len(stages)} 段计划 {planned:.1f} 秒'
                               '（不含停稳和人工等待）。' + self.ready_text)
            for n, stage in enumerate(stages):
                if '_min_gap_mm' in stage.geometry_config:
                    cfg = stage.geometry_config
                    stages[n-1].gate += (f' 本段最小模型间距 {cfg["_gap_legs"]} '
                                         f'{cfg["_min_gap_mm"]:.2f} mm，请核对实物间隙。')
        return stages

    @property
    def phase_tolerance_ticks(self):
        # 步态任务复用监控循环，保持其原4°；推车使用已设置的5°。
        degrees=ROD_OPEN_PHASE_TOLERANCE_DEG if self.task_name == '推车' else OPEN_PHASE_TOLERANCE_DEG
        return math.floor(degrees/TICK_DEG)

    def opening_follow_thresholds(self, stage, rows, targets):
        """跟随暂停/恢复的滞回门槛；步态子类可实现自己的开爪末段判据。"""
        return self.phase_tolerance_ticks-8,self.phase_tolerance_ticks-12

    def opening_candidate_limit(self, stage, rows, targets):
        return self.phase_tolerance_ticks-4

    def endpoint_ok(self, stage, rows):
        return self.endpoint_status(stage, rows)['ok']

    def continue_blocked(self, stage, rows):
        """人工确认期间仍会回读，任务可在继续前重新核对当前姿态。"""
        if stage.kind in ('support_transfer','trial_lift'):
            lift = self.lift_readback(stage, rows)
            if not lift['ok']:
                return dict(lift=lift, text=f'保持中。L1相对后轮模型高度差{lift["actual_mm"]:.2f} mm，'
                            f'目标{lift["target_mm"]:.2f} mm，超出±{lift["tolerance_mm"]:g} mm，禁止继续。')

    def lift_readback(self, stage, rows):
        """比较机身系相对高度，避免通用30 mm容差吞掉小幅试抬。无接触判定。"""
        q=self.model.angles({i:rows[i]['position'] for i in IDS})
        z=np.array([self.model.fk(k,p)[2] for k,p in enumerate(q)])
        actual=z[0]-z[2:].mean()
        target=stage.tcp_goal[0,2]-stage.tcp_goal[2:,2].mean()
        tolerance=min(1., stage.geometry_config['trial_lift_mm']/2.)
        return dict(actual_mm=float(actual),target_mm=float(target),tolerance_mm=tolerance,
                    ok=bool(abs(actual-target)<=tolerance))

    def endpoint_status(self, stage, rows):
        """实测编码器→模型TCP；还需方向/净空/相位合格，不代表真实接触。

        全部判据由同一轮回读计算。30 mm位置容差不能覆盖抓取几何失败。
        步态任务重写此方法，仍使用自身的TCP及朝向到位要求。
        """
        if stage.kind == 'rear_align' or stage.kind in ROLLING_KINDS:
            q=self.model.angles({i:rows[i]['position'] for i in IDS})
            goal=self.model.angles(stage.goal)
            errors=[(rear_heading(self.model,k,q[k])-rear_heading(self.model,k,goal[k])+180)%360-180
                    for k in (2,3)]
            ok=max(map(abs,errors))<=3.
            return dict(ok=ok,error_mm=None,heading_ok=ok,heading_deg=errors,capture_ok=True)
        if stage.tcp_goal is None:
            return dict(ok=True,error_mm=None,capture_ok=True)
        q=self.model.angles({i:rows[i]['position'] for i in IDS})
        tolerance=CART_TCP_TOLERANCE_MM
        if stage.kind in ('body','support_transfer','trial_lift','gather','pitch_trim'):
            actual=np.array([self.model.fk(k,q[k]) for k in range(4)])
            errors=np.linalg.norm(actual-stage.tcp_goal,axis=1)
            if (stage.geometry_config or {}).get('_l2_contact_hold'):
                errors=np.delete(errors,1)  # 持杆后L2模型误差不作为到位门槛。
            return dict(ok=bool(np.all(errors <= tolerance)),error_mm=float(max(errors)),
                        tolerance_mm=tolerance,capture_ok=True,errors_mm=errors.tolist(),
                        actual_mm=actual.tolist(),target_mm=stage.tcp_goal.tolist())
        c=stage.geometry_config or self.config
        point=self.model.fk(stage.leg,q[stage.leg])
        error=float(np.linalg.norm(point-stage.tcp_goal))
        geometry={}
        capture_ok=True
        if stage.kind in ('rod_top_lift','rod_top_traverse','rod_rotate'):
            clearance=top_rod_clearance(point,c,self.io.cfg.radius)
            geometry['rod_clearance_margin_mm']=clearance
            capture_ok=clearance >= 0.
        if stage.kind in ('rod_capture','rod_close'):
            geometry=capture_geometry(self.model,stage.leg,q[stage.leg],c,self.io.cfg.radius)
            compensation = c.get('_capture_j3_compensation_applied_deg',0.)
            j3_only=bool(c.get('_l1_j3_only_capture',False))
            geometry['j3_experimental_compensation_deg'] = compensation
            geometry['l1_empirical_j3_only']=j3_only
            geometry['model_capture_gate_enforced'] = not bool(compensation or j3_only)
            # 用户指定实机补偿：保留模型原始ok结果供记录，不将它伪称为套杆成功。
            capture_ok = bool(compensation or j3_only) or geometry['ok']
        if stage.kind in ('rod_rotate','rod_capture','rod_close'):
            left,right=tuple(init.WHEEL_PAIRS.values())[stage.leg]
            zero_left,zero_right=c['_top_initial_wheel_ticks']
            angle=((rows[left]['position']-zero_left)-(rows[right]['position']-zero_right))*TICK_DEG/2
            angle=math.radians(angle+self.model.claw_opening_zero_deg[stage.leg])
            direction=self.model.fk_pose(stage.leg,q[stage.leg])[:3,:3] @ np.array([math.cos(angle),math.sin(angle),0.])
            if c.get('rod_opening_mode') == 'measured_ticks':
                error_angle = abs((rows[left]['position']-rows[right]['position'])
                                  -(stage.goal[left]-stage.goal[right]))*TICK_DEG/2
                geometry['opening_reference'] = 'measured_encoder_targets'
                geometry['opening_measured_ticks'] = c['rod_opening_measured_ticks']
            else:
                aim=opening_target_direction(self.model,stage.leg,q[stage.leg],c)
                error_angle=math.degrees(math.acos(np.clip(float(direction@aim),-1.,1.)))
                geometry['opening_forward_tilt_deg']=c['rod_opening_forward_tilt_deg']
            geometry['opening_target_error_deg']=error_angle
            capture_ok=capture_ok and error_angle <= c['rod_top_direction_tolerance_deg']
            if stage.kind in ('rod_rotate','rod_close') or c.get('rod_opening_mode') == 'measured_ticks':
                phase=abs(rows[left]['position']+rows[right]['position']-stage.goal[left]-stage.goal[right])
                geometry['phase_error_tick']=phase
                capture_ok=capture_ok and phase <= 16
        return dict(ok=error <= tolerance and capture_ok,error_mm=error,tolerance_mm=tolerance,
                    actual_mm=point.tolist(),target_mm=np.asarray(stage.tcp_goal).tolist(),
                    capture_ok=capture_ok,grasp_geometry=geometry)

    def __init__(self, config, port=init.DEFAULT_PORT, baud=1000000):
        self.config = dict(config)
        self.terminal_state = 'done'
        if self.task_name == '推车' and self.uses_rod_plan:
            self.opening_limits_by_leg = dict(CART_OPENING_LIMITS_DEG)
            self.ready_text = '全流程预检完成；点击开始后准备及L2连续执行，并自动进入L1。请核对实物摆位与支撑。'
            self.done_text = ('L1/L2合爪目标到位，24台保持；请确认实际双爪抓持，不自动推行。'
                              if config.get('l1_grasp_enabled',False) else
                              'L2顶部合爪目标到位，其他三腿支撑，24台保持；请确认实际夹持，不自动推行。')
            if config.get('l1_grasp_enabled') and config.get('final_front_pose_file'):
                self.done_text='前腿全部轴已到最后一次实测姿态目标，超限轴取设备限位边界，24台保持。'
            validate_config(self.config)
            if config.get('staged_support'):
                self.ready_text='分段预检通过。确认防倾支撑、车把固定和实际摆位。开始后执行至L2合爪并暂停。'
                self.done_text=('后轮试推指令完成，实际位移未测量。' if config['push_distance_mm'] else
                                '双爪保持，后轮试推未启用。')+'24台保持，卸力前先承托机身。'
            if config.get('upright_grasp'):
                self.ready_text='直立搭杆预检通过。核对车把和防倾承托。开始后执行至L2张爪，确认后再搭杆。'
                self.done_text=('双爪直立承重目标到位，24台保持。请先承托机身再卸力。'
                                if config['l1_grasp_enabled'] else
                                '支撑转移目标到位，保持力矩。请核对L2抓持和实际支撑，卸力前先承托机身。')
            self.motion_speed_scale = config['motion_speed_scale']
        self.events, self.commands = queue.Queue(), queue.Queue()
        self.stop = threading.Event()
        self.last_ui = time.monotonic()
        self.model = Kinematics()
        self.io = CartHardware(replace(settings(), wheel_speed=REAR_SPEED*self.motion_speed_scale,
                                      steer_speed=JOINT_SPEED*self.motion_speed_scale), port, baud)
        self.io.motion_speed_scale = self.motion_speed_scale
        if self.task_name == '推车' and self.uses_rod_plan:
            self.io.final_front_pose_config=dict(self.config)
            initialization_scale = config.get('initialization_speed_scale', 1.)
            self.io.rotate_speed_scale = config['rod_top_rotate_speed_scale']
            self.io.pre_l1_speed_scale = config.get('pre_l1_speed_scale',1.)
            self.io.initialization_speed = init.INITIALIZE_SPEED_DEG_S*initialization_scale
            self.io.initialization_wheel_speed = init.WHEEL_SPEED_DEG_S*initialization_scale
            self.io.initialization_speed_limit = 10.*initialization_scale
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
        if kind == 'state' and self.recover_packet_loss and not values['state'].startswith('link_'):
            self.task_state = values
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
        contact_hold = bool(stage and (stage.geometry_config or {}).get('_l2_contact_hold'))
        for i in IDS:
            r = rows[i]
            expected_torque = 1
            if r['torque'] != expected_torque or r['error'] or r['mode'] != self.io.operating_modes[i] or r['drive'] or r['watchdog'] != 50:
                raise RuntimeError(f'ID{i}状态异常：期望mode={self.io.operating_modes[i]}，'
                                   f'实测mode={r["mode"]}、torque={r["torque"]}、'
                                   f'error={r["error"]}、drive={r["drive"]}、watchdog={r["watchdog"]}')
            lo, hi = init.initialization_bounds(i, self.io.initial_rows[i])
            if not lo-8 <= r['position'] <= hi+8:
                raise RuntimeError(f'ID{i}实测位置超出本次设备坐标限位')
            if contact_hold and i in (*init.LEGS['L2'],*init.WHEEL_PAIRS['L2']):
                continue  # 持杆受力阶段只记录L2位置残差，设备状态及实测限位已检查。
            if abs(r['position']-targets[i]) > (FOLLOW_HARD_ERROR_TICKS if stage and i in stage.active
                                               else CART_POSITION_TOLERANCE_TICKS):
                raise RuntimeError(f'ID{i}偏离当前{self.task_name}目标：目标{targets[i]}，实测{r["position"]}')
        for leg, (left, right) in init.WHEEL_PAIRS.items():
            if contact_hold and leg == 'L2':
                continue
            actual = rows[left]['position']+rows[right]['position']-initial[left]-initial[right]
            expected = targets[left]+targets[right]-initial[left]-initial[right]
            # 张开后的接入、保持和推车沿用开爪容差，避免换阶段回落到16 tick。
            # 闭合轮爪（含步态）的原有相位保护仍独立保留。
            closing = stage is not None and stage.kind in ('close', 'rod_close') and stage.leg == tuple(init.WHEEL_PAIRS).index(leg)
            if stage is not None and stage.kind == 'encoder_move':
                closing = leg in stage.geometry_config['_encoder_closing_legs']
            rotating = (stage is not None and stage.kind == 'rod_rotate'
                        and stage.leg == tuple(init.WHEEL_PAIRS).index(leg))
            tolerance = self.phase_tolerance_ticks if expected != 0 or closing or rotating else 16
            # Counter-rotation has zero commanded opening but transient differential lag.
            # Endpoint checks still require the original closed-phase accuracy before holding.
            margin = self.phase_tolerance_ticks if rotating else 16
            if not -margin <= actual <= getattr(self, 'opening_limits_by_leg', {}).get(leg, getattr(self, 'max_opening_deg', 60.))/TICK_DEG+margin or abs(actual-expected) > tolerance:
                raise RuntimeError(f'{leg}{self.task_name}开合相位异常：实测{actual*TICK_DEG:.2f}°，目标{expected*TICK_DEG:.2f}°；'
                                   f'误差{abs(actual-expected)} tick，当前容差{tolerance} tick，边界余量{margin} tick')

    def run(self):
        # 唯一的实机执行线程：初始化→读设备状态→规划→等待用户开始→逐段执行。
        # elapsed是“已允许推进的轨迹时间”，不一定等于墙钟时间：关节跟不上或
        # 回读变慢时会暂停/降速推进。不要改成按总耗时强行跳到下一段目标。
        # waiting表示阶段暂停，不表示卸力；24台仍持续回读并保持已有目标。
        log = None
        joint_log = None
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            stem = self.output_dir / f'hardware_{time.time_ns()}'
            self.event_log = AsyncTextLog(stem.with_suffix('.events.log'))
            paused = False
            lead_guard = LeadGuard()
            boost = self.config.get('push_speedup', 1.)
            stage_started = None
            motion_seconds = 0.
            completed_pushes = 0
            self.emit('state', state='initializing', text=f'{self.task_name}模式：J1～J3设Position=3，J4/轮爪设Extended Position=4；回读确认后初始化')
            initial = targets = self.io.initialize(self)
            mode_rows = self.io.read()
            config_key = getattr(self, 'config_key', 'cart' if self.task_name == '推车' else 'gait')
            self.emit('configuration', **{config_key: self.config}, initial_targets=initial,
                      kinematics_model_id=self.model.model_id,
                      encoder_joint_sign=self.model.encoder_sign.tolist(),
                      tool_rotation_matrix=self.model.tool_rotation.tolist(),
                      initial_tcp_poses=[self.model.fk_pose(k, q).tolist()
                                         for k, q in enumerate(self.model.angles(initial))],
                      expected_modes=self.io.operating_modes,
                      motion_speed_scale=self.motion_speed_scale,
                      high_rotation_speed_scale=getattr(self.io,'rotate_speed_scale',1.),
                      pre_l1_speed_scale=getattr(self.io,'pre_l1_speed_scale',1.),
                      logging_backend='bounded_async',
                      log_s_meaning='diagnostics_serialization_and_enqueue',
                      motion_limits=dict(joint_speed_deg_s=JOINT_SPEED*self.motion_speed_scale,
                                         joint_accel_deg_s2=JOINT_ACCEL*self.motion_speed_scale**2,
                                         half_speed_deg_s=HALF_SPEED*self.motion_speed_scale,
                                         rear_speed_deg_s=REAR_SPEED*self.motion_speed_scale,
                                         push_speed_deg_s=self.config.get('roll_speed_deg_s',
                                             REAR_SPEED*min(1.,self.motion_speed_scale)*PUSH_SPEED_SCALE
                                             if self.uses_rod_plan or self.config.get('push_distance_mm') else 0.)),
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
                      device_velocity_limits={i: r['velocity_limit'] for i, r in self.io.initial_rows.items()},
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
            self.emit('state', state='planning', text='初始化完成，J1～J3模式3、J4/轮爪模式4已回读确认，24舵机保持。'+self.planning_text)
            stages, stage, index = None, None, -1
            waiting, elapsed, scale, settled = True, 0., 0., 0
            catch_since, best, progress, settling_since = None, None, None, None
            phase_best, phase_progress = 0, 0.
            catch_settled = 0
            cycle_guard = CartCycleGuard()
            packet_hold = None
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
                try:
                    rows = self.io.read()
                except StatusPacketLoss:
                    if not self.recover_packet_loss or (packet_hold and packet_hold.token is None):
                        raise
                    packet_hold = PacketHold(self.task_state)
                    scale, settled, catch_settled = 0., 0, 0
                    catch_since = settling_since = None
                    rows = packet_hold.retry(self, targets, last)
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
                holding = waiting or paused or packet_hold is not None
                joint_log.record(self.last_joints, now, self.last_feedback['stage'], elapsed,
                                 holding, catch_since is not None)
                writer.writerow([now, stage.name if stage else '', elapsed, holding,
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
                self.check(rows, targets, initial, stage)
                cycle_ready = True
                if packet_hold is not None or (stage is not None and not waiting):
                    was_holding = cycle_guard.holding
                    interval = max(dt, self.last_timing['feedback_age_s'])
                    cycle_ready = cycle_guard.observe(now, interval)
                    if packet_hold is not None:
                        # 继续完整回读、写日志和刷新界面。确认当轮也不发目标、不消耗原阶段的确认。
                        self.emit('telemetry', enabled=sum(r['torque'] == 1 for r in rows.values()),
                                  progress=elapsed/stage.duration if stage else 0.,
                                  joints=self.last_joints, monotonic_s=now)
                        if packet_hold.observe(self, rows, targets, stage, interval <= CYCLE_PAUSE_SECONDS):
                            packet_hold = None
                        self.stop.wait(max(0., PERIOD-(time.monotonic()-begin)))
                        continue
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
                    self.emit('plan', branch_selection=self.plan_method,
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
                if (stage is not None and stage.kind in ROLLING_KINDS and not waiting and not paused
                        and not self.endpoint_ok(stage,rows)):
                    paused=True
                    scale,settled=0.,0
                    self.emit('state',state='paused',stage_kind=stage.kind,text='后轮方向偏差超过3°，已暂停推车。承托机身并检查轮向。')
                if command == 'pause' and stage is not None and not waiting:
                    paused = True
                    scale, settled = 0., 0
                    self.emit('state', state='paused', stage_kind=stage.kind, text='已暂停发新目标，仍保持力矩并监测。先承托机身，确认稳定后才可恢复本段。')
                elif command == 'resume' and paused:
                    if lead_guard.axis is not None and (catch_since is not None
                                                        or not lead_guard.can_resume(rows, targets)):
                        self.emit('state', state='paused', stage_kind=stage.kind,
                                  text=f'等待ID{lead_guard.axis}误差≤{lead_guard.resume_limit} tick并停稳。'
                                       '请检查外部承托和卡阻。')
                    elif stage.kind in ROLLING_KINDS and not self.endpoint_ok(stage,rows):
                        self.emit('state',state='paused',stage_kind=stage.kind,text='后轮方向偏差仍超过3°，禁止恢复推车。')
                    else:
                        paused = False
                        lead_guard = LeadGuard()
                        catch_since = settling_since = None
                        scale, dt, settled = 0., 0., 0
                        self.emit('state', state='moving', stage_kind=stage.kind, text='恢复本段 · '+stage.name)
                if command == 'continue' and waiting and stage:
                    blocked = self.continue_blocked(stage, rows)
                    if blocked:
                        command=None
                        self.emit('state', state='waiting', stage_kind=stage.kind, stage_leg=stage.leg, **blocked)
                next_stage=None
                if command in self.manual_commands and stage and (waiting or paused):
                    # 只能接续当前已发出的目标。暂停中的推车段可能只执行了一部分。
                    try:
                        batch = self.manual_plan(command, stage, targets, rows, paused)
                        if not batch or batch[0].sample(0.) != targets:
                            raise ValueError('新动作起点与当前保持目标不一致')
                    except ValueError as exc:
                        self.emit('state', state='paused' if paused else 'done', stage_kind=stage.kind,
                                  text=f'保持当前目标，未执行切换。{exc}')
                    else:
                        self.emit('manual_plan', command=command, start=targets,
                                  stages=[dict(name=s.name, seconds=s.duration, goal_ticks=s.goal) for s in batch])
                        stages, index, next_stage = batch, 0, batch[0]
                        paused = waiting = False
                    command = None
                if stages is not None and waiting:
                    upcoming=stages[index+1] if index+1<len(stages) else None
                    if (command=='push' and stage and stage.kind in ('rear_align','rear_push')):
                        if not self.endpoint_ok(stage,rows) or any(abs(r['velocity'])>1 for r in rows.values()):
                            self.emit('state',state='push_ready',text='轮向偏差超过3°或尚未停稳，保持并禁止本次推车。')
                        else:
                            try:
                                next_stage=next_push(stages[-1],targets,self.io.initial_rows,completed_pushes+1)
                            except ValueError as exc:
                                self.emit('state',state='push_ready',text=str(exc))
                            else:
                                index=len(stages)-1
                                self.emit('push_command',number=completed_pushes+1,goal_ticks=next_stage.goal)
                    elif upcoming and command==('align' if upcoming.kind=='rear_align' else 'continue') and upcoming.kind!='rear_push':
                        index+=1
                        next_stage=upcoming
                if next_stage is not None:
                    stage = next_stage
                    lead_guard = LeadGuard()
                    self.io.select_stage_profiles(stage)
                    waiting, elapsed, scale, settled = False, 0., 0., 0
                    catch_since = settling_since = None
                    self.emit('state', state='moving', stage_kind=stage.kind, text=stage.name)
                    stage_started = time.monotonic()
                    dt = 0.
                # 主动限步保持期间仍运行原有跟随超时保护，但不再发送运动目标。
                if stage is not None and not waiting and (not paused or lead_guard.axis is not None) and cycle_ready:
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
                                    if opening_pairs(stage) else ''))
                        self.snapshot_joints('开始等待跟随')
                    if catch_since is not None:
                        for i, error in errors.items():
                            if error <= follow_resume_tolerance(i) or error <= best[i]-2:
                                best[i], progress[i] = error, now
                            elif now-progress[i] > 10:
                                raise RuntimeError(f'ID{i}{self.task_name}阶段保持目标10秒仍未收敛：{error} tick'
                                                   f'（中途恢复须≤{follow_resume_tolerance(i)} tick）')
                        if opening_pairs(stage):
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
                            self.emit('notice', text=('跟随误差已回落，仍暂停保持，等待人工确认。' if paused else
                                                      '跟随误差连续三轮满足恢复条件，从零时间倍率继续；阶段终点仍单独检查'),
                                      opening_phase_error_ticks=phase_error,
                                      opening_phase_resume_ticks=phase_resume)
                            self.snapshot_joints('满足中途恢复条件')
                        elif now-catch_since > 30:
                            raise RuntimeError(f'{self.task_name}阶段跟随等待超时')
                    if catch_since is None and not paused and elapsed < stage.duration:
                        pace, lead_limits = self.follow_pacing(stage, errors)
                        # 半数加速度留给时间倍率恢复；反馈冻结不承诺连续加速度。
                        new_scale = min(1., scale+dt*JOINT_ACCEL*self.motion_speed_scale*boost/(2*JOINT_SPEED))
                        if boost > 1. and elapsed == 0.:
                            # 重定时曲线本身由零速起步。中途暂停和通信恢复仍从零倍率恢复。
                            new_scale = 1.
                        new_scale = min(new_scale, pace)
                        proposed = min(stage.duration, elapsed+dt*min(pace, (scale+new_scale)/2))
                        candidate = stage.sample(proposed)
                        if boost > 1. or lead_limits:
                            # 保留整组最大可跟随步长，避免某一轴超前时全段反复停下重启。
                            phase_limit = self.opening_candidate_limit(stage,rows,targets)
                            def within_lead(point):
                                return (all(abs(point[i]-rows[i]['position']) <= lead_limits.get(i, FOLLOW_LEAD_TICKS)
                                            for i in stage.active)
                                        and opening_phase_error(stage,rows,point) <= phase_limit)
                            if not within_lead(candidate):
                                lo, hi = elapsed, proposed
                                for _ in range(7):
                                    mid = (lo+hi)/2
                                    if within_lead(stage.sample(mid)):
                                        lo = mid
                                    else:
                                        hi = mid
                                new_scale *= (lo-elapsed)/max(proposed-elapsed, 1e-12)
                                proposed, candidate = lo, stage.sample(lo)
                        elif 'trial_speed' in self.config:
                            # 长读周期下缩短全机共同步长，仍须通过下方逐轴及相位检查。
                            for _ in range(6):
                                if (all(abs(candidate[i]-rows[i]['position']) <= FOLLOW_LEAD_TICKS for i in stage.active)
                                        and opening_phase_error(stage,rows,candidate) <= self.opening_candidate_limit(stage,rows,targets)):
                                    break
                                proposed = (elapsed+proposed)/2
                                new_scale *= .5
                                candidate = stage.sample(proposed)
                        if lead_limits and lead_guard.observe(now, lead_limits, errors, targets, candidate, stage.goal):
                            paused = True
                            scale, settled = 0., 0
                            self.emit('state', state='paused', stage_kind=stage.kind,
                                      text=f'ID{lead_guard.axis}跟随余量不足，四腿已保持，未到终点。'
                                           f'检查承托与卡阻，误差≤{lead_guard.resume_limit} tick并停稳后确认恢复。')
                        if (paused or any(abs(candidate[i]-rows[i]['position']) > lead_limits.get(i, FOLLOW_LEAD_TICKS)
                                          for i in stage.active)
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
                                   CART_POSITION_TOLERANCE_TICKS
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
                        if 'heading_limits_deg' in endpoint:
                            detail += '，' + '，'.join(
                                f'L{k}方向误差{abs(error):.2f}°（≤{limit:g}°）'
                                for k, (error, limit) in enumerate(zip(endpoint['heading_deg'], endpoint['heading_limits_deg']), 3))
                        elif 'heading_ok' in endpoint:
                            detail += (f'；轮爪朝向最大偏差{max(map(abs, endpoint["heading_deg"])):.2f}°'
                                       f'（要求≤{endpoint.get("heading_tolerance_deg", 3.):g}°）')
                        if endpoint.get('transfer_z_error_mm') is not None:
                            detail += (f'，后腿轮心模型高度误差{endpoint["transfer_z_error_mm"]:.2f} mm'
                                       f'（≤{endpoint["transfer_z_limit_mm"]:g} mm）')
                        if not endpoint['capture_ok']:
                            detail += '；接入几何条件未满足'
                        if settled >= 3:
                            self.snapshot_joints('阶段到位：'+stage.name)
                            if 'push_speedup' in self.config and stage_started is not None:
                                seconds = time.monotonic()-stage_started
                                motion_seconds += seconds
                                self.emit('notice', text=f'第{index+1}段实耗 {seconds:.2f} 秒，累计 {motion_seconds:.2f} 秒（含跟随和停稳）',
                                          step=index+1, motion_s=seconds, total_motion_s=motion_seconds,
                                          planned_s=stage.duration)
                            if stage.kind=='rear_push':
                                waiting=True
                                completed_pushes+=1
                                total=completed_pushes*self.config['push_distance_mm']
                                self.emit('state',state='push_ready',stage_kind=stage.kind,completed_pushes=completed_pushes,
                                          commanded_mm=total,
                                          text=f'已完成{completed_pushes}段，累计指令{total:g} mm，实际位移未测。保持中，确认稳定后可再次推车。')
                            elif stage.kind=='rear_align':
                                waiting=True
                                self.emit('state',state='push_ready',text=stage.gate)
                            elif index+1<len(stages) and stages[index+1].kind=='rear_align':
                                waiting=True
                                self.emit('state',state='align_ready',text='前腿姿态到位。确认双爪抓稳、机身无前倾且后轮接地，再点击后轮对正。')
                            elif stage.gate or index == len(stages)-1:
                                waiting = True
                                gate=stage.gate
                                geometry = endpoint.get('grasp_geometry', {})
                                if geometry.get('model_capture_gate_enforced') is False and not geometry.get('ok'):
                                    gate = '模型套杆条件未满足，请现场核实。' + gate
                                if stage.kind in ('support_transfer','trial_lift'):
                                    lift=self.lift_readback(stage,rows)
                                    gate=f'L1相对后轮模型高度差{lift["actual_mm"]:.2f} mm，未测离地。'+gate
                                self.emit('state', state=getattr(self,'terminal_state','done') if index == len(stages)-1 else 'waiting',
                                          stage_kind=stage.kind, stage_leg=stage.leg, grasp_geometry=geometry,
                                          text=gate if index < len(stages)-1 else
                                          self.done_text)
                            else:
                                index += 1
                                stage = stages[index]
                                self.io.select_stage_profiles(stage)
                                elapsed, scale, settled = 0., 0., 0
                                catch_since = settling_since = None
                                self.emit('state', state='moving', stage_kind=stage.kind, text=stage.name)
                                stage_started = time.monotonic()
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
