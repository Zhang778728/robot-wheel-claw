"""推车实机任务：共享MDH/初始化/通信，L2自动接杆、先左移转腕、L1抬臂前移。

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
                         derivative_max, TRACE_FIELDS, DIAGNOSTIC_FIELDS)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'matlab_sim/output/cart_push'
IDS = init.ALL_IDS
CART_OPERATING_MODES = {i: (3 if i in init.POSITION_MODE_IDS else 4) for i in IDS}
JOINT_SPEED = 3.0
JOINT_ACCEL = 1.0
HALF_SPEED = 1.374
REAR_SPEED = 2.0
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


def opening_phase_error(stage, rows, targets):
    """开合两侧误差之和；滚动阶段继续使用原有独立相位保护。"""
    if stage is None or stage.kind not in ('open', 'close', 'rod_close', 'rod_rotate'):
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


def cart_defaults():
    """读取唯一的L2顶部抓杆配置；GUI编辑不写回默认文件，导入不连接设备。"""
    c = json.loads((ROOT / 'matlab_sim/data/cart_geometry.json').read_text(encoding='utf-8-sig'))
    shared = json.loads((ROOT / 'matlab_sim/data/four_leg_mdh.json').read_text(encoding='utf-8-sig'))
    # 名义地面用于准备动作；杆高度另用实测机身原点高度换算。
    c['ground_z_mm'] = -(shared['mdh_a_mm'][2]+shared['mdh_d_mm'][3]+shared['tool_translation_mm'][2]+shared['planar_motion']['wheel_radius_mm'])
    return c


def validate_config(c):
    """连接设备前检查输入；范围不是实机安全证明，完整路径还须用回读限位预检。"""
    ranges = dict(near_handle_x_mm=(1,1500),center_y_mm=(-1000,1000),
                  handle_axis_height_mm=(1,1500),width_mm=(1,1000),handle_usable_length_mm=(1,1000),
                  handle_diameter_mm=(1,100),rod_body_origin_height_after_prepare_mm=(1,1500),
                  rod_z_compensation_mm=(0,70),body_lower_mm=(1,60),body_back_mm=(0,80),
                  body_right_mm=(0,80),body_speed_mm_s=(.5,20),motion_speed_scale=(.1,4),
                  rod_balance_extra_back_mm=(0,20),rod_balance_extra_right_mm=(0,30),
                  rod_balance_speed_mm_s=(.5,12),rod_capture_speed_scale=(.1,2),
                  rod_l2_j1_finish_fraction=(.6,1),tcp_speed_mm_s=(1,20),
                  rod_top_clearance_mm=(75,120),rod_top_retreat_mm=(60,180),
                  rod_top_capture_offset_mm=(5,45),rod_top_grip_y_offset_mm=(-100,100),
                  rod_top_capture_x_offset_mm=(-20,20),
                  rod_top_side_offset_mm=(100,260),rod_top_direction_tolerance_deg=(1,15),
                  rod_top_rotate_speed_scale=(1,5),rod_opening_forward_tilt_deg=(0,45))
    for key,(lo,hi) in ranges.items():
        value=c.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'{key}须在{lo}～{hi}范围内')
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
    for key, high in (('l1_extra_z_mm',70),('l1_body_left_mm',30),('l1_body_forward_mm',20),('l2_support_j4_deg',10),
                      ('l1_lift_retract_mm',30),('l1_lift_inward_mm',30),('l1_lift_gather_height_mm',40),('l1_capture_j3_deg',30),
                      ('l1_vertical_until_height_mm',800),('l1_lift_max_forward_mm',300)):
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

    def sample(self, elapsed):
        u = float(np.clip(elapsed/self.duration, 0, 1))
        return {i: int(round(float(self.curves[k](u)))) for k, i in enumerate(IDS)}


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


def measured_opening_targets(c, initial, rows):
    """实测姿态映射到本次初始化整圈分支；不改变物理方向或开合相位。"""
    targets = {i:c['rod_opening_measured_ticks'][str(i)] for i in (10,11)}
    for i in targets:
        if rows[i].get('offset') != c['rod_opening_measured_offsets'][str(i)]:
            raise ValueError(f'ID{i} Homing Offset与实测张开记录不一致，拒绝套用编码器目标')
        reference = c.get('rod_opening_reference_closed_ticks')
        if reference is not None:
            shift = initial[i]-reference[str(i)]
            if shift % 4096:
                raise ValueError(f'ID{i}初始化闭合基准与实测记录不是整圈等效，需重新标定张开姿态')
            targets[i] += shift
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
    extra = pre_l1_stage_speed_scale(config)
    return bounded_profiles({i:value*extra for i,value in source.items()},rows)


def pre_l1_stage_speed_scale(config):
    """只加速初始化后的准备及L2阶段，L1抬起及之后恢复原速度。"""
    return 1. if config.get('_l1_grasp_stage',False) else config.get('pre_l1_speed_scale',1.)


def right_grasp_config(c, initial, held):
    """L1沿用L2动作参数，半爪目标随后按镜像方向和本腿零位换算。"""
    result = dict(c)
    for key in ('_capture_start_q','_capture_end_q','_capture_nominal_q'):
        result.pop(key,None)
    result.update(_l1_grasp_stage=True,_l2_contact_hold=True,rod_opening_mode='model',rod_capture_mode='j3_dominant',
                  _capture_j3_compensation_applied_deg=0.,
                  rod_top_rotate_speed_scale=c['rod_top_rotate_speed_scale'],rod_opening_forward_tilt_deg=c['rod_opening_forward_tilt_deg'])
    # 额外50 mm只加在L1抬腿/绕行高点，接杆终点沿用原Z补偿。
    left,right = init.WHEEL_PAIRS['L1']
    result['_top_initial_wheel_ticks'] = [initial[left],initial[right]]
    result['_held_l2_targets'] = {str(i):held[i] for i in (*init.LEGS['L2'],*init.WHEEL_PAIRS['L2'])}
    return result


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


def leg_pair_clearance(model, q, first, second, wheel_radius):
    """复用同一连杆/轮爪包络，检查向后收臂时L1与后腿的间距。"""
    left,right=model.joint_centers(first,q[first]),model.joint_centers(second,q[second])
    # 每腿4个连杆胶囊，另加轮心处退化线段作为轮爪球。
    a,b=np.vstack((left[:-1],left[-1])),np.vstack((left[1:],left[-1]))
    c,d=np.vstack((right[:-1],right[-1])),np.vstack((right[1:],right[-1]))
    radii=np.array([25.,25.,25.,25.,wheel_radius])
    distance=segment_distances(a[:,None,:],b[:,None,:],c[None,:,:],d[None,:,:])
    return float(np.min(distance-radii[:,None]-radii[None,:]))


def smooth_fraction(value):
    u=np.clip(np.asarray(value,dtype=float),0.,1.)
    return 35*u**4-84*u**5+70*u**6-20*u**7


def l1_body_displacement(config, fraction):
    """抬L1时全程前移，后半程随后腿伸展升高；返回机身平移XYZ。"""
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


def rear_support_pose(model, leg, start, fraction, config):
    """先把J1转到机身±Y，再将J3展至机械0°，J2配合保持轮心世界高度。

    J1定义为phi-q1：L3目标机身-Y，L4目标+Y，不是各腿局部坐标的Y。
    轮心XY会随J1扫弧移动，不能同时声称后轮世界X固定；接地需要允许移动。
    后半程根据两段臂竖直投影解J2，避免只将J3硬拉直导致轮子悬空/压地。
    """
    turn=float(smooth_fraction(2*fraction))
    stretch=float(smooth_fraction(2*fraction-1))
    yaw=-90. if leg==2 else 90.
    j1=(model.phi[leg]-yaw+180.)%360.-180.
    j1+=360.*round((start[0]-j1)/360.)
    pose=np.array(start,dtype=float,copy=True)
    pose[0]+=(j1-start[0])*turn
    pose[2]=start[2]*(1-stretch)
    height=-model.fk(leg,start)[2]+l1_body_displacement(config,fraction)[2]
    bend=np.deg2rad(pose[2])
    radius=math.hypot(model.a2+model.length*math.cos(bend),model.length*math.sin(bend))
    if height>radius+1e-8 or height < -radius-1e-8:
        raise ValueError(f'L{leg+1}伸展中无法保持接地高度')
    delta=math.atan2(model.length*math.sin(bend),model.a2+model.length*math.cos(bend))
    initial_bend=np.deg2rad(start[2])
    initial_delta=math.atan2(model.length*math.sin(initial_bend),model.a2+model.length*math.cos(initial_bend))
    sign=1. if np.deg2rad(start[1])+initial_delta>=0 else -1.
    pose[1]=np.rad2deg(sign*math.acos(np.clip(height/radius,-1.,1.))-delta)
    return pose


def l1_lift_metrics(model, pose, fraction, config, origin):
    """统一计算前伸和估算离地高度；前伸包含机身同时前移的贡献。

    55 cm不是传感器触发：模型轮心Z + 当前原点离地 - 实验Z补偿。
    50 mm额外高点补偿已包含在轨迹终点，不能在这里再加一次。
    """
    point=model.fk(0,pose)
    frame=l1_config_at(config,fraction)
    forward=point[0]+l1_body_displacement(config,fraction)[0]-origin[0]
    height=point[2]+frame['rod_body_origin_height_after_prepare_mm']-config['rod_z_compensation_mm']
    return point,frame,float(forward),float(height)


def compact_lift_candidates(model, start, high, branch, lower, upper, config, current, support_paths, radius):
    """先内收上抬，再用折肘路线接近高点；整段结束后直接张爪。

    用户允许55 cm之前必要的外绕，但前伸120 mm是硬约束。候选比较所有
    L1关节轴心/轮心距机身原点的水平距离峰值，优先避免手臂大幅向前展开。
    这不是质量加权的力矩/质心计算，也不代表全局最优或实物不会倾倒。
    候选中的机械角是折肘途经姿态，不是绕过限位的编码器指令。每次均按
    本次设备限位、移动的机身/杆、L2包络检查；最终量化轨迹由append复查。
    """
    origin=model.fk(0,start)
    gather=origin+np.array([-config['l1_lift_retract_mm'],config['l1_lift_inward_mm'],
                           config['l1_lift_gather_height_mm']])
    first=model.ik_path(0,origin+smooth_fraction(np.linspace(0.,1.,101))[:,None]*(gather-origin),
                        start,lower,upper)
    ends=dict(model.ik_candidates(0,high,start,lower,upper))
    if branch not in ends:
        return
    end=ends[branch]
    base=model.angles(current)
    def make_path(waypoints):
        result=[first]
        blend=smooth_fraction(np.linspace(0.,1.,81))[1:,None]
        for a,b in zip(waypoints,waypoints[1:]):
            result.append(a+blend*(b-a))
        return np.vstack(result)  # 501点，与支撑腿进度一一对应；不增加人工阶段。
    def inspect(path, indices):
        peak,early_forward,outward=0.,0.,0.
        for n in indices:
            pose=path[n]
            if np.any(pose<lower) or np.any(pose>upper):
                return None
            point,frame,forward,height=l1_lift_metrics(model,pose,n/500.,config,origin)
            # 为编码器量化留1 mm前伸余量；append仍以用户120 mm复查。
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
    # J3保持正向折叠到高位，再换到最终接杆分支；J1可向后外侧转，减少
    # 轮心向车架的前伸。这里不把“缩短水平力臂”误写成“完全不向外移动”。
    for yaw in (85.,90.,92.):
        for fold in (83.,88.):
            for shoulder in (-166.,-180.,-190.):
                for turn in ((76.,-163.,22.),(76.,-180.,23.)):
                    waypoints=np.array([first[-1],[yaw,-106.,fold,start[3]],
                                        [yaw,shoulder,fold,start[3]],[*turn,start[3]],
                                        [12.,-135.,-40.,start[3]],end])
                    if np.any(waypoints<lower) or np.any(waypoints>upper):
                        continue
                    path=make_path(waypoints)
                    metrics=inspect(path,range(0,501,10))
                    if metrics is not None:
                        candidates.append((metrics[0],metrics[2],path,waypoints))
    candidates.sort(key=lambda item:item[:2])
    for _,_,path,waypoints in candidates:
        metrics=inspect(path,range(501))
        if metrics is None:
            continue
        peak,forward,outward=metrics
        yield path,end,high,dict(_l1_gather_start_mm=origin.tolist(),
                                _l1_gather_target_mm=gather.tolist(),_l1_gather_fraction=.2,
                                _l1_fold_waypoints_deg=waypoints.tolist(),
                                _l1_lift_height_ceiling_mm=float(high[2]+1.),
                                _l1_lift_peak_horizontal_mm=peak,
                                _l1_early_forward_max_mm=forward,
                                _l1_early_outward_mm=outward)


def build_plan(c, initial, rows, model, *, speed_scale=None):
    """用实机回读限位预检全部阶段；不读取MATLAB仿真限位，不访问串口。"""
    # 这里只生成计划，不发运动指令。initial是此次初始化完成后的tick，
    # rows包含此次设备限位；返回Stage列表，执行由Controller.run负责。
    validate_config(c)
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
    aimed_legs = set()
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
        # 上段终点已经量化。将起点1～2 tick的差分平滑衰减到0，而不是只改
        # 第一个采样点；单点硬改会制造很大的局部加速度，导致整段被迫变慢。
        u = np.linspace(0., 1., len(samples))
        correction = {i:current[i]-samples[0][i] for i in IDS}
        for at,sample in zip(u,samples):
            fade = 1-(35*at**4-84*at**5+70*at**6-20*at**7)
            for i in IDS:
                sample[i] += correction[i]*fade
        values = np.array([[sample[i] for i in IDS] for sample in samples], dtype=float)
        curves, duration = [], max(1., minimum)
        for j, i in enumerate(IDS):
            slopes = PchipInterpolator(u, values[:, j]).derivative()(u)
            slopes[0] = slopes[-1] = 0.
            spline = CubicHermiteSpline(u, values[:, j], slopes)
            curves.append(spline)
            speed = (HALF_SPEED if kind in ('rod_close','rod_rotate') else REAR_SPEED) if i in init.WHEEL_IDS else JOINT_SPEED
            duration = max(duration, derivative_max(spline, 1)*TICK_DEG/speed,
                           math.sqrt(derivative_max(spline, 2)*TICK_DEG/(JOINT_ACCEL*.5)))
        stage_scale = min(speed_scale,c['rod_capture_speed_scale']) if kind == 'rod_capture' else speed_scale
        # 仅杆上方转开口/张爪缩短到原时长的1/5，其他阶段不乘该倍率。
        if kind == 'rod_rotate':
            stage_scale *= c['rod_top_rotate_speed_scale']
        stage_scale *= pre_l1_stage_speed_scale(c)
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
        # L2已经实机验证，前段自动衔接；保留内部路径和到位检查，不再逐段弹确认。
        if c.get('auto_l2_sequence',False) and not c.get('_l1_grasp_stage',False):
            gate = ''
        if c.get('_l1_grasp_stage',False):
            active = tuple(i for i in active if i not in (*init.LEGS['L2'],*init.WHEEL_PAIRS['L2']))
        stage = Stage(name, kind, leg, curves, duration, goal, active, gate, tcp, stage_config)
        # PCHIP节点导数的Hermite段保持单调；检查节点和中点的坐标及量化后TCP。
        for at in np.linspace(0, duration, 2*len(samples)-1):
            check = stage.sample(at)
            for k in aimed_legs:
                left, right = tuple(init.WHEEL_PAIRS.values())[k]
                angle = ((check[left]-initial[left])-(check[right]-initial[right]))*TICK_DEG/2
                expected = claw_direction_angle(model,k,model.angles(check)[k],angle,opening_target_direction(model,k,model.angles(check)[k],c),direction_tolerance+.2)
                if abs(expected-angle) > 1.:
                    raise ValueError(f'{name}量化轨迹的L{k+1}开口朝向偏差超过1°')
            for i in IDS:
                bounds = init.initialization_bounds(i, rows[i])
                if not bounds[0] <= check[i] <= bounds[1]:
                    raise ValueError(f'{name} ID{i}目标超出设备坐标限位')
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
                                   model.fk(support,rear_support_pose(model,support,support_q[support],fraction,c)))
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
        # append会除以speed_scale；抵消该项，使机身速度参数不被倍率放大。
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
              '右后平移完成并保持。确认机身稳定，再准备左腿顶部接入。')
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
    if c.get('rod_capture_mode','linear') == 'j3_dominant':
        options = j3_capture_candidates(model,leg,capture,q[leg],lower[leg],upper[leg],c,radius)
        for _,_,branch,entry_q,final_q,entry_point in options:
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
            for path in (side_path,traverse,descent):
                path[:,3] = start_q[3]
            q[leg] = near_q.copy()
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
            append(opening_name,'rod_rotate',leg,samples,gate=opening_gate,tcp=above)
            if measured_targets is None:
                aimed_legs.add(leg)
            capture_name = (f'L2 J3主导下摆套杆：J1保持，J2变化{descent[-1,1]-descent[0,1]:+.2f}°，J3变化{descent[-1,2]-descent[0,2]:+.2f}°'
                            if entry_q is not None else f'L2下降{above[2]-capture[2]:g} mm套杆，X同步偏移{capture[0]-above[0]:+g} mm')
            cartesian(capture_name,'rod_capture',leg,
                      above,capture,descent,
                      (f'J3已追加实机补偿{c["_capture_j3_compensation_applied_deg"]:g}°，仅表示运动目标到位；确认实际杆已进入爪内且支撑稳定，再合爪。'
                       if c.get('_capture_j3_compensation_applied_deg',0.) else
                       '下降目标到位。J4保持初始化；确认杆已进入爪内且支撑稳定，再合爪。'))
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
                   gate=('L2合爪目标到位。下一步将抬L1；请确认L2实际抓稳且能承重、车体不滑动、外部支撑可靠，再继续。'
                         if c.get('l1_grasp_enabled',False) else
                         'L2合爪目标到位，24台保持；请检查实际抓稳与承重，不自动推行。'),tcp=capture)
            break
        except ValueError as exc:
            reasons.append(f'分支{branch}：{exc}')
    else:
        raise ValueError('L2顶部整段路径未通过；'+('；'.join(reasons) if reasons else '绕行高点没有设备限位内逆解'))
    if not c.get('l1_grasp_enabled',False):
        return stages

    # 记录L2已经选定的接杆动作，供L1复用配合角及实际开度/方向。
    l2_rotate = next(stage for stage in stages if stage.leg==1 and stage.kind=='rod_rotate')
    l2_open_q = model.angles(l2_rotate.goal)[1]
    l2_motor_angle = ((l2_rotate.goal[10]-initial[10])-(l2_rotate.goal[11]-initial[11]))*TICK_DEG/2
    physical_angle = math.radians(l2_motor_angle+model.claw_opening_zero_deg[1])
    l2_open_direction = model.fk_pose(1,l2_open_q)[:3,:3]@np.array([math.cos(physical_angle),math.sin(physical_angle),0.])
    mirrored_direction = l2_open_direction*np.array([1.,-1.,1.])
    l2_half_open_ticks = (l2_rotate.goal[10]+l2_rotate.goal[11]-initial[10]-initial[11])/2
    l2_capture_step = np.asarray(c['_capture_nominal_q'])-np.asarray(c['_capture_start_q']) if c.get('rod_capture_mode')=='j3_dominant' else None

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
    append('L2持杆，机身先左移20 mm','body',-1,samples,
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
    append('L2 J4按实机修正方向反转5°','support_wrist',1,samples,minimum=5.*speed_scale)
    # 随L1抬腿累计向前移动，保持名义接触点。

    support_q = model.angles(current)
    support_points = [model.fk(k,support_q[k]) for k in (1,2,3)]
    c['_l1_support_points_mm'] = [p.tolist() for p in support_points]
    # 两后腿都能接地伸至J3=0时的共同升高量；较高的一腿J2留微小倾角。
    rise=min(model.fk(k,support_q[k])[2]+model.a2+model.length for k in (2,3))
    if rise < -1e-6:
        raise ValueError('后腿当前模型高度超过伸直长度，不能规划接地伸展')
    shift=np.array([c.get('l1_body_forward_mm',10.),0.,max(0.,rise)])
    c['_l1_body_shift_mm']=shift.tolist()
    c['near_handle_x_mm']-=shift[0]
    c['center_y_mm']-=shift[1]
    c['ground_z_mm']-=shift[2]
    c['rod_body_origin_height_after_prepare_mm']+=shift[2]
    support_u=np.linspace(0.,1.,501)
    support_paths={1:model.ik_path(1,support_points[0]-l1_body_displacement(c,support_u),
                                   support_q[1],lower[1],upper[1])}
    for k in (2,3):
        support_paths[k]=np.array([rear_support_pose(model,k,support_q[k],t,c) for t in support_u])
        if np.any(support_paths[k]<lower[k]) or np.any(support_paths[k]>upper[k]):
            raise ValueError(f'L{k+1}侧向岔开/伸展超出设备限位')
    c['_l1_rear_j1_delta_deg']={f'L{k+1}':float(support_paths[k][-1,0]-support_q[k,0]) for k in (2,3)}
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
    options = j3_capture_candidates(model,leg,capture,start_q,lower[leg],upper[leg],c,radius)
    # 优先复现L2下摆时J2/J3的配合角，再按本腿的位置与限位选择分支。
    if l2_capture_step is not None:
        options.sort(key=lambda item:float(np.linalg.norm((item[4]-item[3])[1:3]-l2_capture_step[1:3])))
    reasons = []
    nominal_capture=capture.copy()
    for _,_,branch,entry_q,final_q,above in options:
        # 靠杆XY合并进抬臂；保留旧外绕高点的Z，不再到高点后另平移/下降。
        high = above+np.array([0.,0.,c.get('l1_extra_z_mm',0.)])
        swing=math.copysign(c['l1_capture_j3_deg'],final_q[2]-entry_q[2])
        candidates=compact_lift_candidates(model,start_q,high,branch,lower[leg],upper[leg],c,anchor,support_paths,radius)
        for lift_path,outer_q,outside,selection in candidates:
            del stages[count:]
            current = dict(anchor)
            q = model.angles(anchor)
            aimed_legs.clear()
            c.update(selection)
            try:
                # 外绕、靠杆均已在同一条抬臂路径内完成。高点直接作为张开点，
                # 后续只转J3 15°，不重复走旧的两段平移或套杆下降轨迹。
                entry_q=outer_q.copy()
                above=outside.copy()
                final_q=entry_q.copy()
                final_q[2]+=swing
                nominal_q=final_q.copy()
                if np.any(final_q<lower[leg]) or np.any(final_q>upper[leg]):
                    raise ValueError('L1仅J3搭杆目标超过设备限位')
                capture=model.fk(leg,final_q)
                c['_capture_j3_compensation_applied_deg']=0.
                c['_l1_j3_only_capture']=True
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
                append('L1内收上抬、紧凑外绕至张开点，后腿朝±Y岔开并伸展','rod_top_lift',leg,samples,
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
                # 以张开阶段已经量化的关节目标为起点，确保ID0/1/3完全不动。
                actual_entry=model.angles(current)[leg]
                actual_end=actual_entry.copy()
                actual_end[2]+=swing
                c['_capture_start_q']=actual_entry.tolist()
                c['_capture_end_q']=c['_capture_nominal_q']=actual_end.tolist()
                descent=actual_entry+blend[:,None]*(actual_end-actual_entry)
                capture=model.fk(leg,actual_end)
                c['_l1_j3_path_max_z_mm']=max(model.fk(leg,pose)[2] for pose in descent)
                cartesian(f'L1保持J1/J2/J4，仅J3下摆{swing:+g}°搭杆',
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
                append('L1合爪保持，双前爪抓杆，不推行','rod_close',leg,samples,
                       gate='双前爪目标到位并保持，请确认实际抓持；本任务不推行。',tcp=capture)
                return stages
            except ValueError as exc:
                reasons.append(str(exc))
    raise ValueError('L1接杆路径预检失败，未开始运动；'+('；'.join(reasons[:6]) if reasons else '无设备限位内候选'))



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

    def make_plan(self, initial):
        """预检当前L2顶部套杆流程，返回可逐阶段执行的计划。"""
        config = dict(self.config,_base_profiles=dict(self.io.base_profiles),
                      _rotate_profiles=dict(self.io.rotate_profiles))
        return build_plan(config,initial,self.io.initial_rows,self.model,
                          speed_scale=self.motion_speed_scale)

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

    def endpoint_status(self, stage, rows):
        """实测编码器→模型TCP；还需方向/净空/相位合格，不代表真实接触。

        全部判据由同一轮回读计算。30 mm位置容差不能覆盖抓取几何失败。
        步态任务重写此方法，仍使用自身的TCP及朝向到位要求。
        """
        if stage.tcp_goal is None:
            return dict(ok=True,error_mm=None,capture_ok=True)
        q=self.model.angles({i:rows[i]['position'] for i in IDS})
        tolerance=CART_TCP_TOLERANCE_MM
        if stage.kind == 'body':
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
        if self.task_name == '推车':
            self.opening_limits_by_leg = {'L1':120.,'L2':120.}
            self.ready_text = '全流程预检完成；点击开始后准备及L2连续执行，并自动进入L1。请核对实物摆位与支撑。'
            self.done_text = ('L1/L2合爪目标到位，24台保持；请确认实际双爪抓持，不自动推行。'
                              if config.get('l1_grasp_enabled',False) else
                              'L2顶部合爪目标到位，其他三腿支撑，24台保持；请确认实际夹持，不自动推行。')
            validate_config(self.config)
            self.motion_speed_scale = config['motion_speed_scale']
        self.events, self.commands = queue.Queue(), queue.Queue()
        self.stop = threading.Event()
        self.last_ui = time.monotonic()
        self.model = Kinematics()
        self.io = CartHardware(replace(settings(), wheel_speed=REAR_SPEED*self.motion_speed_scale,
                                      steer_speed=JOINT_SPEED*self.motion_speed_scale), port, baud)
        self.io.motion_speed_scale = self.motion_speed_scale
        if self.task_name == '推车':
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
            rotating = (stage is not None and stage.kind == 'rod_rotate'
                        and stage.leg == tuple(init.WHEEL_PAIRS).index(leg))
            tolerance = self.phase_tolerance_ticks if expected != 0 or closing or rotating else 16
            # Counter-rotation has zero commanded opening but transient differential lag.
            # Endpoint checks still require the original closed-phase accuracy before holding.
            margin = self.phase_tolerance_ticks if rotating else 16
            if not -margin <= actual <= getattr(self, 'opening_limits_by_leg', {}).get(leg, getattr(self, 'max_opening_deg', 60.))/TICK_DEG+margin or abs(actual-expected) > tolerance:
                raise RuntimeError(f'{leg}推车开合相位异常：实测{actual*TICK_DEG:.2f}°，目标{expected*TICK_DEG:.2f}°；'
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
                      high_rotation_speed_scale=getattr(self.io,'rotate_speed_scale',1.),
                      pre_l1_speed_scale=getattr(self.io,'pre_l1_speed_scale',1.),
                      logging_backend='bounded_async',
                      log_s_meaning='diagnostics_serialization_and_enqueue',
                      motion_limits=dict(joint_speed_deg_s=JOINT_SPEED*self.motion_speed_scale,
                                         joint_accel_deg_s2=JOINT_ACCEL*self.motion_speed_scale**2,
                                         half_speed_deg_s=getattr(self.io, 'wheel_profile_speed', HALF_SPEED*self.motion_speed_scale),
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
                self.check(rows, targets, initial, stage)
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
                                           tcp_goal_mm=None if s.tcp_goal is None else s.tcp_goal.tolist(),
                                           geometry_config=s.geometry_config)
                                      for s in stages])
                    self.emit('state', state='waiting', text=self.ready_text)
                try:
                    command = self.commands.get_nowait()
                except queue.Empty:
                    command = None
                if command == 'continue' and stages is not None and waiting and index < len(stages)-1:
                    index += 1
                    stage = stages[index]
                    self.io.select_stage_profiles(stage)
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
                                    if stage.kind in ('open', 'close', 'rod_close', 'rod_rotate') else ''))
                        self.snapshot_joints('开始等待跟随')
                    if catch_since is not None:
                        for i, error in errors.items():
                            if error <= follow_resume_tolerance(i) or error <= best[i]-2:
                                best[i], progress[i] = error, now
                            elif now-progress[i] > 10:
                                raise RuntimeError(f'ID{i}{self.task_name}阶段保持目标10秒仍未收敛：{error} tick'
                                                   f'（中途恢复须≤{follow_resume_tolerance(i)} tick）')
                        if stage.kind in ('open', 'close', 'rod_close', 'rod_rotate'):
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
                        if 'heading_ok' in endpoint:
                            detail += (f'；轮爪朝向最大偏差{max(map(abs, endpoint["heading_deg"])):.2f}°'
                                       f'（要求≤{endpoint["heading_tolerance_deg"]:g}°）')
                        if not endpoint['capture_ok']:
                            detail += '；接入几何条件未满足'
                        if settled >= 3:
                            self.snapshot_joints('阶段到位：'+stage.name)
                            if stage.gate or index == len(stages)-1:
                                waiting = True
                                self.emit('state', state=getattr(self,'terminal_state','done') if index == len(stages)-1 else 'waiting',
                                          text=stage.gate if index < len(stages)-1 else
                                          self.done_text)
                            else:
                                index += 1
                                stage = stages[index]
                                self.io.select_stage_profiles(stage)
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
