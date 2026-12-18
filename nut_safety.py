"""拧螺母任务专用型号表、监测与可选模式5验证后端；导入不连接硬件。

三种型号逐一核对ROBOTIS控制表，2026-12-07。型号表不是当前实机清单。
模式5后端只接收调用方提供的总线，绝不由正式任务自动调用或自动上力。
"""
from dataclasses import dataclass
from enum import Enum
import math
import time

import initialize_robot as init


@dataclass(frozen=True)
class ServoSpec:
    name: str
    current_unit_a: float
    velocity_unit_deg_s: float
    modes: tuple
    source: str


SPECS = {
    1000: ServoSpec('XH430-W350', .00269, 1.374, (0, 1, 3, 4, 5, 16),
                    'https://emanual.robotis.com/docs/en/dxl/x/xh430-w350/'),
    1100: ServoSpec('XH540-W270', .00269, 1.374, (0, 1, 3, 4, 5, 16),
                    'https://emanual.robotis.com/docs/en/dxl/x/xh540-w270/'),
    1120: ServoSpec('XM540-W270', .00269, 1.374, (0, 1, 3, 4, 5, 16),
                    'https://emanual.robotis.com/docs/en/dxl/x/xm540-w270/'),
}
REGISTERS = dict(model=(0, 2), firmware=(6, 1), mode=(11, 1), offset=(20, 4),
                 temperature_limit=(31, 1), max_voltage=(32, 2), min_voltage=(34, 2),
                 current_limit=(38, 2), velocity_limit=(44, 4), max=(48, 4), min=(52, 4),
                 torque=(64, 1), error=(70, 1), watchdog=(98, 1), goal_current=(102, 2),
                 profile_acceleration=(108, 4), profile_velocity=(112, 4), device_goal=(116, 4),
                 realtime_tick=(120, 2), current_raw=(126, 2), velocity=(128, 4),
                 position=(132, 4), input_voltage_raw=(144, 2), temperature_c=(146, 1))


def spec(model):
    if model not in SPECS:
        raise ValueError(f'未审核型号{model}，拒绝猜测寄存器单位')
    return SPECS[model]


def signed16(value):
    if not isinstance(value, int) or not -32768 <= value <= 65535:
        raise ValueError('无效16位数据')
    return value-65536 if value >= 32768 else value


def current_a(model, raw):
    return signed16(raw)*spec(model).current_unit_a


def profile_units(model, speed, limit):
    if not math.isfinite(speed) or speed <= 0 or type(limit) is not int or limit < 1:
        raise ValueError('速度/设备速度上限无效')
    value = math.ceil(speed/spec(model).velocity_unit_deg_s)
    if value > limit:
        raise ValueError('任务Profile Velocity超过设备Velocity Limit')
    return value  # 非零；上取整仅作设备天花板，主机仍限速。


class Fault(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class SafetyState(str, Enum):
    INITIALIZING = 'initializing'
    READY = 'ready'
    MOVING = 'moving'
    PAUSED = 'paused'
    SEGMENT_DONE = 'segment_done'
    LOCAL_FAULT = 'local_fault'
    EMERGENCY = 'emergency'
    RELEASING = 'releasing'
    RELEASED = 'released'
    UNCONFIRMED = 'unconfirmed'


class SafetyMachine:
    """只健康反馈允许普通暂停；故障暂保留原卸力策略，不试验未知保力策略。"""
    def __init__(self):
        self.state = SafetyState.INITIALIZING
        self.reason = ''

    def transition(self, state, reason='', *, healthy=False):
        state = SafetyState(state)
        if state == SafetyState.PAUSED and (not healthy or self.state in (
                SafetyState.INITIALIZING, SafetyState.EMERGENCY, SafetyState.LOCAL_FAULT,
                SafetyState.RELEASING, SafetyState.RELEASED, SafetyState.UNCONFIRMED)):
            raise Fault('pause_rejected', '无健康有效回读或已进入故障/退出状态，不能保力暂停')
        if state in (SafetyState.READY, SafetyState.MOVING) and self.state in (
                SafetyState.EMERGENCY, SafetyState.LOCAL_FAULT, SafetyState.RELEASING,
                SafetyState.RELEASED, SafetyState.UNCONFIRMED):
            raise Fault('restart_rejected', '故障或退出后不能直接恢复任务')
        self.state, self.reason = state, reason


class WholeBodyMonitor:
    def __init__(self, initial_rows, modes, initial_targets, policies=None):
        self.initial_rows, self.modes = initial_rows, modes
        self.initial = dict(initial_targets)
        self.policies = policies or {}
        self.over_since = {}
        self.last_sequence = -1
        self.last_device_ticks = {}
        self.stale_since = {}

    def check(self, rows, targets, now, *, max_age_s=.3):
        if set(rows) != set(init.ALL_IDS) or set(targets) != set(rows):
            raise Fault('communication', '24台反馈或目标集合不完整')
        sequences = {r.get('_sequence') for r in rows.values()}
        if len(sequences) != 1 or None in sequences or next(iter(sequences)) <= self.last_sequence:
            raise Fault('stale_feedback', '重复/缺失反馈序号')
        for i, r in rows.items():
            source = self.initial_rows[i]
            model = source['model']
            spec(model)
            stamp = r.get('_sample_monotonic_s')
            if stamp is None or not 0 <= now-stamp <= max_age_s or r.get('config_age_s', math.inf) > 2.5:
                raise Fault('stale_feedback', f'ID{i}反馈或配置过期')
            if r['mode'] != self.modes[i] or r['torque'] != 1 or r['error'] or r['drive'] or r['watchdog'] != 50:
                raise Fault('device_state', f'ID{i}模式、力矩、硬件报警或看门狗异常')
            if r.get('offset') != source['offset']:
                raise Fault('reference', f'ID{i}零位偏移变化')
            lo, hi = ((source['min'], source['max']) if i in init.POSITION_MODE_IDS else
                      init.initialization_bounds(i, source))
            if not lo <= r['position'] <= hi or abs(r['position']-targets[i]) > 48:
                raise Fault('joint_position', f'ID{i}位置越界或跟随误差超过48 tick')
            if r['realtime_tick'] == self.last_device_ticks.get(i):
                self.stale_since.setdefault(i, now)
                if now-self.stale_since[i] > .3:
                    raise Fault('stale_feedback', f'ID{i}设备时钟持续未更新')
            else:
                self.stale_since.pop(i, None)
            self.last_device_ticks[i] = r['realtime_tick']
            voltage = r['input_voltage_raw']*.1
            if not source['min_voltage']*.1 <= voltage <= source['max_voltage']*.1:
                raise Fault('voltage', f'ID{i}电压越过设备回读允许范围')
            if r['temperature_c'] >= source['temperature_limit']:
                raise Fault('temperature', f'ID{i}达到设备温度限值')
            amps = abs(current_a(model, r['current_raw']))
            p = self.policies.get(str(i), self.policies.get(i, {}))
            # 未标定关节仅有设备电气参考保护，不把它宣称为机械负载保护。
            ceiling = p.get('peak_a') or source['current_limit']*spec(model).current_unit_a
            if amps >= ceiling:
                raise Fault('overcurrent', f'ID{i}电流达到{ceiling:g} A中止阈值')
            sustained = p.get('sustained_a')
            if sustained is not None and amps >= sustained:
                self.over_since.setdefault(i, now)
                if now-self.over_since[i] >= p['sustained_s']:
                    raise Fault('overcurrent', f'ID{i}持续过流')
            else:
                self.over_since.pop(i, None)
        for leg, pair in init.WHEEL_PAIRS.items():
            if leg == 'L2':
                continue
            delta = [rows[i]['position']-self.initial[i] for i in pair]
            if abs(sum(delta)) > 16 or max(map(abs, delta)) > 8:
                raise Fault('support_wheel', f'{leg}支撑轮单侧/闭合相位变化，可能发生轮转')
        self.last_sequence = next(iter(sequences))


class Mode5Backend:
    """独立台架配置接口，不参与公共初始化。默认仅dry_run；调用方负责机械承托。

    configure只在24台均卸力/停稳/无故障且无工件时允许写11/102/108/112/116。
    不写Current Limit，不上力，不自动恢复模式。任何失败后均保持卸力并需复核。
    """
    selected_ids = (9, 10, 11)

    def configure(self, bus, limits_a, *, supported=False, unloaded=False,
                  acknowledged=False, dry_run=True):
        if not (supported and unloaded and acknowledged):
            raise ValueError('模式5验证需要人工确认机械承托、无工件且全身卸力')
        if not limits_a or not set(limits_a) <= set(self.selected_ids):
            raise ValueError('独立模式5后端只允许ID9/10/11')
        rows = bus.snapshot(init.ALL_IDS)
        if set(rows) != set(init.ALL_IDS):
            raise ValueError('模式5预检必须完整读取24台')
        if any(r['torque'] or r['velocity'] or r['error'] or r['watchdog'] for r in rows.values()):
            raise ValueError('全身必须卸力、停稳、无报警且看门狗已清理；本接口不会代为卸力')
        plan = []
        for i, amps in limits_a.items():
            r = rows[i]
            if r['model'] != 1000 or r['drive'] != 0 or r['mode'] not in (3, 4, 5):
                raise ValueError(f'ID{i}型号/方向/当前模式不适用本验证后端')
            if not math.isfinite(amps) or amps <= 0:
                raise ValueError('电流上限必须是经人工选定的正数')
            raw = math.floor(amps/spec(r['model']).current_unit_a)
            hardware_limit = bus.read(i, 38, 2)
            if not 1 <= raw <= hardware_limit:
                raise ValueError('Goal Current量化后为0或超过设备Current Limit')
            if not init.EXTENDED_BOUNDS[0] <= r['position'] <= init.EXTENDED_BOUNDS[1]:
                raise ValueError('当前多圈坐标不在模式5目标范围')
            plan.append(dict(id=i, model=r['model'], goal_current_raw=raw,
                             actual_limit_a=raw*spec(r['model']).current_unit_a,
                             position=r['position'], old_mode=r['mode']))
        if dry_run:
            return dict(status='preview_only', plan=plan, hardware_verified=False)
        result = []
        for p in plan:
            # 配置是独立人工操作；逐个写入前再次检查全部力矩，禁止承重时切换。
            if any(bus.read(i, 64, 1) for i in init.ALL_IDS):
                raise RuntimeError('配置期间出现力矩使能，禁止继续切模式')
            i = p['id']
            bus.write(i, 11, 1, 5)
            if bus.read(i, 11, 1) != 5 or bus.read(i, 64, 1) != 0:
                raise RuntimeError('模式5或卸力回读不一致')
            position = bus.read(i, 132, 4)
            if position != p['position'] or bus.read(i, 20, 4) != rows[i]['offset']:
                raise RuntimeError('模式切换后坐标/Offset改变，必须重新建立参考；禁止自动换圈')
            bus.write(i, 102, 2, p['goal_current_raw'])
            bus.write(i, 108, 4, init.PROFILE_ACCELERATION)
            bus.write(i, 112, 4, 1)  # 独立台架默认1.374°/s，非正式腕速。
            bus.write(i, 116, 4, position)
            snapshot = {name: bus.read(i, *REGISTERS[name]) for name in (
                'model', 'firmware', 'mode', 'torque', 'offset', 'position', 'current_limit',
                'goal_current', 'profile_acceleration', 'profile_velocity', 'device_goal')}
            snapshot['pid'] = {a: bus.read(i, a, 2) for a in (80, 82, 84, 88, 90)}
            if snapshot['goal_current'] != p['goal_current_raw'] or snapshot['torque'] != 0:
                raise RuntimeError('Goal Current或力矩回读不一致')
            result.append(snapshot)
        return dict(status='configured_torque_off', rows=result, hardware_verified=False,
                    note='仅确认配置读回；实际限流与使能后的坐标仍待独立实机验证')


class ExternalMeasurements:
    """可注入相机/IMU/测力数据；缺失或过期返回None，绝不以模型值补齐。"""
    fields = ('nut_actual_angle_deg', 'body_actual_rise_mm', 'nut_actual_rise_mm',
              'roll_deg', 'pitch_deg', 'yaw_deg', 'grip_force_n')

    def __init__(self, provider=None):
        self.provider = provider

    def read(self, now):
        empty = {key: None for key in self.fields}
        if self.provider is None:
            return dict(empty, valid=False, source='unavailable')
        value = self.provider()
        if not value or value.get('valid') is False or not value.get('source') or not 0 <= now-value.get('monotonic_s', -math.inf) <= .3:
            return dict(empty, valid=False, source='stale_or_unavailable')
        for key in self.fields:
            if value.get(key) is not None and not math.isfinite(value[key]):
                raise Fault('external_data', '外部测量含无效值')
        return {**empty, **value, "valid": True}


def estimated_joint_torque(current, position, velocity, temperature, torque_model=None):
    return None if torque_model is None else torque_model(current, position, velocity, temperature)


def compliant_height(theory, correction=0., *, validated=False, bound_mm=0.):
    if correction and (not validated or abs(correction) > bound_mm):
        raise ValueError('未验证的轴向柔顺补偿禁用')
    return theory+correction


def constrained_wrench(torques, jacobian, constraint_basis=None, *, validated=False):
    """仅离线约束估计：J为6×n，basis为6×k；无约束/未标定不产生力值。"""
    if not validated or constraint_basis is None:
        return None
    import numpy as np
    j, tau, basis = map(lambda x: np.asarray(x, float), (jacobian, torques, constraint_basis))
    if j.ndim != 2 or j.shape[0] != 6 or tau.shape != (j.shape[1],) or basis.ndim != 2 or basis.shape[0] != 6:
        raise ValueError('雅可比/力矩/任务约束维度不一致')
    if not all(np.isfinite(x).all() for x in (j,tau,basis)):
        raise ValueError('估计输入无效')
    a = j.T @ basis
    if np.linalg.matrix_rank(a) < basis.shape[1]:
        raise ValueError('任务约束后受力仍不可辨识，拒绝任意六维伪逆')
    coordinates, _, _, _ = np.linalg.lstsq(a, tau, rcond=None)
    return dict(estimated_wrench=(basis @ coordinates).tolist(),
                residual=float(np.linalg.norm(a @ coordinates-tau)), source='constrained_model_estimate')


def whole_body_candidate(state, constraints, optimizer=None):
    """研究接口只返回候选值，正式控制器不调用；候选仍须独立限位/稳定性验证。"""
    return None if optimizer is None else optimizer(state, constraints)
