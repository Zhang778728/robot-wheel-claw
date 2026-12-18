"""独立电流标定、分箱基线及待测模板。默认CLI只处理文件，不连接机器人。

采集接口接收已由操作者初始化并审核的IO；没有完整拧螺母调度，也不自动转腕。
模式5独立台架接口见nut_safety.Mode5Backend，未接入正式任务初始化。
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

import initialize_robot as init
from nut_safety import current_a, spec, WholeBodyMonitor

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/'matlab_sim/output/nut_calibration'
STATES = ('pending', 'calibrated_unvalidated', 'validated')
MODES = ('static_unloaded', 'dynamic_open', 'dynamic_close', 'contact_trial',
         'wrist_unloaded', 'wrist_unthreaded', 'wrist_threaded')
RAW_FIELDS = ('timestamp_utc', 'monotonic_s', 'source', 'session_id', 'condition', 'motor_id',
              'model', 'goal_tick', 'actual_tick', 'angle_deg', 'current_raw', 'current_signed_a',
              'current_abs_a', 'velocity_deg_s', 'direction', 'temperature_c', 'voltage_v',
              'contact', 'force_n', 'force_source', 'deformation', 'offset', 'slip')


def software_hash():
    digest = hashlib.sha256()
    for name in ('nut_motion.py','nut_turn.py','nut_calibration.py','nut_safety.py'):
        digest.update((ROOT/name).read_bytes())
    return digest.hexdigest()


def template():
    return dict(schema_version=2, status='pending', source='unmeasured_template',
                acquired_at_utc=None, software_sha256=software_hash(), evidence=None,
                conditions=dict(operating_modes={}, task_geometry={}, current_limit_evidence=None), hardware_models={}, baseline_bins=[],
                motors={str(i): dict(status='pending', contact_delta_a=None,
                    hold_min_a=None, hold_target_a=None, hold_max_a=None,
                    normal_a=None, peak_a=None, sustained_a=None, sustained_s=None,
                    force_map=None, max_force_n=None, current_limit_verified=False)
                    for i in init.ALL_IDS}, annotations=[])


def validate_profile(data, *, require_validated=False, actual_models=None):
    if data.get('schema_version') != 2 or data.get('status') not in STATES:
        raise ValueError('不支持的标定结构或状态')
    if require_validated:
        if data['status'] != 'validated' or data.get('source') != 'hardware' or not data.get('evidence'):
            raise ValueError('正式夹持需要真实来源、验证状态及验证证据')
        if set(data.get('motors', {})) != {str(i) for i in init.ALL_IDS}:
            raise ValueError('正式任务需要24台独立负载保护配置')
        if not data.get('acquired_at_utc') or not data.get('software_sha256'):
            raise ValueError('正式标定缺少采集时间或软件版本')
        if not data.get('baseline_bins'):
            raise ValueError('正式任务缺少动态空载基线')
        for i in init.ALL_IDS:
            p = data['motors'][str(i)]
            if p.get('max_force_n') is not None and (not math.isfinite(p['max_force_n']) or p['max_force_n'] <= 0 or not p.get('force_map')):
                raise ValueError(f'ID{i}启用测力上限必须有正有限上限与独立测力映射证据')
            if p.get('status') != 'validated':
                raise ValueError(f'ID{i}负载保护尚未验证')
            vals = [p.get(k) for k in ('normal_a','sustained_a','peak_a','sustained_s')]
            if any(v is None or not math.isfinite(v) or v <= 0 for v in vals):
                raise ValueError(f'ID{i}负载保护参数不完整')
            if not vals[0] <= vals[1] <= vals[2]:
                raise ValueError(f'ID{i}正常/持续/峰值阈值顺序错误')
            if i in (10, 11):
                band = [p.get(k) for k in ('hold_min_a','hold_target_a','hold_max_a')]
                if any(v is None or not math.isfinite(v) for v in band) or not 0 < band[0] <= band[1] <= band[2] < p['peak_a']:
                    raise ValueError(f'ID{i}保持电流区间未完成标定验证')
                if p.get('contact_delta_a') is None or not math.isfinite(p['contact_delta_a']) or p['contact_delta_a'] <= 0:
                    raise ValueError(f'ID{i}接触增量未标定')
                if not p.get('current_limit_verified'):
                    raise ValueError(f'ID{i}实际限流未验证，不能自动建立夹持')
    for b in data.get('baseline_bins',[]):
        numeric=('angle_min_deg','angle_max_deg','angle_center_deg','speed_min_deg_s',
                 'speed_max_deg_s','speed_center_deg_s','mean_a','std_a','p95_a')
        if any(not isinstance(b.get(k),(int,float)) or not math.isfinite(b[k]) for k in numeric):
            raise ValueError('动态基线包含缺失或无效分箱数值')
        if (b.get('motor_id') not in init.ALL_IDS or b.get('direction') not in ('open','close','hold')
                or type(b.get('count')) is not int or b['count'] < 1
                or b['angle_min_deg'] > b['angle_max_deg']
                or not 0 <= b['speed_min_deg_s'] <= b['speed_max_deg_s']
                or min(b['mean_a'],b['std_a'],b['p95_a']) < 0):
            raise ValueError('动态基线分箱范围/来源轴无效')
    if actual_models is not None:
        for i, model in actual_models.items():
            saved = data.get('hardware_models', {}).get(str(i))
            if require_validated and saved != model:
                raise ValueError(f'ID{i}实际型号与标定不一致')
            if saved is not None and saved != model:
                raise ValueError(f'ID{i}不能套用其他型号标定')
    return data


def validate_conditions(data, config, modes):
    """正式控制只接受相同姿态/速度/模式的验证工况，拒绝把模式5证据套给模式4。"""
    conditions=data.get('conditions',{})
    if conditions.get('operating_modes') != {str(i):v for i,v in modes.items()}:
        raise ValueError('标定模式表与本次任务不一致')
    if not conditions.get('current_limit_evidence'):
        raise ValueError('缺少本次模式下实际限流验证证据')
    geometry=conditions.get('task_geometry',{})
    for key in ('body_height_mm','grip_drop_mm','grip_height_mm','opening_rotation_deg',
                'opening_deg','speed_deg_s','lead_mm'):
        saved=geometry.get(key)
        if not isinstance(saved,(int,float)) or not math.isfinite(saved) or abs(saved-getattr(config,key))>1e-6:
            raise ValueError(f'正式标定工况不覆盖本次{key}')
    return data


class DynamicBaseline:
    """按motor/单侧相对角/速度幅值/方向分箱；越出已测覆盖域不外推。"""
    def __init__(self, data):
        validate_profile(data)
        self.data = data

    def estimate(self, motor_id, angle_deg, velocity_deg_s, direction):
        bins = [b for b in self.data['baseline_bins'] if b['motor_id'] == motor_id
                and b['direction'] == direction and b['count'] >= 5
                and b['angle_min_deg'] <= angle_deg <= b['angle_max_deg']
                and b['speed_min_deg_s'] <= abs(velocity_deg_s) <= b['speed_max_deg_s']]
        if not bins:
            return None
        b = min(bins, key=lambda b: abs(angle_deg-b['angle_center_deg'])+
                abs(abs(velocity_deg_s)-b['speed_center_deg_s']))
        return dict(mean_a=b['mean_a'], std_a=b['std_a'], p95_a=b['p95_a'], source='dynamic_bin')


def statistics(values):
    if not values:
        return dict(count=0, mean_a=None, std_a=None, median_a=None, max_a=None, p95_a=None)
    a = np.asarray(values, float)
    if not np.isfinite(a).all():
        raise ValueError('标定样本包含非有限数')
    return dict(count=len(a), mean_a=float(a.mean()), std_a=float(a.std()),
                median_a=float(np.median(a)), max_a=float(a.max()), p95_a=float(np.percentile(a,95)))


def analyze(raw_csv, output=None):
    raw_csv = Path(raw_csv)
    output = Path(output or raw_csv.parent)
    output.mkdir(parents=True, exist_ok=True)
    with raw_csv.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    data = template()
    groups, stats, models = {}, {}, {}
    sources = set()
    for r in rows:
        if r['condition'] not in MODES or r['source'] not in ('hardware','mock'):
            raise ValueError('标定条件或来源不明确')
        sources.add(r['source'])
        i, model = int(r['motor_id']), int(r['model'])
        if str(i) in models and models[str(i)] != model:
            raise ValueError('同一ID混入不同硬件型号')
        models[str(i)] = model
        measured = abs(current_a(model, int(r['current_raw'])))
        if abs(measured-float(r['current_abs_a'])) > 1e-9:
            raise ValueError('原始电流与已转换电流不一致')
        stats.setdefault(f'{i}:{r["condition"]}', []).append(measured)
        if r['condition'] in ('dynamic_open','dynamic_close','wrist_unloaded'):
            angle, speed = float(r['angle_deg']), abs(float(r['velocity_deg_s']))
            key = (i, r['direction'], math.floor(angle/5), math.floor(speed/.5))
            groups.setdefault(key, []).append((angle, speed, measured))
    if len(sources) > 1:
        raise ValueError('Mock数据不得与真实标定数据混合')
    for (i, direction, a, v), values in groups.items():
        angles, speeds, amps = np.asarray(values).T
        data['baseline_bins'].append(dict(motor_id=i, direction=direction,
            angle_min_deg=a*5, angle_max_deg=(a+1)*5, angle_center_deg=float(angles.mean()),
            speed_min_deg_s=v*.5, speed_max_deg_s=(v+1)*.5, speed_center_deg_s=float(speeds.mean()),
            **statistics(amps.tolist())))
    data.update(source=next(iter(sources)) if sources else 'unmeasured_template',
                status='calibrated_unvalidated' if rows else 'pending', hardware_models=models,
                acquired_at_utc=datetime.now(timezone.utc).isoformat() if rows else None,
                conditions={'raw_file':str(raw_csv),'sample_count':len(rows),
                    'acquisition':json.loads((raw_csv.parent/'conditions.json').read_text(encoding='utf-8'))
                    if (raw_csv.parent/'conditions.json').exists() else {'metadata_missing':True}})
    summary = dict(source=data['source'], status=data['status'], samples=len(rows),
                   statistics={k:statistics(v) for k,v in stats.items()},
                   force_mapping_available=False, hardware_verified=False)
    first_contacts={}
    observations=[]
    for r in rows:
        if r.get('contact','').lower() in ('true','1','yes'):
            first_contacts.setdefault(r['motor_id'], dict(monotonic_s=float(r['monotonic_s']),
                current_a=float(r['current_abs_a']),angle_deg=float(r['angle_deg'])))
        if any(r.get(k) for k in ('force_n','deformation','offset','slip')):
            observations.append({k:r.get(k) for k in ('monotonic_s','motor_id','force_n','force_source','deformation','offset','slip')})
    summary['first_contacts']=first_contacts
    summary['contact_time_difference_s']=(abs(first_contacts['10']['monotonic_s']-first_contacts['11']['monotonic_s'])
        if all(str(i) in first_contacts for i in (10,11)) else None)
    summary['manual_observations']=observations
    acquisition=data['conditions']['acquisition']
    data['software_sha256']=acquisition.get('software_sha256')
    data['acquired_at_utc']=acquisition.get('acquired_at_utc')
    data['analysis_at_utc']=datetime.now(timezone.utc).isoformat()
    data['conditions'].update({k:acquisition[k] for k in ('operating_modes','task_geometry','current_limit_evidence') if k in acquisition})
    for name, value in (('current_baseline.json',data),('calibration_summary.json',summary)):
        (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'calibration_report.md').write_text(
        '# 电流标定数据报告\n\n'+f'来源：{data["source"]}；样本数：{len(rows)}；状态：{data["status"]}。\n\n'
        +'本报告仅汇总输入数据，不自动认证夹持力、限流或任务成功；无测力数据不生成夹持力。\n'
        + ('\n尚无真实数据；请使用空CSV采集，不以默认值代替测量。\n' if not rows else
           '\n每型号/工况统计见 calibration_summary.json；接触/保持/保护阈值需独立审阅填写。\n'),encoding='utf-8')
    if rows:
        _plot(rows, output)
    return summary


def _plot(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for field, label in (('monotonic_s','Time (s)'),('angle_deg','Relative angle (deg)'),
                         ('velocity_deg_s','Velocity (deg/s)')):
        fig, ax = plt.subplots(figsize=(8,4))
        for motor in (10,11,9):
            for condition in MODES:
                r = [v for v in rows if int(v['motor_id']) == motor and v['condition'] == condition]
                if r:
                    ax.plot([float(v[field]) for v in r],[float(v['current_signed_a']) for v in r],
                            '.',ms=2,label=f'ID{motor} {condition}')
        ax.set(xlabel=label,ylabel='Signed current (A)',title='Calibration data: '+rows[0]['source'])
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(output/f'current_{field}.png',dpi=150)
        plt.close(fig)


def create_template(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output/'raw_current_data.csv'
    if path.exists():
        raise FileExistsError('不覆盖已有采集数据，请选择新目录')
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        csv.DictWriter(file,fieldnames=RAW_FIELDS).writeheader()
    (output/'conditions.json').write_text(json.dumps(dict(source='unmeasured_template',
        mechanically_supported=False, motion_range_verified=False, current_limit_evidence=None,
        current_limit_verified=False, condition=None, software_sha256=software_hash(),
        operator=None, specimen=None, hardware_models={}, operating_modes={}, task_geometry={}, verified_tick_bounds={},
        peak_current_a={}, notes='填写实测条件；不能将这些布尔项当作自动认证'),
        ensure_ascii=False,indent=2),encoding='utf-8')
    return analyze(path,output)


class CalibrationSession:
    """独立采集/低速单段接口。io必须已初始化；不调用NutController.run。

    每段必须人工调用并提供已验证tick范围、每台电流中止阈值和机械承托证据。
    loaded模式必须有独立实测限流证据。不靠刻意堵转采集电流。
    """
    def __init__(self, io, anchors, output, conditions, *, stop=None):
        if not conditions.get('mechanically_supported') or not conditions.get('motion_range_verified'):
            raise ValueError('独立采集需要确认承托和已验证运动范围')
        if conditions.get('source') not in ('hardware','mock'):
            raise ValueError('采集必须明确hardware或mock来源')
        if getattr(io,'data_source','hardware') != conditions['source']:
            raise ValueError('IO实际来源与采集声明不一致，禁止混入Mock数据')
        self.io, self.targets, self.conditions = io, dict(anchors), dict(conditions)
        self.anchors = dict(anchors)
        self.stop = stop
        self.output = Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        self.path = self.output/'raw_current_data.csv'
        if self.path.exists():
            raise FileExistsError('每次采集使用独立目录，不覆盖原始CSV')
        self.conditions.update(software_sha256=software_hash(),
            acquired_at_utc=datetime.now(timezone.utc).isoformat(),
            hardware_models={str(i):r['model'] for i,r in io.initial_rows.items()},
            operating_modes={str(i):v for i,v in io.operating_modes.items()})
        (self.output/'conditions.json').write_text(json.dumps(self.conditions,ensure_ascii=False,indent=2),encoding='utf-8')
        self.file = self.path.open('w',encoding='utf-8-sig',newline='')
        self.writer = csv.DictWriter(self.file,fieldnames=RAW_FIELDS)
        self.writer.writeheader()
        self.monitor = WholeBodyMonitor(io.initial_rows,io.operating_modes,anchors,
            {str(i):{'peak_a':v} for i,v in conditions.get('peak_current_a',{}).items()})

    def segment(self, condition, goals, *, seconds=3., acknowledged=False, annotation=None):
        if not acknowledged or condition not in MODES or not math.isfinite(seconds) or not 1 <= seconds <= 60:
            raise ValueError('每个标定段需要独立人工确认，时长1～60秒')
        allowed = (10,11) if condition in MODES[:4] else (9,)
        if not goals or not set(goals) <= set(allowed):
            raise ValueError('该标定工况的运动轴不匹配')
        if condition in ('contact_trial','wrist_unthreaded','wrist_threaded') and not (
                self.conditions.get('current_limit_verified') and self.conditions.get('current_limit_evidence')):
            raise ValueError('接触/带载标定需独立实测限流证据')
        start = dict(self.targets)
        for i, goal in goals.items():
            bounds = self.conditions.get('verified_tick_bounds',{}).get(str(i))
            peak = self.conditions.get('peak_current_a',{}).get(str(i))
            if bounds is None or peak is None or not 0 < peak <= (.30 if i == 9 else .20):
                raise ValueError('缺少实测范围/受限电流阈值，不能自动放宽历史保护')
            if type(goal) is not int or not bounds[0] <= start[i] <= bounds[1] or not bounds[0] <= goal <= bounds[1]:
                raise ValueError('标定目标不在操作者确认的范围')
            if abs(goal-start[i])*360/4096 > 10 and i == 9:
                raise ValueError('独立腕部标定每段最多10°，不得自动完整旋转')
            if 1.875*abs(goal-start[i])*360/4096/seconds > 1.374:
                raise ValueError('标定段超过1.374°/s，延长时长或缩小行程')
            if (condition == 'dynamic_open' and goal <= start[i]) or (condition == 'dynamic_close' and goal >= start[i]):
                raise ValueError('开/合标定方向与目标不一致')
            if condition == 'static_unloaded' and goal != start[i]:
                raise ValueError('静态标定不移动；先用独立空载动态段调整角度')
        if condition == 'wrist_threaded':
            if goals != {i:start[i] for i in goals}:
                raise ValueError('啮合工况仅采集已有受约束动作，禁止独立转腕而缺少轴向联动')
        began, last, elapsed = time.monotonic(), time.monotonic(), 0.
        arrived = 0
        try:
            while True:
                if self.stop is not None and self.stop.is_set():
                    raise InterruptedError('标定停止请求')
                now = time.monotonic()
                if now-began > seconds*4+3:
                    raise RuntimeError('标定段未在允许时间内到达，停止采集')
                if now-last > .3:
                    raise RuntimeError('标定控制周期超时')
                rows = self.io.read()
                self.monitor.check(rows,self.targets,time.monotonic())
                fraction = min(1.,elapsed/seconds)
                blend = fraction**3*(10-15*fraction+6*fraction*fraction)
                target = dict(start)
                for i, goal in goals.items():
                    target[i] = round(start[i]+(goal-start[i])*blend)
                    r = rows[i]
                    amps = current_a(self.io.initial_rows[i]['model'],r['current_raw'])
                    if abs(amps) >= self.conditions['peak_current_a'][str(i)]:
                        raise RuntimeError('标定达到中止电流；不允许故意堵转')
                    if abs(r['position']-self.targets[i]) > 12:
                        raise RuntimeError('标定跟随异常/接触，停止本段；先记录观察再评估')
                    sign = np.sign(goal-start[i])
                    a = (annotation(i,r,now) if callable(annotation) else annotation) or {}
                    if a.get('force_n') is not None and not a.get('force_source'):
                        raise ValueError('测力值必须注明独立仪器来源')
                    self.writer.writerow(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                        monotonic_s=now,source=self.conditions['source'],session_id=self.output.name,
                        condition=condition,motor_id=i,model=self.io.initial_rows[i]['model'],
                        goal_tick=self.targets[i],actual_tick=r['position'],
                        angle_deg=(r['position']-self.anchors[i])*360/4096,current_raw=r['current_raw'],
                        current_signed_a=amps,current_abs_a=abs(amps),
                        velocity_deg_s=r['velocity']*spec(self.io.initial_rows[i]['model']).velocity_unit_deg_s,
                        direction='open' if sign>0 else 'close' if sign<0 else 'hold',
                        temperature_c=r['temperature_c'],voltage_v=r['input_voltage_raw']*.1,
                        **{k:a.get(k) for k in ('contact','force_n','force_source','deformation','offset','slip')}))
                self.file.flush()
                if time.monotonic()-now > .3:
                    raise RuntimeError('标定写盘/回读延迟过大，未下发新目标')
                self.io.send(target)
                self.targets=target
                elapsed = min(seconds, elapsed+min(.05,now-last))
                last=now
                time.sleep(.05)
                if fraction == 1:
                    arrived = arrived+1 if all(abs(rows[i]['position']-goal)<=2 and abs(rows[i]['velocity'])<=1 for i,goal in goals.items()) else 0
                    if arrived>=3:
                        break
        except BaseException:
            self.io.close()  # 默认沿用原卸力；需要外部机械承托。
            raise

    def close(self):
        # 先退出硬件，再允许耗时分析；不把退出失败标记为成功。
        failed = self.io.close()
        self.file.close()
        if failed:
            raise RuntimeError(f'标定结束卸力未确认：{failed}；原始CSV保留，暂不分析')
        return analyze(self.path,self.output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--template',type=Path,help='创建新目录的待测模板和空CSV')
    group.add_argument('--analyze',type=Path,help='分析已有原始CSV；绝不打开串口')
    args=parser.parse_args()
    print(json.dumps(create_template(args.template) if args.template else analyze(args.analyze),ensure_ascii=False))


if __name__ == '__main__':
    main()
