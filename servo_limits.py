"""腿部舵机限位维护，由 initialize_robot.py 的限位选项调用。"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


FIELDS = {'drive': (10, 1), 'mode': (11, 1), 'offset': (20, 4),
          'max': (48, 4), 'min': (52, 4), 'torque': (64, 1),
          'status_return': (68, 1), 'error': (70, 1),
          'watchdog': (98, 1), 'velocity': (128, 4), 'position': (132, 4)}
STABLE_FIELDS = ('model', 'drive', 'mode', 'offset', 'min', 'max',
                 'torque', 'status_return', 'error', 'watchdog')
OUTPUT = Path(__file__).resolve().parent / 'matlab_sim' / 'output' / 'servo_limits'


def read_rows(bus, ids):
    rows = {}
    for i in ids:
        model = bus.read(i, 0, 2)
        expected = (1000,) if i % 6 == 3 else (1100, 1120)
        if model not in expected:
            raise RuntimeError(f'ID{i} 型号 {model} 不符合项目关节配置，停止读取其控制表')
        rows[i] = {'model': model, **{
            key: bus.read(i, *spec) for key, spec in FIELDS.items()}}
    return rows


def show_rows(rows):
    for i, r in rows.items():
        active = '单圈硬件限位生效' if r['mode'] == 3 else '当前模式不执行此硬件限位'
        print(f'ID{i}: min={r["min"]} ({r["min"]*360/4096:.3f}°), '
              f'max={r["max"]} ({r["max"]*360/4096:.3f}°), '
              f'model={r["model"]}, mode={r["mode"]}, drive={r["drive"]}, '
              f'offset={r["offset"]}, torque={r["torque"]}, '
              f'position={r["position"]}; {active}')


def make_plan(rows, legs, source, joints):
    """仅复制寄存器原值，不推断各腿机械坐标变换。"""
    plan = []
    for name, ids in legs.items():
        if name == source:
            continue
        for joint in joints:
            src, dst = legs[source][joint - 1], ids[joint - 1]
            a, b = rows[src], rows[dst]
            for i, r in ((src, a), (dst, b)):
                if not 0 <= r['min'] <= r['max'] <= 4095:
                    raise RuntimeError(f'ID{i} 限位不是有效的 0～4095 tick 区间')
            if a['model'] != b['model']:
                raise RuntimeError(f'J{joint}: ID{src}/ID{dst} 型号不同，不能直接复制')
            if a['drive'] != b['drive']:
                raise RuntimeError(f'J{joint}: ID{src}/ID{dst} Drive Mode 不同，不能直接复制')
            plan.append({'source': src, 'target': dst, 'leg': name, 'joint': joint,
                         'old_min': b['min'], 'old_max': b['max'],
                         'min': a['min'], 'max': a['max']})
    return plan


def changed(item):
    return (item['old_min'], item['old_max']) != (item['min'], item['max'])


def validate_write(rows, plan):
    for i, r in rows.items():
        if r['error'] or r['watchdog'] or abs(r['velocity']) > 1:
            raise RuntimeError(f'ID{i} 报警、Watchdog 非零或仍在运动，禁止复制')
    for item in plan:
        if not changed(item):
            continue
        i = item['target']
        r = rows[i]
        if r['torque'] != 0:
            raise RuntimeError(f'ID{i} 力矩未关闭；支撑好机器人并在 Wizard 中关闭目标舵机力矩')
        if r['status_return'] != 2:
            raise RuntimeError(f'ID{i} 需要 Status Return Level=2 才能确认写入应答')


def backup(rows, plan, port, baud):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    path = OUTPUT / f'limits_before_{now:%Y%m%dT%H%M%S_%fZ}_{uuid4().hex}.json'
    # 备份失败必须在任何设备写入之前中止。
    with path.open('x', encoding='utf-8') as f:
        json.dump({'schema_version': 1, 'acquired_at_utc': now.isoformat(),
                   'port': port, 'baud': baud, 'protocol': 2.0,
                   'operation': 'raw_position_limit_copy',
                   'before': rows, 'plan': plan}, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    return path


def write_pair(bus, item):
    """选择不产生 min > max 中间状态的写入顺序。"""
    i = item['target']
    order = ('max', 'min') if item['min'] > item['old_max'] else ('min', 'max')
    for field in order:
        if item[field] == item['old_' + field]:
            continue
        if bus.read(i, 64, 1) != 0:
            raise RuntimeError(f'ID{i} 力矩状态发生变化，停止写入')
        bus.write(i, *FIELDS[field], item[field])
    actual = (bus.read(i, 52, 4), bus.read(i, 48, 4))
    if actual != (item['min'], item['max']):
        raise RuntimeError(f'ID{i} 限位最终回读不一致：{actual}')


def copy_limits(bus, legs, source, joints, apply=False, port='', baud=0,
                confirm=input):
    ids = [ids[j - 1] for ids in legs.values() for j in joints]
    rows = read_rows(bus, ids)
    show_rows(rows)
    plan = make_plan(rows, legs, source, joints)
    print(f'\n模板 {source}；按同名关节复制原始 tick，不换算 Offset、方向或机械零位：')
    for item in plan:
        state = '待写入' if changed(item) else '一致，跳过'
        print(f'{item["leg"]} J{item["joint"]}: ID{item["source"]} -> '
              f'ID{item["target"]}: {item["old_min"]}..{item["old_max"]} -> '
              f'{item["min"]}..{item["max"]} [{state}]')
    print('模式4/5不执行这些硬件限位；各腿J2初始化角度不同，相同数值不代表相同机械范围。')
    if not apply:
        print('只读预览完成，未写设备。核对坐标后用相同参数加 --apply 执行。')
        return
    pending = [item for item in plan if changed(item)]
    if not pending:
        print('所有目标限位已一致，未写设备。')
        return
    validate_write(rows, plan)
    phrase = f'COPY {source}'
    answer = confirm(f'确认已核对目标腿坐标、上述范围适用且机器人有支撑；'
                     f'写入后保持目标力矩关闭。输入 {phrase} 执行，其他输入取消：')
    if answer.strip() != phrase:
        print('已取消，未写设备。')
        return
    # 人工核对期间可能重新接入 Wizard 修改参数，写入前复查整个批次。
    fresh = read_rows(bus, ids)
    for i in ids:
        if any(rows[i][key] != fresh[i][key] for key in STABLE_FIELDS):
            raise RuntimeError(f'ID{i} 参数在预览后变化，请重新预览；未写设备')
    validate_write(fresh, plan)
    path = backup(fresh, plan, port, baud)
    print(f'原始参数及计划已备份：{path}')
    completed = []
    current = None
    try:
        for item in pending:
            current = item['target']
            write_pair(bus, item)
            completed.append(current)
            print(f'ID{current} 已写入并回读确认')
        # 最后再检查全部对应关系，包含原先一致而跳过的目标。
        after = read_rows(bus, ids)
        for item in plan:
            for i in (item['source'], item['target']):
                if (after[i]['min'], after[i]['max']) != (item['min'], item['max']):
                    raise RuntimeError(f'ID{i} 最终批次回读与模板不一致')
        for i in ids:
            if any(after[i][key] != fresh[i][key]
                   for key in ('model', 'drive', 'mode', 'offset', 'torque')):
                raise RuntimeError(f'ID{i} 非限位配置在操作期间变化，请检查')
    except (Exception, KeyboardInterrupt):
        print(f'复制未完成；已逐项确认的ID：{completed}；最近处理ID：{current}。'
              f'应答失败的写入也可能已生效，请重新只读检查。原值备份：{path}。'
              '不自动回滚，不使能力矩。')
        raise
    print('复制完成，全部限位已回读核对；未发送运动目标、未修改模式/Offset/力矩。')


def run(bus, legs, args):
    joints = [int(name[1:]) for name in args.joints]
    if args.read_limits:
        selected = legs.values() if args.read_limits == 'ALL' else [legs[args.read_limits]]
        rows = read_rows(bus, [ids[j - 1] for ids in selected for j in joints])
        show_rows(rows)
        print('只读完成，未写设备。')
    else:
        copy_limits(bus, legs, args.copy_limits, joints, args.apply, args.port, args.baud)
