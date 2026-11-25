"""原地旋转实机入口：J4切向对齐，闭合轮爪差动滚动；导入不连接设备。"""
import argparse
from dataclasses import replace
import math
import threading
import time

import numpy as np

import initialize_robot as init
from cart_motion import Kinematics
from path_motion import (Hardware, settings, steering_base, TICK_DEG,
                         alignment_duration, check_feedback, PERIOD)

MOTION_SPEED_SCALE = 6.0  # 仅初始化后的任务轨迹：速度×6，加速度×36。


class SpinHardware(Hardware):
    # 本任务显式规定模式，不影响二维轨迹或推车的模式表。
    operating_modes = {i: (3 if i in init.POSITION_MODE_IDS else 4)
                       for i in init.ALL_IDS}


def spin_geometry(anchors, cfg):
    """按共享FK的轮心位置求切线；180°等价转向同时反转滚动符号。"""
    model = Kinematics()
    q = model.angles(anchors)
    centers = np.array([model.fk(k, q[k])[:2] for k in range(4)])
    radii = np.linalg.norm(centers, axis=1)
    if not np.isfinite(radii).all() or np.any(radii <= cfg.radius):
        raise ValueError('轮心旋转半径无效')
    headings = np.arctan2(centers[:, 0], -centers[:, 1])
    base = steering_base(headings, cfg)
    current = np.array([(anchors[ids[3]]-cfg.zero[k, 3])*TICK_DEG
                        for k, ids in enumerate(init.LEGS.values())])
    branches = np.rint((current-base)/180).astype(int)
    aligned = base+180*branches
    rolling_signs = cfg.left_sign*np.where(branches % 2, -1, 1)
    targets = dict(anchors)
    for k, ids in enumerate(init.LEGS.values()):
        targets[ids[3]] = int(cfg.zero[k, 3])+round(aligned[k]/TICK_DEG)
    return targets, radii, rolling_signs


def rotation_targets(start, angle_deg, radii, signs, cfg):
    targets = dict(start)
    for k, (left, right) in enumerate(init.WHEEL_PAIRS.values()):
        delta = round(signs[k]*radii[k]/cfg.radius*angle_deg/TICK_DEG)
        targets[left], targets[right] = start[left]+delta, start[right]-delta
    if any(not init.EXTENDED_BOUNDS[0] <= v <= init.EXTENDED_BOUNDS[1]
           for v in targets.values()):
        raise ValueError('旋转目标超出扩展位置范围，不自动换圈')
    return targets


def run(args):
    # 限制的是本入口的软件速度，不是实机安全范围。
    cfg = replace(settings(), wheel_speed=args.speed,
                  wheel_accel=2.*MOTION_SPEED_SCALE**2,
                  steer_speed=3.*MOTION_SPEED_SCALE,
                  steer_accel=1.*MOTION_SPEED_SCALE**2)
    hardware = SpinHardware(cfg, args.port, args.baud)
    cancel = threading.Event()
    print('自动流程：初始化 → J4切向对齐 → 持续原地旋转，Ctrl+C退出。')
    print('初始化配置阶段会卸力；正常退出或故障时尝试卸力，请保持可靠支撑。')
    try:
        anchors = hardware.initialize(cancel)
        aligned, radii, signs = spin_geometry(anchors, cfg)
        steering_rows = hardware.bus.snapshot(init.J4_IDS)
        for i in init.J4_IDS:
            init.check_position(i, anchors[i], steering_rows[i], 90., aligned)
        targets = dict(anchors)
        for k, (leg, ids) in enumerate(init.LEGS.items()):
            print(f'{leg}: J4相对初始化转动 {(aligned[ids[3]]-anchors[ids[3]])*TICK_DEG:+.2f}°；'
                  f'绕中心半径 {radii[k]:.1f} mm；左轮编码器方向 {signs[k]:+g}')
        print('无需输入命令；对齐后自动持续旋转，不按圈暂停。')
        phase, elapsed, stable = 'align', 0., 0
        start = dict(anchors)
        delta = max(abs(aligned[i]-start[i])*TICK_DEG for i in init.J4_IDS)
        duration = alignment_duration(delta, cfg)
        deadline = time.monotonic()+duration*4+30
        body_rate = (-1 if args.clockwise else 1)*cfg.wheel_speed*cfg.radius/max(radii)
        ramp = max(2./MOTION_SPEED_SCALE, 1.5*cfg.wheel_speed/cfg.wheel_accel)
        stalled_since = None
        last_status = 0.
        previous = time.monotonic()
        while not cancel.is_set():
            began = time.monotonic()
            dt = min(PERIOD, began-previous)
            previous = began
            rows = hardware.read()
            check_feedback(rows, targets, anchors, travelling=True,
                           operating_modes=hardware.operating_modes)
            if time.monotonic()-began > .3:
                raise RuntimeError('状态回读超过300 ms，停止任务')
            errors = {i: abs(rows[i]['position']-targets[i]) for i in hardware.moving_ids}
            settled = max(errors.values()) <= 15 and all(
                abs(rows[i]['velocity']) <= 1 for i in hardware.moving_ids)
            stable = stable+1 if settled else 0
            if began-last_status >= 5:
                print(f'{phase} | 实测上力 {sum(r["torque"] == 1 for r in rows.values())}/24'
                      f' | 最大运动轴误差 {max(errors.values())} tick', flush=True)
                last_status = began
            scale = max(0., min(1., (24-max(errors.values()))/12))
            if scale == 0:
                stalled_since = began if stalled_since is None else stalled_since
                if began-stalled_since > 10:
                    raise RuntimeError('运动跟随停滞超过10秒')
            else:
                stalled_since = None
            if phase == 'align':
                if began > deadline:
                    raise RuntimeError('转向对齐超时')
                # 只有已发到终点后的新回读才能计入到位确认。
                if elapsed < duration:
                    stable = 0
                elapsed = min(duration, elapsed+dt*scale)
                u = elapsed/duration
                blend = u**3*(10-15*u+6*u*u)
                targets = {i: start[i]+round((aligned[i]-start[i])*blend) for i in start}
                if elapsed >= duration and stable >= 3:
                    phase, elapsed = 'spin', 0.
                    start = dict(targets)
                    print('对齐完成，开始持续原地旋转；Ctrl+C退出。')
            else:
                elapsed += dt*scale
                # 速度平滑升至常数；累计角度不取模，不在360°处停顿。
                u = min(1., elapsed/ramp)
                travel_time = ramp*(u**3-.5*u**4)+max(0., elapsed-ramp)
                targets = rotation_targets(start, body_rate*travel_time, radii, signs, cfg)
            if cancel.is_set():
                break
            hardware.send(targets)
            time.sleep(max(0., PERIOD-(time.monotonic()-began)))
    finally:
        cancel.set()
        failed = hardware.close()
        print(f'卸力/清理未确认ID：{failed}' if failed else
              ('连接已关闭，已执行卸力清理。' if hardware.mutated else '未写入设备，连接已清理。'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=init.DEFAULT_PORT)
    parser.add_argument('--baud', type=int, default=1000000)
    parser.add_argument('--clockwise', action='store_true', help='顺时针持续旋转；默认逆时针')
    parser.add_argument('--speed', type=float, default=3.*MOTION_SPEED_SCALE,
                        help='最快轮的角速度上限，度/秒（默认18，原速度的6倍）')
    args = parser.parse_args()
    if not math.isfinite(args.speed) or not 0 < args.speed <= 5*MOTION_SPEED_SCALE:
        parser.error('--speed须在(0,30]度/秒内')
    try:
        run(args)
    except KeyboardInterrupt:
        print('用户中断。')
    except Exception as exc:
        parser.exit(1, f'原地旋转停止：{exc}\n')


if __name__ == '__main__':
    main()
