"""24舵机初始化：腿部回零、轮爪回闭合正位；到位后保持，输入END或Ctrl+C卸力。

目标为用户 init.py 指定的机器人零位，使用 Wizard 校准后的坐标。
不修改 Homing Offset；轮爪在模式4中先对称闭合，再反向等速回到最近的正位。
机器人须架空支撑：配置阶段会卸力，退出或异常时尝试卸力全部24个舵机。
--preview 离线；--inspect 只读检查24个舵机，不改变力矩。
--read-limits 只读限位；--copy-limits 预览复制，加 --apply 后确认写入，不初始化。
"""
import argparse
import inspect
import json
import math
import queue
import threading
import time
from pathlib import Path

DEFAULT_PORT = 'COM8'  # 当前单板：全部ID共用此串口；双板可显式传入COM7,COM8。

LEGS = {'L1': (0, 1, 2, 3), 'L2': (6, 7, 8, 9),
        'L3': (18, 19, 20, 21), 'L4': (12, 13, 14, 15)}
# 按 ID 取自用户 2026-10-21 提供的 init.py。
# 参考文件 leg3/leg4 与本项目 L3/L4 命名相反；这里保留项目的腿编号。
# 用户于2026-10-22确认：到位后的机械姿态就是 MATLAB q=0。
# 以下为各舵机在该机械零位的编码器显示角度，不能直接作为机械角 q。
# 2026-10-27：用户确认ID1、ID7机械零位均为校准后编码器90°。
ZERO_DEG = {0: 180, 1: 90, 2: 180, 3: 180,
            6: 180, 7: 90, 8: 180, 9: 180,
            18: 180, 19: 90, 20: 180, 21: 180,
            12: 180, 13: 110, 14: 180, 15: 180}
IDS = tuple(i for leg in LEGS.values() for i in leg)
J4_IDS = tuple(leg[3] for leg in LEGS.values())
WHEEL_PAIRS = {'L1': (4, 5), 'L2': (10, 11), 'L3': (23, 22), 'L4': (16, 17)}
WHEEL_IDS = tuple(i for pair in WHEEL_PAIRS.values() for i in pair)
ALL_IDS = IDS + WHEEL_IDS
# 360° 必须保留为 4096，不能取模为 0 或裁剪到 4095。
TARGETS = {i: round(ZERO_DEG[i] * 4096 / 360) for i in IDS}
OPERATING_MODE = 4  # J4与轮爪保持扩展位置模式。
POSITION_MODE_IDS = tuple(i for leg in LEGS.values() for i in leg[:3])
PROFILE_ACCELERATION = 3
INITIALIZE_SPEED_DEG_S = 10.0
WHEEL_SPEED_DEG_S = 5.0  # 独立于腿部：双侧同步回正恢复3档约4.122°/s。
POSITION_TOLERANCE = 8
ENABLE_TOLERANCE = 12
PHASE_TOLERANCE = 2 * POSITION_TOLERANCE
EXTENDED_BOUNDS = (-1048575, 1048575)
REGISTER_READ_TIMEOUT_MS = 200
FIELDS = {'model': (0, 2), 'drive': (10, 1), 'mode': (11, 1),
          'offset': (20, 4), 'velocity_limit': (44, 4), 'max': (48, 4),
          'min': (52, 4), 'torque': (64, 1), 'status_return': (68, 1),
          'error': (70, 1), 'watchdog': (98, 1), 'velocity': (128, 4),
          'position': (132, 4)}


def receive_status_packet(packet, port):
    """兼容新旧SDK的普通状态包接收，沿用SDK拆包及CRC校验。

    新版rxPacket必须显式传fast_option=False；旧版仅接收port。
    先检查签名，不通过捕获TypeError重试，避免重复接收或掩盖SDK内部错误。
    """
    receive = packet.rxPacket
    if 'fast_option' in inspect.signature(receive).parameters:
        return receive(port, False)
    return receive(port)


def expected_operating_mode(servo_id):
    """独立初始化默认模式；任务入口须显式传入自己的完整模式表。"""
    if servo_id not in ALL_IDS:
        raise ValueError(f'未知舵机ID：{servo_id}')
    return 3 if servo_id in POSITION_MODE_IDS else OPERATING_MODE


def resolve_operating_modes(modes=None):
    modes = ({i: expected_operating_mode(i) for i in ALL_IDS} if modes is None else dict(modes))
    if set(modes) != set(ALL_IDS) or any(type(v) is not int or v not in (3, 4) for v in modes.values()):
        raise ValueError('运行模式表必须覆盖全部24舵机，且只能使用Position=3或Extended Position=4')
    if any(modes[i] != 4 for i in J4_IDS + WHEEL_IDS):
        raise ValueError('连续转向J4和轮爪必须使用Extended Position模式4')
    return modes


def verify_operating_modes(bus, modes, ids, *, torque=None):
    """直接回读模式；任何不一致均阻止后续目标下发。"""
    for i in ids:
        actual = bus.read(i, 11, 1)
        if actual != modes[i]:
            raise RuntimeError(f'ID{i}模式回读不一致：要求{modes[i]}，实际{actual}；停止初始化')
        if torque is not None and bus.read(i, 64, 1) != torque:
            raise RuntimeError(f'ID{i}模式配置力矩回读不一致：要求{torque}；停止初始化')


def initialization_targets():
    """读取轮爪正位参考值；实机目标由wheel_stages按当前圈数另行计算。"""
    path = Path(__file__).resolve().parent / 'matlab_sim/data/wheel_claw_calibration.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('ticks_per_turn') != 4096:
        raise ValueError('轮爪正位记录的编码器分辨率不匹配')
    targets, refs = dict(TARGETS), {}
    for leg, pair in WHEEL_PAIRS.items():
        cfg = data['legs'][leg]
        if (cfg['left_id'], cfg['right_id']) != pair:
            raise ValueError(f'{leg} 轮爪正位ID映射不匹配')
        for i in pair:
            ref = cfg['servos'][str(i)]
            q = ref['closed_ticks']
            if type(q) is not int or not 0 <= q <= 4095 or ref['model'] != 1000:
                raise ValueError(f'ID{i} 轮爪正位数据无效')
            targets[i], refs[i] = q, dict(ref)
    return targets, refs


def wheel_stages(positions, refs):
    """用真实多圈读数规划闭合和回正；只对相位求周期余数，不对目标取模。

    开度=(左-左基准)+(右-右基准)，周期4096 tick，允许0～120°。
    先两侧减小以闭合；再左+d、右-d回最近等效正位，每侧不超过180°。
    返回两阶段目标和本次闭合相位分支，后者在运动监测中保持固定。
    """
    closed, upright, branches = {}, {}, {}
    for leg, (left, right) in WHEEL_PAIRS.items():
        if left not in positions and right not in positions:
            continue
        if left not in positions or right not in positions:
            raise ValueError(f'{leg}轮爪必须成对初始化')
        ql, qr = positions[left], positions[right]
        base = refs[left]['closed_ticks'] + refs[right]['closed_ticks']
        opening = (ql + qr - base) % 4096
        if opening >= 4096 - PHASE_TOLERANCE:
            opening -= 4096  # 闭合附近的微小负误差，不允许反向张开补偿。
        if opening > 4096 / 3 + PHASE_TOLERANCE:
            raise RuntimeError(f'{leg} 实测相对开度{opening*360/4096:.2f}°不在0～120°附近，'
                               '请核对闭合基准、方向和实际姿态')
        branches[leg] = ql + qr - opening
        amount = max(0, opening)
        closed[left] = ql - amount // 2
        closed[right] = qr - (amount - amount // 2)
        delta = (refs[left]['closed_ticks'] - closed[left] + 2048) % 4096 - 2048
        upright[left] = closed[left] + delta
        upright[right] = closed[right] - delta
        for i in (left, right):
            if not all(EXTENDED_BOUNDS[0] <= q <= EXTENDED_BOUNDS[1]
                       for q in (positions[i], closed[i], upright[i])):
                raise RuntimeError(f'ID{i} 多圈位置/目标超出模式4寄存器范围')
    return closed, upright, branches


def check_wheel_phase(positions, branches, ceilings, *, context=None):
    """检查固定连续分支上的开度；运动中不重新取模掩盖整圈偏差。"""
    for leg, (left, right) in WHEEL_PAIRS.items():
        if leg not in branches:
            continue
        phase = positions[left] + positions[right] - branches[leg]
        if not -PHASE_TOLERANCE <= phase <= ceilings[leg] + PHASE_TOLERANCE:
            exc = RuntimeError(f'{leg} 开合相位偏离本次行程：{phase*360/4096:.2f}° '
                               f'({phase:+g} tick，允许{-PHASE_TOLERANCE:g}～'
                               f'{ceilings[leg]+PHASE_TOLERANCE:g} tick)')
            exc.initialization_feedback = dict(
                context or {}, leg=leg, pair_ids=[left, right], phase_ticks=phase,
                positions=dict(positions), branches=dict(branches), ceilings=dict(ceilings),
                monotonic_s=time.monotonic())
            raise exc


def signed(value):
    """把寄存器返回的无符号32位整数转换为有符号整数，不访问设备。

    用于解析可能为负数的偏移、位置和速度；例如 0xFFFFFFFF 转为 -1。
    """
    return value - 2**32 if value >= 2**31 else value


def position_bounds(row):
    """根据单个舵机的读数 row，返回初始化软件允许的位置区间（tick）。

    默认设备限位0～4095对应本程序的0～4096坐标分支，以保留360°目标；
    已有自定义限位则原样使用。这里只计算范围，不修改设备限位。
    """
    # 只约束本次初始化的坐标分支，不代表标定后的机械安全范围。
    # 模式4不执行设备的单圈限位；已有自定义限位在软件中继续收紧。
    if (row['min'], row['max']) == (0, 4095):
        return 0, 4096
    return row['min'], row['max']


def continuous_steering(i, row):
    """只为已在模式4且无自定义单圈限位的J4使用连续坐标。"""
    return i in J4_IDS and row['mode'] == 4 and (row['min'], row['max']) == (0, 4095)


def initialization_bounds(i, row):
    return EXTENDED_BOUNDS if i in WHEEL_IDS or continuous_steering(i, row) else position_bounds(row)


def initialization_branch_targets(rows, targets):
    """J4选最近的等效零位，保留真实圈数；J1～J3和自定义限位不绕圈。"""
    result = dict(targets)
    for i in J4_IDS:
        if i in result and continuous_steering(i, rows[i]):
            current = rows[i]['position']
            result[i] = current + (result[i]-current+2048) % 4096 - 2048
    return result


def check_position(i, position, row, max_move, targets=None):
    """检查ID为 i 的舵机当前位置、目标位置及本次转动幅度，不访问设备。

    position 为当前位置（tick），row 为该舵机的参数读数，max_move 为
    允许的最大转动角度（°）。目标须事先选定连续分支；这里不裁剪或换圈。
    """
    targets = TARGETS if targets is None else targets
    low, high = initialization_bounds(i, row)
    if not low <= position <= high or not low <= targets[i] <= high:
        raise RuntimeError(f'ID{i} 当前/目标 {position}/{targets[i]} 不在本次直接回正的坐标范围 '
                           f'{low}..{high}；请核对姿态、圈数和设备限位，不自动绕圈')
    delta = (targets[i] - position) * 360 / 4096
    if abs(delta) > max_move:
        raise RuntimeError(f'ID{i} 需转动 {delta:+.2f}°，超过本次上限 {max_move:g}°；'
                           '请先核对实际姿态和圈数')


def validate(rows, max_move=180.0, targets=None, wheel_refs=None, *, operating_modes=None):
    """校验全部目标舵机，主入口传入24个目标，在任何写入之前发现问题。

    rows 按舵机ID索引，通常来自 Bus.snapshot()；max_move 的单位为度。
    检查型号、模式、偏移、报警、速度、通信应答配置及位置范围，汇总异常。
    本函数只检查已有数据，不访问设备；通过不代表已确认机械姿态或无碰撞。
    """
    if not math.isfinite(max_move) or not 0 < max_move <= 360:
        raise ValueError('单次转动幅度上限必须大于0且不超过360°')
    targets = TARGETS if targets is None else targets
    modes = resolve_operating_modes(operating_modes)
    wheel_refs = wheel_refs or {}
    problems = []
    for i in targets:
        r = rows[i]
        expected_models = (1000,) if i % 6 >= 3 else (1100, 1120)
        if r['model'] not in expected_models:
            problems.append(f'ID{i} 型号 {r["model"]} 不符合该关节配置')
        if r['drive'] != 0:
            problems.append(f'ID{i} Drive Mode={r["drive"]}，本程序要求0，请核对方向/速度配置')
        if r['mode'] not in (3, 4):
            problems.append(f'ID{i} 当前模式 {r["mode"]} 不是位置模式3/4')
        if i in WHEEL_IDS:
            ref = wheel_refs.get(i)
            if ref is None or any(r[key] != ref[key] for key in ('model', 'drive', 'offset')):
                problems.append(f'ID{i} 型号/方向/Offset与闭合正位记录不一致，不能计算相位')
        if not -1044479 <= r['offset'] <= 1044479:
            problems.append(f'ID{i} Homing Offset 超出设备有效范围')
        elif (r['mode'] == 3 or modes[i] == 3) and abs(r['offset']) > 1024:
            problems.append(f'ID{i} 模式3下 Offset={r["offset"]} 无效；模式3无法保持该偏移坐标，'
                            '请先在 Wizard 中确认模式与零位')
        if r['error'] or r['watchdog'] or abs(r['velocity']) > 1:
            problems.append(f'ID{i} 有硬件故障、Watchdog 非零或仍在运动')
        if r['status_return'] != 2 or r['velocity_limit'] < 1:
            problems.append(f'ID{i} 需 Status Return Level=2 且 Velocity Limit>0')
        if not 0 <= r['min'] <= r['max'] <= 4095:
            problems.append(f'ID{i} 限位值异常')
        try:
            check_position(i, r['position'], r, max_move, targets)
        except RuntimeError as exc:
            problems.append(str(exc))
    if problems:
        raise RuntimeError('\n'.join(problems))


class MultiPort:
    """为既有清理入口统一关闭两路串口、清空接收缓冲。"""
    def __init__(self, ports):
        self.ports = ports
        self.ser = self

    def closePort(self):
        try:
            self.ports[0].closePort()
        finally:
            self.ports[1].closePort()

    def reset_input_buffer(self):
        errors = []
        for port in self.ports:
            try:
                port.ser.reset_input_buffer()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]


class Bus:
    """封装DYNAMIXEL协议2.0通信：读取、写入、组写及腿部舵机卸力。"""

    def __init__(self, port, baud):
        """打开串口 port（如 COM7,COM8），设置主机通信波特率 baud。

        不改写舵机波特率，也不发送运动目标；使用结束后需关闭 self.port。
        打开串口或设置波特率失败时抛出异常。
        """
        names = [name.strip() for name in port.split(',')]
        if len(names) not in (1, 2) or any(not name for name in names):
            raise ValueError('串口须为单端口，或按ID0～11、12～23顺序指定两个逗号分隔的端口')
        if len(names) == 2:
            if names[0].upper() == names[1].upper():
                raise ValueError('两路串口不能相同')
            self.buses = []
            try:
                for name in names:
                    self.buses.append(Bus(name, baud))
            except Exception:
                for bus in self.buses:
                    bus.port.closePort()
                raise
            self.sdk, self.packet = self.buses[0].sdk, self.buses[0].packet
            self.port = MultiPort([bus.port for bus in self.buses])
            self.last_read_failure = None
            self.read_diagnostics = []
            return
        import dynamixel_sdk as sdk
        self.sdk = sdk
        self.port_name = names[0]
        self.port = sdk.PortHandler(names[0])
        self.packet = sdk.PacketHandler(2.0)
        self.last_read_failure = None
        self.read_diagnostics = []
        try:
            if not self.port.openPort():
                raise RuntimeError(f'无法打开 {self.port_name}')
            if not self.port.setBaudRate(baud):
                raise RuntimeError(f'无法设置波特率 {baud}')
        except Exception as exc:
            try:
                self.port.closePort()
            except Exception:
                pass  # SDK在串口尚未创建时关闭会报错，保留原始连接失败原因。
            raise RuntimeError(
                f'串口 {self.port_name} 连接失败：{exc}。'
                '若提示拒绝访问，通常是端口被其他程序占用；'
                f'请先在DYNAMIXEL Wizard中断开{self.port_name}，'
                '并关闭其他机器人控制程序，再重新初始化。'
                '此阶段未写入舵机寄存器。') from exc

    def routes(self, ids):
        """返回物理总线及其ID；单串口覆盖全部ID，双串口按截图分配。"""
        ids = tuple(ids)
        if any(i not in ALL_IDS for i in ids):
            raise ValueError('串口路由仅支持ID0～23')
        if not hasattr(self, 'buses'):
            return [(self, ids)]
        return [(bus, tuple(i for i in ids if i // 12 == index))
                for index, bus in enumerate(self.buses)
                if any(i // 12 == index for i in ids)]

    def read(self, i, address, size):
        """读取舵机 i 的一个寄存器并返回整数，不写入设备。

        address 是寄存器地址，size 是字节数（1、2或4）。通信失败最多
        尝试3次；设备返回错误则立即抛出异常。偏移、位置和速度解析为有符号值。
        """
        if size not in (1, 2, 4):
            raise ValueError('寄存器读取长度只能为1、2或4字节')
        value = int.from_bytes(self.read_block(i, address, size), 'little')
        return signed(value) if address in (20, 116, 128, 132) else value

    def read_block(self, i, address, size):
        """一次只读连续控制表，保留ID、长度、设备错误及SDK CRC检查。"""
        if hasattr(self, 'buses'):
            bus, _ = self.routes((i,))[0]
            return bus.read_block(i, address, size)
        if not 1 <= size <= 147:
            raise ValueError('连续读取长度必须为1～147字节')
        self.last_read_failure = None
        for attempt in range(3):
            raw, result, parse_error = [], self.sdk.COMM_RX_CORRUPT, None
            # 避开SDK read4ByteTxRx：它在确认payload长度之前就访问data[3]，
            # 短应答（包括错误包/迟到的其他读取应答）会直接IndexError。
            try:
                result = self.packet.readTx(self.port, i, address, size)
                if result == self.sdk.COMM_SUCCESS:
                    self.port.setPacketTimeoutMillis(REGISTER_READ_TIMEOUT_MS)
                    raw, result = receive_status_packet(self.packet, self.port)
            except (IndexError, ValueError) as exc:
                # SDK拆包本身也不能让畸形包转成没有ID/地址的Python异常。
                parse_error = f'{type(exc).__name__}: {exc}'
                result = self.sdk.COMM_RX_CORRUPT
                self.port.is_using = False
            packet = list(raw or [])
            reason = self.packet.getTxRxResult(result)
            device_error = 0
            if result == self.sdk.COMM_SUCCESS:
                if len(packet) < 11 or packet[:4] != [255, 255, 253, 0] or packet[7] != 0x55:
                    reason = '状态包头不完整或格式异常'
                elif packet[4] != i:
                    reason = f'应答ID不符：期待{i}，收到{packet[4]}'
                elif packet[8]:
                    device_error = packet[8]
                    reason = self.packet.getRxPacketError(device_error)
                else:
                    declared = packet[5]+256*packet[6]
                    # 已由SDK验证CRC并去填充。SDK会保留列表尾字节，故以
                    # 更新后的包头长度为准，绝不把CRC/残留尾字节当成寄存器值。
                    if declared != size+4 or len(packet) < declared+7:
                        reason = f'状态数据长度不符：期待{size}字节，包头声明{declared-4}字节'
                    else:
                        self.last_read_failure = None
                        return bytes(packet[9:9+size])
            detail = dict(id=i, address=address, size=size, attempt=attempt+1,
                          result=int(result), reason=reason, packet_error=device_error,
                          received_bytes=len(packet), packet_hex=bytes(packet[:160]).hex(' '))
            if parse_error is not None:
                detail['sdk_exception'] = parse_error
            self.last_read_failure = detail
            self.read_diagnostics.append(detail)
            del self.read_diagnostics[:-50]
            if device_error:
                raise RuntimeError(f'ID{i} 地址{address}: {reason}')
            # SDK clearPort()只是flush输出；原来的重试没有清除输入残留。
            # 失败批次等待接收预算结束后清空输入，再发送下一次只读请求。
            time.sleep(REGISTER_READ_TIMEOUT_MS/1000)
            self.port.ser.reset_input_buffer()
            self.port.is_using = False
        raise RuntimeError(f'ID{i} 读取地址{address}（{size}字节）连续3次失败：{reason}；'
                           f'最后状态包 {bytes(packet[:32]).hex(" ")}')

    def write(self, i, address, size, value):
        """写入单个寄存器并回读核对；此函数会改变设备配置或控制状态。

        i 为舵机ID，address/size 为地址/字节数，value 为寄存器原始值。
        目标位置回读允许1 tick误差，其余要求完全一致。失败时不自动重写；
        应答丢失也可能发生在写入已生效之后，因此抛出异常不代表设备未改变。
        """
        if hasattr(self, 'buses'):
            bus, _ = self.routes((i,))[0]
            return bus.write(i, address, size, value)
        if size not in (1, 2, 4):
            raise ValueError('寄存器写入长度只能为1、2或4字节')
        # SDK write*TxRx 使用约34ms自动超时；与读操作统一为显式200ms。
        # 只发一次，不因丢失应答而重发；由独占串口的同一线程接收并验证状态包。
        data = list((value & ((1 << (8*size))-1)).to_bytes(size, 'little'))
        raw, error, reason = [], 0, None
        started = time.perf_counter()
        result = self.packet.writeTxOnly(self.port, i, address, size, data)
        if result == self.sdk.COMM_SUCCESS:
            self.port.setPacketTimeoutMillis(REGISTER_READ_TIMEOUT_MS)
            try:
                raw, result = receive_status_packet(self.packet, self.port)
            except (IndexError, ValueError) as exc:
                result = self.sdk.COMM_RX_CORRUPT
                reason = f'SDK状态包解析失败：{type(exc).__name__}: {exc}'
                self.port.is_using = False
        packet = list(raw or [])
        if result != self.sdk.COMM_SUCCESS:
            reason = reason or self.packet.getTxRxResult(result)
        elif len(packet) < 11 or packet[:4] != [255, 255, 253, 0] or packet[7] != 0x55:
            reason = '写入状态包头不完整或格式异常'
        elif packet[4] != i:
            reason = f'写入应答ID不符：期待{i}，收到{packet[4]}'
        elif packet[8]:
            error = packet[8]
            reason = self.packet.getRxPacketError(error)
        elif packet[5]+256*packet[6] != 4:
            reason = '写入状态包长度异常，可能混入迟到的读取应答'
        if reason is not None:
            exc = RuntimeError(f'ID{i} 写地址{address}失败: {reason}；未重发，写入是否生效尚未确认')
            exc.communication = dict(operation='write', id=i, address=address, size=size,
                                     value=value, result=int(result), reason=reason, packet_error=error,
                                     timeout_ms=REGISTER_READ_TIMEOUT_MS,
                                     elapsed_ms=round((time.perf_counter()-started)*1000, 3),
                                     received_bytes=len(packet), packet_hex=bytes(packet[:160]).hex(' '))
            # 避免迟到的写应答被后续卸力回读误认；仅清理接收端，不再写入。
            try:
                time.sleep(REGISTER_READ_TIMEOUT_MS/1000)
                self.port.ser.reset_input_buffer()
            except Exception as cleanup_error:
                exc.communication['input_cleanup_error'] = str(cleanup_error)
            self.port.is_using = False
            raise exc
        actual = self.read(i, address, size)
        if abs(actual - value) > (1 if address == 116 else 0):
            raise RuntimeError(f'ID{i} 地址{address}回读 {actual} != {value}')

    def group(self, address, size, values):
        """向多个舵机的同一寄存器发送同步写指令，会改变设备状态。

        values 是 {舵机ID: 原始值} 字典；address/size 指定寄存器。
        本函数只确认发送结果，不逐个接收应答或回读；后续必须另行检查。
        用于批量发送位置目标或卸力命令，不保证各关节同时到达目标。
        """
        if hasattr(self, 'buses'):
            errors = []
            for bus, ids in self.routes(values):
                try:
                    bus.group(address, size, {i: values[i] for i in ids})
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]
            return
        group = self.sdk.GroupSyncWrite(self.port, self.packet, address, size)
        try:
            for i, value in values.items():
                data = list((value & ((1 << (size * 8)) - 1)).to_bytes(size, 'little'))
                if not group.addParam(i, data):
                    raise RuntimeError(f'ID{i} 组包失败')
            result = group.txPacket()
            if result != self.sdk.COMM_SUCCESS:
                raise RuntimeError(self.packet.getTxRxResult(result))
        finally:
            group.clearParam()

    def snapshot(self, ids=IDS):
        """只读采集指定ID的FIELDS；默认16腿部，24舵机主入口显式传入ALL_IDS。

        每个ID一次读取地址0～135，解析全部字段，24个ID只需24次请求。
        按ID顺序读取，任何应答失败即抛出异常；不是全机同一时刻的同步采样。
        不改变力矩或配置。
        """
        rows = {}
        for i in ids:
            data = self.read_block(i, 0, 136)
            row = {key: int.from_bytes(data[address:address+size], 'little')
                   for key, (address, size) in FIELDS.items()}
            for key in ('offset', 'velocity', 'position'):
                row[key] = signed(row[key])
            rows[i] = row
        return rows

    def release(self, ids=IDS):
        """卸力指定ID并返回未确认ID列表；24舵机主入口显式传入ALL_IDS。

        先组写 Torque Enable=0，再逐个回读，必要时单独补写。
        通信失联时无法保证卸力成功，会打印未确认的ID。
        卸力会失去主动支撑，机器人必须有外部支撑。
        """
        # 同一绝对卸力命令可重发，组写不依赖逐个应答。
        try:
            self.group(64, 1, {i: 0 for i in ids})
        except Exception as exc:
            print(f'卸力发送失败：{exc}')
        unconfirmed = []
        for i in ids:
            try:
                if self.read(i, 64, 1) != 0:
                    self.write(i, 64, 1, 0)
            except Exception:
                unconfirmed.append(i)
        if unconfirmed:
            print(f'无法确认这些舵机已停机卸力：{unconfirmed}。支撑机器人后切断舵机电源。')
        else:
            print(f'已回读确认全部{len(ids)}个舵机 Torque Enable=0。')
        return unconfirmed


def check_cancel(cancel):
    """供交互入口取消初始化；默认CLI调用不受影响。"""
    if cancel is not None and cancel.is_set():
        raise InterruptedError('用户要求结束，停止下发运动目标')


def initialize(bus, rows, speed, max_move=180.0, targets=None, wheel_refs=None, *, cancel=None,
               wheel_speed=WHEEL_SPEED_DEG_S, read_state=None, operating_modes=None, progress=None, speed_limit_deg_s=10.):
    """执行实机初始化：卸力配置、使能力矩、低速移动并检查到位。

    bus 是已打开的通信对象；rows 为初始化前读数；speed 为速度上限
    （°/s），wheel_speed 为轮爪每侧速度上限，max_move 为单次允许转动幅度（°）。
    read_state 可由任务入口提供，每次返回全体目标的最新位置、速度、模式、力矩和报警；
    不提供时沿用公共模块逐寄存器读取，不依赖任务模块。
    operating_modes 是任务提供的24舵机模式表；不传时独立初始化采用J1～J3模式3，其余模式4。
    progress 可接收阶段文字及诊断字段，供任务界面显示与记录耗时。
    流程：校验全部读数 → 卸力并按任务模式表配置、全体回读确认 → 将当前位置设为保持
    目标并检查配置前后位置变化 → 使能力矩 → 组写零位目标 → 循环检查。
    连续3轮位置误差不超过8 tick且速度读数绝对值不超过1时返回，保留力矩。
    异常或超时向调用方抛出，由 main() 尝试卸力；本函数不关闭串口。
    """
    targets = TARGETS if targets is None else targets
    modes = resolve_operating_modes(operating_modes)
    targets = initialization_branch_targets(rows, targets)
    ids = tuple(targets)
    has_wheels = any(i in WHEEL_IDS for i in ids)
    if has_wheels:
        close, upright, branches = wheel_stages({i: r['position'] for i, r in rows.items()}, wheel_refs)
        targets.update(close)
        for i in close:
            check_position(i, close[i], rows[i], max_move, upright)
    validate(rows, max_move, targets, wheel_refs, operating_modes=modes)  # 全部设备检查后才写入。
    if not math.isfinite(speed_limit_deg_s) or not 10 <= speed_limit_deg_s <= 20:
        raise ValueError('初始化任务速度上限必须为10～20 °/s')
    if not math.isfinite(speed) or not 1.374 <= speed <= speed_limit_deg_s:
        raise ValueError(f'速度必须为 1.374～{speed_limit_deg_s:g} °/s')
    if not math.isfinite(wheel_speed) or not 1.374 <= wheel_speed <= 10:
        raise ValueError('轮爪初始化速度必须为 1.374～10 °/s')
    speed_units = max(1, math.floor(speed / (0.229 * 6)))
    velocity_units = {i: min(speed_units, rows[i]['velocity_limit']) for i in ids}
    wheel_units = max(1, math.floor(wheel_speed / (0.229 * 6)))
    for left, right in WHEEL_PAIRS.values():
        if left in ids and right in ids:
            # 同一轮爪两侧使用共同的较低上限，以维持反向等速回正。
            pair_units = min(wheel_units, rows[left]['velocity_limit'], rows[right]['velocity_limit'])
            velocity_units[left] = velocity_units[right] = pair_units
    def report(text):
        if progress is not None:
            progress(text, stage=text)
    # 用户应先支撑机器人；关闭全部目标舵机力矩，防止旧目标启动。
    report('卸力并逐个回读确认')
    for i in ids:
        check_cancel(cancel)
        bus.write(i, 64, 1, 0)
    for i in ids:
        if bus.read(i, 64, 1) != 0:
            raise RuntimeError(f'ID{i}未确认卸力，禁止切换运行模式')
    report('配置任务模式和速度，逐个回读确认')
    for i in ids:
        check_cancel(cancel)
        target_mode = modes[i]
        if bus.read(i, 11, 1) != target_mode:
            bus.write(i, 11, 1, target_mode)
        if bus.read(i, 20, 4) != rows[i]['offset']:
            raise RuntimeError(f'ID{i} Homing Offset 在检查后发生变化，停止初始化')
        bus.write(i, 108, 4, PROFILE_ACCELERATION)
        bus.write(i, 112, 4, velocity_units[i])

    verify_operating_modes(bus, modes, ids, torque=0)
    # 后续坐标及运动监测依据已回读确认的新模式，不能继续使用切换前的状态。
    rows = {i: dict(r, mode=modes[i]) for i, r in rows.items()}

    report('核对配置后坐标并写入当前位置保持目标')
    start = {i: bus.read(i, 132, 4) for i in ids}
    if has_wheels:
        close, upright, branches = wheel_stages(start, wheel_refs)
        targets.update(close)
        for i in close:
            check_position(i, close[i], rows[i], max_move, upright)
    for i, position in start.items():
        check_cancel(cancel)
        check_position(i, position, rows[i], max_move, targets)
        if abs(position - rows[i]['position']) > ENABLE_TOLERANCE:
            raise RuntimeError(f'ID{i} 卸力/配置后坐标变化（可能是模式切换重置圈数），本次停止；请支撑并重新只读检查')
        bus.write(i, 116, 4, position)
    report('逐个上力并检查位置，随后开始回零')
    for i in ids:
        check_cancel(cancel)
        if abs(bus.read(i, 132, 4) - start[i]) > ENABLE_TOLERANCE:
            raise RuntimeError(f'ID{i} 使能前位置变化异常')
        bus.write(i, 64, 1, 1)
        if abs(bus.read(i, 132, 4) - start[i]) > ENABLE_TOLERANCE:
            raise RuntimeError(f'ID{i} 使能后位置变化异常')

    verify_operating_modes(bus, modes, ids, torque=1)
    move_stage(bus, rows, start, targets, velocity_units,
               branches if has_wheels else None, '腿部回零、轮爪对称闭合',
               cancel=cancel, read_state=read_state, progress=progress)
    if has_wheels:
        # 第一阶段到位并停稳以后，才发送保持闭合的反向等量回正目标。
        final_targets = dict(targets)
        final_targets.update(upright)
        current = {i: bus.read(i, 132, 4) for i in ids}
        check_wheel_phase(current, branches, {leg: 0 for leg in WHEEL_PAIRS})
        move_stage(bus, rows, current, final_targets, velocity_units, branches,
                   '轮爪保持闭合、反向等速回最近正位', rolling=True,
                   cancel=cancel, read_state=read_state, progress=progress)
        targets = final_targets
    verify_operating_modes(bus, modes, ids, torque=1)
    print(f'{len(ids)} 个舵机全部到位，保持力矩。')
    return targets


def initialization_diagnostics(label, targets, positions, velocities, elapsed, budget, state=None):
    """整理实际回读；无设备操作，不将卸力后的坐标冒充超时瞬间状态。"""
    errors = {i: targets[i]-positions[i] for i in targets}
    pending = [i for i in targets if abs(errors[i]) > POSITION_TOLERANCE or abs(velocities[i]) > 1]
    return dict(stage=label, targets=dict(targets), positions=dict(positions),
                errors=errors, velocities=dict(velocities), pending_ids=pending,
                position_tolerance_ticks=POSITION_TOLERANCE, velocity_tolerance_raw=1,
                elapsed_s=elapsed, timeout_s=budget, state=state)


def move_stage(bus, rows, start, targets, velocity_units, branches, label, rolling=False, *,
               cancel=None, read_state=None, progress=None):
    """同步下发一阶段目标并检查行程、相位、报警及停稳；失败交主入口卸力。

    两侧轮爪使用相同速度和加速度设置；真实跟随误差由相位监测约束。
    相位容差16 tick约1.41°，包含两侧位置误差，并非允许扩大最大开度。
    """
    ids = tuple(targets)
    ceilings = {leg: (0 if rolling else max(0, start[l] + start[r] - branches[leg]))
                for leg, (l, r) in WHEEL_PAIRS.items() if leg in branches} if branches else {}
    duration = max(abs(targets[i] - start[i]) * 360 / 4096 /
                   (velocity_units[i] * 0.229 * 6) for i in ids)
    print(f'{label}：行程约{duration:.0f}秒。')
    if branches:
        print('轮爪各侧速度上限：' + ', '.join(
            f'{leg}={velocity_units[left] * 0.229 * 6:.3f}°/s'
            for leg, (left, _) in WHEEL_PAIRS.items() if leg in branches))
    for i in WHEEL_IDS:
        if i in targets:
            print(f'  ID{i}: {start[i]} → {targets[i]} tick '
                  f'({(targets[i]-start[i])*360/4096:+.2f}°)')
    check_cancel(cancel)
    bus.group(116, 4, targets)
    started = time.monotonic()
    budget = duration * 2 + 20
    deadline = started + budget
    if progress is not None:
        progress(f'{label}：已下发目标，匀速行程估计{duration:.1f}秒；到位限时{budget:.1f}秒',
                 stage=label, targets=dict(targets), start=dict(start), timeout_s=budget)
    stable = 0
    last_report = 0
    feedback = None
    while time.monotonic() < deadline:
        check_cancel(cancel)
        errors, positions, velocities = {}, {}, {}
        stopped = True
        state = read_state() if read_state is not None else None
        if read_state is not None:
            if not isinstance(state, dict) or any(i not in state or not all(k in state[i] for k in
                   ('position', 'velocity', 'mode', 'torque', 'error')) for i in ids):
                raise RuntimeError('初始化状态组读不完整，停止本阶段')
            positions = {i: state[i]['position'] for i in ids}
        else:
            # 逐寄存器路径先连续读取位置，减少左右相位计算的采样时间差。
            for i in ids:
                positions[i] = bus.read(i, 132, 4)
        if branches:
            check_wheel_phase(positions, branches, ceilings, context=dict(
                stage=label, rolling=rolling, start=dict(start), targets=dict(targets),
                velocity_units=dict(velocity_units), state=state))
        for i in ids:
            mode = state[i]['mode'] if state is not None else bus.read(i, 11, 1)
            if mode != rows[i]['mode']:
                raise RuntimeError(f'ID{i}初始化运动中模式变化：要求{rows[i]["mode"]}，实际{mode}')
            error = state[i]['error'] if state is not None else bus.read(i, 70, 1)
            torque = state[i]['torque'] if state is not None else bus.read(i, 64, 1)
            if error or torque != 1:
                raise RuntimeError(f'ID{i} 硬件报警或意外卸力')
            position = positions[i]
            low, high = initialization_bounds(i, rows[i])
            if not low - POSITION_TOLERANCE <= position <= high + POSITION_TOLERANCE:
                raise RuntimeError(f'ID{i} 运动中超出初始化坐标范围')
            if (i in WHEEL_IDS or continuous_steering(i, rows[i])) and not min(start[i], targets[i]) - POSITION_TOLERANCE <= position <= max(start[i], targets[i]) + POSITION_TOLERANCE:
                raise RuntimeError(f'ID{i} 轮爪/连续转向关节偏离本阶段行程')
            errors[i] = abs(position - targets[i])
            velocity = state[i]['velocity'] if state is not None else bus.read(i, 128, 4)
            velocities[i] = velocity
            stopped = abs(velocity) <= 1 and stopped
        feedback = initialization_diagnostics(label, targets, positions, velocities,
                                             time.monotonic()-started, budget, state)
        stable = stable + 1 if max(errors.values()) <= POSITION_TOLERANCE and stopped else 0
        if stable >= 3:
            if progress is not None:
                progress(f'{label}：已到位并连续三轮停稳', **feedback)
            return
        if time.monotonic() - last_report >= 1:
            worst = max(errors, key=errors.get)
            text = (f'{label}：最大误差ID{worst}={errors[worst]} tick'
                    f'（{errors[worst]*360/4096:.2f}°），要求≤{POSITION_TOLERANCE} tick；'
                    f'待到位/停稳ID：{feedback["pending_ids"]}')
            if progress is not None:
                progress(text, **feedback)
            else:
                print(text)
            last_report = time.monotonic()
        time.sleep(0.1)
    details = ', '.join(f'ID{i}:目标{targets[i]}/实测{feedback["positions"][i]}'
                        f'/误差{feedback["errors"][i]:+d} tick/速度{feedback["velocities"][i]}'
                        for i in feedback['pending_ids']) if feedback else '未取得完整回读'
    exc = RuntimeError(f'{label}到位超时（要求误差≤{POSITION_TOLERANCE} tick、速度绝对值≤1，'
                       f'连续三轮）；{details}。停止初始化')
    exc.initialization_feedback = feedback
    raise exc


def hold_until_end(bus, targets, commands=None, wheel_refs=None):
    """到位后监测全部目标，END/结束或Ctrl+C退出；其他输入继续保持力矩。

    输入线程仅负责终端输入，串口始终由主线程使用；输入流关闭也退出卸力。
    commands可由离线测试提供队列，避免启动输入线程。卸力由main统一处理。
    """
    print('是否结束程序？输入 END 或“结束”后回车：全部舵机卸力并退出。')
    print('其他输入或不输入：继续保持全部力矩为1。Ctrl+C也会退出卸力。')
    if commands is None:
        commands = queue.Queue()

        def read_commands():
            """后台读取结束指令，不接触串口；EOF作为结束事件交给主线程。"""
            while True:
                try:
                    line = input()
                except (EOFError, OSError):
                    commands.put(None)
                    return
                commands.put(line)
                if line.strip().upper() in ('END', '结束'):
                    return

        threading.Thread(target=read_commands, daemon=True).start()
    while True:
        try:
            line = commands.get_nowait()
        except queue.Empty:
            line = False
        if line is None:
            print('终端输入已关闭，退出并卸力。')
            return
        if line is not False:
            if line.strip().upper() in ('END', '结束'):
                print('收到结束指令，开始卸力。')
                return
            print('继续保持。结束请输 END 或“结束”后回车。')
        positions = {i: bus.read(i, 132, 4) for i in targets}
        if wheel_refs:
            branches = {leg: round((targets[l] + targets[r] - wheel_refs[l]['closed_ticks']
                                   - wheel_refs[r]['closed_ticks']) / 4096) * 4096
                        + wheel_refs[l]['closed_ticks'] + wheel_refs[r]['closed_ticks']
                        for leg, (l, r) in WHEEL_PAIRS.items()}
            check_wheel_phase(positions, branches, {leg: 0 for leg in WHEEL_PAIRS})
        for i, target in targets.items():
            if bus.read(i, 70, 1) or bus.read(i, 64, 1) != 1:
                raise RuntimeError(f'ID{i} 保持期间报警或力矩不为1')
            if abs(positions[i] - target) > ENABLE_TOLERANCE:
                raise RuntimeError(f'ID{i} 保持期间位置偏离目标')
        time.sleep(0.2)


def main():
    """命令行入口：解析选项，选择离线预览、只读检查、限位维护或初始化。

    --preview 不打开串口；--inspect 只读检查；限位选项交给 servo_limits。
    不带上述选项则驱动24个舵机，到位后保持并等待END/结束，不自动退出。
    开始写入后正常结束、异常或Ctrl+C均尝试卸力24个，最后关闭串口；
    只读失败不改变力矩。限位维护有独立异常处理，不执行初始化卸力流程。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true', help='离线列出目标，不打开串口')
    mode.add_argument('--inspect', action='store_true', help='只读检查，不修改设备')
    mode.add_argument('--read-limits', choices=['ALL', *LEGS],
                      help='只读取指定腿或 ALL 的限位及坐标配置，不初始化')
    mode.add_argument('--copy-limits', choices=list(LEGS),
                      help='从指定模板腿复制到另外三腿，默认只读预览，不初始化')
    parser.add_argument('--joints', nargs='+', choices=['J1', 'J2', 'J3', 'J4'],
                        default=None, help='限位维护范围，默认 J1 J2 J3 J4；不含轮爪')
    parser.add_argument('--apply', action='store_true', help='仅用于限位复制，展示清单并确认写入')
    parser.add_argument('--port', default=DEFAULT_PORT, help='默认单板COM8承载全部ID；双板可指定COM7,COM8，分别连接ID0～11、12～23')
    parser.add_argument('--baud', type=int, default=1000000)
    parser.add_argument('--speed-deg-s', type=float, default=INITIALIZE_SPEED_DEG_S,
                        help='腿部初始化角速度上限，默认10°/s')
    parser.add_argument('--wheel-speed-deg-s', type=float, default=WHEEL_SPEED_DEG_S,
                        help='轮爪初始化每侧角速度上限，默认5°/s')
    parser.add_argument('--max-move-deg', type=float, default=180.0,
                        help='单次各关节转动幅度上限，默认180°；不是机械安全限位')
    args = parser.parse_args()
    if args.apply and not args.copy_limits:
        parser.error('--apply 只能与 --copy-limits 一起使用')
    if args.joints and not (args.read_limits or args.copy_limits):
        parser.error('--joints 只能用于限位读取或复制')
    args.joints = list(dict.fromkeys(args.joints or ['J1', 'J2', 'J3', 'J4']))
    if args.read_limits or args.copy_limits:
        from servo_limits import run
        print('限位维护：只处理选定腿部关节，轮爪不参与。请先断开 Wizard 的串口连接。')
        bus = None
        try:
            bus = Bus(args.port, args.baud)
            run(bus, LEGS, args)
        except (Exception, KeyboardInterrupt) as exc:
            print(f'限位维护未完成：{exc or "用户中断"}')
            raise SystemExit(1)
        finally:
            if bus is not None:
                bus.port.closePort()
        return
    if not math.isfinite(args.speed_deg_s) or not 1.374 <= args.speed_deg_s <= 10:
        parser.error('速度必须为 1.374～10 °/s')
    if not math.isfinite(args.wheel_speed_deg_s) or not 1.374 <= args.wheel_speed_deg_s <= 10:
        parser.error('轮爪初始化速度必须为 1.374～10 °/s')
    if not math.isfinite(args.max_move_deg) or not 0 < args.max_move_deg <= 360:
        parser.error('单次转动幅度上限必须大于0且不超过360°')
    targets, wheel_refs = initialization_targets()
    print('24舵机初始化：腿部保持原目标，J1～J3设模式3、J4设模式4，轮爪设模式4，先闭合再反向等速回最近正位；不修改Offset。')
    for name, ids in LEGS.items():
        print(name + ': ' + ', '.join(
            f'ID{i}={ZERO_DEG[i]:g}° ({TARGETS[i]} tick)' for i in ids))
        print('  轮爪正位基准（实际目标须读取多圈位置后计算）: ' + ', '.join(
            f'ID{i}={targets[i]*360/4096:.3f}° ({targets[i]} tick)' for i in WHEEL_PAIRS[name]))
    if args.preview:
        return
    print('请确保机器人已架空支撑、关节路径无干涉，Wizard 已断开串口。')
    bus = None
    mutated = False
    failed = False
    try:
        bus = Bus(args.port, args.baud)
        rows = bus.snapshot(ALL_IDS)
        targets = initialization_branch_targets(rows, targets)
        for i, r in rows.items():
            print(f'ID{i}: mode={r["mode"]}, offset={r["offset"]}, '
                  f'position={r["position"]} ({r["position"]*360/4096:.2f}°), '
                  f'limit={r["min"]}..{r["max"]}')
        print('本次J4连续零位目标：'+str({i: targets[i] for i in J4_IDS}))
        close, upright, _ = wheel_stages({i: r['position'] for i, r in rows.items()}, wheel_refs)
        targets.update(close)
        validate(rows, args.max_move_deg, targets, wheel_refs)
        for i in close:
            check_position(i, close[i], rows[i], args.max_move_deg, upright)
            print(f'ID{i}: 当前{rows[i]["position"]} → 闭合{close[i]} → 正位{upright[i]} tick')
        if args.inspect:
            print('只读检查通过，未写入配置或运动目标。')
            return
        mutated = True
        targets = initialize(bus, rows, args.speed_deg_s, args.max_move_deg, targets, wheel_refs,
                             wheel_speed=args.wheel_speed_deg_s)
        hold_until_end(bus, targets, wheel_refs=wheel_refs)
    except KeyboardInterrupt:
        print('用户Ctrl+C结束，准备退出。')
    except Exception as exc:
        failed = True
        print(f'初始化/保持未完成：{exc}')
    finally:
        try:
            if mutated:
                failed = bool(bus.release(ALL_IDS)) or failed
            else:
                print('本次未写入设备；原有力矩状态保持。')
        finally:
            if bus is not None:
                bus.port.closePort()
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
