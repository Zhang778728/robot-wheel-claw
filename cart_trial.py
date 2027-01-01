"""独立实机推车试验入口。只在点击初始化后连接设备，导入时仅加载固定参数。"""

import argparse
import json
import math
import queue
import re
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np

import cart_motion as cm
from cart_push import CartApp

DATA = cm.ROOT / "matlab_sim/data"
CAD = json.loads((DATA / "cart_mujoco.json").read_text(encoding="utf8"))
KIN = cm.Kinematics()
ZERO, _ = cm.init.initialization_targets()
PAIRS = tuple(cm.init.WHEEL_PAIRS.values())
HEIGHT = -cm.push_defaults()["ground_z_mm"]
ROD = CAD["handle_height_mm"]
RADIUS = cm.settings().radius

KEYS = (
    "rod_x_mm",
    "left_grip_y_mm",
    "pre_shift_right_mm",
    "entry_elbow_deg",
    "opening_tcp_deg",
    "grip_dx_mm",
    "wheel_above_axis_mm",
    "wrist_turn_deg",
    "remaining_open_deg",
)
PHASES = (
    "prepare",
    "prepare",
    "prepare",
    "L2_reach",
    "L2_reach",
    "L2_reach",
    "L2_reach",
    "L2_reach",
    "L2_support",
    "L2_support",
    "L2_support",
    "L1_reach",
    "L1_reach",
    "L1_reach",
    "L1_reach",
    "dual_hold",
    "dual_hold",
    "push",
)
NAMES = (
    "下蹲",
    "右后平移",
    "侧向预偏",
    "L2 抬臂",
    "L2 移至杆上方",
    "L2 张爪",
    "L2 接杆",
    "L2 合爪",
    "L2 持杆左移",
    "L2 转腕",
    "后腿准备",
    "L1 抬臂",
    "L1 张爪",
    "L1 接杆",
    "L1 合爪",
    "双爪直立",
    "后轮对正",
    "后轮推车",
)


PARAMS = tuple(CAD["trial_candidate"][key] for key in KEYS)
PHASE_LABELS = ("① L2 空载接杆", "② L2 单爪支撑", "③ L1 接杆、L2 持杆", "④ 双爪直立", "⑤ 推行前及推行")
Z_FIELDS = ((None, "z1_l2"), (None, "z2_l2"), ("z3_l1", "z3_l2"), ("z4_l1", "z4_l2"), ("z5_l1", "z5_l2"))
CAL_STEPS = (7, 11, 14, 16, 17)  # 1-based, before closing or starting the drive
CAL_FRAMES = 5
CAL_MODES = ("仅记录", "剩余高度差", "已验证总量", "实测机身系Z")
CAL_BATCH = re.compile(r"[\w-]{1,32}")
KINDS = ["body"] * 3 + [
    "rod_top_lift",
    "rod_top_traverse",
    "rod_rotate",
    "rod_capture",
    "rod_close",
    "body",
    "support_wrist",
    "rear_ready",
    "rod_top_lift",
    "rod_rotate",
    "rod_capture",
    "rod_close",
    "upright_hold",
    "rear_align",
    "rear_push",
]


def ik(k, x, y, z):
    return KIN.ik(
        k,
        np.array([x, y, z]),
        np.array([0.0, -180.0, 55.0, 0.0]),
        np.array([-88.0, -189.0, -82.0, -360.0]),
        np.array([88.0, 4.0, 93.0, 360.0]),
    )


def targets(params):
    x, y, right, elbow, angle, dx, offset, wrist, residual = params
    # 上杆时准备姿态比正常站姿低 10 mm。左移及后腿伸直时保持同一世界抓点。
    z = ROD + offset - HEIGHT
    l2 = ik(1, x + 20 + dx, y + right, z + 10)
    shifted = ik(1, x + 20 + dx, y + right - 20, z + 10)
    supported = ik(1, x + 20 + dx, y + right - 20, z)
    # 保留 L1 镜像偏航和最终双肩直立，按实际高度反算肘角。
    elbow_end = np.degrees(np.arccos((z - KIN.a2) / KIN.length))
    l1 = np.array([-supported[0], -180.0, elbow_end, 0.0])
    entry2 = l2.copy()
    entry2[1:3] = l2[1] - 2, elbow
    entry1 = l1.copy()
    entry1[1:3] = -182.0, elbow
    return entry2, l2, shifted, supported, entry1, l1


def configuration(params=PARAMS, *, z=None, speed=4.0, distance=0.0):
    x, y, right, elbow, angle, dx, offset, wrist, residual = params
    c = cm.push_defaults()
    if not (
        KIN.model_id == CAD["model_id"]
        and c["body_back_mm"] == c["body_lower_mm"] * 2 == 20
        and c["l1_body_left_mm"] == 20
        and c["rod_balance_extra_right_mm"] == 20
        and c["rod_balance_extra_back_mm"] == c["center_y_mm"] == 0
    ):
        raise ValueError("机身或准备动作已变更，请重新规划")
    c.update(
        near_handle_x_mm=x,
        body_right_mm=right - 20,
        rod_top_grip_y_offset_mm=y,
        rod_body_origin_height_after_prepare_mm=HEIGHT - 10,
        rod_z_compensation_mm=0.0,
        l1_extra_z_mm=0.0,
        rod_top_capture_offset_mm=offset,
        l2_support_j4_deg=0.0,
        handle_axis_height_mm=ROD,
        handle_diameter_mm=CAD["handle_diameter_mm"],
        width_mm=CAD["handle_length_mm"],
        handle_usable_length_mm=290,
    )
    left, right_id = PAIRS[1]
    # 只变更试验任务副本的开口方向，保留实测总开度。
    ticks = c["rod_opening_measured_ticks"]
    original = (
        KIN.claw_opening_zero_deg[1] + (ticks["10"] - ZERO[left] - ticks["11"] + ZERO[right_id]) * cm.TICK_DEG / 2
    )
    turn = round((angle - original) / cm.TICK_DEG)
    c["rod_opening_measured_ticks"] = {"10": ticks["10"] + turn, "11": ticks["11"] - turn}

    table = [[0.0 if not key else float((z or {}).get(key, 0.0)) for key in pair] for pair in Z_FIELDS]
    if not np.isfinite(table).all() or not 1 <= speed <= 4:
        raise ValueError("请检查 Z 补偿和提速目标，须为有限数字")
    # 接杆端点超出几何可达域时，在打开串口前即拒绝。完整路径仍需实读限位。
    _, left, _, support, _, right_pose = targets(params)
    for phase, values in enumerate(table):
        if phase == 4 and not distance:
            continue
        for k, field in enumerate(Z_FIELDS[phase]):
            if field:
                pose = right_pose if k == 0 else left if phase == 0 else support
                tip = KIN.fk(k, pose)
                tip[2] += values[k]
                try:
                    ik(k, *tip)
                except ValueError as exc:
                    raise ValueError(f"第{phase+1}组 L{k+1} 高度补偿后目标不可达，请核对填写值。") from exc
    c.update(
        trial_params=list(params),
        trial_z=table,
        trial_speed=speed,
        l1_grasp_enabled=True,
        push_distance_mm=distance,
        auto_l2_sequence=False,
    )
    cm.validate_config(c)
    return c


def correction_table(c):
    # 每个阶段结束时的绝对补偿。空载高点不加值，接杆下摆中渐入。
    z1, z2, z3, z4, z5 = np.asarray(c["trial_z"])
    return np.array([[0.0, 0.0]] * 6 + [z1, z1, z1, z1, z2, [0.0, z3[1]], [0.0, z3[1]], z3, z3, z4, z5, z5])


def adjusted_samples(stage, i, c, rows, current, model):
    z = correction_table(c)
    before = z[i - 1] if i else np.zeros(2)
    wrist, opening = c["trial_params"][-2:]
    knots = stage.curves[0].x
    bounds = []
    for k, ids in enumerate(list(cm.init.LEGS.values())[:2]):
        ticks = np.array([cm.init.initialization_bounds(j, rows[j]) for j in ids])
        bounds.append(
            np.sort((ticks - model.zero[k, :, None]) * model.encoder_sign[k, :, None] * cm.TICK_DEG, axis=1).T
        )
    result = []
    for t in knots:
        blend = 35 * t**4 - 84 * t**5 + 70 * t**6 - 20 * t**7

        def after(n):
            return blend if i == n else float(i > n)

        sample = {j: float(curve(t)) for j, curve in zip(cm.IDS, stage.curves)}
        sample[9] += wrist * 0.5 * (after(4) + after(9)) / cm.TICK_DEG
        sample[3] -= wrist * after(11) / cm.TICK_DEG
        for k, close in ((1, 7), (0, 14)):
            for j in PAIRS[k]:
                sample[j] += opening * after(close) / (2 * cm.TICK_DEG)
        dz = before + (z[i] - before) * blend
        for k, offset in enumerate(dz):
            if abs(offset) < 1e-9:
                continue
            pose = model.angles(sample)[k]
            target = model.fk(k, pose) + [0.0, 0.0, offset]
            choices = dict(model.ik_candidates(k, target, pose, *bounds[k]))
            if (0, 1) not in choices:
                raise ValueError(f"第{i+1}段 L{k+1} 补偿 {offset:+.2f} mm 后原分支不可达，请检查补偿与设备限位")
            q = choices[(0, 1)]
            for axis, j in enumerate(cm.init.LEGS[f"L{k+1}"]):
                sample[j] = model.zero[k, axis] + model.encoder_sign[k, axis] * q[axis] / cm.TICK_DEG
        result.append(sample)
    # 已经保持的轴沿用上一段量化终点，消除重复舍入引入的 1 tick 跳动。
    for j in cm.IDS:
        vals = [v[j] for v in result]
        if max(vals) - min(vals) < 1e-6:
            if abs(current[j] - vals[0]) > 1.5:
                raise ValueError(f"第{i+1}段 ID{j} 保持目标不连续")
            for v in result:
                v[j] = current[j]
    return result


def check_adjusted(stage, i, previous, rows, model):
    if stage.sample(0.0) != previous or stage.sample(stage.duration) != stage.goal:
        raise ValueError(f"第{i+1}段起止目标不连续")
    config = stage.geometry_config
    grid = np.linspace(0, 1, len(config["_time_knots"]))
    last = model.angles(previous)
    for t in np.linspace(0, stage.duration, 2 * len(stage.curves[0].x) - 1):
        sample = stage.sample(t)
        cm.check_cart_limits(stage.name, sample, rows, True)
        q = model.angles(sample)
        if np.max(abs(q - last)) > cm.IK_MAX_STEP_DEG:
            raise ValueError(f"第{i+1}段关节分支发生跳变")
        last = q
        if i >= 6 and cm.front_leg_clearance(model, q, RADIUS) < 5:
            raise ValueError(f"第{i+1}段补偿后前腿包络过近")
        for k in (0, 1):
            if i >= (14 if k == 0 else 7) or (i == (13 if k == 0 else 6) and t == stage.duration):
                # 补偿按轮心 Z 给定，使用随相位变化的代理杆复核持杆几何。
                u = np.interp(t / stage.duration, config["_time_knots"], grid)
                a, b = config["_z_start"][k], config["_z_end"][k]
                level = a + (b - a) * (35 * u**4 - 84 * u**5 + 70 * u**6 - 20 * u**7)
                frame = dict(config, rod_z_compensation_mm=level)
                if i == 10:
                    rise = min(
                        model.fk(j, np.asarray(config["_rear_prepare_start_q"])[j])[2] - model.fk(j, q[j])[2]
                        for j in (2, 3)
                    )
                    frame["rod_body_origin_height_after_prepare_mm"] += rise - config["_rear_prepare_body_rise_mm"]
                if not cm.capture_geometry(model, k, q[k], frame, RADIUS)["ok"]:
                    raise ValueError(f"第{i+1}段 L{k+1} 补偿后不满足杆截面条件")


def build_trial(c, initial, rows, model, *, retime=True):
    entry2, l2, _, _, entry1, l1 = targets(c["trial_params"])
    stages = cm.build_plan(
        c, initial, rows, model, upright_targets={"L2": [entry2[:3], l2[:3]], "L1": [entry1[1:3], l1[1:3]]}
    )
    if [s.kind for s in stages] != (KINDS if c["push_distance_mm"] else KINDS[:16]):
        raise ValueError("原动作顺序有变化，请重新核对分段补偿")
    z = correction_table(c)
    current = dict(initial)
    output = []
    for i, original in enumerate(stages):
        cfg = dict(original.geometry_config, _trial_step=i+1,
                   _z_start=z[i - 1].tolist() if i else [0.0, 0.0], _z_end=z[i].tolist())
        if i + 1 in CAL_STEPS:
            # Same uncorrected, unrounded endpoint as adjusted_samples, including body motion.
            q0 = model.angles({j: float(curve(1.0)) for j, curve in zip(cm.IDS, original.curves)})
            cfg["_cal_z0_mm"] = [float(model.fk(k, q0[k])[2]) for k in (0, 1)]
        if original.leg in (0, 1):
            cfg["rod_z_compensation_mm"] = float(z[i, original.leg])
        samples = adjusted_samples(original, i, c, rows, current, model)
        tcp = None if original.tcp_goal is None else np.array(original.tcp_goal, copy=True)
        if tcp is not None:
            if tcp.ndim == 2:
                tcp[:2, 2] += z[i]
            elif original.leg in (0, 1):
                tcp[2] += z[i, original.leg]
        gate = original.gate or "请检查支撑、接杆位置和周围净空，再确认下一步。"
        if i == 7:
            gate = "L2 已按候选角度收爪，仍有开口。确认杆已入爪、抓持可靠且外部承托就位后再左移。"
        if i == 14:
            gate = "双爪留缝持杆。确认均已抓稳、后轮接地，再调整双爪承重。"
        if i == 15:
            gate = "确认双爪承重、后轮净空。对正时将同步过渡到推行 Z 补偿。"
        label = f"{i+1:02d} {NAMES[i]} · Z(L1/L2) {z[i,0]:+g}/{z[i,1]:+g} mm"
        if i + 1 < len(stages):
            gate += f" 下一段 {NAMES[i+1]}，Z(L1/L2) {z[i+1,0]:+g}/{z[i+1,1]:+g} mm。"
        stage = cm.interpolate_cart_stage(
            label,
            original.kind,
            original.leg,
            current,
            samples,
            rows,
            cfg,
            c["motion_speed_scale"],
            gate=gate,
            tcp=tcp,
        )
        stage.name = label
        stage.geometry_config["_time_knots"] = stage.curves[0].x.tolist()
        if retime:
            profiles = cm.stage_profiles(
                c["_base_profiles"], c["_rotate_profiles"], stage.kind, stage.leg, cfg, rows
            )
            cm.timed_curves(stage, profiles)
        check_adjusted(stage, i, current, rows, model)
        output.append(stage)
        current = stage.goal
    if retime:
        reference = CAD["reference_seconds"][: len(stages)]
        if len(stages) == 18:
            reference[-1] *= c["push_distance_mm"] / cm.PUSH_STEP_MM
        shortest = sum(s.duration for s in output)
        scale = max(1.0, sum(reference) / c["trial_speed"] / shortest)
        for stage, old in zip(output, reference):
            stage.duration *= scale
            stage.geometry_config.update(_trial_reference_s=old, _trial_planned_s=stage.duration)
    return output


def calibration_labels(phase, applied, reference, entries):
    """One supervised target per arm, never one per telemetry frame."""
    labels = {}
    for k, key in enumerate(Z_FIELDS[phase]):
        if key is None:
            continue
        mode, text = entries[k]
        value = None if not text.strip() else float(text)
        if mode not in CAL_MODES or (mode == CAL_MODES[0]) != (value is None):
            raise ValueError("仅记录时留空，填写毫米数时请选择测量依据")
        current = applied[k]
        total = value
        if mode == "剩余高度差":
            total = current + value
        elif mode == "实测机身系Z":
            total = current + (reference[k] - value)
        if total is not None and not math.isfinite(total):
            raise ValueError("标定值须为有限数字")
        labels[key] = dict(mode=mode, input_mm=value, reference_mm=reference[k],
                           applied_mm=current, target_mm=total)
    return labels


def calibration_sample(session, step, frames, labels, config):
    # Capture the same five complete frames for both sides. Keep the ticks for replay.
    samples = []
    for stamp, joints in frames:
        ticks = {j["id"]: j["actual_tick"] for j in joints}
        amps = {j["id"]: j["current_a"] for j in joints}
        angles = KIN.angles(ticks)
        samples.append(dict(monotonic_s=stamp, ticks=ticks, current_a=amps,
                            encoder_deg={i: v * cm.TICK_DEG for i, v in ticks.items()},
                            joint_deg=angles.tolist()))
    phase = CAL_STEPS.index(step)
    for k, key in enumerate(Z_FIELDS[phase]):
        if key is None:
            continue
        _, j2, j3, _ = cm.init.LEGS[f"L{k+1}"]
        features = []
        for row in samples:
            # Z = -a2 cos(q2) - L cos(q2+q3) + const. Mechanical angles in radians.
            q2, q3 = np.deg2rad(row["joint_deg"][k][1:3])
            dz3 = KIN.length * math.sin(q2 + q3)
            dz2 = KIN.a2 * math.sin(q2) + dz3
            features.append([dz2 * row["current_a"][j2], dz3 * row["current_a"][j3]])
        labels[key]["features"] = np.mean(features, axis=0).tolist()
    return dict(session=session, step=step, recorded_at=time.time(), labels=labels, frames=samples,
                speed=config["trial_speed"], trial_z=config["trial_z"], distance_mm=config["push_distance_mm"])


def fit_calibration(points):
    """Fit one static load case. Reject poorly supported slopes using held-out runs."""
    x = np.array([p["features"] for p in points])
    y = np.array([p["target_mm"] for p in points], dtype=float)
    result = dict(n=len(points), mean_mm=float(y.mean()), model="phase_mean",
                  status="不足 6 次独立标定")
    if len(y) < 6:
        return result

    def solve(a, b):
        scale = a.std(axis=0)
        if np.min(scale) < 1e-6:
            return None
        centered = (a - a.mean(axis=0)) / scale
        if np.linalg.cond(centered) > 30:
            return None
        slopes = np.linalg.lstsq(centered, b - b.mean(), rcond=None)[0] / scale
        return np.r_[b.mean() - a.mean(axis=0) @ slopes, slopes]

    result["status"] = "电流或姿态变化不足，无法区分两关节影响"
    coeff = solve(x, y)
    if coeff is None:
        return result
    errors, baseline = [], []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        test = solve(x[keep], y[keep])
        if test is None:
            return result
        errors.append(abs(y[i] - np.r_[1.0, x[i]] @ test))
        baseline.append(abs(y[i] - y[keep].mean()))
    result.update(loo_mae_mm=float(np.mean(errors)), mean_loo_mae_mm=float(np.mean(baseline)))
    if result["loo_mae_mm"] >= result["mean_loo_mae_mm"]:
        result["status"] = "逐次留出误差未优于分组均值"
        return result
    result.update(model="static_linear", status="仅供复核", coefficients=coeff.tolist(),
                  feature_min=x.min(axis=0).tolist(), feature_max=x.max(axis=0).tolist(),
                  formula_mm=f"{coeff[0]:.8g} {coeff[1]:+.8g}*X2 {coeff[2]:+.8g}*X3")
    return result


def save_calibration(folder, batch, sample):
    """Called outside hardware and GUI loops. Publish data and estimates together."""
    if not CAL_BATCH.fullmatch(batch):
        raise ValueError("批次限 1～32 个汉字、字母、数字、下划线或短横线")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"calibration_{batch}.json"
    spec = dict(version=1, model=KIN.model_id, params=list(PARAMS),
                a2_mm=KIN.a2, length_mm=KIN.length, steps=list(CAL_STEPS))
    data = dict(spec=spec, runs={}, features="Xj = mean((dZ_mm/dqj_rad) * Ij_A), j=2,3",
                formula="C_mm = b0 + b2*X2 + b3*X3", fits={})
    if path.exists():
        data = json.loads(path.read_text(encoding="utf8"))
        if data["spec"] != spec:
            raise ValueError("同名批次的模型或轨迹已变更，请换批次")
    # Re-saving a stop replaces its labels. Neither repeats nor five frames inflate n.
    runs = data["runs"]
    runs.setdefault(sample["session"], {})[str(sample["step"])] = sample
    fits = {}
    for step, keys in zip(CAL_STEPS, Z_FIELDS):
        for key in filter(None, keys):
            values = [run[str(step)]["labels"][key] for run in runs.values() if str(step) in run]
            points = [p for p in values if p["target_mm"] is not None]
            if points:
                fits[key] = fit_calibration(points)
    data["fits"] = fits
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    temp.replace(path)
    return path, fits


class TrialController(cm.CartController):
    output_dir = cm.ROOT / "matlab_sim/output/cart_trial"
    plan_method = "cart_cad_staged_z"
    planning_text = "正在按实读限位预检各段 Z 补偿、开度和速度"

    def __init__(self, c, port, baud):
        super().__init__(c, port, baud)
        self.segment_started = None
        self.segment_elapsed = 0.0
        self.segment_name = ""
        self.cal_session = str(time.time_ns())
        self.cal_refs = {}
        self.cal_waiting = False
        self.cal_window = (None, ())
        self.ready_text = "预检通过。检查初始杆位、可靠承托和四足净空，点击继续仅执行下蹲。"
        self.done_text = "已到试验终点，保持力矩。卸力前承托机身并固定小车。"

    def emit(self, kind, **values):
        if kind == "configuration":
            values["original_motion_limits"] = values.pop("motion_limits")
            values["trial_requested_speedup"] = self.config["trial_speed"]
        if kind == "state":
            self.cal_waiting = values["state"] in ("waiting", "align_ready", "push_ready", "done")
            self.cal_window = (None, ())
            if values["state"] == "align_ready":
                right, left = self.config["trial_z"][4]
                values["text"] = (f"确认双爪抓稳、后轮接地且机身无前倾，再点击后轮对正。"
                                  f"对正时将同步过渡至第⑤组补偿 L1 {right:+g}、L2 {left:+g} mm。")
            now = time.monotonic()
            if self.segment_started is not None:
                self.segment_elapsed += now - self.segment_started
                self.segment_started = None
            if values["state"] == "moving":
                if not self.segment_name:
                    self.segment_name = values["text"]
                self.segment_started = now
            elif self.segment_name and values["state"] in ("waiting", "align_ready", "push_ready", "done"):
                super().emit(
                    "notice",
                    text=f"{self.segment_name} 实耗 {self.segment_elapsed:.2f} s（含跟随及停稳）",
                    trial_motion_s=self.segment_elapsed,
                )
                self.segment_name = ""
                self.segment_elapsed = 0.0
        if kind in ("error", "released"):
            self.cal_waiting = False
            self.cal_window = (None, ())
        super().emit(kind, **values)

    def check(self, rows, targets, initial, stage):
        super().check(rows, targets, initial, stage)
        if not self.config.get("cal_batch") or not self.cal_waiting or not stage:
            return
        step = stage.geometry_config.get("_trial_step")
        if step not in CAL_STEPS:
            return
        previous, frames = self.cal_window
        stamp = self.last_feedback["monotonic_s"]
        if (self.last_timing["cycle_s"] > cm.CYCLE_PAUSE_SECONDS or targets != stage.goal
                or any(abs(r["velocity"]) > 1 or r.get("current_raw") is None
                       or r.get("device_goal") != targets[i] or r.get("velocity_trajectory") != 0
                       or r.get("position_trajectory") != targets[i] for i, r in rows.items())
                or not self.endpoint_ok(stage, rows)):
            self.cal_window = (step, ())
            return
        if step != previous or (frames and stamp - frames[-1][0] > cm.CYCLE_PAUSE_SECONDS):
            frames = ()
        # joint_diagnostics creates a fresh list per cycle. No bus or disk access here.
        self.cal_window = (step, (*frames, (stamp, self.last_joints))[-CAL_FRAMES:])

    def make_plan(self, initial):
        c = dict(
            self.config, _base_profiles=dict(self.io.base_profiles), _rotate_profiles=dict(self.io.rotate_profiles)
        )
        stages = build_trial(c, initial, self.io.initial_rows, self.model)
        self.cal_refs = {n: stages[n-1].geometry_config["_cal_z0_mm"] for n in CAL_STEPS if n <= len(stages)}
        reference = sum(s.geometry_config["_trial_reference_s"] for s in stages)
        duration = sum(s.duration for s in stages)
        for stage in stages:
            scale = stage.geometry_config["_trial_reference_s"] / stage.duration
            stage.name += f" · 原段用时/计划 {scale:.2f}×"
            stage.geometry_config["_trial_profile_velocity"] = cm.stage_profiles(
                self.io.base_profiles,
                self.io.rotate_profiles,
                stage.kind,
                stage.leg,
                stage.geometry_config,
                self.io.initial_rows,
            )
        self.ready_text = (
            f"原路线 {reference:.1f} s，试验计划 {duration:.1f} s，预计 {reference/duration:.2f} 倍"
            "（纯运动，不计等待）。" + self.ready_text
        )
        self.emit(
            "trial_timing",
            planned_s=duration,
            reference_s=reference,
            target_scale=c["trial_speed"],
            planned_scale=reference / duration,
            profile_limits={i: r["velocity_limit"] for i, r in self.io.initial_rows.items()},
        )
        return stages

    def continue_blocked(self, stage, rows):
        if not self.endpoint_ok(stage, rows) or any(abs(r["velocity"]) > 1 for r in rows.values()):
            return dict(text="当前回读未满足原阶段到位和停稳条件，保持并禁止继续。")
        return super().continue_blocked(stage, rows)


class TrialApp(CartApp):
    def __init__(self, root, port, baud):
        self.root, self.port, self.baud = root, port, baud
        self.controller, self.closing, self.error, self.state = None, False, "", "idle"
        root.title("轮爪机器人 · CAD 推车分段试验【实机】")
        root.geometry("1120x940")
        frame = ttk.Frame(root, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="推车分段试验    /    24 舵机    /    每段人工确认", font=("", 14, "bold")).pack(
            anchor="w"
        )
        for text in (
            f"起始杆轴相对机身 X={PARAMS[0]:.1f} mm，Y=0，沿 Y，离地 {ROD} mm，长 420 mm，直径 25 mm。参考抓点 Y≈±{PARAMS[1]:.1f} mm。",
            f"实机未验证。保留约 {PARAMS[8]:.1f}° 开度，无夹持力反馈。杆位 X 或 Z 偏 3 mm 时模型出现干涉。请先移开小车低速核对，全程防倾承托。",
            "初始化即驱动实机。J1～J3 模式 3，J4 和轮爪模式 4。暂停或单次丢包保持目标；结束、Esc、关窗或严重故障会尝试卸力。",
            "Z 填相对零补偿轨迹的总修正量（mm），正值上抬，各段不累加。默认全 0，不沿用旧 60 mm。初始化后本次参数锁定。",
        ):
            ttk.Label(frame, text=text, wraplength=1080).pack(anchor="w", pady=2)
        panel = ttk.Frame(frame)
        panel.pack(fill="x", pady=7)
        self.values, self.entries = {}, []

        def field(key, value, row, col):
            var = tk.StringVar(value=value)
            box = ttk.Entry(panel, textvariable=var, width=9)
            box.grid(row=row, column=col, padx=8, pady=2)
            self.values[key] = var
            self.entries.append(box)

        for col, heading in enumerate(("受力阶段", "右前 L1", "左前 L2")):
            ttk.Label(panel, text=heading).grid(row=0, column=col, sticky="w", padx=8)
        for i, (label, pair) in enumerate(zip(PHASE_LABELS, Z_FIELDS), 1):
            ttk.Label(panel, text=label).grid(row=i, column=0, sticky="w", padx=8)
            for col, key in enumerate(pair, 1):
                if key:
                    field(key, "0", i, col)
        ttk.Label(panel, text="相对原计划提速目标（1～4 倍）").grid(row=1, column=3, padx=(32, 0), sticky="w")
        field("speed", "4", 1, 4)
        ttk.Label(panel, text="每段推车 mm（0 只搭杆，1～100 推行）").grid(
            row=2, column=3, padx=(32, 0), sticky="w"
        )
        field("distance", "0", 2, 4)
        ttk.Label(panel, text="第⑤组在后轮对正时渐入，推行中双前爪固定。").grid(
            row=3, column=3, columnspan=2, padx=(32, 0), sticky="w"
        )
        ttk.Label(panel, text="实际速度受设备上限、回读及停稳等待影响。").grid(
            row=4, column=3, columnspan=2, padx=(32, 0), sticky="w"
        )
        ttk.Label(panel, text="标定批次（同工况复用，留空关闭）").grid(row=5, column=3, padx=(32, 0), sticky="w")
        self.batch = ttk.Entry(panel, width=14)
        self.batch.grid(row=5, column=4)
        self.entries.append(self.batch)
        self.build_cart_buttons(frame)
        self.build_calibration(frame)
        self.build_monitor(frame, frame, TrialController.output_dir.name)
        self.status.set("尚未连接。先核对支撑和净空，点击初始化会驱动实机。")

    def build_calibration(self, frame):
        self.cal_key = None
        self.saving = False
        self.saved = queue.SimpleQueue()
        self.cal_inputs = []
        self.cal_arms = []
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=(6, 0))
        self.cal_hint = tk.StringVar(value="标定未启用")
        ttk.Label(bar, textvariable=self.cal_hint, width=21).pack(side="left")
        for arm in ("L1", "L2"):
            arm_label = ttk.Label(bar, text=arm)
            arm_label.pack(side="left", padx=(10, 2))
            self.cal_arms.append(arm_label)
            mode = ttk.Combobox(bar, values=CAL_MODES, width=11, state="disabled")
            mode.current(0)
            mode.pack(side="left")
            value = ttk.Entry(bar, width=8, state="disabled")
            value.pack(side="left", padx=4)
            ttk.Label(bar, text="mm").pack(side="left")
            self.cal_inputs.append((mode, value))
        self.save_button = ttk.Button(bar, text="保存本点并拟合", command=self.record_calibration, state="disabled")
        self.save_button.pack(side="left", padx=12)
        ttk.Label(frame, text="高度差 = Z₀ − 实测轮心 Z（相对机身原点，偏低填正，勿填离地高度）。杆限制轮心时请仅记录或填已验证总量。保存不驱动舵机。").pack(anchor="w")
        self.cal_result = tk.StringVar(value="标定点在第 7、11、14、16、17 段。同一次初始化内重存会替换该点的两侧记录。结果不自动应用。")
        ttk.Label(frame, textvariable=self.cal_result, wraplength=1080).pack(anchor="w")

    def poll(self):
        if not self.saved.empty():
            text = self.saved.get()
            self.saving = False
            self.cal_result.set(text)
            self.append(text)
        self.refresh_calibration()
        super().poll()

    def refresh_calibration(self):
        c = self.controller
        step, frames = (None, ())
        if c and not c.stop.is_set() and not self.error:
            step, frames = c.cal_window
        key = (c.cal_session, step) if step else None
        if key != self.cal_key:
            self.cal_key = key
            keys = Z_FIELDS[CAL_STEPS.index(step)] if step else (None, None)
            for k, (field, (mode, value)) in enumerate(zip(keys, self.cal_inputs)):
                ref = f" Z₀ {c.cal_refs[step][k]:.2f}" if field else ""
                self.cal_arms[k].configure(text=f"L{k+1}{ref}")
                mode.configure(state="readonly" if field else "disabled")
                mode.current(0)
                value.configure(state="normal")
                value.delete(0, "end")
                if not field:
                    value.configure(state="disabled")
        if step:
            self.cal_hint.set(f"{PHASE_LABELS[CAL_STEPS.index(step)][0]} 第{step}段 · 回读 {len(frames)}/{CAL_FRAMES}")
        else:
            active = c and not c.stop.is_set() and c.cal_waiting and c.config.get("cal_batch")
            self.cal_hint.set("等待标定点" if active else "标定未就绪")
        ready = (len(frames) == CAL_FRAMES and time.monotonic() - frames[-1][0] <= cm.CYCLE_PAUSE_SECONDS)
        self.save_button.configure(state="normal" if ready and not self.saving else "disabled")

    def record_calibration(self):
        c = self.controller
        step, frames = c.cal_window
        if (self.saving or c.stop.is_set() or self.error or self.cal_key != (c.cal_session, step)
                or len(frames) != CAL_FRAMES or time.monotonic() - frames[-1][0] > cm.CYCLE_PAUSE_SECONDS):
            self.cal_result.set("当前标定点未就绪，请等待停稳后重新核对。")
            return
        try:
            phase = CAL_STEPS.index(step)
            entries = [(mode.get(), value.get()) for mode, value in self.cal_inputs]
            labels = calibration_labels(phase, c.config["trial_z"][phase], c.cal_refs[step], entries)
        except ValueError as exc:
            self.cal_result.set(f"未保存。{exc}")
            return
        self.saving = True
        self.save_button.configure(state="disabled")
        self.cal_result.set("正在保存本点……")

        def worker():
            try:
                sample = calibration_sample(c.cal_session, step, frames, labels, c.config)
                path, fits = save_calibration(c.output_dir, c.config["cal_batch"], sample)
                parts = [f"{path.name} 第{step}段已保存"]
                for key, label in labels.items():
                    if label["target_mm"] is None:
                        parts.append(f"{key} 仅记录")
                    else:
                        fit = fits[key]
                        summary = fit.get("formula_mm", f"均值 {fit['mean_mm']:+.2f} mm，{fit['status']}")
                        parts.append(f"{key} ({fit['n']}次) {summary}")
                self.saved.put("  /  ".join(parts))
            except Exception as exc:
                self.saved.put(f"未保存标定。{exc}")

        threading.Thread(target=worker, name="cart-calibration").start()

    def initialize(self):
        try:
            inputs = {key: float(v.get()) for key, v in self.values.items()}
            c = configuration(z=inputs, speed=inputs["speed"], distance=inputs["distance"])
            batch = self.batch.get().strip()
            if batch and not CAL_BATCH.fullmatch(batch):
                raise ValueError("标定批次限 1～32 个汉字、字母、数字、下划线或短横线")
            c["cal_batch"] = batch
            self.controller = TrialController(c, self.port, self.baud)
        except Exception as exc:
            messagebox.showerror("推车参数错误", str(exc))
            return
        self.error = ""
        self.init_button.configure(state="disabled")
        self.end_button.configure(state="normal")
        self.push_button.configure(text=f"4 推车 {inputs['distance']:g} mm" if inputs["distance"] else "推行关闭")
        self.torque.set("实测力矩待回读")
        self.joint_status.set("初始化中，旧记录不代表当前状态")
        for entry in self.entries:
            entry.configure(state="disabled")
        self.controller.start()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=cm.init.DEFAULT_PORT)
    parser.add_argument("--baud", type=int, default=1000000)
    args = parser.parse_args()
    root = tk.Tk()
    TrialApp(root, args.port, args.baud)
    root.mainloop()
