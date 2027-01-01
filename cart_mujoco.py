"""推车专用 MuJoCo 轨迹搜索与跟踪验证。无串口，无硬件指令，单位 mm、度、秒。"""

import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


import cart_motion as cm
import cart_trial as trial
from cart_trial import CAD, DATA, KIN, KEYS, NAMES, PAIRS, PHASES, ROD, HEIGHT, RADIUS, targets

OUT = cm.ROOT / "matlab_sim/output/cart_mujoco"
ZERO, WHEELS = cm.init.initialization_targets()
LIMITS = {
    i: dict(
        zip(("min", "max"), CAD["position_limits_ticks"].get(str(i), [0, 4095])),
        mode=cm.CART_OPERATING_MODES[i],
        offset=WHEELS.get(i, {}).get("offset", 0),
    )
    for i in cm.IDS
}
ROLL = cm.settings()

# 世界系：杆轴中心投影为车局部零点，x 前、y 左、z 上。机身水平，后轮支撑。
DT = 0.004
SEED = np.array([476.0, 75.0, 30.0, 17.0, 150.6, 0.0, 24.0, 0.0, 0.0])


def numbers(x):
    return " ".join(f"{v:.9g}" for v in np.asarray(x).ravel())


def node(parent, tag, **attrs):
    return ET.SubElement(
        parent,
        tag,
        {k: numbers(v) if isinstance(v, (tuple, list, np.ndarray)) else str(v) for k, v in attrs.items()},
    )


def scene(rod_x=0.49):
    root = ET.Element("mujoco", model="WheelClaw cart")
    node(root, "compiler", angle="degree", inertiafromgeom="false")
    node(root, "option", timestep=DT, gravity="0 0 -9.81", integrator="implicitfast")
    visual = node(root, "visual")
    node(visual, "global", offwidth=1280, offheight=800)
    node(visual, "headlight", ambient=".5 .5 .5", diffuse=".54 .54 .54", specular=".15 .15 .15")
    node(visual, "map", znear=".003", zfar="15")
    # 几何距离用 mj_geomDistance 单独查询，避免将抓取包络当成实体接触。
    node(node(root, "default"), "geom", contype=0, conaffinity=0)
    asset = node(root, "asset")
    node(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".59 .69 .75",
        rgb2=".89 .94 .96",
        width=256,
        height=512,
    )
    node(
        asset,
        "texture",
        name="tiles",
        type="2d",
        builtin="checker",
        rgb1=".81 .85 .87",
        rgb2=".77 .81 .84",
        width=512,
        height=512,
    )
    node(asset, "material", name="floor", texture="tiles", texrepeat="13 13", reflectance=".015")
    mesh_path = DATA / "cart_cad.npz"
    if not mesh_path.is_file():
        raise FileNotFoundError(f"网格未随公开仓库发布。请将单独获取的仿真网格放到 {mesh_path}")
    with np.load(mesh_path) as meshes:
        for key in meshes.files:
            if key.endswith("_v"):
                node(
                    asset, "mesh", name=key[:-2], vertex=meshes[key], face=meshes[key[:-2] + "_f"], inertia="shell"
                )
    world = node(root, "worldbody")
    node(world, "light", pos=".2 -1.3 2.6", dir="0 .45 -1", diffuse=".5 .5 .5", castshadow="true")
    node(world, "geom", type="plane", size="12 12 .1", material="floor")
    base = node(world, "body", name="base", mocap="true", pos=(0, 0, HEIGHT / 1000))
    metal = ".2 .31 .40 1"
    navy = ".065 .12 .19 1"
    mint = ".025 .57 .56 1"
    orange = ".96 .43 .08 1"

    def mesh(parent, key, color):
        node(parent, "geom", type="mesh", mesh=key, rgba=color)

    def proxy(parent, name, kind, **attrs):
        node(parent, "geom", name=name, type=kind, rgba="0 0 0 0", group=3, **attrs)

    def link(parent, name, pos, axis, mass, inertia, kp, kv, **kw):
        body = node(parent, "body", name=name, pos=pos, **kw)
        node(body, "joint", name=name, axis=axis, type="hinge", armature=0.002, damping=0.035)
        node(body, "inertial", mass=mass, pos=(0, 0, 0), diaginertia=[inertia] * 3)
        node(act, "position", name=name, joint=name, kp=kp, kv=kv)
        return body

    mesh(base, "link0", navy)
    act = node(root, "actuator")
    for k in range(4):
        leg = "L" + str(k + 1)
        chain = base
        for j, (pos, axis) in enumerate(
            zip(
                (KIN.hips[k], [KIN.a1, 0, 0], [0, 0, -KIN.a2], [0, -KIN.b, -KIN.forearm]),
                ("0 0 -1", "0 1 0", "0 1 0", "0 0 -1"),
            )
        ):
            name = leg + "j" + str(j + 1)
            chain = link(
                chain,
                name,
                np.array(pos) / 1000,
                axis,
                (0.021, 0.186, 0.092, 0.222)[j],
                (0.00005, 0.0003, 0.00008, 0.0006)[j],
                175,
                5,
                euler=(0, 0, KIN.phi[k] if j == 0 else 0),
            )
            mesh(chain, "link" + str(j + 1), (mint, metal, navy, metal)[j])
            # 末端轮毂区单独由轮爪包络覆盖。
            tip = (
                [KIN.a1, 0, 0],
                [0, 0, -KIN.a2],
                [0, -KIN.b, -KIN.forearm],
                [0, 0, -(KIN.length - KIN.forearm - 60)],
            )[j]
            proxy(
                chain,
                name + "_shell",
                "capsule",
                fromto=np.r_[0, 0, 0, tip] / 1000,
                size=(0.028, 0.031, 0.032, 0.039)[j],
            )
        center = [0, 0, -(KIN.length - KIN.forearm) / 1000]
        node(chain, "site", name=leg, pos=center, size=".002", rgba="0 0 0 0")
        proxy(chain, leg + "_wheel", "cylinder", size=[RADIUS / 1000, 0.024], pos=center, euler="90 0 0")
        # 两侧半轮用分段圆弧近似，正负号由开合相位定义给出。
        for side in range(2):
            half = link(chain, leg + "half" + str(side), center, "0 1 0", 0.0633, 0.00012, 32, 0.5)
            a = np.deg2rad(np.linspace(90 + 180 * side, 270 + 180 * side, 17))
            pts = 0.054 * np.stack((np.cos(a), np.zeros_like(a), -np.sin(a)), axis=1)
            for i, (p, q) in enumerate(zip(pts, pts[1:])):
                node(
                    half,
                    "geom",
                    type="capsule",
                    fromto=np.r_[p, q],
                    size=".006",
                    rgba=(orange if k < 2 else mint) if i in (0, 15) else navy,
                )
            for frac in (0, 8, 16):
                node(
                    half,
                    "geom",
                    type="capsule",
                    fromto=np.r_[pts[frac], pts[frac] + [0, 0.012 * (-1) ** side, 0]],
                    size=".004",
                    rgba=metal,
                )
    cart = node(world, "body", name="cart", pos=[rod_x, 0, 0])
    node(cart, "joint", type="slide", axis="1 0 0", name="cart_x", ref=rod_x, damping=1)
    node(cart, "inertial", pos=".3 0 .3", mass=CAD["cart_slider_mass_kg"], diaginertia=".06 .08 .05")
    for i in range(9):
        mesh(cart, "part" + str(i), (".055 .45 .49 1" if i == 0 else metal if i < 5 else navy))
    proxy(cart, "basket", "mesh", mesh="basket")
    for side in (-1, 1):

        def beam(label, start, end, r):
            proxy(cart, label + str(side), "capsule", fromto=np.r_[start, end], size=r)

        beam("strut", [0, 0.153 * side, 0.58], [0.136, 0.135 * side, 0.51], 0.006)
        beam("leg", [0.177, 0.13 * side, 0.26], [0.047, 0.15 * side, 0.06], 0.012)
        beam("rail", [0.274, 0.117 * side, 0.26], [0.618, 0.075 * side, 0.06], 0.012)
        beam("caster", [0.047, 0.15 * side, 0.052], [0.047, 0.15 * side, 0.025], 0.028)
    proxy(
        cart,
        "handle",
        "cylinder",
        size=[CAD["handle_diameter_mm"] / 2000, CAD["handle_length_mm"] / 2000],
        pos=[0, 0, ROD / 1000],
        euler="90 0 0",
    )
    return ET.tostring(root, encoding="unicode")


def plan(params):
    c = trial.configuration(params, distance=cm.PUSH_STEP_MM)
    c["_base_profiles"] = {
        i: int(
            np.ceil(
                (
                    cm.HALF_SPEED
                    if i in cm.init.WHEEL_IDS[:4]
                    else cm.REAR_SPEED if i in cm.init.WHEEL_IDS else cm.JOINT_SPEED
                )
                * c["motion_speed_scale"]
                / cm.VELOCITY_UNIT
            )
        )
        for i in cm.IDS
    }
    c["_rotate_profiles"] = dict(c["_base_profiles"])
    for i in PAIRS[1]:
        c["_rotate_profiles"][i] *= c["rod_top_rotate_speed_scale"]
    # 只用于模拟速度规划。真机必须使用本次初始化回读的每轴 Velocity Limit。
    rows = {i: dict(row, velocity_limit=100) for i, row in LIMITS.items()}
    return trial.build_trial(c, ZERO, rows, KIN)


def joint_vector(ticks):
    q = np.empty((4, 6))
    q[:, :4] = KIN.angles(ticks)
    for k, (a, b) in enumerate(PAIRS):
        # 两半爪同向转为滚动；后轮坐标遵循标定的滚动极性。
        q[k, 4:] = np.array([ticks[a] - ZERO[a], ZERO[b] - ticks[b]]) * cm.TICK_DEG
        if k >= 2:
            q[k, 4:] *= ROLL.left_sign[k]
    return np.deg2rad(q.ravel())


class Geometry:
    """在 MuJoCo 内做最短距离查询，转动轮爪与车体使用分离的几何体。"""

    def __init__(self, model):
        self.m = model
        self.d = mj.MjData(model)
        self.h = model.geom("handle").id
        self.cart = [
            model.geom(key).id
            for key in ("basket", "strut1", "strut-1", "leg1", "leg-1", "rail1", "rail-1", "caster1", "caster-1")
        ]
        self.arms = [[model.geom(f"L{k}j{j}_shell").id for j in range(1, 5)] for k in (1, 2, 3, 4)]
        self.rims = [
            [i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.startswith(f"L{k}half")]
            for k in (1, 2)
        ]
        self.wrists = [int(model.body(f"L{k}j4").geomadr[0]) for k in (1, 2)]
        self.wheels = [model.geom("L" + str(k) + "_wheel").id for k in (1, 2, 3, 4)]

    def distance(self, a, b):
        return 1000 * mj.mj_geomDistance(self.m, self.d, a, b, 0.20, None)

    def pose(self, q, body, rod):
        self.d.qpos[:24] = q
        self.d.qpos[24] = rod / 1000
        self.d.mocap_pos[0] = body / 1000
        mj.mj_fwdPosition(self.m, self.d)

    def aperture(self, k):
        # 杆轴与爪平面的交点。轮缘占径向 48..60 mm，投影管半径涵盖斜穿。
        wheel = self.wheels[k]
        rot = self.d.site_xmat[k].reshape(3, 3)
        radial, normal, down = rot[:, 0], rot[:, 1], -rot[:, 2]
        diff = (self.d.geom_xpos[self.h] - self.d.geom_xpos[wheel]) * 1000
        if abs(normal[1]) < 0.1:
            return -100.0
        diff[1] -= diff @ normal / normal[1]
        local = np.array([diff @ radial, diff @ down])
        r = np.linalg.norm(local)
        tube = CAD["handle_diameter_mm"] / 2 / abs(normal[1])
        a, b = self.d.qpos[k * 6 + 4 : k * 6 + 6]
        theta = np.arctan2(local[1], local[0])
        gap = max(0.0, (a - b) / 2 - abs(np.angle(np.exp(1j * (theta - np.pi / 2 - (a + b) / 2)))))
        rim = RADIUS - 6
        clearance = np.sqrt(max(0.0, r * r + rim * rim - 2 * r * rim * np.cos(gap))) - tube - 6
        return clearance

    def search_score(self, params):
        # 搜索阶段只在接杆、承重的关键区间采样。最终候选须另过全路径预检与动力学检查。
        x, y, right, elbow, angle, dx, offset, wrist, residual = params
        try:
            e2, l2, shift, support, e1, l1 = targets(params)
        except ValueError:
            return 1e6
        base = np.array([-20.0, -right, HEIGHT - 10])
        q = np.zeros((4, 6))
        gap = body_gap = wrist_gap = 200.0
        total = 0.0
        for k, start, end in ((1, e2, l2), (0, e1, l1)):
            if k == 0:
                base += np.array([0.0, 20.0, 10.0])
                q[1, :4] = support
                q[1, 3] = wrist
            for f in np.r_[0.0, np.linspace(0.45, 1.0, 11)]:
                q[k, :4] = start + f * (end - start)
                q[k, 3] = wrist * 0.5 if k == 1 else -wrist
                q[k, 4:] = angle - 90 + np.array([46.6, -46.6])
                self.pose(np.deg2rad(q.ravel()), base, x)
                gap = min(gap, self.aperture(k))
                body_gap = min(body_gap, *(self.distance(self.wheels[k], j) for j in self.cart[:3]))
                if k == 0:
                    body_gap = min(body_gap, self.distance(*self.wheels[:2]))
            point = self.d.geom_xpos[self.wheels[k]] * 1000
            total += np.sum((point - [x + dx, y if k else -y, ROD + offset]) ** 2)
            # 收爪后、左移、转腕、后腿准备、双肩归直均检查杆与腕壳凸包及轮缘。
            q[k, 4:] = angle - 90 + np.array([residual / 2, -residual / 2])
            upright = support.copy()
            point0 = KIN.fk(1, support)
            upright[1:3] = [
                -180,
                np.degrees(
                    np.arctan2(
                        np.sqrt(np.linalg.norm(point0[:2] - KIN.hips[1, :2]) ** 2 - KIN.b**2) - KIN.a1,
                        point0[2] - KIN.a2,
                    )
                ),
            ]
            for pose, delta, turn in (
                [
                    (end, 0, wrist * 0.5),
                    (shift, 20, wrist * 0.5),
                    (shift, 20, wrist),
                    (support, 30, wrist),
                    (upright, 30, wrist),
                ]
                if k == 1
                else [(end, 0, -wrist)]
            ):
                q[k, :4] = pose
                q[k, 3] = turn
                body = base + np.array([0, min(20, delta), max(0, delta - 20)])
                self.pose(np.deg2rad(q.ravel()), body, x)
                gap = min(gap, self.aperture(k), *(self.distance(self.rims[k][j], self.h) for j in (0, 16, 34, 37)))
                wrist_gap = min(wrist_gap, self.distance(self.wrists[k], self.h))
                body_gap = min(body_gap, *(self.distance(self.wheels[k], j) for j in self.cart[:3]))
        total += 3 * (support[1] + 180) ** 2 + 0.1 * (l2[1] + 180) ** 2
        total += 65 * max(0, 2.1 - gap) ** 2 + 42 * max(0, 3.8 - wrist_gap) ** 2 + 4 * max(0, 13 - body_gap) ** 2
        total += (
            0.007 * (angle - 179) ** 2
            + 0.1 * (elbow - 18) ** 2
            + 0.004 * (y - 85) ** 2
            + 0.05 * (residual - 36) ** 2
        )
        return float(total)

    def optimize(self, rounds):
        # 交叉熵法搜索连续轨迹参数。固定种子；不以改变杆高或放宽限位消除误差。
        rng = np.random.default_rng(1817)
        lo = np.array([467.0, 66.0, 25.0, 14.0, 163.0, -29.0, 29.0, 0.0, 33.0])
        hi = np.array([504.0, 100.0, 36.0, 20.0, 192.0, -10.0, 40.0, 6.0, 38.0])
        mean = (lo + hi) / 2
        spread = (hi - lo) * 0.30
        history = []
        for generation in range(rounds):
            pool = np.clip(rng.normal(mean, spread, (56, len(lo))), lo, hi)
            pool[0] = mean
            costs = np.array([self.search_score(p) for p in pool])
            best = np.argsort(costs)[:10]
            elite = pool[best]
            mean = elite.mean(axis=0)
            spread = np.maximum(elite.std(axis=0), 0.006 * (hi - lo))
            history.extend((float(costs[j]), pool[j]) for j in best)
            print(f"第 {generation+1} 轮，候选代价 {costs[best[0]]:.2f}", flush=True)
        return sorted(history, key=lambda item: item[0])


def origin(index, t, params, q):
    _, _, right, *_ = params
    # 准备阶段采用规划器同一平移曲线。后腿回正时直接按轮心反推机身高度。
    p = np.array([-20.0, -right, HEIGHT - 10])
    if index < 3:
        offsets = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -10.0], [-20.0, 20 - right, -10.0], [-20.0, -right, -10.0]])
        b = 35 * t**4 - 84 * t**5 + 70 * t**6 - 20 * t**7
        return np.array([0.0, 0.0, HEIGHT]) + offsets[index] + b * (offsets[index + 1] - offsets[index])
    if index >= 8:
        p[1] += 20 * (35 * t**4 - 84 * t**5 + 70 * t**6 - 20 * t**7) if index == 8 else 20
    if index == 10:
        p[2] = RADIUS - max(KIN.fk(k, np.rad2deg(q[k * 6 : k * 6 + 4]))[2] for k in (2, 3))
    if index > 10:
        p[2] = HEIGHT
    return p


def sample(stages, params):
    # 生成带量化指令的参考时间表。所有停顿按 0.5 s 计算，实机需另等人工确认。
    times = []
    indices = []
    commands = []
    bases = []
    now = 0.0
    for i, stage in enumerate(stages):
        n = int(np.ceil(stage.duration / 0.02))
        for t in np.linspace(0, 1, n + 1):
            ticks = stage.sample(t * stage.duration)
            cm.check_cart_limits(stage.name, ticks, LIMITS, True)
            q = joint_vector(ticks)
            knots = stage.geometry_config["_time_knots"]
            progress = np.interp(t, knots, np.linspace(0, 1, len(knots)))
            times.append(now + t * stage.duration)
            indices.append(i)
            commands.append(q)
            bases.append(origin(i, progress, params, q))
        now += stage.duration + 0.5
    return np.array(times), np.array(indices), np.array(commands), np.array(bases)


def rollout(m, stages, params):
    # 理想水平支撑，无上力时的重量前馈。基座在推行时按实测后轮角增量的无滑移约束平移。
    times, indices, ref, base = sample(stages, params)
    d = mj.MjData(m)
    d.qpos[24] = params[0] / 1000
    drive = stages[-1].geometry_config["_rear_drive_sign"]
    signs = np.array([drive[f"L{k+1}"] * ROLL.left_sign[k] for k in (2, 3)])
    stride0 = anchor = None
    actual = np.empty_like(ref)
    cart = np.empty_like(times)
    prev_q = ref[0]
    prev_b = base[0].copy()
    for i, t in enumerate(times):
        q = ref[i]
        b = base[i].copy()
        if indices[i] == 17 and stride0 is None:
            stride0 = d.qpos[[16, 22]].copy()
            anchor = d.site_xpos[:2, 0].mean()
        steps = max(1, round(t / DT) - round(d.time / DT))
        for k in range(1, steps + 1):
            u = k / steps
            d.ctrl[:] = prev_q + (q - prev_q) * u
            d.mocap_pos[0] = (prev_b + (b - prev_b) * u) / 1000
            if stride0 is not None:
                travel = RADIUS * ((d.qpos[[16, 22]] - stride0) @ signs) / 2
                d.mocap_pos[0, 0] += travel / 1000
                # 已抓稳的简化假设。只沿 X 施加两侧等效弹簧与阻尼，车重不传到 Z。
                extension = d.site_xpos[:2, 0].mean() - anchor - (d.qpos[24] - params[0] / 1000)
                force = 1200 * extension - 35 * d.qvel[24]
                d.qfrc_applied[:] = 0.0
                d.qfrc_applied[24] = force
                for j in range(2):
                    mj.mj_applyFT(
                        m,
                        d,
                        np.array([-force / 2, 0.0, 0.0]),
                        np.zeros(3),
                        d.site_xpos[j],
                        m.site_bodyid[j],
                        d.qfrc_applied,
                    )
            mj.mj_step(m, d)
        prev_q, prev_b = q, b
        actual[i] = d.qpos[:24]
        cart[i] = d.qpos[24] * 1000
        base[i] = d.mocap_pos[0] * 1000
    if not np.isfinite(actual).all() or any(w.number for w in d.warning):
        raise ValueError("MuJoCo 动力学异常")
    return times, indices, ref, base, actual, cart


def evaluate(geo, trace, params):
    times, idx, ref, base, actual, cart = trace
    offset = params[6]
    m, d = geo.m, geo.d
    front = geo.arms[0] + geo.arms[1] + geo.wheels[:2]
    robot = front + geo.arms[2] + geo.arms[3] + geo.wheels[2:]
    pairs = np.array(
        [(a, b) for a in geo.wrists for b in [geo.h] + geo.cart]
        + [(a, b) for a in robot for b in geo.cart]
        + [(a, geo.h) for a in robot if a not in geo.wheels[:2]]
    )
    a, b = pairs.T
    envelope = m.geom_rbound[a] + m.geom_rbound[b]
    best = 200.0
    where = None
    grip = np.full((len(times), 2), np.nan)
    tips = np.empty((len(times), 4, 3))
    free = 200.0
    for i, s in enumerate(idx):
        geo.pose(actual[i], base[i], cart[i])
        tips[i] = d.site_xpos * 1000
        diff = d.geom_xpos[a] - d.geom_xpos[b]
        sel = np.flatnonzero(np.sum(diff * diff, axis=1) < (envelope + max(0.0, best) / 1000) ** 2)
        for j in sel:
            value = geo.distance(a[j], b[j])
            if value < best:
                best = value
                where = [
                    m.geom(a[j]).name or m.body(m.geom_bodyid[a[j]]).name,
                    m.geom(b[j]).name,
                    int(s) + 1,
                    round(float(times[i]), 3),
                ]
        for k, start in enumerate((13, 6)):
            if s >= start:
                grip[i, k] = min(geo.aperture(k), *(geo.distance(j, geo.h) for j in geo.rims[k]))
            else:
                free = min(free, geo.distance(geo.wheels[k], geo.h))
    err = tips[:, :2] - np.stack([cart, np.zeros_like(cart), np.full_like(cart, ROD + offset)], axis=1)[:, None, :]
    err[:, :, 0] -= params[5]
    err[:, :, 1] -= np.array([-params[1], params[1]])
    # 输出实际接杆和直立保持的误差，首帧不计为已抓稳。
    ends = [np.flatnonzero(idx == s)[-1] for s in (7, 14, 15, 17)]
    metrics = dict(
        closest_pair_stage_time=where,
        min_cart_clearance_mm=best,
        min_approach_handle_mm=free,
        min_aperture_clearance_mm=np.nanmin(grip, axis=0).tolist(),
        grasp_error_xyz_mm={"L2": err[ends[0], 1].tolist(), "L1": err[ends[1], 0].tolist()},
        upright_error_xyz_mm=err[ends[2]].tolist(),
        finish_error_xyz_mm=err[ends[3]].tolist(),
        max_tracking_deg=float(np.rad2deg(abs(actual - ref)).max()),
        max_hold_error_xz_mm=[
            float(np.max(np.linalg.norm(err[j:, k][:, [0, 2]], axis=1))) for k, j in enumerate((ends[1], ends[0]))
        ],
        cart_travel_mm=cart[-1] - cart[0],
        base_travel_mm=base[-1, 0] - base[ends[2], 0],
        nominal_duration_s=float(times[-1]),
        samples=len(times),
    )
    metrics["planned_motion_s"] = float(times[-1] - 0.5 * (len(NAMES) - 1))
    metrics["reference_motion_s"] = sum(CAD["reference_seconds"])
    metrics["planned_speedup"] = metrics["reference_motion_s"] / metrics["planned_motion_s"]
    # 重放相同关节姿态，仅扰动相对杆位。负数表示理想几何中出现重叠。
    sensitivity = {}
    for axis in (0, 2):
        for mm in (-3.0, 3.0):
            delta = np.eye(3)[axis] * mm
            margin = 200.0
            for i in np.flatnonzero(idx >= 6)[::5]:
                geo.pose(actual[i], base[i] - delta, cart[i])
                for k in [1] if idx[i] < 13 else [0, 1]:
                    margin = min(
                        margin,
                        geo.distance(geo.wrists[k], geo.h),
                        geo.aperture(k),
                        *(geo.distance(g, geo.h) for g in geo.rims[k]),
                    )
            sensitivity[f'rod_{"XZ"[axis//2]}_{mm:+g}mm'] = float(margin)
    metrics["shifted_handle_min_gap_mm"] = sensitivity
    return metrics, tips, grip


def save_results(m, params, trace, metrics, tips, grip, cost, history, rounds):
    times, indices, ref, base, actual, cart = trace
    reference = {}
    # 日志仅用作原直立路线的几何对照，重新以同一后轮接地高度换算。
    for key, k in (("8", 1), ("15", 0)):
        goal = dict(zip(cm.IDS, CAD["baseline_goals"][key]))
        point = KIN.fk(k, KIN.angles(goal)[k]) + [-20, -40 if k else -20, HEIGHT - 10 if k else HEIGHT]
        reference["L" + str(k + 1)] = dict(
            center_mm=point.tolist(), dx_from_rod_mm=point[0] - 410, above_rod_mm=point[2] - ROD
        )
    ends = np.r_[np.flatnonzero(np.diff(indices)), len(indices) - 1]
    report = dict(
        simulation_only=True,
        model_id=KIN.model_id,
        mujoco=mj.__version__,
        z_compensation_mm=0.0,
        gravity_m_s2=m.opt.gravity.tolist(),
        timestep_s=DT,
        search=dict(
            method="CEM",
            seed=1817,
            rounds=rounds,
            candidates=rounds * 56,
            best_cost=cost,
            initial_candidate_cost=history,
        ),
        assumptions=[
            "水平支撑基座，后轮无滑移映射，未求自由机身平衡",
            "车体沿 X 滑轨，抓持后水平弹簧耦合，未建模竖向传力和脱抓",
            "动态位置伺服参数为估计，半爪为圆弧近似，几何间隙约 20 ms 采样",
        ],
        original_session=CAD["reference_session"],
        original_reference=reference,
        candidate=dict(zip(KEYS, params.tolist())),
        metrics=metrics,
        stages=[
            dict(
                number=i + 1,
                name=NAMES[i],
                phase=PHASES[i],
                end_s=times[j],
                L1_center_mm=tips[j, 0].tolist(),
                L2_center_mm=tips[j, 1].tolist(),
                cart_mm=cart[j] - cart[0],
            )
            for i, j in enumerate(ends)
        ],
    )
    (OUT / "result.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    (OUT / "scene.xml").write_text(scene(params[0] / 1000), encoding="utf8")
    # 只输出仿真机械角，不输出设备 ticks。每个关节按模型名称配对。
    names = [m.joint(j).name for j in range(24)]
    with (OUT / "trajectory.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "t_s",
                "stage",
                "phase",
                "base_x_mm",
                "base_y_mm",
                "base_z_mm",
                "rod_x_mm",
                *[f"{leg}_{axis}_mm" for leg in ("L1", "L2") for axis in "xyz"],
                "L1_gap_mm",
                "L2_gap_mm",
                *[n + "_ref_deg" for n in names],
                *[n + "_sim_deg" for n in names],
            ]
        )
        for j, t in enumerate(times):
            writer.writerow(
                [
                    round(t, 6),
                    indices[j] + 1,
                    PHASES[indices[j]],
                    *base[j].round(5),
                    round(cart[j], 5),
                    *tips[j, :2].ravel().round(5),
                    *[round(g, 5) if np.isfinite(g) else "" for g in grip[j]],
                    *np.rad2deg(ref[j]).round(6),
                    *np.rad2deg(actual[j]).round(6),
                ]
            )
    # 不覆盖已有的实测记录。
    sheet = OUT / "z_calibration.csv"
    if not sheet.exists():
        with sheet.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "受力阶段",
                    "检查点",
                    "轮爪",
                    "参考轮心离地_mm",
                    "实测轮心离地_mm",
                    "拟设Z补偿_mm",
                    "小车载荷_kg",
                    "机身俯仰_deg",
                    "备注",
                ]
            )
            for phase, index, legs in [
                ("1 L2空载接杆", 6, [1]),
                ("2 L2单爪支撑", 10, [1]),
                ("3 L1接杆、L2持杆", 13, [0, 1]),
                ("4 双爪直立", 15, [0, 1]),
                ("5 推行", 17, [0, 1]),
            ]:
                for k in legs:
                    writer.writerow(
                        [phase, NAMES[index], "L" + str(k + 1), round(ROD + params[6], 2), "", "", "", "", ""]
                    )


def render_video(m, trace):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    t, idx, _, base, q, cart = trace
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    fonts = Path("C:/Windows/Fonts")
    font = ImageFont.truetype(str(fonts / "msyhbd.ttc"), 29)
    small = ImageFont.truetype(str(fonts / "msyh.ttc"), 20)
    mono = ImageFont.truetype(str(fonts / "consolab.ttf"), 22)
    # 按动作分配镜头时长，预览刻意加速。每帧都取积分得到的关节姿态。
    frames = [18, 16, 16, 60, 30, 26, 45, 28, 22, 17, 35, 94, 35, 52, 33, 24, 38, 74]
    ink = "#132b3d"
    teal = "#007f7d"
    with mj.Renderer(m, 576, 1024) as renderer, imageio.get_writer(
        OUT / "cart_push.mp4", fps=24, codec="libx264", quality=8, macro_block_size=16
    ) as writer:
        for s, n in enumerate(frames):
            ix = np.flatnonzero(idx == s)
            for step, i in enumerate(np.linspace(ix[0], ix[-1], n).round().astype(int)):
                d.mocap_pos[0] = base[i] / 1000
                d.qpos[:24] = q[i]
                d.qpos[24] = cart[i] / 1000
                mj.mj_forward(m, d)
                u = step / (n - 1)
                if s in (5, 6, 7, 8, 9, 12, 13, 14, 15):
                    cam.lookat[:] = [0.405, 0.046 if s < 10 else -0.046, 0.565]
                    cam.distance = 0.94
                    cam.azimuth = 235 if s < 10 else 125
                    cam.elevation = -19
                else:
                    cam.azimuth = 118 + 5 * (s + u) / 18
                    cam.elevation = -21
                    cam.lookat[:] = [0.36 + (cart[i] - cart[0]) / 2000, 0, 0.33]
                    cam.distance = 1.85
                renderer.update_scene(d, camera=cam)
                frame = Image.fromarray(renderer.render())
                g = ImageDraw.Draw(frame)
                g.rectangle((0, 0, 1024, 60), fill=ink)
                g.text((27, 16), f"{s+1:02d} / 18", font=mono, fill="#7ce2d0")
                g.text((148, 8), NAMES[s], font=font, fill="white")
                g.text(
                    (996, 29), "MuJoCo   /   Z 补偿 0 mm   /   分段加速", anchor="rm", font=small, fill="#d6e4eb"
                )
                g.rectangle((0, 522, 1024, 576), fill="#f6fafb")
                g.rectangle((0, 522, int(1024 * (s + u) / 18), 526), fill=teal)
                g.text(
                    (25, 535),
                    f"轮心离地   L1  {d.site_xpos[0,2]*1000:5.1f} mm      L2  {d.site_xpos[1,2]*1000:5.1f} mm",
                    font=small,
                    fill=ink,
                )
                g.text(
                    (996, 550),
                    f"理想支撑  /  车体位移   {cart[i]-cart[0]:.1f} mm",
                    anchor="rm",
                    font=small,
                    fill=teal,
                )
                if s == 17 and step == n - 1:
                    frame.save(OUT / "preview.png")
                writer.append_data(np.asarray(frame))
            print("已渲染", s + 1, NAMES[s], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=18, help="交叉熵搜索轮数")
    parser.add_argument("--video", action="store_true", help="生成分段加速 MP4")
    parser.add_argument("--reuse", action="store_true", help="复用上次最佳参数，重做预检与积分")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    m = mj.MjModel.from_xml_string(scene())
    geo = Geometry(m)
    if args.reuse:
        report = json.loads((OUT / "result.json").read_text(encoding="utf8"))
        params = np.array([report["candidate"][k] for k in KEYS])
        choices = [(geo.search_score(params), params)]
        args.rounds = report["search"]["rounds"]
    else:
        if args.rounds < 1:
            parser.error("轮数应为正整数")
        choices = geo.optimize(args.rounds)
    for cost, params in choices[:8]:
        try:
            stages = plan(params)
        except ValueError as exc:
            print("预检未通过", exc, flush=True)
            continue
        trace = rollout(m, stages, params)
        metrics, tips, grip = evaluate(geo, trace, params)
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
        if (
            min(
                metrics["min_cart_clearance_mm"],
                metrics["min_approach_handle_mm"],
                *metrics["min_aperture_clearance_mm"],
            )
            <= 0
        ):
            print("检测到包络重叠，跳过此候选。", flush=True)
            continue
        save_results(m, params, trace, metrics, tips, grip, cost, geo.search_score(SEED), args.rounds)
        if args.video:
            render_video(m, trace)
        print("结果目录", OUT)
        return
    raise RuntimeError("未找到通过所选预检的候选，未更新结果")


if __name__ == "__main__":
    main()
