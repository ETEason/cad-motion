"""MuJoCo 模型：和手算比對。Physics(m, [])＝不讀 CAD 檔，只用設定檔寫的重量和重心。"""
import copy

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cad_motion.config import ConfigError, parse
from cad_motion.physics import Physics
from cad_motion.solver import Mechanism
from test_config import DATA


def pendulum(**joint):
    L = 200.0
    return parse({"schema": 1, "name": "p", "parts": {"base": {"fixed": True}, "bob": {
        "mass": {"kg": 0.5}, "com": (0, 0, -L), "visual": [{"cylinder": (5, 2 * L), "at": (0, 0, -L)}]}},
        "joints": {"j": dict(type="revolute", parent="base", child="bob", at=(0, 0, 0), axis=(1, 0, 0), range=(-170, 170), **joint)},
        "drives": {"d": {"joint": "j"}}}), L


def test_pendulum_period():
    """細桿單擺週期 2π√(I/mgL)：同時驗證長度、質量、慣量、重力的換算。"""
    cfg, L = pendulum()
    m = Mechanism(cfg)
    p = Physics(m)
    p.reset(m.goto(d=2))
    cross, last = [], 2.0
    for i in range(3000):
        p.step()
        q = p.joints()["j"]
        if last > 0 >= q:
            cross.append(i)
        last = q
    I = ((3 * 25 + (2 * L) ** 2) / 12 + L * L) * 1e-6
    assert (cross[1] - cross[0]) * 1e-3 == pytest.approx(2 * np.pi * np.sqrt(I / (9.81 * L * 1e-3)), rel=2e-3)


def test_joint_friction_threshold():
    """重力矩 0.5×9.81×200×sin(10°)＝170 N·mm：摩擦 200 撐得住，140 撐不住。"""
    for friction, holds in ((200, True), (140, False)):
        cfg, _ = pendulum(friction=friction)
        m = Mechanism(cfg)
        p = Physics(m)
        p.reset(m.goto(d=10))
        p.step(500)
        assert (abs(p.joints()["j"] - 10) < 0.5) == holds


def crank(**extra):
    """crank_press 範例，改用直接寫的重量（不讀 CAD）。"""
    d = copy.deepcopy(DATA)
    for n, kg, com in (("crank", 0.03, (12, 5, 0)), ("rod", 0.05, (70, -2, 0)), ("slider", 0.02, (115, 5, 0))):
        d["parts"][n].update(mass={"kg": kg}, com=com)
    d.update(extra)
    return parse(d)


def same_measures(cfg, setup):
    """精確解放進 MuJoCo，兩邊的運動學要一致。"""
    m = Mechanism(cfg, setup, limits=False)
    p = Physics(m, [])
    for name in m.cfg.poses:
        p.place(m.goto(**m.named(name)))
        assert p.closure() < 1e-6
        for k, v in m.measures().items():
            assert p.measures()[k] == pytest.approx(v, abs=1e-6)


def test_same_pose_gives_same_measures():
    same_measures(crank(poses={"a": {"crank": 0}, "b": {"crank": 73}, "c": {"crank": 250}}), "正常")


def test_total_mass_and_missing_mass():
    cfg = crank()
    assert Physics(Mechanism(cfg, "正常"), []).model.body_mass.sum() == pytest.approx(0.1)
    cfg.parts["rod"].mass = None
    with pytest.raises(ConfigError, match="parts.rod.mass"):
        Physics(Mechanism(cfg, "正常"), [])


def fall_time(cfg, setup, drive, start, axis):
    """獨立驗證動力學：無摩擦時，用精確求解器的位置和能量守恆推算從 start 落到 0 的時間，回傳 (推算, MuJoCo)。

    單自由度平面機構：½·M(θ)·θ'² ＝ V(θ0) − V(θ)，M(θ) ＝ Σ 質量·|dx/dθ|² ＋ 慣量·(dφ/dθ)²。axis＝平面的法線。
    """
    for j in cfg.joints.values():
        j.friction.value = j.damping.value = 0
    m = Mechanism(cfg, setup)
    p, axis = Physics(m, []), np.array(axis, float)
    bodies = [n for n in m.parts if not cfg.parts[n].fixed]
    mass = np.array([cfg.parts[n].mass.kg for n in bodies])
    inertia = []
    for n in bodies:                                       # 對平面法線的慣量，kg·m²
        b = p.model.body(n)
        Q = np.zeros(9)
        mujoco.mju_quat2Mat(Q, b.iquat)
        Q = Q.reshape(3, 3)
        inertia.append(axis @ Q @ np.diag(b.inertia) @ Q.T @ axis)
    th = np.linspace(0, start, 201)
    pos, ang = [], []
    for t in th:
        pose = m.goto(**{drive: float(t)})
        pos.append([pose.point(n, cfg.parts[n].com) * 1e-3 for n in bodies])
        ang.append([Rotation.from_matrix(pose.parts[n][0]).as_rotvec() @ axis for n in bodies])
    pos, ang, rad = np.array(pos), np.array(ang), np.radians(th)
    M = (np.gradient(pos, rad, axis=0, edge_order=2) ** 2).sum(-1) @ mass + np.gradient(ang, rad, axis=0, edge_order=2) ** 2 @ inertia
    V = 9.81 * pos[..., 2] @ mass
    # 代換 θ ＝ θ0·(1 − s²) 消掉起點速度為零的奇異點
    s = np.linspace(0, 1, 2001)[1:]
    x = rad[-1] * (1 - s ** 2)
    f = np.sqrt(np.interp(x, rad, M) / (2 * (V[-1] - np.interp(x, rad, V)))) * 2 * s * rad[-1]
    expect = float(np.trapezoid(np.r_[f[0], f], np.r_[0, s]))
    p.reset(m.goto(**{drive: start}))
    for i in range(1000):
        p.step()
        if p.joints()[cfg.drives[drive].joint] <= 0:
            break
    return expect, (i + 1) * 1e-3


def test_fall_time_matches_energy_from_exact_solver():
    expect, got = fall_time(crank(), "正常", "crank", 60, (0, 1, 0))
    assert got == pytest.approx(expect, abs=0.002)
