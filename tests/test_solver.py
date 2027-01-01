"""精確求解器：和解析解比對。機構刻意放在歪的平面上，確認沒有偷用座標軸方向。"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cad_motion.config import parse
from cad_motion.solver import Mechanism, SolveError

TILT = Rotation.from_euler("xyz", [25, -40, 70], degrees=True)
SHIFT = np.array([300.0, -120.0, 55.0])


def to3(p):
    return tuple(TILT.apply([p[0], p[1], 0]) + SHIFT)


AXIS = tuple(TILT.apply([0, 0, 1]))


def circle_hit(A, D, b, c, side):
    """接點 C：離 A 為 b、離 D 為 c；side 決定哪一組解。"""
    v = D - A
    d = np.linalg.norm(v)
    x = (d * d + b * b - c * c) / (2 * d)
    return A + v / d * x + side * np.sqrt(b * b - x * x) * np.array([-v[1], v[0]]) / d


def fourbar(a, b, c, d, start, side=1.0, rng=(-400, 400)):
    O, Q = np.zeros(2), np.array([d, 0.0])
    A = a * np.array([np.cos(np.radians(start)), np.sin(np.radians(start))])
    C = circle_hit(A, Q, b, c, side)
    j = lambda p, ch, at, **k: dict(type="revolute", parent=p, child=ch, at=to3(at), axis=AXIS, **k)
    cfg = parse({"schema": 1, "name": "fourbar", "parts": {"base": {"fixed": True}, "crank": {}, "coupler": {}, "rocker": {}},
                 "joints": {"in": j("base", "crank", O, range=rng), "mid": j("crank", "coupler", A, continuous=True), "out": j("base", "rocker", Q, range=(-400, 400))},
                 "loops": [dict(name="close", type="revolute", a="coupler", b="rocker", at=to3(C), axis=AXIS)],
                 "drives": {"crank": {"joint": "in"}},
                 "measures": {"C": dict(type="point", part="rocker", at=to3(C), component="x")}})
    return Mechanism(cfg), C, Q


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_fourbar_full_turn_matches_closed_form(side):
    a, b, c, d = 40.0, 120.0, 80.0, 100.0                  # 曲柄搖桿：可以轉整圈
    m, C0, Q = fourbar(a, b, c, d, 30, side)
    worst = 0.0
    for th in range(0, 361, 3):
        pose = m.goto(crank=th)
        t = np.radians(30 + th)
        C = circle_hit(a * np.array([np.cos(t), np.sin(t)]), Q, b, c, side)
        worst = max(worst, np.linalg.norm(pose.point("rocker", to3(C0)) - to3(C)),
                    np.linalg.norm(pose.point("coupler", to3(C0)) - to3(C)))
        assert pose.closure < 1e-6 and pose.axis_error < 1e-6
    assert worst < 1e-6
    assert abs(m.pose.joints["out"]) < 1e-6                # 轉一圈回到原位，沒有跳到另一組解


def test_result_does_not_depend_on_path():
    m, *_ = fourbar(40, 120, 80, 100, 30)
    direct = m.goto(crank=200).joints["out"]
    for x in (13, 250, 90, 310, 200):
        m.goto(crank=x)
    assert m.pose.joints["out"] == pytest.approx(direct, abs=1e-8)


def test_stops_at_limit_instead_of_jumping():
    a, b, c, d = 100.0, 60.0, 70.0, 110.0                  # 非 Grashof：輸入桿轉不了整圈
    m, _, Q = fourbar(a, b, c, d, 40)
    limit = np.degrees(np.arccos((a * a + d * d - (b + c) ** 2) / (2 * a * d))) - 40
    m.goto(crank=limit - 0.05)
    before = m.pose
    with pytest.raises(SolveError, match="死點"):
        m.goto(crank=limit + 5)
    assert m.pose is before                                # 失敗時停在原來的姿勢


def test_slider_crank_matches_closed_form():
    r, L = 30.0, 90.0
    A, B = np.array([0, r]), np.array([np.sqrt(L * L - r * r), 0])
    ax = tuple(TILT.apply([1, 0, 0]))
    cfg = parse({"schema": 1, "name": "slider_crank", "parts": {"base": {"fixed": True}, "crank": {}, "rod": {}, "piston": {}},
                 "joints": {"in": dict(type="revolute", parent="base", child="crank", at=to3((0, 0)), axis=AXIS, range=(-360, 360)),
                            "mid": dict(type="revolute", parent="crank", child="rod", at=to3(A), axis=AXIS, continuous=True),
                            "out": dict(type="slider", parent="base", child="piston", at=to3(B), axis=ax, range=(-200, 200))},
                 "loops": [dict(name="pin", type="revolute", a="rod", b="piston", at=to3(B), axis=AXIS)],
                 "drives": {"crank": {"joint": "in"}}})
    m = Mechanism(cfg)
    for th in range(0, 361, 5):
        t = np.radians(90 + th)
        x = r * np.cos(t) + np.sqrt(L * L - (r * np.sin(t)) ** 2)
        assert m.goto(crank=th).joints["out"] == pytest.approx(x - B[0], abs=1e-6)


def test_coupling_ratio():
    j = lambda ch, x: dict(type="revolute", parent="base", child=ch, at=(x, 0, 0), axis=(0, 0, 1), range=(-90, 90))
    cfg = parse({"schema": 1, "name": "gears", "parts": {"base": {"fixed": True}, "a": {}, "b": {}},
                 "joints": {"ja": j("a", 0), "jb": j("b", 50)}, "couplings": [{"joint": "jb", "terms": {"ja": -0.5}}],
                 "drives": {"d": {"joint": "ja"}}})
    assert Mechanism(cfg).goto(d=40).joints["jb"] == pytest.approx(-20, abs=1e-9)


def test_undetermined_mechanism_is_reported():
    m, *_ = fourbar(40, 120, 80, 100, 30)
    data = m.cfg.model_dump(by_alias=True)
    data["drives"] = {}
    with pytest.raises(SolveError, match="1 個自由度沒有決定"):
        Mechanism(parse(data))


def test_jacobian_matches_finite_difference():
    m, *_ = fourbar(40, 120, 80, 100, 30)
    q = {k: v + 0.7 * i for i, (k, v) in enumerate(m.goto(crank=55).joints.items())}      # 故意不封閉
    J = m._jac(q, m.moving)
    for i, n in enumerate(m.moving):
        h = 1e-4
        fd = (m._residual({**q, n: q[n] + h}) - m._residual({**q, n: q[n] - h})) / (2 * h * m._scale[n])
        assert np.allclose(J[:, i], fd, atol=1e-6)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 12])
def test_redundant_parallel_links_go_all_the_way(n):
    """平行連桿（百葉窗的拉桿）接好幾支，方程式比未知數多：真的拉成一直線（101.3°、−78.7°）才停，和接幾支無關。"""
    y, z = -47.5, 9.5
    turn = lambda parent, child, at: dict(type="revolute", parent=parent, child=child, at=at, axis=(1, 0, 0), range=(-180, 180))
    d = {"schema": 1, "name": "t", "parts": {"base": {"fixed": True}, "rod": {}, **{f"s{k}": {} for k in range(n + 1)}},
         "joints": {**{f"s{k}": turn("base", f"s{k}", (0, 0, 73 * k)) for k in range(n + 1)}, "rod": turn("s0", "rod", (0, y, z))},
         "loops": [dict(name=f"p{k}", type="revolute", a="rod", b=f"s{k}", at=(0, y, z + 73 * k), axis=(1, 0, 0)) for k in range(1, n + 1)],
         "drives": {"a": {"joint": "s0"}}}
    for way, dead in ((1, 180 - np.degrees(np.arctan2(-y, z))), (-1, -np.degrees(np.arctan2(-y, z)))):
        m = Mechanism(parse(d))
        m.goto(a=dead - 0.5 * way)
        assert all(m.pose.joints[f"s{k}"] == pytest.approx(dead - 0.5 * way, abs=1e-5) for k in range(n + 1))
        with pytest.raises(SolveError, match="死點"):
            m.goto(a=dead + 5 * way)
