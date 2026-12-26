"""使用情境：道具站得住、不改變機構、放在機構外面。"""
from pathlib import Path

import numpy as np
import pytest

from cad_motion import scenery
from cad_motion.config import ConfigError, load, parse
from cad_motion.physics import Physics
from cad_motion.solver import Mechanism

CFG = Path(__file__).parents[1] / "skills/cad-motion/examples/crank_press/mechanism.toml"
LO, HI = np.array([-45.0, -8, -40]), np.array([145.0, 18, 40])


@pytest.mark.parametrize("kind", ["desk", "room"])
@pytest.mark.parametrize("view", [(0.4, -1, 0.5), (1, 0.2, 0.3), (-1, 0.1, 0.4), (0, 1, 0)])
def test_props_stand_beside_the_mechanism(kind, view):
    s = scenery.build(kind, LO, HI, view)
    assert s.back @ np.array(view) < 0 and abs(s.back @ s.right) < 1e-9 and len(s.movable) >= 4
    boxes = []
    for it in s.movable:
        h = np.radians(it.yaw)
        R = np.array([[np.cos(h), -np.sin(h), 0], [np.sin(h), np.cos(h), 0], [0, 0, 1]])
        v = np.concatenate([m.v for m in it.meshes]) @ R.T + it.at
        assert v[:, 2].min() > s.floor - 0.5                                        # 沒有陷進桌面
        assert (v.min(0) > HI).any() or (v.max(0) < LO).any(), it.name              # 沒有和機構重疊
        assert (v.min(0)[:2] > np.array(s.space[0]) - 1).all() and (v.max(0)[:2] < np.array(s.space[1]) + 1).all()
        boxes.append((v.min(0), v.max(0)))


def test_props_avoid_furniture_and_floor_is_kept():
    bed = np.array([-500.0, 300, 0]), np.array([500.0, 1500, 500])
    s = scenery.build("room", (-100, 0, 1500), (100, 200, 1900), (1, 1, 0.4), floor=0, busy=[bed])
    assert s.floor == 0 and s.low == 0
    for it in s.movable:
        half = max(np.ptp(np.concatenate([m.v for m in it.meshes]), 0)[:2]) / 2 if it.name == "球" else 0
        assert not ((np.array(it.at[:2]) + half > bed[0][:2]).all() and (np.array(it.at[:2]) - half < bed[1][:2]).all())


def test_scenery_does_not_change_the_mechanism_and_props_rest_and_fall():
    cfg = load(CFG)
    m = Mechanism(cfg, "正常")
    m.goto(crank=60)
    s = scenery.build("desk", LO, HI, (0.4, -1, 0.5))
    with_, bare = Physics(m, None, s), Physics(m)
    with_.step(500), bare.step(500)
    assert with_.joints() == pytest.approx(bare.joints(), abs=1e-6)
    at = lambda n: with_.data.xpos[with_.model.body(f"scenery {n}").id] * 1000
    for it in s.movable:
        assert at(it.name) == pytest.approx(it.at, abs=0.5), it.name                # 放著不動
    ball = with_.model.body("scenery 杯子")
    a = with_.model.jnt_qposadr[ball.jntadr[0]]
    with_.data.qpos[a] = s.space[1][0] / 1000 + 0.2                                 # 移到桌子旁邊：掉到地板上
    with_.step(900)
    assert s.low - 5 < at("杯子")[2] < s.low + 80


def test_props_hit_the_mechanism():
    """從上面放一顆球：落在底座上，不會穿過去。"""
    cfg = load(CFG)
    s = scenery.build("desk", LO, HI, (0.4, -1, 0.5), props=False)
    b = scenery._ball(10)
    b.at = (40.0, 14.0, 90.0)
    s.items.append(b)
    p = Physics(Mechanism(cfg, "正常"), None, s)
    low = []
    for _ in range(30):
        p.step(10)
        low.append(p.data.xpos[p.model.body("scenery 球").id][2] * 1000)
        if low[-1] < 55:
            break
    top = 40.0 + 10
    assert min(low) > top - 1.5 and low[-1] < 55


@pytest.mark.parametrize("change, message", [
    ({"scenarios": {"a": {"setup": "x"}}}, "scenarios.a.setup：沒有「x」"),
    ({"scenarios": {"a": {"eye": "x"}}}, "scenarios.a.eye：沒有「x」"),
    ({"scene": {"use": "moon"}}, "scene.use"),
    ({"scene": {"space": [[0, 0], [0, 1]]}}, "space 要寫成"),
    ({"eyes": {"a": {"at": [0, 0, 0], "look": [0, 0, 0]}}}, "不能是同一點"),
])
def test_scene_errors_point_at_the_place(change, message):
    base = {"schema": 1, "name": "t", "parts": {"base": {"fixed": True}}, "joints": {}}
    parse(base)
    with pytest.raises(ConfigError, match=message):
        parse(base | change)
