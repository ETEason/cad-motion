"""使用情境：道具站得住、不改變機構、放在機構外面。"""
from pathlib import Path

import numpy as np
import pytest

from cad_motion import scenery
from cad_motion.config import ConfigError, Scene, Window, load, parse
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


def test_room_without_window_keeps_height_and_lamp():
    s = scenery.build("room", (-100, 0, 1500), (100, 200, 1900), (1, 1, 0.4), floor=0, space=((-600, -600), (2000, 3000)), height=2400, lamp=(800, 1300), window=False, light="on")
    lamp = next(i for i in s.items if i.name == "頂燈")
    assert s.window is None and not any(i.name == "窗" for i in s.items) and s.top == 2400
    v = np.concatenate([m.v for m in lamp.meshes]) + lamp.at
    assert v.mean(0)[:2] == pytest.approx((800, 1300), abs=1) and 2300 < v[:, 2].min() < v[:, 2].max() <= 2401
    assert max(m.glow for m in lamp.meshes) == 1
    off = scenery.build("room", (-100, 0, 1500), (100, 200, 1900), (1, 1, 0.4), floor=0, window=False, light="off")
    assert max(m.glow for i in off.items for m in i.meshes) == 0                    # 關燈：沒有東西在發光
    assert scenery.clear(s, (500, 500, 2390))[2] == 2100 and scenery.clear(s, (500, 500, 1500))[2] == 1500


def test_light_names():
    room = lambda **k: Scene(use="room", **k)
    assert [room().lit(v) for v in ("day", "night", "on", "off")] == ["day", "on", "on", "off"]
    assert room().lit("day_on") == "day_on" and room(window=False).lit("day_on") == "on"
    assert room().lit() == "day" and room(window=False).lit() == "on" and room(window=False, light="off").lit() == "off"


@pytest.mark.parametrize("pitch, yaw", [(0, 0), (6, 0), (0, 6), (5, -4)])
def test_projected_image_follows_the_shape(pitch, yaw):
    """和針孔投影比：從光源射出的每條線打在斜的平面上，那裡就要是圖片上同一點。"""
    from scipy.spatial.transform import Rotation

    from cad_motion.calc_page import GRID, tiles

    R = Rotation.from_euler("xz", (pitch, yaw), degrees=True).as_matrix()
    n = np.array([0, -1.0, 0])                                                      # 平面 y＝1000，朝光源

    def hit(u, v):
        d = R @ [(u - 0.5) * 0.84, 1, (v - 0.5) * 0.47]
        return d * 1000 / d[1]
    corners = [hit(0, 0), hit(1, 0), hit(1, 1), hit(0, 1)]
    cells = [(a / GRID[1], (a + 1) / GRID[1], b / GRID[0], (b + 1) / GRID[0]) for b in range(GRID[0]) for a in range(GRID[1])]
    for (l, r, t, b), (at, q, w, h) in zip(cells, tiles(corners, cells)):
        M = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        assert M[:, 2] == pytest.approx(-n)                                         # viser 的圖片正面朝 −z
        for u, v, x, y in ((l, 1 - b, -w / 2, h / 2), (r, 1 - b, w / 2, h / 2), (r, 1 - t, w / 2, -h / 2), (l, 1 - t, -w / 2, -h / 2)):
            assert np.linalg.norm(at + M @ [x, y, 0] - hit(u, v)) < 1.0             # 840 mm 寬的畫面，每格的角落差不到 1 mm


@pytest.mark.parametrize("change, message", [
    ({"scene": {"space": [[0, 0], [9, 9]], "lamp": [10, 0]}}, "lamp 要在 space 裡面"),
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


def test_window_can_be_placed_behind_the_mechanism():
    """百葉窗、窗簾：窗戶指定在機構後面，牆跟著過去，白天的光從那裡進來。"""
    w = Window(at=(0, 45, 500), size=(600, 1100))
    s = scenery.build("room", (-250, -100, 0), (250, 0, 1000), (0.5, -1, 0.4), floor=-900, window=w, light="day")
    assert s.window == pytest.approx((0, 45, 500)) and s.inward == pytest.approx((0, -1, 0)) and s.space[1][1] == 45
    got = next(i for i in s.items if i.name == "窗")
    v = np.concatenate([m.v for m in got.meshes])
    assert np.ptp(v[:, 0]) == pytest.approx(646, abs=1) and v[:, 1].min() > 0          # 外框不會穿過機構
    far = scenery.build("room", (-250, -100, 0), (250, 0, 1000), (0.5, -1, 0.4), space=((-2000, -3000), (2000, 60)), window=w, light="day")
    assert far.window == pytest.approx((0, 60, 500))                                   # 牆已經寫好：窗戶貼到牆上


def test_sunlight_only_comes_through_the_window():
    """指定了窗戶：地板上每一點，只有對著窗洞的才照得到太陽。"""
    w = Window(at=(0, 45, 500), size=(600, 1100))
    s = scenery.build("room", (-250, -100, 0), (250, 0, 1000), (0.5, -1, 0.4), floor=-900, window=w, light="day")
    T = np.concatenate([(m.v + np.array(i.at))[m.f] for i in s.items if i.shadow and i.name in ("牆外側", "天花板") for m in i.meshes])
    sun = s.window - s.inward * 1500 + (0, 0, 1500)                                  # 同 scenery.light
    (x0, y0), (x1, y1) = s.space
    P = np.array([(x, y, z) for x in np.linspace(x0 + 20, x1 - 20, 15) for y in np.linspace(y0 + 20, y1 - 20, 15) for z in (-890, 200, s.top - 30)])
    P = np.concatenate([P, [(x, y, z) for x in (x0 + 1, x1 - 1) for y in np.linspace(y0, y1 - 1, 90) for z in np.linspace(-899, s.top - 1, 90)]])     # 側牆：牆和天花板之間不能有縫
    d = P - sun
    a, b, c = T[:, 0] - sun, T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]                      # 太陽到每一點的線段穿過哪些三角形
    n = np.cross(b, c)

    def blocked(d):
        with np.errstate(divide="ignore", invalid="ignore"):
            k = (a * n).sum(1) / (d @ n.T)
            h = k[..., None] * d[:, None] - a
            u, v = ((x * n).sum(-1) / (n * n).sum(-1) for x in (np.cross(h, c), np.cross(b, h)))
            return ((k > 0) & (k < 1) & (u >= 0) & (v >= 0) & (u + v <= 1)).any(1)
    dark = np.concatenate([blocked(x) for x in np.array_split(d, 60)])                  # 分批算，不然要用好幾 GB
    cross = sun + d * ((45 + 28 - sun[1]) / d[:, 1])[:, None]
    gap = np.maximum(abs(cross[:, 0]) - 300, abs(cross[:, 2] - 500) - 550)
    sure = abs(gap) > 40                                                            # 牆有厚度，窗洞邊緣不算
    assert (dark == (gap > 0))[sure].all() and 5 < (~dark[:675]).sum() < 300
    lit = scenery.build("room", (-250, -100, 0), (250, 0, 1000), (0.5, -1, 0.4), floor=-900, window=w, light="on")
    assert not any(i.name == "牆外側" for i in lit.items)                             # 晚上沒有太陽：不放，免得在牆上留下影子的條紋


def test_sky_and_lamp_switch_separately():
    """白天也能關燈：換窗外不動室內燈，換室內燈不動窗外。"""
    go = scenery.switch
    assert [go(m, lamp=False) for m in ("day", "day_on", "on", "off")] == ["day", "day", "off", "off"]
    assert [go(m, lamp=True) for m in ("day", "day_on", "on", "off")] == ["day_on", "day_on", "on", "on"]
    assert [go(m, day=True) for m in ("day", "day_on", "on", "off")] == ["day", "day_on", "day_on", "day"]
    assert [go(m, day=False) for m in ("day", "day_on", "on", "off")] == ["off", "on", "on", "off"]
    w = Window(at=(0, 45, 500), size=(600, 1100))
    for mode, lamp, shade in (("day", 0, True), ("day_on", 1, True), ("on", 1, False), ("off", 0, False)):
        s = scenery.build("room", (-250, -100, 0), (250, 0, 1000), (0.5, -1, 0.4), floor=-900, window=w, light=mode)
        assert max(m.glow for i in s.items if i.name == "頂燈" for m in i.meshes) == lamp and any(i.name == "牆外側" for i in s.items) == shade


def _window_room():
    return scenery.build("room", (-250, -100, 0), (250, 0, 1000), (0.5, -1, 0.4), floor=-900, window=Window(at=(0, 45, 500), size=(600, 1100)), light="day")


def test_daylight_follows_what_covers_the_window():
    import trimesh

    from cad_motion.daylight import Daylight

    m, still = trimesh.creation.box((700, 4, 1200)), (1, 0, 0, 0)
    d = Daylight(_window_room(), {"板": (m.vertices, m.faces)})
    assert d.share({}) == 1                                                          # 不在場
    assert d.share({"板": ((0, 20, 500), still)}) < 0.05                              # 蓋住整個窗洞，只有旁邊漏一點
    assert d.share({"板": ((0, 40, -100), still)}) == pytest.approx(0.5, abs=0.02)     # 蓋住下面一半，幾乎貼著窗戶
    assert d.share({"板": ((0, -1200, 500), still)}) == 1                             # 房間裡的家具不算
    plain = Daylight(_window_room(), {})                                            # 沒有 CAD：計算頁的簡化外形
    box, sheet = [((0, 20, 500), np.eye(3), (700, 4, 1200))], [[(-350, 20, -100), (350, 20, -100), (350, 20, 1100), (-350, 20, 1100)]]
    assert plain.share({}) == 1 and plain.share({}, box) == d.share({"板": ((0, 20, 500), still)})
    assert plain.share({}, sheets=sheet) == plain.share({}, sheets=[sheet[0][::-1]]) == pytest.approx(plain.share({}, box), abs=0.01)


def test_daylight_through_slats():
    """和解析解比：很寬的水平薄片，間距＝寬度。天空均勻時，兩片之間看得到的比例（兩條平行線段的角係數）是 √2 − 1。"""
    from cad_motion.daylight import Daylight

    w = Window(at=(0, 45, 500), size=(4000, 1000))
    s = scenery.build("room", (-250, -100, 0), (250, 0, 1000), (0.5, -1, 0.4), space=((-3000, -4000), (3000, 45)), floor=-900, window=w, light="day")
    P = 50.0
    flat = [((0, 45 - P / 2, z), np.eye(3), (20000, P, 0.02)) for z in np.arange(-3000, 4001, P)]
    shut = [((0, 45 - P / 2, z), np.eye(3), (20000, 1, P + 1)) for z in np.arange(-3000, 4001, P)]
    d = Daylight(s, {})
    assert d.share({}, flat) == pytest.approx(2 ** 0.5 - 1, abs=0.02)
    assert d.share({}, shut) == 0


FLAP = {"schema": 1, "name": "t", "scene": {"use": "room", "floor": -900, "window": {"at": [0, 45, 500], "size": [600, 1100]}},
        "parts": {"base": {"fixed": True}, "flap": {"mass": {"kg": 1, "basis": "assumed"}, "com": [0, -575, -60], "visual": [{"box": [700, 1150, 4], "at": [0, -575, -60]}]}},
        "joints": {"a": {"type": "revolute", "parent": "base", "child": "flap", "at": [0, 0, -60], "axis": [-1, 0, 0], "range": [0, 90], "stops": ["開", "關"]}},
        "drives": {"a": {"joint": "a"}}}


def test_parts_without_cad_also_block_the_window():
    """互動頁：葉片只有簡化外形，轉 90° 蓋住窗戶時，透光要跟著變少。"""
    from types import SimpleNamespace

    from cad_motion.viewer import App

    cfg = parse(FLAP)
    got = []
    for deg in (0, 90):
        mech = Mechanism(cfg)
        mech.goto(a=deg)
        app = SimpleNamespace(cfg=cfg, mech=mech, pieces=[], solid=[], phys=Physics(mech), stage=_window_room(), sun="day", days={}, tried={})
        app._tries, app._blockers = lambda: App._tries(app), lambda *a: App._blockers(app, *a)
        day = App._day(app)
        got.append(day.share(App._blockers(app, day)))
        assert day.best == pytest.approx(got[0], abs=0.03)                          # 不管現在在哪，都找得到最開的時候（粗略的射線）
        app.sun = "off"
        assert App._day(app) is None                                                # 晚上不用算
    assert got[0] > 0.6 and got[1] < 0.15, got


@pytest.mark.parametrize("kind", ["desk", "room"])
def test_relight_redraws_everything_that_changes_with_the_light(kind):
    """換光線只重畫 LIT 裡的東西：其他東西在每一種光線下都要完全一樣，位置也不能跑掉。"""
    def look(mode):
        w = Window(at=(0, 45, 500), size=(600, 1100)) if kind == "room" else True
        s = scenery.build(kind, (-250, -100, 0), (250, 0, 1000), (0.5, -1, 0.4), window=w, light=mode, **({"floor": -900} if kind == "room" else {}))
        return {i.name: (tuple(i.at), i.yaw, i.kg, i.shadow, [(m.color, m.glow, m.v.tobytes()) for m in i.meshes]) for i in s.items}
    day = look("day")
    for mode in ("day_on", "on", "off"):
        other = look(mode)
        changed = {n for n in day.keys() | other.keys() if day.get(n) != other.get(n)}
        assert changed and changed <= set(scenery.LIT)
    assert not any(day[n][2] for n in scenery.LIT if n in day)                        # 都不是可以拖的道具


def test_dimmer_works_in_the_background():
    from types import SimpleNamespace

    from cad_motion.daylight import Dimmer

    got, D = [], None
    D = Dimmer(SimpleNamespace(share=lambda x: x, level=lambda x: x), got.append, 1.0)
    D.want(0.9)
    D.want(0.25)                                                                    # 還沒輪到的舊姿勢不算
    D.tick()
    D.job.result()
    D.tick()
    assert got == [0.25] and D.level == 0.25 and D.job is None
    D.began = -np.inf
    D.want(0.2501)                                                                  # 看不出差別的不用送
    D.tick()
    D.job.result()
    D.tick()
    D.close()
    assert got == [0.25]


def _first_light(monkeypatch):
    """記下每次點燈那一刻用的亮度。"""
    used, real = [], scenery.light
    monkeypatch.setattr(scenery, "light", lambda *a, **k: (used.append(k.get("level", 1.0)), real(*a, **k))[1])
    return used


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_day_starts_with_the_light_of_the_current_pose(monkeypatch):
    """白天全開 → 晚上 → 關葉片 → 白天：一點燈就要是暗的，不能先用全開時的亮度。"""
    from cad_motion.viewer import App, start_server

    cfg, used = parse(FLAP), _first_light(monkeypatch)
    server = start_server(_free_port(), "t", [])
    try:
        app = App(cfg, server)
        app.render()
        app.handle("light", ("day", False))
        app.mech.goto(a=90)
        app.phys.reset(app.mech.pose)
        app.dirty = True
        app.render()
        app.handle("light", ("day", True))
        assert used[0] > 0.6 and used[-1] < 0.15, used
    finally:
        server.stop()


def test_calc_page_day_starts_with_the_light_of_the_current_shapes(monkeypatch, tmp_path):
    from cad_motion.calc import load_calc
    from cad_motion.calc_page import Page
    from cad_motion.viewer import start_server

    (tmp_path / "calc.py").write_text("""
from cad_motion.calc import Box, Input, Output, Scene
TITLE = "t"
INPUTS = {"z": Input("高", 2000, 0, 3000, "mm")}
OUTPUTS = {"h": Output("高", "mm")}
SCENE = Scene(use="room", floor=-900, window=dict(at=(0, 45, 500), size=(600, 1100)))
def compute(p): return {"h": p.z}
def scene(p, r): return [Box((700, 4, 1200), (0, 20, p.z))]
""", encoding="utf-8")
    used = _first_light(monkeypatch)
    server = start_server(_free_port(), "t", [])
    try:
        page = Page(load_calc(tmp_path / "calc.py"), server)
        page.tick()
        page.handle("light", ("day", False))
        page.sliders["z"].value = 500.0
        page.tick()
        page.handle("light", ("day", True))
        assert used[-1] < 0.05, used
    finally:
        server.stop()


def test_brightness_is_proportional_to_the_light():
    """只開一條縫，房間只亮一點點；沒東西擋時全亮；最開時也只透一點光的，仍然成正比。"""
    from cad_motion.daylight import Daylight

    d = Daylight(_window_room(), {})
    assert d.level(1.0) == 1 and d.level(0.027) == pytest.approx(0.027)              # 還沒 learn：當作能全開
    d.best = 0.113                                                                  # 百葉窗量到的
    assert d.level(0.113) == pytest.approx(0.113 ** 0.5)
    assert d.level(0.113 * 0.027) / d.level(0.113) == pytest.approx(0.027) and d.level(0) == 0
    d.learn([])
    assert d.best == 1


def test_scenarios_can_change_only_the_sky():
    from cad_motion.config import Scenario

    room, go = Scene(use="room"), scenery.after
    for now, day, night in (("day", "day", "off"), ("day_on", "day_on", "on"), ("on", "day_on", "on"), ("off", "day", "off")):
        assert go(room, Scenario(sky="day"), now) == day and go(room, Scenario(sky="night"), now) == night
        assert go(room, Scenario(), now) == now and go(room, Scenario(light="off"), now) == "off"
    assert go(Scene(use="room", window=False), Scenario(sky="day"), "off") == "off"     # 沒有窗戶：沒有差別
    with pytest.raises(ConfigError, match="只能寫一個"):
        parse({"schema": 1, "name": "t", "parts": {"base": {"fixed": True}}, "joints": {}, "scenarios": {"a": {"sky": "day", "light": "on"}}})


@pytest.mark.parametrize("scenarios, shown", [
    ({}, True), ({"夜晚": {"sky": "night"}}, True), ({"白天": {"sky": "day"}, "夜晚": {"sky": "night"}}, False), ({"白天": {"light": "day"}, "睡覺": {"light": "off"}}, False)])
def test_day_switch_only_when_scenarios_cannot_do_it(scenarios, shown):
    from cad_motion.viewer import App, start_server

    server = start_server(_free_port(), "t", [])
    try:
        app = App(parse(FLAP | {"scenarios": scenarios}), server)
        assert bool(app.lights.day) == shown
        app.handle("light", ("lamp", True))
        for k, s in scenarios.items():                                              # 只換窗外的情境不動燈
            app.handle("scenario", (None, k))
            assert app.lights.lamp.value == scenery.lamp_on(app.sun) and ("light" in s or scenery.lamp_on(app.sun))
    finally:
        server.stop()
