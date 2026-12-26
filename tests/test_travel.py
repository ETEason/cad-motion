"""滑桿兩端＝目前的物理極限：拉得到的都做得到，做得到的都拉得到。"""
import copy
import socket
import time
from pathlib import Path

import pytest

from cad_motion.calc import load_calc
from cad_motion.config import load, parse
from cad_motion.solver import Mechanism, SolveError
from cad_motion.travel import Travel
from test_calc import GOOD, STOP, make  # noqa: F401
from test_limits import DATA, LINK

EX = Path(__file__).parents[1] / "skills/cad-motion/examples/crank_press"


def ends(m, t, k):
    t.work(m.pose.joints)
    e = t.ends(k, m.pose.joints)
    return e.lo, e.hi


def solved(m, k):
    """完整求解器一步一步走到的兩端。"""
    keep, out = m.pose, []
    for v in m.drive_range(k):
        m.pose = keep
        try:
            m.goto(**{k: v})
        except SolveError:
            pass
        out.append(m.pose.joints[m.drives[k]])
    m.pose = keep
    return pytest.approx(tuple(out), abs=2e-3)


def test_ends_follow_the_other_slider():
    cfg = parse({**copy.deepcopy(DATA), "interlocks": [LINK]})            # 插銷越深，手臂能轉的越少：60 → 20
    m, t = Mechanism(cfg), Travel(cfg, None)
    assert ends(m, t, "arm") == pytest.approx((-30, 60), abs=2e-3)
    m.goto(bolt=5)
    assert ends(m, t, "arm") == pytest.approx((-30, 40), abs=2e-3) and ends(m, t, "arm") == solved(m, "arm")
    m.goto(arm=40)
    assert ends(m, t, "bolt") == pytest.approx((0, 5), abs=2e-3) and ends(m, t, "bolt") == solved(m, "bolt")
    assert "撞插銷" in t.ends("bolt", m.pose.joints).why_hi and "上擋塊" not in t.ends("arm", m.pose.joints).why_hi


def test_follower_limit_sets_the_end():
    d = copy.deepcopy(DATA)
    d["parts"]["gear"] = {}
    d["joints"]["gear"] = dict(type="revolute", parent="base", child="gear", at=(0, 9, 0), axis=(1, 0, 0), range=(-90, 30), stops=("", "齒輪擋塊"))
    d["couplings"] = [{"joint": "gear", "terms": {"arm": 2}}]
    m = Mechanism(cfg := parse(d))
    t = Travel(cfg, None)
    assert ends(m, t, "arm") == pytest.approx((-30, 15), abs=2e-3) and ends(m, t, "arm") == solved(m, "arm")
    assert "齒輪擋塊" in t.ends("arm", m.pose.joints).why_hi


def test_dead_point_and_second_drive_in_the_same_loop():
    """曲柄滑塊反過來推：滑塊走到死點為止；偏移量改了，行程要重算。"""
    d = {"schema": 1, "name": "t", "parts": {"base": {"fixed": True}, "crank": {}, "rod": {}, "piston": {}, "guide": {}},
         "joints": {"crank": dict(type="revolute", parent="base", child="crank", at=(0, 0, 0), axis=(0, 1, 0), continuous=True),
                    "pin": dict(type="revolute", parent="crank", child="rod", at=(0, 0, 30), axis=(0, 1, 0), continuous=True),
                    "lift": dict(type="slider", parent="base", child="guide", at=(80, 0, 0), axis=(0, 0, 1), range=(-10, 10)),
                    "out": dict(type="slider", parent="guide", child="piston", at=(80, 0, 0), axis=(1, 0, 0), range=(-100, 100))},
         "loops": [dict(name="wrist", type="revolute", a="rod", b="piston", at=(80, 0, 0), axis=(0, 1, 0))], "drives": {"out": {"joint": "out"}, "lift": {"joint": "lift"}}}
    cfg = parse(d)
    m, t = Mechanism(cfg), Travel(cfg, None)
    l = (30 ** 2 + 80 ** 2) ** 0.5
    assert ends(m, t, "out") == pytest.approx((l - 30 - 80, l + 30 - 80), abs=0.05)       # 連桿和曲柄拉直、重疊
    assert "死點" in t.ends("out", m.pose.joints).why_hi
    m.goto(lift=10)
    assert t.ends("out", m.pose.joints) is None                           # 同一組迴路的驅動動了：舊的不能用
    assert ends(m, t, "out")[1] == pytest.approx(((l + 30) ** 2 - 100) ** 0.5 - 80, abs=0.05)


def test_work_can_be_split():
    cfg = load(EX / "mechanism.toml")
    m, t, n = Mechanism(cfg), Travel(cfg, None), 1
    while not t.work(m.pose.joints, time.perf_counter()):
        n += 1
    assert n > 20 and ends(m, t, "crank") == (0, 360)


# ---- 計算頁 ----
def finish(gen):
    while True:
        try:
            next(gen)
        except StopIteration as e:
            return e.value


def test_calc_ends_are_the_last_possible_step(make):
    """a＝3、b＝4：夾角 100° 時 c＝5.4005；三角形要成立，c 在 1～7。"""
    c = load_calc(make(GOOD, *STOP))
    lo, hi, a, b = finish(c.travel("c", c.defaults))
    i = c.inputs["c"]
    for v, d in ((lo, -1), (hi, 1)):
        assert not c.stopped({**c.defaults, "c": v}) and c.stopped({**c.defaults, "c": v + d * i.tick})
        assert (v - i.lo) / i.tick == pytest.approx(round((v - i.lo) / i.tick))
    assert hi <= 5.4005 < hi + i.tick and "再大會卡住" in b and "夾角 要 ≥ 20" in a
    lo, hi, a, b = finish(load_calc(make(GOOD)).travel("c", c.defaults))
    assert (lo, a) == (1, "") and hi == pytest.approx(7) and "算不出來" in b                # 沒寫 stop：到算不出來為止


@pytest.fixture
def server():
    from cad_motion.viewer import start_server

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    s = start_server(port, "t")
    yield s
    s.stop()


def test_choose_what_to_show(make, server):
    """只顯示標了 key 的；超出範圍的一定顯示；圖表打開才算，而且只畫做得到的範圍。"""
    from cad_motion.calc_page import Page

    c = load_calc(make(GOOD, ('Output("周長", "mm")', 'Output("周長", "mm", key=True)')))
    p = Page(c, server)
    p.tick()
    assert "周長" in p.text.content and "夾角" not in p.text.content and not p.panel.visible and not p.chart.xs
    p.sliders["c"].value = 6.0
    p.tick()
    assert "⚠ 夾角" in p.text.content and "（+1.0）" in p.text.content       # 夾角 117° 超過 100°；周長比預設多 1
    p.handle("values", c.defaults)
    p.handle("pick", list(c.outputs))
    p.use_chart.value = True
    for _ in range(200):
        p.tick()
    assert "夾角" in p.text.content and "⚠" not in p.text.content
    assert p.panel.visible and (p.chart.xs[0], p.chart.xs[-1]) == (1, pytest.approx(7)) and "現在 90.0" in p.chart.text.content
    p.chart.pick.value = "周長"
    for _ in range(200):
        p.tick()
    assert "在 8.0～14.0 mm 之間" in p.chart.text.content


def test_calc_page_shows_only_possible_values(make, server, monkeypatch):
    from cad_motion.calc_page import Page

    c = load_calc(make(GOOD, *STOP))
    p = Page(c, server)

    def settle():
        for _ in range(500):
            p.tick()
            if all(p.done.get(k) == p._others(k, p.good) for k in c.inputs):
                return
        raise AssertionError("兩端一直沒算完")
    for k, v in (("a", 3.5), ("c", 4.5), ("b", 2.5)):
        settle()
        p.sliders[k].value = v
        settle()
        for n, s in p.sliders.items():
            for end in (s.min, s.max) if s.visible else ():
                assert not c.stopped({**p.good, n: end}), (n, end)
    p.sliders["c"].value = 9.0                                            # 在數字框打超過的數字：先停在極限，停止打字後才改數字框
    p.tick()
    assert p.sliders["c"].value == 9 and p.good["c"] <= p.sliders["c"].max and "到物理極限了" in p.status.content
    monkeypatch.setattr("cad_motion.calc_page.TYPING", 0)
    p.tick()
    assert p.sliders["c"].value == p.good["c"] and "到物理極限了" in p.status.content
    settle()
    p.sliders["c"].value = 4.0
    settle()
    p.sliders["c"].value = p.sliders["c"].max                             # 拉到底不洗版，原因在提示裡
    settle()
    assert p.status.content.startswith("✓") and "再大會卡住" not in p.status.content and "再大會卡住" in p.sliders["c"].hint
    p._set(c.defaults)
    settle()
    assert p.sliders["c"].max == pytest.approx(finish(c.travel("c", c.defaults))[1])


def test_viewer_sliders_follow_the_limits(server, monkeypatch):
    from cad_motion.viewer import App

    monkeypatch.setattr("cad_motion.viewer.TYPING", 0.05)

    cfg = parse({**copy.deepcopy(DATA), "interlocks": [LINK], "setups": {"自由": {}, "插銷固定": {"drive_range": {"bolt": (0, 0)}, "stops": {"bolt": ("", "卡榫")}}}})
    app = App(cfg, server)
    arm, bolt = app.sliders["arm"], app.sliders["bolt"]

    def drag(s, v):
        s.value = v
        app.events.put(("drive", (next(k for k, x in app.sliders.items() if x is s), v)))
        for _ in range(500):
            app.tick(0.02)
            time.sleep(0.001)
            if app.events.empty() and not app.late and not app.target and app.seen is app.mech.pose.joints:
                return
        raise AssertionError("沒有停下來")
    assert (arm.min, arm.max, bolt.min, bolt.max) == (-30, 60, 0, 20)
    drag(bolt, 5.0)
    assert (arm.min, arm.max) == (-30, 40) and "撞插銷" in arm.hint
    drag(arm, 40.0)
    assert (bolt.min, bolt.max) == (0, 5) and not app.status
    drag(arm, 55.0)                                                       # 在數字框打超過的數字：退回極限並說明
    assert arm.value == 40 and "撞插銷" in app.status
    app.handle("mode", True)
    assert not arm.visible and app.reset_btn.visible
    app.handle("mode", False)
    assert arm.visible and not app.reset_btn.visible
    app._switch("插銷固定")
    app.report()
    assert arm.visible and not bolt.visible and "現在不能動：插銷（" in app.table.content and "卡榫" in app.table.content


def test_typing_while_the_mechanism_is_still_moving(server, monkeypatch):
    """按了姿勢按鈕、還沒走完就打數字：以打的數字為準，不能被跟著動的滑桿蓋掉。"""
    from cad_motion.viewer import App

    monkeypatch.setattr("cad_motion.viewer.TYPING", 0)
    app = App(parse({**copy.deepcopy(DATA), "poses": {"up": {"arm": 60}}}), server)
    app.handle("pose", "up")
    app._approach()
    assert app.sliders["arm"].value == 60
    app.events.put(("drive", ("bolt", 12.0)))
    app.events.put(("drive", ("arm", 7.0)))
    for _ in range(300):
        app.tick(0.02)
    assert app.mech.drive_values() == pytest.approx({"arm": 7, "bolt": 12})
    assert (app.sliders["arm"].value, app.sliders["bolt"].value) == (7, 12)


def test_pose_finishes_after_switching_setup(server):
    """這個組態做不到的姿勢：自動換組態，而且要走到底；換組態的說明不能被當成碰到極限。"""
    from cad_motion.viewer import App

    app = App(parse({**copy.deepcopy(DATA), "poses": {"in": {"bolt": 20}}, "setups": {"固定": {"drive_range": {"bolt": (0, 0)}}, "自由": {}}}), server)
    app.handle("pose", "in")
    for _ in range(300):
        app.tick(0.02)
    assert app.mech.setup_name == "自由" and app.mech.drive_values()["bolt"] == pytest.approx(20) and "已換到" in app.status


FIX = ('"c": Input("邊 c", 5, 1, 10, "mm", note="斜邊")', '"c": Input("邊 c", 5, 1, 10, "mm", note="斜邊"), "hold": Input("固定", 0, 0, 1, switch=True), "d": Input("邊 d", 5, 1, 10, "mm", follow="c", until="hold")')
SUM = ('"round": p.a + p.b + p.c,', '"round": p.a + p.b + p.d,')


def test_switch_and_following_input(make, server):
    """邊 d 平常跟著邊 c、不顯示；打開「固定」後停在當下的值，可以自己調。"""
    from cad_motion.calc_page import Page

    c = load_calc(make(GOOD, FIX, SUM, *STOP))
    assert c.run({**c.defaults, "c": 5.2})["round"] == pytest.approx(12.2) and c.run({**c.defaults, "c": 5.2, "hold": 1})["round"] == 12
    assert c.params({**c.defaults, "c": 5.2})["inputs"]["d"]["value"] == 5.2
    p = Page(c, server)

    def settle():
        for _ in range(500):
            p.tick()
            if not p.job and all(p.done.get(k) == p._others(k, p.good) for k in c.inputs if k not in c.tied(p.good)):
                return
        raise AssertionError("兩端一直沒算完")
    settle()
    assert not p.sliders["d"].visible and "邊 d" not in p.status.content and "固定" not in p.by_label
    p.sliders["c"].value = 4.5
    settle()
    p.sliders["hold"].value = True
    settle()
    assert p.sliders["d"].visible and p.good["d"] == 4.5
    p.sliders["c"].value = 4.0
    settle()
    assert p.good["d"] == 4.5 and p.result["round"] == 11.5
    p.sliders["hold"].value = False
    settle()
    assert not p.sliders["d"].visible and p.good["d"] == 4.0


def test_switch_that_cannot_be_turned_is_greyed(make, server):
    from cad_motion.calc_page import Page

    hit = ('"round": p.a + p.b + p.c,', '"round": 99 if p.hold else 12,')
    c = load_calc(make(GOOD, FIX, hit, ('Output("周長", "mm")', 'Output("周長", "mm", hi=50, note="碰到牆", stop=True)')))
    assert c.reach(c.defaults, {**c.defaults, "hold": 1})[0]["hold"] == 0
    p = Page(c, server)
    p.tick()
    assert p.sliders["hold"].disabled and "現在不能動：固定（周長 要 ≤ 50（碰到牆））" in p.status.content


@pytest.mark.parametrize("swap, message", [(("0, 0, 1, switch=True", "0, 0, 5, switch=True"), "下限、上限要寫 0、1"), (('until="hold"', 'until="a"'), "switch=True 的輸入"), (('follow="c", ', ""), "一起寫")])
def test_switch_errors(make, swap, message):
    from cad_motion.config import ConfigError

    with pytest.raises(ConfigError, match=message):
        load_calc(make(GOOD, FIX, swap))
