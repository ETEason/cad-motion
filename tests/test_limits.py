"""物理極限：碰到就停、說得出原因、會用 CAD 核對。位置都能手算。"""
import copy

import numpy as np
import pytest

from cad_motion.config import ConfigError, parse
from cad_motion.physics import Physics
from cad_motion.solver import LimitError, Mechanism, SolveError

ROD = {"cylinder": (5, 400), "at": (0, 0, -200)}
DATA = {"schema": 1, "name": "t",
        "parts": {"base": {"fixed": True}, "arm": {"mass": {"kg": 0.5}, "com": (0, 0, -200), "visual": [ROD]}, "bolt": {"mass": {"kg": 0.1}, "com": (0, 50, 0)}},
        "joints": {"arm": dict(type="revolute", parent="base", child="arm", at=(0, 0, 0), axis=(1, 0, 0), range=(-30, 60), stops=("下擋塊", "上擋塊")),
                   "bolt": dict(type="slider", parent="base", child="bolt", at=(0, 50, 0), axis=(0, 1, 0), range=(0, 20))},
        "drives": {"arm": {"joint": "arm", "label": "手臂"}, "bolt": {"joint": "bolt", "label": "插銷"}}}
LINK = {"joint": "arm", "by": "bolt", "high": [(0, 60), (10, 20)], "note": "撞插銷"}


def mech(limits=True, **extra):
    return Mechanism(parse({**copy.deepcopy(DATA), **extra}), limits=limits)


def test_stops_at_the_limit_and_says_why():
    m = mech()
    with pytest.raises(LimitError, match="手臂 60°（上擋塊）"):
        m.goto(arm=75)
    assert m.pose.joints["arm"] == pytest.approx(60, abs=2e-3)            # 停在止擋，不是退回原位
    assert any("上擋塊" in t for t in m.touching())
    m.goto(arm=-30)                                                       # 剛好到極限是可以的
    assert "下擋塊" in "".join(m.touching())
    assert mech(limits=False).goto(arm=75).joints["arm"] == 75


def test_follower_limit_stops_the_drive():
    """從動關節先到極限：齒比 2，手臂轉到 15° 時從動件到 30°。"""
    d = copy.deepcopy(DATA)
    d["parts"]["gear"] = {}
    d["joints"]["gear"] = dict(type="revolute", parent="base", child="gear", at=(0, 9, 0), axis=(1, 0, 0), range=(-90, 30), stops=("", "齒輪擋塊"))
    d["couplings"] = [{"joint": "gear", "terms": {"arm": 2}}]
    m = Mechanism(parse(d))
    with pytest.raises(LimitError, match="齒輪擋塊"):
        m.goto(arm=40)
    assert m.pose.joints["arm"] == pytest.approx(15, abs=2e-3)


def test_interlock_blocks_from_both_sides():
    m = mech(interlocks=[LINK])
    m.goto(bolt=5)                                                        # 內插：上限 40
    with pytest.raises(LimitError, match="插銷 5 mm 時，手臂最多 40°（撞插銷）"):
        m.goto(arm=55)
    assert m.pose.joints["arm"] == pytest.approx(40, abs=2e-3)
    with pytest.raises(LimitError, match="撞插銷"):                       # 手臂停在 40，插銷就推不進去
        m.goto(bolt=20)
    assert m.pose.joints["bolt"] == pytest.approx(5, abs=2e-3)
    assert m.limits_at(m.pose.joints)["bolt"][1] == pytest.approx(5, abs=2e-3)
    m.goto(arm=20)
    m.goto(bolt=20)


def test_plan_finds_an_order_that_works():
    m = mech(interlocks=[LINK])
    m.goto(arm=60)
    steps = m.plan(arm=-30, bolt=20)
    for s in steps:
        m.goto(**s)
    assert m.drive_values() == pytest.approx({"arm": -30, "bolt": 20})
    m.goto(bolt=0)
    m.goto(arm=0)
    assert m.plan(arm=60, bolt=20)                                        # 做不到的目標也要回傳，讓 goto 說明原因
    assert m.drive_values() == pytest.approx({"arm": 0, "bolt": 0})       # 只是計畫，不能真的移動


@pytest.mark.parametrize("bolt, low", [(0, -60), (5, -40)])
def test_physics_stops_at_limits_and_interlocks(bolt, low):
    """重心在上方的桿子往下倒，要停在極限；極限跟著插銷位置變。"""
    d = copy.deepcopy(DATA)
    d["parts"]["arm"].update(com=(0, 0, 200), visual=[{**ROD, "at": (0, 0, 200)}])
    d["joints"]["arm"].update(range=(-60, 60), damping=20)
    d["drives"]["bolt"]["hold"] = True
    d["interlocks"] = [{"joint": "arm", "by": "bolt", "low": [(0, -60), (10, -20)]}]
    m = Mechanism(parse(d))
    m.goto(bolt=bolt)
    p = Physics(m, [])
    p.reset(m.goto(arm=-5))
    p.step(4500)
    assert p.joints()["arm"] == pytest.approx(low, abs=0.1)


@pytest.mark.parametrize("edit, words", [
    (lambda d: d["joints"]["arm"].pop("range"), ["joints.arm.range", "continuous"]),
    (lambda d: d["joints"]["bolt"].update(continuous=True), ["joints.bolt", "revolute"]),
    (lambda d: d["joints"]["bolt"].update(lock=25), ["joints.bolt.lock", "0～20"]),
    (lambda d: d.update(poses={"a": {"arm": 90}}), ["poses.a.arm", "-30～60"]),
    (lambda d: d.update(setups={"s": {"drive_range": {"arm": [0, 80]}}}), ["setups.s.drive_range.arm", "-30～60"]),
    (lambda d: d.update(interlocks=[{**LINK, "by": "nope"}]), ["interlocks[0]", "nope"]),
    (lambda d: d.update(interlocks=[{**LINK, "high": [(5, 1), (0, 2)]}]), ["interlocks.0", "由小到大"]),
])
def test_config_errors_name_the_field(edit, words):
    d = copy.deepcopy(DATA)
    edit(d)
    with pytest.raises(ConfigError) as e:
        parse(d)
    for w in words:
        assert w in str(e.value)


def test_start_outside_limits_is_reported():
    with pytest.raises(SolveError, match="起始姿勢就超出極限"):
        mech(interlocks=[{"joint": "arm", "by": "bolt", "low": [(0, 10)], "note": "擋住"}])


# ---- 用 CAD 找極限 ----
def slab(tmp_path, top):
    """10 mm 方塊往 ±X 走：右邊的牆在 25 碰到，左邊的牆在 −15 碰到。"""
    bd = pytest.importorskip("cadgen").build123d
    from cad_motion.config import load

    box = lambda l, size, at: (lambda s: (setattr(s, "label", l), s)[1])(bd.Solid.make_box(*size).moved(bd.Location(tuple(np.subtract(at, np.array(size) / 2)))))
    bd.export_step(bd.Compound(children=[box("wall R", (4, 40, 40), (32, 0, 0)), box("wall L", (4, 40, 40), (-22, 0, 0)), box("block", (10, 10, 10), (0, 0, 0))], label="t"), str(tmp_path / "t.step"))
    (tmp_path / "m.toml").write_text(f'''schema = 1
name = "t"
[parts.wall]
fixed = true
source = {{ step = "t.step", labels = ["wall *"] }}
[parts.block]
source = {{ step = "t.step", labels = ["block"] }}
[joints.j]
type = "slider"
parent = "wall"
child = "block"
at = [0, 0, 0]
axis = [1, 0, 0]
range = [-15, {top}]
[drives.d]
joint = "j"
''', encoding="utf-8")
    return load(tmp_path / "m.toml")


def test_limits_command_finds_contact(tmp_path, capsys):
    from cad_motion.cli import main
    from cad_motion.limits import search

    f = search(slab(tmp_path, 25), None, grid=20)
    down, up = f.ways
    assert (down.at, up.at) == (pytest.approx(-15, abs=0.03), pytest.approx(25, abs=0.03)) and "wall R" in up.why
    assert not f.bad and f.n_grid == 20
    assert main(["limits", str(tmp_path / "m.toml")]) == 0
    slab(tmp_path, 30)                                                    # 寫得太寬：要抓到，結束碼 2
    assert main(["limits", str(tmp_path / "m.toml")]) == 2
    assert "多了 4.99" in capsys.readouterr().out


def test_limits_tell_where_contact_starts(tmp_path, capsys):
    """接觸面只有 0.5 mm²：要多走 2 mm 才累積到 1 mm³，但一碰到就要說。"""
    from cad_motion.cli import main
    bd = pytest.importorskip("cadgen").build123d
    slab(tmp_path, 26.5)
    box = lambda l, s, at: (b := bd.Solid.make_box(*s).moved(bd.Location(tuple(p - q / 2 for p, q in zip(at, s)))), setattr(b, "label", l))[0]
    bd.export_step(bd.Compound(children=[box("wall R", (4, 0.5, 1), (32, 0, 0)), box("wall L", (4, 40, 40), (-22, 0, 0)), box("block", (10, 10, 10), (0, 0, 0))], label="t"), str(tmp_path / "t.step"))
    assert main(["limits", str(tmp_path / "m.toml")]) == 0
    out = capsys.readouterr().out
    assert "27.00 mm 碰到" in out and "25.04 mm 就開始接觸，設定多了 1.46" in out


def test_limits_search_past_one_turn(tmp_path):
    """減速機構用旋鈕當驅動：要轉 1250° 才碰到，不能只找 360°。"""
    from cad_motion.config import load
    from cad_motion.limits import search
    slab(tmp_path, 25)
    f = tmp_path / "m.toml"
    f.write_text(f.read_text(encoding="utf-8").replace('joint = "j"', 'joint = "k"') + '''[parts.knob]
mass = { kg = 0.1 }
com = [0, 0, 60]
[joints.k]
type = "revolute"
parent = "wall"
child = "knob"
at = [0, 0, 60]
axis = [1, 0, 0]
range = [-750, 1250]
[[couplings]]
joint = "j"
terms = { k = 0.02 }
''', encoding="utf-8")
    down, up = search(load(f), None, grid=5).ways
    assert (down.at, up.at) == (pytest.approx(-750, abs=3), pytest.approx(1250, abs=3)) and "wall R" in up.why


def test_limits_name_the_part_that_touches_first(tmp_path, capsys):
    """小擋塊先貼到，走到大平面相碰才累積到 1 mm³：兩個都要說。"""
    from cad_motion.cli import main
    bd = pytest.importorskip("cadgen").build123d
    slab(tmp_path, 25)
    box = lambda l, s, at: (b := bd.Solid.make_box(*s).moved(bd.Location(tuple(p - q / 2 for p, q in zip(at, s)))), setattr(b, "label", l))[0]
    bd.export_step(bd.Compound(children=[box("wall stop", (4.06, 1, 1), (31.97, 0, 4)), box("wall R", (4, 40, 40), (32, 0, 0)), box("wall L", (4, 40, 40), (-22, 0, 0)), box("block", (10, 10, 10), (0, 0, 0))], label="t"), str(tmp_path / "t.step"))
    main(["limits", str(tmp_path / "m.toml")])
    line = next(x for x in capsys.readouterr().out.splitlines() if "往上" in x)
    assert "碰到 wall R × block" in line and "24.96 mm 就開始接觸（wall stop × block）" in line
