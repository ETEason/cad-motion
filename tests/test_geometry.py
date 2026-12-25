"""CAD／STL → 重量、重心、慣量、凸塊；和手算、cadgen 比對。"""
import numpy as np
import pytest

bd = pytest.importorskip("cadgen").build123d
from cad_motion.config import ConfigError, load, parse  # noqa: E402
from cad_motion.geometry import CM3, inertias, load_pieces  # noqa: E402
from cad_motion.interference import run  # noqa: E402
from cad_motion.physics import Physics  # noqa: E402
from cad_motion.solids import clean  # noqa: E402
from cad_motion.solver import Mechanism  # noqa: E402

TOML = """
schema = 1
name = "t"
[parts.base]
fixed = true
[parts.arm]
%s
[joints.j]
type = "revolute"
parent = "base"
child = "arm"
at = [0, 0, 0]
axis = [0, 1, 0]
range = [-180, 180]
[drives.d]
joint = "j"
"""


def lshape():
    """凹形：100×20×10 加 20×20×60，另加一支鋼銷。"""
    a = bd.Pos(50, 0, 0) * bd.Box(100, 20, 10) + bd.Pos(10, 0, 35) * bd.Box(20, 20, 60)
    pin = bd.Pos(90, 0, 25) * bd.Cylinder(4, 40)
    a.label, pin.label = "arm 中", "pin 1"
    return a, pin


def write(tmp_path, arm, extra=""):
    a, pin = lshape()
    bd.export_step(bd.Compound(children=[a, pin], label="t"), str(tmp_path / "t.step"))
    bd.export_stl(a, str(tmp_path / "arm.stl"), tolerance=0.001)
    (tmp_path / "m.toml").write_text(TOML % arm + extra, encoding="utf-8")
    return load(tmp_path / "m.toml")


STEEL = '[[materials]]\nlabels = ["pin *"]\ng_cm3 = 7.85\n'


def test_step_inertia_matches_cadgen_and_hand(tmp_path):
    from cadgen.geometry import mass_properties

    cfg = write(tmp_path, 'source = { step = "t.step" }\ndensity = { g_cm3 = 1.27 }', STEEL)
    m = inertias(cfg, load_pieces(cfg))["arm"]
    a, pin = lshape()
    ref = mass_properties([(a.solids()[0], 1.27 * CM3), (pin.solids()[0], 7.85 * CM3)])
    va, vp = 100 * 20 * 10 + 20 * 20 * 60, np.pi * 16 * 40
    assert m.kg == pytest.approx((va * 1.27 + vp * 7.85) * 1e-6, rel=1e-9)
    x = (1.27 * (20000 * 50 + 24000 * 10) + 7.85 * vp * 90) / (1.27 * va + 7.85 * vp)      # 手算重心 X
    assert m.com[0] == pytest.approx(x, abs=1e-6)
    assert m.com == pytest.approx(np.array([*ref.center_of_mass]), abs=1e-6)
    assert m.tensor == pytest.approx(np.array(ref.inertia).reshape(3, 3), rel=1e-6, abs=1e-6)
    again = inertias(cfg, load_pieces(cfg))["arm"]                                         # 第二次讀快取
    assert len(list((tmp_path / "out/cache").glob("*.npz"))) == 1
    assert (again.tensor == m.tensor).all() and again.kg == m.kg


def test_stl_equals_step(tmp_path):
    s = write(tmp_path, 'source = { step = "t.step", labels = ["arm*"], rotate = [0, 0, 90], move = [5, 6, 7] }\ndensity = { g_cm3 = 1 }')
    a = inertias(s, load_pieces(s))["arm"]
    t = write(tmp_path, 'source = { stl = "arm.stl", rotate = [0, 0, 90], move = [5, 6, 7] }\ndensity = { g_cm3 = 1 }')
    b = inertias(t, load_pieces(t))["arm"]
    assert b.kg == pytest.approx(a.kg, rel=1e-5) and b.com == pytest.approx(a.com, abs=1e-3)
    assert b.tensor == pytest.approx(a.tensor, rel=1e-4, abs=1e-2)
    assert a.com[1] == pytest.approx(6 + (20000 * 50 + 24000 * 10) / 44000, abs=1e-6)       # 轉 90° 後 X 變成 Y


def test_total_mass_goes_to_the_unknown_parts(tmp_path):
    cfg = write(tmp_path, 'source = { step = "t.step" }\nmass = { kg = 0.1 }', '[[materials]]\nlabels = ["pin *"]\nkg_each = 0.02\n')
    m = inertias(cfg, load_pieces(cfg))["arm"]
    assert m.kg == pytest.approx(0.1)
    assert m.com[0] == pytest.approx(0.8 * (20000 * 50 + 24000 * 10) / 44000 + 0.2 * 90, abs=1e-6)


def test_mujoco_gets_cad_inertia_and_swings_right(tmp_path):
    """複擺週期 2π√(I/mgL)，I、L 由 CAD 算。"""
    cfg = write(tmp_path, 'source = { step = "t.step" }\ndensity = { g_cm3 = 1.27 }', STEEL)
    m = Mechanism(cfg)
    p = Physics(m)
    q = p.inertia["arm"]
    L = np.hypot(q.com[0], q.com[2])
    rest = np.degrees(np.arctan2(q.com[0], q.com[2])) * -1 + 180                            # 重心在正下方的角度
    rest = (rest + 180) % 360 - 180
    assert m.goto(d=rest).point("arm", q.com) == pytest.approx([0, 0, -L], abs=1e-6)
    p.reset(m.goto(d=rest + 2))
    last, cross = 2.0, []
    for i in range(3000):
        p.step()
        x = p.joints()["j"] - rest
        if last > 0 >= x:
            cross.append(i)
        last = x
    I = q.tensor[1, 1] + q.kg * L * L
    assert (cross[1] - cross[0]) * 1e-3 == pytest.approx(2 * np.pi * np.sqrt(I * 1e-6 / (q.kg * 9.81 * L * 1e-3)), rel=3e-3)


def test_concave_part_from_several_hulls(tmp_path):
    """凹形零件拆成兩塊凸塊：凹處真的是空的，一整塊凸包則不是。"""
    import mujoco

    two = ('source = { step = "t.step", labels = ["arm*"] }\ndensity = { g_cm3 = 1 }\ncollision = [\n'
           '  { hull = ["arm*"], within = [[-1, -20, -10], [101, 20, 5]] },\n  { hull = ["arm*"], within = [[-1, -20, 5], [30, 20, 100]] },\n]')
    one = 'source = { step = "t.step", labels = ["arm*"] }\ndensity = { g_cm3 = 1 }\ncollision = [{ hull = ["arm*"] }]'
    for text, blocks, open_ in ((two, 2, True), (one, 1, False)):
        p = Physics(Mechanism(write(tmp_path, text)))
        assert p.model.nmesh == blocks
        g = np.array([-1], np.int32)
        d = mujoco.mj_ray(p.model, p.data, np.array([0.03, 0, 0.5]), np.array([0, 0, -1.0]), np.array([0, 0, 0, 1, 0, 0], np.uint8), 1, -1, g)
        z = 0.5 - d                                                                         # 凹處上方往下看，第一個碰到的高度
        assert (abs(z - 0.005) < 1e-6) == open_


def test_points_hull_needs_no_cad():
    cfg = parse({"schema": 1, "name": "p", "parts": {"base": {"fixed": True, "collision": [{"points": [(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)]}]}}, "joints": {}})
    assert Physics(Mechanism(cfg)).model.nmesh == 1


@pytest.mark.parametrize("arm, extra, words", [
    ('source = { step = "x.step" }', "", ["parts.arm.source.step", "x.step"]),
    ('source = { stl = "x.stl" }', "", ["parts.arm.source.stl", "x.stl"]),
    ('source = { step = "t.step", labels = ["amr*"] }', "", ["parts.arm.source.labels", "amr*", "arm 中"]),
    ('source = { step = "t.step", stl = "a.stl" }', "", ["parts.arm.source", "剛好寫一個"]),
    ('source = { stl = "arm.stl", labels = ["a"] }', "", ["parts.arm.source", "labels"]),
    ('source = { step = "t.step" }\ndensity = { g_cm3 = -1 }', "", ["parts.arm.density.g_cm3"]),
    ('source = { step = "t.step" }', "", ["parts.arm", "arm 中", "pin 1", "density"]),
    ('source = { step = "t.step" }\nmass = { kg = 0.001 }', STEEL, ["parts.arm.mass", "還小"]),
    ('source = { step = "t.step" }\ndensity = { g_cm3 = 1 }\ncollision = [{ hull = ["pn*"] }]', "", ["parts.arm.collision[0].hull", "pn*", "pin 1"]),
    ('source = { step = "t.step" }\ndensity = { g_cm3 = 1 }\ncollision = [{ box = [1, 1, 1] }]', "", ["parts.arm.collision.0", "at"]),
    ('density = { g_cm3 = 1 }\ncollision = [{ hull = ["a"] }]', "", ["parts.arm", "source"]),
    ("", "", ["parts.arm.mass", "parts.arm.com"]),
    ('mass = { kg = 1 }\ncom = [0, 0, 1]', '[[materials]]\nlabels = ["a"]\n', ["materials.0", "g_cm3"]),
])
def test_error_names_part_and_field(tmp_path, arm, extra, words):
    with pytest.raises(ConfigError) as e:
        Physics(Mechanism(write(tmp_path, arm, extra)))
    for w in words:
        assert w in str(e.value)


def test_open_stl_is_refused(tmp_path):
    cfg = write(tmp_path, 'source = { stl = "arm.stl" }\ndensity = { g_cm3 = 1 }')
    import trimesh
    m = trimesh.load_mesh(tmp_path / "arm.stl")
    m.update_faces(np.arange(len(m.faces)) > 0)
    m.export(tmp_path / "arm.stl")
    with pytest.raises(ConfigError, match="不是封閉網格"):
        load_pieces(cfg)


def test_label_repair():
    assert clean("中央 1".encode().decode("latin-1")) == "中央 1"
    assert clean("上 é") == "上 é" and clean("plain") == "plain" and clean(None) == ""


def test_stl_interference_volume(tmp_path):
    """STL 方塊推進 STEP 方塊：體積用網格布林，數值可手算。"""
    pytest.importorskip("warp")
    w = bd.Pos(100, 0, 0) * bd.Box(20, 30, 30)
    w.label = "wall"
    bd.export_step(bd.Compound(children=[w], label="t"), str(tmp_path / "w.step"))
    bd.export_stl(bd.Box(20, 10, 10), str(tmp_path / "b.stl"))
    (tmp_path / "m.toml").write_text("""
schema = 1
name = "t"
[parts.wall]
fixed = true
source = { step = "w.step" }
[parts.block]
source = { stl = "b.stl", scale = 1 }
[joints.j]
type = "slider"
parent = "wall"
child = "block"
at = [0, 0, 0]
axis = [1, 0, 0]
range = [0, 90]
[drives.d]
joint = "j"
[motions.go]
steps = [{ d = "min" }, { d = "max" }]
""", encoding="utf-8")
    r, = run(load(tmp_path / "m.toml"), "go")
    (p,), = [r.hits]
    s0, s1, v, s = p.hits[0]
    assert v == pytest.approx(1000, rel=1e-3) and r.route.drives(s0)["d"] == pytest.approx(80, abs=0.05)
    assert set(p.doubts) == {"stl"}


def test_animation_merges_files_and_keeps_places(tmp_path):
    """兩個 STEP、其中一個要搬位置：合成一個檔案，位置和顏色都對。"""
    from cad_motion.animate import _merge
    from cad_motion.solids import leaves, load_bodies

    cfg = write(tmp_path, 'source = [{ step = "t.step", labels = ["pin *"], move = [0, 0, 100] }, { step = "u.step" }]\ndensity = { g_cm3 = 1 }')
    b = bd.Box(1, 2, 3)
    b.label = "box"
    bd.export_step(bd.Compound(children=[b], label="u"), str(tmp_path / "u.step"))
    old = load_bodies(cfg)
    new = _merge(cfg, old, tmp_path / "all.step")
    got = {r: (l, x.shape().bounding_box()) for l, r, x in leaves(tmp_path / "all.step")}
    assert {q.name for q in new} == {"pin 1", "box"}
    for q in new:
        l, bb = got[q.ref]
        assert l == q.name and [*bb.min] == pytest.approx(q.lo, abs=1e-5)
