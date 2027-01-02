"""全程干涉：故意干涉、體積和位置都能手算的案例。"""
import numpy as np
import pytest

pytest.importorskip("warp")
bd = pytest.importorskip("cadgen").build123d
from cad_motion.config import ConfigError, load  # noqa: E402
from cad_motion.interference import run  # noqa: E402

TOML = """
schema = 1
name = "t"
[parts.wall]
fixed = true
source = {{ step = "t.step", labels = ["wall*"] }}
[parts.block]
source = {{ step = "t.step", labels = ["block"] }}
[joints.j]
type = "{kind}"
parent = "wall"
child = "block"
at = [0, 0, 0]
axis = {axis}
range = {range}
[drives.d]
joint = "j"
[motions.go]
steps = [{{ d = "min" }}, {{ d = "max" }}]
"""


def case(tmp_path, solids, kind="slider", axis="[1, 0, 0]", range="[0, 40]", extra=""):
    for l, s in solids.items():
        s.label = l
    bd.export_step(bd.Compound(children=[*solids.values()], label="t"), str(tmp_path / "t.step"))
    (tmp_path / "m.toml").write_text(TOML.format(kind=kind, axis=axis, range=range) + extra, encoding="utf-8")
    r, = run(load(tmp_path / "m.toml"), "go")
    return r


def solid(size, at):
    return bd.Solid.make_box(*size).moved(bd.Location(tuple(np.subtract(at, np.array(size) / 2))))


def test_slider_hits_wall(tmp_path):
    """10 mm 方塊往 +X 走 40；牆在 x=30～34，高度重疊 6：x=25 碰到，滿疊體積 4×10×6＝240。"""
    r = case(tmp_path, {"wall": solid((4, 40, 40), (32, 0, 22)), "block": solid((10, 10, 10), (0, 0, 3))})
    (s0, s1, v, s), = r.hits[0].hits
    assert r.route.drives(s0)["d"] == pytest.approx(25, abs=0.1) and r.route.drives(s1)["d"] == pytest.approx(39, abs=0.1)
    assert v == pytest.approx(240, abs=0.01)


def test_thin_plate_between_samples(tmp_path):
    """0.1 mm 薄片從旁邊經過 0.05 mm 的刀尖：起始取樣每 2 mm 一次會整個跨過去，加密後要抓到。"""
    r = case(tmp_path, {"wall": solid((0.05, 20, 20), (21, 0, 0)), "block": solid((0.1, 20, 20), (0, 0, 0))},
             extra="[clearance]\nvolume = 0.5\n")
    assert len(r.hits) == 1 and r.hits[0].hits[0][2] == pytest.approx(20, rel=1e-3)


def test_near_miss_is_proven(tmp_path):
    """轉動的桿子離柱子 0.2：不算干涉，要回報 0.2，而且要證明整段都不會碰到。"""
    r = case(tmp_path, {"wall": solid((10, 10, 10), (35.2, 0, 0)), "block": solid((60, 4, 4), (0, 0, 0))},
             kind="revolute", axis="[0, 0, 1]", range="[-90, 90]")
    p, = r.pairs
    assert not r.hits and len(p.unproven) == len(p.touching) == 0
    assert p.gap == pytest.approx(35.2 - 5 - np.hypot(30, 2), abs=2e-3)


def test_block_inside_hollow(tmp_path):
    """整個在裡面、表面沒碰到，也是干涉。"""
    r = case(tmp_path, {"wall": solid((100, 60, 60), (0, 0, 0)), "block": solid((10, 10, 10), (0, 0, 0))}, range="[0, 5]")
    assert r.hits and r.hits[0].hits[0][2] == pytest.approx(1000, rel=1e-6)


def test_expected_overlap_and_bad_label(tmp_path):
    solids = lambda: {"wall": solid((4, 40, 40), (32, 0, 22)), "block": solid((10, 10, 10), (0, 0, 3))}
    allow = '[clearance]\nexpected = [{ a = "block", b = "wall", max_volume = %d, reason = "壓入" }]\n'
    assert not case(tmp_path, solids(), extra=allow % 250).hits
    assert case(tmp_path, solids(), extra=allow % 50).hits                  # 超過允許的體積仍然算干涉
    (tmp_path / "m.toml").write_text((tmp_path / "m.toml").read_text().replace('"block"] }', '"blokc"] }'))
    with pytest.raises(ConfigError, match="parts.block.source.labels：「blokc」"):
        run(load(tmp_path / "m.toml"), "go")


def test_low_memory_means_fewer_workers(monkeypatch):
    from cad_motion import interference as I

    monkeypatch.setattr(I, "WORKERS", 6)
    for mb, n in ((16000, 6), (7000, 3), (1000, 1), (None, 3)):
        monkeypatch.setattr(I, "free_mb", lambda mb=mb: mb)
        assert I.workers() == n


def test_big_checks_take_turns(tmp_path):
    """第二個要等第一個放手。"""
    import subprocess
    import sys

    from cad_motion.interference import _queue
    first = _queue()
    if first is None:
        pytest.skip("這個系統不排隊")
    p = subprocess.Popen([sys.executable, "-c", "from cad_motion.interference import _queue; _queue(); print('開始')"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert "等它做完" in p.stderr.readline().decode()
    assert p.poll() is None
    first.close()
    assert "開始" in p.communicate(timeout=30)[0].decode()


def test_coplanar_bars_crossing(tmp_path):
    """兩根共面的桿子交叉：體積有解析解。CAD 布林在共面時可能悄悄回傳錯的值，要靠網格核對。"""
    r = case(tmp_path, {"wall": solid((100, 10, 10), (0, 0, 0)), "block": solid((100, 10, 10), (0, 0, 0))},
             kind="revolute", axis="[0, 0, 1]", range="[30, 90]")
    p, = r.hits
    s0, s1, v, s = p.hits[0]
    assert len(p.hits) == 1 and v == pytest.approx(10 * 100 / np.sin(np.radians(30)), rel=0.01)
    for s, v in p.volumes.items():
        assert v == pytest.approx(1000 / np.sin(np.radians(r.route.drives(s)["d"])), rel=0.01)


def test_smallest_gap_at_the_end_of_travel(tmp_path):
    """越走越近：最小間隙在終點，不是最後一段的中點。"""
    r = case(tmp_path, {"wall": solid((10, 40, 40), (40, 0, 0)), "block": solid((10, 10, 10), (0, 0, 0))}, range="[0, 29.7]", extra="[clearance]\nnear = 3\n")
    p, = r.pairs
    assert p.gap == pytest.approx(0.3, abs=1e-6) and r.route.drives(p.gap_at)["d"] == pytest.approx(29.7)


def test_coloured_step_can_be_sent_to_workers(tmp_path):
    """FreeCAD 匯出的 STEP 每個實體都有顏色；實體要存得成檔才交得出去。"""
    import pickle
    from cad_motion.solids import load_bodies
    a, b = solid((10, 40, 40), (40, 0, 0)), solid((10, 10, 10), (0, 0, 0))
    a.color, b.color = bd.Color("red"), bd.Color("blue")
    case(tmp_path, {"wall": a, "block": b}, range="[0, 20]")
    for x in load_bodies(load(tmp_path / "m.toml")):
        assert pickle.loads(pickle.dumps(x.solid)).volume == pytest.approx(x.solid.volume)


def test_report_lists_each_contact_separately(tmp_path):
    """兩端各有一個擋塊剛好貼到：要寫成兩段，不能寫成全程貼著。輸出位置可以給資料夾。"""
    from cad_motion.cli import main
    w = bd.Compound(children=[solid((10, 40, 40), (-20, 0, 0)), solid((10, 40, 40), (40, 0, 0))])
    a, b = w.children
    a.label, b.label = "wall a", "wall b"
    k = solid((30, 10, 10), (0, 0, 0))
    bridge = solid((60, 4, 4), (10, 30, 0))
    case(tmp_path, {"wall": bd.Solid(a.fuse(b, solid((70, 4, 40), (10, 21, 0))).solids()[0].wrapped), "block": k}, range="[0, 20]")
    assert main(["clearance", str(tmp_path / "m.toml"), "--out", str(tmp_path / "new")]) == 0
    text = (tmp_path / "new" / "clearance_go.md").read_text(encoding="utf-8")
    line = next(x for x in text.splitlines() if x.startswith("| ") and " ～ " in x)
    assert line.count(" ～ ") == 2 and "d 0.00 ～" in line and "～ d 20.00" in line
    assert (tmp_path / "new" / "clearance_go.json").is_file()
