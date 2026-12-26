import json
from math import acos, degrees

import pytest

from cad_motion.calc import SCHEMA, CalcError, Input, Rod, load_calc, simple
from cad_motion.cli import main
from cad_motion.config import ConfigError

GOOD = '''
from math import acos, degrees
from cad_motion.calc import Input, Output, Plot, Rod
TITLE = "三角形"
INPUTS = {"a": Input("邊 a", 3, 1, 10, "mm"), "b": Input("邊 b", 4, 1, 10, "mm"), "c": Input("邊 c", 5, 1, 10, "mm", note="斜邊")}
OUTPUTS = {"angle": Output("夾角", "度", lo=20, hi=100, note="再大會卡住"), "round": Output("周長", "mm")}
PLOTS = [Plot("夾角", "c", ["angle"])]
def compute(p):
    return {"angle": degrees(acos((p.a**2 + p.b**2 - p.c**2) / (2 * p.a * p.b))), "round": p.a + p.b + p.c, "extra": "給 scene 用"}
def scene(p, r):
    assert r.extra
    return [Rod((0, 0, 0), (p.a, 0, 0))]
'''


@pytest.fixture
def make(tmp_path):
    def f(text=GOOD, *swap):
        for a, b in swap:
            assert a in text
            text = text.replace(a, b)
        p = tmp_path / "calc.py"
        p.write_text(text, encoding="utf-8")
        return p
    return f


def test_values_limits_and_sweep(make):
    c = load_calc(make())
    r = c.run(c.defaults)
    assert r["angle"] == pytest.approx(90) and r["round"] == 12 and not c.problems(r)
    assert "再大會卡住" in c.problems(c.run({**c.defaults, "c": 6}))["angle"]
    pts = list(c.sweep("c", c.defaults))
    assert pts[0][0] == 1 and pts[-1][0] == 10 and len(pts) == 61
    for x, r in pts:                                       # 三角形不成立的地方沒有值，其他照餘弦定理
        assert (r is None) == (not 1 <= x <= 7)
        assert r is None or r["angle"] == pytest.approx(degrees(acos((25 - x * x) / 24)))


def test_impossible_input_names_the_line(make):
    c = load_calc(make())
    with pytest.raises(CalcError, match=r"超出數學函式的範圍.*calc\.py 第 9 行"):
        c.run({**c.defaults, "c": 9})


def test_json_round_trip(make):
    c = load_calc(make())
    v = {"a": 3.5, "b": 4.0, "c": 6.5}
    d = json.loads(c.dumps(v))
    assert d["schema"] == SCHEMA and d["inputs"]["a"] == {"label": "邊 a", "value": 3.5, "unit": "mm", "default": 3}
    assert d["outputs"]["angle"]["ok"] is False and "extra" not in d["outputs"]
    assert c.read(json.dumps(d)) == v
    assert c.read('{"a": 2}') == {"a": 2.0, "b": 4.0, "c": 5.0}
    first, second = c.save(v), c.save(v)
    assert first != second and c.read(first.read_text(encoding="utf-8")) == v


@pytest.mark.parametrize("text, message", [
    ('{"z": 1}', "z：這一頁沒有這個輸入"), ('{"a": 99}', "a：99 超出範圍 1～10"), ('{"a": "x"}', "a：不是數字"), ("[1]", "找不到輸入值"), ("{", "不是有效的 JSON"),
    ('{"a": NaN}', "a：不是數字"), ('{"schema": "other", "inputs": {}}', "只認得"),
    ('{"schema": "cad-motion-params/1", "inputs": {"a": {"value": 2, "unit": "cm"}}}', "a：單位是 'cm'"),
])
def test_bad_params(make, text, message):
    with pytest.raises(ConfigError, match=message):
        load_calc(make()).read(text)


@pytest.mark.parametrize("swap, message", [
    (('Input("邊 a", 3,', 'Input("邊 a", 30,'), "INPUTS.a：預設值 30 不在 1～10"),
    (('"c", ["angle"]', '"c", ["angel"]'), "y＝'angel' 不在 OUTPUTS"),
    (('"c", ["angle"]', '"d", ["angle"]'), "x＝'d' 不在 INPUTS"),
    (('"c", ["angle"]', '"c", ["angle", "round"]'), "單位要相同"),
    (('"round": p.a', '"rond": p.a'), "compute 沒有回傳：round"),
    (("p.a + p.b", "p.q + p.b"), "q.*第 9 行"),
    (("def compute(p)", "def compute(p"), "第 8 行：SyntaxError"),
    (("def compute(p)", "def other(p)"), "compute：缺少這個函式"),
    (("p.a + p.b + p.c", "float('nan')"), "不是有限的數字：round"),
    (("Rod((0, 0, 0), (p.a, 0, 0))", "'x'"), "scene 只能回傳"),
])
def test_file_errors_point_at_the_place(make, swap, message):
    with pytest.raises(ConfigError, match=message):
        load_calc(make(GOOD, swap))


def test_project_file_is_left_alone(make, capsys):
    p = make()
    before = p.read_bytes()
    assert main(["calc", str(p), "--print"]) == 0
    assert "夾角\t90.0 度" in capsys.readouterr().out
    assert main(["calc", str(p), "--print", "--set", "c=6"]) == 2                 # 有項目超出範圍
    assert main(["calc", str(p), "--set", "c"]) == 1
    assert main(["calc", str(p), "--export", str(p)]) == 1                         # 不能蓋掉原始碼
    assert main(["calc", str(p), "--set", "c=6", "--export", str(p.parent / "x.json")]) == 0
    assert main(["calc", str(p), "--print", "--params", str(p.parent / "x.json")]) == 2
    assert p.read_bytes() == before and sorted(q.name for q in p.parent.iterdir()) == ["calc.py", "x.json"]


def test_step_is_a_round_number():
    assert Input("", 0, 0, 43).tick == 0.5 and Input("", 0, 0, 1000).tick == 10 and Input("", 0, 0, 1, step=0.3).tick == 0.3


# ---- 正式 CAD 模型 ----
CAD = (("import Input,", "import Cad, Part, Input,"), ("PLOTS =", 'PARTS = {"bar": Cad(stl="bar.stl", color="#112233")}\nPLOTS ='),
       ("return [Rod((0, 0, 0), (p.a, 0, 0))]", 'return [Part("bar", deg=90, about=(1, 0, 0), axis=(0, 0, 1), shift=(0, 0, p.a), why="" if p.b == 4 else "邊 b 改了", instead=[Rod((0, 0, 0), (p.a, 0, 0))])]'))


def test_cad_part_moves_with_the_sliders(make):
    import trimesh

    p = make(GOOD, *CAD)
    trimesh.creation.box(bounds=[[0, 0, 0], [3, 1, 1]]).export(p.parent / "bar.stl")
    c = load_calc(p)
    ((color, look), v, f), = c.cad()["bar"]
    s, = c.shapes({**c.defaults, "a": 2}, c.run(c.defaults))
    R, t = s.place()
    w = v @ R.T + t                                          # 繞 (1,0,0) 的 z 軸轉 90°，再上移 2：(x, y, z) → (1−y, x−1, z+2)
    assert color == "#112233" and look == "plastic" and len(f) == 12 and not s.why
    assert w.min(0) == pytest.approx([0, -1, 2]) and w.max(0) == pytest.approx([1, 2, 3])
    s, = c.shapes({**c.defaults, "b": 5}, c.run(c.defaults))
    assert s.why == "邊 b 改了" and simple([s]) == [Rod((0, 0, 0), (3, 0, 0))]


def test_missing_cad_still_calculates(make, capsys):
    p = make(GOOD, *CAD)
    assert main(["calc", str(p), "--print"]) == 0
    with pytest.raises(ConfigError, match=r"PARTS\.bar\.stl：找不到檔案"):
        load_calc(p).cad()


@pytest.mark.parametrize("swap, message", [
    (('Cad(stl="bar.stl", color="#112233")', '"bar.stl"'), "PARTS.bar：要用 Cad"),
    (('stl="bar.stl"', 'stl="bar.stl", step="a.step"'), "PARTS.bar：step 和 stl 要剛好寫一個"),
    (('stl="bar.stl"', 'step="a.step", labels="Arm"'), "PARTS.bar：labels 要是名稱的清單"),
    (('Part("bar"', 'Part("bra"'), "PARTS 沒有這一項"),
    (("return [Part", 'return [Part("bar"), Part'), "出現兩次"),
])
def test_cad_errors_point_at_the_place(make, swap, message):
    with pytest.raises(ConfigError, match=message):
        load_calc(make(GOOD, *CAD, swap))


STOP = (('lo=20, hi=100, note="再大會卡住")', 'lo=20, hi=100, note="再大會卡住", stop=True)'),)


def test_stop_limits_the_input(make):
    """夾角的物理極限 100°：a＝3、b＝4 時，c 最多 √(25 − 24·cos100°)＝5.401。"""
    c = load_calc(make(GOOD, *STOP))
    to, why = c.reach(c.defaults, {**c.defaults, "c": 6.5})
    assert to["c"] == pytest.approx(5.4005, abs=1e-3) and "夾角 要 ≤ 100（再大會卡住）" in why
    assert c.reach(c.defaults, {**c.defaults, "c": 5.2}) == ({**c.defaults, "c": 5.2}, "")
    with pytest.raises(ConfigError, match="實體做不到"):
        c.save({**c.defaults, "c": 6.5})
    assert load_calc(make(GOOD)).reach(c.defaults, {**c.defaults, "c": 6.5})[1] == ""      # 沒寫 stop 的只是警告


def test_defaults_must_be_possible(make):
    with pytest.raises(ConfigError, match="預設值就超出物理極限"):
        load_calc(make(GOOD, (STOP[0][0], 'lo=20, hi=80, stop=True)')))
