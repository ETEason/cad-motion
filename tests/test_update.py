"""模型改了之後：轉軸移走要停下來並說出新位置；沒變不重做；撞到、改名、多零件都要抓到。"""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("cadgen")
from cad_motion.config import ConfigError, load  # noqa: E402
from cad_motion.solids import load_bodies  # noqa: E402
from cad_motion.update import compare_gaps, compare_pivots, compare_shapes, pivots, shapes, update  # noqa: E402

EX = Path(__file__).parents[1] / "skills/cad-motion/examples/crank_press"


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """範例模型的幾種改法，同時建好：{名稱: STEP}。"""
    src, d = (EX / "model.py").read_text(encoding="utf-8"), tmp_path_factory.mktemp("models")
    edits = {"same": [], "longer": [("R, L = 25.0", "R, L = 27.0")], "pin": [("PIN, GAP = 8.0", "PIN, GAP = 8.6")],
             "fat": [("2, 9.5, -12.5, 12.5", "2, 9.5, -12.5, 14.5")], "renamed": [('"Rod"', '"Conrod"')],
             "extra": [('named(stop, "Stop")', 'named(stop, "Stop"), named(box(0, 5, 60, 65, 60, 65), "Cover")')],
             "one_side": [("rod -= cyl(R, -6, 2,", "rod -= cyl(R + 3, -6, 2,")]}
    run = {}
    for n, pairs in edits.items():
        text = src
        for a, b in pairs:
            assert text.count(a) == 1
            text = text.replace(a, b)
        (d / n).mkdir()
        (d / n / "model.py").write_text(text, encoding="utf-8")
        run[n] = subprocess.Popen([sys.executable, "model.py"], cwd=d / n, env=os.environ | {"CADGEN_DAEMON": "0"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for n, p in run.items():
        text = p.communicate()[0].decode()
        assert p.returncode == 0, text
    return {n: d / n / "crank_press.step" for n in edits}


@pytest.fixture
def job(tmp_path, models):
    """(換模型, 執行)。執行回傳 (結束碼, 印出的文字)。"""
    cfg = tmp_path / "mechanism.toml"
    shutil.copy(EX / "mechanism.toml", cfg)
    shutil.copy(models["same"], tmp_path / "crank_press.step")

    def run(model=None, **kw):
        if model:
            shutil.copyfile(models[model], tmp_path / "crank_press.step")
        said = []
        code = update(cfg, setup="正常", device="cpu", log=said.append, **kw)
        return code, "\n".join(said)
    run.cfg = cfg
    return run


def test_unchanged_model_is_not_redone(job, tmp_path):
    code, text = job()
    assert code == 0 and "第一次執行" in text and "轉軸：3 個" in text and "干涉：沒有" in text
    made = {f: f.stat().st_mtime_ns for f in (tmp_path / "out").glob("*.*")}
    assert {f.name for f in made} >= {"clearance_turn.md", "turn.glb", "update.json"}
    code, text = job("same")
    assert code == 0 and "不用重做" in text
    assert all(f.stat().st_mtime_ns == t for f, t in made.items())
    job.cfg.write_text(job.cfg.read_text(encoding="utf-8") + '\n[eyes."旁邊"]\nat = [0, -900, 300]\nlook = [0, 0, 0]\n', encoding="utf-8")
    assert "不用重做" in job()[1]                                        # 只改畫面


def test_moved_pivot_stops_and_tells_the_new_place(job, tmp_path):
    job()
    made = (tmp_path / "out/turn.glb").stat().st_mtime_ns
    code, text = job("longer")
    assert code == 3 and "rod：移了 2.000 mm，at 要改成 [27, 0, 0]" in text and "loops「wrist」：移了 2.000 mm，at 要改成 [117, 0, 0]" in text
    assert "crank：" not in text and (tmp_path / "out/turn.glb").stat().st_mtime_ns == made
    assert job()[0] == 3                                               # 沒改設定檔就不會放行
    t = job.cfg.read_text(encoding="utf-8").replace("at = [25, 0, 0]", "at = [27, 0, 0]").replace("at = [115, 0, 0]", "at = [117, 0, 0]").replace("range = [-50, 0]", "range = [-54, 0]")
    job.cfg.write_text(t, encoding="utf-8")
    code, text = job()
    assert code == 0 and "改形" in text and "轉軸：3 個" in text and (tmp_path / "out/turn.glb").stat().st_mtime_ns != made


def test_resized_hole_is_not_a_moved_pivot_and_collision_is_found(job):
    job()
    code, text = job("pin")
    assert code == 0 and "改形 3 個" in text and "Crank" in text
    code, text = job("fat")
    assert code == 2 and "✗ turn／正常：Base × Slider 撞到了" in text and "極限太寬" in text
    code, again = job()
    assert code == 2 and "不用重做" in again and "撞到了" in again             # 有問題的結果不會變成通過


def test_renamed_and_new_parts(job):
    job()
    with pytest.raises(ConfigError, match="Conrod"):
        job("renamed")
    code, text = job("extra")
    assert code == 2 and "新零件沒歸到任何活動件" in text and "Cover" in text


def test_wrong_pivot_is_seen_without_history(tmp_path, models):
    shutil.copy(EX / "mechanism.toml", tmp_path)
    shutil.copy(models["longer"], tmp_path / "crank_press.step")
    cfg = load(tmp_path / "mechanism.toml")
    moved, _, good = compare_pivots(pivots(cfg, load_bodies(cfg)), None)
    assert len(moved) == 2 and good == 1 and "at 要改成 [27, 0, 0]" in moved[0]


def test_only_one_side_moved(tmp_path, models):
    shutil.copy(EX / "mechanism.toml", tmp_path)
    shutil.copy(models["same"], tmp_path / "crank_press.step")
    cfg = load(tmp_path / "mechanism.toml")
    old = pivots(cfg, load_bodies(cfg))
    shutil.copyfile(models["one_side"], tmp_path / "crank_press.step")
    moved, _, good = compare_pivots(pivots(cfg, load_bodies(cfg)), old)
    assert good == 2 and len(moved) == 1 and "「rod」的孔移了 3.000 mm，到 [28, 0, 0]" in moved[0] and "「crank」沒有跟著動" in moved[0]


def test_shapes_and_gaps(tmp_path, models):
    shutil.copy(EX / "mechanism.toml", tmp_path)
    shutil.copy(models["same"], tmp_path / "crank_press.step")
    a = shapes(load_bodies(load(tmp_path / "mechanism.toml")))
    b = {**a, "Rod": {**a["Rod"], "part": "crank"}}
    assert compare_shapes(b, a)["換零件"] == ["Rod（rod → crank）"] and not compare_shapes(a, a)["改形"]
    c = {**a, "Rod": {**a["Rod"], "num": [*a["Rod"]["num"][:2], *(x + 1 for x in a["Rod"]["num"][2:])]}}
    d = compare_shapes(c, a)
    assert d["移位"] == ["Rod"] and not d["改形"]
    k = ("go", "")
    assert compare_gaps({k: {("a", "b"): 0.2, ("a", "c"): 0.5, ("a", "d"): 0.3}}, {k: {("a", "b"): 0.6, ("a", "c"): 0.52}}, 1.0) == \
        ["go：a × b 間隙 0.60 → 0.20 mm", "go：a × d 間隙 1 以上 → 0.30 mm"]


def test_watch_redoes_after_saving(job, tmp_path, models):
    log = (tmp_path / "log.txt").open("w+", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "-u", "-m", "cad_motion.cli", "update", str(job.cfg), "--setup", "正常", "--device", "cpu", "--watch"], stdout=log, stderr=log)

    def wait(pattern, n=1):
        for _ in range(240):
            text = Path(log.name).read_text(encoding="utf-8")
            if len(re.findall(pattern, text)) >= n:
                return text
            assert p.poll() is None, text
            time.sleep(0.25)
        raise AssertionError(text)
    try:
        wait("✓ 完成")
        shutil.copyfile(models["longer"], tmp_path / "crank_press.step")
        wait("停下來，等設定檔改好")
        good = job.cfg.read_text(encoding="utf-8")
        job.cfg.write_text(good.replace('schema = 1', 'schema = 1\noops = 2'), encoding="utf-8")
        wait("oops")                                                     # 設定檔寫壞了也不會停掉
        job.cfg.write_text(good, encoding="utf-8")
        shutil.copyfile(models["pin"], tmp_path / "crank_press.step")
        wait("✓ 完成", 2)
    finally:
        p.terminate()
        p.wait()
