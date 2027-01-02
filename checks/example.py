"""整套工具的驗收，用 skills/cad-motion/examples/crank_press（有解析解）。裝到新設備後跑這支，確認每個功能都正常。約 1 分鐘。

uv run --extra cad python checks/example.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from math import acos, asin, cos, degrees, radians, sin, sqrt
from pathlib import Path

import numpy as np

from browser import bound, opened

ROOT = Path(__file__).resolve().parents[1]
EX, OUT = ROOT / "skills/cad-motion/examples/crank_press", ROOT / "out/example"
R, L = 25.0, 90.0
x_of = lambda a: R * cos(radians(a)) + sqrt(L * L - (R * sin(radians(a))) ** 2)


def run(*a):
    r = subprocess.run([sys.executable, "-m", "cad_motion.cli", *map(str, a)], capture_output=True, text=True, cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


def positions():
    """求解器、計算頁的 CAD 擺放、解析解，三者要一樣。"""
    from cad_motion.calc import load_calc
    from cad_motion.config import load
    from cad_motion.solver import Mechanism

    m, c, far, swing, cad = Mechanism(load(EX / "mechanism.toml"), "正常"), load_calc(EX / "calc.py"), 0, 0, 0
    rng = np.random.default_rng(0)
    pts = {n: rng.uniform(-50, 120, (20, 3)) for n in ("crank", "rod", "slider")}
    for a in range(0, 361, 5):
        pose = m.goto(crank=a)
        v = m.measures()
        far = max(far, abs(v["x"] - x_of(a)))
        swing = max(swing, abs(v["swing"] + degrees(asin(R * sin(radians(a)) / L))))
        val = {**c.defaults, "angle": float(a)}
        for s in c.shapes(val, c.run(val)):
            if s.name in pts:
                Q, t = s.place()
                cad = max(cad, max(np.linalg.norm(Q @ p + t - pose.point(s.name, p)) for p in pts[s.name]))
    return [("求解器和解析解", far < 1e-6 and swing < 1e-6, f"轉一圈，滑塊位置最多差 {far:.1e} mm、連桿擺角 {swing:.1e}°"),
            ("計算頁的 CAD 位置和求解器", cad < 1e-6, f"最多差 {cad:.1e} mm")]


def clearance():
    out = OUT / "clearance.md"
    code, text = run("clearance", EX / "mechanism.toml", "--out", out)
    d = json.dumps(json.loads(out.with_suffix(".json").read_text(encoding="utf-8")), ensure_ascii=False)
    rows = [r.split("|") for r in out.read_text(encoding="utf-8").splitlines() if r.startswith("| Slider × Stop")]
    num = lambda s: float(s.split()[-1])
    x = 113 + 1 / (7.5 * 24)                              # 滑塊前緣越過擋塊、重疊到 1 mm³ 時的位置
    want = degrees(acos((x * x + R * R - L * L) / (2 * x * R)))
    ends = sorted([num(rows[0][3]), 360 - num(rows[1][2])]) if len(rows) == 2 else [0, 0]
    good = code == 2 and max(abs(e - want) for e in ends) < 0.1 and all(abs(num(r[4]) - 360) < 1 for r in rows) and "正常：沒有干涉" in out.read_text(encoding="utf-8") and "Stop" in d
    return [("干涉檢查", good, f"「正常」沒有干涉；「有擋塊」離最遠端 {ends[0]:.2f}°、{ends[1]:.2f}° 內撞到（手算 {want:.2f}°），體積 360 mm³")]


def limits():
    """極限：「正常」走得完整圈；「有擋塊」要找出滑塊碰到擋塊的角度。"""
    ok, _ = run("limits", EX / "mechanism.toml", "--setup", "正常")
    code, text = run("limits", EX / "mechanism.toml", "--setup", "有擋塊", "--at", "crank=180")
    got = [float(re.search(rf"曲柄 {d}：([\d.]+)° 碰到 Stop × Slider", text)[1]) for d in ("往下", "往上")] if "碰到 Stop" in text else [0, 0]
    x = 113 + 1 / (7.5 * 24)
    want = degrees(acos((x * x + R * R - L * L) / (2 * x * R)))
    return [("物理極限", ok == 0 and code == 2 and max(abs(got[0] - want), abs(360 - got[1] - want)) < 0.05,
             f"「正常」沒有東西擋；「有擋塊」曲柄只能在 {got[0]:.2f}～{got[1]:.2f}° 之間（手算 {want:.2f}～{360 - want:.2f}°），設定太寬有抓到")]


def animate():
    out = OUT / "turn.glb"
    code, text = run("animate", EX / "mechanism.toml", "--setup", "正常", "--out", out)
    return [("動畫輸出", code == 0 and out.stat().st_size > 5e4 and out.read_bytes()[:4] == b"glTF", str(out.relative_to(ROOT)) if code == 0 else text[-300:])]


def update():
    """模型改過之後：轉軸移走要停下來；改回來就放行。"""
    d = OUT / "update"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir()
    for f in ("mechanism.toml", "crank_press.step"):
        shutil.copy(EX / f, d)
    go = lambda: run("update", d / "mechanism.toml", "--setup", "正常")
    first, a = go()
    (d / "model.py").write_text((EX / "model.py").read_text(encoding="utf-8").replace("R, L = 25.0", "R, L = 27.0"), encoding="utf-8")
    subprocess.run([sys.executable, "model.py"], cwd=d, check=True, capture_output=True, env=os.environ | {"CADGEN_DAEMON": "0"})      # 不留下背景程式
    moved, b = go()
    shutil.copyfile(EX / "crank_press.step", d / "crank_press.step")
    again, c = go()
    good = first == 0 and "干涉：沒有" in a and moved == 3 and "at 要改成 [27, 0, 0]" in b and again == 0 and "不用重做" in c
    return [("模型改過之後", good, "第一次記下模型；曲柄半徑 25 改成 27 時停下來，並說出新的轉軸位置；改回來後不用重做" if good else (a + b + c)[-600:])]


def physics():
    from cad_motion.config import load
    from cad_motion.geometry import load_pieces
    from cad_motion.physics import Physics
    from cad_motion.solver import Mechanism

    cfg = load(EX / "mechanism.toml")
    kg = {n: i.kg for n, i in Physics(Mechanism(cfg, "正常"), load_pieces(cfg)).inertia.items()}
    want = 1.27e-6 * (40 * 7.5 * 25 + np.pi * 16 * 10)
    return [("CAD 重量", abs(kg["slider"] - want) < 1e-3 * want, f"滑塊 {kg['slider'] * 1000:.2f} g（手算 {want * 1000:.2f}）")]


def view():
    with opened(EX / "mechanism.toml", 8097) as p:
        one = p.shot(OUT / "view_0度.png")
        p.drive("曲柄（°）", 120)
        two, n = p.shot(OUT / "view_120度.png"), p.num("滑塊位置")
        d = int((np.abs(one[100:, :850].astype(int) - two[100:, :850]).max(-1) > 30).sum())
        px = lambda a, b: int((np.abs(a[100:, :850].astype(int) - b[100:, :850]).max(-1) > 30).sum())
        p.click("外觀")                                              # 展開那一組
        p.p.get_by_label("碰撞形狀").click()
        p.p.wait_for_timeout(1200)
        ghost = p.shot(OUT / "view_碰撞形狀.png")
        p.p.get_by_label("碰撞形狀").click()
        p.p.wait_for_timeout(1200)
        back = p.shot()
        eye, slid, turned, step, up, zoom, home = p.walk("坐姿")
        arc = 2 * 0.01 * np.cos(np.arctan2(330, 560)) * np.sin(np.radians(abs(turned)) / 2)       # 繞眼前 10 mm 的點轉頭，眼睛該動多少
        fp = np.linalg.norm(eye - [0.05, -0.56, 0.33]) < 1e-3 and abs(slid - arc) < 1e-4 and turned < -3 and step > 0.2 and abs(up) < 1e-3 and zoom < -3 and home < 1e-3
        rise, sink, q = p.lift
        lift = 0.3 < rise[2] < 1.3 and -1.3 < sink[2] < -0.3 and max(np.abs([*rise[:2], *sink[:2], *q])) < 1e-3
        p.p.get_by_label("物理模式").click()                             # 桌上的書可以拖
        p.p.wait_for_timeout(1200)
        rest = p.shot()
        p.drag(300, 230, 60, -120)
        pull = p.shot(OUT / "view_拖書.png")
        p.drop()
        p.p.get_by_label("物理模式").click()
        p.p.wait_for_timeout(700)
        p.p.get_by_label("白天", exact=True).click()                     # 只關檯燈的話，窗外還是亮的
        p.p.wait_for_timeout(1800)
        night = p.shot(OUT / "view_關燈.png")
        p.click("無", 1800)
        bare = p.shot(OUT / "view_沒有情境.png")
        scene = px(two, rest) < 1500 and px(rest, pull) > 3000 and night[:, :850].mean() < 0.6 * two[:, :850].mean() and (bare[300:700, 20:60] == bare[300, 20]).all() and p.num("滑塊位置") == n
        return [("第一人稱", bool(fp), f"眼睛在設定的位置；拖曳時位置只動 {slid * 1000:.1f} mm（手算 {arc * 1000:.1f}）、頭轉 {turned:.0f}°；按 W 0.5 秒往前 {step:.2f} m、高度不變；滾輪放大 {-zoom:.0f}°；離開後回到原來的視角"),
                ("第一人稱升降", bool(lift), f"剛按過按鈕、按空白鍵 0.5 秒升高 {rise[2]:.2f} m，Shift 降低 {-sink[2]:.2f} m，水平不動；Q 沒有作用"),
                ("使用情境", bool(scene), f"道具平常不動（{px(two, rest)} 像素），拖得動（{px(rest, pull)}）；關燈變暗；換情境時姿勢不變（滑塊 {p.num('滑塊位置')}）；選「無」回到單色背景"),
                ("碰撞形狀", px(two, ghost) > 2000 and px(two, back) < 50, f"打開時 CAD 變半透明（{px(two, ghost)} 像素不同），關掉後回到原樣（差 {px(two, back)}）"),
                ("操作介面", bound(8097) == ["127.0.0.1:8097"] and abs(n - x_of(120)) < 0.01 and d > 2000, f"拉到 120°：滑塊位置 {n}（解析解 {x_of(120):.3f}），畫面有 {d} 像素改變")]


def popup():
    """第一次開網頁才出現的操作說明。"""
    with opened(EX / "calc.py", 8099, "calc", "滑塊位置", fresh=True) as p:
        box = p.p.get_by_role("dialog", name="操作說明")
        first, t = box.is_visible(), box.inner_text()
        p.shot(OUT / "calc_操作說明.png")
        p.click("開始使用")
        shut = not box.count()
        p.p.reload()
        p.p.get_by_text("滑塊位置").first.wait_for()
        p.p.wait_for_timeout(1000)
        again = box.count()
        p.click("外觀")
        p.click("操作說明")
        back = box.is_visible()
        p.p.keyboard.press("Escape")
        side = p.text()
        return [("操作說明", first and "Space" in t and "物理模式" not in t and shut and not again and back and not box.count() and "WASD" not in side, "第一次開網頁時彈出；關掉後重新整理不再出現；從「外觀」可以再打開；右側面板沒有操作提示")]


def calc():
    with opened(EX / "calc.py", 8098, "calc", "滑塊位置") as p:
        p.drive("曲柄角度（°）", 120)
        p.shot(OUT / "calc_正式模型.png")
        n = p.num("滑塊位置")
        spin = [p.wheel("轉速（rpm）", 3), p.wheel("轉速（rpm）", -1), p.wheel("轉速（rpm）", 90, fine=False)]
        p.wheel("轉速（rpm）", -3)                                      # 離開上限，方向鍵才有得加
        keys = p.keys("轉速（rpm）")
        tips = p.tips("連桿長（mm）")
        e = p.ends("連桿長（mm）")
        p.drive("連桿長（mm）", 120)
        t = p.text()
        p.shot(OUT / "calc_改尺寸.png")
        return [("計算頁", bound(8098) == ["127.0.0.1:8098"] and abs(n - x_of(120)) <= 0.051 and "連桿長改成 120（模型是 90）：連桿" in t and e == (45, 150), f"120° 時滑塊位置 {n}；改連桿長後，連桿改畫簡化外形並說明"),
                ("滾輪調滑桿", spin[1] < spin[0] and spin[0] > 60 and spin[2] == p.ends("轉速（rpm）")[1], f"轉速 60 往上 3 格 {spin[0]:g}、往下 1 格 {spin[1]:g}、一直往上停在 {spin[2]:g}"),
                ("方向鍵只調滑桿", keys[0] > 0 and keys[1] == 0 and keys[2] == 0 and keys[3] > 2000, f"選了滑桿：數值 +{keys[0]:g}，3D 畫面改變 {keys[1]} 像素；點過 3D 畫面：數值不變，視角轉動（{keys[3]} 像素）"),
                ("提示只在名稱上", not (tips[0] or tips[1] or tips[3]) and tips[2].startswith("預設 90"), f"停在滑桿、數字框上：{[t for t in (tips[0], tips[1], tips[3]) if t] or '沒有提示'}；停在名稱上：「{tips[2]}」")]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:                    # 先跑計算，再開瀏覽器，各自不搶顯示晶片
        rows = [r for f in [ex.submit(g) for g in (clearance, limits, animate, positions, update)] for r in f.result()] + physics()
        rows += [r for f in [ex.submit(g) for g in (view, calc, popup)] for r in f.result()]
    for n, good, d in rows:
        print(f"[{'通過' if good else '不通過'}] {n}：{d}")
    ok = all(r[1] for r in rows)
    print("範例驗收：" + ("全部通過" if ok else "有不通過的項目"))
    sys.exit(not ok)
