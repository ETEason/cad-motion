"""模型改了之後重跑一次：比對零件和轉軸，再重做極限、干涉、動畫。

轉軸：在 CAD 裡找和關節同軸的圓柱面。上次有、這次不見了，代表孔移走了，設定檔的 at 也要跟著改，
這時停下來，不重做任何東西（用錯的轉軸做出來的動畫和干涉結果都不能信）。
上次的狀態記在輸出資料夾（預設是設定檔旁的 out/）的 update.json；模型和設定都沒變就不重做。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .config import Config, ConfigError, load
from .interference import free_mb
from .solids import MeshSolid, load_bodies, unused_labels, where

ON_AXIS = 0.02           # 圓柱面和關節軸線差多少以內算同軸（mm）
NEARBY = 60.0            # 孔移走時，在這個距離內找新位置（mm）
LESS = 0.05              # 間隙比上次小這麼多才提（mm）
FORMAT = 1
ROOM_MB = 10000          # 剩這麼多記憶體，才讓干涉和極限同時跑


# ---- 轉軸 ----
def cylinders(solid) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """[(半徑, 方向, 軸線上一點)]。STL 沒有曲面，回傳空的。"""
    if isinstance(solid, MeshSolid):
        return []
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder

    out = []
    for f in solid.faces():
        s = BRepAdaptor_Surface(f.wrapped)
        if s.GetType() == GeomAbs_Cylinder:
            c = s.Cylinder()
            d, p = c.Axis().Direction(), c.Axis().Location()
            out.append((c.Radius(), np.array([d.X(), d.Y(), d.Z()]), np.array([p.X(), p.Y(), p.Z()])))
    return out


def _same(r, q):
    """同一個孔改了大小（4.2 → 4.4）也算同一個。"""
    return abs(r - q) <= max(0.5, 0.15 * r)


def pivots(cfg: Config, bodies) -> dict[str, dict]:
    """每個轉動的接點：兩邊零件上，平行於軸線的圓柱面 [半徑, 離軸線的位移 x, y, z]。"""
    cyl: dict[str, list] = {}
    for b in bodies:
        cyl.setdefault(b.part, []).extend(cylinders(b.solid))
    todo = {n: (j.parent, j.child, j.at, j.axis) for n, j in cfg.joints.items() if j.type == "revolute"}
    todo |= {f"loops「{l.name}」": (l.a, l.b, l.at, l.axis) for l in cfg.loops if l.axis and any(l.axis)}
    out = {}
    for n, (a, b, at, axis) in todo.items():
        at, u = np.array(at, float), np.array(axis, float) / np.linalg.norm(axis)
        sides = {}
        for p in (a, b):
            rows = set()
            for r, d, q in cyl.get(p, []):
                if np.linalg.norm(np.cross(d, u)) < 1e-3:
                    v = (q - at) - (q - at) @ u * u
                    if np.linalg.norm(v) <= NEARBY:
                        rows.add((round(r, 3), *(round(float(x), 3) + 0.0 for x in v)))
            sides[p] = sorted(rows)
        out[n] = {"at": list(map(float, at)), "sides": sides}
    return out


def _on(rows):
    return [r for r, *v in rows if np.linalg.norm(v) <= ON_AXIS]


def compare_pivots(now: dict, old: dict | None) -> tuple[list[str], list[str], int]:
    """(移走的轉軸, 沒辦法核對的, 核對過幾個)。old＝上次的 pivots()；第一次是 None。"""
    moved, unknown, good = [], [], 0
    for n, p in now.items():
        was = (old or {}).get(n, {}).get("sides", {})
        lost, seen = {}, 0
        for part, rows in p["sides"].items():
            on = _on(rows)
            seen += bool(on)
            before = was.get(part, [])
            gone = [r for r in _on(before) if not any(_same(r, q) for q in on)]
            fresh = [x for x in rows if np.linalg.norm(x[1:]) > ON_AXIS and
                     not any(np.allclose(x, y, atol=2e-3) for y in before)]
            to = [x for x in fresh if any(_same(r, x[0]) for r in gone)]
            if gone and (to or not on):
                lost[part] = to
        if not lost and not seen:              # 沒有上次的紀錄也看得出來：兩邊的孔對在一起，卻不在設定的軸線上
            A, B = p["sides"].values() if len(p["sides"]) == 2 else ([], [])
            both = [x for x in A if np.linalg.norm(x[1:]) <= 5 and any(np.allclose(x[1:], y[1:], atol=ON_AXIS) for y in B)]
            if both:
                lost = {k: both for k in p["sides"]}
        if lost:
            say = []
            for part, to in lost.items():
                if to:
                    x = min(to, key=lambda x: np.linalg.norm(x[1:]))
                    say.append((part, tuple(round(a + b, 3) + 0.0 for a, b in zip(p["at"], x[1:])), float(np.linalg.norm(x[1:]))))
                else:
                    say.append((part, None, 0.0))
            spots = {s[1] for s in say}
            if len(say) == 2 and len(spots) == 1 and None not in spots:
                moved.append(f"{n}：移了 {say[0][2]:.3f} mm，at 要改成 [{', '.join(f'{v:g}' for v in say[0][1])}]")
            else:
                rest = [q for q in p["sides"] if q not in lost]
                moved.append(f"{n}：" + "；".join(f"「{q}」的孔" + (f"移了 {d:.3f} mm，到 [{', '.join(f'{v:g}' for v in s)}]" if s else "不見了") for q, s, d in say)
                             + (f"；「{rest[0]}」沒有跟著動，兩邊的孔可能對不上" if rest and any(s[1] for s in say) else ""))
        elif seen:
            good += 1
        else:
            unknown.append(n)
    return moved, unknown, good


# ---- 零件 ----
def shapes(bodies) -> dict[str, dict]:
    """每個實體的外形摘要：體積、表面積、重心、包圍盒、面數。"""
    out = {}
    for b in bodies:
        if isinstance(b.solid, MeshSolid):
            T = b.solid.v[b.solid.f]
            x = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            v = (T[:, 0] * x).sum(1) / 6
            num = [v.sum(), np.linalg.norm(x, axis=1).sum() / 2, *((T.sum(1) / 4 * v[:, None]).sum(0) / v.sum())]
            faces = len(T)
        else:
            from cadgen import build123d as bd
            faces, c = len(b.solid.faces()), b.solid.center(bd.CenterOf.MASS)
            num = [b.solid.volume, b.solid.area, *c]
        out[b.name] = {"part": b.part, "faces": faces, "num": [float(x) for x in (*num, *b.lo, *b.hi)]}
    return out


def compare_shapes(now: dict, old: dict) -> dict[str, list[str]]:
    close = lambda a, b, k: a["faces"] == b["faces"] and np.allclose(a["num"][:k], b["num"][:k], rtol=1e-6, atol=1e-3)
    both = [n for n in now if n in old]
    return {"新增": [n for n in now if n not in old], "拿掉": [n for n in old if n not in now],
            "改形": [n for n in both if not close(now[n], old[n], 2)],                      # 體積、表面積、面數
            "移位": [n for n in both if close(now[n], old[n], 2) and not close(now[n], old[n], None)],
            "換零件": [f"{n}（{old[n]['part']} → {now[n]['part']}）" for n in both if now[n]["part"] != old[n]["part"]]}


# ---- 干涉結果 ----
def gaps(path: Path) -> dict:
    """上次的最小間隙和干涉：{(動作, 組態): {(零件, 零件): 間隙；干涉是 -1}}。"""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        return {(r["motion"], r["setup"]): {tuple(sorted((g["a"], g["b"]))): g["gap_mm"] for g in r["gaps"]} |
                {tuple(sorted((g["a"], g["b"]))): -1.0 for g in r["interferences"]} for r in rows}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def compare_gaps(now: dict, old: dict, near: float) -> list[str]:
    out = []
    for key, pairs in now.items():
        where_ = "／".join(x for x in key if x)
        for p, g in sorted(pairs.items(), key=lambda x: x[1]):
            if g < 0:
                out.append(f"✗ {where_}：{p[0]} × {p[1]} 撞到了" + ("（上次就有）" if old.get(key, {}).get(p, 0) < 0 else ""))
            elif key in old:
                b = old[key].get(p)
                if b is None and g < near or b is not None and 0 <= b and g < b - LESS:
                    out.append(f"{where_}：{p[0]} × {p[1]} 間隙 " + (f"{b:.2f}" if b is not None else f"{near:g} 以上") + f" → {g:.2f} mm")
    return out


# ---- 主流程 ----
def _signature(path: Path):
    """設定檔和它用到的模型檔的修改時間。設定檔寫錯時只看設定檔。"""
    files = {path.resolve()}
    try:
        cfg = load(path)
        files |= {where(cfg, s) for p in cfg.parts.values() for s in p.source}
    except (ConfigError, OSError):
        pass
    return tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) if f.exists() else (str(f), 0, 0) for f in sorted(files))


def _run(*args):
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "cad_motion.cli", *map(str, args)], capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout, r.stderr, time.time() - t


def update(path, motions=None, setup=None, device="auto", force=False, log=print, out=None) -> int:
    """結束碼：0 都沒問題；1 設定或檔案有錯；2 有干涉、極限太寬或有零件沒歸類；3 轉軸移走了，沒有重做。"""
    path = Path(path)
    cfg = load(path)
    motions = motions or list(cfg.motions)
    if not motions:
        raise ConfigError("沒有寫 [motions]，不知道要檢查哪一段動作")
    if bad := [m for m in motions if m not in cfg.motions]:
        raise ConfigError(f"沒有動作「{bad[0]}」；有的是 {', '.join(cfg.motions)}")
    if setup and setup not in cfg.setups:
        raise ConfigError(f"沒有組態「{setup}」；有的是 {', '.join(cfg.setups) or '（沒有寫 [setups]）'}")
    out = Path(out) if out else cfg._dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    store = out / "update.json"
    try:
        old = json.loads(store.read_text(encoding="utf-8"))
        old = old if old.get("format") == FORMAT else {}
    except (OSError, ValueError):
        old = {}
    bodies = load_bodies(cfg)
    if not bodies:
        raise ConfigError("沒有任何零件寫 source，沒有模型可以比對")
    now, pv, left = shapes(bodies), pivots(cfg, bodies), unused_labels(cfg)
    L, issues = [], []
    say = lambda s: (L.append(s), log(s))

    diff = compare_shapes(now, old["shapes"]) if old else {}
    files = [out / f"{a}{m}{b}" for m in motions for a, b in (("clearance_", ".md"), ("", ".glb"))]
    look = ("scene", "eyes", "scenarios", "view")          # 只影響畫面的：改了不用重做
    data = {k: v for k, v in tomllib.loads(path.read_text(encoding="utf-8")).items() if k not in look}
    key = {"config": hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(), "motions": motions, "setup": setup,
           "tool": version("cad-motion")}                  # 工具升級後，舊版算的結果要重做
    if not force and old.get("key") == key and not any(diff.values()) and old["left"] == left and all(f.exists() for f in files):
        log("模型和設定都沒變，不用重做。上次的結果：\n" + old["text"])
        return old["code"]

    # 1. 零件
    if not old:
        say(f"第一次執行：記下 {len(now)} 個實體和 {len(pv)} 個轉軸，下次改模型時拿來比")
    elif any(diff.values()):
        say("零件：" + "；".join(f"{k} {len(v)} 個（{'、'.join(v[:6])}{'…' if len(v) > 6 else ''}）" for k, v in diff.items() if v))
    else:
        say("零件：外形都沒變")
    if new := [x for x in left if x not in old.get("left", left)]:
        issues.append(f"有 {len(new)} 個新零件沒歸到任何活動件，不會被檢查：{'、'.join(new[:6])}。請加進 parts.*.source.labels")

    # 2. 轉軸
    moved, unknown, good = compare_pivots(pv, old.get("pivots"))
    if moved:
        log("轉軸：✗ 和設定檔不同，先停下來，極限、干涉、動畫都沒有重做\n  " + "\n  ".join(moved))
        log("改好設定檔的 at（用到同一點的 measures、collision 也要一起改），再重跑一次")
        return 3
    say(f"轉軸：{good} 個和 CAD 的孔同軸" + (f"；{len(unknown)} 個在 CAD 裡找不到同軸的圓柱面，要自己核對：{'、'.join(unknown)}" if unknown else ""))
    if slides := [n for n, j in cfg.joints.items() if j.type == "slider"]:
        say(f"滑軌：{'、'.join(slides)} 的方向沒辦法自動核對" if len(slides) < 5 else f"滑軌：{len(slides)} 條的方向沒辦法自動核對")

    # 3. 干涉一條線，極限和動畫一條線，同時跑
    before = {k: v for m in motions for k, v in gaps(out / f"clearance_{m}.json").items()}
    one = ["--setup", setup] if setup else []
    used = [setup] if setup else list(dict.fromkeys(s for m in motions for s in cfg.motions[m].setups or list(cfg.setups) or [None]))
    log("重做中：極限、干涉、動畫…")
    mb = free_mb()                                         # 記憶體少就一件一件來
    with ThreadPoolExecutor(1) as heavy, ThreadPoolExecutor(1) as other:
        light = other if mb and mb > ROOM_MB else heavy
        anim = {m: light.submit(_run, "animate", path, "--motion", m, "--out", out / f"{m}.glb", *one) for m in motions}
        lim = {s: light.submit(_run, "limits", path, *(["--setup", s] if s else [])) for s in used}
        clr = {m: heavy.submit(_run, "clearance", path, "--motion", m, "--out", out / f"clearance_{m}.md", "--device", device, *one) for m in motions}
    failed = [f"{what}：{f.result()[2].strip()[-400:]}" for what, d in (("動畫", anim), ("極限", lim), ("干涉", clr)) for f in d.values() if f.result()[0] not in (0, 2)]
    if failed:
        log("✗ 沒有做完：\n  " + "\n  ".join(failed))
        return 1

    wide = [s for s, f in lim.items() if f.result()[0] == 2]
    say(f"極限：{len(lim)} 個組態" + ("都沒問題" if not wide else f"，✗ {len(wide)} 個寫得太寬"))
    for s in wide:
        issues.append(f"極限太寬（{s or '預設'}）：" + "；".join(x.strip() for x in lim[s].result()[1].splitlines() if "✗" in x) + f"。用 cad-motion limits 看細節")
    after = {k: v for m in motions for k, v in gaps(out / f"clearance_{m}.json").items()}
    hits = sum(g < 0 for d in after.values() for g in d.values())
    rows = compare_gaps(after, before, cfg.clearance.near)
    small = [g for d in after.values() for g in d.values() if g > 1e-6]
    touch = sum(0 <= g <= 1e-6 for d in after.values() for g in d.values())
    say("干涉：" + (f"✗ {hits} 組撞到" if hits else "沒有") + (f"；{touch} 組貼著接觸（間隙 0），看報告確認是不是本來就該貼著" if touch else "")
        + (f"；{'其他' if touch else ''}最小間隙 {min(small):.2f} mm" if small else ""))
    for r in rows[:12]:
        say("  " + r)
    if len(rows) > 12:
        say(f"  …還有 {len(rows) - 12} 項，見報告")
    say("報告：" + "、".join(str(out / f"clearance_{m}.md") for m in motions))
    say("動畫：" + "、".join(str(out / f"{m}.glb") for m in motions))
    if issues:
        say("要處理：\n  " + "\n  ".join(issues))
    code = 2 if hits or issues else 0
    store.write_text(json.dumps({"format": FORMAT, "key": key, "shapes": now, "pivots": pv, "left": left, "code": code, "text": "\n".join(L)},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    return code


def watch(path, every=2.0, log=print, **kw) -> None:
    """一直等模型或設定檔變動，存完檔就重做。"""
    path, done, last = Path(path), None, None
    end = {0: "✓ 完成", 1: "✗ 沒有做完", 2: "✗ 做完了，但有問題要處理", 3: "✗ 停下來，等設定檔改好"}
    while True:
        sig = _signature(path)
        if sig != done and sig == last:                    # 連續兩次一樣才開始：檔案已經寫完
            log(f"\n==== {time.strftime('%H:%M:%S')} ====")
            try:
                log(end[update(path, log=log, **kw)])
            except Exception as e:                         # 設定寫錯、檔案存到一半：說明原因，等下一次存檔
                log(f"✗ {e}")
            done = sig                                     # 做到一半又存檔的話，下一輪會再做一次
            log("等模型或設定檔變動…（Ctrl-C 結束）")
        last = sig
        time.sleep(every)
