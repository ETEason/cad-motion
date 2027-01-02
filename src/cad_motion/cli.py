"""指令：cad-motion check｜solve｜view｜limits｜clearance｜animate｜update 設定檔；cad-motion calc 計算檔.py"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .calc import CalcError
from .config import ConfigError, load
from .solver import Mechanism, SolveError


def outdir(cfg) -> Path:
    d = cfg._dir / "out"
    d.mkdir(exist_ok=True)
    return d


def target(cfg, out, name: str) -> Path:
    """--out 可以是檔名，也可以是資料夾（裡面用預設的檔名）。"""
    if not out:
        return outdir(cfg) / name
    p = Path(out)
    if p.is_dir() or out.endswith(("/", "\\")) or not p.suffix:
        p = p / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def clearance(cfg, a) -> int:
    from .interference import report, run, summary
    motion = a.motion or next(iter(cfg.motions), "")
    res = run(cfg, motion, [a.setup] if a.setup else None, a.device, lambda s: print(s, file=sys.stderr, flush=True))
    out = target(cfg, a.out, f"clearance_{motion}.md").with_suffix(".md")
    out.write_text(report(res, cfg), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(summary(res), ensure_ascii=False, indent=1), encoding="utf-8")
    print(report(res, cfg))
    print("報告：", out)
    return 2 if any(r.hits for r in res) else 0


def check_parts(cfg):
    """CAD 來源對不對得上、每個活動零件多重、碰撞凸塊做不做得成。錯誤會指出零件和欄位。"""
    from .geometry import load_pieces
    from .physics import Physics

    pieces, kg = load_pieces(cfg), {}
    for s in cfg.setups or [None]:
        kg |= {n: (i.kg, i.com) for n, i in Physics(Mechanism(cfg, s), pieces).inertia.items()}
    print("重量和重心（mm）：\n  " + "\n  ".join(f"{n}：{m:.4f} kg，重心 {c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}" for n, (m, c) in kg.items()))
    if any(s.step for p in cfg.parts.values() for s in p.source):
        from .solids import unused_labels
        if left := unused_labels(cfg):
            print(f"STEP 裡有 {len(left)} 個零件沒用到（是故意的就不用管）：" + "、".join(left[:10]) + ("…" if len(left) > 10 else ""))


def check_pivots(cfg) -> bool:
    """at、axis 和 CAD 的孔有沒有對上。回傳有沒有對不上的。"""
    from .solids import load_bodies
    from .update import compare_pivots, pivots

    if not (now := pivots(cfg, load_bodies(cfg)) if any(p.source for p in cfg.parts.values()) else {}):
        return False
    moved, unknown, good = compare_pivots(now, None)
    print(f"轉軸：{good} 個和 CAD 的孔同軸" + (f"；找不到同軸的圓柱面，要自己核對：{'、'.join(unknown)}" if unknown else ""))
    if moved:
        print("轉軸：✗ 和 CAD 的孔對不上\n  " + "\n  ".join(moved))
    return bool(moved)


def limits(cfg, a) -> int:
    """用 CAD 找每個驅動會碰到東西的位置，核對設定的極限。"""
    from .limits import report, search
    from .solids import load_bodies

    at = {}
    for x in a.at or []:
        k, _, v = x.partition("=")
        try:
            at[k] = float(v)
        except ValueError:
            raise ConfigError("--at 要寫成 驅動=數字，例如 --at fold=45") from None
        if k not in cfg.drives:
            raise ConfigError(f"--at：沒有驅動「{k}」；有的是 {', '.join(cfg.drives)}")
    bodies, bad = load_bodies(cfg), 0
    for s in [a.setup] if a.setup else cfg.setups or [None]:
        f = search(cfg, s, at, bodies, log=lambda t: print(t, file=sys.stderr, flush=True))
        text, wrong = report(cfg, f)
        print(text, flush=True)
        bad += wrong
    return 2 if bad else 0


def calc(a) -> int:
    from .calc import load_calc, table
    c = load_calc(a.config)
    v = c.read(Path(a.params).read_text(encoding="utf-8"), a.params) if a.params else c.defaults
    if a.set:
        pairs = dict(x.split("=", 1) if "=" in x else (x, None) for x in a.set)
        try:
            pairs = {k: float(x) for k, x in pairs.items()}
        except (TypeError, ValueError):
            raise ConfigError("--set 要寫成 名稱=數字，例如 --set angle=37") from None
        v = c.read(json.dumps({**v, **pairs}), "--set")
    if a.export:
        print("已匯出", c.save(v, Path(a.export)))
    if a.print:
        print(table(c, v))
        return 2 if c.problems(c.run(v)) else 0
    if not a.export:
        from .calc_page import open_page
        open_page(c, a.port, v)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cad-motion", description="機構模擬與計算工具")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("check", "檢查設定檔和 CAD 來源，列出重量和假設值"), ("solve", "印出一串姿勢的量測值"), ("view", "在瀏覽器開啟"),
                       ("limits", "用 CAD 找出每個驅動會碰到東西的位置，核對設定的極限"), ("clearance", "全程干涉檢查（要有 [motions] 和 source）"), ("animate", "把動作輸出成 GLB 動畫，用 text-to-cad 的 Viewer 播放"),
                       ("update", "模型改了之後重跑一次：比對轉軸，再重做極限、干涉、動畫")):
        p = sub.add_parser(name, help=text)
        p.add_argument("config")
        if name != "check":
            p.add_argument("--setup", help="組態名稱；預設" + ("第一個" if name in ("solve", "view") else "全部"))
        if name == "solve":
            p.add_argument("--drive", help="驅動名稱；預設第一個")
            p.add_argument("--steps", type=int, default=10)
        if name == "view":
            p.add_argument("--port", type=int, default=8090)
        if name == "limits":
            p.add_argument("--at", nargs="+", metavar="驅動=數字", help="其他驅動先放在哪裡；預設是起始姿勢")
        if name == "update":
            p.add_argument("--out", help="輸出的資料夾；預設在設定檔旁的 out/。同一個資料夾有兩份設定檔時，要各用一個")
        if name in ("clearance", "animate"):
            p.add_argument("--motion", help="動作名稱；預設第一個")
            p.add_argument("--out", help="輸出的檔名，或資料夾（裡面用預設檔名）；預設在設定檔旁的 out/" + ("。副檔名 .step 是給 text-to-cad 0.7 的舊 Viewer" if name == "animate" else ""))
        if name == "update":
            p.add_argument("--motion", nargs="+", help="只做這幾段動作；預設全部")
            p.add_argument("--watch", action="store_true", help="一直開著，模型或設定檔一存檔就重做")
            p.add_argument("--force", action="store_true", help="沒有變動也重做")
        if name in ("clearance", "update"):
            p.add_argument("--device", default="auto", help="auto（有 NVIDIA GPU 就用）、cpu、cuda:0")
    p = sub.add_parser("calc", help="滑桿計算頁：一個 Python 檔定義輸入、公式、圖表")
    p.add_argument("config", metavar="計算檔.py")
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--params", help="先載入匯出的參數 JSON")
    p.add_argument("--set", nargs="+", metavar="名稱=數字", help="改幾個輸入值")
    p.add_argument("--print", action="store_true", help="只印出數值，不開網頁；有項目超出範圍時結束碼是 2")
    p.add_argument("--export", metavar="檔案.json", help="把參數匯出成 JSON，不開網頁")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "calc":
            return calc(a)
        if a.cmd == "update":
            from .update import update, watch
            kw = {"motions": a.motion, "setup": a.setup, "device": a.device, "force": a.force, "out": a.out, "log": lambda s: print(s, flush=True)}
            return watch(a.config, **kw) if a.watch else update(a.config, **kw)
        cfg = load(a.config)
        if a.cmd == "check":
            for s in cfg.setups or [None]:
                m = Mechanism(cfg, s)
                r = "、".join(f"{k} {lo:g}～{hi:g}" for k in m.drives for lo, hi in [m.drive_range(k)])
                print(f"組態 {s or '（預設）'}：可以求解；驅動 {r}；死點餘裕 {m.pose.margin:.2g}")
                if s in (None, next(iter(cfg.setups), None)):
                    print("物理極限（用 cad-motion limits 核對）：\n  " + "\n  ".join(m.limit_table()))
            check_parts(cfg)
            bad = check_pivots(cfg)
            print("假設值：\n  " + ("\n  ".join(cfg.assumptions()) or "沒有"))
            return 2 if bad else 0
        elif a.cmd == "solve":
            m = Mechanism(cfg, a.setup)
            k = a.drive or next(iter(m.drives))
            lo, hi = m.drive_range(k)
            print("\t".join([k, *(x.label or n for n, x in cfg.measures.items()), "封閉誤差mm", "死點餘裕"]))
            for i in range(a.steps + 1):
                p = m.goto(**{k: lo + (hi - lo) * i / a.steps})
                print("\t".join([f"{m.drive_values()[k]:.2f}", *(f"{v:.3f}" for v in m.measures().values()), f"{p.closure:.1e}", f"{p.margin:.3f}"]))
        elif a.cmd == "limits":
            return limits(cfg, a)
        elif a.cmd == "clearance":
            return clearance(cfg, a)
        elif a.cmd == "animate":
            from .animate import export
            motion = a.motion or next(iter(cfg.motions), "")
            print("已輸出", export(cfg, motion, a.setup, target(cfg, a.out, f"{motion}.glb")))
        else:
            from .viewer import view
            view(cfg, a.port, a.setup)
    except KeyboardInterrupt:
        return 0
    except (ConfigError, SolveError, CalcError, FileNotFoundError, ImportError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
