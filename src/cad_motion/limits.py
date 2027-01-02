"""用 CAD 實體找出每個驅動真正會碰到東西的位置，並核對設定檔寫的極限。

1. 每個驅動單獨往兩邊走，直到零件相碰或機構走不下去，和設定的極限比較。
2. 設定允許的整個範圍取格點，每個姿勢都不能有零件相碰；有的話代表極限寫得太寬，或少了 interlocks。
3. 列出從動關節實際走過的範圍，寫 range 時可以照抄。
姿勢用精確求解器；相碰用 CAD 實體的封閉網格（偏差 0.05 mm）算重疊體積。這裡是找極限用的，整段動作要證明不相碰請用 clearance。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .config import Config, ConfigError
from .solids import load_bodies, manifold, tessellate
from .solver import Mechanism, SolveError

STEP = {"revolute": 2.0, "slider": 2.0}       # 往外走的間隔（度、mm）；找到相碰後對分到 1/256
GRID = 600                                    # 每個組態最多取幾個格點
TESS = 0.05, 0.5                              # 網格最大偏差（mm）、角度（rad）
GRAZE = 0.02                                  # 重疊超過這麼多 mm³ 就算「開始接觸」；再小就分不出是不是網格誤差
CORNER = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])


class Contacts:
    """某個姿勢有哪些零件重疊。"""

    def __init__(self, cfg: Config, setup: str | None, bodies=None):
        omit = cfg.setups[setup].omit if setup in cfg.setups else ()
        B = [b for b in (load_bodies(cfg) if bodies is None else bodies) if b.part not in omit]
        if not B:
            raise ConfigError("沒有任何零件寫 source，無法用 CAD 找極限")
        for b in B:
            if not hasattr(b, "shell"):
                b.shell = manifold(*tessellate(b.solid, *TESS))
        self.open = [b.name for b in B if b.shell is None]
        self.B = B = [b for b in B if b.shell is not None]
        self.mech = m = Mechanism(cfg, setup, limits=False)
        group = {n: n for n in cfg.parts}              # 固定關節、鎖定關節連著的零件不會相對移動
        for n in cfg.parts:
            if cfg.parts[n].fixed:
                group[n] = ""
        for n in m.order:
            j = cfg.joints[n]
            if n not in m._ax or n in m.locks:
                group[j.child] = group[j.parent]
        g = np.array([group[b.part] for b in B])
        self.i, self.j = np.nonzero(np.triu(g[:, None] != g[None], 1))
        lo, hi = np.array([b.lo for b in B]), np.array([b.hi for b in B])
        self.lo, self.hi = lo, hi
        self.box = np.where(CORNER[None], hi[:, None], lo[:, None])                    # (N, 8, 3)
        allow = {frozenset((e.a, e.b)): e.max_volume for e in cfg.clearance.expected}
        self.max = np.array([allow.get(frozenset((B[a].name, B[b].name)), 0.0) for a, b in zip(self.i, self.j)]) + cfg.clearance.volume

    def __call__(self, pose, least=None) -> dict[tuple[str, str], float]:
        """{(零件, 零件): 重疊體積}。least：重疊超過多少才算；省略＝設定檔的 volume 加上允許的重疊。"""
        R, t = (np.array([pose.parts[b.part][k] for b in self.B]) for k in (0, 1))
        P = np.einsum("nij,ncj->nci", R, self.box) + t[:, None]
        lo, hi = P.min(1), P.max(1)
        k = ((lo[self.i] < hi[self.j]) & (lo[self.j] < hi[self.i])).all(1).nonzero()[0]

        def inside(i, j):
            """j 的包圍盒放到 i 自己的座標裡，還有沒有重疊（比世界座標的盒子緊）。"""
            Q = np.einsum("kba,kcb->kca", R[i], P[j] - t[i][:, None])
            return ((Q.min(1) < self.hi[i]) & (self.lo[i] < Q.max(1))).all(1)
        k = k[inside(self.i[k], self.j[k])]
        k = k[inside(self.j[k], self.i[k])]
        out = {}
        for n in k:
            a, b = self.i[n], self.j[n]
            X = np.column_stack([R[a].T @ R[b], R[a].T @ (t[b] - t[a])])
            v = (self.B[a].shell ^ self.B[b].shell.transform(X)).volume()
            if v > (self.max[n] if least is None else least):
                out[self.B[a].name, self.B[b].name] = v
        return out


@dataclass
class Way:
    """一個驅動往一邊走的結果。"""

    drive: str
    side: int                                  # -1 往下、1 往上
    at: float                                  # 停在哪裡
    why: str
    declared: float
    graze: tuple[float, str] | None = None     # 剛開始接觸的位置和零件；比 at 早一點（重疊要累積到 volume 才算碰到）


@dataclass
class Found:
    setup: str
    base: dict                                 # 起始姿勢的驅動值
    already: dict                              # 起始姿勢就重疊的
    ways: list[Way] = field(default_factory=list)
    bad: list = field(default_factory=list)    # 允許範圍內卻相碰的姿勢：(驅動值, 相碰的零件)
    n_grid: int = 0
    travel: dict = field(default_factory=dict) # 從動關節走過的範圍
    open: list = field(default_factory=list)
    guarded: dict = field(default_factory=dict)      # 碰到的位置已經被 interlocks 擋住：{(驅動, 方向): True}


def names(hit, n=2):
    top = sorted(hit, key=hit.get, reverse=True)
    return "、".join(f"{a} × {b}" for a, b in top[:n]) + (f" 等 {len(top)} 組" if len(top) > n else "")


def walk(con: Contacts, drive: str, side: int, base: dict, already, reach: float):
    """從 base 往一邊走到相碰。回傳 (停在哪, 原因)。already：起點就重疊的，分開之後再碰到才算。"""
    m = con.mech
    kind = m.cfg.joints[m.drives[drive]].type
    v, h = base[drive], STEP[kind]
    end = v + side * reach
    old = set(already)

    def fresh(p, forget=False):
        hit = con(p)
        if forget:
            old.intersection_update(hit)
        return {k: x for k, x in hit.items() if k not in old}
    while (end - v) * side > 1e-9:
        keep, to = m.pose, v + side * min(h, abs(end - v))
        try:
            hit = fresh(m.goto(**{drive: to}), True)
            why = names(hit)
        except SolveError:
            hit, why = True, "機構走不下去（死點）"
        if not hit:
            v = to
            continue
        lo, hi = v, to
        for _ in range(8):
            mid = (lo + hi) / 2
            m.pose = keep
            try:
                hit = fresh(m.goto(**{drive: mid}))
            except SolveError:
                hit = {("機構走不下去", "死點"): 1.0}
            lo, hi, why = (lo, mid, names(hit)) if hit else (mid, hi, why)
        m.pose = keep
        return lo, why
    return end, ""


def graze(con: Contacts, drive: str, side: int, base: dict, at: float) -> tuple[float, str] | None:
    """從停下的位置往回找第一個開始接觸的位置和零件；可能和擋住它的不是同一組。起點就貼著的（壓入、軸孔）分不出來，不算。"""
    m = con.mech
    touch = lambda v: {k: x for k, x in con(m.goto(**{drive: v}), GRAZE).items() if k not in old}
    try:
        old = {}
        old = touch(base[drive])
        if not (who := touch(at)):
            return None
        h, v = STEP[m.cfg.joints[m.drives[drive]].type] / 4, at
        while hit := touch(v):
            who = hit
            if (v - base[drive]) * side <= h:
                v = base[drive]
                break
            v -= side * h
        lo, hi = v, v + side * min(h, abs(at - v))
        for _ in range(8):
            mid = (lo + hi) / 2
            if hit := touch(mid):
                hi, who = mid, hit
            else:
                lo = mid
        return lo, names(who)
    except SolveError:
        return None


def search(cfg: Config, setup: str | None, at: dict | None = None, bodies=None, grid=GRID, log=lambda s: None) -> Found:
    con = Contacts(cfg, setup, bodies)
    m = con.mech
    for s in m.plan(**(at or {})):
        m.goto(**s)
    start, base = m.pose, m.drive_values()
    out = Found(m.setup_name, base, con(start), open=con.open)
    size = float(np.linalg.norm(con.hi.max(0) - con.lo.min(0)))      # 滑軌最多找這麼遠：整組零件的大小
    for k, j in m.drives.items():
        lo, hi = m.drive_range(k)
        if lo == hi:
            continue
        turn = cfg.joints[j].type == "revolute"
        for side, end in ((-1, lo), (1, hi)):
            m.pose = start
            reach, far = 360.0 if turn else size, abs(end - base[k])
            if reach < far < np.inf:                         # 減速機構的輸入端會轉好幾圈：至少找到設定的範圍外面
                reach = far * 1.05 + 10
            v, why = walk(con, k, side, base, out.already, reach)
            m.pose = start
            out.ways.append(Way(k, side, v, why, end, graze(con, k, side, base, v) if why else None))
            q = {**start.joints, j: v + 0.1 * side}      # 只差這個驅動；interlocks 只看驅動和跟著走的關節
            out.guarded[k, side] = bool(why) and any(r.joint == j or r.by == j for r in m._rules) and bool(m.broken(q))
        log(f"{m.setup_name} {k} 完成")
    # 允許範圍的格點
    K = [k for k in m.drives if m.drive_range(k)[0] < m.drive_range(k)[1]]
    n = max(2, int(grid ** (1 / max(1, len(K))))) if K else 1
    axes = [np.linspace(*m.drive_range(k), n) for k in K]
    m.pose = m.home
    for i, p in enumerate(product(*axes)):
        if i and p[-1] == axes[-1][0]:                 # 換下一條線：從附近的姿勢接著走
            m.pose = line
        try:
            pose = m.goto(**dict(zip(K, map(float, p))))
        except SolveError as e:
            out.bad.append((dict(zip(K, p)), str(e)))
            continue
        if K and p[-1] == axes[-1][0]:
            line = pose
        if m.broken(pose.joints):
            continue
        out.n_grid += 1
        for q in m._free:
            a, b = out.travel.get(q, (np.inf, -np.inf))
            out.travel[q] = min(a, pose.joints[q]), max(b, pose.joints[q])
        if hit := con(pose):
            out.bad.append((dict(zip(K, p)), names(hit)))
    return out


def report(cfg: Config, f: Found) -> tuple[str, int]:
    """(文字, 有幾項不對)。"""
    bad, out = 0, [f"== 組態 {f.setup or '（預設）'}　起點 " + "、".join(f"{k} {v:g}" for k, v in f.base.items())]
    if f.already:
        out.append(f"  注意：起點就重疊的（分開後再碰到才算）：{names(f.already, 5)}")
    if f.open:
        out.append("  注意：做不成封閉網格、沒有檢查的零件：" + "、".join(f.open))
    for w in f.ways:
        u = "°" if cfg.joints[cfg.drives[w.drive].joint].type == "revolute" else " mm"
        over = (w.declared - w.at) * w.side
        if not w.why:
            say = f"走到 {w.at:g}{u} 都沒碰到東西；設定 {w.declared:g}"
        elif cfg.joints[cfg.drives[w.drive].joint].continuous:
            say, bad = f"{w.at:.2f}{u} 碰到 {w.why}，卻寫了 continuous", bad + 1
        elif over > 0.1:
            say = f"{w.at:.2f}{u} 就碰到 {w.why}；設定 {w.declared:g} 多了 {over:.2f}" + ("，由 interlocks 擋住" if (ok := f.guarded.get((w.drive, w.side))) else "　✗")
            bad += not ok
        else:
            say = f"{w.at:.2f}{u} 碰到 {w.why}；設定 {w.declared:g}" + (f"（早 {-over:.2f} 停）" if over < -0.1 else "")
        if w.graze and abs(w.at - w.graze[0]) > 0.02:
            first, who = w.graze
            say += f"；{first:.2f}{u} 就開始接觸" + (f"（{who}）" if set(who.split("、")) != set(w.why.split("、")) else "")
            if (w.declared - first) * w.side > 0.1 and not f.guarded.get((w.drive, w.side)):
                say += f"，設定多了 {(w.declared - first) * w.side:.2f}，不是故意壓緊就改成這個數字"
        out.append(f"  {cfg.drives[w.drive].label or w.drive} {'往上' if w.side > 0 else '往下'}：{say}")
    out.append(f"  允許的範圍裡取 {f.n_grid} 個姿勢：" + ("都沒有零件相碰" if not f.bad else f"✗ {len(f.bad)} 個有問題"))
    out += ["    " + "、".join(f"{k} {v:.2f}" for k, v in d.items()) + f"：{t}" for d, t in f.bad[:12]]
    for n, (a, b) in f.travel.items():
        r = cfg.joints[n].range
        out.append(f"  從動 {n}：走過 {a:.3f}～{b:.3f}" + (f"；設定 {r[0]:g}～{r[1]:g}" if r else "；沒有極限（continuous）"))
    return "\n".join(out), bad + len(f.bad)
