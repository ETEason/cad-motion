"""全程干涉檢查。

姿勢：精確求解器。干涉體積、最小間隙：原始 CAD 實體。不用 MuJoCo 的凸包。
流程：包圍盒排除 → 網格掃描（sweep.py，有 GPU 就用）找出可疑姿勢並證明其餘區間安全 → CAD 實體細算。
只比對會相對移動的零件；同一個零件裡、或都固定的實體之間不會變，不在這裡檢查。
"""

from __future__ import annotations

import os
import pickle
import sys
import tempfile
import time
from bisect import bisect, insort
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations
from multiprocessing import get_context

import numpy as np

from .config import Config, ConfigError
from .solids import Body, MeshSolid, load_bodies, location, manifold, mesh, tessellate
from .solver import Mechanism

BASE_STEP = {"revolute": 1.0, "slider": 2.0}     # 起始取樣間隔（度、mm）
MIN_STEP = 1 / 64                                # 加密到起始間隔的幾分之一為止
TOUCH_STEP = 1 / 4                               # 已經接觸的地方：加密再多也證明不了，只加密到這裡
TESS = 0.02                                      # 網格和實體的最大偏差（mm）
TOUCH = 2 * TESS                                 # 網格間隙小於這個值就當成接觸，交給 CAD 實體
WORKERS = max(1, min(6, (os.cpu_count() or 2) // 2))
WORKER_MB, SPARE_MB = 1300, 3000                 # 每個子程序約用多少記憶體、留給主程式和系統的


def free_mb() -> int | None:
    """還能用的記憶體（MB）；查不到（不是 Linux）回傳 None。"""
    try:
        with open("/proc/meminfo") as f:
            return next(int(x.split()[1]) // 1024 for x in f if x.startswith("MemAvailable"))
    except (OSError, StopIteration, ValueError):
        return None


def workers() -> int:
    """開幾個子程序：記憶體不夠就少開，寧可慢，不要讓整台電腦卡住。"""
    mb = free_mb()
    return min(WORKERS, 3) if mb is None else max(1, min(WORKERS, (mb - SPARE_MB) // WORKER_MB))


def _queue():
    """大型檢查一次只跑一個（同一台電腦、同一個使用者）。回傳要一直開著的檔案；關掉或程式結束就放行。"""
    try:
        import fcntl
    except ImportError:                          # Windows 沒有 fcntl：不排隊
        return None
    f = open(os.path.join(tempfile.gettempdir(), f"cad-motion-{os.getuid()}.lock"), "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("另一個干涉檢查正在跑，等它做完再開始", file=sys.stderr, flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)
    return f


class Route:
    """一段動作在一個組態下的姿勢。s＝步驟編號＋該步驟內的比例。"""

    def __init__(self, cfg: Config, setup: str | None, steps: list[dict], limits: bool = True):
        self.mech = Mechanism(cfg, setup, limits)
        self.points, now = [], self.mech.drive_values()
        for st in steps:
            for k, v in st.items():
                now[k] = self.mech.drive_range(k)[v == "max"] if isinstance(v, str) else float(v)
            self.points.append(dict(now))
        kind = {k: cfg.joints[j].type for k, j in self.mech.drives.items()}
        self.scale = [max(abs(b[k] - a[k]) / BASE_STEP[kind[k]] for k in b) for a, b in zip(self.points, self.points[1:])]
        self._cache, self._pose, self._known = {}, {}, []
        self.names = self.mech.parts

    def drives(self, s: float) -> dict[str, float]:
        i = min(int(s), len(self.points) - 2)
        a, b, u = self.points[i], self.points[i + 1], s - i
        return {k: a[k] + (b[k] - a[k]) * u for k in a}

    def say(self, s: float) -> str:
        d = self.drives(s)
        return "、".join(f"{self.mech.cfg.drives[k].label or k} {v:.2f}" for k, v in d.items())

    def grid(self):
        """起始區間 (起, 迄, 還能對分幾次)。"""
        out = []
        for i, n in enumerate(self.scale):
            n = max(1, int(np.ceil(n - 1e-9)))
            out += [(i + j / n, i + (j + 1) / n) for j in range(n)]
        return np.array(out)

    def width(self, s0, s1):
        """區間換算成起始間隔的倍數。"""
        return (s1 - s0) * np.array([self.scale[min(int(s), len(self.scale) - 1)] for s in np.atleast_1d(s0)])

    def _keep(self, s, p):
        if s not in self._cache:
            insort(self._known, s)
        self._pose[s] = p
        self._cache[s] = (np.array([p.parts[n][0] for n in self.names]), np.array([p.parts[n][1] for n in self.names]))

    def poses(self, S):
        """(K, 零件, 3, 3)、(K, 零件, 3)。照順序走過每個轉折點，不抄近路。"""
        S = np.asarray(S, float)
        if not self._cache:
            self.mech.pose = self.mech.home
            self._keep(0.0, self.mech.goto(**self.points[0]))
        for s in sorted({float(s) for s in S} - self._cache.keys()):
            near = self._known[bisect(self._known, s) - 1]       # 從前面最近算過的姿勢接著走，路徑和從頭走一樣
            self.mech.pose = self._pose[near]
            for i in range(int(near) + 1, int(s) + 1):
                self._keep(float(i), self.mech.goto(**self.points[i]))
            if s not in self._cache:
                self._keep(s, self.mech.goto(**self.drives(s)))
        got = [self._cache[float(s)] for s in S]
        return np.array([g[0] for g in got]), np.array([g[1] for g in got])


@dataclass
class Pair:
    a: Body
    b: Body
    # 掃描結果（每列：起、迄、中點間隙、區間間隙下限、接觸處位移）
    rows: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))
    volumes: dict = field(default_factory=dict)      # s → 重疊體積（mm³）
    source: dict = field(default_factory=dict)       # s → 體積來源，見 _volume()
    gap: float | None = None                         # CAD 實體間隙（mm）
    gap_at: float | None = None
    hits: list = field(default_factory=list)         # (開始 s, 結束 s, 最大體積, 在 s)
    allowed: object = None

    @property
    def key(self):
        return self.a.name, self.b.name

    @property
    def touching(self):
        return self.rows[self.rows[:, 2] <= TOUCH]

    @property
    def unproven(self):
        r = self.rows
        return r[(r[:, 3] <= TOUCH) & (r[:, 2] > TOUCH)]

    @property
    def doubts(self):
        """體積不是「CAD 實體且核對相符」的姿勢：{來源: [s…]}。"""
        out = {}
        for s, k in sorted(self.source.items()):
            if k != "cad":
                out.setdefault(k, []).append(s)
        return out

    @property
    def between(self):
        """接觸區兩個取樣點之間，最多可能再多穿入多少（mm）。"""
        return float(self.touching[:, 4].max()) if len(self.touching) else 0.0


@dataclass
class Result:
    route: Route
    motion: str
    setup: str
    device: str
    pairs: list[Pair]              # 有細看過的（間隙 < near）
    n_pairs: int                   # 會相對移動的組合總數
    n_box: int                     # 全程只靠包圍盒就排除的組合
    n_scan: int                    # 掃描過的區間 × 組合
    n_exact: int
    seconds: dict

    @property
    def hits(self):
        return [p for p in self.pairs if p.hits]          # 允許的重疊（expected）沒超過體積就不會進 hits


def _boxes(bodies, P):
    """一批實體的包圍盒放到相對姿勢後：(K, N, 3) 的下界、上界，以及每個區間的最大位移 (K, N)。P：中點、起、迄。"""
    lo, hi = np.array([b.lo for b in bodies]), np.array([b.hi for b in bodies])
    pick = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    c = np.where(pick[None], hi[:, None], lo[:, None])                       # (N, 8, 3)
    at = lambda X: np.einsum("kij,ncj->knci", X[0], c) + X[1][:, None, None]
    m = at(P[0])
    move = np.maximum(np.linalg.norm(at(P[1]) - m, axis=3), np.linalg.norm(at(P[2]) - m, axis=3)).max(2) * 1.02
    return m.min(2), m.max(2), move


def _box_bounds(A, B, P):
    """整個區間的間隙下限 (K, NA, NB)：在 A 的座標裡看 B 的包圍盒。"""
    lo, hi, move = _boxes(B, P)
    al, ah = np.array([a.lo for a in A]), np.array([a.hi for a in A])
    d = np.maximum(0, np.maximum(al[None, :, None] - hi[:, None], lo[:, None] - ah[None, :, None]))
    return np.linalg.norm(d, axis=3) - move[:, None]


# ---- CAD 實體（在子程序裡並行） ----
_SOLIDS: dict = {}
_DIR = ""


def _init(folder):
    global _DIR
    _DIR = folder


def _solid(i):
    if i not in _SOLIDS:
        with open(f"{_DIR}/{i}.pkl", "rb") as f:
            _SOLIDS[i] = pickle.load(f)
    return _SOLIDS[i]


class Exact:
    """CAD 實體的計算。複雜的零件分給幾個子程序（各自只讀要用的實體）；簡單的直接算。"""

    def __init__(self, bodies: list[Body]):
        self.bodies = bodies
        self.ids = {id(b): i for i, b in enumerate(bodies)}
        self.pool, self.tmp, self.saved, self.turn = None, None, set(), None
        _MANIFOLD.clear()
        _SOLIDS.clear()
        _SOLIDS.update({i: b.solid for i, b in enumerate(bodies)})
        if sum(1 if isinstance(b.solid, MeshSolid) else len(b.solid.faces()) for b in bodies) > 300:
            self.turn = _queue()
            self.tmp = tempfile.TemporaryDirectory(prefix="cad-motion-")
            self.pool = ProcessPoolExecutor(workers(), mp_context=get_context("spawn"), initializer=_init, initargs=(self.tmp.name,))

    def map(self, fn, jobs):
        if not self.pool or len(jobs) < 2:
            return map(fn, jobs)
        for i in {i for j in jobs for i in j[:2]} - self.saved:
            with open(f"{self.tmp.name}/{i}.pkl", "wb") as f:
                pickle.dump(self.bodies[i].solid, f)
            self.saved.add(i)
        return self.pool.map(fn, jobs)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        if self.pool:
            self.pool.shutdown()
            self.tmp.cleanup()
            if self.turn:
                self.turn.close()


def _placed(i, X):
    s = _solid(i)
    return s.moved_by(*X) if isinstance(s, MeshSolid) else s.moved(location(*X))


def _is_mesh(*ids):
    return any(isinstance(_solid(i), MeshSolid) for i in ids)


_MANIFOLD: dict = {}


def _manifold(i):
    """實體的封閉網格（0.01 mm）。做不成封閉網格就回傳 None。"""
    if i not in _MANIFOLD:
        _MANIFOLD[i] = manifold(*tessellate(_solid(i), 0.01, 0.1))
    return _MANIFOLD[i]


def _volume(job):
    """(重疊體積, 來源)。

    OCC 的布林運算在兩個零件有共面時會悄悄回傳錯的體積（實例：兩片疊在一起卻得到 0），
    所以每次都用網格布林核對。來源：cad＝CAD 實體且核對相符；mesh＝兩者不符，採用網格值；
    unchecked＝零件做不成封閉網格，沒有核對；stl＝有零件是 STL，只有網格布林；failed＝都算不出來（體積是 nan）。
    """
    from cadgen import build123d as bd
    from cadgen.geometry import GeometryError, overlap_volume

    i, j, X = job
    ma, mb = _manifold(i), _manifold(j)
    mesh_v = None
    if ma is not None and mb is not None:
        mesh_v = (ma ^ mb.transform(np.column_stack(X))).volume()

    if _is_mesh(i, j):
        return (mesh_v, "stl") if mesh_v is not None else (float("nan"), "failed")
    a, b = _solid(i), _placed(j, X)

    def cad():
        yield lambda: overlap_volume(a, b)
        yield lambda: overlap_volume(b, a)
        for d in ((1, 1, 1), (-1, 1, -1), (1, -1, -1), (-1, -1, 1)):          # 挪開 0.0005 mm，避開共面
            q = b.moved(bd.Location(tuple(0.0005 * k for k in d)))
            yield lambda: overlap_volume(a, q)

    for f in cad():
        try:
            v = f()
        except GeometryError:
            continue
        if mesh_v is None:
            return v, "unchecked"
        if abs(v - mesh_v) <= 0.5 + 0.02 * max(v, mesh_v):
            return v, "cad"
    return (mesh_v, "mesh") if mesh_v is not None else (float("nan"), "failed")


def _gap(job):
    """最小間隙。先用網格間隙挑出附近的面再算，複雜零件才不會一次算十幾秒；結果和整個實體相同。"""
    from cadgen import build123d as bd
    from cadgen.geometry import closest_points

    i, j, X, guess = job
    if _is_mesh(i, j):
        return guess                                  # STL 沒有曲面，網格間隙就是答案
    A, B = _solid(i), _placed(j, X)
    fa, fb = A.faces(), B.faces()
    box = lambda fs: tuple(np.array([[*getattr(f.bounding_box(), k)] for f in fs]) for k in ("min", "max"))
    (la, ha), (lb, hb) = box(fa), box(fb)
    sep = np.linalg.norm(np.maximum(0, np.maximum(la[:, None] - hb[None], lb[None] - ha[:, None])), axis=2)
    lim = guess + 2 * TOUCH
    ia, ib = np.where((sep <= lim).any(1))[0], np.where((sep <= lim).any(0))[0]
    if len(ia) and len(ib):
        r = closest_points(bd.Compound([fa[k] for k in ia]), bd.Compound([fb[k] for k in ib]))
        if r.distance <= lim:                         # 被略過的面都比 lim 遠，所以這就是全域最小
            return r.distance
    return closest_points(A, B).distance


def _spread(run, n):
    """從一串取樣點平均挑 n 個（含頭尾）。"""
    return [run[k] for k in sorted({round(x) for x in np.linspace(0, len(run) - 1, min(n, len(run)))})]


def check(cfg: Config, setup: str, steps: list[dict], motion="", device="auto", bodies=None, exact=None,
          log=lambda s: None, limits=True) -> Result:
    """limits=False：故意走過極限，看會撞到什麼。"""
    if exact is None:
        bodies = bodies if bodies is not None else load_bodies(cfg, cfg.setups[setup].omit if setup in cfg.setups else ())
        with Exact(bodies) as exact:
            return check(cfg, setup, steps, motion, device, bodies, exact, log, limits)
    from . import sweep

    t0, sec = time.time(), {}
    def lap(name):
        nonlocal t0
        sec[name] = time.time() - t0
        t0 = time.time()

    device = sweep.pick_device(device)
    route = Route(cfg, setup, steps, limits)
    if not bodies:
        raise ConfigError("沒有任何零件寫 source，無法檢查干涉")
    near = cfg.clearance.near
    grid = route.grid()
    P = {n: i for i, n in enumerate(route.names)}
    fixed = lambda b: cfg.parts[b.part].fixed
    allow = {frozenset((e.a, e.b)): e for e in cfg.clearance.expected}
    route.poses(np.unique(np.concatenate([grid.ravel(), grid.mean(1)])))
    lap("求解姿勢")

    def rel(a, b, S):
        R, t = route.poses(S)
        return sweep.relative(R[:, P[a.part]], t[:, P[a.part]], R[:, P[b.part]], t[:, P[b.part]])

    # 1. 包圍盒：一次處理一對「設定檔零件」裡的所有實體
    todo, n_pairs = [], 0
    group = {}
    for b in bodies:
        group.setdefault(b.part, []).append(b)
    for pa, pb in combinations(group, 2):
        A, B = group[pa], group[pb]
        if fixed(A[0]) and fixed(B[0]):
            continue
        R, t = rel(A[0], B[0], grid.ravel())
        if np.ptp(R, axis=0).max() < 1e-9 and np.ptp(t, axis=0).max() < 1e-6:
            continue                                   # 這段動作裡完全沒有相對移動
        n_pairs += len(A) * len(B)
        X = [rel(A[0], B[0], s) for s in (grid.mean(1), grid[:, 0], grid[:, 1])]
        lb = np.maximum(_box_bounds(A, B, X), np.swapaxes(_box_bounds(B, A, [_inverse(x) for x in X]), 1, 2))
        for i, j in zip(*np.where((lb <= near).any(0))):
            todo.append((A[i], B[j], grid[lb[:, i, j] <= near]))
    lap("包圍盒")
    log(f"{n_pairs} 組會相對移動，{len(todo)} 組要掃描；裝置 {device}")

    # 2. 網格掃描＋加密
    tris, pairs, n_scan = {}, [], 0
    for x in {id(q): q for a, b, _ in todo for q in (a, b)}.values():
        size = float(np.linalg.norm(x.hi - x.lo))
        tris[id(x)] = sweep.Tri(mesh(x.solid, TESS, longest=max(20.0, size / 20)), device)
    lap("建網格")
    for a, b, I in todo:
        if tris[id(a)].n < tris[id(b)].n:             # 三角形少的當查詢方
            a, b = b, a
        done = []
        while len(I):
            mid = I.mean(1)
            g, lo, slide = sweep.scan(tris[id(a)], tris[id(b)], *[rel(a, b, s) for s in (mid, I[:, 0], I[:, 1])], near, TOUCH)
            n_scan += len(I)
            w = route.width(I[:, 0], I[:, 1])
            split = (lo <= TOUCH) & (w > np.where(g <= TOUCH, TOUCH_STEP, MIN_STEP) + 1e-9)
            done.append(np.column_stack([I, g, lo, slide])[~split])
            H = I[split]
            m = H.mean(1)
            I = np.concatenate([np.column_stack([H[:, 0], m]), np.column_stack([m, H[:, 1]])])
        r = np.concatenate(done)
        r = r[np.argsort(r[:, 0])]
        if r[:, 2].min() < near or r[:, 3].min() <= TOUCH or _inside(a, b, rel(a, b, [r[0, :2].mean()])):
            pairs.append(Pair(a, b, r, allowed=allow.get(frozenset((a.name, b.name)))))
    lap("網格掃描")
    log(f"掃描 {n_scan} 個區間；{len(pairs)} 組間隙小於 {near:g} mm，用 CAD 實體細算")

    # 3. CAD 實體
    idx = lambda p: (exact.ids[id(p.a)], exact.ids[id(p.b)])
    one = lambda p, s: tuple(x[0] for x in rel(p.a, p.b, [s]))
    n_exact = 0

    def volumes(want):
        nonlocal n_exact
        want = [(p, s) for p, s in want if s not in p.volumes]
        n_exact += len(want)
        for (p, s), v in zip(want, exact.map(_volume, [(*idx(p), one(p, s)) for p, s in want])):
            p.volumes[s], p.source[s] = v

    first = []
    for p in pairs:
        S = p.touching[:, :2].mean(1)
        if not len(S):
            S = p.rows[:1, :2].mean(1)
            if not _inside(p.a, p.b, rel(p.a, p.b, S)):
                continue
        d = sweep.depth(tris[id(p.a)], tris[id(p.b)], rel(p.a, p.b, S))
        w = (p.rows[:, 1] - p.rows[:, 0]).max()
        ends = [s for s in (p.rows[0, 0], p.rows[-1, 1]) if abs(s - S).min() <= w]
        first += [(p, float(s)) for s in {*_spread(list(S), 25), *S[np.argsort(-d)[:5]], *ends}]
    volumes(first)
    limit = {id(p): (p.allowed.max_volume if p.allowed else cfg.clearance.volume) for p in pairs}
    over = lambda p, s: not p.volumes[s] <= limit[id(p)]     # 算不出來（nan）也當成有問題
    size = lambda p, s: np.nan_to_num(p.volumes[s], nan=0.0)
    bad = [p for p in pairs if any(over(p, s) for s in p.volumes)]
    for turn in range(8):                               # 有干涉的：對分找開始和結束，同時往體積最大處細分
        want = []
        for p in bad:
            S = sorted(p.volumes)
            top = max(S, key=lambda s: size(p, s))
            peak = lambda u, v: top in (u, v) and turn < 3 or top in (u, v) and abs(size(p, u) - size(p, v)) > 0.005 * size(p, top)
            want += [(p, (u + v) / 2) for u, v in zip(S, S[1:])
                     if peak(u, v) or over(p, u) != over(p, v) and route.width(u, v)[0] > 0.02]
        if not want:
            break
        volumes(want)
    for p in bad:
        S, run = sorted(p.volumes), []
        for s in [*S, None]:
            if s is not None and over(p, s):
                run.append(s)
            elif run:
                top = max(run, key=lambda s: size(p, s))
                p.hits.append((run[0], run[-1], p.volumes[top], top))
                run = []
    rest = [p for p in pairs if not p.hits]            # 沒干涉的：最小間隙
    at = [float(p.rows[p.rows[:, 2].argmin(), :2].mean()) for p in rest]
    jobs = [(*idx(p), one(p, s), float(p.rows[:, 2].min())) for p, s in zip(rest, at)]
    for p, s, g in zip(rest, at, exact.map(_gap, jobs)):
        p.gap, p.gap_at = g, s
        n_exact += 1
        m = float(p.rows[:, 2].min())
        if abs(g - m) > TOUCH + 1e-3:                  # 兩種獨立算法應該只差網格誤差
            raise RuntimeError(f"{p.a.name} × {p.b.name} 在 {route.say(s)}：CAD 間隙 {g:.4f}，網格間隙 {m:.4f}，不一致")
    more, turns = [], np.arange(len(route.points), dtype=float)
    for p in rest:                                      # 上面取的是每一段的中點；最小值常在動作的頭尾和轉折點，那裡也要算
        if p.gap > 1e-6:
            X = rel(p.a, p.b, turns)
            g = sweep.scan(tris[id(p.a)], tris[id(p.b)], X, X, X, near, TOUCH)[0]
            m = p.rows[:, 2].argmin()
            S = {*turns[g < p.rows[m, 2] - 1e-3], *(p.rows[m, :2] if p.gap <= TOUCH else ())}       # 差一點點就碰到：那一段的兩端也算
            more += [(p, float(s)) for s in S]
    n_exact += len(more)
    for (p, s), g in zip(more, exact.map(_gap, [(*idx(p), one(p, s), p.gap) for p, s in more])):
        if g < p.gap:
            p.gap, p.gap_at = g, s
    lap("CAD 實體")
    return Result(route, motion, setup, device, pairs, n_pairs, n_pairs - len(todo), n_scan, n_exact, sec)


def _inverse(X):
    R, t = X
    return np.swapaxes(R, 1, 2), -np.einsum("kji,kj->ki", R, t)


def _inside(a: Body, b: Body, X) -> bool:
    """表面沒碰到，但一個整個在另一個裡面？（各取表面上一點判斷）"""
    R, t = X[0][0], X[1][0]
    pb, qa = R @ b.corner + t, R.T @ (a.corner - t)
    return ((pb > a.lo).all() and (pb < a.hi).all() and a.contains(pb)) or ((qa > b.lo).all() and (qa < b.hi).all() and b.contains(qa))


def run(cfg: Config, motion: str, setups=None, device="auto", log=lambda s: None) -> list[Result]:
    """一段動作、每個組態各檢查一次。"""
    if motion not in cfg.motions:
        raise ConfigError(f"沒有動作「{motion}」；有的是 {', '.join(cfg.motions) or '（沒有寫 [motions]）'}")
    m = cfg.motions[motion]
    everything, out = load_bodies(cfg), []
    with Exact(everything) as exact:
        for s in setups or m.setups or list(cfg.setups) or [None]:
            omit = cfg.setups[s].omit if s in cfg.setups else ()
            log(f"{motion}／{s or '（預設）'}")
            out.append(check(cfg, s, m.steps, motion, device, [b for b in everything if b.part not in omit], exact, log))
    return out


def summary(results: list[Result]) -> list[dict]:
    """給程式讀的結果。"""
    return [{"motion": r.motion, "setup": r.setup, "device": r.device, "interferences": [
        {"a": p.a.name, "b": p.b.name, "from": r.route.drives(s0), "to": r.route.drives(s1), "max_volume_mm3": v, "at": r.route.drives(s)}
        for p in r.hits for s0, s1, v, s in p.hits],
        "doubts": [{"a": p.a.name, "b": p.b.name, "why": k, "at": [r.route.drives(s) for s in S]} for p in r.pairs for k, S in p.doubts.items()],
        "gaps": [{"a": p.a.name, "b": p.b.name, "gap_mm": p.gap, "at": r.route.drives(p.gap_at), "proven": not len(p.unproven) and not len(p.touching)}
                 for p in r.pairs if not p.hits]} for r in results]


def report(results: list[Result], cfg: Config) -> str:
    """Markdown 報告。"""
    c = cfg.clearance
    L = [f"# {cfg.name} 全程干涉檢查", "",
         f"姿勢由精確求解器算出；干涉體積和間隙由原始 CAD 實體算出。重疊超過 {c.volume:g} mm³ 算干涉，間隙小於 {c.near:g} mm 就列出。",
         "只檢查會相對移動的零件；固定在一起的零件之間不會變，不在這份報告裡。"]
    for r in results:
        rt = r.route
        L += ["", f"## {cfg.motions[r.motion].label or r.motion if r.motion in cfg.motions else r.motion}{f"／{r.setup}" if r.setup else ""}：" +
              (f"**{len(r.hits)} 組干涉**" if r.hits else "沒有干涉"), "",
              "動作：" + " → ".join(rt.say(float(i)) for i in range(len(rt.points))), "",
              f"{r.n_pairs} 組零件會相對移動，{r.n_box} 組全程離得夠遠；掃描 {r.n_scan} 個區間（{r.device}），CAD 實體細算 {r.n_exact} 次，共 {sum(r.seconds.values()):.0f} 秒。"]
        if r.hits:
            L += ["", "| 干涉的零件 | 開始 | 結束 | 最大體積 mm³ | 最大時的姿勢 |", "|---|---|---|---|---|"]
            for p in r.hits:
                L += [f"| {p.a.name} × {p.b.name} | {rt.say(s0)} | {rt.say(s1)} | {v:.1f} | {rt.say(s)} |" for s0, s1, v, s in p.hits]
        odd = [(p, k, S) for p in r.pairs for k, S in p.doubts.items()]
        if odd:
            why = {"mesh": "CAD 布林和網格布林不符，採用網格的體積", "unchecked": "只有 CAD 布林，沒能用網格核對", "stl": "用網格布林算（零件是 STL）",
                   "failed": "**兩種都算不出來，已當成干涉**，請到 CAD Viewer 看這個姿勢"}
            L += ["", "體積需要注意的："] + [f"- {p.a.name} × {p.b.name}：{len(S)} 個姿勢{why[k]}（例如 {rt.say(S[0])}）" for p, k, S in odd]
        ok = sorted((p for p in r.pairs if not p.hits), key=lambda p: (p.gap, p.key))
        near = [p for p in ok if p.gap > 1e-6]
        if near:
            L += ["", f"間隙小於 {c.near:g} mm、沒有碰到：", "", "| 零件 | 最小間隙 mm | 姿勢 | 取樣點之間 |", "|---|---|---|---|"]
            for p in near:
                u = p.unproven
                deep = max(0.0, TOUCH - float(p.rows[:, 3].min()))
                s = ("已證明不會碰到" if not len(u) and not len(p.touching) else "最多可能穿入不到 0.001 mm，可以不管" if deep < 0.001
                     else f"沒能證明的有 {len(u) + len(p.touching)} 段，最多可能穿入 {deep:.3f} mm")
                L.append(f"| {p.a.name} × {p.b.name} | {p.gap:.3f} | {rt.say(p.gap_at)} | {s} |")
        touch = [p for p in ok if p.gap <= 1e-6]
        if touch:
            L += ["", "貼著接觸（間隙 0，重疊體積沒超過門檻）：", "", "| 零件 | 接觸範圍 | 最大重疊 mm³ | 相鄰取樣點之間最多可能再穿入 mm |", "|---|---|---|---|"]
            for p in touch:
                T, runs = p.touching, []
                for a, b in T[:, :2]:                              # 相連的取樣區間併成一段
                    if runs and a <= runs[-1][1] + 1e-9:
                        runs[-1][1] = b
                    else:
                        runs.append([a, b])
                span = "；".join(f"{rt.say(a)} ～ {rt.say(b)}" for a, b in runs[:4]) + (f"…共 {len(runs)} 段" if len(runs) > 4 else "")
                L.append(f"| {p.a.name} × {p.b.name} | {span} | {max(p.volumes.values(), default=0):.3f} | {p.between:.3f} |")
    return "\n".join(L) + "\n"
