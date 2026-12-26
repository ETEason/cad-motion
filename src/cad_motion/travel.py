"""滑桿兩端：其他驅動不動時，每個驅動從目前位置實際走得到哪裡。

整段求解要零點幾秒，拖滑桿時不能每次重算。所以先把整段走一遍記下來，之後只重查極限（不到 1 ms）。
記錄只跟同一組迴路／連動裡的其他驅動有關；那些驅動動了才要重走。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .config import Config
from .solver import LIMIT_TOL, MAX_STEP, Mechanism, SolveError

GRID = 400                   # 查極限時，整段切幾格；格子之間再對分


@dataclass(frozen=True)
class Ends:
    lo: float
    hi: float
    why_lo: str = ""
    why_hi: str = ""


class Travel:
    def __init__(self, cfg: Config, setup: str | None):
        self.mech = m = Mechanism(cfg, setup, limits=False)
        group = {n: {n} for n in m.moving}             # 一起動的關節

        def join(names):
            s = set().union(*(group[n] for n in names))
            for n in s:
                group[n] = s
        loops = set()
        for l in cfg.loops:
            if names := set(m._chain[l.a]) ^ set(m._chain[l.b]):
                join(names)
                loops |= names
        for c in cfg.couplings:
            if names := [n for n in (c.joint, *c.terms) if n in group]:
                join(names)
        self.group = {k: sorted(group[j]) for k, j in m.drives.items()}
        self.straight = {k: not group[j] & loops for k, j in m.drives.items()}      # 沒有迴路：其他關節和驅動成正比，不必逐步走
        self.paths: dict[str, tuple] = {}              # 驅動 → (key, {關節: 各點的值})
        self.job = None

    def _key(self, drive, q):
        j = self.mech.drives[drive]
        return tuple(round(q[n], 6) for n in self.mech.drives.values() if n != j and n in self.group[drive])

    def _walk(self, drive, q):
        """從目前姿勢往兩端走，走到範圍底或死點。逐步產生，讓呼叫的人控制時間。"""
        m, j = self.mech, self.mech.drives[drive]
        base = m._make(q)
        sides = []
        for end in m.drive_range(drive):
            m.pose, rows = base, []
            step = MAX_STEP[m.cfg.joints[j].type]
            if self.straight[drive] and (one := m._step(q, {j: end})):
                sides.append([one])
                continue
            h = step
            while abs(end - m.pose.joints[j]) > 1e-9 and h > step / 100:
                at, now = m.pose.joints[j], m.pose
                try:
                    m.goto(**{drive: at + float(np.clip(end - at, -h, h))})
                    rows.append(m.pose.joints)
                except SolveError:
                    m.pose, h = now, h / 2
                now = m.pose
                yield
                m.pose = now
            sides.append(rows)
        rows = [*reversed(sides[0]), q, *sides[1]]
        rows = [r for i, r in enumerate(rows) if i == 0 or r[j] > rows[i - 1][j]]
        return {n: np.array([r[n] for r in rows]) for n in self.group[drive]}

    def work(self, q, until: float = np.inf) -> bool:
        """補算過期的行程，時間用完先回傳 False。q：目前每個關節的值。"""
        while True:
            if not self.job:
                k = next((k for k in self.mech.drives if self.paths.get(k, (None,))[0] != self._key(k, q)), None)
                if k is None:
                    return True
                self.job = k, self._key(k, q), self._walk(k, dict(q))
            k, key, gen = self.job
            try:
                next(gen)
            except StopIteration as e:
                self.paths[k], self.job = (key, e.value), None
            if time.perf_counter() > until:
                return False

    def ends(self, drive: str, q) -> Ends | None:
        """目前實際的兩端和原因；行程還沒算好是 None。"""
        key, path = self.paths.get(drive, (None, None))
        if key != self._key(drive, q):
            return None
        m, j = self.mech, self.mech.drives[drive]
        x, now = path[j], float(np.clip(q[j], path[j][0], path[j][-1]))
        at = lambda v: {**q, **{n: np.interp(v, x, y) for n, y in path.items()}}
        X = np.unique(np.concatenate([x, np.linspace(x[0], x[-1], GRID), [now]]))
        good = self._good(at(X), len(X))
        i = int(np.searchsorted(X, now))
        out = []
        for d, end, why in ((-1, 0, m._why[j][0] if j in m._why else ""), (1, len(X) - 1, m._why[j][1] if j in m._why else "")):
            n = i
            while n != end and good[n + d]:
                n += d
            if n == end:
                asked = m.drive_range(drive)[d > 0]
                out.append((float(X[n]), why if abs(X[n] - asked) < 1e-6 else "連桿到死點，走不過去"))
                continue
            a, b = float(X[n]), float(X[n + d])
            for _ in range(30):
                mid = (a + b) / 2
                a, b = (a, mid) if m.broken(at(mid)) else (mid, b)
            out.append((a, "；".join(m.broken(at(b)))))
        return Ends(out[0][0], out[1][0], out[0][1], out[1][1])

    def _good(self, q, n):
        """和 Mechanism.broken 同樣的規則，一次查 n 個姿勢。"""
        m, ok = self.mech, np.ones(n, bool)
        for k, r in m._range.items():
            ok &= (q[k] >= r[0] - LIMIT_TOL) & (q[k] <= r[1] + LIMIT_TOL)
        for r in m._rules:
            y = q[r.joint]
            for t, sign in ((r.low, 1), (r.high, -1)):
                if t:
                    ok &= sign * (y - np.interp(q[r.by], *zip(*t))) >= -LIMIT_TOL
        return ok
