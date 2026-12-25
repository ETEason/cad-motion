"""精確求解器：封閉機構的位置，是位置、角度、干涉的唯一依據。

每個關節是繞（或沿）參考姿勢下一條固定直線的螺旋運動，零件的位移＝從根到零件所有螺旋的乘積。
未知數是沒被驅動、也沒被鎖定的關節值；方程式是迴路的接點重合、軸平行，以及連動比例。
從參考姿勢（所有關節值 0，迴路必定封閉）連續走到目標，不從外面猜解，所以不會跳到另一組解。
每一步都檢查所有關節的物理極限（range、interlocks）：碰到就停在極限位置，並說明是什麼擋住的。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .config import Config, Measure, Setup
from .units import RAD

CLOSURE_TOL = 1e-6           # 求解時的收斂門檻（mm）；驗收門檻 0.01 mm 另外檢查
SINGULAR = 1e-5              # 無因次奇異值低於此視為死點或自由度不足
MAX_STEP = {"revolute": 2.0, "slider": 5.0}      # 一步最多走多少（度、mm）
MIN_FRACTION = 2.0 ** -14
LIMIT_TOL = 1e-3             # 超過極限這麼多（度、mm）才算碰到；只吸收設定檔的四捨五入


class SolveError(RuntimeError):
    """走不到目標：機構到了極限、死點，或自由度不對。"""


class LimitError(SolveError):
    """碰到物理極限。機構停在極限位置。"""


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _cross(a, b):
    """最後一軸的外積。np.cross 每次約 20 µs，這裡要呼叫上萬次。"""
    x, y, z = a[..., 0], a[..., 1], a[..., 2]
    u, v, w = b[..., 0], b[..., 1], b[..., 2]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0], out[..., 1], out[..., 2] = y * w - z * v, z * u - x * w, x * v - y * u
    return out


def _screw(kind, axis, at, q):
    """參考姿勢世界座標下的位移 (R, t)。q：度或 mm。"""
    if kind == "slider":
        return np.eye(3), axis * q
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    R = np.eye(3) + np.sin(q * RAD) * K + 2 * np.sin(q * RAD / 2) ** 2 * (K @ K)       # Rodrigues
    return R, at - R @ at


@dataclass
class Pose:
    joints: dict[str, float]                               # 度、mm；不含 fixed
    parts: dict[str, tuple[np.ndarray, np.ndarray]]        # 從參考姿勢算起的位移 (R, t)，mm
    closure: float                                         # 迴路接點最大距離（mm）
    axis_error: float                                      # 迴路軸最大夾角（度）
    margin: float                                          # 離死點多遠：最小奇異值，0＝死點

    def point(self, part, p):
        R, t = self.parts[part]
        return R @ np.asarray(p, float) + t


def measure(m: Measure, parts, joints) -> float:
    """量測值。parts：{零件: (R, t)}，精確求解器和 MuJoCo 共用同一個算法。"""
    if m.type == "joint":
        return joints[m.joint] + m.offset
    R, t = parts[m.part]
    if m.type == "point":
        return float((R @ np.asarray(m.at) + t)["xyz".index(m.component)]) + m.offset
    q = Rotation.from_matrix(R).as_quat()                  # (x, y, z, w)
    a = 2 * np.arctan2(q[:3] @ _unit(m.axis), q[3]) / RAD
    return float((a + 180) % 360 - 180) + m.offset


class Mechanism:
    """一份設定檔＋一個組態。用 goto() 移動，狀態記在 self.pose。

    limits=False：不管極限。只給找極限（limits.py）和故意走過頭的檢查用。
    """

    def __init__(self, cfg: Config, setup: str | None = None, limits: bool = True):
        self.cfg = cfg
        self.setup_name = setup or next(iter(cfg.setups), "")
        if self.setup_name and self.setup_name not in cfg.setups:
            raise SolveError(f"沒有組態「{setup}」；有的是 {', '.join(cfg.setups)}")
        self.setup = cfg.setups.get(self.setup_name, Setup())
        self.parts = [n for n in cfg.parts if n not in self.setup.omit]
        # 由根往外排序
        done, order, left = {n for n in self.parts if cfg.parts[n].fixed}, [], {
            n: j for n, j in cfg.joints.items() if j.child in self.parts}
        while left:
            for n in [n for n, j in left.items() if j.parent in done]:
                order.append(n)
                done.add(left.pop(n).child)
        self.order = order
        J = cfg.joints
        self.moving = [n for n in order if J[n].type != "fixed"]
        self._ax = {n: _unit(J[n].axis) for n in self.moving}
        self._at = {n: np.asarray(J[n].at, float) for n in self.moving}
        self.drives = {k: d.joint for k, d in cfg.drives.items()}
        self.locks = {n: J[n].lock for n in self.moving if J[n].lock is not None} | dict(self.setup.lock)
        for k in self.drives.values():
            self.locks.pop(k, None)
        self._given = [*self.drives.values(), *self.locks]
        self._free = [n for n in self.moving if n not in self._given]
        pts = np.array([*self._at.values(), *(l.at for l in cfg.loops)] or [(0, 0, 0)], float)
        self.length = max(float(np.linalg.norm(np.ptp(pts, axis=0))), 1.0)     # 特徵長度：角度換成 mm
        self._scale = {n: (self.length * RAD if J[n].type == "revolute" else 1.0) for n in self.moving}
        # 每個零件的上游關節
        self._chain = {n: [] for n in self.parts}
        for n in order:
            self._chain[J[n].child] = self._chain[J[n].parent] + ([n] if n in self._ax else [])

        self._loops = [(l.a, l.b, np.array(l.at, float), _unit(l.axis) if l.type == "revolute" else None) for l in cfg.loops]
        self._masks = {}
        by = {j: k for k, j in self.drives.items()}
        self._range = {n: self.drive_range(by[n]) if n in by else J[n].range for n in self.moving if not J[n].continuous}
        self._why = {}
        for n, r in self._range.items():               # 組態把範圍縮小時，用組態寫的原因
            if r and n in by and (own := J[n].range) and (r[0] > own[0] or r[1] < own[1]):
                s = self.setup.stops.get(by[n], ("", ""))
                self._why[n] = tuple(s[i] or (J[n].stops[i] if r[i] == own[i] else f"組態「{self.setup_name}」的範圍") for i in (0, 1))
            else:
                self._why[n] = J[n].stops
        self._rules = [r for r in cfg.interlocks if (not r.setups or self.setup_name in r.setups) and {r.joint, r.by} <= set(self.moving)]
        self._label = {n: (cfg.drives[by[n]].label or by[n]) if n in by else n for n in self.moving}
        self.limited = False                           # 走到起始姿勢之前先不管

        q0 = dict.fromkeys(self.moving, 0.0)
        A = self._jac(q0, self._free)
        self._basis = np.linalg.qr(A)[0] if self._free else None
        self._sign0 = 1.0
        _, s = self._orientation(q0, check=False)
        if self._free and s < SINGULAR:
            n = len(self._free) - np.linalg.matrix_rank(A, tol=SINGULAR)
            raise SolveError(f"還有 {n} 個自由度沒有決定（從動關節：{', '.join(self._free)}）。"
                             "請把其中的關節加到 [drives] 或寫 lock；若參考姿勢剛好在死點，請換一個參考姿勢")
        self._sign0 = self._orientation(q0, check=False)[0]
        self.pose = self._make(q0)
        self._walk({**{j: 0.0 for j in self.drives.values()}, **self.locks})
        start = {k: float(np.clip(0.0, *self.drive_range(k))) for k in self.drives}
        self.goto(**start)
        self.home = self.pose
        if limits and (bad := self.broken(self.pose.joints)):
            raise SolveError(f"組態「{self.setup_name or '（預設）'}」的起始姿勢就超出極限：" + "；".join(bad))
        self.limited = limits

    # ---- 對外 ----
    def drive_range(self, drive: str) -> tuple[float, float]:
        return self.setup.drive_range.get(drive) or self.cfg.joints[self.drives[drive]].range

    def drive_values(self) -> dict[str, float]:
        return {k: self.pose.joints[j] for k, j in self.drives.items()}

    def named(self, name: str) -> dict[str, float]:
        """命名姿勢 → 驅動值。"""
        return {k: (self.drive_range(k)[v == "max"] if isinstance(v, str) else float(v))
                for k, v in self.cfg.poses[name].items()}

    def _rule(self, r, x):
        """interlock 在 by＝x 時的 (下限, 上限)。"""
        at = lambda t, none: float(np.interp(x, *zip(*t))) if t else none
        return at(r.low, -np.inf), at(r.high, np.inf)

    def limits_at(self, q) -> dict[str, tuple[float, float, str, str]]:
        """目前姿勢下每個關節實際能走的範圍：{關節: (下限, 上限, 下限的原因, 上限的原因)}。含 interlocks。"""
        out = {n: (*r, *self._why[n]) if r else (-np.inf, np.inf, "", "") for n in self.moving for r in [self._range.get(n)]}

        def tighten(n, lo, hi, why):
            a, b, wa, wb = out[n]
            out[n] = max(a, lo), min(b, hi), why if lo > a else wa, why if hi < b else wb
        for r in self._rules:
            x, y = q[r.by], q[r.joint]
            tighten(r.joint, *self._rule(r, x), r.note)
            # 反過來：joint 停在 y 時，by 能走到哪

            def room(x, r=r, y=y):
                lo, hi = self._rule(r, x)
                return min(hi - y, y - lo)
            knots = sorted({k for t in (r.low, r.high) for k, _ in t})
            side = []
            for K in ([x, *(k for k in reversed(knots) if k < x)], [x, *(k for k in knots if k > x)]):
                f, edge = [room(k) for k in K], None
                for k0, k1, f0, f1 in zip(K, K[1:], f, f[1:]):
                    if (f0 < 0) != (f1 < 0):
                        edge = k0 + (k1 - k0) * f0 / (f0 - f1)
                        break
                side.append(edge)
            left, right = side
            if room(x) >= 0:
                tighten(r.by, -np.inf if left is None else left, np.inf if right is None else right, r.note)
            elif left is not None and (right is None or x - left <= right - x):       # 已經稍微超過（物理模式會有一點）：推回最近的一邊
                tighten(r.by, -np.inf, left, r.note)
            elif right is not None:
                tighten(r.by, right, np.inf, r.note)
        return out

    def _mark(self, n):
        return "°" if self.cfg.joints[n].type == "revolute" else " mm"

    def _say(self, n, v, why):
        return f"{self._label[n]} {round(v, 2):g}{self._mark(n)}" + (f"（{why}）" if why else "")

    def broken(self, q) -> list[str]:
        """超出極限的關節。q 要含所有會動的關節。驅動關節自己就到極限時，不再列跟著它走的關節。"""
        out, main = [], set()
        for n, (a, b) in self._range.items():
            why = self._why[n]
            if not a - LIMIT_TOL <= q[n] <= b + LIMIT_TOL:
                out.append(self._say(n, a, why[0]) if q[n] < a else self._say(n, b, why[1]))
                if n in self._given:
                    main.add(len(out) - 1)
        if main:
            return [out[i] for i in sorted(main)]
        for r in self._rules:
            a, b = self._rule(r, q[r.by])
            if not a - LIMIT_TOL <= q[r.joint] <= b + LIMIT_TOL:
                side = f"最少 {round(a, 2):g}" if q[r.joint] < a else f"最多 {round(b, 2):g}"
                out.append(f"{self._say(r.by, q[r.by], '')} 時，{self._label[r.joint]}{side}{self._mark(r.joint)}" + (f"（{r.note}）" if r.note else ""))
        return out

    def limit_table(self) -> list[str]:
        """每個會動的關節的極限和原因，給人看的。"""
        out = []
        for n in self.moving:
            u, j = self._mark(n), self.cfg.joints[n]
            if n in self.locks:
                out.append(f"{self._label[n]}：固定在 {self.locks[n]:g}{u}" + (f"（可調範圍 {j.range[0]:g}～{j.range[1]:g}{u}）" if j.range else ""))
            elif n not in self._range:
                out.append(f"{self._label[n]}：可以一直轉，沒有止擋")
            else:
                a, b = self._range[n]
                side = [f"{x}：{w}" for x, w in zip(("下限", "上限"), self._why[n]) if w]
                out.append(f"{self._label[n]}：{a:g}～{b:g}{u}" + (f"（{'；'.join(side)}）" if side else "（沒寫原因）"))
        out += [f"{self._label[r.joint]}還受{self._label[r.by]}限制" + (f"（{r.note}）" if r.note else "") for r in self._rules]
        return out

    def touching(self, q=None, tol=0.02) -> list[str]:
        """正頂著極限的關節（度、mm 差 tol 以內）。固定不動的不列；有驅動關節頂著時，不再列跟著它走的關節。"""
        q = q or self.pose.joints
        hit = [(n, self._say(n, v, w)) for n, (a, b, wa, wb) in self.limits_at(q).items() if n not in self.locks and b - a > tol
               for v, w in ((a, wa), (b, wb)) if abs(q[n] - v) <= tol]
        return [t for n, t in hit if n in self._given] or [t for _, t in hit]

    def plan(self, **drives: float) -> list[dict[str, float]]:
        """到目標的一串轉折點。一起走會碰到極限時，改成一個一個走，找得到順序就用；都不行就回傳直接走。"""
        now = self.drive_values()
        move = [k for k, v in drives.items() if abs(v - now[k]) > 1e-9]
        keep = self.pose
        orders = permutations(move) if len(move) <= 4 else ()
        try:
            for steps in [[{k: drives[k] for k in move}], *([{k: drives[k]} for k in o] for o in orders if len(o) > 1)]:
                self.pose = keep
                try:
                    for s in steps:
                        self.goto(**s)
                    return steps
                except SolveError:
                    continue
        finally:
            self.pose = keep
        return [dict(drives)]

    def goto(self, **drives: float) -> Pose:
        """連續移動到指定的驅動值。沒給的維持不變。

        碰到物理極限時停在極限位置，丟 LimitError；死點走不過去時停在原來的姿勢，丟 SolveError。
        """
        target = {}
        for k, v in drives.items():
            if k not in self.drives:
                raise SolveError(f"沒有驅動「{k}」；有的是 {', '.join(self.drives)}")
            target[self.drives[k]] = float(v)
        self._walk(target)
        return self.pose

    def measures(self, pose: Pose | None = None) -> dict[str, float]:
        p = pose or self.pose
        return {n: measure(m, p.parts, p.joints) for n, m in self.cfg.measures.items()
                if (m.part is None or m.part in p.parts)}

    # ---- 運動學 ----
    def _fk(self, q):
        D = {n: (np.eye(3), np.zeros(3)) for n in self.parts if self.cfg.parts[n].fixed}
        for n in self.order:
            j = self.cfg.joints[n]
            R, t = D[j.parent]
            if n in self._ax:
                r, s = _screw(j.type, self._ax[n], self._at[n], q[n])
                R, t = R @ r, R @ s + t
            D[j.child] = (R, t)
        return D

    def _residual(self, q, D=None):
        D = D or self._fk(q)
        out = []
        for a, b, p, u in self._loops:
            (Ra, ta), (Rb, tb) = D[a], D[b]
            out.append(Ra @ p + ta - Rb @ p - tb)
            if u is not None:
                out.append(_cross(Ra @ u, Rb @ u) * self.length)
        for c in self.cfg.couplings:
            out.append([(q[c.joint] - sum(r * q[k] for k, r in c.terms.items())) * self._scale[c.joint]])
        return np.concatenate(out) if out else np.zeros(0)

    def _jac(self, q, names, D=None, axis_rows=True):
        """殘差對 names 的導數；角度已乘特徵長度，所以是無因次。"""
        D = D or self._fk(q)
        if not names:
            return np.zeros((0, 0))
        J = self.cfg.joints
        key = tuple(names)
        if key not in self._masks:                     # 哪些關節是轉動的、哪些在這個零件的上游
            self._masks[key] = (np.array([J[k].type == "revolute" for k in names])[:, None],
                                *(np.array([[k in self._chain[l[i]] for k in names] for l in self._loops], float)[..., None] for i in (0, 1)))
        rev, up_a, up_b = self._masks[key]
        frames = [D[J[k].parent] for k in names]
        W = np.array([R @ self._ax[k] for k, (R, _) in zip(names, frames)])
        O = np.array([R @ self._at[k] + t for k, (R, t) in zip(names, frames)])
        rows = []
        if self._loops:                                # 一次算完所有迴路：(迴路, 關節, 3)
            ends = [[D[l[i]] for l in self._loops] for i in (0, 1)]
            P = [np.array([R @ l[2] + t for (R, t), l in zip(e, self._loops)])[:, None] for e in ends]
            U = [np.array([np.zeros(3) if l[3] is None else R @ l[3] for (R, _), l in zip(e, self._loops)])[:, None] for e in ends]
            move = [np.where(rev, _cross(W, p - O) / self.length, W) for p in P]
            dp = up_a * move[0] - up_b * move[1]
            du = rev * (up_a * _cross(_cross(W, U[0]), U[1]) + up_b * _cross(U[0], _cross(W, U[1]))) if axis_rows else None
            for i, l in enumerate(self._loops):
                rows.append(dp[i])
                if l[3] is not None and axis_rows:
                    rows.append(du[i])
        for c in self.cfg.couplings:
            rows.append(np.array([[1.0 if k == c.joint else -c.terms.get(k, 0.0) * self._scale[c.joint] / self._scale[k]] for k in names]))
        return np.hstack(rows).T if rows else np.zeros((0, 0))

    def loop_axis_is_implied(self, q=None) -> bool:
        """只固定接點就夠嗎（平面機構）？MuJoCo 模型用來決定每個迴路要一個還是兩個 connect。"""
        q = q or self.pose.joints
        if not self._free:
            return True
        full, pts = self._jac(q, self._free), self._jac(q, self._free, axis_rows=False)
        return np.linalg.matrix_rank(full, tol=SINGULAR) == np.linalg.matrix_rank(pts, tol=SINGULAR)

    def _orientation(self, q, check=True):
        """(方向, 最小奇異值)。方向變號＝越過死點、換到另一組解。"""
        if not self._free:
            return 1.0, 1.0
        A = self._jac(q, self._free)
        if A.shape[0] < len(self._free):
            return 1.0, 0.0
        sign = np.sign(np.linalg.det(self._basis.T @ A))
        return sign * self._sign0 if check else sign, float(np.linalg.svd(A, compute_uv=False)[-1])

    def _make(self, q) -> Pose:
        D = self._fk(q)
        gap, ang = 0.0, 0.0
        for l in self.cfg.loops:
            (Ra, ta), (Rb, tb) = D[l.a], D[l.b]
            p = np.asarray(l.at, float)
            gap = max(gap, float(np.linalg.norm(Ra @ p + ta - Rb @ p - tb)))
            if l.type == "revolute":
                u = _unit(l.axis)
                ang = max(ang, float(np.arcsin(min(1.0, np.linalg.norm(np.cross(Ra @ u, Rb @ u)))) / RAD))
        return Pose(dict(q), D, gap, ang, self._orientation(q)[1])

    # ---- 連續追蹤 ----
    def _walk(self, target: dict[str, float]):
        q = dict(self.pose.joints)
        start = {n: q[n] for n in target}
        delta = {n: v - start[n] for n, v in target.items()}
        span = max((abs(d) / MAX_STEP[self.cfg.joints[n].type] for n, d in delta.items()), default=0.0)
        if span == 0:
            return
        s, h, hmax = 0.0, 1.0, min(1.0, 1.0 / span)
        h = hmax
        while s < 1.0:
            s1 = min(1.0, s + h)
            trial = self._step(q, {n: start[n] + delta[n] * s1 for n in target})
            if trial is not None and self.limited and (bad := self.broken(trial)):
                for _ in range(30):                    # 對分找出碰到極限的位置
                    mid = (s + s1) / 2
                    trial = self._step(q, {n: start[n] + delta[n] * mid for n in target})
                    if trial is not None and not (b := self.broken(trial)):
                        q, s = trial, mid
                    else:
                        s1, bad = mid, b if trial is not None else bad
                self.pose = self._make(q)
                raise LimitError("到物理極限了：" + "；".join(bad))
            if trial is not None:
                q, s = trial, s1
                h = min(hmax, h * 1.5)
                continue
            h /= 2
            if h < MIN_FRACTION * hmax:
                at = "、".join(f"{n} = {q[n]:.3f}" for n in target if delta[n])
                raise SolveError(f"在 {at} 之後走不下去：機構到了極限或死點（死點餘裕 {self._orientation(q)[1]:.2g}）")
        self.pose = self._make(q)

    def _step(self, q, given):
        """走一小步：切線預測 → 修正。修正量太大、不收斂或換了方向都算失敗。"""
        new = {**q, **given}
        if not self._free:
            return new if np.abs(self._residual(new)).max(initial=0) < CLOSURE_TOL else None
        scale = np.array([self._scale[n] for n in self._free])
        x0 = np.array([q[n] for n in self._free]) * scale
        names = list(given)
        dp = np.array([(new[n] - q[n]) * self._scale[n] for n in names])
        pred = -np.linalg.lstsq(self._jac(q, self._free), self._jac(q, names) @ dp, rcond=None)[0]

        def at(x):
            return {**new, **dict(zip(self._free, x / scale))}
        r = least_squares(lambda x: self._residual(at(x)), x0 + pred, jac=lambda x: self._jac(at(x), self._free),
                          method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)
        out = at(r.x)
        if np.abs(r.fun).max() > CLOSURE_TOL:
            return None
        if np.linalg.norm(r.x - x0 - pred) > 0.2 * np.linalg.norm(pred) + 1e-6 * self.length:
            return None
        sign, s = self._orientation(out)
        return out if sign > 0 and s > SINGULAR else None
