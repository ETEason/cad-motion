"""三角網格的密集掃描（NVIDIA Warp：有 NVIDIA GPU 就用 GPU，沒有就用 CPU，結論相同）。

只負責「找出哪裡要細算」和「證明哪裡一定不會碰」；報告裡的干涉體積、最小間隙都由 interference.py 用 CAD 實體算。

保證的做法：一個取樣區間取中點，對 B 的每個三角形算
    到 A 的距離 − 這個三角形從中點走到區間兩端的最大位移
最小值 > 網格誤差，就證明整個區間（不只取樣點）不會碰到。
"""

from __future__ import annotations

import numpy as np

try:
    import warp as wp
except ImportError as e:
    raise ImportError("全程掃描需要 warp-lang：請用 uv sync --extra cad 安裝（沒有 NVIDIA GPU 也能用，會改用 CPU）") from e

wp.config.quiet = True
SLACK = 1.02           # 位移用弦長估；一步 ≤ 1° 時弧長／弦長 < 1.0001，留 2 %
MAX_DIM = 4_000_000    # 一次送進去的（區間 × 三角形）上限


def pick_device(name: str = "auto") -> str:
    wp.init()
    if name != "auto":
        return str(wp.get_device(name))
    return "cuda:0" if wp.is_cuda_available() else "cpu"


@wp.func
def point_tri(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> float:
    ab = b - a
    ac = c - a
    n = wp.cross(ab, ac)
    nn = wp.dot(n, n)
    if nn < 1.0e-12:
        return 1.0e9                            # 退化三角形：由邊對邊處理
    ap = p - a
    v = wp.dot(wp.cross(ap, ac), n) / nn
    w = wp.dot(wp.cross(ab, ap), n) / nn
    if v >= 0.0 and w >= 0.0 and v + w <= 1.0:
        return wp.abs(wp.dot(ap, n)) / wp.sqrt(nn)
    return 1.0e9                                # 投影在外面：最近點在邊上，由邊對邊處理


@wp.func
def edge_edge(p1: wp.vec3, q1: wp.vec3, p2: wp.vec3, q2: wp.vec3) -> float:
    return wp.closest_point_edge_edge(p1, q1, p2, q2, 1.0e-10)[2]


@wp.func
def pierce(p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> bool:
    """線段 pq 有沒有穿過三角形。不用 wp.intersect_tri_tri：單精度下，相隔 0.2 mm 的平行面會誤判成相交。"""
    ab = b - a
    ac = c - a
    n = wp.cross(ab, ac)
    nn = wp.dot(n, n)
    dp = wp.dot(p - a, n)
    dq = wp.dot(q - a, n)
    if nn < 1.0e-12 or dp * dq >= 0.0:
        return False
    x = p + (q - p) * (dp / (dp - dq)) - a
    v = wp.dot(wp.cross(x, ac), n) / nn
    w = wp.dot(wp.cross(ab, x), n) / nn
    return v >= 0.0 and w >= 0.0 and v + w <= 1.0


@wp.func
def tri_tri(a0: wp.vec3, a1: wp.vec3, a2: wp.vec3, b0: wp.vec3, b1: wp.vec3, b2: wp.vec3) -> float:
    d = wp.min(point_tri(a0, b0, b1, b2), wp.min(point_tri(a1, b0, b1, b2), point_tri(a2, b0, b1, b2)))
    d = wp.min(d, wp.min(point_tri(b0, a0, a1, a2), wp.min(point_tri(b1, a0, a1, a2), point_tri(b2, a0, a1, a2))))
    d = wp.min(d, wp.min(edge_edge(a0, a1, b0, b1), wp.min(edge_edge(a0, a1, b1, b2), edge_edge(a0, a1, b2, b0))))
    d = wp.min(d, wp.min(edge_edge(a1, a2, b0, b1), wp.min(edge_edge(a1, a2, b1, b2), edge_edge(a1, a2, b2, b0))))
    d = wp.min(d, wp.min(edge_edge(a2, a0, b0, b1), wp.min(edge_edge(a2, a0, b1, b2), edge_edge(a2, a0, b2, b0))))
    if pierce(a0, a1, b0, b1, b2) or pierce(a1, a2, b0, b1, b2) or pierce(a2, a0, b0, b1, b2):
        return 0.0
    if pierce(b0, b1, a0, a1, a2) or pierce(b1, b2, a0, a1, a2) or pierce(b2, b0, a0, a1, a2):
        return 0.0
    return d


@wp.kernel
def _scan(mesh: wp.uint64, A: wp.array(dtype=wp.vec3), T: wp.array(dtype=wp.vec3),
          Rm: wp.array(dtype=wp.mat33), tm: wp.array(dtype=wp.vec3), R0: wp.array(dtype=wp.mat33), t0: wp.array(dtype=wp.vec3),
          R1: wp.array(dtype=wp.mat33), t1: wp.array(dtype=wp.vec3), near: float, touch: float,
          gap: wp.array(dtype=float), bound: wp.array(dtype=float), slide: wp.array(dtype=float)):
    k, i = wp.tid()
    p0, p1, p2 = T[3 * i], T[3 * i + 1], T[3 * i + 2]
    b0, b1, b2 = Rm[k] * p0 + tm[k], Rm[k] * p1 + tm[k], Rm[k] * p2 + tm[k]
    e0 = wp.max(wp.length(R0[k] * p0 + t0[k] - b0), wp.max(wp.length(R0[k] * p1 + t0[k] - b1), wp.length(R0[k] * p2 + t0[k] - b2)))
    e1 = wp.max(wp.length(R1[k] * p0 + t1[k] - b0), wp.max(wp.length(R1[k] * p1 + t1[k] - b1), wp.length(R1[k] * p2 + t1[k] - b2)))
    move = wp.max(e0, e1) * 1.02
    reach = near + move
    r = wp.vec3(reach, reach, reach)
    lo = wp.min(b0, wp.min(b1, b2)) - r
    hi = wp.max(b0, wp.max(b1, b2)) + r
    best = reach
    q = wp.mesh_query_aabb(mesh, lo, hi)
    f = wp.int32(0)
    while wp.mesh_query_aabb_next(q, f):
        a0, a1, a2 = A[3 * f], A[3 * f + 1], A[3 * f + 2]
        alo = wp.min(a0, wp.min(a1, a2))
        ahi = wp.max(a0, wp.max(a1, a2))
        blo = lo + r
        bhi = hi - r
        s = wp.max(wp.vec3(0.0, 0.0, 0.0), wp.max(alo - bhi, blo - ahi))
        if wp.length(s) < best:
            best = wp.min(best, tri_tri(a0, a1, a2, b0, b1, b2))
            if best <= 0.0:
                break
    wp.atomic_min(gap, k, best)
    wp.atomic_min(bound, k, best - move)
    if best <= touch:
        wp.atomic_max(slide, k, move)


@wp.kernel
def _depth(mesh: wp.uint64, P: wp.array(dtype=wp.vec3), R: wp.array(dtype=wp.mat33), t: wp.array(dtype=wp.vec3),
           reach: float, depth: wp.array(dtype=float)):
    k, i = wp.tid()
    p = R[k] * P[i] + t[k]
    q = wp.mesh_query_point_sign_normal(mesh, p, reach)
    if q.result and q.sign < 0.0:
        wp.atomic_max(depth, k, wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v)))


class Tri:
    """一個實體的網格。座標以自己的中心為原點，單精度才夠準。"""

    def __init__(self, T: np.ndarray, device: str):
        self.center = (T.reshape(-1, 3).min(0) + T.reshape(-1, 3).max(0)) / 2
        v = (T - self.center).reshape(-1, 3).astype(np.float32)
        self.n, self.device = len(T), device
        self.tri = wp.array(v, dtype=wp.vec3, device=device)
        u, inv = np.unique(v, axis=0, return_inverse=True)     # 共用頂點，內外判斷才可靠
        self.mesh = wp.Mesh(points=wp.array(u, dtype=wp.vec3, device=device),
                            indices=wp.array(inv.astype(np.int32).ravel(), dtype=wp.int32, device=device))
        self.points = wp.array(np.concatenate([u, v.reshape(-1, 3, 3).mean(1)]), dtype=wp.vec3, device=device)


def relative(Ra, ta, Rb, tb):
    """B 在 A 的參考座標裡的位移。陣列形狀 (K,3,3)、(K,3)。"""
    Q = np.swapaxes(Ra, -1, -2)
    return Q @ Rb, np.einsum("kij,kj->ki", Q, tb - ta)


def _send(R, t, a: Tri, b: Tri):
    t = np.einsum("kij,j->ki", R, b.center) + t - a.center
    return (wp.array(R.astype(np.float32), dtype=wp.mat33, device=a.device), wp.array(t.astype(np.float32), dtype=wp.vec3, device=a.device))


def scan(a: Tri, b: Tri, mid, start, end, near: float, touch: float):
    """每個區間：(中點的間隙, 整個區間的間隙下限, 接觸處在半個區間內的位移)。mid/start/end：relative() 的結果。"""
    K = len(mid[0])
    out = []
    for i in range(0, K, max(1, MAX_DIM // b.n)):
        s = slice(i, i + max(1, MAX_DIM // b.n))
        k = len(mid[0][s])
        res = [wp.full(k, v, dtype=float, device=a.device) for v in (1e9, 1e9, 0.0)]
        X = [x for p in (mid, start, end) for x in _send(p[0][s], p[1][s], a, b)]
        wp.launch(_scan, dim=(k, b.n), inputs=[a.mesh.id, a.tri, b.tri, *X, near, touch], outputs=res, device=a.device)
        out.append(np.stack([r.numpy() for r in res], 1))
    r = np.concatenate(out).astype(float)
    return np.minimum(r[:, 0], near), np.minimum(r[:, 1], near), r[:, 2]


def depth(a: Tri, b: Tri, mid, reach=20.0):
    """中點姿勢的穿入深度估計（網格頂點、三角形中心在對方裡面多深）。只用來挑要細算的姿勢。"""
    K = len(mid[0])
    out = np.zeros(K)
    R, t = mid
    inv = (np.swapaxes(R, 1, 2), -np.einsum("kji,kj->ki", R, t))
    for x, y, pose in ((a, b, (R, t)), (b, a, inv)):
        n = y.points.shape[0]
        step = max(1, MAX_DIM // n)
        for i in range(0, K, step):
            s = slice(i, i + step)
            d = wp.zeros(len(pose[0][s]), dtype=float, device=a.device)
            wp.launch(_depth, dim=(d.shape[0], n), inputs=[x.mesh.id, y.points, *_send(pose[0][s], pose[1][s], x, y), reach],
                      outputs=[d], device=a.device)
            out[s] = np.maximum(out[s], d.numpy())
    return out
