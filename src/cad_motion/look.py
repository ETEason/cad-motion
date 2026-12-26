"""3D 畫面的樣子，兩個頁面共用：打光、平滑的曲面、零件的輪廓線。只影響顯示，不影響計算。"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from trimesh.visual.material import PBRMaterial

SMOOTH = np.cos(np.radians(28))           # 相鄰三角形夾角比這個小就當作同一個曲面（網格每段最多約 17°）
THIN = 1.0                                # 輪廓線粗細（像素）
PICKED = (255, 190, 60)                   # 選到的零件，輪廓線的顏色


def shade(v, f):
    """(頂點, 三角形, 法向量, 輪廓線段, 每個頂點原來的編號)。

    viser 會依三角形面積加權重算法向量（webpage.py 讓它保留這裡算好的），細長三角形組成的圓面會出現條紋；這裡依夾角加權，
    只在平滑相接的面之間平均，稜線保持銳利。
    """
    _, first, inv = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True)
    v, f, old = v[first], inv.ravel()[f], f
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    size = np.linalg.norm(n, axis=1)
    ok = size > 1e-9
    f, n, old = f[ok], n[ok] / size[ok, None], old[ok]
    m = len(f)
    if not m:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3)), np.zeros((0, 2, 3)), np.zeros(0, int)
    # 每條邊兩側的三角形
    c = np.arange(3 * m).reshape(m, 3)                               # 角的編號
    a, b = f.ravel(), np.roll(f, -1, 1).ravel()
    ca, cb = c.ravel(), np.roll(c, -1, 1).ravel()
    swap = a > b
    lo, hi, cl, ch = np.where(swap, b, a), np.where(swap, a, b), np.where(swap, cb, ca), np.where(swap, ca, cb)
    o = np.lexsort((hi, lo))
    lo, hi, cl, ch = lo[o], hi[o], cl[o], ch[o]
    start = np.flatnonzero(np.r_[True, (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])])
    pair = np.diff(np.r_[start, len(lo)]) == 2
    i = start[pair]
    flat = np.einsum("ij,ij->i", n[cl[i] // 3], n[cl[i + 1] // 3]) > SMOOTH
    s, edge = i[flat], np.r_[i[~flat], start[~pair]]
    # 平滑相接的角合成一個頂點
    p, q = np.r_[cl[s], ch[s]], np.r_[cl[s + 1], ch[s + 1]]
    k, group = connected_components(coo_matrix((np.ones(len(p), bool), (p, q)), (3 * m, 3 * m)), directed=False)
    P = v[f]
    u, w = np.roll(P, -1, 1) - P, np.roll(P, 1, 1) - P
    ang = np.arctan2(np.linalg.norm(np.cross(u, w), axis=2), np.einsum("ijk,ijk->ij", u, w)).ravel()
    N = np.stack([np.bincount(group, ang * np.repeat(n[:, j], 3), k) for j in range(3)], 1)
    V, src = np.zeros((k, 3)), np.zeros(k, int)
    V[group], src[group] = v[f.ravel()], old.ravel()
    return V, group.reshape(m, 3), N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None], np.stack([v[lo[edge]], v[hi[edge]]], 1), src


def join(shaded):
    """好幾個 shade() 的結果合成一個。"""
    V, F, N, E, _ = zip(*shaded)
    return np.concatenate(V), np.concatenate([f + k for f, k in zip(F, np.cumsum([0, *map(len, V)]))]), np.concatenate(N), np.concatenate(E)


def smooth(make):
    """包住 mjviser 產生網格的函式，讓簡化外形（圓管、圓球）也有正確的法向量。單位是 m，先換成 mm 再比對頂點。"""
    def made(*a, **k):
        m = make(*a, **k)
        if not isinstance(m.visual, trimesh.visual.ColorVisuals):
            return m
        v, f, n, _, src = shade(m.vertices * 1000, np.asarray(m.faces))
        return trimesh.Trimesh(v / 1000, f, vertex_normals=n, process=False, visual=trimesh.visual.ColorVisuals(vertex_colors=m.visual.vertex_colors[src]))
    return made


FINISH = {                                # 質感：(粗糙, 金屬)
    "plastic": (0.6, 0.0), "metal": (0.38, 0.75), "wood": (0.62, 0.0), "planks": (0.55, 0.0), "cloth": (0.95, 0.0), "ceramic": (0.22, 0.0), "leaf": (0.6, 0.0), "wall": (0.95, 0.0),
}


def _linear(rgb):
    c = np.array(rgb) / 255                                          # glTF 的顏色是線性的
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _uv(v, n, tile):
    """依每個面朝哪個方向貼；木紋沿最長的那一邊。"""
    size, k = np.ptp(v, 0), np.abs(n).argmax(1)
    uv = np.zeros((len(v), 2))
    for a in range(3):
        b, c = sorted((j for j in range(3) if j != a), key=lambda j: -size[j])
        uv[k == a] = v[k == a][:, [b, c]] / (tile, tile / 2)
    return uv


def add_mesh(scene, name, v, f, n, rgb, opacity=None, finish="plastic", mm=None, tile=600.0, shadow=True, glow=0.0):
    """finish：FINISH 的一種。有貼圖的（wood、planks、cloth）要給 mm＝以 mm 為單位的頂點，紋路大小才對。"""
    from . import scenery

    see = opacity is not None and opacity < 1
    rough, metal = FINISH[finish]
    image = {"wood": scenery.wood, "planks": scenery.planks, "cloth": scenery.cloth}.get(finish) if mm is not None else None
    if finish == "cloth" and tile == 600.0:
        tile = 80.0
    c = _linear(rgb)
    mat = PBRMaterial(baseColorFactor=[*c, opacity if see else 1.0], metallicFactor=metal, roughnessFactor=rough, alphaMode="BLEND" if see else "OPAQUE",
                      **(dict(baseColorTexture=image()) if image else {}), **(dict(emissiveFactor=list(c * glow)) if glow else {}))
    uv = None
    if image:
        uv = _uv(mm, n, tile) * ((1, 0.5) if finish != "wood" else (1, 1))
    m = trimesh.Trimesh(v.astype(np.float32), f, vertex_normals=n, process=False, visual=trimesh.visual.TextureVisuals(uv=uv, material=mat))
    return scene.add_mesh_trimesh(name, m, cast_shadow=shadow and not see)


def ink(rgb):
    """輪廓線：比零件暗的同色。"""
    return tuple(int(0.45 * x) for x in rgb)


def add_edges(scene, name, e, rgb):
    return scene.add_line_segments(name, e.astype(np.float32), ink(rgb), thickness=THIN, thickness_units="screen")



def mark(edges, rgb, picked):
    """選到的零件，輪廓線變亮變粗。"""
    edges.colors = np.broadcast_to(np.array(PICKED if picked else ink(rgb), np.uint8), edges.points.shape).copy()
    edges.thickness = 2.5 if picked else THIN


def lights(scene, view):
    """柔和的三面打光，主光從使用者左上方來。view：從哪個方向看。"""
    d = np.array(view, float) / np.linalg.norm(view)
    right = np.cross([0, 0, 1.0], d)
    right = right / np.linalg.norm(right) if np.linalg.norm(right) > 1e-6 else np.array([1.0, 0, 0])
    up = np.cross(d, right)
    scene.configure_default_lights(False)
    scene.configure_environment_map("studio", environment_intensity=0.4)
    for name, p, k, shadow in (("key", 0.9 * d - 0.7 * right + 1.1 * up, 1.35, False), ("fill", d + right, 0.45, False), ("rim", -d + 0.8 * up, 0.6, False)):
        scene.add_light_directional(f"/lights/{name}", intensity=k, cast_shadow=shadow, position=tuple(5 * p))
