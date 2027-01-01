"""從 STEP／STL 讀出每個零件的實體（STEP 需要 extra：cad）。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .config import Config, ConfigError, Source


class MeshSolid:
    """STL 的封閉網格。沒有 CAD 曲面，體積和間隙都只能用網格算。"""

    def __init__(self, v, f):
        self.v, self.f = np.asarray(v, float), np.asarray(f, int)

    def moved_by(self, R, t):
        return MeshSolid(self.v @ np.asarray(R).T + t, self.f)

    def contains(self, p) -> bool:
        """對 p 的立體角總和：在裡面是 4π，在外面是 0。"""
        a, b, c = np.moveaxis(self.v[self.f] - p, 1, 0)
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        top = np.einsum("ij,ij->i", a, np.cross(b, c))
        low = la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb
        return abs(2 * np.arctan2(top, low).sum()) > 2 * np.pi


@dataclass
class Body:
    name: str            # STEP 裡的名稱（STL 是檔名）；同名時加 #2、#3
    part: str            # 屬於設定檔的哪個零件
    ref: str             # STEP 裡的編號（o1.2），動畫用
    solid: object        # build123d Solid 或 MeshSolid，參考姿勢的世界座標，mm
    lo: np.ndarray
    hi: np.ndarray
    label: str = ""      # 原本的名稱，不加 #2

    @property
    def corner(self):
        """表面上的一點。"""
        if isinstance(self.solid, MeshSolid):
            return self.solid.v[0]
        v = self.solid.vertices()
        return np.array([*v[0].center()]) if v else self.lo

    def contains(self, p) -> bool:
        if isinstance(self.solid, MeshSolid):
            return self.solid.contains(p)
        from cadgen import build123d as bd
        return bool(self.solid.is_inside(bd.Vector(*p)))


def clean(label) -> str:
    """cadgen 0.7.26 讀含「中」等字的名稱會變成亂碼（UTF-8 被當成 Latin-1），改回來。"""
    try:
        return (label or "").encode("latin-1").decode("utf-8")
    except UnicodeError:
        return label or ""


def leaves(path: Path):
    """STEP 裡的 [(名稱, 編號, 零件)]。"""
    try:
        from cadgen import read_scene
    except ImportError:
        raise ConfigError("讀 STEP 需要 cadgen：請用 uv sync --extra cad 安裝") from None
    return [(clean(x.label), x.ref, x) for x in read_scene(path).leaves()]


def read_stl(path: Path) -> MeshSolid:
    import trimesh

    m = trimesh.load_mesh(path)
    m.merge_vertices()
    if not m.is_watertight or not m.is_winding_consistent:
        raise ConfigError(f"{path}：STL 不是封閉網格，算不出重量和干涉體積；請修補或改用 STEP")
    if m.volume < 0:
        m.invert()
    return MeshSolid(m.vertices, m.faces)


def where(cfg: Config, src: Source) -> Path:
    return (cfg._dir / src.file).resolve()


def placement(src: Source):
    return Rotation.from_euler("xyz", src.rotate, degrees=True).as_matrix(), np.array(src.move, float)


def assign(cfg: Config, listing):
    """[(零件, 來源, 名稱, 編號, 內容)]。listing(path, 是不是 STL) → [(名稱, 編號, 內容)]。

    名稱對不到、或同一個實體被兩個零件用到，都算設定錯誤。
    """
    bad, out, files, owner = [], {}, {}, {}
    for part, p in cfg.parts.items():
        for i, src in enumerate(p.source):
            at = f"parts.{part}.source" + (f"[{i}]" if len(p.source) > 1 else "")
            path = where(cfg, src)
            if path not in files:
                if not path.is_file():
                    bad.append(f"{at}.{'step' if src.step else 'stl'}：找不到檔案 {path}")
                    continue
                files[path] = listing(path, bool(src.stl))
            place = (path, src.rotate, src.move)              # 同一個檔案擺在不同位置＝不同零件
            for pattern in src.labels:
                hit = [x for x in files[path] if src.stl or fnmatchcase(x[0], pattern)]
                if not hit:
                    have = sorted({x[0] for x in files[path]}, key=lambda l: -SequenceMatcher(None, l, pattern).ratio())
                    have = "、".join(have[:8]) + ("…" if len(have) > 8 else "")
                    bad.append(f"{at}.labels：「{pattern}」在 {path.name} 裡沒有對應的零件；最接近的是 {have}")
                for label, ref, x in hit:
                    if owner.setdefault((place, ref), part) != part:
                        bad.append(f"{at}.labels：「{label}」已經屬於零件「{owner[place, ref]}」")
                    out[place, ref, part] = (part, src, label, ref, x)
    if bad:
        raise ConfigError("CAD 來源有錯：\n  " + "\n  ".join(dict.fromkeys(bad)))
    return list(out.values())


def load_bodies(cfg: Config, omit=()) -> list[Body]:
    """依 parts.*.source 讀出實體。"""
    got = assign(cfg, lambda path, stl: [(path.stem, "", read_stl(path))] if stl else leaves(path))
    if any(not src.stl for _, src, *_ in got):
        from cadgen import build123d as bd
    bodies, seen = [], Counter()
    for part, src, label, ref, x in got:
        if part in omit:
            continue
        R, t = placement(src)
        moved = any(src.rotate) or any(src.move)
        for s in [x] if src.stl else x.shape().solids():
            if src.stl:
                s = MeshSolid(s.v * src.scale, s.f).moved_by(R, t)
                lo, hi = s.v.min(0), s.v.max(0)
            else:
                s = bd.Solid(s.wrapped)                   # 只留幾何：顏色和上層組合件會讓它存不成檔，交不出去給子程序
                s = s.moved(location(R, t)) if moved else s
                b = s.bounding_box()
                lo, hi = np.array([*b.min]), np.array([*b.max])
            seen[label] += 1
            bodies.append(Body(label + (f" #{seen[label]}" if seen[label] > 1 else ""), part, ref, s, lo, hi, label))
    return bodies


def unused_labels(cfg: Config) -> list[str]:
    """STEP 裡沒被任何零件用到的名稱（多半是設定檔漏寫）。"""
    out = []
    srcs = [s for p in cfg.parts.values() for s in p.source if s.step]
    for path in dict.fromkeys(where(cfg, s) for s in srcs):
        pats = [q for s in srcs if where(cfg, s) == path for q in s.labels]
        out += [l for l, *_ in leaves(path) if not any(fnmatchcase(l, q) for q in pats)]
    return out


def location(R, t):
    """位移 (R, t) → build123d Location。"""
    from cadgen import build123d as bd
    from OCP.gp import gp_Trsf

    T = gp_Trsf()
    T.SetValues(*(float(v) for i in range(3) for v in (*R[i], t[i])))
    return bd.Location(T)


def tessellate(solid, tol, angle):
    """(頂點, 三角形)。CAD 實體的頂點不跨面共用，所以稜線保持銳利。"""
    if isinstance(solid, MeshSolid):
        return solid.v, solid.f
    v, f = solid.tessellate(tol, angle)
    return np.array([(p.X, p.Y, p.Z) for p in v]), np.array(f, int)


def manifold(v, f):
    """封閉網格的 manifold3d 物件（布林運算用）；網格不封閉就回傳 None。"""
    import manifold3d as mf

    _, first, inv = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True)
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    m = mf.Manifold(mf.Mesh64(vert_properties=v[first], tri_verts=f.astype(np.uint64)))
    return m if m.status() == mf.Error.NoError and m.volume() > 0 else None


def mesh(solid, tol=0.02, angle=0.2, longest=20.0):
    """三角形 (N, 3, 3)。長三角形切短，包圍盒才夠緊。"""
    v, f = tessellate(solid, tol, angle)
    T = v[f]
    while True:                                        # 從最長邊的中點切開
        e = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2)
        k, big = e.argmax(1), e.max(1) > longest
        if not big.any():
            break
        S, k = T[big], k[big]
        i = np.arange(len(S))
        a, b, c = S[i, k], S[i, (k + 1) % 3], S[i, (k + 2) % 3]
        m = (a + b) / 2
        T = np.concatenate([T[~big], np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    return T[area > 1e-9]
