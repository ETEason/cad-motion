"""CAD 零件的外形、重量、重心、慣量。給 MuJoCo 模型和操作介面用。

每個 CAD 檔只讀一次，結果依檔案內容的 SHA-256 存在設定檔旁的 out/cache/，下次開啟不用再讀 STEP。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .config import Config, ConfigError, Material
from .solids import assign, leaves, manifold, placement, read_stl, tessellate

VERSION = 1                      # 改了快取內容就加 1
TOL, ANGLE = 0.1, 0.3            # 顯示和凸包用的網格精度（mm、rad）；干涉檢查另外用更細的
CM3 = 1e-6                       # g/cm³ → kg/mm³


@dataclass
class Piece:
    """一個 CAD 實體，參考姿勢的世界座標，mm。"""

    part: str
    label: str
    volume: float
    center: np.ndarray
    inertia: np.ndarray          # 對自己形心、密度 1，mm⁵
    v: np.ndarray
    f: np.ndarray


@dataclass
class Inertia:
    kg: float
    com: np.ndarray              # mm
    tensor: np.ndarray           # 對重心，kg·mm²


def mesh_mass(v, f):
    """封閉網格的 (體積, 形心, 對形心的慣量張量)，密度 1。每個三角形和原點組成一個四面體。"""
    o = v.mean(0)
    T = v[f] - o
    d = np.linalg.det(T)
    vol = d.sum() / 6
    c = (d[:, None] * T.sum(1)).sum(0) / 24 / vol
    s = T.sum(1)
    P = (np.einsum("n,ni,nj->ij", d, s, s) + np.einsum("n,nki,nkj->ij", d, T, T)) / 120 - vol * np.outer(c, c)
    return vol, c + o, np.trace(P) * np.eye(3) - P


def _read(path: Path, stl: bool) -> list[tuple]:
    out = []
    if stl:
        m = read_stl(path)
        out.append((path.stem, "", [(*mesh_mass(m.v, m.f), m.v, m.f)]))
        return out
    items = leaves(path)
    from cadgen.geometry import mass_properties

    for label, ref, x in items:
        L = []
        for s in x.shape().solids():
            m = mass_properties([(s, 1.0)])
            L.append((m.volume, np.array([*m.center_of_mass]), np.array(m.inertia, float).reshape(3, 3), *tessellate(s, TOL, ANGLE)))
        out.append((label, ref, L))
    return out


def _cached(path: Path, stl: bool, folder: Path) -> list[tuple]:
    key = hashlib.sha256(path.read_bytes() + f"|{VERSION}|{TOL}|{ANGLE}|{stl}".encode()).hexdigest()[:24]
    file = folder / f"{key}.npz"
    if file.exists():
        z = dict(np.load(file))                        # 一次讀進來，逐項取用才不會重複解壓
        out, iv, jf, k = [], 0, 0, 0
        for label, ref, n in json.loads(str(z["names"])):
            L = []
            for _ in range(n):
                nv, nf = z["counts"][k]
                L.append((float(z["mass"][k, 0]), z["mass"][k, 1:4], z["mass"][k, 4:].reshape(3, 3), z["v"][iv:iv + nv], z["f"][jf:jf + nf]))
                iv, jf, k = iv + nv, jf + nf, k + 1
            out.append((label, ref, L))
        return out
    out = _read(path, stl)
    S = [s for *_, L in out for s in L]
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{key}.{os.getpid()}.npz"
    np.savez(tmp, names=json.dumps([(l, r, len(L)) for l, r, L in out], ensure_ascii=False), counts=np.array([(len(s[3]), len(s[4])) for s in S]),
             mass=np.array([[s[0], *s[1], *np.ravel(s[2])] for s in S]), v=np.concatenate([s[3] for s in S]), f=np.concatenate([s[4] for s in S]))
    tmp.replace(file)                                  # 寫完才換名，中途中斷不會留下壞檔
    return out


def load_pieces(cfg: Config) -> list[Piece]:
    out = []
    for part, src, label, ref, L in assign(cfg, lambda path, stl: _cached(path, stl, cfg._dir / "out/cache")):
        R, t = placement(src)
        k = src.scale
        for vol, c, I, v, f in L:
            out.append(Piece(part, src.stl and Path(src.stl).stem or label, vol * k ** 3, R @ c * k + t, R @ I @ R.T * k ** 5, v @ R.T * k + t, f))
    return out


def _find(cfg: Config, label: str, *fields) -> Material | None:
    return next((m for m in cfg.materials if any(getattr(m, k) for k in fields) and any(fnmatchcase(label, q) for q in m.labels)), None)


def color(cfg: Config, part: str, label: str) -> str:
    m = _find(cfg, label, "color")
    return m.color if m else cfg.parts[part].color


def finish(cfg: Config, part: str, label: str) -> str:
    m = _find(cfg, label, "look")
    return m.look if m else cfg.parts[part].look


def scene_pieces(cfg: Config) -> list[list[Piece]]:
    """[scene] models 的外形，一項一組。"""
    parts = {str(i): SimpleNamespace(source=[s]) for i, s in enumerate(cfg.scene.models)}
    try:
        P = load_pieces(SimpleNamespace(_dir=cfg._dir, parts=parts)) if parts else []
    except ConfigError as e:
        raise ConfigError(str(e).replace("parts.", "scene.models ").replace(".source", "")) from None
    return [[p for p in P if p.part == k] for k in parts]


def combine(items) -> Inertia:
    """[(kg, 重心, 對自己重心的慣量)] → 合起來的重量、重心、慣量（平行軸定理）。"""
    kg = sum(m for m, *_ in items)
    com = sum(m * np.asarray(c) for m, c, _ in items) / kg
    T = sum(I + m * ((d @ d) * np.eye(3) - np.outer(d, d)) for m, c, I in items for d in [np.asarray(c) - com])
    return Inertia(kg, com, T)


def inertias(cfg: Config, pieces: list[Piece], parts=None) -> dict[str, Inertia]:
    """每個有 CAD 的活動零件。

    每個實體的重量：[[materials]] 第一個符合的 → 零件的 density。零件寫了 mass（總重）時，扣掉
    materials 已知的，剩下的按體積分給其他實體。com 有寫就用寫的。
    """
    out, bad = {}, []
    for n in parts if parts is not None else cfg.parts:
        p, P = cfg.parts[n], [q for q in pieces if q.part == n]
        if p.fixed or not P:
            continue
        kg = []
        for q in P:
            m = _find(cfg, q.label, "g_cm3", "kg_each")
            kg.append(None if m is None else m.kg_each or m.g_cm3 * CM3 * q.volume)
        rest = [i for i, m in enumerate(kg) if m is None]
        if p.mass:
            known = sum(m for m in kg if m is not None)
            if not rest:
                kg = [m * p.mass.kg / known for m in kg]
            elif known >= p.mass.kg:
                bad.append(f"parts.{n}.mass：總重 {p.mass.kg} kg 比 [[materials]] 算出的部分（{known:.3f} kg）還小")
                continue
            else:
                v = sum(P[i].volume for i in rest)
                for i in rest:
                    kg[i] = (p.mass.kg - known) * P[i].volume / v
        elif rest and not p.density:
            names = "、".join(dict.fromkeys(P[i].label for i in rest))
            bad.append(f"parts.{n}：不知道「{names}」多重；寫 parts.{n}.density、parts.{n}.mass，或在 [[materials]] 加上這些名稱")
            continue
        else:
            for i in rest:
                kg[i] = p.density.g_cm3 * CM3 * P[i].volume
        r = combine([(m, q.center, q.inertia * m / q.volume) for m, q in zip(kg, P)])
        if p.com:
            r.com = np.array(p.com, float)
        out[n] = r
    if bad:
        raise ConfigError("重量不完整：\n  " + "\n  ".join(bad))
    return out


def hulls(cfg: Config, part: str, shape, pieces: list[Piece], where: str) -> list[np.ndarray]:
    """碰撞凸塊的頂點，每塊一組。"""
    from scipy.spatial import ConvexHull, QhullError

    if shape.points:
        clouds = [np.array(shape.points, float)]
    else:
        clouds = []
        P = [q for q in pieces if q.part == part]
        for pattern in shape.hull:
            hit = [q for q in P if fnmatchcase(q.label, pattern)]
            if not hit:
                raise ConfigError(f"{where}.hull：零件「{part}」裡沒有「{pattern}」；有的是 {'、'.join(dict.fromkeys(q.label for q in P))}")
            clouds += [_clip(q, *shape.within, where) if shape.within else q.v for q in hit]
        clouds = [c for c in clouds if len(c)]
        if not clouds:
            raise ConfigError(f"{where}.within：方框裡沒有任何實體")
    out = []
    for c in clouds:
        try:
            out.append(c[ConvexHull(c).vertices])
        except QhullError:
            raise ConfigError(f"{where}：頂點全在同一個平面上，做不成凸塊") from None
    return out


def _clip(q: Piece, lo, hi, where):
    """實體和方框的交集，回傳頂點。"""
    import manifold3d as mf

    m = manifold(q.v, q.f)
    if m is None:
        raise ConfigError(f"{where}：「{q.label}」的網格不封閉，不能裁切；請改寫 points")
    size = np.subtract(hi, lo)
    return np.asarray((m ^ mf.Manifold.cube(size).translate(lo)).to_mesh64().vert_properties)[:, :3]
