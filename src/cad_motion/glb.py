"""把動作寫成 GLB（glTF 2.0）：每個零件一個節點，每個組態一段動畫，text-to-cad 的 Viewer 或任何 glTF 播放器都能播。

位置全部由精確求解器算好，播放器只在相鄰兩格之間內插。單位在這裡換成 glTF 的公尺、Y 朝上。
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .config import Config, ConfigError
from .geometry import color, finish, load_pieces
from .interference import Route
from .look import FINISH, _linear, shade

M = 1e-3                         # mm → m
KEY = 2.0                        # 一格最多走起始取樣（1°、2 mm）的幾倍
FPS = 15                         # 每秒至少幾格；加減速才會順
SECONDS = 3.0                    # 每個步驟播幾秒
HOLD = 1.0                       # 走到底停多久，再倒著播回來
HIDDEN = 1e-6                    # glTF 沒有「隱藏」，用縮到看不見代替；寫 0 的話有些讀檔程式（OCCT）整個檔案都打不開
Y_UP = [-(0.5 ** 0.5), 0.0, 0.0, 0.5 ** 0.5]      # 繞 X 轉 −90°：Z 朝上 → Y 朝上


def ease(u):
    """平滑加減速：時間比例 → 行程比例。"""
    return u * u * (3 - 2 * u)


def timeline(scale):
    """(時間, 行程 s)：走到底、停一下、倒著回來、再停一下。"""
    T, S = [0.0], [0.0]
    for i, k in enumerate(scale):
        n = max(int(np.ceil(SECONDS * FPS)), int(np.ceil(1.5 * k / KEY)))      # 1.5：加減速時最快是平均的 1.5 倍
        u = np.arange(1, n + 1) / n
        T += [*((i + u) * SECONDS)]
        S += [*(i + ease(u))]
    T, S = np.array(T), np.array(S)
    end = T[-1] + HOLD
    return np.r_[T, end + T[-1] - T[::-1], 2 * end], np.r_[S, S[::-1], 0.0]


class _Buffer:
    """GLB 的二進位區和它的索引。"""

    def __init__(self):
        self.data, self.views, self.accessors = bytearray(), [], []

    def add(self, a, kind, target=None, span=False):
        a = np.ascontiguousarray(a, np.uint32 if a.dtype.kind in "iu" else np.float32)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": a.nbytes}
        self.views.append(view | ({"target": target} if target else {}))
        self.data += a.tobytes()
        acc = {"bufferView": len(self.views) - 1, "componentType": 5125 if a.dtype == np.uint32 else 5126, "count": len(a), "type": kind}
        if span:
            b = a.reshape(len(a), -1)
            acc |= {"min": b.min(0).tolist(), "max": b.max(0).tolist()}
        self.accessors.append(acc)
        return len(self.accessors) - 1


def write(cfg: Config, motion: str, setups, out: Path) -> Path:
    if motion not in cfg.motions:
        raise ConfigError(f"沒有動作「{motion}」；有的是 {', '.join(cfg.motions) or '（沒有寫 [motions]）'}")
    mo = cfg.motions[motion]
    names = setups or mo.setups or list(cfg.setups) or [None]
    routes = [Route(cfg, s, mo.steps) for s in names]
    shown = {p for r in routes for p in r.names}
    pieces = [q for q in load_pieces(cfg) if q.part in shown]               # 每個組態都拿掉的零件不寫進去
    if not pieces:
        raise ConfigError("沒有任何零件寫 source，無法輸出動畫")
    buf, nodes, meshes, materials = _Buffer(), [{"name": cfg.name, "rotation": Y_UP, "children": []}], [], {}

    # 零件：節點原點在零件中心，底下是它的每個實體
    node, center = {}, {}
    for p in dict.fromkeys(q.part for q in pieces):
        P = [q for q in pieces if q.part == p]
        center[p] = (np.min([q.v.min(0) for q in P], 0) + np.max([q.v.max(0) for q in P], 0)) / 2
        node[p] = len(nodes)
        nodes[0]["children"].append(node[p])
        nodes.append({"name": p, "translation": (center[p] * M).tolist(), "children": []})
        for q in P:
            V, F, N, *_ = shade(q.v, q.f)
            if not len(F):
                continue
            look = (color(cfg, p, q.label), finish(cfg, p, q.label))
            mat = materials.setdefault(look, len(materials))
            meshes.append({"name": q.label, "primitives": [{"material": mat, "indices": buf.add(F.ravel(), "SCALAR", 34963),
                           "attributes": {"POSITION": buf.add((V - center[p]) * M, "VEC3", 34962, True), "NORMAL": buf.add(N, "VEC3", 34962)}}]})
            nodes[node[p]]["children"].append(len(nodes))
            nodes.append({"name": q.label, "mesh": len(meshes) - 1})

    # 動畫：每段都寫齊所有會動的零件，換段播放時才不會留下上一段的位置
    gone = {p for r in routes for p in r.mech.setup.omit if p in node}
    clips = []
    for s, r in zip(names, routes):
        T, S = timeline(r.scale)
        R, t = r.poses(S)
        time = buf.add(T, "SCALAR", span=True)
        ends = buf.add(np.array([0.0, T[-1]]), "SCALAR", span=True)
        samplers, channels = [], []

        def track(p, path, at, values, how, kind):
            samplers.append({"input": at, "output": buf.add(values, kind), "interpolation": how})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": node[p], "path": path}})
            if not clips:                                                # 還沒按播放時，停在第一段的起點
                nodes[node[p]][path] = [float(x) for x in values[0]]

        for j, p in enumerate(r.names):
            if p not in node or cfg.parts[p].fixed:
                continue
            q = Rotation.from_matrix(R[:, j]).as_quat()
            flip = np.cumprod(np.r_[1, np.where(np.einsum("ij,ij->i", q[1:], q[:-1]) < 0, -1, 1)])      # 相鄰兩格同號，內插才不會繞遠路
            track(p, "rotation", time, q * flip[:, None], "LINEAR", "VEC4")
            track(p, "translation", time, (R[:, j] @ center[p] + t[:, j]) * M, "LINEAR", "VEC3")
        for p in sorted(gone):
            track(p, "scale", ends, np.full((2, 3), HIDDEN if p in r.mech.setup.omit else 1.0), "STEP", "VEC3")
        clips.append({"name": f"{mo.label or motion} {s or ''}".strip(), "samplers": samplers, "channels": channels})

    doc = {"asset": {"version": "2.0", "generator": "cad-motion"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes, "meshes": meshes,
           "materials": [{"name": f"{c} {k}", "pbrMetallicRoughness": {"baseColorFactor": [*map(float, _linear([int(c[i:i + 2], 16) for i in (1, 3, 5)])), 1.0],
                          "roughnessFactor": FINISH[k][0], "metallicFactor": FINISH[k][1]}} for c, k in materials],
           "animations": clips, "buffers": [{"byteLength": len(buf.data)}], "bufferViews": buf.views, "accessors": buf.accessors}
    head = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(buf.data)))
        f.write(struct.pack("<I4s", len(head), b"JSON") + head + struct.pack("<I4s", len(buf.data), b"BIN\0"))
        f.write(buf.data)
    tmp.replace(out)                                                     # 寫完才換名，開著的 Viewer 不會讀到一半
    return out
