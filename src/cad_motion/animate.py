"""把動作輸出成動畫：精確求解器算好每一格的位置，Viewer 只負責播放。

預設寫成 GLB（glb.py），text-to-cad 新舊版的 Viewer 都能播。檔名寫 .step 時輸出 STEP＋JavaScript 動畫，
只有 text-to-cad 0.7 的 CAD Viewer 能播。
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .config import Config, ConfigError
from .geometry import color
from .glb import HOLD, SECONDS
from .interference import Route
from .solids import leaves, load_bodies, where

KEY = 2.0            # 關鍵格間隔：起始取樣（1°、2 mm）的幾倍；中間用內插

JS = """// 由 cad-motion 產生。每格：四元數 x y z w ＋ 零件中心位置（mm）。中間用內插。
const DATA = %s;
function play(D, m, t) {
  const go = D.steps * %g, u = t < go ? t / %g : t < go + %g ? D.steps : Math.max(0, D.steps - (t - go - %g) / %g);
  const i = Math.min(Math.floor(u), D.steps - 1), f = u - i, s = i + f * f * (3 - 2 * f);
  let k = 0;
  while (k < D.at.length - 2 && D.at[k + 1] <= s) k++;
  const w = Math.min(1, Math.max(0, (s - D.at[k]) / (D.at[k + 1] - D.at[k])));
  for (const id of D.hide) m.get(id).visible(false);
  for (const P of D.parts) {
    const a = P.key[k], b = P.key[k + 1], v = a.map((x, j) => x + (b[j] - x) * w);
    const n = Math.hypot(v[0], v[1], v[2], v[3]), sn = Math.hypot(v[0], v[1], v[2]) / n;
    const h = m.get(P.ids);
    if (sn > 1e-9) h.rotate([v[0], v[1], v[2]].map((x) => x / (n * sn)), 2 * Math.atan2(sn, v[3] / n) * 180 / Math.PI, P.c);
    h.translate([v[4] - P.c[0], v[5] - P.c[1], v[6] - P.c[2]]);
  }
}
export const clips = {
%s
};
"""


def module(cfg: Config, motion: str, setups=None, bodies=None) -> str:
    """JavaScript 動畫模組：每個組態一段。bodies 的 ref 要對應播放用的 STEP。"""
    if motion not in cfg.motions:
        raise ConfigError(f"沒有動作「{motion}」；有的是 {', '.join(cfg.motions) or '（沒有寫 [motions]）'}")
    mo = cfg.motions[motion]
    bodies = bodies or load_bodies(cfg)
    ids, center = {}, {}
    for p in dict.fromkeys(b.part for b in bodies):
        B = [b for b in bodies if b.part == p]
        ids[p] = "#" + ",".join(dict.fromkeys(b.ref.lstrip("#") for b in B))      # 只有開頭一個 #，cadgen 才認得
        center[p] = (np.min([b.lo for b in B], 0) + np.max([b.hi for b in B], 0)) / 2
    data, clips = {}, []
    for n, s in enumerate(setups or mo.setups or list(cfg.setups) or [None]):
        r = Route(cfg, s, mo.steps)
        S = [0.0]
        for i, k in enumerate(r.scale):
            m = max(1, int(np.ceil(k / KEY)))
            S += [i + (j + 1) / m for j in range(m)]
        R, t = r.poses(S)
        parts = []
        for j, p in enumerate(r.names):
            if p not in ids or cfg.parts[p].fixed:
                continue
            q = Rotation.from_matrix(R[:, j]).as_quat()
            for a in range(1, len(q)):                     # 相鄰兩格取同一個正負號，內插才不會繞遠路
                if q[a] @ q[a - 1] < 0:
                    q[a] *= -1
            c = np.round(center[p], 3)
            pos = R[:, j] @ c + t[:, j]
            parts.append({"ids": ids[p], "c": c.tolist(), "key": [[*map(float, np.round(u, 7)), *map(float, np.round(v, 3))] for u, v in zip(q, pos)]})
        hide = [ids[p] for p in r.mech.setup.omit if p in ids]
        data[f"c{n}"] = {"steps": len(r.scale), "at": [round(x, 6) for x in S], "hide": hide, "parts": parts}
        total = 2 * len(r.scale) * SECONDS + 2 * HOLD
        label = json.dumps(f"{mo.label or motion} {s or ''}".strip(), ensure_ascii=False)
        clips.append(f"  c{n}: {{ label: {label}, duration: {total:g}, loop: true, update(t, m) {{ play(DATA.c{n}, m, t); }} }},")
    return JS % (json.dumps(data, separators=(",", ":")), SECONDS, SECONDS, HOLD, HOLD, SECONDS, "\n".join(clips))


def export(cfg: Config, motion: str, setup: str | None, out: Path) -> Path:
    """out 的副檔名決定格式：.glb，或舊版 CAD Viewer 用的 .step。"""
    if out.suffix.lower() == ".glb":
        from .glb import write
        return write(cfg, motion, [setup] if setup else None, out)
    if out.suffix.lower() != ".step":
        raise ConfigError(f"動畫只能輸出成 .glb 或 .step，不能是「{out.name}」")
    from cadgen import step

    srcs = [(n, s) for n, p in cfg.parts.items() for s in p.source]
    if not srcs:
        raise ConfigError("沒有任何零件寫 source，無法輸出動畫")
    if stl := [f"parts.{n}（{s.stl}）" for n, s in srcs if s.stl]:
        raise ConfigError("動畫輸出成 STEP，不能含 STL 零件：" + "、".join(stl) + "。請改用 .glb")
    bodies = load_bodies(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        files = {where(cfg, s) for _, s in srcs}
        if len(files) == 1 and not any(any(s.move) or any(s.rotate) for _, s in srcs) and not any(m.color for m in cfg.materials):
            path = files.pop()
        else:
            path = Path(tmp) / out.name                # 好幾個檔案、要搬位置或要上色：先合成一個
            bodies = _merge(cfg, bodies, path)
        js = out.with_suffix(".animation.js")
        js.write_text(module(cfg, motion, [setup] if setup else None, bodies), encoding="utf-8")
        step.build(str(path), str(out), animation=str(js))
    return out


def _merge(cfg: Config, bodies, path: Path):
    """所有實體擺到參考姿勢、上色、寫成一個 STEP；回傳編號改成新檔案的 bodies。"""
    from cadgen import build123d as bd

    kids = []
    for b in bodies:
        s = bd.Solid(b.solid.wrapped)                  # 不動到 bodies 裡的名稱
        s.label = b.name
        s.color = bd.Color(*(int(color(cfg, b.part, b.label)[k:k + 2], 16) / 255 for k in (1, 3, 5)))
        kids.append(s)
    bd.export_step(bd.Compound(children=kids, label=cfg.name), str(path))
    ref = {l: r for l, r, _ in leaves(path)}
    if ref.keys() != {b.name for b in bodies} or len(ref) != len(bodies):
        raise RuntimeError(f"合成 STEP 後零件對不上：{len(bodies)} → {len(ref)}")
    return [replace(b, ref=ref[b.name]) for b in bodies]


def snapshot(out: Path, png: Path, clip="c0", time=0.0, camera="iso", hide=()) -> Path:
    """動畫某一刻的截圖。cadgen 找不到零件時只警告、照樣輸出沒動的畫面，這裡改成失敗。"""
    cmd = [sys.executable, "-m", "cadgen.cli", "step", "snapshot", str(out), str(png), "--animation", clip, "--time", f"{time:g}", "--camera", camera]
    r = subprocess.run([*cmd, *(x for h in hide for x in ("--hide", h))], capture_output=True, text=True)
    if r.returncode or "warning: animation" in r.stdout + r.stderr:
        raise RuntimeError(f"動畫截圖失敗：{(r.stdout + r.stderr).strip()[:600]}")
    return png
