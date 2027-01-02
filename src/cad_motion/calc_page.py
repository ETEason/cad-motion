"""滑桿計算頁的畫面：右邊滑桿和數值、左邊圖表、中間 3D（正式 CAD 模型或簡化外形）。計算在 calc.py。"""

from __future__ import annotations

import math
import queue
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from viser import uplot

from . import look, scenery, webpage
from .calc import Ball, Box, Calc, CalcError, Eye, Label, Line, Part, Plot, Rod, Sheet, simple
from .config import ConfigError
from .daylight import Daylight, Dimmer, box_between
from .viewer import BACKGROUNDS, HOST, TYPING, Eyes, Lights, _rgb, place_gui, start_server

SWEEP_BUDGET = 0.012                      # 每輪最多花幾秒算圖表，滑桿才不會卡
SAME = "自動"
GRID = 24, 3                               # 貼圖切成幾列、幾欄
INK = ("#2F6FDE", "#E07A2F", "#2FA36B", "#9B59B6")
LIMIT = "#D64550"


def quat(axis, deg):
    a = np.array(axis, float)
    h = np.radians(deg) / 2
    return np.concatenate([[np.cos(h)], np.sin(h) * a / np.linalg.norm(a)])


def _align(d):
    """把 z 軸轉到 d 的四元數。"""
    d = d / np.linalg.norm(d)
    c = np.cross([0, 0, 1.0], d)
    if np.linalg.norm(c) < 1e-9:
        return np.array([1.0, 0, 0, 0]) if d[2] > 0 else np.array([0.0, 1, 0, 0])
    return quat(c, np.degrees(np.arctan2(np.linalg.norm(c), d[2])))


def draw(scene, name, s, M):
    """M＝1 mm 畫成多大；依模型大小決定，很小或很大的模型都看得到。"""
    if isinstance(s, Box):
        return scene.add_box(name, _rgb(s.color), tuple(v * M for v in s.size), position=np.array(s.at) * M, wxyz=quat(s.axis, s.deg), opacity=s.opacity)
    if isinstance(s, Rod):
        a, b = np.array(s.a, float) * M, np.array(s.b, float) * M
        n = np.linalg.norm(b - a)
        w = s.width * M
        return scene.add_box(name, _rgb(s.color), (w, w, max(n, 1e-6)), position=(a + b) / 2, wxyz=_align(b - a) if n > 1e-9 else (1, 0, 0, 0))
    if isinstance(s, Line):
        p = np.array(s.points, float) * M
        return scene.add_line_segments(name, np.stack([p[:-1], p[1:]], 1), _rgb(s.color), thickness=s.width, thickness_units="screen")
    if isinstance(s, Sheet):
        p = np.array(s.corners, float) * M
        f = np.array([[0, k, k + 1] for k in range(1, len(p) - 1)])
        return scene.add_mesh_simple(name, p.astype(np.float32), f.astype(np.uint32), color=_rgb(s.color), opacity=s.opacity, side="double", flat_shading=True)
    if isinstance(s, Ball):
        return scene.add_icosphere(name, s.r * M, _rgb(s.color), position=np.array(s.at) * M)
    return scene.add_label(name, s.text, position=np.array(s.at) * M)


def extent(shapes):
    """整個場景的範圍（mm），含粗細和半徑。"""
    pts = []
    for s in shapes:
        ends = {Box: lambda: [s.at], Rod: lambda: [s.a, s.b], Line: lambda: s.points, Sheet: lambda: s.corners, Ball: lambda: [s.at], Label: lambda: [s.at]}[type(s)]()
        r = {Box: lambda: np.linalg.norm(s.size) / 2, Rod: lambda: s.width / 2, Ball: lambda: s.r}.get(type(s), lambda: 0.0)()
        for q in ends:
            pts += [np.array(q, float) - r, np.array(q, float) + r]
    p = np.array(pts or [[0, 0, 0], [100, 100, 100]], float)
    return p.min(0), p.max(0)


def tiles(corners, cells):
    """光源沒有正對平面時，畫面是歪的四邊形，圖片也要跟著變形：切成小格，每格照投影的位置、方向和大小畫，拼起來就是那個形狀。

    corners：左下、右下、右上、左上。cells＝每格在圖片裡的 (左, 右, 上, 下)，0～1，上緣是 0。
    回傳每格的 (中心, 四元數, 寬, 高)。viser 的圖片：x 往右、y 往下。
    """
    P = np.array(corners, float)
    # 直線投影後還是直線：4 個角的權重（離光源的遠近）要讓 w0·P0 − w1·P1 + w2·P2 − w3·P3 = 0
    k = np.linalg.svd((np.hstack([P - P.mean(0), np.full((4, 1), np.abs(P - P.mean(0)).max())]) * [[1], [-1], [1], [-1]]).T)[2][-1]
    k = k / k.sum()
    u0, u1, top, low = np.array(cells, float).T

    def at(u, v):
        """圖片上的位置（v 由下往上）→ 平面上的點。"""
        b = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1) * k
        return b @ P / b.sum(1, keepdims=True)
    a, b, c, d = at(u0, 1 - low), at(u1, 1 - low), at(u1, 1 - top), at(u0, 1 - top)
    n = np.cross(P[1] - P[0], P[3] - P[0])
    n /= np.linalg.norm(n)
    x = (b + c - a - d) / 2
    w = np.linalg.norm(x, axis=1)
    x /= w[:, None]
    y = -np.cross(n, x)
    h = np.maximum(-((d - a) * y).sum(1), -((c - b) * y).sum(1))       # 兩側高度不同時取高的，格子之間才不會有縫
    q = Rotation.from_matrix(np.stack([x, y, np.cross(x, y)], 2)).as_quat()
    return list(zip((a + b + c + d) / 4, q[:, [3, 0, 1, 2]], w, h))


class Chart:
    """一張圖：拉一支滑桿時，一個數值怎麼變。只畫目前做得到的範圍；虛線＝合格界線，圓點＝現在。"""

    def __init__(self, page):
        self.page, self.c = page, page.c
        c, g = self.c, page.server.gui
        x0 = c.plots[0].x if c.plots else next(iter(c.inputs))
        alone = {p.y[0] for p in c.plots if len(p.y) == 1}
        self.plots = {p.title: p for p in c.plots}                             # 專案選的在前面，其他輸出也都能看
        self.plots.update({o.label: Plot(o.label, x0, [k]) for k, o in c.outputs.items() if k not in alone and o.label not in self.plots})
        self.key = self.job = self.span = self.now = None
        self.xs, self.ys = [], []
        self.pick = g.add_dropdown("數值", list(self.plots))
        self.axis = g.add_dropdown("橫軸", [SAME, *page.by_label], initial_value=SAME)
        self.gui = g.add_uplot(self._data(None), self._series(), title="", scales=self.scales((0, 1)), axes=self.axes(False), legend=uplot.Legend(show=False), aspect=1.4)
        self.text = g.add_markdown("")

    @property
    def plot(self):
        return self.plots[self.pick.value]

    @property
    def x(self):
        v = self.axis.value
        return self.plot.x if v == SAME else self.page.by_label[v]

    @property
    def lims(self):
        return [v for y in self.plot.y for v in (self.c.outputs[y].lo, self.c.outputs[y].hi) if v is not None]

    def axes(self, dark):
        ink, grid = ("#D5DAE1", "#4A505A") if dark else ("#333A44", "#DDE1E7")
        i = self.c.inputs[self.x]
        name = lambda label, unit: label + (f"（{unit}）" if unit else "")
        A = lambda label, size: uplot.Axis(stroke=ink, label=label, labelSize=18, size=size, grid=uplot.Axis_Grid(stroke=grid, width=1), ticks=uplot.Axis_Ticks(stroke=grid, width=1))
        return A(name(i.label, i.unit), 30), A(self.c.outputs[self.plot.y[0]].unit or " ", 52)

    @staticmethod
    def scales(y):
        return {"x": uplot.Scale(time=False), "y": uplot.Scale(range=tuple(map(float, y)))}      # 資料有空格（NaN）時 uPlot 算不出範圍，自己給

    def _series(self):
        ink = lambda k: INK[k % len(INK)]
        out = [uplot.Series(label=self.c.inputs[self.x].label)]
        out += [uplot.Series(label=self.c.outputs[y].label, stroke=ink(k), width=2, pxAlign=0) for k, y in enumerate(self.plot.y)]
        out += [uplot.Series(label="界線", stroke=LIMIT, width=1, dash=(6, 5)) for _ in self.lims]
        out += [uplot.Series(label="現在", stroke=ink(k), width=0, points=uplot.Series_Points(show=True, size=11, fill=ink(k), stroke="#FFFFFF", width=2)) for k in range(len(self.plot.y))]
        return tuple(out)

    def _data(self, now):
        """now＝(x 值, 結果)。目前位置插進曲線裡，圓點才會落在線上。"""
        n = len(self.plot.y)
        xs, ys = list(self.xs), [list(r) for r in self.ys]
        if now:
            k = int(np.searchsorted(xs, now[0]))
            if k < len(xs) and abs(xs[k] - now[0]) < 1e-9:
                xs.pop(k), ys.pop(k)
            xs.insert(k, now[0])
            ys.insert(k, [now[1][y] for y in self.plot.y])
        if not xs:
            xs, ys = [0.0, 1.0], [[np.nan] * n] * 2
        Y = np.array(ys, float)
        fin = Y[np.isfinite(Y)]
        lo, hi = (fin.min(), fin.max()) if len(fin) else (0, 0)
        pad = 0.6 * max(hi - lo, 1e-9)
        near = [v if lo - pad <= v <= hi + pad else np.nan for v in self.lims]      # 離太遠的界線不畫，免得曲線被壓扁
        rows = [np.array(xs), *Y.T, *(np.full(len(xs), v) for v in near)]
        lo, hi = np.nanmin([lo, *near]), np.nanmax([hi, *near])
        gap = 0.08 * (hi - lo) or max(abs(hi) * 0.01, 1.0)
        self.span = lo - gap, hi + gap
        for col in Y.T:
            rows.append(np.where(np.array(xs) == now[0], col, np.nan) if now else np.full(len(xs), np.nan))
        return tuple(r.astype(np.float64) for r in rows)

    def want(self, values):
        """看的東西、其他輸入或做得到的範圍有變才要重算曲線；只動橫軸那支滑桿時，曲線不變。"""
        x = self.x
        lo, hi = self.page.ends[x][:2]
        span = (lo, hi) if hi > lo else None
        key = (self.pick.value, x, span, self.page._others(x, values))
        if key != self.key:
            if self.key is None or self.key[:2] != key[:2]:
                self.xs, self.ys = [], []
                with self.page.server.atomic():
                    self.gui.data, self.gui.series, self.gui.axes = self._data(None), self._series(), self.axes(self.page.dark)
            self.key, self.job = key, (self.c.sweep(x, dict(values), span=span), [], [])

    def work(self, until) -> bool:
        """算到時間用完；整條算好才換上去。"""
        gen, xs, ys = self.job
        for v, r in gen:
            xs.append(v)
            ys.append([r[y] if r else np.nan for y in self.plot.y])
            if time.perf_counter() > until:
                return False
        self.xs, self.ys, self.job = xs, ys, None
        return True

    def show(self, values, result):
        data = self._data((values[self.x], result) if result else None)
        with self.page.server.atomic():
            self.gui.scales, self.gui.data = self.scales(self.span), data
        i, rows = self.c.inputs[self.x], []
        for k, y in enumerate(self.plot.y):
            o, col = self.c.outputs[y], np.array([r[k] for r in self.ys], float)
            if result and np.isfinite(col).any():
                rows.append(f"**{o.label}** {result[y]:.{o.digits}f} {o.unit}　範圍 {np.nanmin(col):.{o.digits}f}～{np.nanmax(col):.{o.digits}f}（{i.label} {self.xs[0]:g}～{self.xs[-1]:g}）")
        text = "\n\n".join([*rows, "● 目前　┄ 界線"])
        if text != self.text.content:
            self.text.content = text


class Page:
    def __init__(self, c: Calc, server, values=None):
        self.c, self.server, self.dark = c, server, False
        self.events: queue.Queue = queue.Queue()          # 介面執行緒只排事件，計算都在主迴圈
        self.base = c.run(c.defaults)
        self.start = c.resolve({**c.defaults, **(values or {})})
        self.by_label = {i.label if [j.label for j in c.inputs.values()].count(i.label) == 1 else f"{i.label}（{k}）": k for k, i in c.inputs.items() if not i.switch}
        self.nodes, self.seen, self.note = [], None, ""
        self.use, self.sun, self.stage = c.place.use, c.place.lit(), None      # 情境、光線、目前的擺設
        self.day, self.shade, self.blockers = None, None, None    # 算窗戶透光的模型（Daylight）；白天在背景調亮度的（Dimmer）；現在擋住窗戶的東西
        self.drawn = {}                                   # 情境裡畫出來的東西
        self.here = {}
        self.images, self.glows, self.inside = {}, {}, {}        # 貼圖的平面；它們發的光；在第一人稱裡的瀏覽器 → 哪個眼睛
        self.good, self.stop = dict(self.start), ""       # 上一組實體做得到的輸入；停在極限的原因
        self.ends, self.done, self.job = {}, {}, None     # 每支滑桿目前的 (下限, 上限, 原因, 原因)、是用哪組數字算的、正在算的
        self.asked = None                                 # 超過極限的輸入和時間；停止打字後才把滑桿改回來
        self.turn = list(c.inputs)                        # 輪流算，拖滑桿時每一支都輪得到
        if t := c.blocked(c.run(self.start)):
            raise ConfigError(f"這組數字實體做不到：{t}")
        self.cad = {}
        if c.parts:
            try:
                self.cad = c.cad()
            except (ConfigError, ImportError) as e:       # 沒有 CAD 檔也能用
                self.note = f"CAD 未載入，改用簡化外形：{e}"
                print(self.note, flush=True)
        self._build()
        self._bounds(self.start)                          # 先算好再顯示，不會出現拉不到的範圍
        self._background(_rgb(BACKGROUNDS["深灰"]))
        self._camera()
        self._add_cad()
        self._restage()
        cam = self.server.initial_camera
        cam.position = tuple(scenery.clear(self.stage, np.array(cam.position) / self.unit) * self.unit)

    def _build(self):
        g = self.server.gui
        put = lambda *e: (lambda _: self.events.put(e))
        if self.c.scenarios:
            b = g.add_button_group("情境", list(self.c.scenarios))
            b.on_click(lambda e: self.events.put(("scenario", (e.client, e.target.value))))
        self.lights = Lights(self.server, self.events, self.c.place, self.c.scenarios, self.use, self.sun)
        self.eyes = Eyes(self.server, [s.name for s in self.c.shapes(self.start, self.c.run(self.start)) if isinstance(s, Eye)] or ["正面"], self.events)
        self.sliders = {}
        groups = {}
        for k, i in self.c.inputs.items():
            groups.setdefault(i.group, []).append((k, i))
        for name, items in groups.items():
            with g.add_folder(name, expand_by_default=not all(i.settled for _, i in items)):
                for k, i in items:
                    if i.switch:
                        self.sliders[k] = g.add_checkbox(i.label, bool(self.start[k]), hint=i.note or None)
                        continue
                    self.sliders[k] = g.add_slider(f"{i.label}（{i.unit}）" if i.unit else i.label, float(i.lo), float(i.hi), float(i.tick), float(self.start[k]),
                                                   hint=f"預設 {i.value:g}" + (f"。{i.note}" if i.note else ""))
        g.add_button("重設").on_click(put("values", self.c.defaults))
        self.use_cad = g.add_checkbox("CAD 模型", bool(self.cad), disabled=not self.cad, visible=bool(self.c.parts))
        self.cad_note = g.add_markdown(f"ⓘ {self.note}".replace("\n", "\n\n") if self.note else "")
        self.status = g.add_markdown("")
        self.text = g.add_markdown("")
        keys = [k for k, o in self.c.outputs.items() if o.key]
        with g.add_folder("顯示項目", expand_by_default=False):
            b = g.add_button_group("快選", ["重點", "全部"] if keys else ["全部", "清除"])
            b.on_click(lambda e: self.events.put(("pick", {"重點": keys, "全部": list(self.c.outputs), "清除": []}[e.target.value])))
            self.picks = {k: g.add_checkbox(o.label, not keys or o.key, hint="。".join(t for t in (o.group, o.about) if t)) for k, o in self.c.outputs.items()}
        with g.add_folder("檔案", expand_by_default=False):
            g.add_button("存檔", hint="存在專案的 out 資料夾").on_click(put("save", None))
            g.add_button("下載").on_click(lambda e: self.events.put(("download", e.client)))
            up = g.add_upload_button("載入", mime_type="application/json")
            up.on_upload(lambda _: self.events.put(("load", (up.value.name, up.value.content))))
            self.file_note = g.add_markdown("")
        with g.add_folder("外觀", expand_by_default=False):
            place_gui(self.server, self.events)
            b = g.add_button_group("背景", list(BACKGROUNDS))
            b.on_click(lambda e: self.events.put(("background", _rgb(BACKGROUNDS[e.target.value]))))
            g.add_button(webpage.HELP)
        self.use_chart = g.add_checkbox("圖表", False, hint="數值隨滑桿的變化")
        self.panel = g.add_panel(visible=False)
        with self.panel.add_tab("圖表"):
            self.chart = Chart(self)
        self.panel.dock_left()
        self.panel.set_width(360)

    def _background(self, rgb):
        rgb = np.array(rgb, np.uint8)
        self.dark = bool(rgb @ [0.299, 0.587, 0.114] < 110)
        self.server.scene.set_background_image(np.broadcast_to(rgb, (4, 4, 3)).copy(), format="png")
        self.server.gui.configure_theme(control_width="medium", dark_mode=self.dark)
        self.chart.gui.axes = self.chart.axes(self.dark)

    def _add_cad(self):
        """每個 Part 一個座標框，裡面依顏色各一個網格和輪廓線；之後只移動座標框，不重送網格。"""
        self.frames, self.edges = {}, []
        for name, pieces in self.cad.items():
            self.frames[name] = self.server.scene.add_frame(f"/cad/{name}", show_axes=False, visible=False)
            groups = {}
            for color, v, f in pieces:
                groups.setdefault(color, []).append((v, f))
            for i, ((color, kind), Q) in enumerate(groups.items()):
                v, f, n, e = look.join([look.shade(v, f) for v, f in Q])
                see = self.c.parts[name].opacity
                look.add_mesh(self.server.scene, f"/cad/{name}/{i}", v * self.unit, f, n, _rgb(color), see, finish=kind, mm=v)
                self.edges.append(look.add_edges(self.server.scene, f"/cad/{name}/{i}_edge", e * self.unit, _rgb(color)))

    def _place(self, shapes):
        """擺好用得上的正式模型，回傳還要用簡化外形畫的。"""
        out, seen, why = [], set(), {}
        for s in shapes:
            if not isinstance(s, Part):
                out.append(s)
            elif not self.use_cad.value or s.name not in self.frames or s.why:
                out += s.instead
                if s.why and self.use_cad.value:
                    why.setdefault(s.why, []).append(self.c.parts[s.name].label or s.name)
            else:
                R, t = s.place()
                f = self.frames[s.name]
                f.position, f.wxyz = t * self.unit, quat(s.axis, s.deg)
                seen.add(s.name)
        for n, f in self.frames.items():
            if f.visible != (n in seen):
                f.visible = n in seen
        if not self.note:
            text = "".join(f"\n- {w}：{'、'.join(n)}" for w, n in why.items())
            text = f"ⓘ 簡化外形，模型待重建：\n{text}" if text else ""
            if text != self.cad_note.content:
                self.cad_note.content = text
        return out

    def _camera(self):
        shapes = self.c.shapes(self.c.defaults, self.base)
        box = [Box(tuple(hi - lo), tuple((lo + hi) / 2)) for s in shapes if isinstance(s, Part) and not s.instead and s.name in self.cad
               for R, t in [s.place()] for v in [np.concatenate([q[1] for q in self.cad[s.name]]) @ R.T + t] for lo, hi in [(v.min(0), v.max(0))]]
        lo, hi = self.reach = extent(simple(shapes) + box)
        d, size = np.array(self.c.view, float), 2.0
        self.unit = size / max(np.linalg.norm(hi - lo), 1e-6)
        lo, hi = lo * self.unit, hi * self.unit
        d /= np.linalg.norm(d)
        right = np.cross([0, 0, 1.0], d)
        mid = (lo + hi) / 2 + 0.2 * size * right / max(np.linalg.norm(right), 1e-6)       # 模型偏左，不被右邊的面板蓋住
        cam = self.server.initial_camera
        cam.fov = np.radians(38)
        cam.look_at, cam.position = tuple(mid), tuple(mid + 1.9 * size * d)

    # ---- 情境 ----
    def _restage(self):
        """擺上或收掉情境。道具避開預設位置的每個零件。"""
        for frame, _ in self.drawn.values():
            frame.remove()
        self.drawn, self.stage = {}, self._stage()
        if self.stage:
            self.drawn = scenery.add(self.server.scene, self.stage, self.unit)
        self._light()
        for e in self.edges:                              # 情境裡有影子和材質，不需要輪廓線
            e.visible = not self.stage
        self.seen = None                                  # 關燈時畫面要發光

    def _relight(self, sun):
        """只換光線：其他東西和視角都留著。"""
        if sun == self.sun:
            return
        self.sun = sun
        if self.stage:
            self.stage = self._stage()
            scenery.relight(self.server.scene, self.drawn, self.stage, self.unit)
        self._light()
        self.seen = None

    def _stage(self):
        if self.use != "none":
            shapes, busy = self.c.shapes(self.c.defaults, self.base), []
            for s in shapes:
                if isinstance(s, Part) and s.name in self.cad:
                    R, t = s.place()
                    busy += [((w := v @ R.T + t).min(0), w.max(0)) for _, v, _ in self.cad[s.name]]
                elif isinstance(s, (Box, Rod, Part)):
                    busy += [extent([q]) for q in simple([s]) if isinstance(q, (Box, Rod))]
            return scenery.of(self.c.place, self.use, *self.reach, self.c.view, self.sun, busy)
        return None

    def _light(self):
        if self.shade:
            self.shade.close()
            self.shade = None
        self.lights.show(self.use, self.sun)
        if not self.stage:
            return look.lights(self.server.scene, np.array(self.c.view, float))
        day, level = None, 1.0
        if self.stage.opening and scenery.is_day(self.sun):
            if self.day is None:
                join = lambda Q: (np.concatenate([v for _, v, _ in Q]), np.concatenate([np.asarray(f) + n for (_, _, f), n in zip(Q, np.cumsum([0, *(len(v) for _, v, _ in Q)]))]))
                self.day = Daylight(self.stage, {n: join(Q) for n, Q in self.cad.items() if Q})
                self.day.learn(self._tries())
            day = self.day
            level = day.level(day.share(*self.blockers)) if self.blockers else 1.0       # 先算好再點燈：晚上動過葉片，切回白天才不會閃一下
        dim = scenery.light(self.server.scene, self.stage, self.sun, self.unit, screen=any(isinstance(s, Sheet) and s.image for s in simple(self.c.shapes(self.c.defaults, self.base))), level=level)
        self.shade = Dimmer(day, dim, level) if day else None

    def _tries(self):
        """試哪些輸入，找窗戶最開的時候：每個輸入從頭到尾，其他用預設。"""
        for k, i in self.c.inputs.items():
            for x in (False, True) if i.switch else np.linspace(i.lo, i.hi, 7):
                v = self.c.resolve({**self.c.defaults, k: float(x)})
                try:
                    r = self.c.run(v)
                    if not self.c.blocked(r):
                        yield self._blocking(self.c.shapes(v, r))
                except CalcError:
                    continue

    def _blocking(self, shapes):
        """擋住窗戶的東西在哪（Daylight.share 的參數）。shapes：scene 回傳的。"""
        use = lambda s: isinstance(s, Part) and self.use_cad.value and s.name in self.cad and not s.why
        parts, shapes = [s for s in shapes if use(s)], simple([s for s in shapes if not use(s)])
        solid = [s for s in shapes if getattr(s, "opacity", None) is None or s.opacity > 0.5]
        boxes = [(s.at, Rotation.from_quat(np.roll(quat(s.axis, s.deg), -1)).as_matrix(), s.size) for s in solid if isinstance(s, Box)] + [box_between(s.a, s.b, s.width) for s in solid if isinstance(s, Rod)]
        return {s.name: (s.place()[1], quat(s.axis, s.deg)) for s in parts}, boxes, [s.corners for s in solid if isinstance(s, Sheet) and not s.image]

    def _eye(self, name):
        """(眼睛, 看哪裡, 視角)；離開是 None。"""
        if name in ("", "離開"):
            return None
        if e := self.here.get(name):
            return e.at, e.look, e.fov
        return *scenery.standing(self.stage, *self.reach, self.c.view, self.c.place.floor), scenery.FOV

    def _enter(self, client, name):
        eye = self._eye(name)
        if eye:
            self.inside[client.client_id] = name, np.array(eye[0], float)
        else:
            self.inside.pop(client.client_id, None)
        self.eyes.go(client, eye, self.unit)
        self.seen = None                                  # 眼睛那個點的球、視線要收起來或畫回來

    def _follow(self):
        """滑桿改了眼睛的位置：在第一人稱裡的人跟著移動，頭朝哪裡不變。"""
        on = self.server.get_clients()
        for k, (name, was) in list(self.inside.items()):
            if k not in on:
                self.inside.pop(k)
            elif (e := self.here.get(name)) and np.linalg.norm(np.array(e.at, float) - was) > 1e-6:
                now, cam = np.array(e.at, float), on[k].camera
                self.inside[k] = name, now
                cam.position = tuple(np.array(cam.position) + (now - was) * self.unit)       # look_at 會一起平移

    def _images(self, shapes):
        """貼圖的平面：圖只送一次，之後只改位置和大小。關燈時，它就是照亮房間的光。"""
        k = 0
        for s in shapes:
            if not (isinstance(s, Sheet) and s.image):
                continue
            old = self.images.get(k)
            if old is None or old[0] != s.image:
                if s.image == "sample":
                    a = scenery.sample()
                else:
                    try:
                        im = Image.open(self.c.path.parent / s.image).convert("RGB")
                    except OSError as e:
                        raise CalcError(f"Sheet 的 image 讀不到：{e}") from None
                    im.thumbnail((1600, 1600))
                    a = np.asarray(im)
                self._drop(k)
                (H, W), split = a.shape[:2], lambda n, m: [(int(u), min(int(v) + 1, n)) for e in [np.linspace(0, n, min(m, n) + 1).round()] for u, v in zip(e, e[1:])]
                cells = [(*x, *y) for y in split(H, GRID[0]) for x in split(W, GRID[1])]            # 每格多一個像素，中間不會有縫
                self.images[k] = old = s.image, a, np.array(cells) / (W, W, H, H), [
                    self.server.scene.add_image(f"/calc_image/{k}/{j}", a[t:b, l:r], 1.0, 1.0, format="jpeg", jpeg_quality=92, cast_shadow=False, receive_shadow=False) for j, (l, r, t, b) in enumerate(cells)]
            for f, (p, q, wide, tall) in zip(old[3], tiles(s.corners, old[2])):
                size = float(wide * self.unit), float(tall * self.unit)
                f.position, f.wxyz = p * self.unit, q
                if (f.render_width, f.render_height) != size:
                    f.render_width, f.render_height = size
            dark = self.sun == "off" and self.stage is not None
            state = (s.image, *np.round(s.corners, 3).ravel()) if dark else None
            if state != self.glows.get(k, (None,))[0]:
                self._shine(k)
                if dark:
                    self.glows[k] = state, scenery.screen_light(self.server.scene, self.stage, f"/lights/screen{k}", old[1], s.corners, self.unit)
            k += 1
        for i in [i for i in self.images if i >= k]:
            self._drop(i)

    def _shine(self, k):
        for light in self.glows.pop(k, (0, ()))[1]:
            light.remove()

    def _drop(self, k):
        self._shine(k)
        for f in self.images.pop(k, (0, 0, 0, ()))[3]:
            f.remove()

    def _near_eye(self, s):
        """在第一人稱時，輔助線不畫；眼睛那一點上的球、標籤和視線會擋在鏡頭前，也不畫。"""
        if self.inside and isinstance(s, Line) and s.guide:
            return True
        pts = {Ball: lambda: [s.at], Label: lambda: [s.at], Line: lambda: s.points}.get(type(s), list)()
        return any(np.linalg.norm(np.subtract(p, e)) < 60 for _, e in self.inside.values() for p in pts)

    # ---- 事件 ----
    def handle(self, kind, arg):
        try:
            if kind == "values":
                self._set(arg)
            elif kind == "pick":
                for k, b in self.picks.items():
                    b.value = k in arg
            elif kind == "background":
                self._background(arg)
            elif kind == "scene" and arg != self.use:
                self.use = arg
                self._restage()
            elif kind == "light":
                self._relight(scenery.switch(self.sun, **{arg[0]: arg[1]}))
            elif kind == "eye":
                self._enter(*arg)
            elif kind == "scenario":
                self._scenario(*arg)
            elif kind == "save":
                self.file_note.content = f"已存到 {self.c.save(self.values())}"
            elif kind == "download" and arg:
                arg.send_file_download(f"params_{self.c.path.stem}.json", self.c.dumps(self.values()).encode(), save_immediately=True)
                self.file_note.content = "已下載"
            elif kind == "load":
                v = self.c.read(arg[1], arg[0])
                if t := self.c.blocked(self.c.run(v)):
                    raise ConfigError(f"無法載入 {arg[0]}：{t}")
                self._set(v)
                self.file_note.content = f"已載入 {arg[0]}"
        except (ConfigError, CalcError, OSError) as e:
            self.file_note.content = f"⚠ {e}".replace("\n", "\n\n")

    def _scenario(self, client, name):
        s = self.c.scenarios[name]
        use, sun = s.scene or self.use, scenery.after(self.c.place, s, self.sun)
        if use == self.use:
            self._relight(sun)
        else:
            self.use, self.sun = use, sun
            self._restage()
        if s.values:
            to, why = self.c.reach(self.good, self.c.resolve({**self.good, **s.values}))      # 做不到就停在極限
            self._set(self.c.resolve(to))
            self.stop = why
        self._update(self.good)                           # 先更新，眼睛才在新的位置
        if client and s.eye is not None:                  # 沒寫 eye：留在原來的視角（在第一人稱裡開關燈）
            self._enter(client, s.eye)

    def values(self):
        return self.c.resolve({k: float(np.clip(s.value, self.c.inputs[k].lo, self.c.inputs[k].hi)) for k, s in self.sliders.items()})

    def _put(self, k, v):
        s = self.sliders[k]
        if self.c.inputs[k].switch:
            v = bool(v)
        else:
            self._span(s, min(s.min, v), max(s.max, v))
            v = float(v)
        if s.value != v:
            s.value = v

    def _set(self, values):
        with self.server.atomic():
            for k in self.sliders:
                self._put(k, values[k])
        self.good, self.stop, self.asked = dict(values), "", None

    # ---- 更新 ----
    def tick(self):
        while not self.events.empty():
            self.handle(*self.events.get_nowait())
        v = self._limit(self.values())
        for k in self.c.tied(v):                          # 不顯示，但值要跟著，開關打開時才會停在當下的值
            self._put(k, v[k])
        state = (tuple(v.values()), self.use_cad.value, tuple(b.value for b in self.picks.values()))
        if state != self.seen:
            self.seen = state
            self._update(v)
        if self.shade:
            self.shade.tick()
        self._bounds(v, time.perf_counter() + SWEEP_BUDGET)
        self._chart(v)

    def _chart(self, v):
        """沒打開就不算。"""
        c, on = self.chart, self.use_chart.value
        if self.panel.visible != on:
            self.panel.visible = on
        if on and c.x in self.c.tied(v):
            i = self.c.inputs[c.x]
            c.text.content, c.now = f"先開啟「{self.c.inputs[i.until].label}」", None
            return
        if not on or self.done.get(c.x) != self._others(c.x, v):      # 等橫軸的兩端算好
            return
        c.want(v)
        now = c.key, tuple(v.values())
        if (c.work(time.perf_counter() + SWEEP_BUDGET) if c.job else now != c.now):
            c.now = now
            c.show(v, self.result)

    @staticmethod
    def _span(s, lo, hi):
        if (s.min, s.max) != (lo, hi):
            s.min, s.max = float(lo), float(hi)

    def _others(self, k, v):
        tied = self.c.tied(v)
        return tuple(None if n in tied else u for n, u in v.items() if n != k)

    def _bounds(self, v, until=math.inf):
        """滑桿兩端設成目前走得到的範圍。自己那支的兩端只跟其他輸入有關，所以拖的時候不會變。"""
        tied = self.c.tied(v)
        for k in tied:
            self.done.pop(k, None)
            self.ends.pop(k, None)
            if self.sliders[k].visible:
                self.sliders[k].visible = False
        while time.perf_counter() < until:
            if not self.job:
                k = next((k for k in self.turn if k not in tied and self.done.get(k) != self._others(k, v)), None)
                if k is None:
                    return
                self.turn.remove(k)
                self.turn.append(k)
                self.job = k, self._others(k, v), self.c.travel(k, dict(v))
            k, key, gen = self.job
            try:
                next(gen)
            except StopIteration as e:
                self.job = None
                if k not in tied:
                    self.done[k], self.ends[k] = key, e.value
                    self._show_ends(k, v[k])

    def _show_ends(self, k, now):
        (lo, hi, a, b), s, i = self.ends[k], self.sliders[k], self.c.inputs[k]
        lo, hi = min(lo, now), max(hi, now)
        if i.switch:                                      # 開關不能切換時變灰，但仍看得到是開還是關
            if s.disabled != (hi == lo):
                s.disabled = hi == lo
            self._say()
            return
        if hi > lo:
            self._span(s, lo, hi)
        if s.visible != (hi > lo):                        # 完全不能動的不顯示，下面會說明
            s.visible = hi > lo
        hint = f"預設 {i.value:g}" + (f"。{i.note}" if i.note else "") + "".join(f"。{t} {u:g}：{w}" for t, u, w in (("下限", lo, a), ("上限", hi, b)) if w)
        if s.hint != hint:
            s.hint = hint
        self._say()

    def _say(self):
        """合格與否、哪些不能動。滑桿兩端的原因寫在滑桿的提示裡，不列出來。"""
        if not getattr(self, "result", None):
            return
        bad, name = self.c.problems(self.result), lambda k: self.c.inputs[k].label
        text = f"⛔ **已到極限**：{self.stop}\n\n" if self.stop else ""
        text += "✓ 合格" if not bad else f"⚠ **{len(bad)} 項超標**\n\n" + "\n".join(f"- {self.c.outputs[k].label} {t}" for k, t in bad.items())
        if stuck := [f"{name(k)}（{'；'.join(dict.fromkeys(w for w in (a, b) if w))}）" for k, (lo, hi, a, b) in self.ends.items() if not hi > lo]:
            text += "\n\n🔒 " + "；".join(stuck)
        if text != self.status.content:
            self.status.content = text

    def _limit(self, v):
        """滑桿兩端還沒更新完，或在數字框打了超過的數字：停在極限前的最後一格。"""
        if v == self.good:
            self.asked = None
            return v
        if self.asked and self.asked[0] == v:             # 已經算過停在哪
            if time.perf_counter() - self.asked[1] > TYPING:
                stop, self.asked = self.stop, None
                self._set(self.good)
                self.stop = stop
            return self.good
        tied = self.c.tied(v)
        moved = [k for k in v if v[k] != self.good[k] and k not in tied]
        if len(moved) == 1 and self.done.get(k := moved[0]) == self._others(k, v) and self.ends[k][0] <= v[k] <= self.ends[k][1]:
            self.good, self.stop = dict(v), ""            # 在已經算好的範圍內
            return v
        to, why = self.c.reach(self.good, v)
        if why:
            for k, i in self.c.inputs.items():         # 往做得到的那一側取整到滑桿的刻度
                if k in moved:
                    n = (to[k] - i.lo) / i.tick
                    to[k] = i.lo + i.tick * (math.floor(n + 1e-6) if v[k] > self.good[k] else math.ceil(n - 1e-6))
                    if (to[k] - self.good[k]) * (v[k] - self.good[k]) < 0:
                        to[k] = self.good[k]
            to = self.c.resolve(to)
            if self.c.stopped(to):
                to = self.good
            self.asked = dict(v), time.perf_counter()
            self.seen = None
        self.good, self.stop = dict(to), why
        return to

    def _update(self, v):
        try:
            self.result = self.c.run(v)
            shapes = self.c.shapes(v, self.result)
        except CalcError as e:                            # 3D 留在上一個做得到的樣子
            self.result, self.text.content = None, ""
            self.status.content = f"⚠ **無法計算**：{e}"
            return
        bad = self.c.problems(self.result)
        self._say()
        self.text.content = self._table(bad)
        self.here = {s.name: s for s in shapes if isinstance(s, Eye)}
        self._follow()
        shapes = [s for s in shapes if not isinstance(s, Eye)]
        with self.server.atomic():
            self.blockers = self._blocking(shapes)
            if self.shade:
                self.shade.want(*self.blockers)
            shapes = [s for s in self._place(shapes) if not self._near_eye(s)]
            self._images(shapes)
            nodes = [draw(self.server.scene, f"/calc/{n}", s, self.unit) for n, s in enumerate(s for s in shapes if not (isinstance(s, Sheet) and s.image))]
            for old in self.nodes[len(nodes):]:
                old.remove()
            self.nodes = nodes

    def _table(self, bad):
        """選了的參數；超出範圍的一定顯示。和預設不同時，後面註明差多少。"""
        show = [k for k in self.c.outputs if self.picks[k].value or k in bad]
        out, group = ["| 項目 | 數值 |\n|---|---|"], None
        for k in show:
            o = self.c.outputs[k]
            if o.group != group and len(show) > 10:           # 項目少就不分組
                out.append(f"| **{o.group}** | |")
            group = o.group
            d = round(self.result[k] - self.base[k], o.digits)
            out.append(f"| {'⚠ ' if k in bad else ''}{o.label} | {self.result[k]:.{o.digits}f} {o.unit}{f'（{d:+.{o.digits}f}）' if d else ''} |")
        return "\n".join(out) + ("\n\n（）與預設的差" if any("（+" in t or "（-" in t for t in out) else "") if show else ""

    def run(self):
        while True:
            self.tick()
            time.sleep(0.004 if self.job or self.chart.job else 0.015)


def open_page(c: Calc, port: int, values=None):
    server = start_server(port, c.title, webpage.KEYS)
    try:
        page = Page(c, server, values)
        page.tick()
        print(f"http://{HOST}:{port}  （Ctrl+C 結束）", flush=True)
        page.run()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
