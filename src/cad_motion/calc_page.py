"""滑桿計算頁的畫面：右邊滑桿和數值、左邊圖表、中間 3D（正式 CAD 模型或簡化外形）。計算在 calc.py。"""

from __future__ import annotations

import math
import queue
import time

import numpy as np
from viser import uplot

from .calc import Ball, Box, Calc, CalcError, Label, Line, Part, Rod, Sheet, simple
from .config import ConfigError
from .viewer import BACKGROUNDS, HOST, _rgb, start_server

SWEEP_BUDGET = 0.012                      # 每輪最多花幾秒算圖表，滑桿才不會卡
SAME = "照設定"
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


class Chart:
    """一張圖：曲線、合格界線（虛線）、目前位置（圓點）。"""

    def __init__(self, page, plot):
        self.page, self.plot, self.c = page, plot, page.c
        self.key = self.job = self.shown = None
        self.xs, self.ys = [], []
        self.lims = [(y, side, v) for y in plot.y for side, v in (("下限", self.c.outputs[y].lo), ("上限", self.c.outputs[y].hi)) if v is not None]
        self.gui = page.server.gui.add_uplot(self._data(None), self._series(), title=plot.title, scales=self.scales((0, 1)),
                                             axes=self.axes(False), legend=uplot.Legend(show=True), aspect=1.75)

    @property
    def x(self):
        v = self.page.axis.value
        return self.plot.x if v == SAME else self.page.by_label[v]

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
        out = [uplot.Series(label=self.c.inputs[self.x].label)]
        out += [uplot.Series(label=self.c.outputs[y].label, stroke=INK[k % 4], width=2, pxAlign=0) for k, y in enumerate(self.plot.y)]
        out += [uplot.Series(label=self.c.outputs[y].label + side, stroke=LIMIT, width=1, dash=(6, 5)) for y, side, _ in self.lims]
        out += [uplot.Series(label="目前" if len(self.plot.y) == 1 else f"目前 {self.c.outputs[y].label}", stroke=INK[k % 4], width=0,
                             points=uplot.Series_Points(show=True, size=11, fill=INK[k % 4], stroke="#FFFFFF", width=2)) for k, y in enumerate(self.plot.y)]
        return tuple(out)

    def _data(self, now):
        """now＝(x 值, 結果)。目前位置插進曲線裡，圓點才會落在線上。"""
        xs, ys = list(self.xs), [list(r) for r in self.ys]
        if now:
            k = int(np.searchsorted(xs, now[0]))
            if k < len(xs) and abs(xs[k] - now[0]) < 1e-9:
                xs.pop(k), ys.pop(k)
            xs.insert(k, now[0])
            ys.insert(k, [now[1][y] for y in self.plot.y])
        if not xs:
            xs, ys = [0.0, 1.0], [[np.nan] * len(self.plot.y)] * 2
        Y = np.array(ys, float)
        fin = Y[np.isfinite(Y)]
        lo, hi = (fin.min(), fin.max()) if len(fin) else (0, 0)
        pad = 0.6 * max(hi - lo, 1e-9)
        rows = [np.array(xs), *Y.T]
        near = [v if lo - pad <= v <= hi + pad else np.nan for _, _, v in self.lims]      # 離太遠的界線不畫，免得曲線被壓扁
        rows += [np.full(len(xs), v) for v in near]
        lo, hi = np.nanmin([lo, *near]), np.nanmax([hi, *near])
        gap = 0.08 * (hi - lo) or max(abs(hi) * 0.01, 1.0)
        self.span = lo - gap, hi + gap
        for col in Y.T:
            rows.append(np.where(np.array(xs) == now[0], col, np.nan) if now else np.full(len(xs), np.nan))
        return tuple(r.astype(np.float64) for r in rows)

    def want(self, values):
        """其他輸入有變才要重算曲線；只動橫軸那支滑桿時，曲線不變。"""
        key = (self.x, tuple(v for k, v in values.items() if k != self.x))
        if key != self.key:
            if self.key and self.key[0] != self.x:
                self.gui.series, self.gui.axes = self._series(), self.axes(self.page.dark)
            self.key, self.job = key, (self.c.sweep(self.x, dict(values)), [], [])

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
            if self.span != self.shown:
                self.shown, self.gui.scales = self.span, self.scales(self.span)
            self.gui.data = data


class Page:
    def __init__(self, c: Calc, server, values=None):
        self.c, self.server, self.dark = c, server, False
        self.events: queue.Queue = queue.Queue()          # 介面執行緒只排事件，計算都在主迴圈
        self.base = c.run(c.defaults)
        self.start = {**c.defaults, **(values or {})}
        self.by_label = {i.label if [j.label for j in c.inputs.values()].count(i.label) == 1 else f"{i.label}（{k}）": k for k, i in c.inputs.items()}
        self.nodes, self.seen, self.note = [], None, ""
        self.good, self.stop = dict(c.defaults), ""       # 上一組實體做得到的輸入；停在極限的原因
        if t := c.blocked(c.run(self.start)):
            raise ConfigError(f"這組數字實體做不到：{t}")
        self.cad = {}
        if c.parts:
            try:
                self.cad = c.cad()
            except (ConfigError, ImportError) as e:       # 沒有 CAD 檔也能用
                self.note = f"沒有載入正式 CAD 模型，用簡化外形：{e}"
                print(self.note, flush=True)
        self._build()
        self._background(_rgb(BACKGROUNDS["淺灰"]))
        self._camera()
        self._add_cad()

    def _build(self):
        g = self.server.gui
        put = lambda *e: (lambda _: self.events.put(e))
        self.sliders = {}
        groups = {}
        for k, i in self.c.inputs.items():
            groups.setdefault(i.group, []).append((k, i))
        for name, items in groups.items():
            with g.add_folder(name):
                for k, i in items:
                    self.sliders[k] = g.add_slider(f"{i.label}（{i.unit}）" if i.unit else i.label, float(i.lo), float(i.hi), float(i.tick), float(self.start[k]),
                                                   hint=f"預設 {i.value:g}" + (f"。{i.note}" if i.note else ""))
        g.add_button("全部回到預設值").on_click(put("values", self.c.defaults))
        self.use_cad = g.add_checkbox("正式 CAD 模型", bool(self.cad), disabled=not self.cad, visible=bool(self.c.parts))
        self.cad_note = g.add_markdown(f"ⓘ {self.note}".replace("\n", "\n\n") if self.note else "")
        self.status = g.add_markdown("")
        self.text = g.add_markdown("")
        with g.add_folder("參數檔"):
            g.add_button("匯出 JSON（存在專案的 out/）").on_click(put("save", None))
            g.add_button("下載 JSON 到瀏覽器").on_click(lambda e: self.events.put(("download", e.client)))
            up = g.add_upload_button("載入 JSON", mime_type="application/json")
            up.on_upload(lambda _: self.events.put(("load", (up.value.name, up.value.content))))
            self.file_note = g.add_markdown("")
        with g.add_folder("畫面", expand_by_default=False):
            b = g.add_button_group("背景", list(BACKGROUNDS))
            b.on_click(lambda e: self.events.put(("background", _rgb(BACKGROUNDS[e.target.value]))))
        self.charts = []
        if self.c.plots:
            panel = g.add_panel()
            with panel.add_tab("圖表"):
                self.axis = g.add_dropdown("橫軸", [SAME, *self.by_label], initial_value=SAME)
                self.charts = [Chart(self, p) for p in self.c.plots]
            panel.dock_left()
            panel.set_width(360)

    def _background(self, rgb):
        rgb = np.array(rgb, np.uint8)
        self.dark = bool(rgb @ [0.299, 0.587, 0.114] < 110)
        self.server.scene.set_background_image(np.broadcast_to(rgb, (4, 4, 3)).copy(), format="png")
        self.server.gui.configure_theme(control_width="medium", dark_mode=self.dark)
        for c in self.charts:
            c.gui.axes = c.axes(self.dark)

    def _add_cad(self):
        """每個 Part 一個座標框，裡面依顏色各一個網格；之後只移動座標框，不重送網格。"""
        self.frames = {}
        for name, pieces in self.cad.items():
            self.frames[name] = self.server.scene.add_frame(f"/cad/{name}", show_axes=False, visible=False)
            groups = {}
            for color, v, f in pieces:
                groups.setdefault(color, []).append((v, f))
            for i, (color, Q) in enumerate(groups.items()):
                start = np.cumsum([0, *(len(v) for v, _ in Q)])
                self.server.scene.add_mesh_simple(f"/cad/{name}/{i}", (np.concatenate([v for v, _ in Q]) * self.unit).astype(np.float32),
                                                  np.concatenate([f + n for (_, f), n in zip(Q, start)]).astype(np.uint32), color=_rgb(color), opacity=self.c.parts[name].opacity)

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
            text = f"ⓘ 這些零件改畫簡化外形，正式模型要重建才會跟著變：\n{text}" if text else ""
            if text != self.cad_note.content:
                self.cad_note.content = text
        return out

    def _camera(self):
        shapes = self.c.shapes(self.c.defaults, self.base)
        box = [Box(tuple(hi - lo), tuple((lo + hi) / 2)) for s in shapes if isinstance(s, Part) and not s.instead and s.name in self.cad
               for R, t in [s.place()] for v in [np.concatenate([q[1] for q in self.cad[s.name]]) @ R.T + t] for lo, hi in [(v.min(0), v.max(0))]]
        lo, hi = extent(simple(shapes) + box)
        d, size = np.array(self.c.view, float), 2.0
        self.unit = size / max(np.linalg.norm(hi - lo), 1e-6)
        lo, hi = lo * self.unit, hi * self.unit
        d /= np.linalg.norm(d)
        right = np.cross([0, 0, 1.0], d)
        mid = (lo + hi) / 2 + 0.2 * size * right / max(np.linalg.norm(right), 1e-6)       # 模型偏左，不被右邊的面板蓋住
        cam = self.server.initial_camera
        cam.fov = np.radians(38)
        cam.look_at, cam.position = tuple(mid), tuple(mid + 1.9 * size * d)

    # ---- 事件 ----
    def handle(self, kind, arg):
        try:
            if kind == "values":
                self._set(arg)
            elif kind == "background":
                self._background(arg)
            elif kind == "save":
                self.file_note.content = f"已存成 {self.c.save(self.values())}"
            elif kind == "download" and arg:
                arg.send_file_download(f"params_{self.c.path.stem}.json", self.c.dumps(self.values()).encode(), save_immediately=True)
                self.file_note.content = "已送到瀏覽器的下載資料夾"
            elif kind == "load":
                v = self.c.read(arg[1], arg[0])
                if t := self.c.blocked(self.c.run(v)):
                    raise ConfigError(f"{arg[0]} 的數字實體做不到，沒有載入：{t}")
                self._set(v)
                self.file_note.content = f"已載入 {arg[0]}"
        except (ConfigError, CalcError, OSError) as e:
            self.file_note.content = f"⚠ {e}".replace("\n", "\n\n")

    def values(self):
        return {k: float(np.clip(s.value, self.c.inputs[k].lo, self.c.inputs[k].hi)) for k, s in self.sliders.items()}

    def _set(self, values):
        with self.server.atomic():
            for k, s in self.sliders.items():
                s.value = float(values[k])
        self.good, self.stop = dict(values), ""

    # ---- 更新 ----
    def tick(self):
        while not self.events.empty():
            self.handle(*self.events.get_nowait())
        v = self._limit(self.values())
        state = (tuple(v.values()), self.charts and self.axis.value, self.use_cad.value)
        if state != self.seen:
            self.seen = state
            self._update(v)
            for c in self.charts:
                c.want(v)
                if not c.job:
                    c.show(v, self.result)
        until = time.perf_counter() + SWEEP_BUDGET
        for c in self.charts:
            if c.job and time.perf_counter() < until and c.work(until):
                c.show(v, self.result)

    def _limit(self, v):
        """滑桿拉過物理極限時，停在極限前的最後一格。"""
        if v == self.good:
            return v
        to, why = self.c.reach(self.good, v)
        if why:
            for k, i in self.c.inputs.items():         # 往做得到的那一側取整到滑桿的刻度
                if v[k] != self.good[k]:
                    n = (to[k] - i.lo) / i.tick
                    to[k] = i.lo + i.tick * (math.floor(n + 1e-6) if v[k] > self.good[k] else math.ceil(n - 1e-6))
                    if (to[k] - self.good[k]) * (v[k] - self.good[k]) < 0:
                        to[k] = self.good[k]
            if self.c.blocked(self.c.run(to)):
                to = self.good
            self._set(to)
            self.seen = None
        self.good, self.stop = dict(to), why
        return to

    def _update(self, v):
        try:
            self.result = self.c.run(v)
            shapes = self.c.shapes(v, self.result)
        except CalcError as e:                            # 3D 留在上一個做得到的樣子
            self.result, self.text.content = None, ""
            self.status.content = f"⚠ **這組數字算不出來**：{e}"
            return
        bad = self.c.problems(self.result)
        stop = f"⛔ **到物理極限了，實體過不去**：{self.stop}\n\n" if self.stop else ""
        self.status.content = stop + ("✓ 全部在合格範圍內" if not bad else f"⚠ **{len(bad)} 項超出範圍**\n\n" + "\n".join(f"- {self.c.outputs[k].label} {t}" for k, t in bad.items()))
        self.text.content = self._table(bad)
        with self.server.atomic():
            nodes = [draw(self.server.scene, f"/calc/{n}", s, self.unit) for n, s in enumerate(self._place(shapes))]
            for old in self.nodes[len(nodes):]:
                old.remove()
            self.nodes = nodes

    def _table(self, bad):
        out, group = ["| 項目 | 數值 | 和預設差 |\n|---|---|---|"], None
        for k, o in self.c.outputs.items():
            if o.group != group:
                group = o.group
                out.append(f"| **{group}** | | |")
            d = round(self.result[k] - self.base[k], o.digits)
            out.append(f"| {'⚠ ' if k in bad else ''}{o.label} | {self.result[k]:.{o.digits}f} {o.unit} | {f'{d:+.{o.digits}f}' if d else '—'} |")
        return "\n".join(out)

    def run(self):
        while True:
            self.tick()
            time.sleep(0.004 if any(c.job for c in self.charts) else 0.015)


def open_page(c: Calc, port: int, values=None):
    server = start_server(port, c.title)
    try:
        page = Page(c, server, values)
        page.tick()
        print(f"http://{HOST}:{port}  （Ctrl+C 結束）", flush=True)
        page.run()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
