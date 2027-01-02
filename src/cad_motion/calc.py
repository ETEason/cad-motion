"""滑桿計算頁的計算部分：讀專案的一個 Python 檔，檢查、計算、掃描、匯出參數。畫面在 calc_page.py。

專案檔要有：
    TITLE    標題
    INPUTS   {名稱: Input(標籤, 預設值, 下限, 上限, 單位, …)}
    OUTPUTS  {名稱: Output(標籤, 單位, …)}；lo、hi 是合格範圍，超出時標 ⚠；
             加 stop=True 代表實體做不到（行程到底、撞到），滑桿會停在那裡
    compute(p) → dict    p.名稱 取輸入值；要回傳 OUTPUTS 的每一項，可以多回傳給 scene 用的東西
可以有：
    PLOTS    [Plot(標題, x=輸入名稱, y=[輸出名稱])]
    scene(p, r) → [Box, Rod, Line, Sheet, Ball, Label, Part]    3D，mm；r.名稱 取 compute 的結果
    PARTS    {名稱: Cad(step=…, labels=[…])}    正式 CAD 模型，由 scene 回傳的 Part(名稱, …) 擺位置
    VIEW     (x, y, z) 從哪個方向看
    SCENE    Scene(use="room", light="day", floor=0)    使用情境（書桌或房間）
    SCENARIOS {名稱: Scenario(values={輸入: 數值}, light="off", eye="坐姿")}    一鍵切換

這裡只讀專案檔，不會改它。
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

from .config import ConfigError, Light, Look, Scene

SCHEMA = "cad-motion-params/1"


class CalcError(ValueError):
    """這組輸入算不出來。"""


# ---- 專案檔用的宣告 ----
@dataclass(frozen=True)
class Input:
    label: str
    value: float
    lo: float
    hi: float
    unit: str = ""
    step: float | None = None               # 省略＝範圍的 1/100 左右
    group: str = "輸入"
    note: str = ""                          # 出處，滑鼠停在滑桿上會顯示
    switch: bool = False                    # 開關（勾選）：值是 0 或 1，lo、hi 寫 0、1
    follow: str = ""                        # 跟著另一個輸入走、不顯示，直到 until 那個開關打開；打開的當下停在那時的值
    until: str = ""
    settled: bool = False                   # 已定案、平常不會動：整組都是時，那一組預設收起來

    @property
    def tick(self) -> float:
        if self.switch:
            return 1.0
        if self.step:
            return self.step
        raw = (self.hi - self.lo) / 100
        ten = 10 ** math.floor(math.log10(raw))
        return next(m * ten for m in (1, 2, 5, 10) if m * ten >= raw * 0.999)


@dataclass(frozen=True)
class Output:
    label: str
    unit: str = ""
    lo: float | None = None
    hi: float | None = None
    digits: int = 1
    group: str = "結果"
    note: str = ""                          # 超出範圍時顯示的原因
    stop: bool = False                      # lo、hi 是物理極限：實體過不去，滑桿停在極限
    about: str = ""                         # 說明這個數字是什麼；名稱寫短，細節放這裡，滑鼠停在勾選清單上會顯示
    key: bool = False                       # 重點：畫面上預設顯示；都沒標就全部顯示

    def problem(self, v: float) -> str:
        why = f"（{self.note}）" if self.note else ""
        if self.lo is not None and v < self.lo - 1e-9:
            return f"要 ≥ {self.lo:g}{why}"
        if self.hi is not None and v > self.hi + 1e-9:
            return f"要 ≤ {self.hi:g}{why}"
        return ""


@dataclass(frozen=True)
class Plot:
    title: str
    x: str
    y: list[str]


# ---- 簡化 3D（mm）----
@dataclass(frozen=True)
class Box:
    size: tuple
    at: tuple                               # 中心
    color: str = "#B8BCC2"
    axis: tuple = (1, 0, 0)
    deg: float = 0.0                        # 繞 axis 轉幾度（右手定則）
    opacity: float | None = None


@dataclass(frozen=True)
class Rod:
    a: tuple
    b: tuple
    width: float = 10.0
    color: str = "#B8BCC2"


@dataclass(frozen=True)
class Line:
    points: list
    color: str = "#333333"
    width: float = 3.0                      # 畫面上的像素
    guide: bool = False                     # 輔助線（光路、視線、外框）：現實裡看不到，第一人稱時不畫


@dataclass(frozen=True)
class Sheet:
    corners: list                           # 依序 3 個以上的點，凸多邊形
    color: str = "#FFFFFF"
    opacity: float | None = None
    image: str | None = None                # 貼一張圖（螢幕、投影畫面）：相對於計算檔的路徑，或 "sample"＝內建示範影像。
    #                                         corners 要是 4 點：左下、右下、右上、左上；四邊不平行時照投影變形


@dataclass(frozen=True)
class Ball:
    at: tuple
    r: float = 10.0
    color: str = "#2E7DD7"


@dataclass(frozen=True)
class Label:
    text: str
    at: tuple


@dataclass(frozen=True)
class Eye:
    """第一人稱的眼睛。scene 回傳它，位置就會跟著滑桿變；不畫出來。"""

    name: str
    at: tuple
    look: tuple                             # 進去時看哪裡
    fov: float = 65.0                       # 垂直視角（度）


@dataclass(frozen=True)
class Scenario:
    """一鍵切換：有寫的才換。"""

    values: dict = field(default_factory=dict)      # {輸入名稱: 數值}，其他輸入不變
    scene: str | None = None                # none、desk、room
    light: str | None = None                # day（白天、關燈）、day_on（白天開燈）、on（晚上開燈）、off（晚上關燈）
    eye: str | None = None                  # Eye 的名稱；""＝離開第一人稱
    sky: str | None = None                  # day、night：只換窗外的天色，室內燈不動；和 light 只能寫一個


# ---- 正式 CAD 模型 ----
@dataclass(frozen=True)
class Cad:
    """PARTS 的一項：CAD 檔裡一起移動的零件。檔案路徑從計算檔的資料夾算起。"""

    step: str | None = None                 # step、stl 剛好寫一個
    stl: str | None = None
    labels: tuple | list = ("*",)           # STEP 裡的零件名稱，可用 * ?
    color: str = "#B8BCC2"
    colors: dict = field(default_factory=dict)      # {零件名稱: 顏色}，由前往後第一個符合的算數
    opacity: float | None = None
    look: str = "plastic"                   # 質感：plastic、metal、wood、cloth、ceramic
    looks: dict = field(default_factory=dict)       # {零件名稱: 質感}，用法同 colors
    label: str = ""                         # 畫面上叫什麼；省略＝PARTS 的名稱
    scale: float = 1.0                      # 只給 stl：單位不是 mm 時


@dataclass(frozen=True)
class Part:
    """scene 用：把 PARTS 的一項從 CAD 檔裡的位置，先繞 about 轉 deg 度，再移動 shift。

    CAD 的形狀不會跟著滑桿變。尺寸改到這個零件時，why 寫原因，畫面就改畫 instead 並說明。
    """

    name: str
    deg: float = 0.0
    about: tuple = (0, 0, 0)
    axis: tuple = (1, 0, 0)                 # 右手定則
    shift: tuple = (0, 0, 0)
    instead: tuple | list = ()              # 簡化外形：沒有 CAD 檔、關掉 CAD，或 why 有寫時畫這個
    why: str = ""

    def place(self):
        """(R, t)：新位置＝R @ 舊位置 + t，mm。"""
        import numpy as np
        from scipy.spatial.transform import Rotation

        a = np.array(self.axis, float)
        R = Rotation.from_rotvec(a / np.linalg.norm(a) * math.radians(self.deg)).as_matrix()
        o = np.array(self.about, float)
        return R, o + np.array(self.shift, float) - R @ o


SHAPES = (Box, Rod, Line, Sheet, Ball, Label, Part, Eye)


def simple(shapes) -> list:
    """Part 全部換成簡化外形；Eye 不畫。"""
    return [q for s in shapes if not isinstance(s, Eye) for q in (s.instead if isinstance(s, Part) else [s])]


# ---- 載入 ----
def _num(v) -> bool:
    try:
        return not isinstance(v, bool) and math.isfinite(float(v))
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass
class Calc:
    path: Path
    title: str
    inputs: dict[str, Input]
    outputs: dict[str, Output]
    fn: object
    plots: list[Plot] = field(default_factory=list)
    scene_fn: object = None
    view: tuple = (1.0, 1.0, 0.5)
    parts: dict[str, Cad] = field(default_factory=dict)
    place: Scene = field(default_factory=Scene)
    scenarios: dict[str, Scenario] = field(default_factory=dict)

    @property
    def defaults(self) -> dict[str, float]:
        return self.resolve({k: float(i.value) for k, i in self.inputs.items()})

    def tied(self, values) -> set[str]:
        """目前跟著別的輸入走的（follow）。"""
        return {k for k, i in self.inputs.items() if i.follow and not values[i.until]}

    def resolve(self, values) -> dict[str, float]:
        """跟著走的輸入換成它跟的那個值。"""
        tied = self.tied(values)
        return {k: values[self.inputs[k].follow] if k in tied else v for k, v in values.items()} if tied else dict(values)

    def _call(self, fn, *a):
        try:
            return fn(*a)
        except Exception as e:                  # 專案的公式什麼錯都可能有，要指出是哪一行
            rows = [f.lineno for f in traceback.extract_tb(e.__traceback__) if Path(f.filename) == self.path]
            text = {"ZeroDivisionError": "除以 0", "math domain error": "超出數學函式的範圍（例如負數開根號）"}
            msg = text.get(type(e).__name__) or text.get(str(e)) or (str(e) if type(e) is ValueError else f"{type(e).__name__}：{e}")
            raise CalcError(f"{msg}（{self.path.name}{f' 第 {rows[-1]} 行' if rows else ''}）") from e

    def run(self, values: dict[str, float]) -> dict:
        """compute 的完整結果；OUTPUTS 的每一項都是有限的數字，否則 CalcError。"""
        r = self._call(self.fn, SimpleNamespace(**self.resolve(values)))
        if not isinstance(r, dict):
            raise CalcError("compute 要回傳 dict")
        if miss := [k for k in self.outputs if k not in r]:
            raise CalcError("compute 沒有回傳：" + "、".join(miss))
        if bad := [k for k in self.outputs if not _num(r[k])]:
            raise CalcError("不是有限的數字：" + "、".join(f"{k}＝{r[k]!r}" for k in bad))
        return {**r, **{k: float(r[k]) if abs(r[k]) > 1e-9 else 0.0 for k in self.outputs}}       # 很小的誤差不要顯示成 -0.0

    def shapes(self, values, result) -> list:
        if not self.scene_fn:
            return []
        out = list(self._call(self.scene_fn, SimpleNamespace(**self.resolve(values)), SimpleNamespace(**result)))
        if bad := [s for s in out if not isinstance(s, SHAPES)]:
            raise CalcError(f"scene 只能回傳 Box、Rod、Line、Sheet、Ball、Label、Part、Eye，不能是 {type(bad[0]).__name__}")
        used = [s.name for s in out if isinstance(s, Part)]
        if bad := [n for n in used if n not in self.parts]:
            raise CalcError(f"scene 用了 Part({bad[0]!r})，但 PARTS 沒有這一項")
        if len(set(used)) < len(used):
            raise CalcError(f"scene 裡 Part({next(n for n in used if used.count(n) > 1)!r}) 出現兩次")
        eyes = [s.name for s in out if isinstance(s, Eye)]
        if len(set(eyes)) < len(eyes):
            raise CalcError("scene 裡 Eye 的名稱不能重複")
        if bad := [s for s in simple(out) if isinstance(s, Sheet) and s.image and len(s.corners) != 4]:
            raise CalcError(f"Sheet 有 image（{bad[0].image}）時，corners 要剛好 4 點：左下、右下、右上、左上")
        if any(isinstance(q, Part) for q in simple(out)):
            raise CalcError("Part 的 instead 只能放簡化外形，不能再放 Part")
        return out

    def pieces(self) -> list:
        """PARTS 的每個實體（geometry.Piece），CAD 檔裡的位置，mm。快取在計算檔旁的 out/cache/。"""
        from .config import Source
        from .geometry import load_pieces

        src = {n: Source(**({"step": c.step, "labels": list(c.labels)} if c.step else {"stl": c.stl, "scale": c.scale})) for n, c in self.parts.items()}
        cfg = SimpleNamespace(_dir=self.path.parent, parts={n: SimpleNamespace(source=[s]) for n, s in src.items()})
        try:
            return load_pieces(cfg)
        except ConfigError as e:                # 錯誤訊息改成計算檔裡的寫法
            raise ConfigError(str(e).replace("parts.", "PARTS.").replace(".source.", ".")) from None

    def cad(self) -> dict[str, list]:
        """{PARTS 名稱: [((顏色, 質感), 頂點, 三角形)]}。"""
        from fnmatch import fnmatchcase

        out = {}
        for q in self.pieces():
            c = self.parts[q.part]
            out.setdefault(q.part, []).append((tuple(next((v for k, v in d.items() if fnmatchcase(q.label, k)), one) for d, one in ((c.colors, c.color), (c.looks, c.look))), q.v, q.f))
        return out

    def problems(self, result) -> dict[str, str]:
        return {k: t for k, o in self.outputs.items() if (t := o.problem(result[k]))}

    def blocked(self, result) -> str:
        """實體做不到的原因；做得到是空字串。"""
        return "；".join(f"{o.label} {t}" for k, o in self.outputs.items() if o.stop and (t := o.problem(result[k])))

    def stopped(self, values) -> str:
        """這組輸入做不到的原因：超過物理極限，或根本算不出來（例如三角形不成立）。做得到是空字串。"""
        try:
            return self.blocked(self.run(values))
        except CalcError as e:
            return f"算不出來：{e}"

    def reach(self, now: dict, want: dict):
        """從做得到的 now 往 want 走，碰到極限就停。回傳 (停在哪, 原因)；走得到時原因是空字串。"""
        at = lambda u: self.resolve({k: (want[k] if u > 0 else now[k]) if self.inputs[k].switch else now[k] + (want[k] - now[k]) * u for k in want})
        n = max(1, *(math.ceil(abs(want[k] - now[k]) / self.inputs[k].tick - 1e-9) for k in want))
        n, last = min(n, 200), 0.0
        for i in range(1, n + 1):
            u = i / n
            if t := self.stopped(at(u)):
                for _ in range(30):
                    mid = (last + u) / 2
                    if s := self.stopped(at(mid)):
                        u, t = mid, s
                    else:
                        last = mid
                return at(last), t
            last = u
        return want, ""

    def travel(self, x: str, values: dict, n: int = 100):
        """其他輸入不變時，x 從目前的值往兩邊走得到哪一格：(下限, 上限, 下限的原因, 上限的原因)。

        產生器，每算一點就 yield，讓畫面能分批做；結果是 return 的值。走得到 lo／hi 時原因是空字串。
        每邊先粗看 n 點，再找出是哪一格擋住的。
        """
        i, v = self.inputs[x], values[x]
        why = lambda u: self.stopped({**values, x: u})
        spot = lambda k: round(i.lo + k * i.tick, 10)
        here = (v - i.lo) / i.tick
        up = [spot(k) for k in range(math.floor(here + 1e-6) + 1, math.floor((i.hi - i.lo) / i.tick + 1e-6) + 1)]
        if not up or up[-1] < i.hi - 1e-9:
            up += [i.hi] if v < i.hi - 1e-9 else []
        down = [spot(k) for k in range(math.ceil(here - 1e-6) - 1, -1, -1)]
        out = []
        for path in (down, up):
            path = [v, *path]
            good, bad, reason, stride = 0, None, "", max(1, math.ceil((len(path) - 1) / n))
            for k in [*range(stride, len(path) - 1, stride), len(path) - 1][: None if len(path) > 1 else 0]:
                yield
                if t := why(path[k]):
                    bad, reason = k, t
                    break
                good = k
            while bad is not None and bad - good > 1:
                yield
                mid = (good + bad) // 2
                if t := why(path[mid]):
                    bad, reason = mid, t
                else:
                    good = mid
            out.append((path[good], reason))
        return out[0][0], out[1][0], out[0][1], out[1][1]

    def sweep(self, x: str, values, n: int = 61, span=None):
        """只改 x，其他輸入不變。逐點產生 (x 值, 結果)；算不出來的點結果是 None。span：(從, 到)，省略＝整個輸入範圍。"""
        lo, hi = span or (self.inputs[x].lo, self.inputs[x].hi)
        for v in (lo + (hi - lo) * k / (n - 1) for k in range(n)):
            try:
                yield v, self.run({**values, x: v})
            except CalcError:
                yield v, None

    # ---- 參數 JSON ----
    def params(self, values) -> dict:
        values = self.resolve(values)
        r = self.run(values)
        bad = self.problems(r)
        return {
            "schema": SCHEMA, "title": self.title, "calc": self.path.name, "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "inputs": {k: {"label": i.label, "value": values[k], "unit": i.unit, "default": i.value} for k, i in self.inputs.items()},
            "outputs": {k: {"label": o.label, "value": r[k], "unit": o.unit, "ok": k not in bad} | ({"problem": bad[k]} if k in bad else {})
                        for k, o in self.outputs.items()},
        }

    def dumps(self, values) -> str:
        return json.dumps(self.params(values), ensure_ascii=False, indent=2) + "\n"

    def save(self, values, path: Path | None = None) -> Path:
        """預設寫到專案檔旁的 out/，每次一個新檔，不覆蓋舊的。實體做不到的數字不匯出。"""
        if t := self.blocked(self.run(values)):
            raise ConfigError(f"這組數字實體做不到，沒有匯出：{t}")
        text = self.dumps(values)
        if path is None:
            folder = self.path.parent / "out"
            folder.mkdir(exist_ok=True)
            name = f"params_{self.path.stem}_{datetime.now():%Y%m%d_%H%M%S}"
            path = next(p for n in range(1000) if not (p := folder / f"{name}{f'_{n}' if n else ''}.json").exists())
        elif path.suffix.lower() != ".json":
            raise ConfigError(f"{path}：參數只能匯出成 .json")
        path.write_text(text, encoding="utf-8")
        return path

    def read(self, text: str | bytes, origin: str = "參數檔") -> dict[str, float]:
        """讀匯出的 JSON，或只有 {名稱: 數值} 的 JSON。沒寫到的用預設值。"""
        try:
            data = json.loads(text)
        except ValueError as e:
            raise ConfigError(f"{origin}：不是有效的 JSON：{e}") from None
        if isinstance(data, dict) and "schema" in data:
            if data["schema"] != SCHEMA:
                raise ConfigError(f"{origin}：格式是 {data['schema']!r}，這裡只認得 {SCHEMA!r}")
            data = data.get("inputs")
        if not isinstance(data, dict):
            raise ConfigError(f"{origin}：找不到輸入值")
        out, bad = {}, []
        for k, v in data.items():
            i = self.inputs.get(k)
            if i and isinstance(v, dict):
                if v.get("unit", i.unit) != i.unit:
                    bad.append(f"{k}：單位是 {v['unit']!r}，這一頁用 {i.unit!r}")
                    continue
                v = v.get("value")
            if not i:
                bad.append(f"{k}：這一頁沒有這個輸入")
            elif not _num(v):
                bad.append(f"{k}：不是數字（{v!r}）")
            elif not i.lo - 1e-9 <= float(v) <= i.hi + 1e-9:
                bad.append(f"{k}：{v:g} 超出範圍 {i.lo:g}～{i.hi:g}")
            else:
                out[k] = float(v)
        if bad:
            raise ConfigError(f"{origin} 有 {len(bad)} 個錯誤：\n  " + "\n  ".join(bad))
        return self.resolve({**self.defaults, **out})


def _problems(m) -> list[str]:
    out = []
    I, O = getattr(m, "INPUTS", None), getattr(m, "OUTPUTS", None)
    for name, d, cls in (("INPUTS", I, Input), ("OUTPUTS", O, Output)):
        if not isinstance(d, dict) or not d:
            out.append(f"{name}：要是 {{名稱: {cls.__name__}(…)}}，至少一項")
            continue
        for k, v in d.items():
            if not isinstance(v, cls):
                out.append(f"{name}.{k}：要用 {cls.__name__}(…)")
            elif not str(k).isidentifier():
                out.append(f"{name}.{k}：名稱要能當 Python 變數")
    if not callable(getattr(m, "compute", None)):
        out.append("compute：缺少這個函式")
    if out:
        return out
    for k, i in I.items():
        if not all(map(_num, (i.value, i.lo, i.hi))):
            out.append(f"INPUTS.{k}：預設值和範圍要是有限的數字")
        elif not i.lo < i.hi:
            out.append(f"INPUTS.{k}：下限 {i.lo:g} 要小於上限 {i.hi:g}")
        elif not i.lo <= i.value <= i.hi:
            out.append(f"INPUTS.{k}：預設值 {i.value:g} 不在 {i.lo:g}～{i.hi:g}")
        if i.step is not None and not (_num(i.step) and i.step > 0):
            out.append(f"INPUTS.{k}：step 要大於 0")
        if i.switch and ((i.lo, i.hi) != (0, 1) or i.value not in (0, 1)):
            out.append(f"INPUTS.{k}：switch=True 時，下限、上限要寫 0、1，預設值是 0 或 1")
        if bool(i.follow) != bool(i.until):
            out.append(f"INPUTS.{k}：follow 和 until 要一起寫")
        elif i.follow and (i.follow not in I or i.follow == k or I[i.follow].switch or I[i.follow].follow):
            out.append(f"INPUTS.{k}：follow＝{i.follow!r} 要是另一支一般的滑桿")
        elif i.follow and not (i.until in I and I[i.until].switch):
            out.append(f"INPUTS.{k}：until＝{i.until!r} 要是一個 switch=True 的輸入")
    for k, o in O.items():
        if o.lo is not None and o.hi is not None and o.lo > o.hi:
            out.append(f"OUTPUTS.{k}：lo 大於 hi")
        if o.stop and o.lo is None and o.hi is None:
            out.append(f"OUTPUTS.{k}：stop=True 要配 lo 或 hi")
    for n, p in enumerate(getattr(m, "PLOTS", [])):
        if not isinstance(p, Plot):
            out.append(f"PLOTS[{n}]：要用 Plot(…)")
            continue
        if p.x not in I:
            out.append(f"PLOTS[{n}]（{p.title}）：x＝{p.x!r} 不在 INPUTS")
        out += [f"PLOTS[{n}]（{p.title}）：y＝{y!r} 不在 OUTPUTS" for y in p.y if y not in O]
        if len({O[y].unit for y in p.y if y in O}) > 1:
            out.append(f"PLOTS[{n}]（{p.title}）：同一張圖的單位要相同")
        if not p.y:
            out.append(f"PLOTS[{n}]（{p.title}）：y 至少一項")
    parts = getattr(m, "PARTS", {})
    if not isinstance(parts, dict):
        return [*out, "PARTS：要是 {名稱: Cad(…)}"]
    for k, c in parts.items():
        if not isinstance(c, Cad):
            out.append(f"PARTS.{k}：要用 Cad(…)")
        elif (c.step is None) == (c.stl is None):
            out.append(f"PARTS.{k}：step 和 stl 要剛好寫一個")
        elif isinstance(c.labels, str) or not c.labels:
            out.append(f"PARTS.{k}：labels 要是名稱的清單，例如 [\"Arm *\"]")
        elif c.step and c.scale != 1:
            out.append(f"PARTS.{k}：step 檔有單位，不能寫 scale")
        elif bad := {c.look, *c.looks.values()} - set(get_args(Look)):
            out.append(f"PARTS.{k}：不認得質感 {'、'.join(map(str, bad))}；有 {'、'.join(get_args(Look))}")
    place, cases = getattr(m, "SCENE", None), getattr(m, "SCENARIOS", {})
    if place is not None and not isinstance(place, Scene):
        out.append("SCENE：要用 Scene(…)")
    elif place and place.models:
        out.append("SCENE.models：計算頁的家具寫在 PARTS，再由 scene 回傳 Part")
    if not isinstance(cases, dict):
        return [*out, "SCENARIOS：要是 {名稱: Scenario(…)}"]
    for k, s in cases.items():
        if not isinstance(s, Scenario):
            out.append(f"SCENARIOS.{k}：要用 Scenario(…)")
            continue
        out += [f"SCENARIOS.{k}.{n}：不認得 {v!r}" for n, v, ok in (("scene", s.scene, ("none", "desk", "room")), ("light", s.light, get_args(Light)), ("sky", s.sky, ("day", "night"))) if v is not None and v not in ok]
        if s.sky and s.light:
            out.append(f"SCENARIOS.{k}：sky 和 light 只能寫一個")
        for n, v in s.values.items():
            if n not in I:
                out.append(f"SCENARIOS.{k}.values：沒有輸入「{n}」")
            elif not _num(v) or not I[n].lo <= v <= I[n].hi:
                out.append(f"SCENARIOS.{k}.values.{n}：{v!r} 要在 {I[n].lo:g}～{I[n].hi:g}")
    return out


def load_calc(path: str | Path) -> Calc:
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigError(f"找不到 {path}")
    if path.suffix != ".py":
        raise ConfigError(f"{path.name}：計算頁要給 Python 檔")
    spec = importlib.util.spec_from_file_location(f"_calc_{path.stem}", path)
    m = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True       # 不在專案裡留 __pycache__
    sys.path.insert(0, str(path.parent))
    sys.modules[spec.name] = m
    try:
        spec.loader.exec_module(m)
    except Exception as e:
        rows = [f.lineno for f in traceback.extract_tb(e.__traceback__) if Path(f.filename) == path]
        line = e.lineno if isinstance(e, SyntaxError) else rows[-1] if rows else "?"
        raise ConfigError(f"{path.name} 第 {line} 行：{type(e).__name__}：{e}") from None
    finally:
        sys.path.remove(str(path.parent))
        sys.dont_write_bytecode = keep
    if bad := _problems(m):
        raise ConfigError(f"{path.name} 有 {len(bad)} 個錯誤：\n  " + "\n  ".join(bad))
    c = Calc(path, getattr(m, "TITLE", path.stem), m.INPUTS, m.OUTPUTS, m.compute, list(getattr(m, "PLOTS", [])),
             getattr(m, "scene", None), tuple(getattr(m, "VIEW", (1.0, 1.0, 0.5))), dict(getattr(m, "PARTS", {})), getattr(m, "SCENE", None) or Scene(), dict(getattr(m, "SCENARIOS", {})))
    try:
        eyes = [s.name for s in c.shapes(c.defaults, c.run(c.defaults)) if isinstance(s, Eye)]
        if bad := [f"SCENARIOS.{k}.eye：scene 沒有回傳 Eye「{s.eye}」；有的是 {'、'.join(eyes) or '（沒有）'}" for k, s in c.scenarios.items() if s.eye and s.eye not in eyes]:
            raise ConfigError(f"{path.name} 有 {len(bad)} 個錯誤：\n  " + "\n  ".join(bad))
    except CalcError as e:
        raise ConfigError(f"{path.name}：用預設值就算不出來：{e}") from None
    if t := c.blocked(c.run(c.defaults)):
        raise ConfigError(f"{path.name}：預設值就超出物理極限：{t}")
    return c


def table(c: Calc, values) -> str:
    """命令列用的文字表。"""
    values = c.resolve(values)
    r = c.run(values)
    bad = c.problems(r)
    rows = [f"{i.label}\t{values[k]:g} {i.unit}" for k, i in c.inputs.items()] + ["----"]
    rows += [f"{o.label}\t{r[k]:.{o.digits}f} {o.unit}" + (f"\t{'⛔ 實體做不到，' if o.stop else '⚠ '}{bad[k]}" if k in bad else "") for k, o in c.outputs.items()]
    return "\n".join(rows)
