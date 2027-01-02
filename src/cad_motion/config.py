"""讀取並檢查 mechanism.toml。錯誤訊息要指出哪個零件、哪個欄位。"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

Vec3 = tuple[float, float, float]
Range = tuple[float, float]
Basis = Literal["measured", "catalog", "assumed"]
Look = Literal["plastic", "metal", "wood", "cloth", "ceramic", "wall"]          # 質感，只影響顯示


class ConfigError(ValueError):
    """設定檔有錯。訊息逐行列出位置和原因。"""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Value(_Strict):
    """帶來源的數值。只寫數字時視為假設值。"""

    value: float = Field(ge=0)
    basis: Basis = "assumed"
    note: str = ""


Sourced = Annotated[Value, BeforeValidator(lambda v: {"value": v} if isinstance(v, (int, float)) else v)]


class Mass(_Strict):
    kg: float = Field(gt=0)
    basis: Basis = "assumed"
    note: str = ""


class Density(_Strict):
    g_cm3: float = Field(gt=0)
    basis: Basis = "assumed"
    note: str = ""


class Source(_Strict):
    """CAD 檔案，路徑相對於設定檔。step 或 stl 寫一個；labels 是 STEP 裡的零件名稱，可用 * 和 ?。

    檔案的座標不是參考姿勢時，用 rotate（依序繞世界 X、Y、Z 轉幾度）再 move（mm）擺到位。
    """

    step: str | None = None
    stl: str | None = None
    labels: list[str] = Field(["*"], min_length=1)
    scale: float = Field(1.0, gt=0)            # STL 沒有單位；不是 mm 時寫換算倍數（吋＝25.4）
    rotate: Vec3 = (0, 0, 0)
    move: Vec3 = (0, 0, 0)

    @property
    def file(self) -> str:
        return self.step or self.stl

    @model_validator(mode="after")
    def _one(self):
        if (self.step is None) == (self.stl is None):
            raise ValueError("step 和 stl 要剛好寫一個")
        if self.stl and "labels" in self.model_fields_set:
            raise ValueError("stl 只有一個零件，不能寫 labels")
        if self.step and self.scale != 1:
            raise ValueError("step 檔有單位，不能寫 scale")
        return self


Sources = Annotated[list[Source], BeforeValidator(lambda v: v if isinstance(v, list) else [v])]


class Material(_Strict):
    """依 CAD 零件名稱給重量或顏色，跨所有零件有效；由上往下，第一個符合的算數。"""

    labels: list[str] = Field(min_length=1)
    g_cm3: float | None = Field(None, gt=0)
    kg_each: float | None = Field(None, gt=0)  # 每個實體的重量（CAD 畫成實心、實際是空心時用）
    color: str | None = Field(None, pattern=r"^#[0-9A-Fa-f]{6}$")
    look: Look | None = None
    basis: Basis = "assumed"
    note: str = ""

    @model_validator(mode="after")
    def _some(self):
        if self.g_cm3 and self.kg_each:
            raise ValueError("g_cm3 和 kg_each 只能寫一個")
        if not (self.g_cm3 or self.kg_each or self.color or self.look):
            raise ValueError("要寫 g_cm3、kg_each、color 或 look")
        return self


class Shape(_Strict):
    """box = 三邊全長；cylinder = [半徑, 長]。axis 是形狀的 Z 軸朝向。

    碰撞還可以用凸塊：points = 頂點；hull = CAD 零件名稱，每個實體一塊凸包。
    凹形零件寫好幾塊：hull 加 within = [[小角], [大角]]（世界座標），只取方框裡那一段。
    """

    box: Vec3 | None = None
    cylinder: tuple[float, float] | None = None
    points: list[Vec3] | None = Field(None, min_length=4)
    hull: list[str] | None = Field(None, min_length=1)
    within: tuple[Vec3, Vec3] | None = None
    at: Vec3 | None = None
    axis: Vec3 = (0, 0, 1)

    @model_validator(mode="after")
    def _one(self):
        kinds = [k for k in ("box", "cylinder", "points", "hull") if getattr(self, k) is not None]
        if len(kinds) != 1:
            raise ValueError("box、cylinder、points、hull 要剛好寫一個")
        if kinds[0] in ("box", "cylinder"):
            if self.at is None:
                raise ValueError(f"{kinds[0]} 必須有 at（中心位置）")
            if min(getattr(self, kinds[0])) <= 0:
                raise ValueError(f"{kinds[0]} 的尺寸要大於 0")
        elif {"at", "axis"} & self.model_fields_set:
            raise ValueError(f"{kinds[0]} 直接用世界座標，不能寫 at 或 axis")
        if self.within and (self.hull is None or any(a >= b for a, b in zip(*self.within))):
            raise ValueError("within 只能配 hull，而且寫成 [[小 x, 小 y, 小 z], [大 x, 大 y, 大 z]]")
        if not any(self.axis):
            raise ValueError("axis 不可以是零向量")
        return self


class Part(_Strict):
    fixed: bool = False
    source: Sources = []
    mass: Mass | None = None
    density: Density | None = None
    com: Vec3 | None = None
    color: str = Field("#8AA4C8", pattern=r"^#[0-9A-Fa-f]{6}$")
    look: Look = "plastic"
    visual: list[Shape] = []
    collision: list[Shape] = []

    @model_validator(mode="after")
    def _shapes(self):
        if any(s.points or s.hull for s in self.visual):
            raise ValueError("visual 只能用 box 和 cylinder；要顯示真實外形請寫 source")
        if any(s.hull for s in self.collision) and not self.source:
            raise ValueError("collision 用了 hull，但沒有寫 source")
        return self


class Joint(_Strict):
    type: Literal["revolute", "slider", "fixed"]
    parent: str
    child: str
    at: Vec3 | None = None
    axis: Vec3 | None = None
    range: Range | None = None
    stops: tuple[str, str] = ("", "")          # 下限、上限各是什麼擋住的；碰到極限時顯示
    continuous: bool = False                   # 真的能一直轉、沒有止擋；range 只當滑桿範圍
    lock: float | None = None
    stop_model: Literal["limit", "contact"] = "limit"
    friction: Sourced = Value(value=0)
    damping: Sourced = Value(value=0)

    @model_validator(mode="after")
    def _needs(self):
        if self.type != "fixed":
            for k in ("at", "axis"):
                if getattr(self, k) is None:
                    raise ValueError(f"{self.type} 關節必須有 {k}")
            if not any(self.axis):
                raise ValueError("axis 不可以是零向量")
        if self.range and self.range[0] >= self.range[1]:
            raise ValueError("range 要由小到大")
        if self.continuous and self.type != "revolute":
            raise ValueError("只有 revolute 關節能寫 continuous")
        return self


class Interlock(_Strict):
    """跟另一個關節位置有關的極限：by 在某個值時，joint 的下限、上限。中間用直線內插，頭尾以外維持頭尾的值。

    例：腳架沒收好時，支臂只能折到 88 度。兩邊都擋：折過頭之後，腳架也轉不回來。
    """

    joint: str
    by: str
    low: list[Range] = []                      # [[by 的值, joint 的下限], …]
    high: list[Range] = []                     # [[by 的值, joint 的上限], …]
    setups: list[str] = []                     # 省略＝每個組態
    note: str = ""                             # 是什麼擋住的

    @model_validator(mode="after")
    def _order(self):
        if not (self.low or self.high):
            raise ValueError("low、high 至少寫一個")
        for t in (self.low, self.high):
            if any(a[0] >= b[0] for a, b in zip(t, t[1:])):
                raise ValueError("low、high 的第一個數字（by 的值）要由小到大")
        return self


class Loop(_Strict):
    name: str
    type: Literal["revolute", "ball"]
    a: str
    b: str
    at: Vec3
    axis: Vec3 | None = None

    @model_validator(mode="after")
    def _needs(self):
        if self.type == "revolute" and not (self.axis and any(self.axis)):
            raise ValueError("revolute 迴路必須有 axis")
        return self


class Coupling(_Strict):
    """joint = Σ 比例 × 其他關節。所有關節在參考姿勢都是 0，所以沒有常數項。"""

    joint: str
    terms: dict[str, float] = Field(min_length=1)


class Drive(_Strict):
    joint: str
    label: str = ""
    hold: bool = False             # 物理模式中維持在目前的值，不放開


class Setup(_Strict):
    lock: dict[str, float] = {}
    drive_range: dict[str, Range] = {}
    stops: dict[str, tuple[str, str]] = {}     # 這個組態的 drive_range 是什麼擋住的 [下限, 上限]
    omit: list[str] = []


class Motion(_Strict):
    """一段動作：依序走過 steps。每一步只寫有變的驅動。"""

    label: str = ""
    setups: list[str] = []                     # 省略＝每個組態
    steps: list[dict[str, float | Literal["min", "max"]]] = Field(min_length=2)


class Expected(_Strict):
    """已知會重疊的一對零件（例如壓入配合）。體積超過 max_volume 仍然算干涉。"""

    a: str
    b: str
    max_volume: float = Field(gt=0)
    reason: str


class Clearance(_Strict):
    near: float = Field(1.0, gt=0)             # 間隙小於這個值就列出（mm）
    volume: float = Field(1.0, gt=0)           # 重疊超過這個體積才算干涉（mm³）
    expected: list[Expected] = []


class Measure(_Strict):
    label: str = ""
    type: Literal["angle", "point", "joint"]
    part: str | None = None
    joint: str | None = None
    axis: Vec3 | None = None
    at: Vec3 | None = None
    component: Literal["x", "y", "z"] = "z"
    offset: float = 0.0

    @model_validator(mode="after")
    def _needs(self):
        need = {"angle": ("part", "axis"), "point": ("part", "at"), "joint": ("joint",)}[self.type]
        for k in need:
            if getattr(self, k) is None:
                raise ValueError(f"{self.type} 量測值必須有 {k}")
        return self


class Force(_Strict):
    name: str
    part: str
    at: Vec3
    force: Vec3
    enabled: bool = False


class World(_Strict):
    gravity_dir: Vec3 = (0, 0, -1)
    gravity: float = 9.81


class Contact(_Strict):
    friction: Sourced = Value(value=0.3)
    ignore: list[tuple[str, str]] = []


class View(_Strict):
    """操作介面的起始畫面。"""

    from_: Vec3 | None = Field(None, alias="from")          # 從哪個方向看過來；省略＝沿第一個轉軸看
    background: str = Field("#2B2F36", pattern=r"^#[0-9A-Fa-f]{6}$")


class SceneModel(Source):
    """情境裡的家具：只當背景，不參與求解和干涉檢查；物理模式的道具會碰到它。"""

    color: str = Field("#C4A27A", pattern=r"^#[0-9A-Fa-f]{6}$")
    look: Look = "plastic"
    setups: list[str] = []                     # 只在這些組態出現；省略＝都在


Light = Literal["day", "day_on", "on", "off", "night"]


class Window(_Strict):
    """指定窗戶在哪：百葉窗、窗簾這種裝在窗上的東西用。"""

    at: Vec3                                   # 窗戶中心；會貼到最近的那面牆
    size: tuple[float, float]                  # 寬、高

    @model_validator(mode="after")
    def _big(self):
        if min(self.size) <= 0:
            raise ValueError("size 要寫成 [寬, 高]，都大於 0")
        return self


class Scene(_Strict):
    """使用情境。只影響顯示和物理模式的道具。"""

    use: Literal["none", "desk", "room"] = "none"     # 打開頁面時用哪一個；畫面上隨時可以換
    light: Light = "day"
    window: bool | Window = True               # false＝沒有窗戶，也就沒有白天；房間可以指定位置和大小
    floor: float | None = None                 # 桌面或地板的高度；省略＝機構最低的地方
    height: float | None = Field(None, gt=0)   # 房間：天花板離地板多高；省略＝自動
    space: tuple[Range, Range] | None = None   # 房間的範圍 [[x0, y0], [x1, y1]]；省略＝自動
    lamp: tuple[float, float] | None = None    # 房間：60 × 60 cm 方形頂燈的中心 [x, y]；省略＝房間中間
    props: bool = True                         # 書、杯子、盆栽這些道具
    models: list[SceneModel] = []

    @model_validator(mode="after")
    def _order(self):
        if self.space and any(a >= b for a, b in zip(*self.space)):
            raise ValueError("space 要寫成 [[小 x, 小 y], [大 x, 大 y]]")
        if self.space and self.lamp and not all(a <= v <= b for a, v, b in zip(self.space[0], self.lamp, self.space[1])):
            raise ValueError("lamp 要在 space 裡面")
        return self

    def lit(self, light=None) -> str:
        """day、day_on、on、off 其中一個。night 是舊寫法，等於 on；沒有窗戶時白天就是開燈。"""
        v = light or self.light
        return "on" if v == "night" or (v.startswith("day") and not self.window) else v


class Eye(_Strict):
    """第一人稱：眼睛在哪、看哪裡。"""

    at: Vec3
    look: Vec3
    fov: float = Field(65, ge=15, le=100)

    @model_validator(mode="after")
    def _apart(self):
        if self.at == self.look:
            raise ValueError("at 和 look 不能是同一點")
        return self


class Scenario(_Strict):
    """一鍵切換：有寫的才換。"""

    setup: str | None = None
    pose: str | None = None
    scene: Literal["none", "desk", "room"] | None = None
    sky: Literal["day", "night"] | None = None # 只換窗外的天色，室內燈不動
    light: Light | None = None                 # 窗外和室內燈一起換
    eye: str | None = None                     # "" ＝離開第一人稱

    @model_validator(mode="after")
    def _once(self):
        if self.sky and self.light:
            raise ValueError("sky 和 light 只能寫一個：只換窗外寫 sky，連室內燈一起換寫 light")
        return self


class Config(_Strict):
    schema_: Literal[1] = Field(alias="schema")
    name: str
    world: World = World()
    parts: dict[str, Part]
    materials: list[Material] = []
    joints: dict[str, Joint]
    loops: list[Loop] = []
    couplings: list[Coupling] = []
    interlocks: list[Interlock] = []
    drives: dict[str, Drive] = {}
    setups: dict[str, Setup] = {}
    poses: dict[str, dict[str, float | Literal["min", "max"]]] = {}
    measures: dict[str, Measure] = {}
    forces: list[Force] = []
    contact: Contact = Contact()
    motions: dict[str, Motion] = {}
    clearance: Clearance = Clearance()
    view: View = View()
    scene: Scene = Scene()
    eyes: dict[str, Eye] = {}
    scenarios: dict[str, Scenario] = {}
    _dir: Path = PrivateAttr(default=Path("."))        # 設定檔所在資料夾

    def problems(self) -> list[str]:
        """跨欄位的檢查。"""
        out: list[str] = []
        P, J = self.parts, self.joints

        def part(where, name):
            if name not in P:
                out.append(f"{where}：沒有零件「{name}」；有的是 {', '.join(P)}")

        def joint(where, name):
            if name not in J:
                out.append(f"{where}：沒有關節「{name}」；有的是 {', '.join(J)}")

        fixed = [n for n, p in P.items() if p.fixed]
        if not fixed:
            out.append("parts：至少要有一個零件寫 fixed = true")
        owner: dict[str, str] = {}
        for n, j in J.items():
            part(f"joints.{n}.parent", j.parent)
            part(f"joints.{n}.child", j.child)
            if j.child in owner:
                out.append(f"joints.{n}.child：零件「{j.child}」已經是關節「{owner[j.child]}」的 child；多出來的連接請寫在 [[loops]]")
            owner[j.child] = n
            if j.child in fixed:
                out.append(f"joints.{n}.child：零件「{j.child}」是固定件，不能再被關節帶動")
            if j.type == "fixed" and j.lock is not None:
                out.append(f"joints.{n}.lock：fixed 關節不能鎖定")
        for n in P:
            seen, q = set(), n
            while q in owner and q not in seen:
                seen.add(q)
                q = J[owner[q]].parent
            if q in seen:
                out.append(f"parts.{n}：關節繞成一圈（{' → '.join(sorted(seen))}）；其中一個要改寫在 [[loops]]")
            elif q in P and q not in fixed:
                out.append(f"parts.{n}：沒有經由關節連到固定件")
        for l in self.loops:
            part(f"loops「{l.name}」.a", l.a)
            part(f"loops「{l.name}」.b", l.b)
        moving = lambda n: n in J and J[n].type != "fixed"
        for i, c in enumerate(self.couplings):
            for k in (c.joint, *c.terms):
                joint(f"couplings[{i}]", k)
        for n, d in self.drives.items():
            joint(f"drives.{n}.joint", d.joint)
            if d.joint in J and not moving(d.joint):
                out.append(f"drives.{n}.joint：「{d.joint}」是 fixed 關節，不能驅動")
        dj = {d.joint for d in self.drives.values()}
        for n, s in self.setups.items():
            for k in s.lock:
                joint(f"setups.{n}.lock", k)
                if k in dj:
                    out.append(f"setups.{n}.lock：「{k}」同時是驅動關節")
                elif moving(k) and J[k].range and not J[k].range[0] <= s.lock[k] <= J[k].range[1]:
                    out.append(f"setups.{n}.lock.{k}：{s.lock[k]:g} 超出關節的極限 {J[k].range[0]:g}～{J[k].range[1]:g}")
            for k, v in s.drive_range.items():
                if k not in self.drives:
                    out.append(f"setups.{n}.drive_range：沒有驅動「{k}」")
                if v[0] > v[1]:
                    out.append(f"setups.{n}.drive_range.{k}：要由小到大（兩個數相同＝固定不動）")
                if (d := J.get(self.drives[k].joint) if k in self.drives else None) and d.range and not d.continuous and (v[0] < d.range[0] or v[1] > d.range[1]):
                    out.append(f"setups.{n}.drive_range.{k}：{v[0]:g}～{v[1]:g} 超出關節的極限 {d.range[0]:g}～{d.range[1]:g}")
            for k in s.stops:
                if k not in s.drive_range:
                    out.append(f"setups.{n}.stops.{k}：要配同名的 drive_range")
            for k in s.omit:
                part(f"setups.{n}.omit", k)
                if any(j.parent == k for j in J.values()) or any(k in (l.a, l.b) for l in self.loops):
                    out.append(f"setups.{n}.omit：「{k}」還連著其他零件，不能拿掉")
        for n, j in J.items():
            if j.type == "fixed":
                continue
            if j.range is None and not (j.continuous and n not in dj):
                out.append(f"joints.{n}.range：每個會動的關節都要寫實際的極限 [下限, 上限]，以及 stops（是什麼擋住的）；"
                           + ("驅動關節一定要有 range" if j.continuous else "真的能一直轉就寫 continuous = true")
                           + "。不知道數字時先寫寬一點，再用 cad-motion limits 找出零件相碰的位置")
            elif j.lock is not None and j.range and not j.range[0] <= j.lock <= j.range[1]:
                out.append(f"joints.{n}.lock：{j.lock:g} 超出極限 {j.range[0]:g}～{j.range[1]:g}")
        for i, r in enumerate(self.interlocks):
            for k in (r.joint, r.by):
                joint(f"interlocks[{i}]", k)
                if k in J and not moving(k):
                    out.append(f"interlocks[{i}]：「{k}」是 fixed 關節")
            if r.joint == r.by:
                out.append(f"interlocks[{i}].by：不能是同一個關節")
            for k in r.setups:
                if k not in self.setups:
                    out.append(f"interlocks[{i}].setups：沒有組態「{k}」")

        def reach(where, step, setups):
            """寫死的驅動值至少要有一個組態做得到。"""
            for k, v in step.items():
                if k not in self.drives:
                    out.append(f"{where}：沒有驅動「{k}」")
                elif not isinstance(v, str) and self.drives[k].joint in J:
                    R = [r for s in setups or [""] if (r := self.setups.get(s, Setup()).drive_range.get(k) or J[self.drives[k].joint].range)]
                    if R and not any(a - 1e-6 <= v <= b + 1e-6 for a, b in R):
                        out.append(f"{where}.{k}：{v:g} 超出極限 " + "、".join(dict.fromkeys(f"{a:g}～{b:g}" for a, b in R)))
        for n, p in self.poses.items():
            reach(f"poses.{n}", p, self.setups)
        for n, m in self.measures.items():
            if m.part:
                part(f"measures.{n}.part", m.part)
            if m.joint:
                joint(f"measures.{n}.joint", m.joint)
        for f in self.forces:
            part(f"forces「{f.name}」.part", f.part)
        for n, m in self.motions.items():
            for k in m.setups:
                if k not in self.setups:
                    out.append(f"motions.{n}.setups：沒有組態「{k}」")
            for i, step in enumerate(m.steps):
                reach(f"motions.{n}.steps[{i}]", step, m.setups or self.setups)
        for i, pair in enumerate(self.contact.ignore):
            for k in pair:
                part(f"contact.ignore[{i}]", k)
        for i, s in enumerate(self.scene.models):
            out += [f"scene.models[{i}].setups：沒有組態「{k}」" for k in s.setups if k not in self.setups]
        for n, s in self.scenarios.items():
            for k, v, have in (("setup", s.setup, self.setups), ("pose", s.pose, self.poses), ("eye", s.eye, self.eyes)):
                if v is not None and v not in have and (v or k != "eye"):
                    out.append(f"scenarios.{n}.{k}：沒有「{v}」；有的是 {'、'.join(have) or '（沒有）'}")
        return out

    def assumptions(self) -> list[str]:
        """所有不是實測／型錄的數值。"""
        out = []
        for n, p in self.parts.items():
            m = p.mass or p.density
            if m and m.basis == "assumed":
                v = f"{m.kg} kg" if isinstance(m, Mass) else f"{m.g_cm3} g/cm³"
                out.append(f"parts.{n} 重量 {v}" + (f"（{m.note}）" if m.note else ""))
        for m in self.materials:
            if m.basis == "assumed" and (m.g_cm3 or m.kg_each):
                v = f"{m.g_cm3} g/cm³" if m.g_cm3 else f"每個 {m.kg_each} kg"
                out.append(f"materials {'、'.join(m.labels)}：{v}" + (f"（{m.note}）" if m.note else ""))
        same: dict[str, list[str]] = {}
        for n, j in self.joints.items():
            for k, unit in (("friction", ("N·mm", "N")), ("damping", ("N·mm·s/度", "N·s/mm"))):
                v = getattr(j, k)
                if j.type != "fixed" and v.basis == "assumed":
                    same.setdefault(f"{k} {v.value:g} {unit[j.type == 'slider']}", []).append(n)
        out += [f"joints {'、'.join(names)}：{text}" for text, names in same.items()]
        if any(p.collision for p in self.parts.values()) and self.contact.friction.basis == "assumed":
            out.append(f"contact.friction {self.contact.friction.value}")
        return out


def _explain(e: dict) -> str:
    where = ".".join(str(x) for x in e["loc"] if x != "schema_") or "設定檔"
    t = e["type"]
    msg = {"missing": "缺少必填欄位", "extra_forbidden": "不認得這個欄位（檢查拼字）"}.get(t)
    if not msg:
        msg = e["msg"].removeprefix("Value error, ")
        if t != "value_error":
            msg += f"（目前是 {e['input']!r}）"
    return f"{where}：{msg}"


def parse(data: dict, origin: str = "設定檔") -> Config:
    try:
        cfg = Config.model_validate(data)
    except ValidationError as err:
        lines = [_explain(e) for e in err.errors()]
        raise ConfigError(f"{origin} 有 {len(lines)} 個錯誤：\n  " + "\n  ".join(lines)) from None
    if bad := cfg.problems():
        raise ConfigError(f"{origin} 有 {len(bad)} 個錯誤：\n  " + "\n  ".join(bad))
    return cfg


def load(path: str | Path) -> Config:
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}：TOML 語法錯誤：{e}") from None
    cfg = parse(data, str(path))
    cfg._dir = path.resolve().parent
    return cfg
