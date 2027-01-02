"""使用情境：書桌或房間、道具、日夜光線、第一人稱。兩個頁面共用，任何專案都能用，不用另外建模。

外形、貼圖都由程式產生（不下載素材）。畫面由瀏覽器的 GPU 即時畫，這裡只送一次網格和貼圖。
只影響顯示；物理模式的道具會碰到零件，但精確求解、極限、干涉都不看它們。單位 mm。
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from trimesh.visual.material import PBRMaterial

from . import look

PLACES = {"無": "none", "書桌": "desk", "房間": "room"}
LIT = ("窗", "牆外側", "天花板", "頂燈", "檯燈")     # 換光線時外形會變的東西；都不會動，物理模式也不受影響
EYE = 10.0                                # 第一人稱時，視點離轉動中心幾 mm（webpage.py 用「最近＝最遠」認出第一人稱，走路速度也由它換算）
FOV = 65.0                                # 第一人稱的垂直視角（度）
STAND = 1550.0                            # 站著時眼睛離地


# ---- 光線 ----
# 光線是一個字：day（白天、燈關著）、day_on（白天又開燈）、on（晚上開燈）、off（晚上關燈）
def is_day(mode):
    return mode.startswith("day")


def lamp_on(mode):
    return mode.endswith("on")


def switch(mode, day=None, lamp=None):
    """只換窗外，或只換室內燈。"""
    day, lamp = is_day(mode) if day is None else day, lamp_on(mode) if lamp is None else lamp
    return ("day_on" if lamp else "day") if day else ("on" if lamp else "off")


def after(place, scenario, mode):
    """按了情境之後的光線：sky 只換窗外，light 連室內燈一起換，都沒寫就不變。place＝設定（config.Scene）。"""
    if scenario.light:
        return place.lit(scenario.light)
    return switch(mode, day=scenario.sky == "day") if scenario.sky and place.window else mode


# ---- 貼圖 ----
def _jpeg(a, quality=88):
    b = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(b, "JPEG", quality=quality)
    b.seek(0)
    return Image.open(b)                  # 帶 JPEG 格式，放進 GLB 時不會重壓成很大的 PNG


def _noise(rng, shape, sigma):
    a = gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap")
    return (a - a.mean()) / a.std()


@lru_cache(None)
def wood():
    """木紋（淺色，乘上零件顏色用）；u 是木紋方向，四邊接得起來。"""
    rng, s = np.random.default_rng(3), (512, 1024)
    warp = 5.0 * _noise(rng, s, (40, 200)) + 0.8 * _noise(rng, s, (8, 90))
    rings = np.sin(2 * np.pi * np.arange(512)[:, None] / 512 * 9 + warp)
    g = 0.88 + 0.05 * rings + 0.022 * _noise(rng, s, (1.2, 45)) + 0.012 * _noise(rng, s, (0.6, 12)) + 0.02 * _noise(rng, s, (60, 160))
    return _jpeg(255 * np.stack([g, g ** 1.12, g ** 1.3], -1))


@lru_cache(None)
def planks():
    """木地板：8 排，接縫錯開。"""
    rng, base = np.random.default_rng(5), np.asarray(wood(), float) / 255
    out = np.empty((1024, 1024, 3))
    for r in range(8):
        cut = int(rng.integers(0, 1024))
        for part in (0, 1):                # 每排兩塊
            x = (np.arange(512) + cut + 512 * part) % 1024
            y0, x0 = int(rng.integers(0, 384)), int(rng.integers(0, 1024))
            tile = base[y0:y0 + 128][:, (np.arange(512) + x0) % 1024] * rng.uniform(0.84, 1.04)
            tile[:, :2] *= 0.55
            out[r * 128:(r + 1) * 128][:, x] = tile
        out[r * 128:r * 128 + 2] *= 0.55
    return _jpeg(255 * out)


@lru_cache(None)
def cloth():
    rng = np.random.default_rng(7)
    y, x = np.mgrid[:256, :256]
    g = 0.92 + 0.012 * np.sin(2 * np.pi * x / 8) * np.cos(2 * np.pi * y / 8) + 0.008 * _noise(rng, (256, 256), 1.5) + 0.01 * _noise(rng, (256, 256), 25)
    return _jpeg(255 * np.repeat(g[..., None], 3, -1))


@lru_cache(None)
def outside(night=False):
    """窗外：模糊的樹和天空。"""
    rng, (h, w) = np.random.default_rng(11), (256, 384)
    y = np.linspace(0, 1, h)[:, None, None]
    if night:
        a = np.array([14, 20, 40]) * (1 - y) + np.array([30, 34, 50]) * y
        a = np.repeat(a, w, 1)
        for _ in range(26):                # 遠處的燈
            cy, cx, r = rng.uniform(0.45, 0.95) * h, rng.uniform(0, w), rng.uniform(3, 8)
            yy, xx = np.mgrid[:h, :w]
            a += np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)))[..., None] * np.array([230, 180, 110]) * rng.uniform(0.3, 0.9)
        return _jpeg(a)
    sky = np.array([222, 238, 250]) * (1 - y) + np.array([244, 248, 244]) * y
    tree = _noise(rng, (h, w), 22) + 4.2 * (np.linspace(0, 1, h)[:, None] - 0.42)
    m = 1 / (1 + np.exp(-5 * tree))[..., None]
    leaf = _noise(rng, (h, w), 9)[..., None]
    return _jpeg(sky * (1 - m) + (np.array([142, 178, 112]) + leaf * np.array([22, 20, 14])) * m)


@lru_cache(None)
def sample():
    """示範影像（16:9）：給螢幕、投影畫面用。"""
    rng, (h, w) = np.random.default_rng(2), (432, 768)
    y, x = np.mgrid[:h, :w] / h
    t = np.clip(y / 0.62, 0, 1)[..., None]
    a = np.array([52, 74, 128]) * (1 - t) ** 1.5 + np.array([250, 168, 96]) * (1 - (1 - t) ** 1.5)
    d = np.hypot(y - 0.4, x - 1.18)
    a = a + np.exp(-(d / 0.28) ** 2)[..., None] * np.array([70, 60, 30])
    a[d < 0.075] = (255, 244, 208)
    for k, (top, c) in enumerate((((0.52), (150, 104, 122)), (0.61, (96, 74, 108)), (0.72, (48, 52, 84)), (0.85, (22, 34, 52)))):
        line = top + 0.055 * _noise(rng, (w,), 60 - 11 * k) + 0.012 * _noise(rng, (w,), 9)
        a[y > line[None]] = c
    return np.clip(a, 0, 255).astype(np.uint8)


def _cover(title, rgb, w, h):
    im = Image.new("RGB", (w, h), rgb)
    d, light = ImageDraw.Draw(im), tuple(int(c + 0.75 * (255 - c)) for c in rgb)
    d.rectangle((w * 0.02, h * 0.1, w * 0.035, h * 0.9), fill=light)
    d.rectangle((w * 0.965, h * 0.1, w * 0.98, h * 0.9), fill=light)
    d.text((w / 2, h / 2), title, fill=light, font=ImageFont.load_default(int(h * 0.6)), anchor="mm")
    return _jpeg(np.asarray(im), 92)


# ---- 外形 ----
@dataclass
class Mesh:
    v: np.ndarray
    f: np.ndarray
    color: str = "#B8BCC2"
    finish: str = "plastic"
    tile: float = 600.0                    # 貼圖一格多大（mm）
    image: object = None                   # 自己的貼圖；uv 用 fit 鋪滿
    fit: tuple | None = None               # (u 軸, v 軸, u 長, v 長)
    glow: float = 0.0                      # 自己發光（窗外、螢幕、燈罩）
    opacity: float | None = None


@dataclass
class Item:
    """一樣東西。kg＝0 是固定的；hits 是碰撞形狀 (種類, 半尺寸, 中心)，道具自己的座標。"""

    name: str
    meshes: list[Mesh]
    at: tuple = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    kg: float = 0.0
    hits: list = field(default_factory=list)
    shadow: bool = True


def _hex(c):
    return tuple(int(c[k:k + 2], 16) for k in (1, 3, 5))


def _box(size, at=(0, 0, 0), r=2.0, **k):
    """圓角方塊。"""
    r = min(r, 0.45 * min(size))
    a = np.radians([0, 30, 60, 90])
    ball = np.array([(np.cos(p) * np.cos(q), np.cos(p) * np.sin(q), np.sin(p)) for p in a for q in a])
    half = np.array(size) / 2 - r
    p = np.concatenate([(half + r * ball) * s for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)])
    m = trimesh.convex.convex_hull(p)
    return Mesh(np.asarray(m.vertices) + at, np.asarray(m.faces), **k)


def _turned(profile, at=(0, 0, 0), n=48, **k):
    """車削件：profile 是 (半徑, 高) 由下到上，外側在右手邊。"""
    P, a = np.array(profile, float), np.arange(n) * 2 * np.pi / n
    v = np.stack([P[:, :1] * np.cos(a), P[:, :1] * np.sin(a), np.repeat(P[:, 1:], n, 1)], -1)
    i, j = np.meshgrid(np.arange(len(P) - 1), np.arange(n), indexing="ij")
    q = lambda di, dj: ((i + di) * n + (j + dj) % n).ravel()
    f = np.concatenate([np.stack([q(0, 0), q(0, 1), q(1, 1)], 1), np.stack([q(0, 0), q(1, 1), q(1, 0)], 1)])
    return Mesh(v.reshape(-1, 3) + at, f, **k)


def _tube(path, r, n=12, **k):
    """沿著路徑的圓管。r 可以每點不同。"""
    P = np.array(path, float)
    r = np.broadcast_to(r, len(P))
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    ref = np.array([0, 0, 1.0]) if abs(d[:, 2]).max() < 0.9 else np.array([0, 1.0, 0]) if abs(d[:, 1]).max() < 0.9 else np.array([1.0, 0, 0])
    x = np.cross(d, ref)
    x /= np.maximum(np.linalg.norm(x, axis=1), 1e-9)[:, None]
    y, a = np.cross(d, x), np.arange(n) * 2 * np.pi / n
    v = P[:, None] + r[:, None, None] * (x[:, None] * np.cos(a)[None, :, None] + y[:, None] * np.sin(a)[None, :, None])
    i, j = np.meshgrid(np.arange(len(P) - 1), np.arange(n), indexing="ij")
    q = lambda di, dj: ((i + di) * n + (j + dj) % n).ravel()
    cap = lambda s, o: [[s, s + (k + 1 if o else k), s + (k if o else k + 1)] for k in range(1, n - 1)]
    f = np.concatenate([np.stack([q(0, 0), q(0, 1), q(1, 1)], 1), np.stack([q(0, 0), q(1, 1), q(1, 0)], 1), cap(0, True), cap((len(P) - 1) * n, False)])
    return Mesh(v.reshape(-1, 3), f, **k)


def _sheet(o, u, v, **k):
    """平面，朝 u × v 那一面看得到，背面看不到（房間的牆從外面看會自動透明）。"""
    o, u, v = (np.array(x, float) for x in (o, u, v))
    return Mesh(np.array([o, o + u, o + u + v, o + v]), np.array([[0, 1, 2], [0, 2, 3]]), **k)


def _flat(o, u, v, z, **k):
    """水平面，朝上。"""
    o = np.array([o[0], o[1], z], float)
    return _sheet(o, u, v, **k) if np.cross(u, v)[2] > 0 else _sheet(o, v, u, **k)


# ---- 道具 ----
def _book(name, title, color, size):
    w, d, h = size
    c = _box((w, 3, h), (0, -d / 2 + 1.5, 0), 1, color=color)
    c.image, c.fit = _cover(title, _hex(color), 640, max(40, int(640 * h / w))), ((1, 0, 0), (0, 0, 1), w, h)
    page = _box((w - 8, d - 6, h - 6), (0, 1, 0), 0.5, color="#F3ECDC", finish="cloth", tile=60)
    return Item(name, [c, page, *(_box((w, d, 2.5), (0, 0, s * (h / 2 - 1.25)), 1, color=color) for s in (-1, 1))], kg=w * d * h * 0.7e-6, hits=[("box", (w / 2, d / 2, h / 2), (0, 0, 0))])


def _mug():
    out = [(0, 0), (36, 0), (40, 4), (41, 90), (40.5, 94), (38.5, 95), (37.5, 92), (36.5, 8), (0, 7)]
    a = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 16)
    handle = np.stack([39 + 27 * np.cos(a), 0 * a, 48 + 27 * np.sin(a)], 1)
    c = dict(color="#4C82B4", finish="ceramic")
    tea = _turned([(37, 72), (0, 72.1)], color="#5A3320", finish="ceramic")
    return Item("杯子", [_turned(out, (0, 0, -47.5), **c), _tube(handle - [0, 0, 47.5], 5.5, **c), Mesh(tea.v - [0, 0, 47.5], tea.f, tea.color, tea.finish)], kg=0.35,
                hits=[("cylinder", (41, 47.5), (0, 0, 0)), ("box", (14, 5.5, 30), (54, 0, 0))])


def _plant(k=1.0):
    """k＝大小倍數。"""
    rng = np.random.default_rng(4)
    pot = _turned([(0, 0), (45, 0), (48, 3), (60, 100), (60, 106), (54, 106), (52, 92), (0, 92)], color="#D9D3C7", finish="ceramic")
    soil = _turned([(53, 94), (0, 96)], color="#4A3728", finish="cloth", tile=60)
    leaves, stems = [], []
    for i in range(22):
        a, tilt, n = i * 2.4 + rng.uniform(-0.3, 0.3), rng.uniform(0.25, 1.05), 9
        t, long = np.linspace(0, 1, n), rng.uniform(150, 250)
        out, up = np.array([np.cos(a), np.sin(a), 0]), np.array([0, 0, 1.0])
        P = np.array([0, 0, 92]) + long * (np.outer(t * np.sin(tilt) * (0.6 + 0.5 * t), out) + np.outer(t * np.cos(tilt) * (1.15 - 0.45 * t * tilt), up))
        w = 21 * np.sin(np.pi * np.clip((t - 0.3) / 0.7, 0, 1)) ** 0.7 + 1.2
        side = np.cross(up, out)
        v = np.concatenate([P - w[:, None] * side + 0.25 * w[:, None] * up, P, P + w[:, None] * side + 0.25 * w[:, None] * up])
        q = np.arange(n - 1)
        f = np.concatenate([np.stack([q + b, q + b + n, q + b + n + 1], 1) for b in (0, n)] + [np.stack([q + b, q + b + n + 1, q + b + 1], 1) for b in (0, n)])
        leaves.append((np.concatenate([v, v + 0.4 * up]), np.concatenate([f[:, ::-1], f + len(v)])))      # 兩面都看得到
    n = np.cumsum([0, *(len(v) for v, _ in leaves)])
    green = Mesh(np.concatenate([v for v, _ in leaves]), np.concatenate([f + b for (_, f), b in zip(leaves, n)]), "#5E9150", "leaf")
    M = [pot, soil, green, *stems]
    for m in M:
        m.v = (m.v - [0, 0, 53]) * k
    return Item("盆栽", M, kg=1.1 * k ** 3, hits=[("cylinder", (57 * k, 53 * k), (0, 0, 0))])


def _phone():
    glass = _box((69, 145, 1), (0, 0, 3.6), 0.4, color="#10141C", finish="ceramic", glow=0.0)
    return Item("手機", [_box((73, 150, 8), r=3, color="#2B2F38", finish="metal"), glass], kg=0.19, hits=[("box", (36.5, 75, 4), (0, 0, 0))])


def _pencil():
    x = lambda *v: np.array([(a, 0, 0) for a in v], float)
    return Item("鉛筆", [_tube(x(-88, 66), 3.6, 6, color="#E8B32C"), _tube(x(66, 82), (3.6, 0.9), 12, color="#E3C39A"), _tube(x(82, 87), (0.9, 0.2), 8, color="#2A2A2A"),
                         _tube(x(-96, -88), 3.7, 12, color="#C9CED6", finish="metal"), _tube(x(-104, -96), 3.5, 12, color="#D98383")], kg=0.006, hits=[("capsule-x", (3.6, 92), (-8, 0, 0))])


def _lamp(light, k=1.0):
    on, day = lamp_on(light), is_day(light)
    arm = [(0, 0, 12), (0, 0, 60), (-34, 0, 220), (-20, 0, 330), (40, 0, 385), (95, 0, 372)]
    t = np.linspace(0, 1, 40)
    P = np.array([[np.interp(s, np.linspace(0, 1, len(arm)), np.array(arm)[:, i]) for i in range(3)] for s in t])
    P = gaussian_filter(P, (2.0, 0), mode="nearest")
    c = dict(color="#3F6B57", finish="metal")
    shade = _turned([(58, -46), (60, -46), (30, 10), (12, 22), (0, 23)], (105, 0, 372), **c)
    inner = _turned([(29, 8), (58, -46)], (105, 0, 372), color="#FFF1D6", glow=1.0 if on else 0.15 if day else 0.0)
    bulb = _turned([(0, -40), (14, -34), (19, -20), (13, -4), (0, 0)], (105, 0, 372), n=24, color="#FFF4DC", glow=1.0 if on else 0.2 if day else 0.0)
    M = [_turned([(0, 0), (70, 0), (72, 3), (70, 12), (10, 16), (0, 16)], **c), _tube(P, 5, **c), shade, inner, bulb]
    for m in M:
        m.v = m.v * k
    return Item("檯燈", M, hits=[("cylinder", (72 * k, 8 * k), (0, 0, 8 * k))])


def _ball(r, color="#D9654B"):
    a = np.linspace(-np.pi / 2, np.pi / 2, 25)
    band = lambda lo, hi, c: _turned([(r * np.cos(q), r * np.sin(q)) for q in np.linspace(lo, hi, 13)], n=48, color=c)
    return Item("球", [band(a[0], -0.35, color), band(-0.35, 0.35, "#F2E8D5"), band(0.35, a[-1], color)], kg=0.25, hits=[("sphere", (r,), (0, 0, 0))])


def _carton(w, d, h):
    return Item("紙箱", [_box((w, d, h), r=3, color="#C49A6C", finish="cloth", tile=300), _box((w * 0.16, d + 0.8, h + 0.8), r=1, color="#D9B98C")], kg=1.5, hits=[("box", (w / 2, d / 2, h / 2), (0, 0, 0))])


# ---- 擺設 ----
@dataclass
class Stage:
    kind: str
    items: list[Item]
    lo: np.ndarray                         # 主角（機構）的範圍
    hi: np.ndarray
    floor: float                           # 桌面或地板的高度
    back: np.ndarray                       # 從使用者往裡面的方向（水平，對齊座標軸）
    right: np.ndarray
    space: tuple                           # 房間或桌面的範圍 ((x0, y0), (x1, y1))
    window: np.ndarray | None              # 窗戶中心；沒有窗戶是 None
    inward: np.ndarray                     # 窗戶朝室內的方向
    lamp: np.ndarray                       # 燈

    low: float = 0.0                       # 東西掉下去最後落在哪（書桌：旁邊的地板）
    top: float = 0.0                       # 天花板（書桌：牆頂）
    opening: tuple | None = None           # 指定了位置的窗戶：寬、高。白天的亮度跟著它透光多少變（daylight.py）

    @property
    def movable(self):
        return [i for i in self.items if i.kg]


def _axes(view):
    d = np.array(view, float) * (1, 1, 0)
    k = int(np.argmax(abs(d))) if np.linalg.norm(d) > 1e-6 else 1
    back = np.zeros(3)
    back[k] = -np.sign(d[k]) if d[k] else 1.0
    return back, np.cross(back, [0, 0, 1.0])


def _yaw(right):
    return float(np.degrees(np.arctan2(right[1], right[0])))


def _window(c, inward, w, h, night, plain=False):
    """窗：中心 c，朝 inward。plain＝只有外框，沒有中間的窗格和窗台（窗前裝了別的東西）。"""
    side = np.cross([0, 0, 1.0], inward)
    up, o = np.array([0, 0, 1.0]), np.array(c, float) + 4 * inward
    view = _sheet(o - side * w / 2 - up * h / 2, side * w, up * h, image=outside(night), fit=(tuple(side), (0, 0, 1), w, h), glow=0.9 if night else 1.0, color="#000000")
    bar = lambda along, at, long, t=46: _oriented((long, 40, t) if along else (t, 40, long), o + side * at[0] + up * at[1] + 12 * inward, side, color="#F4F1EA")
    M = [bar(True, (0, h / 2), w + 46), bar(True, (0, -h / 2), w + 46), bar(False, (-w / 2, 0), h), bar(False, (w / 2, 0), h)]
    if not plain:
        M += [bar(False, (0, 0), h, 30), bar(True, (0, h * 0.18), w, 22), _oriented((w + 130, 110, 24), o - up * (h / 2 + 34) + 50 * inward, side, color="#F4F1EA")]
    return Item("窗", [view, *M], shadow=False)


def _shade(wall, c, size, floor, top):
    """窗戶那面牆的外側：擋住日光，只留窗洞。百葉窗、窗簾關起來，房間才會暗。室內看不到它。"""
    n, o, u, long = wall
    side, mid = np.cross([0, 0, 1.0], n), o + u / 2
    x, (w, h), M = (c - mid) @ side, size, []
    a, b, lo, hi = -long / 2 - 80, long / 2 + 80, floor - 80, top + 80                 # 比牆大一圈，和天花板、側牆之間才不會漏光
    for x0, x1, z0, z1 in ((a, x - w / 2, lo, hi), (x + w / 2, b, lo, hi), (x - w / 2 - 5, x + w / 2 + 5, lo, c[2] - h / 2), (x - w / 2 - 5, x + w / 2 + 5, c[2] + h / 2, hi)):
        if x1 - x0 > 1 and z1 - z0 > 1:
            at = mid + side * (x0 + x1) / 2 - 28 * n
            M.append(_oriented((x1 - x0, 40, z1 - z0), np.array([at[0], at[1], (z0 + z1) / 2]), side, color="#EAE4D9", finish="wall"))
    return Item("牆外側", M, shadow=True)


def _oriented(size, at, side, **k):
    """寬沿 side 的方塊。"""
    m = _box(size, r=3, **k)
    R = np.stack([side, np.cross([0, 0, 1.0], side), [0, 0, 1.0]], 1)
    m.v = m.v @ R.T + at
    return m


def build(kind, lo, hi, view, *, floor=None, space=None, height=None, lamp=None, window=True, light="day", busy=(), props=True) -> Stage:
    """擺一個情境。lo、hi＝機構動起來會佔的範圍；busy＝房間裡其他已經有東西的方框 [(lo, hi)]，道具會避開。"""
    lo, hi = np.array(lo, float), np.array(hi, float)
    floor = float(lo[2] if floor is None else floor)
    back, right = _axes(view)
    busy = [(lo, hi), *((np.array(a, float), np.array(b, float)) for a, b in busy)]
    if kind == "desk":
        return _desk(lo, hi, floor, back, right, window, light, busy, props)
    return _room(lo, hi, floor, back, right, space, height, lamp, window, light, busy, props)


def of(place, kind, lo, hi, view, light, busy=()) -> Stage:
    """照設定（config.Scene）擺。地板、範圍、天花板、頂燈只給房間用。"""
    room = dict(floor=place.floor, space=place.space, height=place.height, lamp=place.lamp) if kind == "room" else {}
    return build(kind, lo, hi, view, window=place.window, light=light, busy=busy, props=place.props, **room)


def _spot(busy, at, half, back, right, floor, height, space, gap=25):
    """at 附近沒有東西的位置；找不到回傳 None。half＝(沿 right, 沿 back) 的半寬。"""
    h = abs(right) * half[0] + abs(back) * half[1] + gap
    (x0, y0), (x1, y1) = space
    for r in (0, 60, 120, 200, 300, 420, 560, 720, 900):
        for a in np.arange(0, 2 * np.pi, np.pi / 6) if r else (0.0,):
            p = at + r * (np.cos(a) * right + np.sin(a) * back)
            inside = x0 + h[0] <= p[0] <= x1 - h[0] and y0 + h[1] <= p[1] <= y1 - h[1]
            if inside and not any(b[2] > floor + 1 and a_[2] < floor + height and (p[:2] + h[:2] > a_[:2]).all() and (p[:2] - h[:2] < b[:2]).all() for a_, b in busy):
                busy.append((np.array([*(p[:2] - h[:2] + gap), floor]), np.array([*(p[:2] + h[:2] - gap), floor + height])))
                return p
    return None


def _put(items, busy, it, at, half, height, lift, yaw, back, right, floor, space):
    if (p := _spot(busy, at, half, back, right, floor, height, space)) is not None:
        it.at, it.yaw = (p[0], p[1], floor + lift), yaw
        items.append(it)
    return p


def _desk(lo, hi, floor, back, right, has_window, light, busy, props):
    mid, half = (lo + hi) / 2 * (1, 1, 0), (hi - lo) / 2
    a, b = float(abs(right) @ half), float(abs(back) @ half)
    w, d = max(1500.0, 2 * a + 1000), max(720.0, 2 * b + 520)
    c = mid + back * (d / 2 - b - 190)                              # 機構偏前面，道具在後面和兩側
    e = abs(right) * w / 2 + abs(back) * d / 2
    space = ((c - e)[:2], (c + e)[:2])
    yaw, wall = _yaw(right), c + back * (d / 2 + 25)
    top = _box((w, d, 32), r=5, color="#C89B6A", finish="wood", tile=900)
    items = [Item("桌面", [top], (c[0], c[1], floor - 16), yaw)]
    low = floor - 720
    legs = [_box((55, 55, 690), (s * (w / 2 - 60), t * (d / 2 - 60), -361), r=4, color="#B98A5C", finish="wood", tile=900) for s in (-1, 1) for t in (-1, 1)]
    items[0].meshes += legs
    f0 = c + back * (d / 2 + 25)
    items.append(Item("地板", [_flat(f0 - right * (w / 2 + 1300), right * (w + 2600), -back * (d + 1500), low, color="#8F8A83", finish="cloth", tile=160)], shadow=False))
    # 牆和窗
    sill, wide, tall = floor + 210, 1500.0, 900.0
    W, o = w + 2600, wall - right * (w + 2600) / 2
    items.append(Item("牆", [_sheet((*o[:2], low), right * W, (0, 0, 2600), color="#E9E2D6", finish="wall")], shadow=False))
    window = np.array([*(wall + right * 0.1 * w)[:2], sill + tall / 2]) if has_window else None
    if has_window:
        items.append(_window(window, -back, wide, tall, not is_day(light)))
    lamp = None
    if props:
        put = lambda it, x, y, h2, height, lift, turn=0.0: _put(items, busy, it, mid + right * x + back * y, h2, height, lift, yaw + turn, back, right, floor, space)
        z, p = 0.0, None
        for k, (title, color, size) in enumerate((("WORLD ATLAS", "#2F4A73", (235, 170, 34)), ("GEARS & LINKS", "#C98A3A", (220, 160, 26)), ("WOOD JOINTS", "#5E7F63", (215, 155, 30)), ("SMALL MACHINES", "#A8483E", (200, 145, 24)))):
            it = _book(f"書{k + 1}", title, color, size)
            if k == 0:
                p = put(it, -(a + 190), b * 0.2 + 90, (130, 100), 130, size[2] / 2)
            elif p is not None:
                it.at, it.yaw = (p[0] + 3 * (-1) ** k, p[1] + 2 * k, floor + z + size[2] / 2), yaw + (3, -4, 5)[k - 1]
                items.append(it)
            z += size[2]
        L = _lamp(light)
        if (q := put(L, -(a + 390), b * 0.2 + 230, (120, 80), 420, 0, 20)) is not None:
            head = np.radians(L.yaw)
            lamp = np.array([q[0] + 105 * np.cos(head), q[1] + 105 * np.sin(head), floor + 345])
        put(_plant(), a + 330, b * 0.2 + 260, (150, 150), 330, 53)
        put(_mug(), a + 130, b * 0.3 + 40, (72, 45), 100, 47.5, -35)
        put(_phone(), a + 160, -(b + 10), (60, 90), 10, 4, -14)
        put(_pencil(), -(a + 170), -(b * 0.6 + 40), (110, 30), 8, 3.6, 12)
    return Stage("desk", items, lo, hi, floor, back, right, space, window, -back, lamp if lamp is not None else mid + back * b + (0, 0, floor + 500), low, low + 2600)


def _fixture(at, on, size=600.0):
    """嵌在天花板的方形燈具：外框、反光板、3 支燈管、格柵。at＝天花板上的中心。"""
    a, h = size / 2, 70.0
    white, bar = dict(color="#F1F1EE"), dict(color="#C9CCD0", finish="metal")
    M = [_box((size + 24, 14, h), (0, s * (a + 5), -h / 2), 2, **white) for s in (-1, 1)] + [_box((14, size + 24, h), (s * (a + 5), 0, -h / 2), 2, **white) for s in (-1, 1)]
    M.append(_sheet((-a, a, -8), (size, 0, 0), (0, -size, 0), color="#F4F7FA", glow=0.8 if on else 0.0))
    M += [_tube([(x, -a + 15, -34), (x, 0, -34), (x, a - 15, -34)], 13, color="#FFFFFF", glow=1.0 if on else 0.0) for x in (-size * 0.32, 0, size * 0.32)]
    M += [_box((size, 2.5, 22), (0, y, -h + 13), 0.5, **bar) for y in np.linspace(-a, a, 8)[1:-1]] + [_box((2.5, size, 22), (x, 0, -h + 13), 0.5, **bar) for x in (-size * 0.16, size * 0.16)]
    return Item("頂燈", M, tuple(at), shadow=False)


def _room(lo, hi, floor, back, right, space, height, lamp, has_window, light, busy, props):
    A, B = np.min([x for x, _ in busy], 0), np.max([x for _, x in busy], 0)
    fixed = None if isinstance(has_window, bool) else has_window     # 指定了窗戶的位置（config.Window）
    if space is None:                                               # 至少 3.2 × 3.2 m，四周留走道
        c, e = (A + B)[:2] / 2, np.maximum((B - A)[:2] / 2 + 900, 1600)
        space = np.array([c - e, c + e])
        if fixed:                                                   # 牆就在窗戶那裡：最近的那面牆移過去
            side, k = np.unravel_index(abs(space - fixed.at[:2]).argmin(), (2, 2))
            space[side, k] = fixed.at[k]
    (x0, y0), (x1, y1) = space = tuple(np.array(p, float) for p in space)
    top = floor + height if height else max(floor + 2500, B[2] + 150)
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, floor])
    items = [Item("地板", [_sheet((x0, y0, floor), (x1 - x0, 0, 0), (0, y1 - y0, 0), color="#B98F63", finish="planks", tile=1400)], shadow=False)]
    walls, H = [], top - floor
    for n, o, u in (((0, 1, 0), (x1, y0), (x0 - x1, 0)), ((0, -1, 0), (x0, y1), (x1 - x0, 0)), ((1, 0, 0), (x0, y0), (0, y1 - y0)), ((-1, 0, 0), (x1, y1), (0, y0 - y1))):
        n, o, u = np.array(n, float), np.array([*o, floor], float), np.array([*u, 0], float)
        long = np.linalg.norm(u)
        walls.append((n, o, u, long))
        items.append(Item(f"牆{len(walls)}", [_sheet(o, u, (0, 0, H), color="#EAE4D9", finish="wall")], shadow=False))
        base = _sheet(o + 8 * n, u, (0, 0, 90), color="#F6F3EC")
        items.append(Item(f"踢腳板{len(walls)}", [base], shadow=False))
    items.append(Item("天花板", [_sheet((x0, y1, top), (x1 - x0, 0, 0), (0, y0 - y1, 0), color="#F7F5F0", finish="wall")], shadow=False))
    # 窗戶放在最空的牆；一樣空時，先選使用者對面的牆，再選兩側
    def clear(w):
        n, o, u, long = w
        m, half = o + u / 2, abs(u) / long * min(700, long * 0.4) + abs(n) * 350
        hit = sum(1 for a, b in busy if (b[:2] > (m - half)[:2]).all() and (a[:2] < (m + half)[:2]).all() and b[2] > floor + 950)
        return hit, n @ back > -0.5, abs(n @ back) < 0.5 and n @ right > 0
    window = None
    if fixed:
        at = np.array(fixed.at, float)
        n, o, *_ = min(walls, key=lambda w: abs((at - w[1]) @ w[0]))
        window = at - ((at - o) @ n) * n
        items.append(_window(window, n, *fixed.size, not is_day(light), plain=True))
        if is_day(light):
            items.append(_shade(walls[[w[0] is n for w in walls].index(True)], window, fixed.size, floor, top))
            next(i for i in items if i.name == "天花板").shadow = True  # 主光比天花板高，不擋的話會從上面漏進來
    elif has_window:
        n, o, u, long = min(walls, key=clear)
        wide, tall = min(1500.0, 0.7 * long), 1200.0
        window = o + u / 2 + np.array([0, 0, min(950 + tall / 2, H - tall / 2 - 200)])
        items.append(_window(window, n, wide, tall, not is_day(light)))
    lamp = np.array([*(c[:2] if lamp is None else lamp), top], float)
    items.append(_fixture(lamp, lamp_on(light)))
    lamp = lamp - (0, 0, 90)
    if props:
        yaw = _yaw(right)
        ends = lambda s, t: c + right * s * (abs(right) @ (*(x1 - x0, y1 - y0), 0)) / 2 + back * t * (abs(back) @ (*(x1 - x0, y1 - y0), 0)) / 2
        put = lambda it, at, h2, height, lift, turn=0.0: _put(items, busy, it, at, h2, height, lift, yaw + turn, back, right, floor, space)
        put(_plant(2.2), ends(0.8, 0.8), (470, 470), 800, 53 * 2.2)
        if (p := put(_carton(380, 300, 260), ends(-0.7, 0.75), (210, 170), 260, 130, 8)) is not None:
            z = 260.0
            for k, (title, color, size) in enumerate((("WORLD ATLAS", "#2F4A73", (235, 170, 34)), ("SMALL MACHINES", "#A8483E", (200, 145, 24)))):
                it = _book(f"書{k + 1}", title, color, size)
                it.at, it.yaw = (p[0], p[1], floor + z + size[2] / 2), yaw + 10 * k - 6
                items.append(it)
                z += size[2]
        put(_ball(110), ends(0.35, -0.55), (110, 110), 220, 110)
    return Stage("room", items, lo, hi, floor, back, right, space, window, n, lamp, floor, top, tuple(fixed.size) if fixed else None)


# ---- 畫出來 ----
def add(scene, stage: Stage, M: float, hide=lambda h: None) -> dict:
    """M＝1 mm 畫成多大。回傳 {名稱: (座標框, [網格])}。"""
    return _draw(scene, stage.items, M)


def relight(scene, drawn: dict, stage: Stage, M: float):
    """只換光線：重畫燈、窗和擋日光的牆，其他東西留著。stage 是照新的光線擺的；drawn 會跟著更新。"""
    for n in LIT:
        if n in drawn:
            drawn.pop(n)[0].remove()
    drawn.update(_draw(scene, [it for it in stage.items if it.name in LIT], M))


def _draw(scene, items, M):
    out = {}
    for it in items:
        frame = scene.add_frame(f"/scenery/{it.name}", show_axes=False, position=np.array(it.at) * M, wxyz=(np.cos(np.radians(it.yaw) / 2), 0, 0, np.sin(np.radians(it.yaw) / 2)))
        out[it.name] = frame, [_add(scene, f"/scenery/{it.name}/{k}", m, M, it.shadow) for k, m in enumerate(it.meshes)]
    return out


def _add(scene, name, m: Mesh, M, shadow):
    v, f, n, *_ = look.shade(m.v, m.f)
    if m.image is None:
        return look.add_mesh(scene, name, v * M, f, n, _hex(m.color), m.opacity, finish=m.finish, mm=v, tile=m.tile, shadow=shadow and not m.glow, glow=m.glow)
    a, b, w, h = m.fit
    p, q = v @ np.array(a, float), v @ np.array(b, float)
    uv = np.stack([(p - p.min()) / w, (q - q.min()) / h], 1)
    glow = dict(emissiveTexture=m.image, emissiveFactor=[m.glow] * 3) if m.glow else {}
    mat = PBRMaterial(baseColorTexture=m.image, baseColorFactor=[0, 0, 0, 1.0] if m.glow else [1.0, 1, 1, 1], metallicFactor=0.0, roughnessFactor=0.65, **glow)
    t = trimesh.Trimesh((v * M).astype(np.float32), f, vertex_normals=n, process=False, visual=trimesh.visual.TextureVisuals(uv=uv, material=mat))
    return scene.add_mesh_trimesh(name, t, cast_shadow=shadow and not m.glow)


def _glow(mode, big, screen):
    """室內燈開或關時，四周的 (環境光, 補光, 輪廓光)。全關又沒有發光的畫面時留一點光，才看得到東西。"""
    if lamp_on(mode):
        return (0.42, 0.35, 0.2) if big else (0.08, 0.22, 0.04)
    return (0.004, 0.0, 0.0) if screen else (0.05, 0.08, 0.0)


def light(scene, stage: Stage, mode: str, M: float, screen=False, level=1.0):
    """白天：窗外進來的主光＋室內反射光。開燈：頂燈（房間）或檯燈（書桌）。都沒有：只有發光的畫面（screen）照亮四周（screen_light）。

    level：白天的反射光有多亮，0～1（daylight.py）。回傳 dim(level)，之後用它改；主光被擋住多少由影子決定。"""
    big, day, on = stage.kind == "room", is_day(mode), lamp_on(mode)
    mid, corners = (stage.lo + stage.hi) / 2, [(x, y) for x in (stage.space[0][0], stage.space[1][0]) for y in (stage.space[0][1], stage.space[1][1])]
    cool = (225, 235, 255) if day or (on and big) else (150, 170, 220)

    def spot(name, src, aim, angle, color, power):
        way = aim - src
        dist = np.linalg.norm(way)
        way = way / dist
        reach = max(np.linalg.norm(np.array([*p, stage.floor]) - src) for p in corners)
        angle = angle if angle else np.clip(np.arctan(0.75 * np.linalg.norm(np.subtract(*stage.space)) / dist), 0.35, 1.0)
        scene.add_light_spot(f"/lights/{name}", color=color, position=tuple(src * M), direction=tuple(way), angle=float(angle), penumbra=0.6, decay=2.0,
                             distance=float(2.5 * reach * M), intensity=float(power * (dist * M) ** 2), cast_shadow=True)

    scene.configure_default_lights(False)
    for name in ("sun", "lamp"):                       # 換光線時，上一種的燈要拿掉
        scene.remove_by_name(f"/lights/{name}")
    if day:
        src = stage.window - stage.inward * (1500 if big else 500) + np.array([0, 0, 1500 if big else 900]) + (0 if big else 500) * stage.right
        spot("sun", src, np.array([*np.mean(corners, 0), stage.floor + 300]) if big else np.array([mid[0], mid[1], stage.floor]), None, (255, 246, 232), 5.0)
    if on:                                             # 日光燈管、檯燈
        spot("lamp", stage.lamp, np.array([*stage.lamp[:2], stage.floor]) if big else np.array([mid[0], mid[1], stage.floor]), np.radians(76 if big else 72), (244, 248, 255) if big else (255, 205, 150), 2.9 if big else 2.6)
    low = np.array(_glow(mode, big, screen))
    full = np.maximum(low, (0.7, 0.45, 0.25)) if day else low
    fill = scene.add_light_directional("/lights/fill", color=cool, intensity=0.0, position=tuple(-stage.back + 0.6 * stage.right + (0, 0, 0.9)))
    rim = scene.add_light_directional("/lights/rim", color=cool, intensity=0.0, position=tuple(stage.back - 0.7 * stage.right + (0, 0, 0.8)))

    def dim(level):
        k = low + (full - low) * level
        scene.configure_environment_map("apartment", environment_intensity=float(k[0]))
        fill.intensity, rim.intensity = float(k[1]), float(k[2])
    dim(level)
    return dim


GAIN = 6.0                                # 關燈時眼睛會適應：畫面照出來的光放大幾倍
SPLIT = (3, 2)                            # 發光的畫面分成幾格，每格一盞燈，近的牆上才不會有亮斑


def screen_light(scene, stage, name, image, corners, M):
    """發光的畫面照亮四周：每格的強度＝平均亮度 × 面積（和真的漫射面相同），顏色＝那一格的平均色；再加牆面來回反射的微光。回傳燈。

    corners：左下、右下、右上、左上。"""
    a, b, c, d = np.array(corners, float)
    n = np.cross(b - a, d - a)
    area, n = np.linalg.norm(n), n / np.linalg.norm(n)
    linear, out, total = look._linear(np.asarray(image, float)[::8, ::8]), [], np.zeros(3)
    srgb = lambda c: tuple(int(round(255 * (1.055 * v ** (1 / 2.4) - 0.055 if v > 0.0031308 else 12.92 * v))) for v in c)
    for i, rows in enumerate(np.array_split(linear, SPLIT[1], 0)):
        for k, cell in enumerate(np.array_split(rows, SPLIT[0], 1)):
            u, v = (k + 0.5) / SPLIT[0], 1 - (i + 0.5) / SPLIT[1]
            at = (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v
            L = cell.reshape(-1, 3).mean(0)
            top, part = max(L.max(), 1e-6), area / np.prod(SPLIT)
            total += L * part
            out.append(scene.add_light_spot(f"{name}/{i}{k}", color=srgb(L / top), position=tuple((at + 5 * n) * M), direction=tuple(n), angle=float(np.radians(88)), penumbra=1.0, decay=2.0,
                                            intensity=float(GAIN * top * part * M * M), cast_shadow=False))
    # 反射：全部的光 π·total 平均打在房間表面，牆面反射率約 0.6，來回反射後的照度
    (x0, y0), (x1, y1) = stage.space
    w, l, h = x1 - x0, y1 - y0, stage.top - stage.low
    bounce = GAIN * np.pi * total * (0.6 / 0.4) / (2 * (w * l + w * h + l * h))
    top = max(bounce.max(), 1e-9)
    return [*out, scene.add_light_ambient(f"{name}/bounce", color=srgb(bounce / top), intensity=float(top))]


def clear(stage, at):
    """開場的相機不要卡在天花板和燈具的高度：在房間裡就降到燈的下面。"""
    at = np.array(at, float)
    if stage and stage.kind == "room" and stage.top - 300 < at[2] < stage.top + 200 and (at[:2] > stage.space[0]).all() and (at[:2] < stage.space[1]).all():
        at[2] = stage.top - 300
    return at


def standing(stage_or_none, lo, hi, view, floor=None):
    """沒寫 eyes 時的第一人稱：站在使用者那一側看機構。回傳 (眼睛, 看哪裡)，mm。"""
    lo, hi = np.array(lo, float), np.array(hi, float)
    mid = (lo + hi) / 2
    back, _ = _axes(view)
    s = stage_or_none
    if s and s.kind == "desk":
        z = max(s.floor + 480, mid[2] + 150)
    elif floor is not None or s:
        z = (s.floor if s else floor) + STAND
    else:
        z = mid[2] + 0.4 * np.linalg.norm(hi - lo)
    away = max(1.1 * np.linalg.norm(hi - lo), 450.0 if s and s.kind == "desk" else 0.0)
    p = np.array([*(mid - back * (away + abs(back) @ (hi - lo) / 2))[:2], z])
    if s and s.kind == "room":
        p[:2] = np.clip(p[:2], s.space[0] + 250, s.space[1] - 250)
    return p, mid


# ---- 第一人稱 ----
def enter(client, at, look_at, M, fov=FOV):
    """把這個瀏覽器的視角放到眼睛的位置。之後拖曳＝轉頭，WASD＝走動（webpage.py）。"""
    at, d = np.array(at, float), np.subtract(look_at, at)
    d, r, cam = d / max(np.linalg.norm(d), 1e-9), EYE * M, client.camera
    with client.atomic():
        cam.min_orbit_distance = r
        cam.max_orbit_distance = 1e4
        cam.position = tuple(at * M)
        cam.look_at = tuple(at * M + r * d)
        cam.max_orbit_distance = r
        cam.fov = float(np.radians(fov))


def save(client):
    c = client.camera
    return np.array(c.position), np.array(c.look_at), float(c.fov)


def leave(client, was):
    cam = client.camera
    with client.atomic():
        cam.max_orbit_distance = 1e4
        cam.min_orbit_distance = 0.01
        cam.position = tuple(was[0])
        cam.look_at = tuple(was[1])
        cam.fov = was[2]
