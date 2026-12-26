"""曲柄滑塊的滑桿計算頁。開啟：uv run --extra cad cad-motion calc skills/cad-motion/examples/crank_press/calc.py"""
from math import asin, cos, degrees, pi, radians, sin, sqrt

from cad_motion.calc import Cad, Eye, Input, Output, Part, Plot, Rod, Scenario, Scene

TITLE = "曲柄滑塊"
VIEW = (0.4, -1, 0.5)
SCENE = Scene(use="desk")                              # 放在書桌上看；畫面上可以換
SCENARIOS = {"慢慢轉": Scenario({"rpm": 20}, light="day"), "夜燈下": Scenario(light="night", eye="坐著看")}
R0, L0 = 25.0, 90.0                                    # crank_press.step 是用這組尺寸建的

INPUTS = {
    "angle": Input("曲柄角度", 60, 0, 360, "度", 1, "位置"),
    "rpm": Input("轉速", 60, 0, 300, "rpm", 5, "位置"),
    "r": Input("曲柄半徑", R0, 10, 40, "mm", 0.5, "尺寸（改了要重建模型）"),
    "l": Input("連桿長", L0, 45, 150, "mm", 1, "尺寸（改了要重建模型）"),
}
OUTPUTS = {
    "x": Output("滑塊位置", "mm", note="曲柄轉軸到滑塊插銷"),
    "speed": Output("滑塊速度", "mm/s"),
    "stroke": Output("行程", "mm", group="整圈"),
    "swing": Output("連桿最大擺角", "度", hi=30, group="整圈", note="太斜會讓滑塊卡在導軌"),
}
PLOTS = [Plot("滑塊位置", "angle", ["x"]), Plot("滑塊速度", "angle", ["speed"]), Plot("連桿最大擺角", "l", ["swing"])]


def compute(p):
    t = radians(p.angle)
    if p.r >= p.l:
        raise ValueError("連桿要比曲柄半徑長")
    root = sqrt(p.l ** 2 - (p.r * sin(t)) ** 2)
    return {
        "x": p.r * cos(t) + root,
        "speed": -(p.r * sin(t) + p.r ** 2 * sin(t) * cos(t) / root) * p.rpm * 2 * pi / 60,
        "stroke": 2 * p.r, "swing": degrees(asin(p.r / p.l)),
        "pin": (p.r * cos(t), 0, p.r * sin(t)), "lean": degrees(asin(p.r * sin(t) / p.l)),      # 給 scene 用
    }


STEP = "crank_press.step"
PARTS = {
    "base": Cad(STEP, labels=["Base"], label="底座", opacity=0.5), "crank": Cad(STEP, labels=["Crank"], label="曲柄", color="#F28C28"),
    "rod": Cad(STEP, labels=["Rod"], label="連桿", color="#3B7DD8"), "slider": Cad(STEP, labels=["Slider"], label="滑塊", color="#2FA36B"),
}


def scene(p, r):
    wrist = (r.x, 0, 0)
    dx = lambda new, old: tuple(a - b for a, b in zip(new, old))
    r_changed = "" if p.r == R0 else f"曲柄半徑改成 {p.r:g}（模型是 {R0:g}）"
    l_changed = "" if p.l == L0 else f"連桿長改成 {p.l:g}（模型是 {L0:g}）"
    return [
        Part("base"),
        Part("crank", deg=p.angle, axis=(0, -1, 0), instead=[Rod((0, 0, 0), r.pin, 12, "#F28C28")], why=r_changed),
        Part("rod", deg=-r.lean, about=(R0, 0, 0), axis=(0, -1, 0), shift=dx(r.pin, (R0, 0, 0)), instead=[Rod(r.pin, wrist, 10, "#3B7DD8")], why=l_changed),
        Part("slider", shift=dx(wrist, (R0 + L0, 0, 0)), instead=[Rod((r.x - 20, 0, 0), (r.x + 20, 0, 0), 20, "#2FA36B")]),
        Eye("坐著看", (50, -560, 330), (50, 0, 0)),
    ]
