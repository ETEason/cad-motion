"""曲柄滑塊：曲柄轉一圈，滑塊來回一次。mm；曲柄轉軸在原點，滑塊沿 X 走。參考姿勢：曲柄 0°、滑塊在最遠端。

產生 crank_press.step：uv run --extra cad python skills/cad-motion/examples/crank_press/model.py
"""
from cadgen import build123d as bd
from cadgen import step

R, L = 25.0, 90.0            # 曲柄半徑、連桿長
PIN, GAP = 8.0, 0.2          # 插銷直徑、單邊間隙


def box(x0, x1, y0, y1, z0, z1):
    return bd.Box(x1 - x0, y1 - y0, z1 - z0, align=bd.Align.MIN).moved(bd.Location((x0, y0, z0)))


def cyl(x, y0, y1, d, z=0.0):
    """沿 Y 的圓柱。"""
    return bd.Solid.make_cylinder(d / 2, y1 - y0, bd.Plane((x, y0, z), z_dir=(0, 1, 0)))


def named(shape, label):
    s, = shape.solids()
    s.label = label
    return s


@step(out="crank_press.step")
def crank_press():
    base = box(-45, 145, 10, 18, -40, 40) - cyl(0, 9, 19, 10 + 2 * GAP)
    for z0, z1 in ((12.8, 21), (-21, -12.8)):                       # 上下導軌
        base += box(40, 145, 2, 10.5, z0, z1)
    crank = cyl(0, 2, 8, 2 * R + 14) + cyl(0, 7, 18, 10) + cyl(R, -8, 3, PIN)
    rod = box(R, R + L, -5, 1, -6, 6) + cyl(R, -5, 1, 18) + cyl(R + L, -5, 1, 18)
    rod -= cyl(R, -6, 2, PIN + 2 * GAP) + cyl(R + L, -6, 2, PIN + 2 * GAP)
    x = R + L
    slider = box(x - 20, x + 20, 2, 9.5, -12.5, 12.5) + cyl(x, -8, 3, PIN)
    stop = box(133, 141, 2, 9.5, -12, 12)                           # 故意擋路的擋塊
    return bd.Compound(label="crank_press", children=[
        named(base, "Base"), named(crank, "Crank"), named(rod, "Rod"), named(slider, "Slider"), named(stop, "Stop")])


if __name__ == "__main__":
    crank_press()
