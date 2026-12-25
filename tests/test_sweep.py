"""網格掃描：和手算的方塊距離比對；CPU 和 GPU 結論要一樣。"""
import numpy as np
import pytest

wp = pytest.importorskip("warp")
from cad_motion import sweep  # noqa: E402

DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])


def box(size, at=(0, 0, 0)):
    c = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * size + at
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return c[np.array([t for a, b, c_, d in q for t in ((a, b, c_), (a, c_, d))])]


def pose(R=np.eye(3), t=(0, 0, 0)):
    return np.array([R], float), np.array([t], float)


def rot(axis, deg):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.array(axis) * np.radians(deg)).as_matrix()


@pytest.mark.parametrize("device", DEVICES)
def test_box_gaps(device):
    a, b = (sweep.Tri(box((10, 10, 10), (500, 0, 0)), device), sweep.Tri(box((4, 4, 4), (500, 0, 0)), device))
    for t, want in (((8, 0, 0), 1.0), ((8, 8, 0), np.sqrt(2)), ((8, 8, 8), np.sqrt(3)), ((6, 0, 0), 0.0), ((30, 0, 0), 5.0)):
        g, lo, _ = sweep.scan(a, b, pose(t=t), pose(t=t), pose(t=t), 5.0, 0.01)
        assert g[0] == pytest.approx(want, abs=1e-4) and lo[0] == pytest.approx(want, abs=1e-4)
    # 邊對邊：轉 45° 的方塊，稜線離面 1
    R = rot((0, 0, 1), 45)
    c = np.array([500, 0, 0])
    t = c - R @ c + np.array([5 + 2 * np.sqrt(2) + 1, 0, 0])
    assert sweep.scan(a, b, pose(R, t), pose(R, t), pose(R, t), 5.0, 0.01)[0][0] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_interval_bound_sees_what_the_midpoint_misses(device):
    """中點間隙 1，但區間一端移近 1.5：下限必須變成負的。"""
    a, b = sweep.Tri(box((10, 10, 10)), device), sweep.Tri(box((4, 4, 4)), device)
    m, l, r = pose(t=(8, 0, 0)), pose(t=(6.5, 0, 0)), pose(t=(9.5, 0, 0))
    g, lo, _ = sweep.scan(a, b, m, l, r, 5.0, 0.01)
    assert g[0] == pytest.approx(1.0, abs=1e-4) and lo[0] == pytest.approx(1 - 1.5 * sweep.SLACK, abs=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_depth(device):
    a, b = sweep.Tri(box((10, 10, 10)), device), sweep.Tri(box((4, 4, 4)), device)
    assert sweep.depth(a, b, pose(t=(6, 0, 0)))[0] == pytest.approx(1.0, abs=1e-3)
    assert sweep.depth(a, b, pose(t=(8, 0, 0)))[0] == 0


@pytest.mark.parametrize("device", DEVICES)
def test_parallel_faces_are_not_an_intersection(device):
    """相隔 0.2 的平行面，轉任何角度都不能誤判成相交（wp.intersect_tri_tri 單精度會）。"""
    a, b = sweep.Tri(box((30, 30, 10), (300, 200, 1700)), device), sweep.Tri(box((24, 180, 10), (300, 200, 1700)), device)
    R = np.array([rot((0, 0, 1), d) for d in np.linspace(0, 180, 721)])
    c = np.array([300, 200, 1700.0])
    X = R, c - R @ c + np.array([0, 0, 10.2])
    g, _, _ = sweep.scan(a, b, X, X, X, 1.0, 0.04)
    assert g.min() == pytest.approx(0.2, abs=2e-4) and g.max() == pytest.approx(0.2, abs=2e-4)
