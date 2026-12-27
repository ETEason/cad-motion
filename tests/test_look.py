import numpy as np
import trimesh

from cad_motion import look, webpage


def tube(split):
    """圓柱側面；split：每一格用哪條對角線切。故意切得不規則。"""
    n, r = 24, 10.0
    a = np.arange(n) * 2 * np.pi / n
    ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    v = np.r_[np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, 200.0)]]
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [[i, j, n + j], [i, n + j, n + i]] if split[i] else [[i, j, n + i], [j, n + j, n + i]]
    return v, np.array(f)


def test_round_faces_are_smooth():
    v, f = tube(np.random.default_rng(0).random(24) > 0.5)
    V, F, N, E, _ = look.shade(v, f)
    want = V * [1, 1, 0] / 10
    assert np.degrees(np.arccos(np.clip((N * want).sum(1), -1, 1))).max() < 0.5
    assert len(V) == 48 and len(E) == 48                         # 只有上下兩圈是輪廓線


def test_box_keeps_sharp_edges():
    m = trimesh.creation.box((10, 20, 30))
    V, F, N, E, src = look.shade(m.vertices, m.faces)
    assert len(V) == 24 and len(E) == 12
    assert np.allclose(np.abs(N).max(1), 1) and np.allclose(V, m.vertices[src])
    assert np.allclose(trimesh.Trimesh(V, F, process=False).volume, 6000)


def test_separate_faces_are_joined():
    """STEP 的每個面各有自己的頂點，位置相同就當作相接。"""
    m = trimesh.creation.box((10, 20, 30))
    V, F, N, E, _ = look.shade(m.vertices[m.faces].reshape(-1, 3), np.arange(36).reshape(12, 3))
    assert len(V) == 24 and len(E) == 12


def test_empty_and_flat_triangles():
    v = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])
    assert [len(x) for x in look.shade(v, np.array([[0, 1, 2]]))] == [0] * 5
    V, F, N, E = look.join([look.shade(v, np.array([[0, 1, 2]])), look.shade(*tube([True] * 24))[:5]])
    assert len(V) == 48 and F.max() == 47


def test_mjviser_shapes_keep_color():
    make = lambda: trimesh.Trimesh(*tube([True] * 24), process=False, vertex_colors=np.tile([10, 20, 30, 255], (48, 1)))
    m = look.smooth(make)()
    assert (m.visual.vertex_colors == [10, 20, 30, 255]).all() and "vertex_normals" in m._cache.cache


def test_page_script_is_inserted():
    from pathlib import Path

    import viser

    f = webpage._Page(Path(viser.__file__).parent / "client/build/index.html")
    old, new = Path(f).read_bytes() if type(f) is Path else open(f, "rb").read(), f.read_bytes()
    assert webpage.script(webpage.KEYS).encode() in new and new.count(b"</head>") == old.count(b"</head>")
    assert old.count(webpage.UNPACK) == 1 and new.count(webpage.KEEP) == 1       # viser 改版後找不到，圓面會有條紋
