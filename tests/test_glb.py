"""GLB 動畫：自己解開檔案、照 glTF 的規則內插，位置要和精確求解器一樣。"""
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

pytest.importorskip("cadgen")
from cad_motion.animate import export
from cad_motion.cli import main
from cad_motion.config import ConfigError, load
from cad_motion.geometry import load_pieces
from cad_motion.glb import HOLD, SECONDS, ease, timeline
from cad_motion.interference import Route

EX = Path(__file__).resolve().parents[1] / "skills/cad-motion/examples/crank_press/mechanism.toml"
Z_UP = Rotation.from_euler("x", 90, degrees=True).as_matrix()


class Glb:
    def __init__(self, path):
        b = path.read_bytes()
        magic, version, size = struct.unpack_from("<4sII", b)
        n, = struct.unpack_from("<I", b, 12)
        m, kind = struct.unpack_from("<I4s", b, 20 + n)
        assert (magic, version, size, kind) == (b"glTF", 2, len(b), b"BIN\0") and 28 + n + m == len(b)
        self.j, self.bin = json.loads(b[20:20 + n]), b[28 + n:]

    def read(self, i):
        a = self.j["accessors"][i]
        v, k = self.j["bufferViews"][a["bufferView"]], {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        assert v["byteOffset"] % 4 == 0 and v["byteLength"] == a["count"] * k * 4
        x = np.frombuffer(self.bin, {5125: "<u4", 5126: "<f4"}[a["componentType"]], a["count"] * k, v["byteOffset"]).reshape(-1, k)
        if "min" in a:
            assert np.allclose(x.min(0), a["min"]) and np.allclose(x.max(0), a["max"])
        return x.astype(float)

    def node(self, name):
        return next(i for i, n in enumerate(self.j["nodes"]) if n["name"] == name and "mesh" not in n)

    def points(self, name):
        """零件底下所有頂點，節點座標（m）。"""
        return np.concatenate([self.read(self.j["meshes"][self.j["nodes"][c]["mesh"]]["primitives"][0]["attributes"]["POSITION"]) for c in self.j["nodes"][self.node(name)]["children"]])

    def world(self, name, clip=None, t=0.0):
        """頂點在某一刻的位置，換回 mm、Z 朝上。clip=None：還沒播放時。"""
        n = self.j["nodes"][self.node(name)]
        trs = {"translation": np.array(n["translation"]), "rotation": Rotation.from_quat(n.get("rotation", [0, 0, 0, 1])), "scale": np.array(n.get("scale", [1, 1, 1]))}
        for c in clip["channels"] if clip else []:
            if c["target"]["node"] == self.node(name):
                s = clip["samplers"][c["sampler"]]
                T, v, path = self.read(s["input"])[:, 0], self.read(s["output"]), c["target"]["path"]
                assert (np.diff(T) > 0).all() and T[0] == 0
                if s["interpolation"] == "STEP":
                    trs[path] = v[np.searchsorted(T, t, "right") - 1]
                else:
                    trs[path] = Slerp(T, Rotation.from_quat(v))(t) if path == "rotation" else np.array([np.interp(t, T, v[:, k]) for k in range(3)])
        up = Rotation.from_quat(self.j["nodes"][0]["rotation"]).as_matrix()
        return (trs["rotation"].apply(self.points(name) * trs["scale"]) + trs["translation"]) @ up.T @ Z_UP.T * 1000


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    out = tmp_path_factory.mktemp("glb") / "turn.glb"
    cfg = load(EX)
    export(cfg, next(iter(cfg.motions)), None, out)
    return cfg, Glb(out)


def test_playback_follows_the_exact_solver(made):
    """隨機時刻（多半落在兩格之間）的每個頂點，和精確求解器比。"""
    cfg, g = made
    mo = next(iter(cfg.motions.values()))
    rng, V = np.random.default_rng(0), {}
    for p in {q.part for q in load_pieces(cfg)}:
        V[p] = np.concatenate([q.v for q in load_pieces(cfg) if q.part == p])
    for clip, setup in zip(g.j["animations"], mo.setups or list(cfg.setups) or [None], strict=True):
        r = Route(cfg, setup, mo.steps)
        n = len(r.scale)
        for t in rng.uniform(0, n * SECONDS, 12):
            s = min(int(t / SECONDS), n - 1)
            s += float(ease(t / SECONDS - s))
            R, d = r.poses([s])
            for when in (t, 2 * n * SECONDS + HOLD - t):                  # 去程，和倒著回來的同一個位置
                for k, p in enumerate(r.names):
                    if p in V:
                        lo, hi = (V[p] @ R[0, k].T + d[0, k]).min(0), (V[p] @ R[0, k].T + d[0, k]).max(0)
                        got = g.world(p, clip, when)
                        assert np.abs(got.min(0) - lo).max() < 0.1 and np.abs(got.max(0) - hi).max() < 0.1


def test_opens_at_the_first_frame_with_every_clip_complete(made):
    """還沒播放時停在第一段起點；每段都寫齊同樣的零件，換段才不會留下上一段的位置。"""
    cfg, g = made
    A = g.j["animations"]
    assert len({c["name"] for c in A}) == len(A) == len(cfg.setups)
    assert len({frozenset((c["target"]["node"], c["target"]["path"]) for c in a["channels"]) for a in A}) == 1
    for p in {q.part for q in load_pieces(cfg)}:
        assert np.allclose(g.world(p), g.world(p, A[0], 0.0), atol=1e-3)


def test_parts_left_out_of_a_setup_are_hidden(made):
    cfg, g = made
    size = {(a["name"], p): np.ptp(g.world(p, a, 1.0), 0).max() for a in g.j["animations"] for s in cfg.setups.values() for p in s.omit}
    assert size and {a["name"].split()[-1] for a in g.j["animations"] for p in [k[1] for k in size] if size[a["name"], p] < 1e-3} == {n for n, s in cfg.setups.items() if s.omit}
    assert max(size.values()) > 1


def test_timeline_is_eased_and_returns():
    T, S = timeline([90, 1])
    assert T[-1] == pytest.approx(2 * (2 * SECONDS + HOLD)) and S[0] == S[-1] == 0 and S.max() == 2
    assert (np.diff(T) > 0).all() and np.interp(SECONDS / 2, T, S) == pytest.approx(0.5, abs=0.01)
    assert np.diff(S[T <= SECONDS]).max() * 90 <= 2.0 + 1e-9                # 一格最多 2 倍起始取樣


def test_stl_parts_can_be_animated_but_not_as_step(tmp_path):
    import trimesh
    trimesh.creation.box((10, 10, 10)).export(tmp_path / "a.stl")
    (tmp_path / "m.toml").write_text("""schema = 1
name = "滑動"
[parts.base]
fixed = true
[parts.a]
source = { stl = "a.stl" }
density = { g_cm3 = 1 }
[joints.d]
type = "slider"
parent = "base"
child = "a"
at = [0, 0, 0]
axis = [1, 0, 0]
range = [0, 40]
stops = ["頭", "尾"]
[drives.d]
joint = "d"
[motions.go]
steps = [{ d = "min" }, { d = "max" }]
""", encoding="utf-8")
    assert main(["animate", str(tmp_path / "m.toml")]) == 0
    g = Glb(tmp_path / "out/go.glb")
    a, = g.j["animations"]
    assert g.world("a", a, SECONDS + HOLD / 2).max(0) == pytest.approx([45, 5, 5], abs=1e-3)
    for name in ("go.step", "go.gif"):
        with pytest.raises(ConfigError, match="glb"):
            export(load(tmp_path / "m.toml"), "go", None, tmp_path / name)
