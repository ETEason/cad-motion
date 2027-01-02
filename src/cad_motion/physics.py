"""設定檔 → MuJoCo 模型。只用來看重力、止擋、摩擦、拖拉；位置以精確求解器為準。

- 鎖定的關節直接做成剛性，不留自由度。
- 封閉迴路用 connect（軟約束，會有殘差）；平面機構一個就夠，否則沿軸再加一個。
- 起始姿勢一律由精確求解器給。
- 迴路接點本身的摩擦、阻尼 MuJoCo 的 connect 沒有，沒有模擬。
- 有 CAD 的零件，重量、重心、慣量由實體算（geometry.py）；沒有的用設定檔的 mass＋com，慣量由 visual 形狀估。
- 軸和孔不做碰撞，由關節表示；碰撞只看設定檔的 collision。
- 情境的道具（scenery.py）只有介面會放進來：它們會碰到機構、桌面、地板；機構自己不碰桌面和地板，結果和沒有情境時一樣。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import units as U
from .config import ConfigError, Shape
from .geometry import Inertia, Piece, hulls, inertias, load_pieces
from .solver import Mechanism, Pose, _screw, _unit, measure

TIMESTEP = 0.001
SOLREF = "0.004 1"             # 接觸、止擋；不可小於 2 × timestep
SOLIMP = "0.95 0.99 0.001"     # 接觸、止擋
# 迴路和連動要更硬：完整機構的左支架只靠 X 連桿撐著，接點差 0.01 mm，支架尾端就差約 0.1 mm。
LOOP_SOLREF = "0.003 1"        # 不可小於 2 × timestep
LOOP_SOLIMP = "0.999 0.9999 0.001"
# 關節摩擦：用 MuJoCo 預設值時，不管摩擦寫多大都會以固定速度慢慢滑（自鎖的蝸桿幾秒就滑到底）；這組值對 12 g 的旋鈕約每秒 0.003°。
FRICTION_SOLREF, FRICTION_SOLIMP = "0.003 1", "0.9999 0.9999 0.001"
STAND_IN, VISUAL, COLLIDE, SCENERY = "1", "2", "3", "5"     # geom group：有 CAD 時的簡化桿件（預設不顯示）、簡化外形、碰撞、情境（另外畫，不由 mjviser 顯示）
BIG, MANY = 10.0, 60          # 道具會碰到的 CAD 實體：至少這麼大（mm）、每個零件最多幾塊


def _s(v):
    return " ".join(f"{x:.12g}" for x in np.atleast_1d(v))


def _frame(axis) -> Rotation:
    """形狀的 Z 軸朝 axis，X 軸盡量朝世界 X。"""
    z = _unit(axis)
    x = np.array([1.0, 0, 0]) if abs(z[0]) < 0.99 else np.array([0, 1.0, 0])
    y = _unit(np.cross(z, x))
    return Rotation.from_matrix(np.array([np.cross(y, z), y, z]).T)


def _wxyz(r: Rotation):
    x, y, z, w = r.as_quat()
    return [w, x, y, z]


def _solid(s: Shape):
    """(體積, 對自身形心的慣量張量／質量)，mm。"""
    if s.box:
        a, b, c = s.box
        vol, d = a * b * c, np.array([b * b + c * c, a * a + c * c, a * a + b * b]) / 12
    else:
        r, h = s.cylinder
        vol, d = np.pi * r * r * h, np.array([(3 * r * r + h * h) / 12] * 2 + [r * r / 2])
    R = _frame(s.axis).as_matrix()
    return vol, R @ np.diag(d) @ R.T


def _inertia_per_mass(shapes: list[Shape]):
    """一組形狀（同密度）對共同形心的慣量／質量，mm²。"""
    v, I = zip(*(_solid(s) for s in shapes))
    v = np.array(v) / sum(v)
    p = np.array([s.at for s in shapes], float)
    p = p - v @ p
    return sum(w * (i + (q @ q) * np.eye(3) - np.outer(q, q)) for w, i, q in zip(v, I, p))


class Physics:
    def __init__(self, mech: Mechanism, pieces: list[Piece] | None = None, stage=None, solid=()):
        """stage：scenery.Stage；solid：情境裡固定的家具（Piece）。"""
        self.mech, self.cfg, self.stage, self.solid = mech, mech.cfg, stage, solid
        self.pieces = load_pieces(self.cfg) if pieces is None else pieces
        self.inertia = inertias(self.cfg, self.pieces, mech.parts)
        bare = [n for n in mech.parts if self._moves(n) and n not in self.inertia]
        missing = [f"parts.{n}.mass：物理模式要有重量，寫 mass = {{ kg = … }}，或寫 source 讓 CAD 算" for n in bare if self.cfg.parts[n].mass is None]
        missing += [f"parts.{n}.com：沒有 CAD 來源時要寫重心" for n in bare if self.cfg.parts[n].com is None]
        if missing:
            raise ConfigError("不能跑物理：\n  " + "\n  ".join(missing))
        for n in bare:
            p = self.cfg.parts[n]
            shapes = p.visual or self._rods(n)
            I = _inertia_per_mass(shapes) if shapes else np.eye(3) * (0.05 * mech.length) ** 2
            self.inertia[n] = Inertia(p.mass.kg, np.array(p.com, float), I * p.mass.kg)
        self._cad = {q.part for q in self.pieces}
        self._origin = {n: np.zeros(3) for n in mech.parts}
        for n in mech.order:
            j = self.cfg.joints[n]
            c = self.inertia[j.child].com if j.child in self.inertia else None
            self._origin[j.child] = np.array(j.at if j.at else self._origin[j.parent] if c is None else c, float)
        self.xml = self._build()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._dyn = [n for n in mech.moving if n not in mech.locks]
        self._qadr = {n: m.joint(n).qposadr[0] for n in self._dyn}
        by = {n for r in mech._rules for n in (r.joint, r.by)}
        self._linked = [(n, m.joint(n).id) for n in self._dyn if n in by and self.cfg.joints[n].stop_model == "limit"]
        for _, i in self._linked:
            m.jnt_limited[i] = 1
        self._hold = {k: m.equality(f"hold {k}").id for k in mech.drives}
        self.reset(mech.pose)

    # ---- 對外 ----
    def reset(self, pose: Pose):
        """放到精確求解器算出的姿勢，速度歸零。"""
        mujoco.mj_resetData(self.model, self.data)
        self._kept = {k: pose.joints[self.mech.drives[k]] for k, d in self.cfg.drives.items() if d.hold}
        self.release()
        self.place(pose)

    def place(self, pose: Pose):
        for n, a in self._qadr.items():
            self.data.qpos[a] = U.joint_to_si(self.cfg.joints[n].type, pose.joints[n])
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def hold(self, **drives: float):
        """用約束把驅動關節帶到指定值（軟約束，量測時請讀實際值）。"""
        for k, v in drives.items():
            i = self._hold[k]
            self.model.eq_data[i, 0] = U.joint_to_si(self.cfg.joints[self.mech.drives[k]].type, v)
            self.data.eq_active[i] = 1

    def release(self):
        for i in self._hold.values():
            self.data.eq_active[i] = 0
        self.hold(**self._kept)

    @property
    def unstable(self) -> bool:
        """數值發散了嗎？發散時 MuJoCo 會自己重設，之後的位置都不能看。"""
        W = mujoco.mjtWarning
        return any(self.data.warning[w].number for w in (W.mjWARN_BADQPOS, W.mjWARN_BADQVEL, W.mjWARN_BADQACC))

    def _interlock(self):
        """interlocks：極限跟著其他關節的位置變。"""
        L = self.mech.limits_at(self.joints())
        for n, i in self._linked:
            a, b, *_ = L[n]
            self.model.jnt_range[i] = [U.joint_to_si(self.cfg.joints[n].type, float(np.clip(v, -1e5, 1e5))) for v in (a, b)]

    def step(self, n=1):
        for _ in range(n):
            if self._linked:
                self._interlock()
            self.data.qfrc_applied[:] = 0
            for f in self.cfg.forces:
                if f.enabled and f.part in self.mech.parts:
                    b = self.model.body(f.part).id
                    p = self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ ((np.array(f.at) - self._origin[f.part]) * U.M)
                    mujoco.mj_applyFT(self.model, self.data, np.array(f.force, float), np.zeros(3), p, b, self.data.qfrc_applied)
            mujoco.mj_step(self.model, self.data)

    def joints(self) -> dict[str, float]:
        """關節值（度、mm）。"""
        q = {n: U.joint_from_si(self.cfg.joints[n].type, float(self.data.qpos[a])) for n, a in self._qadr.items()}
        return {**self.mech.locks, **q}

    def velocity(self, joint: str) -> float:
        a = self.model.joint(joint).dofadr[0]
        return U.joint_from_si(self.cfg.joints[joint].type, float(self.data.qvel[a]))

    def parts(self):
        """各零件從參考姿勢算起的位移 (R, t)，mm。和 Pose.parts 同一種表示。"""
        mujoco.mj_kinematics(self.model, self.data)
        out = {}
        for n in self.mech.parts:
            b = self.model.body(n).id
            R = self.data.xmat[b].reshape(3, 3).copy()
            out[n] = (R, self.data.xpos[b] / U.M - R @ self._origin[n])
        return out

    def measures(self) -> dict[str, float]:
        P, q = self.parts(), self.joints()
        return {k: measure(m, P, q) for k, m in self.cfg.measures.items() if m.part is None or m.part in P}

    def closure(self) -> float:
        """迴路接點的最大距離（mm）。"""
        P, gap = self.parts(), 0.0
        for l in self.cfg.loops:
            (Ra, ta), (Rb, tb) = P[l.a], P[l.b]
            gap = max(gap, float(np.linalg.norm(Ra @ l.at + ta - Rb @ l.at - tb)))
        return gap

    def versus_exact(self, exact: Mechanism) -> dict[str, float]:
        """同一個驅動值下，和精確解的差（量測值）。exact 會被移動到那個姿勢。

        止擋在 MuJoCo 是軟的，會稍微超過一點，所以 exact 不管極限。
        """
        exact.limited = False
        q = self.joints()
        exact.goto(**{k: q[j] for k, j in exact.drives.items()})
        mine, ref = self.measures(), exact.measures()
        return {k: mine[k] - ref[k] for k in ref}

    # ---- 建模型 ----
    def _moves(self, part):
        return not self.cfg.parts[part].fixed

    def _rods(self, part) -> list[Shape]:
        """沒寫 visual 時的簡化桿件：接點之間的圓桿。"""
        J, r = self.cfg.joints, 0.015 * self.mech.length
        pts = [J[n].at for n in self.mech.order if part in (J[n].parent, J[n].child) and J[n].type == "revolute"]
        pts += [l.at for l in self.cfg.loops if part in (l.a, l.b)]
        pts = [np.array(p, float) for p in dict.fromkeys(pts)]
        com = self.inertia[part].com if part in self.inertia else self.cfg.parts[part].com
        if len(pts) == 1 and com is not None:                     # 只有一個接點：以重心為中點的桿子
            pts.append(2 * np.array(com) - pts[0])
        out = []
        for p in pts[1:]:
            d = p - pts[0]
            if np.linalg.norm(d) > 1e-6:
                out.append(Shape(cylinder=(r, float(np.linalg.norm(d))), at=tuple((p + pts[0]) / 2), axis=tuple(d)))
        return out

    def _geom(self, body, part, s: Shape, i, collide):
        p = self.cfg.parts[part]
        rgb = [int(p.color[k:k + 2], 16) / 255 for k in (1, 3, 5)]
        size = np.array(s.box) / 2 if s.box else np.array([s.cylinder[0], s.cylinder[1] / 2])
        a = dict(name=f"{part} {'collision' if collide else 'visual'} {i}", type="box" if s.box else "cylinder",
                 size=_s(size * U.M), pos=_s((np.array(s.at) - self._origin[part]) * U.M), quat=_s(_wxyz(_frame(s.axis))),
                 group=COLLIDE if collide else STAND_IN if part in self._cad else VISUAL, mass="0")     # 重量只來自 <inertial>
        if collide:
            a |= self._contact()
        else:
            a |= dict(rgba=_s([*rgb, 1]), contype="0", conaffinity="0")
        ET.SubElement(body, "geom", a)

    def _contact(self):
        return dict(rgba="0.9 0.3 0.2 0.5", friction=_s([self.cfg.contact.friction.value, 0.005, 0.0001]))

    def _collision(self, body, asset, part, i, s: Shape):
        if s.box or s.cylinder:
            return self._geom(body, part, s, i, True)
        for k, v in enumerate(hulls(self.cfg, part, s, self.pieces, f"parts.{part}.collision[{i}]")):
            name = f"{part} collision {i}.{k}"
            ET.SubElement(asset, "mesh", name=name, vertex=_s(((v - self._origin[part]) * U.M).ravel()), inertia="convex")
            ET.SubElement(body, "geom", dict(name=name, type="mesh", mesh=name, group=COLLIDE, mass="0") | self._contact())

    def _build(self) -> str:
        cfg, mech = self.cfg, self.mech
        root = ET.Element("mujoco", model=cfg.name)
        ET.SubElement(root, "compiler", angle="radian", autolimits="true")
        ET.SubElement(root, "option", timestep=str(TIMESTEP), integrator="implicitfast", cone="elliptic",
                      gravity=_s(_unit(cfg.world.gravity_dir) * cfg.world.gravity))
        ET.SubElement(ET.SubElement(root, "default"), "geom", solref=SOLREF, solimp=SOLIMP)
        asset = ET.SubElement(root, "asset")
        world = ET.SubElement(root, "worldbody")
        body = {}

        def fill(part):
            b, p = body[part], cfg.parts[part]
            shapes = p.visual or self._rods(part)
            if self._moves(part):
                m = self.inertia[part]
                I = m.tensor * U.KG_M2
                ET.SubElement(b, "inertial", mass=_s(m.kg), pos=_s((m.com - self._origin[part]) * U.M),
                              fullinertia=_s([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))
            for i, s in enumerate(shapes):
                self._geom(b, part, s, i, False)
            for i, s in enumerate(p.collision):
                self._collision(b, asset, part, i, s)

        for n in mech.parts:
            if not self._moves(n):
                body[n] = ET.SubElement(world, "body", name=n, pos=_s(self._origin[n] * U.M))
        for n in mech.order:
            j = cfg.joints[n]
            o, po = self._origin[j.child], self._origin[j.parent]
            R, t = np.eye(3), np.zeros(3)
            if n in mech.locks:
                R, t = _screw(j.type, mech._ax[n], mech._at[n], mech.locks[n])
            b = body[j.child] = ET.SubElement(body[j.parent], "body", name=j.child, pos=_s((R @ o + t - po) * U.M),
                                              quat=_s(_wxyz(Rotation.from_matrix(R))))
            if j.type == "fixed" or n in mech.locks:
                continue
            a = dict(name=n, type="hinge" if j.type == "revolute" else "slide", axis=_s(mech._ax[n]),
                     pos=_s((np.array(j.at) - o) * U.M), damping=_s(U.damping_to_si(j.type, j.damping.value)),
                     frictionloss=_s(U.friction_to_si(j.type, j.friction.value)), solreflimit=SOLREF, solimplimit=SOLIMP)
            a |= dict(solreffriction=FRICTION_SOLREF, solimpfriction=FRICTION_SOLIMP,
                      armature=_s(U.armature(U.damping_to_si(j.type, j.damping.value), TIMESTEP)))
            rng = mech._range.get(n)                   # 會動的關節都有極限；continuous 除外
            if rng and rng[0] < rng[1] and j.stop_model == "limit":
                a["range"] = _s([U.joint_to_si(j.type, v) for v in rng])
            ET.SubElement(b, "joint", a)
        for n in mech.parts:
            fill(n)

        if self.stage:
            self._scenery(asset, world, body)

        eq = ET.SubElement(root, "equality")
        two = not mech.loop_axis_is_implied()
        for l in cfg.loops:
            pts = [np.array(l.at, float)]
            if l.type == "revolute" and two:
                pts.append(pts[0] + _unit(l.axis) * 0.2 * mech.length)
            for i, p in enumerate(pts):
                for side in ("a", "b"):
                    part = getattr(l, side)
                    ET.SubElement(body[part], "site", name=f"{l.name} {i}{side}", size="0.003", group="4",
                                  pos=_s((p - self._origin[part]) * U.M))
                ET.SubElement(eq, "connect", name=f"{l.name} {i}", site1=f"{l.name} {i}a", site2=f"{l.name} {i}b",
                              solref=LOOP_SOLREF, solimp=LOOP_SOLIMP)
        for k, c in enumerate(cfg.couplings):
            self._couple(eq, k, c)
        for k, n in mech.drives.items():
            ET.SubElement(eq, "joint", name=f"hold {k}", joint1=n, active="false", solref=LOOP_SOLREF, solimp=LOOP_SOLIMP)

        # 相鄰零件（關節或迴路相連）不算碰撞；stop_model = contact 的那對例外
        skip = {frozenset(p) for p in cfg.contact.ignore}
        skip |= {frozenset((l.a, l.b)) for l in cfg.loops}
        for n in mech.order:
            j = cfg.joints[n]
            if j.stop_model == "limit":
                skip.add(frozenset((j.parent, j.child)))
        con = ET.SubElement(root, "contact")
        for pair in sorted(sorted(p) for p in skip if len(p) == 2 and p <= set(mech.parts)):
            ET.SubElement(con, "exclude", body1=pair[0], body2=pair[1])
        ET.indent(root)
        return ET.tostring(root, encoding="unicode")

    def _scenery(self, asset, world, body):
        """道具、桌面、地板、家具。碰撞位元：機構的 collision 是 1；桌面、家具、機構的 CAD 凸包是 2，彼此不碰；道具兩種都碰。"""
        S, still = self.stage, dict(group=SCENERY, contype="2", conaffinity="0", friction="0.5 0.005 0.0001", mass="0")
        m = lambda v: _s(np.array(v, float) * U.M)
        (x0, y0), (x1, y1) = S.space

        def slab(name, p, n):                                  # 厚板，一面過 p、朝 n。不用 plane：mjviser 會把它畫成格線
            n = np.array(n, float)
            ET.SubElement(world, "geom", dict(name=f"scenery {name}", type="box", size=_s(np.where(n != 0, 0.2, 20)), pos=_s(np.array(p, float) * U.M - 0.2 * n)) | still)
        slab("floor", ((x0 + x1) / 2, (y0 + y1) / 2, S.low), (0, 0, 1))
        if S.kind == "room":                                   # 牆：東西滾不出去
            for k, (n, p) in enumerate((((1, 0, 0), (x0, y0)), ((-1, 0, 0), (x1, y1)), ((0, 1, 0), (x0, y0)), ((0, -1, 0), (x1, y1)))):
                slab(f"wall {k}", (*p, S.low), n)
        else:
            ET.SubElement(world, "geom", dict(name="scenery desk", type="box", size=m(((x1 - x0) / 2, (y1 - y0) / 2, 16)), pos=m(((x0 + x1) / 2, (y0 + y1) / 2, S.floor - 16))) | still)
            slab("wall", np.array([(x0 + x1) / 2, (y0 + y1) / 2, S.low]) + S.back * (abs(S.back) @ (x1 - x0, y1 - y0, 0) / 2 + 25), -S.back)

        def lump(to, name, v):
            ET.SubElement(asset, "mesh", name=name, vertex=m(v.ravel()), inertia="convex", maxhullvert="32")
            ET.SubElement(to, "geom", dict(name=name, type="mesh", mesh=name) | still)

        def main(P):
            size = {id(q): np.ptp(q.v, 0) for q in P}
            return sorted((q for q in P if size[id(q)].max() > BIG and size[id(q)].min() > 0.2), key=lambda q: -q.volume)[:MANY]
        for part in self.mech.parts:                           # 沒寫 collision 的零件，用 CAD 凸包讓道具碰得到
            if not self.cfg.parts[part].collision:
                for k, q in enumerate(main([q for q in self.pieces if q.part == part])):
                    lump(body[part], f"{part} scenery {k}", q.v - self._origin[part])
        for k, q in enumerate(main(list(self.solid))):
            lump(world, f"furniture {k}", q.v)
        for it in S.items:
            if not it.hits:
                continue
            h = np.radians(it.yaw) / 2
            b = ET.SubElement(world, "body", name=f"scenery {it.name}", pos=m(it.at), quat=_s([np.cos(h), 0, 0, np.sin(h)]))
            if it.kg:
                ET.SubElement(b, "freejoint")
            total = sum(np.prod(s) for _, s, _ in it.hits)
            for k, (kind, size, at) in enumerate(it.hits):
                a = dict(still, name=f"scenery {it.name} {k}", type=kind.removesuffix("-x"), size=m(size), pos=m(at))
                if kind.endswith("-x"):
                    a["zaxis"] = "1 0 0"
                if it.kg:
                    a |= dict(contype="2", conaffinity="3", mass=_s(it.kg * np.prod(size) / total), condim="4" if kind == "sphere" else "3")
                    if kind in ("sphere", "capsule-x"):        # 會滾的：加一點滾動阻力，才會停下來
                        a |= dict(condim="6", friction="0.5 0.005 0.002" if kind == "sphere" else "0.5 0.005 0.0004")
                ET.SubElement(b, "geom", a)

    def _couple(self, eq, k, c):
        """齒比：用 joint equality。"""
        J = self.cfg.joints
        si = lambda n: U.joint_to_si(J[n].type, 1.0)
        terms = {n: r * si(c.joint) / si(n) for n, r in c.terms.items()}
        if any(n in self.mech.locks for n in (c.joint, *terms)):
            raise ConfigError(f"couplings[{k}]：物理模式不支援把鎖定的關節放進連動")
        if len(terms) > 1:
            raise ConfigError(f"couplings[{k}]：物理模式目前只支援一個來源關節")
        (n, r), = terms.items()
        ET.SubElement(eq, "joint", name=f"coupling {k}", joint1=c.joint, joint2=n, polycoef=_s([0, r, 0, 0, 0]),
                      solref=LOOP_SOLREF, solimp=LOOP_SOLIMP)
