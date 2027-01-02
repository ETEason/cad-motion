"""瀏覽器介面：姿勢模式（精確求解器）和物理模式（MuJoCo，可拖拉）。

外形是真實 CAD 模型（每個零件一個座標框，跟著姿勢移動）；沒有 CAD 的零件畫設定檔的簡化外形。

不用 mjviser 內建的 Viewer：它會替每個關節各放一支滑桿，會把封閉迴路拉開。
這裡只用它公開的 ViserMujocoScene，滑桿只有設定檔 [drives] 列出的驅動。
"""

from __future__ import annotations

import copy
import os
import queue
import socket
import time

import mjviser.scene
import mujoco
import numpy as np
import trimesh
import viser
from mjviser import ViserMujocoScene
from mjviser.interaction import _RESUME_SECONDS, Perturbation
from scipy.spatial.transform import Rotation

from . import look, scenery, webpage
from .config import Config, ConfigError
from .daylight import Daylight, Dimmer
from .geometry import color, finish, load_pieces, scene_pieces
from .interference import Route
from .physics import COLLIDE, SCENERY, STAND_IN, TIMESTEP, VISUAL, Physics, _frame, _wxyz
from .solver import MAX_STEP, LimitError, Mechanism, SolveError
from .travel import Travel
from .units import M

HOST = "127.0.0.1"
FRAME = 1 / 60
RESERVED = {3245, 3250, 3260}             # CAD Viewer、room-airflow
MOVE_BUDGET = 0.015                       # 每個畫面最多花幾秒求解，介面才不會卡住
NARROW = 0.02                             # 能動的範圍比這個小（度、mm）就當作不能動，不顯示滑桿
TYPING = 0.8                              # 停止輸入幾秒後，才把超過極限的數字改回來（打 100 時會先經過 1）
STEP_SECONDS = 3.0                        # 播放動作：每一步幾秒
mjviser.scene.merge_geoms = look.smooth(mjviser.scene.merge_geoms)
BACKGROUNDS = {"白": "#FFFFFF", "淺灰": "#DDE3EA", "米色": "#F1EADC", "藍灰": "#5D6E82", "深灰": "#2B2F36", "黑": "#0B0D10"}


def _rgb(h):
    return tuple(int(h[k:k + 2], 16) for k in (1, 3, 5))


class Drag(Perturbation):
    """mjviser 的拖拉，改成也認得 CAD 外形；每次都抓滑鼠底下的零件。"""

    def __init__(self, server, model):
        super().__init__(server, model)
        self.cad: dict[int, np.ndarray] = {}          # body 編號 → 三角形 (N, 3, 3)，body 座標，m
        self.props: dict[int, np.ndarray] = {}        # 情境的道具，同上
        self.show_cad = True

    def _start(self, data, kind, view, grab, now):
        t, k = self._last_end
        if not (k == kind and now - t < _RESUME_SECONDS):       # 中途按放 Shift 時 viser 會分成兩段，要接著拖
            self.pert.select = 0
        super()._start(data, kind, view, grab, now)
        if self.pert.select > 0:
            self.pert.localmass = max(self.pert.localmass, self._felt_mass(data))

    def _felt_mass(self, data) -> float:
        """抓的那一點拖起來有多重（kg）。

        MuJoCo 的拖拉力道和質量成正比，但它不算封閉迴路，拉一支輕連桿會帶不動整個機構。
        這裡只留迴路和連動，施 1 N 看加速度，方向取平均；鎖死的方向用總重的 10 倍封頂。
        """
        m = copy.copy(self._model)
        off = mujoco.mjtDisableBit
        m.opt.disableflags |= off.mjDSBL_CONTACT | off.mjDSBL_LIMIT | off.mjDSBL_FRICTIONLOSS | off.mjDSBL_GRAVITY
        d, b = mujoco.MjData(m), self.pert.select
        d.qpos[:], d.eq_active[:] = data.qpos, data.eq_active
        mujoco.mj_forward(m, d)
        p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ self.pert.localpos
        J = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, J, None, p, b)
        rest, gain = d.qacc.copy(), 0.0
        for k in range(3):
            d.qfrc_applied[:] = J[k]
            mujoco.mj_forward(m, d)
            gain += J[k] @ (d.qacc - rest)
        total = float(m.body_mass.sum())
        return min(3 / max(gain, 1e-9), 10 * total)

    def _pick(self, data, origin, direction):
        body, point = super()._pick(data, origin, direction)
        o = np.asarray(origin, float) - self.offset
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        best = (point - o) @ d if body else np.inf
        for b, T in [*(self.cad.items() if self.show_cad else ()), *self.props.items()]:
            R = data.xmat[b].reshape(3, 3)
            t = _ray(T, (o - data.xpos[b]) @ R, d @ R)
            if t < best:
                best, body = t, b
        return (body, o + best * d) if np.isfinite(best) else (0, o)


def _ray(T, o, d) -> float:
    """射線到一堆三角形的最近距離；沒打到是 inf。"""
    a, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    p = np.cross(d, e2)
    det = (e1 * p).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = o - a
        u = (s * p).sum(1) / det
        q = np.cross(s, e1)
        v, t = (q @ d) / det, (e2 * q).sum(1) / det
        ok = (np.abs(det) > 1e-18) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return float(t[ok].min()) if ok.any() else np.inf


def start_server(port: int, label: str, keys=webpage.KEYS) -> viser.ViserServer:
    """只綁 127.0.0.1。viser 遇到埠被占用會自動換號，所以先檢查，不讓它換。"""
    if port in RESERVED:
        raise SystemExit(f"port {port} 保留給其他服務，請換一個")
    os.environ.pop("_VISER_PORT_OVERRIDE", None)
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((HOST, port))
        except OSError:
            raise SystemExit(f"port {port} 已被占用，用 --port 換一個") from None
    with webpage.added(keys):
        server = viser.ViserServer(host=HOST, port=port, label=label, verbose=False)
    if server.get_port() != port or server.get_host() != HOST:
        server.stop()
        raise SystemExit("服務沒有綁在指定的位址，已停止")
    return server


class Eyes:
    """第一人稱，每個瀏覽器各自進出。兩個頁面共用。"""

    def __init__(self, server, names, events):
        g = server.gui
        self.server, self.was = server, {}                # 進去之前的視角
        self.group = g.add_button_group("第一人稱", [*names, "離開"])
        self.group.on_click(lambda e: events.put(("eye", (e.client, e.target.value))) if e.client else None)

    def go(self, client, eye, M):
        """eye＝(眼睛, 看哪裡, 視角)；None＝離開。"""
        k = client.client_id
        self.was = {i: w for i, w in self.was.items() if i in self.server.get_clients()}
        if eye is None:
            if k in self.was:
                scenery.leave(client, self.was.pop(k))
        else:
            if k not in self.was:
                self.was[k] = scenery.save(client)
            scenery.enter(client, eye[0], eye[1], M, eye[2])


class Lights:
    """「室內燈」「白天」開關，直接看得到現在是開還是關。沒有場景時不顯示；沒有窗戶、或情境已經能換白天和晚上，就沒有「白天」。"""

    def __init__(self, server, events, place, scenarios, use, mode):
        g = server.gui
        both = {scenery.is_day(scenery.after(place, s, "off")) for s in scenarios.values() if s.sky or s.light} == {True, False}
        self.lamp = g.add_checkbox("室內燈", scenery.lamp_on(mode))
        self.day = g.add_checkbox("白天", scenery.is_day(mode), hint="窗外的天色") if place.window and not both else None
        for box, k in ((self.lamp, "lamp"), (self.day, "day")):
            if box:
                box.on_update(lambda e, k=k: events.put(("light", (k, e.target.value))) if e.client else None)     # 只收使用者按的；情境也會改它
        self.show(use, mode)

    def show(self, use, mode):
        for box, on in ((self.lamp, scenery.lamp_on(mode)), (self.day, scenery.is_day(mode))):
            if box:
                if box.value != on:
                    box.value = on
                if box.visible != (use != "none"):
                    box.visible = use != "none"


def place_gui(server, events):
    """選場景的按鈕。"""
    g = server.gui
    b = g.add_button_group("場景", list(scenery.PLACES), hint="只影響顯示")
    b.on_click(lambda e: events.put(("scene", scenery.PLACES[e.target.value])))


class App:
    def __init__(self, cfg: Config, server: viser.ViserServer, setup: str | None = None):
        self.cfg, self.server = cfg, server
        self.events: queue.Queue = queue.Queue()      # 介面執行緒只排事件，模型只在主迴圈動
        self.physics_on = False
        self.budget = 0.0
        self._syncing = False
        self.play = None                              # 播放中的動作：(Route, 走到哪)
        self.target: dict[str, float] = {}            # 姿勢模式正要走到的驅動值
        self.queue: list[dict[str, float]] = []       # 之後還要走的
        self.final: dict[str, float] = {}             # 姿勢按鈕的目標；直接走會碰到極限時，用它重新排順序
        self.goal: dict[str, float] = {}              # 姿勢按鈕按下後滑桿先跳到的位置；走到之前不改滑桿，才不會蓋掉使用者正在打的數字
        self.typed: dict[str, float] = {}             # 每支滑桿最後一次被使用者改的時間
        self.late = False                             # 有滑桿等著改回極限
        self.travels: dict[str, Travel] = {}          # 組態 → 每支滑桿的行程
        self.use, self.sun = cfg.scene.use, cfg.scene.lit()       # 情境、光線
        self.stage, self.reach, self.furniture = None, {}, None   # 目前的擺設；組態 → 機構動起來佔的範圍；家具的外形
        self.days, self.tried, self.shade = {}, {}, None              # 組態 → 算窗戶透光的模型（Daylight）；組態 → 走過的姿勢；白天在背景調亮度的（Dimmer）
        self.stuck: list[str] = []                    # 現在不能動、沒有顯示的滑桿和原因
        self.note = ""
        try:
            self.pieces = load_pieces(cfg)
        except ConfigError as e:                      # 沒有 CAD 檔也能看，只要設定檔有寫重量
            self.pieces, self.note = [], f"CAD 未載入，改用簡化外形：{e}"
            print(self.note, flush=True)
        self._build_gui(setup)
        self.load(self.setup_dd.value if self.setup_dd else None)

    # ---- 介面 ----
    def _build_gui(self, setup):
        g = self.server.gui
        self.setup_dd = None
        if self.cfg.setups:
            names = list(self.cfg.setups)
            self.setup_dd = g.add_dropdown("組態", names, initial_value=setup or names[0])
            self.setup_dd.on_update(lambda _: self.events.put(("setup", self.setup_dd.value)))
        if self.cfg.scenarios:
            b = g.add_button_group("情境", list(self.cfg.scenarios))
            b.on_click(lambda e: self.events.put(("scenario", (e.client, e.target.value))))
        self.lights = Lights(self.server, self.events, self.cfg.scene, self.cfg.scenarios, self.use, self.sun)
        self.eyes = Eyes(self.server, list(self.cfg.eyes) or ["正面"], self.events)
        self.sliders = {}
        for k, d in self.cfg.drives.items():
            slider = d.joint in self.cfg.joints and self.cfg.joints[d.joint].type == "slider"
            s = g.add_slider(f"{d.label or k}（{'mm' if slider else '°'}）", 0.0, 1.0, 0.1, 0.0)
            s.precision = 2                            # 兩端是極限，不一定是整數
            s.on_update(lambda e, k=k: None if e.client is None else self.events.put(("drive", (k, float(e.target.value)))))      # 只收使用者拉的；值先記下，移動中滑桿會被程式改
            self.sliders[k] = s
        if self.cfg.poses:
            b = g.add_button_group("姿勢", list(self.cfg.poses))
            b.on_click(lambda e: self.events.put(("pose", e.target.value)))
        if self.cfg.motions:
            names = {(m.label or k): k for k, m in self.cfg.motions.items()}
            b = g.add_button_group("動作", [*names, "停止"])
            b.on_click(lambda e: self.events.put(("play", names.get(e.target.value))))
        self.mode = g.add_checkbox("物理模式", False, hint="重力、碰撞；Ctrl＋右鍵拖零件")
        self.mode.on_update(lambda _: self.events.put(("mode", self.mode.value)))
        self.reset_btn = g.add_button("重設", visible=False)
        self.reset_btn.on_click(lambda _: self.events.put(("reset", None)))
        self.table = g.add_markdown("")
        with g.add_folder("外觀", expand_by_default=False):
            place_gui(self.server, self.events)
            b = g.add_button_group("背景", list(BACKGROUNDS))
            b.on_click(lambda e: self.events.put(("background", BACKGROUNDS[e.target.value])))
            self.bg = g.add_rgb("自訂", _rgb(self.cfg.view.background))
            self.bg.on_update(lambda _: None if self._syncing else self.events.put(("background", None)))
            self.show_cad = g.add_checkbox("CAD 模型", bool(self.pieces), visible=bool(self.pieces))
            self.show_cad.on_update(lambda _: self.events.put(("shapes", None)))
            self.show_col = g.add_checkbox("碰撞形狀", False)
            self.show_col.on_update(lambda _: self.events.put(("shapes", None)))
            g.add_button(webpage.HELP)
        with g.add_folder("假設值", expand_by_default=False):
            g.add_markdown("\n".join(f"- {a}" for a in self.cfg.assumptions()) or "沒有")
        with g.add_folder("極限", expand_by_default=False):
            self.limits = g.add_markdown("")

    # ---- 模型 ----
    def load(self, setup, pose=None):
        """pose：換情境時留在原來的姿勢。"""
        self.mech = Mechanism(self.cfg, setup)
        self.exact = Mechanism(self.cfg, setup)        # 物理模式比對用
        self.stage, self.solid = self._stage()
        if pose:
            self.mech.pose = pose
        self.phys = Physics(self.mech, self.pieces, self.stage, self.solid)
        name = self.mech.setup_name
        if name not in self.travels:
            self.travels[name] = Travel(self.cfg, setup)
        self.travel = self.travels[name]
        self.travel.work(self.mech.pose.joints)        # 先算好再顯示，不會出現拉不到的範圍
        self.play, self.target, self.queue, self.final, self.goal = None, {}, [], {}, {}
        self.set_mode(False)
        self.server.scene.reset()
        self.scene = ViserMujocoScene(self.server, self.phys.model, num_envs=1)
        self.pert = self.scene.perturbation = Drag(self.server, self.phys.model)
        self.scene._register_perturbation_handlers()
        self._add_cad()
        self._add_stage(self.solid)
        self._shapes()
        self._background()
        self._sync_all()
        self._camera()
        self.limits.content = "\n".join(f"- {t}" for t in self.mech.limit_table())
        self.status, self.dirty, self.seen = "", True, None

    def _occupied(self):
        """機構走過每個姿勢、每段動作時佔的範圍（mm）。道具擺在外面，桌面放在最低點下面。"""
        name = self.mech.setup_name
        if name not in self.reach:
            mech = Mechanism(self.cfg, name or None)
            P = [(q.part, q.v[:: max(1, len(q.v) // 300)]) for q in self.pieces if q.part in mech.parts]
            for n in mech.parts:                       # 沒有 CAD 的零件用簡化外形
                for s in self.cfg.parts[n].visual if not any(p == n for p, _ in P) else ():
                    half = np.array(s.box if s.box else (2 * s.cylinder[0], 2 * s.cylinder[0], s.cylinder[1])) / 2
                    P.append((n, np.array(s.at) + (np.array(np.meshgrid(*[(-1, 1)] * 3)).reshape(3, -1).T * half) @ _frame(s.axis).as_matrix().T))
            if not P:
                P = [(n, mech._at[j][None]) for j in mech.order if j in mech._at for n in (self.cfg.joints[j].child,)]
            box, self.tried[name] = [], []

            def note():
                self.tried[name].append(mech.pose.parts)
                for n, v in P:
                    R, t = mech.pose.parts[n]
                    w = v @ R.T + t
                    box.append((w.min(0), w.max(0)))
            note()
            home = mech.pose
            for steps in [*([mech.named(p)] for p in self.cfg.poses), *(m.steps for m in self.cfg.motions.values() if not m.setups or name in m.setups)]:
                try:
                    mech.pose = home
                    route = steps if len(steps) == 1 else Route(self.cfg, name or None, steps).points
                    for a, b in zip([route[0], *route], route):
                        for u in np.linspace(0, 1, 7)[1:] if a is not b else (1.0,):
                            mech.goto(**{k: a.get(k, v) + (v - a.get(k, v)) * u for k, v in b.items()})
                            note()
                except (LimitError, SolveError):       # 這個組態做不到的姿勢
                    continue
            self.reach[name] = np.min([a for a, _ in box], 0), np.max([b for _, b in box], 0)
        return self.reach[name]

    def _stage(self):
        """(擺設, 家具的實體)；沒選情境是 (None, [])。"""
        if self.use == "none":
            return None, []
        c = self.cfg.scene
        if self.furniture is None:
            try:
                self.furniture = scene_pieces(self.cfg)
            except ConfigError as e:
                self.furniture = []
                self.note = f"情境的家具沒有載入：{e}"
        solid = [q for s, P in zip(c.models, self.furniture) if not s.setups or self.mech.setup_name in s.setups for q in P]
        lo, hi = self._occupied()
        return scenery.of(c, self.use, lo, hi, self._view(), self.sun, [(q.v.min(0), q.v.max(0)) for q in solid]), solid if self.use == "room" else []

    def _add_stage(self, solid):
        self.props = {}
        if not self.stage:
            return
        drawn = self.drawn = scenery.add(self.server.scene, self.stage, M)
        for it in self.stage.movable:
            b = self.phys.model.body(f"scenery {it.name}").id
            frame, handles = drawn[it.name]
            for h in handles:
                self.pert.attach(h)
            self.props[b] = frame
            self.pert.props[b] = np.concatenate([m.v[m.f] for m in it.meshes]) * M
        ids = {id(q) for q in solid}
        for i, (s, P) in enumerate(zip(self.cfg.scene.models, self.furniture)):
            if P := [q for q in P if id(q) in ids]:
                V, F, N, _ = look.join([look.shade(q.v, q.f) for q in P])
                look.add_mesh(self.server.scene, f"/scenery/家具/{i}", V * M, F, N, _rgb(s.color), finish=s.look, mm=V)

    def _day(self):
        """指定了窗戶的房間，白天：算窗戶透光多少用的模型（daylight.py）。同一個組態只做一次。不用算時是 None。"""
        if not (self.stage and self.stage.opening and scenery.is_day(self.sun)):
            return None
        name = self.mech.setup_name
        if name not in self.days:
            join = lambda Q, o: (np.concatenate([q.v for q in Q]) - o, np.concatenate([q.f + n for q, n in zip(Q, np.cumsum([0, *(len(q.v) for q in Q)]))]))
            meshes = {part: join(Q, self.phys._origin[part]) for part in self.mech.parts if (Q := [q for q in self.pieces if q.part == part])}
            for part in self.mech.parts:               # 沒有 CAD 的零件用簡化外形
                for v in self.cfg.parts[part].visual if part not in meshes else ():
                    t = trimesh.creation.box(v.box) if v.box else trimesh.creation.cylinder(v.cylinder[0], v.cylinder[1])
                    a = t.vertices @ _frame(v.axis).as_matrix().T + np.array(v.at) - self.phys._origin[part], t.faces
                    w = meshes.get(part)
                    meshes[part] = a if w is None else (np.concatenate([w[0], a[0]]), np.concatenate([w[1], a[1] + len(w[0])]))
            if self.solid:
                meshes["家具"] = join(self.solid, 0)
            day = self.days[name] = Daylight(self.stage, meshes)
            day.learn([(self._blockers(day, p),) for p in self._tries()])
        return self.days[name]

    def _tries(self):
        """試哪些姿勢，找窗戶最開的時候：每個驅動從頭到尾，和走過的姿勢、動作（_occupied）。"""
        mech, out = Mechanism(self.cfg, self.mech.setup_name or None), []
        home = mech.pose
        for k in mech.drives:
            lo, hi = self.cfg.setups[mech.setup_name].drive_range.get(k, (None, None)) if mech.setup_name else (None, None)
            lo, hi = (lo, hi) if lo is not None else self.cfg.joints[mech.drives[k]].range or (0, 0)
            for u in np.linspace(0, 1, 7):
                try:
                    mech.pose = home
                    mech.goto(**{k: lo + (hi - lo) * u})
                except (LimitError, SolveError):
                    pass                               # 走不到那裡，停下來的地方也算
                out.append(mech.pose.parts)
        seen = self.tried.get(self.mech.setup_name, [])
        return out + seen[:: max(1, len(seen) // 12)]

    def _blockers(self, day, parts=None):
        """會擋住窗戶的東西現在在哪（Daylight.share 的參數）。parts：改用求解器的這個姿勢。"""
        if parts:
            at = {n: (R @ self.phys._origin[n] + t, _wxyz(Rotation.from_matrix(R))) for n in day.names if n in self.mech.parts for R, t in [parts[n]]}
            return {"家具": ((0, 0, 0), (1, 0, 0, 0)), **at}
        m, d = self.phys.model, self.phys.data
        at = {n: (d.xpos[b] / M, d.xquat[b].copy()) for n in day.names if n in self.mech.parts for b in [m.body(n).id]}
        return {"家具": ((0, 0, 0), (1, 0, 0, 0)), **at}

    def _view(self):
        """從哪個方向看。"""
        if self.cfg.view.from_:
            return np.array(self.cfg.view.from_, float)
        axis = next((self.mech._ax[n] for n in self.mech.moving if self.cfg.joints[n].type == "revolute"), np.array([1.0, 0, 0]))
        return 3.2 * axis * (1 if axis.sum() >= 0 else -1) + np.array([0.3, 0.6, 0.5])      # 沿第一個轉軸看過去，稍微偏一點

    def _lights(self):
        if self.shade:
            self.shade.close()
            self.shade = None
        self.lights.show(self.use, self.sun)
        if self.stage:
            day = self._day()
            level = day.level(day.share(self._blockers(day))) if day else 1.0        # 先算好再點燈：晚上動過葉片，切回白天才不會閃一下
            dim = scenery.light(self.server.scene, self.stage, self.sun, M, level=level)
            self.shade = Dimmer(day, dim, level) if day else None
        else:
            look.lights(self.server.scene, self._view())

    def _eye(self, name):
        if name in ("", "離開"):
            return None
        if e := self.cfg.eyes.get(name):
            return e.at, e.look, e.fov
        return *scenery.standing(self.stage, *self._occupied(), self._view(), self.cfg.scene.floor), scenery.FOV

    def _camera(self):
        self._lights()
        cam = self.server.initial_camera
        cam.fov = np.radians(38)
        moving = [q for q in self.pieces if q.part in self.mech.parts and not self.cfg.parts[q.part].fixed]
        if self.cfg.view.from_ and moving:
            lo, hi = np.min([q.v.min(0) for q in moving], 0) * M, np.max([q.v.max(0) for q in moving], 0) * M
            d = self._view()
            d, size = d / np.linalg.norm(d), np.linalg.norm(hi - lo)
            right = np.cross([0, 0, 1.0], d)
            mid = (lo + hi) / 2 + 0.2 * size * right / max(np.linalg.norm(right), 1e-6)     # 模型偏左，不被右邊的面板蓋住
            cam.look_at, cam.position = tuple(mid), tuple(scenery.clear(self.stage, (mid + (max(2.6 * size, 0.8) if self.use == "desk" else 1.8 * size) * d) / M) * M)
            return
        pts = np.array([*self.mech._at.values(), *(l.at for l in self.cfg.loops)]) * M
        mid, size = (pts.min(0) + pts.max(0)) / 2, max(self.mech.length * M, 0.05)
        cam.look_at = tuple(mid)
        cam.position = tuple(mid + size * self._view())

    def _add_cad(self):
        """每個零件一個座標框，裡面依顏色各一個網格和輪廓線。"""
        self.cad, self.lit = {}, 0
        for part in self.mech.parts:
            P = [q for q in self.pieces if q.part == part]
            if not P:
                continue
            b = self.phys.model.body(part).id
            frame = self.server.scene.add_frame(f"/cad/{part}", show_axes=False)
            groups, tris = {}, []
            for q in P:
                groups.setdefault((color(self.cfg, part, q.label), finish(self.cfg, part, q.label)), []).append(q)
            handles = []
            for i, ((c, kind), Q) in enumerate(groups.items()):
                v = np.concatenate([(q.v - self.phys._origin[part]) * M for q in Q])
                f = np.concatenate([q.f + n for q, n in zip(Q, np.cumsum([0, *(len(q.v) for q in Q)]))])
                tris.append(v[f])
                V, F, N, E = look.join([look.shade(q.v - self.phys._origin[part], q.f) for q in Q])
                h = look.add_mesh(self.server.scene, f"/cad/{part}/{i}", V * M, F, N, _rgb(c), finish=kind, mm=V)
                if not self.cfg.parts[part].fixed:
                    self.pert.attach(h)
                ghost = lambda n=f"/cad/{part}/{i}_ghost", a=(V * M, F, N, _rgb(c)): look.add_mesh(self.server.scene, n, *a, opacity=0.35)
                handles.append((h, look.add_edges(self.server.scene, f"/cad/{part}/{i}_edge", E * M, _rgb(c)), _rgb(c), ghost))
            self.cad[b] = (frame, handles)
            self.pert.cad[b] = np.concatenate(tris)

    def _shapes(self):
        """CAD、簡化桿件、碰撞形狀要顯示哪些。看碰撞形狀時 CAD 變半透明。"""
        cad, col = self.show_cad.value, self.show_col.value
        self.pert.show_cad = cad
        for frame, handles in self.cad.values():
            frame.visible = cad
            for j, (h, edge, _, ghost) in enumerate(handles):
                edge.visible = not self.stage                  # 情境裡有影子和材質，不需要輪廓線；選到的才畫
                if col and callable(ghost):                    # 半透明的另外做一份，用到才做
                    handles[j] = (*handles[j][:3], ghost())
                h.visible = not col
                if not callable(handles[j][3]):
                    handles[j][3].visible = col
        for group, on in ((STAND_IN, not cad), (VISUAL, True), (COLLIDE, col), (SCENERY, False)):
            self.scene.geom_groups_visible[int(group)] = on
        self.scene._sync_visibilities()

    def _background(self, c=None):
        if c:
            self._syncing = True
            self.bg.value = _rgb(c)
            self._syncing = False
        rgb = np.array(self.bg.value, np.uint8)
        self.server.scene.set_background_image(np.broadcast_to(rgb, (4, 4, 3)).copy(), format="png")
        self.server.gui.configure_theme(control_width="large", dark_mode=bool(rgb @ [0.299, 0.587, 0.114] < 110))

    def _bounds(self):
        """滑桿兩端設成目前的物理極限。不能動的不顯示。"""
        q, self.stuck = self.mech.pose.joints, []
        for k, s in self.sliders.items():
            e = self.travel.ends(k, q)
            if not e:                                  # 行程還在重算：先用舊的
                continue
            lo, hi = np.ceil(e.lo * 100 - 1e-6) / 100, np.floor(e.hi * 100 + 1e-6) / 100       # 往內取兩位小數
            if k in self.goal:
                lo, hi = min(lo, self.goal[k]), max(hi, self.goal[k])
            free = hi - lo > NARROW
            if s.visible != (free and not self.physics_on):
                s.visible = free and not self.physics_on
            if not free:
                why = "；".join(dict.fromkeys(w for w in (e.why_lo, e.why_hi) if w))
                self.stuck.append((self.cfg.drives[k].label or k) + (f"（{why}）" if why else ""))
                continue
            if (s.min, s.max) != (lo, hi):
                s.min, s.max = float(lo), float(hi)
            hint = "；".join(f"{t} {v:g}：{w}" for t, v, w in (("下限", lo, e.why_lo), ("上限", hi, e.why_hi)) if w) or None
            if s.hint != hint:
                s.hint = hint

    def _sync_all(self):
        """滑桿的兩端和位置都對齊目前姿勢。"""
        with self.server.atomic():
            self._bounds()
            now = {**self.mech.drive_values(), **self.goal}
            for k, s in self.sliders.items():
                v = round(float(np.clip(now[k], s.min, s.max)), 2) if s.visible else round(now[k], 2)
                if s.value != v:
                    if time.perf_counter() - self.typed.get(k, -np.inf) < TYPING:
                        self.late = True               # 可能還在打字，晚一點再改
                    else:
                        s.value = v

    def set_mode(self, on: bool):
        self.physics_on = on
        self.budget = 0.0
        if self.mode.value != on:
            self.mode.value = on
        self.reset_btn.visible = on
        self._bounds()                                 # 物理模式不能用滑桿，所以不顯示
        if on:
            self.phys.reset(self.mech.pose)

    def handle(self, kind, arg):
        if kind == "shapes":
            self._shapes()
            self.dirty = True
            return
        if kind == "background":
            return self._background(arg)
        if kind == "setup" and arg == self.mech.setup_name:
            return                                     # 程式自己改了下拉選單，不是使用者選的
        if kind == "mode" and arg == self.physics_on:
            return                                     # 同上，程式自己改了勾選
        if kind == "eye":
            return self.eyes.go(arg[0], self._eye(arg[1]), M)
        if kind == "light":
            return self._relight(scenery.switch(self.sun, **{arg[0]: arg[1]}))
        if kind == "scene":
            if arg != self.use:
                self.use = arg
                self._restage()
            return
        if kind == "scenario":
            return self._scenario(*arg)
        self.status, self.play, self.queue, self.final = "", None, [], {}
        if kind == "drive":
            self.typed[arg[0]] = time.perf_counter()
        else:
            self.goal, self.typed = {}, {}
        if kind == "setup" and arg != self.mech.setup_name:
            self.load(arg)
        elif kind == "mode" and arg != self.physics_on:
            self.target = {}
            self._sync_all()
            self.set_mode(arg)
            if not arg:                                # 關掉物理：回到精確姿勢
                self.phys.reset(self.mech.pose)
        elif kind == "reset":
            self.phys.reset(self.mech.pose)
            self.pert.clear()
        elif kind == "play" and arg:
            self._start_motion(arg)
        elif kind == "pose":
            fits = lambda s: all(lo - 1e-6 <= v <= hi + 1e-6 for k, v in self.cfg.poses[arg].items() if not isinstance(v, str)
                                 for lo, hi in [self.cfg.setups[s].drive_range.get(k) or self.cfg.joints[self.cfg.drives[k].joint].range])
            now = self.mech.setup_name
            if now and not fits(now) and (other := next(filter(fits, self.cfg.setups), None)):
                self._switch(other)
                self.status = f"已換到「{other}」"
            self.set_mode(False)
            to = self.mech.named(arg)
            self.target, self.final, self.goal = dict(to), to, dict(to)
            self._sync_all()
        elif kind == "drive" and not self.physics_on:
            self.target[arg[0]] = arg[1]
            self.goal.pop(arg[0], None)
        self.dirty = True

    def _relight(self, sun):
        """只換光線：機構、動作、物理模式、視角都不受影響。"""
        if sun == self.sun:
            return
        self.sun = sun
        if not self.stage:
            return self._lights()
        self.stage, self.solid = self._stage()
        with self.server.atomic():
            scenery.relight(self.server.scene, self.drawn, self.stage, M)
            self._lights()

    def _restage(self):
        """換情境：機構留在原來的姿勢。"""
        self.play = None
        self.load(self.mech.setup_name or None, self.mech.pose)

    def _scenario(self, client, name):
        s = self.cfg.scenarios[name]
        use, sun, setup = s.scene or self.use, scenery.after(self.cfg.scene, s, self.sun), s.setup or self.mech.setup_name
        if (use, setup) == (self.use, self.mech.setup_name):
            self._relight(sun)
        else:
            self.use, self.sun = use, sun
            if setup != self.mech.setup_name:
                self._switch(setup)
            else:
                self._restage()
        if s.pose:
            self.handle("pose", s.pose)
        if client and s.eye is not None:               # 沒寫 eye：留在原來的視角
            self.eyes.go(client, self._eye(s.eye), M)

    def _switch(self, setup):
        self.setup_dd.value = setup
        self.load(setup)

    def _start_motion(self, name):
        m = self.cfg.motions[name]
        if m.setups and self.mech.setup_name not in m.setups:   # 這個動作要在別的組態做，先換過去
            self._switch(m.setups[0])
        self.set_mode(False)
        self.target = {}
        route = Route(self.cfg, self.mech.setup_name or None, m.steps)
        self.mech.pose = self.mech.home
        self._go(route.points[0])
        self.play = (route, 0.0)

    def _advance(self, dt):
        route, s = self.play
        end = len(route.points) - 1
        to = min(s + min(dt, 0.1) / STEP_SECONDS, end)
        if int(to) > int(s):                           # 經過轉折點時要真的走到，不抄近路
            self._go(route.points[int(to)])
        ok = self._go(route.drives(to))
        self.play = (route, to) if to < end and ok else None
        self._sync_all()
        self.dirty = True

    def _approach(self):
        """往 target 直線走一小段，時間用完就先畫出來，下一輪再繼續。"""
        end = time.perf_counter() + MOVE_BUDGET
        while self.target and time.perf_counter() < end:
            now = self.mech.drive_values()
            n = max(abs(v - now[k]) / MAX_STEP[self.cfg.joints[self.mech.drives[k]].type] for k, v in self.target.items())
            ok = self._go({k: now[k] + (v - now[k]) / max(1.0, n) for k, v in self.target.items()})
            if self.status.startswith("⛔") and self.final:       # 一起走會碰到極限：換成一個一個走，排得出來就繼續
                steps, self.final = self.mech.plan(**self.final), {}
                if len(steps) > 1:
                    self.status, self.target, self.queue = "", steps[0], steps[1:]
                    continue
            if not ok:
                self.queue = []
            if n <= 1 or not ok:
                self.target = self.queue.pop(0) if self.queue else {}
                if not self.target:
                    self.goal = {}
                    self._sync_all()
        self.dirty = True

    def _go(self, drives) -> bool:
        """走過去；走不到是 False，原因寫在 status。"""
        ok = False
        try:
            self.mech.goto(**drives)
            ok = True
        except LimitError as e:
            self.status = f"⛔ {e}"
        except SolveError as e:
            self.status = f"⚠ {e}"
        self.phys.reset(self.mech.pose)
        return ok

    # ---- 主迴圈 ----
    def tick(self, dt: float):
        latest = {}
        while not self.events.empty():                 # 同一支滑桿只處理最後一個值
            k, a = self.events.get_nowait()
            name = (k, a[0]) if k == "drive" else k
            latest.pop(name, None)
            latest[name] = (k, a)
        for k, a in latest.values():
            self.handle(k, a)
        if self.play:
            self._advance(dt)
        if self.target:
            self._approach()
        if self.late and not self.target and time.perf_counter() - max(self.typed.values(), default=0) >= TYPING:
            self.late = False
            self._sync_all()
        if not self.physics_on:
            q = self.mech.pose.joints
            if not self.target:                        # 移動中先不重算，停下來再補
                self.travel.work(q, time.perf_counter() + MOVE_BUDGET)
            if q is not self.seen:
                self._bounds()
                if all(self.travel.ends(k, q) for k in self.sliders):
                    self.seen = q
        if self.physics_on:
            self.budget = min(self.budget + dt, 0.05)
            while self.budget >= TIMESTEP:
                self.pert.step(self.phys.data, paused=False)
                self.phys.step()
                self.budget -= TIMESTEP
            if self.phys.unstable:                     # 發散後的位置都是假的，不要繼續畫
                self.pert.clear()
                self.phys.reset(self.mech.pose)
                self.set_mode(False)
                self.status = "⚠ 物理模擬不穩定，已停止。多半是很輕的零件設了很大的阻尼或摩擦；改設在減速後的輸出端"
            self.dirty = True
        else:
            self.pert.clear()                          # 姿勢模式不接受拖拉

    def render(self):
        if self.dirty or self.scene.needs_update:
            data, sel = self.phys.data, self.pert.pert.select
            with self.server.atomic():
                self.scene.update_from_mjdata(data)
                for b, frame in self.props.items():
                    frame.position, frame.wxyz = data.xpos[b], data.xquat[b]
                for b, (frame, handles) in self.cad.items():
                    frame.position, frame.wxyz = data.xpos[b], data.xquat[b]
                    if (b == sel) != (b == self.lit):              # 選到的零件輪廓線變亮
                        for _, e, c, _ in handles:
                            look.mark(e, c, b == sel)
                            e.visible = b == sel or not self.stage
            self.lit = sel
            self.dirty = False
            if self.shade:
                self.shade.want(self._blockers(self.shade.day))
        if self.shade:
            self.shade.tick()

    def report(self):
        unit = {"angle": "°", "point": " mm"}
        J = self.cfg.joints
        u = lambda m: unit.get(m.type) or ("°" if J[m.joint].type == "revolute" else " mm")
        if self.physics_on:
            q, mine = self.phys.joints(), self.phys.measures()
            rows = [f"| {self.cfg.drives[k].label or k} | {q[j]:.2f} | |" for k, j in self.mech.drives.items()]
            try:
                diff = self.phys.versus_exact(self.exact)
            except SolveError:
                diff = {}
            rows += [f"| {m.label or n} | {mine[n]:.2f}{u(m)} | {diff[n]:+.3f} |" if n in diff else f"| {m.label or n} | {mine[n]:.2f}{u(m)} | — |"
                     for n, m in self.cfg.measures.items() if n in mine]
            head = "| 項目 | 數值 | 誤差 |\n|---|---|---|\n"
            tail = f"\n\n接點誤差 {self.phys.closure():.3f} mm"
        else:
            v = self.mech.measures()
            rows = [f"| {m.label or n} | {round(v[n], 2) + 0.0:.2f}{u(m)} |" for n, m in self.cfg.measures.items() if n in v]
            head = "| 項目 | 數值 |\n|---|---|\n"
            tail = f"\n\n接點誤差 {gap:.3f} mm" if (gap := self.mech.pose.closure) > 5e-4 else ""       # 正常是 0，不用顯示
        if self.stuck and not self.physics_on:
            tail += "\n\n🔒 " + "；".join(self.stuck)
        text = head + "\n".join(rows) + tail + "".join(f"\n\n{x}" for x in (self.status, self.note) if x)
        if text != self.table.content:
            self.table.content = text

    def run(self):
        last = shown = drawn = time.perf_counter()
        while True:
            now = time.perf_counter()
            self.tick(now - last)
            last = now
            if now - drawn >= FRAME:
                self.render()
                drawn = now
            if now - shown >= 0.15:
                self.report()
                shown = now
            time.sleep(0.002)


def view(cfg: Config, port: int, setup: str | None = None):
    server = start_server(port, cfg.name, [*webpage.KEYS, webpage.PHYSICS_KEYS])
    try:
        app = App(cfg, server, setup)
        print(f"http://{HOST}:{port}  （Ctrl+C 結束）", flush=True)
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
