"""白天窗戶透進來多少光：從窗洞往室內射出很多條線，看有幾條沒被機構擋住。

百葉窗、窗簾、門關起來時，房間才會跟著暗。只用來調畫面的亮度，不是照度計算：不算葉片的反光，也不分天空哪裡比較亮。
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import mujoco
import numpy as np

from . import units as U

DEPTH = 400.0                             # 離窗戶多深以內的東西才算擋住窗戶，mm；更裡面的只是家具
POINTS, WAYS = 192, 64                    # 窗洞上幾個點、每點幾個方向
FADE = 0.1                                # 動作中隔幾秒重算一次
LEAST = 0.02                              # 最開時也只透這麼少光的窗戶，不再放大
FAR = 1e4                                 # 不在場的零件移到這麼遠（m）


def _spread(n, k):
    """k 維、0～1 之間均勻散開的 n 個點；每次都一樣，畫面才不會閃。"""
    g = 1.5
    for _ in range(40):
        g = (1 + g) ** (1 / (k + 1))
    return (0.5 + np.outer(np.arange(1, n + 1), g ** -np.arange(1.0, k + 1))) % 1


def _model(meshes, boxes=(), moving=True):
    """只拿來射線的模型。meshes：[(頂點, 三角形)]，mm。boxes：[(中心, R, 尺寸)]，mm。"""
    spec = mujoco.MjSpec()
    ghost = dict(contype=0, conaffinity=0, mass=0)
    for i, (v, f) in enumerate(meshes):
        m = spec.add_mesh(name=f"m{i}", inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        m.uservert, m.userface = (np.asarray(v, float) * U.M).ravel(), np.asarray(f, np.int32).ravel()
        b = spec.worldbody.add_body(name=f"b{i}", mocap=True) if moving else spec.worldbody
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}", **ghost)
    for at, R, size in boxes:
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=np.asarray(at, float) * U.M, quat=q, size=np.maximum(np.asarray(size, float) / 2, 0.01) * U.M, **ghost)
    model = spec.compile()
    return model, mujoco.MjData(model)


def box_between(a, b, width):
    """從 a 到 b 的方桿，寫成 (中心, R, 尺寸)。"""
    a, b = np.array(a, float), np.array(b, float)
    long = np.linalg.norm(b - a)
    z = (b - a) / long if long > 1e-9 else np.array([0, 0, 1.0])
    x = np.cross(z, np.eye(3)[abs(z).argmin()])
    x /= np.linalg.norm(x)
    return (a + b) / 2, np.stack([x, np.cross(z, x), z], 1), (width, width, long)


class Daylight:
    def __init__(self, stage, meshes: dict):
        """stage：窗戶指定了位置的房間。meshes：{名稱: (頂點, 三角形)}，在零件自己的座標，mm。"""
        self.best = 1.0                               # 這個機構最開時透多少光（learn）
        self.names, self.lock = list(meshes), Lock()      # 換光線時，上一個 Dimmer 可能還在算
        self.main = _model(meshes.values()) if meshes else None
        n, up = np.array(stage.inward, float), np.array([0, 0, 1.0])
        side, (w, h) = np.cross(up, n), stage.opening
        s = _spread(POINTS, 2) - 0.5
        self.at = (stage.window + s[:, :1] * w * side + s[:, 1:] * h * up) * U.M
        # 陰天的天空：各方向一樣亮，正對窗戶的份量最大（餘弦分布）
        a, turn = _spread(WAYS, 2).T, _spread(POINTS, 1)
        r, t = np.sqrt(a[0]), 2 * np.pi * (a[1] + turn)
        self.cos = np.sqrt(1 - a[0])
        self.way = (r * np.cos(t))[..., None] * side + (r * np.sin(t))[..., None] * up + self.cos[:, None] * n

    def learn(self, tries):
        """試過每個姿勢（share 的參數），記下最開時透多少光。"""
        self.best = max((self.share(*t, every=4) for t in tries), default=1.0)

    def level(self, share) -> float:
        """透光比例換成房間的亮度，0～1。和透光量成正比：剛開一條縫，房間只亮一點點。

        分母的開根號是眼睛的適應：最開時也只透一成光的窗戶，看起來不會只有一成亮。沒有東西擋是 1。"""
        return min(1.0, share / max(self.best, LEAST) ** 0.5)

    def _hits(self, model, data, every=1):
        mujoco.mj_kinematics(model, data)
        ids, out = np.zeros(WAYS, np.int32), np.zeros((len(self.at[::every]), WAYS))
        for p, way, d in zip(self.at[::every], self.way[::every], out):
            mujoco.mj_multiRay(model, data, p, way.ravel(), None, True, -1, ids, d, None, WAYS, mujoco.mjMAXVAL)
        return (out >= 0) & (out * self.cos <= DEPTH * U.M)

    def share(self, poses: dict, boxes=(), sheets=(), every=1) -> float:
        """透光的比例，0～1。every：每幾個點只算一個，比較快、比較粗。poses：{名稱: (位置 mm, 四元數 wxyz)}，沒寫到的零件不在場。boxes、sheets：形狀會變的簡單外形；sheets 是凸多邊形的角。"""
        hit = np.zeros((len(self.at[::every]), WAYS), bool)
        if self.main:
            with self.lock:
                model, data = self.main
                for i, n in enumerate(self.names):
                    at, q = poses.get(n, ((0, 0, FAR / U.M), (1, 0, 0, 0)))
                    k = model.body(f"b{i}").mocapid[0]
                    data.mocap_pos[k], data.mocap_quat[k] = np.asarray(at, float) * U.M, q
                hit |= self._hits(model, data, every)
        flat = [(np.array(c, float), [(0, i, i + 1) for i in range(1, len(c) - 1)]) for c in sheets]
        if boxes or flat:
            # 薄片正反面都要擋得住：每片做成有兩面
            hit |= self._hits(*_model([(np.concatenate([v, v]), np.array(f + [(c + len(v), b + len(v), a + len(v)) for a, b, c in f])) for v, f in flat], boxes, moving=False), every)
        return float(1 - hit.mean())


class Dimmer:
    """level：現在的亮度（Daylight.level）。在背景算透光、調房間亮度：大的組合件一次要 70 ms，放在主迴圈裡動作會停頓。"""

    def __init__(self, day: Daylight, dim, level):
        self.day, self.dim = day, dim
        self.pool, self.job, self.next = ThreadPoolExecutor(1), None, None
        self.level, self.began = level, -np.inf         # 目前畫面上的亮度；上次開始算的時間

    def want(self, *shapes):
        """記下最新的姿勢（share 的參數，要是複本）；還沒輪到的舊姿勢直接丟掉。"""
        self.next = shapes

    def tick(self):
        """主迴圈常常呼叫，不會等。"""
        if self.job and self.job.done():
            level, self.job = self.day.level(self.job.result()), None
            if abs(level - self.level) > 0.003:
                self.level = level
                self.dim(level)
        if self.next and not self.job and time.perf_counter() - self.began >= FADE:
            self.job, self.next, self.began = self.pool.submit(self.day.share, *self.next), None, time.perf_counter()

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
