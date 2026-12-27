"""加在 viser 網頁裡的一小段程式：滾輪調滑桿、方向鍵不再同時轉動 3D 視角、第一人稱、影子、提示指到名稱才顯示、曲面保留算好的法向量。

viser 的 3D 視角監聽整頁的方向鍵，只避開文字框，沒有避開滑桿；滑桿也不支援滾輪。
這裡只在送出網頁時插入 <script>（viser 自己輸出單檔網頁也是這樣插），不改 viser 安裝的檔案。
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

from viser import infra

SCRIPT = r"""
(() => {
  const slider = (row) => row && row.querySelector(':scope > .mantine-Slider-root [role="slider"]');
  // 滑桿那一列：軌道和右邊的數字框。名稱上面不算，在那裡滾輪照常捲動面板
  const rowOf = (t) => { const r = t instanceof Element && t.closest('.mantine-Flex-root'); return slider(r) ? r : null; };
  const now = (s) => parseFloat(s.getAttribute('aria-valuenow'));
  const press = (s, up) => s.dispatchEvent(new KeyboardEvent('keydown', { key: up ? 'ArrowRight' : 'ArrowLeft', code: up ? 'ArrowRight' : 'ArrowLeft', bubbles: true, cancelable: true }));
  const settle = () => new Promise((r) => setTimeout(r, 0));

  addEventListener('DOMContentLoaded', () => {
    // 滑桿先收到方向鍵（React 掛在 #root），再到這裡攔下，不傳給掛在 document 的 3D 視角
    document.body.addEventListener('keydown', (e) => {
      if (e.key.startsWith('Arrow') && e.target instanceof Element && e.target.closest('[role="slider"]')) e.stopPropagation();
    });
    // 點 3D 畫面後，方向鍵還給視角
    document.addEventListener('pointerdown', (e) => {
      const a = document.activeElement;
      if (e.target instanceof HTMLCanvasElement && a && a.closest('[role="slider"], input')) a.blur();
    }, true);
  });

  let scrolled = -1e9, turned = -1e9, sum = 0, queue = 0, busy = false;
  const turn = async (s, fine) => {
    busy = true;
    while (queue && s.isConnected) {
      const up = queue > 0, from = now(s);
      queue -= Math.sign(queue);
      press(s, up);
      await settle();
      const step = Math.abs(now(s) - from);                         // 一格多大；到底了就是 0
      const range = parseFloat(s.getAttribute('aria-valuemax')) - parseFloat(s.getAttribute('aria-valuemin'));
      const want = fine || !step ? 1 : [1, 2, 5, 10, 20, 50].findLast((n) => n === 1 || n * step <= range / 80);     // 範圍大的滑桿一次多走幾格
      for (let k = 1; k < want; k++) { press(s, up); await settle(); }
    }
    queue = 0;
    busy = false;
  };
  addEventListener('wheel', (e) => {
    const row = rowOf(e.target), t = performance.now();
    if (e.ctrlKey || !row || t - scrolled < 300) {                  // 正在捲面板時，經過滑桿不要改到數值
      if (!(row && t - turned < 300)) scrolled = t;
      return;
    }
    e.preventDefault();
    e.stopPropagation();
    if (t - turned > 300) sum = 0;
    turned = t;
    const d = -(e.deltaY || e.deltaX) * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1);
    sum += d;
    const n = Math.abs(d) >= 60 ? Math.sign(d) : Math.trunc(sum / 40);      // 滑鼠一格算一次；觸控板累積
    if (!n) return;
    sum = 0;
    queue = Math.max(-5, Math.min(5, queue + n));
    if (!busy) turn(slider(row), e.shiftKey);
  }, { capture: true, passive: false });

  // 第一人稱：Python 把「最近」和「最遠」的距離設成一樣（scenery.enter），視點就只剩轉頭。
  // 這時拖曳、方向鍵的方向要反過來，走路速度由那個距離換算，滾輪改成放大縮小。
  let cam = null, app = null, raise = null;
  const inside = () => cam && cam.minDistance > 0.999 * cam.maxDistance;
  globalThis.__cadCam = (c, a) => {
    cam = c;
    app = a;
    globalThis.__cadCam.now = () => ({ at: c.getPosition().toArray(), look: c.getTarget().toArray(), fov: c.camera.fov, inside: inside() });     // 檢查用
    const { rotate, truck, forward, elevate } = c;
    raise = (d) => elevate.call(c, d, false);
    c.rotate = (x, y, t) => (inside() ? rotate.call(c, -0.45 * x, -0.45 * y, t) : rotate.call(c, x, y, t));
    const pace = (t) => (inside() && !t ? 60 * c.maxDistance : 1);        // 滑鼠拖的（t 是 true）不變；按鍵原本每秒 2 單位，換成每秒 1.2 m
    c.truck = (x, y, t) => truck.call(c, x * pace(t), y * pace(t), t);
    c.forward = (d, t) => forward.call(c, d * pace(t), t);
    c.elevate = (d, t) => (inside() ? Promise.resolve() : elevate.call(c, d, t));      // Q、E：第一人稱改用空白鍵、Shift
    return c;
  };
  // 第一人稱：空白鍵升高、Shift 降低，每秒 1.2 m
  const LIFT = { Space: 1, ShiftLeft: -1, ShiftRight: -1 }, held = new Set();
  let over = null, last = 0;
  const rise = (t) => {
    if (!held.size || !inside()) { held.clear(); return; }
    const way = Math.sign([...held].reduce((s, k) => s + LIFT[k], 0));
    if (way) { raise(way * 120 * cam.maxDistance * Math.min(0.05, Math.max(0, t - last) / 1000)); app.requestRender(); }
    last = t;
    requestAnimationFrame(rise);
  };
  addEventListener('pointermove', (e) => { over = e.target; }, true);
  addEventListener('keydown', (e) => {
    if (!LIFT[e.code] || !inside() || (e.target instanceof Element && e.target.closest('input:not([type=checkbox]), textarea'))) return;
    if (e.code !== 'Space' && rowOf(over)) return;                   // 游標在滑桿上：Shift 是微調
    e.preventDefault();                                              // 不要按到剛才點過的按鈕
    e.stopPropagation();
    if (!held.size) { last = performance.now(); requestAnimationFrame(rise); }
    held.add(e.code);
  }, true);
  addEventListener('keyup', (e) => {
    if (!held.delete(e.code)) return;
    e.preventDefault();
    e.stopPropagation();
  }, true);
  addEventListener('blur', () => held.clear());
  addEventListener('wheel', (e) => {
    if (!inside() || !(e.target instanceof HTMLCanvasElement)) return;
    e.preventDefault();
    e.stopPropagation();
    const k = cam.camera;
    k.fov = Math.max(15, Math.min(95, k.fov * Math.exp((e.deltaY * (e.deltaMode === 1 ? 33 : 1)) / 1500)));
    k.updateProjectionMatrix();
    app.sendCamera && app.sendCamera();
    app.requestRender();
  }, { capture: true, passive: false });
})();
"""


# 網頁解壓後、執行前改的幾處（JS 正規式, 換成什麼）。viser 改版後找不到就維持原樣。
V, J = r"([\w$]+)", r"\(0,([\w$]+)\.jsx\)"
PATCHES = [
    # 讀進 GLB 後一律重算法向量，圓面會有條紋。已經有法向量的就保留
    (V + r"\.geometry\.computeVertexNormals\(\)", "($1.geometry.attributes.normal||$1.geometry.computeVertexNormals())"),
    # 提示原本掛在滑桿、數字框上，調的時候會跳出來。有名稱的欄位改成指到名稱才顯示：
    # 欄位這邊不掛，把提示交給名稱那一格（$1 提示、$8 名稱、$4 viser 的 Tooltip、$9 畫名稱的元件）
    (V + r"!=null&&\(" + V + "=" + J + r"\(" + V + r",(\{zIndex:100,label:\1,[^{}]*\{[^{}]*\}[^{}]*disabled:([\w$]+),)(children:.{0,60}?\)\}\)\)),([\w$]+)!==void 0&&\(\2=\(0,\3\.jsx\)\(([\w$]+),\{",
     "$1!=null&&!$8&&($2=(0,$3.jsx)($4,$5$7,$8!==void 0&&($2=(0,$3.jsx)($9,{tip:$1!=null&&(c=>(0,$3.jsx)($4,$5children:c})),"),
    (J + r"\(`label`,\{htmlFor:" + V + r"\.uuid,", "((t,p)=>$2.tip?$2.tip((0,$1.jsx)(t,p)):(0,$1.jsx)(t,p))(`label`,{htmlFor:$2.uuid,"),
    # 勾選框自己掛提示，也改成交給名稱
    (V + r"!=null&&\(" + V + "=" + J + r"\([\w$]+,\{zIndex:100,label:\1,.{0,120}?`inline-block`\},children:\2\}\)\}\)\),\(0,\3\.jsx\)\(([\w$]+),\{uuid:",
     "(0,$3.jsx)($4,{hint:$1,uuid:"),
    # 第一人稱要改的視角控制
    (r"\.cameraControl=([\w$]+)===null\?null:([\w$]+)\(\1,([\w$]+)\)", ".cameraControl=$1===null?null:$2(globalThis.__cadCam($1,$3),$3)"),
    # 影子：原本的設定在平面上會有網紋
    (r"\"shadow-camera-near\":\.001,(.{0,30}?)\"shadow-bias\":-1e-5,\"shadow-mapSize-width\":1024,\"shadow-mapSize-height\":1024,\"shadow-radius\":8",
     '"shadow-camera-near":.02,$1"shadow-bias":-4e-4,"shadow-normalBias":.0015,"shadow-mapSize-width":2048,"shadow-mapSize-height":2048,"shadow-radius":4'),
]
UNPACK = b"const code=td.decode(heap.subarray(up+ss,up+sz));"
KEEP = UNPACK[:-1] + "".join(f".replace(/{a}/g,{json.dumps(b)})" for a, b in PATCHES).encode() + b";"


class _Page(type(Path())):
    """viser 的網頁資料夾；讀 index.html 時插入 SCRIPT。"""

    def read_bytes(self):
        data = super().read_bytes()
        if self.name != "index.html":
            return data
        data = data.replace(UNPACK, KEEP)                     # viser 改版後找不到就維持原樣
        i = data.rindex(b"</head>")
        return data[:i] + b"<script>" + SCRIPT.encode() + b"</script>" + data[i:]


@contextmanager
def added():
    """在裡面建立的 ViserServer，網頁會帶 SCRIPT。"""
    make = infra.WebsockServer

    def patched(*a, **k):
        if k.get("http_server_root"):
            k["http_server_root"] = _Page(k["http_server_root"])
        return make(*a, **k)
    infra.WebsockServer = patched
    try:
        yield
    finally:
        infra.WebsockServer = make
