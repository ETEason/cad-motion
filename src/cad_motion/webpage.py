"""加在 viser 網頁裡的一小段程式：滾輪調滑桿、方向鍵不再同時轉動 3D 視角、曲面保留算好的法向量。

viser 的 3D 視角監聽整頁的方向鍵，只避開文字框，沒有避開滑桿；滑桿也不支援滾輪。
這裡只在送出網頁時插入 <script>（viser 自己輸出單檔網頁也是這樣插），不改 viser 安裝的檔案。
"""

from __future__ import annotations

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
})();
"""


# viser 讀進 GLB 後一律重算法向量，圓面會有條紋。已經有法向量的就保留。
UNPACK = b"const code=td.decode(heap.subarray(up+ss,up+sz));"
KEEP = UNPACK[:-1] + rb".replace(/([\w$]+)\.geometry\.computeVertexNormals\(\)/g,'($1.geometry.attributes.normal||$1.geometry.computeVertexNormals())');"


class _Page(type(Path())):
    """viser 的網頁資料夾；讀 index.html 時插入 SCRIPT。"""

    def read_bytes(self):
        data = super().read_bytes()
        if self.name != "index.html":
            return data
        data = data.replace(UNPACK, KEEP)                     # viser 改版後找不到就維持原樣，只是有條紋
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
