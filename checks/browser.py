"""介面驗收共用：啟動服務、開無頭瀏覽器、讀畫面上的數字。"""
import io
import re
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

# 有顯示晶片就用（這台是內建顯示）；沒有時 Chromium 自己退回軟體繪圖，只是比較慢
GL = ["--use-angle=gl-egl", "--enable-gpu", "--ignore-gpu-blocklist"]
SIZE = dict(width=1300, height=800)


class Page:
    def __init__(self, page, port):
        self.p, self.port = page, port

    def text(self):
        return re.sub(r"\s+", " ", self.p.locator("body").inner_text())

    def num(self, k):
        return float(re.search(re.escape(k) + r" ([\-+0-9.e]+)", self.text())[1])

    def click(self, label, wait=700):
        self.p.get_by_text(label, exact=True).filter(visible=True).first.click()
        self.p.wait_for_timeout(wait)

    def ends(self, label):
        """滑桿的兩端：和標籤最近的那支。"""
        y = self.p.get_by_text(label).filter(visible=True).first.bounding_box()["y"]
        s = self.p.get_by_role("slider")
        e = min((s.nth(i) for i in range(s.count())), key=lambda e: abs(e.bounding_box()["y"] - y))
        return tuple(float(e.get_attribute(f"aria-value{k}")) for k in ("min", "max"))

    def box(self, label):
        """滑桿右邊的數字框：取和標籤同一列的那個。"""
        y = self.p.get_by_text(label).filter(visible=True).first.bounding_box()["y"]
        boxes = self.p.locator("input").filter(visible=True)
        return min((boxes.nth(i) for i in range(boxes.count()) if re.fullmatch(r"[\d.\-]+", boxes.nth(i).input_value() or "")),
                   key=lambda e: abs(e.bounding_box()["y"] - y))

    def drive(self, label, v, wait=900):
        e = self.box(label)
        e.click()                                              # 真的用鍵盤打：fill() 偶爾不會觸發這個數字框的更新
        self.p.keyboard.press("Control+a")
        self.p.keyboard.type(str(v))
        e.press("Enter")
        self.p.wait_for_timeout(wait)

    def shot(self, path=None):
        b = self.p.screenshot(path=str(path) if path else None)
        return np.array(Image.open(io.BytesIO(b)).convert("RGB"))

    def drag(self, x, y, dx, dy, steps=12):
        """Ctrl＋右鍵拖，回傳前停住但不放開。"""
        self.p.keyboard.down("Control")
        self.p.mouse.move(x, y)
        self.p.mouse.down(button="right")
        for i in range(1, steps + 1):
            self.p.mouse.move(x + dx * i / steps, y + dy * i / steps)
            self.p.wait_for_timeout(50)
        self.p.wait_for_timeout(300)

    def drop(self):
        self.p.mouse.up(button="right")
        self.p.keyboard.up("Control")


def bound(port):
    out = subprocess.run(["ss", "-ltnH"], capture_output=True, text=True).stdout
    return [r.split()[3] for r in out.splitlines() if r.split()[3].endswith(f":{port}")]


@contextmanager
def opened(config, port, cmd="view", ready="精確解"):
    srv = subprocess.Popen([sys.executable, "-m", "cad_motion.cli", cmd, str(config), "--port", str(port)], stdout=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)
                break
            except OSError:
                time.sleep(0.25)
        with sync_playwright() as pw:
            b = pw.chromium.launch(args=GL)
            p = b.new_page(viewport=SIZE)
            p.set_default_timeout(8000)
            p.goto(f"http://127.0.0.1:{port}/")
            p.get_by_text(ready).first.wait_for(timeout=20000)
            p.wait_for_timeout(2500)
            yield Page(p, port)
            b.close()
    finally:
        srv.terminate()
        srv.wait(10)
