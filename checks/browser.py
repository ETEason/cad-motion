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

    def slider(self, label):
        """和標籤最近的那支滑桿。"""
        y = self.p.get_by_text(label).filter(visible=True).first.bounding_box()["y"]
        s = self.p.get_by_role("slider")
        return min((s.nth(i) for i in range(s.count())), key=lambda e: abs(e.bounding_box()["y"] - y))

    def ends(self, label):
        e = self.slider(label)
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

    def wheel(self, label, n, fine=True):
        """游標放在滑桿上轉滾輪 n 格（正的往上）；fine＝按住 Shift，一次一小格。回傳數字框的值。"""
        b = self.slider(label).bounding_box()
        self.p.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
        if fine:
            self.p.keyboard.down("Shift")
        for _ in range(abs(n)):
            self.p.mouse.wheel(0, -100 if n > 0 else 100)
            self.p.wait_for_timeout(120)
        if fine:
            self.p.keyboard.up("Shift")
        self.p.wait_for_timeout(900)
        return float(self.box(label).input_value())

    def keys(self, label):
        """方向鍵：(選了滑桿時數值變多少, 3D 畫面變了幾個像素, 點過 3D 畫面後數值變多少, 3D 畫面變了幾個像素)。要挑不會讓模型動的滑桿。"""
        val, view = lambda: float(self.box(label).input_value()), lambda: self.shot()[120:, :850].astype(int)
        out = []
        for ready in (lambda: self.slider(label).focus(), lambda: self.p.mouse.click(300, 700)):
            ready()
            self.p.wait_for_timeout(300)
            v, a = val(), view()
            self.p.keyboard.press("ArrowRight", delay=400)
            self.p.wait_for_timeout(900)
            out += [round(val() - v, 6), int((np.abs(view() - a).max(-1) > 30).sum())]
        return out

    def tips(self, label):
        """提示文字：(游標停在滑桿上, 停在數字框上, 停在名稱上, 離開名稱回到滑桿上)；沒有出現是空字串。"""
        tip, out = self.p.locator("[role=tooltip]").filter(visible=True), []
        for e in (self.slider(label), self.box(label), self.p.get_by_text(label).filter(visible=True).first, self.slider(label)):
            b = e.bounding_box()
            self.p.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2, steps=5)
            self.p.wait_for_timeout(1300)
            out.append(" ".join(tip.all_inner_texts()))
        return out

    def cam(self):
        """(眼睛位置, 看的方向, 視角)，場景座標（viser 根節點把 (x, y, z) 轉成 three.js 的 (-y, z, -x)）。"""
        c = self.p.evaluate("() => globalThis.__cadCam.now()")
        at, look = (np.array([-v[2], -v[0], v[1]]) for v in (c["at"], c["look"]))
        return at, (look - at) / np.linalg.norm(look - at), c["fov"]

    def walk(self, eye):
        """進第一人稱走一趟：(進去時的位置, 拖曳後位置移動, 頭轉幾度, 按 W 走多遠, 高度變多少, 滾輪後視角變多少, 離開後和原來差多少)。"""
        was = self.cam()
        self.click(eye, 900)
        a = self.cam()
        self.p.mouse.move(400, 650)
        self.p.mouse.down()
        self.p.mouse.move(520, 650, steps=6)
        self.p.mouse.up()
        self.p.wait_for_timeout(500)
        b = self.cam()
        self.p.keyboard.press("w", delay=500)
        self.p.wait_for_timeout(500)
        c = self.cam()
        self.p.mouse.wheel(0, -300)
        self.p.wait_for_timeout(400)
        d = self.cam()
        self.click(eye, 900)                                   # 焦點留在按鈕上：空白鍵不能再按到它
        lift = [self.cam()[0]]
        for key in ("Space", "Shift", "q"):
            self.p.keyboard.press(key, delay=500)
            self.p.wait_for_timeout(500)
            lift.append(self.cam()[0])
        self.lift = [v - u for u, v in zip(lift, lift[1:])]    # 空白鍵、Shift、Q 各讓眼睛移動多少
        self.click("離開", 900)
        e = self.cam()
        turned = float(np.degrees(np.arctan2(a[1][1], a[1][0]) - np.arctan2(b[1][1], b[1][0])))
        step = c[0] - b[0]
        return a[0], float(np.linalg.norm(b[0] - a[0])), (turned + 180) % 360 - 180, float(step[:2] @ b[1][:2] / np.linalg.norm(b[1][:2])), float(step[2]), d[2] - c[2], float(np.linalg.norm(e[0] - was[0]) + abs(e[2] - was[2]))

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
def opened(config, port, cmd="view", ready="數值", fresh=False):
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
            if not fresh:                                      # 第一次開網頁的說明視窗會擋住畫面
                p.add_init_script("localStorage.setItem('cad-motion-help', '1')")
            p.set_default_timeout(8000)
            p.goto(f"http://127.0.0.1:{port}/")
            p.get_by_text(ready).first.wait_for(timeout=20000)
            p.wait_for_timeout(2500)
            yield Page(p, port)
            b.close()
    finally:
        srv.terminate()
        srv.wait(10)
