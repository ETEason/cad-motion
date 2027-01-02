# 計算檔 calc.py

一個普通的 Python 檔。完整可跑的例子：[crank_press/calc.py](../examples/crank_press/calc.py)。

```python
from cad_motion.calc import Cad, Eye, Input, Output, Part, Plot, Rod, Scenario, Scene      # 3D 另有 Box、Line、Sheet、Ball、Label

TITLE = "例子"
INPUTS = {                                                                # 名稱要能當 Python 變數
    "load": Input("載重", 10, 0, 50, "N", step=1, group="輸入", note="出處，滑鼠停在滑桿上會顯示"),   # 標籤, 預設, 下限, 上限, 單位
    "arm": Input("力臂", 100, 50, 200, "mm"),
}
# 開關：Input("底座固定", 0, 0, 1, switch=True)，畫面上是勾選框，compute 裡 p.名稱 是 0 或 1
# 跟著走：Input("底座照幾度裝", 34, 0, 43, "度", follow="angle", until="fixed")，平常等於 angle、不顯示；打開 fixed 後停在當下的值，可以自己調
# 已定案：settled=True，整組都定案時那一組預設收起來
OUTPUTS = {"moment": Output("力矩", "N·mm", lo=0, hi=4000, digits=1, group="結果", note="超出時顯示的原因", key=True, about="說明"),   # lo、hi＝合格範圍，超出只標 ⚠；key＝重點
           "reach": Output("伸出", "mm", hi=180, note="碰到牆", stop=True)}          # stop=True：物理極限，實體過不去，滑桿只到那裡
PLOTS = [Plot("力矩", "load", ["moment"])]                                # 可省略。標題、x＝輸入、y＝輸出（同單位）；排在圖表選單最前面

def compute(p):                                                           # 要回傳 OUTPUTS 的每一項，可以多回傳給 scene 用
    if p.arm <= 0: raise ValueError("力臂要大於 0")                       # 算不出來就丟 ValueError，畫面會顯示原因
    return {"moment": p.load * p.arm, "reach": p.arm, "tip": (p.arm, 0, 0)}

PARTS = {"arm": Cad(step="arm.step", labels=["Arm *"], label="支臂", color="#F28C28", colors={"bolt *": "#7D848C"}, opacity=None, look="wood", looks={"bolt *": "metal"})}   # 或 stl=…, scale=…

def scene(p, r):                                                          # 可省略；mm
    changed = "" if p.arm == 100 else f"力臂改成 {p.arm:g}（模型是 100）"
    return [Part("arm", deg=0, about=(0, 0, 0), axis=(0, 1, 0), shift=(0, 0, 0),    # 從 STEP 裡的位置：先繞 about 轉，再移動 shift
                 instead=[Rod((0, 0, 0), r.tip, 10, "#F28C28")], why=changed),
            Eye("坐姿", at=(50, -600, 400), look=r.tip)]                 # 第一人稱的眼睛，會跟著滑桿移動

VIEW = (1, 1, 0.5)                                                        # 從哪個方向看
SCENE = Scene(use="desk", light="day")                                    # 使用情境：none、desk、room；其他欄位（window、height、space、lamp…）同 config.md 的 [scene]
SCENARIOS = {"白天": Scenario(sky="day"), "夜晚": Scenario(sky="night")}  # 使用者自己不容易改的環境：sky 只換窗外、scene 換地方。一鍵到位才寫 values（輸入）、light（連室內燈）、eye；有寫的才換
```

- **物理極限一定要寫 `stop=True`**：行程到底、撞到東西、夾不住。只是不理想的（畫質、餘裕偏小）不要寫，讓使用者看得到差多少。
  `Input` 的下限、上限是最寬的範圍；畫面上滑桿的兩端會再縮到「其他輸入不變時做得到的最後一格」，跟著其他滑桿變。`compute` 丟 `ValueError` 的數字也拉不到。
  兩端的原因在滑桿的提示裡（滑鼠停在名稱上）；預設值不能超過極限；做不到的數字不能載入，也不能匯出。
- **名稱寫短**（2～6 個字，像「畫面尺寸」「立柱露出」）：不要加括號解釋。細節寫在 `Input` 的 `note`、`Output` 的 `about`，滑鼠停在名稱上會顯示。
- **先顯示重點**：做決定或安裝時要用的 5～8 項寫 `key=True`，打開頁面只顯示這些；其他的使用者在「要顯示哪些參數」勾選。超出範圍的一定顯示。都沒寫 `key` 就全部顯示。
- 圖表預設收起來。它回答「拉這支滑桿，某個數值變多快、離界線多遠」，挑尺寸時才需要；一次一張，數值和滑桿都可以換。
- `why` 有字：這個零件改畫 `instead`，並在畫面上說明。STEP 檔不存在時，也會自動改畫 `instead`。
- 同一個 `Part` 名稱在一次 `scene` 裡只能出現一次；沒出現的不顯示。
- 3D 外形：`Box(size, at, color, axis, deg)`、`Rod(a, b, width, color)`、`Line(points, color, width, guide=False)`（`guide=True`＝光路、視線這種輔助線，第一人稱時不畫）、`Sheet(corners, color)`、`Sheet(四個角, image="sample")`（螢幕或投影畫面；也可給圖檔路徑。四邊不平行時照投影變形；關燈時由它照亮房間）、`Ball(at, r, color)`、`Label(text, at)`。
- 命令列：`--print` 只印數值、`--set 名稱=數字 …`、`--export a.json`、`--params a.json`。
- 畫面匯出的 JSON 存在計算檔旁的 `out/`，不會覆蓋舊檔。
