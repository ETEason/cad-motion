---
name: cad-motion
description: 機構模擬與計算（mechanism simulation）。CAD 專案裡有會動的零件，要算封閉連桿（四連桿、曲柄滑塊、X 連桿、支撐桿）的位置，檢查整段動作有沒有干涉和最小間隙，看重力、摩擦、止擋下會怎麼動，把封閉機構做成 CAD Viewer 動畫，或做一頁滑桿調尺寸看數值、圖表和 3D 時使用。輸入是 STEP／STL 加一份 mechanism.toml 或 calc.py。單純的門、抽屜、齒輪轉動用 cadgen 內建關節即可，不需要這個。
license: MIT
---

# cad-motion：機構模擬與計算

來源：[ETEason/cad-motion](https://github.com/ETEason/cad-motion)。下面的 `cad-motion` 都是指：

```bash
uvx --managed-python --python 3.13 --from "cad-motion[cad] @ https://github.com/ETEason/cad-motion/archive/refs/tags/v0.4.1.zip" cad-motion
```

需要 [uv](https://docs.astral.sh/uv/)。第一次會下載套件（幾百 MB），之後用快取，不會裝進系統或專案。沒有網路時在 `uvx` 後面加 `--offline`。
有 NVIDIA GPU 會自動用來掃描干涉，沒有就用 CPU，結論相同。

## 先選工具

| 需求 | 用什麼 |
|---|---|
| 樹狀關節（門、抽屜、機械手臂、齒比），只要在 CAD Viewer 拉滑桿看姿勢 | cadgen 內建 `kinematics=`（cad skill 的 kinematics.md） |
| 只檢查一個固定姿勢的干涉或尺寸 | cad skill 的檢查程式（`cadgen.geometry`） |
| 從一句話快速做出能玩的 3D 物件、粗略看會不會動或彎 | [Claude 3D Builds](https://claude.com/blog/claude-3d-builds)（在 Claude App 裡，由使用者開） |
| **封閉迴路**：動一個零件，其他零件的位置要解方程式 | `mechanism.toml` |
| **整段動作**的干涉、最小間隙、從幾度開始撞 | `mechanism.toml`＋`clearance` |
| 重力、摩擦、止擋、用滑鼠拖拉 | `mechanism.toml`＋`view` 的物理模式 |
| 調尺寸或位置，馬上看公式結果、合格範圍、圖表 | `calc.py` |

不做：應力和變形、磁鐵、流體、軟材質、電子。

## 整套流程

工具是通用的：每個專案只寫設定檔（`mechanism.toml`、`calc.py`），不改工具、不替單一專案寫專用程式。前一步沒過，不要往下做。

| 步驟 | 用什麼 | 過了才往下 |
|---|---|---|
| 1. 建模 | cad skill；每個實體要有名稱 | 尺寸核對過 |
| 2. 寫機構設定 | `mechanism.toml`＋`check`、`solve` | 能求解，至少一項和手算或原始碼相同 |
| 3. 定物理極限 | `limits` | 結束碼 0：允許的範圍裡沒有零件相碰 |
| 4. 查整段動作 | `clearance`、`animate` | 沒有干涉，間隙夠 |
| 5. 給使用者操作 | `view` | 滑桿兩端和原因看過一遍 |
| 6. 調尺寸 | `calc` | 使用者決定數字 |
| 7. 改回模型 | cad skill 改原始碼重建 | 重跑 2～4 |
| 8. 出圖或列印 | 有裝的話用 engineering-drawing、dfam-check、gcode 等 skill | — |

只需要其中幾步就只做那幾步。沒有封閉迴路或會動的零件時，跳過 2～5。

## 做一份機構設定

1. **準備 STEP。** 每個實體要有名稱（build123d 的 `.label`），而且擺在同一個姿勢；這就是「參考姿勢」，所有關節值都是 0。
   選一個不在極限、迴路沒有拉成一直線的姿勢比較穩。
2. **抄範例。** 把 [examples/crank_press/mechanism.toml](examples/crank_press/mechanism.toml) 複製到專案再改。全部欄位見 [references/config.md](references/config.md)。
   - `parts`：一起移動的實體算一個零件，用 `labels` 挑（可用 `*`、`?`）。至少一個 `fixed = true`。
   - `joints`：排成樹，每個活動零件剛好當一次 `child`。接不完的接點寫在 `[[loops]]`。
   - `at`、`axis`：直接從 CAD 原始碼的常數抄，不要目測。單位 mm、度。
   - `drives`：使用者能拉的那幾個自由度；數量要等於機構真正的自由度，迴路才有唯一解。
   - `range`、`stops`：**每個會動的關節都要寫實際的物理極限和是什麼擋住的**，走到就停。真的能一直轉才寫 `continuous = true`。
     極限會跟著別的關節變的（沒收好腳架就不能折到底），寫 `[[interlocks]]`。找法見 config.md 最後一節。
   - 重量寫 `[[materials]]` 的密度，由 CAD 體積算。量過的標 `basis = "measured"`，猜的標 `"assumed"`。
3. **檢查**，有錯先照訊息改（會指出零件和欄位）：
   ```bash
   cad-motion check mechanism.toml       # 名稱對不對得上、能不能求解、重量、假設值、漏掉的零件
   cad-motion limits mechanism.toml      # 用 CAD 找每個驅動真的會碰到東西的位置，核對寫的極限；結束碼 2＝極限太寬
   cad-motion solve mechanism.toml       # 印出整段範圍的量測值；拿幾個點和手算或原始碼比
   ```
4. **干涉和動畫**（要寫 `[motions]`）：
   ```bash
   cad-motion clearance mechanism.toml   # 報告在設定檔旁的 out/；結束碼 2＝有干涉
   cad-motion animate mechanism.toml     # 輸出 STEP＋動畫，再用 CAD Viewer 開
   ```
5. **給使用者操作**：在背景執行，然後給網址。
   ```bash
   cad-motion view mechanism.toml --port 8090      # http://127.0.0.1:8090
   ```
   滑桿兩端會自動等於**目前**的物理極限，跟著其他滑桿即時變；現在不能動的滑桿不顯示，下面用 🔒 寫原因。
   所以極限和 `stops`、`note` 的原因寫對，畫面就不會出現拉得到卻做不到的位置；不要另外寫死滑桿範圍。
   告訴使用者：游標放在滑桿上可以用滾輪調（Shift 一次一小格）；點一下 3D 畫面後，方向鍵才是轉視角；說明停在名稱上才出現，調的時候不會跳出來。

6. **放進使用情境**（可省略；給人看成品、或要判斷使用時的視線和擺放時才寫）：設定檔加 `[scene]`、`[eyes]`、`[scenarios]`，計算頁用 `SCENE`、`Eye`、`SCENARIOS`。
   - 桌上的東西用 `desk`，掛在牆上、門上或人會走動的用 `room`；家具有 CAD 就寫 `[[scene.models]]`，不要另外寫程式畫。
   - 房間照實際的樣子寫：家具靠哪面牆（`space`）、天花板高（`height`）、有沒有窗（`window`）、燈在哪（`lamp`）。不知道的先問或標明是估計。
   - `eyes` 寫使用者真的會待的位置（坐著、躺著、站著）；`scenarios` 只做 2～4 個，每個對應一種實際用法。
   - 看螢幕、投影用 `light = "off"`：房間只有畫面照出來的光。
   - 情境不影響求解、極限和干涉。道具只有 `view` 的物理模式能拖；計算頁的道具只是擺設。沒寫 `collision` 的零件用凸包碰道具，凹處會被填滿。
   - 畫面由看網頁那台電腦的 GPU 即時畫，不用事先算圖；物理用執行工具那台的 CPU。
   - 操作方式會在第一次開網頁時彈出，之後在「外觀 → 操作說明」。按「情境」一鍵切換。第一人稱按眼睛的名稱進去，拖曳＝轉頭，W A S D＝走動，空白鍵＝升高，Shift＝降低，滾輪＝放大，按「離開」回來。

**畫面上的名稱要短**，像一般 App：按鈕、情境、眼睛、滑桿 2～5 個字（「觀影」「開燈」「重設」），不寫句子、不寫操作說明；分組已經說過的不重複；單位寫 `°`、`mm`；細節放 `note`、`about`，游標停在名稱上才看得到。

`check` 通過不代表設定正確。至少做一項獨立核對：手算、原始碼的公式，或把某個姿勢直接用 CAD 建出來比。

## 做一頁滑桿計算

複製 [examples/crank_press/calc.py](examples/crank_press/calc.py) 再改；格式見 [references/calc.md](references/calc.md)。

```bash
cad-motion calc calc.py --port 8091                          # 開網頁
cad-motion calc calc.py --print --set angle=120 r=30         # 只印數值；結束碼 2＝有項目超出範圍
```

- 實體做不到的（行程到底、撞到、夾不住、對不到焦）在 `Output` 寫 `stop=True`，滑桿兩端會自動縮到做得到的範圍，算不出來的數字也拉不到；只是不理想的留給 ⚠。
- 重點寫 `key=True`（5～8 項），打開頁面只看到這些；用使用者習慣的單位（例如螢幕寫吋），不要把算得出來的都攤開。
- 使用者實際會動手調的（高度、距離、角度）都要有滑桿，不要只當成算出來的結果；公式會自動對準的，就做成「相對自動位置的微調」，預設 0。調完要照著裝的數字（離地高度、尺標）列為重點。
- 分清楚階段：還在設計的尺寸放前面；已經下單或印好的寫 `settled=True` 收起來，把位置留給安裝和使用時會調的。
- 滑桿停在某處，要先確認是真的零件擋住，還是公式的假設擋住（例如「距離一定不變」）；是假設就改公式，不要當成物理極限。
- 公式要寫出處，並和原始碼或實測比對過才交給使用者。
- 3D 可以放正式 CAD 模型（`PARTS`、`Part`）。CAD 形狀不會跟著尺寸滑桿變，改到尺寸時用 `why` 說明並畫簡化外形。
- 只讀專案，不改原始碼；匯出的 JSON 要不要套回模型，由使用者決定。計算檔會被執行，只開自己信任的。

## 回報時要說清楚

- **位置、角度、干涉以精確求解器為準。** MuJoCo 只看動態；反彈、快慢受假設的摩擦影響，只能參考。
- 間隙是 CAD 的理想尺寸，不含列印誤差、孔的鬆動和變形。
- `clearance` 只檢查會相對移動的零件，也只檢查 `[motions]` 寫的順序。
- 極限的出處要說：是原始碼、實物量的，還是 `limits` 用 CAD 找的。CAD 沒畫的東西（線、手、沒建模的零件）擋不到。
- 列出 `check` 印出的假設值，不要把猜的重量、摩擦說成事實。
- 結果和手算或舊資料對不上時先找原因，不要放寬容許值。

## 常見錯誤

| 訊息或現象 | 原因和做法 |
|---|---|
| 「已經是關節…的 child」「關節繞成一圈」 | 封閉機構多了一個連接；把其中一個改寫成 `[[loops]]` |
| 「沒有經由關節連到固定件」 | 漏了關節；不會動的零件寫 `fixed = true`，或用 `type = "fixed"` 接到別的零件 |
| 「labels…沒有對應的零件」 | 名稱不對；訊息會列出最接近的名稱 |
| 「已到極限：…」 | 正常：訊息說明是什麼擋住的。覺得不該停在那裡，就用 `limits` 核對，不要直接把 `range` 放寬 |
| 「每個會動的關節都要寫實際的極限」 | 0.1 版的設定檔沒有寫；用 `limits` 找出數字再補上 |
| 求解失敗、停在某個角度（死點） | 那個姿勢真的到不了（縮小 `range`），或 `at`／`axis` 抄錯：先看參考姿勢的封閉誤差 |
| 死點餘裕接近 0 | 連桿快拉成一直線，位置對誤差很敏感；避開那一段或換驅動 |
| 往反方向轉 | `axis` 用右手定則；把方向反過來 |
| 一開始就報干涉 | 本來就壓在一起的配合，寫進 `[[clearance.expected]]` 並註明原因；先確認不是模型真的重疊 |
| 物理模式掉下去穿過止擋 | `stop_model = "contact"` 但沒寫 `collision` |
| 鋁管太重 | CAD 畫成實心；在 `[[materials]]` 用 `kg_each` 寫實際重量 |
| 情境畫面不順 | 看網頁的電腦沒開硬體加速，或顯示晶片太舊；情境選「無」就不畫影子和背景 |
| port 被占用 | 換 `--port`；不要停掉不是自己啟動的服務 |
| 遠端看不到網頁 | 服務只綁 127.0.0.1；用 VS Code 的 port forwarding 或 `ssh -L` |
