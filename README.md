# cad-motion

機構模擬與計算工具，搭配 [text-to-cad](https://github.com/earthtojake/text-to-cad) 使用。每個 CAD 專案寫一份設定檔，就能：

- 用**精確求解器**算封閉連桿的位置和角度（四連桿、曲柄滑塊、X 連桿……）；
- 每個做動都有**物理極限**（止擋、行程、零件相碰），走到就停並說明原因；極限可以用 CAD 實體找出來、核對；
- 用原始 **CAD 實體**檢查整段動作有沒有干涉、從幾度開始撞、最小間隙多少；
- 用 **MuJoCo** 看重力、止擋、摩擦，並用滑鼠拖拉；
- 在瀏覽器裡用真實 CAD 外形操作、播放動作，或輸出成 GLB 動畫，用 text-to-cad 的 Viewer 播放；
- 用**滑桿計算頁**調尺寸和位置，馬上看數值、合格範圍、圖表和 3D。
- 滑桿兩端就是目前的物理極限，會跟著其他滑桿變，不會出現拉得到卻做不到的位置。
- 游標放在滑桿上可以用**滾輪**調（按住 Shift 一次一小格）；點過滑桿後用方向鍵調，點一下 3D 畫面後方向鍵改成轉視角。說明在游標停在**名稱**上時才出現。
- **使用情境**：把模型放進書桌或房間（影子、窗光、木紋、可以拖的道具），情境一鍵換白天或夜晚、「室內燈」有開關、窗戶被遮住時房間會變暗；背景由程式產生，不用下載素材。
- **第一人稱視角**：從使用者的眼睛看出去，拖曳轉頭、W A S D 走動、空白鍵升高、Shift 降低、滾輪放大。

不做：應力、磁鐵、流體、軟材質、電子。應力可以用 text-to-cad 的 `fea` skill。

## 安裝

需要 [uv](https://docs.astral.sh/uv/)；Python 3.13 由 uv 自己下載，不動系統的 Python。

**給 Claude Code 用**（之後在任何專案說「檢查這個連桿會不會撞到」就會用上）：

```
/plugin marketplace add ETEason/cad-motion
/plugin install cad-motion@cad-motion
```

不想裝外掛，也可以只複製 [skills/cad-motion](skills/cad-motion) 到 `~/.claude/skills/`。

**直接用指令**，不用先安裝：

```bash
uvx --managed-python --python 3.13 --from "cad-motion[cad] @ https://github.com/ETEason/cad-motion/archive/refs/tags/v0.7.7.zip" cad-motion --help
```

**下載原始碼**：

```bash
git clone https://github.com/ETEason/cad-motion && cd cad-motion
uv sync --extra cad
uv run --extra cad python checks/example.py      # 整套驗收，約 1 分鐘；確認這台設備每個功能都正常
```

有 NVIDIA GPU 會自動用來掃描干涉，沒有就用 CPU，結論相同（`--device cpu` 可強制）。
目前只在 Linux（x86-64）測過。畫面檢查需要 Chromium；缺少時執行 `uv run --extra cad playwright install chromium`。

## 使用

範例是一個[曲柄滑塊](skills/cad-motion/examples/crank_press)，含 CAD 程式、STEP、機構設定和計算頁。

```bash
cd skills/cad-motion/examples/crank_press
uv run --extra cad cad-motion check     mechanism.toml            # 檢查設定和 CAD 名稱，列出重量、假設值
uv run --extra cad cad-motion limits    mechanism.toml --setup 正常   # 用 CAD 找每個驅動會碰到東西的位置，核對寫的極限
uv run --extra cad cad-motion solve     mechanism.toml            # 印出整段範圍的量測值
uv run --extra cad cad-motion clearance mechanism.toml            # 全程干涉檢查；有干涉時結束碼是 2（範例的「有擋塊」故意會撞）
uv run --extra cad cad-motion animate   mechanism.toml            # 輸出 GLB 動畫，用 text-to-cad 的 Viewer 開
uv run --extra cad cad-motion update    mechanism.toml --setup 正常   # 模型改過之後：比對轉軸，重做極限、干涉、動畫；加 --watch 會存檔就重做
uv run --extra cad cad-motion view      mechanism.toml            # 操作介面 http://127.0.0.1:8090
uv run --extra cad cad-motion calc      calc.py                   # 滑桿計算頁 http://127.0.0.1:8091
```

服務只綁 127.0.0.1；在遠端設備上執行時，用 VS Code 的 port forwarding 或 `ssh -L` 開。

- 做法、常見錯誤：[SKILL.md](skills/cad-motion/SKILL.md)
- `mechanism.toml` 全部欄位：[config.md](skills/cad-motion/references/config.md)
- `calc.py` 格式：[calc.md](skills/cad-motion/references/calc.md)。計算檔會被執行，只開自己信任的。

## 準確度和限制

- 位置、角度、干涉以精確求解器和 CAD 實體為準。MuJoCo 的迴路是軟約束，摩擦多半是假設值，只能看動態。
- 間隙是 CAD 的理想尺寸，不含列印誤差、孔的鬆動和變形。
- 使用情境只影響顯示和物理模式的道具，不影響求解、極限和干涉。光線和亮度是示意，不能用來判斷實際多亮或會不會漏光。
- 只檢查會相對移動的零件，以及設定檔寫的動作順序。
- STL 沒有曲面，體積和間隙只用網格算。

## 測試

```bash
uv run --extra cad pytest
uv run --extra cad python checks/example.py
```

## 從 0.1 升級

0.2 起，每個會動的關節都要寫 `range`（實際的極限），或明寫 `continuous = true`；沒寫會報錯。找數字的方法見 [config.md](skills/cad-motion/references/config.md) 最後一節。

## 授權

[MIT](LICENSE)
