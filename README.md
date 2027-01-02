# cad-motion

[![版本](https://img.shields.io/github/v/tag/ETEason/cad-motion?label=version)](https://github.com/ETEason/cad-motion/tags)
[![授權](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)

CAD 機構的運動模擬與干涉檢查工具，也是一個 Claude Code skill，可搭配 [text-to-cad](https://github.com/earthtojake/text-to-cad) 使用。

輸入 STEP 或 STL 和一份設定檔，就能求解四連桿、曲柄滑塊、X 連桿這類**封閉連桿機構**，用原始 CAD 實體檢查整段動作會不會相碰，並在瀏覽器裡操作。

*Motion simulation and interference checking for closed-loop CAD mechanisms, driven by a single config file. Documentation is in Traditional Chinese.*

![在瀏覽器操作曲柄滑塊範例](docs/images/view.jpg)

## 功能

| 功能 | 說明 |
|---|---|
| 封閉機構求解 | 由驅動角度或行程算出每個零件的位置；遇到死點或極限會停下並說明原因 |
| 物理極限 | 從 CAD 實體找出每個驅動會碰到東西的位置，核對設定的行程 |
| 全程干涉檢查 | 列出從哪裡開始相碰、重疊體積和最小間隙；取樣點之間也會檢查，無法證明不相碰的區段會列出 |
| 動態模擬 | 用 MuJoCo 模擬重力、摩擦和止擋，可以用滑鼠拖拉零件 |
| 互動頁 | 滑桿範圍等於目前的物理極限；提供書桌和房間場景、第一人稱視角 |
| 動畫輸出 | 輸出 GLB，可在 text-to-cad 的 Viewer 播放 |
| 參數計算頁 | 用一個 Python 檔定義輸入和公式，產生含滑桿、合格範圍、圖表和 3D 的頁面 |
| 模型更新 | CAD 改過後比對轉軸，再重做極限、干涉和動畫 |

只有門、抽屜這類沒有封閉迴路的關節，用 text-to-cad 內建的關節就夠了。本工具不計算應力、磁鐵、流體、軟材質和電子；靜態應力可以用 text-to-cad 的 `fea` skill。

## 系統需求

- [uv](https://docs.astral.sh/uv/)。Python 3.13 和所有套件由 uv 管理，不影響系統的 Python。
- 目前只在 Linux（x86-64）測試過，Windows 和 macOS 尚未驗證。
- NVIDIA GPU 為選用，用來加速干涉掃描；沒有時改用 CPU，判定結果相同。
- 大型組合件的干涉檢查可能用到 4～8 GB 記憶體。

## 安裝

### Claude Code 外掛

```
/plugin marketplace add ETEason/cad-motion
/plugin install cad-motion@cad-motion
```

安裝後直接描述需求，例如「檢查這組連桿收合時會不會相碰」。也可以只把 [skills/cad-motion](skills/cad-motion) 複製到 `~/.claude/skills/`。

### 命令列

不需要安裝，由 `uvx` 直接執行：

```bash
uvx --managed-python --python 3.13 --from "cad-motion[cad] @ https://github.com/ETEason/cad-motion/archive/refs/tags/v0.7.7.zip" cad-motion --help
```

### 原始碼

```bash
git clone https://github.com/ETEason/cad-motion
cd cad-motion
uv sync --extra cad
```

## 快速開始

範例 [crank_press](skills/cad-motion/examples/crank_press) 是一組曲柄滑塊，包含 CAD 程式、STEP、機構設定和計算頁。下載原始碼後執行：

```bash
cd skills/cad-motion/examples/crank_press
uv run --extra cad cad-motion check mechanism.toml        # 檢查設定，列出重量和假設值
uv run --extra cad cad-motion clearance mechanism.toml    # 檢查轉一圈的干涉
uv run --extra cad cad-motion view mechanism.toml         # 開啟 http://127.0.0.1:8090
```

範例的「有擋塊」組態故意會相碰，所以 `clearance` 會回報 1 組干涉，結束碼是 2。

同一個範例也有參數計算頁，可以調整曲柄半徑、連桿長，並查看數值和圖表：

```bash
uv run --extra cad cad-motion calc calc.py                # 開啟 http://127.0.0.1:8091
```

![參數計算頁](docs/images/calc.jpg)

### 設定檔

機構設定用 TOML 描述零件、關節、封閉迴路和驅動。以下節錄自範例：

```toml
[parts.crank]
source = { step = "crank_press.step", labels = ["Crank"] }

[joints.crank]
type = "revolute"
parent = "base"
child = "crank"
at = [0, 0, 0]                # mm
axis = [0, -1, 0]
range = [0, 360]              # 度
continuous = true

[[loops]]                     # 連桿另一端接回滑塊，形成封閉迴路
name = "wrist"
type = "revolute"
a = "rod"
b = "slider"
at = [115, 0, 0]
axis = [0, 1, 0]

[drives.crank]                # 互動頁上的滑桿
joint = "crank"
label = "曲柄"
```

## 指令

| 指令 | 用途 |
|---|---|
| `check` | 檢查設定、CAD 名稱和轉軸位置，列出重量和假設值 |
| `solve` | 列出整段行程的量測值 |
| `limits` | 用 CAD 找出並核對物理極限 |
| `clearance` | 檢查整段動作的干涉和最小間隙 |
| `animate` | 輸出 GLB 動畫 |
| `view` | 開啟互動頁，預設埠 8090 |
| `update` | 模型改過後重做極限、干涉和動畫；加 `--watch` 會在存檔時自動執行 |
| `calc` | 開啟參數計算頁，預設埠 8091；加 `--print` 只輸出數值 |

| 結束碼 | 意義 |
|---|---|
| `0` | 正常 |
| `1` | 設定或檔案錯誤 |
| `2` | 已完成，但有問題要處理：干涉、極限過寬、數值超出範圍、轉軸和 CAD 不符（`check`），或有新零件未歸類 |
| `3` | `update` 發現模型的轉軸和設定檔不符，已停止，沒有重做 |

各指令的選項見 `cad-motion <指令> --help`。

網頁服務只綁定 127.0.0.1。在遠端主機執行時，請用 `ssh -L` 或 VS Code 的連接埠轉送。

## 文件

- [SKILL.md](skills/cad-motion/SKILL.md)：完整流程、建模注意事項、常見錯誤
- [config.md](skills/cad-motion/references/config.md)：`mechanism.toml` 的所有欄位，以及物理極限的訂法
- [calc.md](skills/cad-motion/references/calc.md)：`calc.py` 的格式

`calc.py` 是會被執行的 Python 程式，請只開啟信任的檔案。

## 準確度與限制

- **判定依據**：位置、角度和干涉以精確求解器和 CAD 實體為準。MuJoCo 的結果受摩擦等假設值影響，只用來觀察動態。
- **驗證**：範例和解析解比對，滑塊位置誤差小於 10⁻⁶ mm；滑塊碰到擋塊的角度在兩側分別為 20.38° 和 20.41°，理論值 20.42°。
- **間隙**：採用 CAD 的理想尺寸，不含製造誤差、配合鬆動和變形。
- **檢查範圍**：只檢查會相對移動的零件，以及設定檔列出的動作。
- **STL**：沒有曲面資料，體積和間隙以網格計算。
- **場景**：光線和亮度只是示意，不影響計算，也不能用來評估實際照度或漏光。

## 開發

```bash
uv run --extra cad pytest                        # 單元測試
uv run --extra cad python checks/example.py      # 整套驗收，約 1 分鐘
```

驗收會操作瀏覽器，需要 Chromium：`uv run --extra cad playwright install chromium`。

主要相依套件：[MuJoCo](https://github.com/google-deepmind/mujoco)、[viser](https://github.com/nerfstudio-project/viser)、mjviser、cadgen、[Warp](https://github.com/NVIDIA/warp)、manifold3d。

問題回報請開 [issue](https://github.com/ETEason/cad-motion/issues)，並附上設定檔、指令和完整訊息。

## 授權

[MIT](LICENSE)
