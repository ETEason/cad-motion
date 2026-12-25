# mechanism.toml 全部欄位

單位：mm、度、kg；力 N、力矩 N·mm。位置、方向一律是**參考姿勢**（STEP 裡的樣子，所有關節值＝0）的世界座標。
多寫或拼錯欄位會報錯。沒列「必填」的都可省略。完整可跑的例子：[crank_press](../examples/crank_press/mechanism.toml)。

```toml
schema = 1                                    # 必填
name = "my_mechanism"                         # 必填

[world]                                       # 省略就是這些值
gravity_dir = [0, 0, -1]
gravity = 9.81

# ---- 零件：一起移動的實體 ----
[parts.base]
fixed = true                                  # 至少一個
[parts.arm]
source = { step = "arm.step", labels = ["Arm *", "bolt 1"] }   # 路徑從設定檔算；省略 labels＝整個檔案；可用 * ?
# source = { stl = "arm.stl", scale = 25.4 }                   # STL 必須是封閉網格；不是 mm 才寫 scale
# source = [{ step = "a.step", move = [0, 0, 50], rotate = [0, 0, 90] }, { stl = "b.stl" }]   # 多個來源；先轉再移到參考姿勢
density = { g_cm3 = 1.27, basis = "assumed", note = "PETG 實心" }
# mass = { kg = 0.25, basis = "measured" }    # 或寫總重；和 density 都沒有時用 [[materials]]
com = [0, 61, 1740]                           # 重心；省略＝由 CAD 算。沒有 CAD 又要跑物理時要寫
color = "#F28C28"
visual = [{ cylinder = [5, 100], at = [0, 0, 50], axis = [0, 0, 1] }]      # 沒有 CAD 時的簡化外形：box = [三邊全長] 或 cylinder = [半徑, 長]
collision = [                                 # 省略＝不碰撞。軸和孔用關節表示，不要做成碰撞
  { box = [20, 10, 5], at = [0, 0, 0] },
  { hull = ["Arm *"], within = [[0, -10, 0], [50, 10, 20]] },   # CAD 凸包；凹形零件用 within 切成幾塊
  { points = [[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]] },
]

[[materials]]                                 # 依實體名稱給重量、顏色，跨所有零件；由上往下第一個符合的算數
labels = ["bolt *"]
g_cm3 = 7.85                                  # 或 kg_each＝每個實體的重量（CAD 畫實心、實際空心時用）
color = "#7D848C"
basis = "catalog"                             # measured（實測）、catalog（型錄）、assumed（猜的，會列在報告）
note = "鋼"

# ---- 關節：樹狀，每個活動零件當一次 child ----
[joints.hinge]
type = "revolute"                             # revolute（度）、slider（mm）、fixed
parent = "base"
child = "arm"
at = [0, 0, 0]                                # revolute、slider 必填
axis = [0, 1, 0]                              # 同上；右手定則，不必是單位向量
range = [0, 90]                               # 有驅動的關節必填
lock = 0                                      # 鎖在這個值（例如調好長度的伸縮桿）；組態可以改
stop_model = "limit"                          # limit：到 range 就停；contact：用 collision 形狀擋
friction = { value = 20, basis = "assumed" }  # N·mm；slider 是 N。也可只寫數字
damping = 2                                   # N·mm·s/度；slider 是 N·s/mm

[[loops]]                                     # 樹接不完的接點，兩個零件在這裡重合
name = "pin_c"
type = "revolute"                             # revolute（要 axis）或 ball
a = "rod"
b = "rocker"
at = [80, 0, 40]
axis = [0, 1, 0]

[[couplings]]                                 # 齒比、左右同步：joint = Σ 比例 × 其他關節
joint = "arm_l"
terms = { arm_r = 1 }

# ---- 驅動、組態、姿勢、動作 ----
[drives.fold]                                 # 畫面上的滑桿；數量＝機構的自由度
joint = "hinge"
label = "收折"
hold = false                                  # true：物理模式中不放開
[setups."長桿"]                               # 同一機構的不同狀態
lock = { tube = 30 }
drive_range = { fold = [0, 85] }              # 兩個數相同＝固定不動
omit = ["screen"]                             # 這個組態拿掉的零件（後面不能還連著東西）
[poses]
"收起" = { fold = "max" }                     # 數字、"min" 或 "max"
[motions.stow]                                # clearance、animate 用；每一步只寫有變的驅動
label = "收折"
setups = ["長桿"]                             # 省略＝每個組態
steps = [{ fold = 0 }, { fold = "max" }]

# ---- 量測值、外力、接觸、干涉門檻、畫面 ----
[measures.tilt]
label = "傾角"
type = "angle"                                # angle：零件繞 axis 轉幾度；要 part、axis
part = "arm"
axis = [0, 1, 0]
offset = 37                                   # 參考姿勢時顯示的值
[measures.height]
type = "point"                                # point：零件上一點的座標；要 part、at
part = "arm"
at = [0, 0, 100]
component = "z"
[measures.slide]
type = "joint"                                # joint：關節值；要 joint
joint = "hinge"

[[forces]]
name = "手推"
part = "arm"
at = [0, 0, 100]
force = [0, 5, 0]                             # N
enabled = false

[contact]
friction = 0.3
ignore = [["arm", "base"]]                    # 不互相碰撞的零件

[clearance]
near = 1.0                                    # 間隙小於這個就列出，mm
volume = 1.0                                  # 重疊超過這個才算干涉，mm³
[[clearance.expected]]                        # 本來就該重疊的配合
a = "insert 1"                                # STEP 裡的實體名稱
b = "Arm 1"
max_volume = 60
reason = "熱熔螺母壓入"

[view]
from = [1, 1, 0.5]                            # 從哪個方向看
background = "#DDE3EA"
```
