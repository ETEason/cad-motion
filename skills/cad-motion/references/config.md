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
look = "plastic"                              # 質感：plastic、metal、wood、cloth、ceramic、wall（房間的牆）；只影響顯示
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
look = "metal"
basis = "catalog"                             # measured（實測）、catalog（型錄）、assumed（猜的，會列在報告）
note = "鋼"

# ---- 關節：樹狀，每個活動零件當一次 child ----
[joints.hinge]
type = "revolute"                             # revolute（度）、slider（mm）、fixed
parent = "base"
child = "arm"
at = [0, 0, 0]                                # revolute、slider 必填
axis = [0, 1, 0]                              # 同上；右手定則，不必是單位向量
range = [0, 90]                               # 必填（fixed 除外）：實際的物理極限，走到就停。從動關節也要寫
stops = ["根部止擋", "碰到底座"]              # 下限、上限各是什麼擋住的；碰到極限時會顯示
continuous = false                            # true：真的能一直轉、沒有止擋（只給 revolute）；從動的可以不寫 range，有驅動的 range 只當滑桿最寬的範圍
lock = 0                                      # 鎖在這個值（例如調好長度的伸縮桿）；組態可以改
stop_model = "limit"                          # limit：到 range 就停；contact：用 collision 形狀擋
friction = { value = 20, basis = "assumed" }  # N·mm；slider 是 N。也可只寫數字。負載小於它就撐得住；自鎖的蝸桿寫在旋鈕那一端，要大於「負載 ÷ 減速比」
damping = 2                                   # N·mm·s/度；slider 是 N·s/mm

[[loops]]                                     # 樹接不完的接點，兩個零件在這裡重合
name = "pin_c"
type = "revolute"                             # revolute（要 axis）或 ball
a = "rod"
b = "rocker"
at = [80, 0, 40]
axis = [0, 1, 0]

[[couplings]]                                 # 齒比、左右同步：joint = Σ 比例 × 其他關節
joint = "arm_l"                               # 減速機構：joint 寫輸入端，terms 寫輸出端，例如 joint = "knob"、terms = { wheel = 12 }
terms = { arm_r = 1 }

[[interlocks]]                                # 極限跟著另一個關節變：腳架沒收好時，支臂只能折到 80°
joint = "hinge"
by = "leg"
high = [[0, 80], [15, 80], [20, 90]]          # [[by 的值, joint 的上限], …]；中間直線內插，頭尾以外維持頭尾的值
low = [[0, 0]]                                # 下限，寫法相同；low、high 至少寫一個
setups = ["長桿"]                             # 省略＝每個組態
note = "支臂撞腳架"

# ---- 驅動、組態、姿勢、動作 ----
[drives.fold]                                 # 畫面上的滑桿；數量＝機構的自由度
joint = "hinge"
label = "收折"
hold = false                                  # true：物理模式中固定在目前的值，推不動也拖不動
[setups."長桿"]                               # 同一機構的不同狀態
lock = { tube = 30 }
drive_range = { fold = [0, 85] }              # 不能超出關節的 range；兩個數相同＝固定不動
stops = { fold = ["", "桿子撞牆"] }           # 這個組態的 drive_range 是什麼擋住的；空字串＝沿用關節的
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
background = "#2B2F36"

# ---- 使用情境：只影響顯示和物理模式的道具，不影響求解、極限、干涉 ----
[scene]
use = "room"                                  # 打開頁面時用哪個：none、desk（書桌）、room（房間）；畫面上可以換
light = "day"                                 # day（白天、燈關著）、day_on（白天又開燈）、on（晚上開燈）、off（晚上關燈：只剩發光的畫面照亮四周）；畫面上有「室內燈」開關；窗外用情境的 sky 換，情境沒有白天和夜晚時會多一個「白天」開關
window = { at = [0, 45, 500], size = [600, 1100] }     # 窗戶的中心和寬、高；貼到最近的牆，沒寫 space 時牆會移到那裡。外框往室內凸約 40，寬高各多 46；那面牆會擋日光，只有窗洞透光；白天房間的亮度跟著窗洞被擋住多少變。左右兩扇、直框要自己用 scene.models 放，
                                              # 這時 size 寫玻璃看得到的範圍，不要寫到窗框外緣，不然斜的日光會從窗框旁邊漏進來
                                              # true＝自動放在最空的牆；false＝沒有窗戶，也就沒有白天
floor = 0                                     # 房間地板的高度；省略＝機構最低的地方。書桌一定貼著機構最低點
height = 2600                                 # 天花板離地板；省略＝自動
space = [[-1500, -400], [1500, 3000]]         # 房間範圍 [[x0, y0], [x1, y1]]；省略＝自動。家具要靠牆，就把牆設在家具的邊上
lamp = [300, 1500]                            # 60 × 60 cm 方形頂燈的中心；省略＝房間中間
props = true                                  # 書、杯子、盆栽這些道具；物理模式可以拖、會掉落
[[scene.models]]                              # 房間裡的家具，用現成的 CAD；當背景，道具會碰到它
step = "room.step"                            # 寫法同 source（step／stl、labels、scale、rotate、move）
labels = ["Shelf *"]
color = "#C4A27A"
look = "wood"
setups = ["長桿"]                             # 只在這些組態出現；省略＝都在
[eyes."床上"]                             # 第一人稱：眼睛在哪、看哪裡、垂直視角（度）。都沒寫時給一個「正面」
at = [0, 2500, 900]
look = [0, 0, 1700]
fov = 65
[scenarios."夜晚"]                            # 情境：使用者自己不容易改的環境；有寫的才換，其他都不動
sky = "night"                                 # 只換窗外：day、night；室內燈不動
# scene = "room"                              # 換地方；setup = "長桿" 換組態（現場有沒有某樣東西）
# light、pose、eye 也能寫（一鍵到位才用）：light 連室內燈一起換，不能和 sky 一起寫；eye = "" 是離開第一人稱
```

## 物理極限怎麼訂

每個會動的關節都要有極限，不然會畫出實際做不到的樣子。依序找：

1. **原始碼、圖面、實物**：止擋角度、長槽兩端、行程、型錄。
2. **用 CAD 找**：`range` 先寫寬一點，跑 `cad-motion limits mechanism.toml`。它把每個驅動往兩邊走到零件真的相碰，並印出是哪兩個零件。
   重疊累積到 `volume` 才算相碰；止擋的接觸面小時會晚一點，所以也會印出「幾度就開始接觸」，`range` 照那個數字寫。
   會互相影響的，用 `--at 驅動=數字` 換起點多跑幾次，把結果寫成 `[[interlocks]]`。
3. **從動關節**照抄 `limits` 印出的「走過」範圍，往外取整 0.01；它們跟著驅動停，不要比驅動先到。

數字往安全側取整（早一點停）。內插的兩點之間如果曲線往不安全的方向彎，就多加幾點。
改完再跑一次 `limits`：極限寫得太寬、或允許的範圍裡有零件相碰，都會標 ✗，結束碼 2。
它是取樣檢查，偏差約 0.05 mm；整段動作要證明不相碰，用 `clearance`。
