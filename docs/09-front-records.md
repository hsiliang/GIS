# 立面記錄（front records）

每棟臨街建物一個 JSON 檔，記錄從自拍影片**讀到**的立面，再由程式做成立體零件。檔案與截圖都是私有資料（`local/fronts/`、`data/local/p1/packs/`），不進 git；影像只用來觀察，**不當貼圖**。不記錄人、車、盆栽、堆放雜物。

流程：`footage/packs.py` 取每面牆不同角度的截圖與帶公尺格線的拉正圖 → 人或 agent 觀察並寫記錄 → `scene/front_preview.py ID` 畫正視圖與截圖並排核對 → 匯出時由 `scene/front_record.py` 做成零件、`scene/signart.py` 畫招牌。

## 座標
`u`：由街上看，從牆左端起算（m）。`z`：拉正圖格線上的高度（m）。`w`：由牆面向外（m），負值在牆後（騎樓內）。
拉正圖的高度可能差一到兩成，所以另記 `fit`：`{"ground": 人行道在格線上的高度, "scale": 真實高度 / 格線高度}`。用店門（約 2.1 m）、樓層高（約 3.0–3.6 m）、屋頂與圖上樓高判斷。**只有招牌和零件的 z 用格線值，倍率由程式套用。**
離牆面有距離的東西（直式招牌、電桿）在不同截圖的格線上會左右移動，貼在牆上的不會；用這點分辨前後。

## 欄位
```
{"building": ID, "wall": 牆編號（預設 0）, "captures": [用到的秒數], "fit": {...},
 "arcade": {"depth": 3.0, "seen": ...} 或省略,
 "surface": [...], "parts": [...], "signs": [...],
 "use": "一樓用途", "hidden": "哪些部分看不到", "notes": "..."}
```
每一項都要有 `seen`：`seen`（看得清楚）、`partly`（看得到一部分）、`inferred`（推估，例如被公車擋住）。

### surface（牆面，後面的蓋在前面上）
`u0,u1,z0,z1, material, colour "#rrggbb", tile [寬, 高], joint 縫色`。材質：paint, tile, brick, stone, concrete, metal, sheet（浪板）, plastic, wood, glass, cloth, dark。二丁掛磁磚約 `[0.227, 0.06]`，方磚 `[0.1, 0.1]` 等。

### massing（選填，影片看到的量體與圖資不符時）
單位是真實公尺（離人行道）。`{"top": 5.7, "floors": 1, "seen": ...}` 改整棟高度（女兒牆另加 1 m；不寫 floors 且低於 6 m 當鐵皮屋）；
`{"street_top": 3.9, "set_back": 3.0, "seen": ...}` 表示臨街只到 3.9 m，以上的牆退後 3 m。高於該處的 surface 和 parts 會一起退後；
立在前排屋頂上的東西（招牌架、水塔）在該 part 加 `"front": true`。招牌不退後。

### parts（`kind`）
| kind | 欄位（`w` 為基準面，預設 0） |
|---|---|
| box | u0,u1,z0,z1,w0,w1,colour,material：樑、線板、柱、女兒牆、雨庇等 |
| window | u0..z1, panes 或 mullions [u], transoms [z], frame, frame_width, glass clear/dark/frosted/mirror, recess, curtain 顏色, curtain_span [0,1], sill, hood 深度 |
| cage | u0..z1, depth, pattern bars/bars_rail/grid/diamond, pitch, bar, rails [z], colour, roof 顏色 |
| railing | u0..z1, w, pitch, bar, rails, ends, colour |
| balcony | u0..z1（女兒牆範圍）, depth, colour, material, tile |
| awning | u0,u1,z0（外緣）,z1（牆上）, depth, colour, stripes, stripe, valance, material sheet/cloth/clear_plastic |
| ac | u0,z0, wide, tall, deep, fans 1/2, colour, rack 架子顏色 |
| shutter | u0..z1, colour, slat, open 0–1, box 箱高, box_depth, box_colour |
| door | u0..z1, style glass/metal/wood/gate, leaves, colour, glass, jamb |
| pipe | points [[u,z],...], r, colour |
| case | u0..z1, depth, colour, what letter/meter/switch/vent/atm/lamp/camera, count |
| column | u0..z1, depth, colour, material, tile：騎樓柱 |
| steps | u0,u1,z1,w0,w1,count,colour,material |
| tank | u0,z0,w（負值）,r,tall,colour：屋頂水塔 |

騎樓內的門、玻璃、鐵捲門用負的 `w`（例如 `-3.0`）。

### signs
`form`：`board` 橫式燈箱（u0,u1,z0,z1,out0,out1,lean）；`fin` 直式懸挑（u 中心, z0,z1, out0,out1 伸出範圍, thick）；`panel` 薄板、布條、玻璃貼；`letters` 立體字（不給 ground）。另有 `side` 側面顏色、`lit`、`text` [看到的文字]、`art`。

`art`：`{"ground": 顏色或漸層, "ops": [...]}`，單位公分，由左上角起算；寬高就是招牌大小（fin 的寬是 out1-out0）。步驟與欄位見 `scene/signart.py` 開頭；標誌用 `path`（SVG 路徑）、`ellipse`、`poly` 向量重畫。字型名稱：hei, hei_bold, hei_black, ming, ming_bold, ming_black, kai, wei, li, round, cute, brush（中文）；latin, latin_bold, latin_black, latin_narrow, latin_serif, latin_round, latin_script, impact, futura（英數）。`h` 是中文字框高；英數是大寫字高。

看不清的字不要猜成事實：`text` 寫 `(看不清)`，圖上用色塊或線條表示。店名照實記錄；個人姓名、手機號碼不記錄。
