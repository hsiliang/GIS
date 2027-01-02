# 試點 P1 程式

計畫見 [`docs/05-pilot-plan.md`](../../docs/05-pilot-plan.md)。這裡只有程式；中心點、路名、媒體與所有成果都在 `local/`、`data/raw/`、`data/local/`（皆不進 git）。

## 指令（在專案根目錄執行）

```sh
.venv/bin/python scripts/pilot/run.py init             # 建資料夾與狀態庫，驗證設定檔
.venv/bin/python scripts/pilot/run.py fetch            # 下載 OSM、DEM、電桿、建照；做完的自動跳過
.venv/bin/python scripts/pilot/run.py tiles            # 低速下載 NLSC 圖磚（可中斷續跑，只存本機）
.venv/bin/python scripts/pilot/layers.py labels        # 讀電子地圖上的門牌（macOS 內建文字辨識）
.venv/bin/python scripts/pilot/layers.py build         # 建物、路面、地面高程圖層 -> data/local/p1/layers/current
.venv/bin/python scripts/pilot/holdout.py crops        # 裁出不含任何向量的正射影像，供獨立判讀
.venv/bin/python scripts/pilot/holdout.py collect 判讀.json --second 複測.json   # 凍結檢核集
.venv/bin/python scripts/pilot/run.py status           # 列出工作，更新 state/HANDOFF.md
.venv/bin/python scripts/pilot/score.py verify-baseline   # 重現舊專案基準值
.venv/bin/python scripts/pilot/score.py convert-old       # 舊資料轉成共用格式（只讀 JSON）
.venv/bin/python scripts/pilot/score.py score 資料集資料夾 --network OSM.json [--holdout 檢核集.json]
.venv/bin/python scripts/pilot/score.py compare 舊報告.json 新報告.json
.venv/bin/python scripts/pilot/area.py --buildings 資料集 --road 資料集 --network OSM.json
.venv/bin/python scripts/pilot/source_compare.py          # 圖資兩兩比對，不經過我們的成果
.venv/bin/python scripts/pilot/ortho_check.py measure     # 多航次正射影像量樓高與平面偏移 -> layers/relief.json
.venv/bin/python scripts/pilot/refine.py build            # 第二輪：方正化、樓高、電桿、道路分類、標線 -> layers/refined
.venv/bin/python scripts/pilot/refine.py clip             # 裁到正式範圍 -> layers/refined_area
.venv/bin/python scripts/pilot/refine.py answers          # 道路分類與使用者答案的一致程度
.venv/bin/python scripts/pilot/holdout_relief.py          # 檢核角點去除高樓位移（不改凍結檔）
.venv/bin/python -I scripts/i3s_heights.py                # 官方樓高（NLSC I3S，節點 406、801；有快取）
.venv/bin/python scripts/pilot/scene/export.py            # 圖層 -> Blender 用的場景檔（data/local/p1/scenes/mvp）
.venv/bin/python scripts/pilot/footage/drone.py frames M1   # 空拍影片；其餘步驟見 docs/07-video-route.md
.venv/bin/python scripts/pilot/footage/street.py 重建資料夾 錨點.json   # 步行影片量對街立面高度，見 docs/07 §5
.venv/bin/python scripts/pilot/footage/fronts.py 重建資料夾                # 對街立面拉正成平面圖，讀牆色（street.py 之後跑）
.venv/bin/python scripts/pilot/footage/street_floor.py 重建資料夾          # 步行影片的路面俯視拼圖，供判讀標線
.venv/bin/python scripts/pilot/media_inventory.py         # 只讀 local/media_sources.json 列出的檔案
.venv/bin/python scripts/pilot/check_privacy.py           # 另有 --staged、--history
.venv/bin/python -m unittest discover -s tests -t .       # 測試
```

`score.py score` 只要有一列「fail」就回傳 1；`area.py` 需要使用者決定時回傳 3。

## 私有設定檔（都在 `local/`）

| 檔案 | 內容 | 結構 |
|---|---|---|
| `pilot_center.json` | 中心點與半徑 | `schemas/center` |
| `pilot_local.json` | 舊專案資料夾、基準值、行政區、區域圖層代碼（`tile_layers`） | `schemas/local_settings` |
| `private_terms.json` | `{"terms": [...]}`，不得出現在公開檔案的字串 | 至少一項，每項至少 2 字 |
| `media_sources.json` | 可以讀取的媒體與代號 | `schemas/media_sources` |
| `paint_seen.json` | 人工從影像讀到的標線位置（`items` 單一標線，`streets` 整條道路） | `refine.py build` |
| `kerb_seen.json` | 人工從影片讀到的路緣、停放帶寬度與矮灌木位置 | `refine.py build` |
| `arcade_streets.json` | 影片看得到騎樓的路名與依據 | `scene/export.py` |
| `official_heights.csv` | 人工在官方 3D 網頁讀到的樓高：`building_id,height_m,read_on,note` | `schemas/official_heights` |
| `official_heights_i3s.csv` | 由 `scripts/i3s_heights.py` 產生的官方 LOD1 樓高，格式同上 | `schemas/official_heights` |
| `road_answers.json` | 使用者對路段的判定 | `vector/road_class.py` 的 `apply_answers` |

## 設計重點

- **設定檔** `configs/pilot_p1.yaml` 用 YAML 的 JSON 子集加整行註解，因為環境沒有 YAML 套件。
- **續跑：** 輸入、參數、程式的雜湊都沒變，且輸出檔雜湊仍相符，才會跳過。程序被中止後，租約到期即由下一次執行接手，並從檢查點繼續。
- **網路：** 5 秒起加倍到 5 分鐘，累計至少 40 分鐘；03:50 到 04:20 不啟動新的網路工作。下載先寫 `.part`，檔案在伺服器端改變時會重抓，不會接錯。
- **物件 ID：** 序號一經配發不重用。輪廓修正（IoU 0.5 以上）保留 ID，拆併另記 `supersedes`。
- **評分：** 「內部一致」與「對真值誤差」分開列。沒量到的項目一律是 `not_measured`，整列只會是 `incomplete`，不會算通過。
- **範圍：** 沒有真正的道路面時只能加 `--trial`，結果寫到 `area/trial/` 並標低信心。

## 計畫沒有寫明、由程式先採用的定義

| 項目 | 採用的定義 |
|---|---|
| 角點誤差 | 檢核點到最近「真實轉角」（簡化 0.1 m 後轉角大於 20°）的距離，5 m 內找不到算未配對 |
| 路寬誤差 | 沿檢核斷面量道路面寬度，減去檢核值 |
| 電桿誤差 | 8 m 內一對一配對，由近到遠 |
| 未配對的檢核點 | 門檻為 0，不從平均中默默剔除 |
| 新專案優於舊專案（S2） | 每一類的 RMSE 與 P95 都較小，且未配對數不增加 |
| 兩棟之間有道路 | 間隙內有道路中心線，或道路面占間隙一半以上 |
| 對側路緣 | 由外牆垂直向外找第一條道路的遠側；中間隔著別棟就不延伸 |
| 道路端點 | 下一路口與外側 30 m，取先到者 |

## 圖層怎麼做出來（T11、T13、T14、T17）

1. **圖磚：** 只抓 z19。z20 有圖，但只是把 z19 每個像素重複成 2×2（實測），沒有更多細節。請求以整個矩形的 z17 區塊為單位，一次一個連線。
2. **分類：** 電子地圖無文字版提供清楚的邊界，有底色版分辨道路與其他空地；標籤、圖示與浮水印的像素由鄰近類別補上。
3. **分棟：** 建物面沿 `BUILDX` 虛線切開。
4. **向量化（`vector/coverage.py`）：** 不描像素邊。每段邊界只擬合一次，由兩側共用，所以鄰棟之間沒有縫隙或重疊。任何兩條邊界若會交叉，只還原交叉點附近的那一段。
5. **對位（`vector/outlines.py`）：** 電子地圖較新但位置較粗，1/1000 圖位置較準但較舊。先消除兩圖的共同位移，再逐街廓整塊平移，最後逐邊移到 1/1000 圖的線上。對不到線的邊保留原位並標低信心。
6. **樓層：** 1/1000 圖的樓層代號（如 `4R`）是固定點陣字，逐點比對，受損的字不猜。
7. **高度：** 依序採用建照（門牌配對）、OSM、樓層換算（以全市建照的中位數）、相連建物的中位數、預設值。每棟都記錄用了哪一種；**沒有一種是實測**。
8. **道路連通（`vector/roads.py`）：** 電子地圖在巷道中間常留缺口。以 OSM 中心線與「兩個相對的路端」找出缺口，依兩端的真實路寬補上並標為推估；補不了的列在 `extra/road_gaps.json` 等人判定。

| 輸出（`layers/current/`） | 內容 |
|---|---|
| `buildings.geojson`、`road_surface.geojson` | 評分用的正式圖層，每個物件帶來源與信心 |
| `extra/building_table.json` | 每棟高度的取得方式、範圍、輪廓貼合比例 |
| `extra/building_parts.geojson` | 依樓層代號切開的量體（裙樓、塔樓、屋突） |
| `extra/road_segments.json`、`road_gaps.json`、`road_fills.geojson` | 每段路的寬度與信心；補接紀錄；推估的路面 |
| `extra/spot_heights.json` | 地面標高點，以及與地形不符者（橋面、堤防或誤讀） |
| `../drawn_roads_only/` | 完全不用 OSM 補接的版本，供公平檢查連通 |

## 第二輪（`refine.py`）

`layers/current` 永遠不改，所以每一步都能還原。變更前後的值在 `refined/extra/changes.json`。

| 項目 | 做法 | 程式 |
|---|---|---|
| 輪廓方正化 | 只對「夾角小到地圖分不出來」的邊轉正；每個頂點最多移 0.30 m；鄰棟共用頂點，所以不會裂開 | `vector/regularize.py` |
| 樓高 | 每個來源各出一個候選值，取排序最前者，其他只用來佐證或示警：官方網頁人工讀值、空拍、正射影像傾斜、建照、OSM、樓層、官方 I3S 樓高（`register`）。I3S 樓高是層數推算值，與「樓層」同一家族：可以示警，不能互相佐證 | `vector/height_model.py` |
| 正射影像傾斜 | 同一屋頂在不同航次會往不同方向偏，偏移量與樓高成正比，可同時解出樓高與真實平面位置 | `vector/relief.py` |
| 電桿 | 用 1/1000 圖的電桿符號定位，台電資料只提供「有哪些桿」 | `vector/poles.py` |
| 道路分類 | 國土利用調查第 3 類決定是不是道路；其他圖資只決定是哪一種路 | `vector/road_class.py` |
| 斷路判定 | 在 1/1000 圖上找不穿牆的通路，不用 OSM 自證 | `vector/passage.py` |
| 標線 | 尺寸取自 `data/standards`，位置要有照片證據 | `vector/markings.py`、`paint_sites.py`、`paint_lanes.py`、`paint_shapes.py`、`paint_plan.py`、`paint_streets.py`（整條讀取）、`paint_check.py`（一致性檢查） |

輸出 `layers/refined/`：`buildings`、`road_surface`、`poles`、`markings`、`road_links`，以及 `extra/` 的 `changes.json`、`height_review.json`（來源互相矛盾的樓高）、`links_not_joined.json`、`road_widths.json`、`crossings.json`、`summary.json`。

## 第一版場景（MVP，`scene/`）

```sh
.venv/bin/python scripts/pilot/scene/export.py
B=/Applications/Blender.app/Contents/MacOS/Blender
$B -b --factory-startup -P scripts/pilot/scene/blender_mvp.py -- --scene data/local/p1/scenes/mvp --out data/local/p1/renders/mvp --stills
$B -b --factory-startup -P scripts/pilot/scene/blender_mvp.py -- --scene data/local/p1/scenes/mvp --out data/local/p1/renders/mvp --shot orbit   # 另有 avenue、street；可中斷續跑
```

- `drape.py` 把路面、地面、標線沿地形三角網切開，所以貼地且相鄰圖層不會裂開。
- `export.py` 同時檢查關卡 G1（壓到道路）、G2（互相重疊）、G4（懸空），寫進 `scene.json` 的 `checks`。
- 鏡頭路徑是資料（`scene.json` 的 `shots`），同一路徑可換風格重算。重新匯出後要先清掉舊的影格，否則會被當成已完成。
- **量體（`massing.py`、`roofs.py`）：** 裙樓與塔樓、樓梯間取自 1/1000 圖的樓層分區；頂樓加蓋取自正射影像的屋頂顏色，或官方層數比地圖多一層。每個量體的 `why` 記錄依據：`map`、`photo`、`count`（只有層數，沒看到）、`street`（影片）、`assumed`。
- **騎樓：** 只做在 `local/arcade_streets.json` 列出的路（影片看得到騎樓者）；其他路不做，也不代表沒有。
- **植栽與水面（`green.py`）：** 綠地、樹林、分隔島由正射影像的顏色與粗糙度判斷，水面取自 OSM。樹的位置是樹林內撒點，不是逐棵定位。
- **高架（`decks.py`）：** 走向取自 OSM，高程由 1/1000 圖印在橋面上的標高點解出，標高點之間是平滑推估；橋墩位置是推估。另查建物是否插進橋面（`buildings_in_viaduct`）。
- **電線（`wires.py`）：** 同街同側、相距 12 至 55 m 且中間沒有房子的電桿才相連，接法是推論。
- **立面（`facade.py`、`signs.py`）：** 依牆面朝向分成臨路、後側、貼鄰三種，各自配窗、鐵窗、冷氣、雨遮、鐵捲門、店面與招牌。比例由步行影片 47 棟拉正立面目視統計；有拍到的棟取用影片牆色，其餘由同一組顏色抽選。每一扇窗、每一塊招牌的位置都是推估，招牌只寫通用行業名，不用真實店名。
- **號誌（`vector/signals.py`）：** 有號誌的路口取自 OSM，桿位依法規推定，燈號是固定的示意狀態。桿與燈箱由 `scene/furniture.py` 產生。
- **牌面圖形（`scene/sign_figures.py`）：** 把交通部的附圖檔轉成 `data/standards/tw_sign_figures.json`；只有附圖更新時才要重跑：`sign_figures.py AI資料夾 字體.pdf 字寬.pdf`（需要 poppler）。
- **路燈、標誌、行人號誌、公車站牌（`vector/street_things.py`、`scene/furniture.py`、`plates.py`、`blender_furniture.py`）：** 影片讀到的優先，其餘依 OSM 屬性與法規推定；巷弄哪支電桿有燈是假設。路名只在執行時從資料讀入，牌面圖留在私有資料夾。
- **人行道（`vector/pavement.py`）：** 只有讀過路緣的街道有；地磚尺寸、植栽大小是假設。
- **假設值：** 路緣 0.12 m、電桿 10 m、加蓋 2.6 m、樓梯間 2.7 m、女兒牆 1.0 m、騎樓深 3.0 m、橋面厚 1.6 m；窗戶、多數牆色、水塔與樹形都是示意，不是真實外觀。
- **還沒有：** 標誌、行人號誌、逐棟核對的窗戶與店面。正式範圍外的建物只是背景。

## 瀏覽器瀏覽（`viewer/`）
把匯出的場景轉成可在本機瀏覽器走動、飛行的版本。輸出含真實店名與位置，只放在 `data/local/`，不得提交。

```
.venv/bin/python scripts/pilot/viewer/build.py --scene data/local/p1/scenes/v8 --out data/local/p1/viewer
open scripts/open_viewer.command
```
- 場景重新匯出後要重跑 `build.py`；只改網頁時加 `--page-only`。
- 材質是 Blender 材質的簡化版，光影與影片不同；形狀、位置、招牌相同。
- 走路時建物主體會擋人，柱子、桿件、植栽不會；高架橋面只能飛行觀看。

## 借用舊模型的立面（`scene/q_extract.py`、`scene/q_fronts.py`）
`q_extract.py` 執行一次舊模型的繪製程式，記下所有立面零件；`export.py` 再逐面牆搬到位置、方向相符的牆上。精度低，只補示意立面。沒有舊模型時自動略過。

### 瀏覽頁的整棟借用（`scene/q_whole.py`）
`export.py --whole --out data/local/p1/scenes/v9` 會標出讓給舊模型的建物，`viewer/build.py --scene data/local/p1/scenes/v9` 再把舊模型的繪製程式複製到私有資料夾，由瀏覽頁直接執行。沒有舊模型時照舊使用我們自己的建物。`--whole` 的場景不能拿去算影片，因為讓出的建物不在裡面。
