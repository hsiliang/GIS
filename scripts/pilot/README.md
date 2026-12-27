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
