# 資料來源與驗證

> 「已實測」是 2026-12-27 實際對伺服器發出請求的結果。「待驗證」是搜尋結果中的說法，未對官方頁面確認。

## 1. 國土測繪圖資服務雲（NLSC）

### 已實測

- WMTS 能力文件：`https://wmts.nlsc.gov.tw/wmts?service=WMTS&request=GetCapabilities`，回傳 **225 個圖層**。
- 圖磚網址格式：`https://wmts.nlsc.gov.tw/wmts/{圖層ID}/default/GoogleMapsCompatible/{z}/{y}/{x}`。
- 對台北 101 附近 z=17 的圖磚發請求，結果如下：

| 圖層 | HTTP | 說明 |
|---|---|---|
| `EMAP5_OPENDATA` | 200，7 KB | 有內容 |
| `PHOTO2`、`PHOTO2024` | 200，30–32 KB | 有內容 |
| `BUILDX` | 200，3.5 KB | 有內容（未目視確認） |
| `TOPO05KPHOTO_065`、`MOI_HILLSHADE` | 200，854 B | 檔案很小，疑似空白圖磚（未目視確認） |

完整清單在 `data/catalog/nlsc_wmts_layers.csv`，由 `scripts/nlsc_wmts_catalog.py` 產生，可隨時重跑。

### 對本專案有用的圖層

這些都是 **2D 圖磚，不含高度**，高度要另從 DEM 與 3D 建物取得。

| 用途 | 圖層 ID | 備註 |
|---|---|---|
| 底圖（開放資料版） | `EMAP5_OPENDATA`、`EMAP6_OPENDATA` | 最大比例尺 1/18000，名稱標明 OpenData |
| 目前正射影像 | `PHOTO2`（通用）、`PHOTO2015`–`PHOTO2025`（103–114 年） | 地形貼圖來源，也能做年代比對 |
| 歷史影像與地形圖 | `TOPO05KPHOTO_065`–`_115`（1/5000 像片基本圖，民國 65–115 年）、`TOPO10KPHOTO`、`PHOTO1`（92–94 年） | 歷史場景（例如 20 年前）的主力 |
| 分棟建物框 | `BUILDX` | 建物輪廓參考，可與 OSM 比對 |
| 地形視覺化 | `MOI_HILLSHADE`、`MOI_CONTOUR`、`MOI_CONTOUR_2`、`MOI_SLOPEP_*`、`MOI_ASPECT`、`MOI_SHADERMAP` | 檢查 DEM 用，不是 DEM 本身 |
| 光達地形變遷 | `DDEM05`、`DDEM052` | 兩期光達差異，可看地形變化 |
| 土地利用（含歷史） | `LUIMAP82`、`LUIMAP95`、`LUIMAP98`–`LUIMAP115` | 植被、水體、建地分類，可推估歷年場景 |
| 災害背景 | `SoilLiquefaction`、`SoilLiquefaction2`、`GeoSensitive`、`SHELTERS` | 液化潛勢、地質敏感區、避難收容所 |
| 道路與設施 | `ROAD`、`SCHOOL`、`AED`、`fireplug`、`ConvenienceStore` | 補充資訊 |
| 行政界、地籍 | `CITY`、`TOWN`、`Village`、`LANDSECT` | 範圍切割用 |

### 待驗證的取得方式

- **20 m DTM/DSM：** 在政府資料開放平臺 data.gov.tw 有多筆資料集，授權為「政府資料開放授權條款-第 1 版」，免費；提供機關列的是地政司。
- **5 m 以下 DTM 與空載光達點雲：** 搜尋結果指出列為一般公務機密，僅限機關申請。1 m DTM 是否可下載未確認。
- **光達產製的正射影像數值檔：** 測繪中心每年公告，提供各界申請（例如 112 年度共 871 幅）。
- **三維建物模型（LOD1/LOD2）：** 在「多維度國家空間資訊服務平臺」（`https://3dmaps.nlsc.gov.tw/FrontMap/`）可篩選臺北市與新北市。較早公告說可用自然人憑證線上申請下載，但 2026 年的報導指出新一批 1/1000 地形圖與三維實景網格模型採付費申購。**需到平臺確認現行辦法。**
- **離線圖磚：** 全臺 6–15 層 MBTiles 可在下載專區取得，解析度太低，不適合建模。
- 學術單位可免費申請 WMS/WMTS/WFS 等進階介接（研究教學用途）。

## 2. 其他來源

| 來源 | 內容 | 授權／限制 | 狀態 |
|---|---|---|---|
| OpenStreetMap | 建物輪廓、層數、道路、水系 | ODbL，需標示 | 全球可用，台灣覆蓋度待評估 |
| Overture Maps | 建物、道路（含高度屬性） | 依資料集而異 | 待驗證 |
| 臺北市資料大平臺 | 「臺北市自動化 3D 近似建物模型」 | 有開發者轉成 GeoJSON（`sheethub/tpe3d`）；官方授權條款需到資料集頁面確認 | 待驗證 |
| 中研院臺灣百年歷史地圖 | 舊地圖圖磚、臺北歷史地圖 WMTS（`https://gis.sinica.edu.tw/taipei`） | 創用 CC 姓名標示-非商業性 | 歷史場景候選 |
| 農航所（航遙測圖資供應平台 ATIS） | 歷史航照 | 條款未確認，且機關名稱可能已改制 | 待驗證 |
| 自行拍攝（街拍、空拍） | 立面貼圖、photogrammetry、驗證照片 | 自有 | 原圖僅本地 |

## 3. Google Maps 3D 的定位：只作驗收參照

- 多個來源（Google 的 Map Tiles API 政策頁、Google 官方部落格、Cesium 社群）都指出：**禁止預先擷取、快取、離線使用或萃取 Photorealistic 3D Tiles**。
- 因此：不要把它轉成網格、不要當材質或高度來源。
- 驗收時用即時線上檢視做目視比對（例如建物位置、高度比例、街道配置），並記錄比對結果與截圖用途。截圖是否也受限，**待向 Google 條款確認**。
- 官方條款：Map Tiles API Policies（`https://developers.google.com/maps/documentation/tile/policies`）。

## 4. 交叉驗證規則

不同來源衝突時，依序處理：

1. **記錄衝突**：哪個欄位、哪兩個來源、差多少。
2. **看資料日期**：新舊差異（例如新建或拆除的建物）可能就是原因。
3. **看精度等級**：實測 > 官方測繪成果 > 官方開放資料 > OSM 社群資料 > 推估。
4. **三方比對**：至少用第三個獨立來源（例如正射影像目視、自拍照片、Google 3D 即時檢視）判定。
5. **留紀錄**：判定結果與理由寫進 `data/catalog/`，之後可追溯。

建築高度的檢核做法：把 OSM `height`/`building:levels`、官方 3D 建物、街景或自拍照估高三者並列，差超過門檻（例如 20%，待定）就人工複查。

## 5. 座標系

- 台灣官方資料多用 TWD97（EPSG:3826，TM2 度分帶）或 TWD97 經緯度（EPSG:3824）。
- 圖磚用 Web Mercator（EPSG:3857）。
- 場景內統一一個區域本地座標，並保留與 EPSG:3826 的轉換參數。**同一場景內不要混用座標系。**
