# 工具鏈

> 以下版本與相容性多來自 2026 年的二手搜尋結果，安裝前請對照官方文件。

## 1. 建議組合（M4 MacBook Pro）

| 層級 | 主要工具 | 理由 | 備註 |
|---|---|---|---|
| GIS 處理 | QGIS、GDAL、Python（rasterio、geopandas、pyproj） | 座標轉換、DEM 裁切、圖層疊合 | 全部有 macOS 版 |
| 3D 建模／渲染 | Blender + BlenderGIS（或 Blosm） | BlenderGIS 可匯入 DEM/DSM、疊正射影像、取 OSM 建物並擠出 | 渲染用 Cycles + Metal |
| 即時／遊戲（選配） | Unreal Engine 5 + Cesium for Unreal | 大範圍串流與互動 | 見 §3 的限制 |
| 淹水模擬 | QGIS（DEM 減水位，或 GRASS `r.lake`）+ Blender 水面動畫 | 先在 QGIS 算淹水範圍，再到 Blender 做視覺化 | QGIS 另有 Flood Simulation Studio 外掛（待驗證） |
| 日月星辰、四季 | Blender Sun Position 與天空節點；Unreal 有對應 Sun Position 外掛（待驗證） | 以經緯度與時間算天體位置 | 四季靠材質與植被變體切換 |
| 風格轉換 | ComfyUI + Wan 2.1/2.2 VACE 等影片轉影片流程 | 保留結構與動作做動漫化 | Mac 有風險，見 §3 |
| 影片輸出 | ffmpeg | H.264/H.265 轉檔 | |

## 2. 協作工具（Claude Code 這邊）

| 類型 | 候選 | 狀態 |
|---|---|---|
| Blender MCP | `ahujasid/mcp-for-blender`（社群外掛，用 socket 連 Blender）；`prateekmulye/blender-gpu-mcp`（Rust，Cycles Metal GPU，需 Blender 5.3） | 搜尋結果提到，**尚未安裝或測試** |
| 高斯潑濺（Gaussian Splatting） | LuluSplat（Apple Silicon 上用 Metal 訓練，附 MCP）；RadianceKit | 搜尋結果提到，**尚未測試** |
| GIS MCP（QGIS／GDAL） | 未調查 | 待研究 |
| Claude Code skills | 可自建：`nlsc-fetch`（抓圖層）、`verify-sources`（交叉驗證）、`scene-export` | 待設計 |
| 瀏覽器自動化 | claude-in-chrome：開 NLSC 多維度平臺、讀申請流程 | 已可用 |

## 3. Mac M4 的已知限制

- **Unreal on Mac：** Epic 官方頁面列出，M2 以上的 Nanite 與 Virtual Shadow Maps 為 beta，硬體光追為實驗性；建議 M3、32 GB 以上。實際專案要在本機測試。
- **Cesium for Unreal on Mac：** 2025 年 UE 5.6 曾出現 Mac 安裝錯誤，之後修復。Opus 審閱的搜尋指出：2026 年 8 月起 Cesium 移除 UE 5.5 支援，需 5.6 以上，2.28.0 加入 UE 5.8；macOS 現況**待查**。
- **Blender：** Cycles 支援 Metal，M4 可用。Blender 5.3 於 2026-11-10 發行，可匯入高斯潑濺，最低 macOS 13（Opus 審閱讀官方開發文件）。
- **Wan 影片模型在 Mac：** 14B 模型記憶體需求大；有人回報 M1 Max 64 GB 跑 33 幀（832×480）要 1 小時 22 分；ComfyUI 有未解決的 Apple Silicon MPS 輸出損壞回報。**風格轉換較適合租雲端 GPU，或先用短片段低解析度試。**

## 4. 為何不用 Google 3D Tiles 當建模來源

見 `02-data-sources.md` §3。條款禁止萃取與離線使用。

## 5. 待辦（工具）

1. 安裝 Blender、QGIS、BlenderGIS，用試點區跑通「DEM + 正射影像 + OSM 建物」。
2. 安裝並測試 Blender MCP，確認 Claude Code 能驅動場景建立與渲染。
3. 建立 NLSC 抓圖腳本（含座標轉換與來源紀錄）。
4. 評估 GIS 類 MCP 與可自建的 skills。
5. 用短片測試風格轉換，決定本機或雲端。

## 6. 工具評估（2026-12-27 補充）

> 來源多為二手搜尋結果與官方 GitHub 頁面，標「待驗證」者尚未實測。使用者要求只看近一年內的資料。

### BlenderGIS 與 Blosm（OSM／DEM 匯入）

| 項目 | BlenderGIS | Blosm |
|---|---|---|
| 費用 | 免費開源 | 基礎版免費（只有無貼圖的建物量體），進階（Premium）版付費，含貼圖與 UV |
| 功能 | 匯入 DEM/DSM、疊正射影像、取 OSM 建物並擠出、可讓建物吃地形高度 | 建物、地形、影像疊圖；基礎版可把建物放在地形上 |
| Blender 5.x 相容 | GitHub #1004：Blender 5.0 的快取資料夾設定壞掉，Opus 審閱以 API 查到仍為 open，最後推送 2025-12-20 | Premium 文件寫需要 Blender 4.5 以上；GitHub #707（Blender 5.1 匯入失敗）已於 2026-03-25 關閉，但不代表 Blender 5.3 可用，**待實測** |
| 對本專案的用途 | 步驟「取輪廓、取地形、對位」很適合，**不取代**我們的 L0–L3 流程 | 同左；貼圖與 UV 是付費功能，而我們的貼圖打算自製 |
| 注意 | 搜尋結果中的 blendergis.com 不是官方站，其「已驗證」說法沒有公開測試表；請從 GitHub 官方倉庫取得 | 搜尋結果有盜版／破解站，**不要下載**，有惡意軟體風險 |

建議：兩個都先在試點區免費版試跑，比較對台灣資料的輪廓與高度結果，再決定是否買 Blosm Premium。

### city-sandbox（`KyrieAI-Lab/city-sandbox`）

- **不是只給 OpenAI 的。** 它是一個 Skill（含 `SKILL.md`），README 說支援 Codex、Claude Code、Cursor 等 Agent。
- 基本資料（2026-12-27 查詢）：MIT 授權，建立於 2026-12-04，47 顆星，8 次提交，有 `main` 與 `astra` 兩個分支。它的 README 中 astra 版連到另一個帳號 `Kyrie11123` 的倉庫，我沒有確認兩者是否同一人。
- **做什麼：** 從 OSM、Blender 到 Three.js，產生可離線瀏覽的 3D 城市沙盤網頁。範例是廣州，用中文寫成。
- **和我們的差異：**
  1. 目標是網頁互動沙盤，我們是 Cycles 寫實渲染與影片。
  2. 地標貼圖用 AI 生成（即夢 Seedream），不是真實立面，與你要的「寫實並對照圖資」不一致。
  3. 它要求一口氣做完整座城市、不要先試點，與我們的分關卡流程相反。
- **可借鏡：** `scripts/osm-to-local-meters.py`（OSM 轉局部公尺座標，並統計高度來自實測、層數推算或預設估算的比例）、來源登記表模板（17 欄）、固定控制點檢查座標、OSM 重疊輪廓去重、Blender MCP 的「建立 1 公尺參照物並回讀」連線自檢。
- **安全檢查：** 我讀了 `SKILL.md`、兩份文件、來源表與 `osm-to-local-meters.py` 前 90 行，並用 grep 檢查兩支腳本，沒有發現網路請求或子行程呼叫；`build-offline-html.cjs` 未逐行審閱。
- **建議：** 不安裝這個 Skill。把上述做法抄進我們自己的腳本與 `data/catalog/` 模板。

### 其他近期工具（2026 年 11 月前後，皆來自市集頁面，待驗證）

| 工具 | 說明 | 評語 |
|---|---|---|
| Real City Generator | 由 OSM 產生街道、建物、公園、水域、地形，用 Geometry Nodes；標示 Blender 4.2–5.2 | 付費；產出為程序化，細節與台灣建築相符度未知 |
| CityGen | 以種子數字產生虛構城市 | 不是真實地點，不適用 |
| Geopogo | OSM 匯入加程序化建物（含窗與門） | 付費或訂閱制度未確認 |
| CityBuilder3D | 程序化城市工具組，標示 Blender 5.3 | 偏虛構城市 |
| Hunyuan3D 2.1（Mac 移植）、TRELLIS.2 | 單張圖轉 3D | M4 Pro 24 GB 約 344 秒出網格；沒有人測過建築立面；Hunyuan 授權有地區限制（歐盟、英國、南韓）。可考慮用於招牌、小物件，不用於整棟建築 |
| Qgis2threejs | QGIS 場景匯出 glTF 給 Blender | 匯出的網格通常不是水密的，需要 Blender 清理 |

結論：市面上的城市產生器多為程序化或 OSM 方塊，**沒有一個能直接做出你要的寫實細節**。核心仍是我們自己的 L0–L3 流程，外部工具只負責匯入與對位。

## 7. 本機環境（2026-12-27 安裝並驗證）

- 硬體：Apple M5、24 GB（不是先前假設的 M4）。
- Blender 5.3.1（Homebrew cask）：Cycles 可用 Metal，偵測到 Apple M5 GPU（10 核）。
- QGIS 4.4.1（Homebrew cask）、GDAL 3.13.4、ffmpeg 9.1（Homebrew）。
- Python 3.15.3 虛擬環境 `.venv/`（不進 repo）：shapely、pyproj、rasterio、geopandas、numpy、pillow、opencv-python-headless；版本見 `requirements.txt`。
- 重建環境：`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`。
- 未安裝：COLMAP 稠密重建需要 CUDA，本機不能用。
