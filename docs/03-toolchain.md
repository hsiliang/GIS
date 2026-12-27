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
- **Cesium for Unreal on Mac：** UE 5.5、5.6 有支援，但 2025 年 UE 5.6 曾出現 Mac 安裝錯誤，之後修復。官方相容表**待查**。
- **Blender：** Cycles 支援 Metal，M4 可用。搜尋結果提到 Blender 5.3 新增高斯潑濺匯入，但發行日期兩個來源互相矛盾，**請以官方發行說明為準**。
- **Wan 影片模型在 Mac：** 14B 模型記憶體需求大；有人回報 M1 Max 64 GB 跑 33 幀（832×480）要 1 小時 22 分；ComfyUI 有未解決的 Apple Silicon MPS 輸出損壞回報。**風格轉換較適合租雲端 GPU，或先用短片段低解析度試。**

## 4. 為何不用 Google 3D Tiles 當建模來源

見 `02-data-sources.md` §3。條款禁止萃取與離線使用。

## 5. 待辦（工具）

1. 安裝 Blender、QGIS、BlenderGIS，用試點區跑通「DEM + 正射影像 + OSM 建物」。
2. 安裝並測試 Blender MCP，確認 Claude Code 能驅動場景建立與渲染。
3. 建立 NLSC 抓圖腳本（含座標轉換與來源紀錄）。
4. 評估 GIS 類 MCP 與可自建的 skills。
5. 用短片測試風格轉換，決定本機或雲端。
