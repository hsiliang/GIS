# GIS

地理信息系統（GIS）開發專案。

## 同步原則

- 程式碼、文件、小型資料、網頁尺寸的衍生圖片會同步到 GitHub。
- 超大型影片與街拍原圖只保留在本地，已由 `.gitignore` 排除。
- 金鑰、token、`.env` 等敏感資訊不得提交。

## 專案目的

把真實世界（台灣優先，尤其台北市、新北市）轉成 3D 模型，搭配影像渲染，做出可模擬四季、日月星辰、淹水等情境的虛擬沙盤，並可用於遊戲場景、影片製作與風格轉換。

## 文件

- [`docs/01-charter-and-pipeline.md`](docs/01-charter-and-pipeline.md)：章程、流程、目錄架構
- [`docs/02-data-sources.md`](docs/02-data-sources.md)：資料來源、NLSC 圖層、交叉驗證規則
- [`docs/03-toolchain.md`](docs/03-toolchain.md)：工具鏈、MCP、Mac 限制、工具評估
- [`docs/04-building-workflow.md`](docs/04-building-workflow.md)：單棟建築 L0–L3 流程、品質關卡、風格轉換預留
- [`docs/05-pilot-plan.md`](docs/05-pilot-plan.md)：試點區重建計畫（比較方法、需求對照、資料與貼圖流程、任務清單）
- [`docs/06-road-standards.md`](docs/06-road-standards.md)：道路標線、標誌、號誌、斷面的標準參數與依據
- [`docs/07-video-route.md`](docs/07-video-route.md)：用自有影片重建與檢核的路線、實測結果
- [`scripts/pilot/README.md`](scripts/pilot/README.md)：試點程式的用法（工作區、下載、評分、範圍、隱私檢查）

NLSC 圖層清單：`data/catalog/nlsc_wmts_layers.csv`（由 `scripts/nlsc_wmts_catalog.py` 產生）。

## 授權

| 範圍 | 授權 |
|---|---|
| 程式碼（`scripts/` 及其他程式檔） | [MIT](LICENSE) |
| 文件（`README.md`、`docs/`） | [CC BY 4.0](LICENSE-DOCS.txt)，請標示作者 hsiliang |
| 第三方資料（OSM、政府開放資料、圖磚等） | **不在上述授權內**，各依其原授權，見 [`ATTRIBUTION.md`](ATTRIBUTION.md) |
