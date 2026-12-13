# rooU (rooUpscaler) 專案規範

## GitHub 說明文件與描述語言規範（Traditional Chinese Required）

所有發布或更新至 GitHub 的面向使用者與專案說明內容，**必須一律使用繁體中文（台灣用語）撰寫**，不可使用英文或簡體中文作為主要說明語言：

- **適用範圍**：包含 `README.md`、GitHub Repository 簡介（About description）、GitHub Releases 的更新說明（Release Notes / `--notes` / `--notes-file`）、PR / Commit 描述、版本公告與功能使用說明。
- **例外保留**：程式碼識別字、指令、檔案路徑、crate 名稱、版本號與技術專有名詞（如 `WASAPI`、`DoP`、`DSD64`、`GPUI`、`SSDP`、`UPnP`）可保留原文，其餘標題、架構介紹、功能列表與操作說明皆須使用繁體中文。

## 介面設計一致與簡潔規範（Consistent UI Style & No Button/Feature Explanations）

1. **維持一致的設計風格**：所有畫面元件必須延續既定的白底簡潔風格——淺灰白畫布（`#f8fafc`）、純白卡片（`#ffffff`）、細灰邊框（`#e2e8f0`）、深石板文字（`#0f172a`）與天空藍強調色（`#0284c7` / `#e0f2fe`），並統一使用相同的圓角按鈕與向量圖示規範。
2. **對於按鈕功能不要多做描述**：開發 GPUI 介面時保持版面極簡，除非使用者明確要求，否則**不要**在按鈕內外、標題、設定區塊、空狀態或選項下方擅自新增多餘的功能說明、導讀提示或括號補充說明文字。

## 版本遞增規範（Version Increment Policy）

- **未經使用者明確要求，一律不得主動推進或變更版本號**：日常修正、功能實作、建置或推送提交時，皆保持現行版本（如 `0.1`／`0.1.0`），僅於使用者明確指示「推進版本」或要求發新版本時，才改寫版本號與建立新標籤。
- 目前基準版本為 `0.1`（`crates/roo-upscaler/Cargo.toml` 為 `0.1.0`），往後經使用者要求推進／發版時以 **+0.1** 遞增（例如 `0.1` -> `0.2` -> `0.3` 對應 `Cargo.toml` 的 `0.2.0`、`0.3.0`）。
- 介面標題 `rooUpscaler` 後方需持續顯示由 `CARGO_PKG_VERSION` 格式化之版本號（如 `v0.1`）。

## 互動模式規範（Discussion-Only Prefix `???`）

- 當使用者輸入的 prompt 最前面帶有 **`???`** 時，代表 **「僅討論分析，絕對不修改任何程式碼或檔案」**：
  - 僅可進行唯讀檢視（讀取程式碼、檢索、分析、回答設計或除錯方案）。
  - 嚴禁執行寫檔、改檔、執行會修改專案狀態的指令或提交，直到使用者後續明確指示動手修改為止。

## 建置與編譯規範（Build Executable Only On Request）

- **僅在使用者明確要求編譯或發佈執行檔時，才執行 `cargo build --release` 編譯執行檔**。日常修改、錯誤修正或功能實作完成後，僅執行 `cargo test`／`cargo check` 驗證即可，切勿主動編譯 Release 執行檔。
