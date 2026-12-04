# rooU（rooUpscaler）

基於 **Rust + GPUI** 開發的獨立高音質升頻與串流音訊橋接程式，可接收 **AirPlay / DLNA** 或本機音訊來源，透過即時多相濾波器與 DSD 調變器處理後，輸出至 **本機 WASAPI 音效卡（獨占／共用）** 或串流至 **區網 DLNA 音響設備**。

## 專案架構

- `crates/roo-dsp` — 高精度多相 FIR / Hermite 升頻濾波器、線性／最小相位轉換、5 階／7 階 DSD 調變器、Dither、PEQ、捲積與即時串流管線（`RealtimeDspPipeline`）。
- `crates/roo-decoder` — 本機音檔串流解碼（支援 `WAV`、`AIFF`、`FLAC`、`DSF`、ISO-BMFF CMAF）。
- `crates/roo-output` — Windows WASAPI 獨占（Exclusive）與共用（Shared）輸出控制器及裝置探測。
- `crates/roo-upscaler` — 原生 GPUI 桌面介面、統一音訊引擎（`AudioEngine`）、HTTP WAV/DSF 串流伺服器、DLNA `MediaRenderer` 接收端／控制端，以及 AirPlay 1 (`RAOP`) mDNS／RTSP／RTP 接收端。

## 目前開發進度

- **Step 1（已完成）**：
  - 本機音檔串流解碼播放（`WAV` / `FLAC` / `DSF` / `AIFF`）。
  - 整合 `roo-dsp` 升頻與調變選項：`原音直出 (1x)`、`PCM 2x (88.2 / 96 kHz)`、`PCM 4x (176.4 / 192 kHz)`、`DSD64 (DoP)`、`DSD64 / DSD128 / DSD256 (Native DSD)`、Headroom 與 5/7 階 DSD 調變器切換。
  - 支援 Windows `WASAPI 獨占` 與 `WASAPI 共用` 模式切換及裝置格式探測。
  - 潔淨白底 GPUI 桌面介面、向量圖示播放控制列與軟體圖示。
- **Step 2（已完成）**：
  - 內建 `axum` HTTP 即時串流伺服器（支援 `HEAD` / `GET`、`256 KB` 首部重播快取與背壓控制），可輸出 `audio/wav`（PCM / DoP）與 `audio/x-dsf`（Native DSD）位元流。
  - 區網 SSDP `MediaRenderer` 探索與 UPnP `AVTransport` / `RenderingControl` 控制（播放、暫停、停止、音量與 DSD 能力偵測）。
- **Step 3（已完成）**：
  - 純 Rust 區網 `MediaRenderer:1` DLNA 接收端（多網卡 SSDP 廣播／回應、`AVTransport:1` / `RenderingControl:1` / `ConnectionManager:1` SOAP 處理）。
  - 漸進式 HTTP 音訊串流讀取器與自動升頻橋接，支援從手機／電腦 DLNA 控制器接收音訊並升頻輸出至 `WASAPI` 或另一台 `DLNA` 音響設備。
- **Step 4（已完成）**：
  - 從零實作純 Rust AirPlay 1 (`RAOP`) 接收端：包含 `_raop._tcp.local.` mDNS 廣播回應（含離線 Goodbye 封包）、RTSP 工作階段交握（`OPTIONS` / `ANNOUNCE` / `SETUP` / `RECORD` / `SET_PARAMETER` / `GET_PARAMETER` / `FLUSH` / `TEARDOWN`）、NTP 校時回應、AES-128-CBC 解密、`ALAC` 與 16-bit `LPCM` 解碼、`DMAP` 曲目資訊解析，以及序列亂序重組 Jitter Buffer。
  - 整合即時 `set_clock_drift_ppm` 閉迴路時鐘漂移補償（ASRC），可將接收的 AirPlay 串流即時升頻輸出至 `WASAPI` 獨占／共用或區網 `DLNA` 音響設備。
  - 支援執行期動態載入 `raop_airport.key`（可置於執行檔同目錄、`%LOCALAPPDATA%\rooU\raop_airport.key` 或設定環境變數 `ROOU_RAOP_KEY_PEM`）；偵測到金鑰時自動廣播 `et=0,1`，未置放時以 `et=0` 待命（不含任何私有金鑰於版本庫中）。
- **外部音訊擷取與背景工作列整合（已完成）**：
  - 輸入來源新增「外部音訊擷取」，可擷取 Windows 虛擬音效卡（如 `VB-Audio Virtual Cable`）或系統 `WASAPI Loopback` 音訊，並透過即時時鐘漂移補償（ASRC）升頻輸出至 `WASAPI` 或 `DLNA` 音響。
  - 新增「關閉至工作列」開關與 Windows 系統匣整合，開啟後點擊關閉視窗會最小化至工作列通知區持續背景運作，可點擊圖示或右鍵選單顯示視窗／結束程式。
  - 自動將輸出模式、裝置選擇、DSP 升頻格式／濾波器／Headroom／調變器、音量與接收／工作列選項保存於 `%LOCALAPPDATA%\rooU\settings.json`，下次啟動自動還原。

## 建置與測試

```powershell
cargo test -p roo-upscaler -p roo-output -p roo-decoder
cargo run -p roo-upscaler
```
