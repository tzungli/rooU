# rooU（rooUpscaler）

基於 **Rust + GPUI** 開發的獨立高音質升頻與串流音訊橋接程式，可接收 **AirPlay / DLNA** 或本機音訊來源，透過即時多相濾波器與 DSD 調變器處理後，輸出至 **本機 WASAPI 音效卡（獨占／共用）** 或串流至 **區網 DLNA 音響設備**。

## 專案架構

- `crates/roo-dsp` — 高精度多相 FIR / Hermite 升頻濾波器、線性／最小相位轉換、5 階／7 階 DSD 調變器、Dither、PEQ、捲積與即時串流管線（`RealtimeDspPipeline`）。
- `crates/roo-decoder` — 本機音檔串流解碼（支援 `WAV`、`AIFF`、`FLAC`、`DSF`、ISO-BMFF CMAF）。
- `crates/roo-output` — Windows WASAPI 獨占（Exclusive）與共用（Shared）輸出控制器及裝置探測。
- `crates/roo-upscaler` — 原生 GPUI 桌面介面、統一音訊引擎（`AudioEngine`）、HTTP WAV/DSF 串流伺服器，以及區網 SSDP/UPnP DLNA 控制端。

## 目前開發進度

- **Step 1（已完成）**：
  - 本機音檔串流解碼播放（`WAV` / `FLAC` / `DSF` / `AIFF`）。
  - 整合 `roo-dsp` 升頻與調變選項：`原音直出 (1x)`、`PCM 2x (88.2 / 96 kHz)`、`PCM 4x (176.4 / 192 kHz)`、`DSD64 (DoP)`、`DSD64 / DSD128 / DSD256 (Native DSD)`、Headroom 與 5/7 階 DSD 調變器切換。
  - 支援 Windows `WASAPI 獨占` 與 `WASAPI 共用` 模式切換及裝置格式探測。
  - 潔淨白底 GPUI 桌面介面、向量圖示播放控制列與軟體圖示。
- **Step 2（已完成）**：
  - 內建 `axum` HTTP 即時串流伺服器（支援 `HEAD` / `GET`、`256 KB` 首部重播快取與背壓控制），可輸出 `audio/wav`（PCM / DoP）與 `audio/x-dsf`（Native DSD）位元流。
  - 區網 SSDP `MediaRenderer` 探索與 UPnP `AVTransport` / `RenderingControl` 控制（播放、暫停、停止、音量與 DSD 能力偵測）。
- **Step 3（規劃中）**：DLNA MediaRenderer 接收端（接收手機／電腦推播音訊進行升頻輸出）。
- **Step 4（規劃中）**：AirPlay 接收端（mDNS + RTSP/RTP + ALAC 即時接收與時鐘漂移補償）。

## 建置與測試

```powershell
cargo test -p roo-upscaler -p roo-output -p roo-decoder
cargo run -p roo-upscaler
```
