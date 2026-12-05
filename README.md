# rooU（rooUpscaler）

基於 **Rust + GPUI** 開發的獨立高音質升頻與串流音訊橋接程式，可接收 **AirPlay / DLNA**、**外部音訊擷取** 或 **本機音檔資料夾** 來源，透過即時多相濾波器與 DSD 調變器處理後，輸出至 **本機 WASAPI 音效卡（獨占／共用）** 或串流至 **區網 DLNA 音響設備**。

## 專案架構

- `crates/roo-dsp` — 高精度多相 FIR / Hermite 升頻濾波器（含立體聲複數打包即時多相 FFT Overlap-Save 與多核並行 `poly-ext3`／`sinc-M`／`sinc-L`）、線性／最小相位轉換、5 階／7 階／`ASDM5EC`／`ASDM5EC-super 512+fs`／`ASDM7EC`／`ASDM7EC-super 512+fs` DSD 調變器（常駐並行執行緒與 `AVX2+FMA` 最佳化）、4 種量化抖動（`Gauss`、`TPDF`、`HP-TPDF`、`Noise-Shaped`）與關閉模式、PEQ、捲積、輕量即時「AI壓縮修復」（內嵌 `FlashSR` ONNX 模型，支援 Windows DirectML GPU 加速與 CPU 自動備援、`TensorRef` 零配置推論）以及即時串流管線（`RealtimeDspPipeline`），支援 DSD 零配置緩衝與執行緒高優先權排程。
- `crates/roo-decoder` — 本機與串流音檔解碼（支援 `WAV`、`AIFF`、`FLAC`、`DSF`、ISO-BMFF CMAF 及常見音訊格式）。
- `crates/roo-output` — Windows WASAPI 獨占（Exclusive）與共用（Shared）輸出控制器、裝置探測與虛擬音效卡／系統音訊擷取。
- `crates/roo-upscaler` — 原生 GPUI 桌面介面、統一音訊引擎（`AudioEngine`）、HTTP WAV/DSF/封面串流伺服器、DLNA `MediaRenderer` 接收端／控制端，以及 AirPlay 1 (`RAOP`) mDNS／RTSP／RTP 接收端。

## 主要功能

- **多來源輸入與播放佇列**：
  - **開啟音檔資料夾**：自動掃描所選資料夾第一層支援音檔加入播放佇列，支援緊鄰於「開啟音檔資料夾」左側的播放控制列（上一首、播放、暫停、停止、下一首）與播放佇列清單，自然播畢自動接續下一首；上方訊號路徑狀態文字採用精簡排版避免長檔名截斷。
  - **`.dsf` 原生直通（無 DSP）**：播放本機 `.dsf` 檔時完全略過 PCM 解調與升頻運算，直接以 Native DSF（DLNA）或位元精準 DoP（WASAPI 獨占）輸出。
  - **外部音訊擷取**：可擷取 Windows 麥克風／虛擬音源線（如 `VB-Audio Virtual Cable`），已自動過濾輸出裝置 Loopback 項目，並整合閉迴路時鐘漂移補償（ASRC）。
- **高精度即時 DSP 升頻與調變**：
  - **升頻／調變目標格式**：`原音直出 (1x)`、`PCM 2x (88.2 / 96 kHz)`、`PCM 4x (176.4 / 192 kHz)`、`DSD64 (DoP)`、`DSD64`、`DSD128`、`DSD256`、`DSD512`。
  - **DSD 調變器與升頻濾波器**：支援 `5階`、`7階`、`ASDM5EC`、`ASDM5EC-super 512+fs`、`ASDM7EC`、`ASDM7EC-super 512+fs`，以及 `precise-linear`、`precise-min`、`smooth-linear`、`smooth-min`、`poly-sinc-gauss-long`、`poly-sinc-ext2`、`poly-sinc-ext3`、`sinc-M`（百萬階等級）、`sinc-L`（兩百萬階等級）即時多相 FFT 濾波器與 Headroom（`0.0 / -1.5 / -3.0 / -6.0 dB`）。
  - **量化抖動**：內建 `Gauss`、`TPDF`、`HP-TPDF`、`Noise-Shaped` 與 `關閉` 模式，同步套用於 24-bit PCM 輸出與 DSD 調變。
  - **AI壓縮修復（輕量即時高頻重建）**：內嵌 `FlashSR` ONNX 模型，優先使用 Windows DirectML GPU 加速（自動保留 CPU 備援），採用單一 Mid 聲道推論與 25% 重疊 Tukey COLA 分頻域混合（10.5 kHz 以下 100% 保留原始立體聲，10.5 kHz 以上自適應補全壓縮流失的高頻細節）；`> 48 kHz` 高解析音檔與 `.dsf` 原生直通自動略過，可隨時於介面開啟／關閉，且每次程式啟動時固定為關閉狀態。
- **DLNA 串流與控制端**：
  - 內建 `axum` HTTP 串流伺服器，支援 WAV 24-bit（6-byte 幀對齊）與 Native DSF（8192-byte 區塊對齊）、嚴格 HTTP `Range` 防護、封面圖 `/cover/{token}` 推送（無專輯封面時自動顯示 `rooUpscaler` 圖示）。
  - 強化對 EVERSOLO T8 等支援 Native DSD 機種之 UPnP 能力偵測，並於程式關閉時立即送出 UPnP `Stop` 指令讓音響即時停止播放。
- **AirPlay 1 (`RAOP`) 與 DLNA 接收器**：
  - 完整實作 `_raop._tcp.local.` mDNS、RTSP／RTP 解密（`ALAC` / 16-bit `LPCM`）、2 MiB UDP 接收緩衝與強化 Jitter Buffer 抗抖動。
  - 若找不到 `raop_airport.key`（可置於執行檔同目錄、`%LOCALAPPDATA%\rooU\raop_airport.key` 或環境變數 `ROOU_RAOP_KEY_PEM`），啟動 AirPlay 接收器時將自動下載並儲存至執行檔同目錄。
  - 內建純 Rust `MediaRenderer:1` DLNA 接收器，搭配專屬寫檔執行緒之漸進式 HTTP 音訊快取讀取器，降低高解析串流斷續風險。
- **系統整合與效能最佳化**：
  - Windows MMCSS `"Pro Audio"` 執行緒優先權註冊、共用 HTTP 連線池、UI 待機自適應輪詢與 `lto = "fat"` 連結期最佳化。
  - 支援單一實例保護、「關閉至工作列」系統匣常駐運作，以及設定與上次關閉視窗大小自動儲存／還原（`%LOCALAPPDATA%\rooU\settings.json`）。

## 建置與測試

```powershell
cargo test -p roo-upscaler -p roo-output -p roo-decoder
cargo test -p roo-dsp -- --skip test_asdm_ec_benchmarks --skip test_asdm7ec_super512_benchmark
cargo build --release -p roo-upscaler
```
