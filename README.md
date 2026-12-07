# rooU（rooUpscaler）

基於 **Rust + GPUI** 開發的獨立高音質升頻與串流音訊橋接程式，可接收 **AirPlay / DLNA / OpenHome**、**外部音訊擷取** 或 **本機音檔資料夾 / M3U・M3U8 播放清單** 來源，透過即時多相濾波器、多模型 AI 高頻修復與 DSD 調變器處理後，輸出至 **本機 WASAPI（獨占／共用）／ ASIO（含 Wait-Free 32-bit 直出與 Native DSD）音效卡**，或串流至 **區網 DLNA 音響設備**。

## 專案架構

- `crates/roo-dsp` — 高精度多相 FIR / Hermite / Quintic / 128-tap & 256-tap Kaiser-Sinc 升頻濾波器（含立體聲複數打包即時多相 FFT Overlap-Save 與多核並行 `poly-sinc-gauss-xla`／`poly-ext3`／`sinc-M`／`sinc-L`）、線性／最小相位轉換、5 階／7 階／`ASDM5EC`／`ASDM5EC-super 512+fs`／`ASDM7EC`／`ASDM7EC-ul`／`ASDM7EC-super 512+fs` DSD 調變器（支援 44.1k 與 48k 家族 DSD 及 `AVX2+FMA` 最佳化）、5 種量化抖動（`Gauss`、`TPDF`、`HP-TPDF`、`Noise-Shaped`、`LNS9` 9 階噪聲整形）與關閉模式、DC Blocker、PEQ、捲積、智慧餘裕（ReplayGain）、多模型即時「AI壓縮修復」（`FlashSR`、`AP-BWE`、`Apollo`、`UniverSR`、`混合 (Apollo+UniverSR)`，支援 **CUDA → DirectML → CPU** 雙軌自動退回與 GPU 靜態 `Batch=2` 批次加速、`FlatResampleTable` 與雙聲道打包 FFT），以及即時串流管線（`RealtimeDspPipeline`）。
- `crates/roo-decoder` — 本機與串流音檔解碼（支援 `WAV`、`AIFF`、`FLAC`、`DSF`、ISO-BMFF CMAF 及常見音訊格式）。
- `crates/roo-output` — Windows WASAPI 獨占（Exclusive）與共用（Shared）輸出、ASIO Wait-Free 32-bit 位元精準 PCM 與 Native DSD（`ASIOSTDSDInt8LSB1`／`MSB1`／`Int32LSB`）輸出控制器、即時執行緒排程工具（`rt_utils`），以及虛擬音效卡／麥克風音訊擷取。
- `crates/roo-upscaler` — 原生 GPUI 桌面介面（新版 `rooU` 圖示、響應式自動換行版面、緊湊化工具列與專輯封面圓角縮圖／懸停放大預覽）、統一音訊引擎（`AudioEngine`）、即時 `AI`、`CUDA`／`DirectML` 後端標籤與 PDH `GPU XX%` 標籤、GitHub Release 更新檢查、HTTP WAV/DSF/雜湊封面串流伺服器、DLNA `MediaRenderer` 接收端／控制端、OpenHome `Product`/`Playlist`/`Time`/`Volume` 接收端，以及 AirPlay 1 (`RAOP`) mDNS／RTSP／RTP 接收端。

## 主要功能

- **多來源輸入、M3U/M3U8 播放清單與 Gapless 無縫播放**：
  - **開啟音檔資料夾與載入播放清單**：可掃描所選資料夾第一層支援音檔，或直接載入 `.m3u`／`.m3u8` 播放清單加入播放佇列；支援緊鄰於「開啟音檔資料夾」左側的播放控制列（上一首、播放、暫停、停止、下一首）與播放佇列清單，並支援 Gapless 無縫接軌切換下一首。
  - **專輯封面顯示與懸停放大預覽**：播放歌曲有專輯封面時（支援本機內嵌封面／資料夾圖片、AirPlay 與 DLNA／OpenHome 遠端封面），於底部播放列檔案名稱左側顯示細微圓角封面縮圖；滑鼠移至封面上時可即時顯示放大封面預覽。
  - **`.dsf` 原生直通（無 DSP）**：播放本機 `.dsf` 檔時完全略過 PCM 解調與升頻運算，直接以 Native DSD（DLNA / ASIO）或位元精準 DoP（WASAPI 獨占）輸出。
  - **外部音訊擷取**：可擷取 Windows 麥克風／虛擬音源線（如 `VB-Audio Virtual Cable`），已自動過濾輸出裝置 Loopback 項目，並整合升級版 256-tap ASRC 閉迴路時鐘漂移補償。
- **高精度即時 DSP 升頻與調變**：
  - **升頻／調變目標格式**：`原音直出 (1x)`、`PCM 2x (88.2 / 96 kHz)`、`PCM 4x (176.4 / 192 kHz)`、`PCM 8x (352.8 / 384 kHz)`、`DSD64 (DoP)`、`DSD64`、`DSD128`、`DSD256`、`DSD512`。
  - **DSD 調變器與升頻濾波器**：支援 `5階`、`7階`、`ASDM5EC`、`ASDM5EC-super 512+fs`、`ASDM7EC`、`ASDM7EC-ul`、`ASDM7EC-super 512+fs`，以及 `precise-linear`、`precise-min`、`smooth-linear`、`smooth-min`、`poly-sinc-gauss-long`、`poly-sinc-gauss-xla`、`poly-sinc-ext2`、`poly-sinc-ext3`、`sinc-M`（百萬階等級）、`sinc-L`（兩百萬階等級）即時多相 FFT 濾波器與 Headroom（`0.0 / -1.5 / -3.0 / -6.0 dB`、支援智慧餘裕／ReplayGain 與 DC Blocker）；支援可選 `48K DSD` 路徑（DLNA 輸出自動強制切換回標準 44.1k 家族以確保裝置相容性）。
  - **量化抖動**：內建 `Gauss`、`TPDF`、`HP-TPDF`、`Noise-Shaped`、`LNS9`（9 階噪聲整形）與 `關閉` 模式，同步套用於 24-bit PCM 輸出與 DSD 調變。
  - **多模型 AI 修復（CUDA／DirectML 雙軌自動退回加速）**：
    - 支援 5 種模式：`FlashSR`（內建輕量 16k→48k 模型）、`AP-BWE`（True Stereo 振幅＋相位高頻延伸）、`Apollo`（社群 `Lew's Apollo Universal` 權重，靜態 `Batch=2` 混合精度 FP16）、`UniverSR`（2 步／4 步可切換 Midpoint 二階積分 + CFG 1.5 流匹配重建），以及兩階段串接的 `混合 (Apollo+UniverSR)`；介面提供一鍵從 GitHub Release `ai-models-v1` 下載擴充 `.onnx` 模型。
    - 優先使用相容 CUDA／cuDNN GPU 加速，若環境未安裝則自動退回 DirectML GPU（最後自動退回 CPU）；整合靜態 `Batch=2` 雙聲道單次 GPU 推論、雙聲道單次打包 STFT/iSTFT 與連續扁平重取樣查表最佳化；`> 48 kHz` 高解析音檔與 `.dsf` 原生直通自動略過，可隨時於介面開啟／關閉。
- **DLNA 串流與控制端**：
  - 內建 `axum` HTTP 串流伺服器，支援 WAV 24-bit（6-byte 幀對齊，含 `PCM 8x` 352.8 / 384 kHz）與 Native DSF（8192-byte 區塊對齊）、嚴格 HTTP `Range` 防護、含內容雜湊與 `ETag` 之防快取封面路徑 `/cover/{token}-{hash}.{ext}`（無專輯封面時自動顯示新版 `rooU` 圖示）。
  - 強化對 EVERSOLO T8 等支援 Native DSD 機種之 UPnP 能力偵測與自動保護機制，並於程式關閉時立即送出 UPnP `Stop` 指令讓音響即時停止播放。
- **AirPlay 1 (`RAOP`)、DLNA 與 OpenHome 接收器**：
  - 完整實作 `_raop._tcp.local.` mDNS（多網卡廣播隔離與 4500s 服務 TTL）、RTSP（斷點安全非取消讀取、TCP KeepAlive 與 `TCP_NODELAY`）、主動式 3 秒週期 NTP Timing 同步、Windows `SIO_UDP_CONNRESET` 防護、RTP 解密（`ALAC` / 16-bit `LPCM`）、2 MiB UDP 接收緩衝與強化 Jitter Buffer 抗抖動。
  - 若找不到 `raop_airport.key`（可置於執行檔同目錄、`%LOCALAPPDATA%\rooU\raop_airport.key` 或環境變數 `ROOU_RAOP_KEY_PEM`），啟動 AirPlay 接收器時將自動下載並儲存至執行檔同目錄。
  - 內建純 Rust `MediaRenderer:1` DLNA 接收器與完整 **OpenHome 接收器**（`Product`、`Playlist`、`Time`、`Volume` 與 GENA 事件訂閱），搭配支援 HTTP Range 自動續傳與專屬寫檔執行緒之漸進式 HTTP 音訊快取讀取器，降低高解析串流斷續風險。
- **系統整合與效能最佳化**：
  - 標題列顯示即時 `AI`、`CUDA`／`DirectML` 後端狀態標籤與 Windows PDH `GPU XX%` 使用率標籤，內建「檢查更新」按鈕（置於頂部工具列首位）可比對 GitHub 最新版本並開啟下載頁面。
  - 頂部工具列依序整合「檢查更新」、「AirPlay 接收」、「DLNA 接收」、「OpenHome 接收」、「固定音量」與「關閉至工作列」，並優化按鈕尺寸與行距讓版面更緊湊清晰。
  - Windows MMCSS `"Pro Audio"` 執行緒優先權註冊、共用 HTTP 連線池、UI 待機自適應輪詢與 `lto = "fat"` 連結期最佳化。
  - 支援單一實例保護、「關閉至工作列」系統匣常駐運作，以及設定與上次關閉視窗大小自動儲存／還原（`%LOCALAPPDATA%\rooU\settings.json`）。

## 建置與測試

```powershell
cargo test -p roo-upscaler -p roo-output -p roo-decoder
cargo test -p roo-dsp -- --skip test_asdm_ec_benchmarks --skip test_asdm7ec_super512_benchmark
cargo build --release -p roo-upscaler
```
