# rooU（rooUpscaler）

基於 **Rust + GPUI** 開發的獨立高音質升頻與串流音訊橋接程式，可接收 **Spotify Connect（透過官方 Soloist）**、**AirPlay / DLNA / OpenHome**、**Windows 裝置與應用程式音訊擷取（Process Loopback）** 或 **本機音檔資料夾 / M3U・M3U8 播放清單** 來源，透過即時多相濾波器、多模型 AI 高頻修復與 DSD 調變器處理後，輸出至 **本機 WASAPI（獨占／共用）／ ASIO（含 Wait-Free 32-bit 直出與 Native DSD）音效卡**，或串流至 **區網 DLNA 音響設備**。

## 專案架構

- `crates/roo-dsp` — 高精度多相 FIR / Hermite / Quintic / 128-tap & 256-tap Kaiser-Sinc 升頻濾波器（含立體聲複數打包即時多相 FFT Overlap-Save 與多核並行 `poly-sinc-gauss-short`／`poly-sinc-gauss-long`／`poly-sinc-gauss-mp`／`poly-sinc-gauss-xla`／`poly-sinc-ext2`／`poly-sinc-ext3`／`sinc-M`／`sinc-L`）、線性／最小相位轉換、5 階／7 階／`ASDM5EC`／`ASDM5EC-super 512+fs`／`ASDM7EC`／`ASDM7EC-ul`／`ASDM7EC-super 512+fs`／`Trellis7-M8` DSD 調變器（支援 44.1k 與 48k 家族 DSD 及 `AVX2+FMA` 最佳化）、以 64-bit `Xoshiro256++` 驅動之量化抖動（`Gauss`、`HP-Gauss`、`TPDF`、`HP-TPDF`、`Noise-Shaped`、`LNS15` 15 階噪聲整形與關閉模式）、DC Blocker、PEQ、捲積、智慧餘裕（ReplayGain）、多模型即時「AI壓縮修復」（`FlashSR`、`AP-BWE`、`Apollo`、`UniverSR`、`混合 (Apollo+UniverSR)`，支援 **CUDA → DirectML → CPU** 雙軌自動退回與 GPU 靜態 `Batch=2` 批次加速），以及即時串流管線（`RealtimeDspPipeline`）。
- `crates/roo-decoder` — 本機與串流音檔解碼（支援 `WAV`、`AIFF`、`FLAC`、`DSF`、ISO-BMFF CMAF 及常見音訊格式）。
- `crates/roo-output` — Windows WASAPI 獨占（Exclusive）與共用（Shared）輸出、ASIO Wait-Free 32-bit 位元精準 PCM 與 Native DSD（`ASIOSTDSDInt8LSB1`／`MSB1`／`Int32LSB`）輸出控制器、即時執行緒排程工具（`rt_utils`），以及虛擬音效卡／麥克風與 **Windows Process Loopback 應用程式音訊擷取**（含系統預設輸出裝置自動靜音防護 `DefaultRenderMuteGuard`）。
- `crates/roo-upscaler` — 原生 GPUI 桌面介面（響應式自動換行版面、緊湊音訊路徑狀態列、專輯封面縮圖／懸停放大預覽與播放控制列動態同步歌詞）、統一音訊引擎（`AudioEngine`）、即時 `AI`、`CUDA`／`DirectML` 後端標籤、程式本體 `CPU XX%` 與 PDH `GPU XX%` 標籤、GitHub Release 更新檢查、HTTP WAV/DSF/雜湊封面串流伺服器、DLNA `MediaRenderer` 接收端／控制端、OpenHome `Product`/`Playlist`/`Time`/`Volume` 接收端、AirPlay 1 (`RAOP`) 接收端、**Spotify Soloist (`SPOTIFY CONNECT`) 整合控制器**，以及 **LRCLIB / 本機 `.lrc` 同步歌詞模組**。

## 主要功能

- **Spotify Connect 整合（官方 Soloist）與動態同步歌詞**：
  - **獨立 `SPOTIFY CONNECT` 設定視窗**：可指定本機 `soloist.exe` 位置與個人 Spotify Developer API Key（僅儲存於本機 `%LOCALAPPDATA%\rooU\settings.json`），內附 [Spotify Soloist 官方文件](https://developer.spotify.com/personal/documentation/soloist) 連結與啟用／停止控制；啟用後被動待命、預設 100% 音量，於手機或電腦 Spotify App 選取裝置即自動開始擷取。
  - **完整曲目資訊與時間軸同步**：透過 Soloist 本地 WebSocket 即時接收歌名、藝人、專輯、高解析封面與播放進度（`position_ms` / `position_sync`），並同步推送至區網 DLNA 音響顯示。
  - **動態同步歌詞顯示**：播放控制列中央即時顯示雙行動態同步歌詞（當前句高亮＋下一句預覽），本機音檔優先載入同目錄 `.lrc` 檔，其餘自動查詢免費公開 **LRCLIB** 同步歌詞庫。
- **Windows 應用程式音訊擷取（Process Loopback）與外部輸入**：
  - 支援「裝置」（麥克風／`VB-Audio Virtual Cable` 等虛擬音源線）與「應用程式」（僅顯示「音訊中」程式）雙分頁，搭配 256-tap ASRC 閉迴路時鐘漂移補償。
  - 單選高亮並支援於作用中直接點選其他應用程式即時切換音源（從 Soloist 切換時自動暫停 Soloist）；內建預設啟用之「預設裝置靜音」開關，擷取時自動靜音系統預設輸出以避免重疊發聲，停止或關閉程式自動恢復。
  - 啟用 Spotify Connect 或應用程式音訊擷取時，自動排除本機 WASAPI 輸出以防止迴授。
- **多來源輸入、M3U/M3U8 播放清單與 Gapless 無縫播放**：
  - **開啟音檔資料夾與載入播放清單**：可掃描所選資料夾支援音檔或載入 `.m3u`／`.m3u8` 清單加入播放佇列，支援 Gapless 無縫切換下一首與專輯封面縮圖／懸停放大預覽。
  - **`.dsf` 原生直通（無 DSP）**：播放本機 `.dsf` 檔時完全略過 PCM 解調與升頻運算，直接以 Native DSD（DLNA / ASIO）或位元精準 DoP（WASAPI 獨占）輸出。
- **高精度即時 DSP 升頻、調變與量化抖動**：
  - **升頻／調變目標格式**：`原音直出 (1x)`、`PCM 2x (88.2 / 96 kHz)`、`PCM 4x (176.4 / 192 kHz)`、`PCM 8x (352.8 / 384 kHz)`、`PCM 16x (705.6 / 768 kHz)`（32-bit 輸出）、`DSD64 (DoP)`、`DSD64`、`DSD128`、`DSD256`、`DSD512`。
  - **DSD 調變器與升頻濾波器**：支援 `5階`、`7階`、`ASDM5EC`、`ASDM5EC-super 512+fs`、`ASDM7EC`、`ASDM7EC-ul`、`ASDM7EC-super 512+fs`、`Trellis7-M8`（自動上限 `DSD256` 防誤選 `DSD512`），以及 `precise-linear`、`precise-min`、`smooth-linear`、`smooth-min`、`poly-sinc-gauss-short`、`poly-sinc-gauss-long`、`poly-sinc-gauss-mp`、`poly-sinc-gauss-xla`、`poly-sinc-ext2`、`poly-sinc-ext3`、`sinc-M`、`sinc-L` 即時多相 FFT 濾波器與 Headroom（`0.0 / -1.5 / -3.0 / -6.0 dB`、支援智慧餘裕／ReplayGain 與 DC Blocker）；支援可選 `48K DSD` 路徑（DLNA 輸出自動切換回標準 44.1k 家族）。
  - **高精度量化抖動**：採用 64-bit `Xoshiro256++` 亂數引擎，內建 `Gauss`、`HP-Gauss`、`TPDF`、`HP-TPDF`、`Noise-Shaped`、`LNS15`（15 階噪聲整形）與 `關閉` 模式。
  - **多模型 AI 修復（CUDA／DirectML 雙軌自動退回加速）**：
    - 支援 5 種模式：`FlashSR`、`AP-BWE`、`Apollo`、`UniverSR`（2 步／4 步可切換）與 `混合 (Apollo+UniverSR)`；介面提供一鍵從 GitHub Release `ai-models-v1` 下載擴充 `.onnx` 模型。
    - 優先使用 CUDA／cuDNN GPU 加速，無環境時自動退回 DirectML GPU 或 CPU；`> 48 kHz` 高解析音檔與 `.dsf` 原生直通自動略過。
- **DLNA 串流控制端與 AirPlay / DLNA / OpenHome 接收器**：
  - 內建 `axum` HTTP 串流伺服器，支援高解析 WAV 與 Native DSF（8192-byte 區塊對齊）、防快取雜湊封面 `/cover/{token}-{hash}.{ext}`、自動結合製造商品牌顯示裝置名稱（例如 `EVERSOLO T8`），並於程式關閉時立即送出 UPnP `Stop`。
  - 完整實作 AirPlay 1 (`RAOP`) mDNS／RTSP／RTP 接收器（支援自動下載 `raop_airport.key`）、純 Rust `MediaRenderer:1` DLNA 接收器與 OpenHome 接收器（`Product`、`Playlist`、`Time`、`Volume` 與 GENA 事件訂閱）。
- **系統整合與效能最佳化**：
  - 標題列顯示即時 `AI`、`CUDA`／`DirectML` 後端狀態標籤、程式本體 `CPU XX%` 與 Windows PDH `GPU XX%` 使用率標籤，內建 GitHub Release 更新檢查。
  - Windows MMCSS `"Pro Audio"` 執行緒優先權註冊、單一實例保護、「關閉至工作列」系統匣常駐運作，以及設定與視窗尺寸自動儲存／還原（`%LOCALAPPDATA%\rooU\settings.json`）。

## 建置與測試

```powershell
cargo test -p roo-upscaler -p roo-output -p roo-decoder
cargo test -p roo-dsp -- --skip test_asdm_ec_benchmarks --skip test_asdm7ec_super512_benchmark
cargo build --release -p roo-upscaler
```
