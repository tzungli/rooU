use std::sync::{Arc, Mutex};
#[cfg(test)]
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
#[cfg(target_os = "windows")]
use std::time::{Duration, Instant};
use serde::{Deserialize, Serialize};
#[cfg(target_os = "windows")]
use crate::rt_utils::{DeclickRamp, MmcssGuard};
#[cfg(target_os = "windows")]
use crate::stream_source::{
    run_stream_reader_spsc_thread, ByteFeedSource, SpscStreamChannel,
};
#[cfg(test)]
use crate::stream_source::{drain_fifo_aligned, is_riff_wav_header};
#[cfg(target_os = "windows")]
use windows::Win32::Media::Audio::{
    IMMDeviceEnumerator, MMDeviceEnumerator, IAudioClient, IAudioRenderClient,
    eRender, eConsole, AUDCLNT_SHAREMODE_EXCLUSIVE, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
    WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
};
#[cfg(target_os = "windows")]
use windows::Win32::System::Com::{CoInitializeEx, CoCreateInstance, CLSCTX_ALL, COINIT_MULTITHREADED};
#[cfg(target_os = "windows")]
use windows::Win32::System::Threading::{
    CreateEventW, GetCurrentThread, SetThreadPriority, WaitForSingleObject,
    THREAD_PRIORITY_TIME_CRITICAL,
};
#[cfg(target_os = "windows")]
use windows::Win32::Foundation::{CloseHandle, HANDLE};
#[cfg(target_os = "windows")]
use windows::core::HRESULT;
#[cfg(target_os = "windows")]
use crate::probe::KSDATAFORMAT_SUBTYPE_PCM;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WasapiSamplePacking {
    Pcm32Native,
    Pcm24From32,
    Pcm32From24,
    Pcm24Packed,
}

impl WasapiSamplePacking {
    fn out_bytes_per_frame(self) -> usize {
        match self {
            Self::Pcm32Native | Self::Pcm32From24 => 8,
            Self::Pcm24From32 | Self::Pcm24Packed => 6,
        }
    }

    fn in_bytes_per_frame(self) -> usize {
        match self {
            Self::Pcm32Native | Self::Pcm24From32 => 8,
            Self::Pcm32From24 | Self::Pcm24Packed => 6,
        }
    }
}

fn build_exclusive_duration_candidates(default_period: i64, min_period: i64) -> Vec<i64> {
    let mut out = Vec::new();
    for dur in [
        default_period.max(200_000),
        default_period,
        min_period,
    ] {
        if dur > 0 && !out.contains(&dur) {
            out.push(dur);
        }
    }
    if out.is_empty() {
        out.push(200_000);
    }
    out
}

fn pack_pcm_frames(
    src: &[u8],
    frames_read: usize,
    total_frames: usize,
    packing: WasapiSamplePacking,
    dst: &mut [u8],
) {
    let in_bpf = packing.in_bytes_per_frame();
    let out_bpf = packing.out_bytes_per_frame();
    let total_bytes = total_frames.saturating_mul(out_bpf).min(dst.len());
    let valid_frames = frames_read
        .min(total_frames)
        .min(src.len() / in_bpf)
        .min(total_bytes / out_bpf);

    match packing {
        WasapiSamplePacking::Pcm32Native => {
            let copy_bytes = valid_frames * 8;
            dst[..copy_bytes].copy_from_slice(&src[..copy_bytes]);
        }
        WasapiSamplePacking::Pcm24From32 => {
            for f in 0..valid_frames {
                let src_base = f * 8;
                let dst_base = f * 6;
                dst[dst_base] = src[src_base + 1];
                dst[dst_base + 1] = src[src_base + 2];
                dst[dst_base + 2] = src[src_base + 3];
                dst[dst_base + 3] = src[src_base + 5];
                dst[dst_base + 4] = src[src_base + 6];
                dst[dst_base + 5] = src[src_base + 7];
            }
        }
        WasapiSamplePacking::Pcm32From24 => {
            for f in 0..valid_frames {
                let src_base = f * 6;
                let dst_base = f * 8;

                dst[dst_base] = 0;
                dst[dst_base + 1] = src[src_base];
                dst[dst_base + 2] = src[src_base + 1];
                dst[dst_base + 3] = src[src_base + 2];

                dst[dst_base + 4] = 0;
                dst[dst_base + 5] = src[src_base + 3];
                dst[dst_base + 6] = src[src_base + 4];
                dst[dst_base + 7] = src[src_base + 5];
            }
        }
        WasapiSamplePacking::Pcm24Packed => {
            let copy_bytes = valid_frames * 6;
            dst[..copy_bytes].copy_from_slice(&src[..copy_bytes]);
        }
    }

    let filled_bytes = valid_frames * out_bpf;
    if filled_bytes < total_bytes {
        dst[filled_bytes..total_bytes].fill(0);
    }
}

fn format_wasapi_init_error(rate: u32, code: u32, raw_err: &str) -> String {
    match code {
        0x8889_000F => format!(
            "WASAPI 獨佔端點建立失敗 ({} Hz, 0x8889000F)：請確認輸出裝置支援此取樣率且 Windows 音效內容已勾選「允許應用程式獨佔控制這個裝置」({})",
            rate, raw_err
        ),
        0x8889_0008 => format!(
            "WASAPI 獨佔模式不支援 {} Hz / 24-bit 格式 (0x88890008)：({})",
            rate, raw_err
        ),
        0x8889_000A => format!(
            "輸出裝置正被其他程式獨佔使用中 ({} Hz, 0x8889000A)：({})",
            rate, raw_err
        ),
        0x8889_0004 => format!(
            "WASAPI 輸出裝置已離線或變更 ({} Hz, 0x88890004)：({})",
            rate, raw_err
        ),
        _ => format!("WASAPI 獨佔模式初始化失敗 ({} Hz): {}", rate, raw_err),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExclusiveStartOptions {
    pub url: String,
    pub rate: u32,
    #[serde(default, rename = "startByte")]
    pub start_byte: u64,
    #[serde(default)]
    pub is_pcm32: bool,
    #[serde(default, rename = "deviceId")]
    pub device_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExclusiveState {
    pub busy: bool,
    pub rate: u32,
    pub paused: bool,
}

pub struct ExclusiveController {
    running: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    seek_byte: Arc<AtomicU64>,
    current_rate: Arc<Mutex<u32>>,
    current_pcm32: Arc<AtomicBool>,
    stop_signal: Arc<AtomicBool>,
}

impl Default for ExclusiveController {
    fn default() -> Self {
        Self::new()
    }
}

impl ExclusiveController {
    pub fn new() -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            paused: Arc::new(AtomicBool::new(false)),
            seek_byte: Arc::new(AtomicU64::new(0)),
            current_rate: Arc::new(Mutex::new(0)),
            current_pcm32: Arc::new(AtomicBool::new(false)),
            stop_signal: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_busy(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    pub fn state(&self) -> ExclusiveState {
        ExclusiveState {
            busy: self.running.load(Ordering::SeqCst),
            rate: *self.current_rate.lock().unwrap(),
            paused: self.paused.load(Ordering::SeqCst),
        }
    }

    pub fn pause(&self) -> bool {
        if self.running.load(Ordering::SeqCst) {
            self.paused.store(true, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    pub fn resume(&self) -> bool {
        if self.running.load(Ordering::SeqCst) {
            self.paused.store(false, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    pub fn seek(&self, stream_seconds: f64) -> bool {
        let rate = *self.current_rate.lock().unwrap();
        if rate == 0 || !self.running.load(Ordering::SeqCst) {
            return false;
        }
        let bpf = if self.current_pcm32.load(Ordering::Relaxed) {
            8.0
        } else {
            6.0
        };
        let byte_pos = 44 + (stream_seconds.max(0.0) * rate as f64 * bpf).round() as u64;
        self.seek_byte.store(byte_pos, Ordering::SeqCst);
        true
    }

    pub fn stop(&self) {
        self.stop_signal.store(true, Ordering::SeqCst);
        self.running.store(false, Ordering::SeqCst);
        self.paused.store(false, Ordering::SeqCst);
        self.current_pcm32.store(false, Ordering::SeqCst);
        *self.current_rate.lock().unwrap() = 0;
    }

    pub fn start<F>(&self, opts: ExclusiveStartOptions, emit_event: F) -> Result<(), String>
    where
        F: Fn(serde_json::Value) + Send + Sync + 'static,
    {
        self.stop();

        self.running.store(true, Ordering::SeqCst);
        self.paused.store(false, Ordering::SeqCst);
        self.stop_signal.store(false, Ordering::SeqCst);
        self.current_pcm32.store(opts.is_pcm32, Ordering::SeqCst);
        *self.current_rate.lock().unwrap() = opts.rate;

        let running = self.running.clone();
        let paused = self.paused.clone();
        let seek_byte = self.seek_byte.clone();
        let stop_signal = self.stop_signal.clone();

        thread::spawn(move || {
            let res = run_wasapi_playback_loop(&opts, &running, &paused, &seek_byte, &stop_signal, &emit_event);
            running.store(false, Ordering::SeqCst);
            if let Err(e) = res {
                emit_event(serde_json::json!({
                    "ev": "fail",
                    "code": "RP-WASAPI-ERR",
                    "msg": e
                }));
            }
        });

        Ok(())
    }
}

#[cfg(test)]
fn read_exact_or_eof(reader: &mut impl std::io::Read, dst: &mut [u8]) -> std::io::Result<usize> {
    let mut read_total = 0usize;
    while read_total < dst.len() {
        match reader.read(&mut dst[read_total..]) {
            Ok(0) => break,
            Ok(n) => read_total += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(read_total)
}

#[cfg(target_os = "windows")]
fn run_wasapi_playback_loop<F>(
    opts: &ExclusiveStartOptions,
    _running: &Arc<AtomicBool>,
    paused: &Arc<AtomicBool>,
    seek_byte: &Arc<AtomicU64>,
    stop_signal: &Arc<AtomicBool>,
    emit_event: &F,
) -> Result<(), String>
where
    F: Fn(serde_json::Value),
{
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        let _mmcss_guard = MmcssGuard::enter();
        let enumerator: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
            .map_err(|e| format!("CoCreateInstance MMDeviceEnumerator failed: {}", e))?;

        let device = if !opts.device_id.is_empty() {
            let h_id: windows::core::HSTRING = opts.device_id.as_str().into();
            enumerator.GetDevice(&h_id).unwrap_or_else(|_| {
                enumerator.GetDefaultAudioEndpoint(eRender, eConsole).unwrap()
            })
        } else {
            enumerator.GetDefaultAudioEndpoint(eRender, eConsole)
                .map_err(|e| format!("GetDefaultAudioEndpoint failed: {}", e))?
        };

        let probe_client: IAudioClient = device.Activate(CLSCTX_ALL, None)
            .map_err(|e| format!("Activate IAudioClient failed: {}", e))?;

        let rate = opts.rate;
        let mut default_period: i64 = 0;
        let mut min_period: i64 = 0;
        if probe_client
            .GetDevicePeriod(Some(&mut default_period), Some(&mut min_period))
            .is_err()
        {
            default_period = 100_000;
            min_period = 30_000;
        }
        drop(probe_client);

        let dur_candidates = build_exclusive_duration_candidates(default_period, min_period);
        let format_candidates = if opts.is_pcm32 {
            [
                (32u16, 32u16, WasapiSamplePacking::Pcm32Native),
                (32u16, 24u16, WasapiSamplePacking::Pcm32Native),
                (24u16, 24u16, WasapiSamplePacking::Pcm24From32),
            ]
        } else {
            [
                (32u16, 24u16, WasapiSamplePacking::Pcm32From24),
                (32u16, 32u16, WasapiSamplePacking::Pcm32From24),
                (24u16, 24u16, WasapiSamplePacking::Pcm24Packed),
            ]
        };

        let mut selected: Option<(IAudioClient, i64, WasapiSamplePacking)> = None;
        let mut last_code: u32 = 0;
        let mut last_err = String::new();

        'negotiate: for &(container_bits, valid_bits, packing) in &format_candidates {
            let block_align = 2 * (container_bits / 8);
            let mut wf = WAVEFORMATEXTENSIBLE::default();
            wf.Format.wFormatTag = 0xFFFE;
            wf.Format.nChannels = 2;
            wf.Format.nSamplesPerSec = rate;
            wf.Format.wBitsPerSample = container_bits;
            wf.Format.nBlockAlign = block_align;
            wf.Format.nAvgBytesPerSec = rate * block_align as u32;
            wf.Format.cbSize = 22;
            wf.Samples.wValidBitsPerSample = valid_bits;
            wf.dwChannelMask = 0x3;
            wf.SubFormat = KSDATAFORMAT_SUBTYPE_PCM;
            let p_fmt = &wf as *const _ as *const WAVEFORMATEX;

            for &dur in &dur_candidates {
                let candidate: IAudioClient = device.Activate(CLSCTX_ALL, None)
                    .map_err(|e| format!("Activate IAudioClient failed: {}", e))?;
                match candidate.Initialize(
                    AUDCLNT_SHAREMODE_EXCLUSIVE,
                    AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                    dur,
                    dur,
                    p_fmt,
                    None,
                ) {
                    Ok(()) => {
                        selected = Some((candidate, dur, packing));
                        break 'negotiate;
                    }
                    Err(e) if e.code() == HRESULT(0x88890019u32 as i32) => {
                        let actual_frames = candidate.GetBufferSize().unwrap_or(2048);
                        drop(candidate);
                        let aligned_dur = ((actual_frames as i64 * 10_000_000) + (rate as i64 / 2))
                            / rate as i64;
                        let candidate2: IAudioClient = device.Activate(CLSCTX_ALL, None)
                            .map_err(|e2| format!("Re-activate failed: {}", e2))?;
                        match candidate2.Initialize(
                            AUDCLNT_SHAREMODE_EXCLUSIVE,
                            AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                            aligned_dur,
                            aligned_dur,
                            p_fmt,
                            None,
                        ) {
                            Ok(()) => {
                                selected = Some((candidate2, aligned_dur, packing));
                                break 'negotiate;
                            }
                            Err(e2) => {
                                last_code = e2.code().0 as u32;
                                last_err = e2.to_string();
                            }
                        }
                    }
                    Err(e) => {
                        last_code = e.code().0 as u32;
                        last_err = e.to_string();
                    }
                }
            }
        }

        let (client, buffer_duration_hns, packing) = match selected {
            Some(s) => s,
            None => return Err(format_wasapi_init_error(rate, last_code, &last_err)),
        };

        let audio_event: HANDLE = CreateEventW(None, false, false, None)
            .map_err(|e| format!("CreateEventW failed: {}", e))?;

        if let Err(e) = client.SetEventHandle(audio_event) {
            let _ = CloseHandle(audio_event);
            return Err(format!("SetEventHandle failed: {}", e));
        }

        let buffer_frame_count = match client.GetBufferSize() {
            Ok(n) => n,
            Err(e) => {
                let _ = CloseHandle(audio_event);
                return Err(format!("GetBufferSize failed: {}", e));
            }
        };

        let render_client: IAudioRenderClient = match client.GetService() {
            Ok(rc) => rc,
            Err(e) => {
                let _ = CloseHandle(audio_event);
                return Err(format!("GetService IAudioRenderClient failed: {}", e));
            }
        };

        emit_event(serde_json::json!({
            "ev": "ready",
            "rate": rate,
            "bufferMs": buffer_duration_hns / 10000
        }));

        let bytes_per_frame = packing.in_bytes_per_frame();
        let initial_start = if opts.start_byte == 0 {
            0
        } else {
            44 + ((opts.start_byte.saturating_sub(44)) / bytes_per_frame as u64)
                * bytes_per_frame as u64
        };

        // Connect directly via in-memory loopback bridge when available, falling back to HTTP
        let initial_source = match ByteFeedSource::open(&opts.url, initial_start) {
            Ok(s) => s,
            Err(e) => {
                let _ = CloseHandle(audio_event);
                return Err(e);
            }
        };

        let max_buf_bytes = (rate as usize).saturating_mul(bytes_per_frame).saturating_mul(3).max(256 * 1024);
        let prebuf_bytes = ((((rate as usize).saturating_mul(350) / 1000) * bytes_per_frame)
            / bytes_per_frame)
            * bytes_per_frame;
        let reprime_bytes = ((((rate as usize).saturating_mul(40) / 1000)
            .max(buffer_frame_count as usize))
            * bytes_per_frame)
            .min(prebuf_bytes);

        let channel = Arc::new(SpscStreamChannel::new(max_buf_bytes.max(1024 * 1024)));

        let reader_ch = Arc::clone(&channel);
        let reader_url = opts.url.clone();
        let reader_handle = thread::Builder::new()
            .name("wasapi-stream-reader".to_string())
            .spawn(move || {
                run_stream_reader_spsc_thread(
                    reader_url,
                    initial_start,
                    initial_source,
                    rate,
                    bytes_per_frame,
                    max_buf_bytes,
                    reader_ch,
                );
            })
            .map_err(|e| {
                let _ = CloseHandle(audio_event);
                format!("Failed to spawn stream reader thread: {}", e)
            })?;

        // Pre-buffer ~350ms before starting WASAPI hardware clock (or timeout at 2000ms)
        {
            let prebuf_deadline = Instant::now() + Duration::from_millis(2000);
            while channel.ring.readable_len() < prebuf_bytes
                && !channel.eof.load(Ordering::Acquire)
                && !stop_signal.load(Ordering::SeqCst)
            {
                if Instant::now() >= prebuf_deadline {
                    break;
                }
                thread::sleep(Duration::from_millis(4));
            }
        }

        // Prime 1 silent period before starting hardware clock to prevent initial glitch / cutoff
        if let Ok(_ptr) = render_client.GetBuffer(buffer_frame_count) {
            let _ = render_client.ReleaseBuffer(buffer_frame_count, 0x2); // AUDCLNT_BUFFERFLAGS_SILENT
        }

        if let Err(e) = client.Start() {
            channel.stop.store(true, Ordering::Release);
            let _ = reader_handle.join();
            let _ = CloseHandle(audio_event);
            return Err(format!("client.Start failed: {}", e));
        }

        let mut total_bytes_streamed = if opts.start_byte == 0 { 44 } else { initial_start };
        let mut last_progress_report = Instant::now();
        let mut raw_buf = vec![0u8; buffer_frame_count as usize * bytes_per_frame];
        let mut underruns: u64 = 0;
        let mut repriming = false;
        let mut seeking = false;
        let mut was_paused = false;
        let mut declick = DeclickRamp::new(rate, true);

        while !stop_signal.load(Ordering::SeqCst) {
            // Check if seek requested
            let req_seek = seek_byte.swap(0, Ordering::SeqCst);
            if req_seek > 0 {
                let aligned_seek = 44
                    + ((req_seek.saturating_sub(44)) / bytes_per_frame as u64)
                        * bytes_per_frame as u64;
                channel.seek_ack.store(false, Ordering::Release);
                channel.seek_req.store(aligned_seek, Ordering::Release);
                seeking = true;
                repriming = false;
                declick.trigger_fade_in();
                total_bytes_streamed = aligned_seek;
            }

            if seeking && channel.seek_ack.load(Ordering::Acquire) {
                channel.ring.drain_consumer();
                channel.seek_ack.store(false, Ordering::Release);
                channel.seek_req.store(0, Ordering::Release);
                seeking = false;
            }

            let is_paused = paused.load(Ordering::SeqCst);
            if is_paused && !was_paused {
                declick.trigger_fade_out();
            } else if !is_paused && was_paused {
                declick.trigger_fade_in();
            }
            was_paused = is_paused;

            let wait_res = WaitForSingleObject(audio_event, 2000);
            if wait_res.0 != 0 {
                continue;
            }

            let dest_buf_ptr = match render_client.GetBuffer(buffer_frame_count) {
                Ok(ptr) => ptr,
                Err(_) => continue,
            };

            if seeking || (is_paused && declick.is_muted()) {
                let _ = render_client.ReleaseBuffer(buffer_frame_count, 0x2); // AUDCLNT_BUFFERFLAGS_SILENT
                continue;
            }

            let bytes_needed = buffer_frame_count as usize * bytes_per_frame;
            if raw_buf.len() < bytes_needed {
                raw_buf.resize(bytes_needed, 0);
            }

            let avail_now = channel.ring.readable_len();
            if repriming && (avail_now >= reprime_bytes || channel.eof.load(Ordering::Acquire)) {
                repriming = false;
            }
            let valid_bytes = if repriming {
                0
            } else {
                channel.ring.pop_aligned(bytes_per_frame, &mut raw_buf[..bytes_needed])
            };
            if valid_bytes == 0 && !channel.eof.load(Ordering::Acquire) && channel.ring.readable_len() < bytes_per_frame {
                repriming = true;
            }
            let is_eof = channel.eof.load(Ordering::Acquire) && channel.ring.readable_len() < bytes_per_frame;

            if valid_bytes == 0 && is_eof {
                let _ = render_client.ReleaseBuffer(buffer_frame_count, 0x2); // AUDCLNT_BUFFERFLAGS_SILENT
                emit_event(serde_json::json!({ "ev": "eof" }));
                break;
            }

            if valid_bytes < bytes_needed {
                underruns = underruns.saturating_add(1);
                if valid_bytes == 0 {
                    let _ = render_client.ReleaseBuffer(buffer_frame_count, 0x2);
                    continue;
                }
            }

            let frames_read = valid_bytes / bytes_per_frame;
            if opts.is_pcm32 {
                declick.apply_i32_le_bytes(&mut raw_buf[..valid_bytes], frames_read);
            } else {
                declick.apply_24le_bytes(&mut raw_buf[..valid_bytes], frames_read);
            }

            let out_bpf = packing.out_bytes_per_frame();
            let dest_slice = std::slice::from_raw_parts_mut(
                dest_buf_ptr,
                buffer_frame_count as usize * out_bpf,
            );
            pack_pcm_frames(
                &raw_buf[..valid_bytes],
                frames_read,
                buffer_frame_count as usize,
                packing,
                dest_slice,
            );

            let _ = render_client.ReleaseBuffer(buffer_frame_count, 0);
            total_bytes_streamed += valid_bytes as u64;

            if last_progress_report.elapsed() >= Duration::from_millis(250) {
                let sec = total_bytes_streamed.saturating_sub(44) as f64 / (rate as f64 * bytes_per_frame as f64);
                emit_event(serde_json::json!({
                    "ev": "pos",
                    "sec": sec,
                    "bytes": total_bytes_streamed,
                    "underruns": underruns
                }));
                last_progress_report = Instant::now();
            }
        }

        channel.stop.store(true, Ordering::Release);
        let _ = reader_handle.join();
        let _ = client.Stop();
        let _ = client.Reset();
        let _ = CloseHandle(audio_event);
    }

    Ok(())
}

#[cfg(not(target_os = "windows"))]
fn run_wasapi_playback_loop<F>(
    _opts: &ExclusiveStartOptions,
    _running: &Arc<AtomicBool>,
    _paused: &Arc<AtomicBool>,
    _seek_byte: &Arc<AtomicU64>,
    _stop_signal: &Arc<AtomicBool>,
    _emit_event: &F,
) -> Result<(), String>
where
    F: Fn(serde_json::Value),
{
    Err("WASAPI exclusive mode is only available on Windows".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_is_riff_wav_header() {
        let mut hdr = vec![0u8; 44];
        hdr[0..4].copy_from_slice(b"RIFF");
        hdr[8..12].copy_from_slice(b"WAVE");
        assert!(is_riff_wav_header(&hdr));
        assert!(!is_riff_wav_header(&hdr[..43]));
        hdr[8..12].copy_from_slice(b"TEST");
        assert!(!is_riff_wav_header(&hdr));
    }

    #[test]
    fn test_read_exact_or_eof_partial_and_full() {
        let data = vec![1u8; 10];
        let mut cursor = Cursor::new(data);
        let mut dst = [0u8; 44];
        let n = read_exact_or_eof(&mut cursor, &mut dst).unwrap();
        assert_eq!(n, 10);

        let full = vec![7u8; 60];
        let mut cursor2 = Cursor::new(full);
        let n2 = read_exact_or_eof(&mut cursor2, &mut dst).unwrap();
        assert_eq!(n2, 44);
        assert!(dst.iter().all(|&b| b == 7));
    }

    #[test]
    fn test_drain_fifo_aligned_wraps_ringbuffer_slices() {
        let mut fifo = VecDeque::with_capacity(16);
        fifo.extend(0u8..14u8);
        fifo.drain(..10);
        // Push past physical capacity to force non-contiguous wrap in VecDeque slices
        fifo.extend(14u8..26u8);
        assert_eq!(fifo.len(), 16);

        let mut dst = vec![0u8; 16];
        // Frame size 6 -> aligns 16 down to 12 bytes
        let drained = drain_fifo_aligned(&mut fifo, 6, &mut dst[..15]);
        assert_eq!(drained, 12);
        let expected: Vec<u8> = (10u8..22u8).collect();
        assert_eq!(&dst[..12], expected.as_slice());
        assert_eq!(fifo.into_iter().collect::<Vec<u8>>(), vec![22, 23, 24, 25]);
    }

    #[test]
    fn test_build_exclusive_duration_candidates_dedups_and_orders() {
        assert_eq!(
            build_exclusive_duration_candidates(100_000, 30_000),
            vec![200_000, 100_000, 30_000]
        );
        assert_eq!(
            build_exclusive_duration_candidates(300_000, 300_000),
            vec![300_000]
        );
        assert_eq!(
            build_exclusive_duration_candidates(0, 0),
            vec![200_000]
        );
    }

    #[test]
    fn test_pack_pcm_frames_32bit_and_24bit_modes() {
        let src = [1u8, 2, 3, 4, 5, 6];
        let mut dst32 = [0xFFu8; 16];
        pack_pcm_frames(&src, 1, 2, WasapiSamplePacking::Pcm32From24, &mut dst32);
        assert_eq!(
            dst32,
            [0, 1, 2, 3, 0, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0]
        );

        let mut dst24 = [0xFFu8; 12];
        pack_pcm_frames(&src, 1, 2, WasapiSamplePacking::Pcm24Packed, &mut dst24);
        assert_eq!(dst24, [1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0]);

        let src32 = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let mut dst32_native = [0xFFu8; 16];
        pack_pcm_frames(&src32, 1, 2, WasapiSamplePacking::Pcm32Native, &mut dst32_native);
        assert_eq!(
            dst32_native,
            [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0, 0, 0, 0, 0, 0, 0, 0]
        );

        let mut dst24_from32 = [0xFFu8; 12];
        pack_pcm_frames(&src32, 1, 2, WasapiSamplePacking::Pcm24From32, &mut dst24_from32);
        assert_eq!(
            dst24_from32,
            [0x22, 0x33, 0x44, 0x66, 0x77, 0x88, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn test_format_wasapi_init_error_messages() {
        let e1 = format_wasapi_init_error(384_000, 0x8889_000F, "err");
        assert!(e1.contains("384000 Hz"));
        assert!(e1.contains("0x8889000F"));

        let e2 = format_wasapi_init_error(352_800, 0x8889_0008, "fmt");
        assert!(e2.contains("352800 Hz"));
        assert!(e2.contains("0x88890008"));

        let e3 = format_wasapi_init_error(192_000, 0x8889_000A, "busy");
        assert!(e3.contains("0x8889000A"));
    }
}
