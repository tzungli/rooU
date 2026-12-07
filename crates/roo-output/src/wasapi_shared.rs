use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
#[cfg(target_os = "windows")]
use std::time::{Duration, Instant};

#[cfg(target_os = "windows")]
use roo_dsp::StreamingSincResampler;
use serde::{Deserialize, Serialize};
#[cfg(target_os = "windows")]
use windows::Win32::Foundation::{CloseHandle, HANDLE};
#[cfg(target_os = "windows")]
use windows::Win32::Media::Audio::{
    eConsole, eRender, IAudioClient, IAudioRenderClient, IMMDeviceEnumerator, MMDeviceEnumerator,
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
    AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, WAVEFORMATEX,
    WAVEFORMATEXTENSIBLE,
};
#[cfg(target_os = "windows")]
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CLSCTX_ALL, COINIT_MULTITHREADED,
};
#[cfg(target_os = "windows")]
use windows::Win32::System::Threading::{
    CreateEventW, GetCurrentThread, SetThreadPriority, WaitForSingleObject,
    THREAD_PRIORITY_TIME_CRITICAL,
};

#[cfg(target_os = "windows")]
use crate::probe::KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
#[cfg(target_os = "windows")]
use crate::rt_utils::{DeclickRamp, MmcssGuard};
#[cfg(target_os = "windows")]
use crate::stream_source::{run_stream_reader_spsc_thread, ByteFeedSource, SpscStreamChannel};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharedStartOptions {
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
pub struct SharedState {
    pub busy: bool,
    pub rate: u32,
    pub paused: bool,
}

pub struct SharedOutputController {
    running: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    seek_byte: Arc<AtomicU64>,
    current_rate: Arc<Mutex<u32>>,
    current_pcm32: Arc<AtomicBool>,
    stop_signal: Arc<AtomicBool>,
}

impl Default for SharedOutputController {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedOutputController {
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

    pub fn state(&self) -> SharedState {
        SharedState {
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

    pub fn start<F>(&self, opts: SharedStartOptions, emit_event: F) -> Result<(), String>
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
            let res = run_wasapi_shared_loop(&opts, &paused, &seek_byte, &stop_signal, &emit_event);
            running.store(false, Ordering::SeqCst);
            if let Err(e) = res {
                emit_event(serde_json::json!({
                    "ev": "fail",
                    "code": "RP-WASAPI-SHARED-ERR",
                    "msg": e
                }));
            }
        });

        Ok(())
    }
}

#[inline]
fn pcm24_le_to_f32(b0: u8, b1: u8, b2: u8) -> f32 {
    let raw_i32 = ((b2 as i8 as i32) << 16) | ((b1 as i32) << 8) | (b0 as i32);
    raw_i32 as f32 / 8_388_608.0
}

#[inline]
fn pcm24_le_to_f64(b0: u8, b1: u8, b2: u8) -> f64 {
    let raw_i32 = ((b2 as i8 as i32) << 16) | ((b1 as i32) << 8) | (b0 as i32);
    raw_i32 as f64 / 8_388_608.0
}

#[inline]
fn pcm32_le_to_f32(b: &[u8]) -> f32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0
}

#[inline]
fn pcm32_le_to_f64(b: &[u8]) -> f64 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 / 2_147_483_648.0
}

#[cfg(target_os = "windows")]
fn run_wasapi_shared_loop<F>(
    opts: &SharedStartOptions,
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

        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                .map_err(|e| format!("CoCreateInstance MMDeviceEnumerator failed: {}", e))?;

        let device = if !opts.device_id.is_empty() {
            let h_id: windows::core::HSTRING = opts.device_id.as_str().into();
            enumerator.GetDevice(&h_id).unwrap_or_else(|_| {
                enumerator.GetDefaultAudioEndpoint(eRender, eConsole).unwrap()
            })
        } else {
            enumerator
                .GetDefaultAudioEndpoint(eRender, eConsole)
                .map_err(|e| format!("GetDefaultAudioEndpoint failed: {}", e))?
        };

        let in_rate = opts.rate.max(8000);
        let probe_client: IAudioClient = device
            .Activate(CLSCTX_ALL, None)
            .map_err(|e| format!("Activate IAudioClient failed: {}", e))?;
        let mix_rate = match probe_client.GetMixFormat() {
            Ok(fmt_ptr) => {
                let r = (*fmt_ptr).nSamplesPerSec.max(8000);
                CoTaskMemFree(Some(fmt_ptr as *const _));
                r
            }
            Err(_) => in_rate,
        };
        drop(probe_client);

        let build_float_fmt = |target_r: u32| -> WAVEFORMATEXTENSIBLE {
            let block_align: u16 = 8; // 2 channels * 32-bit IEEE float
            let mut wf = WAVEFORMATEXTENSIBLE::default();
            wf.Format.wFormatTag = 0xFFFE;
            wf.Format.nChannels = 2;
            wf.Format.nSamplesPerSec = target_r;
            wf.Format.wBitsPerSample = 32;
            wf.Format.nBlockAlign = block_align;
            wf.Format.nAvgBytesPerSec = target_r * block_align as u32;
            wf.Format.cbSize = 22;
            wf.Samples.wValidBitsPerSample = 32;
            wf.dwChannelMask = 0x3;
            wf.SubFormat = KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;
            wf
        };

        let buffer_duration_hns: i64 = 500_000; // 50 ms

        // Try native mixer-rate initialization WITHOUT Windows SRC first!
        let mut hw_rate = mix_rate;
        let client_pure: IAudioClient = device
            .Activate(CLSCTX_ALL, None)
            .map_err(|e| format!("Activate IAudioClient failed: {}", e))?;
        let wf_pure = build_float_fmt(mix_rate);
        let p_fmt_pure = &wf_pure as *const _ as *const WAVEFORMATEX;
        let client: IAudioClient = if client_pure
            .Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                buffer_duration_hns,
                0,
                p_fmt_pure,
                None,
            )
            .is_ok()
        {
            client_pure
        } else {
            drop(client_pure);
            hw_rate = in_rate;
            let client_fb: IAudioClient = device
                .Activate(CLSCTX_ALL, None)
                .map_err(|e| format!("Activate fallback IAudioClient failed: {}", e))?;
            let wf_fb = build_float_fmt(in_rate);
            let p_fmt_fb = &wf_fb as *const _ as *const WAVEFORMATEX;
            let flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            client_fb
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, buffer_duration_hns, 0, p_fmt_fb, None)
                .map_err(|e| format!("Initialize shared mode failed ({} Hz): {}", in_rate, e))?;
            client_fb
        };

        let mut sinc_resampler = if in_rate != hw_rate {
            Some(StreamingSincResampler::new(in_rate, hw_rate))
        } else {
            None
        };

        let audio_event: HANDLE =
            CreateEventW(None, false, false, None).map_err(|e| format!("CreateEventW failed: {}", e))?;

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
            "mode": "shared",
            "rate": hw_rate,
            "bufferMs": buffer_duration_hns / 10000
        }));

        let bytes_per_frame = if opts.is_pcm32 { 8usize } else { 6usize };
        let initial_start = if opts.start_byte == 0 {
            0
        } else {
            44 + ((opts.start_byte.saturating_sub(44)) / bytes_per_frame as u64)
                * bytes_per_frame as u64
        };

        let initial_source = match ByteFeedSource::open(&opts.url, initial_start) {
            Ok(s) => s,
            Err(e) => {
                let _ = CloseHandle(audio_event);
                return Err(e);
            }
        };

        let max_buf_bytes = (in_rate as usize)
            .saturating_mul(bytes_per_frame)
            .saturating_mul(3)
            .max(256 * 1024);
        let prebuf_bytes = (((in_rate as usize).saturating_mul(250) / 1000) * bytes_per_frame)
            .max(bytes_per_frame * 256);
        let reprime_bytes = (((in_rate as usize).saturating_mul(40) / 1000)
            .max(buffer_frame_count as usize)
            * bytes_per_frame)
            .min(prebuf_bytes);

        let channel = Arc::new(SpscStreamChannel::new(max_buf_bytes.max(1024 * 1024)));

        let reader_ch = Arc::clone(&channel);
        let reader_url = opts.url.clone();
        let reader_handle = thread::Builder::new()
            .name("wasapi-shared-reader".to_string())
            .spawn(move || {
                run_stream_reader_spsc_thread(
                    reader_url,
                    initial_start,
                    initial_source,
                    in_rate,
                    bytes_per_frame,
                    max_buf_bytes,
                    reader_ch,
                );
            })
            .map_err(|e| {
                let _ = CloseHandle(audio_event);
                format!("Failed to spawn shared stream reader thread: {}", e)
            })?;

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

        if let Err(e) = client.Start() {
            channel.stop.store(true, Ordering::Release);
            let _ = reader_handle.join();
            let _ = CloseHandle(audio_event);
            return Err(format!("client.Start failed: {}", e));
        }

        let mut total_bytes_streamed = if opts.start_byte == 0 { 44 } else { initial_start };
        let mut last_progress_report = Instant::now();
        let mut raw_buf = vec![0u8; buffer_frame_count as usize * bytes_per_frame * 2];
        let mut underruns: u64 = 0;
        let mut repriming = false;
        let mut seeking = false;
        let mut was_paused = false;
        let mut declick = DeclickRamp::new(hw_rate, true);

        let mut rs_in_l: Vec<f64> = Vec::with_capacity(2048);
        let mut rs_in_r: Vec<f64> = Vec::with_capacity(2048);
        let mut rs_out_l: Vec<f64> = Vec::with_capacity(2048);
        let mut rs_out_r: Vec<f64> = Vec::with_capacity(2048);
        let mut out_q_l: VecDeque<f64> = VecDeque::with_capacity(8192);
        let mut out_q_r: VecDeque<f64> = VecDeque::with_capacity(8192);

        while !stop_signal.load(Ordering::SeqCst) {
            let req_seek = seek_byte.swap(0, Ordering::SeqCst);
            if req_seek > 0 {
                let aligned_seek = 44
                    + ((req_seek.saturating_sub(44)) / bytes_per_frame as u64)
                        * bytes_per_frame as u64;
                channel.seek_ack.store(false, Ordering::Release);
                channel.seek_req.store(aligned_seek, Ordering::Release);
                seeking = true;
                repriming = false;
                out_q_l.clear();
                out_q_r.clear();
                if let Some(rs) = sinc_resampler.as_mut() {
                    rs.reset();
                }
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

            let padding = client.GetCurrentPadding().unwrap_or(0);
            let frames_to_write = buffer_frame_count.saturating_sub(padding);
            if frames_to_write == 0 {
                continue;
            }

            let dest_buf_ptr = match render_client.GetBuffer(frames_to_write) {
                Ok(ptr) => ptr,
                Err(_) => continue,
            };

            if seeking || (is_paused && declick.is_muted()) {
                let _ = render_client.ReleaseBuffer(frames_to_write, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32);
                continue;
            }

            let frames_needed = frames_to_write as usize;
            let dest_slice = std::slice::from_raw_parts_mut(dest_buf_ptr, frames_needed * 8);

            if let Some(rs) = sinc_resampler.as_mut() {
                while out_q_l.len() < frames_needed {
                    let avail = channel.ring.readable_len();
                    if repriming && (avail >= reprime_bytes || channel.eof.load(Ordering::Acquire)) {
                        repriming = false;
                    }
                    let want_in_frames = ((frames_needed - out_q_l.len()) as f64 * (in_rate as f64 / hw_rate as f64))
                        .ceil() as usize
                        + 64;
                    let chunk_bytes_max = (want_in_frames * bytes_per_frame).min(raw_buf.len());
                    let valid_bytes = if repriming {
                        0
                    } else {
                        channel.ring.pop_aligned(bytes_per_frame, &mut raw_buf[..chunk_bytes_max])
                    };
                    if valid_bytes == 0 {
                        break;
                    }
                    total_bytes_streamed += valid_bytes as u64;
                    let in_frames = valid_bytes / bytes_per_frame;
                    rs_in_l.clear();
                    rs_in_r.clear();
                    if opts.is_pcm32 {
                        for f in 0..in_frames {
                            let b = f * 8;
                            rs_in_l.push(pcm32_le_to_f64(&raw_buf[b..b + 4]));
                            rs_in_r.push(pcm32_le_to_f64(&raw_buf[b + 4..b + 8]));
                        }
                    } else {
                        for f in 0..in_frames {
                            let b = f * 6;
                            rs_in_l.push(pcm24_le_to_f64(raw_buf[b], raw_buf[b + 1], raw_buf[b + 2]));
                            rs_in_r.push(pcm24_le_to_f64(raw_buf[b + 3], raw_buf[b + 4], raw_buf[b + 5]));
                        }
                    }
                    rs_out_l.clear();
                    rs_out_r.clear();
                    rs.process(&rs_in_l, &rs_in_r, &mut rs_out_l, &mut rs_out_r);
                    out_q_l.extend(&rs_out_l);
                    out_q_r.extend(&rs_out_r);
                }

                let is_eof = channel.eof.load(Ordering::Acquire) && channel.ring.readable_len() < bytes_per_frame;
                if out_q_l.is_empty() && is_eof {
                    let _ = render_client.ReleaseBuffer(frames_to_write, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32);
                    thread::sleep(Duration::from_millis(60));
                    emit_event(serde_json::json!({ "ev": "eof" }));
                    break;
                }

                let frames_written = frames_needed.min(out_q_l.len());
                if frames_written < frames_needed {
                    if !is_eof && channel.ring.readable_len() < bytes_per_frame {
                        repriming = true;
                    }
                    underruns = underruns.saturating_add(1);
                    if frames_written == 0 {
                        let _ = render_client.ReleaseBuffer(frames_to_write, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32);
                        continue;
                    }
                }

                for f in 0..frames_written {
                    let l = out_q_l.pop_front().unwrap_or(0.0) as f32;
                    let r = out_q_r.pop_front().unwrap_or(0.0) as f32;
                    let dst_base = f * 8;
                    dest_slice[dst_base..dst_base + 4].copy_from_slice(&l.to_le_bytes());
                    dest_slice[dst_base + 4..dst_base + 8].copy_from_slice(&r.to_le_bytes());
                }
                if frames_written < frames_needed {
                    dest_slice[frames_written * 8..].fill(0);
                }
                declick.apply_f32_le_bytes(dest_slice, frames_written);
            } else {
                let bytes_needed = frames_needed * bytes_per_frame;
                if raw_buf.len() < bytes_needed {
                    raw_buf.resize(bytes_needed, 0);
                }

                let avail = channel.ring.readable_len();
                if repriming && (avail >= reprime_bytes || channel.eof.load(Ordering::Acquire)) {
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
                    let _ = render_client.ReleaseBuffer(frames_to_write, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32);
                    thread::sleep(Duration::from_millis(60));
                    emit_event(serde_json::json!({ "ev": "eof" }));
                    break;
                }

                if valid_bytes < bytes_needed {
                    underruns = underruns.saturating_add(1);
                    if valid_bytes == 0 {
                        let _ = render_client.ReleaseBuffer(frames_to_write, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32);
                        continue;
                    }
                }

                let frames_read = valid_bytes / bytes_per_frame;
                if opts.is_pcm32 {
                    for f in 0..frames_read {
                        let src_base = f * 8;
                        let dst_base = f * 8;
                        let l = pcm32_le_to_f32(&raw_buf[src_base..src_base + 4]);
                        let r = pcm32_le_to_f32(&raw_buf[src_base + 4..src_base + 8]);
                        dest_slice[dst_base..dst_base + 4].copy_from_slice(&l.to_le_bytes());
                        dest_slice[dst_base + 4..dst_base + 8].copy_from_slice(&r.to_le_bytes());
                    }
                } else {
                    for f in 0..frames_read {
                        let src_base = f * 6;
                        let dst_base = f * 8;
                        let l = pcm24_le_to_f32(raw_buf[src_base], raw_buf[src_base + 1], raw_buf[src_base + 2]);
                        let r = pcm24_le_to_f32(raw_buf[src_base + 3], raw_buf[src_base + 4], raw_buf[src_base + 5]);
                        dest_slice[dst_base..dst_base + 4].copy_from_slice(&l.to_le_bytes());
                        dest_slice[dst_base + 4..dst_base + 8].copy_from_slice(&r.to_le_bytes());
                    }
                }

                if frames_read < frames_needed {
                    dest_slice[frames_read * 8..].fill(0);
                }
                declick.apply_f32_le_bytes(dest_slice, frames_read);
                total_bytes_streamed += valid_bytes as u64;
            }

            let _ = render_client.ReleaseBuffer(frames_to_write, 0);

            if last_progress_report.elapsed() >= Duration::from_millis(250) {
                let sec = total_bytes_streamed.saturating_sub(44) as f64
                    / (in_rate as f64 * bytes_per_frame as f64);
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
fn run_wasapi_shared_loop<F>(
    _opts: &SharedStartOptions,
    _paused: &Arc<AtomicBool>,
    _seek_byte: &Arc<AtomicU64>,
    _stop_signal: &Arc<AtomicBool>,
    _emit_event: &F,
) -> Result<(), String>
where
    F: Fn(serde_json::Value),
{
    Err("WASAPI shared mode is only available on Windows".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pcm24_le_to_f32_bounds() {
        assert!((pcm24_le_to_f32(0, 0, 0) - 0.0).abs() < 1e-7);
        let pos = pcm24_le_to_f32(0xFF, 0xFF, 0x7F);
        assert!(pos > 0.9999 && pos <= 1.0);
        let neg = pcm24_le_to_f32(0x00, 0x00, 0x80);
        assert!((neg + 1.0).abs() < 1e-6);
    }
}
