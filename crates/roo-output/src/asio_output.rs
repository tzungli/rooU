use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(target_os = "windows")]
use std::sync::LazyLock;
#[cfg(target_os = "windows")]
use std::thread;
#[cfg(target_os = "windows")]
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

#[cfg(target_os = "windows")]
use std::ffi::c_void;
#[cfg(target_os = "windows")]
use crate::stream_source::{is_riff_wav_header, ByteFeedSource};
#[cfg(target_os = "windows")]
use windows::core::{GUID, HRESULT, Interface, PCWSTR};
#[cfg(target_os = "windows")]
use windows::Win32::System::Com::{
    CLSIDFromString, CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
    COINIT_APARTMENTTHREADED,
};
#[cfg(target_os = "windows")]
use windows::Win32::System::Registry::{
    RegCloseKey, RegEnumKeyExW, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_LOCAL_MACHINE,
    KEY_READ, REG_SZ,
};
#[cfg(target_os = "windows")]
use windows::Win32::System::Threading::{
    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_TIME_CRITICAL,
};
#[cfg(target_os = "windows")]
use windows::Win32::UI::WindowsAndMessaging::GetDesktopWindow;

/// Installed Windows ASIO driver metadata read from `HKLM\SOFTWARE\ASIO`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsioDriverInfo {
    /// COM CLSID string (e.g. `"{11943522-D565-11D2-854F-00A0C99F5D21}"`).
    pub id: String,
    /// Human-readable driver description.
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsioStartOptions {
    pub url: String,
    pub rate: u32,
    pub is_native_dsd: bool,
    #[serde(default, rename = "deviceId")]
    pub device_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsioState {
    pub busy: bool,
    pub rate: u32,
    pub is_native_dsd: bool,
    pub paused: bool,
}

pub struct AsioController {
    running: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    current_rate: Arc<Mutex<u32>>,
    current_native_dsd: Arc<AtomicBool>,
    stop_signal: Arc<AtomicBool>,
    underruns: Arc<AtomicU64>,
}

impl Default for AsioController {
    fn default() -> Self {
        Self::new()
    }
}

impl AsioController {
    pub fn new() -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            paused: Arc::new(AtomicBool::new(false)),
            current_rate: Arc::new(Mutex::new(0)),
            current_native_dsd: Arc::new(AtomicBool::new(false)),
            stop_signal: Arc::new(AtomicBool::new(false)),
            underruns: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn is_busy(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    pub fn state(&self) -> AsioState {
        AsioState {
            busy: self.running.load(Ordering::SeqCst),
            rate: *self.current_rate.lock().unwrap(),
            is_native_dsd: self.current_native_dsd.load(Ordering::SeqCst),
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

    pub fn stop(&self) {
        self.stop_signal.store(true, Ordering::SeqCst);
        #[cfg(target_os = "windows")]
        wait_for_asio_shutdown(120);
        self.running.store(false, Ordering::SeqCst);
        self.paused.store(false, Ordering::SeqCst);
        self.current_native_dsd.store(false, Ordering::SeqCst);
        *self.current_rate.lock().unwrap() = 0;
    }

    #[cfg(target_os = "windows")]
    pub fn start<F>(&self, opts: AsioStartOptions, emit_event: F) -> Result<(), String>
    where
        F: Fn(serde_json::Value) + Send + Sync + 'static,
    {
        self.stop();

        let drivers = list_asio_drivers();
        if drivers.is_empty() {
            return Err("未偵測到已安裝的 Windows ASIO 驅動程式 (HKLM\\SOFTWARE\\ASIO)".to_string());
        }
        let target_clsid = if opts.device_id.trim().is_empty() {
            drivers[0].id.clone()
        } else if let Some(found) = drivers.iter().find(|d| d.id.eq_ignore_ascii_case(opts.device_id.trim())) {
            found.id.clone()
        } else {
            opts.device_id.trim().to_string()
        };

        self.running.store(true, Ordering::SeqCst);
        self.paused.store(false, Ordering::SeqCst);
        self.current_native_dsd.store(opts.is_native_dsd, Ordering::SeqCst);
        self.stop_signal.store(false, Ordering::SeqCst);
        self.underruns.store(0, Ordering::SeqCst);
        *self.current_rate.lock().unwrap() = opts.rate;

        let running = self.running.clone();
        let paused = self.paused.clone();
        let stop_signal = self.stop_signal.clone();
        let underruns = self.underruns.clone();

        thread::spawn(move || {
            let res = run_asio_playback_loop(
                &opts,
                &target_clsid,
                &paused,
                &stop_signal,
                &underruns,
                &emit_event,
            );
            running.store(false, Ordering::SeqCst);
            if let Err(e) = res {
                emit_event(serde_json::json!({
                    "ev": "fail",
                    "code": "RP-ASIO-ERR",
                    "msg": e
                }));
            }
        });

        Ok(())
    }

    #[cfg(not(target_os = "windows"))]
    pub fn start<F>(&self, _opts: AsioStartOptions, _emit_event: F) -> Result<(), String>
    where
        F: Fn(serde_json::Value) + Send + Sync + 'static,
    {
        Err("ASIO 輸出僅支援 Windows 平台".to_string())
    }
}

// ---------- ASIO 2.3 Binary ABI Definitions (Steinberg ASIO SDK / Win64) ----------

const ASE_OK: i32 = 0;
const ASE_SUCCESS: i32 = 0x3f4847a0;
const K_ASIO_SET_IO_FORMAT: i32 = 0x23111961;
const K_ASIO_PCM_FORMAT: i32 = 0;
const K_ASIO_DSD_FORMAT: i32 = 1;

const ASIOST_INT16_LSB: i32 = 16;
const ASIOST_INT24_LSB: i32 = 17;
const ASIOST_INT32_LSB: i32 = 18;
const ASIOST_FLOAT32_LSB: i32 = 19;
const ASIOST_FLOAT64_LSB: i32 = 20;
const ASIOST_INT32_LSB16: i32 = 24;
const ASIOST_INT32_LSB24: i32 = 27;
const ASIOST_DSD_INT8_LSB1: i32 = 32;
const ASIOST_DSD_INT8_MSB1: i32 = 33;
const ASIOST_DSD_INT8_NER8: i32 = 40;

const DSD_SILENCE_BYTE: u8 = 0x69;

#[inline]
fn is_asio_ok(err: i32) -> bool {
    err == ASE_OK || err == ASE_SUCCESS
}

#[repr(C, packed(4))]
#[derive(Clone, Copy)]
struct AsioBufferInfo {
    is_input: i32,
    channel_num: i32,
    buffers: [*mut u8; 2],
}

#[repr(C, packed(4))]
#[derive(Clone, Copy)]
struct AsioChannelInfo {
    channel: i32,
    is_input: i32,
    is_active: i32,
    channel_group: i32,
    sample_type: i32,
    name: [u8; 32],
}

impl Default for AsioChannelInfo {
    fn default() -> Self {
        Self {
            channel: 0,
            is_input: 0,
            is_active: 0,
            channel_group: 0,
            sample_type: 0,
            name: [0; 32],
        }
    }
}

#[repr(C, packed(4))]
#[derive(Clone, Copy)]
struct AsioIoFormat {
    format_type: i32,
    future: [u8; 508],
}

impl Default for AsioIoFormat {
    fn default() -> Self {
        Self {
            format_type: 0,
            future: [0; 508],
        }
    }
}

#[cfg(target_os = "windows")]
#[repr(C, packed(4))]
struct AsioCallbacks {
    buffer_switch: extern "system" fn(i32, i32),
    sample_rate_did_change: extern "system" fn(f64),
    asio_message: extern "system" fn(i32, i32, *mut c_void, *mut f64) -> i32,
    buffer_switch_time_info: extern "system" fn(*mut c_void, i32, i32) -> *mut c_void,
}

#[cfg(target_os = "windows")]
#[repr(C)]
struct IAsioVtbl {
    query_interface: extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: extern "system" fn(*mut c_void) -> u32,
    release: extern "system" fn(*mut c_void) -> u32,
    init: extern "system" fn(*mut c_void, *mut c_void) -> i32,
    get_driver_name: extern "system" fn(*mut c_void, *mut u8),
    get_driver_version: extern "system" fn(*mut c_void) -> i32,
    get_error_message: extern "system" fn(*mut c_void, *mut u8),
    start: extern "system" fn(*mut c_void) -> i32,
    stop: extern "system" fn(*mut c_void) -> i32,
    get_channels: extern "system" fn(*mut c_void, *mut i32, *mut i32) -> i32,
    get_latencies: extern "system" fn(*mut c_void, *mut i32, *mut i32) -> i32,
    get_buffer_size: extern "system" fn(*mut c_void, *mut i32, *mut i32, *mut i32, *mut i32) -> i32,
    can_sample_rate: extern "system" fn(*mut c_void, f64) -> i32,
    get_sample_rate: extern "system" fn(*mut c_void, *mut f64) -> i32,
    set_sample_rate: extern "system" fn(*mut c_void, f64) -> i32,
    get_clock_sources: extern "system" fn(*mut c_void, *mut c_void, *mut i32) -> i32,
    set_clock_source: extern "system" fn(*mut c_void, i32) -> i32,
    get_sample_position: extern "system" fn(*mut c_void, *mut i64, *mut i64) -> i32,
    get_channel_info: extern "system" fn(*mut c_void, *mut AsioChannelInfo) -> i32,
    create_buffers: extern "system" fn(*mut c_void, *mut AsioBufferInfo, i32, i32, *const AsioCallbacks) -> i32,
    dispose_buffers: extern "system" fn(*mut c_void) -> i32,
    control_panel: extern "system" fn(*mut c_void) -> i32,
    future: extern "system" fn(*mut c_void, i32, *mut c_void) -> i32,
    output_ready: extern "system" fn(*mut c_void) -> i32,
}

#[inline]
fn is_dsd_sample_type(st: i32) -> bool {
    matches!(st, ASIOST_DSD_INT8_LSB1 | ASIOST_DSD_INT8_MSB1 | ASIOST_DSD_INT8_NER8)
}

#[inline]
fn dsf_split_blocks_into_lr(
    dsf_bytes: &[u8],
    msb_first: bool,
    left_fifo: &mut VecDeque<u8>,
    right_fifo: &mut VecDeque<u8>,
) {
    for block in dsf_bytes.chunks_exact(8192) {
        if msb_first {
            left_fifo.extend(block[..4096].iter().map(|&b| b.reverse_bits()));
            right_fifo.extend(block[4096..8192].iter().map(|&b| b.reverse_bits()));
        } else {
            left_fifo.extend(&block[..4096]);
            right_fifo.extend(&block[4096..8192]);
        }
    }
}

#[inline]
fn sign_extend_i24_le(bytes: &[u8]) -> i32 {
    let raw = (bytes[0] as u32) | ((bytes[1] as u32) << 8) | ((bytes[2] as u32) << 16);
    ((raw as i32) << 8) >> 8
}

#[inline]
unsafe fn write_pcm_sample(dst: *mut u8, idx: usize, sample_type: i32, val24: i32, le3: &[u8]) {
    match sample_type {
        ASIOST_INT32_LSB => {
            let v = (val24 << 8).to_le_bytes();
            std::ptr::copy_nonoverlapping(v.as_ptr(), dst.add(idx * 4), 4);
        }
        ASIOST_INT32_LSB24 => {
            let v = val24.to_le_bytes();
            std::ptr::copy_nonoverlapping(v.as_ptr(), dst.add(idx * 4), 4);
        }
        ASIOST_INT32_LSB16 => {
            let v = (val24 >> 8).to_le_bytes();
            std::ptr::copy_nonoverlapping(v.as_ptr(), dst.add(idx * 4), 4);
        }
        ASIOST_INT24_LSB => {
            std::ptr::copy_nonoverlapping(le3.as_ptr(), dst.add(idx * 3), 3);
        }
        ASIOST_INT16_LSB => {
            let v = ((val24 >> 8) as i16).to_le_bytes();
            std::ptr::copy_nonoverlapping(v.as_ptr(), dst.add(idx * 2), 2);
        }
        ASIOST_FLOAT32_LSB => {
            let v = ((val24 as f32) / 8_388_608.0).to_le_bytes();
            std::ptr::copy_nonoverlapping(v.as_ptr(), dst.add(idx * 4), 4);
        }
        ASIOST_FLOAT64_LSB => {
            let v = ((val24 as f64) / 8_388_608.0).to_le_bytes();
            std::ptr::copy_nonoverlapping(v.as_ptr(), dst.add(idx * 8), 8);
        }
        _ => {
            let v = (val24 << 8).to_le_bytes();
            std::ptr::copy_nonoverlapping(v.as_ptr(), dst.add(idx * 4), 4);
        }
    }
}

#[inline]
fn pcm_bytes_per_sample(sample_type: i32) -> usize {
    match sample_type {
        ASIOST_INT16_LSB => 2,
        ASIOST_INT24_LSB => 3,
        ASIOST_FLOAT64_LSB => 8,
        _ => 4,
    }
}

// ---------- Windows Registry Driver Enumeration ----------

#[cfg(target_os = "windows")]
unsafe fn read_reg_sz(hkey: HKEY, value_name: PCWSTR) -> Option<String> {
    let mut reg_type = 0u32;
    let mut byte_len = 0u32;
    let status = RegQueryValueExW(
        hkey,
        value_name,
        None,
        Some(&mut reg_type as *mut u32 as *mut _),
        None,
        Some(&mut byte_len),
    );
    if status.is_err() || reg_type != REG_SZ.0 || byte_len == 0 {
        return None;
    }
    let word_len = (byte_len as usize).div_ceil(2);
    let mut buf = vec![0u16; word_len];
    let status2 = RegQueryValueExW(
        hkey,
        value_name,
        None,
        None,
        Some(buf.as_mut_ptr() as *mut u8),
        Some(&mut byte_len),
    );
    if status2.is_err() {
        return None;
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let s = String::from_utf16_lossy(&buf[..end]).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

/// Enumerate installed 64-bit Windows ASIO drivers from `HKLM\SOFTWARE\ASIO`.
#[cfg(target_os = "windows")]
pub fn list_asio_drivers() -> Vec<AsioDriverInfo> {
    let mut drivers = Vec::new();
    unsafe {
        let root_name: Vec<u16> = "SOFTWARE\\ASIO\0".encode_utf16().collect();
        let mut h_asio = HKEY::default();
        if RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            PCWSTR(root_name.as_ptr()),
            0,
            KEY_READ,
            &mut h_asio,
        )
        .is_err()
        {
            return drivers;
        }

        let mut idx = 0u32;
        loop {
            let mut sub_buf = [0u16; 256];
            let mut sub_len = sub_buf.len() as u32;
            let enum_res = RegEnumKeyExW(
                h_asio,
                idx,
                windows::core::PWSTR(sub_buf.as_mut_ptr()),
                &mut sub_len,
                None,
                windows::core::PWSTR::null(),
                None,
                None,
            );
            if enum_res.is_err() {
                break;
            }
            idx += 1;
            let subkey_name = String::from_utf16_lossy(&sub_buf[..sub_len as usize]);
            let sub_wide: Vec<u16> = subkey_name.encode_utf16().chain(std::iter::once(0)).collect();
            let mut h_drv = HKEY::default();
            if RegOpenKeyExW(
                h_asio,
                PCWSTR(sub_wide.as_ptr()),
                0,
                KEY_READ,
                &mut h_drv,
            )
            .is_ok()
            {
                let clsid_key: Vec<u16> = "CLSID\0".encode_utf16().collect();
                if let Some(clsid) = read_reg_sz(h_drv, PCWSTR(clsid_key.as_ptr())) {
                    let desc_key: Vec<u16> = "Description\0".encode_utf16().collect();
                    let desc = read_reg_sz(h_drv, PCWSTR(desc_key.as_ptr()))
                        .unwrap_or_else(|| subkey_name.clone());
                    drivers.push(AsioDriverInfo { id: clsid, name: desc });
                }
                let _ = RegCloseKey(h_drv);
            }
        }
        let _ = RegCloseKey(h_asio);
    }
    drivers.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    drivers
}

#[cfg(not(target_os = "windows"))]
pub fn list_asio_drivers() -> Vec<AsioDriverInfo> {
    Vec::new()
}

// ---------- Active ASIO Callback Dispatcher (Windows) ----------

#[cfg(target_os = "windows")]
struct AsioAudioBuffers {
    left_dsd: VecDeque<u8>,
    right_dsd: VecDeque<u8>,
    pcm_fifo: VecDeque<u8>,
    eof: bool,
    scratch_pcm: Vec<u8>,
}

#[cfg(target_os = "windows")]
struct AsioRtState {
    asio_ptr: usize,
    vtbl_ptr: usize,
    active: AtomicBool,
    stop_signal: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    underruns: Arc<AtomicU64>,
    is_native_dsd: bool,
    sample_type: i32,
    buf_samples: usize,
    buf_bytes_dsd: usize,
    left_bufs: [usize; 2],
    right_bufs: [usize; 2],
    played_units: AtomicU64, // DSD bits (at dsd_rate) or PCM frames (at pcm_rate)
    audio: Mutex<AsioAudioBuffers>,
}

#[cfg(target_os = "windows")]
static ACTIVE_ASIO: LazyLock<Mutex<Option<Arc<AsioRtState>>>> = LazyLock::new(|| Mutex::new(None));

#[cfg(target_os = "windows")]
fn wait_for_asio_shutdown(timeout_ms: u64) {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        let active = ACTIVE_ASIO
            .try_lock()
            .ok()
            .and_then(|g| g.as_ref().map(|s| s.active.load(Ordering::Acquire)))
            .unwrap_or(false);
        if !active || Instant::now() >= deadline {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
}

#[cfg(target_os = "windows")]
extern "system" fn asio_buffer_switch(double_buf_idx: i32, _direct_process: i32) {
    let state_opt = ACTIVE_ASIO
        .try_lock()
        .ok()
        .and_then(|g| g.as_ref().cloned());
    let Some(state) = state_opt else {
        return;
    };
    if !state.active.load(Ordering::Acquire) {
        return;
    }

    let idx = if double_buf_idx == 0 { 0 } else { 1 };
    let dst_l = state.left_bufs[idx] as *mut u8;
    let dst_r = state.right_bufs[idx] as *mut u8;
    if dst_l.is_null() || dst_r.is_null() {
        return;
    }

    let is_paused = state.paused.load(Ordering::Relaxed) || state.stop_signal.load(Ordering::Relaxed);

    unsafe {
        if state.is_native_dsd {
            let need = state.buf_bytes_dsd;
            let mut filled = false;
            if !is_paused {
                if let Ok(mut guard) = state.audio.try_lock() {
                    if guard.left_dsd.len() >= need && guard.right_dsd.len() >= need {
                        let (l1, l2) = guard.left_dsd.as_slices();
                        let fl = need.min(l1.len());
                        std::ptr::copy_nonoverlapping(l1.as_ptr(), dst_l, fl);
                        if need > fl {
                            std::ptr::copy_nonoverlapping(l2.as_ptr(), dst_l.add(fl), need - fl);
                        }
                        guard.left_dsd.drain(..need);

                        let (r1, r2) = guard.right_dsd.as_slices();
                        let fr = need.min(r1.len());
                        std::ptr::copy_nonoverlapping(r1.as_ptr(), dst_r, fr);
                        if need > fr {
                            std::ptr::copy_nonoverlapping(r2.as_ptr(), dst_r.add(fr), need - fr);
                        }
                        guard.right_dsd.drain(..need);

                        filled = true;
                        state
                            .played_units
                            .fetch_add((need as u64) * 8, Ordering::Relaxed);
                    } else if !guard.eof {
                        state.underruns.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    state.underruns.fetch_add(1, Ordering::Relaxed);
                }
            }
            if !filled {
                std::ptr::write_bytes(dst_l, DSD_SILENCE_BYTE, need);
                std::ptr::write_bytes(dst_r, DSD_SILENCE_BYTE, need);
            }
        } else {
            let frames = state.buf_samples;
            let need_bytes = frames * 6;
            let mut filled = false;
            if !is_paused {
                if let Ok(mut guard) = state.audio.try_lock() {
                    if guard.pcm_fifo.len() >= need_bytes {
                        let mut tmp = std::mem::take(&mut guard.scratch_pcm);
                        tmp.clear();
                        tmp.resize(need_bytes, 0);
                        let (s1, s2) = guard.pcm_fifo.as_slices();
                        let f = need_bytes.min(s1.len());
                        tmp[..f].copy_from_slice(&s1[..f]);
                        if need_bytes > f {
                            tmp[f..need_bytes].copy_from_slice(&s2[..need_bytes - f]);
                        }
                        guard.pcm_fifo.drain(..need_bytes);
                        drop(guard);

                        for frame in 0..frames {
                            let off = frame * 6;
                            let l24 = sign_extend_i24_le(&tmp[off..off + 3]);
                            let r24 = sign_extend_i24_le(&tmp[off + 3..off + 6]);
                            write_pcm_sample(dst_l, frame, state.sample_type, l24, &tmp[off..off + 3]);
                            write_pcm_sample(dst_r, frame, state.sample_type, r24, &tmp[off + 3..off + 6]);
                        }
                        if let Ok(mut g2) = state.audio.try_lock() {
                            g2.scratch_pcm = tmp;
                        }
                        filled = true;
                        state.played_units.fetch_add(frames as u64, Ordering::Relaxed);
                    } else if !guard.eof {
                        state.underruns.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    state.underruns.fetch_add(1, Ordering::Relaxed);
                }
            }
            if !filled {
                let bps = pcm_bytes_per_sample(state.sample_type);
                std::ptr::write_bytes(dst_l, 0, frames * bps);
                std::ptr::write_bytes(dst_r, 0, frames * bps);
            }
        }

        if state.active.load(Ordering::Acquire) {
            let vtbl = &*(state.vtbl_ptr as *const IAsioVtbl);
            let _ = (vtbl.output_ready)(state.asio_ptr as *mut c_void);
        }
    }
}

#[cfg(target_os = "windows")]
extern "system" fn asio_sample_rate_did_change(_s_rate: f64) {}

#[cfg(target_os = "windows")]
extern "system" fn asio_message(selector: i32, value: i32, _message: *mut c_void, _opt: *mut f64) -> i32 {
    match selector {
        1 => {
            // kAsioSelectorSupported
            if matches!(value, 1..=6) {
                1
            } else {
                0
            }
        }
        2 => 2, // kAsioEngineVersion -> 2
        3 | 4 => {
            // kAsioResetRequest / kAsioBufferSizeChange
            if let Ok(g) = ACTIVE_ASIO.try_lock() {
                if let Some(st) = g.as_ref() {
                    st.stop_signal.store(true, Ordering::SeqCst);
                }
            }
            1
        }
        5 | 6 => 1, // kAsioResyncRequest / kAsioLatenciesChanged
        _ => 0,
    }
}

#[cfg(target_os = "windows")]
extern "system" fn asio_buffer_switch_time_info(
    params: *mut c_void,
    double_buf_idx: i32,
    direct_process: i32,
) -> *mut c_void {
    asio_buffer_switch(double_buf_idx, direct_process);
    params
}

#[cfg(target_os = "windows")]
static ASIO_CALLBACKS: AsioCallbacks = AsioCallbacks {
    buffer_switch: asio_buffer_switch,
    sample_rate_did_change: asio_sample_rate_did_change,
    asio_message,
    buffer_switch_time_info: asio_buffer_switch_time_info,
};

#[cfg(target_os = "windows")]
fn read_asio_error_msg(asio_ptr: *mut c_void, vtbl: &IAsioVtbl) -> String {
    let mut msg_buf = [0u8; 256];
    (vtbl.get_error_message)(asio_ptr, msg_buf.as_mut_ptr());
    let nul = msg_buf.iter().position(|&b| b == 0).unwrap_or(msg_buf.len());
    String::from_utf8_lossy(&msg_buf[..nul]).trim().to_string()
}

#[cfg(target_os = "windows")]
fn run_asio_playback_loop<F>(
    opts: &AsioStartOptions,
    clsid_str: &str,
    paused: &Arc<AtomicBool>,
    stop_signal: &Arc<AtomicBool>,
    underruns: &Arc<AtomicU64>,
    emit_event: &F,
) -> Result<(), String>
where
    F: Fn(serde_json::Value) + Send + Sync + 'static,
{
    unsafe {
        let com_hr = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        let com_ok = com_hr.is_ok();
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);

        struct ComGuard(bool);
        impl Drop for ComGuard {
            fn drop(&mut self) {
                if self.0 {
                    unsafe { CoUninitialize() };
                }
            }
        }
        let _com_guard = ComGuard(com_ok);

        let clsid_wide: Vec<u16> = clsid_str.encode_utf16().chain(std::iter::once(0)).collect();
        let clsid = CLSIDFromString(PCWSTR(clsid_wide.as_ptr()))
            .map_err(|e| format!("ASIO CLSID 無效 ({}): {}", clsid_str, e))?;

        let unk: windows::core::IUnknown = CoCreateInstance(&clsid, None, CLSCTX_INPROC_SERVER)
            .map_err(|e| format!("無法載入 ASIO 驅動程式 ({}): {}", clsid_str, e))?;
        let mut asio_ptr: *mut c_void = std::ptr::null_mut();
        let qi_hr = unk.query(&clsid, &mut asio_ptr);
        drop(unk);
        if qi_hr.is_err() || asio_ptr.is_null() {
            return Err(format!("ASIO QueryInterface 失敗 ({}): {:?}", clsid_str, qi_hr));
        }

        let vtbl_ptr = *(asio_ptr as *const *const IAsioVtbl);
        let vtbl = &*vtbl_ptr;

        struct AsioInstanceGuard {
            ptr: *mut c_void,
            vtbl: *const IAsioVtbl,
            started: bool,
            buffers_created: bool,
        }
        impl Drop for AsioInstanceGuard {
            fn drop(&mut self) {
                if let Ok(mut g) = ACTIVE_ASIO.lock() {
                    if let Some(st) = g.take() {
                        st.active.store(false, Ordering::Release);
                    }
                }
                std::thread::sleep(Duration::from_millis(30));
                unsafe {
                    let v = &*self.vtbl;
                    if self.started {
                        let _ = (v.stop)(self.ptr);
                    }
                    if self.buffers_created {
                        let _ = (v.dispose_buffers)(self.ptr);
                    }
                    let _ = (v.release)(self.ptr);
                }
            }
        }

        let mut guard = AsioInstanceGuard {
            ptr: asio_ptr,
            vtbl: vtbl_ptr,
            started: false,
            buffers_created: false,
        };

        let hwnd = GetDesktopWindow().0;
        if (vtbl.init)(asio_ptr, hwnd) == 0 {
            let drv_err = read_asio_error_msg(asio_ptr, vtbl);
            return Err(format!(
                "ASIO 驅動初始化失敗{}",
                if drv_err.is_empty() { String::new() } else { format!(": {}", drv_err) }
            ));
        }

        let mut io_fmt = AsioIoFormat {
            format_type: if opts.is_native_dsd { K_ASIO_DSD_FORMAT } else { K_ASIO_PCM_FORMAT },
            future: [0; 508],
        };
        let fmt_err = (vtbl.future)(asio_ptr, K_ASIO_SET_IO_FORMAT, &mut io_fmt as *mut _ as *mut c_void);
        if opts.is_native_dsd && !is_asio_ok(fmt_err) {
            tracing::warn!("ASIO future(kAsioSetIoFormat=DSD) returned {}", fmt_err);
        }

        let target_rate_f64 = opts.rate as f64;
        let sr_err = (vtbl.set_sample_rate)(asio_ptr, target_rate_f64);
        if !is_asio_ok(sr_err) {
            return Err(format!(
                "ASIO 驅動拒絕取樣率 {} Hz (ASIOError={})",
                opts.rate, sr_err
            ));
        }

        let mut in_ch = 0i32;
        let mut out_ch = 0i32;
        let ch_err = (vtbl.get_channels)(asio_ptr, &mut in_ch, &mut out_ch);
        if !is_asio_ok(ch_err) || out_ch < 2 {
            return Err(format!(
                "ASIO 輸出聲道不足 (out_ch={}, err={})",
                out_ch, ch_err
            ));
        }

        let mut min_sz = 0i32;
        let mut max_sz = 0i32;
        let mut pref_sz = 0i32;
        let mut gran = 0i32;
        let bs_err = (vtbl.get_buffer_size)(asio_ptr, &mut min_sz, &mut max_sz, &mut pref_sz, &mut gran);
        if !is_asio_ok(bs_err) {
            return Err(format!("ASIO getBufferSize 失敗 (err={})", bs_err));
        }
        let raw_pref = if pref_sz > 0 { pref_sz } else { 2048 };
        let clamped_sz = raw_pref.clamp(min_sz.max(64), max_sz.max(min_sz.max(64))) as usize;
        let buf_samples = if opts.is_native_dsd {
            ((clamped_sz / 8) * 8).max(64)
        } else {
            clamped_sz
        };

        let mut buf_infos = [
            AsioBufferInfo {
                is_input: 0,
                channel_num: 0,
                buffers: [std::ptr::null_mut(), std::ptr::null_mut()],
            },
            AsioBufferInfo {
                is_input: 0,
                channel_num: 1,
                buffers: [std::ptr::null_mut(), std::ptr::null_mut()],
            },
        ];

        let cb_err = (vtbl.create_buffers)(
            asio_ptr,
            buf_infos.as_mut_ptr(),
            2,
            buf_samples as i32,
            &ASIO_CALLBACKS as *const AsioCallbacks,
        );
        if !is_asio_ok(cb_err) {
            let drv_err = read_asio_error_msg(asio_ptr, vtbl);
            return Err(format!(
                "ASIO createBuffers 失敗 (err={}, buf={}): {}",
                cb_err, buf_samples, drv_err
            ));
        }
        guard.buffers_created = true;

        let mut ch_info = AsioChannelInfo {
            channel: 0,
            is_input: 0,
            ..Default::default()
        };
        let ci_err = (vtbl.get_channel_info)(asio_ptr, &mut ch_info);
        if !is_asio_ok(ci_err) {
            return Err(format!("ASIO getChannelInfo 失敗 (err={})", ci_err));
        }
        let sample_type = ch_info.sample_type;

        if opts.is_native_dsd && !is_dsd_sample_type(sample_type) {
            return Err(format!(
                "所選 ASIO 驅動不支援 Native DSD（目前進入 PCM sample_type={}）；請改選 DSD64 (DoP) 或更換支援 DSD 的 ASIO 驅動",
                sample_type
            ));
        }

        let msb_first = sample_type == ASIOST_DSD_INT8_MSB1;
        let buf_bytes_dsd = buf_samples / 8;

        // Pre-fill hardware buffers with DSD idle (0x69) or PCM silence before starting
        for bi in 0..2 {
            for db in 0..2 {
                let p = buf_infos[bi].buffers[db];
                if !p.is_null() {
                    if opts.is_native_dsd {
                        std::ptr::write_bytes(p, DSD_SILENCE_BYTE, buf_bytes_dsd);
                    } else {
                        let bps = pcm_bytes_per_sample(sample_type);
                        std::ptr::write_bytes(p, 0, buf_samples * bps);
                    }
                }
            }
        }

        let rt_state = Arc::new(AsioRtState {
            asio_ptr: asio_ptr as usize,
            vtbl_ptr: vtbl_ptr as usize,
            active: AtomicBool::new(true),
            stop_signal: Arc::clone(stop_signal),
            paused: Arc::clone(paused),
            underruns: Arc::clone(underruns),
            is_native_dsd: opts.is_native_dsd,
            sample_type,
            buf_samples,
            buf_bytes_dsd,
            left_bufs: [buf_infos[0].buffers[0] as usize, buf_infos[0].buffers[1] as usize],
            right_bufs: [buf_infos[1].buffers[0] as usize, buf_infos[1].buffers[1] as usize],
            played_units: AtomicU64::new(0),
            audio: Mutex::new(AsioAudioBuffers {
                left_dsd: VecDeque::with_capacity(256 * 1024),
                right_dsd: VecDeque::with_capacity(256 * 1024),
                pcm_fifo: VecDeque::with_capacity(512 * 1024),
                eof: false,
                scratch_pcm: Vec::with_capacity(buf_samples * 6),
            }),
        });

        let mut source = ByteFeedSource::open(&opts.url, 0)?;

        // Wait for initial pre-buffer before starting ASIO clock/DMA to avoid startup clicks
        let mut need_hdr = true;
        let mut leftover_dsf = Vec::<u8>::with_capacity(8192);
        let mut chunk = vec![0u8; 65_536];
        let min_prebuf_dsd = (opts.rate as usize / 8).div_ceil(16).max(buf_bytes_dsd * 4);
        let min_prebuf_pcm = (opts.rate as usize * 6 / 16).max(buf_samples * 6 * 3);

        let prebuf_deadline = Instant::now() + Duration::from_secs(6);
        loop {
            if stop_signal.load(Ordering::SeqCst) {
                return Ok(());
            }
            if need_hdr {
                let mut hdr = [0u8; 44];
                let mut got = 0usize;
                while got < 44 && !stop_signal.load(Ordering::SeqCst) {
                    match source.read_at(got as u64, &mut hdr[got..], stop_signal) {
                        Ok(0) => break,
                        Ok(n) => got += n,
                        Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted || e.kind() == std::io::ErrorKind::WouldBlock => {
                            if Instant::now() >= prebuf_deadline {
                                break;
                            }
                            continue;
                        }
                        Err(e) => return Err(format!("讀取音訊串流檔頭失敗: {}", e)),
                    }
                }
                need_hdr = false;
                if got > 0 && !(got == 44 && is_riff_wav_header(&hdr)) {
                    let mut guard = rt_state.audio.lock().unwrap();
                    let a = &mut *guard;
                    if opts.is_native_dsd {
                        leftover_dsf.extend_from_slice(&hdr[..got]);
                    } else {
                        a.pcm_fifo.extend(&hdr[..got]);
                    }
                } else if got == 0 {
                    rt_state.audio.lock().unwrap().eof = true;
                    break;
                }
            }

            match source.read_at(0, &mut chunk, stop_signal) {
                Ok(0) => {
                    rt_state.audio.lock().unwrap().eof = true;
                    break;
                }
                Ok(n) => {
                    let mut guard = rt_state.audio.lock().unwrap();
                    let a = &mut *guard;
                    if opts.is_native_dsd {
                        leftover_dsf.extend_from_slice(&chunk[..n]);
                        let aligned = (leftover_dsf.len() / 8192) * 8192;
                        if aligned > 0 {
                            dsf_split_blocks_into_lr(
                                &leftover_dsf[..aligned],
                                msb_first,
                                &mut a.left_dsd,
                                &mut a.right_dsd,
                            );
                            leftover_dsf.drain(..aligned);
                        }
                        if a.left_dsd.len() >= min_prebuf_dsd {
                            break;
                        }
                    } else {
                        a.pcm_fifo.extend(&chunk[..n]);
                        if a.pcm_fifo.len() >= min_prebuf_pcm {
                            break;
                        }
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted || e.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= prebuf_deadline {
                        break;
                    }
                }
                Err(e) => return Err(format!("預緩衝音訊串流失敗: {}", e)),
            }
        }

        if stop_signal.load(Ordering::SeqCst) {
            return Ok(());
        }

        *ACTIVE_ASIO.lock().unwrap() = Some(Arc::clone(&rt_state));
        let start_err = (vtbl.start)(asio_ptr);
        if !is_asio_ok(start_err) {
            let drv_err = read_asio_error_msg(asio_ptr, vtbl);
            return Err(format!(
                "ASIO start() 失敗 (err={}): {}",
                start_err, drv_err
            ));
        }
        guard.started = true;

        emit_event(serde_json::json!({
            "ev": "ready",
            "rate": opts.rate,
            "nativeDsd": opts.is_native_dsd,
            "sampleType": sample_type,
            "bufferSamples": buf_samples
        }));

        let max_fifo_dsd = (opts.rate as usize / 8).div_ceil(4).max(256 * 1024);
        let max_fifo_pcm = (opts.rate as usize * 6 / 4).max(512 * 1024);
        let mut last_pos_emit = Instant::now();
        let mut eof_reached = rt_state.audio.lock().unwrap().eof;

        while !stop_signal.load(Ordering::SeqCst) {
            let (cur_len, buf_ms) = {
                let a = rt_state.audio.lock().unwrap();
                if opts.is_native_dsd {
                    let len = a.left_dsd.len();
                    let ms = ((len as u64 * 8 * 1000) / (opts.rate as u64).max(1)) as u32;
                    (len, ms)
                } else {
                    let len = a.pcm_fifo.len();
                    let bps = (opts.rate as u64 * 6).max(1);
                    let ms = ((len as u64 * 1000) / bps) as u32;
                    (len, ms)
                }
            };
            source.report_consumer_buffer_ms(buf_ms);

            if last_pos_emit.elapsed() >= Duration::from_millis(200) {
                last_pos_emit = Instant::now();
                let played = rt_state.played_units.load(Ordering::Relaxed);
                let sec = played as f64 / (opts.rate as f64).max(1.0);
                emit_event(serde_json::json!({
                    "ev": "pos",
                    "sec": sec,
                    "underruns": underruns.load(Ordering::Relaxed)
                }));
            }

            if eof_reached {
                let empty = {
                    let a = rt_state.audio.lock().unwrap();
                    if opts.is_native_dsd {
                        a.left_dsd.len() < buf_bytes_dsd
                    } else {
                        a.pcm_fifo.len() < buf_samples * 6
                    }
                };
                if empty {
                    thread::sleep(Duration::from_millis(40));
                    emit_event(serde_json::json!({ "ev": "eof" }));
                    break;
                }
                thread::sleep(Duration::from_millis(20));
                continue;
            }

            let max_len = if opts.is_native_dsd { max_fifo_dsd } else { max_fifo_pcm };
            if cur_len >= max_len {
                thread::sleep(Duration::from_millis(12));
                continue;
            }

            match source.read_at(0, &mut chunk, stop_signal) {
                Ok(0) => {
                    rt_state.audio.lock().unwrap().eof = true;
                    eof_reached = true;
                }
                Ok(n) => {
                    let mut guard = rt_state.audio.lock().unwrap();
                    let a = &mut *guard;
                    if opts.is_native_dsd {
                        leftover_dsf.extend_from_slice(&chunk[..n]);
                        let aligned = (leftover_dsf.len() / 8192) * 8192;
                        if aligned > 0 {
                            dsf_split_blocks_into_lr(
                                &leftover_dsf[..aligned],
                                msb_first,
                                &mut a.left_dsd,
                                &mut a.right_dsd,
                            );
                            leftover_dsf.drain(..aligned);
                        }
                    } else {
                        a.pcm_fifo.extend(&chunk[..n]);
                    }
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted || e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(format!("讀取 ASIO 音訊串流失敗: {}", e)),
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_asio_abi_struct_sizes() {
        assert_eq!(std::mem::size_of::<AsioBufferInfo>(), 24);
        assert_eq!(std::mem::size_of::<AsioChannelInfo>(), 52);
        assert_eq!(std::mem::size_of::<AsioIoFormat>(), 512);
        #[cfg(target_os = "windows")]
        assert_eq!(std::mem::size_of::<AsioCallbacks>(), 32);
    }

    #[test]
    fn test_dsf_split_blocks_lsb_and_msb_reversal() {
        let mut dsf_block = vec![0u8; 8192];
        dsf_block[0] = 0b1011_0001;
        dsf_block[4096] = 0b0100_1110;

        let mut l_lsb = VecDeque::new();
        let mut r_lsb = VecDeque::new();
        dsf_split_blocks_into_lr(&dsf_block, false, &mut l_lsb, &mut r_lsb);
        assert_eq!(l_lsb.len(), 4096);
        assert_eq!(r_lsb.len(), 4096);
        assert_eq!(l_lsb[0], 0b1011_0001);
        assert_eq!(r_lsb[0], 0b0100_1110);

        let mut l_msb = VecDeque::new();
        let mut r_msb = VecDeque::new();
        dsf_split_blocks_into_lr(&dsf_block, true, &mut l_msb, &mut r_msb);
        assert_eq!(l_msb[0], 0b1011_0001u8.reverse_bits());
        assert_eq!(r_msb[0], 0b0100_1110u8.reverse_bits());
    }

    #[test]
    fn test_sign_extend_and_pcm_write_variants() {
        // -1 in 24-bit LE: [0xFF, 0xFF, 0xFF]
        assert_eq!(sign_extend_i24_le(&[0xFF, 0xFF, 0xFF]), -1);
        // +0x123456
        let le = [0x56u8, 0x34, 0x12];
        let val = sign_extend_i24_le(&le);
        assert_eq!(val, 0x123456);

        let mut out32 = [0u8; 4];
        unsafe {
            write_pcm_sample(out32.as_mut_ptr(), 0, ASIOST_INT32_LSB, val, &le);
        }
        assert_eq!(i32::from_le_bytes(out32), 0x12345600);

        let mut out32_lsb24 = [0u8; 4];
        unsafe {
            write_pcm_sample(out32_lsb24.as_mut_ptr(), 0, ASIOST_INT32_LSB24, val, &le);
        }
        assert_eq!(i32::from_le_bytes(out32_lsb24), 0x00123456);
    }

    #[test]
    fn test_list_asio_drivers_smoke() {
        let drivers = list_asio_drivers();
        for d in &drivers {
            println!("Detected ASIO driver: {} -> {}", d.name, d.id);
            assert!(!d.id.is_empty());
        }
    }
}
