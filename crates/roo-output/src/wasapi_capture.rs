use std::collections::{HashMap, HashSet};
use std::net::UdpSocket;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
pub use roo_dsp::StreamingHermiteResampler;
use roo_dsp::{DitherType, RealtimeDspConfig, RealtimeDspPipeline, StereoPcmDitherer, StreamingSincResampler};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

#[cfg(target_os = "windows")]
use windows::core::{Interface, PROPVARIANT};
#[cfg(target_os = "windows")]
use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
#[cfg(target_os = "windows")]
use windows::Win32::Foundation::{CloseHandle, HANDLE};
#[cfg(target_os = "windows")]
use windows::Win32::Media::Audio::Endpoints::IAudioEndpointVolume;
#[cfg(target_os = "windows")]
use windows::Win32::Media::Audio::{
    eCapture, eConsole, eRender, ActivateAudioInterfaceAsync, IActivateAudioInterfaceAsyncOperation,
    IActivateAudioInterfaceCompletionHandler, IActivateAudioInterfaceCompletionHandler_Impl,
    IAudioCaptureClient, IAudioClient, IAudioSessionControl2, IAudioSessionManager2, IMMDevice,
    IMMDeviceEnumerator, MMDeviceEnumerator, AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
    AUDCLNT_STREAMFLAGS_LOOPBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
    AUDIOCLIENT_ACTIVATION_PARAMS, AUDIOCLIENT_ACTIVATION_PARAMS_0,
    AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK, AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS,
    DEVICE_STATE_ACTIVE, PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
    VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
};
#[cfg(target_os = "windows")]
use windows::Win32::System::Com::StructuredStorage::PropVariantClear;
#[cfg(target_os = "windows")]
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CLSCTX_ALL, COINIT_MULTITHREADED, STGM_READ,
};
#[cfg(target_os = "windows")]
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS,
};
#[cfg(target_os = "windows")]
use windows::Win32::System::Threading::{
    CreateEventW, GetCurrentProcessId, GetCurrentThread, SetEvent, SetThreadPriority,
    WaitForSingleObject, THREAD_PRIORITY_TIME_CRITICAL,
};
#[cfg(target_os = "windows")]
use windows::Win32::System::Variant::VT_BLOB;
#[cfg(target_os = "windows")]
use windows::Win32::UI::Shell::PropertiesSystem::IPropertyStore;

#[cfg(target_os = "windows")]
use crate::probe::{KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, KSDATAFORMAT_SUBTYPE_PCM};

pub const PROCESS_LOOPBACK_PREFIX: &str = "process:";

#[inline]
pub fn parse_process_loopback_pid(device_id: &str) -> Option<u32> {
    device_id
        .strip_prefix(PROCESS_LOOPBACK_PREFIX)
        .and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&pid| pid != 0)
}

#[inline]
pub fn is_process_loopback_id(device_id: &str) -> bool {
    parse_process_loopback_pid(device_id).is_some()
}

/// Walk parent PIDs while parent shares the same executable name (handles multi-process
/// apps such as Chrome/Edge/Spotify/TIDAL/Electron so `INCLUDE_TARGET_PROCESS_TREE`
/// captures all audio child processes).
pub(crate) fn resolve_root_pid(pid: u32, proc_map: &HashMap<u32, (u32, String)>) -> u32 {
    let Some((_, base_name)) = proc_map.get(&pid) else {
        return pid;
    };
    let mut cur = pid;
    let mut steps = 0usize;
    while steps < 16 {
        steps += 1;
        let Some(&(ppid, _)) = proc_map.get(&cur) else {
            break;
        };
        if ppid == 0 || ppid == cur {
            break;
        }
        let Some((_, parent_name)) = proc_map.get(&ppid) else {
            break;
        };
        if !parent_name.eq_ignore_ascii_case(base_name) {
            break;
        }
        cur = ppid;
    }
    cur
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureAudioDevice {
    pub id: String,
    pub name: String,
    pub is_default: bool,
    pub is_loopback: bool,
    pub sample_rate: u32,
    pub channels: u16,
    pub bits: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioCaptureDspConfig {
    pub enabled: bool,
    pub target_rate: u32,
    pub filter_name: String,
    pub headroom_db: f64,
    pub dsd_mode: String,
    pub dsd_order: u8,
}

impl Default for AudioCaptureDspConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            target_rate: 48000,
            filter_name: "gauss".to_string(),
            headroom_db: -3.0,
            dsd_mode: String::new(),
            dsd_order: 5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioCaptureStatus {
    pub running: bool,
    pub streaming: bool,
    pub device_id: String,
    pub device_name: String,
    pub is_loopback: bool,
    pub input_rate: u32,
    pub output_rate: u32,
    pub dsd_mode: String,
    pub dsd_rate: u32,
    pub stream_id: u64,
    pub local_ip: String,
}

impl Default for AudioCaptureStatus {
    fn default() -> Self {
        Self {
            running: false,
            streaming: false,
            device_id: String::new(),
            device_name: String::new(),
            is_loopback: false,
            input_rate: 48000,
            output_rate: 48000,
            dsd_mode: String::new(),
            dsd_rate: 0,
            stream_id: 0,
            local_ip: String::new(),
        }
    }
}

fn detect_local_lan_ip() -> String {
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
        if sock.connect("192.168.1.1:80").is_ok() || sock.connect("8.8.8.8:80").is_ok() {
            if let Ok(addr) = sock.local_addr() {
                let ip = addr.ip().to_string();
                if !ip.starts_with("127.") {
                    return ip;
                }
            }
        }
    }
    "127.0.0.1".to_string()
}

/// Resamples arbitrary input sample rate to 44.1 kHz interleaved `i16` stereo for AirPlay RAOP
/// using a 256-tap Kaiser-Sinc resampler and 16-bit Shibata 9-tap psychoacoustic noise-shaped dither.
pub struct AirPlay44kResampler {
    inner: StreamingSincResampler,
    dither: StereoPcmDitherer,
    buf_l: Vec<f64>,
    buf_r: Vec<f64>,
}

impl AirPlay44kResampler {
    pub fn new(input_rate: u32) -> Self {
        Self {
            inner: StreamingSincResampler::new(input_rate, 44100),
            dither: StereoPcmDitherer::with_sample_rate(44_100.0),
            buf_l: Vec::with_capacity(2048),
            buf_r: Vec::with_capacity(2048),
        }
    }

    pub fn input_rate(&self) -> u32 {
        self.inner.in_rate()
    }

    pub fn process(&mut self, in_l: &[f64], in_r: &[f64], gain: f64) -> Vec<i16> {
        let n = in_l.len().min(in_r.len());
        if n == 0 {
            return Vec::new();
        }
        self.buf_l.clear();
        self.buf_r.clear();
        self.inner.process(&in_l[..n], &in_r[..n], &mut self.buf_l, &mut self.buf_r);
        let mut out = Vec::with_capacity(self.buf_l.len() * 2);
        for i in 0..self.buf_l.len() {
            let (l, r) = self.dither.quantize_16bit(
                self.buf_l[i] * gain,
                self.buf_r[i] * gain,
                DitherType::NoiseShaped,
            );
            out.push(l);
            out.push(r);
        }
        out
    }
}

impl From<&AudioCaptureDspConfig> for RealtimeDspConfig {
    fn from(cfg: &AudioCaptureDspConfig) -> Self {
        Self {
            enabled: cfg.enabled,
            target_rate: cfg.target_rate,
            filter_name: cfg.filter_name.clone(),
            headroom_db: cfg.headroom_db,
            dsd_mode: cfg.dsd_mode.clone(),
            dsd_order: cfg.dsd_order,
            dsd_48k: false,
            dither_type: roo_dsp::DitherType::default(),
            ai_restore_enabled: false,
            ai_restore_model: roo_dsp::AiRestoreModel::FlashSr,
            universr_steps: roo_dsp::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        }
    }
}

/// Real-time polyphase FIR upsampler + optional Sigma-Delta DSD modulator for arbitrary capture rates.
pub struct RealtimeCaptureDsp(RealtimeDspPipeline);

impl RealtimeCaptureDsp {
    pub fn compute_rates(input_rate: u32, cfg: &AudioCaptureDspConfig) -> (u32, u32, usize, bool) {
        RealtimeDspPipeline::compute_rates(input_rate, &RealtimeDspConfig::from(cfg))
    }

    pub fn new(input_rate: u32, cfg: &AudioCaptureDspConfig) -> Self {
        Self(RealtimeDspPipeline::new(input_rate, &RealtimeDspConfig::from(cfg)))
    }

    pub fn input_rate(&self) -> u32 {
        self.0.input_rate()
    }

    pub fn output_rate(&self) -> u32 {
        self.0.output_rate()
    }

    pub fn dsd_rate(&self) -> u32 {
        self.0.dsd_rate()
    }

    pub fn headroom_gain(&self) -> f64 {
        self.0.headroom_gain()
    }

    pub fn process_to_output(&mut self, in_l: &[f64], in_r: &[f64], volume_gain: f64) -> Vec<u8> {
        self.0.process_to_output(in_l, in_r, volume_gain)
    }
}

#[cfg(target_os = "windows")]
pub(crate) unsafe fn read_device_friendly_name(dev: &IMMDevice, fallback_id: &str) -> String {
    let Ok(store): Result<IPropertyStore, _> = dev.OpenPropertyStore(STGM_READ) else {
        return fallback_id.to_string();
    };
    let Ok(mut prop) = store.GetValue(&PKEY_Device_FriendlyName) else {
        return fallback_id.to_string();
    };
    let name = prop.to_string();
    let _ = PropVariantClear(&mut prop);
    if name.trim().is_empty() {
        fallback_id.to_string()
    } else {
        name
    }
}

#[cfg(target_os = "windows")]
pub(crate) unsafe fn read_device_mix_format_info(dev: &IMMDevice) -> (u32, u16, u16) {
    let Ok(client): Result<IAudioClient, _> = dev.Activate(CLSCTX_ALL, None) else {
        return (48000, 2, 32);
    };
    let Ok(fmt_ptr) = client.GetMixFormat() else {
        return (48000, 2, 32);
    };
    let fmt = &*fmt_ptr;
    let sr = fmt.nSamplesPerSec;
    let ch = fmt.nChannels;
    let bits = fmt.wBitsPerSample;
    CoTaskMemFree(Some(fmt_ptr as *const _));
    (sr, ch, bits)
}

#[cfg(target_os = "windows")]
pub fn list_capture_devices() -> Vec<CaptureAudioDevice> {
    let mut devices = Vec::new();
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let Ok(enumerator): Result<IMMDeviceEnumerator, _> =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
        else {
            return devices;
        };

        let default_capture_id = enumerator
            .GetDefaultAudioEndpoint(eCapture, eConsole)
            .ok()
            .and_then(|d| d.GetId().ok())
            .and_then(|p| p.to_string().ok())
            .unwrap_or_default();

        let default_render_id = enumerator
            .GetDefaultAudioEndpoint(eRender, eConsole)
            .ok()
            .and_then(|d| d.GetId().ok())
            .and_then(|p| p.to_string().ok())
            .unwrap_or_default();

        // 1. Enumerate standard capture endpoints (VB-Cable Output, Line-In, Mic, etc.)
        if let Ok(col) = enumerator.EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE) {
            let count = col.GetCount().unwrap_or(0);
            for i in 0..count {
                if let Ok(dev) = col.Item(i) {
                    let id = dev
                        .GetId()
                        .ok()
                        .and_then(|p| p.to_string().ok())
                        .unwrap_or_default();
                    if id.is_empty() {
                        continue;
                    }
                    let name = read_device_friendly_name(&dev, &id);
                    let (sample_rate, channels, bits) = read_device_mix_format_info(&dev);
                    devices.push(CaptureAudioDevice {
                        is_default: id == default_capture_id,
                        id,
                        name,
                        is_loopback: false,
                        sample_rate,
                        channels,
                        bits,
                    });
                }
            }
        }

        // 2. Enumerate render endpoints usable as WASAPI loopback sources
        if let Ok(col) = enumerator.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE) {
            let count = col.GetCount().unwrap_or(0);
            for i in 0..count {
                if let Ok(dev) = col.Item(i) {
                    let id = dev
                        .GetId()
                        .ok()
                        .and_then(|p| p.to_string().ok())
                        .unwrap_or_default();
                    if id.is_empty() {
                        continue;
                    }
                    let name = read_device_friendly_name(&dev, &id);
                    let (sample_rate, channels, bits) = read_device_mix_format_info(&dev);
                    devices.push(CaptureAudioDevice {
                        is_default: id == default_render_id,
                        id,
                        name,
                        is_loopback: true,
                        sample_rate,
                        channels,
                        bits,
                    });
                }
            }
        }
    }
    devices
}

#[cfg(not(target_os = "windows"))]
pub fn list_capture_devices() -> Vec<CaptureAudioDevice> {
    Vec::new()
}

#[cfg(target_os = "windows")]
pub fn list_capture_processes() -> Vec<CaptureAudioDevice> {
    let mut out = Vec::new();
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let self_pid = GetCurrentProcessId();

        // 1. Default render endpoint mix sample rate + active audio session PIDs
        let mut default_rate: u32 = 48_000;
        let mut audio_pids: HashSet<u32> = HashSet::new();
        if let Ok(enumerator) =
            CoCreateInstance::<_, IMMDeviceEnumerator>(&MMDeviceEnumerator, None, CLSCTX_ALL)
        {
            if let Ok(dev) = enumerator.GetDefaultAudioEndpoint(eRender, eConsole) {
                let (sr, _, _) = read_device_mix_format_info(&dev);
                if sr >= 8000 {
                    default_rate = sr;
                }
                if let Ok(mgr) = dev.Activate::<IAudioSessionManager2>(CLSCTX_ALL, None) {
                    if let Ok(session_enum) = mgr.GetSessionEnumerator() {
                        let count = session_enum.GetCount().unwrap_or(0);
                        for i in 0..count {
                            if let Ok(ctrl) = session_enum.GetSession(i) {
                                if let Ok(ctrl2) = ctrl.cast::<IAudioSessionControl2>() {
                                    if let Ok(pid) = ctrl2.GetProcessId() {
                                        if pid != 0 && pid != 4 && pid != self_pid {
                                            audio_pids.insert(pid);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. ToolHelp snapshot to map pid -> (ppid, exe_name) for root PID resolution
        let mut proc_map: HashMap<u32, (u32, String)> = HashMap::new();
        if let Ok(snap) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) {
            let mut pe = PROCESSENTRY32W {
                dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
                ..Default::default()
            };
            if Process32FirstW(snap, &mut pe).is_ok() {
                loop {
                    let end = pe
                        .szExeFile
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(pe.szExeFile.len());
                    let exe = String::from_utf16_lossy(&pe.szExeFile[..end]);
                    proc_map.insert(pe.th32ProcessID, (pe.th32ParentProcessID, exe));
                    if Process32NextW(snap, &mut pe).is_err() {
                        break;
                    }
                }
            }
            let _ = CloseHandle(snap);
        }

        // 3. Keep only active audio-session apps mapped to their root process tree
        let self_root = resolve_root_pid(self_pid, &proc_map);
        let mut root_pids: HashSet<u32> = HashSet::new();
        for &pid in &audio_pids {
            let root = resolve_root_pid(pid, &proc_map);
            if root != 0 && root != 4 && root != self_pid && root != self_root {
                root_pids.insert(root);
            }
        }

        for root_pid in root_pids {
            let raw_name = proc_map
                .get(&root_pid)
                .map(|(_, n)| n.as_str())
                .unwrap_or("Application");
            let display = raw_name
                .strip_suffix(".exe")
                .or_else(|| raw_name.strip_suffix(".EXE"))
                .unwrap_or(raw_name)
                .to_string();
            out.push(CaptureAudioDevice {
                id: format!("{}{}", PROCESS_LOOPBACK_PREFIX, root_pid),
                name: display,
                is_default: true,
                is_loopback: true,
                sample_rate: default_rate,
                channels: 2,
                bits: 32,
            });
        }

        out.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    }
    out
}

#[cfg(not(target_os = "windows"))]
pub fn list_capture_processes() -> Vec<CaptureAudioDevice> {
    Vec::new()
}

/// RAII guard that mutes the Windows default render endpoint when Process Loopback
/// captures an application, and restores unmuted state on drop/restore (only if we
/// were the ones who muted it).
#[derive(Debug)]
pub struct DefaultRenderMuteGuard {
    should_unmute: bool,
}

impl DefaultRenderMuteGuard {
    #[cfg(target_os = "windows")]
    pub fn acquire() -> Option<Self> {
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).ok()?;
            let dev = enumerator.GetDefaultAudioEndpoint(eRender, eConsole).ok()?;
            let vol: IAudioEndpointVolume = dev.Activate(CLSCTX_ALL, None).ok()?;
            let already_muted = vol.GetMute().map(|b| b.as_bool()).unwrap_or(false);
            if already_muted {
                return None;
            }
            if vol.SetMute(true, std::ptr::null()).is_ok() {
                Some(Self {
                    should_unmute: true,
                })
            } else {
                None
            }
        }
    }

    #[cfg(not(target_os = "windows"))]
    pub fn acquire() -> Option<Self> {
        None
    }

    pub fn restore(&mut self) {
        if !self.should_unmute {
            return;
        }
        self.should_unmute = false;
        #[cfg(target_os = "windows")]
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            if let Ok(enumerator) =
                CoCreateInstance::<_, IMMDeviceEnumerator>(&MMDeviceEnumerator, None, CLSCTX_ALL)
            {
                if let Ok(dev) = enumerator.GetDefaultAudioEndpoint(eRender, eConsole) {
                    if let Ok(vol) = dev.Activate::<IAudioEndpointVolume>(CLSCTX_ALL, None) {
                        let _ = vol.SetMute(false, std::ptr::null());
                    }
                }
            }
        }
    }
}

impl Drop for DefaultRenderMuteGuard {
    fn drop(&mut self) {
        self.restore();
    }
}

#[derive(Clone)]
pub struct AudioCaptureController {
    pcm_tx: broadcast::Sender<Vec<u8>>,
    airplay_tx: broadcast::Sender<Vec<i16>>,
    output_rate: Arc<AtomicU32>,
    dsd_rate: Arc<AtomicU32>,
    stream_id: Arc<AtomicU64>,
    running: Arc<AtomicBool>,
    dsp_config: Arc<RwLock<AudioCaptureDspConfig>>,
    dsp_gen: Arc<AtomicU64>,
    status: Arc<RwLock<AudioCaptureStatus>>,
    worker: Arc<std::sync::Mutex<Option<thread::JoinHandle<()>>>>,
}

impl Default for AudioCaptureController {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioCaptureController {
    pub fn new() -> Self {
        let (pcm_tx, _) = broadcast::channel(512);
        let (airplay_tx, _) = broadcast::channel(512);
        Self {
            pcm_tx,
            airplay_tx,
            output_rate: Arc::new(AtomicU32::new(48000)),
            dsd_rate: Arc::new(AtomicU32::new(0)),
            stream_id: Arc::new(AtomicU64::new(0)),
            running: Arc::new(AtomicBool::new(false)),
            dsp_config: Arc::new(RwLock::new(AudioCaptureDspConfig::default())),
            dsp_gen: Arc::new(AtomicU64::new(0)),
            status: Arc::new(RwLock::new(AudioCaptureStatus::default())),
            worker: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    pub fn pcm_sender(&self) -> broadcast::Sender<Vec<u8>> {
        self.pcm_tx.clone()
    }

    pub fn airplay_sender(&self) -> broadcast::Sender<Vec<i16>> {
        self.airplay_tx.clone()
    }

    pub fn output_rate_atomic(&self) -> Arc<AtomicU32> {
        self.output_rate.clone()
    }

    pub fn dsd_rate_atomic(&self) -> Arc<AtomicU32> {
        self.dsd_rate.clone()
    }

    pub fn status(&self) -> AudioCaptureStatus {
        self.status.read().unwrap().clone()
    }

    pub fn update_dsp_config(&self, cfg: AudioCaptureDspConfig) -> AudioCaptureStatus {
        *self.dsp_config.write().unwrap() = cfg.clone();
        self.dsp_gen.fetch_add(1, Ordering::AcqRel);
        let in_rate = self.status.read().unwrap().input_rate.max(8000);
        let (out_rate, dsd_rate, _, _) = RealtimeCaptureDsp::compute_rates(in_rate, &cfg);
        self.output_rate.store(out_rate, Ordering::Release);
        self.dsd_rate.store(dsd_rate, Ordering::Release);
        {
            let mut st = self.status.write().unwrap();
            st.output_rate = out_rate;
            st.dsd_rate = dsd_rate;
            st.dsd_mode = if dsd_rate > 0 { cfg.dsd_mode } else { String::new() };
        }
        self.status()
    }

    pub fn stop(&self) -> AudioCaptureStatus {
        self.running.store(false, Ordering::Release);
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
        {
            let mut st = self.status.write().unwrap();
            st.running = false;
            st.streaming = false;
        }
        self.status()
    }

    #[cfg(target_os = "windows")]
    pub fn start(
        &self,
        device_id: String,
        is_loopback: bool,
        dsp_config: Option<AudioCaptureDspConfig>,
    ) -> Result<AudioCaptureStatus> {
        self.stop();

        if let Some(cfg) = dsp_config {
            *self.dsp_config.write().unwrap() = cfg;
        }

        // Probe format synchronously on caller thread so UI gets immediate rate & validation errors
        let (dev_id, dev_name, input_rate) = probe_capture_endpoint(&device_id, is_loopback)?;
        let cfg_snapshot = self.dsp_config.read().unwrap().clone();
        let (out_rate, dsd_rate, _, _) = RealtimeCaptureDsp::compute_rates(input_rate, &cfg_snapshot);
        let sid = self.stream_id.fetch_add(1, Ordering::AcqRel) + 1;
        let local_ip = detect_local_lan_ip();

        self.output_rate.store(out_rate, Ordering::Release);
        self.dsd_rate.store(dsd_rate, Ordering::Release);
        self.running.store(true, Ordering::Release);
        self.dsp_gen.fetch_add(1, Ordering::AcqRel);

        {
            let mut st = self.status.write().unwrap();
            st.running = true;
            st.streaming = true;
            st.device_id = dev_id.clone();
            st.device_name = dev_name.clone();
            st.is_loopback = is_loopback;
            st.input_rate = input_rate;
            st.output_rate = out_rate;
            st.dsd_mode = if dsd_rate > 0 {
                cfg_snapshot.dsd_mode.clone()
            } else {
                String::new()
            };
            st.dsd_rate = dsd_rate;
            st.stream_id = sid;
            st.local_ip = local_ip;
        }

        let running_flag = self.running.clone();
        let pcm_tx = self.pcm_tx.clone();
        let airplay_tx = self.airplay_tx.clone();
        let dsp_cfg_arc = self.dsp_config.clone();
        let dsp_gen_arc = self.dsp_gen.clone();
        let out_rate_arc = self.output_rate.clone();
        let dsd_rate_arc = self.dsd_rate.clone();
        let status_arc = self.status.clone();

        let join_handle = thread::spawn(move || {
            if let Err(err) = run_wasapi_capture_loop(
                &dev_id,
                is_loopback,
                running_flag.clone(),
                pcm_tx,
                airplay_tx,
                dsp_cfg_arc,
                dsp_gen_arc,
                out_rate_arc,
                dsd_rate_arc,
            ) {
                tracing::warn!("Audio capture loop terminated with error: {}", err);
            }
            running_flag.store(false, Ordering::Release);
            if let Ok(mut st) = status_arc.write() {
                st.running = false;
                st.streaming = false;
            }
        });

        *self.worker.lock().unwrap() = Some(join_handle);
        Ok(self.status())
    }

    #[cfg(not(target_os = "windows"))]
    pub fn start(
        &self,
        _device_id: String,
        _is_loopback: bool,
        _dsp_config: Option<AudioCaptureDspConfig>,
    ) -> Result<AudioCaptureStatus> {
        anyhow::bail!("外部音訊輸入擷取目前僅支援 Windows WASAPI")
    }
}

#[cfg(target_os = "windows")]
fn resolve_imm_device(
    enumerator: &IMMDeviceEnumerator,
    device_id: &str,
    is_loopback: bool,
) -> Result<IMMDevice> {
    if !device_id.trim().is_empty() {
        let h_id: windows::core::HSTRING = device_id.into();
        if let Ok(dev) = unsafe { enumerator.GetDevice(&h_id) } {
            return Ok(dev);
        }
    }
    let flow = if is_loopback { eRender } else { eCapture };
    let dev = unsafe { enumerator.GetDefaultAudioEndpoint(flow, eConsole) }
        .map_err(|e| anyhow::anyhow!("找不到音訊擷取裝置: {}", e))?;
    Ok(dev)
}

#[cfg(target_os = "windows")]
fn probe_capture_endpoint(device_id: &str, is_loopback: bool) -> Result<(String, String, u32)> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                .map_err(|e| anyhow::anyhow!("無法建立 WASAPI 裝置列舉器: {}", e))?;
        let dev = resolve_imm_device(&enumerator, device_id, is_loopback)?;
        let resolved_id = dev
            .GetId()
            .ok()
            .and_then(|p| p.to_string().ok())
            .unwrap_or_else(|| device_id.to_string());
        let name = read_device_friendly_name(&dev, &resolved_id);
        let client: IAudioClient = dev
            .Activate(CLSCTX_ALL, None)
            .map_err(|e| anyhow::anyhow!("無法啟用音訊裝置 {}: {}", name, e))?;
        let fmt_ptr = client
            .GetMixFormat()
            .map_err(|e| anyhow::anyhow!("讀取音訊裝置格式失敗: {}", e))?;
        let rate = (*fmt_ptr).nSamplesPerSec.max(8000);
        CoTaskMemFree(Some(fmt_ptr as *const _));
        Ok((resolved_id, name, rate))
    }
}

#[cfg(target_os = "windows")]
#[derive(Clone, Copy)]
enum WasapiSampleFormat {
    Float32,
    Pcm16,
    Pcm24In32,
    Pcm24Packed,
    Pcm32,
}

#[cfg(target_os = "windows")]
unsafe fn detect_wasapi_sample_format(fmt_ptr: *const WAVEFORMATEX) -> WasapiSampleFormat {
    let wf = &*fmt_ptr;
    if wf.wFormatTag == 3 {
        return WasapiSampleFormat::Float32;
    }
    if wf.wFormatTag == 0xFFFE && wf.cbSize >= 22 {
        let ext = &*(fmt_ptr as *const WAVEFORMATEXTENSIBLE);
        let sub_fmt = std::ptr::addr_of!(ext.SubFormat).read_unaligned();
        if sub_fmt == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
            return WasapiSampleFormat::Float32;
        }
        if sub_fmt == KSDATAFORMAT_SUBTYPE_PCM {
            if wf.wBitsPerSample == 32 {
                let valid = std::ptr::addr_of!(ext.Samples.wValidBitsPerSample).read_unaligned();
                if valid == 24 {
                    return WasapiSampleFormat::Pcm24In32;
                }
                return WasapiSampleFormat::Pcm32;
            } else if wf.wBitsPerSample == 24 {
                return WasapiSampleFormat::Pcm24Packed;
            }
        }
    }
    match wf.wBitsPerSample {
        16 => WasapiSampleFormat::Pcm16,
        24 => WasapiSampleFormat::Pcm24Packed,
        32 => WasapiSampleFormat::Pcm32,
        _ => WasapiSampleFormat::Pcm16,
    }
}

#[cfg(target_os = "windows")]
unsafe fn decode_wasapi_packet_to_stereo_f64(
    data_ptr: *const u8,
    num_frames: u32,
    channels: usize,
    block_align: usize,
    sample_fmt: WasapiSampleFormat,
    silent: bool,
    out_l: &mut Vec<f64>,
    out_r: &mut Vec<f64>,
) {
    let nf = num_frames as usize;
    if nf == 0 {
        return;
    }
    out_l.reserve(nf);
    out_r.reserve(nf);
    if silent || data_ptr.is_null() {
        let target_len = out_l.len() + nf;
        out_l.resize(target_len, 0.0);
        out_r.resize(target_len, 0.0);
        return;
    }
    let ch = channels.max(1);
    let raw = std::slice::from_raw_parts(data_ptr, nf * block_align);
    let bps = match sample_fmt {
        WasapiSampleFormat::Float32 | WasapiSampleFormat::Pcm32 | WasapiSampleFormat::Pcm24In32 => 4,
        WasapiSampleFormat::Pcm24Packed => 3,
        WasapiSampleFormat::Pcm16 => 2,
    };

    let read_sample = |offset: usize| -> f64 {
        match sample_fmt {
            WasapiSampleFormat::Float32 => {
                f32::from_le_bytes([raw[offset], raw[offset + 1], raw[offset + 2], raw[offset + 3]]) as f64
            }
            WasapiSampleFormat::Pcm16 => {
                i16::from_le_bytes([raw[offset], raw[offset + 1]]) as f64 / 32768.0
            }
            WasapiSampleFormat::Pcm24Packed => {
                let s = ((raw[offset] as i32)
                    | ((raw[offset + 1] as i32) << 8)
                    | ((raw[offset + 2] as i8 as i32) << 16)) as f64;
                s / 8_388_608.0
            }
            WasapiSampleFormat::Pcm24In32 => {
                let v = i32::from_le_bytes([raw[offset], raw[offset + 1], raw[offset + 2], raw[offset + 3]]) >> 8;
                v as f64 / 8_388_608.0
            }
            WasapiSampleFormat::Pcm32 => {
                i32::from_le_bytes([raw[offset], raw[offset + 1], raw[offset + 2], raw[offset + 3]]) as f64
                    / 2_147_483_648.0
            }
        }
    };

    for f in 0..nf {
        let base = f * block_align;
        let sl = read_sample(base);
        let sr = if ch >= 2 && (base + 2 * bps) <= raw.len() {
            read_sample(base + bps)
        } else {
            sl
        };
        out_l.push(sl);
        out_r.push(sr);
    }
}

#[cfg(target_os = "windows")]
#[windows::core::implement(IActivateAudioInterfaceCompletionHandler)]
struct ProcessLoopbackCompletionHandler {
    event: HANDLE,
}

#[cfg(target_os = "windows")]
impl IActivateAudioInterfaceCompletionHandler_Impl for ProcessLoopbackCompletionHandler_Impl {
    fn ActivateCompleted(
        &self,
        _activateoperation: Option<&IActivateAudioInterfaceAsyncOperation>,
    ) -> windows::core::Result<()> {
        unsafe {
            let _ = SetEvent(self.event);
        }
        Ok(())
    }
}

#[cfg(target_os = "windows")]
#[repr(C)]
struct RawPropVariantBlob {
    vt: u16,
    w_reserved1: u16,
    w_reserved2: u16,
    w_reserved3: u16,
    cb_size: u32,
    p_blob_data: *mut u8,
}

#[cfg(target_os = "windows")]
unsafe fn activate_process_loopback_client(pid: u32) -> Result<IAudioClient> {
    let mut params = AUDIOCLIENT_ACTIVATION_PARAMS {
        ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
        Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
            ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                TargetProcessId: pid,
                ProcessLoopbackMode: PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
            },
        },
    };
    let raw_pv = RawPropVariantBlob {
        vt: VT_BLOB.0,
        w_reserved1: 0,
        w_reserved2: 0,
        w_reserved3: 0,
        cb_size: std::mem::size_of::<AUDIOCLIENT_ACTIVATION_PARAMS>() as u32,
        p_blob_data: (&mut params as *mut AUDIOCLIENT_ACTIVATION_PARAMS).cast::<u8>(),
    };
    let pv_ptr = (&raw_pv as *const RawPropVariantBlob).cast::<PROPVARIANT>();

    let ev = CreateEventW(None, true, false, None)?;
    let handler: IActivateAudioInterfaceCompletionHandler =
        ProcessLoopbackCompletionHandler { event: ev }.into();
    let op = match ActivateAudioInterfaceAsync(
        VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
        &IAudioClient::IID,
        Some(pv_ptr),
        &handler,
    ) {
        Ok(op) => op,
        Err(e) => {
            let _ = CloseHandle(ev);
            return Err(anyhow::anyhow!(
                "Windows 應用程式音訊擷取僅支援 Windows 10 (Build 20348+) / Windows 11: {:?}",
                e
            ));
        }
    };

    let wait_res = WaitForSingleObject(ev, 5000);
    let _ = CloseHandle(ev);
    if wait_res.0 != 0 {
        anyhow::bail!("Process Loopback 音訊介面啟動逾時 (PID {})", pid);
    }

    let mut activate_hr = windows::core::HRESULT(0);
    let mut activated_unk: Option<windows::core::IUnknown> = None;
    op.GetActivateResult(&mut activate_hr, &mut activated_unk)?;
    if activate_hr.is_err() {
        return Err(windows::core::Error::from(activate_hr).into());
    }
    let unk = activated_unk
        .ok_or_else(|| anyhow::anyhow!("ActivateAudioInterfaceAsync 回傳空介面 (PID {})", pid))?;
    Ok(unk.cast::<IAudioClient>()?)
}

#[cfg(target_os = "windows")]
unsafe fn resolve_process_display_name(pid: u32) -> String {
    if let Ok(snap) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) {
        let mut pe = PROCESSENTRY32W {
            dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        if Process32FirstW(snap, &mut pe).is_ok() {
            loop {
                if pe.th32ProcessID == pid {
                    let end = pe
                        .szExeFile
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(pe.szExeFile.len());
                    let exe = String::from_utf16_lossy(&pe.szExeFile[..end]);
                    let _ = CloseHandle(snap);
                    return exe
                        .strip_suffix(".exe")
                        .or_else(|| exe.strip_suffix(".EXE"))
                        .unwrap_or(&exe)
                        .to_string();
                }
                if Process32NextW(snap, &mut pe).is_err() {
                    break;
                }
            }
        }
        let _ = CloseHandle(snap);
    }
    format!("PID {}", pid)
}

#[cfg(target_os = "windows")]
pub fn stream_wasapi_capture_f64<S, R, F>(
    device_id: &str,
    is_loopback: bool,
    should_continue: S,
    mut on_init: R,
    mut on_frames: F,
) -> Result<()>
where
    S: Fn() -> bool,
    R: FnMut(&str, &str, u32),
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
        let _mmcss_guard = crate::rt_utils::MmcssGuard::enter();
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;

        const CAPTURE_BUF_HNS: i64 = 2_000_000; // 200ms shared buffer
        let mut capture_event: Option<HANDLE> = None;

        let (client, in_rate, channels, block_align, sample_fmt, effective_loopback) =
            if let Some(target_pid) = parse_process_loopback_pid(device_id) {
                let default_rate = enumerator
                    .GetDefaultAudioEndpoint(eRender, eConsole)
                    .ok()
                    .map(|dev| read_device_mix_format_info(&dev).0)
                    .filter(|&sr| sr >= 8000)
                    .unwrap_or(48_000);
                let proc_name = resolve_process_display_name(target_pid);
                on_init(device_id, &proc_name, default_rate);

                let wf = WAVEFORMATEX {
                    wFormatTag: 3, // WAVE_FORMAT_IEEE_FLOAT
                    nChannels: 2,
                    nSamplesPerSec: default_rate,
                    nAvgBytesPerSec: default_rate * 8,
                    nBlockAlign: 8,
                    wBitsPerSample: 32,
                    cbSize: 0,
                };
                let base_flags = AUDCLNT_STREAMFLAGS_LOOPBACK
                    | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                    | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;

                let mut proc_client = activate_process_loopback_client(target_pid)?;
                let ev_init = (|| -> Result<HANDLE> {
                    proc_client.Initialize(
                        AUDCLNT_SHAREMODE_SHARED,
                        base_flags | AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                        CAPTURE_BUF_HNS,
                        0,
                        &wf,
                        None,
                    )?;
                    let ev = CreateEventW(None, false, false, None)?;
                    if let Err(e) = proc_client.SetEventHandle(ev) {
                        let _ = CloseHandle(ev);
                        return Err(e.into());
                    }
                    Ok(ev)
                })();

                match ev_init {
                    Ok(ev) => {
                        capture_event = Some(ev);
                    }
                    Err(_) => {
                        proc_client = activate_process_loopback_client(target_pid)?;
                        proc_client.Initialize(
                            AUDCLNT_SHAREMODE_SHARED,
                            base_flags,
                            CAPTURE_BUF_HNS,
                            0,
                            &wf,
                            None,
                        )?;
                    }
                }

                (
                    proc_client,
                    default_rate,
                    2usize,
                    8usize,
                    WasapiSampleFormat::Float32,
                    true,
                )
            } else {
                let dev = resolve_imm_device(&enumerator, device_id, is_loopback)?;
                let resolved_id = dev
                    .GetId()
                    .ok()
                    .and_then(|p| p.to_string().ok())
                    .unwrap_or_else(|| device_id.to_string());
                let friendly_name = read_device_friendly_name(&dev, &resolved_id);
                let mut dev_client: IAudioClient = dev.Activate(CLSCTX_ALL, None)?;
                let fmt_ptr = dev_client.GetMixFormat()?;
                let wf = &*fmt_ptr;
                let sr = wf.nSamplesPerSec.max(8000);
                let ch = wf.nChannels as usize;
                let ba = wf.nBlockAlign as usize;
                let sfmt = detect_wasapi_sample_format(fmt_ptr);

                on_init(&resolved_id, &friendly_name, sr);

                let init_res: Result<()> = if is_loopback {
                    // Windows forbids combining device-level AUDCLNT_STREAMFLAGS_LOOPBACK with EVENTCALLBACK
                    dev_client
                        .Initialize(
                            AUDCLNT_SHAREMODE_SHARED,
                            AUDCLNT_STREAMFLAGS_LOOPBACK,
                            CAPTURE_BUF_HNS,
                            0,
                            fmt_ptr,
                            None,
                        )
                        .map_err(Into::into)
                } else {
                    let ev_init = (|| -> Result<HANDLE> {
                        dev_client.Initialize(
                            AUDCLNT_SHAREMODE_SHARED,
                            AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                            CAPTURE_BUF_HNS,
                            0,
                            fmt_ptr,
                            None,
                        )?;
                        let ev = CreateEventW(None, false, false, None)?;
                        if let Err(e) = dev_client.SetEventHandle(ev) {
                            let _ = CloseHandle(ev);
                            return Err(e.into());
                        }
                        Ok(ev)
                    })();

                    match ev_init {
                        Ok(ev) => {
                            capture_event = Some(ev);
                            Ok(())
                        }
                        Err(_) => {
                            dev_client = dev.Activate(CLSCTX_ALL, None)?;
                            dev_client
                                .Initialize(
                                    AUDCLNT_SHAREMODE_SHARED,
                                    0,
                                    CAPTURE_BUF_HNS,
                                    0,
                                    fmt_ptr,
                                    None,
                                )
                                .map_err(Into::into)
                        }
                    }
                };

                CoTaskMemFree(Some(fmt_ptr as *const _));
                if let Err(e) = init_res {
                    if let Some(ev) = capture_event {
                        let _ = CloseHandle(ev);
                    }
                    return Err(e);
                }

                (dev_client, sr, ch, ba, sfmt, is_loopback)
            };

        let capture_client: IAudioCaptureClient = match client.GetService() {
            Ok(cc) => cc,
            Err(e) => {
                if let Some(ev) = capture_event {
                    let _ = CloseHandle(ev);
                }
                return Err(e.into());
            }
        };
        if let Err(e) = client.Start() {
            if let Some(ev) = capture_event {
                let _ = CloseHandle(ev);
            }
            return Err(e.into());
        }

        let mut in_l = Vec::with_capacity(4096);
        let mut in_r = Vec::with_capacity(4096);
        let keepalive_frames = (in_rate as usize / 50).max(64); // 20ms keepalive
        let silence_l = vec![0.0f64; keepalive_frames];
        let silence_r = vec![0.0f64; keepalive_frames];
        let idle_threshold = if effective_loopback {
            Duration::from_millis(150)
        } else {
            Duration::from_millis(250)
        };
        let mut last_audio_at = Instant::now();
        let mut last_keepalive_at = Instant::now();
        let mut idle_mode = false;

        while should_continue() {
            in_l.clear();
            in_r.clear();
            loop {
                let pkt_len = capture_client.GetNextPacketSize().unwrap_or(0);
                if pkt_len == 0 {
                    break;
                }
                let mut data_ptr: *mut u8 = std::ptr::null_mut();
                let mut num_frames: u32 = 0;
                let mut buf_flags: u32 = 0;
                if capture_client
                    .GetBuffer(&mut data_ptr, &mut num_frames, &mut buf_flags, None, None)
                    .is_err()
                {
                    break;
                }

                let is_silent = (buf_flags & (AUDCLNT_BUFFERFLAGS_SILENT.0 as u32)) != 0;
                decode_wasapi_packet_to_stereo_f64(
                    data_ptr,
                    num_frames,
                    channels,
                    block_align,
                    sample_fmt,
                    is_silent,
                    &mut in_l,
                    &mut in_r,
                );
                let _ = capture_client.ReleaseBuffer(num_frames);
            }

            if !in_l.is_empty() {
                last_audio_at = Instant::now();
                idle_mode = false;
                if !on_frames(in_rate, &in_l, &in_r) {
                    break;
                }
            } else {
                if !idle_mode && last_audio_at.elapsed() >= idle_threshold {
                    idle_mode = true;
                    last_keepalive_at = Instant::now();
                }
                if idle_mode && last_keepalive_at.elapsed() >= Duration::from_millis(20) {
                    last_keepalive_at = Instant::now();
                    if !on_frames(in_rate, &silence_l, &silence_r) {
                        break;
                    }
                }
            }

            if !should_continue() {
                break;
            }
            if let Some(ev) = capture_event {
                let _ = WaitForSingleObject(ev, 20);
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }

        let _ = client.Stop();
        if let Some(ev) = capture_event {
            let _ = CloseHandle(ev);
        }
    }
    Ok(())
}

#[cfg(not(target_os = "windows"))]
pub fn stream_wasapi_capture_f64<S, R, F>(
    _device_id: &str,
    _is_loopback: bool,
    _should_continue: S,
    _on_init: R,
    _on_frames: F,
) -> Result<()>
where
    S: Fn() -> bool,
    R: FnMut(&str, &str, u32),
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    anyhow::bail!("外部音訊輸入擷取目前僅支援 Windows WASAPI")
}

#[cfg(target_os = "windows")]
#[allow(clippy::too_many_arguments)]
fn run_wasapi_capture_loop(
    device_id: &str,
    is_loopback: bool,
    running: Arc<AtomicBool>,
    pcm_tx: broadcast::Sender<Vec<u8>>,
    airplay_tx: broadcast::Sender<Vec<i16>>,
    dsp_cfg_arc: Arc<RwLock<AudioCaptureDspConfig>>,
    dsp_gen_arc: Arc<AtomicU64>,
    out_rate_arc: Arc<AtomicU32>,
    dsd_rate_arc: Arc<AtomicU32>,
) -> Result<()> {
    let mut last_gen = dsp_gen_arc.load(Ordering::Acquire);
    let mut dsp: Option<RealtimeCaptureDsp> = None;
    let mut airplay_resampler: Option<AirPlay44kResampler> = None;

    stream_wasapi_capture_f64(
        device_id,
        is_loopback,
        || running.load(Ordering::Relaxed),
        |_id, _name, _in_rate| {},
        |in_rate, in_l, in_r| {
            let cur_gen = dsp_gen_arc.load(Ordering::Acquire);
            if dsp.is_none() || cur_gen != last_gen {
                last_gen = cur_gen;
                let cfg = dsp_cfg_arc.read().unwrap().clone();
                let d = RealtimeCaptureDsp::new(in_rate, &cfg);
                out_rate_arc.store(d.output_rate(), Ordering::Release);
                dsd_rate_arc.store(d.dsd_rate(), Ordering::Release);
                dsp = Some(d);
            }
            if airplay_resampler.is_none() {
                airplay_resampler = Some(AirPlay44kResampler::new(in_rate));
            }

            if let Some(d) = dsp.as_mut() {
                if pcm_tx.receiver_count() > 0 {
                    let out_bytes = d.process_to_output(in_l, in_r, 1.0);
                    if !out_bytes.is_empty() {
                        let _ = pcm_tx.send(out_bytes);
                    }
                }
                if airplay_tx.receiver_count() > 0 {
                    if let Some(rs) = airplay_resampler.as_mut() {
                        let i16_samples = rs.process(in_l, in_r, d.headroom_gain());
                        if !i16_samples.is_empty() {
                            let _ = airplay_tx.send(i16_samples);
                        }
                    }
                }
            }
            true
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_realtime_capture_dsp_48k_to_192k_pcm() {
        let cfg = AudioCaptureDspConfig {
            enabled: true,
            target_rate: 192_000,
            filter_name: "gauss".to_string(),
            headroom_db: -3.0,
            dsd_mode: String::new(),
            dsd_order: 5,
        };
        let mut dsp = RealtimeCaptureDsp::new(48_000, &cfg);
        assert_eq!(dsp.input_rate(), 48_000);
        assert_eq!(dsp.output_rate(), 192_000);
        assert_eq!(dsp.dsd_rate(), 0);

        let in_l = vec![0.25f64; 480];
        let in_r = vec![-0.25f64; 480];
        let out = dsp.process_to_output(&in_l, &in_r, 1.0);
        // 480 input frames * 4x = 1920 frames * 6 bytes/frame (24-bit stereo)
        assert_eq!(out.len(), 1920 * 6);
    }

    #[test]
    fn test_realtime_capture_dsp_44k1_to_176k4_pcm() {
        let cfg = AudioCaptureDspConfig {
            enabled: true,
            target_rate: 176_400,
            filter_name: "precise".to_string(),
            headroom_db: -3.0,
            dsd_mode: String::new(),
            dsd_order: 5,
        };
        let mut dsp = RealtimeCaptureDsp::new(44_100, &cfg);
        assert_eq!(dsp.output_rate(), 176_400);
        let in_l = vec![0.1f64; 441];
        let in_r = vec![0.1f64; 441];
        let out = dsp.process_to_output(&in_l, &in_r, 1.0);
        assert_eq!(out.len(), 441 * 4 * 6);
    }

    #[test]
    fn test_realtime_capture_dsp_48k_to_dsd64() {
        let cfg = AudioCaptureDspConfig {
            enabled: true,
            target_rate: 352_800,
            filter_name: "gauss".to_string(),
            headroom_db: -3.0,
            dsd_mode: "dsd64".to_string(),
            dsd_order: 5,
        };
        let mut dsp = RealtimeCaptureDsp::new(48_000, &cfg);
        assert_eq!(dsp.output_rate(), 352_800);
        assert_eq!(dsp.dsd_rate(), 2_822_400);

        let mut total_bytes = 0usize;
        for _ in 0..15 {
            let in_l = vec![0.2f64; 480];
            let in_r = vec![-0.2f64; 480];
            let out = dsp.process_to_output(&in_l, &in_r, 1.0);
            assert_eq!(out.len() % 8192, 0);
            total_bytes += out.len();
        }
        assert!(total_bytes >= 8192, "expected at least one packed DSF block");
    }

    #[test]
    fn test_airplay_44k_resampler_48k_ratio() {
        let mut rs = AirPlay44kResampler::new(48_000);
        let in_l = vec![0.1f64; 4800];
        let in_r = vec![-0.1f64; 4800];
        let out = rs.process(&in_l, &in_r, 1.0);
        let frames = out.len() / 2;
        assert!(
            frames >= 4390 && frames <= 4420,
            "expected ~4410 frames from 4800 @ 48kHz, got {}",
            frames
        );
    }

    #[test]
    fn test_process_loopback_id_and_root_pid_resolution() {
        assert_eq!(parse_process_loopback_pid("process:1234"), Some(1234));
        assert_eq!(parse_process_loopback_pid("process:0"), None);
        assert_eq!(parse_process_loopback_pid("{0.0.1.00000000}.{abc}"), None);
        assert!(is_process_loopback_id("process:42"));
        assert!(!is_process_loopback_id("other:42"));

        let mut map = HashMap::new();
        map.insert(100, (1, "explorer.exe".to_string()));
        map.insert(200, (100, "chrome.exe".to_string()));
        map.insert(201, (200, "chrome.exe".to_string()));
        map.insert(202, (201, "CHROME.EXE".to_string()));
        // Root chrome process stops at PID 200 (parent PID 100 has different exe name)
        assert_eq!(resolve_root_pid(202, &map), 200);
        assert_eq!(resolve_root_pid(200, &map), 200);
        // Cycle guard check
        map.insert(300, (301, "loop.exe".to_string()));
        map.insert(301, (300, "loop.exe".to_string()));
        let r = resolve_root_pid(300, &map);
        assert!(r == 300 || r == 301);

        // Enumeration smoke test should not panic and should omit self process
        let procs = list_capture_processes();
        let self_id = format!("{}{}", PROCESS_LOOPBACK_PREFIX, std::process::id());
        assert!(!procs.iter().any(|d| d.id == self_id));
    }
}
