use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::sync::mpsc as std_mpsc;
use std::time::{Duration, Instant};

use roo_decoder::{
    pack_dsd_pair_to_dop_frames, parse_dsf, stream_pcm_chunks, stream_pcm_from_reader,
    stream_raw_lpcm_be_reader,
};
use roo_dsp::live_bridge::{
    parse_query_rate, register_live_reader_factory, LiveAudioRingFeed,
};
use roo_dsp::{
    normalize_universr_steps, AiRestoreModel, DitherType, FilterDescriptor, PeqBand,
    RealtimeDspConfig, RealtimeDspPipeline, REGISTRY,
};
use roo_output::{
    is_process_loopback_id, list_asio_drivers, list_capture_devices, list_capture_processes,
    list_render_devices, probe_exclusive_device, stream_wasapi_capture_f64, AsioController,
    AsioDriverInfo, AsioStartOptions, CaptureAudioDevice, DefaultRenderMuteGuard,
    ExclusiveController, ExclusiveStartOptions, ProbeResult, RenderAudioDevice,
    SharedOutputController, SharedStartOptions,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::airplay_receiver::{AirPlayPcmQueue, AirPlayReceiverController, AirPlayRxCommand};
use crate::dlna_client::{
    detect_lan_ipv4_for_target, discover_dlna_renderers_with_client, DlnaDevice, UpnpClient,
};
use crate::dlna_receiver::{DlnaReceiverController, DlnaRxCommand};
use crate::openhome_receiver::{OpenHomeReceiverController, OpenHomeRxCommand};
use crate::http_source::{open_http_audio_stream_ex, HttpPrefetchSlot};
use crate::spotify_receiver::{SpotifyReceiverController, SpotifyRxCommand};
use crate::stream_server::{LiveHttpStream, StreamKind, StreamServer};

#[cfg(target_os = "windows")]
struct MmcssProAudioGuard {
    handle: usize,
    revert_fn: Option<unsafe extern "system" fn(usize) -> i32>,
}

#[cfg(target_os = "windows")]
impl MmcssProAudioGuard {
    fn enter() -> Self {
        use windows::core::{s, w, PCSTR, PCWSTR};
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

        type SetCharacteristicsFn = unsafe extern "system" fn(PCWSTR, *mut u32) -> usize;
        type RevertCharacteristicsFn = unsafe extern "system" fn(usize) -> i32;

        unsafe {
            let Ok(hmod) = LoadLibraryW(w!("avrt.dll")) else {
                return Self {
                    handle: 0,
                    revert_fn: None,
                };
            };
            let set_sym = GetProcAddress(hmod, PCSTR(s!("AvSetMmThreadCharacteristicsW").as_ptr()));
            let rev_sym = GetProcAddress(hmod, PCSTR(s!("AvRevertMmThreadCharacteristics").as_ptr()));
            let (Some(set_raw), Some(rev_raw)) = (set_sym, rev_sym) else {
                return Self {
                    handle: 0,
                    revert_fn: None,
                };
            };
            let set_fn: SetCharacteristicsFn = std::mem::transmute(set_raw);
            let revert_fn: RevertCharacteristicsFn = std::mem::transmute(rev_raw);
            let mut task_idx = 0u32;
            let handle = set_fn(w!("Pro Audio"), &mut task_idx);
            Self {
                handle,
                revert_fn: Some(revert_fn),
            }
        }
    }
}

#[cfg(target_os = "windows")]
impl Drop for MmcssProAudioGuard {
    fn drop(&mut self) {
        if self.handle != 0 {
            if let Some(revert_fn) = self.revert_fn {
                unsafe {
                    let _ = revert_fn(self.handle);
                }
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
struct MmcssProAudioGuard;

#[cfg(not(target_os = "windows"))]
impl MmcssProAudioGuard {
    fn enter() -> Self {
        Self
    }
}

const LIVE_PATH_KEY: &str = "/upscaler/live.wav";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputMode {
    WasapiExclusive,
    WasapiShared,
    Asio,
    DlnaRenderer,
}

impl OutputMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::WasapiExclusive => "WASAPI 獨占",
            Self::WasapiShared => "WASAPI 共用",
            Self::Asio => "ASIO",
            Self::DlnaRenderer => "DLNA 音響",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OutputTargetKey {
    WasapiExclusive(String),
    WasapiShared(String),
    Asio(String),
    Dlna(String),
}

#[derive(Debug, Clone)]
pub enum OutputTarget {
    WasapiExclusive { device_id: String },
    WasapiShared { device_id: String },
    Asio { device_id: String },
    Dlna(DlnaDevice),
}

impl OutputTarget {
    fn key(&self) -> OutputTargetKey {
        match self {
            Self::WasapiExclusive { device_id } => {
                OutputTargetKey::WasapiExclusive(device_id.clone())
            }
            Self::WasapiShared { device_id } => OutputTargetKey::WasapiShared(device_id.clone()),
            Self::Asio { device_id } => OutputTargetKey::Asio(device_id.clone()),
            Self::Dlna(dev) => OutputTargetKey::Dlna(dev.udn.clone()),
        }
    }
}

#[derive(Debug, Clone)]
pub enum AudioSource {
    LocalFile {
        path: PathBuf,
    },
    DlnaUrl {
        session_id: u64,
        uri: String,
        title: String,
        artist: String,
        album: String,
        cover_url: Option<String>,
    },
    OpenHomeUrl {
        track_id: u32,
        uri: String,
        title: String,
        artist: String,
        album: String,
        cover_url: Option<String>,
    },
    AirPlayStream {
        session_id: u64,
        client_name: String,
        codec: String,
        title: String,
        artist: String,
        album: String,
    },
    ExternalCapture {
        device_id: String,
        device_name: String,
        is_loopback: bool,
        artist: String,
        album: String,
        cover_url: Option<String>,
    },
}

impl AudioSource {
    pub fn display_title(&self) -> String {
        match self {
            Self::LocalFile { path } => path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string(),
            Self::DlnaUrl {
                title,
                artist,
                album,
                ..
            }
            | Self::OpenHomeUrl {
                title,
                artist,
                album,
                ..
            } => match (artist.is_empty(), album.is_empty()) {
                (true, true) => title.clone(),
                (false, true) => format!("{} — {}", title, artist),
                (true, false) => format!("{} · {}", title, album),
                (false, false) => format!("{} — {} ({})", title, artist, album),
            },
            Self::AirPlayStream {
                client_name,
                codec,
                title,
                artist,
                album,
                ..
            } => {
                if title.is_empty() {
                    if client_name.is_empty() {
                        format!("AirPlay ({})", codec)
                    } else {
                        format!("{} ({})", client_name, codec)
                    }
                } else {
                    match (artist.is_empty(), album.is_empty()) {
                        (true, true) => title.clone(),
                        (false, true) => format!("{} — {}", title, artist),
                        (true, false) => format!("{} · {}", title, album),
                        (false, false) => format!("{} — {} ({})", title, artist, album),
                    }
                }
            }
            Self::ExternalCapture {
                device_id,
                device_name,
                is_loopback,
                artist,
                ..
            } => {
                if is_process_loopback_id(device_id) {
                    if artist.is_empty() {
                        device_name.clone()
                    } else {
                        format!("{} — {}", device_name, artist)
                    }
                } else if *is_loopback {
                    format!("{} (Loopback)", device_name)
                } else {
                    device_name.clone()
                }
            }
        }
    }

    pub fn kind_label(&self) -> &'static str {
        match self {
            Self::LocalFile { .. } => "本機檔案",
            Self::DlnaUrl { .. } => "DLNA 接收",
            Self::OpenHomeUrl { .. } => "OpenHome 接收",
            Self::AirPlayStream { .. } => "AirPlay 接收",
            Self::ExternalCapture { .. } => "外部音訊擷取",
        }
    }

    pub fn track_metadata(&self) -> (String, String, String) {
        match self {
            Self::LocalFile { path } => (
                crate::lyrics::title_from_local_filename(path),
                String::new(),
                String::new(),
            ),
            Self::DlnaUrl {
                title,
                artist,
                album,
                ..
            }
            | Self::OpenHomeUrl {
                title,
                artist,
                album,
                ..
            }
            | Self::AirPlayStream {
                title,
                artist,
                album,
                ..
            } => (title.clone(), artist.clone(), album.clone()),
            Self::ExternalCapture {
                device_name,
                artist,
                album,
                ..
            } => {
                if !artist.is_empty() || !album.is_empty() {
                    (device_name.clone(), artist.clone(), album.clone())
                } else {
                    (String::new(), String::new(), String::new())
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct RoutingConfig {
    pub target_format: TargetFormat,
    pub dsp_enabled: bool,
    pub ai_restore_enabled: bool,
    pub ai_restore_model: AiRestoreModel,
    pub universr_steps: u8,
    pub ai_use_cuda: bool,
    pub filter_id: String,
    pub headroom_db: f64,
    pub dsd_order: u8,
    pub dsd_48k: bool,
    pub dither_type: DitherType,
    pub adaptive_headroom: bool,
    pub peq_bands: Vec<PeqBand>,
    pub peq_pre_gain_db: f64,
    pub convolution_ir_path: Option<String>,
    pub output_target: OutputTarget,
}

impl RoutingConfig {
    pub fn dsp_config(&self) -> RealtimeDspConfig {
        let effective_dsd_48k = self.dsd_48k && !matches!(self.output_target, OutputTarget::Dlna(_));
        self.target_format.to_dsp_config(
            self.dsp_enabled,
            self.ai_restore_enabled,
            self.ai_restore_model,
            self.universr_steps,
            self.ai_use_cuda,
            &self.filter_id,
            self.headroom_db,
            self.dsd_order,
            effective_dsd_48k,
            self.dither_type,
            self.adaptive_headroom,
            self.peq_bands.clone(),
            self.peq_pre_gain_db,
            self.convolution_ir_path.clone(),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetFormat {
    Native,
    Pcm96k,
    Pcm192k,
    Pcm384k,
    Pcm768k,
    Dsd64Dop,
    Dsd64Native,
    Dsd128Native,
    Dsd256Native,
    Dsd512Native,
}

impl TargetFormat {
    pub const ALL: [TargetFormat; 10] = [
        TargetFormat::Native,
        TargetFormat::Pcm96k,
        TargetFormat::Pcm192k,
        TargetFormat::Pcm384k,
        TargetFormat::Pcm768k,
        TargetFormat::Dsd64Dop,
        TargetFormat::Dsd64Native,
        TargetFormat::Dsd128Native,
        TargetFormat::Dsd256Native,
        TargetFormat::Dsd512Native,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Native => "原音直出 (1x)",
            Self::Pcm96k => "PCM 2x (88.2 / 96 kHz)",
            Self::Pcm192k => "PCM 4x (176.4 / 192 kHz)",
            Self::Pcm384k => "PCM 8x (352.8 / 384 kHz)",
            Self::Pcm768k => "PCM 16x (705.6 / 768 kHz)",
            Self::Dsd64Dop => "DSD64 (DoP)",
            Self::Dsd64Native => "DSD64",
            Self::Dsd128Native => "DSD128",
            Self::Dsd256Native => "DSD256",
            Self::Dsd512Native => "DSD512",
        }
    }

    pub fn is_dsd(&self) -> bool {
        matches!(
            self,
            Self::Dsd64Dop
                | Self::Dsd64Native
                | Self::Dsd128Native
                | Self::Dsd256Native
                | Self::Dsd512Native
        )
    }

    pub fn is_native_dsd(&self) -> bool {
        matches!(
            self,
            Self::Dsd64Native | Self::Dsd128Native | Self::Dsd256Native | Self::Dsd512Native
        )
    }

    pub fn is_dop(&self) -> bool {
        matches!(self, Self::Dsd64Dop)
    }

    pub fn to_dsp_config(
        &self,
        dsp_enabled: bool,
        ai_restore_enabled: bool,
        ai_restore_model: AiRestoreModel,
        universr_steps: u8,
        ai_use_cuda: bool,
        filter_id: &str,
        headroom_db: f64,
        dsd_order: u8,
        dsd_48k: bool,
        dither_type: DitherType,
        adaptive_headroom: bool,
        peq_bands: Vec<PeqBand>,
        peq_pre_gain_db: f64,
        convolution_ir_path: Option<String>,
    ) -> RealtimeDspConfig {
        let has_corr = !peq_bands.is_empty()
            || convolution_ir_path
                .as_deref()
                .is_some_and(|p| !p.trim().is_empty());
        let (enabled, target_rate, dsd_mode) = if !dsp_enabled {
            (false, 44_100, String::new())
        } else if *self == Self::Native {
            if has_corr || ai_restore_enabled {
                (true, 0, String::new())
            } else {
                (false, 44_100, String::new())
            }
        } else {
            match self {
                Self::Native => (false, 44_100, String::new()),
                Self::Pcm96k => (true, 96_000, String::new()),
                Self::Pcm192k => (true, 192_000, String::new()),
                Self::Pcm384k => (true, 384_000, String::new()),
                Self::Pcm768k => (true, 768_000, String::new()),
                Self::Dsd64Dop | Self::Dsd64Native => (true, 352_800, "dsd64".to_string()),
                Self::Dsd128Native => (true, 352_800, "dsd128".to_string()),
                Self::Dsd256Native => (true, 352_800, "dsd256".to_string()),
                Self::Dsd512Native => (true, 352_800, "dsd512".to_string()),
            }
        };

        RealtimeDspConfig {
            enabled,
            target_rate,
            filter_name: filter_id.to_string(),
            headroom_db,
            dsd_mode,
            dsd_order,
            dsd_48k,
            dither_type,
            ai_restore_enabled: dsp_enabled && ai_restore_enabled,
            ai_restore_model,
            universr_steps: normalize_universr_steps(universr_steps),
            ai_use_cuda,
            adaptive_headroom,
            peq_bands: if enabled { peq_bands } else { Vec::new() },
            peq_pre_gain_db: if enabled { peq_pre_gain_db } else { 0.0 },
            convolution_ir_path: if enabled { convolution_ir_path } else { None },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlaybackStatus {
    Idle,
    Decoding,
    Playing,
    Paused,
    Stopped,
    Error(String),
}

impl PlaybackStatus {
    pub fn label(&self) -> String {
        match self {
            Self::Idle => "待命".to_string(),
            Self::Decoding => "緩衝解碼中".to_string(),
            Self::Playing => "播放中".to_string(),
            Self::Paused => "已暫停".to_string(),
            Self::Stopped => "已停止".to_string(),
            Self::Error(msg) => format!("錯誤: {}", msg),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineSnapshot {
    pub status: PlaybackStatus,
    pub source_kind: String,
    pub file_name: String,
    pub has_source: bool,
    pub input_rate: u32,
    pub output_rate: u32,
    pub dsd_rate: u32,
    pub stream_rate: u32,
    pub ai_active: bool,
    pub ai_backend: String,
    pub gpu_active: bool,
    pub position_sec: f64,
    pub underruns: u64,
    pub buffered_ms: u32,
    pub output_mode: OutputMode,
    pub dlna_target_name: String,
    pub stream_url: String,
    pub dlna_rx_enabled: bool,
    pub openhome_rx_enabled: bool,
    pub airplay_rx_enabled: bool,
    pub airplay_fixed_volume: bool,
    pub spotify_rx_enabled: bool,
    pub spotify_rx_pid: Option<u32>,
    pub capture_device_id: String,
    pub active_queue_index: Option<usize>,
    pub adaptive_headroom_enabled: bool,
    pub cover_art_version: u64,
    pub track_title: String,
    pub track_artist: String,
    pub track_album: String,
    pub track_duration_sec: Option<u32>,
}

impl Default for EngineSnapshot {
    fn default() -> Self {
        Self {
            status: PlaybackStatus::Idle,
            source_kind: String::new(),
            file_name: "尚未載入音檔".to_string(),
            has_source: false,
            input_rate: 0,
            output_rate: 0,
            dsd_rate: 0,
            stream_rate: 0,
            ai_active: false,
            ai_backend: String::new(),
            gpu_active: false,
            position_sec: 0.0,
            underruns: 0,
            buffered_ms: 0,
            output_mode: OutputMode::WasapiExclusive,
            dlna_target_name: String::new(),
            stream_url: String::new(),
            dlna_rx_enabled: false,
            openhome_rx_enabled: false,
            airplay_rx_enabled: false,
            airplay_fixed_volume: false,
            spotify_rx_enabled: false,
            spotify_rx_pid: None,
            capture_device_id: String::new(),
            active_queue_index: None,
            adaptive_headroom_enabled: true,
            cover_art_version: 0,
            track_title: String::new(),
            track_artist: String::new(),
            track_album: String::new(),
            track_duration_sec: None,
        }
    }
}

fn set_current_cover_art_shared(
    current_cover: &Arc<Mutex<(u64, Option<(Vec<u8>, &'static str)>)>>,
    snapshot: &Arc<Mutex<EngineSnapshot>>,
    data: Option<(Vec<u8>, &'static str)>,
) {
    let new_ver = {
        let mut cov = current_cover.lock().unwrap();
        cov.0 = cov.0.wrapping_add(1).max(1);
        cov.1 = data;
        cov.0
    };
    snapshot.lock().unwrap().cover_art_version = new_ver;
}

#[derive(Default)]
struct DlnaPendingTracks {
    current: Option<AudioSource>,
    queued_next: Option<AudioSource>,
}

pub struct AudioEngine {
    runtime: Arc<tokio::runtime::Runtime>,
    http_client: reqwest::Client,
    stream_server: Arc<StreamServer>,
    dlna_rx: Arc<DlnaReceiverController>,
    openhome_rx: Arc<OpenHomeReceiverController>,
    airplay_rx: Arc<AirPlayReceiverController>,
    airplay_cmd_tx: std_mpsc::Sender<AirPlayRxCommand>,
    airplay_flush_epoch: Arc<AtomicU64>,
    airplay_fixed_volume: Arc<AtomicBool>,
    airplay_cover: Arc<Mutex<Option<(u64, Vec<u8>, &'static str)>>>,
    spotify_rx: Arc<SpotifyReceiverController>,
    spotify_cmd_tx: std_mpsc::Sender<SpotifyRxCommand>,
    mute_default_on_app_capture: Arc<AtomicBool>,
    app_capture_mute_guard: Arc<Mutex<Option<DefaultRenderMuteGuard>>>,
    current_cover: Arc<Mutex<(u64, Option<(Vec<u8>, &'static str)>)>>,
    upnp: UpnpClient,
    exclusive: Arc<ExclusiveController>,
    shared: Arc<SharedOutputController>,
    asio: Arc<AsioController>,
    feed: Arc<LiveAudioRingFeed>,
    active_dlna: Arc<Mutex<Option<DlnaDevice>>>,
    snapshot: Arc<Mutex<EngineSnapshot>>,
    routing: Arc<Mutex<RoutingConfig>>,
    active_source: Arc<Mutex<Option<AudioSource>>>,
    dlna_pending: Arc<Mutex<DlnaPendingTracks>>,
    local_queue: Arc<Mutex<(Vec<PathBuf>, Option<usize>)>>,
    volume_bits: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl AudioEngine {
    pub fn new(airplay_enabled: bool, dlna_enabled: bool, openhome_enabled: bool) -> Arc<Self> {
        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_name("roo-upscaler-net")
                .build()
                .expect("create tokio runtime"),
        );
        let stream_server =
            StreamServer::start(&runtime, 39840).expect("start HTTP stream server");
        let dlna_rx = DlnaReceiverController::new(stream_server.port());
        stream_server.set_dlna_receiver(Arc::clone(&dlna_rx));

        let openhome_rx = OpenHomeReceiverController::new(stream_server.port());
        stream_server.set_openhome_receiver(Arc::clone(&openhome_rx));

        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<DlnaRxCommand>();
        dlna_rx.set_command_sender(cmd_tx);

        let (oh_cmd_tx, oh_cmd_rx) = mpsc::unbounded_channel::<OpenHomeRxCommand>();
        openhome_rx.set_command_sender(oh_cmd_tx);

        let airplay_rx = Arc::new(AirPlayReceiverController::new());
        let (airplay_cmd_tx, airplay_cmd_rx) = std_mpsc::channel::<AirPlayRxCommand>();
        let spotify_rx = Arc::new(SpotifyReceiverController::new());
        let (spotify_cmd_tx, spotify_cmd_rx) = std_mpsc::channel::<SpotifyRxCommand>();

        let feed = LiveAudioRingFeed::new(44_100, 1024 * 1024);
        let feed_ref = Arc::clone(&feed);
        register_live_reader_factory(
            LIVE_PATH_KEY,
            Arc::new(move |path_and_query| {
                let rate = parse_query_rate(path_and_query);
                Some(Box::new(feed_ref.open_reader(rate)))
            }),
        );

        let default_routing = RoutingConfig {
            target_format: TargetFormat::Pcm192k,
            dsp_enabled: true,
            ai_restore_enabled: false,
            ai_restore_model: AiRestoreModel::FlashSr,
            universr_steps: 4,
            ai_use_cuda: false,
            filter_id: "precise-linear".to_string(),
            headroom_db: -3.0,
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::Gauss,
            adaptive_headroom: true,
            peq_bands: Vec::new(),
            peq_pre_gain_db: 0.0,
            convolution_ir_path: None,
            output_target: OutputTarget::WasapiExclusive {
                device_id: String::new(),
            },
        };

        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(6))
            .tcp_nodelay(true)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let engine = Arc::new(Self {
            runtime,
            http_client,
            stream_server,
            dlna_rx,
            openhome_rx,
            airplay_rx,
            airplay_cmd_tx,
            airplay_flush_epoch: Arc::new(AtomicU64::new(0)),
            airplay_fixed_volume: Arc::new(AtomicBool::new(false)),
            airplay_cover: Arc::new(Mutex::new(None)),
            spotify_rx,
            spotify_cmd_tx,
            mute_default_on_app_capture: Arc::new(AtomicBool::new(true)),
            app_capture_mute_guard: Arc::new(Mutex::new(None)),
            current_cover: Arc::new(Mutex::new((0, None))),
            upnp: UpnpClient::new(),
            exclusive: Arc::new(ExclusiveController::new()),
            shared: Arc::new(SharedOutputController::new()),
            asio: Arc::new(AsioController::new()),
            feed,
            active_dlna: Arc::new(Mutex::new(None)),
            snapshot: Arc::new(Mutex::new(EngineSnapshot::default())),
            routing: Arc::new(Mutex::new(default_routing)),
            active_source: Arc::new(Mutex::new(None)),
            dlna_pending: Arc::new(Mutex::new(DlnaPendingTracks::default())),
            local_queue: Arc::new(Mutex::new((Vec::new(), None))),
            volume_bits: Arc::new(AtomicU64::new(1.0f64.to_bits())),
            stop_flag: Arc::new(AtomicBool::new(false)),
            worker: Mutex::new(None),
        });

        engine.set_dlna_receiver_enabled(dlna_enabled);
        engine.set_openhome_receiver_enabled(openhome_enabled);
        engine.set_airplay_receiver_enabled(airplay_enabled);

        let engine_cmd = Arc::clone(&engine);
        thread::Builder::new()
            .name("roo-dlna-rx-cmd".to_string())
            .spawn(move || {
                run_dlna_command_loop(engine_cmd, cmd_rx);
            })
            .expect("spawn dlna rx command loop");

        let engine_oh = Arc::clone(&engine);
        thread::Builder::new()
            .name("roo-openhome-rx-cmd".to_string())
            .spawn(move || {
                run_openhome_command_loop(engine_oh, oh_cmd_rx);
            })
            .expect("spawn openhome rx command loop");

        let engine_airplay = Arc::clone(&engine);
        thread::Builder::new()
            .name("roo-airplay-rx-cmd".to_string())
            .spawn(move || {
                run_airplay_command_loop(engine_airplay, airplay_cmd_rx);
            })
            .expect("spawn airplay rx command loop");

        let engine_spotify = Arc::clone(&engine);
        thread::Builder::new()
            .name("roo-spotify-rx-cmd".to_string())
            .spawn(move || {
                run_spotify_command_loop(engine_spotify, spotify_cmd_rx);
            })
            .expect("spawn spotify rx command loop");

        engine
    }

    pub fn stream_port(&self) -> u16 {
        self.stream_server.port()
    }

    pub fn set_dlna_receiver_enabled(&self, enabled: bool) {
        if enabled {
            self.dlna_rx.start(&self.runtime);
        } else {
            self.dlna_rx.stop(&self.runtime);
        }
        self.snapshot.lock().unwrap().dlna_rx_enabled = enabled;
    }

    pub fn set_openhome_receiver_enabled(&self, enabled: bool) {
        if enabled {
            self.openhome_rx.start(&self.runtime);
        } else {
            self.openhome_rx.stop(&self.runtime);
        }
        self.snapshot.lock().unwrap().openhome_rx_enabled = enabled;
    }

    pub fn set_airplay_receiver_enabled(&self, enabled: bool) {
        if enabled {
            let ok = self
                .airplay_rx
                .start("rooUpscaler", self.airplay_cmd_tx.clone())
                .is_ok();
            self.snapshot.lock().unwrap().airplay_rx_enabled = ok;
        } else {
            self.airplay_rx.stop();
            self.snapshot.lock().unwrap().airplay_rx_enabled = false;
        }
    }

    pub fn set_airplay_fixed_volume(&self, fixed: bool) {
        self.airplay_fixed_volume.store(fixed, Ordering::SeqCst);
        self.snapshot.lock().unwrap().airplay_fixed_volume = fixed;
        if fixed {
            self.set_volume_gain(1.0);
        }
    }

    pub fn set_spotify_receiver_enabled(
        &self,
        enabled: bool,
        soloist_path: Option<&Path>,
        api_key: &str,
        device_name: &str,
    ) -> Result<(), String> {
        if enabled {
            let Some(bin_path) = soloist_path else {
                self.snapshot.lock().unwrap().spotify_rx_enabled = false;
                self.snapshot.lock().unwrap().spotify_rx_pid = None;
                return Err("找不到 soloist.exe，請先選擇 Soloist 執行檔".to_string());
            };
            match self.spotify_rx.start(
                bin_path,
                device_name,
                api_key,
                self.spotify_cmd_tx.clone(),
            ) {
                Ok(pid) => {
                    let mut snap = self.snapshot.lock().unwrap();
                    snap.spotify_rx_enabled = true;
                    snap.spotify_rx_pid = Some(pid);
                    Ok(())
                }
                Err(e) => {
                    let mut snap = self.snapshot.lock().unwrap();
                    snap.spotify_rx_enabled = false;
                    snap.spotify_rx_pid = None;
                    Err(e)
                }
            }
        } else {
            let active_pid = self.spotify_rx.active_pid();
            self.spotify_rx.stop();
            let stop_playback = {
                let mut snap = self.snapshot.lock().unwrap();
                snap.spotify_rx_enabled = false;
                snap.spotify_rx_pid = None;
                active_pid
                    .map(|p| snap.capture_device_id == format!("process:{}", p))
                    .unwrap_or(false)
            };
            if stop_playback {
                self.stop();
            }
            Ok(())
        }
    }

    pub fn spotify_control(&self, command: &str) {
        self.spotify_rx.send_command(command);
    }

    fn sync_app_capture_mute(&self, active_process_capture: bool) {
        let should_mute =
            active_process_capture && self.mute_default_on_app_capture.load(Ordering::SeqCst);
        let mut guard = self.app_capture_mute_guard.lock().unwrap();
        if should_mute {
            if guard.is_none() {
                *guard = DefaultRenderMuteGuard::acquire();
            }
        } else {
            *guard = None;
        }
    }

    pub fn set_mute_default_on_app_capture(&self, enabled: bool) {
        self.mute_default_on_app_capture
            .store(enabled, Ordering::SeqCst);
        let active_proc = {
            let snap = self.snapshot.lock().unwrap();
            matches!(
                snap.status,
                PlaybackStatus::Playing | PlaybackStatus::Decoding | PlaybackStatus::Paused
            ) && is_process_loopback_id(&snap.capture_device_id)
        };
        self.sync_app_capture_mute(active_proc);
    }

    pub fn update_routing(&self, routing: RoutingConfig) {
        let adaptive = routing.adaptive_headroom;
        *self.routing.lock().unwrap() = routing;
        self.snapshot.lock().unwrap().adaptive_headroom_enabled = adaptive;
    }

    pub fn set_local_queue(&self, paths: Vec<PathBuf>, start_idx: usize) {
        let idx = if start_idx < paths.len() {
            Some(start_idx)
        } else {
            None
        };
        *self.local_queue.lock().unwrap() = (paths, idx);
    }

    pub fn clear_local_queue(&self) {
        let mut q = self.local_queue.lock().unwrap();
        q.0.clear();
        q.1 = None;
        self.snapshot.lock().unwrap().active_queue_index = None;
    }

    pub fn list_filters() -> Vec<FilterDescriptor> {
        REGISTRY.list()
    }

    pub fn list_devices() -> Vec<RenderAudioDevice> {
        list_render_devices()
    }

    pub fn list_asio_devices() -> Vec<AsioDriverInfo> {
        list_asio_drivers()
    }

    pub fn open_asio_control_panel(&self, device_id: &str) -> Result<(), String> {
        self.asio.open_control_panel(device_id)
    }

    pub fn list_capture_devices() -> Vec<CaptureAudioDevice> {
        list_capture_devices()
            .into_iter()
            .filter(|d| !d.is_loopback)
            .collect()
    }

    pub fn list_capture_processes() -> Vec<CaptureAudioDevice> {
        list_capture_processes()
    }

    pub fn start_external_capture(
        &self,
        device_id: String,
        device_name: String,
        is_loopback: bool,
        routing: RoutingConfig,
    ) {
        self.start_external_capture_with_meta(
            device_id,
            device_name,
            is_loopback,
            String::new(),
            String::new(),
            None,
            routing,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start_external_capture_with_meta(
        &self,
        device_id: String,
        device_name: String,
        is_loopback: bool,
        artist: String,
        album: String,
        cover_url: Option<String>,
        routing: RoutingConfig,
    ) {
        let source = AudioSource::ExternalCapture {
            device_id,
            device_name,
            is_loopback,
            artist,
            album,
            cover_url,
        };
        self.play_source(source, 0.0, routing);
    }

    pub fn probe_device(device_id: Option<&str>) -> ProbeResult {
        probe_exclusive_device(device_id)
    }

    pub fn discover_dlna_blocking(&self) -> Vec<DlnaDevice> {
        let client = &self.http_client;
        self.runtime
            .block_on(discover_dlna_renderers_with_client(
                client,
                Duration::from_millis(2200),
            ))
    }

    pub fn snapshot(&self) -> EngineSnapshot {
        let mut snap = self.snapshot.lock().unwrap().clone();
        if let Some(pid) = snap.spotify_rx_pid {
            if snap.capture_device_id == format!("process:{}", pid) {
                if let Some(pos_sec) = self.spotify_rx.current_position_sec() {
                    snap.position_sec = pos_sec;
                }
            }
        }
        snap
    }

    pub fn current_cover_art(&self) -> (u64, Option<(Vec<u8>, &'static str)>) {
        self.current_cover.lock().unwrap().clone()
    }

    pub fn set_volume_gain(&self, gain: f64) {
        let clamped = gain.clamp(0.0, 1.0);
        self.volume_bits.store(clamped.to_bits(), Ordering::Relaxed);
        if let Some(dev) = self.active_dlna.lock().unwrap().clone() {
            let pct = (clamped * 100.0).round() as u8;
            let upnp = self.upnp.clone();
            self.runtime.spawn(async move {
                let _ = upnp.set_volume(&dev, pct).await;
            });
        }
    }

    pub fn stop(&self) {
        self.stop_internal(true);
    }

    fn stop_internal(&self, notify_openhome: bool) {
        let mut dlna_dev = self.active_dlna.lock().unwrap().take();
        if dlna_dev.is_none() {
            let st_active = matches!(
                self.snapshot.lock().unwrap().status,
                PlaybackStatus::Playing | PlaybackStatus::Paused | PlaybackStatus::Decoding
            );
            if st_active {
                if let OutputTarget::Dlna(dev) = &self.routing.lock().unwrap().output_target {
                    dlna_dev = Some(dev.clone());
                }
            }
        }
        self.stop_flag.store(true, Ordering::SeqCst);
        self.feed.close_stream();
        self.stream_server.close_active();
        self.exclusive.stop();
        self.shared.stop();
        self.asio.stop();
        if let Some(dev) = dlna_dev {
            let upnp = self.upnp.clone();
            let _ = self.runtime.block_on(async move {
                let _ = tokio::time::timeout(Duration::from_millis(2500), upnp.stop(&dev)).await;
            });
        }
        if let Some(handle) = self.worker.lock().unwrap().take() {
            let _ = handle.join();
        }
        if let Some(late_dev) = self.active_dlna.lock().unwrap().take() {
            let upnp = self.upnp.clone();
            let _ = self.runtime.block_on(async move {
                let _ =
                    tokio::time::timeout(Duration::from_millis(2500), upnp.stop(&late_dev)).await;
            });
        }
        let mut snap = self.snapshot.lock().unwrap();
        if !matches!(snap.status, PlaybackStatus::Error(_)) {
            snap.status = if snap.has_source {
                PlaybackStatus::Stopped
            } else {
                PlaybackStatus::Idle
            };
        }
        snap.position_sec = 0.0;
        snap.buffered_ms = 0;
        snap.ai_active = false;
        snap.ai_backend.clear();
        snap.gpu_active = false;
        snap.stream_url.clear();
        snap.capture_device_id.clear();
        let was_openhome = snap.source_kind == "OpenHome 接收";
        drop(snap);
        self.sync_app_capture_mute(false);
        set_current_cover_art_shared(&self.current_cover, &self.snapshot, None);
        self.dlna_rx.update_playback_progress("STOPPED", 0.0, None);
        if notify_openhome && was_openhome {
            self.openhome_rx
                .update_playback_progress("Stopped", 0.0, None, None, None);
        }
    }

    pub fn toggle_pause(&self) {
        let mode = self.snapshot.lock().unwrap().output_mode;
        let is_paused = match mode {
            OutputMode::WasapiExclusive => {
                let st = self.exclusive.state();
                if !st.busy {
                    return;
                }
                if st.paused {
                    self.exclusive.resume();
                    false
                } else {
                    self.exclusive.pause();
                    true
                }
            }
            OutputMode::WasapiShared => {
                let st = self.shared.state();
                if !st.busy {
                    return;
                }
                if st.paused {
                    self.shared.resume();
                    false
                } else {
                    self.shared.pause();
                    true
                }
            }
            OutputMode::Asio => {
                let st = self.asio.state();
                if !st.busy {
                    return;
                }
                if st.paused {
                    self.asio.resume();
                    false
                } else {
                    self.asio.pause();
                    true
                }
            }
            OutputMode::DlnaRenderer => {
                let Some(dev) = self.active_dlna.lock().unwrap().clone() else {
                    return;
                };
                let currently_paused =
                    matches!(self.snapshot.lock().unwrap().status, PlaybackStatus::Paused);
                let upnp = self.upnp.clone();
                let res = self.runtime.block_on(async move {
                    if currently_paused {
                        upnp.play(&dev).await
                    } else {
                        upnp.pause(&dev).await
                    }
                });
                if let Err(e) = res {
                    self.snapshot.lock().unwrap().status =
                        PlaybackStatus::Error(format!("DLNA 暫停/繼續失敗: {}", e));
                    return;
                }
                !currently_paused
            }
        };

        let mut snap = self.snapshot.lock().unwrap();
        snap.status = if is_paused {
            PlaybackStatus::Paused
        } else {
            PlaybackStatus::Playing
        };
        let dlna_st = if is_paused { "PAUSED_PLAYBACK" } else { "PLAYING" };
        let is_openhome = snap.source_kind == "OpenHome 接收";
        let pos = snap.position_sec;
        drop(snap);
        self.dlna_rx
            .update_playback_progress(dlna_st, pos, None);
        if is_openhome {
            self.openhome_rx
                .update_playback_progress(dlna_st, pos, None, None, None);
        }
    }

    fn set_paused_explicit(&self, want_paused: bool) {
        let currently_paused =
            matches!(self.snapshot.lock().unwrap().status, PlaybackStatus::Paused);
        if currently_paused != want_paused {
            self.toggle_pause();
        }
    }

    pub fn play_file(&self, path: PathBuf, routing: RoutingConfig) {
        let source = AudioSource::LocalFile { path };
        self.play_source(source, 0.0, routing);
    }

    pub fn play_or_replay_active(&self, routing: RoutingConfig) {
        self.update_routing(routing.clone());
        let src_opt = self.active_source.lock().unwrap().clone();
        if let Some(src) = src_opt {
            if let AudioSource::AirPlayStream { session_id, .. } = &src {
                if self.airplay_rx.status().session_id != *session_id {
                    return;
                }
            }
            self.play_source(src, 0.0, routing);
        }
    }

    pub fn restart_if_active(&self, routing: RoutingConfig) {
        self.update_routing(routing.clone());
        let active = matches!(
            self.snapshot.lock().unwrap().status,
            PlaybackStatus::Playing | PlaybackStatus::Decoding | PlaybackStatus::Paused
        );
        if active {
            self.play_or_replay_active(routing);
        }
    }

    pub fn play_source(&self, source: AudioSource, start_sec: f64, routing: RoutingConfig) {
        self.update_routing(routing.clone());
        *self.active_source.lock().unwrap() = Some(source.clone());
        self.stop_internal(false);

        let dsp_cfg = routing.dsp_config();
        let (output_mode, dlna_name) = match &routing.output_target {
            OutputTarget::WasapiExclusive { .. } => (OutputMode::WasapiExclusive, String::new()),
            OutputTarget::WasapiShared { .. } => (OutputMode::WasapiShared, String::new()),
            OutputTarget::Asio { .. } => (OutputMode::Asio, String::new()),
            OutputTarget::Dlna(dev) => (OutputMode::DlnaRenderer, dev.display_name()),
        };

        let display_name = source.display_title();
        let kind_label = source.kind_label().to_string();
        let is_dsf_passthrough = is_local_dsf_source(&source);
        let initial_q_idx = match &source {
            AudioSource::LocalFile { path } => {
                let q = self.local_queue.lock().unwrap();
                q.1.filter(|&idx| q.0.get(idx) == Some(path))
            }
            _ => {
                self.local_queue.lock().unwrap().1 = None;
                None
            }
        };

        if is_dsf_passthrough {
            if output_mode == OutputMode::WasapiShared {
                let mut snap = self.snapshot.lock().unwrap();
                snap.source_kind = kind_label;
                snap.file_name = display_name;
                snap.has_source = true;
                snap.output_mode = output_mode;
                snap.dlna_target_name = dlna_name;
                snap.status = PlaybackStatus::Error(
                    "DSF 原生直通不支援 WASAPI 共用模式；請改選 ASIO、DLNA 音響或 WASAPI 獨占模式"
                        .to_string(),
                );
                return;
            }
        } else {
            if matches!(output_mode, OutputMode::WasapiExclusive | OutputMode::WasapiShared)
                && dsp_cfg.enabled
                && routing.target_format.is_native_dsd()
            {
                let mut snap = self.snapshot.lock().unwrap();
                snap.source_kind = kind_label;
                snap.file_name = display_name;
                snap.has_source = true;
                snap.output_mode = output_mode;
                snap.dlna_target_name = dlna_name;
                snap.status = PlaybackStatus::Error(
                    "Native DSD 位元流僅支援 ASIO 或 DLNA 音響；本機 WASAPI 請改選 DSD64 (DoP) 或 PCM 升頻"
                        .to_string(),
                );
                return;
            }

            if output_mode == OutputMode::WasapiShared && !dsp_cfg.dsd_mode.trim().is_empty() {
                let mut snap = self.snapshot.lock().unwrap();
                snap.source_kind = kind_label;
                snap.file_name = display_name;
                snap.has_source = true;
                snap.output_mode = output_mode;
                snap.dlna_target_name = dlna_name;
                snap.status = PlaybackStatus::Error(
                    "WASAPI 共用模式經由系統混音器，無法直出 DoP DSD；請改選 WASAPI 獨占模式或切換回 PCM 升頻"
                        .to_string(),
                );
                return;
            }

            if output_mode == OutputMode::DlnaRenderer
                && dsp_cfg.enabled
                && routing.target_format.is_dop()
            {
                let mut snap = self.snapshot.lock().unwrap();
                snap.source_kind = kind_label;
                snap.file_name = display_name;
                snap.has_source = true;
                snap.output_mode = output_mode;
                snap.dlna_target_name = dlna_name;
                snap.status = PlaybackStatus::Error(
                    "DLNA 音響不支援透過 audio/wav 傳送 DoP DSD；請改選 Native DSD (DSF) 或 PCM 升頻"
                        .to_string(),
                );
                return;
            }
        }

        let (meta_title, meta_artist, meta_album) = source.track_metadata();
        {
            let mut snap = self.snapshot.lock().unwrap();
            snap.status = PlaybackStatus::Decoding;
            snap.source_kind = kind_label;
            snap.file_name = display_name.clone();
            snap.track_title = meta_title;
            snap.track_artist = meta_artist;
            snap.track_album = meta_album;
            snap.track_duration_sec = None;
            snap.has_source = true;
            snap.input_rate = 0;
            snap.output_rate = 0;
            snap.dsd_rate = 0;
            snap.stream_rate = 0;
            snap.ai_active = false;
            snap.gpu_active = false;
            snap.position_sec = start_sec.max(0.0);
            snap.underruns = 0;
            snap.buffered_ms = 0;
            snap.output_mode = output_mode;
            snap.dlna_target_name = dlna_name;
            snap.stream_url.clear();
            snap.active_queue_index = initial_q_idx;
            snap.capture_device_id = match &source {
                AudioSource::ExternalCapture { device_id, .. } => device_id.clone(),
                _ => String::new(),
            };
        }

        self.stop_flag.store(false, Ordering::SeqCst);
        let initial_openhome = matches!(&source, AudioSource::OpenHomeUrl { .. });
        self.dlna_rx
            .update_playback_progress("TRANSITIONING", start_sec.max(0.0), None);
        if initial_openhome {
            self.openhome_rx
                .update_playback_progress("Buffering", start_sec.max(0.0), None, None, None);
        }

        let runtime = Arc::clone(&self.runtime);
        let http_client = self.http_client.clone();
        let stream_server = Arc::clone(&self.stream_server);
        let dlna_rx = Arc::clone(&self.dlna_rx);
        let openhome_rx = Arc::clone(&self.openhome_rx);
        let airplay_pcm_queue = self.airplay_rx.pcm_queue();
        let airplay_flush_epoch = Arc::clone(&self.airplay_flush_epoch);
        let airplay_cover = Arc::clone(&self.airplay_cover);
        let current_cover = Arc::clone(&self.current_cover);
        let upnp = self.upnp.clone();
        let exclusive = Arc::clone(&self.exclusive);
        let shared = Arc::clone(&self.shared);
        let asio = Arc::clone(&self.asio);
        let feed = Arc::clone(&self.feed);
        let active_dlna = Arc::clone(&self.active_dlna);
        let snapshot = Arc::clone(&self.snapshot);
        let volume_bits = Arc::clone(&self.volume_bits);
        let stop_flag = Arc::clone(&self.stop_flag);
        let dlna_pending = Arc::clone(&self.dlna_pending);
        let local_queue = Arc::clone(&self.local_queue);
        let routing_arc = Arc::clone(&self.routing);
        let active_source_arc = Arc::clone(&self.active_source);
        let app_capture_mute_guard = Arc::clone(&self.app_capture_mute_guard);

        let is_app_capture = matches!(
            &source,
            AudioSource::ExternalCapture { device_id, .. } if is_process_loopback_id(device_id)
        );
        self.sync_app_capture_mute(is_app_capture);

        let handle = thread::Builder::new()
            .name("roo-upscaler-dsp".to_string())
            .spawn(move || {
                roo_dsp::set_macos_dsp_thread_qos();
                let _mmcss_guard = MmcssProAudioGuard::enter();
                let mut current_source = source;
                let mut current_start = start_sec;
                let mut current_routing = routing;
                let mut gapless_session: Option<GaplessOutputSession> = None;
                let prefetch_slot = HttpPrefetchSlot::new();

                loop {
                    let completed_naturally = run_upscale_worker(
                        &current_source,
                        current_start,
                        &display_name_for(&current_source),
                        current_routing.target_format,
                        current_routing.dsp_config(),
                        &current_routing.output_target,
                        &runtime,
                        &http_client,
                        &stream_server,
                        &dlna_rx,
                        &openhome_rx,
                        &dlna_pending,
                        &prefetch_slot,
                        &airplay_pcm_queue,
                        &airplay_flush_epoch,
                        &airplay_cover,
                        &current_cover,
                        &upnp,
                        &exclusive,
                        &shared,
                        &asio,
                        &feed,
                        &active_dlna,
                        &snapshot,
                        &volume_bits,
                        &stop_flag,
                        &mut gapless_session,
                    );

                    if !completed_naturally || stop_flag.load(Ordering::SeqCst) {
                        if let Some(sess) = gapless_session.take() {
                            drain_and_close_gapless_session(
                                sess,
                                &runtime,
                                &upnp,
                                &exclusive,
                                &shared,
                                &asio,
                                &feed,
                                &active_dlna,
                                &stream_server,
                                &dlna_rx,
                                &snapshot,
                                &stop_flag,
                            );
                        }
                        break;
                    }

                    let next_item: Option<(AudioSource, Option<usize>)> =
                        if matches!(&current_source, AudioSource::OpenHomeUrl { .. }) {
                            openhome_rx.advance_next_on_eof().map(|track| {
                                (
                                    AudioSource::OpenHomeUrl {
                                        track_id: track.id,
                                        uri: track.uri,
                                        title: track.title,
                                        artist: track.artist,
                                        album: track.album,
                                        cover_url: track.cover_url,
                                    },
                                    None,
                                )
                            })
                        } else if let Some(dlna_next) = dlna_pending.lock().unwrap().queued_next.take() {
                            Some((dlna_next, None))
                        } else if matches!(&current_source, AudioSource::LocalFile { .. }) {
                            let mut q = local_queue.lock().unwrap();
                            if let Some(idx) = q.1 {
                                let next_idx = idx + 1;
                                if let Some(path) = q.0.get(next_idx).cloned() {
                                    q.1 = Some(next_idx);
                                    Some((AudioSource::LocalFile { path }, Some(next_idx)))
                                } else {
                                    q.1 = None;
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                    let Some((next, next_q_idx)) = next_item else {
                        if let Some(sess) = gapless_session.take() {
                            drain_and_close_gapless_session(
                                sess,
                                &runtime,
                                &upnp,
                                &exclusive,
                                &shared,
                                &asio,
                                &feed,
                                &active_dlna,
                                &stream_server,
                                &dlna_rx,
                                &snapshot,
                                &stop_flag,
                            );
                        }
                        break;
                    };

                    current_source = next.clone();
                    current_start = 0.0;
                    current_routing = routing_arc.lock().unwrap().clone();
                    *active_source_arc.lock().unwrap() = Some(next.clone());
                    {
                        let mut snap = snapshot.lock().unwrap();
                        snap.source_kind = current_source.kind_label().to_string();
                        snap.file_name = current_source.display_title();
                        snap.position_sec = 0.0;
                        snap.active_queue_index = next_q_idx;
                    }
                }
                *app_capture_mute_guard.lock().unwrap() = None;
            })
            .expect("spawn audio engine worker");

        *self.worker.lock().unwrap() = Some(handle);
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.spotify_rx.stop();
        *self.app_capture_mute_guard.lock().unwrap() = None;
    }
}

fn display_name_for(source: &AudioSource) -> String {
    source.display_title()
}

fn run_dlna_command_loop(
    engine: Arc<AudioEngine>,
    mut cmd_rx: mpsc::UnboundedReceiver<DlnaRxCommand>,
) {
    while let Some(cmd) = cmd_rx.blocking_recv() {
        match cmd {
            DlnaRxCommand::LoadTrack {
                session_id,
                uri,
                title,
                artist,
                album,
                cover_url,
            } => {
                let src = AudioSource::DlnaUrl {
                    session_id,
                    uri,
                    title,
                    artist,
                    album,
                    cover_url,
                };
                {
                    let mut p = engine.dlna_pending.lock().unwrap();
                    p.current = Some(src.clone());
                    p.queued_next = None;
                }
                *engine.active_source.lock().unwrap() = Some(src.clone());
                let mut snap = engine.snapshot.lock().unwrap();
                snap.source_kind = src.kind_label().to_string();
                snap.file_name = src.display_title();
                snap.has_source = true;
            }
            DlnaRxCommand::QueueNext {
                uri,
                title,
                artist,
                album,
                cover_url,
            } => {
                let sid = engine.dlna_rx.state_snapshot().session_id;
                engine.dlna_pending.lock().unwrap().queued_next = Some(AudioSource::DlnaUrl {
                    session_id: sid,
                    uri,
                    title,
                    artist,
                    album,
                    cover_url,
                });
            }
            DlnaRxCommand::Play { session_id } => {
                let is_paused_same = {
                    let st = engine.snapshot.lock().unwrap();
                    let active = engine.active_source.lock().unwrap().clone();
                    matches!(st.status, PlaybackStatus::Paused)
                        && matches!(active, Some(AudioSource::DlnaUrl { session_id: sid, .. }) if sid == session_id)
                };
                if is_paused_same {
                    engine.set_paused_explicit(false);
                } else {
                    let pending = engine.dlna_pending.lock().unwrap().current.clone();
                    if let Some(src) = pending {
                        let routing = engine.routing.lock().unwrap().clone();
                        engine.play_source(src, 0.0, routing);
                    }
                }
            }
            DlnaRxCommand::Pause => {
                engine.set_paused_explicit(true);
            }
            DlnaRxCommand::Stop => {
                engine.stop();
            }
            DlnaRxCommand::Seek { seconds } => {
                let src = engine.active_source.lock().unwrap().clone();
                if let Some(src @ AudioSource::DlnaUrl { .. }) = src {
                    let routing = engine.routing.lock().unwrap().clone();
                    engine.play_source(src, seconds, routing);
                }
            }
            DlnaRxCommand::Volume(vol) => {
                engine.set_volume_gain(vol as f64 / 100.0);
            }
            DlnaRxCommand::Mute(muted) => {
                if muted {
                    engine.set_volume_gain(0.0);
                } else {
                    let vol = engine.dlna_rx.state_snapshot().volume;
                    engine.set_volume_gain(vol as f64 / 100.0);
                }
            }
        }
    }
}

fn run_openhome_command_loop(
    engine: Arc<AudioEngine>,
    mut cmd_rx: mpsc::UnboundedReceiver<OpenHomeRxCommand>,
) {
    while let Some(cmd) = cmd_rx.blocking_recv() {
        match cmd {
            OpenHomeRxCommand::PlayTrack {
                track_id,
                uri,
                title,
                artist,
                album,
                cover_url,
                start_sec,
            } => {
                let src = AudioSource::OpenHomeUrl {
                    track_id,
                    uri,
                    title,
                    artist,
                    album,
                    cover_url,
                };
                let routing = engine.routing.lock().unwrap().clone();
                engine.play_source(src, start_sec, routing);
            }
            OpenHomeRxCommand::Resume => {
                let cur_id = engine.openhome_rx.state_snapshot().current_id;
                let is_paused_oh = {
                    let st = engine.snapshot.lock().unwrap();
                    let active = engine.active_source.lock().unwrap().clone();
                    matches!(st.status, PlaybackStatus::Paused)
                        && matches!(active, Some(AudioSource::OpenHomeUrl { track_id, .. }) if track_id == cur_id)
                };
                if is_paused_oh {
                    engine.set_paused_explicit(false);
                } else if let Some(track) = engine.openhome_rx.current_track() {
                    let routing = engine.routing.lock().unwrap().clone();
                    engine.play_source(
                        AudioSource::OpenHomeUrl {
                            track_id: track.id,
                            uri: track.uri,
                            title: track.title,
                            artist: track.artist,
                            album: track.album,
                            cover_url: track.cover_url,
                        },
                        0.0,
                        routing,
                    );
                }
            }
            OpenHomeRxCommand::Pause => {
                let is_playing_oh = {
                    let active = engine.active_source.lock().unwrap().clone();
                    matches!(active, Some(AudioSource::OpenHomeUrl { .. }))
                };
                if is_playing_oh {
                    engine.set_paused_explicit(true);
                }
            }
            OpenHomeRxCommand::Stop => {
                let is_oh = {
                    let active = engine.active_source.lock().unwrap().clone();
                    matches!(active, Some(AudioSource::OpenHomeUrl { .. }))
                };
                if is_oh {
                    engine.stop();
                }
            }
            OpenHomeRxCommand::Seek { seconds } => {
                let src = engine.active_source.lock().unwrap().clone();
                if let Some(src @ AudioSource::OpenHomeUrl { .. }) = src {
                    let routing = engine.routing.lock().unwrap().clone();
                    engine.play_source(src, seconds, routing);
                }
            }
            OpenHomeRxCommand::Volume(vol) => {
                engine.set_volume_gain(vol as f64 / 100.0);
            }
            OpenHomeRxCommand::Mute(muted) => {
                if muted {
                    engine.set_volume_gain(0.0);
                } else {
                    let vol = engine.openhome_rx.state_snapshot().volume;
                    engine.set_volume_gain(vol as f64 / 100.0);
                }
            }
        }
    }
}

fn run_airplay_command_loop(
    engine: Arc<AudioEngine>,
    cmd_rx: std_mpsc::Receiver<AirPlayRxCommand>,
) {
    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            AirPlayRxCommand::StartStream {
                session_id,
                client_name,
                codec,
            } => {
                {
                    let mut cov = engine.airplay_cover.lock().unwrap();
                    if cov.as_ref().is_some_and(|(sid, _, _)| *sid != session_id) {
                        *cov = None;
                    }
                }
                let src = AudioSource::AirPlayStream {
                    session_id,
                    client_name,
                    codec,
                    title: String::new(),
                    artist: String::new(),
                    album: String::new(),
                };
                let routing = engine.routing.lock().unwrap().clone();
                engine.play_source(src, 0.0, routing);
            }
            AirPlayRxCommand::Flush {
                session_id,
                flush_epoch,
            } => {
                let is_active = matches!(
                    &*engine.active_source.lock().unwrap(),
                    Some(AudioSource::AirPlayStream { session_id: sid, .. }) if *sid == session_id
                );
                if is_active {
                    engine
                        .airplay_flush_epoch
                        .store(flush_epoch, Ordering::SeqCst);
                }
            }
            AirPlayRxCommand::Metadata {
                session_id,
                title,
                artist,
                album,
            } => {
                let updated_title = {
                    let mut guard = engine.active_source.lock().unwrap();
                    if let Some(AudioSource::AirPlayStream {
                        session_id: sid,
                        title: t,
                        artist: a,
                        album: al,
                        ..
                    }) = guard.as_mut()
                    {
                        if *sid == session_id {
                            *t = title;
                            *a = artist;
                            *al = album;
                            Some(AudioSource::AirPlayStream {
                                session_id: *sid,
                                client_name: String::new(),
                                codec: String::new(),
                                title: t.clone(),
                                artist: a.clone(),
                                album: al.clone(),
                            }
                            .display_title())
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                };
                if let Some(name) = updated_title {
                    engine.snapshot.lock().unwrap().file_name = name;
                }
            }
            AirPlayRxCommand::CoverArt {
                session_id,
                mime,
                data,
            } => {
                *engine.airplay_cover.lock().unwrap() = Some((session_id, data.clone(), mime));
                set_current_cover_art_shared(
                    &engine.current_cover,
                    &engine.snapshot,
                    Some((data.clone(), mime)),
                );
                engine.stream_server.set_cover_art(Some((data, mime)));
            }
            AirPlayRxCommand::Volume(linear) => {
                if engine.airplay_fixed_volume.load(Ordering::Relaxed) {
                    engine.set_volume_gain(1.0);
                } else {
                    engine.set_volume_gain(linear);
                }
            }
            AirPlayRxCommand::StopStream { session_id } => {
                {
                    let mut cov = engine.airplay_cover.lock().unwrap();
                    if cov.as_ref().is_some_and(|(sid, _, _)| *sid == session_id) {
                        *cov = None;
                    }
                }
                let should_stop = matches!(
                    &*engine.active_source.lock().unwrap(),
                    Some(AudioSource::AirPlayStream { session_id: sid, .. }) if *sid == session_id
                );
                if should_stop {
                    engine.stop();
                }
            }
        }
    }
}

fn fetch_spotify_cover_async(engine: &Arc<AudioEngine>, url: String) {
    let client = engine.http_client.clone();
    let current_cover = Arc::clone(&engine.current_cover);
    let snapshot = Arc::clone(&engine.snapshot);
    let stream_server = Arc::clone(&engine.stream_server);
    engine.runtime.spawn(async move {
        if let Ok(resp) = client.get(&url).send().await {
            if let Ok(bytes) = resp.bytes().await {
                if !bytes.is_empty() {
                    let mime = if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47]) {
                        "image/png"
                    } else {
                        "image/jpeg"
                    };
                    let data = bytes.to_vec();
                    set_current_cover_art_shared(
                        &current_cover,
                        &snapshot,
                        Some((data.clone(), mime)),
                    );
                    stream_server.set_cover_art(Some((data, mime)));
                }
            }
        }
    });
}

fn run_spotify_command_loop(
    engine: Arc<AudioEngine>,
    cmd_rx: std_mpsc::Receiver<SpotifyRxCommand>,
) {
    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            SpotifyRxCommand::Started {
                pid,
                title,
                artist,
                album,
                cover_url,
                duration_sec,
            } => {
                let dev_id = format!("process:{}", pid);
                let routing = engine.routing.lock().unwrap().clone();
                let meta_title = if title.eq_ignore_ascii_case("Spotify Connect") {
                    String::new()
                } else {
                    title.clone()
                };
                let meta_artist = artist.clone();
                let meta_album = album.clone();
                engine.start_external_capture_with_meta(
                    dev_id,
                    title,
                    true,
                    artist,
                    album,
                    cover_url,
                    routing,
                );
                {
                    let mut snap = engine.snapshot.lock().unwrap();
                    snap.track_title = meta_title;
                    snap.track_artist = meta_artist;
                    snap.track_album = meta_album;
                    snap.track_duration_sec = duration_sec;
                }
            }
            SpotifyRxCommand::Metadata {
                pid,
                title,
                artist,
                album,
                cover_url,
                duration_sec,
            } => {
                let dev_id = format!("process:{}", pid);
                let still_capturing_spotify = {
                    let snap = engine.snapshot.lock().unwrap();
                    snap.capture_device_id == dev_id
                };
                if !still_capturing_spotify {
                    continue;
                }
                let routing = engine.routing.lock().unwrap().clone();
                let is_dlna = matches!(routing.output_target, OutputTarget::Dlna(_));
                let meta_title = if title.eq_ignore_ascii_case("Spotify Connect") {
                    String::new()
                } else {
                    title.clone()
                };
                let meta_artist = artist.clone();
                let meta_album = album.clone();
                if is_dlna {
                    engine.start_external_capture_with_meta(
                        dev_id,
                        title,
                        true,
                        artist,
                        album,
                        cover_url,
                        routing,
                    );
                    let mut snap = engine.snapshot.lock().unwrap();
                    snap.track_title = meta_title;
                    snap.track_artist = meta_artist;
                    snap.track_album = meta_album;
                    snap.track_duration_sec = duration_sec;
                } else {
                    if let Some(url) = cover_url {
                        fetch_spotify_cover_async(&engine, url);
                    }
                    let display = if artist.is_empty() {
                        title
                    } else {
                        format!("{} — {}", title, artist)
                    };
                    let mut snap = engine.snapshot.lock().unwrap();
                    snap.file_name = display;
                    snap.track_title = meta_title;
                    snap.track_artist = meta_artist;
                    snap.track_album = meta_album;
                    snap.track_duration_sec = duration_sec;
                }
            }
            SpotifyRxCommand::Paused => {}
            SpotifyRxCommand::Exited { reason } => {
                let stop_playback = {
                    let mut snap = engine.snapshot.lock().unwrap();
                    let was_capturing = snap
                        .spotify_rx_pid
                        .map(|p| snap.capture_device_id == format!("process:{}", p))
                        .unwrap_or(false);
                    snap.spotify_rx_enabled = false;
                    snap.spotify_rx_pid = None;
                    was_capturing
                };
                if stop_playback {
                    engine.stop();
                }
                if let Some(err) = reason {
                    engine.snapshot.lock().unwrap().status = PlaybackStatus::Error(err);
                }
            }
        }
    }
}

fn calc_stream_rate(pipeline: &RealtimeDspPipeline) -> u32 {
    if pipeline.dsd_rate() > 0 {
        (pipeline.dsd_rate() / 16).max(176_400)
    } else {
        pipeline.output_rate()
    }
}

fn pack_dsf_blocks_to_dop(
    dsf_bytes: &[u8],
    dop_frame_idx: &mut usize,
    out_dop: &mut Vec<u8>,
) {
    out_dop.clear();
    let num_blocks = dsf_bytes.len() / 8192;
    if num_blocks == 0 {
        return;
    }
    out_dop.reserve(num_blocks * 2048 * 6);
    for b in 0..num_blocks {
        let left_off = b * 8192;
        let right_off = left_off + 4096;
        let written = pack_dsd_pair_to_dop_frames(
            &dsf_bytes[left_off..left_off + 4096],
            &dsf_bytes[right_off..right_off + 4096],
            true,
            *dop_frame_idx,
            2048,
            out_dop,
        );
        *dop_frame_idx += written;
    }
}

fn same_dsp_session_config(a: &RealtimeDspConfig, b: &RealtimeDspConfig) -> bool {
    a.enabled == b.enabled
        && a.target_rate == b.target_rate
        && a.filter_name == b.filter_name
        && (a.headroom_db - b.headroom_db).abs() < 1e-6
        && a.dsd_mode == b.dsd_mode
        && a.dsd_order == b.dsd_order
        && a.dsd_48k == b.dsd_48k
        && a.dither_type == b.dither_type
        && a.ai_restore_enabled == b.ai_restore_enabled
        && a.ai_restore_model == b.ai_restore_model
        && a.universr_steps == b.universr_steps
        && a.ai_use_cuda == b.ai_use_cuda
        && a.adaptive_headroom == b.adaptive_headroom
        && a.peq_bands == b.peq_bands
        && (a.peq_pre_gain_db - b.peq_pre_gain_db).abs() < 1e-6
        && a.convolution_ir_path == b.convolution_ir_path
}

struct GaplessOutputSession {
    input_rate: u32,
    target_format: TargetFormat,
    dsp_cfg: RealtimeDspConfig,
    target_key: OutputTargetKey,
    pipeline: RealtimeDspPipeline,
    active_gen: u64,
    http_stream: Option<Arc<LiveHttpStream>>,
    stream_bps: u64,
    high_water_bytes: usize,
    dop_frame_idx: usize,
    native_dsd_stream: bool,
    is_pcm32: bool,
    pos_offset_bits: Arc<AtomicU64>,
    last_hw_sec_bits: Arc<AtomicU64>,
    is_openhome_flag: Arc<AtomicBool>,
}

impl GaplessOutputSession {
    fn buffered_bytes(&self, feed: &LiveAudioRingFeed) -> usize {
        if let Some(live) = &self.http_stream {
            live.buffered_bytes()
        } else {
            feed.buffered_bytes()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn drain_and_close_gapless_session(
    session: GaplessOutputSession,
    runtime: &Arc<tokio::runtime::Runtime>,
    upnp: &UpnpClient,
    exclusive: &Arc<ExclusiveController>,
    shared: &Arc<SharedOutputController>,
    asio: &Arc<AsioController>,
    feed: &Arc<LiveAudioRingFeed>,
    active_dlna: &Arc<Mutex<Option<DlnaDevice>>>,
    stream_server: &Arc<StreamServer>,
    dlna_rx: &Arc<DlnaReceiverController>,
    snapshot: &Arc<Mutex<EngineSnapshot>>,
    stop_flag: &Arc<AtomicBool>,
) {
    if let Some(live) = session.http_stream {
        live.mark_eof();
        let dlna_dev = active_dlna.lock().unwrap().clone();
        while !stop_flag.load(Ordering::SeqCst) {
            let buffered = live.buffered_bytes();
            snapshot.lock().unwrap().buffered_ms =
                ((buffered as u64 * 1000) / session.stream_bps.max(1)) as u32;

            if let Some(dev) = &dlna_dev {
                let (state_res, pos_res) = runtime.block_on(async {
                    let st = upnp.get_transport_state(dev).await;
                    let pos = upnp.get_position_secs(dev).await;
                    (st, pos)
                });
                if let Ok(Some(sec)) = pos_res {
                    let offset = f64::from_bits(session.pos_offset_bits.load(Ordering::Relaxed));
                    let total_pos = (sec + offset).max(0.0);
                    snapshot.lock().unwrap().position_sec = total_pos;
                    dlna_rx.update_playback_progress("PLAYING", total_pos, None);
                }
                if let Ok(st) = state_res {
                    let upper = st.to_ascii_uppercase();
                    if upper == "STOPPED" && buffered == 0 {
                        let mut snap = snapshot.lock().unwrap();
                        snap.status = PlaybackStatus::Stopped;
                        snap.ai_active = false;
                        snap.ai_backend.clear();
                        snap.gpu_active = false;
                        dlna_rx.update_playback_progress("STOPPED", 0.0, None);
                        break;
                    } else if upper == "PAUSED_PLAYBACK" {
                        let pos = {
                            let mut snap = snapshot.lock().unwrap();
                            snap.status = PlaybackStatus::Paused;
                            snap.position_sec
                        };
                        dlna_rx.update_playback_progress("PAUSED_PLAYBACK", pos, None);
                    } else if upper == "PLAYING" {
                        snapshot.lock().unwrap().status = PlaybackStatus::Playing;
                    }
                }
            } else if buffered == 0 {
                break;
            }
            thread::sleep(Duration::from_millis(500));
        }
        *active_dlna.lock().unwrap() = None;
        stream_server.close_active();
    } else {
        while !stop_flag.load(Ordering::SeqCst) && feed.buffered_bytes() > 0 {
            let busy = match &session.target_key {
                OutputTargetKey::WasapiExclusive(_) => exclusive.is_busy(),
                OutputTargetKey::WasapiShared(_) => shared.is_busy(),
                OutputTargetKey::Asio(_) => asio.is_busy(),
                OutputTargetKey::Dlna(_) => false,
            };
            if !busy {
                break;
            }
            let buffered = feed.buffered_bytes();
            snapshot.lock().unwrap().buffered_ms =
                ((buffered as u64 * 1000) / session.stream_bps.max(1)) as u32;
            thread::sleep(Duration::from_millis(20));
        }

        if !stop_flag.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(120));
        }
        feed.close_stream();

        while !stop_flag.load(Ordering::SeqCst) {
            let busy = match &session.target_key {
                OutputTargetKey::WasapiExclusive(_) => exclusive.is_busy(),
                OutputTargetKey::WasapiShared(_) => shared.is_busy(),
                OutputTargetKey::Asio(_) => asio.is_busy(),
                OutputTargetKey::Dlna(_) => false,
            };
            if !busy {
                break;
            }
            thread::sleep(Duration::from_millis(30));
        }
        dlna_rx.update_playback_progress("STOPPED", 0.0, None);
        if !stop_flag.load(Ordering::SeqCst) {
            let mut snap = snapshot.lock().unwrap();
            if !matches!(snap.status, PlaybackStatus::Error(_)) {
                snap.status = PlaybackStatus::Stopped;
                snap.ai_active = false;
                snap.ai_backend.clear();
                snap.gpu_active = false;
            }
        }
    }
}

const LOCAL_START_PREROLL_MS: u32 = 500;
const DLNA_START_PREROLL_MS: u32 = 900;

fn build_aligned_silence_bytes(
    stream_bps: u64,
    dsd_rate: u32,
    duration_ms: u32,
    is_native_dsd: bool,
    is_dop: bool,
    is_pcm32: bool,
    dop_frame_idx: &mut usize,
) -> Vec<u8> {
    if duration_ms == 0 || stream_bps == 0 {
        return Vec::new();
    }
    if is_native_dsd {
        let blocks = ((stream_bps * duration_ms as u64) / 1000)
            .div_ceil(8192)
            .max(1) as usize;
        vec![0x69u8; blocks * 8192]
    } else if is_dop {
        let dsd_bps = (dsd_rate as u64 / 4).max(1);
        let blocks = ((dsd_bps * duration_ms as u64) / 1000)
            .div_ceil(8192)
            .max(1) as usize;
        let raw_dsd = vec![0x69u8; blocks * 8192];
        let mut out = Vec::new();
        pack_dsf_blocks_to_dop(&raw_dsd, dop_frame_idx, &mut out);
        out
    } else if is_pcm32 {
        let bytes = ((stream_bps * duration_ms as u64) / 1000)
            .div_ceil(8)
            .max(1) as usize
            * 8;
        vec![0u8; bytes]
    } else {
        let bytes = ((stream_bps * duration_ms as u64) / 1000)
            .div_ceil(6)
            .max(1) as usize
            * 6;
        vec![0u8; bytes]
    }
}

struct UpscalePump<'a> {
    start_sec: f64,
    track_title: &'a str,
    track_artist: Option<String>,
    track_album: Option<String>,
    cover_art: Option<(Vec<u8>, &'static str)>,
    remote_cover_url: Option<String>,
    target_format: TargetFormat,
    dsp_cfg: RealtimeDspConfig,
    target: &'a OutputTarget,
    runtime: &'a Arc<tokio::runtime::Runtime>,
    stream_server: &'a Arc<StreamServer>,
    dlna_rx: &'a Arc<DlnaReceiverController>,
    openhome_rx: &'a Arc<OpenHomeReceiverController>,
    is_openhome: bool,
    upnp: &'a UpnpClient,
    exclusive: &'a Arc<ExclusiveController>,
    shared: &'a Arc<SharedOutputController>,
    asio: &'a Arc<AsioController>,
    feed: &'a Arc<LiveAudioRingFeed>,
    active_dlna: &'a Arc<Mutex<Option<DlnaDevice>>>,
    snapshot: &'a Arc<Mutex<EngineSnapshot>>,
    volume_bits: &'a Arc<AtomicU64>,
    stop_flag: &'a Arc<AtomicBool>,
    session: &'a mut Option<GaplessOutputSession>,
    bound_to_session: bool,
    dsp_buf: Vec<u8>,
    dop_buf: Vec<u8>,
    skipped_frames: u64,
    is_dlna: bool,
    is_live_input: bool,
    native_dsd_stream: bool,
    dlna_play_elapsed_sec: f64,
    dlna_last_tick: Instant,
    dlna_last_pos_report: Instant,
    dlna_preroll_sec: f64,
}

impl<'a> UpscalePump<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        start_sec: f64,
        track_title: &'a str,
        track_artist: Option<String>,
        track_album: Option<String>,
        cover_art: Option<(Vec<u8>, &'static str)>,
        remote_cover_url: Option<String>,
        target_format: TargetFormat,
        dsp_cfg: RealtimeDspConfig,
        target: &'a OutputTarget,
        runtime: &'a Arc<tokio::runtime::Runtime>,
        stream_server: &'a Arc<StreamServer>,
        dlna_rx: &'a Arc<DlnaReceiverController>,
        openhome_rx: &'a Arc<OpenHomeReceiverController>,
        is_openhome: bool,
        is_live_input: bool,
        upnp: &'a UpnpClient,
        exclusive: &'a Arc<ExclusiveController>,
        shared: &'a Arc<SharedOutputController>,
        asio: &'a Arc<AsioController>,
        feed: &'a Arc<LiveAudioRingFeed>,
        active_dlna: &'a Arc<Mutex<Option<DlnaDevice>>>,
        snapshot: &'a Arc<Mutex<EngineSnapshot>>,
        volume_bits: &'a Arc<AtomicU64>,
        stop_flag: &'a Arc<AtomicBool>,
        session: &'a mut Option<GaplessOutputSession>,
    ) -> Self {
        let is_dlna = matches!(target, OutputTarget::Dlna(_));
        let is_asio = matches!(target, OutputTarget::Asio { .. });
        let native_dsd_stream = (is_dlna || is_asio) && dsp_cfg.enabled && target_format.is_native_dsd();
        Self {
            start_sec,
            track_title,
            track_artist,
            track_album,
            cover_art,
            remote_cover_url,
            target_format,
            dsp_cfg,
            target,
            runtime,
            stream_server,
            dlna_rx,
            openhome_rx,
            is_openhome,
            upnp,
            exclusive,
            shared,
            asio,
            feed,
            active_dlna,
            snapshot,
            volume_bits,
            stop_flag,
            session,
            bound_to_session: false,
            dsp_buf: Vec::new(),
            dop_buf: Vec::new(),
            skipped_frames: 0,
            is_dlna,
            is_live_input,
            native_dsd_stream,
            dlna_play_elapsed_sec: 0.0,
            dlna_last_tick: Instant::now(),
            dlna_last_pos_report: Instant::now(),
            dlna_preroll_sec: 0.0,
        }
    }

    fn tick_dlna_position(&mut self) {
        if !self.is_dlna || self.is_live_input {
            return;
        }
        let dt = self.dlna_last_tick.elapsed().as_secs_f64();
        self.dlna_last_tick = Instant::now();
        let is_paused = matches!(self.snapshot.lock().unwrap().status, PlaybackStatus::Paused);
        if !is_paused {
            self.dlna_play_elapsed_sec += dt;
        }
        if self.dlna_last_pos_report.elapsed() >= Duration::from_millis(250) {
            self.dlna_last_pos_report = Instant::now();
            let pos = (self.start_sec.max(0.0) + self.dlna_play_elapsed_sec - self.dlna_preroll_sec)
                .max(0.0);
            let sr_in = {
                let mut snap = self.snapshot.lock().unwrap();
                snap.position_sec = pos;
                snap.input_rate
            };
            let st_str = if is_paused {
                "PAUSED_PLAYBACK"
            } else {
                "PLAYING"
            };
            self.dlna_rx.update_playback_progress(st_str, pos, None);
            if self.is_openhome {
                let oh_st = if is_paused { "Paused" } else { "Playing" };
                self.openhome_rx
                    .update_playback_progress(oh_st, pos, None, Some(sr_in), Some(24));
            }
        }
    }

    fn buffered_bytes(&self) -> usize {
        self.session
            .as_ref()
            .map(|s| s.buffered_bytes(self.feed))
            .unwrap_or(0)
    }

    fn buffered_ms(&self) -> u32 {
        let bps = self.session.as_ref().map(|s| s.stream_bps).unwrap_or(1).max(1);
        ((self.buffered_bytes() as u64 * 1000) / bps) as u32
    }

    fn is_initialized(&self) -> bool {
        self.bound_to_session && self.session.is_some()
    }

    fn on_airplay_flush(&mut self) {
        if let Some(s) = self.session.as_mut() {
            s.dop_frame_idx = 0;
            s.pipeline.reset();
            if s.http_stream.is_none() && s.pipeline.dsd_rate() == 0 {
                let sr = calc_stream_rate(&s.pipeline);
                let cap = (s.stream_bps as usize).saturating_mul(6).max(1024 * 1024);
                self.feed.clear_for_rate_change(sr, cap);
            }
        }
    }

    fn update_live_clock_drift(&mut self, integral_ppm: &mut f64, last_ppm: &mut f64) {
        let Some(s) = self.session.as_mut() else {
            return;
        };
        let has_http = s.http_stream.is_some();
        let fallback_ms = ((s.buffered_bytes(self.feed) as u64 * 1000) / s.stream_bps.max(1)) as u32;
        let buf_ms = if has_http {
            fallback_ms as f64
        } else {
            self.feed.consumer_buffer_ms().unwrap_or(fallback_ms) as f64
        };
        let p = &mut s.pipeline;

        let target_ppm = if has_http {
            const DLNA_TARGET_MS: f64 = 1200.0;
            let err_ms = buf_ms - DLNA_TARGET_MS;
            if err_ms.abs() <= 80.0 {
                *integral_ppm
            } else {
                *integral_ppm = (*integral_ppm + err_ms * 0.004).clamp(-400.0, 400.0);
                let p_ppm = (err_ms * 0.04).clamp(-150.0, 150.0);
                (*integral_ppm + p_ppm).clamp(-500.0, 500.0)
            }
        } else {
            const LOCAL_TARGET_MS: f64 = 650.0;
            let err_ms = buf_ms - LOCAL_TARGET_MS;
            if err_ms.abs() <= 25.0 {
                *integral_ppm
            } else {
                *integral_ppm = (*integral_ppm + err_ms * 0.008).clamp(-400.0, 400.0);
                let p_ppm = (err_ms * 0.08).clamp(-150.0, 150.0);
                (*integral_ppm + p_ppm).clamp(-500.0, 500.0)
            }
        };

        let delta = (target_ppm - *last_ppm).clamp(-2.0, 2.0);
        let smoothed_ppm = (*last_ppm + delta).clamp(-500.0, 500.0);
        if (smoothed_ppm - *last_ppm).abs() >= 0.2 {
            p.set_clock_drift_ppm(smoothed_ppm);
            *last_ppm = smoothed_ppm;
        }
    }

    fn push_pcm(&mut self, in_rate: u32, left_in: &[f64], right_in: &[f64]) -> bool {
        if self.stop_flag.load(Ordering::SeqCst) {
            return false;
        }

        let (left, right) = if self.start_sec > 0.0 {
            let skip_target = (self.start_sec * in_rate as f64).round() as u64;
            if self.skipped_frames < skip_target {
                let need_skip = (skip_target - self.skipped_frames) as usize;
                let chunk_len = left_in.len().min(right_in.len());
                if need_skip >= chunk_len {
                    self.skipped_frames += chunk_len as u64;
                    return true;
                }
                self.skipped_frames += need_skip as u64;
                (&left_in[need_skip..], &right_in[need_skip..])
            } else {
                (left_in, right_in)
            }
        } else {
            (left_in, right_in)
        };

        if left.is_empty() || right.is_empty() {
            return true;
        }

        if !self.bound_to_session {
            let target_key = self.target.key();
            let can_reuse = self.session.as_ref().is_some_and(|s| {
                s.input_rate == in_rate
                    && s.target_format == self.target_format
                    && s.target_key == target_key
                    && same_dsp_session_config(&s.dsp_cfg, &self.dsp_cfg)
            });

            if !can_reuse {
                if let Some(old_sess) = self.session.take() {
                    drain_and_close_gapless_session(
                        old_sess,
                        self.runtime,
                        self.upnp,
                        self.exclusive,
                        self.shared,
                        self.asio,
                        self.feed,
                        self.active_dlna,
                        self.stream_server,
                        self.dlna_rx,
                        self.snapshot,
                        self.stop_flag,
                    );
                }
            }

            if let Some(s) = self.session.as_mut() {
                // True Gapless handoff: keep DAC/DLNA stream open seamlessly
                s.pipeline.reset_hires_detector();
                let pending_buf_sec =
                    s.buffered_bytes(self.feed) as f64 / s.stream_bps.max(1) as f64;
                let last_hw = f64::from_bits(s.last_hw_sec_bits.load(Ordering::Relaxed));
                let next_offset = self.start_sec.max(0.0) - (last_hw + pending_buf_sec);
                s.pos_offset_bits
                    .store(next_offset.to_bits(), Ordering::Relaxed);
                s.is_openhome_flag.store(self.is_openhome, Ordering::Relaxed);
                if s.http_stream.is_some() {
                    self.dlna_preroll_sec = 0.0;
                    self.dlna_play_elapsed_sec = 0.0;
                    self.dlna_last_tick = Instant::now();
                    self.dlna_last_pos_report = Instant::now();
                    self.stream_server.set_cover_art(self.cover_art.clone());
                    self.dlna_rx.update_playback_progress("PLAYING", 0.0, None);
                    if self.is_openhome {
                        self.openhome_rx.update_playback_progress(
                            "Playing",
                            0.0,
                            None,
                            Some(s.pipeline.input_rate()),
                            Some(24),
                        );
                    }
                }
                {
                    let mut snap = self.snapshot.lock().unwrap();
                    snap.input_rate = s.pipeline.input_rate();
                    snap.output_rate = s.pipeline.output_rate();
                    snap.dsd_rate = s.pipeline.dsd_rate();
                    snap.stream_rate = if s.native_dsd_stream && s.pipeline.dsd_rate() > 0 {
                        s.pipeline.dsd_rate()
                    } else {
                        calc_stream_rate(&s.pipeline)
                    };
                    snap.ai_active = s.pipeline.ai_restore_active();
                    snap.ai_backend = s.pipeline.ai_restore_backend().to_string();
                    snap.gpu_active = s.pipeline.ai_restore_using_gpu();
                }
                self.bound_to_session = true;
            } else {
                let p = RealtimeDspPipeline::new(in_rate, &self.dsp_cfg);
                let is_native_dsd = self.native_dsd_stream && p.dsd_rate() > 0;
                let is_pcm32_out = matches!(
                    self.target,
                    OutputTarget::Asio { .. }
                        | OutputTarget::WasapiExclusive { .. }
                        | OutputTarget::WasapiShared { .. }
                ) && p.dsd_rate() == 0
                    && !is_native_dsd;
                let sr = if is_native_dsd {
                    p.dsd_rate()
                } else {
                    calc_stream_rate(&p)
                };

                {
                    let mut snap = self.snapshot.lock().unwrap();
                    snap.input_rate = p.input_rate();
                    snap.output_rate = p.output_rate();
                    snap.dsd_rate = p.dsd_rate();
                    snap.stream_rate = sr;
                    snap.ai_active = p.ai_restore_active();
                    snap.ai_backend = p.ai_restore_backend().to_string();
                    snap.gpu_active = p.ai_restore_using_gpu();
                }

                let pos_offset_bits = Arc::new(AtomicU64::new(self.start_sec.max(0.0).to_bits()));
                let last_hw_sec_bits = Arc::new(AtomicU64::new(0.0f64.to_bits()));
                let is_openhome_flag = Arc::new(AtomicBool::new(self.is_openhome));
                let mut dop_frame_idx = 0usize;
                let is_dop_out = p.dsd_rate() > 0 && !is_native_dsd;

                let (stream_bps, high_water_bytes, active_gen, http_stream) = match self.target {
                    OutputTarget::WasapiExclusive { device_id }
                    | OutputTarget::WasapiShared { device_id }
                    | OutputTarget::Asio { device_id } => {
                        let stream_bps = if is_native_dsd {
                            (p.dsd_rate() as u64 / 4).max(1)
                        } else if is_pcm32_out {
                            (sr as u64).saturating_mul(8).max(1)
                        } else {
                            (sr as u64).saturating_mul(6).max(1)
                        };
                        let ring_cap = if is_native_dsd {
                            let raw = (stream_bps as usize).saturating_mul(6).max(1024 * 1024);
                            raw.div_ceil(8192) * 8192
                        } else {
                            (stream_bps as usize).saturating_mul(6).max(1024 * 1024)
                        };
                        let high_water_bytes =
                            (stream_bps as usize).saturating_mul(3).max(512 * 1024);
                        let gen = self.feed.reset_stream(sr, ring_cap);
                        if !self.is_live_input {
                            let preroll = build_aligned_silence_bytes(
                                stream_bps,
                                p.dsd_rate(),
                                LOCAL_START_PREROLL_MS,
                                is_native_dsd,
                                is_dop_out,
                                is_pcm32_out,
                                &mut dop_frame_idx,
                            );
                            if !preroll.is_empty() {
                                let preroll_sec = preroll.len() as f64 / stream_bps.max(1) as f64;
                                pos_offset_bits.store(
                                    (self.start_sec.max(0.0) - preroll_sec).to_bits(),
                                    Ordering::Relaxed,
                                );
                                self.feed.push_bytes(gen, &preroll);
                            }
                        }

                        let url = format!("http://127.0.0.1:0{}?rate={}", LIVE_PATH_KEY, sr);
                        let snap_ev = Arc::clone(self.snapshot);
                        let stop_ev = Arc::clone(self.stop_flag);
                        let dlna_rx_ev = Arc::clone(self.dlna_rx);
                        let openhome_rx_ev = Arc::clone(self.openhome_rx);
                        let pos_off_ev = Arc::clone(&pos_offset_bits);
                        let hw_sec_ev = Arc::clone(&last_hw_sec_bits);
                        let is_oh_ev = Arc::clone(&is_openhome_flag);
                        let emit_event = move |ev: serde_json::Value| {
                            let kind = ev.get("ev").and_then(|v| v.as_str()).unwrap_or("");
                            let mut snap = snap_ev.lock().unwrap();
                            match kind {
                                "ready" => {
                                    if !matches!(snap.status, PlaybackStatus::Paused) {
                                        snap.status = PlaybackStatus::Playing;
                                        dlna_rx_ev.update_playback_progress(
                                            "PLAYING",
                                            snap.position_sec,
                                            None,
                                        );
                                        if is_oh_ev.load(Ordering::Relaxed) {
                                            openhome_rx_ev.update_playback_progress(
                                                "Playing",
                                                snap.position_sec,
                                                None,
                                                Some(snap.input_rate),
                                                Some(24),
                                            );
                                        }
                                    }
                                }
                                "pos" => {
                                    if let Some(sec) = ev.get("sec").and_then(|v| v.as_f64()) {
                                        hw_sec_ev.store(sec.to_bits(), Ordering::Relaxed);
                                        let offset =
                                            f64::from_bits(pos_off_ev.load(Ordering::Relaxed));
                                        snap.position_sec = (sec + offset).max(0.0);
                                        let st_str = if matches!(snap.status, PlaybackStatus::Paused) {
                                            "PAUSED_PLAYBACK"
                                        } else {
                                            "PLAYING"
                                        };
                                        dlna_rx_ev.update_playback_progress(
                                            st_str,
                                            snap.position_sec,
                                            None,
                                        );
                                        if is_oh_ev.load(Ordering::Relaxed) {
                                            openhome_rx_ev.update_playback_progress(
                                                st_str,
                                                snap.position_sec,
                                                None,
                                                Some(snap.input_rate),
                                                Some(24),
                                            );
                                        }
                                    }
                                    if let Some(u) = ev.get("underruns").and_then(|v| v.as_u64()) {
                                        snap.underruns = u;
                                    }
                                }
                                "eof" => {
                                    snap.status = PlaybackStatus::Stopped;
                                    snap.ai_active = false;
                                    snap.ai_backend.clear();
                                    snap.gpu_active = false;
                                    dlna_rx_ev.update_playback_progress("STOPPED", 0.0, None);
                                }
                                "fail" => {
                                    let msg = ev
                                        .get("msg")
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("音訊輸出失敗")
                                        .to_string();
                                    snap.status = PlaybackStatus::Error(msg);
                                    snap.ai_active = false;
                                    snap.ai_backend.clear();
                                    snap.gpu_active = false;
                                    stop_ev.store(true, Ordering::SeqCst);
                                    dlna_rx_ev.update_playback_progress("STOPPED", 0.0, None);
                                    if is_oh_ev.load(Ordering::Relaxed) {
                                        openhome_rx_ev.update_playback_progress(
                                            "Stopped", 0.0, None, None, None,
                                        );
                                    }
                                }
                                _ => {}
                            }
                        };

                        let start_res = match self.target {
                            OutputTarget::WasapiExclusive { .. } => self.exclusive.start(
                                ExclusiveStartOptions {
                                    url,
                                    rate: sr,
                                    start_byte: 0,
                                    is_pcm32: is_pcm32_out,
                                    device_id: device_id.clone(),
                                },
                                emit_event,
                            ),
                            OutputTarget::WasapiShared { .. } => self.shared.start(
                                SharedStartOptions {
                                    url,
                                    rate: sr,
                                    start_byte: 0,
                                    is_pcm32: is_pcm32_out,
                                    device_id: device_id.clone(),
                                },
                                emit_event,
                            ),
                            OutputTarget::Asio { .. } => self.asio.start(
                                AsioStartOptions {
                                    url,
                                    rate: sr,
                                    is_native_dsd,
                                    is_pcm32: is_pcm32_out,
                                    device_id: device_id.clone(),
                                },
                                emit_event,
                            ),
                            OutputTarget::Dlna(_) => unreachable!(),
                        };

                        if let Err(err_msg) = start_res {
                            let mut snap = self.snapshot.lock().unwrap();
                            snap.status = PlaybackStatus::Error(err_msg);
                            snap.ai_active = false;
                            snap.ai_backend.clear();
                            snap.gpu_active = false;
                            self.stop_flag.store(true, Ordering::SeqCst);
                            return false;
                        }

                        (stream_bps, high_water_bytes, gen, None)
                    }
                    OutputTarget::Dlna(dev) => {
                        let (stream_bps, stream_kind) = if self.native_dsd_stream && p.dsd_rate() > 0 {
                            (
                                (p.dsd_rate() as u64 / 4).max(1),
                                StreamKind::Dsf {
                                    dsd_rate: p.dsd_rate(),
                                },
                            )
                        } else {
                            (
                                (sr as u64).saturating_mul(6).max(1),
                                StreamKind::Wav24 { rate: sr },
                            )
                        };

                        let raw_ring_cap =
                            (stream_bps as usize).saturating_mul(5).max(1024 * 1024);
                        let ring_align = 24_576usize;
                        let ring_cap = raw_ring_cap.div_ceil(ring_align) * ring_align;
                        let high_water_bytes =
                            (stream_bps as usize).saturating_mul(3).max(512 * 1024);
                        let live = self.stream_server.create_stream(stream_kind, ring_cap);
                        let mut dlna_preroll_sec = 0.0;
                        if !self.is_live_input {
                            let preroll = build_aligned_silence_bytes(
                                stream_bps,
                                p.dsd_rate(),
                                DLNA_START_PREROLL_MS,
                                is_native_dsd,
                                is_dop_out,
                                false,
                                &mut dop_frame_idx,
                            );
                            if !preroll.is_empty() {
                                dlna_preroll_sec = preroll.len() as f64 / stream_bps.max(1) as f64;
                                live.push_bytes(&preroll);
                            }
                        }
                        self.dlna_preroll_sec = dlna_preroll_sec;
                        self.dlna_play_elapsed_sec = 0.0;
                        self.dlna_last_tick = Instant::now();
                        self.dlna_last_pos_report = Instant::now();
                        pos_offset_bits.store(
                            (self.start_sec.max(0.0) - dlna_preroll_sec).to_bits(),
                            Ordering::Relaxed,
                        );
                        self.stream_server.set_cover_art(self.cover_art.clone());

                        let lan_ip = detect_lan_ipv4_for_target(&dev.ip);
                        let url = format!(
                            "http://{}:{}/stream/{}/{}",
                            lan_ip,
                            self.stream_server.port(),
                            live.token,
                            stream_kind.filename()
                        );
                        let cover_uri = self
                            .remote_cover_url
                            .clone()
                            .filter(|u| u.starts_with("http://") || u.starts_with("https://"))
                            .unwrap_or_else(|| {
                                format!(
                                    "http://{}:{}{}",
                                    lan_ip,
                                    self.stream_server.port(),
                                    self.stream_server.cover_path_for(&live.token)
                                )
                            });

                        self.snapshot.lock().unwrap().stream_url = url.clone();
                        *self.active_dlna.lock().unwrap() = Some(dev.clone());

                        let dev_clone = dev.clone();
                        let upnp_clone = self.upnp.clone();
                        let proto = stream_kind.protocol_info();
                        let title = self.track_title.to_string();
                        let artist = self.track_artist.clone();
                        let album = self.track_album.clone();
                        let push_res = self.runtime.block_on(async move {
                            let _ = upnp_clone.stop(&dev_clone).await;
                            upnp_clone
                                .set_av_transport_uri_with_meta(
                                    &dev_clone,
                                    &url,
                                    &title,
                                    artist.as_deref(),
                                    album.as_deref(),
                                    &proto,
                                    Some(cover_uri.as_str()),
                                )
                                .await?;
                            upnp_clone.play(&dev_clone).await
                        });

                        if let Err(e) = push_res {
                            self.snapshot.lock().unwrap().status =
                                PlaybackStatus::Error(format!("DLNA 推送失敗: {}", e));
                            *self.active_dlna.lock().unwrap() = None;
                            self.stream_server.close_active();
                            self.stop_flag.store(true, Ordering::SeqCst);
                            return false;
                        }

                        self.snapshot.lock().unwrap().status = PlaybackStatus::Playing;
                        self.dlna_rx
                            .update_playback_progress("PLAYING", self.start_sec.max(0.0), None);
                        if self.is_openhome {
                            let sr_in = self.snapshot.lock().unwrap().input_rate;
                            self.openhome_rx.update_playback_progress(
                                "Playing",
                                self.start_sec.max(0.0),
                                None,
                                Some(sr_in),
                                Some(24),
                            );
                        }
                        (stream_bps, high_water_bytes, 0, Some(live))
                    }
                };

                *self.session = Some(GaplessOutputSession {
                    input_rate: in_rate,
                    target_format: self.target_format,
                    dsp_cfg: self.dsp_cfg.clone(),
                    target_key,
                    pipeline: p,
                    active_gen,
                    http_stream,
                    stream_bps,
                    high_water_bytes,
                    dop_frame_idx,
                    native_dsd_stream: self.native_dsd_stream,
                    is_pcm32: is_pcm32_out,
                    pos_offset_bits,
                    last_hw_sec_bits,
                    is_openhome_flag,
                });
                self.bound_to_session = true;
            }
        }

        let (high_water_bytes, stream_bps) = {
            let Some(s) = self.session.as_ref() else {
                return false;
            };
            (s.high_water_bytes, s.stream_bps)
        };

        loop {
            if self.stop_flag.load(Ordering::SeqCst) {
                return false;
            }
            self.tick_dlna_position();
            let buffered = self.buffered_bytes();
            self.snapshot.lock().unwrap().buffered_ms =
                ((buffered as u64 * 1000) / stream_bps.max(1)) as u32;
            if buffered <= high_water_bytes {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }

        let gain = if self.is_dlna {
            1.0
        } else {
            f64::from_bits(self.volume_bits.load(Ordering::Relaxed))
        };

        let mut backend_update: Option<(&'static str, bool)> = None;
        if let Some(s) = self.session.as_mut() {
            if s.is_pcm32 {
                s.pipeline
                    .process_to_pcm32_into(left, right, gain, &mut self.dsp_buf);
            } else {
                s.pipeline
                    .process_to_output_into(left, right, gain, &mut self.dsp_buf);
            }
            let native_dsd = s.native_dsd_stream;
            let dsd_active = s.pipeline.dsd_rate() > 0;
            if dsd_active && !native_dsd {
                pack_dsf_blocks_to_dop(&self.dsp_buf, &mut s.dop_frame_idx, &mut self.dop_buf);
                if let Some(live) = &s.http_stream {
                    live.push_bytes(&self.dop_buf);
                } else {
                    self.feed.push_bytes(s.active_gen, &self.dop_buf);
                }
            } else if let Some(live) = &s.http_stream {
                live.push_bytes(&self.dsp_buf);
            } else {
                self.feed.push_bytes(s.active_gen, &self.dsp_buf);
            }

            if s.pipeline.ai_restore_active() {
                backend_update = Some((
                    s.pipeline.ai_restore_backend(),
                    s.pipeline.ai_restore_using_gpu() && !s.pipeline.ai_restore_backend().eq("Hi-Res 原音"),
                ));
            }
        }

        self.tick_dlna_position();
        let buffered = self.buffered_bytes();
        let mut snap = self.snapshot.lock().unwrap();
        snap.buffered_ms = ((buffered as u64 * 1000) / stream_bps.max(1)) as u32;
        if let Some((backend_str, gpu_now)) = backend_update {
            if snap.ai_backend != backend_str || snap.gpu_active != gpu_now {
                snap.ai_backend = backend_str.to_string();
                snap.gpu_active = gpu_now;
            }
        }

        true
    }

    fn finish(self, decode_res: anyhow::Result<()>) -> bool {
        if let Err(e) = decode_res {
            self.snapshot.lock().unwrap().status =
                PlaybackStatus::Error(format!("解碼失敗: {}", e));
            *self.session = None;
            self.feed.close_stream();
            self.stream_server.close_active();
            self.exclusive.stop();
            self.shared.stop();
            self.asio.stop();
            self.dlna_rx.update_playback_progress("STOPPED", 0.0, None);
            if self.is_openhome {
                self.openhome_rx
                    .update_playback_progress("Stopped", 0.0, None, None, None);
            }
            return false;
        }

        !self.stop_flag.load(Ordering::SeqCst)
    }
}

fn is_supported_image_magic(bytes: &[u8]) -> bool {
    (bytes.len() >= 4 && bytes[0..4] == [0x89, 0x50, 0x4E, 0x47])
        || (bytes.len() >= 3 && bytes[0..3] == [0xFF, 0xD8, 0xFF])
        || (bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP")
        || (bytes.len() >= 4 && &bytes[0..4] == b"GIF8")
        || (bytes.len() >= 2 && &bytes[0..2] == b"BM")
}

fn infer_image_mime(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 4 && bytes[0..4] == [0x89, 0x50, 0x4E, 0x47] {
        "image/png"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.len() >= 4 && &bytes[0..4] == b"GIF8" {
        "image/gif"
    } else if bytes.len() >= 2 && &bytes[0..2] == b"BM" {
        "image/bmp"
    } else {
        "image/jpeg"
    }
}

fn extract_local_cover_art(path: &std::path::Path) -> Option<(Vec<u8>, &'static str)> {
    if let Ok(file) = std::fs::File::open(path) {
        let mss = symphonia::core::io::MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = symphonia::core::probe::Hint::new();
        if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
            hint.with_extension(ext);
        }
        if let Ok(mut probed) = symphonia::default::get_probe().format(
            &hint,
            mss,
            &Default::default(),
            &Default::default(),
        ) {
            if let Some(meta) = probed.metadata.get() {
                if let Some(rev) = meta.current() {
                    if let Some(vis) = rev.visuals().first() {
                        if !vis.data.is_empty() {
                            let data = vis.data.to_vec();
                            let mime = infer_image_mime(&data);
                            return Some((data, mime));
                        }
                    }
                }
            }
            if let Some(rev) = probed.format.metadata().current() {
                if let Some(vis) = rev.visuals().first() {
                    if !vis.data.is_empty() {
                        let data = vis.data.to_vec();
                        let mime = infer_image_mime(&data);
                        return Some((data, mime));
                    }
                }
            }
        }
    }

    let parent = path.parent()?;
    for name in [
        "cover.jpg",
        "cover.jpeg",
        "cover.png",
        "folder.jpg",
        "folder.jpeg",
        "folder.png",
        "front.jpg",
        "front.png",
        "album.jpg",
        "album.png",
    ] {
        let candidate = parent.join(name);
        if let Ok(meta) = std::fs::metadata(&candidate) {
            if meta.is_file() && meta.len() > 0 && meta.len() <= 4 * 1024 * 1024 {
                if let Ok(data) = std::fs::read(&candidate) {
                    let mime = infer_image_mime(&data);
                    return Some((data, mime));
                }
            }
        }
    }
    None
}

pub(crate) fn is_local_dsf_source(source: &AudioSource) -> bool {
    matches!(
        source,
        AudioSource::LocalFile { path }
            if path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("dsf"))
    )
}

#[allow(clippy::too_many_arguments)]
fn run_dsf_passthrough_worker(
    path: &std::path::Path,
    start_sec: f64,
    track_title: &str,
    cover_art: Option<(Vec<u8>, &'static str)>,
    target: &OutputTarget,
    runtime: &Arc<tokio::runtime::Runtime>,
    stream_server: &Arc<StreamServer>,
    dlna_rx: &Arc<DlnaReceiverController>,
    upnp: &UpnpClient,
    exclusive: &Arc<ExclusiveController>,
    asio: &Arc<AsioController>,
    feed: &Arc<LiveAudioRingFeed>,
    active_dlna: &Arc<Mutex<Option<DlnaDevice>>>,
    snapshot: &Arc<Mutex<EngineSnapshot>>,
    stop_flag: &Arc<AtomicBool>,
) -> bool {
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) => {
            snapshot.lock().unwrap().status = PlaybackStatus::Error(format!("開啟 DSF 失敗: {}", e));
            return false;
        }
    };
    run_dsf_passthrough_reader(
        file,
        start_sec,
        track_title,
        cover_art,
        target,
        runtime,
        stream_server,
        dlna_rx,
        upnp,
        exclusive,
        asio,
        feed,
        active_dlna,
        snapshot,
        stop_flag,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_dsf_passthrough_reader<R: Read + Seek>(
    mut file: R,
    start_sec: f64,
    track_title: &str,
    cover_art: Option<(Vec<u8>, &'static str)>,
    target: &OutputTarget,
    runtime: &Arc<tokio::runtime::Runtime>,
    stream_server: &Arc<StreamServer>,
    dlna_rx: &Arc<DlnaReceiverController>,
    upnp: &UpnpClient,
    exclusive: &Arc<ExclusiveController>,
    asio: &Arc<AsioController>,
    feed: &Arc<LiveAudioRingFeed>,
    active_dlna: &Arc<Mutex<Option<DlnaDevice>>>,
    snapshot: &Arc<Mutex<EngineSnapshot>>,
    stop_flag: &Arc<AtomicBool>,
) -> bool {
    let info = match parse_dsf(&mut file) {
        Ok(i) => i,
        Err(e) => {
            snapshot.lock().unwrap().status = PlaybackStatus::Error(format!("解析 DSF 失敗: {}", e));
            return false;
        }
    };
    if info.channels != 2 || info.block_size != 4096 || info.dsd_rate == 0 {
        snapshot.lock().unwrap().status = PlaybackStatus::Error(format!(
            "不支援的 DSF 規格 ({}ch, block={}, {}Hz)",
            info.channels, info.block_size, info.dsd_rate
        ));
        return false;
    }

    let block_bytes = 8192u64;
    let total_blocks = info.data_size / block_bytes;
    let skip_blocks = if start_sec > 0.0 {
        (((start_sec * info.dsd_rate as f64) / 32_768.0).round() as u64).min(total_blocks)
    } else {
        0
    };
    let start_offset = info.data_offset + skip_blocks * block_bytes;
    let mut remaining_bytes = (total_blocks - skip_blocks) * block_bytes;
    if let Err(e) = file.seek(SeekFrom::Start(start_offset)) {
        snapshot.lock().unwrap().status = PlaybackStatus::Error(format!("讀取 DSF 定位失敗: {}", e));
        return false;
    }

    {
        let mut snap = snapshot.lock().unwrap();
        snap.input_rate = info.dsd_rate;
        snap.output_rate = info.dsd_rate;
        snap.dsd_rate = info.dsd_rate;
    }

    match target {
        OutputTarget::Dlna(dev) => {
            let stream_bps = (info.dsd_rate as u64 / 4).max(1);
            snapshot.lock().unwrap().stream_rate = info.dsd_rate;

            let raw_ring_cap = (stream_bps as usize).saturating_mul(5).max(1024 * 1024);
            let ring_cap = raw_ring_cap.div_ceil(24_576) * 24_576;
            let high_water_bytes = (stream_bps as usize).saturating_mul(3).max(512 * 1024);
            let stream_kind = StreamKind::Dsf {
                dsd_rate: info.dsd_rate,
            };
            let live = stream_server.create_stream(stream_kind, ring_cap);
            let mut dsf_dop_idx = 0usize;
            let dlna_preroll = build_aligned_silence_bytes(
                stream_bps,
                info.dsd_rate,
                DLNA_START_PREROLL_MS,
                true,
                false,
                false,
                &mut dsf_dop_idx,
            );
            let dlna_preroll_sec = dlna_preroll.len() as f64 / stream_bps.max(1) as f64;
            if !dlna_preroll.is_empty() {
                live.push_bytes(&dlna_preroll);
            }
            stream_server.set_cover_art(cover_art);

            let lan_ip = detect_lan_ipv4_for_target(&dev.ip);
            let url = format!(
                "http://{}:{}/stream/{}/{}",
                lan_ip,
                stream_server.port(),
                live.token,
                stream_kind.filename()
            );
            let cover_uri = format!(
                "http://{}:{}/cover/{}",
                lan_ip,
                stream_server.port(),
                live.token
            );

            snapshot.lock().unwrap().stream_url = url.clone();
            *active_dlna.lock().unwrap() = Some(dev.clone());

            let dev_clone = dev.clone();
            let upnp_clone = upnp.clone();
            let proto = stream_kind.protocol_info();
            let title = track_title.to_string();
            let push_res = runtime.block_on(async move {
                let _ = upnp_clone.stop(&dev_clone).await;
                upnp_clone
                    .set_av_transport_uri(
                        &dev_clone,
                        &url,
                        &title,
                        &proto,
                        Some(cover_uri.as_str()),
                    )
                    .await?;
                upnp_clone.play(&dev_clone).await
            });

            if let Err(e) = push_res {
                snapshot.lock().unwrap().status = PlaybackStatus::Error(format!("DLNA 推送失敗: {}", e));
                *active_dlna.lock().unwrap() = None;
                stream_server.close_active();
                stop_flag.store(true, Ordering::SeqCst);
                return false;
            }

            snapshot.lock().unwrap().status = PlaybackStatus::Playing;
            dlna_rx.update_playback_progress("PLAYING", start_sec.max(0.0), None);

            let mut dlna_play_elapsed_sec = 0.0f64;
            let mut dlna_last_tick = Instant::now();
            let mut dlna_last_pos_report = Instant::now();
            let mut raw_buf = vec![0u8; 65_536];
            while remaining_bytes > 0 && !stop_flag.load(Ordering::SeqCst) {
                loop {
                    if stop_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    let dt = dlna_last_tick.elapsed().as_secs_f64();
                    dlna_last_tick = Instant::now();
                    let is_paused = matches!(snapshot.lock().unwrap().status, PlaybackStatus::Paused);
                    if !is_paused {
                        dlna_play_elapsed_sec += dt;
                    }
                    if dlna_last_pos_report.elapsed() >= Duration::from_millis(250) {
                        dlna_last_pos_report = Instant::now();
                        let pos = (start_sec.max(0.0) + dlna_play_elapsed_sec - dlna_preroll_sec).max(0.0);
                        snapshot.lock().unwrap().position_sec = pos;
                        dlna_rx.update_playback_progress(
                            if is_paused { "PAUSED_PLAYBACK" } else { "PLAYING" },
                            pos,
                            None,
                        );
                    }
                    let buffered = live.buffered_bytes();
                    snapshot.lock().unwrap().buffered_ms =
                        ((buffered as u64 * 1000) / stream_bps) as u32;
                    if buffered <= high_water_bytes {
                        break;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
                if stop_flag.load(Ordering::SeqCst) {
                    break;
                }

                let to_read = (remaining_bytes.min(raw_buf.len() as u64)) as usize;
                if let Err(e) = file.read_exact(&mut raw_buf[..to_read]) {
                    snapshot.lock().unwrap().status =
                        PlaybackStatus::Error(format!("讀取 DSF 資料失敗: {}", e));
                    *active_dlna.lock().unwrap() = None;
                    stream_server.close_active();
                    stop_flag.store(true, Ordering::SeqCst);
                    return false;
                }
                remaining_bytes -= to_read as u64;
                live.push_bytes(&raw_buf[..to_read]);
                let dt = dlna_last_tick.elapsed().as_secs_f64();
                dlna_last_tick = Instant::now();
                let is_paused = matches!(snapshot.lock().unwrap().status, PlaybackStatus::Paused);
                if !is_paused {
                    dlna_play_elapsed_sec += dt;
                }
                if dlna_last_pos_report.elapsed() >= Duration::from_millis(250) {
                    dlna_last_pos_report = Instant::now();
                    let pos = (start_sec.max(0.0) + dlna_play_elapsed_sec - dlna_preroll_sec).max(0.0);
                    snapshot.lock().unwrap().position_sec = pos;
                    dlna_rx.update_playback_progress(
                        if is_paused { "PAUSED_PLAYBACK" } else { "PLAYING" },
                        pos,
                        None,
                    );
                }
                let buffered = live.buffered_bytes();
                snapshot.lock().unwrap().buffered_ms =
                    ((buffered as u64 * 1000) / stream_bps) as u32;
            }

            live.mark_eof();
            while !stop_flag.load(Ordering::SeqCst) {
                let buffered = live.buffered_bytes();
                snapshot.lock().unwrap().buffered_ms =
                    ((buffered as u64 * 1000) / stream_bps) as u32;

                let (state_res, pos_res) = runtime.block_on(async {
                    let st = upnp.get_transport_state(dev).await;
                    let pos = upnp.get_position_secs(dev).await;
                    (st, pos)
                });
                if let Ok(Some(sec)) = pos_res {
                    let total_pos = (start_sec.max(0.0) + sec - dlna_preroll_sec).max(0.0);
                    snapshot.lock().unwrap().position_sec = total_pos;
                    dlna_rx.update_playback_progress("PLAYING", total_pos, None);
                }
                if let Ok(st) = state_res {
                    let upper = st.to_ascii_uppercase();
                    if upper == "STOPPED" && buffered == 0 {
                        snapshot.lock().unwrap().status = PlaybackStatus::Stopped;
                        dlna_rx.update_playback_progress("STOPPED", 0.0, None);
                        break;
                    } else if upper == "PAUSED_PLAYBACK" {
                        snapshot.lock().unwrap().status = PlaybackStatus::Paused;
                        dlna_rx.update_playback_progress(
                            "PAUSED_PLAYBACK",
                            snapshot.lock().unwrap().position_sec,
                            None,
                        );
                    } else if upper == "PLAYING" {
                        snapshot.lock().unwrap().status = PlaybackStatus::Playing;
                    }
                }
                thread::sleep(Duration::from_millis(500));
            }
            *active_dlna.lock().unwrap() = None;
        }
        OutputTarget::WasapiExclusive { device_id } | OutputTarget::Asio { device_id } => {
            let is_asio_native = matches!(target, OutputTarget::Asio { .. });
            let carrier_rate = if is_asio_native {
                info.dsd_rate
            } else {
                (info.dsd_rate / 16).max(176_400)
            };
            let stream_bps = if is_asio_native {
                (info.dsd_rate as u64 / 4).max(1)
            } else {
                (carrier_rate as u64).saturating_mul(6).max(1)
            };
            snapshot.lock().unwrap().stream_rate = carrier_rate;

            let ring_cap = {
                let raw = (stream_bps as usize).saturating_mul(6).max(1024 * 1024);
                if is_asio_native {
                    raw.div_ceil(8192) * 8192
                } else {
                    raw
                }
            };
            let high_water_bytes = (stream_bps as usize).saturating_mul(3).max(512 * 1024);
            let gen = feed.reset_stream(carrier_rate, ring_cap);
            let mut dop_frame_idx = 0usize;
            let local_preroll = build_aligned_silence_bytes(
                stream_bps,
                info.dsd_rate,
                LOCAL_START_PREROLL_MS,
                is_asio_native,
                !is_asio_native,
                false,
                &mut dop_frame_idx,
            );
            let preroll_sec = local_preroll.len() as f64 / stream_bps.max(1) as f64;
            if !local_preroll.is_empty() {
                feed.push_bytes(gen, &local_preroll);
            }

            let url = format!("http://127.0.0.1:0{}?rate={}", LIVE_PATH_KEY, carrier_rate);
            let snap_ev = Arc::clone(snapshot);
            let stop_ev = Arc::clone(stop_flag);
            let dlna_rx_ev = Arc::clone(dlna_rx);
            let emit_event = move |ev: serde_json::Value| {
                let kind = ev.get("ev").and_then(|v| v.as_str()).unwrap_or("");
                let mut snap = snap_ev.lock().unwrap();
                match kind {
                    "ready" => {
                        if !matches!(snap.status, PlaybackStatus::Paused) {
                            snap.status = PlaybackStatus::Playing;
                            dlna_rx_ev.update_playback_progress("PLAYING", snap.position_sec, None);
                        }
                    }
                    "pos" => {
                        if let Some(sec) = ev.get("sec").and_then(|v| v.as_f64()) {
                            snap.position_sec = (start_sec.max(0.0) + sec - preroll_sec).max(0.0);
                            dlna_rx_ev.update_playback_progress(
                                if matches!(snap.status, PlaybackStatus::Paused) {
                                    "PAUSED_PLAYBACK"
                                } else {
                                    "PLAYING"
                                },
                                snap.position_sec,
                                None,
                            );
                        }
                        if let Some(u) = ev.get("underruns").and_then(|v| v.as_u64()) {
                            snap.underruns = u;
                        }
                    }
                    "eof" => {
                        snap.status = PlaybackStatus::Stopped;
                        dlna_rx_ev.update_playback_progress("STOPPED", 0.0, None);
                    }
                    "fail" => {
                        let msg = ev
                            .get("msg")
                            .and_then(|v| v.as_str())
                            .unwrap_or("音訊輸出失敗")
                            .to_string();
                        snap.status = PlaybackStatus::Error(msg);
                        stop_ev.store(true, Ordering::SeqCst);
                        dlna_rx_ev.update_playback_progress("STOPPED", 0.0, None);
                    }
                    _ => {}
                }
            };

            let start_res = if is_asio_native {
                asio.start(
                    AsioStartOptions {
                        url,
                        rate: carrier_rate,
                        is_native_dsd: true,
                        is_pcm32: false,
                        device_id: device_id.clone(),
                    },
                    emit_event,
                )
            } else {
                exclusive.start(
                    ExclusiveStartOptions {
                        url,
                        rate: carrier_rate,
                        start_byte: 0,
                        is_pcm32: false,
                        device_id: device_id.clone(),
                    },
                    emit_event,
                )
            };
            if let Err(err_msg) = start_res {
                snapshot.lock().unwrap().status = PlaybackStatus::Error(err_msg);
                stop_flag.store(true, Ordering::SeqCst);
                return false;
            }

            let lsb_first = info.bits_per_sample == 1;
            let mut raw_buf = vec![0u8; 65_536];
            let mut dop_buf = Vec::new();

            while remaining_bytes > 0 && !stop_flag.load(Ordering::SeqCst) {
                loop {
                    if stop_flag.load(Ordering::SeqCst) {
                        break;
                    }
                    let buffered = feed.buffered_bytes();
                    snapshot.lock().unwrap().buffered_ms =
                        ((buffered as u64 * 1000) / stream_bps) as u32;
                    if buffered <= high_water_bytes {
                        break;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
                if stop_flag.load(Ordering::SeqCst) {
                    break;
                }

                let to_read = (remaining_bytes.min(raw_buf.len() as u64)) as usize;
                if let Err(e) = file.read_exact(&mut raw_buf[..to_read]) {
                    snapshot.lock().unwrap().status =
                        PlaybackStatus::Error(format!("讀取 DSF 資料失敗: {}", e));
                    feed.close_stream();
                    exclusive.stop();
                    asio.stop();
                    stop_flag.store(true, Ordering::SeqCst);
                    return false;
                }
                remaining_bytes -= to_read as u64;

                if is_asio_native {
                    if !lsb_first {
                        for b in &mut raw_buf[..to_read] {
                            *b = b.reverse_bits();
                        }
                    }
                    feed.push_bytes(gen, &raw_buf[..to_read]);
                } else {
                    dop_buf.clear();
                    for block in raw_buf[..to_read].chunks_exact(8192) {
                        let written = pack_dsd_pair_to_dop_frames(
                            &block[..4096],
                            &block[4096..8192],
                            lsb_first,
                            dop_frame_idx,
                            2048,
                            &mut dop_buf,
                        );
                        dop_frame_idx += written;
                    }
                    feed.push_bytes(gen, &dop_buf);
                }
                let buffered = feed.buffered_bytes();
                snapshot.lock().unwrap().buffered_ms =
                    ((buffered as u64 * 1000) / stream_bps) as u32;
            }

            while !stop_flag.load(Ordering::SeqCst)
                && feed.buffered_bytes() > 0
                && if is_asio_native { asio.is_busy() } else { exclusive.is_busy() }
            {
                let buffered = feed.buffered_bytes();
                snapshot.lock().unwrap().buffered_ms =
                    ((buffered as u64 * 1000) / stream_bps) as u32;
                thread::sleep(Duration::from_millis(20));
            }
            if !stop_flag.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(120));
            }
            feed.close_stream();
            while !stop_flag.load(Ordering::SeqCst)
                && if is_asio_native { asio.is_busy() } else { exclusive.is_busy() }
            {
                thread::sleep(Duration::from_millis(30));
            }
            dlna_rx.update_playback_progress("STOPPED", 0.0, None);
        }
        OutputTarget::WasapiShared { .. } => {
            snapshot.lock().unwrap().status = PlaybackStatus::Error(
                "DSF 原生直通不支援 WASAPI 共用模式；請改選 ASIO、DLNA 音響或 WASAPI 獨占模式"
                    .to_string(),
            );
            return false;
        }
    }

    !stop_flag.load(Ordering::SeqCst)
}

#[allow(clippy::too_many_arguments)]
fn run_upscale_worker(
    source: &AudioSource,
    start_sec: f64,
    track_title: &str,
    target_format: TargetFormat,
    dsp_cfg: RealtimeDspConfig,
    target: &OutputTarget,
    runtime: &Arc<tokio::runtime::Runtime>,
    http_client: &reqwest::Client,
    stream_server: &Arc<StreamServer>,
    dlna_rx: &Arc<DlnaReceiverController>,
    openhome_rx: &Arc<OpenHomeReceiverController>,
    dlna_pending: &Arc<Mutex<DlnaPendingTracks>>,
    prefetch_slot: &HttpPrefetchSlot,
    airplay_pcm_queue: &Arc<AirPlayPcmQueue>,
    airplay_flush_epoch: &Arc<AtomicU64>,
    airplay_cover: &Arc<Mutex<Option<(u64, Vec<u8>, &'static str)>>>,
    current_cover: &Arc<Mutex<(u64, Option<(Vec<u8>, &'static str)>)>>,
    upnp: &UpnpClient,
    exclusive: &Arc<ExclusiveController>,
    shared: &Arc<SharedOutputController>,
    asio: &Arc<AsioController>,
    feed: &Arc<LiveAudioRingFeed>,
    active_dlna: &Arc<Mutex<Option<DlnaDevice>>>,
    snapshot: &Arc<Mutex<EngineSnapshot>>,
    volume_bits: &Arc<AtomicU64>,
    stop_flag: &Arc<AtomicBool>,
    gapless_session: &mut Option<GaplessOutputSession>,
) -> bool {
    let (cover_art, remote_cover_url) = match source {
        AudioSource::LocalFile { path } => (extract_local_cover_art(path), None),
        AudioSource::AirPlayStream { session_id, .. } => {
            let cov = airplay_cover
                .lock()
                .unwrap()
                .as_ref()
                .filter(|(sid, _, _)| *sid == *session_id)
                .map(|(_, data, mime)| (data.clone(), *mime));
            (cov, None)
        }
        AudioSource::DlnaUrl { cover_url, .. } | AudioSource::OpenHomeUrl { cover_url, .. } => (
            None,
            cover_url
                .clone()
                .filter(|u| u.starts_with("http://") || u.starts_with("https://")),
        ),
        AudioSource::ExternalCapture { cover_url, .. } => (
            None,
            cover_url
                .clone()
                .filter(|u| u.starts_with("http://") || u.starts_with("https://")),
        ),
    };
    let (track_artist, track_album) = match source {
        AudioSource::DlnaUrl { artist, album, .. }
        | AudioSource::OpenHomeUrl { artist, album, .. }
        | AudioSource::AirPlayStream { artist, album, .. }
        | AudioSource::ExternalCapture { artist, album, .. } => (
            (!artist.trim().is_empty()).then(|| artist.clone()),
            (!album.trim().is_empty()).then(|| album.clone()),
        ),
        AudioSource::LocalFile { .. } => (None, None),
    };

    set_current_cover_art_shared(current_cover, snapshot, cover_art.clone());
    if cover_art.is_none() {
        if let Some(url) = remote_cover_url.clone() {
            let expected_ver = current_cover.lock().unwrap().0;
            let client = http_client.clone();
            let cur_cov = Arc::clone(current_cover);
            let snap_cov = Arc::clone(snapshot);
            runtime.spawn(async move {
                if let Ok(Ok(resp)) =
                    tokio::time::timeout(Duration::from_secs(4), client.get(&url).send()).await
                {
                    if resp.status().is_success() {
                        if let Ok(Ok(bytes)) =
                            tokio::time::timeout(Duration::from_secs(4), resp.bytes()).await
                        {
                            if !bytes.is_empty()
                                && bytes.len() <= 4 * 1024 * 1024
                                && is_supported_image_magic(&bytes)
                            {
                                let mime = infer_image_mime(&bytes);
                                let mut guard = cur_cov.lock().unwrap();
                                if guard.0 == expected_ver {
                                    guard.0 = guard.0.wrapping_add(1).max(1);
                                    let new_ver = guard.0;
                                    guard.1 = Some((bytes.to_vec(), mime));
                                    drop(guard);
                                    snap_cov.lock().unwrap().cover_art_version = new_ver;
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    if let AudioSource::LocalFile { path } = source {
        if is_local_dsf_source(source) {
            if let Some(old_sess) = gapless_session.take() {
                drain_and_close_gapless_session(
                    old_sess,
                    runtime,
                    upnp,
                    exclusive,
                    shared,
                    asio,
                    feed,
                    active_dlna,
                    stream_server,
                    dlna_rx,
                    snapshot,
                    stop_flag,
                );
            }
            return run_dsf_passthrough_worker(
                path,
                start_sec,
                track_title,
                cover_art,
                target,
                runtime,
                stream_server,
                dlna_rx,
                upnp,
                exclusive,
                asio,
                feed,
                active_dlna,
                snapshot,
                stop_flag,
            );
        }
    }

    let is_openhome = matches!(source, AudioSource::OpenHomeUrl { .. });
    let is_live_input = matches!(
        source,
        AudioSource::AirPlayStream { .. } | AudioSource::ExternalCapture { .. }
    );
    let mut pump = UpscalePump::new(
        start_sec,
        track_title,
        track_artist,
        track_album,
        cover_art,
        remote_cover_url,
        target_format,
        dsp_cfg,
        target,
        runtime,
        stream_server,
        dlna_rx,
        openhome_rx,
        is_openhome,
        is_live_input,
        upnp,
        exclusive,
        shared,
        asio,
        feed,
        active_dlna,
        snapshot,
        volume_bits,
        stop_flag,
        gapless_session,
    );

    let decode_res = match source {
        AudioSource::LocalFile { path } => {
            let path_str = path.to_string_lossy().to_string();
            stream_pcm_chunks(&path_str, |rate, l, r| pump.push_pcm(rate, l, r))
        }
        AudioSource::DlnaUrl { uri, .. } | AudioSource::OpenHomeUrl { uri, .. } => {
            let stream_res = match prefetch_slot.take_if_matches(uri) {
                Some(prefetched) => Ok(prefetched),
                None => open_http_audio_stream_ex(runtime, http_client, uri, Arc::clone(stop_flag)),
            };
            match stream_res {
                Ok(mut stream) => {
                    if stream.raw_lpcm.is_none()
                        && matches!(
                            target,
                            OutputTarget::Asio { .. }
                                | OutputTarget::WasapiExclusive { .. }
                                | OutputTarget::Dlna(_)
                        )
                    {
                        let mut magic = [0u8; 4];
                        let n = stream.reader.read(&mut magic).unwrap_or(0);
                        let _ = stream.reader.seek(SeekFrom::Start(0));
                        if n == 4 && &magic == b"DSD " {
                            drop(pump);
                            if let Some(old_sess) = gapless_session.take() {
                                drain_and_close_gapless_session(
                                    old_sess,
                                    runtime,
                                    upnp,
                                    exclusive,
                                    shared,
                                    asio,
                                    feed,
                                    active_dlna,
                                    stream_server,
                                    dlna_rx,
                                    snapshot,
                                    stop_flag,
                                );
                            }
                            return run_dsf_passthrough_reader(
                                stream.reader,
                                start_sec,
                                track_title,
                                None,
                                target,
                                runtime,
                                stream_server,
                                dlna_rx,
                                upnp,
                                exclusive,
                                asio,
                                feed,
                                active_dlna,
                                snapshot,
                                stop_flag,
                            );
                        }
                    }

                    let mut chunk_counter: u32 = 0;
                    let mut prefetch_triggered = false;
                    let on_chunk = |rate: u32, l: &[f64], r: &[f64]| -> bool {
                        if !pump.push_pcm(rate, l, r) {
                            return false;
                        }
                        chunk_counter = chunk_counter.wrapping_add(1);
                        if !prefetch_triggered
                            && chunk_counter % 16 == 4
                            && pump.is_initialized()
                        {
                            let next_uri = if is_openhome {
                                openhome_rx.peek_next_uri()
                            } else {
                                dlna_pending
                                    .lock()
                                    .unwrap()
                                    .queued_next
                                    .as_ref()
                                    .and_then(|s| match s {
                                        AudioSource::DlnaUrl { uri, .. }
                                        | AudioSource::OpenHomeUrl { uri, .. } => Some(uri.clone()),
                                        _ => None,
                                    })
                            };
                            if let Some(next_u) = next_uri {
                                if next_u != *uri {
                                    prefetch_slot.trigger_if_needed(
                                        &next_u,
                                        runtime,
                                        http_client,
                                        stop_flag,
                                    );
                                    prefetch_triggered = true;
                                }
                            }
                        }
                        true
                    };

                    if let Some(lpcm) = stream.raw_lpcm {
                        stream_raw_lpcm_be_reader(
                            stream.reader,
                            lpcm.sample_rate,
                            lpcm.channels,
                            lpcm.bits_per_sample,
                            on_chunk,
                        )
                    } else {
                        stream_pcm_from_reader(
                            stream.reader,
                            stream.known_len,
                            stream.ext_hint.as_deref(),
                            on_chunk,
                        )
                    }
                }
                Err(e) => Err(e),
            }
        }
        AudioSource::AirPlayStream { session_id, .. } => {
            let silence = vec![0.0f64; 2205];
            let is_dlna_out = matches!(target, OutputTarget::Dlna(_));
            let mut total_input_frames: u64 = 0;
            let mut seen_epoch = airplay_flush_epoch.load(Ordering::Acquire);
            let mut drift_integral_ppm = 0.0f64;
            let mut last_applied_ppm = 0.0f64;
            let mut last_drift_update = Instant::now();
            let mut last_packet_at = Instant::now();
            let mut last_keepalive_at = Instant::now();

            while !stop_flag.load(Ordering::SeqCst) {
                let req_epoch = airplay_flush_epoch.load(Ordering::Acquire);
                if req_epoch != seen_epoch {
                    seen_epoch = req_epoch;
                    pump.on_airplay_flush();
                    drift_integral_ppm = 0.0;
                    last_applied_ppm = 0.0;
                }

                let (chunk_opt, q_epoch, alive) =
                    airplay_pcm_queue.pop_wait(*session_id, Duration::from_millis(25));
                if q_epoch != seen_epoch {
                    seen_epoch = q_epoch;
                    pump.on_airplay_flush();
                    drift_integral_ppm = 0.0;
                    last_applied_ppm = 0.0;
                }

                if let Some(chunk) = chunk_opt {
                    last_packet_at = Instant::now();
                    total_input_frames += chunk.left.len() as u64;
                    if !pump.push_pcm(44_100, &chunk.left, &chunk.right) {
                        break;
                    }
                    if is_dlna_out {
                        snapshot.lock().unwrap().position_sec =
                            total_input_frames as f64 / 44_100.0;
                    }
                    if last_drift_update.elapsed() >= Duration::from_millis(120) {
                        last_drift_update = Instant::now();
                        pump.update_live_clock_drift(
                            &mut drift_integral_ppm,
                            &mut last_applied_ppm,
                        );
                    }
                } else if !alive {
                    break;
                } else if pump.is_initialized()
                    && last_packet_at.elapsed() >= Duration::from_millis(450)
                    && last_keepalive_at.elapsed() >= Duration::from_millis(200)
                    && pump.buffered_ms() < 180
                {
                    last_keepalive_at = Instant::now();
                    if !pump.push_pcm(44_100, &silence, &silence) {
                        break;
                    }
                }
            }
            Ok(44_100)
        }
        AudioSource::ExternalCapture {
            device_id,
            device_name,
            is_loopback,
            ..
        } => {
            let is_dlna_out = matches!(target, OutputTarget::Dlna(_));
            let mut total_input_frames: u64 = 0;
            let mut drift_integral_ppm = 0.0f64;
            let mut last_applied_ppm = 0.0f64;
            let mut last_drift_update = Instant::now();
            let snap_ref = Arc::clone(snapshot);
            let dev_fallback = device_name.clone();
            let loop_flag = *is_loopback;

            stream_wasapi_capture_f64(
                device_id,
                loop_flag,
                || !stop_flag.load(Ordering::SeqCst),
                |resolved_id, resolved_name, _in_rate| {
                    let mut snap = snap_ref.lock().unwrap();
                    if snap.capture_device_id.is_empty() {
                        snap.capture_device_id = resolved_id.to_string();
                    }
                    if dev_fallback.is_empty() && !resolved_name.is_empty() {
                        snap.file_name = if roo_output::is_process_loopback_id(device_id) {
                            format!("{} (App)", resolved_name)
                        } else if loop_flag {
                            format!("{} (Loopback)", resolved_name)
                        } else {
                            resolved_name.to_string()
                        };
                    }
                },
                |in_rate, left, right| {
                    total_input_frames += left.len() as u64;
                    if !pump.push_pcm(in_rate, left, right) {
                        return false;
                    }
                    if is_dlna_out {
                        snapshot.lock().unwrap().position_sec =
                            total_input_frames as f64 / in_rate.max(1) as f64;
                    }
                    if last_drift_update.elapsed() >= Duration::from_millis(120) {
                        last_drift_update = Instant::now();
                        pump.update_live_clock_drift(
                            &mut drift_integral_ppm,
                            &mut last_applied_ppm,
                        );
                    }
                    true
                },
            )
            .map(|_| 0u32)
        }
    };

    pump.finish(decode_res.map(|_| ()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_target_format_to_dsp_config() {
        let cfg_native = TargetFormat::Native.to_dsp_config(true, false, AiRestoreModel::FlashSr, 4, false, "precise-linear", -3.0, 5, false, DitherType::Gauss, true, Vec::new(), 0.0, None);
        assert!(!cfg_native.enabled);
        assert!(!cfg_native.ai_restore_enabled);
        assert!(!cfg_native.ai_use_cuda);
        assert!(cfg_native.adaptive_headroom);

        let cfg_native_ai = TargetFormat::Native.to_dsp_config(true, true, AiRestoreModel::Apollo, 4, true, "precise-linear", -3.0, 5, false, DitherType::Tpdf, false, Vec::new(), 0.0, None);
        assert!(cfg_native_ai.enabled);
        assert_eq!(cfg_native_ai.target_rate, 0);
        assert!(cfg_native_ai.ai_restore_enabled);
        assert!(cfg_native_ai.ai_use_cuda);
        assert!(!cfg_native_ai.adaptive_headroom);
        assert_eq!(cfg_native_ai.ai_restore_model, AiRestoreModel::Apollo);
        assert_eq!(cfg_native_ai.dither_type, DitherType::Tpdf);

        let cfg_pcm = TargetFormat::Pcm192k.to_dsp_config(true, true, AiRestoreModel::ApBwe, 4, false, "gauss-long", -1.5, 5, false, DitherType::NoiseShaped, true, Vec::new(), 0.0, None);
        assert!(cfg_pcm.enabled);
        assert!(cfg_pcm.ai_restore_enabled);
        assert_eq!(cfg_pcm.ai_restore_model, AiRestoreModel::ApBwe);
        assert_eq!(cfg_pcm.universr_steps, 4);
        assert_eq!(cfg_pcm.target_rate, 192_000);
        assert_eq!(cfg_pcm.dsd_mode, "");
        assert_eq!(cfg_pcm.filter_name, "gauss-long");
        assert_eq!(cfg_pcm.dither_type, DitherType::NoiseShaped);
        assert!(cfg_pcm.adaptive_headroom);

        assert_eq!(TargetFormat::Pcm384k.label(), "PCM 8x (352.8 / 384 kHz)");
        assert!(!TargetFormat::Pcm384k.is_dsd());
        assert!(!TargetFormat::Pcm384k.is_native_dsd());
        assert!(!TargetFormat::Pcm384k.is_dop());
        let cfg_pcm8x = TargetFormat::Pcm384k.to_dsp_config(true, false, AiRestoreModel::FlashSr, 2, false, "precise-linear", -3.0, 5, false, DitherType::Gauss, true, Vec::new(), 0.0, None);
        assert!(cfg_pcm8x.enabled);
        assert_eq!(cfg_pcm8x.target_rate, 384_000);
        assert_eq!(cfg_pcm8x.dsd_mode, "");
        assert_eq!(RealtimeDspPipeline::compute_rates(44_100, &cfg_pcm8x), (352_800, 0, 8, false));
        assert_eq!(RealtimeDspPipeline::compute_rates(48_000, &cfg_pcm8x), (384_000, 0, 8, false));

        assert_eq!(TargetFormat::Pcm768k.label(), "PCM 16x (705.6 / 768 kHz)");
        assert!(!TargetFormat::Pcm768k.is_dsd());
        assert!(!TargetFormat::Pcm768k.is_native_dsd());
        assert!(!TargetFormat::Pcm768k.is_dop());
        let cfg_pcm16x = TargetFormat::Pcm768k.to_dsp_config(true, false, AiRestoreModel::FlashSr, 2, false, "precise-linear", -3.0, 5, false, DitherType::Gauss, true, Vec::new(), 0.0, None);
        assert!(cfg_pcm16x.enabled);
        assert_eq!(cfg_pcm16x.target_rate, 768_000);
        assert_eq!(cfg_pcm16x.dsd_mode, "");
        assert_eq!(RealtimeDspPipeline::compute_rates(44_100, &cfg_pcm16x), (705_600, 0, 16, false));
        assert_eq!(RealtimeDspPipeline::compute_rates(48_000, &cfg_pcm16x), (768_000, 0, 16, false));

        let cfg_dsd_dop = TargetFormat::Dsd64Dop.to_dsp_config(true, false, AiRestoreModel::FlashSr, 4, false, "poly-ext2", -3.0, 5, false, DitherType::Gauss, true, Vec::new(), 0.0, None);
        assert!(cfg_dsd_dop.enabled);
        assert_eq!(cfg_dsd_dop.dsd_mode, "dsd64");
        assert!(!cfg_dsd_dop.dsd_48k);
        assert!(TargetFormat::Dsd64Dop.is_dop());
        assert!(!TargetFormat::Dsd64Dop.is_native_dsd());

        let cfg_dsd64_native = TargetFormat::Dsd64Native.to_dsp_config(true, false, AiRestoreModel::FlashSr, 4, false, "poly-ext2", -3.0, 5, true, DitherType::Gauss, true, Vec::new(), 0.0, None);
        assert_eq!(cfg_dsd64_native.dsd_mode, "dsd64");
        assert!(cfg_dsd64_native.dsd_48k);
        assert!(TargetFormat::Dsd64Native.is_native_dsd());

        let snap_default = EngineSnapshot::default();
        assert!(!snap_default.ai_active);
        assert!(!snap_default.gpu_active);
        assert!(snap_default.adaptive_headroom_enabled);
        assert!(!snap_default.airplay_fixed_volume);

        let cfg_dsd128 = TargetFormat::Dsd128Native.to_dsp_config(true, false, AiRestoreModel::FlashSr, 4, false, "poly-ext2", -3.0, 7, false, DitherType::Gauss, true, Vec::new(), 0.0, None);
        assert_eq!(cfg_dsd128.dsd_mode, "dsd128");
        assert_eq!(cfg_dsd128.dsd_order, 7);
        assert!(TargetFormat::Dsd128Native.is_native_dsd());

        let cfg_dsd256 = TargetFormat::Dsd256Native.to_dsp_config(true, false, AiRestoreModel::FlashSr, 4, false, "poly-ext2", -3.0, 7, false, DitherType::Gauss, true, Vec::new(), 0.0, None);
        assert_eq!(cfg_dsd256.dsd_mode, "dsd256");
        assert!(TargetFormat::Dsd256Native.is_native_dsd());
        assert_eq!(TargetFormat::Dsd256Native.label(), "DSD256");

        let cfg_dsd512 = TargetFormat::Dsd512Native.to_dsp_config(true, false, AiRestoreModel::FlashSr, 99, false, "poly-ext2", -3.0, 75, true, DitherType::None, false, Vec::new(), 0.0, None);
        assert_eq!(cfg_dsd512.dsd_mode, "dsd512");
        assert_eq!(cfg_dsd512.universr_steps, 2);
        assert_eq!(cfg_dsd512.dsd_order, 75);
        assert!(cfg_dsd512.dsd_48k);
        assert_eq!(cfg_dsd512.dither_type, DitherType::None);
        assert!(TargetFormat::Dsd512Native.is_native_dsd());
        assert_eq!(TargetFormat::Dsd512Native.label(), "DSD512");

        let dlna_dev = DlnaDevice {
            udn: "uuid:test-t8".to_string(),
            name: "T8".to_string(),
            model: "T8".to_string(),
            manufacturer: "Eversolo".to_string(),
            ip: "192.168.1.10".to_string(),
            location: "http://192.168.1.10/desc.xml".to_string(),
            av_transport_url: "http://192.168.1.10/avt".to_string(),
            av_transport_service_type: "urn:schemas-upnp-org:service:AVTransport:1".to_string(),
            rendering_control_url: None,
            rendering_control_service_type: String::new(),
            connection_manager_url: None,
            connection_manager_service_type: String::new(),
            supports_dsd: true,
        };
        let routing_dlna = RoutingConfig {
            target_format: TargetFormat::Dsd512Native,
            dsp_enabled: true,
            ai_restore_enabled: false,
            ai_restore_model: AiRestoreModel::FlashSr,
            universr_steps: 4,
            ai_use_cuda: false,
            filter_id: "poly-ext2".to_string(),
            headroom_db: -3.0,
            dsd_order: 75,
            dsd_48k: true,
            dither_type: DitherType::None,
            adaptive_headroom: true,
            peq_bands: Vec::new(),
            peq_pre_gain_db: 0.0,
            convolution_ir_path: None,
            output_target: OutputTarget::Dlna(dlna_dev),
        };
        assert!(!routing_dlna.dsp_config().dsd_48k);

        let routing_wasapi = RoutingConfig {
            output_target: OutputTarget::WasapiExclusive {
                device_id: String::new(),
            },
            ..routing_dlna
        };
        assert!(routing_wasapi.dsp_config().dsd_48k);

        let routing_asio = RoutingConfig {
            output_target: OutputTarget::Asio {
                device_id: "{11943522-D565-11D2-854F-00A0C99F5D21}".to_string(),
            },
            ..routing_wasapi
        };
        assert!(routing_asio.dsp_config().dsd_48k);

        // Gapless session compatibility check
        assert!(same_dsp_session_config(&cfg_pcm, &cfg_pcm));
        assert!(!same_dsp_session_config(&cfg_pcm, &cfg_pcm8x));
        assert_ne!(routing_wasapi.output_target.key(), routing_asio.output_target.key());
        assert_eq!(routing_wasapi.output_target.key(), OutputTargetKey::WasapiExclusive(String::new()));
    }

    #[test]
    fn test_list_filters_includes_sinc_m_and_sinc_l() {
        let filters = AudioEngine::list_filters();
        assert!(!filters.is_empty());
        assert!(filters.iter().any(|f| f.id == "sinc-m"));
        assert!(filters.iter().any(|f| f.id == "sinc-l"));
    }

    #[test]
    fn test_pack_dsf_blocks_to_dop_size_and_markers() {
        let block = vec![0x69u8; 8192];
        let mut frame_idx = 0usize;
        let mut out = Vec::new();
        pack_dsf_blocks_to_dop(&block, &mut frame_idx, &mut out);
        assert_eq!(frame_idx, 2048);
        assert_eq!(out.len(), 2048 * 6);
        assert_eq!(out[2], 0x05);
        assert_eq!(out[5], 0x05);
        assert_eq!(out[8], 0xFA);
        assert_eq!(out[11], 0xFA);
    }

    #[test]
    fn test_external_capture_source_labels() {
        let cable = AudioSource::ExternalCapture {
            device_id: "vb-1".to_string(),
            device_name: "CABLE Output (VB-Audio Virtual Cable)".to_string(),
            is_loopback: false,
            artist: String::new(),
            album: String::new(),
            cover_url: None,
        };
        assert_eq!(cable.kind_label(), "外部音訊擷取");
        assert_eq!(
            cable.display_title(),
            "CABLE Output (VB-Audio Virtual Cable)"
        );

        let loopback = AudioSource::ExternalCapture {
            device_id: "spk-1".to_string(),
            device_name: "Speakers (Realtek)".to_string(),
            is_loopback: true,
            artist: String::new(),
            album: String::new(),
            cover_url: None,
        };
        assert_eq!(loopback.kind_label(), "外部音訊擷取");
        assert_eq!(loopback.display_title(), "Speakers (Realtek) (Loopback)");
    }

    #[test]
    fn test_is_local_dsf_source() {
        assert!(is_local_dsf_source(&AudioSource::LocalFile {
            path: PathBuf::from("album/01.dsf"),
        }));
        assert!(is_local_dsf_source(&AudioSource::LocalFile {
            path: PathBuf::from("album/02.DSF"),
        }));
        assert!(!is_local_dsf_source(&AudioSource::LocalFile {
            path: PathBuf::from("album/03.flac"),
        }));
        assert!(!is_local_dsf_source(&AudioSource::LocalFile {
            path: PathBuf::from("album/04.wav"),
        }));
    }

    #[test]
    fn test_build_aligned_silence_bytes_formats_and_alignment() {
        let mut dop_idx = 0usize;
        // PCM 24-bit @ 192 kHz (6-byte frame aligned, zeroed)
        let pcm24 = build_aligned_silence_bytes(192_000 * 6, 0, 500, false, false, false, &mut dop_idx);
        assert!(!pcm24.is_empty());
        assert_eq!(pcm24.len() % 6, 0);
        assert!(pcm24.iter().all(|&b| b == 0));

        // PCM 32-bit @ 384 kHz (8-byte frame aligned, zeroed)
        let pcm32 = build_aligned_silence_bytes(384_000 * 8, 0, 500, false, false, true, &mut dop_idx);
        assert!(!pcm32.is_empty());
        assert_eq!(pcm32.len() % 8, 0);
        assert!(pcm32.iter().all(|&b| b == 0));

        // Native DSD64 (8192-byte DSF block aligned, 0x69 idle pattern)
        let native_dsd = build_aligned_silence_bytes(2_822_400 / 4, 2_822_400, 900, true, false, false, &mut dop_idx);
        assert!(!native_dsd.is_empty());
        assert_eq!(native_dsd.len() % 8192, 0);
        assert!(native_dsd.iter().all(|&b| b == 0x69));

        // DoP DSD64 (6-byte frame aligned, alternating 0x05/0xFA markers with balanced DSD silence)
        let mut dop_idx2 = 0usize;
        let dop_dsd = build_aligned_silence_bytes(176_400 * 6, 2_822_400, 500, false, true, false, &mut dop_idx2);
        assert!(!dop_dsd.is_empty());
        assert_eq!(dop_dsd.len() % 6, 0);
        assert!(dop_idx2 > 0);
        let expected_dop_byte = 0x69u8.reverse_bits();
        assert_eq!(dop_dsd[0], expected_dop_byte);
        assert_eq!(dop_dsd[1], expected_dop_byte);
        assert_eq!(dop_dsd[2], 0x05);
        assert_eq!(dop_dsd[3], expected_dop_byte);
        assert_eq!(dop_dsd[4], expected_dop_byte);
        assert_eq!(dop_dsd[5], 0x05);
        assert_eq!(dop_dsd[8], 0xFA);
        assert_eq!(dop_dsd[11], 0xFA);
    }
}
