use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use roo_decoder::{pack_dsd_pair_to_dop_frames, stream_pcm_chunks};
use roo_dsp::live_bridge::{
    parse_query_rate, register_live_reader_factory, LiveAudioRingFeed,
};
use roo_dsp::{
    FilterDescriptor, RealtimeDspConfig, RealtimeDspPipeline, REGISTRY,
};
use roo_output::{
    list_render_devices, probe_exclusive_device, ExclusiveController, ExclusiveStartOptions,
    ProbeResult, RenderAudioDevice, SharedOutputController, SharedStartOptions,
};

use crate::dlna_client::{
    detect_lan_ipv4_for_target, discover_dlna_renderers, DlnaDevice, UpnpClient,
};
use crate::stream_server::{LiveHttpStream, StreamKind, StreamServer};

const LIVE_PATH_KEY: &str = "/upscaler/live.wav";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    WasapiExclusive,
    WasapiShared,
    DlnaRenderer,
}

impl OutputMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::WasapiExclusive => "WASAPI 獨占",
            Self::WasapiShared => "WASAPI 共用",
            Self::DlnaRenderer => "DLNA 音響",
        }
    }
}

#[derive(Debug, Clone)]
pub enum OutputTarget {
    WasapiExclusive { device_id: String },
    WasapiShared { device_id: String },
    Dlna(DlnaDevice),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetFormat {
    Native,
    Pcm96k,
    Pcm192k,
    Dsd64Dop,
    Dsd64Native,
    Dsd128Native,
    Dsd256Native,
}

impl TargetFormat {
    pub const ALL: [TargetFormat; 7] = [
        TargetFormat::Native,
        TargetFormat::Pcm96k,
        TargetFormat::Pcm192k,
        TargetFormat::Dsd64Dop,
        TargetFormat::Dsd64Native,
        TargetFormat::Dsd128Native,
        TargetFormat::Dsd256Native,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Native => "原音直出 (1x)",
            Self::Pcm96k => "PCM 2x (88.2 / 96 kHz)",
            Self::Pcm192k => "PCM 4x (176.4 / 192 kHz)",
            Self::Dsd64Dop => "DSD64 (DoP)",
            Self::Dsd64Native => "DSD64 (Native DSD)",
            Self::Dsd128Native => "DSD128 (Native DSD)",
            Self::Dsd256Native => "DSD256 (Native DSD)",
        }
    }

    pub fn is_dsd(&self) -> bool {
        matches!(
            self,
            Self::Dsd64Dop | Self::Dsd64Native | Self::Dsd128Native | Self::Dsd256Native
        )
    }

    pub fn is_native_dsd(&self) -> bool {
        matches!(
            self,
            Self::Dsd64Native | Self::Dsd128Native | Self::Dsd256Native
        )
    }

    pub fn is_dop(&self) -> bool {
        matches!(self, Self::Dsd64Dop)
    }

    pub fn to_dsp_config(
        &self,
        dsp_enabled: bool,
        filter_id: &str,
        headroom_db: f64,
        dsd_order: u8,
    ) -> RealtimeDspConfig {
        let (enabled, target_rate, dsd_mode) = if !dsp_enabled || *self == Self::Native {
            (false, 44_100, String::new())
        } else {
            match self {
                Self::Native => (false, 44_100, String::new()),
                Self::Pcm96k => (true, 96_000, String::new()),
                Self::Pcm192k => (true, 192_000, String::new()),
                Self::Dsd64Dop | Self::Dsd64Native => (true, 352_800, "dsd64".to_string()),
                Self::Dsd128Native => (true, 352_800, "dsd128".to_string()),
                Self::Dsd256Native => (true, 352_800, "dsd256".to_string()),
            }
        };

        RealtimeDspConfig {
            enabled,
            target_rate,
            filter_name: filter_id.to_string(),
            headroom_db,
            dsd_mode,
            dsd_order,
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
            Self::Idle => "待命 (請開啟本機音檔)".to_string(),
            Self::Decoding => "解碼與預熱升頻緩衝中...".to_string(),
            Self::Playing => "播放中".to_string(),
            Self::Paused => "已暫停".to_string(),
            Self::Stopped => "已停止".to_string(),
            Self::Error(msg) => format!("錯誤: {}", msg),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineSnapshot {
    pub status: PlaybackStatus,
    pub file_path: Option<PathBuf>,
    pub file_name: String,
    pub input_rate: u32,
    pub output_rate: u32,
    pub dsd_rate: u32,
    pub stream_rate: u32,
    pub position_sec: f64,
    pub underruns: u64,
    pub buffered_ms: u32,
    pub output_mode: OutputMode,
    pub dlna_target_name: String,
    pub stream_url: String,
}

impl Default for EngineSnapshot {
    fn default() -> Self {
        Self {
            status: PlaybackStatus::Idle,
            file_path: None,
            file_name: "尚未載入音檔".to_string(),
            input_rate: 0,
            output_rate: 0,
            dsd_rate: 0,
            stream_rate: 0,
            position_sec: 0.0,
            underruns: 0,
            buffered_ms: 0,
            output_mode: OutputMode::WasapiExclusive,
            dlna_target_name: String::new(),
            stream_url: String::new(),
        }
    }
}

pub struct AudioEngine {
    runtime: Arc<tokio::runtime::Runtime>,
    stream_server: Arc<StreamServer>,
    upnp: UpnpClient,
    exclusive: Arc<ExclusiveController>,
    shared: Arc<SharedOutputController>,
    feed: Arc<LiveAudioRingFeed>,
    active_dlna: Arc<Mutex<Option<DlnaDevice>>>,
    snapshot: Arc<Mutex<EngineSnapshot>>,
    volume_bits: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl AudioEngine {
    pub fn new() -> Arc<Self> {
        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_name("roo-upscaler-net")
                .build()
                .expect("create tokio runtime"),
        );
        let stream_server =
            StreamServer::start(&runtime, 39840).expect("start HTTP stream server");

        let feed = LiveAudioRingFeed::new(44_100, 1024 * 1024);
        let feed_ref = Arc::clone(&feed);
        register_live_reader_factory(
            LIVE_PATH_KEY,
            Arc::new(move |path_and_query| {
                let rate = parse_query_rate(path_and_query);
                Some(Box::new(feed_ref.open_reader(rate)))
            }),
        );

        Arc::new(Self {
            runtime,
            stream_server,
            upnp: UpnpClient::new(),
            exclusive: Arc::new(ExclusiveController::new()),
            shared: Arc::new(SharedOutputController::new()),
            feed,
            active_dlna: Arc::new(Mutex::new(None)),
            snapshot: Arc::new(Mutex::new(EngineSnapshot::default())),
            volume_bits: Arc::new(AtomicU64::new(1.0f64.to_bits())),
            stop_flag: Arc::new(AtomicBool::new(false)),
            worker: Mutex::new(None),
        })
    }

    pub fn stream_port(&self) -> u16 {
        self.stream_server.port()
    }

    pub fn list_filters() -> Vec<FilterDescriptor> {
        REGISTRY
            .list()
            .into_iter()
            .filter(|f| f.id != "sinc-m" && f.id != "sinc-l")
            .collect()
    }

    pub fn list_devices() -> Vec<RenderAudioDevice> {
        list_render_devices()
    }

    pub fn probe_device(device_id: Option<&str>) -> ProbeResult {
        probe_exclusive_device(device_id)
    }

    pub fn discover_dlna_blocking(&self) -> Vec<DlnaDevice> {
        self.runtime
            .block_on(discover_dlna_renderers(Duration::from_millis(2200)))
    }

    pub fn snapshot(&self) -> EngineSnapshot {
        self.snapshot.lock().unwrap().clone()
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
        self.stop_flag.store(true, Ordering::SeqCst);
        self.feed.close_stream();
        self.stream_server.close_active();
        self.exclusive.stop();
        self.shared.stop();
        if let Some(dev) = self.active_dlna.lock().unwrap().take() {
            let upnp = self.upnp.clone();
            let _ = self.runtime.block_on(async move {
                let _ = tokio::time::timeout(Duration::from_millis(1200), upnp.stop(&dev)).await;
            });
        }
        if let Some(handle) = self.worker.lock().unwrap().take() {
            let _ = handle.join();
        }
        let mut snap = self.snapshot.lock().unwrap();
        if !matches!(snap.status, PlaybackStatus::Error(_)) {
            snap.status = if snap.file_path.is_some() {
                PlaybackStatus::Stopped
            } else {
                PlaybackStatus::Idle
            };
        }
        snap.position_sec = 0.0;
        snap.buffered_ms = 0;
        snap.stream_url.clear();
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
    }

    pub fn play_file(
        &self,
        path: PathBuf,
        target_format: TargetFormat,
        dsp_cfg: RealtimeDspConfig,
        target: OutputTarget,
    ) {
        self.stop();

        let (output_mode, dlna_name) = match &target {
            OutputTarget::WasapiExclusive { .. } => (OutputMode::WasapiExclusive, String::new()),
            OutputTarget::WasapiShared { .. } => (OutputMode::WasapiShared, String::new()),
            OutputTarget::Dlna(dev) => (OutputMode::DlnaRenderer, dev.name.clone()),
        };

        if output_mode != OutputMode::DlnaRenderer && dsp_cfg.enabled && target_format.is_native_dsd() {
            let mut snap = self.snapshot.lock().unwrap();
            snap.file_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string();
            snap.file_path = Some(path);
            snap.output_mode = output_mode;
            snap.dlna_target_name = dlna_name;
            snap.status = PlaybackStatus::Error(
                "Native DSD (DSF 位元流) 僅支援輸出至 DLNA 音響設備；本機 WASAPI 請改選 DSD64 (DoP) 或 PCM 升頻"
                    .to_string(),
            );
            return;
        }

        if output_mode == OutputMode::WasapiShared && !dsp_cfg.dsd_mode.trim().is_empty() {
            let mut snap = self.snapshot.lock().unwrap();
            snap.file_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string();
            snap.file_path = Some(path);
            snap.output_mode = output_mode;
            snap.dlna_target_name = dlna_name;
            snap.status = PlaybackStatus::Error(
                "WASAPI 共用模式經由系統混音器，無法直出 DoP DSD；請改選 WASAPI 獨占模式或切換回 PCM 升頻"
                    .to_string(),
            );
            return;
        }

        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        {
            let mut snap = self.snapshot.lock().unwrap();
            snap.status = PlaybackStatus::Decoding;
            snap.file_path = Some(path.clone());
            snap.file_name = file_name.clone();
            snap.input_rate = 0;
            snap.output_rate = 0;
            snap.dsd_rate = 0;
            snap.stream_rate = 0;
            snap.position_sec = 0.0;
            snap.underruns = 0;
            snap.buffered_ms = 0;
            snap.output_mode = output_mode;
            snap.dlna_target_name = dlna_name;
            snap.stream_url.clear();
        }

        self.stop_flag.store(false, Ordering::SeqCst);

        let runtime = Arc::clone(&self.runtime);
        let stream_server = Arc::clone(&self.stream_server);
        let upnp = self.upnp.clone();
        let exclusive = Arc::clone(&self.exclusive);
        let shared = Arc::clone(&self.shared);
        let feed = Arc::clone(&self.feed);
        let active_dlna = Arc::clone(&self.active_dlna);
        let snapshot = Arc::clone(&self.snapshot);
        let volume_bits = Arc::clone(&self.volume_bits);
        let stop_flag = Arc::clone(&self.stop_flag);

        let handle = thread::Builder::new()
            .name("roo-upscaler-dsp".to_string())
            .spawn(move || {
                roo_dsp::set_macos_dsp_thread_qos();
                run_file_upscale_worker(
                    path,
                    file_name,
                    target_format,
                    dsp_cfg,
                    target,
                    runtime,
                    stream_server,
                    upnp,
                    exclusive,
                    shared,
                    feed,
                    active_dlna,
                    snapshot,
                    volume_bits,
                    stop_flag,
                );
            })
            .expect("spawn audio engine worker");

        *self.worker.lock().unwrap() = Some(handle);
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

#[allow(clippy::too_many_arguments)]
fn run_file_upscale_worker(
    path: PathBuf,
    file_name: String,
    target_format: TargetFormat,
    dsp_cfg: RealtimeDspConfig,
    target: OutputTarget,
    runtime: Arc<tokio::runtime::Runtime>,
    stream_server: Arc<StreamServer>,
    upnp: UpnpClient,
    exclusive: Arc<ExclusiveController>,
    shared: Arc<SharedOutputController>,
    feed: Arc<LiveAudioRingFeed>,
    active_dlna: Arc<Mutex<Option<DlnaDevice>>>,
    snapshot: Arc<Mutex<EngineSnapshot>>,
    volume_bits: Arc<AtomicU64>,
    stop_flag: Arc<AtomicBool>,
) {
    let path_str = path.to_string_lossy().to_string();
    let mut pipeline: Option<RealtimeDspPipeline> = None;
    let mut active_gen: u64 = 0;
    let mut http_stream: Option<Arc<LiveHttpStream>> = None;
    let mut stream_bps: u64 = 1;
    let mut high_water_bytes: usize = 512 * 1024;
    let mut dsp_buf = Vec::<u8>::new();
    let mut dop_buf = Vec::<u8>::new();
    let mut dop_frame_idx: usize = 0;
    let is_dlna = matches!(target, OutputTarget::Dlna(_));
    let dlna_native_dsd = is_dlna && dsp_cfg.enabled && target_format.is_native_dsd();

    let decode_res = stream_pcm_chunks(&path_str, |in_rate, left, right| {
        if stop_flag.load(Ordering::SeqCst) {
            return false;
        }

        if pipeline.is_none() {
            let p = RealtimeDspPipeline::new(in_rate, &dsp_cfg);
            let sr = if dlna_native_dsd && p.dsd_rate() > 0 {
                p.dsd_rate()
            } else {
                calc_stream_rate(&p)
            };

            {
                let mut snap = snapshot.lock().unwrap();
                snap.input_rate = p.input_rate();
                snap.output_rate = p.output_rate();
                snap.dsd_rate = p.dsd_rate();
                snap.stream_rate = sr;
            }

            match &target {
                OutputTarget::WasapiExclusive { device_id }
                | OutputTarget::WasapiShared { device_id } => {
                    stream_bps = (sr as u64).saturating_mul(6).max(1);
                    let ring_cap = (stream_bps as usize).saturating_mul(4).max(512 * 1024);
                    high_water_bytes = (stream_bps as usize).saturating_mul(2).max(256 * 1024);
                    let gen = feed.reset_stream(sr, ring_cap);
                    active_gen = gen;

                    let url = format!("http://127.0.0.1:0{}?rate={}", LIVE_PATH_KEY, sr);
                    let snap_ev = Arc::clone(&snapshot);
                    let stop_ev = Arc::clone(&stop_flag);
                    let emit_event = move |ev: serde_json::Value| {
                        let kind = ev.get("ev").and_then(|v| v.as_str()).unwrap_or("");
                        let mut snap = snap_ev.lock().unwrap();
                        match kind {
                            "ready" => {
                                if !matches!(snap.status, PlaybackStatus::Paused) {
                                    snap.status = PlaybackStatus::Playing;
                                }
                            }
                            "pos" => {
                                if let Some(sec) = ev.get("sec").and_then(|v| v.as_f64()) {
                                    snap.position_sec = sec;
                                }
                                if let Some(u) = ev.get("underruns").and_then(|v| v.as_u64()) {
                                    snap.underruns = u;
                                }
                            }
                            "eof" => {
                                snap.status = PlaybackStatus::Stopped;
                            }
                            "fail" => {
                                let msg = ev
                                    .get("msg")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("WASAPI output failed")
                                    .to_string();
                                snap.status = PlaybackStatus::Error(msg);
                                stop_ev.store(true, Ordering::SeqCst);
                            }
                            _ => {}
                        }
                    };

                    let start_res = match &target {
                        OutputTarget::WasapiExclusive { .. } => exclusive.start(
                            ExclusiveStartOptions {
                                url,
                                rate: sr,
                                start_byte: 0,
                                device_id: device_id.clone(),
                            },
                            emit_event,
                        ),
                        OutputTarget::WasapiShared { .. } => shared.start(
                            SharedStartOptions {
                                url,
                                rate: sr,
                                start_byte: 0,
                                device_id: device_id.clone(),
                            },
                            emit_event,
                        ),
                        OutputTarget::Dlna(_) => unreachable!(),
                    };

                    if let Err(err_msg) = start_res {
                        snapshot.lock().unwrap().status = PlaybackStatus::Error(err_msg);
                        stop_flag.store(true, Ordering::SeqCst);
                        return false;
                    }
                }
                OutputTarget::Dlna(dev) => {
                    let stream_kind = if dlna_native_dsd && p.dsd_rate() > 0 {
                        // 2 channels * 1 bit/sample = dsd_rate / 4 bytes/sec
                        stream_bps = (p.dsd_rate() as u64 / 4).max(1);
                        StreamKind::Dsf {
                            dsd_rate: p.dsd_rate(),
                        }
                    } else {
                        stream_bps = (sr as u64).saturating_mul(6).max(1);
                        StreamKind::Wav24 { rate: sr }
                    };

                    let ring_cap = (stream_bps as usize).saturating_mul(5).max(1024 * 1024);
                    high_water_bytes = (stream_bps as usize).saturating_mul(3).max(512 * 1024);
                    let live = stream_server.create_stream(stream_kind, ring_cap);

                    let lan_ip = detect_lan_ipv4_for_target(&dev.ip);
                    let url = format!(
                        "http://{}:{}/stream/{}/{}",
                        lan_ip,
                        stream_server.port(),
                        live.token,
                        stream_kind.filename()
                    );

                    snapshot.lock().unwrap().stream_url = url.clone();
                    *active_dlna.lock().unwrap() = Some(dev.clone());

                    let dev_clone = dev.clone();
                    let upnp_clone = upnp.clone();
                    let proto = stream_kind.protocol_info();
                    let title = file_name.clone();
                    let push_res = runtime.block_on(async move {
                        let _ = upnp_clone.stop(&dev_clone).await;
                        upnp_clone
                            .set_av_transport_uri(&dev_clone, &url, &title, &proto)
                            .await?;
                        upnp_clone.play(&dev_clone).await
                    });

                    if let Err(e) = push_res {
                        snapshot.lock().unwrap().status =
                            PlaybackStatus::Error(format!("DLNA 推送失敗: {}", e));
                        *active_dlna.lock().unwrap() = None;
                        stream_server.close_active();
                        stop_flag.store(true, Ordering::SeqCst);
                        return false;
                    }

                    snapshot.lock().unwrap().status = PlaybackStatus::Playing;
                    http_stream = Some(live);
                }
            }

            pipeline = Some(p);
        }

        // Backpressure loop so decoding/DSP stays ahead without growing unbounded memory.
        loop {
            if stop_flag.load(Ordering::SeqCst) {
                return false;
            }
            let buffered = if let Some(live) = &http_stream {
                live.buffered_bytes()
            } else {
                feed.buffered_bytes()
            };
            snapshot.lock().unwrap().buffered_ms =
                ((buffered as u64 * 1000) / stream_bps) as u32;
            if buffered <= high_water_bytes {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }

        // For DLNA Native DSD, gain is still applied via headroom_gain in Stage 1; volume slider maps to UPnP SetVolume.
        let gain = if is_dlna {
            1.0
        } else {
            f64::from_bits(volume_bits.load(Ordering::Relaxed))
        };

        if let Some(p) = pipeline.as_mut() {
            p.process_to_output_into(left, right, gain, &mut dsp_buf);
            if p.dsd_rate() > 0 && !dlna_native_dsd {
                pack_dsf_blocks_to_dop(&dsp_buf, &mut dop_frame_idx, &mut dop_buf);
                if let Some(live) = &http_stream {
                    live.push_bytes(&dop_buf);
                } else {
                    feed.push_bytes(active_gen, &dop_buf);
                }
            } else if let Some(live) = &http_stream {
                live.push_bytes(&dsp_buf);
            } else {
                feed.push_bytes(active_gen, &dsp_buf);
            }

            let buffered = if let Some(live) = &http_stream {
                live.buffered_bytes()
            } else {
                feed.buffered_bytes()
            };
            snapshot.lock().unwrap().buffered_ms =
                ((buffered as u64 * 1000) / stream_bps) as u32;
        }

        true
    });

    if let Err(e) = decode_res {
        snapshot.lock().unwrap().status = PlaybackStatus::Error(format!("解碼失敗: {}", e));
        feed.close_stream();
        stream_server.close_active();
        exclusive.stop();
        shared.stop();
        return;
    }

    if let Some(live) = http_stream {
        live.mark_eof();
        // Poll DLNA renderer transport & elapsed time until it stops or user stops.
        let dlna_dev = active_dlna.lock().unwrap().clone();
        while !stop_flag.load(Ordering::SeqCst) {
            let buffered = live.buffered_bytes();
            snapshot.lock().unwrap().buffered_ms =
                ((buffered as u64 * 1000) / stream_bps) as u32;

            if let Some(dev) = &dlna_dev {
                let (state_res, pos_res) = runtime.block_on(async {
                    let st = upnp.get_transport_state(dev).await;
                    let pos = upnp.get_position_secs(dev).await;
                    (st, pos)
                });
                if let Ok(Some(sec)) = pos_res {
                    snapshot.lock().unwrap().position_sec = sec;
                }
                if let Ok(st) = state_res {
                    let upper = st.to_ascii_uppercase();
                    if upper == "STOPPED" && buffered == 0 {
                        snapshot.lock().unwrap().status = PlaybackStatus::Stopped;
                        break;
                    } else if upper == "PAUSED_PLAYBACK" {
                        snapshot.lock().unwrap().status = PlaybackStatus::Paused;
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
    } else {
        while !stop_flag.load(Ordering::SeqCst) && feed.buffered_bytes() > 0 {
            let busy = match &target {
                OutputTarget::WasapiExclusive { .. } => exclusive.is_busy(),
                OutputTarget::WasapiShared { .. } => shared.is_busy(),
                OutputTarget::Dlna(_) => false,
            };
            if !busy {
                break;
            }
            let buffered = feed.buffered_bytes();
            snapshot.lock().unwrap().buffered_ms =
                ((buffered as u64 * 1000) / stream_bps) as u32;
            thread::sleep(Duration::from_millis(20));
        }

        if !stop_flag.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(120));
        }
        feed.close_stream();

        while !stop_flag.load(Ordering::SeqCst) {
            let busy = match &target {
                OutputTarget::WasapiExclusive { .. } => exclusive.is_busy(),
                OutputTarget::WasapiShared { .. } => shared.is_busy(),
                OutputTarget::Dlna(_) => false,
            };
            if !busy {
                break;
            }
            thread::sleep(Duration::from_millis(30));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_target_format_to_dsp_config() {
        let cfg_native = TargetFormat::Native.to_dsp_config(true, "precise-linear", -3.0, 5);
        assert!(!cfg_native.enabled);

        let cfg_pcm = TargetFormat::Pcm192k.to_dsp_config(true, "gauss-long", -1.5, 5);
        assert!(cfg_pcm.enabled);
        assert_eq!(cfg_pcm.target_rate, 192_000);
        assert_eq!(cfg_pcm.dsd_mode, "");
        assert_eq!(cfg_pcm.filter_name, "gauss-long");

        let cfg_dsd_dop = TargetFormat::Dsd64Dop.to_dsp_config(true, "poly-ext2", -3.0, 5);
        assert!(cfg_dsd_dop.enabled);
        assert_eq!(cfg_dsd_dop.dsd_mode, "dsd64");
        assert!(TargetFormat::Dsd64Dop.is_dop());
        assert!(!TargetFormat::Dsd64Dop.is_native_dsd());

        let cfg_dsd64_native = TargetFormat::Dsd64Native.to_dsp_config(true, "poly-ext2", -3.0, 5);
        assert_eq!(cfg_dsd64_native.dsd_mode, "dsd64");
        assert!(TargetFormat::Dsd64Native.is_native_dsd());

        let cfg_dsd128 = TargetFormat::Dsd128Native.to_dsp_config(true, "poly-ext2", -3.0, 7);
        assert_eq!(cfg_dsd128.dsd_mode, "dsd128");
        assert_eq!(cfg_dsd128.dsd_order, 7);
        assert!(TargetFormat::Dsd128Native.is_native_dsd());

        let cfg_dsd256 = TargetFormat::Dsd256Native.to_dsp_config(true, "poly-ext2", -3.0, 7);
        assert_eq!(cfg_dsd256.dsd_mode, "dsd256");
        assert!(TargetFormat::Dsd256Native.is_native_dsd());
    }

    #[test]
    fn test_list_filters_excludes_sinc_m_and_sinc_l() {
        let filters = AudioEngine::list_filters();
        assert!(!filters.is_empty());
        assert!(filters.iter().all(|f| f.id != "sinc-m" && f.id != "sinc-l"));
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
}
