#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

mod airplay_mdns;
mod airplay_receiver;
mod audio_engine;
mod dlna_client;
mod dlna_receiver;
mod http_source;
mod settings;
mod stream_server;
mod tray;

use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use audio_engine::{
    AudioEngine, EngineSnapshot, OutputMode, OutputTarget, PlaybackStatus, RoutingConfig,
    TargetFormat,
};
use dlna_client::DlnaDevice;
use gpui::{
    App, Application, AssetSource, Bounds, Context, PathPromptOptions, SharedString, Window,
    WindowBounds, WindowOptions, div, prelude::*, px, rgb, size, svg,
};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use roo_dsp::{DitherType, FilterDescriptor};
use roo_output::{CaptureAudioDevice, ProbeResult, RenderAudioDevice};
use settings::{load_settings, save_settings, AppSettings};
use tray::{activate_existing_instance, try_acquire_single_instance, TrayController};

const PLAY_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#000000" d="M8.5 5.14v13.72a1 1 0 0 0 1.54.84l10.29-6.86a1 1 0 0 0 0-1.68L10.04 4.3A1 1 0 0 0 8.5 5.14z"/></svg>"##;
const PAUSE_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect x="6" y="4.5" width="4.2" height="15" rx="1.2" fill="#000000"/><rect x="13.8" y="4.5" width="4.2" height="15" rx="1.2" fill="#000000"/></svg>"##;
const STOP_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect x="5.5" y="5.5" width="13" height="13" rx="2" fill="#000000"/></svg>"##;
const PREV_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#000000" d="M6 5h2.2v14H6V5zm3.6 7 10 6.8V5.2L9.6 12z"/></svg>"##;
const NEXT_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#000000" d="M15.8 5H18v14h-2.2V5zm-1.4 7-10 6.8V5.2l10 6.8z"/></svg>"##;
const QUEUE_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect x="4" y="5.5" width="16" height="2.4" rx="1.2" fill="#000000"/><rect x="4" y="10.8" width="16" height="2.4" rx="1.2" fill="#000000"/><rect x="4" y="16.1" width="16" height="2.4" rx="1.2" fill="#000000"/></svg>"##;

fn is_supported_audio_file(path: &std::path::Path) -> bool {
    matches!(
        path.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some(
            "wav"
                | "flac"
                | "dsf"
                | "aiff"
                | "aif"
                | "aifc"
                | "mp3"
                | "m4a"
                | "aac"
                | "ogg"
                | "opus"
                | "alac"
        )
    )
}

fn scan_audio_folder_top_level(dir: &std::path::Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|res| res.ok())
        .filter(|entry| entry.file_type().map(|t| t.is_file()).unwrap_or(false))
        .map(|entry| entry.path())
        .filter(|path| is_supported_audio_file(path))
        .collect();
    files.sort_by(|a, b| {
        let a_name = a
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let b_name = b
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        a_name.cmp(&b_name).then_with(|| a.cmp(b))
    });
    files
}

struct EmbeddedAssets;

impl AssetSource for EmbeddedAssets {
    fn load(&self, path: &str) -> anyhow::Result<Option<Cow<'static, [u8]>>> {
        let bytes: Option<&'static [u8]> = match path {
            "icons/play.svg" => Some(PLAY_SVG),
            "icons/pause.svg" => Some(PAUSE_SVG),
            "icons/stop.svg" => Some(STOP_SVG),
            "icons/prev.svg" => Some(PREV_SVG),
            "icons/next.svg" => Some(NEXT_SVG),
            "icons/queue.svg" => Some(QUEUE_SVG),
            _ => None,
        };
        Ok(bytes.map(Cow::Borrowed))
    }

    fn list(&self, _path: &str) -> anyhow::Result<Vec<SharedString>> {
        Ok(vec![
            "icons/play.svg".into(),
            "icons/pause.svg".into(),
            "icons/stop.svg".into(),
            "icons/prev.svg".into(),
            "icons/next.svg".into(),
            "icons/queue.svg".into(),
        ])
    }
}

struct RooUpscalerApp {
    engine: Arc<AudioEngine>,
    tray: TrayController,
    snapshot: EngineSnapshot,
    close_to_tray: bool,

    filters: Vec<FilterDescriptor>,
    capture_devices: Vec<CaptureAudioDevice>,
    selected_capture_id: String,
    devices: Vec<RenderAudioDevice>,
    selected_device_id: String,
    probe: ProbeResult,

    dlna_devices: Vec<DlnaDevice>,
    selected_dlna_udn: String,
    dlna_scanning: bool,

    output_mode: OutputMode,
    dsp_enabled: bool,
    ai_restore_enabled: bool,
    target_format: TargetFormat,
    selected_filter_id: String,
    headroom_db: f64,
    dsd_order: u8,
    dsd_48k: bool,
    dither_type: DitherType,
    volume_pct: u8,
    window_width: f32,
    window_height: f32,

    loaded_file: Option<PathBuf>,
    play_queue: Vec<PathBuf>,
    queue_index: Option<usize>,
    show_queue_panel: bool,
    queue_auto_advance_armed: bool,
}

impl RooUpscalerApp {
    fn pick_default_capture_id(devs: &[CaptureAudioDevice]) -> String {
        devs.iter()
            .find(|d| {
                !d.is_loopback
                    && (d.name.to_ascii_lowercase().contains("cable")
                        || d.name.to_ascii_lowercase().contains("vb-audio"))
            })
            .or_else(|| devs.iter().find(|d| d.is_default && !d.is_loopback))
            .or_else(|| devs.iter().find(|d| !d.is_loopback))
            .or_else(|| devs.first())
            .map(|d| d.id.clone())
            .unwrap_or_default()
    }

    fn new(
        engine: Arc<AudioEngine>,
        tray: TrayController,
        initial: AppSettings,
        cx: &mut Context<Self>,
    ) -> Self {
        let filters = AudioEngine::list_filters();
        let selected_filter_id = if filters.iter().any(|f| f.id == initial.selected_filter_id) {
            initial.selected_filter_id.clone()
        } else {
            filters
                .iter()
                .find(|f| f.id == "precise-linear")
                .or_else(|| filters.first())
                .map(|f| f.id.clone())
                .unwrap_or_else(|| "precise-linear".to_string())
        };

        let capture_devices = AudioEngine::list_capture_devices();
        let selected_capture_id = if !initial.selected_capture_id.is_empty()
            && capture_devices
                .iter()
                .any(|d| d.id == initial.selected_capture_id)
        {
            initial.selected_capture_id.clone()
        } else {
            Self::pick_default_capture_id(&capture_devices)
        };

        let devices = AudioEngine::list_devices();
        let selected_device_id = if !initial.selected_device_id.is_empty()
            && devices.iter().any(|d| d.id == initial.selected_device_id)
        {
            initial.selected_device_id.clone()
        } else {
            devices
                .iter()
                .find(|d| d.is_default)
                .or_else(|| devices.first())
                .map(|d| d.id.clone())
                .unwrap_or_default()
        };

        let probe = Self::probe_selected(&selected_device_id);
        let snapshot = engine.snapshot();
        let close_to_tray = initial.close_to_tray;
        let headroom_db = if [0.0, -1.5, -3.0, -6.0]
            .iter()
            .any(|v| (v - initial.headroom_db).abs() < 0.05)
        {
            initial.headroom_db
        } else {
            -3.0
        };
        let dsd_order = match initial.dsd_order {
            7 | 50 | 55 | 70 | 75 => initial.dsd_order,
            _ => 5,
        };
        let volume_pct = initial.volume_pct.min(100);
        engine.set_volume_gain(volume_pct as f64 / 100.0);

        cx.spawn(async move |this, cx| {
            let mut poll_ms = 200u64;
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(poll_ms))
                    .await;
                let mut next_poll_ms = 750u64;
                let keep_going = this
                    .update(cx, |view, cx| {
                        if view.tray.drain_restore_requested() {
                            cx.activate(true);
                        }
                        let was_active = matches!(
                            view.snapshot.status,
                            PlaybackStatus::Playing | PlaybackStatus::Decoding
                        );
                        let next = view.engine.snapshot();
                        let active_now = matches!(
                            next.status,
                            PlaybackStatus::Playing | PlaybackStatus::Decoding
                        );
                        next_poll_ms = if active_now { 150 } else { 750 };
                        if next != view.snapshot {
                            let finished_naturally =
                                was_active && matches!(next.status, PlaybackStatus::Stopped);
                            view.snapshot = next;
                            if finished_naturally && view.queue_auto_advance_armed {
                                if let Some(idx) = view.queue_index {
                                    if idx + 1 < view.play_queue.len() {
                                        view.play_queue_index(idx + 1, cx);
                                    } else {
                                        view.queue_auto_advance_armed = false;
                                    }
                                } else {
                                    view.queue_auto_advance_armed = false;
                                }
                            }
                            cx.notify();
                        }
                    })
                    .is_ok();
                if !keep_going {
                    break;
                }
                poll_ms = next_poll_ms;
            }
        })
        .detach();

        let mut app = Self {
            engine,
            tray,
            snapshot,
            close_to_tray,
            filters,
            capture_devices,
            selected_capture_id,
            devices,
            selected_device_id,
            probe,
            dlna_devices: Vec::new(),
            selected_dlna_udn: initial.selected_dlna_udn,
            dlna_scanning: false,
            output_mode: initial.output_mode,
            dsp_enabled: initial.dsp_enabled,
            ai_restore_enabled: false,
            target_format: initial.target_format,
            selected_filter_id,
            headroom_db,
            dsd_order,
            dsd_48k: initial.dsd_48k,
            dither_type: initial.dither_type,
            volume_pct,
            window_width: initial.window_width.clamp(800.0, 3840.0),
            window_height: initial.window_height.clamp(560.0, 2160.0),
            loaded_file: None,
            play_queue: Vec::new(),
            queue_index: None,
            show_queue_panel: false,
            queue_auto_advance_armed: false,
        };
        app.sync_routing();
        app.scan_dlna(cx);
        app
    }

    fn persist_settings(&self) {
        let snap = self.engine.snapshot();
        save_settings(&AppSettings {
            output_mode: self.output_mode,
            selected_device_id: self.selected_device_id.clone(),
            selected_dlna_udn: self.selected_dlna_udn.clone(),
            selected_capture_id: self.selected_capture_id.clone(),
            dsp_enabled: self.dsp_enabled,
            ai_restore_enabled: false,
            target_format: self.target_format,
            selected_filter_id: self.selected_filter_id.clone(),
            headroom_db: self.headroom_db,
            dsd_order: self.dsd_order,
            dsd_48k: self.dsd_48k,
            dither_type: self.dither_type,
            volume_pct: self.volume_pct,
            airplay_rx_enabled: snap.airplay_rx_enabled,
            dlna_rx_enabled: snap.dlna_rx_enabled,
            close_to_tray: self.close_to_tray,
            window_width: self.window_width,
            window_height: self.window_height,
        });
    }

    fn probe_selected(device_id: &str) -> ProbeResult {
        if device_id.is_empty() {
            AudioEngine::probe_device(None)
        } else {
            AudioEngine::probe_device(Some(device_id))
        }
    }

    fn selected_dlna_device(&self) -> Option<&DlnaDevice> {
        self.dlna_devices
            .iter()
            .find(|d| d.udn == self.selected_dlna_udn)
            .or_else(|| self.dlna_devices.first())
    }

    fn build_output_target(&self) -> Option<OutputTarget> {
        match self.output_mode {
            OutputMode::WasapiExclusive => Some(OutputTarget::WasapiExclusive {
                device_id: self.selected_device_id.clone(),
            }),
            OutputMode::WasapiShared => Some(OutputTarget::WasapiShared {
                device_id: self.selected_device_id.clone(),
            }),
            OutputMode::DlnaRenderer => self.selected_dlna_device().cloned().map(OutputTarget::Dlna),
        }
    }

    fn build_routing(&self) -> Option<RoutingConfig> {
        let output_target = self.build_output_target()?;
        Some(RoutingConfig {
            target_format: self.target_format,
            dsp_enabled: self.dsp_enabled,
            ai_restore_enabled: self.ai_restore_enabled,
            filter_id: self.selected_filter_id.clone(),
            headroom_db: self.headroom_db,
            dsd_order: self.dsd_order,
            dsd_48k: self.dsd_48k,
            dither_type: self.dither_type,
            output_target,
        })
    }

    fn sync_routing(&self) {
        if let Some(routing) = self.build_routing() {
            self.engine.update_routing(routing);
        }
    }

    fn start_loaded_file(&mut self, cx: &mut Context<Self>) {
        let Some(routing) = self.build_routing() else {
            self.snapshot.status =
                PlaybackStatus::Error("尚未選擇區網 DLNA 音響，請先掃描並點選裝置".into());
            cx.notify();
            return;
        };

        if let Some(path) = self.loaded_file.clone() {
            self.engine.play_file(path, routing);
        } else {
            self.engine.play_or_replay_active(routing);
        }
        self.snapshot = self.engine.snapshot();
        cx.notify();
    }

    fn restart_if_active(&mut self, cx: &mut Context<Self>) {
        if let Some(routing) = self.build_routing() {
            self.engine.restart_if_active(routing);
            self.snapshot = self.engine.snapshot();
        } else {
            self.sync_routing();
        }
        self.persist_settings();
        cx.notify();
    }

    fn play_queue_index(&mut self, idx: usize, cx: &mut Context<Self>) {
        let Some(path) = self.play_queue.get(idx).cloned() else {
            return;
        };
        self.queue_index = Some(idx);
        self.loaded_file = Some(path);
        self.queue_auto_advance_armed = true;
        self.start_loaded_file(cx);
    }

    fn play_prev_in_queue(&mut self, cx: &mut Context<Self>) {
        if let Some(idx) = self.queue_index {
            if idx > 0 {
                self.play_queue_index(idx - 1, cx);
            }
        }
    }

    fn play_next_in_queue(&mut self, cx: &mut Context<Self>) {
        if let Some(idx) = self.queue_index {
            if idx + 1 < self.play_queue.len() {
                self.play_queue_index(idx + 1, cx);
            }
        }
    }

    fn open_audio_folder(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("選擇音檔資料夾".into()),
        });

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(dir) = paths.into_iter().next() {
                    let tracks = cx
                        .background_executor()
                        .spawn(async move { scan_audio_folder_top_level(&dir) })
                        .await;
                    let _ = this.update(cx, |view, cx| {
                        if tracks.is_empty() {
                            view.snapshot.status =
                                PlaybackStatus::Error("所選資料夾第一層找不到支援的音檔".into());
                            cx.notify();
                        } else {
                            view.play_queue = tracks;
                            view.queue_index = Some(0);
                            view.play_queue_index(0, cx);
                        }
                    });
                }
            }
        })
        .detach();
    }

    fn refresh_devices(&mut self, cx: &mut Context<Self>) {
        self.devices = AudioEngine::list_devices();
        if !self.devices.iter().any(|d| d.id == self.selected_device_id) {
            self.selected_device_id = self
                .devices
                .iter()
                .find(|d| d.is_default)
                .or_else(|| self.devices.first())
                .map(|d| d.id.clone())
                .unwrap_or_default();
        }
        self.probe = Self::probe_selected(&self.selected_device_id);
        cx.notify();
    }

    fn refresh_capture_devices(&mut self, cx: &mut Context<Self>) {
        self.capture_devices = AudioEngine::list_capture_devices();
        if !self
            .capture_devices
            .iter()
            .any(|d| d.id == self.selected_capture_id)
        {
            self.selected_capture_id = Self::pick_default_capture_id(&self.capture_devices);
        }
        cx.notify();
    }

    fn start_capture_device(&mut self, dev: &CaptureAudioDevice, cx: &mut Context<Self>) {
        let Some(routing) = self.build_routing() else {
            self.snapshot.status =
                PlaybackStatus::Error("尚未選擇區網 DLNA 音響，請先掃描並點選裝置".into());
            cx.notify();
            return;
        };
        self.selected_capture_id = dev.id.clone();
        self.queue_auto_advance_armed = false;
        self.persist_settings();
        self.engine.start_external_capture(
            dev.id.clone(),
            dev.name.clone(),
            dev.is_loopback,
            routing,
        );
        self.snapshot = self.engine.snapshot();
        cx.notify();
    }

    fn toggle_external_capture(&mut self, cx: &mut Context<Self>) {
        let is_active = matches!(
            self.snapshot.status,
            PlaybackStatus::Playing | PlaybackStatus::Decoding | PlaybackStatus::Paused
        ) && !self.snapshot.capture_device_id.is_empty();

        if is_active {
            self.engine.stop();
            self.snapshot = self.engine.snapshot();
            cx.notify();
            return;
        }

        if let Some(dev) = self
            .capture_devices
            .iter()
            .find(|d| d.id == self.selected_capture_id)
            .or_else(|| self.capture_devices.first())
            .cloned()
        {
            self.start_capture_device(&dev, cx);
        }
    }

    fn scan_dlna(&mut self, cx: &mut Context<Self>) {
        if self.dlna_scanning {
            return;
        }
        self.dlna_scanning = true;
        let engine = Arc::clone(&self.engine);
        cx.spawn(async move |this, cx| {
            let found = cx
                .background_executor()
                .spawn(async move { engine.discover_dlna_blocking() })
                .await;
            let _ = this.update(cx, |view, cx| {
                view.dlna_devices = found;
                if !view.dlna_devices.is_empty()
                    && !view
                        .dlna_devices
                        .iter()
                        .any(|d| d.udn == view.selected_dlna_udn)
                {
                    view.selected_dlna_udn = view
                        .dlna_devices
                        .first()
                        .map(|d| d.udn.clone())
                        .unwrap_or_default();
                }
                view.dlna_scanning = false;
                view.sync_routing();
                cx.notify();
            });
        })
        .detach();
    }

    fn dsd_modulator_label(order: u8) -> &'static str {
        match order {
            7 => "7階",
            50 => "ASDM5EC",
            55 => "ASDM5EC-super 512+fs",
            70 => "ASDM7EC",
            75 => "ASDM7EC-super 512+fs",
            _ => "5階",
        }
    }

    fn dither_short_label(d: DitherType) -> &'static str {
        match d {
            DitherType::Gauss => "Gauss",
            DitherType::Tpdf => "TPDF",
            DitherType::HpTpdf => "HP-TPDF",
            DitherType::NoiseShaped => "Noise-Shaped",
            DitherType::None => "關閉",
        }
    }

    fn format_rate_khz(rate: u32) -> String {
        if rate == 0 {
            "—".to_string()
        } else if rate >= 1_000_000 {
            format!("{:.3} MHz", rate as f64 / 1_000_000.0)
        } else {
            format!("{:.1} kHz", rate as f64 / 1000.0)
        }
    }

    fn render_pill_button(
        id: impl Into<gpui::ElementId>,
        label: impl Into<SharedString>,
        active: bool,
        disabled: bool,
    ) -> gpui::Stateful<gpui::Div> {
        let (bg, border, fg) = if disabled {
            (rgb(0xf8fafc), rgb(0xe2e8f0), rgb(0x94a3b8))
        } else if active {
            (rgb(0xe0f2fe), rgb(0x0284c7), rgb(0x0369a1))
        } else {
            (rgb(0xffffff), rgb(0xcbd5e1), rgb(0x334155))
        };

        div()
            .id(id)
            .px_3()
            .py_1()
            .rounded_md()
            .border_1()
            .border_color(border)
            .bg(bg)
            .whitespace_nowrap()
            .flex_shrink_0()
            .text_base()
            .font_weight(gpui::FontWeight::MEDIUM)
            .text_color(fg)
            .when(!disabled, |el| {
                el.cursor_pointer().hover(move |s| {
                    if active {
                        s.bg(rgb(0xbae6fd))
                    } else {
                        s.bg(rgb(0xf1f5f9))
                    }
                })
            })
            .child(label.into())
    }

    fn render_icon_button(
        id: impl Into<gpui::ElementId>,
        svg_path: &'static str,
        active: bool,
        disabled: bool,
    ) -> gpui::Stateful<gpui::Div> {
        let (bg, border, icon_color) = if disabled {
            (rgb(0xf8fafc), rgb(0xe2e8f0), rgb(0x94a3b8))
        } else if active {
            (rgb(0xe0f2fe), rgb(0x0284c7), rgb(0x0284c7))
        } else {
            (rgb(0xffffff), rgb(0xcbd5e1), rgb(0x0284c7))
        };

        div()
            .id(id)
            .w(px(36.0))
            .h(px(36.0))
            .flex_shrink_0()
            .flex()
            .items_center()
            .justify_center()
            .rounded_md()
            .border_1()
            .border_color(border)
            .bg(bg)
            .when(!disabled, |el| {
                el.cursor_pointer().hover(move |s| {
                    if active {
                        s.bg(rgb(0xbae6fd))
                    } else {
                        s.bg(rgb(0xf0f9ff)).border_color(rgb(0x0284c7))
                    }
                })
            })
            .child(svg().path(svg_path).size(px(18.0)).text_color(icon_color))
    }
}

impl Render for RooUpscalerApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let vp = window.viewport_size();
        let vw = f32::from(vp.width);
        let vh = f32::from(vp.height);
        if vw >= 600.0 && vh >= 400.0 {
            self.window_width = vw;
            self.window_height = vh;
        }
        let snap = &self.snapshot;
        let is_playing_or_paused = matches!(
            snap.status,
            PlaybackStatus::Playing | PlaybackStatus::Paused | PlaybackStatus::Decoding
        );

        let (status_bg, status_fg) = match &snap.status {
            PlaybackStatus::Playing => (rgb(0xdcfce7), rgb(0x15803d)),
            PlaybackStatus::Decoding => (rgb(0xfef3c7), rgb(0xb45309)),
            PlaybackStatus::Paused => (rgb(0xdbeafe), rgb(0x1d4ed8)),
            PlaybackStatus::Error(_) => (rgb(0xfee2e2), rgb(0xb91c1c)),
            _ => (rgb(0xf1f5f9), rgb(0x475569)),
        };

        let input_stage_text: SharedString = if snap.input_rate > 0 {
            if !snap.file_name.is_empty() && snap.file_name != "尚未載入音檔" {
                format!("{} @ {}", snap.file_name, Self::format_rate_khz(snap.input_rate))
            } else {
                format!("{} @ {}", snap.source_kind, Self::format_rate_khz(snap.input_rate))
            }
        } else if snap.has_source
            && !snap.file_name.is_empty()
            && snap.file_name != "尚未載入音檔"
        {
            format!("{}：{}", snap.source_kind, snap.file_name)
        } else if let Some(cap) = self
            .capture_devices
            .iter()
            .find(|d| d.id == self.selected_capture_id)
        {
            if cap.sample_rate > 0 {
                format!("{} ({})", cap.name, Self::format_rate_khz(cap.sample_rate))
            } else {
                cap.name.clone()
            }
        } else {
            match (snap.airplay_rx_enabled, snap.dlna_rx_enabled) {
                (true, true) => "AirPlay · DLNA 接收待命".to_string(),
                (true, false) => "AirPlay 接收待命".to_string(),
                (false, true) => "DLNA 接收待命".to_string(),
                (false, false) => "—".to_string(),
            }
        }
        .into();

        let dsp_stage_text: SharedString =
            if snap.file_name.to_ascii_lowercase().ends_with(".dsf") && snap.dsd_rate > 0 {
                "DSF 原生直通 (無 DSP)".to_string().into()
            } else if !self.dsp_enabled {
                "直出 Bypass (1x 原音)".to_string().into()
            } else if self.target_format == TargetFormat::Native {
                if self.ai_restore_enabled {
                    "AI壓縮修復 | 原音 (1x)".to_string().into()
                } else {
                    "直出 Bypass (1x 原音)".to_string().into()
                }
            } else {
                let ai_tag = if self.ai_restore_enabled { " | AI壓縮修復" } else { "" };
                if self.target_format.is_dsd() {
                    let allow_48k = self.output_mode != OutputMode::DlnaRenderer;
                    let is_48k_dsd = allow_48k
                        && ((snap.dsd_rate > 0 && snap.dsd_rate % 48_000 == 0)
                            || (self.dsd_48k && snap.input_rate > 0 && snap.input_rate % 48_000 == 0));
                    let dsd_label = if is_48k_dsd {
                        format!("{}×48", self.target_format.label())
                    } else {
                        self.target_format.label().to_string()
                    };
                    format!(
                        "{} | {} ({}) | {:.1} dB{}",
                        dsd_label,
                        self.selected_filter_id,
                        Self::dsd_modulator_label(self.dsd_order),
                        self.headroom_db,
                        ai_tag
                    )
                    .into()
                } else {
                    format!(
                        "{} | {} | {:.1} dB{}",
                        self.target_format.label(),
                        self.selected_filter_id,
                        self.headroom_db,
                        ai_tag
                    )
                    .into()
                }
            };

        let selected_dlna = self.selected_dlna_device().cloned();
        let out_stage_text: SharedString = match self.output_mode {
            OutputMode::DlnaRenderer => {
                let target_name = selected_dlna
                    .as_ref()
                    .map(|d| d.name.as_str())
                    .unwrap_or("未選擇裝置");
                if snap.dsd_rate > 0 && self.target_format.is_native_dsd() {
                    format!(
                        "DLNA ({}) @ {} (Native DSF)",
                        target_name,
                        Self::format_rate_khz(snap.stream_rate)
                    )
                    .into()
                } else if snap.dsd_rate > 0 {
                    format!(
                        "DLNA ({}) @ {} (DoP WAV)",
                        target_name,
                        Self::format_rate_khz(snap.stream_rate)
                    )
                    .into()
                } else if snap.stream_rate > 0 {
                    format!(
                        "DLNA ({}) @ {} (WAV)",
                        target_name,
                        Self::format_rate_khz(snap.stream_rate)
                    )
                    .into()
                } else {
                    format!("DLNA 音響：{}", target_name).into()
                }
            }
            OutputMode::WasapiExclusive | OutputMode::WasapiShared => {
                let selected_wasapi_name = self
                    .devices
                    .iter()
                    .find(|d| d.id == self.selected_device_id)
                    .map(|d| d.name.as_str());
                if snap.dsd_rate > 0 {
                    if let Some(name) = selected_wasapi_name {
                        format!(
                            "{} ({}) @ DSD ({} DoP)",
                            self.output_mode.label(),
                            name,
                            Self::format_rate_khz(snap.stream_rate)
                        )
                    } else {
                        format!(
                            "{} @ DSD ({} DoP)",
                            self.output_mode.label(),
                            Self::format_rate_khz(snap.stream_rate)
                        )
                    }
                    .into()
                } else if snap.stream_rate > 0 {
                    if let Some(name) = selected_wasapi_name {
                        format!(
                            "{} ({}) @ {}",
                            self.output_mode.label(),
                            name,
                            Self::format_rate_khz(snap.stream_rate)
                        )
                    } else {
                        format!(
                            "{} @ {}",
                            self.output_mode.label(),
                            Self::format_rate_khz(snap.stream_rate)
                        )
                    }
                    .into()
                } else if let Some(name) = selected_wasapi_name {
                    format!("{}：{}", self.output_mode.label(), name).into()
                } else {
                    self.output_mode.label().into()
                }
            }
        };

        let supported_rates_text: SharedString = if self.probe.ok && !self.probe.supported.is_empty() {
            self.probe
                .supported
                .iter()
                .map(|s| format!("{:.1}k/{}b", s.rate as f64 / 1000.0, s.bits))
                .collect::<Vec<_>>()
                .join(" · ")
                .into()
        } else if let Some(msg) = &self.probe.msg {
            msg.clone().into()
        } else {
            "未偵測到獨占支援取樣率".into()
        };

        let shared_dop_warning = self.output_mode == OutputMode::WasapiShared
            && self.dsp_enabled
            && self.target_format.is_dop();
        let dlna_dop_warning = self.output_mode == OutputMode::DlnaRenderer
            && self.dsp_enabled
            && self.target_format.is_dop();
        let native_dsd_local_notice = self.output_mode != OutputMode::DlnaRenderer
            && self.dsp_enabled
            && self.target_format.is_native_dsd();
        let dlna_dsd_undeclared_notice = self.output_mode == OutputMode::DlnaRenderer
            && self.dsp_enabled
            && self.target_format.is_native_dsd()
            && selected_dlna.as_ref().is_some_and(|d| !d.supports_dsd);

        let mins = (snap.position_sec / 60.0).floor() as u32;
        let secs = snap.position_sec % 60.0;
        let pos_text: SharedString = format!(
            "{:02}:{:04.1}  |  緩衝 {} ms  |  Underruns: {}",
            mins, secs, snap.buffered_ms, snap.underruns
        )
        .into();

        let stream_port = self.engine.stream_port();

        div()
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(0xf8fafc))
            .text_color(rgb(0x0f172a))
            .p_5()
            .gap_4()
            // Top Header (Title / Status / Receiver Controls)
            .child(
                div()
                    .w_full()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_4()
                    .py_3()
                    .rounded_lg()
                    .bg(rgb(0xffffff))
                    .border_1()
                    .border_color(rgb(0xe2e8f0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_3()
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .text_2xl()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(0x0f172a))
                                    .child("rooUpscaler"),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .text_base()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x0284c7))
                                    .child(format_display_version(env!("CARGO_PKG_VERSION"))),
                            )
                            .child(
                                div()
                                    .px_2()
                                    .py_0p5()
                                    .rounded_sm()
                                    .bg(status_bg)
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_base()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(status_fg)
                                    .child(snap.status.label()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .flex_shrink_0()
                            .child(
                                Self::render_pill_button(
                                    "btn-airplay-rx",
                                    "AirPlay 接收",
                                    snap.airplay_rx_enabled,
                                    false,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let next = !this.snapshot.airplay_rx_enabled;
                                    this.engine.set_airplay_receiver_enabled(next);
                                    this.snapshot = this.engine.snapshot();
                                    this.persist_settings();
                                    cx.notify();
                                })),
                            )
                            .child(
                                Self::render_pill_button(
                                    "btn-dlna-rx",
                                    "DLNA 接收",
                                    snap.dlna_rx_enabled,
                                    false,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let next = !this.snapshot.dlna_rx_enabled;
                                    this.engine.set_dlna_receiver_enabled(next);
                                    this.snapshot = this.engine.snapshot();
                                    this.persist_settings();
                                    cx.notify();
                                })),
                            )
                            .child(
                                Self::render_pill_button(
                                    "btn-close-to-tray",
                                    "關閉至工作列",
                                    self.close_to_tray,
                                    false,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let next = !this.close_to_tray;
                                    this.close_to_tray = next;
                                    this.tray.set_close_to_tray(next);
                                    this.persist_settings();
                                    cx.notify();
                                })),
                            ),
                    ),
            )
            // Signal Path Banner
            .child(
                div()
                    .w_full()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_4()
                    .py_3()
                    .rounded_lg()
                    .bg(rgb(0xffffff))
                    .border_1()
                    .border_color(rgb(0xe2e8f0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x0284c7))
                                    .child("1. 輸入來源"),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x0f172a))
                                    .child(input_stage_text),
                            ),
                    )
                    .child(div().flex_shrink_0().text_xl().text_color(rgb(0x0284c7)).child("➔"))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x0284c7))
                                    .child("2. DSP 升頻與調變"),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x0f172a))
                                    .child(dsp_stage_text),
                            ),
                    )
                    .child(div().flex_shrink_0().text_xl().text_color(rgb(0x0284c7)).child("➔"))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x0284c7))
                                    .child("3. 輸出目標"),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x0f172a))
                                    .child(out_stage_text),
                            ),
                    ),
            )
            .when(shared_dop_warning, |el| {
                el.child(
                    div()
                        .px_4()
                        .py_2()
                        .rounded_md()
                        .bg(rgb(0xfffbeb))
                        .border_1()
                        .border_color(rgb(0xf59e0b))
                        .text_base()
                        .text_color(rgb(0x92400e))
                        .child("提示：WASAPI 共用模式經由 Windows 混音器，無法傳送 DoP DSD。請切換為「WASAPI 獨占」、「DLNA 音響」，或改選 PCM 升頻目標。"),
                )
            })
            .when(dlna_dop_warning, |el| {
                el.child(
                    div()
                        .px_4()
                        .py_2()
                        .rounded_md()
                        .bg(rgb(0xfffbeb))
                        .border_1()
                        .border_color(rgb(0xf59e0b))
                        .text_base()
                        .text_color(rgb(0x92400e))
                        .child("提示：DLNA 音響不支援透過 audio/wav 傳送 DoP DSD（直接播放會成為沙沙雜音）；請改選 Native DSD (DSF) 或 PCM 升頻。"),
                )
            })
            .when(native_dsd_local_notice, |el| {
                el.child(
                    div()
                        .px_4()
                        .py_2()
                        .rounded_md()
                        .bg(rgb(0xfffbeb))
                        .border_1()
                        .border_color(rgb(0xf59e0b))
                        .text_base()
                        .text_color(rgb(0x92400e))
                        .child("提示：Native DSD (DSF 位元流) 僅支援輸出至「DLNA 音響」；若要使用本機 Windows WASAPI 輸出，請選擇 DSD64 (DoP) 或 PCM 升頻。"),
                )
            })
            .when(dlna_dsd_undeclared_notice, |el| {
                el.child(
                    div()
                        .px_4()
                        .py_2()
                        .rounded_md()
                        .bg(rgb(0xfffbeb))
                        .border_1()
                        .border_color(rgb(0xf59e0b))
                        .text_base()
                        .text_color(rgb(0x92400e))
                        .child("注意：所選 DLNA 音響未於 UPnP 宣告 audio/x-dsf 支援，播放時仍會嘗試推送；若音響無聲或出現雜音請改選 PCM 升頻。"),
                )
            })
            // Main 3-column workspace
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_1()
                    .min_h_0()
                    .gap_3()
                    // Left Column: Input Sources (External Audio Capture / Virtual Cable)
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .w(px(360.0))
                            .h_full()
                            .min_h_0()
                            .gap_3()
                            .p_4()
                            .rounded_lg()
                            .bg(rgb(0xffffff))
                            .border_1()
                            .border_color(rgb(0xe2e8f0))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .justify_between()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .text_lg()
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(rgb(0x0284c7))
                                            .child("輸入來源"),
                                    )
                                    .child(
                                        Self::render_pill_button(
                                            "btn-toggle-ext-capture",
                                            "外部音訊擷取",
                                            is_playing_or_paused
                                                && !snap.capture_device_id.is_empty(),
                                            self.capture_devices.is_empty(),
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_external_capture(cx);
                                        })),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .justify_between()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_base()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0x334155))
                                            .child(format!(
                                                "外部擷取裝置 ({})",
                                                self.capture_devices.len()
                                            )),
                                    )
                                    .child(
                                        Self::render_pill_button(
                                            "btn-refresh-capture",
                                            "重新掃描",
                                            false,
                                            false,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.refresh_capture_devices(cx);
                                        })),
                                    ),
                            )
                            .child(
                                div()
                                    .id("capture-device-list")
                                    .flex()
                                    .flex_col()
                                    .flex_1()
                                    .min_h_0()
                                    .overflow_y_scroll()
                                    .gap_2()
                                    .when(self.capture_devices.is_empty(), |el| {
                                        el.child(
                                            div()
                                                .p_3()
                                                .rounded_md()
                                                .bg(rgb(0xf8fafc))
                                                .border_1()
                                                .border_color(rgb(0xe2e8f0))
                                                .text_base()
                                                .text_color(rgb(0x64748b))
                                                .child("未偵測到輸入擷取裝置"),
                                        )
                                    })
                                    .children(self.capture_devices.iter().enumerate().map(
                                        |(idx, dev)| {
                                            let is_active_cap = is_playing_or_paused
                                                && snap.capture_device_id == dev.id;
                                            let is_sel = dev.id == self.selected_capture_id;
                                            let dev_clone = dev.clone();
                                            let is_vb = dev
                                                .name
                                                .to_ascii_lowercase()
                                                .contains("cable")
                                                || dev
                                                    .name
                                                    .to_ascii_lowercase()
                                                    .contains("vb-audio");
                                            let title_str = if dev.is_default && !dev.is_loopback {
                                                format!("★ {}", dev.name)
                                            } else if is_vb {
                                                format!("★ {}", dev.name)
                                            } else {
                                                dev.name.clone()
                                            };

                                            div()
                                                .id(SharedString::from(format!("cap-{}", idx)))
                                                .p_2()
                                                .rounded_md()
                                                .border_1()
                                                .border_color(if is_active_cap || is_sel {
                                                    rgb(0x0284c7)
                                                } else {
                                                    rgb(0xe2e8f0)
                                                })
                                                .bg(if is_active_cap || is_sel {
                                                    rgb(0xf0f9ff)
                                                } else {
                                                    rgb(0xf8fafc)
                                                })
                                                .cursor_pointer()
                                                .hover(|s| s.bg(rgb(0xe0f2fe)))
                                                .child(
                                                    div()
                                                        .flex()
                                                        .flex_row()
                                                        .items_center()
                                                        .justify_between()
                                                        .gap_2()
                                                        .child(
                                                            div()
                                                                .text_base()
                                                                .font_weight(
                                                                    gpui::FontWeight::SEMIBOLD,
                                                                )
                                                                .text_color(rgb(0x0f172a))
                                                                .child(title_str),
                                                        )
                                                        .when(
                                                            is_active_cap || dev.is_loopback,
                                                            |el| {
                                                                el.child(
                                                                    div()
                                                                        .px_1p5()
                                                                        .py_0p5()
                                                                        .rounded_sm()
                                                                        .bg(if is_active_cap {
                                                                            rgb(0xdcfce7)
                                                                        } else {
                                                                            rgb(0xf1f5f9)
                                                                        })
                                                                        .text_base()
                                                                        .text_color(if is_active_cap {
                                                                            rgb(0x15803d)
                                                                        } else {
                                                                            rgb(0x475569)
                                                                        })
                                                                        .child(if is_active_cap {
                                                                            "擷取中"
                                                                        } else {
                                                                            "Loopback"
                                                                        }),
                                                                )
                                                            },
                                                        ),
                                                )
                                                .child(
                                                    div()
                                                        .text_base()
                                                        .text_color(rgb(0x64748b))
                                                        .child(format!(
                                                            "{} Hz / {}ch / {}-bit",
                                                            dev.sample_rate, dev.channels, dev.bits
                                                        )),
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.start_capture_device(&dev_clone, cx);
                                                }))
                                        },
                                    )),
                            ),
                    )
                    // Middle Column: DSP Upsampling, Modulator, Filter Buttons
                    .child(
                        div()
                            .id("dsp-panel")
                            .flex()
                            .flex_col()
                            .flex_1()
                            .h_full()
                            .min_w_0()
                            .min_h_0()
                            .overflow_y_scroll()
                            .gap_3()
                            .p_4()
                            .rounded_lg()
                            .bg(rgb(0xffffff))
                            .border_1()
                            .border_color(rgb(0xe2e8f0))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .justify_between()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_lg()
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(rgb(0x0284c7))
                                            .child("DSP 升頻與調變"),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap_2()
                                            .child(
                                                Self::render_pill_button(
                                                    "btn-ai-restore-toggle",
                                                    "AI壓縮修復",
                                                    self.dsp_enabled && self.ai_restore_enabled,
                                                    false,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.ai_restore_enabled = !this.ai_restore_enabled;
                                                    if this.ai_restore_enabled {
                                                        this.dsp_enabled = true;
                                                    }
                                                    this.restart_if_active(cx);
                                                })),
                                            )
                                            .child(
                                                Self::render_pill_button(
                                                    "btn-dsp-toggle",
                                                    if self.dsp_enabled { "DSP: 啟用中" } else { "DSP: Bypass" },
                                                    self.dsp_enabled,
                                                    false,
                                                )
                                                .w(px(124.0))
                                                .text_center()
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.dsp_enabled = !this.dsp_enabled;
                                                    this.restart_if_active(cx);
                                                })),
                                            )
                                            .child({
                                                let dsd_48k_allowed = self.dsp_enabled
                                                    && self.target_format.is_dsd()
                                                    && self.output_mode != OutputMode::DlnaRenderer;
                                                Self::render_pill_button(
                                                    "btn-dsd-48k-toggle",
                                                    "48K DSD",
                                                    self.dsd_48k && dsd_48k_allowed,
                                                    !dsd_48k_allowed,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    if !this.dsp_enabled
                                                        || !this.target_format.is_dsd()
                                                        || this.output_mode == OutputMode::DlnaRenderer
                                                    {
                                                        return;
                                                    }
                                                    this.dsd_48k = !this.dsd_48k;
                                                    this.restart_if_active(cx);
                                                }))
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap_2()
                                    .child(div().text_base().text_color(rgb(0x475569)).child("目標取樣率 / 調變格式"))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .flex_wrap()
                                            .gap_2()
                                            .children(TargetFormat::ALL.into_iter().enumerate().map(|(i, fmt)| {
                                                Self::render_pill_button(
                                                    SharedString::from(format!("fmt-{}", i)),
                                                    fmt.label(),
                                                    self.target_format == fmt,
                                                    !self.dsp_enabled && fmt != TargetFormat::Native,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.target_format = fmt;
                                                    if fmt != TargetFormat::Native {
                                                        this.dsp_enabled = true;
                                                    }
                                                    this.restart_if_active(cx);
                                                }))
                                            })),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .flex_wrap()
                                    .gap_4()
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap_2()
                                            .child(div().text_base().text_color(rgb(0x475569)).child("Headroom:"))
                                            .children([0.0f64, -1.5, -3.0, -6.0].into_iter().enumerate().map(|(i, db)| {
                                                Self::render_pill_button(
                                                    SharedString::from(format!("hr-{}", i)),
                                                    format!("{:.1} dB", db),
                                                    (self.headroom_db - db).abs() < 0.05,
                                                    false,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.headroom_db = db;
                                                    this.restart_if_active(cx);
                                                }))
                                            })),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .flex_wrap()
                                            .items_center()
                                            .gap_2()
                                            .child(div().text_base().text_color(rgb(0x475569)).child("DSD 調變器:"))
                                            .children([
                                                (5u8, "5階"),
                                                (7u8, "7階"),
                                                (50u8, "ASDM5EC"),
                                                (55u8, "ASDM5EC-super 512+fs"),
                                                (70u8, "ASDM7EC"),
                                                (75u8, "ASDM7EC-super 512+fs"),
                                            ].into_iter().map(|(ord, lbl)| {
                                                Self::render_pill_button(
                                                    SharedString::from(format!("ord-{}", ord)),
                                                    lbl,
                                                    self.dsd_order == ord,
                                                    false,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.dsd_order = ord;
                                                    this.restart_if_active(cx);
                                                }))
                                            })),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .flex_wrap()
                                            .items_center()
                                            .gap_2()
                                            .child(div().text_base().text_color(rgb(0x475569)).child("量化抖動:"))
                                            .children([
                                                DitherType::Gauss,
                                                DitherType::Tpdf,
                                                DitherType::HpTpdf,
                                                DitherType::NoiseShaped,
                                                DitherType::None,
                                            ].into_iter().enumerate().map(|(i, dt)| {
                                                Self::render_pill_button(
                                                    SharedString::from(format!("dith-{}", i)),
                                                    Self::dither_short_label(dt),
                                                    self.dither_type == dt,
                                                    !self.dsp_enabled,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.dither_type = dt;
                                                    this.restart_if_active(cx);
                                                }))
                                            })),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap_2()
                                    .child(
                                        div()
                                            .text_base()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0x334155))
                                            .child(format!("升頻濾波器 ({})", self.filters.len())),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .flex_wrap()
                                            .gap_2()
                                            .children(self.filters.iter().enumerate().map(|(idx, f)| {
                                                let is_sel = f.id == self.selected_filter_id;
                                                let fid = f.id.clone();
                                                Self::render_pill_button(
                                                    SharedString::from(format!("flt-{}", idx)),
                                                    f.label.clone(),
                                                    is_sel,
                                                    !self.dsp_enabled,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.selected_filter_id = fid.clone();
                                                    this.restart_if_active(cx);
                                                }))
                                            })),
                                    ),
                            ),
                    )
                    // Right Column: Output Mode & Devices (WASAPI / DLNA)
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .w(px(410.0))
                            .h_full()
                            .min_h_0()
                            .gap_3()
                            .p_4()
                            .rounded_lg()
                            .bg(rgb(0xffffff))
                            .border_1()
                            .border_color(rgb(0xe2e8f0))
                            .child(
                                div()
                                    .text_lg()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(0x0284c7))
                                    .child("音訊輸出"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .flex_wrap()
                                    .gap_2()
                                    .child(
                                        Self::render_pill_button(
                                            "mode-exclusive",
                                            "WASAPI 獨占",
                                            self.output_mode == OutputMode::WasapiExclusive,
                                            false,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.output_mode = OutputMode::WasapiExclusive;
                                            this.restart_if_active(cx);
                                        })),
                                    )
                                    .child(
                                        Self::render_pill_button(
                                            "mode-shared",
                                            "WASAPI 共用",
                                            self.output_mode == OutputMode::WasapiShared,
                                            false,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.output_mode = OutputMode::WasapiShared;
                                            this.restart_if_active(cx);
                                        })),
                                    )
                                    .child(
                                        Self::render_pill_button(
                                            "mode-dlna",
                                            "DLNA 音響",
                                            self.output_mode == OutputMode::DlnaRenderer,
                                            false,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.output_mode = OutputMode::DlnaRenderer;
                                            if this.dlna_devices.is_empty() && !this.dlna_scanning {
                                                this.scan_dlna(cx);
                                            }
                                            this.restart_if_active(cx);
                                        })),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .flex_wrap()
                                    .justify_between()
                                    .items_center()
                                    .gap_2()
                                    .child(div().text_base().text_color(rgb(0x475569)).child("輸出音量"))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .gap_1()
                                            .children([100u8, 80, 50, 25].into_iter().map(|pct| {
                                                Self::render_pill_button(
                                                    SharedString::from(format!("vol-{}", pct)),
                                                    format!("{}%", pct),
                                                    self.volume_pct == pct,
                                                    false,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.volume_pct = pct;
                                                    this.engine.set_volume_gain(pct as f64 / 100.0);
                                                    this.persist_settings();
                                                    cx.notify();
                                                }))
                                            })),
                                    ),
                            )
                            // WASAPI devices pane
                            .when(self.output_mode != OutputMode::DlnaRenderer, |col| {
                                col.child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .justify_between()
                                        .items_center()
                                        .pt_1()
                                        .child(
                                            div()
                                                .text_base()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x334155))
                                                .child(format!("本機 WASAPI 裝置 ({})", self.devices.len())),
                                        )
                                        .child(
                                            Self::render_pill_button("btn-refresh-dev", "重新掃描", false, false)
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.refresh_devices(cx);
                                                })),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("device-list")
                                        .flex()
                                        .flex_col()
                                        .flex_1()
                                        .min_h_0()
                                        .overflow_y_scroll()
                                        .gap_2()
                                        .children(self.devices.iter().enumerate().map(|(idx, dev)| {
                                            let is_sel = dev.id == self.selected_device_id;
                                            let dev_id = dev.id.clone();
                                            div()
                                                .id(SharedString::from(format!("dev-{}", idx)))
                                                .p_2()
                                                .rounded_md()
                                                .border_1()
                                                .border_color(if is_sel {
                                                    rgb(0x0284c7)
                                                } else {
                                                    rgb(0xe2e8f0)
                                                })
                                                .bg(if is_sel { rgb(0xf0f9ff) } else { rgb(0xf8fafc) })
                                                .cursor_pointer()
                                                .hover(|s| s.bg(rgb(0xe0f2fe)))
                                                .child(
                                                    div()
                                                        .text_base()
                                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                                        .text_color(rgb(0x0f172a))
                                                        .child(if dev.is_default {
                                                            format!("★ {} (系統預設)", dev.name)
                                                        } else {
                                                            dev.name.clone()
                                                        }),
                                                )
                                                .child(
                                                    div()
                                                        .text_base()
                                                        .text_color(rgb(0x64748b))
                                                        .child(format!(
                                                            "Mix: {} Hz / {}ch / {}-bit",
                                                            dev.mix_rate, dev.mix_channels, dev.mix_bits
                                                        )),
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.selected_device_id = dev_id.clone();
                                                    this.probe = Self::probe_selected(&this.selected_device_id);
                                                    this.restart_if_active(cx);
                                                }))
                                        })),
                                )
                                .child(
                                    div()
                                        .p_2()
                                        .rounded_md()
                                        .bg(rgb(0xf8fafc))
                                        .border_1()
                                        .border_color(rgb(0xe2e8f0))
                                        .child(
                                            div()
                                                .text_base()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x0284c7))
                                                .child("獨占支援格式"),
                                        )
                                        .child(
                                            div()
                                                .text_base()
                                                .text_color(rgb(0x475569))
                                                .child(supported_rates_text),
                                        ),
                                )
                            })
                            // DLNA renderers pane
                            .when(self.output_mode == OutputMode::DlnaRenderer, |col| {
                                col.child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .justify_between()
                                        .items_center()
                                        .pt_1()
                                        .child(
                                            div()
                                                .text_base()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x334155))
                                                .child(format!("區網 DLNA 音響 ({})", self.dlna_devices.len())),
                                        )
                                        .child(
                                            Self::render_pill_button(
                                                "btn-scan-dlna",
                                                if self.dlna_scanning { "掃描中..." } else { "掃描 DLNA 音響" },
                                                self.dlna_scanning,
                                                self.dlna_scanning,
                                            )
                                            .w(px(156.0))
                                            .text_center()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.scan_dlna(cx);
                                            })),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("dlna-list")
                                        .flex()
                                        .flex_col()
                                        .flex_1()
                                        .min_h_0()
                                        .overflow_y_scroll()
                                        .gap_2()
                                        .when(self.dlna_devices.is_empty(), |el| {
                                            el.child(
                                                div()
                                                    .p_3()
                                                    .rounded_md()
                                                    .bg(rgb(0xf8fafc))
                                                    .border_1()
                                                    .border_color(rgb(0xe2e8f0))
                                                    .text_base()
                                                    .text_color(rgb(0x64748b))
                                                    .child(if self.dlna_scanning {
                                                        "掃描中..."
                                                    } else {
                                                        "未偵測到 DLNA 音響"
                                                    }),
                                            )
                                        })
                                        .children(self.dlna_devices.iter().enumerate().map(|(idx, dev)| {
                                            let is_sel = selected_dlna
                                                .as_ref()
                                                .is_some_and(|s| s.udn == dev.udn);
                                            let udn = dev.udn.clone();
                                            let subtitle = if dev.model.is_empty() {
                                                dev.ip.clone()
                                            } else {
                                                format!("{} · {}", dev.model, dev.ip)
                                            };
                                            div()
                                                .id(SharedString::from(format!("dlna-{}", idx)))
                                                .p_2()
                                                .rounded_md()
                                                .border_1()
                                                .border_color(if is_sel {
                                                    rgb(0x0284c7)
                                                } else {
                                                    rgb(0xe2e8f0)
                                                })
                                                .bg(if is_sel { rgb(0xf0f9ff) } else { rgb(0xf8fafc) })
                                                .cursor_pointer()
                                                .hover(|s| s.bg(rgb(0xe0f2fe)))
                                                .child(
                                                    div()
                                                        .flex()
                                                        .flex_row()
                                                        .items_center()
                                                        .justify_between()
                                                        .gap_2()
                                                        .child(
                                                            div()
                                                                .text_base()
                                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                                .text_color(rgb(0x0f172a))
                                                                .child(dev.name.clone()),
                                                        )
                                                        .child(
                                                            div()
                                                                .px_1p5()
                                                                .py_0p5()
                                                                .rounded_sm()
                                                                .bg(if dev.supports_dsd {
                                                                    rgb(0xdcfce7)
                                                                } else {
                                                                    rgb(0xf1f5f9)
                                                                })
                                                                .text_base()
                                                                .text_color(if dev.supports_dsd {
                                                                    rgb(0x15803d)
                                                                } else {
                                                                    rgb(0x475569)
                                                                })
                                                                .child(if dev.supports_dsd {
                                                                    "DSD/PCM"
                                                                } else {
                                                                    "PCM"
                                                                }),
                                                        ),
                                                )
                                                .child(
                                                    div()
                                                        .text_base()
                                                        .text_color(rgb(0x64748b))
                                                        .child(subtitle),
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.selected_dlna_udn = udn.clone();
                                                    this.restart_if_active(cx);
                                                }))
                                        })),
                                )
                                .child(
                                    div()
                                        .p_2()
                                        .rounded_md()
                                        .bg(rgb(0xf8fafc))
                                        .border_1()
                                        .border_color(rgb(0xe2e8f0))
                                        .child(
                                            div()
                                                .text_base()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x0284c7))
                                                .child(format!("HTTP 串流伺服器 (Port {})", stream_port)),
                                        )
                                        .child(
                                            div()
                                                .text_base()
                                                .text_color(rgb(0x475569))
                                                .child(if snap.stream_url.is_empty() {
                                                    "待命".to_string()
                                                } else {
                                                    snap.stream_url.clone()
                                                }),
                                        ),
                                )
                            }),
                    ),
            )
            // Bottom Playback Bar
            .child(
                div()
                    .w_full()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_4()
                    .py_3()
                    .rounded_lg()
                    .bg(rgb(0xffffff))
                    .border_1()
                    .border_color(rgb(0xe2e8f0))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_base()
                                    .text_color(rgb(0x64748b))
                                    .child(format!("來源：{}    |    {}", snap.file_name, pos_text)),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_end()
                            .gap_2()
                            .flex_shrink_0()
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_1p5()
                                    .flex_shrink_0()
                                    .child(
                                        Self::render_icon_button(
                                            "btn-prev",
                                            "icons/prev.svg",
                                            false,
                                            self.queue_index.is_none_or(|i| i == 0),
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.play_prev_in_queue(cx);
                                        })),
                                    )
                                    .child(
                                        Self::render_icon_button(
                                            "btn-play",
                                            "icons/play.svg",
                                            matches!(snap.status, PlaybackStatus::Playing),
                                            !snap.has_source
                                                && self.loaded_file.is_none()
                                                && self.play_queue.is_empty(),
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if this.loaded_file.is_none() && !this.play_queue.is_empty() {
                                                this.play_queue_index(0, cx);
                                            } else {
                                                if this.queue_index.is_some() && this.loaded_file.is_some()
                                                {
                                                    this.queue_auto_advance_armed = true;
                                                }
                                                if let Some(routing) = this.build_routing() {
                                                    this.engine.play_or_replay_active(routing);
                                                    this.snapshot = this.engine.snapshot();
                                                    cx.notify();
                                                } else {
                                                    this.start_loaded_file(cx);
                                                }
                                            }
                                        })),
                                    )
                                    .child(
                                        Self::render_icon_button(
                                            "btn-pause",
                                            "icons/pause.svg",
                                            matches!(snap.status, PlaybackStatus::Paused),
                                            !is_playing_or_paused,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.engine.toggle_pause();
                                            this.snapshot = this.engine.snapshot();
                                            cx.notify();
                                        })),
                                    )
                                    .child(
                                        Self::render_icon_button(
                                            "btn-stop",
                                            "icons/stop.svg",
                                            false,
                                            !is_playing_or_paused,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.queue_auto_advance_armed = false;
                                            this.engine.stop();
                                            this.snapshot = this.engine.snapshot();
                                            cx.notify();
                                        })),
                                    )
                                    .child(
                                        Self::render_icon_button(
                                            "btn-next",
                                            "icons/next.svg",
                                            false,
                                            self.queue_index
                                                .is_none_or(|i| i + 1 >= self.play_queue.len()),
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.play_next_in_queue(cx);
                                        })),
                                    ),
                            )
                            .child(
                                div()
                                    .id("btn-open-file")
                                    .px_3()
                                    .py_2()
                                    .rounded_md()
                                    .bg(rgb(0x0284c7))
                                    .hover(|s| s.bg(rgb(0x0369a1)))
                                    .cursor_pointer()
                                    .whitespace_nowrap()
                                    .flex_shrink_0()
                                    .text_base()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .child("開啟音檔資料夾")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.open_audio_folder(cx);
                                    })),
                            )
                            .child(
                                Self::render_icon_button(
                                    "btn-queue",
                                    "icons/queue.svg",
                                    self.show_queue_panel,
                                    false,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_queue_panel = !this.show_queue_panel;
                                    cx.notify();
                                })),
                            ),
                    ),
            )
            .when(self.show_queue_panel, |el| {
                el.child(
                    div()
                        .absolute()
                        .bottom(px(88.0))
                        .right(px(20.0))
                        .w(px(410.0))
                        .p_4()
                        .rounded_lg()
                        .bg(rgb(0xffffff))
                        .border_1()
                        .border_color(rgb(0xcbd5e1))
                        .shadow_lg()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_base()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(0x0284c7))
                                        .child(format!("播放佇列 ({})", self.play_queue.len())),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .items_center()
                                        .gap_1p5()
                                        .child(
                                            Self::render_pill_button(
                                                "btn-queue-clear",
                                                "清空",
                                                false,
                                                self.play_queue.is_empty(),
                                            )
                                            .when(!self.play_queue.is_empty(), |btn| {
                                                btn.on_click(cx.listener(|this, _, _, cx| {
                                                    this.play_queue.clear();
                                                    this.queue_index = None;
                                                    this.queue_auto_advance_armed = false;
                                                    cx.notify();
                                                }))
                                            }),
                                        )
                                        .child(
                                            Self::render_pill_button(
                                                "btn-queue-close",
                                                "關閉",
                                                false,
                                                false,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.show_queue_panel = false;
                                                cx.notify();
                                            })),
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .id("queue-list-scroll")
                                .flex()
                                .flex_col()
                                .gap_1()
                                .max_h(px(340.0))
                                .overflow_y_scroll()
                                .when(self.play_queue.is_empty(), |list| {
                                    list.child(
                                        div()
                                            .py_4()
                                            .text_base()
                                            .text_color(rgb(0x64748b))
                                            .child("佇列為空"),
                                    )
                                })
                                .children(self.play_queue.iter().enumerate().map(|(idx, path)| {
                                    let is_cur = self.queue_index == Some(idx);
                                    let file_name = path
                                        .file_name()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("未知音檔");
                                    div()
                                        .id(SharedString::from(format!("queue-item-{}", idx)))
                                        .px_3()
                                        .py_2()
                                        .rounded_md()
                                        .border_1()
                                        .border_color(if is_cur {
                                            rgb(0x0284c7)
                                        } else {
                                            rgb(0xe2e8f0)
                                        })
                                        .bg(if is_cur {
                                            rgb(0xe0f2fe)
                                        } else {
                                            rgb(0xf8fafc)
                                        })
                                        .cursor_pointer()
                                        .hover(|s| s.bg(rgb(0xf0f9ff)))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.play_queue_index(idx, cx);
                                        }))
                                        .child(
                                            div()
                                                .w_full()
                                                .min_w_0()
                                                .overflow_hidden()
                                                .whitespace_nowrap()
                                                .text_base()
                                                .font_weight(if is_cur {
                                                    gpui::FontWeight::SEMIBOLD
                                                } else {
                                                    gpui::FontWeight::NORMAL
                                                })
                                                .text_color(if is_cur {
                                                    rgb(0x0369a1)
                                                } else {
                                                    rgb(0x0f172a)
                                                })
                                                .child(format!("{:02}. {}", idx + 1, file_name)),
                                        )
                                })),
                        ),
                )
            })
    }
}

fn format_display_version(pkg_version: &str) -> String {
    let mut parts = pkg_version.split('.');
    match (parts.next(), parts.next()) {
        (Some(major), Some(minor)) => format!("v{}.{}", major, minor),
        _ => format!("v{}", pkg_version),
    }
}

fn main() {
    let Some(_single_instance) = try_acquire_single_instance() else {
        activate_existing_instance();
        return;
    };

    tracing_subscriber::fmt::init();

    let initial_settings = load_settings();
    let engine = AudioEngine::new(
        initial_settings.airplay_rx_enabled,
        initial_settings.dlna_rx_enabled,
    );
    let tray = TrayController::new();
    tray.set_close_to_tray(initial_settings.close_to_tray);
    let engine_on_close = Arc::clone(&engine);
    let tray_on_close = tray.clone();

    Application::new()
        .with_assets(EmbeddedAssets)
        .run(move |cx: &mut App| {
            cx.on_window_closed(move |cx| {
                if cx.windows().is_empty() {
                    engine_on_close.set_airplay_receiver_enabled(false);
                    engine_on_close.set_dlna_receiver_enabled(false);
                    engine_on_close.stop();
                    tray_on_close.shutdown();
                    cx.quit();
                }
            })
            .detach();

            let init_w = initial_settings.window_width.clamp(800.0, 3840.0);
            let init_h = initial_settings.window_height.clamp(560.0, 2160.0);
            let bounds = Bounds::centered(None, size(px(init_w), px(init_h)), cx);
            let engine_for_win = Arc::clone(&engine);
            let tray_for_win = tray.clone();
            let app_settings = initial_settings.clone();
            cx.open_window(
                WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    ..Default::default()
                },
                move |window, cx| {
                    if let Ok(handle) = window.window_handle() {
                        if let RawWindowHandle::Win32(win32) = handle.as_raw() {
                            tray_for_win.set_target_hwnd(win32.hwnd.get());
                        }
                    }
                    let tray_close = tray_for_win.clone();
                    let engine_on_should_close = Arc::clone(&engine_for_win);
                    window.on_window_should_close(cx, move |window, _cx| {
                        let vp = window.viewport_size();
                        let vw = f32::from(vp.width);
                        let vh = f32::from(vp.height);
                        if vw >= 600.0 && vh >= 400.0 {
                            let mut s = load_settings();
                            s.window_width = vw;
                            s.window_height = vh;
                            save_settings(&s);
                        }
                        let should_close = !tray_close.intercept_window_close();
                        if should_close {
                            engine_on_should_close.stop();
                        }
                        should_close
                    });
                    let settings_for_app = app_settings.clone();
                    cx.new(|cx| {
                        RooUpscalerApp::new(engine_for_win, tray_for_win, settings_for_app, cx)
                    })
                },
            )
            .expect("open main window");
            cx.activate(true);
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_version_formats_major_minor() {
        assert_eq!(format_display_version("0.1.0"), "v0.1");
        assert_eq!(format_display_version("0.2.0"), "v0.2");
        assert_eq!(format_display_version("1.0.0"), "v1.0");
    }

    #[test]
    fn scan_audio_folder_top_level_filters_and_sorts_first_level_only() {
        let unique = format!(
            "roo_upscaler_scan_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let nested = root.join("nested");
        std::fs::create_dir_all(&nested).unwrap();

        std::fs::write(root.join("02_track.wav"), b"").unwrap();
        std::fs::write(root.join("01_track.FLAC"), b"").unwrap();
        std::fs::write(root.join("03_track.dsf"), b"").unwrap();
        std::fs::write(root.join("notes.txt"), b"").unwrap();
        std::fs::write(nested.join("00_nested.flac"), b"").unwrap();

        let scanned = scan_audio_folder_top_level(&root);
        let names: Vec<String> = scanned
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert_eq!(names, vec!["01_track.FLAC", "02_track.wav", "03_track.dsf"]);

        let _ = std::fs::remove_dir_all(&root);
    }
}
