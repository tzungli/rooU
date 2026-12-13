#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

mod airplay_mdns;
mod airplay_receiver;
mod audio_engine;
mod dlna_client;
mod dlna_receiver;
mod gpu_monitor;
mod http_source;
mod lyrics;
mod openhome_receiver;
mod settings;
mod spotify_receiver;
mod stream_server;
mod tray;

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use audio_engine::{
    AudioEngine, EngineSnapshot, OutputMode, OutputTarget, PlaybackStatus, RoutingConfig,
    TargetFormat,
};
use dlna_client::DlnaDevice;
use gpui::{
    App, Application, AssetSource, Bounds, Context, FocusHandle, Image as GpuiImage, ImageFormat,
    KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit,
    PathPromptOptions, ScrollHandle, SharedString, Window, WindowBounds, WindowOptions, div, img,
    point, prelude::*, px, rgb, size, svg,
};
use gpu_monitor::GpuMonitor;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use roo_dsp::{
    ai_model_path_display, configure_cuda_dll_search_path, default_cuda_runtime_dir,
    default_external_models_dir, is_ai_model_available, is_cuda_execution_available,
    is_cuda_runtime_available, normalize_universr_steps, AiRestoreModel, BiquadType, DitherType,
    FilterDescriptor, PeqBand, CUDA_RUNTIME_ARCHIVES,
};
use roo_output::{
    parse_process_loopback_pid, AsioDriverInfo, CaptureAudioDevice, ProbeResult, RenderAudioDevice,
};
use settings::{load_settings, save_settings, AppSettings};
use spotify_receiver::find_soloist_binary;
use tray::{activate_existing_instance, try_acquire_single_instance, TrayController};

const PLAY_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#000000" d="M8.5 5.14v13.72a1 1 0 0 0 1.54.84l10.29-6.86a1 1 0 0 0 0-1.68L10.04 4.3A1 1 0 0 0 8.5 5.14z"/></svg>"##;
const PAUSE_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect x="6" y="4.5" width="4.2" height="15" rx="1.2" fill="#000000"/><rect x="13.8" y="4.5" width="4.2" height="15" rx="1.2" fill="#000000"/></svg>"##;
const STOP_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect x="5.5" y="5.5" width="13" height="13" rx="2" fill="#000000"/></svg>"##;
const PREV_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#000000" d="M6 5h2.2v14H6V5zm3.6 7 10 6.8V5.2L9.6 12z"/></svg>"##;
const NEXT_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#000000" d="M15.8 5H18v14h-2.2V5zm-1.4 7-10 6.8V5.2l10 6.8z"/></svg>"##;
const QUEUE_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect x="4" y="5.5" width="16" height="2.4" rx="1.2" fill="#000000"/><rect x="4" y="10.8" width="16" height="2.4" rx="1.2" fill="#000000"/><rect x="4" y="16.1" width="16" height="2.4" rx="1.2" fill="#000000"/></svg>"##;
const CLOSE_SVG: &[u8] = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="#000000" d="M6.4 5 12 10.6 17.6 5 19 6.4 13.4 12 19 17.6 17.6 19 12 13.4 6.4 19 5 17.6 10.6 12 5 6.4 6.4 5z"/></svg>"##;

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

fn is_playlist_file(path: &std::path::Path) -> bool {
    matches!(
        path.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("m3u" | "m3u8")
    )
}

fn percent_decode_utf8(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = (bytes[i + 1] as char).to_digit(16);
            let h2 = (bytes[i + 2] as char).to_digit(16);
            if let (Some(a), Some(b)) = (h1, h2) {
                out.push(((a << 4) | b) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_m3u_playlist(playlist_path: &std::path::Path) -> Vec<PathBuf> {
    let Ok(raw_bytes) = std::fs::read(playlist_path) else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&raw_bytes);
    let content = text.strip_prefix('\u{FEFF}').unwrap_or(&text);
    let base_dir = playlist_path.parent();
    let mut tracks = Vec::new();

    for raw_line in content.lines() {
        let line = raw_line.trim().trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("http://") || lower.starts_with("https://") {
            continue;
        }

        let resolved_str = if lower.starts_with("file://") {
            let decoded = if let Some(rest) = line.strip_prefix("file:///") {
                percent_decode_utf8(rest)
            } else if let Some(rest) = line.strip_prefix("file://localhost/") {
                percent_decode_utf8(rest)
            } else if let Some(rest) = line.strip_prefix("file://") {
                format!("\\\\{}", percent_decode_utf8(rest).replace('/', "\\"))
            } else {
                line.to_string()
            };
            decoded
        } else {
            line.to_string()
        };

        let p = PathBuf::from(&resolved_str);
        let candidate = if p.is_absolute() {
            p
        } else if let Some(dir) = base_dir {
            dir.join(p)
        } else {
            p
        };

        if is_supported_audio_file(&candidate) && candidate.is_file() {
            tracks.push(candidate);
        }
    }

    tracks
}

fn peq_preset_params(preset: &str) -> (Vec<PeqBand>, f64) {
    match preset {
        "bass" => (
            vec![PeqBand {
                filter_type: BiquadType::Lowshelf,
                f0: 80.0,
                gain_db: 2.0,
                q: 0.707,
            }],
            -2.0,
        ),
        "vocal" => (
            vec![PeqBand {
                filter_type: BiquadType::Peaking,
                f0: 2500.0,
                gain_db: 1.5,
                q: 1.0,
            }],
            -1.5,
        ),
        "air" => (
            vec![PeqBand {
                filter_type: BiquadType::Highshelf,
                f0: 10000.0,
                gain_db: 1.5,
                q: 0.707,
            }],
            -1.5,
        ),
        _ => (Vec::new(), 0.0),
    }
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
            "icons/close.svg" => Some(CLOSE_SVG),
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
            "icons/close.svg".into(),
        ])
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ModelDownloadState {
    downloading: bool,
    progress_pct: u8,
    error: Option<String>,
}

const GITHUB_RELEASES_API_URL: &str =
    "https://api.github.com/repos/tzungli/rooU/releases/latest";
const GITHUB_RELEASES_PAGE_URL: &str = "https://github.com/tzungli/rooU/releases";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum UpdateCheckState {
    #[default]
    Idle,
    Checking,
    UpToDate,
    Available {
        latest_tag: String,
        release_url: String,
    },
    Failed,
}

fn parse_version_tuple(raw: &str) -> Option<(u32, u32, u32)> {
    let trimmed = raw.trim();
    let stripped = trimmed.strip_prefix('v').or_else(|| trimmed.strip_prefix('V')).unwrap_or(trimmed);
    let mut parts = stripped.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    let patch = match parts.next() {
        Some(p) => p.parse::<u32>().ok()?,
        None => 0,
    };
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

fn is_newer_version(latest_tag: &str, current_version: &str) -> bool {
    match (parse_version_tuple(latest_tag), parse_version_tuple(current_version)) {
        (Some(latest), Some(current)) => latest > current,
        _ => false,
    }
}

fn sanitize_release_url(url: &str) -> &str {
    let valid_prefix = url == GITHUB_RELEASES_PAGE_URL
        || url.starts_with("https://github.com/tzungli/rooU/releases/");
    let safe_chars = url.chars().all(|c| {
        c.is_ascii_graphic() && !matches!(c, '&' | '|' | '^' | '"' | '<' | '>' | '%')
    });
    if valid_prefix && safe_chars {
        url
    } else {
        GITHUB_RELEASES_PAGE_URL
    }
}

const SPOTIFY_SOLOIST_DOCS_URL: &str =
    "https://developer.spotify.com/personal/documentation/soloist";

fn open_external_url(url: &str) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

fn open_release_page(url: &str) {
    let target = sanitize_release_url(url);
    open_external_url(target);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaptureSourceTab {
    Devices,
    Processes,
}

struct RooUpscalerApp {
    engine: Arc<AudioEngine>,
    tray: TrayController,
    snapshot: EngineSnapshot,
    close_to_tray: bool,

    filters: Vec<FilterDescriptor>,
    capture_tab: CaptureSourceTab,
    capture_devices: Vec<CaptureAudioDevice>,
    capture_processes: Vec<CaptureAudioDevice>,
    selected_capture_id: String,
    devices: Vec<RenderAudioDevice>,
    selected_device_id: String,
    asio_devices: Vec<AsioDriverInfo>,
    selected_asio_id: String,
    probe: ProbeResult,

    dlna_devices: Vec<DlnaDevice>,
    selected_dlna_udn: String,
    dlna_scanning: bool,
    cached_cover_version: u64,
    cached_cover_image: Option<Arc<GpuiImage>>,
    cover_art_hovered: bool,
    lyrics_query: Option<lyrics::LyricQuery>,
    lyrics_lines: Vec<lyrics::LyricLine>,
    lyrics_cache: HashMap<lyrics::LyricQuery, Option<Vec<lyrics::LyricLine>>>,
    lyrics_result: Arc<Mutex<Option<(lyrics::LyricQuery, Option<Vec<lyrics::LyricLine>>)>>>,

    output_mode: OutputMode,
    dsp_enabled: bool,
    ai_restore_enabled: bool,
    ai_restore_model: AiRestoreModel,
    universr_steps: u8,
    ai_use_cuda: bool,
    target_format: TargetFormat,
    selected_filter_id: String,
    headroom_db: f64,
    dsd_order: u8,
    dsd_48k: bool,
    dither_type: DitherType,
    adaptive_headroom: bool,
    peq_preset: String,
    convolution_ir_path: Option<String>,
    volume_pct: u8,
    muted: bool,
    pre_mute_volume_pct: u8,
    focus_handle: FocusHandle,
    window_width: f32,
    window_height: f32,

    loaded_file: Option<PathBuf>,
    play_queue: Vec<PathBuf>,
    queue_index: Option<usize>,
    show_queue_panel: bool,
    queue_scroll_handle: ScrollHandle,
    queue_scrollbar_dragging: bool,
    queue_scrollbar_drag_start_y: f32,
    queue_scrollbar_drag_start_scroll: f32,
    queue_auto_advance_armed: bool,
    model_dl_state: Arc<Mutex<ModelDownloadState>>,
    last_dl_view: ModelDownloadState,
    cuda_dl_state: Arc<Mutex<ModelDownloadState>>,
    last_cuda_dl_view: ModelDownloadState,
    update_state: Arc<Mutex<UpdateCheckState>>,
    last_update_view: UpdateCheckState,
    gpu_monitor: GpuMonitor,
    last_gpu_pct: Option<u8>,
    last_cpu_pct: Option<u8>,
    spotify_soloist_path: Option<String>,
    spotify_api_key: String,
    spotify_device_name: String,
    mute_default_on_app_capture: bool,
    pending_spotify_autostart: bool,
    show_spotify_dialog: bool,
    spotify_key_input_focused: bool,
    spotify_dialog_error: Option<String>,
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
        let capture_processes = AudioEngine::list_capture_processes();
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

        let asio_devices = AudioEngine::list_asio_devices();
        let selected_asio_id = if !initial.selected_asio_id.is_empty()
            && asio_devices.iter().any(|d| d.id.eq_ignore_ascii_case(&initial.selected_asio_id))
        {
            initial.selected_asio_id.clone()
        } else {
            asio_devices
                .first()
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
            7 | 50 | 55 | 70 | 75 | 78 | 79 => initial.dsd_order,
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
                        let dl_now = view.model_dl_state.lock().unwrap().clone();
                        let dl_changed = dl_now != view.last_dl_view;
                        if dl_changed {
                            if let Some(err) = dl_now.error.clone() {
                                if !dl_now.downloading {
                                    view.snapshot.status = PlaybackStatus::Error(err);
                                }
                            }
                            view.last_dl_view = dl_now.clone();
                        }
                        let cuda_dl_now = view.cuda_dl_state.lock().unwrap().clone();
                        let cuda_dl_changed = cuda_dl_now != view.last_cuda_dl_view;
                        if cuda_dl_changed {
                            let just_finished = view.last_cuda_dl_view.downloading
                                && !cuda_dl_now.downloading
                                && cuda_dl_now.error.is_none();
                            if let Some(err) = cuda_dl_now.error.clone() {
                                if !cuda_dl_now.downloading {
                                    view.snapshot.status = PlaybackStatus::Error(err);
                                }
                            }
                            view.last_cuda_dl_view = cuda_dl_now.clone();
                            if just_finished && view.ai_use_cuda && is_cuda_execution_available() {
                                view.restart_if_active(cx);
                            }
                        }
                        let upd_now = view.update_state.lock().unwrap().clone();
                        let upd_changed = upd_now != view.last_update_view;
                        if upd_changed {
                            view.last_update_view = upd_now.clone();
                        }
                        let gpu_now = view.gpu_monitor.current_utilization_pct();
                        let gpu_changed = gpu_now != view.last_gpu_pct;
                        if gpu_changed {
                            view.last_gpu_pct = gpu_now;
                        }
                        let cpu_now = view.gpu_monitor.current_cpu_utilization_pct();
                        let cpu_changed = cpu_now != view.last_cpu_pct;
                        if cpu_changed {
                            view.last_cpu_pct = cpu_now;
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
                        next_poll_ms = if active_now
                            || dl_now.downloading
                            || cuda_dl_now.downloading
                            || matches!(upd_now, UpdateCheckState::Checking)
                        {
                            150
                        } else {
                            750
                        };
                        let snap_changed = next != view.snapshot;
                        let mut cover_changed = false;
                        if next.cover_art_version != view.cached_cover_version {
                            let (ver, cov_opt) = view.engine.current_cover_art();
                            view.cached_cover_version = ver;
                            view.cached_cover_image = cov_opt.map(|(bytes, mime)| {
                                let fmt = ImageFormat::from_mime_type(mime).unwrap_or(ImageFormat::Jpeg);
                                Arc::new(GpuiImage::from_bytes(fmt, bytes))
                            });
                            if view.cached_cover_image.is_none() {
                                view.cover_art_hovered = false;
                            }
                            cover_changed = true;
                        }
                        if snap_changed {
                            if let Some(q_idx) = next.active_queue_index {
                                if q_idx < view.play_queue.len() {
                                    view.queue_index = Some(q_idx);
                                    view.loaded_file = Some(view.play_queue[q_idx].clone());
                                }
                            }
                            let finished_naturally =
                                was_active && matches!(next.status, PlaybackStatus::Stopped);
                            view.snapshot = next;
                            if matches!(
                                view.snapshot.status,
                                PlaybackStatus::Playing
                                    | PlaybackStatus::Decoding
                                    | PlaybackStatus::Paused
                            ) && !view.snapshot.capture_device_id.is_empty()
                            {
                                view.selected_capture_id = view.snapshot.capture_device_id.clone();
                            }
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
                        }
                        let mut lyrics_changed = false;
                        if let Some((done_q, done_lines)) =
                            view.lyrics_result.lock().unwrap().take()
                        {
                            if view.lyrics_cache.len() >= 128 {
                                view.lyrics_cache.clear();
                            }
                            view.lyrics_cache.insert(done_q.clone(), done_lines.clone());
                            if view.lyrics_query.as_ref() == Some(&done_q) {
                                view.lyrics_lines = done_lines.unwrap_or_default();
                                lyrics_changed = true;
                            }
                        }

                        let desired_lyrics_query = if matches!(
                            view.snapshot.status,
                            PlaybackStatus::Playing
                                | PlaybackStatus::Paused
                                | PlaybackStatus::Decoding
                        ) && !view.snapshot.track_title.trim().is_empty()
                        {
                            let local_path = if view.snapshot.source_kind == "本機檔案" {
                                view.snapshot
                                    .active_queue_index
                                    .and_then(|idx| view.play_queue.get(idx).cloned())
                                    .or_else(|| view.loaded_file.clone())
                            } else {
                                None
                            };
                            let q = lyrics::LyricQuery {
                                title: view.snapshot.track_title.clone(),
                                artist: view.snapshot.track_artist.clone(),
                                album: view.snapshot.track_album.clone(),
                                duration_sec: view.snapshot.track_duration_sec,
                                local_path,
                            };
                            if q.is_valid() { Some(q) } else { None }
                        } else {
                            None
                        };

                        if desired_lyrics_query != view.lyrics_query {
                            view.lyrics_query = desired_lyrics_query.clone();
                            view.lyrics_lines.clear();
                            lyrics_changed = true;
                            if let Some(q) = desired_lyrics_query {
                                if let Some(cached) = view.lyrics_cache.get(&q) {
                                    view.lyrics_lines = cached.clone().unwrap_or_default();
                                } else {
                                    let out_slot = view.lyrics_result.clone();
                                    std::thread::spawn(move || {
                                        let fetched = lyrics::fetch_synced_lyrics(&q);
                                        *out_slot.lock().unwrap() = Some((q, fetched));
                                    });
                                }
                            }
                        }

                        if snap_changed
                            || cover_changed
                            || lyrics_changed
                            || dl_changed
                            || cuda_dl_changed
                            || upd_changed
                            || gpu_changed
                            || cpu_changed
                        {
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
            capture_tab: CaptureSourceTab::Devices,
            capture_devices,
            capture_processes,
            selected_capture_id,
            devices,
            selected_device_id,
            asio_devices,
            selected_asio_id,
            probe,
            dlna_devices: Vec::new(),
            selected_dlna_udn: initial.selected_dlna_udn,
            dlna_scanning: false,
            cached_cover_version: 0,
            cached_cover_image: None,
            cover_art_hovered: false,
            lyrics_query: None,
            lyrics_lines: Vec::new(),
            lyrics_cache: HashMap::new(),
            lyrics_result: Arc::new(Mutex::new(None)),
            output_mode: initial.output_mode,
            dsp_enabled: initial.dsp_enabled,
            ai_restore_enabled: false,
            ai_restore_model: initial.ai_restore_model,
            universr_steps: normalize_universr_steps(initial.universr_steps),
            ai_use_cuda: initial.ai_use_cuda && is_cuda_execution_available(),
            target_format: if dsd_order == 79
                && initial.target_format == TargetFormat::Dsd512Native
            {
                TargetFormat::Dsd256Native
            } else {
                initial.target_format
            },
            selected_filter_id,
            headroom_db,
            dsd_order,
            dsd_48k: initial.dsd_48k,
            dither_type: initial.dither_type,
            adaptive_headroom: initial.adaptive_headroom,
            peq_preset: if matches!(
                initial.peq_preset.as_str(),
                "off" | "bass" | "vocal" | "air"
            ) {
                initial.peq_preset
            } else {
                "off".to_string()
            },
            convolution_ir_path: initial
                .convolution_ir_path
                .filter(|p| !p.trim().is_empty() && Path::new(p).is_file()),
            volume_pct,
            muted: false,
            pre_mute_volume_pct: volume_pct.max(50),
            focus_handle: cx.focus_handle(),
            window_width: initial.window_width.clamp(800.0, 3840.0),
            window_height: initial.window_height.clamp(560.0, 2160.0),
            loaded_file: None,
            play_queue: Vec::new(),
            queue_index: None,
            show_queue_panel: false,
            queue_scroll_handle: ScrollHandle::new(),
            queue_scrollbar_dragging: false,
            queue_scrollbar_drag_start_y: 0.0,
            queue_scrollbar_drag_start_scroll: 0.0,
            queue_auto_advance_armed: false,
            model_dl_state: Arc::new(Mutex::new(ModelDownloadState::default())),
            last_dl_view: ModelDownloadState::default(),
            cuda_dl_state: Arc::new(Mutex::new(ModelDownloadState::default())),
            last_cuda_dl_view: ModelDownloadState::default(),
            update_state: Arc::new(Mutex::new(UpdateCheckState::Idle)),
            last_update_view: UpdateCheckState::Idle,
            gpu_monitor: GpuMonitor::start(),
            last_gpu_pct: None,
            last_cpu_pct: None,
            spotify_soloist_path: initial
                .spotify_soloist_path
                .filter(|p| !p.trim().is_empty() && Path::new(p).is_file()),
            spotify_api_key: initial.spotify_api_key,
            spotify_device_name: if initial.spotify_device_name.trim().is_empty() {
                "rooUpscaler".to_string()
            } else {
                initial.spotify_device_name
            },
            mute_default_on_app_capture: initial.mute_default_on_app_capture,
            pending_spotify_autostart: initial.spotify_rx_enabled,
            show_spotify_dialog: false,
            spotify_key_input_focused: false,
            spotify_dialog_error: None,
        };
        app.sync_routing();
        if app.output_mode != OutputMode::DlnaRenderer {
            app.maybe_autostart_spotify();
        }
        app.scan_dlna(cx);
        app.start_check_update(true, cx);
        app
    }

    fn persist_settings(&self) {
        let snap = self.engine.snapshot();
        save_settings(&AppSettings {
            output_mode: self.output_mode,
            selected_device_id: self.selected_device_id.clone(),
            selected_asio_id: self.selected_asio_id.clone(),
            selected_dlna_udn: self.selected_dlna_udn.clone(),
            selected_capture_id: self.selected_capture_id.clone(),
            dsp_enabled: self.dsp_enabled,
            ai_restore_enabled: false,
            ai_restore_model: self.ai_restore_model,
            universr_steps: self.universr_steps,
            ai_use_cuda: self.ai_use_cuda && is_cuda_execution_available(),
            target_format: self.target_format,
            selected_filter_id: self.selected_filter_id.clone(),
            headroom_db: self.headroom_db,
            dsd_order: self.dsd_order,
            dsd_48k: self.dsd_48k,
            dither_type: self.dither_type,
            adaptive_headroom: self.adaptive_headroom,
            volume_pct: self.volume_pct,
            airplay_rx_enabled: snap.airplay_rx_enabled,
            airplay_fixed_volume: snap.airplay_fixed_volume,
            dlna_rx_enabled: snap.dlna_rx_enabled,
            openhome_rx_enabled: snap.openhome_rx_enabled,
            spotify_rx_enabled: snap.spotify_rx_enabled,
            spotify_soloist_path: self.spotify_soloist_path.clone(),
            spotify_api_key: self.spotify_api_key.clone(),
            spotify_device_name: self.spotify_device_name.clone(),
            mute_default_on_app_capture: self.mute_default_on_app_capture,
            peq_preset: self.peq_preset.clone(),
            convolution_ir_path: self.convolution_ir_path.clone(),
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
            OutputMode::Asio => {
                if self.selected_asio_id.is_empty() && self.asio_devices.is_empty() {
                    None
                } else {
                    Some(OutputTarget::Asio {
                        device_id: self.selected_asio_id.clone(),
                    })
                }
            }
            OutputMode::DlnaRenderer => self.selected_dlna_device().cloned().map(OutputTarget::Dlna),
        }
    }

    fn build_routing(&self) -> Option<RoutingConfig> {
        let output_target = self.build_output_target()?;
        let (peq_bands, peq_pre_gain_db) = peq_preset_params(&self.peq_preset);
        Some(RoutingConfig {
            target_format: self.target_format,
            dsp_enabled: self.dsp_enabled,
            ai_restore_enabled: self.ai_restore_enabled,
            ai_restore_model: self.ai_restore_model,
            universr_steps: self.universr_steps,
            ai_use_cuda: self.ai_use_cuda && is_cuda_execution_available(),
            filter_id: self.selected_filter_id.clone(),
            headroom_db: self.headroom_db,
            dsd_order: self.dsd_order,
            dsd_48k: self.dsd_48k,
            dither_type: self.dither_type,
            adaptive_headroom: self.adaptive_headroom,
            peq_bands,
            peq_pre_gain_db,
            convolution_ir_path: self.convolution_ir_path.clone(),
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
        // Local folder auto-advance is handled natively inside AudioEngine for True Gapless
        self.queue_auto_advance_armed = false;
        self.engine.set_local_queue(self.play_queue.clone(), idx);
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

    fn open_playlist_file(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("選擇播放清單 (.m3u / .m3u8)".into()),
        });

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(path) = paths.into_iter().next() {
                    if !is_playlist_file(&path) {
                        let _ = this.update(cx, |view, cx| {
                            view.snapshot.status =
                                PlaybackStatus::Error("僅支援載入 .m3u 或 .m3u8 播放清單".into());
                            cx.notify();
                        });
                        return;
                    }
                    let path_bg = path.clone();
                    let tracks = cx
                        .background_executor()
                        .spawn(async move { parse_m3u_playlist(&path_bg) })
                        .await;
                    let _ = this.update(cx, |view, cx| {
                        if tracks.is_empty() {
                            view.snapshot.status =
                                PlaybackStatus::Error("播放清單中找不到可用的本機音檔".into());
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

    fn open_convolution_ir_dialog(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("選擇 IR 脈衝檔 (.wav)".into()),
        });

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(path) = paths.into_iter().next() {
                    let is_wav = path
                        .extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
                    let _ = this.update(cx, |view, cx| {
                        if !is_wav {
                            view.snapshot.status =
                                PlaybackStatus::Error("僅支援載入 .wav 格式脈衝響應 (IR)".into());
                            cx.notify();
                            return;
                        }
                        view.convolution_ir_path = Some(path.to_string_lossy().to_string());
                        view.restart_if_active(cx);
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
        self.asio_devices = AudioEngine::list_asio_devices();
        if !self
            .asio_devices
            .iter()
            .any(|d| d.id.eq_ignore_ascii_case(&self.selected_asio_id))
        {
            self.selected_asio_id = self
                .asio_devices
                .first()
                .map(|d| d.id.clone())
                .unwrap_or_default();
        }
        self.probe = Self::probe_selected(&self.selected_device_id);
        cx.notify();
    }

    fn refresh_capture_devices(&mut self, cx: &mut Context<Self>) {
        self.capture_devices = AudioEngine::list_capture_devices();
        self.capture_processes = AudioEngine::list_capture_processes();
        if !self
            .capture_devices
            .iter()
            .any(|d| d.id == self.selected_capture_id)
            && !self
                .capture_processes
                .iter()
                .any(|d| d.id == self.selected_capture_id)
        {
            self.selected_capture_id = Self::pick_default_capture_id(&self.capture_devices);
        }
        cx.notify();
    }

    fn download_url_to_part(
        client: &reqwest::blocking::Client,
        url: &str,
        label: &str,
        part_path: &Path,
        file_idx: usize,
        total_files: usize,
        fallback_size: u64,
        state_arc: &Arc<Mutex<ModelDownloadState>>,
    ) -> Result<(), String> {
        let _ = std::fs::remove_file(part_path);
        let mut resp = client
            .get(url)
            .send()
            .map_err(|e| format!("下載 {} 連線失敗: {}", label, e))?;
        if !resp.status().is_success() {
            return Err(format!("下載 {} 失敗: HTTP {}", label, resp.status()));
        }
        let content_len = resp.content_length().unwrap_or(fallback_size).max(1);
        let mut file = std::fs::File::create(part_path)
            .map_err(|e| format!("寫入 {} 失敗: {}", part_path.display(), e))?;
        let mut buf = vec![0u8; 64 * 1024];
        let mut received: u64 = 0;
        loop {
            match resp.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Err(e) = std::io::Write::write_all(&mut file, &buf[..n]) {
                        drop(file);
                        let _ = std::fs::remove_file(part_path);
                        return Err(format!("寫入 {} 失敗: {}", label, e));
                    }
                    received += n as u64;
                    let file_frac = (received as f64 / content_len as f64).clamp(0.0, 1.0);
                    let overall =
                        ((file_idx as f64 + file_frac) / total_files.max(1) as f64) * 100.0;
                    state_arc.lock().unwrap().progress_pct = overall.round().clamp(0.0, 99.0) as u8;
                }
                Err(e) => {
                    drop(file);
                    let _ = std::fs::remove_file(part_path);
                    return Err(format!("下載 {} 中斷: {}", label, e));
                }
            }
        }
        Ok(())
    }

    fn extract_dlls_from_zip(zip_path: &Path, dest_dir: &Path) -> Result<usize, String> {
        let file = std::fs::File::open(zip_path)
            .map_err(|e| format!("開啟壓縮檔失敗: {}", e))?;
        let mut archive = zip::ZipArchive::new(file)
            .map_err(|e| format!("解析壓縮檔失敗: {}", e))?;
        let mut extracted = 0usize;
        for idx in 0..archive.len() {
            let mut entry = archive
                .by_index(idx)
                .map_err(|e| format!("讀取壓縮項目失敗: {}", e))?;
            if entry.is_dir() {
                continue;
            }
            let entry_path = Path::new(entry.name());
            let is_dll = entry_path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("dll"))
                .unwrap_or(false);
            if !is_dll {
                continue;
            }
            let Some(file_name) = entry_path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
            else {
                continue;
            };
            let final_path = dest_dir.join(&file_name);
            let part_path = dest_dir.join(format!("{}.part", file_name));
            let _ = std::fs::remove_file(&part_path);
            let mut out = std::fs::File::create(&part_path)
                .map_err(|e| format!("寫入 {} 失敗: {}", part_path.display(), e))?;
            if let Err(e) = std::io::copy(&mut entry, &mut out) {
                drop(out);
                let _ = std::fs::remove_file(&part_path);
                return Err(format!("解壓 {} 失敗: {}", file_name, e));
            }
            drop(out);
            if let Err(e) = std::fs::rename(&part_path, &final_path) {
                let _ = std::fs::remove_file(&part_path);
                return Err(format!("儲存 {} 失敗: {}", file_name, e));
            }
            extracted += 1;
        }
        Ok(extracted)
    }

    fn start_download_missing_models(&mut self, cx: &mut Context<Self>) {
        {
            let st = self.model_dl_state.lock().unwrap();
            if st.downloading {
                return;
            }
        }
        let mut targets: Vec<(&'static str, &'static str)> = Vec::new();
        let models_dir = default_external_models_dir();
        for m in AiRestoreModel::ALL {
            for &(fname, url) in m.required_model_files() {
                if !targets.iter().any(|(f, _)| *f == fname)
                    && roo_dsp::find_external_model(fname).is_none()
                    && !models_dir.join(fname).is_file()
                {
                    targets.push((fname, url));
                }
            }
        }
        if targets.is_empty() {
            return;
        }
        {
            let mut st = self.model_dl_state.lock().unwrap();
            st.downloading = true;
            st.progress_pct = 0;
            st.error = None;
            self.last_dl_view = st.clone();
        }
        cx.notify();

        let state_arc = Arc::clone(&self.model_dl_state);
        std::thread::Builder::new()
            .name("roo-model-dl".to_string())
            .spawn(move || {
                let models_dir = default_external_models_dir();
                if let Err(e) = std::fs::create_dir_all(&models_dir) {
                    let mut st = state_arc.lock().unwrap();
                    st.downloading = false;
                    st.error = Some(format!("建立模型資料夾失敗: {}", e));
                    return;
                }
                let client = match reqwest::blocking::Client::builder()
                    .connect_timeout(Duration::from_secs(30))
                    .timeout(Duration::from_secs(1800))
                    .build()
                {
                    Ok(c) => c,
                    Err(e) => {
                        let mut st = state_arc.lock().unwrap();
                        st.downloading = false;
                        st.error = Some(format!("初始化下載用戶端失敗: {}", e));
                        return;
                    }
                };

                let total_files = targets.len();
                for (file_idx, (fname, url)) in targets.into_iter().enumerate() {
                    let final_path = models_dir.join(fname);
                    let part_path = models_dir.join(format!("{}.part", fname));
                    if let Err(err) = Self::download_url_to_part(
                        &client,
                        url,
                        fname,
                        &part_path,
                        file_idx,
                        total_files,
                        90_000_000,
                        &state_arc,
                    ) {
                        let mut st = state_arc.lock().unwrap();
                        st.downloading = false;
                        st.error = Some(err);
                        return;
                    }
                    if let Err(e) = std::fs::rename(&part_path, &final_path) {
                        let _ = std::fs::remove_file(&part_path);
                        let mut st = state_arc.lock().unwrap();
                        st.downloading = false;
                        st.error = Some(format!("儲存 {} 失敗: {}", fname, e));
                        return;
                    }
                }

                let mut st = state_arc.lock().unwrap();
                st.progress_pct = 100;
                st.downloading = false;
                st.error = None;
            })
            .ok();
    }

    fn start_download_cuda_runtime(&mut self, cx: &mut Context<Self>) {
        {
            let st = self.cuda_dl_state.lock().unwrap();
            if st.downloading {
                return;
            }
        }
        {
            let mut st = self.cuda_dl_state.lock().unwrap();
            st.downloading = true;
            st.progress_pct = 0;
            st.error = None;
            self.last_cuda_dl_view = st.clone();
        }
        cx.notify();

        let state_arc = Arc::clone(&self.cuda_dl_state);
        std::thread::Builder::new()
            .name("roo-cuda-dl".to_string())
            .spawn(move || {
                let cuda_dir = default_cuda_runtime_dir();
                if let Err(e) = std::fs::create_dir_all(&cuda_dir) {
                    let mut st = state_arc.lock().unwrap();
                    st.downloading = false;
                    st.error = Some(format!("建立 CUDA 資料夾失敗: {}", e));
                    return;
                }
                let client = match reqwest::blocking::Client::builder()
                    .connect_timeout(Duration::from_secs(30))
                    .timeout(Duration::from_secs(1800))
                    .build()
                {
                    Ok(c) => c,
                    Err(e) => {
                        let mut st = state_arc.lock().unwrap();
                        st.downloading = false;
                        st.error = Some(format!("初始化下載用戶端失敗: {}", e));
                        return;
                    }
                };

                let total_files = CUDA_RUNTIME_ARCHIVES.len();
                for (file_idx, &(archive_name, url)) in CUDA_RUNTIME_ARCHIVES.iter().enumerate() {
                    let part_path = cuda_dir.join(format!("{}.part", archive_name));
                    if let Err(err) = Self::download_url_to_part(
                        &client,
                        url,
                        archive_name,
                        &part_path,
                        file_idx,
                        total_files,
                        150_000_000,
                        &state_arc,
                    ) {
                        let mut st = state_arc.lock().unwrap();
                        st.downloading = false;
                        st.error = Some(err);
                        return;
                    }
                    let extract_res = Self::extract_dlls_from_zip(&part_path, &cuda_dir);
                    let _ = std::fs::remove_file(&part_path);
                    if let Err(err) = extract_res {
                        let mut st = state_arc.lock().unwrap();
                        st.downloading = false;
                        st.error = Some(format!("解壓 {} 失敗: {}", archive_name, err));
                        return;
                    }
                }

                configure_cuda_dll_search_path();
                let mut st = state_arc.lock().unwrap();
                st.progress_pct = 100;
                st.downloading = false;
                st.error = None;
            })
            .ok();
    }

    fn start_check_update(&mut self, silent: bool, cx: &mut Context<Self>) {
        {
            let st = self.update_state.lock().unwrap();
            if matches!(*st, UpdateCheckState::Checking) {
                return;
            }
        }
        if !silent {
            let mut st = self.update_state.lock().unwrap();
            *st = UpdateCheckState::Checking;
            self.last_update_view = UpdateCheckState::Checking;
            cx.notify();
        }

        let state_arc = Arc::clone(&self.update_state);
        std::thread::Builder::new()
            .name("roo-update-check".to_string())
            .spawn(move || {
                let current_version = env!("CARGO_PKG_VERSION");
                let result = (|| -> Result<UpdateCheckState, ()> {
                    let client = reqwest::blocking::Client::builder()
                        .timeout(Duration::from_secs(10))
                        .build()
                        .map_err(|_| ())?;
                    let resp = client
                        .get(GITHUB_RELEASES_API_URL)
                        .header(
                            reqwest::header::USER_AGENT,
                            format!("rooUpscaler/{}", current_version),
                        )
                        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
                        .send()
                        .map_err(|_| ())?;
                    if !resp.status().is_success() {
                        return Err(());
                    }
                    let body = resp.text().map_err(|_| ())?;
                    let json: serde_json::Value = serde_json::from_str(&body).map_err(|_| ())?;
                    let tag = json
                        .get("tag_name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let html_url = json
                        .get("html_url")
                        .and_then(|v| v.as_str())
                        .unwrap_or(GITHUB_RELEASES_PAGE_URL);
                    if is_newer_version(tag, current_version) {
                        Ok(UpdateCheckState::Available {
                            latest_tag: tag.to_string(),
                            release_url: sanitize_release_url(html_url).to_string(),
                        })
                    } else {
                        Ok(UpdateCheckState::UpToDate)
                    }
                })();

                let next = match result {
                    Ok(UpdateCheckState::Available {
                        latest_tag,
                        release_url,
                    }) => UpdateCheckState::Available {
                        latest_tag,
                        release_url,
                    },
                    Ok(UpdateCheckState::UpToDate) => {
                        if silent {
                            UpdateCheckState::Idle
                        } else {
                            UpdateCheckState::UpToDate
                        }
                    }
                    Ok(other) => other,
                    Err(()) => {
                        if silent {
                            UpdateCheckState::Idle
                        } else {
                            UpdateCheckState::Failed
                        }
                    }
                };
                *state_arc.lock().unwrap() = next;
            })
            .ok();
    }

    fn start_capture_device(&mut self, dev: &CaptureAudioDevice, cx: &mut Context<Self>) {
        if parse_process_loopback_pid(&dev.id).is_some() {
            self.enforce_non_wasapi_output_mode();
        }
        let Some(routing) = self.build_routing() else {
            self.snapshot.status =
                PlaybackStatus::Error("尚未選擇區網 DLNA 音響，請先掃描並點選裝置".into());
            cx.notify();
            return;
        };
        if self.is_spotify_capture_active() && self.snapshot.capture_device_id != dev.id {
            self.engine.spotify_control("pause");
        }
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

        let active_list = match self.capture_tab {
            CaptureSourceTab::Devices => &self.capture_devices,
            CaptureSourceTab::Processes => &self.capture_processes,
        };
        if let Some(dev) = active_list
            .iter()
            .find(|d| d.id == self.selected_capture_id)
            .or_else(|| active_list.first())
            .or_else(|| self.capture_devices.first())
            .cloned()
        {
            self.start_capture_device(&dev, cx);
        }
    }

    fn is_spotify_capture_active(&self) -> bool {
        self.snapshot
            .spotify_rx_pid
            .is_some_and(|p| self.snapshot.capture_device_id == format!("process:{}", p))
    }

    fn selected_capture_process(&self) -> Option<CaptureAudioDevice> {
        if self.capture_tab != CaptureSourceTab::Processes {
            return None;
        }
        self.capture_processes
            .iter()
            .find(|d| d.id == self.selected_capture_id)
            .cloned()
    }

    fn is_wasapi_disallowed(&self) -> bool {
        self.snapshot.spotify_rx_enabled
            || parse_process_loopback_pid(&self.snapshot.capture_device_id).is_some()
            || self.capture_tab == CaptureSourceTab::Processes
    }

    fn enforce_non_wasapi_output_mode(&mut self) {
        if matches!(
            self.output_mode,
            OutputMode::WasapiExclusive | OutputMode::WasapiShared
        ) {
            self.output_mode = if !self.asio_devices.is_empty() {
                OutputMode::Asio
            } else {
                OutputMode::DlnaRenderer
            };
            self.sync_routing();
            self.persist_settings();
        }
    }

    fn maybe_autostart_spotify(&mut self) {
        if !self.pending_spotify_autostart {
            return;
        }
        self.pending_spotify_autostart = false;
        self.enforce_non_wasapi_output_mode();
        if let Some(bin_path) = find_soloist_binary(self.spotify_soloist_path.as_deref()) {
            let _ = self.engine.set_spotify_receiver_enabled(
                true,
                Some(&bin_path),
                &self.spotify_api_key,
                &self.spotify_device_name,
            );
            self.snapshot = self.engine.snapshot();
        }
    }

    fn open_spotify_dialog(&mut self, cx: &mut Context<Self>) {
        self.spotify_dialog_error = None;
        self.show_spotify_dialog = true;
        self.spotify_key_input_focused = false;
        cx.notify();
    }

    fn browse_spotify_soloist_path(&mut self, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("選擇 Spotify Soloist 執行檔 (soloist.exe)".into()),
        });

        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(path) = paths.into_iter().next() {
                    let _ = this.update(cx, |view, cx| {
                        if !path.is_file() {
                            view.spotify_dialog_error =
                                Some("所選路徑不是有效的執行檔".to_string());
                        } else {
                            view.spotify_soloist_path = Some(path.to_string_lossy().to_string());
                            view.spotify_dialog_error = None;
                            view.persist_settings();
                        }
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    fn toggle_spotify_from_dialog(&mut self, cx: &mut Context<Self>) {
        if self.snapshot.spotify_rx_enabled {
            let _ = self.engine.set_spotify_receiver_enabled(false, None, "", "");
            self.snapshot = self.engine.snapshot();
            self.spotify_dialog_error = None;
            self.persist_settings();
            cx.notify();
            return;
        }

        let Some(bin_path) = find_soloist_binary(self.spotify_soloist_path.as_deref()) else {
            self.spotify_dialog_error =
                Some("請先選擇有效的 soloist.exe 執行檔位置".to_string());
            cx.notify();
            return;
        };

        let path_str = bin_path.to_string_lossy().to_string();
        self.enforce_non_wasapi_output_mode();
        match self.engine.set_spotify_receiver_enabled(
            true,
            Some(&bin_path),
            &self.spotify_api_key,
            &self.spotify_device_name,
        ) {
            Ok(()) => {
                self.spotify_soloist_path = Some(path_str);
                self.snapshot = self.engine.snapshot();
                self.spotify_dialog_error = None;
                self.show_spotify_dialog = false;
                self.spotify_key_input_focused = false;
                self.persist_settings();
            }
            Err(e) => {
                self.snapshot = self.engine.snapshot();
                self.spotify_dialog_error = Some(e);
            }
        }
        cx.notify();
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
                view.maybe_autostart_spotify();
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
            78 => "ASDM7EC-ul",
            79 => "Trellis7-M8",
            _ => "5階",
        }
    }

    fn dither_short_label(d: DitherType) -> &'static str {
        match d {
            DitherType::Gauss => "Gauss",
            DitherType::Tpdf => "TPDF",
            DitherType::HpTpdf => "HP-TPDF",
            DitherType::NoiseShaped => "LNS15",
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

    fn apply_volume(&mut self, pct: u8, cx: &mut Context<Self>) {
        let clamped = pct.min(100);
        self.volume_pct = clamped;
        if clamped > 0 {
            self.muted = false;
            self.pre_mute_volume_pct = clamped;
        }
        self.engine.set_volume_gain(clamped as f64 / 100.0);
        self.persist_settings();
        cx.notify();
    }

    fn toggle_mute(&mut self, cx: &mut Context<Self>) {
        if self.muted || self.volume_pct == 0 {
            let restore = self.pre_mute_volume_pct.clamp(10, 100);
            self.muted = false;
            self.volume_pct = restore;
            self.engine.set_volume_gain(restore as f64 / 100.0);
        } else {
            self.pre_mute_volume_pct = self.volume_pct.max(10);
            self.muted = true;
            self.engine.set_volume_gain(0.0);
        }
        self.persist_settings();
        cx.notify();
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
            .px_2p5()
            .py_1()
            .rounded_md()
            .border_1()
            .border_color(border)
            .bg(bg)
            .whitespace_nowrap()
            .flex_shrink_0()
            .text_sm()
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
            .w(px(34.0))
            .h(px(34.0))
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
            .child(svg().path(svg_path).size(px(16.0)).text_color(icon_color))
    }

    fn render_primary_icon_button(
        id: impl Into<gpui::ElementId>,
        svg_path: &'static str,
        active: bool,
        disabled: bool,
    ) -> gpui::Stateful<gpui::Div> {
        let (bg, border, icon_color) = if disabled {
            (rgb(0xf1f5f9), rgb(0xe2e8f0), rgb(0x94a3b8))
        } else if active {
            (rgb(0x0369a1), rgb(0x0369a1), rgb(0xffffff))
        } else {
            (rgb(0x0284c7), rgb(0x0284c7), rgb(0xffffff))
        };

        div()
            .id(id)
            .w(px(36.0))
            .h(px(34.0))
            .flex_shrink_0()
            .flex()
            .items_center()
            .justify_center()
            .rounded_md()
            .border_1()
            .border_color(border)
            .bg(bg)
            .when(!disabled, |el| {
                el.cursor_pointer().hover(|s| s.bg(rgb(0x0369a1)).border_color(rgb(0x0369a1)))
            })
            .child(svg().path(svg_path).size(px(16.0)).text_color(icon_color))
    }

    fn render_dsp_row(
        label: &'static str,
        controls: gpui::Div,
    ) -> gpui::Div {
        div()
            .w_full()
            .min_w_0()
            .flex_shrink_0()
            .flex()
            .flex_row()
            .items_start()
            .gap_2()
            .pt_2()
            .border_t_1()
            .border_color(rgb(0xf1f5f9))
            .child(
                div()
                    .w(px(82.0))
                    .pt_1()
                    .flex_shrink_0()
                    .text_xs()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(0x64748b))
                    .child(label),
            )
            .child(
                controls
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_row()
                    .flex_wrap()
                    .items_center()
                    .gap_1p5(),
            )
    }

    fn queue_scrollbar_metrics(&self) -> (f32, f32, f32, f32, f32) {
        let bounds = self.queue_scroll_handle.bounds();
        let track_top = f32::from(bounds.origin.y);
        let vp_h = f32::from(bounds.size.height).max(1.0);
        let max_y = f32::from(self.queue_scroll_handle.max_offset().height).max(0.0);
        let content_h = (vp_h + max_y).max(1.0);
        let thumb_h = ((vp_h / content_h) * vp_h).clamp(28.0, vp_h);
        let scroll_y = (-f32::from(self.queue_scroll_handle.offset().y)).clamp(0.0, max_y);
        let thumb_top = if max_y > 0.0 {
            (scroll_y / max_y) * (vp_h - thumb_h)
        } else {
            0.0
        };
        (track_top, vp_h, max_y, thumb_h, thumb_top)
    }

    fn start_queue_scrollbar_drag(&mut self, pointer_y: f32) {
        let (track_top, vp_h, max_y, thumb_h, thumb_top) = self.queue_scrollbar_metrics();
        if max_y <= 0.0 {
            return;
        }
        let rel_y = pointer_y - track_top;
        let current_scroll = (-f32::from(self.queue_scroll_handle.offset().y)).clamp(0.0, max_y);
        if rel_y >= thumb_top && rel_y <= thumb_top + thumb_h {
            self.queue_scrollbar_drag_start_y = pointer_y;
            self.queue_scrollbar_drag_start_scroll = current_scroll;
        } else {
            let scrollable_track = (vp_h - thumb_h).max(1.0);
            let target_thumb_top = (rel_y - thumb_h * 0.5).clamp(0.0, scrollable_track);
            let new_scroll = (target_thumb_top / scrollable_track) * max_y;
            self.queue_scroll_handle
                .set_offset(point(px(0.0), px(-new_scroll)));
            self.queue_scrollbar_drag_start_y = pointer_y;
            self.queue_scrollbar_drag_start_scroll = new_scroll;
        }
        self.queue_scrollbar_dragging = true;
    }

    fn drag_queue_scrollbar_to(&self, pointer_y: f32) {
        let (_track_top, vp_h, max_y, thumb_h, _thumb_top) = self.queue_scrollbar_metrics();
        if max_y <= 0.0 {
            return;
        }
        let scrollable_track = (vp_h - thumb_h).max(1.0);
        let delta_y = pointer_y - self.queue_scrollbar_drag_start_y;
        let new_scroll = (self.queue_scrollbar_drag_start_scroll
            + (delta_y / scrollable_track) * max_y)
            .clamp(0.0, max_y);
        self.queue_scroll_handle
            .set_offset(point(px(0.0), px(-new_scroll)));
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

        let source_kind_label = if self.is_spotify_capture_active() {
            "SPOTIFY CONNECT".to_string()
        } else {
            snap.source_kind.clone()
        };

        let input_stage_text: SharedString = if snap.input_rate > 0 {
            if !snap.file_name.is_empty() && snap.file_name != "尚未載入音檔" {
                format!("{} @ {}", snap.file_name, Self::format_rate_khz(snap.input_rate))
            } else {
                format!(
                    "{} @ {}",
                    source_kind_label,
                    Self::format_rate_khz(snap.input_rate)
                )
            }
        } else if snap.has_source
            && !snap.file_name.is_empty()
            && snap.file_name != "尚未載入音檔"
        {
            format!("{}：{}", source_kind_label, snap.file_name)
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
            let mut rx_names = Vec::new();
            if snap.airplay_rx_enabled {
                rx_names.push("AirPlay");
            }
            if snap.dlna_rx_enabled {
                rx_names.push("DLNA");
            }
            if snap.openhome_rx_enabled {
                rx_names.push("OpenHome");
            }
            if snap.spotify_rx_enabled {
                rx_names.push("Spotify");
            }
            if rx_names.is_empty() {
                "—".to_string()
            } else {
                format!("{} 接收待命", rx_names.join(" · "))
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
                    if self.ai_restore_model.uses_universr() {
                        format!(
                            "AI: {} ({}步) | 原音 (1x)",
                            self.ai_restore_model.label(),
                            self.universr_steps
                        )
                        .into()
                    } else {
                        format!("AI: {} | 原音 (1x)", self.ai_restore_model.label()).into()
                    }
                } else {
                    "直出 Bypass (1x 原音)".to_string().into()
                }
            } else {
                let ai_tag = if self.ai_restore_enabled {
                    if self.ai_restore_model.uses_universr() {
                        format!(
                            " | AI: {} ({}步)",
                            self.ai_restore_model.label(),
                            self.universr_steps
                        )
                    } else {
                        format!(" | AI: {}", self.ai_restore_model.label())
                    }
                } else {
                    String::new()
                };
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
                    .map(|d| d.display_name())
                    .unwrap_or_else(|| "未選擇裝置".to_string());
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
            OutputMode::Asio => {
                let selected_asio_name = self
                    .asio_devices
                    .iter()
                    .find(|d| d.id.eq_ignore_ascii_case(&self.selected_asio_id))
                    .map(|d| d.name.as_str())
                    .unwrap_or("未選擇裝置");
                if snap.dsd_rate > 0 && self.target_format.is_native_dsd() {
                    format!(
                        "ASIO ({}) @ {} (Native DSD)",
                        selected_asio_name,
                        Self::format_rate_khz(snap.stream_rate)
                    )
                    .into()
                } else if snap.dsd_rate > 0 {
                    format!(
                        "ASIO ({}) @ DSD ({} DoP)",
                        selected_asio_name,
                        Self::format_rate_khz(snap.stream_rate)
                    )
                    .into()
                } else if snap.stream_rate > 0 {
                    format!(
                        "ASIO ({}) @ {}",
                        selected_asio_name,
                        Self::format_rate_khz(snap.stream_rate)
                    )
                    .into()
                } else {
                    format!("ASIO：{}", selected_asio_name).into()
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
        let native_dsd_local_notice =
            matches!(self.output_mode, OutputMode::WasapiExclusive | OutputMode::WasapiShared)
                && self.dsp_enabled
                && self.target_format.is_native_dsd();
        let dlna_dsd_undeclared_notice = self.output_mode == OutputMode::DlnaRenderer
            && self.dsp_enabled
            && self.target_format.is_native_dsd()
            && selected_dlna.as_ref().is_some_and(|d| !d.supports_dsd);

        let active_lyric: Option<(String, Option<String>)> = if matches!(
            snap.status,
            PlaybackStatus::Playing | PlaybackStatus::Paused
        ) {
            lyrics::current_and_next_lyric(&self.lyrics_lines, snap.position_sec)
                .map(|(cur, next)| (cur.to_string(), next.map(|s| s.to_string())))
        } else {
            None
        };
        let has_active_lyric = active_lyric.is_some();

        let total_secs = snap.position_sec.max(0.0).floor() as u64;
        let mins = total_secs / 60;
        let secs = total_secs % 60;
        let pos_text: SharedString = format!("{:02}:{:02}", mins, secs).into();
        let active_playing = matches!(
            snap.status,
            PlaybackStatus::Playing | PlaybackStatus::Decoding
        );
        let is_bit_perfect_active = active_playing && !self.dsp_enabled;
        let vol_effective_pct = if self.muted { 0 } else { self.volume_pct };

        let stream_port = self.engine.stream_port();

        div()
            .id("root-workspace")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _, cx| {
                let key = ev.keystroke.key.as_str();
                let mods = &ev.keystroke.modifiers;
                if this.show_spotify_dialog {
                    if key == "escape" {
                        this.show_spotify_dialog = false;
                        this.spotify_key_input_focused = false;
                        cx.notify();
                    } else if this.spotify_key_input_focused {
                        if (mods.control || mods.platform) && key.eq_ignore_ascii_case("v") {
                            if let Some(text) =
                                cx.read_from_clipboard().and_then(|item| item.text())
                            {
                                let clean: String =
                                    text.chars().filter(|c| !c.is_control()).collect();
                                this.spotify_api_key.push_str(clean.trim());
                                this.persist_settings();
                                cx.notify();
                            }
                        } else if key == "backspace" {
                            this.spotify_api_key.pop();
                            this.persist_settings();
                            cx.notify();
                        } else if key == "enter" {
                            if !this.snapshot.spotify_rx_enabled {
                                this.toggle_spotify_from_dialog(cx);
                            }
                        } else if !mods.control && !mods.alt && !mods.platform {
                            if let Some(ch) = ev.keystroke.key_char.as_deref() {
                                let clean: String =
                                    ch.chars().filter(|c| !c.is_control()).collect();
                                if !clean.is_empty() {
                                    this.spotify_api_key.push_str(&clean);
                                    this.persist_settings();
                                    cx.notify();
                                }
                            }
                        }
                    }
                    return;
                }
                if key == "space" && !mods.control && !mods.alt && !mods.shift && !mods.platform {
                    let is_active = matches!(
                        this.snapshot.status,
                        PlaybackStatus::Playing | PlaybackStatus::Paused | PlaybackStatus::Decoding
                    );
                    if is_active {
                        this.engine.toggle_pause();
                        this.snapshot = this.engine.snapshot();
                        cx.notify();
                    } else if let Some(proc_dev) = this.selected_capture_process() {
                        this.start_capture_device(&proc_dev, cx);
                    } else if this.snapshot.has_source
                        || this.loaded_file.is_some()
                        || !this.play_queue.is_empty()
                    {
                        if this.loaded_file.is_none() && !this.play_queue.is_empty() {
                            this.play_queue_index(0, cx);
                        } else if let Some(routing) = this.build_routing() {
                            this.engine.play_or_replay_active(routing);
                            this.snapshot = this.engine.snapshot();
                            cx.notify();
                        } else {
                            this.start_loaded_file(cx);
                        }
                    }
                } else if key.eq_ignore_ascii_case("m") && !mods.control && !mods.alt && !mods.platform {
                    this.toggle_mute(cx);
                } else if mods.control && key == "left" {
                    this.play_prev_in_queue(cx);
                } else if mods.control && key == "right" {
                    this.play_next_in_queue(cx);
                }
            }))
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(0xf8fafc))
            .text_color(rgb(0x0f172a))
            .p_4()
            .gap_3()
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .flex_col()
                    .gap_3()
                    // Top Header (Title / Status / Receiver Controls)
                    .child(
                        div()
                    .w_full()
                    .flex_shrink_0()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_4()
                    .py_2p5()
                    .rounded_xl()
                    .bg(rgb(0xffffff))
                    .border_1()
                    .border_color(rgb(0xe2e8f0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2p5()
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .text_xl()
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(0x0f172a))
                                    .child("rooUpscaler"),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .text_sm()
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
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(status_fg)
                                    .child(snap.status.label()),
                            )
                            .when_some(self.last_cpu_pct, |d, cpu_pct| {
                                d.child(
                                    div()
                                        .flex_shrink_0()
                                        .px_2()
                                        .py_0p5()
                                        .rounded_sm()
                                        .bg(rgb(0xf1f5f9))
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(rgb(0x475569))
                                        .child(format!("CPU {}%", cpu_pct)),
                                )
                            })
                            .when(
                                matches!(
                                    snap.status,
                                    PlaybackStatus::Playing | PlaybackStatus::Decoding
                                ) && snap.ai_active,
                                |d| {
                                    d.child(
                                        div()
                                            .flex_shrink_0()
                                            .px_2()
                                            .py_0p5()
                                            .rounded_sm()
                                            .bg(rgb(0xe0f2fe))
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::MEDIUM)
                                            .text_color(rgb(0x0284c7))
                                            .child("AI"),
                                    )
                                },
                            )
                            .when(
                                matches!(
                                    snap.status,
                                    PlaybackStatus::Playing | PlaybackStatus::Decoding
                                ) && snap.ai_active
                                    && matches!(snap.ai_backend.as_str(), "CUDA" | "DirectML"),
                                |d| {
                                    let is_cuda = snap.ai_backend == "CUDA";
                                    let (bg_hex, fg_hex) = if is_cuda {
                                        (0xdcfce7, 0x15803d)
                                    } else {
                                        (0xe0f2fe, 0x0369a1)
                                    };
                                    d.child(
                                        div()
                                            .flex_shrink_0()
                                            .px_2()
                                            .py_0p5()
                                            .rounded_sm()
                                            .bg(rgb(bg_hex))
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::MEDIUM)
                                            .text_color(rgb(fg_hex))
                                            .child(snap.ai_backend.clone()),
                                    )
                                },
                            )
                            .when(
                                matches!(
                                    snap.status,
                                    PlaybackStatus::Playing | PlaybackStatus::Decoding
                                ) && snap.gpu_active,
                                |d| {
                                    let gpu_label = match self.last_gpu_pct {
                                        Some(pct) => format!("GPU {}%", pct),
                                        None => "GPU".to_string(),
                                    };
                                    d.child(
                                        div()
                                            .flex_shrink_0()
                                            .px_2()
                                            .py_0p5()
                                            .rounded_sm()
                                            .bg(rgb(0xeef2ff))
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::MEDIUM)
                                            .text_color(rgb(0x4338ca))
                                            .child(gpu_label),
                                    )
                                },
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .flex_shrink_0()
                            .child({
                                let upd = self.update_state.lock().unwrap().clone();
                                let (lbl, active, disabled, click_url) = match upd {
                                    UpdateCheckState::Idle => {
                                        ("檢查更新".to_string(), false, false, None)
                                    }
                                    UpdateCheckState::Checking => {
                                        ("檢查中...".to_string(), false, true, None)
                                    }
                                    UpdateCheckState::UpToDate => {
                                        ("已是最新版".to_string(), false, false, None)
                                    }
                                    UpdateCheckState::Failed => {
                                        ("檢查失敗".to_string(), false, false, None)
                                    }
                                    UpdateCheckState::Available {
                                        latest_tag,
                                        release_url,
                                    } => (
                                        format!("下載新版 {}", latest_tag),
                                        true,
                                        false,
                                        Some(release_url),
                                    ),
                                };
                                Self::render_pill_button("btn-check-update", lbl, active, disabled)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        if let Some(ref url) = click_url {
                                            open_release_page(url);
                                        } else {
                                            this.start_check_update(false, cx);
                                        }
                                    }))
                            })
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
                                    "btn-openhome-rx",
                                    "OpenHome 接收",
                                    snap.openhome_rx_enabled,
                                    false,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let next = !this.snapshot.openhome_rx_enabled;
                                    this.engine.set_openhome_receiver_enabled(next);
                                    this.snapshot = this.engine.snapshot();
                                    this.persist_settings();
                                    cx.notify();
                                })),
                            )
                            .child(
                                Self::render_pill_button(
                                    "btn-spotify-rx",
                                    "SPOTIFY CONNECT",
                                    snap.spotify_rx_enabled,
                                    false,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.open_spotify_dialog(cx);
                                })),
                            )
                            .when(snap.airplay_rx_enabled, |d| {
                                d.child(
                                    Self::render_pill_button(
                                        "btn-airplay-fixed-vol",
                                        "固定音量",
                                        snap.airplay_fixed_volume,
                                        false,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        let next = !this.snapshot.airplay_fixed_volume;
                                        this.engine.set_airplay_fixed_volume(next);
                                        this.snapshot = this.engine.snapshot();
                                        if next {
                                            this.volume_pct = 100;
                                        }
                                        this.persist_settings();
                                        cx.notify();
                                    })),
                                )
                            })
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
            // Signal Path Banner (Audiophile Telemetry Bar)
            .child(
                div()
                    .w_full()
                    .flex_shrink_0()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_2p5()
                    .px_3p5()
                    .py_2()
                    .rounded_xl()
                    .bg(rgb(0xffffff))
                    .border_1()
                    .border_color(rgb(0xe2e8f0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .flex_shrink_0()
                                    .min_w_0()
                                    .px_1()
                                    .py_0p5()
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap_1p5()
                                            .when(active_playing, |d| {
                                                d.child(div().w(px(6.0)).h(px(6.0)).rounded_full().bg(rgb(0x0284c7)))
                                            })
                                            .child(
                                                div()
                                                    .whitespace_nowrap()
                                                    .text_xs()
                                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                                    .text_color(rgb(0x0284c7))
                                                    .child("1. 輸入來源"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .min_w_0()
                                            .whitespace_nowrap()
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0x0f172a))
                                            .child(input_stage_text),
                                    ),
                            )
                            .child(div().flex_shrink_0().text_base().text_color(rgb(0x94a3b8)).child("→"))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .flex_shrink_0()
                                    .min_w_0()
                                    .px_1()
                                    .py_0p5()
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap_1p5()
                                            .when(active_playing, |d| {
                                                d.child(div().w(px(6.0)).h(px(6.0)).rounded_full().bg(rgb(0x0284c7)))
                                            })
                                            .child(
                                                div()
                                                    .whitespace_nowrap()
                                                    .text_xs()
                                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                                    .text_color(rgb(0x0284c7))
                                                    .child("2. DSP 升頻與調變"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .min_w_0()
                                            .whitespace_nowrap()
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0x0f172a))
                                            .child(dsp_stage_text),
                                    ),
                            )
                            .child(div().flex_shrink_0().text_base().text_color(rgb(0x94a3b8)).child("→"))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .flex_shrink_0()
                                    .min_w_0()
                                    .px_1()
                                    .py_0p5()
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap_1p5()
                                            .when(active_playing, |d| {
                                                d.child(div().w(px(6.0)).h(px(6.0)).rounded_full().bg(rgb(0x0284c7)))
                                            })
                                            .child(
                                                div()
                                                    .whitespace_nowrap()
                                                    .text_xs()
                                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                                    .text_color(rgb(0x0284c7))
                                                    .child("3. 輸出目標"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .min_w_0()
                                            .whitespace_nowrap()
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0x0f172a))
                                            .child(out_stage_text),
                                    ),
                            ),
                    )
                    .when(active_playing, |bar| {
                        bar.child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap_1p5()
                                .flex_shrink_0()
                                .when(is_bit_perfect_active, |b| {
                                    b.child(
                                        div()
                                            .px_2()
                                            .py_0p5()
                                            .rounded_sm()
                                            .bg(rgb(0xdcfce7))
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0x15803d))
                                            .child("Bit-Perfect"),
                                    )
                                })
                                .child({
                                    let low_buf = snap.buffered_ms > 0 && snap.buffered_ms < 50;
                                    div()
                                        .px_2()
                                        .py_0p5()
                                        .rounded_sm()
                                        .bg(if low_buf { rgb(0xfef3c7) } else { rgb(0xf1f5f9) })
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(if low_buf { rgb(0xb45309) } else { rgb(0x475569) })
                                        .child(format!("緩衝 {} ms", snap.buffered_ms))
                                })
                                .when(snap.underruns > 0, |b| {
                                    b.child(
                                        div()
                                            .px_2()
                                            .py_0p5()
                                            .rounded_sm()
                                            .bg(rgb(0xfee2e2))
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xb91c1c))
                                            .child(format!("Drop {}", snap.underruns)),
                                    )
                                }),
                        )
                    }),
            )
            .when(shared_dop_warning, |el| {
                el.child(
                    div()
                        .flex_shrink_0()
                        .px_4()
                        .py_1p5()
                        .rounded_lg()
                        .bg(rgb(0xfffbeb))
                        .border_1()
                        .border_color(rgb(0xf59e0b))
                        .text_xs()
                        .text_color(rgb(0x92400e))
                        .child("提示：WASAPI 共用模式經由 Windows 混音器，無法傳送 DoP DSD。請切換為「WASAPI 獨占」、「DLNA 音響」，或改選 PCM 升頻目標。"),
                )
            })
            .when(dlna_dop_warning, |el| {
                el.child(
                    div()
                        .flex_shrink_0()
                        .px_4()
                        .py_1p5()
                        .rounded_lg()
                        .bg(rgb(0xfffbeb))
                        .border_1()
                        .border_color(rgb(0xf59e0b))
                        .text_xs()
                        .text_color(rgb(0x92400e))
                        .child("提示：DLNA 音響不支援透過 audio/wav 傳送 DoP DSD（直接播放會成為沙沙雜音）；請改選 Native DSD (DSF) 或 PCM 升頻。"),
                )
            })
            .when(native_dsd_local_notice, |el| {
                el.child(
                    div()
                        .flex_shrink_0()
                        .px_4()
                        .py_1p5()
                        .rounded_lg()
                        .bg(rgb(0xfffbeb))
                        .border_1()
                        .border_color(rgb(0xf59e0b))
                        .text_xs()
                        .text_color(rgb(0x92400e))
                        .child("提示：Native DSD (DSF 位元流) 僅支援輸出至「ASIO」或「DLNA 音響」；若要使用本機 Windows WASAPI 輸出，請選擇 DSD64 (DoP) 或 PCM 升頻。"),
                )
            })
            .when(dlna_dsd_undeclared_notice, |el| {
                el.child(
                    div()
                        .flex_shrink_0()
                        .px_4()
                        .py_1p5()
                        .rounded_lg()
                        .bg(rgb(0xfffbeb))
                        .border_1()
                        .border_color(rgb(0xf59e0b))
                        .text_xs()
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
                            .w(px(300.0))
                            .h_full()
                            .min_h_0()
                            .gap_2p5()
                            .p_3()
                            .rounded_xl()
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
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap_1p5()
                                            .child(div().w(px(6.0)).h(px(6.0)).rounded_full().bg(rgb(0x0284c7)))
                                            .child(
                                                div()
                                                    .text_base()
                                                    .font_weight(gpui::FontWeight::BOLD)
                                                    .text_color(rgb(0x0f172a))
                                                    .child("輸入來源"),
                                            ),
                                    )
                                    .child(
                                        Self::render_pill_button(
                                            "btn-toggle-ext-capture",
                                            "外部音訊擷取",
                                            is_playing_or_paused
                                                && !snap.capture_device_id.is_empty(),
                                            match self.capture_tab {
                                                CaptureSourceTab::Devices => {
                                                    self.capture_devices.is_empty()
                                                }
                                                CaptureSourceTab::Processes => {
                                                    self.capture_processes.is_empty()
                                                }
                                            },
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_external_capture(cx);
                                        })),
                                    ),
                            )
                            // Segmented Control: Devices / Applications (matches Output Mode style)
                            .child(
                                div()
                                    .w_full()
                                    .p_1()
                                    .rounded_lg()
                                    .bg(rgb(0xf1f5f9))
                                    .border_1()
                                    .border_color(rgb(0xe2e8f0))
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_1()
                                    .child({
                                        let active = self.capture_tab == CaptureSourceTab::Devices;
                                        div()
                                            .id("tab-cap-devices")
                                            .flex_1()
                                            .py_1()
                                            .px_2()
                                            .rounded_md()
                                            .text_center()
                                            .whitespace_nowrap()
                                            .text_xs()
                                            .font_weight(if active {
                                                gpui::FontWeight::SEMIBOLD
                                            } else {
                                                gpui::FontWeight::MEDIUM
                                            })
                                            .border_1()
                                            .border_color(if active {
                                                rgb(0xe2e8f0)
                                            } else {
                                                rgb(0xf1f5f9)
                                            })
                                            .bg(if active {
                                                rgb(0xffffff)
                                            } else {
                                                rgb(0xf1f5f9)
                                            })
                                            .text_color(if active {
                                                rgb(0x0284c7)
                                            } else {
                                                rgb(0x475569)
                                            })
                                            .cursor_pointer()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.capture_tab = CaptureSourceTab::Devices;
                                                cx.notify();
                                            }))
                                            .child(format!("裝置 ({})", self.capture_devices.len()))
                                    })
                                    .child({
                                        let active =
                                            self.capture_tab == CaptureSourceTab::Processes;
                                        div()
                                            .id("tab-cap-processes")
                                            .flex_1()
                                            .py_1()
                                            .px_2()
                                            .rounded_md()
                                            .text_center()
                                            .whitespace_nowrap()
                                            .text_xs()
                                            .font_weight(if active {
                                                gpui::FontWeight::SEMIBOLD
                                            } else {
                                                gpui::FontWeight::MEDIUM
                                            })
                                            .border_1()
                                            .border_color(if active {
                                                rgb(0xe2e8f0)
                                            } else {
                                                rgb(0xf1f5f9)
                                            })
                                            .bg(if active {
                                                rgb(0xffffff)
                                            } else {
                                                rgb(0xf1f5f9)
                                            })
                                            .text_color(if active {
                                                rgb(0x0284c7)
                                            } else {
                                                rgb(0x475569)
                                            })
                                            .cursor_pointer()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.capture_tab = CaptureSourceTab::Processes;
                                                this.enforce_non_wasapi_output_mode();
                                                this.refresh_capture_devices(cx);
                                            }))
                                            .child(format!(
                                                "應用程式 ({})",
                                                self.capture_processes.len()
                                            ))
                                    }),
                            )
                            // Compact utility toolbar
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .justify_between()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .id("btn-mute-default-app")
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap_1p5()
                                            .px_2()
                                            .py_1()
                                            .rounded_md()
                                            .border_1()
                                            .border_color(if self.mute_default_on_app_capture {
                                                rgb(0xbae6fd)
                                            } else {
                                                rgb(0xe2e8f0)
                                            })
                                            .bg(if self.mute_default_on_app_capture {
                                                rgb(0xf0f9ff)
                                            } else {
                                                rgb(0xffffff)
                                            })
                                            .cursor_pointer()
                                            .hover(|s| s.border_color(rgb(0x38bdf8)))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                let next = !this.mute_default_on_app_capture;
                                                this.mute_default_on_app_capture = next;
                                                this.engine.set_mute_default_on_app_capture(next);
                                                this.persist_settings();
                                                cx.notify();
                                            }))
                                            .child(
                                                div()
                                                    .w(px(6.0))
                                                    .h(px(6.0))
                                                    .rounded_full()
                                                    .bg(if self.mute_default_on_app_capture {
                                                        rgb(0x0284c7)
                                                    } else {
                                                        rgb(0xcbd5e1)
                                                    }),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .font_weight(gpui::FontWeight::MEDIUM)
                                                    .text_color(
                                                        if self.mute_default_on_app_capture {
                                                            rgb(0x0369a1)
                                                        } else {
                                                            rgb(0x64748b)
                                                        },
                                                    )
                                                    .child("預設裝置靜音"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("btn-refresh-capture")
                                            .px_2()
                                            .py_1()
                                            .rounded_md()
                                            .border_1()
                                            .border_color(rgb(0xe2e8f0))
                                            .bg(rgb(0xffffff))
                                            .text_xs()
                                            .font_weight(gpui::FontWeight::MEDIUM)
                                            .text_color(rgb(0x475569))
                                            .cursor_pointer()
                                            .hover(|s| {
                                                s.bg(rgb(0xf8fafc))
                                                    .border_color(rgb(0x94a3b8))
                                                    .text_color(rgb(0x0f172a))
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.refresh_capture_devices(cx);
                                            }))
                                            .child("重新掃描"),
                                    ),
                            )
                            .child({
                                let active_items = match self.capture_tab {
                                    CaptureSourceTab::Devices => &self.capture_devices,
                                    CaptureSourceTab::Processes => &self.capture_processes,
                                };
                                let empty_text = match self.capture_tab {
                                    CaptureSourceTab::Devices => "未偵測到輸入擷取裝置",
                                    CaptureSourceTab::Processes => "未偵測到可擷取應用程式",
                                };
                                div()
                                    .id("capture-device-list")
                                    .flex()
                                    .flex_col()
                                    .flex_1()
                                    .min_h_0()
                                    .overflow_y_scroll()
                                    .gap_1p5()
                                    .when(active_items.is_empty(), |el| {
                                        el.child(
                                            div()
                                                .p_3()
                                                .rounded_lg()
                                                .bg(rgb(0xf8fafc))
                                                .border_1()
                                                .border_color(rgb(0xe2e8f0))
                                                .text_sm()
                                                .text_color(rgb(0x64748b))
                                                .child(empty_text),
                                        )
                                    })
                                    .children({
                                        let has_active_cap_in_list = is_playing_or_paused
                                            && active_items
                                                .iter()
                                                .any(|d| d.id == snap.capture_device_id);
                                        active_items.iter().enumerate().map(
                                        |(idx, dev)| {
                                            let is_active_cap = is_playing_or_paused
                                                && snap.capture_device_id == dev.id;
                                            let is_sel = dev.id == self.selected_capture_id;
                                            let highlighted = if has_active_cap_in_list {
                                                is_active_cap
                                            } else {
                                                is_sel
                                            };
                                            let dev_clone = dev.clone();
                                            let proc_pid = parse_process_loopback_pid(&dev.id);
                                            let is_vb = dev
                                                .name
                                                .to_ascii_lowercase()
                                                .contains("cable")
                                                || dev
                                                    .name
                                                    .to_ascii_lowercase()
                                                    .contains("vb-audio");
                                            let title_str = if proc_pid.is_some() {
                                                if dev.is_default {
                                                    format!("★ {}", dev.name)
                                                } else {
                                                    dev.name.clone()
                                                }
                                            } else if (dev.is_default && !dev.is_loopback) || is_vb {
                                                format!("★ {}", dev.name)
                                            } else {
                                                dev.name.clone()
                                            };
                                            let badge_text = if is_active_cap {
                                                "擷取中"
                                            } else if proc_pid.is_some() {
                                                if dev.is_default {
                                                    "音訊中"
                                                } else {
                                                    "App"
                                                }
                                            } else {
                                                "Loopback"
                                            };
                                            let subtitle_text = if let Some(pid) = proc_pid {
                                                format!(
                                                    "PID {} · {} Hz / {}ch / {}-bit",
                                                    pid, dev.sample_rate, dev.channels, dev.bits
                                                )
                                            } else {
                                                format!(
                                                    "{} Hz / {}ch / {}-bit",
                                                    dev.sample_rate, dev.channels, dev.bits
                                                )
                                            };

                                            div()
                                                .id(SharedString::from(format!("cap-{}", idx)))
                                                .flex()
                                                .flex_row()
                                                .items_center()
                                                .gap_2()
                                                .p_2()
                                                .rounded_lg()
                                                .border_1()
                                                .border_color(if highlighted {
                                                    rgb(0x7dd3fc)
                                                } else {
                                                    rgb(0xe2e8f0)
                                                })
                                                .bg(if highlighted {
                                                    rgb(0xf0f9ff)
                                                } else {
                                                    rgb(0xffffff)
                                                })
                                                .cursor_pointer()
                                                .hover(|s| s.bg(rgb(0xf8fafc)).border_color(rgb(0x38bdf8)))
                                                .child(
                                                    div()
                                                        .w(px(3.0))
                                                        .h(px(28.0))
                                                        .flex_shrink_0()
                                                        .rounded_full()
                                                        .bg(if highlighted {
                                                            rgb(0x0284c7)
                                                        } else {
                                                            rgb(0xe2e8f0)
                                                        }),
                                                )
                                                .child(
                                                    div()
                                                        .flex_1()
                                                        .min_w_0()
                                                        .flex()
                                                        .flex_col()
                                                        .gap_0p5()
                                                        .child(
                                                            div()
                                                                .flex()
                                                                .flex_row()
                                                                .items_center()
                                                                .justify_between()
                                                                .gap_1p5()
                                                                .child(
                                                                    div()
                                                                        .flex_1()
                                                                        .min_w_0()
                                                                        .overflow_hidden()
                                                                        .whitespace_nowrap()
                                                                        .text_sm()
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
                                                                                .flex_shrink_0()
                                                                                .px_1p5()
                                                                                .py_0p5()
                                                                                .rounded_sm()
                                                                                .bg(if is_active_cap {
                                                                                    rgb(0xdcfce7)
                                                                                } else {
                                                                                    rgb(0xf1f5f9)
                                                                                })
                                                                                .text_xs()
                                                                                .font_weight(gpui::FontWeight::MEDIUM)
                                                                                .text_color(if is_active_cap {
                                                                                    rgb(0x15803d)
                                                                                } else {
                                                                                    rgb(0x475569)
                                                                                })
                                                                                .child(badge_text),
                                                                        )
                                                                    },
                                                                ),
                                                        )
                                                        .child(
                                                            div()
                                                                .text_xs()
                                                                .text_color(rgb(0x64748b))
                                                                .child(subtitle_text),
                                                        ),
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if parse_process_loopback_pid(&dev_clone.id)
                                                        .is_some()
                                                    {
                                                        let is_capturing_now = matches!(
                                                            this.snapshot.status,
                                                            PlaybackStatus::Playing
                                                                | PlaybackStatus::Decoding
                                                                | PlaybackStatus::Paused
                                                        ) && !this
                                                            .snapshot
                                                            .capture_device_id
                                                            .is_empty();
                                                        if is_capturing_now
                                                            && this.snapshot.capture_device_id
                                                                != dev_clone.id
                                                        {
                                                            this.start_capture_device(
                                                                &dev_clone, cx,
                                                            );
                                                        } else {
                                                            this.selected_capture_id =
                                                                dev_clone.id.clone();
                                                            this.persist_settings();
                                                            cx.notify();
                                                        }
                                                    } else {
                                                        this.start_capture_device(&dev_clone, cx);
                                                    }
                                                }))
                                        },
                                    ).collect::<Vec<_>>()})
                            }),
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
                            .gap_2()
                            .p_3p5()
                            .rounded_xl()
                            .bg(rgb(0xffffff))
                            .border_1()
                            .border_color(rgb(0xe2e8f0))
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .flex_row()
                                    .justify_between()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap_1p5()
                                            .child(div().w(px(6.0)).h(px(6.0)).rounded_full().bg(rgb(0x0284c7)))
                                            .child(
                                                div()
                                                    .text_base()
                                                    .font_weight(gpui::FontWeight::BOLD)
                                                    .text_color(rgb(0x0f172a))
                                                    .child("DSP 升頻與調變"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap_1p5()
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
                            .child(Self::render_dsp_row(
                                "目標格式",
                                div().children(TargetFormat::ALL.into_iter().enumerate().map(
                                    |(i, fmt)| {
                                        let blocked_by_trellis = self.dsd_order == 79
                                            && fmt == TargetFormat::Dsd512Native;
                                        let is_disabled = (!self.dsp_enabled
                                            && fmt != TargetFormat::Native)
                                            || blocked_by_trellis;
                                        Self::render_pill_button(
                                            SharedString::from(format!("fmt-{}", i)),
                                            fmt.label(),
                                            self.target_format == fmt,
                                            is_disabled,
                                        )
                                        .when(!blocked_by_trellis, |btn| {
                                            btn.on_click(cx.listener(move |this, _, _, cx| {
                                                this.target_format = fmt;
                                                if fmt != TargetFormat::Native {
                                                    this.dsp_enabled = true;
                                                }
                                                this.restart_if_active(cx);
                                            }))
                                        })
                                    },
                                )),
                            ))
                            .child(Self::render_dsp_row(
                                "升頻濾波器",
                                div().children(self.filters.iter().enumerate().map(|(idx, f)| {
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
                            ))
                            .child(Self::render_dsp_row(
                                "Headroom",
                                div()
                                    .children([0.0f64, -1.5, -3.0, -6.0].into_iter().enumerate().map(
                                        |(i, db)| {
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
                                        },
                                    ))
                                    .child(
                                        Self::render_pill_button(
                                            "btn-adaptive-headroom",
                                            "智慧餘裕",
                                            self.adaptive_headroom,
                                            !self.dsp_enabled,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.adaptive_headroom = !this.adaptive_headroom;
                                            this.restart_if_active(cx);
                                        })),
                                    ),
                            ))
                            .child(Self::render_dsp_row(
                                "DSD 調變器",
                                div().children(
                                    [
                                        (5u8, "5階"),
                                        (7u8, "7階"),
                                        (50u8, "ASDM5EC"),
                                        (55u8, "ASDM5EC-super 512+fs"),
                                        (78u8, "ASDM7EC-ul"),
                                        (70u8, "ASDM7EC"),
                                        (75u8, "ASDM7EC-super 512+fs"),
                                        (79u8, "Trellis7-M8"),
                                    ]
                                    .into_iter()
                                    .map(|(ord, lbl)| {
                                        let dsd_active =
                                            self.dsp_enabled && self.target_format.is_dsd();
                                        Self::render_pill_button(
                                            SharedString::from(format!("ord-{}", ord)),
                                            lbl,
                                            self.dsd_order == ord,
                                            !dsd_active,
                                        )
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.dsd_order = ord;
                                            if ord == 79
                                                && this.target_format == TargetFormat::Dsd512Native
                                            {
                                                this.target_format = TargetFormat::Dsd256Native;
                                            }
                                            this.restart_if_active(cx);
                                        }))
                                    }),
                                ),
                            ))
                            .child(Self::render_dsp_row(
                                "量化抖動",
                                div().children(
                                    [
                                        DitherType::Gauss,
                                        DitherType::Tpdf,
                                        DitherType::HpTpdf,
                                        DitherType::NoiseShaped,
                                        DitherType::None,
                                    ]
                                    .into_iter()
                                    .enumerate()
                                    .map(|(i, dt)| {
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
                                    }),
                                ),
                            ))
                            .child(Self::render_dsp_row(
                                "校正",
                                div()
                                    .children(
                                        [
                                            ("off", "關閉"),
                                            ("bass", "低頻 +2dB"),
                                            ("vocal", "人聲 +1.5dB"),
                                            ("air", "高頻延伸"),
                                        ]
                                        .into_iter()
                                        .enumerate()
                                        .map(|(i, (id, lbl))| {
                                            Self::render_pill_button(
                                                SharedString::from(format!("peq-{}", i)),
                                                lbl,
                                                self.peq_preset == id,
                                                !self.dsp_enabled,
                                            )
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.peq_preset = id.to_string();
                                                this.restart_if_active(cx);
                                            }))
                                        }),
                                    )
                                    .child({
                                        let ir_lbl = self
                                            .convolution_ir_path
                                            .as_deref()
                                            .and_then(|p| Path::new(p).file_stem()?.to_str())
                                            .map(|stem| format!("IR: {}", stem))
                                            .unwrap_or_else(|| "載入 IR".to_string());
                                        Self::render_pill_button(
                                            "btn-load-ir",
                                            ir_lbl,
                                            self.convolution_ir_path.is_some(),
                                            !self.dsp_enabled,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.open_convolution_ir_dialog(cx);
                                        }))
                                    })
                                    .when(self.convolution_ir_path.is_some(), |d| {
                                        d.child(
                                            Self::render_pill_button(
                                                "btn-clear-ir",
                                                "清除 IR",
                                                false,
                                                !self.dsp_enabled,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.convolution_ir_path = None;
                                                this.restart_if_active(cx);
                                            })),
                                        )
                                    }),
                            ))
                            .when(self.ai_restore_enabled, |panel| {
                                panel
                                    .child(Self::render_dsp_row(
                                        "AI 修復模型",
                                        div()
                                            .children(AiRestoreModel::ALL.into_iter().enumerate().map(
                                                |(i, m)| {
                                                    let avail = is_ai_model_available(m);
                                                    Self::render_pill_button(
                                                        SharedString::from(format!("aimod-{}", i)),
                                                        m.label(),
                                                        self.ai_restore_model == m,
                                                        !self.dsp_enabled || !avail,
                                                    )
                                                    .on_click(cx.listener(move |this, _, _, cx| {
                                                        if !this.dsp_enabled
                                                            || !is_ai_model_available(m)
                                                        {
                                                            return;
                                                        }
                                                        this.ai_restore_model = m;
                                                        this.restart_if_active(cx);
                                                    }))
                                                },
                                            ))
                                            .child({
                                                let dl_st =
                                                    self.model_dl_state.lock().unwrap().clone();
                                                let any_missing = AiRestoreModel::ALL
                                                    .into_iter()
                                                    .any(|m| !is_ai_model_available(m));
                                                let (lbl, active, disabled) = if dl_st.downloading {
                                                    (
                                                        format!("下載中 {}%", dl_st.progress_pct),
                                                        true,
                                                        true,
                                                    )
                                                } else if any_missing {
                                                    ("下載模型".to_string(), false, false)
                                                } else {
                                                    ("模型已下載".to_string(), false, true)
                                                };
                                                Self::render_pill_button(
                                                    "btn-download-models",
                                                    lbl,
                                                    active,
                                                    disabled,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if !dl_st.downloading && any_missing {
                                                        this.start_download_missing_models(cx);
                                                    }
                                                }))
                                            })
                                            .child({
                                                let cuda_dl_st =
                                                    self.cuda_dl_state.lock().unwrap().clone();
                                                let cuda_ready = is_cuda_runtime_available();
                                                let (lbl, active, disabled) =
                                                    if cuda_dl_st.downloading {
                                                        (
                                                            format!(
                                                                "CUDA 下載中 {}%",
                                                                cuda_dl_st.progress_pct
                                                            ),
                                                            true,
                                                            true,
                                                        )
                                                    } else if !cuda_ready {
                                                        ("下載 CUDA".to_string(), false, false)
                                                    } else {
                                                        ("CUDA 已就緒".to_string(), false, true)
                                                    };
                                                Self::render_pill_button(
                                                    "btn-download-cuda",
                                                    lbl,
                                                    active,
                                                    disabled,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if !cuda_dl_st.downloading && !cuda_ready {
                                                        this.start_download_cuda_runtime(cx);
                                                    }
                                                }))
                                            })
                                            .child({
                                                let cuda_usable = is_cuda_execution_available();
                                                Self::render_pill_button(
                                                    "btn-ai-cuda-toggle",
                                                    "CUDA 運算",
                                                    self.ai_use_cuda && cuda_usable,
                                                    !self.dsp_enabled || !cuda_usable,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if !this.dsp_enabled
                                                        || !is_cuda_execution_available()
                                                    {
                                                        return;
                                                    }
                                                    this.ai_use_cuda = !this.ai_use_cuda;
                                                    this.restart_if_active(cx);
                                                }))
                                            })
                                            .children([2u8, 4].into_iter().map(|st| {
                                                let enabled = self.dsp_enabled
                                                    && self.ai_restore_model.uses_universr();
                                                Self::render_pill_button(
                                                    SharedString::from(format!("uvstep-{}", st)),
                                                    format!("{} 步", st),
                                                    self.universr_steps == st,
                                                    !enabled,
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if !this.dsp_enabled
                                                        || !this.ai_restore_model.uses_universr()
                                                    {
                                                        return;
                                                    }
                                                    this.universr_steps = st;
                                                    this.restart_if_active(cx);
                                                }))
                                            })),
                                    ))
                                    .child(
                                        div()
                                            .w_full()
                                            .min_w_0()
                                            .pl(px(90.0))
                                            .overflow_hidden()
                                            .text_xs()
                                            .text_color(rgb(0x64748b))
                                            .child(format!(
                                                "模型路徑: {}",
                                                ai_model_path_display(self.ai_restore_model)
                                            )),
                                    )
                            }),
                    )
                    // Right Column: Output Mode & Devices (WASAPI / DLNA)
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .w(px(340.0))
                            .h_full()
                            .min_h_0()
                            .gap_2p5()
                            .p_3()
                            .rounded_xl()
                            .bg(rgb(0xffffff))
                            .border_1()
                            .border_color(rgb(0xe2e8f0))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_1p5()
                                    .child(div().w(px(6.0)).h(px(6.0)).rounded_full().bg(rgb(0x0284c7)))
                                    .child(
                                        div()
                                            .text_base()
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(rgb(0x0f172a))
                                            .child("音訊輸出"),
                                    ),
                            )
                            // Segmented Control Output Mode Switcher
                            .child(
                                div()
                                    .w_full()
                                    .p_1()
                                    .rounded_lg()
                                    .bg(rgb(0xf1f5f9))
                                    .border_1()
                                    .border_color(rgb(0xe2e8f0))
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_1()
                                    .children([
                                        ("mode-exclusive", "WASAPI 獨占", OutputMode::WasapiExclusive),
                                        ("mode-shared", "WASAPI 共用", OutputMode::WasapiShared),
                                        ("mode-asio", "ASIO", OutputMode::Asio),
                                        ("mode-dlna", "DLNA 音響", OutputMode::DlnaRenderer),
                                    ].into_iter().map(|(id, lbl, mode)| {
                                        let active = self.output_mode == mode;
                                        let disabled = self.is_wasapi_disallowed()
                                            && matches!(
                                                mode,
                                                OutputMode::WasapiExclusive
                                                    | OutputMode::WasapiShared
                                            );
                                        div()
                                            .id(id)
                                            .flex_1()
                                            .py_1()
                                            .px_1p5()
                                            .rounded_md()
                                            .text_center()
                                            .whitespace_nowrap()
                                            .text_xs()
                                            .font_weight(if active && !disabled {
                                                gpui::FontWeight::SEMIBOLD
                                            } else {
                                                gpui::FontWeight::MEDIUM
                                            })
                                            .border_1()
                                            .border_color(if active && !disabled {
                                                rgb(0xe2e8f0)
                                            } else {
                                                rgb(0xf1f5f9)
                                            })
                                            .bg(if active && !disabled {
                                                rgb(0xffffff)
                                            } else {
                                                rgb(0xf1f5f9)
                                            })
                                            .text_color(if disabled {
                                                rgb(0x94a3b8)
                                            } else if active {
                                                rgb(0x0284c7)
                                            } else {
                                                rgb(0x475569)
                                            })
                                            .when(disabled, |d| d.opacity(0.55))
                                            .when(!disabled, |d| {
                                                d.cursor_pointer()
                                                    .hover(move |s| {
                                                        if active {
                                                            s
                                                        } else {
                                                            s.bg(rgb(0xe2e8f0))
                                                                .text_color(rgb(0x0f172a))
                                                        }
                                                    })
                                                    .on_click(cx.listener(move |this, _, _, cx| {
                                                        this.output_mode = mode;
                                                        match mode {
                                                            OutputMode::Asio => {
                                                                this.refresh_devices(cx)
                                                            }
                                                            OutputMode::DlnaRenderer => {
                                                                if this.dlna_devices.is_empty()
                                                                    && !this.dlna_scanning
                                                                {
                                                                    this.scan_dlna(cx);
                                                                }
                                                            }
                                                            _ => {}
                                                        }
                                                        this.restart_if_active(cx);
                                                    }))
                                            })
                                            .child(lbl)
                                    })),
                            )
                            // Fine Volume Control Row
                            .child(
                                div()
                                    .w_full()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap_1p5()
                                    .child(
                                        Self::render_pill_button(
                                            "btn-mute",
                                            "靜音",
                                            self.muted || self.volume_pct == 0,
                                            false,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_mute(cx);
                                        })),
                                    )
                                    .child(
                                        Self::render_pill_button("btn-vol-down", "-", false, self.volume_pct == 0)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                let next = this.volume_pct.saturating_sub(5);
                                                this.apply_volume(next, cx);
                                            })),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap_0p5()
                                            .px_1()
                                            .py_1()
                                            .rounded_md()
                                            .bg(rgb(0xf8fafc))
                                            .border_1()
                                            .border_color(rgb(0xe2e8f0))
                                            .children((1u8..=10).map(|step| {
                                                let pct = step * 10;
                                                let filled = !self.muted && self.volume_pct >= pct;
                                                div()
                                                    .id(SharedString::from(format!("vol-bar-{}", pct)))
                                                    .flex_1()
                                                    .h(px(10.0))
                                                    .rounded_sm()
                                                    .bg(if filled {
                                                        rgb(0x0284c7)
                                                    } else {
                                                        rgb(0xe2e8f0)
                                                    })
                                                    .cursor_pointer()
                                                    .hover(|s| s.bg(rgb(0x38bdf8)))
                                                    .on_click(cx.listener(move |this, _, _, cx| {
                                                        this.apply_volume(pct, cx);
                                                    }))
                                            })),
                                    )
                                    .child(
                                        Self::render_pill_button("btn-vol-up", "+", false, self.volume_pct >= 100 && !self.muted)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                let base = if this.muted { 0 } else { this.volume_pct };
                                                let next = base.saturating_add(5).min(100);
                                                this.apply_volume(next, cx);
                                            })),
                                    )
                                    .child(
                                        Self::render_pill_button(
                                            "btn-vol-100",
                                            format!("{}%", vol_effective_pct),
                                            vol_effective_pct == 100,
                                            false,
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.apply_volume(100, cx);
                                        })),
                                    ),
                            )
                            // WASAPI devices pane
                            .when(
                                matches!(self.output_mode, OutputMode::WasapiExclusive | OutputMode::WasapiShared),
                                |col| {
                                col.child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .justify_between()
                                        .items_center()
                                        .pt_0p5()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x64748b))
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
                                        .gap_1p5()
                                        .children(self.devices.iter().enumerate().map(|(idx, dev)| {
                                            let is_sel = dev.id == self.selected_device_id;
                                            let dev_id = dev.id.clone();
                                            div()
                                                .id(SharedString::from(format!("dev-{}", idx)))
                                                .flex()
                                                .flex_row()
                                                .items_center()
                                                .gap_2()
                                                .p_2()
                                                .rounded_lg()
                                                .border_1()
                                                .border_color(if is_sel {
                                                    rgb(0x7dd3fc)
                                                } else {
                                                    rgb(0xe2e8f0)
                                                })
                                                .bg(if is_sel { rgb(0xf0f9ff) } else { rgb(0xffffff) })
                                                .cursor_pointer()
                                                .hover(|s| s.bg(rgb(0xf8fafc)).border_color(rgb(0x38bdf8)))
                                                .child(
                                                    div()
                                                        .w(px(3.0))
                                                        .h(px(28.0))
                                                        .flex_shrink_0()
                                                        .rounded_full()
                                                        .bg(if is_sel { rgb(0x0284c7) } else { rgb(0xe2e8f0) }),
                                                )
                                                .child(
                                                    div()
                                                        .flex_1()
                                                        .min_w_0()
                                                        .flex()
                                                        .flex_col()
                                                        .gap_0p5()
                                                        .child(
                                                            div()
                                                                .overflow_hidden()
                                                                .whitespace_nowrap()
                                                                .text_sm()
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
                                                                .text_xs()
                                                                .text_color(rgb(0x64748b))
                                                                .child(format!(
                                                                    "Mix: {} Hz / {}ch / {}-bit",
                                                                    dev.mix_rate, dev.mix_channels, dev.mix_bits
                                                                )),
                                                        ),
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
                                        .rounded_lg()
                                        .bg(rgb(0xf8fafc))
                                        .border_1()
                                        .border_color(rgb(0xe2e8f0))
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x0284c7))
                                                .child("獨占支援格式"),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(0x475569))
                                                .child(supported_rates_text),
                                        ),
                                )
                            })
                            // ASIO drivers pane
                            .when(self.output_mode == OutputMode::Asio, |col| {
                                col.child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .justify_between()
                                        .items_center()
                                        .pt_0p5()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x64748b))
                                                .child(format!("本機 ASIO 裝置 ({})", self.asio_devices.len())),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .flex_row()
                                                .items_center()
                                                .gap_1p5()
                                                .child(
                                                    Self::render_pill_button(
                                                        "btn-asio-panel",
                                                        "ASIO 面板",
                                                        false,
                                                        self.asio_devices.is_empty(),
                                                    )
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        if !this.asio_devices.is_empty()
                                                            && !this.selected_asio_id.is_empty()
                                                        {
                                                            if let Err(e) = this
                                                                .engine
                                                                .open_asio_control_panel(
                                                                    &this.selected_asio_id,
                                                                )
                                                            {
                                                                this.snapshot.status =
                                                                    PlaybackStatus::Error(e);
                                                                cx.notify();
                                                            }
                                                        }
                                                    })),
                                                )
                                                .child(
                                                    Self::render_pill_button(
                                                        "btn-refresh-asio",
                                                        "重新掃描",
                                                        false,
                                                        false,
                                                    )
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.refresh_devices(cx);
                                                    })),
                                                ),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("asio-list")
                                        .flex()
                                        .flex_col()
                                        .flex_1()
                                        .min_h_0()
                                        .overflow_y_scroll()
                                        .gap_1p5()
                                        .when(self.asio_devices.is_empty(), |el| {
                                            el.child(
                                                div()
                                                    .p_3()
                                                    .rounded_lg()
                                                    .bg(rgb(0xf8fafc))
                                                    .border_1()
                                                    .border_color(rgb(0xe2e8f0))
                                                    .text_sm()
                                                    .text_color(rgb(0x64748b))
                                                    .child("尚未偵測到 Windows ASIO 驅動程式"),
                                            )
                                        })
                                        .children(self.asio_devices.iter().enumerate().map(|(idx, drv)| {
                                            let is_sel = drv.id.eq_ignore_ascii_case(&self.selected_asio_id);
                                            let drv_id = drv.id.clone();
                                            div()
                                                .id(SharedString::from(format!("asio-dev-{}", idx)))
                                                .flex()
                                                .flex_row()
                                                .items_center()
                                                .gap_2()
                                                .p_2()
                                                .rounded_lg()
                                                .border_1()
                                                .border_color(if is_sel {
                                                    rgb(0x7dd3fc)
                                                } else {
                                                    rgb(0xe2e8f0)
                                                })
                                                .bg(if is_sel { rgb(0xf0f9ff) } else { rgb(0xffffff) })
                                                .cursor_pointer()
                                                .hover(|s| s.bg(rgb(0xf8fafc)).border_color(rgb(0x38bdf8)))
                                                .child(
                                                    div()
                                                        .w(px(3.0))
                                                        .h(px(20.0))
                                                        .flex_shrink_0()
                                                        .rounded_full()
                                                        .bg(if is_sel { rgb(0x0284c7) } else { rgb(0xe2e8f0) }),
                                                )
                                                .child(
                                                    div()
                                                        .flex_1()
                                                        .min_w_0()
                                                        .overflow_hidden()
                                                        .whitespace_nowrap()
                                                        .text_sm()
                                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                                        .text_color(rgb(0x0f172a))
                                                        .child(drv.name.clone()),
                                                )
                                                .child(
                                                    div()
                                                        .flex_shrink_0()
                                                        .px_1p5()
                                                        .py_0p5()
                                                        .rounded_sm()
                                                        .bg(if is_sel { rgb(0xe0f2fe) } else { rgb(0xf1f5f9) })
                                                        .text_xs()
                                                        .font_weight(gpui::FontWeight::MEDIUM)
                                                        .text_color(if is_sel { rgb(0x0369a1) } else { rgb(0x475569) })
                                                        .child("ASIO"),
                                                )
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.selected_asio_id = drv_id.clone();
                                                    this.restart_if_active(cx);
                                                }))
                                        })),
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
                                        .pt_0p5()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x64748b))
                                                .child(format!("區網 DLNA 音響 ({})", self.dlna_devices.len())),
                                        )
                                        .child(
                                            Self::render_pill_button(
                                                "btn-scan-dlna",
                                                if self.dlna_scanning { "掃描中..." } else { "掃描 DLNA 音響" },
                                                self.dlna_scanning,
                                                self.dlna_scanning,
                                            )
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
                                        .gap_1p5()
                                        .when(self.dlna_devices.is_empty(), |el| {
                                            el.child(
                                                div()
                                                    .p_3()
                                                    .rounded_lg()
                                                    .bg(rgb(0xf8fafc))
                                                    .border_1()
                                                    .border_color(rgb(0xe2e8f0))
                                                    .text_sm()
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
                                                .flex()
                                                .flex_row()
                                                .items_center()
                                                .gap_2()
                                                .p_2()
                                                .rounded_lg()
                                                .border_1()
                                                .border_color(if is_sel {
                                                    rgb(0x7dd3fc)
                                                } else {
                                                    rgb(0xe2e8f0)
                                                })
                                                .bg(if is_sel { rgb(0xf0f9ff) } else { rgb(0xffffff) })
                                                .cursor_pointer()
                                                .hover(|s| s.bg(rgb(0xf8fafc)).border_color(rgb(0x38bdf8)))
                                                .child(
                                                    div()
                                                        .w(px(3.0))
                                                        .h(px(28.0))
                                                        .flex_shrink_0()
                                                        .rounded_full()
                                                        .bg(if is_sel { rgb(0x0284c7) } else { rgb(0xe2e8f0) }),
                                                )
                                                .child(
                                                    div()
                                                        .flex_1()
                                                        .min_w_0()
                                                        .flex()
                                                        .flex_col()
                                                        .gap_0p5()
                                                        .child(
                                                            div()
                                                                .flex()
                                                                .flex_row()
                                                                .items_center()
                                                                .justify_between()
                                                                .gap_1p5()
                                                                .child(
                                                                    div()
                                                                        .flex_1()
                                                                        .min_w_0()
                                                                        .overflow_hidden()
                                                                        .whitespace_nowrap()
                                                                        .text_sm()
                                                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                                                        .text_color(rgb(0x0f172a))
                                                                        .child(dev.display_name()),
                                                                )
                                                                .child(
                                                                    div()
                                                                        .flex_shrink_0()
                                                                        .px_1p5()
                                                                        .py_0p5()
                                                                        .rounded_sm()
                                                                        .bg(if dev.supports_dsd {
                                                                            rgb(0xdcfce7)
                                                                        } else {
                                                                            rgb(0xf1f5f9)
                                                                        })
                                                                        .text_xs()
                                                                        .font_weight(gpui::FontWeight::MEDIUM)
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
                                                                .text_xs()
                                                                .text_color(rgb(0x64748b))
                                                                .child(subtitle),
                                                        ),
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
                                        .rounded_lg()
                                        .bg(rgb(0xf8fafc))
                                        .border_1()
                                        .border_color(rgb(0xe2e8f0))
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x0284c7))
                                                .child(format!("HTTP 串流伺服器 (Port {})", stream_port)),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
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
            .when(self.show_queue_panel, |el| {
                el.child(
                    div()
                        .id("queue-modal-backdrop")
                        .absolute()
                        .inset_0()
                        .rounded_xl()
                        .bg(gpui::rgba(0x0f172a12))
                        .occlude()
                        .on_any_mouse_down(|_, _, cx| {
                            cx.stop_propagation();
                        }),
                )
            }),
            )
            // Bottom Playback Bar
            .child(
                div()
                    .w_full()
                    .flex_shrink_0()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_4()
                    .py_2p5()
                    .rounded_xl()
                    .bg(rgb(0xffffff))
                    .border_1()
                    .border_color(rgb(0xe2e8f0))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap_2p5()
                            .when(self.cached_cover_image.is_some(), |el| {
                                if let Some(ref cover) = self.cached_cover_image {
                                    el.child(
                                        div()
                                            .id("cover-art-thumb")
                                            .w(px(34.0))
                                            .h(px(34.0))
                                            .flex_shrink_0()
                                            .rounded_md()
                                            .overflow_hidden()
                                            .border_1()
                                            .border_color(rgb(0xe2e8f0))
                                            .bg(rgb(0xf8fafc))
                                            .cursor_pointer()
                                            .hover(|s| s.border_color(rgb(0x0284c7)))
                                            .on_hover(cx.listener(|this, hovered: &bool, _window, cx| {
                                                if this.cover_art_hovered != *hovered {
                                                    this.cover_art_hovered = *hovered;
                                                    cx.notify();
                                                }
                                            }))
                                            .child(img(cover.clone()).size_full().object_fit(ObjectFit::Cover)),
                                    )
                                } else {
                                    el
                                }
                            })
                            .child(
                                div()
                                    .when(has_active_lyric, |el| el.max_w(px(260.0)).flex_shrink_0())
                                    .when(!has_active_lyric, |el| el.flex_1())
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(rgb(0x0f172a))
                                    .child(snap.file_name.clone()),
                            )
                            .when_some(active_lyric, |el, (cur_line, next_line)| {
                                el.child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .px_3()
                                        .flex()
                                        .flex_col()
                                        .items_center()
                                        .justify_center()
                                        .overflow_hidden()
                                        .when(!cur_line.is_empty(), |col| {
                                            col.child(
                                                div()
                                                    .max_w_full()
                                                    .overflow_hidden()
                                                    .whitespace_nowrap()
                                                    .text_size(px(15.0))
                                                    .line_height(px(18.0))
                                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                                    .text_color(rgb(0x0284c7))
                                                    .child(cur_line),
                                            )
                                        })
                                        .when_some(next_line, |col, nxt| {
                                            col.child(
                                                div()
                                                    .max_w_full()
                                                    .overflow_hidden()
                                                    .whitespace_nowrap()
                                                    .text_size(px(12.0))
                                                    .line_height(px(15.0))
                                                    .text_color(rgb(0x94a3b8))
                                                    .child(nxt),
                                            )
                                        }),
                                )
                            })
                            .when(!source_kind_label.is_empty(), |el| {
                                el.child(
                                    div()
                                        .flex_shrink_0()
                                        .px_2()
                                        .py_0p5()
                                        .rounded_sm()
                                        .bg(rgb(0xf1f5f9))
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(rgb(0x475569))
                                        .child(source_kind_label.clone()),
                                )
                            })
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .px_2()
                                    .py_0p5()
                                    .rounded_sm()
                                    .bg(rgb(0xf8fafc))
                                    .border_1()
                                    .border_color(rgb(0xe2e8f0))
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0x0284c7))
                                    .child(pos_text),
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
                                            self.queue_index.is_none_or(|i| i == 0)
                                                && !self.is_spotify_capture_active(),
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if this.is_spotify_capture_active() {
                                                this.engine.spotify_control("prev");
                                            } else {
                                                this.play_prev_in_queue(cx);
                                            }
                                        })),
                                    )
                                    .child(
                                        Self::render_primary_icon_button(
                                            "btn-play",
                                            "icons/play.svg",
                                            matches!(snap.status, PlaybackStatus::Playing),
                                            !snap.has_source
                                                && self.loaded_file.is_none()
                                                && self.play_queue.is_empty()
                                                && self.selected_capture_process().is_none(),
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if this.is_spotify_capture_active() {
                                                this.engine.spotify_control("play");
                                            }
                                            if let Some(proc_dev) = this.selected_capture_process()
                                            {
                                                this.start_capture_device(&proc_dev, cx);
                                            } else if this.loaded_file.is_none()
                                                && !this.play_queue.is_empty()
                                            {
                                                this.play_queue_index(0, cx);
                                            } else {
                                                if let Some(idx) = this.queue_index {
                                                    this.engine.set_local_queue(this.play_queue.clone(), idx);
                                                }
                                                this.queue_auto_advance_armed = false;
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
                                            if this.is_spotify_capture_active() {
                                                let cmd = if matches!(
                                                    this.snapshot.status,
                                                    PlaybackStatus::Paused
                                                ) {
                                                    "play"
                                                } else {
                                                    "pause"
                                                };
                                                this.engine.spotify_control(cmd);
                                            }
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
                                                .is_none_or(|i| i + 1 >= self.play_queue.len())
                                                && !self.is_spotify_capture_active(),
                                        )
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if this.is_spotify_capture_active() {
                                                this.engine.spotify_control("next");
                                            } else {
                                                this.play_next_in_queue(cx);
                                            }
                                        })),
                                    ),
                            )
                            .child(
                                div()
                                    .id("btn-open-file")
                                    .px_3()
                                    .py_1p5()
                                    .rounded_md()
                                    .bg(rgb(0x0284c7))
                                    .hover(|s| s.bg(rgb(0x0369a1)))
                                    .cursor_pointer()
                                    .whitespace_nowrap()
                                    .flex_shrink_0()
                                    .text_sm()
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
                                    this.queue_scrollbar_dragging = false;
                                    cx.notify();
                                })),
                            ),
                    ),
            )
            .when(self.cover_art_hovered && self.cached_cover_image.is_some(), |el| {
                if let Some(ref cover) = self.cached_cover_image {
                    el.child(
                        div()
                            .absolute()
                            .bottom(px(82.0))
                            .left(px(20.0))
                            .p_2()
                            .rounded_xl()
                            .bg(rgb(0xffffff))
                            .border_1()
                            .border_color(rgb(0xcbd5e1))
                            .shadow_lg()
                            .child(
                                div()
                                    .w(px(220.0))
                                    .h(px(220.0))
                                    .rounded_lg()
                                    .overflow_hidden()
                                    .bg(rgb(0xf8fafc))
                                    .child(img(cover.clone()).size_full().object_fit(ObjectFit::Contain)),
                            ),
                    )
                } else {
                    el
                }
            })
            .when(self.show_queue_panel, |el| {
                let sb_bounds = self.queue_scroll_handle.bounds();
                let measured_vp_h = f32::from(sb_bounds.size.height);
                let max_y = f32::from(self.queue_scroll_handle.max_offset().height).max(0.0);
                let est_content_h = (self.play_queue.len() as f32 * 44.0).max(0.0);
                let (vp_h, eff_max_y) = if measured_vp_h > 1.0 {
                    (measured_vp_h, max_y)
                } else {
                    (
                        340.0f32.min(est_content_h.max(44.0)),
                        (est_content_h - 340.0).max(0.0),
                    )
                };
                let show_scrollbar = eff_max_y > 1.0;
                let scroll_y = (-f32::from(self.queue_scroll_handle.offset().y)).clamp(0.0, eff_max_y);
                let content_h = (vp_h + eff_max_y).max(1.0);
                let thumb_h = ((vp_h / content_h) * vp_h).clamp(28.0, vp_h);
                let thumb_top = if eff_max_y > 0.0 {
                    (scroll_y / eff_max_y) * (vp_h - thumb_h)
                } else {
                    0.0
                };
                el.child(
                    div()
                        .id("queue-panel-card")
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
                        .occlude()
                        .on_any_mouse_down(|_, _, cx| {
                            cx.stop_propagation();
                        })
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
                                                "btn-queue-load-m3u",
                                                "載入清單",
                                                false,
                                                false,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.open_playlist_file(cx);
                                            })),
                                        )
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
                                                    this.queue_scrollbar_dragging = false;
                                                    this.queue_scroll_handle.set_offset(point(px(0.0), px(0.0)));
                                                    this.engine.clear_local_queue();
                                                    cx.notify();
                                                }))
                                            }),
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .gap_2()
                                .w_full()
                                .child(
                                    div()
                                        .id("queue-list-scroll")
                                        .flex_1()
                                        .min_w_0()
                                        .flex()
                                        .flex_col()
                                        .gap_1()
                                        .max_h(px(340.0))
                                        .overflow_y_scroll()
                                        .track_scroll(&self.queue_scroll_handle)
                                        .on_scroll_wheel(cx.listener(|_this, _, _, cx| {
                                            cx.notify();
                                        }))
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
                                )
                                .when(show_scrollbar, |row| {
                                    row.child(
                                        div()
                                            .id("queue-scrollbar-track")
                                            .w(px(12.0))
                                            .h(px(vp_h))
                                            .flex_shrink_0()
                                            .relative()
                                            .rounded_full()
                                            .bg(rgb(0xf1f5f9))
                                            .border_1()
                                            .border_color(rgb(0xe2e8f0))
                                            .cursor_pointer()
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                                    cx.stop_propagation();
                                                    this.start_queue_scrollbar_drag(f32::from(ev.position.y));
                                                    cx.notify();
                                                }),
                                            )
                                            .child(
                                                div()
                                                    .absolute()
                                                    .left(px(1.0))
                                                    .right(px(1.0))
                                                    .top(px(thumb_top))
                                                    .h(px(thumb_h))
                                                    .rounded_full()
                                                    .bg(if self.queue_scrollbar_dragging {
                                                        rgb(0x0284c7)
                                                    } else {
                                                        rgb(0x94a3b8)
                                                    })
                                                    .hover(|s| s.bg(rgb(0x0284c7))),
                                            ),
                                    )
                                }),
                        ),
                )
            })
            .when(self.queue_scrollbar_dragging, |el| {
                el.child(
                    div()
                        .id("queue-scrollbar-drag-overlay")
                        .absolute()
                        .inset_0()
                        .cursor_pointer()
                        .occlude()
                        .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                            if ev.pressed_button == Some(MouseButton::Left) {
                                this.drag_queue_scrollbar_to(f32::from(ev.position.y));
                            } else {
                                this.queue_scrollbar_dragging = false;
                            }
                            cx.notify();
                        }))
                        .on_mouse_up(
                            MouseButton::Left,
                            cx.listener(|this, _: &MouseUpEvent, _, cx| {
                                this.queue_scrollbar_dragging = false;
                                cx.notify();
                            }),
                        )
                        .on_mouse_up_out(
                            MouseButton::Left,
                            cx.listener(|this, _: &MouseUpEvent, _, cx| {
                                this.queue_scrollbar_dragging = false;
                                cx.notify();
                            }),
                        ),
                )
            })
            .when(self.show_spotify_dialog, |el| {
                let path_display = self
                    .spotify_soloist_path
                    .clone()
                    .or_else(|| {
                        find_soloist_binary(None).map(|p| p.to_string_lossy().to_string())
                    })
                    .unwrap_or_else(|| "未設定".to_string());
                let key_display = if self.spotify_api_key.is_empty() {
                    "點擊輸入或貼上 API KEY".to_string()
                } else {
                    self.spotify_api_key.clone()
                };
                el.child(
                    div()
                        .id("spotify-dialog-backdrop")
                        .absolute()
                        .inset_0()
                        .flex()
                        .items_center()
                        .justify_center()
                        .bg(gpui::rgba(0x0f172a66))
                        .occlude()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                this.show_spotify_dialog = false;
                                this.spotify_key_input_focused = false;
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .id("spotify-dialog-card")
                                .w(px(480.0))
                                .p_4()
                                .rounded_xl()
                                .bg(rgb(0xffffff))
                                .border_1()
                                .border_color(rgb(0xcbd5e1))
                                .shadow_lg()
                                .flex()
                                .flex_col()
                                .gap_3()
                                .on_any_mouse_down(|_, _, cx| {
                                    cx.stop_propagation();
                                })
                                .child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .items_center()
                                        .justify_between()
                                        .child(
                                            div()
                                                .flex()
                                                .flex_row()
                                                .items_center()
                                                .gap_1p5()
                                                .child(
                                                    div()
                                                        .w(px(6.0))
                                                        .h(px(6.0))
                                                        .rounded_full()
                                                        .bg(rgb(0x0284c7)),
                                                )
                                                .child(
                                                    div()
                                                        .text_base()
                                                        .font_weight(gpui::FontWeight::BOLD)
                                                        .text_color(rgb(0x0f172a))
                                                        .child("SPOTIFY CONNECT"),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .id("btn-spotify-dlg-close")
                                                .w(px(28.0))
                                                .h(px(28.0))
                                                .rounded_md()
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .cursor_pointer()
                                                .hover(|s| s.bg(rgb(0xf1f5f9)))
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.show_spotify_dialog = false;
                                                    this.spotify_key_input_focused = false;
                                                    cx.notify();
                                                }))
                                                .child(
                                                    svg()
                                                        .path("icons/close.svg")
                                                        .size(px(14.0))
                                                        .text_color(rgb(0x64748b)),
                                                ),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap_1()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x475569))
                                                .child("soloist.exe 位置"),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .flex_row()
                                                .items_center()
                                                .gap_1p5()
                                                .child(
                                                    div()
                                                        .flex_1()
                                                        .min_w_0()
                                                        .px_2p5()
                                                        .py_1p5()
                                                        .rounded_md()
                                                        .bg(rgb(0xf8fafc))
                                                        .border_1()
                                                        .border_color(rgb(0xe2e8f0))
                                                        .overflow_hidden()
                                                        .whitespace_nowrap()
                                                        .text_xs()
                                                        .text_color(rgb(0x0f172a))
                                                        .child(path_display),
                                                )
                                                .child(
                                                    Self::render_pill_button(
                                                        "btn-spotify-browse",
                                                        "瀏覽",
                                                        false,
                                                        false,
                                                    )
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.browse_spotify_soloist_path(cx);
                                                    })),
                                                ),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap_1()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x475569))
                                                .child("API KEY"),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .flex_row()
                                                .items_center()
                                                .gap_1p5()
                                                .child(
                                                    div()
                                                        .id("input-spotify-api-key")
                                                        .flex_1()
                                                        .min_w_0()
                                                        .px_2p5()
                                                        .py_1p5()
                                                        .rounded_md()
                                                        .bg(rgb(0xffffff))
                                                        .border_1()
                                                        .border_color(
                                                            if self.spotify_key_input_focused {
                                                                rgb(0x0284c7)
                                                            } else {
                                                                rgb(0xcbd5e1)
                                                            },
                                                        )
                                                        .cursor_text()
                                                        .overflow_hidden()
                                                        .whitespace_nowrap()
                                                        .text_xs()
                                                        .text_color(if self.spotify_api_key.is_empty() {
                                                            rgb(0x94a3b8)
                                                        } else {
                                                            rgb(0x0f172a)
                                                        })
                                                        .on_mouse_down(
                                                            MouseButton::Left,
                                                            cx.listener(|this, _, _, cx| {
                                                                this.spotify_key_input_focused =
                                                                    true;
                                                                cx.notify();
                                                            }),
                                                        )
                                                        .child(key_display),
                                                )
                                                .child(
                                                    Self::render_pill_button(
                                                        "btn-spotify-paste-key",
                                                        "貼上",
                                                        false,
                                                        false,
                                                    )
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        if let Some(text) = cx
                                                            .read_from_clipboard()
                                                            .and_then(|item| item.text())
                                                        {
                                                            let clean: String = text
                                                                .chars()
                                                                .filter(|c| !c.is_control())
                                                                .collect();
                                                            this.spotify_api_key =
                                                                clean.trim().to_string();
                                                            this.spotify_key_input_focused = true;
                                                            this.persist_settings();
                                                            cx.notify();
                                                        }
                                                    })),
                                                )
                                                .child(
                                                    Self::render_pill_button(
                                                        "btn-spotify-clear-key",
                                                        "清除",
                                                        false,
                                                        self.spotify_api_key.is_empty(),
                                                    )
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.spotify_api_key.clear();
                                                        this.persist_settings();
                                                        cx.notify();
                                                    })),
                                                ),
                                        ),
                                )
                                .when_some(self.spotify_dialog_error.clone(), |d, err| {
                                    d.child(
                                        div()
                                            .px_2p5()
                                            .py_1p5()
                                            .rounded_md()
                                            .bg(rgb(0xfef2f2))
                                            .border_1()
                                            .border_color(rgb(0xfecaca))
                                            .text_xs()
                                            .text_color(rgb(0xb91c1c))
                                            .child(err),
                                    )
                                })
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap_1()
                                        .px_2p5()
                                        .py_2()
                                        .rounded_md()
                                        .bg(rgb(0xf8fafc))
                                        .border_1()
                                        .border_color(rgb(0xe2e8f0))
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(0x475569))
                                                .child("請至 Spotify 官方開發者頁面下載 soloist.exe 並申請個人 API KEY（需 Spotify Premium 帳號）："),
                                        )
                                        .child(
                                            div()
                                                .id("link-spotify-soloist-docs")
                                                .text_xs()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(0x0284c7))
                                                .cursor_pointer()
                                                .hover(|s| s.text_color(rgb(0x0369a1)))
                                                .on_click(cx.listener(|_, _, _, _| {
                                                    open_external_url(SPOTIFY_SOLOIST_DOCS_URL);
                                                }))
                                                .child("Spotify Soloist | Spotify for Developers ↗"),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_row()
                                        .items_center()
                                        .justify_end()
                                        .gap_2()
                                        .pt_1()
                                        .child(
                                            Self::render_pill_button(
                                                "btn-spotify-dlg-toggle",
                                                if snap.spotify_rx_enabled {
                                                    "停止"
                                                } else {
                                                    "啟用"
                                                },
                                                snap.spotify_rx_enabled,
                                                false,
                                            )
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.toggle_spotify_from_dialog(cx);
                                            })),
                                        ),
                                ),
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
        initial_settings.openhome_rx_enabled,
    );
    engine.set_airplay_fixed_volume(initial_settings.airplay_fixed_volume);
    engine.set_mute_default_on_app_capture(initial_settings.mute_default_on_app_capture);
    let tray = TrayController::new();
    tray.set_close_to_tray(initial_settings.close_to_tray);
    let engine_on_close = Arc::clone(&engine);
    let engine_after_run = Arc::clone(&engine);
    let tray_on_close = tray.clone();

    Application::new()
        .with_assets(EmbeddedAssets)
        .run(move |cx: &mut App| {
            cx.on_window_closed(move |cx| {
                if cx.windows().is_empty() {
                    engine_on_close.set_airplay_receiver_enabled(false);
                    engine_on_close.set_dlna_receiver_enabled(false);
                    engine_on_close.set_openhome_receiver_enabled(false);
                    let _ = engine_on_close.set_spotify_receiver_enabled(false, None, "", "");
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
    engine_after_run.stop();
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
    fn test_parse_version_tuple_and_is_newer_version() {
        assert_eq!(parse_version_tuple("v0.4"), Some((0, 4, 0)));
        assert_eq!(parse_version_tuple("V0.10.2"), Some((0, 10, 2)));
        assert_eq!(parse_version_tuple("0.4.0"), Some((0, 4, 0)));
        assert_eq!(parse_version_tuple("ai-models-v1"), None);

        assert!(is_newer_version("v0.5", "0.4.0"));
        assert!(is_newer_version("v0.10", "0.4.0"));
        assert!(is_newer_version("v0.4.1", "0.4.0"));
        assert!(!is_newer_version("v0.4", "0.4.0"));
        assert!(!is_newer_version("v0.3", "0.4.0"));
        assert!(!is_newer_version("ai-models-v1", "0.4.0"));

        assert_eq!(
            sanitize_release_url("https://github.com/tzungli/rooU/releases/tag/v0.5"),
            "https://github.com/tzungli/rooU/releases/tag/v0.5"
        );
        assert_eq!(
            sanitize_release_url("https://evil.example.com/releases"),
            GITHUB_RELEASES_PAGE_URL
        );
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

    #[test]
    fn test_extract_dlls_from_zip_flattens_and_filters() {
        use std::io::Write;
        let unique = format!(
            "roo_upscaler_zip_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let dest = root.join("dest");
        std::fs::create_dir_all(&dest).unwrap();
        let zip_path = root.join("test.whl");

        {
            let f = std::fs::File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            zw.start_file("nvidia/cublas/bin/cublas64_13.dll", opts).unwrap();
            zw.write_all(b"MZ-cublas").unwrap();
            zw.start_file("../../evil/CUSTOM.DLL", opts).unwrap();
            zw.write_all(b"MZ-custom").unwrap();
            zw.start_file("nvidia/cublas/README.txt", opts).unwrap();
            zw.write_all(b"ignored").unwrap();
            zw.finish().unwrap();
        }

        let count = RooUpscalerApp::extract_dlls_from_zip(&zip_path, &dest).unwrap();
        assert_eq!(count, 2);
        assert_eq!(
            std::fs::read(dest.join("cublas64_13.dll")).unwrap(),
            b"MZ-cublas"
        );
        assert_eq!(
            std::fs::read(dest.join("CUSTOM.DLL")).unwrap(),
            b"MZ-custom"
        );
        assert!(!dest.join("README.txt").exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_parse_m3u_and_m3u8_playlists() {
        let unique = format!(
            "roo_upscaler_m3u_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();

        let t1 = root.join("01 first.flac");
        let t2 = sub.join("測試音軌.wav");
        let t3 = root.join("03_dsd.dsf");
        let ignored_txt = root.join("readme.txt");
        std::fs::write(&t1, b"").unwrap();
        std::fs::write(&t2, b"").unwrap();
        std::fs::write(&t3, b"").unwrap();
        std::fs::write(&ignored_txt, b"").unwrap();

        let t2_uri = format!(
            "file:///{}",
            t2.to_string_lossy()
                .replace('\\', "/")
                .replace("測試音軌", "%E6%B8%AC%E8%A9%A6%E9%9F%B3%E8%BB%8C")
        );

        let m3u8_content = format!(
            "\u{FEFF}#EXTM3U\r\n#EXTINF:240,Track 1\r\n01 first.flac\r\n\r\n# comment\r\n{}\r\n{}\r\nhttp://example.com/stream.flac\r\nmissing.flac\r\nreadme.txt\r\n",
            t2_uri,
            t3.to_string_lossy()
        );
        let m3u8_path = root.join("album.m3u8");
        let m3u_path = root.join("album.m3u");
        std::fs::write(&m3u8_path, m3u8_content.as_bytes()).unwrap();
        std::fs::write(&m3u_path, m3u8_content.as_bytes()).unwrap();

        assert!(is_playlist_file(&m3u8_path));
        assert!(is_playlist_file(&m3u_path));
        assert!(!is_playlist_file(&t1));

        let parsed8 = parse_m3u_playlist(&m3u8_path);
        let parsed = parse_m3u_playlist(&m3u_path);
        assert_eq!(parsed8, parsed);
        assert_eq!(parsed8.len(), 3);
        assert_eq!(parsed8[0].file_name().unwrap(), "01 first.flac");
        assert_eq!(parsed8[1].file_name().unwrap(), "測試音軌.wav");
        assert_eq!(parsed8[2].file_name().unwrap(), "03_dsd.dsf");

        let _ = std::fs::remove_dir_all(&root);
    }
}
