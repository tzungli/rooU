use std::collections::HashMap;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use socket2::{Domain, Protocol, Socket, Type};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;

use crate::dlna_client::{detect_lan_ipv4_for_target, list_local_ipv4_interfaces};

pub const OPENHOME_RX_UDN: &str = "uuid:rooupscaler-openhome-rx-726f6f55";
const SSDP_MULTICAST_V4: Ipv4Addr = Ipv4Addr::new(239, 255, 255, 250);
const SSDP_PORT: u16 = 1900;
pub const TRACKS_MAX: u32 = 1000;

const SINK_PROTOCOL_INFO: &str = "http-get:*:audio/flac:*,http-get:*:audio/x-flac:*,http-get:*:audio/wav:*,http-get:*:audio/x-wav:*,http-get:*:audio/L16:*,http-get:*:audio/L24:*,http-get:*:audio/x-dsf:*,http-get:*:audio/dsd:*,http-get:*:audio/mp4:*,http-get:*:audio/aac:*,http-get:*:audio/mpeg:*,http-get:*:audio/aiff:*,http-get:*:audio/ogg:*,http-get:*:*:*";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpenHomeService {
    Product,
    Playlist,
    Info,
    Time,
    Volume,
}

impl OpenHomeService {
    fn from_path_segment(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "product" => Some(Self::Product),
            "playlist" => Some(Self::Playlist),
            "info" => Some(Self::Info),
            "time" => Some(Self::Time),
            "volume" => Some(Self::Volume),
            _ => None,
        }
    }

    fn service_type(&self) -> &'static str {
        match self {
            Self::Product => "urn:av-openhome-org:service:Product:1",
            Self::Playlist => "urn:av-openhome-org:service:Playlist:1",
            Self::Info => "urn:av-openhome-org:service:Info:1",
            Self::Time => "urn:av-openhome-org:service:Time:1",
            Self::Volume => "urn:av-openhome-org:service:Volume:1",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum OpenHomeRxCommand {
    PlayTrack {
        track_id: u32,
        uri: String,
        title: String,
        artist: String,
        album: String,
        cover_url: Option<String>,
        start_sec: f64,
    },
    Resume,
    Pause,
    Stop,
    Seek {
        seconds: f64,
    },
    Volume(u8),
    Mute(bool),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenHomeTrack {
    pub id: u32,
    pub uri: String,
    pub metadata: String,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub cover_url: Option<String>,
}

#[derive(Debug, Clone)]
pub struct OpenHomeState {
    pub enabled: bool,
    pub running: bool,
    pub friendly_name: String,
    pub room_name: String,
    pub standby: bool,
    pub transport_state: String,
    pub tracks: Vec<OpenHomeTrack>,
    pub next_track_id: u32,
    pub id_array_token: u32,
    pub current_id: u32,
    pub repeat: bool,
    pub shuffle: bool,
    pub shuffle_cursor: u64,
    pub track_count: u32,
    pub details_count: u32,
    pub metatext_count: u32,
    pub position_sec: f64,
    pub duration_sec: f64,
    pub sample_rate: u32,
    pub bit_depth: u32,
    pub volume: u8,
    pub muted: bool,
    pub last_emitted_sec: u32,
}

impl Default for OpenHomeState {
    fn default() -> Self {
        Self {
            enabled: false,
            running: false,
            friendly_name: "rooUpscaler (OpenHome)".to_string(),
            room_name: "rooUpscaler".to_string(),
            standby: false,
            transport_state: "Stopped".to_string(),
            tracks: Vec::new(),
            next_track_id: 1,
            id_array_token: 1,
            current_id: 0,
            repeat: false,
            shuffle: false,
            shuffle_cursor: 0x9E37_79B9_7F4A_7C15,
            track_count: 0,
            details_count: 0,
            metatext_count: 0,
            position_sec: 0.0,
            duration_sec: 0.0,
            sample_rate: 0,
            bit_depth: 0,
            volume: 100,
            muted: false,
            last_emitted_sec: u32::MAX,
        }
    }
}

pub struct OpenHomeHttpResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub headers: Vec<(&'static str, String)>,
    pub body: String,
}

#[derive(Debug, Clone)]
struct GenaSubscriber {
    sid: String,
    callback_url: String,
    service: OpenHomeService,
    seq: u32,
}

pub struct OpenHomeReceiverController {
    state: Arc<Mutex<OpenHomeState>>,
    cmd_tx: Mutex<Option<mpsc::UnboundedSender<OpenHomeRxCommand>>>,
    stop_flag: Arc<AtomicBool>,
    http_port: AtomicU16,
    runtime_handle: Mutex<Option<tokio::runtime::Handle>>,
    notify_client: reqwest::Client,
    subscribers: Mutex<HashMap<String, GenaSubscriber>>,
    sub_seq: AtomicU64,
    notify_in_flight: Arc<AtomicU32>,
}

impl OpenHomeReceiverController {
    pub fn new(http_port: u16) -> Arc<Self> {
        let notify_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(3))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Arc::new(Self {
            state: Arc::new(Mutex::new(OpenHomeState::default())),
            cmd_tx: Mutex::new(None),
            stop_flag: Arc::new(AtomicBool::new(true)),
            http_port: AtomicU16::new(http_port),
            runtime_handle: Mutex::new(None),
            notify_client,
            subscribers: Mutex::new(HashMap::new()),
            sub_seq: AtomicU64::new(1),
            notify_in_flight: Arc::new(AtomicU32::new(0)),
        })
    }

    pub fn set_command_sender(&self, tx: mpsc::UnboundedSender<OpenHomeRxCommand>) {
        *self.cmd_tx.lock().unwrap() = Some(tx);
    }

    pub fn state_snapshot(&self) -> OpenHomeState {
        self.state.lock().unwrap().clone()
    }

    pub fn current_track(&self) -> Option<OpenHomeTrack> {
        let st = self.state.lock().unwrap();
        find_track_by_id(&st.tracks, st.current_id)
    }

    pub fn is_enabled(&self) -> bool {
        self.state.lock().unwrap().enabled
    }

    pub fn start(&self, runtime: &tokio::runtime::Runtime) {
        *self.runtime_handle.lock().unwrap() = Some(runtime.handle().clone());
        {
            let mut st = self.state.lock().unwrap();
            if st.running {
                return;
            }
            st.enabled = true;
            st.running = true;
        }
        self.stop_flag.store(false, Ordering::SeqCst);

        let state = Arc::clone(&self.state);
        let stop_flag = Arc::clone(&self.stop_flag);
        let http_port = self.http_port.load(Ordering::Relaxed);
        runtime.spawn(async move {
            run_ssdp_responder(http_port, state, stop_flag).await;
        });
    }

    pub fn stop(&self, runtime: &tokio::runtime::Runtime) {
        self.stop_flag.store(true, Ordering::SeqCst);
        let http_port = self.http_port.load(Ordering::Relaxed);
        let friendly_name = {
            let mut st = self.state.lock().unwrap();
            st.enabled = false;
            st.running = false;
            st.transport_state = "Stopped".to_string();
            st.friendly_name.clone()
        };
        self.subscribers.lock().unwrap().clear();
        runtime.spawn(async move {
            send_ssdp_notify_all("ssdp:byebye", http_port, &friendly_name).await;
        });
    }

    pub fn update_playback_progress(
        &self,
        transport_state: &str,
        position_sec: f64,
        duration_sec: Option<f64>,
        sample_rate: Option<u32>,
        bit_depth: Option<u32>,
    ) {
        let normalized_state = normalize_transport_state(transport_state);
        let pos_clamped = position_sec.max(0.0);
        let pos_whole = pos_clamped.floor() as u32;

        let (playlist_changed, time_changed, info_changed) = {
            let mut st = self.state.lock().unwrap();
            let prev_state = st.transport_state.clone();
            let prev_sr = st.sample_rate;
            let prev_bd = st.bit_depth;
            let prev_dur = st.duration_sec.floor() as u32;
            let prev_sec = st.last_emitted_sec;

            st.transport_state = normalized_state.to_string();
            st.position_sec = pos_clamped;
            if let Some(d) = duration_sec {
                st.duration_sec = d.max(0.0);
            }
            let mut details_bumped = false;
            if let Some(sr) = sample_rate {
                if sr > 0 && sr != st.sample_rate {
                    st.sample_rate = sr;
                    details_bumped = true;
                }
            }
            if let Some(bd) = bit_depth {
                if bd > 0 && bd != st.bit_depth {
                    st.bit_depth = bd;
                    details_bumped = true;
                }
            }
            if details_bumped {
                st.details_count = st.details_count.wrapping_add(1);
            }

            let cur_dur = st.duration_sec.floor() as u32;
            let time_changed = pos_whole != prev_sec || cur_dur != prev_dur;
            if time_changed {
                st.last_emitted_sec = pos_whole;
            }
            let playlist_changed = prev_state != st.transport_state;
            let info_changed = details_bumped || st.sample_rate != prev_sr || st.bit_depth != prev_bd;
            (playlist_changed, time_changed, info_changed)
        };

        if playlist_changed {
            self.notify_service(OpenHomeService::Playlist);
        }
        if time_changed {
            self.notify_service(OpenHomeService::Time);
        }
        if info_changed {
            self.notify_service(OpenHomeService::Info);
        }
    }

    pub fn advance_next_on_eof(&self) -> Option<OpenHomeTrack> {
        let next_track = {
            let mut st = self.state.lock().unwrap();
            if st.tracks.is_empty() {
                st.current_id = 0;
                st.transport_state = "Stopped".to_string();
                st.position_sec = 0.0;
                st.last_emitted_sec = 0;
                None
            } else if let Some(next_idx) = compute_next_index(&mut st) {
                let track = st.tracks[next_idx].clone();
                st.current_id = track.id;
                st.transport_state = "Playing".to_string();
                st.position_sec = 0.0;
                st.last_emitted_sec = 0;
                st.track_count = st.track_count.wrapping_add(1);
                st.details_count = st.details_count.wrapping_add(1);
                Some(track)
            } else {
                st.transport_state = "Stopped".to_string();
                st.position_sec = 0.0;
                st.last_emitted_sec = 0;
                None
            }
        };

        self.notify_service(OpenHomeService::Playlist);
        self.notify_service(OpenHomeService::Info);
        self.notify_service(OpenHomeService::Time);
        next_track
    }

    pub fn peek_next_uri(&self) -> Option<String> {
        let st = self.state.lock().unwrap();
        let len = st.tracks.len();
        if len == 0 || (st.shuffle && len > 1) {
            return None;
        }
        let next_idx = if let Some(cur_idx) = st.tracks.iter().position(|t| t.id == st.current_id) {
            if cur_idx + 1 < len {
                Some(cur_idx + 1)
            } else if st.repeat {
                Some(0)
            } else {
                None
            }
        } else {
            Some(0)
        };
        next_idx.and_then(|i| st.tracks.get(i).map(|t| t.uri.clone()))
    }

    fn emit_cmd(&self, cmd: OpenHomeRxCommand) {
        if let Some(tx) = self.cmd_tx.lock().unwrap().as_ref() {
            let _ = tx.send(cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_http(
        &self,
        method: &str,
        path: &str,
        soap_action: Option<&str>,
        host_header: Option<&str>,
        callback_header: Option<&str>,
        sid_header: Option<&str>,
        timeout_header: Option<&str>,
        body: &str,
    ) -> OpenHomeHttpResponse {
        if !self.is_enabled() {
            return OpenHomeHttpResponse {
                status: 404,
                content_type: "text/plain; charset=utf-8",
                headers: Vec::new(),
                body: "OpenHome receiver disabled".to_string(),
            };
        }

        let host = resolve_host_for_xml(host_header, self.http_port.load(Ordering::Relaxed));

        match path {
            "/oh-rx/device.xml" => {
                let name = self.state.lock().unwrap().friendly_name.clone();
                OpenHomeHttpResponse {
                    status: 200,
                    content_type: "text/xml; charset=\"utf-8\"",
                    headers: Vec::new(),
                    body: build_device_xml(&host, &name),
                }
            }
            "/oh-rx/scpd/Product.xml" => scpd_ok(PRODUCT_SCPD),
            "/oh-rx/scpd/Playlist.xml" => scpd_ok(PLAYLIST_SCPD),
            "/oh-rx/scpd/Info.xml" => scpd_ok(INFO_SCPD),
            "/oh-rx/scpd/Time.xml" => scpd_ok(TIME_SCPD),
            "/oh-rx/scpd/Volume.xml" => scpd_ok(VOLUME_SCPD),
            p if p.starts_with("/oh-rx/event/") => {
                let seg = p.trim_start_matches("/oh-rx/event/");
                let Some(service) = OpenHomeService::from_path_segment(seg) else {
                    return OpenHomeHttpResponse {
                        status: 404,
                        content_type: "text/plain; charset=utf-8",
                        headers: Vec::new(),
                        body: "Unknown OpenHome event service".to_string(),
                    };
                };
                self.handle_gena_event(method, service, callback_header, sid_header, timeout_header)
            }
            "/oh-rx/control/product" => self.handle_product(soap_action, body),
            "/oh-rx/control/playlist" => self.handle_playlist(soap_action, body),
            "/oh-rx/control/info" => self.handle_info(soap_action),
            "/oh-rx/control/time" => self.handle_time(soap_action),
            "/oh-rx/control/volume" => self.handle_volume(soap_action, body),
            _ => OpenHomeHttpResponse {
                status: 404,
                content_type: "text/plain; charset=utf-8",
                headers: Vec::new(),
                body: "Not found".to_string(),
            },
        }
    }

    fn handle_gena_event(
        &self,
        method: &str,
        service: OpenHomeService,
        callback_header: Option<&str>,
        sid_header: Option<&str>,
        _timeout_header: Option<&str>,
    ) -> OpenHomeHttpResponse {
        if method.eq_ignore_ascii_case("SUBSCRIBE") {
            let sid = if let Some(existing_sid) = sid_header.map(str::trim).filter(|s| !s.is_empty()) {
                existing_sid.to_string()
            } else {
                let n = self.sub_seq.fetch_add(1, Ordering::Relaxed);
                let new_sid = format!("uuid:oh-sub-{}", n);
                if let Some(cb) = callback_header.and_then(parse_gena_callback_url) {
                    self.subscribers.lock().unwrap().insert(
                        new_sid.clone(),
                        GenaSubscriber {
                            sid: new_sid.clone(),
                            callback_url: cb,
                            service,
                            seq: 0,
                        },
                    );
                    self.send_initial_event(&new_sid);
                }
                new_sid
            };

            return OpenHomeHttpResponse {
                status: 200,
                content_type: "text/plain; charset=utf-8",
                headers: vec![
                    ("SID", sid),
                    ("TIMEOUT", "Second-1800".to_string()),
                ],
                body: String::new(),
            };
        }

        if method.eq_ignore_ascii_case("UNSUBSCRIBE") {
            if let Some(existing_sid) = sid_header.map(str::trim) {
                self.subscribers.lock().unwrap().remove(existing_sid);
            }
        }

        OpenHomeHttpResponse {
            status: 200,
            content_type: "text/plain; charset=utf-8",
            headers: Vec::new(),
            body: String::new(),
        }
    }

    fn handle_product(&self, soap_action: Option<&str>, body: &str) -> OpenHomeHttpResponse {
        let action = extract_soap_action(soap_action, body);
        let svc = OpenHomeService::Product.service_type();

        match action.as_str() {
            "Manufacturer" => soap_ok(
                svc,
                "Manufacturer",
                "<Name>rooU</Name><Info>rooU Audio</Info><Url>https://github.com/tzungli/rooU</Url><ImageUri></ImageUri>",
            ),
            "Model" => soap_ok(
                svc,
                "Model",
                "<Name>rooUpscaler</Name><Info>rooU Audio Upscaler OpenHome Renderer</Info><Url>https://github.com/tzungli/rooU</Url><ImageUri></ImageUri>",
            ),
            "Product" => {
                let st = self.state.lock().unwrap().clone();
                let args = format!(
                    "<Room>{}</Room><Name>{}</Name><Info>rooUpscaler OpenHome Receiver</Info><Url>https://github.com/tzungli/rooU</Url><ImageUri></ImageUri>",
                    xml_escape(&st.room_name),
                    xml_escape(&st.friendly_name)
                );
                soap_ok(svc, "Product", &args)
            }
            "Standby" => {
                let standby = if self.state.lock().unwrap().standby { 1 } else { 0 };
                soap_ok(svc, "Standby", &format!("<Value>{}</Value>", standby))
            }
            "SetStandby" => {
                let val = extract_xml_text(body, "Value").unwrap_or_default();
                let standby = parse_bool_str(&val);
                let should_stop = {
                    let mut st = self.state.lock().unwrap();
                    st.standby = standby;
                    if standby && st.transport_state != "Stopped" {
                        st.transport_state = "Stopped".to_string();
                        st.position_sec = 0.0;
                        true
                    } else {
                        false
                    }
                };
                if should_stop {
                    self.emit_cmd(OpenHomeRxCommand::Stop);
                    self.notify_service(OpenHomeService::Playlist);
                    self.notify_service(OpenHomeService::Time);
                }
                self.notify_service(OpenHomeService::Product);
                soap_ok(svc, "SetStandby", "")
            }
            "SourceCount" => soap_ok(svc, "SourceCount", "<Value>1</Value>"),
            "SourceXml" => {
                let raw = "<SourceList><Source><Name>Playlist</Name><Type>Playlist</Type><Visible>true</Visible><SystemName>Playlist</SystemName></Source></SourceList>";
                soap_ok(svc, "SourceXml", &format!("<Value>{}</Value>", xml_escape(raw)))
            }
            "SourceIndex" => soap_ok(svc, "SourceIndex", "<Value>0</Value>"),
            "SetSourceIndex" | "SetSourceIndexByName" => {
                self.notify_service(OpenHomeService::Product);
                soap_ok(svc, &action, "")
            }
            "Source" => soap_ok(
                svc,
                "Source",
                "<SystemName>Playlist</SystemName><Type>Playlist</Type><Name>Playlist</Name><Visible>1</Visible>",
            ),
            "Attributes" => soap_ok(svc, "Attributes", "<Value>Info Time Volume</Value>"),
            _ => soap_ok(svc, &action, ""),
        }
    }

    fn handle_playlist(&self, soap_action: Option<&str>, body: &str) -> OpenHomeHttpResponse {
        let action = extract_soap_action(soap_action, body);
        let svc = OpenHomeService::Playlist.service_type();

        match action.as_str() {
            "Play" => {
                enum PlayDecision {
                    Resume,
                    StartTrack(OpenHomeTrack),
                    Empty,
                }
                let decision = {
                    let mut st = self.state.lock().unwrap();
                    st.standby = false;
                    if st.transport_state == "Paused" && st.current_id != 0 {
                        st.transport_state = "Playing".to_string();
                        PlayDecision::Resume
                    } else if let Some(track) = find_track_by_id(&st.tracks, st.current_id) {
                        st.transport_state = "Playing".to_string();
                        st.position_sec = 0.0;
                        st.last_emitted_sec = 0;
                        st.track_count = st.track_count.wrapping_add(1);
                        st.details_count = st.details_count.wrapping_add(1);
                        PlayDecision::StartTrack(track)
                    } else if let Some(first) = st.tracks.first().cloned() {
                        st.current_id = first.id;
                        st.transport_state = "Playing".to_string();
                        st.position_sec = 0.0;
                        st.last_emitted_sec = 0;
                        st.track_count = st.track_count.wrapping_add(1);
                        st.details_count = st.details_count.wrapping_add(1);
                        PlayDecision::StartTrack(first)
                    } else {
                        st.current_id = 0;
                        st.transport_state = "Stopped".to_string();
                        PlayDecision::Empty
                    }
                };

                match decision {
                    PlayDecision::Resume => {
                        self.emit_cmd(OpenHomeRxCommand::Resume);
                    }
                    PlayDecision::StartTrack(track) => {
                        self.emit_play_track(&track, 0.0);
                        self.notify_service(OpenHomeService::Info);
                        self.notify_service(OpenHomeService::Time);
                    }
                    PlayDecision::Empty => {}
                }
                self.notify_service(OpenHomeService::Playlist);
                soap_ok(svc, "Play", "")
            }
            "Pause" => {
                {
                    let mut st = self.state.lock().unwrap();
                    if st.transport_state == "Playing" || st.transport_state == "Buffering" {
                        st.transport_state = "Paused".to_string();
                    }
                }
                self.emit_cmd(OpenHomeRxCommand::Pause);
                self.notify_service(OpenHomeService::Playlist);
                soap_ok(svc, "Pause", "")
            }
            "Stop" => {
                {
                    let mut st = self.state.lock().unwrap();
                    st.transport_state = "Stopped".to_string();
                    st.position_sec = 0.0;
                    st.last_emitted_sec = 0;
                }
                self.emit_cmd(OpenHomeRxCommand::Stop);
                self.notify_service(OpenHomeService::Playlist);
                self.notify_service(OpenHomeService::Time);
                soap_ok(svc, "Stop", "")
            }
            "Next" => {
                let next_opt = {
                    let mut st = self.state.lock().unwrap();
                    if let Some(next_idx) = compute_next_index(&mut st) {
                        let t = st.tracks[next_idx].clone();
                        st.current_id = t.id;
                        st.transport_state = "Playing".to_string();
                        st.position_sec = 0.0;
                        st.last_emitted_sec = 0;
                        st.track_count = st.track_count.wrapping_add(1);
                        st.details_count = st.details_count.wrapping_add(1);
                        Some(t)
                    } else {
                        st.transport_state = "Stopped".to_string();
                        st.position_sec = 0.0;
                        st.last_emitted_sec = 0;
                        None
                    }
                };
                if let Some(t) = next_opt {
                    self.emit_play_track(&t, 0.0);
                } else {
                    self.emit_cmd(OpenHomeRxCommand::Stop);
                }
                self.notify_service(OpenHomeService::Playlist);
                self.notify_service(OpenHomeService::Info);
                self.notify_service(OpenHomeService::Time);
                soap_ok(svc, "Next", "")
            }
            "Previous" => {
                let prev_opt = {
                    let mut st = self.state.lock().unwrap();
                    if let Some(prev_idx) = compute_previous_index(&st) {
                        let t = st.tracks[prev_idx].clone();
                        st.current_id = t.id;
                        st.transport_state = "Playing".to_string();
                        st.position_sec = 0.0;
                        st.last_emitted_sec = 0;
                        st.track_count = st.track_count.wrapping_add(1);
                        st.details_count = st.details_count.wrapping_add(1);
                        Some(t)
                    } else {
                        None
                    }
                };
                if let Some(t) = prev_opt {
                    self.emit_play_track(&t, 0.0);
                    self.notify_service(OpenHomeService::Playlist);
                    self.notify_service(OpenHomeService::Info);
                    self.notify_service(OpenHomeService::Time);
                }
                soap_ok(svc, "Previous", "")
            }
            "SetRepeat" => {
                let val = extract_xml_text(body, "Value").unwrap_or_default();
                self.state.lock().unwrap().repeat = parse_bool_str(&val);
                self.notify_service(OpenHomeService::Playlist);
                soap_ok(svc, "SetRepeat", "")
            }
            "Repeat" => {
                let v = if self.state.lock().unwrap().repeat { 1 } else { 0 };
                soap_ok(svc, "Repeat", &format!("<Value>{}</Value>", v))
            }
            "SetShuffle" => {
                let val = extract_xml_text(body, "Value").unwrap_or_default();
                self.state.lock().unwrap().shuffle = parse_bool_str(&val);
                self.notify_service(OpenHomeService::Playlist);
                soap_ok(svc, "SetShuffle", "")
            }
            "Shuffle" => {
                let v = if self.state.lock().unwrap().shuffle { 1 } else { 0 };
                soap_ok(svc, "Shuffle", &format!("<Value>{}</Value>", v))
            }
            "SeekSecondAbsolute" => {
                if let Some(sec) = extract_xml_text(body, "Value").and_then(|s| s.trim().parse::<f64>().ok()) {
                    let target = sec.max(0.0);
                    {
                        let mut st = self.state.lock().unwrap();
                        st.position_sec = target;
                        st.last_emitted_sec = target.floor() as u32;
                    }
                    self.emit_cmd(OpenHomeRxCommand::Seek { seconds: target });
                    self.notify_service(OpenHomeService::Time);
                }
                soap_ok(svc, "SeekSecondAbsolute", "")
            }
            "SeekSecondRelative" => {
                if let Some(delta) = extract_xml_text(body, "Value").and_then(|s| s.trim().parse::<f64>().ok()) {
                    let target = {
                        let mut st = self.state.lock().unwrap();
                        let t = (st.position_sec + delta).max(0.0);
                        st.position_sec = t;
                        st.last_emitted_sec = t.floor() as u32;
                        t
                    };
                    self.emit_cmd(OpenHomeRxCommand::Seek { seconds: target });
                    self.notify_service(OpenHomeService::Time);
                }
                soap_ok(svc, "SeekSecondRelative", "")
            }
            "SeekId" => {
                let id = extract_xml_text(body, "Value")
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .unwrap_or(0);
                let track_opt = {
                    let mut st = self.state.lock().unwrap();
                    if let Some(track) = find_track_by_id(&st.tracks, id) {
                        st.standby = false;
                        st.current_id = track.id;
                        st.transport_state = "Playing".to_string();
                        st.position_sec = 0.0;
                        st.last_emitted_sec = 0;
                        st.track_count = st.track_count.wrapping_add(1);
                        st.details_count = st.details_count.wrapping_add(1);
                        Some(track)
                    } else {
                        None
                    }
                };
                if let Some(track) = track_opt {
                    self.emit_play_track(&track, 0.0);
                    self.notify_service(OpenHomeService::Playlist);
                    self.notify_service(OpenHomeService::Info);
                    self.notify_service(OpenHomeService::Time);
                }
                soap_ok(svc, "SeekId", "")
            }
            "SeekIndex" => {
                let idx = extract_xml_text(body, "Value")
                    .and_then(|s| s.trim().parse::<usize>().ok());
                let track_opt = if let Some(idx) = idx {
                    let mut st = self.state.lock().unwrap();
                    if let Some(track) = st.tracks.get(idx).cloned() {
                        st.standby = false;
                        st.current_id = track.id;
                        st.transport_state = "Playing".to_string();
                        st.position_sec = 0.0;
                        st.last_emitted_sec = 0;
                        st.track_count = st.track_count.wrapping_add(1);
                        st.details_count = st.details_count.wrapping_add(1);
                        Some(track)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(track) = track_opt {
                    self.emit_play_track(&track, 0.0);
                    self.notify_service(OpenHomeService::Playlist);
                    self.notify_service(OpenHomeService::Info);
                    self.notify_service(OpenHomeService::Time);
                }
                soap_ok(svc, "SeekIndex", "")
            }
            "TransportState" => {
                let val = self.state.lock().unwrap().transport_state.clone();
                soap_ok(svc, "TransportState", &format!("<Value>{}</Value>", xml_escape(&val)))
            }
            "Id" => {
                let id = self.state.lock().unwrap().current_id;
                soap_ok(svc, "Id", &format!("<Value>{}</Value>", id))
            }
            "Read" => {
                let id = extract_xml_text(body, "Id")
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .unwrap_or(0);
                let track_opt = {
                    let st = self.state.lock().unwrap();
                    find_track_by_id(&st.tracks, id)
                };
                if let Some(track) = track_opt {
                    let args = format!(
                        "<Uri>{}</Uri><Metadata>{}</Metadata>",
                        xml_escape(&track.uri),
                        xml_escape(&track.metadata)
                    );
                    soap_ok(svc, "Read", &args)
                } else {
                    soap_ok(svc, "Read", "<Uri></Uri><Metadata></Metadata>")
                }
            }
            "ReadList" => {
                let id_list = extract_xml_text(body, "IdList").unwrap_or_default();
                let st = self.state.lock().unwrap();
                let mut entries = String::from("<TrackList>");
                for tok in id_list.split_whitespace() {
                    if let Ok(id) = tok.parse::<u32>() {
                        if let Some(t) = find_track_by_id(&st.tracks, id) {
                            entries.push_str(&format!(
                                "<Entry><Id>{}</Id><Uri>{}</Uri><Metadata>{}</Metadata></Entry>",
                                t.id,
                                xml_escape(&t.uri),
                                xml_escape(&t.metadata)
                            ));
                        }
                    }
                }
                entries.push_str("</TrackList>");
                soap_ok(
                    svc,
                    "ReadList",
                    &format!("<TrackList>{}</TrackList>", xml_escape(&entries)),
                )
            }
            "Insert" => {
                let after_id = extract_xml_text(body, "AfterId")
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .unwrap_or(0);
                let uri = extract_xml_text(body, "Uri").unwrap_or_default();
                let metadata = extract_xml_text(body, "Metadata").unwrap_or_default();
                let (title, artist, album, cover_url) = parse_didl_metadata(&metadata, &uri);

                let new_id = {
                    let mut st = self.state.lock().unwrap();
                    if st.tracks.len() >= TRACKS_MAX as usize {
                        0
                    } else {
                        let id = st.next_track_id.max(1);
                        st.next_track_id = id.wrapping_add(1).max(1);
                        let track = OpenHomeTrack {
                            id,
                            uri,
                            metadata,
                            title,
                            artist,
                            album,
                            cover_url,
                        };
                        if after_id == 0 {
                            st.tracks.insert(0, track);
                        } else if let Some(pos) = st.tracks.iter().position(|t| t.id == after_id) {
                            st.tracks.insert(pos + 1, track);
                        } else {
                            st.tracks.push(track);
                        }
                        st.id_array_token = st.id_array_token.wrapping_add(1);
                        id
                    }
                };
                self.notify_service(OpenHomeService::Playlist);
                soap_ok(svc, "Insert", &format!("<NewId>{}</NewId>", new_id))
            }
            "DeleteId" => {
                let id = extract_xml_text(body, "Value")
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .unwrap_or(0);
                let deleted_current = {
                    let mut st = self.state.lock().unwrap();
                    let before_len = st.tracks.len();
                    st.tracks.retain(|t| t.id != id);
                    if st.tracks.len() != before_len {
                        st.id_array_token = st.id_array_token.wrapping_add(1);
                    }
                    if st.current_id == id {
                        st.current_id = 0;
                        st.transport_state = "Stopped".to_string();
                        st.position_sec = 0.0;
                        st.last_emitted_sec = 0;
                        true
                    } else {
                        false
                    }
                };
                if deleted_current {
                    self.emit_cmd(OpenHomeRxCommand::Stop);
                    self.notify_service(OpenHomeService::Info);
                    self.notify_service(OpenHomeService::Time);
                }
                self.notify_service(OpenHomeService::Playlist);
                soap_ok(svc, "DeleteId", "")
            }
            "DeleteAll" => {
                let had_active = {
                    let mut st = self.state.lock().unwrap();
                    let active = st.current_id != 0 || st.transport_state != "Stopped";
                    if !st.tracks.is_empty() {
                        st.tracks.clear();
                        st.id_array_token = st.id_array_token.wrapping_add(1);
                    }
                    st.current_id = 0;
                    st.transport_state = "Stopped".to_string();
                    st.position_sec = 0.0;
                    st.last_emitted_sec = 0;
                    active
                };
                if had_active {
                    self.emit_cmd(OpenHomeRxCommand::Stop);
                    self.notify_service(OpenHomeService::Info);
                    self.notify_service(OpenHomeService::Time);
                }
                self.notify_service(OpenHomeService::Playlist);
                soap_ok(svc, "DeleteAll", "")
            }
            "TracksMax" => soap_ok(svc, "TracksMax", &format!("<Value>{}</Value>", TRACKS_MAX)),
            "IdArray" => {
                let (token, encoded) = {
                    let st = self.state.lock().unwrap();
                    (st.id_array_token, encode_id_array_base64(&st.tracks))
                };
                soap_ok(
                    svc,
                    "IdArray",
                    &format!("<Token>{}</Token><Array>{}</Array>", token, encoded),
                )
            }
            "IdArrayChanged" => {
                let client_tok = extract_xml_text(body, "Token")
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .unwrap_or(0);
                let cur_tok = self.state.lock().unwrap().id_array_token;
                let changed = if client_tok != cur_tok { 1 } else { 0 };
                soap_ok(svc, "IdArrayChanged", &format!("<Value>{}</Value>", changed))
            }
            "ProtocolInfo" => soap_ok(
                svc,
                "ProtocolInfo",
                &format!("<Value>{}</Value>", xml_escape(SINK_PROTOCOL_INFO)),
            ),
            _ => soap_ok(svc, &action, ""),
        }
    }

    fn handle_info(&self, soap_action: Option<&str>) -> OpenHomeHttpResponse {
        let action = extract_soap_action(soap_action, "");
        let svc = OpenHomeService::Info.service_type();
        let st = self.state.lock().unwrap().clone();
        let current_track = find_track_by_id(&st.tracks, st.current_id);

        match action.as_str() {
            "Counters" => soap_ok(
                svc,
                "Counters",
                &format!(
                    "<TrackCount>{}</TrackCount><DetailsCount>{}</DetailsCount><MetatextCount>{}</MetatextCount>",
                    st.track_count, st.details_count, st.metatext_count
                ),
            ),
            "Track" => {
                if let Some(t) = current_track {
                    soap_ok(
                        svc,
                        "Track",
                        &format!(
                            "<Uri>{}</Uri><Metadata>{}</Metadata>",
                            xml_escape(&t.uri),
                            xml_escape(&t.metadata)
                        ),
                    )
                } else {
                    soap_ok(svc, "Track", "<Uri></Uri><Metadata></Metadata>")
                }
            }
            "Details" => {
                let codec = current_track
                    .as_ref()
                    .map(|t| infer_codec_name(&t.uri))
                    .unwrap_or("");
                let dur = st.duration_sec.max(0.0).floor() as u32;
                let sr = st.sample_rate;
                let bd = if st.bit_depth > 0 { st.bit_depth } else if sr > 0 { 24 } else { 0 };
                let lossless = if codec.eq_ignore_ascii_case("MP3") || codec.eq_ignore_ascii_case("AAC") {
                    0
                } else {
                    1
                };
                soap_ok(
                    svc,
                    "Details",
                    &format!(
                        "<Duration>{}</Duration><BitRate>0</BitRate><BitDepth>{}</BitDepth><SampleRate>{}</SampleRate><Lossless>{}</Lossless><CodecName>{}</CodecName>",
                        dur,
                        bd,
                        sr,
                        lossless,
                        xml_escape(codec)
                    ),
                )
            }
            "Metatext" => soap_ok(svc, "Metatext", "<Value></Value>"),
            _ => soap_ok(svc, &action, ""),
        }
    }

    fn handle_time(&self, soap_action: Option<&str>) -> OpenHomeHttpResponse {
        let action = extract_soap_action(soap_action, "");
        let svc = OpenHomeService::Time.service_type();
        let st = self.state.lock().unwrap();
        match action.as_str() {
            "Time" => {
                let dur = st.duration_sec.max(0.0).floor() as u32;
                let sec = st.position_sec.max(0.0).floor() as u32;
                soap_ok(
                    svc,
                    "Time",
                    &format!(
                        "<TrackCount>{}</TrackCount><Duration>{}</Duration><Seconds>{}</Seconds>",
                        st.track_count, dur, sec
                    ),
                )
            }
            _ => soap_ok(svc, &action, ""),
        }
    }

    fn handle_volume(&self, soap_action: Option<&str>, body: &str) -> OpenHomeHttpResponse {
        let action = extract_soap_action(soap_action, body);
        let svc = OpenHomeService::Volume.service_type();

        match action.as_str() {
            "Characteristics" => soap_ok(
                svc,
                "Characteristics",
                "<VolumeMax>100</VolumeMax><VolumeUnity>100</VolumeUnity><VolumeSteps>100</VolumeSteps><VolumeMilliDbPerStep>0</VolumeMilliDbPerStep><BalanceMax>0</BalanceMax><FadeMax>0</FadeMax>",
            ),
            "SetVolume" => {
                if let Some(v) = extract_xml_text(body, "Value").and_then(|s| s.trim().parse::<u8>().ok()) {
                    let clamped = v.min(100);
                    self.state.lock().unwrap().volume = clamped;
                    self.emit_cmd(OpenHomeRxCommand::Volume(clamped));
                    self.notify_service(OpenHomeService::Volume);
                }
                soap_ok(svc, "SetVolume", "")
            }
            "VolumeInc" => {
                let next = {
                    let mut st = self.state.lock().unwrap();
                    st.volume = st.volume.saturating_add(1).min(100);
                    st.volume
                };
                self.emit_cmd(OpenHomeRxCommand::Volume(next));
                self.notify_service(OpenHomeService::Volume);
                soap_ok(svc, "VolumeInc", "")
            }
            "VolumeDec" => {
                let next = {
                    let mut st = self.state.lock().unwrap();
                    st.volume = st.volume.saturating_sub(1);
                    st.volume
                };
                self.emit_cmd(OpenHomeRxCommand::Volume(next));
                self.notify_service(OpenHomeService::Volume);
                soap_ok(svc, "VolumeDec", "")
            }
            "Volume" | "VolumeLimit" => {
                let vol = if action == "VolumeLimit" {
                    100
                } else {
                    self.state.lock().unwrap().volume
                };
                soap_ok(svc, &action, &format!("<Value>{}</Value>", vol))
            }
            "SetBalance" | "SetFade" => soap_ok(svc, &action, ""),
            "Balance" | "Fade" => soap_ok(svc, &action, "<Value>0</Value>"),
            "Mute" => {
                let muted = if self.state.lock().unwrap().muted { 1 } else { 0 };
                soap_ok(svc, "Mute", &format!("<Value>{}</Value>", muted))
            }
            "SetMute" => {
                if let Some(m) = extract_xml_text(body, "Value") {
                    let muted = parse_bool_str(&m);
                    self.state.lock().unwrap().muted = muted;
                    self.emit_cmd(OpenHomeRxCommand::Mute(muted));
                    self.notify_service(OpenHomeService::Volume);
                }
                soap_ok(svc, "SetMute", "")
            }
            _ => soap_ok(svc, &action, ""),
        }
    }

    fn emit_play_track(&self, track: &OpenHomeTrack, start_sec: f64) {
        self.emit_cmd(OpenHomeRxCommand::PlayTrack {
            track_id: track.id,
            uri: track.uri.clone(),
            title: track.title.clone(),
            artist: track.artist.clone(),
            album: track.album.clone(),
            cover_url: track.cover_url.clone(),
            start_sec,
        });
    }

    fn build_event_propertyset(&self, service: OpenHomeService) -> String {
        let st = self.state.lock().unwrap();
        let inner = match service {
            OpenHomeService::Product => {
                let standby = if st.standby { 1 } else { 0 };
                let source_xml = "<SourceList><Source><Name>Playlist</Name><Type>Playlist</Type><Visible>true</Visible><SystemName>Playlist</SystemName></Source></SourceList>";
                format!(
                    "<e:property><ManufacturerName>rooU</ManufacturerName></e:property><e:property><ManufacturerInfo>rooU Audio</ManufacturerInfo></e:property><e:property><ManufacturerUrl>https://github.com/tzungli/rooU</ManufacturerUrl></e:property><e:property><ManufacturerImageUri></ManufacturerImageUri></e:property><e:property><ModelName>rooUpscaler</ModelName></e:property><e:property><ModelInfo>rooU Audio Upscaler OpenHome Renderer</ModelInfo></e:property><e:property><ModelUrl>https://github.com/tzungli/rooU</ModelUrl></e:property><e:property><ModelImageUri></ModelImageUri></e:property><e:property><ProductRoom>{}</ProductRoom></e:property><e:property><ProductName>{}</ProductName></e:property><e:property><ProductInfo>rooUpscaler OpenHome Receiver</ProductInfo></e:property><e:property><ProductUrl>https://github.com/tzungli/rooU</ProductUrl></e:property><e:property><ProductImageUri></ProductImageUri></e:property><e:property><Standby>{}</Standby></e:property><e:property><SourceIndex>0</SourceIndex></e:property><e:property><SourceCount>1</SourceCount></e:property><e:property><SourceXml>{}</SourceXml></e:property><e:property><Attributes>Info Time Volume</Attributes></e:property>",
                    xml_escape(&st.room_name),
                    xml_escape(&st.friendly_name),
                    standby,
                    xml_escape(source_xml)
                )
            }
            OpenHomeService::Playlist => {
                let id_array = encode_id_array_base64(&st.tracks);
                let repeat = if st.repeat { 1 } else { 0 };
                let shuffle = if st.shuffle { 1 } else { 0 };
                format!(
                    "<e:property><TransportState>{}</TransportState></e:property><e:property><Repeat>{}</Repeat></e:property><e:property><Shuffle>{}</Shuffle></e:property><e:property><Id>{}</Id></e:property><e:property><TracksMax>{}</TracksMax></e:property><e:property><ProtocolInfo>{}</ProtocolInfo></e:property><e:property><IdArray>{}</IdArray></e:property>",
                    xml_escape(&st.transport_state),
                    repeat,
                    shuffle,
                    st.current_id,
                    TRACKS_MAX,
                    xml_escape(SINK_PROTOCOL_INFO),
                    id_array
                )
            }
            OpenHomeService::Info => {
                let current_track = find_track_by_id(&st.tracks, st.current_id);
                let (uri, meta, codec) = if let Some(t) = current_track {
                    (t.uri.clone(), t.metadata.clone(), infer_codec_name(&t.uri))
                } else {
                    (String::new(), String::new(), "")
                };
                let dur = st.duration_sec.max(0.0).floor() as u32;
                let sr = st.sample_rate;
                let bd = if st.bit_depth > 0 { st.bit_depth } else if sr > 0 { 24 } else { 0 };
                let lossless = if codec.eq_ignore_ascii_case("MP3") || codec.eq_ignore_ascii_case("AAC") {
                    0
                } else {
                    1
                };
                format!(
                    "<e:property><TrackCount>{}</TrackCount></e:property><e:property><DetailsCount>{}</DetailsCount></e:property><e:property><MetatextCount>{}</MetatextCount></e:property><e:property><Uri>{}</Uri></e:property><e:property><Metadata>{}</Metadata></e:property><e:property><Duration>{}</Duration></e:property><e:property><BitRate>0</BitRate></e:property><e:property><BitDepth>{}</BitDepth></e:property><e:property><SampleRate>{}</SampleRate></e:property><e:property><Lossless>{}</Lossless></e:property><e:property><CodecName>{}</CodecName></e:property><e:property><Metatext></Metatext></e:property>",
                    st.track_count,
                    st.details_count,
                    st.metatext_count,
                    xml_escape(&uri),
                    xml_escape(&meta),
                    dur,
                    bd,
                    sr,
                    lossless,
                    xml_escape(codec)
                )
            }
            OpenHomeService::Time => {
                let dur = st.duration_sec.max(0.0).floor() as u32;
                let sec = st.position_sec.max(0.0).floor() as u32;
                format!(
                    "<e:property><TrackCount>{}</TrackCount></e:property><e:property><Duration>{}</Duration></e:property><e:property><Seconds>{}</Seconds></e:property>",
                    st.track_count, dur, sec
                )
            }
            OpenHomeService::Volume => {
                let muted = if st.muted { 1 } else { 0 };
                format!(
                    "<e:property><Volume>{}</Volume></e:property><e:property><Mute>{}</Mute></e:property><e:property><Balance>0</Balance></e:property><e:property><Fade>0</Fade></e:property><e:property><VolumeLimit>100</VolumeLimit></e:property>",
                    st.volume, muted
                )
            }
        };

        format!(
            r#"<?xml version="1.0" encoding="utf-8"?><e:propertyset xmlns:e="urn:schemas-upnp-org:event-1-0">{}</e:propertyset>"#,
            inner
        )
    }

    fn send_initial_event(&self, sid: &str) {
        let target = {
            let mut subs = self.subscribers.lock().unwrap();
            subs.get_mut(sid).map(|sub| {
                let seq = sub.seq;
                sub.seq = sub.seq.wrapping_add(1);
                (sub.sid.clone(), sub.callback_url.clone(), sub.service, seq)
            })
        };
        if let Some((sid, cb, service, seq)) = target {
            let xml = self.build_event_propertyset(service);
            self.dispatch_notify(sid, cb, seq, xml);
        }
    }

    fn notify_service(&self, service: OpenHomeService) {
        let targets: Vec<(String, String, u32)> = {
            let mut subs = self.subscribers.lock().unwrap();
            subs.values_mut()
                .filter(|s| s.service == service)
                .map(|s| {
                    let seq = s.seq;
                    s.seq = s.seq.wrapping_add(1);
                    (s.sid.clone(), s.callback_url.clone(), seq)
                })
                .collect()
        };
        if targets.is_empty() {
            return;
        }
        let xml = self.build_event_propertyset(service);
        for (sid, cb, seq) in targets {
            self.dispatch_notify(sid, cb, seq, xml.clone());
        }
    }

    fn dispatch_notify(&self, sid: String, callback_url: String, seq: u32, xml: String) {
        if self.notify_in_flight.load(Ordering::Relaxed) >= 16 {
            return;
        }
        let Some(handle) = self.runtime_handle.lock().unwrap().clone() else {
            return;
        };
        let Ok(notify_method) = reqwest::Method::from_bytes(b"NOTIFY") else {
            return;
        };
        let client = self.notify_client.clone();
        let in_flight = Arc::clone(&self.notify_in_flight);
        in_flight.fetch_add(1, Ordering::Relaxed);
        handle.spawn(async move {
            let _ = client
                .request(notify_method, &callback_url)
                .header("CONTENT-TYPE", "text/xml; charset=\"utf-8\"")
                .header("NT", "upnp:event")
                .header("NTS", "upnp:propchange")
                .header("SID", sid)
                .header("SEQ", seq.to_string())
                .body(xml)
                .send()
                .await;
            in_flight.fetch_sub(1, Ordering::Relaxed);
        });
    }
}

fn find_track_by_id(tracks: &[OpenHomeTrack], id: u32) -> Option<OpenHomeTrack> {
    if id == 0 {
        return None;
    }
    tracks.iter().find(|t| t.id == id).cloned()
}

pub fn encode_id_array_base64(tracks: &[OpenHomeTrack]) -> String {
    let mut bytes = Vec::with_capacity(tracks.len() * 4);
    for t in tracks {
        bytes.extend_from_slice(&t.id.to_be_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(&bytes)
}

fn compute_next_index(st: &mut OpenHomeState) -> Option<usize> {
    let len = st.tracks.len();
    if len == 0 {
        return None;
    }
    if st.shuffle && len > 1 {
        let cur_idx = st.tracks.iter().position(|t| t.id == st.current_id);
        st.shuffle_cursor = st
            .shuffle_cursor
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut pick = ((st.shuffle_cursor >> 32) as usize) % len;
        if Some(pick) == cur_idx {
            pick = (pick + 1) % len;
        }
        return Some(pick);
    }
    if let Some(cur_idx) = st.tracks.iter().position(|t| t.id == st.current_id) {
        if cur_idx + 1 < len {
            Some(cur_idx + 1)
        } else if st.repeat {
            Some(0)
        } else {
            None
        }
    } else {
        Some(0)
    }
}

fn compute_previous_index(st: &OpenHomeState) -> Option<usize> {
    let len = st.tracks.len();
    if len == 0 {
        return None;
    }
    if let Some(cur_idx) = st.tracks.iter().position(|t| t.id == st.current_id) {
        if cur_idx > 0 {
            Some(cur_idx - 1)
        } else if st.repeat {
            Some(len - 1)
        } else {
            Some(0)
        }
    } else {
        Some(0)
    }
}

fn normalize_transport_state(raw: &str) -> &'static str {
    match raw.trim().to_ascii_uppercase().as_str() {
        "PLAYING" => "Playing",
        "PAUSED_PLAYBACK" | "PAUSED" => "Paused",
        "TRANSITIONING" | "BUFFERING" => "Buffering",
        _ => "Stopped",
    }
}

fn parse_bool_str(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
}

fn parse_gena_callback_url(raw: &str) -> Option<String> {
    let start = raw.find('<')?;
    let rest = &raw[start + 1..];
    let end = rest.find('>')?;
    let url = rest[..end].trim();
    if url.starts_with("http://") || url.starts_with("https://") {
        Some(url.to_string())
    } else {
        None
    }
}

fn infer_codec_name(uri: &str) -> &'static str {
    let path_part = uri.split('?').next().unwrap_or(uri);
    let ext = path_part
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "flac" => "FLAC",
        "wav" => "WAV",
        "aif" | "aiff" => "AIFF",
        "dsf" | "dff" => "DSD",
        "m4a" | "alac" => "ALAC",
        "aac" => "AAC",
        "mp3" => "MP3",
        "ogg" | "opus" => "OGG",
        _ => "PCM",
    }
}

fn scpd_ok(body: &'static str) -> OpenHomeHttpResponse {
    OpenHomeHttpResponse {
        status: 200,
        content_type: "text/xml; charset=\"utf-8\"",
        headers: Vec::new(),
        body: body.to_string(),
    }
}

fn soap_ok(service_type: &str, action: &str, inner: &str) -> OpenHomeHttpResponse {
    let body = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" s:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/">
  <s:Body>
    <u:{action}Response xmlns:u="{service_type}">{inner}</u:{action}Response>
  </s:Body>
</s:Envelope>"#
    );
    OpenHomeHttpResponse {
        status: 200,
        content_type: "text/xml; charset=\"utf-8\"",
        headers: vec![("EXT", String::new())],
        body,
    }
}

fn resolve_host_for_xml(host_header: Option<&str>, fallback_port: u16) -> String {
    if let Some(h) = host_header {
        let trimmed = h.trim();
        if !trimmed.is_empty() && !trimmed.starts_with("127.0.0.1") && !trimmed.starts_with("localhost") {
            return trimmed.to_string();
        }
    }
    let ip = detect_lan_ipv4_for_target("");
    format!("{}:{}", ip, fallback_port)
}

fn extract_soap_action(header: Option<&str>, body: &str) -> String {
    if let Some(h) = header {
        let trimmed = h.trim().trim_matches('"');
        if let Some((_, act)) = trimmed.rsplit_once('#') {
            return act.trim().to_string();
        }
    }
    if let Ok(doc) = roxmltree::Document::parse(body) {
        for node in doc.descendants().filter(|n| n.is_element()) {
            if node.tag_name().name().eq_ignore_ascii_case("Body") {
                if let Some(first_elem) = node.children().find(|c| c.is_element()) {
                    return first_elem.tag_name().name().to_string();
                }
            }
        }
    }
    String::new()
}

fn extract_xml_text(xml: &str, tag_local_name: &str) -> Option<String> {
    let doc = roxmltree::Document::parse(xml).ok()?;
    for node in doc.descendants().filter(|n| n.is_element()) {
        if node.tag_name().name().eq_ignore_ascii_case(tag_local_name) {
            return Some(node.text().unwrap_or_default().to_string());
        }
    }
    None
}

fn parse_didl_metadata(didl_xml: &str, fallback_uri: &str) -> (String, String, String, Option<String>) {
    let mut title = String::new();
    let mut artist = String::new();
    let mut album = String::new();
    let mut cover_url: Option<String> = None;

    if let Ok(doc) = roxmltree::Document::parse(didl_xml) {
        for node in doc.descendants().filter(|n| n.is_element()) {
            match node.tag_name().name() {
                "title" if title.is_empty() => {
                    title = node.text().unwrap_or_default().trim().to_string();
                }
                "artist" | "creator" if artist.is_empty() => {
                    artist = node.text().unwrap_or_default().trim().to_string();
                }
                "album" if album.is_empty() => {
                    album = node.text().unwrap_or_default().trim().to_string();
                }
                "albumArtURI" | "icon" if cover_url.is_none() => {
                    let u = node.text().unwrap_or_default().trim();
                    if !u.is_empty() {
                        cover_url = Some(u.to_string());
                    }
                }
                _ => {}
            }
        }
    }

    if title.is_empty() {
        title = fallback_uri
            .rsplit('/')
            .next()
            .unwrap_or("OpenHome Stream")
            .split('?')
            .next()
            .unwrap_or("OpenHome Stream")
            .to_string();
    }
    (title, artist, album, cover_url)
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn ssdp_notification_targets() -> [(&'static str, String); 8] {
    [
        ("upnp:rootdevice", format!("{}::upnp:rootdevice", OPENHOME_RX_UDN)),
        (OPENHOME_RX_UDN, OPENHOME_RX_UDN.to_string()),
        (
            "urn:av-openhome-org:device:Source:1",
            format!("{}::urn:av-openhome-org:device:Source:1", OPENHOME_RX_UDN),
        ),
        (
            "urn:av-openhome-org:service:Product:1",
            format!("{}::urn:av-openhome-org:service:Product:1", OPENHOME_RX_UDN),
        ),
        (
            "urn:av-openhome-org:service:Playlist:1",
            format!("{}::urn:av-openhome-org:service:Playlist:1", OPENHOME_RX_UDN),
        ),
        (
            "urn:av-openhome-org:service:Info:1",
            format!("{}::urn:av-openhome-org:service:Info:1", OPENHOME_RX_UDN),
        ),
        (
            "urn:av-openhome-org:service:Time:1",
            format!("{}::urn:av-openhome-org:service:Time:1", OPENHOME_RX_UDN),
        ),
        (
            "urn:av-openhome-org:service:Volume:1",
            format!("{}::urn:av-openhome-org:service:Volume:1", OPENHOME_RX_UDN),
        ),
    ]
}

async fn send_ssdp_notify_all(nts: &str, http_port: u16, friendly_name: &str) {
    let mut ifaces = list_local_ipv4_interfaces();
    if ifaces.is_empty() {
        ifaces.push(Ipv4Addr::UNSPECIFIED);
    }
    let dest = SocketAddr::V4(SocketAddrV4::new(SSDP_MULTICAST_V4, SSDP_PORT));

    for iface in ifaces {
        let Ok(sock) = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP)) else {
            continue;
        };
        let _ = sock.set_reuse_address(true);
        let _ = sock.set_multicast_ttl_v4(4);
        let _ = sock.set_multicast_if_v4(&iface);
        if sock.bind(&SocketAddrV4::new(iface, 0).into()).is_err() {
            continue;
        }
        let _ = sock.set_nonblocking(true);
        let std_sock: std::net::UdpSocket = sock.into();
        let Ok(udp) = UdpSocket::from_std(std_sock) else {
            continue;
        };

        let location = format!("http://{}:{}/oh-rx/device.xml", iface, http_port);
        for (nt, usn) in ssdp_notification_targets() {
            let pkt = if nts == "ssdp:alive" {
                format!(
                    "NOTIFY * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nCACHE-CONTROL: max-age=1800\r\nLOCATION: {}\r\nNT: {}\r\nNTS: ssdp:alive\r\nSERVER: Windows/10 UPnP/1.0 rooUpscaler-OpenHome/1.0 ({})\r\nUSN: {}\r\n\r\n",
                    location, nt, friendly_name, usn
                )
            } else {
                format!(
                    "NOTIFY * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nNT: {}\r\nNTS: ssdp:byebye\r\nUSN: {}\r\n\r\n",
                    nt, usn
                )
            };
            let _ = udp.send_to(pkt.as_bytes(), dest).await;
        }
    }
}

fn create_ssdp_multicast_listener() -> Option<UdpSocket> {
    let sock = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP)).ok()?;
    sock.set_reuse_address(true).ok()?;
    sock.bind(&SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, SSDP_PORT).into())
        .ok()?;
    let ifaces = list_local_ipv4_interfaces();
    if ifaces.is_empty() {
        let _ = sock.join_multicast_v4(&SSDP_MULTICAST_V4, &Ipv4Addr::UNSPECIFIED);
    } else {
        for iface in ifaces {
            let _ = sock.join_multicast_v4(&SSDP_MULTICAST_V4, &iface);
        }
    }
    sock.set_nonblocking(true).ok()?;
    let std_sock: std::net::UdpSocket = sock.into();
    UdpSocket::from_std(std_sock).ok()
}

fn parse_msearch_st(packet: &str) -> Option<String> {
    let first_line = packet.lines().next()?.trim();
    if !first_line.to_ascii_uppercase().starts_with("M-SEARCH") {
        return None;
    }
    for line in packet.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("st") {
                return Some(v.trim().to_string());
            }
        }
    }
    None
}

async fn run_ssdp_responder(
    http_port: u16,
    state: Arc<Mutex<OpenHomeState>>,
    stop_flag: Arc<AtomicBool>,
) {
    let friendly_name = state.lock().unwrap().friendly_name.clone();
    send_ssdp_notify_all("ssdp:alive", http_port, &friendly_name).await;

    let Some(listener) = create_ssdp_multicast_listener() else {
        tracing::warn!("Could not bind SSDP port 1900 for OpenHome receiver M-SEARCH; alive announcements only");
        while !stop_flag.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_secs(30)).await;
            if !stop_flag.load(Ordering::SeqCst) {
                let name = state.lock().unwrap().friendly_name.clone();
                send_ssdp_notify_all("ssdp:alive", http_port, &name).await;
            }
        }
        return;
    };

    let mut announce_tick = tokio::time::interval(Duration::from_secs(40));
    let mut buf = [0u8; 4096];

    while !stop_flag.load(Ordering::SeqCst) {
        tokio::select! {
            _ = announce_tick.tick() => {
                let name = state.lock().unwrap().friendly_name.clone();
                send_ssdp_notify_all("ssdp:alive", http_port, &name).await;
            }
            recv = listener.recv_from(&mut buf) => {
                let Ok((n, peer)) = recv else { continue };
                let text = String::from_utf8_lossy(&buf[..n]);
                let Some(st) = parse_msearch_st(&text) else { continue };
                let peer_ip = match peer {
                    SocketAddr::V4(v4) => v4.ip().to_string(),
                    SocketAddr::V6(_) => String::new(),
                };
                let lan_ip = detect_lan_ipv4_for_target(&peer_ip);
                let location = format!("http://{}:{}/oh-rx/device.xml", lan_ip, http_port);
                let st_low = st.to_ascii_lowercase();

                for (target_st, usn) in ssdp_notification_targets() {
                    if st_low == "ssdp:all" || target_st.eq_ignore_ascii_case(&st) {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nCACHE-CONTROL: max-age=1800\r\nEXT:\r\nLOCATION: {}\r\nSERVER: Windows/10 UPnP/1.0 rooUpscaler-OpenHome/1.0\r\nST: {}\r\nUSN: {}\r\n\r\n",
                            location, target_st, usn
                        );
                        let _ = listener.send_to(resp.as_bytes(), peer).await;
                    }
                }
            }
        }
    }
}

fn build_device_xml(host: &str, friendly_name: &str) -> String {
    let escaped_name = xml_escape(friendly_name);
    format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<root xmlns="urn:schemas-upnp-org:device-1-0">
  <specVersion>
    <major>1</major>
    <minor>0</minor>
  </specVersion>
  <URLBase>http://{host}</URLBase>
  <device>
    <deviceType>urn:av-openhome-org:device:Source:1</deviceType>
    <friendlyName>{escaped_name}</friendlyName>
    <manufacturer>rooU</manufacturer>
    <manufacturerURL>https://github.com/tzungli/rooU</manufacturerURL>
    <modelDescription>rooU Audio Upscaler OpenHome MediaRenderer</modelDescription>
    <modelName>rooUpscaler</modelName>
    <modelNumber>1.0</modelNumber>
    <modelURL>https://github.com/tzungli/rooU</modelURL>
    <UDN>{udn}</UDN>
    <serviceList>
      <service>
        <serviceType>urn:av-openhome-org:service:Product:1</serviceType>
        <serviceId>urn:av-openhome-org:serviceId:Product</serviceId>
        <SCPDURL>/oh-rx/scpd/Product.xml</SCPDURL>
        <controlURL>/oh-rx/control/product</controlURL>
        <eventSubURL>/oh-rx/event/product</eventSubURL>
      </service>
      <service>
        <serviceType>urn:av-openhome-org:service:Playlist:1</serviceType>
        <serviceId>urn:av-openhome-org:serviceId:Playlist</serviceId>
        <SCPDURL>/oh-rx/scpd/Playlist.xml</SCPDURL>
        <controlURL>/oh-rx/control/playlist</controlURL>
        <eventSubURL>/oh-rx/event/playlist</eventSubURL>
      </service>
      <service>
        <serviceType>urn:av-openhome-org:service:Info:1</serviceType>
        <serviceId>urn:av-openhome-org:serviceId:Info</serviceId>
        <SCPDURL>/oh-rx/scpd/Info.xml</SCPDURL>
        <controlURL>/oh-rx/control/info</controlURL>
        <eventSubURL>/oh-rx/event/info</eventSubURL>
      </service>
      <service>
        <serviceType>urn:av-openhome-org:service:Time:1</serviceType>
        <serviceId>urn:av-openhome-org:serviceId:Time</serviceId>
        <SCPDURL>/oh-rx/scpd/Time.xml</SCPDURL>
        <controlURL>/oh-rx/control/time</controlURL>
        <eventSubURL>/oh-rx/event/time</eventSubURL>
      </service>
      <service>
        <serviceType>urn:av-openhome-org:service:Volume:1</serviceType>
        <serviceId>urn:av-openhome-org:serviceId:Volume</serviceId>
        <SCPDURL>/oh-rx/scpd/Volume.xml</SCPDURL>
        <controlURL>/oh-rx/control/volume</controlURL>
        <eventSubURL>/oh-rx/event/volume</eventSubURL>
      </service>
    </serviceList>
  </device>
</root>"#,
        host = host,
        escaped_name = escaped_name,
        udn = OPENHOME_RX_UDN
    )
}

const PRODUCT_SCPD: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<scpd xmlns="urn:schemas-upnp-org:service-1-0">
  <specVersion><major>1</major><minor>0</minor></specVersion>
  <actionList>
    <action><name>Manufacturer</name><argumentList>
      <argument><name>Name</name><direction>out</direction><relatedStateVariable>ManufacturerName</relatedStateVariable></argument>
      <argument><name>Info</name><direction>out</direction><relatedStateVariable>ManufacturerInfo</relatedStateVariable></argument>
      <argument><name>Url</name><direction>out</direction><relatedStateVariable>ManufacturerUrl</relatedStateVariable></argument>
      <argument><name>ImageUri</name><direction>out</direction><relatedStateVariable>ManufacturerImageUri</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Model</name><argumentList>
      <argument><name>Name</name><direction>out</direction><relatedStateVariable>ModelName</relatedStateVariable></argument>
      <argument><name>Info</name><direction>out</direction><relatedStateVariable>ModelInfo</relatedStateVariable></argument>
      <argument><name>Url</name><direction>out</direction><relatedStateVariable>ModelUrl</relatedStateVariable></argument>
      <argument><name>ImageUri</name><direction>out</direction><relatedStateVariable>ModelImageUri</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Product</name><argumentList>
      <argument><name>Room</name><direction>out</direction><relatedStateVariable>ProductRoom</relatedStateVariable></argument>
      <argument><name>Name</name><direction>out</direction><relatedStateVariable>ProductName</relatedStateVariable></argument>
      <argument><name>Info</name><direction>out</direction><relatedStateVariable>ProductInfo</relatedStateVariable></argument>
      <argument><name>Url</name><direction>out</direction><relatedStateVariable>ProductUrl</relatedStateVariable></argument>
      <argument><name>ImageUri</name><direction>out</direction><relatedStateVariable>ProductImageUri</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Standby</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>Standby</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetStandby</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>Standby</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SourceCount</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>SourceCount</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SourceXml</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>SourceXml</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SourceIndex</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>SourceIndex</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetSourceIndex</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>SourceIndex</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetSourceIndexByName</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_SourceName</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Source</name><argumentList>
      <argument><name>Index</name><direction>in</direction><relatedStateVariable>SourceIndex</relatedStateVariable></argument>
      <argument><name>SystemName</name><direction>out</direction><relatedStateVariable>A_ARG_TYPE_SourceSystemName</relatedStateVariable></argument>
      <argument><name>Type</name><direction>out</direction><relatedStateVariable>A_ARG_TYPE_SourceType</relatedStateVariable></argument>
      <argument><name>Name</name><direction>out</direction><relatedStateVariable>A_ARG_TYPE_SourceName</relatedStateVariable></argument>
      <argument><name>Visible</name><direction>out</direction><relatedStateVariable>A_ARG_TYPE_SourceVisible</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Attributes</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>Attributes</relatedStateVariable></argument>
    </argumentList></action>
  </actionList>
  <serviceStateTable>
    <stateVariable sendEvents="yes"><name>ManufacturerName</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ManufacturerInfo</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ManufacturerUrl</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ManufacturerImageUri</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ModelName</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ModelInfo</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ModelUrl</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ModelImageUri</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ProductRoom</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ProductName</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ProductInfo</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ProductUrl</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ProductImageUri</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Standby</name><dataType>boolean</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>SourceIndex</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>SourceCount</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>SourceXml</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Attributes</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_SourceSystemName</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_SourceType</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_SourceName</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_SourceVisible</name><dataType>boolean</dataType></stateVariable>
  </serviceStateTable>
</scpd>"#;

const PLAYLIST_SCPD: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<scpd xmlns="urn:schemas-upnp-org:service-1-0">
  <specVersion><major>1</major><minor>0</minor></specVersion>
  <actionList>
    <action><name>Play</name><argumentList/></action>
    <action><name>Pause</name><argumentList/></action>
    <action><name>Stop</name><argumentList/></action>
    <action><name>Next</name><argumentList/></action>
    <action><name>Previous</name><argumentList/></action>
    <action><name>SetRepeat</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>Repeat</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Repeat</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>Repeat</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetShuffle</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>Shuffle</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Shuffle</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>Shuffle</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SeekSecondAbsolute</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_SeekSecond</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SeekSecondRelative</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_SeekSecondRelative</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SeekId</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>Id</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SeekIndex</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_Index</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>TransportState</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>TransportState</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Id</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>Id</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Read</name><argumentList>
      <argument><name>Id</name><direction>in</direction><relatedStateVariable>Id</relatedStateVariable></argument>
      <argument><name>Uri</name><direction>out</direction><relatedStateVariable>A_ARG_TYPE_Uri</relatedStateVariable></argument>
      <argument><name>Metadata</name><direction>out</direction><relatedStateVariable>A_ARG_TYPE_Metadata</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>ReadList</name><argumentList>
      <argument><name>IdList</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_IdList</relatedStateVariable></argument>
      <argument><name>TrackList</name><direction>out</direction><relatedStateVariable>A_ARG_TYPE_TrackList</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Insert</name><argumentList>
      <argument><name>AfterId</name><direction>in</direction><relatedStateVariable>Id</relatedStateVariable></argument>
      <argument><name>Uri</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_Uri</relatedStateVariable></argument>
      <argument><name>Metadata</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_Metadata</relatedStateVariable></argument>
      <argument><name>NewId</name><direction>out</direction><relatedStateVariable>Id</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>DeleteId</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>Id</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>DeleteAll</name><argumentList/></action>
    <action><name>TracksMax</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>TracksMax</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>IdArray</name><argumentList>
      <argument><name>Token</name><direction>out</direction><relatedStateVariable>A_ARG_TYPE_Token</relatedStateVariable></argument>
      <argument><name>Array</name><direction>out</direction><relatedStateVariable>IdArray</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>IdArrayChanged</name><argumentList>
      <argument><name>Token</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_Token</relatedStateVariable></argument>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>A_ARG_TYPE_Changed</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>ProtocolInfo</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>ProtocolInfo</relatedStateVariable></argument>
    </argumentList></action>
  </actionList>
  <serviceStateTable>
    <stateVariable sendEvents="yes"><name>TransportState</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Repeat</name><dataType>boolean</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Shuffle</name><dataType>boolean</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Id</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>IdArray</name><dataType>bin.base64</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>TracksMax</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>ProtocolInfo</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_SeekSecond</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_SeekSecondRelative</name><dataType>i4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_Index</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_Uri</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_Metadata</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_IdList</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_TrackList</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_Token</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_Changed</name><dataType>boolean</dataType></stateVariable>
  </serviceStateTable>
</scpd>"#;

const INFO_SCPD: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<scpd xmlns="urn:schemas-upnp-org:service-1-0">
  <specVersion><major>1</major><minor>0</minor></specVersion>
  <actionList>
    <action><name>Counters</name><argumentList>
      <argument><name>TrackCount</name><direction>out</direction><relatedStateVariable>TrackCount</relatedStateVariable></argument>
      <argument><name>DetailsCount</name><direction>out</direction><relatedStateVariable>DetailsCount</relatedStateVariable></argument>
      <argument><name>MetatextCount</name><direction>out</direction><relatedStateVariable>MetatextCount</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Track</name><argumentList>
      <argument><name>Uri</name><direction>out</direction><relatedStateVariable>Uri</relatedStateVariable></argument>
      <argument><name>Metadata</name><direction>out</direction><relatedStateVariable>Metadata</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Details</name><argumentList>
      <argument><name>Duration</name><direction>out</direction><relatedStateVariable>Duration</relatedStateVariable></argument>
      <argument><name>BitRate</name><direction>out</direction><relatedStateVariable>BitRate</relatedStateVariable></argument>
      <argument><name>BitDepth</name><direction>out</direction><relatedStateVariable>BitDepth</relatedStateVariable></argument>
      <argument><name>SampleRate</name><direction>out</direction><relatedStateVariable>SampleRate</relatedStateVariable></argument>
      <argument><name>Lossless</name><direction>out</direction><relatedStateVariable>Lossless</relatedStateVariable></argument>
      <argument><name>CodecName</name><direction>out</direction><relatedStateVariable>CodecName</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Metatext</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>Metatext</relatedStateVariable></argument>
    </argumentList></action>
  </actionList>
  <serviceStateTable>
    <stateVariable sendEvents="yes"><name>TrackCount</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>DetailsCount</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>MetatextCount</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Uri</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Metadata</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Duration</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>BitRate</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>BitDepth</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>SampleRate</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Lossless</name><dataType>boolean</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>CodecName</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Metatext</name><dataType>string</dataType></stateVariable>
  </serviceStateTable>
</scpd>"#;

const TIME_SCPD: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<scpd xmlns="urn:schemas-upnp-org:service-1-0">
  <specVersion><major>1</major><minor>0</minor></specVersion>
  <actionList>
    <action><name>Time</name><argumentList>
      <argument><name>TrackCount</name><direction>out</direction><relatedStateVariable>TrackCount</relatedStateVariable></argument>
      <argument><name>Duration</name><direction>out</direction><relatedStateVariable>Duration</relatedStateVariable></argument>
      <argument><name>Seconds</name><direction>out</direction><relatedStateVariable>Seconds</relatedStateVariable></argument>
    </argumentList></action>
  </actionList>
  <serviceStateTable>
    <stateVariable sendEvents="yes"><name>TrackCount</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Duration</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Seconds</name><dataType>ui4</dataType></stateVariable>
  </serviceStateTable>
</scpd>"#;

const VOLUME_SCPD: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<scpd xmlns="urn:schemas-upnp-org:service-1-0">
  <specVersion><major>1</major><minor>0</minor></specVersion>
  <actionList>
    <action><name>Characteristics</name><argumentList>
      <argument><name>VolumeMax</name><direction>out</direction><relatedStateVariable>VolumeMax</relatedStateVariable></argument>
      <argument><name>VolumeUnity</name><direction>out</direction><relatedStateVariable>VolumeUnity</relatedStateVariable></argument>
      <argument><name>VolumeSteps</name><direction>out</direction><relatedStateVariable>VolumeSteps</relatedStateVariable></argument>
      <argument><name>VolumeMilliDbPerStep</name><direction>out</direction><relatedStateVariable>VolumeMilliDbPerStep</relatedStateVariable></argument>
      <argument><name>BalanceMax</name><direction>out</direction><relatedStateVariable>BalanceMax</relatedStateVariable></argument>
      <argument><name>FadeMax</name><direction>out</direction><relatedStateVariable>FadeMax</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetVolume</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>Volume</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>VolumeInc</name><argumentList/></action>
    <action><name>VolumeDec</name><argumentList/></action>
    <action><name>Volume</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>Volume</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetBalance</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>Balance</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Balance</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>Balance</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetFade</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>Fade</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Fade</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>Fade</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Mute</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>Mute</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetMute</name><argumentList>
      <argument><name>Value</name><direction>in</direction><relatedStateVariable>Mute</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>VolumeLimit</name><argumentList>
      <argument><name>Value</name><direction>out</direction><relatedStateVariable>VolumeLimit</relatedStateVariable></argument>
    </argumentList></action>
  </actionList>
  <serviceStateTable>
    <stateVariable sendEvents="yes"><name>Volume</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Mute</name><dataType>boolean</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Balance</name><dataType>i4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>Fade</name><dataType>i4</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>VolumeLimit</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>VolumeMax</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>VolumeUnity</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>VolumeSteps</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>VolumeMilliDbPerStep</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>BalanceMax</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>FadeMax</name><dataType>ui4</dataType></stateVariable>
  </serviceStateTable>
</scpd>"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn enable_for_test(ctrl: &OpenHomeReceiverController) {
        ctrl.state.lock().unwrap().enabled = true;
    }

    fn soap_req(service: &str, action: &str, inner: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="utf-8"?>
<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" s:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/">
  <s:Body>
    <u:{action} xmlns:u="{service}">{inner}</u:{action}>
  </s:Body>
</s:Envelope>"#
        )
    }

    #[test]
    fn device_and_scpd_xml_are_valid() {
        let ctrl = OpenHomeReceiverController::new(39840);
        enable_for_test(&ctrl);

        let dev = ctrl.handle_http("GET", "/oh-rx/device.xml", None, Some("192.168.1.10:39840"), None, None, None, "");
        assert_eq!(dev.status, 200);
        assert!(dev.body.contains("urn:av-openhome-org:device:Source:1"));
        assert!(dev.body.contains(OPENHOME_RX_UDN));
        assert!(dev.body.contains("urn:av-openhome-org:service:Playlist:1"));

        for path in [
            "/oh-rx/scpd/Product.xml",
            "/oh-rx/scpd/Playlist.xml",
            "/oh-rx/scpd/Info.xml",
            "/oh-rx/scpd/Time.xml",
            "/oh-rx/scpd/Volume.xml",
        ] {
            let resp = ctrl.handle_http("GET", path, None, None, None, None, None, "");
            assert_eq!(resp.status, 200, "failed for {}", path);
            assert!(roxmltree::Document::parse(&resp.body).is_ok(), "invalid xml {}", path);
        }
    }

    #[test]
    fn playlist_insert_id_array_readlist_and_delete() {
        let ctrl = OpenHomeReceiverController::new(39840);
        enable_for_test(&ctrl);
        let svc = OpenHomeService::Playlist.service_type();

        let didl1 = r#"&lt;DIDL-Lite xmlns=&quot;urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/&quot; xmlns:dc=&quot;http://purl.org/dc/elements/1.1/&quot;&gt;&lt;item&gt;&lt;dc:title&gt;Track One&lt;/dc:title&gt;&lt;/item&gt;&lt;/DIDL-Lite&gt;"#;
        let body1 = soap_req(
            svc,
            "Insert",
            &format!("<AfterId>0</AfterId><Uri>http://nas/1.flac</Uri><Metadata>{}</Metadata>", didl1),
        );
        let r1 = ctrl.handle_http("POST", "/oh-rx/control/playlist", Some(&format!("\"{}#Insert\"", svc)), None, None, None, None, &body1);
        assert_eq!(extract_xml_text(&r1.body, "NewId").as_deref(), Some("1"));

        let body2 = soap_req(
            svc,
            "Insert",
            "<AfterId>1</AfterId><Uri>http://nas/2.flac</Uri><Metadata></Metadata>",
        );
        let r2 = ctrl.handle_http("POST", "/oh-rx/control/playlist", Some(&format!("\"{}#Insert\"", svc)), None, None, None, None, &body2);
        assert_eq!(extract_xml_text(&r2.body, "NewId").as_deref(), Some("2"));

        let arr_resp = ctrl.handle_http(
            "POST",
            "/oh-rx/control/playlist",
            Some(&format!("\"{}#IdArray\"", svc)),
            None,
            None,
            None,
            None,
            &soap_req(svc, "IdArray", ""),
        );
        let b64 = extract_xml_text(&arr_resp.body, "Array").unwrap();
        let raw = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
        assert_eq!(raw, vec![0, 0, 0, 1, 0, 0, 0, 2]);

        let rl_resp = ctrl.handle_http(
            "POST",
            "/oh-rx/control/playlist",
            Some(&format!("\"{}#ReadList\"", svc)),
            None,
            None,
            None,
            None,
            &soap_req(svc, "ReadList", "<IdList>1 2</IdList>"),
        );
        let tl = extract_xml_text(&rl_resp.body, "TrackList").unwrap();
        assert!(tl.contains("http://nas/1.flac"));
        assert!(tl.contains("http://nas/2.flac"));

        let _ = ctrl.handle_http(
            "POST",
            "/oh-rx/control/playlist",
            Some(&format!("\"{}#DeleteId\"", svc)),
            None,
            None,
            None,
            None,
            &soap_req(svc, "DeleteId", "<Value>1</Value>"),
        );
        assert_eq!(ctrl.state_snapshot().tracks.len(), 1);
        assert_eq!(ctrl.state_snapshot().tracks[0].id, 2);

        let _ = ctrl.handle_http(
            "POST",
            "/oh-rx/control/playlist",
            Some(&format!("\"{}#DeleteAll\"", svc)),
            None,
            None,
            None,
            None,
            &soap_req(svc, "DeleteAll", ""),
        );
        assert!(ctrl.state_snapshot().tracks.is_empty());
    }

    #[test]
    fn playlist_seek_next_previous_and_eof_auto_advance() {
        let ctrl = OpenHomeReceiverController::new(39840);
        enable_for_test(&ctrl);
        let (tx, mut rx) = mpsc::unbounded_channel();
        ctrl.set_command_sender(tx);

        let svc = OpenHomeService::Playlist.service_type();
        for (after, uri) in [(0, "http://nas/a.flac"), (1, "http://nas/b.flac")] {
            let b = soap_req(
                svc,
                "Insert",
                &format!("<AfterId>{}</AfterId><Uri>{}</Uri><Metadata></Metadata>", after, uri),
            );
            ctrl.handle_http("POST", "/oh-rx/control/playlist", Some(&format!("\"{}#Insert\"", svc)), None, None, None, None, &b);
        }

        ctrl.handle_http(
            "POST",
            "/oh-rx/control/playlist",
            Some(&format!("\"{}#SeekId\"", svc)),
            None,
            None,
            None,
            None,
            &soap_req(svc, "SeekId", "<Value>1</Value>"),
        );
        assert_eq!(ctrl.state_snapshot().current_id, 1);
        assert_eq!(ctrl.state_snapshot().transport_state, "Playing");
        assert!(matches!(
            rx.try_recv().unwrap(),
            OpenHomeRxCommand::PlayTrack { track_id: 1, .. }
        ));

        let next = ctrl.advance_next_on_eof().expect("should advance to track 2");
        assert_eq!(next.id, 2);
        assert_eq!(ctrl.state_snapshot().current_id, 2);

        let end = ctrl.advance_next_on_eof();
        assert!(end.is_none());
        assert_eq!(ctrl.state_snapshot().transport_state, "Stopped");

        // Repeat on wraps around
        ctrl.handle_http(
            "POST",
            "/oh-rx/control/playlist",
            Some(&format!("\"{}#SetRepeat\"", svc)),
            None,
            None,
            None,
            None,
            &soap_req(svc, "SetRepeat", "<Value>1</Value>"),
        );
        let wrapped = ctrl.advance_next_on_eof().expect("repeat wraps to track 1");
        assert_eq!(wrapped.id, 1);
    }

    #[test]
    fn product_info_time_volume_and_gena_subscribe() {
        let ctrl = OpenHomeReceiverController::new(39840);
        enable_for_test(&ctrl);

        let p = ctrl.handle_http(
            "POST",
            "/oh-rx/control/product",
            Some("\"urn:av-openhome-org:service:Product:1#SourceXml\""),
            None,
            None,
            None,
            None,
            &soap_req(OpenHomeService::Product.service_type(), "SourceXml", ""),
        );
        let sx = extract_xml_text(&p.body, "Value").unwrap();
        assert!(sx.contains("Playlist"));

        ctrl.update_playback_progress("PLAYING", 42.3, Some(240.0), Some(192_000), Some(24));
        let t = ctrl.handle_http(
            "POST",
            "/oh-rx/control/time",
            Some("\"urn:av-openhome-org:service:Time:1#Time\""),
            None,
            None,
            None,
            None,
            &soap_req(OpenHomeService::Time.service_type(), "Time", ""),
        );
        assert_eq!(extract_xml_text(&t.body, "Seconds").as_deref(), Some("42"));
        assert_eq!(extract_xml_text(&t.body, "Duration").as_deref(), Some("240"));

        let info = ctrl.handle_http(
            "POST",
            "/oh-rx/control/info",
            Some("\"urn:av-openhome-org:service:Info:1#Details\""),
            None,
            None,
            None,
            None,
            &soap_req(OpenHomeService::Info.service_type(), "Details", ""),
        );
        assert_eq!(extract_xml_text(&info.body, "SampleRate").as_deref(), Some("192000"));
        assert_eq!(extract_xml_text(&info.body, "BitDepth").as_deref(), Some("24"));

        let vol = ctrl.handle_http(
            "POST",
            "/oh-rx/control/volume",
            Some("\"urn:av-openhome-org:service:Volume:1#SetVolume\""),
            None,
            None,
            None,
            None,
            &soap_req(OpenHomeService::Volume.service_type(), "SetVolume", "<Value>77</Value>"),
        );
        assert_eq!(vol.status, 200);
        assert_eq!(ctrl.state_snapshot().volume, 77);

        let sub = ctrl.handle_http(
            "SUBSCRIBE",
            "/oh-rx/event/playlist",
            None,
            None,
            Some("<http://192.168.1.50:5555/notify>"),
            None,
            Some("Second-1800"),
            "",
        );
        assert_eq!(sub.status, 200);
        assert!(sub.headers.iter().any(|(k, v)| *k == "SID" && v.starts_with("uuid:oh-sub-")));
    }
}
