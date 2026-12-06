use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use socket2::{Domain, Protocol, Socket, Type};
use tokio::net::UdpSocket;
use tokio::sync::mpsc;

use crate::dlna_client::{detect_lan_ipv4_for_target, list_local_ipv4_interfaces};

pub const DLNA_RX_UDN: &str = "uuid:rooupscaler-dlna-rx-726f6f55";
const SSDP_MULTICAST_V4: Ipv4Addr = Ipv4Addr::new(239, 255, 255, 250);
const SSDP_PORT: u16 = 1900;

const SINK_PROTOCOL_INFO: &str = "http-get:*:audio/flac:*,http-get:*:audio/x-flac:*,http-get:*:audio/wav:*,http-get:*:audio/x-wav:*,http-get:*:audio/L16:*,http-get:*:audio/L24:*,http-get:*:audio/x-dsf:*,http-get:*:audio/dsd:*,http-get:*:audio/mp4:*,http-get:*:audio/aac:*,http-get:*:audio/mpeg:*,http-get:*:audio/aiff:*,http-get:*:audio/ogg:*,http-get:*:*:*";

#[derive(Debug, Clone)]
pub enum DlnaRxCommand {
    LoadTrack {
        session_id: u64,
        uri: String,
        title: String,
        artist: String,
        album: String,
        cover_url: Option<String>,
    },
    QueueNext {
        uri: String,
        title: String,
        artist: String,
        album: String,
        cover_url: Option<String>,
    },
    Play {
        session_id: u64,
    },
    Pause,
    Stop,
    Seek {
        seconds: f64,
    },
    Volume(u8),
    Mute(bool),
}

#[derive(Debug, Clone)]
pub struct DlnaRxState {
    pub enabled: bool,
    pub running: bool,
    pub friendly_name: String,
    pub transport_state: String,
    pub current_uri: String,
    pub current_metadata: String,
    pub next_uri: String,
    pub next_metadata: String,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub position_sec: f64,
    pub duration_sec: f64,
    pub volume: u8,
    pub muted: bool,
    pub session_id: u64,
}

impl Default for DlnaRxState {
    fn default() -> Self {
        Self {
            enabled: false,
            running: false,
            friendly_name: "rooUpscaler".to_string(),
            transport_state: "STOPPED".to_string(),
            current_uri: String::new(),
            current_metadata: String::new(),
            next_uri: String::new(),
            next_metadata: String::new(),
            title: String::new(),
            artist: String::new(),
            album: String::new(),
            position_sec: 0.0,
            duration_sec: 0.0,
            volume: 100,
            muted: false,
            session_id: 0,
        }
    }
}

pub struct DlnaHttpResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub headers: Vec<(&'static str, String)>,
    pub body: String,
}

pub struct DlnaReceiverController {
    state: Arc<Mutex<DlnaRxState>>,
    cmd_tx: Mutex<Option<mpsc::UnboundedSender<DlnaRxCommand>>>,
    stop_flag: Arc<AtomicBool>,
    http_port: std::sync::atomic::AtomicU16,
}

impl DlnaReceiverController {
    pub fn new(http_port: u16) -> Arc<Self> {
        Arc::new(Self {
            state: Arc::new(Mutex::new(DlnaRxState::default())),
            cmd_tx: Mutex::new(None),
            stop_flag: Arc::new(AtomicBool::new(true)),
            http_port: std::sync::atomic::AtomicU16::new(http_port),
        })
    }

    pub fn set_command_sender(&self, tx: mpsc::UnboundedSender<DlnaRxCommand>) {
        *self.cmd_tx.lock().unwrap() = Some(tx);
    }

    pub fn state_snapshot(&self) -> DlnaRxState {
        self.state.lock().unwrap().clone()
    }

    pub fn is_enabled(&self) -> bool {
        self.state.lock().unwrap().enabled
    }

    pub fn update_playback_progress(
        &self,
        transport_state: &str,
        position_sec: f64,
        duration_sec: Option<f64>,
    ) {
        let mut st = self.state.lock().unwrap();
        st.transport_state = transport_state.to_string();
        st.position_sec = position_sec.max(0.0);
        if let Some(d) = duration_sec {
            st.duration_sec = d.max(0.0);
        }
    }

    pub fn start(&self, runtime: &tokio::runtime::Runtime) {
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
            st.transport_state = "STOPPED".to_string();
            st.friendly_name.clone()
        };
        runtime.spawn(async move {
            send_ssdp_notify_all("ssdp:byebye", http_port, &friendly_name).await;
        });
    }

    fn emit_cmd(&self, cmd: DlnaRxCommand) {
        if let Some(tx) = self.cmd_tx.lock().unwrap().as_ref() {
            let _ = tx.send(cmd);
        }
    }

    pub fn handle_http(
        &self,
        method: &str,
        path: &str,
        soap_action: Option<&str>,
        host_header: Option<&str>,
        body: &str,
    ) -> DlnaHttpResponse {
        if !self.is_enabled() {
            return DlnaHttpResponse {
                status: 404,
                content_type: "text/plain; charset=utf-8",
                headers: Vec::new(),
                body: "DLNA receiver disabled".to_string(),
            };
        }

        let host = resolve_host_for_xml(
            host_header,
            self.http_port.load(Ordering::Relaxed),
        );

        match path {
            "/dlna-rx/device.xml" => {
                let name = self.state.lock().unwrap().friendly_name.clone();
                DlnaHttpResponse {
                    status: 200,
                    content_type: "text/xml; charset=\"utf-8\"",
                    headers: Vec::new(),
                    body: build_device_xml(&host, &name),
                }
            }
            "/dlna-rx/scpd/AVTransport.xml" => DlnaHttpResponse {
                status: 200,
                content_type: "text/xml; charset=\"utf-8\"",
                headers: Vec::new(),
                body: AV_TRANSPORT_SCPD.to_string(),
            },
            "/dlna-rx/scpd/RenderingControl.xml" => DlnaHttpResponse {
                status: 200,
                content_type: "text/xml; charset=\"utf-8\"",
                headers: Vec::new(),
                body: RENDERING_CONTROL_SCPD.to_string(),
            },
            "/dlna-rx/scpd/ConnectionManager.xml" => DlnaHttpResponse {
                status: 200,
                content_type: "text/xml; charset=\"utf-8\"",
                headers: Vec::new(),
                body: CONNECTION_MANAGER_SCPD.to_string(),
            },
            p if p.starts_with("/dlna-rx/event/") => {
                let sid = format!("uuid:{}-evt", DLNA_RX_UDN);
                if method.eq_ignore_ascii_case("SUBSCRIBE") {
                    DlnaHttpResponse {
                        status: 200,
                        content_type: "text/plain; charset=utf-8",
                        headers: vec![
                            ("SID", sid),
                            ("TIMEOUT", "Second-1800".to_string()),
                        ],
                        body: String::new(),
                    }
                } else {
                    DlnaHttpResponse {
                        status: 200,
                        content_type: "text/plain; charset=utf-8",
                        headers: Vec::new(),
                        body: String::new(),
                    }
                }
            }
            "/dlna-rx/control/avtransport" => self.handle_av_transport(soap_action, body),
            "/dlna-rx/control/renderingcontrol" => self.handle_rendering_control(soap_action, body),
            "/dlna-rx/control/connectionmanager" => self.handle_connection_manager(soap_action),
            _ => DlnaHttpResponse {
                status: 404,
                content_type: "text/plain; charset=utf-8",
                headers: Vec::new(),
                body: "Not found".to_string(),
            },
        }
    }

    fn handle_av_transport(&self, soap_action: Option<&str>, body: &str) -> DlnaHttpResponse {
        let action = extract_soap_action(soap_action, body);
        let svc = "urn:schemas-upnp-org:service:AVTransport:1";

        match action.as_str() {
            "SetAVTransportURI" => {
                let uri = extract_xml_text(body, "CurrentURI").unwrap_or_default();
                let meta = extract_xml_text(body, "CurrentURIMetaData").unwrap_or_default();
                let (title, artist, album, cover_url) = parse_didl_metadata(&meta, &uri);

                let sid = {
                    let mut st = self.state.lock().unwrap();
                    st.session_id = st.session_id.wrapping_add(1);
                    st.current_uri = uri.clone();
                    st.current_metadata = meta;
                    st.title = title.clone();
                    st.artist = artist.clone();
                    st.album = album.clone();
                    st.position_sec = 0.0;
                    st.session_id
                };

                if !uri.trim().is_empty() {
                    self.emit_cmd(DlnaRxCommand::LoadTrack {
                        session_id: sid,
                        uri,
                        title,
                        artist,
                        album,
                        cover_url,
                    });
                }
                soap_ok(svc, "SetAVTransportURI", "")
            }
            "SetNextAVTransportURI" => {
                let uri = extract_xml_text(body, "NextURI").unwrap_or_default();
                let meta = extract_xml_text(body, "NextURIMetaData").unwrap_or_default();
                let (title, artist, album, cover_url) = parse_didl_metadata(&meta, &uri);

                {
                    let mut st = self.state.lock().unwrap();
                    st.next_uri = uri.clone();
                    st.next_metadata = meta;
                }
                if !uri.trim().is_empty() {
                    self.emit_cmd(DlnaRxCommand::QueueNext {
                        uri,
                        title,
                        artist,
                        album,
                        cover_url,
                    });
                }
                soap_ok(svc, "SetNextAVTransportURI", "")
            }
            "Play" => {
                let sid = {
                    let mut st = self.state.lock().unwrap();
                    st.transport_state = "PLAYING".to_string();
                    st.session_id
                };
                self.emit_cmd(DlnaRxCommand::Play { session_id: sid });
                soap_ok(svc, "Play", "")
            }
            "Pause" => {
                self.state.lock().unwrap().transport_state = "PAUSED_PLAYBACK".to_string();
                self.emit_cmd(DlnaRxCommand::Pause);
                soap_ok(svc, "Pause", "")
            }
            "Stop" => {
                {
                    let mut st = self.state.lock().unwrap();
                    st.transport_state = "STOPPED".to_string();
                    st.position_sec = 0.0;
                }
                self.emit_cmd(DlnaRxCommand::Stop);
                soap_ok(svc, "Stop", "")
            }
            "Seek" => {
                let target = extract_xml_text(body, "Target").unwrap_or_default();
                if let Some(secs) = parse_hms_to_secs(&target) {
                    self.state.lock().unwrap().position_sec = secs;
                    self.emit_cmd(DlnaRxCommand::Seek { seconds: secs });
                }
                soap_ok(svc, "Seek", "")
            }
            "GetTransportInfo" => {
                let state = self.state.lock().unwrap().transport_state.clone();
                let args = format!(
                    "<CurrentTransportState>{}</CurrentTransportState><CurrentTransportStatus>OK</CurrentTransportStatus><CurrentSpeed>1</CurrentSpeed>",
                    xml_escape(&state)
                );
                soap_ok(svc, "GetTransportInfo", &args)
            }
            "GetPositionInfo" => {
                let st = self.state.lock().unwrap().clone();
                let rel = format_secs_hms(st.position_sec);
                let dur = format_secs_hms(st.duration_sec);
                let args = format!(
                    "<Track>1</Track><TrackDuration>{}</TrackDuration><TrackMetaData>{}</TrackMetaData><TrackURI>{}</TrackURI><RelTime>{}</RelTime><AbsTime>{}</AbsTime><RelCount>2147483647</RelCount><AbsCount>2147483647</AbsCount>",
                    dur,
                    xml_escape(&st.current_metadata),
                    xml_escape(&st.current_uri),
                    rel,
                    rel
                );
                soap_ok(svc, "GetPositionInfo", &args)
            }
            "GetMediaInfo" => {
                let st = self.state.lock().unwrap().clone();
                let dur = format_secs_hms(st.duration_sec);
                let nr = if st.current_uri.is_empty() { 0 } else { 1 };
                let args = format!(
                    "<NrTracks>{}</NrTracks><MediaDuration>{}</MediaDuration><CurrentURI>{}</CurrentURI><CurrentURIMetaData>{}</CurrentURIMetaData><NextURI>{}</NextURI><NextURIMetaData>{}</NextURIMetaData><PlayMedium>NETWORK</PlayMedium><RecordMedium>NOT_IMPLEMENTED</RecordMedium><WriteStatus>NOT_IMPLEMENTED</WriteStatus>",
                    nr,
                    dur,
                    xml_escape(&st.current_uri),
                    xml_escape(&st.current_metadata),
                    xml_escape(&st.next_uri),
                    xml_escape(&st.next_metadata),
                );
                soap_ok(svc, "GetMediaInfo", &args)
            }
            "GetDeviceCapabilities" => soap_ok(
                svc,
                "GetDeviceCapabilities",
                "<PlayMedia>NETWORK</PlayMedia><RecMedia>NOT_IMPLEMENTED</RecMedia><RecQualityModes>NOT_IMPLEMENTED</RecQualityModes>",
            ),
            "GetTransportSettings" => soap_ok(
                svc,
                "GetTransportSettings",
                "<PlayMode>NORMAL</PlayMode><RecQualityMode>NOT_IMPLEMENTED</RecQualityMode>",
            ),
            "GetCurrentTransportActions" => soap_ok(
                svc,
                "GetCurrentTransportActions",
                "<Actions>Play,Pause,Stop,Seek</Actions>",
            ),
            _ => soap_ok(svc, &action, ""),
        }
    }

    fn handle_rendering_control(&self, soap_action: Option<&str>, body: &str) -> DlnaHttpResponse {
        let action = extract_soap_action(soap_action, body);
        let svc = "urn:schemas-upnp-org:service:RenderingControl:1";

        match action.as_str() {
            "GetVolume" => {
                let vol = self.state.lock().unwrap().volume;
                soap_ok(svc, "GetVolume", &format!("<CurrentVolume>{}</CurrentVolume>", vol))
            }
            "SetVolume" => {
                if let Some(v) = extract_xml_text(body, "DesiredVolume").and_then(|s| s.parse::<u8>().ok()) {
                    let clamped = v.min(100);
                    self.state.lock().unwrap().volume = clamped;
                    self.emit_cmd(DlnaRxCommand::Volume(clamped));
                }
                soap_ok(svc, "SetVolume", "")
            }
            "GetMute" => {
                let muted = if self.state.lock().unwrap().muted { 1 } else { 0 };
                soap_ok(svc, "GetMute", &format!("<CurrentMute>{}</CurrentMute>", muted))
            }
            "SetMute" => {
                if let Some(m) = extract_xml_text(body, "DesiredMute") {
                    let muted = m == "1" || m.eq_ignore_ascii_case("true");
                    self.state.lock().unwrap().muted = muted;
                    self.emit_cmd(DlnaRxCommand::Mute(muted));
                }
                soap_ok(svc, "SetMute", "")
            }
            _ => soap_ok(svc, &action, ""),
        }
    }

    fn handle_connection_manager(&self, soap_action: Option<&str>) -> DlnaHttpResponse {
        let action = extract_soap_action(soap_action, "");
        let svc = "urn:schemas-upnp-org:service:ConnectionManager:1";

        match action.as_str() {
            "GetProtocolInfo" => {
                let args = format!(
                    "<Source></Source><Sink>{}</Sink>",
                    xml_escape(SINK_PROTOCOL_INFO)
                );
                soap_ok(svc, "GetProtocolInfo", &args)
            }
            "GetCurrentConnectionIDs" => {
                soap_ok(svc, "GetCurrentConnectionIDs", "<ConnectionIDs>0</ConnectionIDs>")
            }
            "GetCurrentConnectionInfo" => soap_ok(
                svc,
                "GetCurrentConnectionInfo",
                "<RcsID>0</RcsID><AVTransportID>0</AVTransportID><ProtocolInfo></ProtocolInfo><PeerConnectionManager></PeerConnectionManager><PeerConnectionID>-1</PeerConnectionID><Direction>Input</Direction><Status>OK</Status>",
            ),
            _ => soap_ok(svc, &action, ""),
        }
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
            .unwrap_or("DLNA Stream")
            .split('?')
            .next()
            .unwrap_or("DLNA Stream")
            .to_string();
    }
    (title, artist, album, cover_url)
}

fn soap_ok(service_type: &str, action: &str, inner: &str) -> DlnaHttpResponse {
    let body = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" s:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/">
  <s:Body>
    <u:{action}Response xmlns:u="{service_type}">{inner}</u:{action}Response>
  </s:Body>
</s:Envelope>"#
    );
    DlnaHttpResponse {
        status: 200,
        content_type: "text/xml; charset=\"utf-8\"",
        headers: vec![("EXT", String::new())],
        body,
    }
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

fn format_secs_hms(secs: f64) -> String {
    let total = secs.max(0.0).floor() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    format!("{:02}:{:02}:{:02}", h, m, s)
}

fn parse_hms_to_secs(target: &str) -> Option<f64> {
    let parts: Vec<&str> = target.trim().split(':').collect();
    if parts.len() != 3 {
        return None;
    }
    let h: f64 = parts[0].parse().ok()?;
    let m: f64 = parts[1].parse().ok()?;
    let s: f64 = parts[2].parse().ok()?;
    Some((h * 3600.0 + m * 60.0 + s).max(0.0))
}

fn ssdp_notification_targets() -> [(&'static str, String); 6] {
    [
        ("upnp:rootdevice", format!("{}::upnp:rootdevice", DLNA_RX_UDN)),
        (DLNA_RX_UDN, DLNA_RX_UDN.to_string()),
        (
            "urn:schemas-upnp-org:device:MediaRenderer:1",
            format!("{}::urn:schemas-upnp-org:device:MediaRenderer:1", DLNA_RX_UDN),
        ),
        (
            "urn:schemas-upnp-org:service:AVTransport:1",
            format!("{}::urn:schemas-upnp-org:service:AVTransport:1", DLNA_RX_UDN),
        ),
        (
            "urn:schemas-upnp-org:service:RenderingControl:1",
            format!("{}::urn:schemas-upnp-org:service:RenderingControl:1", DLNA_RX_UDN),
        ),
        (
            "urn:schemas-upnp-org:service:ConnectionManager:1",
            format!("{}::urn:schemas-upnp-org:service:ConnectionManager:1", DLNA_RX_UDN),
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

        let location = format!("http://{}:{}/dlna-rx/device.xml", iface, http_port);
        for (nt, usn) in ssdp_notification_targets() {
            let pkt = if nts == "ssdp:alive" {
                format!(
                    "NOTIFY * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nCACHE-CONTROL: max-age=1800\r\nLOCATION: {}\r\nNT: {}\r\nNTS: ssdp:alive\r\nSERVER: Windows/10 UPnP/1.0 rooUpscaler/1.0 ({})\r\nUSN: {}\r\n\r\n",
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
    state: Arc<Mutex<DlnaRxState>>,
    stop_flag: Arc<AtomicBool>,
) {
    let friendly_name = state.lock().unwrap().friendly_name.clone();
    send_ssdp_notify_all("ssdp:alive", http_port, &friendly_name).await;

    let Some(listener) = create_ssdp_multicast_listener() else {
        tracing::warn!("Could not bind SSDP port 1900 for DLNA receiver M-SEARCH; alive announcements only");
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
                let location = format!("http://{}:{}/dlna-rx/device.xml", lan_ip, http_port);
                let st_low = st.to_ascii_lowercase();

                for (target_st, usn) in ssdp_notification_targets() {
                    if st_low == "ssdp:all" || target_st.eq_ignore_ascii_case(&st) {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nCACHE-CONTROL: max-age=1800\r\nEXT:\r\nLOCATION: {}\r\nSERVER: Windows/10 UPnP/1.0 rooUpscaler/1.0\r\nST: {}\r\nUSN: {}\r\n\r\n",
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
    <deviceType>urn:schemas-upnp-org:device:MediaRenderer:1</deviceType>
    <friendlyName>{escaped_name}</friendlyName>
    <manufacturer>rooU</manufacturer>
    <manufacturerURL>https://github.com/tzungli/rooU</manufacturerURL>
    <modelDescription>rooU Audio Upscaler DLNA MediaRenderer</modelDescription>
    <modelName>rooUpscaler</modelName>
    <modelNumber>1.0</modelNumber>
    <modelURL>https://github.com/tzungli/rooU</modelURL>
    <UDN>{udn}</UDN>
    <serviceList>
      <service>
        <serviceType>urn:schemas-upnp-org:service:AVTransport:1</serviceType>
        <serviceId>urn:upnp-org:serviceId:AVTransport</serviceId>
        <SCPDURL>/dlna-rx/scpd/AVTransport.xml</SCPDURL>
        <controlURL>/dlna-rx/control/avtransport</controlURL>
        <eventSubURL>/dlna-rx/event/avtransport</eventSubURL>
      </service>
      <service>
        <serviceType>urn:schemas-upnp-org:service:RenderingControl:1</serviceType>
        <serviceId>urn:upnp-org:serviceId:RenderingControl</serviceId>
        <SCPDURL>/dlna-rx/scpd/RenderingControl.xml</SCPDURL>
        <controlURL>/dlna-rx/control/renderingcontrol</controlURL>
        <eventSubURL>/dlna-rx/event/renderingcontrol</eventSubURL>
      </service>
      <service>
        <serviceType>urn:schemas-upnp-org:service:ConnectionManager:1</serviceType>
        <serviceId>urn:upnp-org:serviceId:ConnectionManager</serviceId>
        <SCPDURL>/dlna-rx/scpd/ConnectionManager.xml</SCPDURL>
        <controlURL>/dlna-rx/control/connectionmanager</controlURL>
        <eventSubURL>/dlna-rx/event/connectionmanager</eventSubURL>
      </service>
    </serviceList>
  </device>
</root>"#,
        host = host,
        escaped_name = escaped_name,
        udn = DLNA_RX_UDN
    )
}

const AV_TRANSPORT_SCPD: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<scpd xmlns="urn:schemas-upnp-org:service-1-0">
  <specVersion><major>1</major><minor>0</minor></specVersion>
  <actionList>
    <action><name>SetAVTransportURI</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>CurrentURI</name><direction>in</direction><relatedStateVariable>AVTransportURI</relatedStateVariable></argument>
      <argument><name>CurrentURIMetaData</name><direction>in</direction><relatedStateVariable>AVTransportURIMetaData</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetNextAVTransportURI</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>NextURI</name><direction>in</direction><relatedStateVariable>NextAVTransportURI</relatedStateVariable></argument>
      <argument><name>NextURIMetaData</name><direction>in</direction><relatedStateVariable>NextAVTransportURIMetaData</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Play</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>Speed</name><direction>in</direction><relatedStateVariable>TransportPlaySpeed</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Pause</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Stop</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>Seek</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>Unit</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_SeekMode</relatedStateVariable></argument>
      <argument><name>Target</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_SeekTarget</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>GetTransportInfo</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>CurrentTransportState</name><direction>out</direction><relatedStateVariable>TransportState</relatedStateVariable></argument>
      <argument><name>CurrentTransportStatus</name><direction>out</direction><relatedStateVariable>TransportStatus</relatedStateVariable></argument>
      <argument><name>CurrentSpeed</name><direction>out</direction><relatedStateVariable>TransportPlaySpeed</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>GetPositionInfo</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>Track</name><direction>out</direction><relatedStateVariable>CurrentTrack</relatedStateVariable></argument>
      <argument><name>TrackDuration</name><direction>out</direction><relatedStateVariable>CurrentTrackDuration</relatedStateVariable></argument>
      <argument><name>TrackMetaData</name><direction>out</direction><relatedStateVariable>CurrentTrackMetaData</relatedStateVariable></argument>
      <argument><name>TrackURI</name><direction>out</direction><relatedStateVariable>CurrentTrackURI</relatedStateVariable></argument>
      <argument><name>RelTime</name><direction>out</direction><relatedStateVariable>RelativeTimePosition</relatedStateVariable></argument>
      <argument><name>AbsTime</name><direction>out</direction><relatedStateVariable>AbsoluteTimePosition</relatedStateVariable></argument>
      <argument><name>RelCount</name><direction>out</direction><relatedStateVariable>RelativeCounterPosition</relatedStateVariable></argument>
      <argument><name>AbsCount</name><direction>out</direction><relatedStateVariable>AbsoluteCounterPosition</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>GetMediaInfo</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>NrTracks</name><direction>out</direction><relatedStateVariable>NumberOfTracks</relatedStateVariable></argument>
      <argument><name>MediaDuration</name><direction>out</direction><relatedStateVariable>CurrentMediaDuration</relatedStateVariable></argument>
      <argument><name>CurrentURI</name><direction>out</direction><relatedStateVariable>AVTransportURI</relatedStateVariable></argument>
      <argument><name>CurrentURIMetaData</name><direction>out</direction><relatedStateVariable>AVTransportURIMetaData</relatedStateVariable></argument>
      <argument><name>NextURI</name><direction>out</direction><relatedStateVariable>NextAVTransportURI</relatedStateVariable></argument>
      <argument><name>NextURIMetaData</name><direction>out</direction><relatedStateVariable>NextAVTransportURIMetaData</relatedStateVariable></argument>
    </argumentList></action>
  </actionList>
  <serviceStateTable>
    <stateVariable sendEvents="yes"><name>TransportState</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>TransportStatus</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>TransportPlaySpeed</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>AVTransportURI</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>AVTransportURIMetaData</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>NextAVTransportURI</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>NextAVTransportURIMetaData</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>CurrentTrack</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>CurrentTrackDuration</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>CurrentTrackMetaData</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>CurrentTrackURI</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>RelativeTimePosition</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>AbsoluteTimePosition</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>RelativeCounterPosition</name><dataType>i4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>AbsoluteCounterPosition</name><dataType>i4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>NumberOfTracks</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>CurrentMediaDuration</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_InstanceID</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_SeekMode</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_SeekTarget</name><dataType>string</dataType></stateVariable>
  </serviceStateTable>
</scpd>"#;

const RENDERING_CONTROL_SCPD: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<scpd xmlns="urn:schemas-upnp-org:service-1-0">
  <specVersion><major>1</major><minor>0</minor></specVersion>
  <actionList>
    <action><name>GetVolume</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>Channel</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_Channel</relatedStateVariable></argument>
      <argument><name>CurrentVolume</name><direction>out</direction><relatedStateVariable>Volume</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetVolume</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>Channel</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_Channel</relatedStateVariable></argument>
      <argument><name>DesiredVolume</name><direction>in</direction><relatedStateVariable>Volume</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>GetMute</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>Channel</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_Channel</relatedStateVariable></argument>
      <argument><name>CurrentMute</name><direction>out</direction><relatedStateVariable>Mute</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>SetMute</name><argumentList>
      <argument><name>InstanceID</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_InstanceID</relatedStateVariable></argument>
      <argument><name>Channel</name><direction>in</direction><relatedStateVariable>A_ARG_TYPE_Channel</relatedStateVariable></argument>
      <argument><name>DesiredMute</name><direction>in</direction><relatedStateVariable>Mute</relatedStateVariable></argument>
    </argumentList></action>
  </actionList>
  <serviceStateTable>
    <stateVariable sendEvents="yes"><name>Volume</name><dataType>ui2</dataType><allowedValueRange><minimum>0</minimum><maximum>100</maximum><step>1</step></allowedValueRange></stateVariable>
    <stateVariable sendEvents="yes"><name>Mute</name><dataType>boolean</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_InstanceID</name><dataType>ui4</dataType></stateVariable>
    <stateVariable sendEvents="no"><name>A_ARG_TYPE_Channel</name><dataType>string</dataType></stateVariable>
  </serviceStateTable>
</scpd>"#;

const CONNECTION_MANAGER_SCPD: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<scpd xmlns="urn:schemas-upnp-org:service-1-0">
  <specVersion><major>1</major><minor>0</minor></specVersion>
  <actionList>
    <action><name>GetProtocolInfo</name><argumentList>
      <argument><name>Source</name><direction>out</direction><relatedStateVariable>SourceProtocolInfo</relatedStateVariable></argument>
      <argument><name>Sink</name><direction>out</direction><relatedStateVariable>SinkProtocolInfo</relatedStateVariable></argument>
    </argumentList></action>
    <action><name>GetCurrentConnectionIDs</name><argumentList>
      <argument><name>ConnectionIDs</name><direction>out</direction><relatedStateVariable>CurrentConnectionIDs</relatedStateVariable></argument>
    </argumentList></action>
  </actionList>
  <serviceStateTable>
    <stateVariable sendEvents="yes"><name>SourceProtocolInfo</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>SinkProtocolInfo</name><dataType>string</dataType></stateVariable>
    <stateVariable sendEvents="yes"><name>CurrentConnectionIDs</name><dataType>string</dataType></stateVariable>
  </serviceStateTable>
</scpd>"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_device_xml_and_scpd_are_valid_xml() {
        let dev_xml = build_device_xml("192.168.1.10:39840", "rooUpscaler");
        assert!(roxmltree::Document::parse(&dev_xml).is_ok());
        assert!(roxmltree::Document::parse(AV_TRANSPORT_SCPD).is_ok());
        assert!(roxmltree::Document::parse(RENDERING_CONTROL_SCPD).is_ok());
        assert!(roxmltree::Document::parse(CONNECTION_MANAGER_SCPD).is_ok());
    }

    #[test]
    fn test_soap_set_uri_play_volume_and_transport_info() {
        let ctrl = DlnaReceiverController::new(39840);
        ctrl.state.lock().unwrap().enabled = true;
        let (tx, mut rx) = mpsc::unbounded_channel();
        ctrl.set_command_sender(tx);

        let set_uri_soap = r#"<?xml version="1.0" encoding="utf-8"?>
<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/">
  <s:Body>
    <u:SetAVTransportURI xmlns:u="urn:schemas-upnp-org:service:AVTransport:1">
      <InstanceID>0</InstanceID>
      <CurrentURI>http://192.168.1.99:57645/track.flac</CurrentURI>
      <CurrentURIMetaData>&lt;DIDL-Lite xmlns=&quot;urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/&quot; xmlns:dc=&quot;http://purl.org/dc/elements/1.1/&quot; xmlns:upnp=&quot;urn:schemas-upnp-org:metadata-1-0/upnp/&quot;&gt;&lt;item id=&quot;1&quot;&gt;&lt;dc:title&gt;Blue in Green&lt;/dc:title&gt;&lt;upnp:artist&gt;Miles Davis&lt;/upnp:artist&gt;&lt;upnp:album&gt;Kind of Blue&lt;/upnp:album&gt;&lt;/item&gt;&lt;/DIDL-Lite&gt;</CurrentURIMetaData>
    </u:SetAVTransportURI>
  </s:Body>
</s:Envelope>"#;

        let res = ctrl.handle_http(
            "POST",
            "/dlna-rx/control/avtransport",
            Some("\"urn:schemas-upnp-org:service:AVTransport:1#SetAVTransportURI\""),
            Some("192.168.1.10:39840"),
            set_uri_soap,
        );
        assert_eq!(res.status, 200);
        match rx.try_recv().unwrap() {
            DlnaRxCommand::LoadTrack {
                uri,
                title,
                artist,
                album,
                ..
            } => {
                assert_eq!(uri, "http://192.168.1.99:57645/track.flac");
                assert_eq!(title, "Blue in Green");
                assert_eq!(artist, "Miles Davis");
                assert_eq!(album, "Kind of Blue");
            }
            other => panic!("unexpected cmd: {:?}", other),
        }

        let play_res = ctrl.handle_http(
            "POST",
            "/dlna-rx/control/avtransport",
            Some("\"urn:schemas-upnp-org:service:AVTransport:1#Play\""),
            None,
            "<s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\"><s:Body><u:Play xmlns:u=\"urn:schemas-upnp-org:service:AVTransport:1\"><InstanceID>0</InstanceID></u:Play></s:Body></s:Envelope>",
        );
        assert_eq!(play_res.status, 200);
        assert!(matches!(rx.try_recv().unwrap(), DlnaRxCommand::Play { .. }));

        let info_res = ctrl.handle_http(
            "POST",
            "/dlna-rx/control/avtransport",
            Some("\"urn:schemas-upnp-org:service:AVTransport:1#GetTransportInfo\""),
            None,
            "",
        );
        assert!(info_res.body.contains("<CurrentTransportState>PLAYING</CurrentTransportState>"));

        let vol_res = ctrl.handle_http(
            "POST",
            "/dlna-rx/control/renderingcontrol",
            Some("\"urn:schemas-upnp-org:service:RenderingControl:1#SetVolume\""),
            None,
            "<DesiredVolume>64</DesiredVolume>",
        );
        assert_eq!(vol_res.status, 200);
        assert!(matches!(rx.try_recv().unwrap(), DlnaRxCommand::Volume(64)));
    }
}
