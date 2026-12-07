use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use anyhow::Result;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::Router;
use bytes::Bytes;
use futures_util::stream;
use roo_dsp::build_dsf_header;
use roo_dsp::live_bridge::build_streaming_wav24_header;
use tokio::net::TcpListener;
use tokio::sync::Notify;

use crate::dlna_receiver::DlnaReceiverController;
use crate::openhome_receiver::OpenHomeReceiverController;

const STREAM_ALIGN_LCM: usize = 24_576;
const HEAD_CACHE_CAP: usize = 64 * STREAM_ALIGN_LCM;
const STREAM_CHUNK_BYTES: usize = 2 * STREAM_ALIGN_LCM;
const DEFAULT_COVER_PNG: &[u8] = include_bytes!("../icons/icon.png");

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamKind {
    Wav24 { rate: u32 },
    Dsf { dsd_rate: u32 },
}

impl StreamKind {
    pub fn mime_type(&self) -> &'static str {
        match self {
            Self::Wav24 { .. } => "audio/wav",
            Self::Dsf { .. } => "audio/x-dsf",
        }
    }

    pub fn filename(&self) -> &'static str {
        match self {
            Self::Wav24 { .. } => "audio.wav",
            Self::Dsf { .. } => "audio.dsf",
        }
    }

    pub fn protocol_info(&self) -> String {
        format!(
            "http-get:*:{}:DLNA.ORG_OP=00;DLNA.ORG_CI=0;DLNA.ORG_FLAGS=01700000000000000000000000000000",
            self.mime_type()
        )
    }

    pub fn content_features(&self) -> &'static str {
        "DLNA.ORG_OP=00;DLNA.ORG_CI=0;DLNA.ORG_FLAGS=01700000000000000000000000000000"
    }

    pub fn build_header(&self) -> Vec<u8> {
        match *self {
            Self::Wav24 { rate } => build_streaming_wav24_header(rate).to_vec(),
            Self::Dsf { dsd_rate } => {
                // Use a large streaming size (~2h DSD64 / ~30m DSD256) so renderers don't stop early.
                let num_blocks = 0x000F_FFFFu64;
                let total_samples_per_ch = num_blocks * 32_768;
                let total_bytes = 92 + num_blocks * 8192;
                build_dsf_header(total_bytes, dsd_rate, total_samples_per_ch, 4096)
            }
        }
    }

    pub const fn frame_align(&self) -> usize {
        match *self {
            Self::Wav24 { .. } => 6,
            Self::Dsf { .. } => 8192,
        }
    }

    pub fn bytes_per_sec(&self) -> u64 {
        match *self {
            Self::Wav24 { rate } => (rate as u64).saturating_mul(6).max(1),
            Self::Dsf { dsd_rate } => (dsd_rate as u64 / 4).max(1),
        }
    }
}

struct StreamBufferInner {
    header: Vec<u8>,
    head_cache: Vec<u8>,
    head_cache_cap: usize,
    ring: VecDeque<u8>,
    ring_start_offset: u64,
    total_pushed: u64,
    eof: bool,
    closed: bool,
}

pub struct LiveHttpStream {
    pub token: String,
    pub kind: StreamKind,
    inner: Mutex<StreamBufferInner>,
    notify: Notify,
}

impl LiveHttpStream {
    pub fn new(token: String, kind: StreamKind, max_ring_bytes: usize) -> Arc<Self> {
        let header = kind.build_header();
        let head_cache_cap = ((kind.bytes_per_sec() as usize).saturating_mul(4))
            .clamp(HEAD_CACHE_CAP, 16 * 1024 * 1024)
            .div_ceil(STREAM_ALIGN_LCM)
            * STREAM_ALIGN_LCM;
        Arc::new(Self {
            token,
            kind,
            inner: Mutex::new(StreamBufferInner {
                header,
                head_cache: Vec::with_capacity(head_cache_cap.min(2 * 1024 * 1024)),
                head_cache_cap,
                ring: VecDeque::with_capacity(max_ring_bytes.min(2 * 1024 * 1024)),
                ring_start_offset: 0,
                total_pushed: 0,
                eof: false,
                closed: false,
            }),
            notify: Notify::new(),
        })
    }

    pub fn push_bytes(&self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        {
            let mut g = self.inner.lock().unwrap();
            if g.closed || g.eof {
                return;
            }
            let mut slice = data;
            if g.head_cache.len() < g.head_cache_cap {
                let space = g.head_cache_cap - g.head_cache.len();
                let take = space.min(slice.len());
                g.head_cache.extend_from_slice(&slice[..take]);
                g.total_pushed += take as u64;
                g.ring_start_offset = g.head_cache.len() as u64;
                slice = &slice[take..];
            }
            if !slice.is_empty() {
                g.ring.extend(slice);
                g.total_pushed += slice.len() as u64;
            }
        }
        self.notify.notify_waiters();
    }

    pub fn mark_eof(&self) {
        {
            let mut g = self.inner.lock().unwrap();
            g.eof = true;
        }
        self.notify.notify_waiters();
    }

    pub fn close(&self) {
        {
            let mut g = self.inner.lock().unwrap();
            g.closed = true;
            g.ring.clear();
        }
        self.notify.notify_waiters();
    }

    pub fn buffered_bytes(&self) -> usize {
        self.inner.lock().map(|g| g.ring.len()).unwrap_or(0)
    }

    /// Read the next chunk starting at HTTP byte offset `cursor`.
    /// Returns `Ok(Some((chunk, next_cursor)))`, or `Ok(None)` at clean EOF/close.
    pub async fn read_next_chunk(&self, mut cursor: u64) -> Option<(Bytes, u64)> {
        loop {
            let notified = self.notify.notified();
            {
                let mut g = self.inner.lock().unwrap();
                if g.closed {
                    return None;
                }

                let header_len = g.header.len() as u64;
                if cursor < header_len {
                    let start = cursor as usize;
                    let chunk = Bytes::copy_from_slice(&g.header[start..]);
                    let next = header_len;
                    return Some((chunk, next));
                }

                let payload_pos = cursor - header_len;
                let head_len = g.head_cache.len() as u64;
                let align = self.kind.frame_align() as u64;
                if payload_pos < head_len {
                    let start = payload_pos as usize;
                    let end = (start + STREAM_CHUNK_BYTES).min(g.head_cache.len());
                    let chunk = Bytes::copy_from_slice(&g.head_cache[start..end]);
                    let next = cursor + (end - start) as u64;
                    return Some((chunk, next));
                }

                if payload_pos < g.ring_start_offset {
                    let target_mod = payload_pos % align;
                    let mut aligned_pos = g.ring_start_offset;
                    let cur_mod = aligned_pos % align;
                    if cur_mod != target_mod {
                        let delta = (target_mod + align - cur_mod) % align;
                        aligned_pos = aligned_pos.saturating_add(delta);
                    }
                    cursor = header_len + aligned_pos;
                }
                let payload_pos = cursor - header_len;
                let rel = (payload_pos - g.ring_start_offset) as usize;
                if rel < g.ring.len() {
                    let avail = g.ring.len() - rel;
                    let take = avail.min(STREAM_CHUNK_BYTES);
                    let mut out = Vec::with_capacity(take);
                    let (s1, s2) = g.ring.as_slices();
                    if rel < s1.len() {
                        let first = take.min(s1.len() - rel);
                        out.extend_from_slice(&s1[rel..rel + first]);
                        if take > first {
                            out.extend_from_slice(&s2[..take - first]);
                        }
                    } else {
                        let s2_rel = rel - s1.len();
                        out.extend_from_slice(&s2[s2_rel..s2_rel + take]);
                    }
                    let drain_n = rel + take;
                    g.ring.drain(..drain_n);
                    g.ring_start_offset += drain_n as u64;
                    let next = cursor + take as u64;
                    return Some((Bytes::from(out), next));
                }

                if g.eof {
                    return None;
                }
            }

            let _ = tokio::time::timeout(Duration::from_millis(250), notified).await;
        }
    }
}

#[derive(Clone)]
struct ServerState {
    active_stream: Arc<Mutex<Option<Arc<LiveHttpStream>>>>,
    dlna_rx: Arc<Mutex<Option<Arc<DlnaReceiverController>>>>,
    openhome_rx: Arc<Mutex<Option<Arc<OpenHomeReceiverController>>>>,
    active_cover: Arc<RwLock<(Vec<u8>, &'static str)>>,
}

pub struct StreamServer {
    port: u16,
    state: ServerState,
    seq: AtomicU64,
}

impl StreamServer {
    pub fn start(runtime: &tokio::runtime::Runtime, preferred_port: u16) -> Result<Arc<Self>> {
        let std_listener = std::net::TcpListener::bind(SocketAddr::from(([0, 0, 0, 0], preferred_port)))
            .or_else(|_| std::net::TcpListener::bind(SocketAddr::from(([0, 0, 0, 0], 0))))?;
        std_listener.set_nonblocking(true)?;
        let port = std_listener.local_addr()?.port();

        let state = ServerState {
            active_stream: Arc::new(Mutex::new(None)),
            dlna_rx: Arc::new(Mutex::new(None)),
            openhome_rx: Arc::new(Mutex::new(None)),
            active_cover: Arc::new(RwLock::new((DEFAULT_COVER_PNG.to_vec(), "image/png"))),
        };
        let server = Arc::new(Self {
            port,
            state: state.clone(),
            seq: AtomicU64::new(1),
        });

        let app = Router::new()
            .route(
                "/stream/{token}/{filename}",
                get(handle_stream_request).head(handle_stream_request),
            )
            .route(
                "/cover/{token}",
                get(handle_cover_request).head(handle_cover_request),
            )
            .route("/dlna-rx/device.xml", get(handle_dlna_rx_device_xml))
            .route("/dlna-rx/scpd/{name}", get(handle_dlna_rx_scpd))
            .route("/dlna-rx/control/{svc}", post(handle_dlna_rx_control))
            .route("/dlna-rx/event/{svc}", any(handle_dlna_rx_event))
            .route("/oh-rx/device.xml", get(handle_openhome_rx_device_xml))
            .route("/oh-rx/scpd/{name}", get(handle_openhome_rx_scpd))
            .route("/oh-rx/control/{svc}", post(handle_openhome_rx_control))
            .route("/oh-rx/event/{svc}", any(handle_openhome_rx_event))
            .with_state(state);

        runtime.spawn(async move {
            let Ok(listener) = TcpListener::from_std(std_listener) else {
                tracing::error!("Failed to convert TcpListener for StreamServer");
                return;
            };
            tracing::info!("StreamServer listening on 0.0.0.0:{}", port);
            if let Err(e) = axum::serve(listener, app).await {
                tracing::error!("StreamServer serve error: {}", e);
            }
        });

        Ok(server)
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn set_dlna_receiver(&self, rx: Arc<DlnaReceiverController>) {
        *self.state.dlna_rx.lock().unwrap() = Some(rx);
    }

    pub fn set_openhome_receiver(&self, rx: Arc<OpenHomeReceiverController>) {
        *self.state.openhome_rx.lock().unwrap() = Some(rx);
    }

    pub fn set_cover_art(&self, data: Option<(Vec<u8>, &'static str)>) {
        let next = match data {
            Some((bytes, mime)) if !bytes.is_empty() => (bytes, mime),
            _ => (DEFAULT_COVER_PNG.to_vec(), "image/png"),
        };
        *self.state.active_cover.write().unwrap() = next;
    }

    pub fn cover_path_for(&self, token: &str) -> String {
        let guard = self.state.active_cover.read().unwrap();
        let hash = fnv1a_64(&guard.0);
        let ext = if guard.1 == "image/jpeg" { "jpg" } else { "png" };
        format!("/cover/{}-{:016x}.{}", token, hash, ext)
    }

    pub fn create_stream(&self, kind: StreamKind, max_ring_bytes: usize) -> Arc<LiveHttpStream> {
        let id = self.seq.fetch_add(1, Ordering::Relaxed);
        let token = format!("s-{}", id);
        let stream = LiveHttpStream::new(token, kind, max_ring_bytes);
        let mut guard = self.state.active_stream.lock().unwrap();
        if let Some(prev) = guard.take() {
            prev.close();
        }
        *guard = Some(Arc::clone(&stream));
        stream
    }

    pub fn close_active(&self) {
        if let Some(prev) = self.state.active_stream.lock().unwrap().take() {
            prev.close();
        }
    }
}

fn parse_range_start(headers: &HeaderMap) -> u64 {
    let Some(val) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) else {
        return 0;
    };
    let trimmed = val.trim().to_ascii_lowercase();
    let Some(rest) = trimmed.strip_prefix("bytes=") else {
        return 0;
    };
    let start_str = rest.split('-').next().unwrap_or("0").trim();
    start_str.parse::<u64>().unwrap_or(0)
}

async fn handle_stream_request(
    method: Method,
    Path((token, _filename)): Path<(String, String)>,
    headers: HeaderMap,
    State(state): State<ServerState>,
) -> Response {
    let stream_opt = {
        let guard = state.active_stream.lock().unwrap();
        guard.as_ref().filter(|s| s.token == token).cloned()
    };

    let Some(live) = stream_opt else {
        return (StatusCode::NOT_FOUND, "Stream not found or expired").into_response();
    };

    let mut resp_headers = HeaderMap::new();
    resp_headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(live.kind.mime_type()),
    );
    resp_headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("none"));
    resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp_headers.insert(
        "transferMode.dlna.org",
        HeaderValue::from_static("Streaming"),
    );
    resp_headers.insert(
        "contentFeatures.dlna.org",
        HeaderValue::from_static(live.kind.content_features()),
    );

    if method == Method::HEAD {
        return (StatusCode::OK, resp_headers, Body::empty()).into_response();
    }

    let start_offset = parse_range_start(&headers);
    if start_offset > 0 {
        return (StatusCode::RANGE_NOT_SATISFIABLE, resp_headers).into_response();
    }
    let byte_stream = stream::unfold((live, 0u64), |(live, cursor)| async move {
        let (chunk, next_cursor) = live.read_next_chunk(cursor).await?;
        Some((Ok::<Bytes, std::io::Error>(chunk), (live, next_cursor)))
    });

    (StatusCode::OK, resp_headers, Body::from_stream(byte_stream)).into_response()
}

fn dispatch_dlna_rx(
    state: &ServerState,
    method: &Method,
    path: &str,
    headers: &HeaderMap,
    body: &str,
) -> Response {
    let rx_opt = state.dlna_rx.lock().unwrap().clone();
    let Some(rx) = rx_opt else {
        return (StatusCode::NOT_FOUND, "DLNA receiver unavailable").into_response();
    };
    let soap_action = headers.get("soapaction").and_then(|v| v.to_str().ok());
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok());
    let resp = rx.handle_http(method.as_str(), path, soap_action, host, body);

    let status = StatusCode::from_u16(resp.status).unwrap_or(StatusCode::OK);
    let mut out_headers = HeaderMap::new();
    if let Ok(ct) = HeaderValue::from_str(resp.content_type) {
        out_headers.insert(header::CONTENT_TYPE, ct);
    }
    for (k, v) in resp.headers {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            out_headers.insert(name, val);
        }
    }
    (status, out_headers, resp.body).into_response()
}

async fn handle_dlna_rx_device_xml(
    method: Method,
    headers: HeaderMap,
    State(state): State<ServerState>,
) -> Response {
    dispatch_dlna_rx(&state, &method, "/dlna-rx/device.xml", &headers, "")
}

async fn handle_dlna_rx_scpd(
    method: Method,
    Path(name): Path<String>,
    headers: HeaderMap,
    State(state): State<ServerState>,
) -> Response {
    let path = format!("/dlna-rx/scpd/{}", name);
    dispatch_dlna_rx(&state, &method, &path, &headers, "")
}

async fn handle_dlna_rx_control(
    method: Method,
    Path(svc): Path<String>,
    headers: HeaderMap,
    State(state): State<ServerState>,
    body: String,
) -> Response {
    let path = format!("/dlna-rx/control/{}", svc);
    dispatch_dlna_rx(&state, &method, &path, &headers, &body)
}

async fn handle_cover_request(method: Method, State(state): State<ServerState>) -> Response {
    let (bytes, mime) = state.active_cover.read().unwrap().clone();
    let mut resp_headers = HeaderMap::new();
    resp_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
    if let Ok(len_val) = HeaderValue::from_str(&bytes.len().to_string()) {
        resp_headers.insert(header::CONTENT_LENGTH, len_val);
    }
    resp_headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Ok(etag_val) = HeaderValue::from_str(&format!("\"{:016x}\"", fnv1a_64(&bytes))) {
        resp_headers.insert(header::ETAG, etag_val);
    }
    resp_headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );

    if method == Method::HEAD {
        (StatusCode::OK, resp_headers, Body::empty()).into_response()
    } else {
        (StatusCode::OK, resp_headers, Body::from(bytes)).into_response()
    }
}

async fn handle_dlna_rx_event(
    method: Method,
    Path(svc): Path<String>,
    headers: HeaderMap,
    State(state): State<ServerState>,
    body: String,
) -> Response {
    let path = format!("/dlna-rx/event/{}", svc);
    dispatch_dlna_rx(&state, &method, &path, &headers, &body)
}

fn dispatch_openhome_rx(
    state: &ServerState,
    method: &Method,
    path: &str,
    headers: &HeaderMap,
    body: &str,
) -> Response {
    let rx_opt = state.openhome_rx.lock().unwrap().clone();
    let Some(rx) = rx_opt else {
        return (StatusCode::NOT_FOUND, "OpenHome receiver unavailable").into_response();
    };
    let soap_action = headers.get("soapaction").and_then(|v| v.to_str().ok());
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok());
    let callback = headers.get("callback").and_then(|v| v.to_str().ok());
    let sid = headers.get("sid").and_then(|v| v.to_str().ok());
    let timeout = headers.get("timeout").and_then(|v| v.to_str().ok());
    let resp = rx.handle_http(
        method.as_str(),
        path,
        soap_action,
        host,
        callback,
        sid,
        timeout,
        body,
    );

    let status = StatusCode::from_u16(resp.status).unwrap_or(StatusCode::OK);
    let mut out_headers = HeaderMap::new();
    if let Ok(ct) = HeaderValue::from_str(resp.content_type) {
        out_headers.insert(header::CONTENT_TYPE, ct);
    }
    for (k, v) in resp.headers {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            out_headers.insert(name, val);
        }
    }
    (status, out_headers, resp.body).into_response()
}

async fn handle_openhome_rx_device_xml(
    method: Method,
    headers: HeaderMap,
    State(state): State<ServerState>,
) -> Response {
    dispatch_openhome_rx(&state, &method, "/oh-rx/device.xml", &headers, "")
}

async fn handle_openhome_rx_scpd(
    method: Method,
    Path(name): Path<String>,
    headers: HeaderMap,
    State(state): State<ServerState>,
) -> Response {
    let path = format!("/oh-rx/scpd/{}", name);
    dispatch_openhome_rx(&state, &method, &path, &headers, "")
}

async fn handle_openhome_rx_control(
    method: Method,
    Path(svc): Path<String>,
    headers: HeaderMap,
    State(state): State<ServerState>,
    body: String,
) -> Response {
    let path = format!("/oh-rx/control/{}", svc);
    dispatch_openhome_rx(&state, &method, &path, &headers, &body)
}

async fn handle_openhome_rx_event(
    method: Method,
    Path(svc): Path<String>,
    headers: HeaderMap,
    State(state): State<ServerState>,
    body: String,
) -> Response {
    let path = format!("/oh-rx/event/{}", svc);
    dispatch_openhome_rx(&state, &method, &path, &headers, &body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stream_head_cache_replays_for_probe_and_real_reader() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let live = LiveHttpStream::new(
                "tok1".to_string(),
                StreamKind::Wav24 { rate: 192_000 },
                256 * 1024,
            );
            let payload: Vec<u8> = (0u8..=255).cycle().take(12_000).collect();
            live.push_bytes(&payload);
            live.mark_eof();

            // Connection 1 (probe) reads header + first chunk then drops
            let (hdr, c1) = live.read_next_chunk(0).await.unwrap();
            assert_eq!(hdr.len(), 44);
            assert_eq!(&hdr[0..4], b"RIFF");
            let (p1, _) = live.read_next_chunk(c1).await.unwrap();
            assert_eq!(p1.as_ref(), payload.as_slice());

            // Connection 2 (real player) starts from 0 and receives identical bytes
            let (hdr2, c2) = live.read_next_chunk(0).await.unwrap();
            assert_eq!(hdr2, hdr);
            let (p2, end2) = live.read_next_chunk(c2).await.unwrap();
            assert_eq!(p2.as_ref(), payload.as_slice());
            assert!(live.read_next_chunk(end2).await.is_none());
        });
    }

    #[test]
    fn test_http_server_serves_head_and_dsf_stream() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let server = StreamServer::start(&rt, 0).unwrap();
        let live = server.create_stream(StreamKind::Dsf { dsd_rate: 5_644_800 }, 256 * 1024);

        let dsf_block = vec![0x69u8; 8192];
        live.push_bytes(&dsf_block);
        live.mark_eof();

        let url = format!(
            "http://127.0.0.1:{}/stream/{}/audio.dsf",
            server.port(),
            live.token
        );

        rt.block_on(async {
            let client = reqwest::Client::new();
            let head_resp = client.head(&url).send().await.unwrap();
            assert_eq!(head_resp.status(), reqwest::StatusCode::OK);
            assert_eq!(
                head_resp
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok()),
                Some("audio/x-dsf")
            );

            let get_resp = client.get(&url).send().await.unwrap();
            assert_eq!(get_resp.status(), reqwest::StatusCode::OK);
            let bytes = get_resp.bytes().await.unwrap();
            assert_eq!(bytes.len(), 92 + 8192);
            assert_eq!(&bytes[0..4], b"DSD ");
            assert_eq!(&bytes[92..], dsf_block.as_slice());
        });
    }

    #[test]
    fn test_http_server_routes_dlna_receiver_xml_and_soap() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let server = StreamServer::start(&rt, 0).unwrap();
        let rx = DlnaReceiverController::new(server.port());
        server.set_dlna_receiver(Arc::clone(&rx));
        rx.start(&rt);

        let base = format!("http://127.0.0.1:{}", server.port());
        rt.block_on(async {
            let client = reqwest::Client::new();
            let dev_xml = client
                .get(format!("{}/dlna-rx/device.xml", base))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap();
            assert!(dev_xml.contains("MediaRenderer:1"));
            assert!(dev_xml.contains("rooUpscaler"));

            let scpd = client
                .get(format!("{}/dlna-rx/scpd/AVTransport.xml", base))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap();
            assert!(scpd.contains("SetAVTransportURI"));

            let soap_resp = client
                .post(format!("{}/dlna-rx/control/connectionmanager", base))
                .header(
                    "SOAPAction",
                    "\"urn:schemas-upnp-org:service:ConnectionManager:1#GetProtocolInfo\"",
                )
                .body("")
                .send()
                .await
                .unwrap();
            assert_eq!(soap_resp.status(), reqwest::StatusCode::OK);
            let soap_text = soap_resp.text().await.unwrap();
            assert!(soap_text.contains("audio/flac"));
            assert!(soap_text.contains("audio/x-dsf"));
        });
        rx.stop(&rt);
    }

    #[test]
    fn test_stream_constants_preserve_wav24_and_dsf_alignment() {
        assert_eq!(HEAD_CACHE_CAP % 6, 0);
        assert_eq!(HEAD_CACHE_CAP % 8192, 0);
        assert_eq!(STREAM_CHUNK_BYTES % 6, 0);
        assert_eq!(STREAM_CHUNK_BYTES % 8192, 0);
        assert_eq!(StreamKind::Wav24 { rate: 192_000 }.frame_align(), 6);
        assert_eq!(StreamKind::Dsf { dsd_rate: 2_822_400 }.frame_align(), 8192);
    }

    #[test]
    fn test_http_server_rejects_nonzero_range_and_accepts_zero_range() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let server = StreamServer::start(&rt, 0).unwrap();
        let live = server.create_stream(StreamKind::Wav24 { rate: 192_000 }, 256 * 1024);

        let payload = vec![0x11u8; 6 * 1000];
        live.push_bytes(&payload);
        live.mark_eof();

        let url = format!(
            "http://127.0.0.1:{}/stream/{}/audio.wav",
            server.port(),
            live.token
        );

        rt.block_on(async {
            let client = reqwest::Client::new();

            let zero_range = client
                .get(&url)
                .header("Range", "bytes=0-")
                .send()
                .await
                .unwrap();
            assert_eq!(zero_range.status(), reqwest::StatusCode::OK);
            let bytes = zero_range.bytes().await.unwrap();
            assert_eq!(&bytes[0..4], b"RIFF");
            assert_eq!(bytes.len(), 44 + payload.len());

            let mid_range = client
                .get(&url)
                .header("Range", "bytes=4096-")
                .send()
                .await
                .unwrap();
            assert_eq!(
                mid_range.status(),
                reqwest::StatusCode::RANGE_NOT_SATISFIABLE
            );

            let tail_probe = client
                .get(&url)
                .header("Range", "bytes=2147479552-")
                .send()
                .await
                .unwrap();
            assert_eq!(
                tail_probe.status(),
                reqwest::StatusCode::RANGE_NOT_SATISFIABLE
            );
        });
    }

    #[test]
    fn test_stream_jump_after_ring_eviction_preserves_wav24_and_dsf_frame_alignment() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            // 1. WAV24 (6-byte frames), intentionally small unaligned ring_cap to force gap jump.
            let live_wav = LiveHttpStream::new(
                "wav-align".to_string(),
                StreamKind::Wav24 { rate: 192_000 },
                50_000,
            );
            let total_wav_frames = (HEAD_CACHE_CAP + 4 * 24_576) / 6;
            let mut wav_data = Vec::with_capacity(total_wav_frames * 6);
            for i in 0..total_wav_frames {
                let tag = (i as u32).to_le_bytes();
                wav_data.extend_from_slice(&[tag[0], tag[1], tag[2], tag[3], 0xA5, 0x5A]);
            }
            for chunk in wav_data.chunks(24_576) {
                live_wav.push_bytes(chunk);
            }
            live_wav.mark_eof();

            let mut received_wav = Vec::new();
            let mut cursor = 0u64;
            while let Some((chunk, next)) = live_wav.read_next_chunk(cursor).await {
                received_wav.extend_from_slice(&chunk);
                cursor = next;
            }
            assert_eq!(&received_wav[0..4], b"RIFF");
            let pcm_payload = &received_wav[44..];
            assert_eq!(pcm_payload.len() % 6, 0);
            for frame in pcm_payload.chunks_exact(6) {
                assert_eq!(&frame[4..6], &[0xA5, 0x5A]);
            }

            // 2. DSF (8192-byte stereo blocks), intentionally unaligned ring_cap to force block alignment guard.
            let live_dsf = LiveHttpStream::new(
                "dsf-align".to_string(),
                StreamKind::Dsf { dsd_rate: 2_822_400 },
                90_000,
            );
            let total_dsf_blocks = (HEAD_CACHE_CAP + 12 * 8192) / 8192;
            let mut dsf_data = Vec::with_capacity(total_dsf_blocks * 8192);
            for b in 0..total_dsf_blocks {
                let m = (b & 0xFF) as u8;
                dsf_data.extend(std::iter::repeat_n(m, 4096));
                dsf_data.extend(std::iter::repeat_n(m ^ 0xFF, 4096));
            }
            for chunk in dsf_data.chunks(32_768) {
                live_dsf.push_bytes(chunk);
            }
            live_dsf.mark_eof();

            let mut received_dsf = Vec::new();
            let mut dsf_cursor = 0u64;
            while let Some((chunk, next)) = live_dsf.read_next_chunk(dsf_cursor).await {
                received_dsf.extend_from_slice(&chunk);
                dsf_cursor = next;
            }
            assert_eq!(&received_dsf[0..4], b"DSD ");
            let dsf_payload = &received_dsf[92..];
            assert_eq!(dsf_payload.len() % 8192, 0);
            for block in dsf_payload.chunks_exact(8192) {
                let expected_l = block[0];
                let expected_r = expected_l ^ 0xFF;
                assert!(block[..4096].iter().all(|&b| b == expected_l));
                assert!(block[4096..].iter().all(|&b| b == expected_r));
            }
        });
    }

    #[test]
    fn test_http_server_serves_default_and_custom_cover_art() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let server = StreamServer::start(&rt, 0).unwrap();
        let default_path = server.cover_path_for("s-1");
        assert!(default_path.starts_with("/cover/s-1-"));
        assert!(default_path.ends_with(".png"));
        let url = format!("http://127.0.0.1:{}{}", server.port(), default_path);

        rt.block_on(async {
            let client = reqwest::Client::new();
            let resp = client.get(&url).send().await.unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            assert!(resp.headers().get("etag").is_some());
            assert_eq!(
                resp.headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok()),
                Some("image/png")
            );
            let default_bytes = resp.bytes().await.unwrap();
            assert_eq!(default_bytes.as_ref(), DEFAULT_COVER_PNG);

            let custom_jpg = vec![0xFFu8, 0xD8, 0xFF, 0xE0, 0x11, 0x22];
            server.set_cover_art(Some((custom_jpg.clone(), "image/jpeg")));
            let jpg_path = server.cover_path_for("s-1");
            assert_ne!(jpg_path, default_path);
            assert!(jpg_path.ends_with(".jpg"));
            let jpg_url = format!("http://127.0.0.1:{}{}", server.port(), jpg_path);

            let resp2 = client.get(&jpg_url).send().await.unwrap();
            assert_eq!(resp2.status(), reqwest::StatusCode::OK);
            assert!(resp2.headers().get("etag").is_some());
            assert_eq!(
                resp2
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok()),
                Some("image/jpeg")
            );
            let got = resp2.bytes().await.unwrap();
            assert_eq!(got.as_ref(), custom_jpg.as_slice());

            server.set_cover_art(None);
            let reset_path = server.cover_path_for("s-1");
            assert_eq!(reset_path, default_path);
            let reset_url = format!("http://127.0.0.1:{}{}", server.port(), reset_path);
            let resp3 = client.get(&reset_url).send().await.unwrap();
            assert_eq!(
                resp3
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok()),
                Some("image/png")
            );
        });
    }

    #[test]
    fn test_http_server_routes_openhome_receiver_xml_soap_and_gena() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let server = StreamServer::start(&rt, 0).unwrap();
        let oh_rx = OpenHomeReceiverController::new(server.port());
        oh_rx.start(&rt);
        server.set_openhome_receiver(Arc::clone(&oh_rx));

        let base = format!("http://127.0.0.1:{}", server.port());
        rt.block_on(async {
            let client = reqwest::Client::new();
            let dev_xml = client
                .get(format!("{}/oh-rx/device.xml", base))
                .send()
                .await
                .unwrap();
            assert_eq!(dev_xml.status(), reqwest::StatusCode::OK);
            let dev_body = dev_xml.text().await.unwrap();
            assert!(dev_body.contains("urn:av-openhome-org:device:Source:1"));

            let insert_soap = r#"<?xml version="1.0" encoding="utf-8"?>
<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" s:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/">
  <s:Body>
    <u:Insert xmlns:u="urn:av-openhome-org:service:Playlist:1">
      <AfterId>0</AfterId>
      <Uri>http://192.168.1.99/track.flac</Uri>
      <Metadata></Metadata>
    </u:Insert>
  </s:Body>
</s:Envelope>"#;
            let ins_resp = client
                .post(format!("{}/oh-rx/control/playlist", base))
                .header("SOAPACTION", "\"urn:av-openhome-org:service:Playlist:1#Insert\"")
                .body(insert_soap)
                .send()
                .await
                .unwrap();
            assert_eq!(ins_resp.status(), reqwest::StatusCode::OK);
            let ins_body = ins_resp.text().await.unwrap();
            assert!(ins_body.contains("<NewId>1</NewId>"));

            let sub_method = reqwest::Method::from_bytes(b"SUBSCRIBE").unwrap();
            let sub_resp = client
                .request(sub_method, format!("{}/oh-rx/event/playlist", base))
                .header("CALLBACK", "<http://127.0.0.1:1/unused>")
                .header("NT", "upnp:event")
                .header("TIMEOUT", "Second-1800")
                .send()
                .await
                .unwrap();
            assert_eq!(sub_resp.status(), reqwest::StatusCode::OK);
            assert!(sub_resp.headers().get("sid").is_some());
        });

        oh_rx.stop(&rt);
    }

    #[test]
    fn test_high_rate_head_cache_prevents_probe_eviction_jump() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let live = LiveHttpStream::new(
                "wav384".to_string(),
                StreamKind::Wav24 { rate: 384_000 },
                2 * 1024 * 1024,
            );
            // Push ~2.5s of 384kHz 24-bit stereo (~5.76 MB) which exceeds old 1.5MB HEAD_CACHE_CAP.
            let frames = 384_000usize * 2 + 192_000;
            let mut payload = Vec::with_capacity(frames * 6);
            for i in 0..frames {
                let tag = (i as u32).to_le_bytes();
                payload.extend_from_slice(&[tag[0], tag[1], tag[2], tag[3], 0x33, 0xCC]);
            }
            for chunk in payload.chunks(49_152) {
                live.push_bytes(chunk);
            }
            live.mark_eof();

            // Connection 1 (probe) reads everything then drops
            let mut probe_cursor = 0u64;
            let mut probe_len = 0usize;
            while let Some((chunk, next)) = live.read_next_chunk(probe_cursor).await {
                probe_len += chunk.len();
                probe_cursor = next;
            }
            assert_eq!(probe_len, 44 + payload.len());

            // Connection 2 (real player) reads from offset 0 and must receive 100% continuous bytes
            let mut real_bytes = Vec::with_capacity(44 + payload.len());
            let mut cursor = 0u64;
            while let Some((chunk, next)) = live.read_next_chunk(cursor).await {
                real_bytes.extend_from_slice(&chunk);
                cursor = next;
            }
            assert_eq!(real_bytes.len(), 44 + payload.len());
            assert_eq!(&real_bytes[44..], payload.as_slice());
        });
    }
}
