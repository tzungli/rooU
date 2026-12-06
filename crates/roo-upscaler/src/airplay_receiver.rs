//! AirPlay 1 (RAOP) Audio Receiver for rooUpscaler.
//!
//! Advertises `_raop._tcp.local.` via `airplay_mdns`, handles Apple RTSP sessions
//! (`OPTIONS`, `ANNOUNCE`, `SETUP`, `RECORD`, `SET_PARAMETER`, `GET_PARAMETER`,
//! `FLUSH`, `TEARDOWN`), decrypts AES-128-CBC RTP packets, decodes ALAC / 16-bit LPCM,
//! reorders out-of-order packets with a sequence-unwrapping jitter buffer, and pushes
//! decoded 44.1 kHz stereo `f64` chunks to `AudioEngine` for real-time `roo-dsp` upsampling.

use crate::airplay_mdns::{
    spawn_raop_mdns_responder, RaopMdnsConfig, RAOP_HW_ADDR, RAOP_HW_HEX,
};
use crate::dlna_client::detect_lan_ipv4_for_target;
use aes::cipher::{BlockDecryptMut, KeyIvInit};
use anyhow::{anyhow, Result};
use base64::engine::general_purpose::STANDARD_NO_PAD as B64_NO_PAD;
use base64::Engine;
use rsa::pkcs1::DecodeRsaPrivateKey;
use rsa::pkcs1v15::Pkcs1v15Sign;
use rsa::{Oaep, RsaPrivateKey};
use sha1::Sha1;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};
use symphonia::core::audio::{AudioBufferRef, Signal};
use symphonia::core::codecs::{CodecParameters, Decoder, DecoderOptions, CODEC_TYPE_ALAC};
use symphonia::core::formats::Packet;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream, UdpSocket};
use tokio::sync::watch;

type Aes128CbcDec = cbc::Decryptor<aes::Aes128>;

#[derive(Debug, Clone)]
pub enum AirPlayRxCommand {
    StartStream {
        session_id: u64,
        client_name: String,
        codec: String,
    },
    Flush {
        session_id: u64,
        flush_epoch: u64,
    },
    Metadata {
        session_id: u64,
        title: String,
        artist: String,
        album: String,
    },
    CoverArt {
        session_id: u64,
        mime: &'static str,
        data: Vec<u8>,
    },
    Volume(f64),
    StopStream {
        session_id: u64,
    },
}

#[derive(Debug, Clone, Default)]
pub struct AirPlayRxState {
    pub enabled: bool,
    pub running: bool,
    pub rtsp_port: u16,
    pub has_rsa_key: bool,
    pub streaming: bool,
    pub session_id: u64,
    pub client_name: String,
    pub codec: String,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub volume_db: f64,
}

#[derive(Debug)]
pub struct AirPlayPcmChunk {
    pub session_id: u64,
    pub flush_epoch: u64,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
}

struct PcmQueueInner {
    active_session: u64,
    flush_epoch: u64,
    chunks: VecDeque<AirPlayPcmChunk>,
}

/// Bounded PCM handoff queue between the RTP decode thread and `AudioEngine`.
pub struct AirPlayPcmQueue {
    inner: Mutex<PcmQueueInner>,
    cvar: Condvar,
    max_chunks: usize,
}

impl AirPlayPcmQueue {
    pub fn new(max_chunks: usize) -> Self {
        Self {
            inner: Mutex::new(PcmQueueInner {
                active_session: 0,
                flush_epoch: 0,
                chunks: VecDeque::with_capacity(max_chunks),
            }),
            cvar: Condvar::new(),
            max_chunks: max_chunks.max(8),
        }
    }

    pub fn start_session(&self, session_id: u64, flush_epoch: u64) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.active_session = session_id;
        g.flush_epoch = flush_epoch;
        g.chunks.clear();
        self.cvar.notify_all();
    }

    pub fn flush(&self, session_id: u64, flush_epoch: u64) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.active_session == session_id {
            g.flush_epoch = flush_epoch;
            g.chunks.clear();
            self.cvar.notify_all();
        }
    }

    pub fn stop_session(&self, session_id: u64) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.active_session == session_id {
            g.active_session = 0;
            g.chunks.clear();
            self.cvar.notify_all();
        }
    }

    pub fn push(&self, chunk: AirPlayPcmChunk) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.active_session != chunk.session_id || chunk.flush_epoch < g.flush_epoch {
            return;
        }
        while g.chunks.len() >= self.max_chunks {
            g.chunks.pop_front();
        }
        g.chunks.push_back(chunk);
        self.cvar.notify_one();
    }

    pub fn pop_wait(
        &self,
        session_id: u64,
        timeout: Duration,
    ) -> (Option<AirPlayPcmChunk>, u64, bool) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.active_session != session_id {
            return (None, g.flush_epoch, false);
        }
        if let Some(c) = g.chunks.pop_front() {
            return (Some(c), g.flush_epoch, true);
        }
        let (next, _) = self
            .cvar
            .wait_timeout(g, timeout)
            .unwrap_or_else(|e| e.into_inner());
        g = next;
        let alive = g.active_session == session_id;
        let epoch = g.flush_epoch;
        let chunk = if alive { g.chunks.pop_front() } else { None };
        (chunk, epoch, alive)
    }
}

/// Decode Base64 strings sent by Apple RAOP clients (frequently missing `=` padding).
pub fn decode_b64_flexible(s: &str) -> std::result::Result<Vec<u8>, base64::DecodeError> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace() && *c != '=').collect();
    B64_NO_PAD.decode(clean.as_bytes())
}

fn parse_pkcs1_key_flexible(pem: &str) -> Result<RsaPrivateKey> {
    let trimmed = pem.trim_start_matches('\u{feff}').trim();
    if let Ok(k) = RsaPrivateKey::from_pkcs1_pem(trimmed) {
        return Ok(k);
    }
    let b64_body: String = trimmed
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("-----BEGIN") && !line.starts_with("-----END"))
        .collect::<Vec<_>>()
        .concat();
    let der = decode_b64_flexible(&b64_body)
        .map_err(|e| anyhow!("Base64 decode failed on PKCS#1 key: {}", e))?;
    RsaPrivateKey::from_pkcs1_der(&der).map_err(|e| anyhow!("PKCS#1 DER parse failed: {}", e))
}

const DEFAULT_RAOP_KEY_URL: &str =
    "https://raw.githubusercontent.com/juhovh/shairplay/master/airport.key";

fn download_raop_rsa_key_to_path(dest: &std::path::Path) -> Option<RsaPrivateKey> {
    let url = std::env::var("ROOU_RAOP_KEY_URL")
        .ok()
        .filter(|u| !u.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_RAOP_KEY_URL.to_string());

    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(10))
        .build()
        .ok()?;

    let resp = match client.get(&url).send() {
        Ok(r) if r.status().is_success() => r,
        Ok(r) => {
            tracing::warn!("Failed to download raop_airport.key from {}: HTTP {}", url, r.status());
            return None;
        }
        Err(e) => {
            tracing::warn!("Failed to download raop_airport.key from {}: {}", url, e);
            return None;
        }
    };

    let pem = match resp.text() {
        Ok(t) => t,
        Err(e) => {
            tracing::warn!("Failed to read downloaded raop_airport.key body: {}", e);
            return None;
        }
    };

    let key = match parse_pkcs1_key_flexible(&pem) {
        Ok(k) => k,
        Err(e) => {
            tracing::warn!("Downloaded raop_airport.key failed PKCS#1 parse: {}", e);
            return None;
        }
    };

    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    match std::fs::write(dest, pem.as_bytes()) {
        Ok(()) => tracing::info!("Downloaded and saved raop_airport.key to {}", dest.display()),
        Err(e) => tracing::warn!(
            "Parsed downloaded raop_airport.key, but failed to save to {}: {}",
            dest.display(),
            e
        ),
    }

    Some(key)
}

fn load_raop_rsa_key() -> Option<RsaPrivateKey> {
    for env_key in ["ROOU_RAOP_KEY_PEM", "ROOPLAYER_RAOP_KEY_PEM"] {
        if let Ok(pem) = std::env::var(env_key) {
            if let Ok(k) = parse_pkcs1_key_flexible(&pem) {
                tracing::info!("Loaded AirPlay RSA key from {}", env_key);
                return Some(k);
            }
        }
    }

    let exe_key_path = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("raop_airport.key")));

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(ref path) = exe_key_path {
        candidates.push(path.clone());
    }
    candidates.push(PathBuf::from("raop_airport.key"));
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        let base = PathBuf::from(local_app_data);
        candidates.push(base.join("rooU").join("raop_airport.key"));
        candidates.push(base.join("rooPlayer").join("raop_airport.key"));
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let base = PathBuf::from(home);
        candidates.push(base.join(".roou").join("raop_airport.key"));
        candidates.push(base.join(".rooplayer").join("raop_airport.key"));
    }

    for path in candidates {
        if let Ok(pem) = std::fs::read_to_string(&path) {
            match parse_pkcs1_key_flexible(&pem) {
                Ok(k) => {
                    tracing::info!("Loaded AirPlay RSA key from {}", path.display());
                    return Some(k);
                }
                Err(e) => {
                    tracing::warn!(
                        "Found {} but failed to parse PKCS#1 RSA key: {}",
                        path.display(),
                        e
                    );
                }
            }
        }
    }

    let dest = exe_key_path.unwrap_or_else(|| PathBuf::from("raop_airport.key"));
    if let Some(k) = download_raop_rsa_key_to_path(&dest) {
        return Some(k);
    }

    tracing::info!(
        "No raop_airport.key found or downloaded; advertising et=0 (unencrypted AirPlay senders supported)"
    );
    None
}

/// Convert AirPlay volume in dB (`-144.0` = mute, `-30..0` = attenuation) to linear amplitude.
pub fn airplay_volume_db_to_linear(db: f64) -> f64 {
    if !db.is_finite() || db <= -140.0 {
        return 0.0;
    }
    if db >= 0.0 {
        return 1.0;
    }
    10.0f64.powf(db / 20.0).clamp(0.0, 1.0)
}

/// Parse RAOP SDP `a=fmtp:96 ...` parameters into the 24-byte ALAC Magic Cookie expected by Symphonia.
pub fn build_alac_magic_cookie_from_fmtp(fmtp: &str) -> Option<Vec<u8>> {
    let nums: Vec<u32> = fmtp
        .split_whitespace()
        .filter_map(|tok| tok.parse::<u32>().ok())
        .collect();
    // Format: [payloadType(96), frameLength, compatVersion, bitDepth, pb, mb, kb, numChannels, maxRun, maxFrameBytes, avgBitRate, sampleRate]
    let offset = if nums.len() >= 12 && nums[0] == 96 {
        1
    } else {
        0
    };
    if nums.len() < offset + 11 {
        return None;
    }
    let mut cookie = Vec::with_capacity(24);
    cookie.extend_from_slice(&nums[offset].to_be_bytes()); // frameLength (u32)
    cookie.push(nums[offset + 1] as u8); // compatibleVersion
    cookie.push(nums[offset + 2] as u8); // bitDepth
    cookie.push(nums[offset + 3] as u8); // pb
    cookie.push(nums[offset + 4] as u8); // mb
    cookie.push(nums[offset + 5] as u8); // kb
    cookie.push(nums[offset + 6] as u8); // numChannels
    cookie.extend_from_slice(&(nums[offset + 7] as u16).to_be_bytes()); // maxRun (u16)
    cookie.extend_from_slice(&nums[offset + 8].to_be_bytes()); // maxFrameBytes (u32)
    cookie.extend_from_slice(&nums[offset + 9].to_be_bytes()); // avgBitRate (u32)
    cookie.extend_from_slice(&nums[offset + 10].to_be_bytes()); // sampleRate (u32)
    Some(cookie)
}

/// Parse DMAP (`application/x-dmap-tagged`) metadata for title (`minm`), artist (`asar`), and album (`asal`).
pub fn parse_dmap_metadata(data: &[u8]) -> (Option<String>, Option<String>, Option<String>) {
    let mut title = None;
    let mut artist = None;
    let mut album = None;
    parse_dmap_recursive(data, &mut title, &mut artist, &mut album);
    (title, artist, album)
}

fn parse_dmap_recursive(
    data: &[u8],
    title: &mut Option<String>,
    artist: &mut Option<String>,
    album: &mut Option<String>,
) {
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let tag = &data[pos..pos + 4];
        let len = u32::from_be_bytes([
            data[pos + 4],
            data[pos + 5],
            data[pos + 6],
            data[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + len > data.len() {
            break;
        }
        let val = &data[pos..pos + len];
        pos += len;

        match tag {
            b"mlit" | b"mdcl" | b"mlcl" => parse_dmap_recursive(val, title, artist, album),
            b"minm" => {
                if let Ok(s) = std::str::from_utf8(val) {
                    let t = s.trim();
                    if !t.is_empty() {
                        *title = Some(t.to_string());
                    }
                }
            }
            b"asar" => {
                if let Ok(s) = std::str::from_utf8(val) {
                    let t = s.trim();
                    if !t.is_empty() {
                        *artist = Some(t.to_string());
                    }
                }
            }
            b"asal" => {
                if let Ok(s) = std::str::from_utf8(val) {
                    let t = s.trim();
                    if !t.is_empty() {
                        *album = Some(t.to_string());
                    }
                }
            }
            _ => {}
        }
    }
}

#[derive(Clone, Default)]
struct RaopSessionParams {
    aes_key: Option<[u8; 16]>,
    aes_iv: Option<[u8; 16]>,
    alac_cookie: Option<Vec<u8>>,
    is_alac: bool,
    client_name: String,
}

#[derive(Clone)]
pub struct AirPlayReceiverController {
    running: Arc<AtomicBool>,
    stop_flag: Arc<Mutex<Arc<AtomicBool>>>,
    client_gen: Arc<AtomicU64>,
    stream_seq: Arc<AtomicU64>,
    flush_epoch: Arc<AtomicU64>,
    status: Arc<RwLock<AirPlayRxState>>,
    pcm_queue: Arc<AirPlayPcmQueue>,
    cmd_tx: Arc<Mutex<Option<mpsc::Sender<AirPlayRxCommand>>>>,
    thread_handle: Arc<Mutex<Option<std::thread::JoinHandle<()>>>>,
}

impl AirPlayReceiverController {
    pub fn new() -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            stop_flag: Arc::new(Mutex::new(Arc::new(AtomicBool::new(false)))),
            client_gen: Arc::new(AtomicU64::new(0)),
            stream_seq: Arc::new(AtomicU64::new(0)),
            flush_epoch: Arc::new(AtomicU64::new(0)),
            status: Arc::new(RwLock::new(AirPlayRxState::default())),
            pcm_queue: Arc::new(AirPlayPcmQueue::new(256)),
            cmd_tx: Arc::new(Mutex::new(None)),
            thread_handle: Arc::new(Mutex::new(None)),
        }
    }

    pub fn pcm_queue(&self) -> Arc<AirPlayPcmQueue> {
        Arc::clone(&self.pcm_queue)
    }

    pub fn status(&self) -> AirPlayRxState {
        self.status
            .read()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    pub fn start(
        &self,
        friendly_name: impl Into<String>,
        cmd_tx: mpsc::Sender<AirPlayRxCommand>,
    ) -> Result<()> {
        if self.running.swap(true, Ordering::SeqCst) {
            return Ok(());
        }

        let stop = Arc::new(AtomicBool::new(false));
        *self.stop_flag.lock().unwrap_or_else(|e| e.into_inner()) = Arc::clone(&stop);
        *self.cmd_tx.lock().unwrap_or_else(|e| e.into_inner()) = Some(cmd_tx);

        {
            let mut st = self.status.write().unwrap_or_else(|e| e.into_inner());
            st.enabled = true;
            st.running = true;
        }

        let ctrl = self.clone();
        let friendly = friendly_name.into();
        let handle = std::thread::Builder::new()
            .name("roo-airplay-rtsp".to_string())
            .spawn(move || {
                let rsa_key = load_raop_rsa_key().map(Arc::new);
                let has_rsa_key = rsa_key.is_some();
                if let Ok(mut st) = ctrl.status.write() {
                    st.has_rsa_key = has_rsa_key;
                }

                let rt = match tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                {
                    Ok(r) => r,
                    Err(e) => {
                        tracing::error!("Failed to build Tokio runtime for AirPlay RX: {}", e);
                        ctrl.running.store(false, Ordering::SeqCst);
                        return;
                    }
                };
                let ctrl_srv = ctrl.clone();
                let stop_srv = stop.clone();
                rt.block_on(async move {
                    if let Err(e) = run_rtsp_server(ctrl_srv, stop_srv, friendly, rsa_key).await {
                        tracing::warn!("AirPlay RTSP server stopped with error: {}", e);
                    }
                });
                ctrl.running.store(false, Ordering::SeqCst);
                if let Ok(mut st) = ctrl.status.write() {
                    st.running = false;
                    st.streaming = false;
                    st.rtsp_port = 0;
                    st.client_name.clear();
                }
            })?;

        *self
            .thread_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(handle);
        Ok(())
    }

    pub fn stop(&self) {
        let stop = self
            .stop_flag
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        stop.store(true, Ordering::SeqCst);
        let old_sid = {
            let mut st = self.status.write().unwrap_or_else(|e| e.into_inner());
            st.enabled = false;
            st.running = false;
            st.streaming = false;
            st.client_name.clear();
            let sid = st.session_id;
            st.session_id = 0;
            sid
        };
        if old_sid > 0 {
            self.pcm_queue.stop_session(old_sid);
            self.emit(AirPlayRxCommand::StopStream {
                session_id: old_sid,
            });
        }
        self.client_gen.fetch_add(1, Ordering::SeqCst);
        self.running.store(false, Ordering::SeqCst);

        if let Some(handle) = self
            .thread_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
        *self.cmd_tx.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn emit(&self, cmd: AirPlayRxCommand) {
        if let Some(tx) = self
            .cmd_tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let _ = tx.send(cmd);
        }
    }
}

async fn wait_for_stop(stop_rx: &mut watch::Receiver<bool>) {
    if *stop_rx.borrow() {
        return;
    }
    loop {
        if stop_rx.changed().await.is_err() || *stop_rx.borrow() {
            break;
        }
    }
}

fn configure_rtsp_tcp_socket(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
    let sock = socket2::SockRef::from(stream);
    let keepalive = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(15))
        .with_interval(Duration::from_secs(5));
    let _ = sock.set_keepalive(true);
    let _ = sock.set_tcp_keepalive(&keepalive);
}

pub fn parse_transport_ports(transport: &str) -> (Option<u16>, Option<u16>) {
    let mut control_port = None;
    let mut timing_port = None;
    for part in transport.split(';') {
        if let Some((k, v)) = part.trim().split_once('=') {
            let key = k.trim();
            if key.eq_ignore_ascii_case("control_port") {
                control_port = v.trim().parse::<u16>().ok();
            } else if key.eq_ignore_ascii_case("timing_port") {
                timing_port = v.trim().parse::<u16>().ok();
            }
        }
    }
    (control_port, timing_port)
}

fn write_ntp_timestamp(dst: &mut [u8], now: Duration) {
    let ntp_sec = (now.as_secs() + 2_208_988_800) as u32;
    let ntp_frac = ((now.subsec_nanos() as u64) << 32) / 1_000_000_000;
    dst[0..4].copy_from_slice(&ntp_sec.to_be_bytes());
    dst[4..8].copy_from_slice(&(ntp_frac as u32).to_be_bytes());
}

pub fn build_ntp_timing_request_packet(now: Duration) -> [u8; 32] {
    let mut pkt = [0u8; 32];
    pkt[0] = 0x80;
    pkt[1] = 0xD2;
    pkt[2] = 0x00;
    pkt[3] = 0x07;
    write_ntp_timestamp(&mut pkt[24..32], now);
    pkt
}

async fn bind_rtsp_listener() -> Result<TcpListener> {
    for port in [5000u16, 5050, 0] {
        let addr = format!("0.0.0.0:{}", port);
        if let Ok(listener) = TcpListener::bind(&addr).await {
            return Ok(listener);
        }
    }
    Err(anyhow!("Unable to bind AirPlay RTSP listener port"))
}

async fn run_rtsp_server(
    ctrl: AirPlayReceiverController,
    stop: Arc<AtomicBool>,
    friendly_name: String,
    rsa_key: Option<Arc<RsaPrivateKey>>,
) -> Result<()> {
    let listener = bind_rtsp_listener().await?;
    let port = listener.local_addr()?.port();
    if let Ok(mut st) = ctrl.status.write() {
        st.rtsp_port = port;
    }
    tracing::info!("AirPlay RTSP listening on 0.0.0.0:{}", port);

    let mdns_cfg = RaopMdnsConfig {
        instance_prefix: RAOP_HW_HEX.to_string(),
        friendly_name,
        hostname_label: "rooupscaler".to_string(),
        rtsp_port: port,
        has_rsa_key: rsa_key.is_some(),
    };
    let mdns_stop = Arc::new(AtomicBool::new(false));
    let mdns_handle = spawn_raop_mdns_responder(mdns_cfg, Arc::clone(&mdns_stop));
    let (stop_tx, stop_rx) = watch::channel(false);

    while !stop.load(Ordering::Relaxed) {
        match tokio::time::timeout(Duration::from_millis(500), listener.accept()).await {
            Ok(Ok((stream, peer))) => {
                configure_rtsp_tcp_socket(&stream);
                let c = ctrl.clone();
                let s = Arc::clone(&stop);
                let rx = stop_rx.clone();
                let k = rsa_key.clone();
                tokio::spawn(async move {
                    if let Err(e) = handle_rtsp_client(c, stream, peer, s, rx, k).await {
                        tracing::info!("AirPlay RTSP client {} closed: {}", peer, e);
                    }
                });
            }
            Ok(Err(e)) => {
                tracing::debug!("AirPlay RTSP accept error: {}", e);
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(_) => {}
        }
    }

    let _ = stop_tx.send(true);
    mdns_stop.store(true, Ordering::SeqCst);
    let _ = tokio::task::spawn_blocking(move || {
        let _ = mdns_handle.join();
    })
    .await;
    Ok(())
}

async fn read_rtsp_request(
    reader: &mut BufReader<tokio::net::tcp::OwnedReadHalf>,
    stop_rx: &mut watch::Receiver<bool>,
) -> Result<Option<(String, HashMap<String, String>, Vec<u8>)>> {
    let mut request_line = String::new();
    loop {
        if *stop_rx.borrow() {
            return Ok(None);
        }
        request_line.clear();
        let read_res = tokio::select! {
            biased;
            _ = wait_for_stop(stop_rx) => return Ok(None),
            r = reader.read_line(&mut request_line) => r,
        };
        match read_res {
            Ok(0) => return Ok(None),
            Ok(_) => {
                if !request_line.trim().is_empty() {
                    break;
                }
            }
            Err(e) => return Err(e.into()),
        }
    }

    let method = request_line
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_uppercase();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    let mut headers = HashMap::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = tokio::select! {
            biased;
            _ = wait_for_stop(stop_rx) => return Ok(None),
            r = tokio::time::timeout_at(deadline, reader.read_line(&mut line)) => match r {
                Ok(inner) => inner?,
                Err(_) => return Err(anyhow!("RTSP header read timed out")),
            },
        };
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len = headers
        .get("content-length")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0)
        .min(4 * 1024 * 1024);

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        tokio::select! {
            biased;
            _ = wait_for_stop(stop_rx) => return Ok(None),
            r = tokio::time::timeout_at(deadline, reader.read_exact(&mut body)) => match r {
                Ok(inner) => {
                    inner?;
                }
                Err(_) => return Err(anyhow!("RTSP body read timed out")),
            },
        }
    }

    Ok(Some((method, headers, body)))
}

async fn handle_rtsp_client(
    ctrl: AirPlayReceiverController,
    stream: TcpStream,
    peer: SocketAddr,
    stop: Arc<AtomicBool>,
    mut stop_rx: watch::Receiver<bool>,
    rsa_key: Option<Arc<RsaPrivateKey>>,
) -> Result<()> {
    let local_ip = match stream.local_addr()?.ip() {
        IpAddr::V4(v4) if !v4.is_unspecified() => v4,
        _ => match peer.ip() {
            IpAddr::V4(pv4) => detect_lan_ipv4_for_target(&pv4.to_string()),
            IpAddr::V6(_) => Ipv4Addr::LOCALHOST,
        },
    };

    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);

    let mut session = RaopSessionParams::default();
    let mut rtp_stop: Option<Arc<AtomicBool>> = None;
    let mut owner_gen: Option<u64> = None;
    let mut active_session_id: u64 = 0;

    while !stop.load(Ordering::Relaxed) {
        let Some((method, headers, body)) = read_rtsp_request(&mut reader, &mut stop_rx).await?
        else {
            break;
        };

        let cseq = headers
            .get("cseq")
            .cloned()
            .unwrap_or_else(|| "1".to_string());
        if let Some(ua) = headers
            .get("x-apple-client-name")
            .or_else(|| headers.get("user-agent"))
        {
            if session.client_name.is_empty() {
                session.client_name = ua.clone();
            }
        }

        let mut extra_headers = String::new();
        let mut resp_body = Vec::new();

        match method.as_str() {
            "OPTIONS" => {
                extra_headers.push_str(
                    "Public: ANNOUNCE, SETUP, RECORD, PAUSE, FLUSH, TEARDOWN, OPTIONS, GET_PARAMETER, SET_PARAMETER\r\n",
                );
                if let Some(challenge_b64) = headers.get("apple-challenge") {
                    if let Some(key) = rsa_key.as_ref() {
                        match decode_b64_flexible(challenge_b64) {
                            Ok(challenge) => {
                                let mut msg = Vec::with_capacity(64);
                                msg.extend_from_slice(&challenge);
                                msg.extend_from_slice(&local_ip.octets());
                                msg.extend_from_slice(&RAOP_HW_ADDR);
                                if msg.len() < 32 {
                                    msg.resize(32, 0);
                                }
                                if let Ok(sig) = key.sign(Pkcs1v15Sign::new_unprefixed(), &msg) {
                                    extra_headers.push_str(&format!(
                                        "Apple-Response: {}\r\n",
                                        B64_NO_PAD.encode(sig)
                                    ));
                                }
                            }
                            Err(e) => {
                                tracing::warn!("AirPlay Apple-Challenge Base64 decode failed: {}", e);
                            }
                        }
                    } else {
                        tracing::warn!(
                            "AirPlay client sent Apple-Challenge without raop_airport.key"
                        );
                    }
                }
            }
            "ANNOUNCE" => {
                let sdp = String::from_utf8_lossy(&body);
                for line in sdp.lines() {
                    let l = line.trim();
                    if let Some(rest) = l.strip_prefix("a=rtpmap:") {
                        if rest.to_ascii_lowercase().contains("applelossless") {
                            session.is_alac = true;
                        }
                    } else if let Some(rest) = l.strip_prefix("a=fmtp:") {
                        if let Some(cookie) = build_alac_magic_cookie_from_fmtp(rest) {
                            session.alac_cookie = Some(cookie);
                            session.is_alac = true;
                        }
                    } else if let Some(rest) = l.strip_prefix("a=rsaaeskey:") {
                        if let Some(key) = rsa_key.as_ref() {
                            if let Ok(enc) = decode_b64_flexible(rest) {
                                if let Ok(dec) = key.decrypt(Oaep::new::<Sha1>(), &enc) {
                                    if dec.len() == 16 {
                                        let mut k = [0u8; 16];
                                        k.copy_from_slice(&dec);
                                        session.aes_key = Some(k);
                                    }
                                }
                            }
                        }
                    } else if let Some(rest) = l.strip_prefix("a=aesiv:") {
                        if let Ok(iv_bytes) = decode_b64_flexible(rest) {
                            if iv_bytes.len() == 16 {
                                let mut iv = [0u8; 16];
                                iv.copy_from_slice(&iv_bytes);
                                session.aes_iv = Some(iv);
                            }
                        }
                    }
                }
            }
            "SETUP" => {
                if let Some(prev) = rtp_stop.take() {
                    prev.store(true, Ordering::SeqCst);
                }
                let my_gen = ctrl.client_gen.fetch_add(1, Ordering::SeqCst) + 1;
                owner_gen = Some(my_gen);
                let sid = ctrl.stream_seq.fetch_add(1, Ordering::SeqCst) + 1;
                active_session_id = sid;
                let init_epoch = ctrl.flush_epoch.fetch_add(1, Ordering::SeqCst) + 1;
                ctrl.pcm_queue.start_session(sid, init_epoch);

                let (client_ctrl_port, client_timing_port) = headers
                    .get("transport")
                    .map(|t| parse_transport_ports(t))
                    .unwrap_or((None, None));
                let client_ctrl_addr = client_ctrl_port
                    .filter(|&p| p > 0)
                    .map(|p| SocketAddr::new(peer.ip(), p));
                let client_timing_addr = client_timing_port
                    .filter(|&p| p > 0)
                    .map(|p| SocketAddr::new(peer.ip(), p));

                let audio_sock = bind_udp_socket_with_recv_buf(2 * 1024 * 1024)?;
                let ctrl_sock = Arc::new(bind_udp_socket_with_recv_buf(256 * 1024)?);
                let time_sock = bind_udp_socket_with_recv_buf(256 * 1024)?;

                let audio_port = audio_sock.local_addr()?.port();
                let control_port = ctrl_sock.local_addr()?.port();
                let timing_port = time_sock.local_addr()?.port();

                let stop_tok = Arc::new(AtomicBool::new(false));
                rtp_stop = Some(Arc::clone(&stop_tok));

                let shared_jitter = Arc::new((
                    Mutex::new(SharedJitterState {
                        queue: RtpJitterBuffer::new(JITTER_PREBUFFER_PKTS),
                        seen_flush_epoch: init_epoch,
                        free_bufs: Vec::with_capacity(32),
                        closed: false,
                    }),
                    Condvar::new(),
                ));

                tokio::spawn(run_rtp_audio_loop(
                    ctrl.clone(),
                    audio_sock,
                    Arc::clone(&ctrl_sock),
                    client_ctrl_addr,
                    Arc::clone(&shared_jitter),
                    session.clone(),
                    Arc::clone(&stop_tok),
                    Arc::clone(&stop),
                    my_gen,
                    sid,
                ));
                tokio::spawn(run_timing_loop(
                    time_sock,
                    client_timing_addr,
                    Arc::clone(&stop_tok),
                ));
                tokio::spawn(run_control_loop(
                    ctrl.clone(),
                    ctrl_sock,
                    shared_jitter,
                    stop_tok,
                ));

                extra_headers.push_str(&format!(
                    "Transport: RTP/AVP/UDP;unicast;interleaved=0-1;mode=record;control_port={};timing_port={};server_port={}\r\n",
                    control_port, timing_port, audio_port
                ));
                extra_headers.push_str("Session: 1\r\n");
                extra_headers.push_str("Audio-Jack-Status: connected; type=analog\r\n");
            }
            "RECORD" => {
                if active_session_id == 0 {
                    active_session_id = ctrl.stream_seq.fetch_add(1, Ordering::SeqCst) + 1;
                }
                let epoch = ctrl.flush_epoch.fetch_add(1, Ordering::SeqCst) + 1;
                ctrl.pcm_queue.start_session(active_session_id, epoch);

                let cname = if session.client_name.is_empty() {
                    peer.ip().to_string()
                } else {
                    session.client_name.clone()
                };
                let codec = if session.is_alac {
                    "ALAC".to_string()
                } else {
                    "LPCM".to_string()
                };

                let already_streaming = {
                    let mut st = ctrl.status.write().unwrap_or_else(|e| e.into_inner());
                    let was_same = st.streaming && st.session_id == active_session_id;
                    st.streaming = true;
                    st.session_id = active_session_id;
                    st.client_name = cname.clone();
                    st.codec = codec.clone();
                    if !was_same {
                        st.title.clear();
                        st.artist.clear();
                        st.album.clear();
                    }
                    was_same
                };

                if already_streaming {
                    ctrl.emit(AirPlayRxCommand::Flush {
                        session_id: active_session_id,
                        flush_epoch: epoch,
                    });
                } else {
                    ctrl.emit(AirPlayRxCommand::StartStream {
                        session_id: active_session_id,
                        client_name: cname,
                        codec,
                    });
                }
                extra_headers.push_str("Audio-Latency: 11025\r\n");
            }
            "SET_PARAMETER" => {
                let ctype = headers
                    .get("content-type")
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                if ctype.starts_with("text/parameters") {
                    let text = String::from_utf8_lossy(&body);
                    for line in text.lines() {
                        if let Some(vol_str) = line.trim().strip_prefix("volume:") {
                            if let Ok(db) = vol_str.trim().parse::<f64>() {
                                let lin = airplay_volume_db_to_linear(db);
                                if let Ok(mut st) = ctrl.status.write() {
                                    st.volume_db = db;
                                }
                                ctrl.emit(AirPlayRxCommand::Volume(lin));
                            }
                        }
                    }
                } else if ctype.starts_with("application/x-dmap-tagged") {
                    let (t, a, al) = parse_dmap_metadata(&body);
                    let (title, artist, album) = {
                        let mut st = ctrl.status.write().unwrap_or_else(|e| e.into_inner());
                        if let Some(v) = t {
                            st.title = v;
                        }
                        if let Some(v) = a {
                            st.artist = v;
                        }
                        if let Some(v) = al {
                            st.album = v;
                        }
                        (st.title.clone(), st.artist.clone(), st.album.clone())
                    };
                    ctrl.emit(AirPlayRxCommand::Metadata {
                        session_id: active_session_id,
                        title,
                        artist,
                        album,
                    });
                } else if ctype.starts_with("image/") && !body.is_empty() {
                    let mime = if ctype.contains("png") {
                        "image/png"
                    } else {
                        "image/jpeg"
                    };
                    ctrl.emit(AirPlayRxCommand::CoverArt {
                        session_id: active_session_id,
                        mime,
                        data: body,
                    });
                }
            }
            "GET_PARAMETER" => {
                let req_text = String::from_utf8_lossy(&body).to_ascii_lowercase();
                if !body.is_empty() && req_text.contains("volume") {
                    let cur_db = ctrl.status.read().map(|s| s.volume_db).unwrap_or(0.0);
                    resp_body = format!("volume: {:.6}\r\n", cur_db).into_bytes();
                    extra_headers.push_str("Content-Type: text/parameters\r\n");
                }
            }
            "FLUSH" => {
                let epoch = ctrl.flush_epoch.fetch_add(1, Ordering::SeqCst) + 1;
                if active_session_id > 0 {
                    ctrl.pcm_queue.flush(active_session_id, epoch);
                    ctrl.emit(AirPlayRxCommand::Flush {
                        session_id: active_session_id,
                        flush_epoch: epoch,
                    });
                }
            }
            "TEARDOWN" => {
                if let Some(prev) = rtp_stop.take() {
                    prev.store(true, Ordering::SeqCst);
                }
                if active_session_id > 0 {
                    ctrl.pcm_queue.stop_session(active_session_id);
                    ctrl.emit(AirPlayRxCommand::StopStream {
                        session_id: active_session_id,
                    });
                }
                {
                    let mut st = ctrl.status.write().unwrap_or_else(|e| e.into_inner());
                    if st.session_id == active_session_id {
                        st.streaming = false;
                        st.session_id = 0;
                        st.client_name.clear();
                    }
                }
                let resp = format!(
                    "RTSP/1.0 200 OK\r\nCSeq: {}\r\nServer: AirTunes/130.14\r\nConnection: close\r\n\r\n",
                    cseq
                );
                let _ = write_half.write_all(resp.as_bytes()).await;
                break;
            }
            _ => {}
        }

        if active_session_id > 0 && method != "SETUP" && !extra_headers.contains("Session:") {
            extra_headers.push_str("Session: 1\r\n");
        }

        let mut resp = format!(
            "RTSP/1.0 200 OK\r\nCSeq: {}\r\nServer: AirTunes/130.14\r\n{}",
            cseq, extra_headers
        );
        if !resp_body.is_empty() {
            resp.push_str(&format!("Content-Length: {}\r\n", resp_body.len()));
        }
        resp.push_str("\r\n");
        write_half.write_all(resp.as_bytes()).await?;
        if !resp_body.is_empty() {
            write_half.write_all(&resp_body).await?;
        }
    }

    if let Some(prev) = rtp_stop.take() {
        prev.store(true, Ordering::SeqCst);
    }
    if active_session_id > 0 && owner_gen == Some(ctrl.client_gen.load(Ordering::Relaxed)) {
        ctrl.pcm_queue.stop_session(active_session_id);
        let should_emit = {
            let mut st = ctrl.status.write().unwrap_or_else(|e| e.into_inner());
            if st.session_id == active_session_id && st.streaming {
                st.streaming = false;
                st.session_id = 0;
                st.client_name.clear();
                true
            } else {
                false
            }
        };
        if should_emit {
            ctrl.emit(AirPlayRxCommand::StopStream {
                session_id: active_session_id,
            });
        }
    }

    Ok(())
}

async fn run_timing_loop(
    sock: UdpSocket,
    client_timing_addr: Option<SocketAddr>,
    stop: Arc<AtomicBool>,
) {
    let mut buf = [0u8; 64];

    if let Some(dest) = client_timing_addr {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        let req = build_ntp_timing_request_packet(now);
        let _ = sock.send_to(&req, dest).await;
    }

    let mut req_interval = tokio::time::interval(Duration::from_secs(3));
    req_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    req_interval.tick().await;
    let mut stop_check = tokio::time::interval(Duration::from_millis(250));
    stop_check.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    while !stop.load(Ordering::Relaxed) {
        tokio::select! {
            _ = stop_check.tick() => {}
            _ = req_interval.tick() => {
                if let Some(dest) = client_timing_addr {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default();
                    let req = build_ntp_timing_request_packet(now);
                    let _ = sock.send_to(&req, dest).await;
                }
            }
            recv_res = sock.recv_from(&mut buf) => {
                match recv_res {
                    Ok((len, src)) => {
                        if len >= 32 && (buf[1] & 0x7F) == 0x52 {
                            let mut reply = [0u8; 32];
                            reply[0] = 0x80;
                            reply[1] = 0xD3;
                            reply[2..4].copy_from_slice(&buf[2..4]);
                            reply[8..16].copy_from_slice(&buf[24..32]);
                            let now = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap_or_default();
                            write_ntp_timestamp(&mut reply[16..24], now);
                            write_ntp_timestamp(&mut reply[24..32], now);
                            let _ = sock.send_to(&reply, src).await;
                        }
                    }
                    Err(_) => {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                }
            }
        }
    }
}

/// Build a standard Apple RAOP RTCP resend request packet (`PT=0x55`).
pub fn build_raop_resend_request(first_missed_seq: u16, count: u16) -> [u8; 8] {
    [
        0x80,
        0xD5,
        0x00,
        0x01,
        (first_missed_seq >> 8) as u8,
        first_missed_seq as u8,
        (count >> 8) as u8,
        count as u8,
    ]
}

async fn run_control_loop(
    ctrl: AirPlayReceiverController,
    sock: Arc<UdpSocket>,
    shared_jitter: Arc<(Mutex<SharedJitterState>, Condvar)>,
    stop: Arc<AtomicBool>,
) {
    let mut buf = [0u8; 2048];
    while !stop.load(Ordering::Relaxed) {
        match tokio::time::timeout(Duration::from_millis(250), sock.recv_from(&mut buf)).await {
            Ok(Ok((len, _))) => {
                if len > 16 && (buf[1] & 0x7F) == 0x56 {
                    let cur_epoch = ctrl.flush_epoch.load(Ordering::Acquire);
                    enqueue_raop_rtp_packet(&buf[..len], cur_epoch, &shared_jitter);
                }
            }
            Ok(Err(_)) => {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            Err(_) => {}
        }
    }
}

const JITTER_PREBUFFER_PKTS: usize = 40;
const JITTER_PREBUFFER_MAX_WAIT: Duration = Duration::from_millis(450);
const JITTER_GAP_WAIT: Duration = Duration::from_millis(120);
const JITTER_MAX_AHEAD_PKTS: usize = 24;
const JITTER_MAX_QUEUE_PKTS: usize = 256;

fn bind_udp_socket_with_recv_buf(recv_buf_bytes: usize) -> Result<UdpSocket> {
    let sock = socket2::Socket::new(
        socket2::Domain::IPV4,
        socket2::Type::DGRAM,
        Some(socket2::Protocol::UDP),
    )?;
    let _ = sock.set_recv_buffer_size(recv_buf_bytes);
    sock.set_nonblocking(true)?;
    let addr: SocketAddr = "0.0.0.0:0".parse().unwrap();
    sock.bind(&addr.into())?;
    let std_sock: std::net::UdpSocket = sock.into();
    crate::airplay_mdns::disable_udp_connreset(&std_sock);
    Ok(UdpSocket::from_std(std_sock)?)
}

/// Sequence-ordered RTP jitter buffer with wrap-around safe `u16` ordering.
pub struct RtpJitterBuffer {
    packets: BTreeMap<i64, Vec<u8>>,
    ref_seq: Option<u16>,
    ref_ext: i64,
    next_play_ext: Option<i64>,
    prebuffer_pkts: usize,
    prebuffering: bool,
    prebuffer_started: Option<Instant>,
    gap_wait_since: Option<Instant>,
    resend_requested: BTreeMap<i64, Instant>,
}

impl RtpJitterBuffer {
    pub fn new(prebuffer_pkts: usize) -> Self {
        Self {
            packets: BTreeMap::new(),
            ref_seq: None,
            ref_ext: 0,
            next_play_ext: None,
            prebuffer_pkts: prebuffer_pkts.max(1),
            prebuffering: true,
            prebuffer_started: None,
            gap_wait_since: None,
            resend_requested: BTreeMap::new(),
        }
    }

    fn unwrap_seq(&mut self, seq: u16) -> i64 {
        match self.ref_seq {
            None => {
                self.ref_seq = Some(seq);
                self.ref_ext = seq as i64;
                self.ref_ext
            }
            Some(prev) => {
                let delta = seq.wrapping_sub(prev) as i16 as i64;
                let ext = self.ref_ext + delta;
                if delta > 0 {
                    self.ref_seq = Some(seq);
                    self.ref_ext = ext;
                }
                ext
            }
        }
    }

    pub fn clear_into(&mut self, free_bufs: &mut Vec<Vec<u8>>) {
        while let Some((_, buf)) = self.packets.pop_first() {
            if free_bufs.len() < 64 {
                free_bufs.push(buf);
            }
        }
        self.ref_seq = None;
        self.ref_ext = 0;
        self.next_play_ext = None;
        self.prebuffering = true;
        self.prebuffer_started = None;
        self.gap_wait_since = None;
        self.resend_requested.clear();
    }

    pub fn push_at(
        &mut self,
        seq: u16,
        payload: Vec<u8>,
        now: Instant,
        free_bufs: &mut Vec<Vec<u8>>,
    ) {
        let ext = self.unwrap_seq(seq);
        if let Some(next) = self.next_play_ext {
            if ext < next {
                if free_bufs.len() < 64 {
                    free_bufs.push(payload);
                }
                return;
            }
        }
        self.resend_requested.remove(&ext);
        if self.packets.is_empty() && self.prebuffering && self.prebuffer_started.is_none() {
            self.prebuffer_started = Some(now);
        }
        if let Some(old) = self.packets.insert(ext, payload) {
            if free_bufs.len() < 64 {
                free_bufs.push(old);
            }
        }
        while self.packets.len() > JITTER_MAX_QUEUE_PKTS {
            if let Some((evicted_ext, buf)) = self.packets.pop_first() {
                if self.next_play_ext.map(|n| n <= evicted_ext).unwrap_or(false) {
                    self.next_play_ext = Some(evicted_ext + 1);
                }
                if free_bufs.len() < 64 {
                    free_bufs.push(buf);
                }
            }
        }
    }

    /// Collect missing sequence ranges `(first_seq, count)` that have not been requested in the last 35 ms.
    pub fn collect_missing_for_resend(&mut self, now: Instant) -> Vec<(u16, u16)> {
        if self.prebuffering {
            return Vec::new();
        }
        let Some(expect) = self.next_play_ext else {
            return Vec::new();
        };
        self.resend_requested.retain(|&seq_ext, _| seq_ext >= expect);
        let Some(&first_avail) = self.packets.keys().next() else {
            return Vec::new();
        };
        if first_avail <= expect {
            return Vec::new();
        }

        let scan_end = first_avail.min(expect + 16);
        let mut ranges: Vec<(u16, u16)> = Vec::new();
        let mut run_start: Option<i64> = None;
        let mut run_count: u16 = 0;

        for seq_ext in expect..scan_end {
            let need_req = !self.packets.contains_key(&seq_ext)
                && self
                    .resend_requested
                    .get(&seq_ext)
                    .is_none_or(|t| now.saturating_duration_since(*t) >= Duration::from_millis(35));
            if need_req {
                self.resend_requested.insert(seq_ext, now);
                if run_start.is_none() {
                    run_start = Some(seq_ext);
                    run_count = 1;
                } else {
                    run_count = run_count.saturating_add(1);
                }
            } else if let Some(start) = run_start.take() {
                ranges.push((start.rem_euclid(65_536) as u16, run_count));
                run_count = 0;
            }
        }
        if let Some(start) = run_start.take() {
            ranges.push((start.rem_euclid(65_536) as u16, run_count));
        }
        ranges
    }

    pub fn pop_ready_batch_at(
        &mut self,
        max_batch: usize,
        now: Instant,
        out: &mut Vec<Vec<u8>>,
    ) {
        let mut raw = Vec::with_capacity(max_batch);
        self.pop_ready_batch_with_gaps_at(max_batch, now, &mut raw);
        out.extend(raw.into_iter().flatten());
    }

    pub fn pop_ready_batch_with_gaps_at(
        &mut self,
        max_batch: usize,
        now: Instant,
        out: &mut Vec<Option<Vec<u8>>>,
    ) {
        if self.packets.is_empty() {
            self.gap_wait_since = None;
            return;
        }
        if self.prebuffering {
            let started = *self.prebuffer_started.get_or_insert(now);
            let elapsed = now.saturating_duration_since(started);
            if self.packets.len() < self.prebuffer_pkts && elapsed < JITTER_PREBUFFER_MAX_WAIT {
                return;
            }
            self.prebuffering = false;
            self.next_play_ext = self.packets.keys().next().copied();
        }
        while out.len() < max_batch {
            let Some(expect) = self.next_play_ext else {
                break;
            };
            if let Some(pkt) = self.packets.remove(&expect) {
                self.resend_requested.remove(&expect);
                self.next_play_ext = Some(expect + 1);
                self.gap_wait_since = None;
                out.push(Some(pkt));
                continue;
            }
            let Some(&first_avail) = self.packets.keys().next() else {
                self.gap_wait_since = None;
                break;
            };
            if first_avail < expect {
                self.resend_requested.remove(&first_avail);
                let _ = self.packets.remove(&first_avail);
                continue;
            }
            let gap_started = *self.gap_wait_since.get_or_insert(now);
            if self.packets.len() >= JITTER_MAX_AHEAD_PKTS
                || now.saturating_duration_since(gap_started) >= JITTER_GAP_WAIT
                || (first_avail - expect) > 40
            {
                let skipped = (first_avail - expect).clamp(1, 4) as usize;
                let slots_left = max_batch.saturating_sub(out.len());
                for _ in 0..skipped.min(slots_left) {
                    out.push(None);
                }
                self.resend_requested.retain(|&seq_ext, _| seq_ext >= first_avail);
                self.next_play_ext = Some(first_avail);
                self.gap_wait_since = None;
            } else {
                break;
            }
        }
    }
}

struct SharedJitterState {
    queue: RtpJitterBuffer,
    seen_flush_epoch: u64,
    free_bufs: Vec<Vec<u8>>,
    closed: bool,
}

fn enqueue_raop_rtp_packet(
    pkt_buf: &[u8],
    cur_epoch: u64,
    shared_jitter: &(Mutex<SharedJitterState>, Condvar),
) {
    if pkt_buf.len() <= 12 {
        return;
    }
    let payload_type = pkt_buf[1] & 0x7F;
    if payload_type != 0x60 && payload_type != 0x56 {
        return;
    }
    let (seq, offset) = if payload_type == 0x56 {
        if pkt_buf.len() <= 16 {
            return;
        }
        (u16::from_be_bytes([pkt_buf[6], pkt_buf[7]]), 16usize)
    } else {
        (u16::from_be_bytes([pkt_buf[2], pkt_buf[3]]), 12usize)
    };
    let (lock, cvar) = shared_jitter;
    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
    if cur_epoch != state.seen_flush_epoch {
        let mut recycled = std::mem::take(&mut state.free_bufs);
        state.queue.clear_into(&mut recycled);
        state.free_bufs = recycled;
        state.seen_flush_epoch = cur_epoch;
    }
    let mut buf = state
        .free_bufs
        .pop()
        .unwrap_or_else(|| Vec::with_capacity(1600));
    buf.clear();
    buf.extend_from_slice(&pkt_buf[offset..]);
    let mut recycled = std::mem::take(&mut state.free_bufs);
    state.queue.push_at(seq, buf, Instant::now(), &mut recycled);
    state.free_bufs = recycled;
    cvar.notify_one();
}

#[allow(clippy::too_many_arguments)]
async fn run_rtp_audio_loop(
    ctrl: AirPlayReceiverController,
    sock: UdpSocket,
    ctrl_sock: Arc<UdpSocket>,
    client_ctrl_addr: Option<SocketAddr>,
    shared_jitter: Arc<(Mutex<SharedJitterState>, Condvar)>,
    session: RaopSessionParams,
    stop: Arc<AtomicBool>,
    session_stop: Arc<AtomicBool>,
    my_gen: u64,
    session_id: u64,
) {
    let worker_handle = std::thread::Builder::new()
        .name("roo-airplay-decode".to_string())
        .spawn({
            let ctrl_w = ctrl.clone();
            let sess_w = session.clone();
            let stop_w = Arc::clone(&stop);
            let sstop_w = Arc::clone(&session_stop);
            let jitter_w = Arc::clone(&shared_jitter);
            move || {
                run_rtp_decode_worker(ctrl_w, sess_w, stop_w, sstop_w, my_gen, session_id, jitter_w);
            }
        })
        .ok();

    let mut pkt_buf = vec![0u8; 4096];
    let (lock, cvar) = &*shared_jitter;

    while !stop.load(Ordering::Relaxed)
        && !session_stop.load(Ordering::Relaxed)
        && ctrl.client_gen.load(Ordering::Relaxed) == my_gen
    {
        let recv = tokio::time::timeout(Duration::from_millis(25), sock.recv_from(&mut pkt_buf)).await;
        let cur_epoch = ctrl.flush_epoch.load(Ordering::Acquire);

        match recv {
            Ok(Ok((len, _))) => {
                enqueue_raop_rtp_packet(&pkt_buf[..len], cur_epoch, &shared_jitter);
            }
            Ok(Err(_)) => continue,
            Err(_) => {
                let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                if cur_epoch != state.seen_flush_epoch {
                    let mut recycled = std::mem::take(&mut state.free_bufs);
                    state.queue.clear_into(&mut recycled);
                    state.free_bufs = recycled;
                    state.seen_flush_epoch = cur_epoch;
                    cvar.notify_one();
                } else if !state.queue.packets.is_empty() {
                    cvar.notify_one();
                }
            }
        }

        if let Some(dest) = client_ctrl_addr {
            let missing = {
                let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                state.queue.collect_missing_for_resend(Instant::now())
            };
            for (first_seq, count) in missing {
                let req = build_raop_resend_request(first_seq, count);
                let _ = ctrl_sock.send_to(&req, dest).await;
            }
        }
    }

    {
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        cvar.notify_all();
    }
    if let Some(h) = worker_handle {
        let _ = tokio::task::spawn_blocking(move || {
            let _ = h.join();
        })
        .await;
    }
}

pub fn decrypt_rtp_payload_in_place(payload: &mut [u8], aes_key: Option<[u8; 16]>, aes_iv: Option<[u8; 16]>) {
    if let (Some(key), Some(iv)) = (aes_key, aes_iv) {
        let full_len = payload.len() & !15;
        if full_len > 0 {
            let mut decryptor = Aes128CbcDec::new(&key.into(), &iv.into());
            for chunk in payload[..full_len].chunks_exact_mut(16) {
                decryptor.decrypt_block_mut(chunk.into());
            }
        }
    }
}

fn decrypt_and_decode_packet(
    payload: &mut [u8],
    session: &RaopSessionParams,
    decoder: &mut Option<Box<dyn Decoder>>,
    left_f64: &mut Vec<f64>,
    right_f64: &mut Vec<f64>,
) {
    decrypt_rtp_payload_in_place(payload, session.aes_key, session.aes_iv);

    if let Some(dec) = decoder.as_mut() {
        let packet = Packet::new_from_slice(0, 0, 0, payload);
        if let Ok(decoded) = dec.decode(&packet) {
            extract_stereo_f64(&decoded, left_f64, right_f64);
        }
    } else {
        for frame in payload.chunks_exact(4) {
            left_f64.push(i16::from_be_bytes([frame[0], frame[1]]) as f64 / 32768.0);
            right_f64.push(i16::from_be_bytes([frame[2], frame[3]]) as f64 / 32768.0);
        }
    }
}

fn extract_stereo_f64(buf: &AudioBufferRef<'_>, out_l: &mut Vec<f64>, out_r: &mut Vec<f64>) {
    match buf {
        AudioBufferRef::S16(b) => {
            let ch0 = b.chan(0);
            let ch1 = if b.spec().channels.count() > 1 { b.chan(1) } else { ch0 };
            for i in 0..b.frames() {
                out_l.push(ch0[i] as f64 / 32768.0);
                out_r.push(ch1[i] as f64 / 32768.0);
            }
        }
        AudioBufferRef::S24(b) => {
            let ch0 = b.chan(0);
            let ch1 = if b.spec().channels.count() > 1 { b.chan(1) } else { ch0 };
            for i in 0..b.frames() {
                out_l.push(ch0[i].inner() as f64 / 8_388_608.0);
                out_r.push(ch1[i].inner() as f64 / 8_388_608.0);
            }
        }
        AudioBufferRef::S32(b) => {
            let ch0 = b.chan(0);
            let ch1 = if b.spec().channels.count() > 1 { b.chan(1) } else { ch0 };
            for i in 0..b.frames() {
                out_l.push(ch0[i] as f64 / 2_147_483_648.0);
                out_r.push(ch1[i] as f64 / 2_147_483_648.0);
            }
        }
        AudioBufferRef::F32(b) => {
            let ch0 = b.chan(0);
            let ch1 = if b.spec().channels.count() > 1 { b.chan(1) } else { ch0 };
            for i in 0..b.frames() {
                out_l.push(ch0[i] as f64);
                out_r.push(ch1[i] as f64);
            }
        }
        AudioBufferRef::F64(b) => {
            let ch0 = b.chan(0);
            let ch1 = if b.spec().channels.count() > 1 { b.chan(1) } else { ch0 };
            let n = b.frames();
            out_l.extend_from_slice(&ch0[..n]);
            out_r.extend_from_slice(&ch1[..n]);
        }
        _ => {}
    }
}

fn append_plc_concealment(
    tail_l: &[f64],
    tail_r: &[f64],
    frame_len: usize,
    out_l: &mut Vec<f64>,
    out_r: &mut Vec<f64>,
) {
    let decay_len = tail_l.len().min(tail_r.len()).min(frame_len);
    for i in 0..decay_len {
        let idx = decay_len - 1 - i;
        let w = 0.5 * (1.0 + (std::f64::consts::PI * (i as f64) / (decay_len.max(1) as f64)).cos());
        out_l.push(tail_l[idx] * w);
        out_r.push(tail_r[idx] * w);
    }
    if frame_len > decay_len {
        let zeros = frame_len - decay_len;
        out_l.resize(out_l.len() + zeros, 0.0);
        out_r.resize(out_r.len() + zeros, 0.0);
    }
}

fn apply_hann_fade_in(samples: &mut [f64], max_fade: usize) {
    let n = samples.len().min(max_fade);
    if n == 0 {
        return;
    }
    for (i, s) in samples[..n].iter_mut().enumerate() {
        let w = 0.5 * (1.0 - (std::f64::consts::PI * (i as f64) / (n as f64)).cos());
        *s *= w;
    }
}

fn run_rtp_decode_worker(
    ctrl: AirPlayReceiverController,
    session: RaopSessionParams,
    stop: Arc<AtomicBool>,
    session_stop: Arc<AtomicBool>,
    my_gen: u64,
    session_id: u64,
    shared_jitter: Arc<(Mutex<SharedJitterState>, Condvar)>,
) {
    let mut decoder: Option<Box<dyn Decoder>> = if session.is_alac {
        session.alac_cookie.as_ref().and_then(|cookie| {
            let mut params = CodecParameters::new();
            params
                .for_codec(CODEC_TYPE_ALAC)
                .with_sample_rate(44_100)
                .with_extra_data(cookie.clone().into_boxed_slice());
            symphonia::default::get_codecs()
                .make(&params, &DecoderOptions::default())
                .ok()
        })
    } else {
        None
    };

    let mut batch: Vec<Option<Vec<u8>>> = Vec::with_capacity(4);
    let mut seen_flush_epoch = ctrl.flush_epoch.load(Ordering::Acquire);
    let mut last_tail_l: Vec<f64> = Vec::with_capacity(96);
    let mut last_tail_r: Vec<f64> = Vec::with_capacity(96);
    let mut need_fade_in = false;
    let (lock, cvar) = &*shared_jitter;

    while !stop.load(Ordering::Relaxed)
        && !session_stop.load(Ordering::Relaxed)
        && ctrl.client_gen.load(Ordering::Relaxed) == my_gen
    {
        let cur_flush_epoch = ctrl.flush_epoch.load(Ordering::Acquire);
        batch.clear();
        {
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            if cur_flush_epoch != seen_flush_epoch {
                seen_flush_epoch = cur_flush_epoch;
                last_tail_l.clear();
                last_tail_r.clear();
                need_fade_in = false;
                if state.seen_flush_epoch != cur_flush_epoch {
                    let mut recycled = std::mem::take(&mut state.free_bufs);
                    state.queue.clear_into(&mut recycled);
                    state.free_bufs = recycled;
                    state.seen_flush_epoch = cur_flush_epoch;
                }
            }

            if state.closed {
                break;
            }
            state
                .queue
                .pop_ready_batch_with_gaps_at(4, Instant::now(), &mut batch);
            if batch.is_empty() {
                let wait_ms = if state.queue.gap_wait_since.is_some() {
                    10
                } else {
                    25
                };
                let (next_state, _) = cvar
                    .wait_timeout(state, Duration::from_millis(wait_ms))
                    .unwrap_or_else(|e| e.into_inner());
                state = next_state;
                if state.closed {
                    break;
                }
                state
                    .queue
                    .pop_ready_batch_with_gaps_at(4, Instant::now(), &mut batch);
            }
        }

        if batch.is_empty() {
            continue;
        }

        let mut left_f64 = Vec::with_capacity(batch.len() * 352);
        let mut right_f64 = Vec::with_capacity(batch.len() * 352);
        let mut recycled_pkts = Vec::with_capacity(batch.len());

        for item in batch.drain(..) {
            match item {
                Some(mut pkt) => {
                    let start = left_f64.len();
                    decrypt_and_decode_packet(
                        &mut pkt,
                        &session,
                        &mut decoder,
                        &mut left_f64,
                        &mut right_f64,
                    );
                    if need_fade_in && left_f64.len() > start {
                        apply_hann_fade_in(&mut left_f64[start..], 64);
                        apply_hann_fade_in(&mut right_f64[start..], 64);
                        need_fade_in = false;
                    }
                    if left_f64.len() > start {
                        let tail_start = left_f64.len().saturating_sub(96);
                        last_tail_l.clear();
                        last_tail_r.clear();
                        last_tail_l.extend_from_slice(&left_f64[tail_start..]);
                        last_tail_r.extend_from_slice(&right_f64[tail_start..]);
                    }
                    recycled_pkts.push(pkt);
                }
                None => {
                    append_plc_concealment(
                        &last_tail_l,
                        &last_tail_r,
                        352,
                        &mut left_f64,
                        &mut right_f64,
                    );
                    last_tail_l.clear();
                    last_tail_r.clear();
                    need_fade_in = true;
                }
            }
        }

        {
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            for mut pkt in recycled_pkts {
                pkt.clear();
                if state.free_bufs.len() < 64 {
                    state.free_bufs.push(pkt);
                }
            }
        }

        if !left_f64.is_empty() {
            ctrl.pcm_queue.push(AirPlayPcmChunk {
                session_id,
                flush_epoch: seen_flush_epoch,
                left: left_f64,
                right: right_f64,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aes::cipher::BlockEncryptMut;

    #[test]
    fn alac_fmtp_cookie_parsing() {
        let cookie = build_alac_magic_cookie_from_fmtp("96 352 0 16 40 10 14 2 255 0 0 44100")
            .expect("should parse fmtp");
        assert_eq!(cookie.len(), 24);
        assert_eq!(u32::from_be_bytes([cookie[0], cookie[1], cookie[2], cookie[3]]), 352);
        assert_eq!(cookie[5], 16); // bitDepth
        assert_eq!(cookie[9], 2); // numChannels
        assert_eq!(
            u32::from_be_bytes([cookie[20], cookie[21], cookie[22], cookie[23]]),
            44100
        );
    }

    #[test]
    fn dmap_metadata_parsing() {
        fn chunk(tag: &[u8; 4], val: &[u8]) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(tag);
            out.extend_from_slice(&(val.len() as u32).to_be_bytes());
            out.extend_from_slice(val);
            out
        }
        let mut inner = Vec::new();
        inner.extend(chunk(b"minm", b"Test Song"));
        inner.extend(chunk(b"asar", b"Test Artist"));
        inner.extend(chunk(b"asal", b"Test Album"));
        let outer = chunk(b"mlit", &inner);

        let (t, a, al) = parse_dmap_metadata(&outer);
        assert_eq!(t.as_deref(), Some("Test Song"));
        assert_eq!(a.as_deref(), Some("Test Artist"));
        assert_eq!(al.as_deref(), Some("Test Album"));
    }

    #[test]
    fn airplay_volume_conversion() {
        assert_eq!(airplay_volume_db_to_linear(-144.0), 0.0);
        assert_eq!(airplay_volume_db_to_linear(0.0), 1.0);
        assert!((airplay_volume_db_to_linear(-20.0) - 0.1).abs() < 1e-6);
    }

    #[test]
    fn aes_128_cbc_decrypt_with_trailing_plaintext() {
        let key = [0x11u8; 16];
        let iv = [0x22u8; 16];
        let mut original = Vec::with_capacity(38);
        for i in 0..38u8 {
            original.push(i.wrapping_mul(7).wrapping_add(3));
        }
        let mut pkt = original.clone();
        let full_len = pkt.len() & !15; // 32 bytes encrypted, 6 trailing plaintext
        let mut enc = cbc::Encryptor::<aes::Aes128>::new(&key.into(), &iv.into());
        for block in pkt[..full_len].chunks_exact_mut(16) {
            enc.encrypt_block_mut(block.into());
        }
        assert_ne!(&pkt[..full_len], &original[..full_len]);
        assert_eq!(&pkt[full_len..], &original[full_len..]);

        decrypt_rtp_payload_in_place(&mut pkt, Some(key), Some(iv));
        assert_eq!(pkt, original);
    }

    #[test]
    fn rtp_jitter_buffer_reordering_and_wraparound() {
        let mut jb = RtpJitterBuffer::new(4);
        let mut free = Vec::new();
        let t0 = Instant::now();
        jb.push_at(65535, vec![2], t0, &mut free);
        jb.push_at(1, vec![4], t0, &mut free);
        jb.push_at(65534, vec![1], t0, &mut free);
        jb.push_at(0, vec![3], t0, &mut free);

        let mut out = Vec::new();
        jb.pop_ready_batch_at(8, t0, &mut out);
        assert_eq!(out, vec![vec![1], vec![2], vec![3], vec![4]]);
    }

    #[test]
    fn raop_resend_request_format_and_gap_collection() {
        let req = build_raop_resend_request(0x1234, 3);
        assert_eq!(req, [0x80, 0xD5, 0x00, 0x01, 0x12, 0x34, 0x00, 0x03]);

        let mut jb = RtpJitterBuffer::new(2);
        let mut free = Vec::new();
        let t0 = Instant::now();
        jb.push_at(100, vec![10], t0, &mut free);
        jb.push_at(101, vec![11], t0, &mut free);

        let mut first = Vec::new();
        jb.pop_ready_batch_at(1, t0, &mut first);
        assert_eq!(first, vec![vec![10]]);

        // Missing seq 101 was already popped above; push 104 leaving gap 102..=103.
        let mut second = Vec::new();
        jb.pop_ready_batch_at(1, t0, &mut second);
        assert_eq!(second, vec![vec![11]]);

        jb.push_at(104, vec![14], t0, &mut free);
        let ranges = jb.collect_missing_for_resend(t0);
        assert_eq!(ranges, vec![(102, 2)]);

        // Deduplicated within 35 ms window.
        assert!(jb.collect_missing_for_resend(t0 + Duration::from_millis(10)).is_empty());

        // Retried after >= 35 ms, excluding packets that arrived in the meantime.
        jb.push_at(102, vec![12], t0 + Duration::from_millis(20), &mut free);
        let mut recovered = Vec::new();
        jb.pop_ready_batch_at(4, t0 + Duration::from_millis(25), &mut recovered);
        assert_eq!(recovered, vec![vec![12]]);
        let ranges2 = jb.collect_missing_for_resend(t0 + Duration::from_millis(40));
        assert_eq!(ranges2, vec![(103, 1)]);
    }

    #[test]
    fn jitter_buffer_signals_gap_none_on_permanent_loss() {
        let mut jb = RtpJitterBuffer::new(2);
        let mut free = Vec::new();
        let t0 = Instant::now();
        jb.push_at(10, vec![1], t0, &mut free);
        jb.push_at(12, vec![3], t0, &mut free);

        let mut out = Vec::new();
        jb.pop_ready_batch_with_gaps_at(4, t0, &mut out);
        // Pkt 10 pops immediately; seq 11 pauses in gap-wait.
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].as_deref(), Some(&[1u8][..]));

        out.clear();
        jb.pop_ready_batch_with_gaps_at(4, t0 + JITTER_GAP_WAIT + Duration::from_millis(5), &mut out);
        assert_eq!(out.len(), 2);
        assert!(out[0].is_none());
        assert_eq!(out[1].as_deref(), Some(&[3u8][..]));
    }

    #[test]
    fn transport_header_port_parsing() {
        let header = "RTP/AVP/UDP;unicast;interleaved=0-1;mode=record;control_port=6001;timing_port=6002";
        assert_eq!(parse_transport_ports(header), (Some(6001), Some(6002)));
        assert_eq!(parse_transport_ports("RTP/AVP/UDP;unicast"), (None, None));
    }

    #[test]
    fn ntp_timing_request_packet_format() {
        let pkt = build_ntp_timing_request_packet(Duration::from_secs(1_700_000_000));
        assert_eq!(pkt.len(), 32);
        assert_eq!(&pkt[0..4], &[0x80, 0xD2, 0x00, 0x07]);
        assert!(pkt[24..32].iter().any(|&b| b != 0));
    }

    #[tokio::test]
    async fn rtsp_request_split_across_slow_writes() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");

        let client_task = tokio::spawn(async move {
            let mut stream = TcpStream::connect(addr).await.expect("connect");
            let payload = b"volume: -10.500000\r\n";
            let part1 = format!(
                "SET_PARAMETER rtsp://127.0.0.1/1 RTSP/1.0\r\nCSeq: 7\r\nContent-Type: text/parameters\r\nContent-Length: {}\r\n\r\n",
                payload.len()
            );
            let bytes = part1.as_bytes();
            // Split right inside the request line and pause >350ms to guard against cancellation bugs.
            stream.write_all(&bytes[..8]).await.expect("write part1a");
            stream.flush().await.expect("flush");
            tokio::time::sleep(Duration::from_millis(380)).await;
            stream.write_all(&bytes[8..]).await.expect("write part1b");
            stream.write_all(payload).await.expect("write payload");
            stream.flush().await.expect("flush");
        });

        let (server_stream, _) = listener.accept().await.expect("accept");
        let (_stop_tx, mut stop_rx) = watch::channel(false);
        let mut reader = BufReader::new(server_stream.into_split().0);

        let parsed = read_rtsp_request(&mut reader, &mut stop_rx)
            .await
            .expect("read_rtsp_request ok")
            .expect("should return parsed request");

        assert_eq!(parsed.0, "SET_PARAMETER");
        assert_eq!(parsed.1.get("cseq").map(String::as_str), Some("7"));
        assert_eq!(parsed.2, b"volume: -10.500000\r\n");

        client_task.await.expect("client task");
    }
}
