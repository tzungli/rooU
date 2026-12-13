use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use serde_json::Value;
use sha1::{Digest, Sha1};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone)]
pub enum SpotifyRxCommand {
    Started {
        pid: u32,
        title: String,
        artist: String,
        album: String,
        cover_url: Option<String>,
        duration_sec: Option<u32>,
    },
    Metadata {
        pid: u32,
        title: String,
        artist: String,
        album: String,
        cover_url: Option<String>,
        duration_sec: Option<u32>,
    },
    Paused,
    Exited {
        reason: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct SoloistParsedEvent {
    pub is_playing: Option<bool>,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub cover_url: Option<String>,
    pub position_sec: Option<f64>,
    pub speed: Option<f64>,
    pub duration_sec: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
struct SpotifyPositionState {
    anchor_sec: f64,
    anchor_at: Instant,
    speed: f64,
    playing: bool,
}

impl SpotifyPositionState {
    fn current_sec(&self) -> f64 {
        if self.playing && self.speed > 0.0 {
            (self.anchor_sec + self.anchor_at.elapsed().as_secs_f64() * self.speed).max(0.0)
        } else {
            self.anchor_sec.max(0.0)
        }
    }
}

pub fn soloist_binary_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "soloist.exe"
    } else {
        "soloist"
    }
}

/// Search common locations for Spotify Soloist executable (`soloist.exe` / `soloist`).
pub fn find_soloist_binary(configured: Option<&str>) -> Option<PathBuf> {
    if let Some(raw) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(raw);
        if p.is_file() {
            return Some(p);
        }
    }

    let bin = soloist_binary_name();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    #[cfg(target_os = "windows")]
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        let candidate = PathBuf::from(local_app_data).join("rooU").join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

pub(crate) fn compute_ws_accept_key(client_key: &str) -> String {
    const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    let mut hasher = Sha1::new();
    hasher.update(client_key.as_bytes());
    hasher.update(WS_GUID.as_bytes());
    let digest = hasher.finalize();
    base64::engine::general_purpose::STANDARD.encode(digest)
}

fn generate_ws_key() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let bytes = nanos.to_le_bytes();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub(crate) fn encode_ws_client_text_frame(payload: &[u8]) -> Vec<u8> {
    let mask_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos()
        .to_le_bytes();
    let mut out = Vec::with_capacity(payload.len() + 14);
    out.push(0x81); // FIN + text frame
    let len = payload.len();
    if len <= 125 {
        out.push(0x80 | (len as u8));
    } else if len <= u16::MAX as usize {
        out.push(0x80 | 126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0x80 | 127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(&mask_seed);
    for (i, &b) in payload.iter().enumerate() {
        out.push(b ^ mask_seed[i % 4]);
    }
    out
}

pub(crate) struct LoopbackWsClient {
    stream: TcpStream,
}

impl LoopbackWsClient {
    pub fn connect(port: u16) -> Result<Self, String> {
        let addr = SocketAddr::from(([127, 0, 0, 1], port));
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(300))
            .map_err(|e| format!("WS connect failed: {}", e))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_millis(90)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(300)));

        let key = generate_ws_key();
        let expected_accept = compute_ws_accept_key(&key);
        let req = format!(
            "GET / HTTP/1.1\r\n\
             Host: 127.0.0.1:{}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: {}\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n",
            port, key
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("WS handshake write failed: {}", e))?;

        let mut hdr_buf = Vec::with_capacity(1024);
        let mut byte = [0u8; 1];
        let deadline = Instant::now() + Duration::from_millis(1200);
        loop {
            match stream.read(&mut byte) {
                Ok(0) => return Err("WS handshake EOF".to_string()),
                Ok(_) => {
                    hdr_buf.push(byte[0]);
                    if hdr_buf.ends_with(b"\r\n\r\n") {
                        break;
                    }
                    if hdr_buf.len() > 8192 {
                        return Err("WS handshake header too large".to_string());
                    }
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    if Instant::now() >= deadline {
                        return Err("WS handshake timeout".to_string());
                    }
                }
                Err(e) => return Err(format!("WS handshake read failed: {}", e)),
            }
        }

        let hdr_str = String::from_utf8_lossy(&hdr_buf);
        let mut lines = hdr_str.lines();
        let status = lines.next().unwrap_or_default();
        if !status.contains("101") {
            return Err(format!("WS unexpected status: {}", status));
        }
        let mut accept_ok = false;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("sec-websocket-accept")
                    && v.trim() == expected_accept
                {
                    accept_ok = true;
                    break;
                }
            }
        }
        if !accept_ok {
            return Err("WS Sec-WebSocket-Accept mismatch".to_string());
        }

        Ok(Self { stream })
    }

    pub fn send_text(&mut self, text: &str) -> Result<(), String> {
        let frame = encode_ws_client_text_frame(text.as_bytes());
        self.stream
            .write_all(&frame)
            .map_err(|e| format!("WS write failed: {}", e))
    }

    fn read_exact_or_timeout(&mut self, buf: &mut [u8], allow_initial_timeout: bool) -> Result<bool, String> {
        let mut read_total = 0usize;
        while read_total < buf.len() {
            match self.stream.read(&mut buf[read_total..]) {
                Ok(0) => return Err("WS EOF".to_string()),
                Ok(n) => read_total += n,
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    if allow_initial_timeout && read_total == 0 {
                        return Ok(false);
                    }
                }
                Err(e) => return Err(format!("WS read failed: {}", e)),
            }
        }
        Ok(true)
    }

    pub fn read_text(&mut self) -> Result<Option<String>, String> {
        loop {
            let mut h2 = [0u8; 2];
            if !self.read_exact_or_timeout(&mut h2, true)? {
                return Ok(None);
            }
            let opcode = h2[0] & 0x0F;
            let masked = (h2[1] & 0x80) != 0;
            let len7 = h2[1] & 0x7F;
            let payload_len: usize = match len7 {
                0..=125 => len7 as usize,
                126 => {
                    let mut b = [0u8; 2];
                    self.read_exact_or_timeout(&mut b, false)?;
                    u16::from_be_bytes(b) as usize
                }
                _ => {
                    let mut b = [0u8; 8];
                    self.read_exact_or_timeout(&mut b, false)?;
                    (u64::from_be_bytes(b) as usize).min(1024 * 1024)
                }
            };
            let mut mask = [0u8; 4];
            if masked {
                self.read_exact_or_timeout(&mut mask, false)?;
            }
            let mut payload = vec![0u8; payload_len];
            if payload_len > 0 {
                self.read_exact_or_timeout(&mut payload, false)?;
            }
            if masked {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= mask[i % 4];
                }
            }

            match opcode {
                0x01 => {
                    return Ok(Some(String::from_utf8_lossy(&payload).into_owned()));
                }
                0x08 => return Err("WS closed by peer".to_string()),
                0x09 => {
                    // Reply Pong to Ping
                    let mut pong = Vec::with_capacity(payload.len() + 6);
                    pong.push(0x8A);
                    if payload.len() <= 125 {
                        pong.push(0x80 | (payload.len() as u8));
                    } else {
                        pong.push(0x80 | 126);
                        pong.extend_from_slice(&(payload.len() as u16).to_be_bytes());
                    }
                    pong.extend_from_slice(&[0u8; 4]);
                    pong.extend_from_slice(&payload);
                    let _ = self.stream.write_all(&pong);
                }
                _ => continue,
            }
        }
    }
}

fn extract_artists(item: &Value) -> String {
    let candidates = item
        .get("decorations")
        .and_then(|d| d.get("creators"))
        .or_else(|| item.get("decorations").and_then(|d| d.get("artists")))
        .or_else(|| item.get("artists"));
    let Some(arr) = candidates.and_then(|v| v.as_array()) else {
        return String::new();
    };
    let names: Vec<String> = arr
        .iter()
        .filter_map(|a| {
            a.as_str()
                .map(|s| s.to_string())
                .or_else(|| {
                    a.get("entity")
                        .and_then(|e| e.get("decorations"))
                        .and_then(|d| d.get("identity"))
                        .and_then(|id| id.get("name"))
                        .and_then(|n| n.as_str())
                        .map(|s| s.to_string())
                })
                .or_else(|| {
                    a.get("decorations")
                        .and_then(|d| d.get("identity"))
                        .and_then(|id| id.get("name"))
                        .and_then(|n| n.as_str())
                        .map(|s| s.to_string())
                })
                .or_else(|| a.get("name").and_then(|n| n.as_str()).map(|s| s.to_string()))
        })
        .filter(|s| !s.trim().is_empty())
        .collect();
    names.join(", ")
}

fn extract_cover_url(item: &Value) -> Option<String> {
    if let Some(arr) = item
        .get("decorations")
        .and_then(|d| d.get("visual_identity"))
        .and_then(|vi| vi.get("cover"))
        .and_then(|c| c.as_array())
    {
        for preferred in ["xlarge", "large", "default"] {
            if let Some(url) = arr
                .iter()
                .find(|entry| {
                    entry
                        .get("size")
                        .and_then(|s| s.as_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case(preferred))
                })
                .and_then(|entry| entry.get("url"))
                .and_then(|u| u.as_str())
                .filter(|u| !u.trim().is_empty())
            {
                return Some(url.to_string());
            }
        }
        if let Some(url) = arr
            .last()
            .and_then(|entry| entry.get("url"))
            .and_then(|u| u.as_str())
            .filter(|u| !u.trim().is_empty())
        {
            return Some(url.to_string());
        }
    }

    item.get("album")
        .and_then(|al| al.get("images"))
        .and_then(|imgs| imgs.as_array())
        .and_then(|arr| arr.first())
        .and_then(|first| first.get("url"))
        .and_then(|u| u.as_str())
        .filter(|u| !u.trim().is_empty())
        .map(|s| s.to_string())
}

/// Parse Soloist WebSocket JSON message (`playback_state` / `playback_changed` / `track_changed` / `device_changed` / `position_sync`).
pub fn parse_soloist_event(raw_json: &str) -> Option<SoloistParsedEvent> {
    let val: Value = serde_json::from_str(raw_json).ok()?;
    let ev_type = val.get("type").and_then(|t| t.as_str()).unwrap_or_default();
    let relevant_type = matches!(
        ev_type,
        "playback_state" | "playback_changed" | "track_changed" | "device_changed" | "position_sync"
    );
    if !relevant_type
        && val.get("status").is_none()
        && val.get("is_playing").is_none()
        && val.get("item").is_none()
        && val.get("position").is_none()
    {
        return None;
    }

    let is_playing = if let Some(status_str) = val.get("status").and_then(|s| s.as_str()) {
        Some(status_str.eq_ignore_ascii_case("playing"))
    } else if let Some(b) = val.get("is_playing").and_then(|b| b.as_bool()) {
        Some(b)
    } else if let Some(b) = val.get("is_paused").and_then(|b| b.as_bool()) {
        Some(!b)
    } else {
        None
    };

    let pos_obj = val.get("position");
    let position_sec = pos_obj
        .and_then(|p| p.get("position_ms"))
        .or_else(|| val.get("position_ms"))
        .and_then(|v| v.as_f64())
        .map(|ms| (ms / 1000.0).max(0.0));
    let speed = pos_obj
        .and_then(|p| p.get("speed"))
        .or_else(|| val.get("speed"))
        .and_then(|v| v.as_f64())
        .filter(|s| s.is_finite() && *s >= 0.0);

    let item = val.get("item");
    let title = item
        .and_then(|it| {
            it.get("decorations")
                .and_then(|d| d.get("identity"))
                .and_then(|id| id.get("name"))
                .and_then(|n| n.as_str())
                .or_else(|| it.get("name").and_then(|n| n.as_str()))
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_default()
        .to_string();

    let artist = item.map(extract_artists).unwrap_or_default();
    let album = item
        .and_then(|it| {
            it.get("decorations")
                .and_then(|d| d.get("parent"))
                .and_then(|p| p.get("entity"))
                .and_then(|e| e.get("decorations"))
                .and_then(|d| d.get("identity"))
                .and_then(|id| id.get("name"))
                .and_then(|n| n.as_str())
                .or_else(|| {
                    it.get("album")
                        .and_then(|a| a.get("name"))
                        .and_then(|n| n.as_str())
                })
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_default()
        .to_string();

    let cover_url = item.and_then(extract_cover_url);
    let duration_sec = item
        .and_then(|it| {
            it.get("decorations")
                .and_then(|d| d.get("playback"))
                .and_then(|p| p.get("duration_ms"))
                .or_else(|| it.get("duration_ms"))
                .and_then(|v| v.as_f64())
        })
        .filter(|ms| ms.is_finite() && *ms > 0.0)
        .map(|ms| (ms / 1000.0).round() as u32);

    Some(SoloistParsedEvent {
        is_playing,
        title,
        artist,
        album,
        cover_url,
        position_sec,
        speed,
        duration_sec,
    })
}

struct SpotifyRuntime {
    pid: u32,
    stop_flag: Arc<AtomicBool>,
    cmd_tx: std_mpsc::Sender<String>,
    position: Arc<Mutex<Option<SpotifyPositionState>>>,
    child: Arc<Mutex<Option<Child>>>,
    worker: Option<JoinHandle<()>>,
}

pub struct SpotifyReceiverController {
    runtime: Mutex<Option<SpotifyRuntime>>,
}

impl Default for SpotifyReceiverController {
    fn default() -> Self {
        Self::new()
    }
}

impl SpotifyReceiverController {
    pub fn new() -> Self {
        Self {
            runtime: Mutex::new(None),
        }
    }

    pub fn active_pid(&self) -> Option<u32> {
        self.runtime.lock().unwrap().as_ref().map(|rt| rt.pid)
    }

    pub fn current_position_sec(&self) -> Option<f64> {
        let guard = self.runtime.lock().unwrap();
        let rt = guard.as_ref()?;
        let pos = rt.position.lock().unwrap();
        pos.map(|p| p.current_sec())
    }

    pub fn send_command(&self, command: &str) {
        let guard = self.runtime.lock().unwrap();
        if let Some(rt) = guard.as_ref() {
            let mapped = match command {
                "next" => "skip_next",
                "prev" => "skip_prev",
                other => other,
            };
            let payload = serde_json::json!({
                "type": "command",
                "command": mapped,
            })
            .to_string();
            let _ = rt.cmd_tx.send(payload);
        }
    }

    pub fn start(
        &self,
        bin_path: &Path,
        device_name: &str,
        api_key: &str,
        rx_tx: std_mpsc::Sender<SpotifyRxCommand>,
    ) -> Result<u32, String> {
        self.stop();

        if !bin_path.is_file() {
            return Err(format!("找不到 Soloist 執行檔: {}", bin_path.display()));
        }

        let ws_port = {
            let listener = TcpListener::bind("127.0.0.1:0")
                .map_err(|e| format!("配置本機 WebSocket 連接埠失敗: {}", e))?;
            listener
                .local_addr()
                .map_err(|e| format!("讀取本機連接埠失敗: {}", e))?
                .port()
        };

        let clean_name = if device_name.trim().is_empty() {
            "rooUpscaler"
        } else {
            device_name.trim()
        };
        let ws_arg = format!("127.0.0.1:{}", ws_port);

        let mut cmd = Command::new(bin_path);
        cmd.arg("--device-name")
            .arg(clean_name)
            .arg("--initial-volume")
            .arg("100")
            .arg("--ws")
            .arg(&ws_arg)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        if !api_key.trim().is_empty() {
            cmd.arg("--api-key").arg(api_key.trim());
        }
        #[cfg(target_os = "windows")]
        {
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("啟動 Soloist 失敗: {}", e))?;
        let pid = child.id();

        let stderr_tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::with_capacity(8)));
        if let Some(stderr) = child.stderr.take() {
            let tail_ref = Arc::clone(&stderr_tail);
            thread::Builder::new()
                .name("roo-soloist-stderr".to_string())
                .spawn(move || {
                    let reader = BufReader::new(stderr);
                    for line in reader.lines().map_while(Result::ok) {
                        let trimmed = line.trim().to_string();
                        if !trimmed.is_empty() {
                            let mut q = tail_ref.lock().unwrap();
                            if q.len() >= 8 {
                                q.pop_front();
                            }
                            q.push_back(trimmed);
                        }
                    }
                })
                .ok();
        }

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_worker = Arc::clone(&stop_flag);
        let child_arc = Arc::new(Mutex::new(Some(child)));
        let child_worker = Arc::clone(&child_arc);
        let position_arc: Arc<Mutex<Option<SpotifyPositionState>>> = Arc::new(Mutex::new(None));
        let position_worker = Arc::clone(&position_arc);
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<String>();

        let worker = thread::Builder::new()
            .name("roo-soloist-ws".to_string())
            .spawn(move || {
                let mut ws: Option<LoopbackWsClient> = None;
                let mut playback_started = false;
                let mut cur_playing = false;
                let mut last_title = String::new();
                let mut last_artist = String::new();
                let mut last_album = String::new();
                let mut last_cover: Option<String> = None;
                let mut last_duration_sec: Option<u32> = None;

                while !stop_worker.load(Ordering::Relaxed) {
                    // Check if child exited prematurely
                    {
                        let mut cg = child_worker.lock().unwrap();
                        if let Some(ch) = cg.as_mut() {
                            if let Ok(Some(status)) = ch.try_wait() {
                                let diag = stderr_tail
                                    .lock()
                                    .unwrap()
                                    .back()
                                    .cloned()
                                    .unwrap_or_default();
                                let msg = if diag.is_empty() {
                                    format!("Soloist 已結束 ({})", status)
                                } else {
                                    format!("Soloist 已結束: {}", diag)
                                };
                                let _ = rx_tx.send(SpotifyRxCommand::Exited {
                                    reason: if stop_worker.load(Ordering::Relaxed) {
                                        None
                                    } else {
                                        Some(msg)
                                    },
                                });
                                break;
                            }
                        }
                    }

                    if ws.is_none() {
                        match LoopbackWsClient::connect(ws_port) {
                            Ok(client) => ws = Some(client),
                            Err(_) => {
                                // Stay strictly passive until Spotify Connect connects and starts playback
                                thread::sleep(Duration::from_millis(120));
                                continue;
                            }
                        }
                    }

                    if let Some(client) = ws.as_mut() {
                        while let Ok(out_cmd) = cmd_rx.try_recv() {
                            if client.send_text(&out_cmd).is_err() {
                                ws = None;
                                break;
                            }
                        }
                    }

                    if let Some(client) = ws.as_mut() {
                        match client.read_text() {
                            Ok(Some(raw)) => {
                                if let Some(ev) = parse_soloist_event(&raw) {
                                    if let Some(p) = ev.is_playing {
                                        cur_playing = p;
                                    }
                                    // Update synchronized Soloist position clock
                                    {
                                        let mut pg = position_worker.lock().unwrap();
                                        let now = Instant::now();
                                        if let Some(pos_sec) = ev.position_sec {
                                            let spd = ev
                                                .speed
                                                .or_else(|| pg.map(|s| s.speed))
                                                .unwrap_or(1.0);
                                            *pg = Some(SpotifyPositionState {
                                                anchor_sec: pos_sec,
                                                anchor_at: now,
                                                speed: if spd > 0.0 { spd } else { 1.0 },
                                                playing: cur_playing,
                                            });
                                        } else if let Some(prev) = pg.as_mut() {
                                            prev.anchor_sec = prev.current_sec();
                                            prev.anchor_at = now;
                                            if let Some(spd) = ev.speed {
                                                if spd > 0.0 {
                                                    prev.speed = spd;
                                                }
                                            }
                                            prev.playing = cur_playing;
                                        }
                                    }

                                    let title = if ev.title.is_empty() {
                                        if last_title.is_empty() {
                                            "Spotify Connect".to_string()
                                        } else {
                                            last_title.clone()
                                        }
                                    } else {
                                        ev.title.clone()
                                    };
                                    let artist = if ev.artist.is_empty() && ev.title.is_empty() {
                                        last_artist.clone()
                                    } else {
                                        ev.artist.clone()
                                    };
                                    let album = if ev.album.is_empty() && ev.title.is_empty() {
                                        last_album.clone()
                                    } else {
                                        ev.album.clone()
                                    };
                                    let cover_url = ev.cover_url.or_else(|| {
                                        if ev.title.is_empty() {
                                            last_cover.clone()
                                        } else {
                                            None
                                        }
                                    });
                                    let duration_sec = ev.duration_sec.or_else(|| {
                                        if ev.title.is_empty() {
                                            last_duration_sec
                                        } else {
                                            None
                                        }
                                    });
                                    if cur_playing {
                                        if !playback_started {
                                            playback_started = true;
                                            last_title = title.clone();
                                            last_artist = artist.clone();
                                            last_album = album.clone();
                                            last_cover = cover_url.clone();
                                            last_duration_sec = duration_sec;
                                            let _ = rx_tx.send(SpotifyRxCommand::Started {
                                                pid,
                                                title,
                                                artist,
                                                album,
                                                cover_url,
                                                duration_sec,
                                            });
                                        } else if !ev.title.is_empty()
                                            && (title != last_title
                                                || artist != last_artist
                                                || album != last_album
                                                || cover_url != last_cover
                                                || duration_sec != last_duration_sec)
                                        {
                                            last_title = title.clone();
                                            last_artist = artist.clone();
                                            last_album = album.clone();
                                            last_cover = cover_url.clone();
                                            last_duration_sec = duration_sec;
                                            let _ = rx_tx.send(SpotifyRxCommand::Metadata {
                                                pid,
                                                title,
                                                artist,
                                                album,
                                                cover_url,
                                                duration_sec,
                                            });
                                        }
                                    } else if playback_started && ev.is_playing == Some(false) {
                                        let _ = rx_tx.send(SpotifyRxCommand::Paused);
                                    }
                                }
                            }
                            Ok(None) => {}
                            Err(_) => {
                                ws = None;
                                thread::sleep(Duration::from_millis(150));
                            }
                        }
                    }
                }
            })
            .map_err(|e| format!("建立 Soloist 監控執行緒失敗: {}", e))?;

        *self.runtime.lock().unwrap() = Some(SpotifyRuntime {
            pid,
            stop_flag,
            cmd_tx,
            position: position_arc,
            child: child_arc,
            worker: Some(worker),
        });
        Ok(pid)
    }

    pub fn stop(&self) {
        let rt_opt = self.runtime.lock().unwrap().take();
        if let Some(mut rt) = rt_opt {
            rt.stop_flag.store(true, Ordering::SeqCst);
            if let Some(mut ch) = rt.child.lock().unwrap().take() {
                let _ = ch.kill();
                let _ = ch.wait();
            }
            if let Some(handle) = rt.worker.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for SpotifyReceiverController {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_soloist_playback_state_and_cover() {
        let live_json = r#"{
            "type": "playback_state",
            "status": "playing",
            "is_active": true,
            "item": {
                "uri": "spotify:track:7ayVmZVEzhdXHQiSXx7Qj1",
                "entity_type": "track",
                "decorations": {
                    "identity": { "name": "小日記" },
                    "visual_identity": {
                        "cover": [
                            { "url": "https://i.scdn.co/image/small", "size": "small" },
                            { "url": "https://i.scdn.co/image/large", "size": "large" },
                            { "url": "https://i.scdn.co/image/xlarge", "size": "xlarge" }
                        ]
                    },
                    "parent": {
                        "entity": {
                            "decorations": { "identity": { "name": "小日記" } }
                        }
                    },
                    "creators": [
                        {
                            "entity": {
                                "decorations": { "identity": { "name": "盧可沛" } }
                            }
                        }
                    ]
                }
            },
            "position": { "position_ms": 110610, "timestamp_ms": 1797125940796, "speed": 1 }
        }"#;
        let ev = parse_soloist_event(live_json).expect("parse live playback_state");
        assert_eq!(ev.is_playing, Some(true));
        assert_eq!(ev.title, "小日記");
        assert_eq!(ev.artist, "盧可沛");
        assert_eq!(ev.album, "小日記");
        assert_eq!(ev.cover_url.as_deref(), Some("https://i.scdn.co/image/xlarge"));
        assert!((ev.position_sec.unwrap() - 110.61).abs() < 0.01);
        assert_eq!(ev.speed, Some(1.0));

        let pos_sync_json = r#"{"type":"position_sync","position":{"position_ms":42500,"speed":1}}"#;
        let ev_pos = parse_soloist_event(pos_sync_json).expect("parse position_sync");
        assert_eq!(ev_pos.is_playing, None);
        assert!((ev_pos.position_sec.unwrap() - 42.5).abs() < 0.01);

        let fallback_json = r#"{
            "type": "track_changed",
            "status": "paused",
            "item": {
                "name": "So What",
                "artists": [{ "name": "Miles Davis" }],
                "album": { "name": "Kind of Blue", "images": [{ "url": "https://i.scdn.co/image/xyz" }] }
            }
        }"#;
        let ev2 = parse_soloist_event(fallback_json).expect("parse fallback schema");
        assert_eq!(ev2.is_playing, Some(false));
        assert_eq!(ev2.title, "So What");
        assert_eq!(ev2.artist, "Miles Davis");
        assert_eq!(ev2.album, "Kind of Blue");
        assert_eq!(ev2.cover_url.as_deref(), Some("https://i.scdn.co/image/xyz"));
    }

    #[test]
    fn test_rfc6455_accept_key_and_frame_roundtrip() {
        // RFC 6455 Section 1.3 known test vector
        assert_eq!(
            compute_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server_handle = thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 1024];
            let n = conn.read(&mut req_buf).unwrap();
            let req = String::from_utf8_lossy(&req_buf[..n]);
            let key_line = req
                .lines()
                .find(|l| l.to_ascii_lowercase().starts_with("sec-websocket-key:"))
                .unwrap();
            let key = key_line.split_once(':').unwrap().1.trim();
            let accept = compute_ws_accept_key(key);
            let resp = format!(
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n",
                accept
            );
            conn.write_all(resp.as_bytes()).unwrap();

            let msg = br#"{"type":"playback_state","is_playing":true}"#;
            let mut frame = vec![0x81u8, msg.len() as u8];
            frame.extend_from_slice(msg);
            conn.write_all(&frame).unwrap();
            let mut drain = [0u8; 128];
            let _ = conn.read(&mut drain);
            std::thread::sleep(Duration::from_millis(20));
        });

        let mut client = LoopbackWsClient::connect(port).expect("ws connect");
        client
            .send_text(r#"{"type":"command","command":"play"}"#)
            .expect("send text");
        let got = client.read_text().expect("read ok").expect("text frame");
        assert_eq!(got, r#"{"type":"playback_state","is_playing":true}"#);
        let _ = server_handle.join();
    }
}
