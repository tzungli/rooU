use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Maximum in-memory stream cache before finite streams spill to disk or live streams slide.
const RAM_CACHE_LIMIT_BYTES: usize = 64 * 1024 * 1024;
const MAX_RANGE_RESUME_RETRIES: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawLpcmSpec {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
}

pub fn parse_raw_lpcm_content_type(content_type: &str) -> Option<RawLpcmSpec> {
    let mut parts = content_type.split(';');
    let mime = parts.next()?.trim().to_ascii_lowercase();
    let bits_per_sample = match mime.as_str() {
        "audio/l16" => 16u16,
        "audio/l24" => 24u16,
        _ => return None,
    };

    let mut sample_rate = 44_100u32;
    let mut channels = 2u16;
    for param in parts {
        let Some((k, v)) = param.split_once('=') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim().trim_matches('"');
        match key.as_str() {
            "rate" => {
                if let Ok(r) = val.parse::<u32>() {
                    if r > 0 {
                        sample_rate = r;
                    }
                }
            }
            "channels" => {
                if let Ok(ch) = val.parse::<u16>() {
                    if ch > 0 {
                        channels = ch;
                    }
                }
            }
            _ => {}
        }
    }

    Some(RawLpcmSpec {
        sample_rate,
        channels,
        bits_per_sample,
    })
}

pub struct HttpAudioStream {
    pub reader: ProgressiveHttpReader,
    pub known_len: Option<u64>,
    pub ext_hint: Option<String>,
    pub raw_lpcm: Option<RawLpcmSpec>,
}

struct SharedDownloadState {
    downloaded_len: u64,
    ram_base_offset: u64,
    ram_buf: VecDeque<u8>,
    spilled_to_disk: bool,
    temp_path: Option<PathBuf>,
    finished: bool,
    error: Option<String>,
}

struct SharedDownload {
    state: Mutex<SharedDownloadState>,
    cvar: Condvar,
    abort: AtomicBool,
}

impl Drop for SharedDownload {
    fn drop(&mut self) {
        if let Ok(mut g) = self.state.lock() {
            if let Some(path) = g.temp_path.take() {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

pub struct ProgressiveHttpReader {
    file: Option<File>,
    pos: u64,
    file_pos: u64,
    cache: Vec<u8>,
    cache_start: u64,
    cache_len: usize,
    known_len: Option<u64>,
    shared: Arc<SharedDownload>,
    stop_flag: Arc<AtomicBool>,
}

impl Drop for ProgressiveHttpReader {
    fn drop(&mut self) {
        self.shared.abort.store(true, Ordering::SeqCst);
        self.shared.cvar.notify_all();
    }
}

impl ProgressiveHttpReader {
    fn copy_from_ram_deque(
        deque: &VecDeque<u8>,
        start_off: usize,
        dst: &mut [u8],
    ) -> usize {
        let avail = deque.len().saturating_sub(start_off);
        let n = avail.min(dst.len());
        if n == 0 {
            return 0;
        }
        let (s1, s2) = deque.as_slices();
        if start_off < s1.len() {
            let take1 = (s1.len() - start_off).min(n);
            dst[..take1].copy_from_slice(&s1[start_off..start_off + take1]);
            let rem = n - take1;
            if rem > 0 {
                dst[take1..n].copy_from_slice(&s2[..rem]);
            }
        } else {
            let off2 = start_off - s1.len();
            dst[..n].copy_from_slice(&s2[off2..off2 + n]);
        }
        n
    }
}

impl Read for ProgressiveHttpReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.stop_flag.load(Ordering::SeqCst) {
            return Ok(0);
        }

        let cache_end = self.cache_start.saturating_add(self.cache_len as u64);
        if self.pos >= self.cache_start && self.pos < cache_end {
            let off = (self.pos - self.cache_start) as usize;
            let avail_cached = self.cache_len - off;
            let n = avail_cached.min(buf.len());
            buf[..n].copy_from_slice(&self.cache[off..off + n]);
            self.pos += n as u64;
            return Ok(n);
        }

        let (avail, spilled_path) = loop {
            if self.stop_flag.load(Ordering::SeqCst) {
                return Ok(0);
            }
            let guard = self.shared.state.lock().unwrap();
            if self.pos < guard.downloaded_len {
                if !guard.spilled_to_disk {
                    if self.pos < guard.ram_base_offset {
                        self.pos = guard.ram_base_offset;
                    }
                    let start_off = (self.pos - guard.ram_base_offset) as usize;
                    let n = Self::copy_from_ram_deque(&guard.ram_buf, start_off, buf);
                    if n > 0 {
                        self.pos += n as u64;
                        return Ok(n);
                    }
                } else {
                    break (
                        guard.downloaded_len - self.pos,
                        guard.temp_path.clone(),
                    );
                }
            }
            if let Some(ref err) = guard.error {
                return Err(io::Error::new(io::ErrorKind::Other, err.clone()));
            }
            if guard.finished {
                return Ok(0);
            }
            let _ = self
                .shared
                .cvar
                .wait_timeout(guard, Duration::from_millis(50))
                .unwrap();
        };

        if self.file.is_none() {
            let path = spilled_path.ok_or_else(|| {
                io::Error::new(io::ErrorKind::Other, "spilled temp path missing")
            })?;
            self.file = Some(File::open(&path)?);
            self.file_pos = 0;
        }
        let file = self.file.as_mut().unwrap();

        if self.file_pos != self.pos {
            file.seek(SeekFrom::Start(self.pos))?;
            self.file_pos = self.pos;
        }

        if buf.len() < self.cache.len() {
            let to_cache = (self.cache.len() as u64).min(avail) as usize;
            let n_read = file.read(&mut self.cache[..to_cache])?;
            self.file_pos += n_read as u64;
            self.cache_start = self.pos;
            self.cache_len = n_read;
            let n = n_read.min(buf.len());
            buf[..n].copy_from_slice(&self.cache[..n]);
            self.pos += n as u64;
            Ok(n)
        } else {
            let max_read = (buf.len() as u64).min(avail) as usize;
            let n = file.read(&mut buf[..max_read])?;
            self.file_pos += n as u64;
            self.pos += n as u64;
            Ok(n)
        }
    }
}

impl Seek for ProgressiveHttpReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let new_pos: i128 = match pos {
            SeekFrom::Start(offset) => offset as i128,
            SeekFrom::Current(delta) => self.pos as i128 + delta as i128,
            SeekFrom::End(delta) => {
                let end_len = if let Some(len) = self.known_len {
                    len
                } else {
                    loop {
                        if self.stop_flag.load(Ordering::SeqCst) {
                            return Err(io::Error::new(
                                io::ErrorKind::Interrupted,
                                "Seek interrupted",
                            ));
                        }
                        let guard = self.shared.state.lock().unwrap();
                        if guard.finished {
                            break guard.downloaded_len;
                        }
                        if let Some(ref err) = guard.error {
                            return Err(io::Error::new(io::ErrorKind::Other, err.clone()));
                        }
                        let _ = self
                            .shared
                            .cvar
                            .wait_timeout(guard, Duration::from_millis(50))
                            .unwrap();
                    }
                };
                end_len as i128 + delta as i128
            }
        };

        if new_pos < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid seek before start",
            ));
        }
        self.pos = new_pos as u64;
        Ok(self.pos)
    }
}

fn infer_extension(url: &str, content_type: Option<&str>) -> Option<String> {
    if let Some(ct) = content_type {
        let low = ct.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
        let ext = match low.as_str() {
            "audio/flac" | "audio/x-flac" => Some("flac"),
            "audio/wav" | "audio/x-wav" | "audio/wave" => Some("wav"),
            "audio/x-dsf" | "audio/dsf" | "audio/dsd" => Some("dsf"),
            "audio/aiff" | "audio/x-aiff" => Some("aiff"),
            "audio/mpeg" | "audio/mp3" => Some("mp3"),
            "audio/mp4" | "audio/aac" | "audio/m4a" | "audio/x-m4a" => Some("m4a"),
            "audio/ogg" | "application/ogg" => Some("ogg"),
            _ => None,
        };
        if let Some(e) = ext {
            return Some(e.to_string());
        }
    }

    let path_part = url.split('?').next().unwrap_or(url);
    let last_seg = path_part.rsplit('/').next().unwrap_or("");
    let (_, ext) = last_seg.rsplit_once('.')?;
    let clean = ext.trim().to_ascii_lowercase();
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

fn push_chunk_ram_or_spill(
    shared: &SharedDownload,
    writer_file: &mut Option<BufWriter<File>>,
    known_len: Option<u64>,
    bytes: &[u8],
) -> io::Result<()> {
    if let Some(bw) = writer_file.as_mut() {
        bw.write_all(bytes)?;
        let mut g = shared.state.lock().unwrap();
        g.downloaded_len += bytes.len() as u64;
        return Ok(());
    }

    let mut spill_data: Option<(VecDeque<u8>, u64)> = None;
    {
        let mut g = shared.state.lock().unwrap();
        if !g.spilled_to_disk {
            if g.ram_buf.len().saturating_add(bytes.len()) <= RAM_CACHE_LIMIT_BYTES {
                g.ram_buf.extend(bytes);
                g.downloaded_len += bytes.len() as u64;
                return Ok(());
            } else if known_len.is_none() {
                let total_after = g.ram_buf.len().saturating_add(bytes.len());
                let excess = total_after.saturating_sub(RAM_CACHE_LIMIT_BYTES);
                let evict = excess.min(g.ram_buf.len());
                if evict > 0 {
                    g.ram_buf.drain(..evict);
                    g.ram_base_offset += evict as u64;
                }
                if bytes.len() > RAM_CACHE_LIMIT_BYTES {
                    let skip = bytes.len() - RAM_CACHE_LIMIT_BYTES;
                    g.ram_base_offset += skip as u64;
                    g.ram_buf.extend(&bytes[skip..]);
                } else {
                    g.ram_buf.extend(bytes);
                }
                g.downloaded_len += bytes.len() as u64;
                return Ok(());
            } else {
                spill_data = Some((std::mem::take(&mut g.ram_buf), g.downloaded_len));
            }
        }
    }

    if let Some((old_ram, prev_downloaded)) = spill_data {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_path = std::env::temp_dir().join(format!(
            "roou_dlna_cache_{}_{}.bin",
            std::process::id(),
            seq
        ));
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&temp_path)?;
        let mut bw = BufWriter::with_capacity(64 * 1024, file);
        let (s1, s2) = old_ram.as_slices();
        bw.write_all(s1)?;
        bw.write_all(s2)?;
        bw.write_all(bytes)?;
        bw.flush()?;
        *writer_file = Some(bw);

        let mut g = shared.state.lock().unwrap();
        g.temp_path = Some(temp_path);
        g.spilled_to_disk = true;
        g.ram_buf.shrink_to(0);
        g.downloaded_len = prev_downloaded + bytes.len() as u64;
    }

    Ok(())
}

pub fn open_http_audio_stream_ex(
    runtime: &tokio::runtime::Runtime,
    client: &reqwest::Client,
    url: &str,
    stop_flag: Arc<AtomicBool>,
) -> Result<HttpAudioStream> {
    let url_str = url.to_string();

    let mut resp = runtime.block_on(async {
        client
            .get(&url_str)
            .header("User-Agent", "rooUpscaler/1.0")
            .send()
            .await
    })?;

    if !resp.status().is_success() {
        bail!("HTTP {} fetching {}", resp.status(), url_str);
    }

    let known_len = resp.content_length();
    let accept_ranges_none = resp
        .headers()
        .get(reqwest::header::ACCEPT_RANGES)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("none"));
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let raw_lpcm = content_type
        .as_deref()
        .and_then(parse_raw_lpcm_content_type);
    let ext_hint = if raw_lpcm.is_some() {
        None
    } else {
        infer_extension(&url_str, content_type.as_deref())
    };

    let shared = Arc::new(SharedDownload {
        state: Mutex::new(SharedDownloadState {
            downloaded_len: 0,
            ram_base_offset: 0,
            ram_buf: VecDeque::with_capacity(512 * 1024),
            spilled_to_disk: false,
            temp_path: None,
            finished: false,
            error: None,
        }),
        cvar: Condvar::new(),
        abort: AtomicBool::new(false),
    });

    enum WriteMsg {
        Chunk(bytes::Bytes),
        Eof,
        Err(String),
    }

    let (w_tx, w_rx) = std::sync::mpsc::sync_channel::<WriteMsg>(64);
    let wr_shared = Arc::clone(&shared);
    let wr_stop = Arc::clone(&stop_flag);
    std::thread::Builder::new()
        .name("roou-dlna-cache-writer".to_string())
        .spawn(move || {
            let mut writer_file: Option<BufWriter<File>> = None;
            while let Ok(msg) = w_rx.recv() {
                if wr_stop.load(Ordering::SeqCst) || wr_shared.abort.load(Ordering::SeqCst) {
                    let mut g = wr_shared.state.lock().unwrap();
                    g.finished = true;
                    wr_shared.cvar.notify_all();
                    return;
                }
                match msg {
                    WriteMsg::Chunk(bytes) => {
                        if let Err(e) =
                            push_chunk_ram_or_spill(&wr_shared, &mut writer_file, known_len, &bytes)
                        {
                            let mut g = wr_shared.state.lock().unwrap();
                            g.error = Some(format!("cache write error: {}", e));
                            g.finished = true;
                            wr_shared.cvar.notify_all();
                            return;
                        }
                        let mut saw_end: Option<Option<String>> = None;
                        while let Ok(next_msg) = w_rx.try_recv() {
                            match next_msg {
                                WriteMsg::Chunk(more) => {
                                    if let Err(e) = push_chunk_ram_or_spill(
                                        &wr_shared,
                                        &mut writer_file,
                                        known_len,
                                        &more,
                                    ) {
                                        let mut g = wr_shared.state.lock().unwrap();
                                        g.error = Some(format!("cache write error: {}", e));
                                        g.finished = true;
                                        wr_shared.cvar.notify_all();
                                        return;
                                    }
                                }
                                WriteMsg::Eof => {
                                    saw_end = Some(None);
                                    break;
                                }
                                WriteMsg::Err(err) => {
                                    saw_end = Some(Some(err));
                                    break;
                                }
                            }
                        }
                        if let Some(bw) = writer_file.as_mut() {
                            let _ = bw.flush();
                        }
                        let mut g = wr_shared.state.lock().unwrap();
                        if let Some(end_err) = saw_end {
                            if let Some(err) = end_err {
                                g.error = Some(err);
                            }
                            g.finished = true;
                            wr_shared.cvar.notify_all();
                            return;
                        }
                        wr_shared.cvar.notify_all();
                    }
                    WriteMsg::Eof => {
                        if let Some(bw) = writer_file.as_mut() {
                            let _ = bw.flush();
                        }
                        let mut g = wr_shared.state.lock().unwrap();
                        g.finished = true;
                        wr_shared.cvar.notify_all();
                        return;
                    }
                    WriteMsg::Err(err) => {
                        if let Some(bw) = writer_file.as_mut() {
                            let _ = bw.flush();
                        }
                        let mut g = wr_shared.state.lock().unwrap();
                        g.error = Some(err);
                        g.finished = true;
                        wr_shared.cvar.notify_all();
                        return;
                    }
                }
            }
            if let Some(bw) = writer_file.as_mut() {
                let _ = bw.flush();
            }
            let mut g = wr_shared.state.lock().unwrap();
            g.finished = true;
            wr_shared.cvar.notify_all();
        })
        .context("spawn http cache writer thread")?;

    let dl_shared = Arc::clone(&shared);
    let dl_stop = Arc::clone(&stop_flag);
    let dl_client = client.clone();
    let dl_url = url_str.clone();
    runtime.spawn(async move {
        let mut downloaded: u64 = 0;
        let mut retry_attempt: usize = 0;
        loop {
            if dl_stop.load(Ordering::SeqCst) || dl_shared.abort.load(Ordering::SeqCst) {
                let _ = w_tx.send(WriteMsg::Eof);
                return;
            }

            match resp.chunk().await {
                Ok(Some(bytes)) => {
                    retry_attempt = 0;
                    let blen = bytes.len() as u64;
                    if w_tx.send(WriteMsg::Chunk(bytes)).is_err() {
                        return;
                    }
                    downloaded = downloaded.saturating_add(blen);
                }
                Ok(None) => {
                    let truncated = known_len.is_some_and(|len| downloaded < len);
                    if truncated && !accept_ranges_none && retry_attempt < MAX_RANGE_RESUME_RETRIES {
                        // Treat unexpected mid-stream TCP EOF before known Content-Length like a transient drop.
                        let backoff_ms = 150u64 << retry_attempt;
                        retry_attempt += 1;
                        tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                        match dl_client
                            .get(&dl_url)
                            .header("User-Agent", "rooUpscaler/1.0")
                            .header("Range", format!("bytes={}-", downloaded))
                            .send()
                            .await
                        {
                            Ok(new_resp) if new_resp.status() == reqwest::StatusCode::PARTIAL_CONTENT => {
                                resp = new_resp;
                                continue;
                            }
                            Ok(new_resp) => {
                                let _ = w_tx.send(WriteMsg::Err(format!(
                                    "HTTP Range resume rejected: HTTP {}",
                                    new_resp.status()
                                )));
                                return;
                            }
                            Err(e) if retry_attempt < MAX_RANGE_RESUME_RETRIES => {
                                tracing::warn!("Range resume attempt {} failed: {}", retry_attempt, e);
                                continue;
                            }
                            Err(e) => {
                                let _ = w_tx.send(WriteMsg::Err(format!("HTTP stream error: {}", e)));
                                return;
                            }
                        }
                    }
                    let _ = w_tx.send(WriteMsg::Eof);
                    return;
                }
                Err(e) => {
                    let can_resume =
                        known_len.is_some_and(|len| downloaded < len) && !accept_ranges_none;
                    if can_resume && retry_attempt < MAX_RANGE_RESUME_RETRIES {
                        let backoff_ms = 150u64 << retry_attempt;
                        retry_attempt += 1;
                        tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                        match dl_client
                            .get(&dl_url)
                            .header("User-Agent", "rooUpscaler/1.0")
                            .header("Range", format!("bytes={}-", downloaded))
                            .send()
                            .await
                        {
                            Ok(new_resp) if new_resp.status() == reqwest::StatusCode::PARTIAL_CONTENT => {
                                resp = new_resp;
                                continue;
                            }
                            Ok(new_resp) => {
                                let _ = w_tx.send(WriteMsg::Err(format!(
                                    "HTTP Range resume rejected: HTTP {}",
                                    new_resp.status()
                                )));
                                return;
                            }
                            Err(_) if retry_attempt < MAX_RANGE_RESUME_RETRIES => {
                                continue;
                            }
                            Err(re) => {
                                let _ = w_tx.send(WriteMsg::Err(format!("HTTP stream error: {}", re)));
                                return;
                            }
                        }
                    }
                    let _ = w_tx.send(WriteMsg::Err(format!("HTTP stream error: {}", e)));
                    return;
                }
            }
        }
    });

    // Wait briefly for initial header bytes so decoder sniffing succeeds without stalling.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if stop_flag.load(Ordering::SeqCst) {
            bail!("HTTP stream canceled");
        }
        let guard = shared.state.lock().unwrap();
        if guard.downloaded_len >= 512 * 1024 || guard.finished {
            if let Some(ref err) = guard.error {
                if guard.downloaded_len == 0 {
                    bail!("{}", err);
                }
            }
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        let _ = shared
            .cvar
            .wait_timeout(guard, Duration::from_millis(50))
            .unwrap();
    }

    Ok(HttpAudioStream {
        reader: ProgressiveHttpReader {
            file: None,
            pos: 0,
            file_pos: 0,
            cache: vec![0u8; 65_536],
            cache_start: 0,
            cache_len: 0,
            known_len,
            shared,
            stop_flag,
        },
        known_len,
        ext_hint,
        raw_lpcm,
    })
}

#[allow(dead_code)]
pub fn open_http_audio_stream(
    runtime: &tokio::runtime::Runtime,
    client: &reqwest::Client,
    url: &str,
    stop_flag: Arc<AtomicBool>,
) -> Result<(ProgressiveHttpReader, Option<u64>, Option<String>)> {
    let stream = open_http_audio_stream_ex(runtime, client, url, stop_flag)?;
    Ok((stream.reader, stream.known_len, stream.ext_hint))
}

enum PrefetchSlotState {
    Empty,
    Pending { gen: u64, uri: String },
    Ready { _gen: u64, uri: String, stream: HttpAudioStream },
}

pub struct HttpPrefetchSlot {
    inner: Arc<(Mutex<PrefetchSlotState>, Condvar)>,
    next_gen: AtomicU64,
}

impl HttpPrefetchSlot {
    pub fn new() -> Self {
        Self {
            inner: Arc::new((Mutex::new(PrefetchSlotState::Empty), Condvar::new())),
            next_gen: AtomicU64::new(1),
        }
    }

    #[allow(dead_code)]
    pub fn clear(&self) {
        let mut g = self.inner.0.lock().unwrap();
        *g = PrefetchSlotState::Empty;
        self.inner.1.notify_all();
    }

    pub fn trigger_if_needed(
        &self,
        uri: &str,
        runtime: &Arc<tokio::runtime::Runtime>,
        client: &reqwest::Client,
        stop_flag: &Arc<AtomicBool>,
    ) {
        if uri.is_empty() || stop_flag.load(Ordering::SeqCst) {
            return;
        }
        let my_gen = {
            let mut g = self.inner.0.lock().unwrap();
            match &*g {
                PrefetchSlotState::Pending { uri: u, .. }
                | PrefetchSlotState::Ready { uri: u, .. }
                    if u == uri =>
                {
                    return;
                }
                _ => {}
            }
            let gen = self.next_gen.fetch_add(1, Ordering::Relaxed);
            *g = PrefetchSlotState::Pending {
                gen,
                uri: uri.to_string(),
            };
            gen
        };

        let inner = Arc::clone(&self.inner);
        let rt = Arc::clone(runtime);
        let cl = client.clone();
        let stop = Arc::clone(stop_flag);
        let uri_own = uri.to_string();
        let _ = std::thread::Builder::new()
            .name("roou-dlna-prefetch".to_string())
            .spawn(move || {
                let res = open_http_audio_stream_ex(&rt, &cl, &uri_own, stop);
                let mut g = inner.0.lock().unwrap();
                let still_wanted = matches!(
                    &*g,
                    PrefetchSlotState::Pending { gen, uri } if *gen == my_gen && uri == &uri_own
                );
                if still_wanted {
                    match res {
                        Ok(stream) => {
                            *g = PrefetchSlotState::Ready {
                                _gen: my_gen,
                                uri: uri_own,
                                stream,
                            };
                        }
                        Err(_) => {
                            *g = PrefetchSlotState::Empty;
                        }
                    }
                }
                inner.1.notify_all();
            });
    }

    pub fn take_if_matches(&self, uri: &str) -> Option<HttpAudioStream> {
        let mut g = self.inner.0.lock().unwrap();
        let deadline = Instant::now() + Duration::from_millis(1200);
        loop {
            match std::mem::replace(&mut *g, PrefetchSlotState::Empty) {
                PrefetchSlotState::Ready { uri: u, stream, .. } if u == uri => {
                    return Some(stream);
                }
                PrefetchSlotState::Pending { gen, uri: u } if u == uri => {
                    *g = PrefetchSlotState::Pending { gen, uri: u };
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return None;
                    }
                    let (next, _) = self.inner.1.wait_timeout(g, rem).unwrap();
                    g = next;
                }
                _ => {
                    return None;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_infer_extension_from_content_type_and_url() {
        assert_eq!(
            infer_extension("http://192.168.1.5/track?id=1", Some("audio/flac; charset=utf-8")),
            Some("flac".to_string())
        );
        assert_eq!(
            infer_extension("http://192.168.1.5/song.dsf?token=abc", None),
            Some("dsf".to_string())
        );
        assert_eq!(
            infer_extension("http://192.168.1.5/audio", Some("audio/x-wav")),
            Some("wav".to_string())
        );
    }

    #[test]
    fn test_parse_raw_lpcm_content_type() {
        let l16 = parse_raw_lpcm_content_type("audio/L16;rate=44100;channels=2").unwrap();
        assert_eq!(
            l16,
            RawLpcmSpec {
                sample_rate: 44_100,
                channels: 2,
                bits_per_sample: 16
            }
        );
        let l24 = parse_raw_lpcm_content_type("audio/L24; rate=\"96000\"; channels=2").unwrap();
        assert_eq!(
            l24,
            RawLpcmSpec {
                sample_rate: 96_000,
                channels: 2,
                bits_per_sample: 24
            }
        );
        assert!(parse_raw_lpcm_content_type("audio/flac").is_none());
    }

    #[test]
    fn test_progressive_http_reader_decodes_wav_over_http() {
        use axum::routing::get;
        use axum::Router;

        let rt = tokio::runtime::Runtime::new().unwrap();
        let num_frames = 8192usize;
        let data_bytes = (num_frames * 4) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&44100u32.to_le_bytes());
        wav.extend_from_slice(&(44100u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_frames {
            let s = ((i as f64 * 0.05).sin() * 12000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
            wav.extend_from_slice(&s.to_le_bytes());
        }

        let payload = Arc::new(wav);
        let payload_srv = Arc::clone(&payload);
        let std_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        std_listener.set_nonblocking(true).unwrap();
        let port = std_listener.local_addr().unwrap().port();

        rt.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(std_listener).unwrap();
            let app = Router::new().route(
                "/test.wav",
                get(move || {
                    let data = Arc::clone(&payload_srv);
                    async move { ([("content-type", "audio/wav")], data.as_ref().clone()) }
                }),
            );
            let _ = axum::serve(listener, app).await;
        });

        let stop = Arc::new(AtomicBool::new(false));
        let client = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{}/test.wav", port);
        let stream = open_http_audio_stream_ex(&rt, &client, &url, stop).unwrap();
        assert_eq!(stream.ext_hint.as_deref(), Some("wav"));
        // Small files (<64 MB) must remain strictly in RAM with zero disk spill.
        assert!(stream.reader.shared.state.lock().unwrap().temp_path.is_none());

        let mut decoded_frames = 0usize;
        let sr = roo_decoder::stream_pcm_from_reader(
            stream.reader,
            stream.known_len,
            stream.ext_hint.as_deref(),
            |rate, l, r| {
                assert_eq!(rate, 44100);
                assert_eq!(l.len(), r.len());
                decoded_frames += l.len();
                true
            },
        )
        .unwrap();
        assert_eq!(sr, 44100);
        assert_eq!(decoded_frames, num_frames);
    }

    #[test]
    fn test_http_range_auto_resume_after_midstream_drop() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let rt = tokio::runtime::Runtime::new().unwrap();
        let mut full_body = Vec::with_capacity(64 * 1024);
        for i in 0..(64 * 1024) {
            full_body.push((i % 251) as u8);
        }
        let payload = Arc::new(full_body);
        let split_at = 16_384usize;

        let std_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        std_listener.set_nonblocking(true).unwrap();
        let port = std_listener.local_addr().unwrap().port();
        let payload_srv = Arc::clone(&payload);

        rt.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(std_listener).unwrap();
            let mut req_idx = 0usize;
            while let Ok((mut sock, _)) = listener.accept().await {
                let data = Arc::clone(&payload_srv);
                let cur_idx = req_idx;
                req_idx += 1;
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let _ = sock.read(&mut buf).await;
                    let req_str = String::from_utf8_lossy(&buf);
                    if cur_idx == 0 {
                        // Advertise full Content-Length but close cleanly early after `split_at` bytes.
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(&data[..split_at]).await;
                        let _ = sock.shutdown().await;
                    } else {
                        let start_off = req_str
                            .lines()
                            .find_map(|l| {
                                let low = l.to_ascii_lowercase();
                                low.strip_prefix("range: bytes=")
                                    .and_then(|r| r.split('-').next())
                                    .and_then(|n| n.trim().parse::<usize>().ok())
                            })
                            .unwrap_or(0);
                        let slice = &data[start_off..];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Type: audio/wav\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            start_off,
                            data.len() - 1,
                            data.len(),
                            slice.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                        let _ = sock.shutdown().await;
                    }
                });
            }
        });

        let stop = Arc::new(AtomicBool::new(false));
        let client = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{}/resume.wav", port);
        let mut stream = open_http_audio_stream_ex(&rt, &client, &url, stop).unwrap();
        let mut recovered = Vec::new();
        stream.reader.read_to_end(&mut recovered).unwrap();
        assert_eq!(recovered.len(), payload.len());
        assert_eq!(&recovered[..], &payload[..]);
    }
}
