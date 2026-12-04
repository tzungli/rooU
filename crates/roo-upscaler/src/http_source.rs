use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct SharedDownloadState {
    downloaded_len: u64,
    finished: bool,
    error: Option<String>,
}

struct SharedDownload {
    temp_path: PathBuf,
    state: Mutex<SharedDownloadState>,
    cvar: Condvar,
    abort: AtomicBool,
}

impl Drop for SharedDownload {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.temp_path);
    }
}

pub struct ProgressiveHttpReader {
    file: File,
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

        let avail = loop {
            if self.stop_flag.load(Ordering::SeqCst) {
                return Ok(0);
            }
            let guard = self.shared.state.lock().unwrap();
            if self.pos < guard.downloaded_len {
                break guard.downloaded_len - self.pos;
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

        if self.file_pos != self.pos {
            self.file.seek(SeekFrom::Start(self.pos))?;
            self.file_pos = self.pos;
        }

        if buf.len() < self.cache.len() {
            let to_cache = (self.cache.len() as u64).min(avail) as usize;
            let n_read = self.file.read(&mut self.cache[..to_cache])?;
            self.file_pos += n_read as u64;
            self.cache_start = self.pos;
            self.cache_len = n_read;
            let n = n_read.min(buf.len());
            buf[..n].copy_from_slice(&self.cache[..n]);
            self.pos += n as u64;
            Ok(n)
        } else {
            let max_read = (buf.len() as u64).min(avail) as usize;
            let n = self.file.read(&mut buf[..max_read])?;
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

pub fn open_http_audio_stream(
    runtime: &tokio::runtime::Runtime,
    client: &reqwest::Client,
    url: &str,
    stop_flag: Arc<AtomicBool>,
) -> Result<(ProgressiveHttpReader, Option<u64>, Option<String>)> {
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
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());
    let ext_hint = infer_extension(&url_str, content_type.as_deref());

    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp_path = std::env::temp_dir().join(format!(
        "roou_dlna_cache_{}_{}.bin",
        std::process::id(),
        seq
    ));

    let writer_file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&temp_path)
        .with_context(|| format!("create temp stream cache {:?}", temp_path))?;
    let reader_file = File::open(&temp_path)?;

    let shared = Arc::new(SharedDownload {
        temp_path,
        state: Mutex::new(SharedDownloadState {
            downloaded_len: 0,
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
            let mut bw = BufWriter::with_capacity(64 * 1024, writer_file);
            while let Ok(msg) = w_rx.recv() {
                if wr_stop.load(Ordering::SeqCst) || wr_shared.abort.load(Ordering::SeqCst) {
                    let mut g = wr_shared.state.lock().unwrap();
                    g.finished = true;
                    wr_shared.cvar.notify_all();
                    return;
                }
                match msg {
                    WriteMsg::Chunk(bytes) => {
                        let mut written_batch = bytes.len() as u64;
                        if let Err(e) = bw.write_all(&bytes) {
                            let mut g = wr_shared.state.lock().unwrap();
                            g.error = Some(format!("temp write error: {}", e));
                            g.finished = true;
                            wr_shared.cvar.notify_all();
                            return;
                        }
                        let mut saw_end: Option<Option<String>> = None;
                        while let Ok(next_msg) = w_rx.try_recv() {
                            match next_msg {
                                WriteMsg::Chunk(more) => {
                                    written_batch += more.len() as u64;
                                    if let Err(e) = bw.write_all(&more) {
                                        let mut g = wr_shared.state.lock().unwrap();
                                        g.error = Some(format!("temp write error: {}", e));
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
                        let _ = bw.flush();
                        let mut g = wr_shared.state.lock().unwrap();
                        g.downloaded_len += written_batch;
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
                        let _ = bw.flush();
                        let mut g = wr_shared.state.lock().unwrap();
                        g.finished = true;
                        wr_shared.cvar.notify_all();
                        return;
                    }
                    WriteMsg::Err(err) => {
                        let _ = bw.flush();
                        let mut g = wr_shared.state.lock().unwrap();
                        g.error = Some(err);
                        g.finished = true;
                        wr_shared.cvar.notify_all();
                        return;
                    }
                }
            }
            let _ = bw.flush();
            let mut g = wr_shared.state.lock().unwrap();
            g.finished = true;
            wr_shared.cvar.notify_all();
        })
        .context("spawn http cache writer thread")?;

    let dl_shared = Arc::clone(&shared);
    let dl_stop = Arc::clone(&stop_flag);
    runtime.spawn(async move {
        loop {
            if dl_stop.load(Ordering::SeqCst) || dl_shared.abort.load(Ordering::SeqCst) {
                let _ = w_tx.send(WriteMsg::Eof);
                return;
            }

            match resp.chunk().await {
                Ok(Some(bytes)) => {
                    if w_tx.send(WriteMsg::Chunk(bytes)).is_err() {
                        return;
                    }
                }
                Ok(None) => {
                    let _ = w_tx.send(WriteMsg::Eof);
                    return;
                }
                Err(e) => {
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

    Ok((
        ProgressiveHttpReader {
            file: reader_file,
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
    ))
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
        let (reader, known_len, ext) = open_http_audio_stream(&rt, &client, &url, stop).unwrap();
        assert_eq!(ext.as_deref(), Some("wav"));

        let mut decoded_frames = 0usize;
        let sr = roo_decoder::stream_pcm_from_reader(reader, known_len, ext.as_deref(), |rate, l, r| {
            assert_eq!(rate, 44100);
            assert_eq!(l.len(), r.len());
            decoded_frames += l.len();
            true
        })
        .unwrap();
        assert_eq!(sr, 44100);
        assert_eq!(decoded_frames, num_frames);
    }
}
