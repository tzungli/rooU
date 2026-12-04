use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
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

        self.file.seek(SeekFrom::Start(self.pos))?;
        let max_read = (buf.len() as u64).min(avail) as usize;
        let n = self.file.read(&mut buf[..max_read])?;
        self.pos += n as u64;
        Ok(n)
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
    url: &str,
    stop_flag: Arc<AtomicBool>,
) -> Result<(ProgressiveHttpReader, Option<u64>, Option<String>)> {
    let url_str = url.to_string();
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(6))
        .build()?;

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

    let mut writer = OpenOptions::new()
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

    let dl_shared = Arc::clone(&shared);
    let dl_stop = Arc::clone(&stop_flag);
    runtime.spawn(async move {
        loop {
            if dl_stop.load(Ordering::SeqCst) || dl_shared.abort.load(Ordering::SeqCst) {
                let mut g = dl_shared.state.lock().unwrap();
                g.finished = true;
                dl_shared.cvar.notify_all();
                return;
            }

            match resp.chunk().await {
                Ok(Some(bytes)) => {
                    if let Err(e) = writer.write_all(&bytes) {
                        let mut g = dl_shared.state.lock().unwrap();
                        g.error = Some(format!("temp write error: {}", e));
                        g.finished = true;
                        dl_shared.cvar.notify_all();
                        return;
                    }
                    let mut g = dl_shared.state.lock().unwrap();
                    g.downloaded_len += bytes.len() as u64;
                    dl_shared.cvar.notify_all();
                }
                Ok(None) => {
                    let _ = writer.flush();
                    let mut g = dl_shared.state.lock().unwrap();
                    g.finished = true;
                    dl_shared.cvar.notify_all();
                    return;
                }
                Err(e) => {
                    let mut g = dl_shared.state.lock().unwrap();
                    g.error = Some(format!("HTTP stream error: {}", e));
                    g.finished = true;
                    dl_shared.cvar.notify_all();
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
        if guard.downloaded_len >= 65_536 || guard.finished {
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
        let url = format!("http://127.0.0.1:{}/test.wav", port);
        let (reader, known_len, ext) = open_http_audio_stream(&rt, &url, stop).unwrap();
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
