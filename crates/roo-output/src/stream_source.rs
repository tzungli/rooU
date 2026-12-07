use std::collections::VecDeque;
#[cfg(target_os = "windows")]
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
#[cfg(target_os = "windows")]
use std::time::{Duration, Instant};

use crate::rt_utils::SpscByteRing;
#[cfg(target_os = "windows")]
use roo_dsp::live_bridge::{try_open_local_url, LiveByteReader};

pub struct StreamFifo {
    pub buf: VecDeque<u8>,
    pub eof: bool,
    pub pending_seek: Option<u64>,
    pub stop: bool,
}

#[cfg(target_os = "windows")]
pub(crate) struct SpscStreamChannel {
    pub(crate) ring: SpscByteRing,
    pub(crate) eof: AtomicBool,
    pub(crate) stop: AtomicBool,
    pub(crate) seek_req: AtomicU64,
    pub(crate) seek_ack: AtomicBool,
}

#[cfg(target_os = "windows")]
impl SpscStreamChannel {
    pub(crate) fn new(min_cap: usize) -> Self {
        Self {
            ring: SpscByteRing::new(min_cap),
            eof: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            seek_req: AtomicU64::new(0),
            seek_ack: AtomicBool::new(false),
        }
    }
}

pub fn is_riff_wav_header(buf: &[u8]) -> bool {
    buf.len() >= 44 && &buf[0..4] == b"RIFF" && &buf[8..12] == b"WAVE"
}

pub fn drain_fifo_aligned(fifo: &mut VecDeque<u8>, bytes_per_frame: usize, dst: &mut [u8]) -> usize {
    let available = fifo.len().min(dst.len());
    let aligned = (available / bytes_per_frame) * bytes_per_frame;
    if aligned == 0 {
        return 0;
    }
    let (s1, s2) = fifo.as_slices();
    let first = aligned.min(s1.len());
    dst[..first].copy_from_slice(&s1[..first]);
    if aligned > first {
        let second = aligned - first;
        dst[first..aligned].copy_from_slice(&s2[..second]);
    }
    fifo.drain(..aligned);
    aligned
}

#[cfg(target_os = "windows")]
pub enum ByteFeedSource {
    Direct(Box<dyn LiveByteReader>),
    Http(reqwest::blocking::Response),
}

#[cfg(target_os = "windows")]
impl ByteFeedSource {
    pub fn open(url: &str, initial_start: u64) -> Result<Self, String> {
        if let Some(direct_reader) = try_open_local_url(url) {
            tracing::debug!("WASAPI direct bridge opened for {}", url);
            return Ok(Self::Direct(direct_reader));
        }

        let http_client = reqwest::blocking::Client::new();
        let initial_resp = http_client
            .get(url)
            .header("Range", format!("bytes={}-", initial_start))
            .send()
            .map_err(|e| format!("Failed to connect to audio stream: {}", e))?;
        Ok(Self::Http(initial_resp))
    }

    pub fn read_at(&mut self, offset: u64, dst: &mut [u8], stop: &AtomicBool) -> std::io::Result<usize> {
        match self {
            Self::Direct(reader) => reader.read_at(offset, dst, stop),
            Self::Http(resp) => resp.read(dst),
        }
    }

    pub fn report_consumer_buffer_ms(&self, ms: u32) {
        if let Self::Direct(reader) = self {
            reader.report_consumer_buffer_ms(ms);
        }
    }
}

#[cfg(target_os = "windows")]
fn read_header_exact_source(
    source: &mut ByteFeedSource,
    start_offset: u64,
    dst: &mut [u8],
    shared: &(Mutex<StreamFifo>, Condvar),
    reader_stop: &AtomicBool,
) -> std::io::Result<usize> {
    let (lock, _) = shared;
    let mut read_total = 0usize;
    while read_total < dst.len() {
        {
            let fifo = lock.lock().unwrap();
            if fifo.stop || fifo.pending_seek.is_some() {
                reader_stop.store(true, Ordering::Relaxed);
                return Err(std::io::Error::new(
                    std::io::ErrorKind::Interrupted,
                    "header interrupted",
                ));
            }
        }
        match source.read_at(start_offset + read_total as u64, &mut dst[read_total..], reader_stop) {
            Ok(0) => break,
            Ok(n) => read_total += n,
            Err(ref e)
                if e.kind() == std::io::ErrorKind::Interrupted
                    || e.kind() == std::io::ErrorKind::WouldBlock =>
            {
                source.report_consumer_buffer_ms(0);
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(read_total)
}

#[cfg(target_os = "windows")]
fn calc_fifo_buffer_ms(fifo_bytes: usize, rate: u32, bytes_per_frame: usize) -> u32 {
    let bps = (rate as u64).saturating_mul(bytes_per_frame as u64).max(1);
    ((fifo_bytes as u64).saturating_mul(1000) / bps) as u32
}

#[cfg(target_os = "windows")]
pub fn run_stream_reader_thread(
    url: String,
    initial_start_byte: u64,
    initial_source: ByteFeedSource,
    rate: u32,
    bytes_per_frame: usize,
    max_buf_bytes: usize,
    shared: Arc<(Mutex<StreamFifo>, Condvar)>,
) {
    let (lock, cvar) = &*shared;
    let http_client = reqwest::blocking::Client::new();
    let mut source = initial_source;
    let mut current_offset = initial_start_byte;
    let mut need_header_check = current_offset == 0;
    let mut chunk = vec![0u8; 65_536];
    let reader_stop = AtomicBool::new(false);
    let mut last_report_at = Instant::now();

    loop {
        let mut fifo_len_snapshot;
        {
            let mut fifo = lock.lock().unwrap();
            if fifo.stop {
                reader_stop.store(true, Ordering::Relaxed);
                cvar.notify_all();
                return;
            }
            if let Some(seek_pos) = fifo.pending_seek.take() {
                fifo.buf.clear();
                fifo.eof = false;
                fifo_len_snapshot = 0;
                drop(fifo);
                match &mut source {
                    ByteFeedSource::Direct(_) => {
                        current_offset = seek_pos;
                        need_header_check = current_offset == 0;
                    }
                    ByteFeedSource::Http(_) => {
                        match http_client
                            .get(&url)
                            .header("Range", format!("bytes={}-", seek_pos))
                            .send()
                        {
                            Ok(new_resp) => {
                                source = ByteFeedSource::Http(new_resp);
                                current_offset = seek_pos;
                                need_header_check = current_offset == 0;
                            }
                            Err(e) => {
                                tracing::warn!("WASAPI seek HTTP failed: {}", e);
                                let mut fifo = lock.lock().unwrap();
                                fifo.eof = true;
                                cvar.notify_all();
                                return;
                            }
                        }
                    }
                }
                if last_report_at.elapsed() >= Duration::from_millis(80) {
                    source.report_consumer_buffer_ms(calc_fifo_buffer_ms(
                        fifo_len_snapshot,
                        rate,
                        bytes_per_frame,
                    ));
                    last_report_at = Instant::now();
                }
                continue;
            }
            while fifo.buf.len() >= max_buf_bytes && !fifo.stop && fifo.pending_seek.is_none() {
                let buf_ms = calc_fifo_buffer_ms(fifo.buf.len(), rate, bytes_per_frame);
                drop(fifo);
                source.report_consumer_buffer_ms(buf_ms);
                last_report_at = Instant::now();
                let guard = lock.lock().unwrap();
                let (next_fifo, _) = cvar.wait_timeout(guard, Duration::from_millis(60)).unwrap();
                fifo = next_fifo;
            }
            if fifo.stop {
                reader_stop.store(true, Ordering::Relaxed);
                cvar.notify_all();
                return;
            }
            if fifo.pending_seek.is_some() {
                continue;
            }
            fifo_len_snapshot = fifo.buf.len();
        }

        if last_report_at.elapsed() >= Duration::from_millis(80) {
            source.report_consumer_buffer_ms(calc_fifo_buffer_ms(
                fifo_len_snapshot,
                rate,
                bytes_per_frame,
            ));
            last_report_at = Instant::now();
        }

        if need_header_check {
            need_header_check = false;
            let mut hdr = [0u8; 44];
            match read_header_exact_source(&mut source, current_offset, &mut hdr, &shared, &reader_stop) {
                Ok(n) if n > 0 => {
                    current_offset += n as u64;
                    if !(n == 44 && is_riff_wav_header(&hdr)) {
                        let mut fifo = lock.lock().unwrap();
                        if !fifo.stop && fifo.pending_seek.is_none() {
                            fifo.buf.extend(&hdr[..n]);
                            cvar.notify_all();
                        }
                    }
                }
                Ok(_) => {
                    let mut fifo = lock.lock().unwrap();
                    fifo.eof = true;
                    cvar.notify_all();
                    while fifo.pending_seek.is_none() && !fifo.stop {
                        fifo = cvar.wait(fifo).unwrap();
                    }
                    continue;
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    tracing::warn!("WASAPI stream header read failed: {}", e);
                    let mut fifo = lock.lock().unwrap();
                    fifo.eof = true;
                    cvar.notify_all();
                    return;
                }
            }
            continue;
        }

        match source.read_at(current_offset, &mut chunk, &reader_stop) {
            Ok(0) => {
                let mut fifo = lock.lock().unwrap();
                fifo.eof = true;
                cvar.notify_all();
                while fifo.pending_seek.is_none() && !fifo.stop {
                    fifo = cvar.wait(fifo).unwrap();
                }
            }
            Ok(n) => {
                current_offset += n as u64;
                let mut fifo = lock.lock().unwrap();
                if fifo.stop {
                    reader_stop.store(true, Ordering::Relaxed);
                    cvar.notify_all();
                    return;
                }
                if fifo.pending_seek.is_none() {
                    fifo.buf.extend(&chunk[..n]);
                    fifo_len_snapshot = fifo.buf.len();
                    cvar.notify_all();
                } else {
                    fifo_len_snapshot = fifo.buf.len();
                }
                drop(fifo);
                if last_report_at.elapsed() >= Duration::from_millis(80) {
                    source.report_consumer_buffer_ms(calc_fifo_buffer_ms(
                        fifo_len_snapshot,
                        rate,
                        bytes_per_frame,
                    ));
                    last_report_at = Instant::now();
                }
            }
            Err(ref e)
                if e.kind() == std::io::ErrorKind::Interrupted
                    || e.kind() == std::io::ErrorKind::WouldBlock =>
            {
                let buf_ms = {
                    let fifo = lock.lock().unwrap();
                    calc_fifo_buffer_ms(fifo.buf.len(), rate, bytes_per_frame)
                };
                source.report_consumer_buffer_ms(buf_ms);
                last_report_at = Instant::now();
                continue;
            }
            Err(_) => {
                let mut fifo = lock.lock().unwrap();
                fifo.eof = true;
                cvar.notify_all();
                while fifo.pending_seek.is_none() && !fifo.stop {
                    fifo = cvar.wait(fifo).unwrap();
                }
            }
        }
    }
}

#[cfg(target_os = "windows")]
fn read_header_exact_spsc(
    source: &mut ByteFeedSource,
    start_offset: u64,
    dst: &mut [u8],
    ch: &SpscStreamChannel,
    reader_stop: &AtomicBool,
) -> std::io::Result<usize> {
    let mut read_total = 0usize;
    while read_total < dst.len() {
        if ch.stop.load(Ordering::Acquire) || ch.seek_req.load(Ordering::Acquire) > 0 {
            reader_stop.store(true, Ordering::Relaxed);
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "header interrupted",
            ));
        }
        match source.read_at(start_offset + read_total as u64, &mut dst[read_total..], reader_stop) {
            Ok(0) => break,
            Ok(n) => read_total += n,
            Err(ref e)
                if e.kind() == std::io::ErrorKind::Interrupted
                    || e.kind() == std::io::ErrorKind::WouldBlock =>
            {
                source.report_consumer_buffer_ms(0);
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(read_total)
}

#[cfg(target_os = "windows")]
fn push_all_spsc(
    ch: &SpscStreamChannel,
    source: &ByteFeedSource,
    rate: u32,
    bytes_per_frame: usize,
    last_report_at: &mut Instant,
    mut data: &[u8],
) -> bool {
    while !data.is_empty() {
        if ch.stop.load(Ordering::Acquire) || ch.seek_req.load(Ordering::Acquire) > 0 {
            return false;
        }
        let n = ch.ring.push_slice(data);
        if n == 0 {
            if last_report_at.elapsed() >= Duration::from_millis(80) {
                source.report_consumer_buffer_ms(calc_fifo_buffer_ms(
                    ch.ring.readable_len(),
                    rate,
                    bytes_per_frame,
                ));
                *last_report_at = Instant::now();
            }
            std::thread::sleep(Duration::from_millis(2));
        } else {
            data = &data[n..];
        }
    }
    true
}

#[cfg(target_os = "windows")]
pub(crate) fn run_stream_reader_spsc_thread(
    url: String,
    initial_start_byte: u64,
    initial_source: ByteFeedSource,
    rate: u32,
    bytes_per_frame: usize,
    max_buf_bytes: usize,
    ch: Arc<SpscStreamChannel>,
) {
    let http_client = reqwest::blocking::Client::new();
    let mut source = initial_source;
    let mut current_offset = initial_start_byte;
    let mut need_header_check = current_offset == 0;
    let mut chunk = vec![0u8; 65_536];
    let reader_stop = AtomicBool::new(false);
    let mut last_report_at = Instant::now();

    let handle_pending_seek = |ch: &SpscStreamChannel,
                               source: &mut ByteFeedSource,
                               current_offset: &mut u64,
                               need_header_check: &mut bool|
     -> bool {
        let seek_pos = ch.seek_req.load(Ordering::Acquire);
        if seek_pos == 0 {
            return false;
        }
        ch.eof.store(false, Ordering::Release);
        let ok = match source {
            ByteFeedSource::Direct(_) => {
                *current_offset = seek_pos;
                *need_header_check = *current_offset == 0;
                true
            }
            ByteFeedSource::Http(_) => match http_client
                .get(&url)
                .header("Range", format!("bytes={}-", seek_pos))
                .send()
            {
                Ok(new_resp) => {
                    *source = ByteFeedSource::Http(new_resp);
                    *current_offset = seek_pos;
                    *need_header_check = *current_offset == 0;
                    true
                }
                Err(e) => {
                    tracing::warn!("WASAPI SPSC seek HTTP failed: {}", e);
                    ch.eof.store(true, Ordering::Release);
                    false
                }
            },
        };
        ch.seek_ack.store(true, Ordering::Release);
        while ch.seek_req.load(Ordering::Acquire) > 0 && !ch.stop.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        ok
    };

    loop {
        if ch.stop.load(Ordering::Acquire) {
            reader_stop.store(true, Ordering::Relaxed);
            return;
        }

        if ch.seek_req.load(Ordering::Acquire) > 0 {
            if !handle_pending_seek(&ch, &mut source, &mut current_offset, &mut need_header_check)
                && ch.eof.load(Ordering::Acquire)
            {
                return;
            }
            continue;
        }

        let readable = ch.ring.readable_len();
        if readable >= max_buf_bytes {
            if last_report_at.elapsed() >= Duration::from_millis(80) {
                source.report_consumer_buffer_ms(calc_fifo_buffer_ms(
                    readable,
                    rate,
                    bytes_per_frame,
                ));
                last_report_at = Instant::now();
            }
            std::thread::sleep(Duration::from_millis(4));
            continue;
        }

        if last_report_at.elapsed() >= Duration::from_millis(80) {
            source.report_consumer_buffer_ms(calc_fifo_buffer_ms(
                readable,
                rate,
                bytes_per_frame,
            ));
            last_report_at = Instant::now();
        }

        if need_header_check {
            need_header_check = false;
            let mut hdr = [0u8; 44];
            match read_header_exact_spsc(&mut source, current_offset, &mut hdr, &ch, &reader_stop) {
                Ok(n) if n > 0 => {
                    current_offset += n as u64;
                    if !(n == 44 && is_riff_wav_header(&hdr)) {
                        let _ = push_all_spsc(
                            &ch,
                            &source,
                            rate,
                            bytes_per_frame,
                            &mut last_report_at,
                            &hdr[..n],
                        );
                    }
                }
                Ok(_) => {
                    ch.eof.store(true, Ordering::Release);
                    while ch.seek_req.load(Ordering::Acquire) == 0 && !ch.stop.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    continue;
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    tracing::warn!("WASAPI SPSC stream header read failed: {}", e);
                    ch.eof.store(true, Ordering::Release);
                    return;
                }
            }
            continue;
        }

        match source.read_at(current_offset, &mut chunk, &reader_stop) {
            Ok(0) => {
                ch.eof.store(true, Ordering::Release);
                while ch.seek_req.load(Ordering::Acquire) == 0 && !ch.stop.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
            Ok(n) => {
                current_offset += n as u64;
                if push_all_spsc(
                    &ch,
                    &source,
                    rate,
                    bytes_per_frame,
                    &mut last_report_at,
                    &chunk[..n],
                ) && last_report_at.elapsed() >= Duration::from_millis(80)
                {
                    source.report_consumer_buffer_ms(calc_fifo_buffer_ms(
                        ch.ring.readable_len(),
                        rate,
                        bytes_per_frame,
                    ));
                    last_report_at = Instant::now();
                }
            }
            Err(ref e)
                if e.kind() == std::io::ErrorKind::Interrupted
                    || e.kind() == std::io::ErrorKind::WouldBlock =>
            {
                source.report_consumer_buffer_ms(calc_fifo_buffer_ms(
                    ch.ring.readable_len(),
                    rate,
                    bytes_per_frame,
                ));
                last_report_at = Instant::now();
                continue;
            }
            Err(_) => {
                ch.eof.store(true, Ordering::Release);
                while ch.seek_req.load(Ordering::Acquire) == 0 && !ch.stop.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
    }
}
