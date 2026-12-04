use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Zero-HTTP in-memory byte stream reader consumed directly by `roo-output` WASAPI Exclusive
/// for local AirPlay live feeds and progressive DSP sessions.
pub trait LiveByteReader: Send {
    fn read_at(&mut self, offset: u64, dst: &mut [u8], stop: &AtomicBool) -> io::Result<usize>;
    fn report_consumer_buffer_ms(&self, _ms: u32) {}
}

pub type LiveReaderFactory =
    Arc<dyn Fn(&str) -> Option<Box<dyn LiveByteReader>> + Send + Sync>;

static LIVE_READER_FACTORIES: LazyLock<RwLock<HashMap<String, LiveReaderFactory>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

pub fn register_live_reader_factory(path_key: &str, factory: LiveReaderFactory) {
    if let Ok(mut w) = LIVE_READER_FACTORIES.write() {
        w.insert(path_key.to_string(), factory);
    }
}

pub fn unregister_live_reader_factory(path_key: &str) {
    if let Ok(mut w) = LIVE_READER_FACTORIES.write() {
        w.remove(path_key);
    }
}

/// Attempt to resolve a loopback HTTP URL (`http://127.0.0.1:<port>/...` or `http://localhost:<port>/...`)
/// into a direct in-memory `LiveByteReader`, bypassing localhost TCP/HTTP overhead.
pub fn try_open_local_url(url: &str) -> Option<Box<dyn LiveByteReader>> {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("http://127.0.0.1:")
        .or_else(|| trimmed.strip_prefix("http://localhost:"))?;
    let slash_idx = rest.find('/')?;
    let path_and_query = &rest[slash_idx..];
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);

    let factory = {
        let r = LIVE_READER_FACTORIES.read().ok()?;
        r.get(path).cloned().or_else(|| {
            r.iter()
                .filter(|(k, _)| k.ends_with('/') && path.starts_with(k.as_str()))
                .max_by_key(|(k, _)| k.len())
                .map(|(_, v)| v.clone())
        })
    }?;
    factory(path_and_query)
}

pub fn build_streaming_wav24_header(sample_rate: u32) -> [u8; 44] {
    let channels: u16 = 2;
    let bits_per_sample: u16 = 24;
    let block_align: u16 = channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate.saturating_mul(block_align as u32);
    let data_size: u32 = 0x7FFF_F000;
    let riff_size: u32 = 36u32.saturating_add(data_size);

    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&riff_size.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes());
    hdr[22..24].copy_from_slice(&channels.to_le_bytes());
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&block_align.to_le_bytes());
    hdr[34..36].copy_from_slice(&bits_per_sample.to_le_bytes());
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_size.to_le_bytes());
    hdr
}

struct LiveRingInner {
    buf: VecDeque<u8>,
    stream_gen: u64,
    closed: bool,
}

/// Thread-safe bounded ringbuffer for live real-time audio sources (e.g. AirPlay receiver).
/// Multiple readers or direct WASAPI exclusive output can consume directly without TCP serialization.
pub struct LiveAudioRingFeed {
    inner: Mutex<LiveRingInner>,
    notify: Condvar,
    sample_rate: AtomicU32,
    max_bytes: AtomicU64,
    consumer_buffer_ms: AtomicU32,
}

impl LiveAudioRingFeed {
    pub fn new(initial_rate: u32, max_bytes: usize) -> Arc<Self> {
        let cap = max_bytes.max(128 * 1024);
        Arc::new(Self {
            inner: Mutex::new(LiveRingInner {
                buf: VecDeque::with_capacity(cap.min(2 * 1024 * 1024)),
                stream_gen: 0,
                closed: false,
            }),
            notify: Condvar::new(),
            sample_rate: AtomicU32::new(initial_rate.max(8000)),
            max_bytes: AtomicU64::new(cap as u64),
            consumer_buffer_ms: AtomicU32::new(0),
        })
    }

    pub fn current_generation(&self) -> u64 {
        self.inner.lock().map(|g| g.stream_gen).unwrap_or(0)
    }

    pub fn reset_stream(&self, new_sample_rate: u32, max_bytes: usize) -> u64 {
        self.sample_rate.store(new_sample_rate.max(8000), Ordering::Relaxed);
        self.max_bytes.store(max_bytes.max(128 * 1024) as u64, Ordering::Relaxed);
        self.consumer_buffer_ms.store(0, Ordering::Relaxed);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.buf.clear();
        guard.stream_gen = guard.stream_gen.wrapping_add(1);
        guard.closed = false;
        self.notify.notify_all();
        guard.stream_gen
    }

    pub fn clear_for_rate_change(&self, new_sample_rate: u32, max_bytes: usize) {
        self.sample_rate.store(new_sample_rate.max(8000), Ordering::Relaxed);
        self.max_bytes.store(max_bytes.max(128 * 1024) as u64, Ordering::Relaxed);
        self.consumer_buffer_ms.store(0, Ordering::Relaxed);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.buf.clear();
        self.notify.notify_all();
    }

    pub fn close_stream(&self) {
        self.consumer_buffer_ms.store(0, Ordering::Relaxed);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.buf.clear();
        guard.closed = true;
        guard.stream_gen = guard.stream_gen.wrapping_add(1);
        self.notify.notify_all();
    }

    pub fn set_consumer_buffer_ms(&self, ms: u32) {
        self.consumer_buffer_ms.store(ms.max(1), Ordering::Relaxed);
    }

    pub fn consumer_buffer_ms(&self) -> Option<u32> {
        let v = self.consumer_buffer_ms.load(Ordering::Relaxed);
        if v == 0 {
            None
        } else {
            Some(v)
        }
    }

    pub fn push_bytes(&self, expected_gen: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let max_b = self.max_bytes.load(Ordering::Relaxed) as usize;
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed || guard.stream_gen != expected_gen {
            return;
        }
        guard.buf.extend(data);
        if guard.buf.len() > max_b {
            let mut drop_n = guard.buf.len() - max_b;
            // Preserve 6-byte 24-bit stereo frame alignment
            drop_n = ((drop_n + 5) / 6) * 6;
            let actual_drop = drop_n.min(guard.buf.len());
            guard.buf.drain(..actual_drop);
        }
        self.notify.notify_all();
    }

    pub fn buffered_bytes(&self) -> usize {
        self.inner.lock().map(|g| g.buf.len()).unwrap_or(0)
    }

    pub fn open_reader(self: &Arc<Self>, requested_rate: Option<u32>) -> LiveAudioRingReader {
        let rate = requested_rate
            .filter(|&r| (8000..=768_000).contains(&r))
            .unwrap_or_else(|| self.sample_rate.load(Ordering::Relaxed));
        let stream_gen = self.current_generation();
        LiveAudioRingReader {
            feed: Arc::clone(self),
            bound_gen: stream_gen,
            header: build_streaming_wav24_header(rate),
            header_sent: 0,
        }
    }
}

pub struct LiveAudioRingReader {
    feed: Arc<LiveAudioRingFeed>,
    bound_gen: u64,
    header: [u8; 44],
    header_sent: usize,
}

impl LiveByteReader for LiveAudioRingReader {
    fn report_consumer_buffer_ms(&self, ms: u32) {
        self.feed.set_consumer_buffer_ms(ms);
    }

    fn read_at(&mut self, _offset: u64, dst: &mut [u8], stop: &AtomicBool) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if self.header_sent < 44 {
            let avail = 44 - self.header_sent;
            let n = avail.min(dst.len());
            dst[..n].copy_from_slice(&self.header[self.header_sent..self.header_sent + n]);
            self.header_sent += n;
            return Ok(n);
        }

        let deadline = Instant::now() + Duration::from_millis(500);
        let mut guard = self.feed.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if stop.load(Ordering::Relaxed) || guard.closed || guard.stream_gen != self.bound_gen {
                return Ok(0);
            }
            if !guard.buf.is_empty() {
                let n = guard.buf.len().min(dst.len());
                let (s1, s2) = guard.buf.as_slices();
                let first = n.min(s1.len());
                dst[..first].copy_from_slice(&s1[..first]);
                if n > first {
                    let second = n - first;
                    dst[first..n].copy_from_slice(&s2[..second]);
                }
                guard.buf.drain(..n);
                return Ok(n);
            }
            let now = Instant::now();
            if now >= deadline {
                // Return interrupted so caller loops cleanly without treating idle pause as EOF
                return Err(io::Error::new(io::ErrorKind::WouldBlock, "live ring idle"));
            }
            let wait_dur = (deadline - now).min(Duration::from_millis(40));
            let (next_g, _) = self.feed.notify.wait_timeout(guard, wait_dur).unwrap_or_else(|e| e.into_inner());
            guard = next_g;
        }
    }
}

pub fn parse_query_rate(path_and_query: &str) -> Option<u32> {
    let query = path_and_query.split_once('?')?.1;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == "rate" {
                if let Ok(r) = v.parse::<u32>() {
                    return Some(r);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_live_audio_ring_feed_and_try_open_local_url() {
        let feed = LiveAudioRingFeed::new(44_100, 128 * 1024);
        let feed_ref = Arc::clone(&feed);
        let path_key = "/test-bridge/live.wav";
        register_live_reader_factory(
            path_key,
            Arc::new(move |pq| {
                let rate = parse_query_rate(pq);
                Some(Box::new(feed_ref.open_reader(rate)))
            }),
        );

        let gen = feed.reset_stream(192_000, 128 * 1024);
        let mut reader =
            try_open_local_url("http://127.0.0.1:45678/test-bridge/live.wav?rate=192000")
                .expect("factory should open loopback stream");

        let stop = AtomicBool::new(false);
        let mut hdr = [0u8; 44];
        let n = reader.read_at(0, &mut hdr, &stop).unwrap();
        assert_eq!(n, 44);
        assert_eq!(&hdr[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]), 192_000);

        let payload = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66];
        feed.push_bytes(gen, &payload);
        reader.report_consumer_buffer_ms(360);
        assert_eq!(feed.consumer_buffer_ms(), Some(360));
        let mut out = [0u8; 6];
        let n2 = reader.read_at(44, &mut out, &stop).unwrap();
        assert_eq!(n2, 6);
        assert_eq!(out, payload);

        feed.close_stream();
        assert_eq!(feed.consumer_buffer_ms(), None);
        assert_eq!(reader.read_at(50, &mut out, &stop).unwrap(), 0);
        unregister_live_reader_factory(path_key);
    }
}
