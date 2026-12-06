pub mod wav;
pub mod aiff;
pub mod flac;
pub mod dsd_file;
pub mod isobmff;

pub use wav::*;
pub use aiff::*;
pub use flac::*;
pub use dsd_file::*;
pub use isobmff::*;

use std::fs;
use std::path::Path;
use anyhow::Result;

pub fn read_pcm_samples(path: &str, start_sec: f64, max_duration_sec: f64) -> Result<(u32, Vec<f64>, Vec<f64>)> {
    let p = Path::new(path);
    let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();

    match ext.as_str() {
        "wav" => read_wav_pcm(path, start_sec, max_duration_sec),
        "aiff" | "aif" | "aifc" => read_aiff_pcm(path, start_sec, max_duration_sec),
        "dsf" => decimate_dsf_to_pcm(path, start_sec, max_duration_sec),
        "flac" => {
            // Check if it's TIDAL CMAF ISO-BMFF encapsulated
            if let Ok(data) = fs::read(path) {
                if is_isobmff(&data) {
                    if let Some(raw_flac) = extract_flac_from_isobmff(&data) {
                        let temp_path = std::env::temp_dir().join("roo_temp_demuxed.flac");
                        fs::write(&temp_path, raw_flac)?;
                        let res = read_flac_pcm(&temp_path.to_string_lossy(), start_sec, max_duration_sec);
                        let _ = fs::remove_file(temp_path);
                        return res;
                    }
                }
            }
            read_flac_pcm(path, start_sec, max_duration_sec)
        }
        _ => read_flac_pcm(path, start_sec, max_duration_sec),
    }
}

/// Stream decoded stereo `f64` PCM chunks from any supported audio file in O(1) RAM.
/// Stops early if `on_chunk` returns `false`. Returns the decoded PCM sample rate.
pub fn stream_pcm_chunks<F>(path: &str, on_chunk: F) -> Result<u32>
where
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    let p = Path::new(path);
    let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();

    match ext.as_str() {
        "wav" => stream_wav_pcm(path, on_chunk),
        "aiff" | "aif" | "aifc" => stream_aiff_pcm(path, on_chunk),
        "dsf" => stream_dsf_pcm(path, on_chunk),
        "flac" => {
            // Single-open sniff: check first 16 bytes for TIDAL ISO-BMFF CMAF encapsulation,
            // then rewind and reuse the same File handle directly for standard FLAC files.
            let mut file = fs::File::open(path)?;
            let mut head = [0u8; 16];
            let is_cmaf = file.read_exact(&mut head).map(|_| is_isobmff(&head)).unwrap_or(false);
            if is_cmaf {
                drop(file);
                if let Ok(data) = fs::read(path) {
                    if let Some(raw_flac) = extract_flac_from_isobmff(&data) {
                        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                        let temp_path = std::env::temp_dir().join(format!(
                            "roo_rg_demux_{}_{}.flac",
                            std::process::id(),
                            seq
                        ));
                        fs::write(&temp_path, raw_flac)?;
                        let res = stream_symphonia_pcm(&temp_path.to_string_lossy(), on_chunk);
                        let _ = fs::remove_file(&temp_path);
                        return res;
                    }
                }
                return stream_symphonia_pcm(path, on_chunk);
            }
            file.seek(SeekFrom::Start(0))?;
            stream_symphonia_pcm_from_file(file, path, on_chunk)
        }
        _ => stream_symphonia_pcm(path, on_chunk),
    }
}

/// Stream decoded stereo `f64` PCM chunks from any seekable reader (such as a progressive HTTP cache).
/// Automatically sniffs magic header bytes (`RIFF`, `FORM`, `DSD `) before falling back to Symphonia.
pub fn stream_pcm_from_reader<R, F>(
    mut reader: R,
    known_len: Option<u64>,
    ext_hint: Option<&str>,
    on_chunk: F,
) -> Result<u32>
where
    R: std::io::Read + std::io::Seek + Send + Sync + 'static,
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    use std::io::SeekFrom;
    let mut magic = [0u8; 4];
    let n = reader.read(&mut magic).unwrap_or(0);
    reader.seek(SeekFrom::Start(0))?;

    if n == 4 {
        if &magic == b"RIFF" {
            return stream_wav_pcm_reader(reader, on_chunk);
        }
        if &magic == b"FORM" {
            return stream_aiff_pcm_reader(reader, on_chunk);
        }
        if &magic == b"DSD " {
            return stream_dsf_pcm_reader(reader, on_chunk);
        }
    }

    match ext_hint.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("wav") => stream_wav_pcm_reader(reader, on_chunk),
        Some("aiff" | "aif" | "aifc") => stream_aiff_pcm_reader(reader, on_chunk),
        Some("dsf") => stream_dsf_pcm_reader(reader, on_chunk),
        _ => stream_symphonia_pcm_reader(reader, known_len, ext_hint, on_chunk),
    }
}

/// Stream raw big-endian LPCM (`audio/L16` or `audio/L24`) from any reader into stereo `f64` chunks.
pub fn stream_raw_lpcm_be_reader<R, F>(
    mut reader: R,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    mut on_chunk: F,
) -> Result<u32>
where
    R: std::io::Read,
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    anyhow::ensure!(sample_rate > 0, "Invalid LPCM sample rate: {}", sample_rate);
    anyhow::ensure!(channels >= 1, "Invalid LPCM channel count: {}", channels);
    anyhow::ensure!(
        bits_per_sample == 16 || bits_per_sample == 24,
        "Unsupported raw LPCM bit depth: {}",
        bits_per_sample
    );

    const CHUNK_FRAMES: usize = 4096;
    let ch = channels as usize;
    let bps_bytes = (bits_per_sample / 8) as usize;
    let frame_bytes = ch * bps_bytes;
    let mut read_buf = vec![0u8; CHUNK_FRAMES * frame_bytes];
    let mut carry = Vec::with_capacity(frame_bytes * 2);
    let mut left = Vec::with_capacity(CHUNK_FRAMES);
    let mut right = Vec::with_capacity(CHUNK_FRAMES);

    loop {
        let n = reader.read(&mut read_buf)?;
        if n == 0 {
            break;
        }
        carry.extend_from_slice(&read_buf[..n]);
        let complete_frames = carry.len() / frame_bytes;
        if complete_frames == 0 {
            continue;
        }
        let consumed = complete_frames * frame_bytes;
        left.clear();
        right.clear();

        for frame in carry[..consumed].chunks_exact(frame_bytes) {
            if bits_per_sample == 16 {
                let l = i16::from_be_bytes([frame[0], frame[1]]) as f64 / 32768.0;
                let r = if ch > 1 {
                    i16::from_be_bytes([frame[2], frame[3]]) as f64 / 32768.0
                } else {
                    l
                };
                left.push(l);
                right.push(r);
            } else {
                let l_raw =
                    ((frame[0] as i8 as i32) << 16) | ((frame[1] as i32) << 8) | (frame[2] as i32);
                let l = l_raw as f64 / 8_388_608.0;
                let r = if ch > 1 {
                    let r_raw = ((frame[3] as i8 as i32) << 16)
                        | ((frame[4] as i32) << 8)
                        | (frame[5] as i32);
                    r_raw as f64 / 8_388_608.0
                } else {
                    l
                };
                left.push(l);
                right.push(r);
            }
        }
        carry.drain(..consumed);

        if !on_chunk(sample_rate, &left, &right) {
            return Ok(sample_rate);
        }
    }

    Ok(sample_rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stream_raw_lpcm_be_reader_l16_and_l24() {
        // Test 16-bit BE stereo across odd-sized partial reads
        let mut l16_bytes = Vec::new();
        l16_bytes.extend_from_slice(&16384i16.to_be_bytes());
        l16_bytes.extend_from_slice(&(-16384i16).to_be_bytes());
        l16_bytes.extend_from_slice(&32767i16.to_be_bytes());
        l16_bytes.extend_from_slice(&(-32768i16).to_be_bytes());

        struct OddReader<'a>(&'a [u8], usize);
        impl<'a> std::io::Read for OddReader<'a> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.1 >= self.0.len() {
                    return Ok(0);
                }
                let take = 3.min(buf.len()).min(self.0.len() - self.1);
                buf[..take].copy_from_slice(&self.0[self.1..self.1 + take]);
                self.1 += take;
                Ok(take)
            }
        }

        let mut got_l = Vec::new();
        let mut got_r = Vec::new();
        let sr = stream_raw_lpcm_be_reader(OddReader(&l16_bytes, 0), 48_000, 2, 16, |r, l, rr| {
            assert_eq!(r, 48_000);
            got_l.extend_from_slice(l);
            got_r.extend_from_slice(rr);
            true
        })
        .unwrap();
        assert_eq!(sr, 48_000);
        assert_eq!(got_l.len(), 2);
        assert!((got_l[0] - 0.5).abs() < 1e-6);
        assert!((got_r[0] + 0.5).abs() < 1e-6);
        assert!((got_r[1] + 1.0).abs() < 1e-6);

        // Test 24-bit BE stereo
        let mut l24_bytes = Vec::new();
        // +0.5 -> 0x400000, -0.5 -> 0xC00000
        l24_bytes.extend_from_slice(&[0x40, 0x00, 0x00]);
        l24_bytes.extend_from_slice(&[0xC0, 0x00, 0x00]);
        // -1.0 -> 0x800000, +fullscale -> 0x7FFFFF
        l24_bytes.extend_from_slice(&[0x80, 0x00, 0x00]);
        l24_bytes.extend_from_slice(&[0x7F, 0xFF, 0xFF]);

        got_l.clear();
        got_r.clear();
        let sr24 =
            stream_raw_lpcm_be_reader(OddReader(&l24_bytes, 0), 96_000, 2, 24, |r, l, rr| {
                assert_eq!(r, 96_000);
                got_l.extend_from_slice(l);
                got_r.extend_from_slice(rr);
                true
            })
            .unwrap();
        assert_eq!(sr24, 96_000);
        assert_eq!(got_l.len(), 2);
        assert!((got_l[0] - 0.5).abs() < 1e-7);
        assert!((got_r[0] + 0.5).abs() < 1e-7);
        assert!((got_l[1] + 1.0).abs() < 1e-7);
        assert!((got_r[1] - (8_388_607.0 / 8_388_608.0)).abs() < 1e-7);
    }

    #[test]
    fn test_stream_pcm_chunks_and_early_cancel() {
        let tmp = std::env::temp_dir().join("roo_test_stream_chunks.wav");
        let num_frames = 10000usize;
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
            let s = ((i as f64 * 0.05).sin() * 16000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
            wav.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(&tmp, &wav).unwrap();

        let p_str = tmp.to_string_lossy().to_string();
        let mut total_frames = 0usize;
        let sr = stream_pcm_chunks(&p_str, |rate, l, r| {
            assert_eq!(rate, 44100);
            assert_eq!(l.len(), r.len());
            total_frames += l.len();
            true
        }).unwrap();
        assert_eq!(sr, 44100);
        assert_eq!(total_frames, num_frames);

        // Verify early cancel stops after the first 4096-frame chunk
        let mut chunks_seen = 0usize;
        let mut cancel_frames = 0usize;
        stream_pcm_chunks(&p_str, |_rate, l, _r| {
            chunks_seen += 1;
            cancel_frames += l.len();
            false
        }).unwrap();
        assert_eq!(chunks_seen, 1);
        assert!(cancel_frames < num_frames);

        let _ = std::fs::remove_file(&tmp);
    }
}
