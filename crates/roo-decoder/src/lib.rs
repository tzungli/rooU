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

#[cfg(test)]
mod tests {
    use super::*;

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
