use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;
use anyhow::{bail, Context, Result};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::{MediaSource, MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub fn read_flac_pcm(path: &str, start_sec: f64, max_duration_sec: f64) -> Result<(u32, Vec<f64>, Vec<f64>)> {
    let file = File::open(path).with_context(|| format!("Failed to open file: {}", path))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = Path::new(path).extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .with_context(|| "Failed to probe audio format")?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("No supported audio tracks found")?;

    let sample_rate = track.codec_params.sample_rate.unwrap_or(44100);
    let channels = track.codec_params.channels.map(|c| c.count()).unwrap_or(2);
    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("Failed to create codec decoder")?;

    let start_frame = (start_sec * sample_rate as f64).round() as u64;
    let max_frames = (max_duration_sec * sample_rate as f64).round() as u64;

    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut current_frame = 0u64;

    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                let packet_frames = decoded.frames();
                let next_frame = current_frame + packet_frames as u64;

                if next_frame <= start_frame {
                    current_frame = next_frame;
                    continue;
                }

                let mut sample_buf = SampleBuffer::<f64>::new(decoded.capacity() as u64, *decoded.spec());
                sample_buf.copy_interleaved_ref(decoded);
                let samples = sample_buf.samples();

                let frame_start = if current_frame < start_frame {
                    (start_frame - current_frame) as usize
                } else {
                    0
                };

                for f in frame_start..packet_frames {
                    if left.len() as u64 >= max_frames {
                        break;
                    }
                    let base = f * channels;
                    let l = samples[base];
                    let r = if channels >= 2 { samples[base + 1] } else { l };
                    left.push(l);
                    right.push(r);
                }

                current_frame = next_frame;
                if left.len() as u64 >= max_frames {
                    break;
                }
            }
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => bail!("Decoder error: {}", e),
        }
    }

    Ok((sample_rate, left, right))
}

/// Stream any Symphonia-supported audio file (FLAC, MP3, AAC/M4A, ALAC, OGG, Opus, etc.)
/// packet-by-packet in O(1) memory, aborting early if `on_chunk` returns `false`.
pub fn stream_symphonia_pcm<F>(path: &str, on_chunk: F) -> Result<u32>
where
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    let file = File::open(path).with_context(|| format!("Failed to open file: {}", path))?;
    stream_symphonia_pcm_from_file(file, path, on_chunk)
}

struct GenericMediaSource<R> {
    inner: R,
    len: Option<u64>,
}

impl<R: Read + Seek + Send + Sync> Read for GenericMediaSource<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buf)
    }
}

impl<R: Read + Seek + Send + Sync> Seek for GenericMediaSource<R> {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl<R: Read + Seek + Send + Sync> MediaSource for GenericMediaSource<R> {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        self.len
    }
}

pub fn stream_symphonia_pcm_reader<R, F>(
    reader: R,
    known_len: Option<u64>,
    ext_hint: Option<&str>,
    on_chunk: F,
) -> Result<u32>
where
    R: Read + Seek + Send + Sync + 'static,
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    let src = GenericMediaSource {
        inner: reader,
        len: known_len,
    };
    let mss = MediaSourceStream::new(
        Box::new(src),
        MediaSourceStreamOptions { buffer_len: 262_144 },
    );
    stream_symphonia_from_mss(mss, ext_hint, on_chunk)
}

/// Same as `stream_symphonia_pcm`, reusing an already-opened `File` handle with a 256 KB read buffer
/// to eliminate double-open overhead on SMB/NAS shares and reduce read syscalls.
pub fn stream_symphonia_pcm_from_file<F>(file: File, path: &str, on_chunk: F) -> Result<u32>
where
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    let mss = MediaSourceStream::new(
        Box::new(file),
        MediaSourceStreamOptions { buffer_len: 262_144 },
    );
    let ext = Path::new(path).extension().and_then(|s| s.to_str());
    stream_symphonia_from_mss(mss, ext, on_chunk)
}

fn stream_symphonia_from_mss<F>(
    mss: MediaSourceStream,
    ext_hint: Option<&str>,
    mut on_chunk: F,
) -> Result<u32>
where
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    let mut hint = Hint::new();
    if let Some(ext) = ext_hint {
        if !ext.is_empty() {
            hint.with_extension(ext);
        }
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .with_context(|| "Failed to probe audio format")?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("No supported audio tracks found")?;

    let sample_rate = track.codec_params.sample_rate.unwrap_or(44100);
    let channels = track.codec_params.channels.map(|c| c.count()).unwrap_or(2);
    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("Failed to create codec decoder")?;

    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f64>> = None;

    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let packet_frames = decoded.frames();
                if packet_frames == 0 {
                    continue;
                }
                let spec = *decoded.spec();
                let needed_cap = decoded.capacity() as u64;
                let buf = match sample_buf {
                    Some(ref mut b) if b.capacity() as u64 >= needed_cap => b,
                    _ => sample_buf.insert(SampleBuffer::<f64>::new(needed_cap, spec)),
                };
                buf.copy_interleaved_ref(decoded);
                let samples = buf.samples();

                left.clear();
                right.clear();
                left.reserve(packet_frames);
                right.reserve(packet_frames);
                for f in 0..packet_frames {
                    let base = f * channels;
                    let l = samples[base];
                    let r = if channels >= 2 { samples[base + 1] } else { l };
                    left.push(l);
                    right.push(r);
                }

                if !on_chunk(sample_rate, &left, &right) {
                    break;
                }
            }
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => bail!("Decoder error: {}", e),
        }
    }

    Ok(sample_rate)
}
