use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use byteorder::{LittleEndian, BigEndian, ReadBytesExt, ByteOrder};
use anyhow::{bail, Result};

#[derive(Debug, Clone)]
pub struct DsfInfo {
    pub dsd_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u32,
    pub sample_count: u64,
    pub block_size: usize,
    pub data_offset: u64,
    pub data_size: u64,
    pub duration_sec: f64,
}

pub fn parse_dsf(file: &mut (impl Read + Seek)) -> Result<DsfInfo> {
    file.seek(SeekFrom::Start(0))?;
    let mut dsd_chunk = [0u8; 28];
    file.read_exact(&mut dsd_chunk)?;
    if &dsd_chunk[0..4] != b"DSD " {
        bail!("Not a valid DSF file");
    }

    let mut fmt_chunk = [0u8; 52];
    file.read_exact(&mut fmt_chunk)?;
    if &fmt_chunk[0..4] != b"fmt " {
        bail!("Missing 'fmt ' chunk in DSF");
    }

    let channels = LittleEndian::read_u32(&fmt_chunk[24..28]) as u16;
    let dsd_rate = LittleEndian::read_u32(&fmt_chunk[28..32]);
    let bits_per_sample = LittleEndian::read_u32(&fmt_chunk[32..36]);
    let sample_count = LittleEndian::read_u64(&fmt_chunk[36..44]);
    let block_size = LittleEndian::read_u32(&fmt_chunk[44..48]) as usize;

    let mut data_header = [0u8; 12];
    file.read_exact(&mut data_header)?;
    if &data_header[0..4] != b"data" {
        bail!("Missing 'data' chunk in DSF");
    }
    let data_size = LittleEndian::read_u64(&data_header[4..12]).saturating_sub(12);
    let data_offset = file.stream_position()?;

    let duration_sec = if dsd_rate > 0 { sample_count as f64 / dsd_rate as f64 } else { 0.0 };

    Ok(DsfInfo {
        dsd_rate,
        channels,
        bits_per_sample,
        sample_count,
        block_size,
        data_offset,
        data_size,
        duration_sec,
    })
}

#[derive(Debug, Clone)]
pub struct DffInfo {
    pub dsd_rate: u32,
    pub channels: u16,
    pub data_offset: u64,
    pub data_size: u64,
}

pub fn parse_dff(file: &mut (impl Read + Seek)) -> Result<DffInfo> {
    file.seek(SeekFrom::Start(0))?;
    let mut header = [0u8; 12];
    file.read_exact(&mut header)?;
    if &header[0..4] != b"FRM8" || &header[8..12] != b"DSD " {
        bail!("Not a valid DFF (DSDIFF) file");
    }

    let mut dsd_rate = 2822400u32;
    let mut channels = 2u16;
    let mut data_offset = 0u64;
    let mut data_size = 0u64;

    loop {
        let mut chunk_id = [0u8; 4];
        if file.read_exact(&mut chunk_id).is_err() {
            break;
        }
        let chunk_size = file.read_u64::<BigEndian>()?;
        let cur_pos = file.stream_position()?;

        if &chunk_id == b"PROP" {
            let mut prop_type = [0u8; 4];
            file.read_exact(&mut prop_type)?;
            if &prop_type == b"SND " {
                let prop_end = cur_pos + chunk_size;
                while file.stream_position()? + 12 <= prop_end {
                    let mut sub_id = [0u8; 4];
                    file.read_exact(&mut sub_id)?;
                    let sub_size = file.read_u64::<BigEndian>()?;
                    let sub_pos = file.stream_position()?;
                    if &sub_id == b"FS  " {
                        dsd_rate = file.read_u32::<BigEndian>()?;
                    } else if &sub_id == b"CHNL" {
                        channels = file.read_u16::<BigEndian>()?;
                    }
                    file.seek(SeekFrom::Start(sub_pos + sub_size))?;
                }
            }
        } else if &chunk_id == b"DSD " {
            data_offset = cur_pos;
            data_size = chunk_size;
            break;
        }

        file.seek(SeekFrom::Start(cur_pos + chunk_size))?;
    }

    if data_offset == 0 {
        bail!("Missing DSD data chunk in DFF");
    }

    Ok(DffInfo {
        dsd_rate,
        channels,
        data_offset,
        data_size,
    })
}

/// Decimate raw DSF bitstream to 24-bit 88.2kHz PCM arrays (Left, Right)
pub fn decimate_dsf_to_pcm(path: &str, start_sec: f64, max_duration_sec: f64) -> Result<(u32, Vec<f64>, Vec<f64>)> {
    let mut file = File::open(path)?;
    let info = parse_dsf(&mut file)?;

    let block_size = info.block_size;
    let block_pair_size = block_size * 2;
    let samples_per_block = block_size * 8;
    let decimate_ratio = 32usize;
    let out_samples_per_block = samples_per_block / decimate_ratio; // 1024 samples

    let total_blocks = info.sample_count as usize / samples_per_block;
    let start_block = (total_blocks.saturating_sub(1)).min(((start_sec * info.dsd_rate as f64) / samples_per_block as f64).floor() as usize);
    let blocks_to_process = (total_blocks - start_block).min(((max_duration_sec * info.dsd_rate as f64) / samples_per_block as f64).ceil() as usize);

    let total_out_frames = blocks_to_process * out_samples_per_block;
    let mut left = Vec::with_capacity(total_out_frames);
    let mut right = Vec::with_capacity(total_out_frames);

    let mut block_pair = vec![0u8; block_pair_size];

    for b in 0..blocks_to_process {
        let file_pos = info.data_offset + ((start_block + b) * block_pair_size) as u64;
        file.seek(SeekFrom::Start(file_pos))?;
        file.read_exact(&mut block_pair)?;

        for s in 0..out_samples_per_block {
            let mut sum_l = 0i32;
            let mut sum_r = 0i32;
            let start_bit = s * decimate_ratio;

            for bit in 0..decimate_ratio {
                let bit_pos = start_bit + bit;
                let byte_idx = bit_pos / 8;
                let bit_shift = bit_pos % 8;

                let bit_l = (block_pair[byte_idx] >> bit_shift) & 1;
                sum_l += if bit_l != 0 { 1 } else { -1 };

                let bit_r = (block_pair[block_size + byte_idx] >> bit_shift) & 1;
                sum_r += if bit_r != 0 { 1 } else { -1 };
            }

            let val_l = ((sum_l as f64 / 32.0) * 1.4).clamp(-1.0, 1.0);
            let val_r = ((sum_r as f64 / 32.0) * 1.4).clamp(-1.0, 1.0);

            left.push(val_l);
            right.push(val_r);
        }
    }

    let out_sample_rate = info.dsd_rate / decimate_ratio as u32; // e.g. 2822400 / 32 = 88200
    Ok((out_sample_rate, left, right))
}

/// Stream decimated DSF PCM blocks sequentially with O(1) memory and cancellation support.
pub fn stream_dsf_pcm<F>(path: &str, on_chunk: F) -> Result<u32>
where
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    let file = File::open(path)?;
    stream_dsf_pcm_reader(file, on_chunk)
}

pub fn stream_dsf_pcm_reader<R, F>(mut file: R, mut on_chunk: F) -> Result<u32>
where
    R: Read + Seek,
    F: FnMut(u32, &[f64], &[f64]) -> bool,
{
    let info = parse_dsf(&mut file)?;

    let block_size = info.block_size;
    let block_pair_size = block_size * 2;
    let samples_per_block = block_size * 8;
    let decimate_ratio = 32usize;
    let out_samples_per_block = samples_per_block / decimate_ratio;
    let total_blocks = info.sample_count as usize / samples_per_block;
    let out_sample_rate = info.dsd_rate / decimate_ratio as u32;

    file.seek(SeekFrom::Start(info.data_offset))?;
    let mut block_pair = vec![0u8; block_pair_size];
    let mut left = Vec::with_capacity(out_samples_per_block);
    let mut right = Vec::with_capacity(out_samples_per_block);

    for _ in 0..total_blocks {
        if file.read_exact(&mut block_pair).is_err() {
            break;
        }
        left.clear();
        right.clear();
        for s in 0..out_samples_per_block {
            let mut sum_l = 0i32;
            let mut sum_r = 0i32;
            let start_bit = s * decimate_ratio;
            for bit in 0..decimate_ratio {
                let bit_pos = start_bit + bit;
                let byte_idx = bit_pos / 8;
                let bit_shift = bit_pos % 8;
                let bit_l = (block_pair[byte_idx] >> bit_shift) & 1;
                sum_l += if bit_l != 0 { 1 } else { -1 };
                let bit_r = (block_pair[block_size + byte_idx] >> bit_shift) & 1;
                sum_r += if bit_r != 0 { 1 } else { -1 };
            }
            left.push(((sum_l as f64 / 32.0) * 1.4).clamp(-1.0, 1.0));
            right.push(((sum_r as f64 / 32.0) * 1.4).clamp(-1.0, 1.0));
        }
        if !left.is_empty() && !on_chunk(out_sample_rate, &left, &right) {
            break;
        }
    }

    Ok(out_sample_rate)
}

/// Pack a pair of planar DSF channel blocks into DoP v1.1 24-bit stereo PCM frames (`6 bytes/frame`).
/// Returns the number of DoP frames written.
pub fn pack_dsd_pair_to_dop_frames(
    left_block: &[u8],
    right_block: &[u8],
    lsb_first: bool,
    start_frame_idx: usize,
    max_frames: usize,
    out: &mut Vec<u8>,
) -> usize {
    let pair_count = (left_block.len().min(right_block.len()) / 2).min(max_frames);
    let mut written = 0usize;
    for k in 0..pair_count {
        let marker = if (start_frame_idx + written) % 2 == 0 {
            0x05u8
        } else {
            0xFAu8
        };
        let l0 = left_block[k * 2];
        let l1 = left_block[k * 2 + 1];
        let r0 = right_block[k * 2];
        let r1 = right_block[k * 2 + 1];
        if lsb_first {
            out.push(l1.reverse_bits());
            out.push(l0.reverse_bits());
            out.push(marker);
            out.push(r1.reverse_bits());
            out.push(r0.reverse_bits());
            out.push(marker);
        } else {
            out.push(l1);
            out.push(l0);
            out.push(marker);
            out.push(r1);
            out.push(r0);
            out.push(marker);
        }
        written += 1;
    }
    written
}

/// Build a bit-exact DoP v1.1 (176.4 kHz / 24-bit stereo WAV) stream directly from a native
/// stereo DSD64 (2.8224 MHz) `.dsf` file without PCM decimation or re-modulation.
pub fn build_native_dsf_dop64_wav(path: &str, start_sec: f64) -> Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let info = parse_dsf(&mut file)?;
    if info.channels != 2 {
        bail!("Native DSF DoP64 requires stereo (2 channels), got {}", info.channels);
    }
    if info.dsd_rate != 2_822_400 {
        bail!("Native DSF DoP64 requires DSD64 (2822400 Hz), got {} Hz", info.dsd_rate);
    }
    if info.block_size < 2 || info.block_size % 2 != 0 {
        bail!("Unsupported DSF block_size for DoP packing: {}", info.block_size);
    }

    let carrier_rate: u32 = 176_400;
    let lsb_first = info.bits_per_sample != 8;
    let block_size = info.block_size;
    let block_pair_size = block_size * 2;
    let frames_per_block = block_size / 2;
    let total_file_blocks = (info.data_size as usize) / block_pair_size;
    let total_valid_frames = ((info.sample_count as usize) + 15) / 16;
    let start_frame_abs = ((start_sec.max(0.0) * carrier_rate as f64).round() as usize)
        .min(total_valid_frames);
    let out_frames = total_valid_frames.saturating_sub(start_frame_abs);
    if out_frames == 0 {
        bail!("No DSD64 frames remaining after start_sec={}", start_sec);
    }

    let pcm_data_size = out_frames as u64 * 6;
    let total_wav_bytes = 44 + pcm_data_size;
    let mut out = Vec::with_capacity(total_wav_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + pcm_data_size) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&carrier_rate.to_le_bytes());
    out.extend_from_slice(&(carrier_rate * 6).to_le_bytes());
    out.extend_from_slice(&6u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm_data_size as u32).to_le_bytes());

    let start_block = start_frame_abs / frames_per_block;
    let first_block_skip_frames = start_frame_abs % frames_per_block;
    file.seek(SeekFrom::Start(
        info.data_offset + (start_block as u64) * (block_pair_size as u64),
    ))?;

    let mut block_pair = vec![0u8; block_pair_size];
    let mut written_frames = 0usize;
    for b in start_block..total_file_blocks {
        if written_frames >= out_frames {
            break;
        }
        if file.read_exact(&mut block_pair).is_err() {
            break;
        }
        let skip_bytes = if b == start_block {
            first_block_skip_frames * 2
        } else {
            0
        };
        let remaining = out_frames - written_frames;
        let l_slice = &block_pair[skip_bytes..block_size];
        let r_slice = &block_pair[block_size + skip_bytes..block_pair_size];
        written_frames += pack_dsd_pair_to_dop_frames(
            l_slice,
            r_slice,
            lsb_first,
            written_frames,
            remaining,
            &mut out,
        );
    }

    // Pad any short tail with DSD silence (0x69) if file truncated before declared sample_count
    while written_frames < out_frames {
        let marker = if written_frames % 2 == 0 { 0x05u8 } else { 0xFAu8 };
        out.extend_from_slice(&[0x96, 0x96, marker, 0x96, 0x96, marker]);
        written_frames += 1;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_native_dsf_dop64_wav_bit_exact() {
        let tmp = std::env::temp_dir().join(format!("roo_native_dop64_{}.dsf", std::process::id()));
        let block_size = 4096usize;
        let sample_count = 32768u64; // 1 block = 2048 DoP frames
        let total_size = 92u64 + (block_size as u64 * 2);

        let mut dsf = Vec::with_capacity(total_size as usize);
        // DSD chunk (28 bytes)
        dsf.extend_from_slice(b"DSD ");
        dsf.extend_from_slice(&28u64.to_le_bytes());
        dsf.extend_from_slice(&total_size.to_le_bytes());
        dsf.extend_from_slice(&0u64.to_le_bytes());
        // fmt chunk (52 bytes)
        dsf.extend_from_slice(b"fmt ");
        dsf.extend_from_slice(&52u64.to_le_bytes());
        dsf.extend_from_slice(&1u32.to_le_bytes()); // format version
        dsf.extend_from_slice(&0u32.to_le_bytes()); // format id (DSD raw)
        dsf.extend_from_slice(&2u32.to_le_bytes()); // channel type (stereo)
        dsf.extend_from_slice(&2u32.to_le_bytes()); // channels
        dsf.extend_from_slice(&2_822_400u32.to_le_bytes()); // DSD64 rate
        dsf.extend_from_slice(&1u32.to_le_bytes()); // bits_per_sample = 1 (LSB-first)
        dsf.extend_from_slice(&sample_count.to_le_bytes());
        dsf.extend_from_slice(&(block_size as u32).to_le_bytes());
        dsf.extend_from_slice(&0u32.to_le_bytes());
        // data chunk (12 + 8192 bytes)
        dsf.extend_from_slice(b"data");
        dsf.extend_from_slice(&((12 + block_size * 2) as u64).to_le_bytes());
        let mut left = vec![0x69u8; block_size];
        let mut right = vec![0x69u8; block_size];
        // Distinctive first frame bytes (LSB-first): l0=0x81 -> rev=0x81, l1=0x0F -> rev=0xF0
        left[0] = 0x81;
        left[1] = 0x0F;
        right[0] = 0xA0;
        right[1] = 0x03;
        dsf.extend_from_slice(&left);
        dsf.extend_from_slice(&right);
        std::fs::write(&tmp, &dsf).unwrap();

        let wav = build_native_dsf_dop64_wav(&tmp.to_string_lossy(), 0.0).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(LittleEndian::read_u32(&wav[24..28]), 176_400);
        assert_eq!(LittleEndian::read_u16(&wav[34..36]), 24);
        assert_eq!(wav.len(), 44 + 2048 * 6);

        // Frame 0 (marker 0x05): Left = [rev(l1), rev(l0), 0x05], Right = [rev(r1), rev(r0), 0x05]
        assert_eq!(&wav[44..50], &[0xF0, 0x81, 0x05, 0xC0, 0x05, 0x05]);
        // Frame 1 (marker 0xFA)
        assert_eq!(wav[52], 0xFA);
        assert_eq!(wav[55], 0xFA);

        let _ = std::fs::remove_file(&tmp);
    }
}
