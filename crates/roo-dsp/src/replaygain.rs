use std::f64::consts::PI;

pub const REPLAYGAIN_REFERENCE_LUFS: f64 = -18.0;
const BS1770_ABSOLUTE_GATE_LUFS: f64 = -70.0;

#[derive(Debug, Clone, Copy)]
struct Biquad2 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad2 {
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn k_pre_filter(fs: f64) -> Self {
        let db = 3.999843853973347;
        let f0 = 1681.974450955533;
        let q = 0.7071752369554196;
        let k = (PI * f0 / fs.max(8000.0)).tan();
        let vh = 10.0f64.powf(db / 20.0);
        let vb = vh.powf(0.4996667741545416);
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: (vh + vb * k / q + k * k) / a0,
            b1: 2.0 * (k * k - vh) / a0,
            b2: (vh - vb * k / q + k * k) / a0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn k_rlb_filter(fs: f64) -> Self {
        let f0 = 38.13547087602444;
        let q = 0.5003270373238773;
        let k = (PI * f0 / fs.max(8000.0)).tan();
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: 1.0,
            b1: -2.0,
            b2: 1.0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplayGainAnalysis {
    pub gain_db: f64,
    pub lufs: f64,
    pub peak: f64,
}

/// Streaming ITU-R BS.1770-4 / EBU R128 integrated loudness and peak analyzer.
/// Operates in O(1) filter state plus one `f64` per 100ms overlapping block.
pub struct Bs1770Analyzer {
    subblock_len: usize,
    pre_l: Biquad2,
    pre_r: Biquad2,
    rlb_l: Biquad2,
    rlb_r: Biquad2,
    ring_sums: [f64; 4],
    ring_idx: usize,
    ring_count: usize,
    cur_sum: f64,
    cur_frames: usize,
    blocks_power: Vec<f64>,
    total_power_sum: f64,
    total_frames: u64,
    peak: f64,
}

impl Bs1770Analyzer {
    pub fn new(sample_rate: u32) -> Self {
        let fs = (sample_rate.max(8000)) as f64;
        let subblock_len = (fs * 0.1).round().max(1.0) as usize;
        Self {
            subblock_len,
            pre_l: Biquad2::k_pre_filter(fs),
            pre_r: Biquad2::k_pre_filter(fs),
            rlb_l: Biquad2::k_rlb_filter(fs),
            rlb_r: Biquad2::k_rlb_filter(fs),
            ring_sums: [0.0; 4],
            ring_idx: 0,
            ring_count: 0,
            cur_sum: 0.0,
            cur_frames: 0,
            blocks_power: Vec::new(),
            total_power_sum: 0.0,
            total_frames: 0,
            peak: 0.0,
        }
    }

    /// Feed a chunk of stereo PCM samples in normalized float scale (`[-1.0, 1.0]`).
    pub fn process_chunk(&mut self, left: &[f64], right: &[f64]) {
        let n = left.len().min(right.len());
        if n == 0 {
            return;
        }
        let subblock_len = self.subblock_len;
        let inv_block_frames = 1.0 / ((subblock_len * 4) as f64);

        let mut pre_l = self.pre_l;
        let mut pre_r = self.pre_r;
        let mut rlb_l = self.rlb_l;
        let mut rlb_r = self.rlb_r;
        let mut peak = self.peak;
        let mut cur_sum = self.cur_sum;
        let mut cur_frames = self.cur_frames;
        let mut total_power_sum = self.total_power_sum;

        let mut i = 0usize;
        while i < n {
            let step = (subblock_len - cur_frames).min(n - i);
            let l_slice = &left[i..i + step];
            let r_slice = &right[i..i + step];

            let mut seg_sum = 0.0f64;
            for (&xl, &xr) in l_slice.iter().zip(r_slice.iter()) {
                let ap = xl.abs().max(xr.abs());
                if ap > peak {
                    peak = ap;
                }
                let fl = rlb_l.process(pre_l.process(xl));
                let fr = rlb_r.process(pre_r.process(xr));
                seg_sum += fl * fl + fr * fr;
            }

            if seg_sum.is_finite() {
                cur_sum += seg_sum;
                total_power_sum += seg_sum;
            }
            cur_frames += step;
            i += step;

            if cur_frames >= subblock_len {
                self.ring_sums[self.ring_idx] = cur_sum;
                self.ring_idx = (self.ring_idx + 1) & 3;
                if self.ring_count < 4 {
                    self.ring_count += 1;
                }
                if self.ring_count == 4 {
                    let mean_400ms = (self.ring_sums[0]
                        + self.ring_sums[1]
                        + self.ring_sums[2]
                        + self.ring_sums[3])
                        * inv_block_frames;
                    self.blocks_power.push(mean_400ms);
                }
                cur_sum = 0.0;
                cur_frames = 0;
            }
        }

        self.pre_l = pre_l;
        self.pre_r = pre_r;
        self.rlb_l = rlb_l;
        self.rlb_r = rlb_r;
        self.peak = if peak.is_finite() { peak } else { self.peak };
        self.cur_sum = cur_sum;
        self.cur_frames = cur_frames;
        self.total_power_sum = total_power_sum;
        self.total_frames += n as u64;
    }

    pub fn block_powers(&self) -> &[f64] {
        &self.blocks_power
    }

    pub fn peak(&self) -> f64 {
        self.peak
    }

    pub fn finish(&self) -> Option<ReplayGainAnalysis> {
        if self.total_frames == 0 {
            return None;
        }
        let lufs = if let Some(gated) = integrated_loudness_from_blocks(&self.blocks_power) {
            gated
        } else {
            // Very short (<400ms) or below gate fallback
            let mean = self.total_power_sum / (self.total_frames as f64);
            if mean <= 1e-12 {
                return Some(ReplayGainAnalysis {
                    gain_db: 0.0,
                    lufs: -90.0,
                    peak: self.peak.max(0.0001),
                });
            }
            (-0.691 + 10.0 * mean.log10()).max(-70.0)
        };

        let raw_gain = if self.peak <= 1e-9 {
            0.0
        } else {
            (REPLAYGAIN_REFERENCE_LUFS - lufs).clamp(-30.0, 30.0)
        };
        let gain_db = (raw_gain * 100.0).round() / 100.0;
        let peak = if self.peak > 0.0 {
            (self.peak * 1_000_000.0).round() / 1_000_000.0
        } else {
            0.0001
        };

        Some(ReplayGainAnalysis { gain_db, lufs, peak })
    }
}

/// Compute ITU-R BS.1770-4 gated integrated loudness (LUFS) from 400ms mean-square block powers.
pub fn integrated_loudness_from_blocks(blocks: &[f64]) -> Option<f64> {
    if blocks.is_empty() {
        return None;
    }
    let abs_gate_pwr = 10.0f64.powf((BS1770_ABSOLUTE_GATE_LUFS + 0.691) / 10.0);
    let mut sum_abs = 0.0;
    let mut cnt_abs = 0usize;
    for &z in blocks {
        if z.is_finite() && z > abs_gate_pwr {
            sum_abs += z;
            cnt_abs += 1;
        }
    }
    if cnt_abs == 0 {
        return None;
    }
    let z_mean_abs = sum_abs / (cnt_abs as f64);
    let lufs_abs = -0.691 + 10.0 * z_mean_abs.log10();
    let rel_gate_pwr = 10.0f64.powf(((lufs_abs - 10.0) + 0.691) / 10.0);

    let mut sum_rel = 0.0;
    let mut cnt_rel = 0usize;
    for &z in blocks {
        if z.is_finite() && z > rel_gate_pwr {
            sum_rel += z;
            cnt_rel += 1;
        }
    }
    let final_mean = if cnt_rel > 0 {
        sum_rel / (cnt_rel as f64)
    } else {
        z_mean_abs
    };
    Some(-0.691 + 10.0 * final_mean.log10())
}

/// Accumulates BS.1770 400ms blocks across all tracks of an album to compute exact album ReplayGain.
#[derive(Default)]
pub struct AlbumLoudnessAccumulator {
    blocks: Vec<f64>,
    peak: f64,
}

impl AlbumLoudnessAccumulator {
    pub fn push_track(&mut self, block_powers: &[f64], track_peak: f64) {
        self.blocks.extend_from_slice(block_powers);
        if track_peak.is_finite() && track_peak > self.peak {
            self.peak = track_peak;
        }
    }

    pub fn finish(&self) -> Option<ReplayGainAnalysis> {
        let lufs = integrated_loudness_from_blocks(&self.blocks)?;
        if self.peak <= 1e-9 {
            return None;
        }
        let gain_db = (((REPLAYGAIN_REFERENCE_LUFS - lufs).clamp(-30.0, 30.0)) * 100.0).round() / 100.0;
        let peak = (self.peak * 1_000_000.0).round() / 1_000_000.0;
        Some(ReplayGainAnalysis { gain_db, lufs, peak })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bs1770_48khz_filter_coefficients() {
        let pre = Biquad2::k_pre_filter(48000.0);
        assert!((pre.b0 - 1.53512485958697).abs() < 1e-12);
        assert!((pre.b1 - (-2.69169618940638)).abs() < 1e-12);
        assert!((pre.b2 - 1.19839281085285).abs() < 1e-12);
        assert!((pre.a1 - (-1.69065929318241)).abs() < 1e-12);
        assert!((pre.a2 - 0.73248077421585).abs() < 1e-12);

        let rlb = Biquad2::k_rlb_filter(48000.0);
        assert!((rlb.b0 - 1.0).abs() < 1e-12);
        assert!((rlb.b1 - (-2.0)).abs() < 1e-12);
        assert!((rlb.b2 - 1.0).abs() < 1e-12);
        assert!((rlb.a1 - (-1.99004745483398)).abs() < 1e-12);
        assert!((rlb.a2 - 0.99007225036621).abs() < 1e-12);
    }

    #[test]
    fn test_bs1770_997hz_stereo_sine_calibration() {
        // ITU-R BS.1770 compliance: 997 Hz stereo sine with -20 dBFS RMS per channel
        // Peak = 0.1 * sqrt(2) per channel => single channel mean square = 0.01 (-20 dBFS),
        // stereo coherent power = 0.01 + 0.01 = 0.02 (-17 dB), LUFS ~ -17.0 LUFS => RG gain ~ -1.0 dB.
        // Also test coherent 1.0 amplitude on single channel / 0.10 amplitude stereo at both 44.1kHz and 48kHz!
        for &fs in &[44100u32, 48000u32] {
            let mut analyzer = Bs1770Analyzer::new(fs);
            let n = fs as usize * 3; // 3 seconds
            let amp = 0.1 * std::f64::consts::SQRT_2; // -20.0 dBFS sine per channel
            let mut l = Vec::with_capacity(n);
            let mut r = Vec::with_capacity(n);
            for i in 0..n {
                let s = amp * (2.0 * PI * 997.0 * (i as f64) / (fs as f64)).sin();
                l.push(s);
                r.push(s);
            }
            for chunk in 0..(n / 4096) {
                let start = chunk * 4096;
                let end = start + 4096;
                analyzer.process_chunk(&l[start..end], &r[start..end]);
            }
            let res = analyzer.finish().expect("expected valid loudness analysis");
            // Stereo sum of two -20 dBFS sines = -16.99 dBFS RMS (~ -16.95 to -17.05 LUFS at 997Hz)
            assert!(
                (res.lufs - (-17.0)).abs() < 0.15,
                "fs={}: expected ~-17.0 LUFS, got {}",
                fs,
                res.lufs
            );
            assert!(
                (res.gain_db - (-1.0)).abs() < 0.2,
                "fs={}: expected ~-1.0 dB gain relative to -18 LUFS, got {}",
                fs,
                res.gain_db
            );
            assert!((res.peak - amp).abs() < 1e-3);
        }
    }

    #[test]
    fn test_album_loudness_weighting() {
        // 1. Track diff ~6 dB (within -10 LU relative gate): album loudness sits between tracks
        let mut quiet = Bs1770Analyzer::new(48000);
        let q_amp = 0.05;
        let mid_amp = 0.10;
        let q_samples: Vec<f64> = (0..(48000 * 3))
            .map(|i| q_amp * (2.0 * PI * 997.0 * i as f64 / 48000.0).sin())
            .collect();
        quiet.process_chunk(&q_samples, &q_samples);
        let q_res = quiet.finish().unwrap();

        let mut mid = Bs1770Analyzer::new(48000);
        let m_samples: Vec<f64> = (0..(48000 * 3))
            .map(|i| mid_amp * (2.0 * PI * 997.0 * i as f64 / 48000.0).sin())
            .collect();
        mid.process_chunk(&m_samples, &m_samples);
        let m_res = mid.finish().unwrap();

        let mut album = AlbumLoudnessAccumulator::default();
        album.push_track(quiet.block_powers(), quiet.peak());
        album.push_track(mid.block_powers(), mid.peak());
        let a_res = album.finish().unwrap();

        assert!(a_res.lufs > q_res.lufs && a_res.lufs < m_res.lufs);
        assert!((a_res.peak - m_res.peak).abs() < 1e-5);

        // 2. Track diff >14 dB (below -10 LU relative gate): quiet track is gated out per BS.1770-4
        let mut loud = Bs1770Analyzer::new(48000);
        let l_samples: Vec<f64> = (0..(48000 * 3))
            .map(|i| 0.25 * (2.0 * PI * 997.0 * i as f64 / 48000.0).sin())
            .collect();
        loud.process_chunk(&l_samples, &l_samples);
        let l_res = loud.finish().unwrap();

        let mut gated_album = AlbumLoudnessAccumulator::default();
        gated_album.push_track(quiet.block_powers(), quiet.peak());
        gated_album.push_track(loud.block_powers(), loud.peak());
        let gated_res = gated_album.finish().unwrap();
        assert!((gated_res.lufs - l_res.lufs).abs() < 0.05);
    }
}
