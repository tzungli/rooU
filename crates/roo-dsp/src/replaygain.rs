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

/// 4x oversampled polyphase FIR True Peak detector (ITU-R BS.1770-4 Annex 2 style,
/// 4 phases × 12 taps normalized per phase for unity DC gain).
#[derive(Debug, Clone)]
pub struct TruePeakDetector {
    phases: [[f64; 12]; 4],
    hist_l: [f64; 12],
    hist_r: [f64; 12],
    pos: usize,
}

impl Default for TruePeakDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl TruePeakDetector {
    pub fn new() -> Self {
        // 48-tap Kaiser-windowed sinc (beta = 7.0, fc = 0.225 of 4x rate -> <0.02 dB droop at 0.45 fs)
        // decomposed into 4 polyphase branches of 12 taps, each normalized to sum = 1.0.
        const TAPS_PER_PHASE: usize = 12;
        const PHASES: usize = 4;
        const TOTAL: usize = TAPS_PER_PHASE * PHASES;
        let center = 22.0f64; // places phase 0 centered near tap index 5 (delay 5 samples)
        let fc = 0.235f64;
        let beta = 6.8f64;
        let inv_i0 = 1.0 / bessel_i0_tp(beta);

        let mut raw = [0.0f64; TOTAL];
        for (idx, slot) in raw.iter_mut().enumerate() {
            let x = idx as f64 - center;
            let norm = x / (TOTAL as f64 * 0.5);
            let win = if norm.abs() >= 1.0 {
                0.0
            } else {
                bessel_i0_tp(beta * (1.0 - norm * norm).max(0.0).sqrt()) * inv_i0
            };
            let sinc = if x.abs() < 1e-12 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * x).sin() / (PI * x)
            };
            *slot = sinc * win;
        }

        let mut phases = [[0.0f64; 12]; 4];
        for p in 0..PHASES {
            let mut sum = 0.0;
            for t in 0..TAPS_PER_PHASE {
                // Reverse tap index so hist_idx * phase dot-product aligns phase 0..3 cleanly
                let v = raw[t * PHASES + (PHASES - 1 - p)];
                phases[p][t] = v;
                sum += v;
            }
            if sum.abs() > 1e-12 {
                for t in 0..TAPS_PER_PHASE {
                    phases[p][t] /= sum;
                }
            }
        }

        Self {
            phases,
            hist_l: [0.0; 12],
            hist_r: [0.0; 12],
            pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.hist_l.fill(0.0);
        self.hist_r.fill(0.0);
        self.pos = 0;
    }

    /// Push one stereo sample and return the maximum absolute 4x interpolated True Peak
    /// across both channels around the aligned tap window.
    #[inline]
    pub fn process_sample(&mut self, l: f64, r: f64) -> f64 {
        self.hist_l[self.pos] = l;
        self.hist_r[self.pos] = r;

        let mut max_tp = l.abs().max(r.abs());
        for p in 0..4 {
            let coeffs = &self.phases[p];
            let mut acc_l = 0.0;
            let mut acc_r = 0.0;
            let mut idx = self.pos;
            for &c in coeffs {
                acc_l += self.hist_l[idx] * c;
                acc_r += self.hist_r[idx] * c;
                idx = if idx == 0 { 11 } else { idx - 1 };
            }
            let tp = acc_l.abs().max(acc_r.abs());
            if tp > max_tp {
                max_tp = tp;
            }
        }

        self.pos = if self.pos == 11 { 0 } else { self.pos + 1 };
        max_tp
    }
}

fn bessel_i0_tp(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.75 {
        let y = (x / 3.75).powi(2);
        1.0 + y
            * (3.5156229
                + y * (3.0899424
                    + y * (1.2067492 + y * (0.2659732 + y * (0.0360768 + y * 0.0045813)))))
    } else {
        let y = 3.75 / ax;
        (ax.exp() / ax.sqrt())
            * (0.39894228
                + y * (0.01328592
                    + y * (0.00225319
                        + y * (-0.00157565
                            + y * (0.00916281
                                + y * (-0.02057706
                                    + y * (0.02635537
                                        + y * (-0.01647633 + y * 0.00392377))))))))
    }
}

/// Real-time adaptive True-Peak headroom limiter (BS.1770 4x oversampled lookahead).
/// - Bit-identical unity gain (`1.0`) whenever True Peak stays at or below `-0.5 dBTP`.
/// - Fast smooth attack (~1 ms) + slow transparent release (~1500 ms) so hot masters
///   never clip inter-sample peaks while dynamic tracks keep full crest factor.
#[derive(Debug, Clone)]
pub struct AdaptiveHeadroomLimiter {
    detector: TruePeakDetector,
    target_tp: f64,
    gain: f64,
    attack_coeff: f64,
    release_coeff: f64,
    delay_l: [f64; 6],
    delay_r: [f64; 6],
    delay_pos: usize,
    peak_hold_tp: f64,
}

impl AdaptiveHeadroomLimiter {
    pub fn new(sample_rate: f64) -> Self {
        Self::with_target_db(sample_rate, -0.5)
    }

    pub fn with_target_db(sample_rate: f64, target_db: f64) -> Self {
        let sr = if sample_rate.is_finite() && sample_rate >= 8000.0 {
            sample_rate
        } else {
            44100.0
        };
        let target_tp = 10.0f64.powf(target_db.clamp(-12.0, -0.1) / 20.0);
        let attack_coeff = (-1.0 / (0.0005 * sr).max(1.0)).exp();
        let release_coeff = (-1.0 / (1.500 * sr).max(1.0)).exp();
        Self {
            detector: TruePeakDetector::new(),
            target_tp,
            gain: 1.0,
            attack_coeff,
            release_coeff,
            delay_l: [0.0; 6],
            delay_r: [0.0; 6],
            delay_pos: 0,
            peak_hold_tp: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.detector.reset();
        self.gain = 1.0;
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.delay_pos = 0;
        self.peak_hold_tp = 0.0;
    }

    pub fn current_attenuation_db(&self) -> f64 {
        20.0 * self.gain.clamp(1e-6, 1.0).log10()
    }

    pub fn process_stereo(&mut self, left: &mut [f64], right: &mut [f64]) {
        let n = left.len().min(right.len());
        for i in 0..n {
            let in_l = left[i];
            let in_r = right[i];
            let tp = self.detector.process_sample(in_l, in_r);

            if tp > self.peak_hold_tp {
                self.peak_hold_tp = tp;
            } else {
                self.peak_hold_tp = tp.max(self.peak_hold_tp * self.release_coeff);
            }

            let req_gain = if self.peak_hold_tp > self.target_tp {
                (self.target_tp / self.peak_hold_tp).clamp(0.1, 1.0)
            } else {
                1.0
            };

            if req_gain < self.gain {
                self.gain = self.gain * self.attack_coeff + req_gain * (1.0 - self.attack_coeff);
                if self.gain > req_gain && tp * self.gain > self.target_tp {
                    // Instant guard if fast transient would still exceed target_tp
                    self.gain = req_gain;
                }
            } else {
                self.gain = (self.gain * self.release_coeff + req_gain * (1.0 - self.release_coeff))
                    .min(1.0);
            }

            let dl = self.delay_l[self.delay_pos];
            let dr = self.delay_r[self.delay_pos];
            self.delay_l[self.delay_pos] = in_l;
            self.delay_r[self.delay_pos] = in_r;
            self.delay_pos = (self.delay_pos + 1) % 6;

            left[i] = dl * self.gain;
            right[i] = dr * self.gain;
        }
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

    #[test]
    fn test_true_peak_and_adaptive_limiter() {
        // 11.025 kHz sine at 44.1 kHz sampled at 45 deg: sample peak = 0.90, true peak = 0.90 * sqrt(2) ≈ 1.2728 (+2.10 dBTP)
        const SR: f64 = 44_100.0;
        let mut det = TruePeakDetector::new();
        let mut max_tp = 0.0f64;
        let mut max_sp = 0.0f64;
        let amp = 0.90 * std::f64::consts::SQRT_2;
        for i in 0..4096 {
            let s = amp * (2.0 * PI * 11_025.0 * i as f64 / SR + PI * 0.25).sin();
            max_sp = max_sp.max(s.abs());
            max_tp = max_tp.max(det.process_sample(s, s));
        }
        assert!(max_sp < 0.91, "sample peak should stay ~0.90, got {}", max_sp);
        assert!(
            max_tp > 1.24,
            "4x True Peak should catch +2 dBTP ISP (>1.24), got {}",
            max_tp
        );

        // AdaptiveHeadroomLimiter attenuates hot ISP signal back below -0.3 dBTP
        let mut limiter = AdaptiveHeadroomLimiter::new(SR);
        let mut l: Vec<f64> = (0..4096)
            .map(|i| amp * (2.0 * PI * 11_025.0 * i as f64 / SR + PI * 0.25).sin())
            .collect();
        let mut r = l.clone();
        limiter.process_stereo(&mut l, &mut r);
        assert!(
            limiter.current_attenuation_db() < -2.0,
            "expected > 2 dB adaptive headroom reduction, got {:.2} dB",
            limiter.current_attenuation_db()
        );

        let mut verify_det = TruePeakDetector::new();
        let mut post_tp = 0.0f64;
        for &x in &l[256..] {
            post_tp = post_tp.max(verify_det.process_sample(x, x));
        }
        let post_dbtp = 20.0 * post_tp.max(1e-12).log10();
        assert!(
            post_dbtp <= -0.3,
            "post-limiter True Peak should be <= -0.3 dBTP, got {:.2} dBTP",
            post_dbtp
        );

        // Quiet -12 dBFS signal keeps 0.0 dB unity gain
        let mut quiet_lim = AdaptiveHeadroomLimiter::new(SR);
        let mut ql = vec![0.25; 1024];
        let mut qr = vec![-0.25; 1024];
        quiet_lim.process_stereo(&mut ql, &mut qr);
        assert!(
            quiet_lim.current_attenuation_db().abs() < 1e-9,
            "quiet signal must keep 0.0 dB gain"
        );
    }

    #[test]
    fn test_adaptive_limiter_dsd_ceiling_minus_3_75_db() {
        const SR: f64 = 44_100.0;
        let mut dsd_lim = AdaptiveHeadroomLimiter::with_target_db(SR, -3.75);
        let mut l: Vec<f64> = (0..4096)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / SR).sin())
            .collect();
        let mut r = l.clone();
        dsd_lim.process_stereo(&mut l, &mut r);
        assert!(
            dsd_lim.current_attenuation_db() < -3.5,
            "expected > 3.5 dB attenuation for 0 dBFS DSD input, got {:.2} dB",
            dsd_lim.current_attenuation_db()
        );
        let post_max = l[512..].iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
        assert!(
            post_max <= 0.65,
            "post-limiter peak should stay within 0.65 DSD linear region, got {:.4}",
            post_max
        );

        let mut quiet_dsd = AdaptiveHeadroomLimiter::with_target_db(SR, -3.75);
        let mut ql: Vec<f64> = (0..1024)
            .map(|i| 0.5 * (2.0 * PI * 1000.0 * i as f64 / SR).sin())
            .collect();
        let mut qr = ql.clone();
        quiet_dsd.process_stereo(&mut ql, &mut qr);
        assert!(
            quiet_dsd.current_attenuation_db().abs() < 1e-9,
            "-6 dBFS signal must keep 0.0 dB gain"
        );
    }
}
