//! Quantization Dither & Noise Shaping Subsystem
//!
//! Provides mathematically rigorous, audiophile-grade quantization dither and noise shaping
//! for both high-precision PCM wordlength reduction (64-bit float -> 24-bit / 16-bit) and
//! 1-bit DSD Delta-Sigma modulation:
//!
//! 1. **TPDF (Triangular Probability Density Function)**:
//!    Formed by the difference of two independent uniform random variables (2 LSB peak-to-peak).
//!    Conforms to Lipshitz & Vanderkooy's Theorem: completely decorrelates both the first and
//!    second moments of quantization error from the input audio signal, eliminating harmonic
//!    distortion, intermodulation spurs, and signal-dependent noise modulation.
//!
//! 2. **HP-TPDF (High-Pass Filtered TPDF)**:
//!    Applies a differentiating filter H(z) = 1 - z^-1 to the triangular dither sequence.
//!    Shapes dither energy with a +6 dB/octave tilt, depressing noise in the ear's most sensitive
//!    frequency range (100 Hz - 4 kHz) by ~3.5 dB while tilting it towards high frequencies.
//!
//! 3. **Noise Shaped (Shibata / LNS 9-Tap Psychoacoustically Weighted Noise Shaping)**:
//!    Auto-designed 9-tap minimum-phase FIR error-feedback shaper via Terhardt / ISO 226
//!    Absolute Threshold of Hearing weighting and Levinson-Durbin spectral factorization.
//!    At 44.1 / 48 kHz, carves a deep Shibata-grade perceptual notch across 2 - 5 kHz (> 14 dB
//!    attenuation); at high PCM rates (>= 88.2 kHz), suppresses noise across the entire
//!    0 - 20 kHz audible band (> 22 - 35 dB) while pushing energy cleanly into ultrasonics.
//!
//! 4. **Gaussian Dither (Box-Muller Normal Distribution)**:
//!    Generates true unbounded Gaussian noise N(0, sigma^2). Particularly vital for high-order
//!    Delta-Sigma modulators (DSD), completely disrupting internal integrator limit cycles and
//!    idle tones even during digital silence and DC offsets.
//!
//! 5. **None (Bit-Exact Truncation)**:
//!    Pass-through rounding without dither for measurement or bit-perfect testing.

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Quantization Dither Strategy
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DitherType {
    None,
    #[serde(alias = "tpdf")]
    Tpdf,
    #[serde(alias = "hp-tpdf", alias = "hptpdf")]
    HpTpdf,
    #[serde(alias = "shaped", alias = "noise-shaped", alias = "f-weighted", alias = "shibata", alias = "lns")]
    NoiseShaped,
    #[serde(alias = "gauss", alias = "gauss1", alias = "gaussian")]
    Gauss,
}

impl Default for DitherType {
    fn default() -> Self {
        DitherType::Gauss
    }
}

impl DitherType {
    #[allow(non_upper_case_globals)]
    pub const Gauss1: DitherType = DitherType::Gauss;
    #[allow(non_upper_case_globals)]
    pub const Shaped: DitherType = DitherType::NoiseShaped;
    pub const GAUSS1: DitherType = DitherType::Gauss;
    pub const SHAPED: DitherType = DitherType::NoiseShaped;

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_lowercase().trim() {
            "tpdf" => Some(DitherType::Tpdf),
            "hp-tpdf" | "hptpdf" => Some(DitherType::HpTpdf),
            "shaped" | "noise-shaped" | "f-weighted" | "psychoacoustic" | "shibata" | "lns" => {
                Some(DitherType::NoiseShaped)
            }
            "gauss" | "gauss1" | "gaussian" => Some(DitherType::Gauss),
            "none" | "off" => Some(DitherType::None),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            DitherType::Tpdf => "TPDF (標準三角形分佈 - 錄音室無失真線性)",
            DitherType::HpTpdf => "HP-TPDF (高頻加權三角形 - 聽覺感度最佳化)",
            DitherType::NoiseShaped => "Noise-Shaped (Shibata / LNS 9-tap 心理聲學噪聲整形)",
            DitherType::Gauss => "Gauss (高斯溫潤分佈 - 徹底打散極限環與閒置雜音)",
            DitherType::None => "關閉 (None - 直通截斷)",
        }
    }
}

/// Fast, lock-free 64-bit XorShift Pseudo-Random Number Generator
#[inline(always)]
pub fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x8a5cd78963421245;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Uniform floating point in [0, 1) with 53 bits of precision
#[inline(always)]
pub fn rand_u01(state: &mut u64) -> f64 {
    (xorshift64(state) >> 11) as f64 * (1.0 / 9007199254740992.0)
}

/// Uniform floating point in (-1, 1)
#[inline(always)]
pub fn rand_sym(state: &mut u64) -> f64 {
    rand_u01(state) * 2.0 - 1.0
}

pub const NOISE_SHAPER_TAPS: usize = 9;

/// Terhardt (1979) / ISO 226 Absolute Threshold of Hearing approximation in dB SPL.
#[inline]
fn terhardt_ath_db(freq_hz: f64) -> f64 {
    let f_khz = (freq_hz / 1000.0).max(0.02);
    3.64 * f_khz.powf(-0.8) - 6.5 * (-0.6 * (f_khz - 3.3).powi(2)).exp() + 1e-3 * f_khz.powi(4)
}

/// Solves order-9 Yule-Walker Toeplitz system via Levinson-Durbin recursion.
/// Guarantees a strictly minimum-phase prediction-error filter `H(z) = 1 - sum_{k=1}^9 c_k z^-k`
/// whenever `r[0] > 0` and the autocorrelation sequence is positive definite.
fn levinson_durbin_9(r: &[f64; NOISE_SHAPER_TAPS + 1]) -> [f64; NOISE_SHAPER_TAPS] {
    let mut a = [0.0f64; NOISE_SHAPER_TAPS];
    let mut err = r[0];
    if err <= 0.0 || !err.is_finite() {
        return a;
    }

    for i in 0..NOISE_SHAPER_TAPS {
        let mut acc = r[i + 1];
        for j in 0..i {
            acc -= a[j] * r[i - j];
        }
        let k = (acc / err).clamp(-0.999999, 0.999999);
        let mut next = a;
        next[i] = k;
        for j in 0..i {
            next[j] = a[j] - k * a[i - 1 - j];
        }
        a = next;
        err *= 1.0 - k * k;
        if err <= 1e-18 {
            break;
        }
    }
    a
}

/// Evaluates the Noise Transfer Function magnitude response in dB at `freq_hz`:
/// `NTF(e^{j w}) = 1 - sum_{k=1}^9 c_k e^{-j w k}`, `w = 2 * pi * freq_hz / sample_rate`.
pub fn ntf_magnitude_db(
    coeffs: &[f64; NOISE_SHAPER_TAPS],
    freq_hz: f64,
    sample_rate: f64,
) -> f64 {
    let sr = sample_rate.max(8000.0);
    let w = 2.0 * PI * freq_hz / sr;
    let mut re = 1.0;
    let mut im = 0.0;
    for (idx, &c) in coeffs.iter().enumerate() {
        let angle = w * (idx + 1) as f64;
        re -= c * angle.cos();
        im += c * angle.sin();
    }
    let mag_sq = (re * re + im * im).max(1e-24);
    10.0 * mag_sq.log10()
}

/// Designs a sample-rate-adaptive 9-tap Shibata / LNS psychoacoustic noise shaper.
/// Returns error-feedback taps `c[0..9]` such that `NTF(z) = 1 - sum_{k=1}^9 c_k z^-k`
/// is strictly minimum-phase and bounded in total unweighted noise power gain `1 + sum(c_k^2)`.
pub fn design_psychoacoustic_shaper_9tap(sample_rate: f64) -> [f64; NOISE_SHAPER_TAPS] {
    let sr = if sample_rate.is_finite() && sample_rate >= 8000.0 {
        sample_rate
    } else {
        44100.0
    };
    let nyquist = 0.5 * sr;
    const N_BINS: usize = 1024;
    let is_high_rate = sr > 52_000.0;

    let mut weights = [0.0f64; N_BINS];
    for (m, w_slot) in weights.iter_mut().enumerate() {
        let frac = (m as f64 + 0.5) / N_BINS as f64;
        let freq = frac * nyquist;
        let ath_db = terhardt_ath_db(freq);

        let weight = if !is_high_rate {
            // Standard PCM (44.1 / 48 kHz): Shibata-like ATH perceptual notch.
            // Peak sensitivity around 3.3-4 kHz (~ -5 dB ATH) vs high-frequency rolloff.
            let min_ath = -5.0;
            let rel_db = (ath_db - min_ath).clamp(0.0, 42.0);
            // Smooth roll-down above 17.5 kHz so excess noise concentrates cleanly near Nyquist
            let hf_roll = if freq > 17_500.0 {
                let t = ((freq - 17_500.0) / (nyquist - 17_500.0).max(500.0)).clamp(0.0, 1.0);
                (1.0 - t).powi(2) * 0.1 + 1e-4
            } else {
                1.0
            };
            10.0f64.powf(-0.085 * rel_db) * hf_roll
        } else {
            // High-rate PCM (>= 88.2 kHz): LNS-grade wideband 0-20 kHz audible suppression.
            // Keep strong protection across the audible band with gentle ATH focus in 1-6 kHz,
            // smoothly transitioning over 18.5-23.0 kHz into ultrasonic territory.
            let min_ath = -5.0;
            let clamped_ath = if freq <= 20_500.0 {
                (ath_db - min_ath).clamp(0.0, 12.0)
            } else {
                12.0
            };
            let roll_start = 18_500.0;
            let roll_end = 23_000.0;
            let audible_env = if freq <= roll_start {
                1.0
            } else if freq < roll_end {
                let t = (freq - roll_start) / (roll_end - roll_start);
                0.5 * (1.0 + (PI * t).cos())
            } else {
                0.0
            };
            let base = 10.0f64.powf(-0.035 * clamped_ath) * audible_env;
            base + 2e-5
        };
        *w_slot = weight;
    }

    let mut r_raw = [0.0f64; NOISE_SHAPER_TAPS + 1];
    for (m, &w) in weights.iter().enumerate() {
        let theta = PI * (m as f64 + 0.5) / N_BINS as f64;
        for (k, r_k) in r_raw.iter_mut().enumerate() {
            *r_k += w * ((k as f64) * theta).cos();
        }
    }
    let scale = 1.0 / N_BINS as f64;
    for r_k in &mut r_raw {
        *r_k *= scale;
    }

    let target_max_gain = if is_high_rate { 13.5 } else { 9.5 };
    let mut delta = if is_high_rate { 1e-5 } else { 2e-4 };
    let mut best = [0.0f64; NOISE_SHAPER_TAPS];

    for _ in 0..24 {
        let mut r_reg = r_raw;
        r_reg[0] += delta * r_raw[0];
        let coeffs = levinson_durbin_9(&r_reg);
        let noise_gain: f64 = 1.0 + coeffs.iter().map(|c| c * c).sum::<f64>();
        best = coeffs;
        if noise_gain <= target_max_gain {
            break;
        }
        delta *= 1.65;
    }
    best
}

/// Single channel PCM Dither State
#[derive(Debug, Clone)]
pub struct PcmChannelDither {
    pub prng1: u64,
    pub prng2: u64,
    pub prev_tpdf: f64,
    pub err_history: [f64; NOISE_SHAPER_TAPS],
    pub shaper_coeffs: [f64; NOISE_SHAPER_TAPS],
    pub gauss_spare: Option<f64>,
    pub sample_rate: f64,
}

impl PcmChannelDither {
    pub fn new(seed1: u64, seed2: u64) -> Self {
        Self::with_sample_rate(seed1, seed2, 44100.0)
    }

    pub fn with_sample_rate(seed1: u64, seed2: u64, sample_rate: f64) -> Self {
        let sr = if sample_rate > 0.0 { sample_rate } else { 44100.0 };
        Self {
            prng1: if seed1 == 0 { 0x5a17_1932_74a8_b3c1 } else { seed1 },
            prng2: if seed2 == 0 { 0x3f98_2c41_d7e0_95a2 } else { seed2 },
            prev_tpdf: 0.0,
            err_history: [0.0; NOISE_SHAPER_TAPS],
            shaper_coeffs: design_psychoacoustic_shaper_9tap(sr),
            gauss_spare: None,
            sample_rate: sr,
        }
    }

    /// Generate raw dither sample in LSB units (+-1.0 LSB for TPDF)
    #[inline]
    pub fn next_dither_lsb(&mut self, dither: DitherType) -> f64 {
        match dither {
            DitherType::None => 0.0,
            DitherType::Tpdf => {
                // Difference of two independent uniform random variables
                rand_u01(&mut self.prng1) - rand_u01(&mut self.prng2)
            }
            DitherType::HpTpdf => {
                let cur = rand_u01(&mut self.prng1) - rand_u01(&mut self.prng2);
                let hp = cur - self.prev_tpdf;
                self.prev_tpdf = cur;
                hp * 0.5
            }
            DitherType::NoiseShaped => {
                // TPDF base dither for error-feedback loop
                rand_u01(&mut self.prng1) - rand_u01(&mut self.prng2)
            }
            DitherType::Gauss => {
                // Box-Muller transform caching both sin & cos samples (50% fewer transcendental calls)
                if let Some(spare) = self.gauss_spare.take() {
                    return spare;
                }
                let u1 = rand_u01(&mut self.prng1).max(1e-15);
                let u2 = rand_u01(&mut self.prng2);
                let r = (-2.0 * u1.ln()).sqrt() * 0.5;
                let (s, c) = (2.0 * PI * u2).sin_cos();
                self.gauss_spare = Some(r * s);
                r * c
            }
        }
    }

    #[inline(always)]
    fn noise_shaping_feedback(&self) -> f64 {
        let c = &self.shaper_coeffs;
        let e = &self.err_history;
        c[0] * e[0]
            + c[1] * e[1]
            + c[2] * e[2]
            + c[3] * e[3]
            + c[4] * e[4]
            + c[5] * e[5]
            + c[6] * e[6]
            + c[7] * e[7]
            + c[8] * e[8]
    }

    #[inline(always)]
    fn push_shaper_error(&mut self, err: f64) {
        let clamped = err.clamp(-4.0, 4.0);
        let e = &mut self.err_history;
        e[8] = e[7];
        e[7] = e[6];
        e[6] = e[5];
        e[5] = e[4];
        e[4] = e[3];
        e[3] = e[2];
        e[2] = e[1];
        e[1] = e[0];
        e[0] = clamped;
    }

    /// Transparent Inter-Sample Peak (ISP) soft-knee protection:
    /// Bit-identical linear pass-through for `|x| <= 0.985` (-0.13 dBFS);
    /// smoothly compresses transient overs above 0.985 towards ±1.0 via `tanh`
    /// to prevent digital hard-clipping after high-order oversampling reconstruction.
    #[inline(always)]
    pub fn soft_clip_isp(x: f64) -> f64 {
        const KNEE: f64 = 0.985;
        const MARGIN: f64 = 1.0 - KNEE;
        let ax = x.abs();
        if ax <= KNEE {
            x
        } else {
            let y = KNEE + MARGIN * ((ax - KNEE) / MARGIN).tanh();
            y.copysign(x)
        }
    }

    #[inline(always)]
    fn quantize_scaled(
        &mut self,
        sample: f64,
        scale: f64,
        min_i: i64,
        max_i: i64,
        dither: DitherType,
    ) -> i64 {
        let clamped = if dither == DitherType::None {
            sample.clamp(-1.0, 1.0)
        } else {
            Self::soft_clip_isp(sample)
        };
        let x = clamped * scale;

        match dither {
            DitherType::None => (x.round() as i64).clamp(min_i, max_i),
            DitherType::Tpdf | DitherType::HpTpdf | DitherType::Gauss => {
                let d = self.next_dither_lsb(dither);
                ((x + d).round() as i64).clamp(min_i, max_i)
            }
            DitherType::NoiseShaped => {
                let feedback = self.noise_shaping_feedback();
                let d = self.next_dither_lsb(DitherType::Tpdf);
                let input_with_fb = x - feedback;
                let target = input_with_fb + d;
                let q = (target.round() as i64).clamp(min_i, max_i);
                let err = (q as f64) - input_with_fb;
                self.push_shaper_error(err);
                q
            }
        }
    }

    /// Quantize a normalized sample [-1.0, 1.0] to 32-bit integer [-2147483648, 2147483647]
    #[inline]
    pub fn quantize_32bit(&mut self, sample: f64, dither: DitherType) -> i32 {
        self.quantize_scaled(
            sample,
            2_147_483_647.0,
            i32::MIN as i64,
            i32::MAX as i64,
            dither,
        ) as i32
    }

    /// Quantize a normalized sample [-1.0, 1.0] to 24-bit integer [-8388608, 8388607]
    #[inline]
    pub fn quantize_24bit(&mut self, sample: f64, dither: DitherType) -> i32 {
        self.quantize_scaled(sample, 8_388_607.0, -8_388_608, 8_388_607, dither) as i32
    }

    /// Quantize a normalized sample [-1.0, 1.0] to 16-bit integer [-32768, 32767]
    #[inline]
    pub fn quantize_16bit(&mut self, sample: f64, dither: DitherType) -> i16 {
        self.quantize_scaled(sample, 32_767.0, -32_768, 32_767, dither) as i16
    }
}

/// Stereo PCM Ditherer Engine
#[derive(Debug, Clone)]
pub struct StereoPcmDitherer {
    pub left: PcmChannelDither,
    pub right: PcmChannelDither,
}

impl Default for StereoPcmDitherer {
    fn default() -> Self {
        Self::with_sample_rate(44100.0)
    }
}

impl StereoPcmDitherer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_sample_rate(sample_rate: f64) -> Self {
        Self {
            left: PcmChannelDither::with_sample_rate(0x1234_5678_9abc_def0, 0xfedc_ba98_7654_3210, sample_rate),
            right: PcmChannelDither::with_sample_rate(0x0123_4567_89ab_cdef, 0x9876_5432_10fe_dcba, sample_rate),
        }
    }

    #[inline]
    pub fn quantize_32bit(&mut self, l: f64, r: f64, dither: DitherType) -> (i32, i32) {
        (
            self.left.quantize_32bit(l, dither),
            self.right.quantize_32bit(r, dither),
        )
    }

    #[inline]
    pub fn quantize_24bit(&mut self, l: f64, r: f64, dither: DitherType) -> (i32, i32) {
        (
            self.left.quantize_24bit(l, dither),
            self.right.quantize_24bit(r, dither),
        )
    }

    #[inline]
    pub fn quantize_16bit(&mut self, l: f64, r: f64, dither: DitherType) -> (i16, i16) {
        (
            self.left.quantize_16bit(l, dither),
            self.right.quantize_16bit(r, dither),
        )
    }
}

/// Single-channel DSD Modulator Ditherer State (allows lock-free parallel L/R modulation)
#[derive(Debug, Clone)]
pub struct DsdChannelDither {
    pub prng1: u64,
    pub prng2: u64,
    pub prev_tpdf: f64,
    pub err_history: [f64; 2],
}

impl DsdChannelDither {
    pub fn new(seed1: u64, seed2: u64) -> Self {
        Self {
            prng1: seed1,
            prng2: seed2,
            prev_tpdf: 0.0,
            err_history: [0.0; 2],
        }
    }

    /// Generate single-channel dither value for 1-bit Delta-Sigma comparator input.
    #[inline(always)]
    pub fn next_dither(&mut self, dither: DitherType) -> f64 {
        const DSD_DITHER_AMP: f64 = 0.0125;
        // Scale factor for 4-way 16-bit CLT Gaussian: (0.0125 * 0.707) / (32768 * sqrt(4/3))
        const GAUSS_CLT_SCALE: f64 = (DSD_DITHER_AMP * 0.707) / 37837.22;

        match dither {
            DitherType::None => 0.0,
            DitherType::Tpdf => {
                (rand_u01(&mut self.prng1) - rand_u01(&mut self.prng2)) * DSD_DITHER_AMP
            }
            DitherType::HpTpdf => {
                let cur = (rand_u01(&mut self.prng1) - rand_u01(&mut self.prng2)) * DSD_DITHER_AMP;
                let hp = cur - self.prev_tpdf;
                self.prev_tpdf = cur;
                hp * 0.5
            }
            DitherType::NoiseShaped => {
                let base = (rand_u01(&mut self.prng1) - rand_u01(&mut self.prng2)) * DSD_DITHER_AMP;
                let d = base - 1.5 * self.err_history[0] + 0.56 * self.err_history[1];
                self.err_history[1] = self.err_history[0];
                self.err_history[0] = base;
                d * 0.5
            }
            DitherType::Gauss => {
                // Ultra-fast 4-way 16-bit Irwin-Hall (CLT) Gaussian approximation from one xorshift64.
                // Eliminates ln/sqrt/sin_cos overhead at 22.58 MHz (DSD512) while completely breaking limit cycles.
                let r = xorshift64(&mut self.prng1);
                let sum = (r as i16 as i32)
                    + ((r >> 16) as i16 as i32)
                    + ((r >> 32) as i16 as i32)
                    + ((r >> 48) as i16 as i32);
                (sum as f64) * GAUSS_CLT_SCALE
            }
        }
    }
}

/// Stereo DSD Modulator Ditherer Engine
///
/// Injects precision dither into 1-bit Delta-Sigma comparator inputs with optimal scaling,
/// breaking up non-linear limit cycles and eliminating audible DC idle tones.
#[derive(Debug, Clone)]
pub struct DsdDitherer {
    pub left: DsdChannelDither,
    pub right: DsdChannelDither,
}

impl Default for DsdDitherer {
    fn default() -> Self {
        Self {
            left: DsdChannelDither::new(0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9),
            right: DsdChannelDither::new(0x94d0_49bb_1331_11eb, 0x673c_9b65_708f_680b),
        }
    }
}

impl DsdDitherer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Generate stereo dither values for 1-bit Delta-Sigma comparator input.
    /// Scaled optimally for 1-bit unit feedback (comparator threshold ~ 0.0).
    #[inline]
    pub fn next_stereo_dither(&mut self, dither: DitherType) -> (f64, f64) {
        (self.left.next_dither(dither), self.right.next_dither(dither))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn avg_ntf_db(coeffs: &[f64; NOISE_SHAPER_TAPS], f_lo: f64, f_hi: f64, sr: f64) -> f64 {
        const STEPS: usize = 64;
        let mut lin_sum = 0.0;
        for i in 0..STEPS {
            let f = f_lo + (f_hi - f_lo) * (i as f64 + 0.5) / STEPS as f64;
            let db = ntf_magnitude_db(coeffs, f, sr);
            lin_sum += 10.0f64.powf(db / 10.0);
        }
        10.0 * (lin_sum / STEPS as f64).log10()
    }

    #[test]
    fn test_shibata_9tap_ntf_44k_and_48k() {
        for sr in [44_100.0, 48_000.0] {
            let c = design_psychoacoustic_shaper_9tap(sr);
            let gain: f64 = 1.0 + c.iter().map(|x| x * x).sum::<f64>();
            let notch_2_5k = avg_ntf_db(&c, 2000.0, 5000.0, sr);
            let notch_3_5k = ntf_magnitude_db(&c, 3500.0, sr);
            eprintln!(
                "[Shibata 9-tap @ {} Hz] gain={:.3}, avg(2-5kHz)={:.2} dB, @3.5kHz={:.2} dB, coeffs={:?}",
                sr, gain, notch_2_5k, notch_3_5k, c
            );
            assert!(
                gain < 12.0,
                "noise power gain too high at {} Hz: {:.3}",
                sr,
                gain
            );
            assert!(
                notch_2_5k <= -14.0,
                "expected 2-5 kHz NTF <= -14 dB at {} Hz, got {:.2} dB",
                sr,
                notch_2_5k
            );
        }
    }

    #[test]
    fn test_lns_9tap_ntf_high_sample_rates() {
        for (sr, max_16k_db, max_20k_db) in [
            (96_000.0, -15.0, -12.0),
            (192_000.0, -24.0, -24.0),
            (384_000.0, -30.0, -30.0),
        ] {
            let c = design_psychoacoustic_shaper_9tap(sr);
            let gain: f64 = 1.0 + c.iter().map(|x| x * x).sum::<f64>();
            let aud_16k = avg_ntf_db(&c, 200.0, 16_000.0, sr);
            let aud_20k = avg_ntf_db(&c, 200.0, 20_000.0, sr);
            eprintln!(
                "[LNS 9-tap @ {} Hz] gain={:.3}, avg(0.2-16kHz)={:.2} dB, avg(0.2-20kHz)={:.2} dB",
                sr, gain, aud_16k, aud_20k
            );
            assert!(
                gain < 16.0,
                "noise power gain too high at {} Hz: {:.3}",
                sr,
                gain
            );
            assert!(
                aud_16k <= max_16k_db,
                "expected 0.2-16 kHz NTF <= {:.1} dB at {} Hz, got {:.2} dB",
                max_16k_db,
                sr,
                aud_16k
            );
            assert!(
                aud_20k <= max_20k_db,
                "expected 0.2-20 kHz NTF <= {:.1} dB at {} Hz, got {:.2} dB",
                max_20k_db,
                sr,
                aud_20k
            );
        }
    }

    #[test]
    fn test_shibata_9tap_empirical_16bit_noise_floor_vs_tpdf() {
        const N: usize = 16_384;
        const SR: f64 = 44_100.0;
        const F_SIG: f64 = 997.0;
        const AMP: f64 = 0.001; // -60 dBFS

        let mut d_tpdf = PcmChannelDither::with_sample_rate(0x1111_2222, 0x3333_4444, SR);
        let mut d_shaped = PcmChannelDither::with_sample_rate(0x1111_2222, 0x3333_4444, SR);

        let mut err_tpdf = vec![0.0f64; N];
        let mut err_shaped = vec![0.0f64; N];

        for n in 0..N {
            let s = AMP * (2.0 * PI * F_SIG * n as f64 / SR).sin();
            let q_tpdf = d_tpdf.quantize_16bit(s, DitherType::Tpdf) as f64 / 32767.0;
            let q_shaped = d_shaped.quantize_16bit(s, DitherType::NoiseShaped) as f64 / 32767.0;
            err_tpdf[n] = q_tpdf - s;
            err_shaped[n] = q_shaped - s;
        }

        // Compare quantization error power in the 2-5 kHz sensitive band via Goertzel/DFT bins
        let bin_lo = (2000.0 * N as f64 / SR).ceil() as usize;
        let bin_hi = (5000.0 * N as f64 / SR).floor() as usize;
        let band_power = |buf: &[f64]| -> f64 {
            let mut p = 0.0;
            for k in bin_lo..=bin_hi {
                let mut re = 0.0;
                let mut im = 0.0;
                let w = 2.0 * PI * k as f64 / N as f64;
                for (n, &x) in buf.iter().enumerate() {
                    let ang = w * n as f64;
                    re += x * ang.cos();
                    im -= x * ang.sin();
                }
                p += re * re + im * im;
            }
            p / (bin_hi - bin_lo + 1) as f64
        };

        let p_tpdf = band_power(&err_tpdf);
        let p_shaped = band_power(&err_shaped);
        let delta_db = 10.0 * (p_tpdf / p_shaped.max(1e-30)).log10();
        eprintln!(
            "[Empirical 16-bit 2-5kHz] TPDF vs Shibata 9-tap reduction = {:.2} dB",
            delta_db
        );
        assert!(
            delta_db >= 12.0,
            "expected >= 12 dB empirical 2-5 kHz noise reduction over TPDF, got {:.2} dB",
            delta_db
        );
    }

    #[test]
    fn test_shibata_9tap_fullscale_stability() {
        for sr in [44_100.0, 192_000.0] {
            let mut ch = PcmChannelDither::with_sample_rate(0x5555, 0xAAAA, sr);
            for n in 0..8192 {
                let sig = 1.05 * (2.0 * PI * 1000.0 * n as f64 / sr).sin();
                let q24 = ch.quantize_24bit(sig, DitherType::NoiseShaped);
                assert!(q24.abs() <= 8_388_607);
                let q16 = ch.quantize_16bit(sig, DitherType::NoiseShaped);
                assert!((q16 as i32).abs() <= 32_768);
            }
            for &h in &ch.err_history {
                assert!(h.is_finite() && h.abs() <= 4.0);
            }
        }
    }

    #[test]
    fn test_quantize_32bit_dither_and_lns9_bounds() {
        let mut ch = PcmChannelDither::with_sample_rate(0x1357_2468, 0x9bdf_ace0, 192_000.0);
        // Verify low-byte precision is actually populated (unlike shifted 24-bit << 8)
        let mut low_byte_nonzero = 0usize;
        for n in 0..4096 {
            let sig = 0.75 * (2.0 * PI * 1000.0 * n as f64 / 192_000.0).sin();
            let q = ch.quantize_32bit(sig, DitherType::NoiseShaped);
            if (q & 0xFF) != 0 {
                low_byte_nonzero += 1;
            }
        }
        assert!(
            low_byte_nonzero > 3500,
            "32-bit LNS9 quantization should utilize full 32-bit LSB range, got {}/4096",
            low_byte_nonzero
        );
        // Zero with None stays exact 0
        assert_eq!(ch.quantize_32bit(0.0, DitherType::None), 0);
        // Extremes clamp cleanly without wraparound
        assert_eq!(ch.quantize_32bit(1.0, DitherType::None), i32::MAX);
        assert_eq!(ch.quantize_32bit(-1.0, DitherType::None), -i32::MAX);
    }
}
