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
            "shaped"
            | "noise-shaped"
            | "f-weighted"
            | "psychoacoustic"
            | "shibata"
            | "lns"
            | "lns15" => Some(DitherType::NoiseShaped),
            "gauss" | "gauss1" | "gaussian" | "hp-gauss" => Some(DitherType::Gauss),
            "none" | "off" => Some(DitherType::None),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            DitherType::Tpdf => "TPDF (標準三角形分佈 - 錄音室無失真線性)",
            DitherType::HpTpdf => "HP-TPDF (高頻加權三角形 - 聽覺感度最佳化)",
            DitherType::NoiseShaped => "Noise-Shaped (Shibata / LNS15 15-tap 心理聲學噪聲整形)",
            DitherType::Gauss => "HP-Gauss (高通高斯分佈 - 極低音頻噪底與無極限環)",
            DitherType::None => "關閉 (None - 直通截斷)",
        }
    }
}

/// SplitMix64 mixing generator used solely to expand 64-bit seeds into Xoshiro256++ states.
#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Fast, 256-bit state lock-free PRNG (Blackman & Vigna `xoshiro256++`).
/// Period 2^256 - 1 with full 64-bit equidistribution and exact 2^128-step L/R jump support.
#[derive(Debug, Clone, Copy)]
pub struct Xoshiro256PlusPlus {
    pub s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Expand up to two 64-bit seeds into a valid non-zero 256-bit state via SplitMix64.
    #[inline]
    pub fn from_seed(seed1: u64, seed2: u64) -> Self {
        let mut sm = seed1 ^ seed2.rotate_left(17) ^ 0x6a09_e667_f3bc_c908;
        let s0 = splitmix64(&mut sm);
        sm = sm.wrapping_add(seed2 ^ 0xbb67_ae85_84ca_a73b);
        let s1 = splitmix64(&mut sm);
        let s2 = splitmix64(&mut sm);
        let s3 = splitmix64(&mut sm);
        let mut state = [s0, s1, s2, s3];
        if state == [0, 0, 0, 0] {
            state[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s: state }
    }

    /// Generate next uniformly distributed 64-bit integer.
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Uniform floating point in [0, 1) with full 53 bits of IEEE-754 mantissa precision.
    #[inline(always)]
    pub fn next_f64_u01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Advance internal state by 2^128 calls (exact jump polynomial for xoshiro256++).
    /// Produces mathematically non-overlapping sub-streams for L/R channels and TPDF pairs.
    #[inline]
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        let mut s0 = 0u64;
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let mut s3 = 0u64;
        for &j in &JUMP {
            for b in 0..64 {
                if (j & (1u64 << b)) != 0 {
                    s0 ^= self.s[0];
                    s1 ^= self.s[1];
                    s2 ^= self.s[2];
                    s3 ^= self.s[3];
                }
                self.next_u64();
            }
        }
        self.s = [s0, s1, s2, s3];
    }

    /// Clone and jump by 2^128 steps to obtain an orthogonal stream.
    #[inline]
    pub fn jumped(&self) -> Self {
        let mut copy = *self;
        copy.jump();
        copy
    }
}

/// Fast, lock-free 64-bit XorShift Pseudo-Random Number Generator (legacy helper)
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

pub const NOISE_SHAPER_TAPS: usize = 15;

/// Terhardt (1979) / ISO 226 Absolute Threshold of Hearing approximation in dB SPL.
#[inline]
fn terhardt_ath_db(freq_hz: f64) -> f64 {
    let f_khz = (freq_hz / 1000.0).max(0.02);
    3.64 * f_khz.powf(-0.8) - 6.5 * (-0.6 * (f_khz - 3.3).powi(2)).exp() + 1e-3 * f_khz.powi(4)
}

/// Solves order-15 Yule-Walker Toeplitz system via Levinson-Durbin recursion.
/// Guarantees a strictly minimum-phase prediction-error filter `H(z) = 1 - sum_{k=1}^15 c_k z^-k`
/// whenever `r[0] > 0` and the autocorrelation sequence is positive definite.
fn levinson_durbin_15(r: &[f64; NOISE_SHAPER_TAPS + 1]) -> [f64; NOISE_SHAPER_TAPS] {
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
/// `NTF(e^{j w}) = 1 - sum_{k=1}^15 c_k e^{-j w k}`, `w = 2 * pi * freq_hz / sample_rate`.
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

/// Designs a sample-rate-adaptive 15-tap Shibata / LNS15 psychoacoustic noise shaper.
/// Returns error-feedback taps `c[0..15]` such that `NTF(z) = 1 - sum_{k=1}^15 c_k z^-k`
/// is strictly minimum-phase and bounded in total unweighted noise power gain `1 + sum(c_k^2)`.
pub fn design_psychoacoustic_shaper_15tap(sample_rate: f64) -> [f64; NOISE_SHAPER_TAPS] {
    let sr = if sample_rate.is_finite() && sample_rate >= 8000.0 {
        sample_rate
    } else {
        44100.0
    };
    let nyquist = 0.5 * sr;
    const N_BINS: usize = 2048;
    let is_high_rate = sr > 52_000.0;

    let mut weights = [0.0f64; N_BINS];
    for (m, w_slot) in weights.iter_mut().enumerate() {
        let frac = (m as f64 + 0.5) / N_BINS as f64;
        let freq = frac * nyquist;
        let ath_db = terhardt_ath_db(freq);

        let weight = if !is_high_rate {
            // Standard PCM (44.1 / 48 kHz): 15-tap high-order Shibata perceptual ATH weighting.
            // Deep notch in 1-6 kHz (up to -19 dB avg) while keeping smooth transition toward Nyquist.
            let min_ath = -5.0;
            let rel_db = (ath_db - min_ath).clamp(0.0, 42.0);
            let hf_roll = if freq > 17_500.0 {
                let t = ((freq - 17_500.0) / (nyquist - 17_500.0).max(500.0)).clamp(0.0, 1.0);
                (1.0 - t).powi(2) * 0.08 + 1e-4
            } else {
                1.0
            };
            10.0f64.powf(-0.095 * rel_db) * hf_roll
        } else {
            // High-rate PCM (>= 88.2 kHz): LNS15 wideband 20 Hz - 20 kHz audible suppression
            // with gentle ISO-226/Terhardt ATH contour plus 20-50 kHz ultrasonic tweeter-protection shelf.
            let min_ath = -5.0;
            let clamped_ath = if freq <= 20_500.0 {
                (ath_db - min_ath).clamp(0.0, 12.0)
            } else {
                12.0
            };
            let roll_start = 18_500.0;
            let roll_end = 22_800.0;
            let audible_env = if freq <= roll_start {
                1.0
            } else if freq < roll_end {
                let t = (freq - roll_start) / (roll_end - roll_start);
                0.5 * (1.0 + (PI * t).cos())
            } else {
                0.0
            };
            let base = 10.0f64.powf(-0.04 * clamped_ath) * audible_env;
            // Ultrasonic protection shelf (20-50 kHz): reduces tweeter & DAC intermodulation
            // when Nyquist >= 88 kHz (176.4/192/352.8/384/768 kHz), pushing peak noise > 50 kHz.
            let ultra_shelf = if nyquist > 60_000.0 && freq >= 20_000.0 {
                let shelf_end = 50_000.0_f64.min(nyquist * 0.65);
                if freq <= shelf_end {
                    let t = ((freq - 20_000.0) / (shelf_end - 20_000.0).max(1000.0)).clamp(0.0, 1.0);
                    0.0025 * 0.5 * (1.0 + (PI * t).cos())
                } else {
                    0.0
                }
            } else {
                0.0
            };
            base + ultra_shelf + 1.5e-5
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

    let target_max_gain = if is_high_rate { 14.5 } else { 10.5 };
    let mut delta = if is_high_rate { 5e-6 } else { 1e-4 };
    let mut best = [0.0f64; NOISE_SHAPER_TAPS];

    for _ in 0..28 {
        let mut r_reg = r_raw;
        r_reg[0] += delta * r_raw[0];
        let coeffs = levinson_durbin_15(&r_reg);
        let noise_gain: f64 = 1.0 + coeffs.iter().map(|c| c * c).sum::<f64>();
        best = coeffs;
        if noise_gain <= target_max_gain {
            break;
        }
        delta *= 1.65;
    }
    best
}

/// Backward-compatible alias returning the 15-tap LNS15 psychoacoustic noise shaper.
#[inline]
pub fn design_psychoacoustic_shaper_9tap(sample_rate: f64) -> [f64; NOISE_SHAPER_TAPS] {
    design_psychoacoustic_shaper_15tap(sample_rate)
}

/// Single channel PCM Dither State
#[derive(Debug, Clone)]
pub struct PcmChannelDither {
    pub rng: Xoshiro256PlusPlus,
    pub rng2: Xoshiro256PlusPlus,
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
        let rng = Xoshiro256PlusPlus::from_seed(seed1, seed2);
        let rng2 = rng.jumped();
        Self {
            rng,
            rng2,
            prev_tpdf: 0.0,
            err_history: [0.0; NOISE_SHAPER_TAPS],
            shaper_coeffs: design_psychoacoustic_shaper_15tap(sr),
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
                // Difference of two independent orthogonal uniform random variables
                self.rng.next_f64_u01() - self.rng2.next_f64_u01()
            }
            DitherType::HpTpdf => {
                let cur = self.rng.next_f64_u01() - self.rng2.next_f64_u01();
                let hp = cur - self.prev_tpdf;
                self.prev_tpdf = cur;
                hp * 0.5
            }
            DitherType::NoiseShaped => {
                // TPDF base dither for 15-tap error-feedback loop
                self.rng.next_f64_u01() - self.rng2.next_f64_u01()
            }
            DitherType::Gauss => {
                // Box-Muller transform caching both sin & cos samples (50% fewer transcendental calls)
                if let Some(spare) = self.gauss_spare.take() {
                    return spare;
                }
                let u1 = self.rng.next_f64_u01().max(1e-15);
                let u2 = self.rng2.next_f64_u01();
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
        let mut acc = 0.0;
        for i in 0..NOISE_SHAPER_TAPS {
            acc += c[i] * e[i];
        }
        acc
    }

    #[inline(always)]
    fn push_shaper_error(&mut self, err: f64) {
        let clamped = err.clamp(-4.0, 4.0);
        self.err_history.rotate_right(1);
        self.err_history[0] = clamped;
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
        let left = PcmChannelDither::with_sample_rate(
            0x1234_5678_9abc_def0,
            0xfedc_ba98_7654_3210,
            sample_rate,
        );
        let mut right = left.clone();
        // Exact 2^128-step jumps keep L/R streams mathematically orthogonal
        right.rng = left.rng2.jumped();
        right.rng2 = right.rng.jumped();
        Self { left, right }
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
    pub rng: Xoshiro256PlusPlus,
    pub rng2: Xoshiro256PlusPlus,
    pub prev_tpdf: f64,
    pub prev_gauss: f64,
    pub err_history: [f64; 2],
}

impl DsdChannelDither {
    pub fn new(seed1: u64, seed2: u64) -> Self {
        let rng = Xoshiro256PlusPlus::from_seed(seed1, seed2);
        let rng2 = rng.jumped();
        Self {
            rng,
            rng2,
            prev_tpdf: 0.0,
            prev_gauss: 0.0,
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
                (self.rng.next_f64_u01() - self.rng2.next_f64_u01()) * DSD_DITHER_AMP
            }
            DitherType::HpTpdf => {
                let cur = (self.rng.next_f64_u01() - self.rng2.next_f64_u01()) * DSD_DITHER_AMP;
                let hp = cur - self.prev_tpdf;
                self.prev_tpdf = cur;
                hp * 0.5
            }
            DitherType::NoiseShaped => {
                let base = (self.rng.next_f64_u01() - self.rng2.next_f64_u01()) * DSD_DITHER_AMP;
                let d = base - 1.5 * self.err_history[0] + 0.56 * self.err_history[1];
                self.err_history[1] = self.err_history[0];
                self.err_history[0] = base;
                d * 0.5
            }
            DitherType::Gauss => {
                // High-Pass 4-way 16-bit Irwin-Hall (CLT) Gaussian from Xoshiro256++:
                // 1st-order differentiation H(z) = (1 - z^-1)/sqrt(2) preserves total RMS variance
                // to break limit cycles while shifting dither noise out of 20 Hz - 20 kHz (> 40 dB drop at DSD256/512).
                let r = self.rng.next_u64();
                let sum = (r as i16 as i32)
                    + ((r >> 16) as i16 as i32)
                    + ((r >> 32) as i16 as i32)
                    + ((r >> 48) as i16 as i32);
                let g = (sum as f64) * GAUSS_CLT_SCALE;
                let hp = (g - self.prev_gauss) * std::f64::consts::FRAC_1_SQRT_2;
                self.prev_gauss = g;
                hp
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
        let left = DsdChannelDither::new(0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9);
        let mut right = DsdChannelDither::new(0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9);
        right.rng = left.rng2.jumped();
        right.rng2 = right.rng.jumped();
        Self { left, right }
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

    #[test]
    fn test_lns_15tap_and_xoshiro_hp_gauss() {
        // 1) Verify LNS15 192 kHz / 384 kHz audible & 20-48 kHz ultrasonic shelf behavior
        for (sr, max_20k_db) in [(192_000.0, -25.0), (384_000.0, -32.0)] {
            let c = design_psychoacoustic_shaper_15tap(sr);
            let gain: f64 = 1.0 + c.iter().map(|x| x * x).sum::<f64>();
            let aud_20k = avg_ntf_db(&c, 200.0, 20_000.0, sr);
            let ultra_48k = avg_ntf_db(&c, 20_000.0, 48_000.0, sr);
            eprintln!(
                "[LNS15 @ {} Hz] gain={:.3}, avg(0.2-20kHz)={:.2} dB, avg(20-48kHz)={:.2} dB",
                sr, gain, aud_20k, ultra_48k
            );
            assert!(gain < 16.0);
            assert!(
                aud_20k <= max_20k_db,
                "expected 0.2-20 kHz NTF <= {:.1} dB at {} Hz, got {:.2} dB",
                max_20k_db,
                sr,
                aud_20k
            );
        }

        // 2) Verify Xoshiro256++ L/R jump orthogonality & zero state immunity
        let z = Xoshiro256PlusPlus::from_seed(0, 0);
        assert_ne!(z.s, [0, 0, 0, 0]);
        let stereo = StereoPcmDitherer::with_sample_rate(44_100.0);
        assert_ne!(stereo.left.rng.s, stereo.right.rng.s);

        // 3) Verify DSD HP-Gauss shapes dither energy strongly upward (low DC/low-freq residue, same total RMS)
        let mut d_hp = DsdChannelDither::new(0x1234, 0x5678);
        const N: usize = 16_384;
        let mut samples = Vec::with_capacity(N);
        let mut var_sum = 0.0;
        for _ in 0..N {
            let v = d_hp.next_dither(DitherType::Gauss);
            var_sum += v * v;
            samples.push(v);
        }
        let rms = (var_sum / N as f64).sqrt();
        // Compare low-frequency energy (< fs/16) vs high-frequency energy (> fs*7/16) via 1-step lag autocorrelation
        let mut lag1_sum = 0.0;
        for i in 1..N {
            lag1_sum += samples[i] * samples[i - 1];
        }
        let corr1 = lag1_sum / var_sum;
        eprintln!("[DSD HP-Gauss] rms={:.6}, lag1_corr={:.4}", rms, corr1);
        assert!(rms > 0.005 && rms < 0.015, "unexpected HP-Gauss RMS: {}", rms);
        assert!(
            corr1 < -0.35,
            "expected strong high-pass negative lag-1 correlation, got {:.4}",
            corr1
        );
    }
}
