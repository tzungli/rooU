use std::f64::consts::PI;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use serde::{Deserialize, Serialize};
use crate::fir::{fir_sample, interpolate_linear, interpolate_minimum, FirFilter, PolyphaseBank};
pub use crate::dither::{DitherType, DsdChannelDither, DsdDitherer, Xoshiro256PlusPlus};

pub const DSD_BLOCK_SIZE: usize = 4096;
pub const DSD_SAMPLES_PER_BLOCK: usize = DSD_BLOCK_SIZE * 8; // 32768 samples per channel block

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DsdMode {
    Dsd64,
    Dsd128,
    Dsd256,
    Dsd512,
}

impl DsdMode {
    pub fn carrier_rate(&self, base_rate: u32) -> u32 {
        let multiplier = match self {
            DsdMode::Dsd64 => 64,
            DsdMode::Dsd128 => 128,
            DsdMode::Dsd256 => 256,
            DsdMode::Dsd512 => 512,
        };
        let base = if base_rate % 48000 == 0 { 48000 } else { 44100 };
        base * multiplier
    }

    pub fn rate_hz(&self) -> u32 {
        match self {
            DsdMode::Dsd64 => 2822400,
            DsdMode::Dsd128 => 5644800,
            DsdMode::Dsd256 => 11289600,
            DsdMode::Dsd512 => 22579200,
        }
    }
}

pub fn get_dsd_rate_for_family(mode: &str, use_48k_family: bool) -> u32 {
    match (mode.to_lowercase().as_str(), use_48k_family) {
        ("dsd128", true) => 6_144_000,
        ("dsd256", true) => 12_288_000,
        ("dsd512", true) => 24_576_000,
        (_, true) => 3_072_000,
        ("dsd128", false) => 5_644_800,
        ("dsd256", false) => 11_289_600,
        ("dsd512", false) => 22_579_200,
        (_, false) => 2_822_400,
    }
}

pub fn get_dsd_rate(mode: &str) -> u32 {
    get_dsd_rate_for_family(mode, false)
}

pub const CIFFR_5_C: [f64; 5] = [0.5, 0.5, 0.4, 0.3, 0.15];
pub const CIFFR_5_SCALE: f64 = 0.50;
pub const CIFFR_5_CLAMP: f64 = 6.0;

#[inline(always)]
pub fn dsd_integrator_leak_for_osr(ratio: f64) -> f64 {
    let delta = (1e-6 * (64.0 / ratio.max(64.0))).clamp(6.25e-8, 1e-6);
    1.0 - delta
}

#[derive(Clone, Copy)]
pub struct Ciff5Coeffs {
    pub g1: f64,
    pub g2: f64,
    pub a: [f64; 5],
    pub leak: f64,
}

pub fn get_ciff5_params(inv_ratio: f64) -> Ciff5Coeffs {
    get_ciff5_params_for_osr(1.0 / inv_ratio)
}

pub fn get_ciff5_params_for_osr(ratio: f64) -> Ciff5Coeffs {
    let leak = dsd_integrator_leak_for_osr(ratio);
    if ratio >= 384.0 {
        // dsd512
        Ciff5Coeffs {
            g1: 2.6753e-5,
            g2: 1.8678e-4,
            a: [1.167550, 0.882446, 0.571927, 0.330361, 0.211115],
            leak,
        }
    } else if ratio >= 192.0 {
        // dsd256
        Ciff5Coeffs {
            g1: 1.0701e-4,
            g2: 7.4710e-4,
            a: [1.167598, 0.882338, 0.571526, 0.329978, 0.210111],
            leak,
        }
    } else if ratio >= 96.0 {
        // dsd128
        Ciff5Coeffs {
            g1: 4.2805e-4,
            g2: 2.9883e-3,
            a: [1.167792, 0.881907, 0.569920, 0.328447, 0.206106],
            leak,
        }
    } else {
        // dsd64
        Ciff5Coeffs {
            g1: 1.7121e-3,
            g2: 1.1952e-2,
            a: [1.168565, 0.880190, 0.563485, 0.322320, 0.190215],
            leak,
        }
    }
}

pub const CIFFR_7_C: [f64; 7] = [0.4, 0.4, 0.3, 0.3, 0.2, 0.2, 0.1];
pub const CIFFR_7_SCALE: f64 = 0.48;
pub const CIFFR_7_CLAMP: f64 = 8.0;

#[derive(Clone, Copy)]
pub struct Ciff7Coeffs {
    pub g1: f64,
    pub g2: f64,
    pub g3: f64,
    pub a: [f64; 7],
    pub leak: f64,
}

pub fn get_ciff7_params(inv_ratio: f64) -> Ciff7Coeffs {
    get_ciff7_params_for_osr(1.0 / inv_ratio)
}

pub fn get_ciff7_params_for_osr(ratio: f64) -> Ciff7Coeffs {
    let leak = dsd_integrator_leak_for_osr(ratio);
    if ratio >= 384.0 {
        // dsd512
        Ciff7Coeffs {
            g1: 1.9437e-5,
            g2: 9.4667e-5,
            g3: 2.9441e-4,
            a: [1.388919, 1.223895, 1.003589, 0.595969, 0.380464, 0.162117, 0.072051],
            leak,
        }
    } else if ratio >= 192.0 {
        // dsd256
        Ciff7Coeffs {
            g1: 7.7748e-5,
            g2: 3.7867e-4,
            g3: 1.1776e-3,
            a: [1.389009, 1.223628, 1.002543, 0.594685, 0.378470, 0.161060, 0.070423],
            leak,
        }
    } else if ratio >= 96.0 {
        // dsd128
        Ciff7Coeffs {
            g1: 3.1099e-4,
            g2: 1.5146e-3,
            g3: 4.7103e-3,
            a: [1.389371, 1.222558, 0.998359, 0.589548, 0.370519, 0.156853, 0.064007],
            leak,
        }
    } else {
        // dsd64
        Ciff7Coeffs {
            g1: 1.2439e-3,
            g2: 6.0581e-3,
            g3: 1.8839e-2,
            a: [1.390815, 1.218295, 0.981571, 0.568986, 0.339084, 0.140386, 0.039812],
            leak,
        }
    }
}

/// High-H_inf (H_inf = 1.88) CIFF-5 NTF coefficients dedicated to ASDM5EC M-algorithm Trellis modulator.
/// Greedy 1-bit quantizers diverge at this aggressive NTF, whereas our 32-step M=4 AVX2 Trellis
/// with dual-stage state energy regularization keeps it unconditionally stable even at 0 dBFS.
pub fn get_asdm5ec_params_for_osr(ratio: f64) -> Ciff5Coeffs {
    let leak = dsd_integrator_leak_for_osr(ratio);
    if ratio >= 384.0 {
        // dsd512
        Ciff5Coeffs {
            g1: 2.245248e-5,
            g2: 1.695662e-4,
            a: [1.434143, 1.452935, 1.320624, 1.108829, 1.093854],
            leak,
        }
    } else if ratio >= 192.0 {
        // dsd256
        Ciff5Coeffs {
            g1: 8.980970e-5,
            g2: 6.782604e-4,
            a: [1.434172, 1.452893, 1.320277, 1.108385, 1.091812],
            leak,
        }
    } else if ratio >= 96.0 {
        // dsd128
        Ciff5Coeffs {
            g1: 3.592356e-4,
            g2: 2.712973e-3,
            a: [1.434289, 1.452725, 1.318891, 1.106610, 1.083653],
            leak,
        }
    } else {
        // dsd64
        Ciff5Coeffs {
            g1: 1.436891e-3,
            g2: 1.085079e-2,
            a: [1.434756, 1.452053, 1.313343, 1.099502, 1.051106],
            leak,
        }
    }
}

/// Dual-band asymmetric `512+fs` CIFF-5 NTF coefficients dedicated to
/// `ASDM5EC-super 512+fs` (order = 55, H_inf = 1.84).
/// Places 1 resonator notch in the audible band (14.5 kHz at DSD512+, 14.0 kHz at DSD256)
/// and 1 wideband resonator notch in the ultrasonic band (36.0 kHz at DSD512+, 29.0 kHz at DSD256),
/// slashing 20..50 kHz ultrasonic noise while keeping 5th-order AVX2 throughput (~1.75x at DSD512)
/// and rock-solid stability even at 0 dBFS full-scale input.
pub fn get_asdm5ec_super512_params_for_osr(ratio: f64) -> Ciff5Coeffs {
    let leak = dsd_integrator_leak_for_osr(ratio);
    if ratio >= 384.0 {
        // dsd512+ (H_inf = 1.84, notches: 14.5 kHz / 36.0 kHz)
        Ciff5Coeffs {
            g1: 4.070222e-5,
            g2: 6.690410e-4,
            a: [1.409297, 1.390391, 1.224459, 0.992045, 0.936339],
            leak,
        }
    } else if ratio >= 192.0 {
        // dsd256 (H_inf = 1.84, notches: 14.0 kHz / 29.0 kHz)
        Ciff5Coeffs {
            g1: 1.517737e-4,
            g2: 1.736593e-3,
            a: [1.409358, 1.390299, 1.223799, 0.991110, 0.932332],
            leak,
        }
    } else if ratio >= 96.0 {
        // dsd128 (H_inf = 1.84, notches: 13.5 kHz / 21.0 kHz fallback)
        Ciff5Coeffs {
            g1: 5.644975e-4,
            g2: 3.642421e-3,
            a: [1.409491, 1.390095, 1.222110, 0.989554, 0.925332],
            leak,
        }
    } else {
        // dsd64 (H_inf = 1.84, notches: 12.5 kHz / 18.5 kHz fallback)
        Ciff5Coeffs {
            g1: 1.935774e-3,
            g2: 1.130612e-2,
            a: [1.409992, 1.389331, 1.216000, 0.983135, 0.897062],
            leak,
        }
    }
}

/// High-H_inf (H_inf = 1.78) CIFF-7 NTF coefficients dedicated to ASDM7EC M-algorithm Trellis modulator.
/// Enables deep 7th-order noise shaping (~21 dB lower audio-band NTF floor than H_inf=1.50),
/// remaining rock-solid stable even at 0 dBFS full-scale input.
pub fn get_asdm7ec_params_for_osr(ratio: f64) -> Ciff7Coeffs {
    let leak = dsd_integrator_leak_for_osr(ratio);
    if ratio >= 384.0 {
        // dsd512
        Ciff7Coeffs {
            g1: 1.700599e-5,
            g2: 8.515906e-5,
            g3: 2.790184e-4,
            a: [1.710978, 2.011336, 2.278203, 1.907427, 1.745530, 1.084353, 0.722267],
            leak,
        }
    } else if ratio >= 192.0 {
        // dsd256
        Ciff7Coeffs {
            g1: 6.802387e-5,
            g2: 3.406348e-4,
            g3: 1.116066e-3,
            a: [1.711037, 2.011212, 2.277294, 1.905833, 1.741688, 1.081467, 0.715273],
            leak,
        }
    } else if ratio >= 96.0 {
        // dsd128
        Ciff7Coeffs {
            g1: 2.720941e-4,
            g2: 1.362516e-3,
            g3: 4.464138e-3,
            a: [1.711274, 2.010715, 2.273657, 1.899451, 1.726334, 1.069939, 0.687462],
            leak,
        }
    } else {
        // dsd64
        Ciff7Coeffs {
            g1: 1.088354e-3,
            g2: 5.449693e-3,
            g3: 1.785456e-2,
            a: [1.712221, 2.008736, 2.259085, 1.873889, 1.665155, 1.024164, 0.578791],
            leak,
        }
    }
}

/// Dual-band asymmetric `512+fs` CIFF-7 NTF coefficients dedicated to
/// `ASDM7EC-super 512+fs` (order = 75, H_inf = 1.75).
/// Places 2 Chebyshev resonator notches in the audible band (9.5 kHz & 18.5 kHz) and
/// 1 wideband resonator notch in the ultrasonic band (38.0 kHz at DSD512+, 31.0 kHz at DSD256),
/// preserving ~252+ dB audible-band SNR while simultaneously crushing 20..50 kHz ultrasonic noise.
pub fn get_asdm7ec_super512_params_for_osr(ratio: f64) -> Ciff7Coeffs {
    let leak = dsd_integrator_leak_for_osr(ratio);
    if ratio >= 384.0 {
        // dsd512+ (dual-band asymmetric notches: 9.5 kHz / 18.5 kHz / 38.0 kHz)
        Ciff7Coeffs {
            g1: 2.329530e-5,
            g2: 1.325120e-4,
            g3: 1.118165e-3,
            a: [1.683733, 1.933274, 2.131229, 1.732776, 1.536566, 0.922766, 0.588928],
            leak,
        }
    } else if ratio >= 192.0 {
        // dsd256 (dual-band asymmetric notches: 9.2 kHz / 18.2 kHz / 31.0 kHz)
        Ciff7Coeffs {
            g1: 8.738886e-5,
            g2: 5.129933e-4,
            g3: 2.976564e-3,
            a: [1.683848, 1.933024, 2.129569, 1.729706, 1.529691, 0.916768, 0.575189],
            leak,
        }
    } else if ratio >= 96.0 {
        // dsd128 (8.5 kHz / 16.5 kHz / 23.0 kHz fallback)
        Ciff7Coeffs {
            g1: 2.983843e-4,
            g2: 1.686508e-3,
            g3: 6.553821e-3,
            a: [1.684115, 1.932440, 2.125576, 1.722810, 1.513680, 0.905502, 0.549150],
            leak,
        }
    } else {
        // dsd64 (8.1 kHz / 14.8 kHz / 19.0 kHz fallback)
        Ciff7Coeffs {
            g1: 1.088917e-3,
            g2: 5.447765e-3,
            g3: 1.785050e-2,
            a: [1.684979, 1.930560, 2.112443, 1.700959, 1.463056, 0.870272, 0.468807],
            leak,
        }
    }
}

/// High-H_inf dual-band asymmetric CIFF-7 NTF coefficients dedicated to
/// `Trellis7-M8` (`order = 79`, `M = 8` beam width, `L = 64` traceback depth).
/// Leverages M=8 lookahead stability to run H_inf = 1.90 (DSD128/512) / 1.88 (DSD64/256)
/// with widened 38.0 kHz (DSD512) / 32.5 kHz (DSD256) ultrasonic resonator notches,
/// surpassing `ASDM7EC-super 512+fs` in both audible-band SNR and 20..100 kHz ultrasonic suppression.
pub fn get_trellis7_m8_super_params_for_osr(ratio: f64) -> Ciff7Coeffs {
    let leak = dsd_integrator_leak_for_osr(ratio);
    if ratio >= 384.0 {
        // dsd512+ (H_inf = 1.90, notches: 9.5 kHz / 18.5 kHz / 38.0 kHz)
        Ciff7Coeffs {
            g1: 2.329530e-5,
            g2: 1.325120e-4,
            g3: 1.118165e-3,
            a: [1.807530, 2.306808, 2.873790, 2.667064, 2.721839, 1.897579, 1.427557],
            leak,
        }
    } else if ratio >= 192.0 {
        // dsd256 (H_inf = 1.88, notches: 9.2 kHz / 18.2 kHz / 32.5 kHz)
        Ciff7Coeffs {
            g1: 8.738886e-5,
            g2: 5.129933e-4,
            g3: 3.271580e-3,
            a: [1.792828, 2.259158, 2.771950, 2.529693, 2.532270, 1.730349, 1.256762],
            leak,
        }
    } else if ratio >= 96.0 {
        // dsd128 (H_inf = 1.90, notches: 8.6 kHz / 16.8 kHz / 24.0 kHz)
        Ciff7Coeffs {
            g1: 3.054464e-4,
            g2: 1.748391e-3,
            g3: 7.136073e-3,
            a: [1.807879, 2.306190, 2.868095, 2.655447, 2.689993, 1.869590, 1.349835],
            leak,
        }
    } else {
        // dsd64 (H_inf = 1.88, notches: 8.2 kHz / 15.0 kHz / 19.2 kHz)
        Ciff7Coeffs {
            g1: 1.110752e-3,
            g2: 5.574870e-3,
            g3: 1.826665e-2,
            a: [1.793824, 2.257350, 2.755354, 2.498571, 2.447132, 1.664995, 1.079378],
            leak,
        }
    }
}

/// Ultra-Light dual-band CIFF-7 NTF coefficients dedicated to
/// `ASDM7EC-ul` (`order = 78`, `M = 2` beam width, `L = 16` traceback depth).
/// Matches HQPlayer `ASDM7EC-ul` philosophy: 7th-order extended compensation loop
/// tuned at Lee-safe H_inf = 1.58 (DSD256/512) / 1.56 (DSD64/128) for nimble transients,
/// rock-solid 0 dBFS stability, and high throughput across DSD64..DSD512.
pub fn get_asdm7ec_ul_params_for_osr(ratio: f64) -> Ciff7Coeffs {
    let leak = 0.999999;
    if ratio >= 384.0 {
        // dsd512 (H_inf = 1.58, notches: 9.5 kHz / 18.5 kHz / 36.0 kHz)
        Ciff7Coeffs {
            g1: 2.329530e-5,
            g2: 1.325120e-4,
            g3: 1.003562e-3,
            a: [1.498625, 1.461410, 1.340074, 0.895177, 0.645677, 0.312119, 0.157420],
            leak,
        }
    } else if ratio >= 192.0 {
        // dsd256 (H_inf = 1.58, notches: 9.2 kHz / 18.2 kHz / 30.0 kHz)
        Ciff7Coeffs {
            g1: 8.738886e-5,
            g2: 5.129933e-4,
            g3: 2.787629e-3,
            a: [1.498762, 1.461040, 1.338369, 0.892629, 0.641218, 0.308965, 0.151851],
            leak,
        }
    } else if ratio >= 96.0 {
        // dsd128 (H_inf = 1.56, notches: 8.5 kHz / 16.5 kHz / 23.0 kHz)
        Ciff7Coeffs {
            g1: 2.983843e-4,
            g2: 1.686508e-3,
            g3: 6.553821e-3,
            a: [1.473271, 1.401455, 1.247126, 0.805822, 0.556098, 0.258700, 0.115486],
            leak,
        }
    } else {
        // dsd64 (H_inf = 1.56, notches: 8.1 kHz / 14.8 kHz / 19.0 kHz)
        Ciff7Coeffs {
            g1: 1.083826e-3,
            g2: 5.427212e-3,
            g3: 1.788813e-2,
            a: [1.474358, 1.398462, 1.233447, 0.787586, 0.524752, 0.240994, 0.086053],
            leak,
        }
    }
}

pub fn build_dsf_header(total_file_bytes: u64, dsd_rate: u32, total_samples_per_channel: u64, block_size: u32) -> Vec<u8> {
    let mut header = vec![0u8; 92];

    // 1. 'DSD ' Chunk (28 bytes)
    header[0..4].copy_from_slice(b"DSD ");
    header[4..12].copy_from_slice(&28u64.to_le_bytes());
    header[12..20].copy_from_slice(&total_file_bytes.to_le_bytes());
    header[20..28].copy_from_slice(&0u64.to_le_bytes()); // metadata offset

    // 2. 'fmt ' Chunk (52 bytes)
    header[28..32].copy_from_slice(b"fmt ");
    header[32..40].copy_from_slice(&52u64.to_le_bytes());
    header[40..44].copy_from_slice(&1u32.to_le_bytes()); // format version = 1
    header[44..48].copy_from_slice(&0u32.to_le_bytes()); // format id = 0 (raw DSD)
    header[48..52].copy_from_slice(&2u32.to_le_bytes()); // channel type = 2 (stereo)
    header[52..56].copy_from_slice(&2u32.to_le_bytes()); // num channels = 2
    header[56..60].copy_from_slice(&dsd_rate.to_le_bytes()); // sample rate
    header[60..64].copy_from_slice(&1u32.to_le_bytes()); // bits per sample = 1
    header[64..72].copy_from_slice(&total_samples_per_channel.to_le_bytes());
    header[72..76].copy_from_slice(&block_size.to_le_bytes()); // block size = 4096
    header[76..80].copy_from_slice(&0u32.to_le_bytes()); // reserved

    // 3. 'data' Chunk (12 bytes)
    header[80..84].copy_from_slice(b"data");
    let data_chunk_size = 12u64 + (total_file_bytes.saturating_sub(92));
    header[84..92].copy_from_slice(&data_chunk_size.to_le_bytes());

    header
}

#[derive(Debug, Clone)]
pub struct UltrasonicFilterCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

pub fn build_ultrasonic_filter_coeffs(sample_rate: f64, mode: &str) -> Option<UltrasonicFilterCoeffs> {
    let fc = match mode.to_lowercase().as_str() {
        "20k" => 20000.0,
        "30k" => 30000.0,
        "40k" => 40000.0,
        "50k" => 50000.0,
        _ => return None,
    };
    if fc >= 0.48 * sample_rate {
        return None;
    }

    let q = 0.7071067811865475;
    let w0 = 2.0 * PI * fc / sample_rate;
    let cos_w0 = w0.cos();
    let sin_w0 = w0.sin();
    let alpha = sin_w0 / (2.0 * q);

    let b0 = (1.0 - cos_w0) / 2.0;
    let b1 = 1.0 - cos_w0;
    let b2 = (1.0 - cos_w0) / 2.0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_w0;
    let a2 = 1.0 - alpha;

    Some(UltrasonicFilterCoeffs {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    })
}

pub fn apply_ultrasonic_filter(coeffs: &UltrasonicFilterCoeffs, left: &mut [f64], right: &mut [f64]) {
    let b0 = coeffs.b0;
    let b1 = coeffs.b1;
    let b2 = coeffs.b2;
    let a1 = coeffs.a1;
    let a2 = coeffs.a2;

    let mut x1_l = 0.0; let mut x2_l = 0.0; let mut y1_l = 0.0; let mut y2_l = 0.0;
    let mut x1_r = 0.0; let mut x2_r = 0.0; let mut y1_r = 0.0; let mut y2_r = 0.0;

    let len = left.len().min(right.len());
    for i in 0..len {
        let xl = left[i];
        let yl = b0 * xl + b1 * x1_l + b2 * x2_l - a1 * y1_l - a2 * y2_l;
        x2_l = x1_l; x1_l = xl; y2_l = y1_l; y1_l = yl;
        left[i] = yl;

        let xr = right[i];
        let yr = b0 * xr + b1 * x1_r + b2 * x2_r - a1 * y1_r - a2 * y2_r;
        x2_r = x1_r; x1_r = xr; y2_r = y1_r; y1_r = yr;
        right[i] = yr;
    }
}

pub const EC_BEAM_WIDTH: usize = 4;
pub const EC_TRACEBACK: u32 = 32;
pub const EC_UL_BEAM_WIDTH: usize = 2;
pub const EC_UL_TRACEBACK: u32 = 16;
pub const TRELLIS7_M8_BEAM_WIDTH: usize = 8;
pub const TRELLIS7_M8_TRACEBACK: u32 = 64;
const TRELLIS7_M8_ISI_PENALTY: f64 = 0.0;

#[derive(Clone, Copy)]
struct TrellisPath5 {
    s1: f64, s2: f64, s3: f64, s4: f64, s5: f64, y: f64,
    cost: f64,
    bits: u64,
}

impl TrellisPath5 {
    fn init_beam() -> [Self; EC_BEAM_WIDTH] {
        let dummy = Self {
            s1: 0.0, s2: 0.0, s3: 0.0, s4: 0.0, s5: 0.0, y: 0.0,
            cost: 1e30,
            bits: 0xAAAA_AAAA_AAAA_AAAA,
        };
        let mut beam = [dummy; EC_BEAM_WIDTH];
        beam[0].cost = 0.0;
        beam
    }
}

#[derive(Clone, Copy)]
struct TrellisPath7 {
    s1: f64, s2: f64, s3: f64, s4: f64, s5: f64, s6: f64, s7: f64, y: f64,
    cost: f64,
    bits: u64,
}

impl TrellisPath7 {
    fn init_beam_n<const N: usize>() -> [Self; N] {
        let dummy = Self {
            s1: 0.0, s2: 0.0, s3: 0.0, s4: 0.0, s5: 0.0, s6: 0.0, s7: 0.0, y: 0.0,
            cost: 1e30,
            bits: 0xAAAA_AAAA_AAAA_AAAA,
        };
        let mut beam = [dummy; N];
        beam[0].cost = 0.0;
        beam
    }

    fn init_beam() -> [Self; EC_BEAM_WIDTH] {
        Self::init_beam_n::<EC_BEAM_WIDTH>()
    }

    fn init_beam_ul() -> [Self; EC_UL_BEAM_WIDTH] {
        Self::init_beam_n::<EC_UL_BEAM_WIDTH>()
    }

    fn init_beam_m8() -> [Self; TRELLIS7_M8_BEAM_WIDTH] {
        Self::init_beam_n::<TRELLIS7_M8_BEAM_WIDTH>()
    }
}

pub struct DsdModulator {
    pub order: u8, // 5, 7, 50 (ASDM5EC), 55, 70 (ASDM7EC), 75, 78 (ASDM7EC-ul), 79 (Trellis7-M8)
    pub dither_type: DitherType,
    pub dsd_ditherer: DsdDitherer,
    pub gf: Option<FirFilter>,
    pub poly_phases: Option<PolyphaseBank>,
    pub phase_name: String,
    /// Optional explicit DSD sample rate (e.g. 2822400, 5644800, 11289600, 22579200).
    /// When set, CIFF5/CIFF7 resonator notch coefficients use `dsd_rate / 44100.0` (true OSR)
    /// rather than `dsd_rate / src_rate` (critical for Hi-Res 96k/192k or 2-stage 352.8k input!).
    pub dsd_rate: Option<u32>,

    // CIFF5 state
    pub s1_l: f64, pub s2_l: f64, pub s3_l: f64, pub s4_l: f64, pub s5_l: f64, pub y_l: f64,
    pub s1_r: f64, pub s2_r: f64, pub s3_r: f64, pub s4_r: f64, pub s5_r: f64, pub y_r: f64,

    // CIFF7 extra state
    pub s6_l: f64, pub s7_l: f64,
    pub s6_r: f64, pub s7_r: f64,

    // Stateful M-algorithm Trellis beams for ASDM5EC / ASDM7EC / ASDM7EC-ul (seamless across blocks)
    beam5_l: [TrellisPath5; EC_BEAM_WIDTH],
    beam5_r: [TrellisPath5; EC_BEAM_WIDTH],
    beam7_l: [TrellisPath7; EC_BEAM_WIDTH],
    beam7_r: [TrellisPath7; EC_BEAM_WIDTH],
    beam7_ul_l: [TrellisPath7; EC_UL_BEAM_WIDTH],
    beam7_ul_r: [TrellisPath7; EC_UL_BEAM_WIDTH],
    beam7_m8_l: [TrellisPath7; TRELLIS7_M8_BEAM_WIDTH],
    beam7_m8_r: [TrellisPath7; TRELLIS7_M8_BEAM_WIDTH],

    // Reusable per-channel output buffers (avoids per-call heap allocations at DSD256/DSD512)
    left_out: Vec<u8>,
    right_out: Vec<u8>,
    // Persistent companion thread for Left/Right parallel DSD modulation (avoids per-call thread::scope spawns)
    lane_worker: Option<DsdLaneWorker>,
}

struct DsdWorkerState {
    job: Option<Box<dyn FnOnce() + Send + 'static>>,
    done: bool,
    shutdown: bool,
}

struct DsdLaneWorker {
    state: Arc<(Mutex<DsdWorkerState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl DsdLaneWorker {
    fn spawn() -> Self {
        let state = Arc::new((
            Mutex::new(DsdWorkerState {
                job: None,
                done: false,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let ws = Arc::clone(&state);
        let handle = thread::Builder::new()
            .name("roo-dsd-ch-l".to_string())
            .spawn(move || {
                crate::set_macos_dsp_thread_qos();
                let (lock, cvar) = &*ws;
                loop {
                    let task = {
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.job.is_none() && !guard.shutdown {
                            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        if guard.shutdown {
                            break;
                        }
                        guard.job.take()
                    };
                    if let Some(f) = task {
                        f();
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        guard.done = true;
                        cvar.notify_all();
                    }
                }
            })
            .ok();
        Self { state, handle }
    }

    fn run_parallel<'a, FL, FR>(&self, left_fn: FL, right_fn: FR)
    where
        FL: FnOnce() + Send + 'a,
        FR: FnOnce() + 'a,
    {
        if self.handle.is_none() {
            left_fn();
            right_fn();
            return;
        }
        let boxed: Box<dyn FnOnce() + Send + 'a> = Box::new(left_fn);
        // SAFETY: `run_parallel` blocks until the worker sets `guard.done = true`, ensuring
        // `boxed` finishes executing strictly before `'a` ends.
        let static_boxed: Box<dyn FnOnce() + Send + 'static> =
            unsafe { std::mem::transmute(boxed) };
        let (lock, cvar) = &*self.state;
        {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.done = false;
            guard.job = Some(static_boxed);
            cvar.notify_all();
        }
        right_fn();
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !guard.done {
            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for DsdLaneWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.state;
        {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            cvar.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[derive(Clone, Copy)]
struct ChanState5 {
    s1: f64, s2: f64, s3: f64, s4: f64, s5: f64, y: f64,
}

#[derive(Clone, Copy)]
struct ChanState7 {
    s1: f64, s2: f64, s3: f64, s4: f64, s5: f64, s6: f64, s7: f64, y: f64,
}

#[inline(always)]
fn soft_knee_dsd_msa(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 0.65 {
        x
    } else {
        // C1-continuous adaptive MSA soft-knee above -3.74 dBFS PCM (+2.26 dB SACD):
        // 100% bit-transparent for all SACD 0 dB (-6 dBFS PCM) signals,
        // smoothly bounding -3 dBFS..0 dBFS+ peaks within <= 0.715 (the exact 7th-order H_inf=1.75 MSA).
        let d = ax - 0.65;
        let out = 0.65 + (0.065 * d) / (0.065 + d);
        out.copysign(x)
    }
}

#[inline(always)]
fn load_quintic_forward_diffs(
    pcm: &[f64],
    in_len: usize,
    cur_idx: usize,
    inv_w: f64,
    scale: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let p0 = if cur_idx < in_len { soft_knee_dsd_msa(pcm[cur_idx]) } else { 0.0 };
    let p1 = if cur_idx + 1 < in_len { soft_knee_dsd_msa(pcm[cur_idx + 1]) } else { p0 };
    let p_m1 = if cur_idx > 0 && cur_idx - 1 < in_len { soft_knee_dsd_msa(pcm[cur_idx - 1]) } else { p0 };
    let p_m2 = if cur_idx > 1 && cur_idx - 2 < in_len { soft_knee_dsd_msa(pcm[cur_idx - 2]) } else { p_m1 };
    let p2 = if cur_idx + 2 < in_len { soft_knee_dsd_msa(pcm[cur_idx + 2]) } else { p1 };
    let p3 = if cur_idx + 3 < in_len { soft_knee_dsd_msa(pcm[cur_idx + 3]) } else { p2 };

    // 4th-order centered 1st derivatives & 2nd-order centered 2nd derivatives for C^2 continuity
    let m0 = (-p2 + 8.0 * p1 - 8.0 * p_m1 + p_m2) / 12.0;
    let m1 = (-p3 + 8.0 * p2 - 8.0 * p0 + p_m1) / 12.0;
    let k0 = p1 - 2.0 * p0 + p_m1;
    let k1 = p2 - 2.0 * p1 + p0;
    let delta = p1 - p0;

    // Quintic Hermite polynomial P(t) = c5*t^5 + c4*t^4 + c3*t^3 + c2*t^2 + c1*t + c0
    let c0 = p0;
    let c1 = m0;
    let c2 = 0.5 * k0;
    let c3 = 10.0 * delta - 6.0 * m0 - 4.0 * m1 - 1.5 * k0 + 0.5 * k1;
    let c4 = -15.0 * delta + 8.0 * m0 + 7.0 * m1 + 1.5 * k0 - k1;
    let c5 = 6.0 * delta - 3.0 * (m0 + m1) - 0.5 * k0 + 0.5 * k1;

    let h = inv_w;
    let h2 = h * h;
    let h3 = h2 * h;
    let h4 = h2 * h2;
    let h5 = h4 * h;
    let a0 = scale * c0;
    let a1 = scale * c1 * h;
    let a2 = scale * c2 * h2;
    let a3 = scale * c3 * h3;
    let a4 = scale * c4 * h4;
    let a5 = scale * c5 * h5;

    // Exact 5th-order forward finite differences: 5 additions per DSD sample, C^2 continuous across knots
    let r0 = a0;
    let r1 = a5 + a4 + a3 + a2 + a1;
    let r2 = 30.0 * a5 + 14.0 * a4 + 6.0 * a3 + 2.0 * a2;
    let r3 = 150.0 * a5 + 36.0 * a4 + 6.0 * a3;
    let r4 = 240.0 * a5 + 24.0 * a4;
    let r5 = 120.0 * a5;
    (r0, r1, r2, r3, r4, r5)
}

const DSD_GAUSS_CLT_SCALE: f64 = (0.0125 * 0.707) / 37837.22;
const DSD_TRELLIS_GAUSS_CLT_SCALE: f64 = DSD_GAUSS_CLT_SCALE * 0.5;

/// Transposed 4-phase x 16-tap Kaiser polyphase anti-imaging FIR (`fc = 0.90 * Nyquist_1`, `beta = 14.0`)
/// for Stage-1B 4x upsampling (`352.8 kHz -> 1.4112 MHz` for DSD128/256/512; `176.4 kHz -> 705.6 kHz` for DSD64).
/// Each row `j in 0..16` holds `[phase0[j], phase1[j], phase2[j], phase3[j]]` corresponding to input offset `k = j as isize - 7`.
/// Achieves 0.00000 dB flat passband (0..50 kHz) and -135.44 dB image suppression at 330.75 kHz (-319.4 dB at 352.8 kHz).
pub const STAGE1B_4X_COLS: [[f64; 4]; 16] = [
    [3.9023986676443513e-05, 2.1108268617849049e-05, 5.6340916213760199e-06, 1.7952577258708638e-07],
    [-5.4494880539996782e-04, -3.1096418787067632e-04, -8.5430668102666398e-05, 2.3116153937175029e-05],
    [3.3498297763530490e-03, 1.7134512457682980e-03, 2.3071224674505041e-04, -4.8894474004000112e-04],
    [-1.2482504952381348e-02, -5.0160327597590067e-03, 1.0791028419561944e-03, 3.6954936488577616e-03],
    [3.2119860036007378e-02, 7.1580527558763388e-03, -1.0631728746928831e-02, -1.6314234470704340e-02],
    [-6.0969733743550115e-02, 6.4418062582985549e-03, 4.5842414228488830e-02, 5.0767648909425776e-02],
    [8.8488612228475205e-02, -8.2572747139686029e-02, -1.4885653612815916e-01, -1.2759003485539483e-01],
    [8.9999972294763875e-01, 8.2147280804584022e-01, 6.1241583213437922e-01, 3.4099929334106033e-01],
    [8.8488612228475205e-02, 3.4099929334106033e-01, 6.1241583213437922e-01, 8.2147280804584022e-01],
    [-6.0969733743550115e-02, -1.2759003485539483e-01, -1.4885653612815916e-01, -8.2572747139686029e-02],
    [3.2119860036007378e-02, 5.0767648909425776e-02, 4.5842414228488830e-02, 6.4418062582985549e-03],
    [-1.2482504952381348e-02, -1.6314234470704340e-02, -1.0631728746928831e-02, 7.1580527558763388e-03],
    [3.3498297763530490e-03, 3.6954936488577616e-03, 1.0791028419561944e-03, -5.0160327597590067e-03],
    [-5.4494880539996782e-04, -4.8894474004000112e-04, 2.3071224674505041e-04, 1.7134512457682980e-03],
    [3.9023986676443513e-05, 2.3116153937175029e-05, -8.5430668102666398e-05, -3.1096418787067632e-04],
    [-0.0000000000000000e+00, 1.7952577258708638e-07, 5.6340916213760199e-06, 2.1108268617849049e-05],
];

/// Evaluate the exact magnitude response (in dB) of the Stage-1B 4x 16-tap polyphase FIR at `freq_hz`.
pub fn eval_stage1b_4x_response_db(freq_hz: f64, fs_stage1: f64) -> f64 {
    let fs_1b = fs_stage1 * 4.0;
    let mut re = 0.0;
    let mut im = 0.0;
    for phi in 0..4 {
        for j in 0..16 {
            let k = j as isize - 7;
            let m = (-4 * k + phi as isize) as f64;
            let ang = 2.0 * PI * freq_hz * m / fs_1b;
            let h = STAGE1B_4X_COLS[j][phi];
            re += h * ang.cos();
            im -= h * ang.sin();
        }
    }
    let mag = (re * re + im * im).sqrt() * 0.25;
    20.0 * mag.max(1e-20).log10()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn upsample_stage1b_4x_interior_avx2(pcm: &[f64], n_begin: usize, n_limit: usize, dst_offset: usize, out: &mut [f64]) {
    use std::arch::x86_64::*;
    let c0 = _mm256_loadu_pd(STAGE1B_4X_COLS[0].as_ptr());
    let c1 = _mm256_loadu_pd(STAGE1B_4X_COLS[1].as_ptr());
    let c2 = _mm256_loadu_pd(STAGE1B_4X_COLS[2].as_ptr());
    let c3 = _mm256_loadu_pd(STAGE1B_4X_COLS[3].as_ptr());
    let c4 = _mm256_loadu_pd(STAGE1B_4X_COLS[4].as_ptr());
    let c5 = _mm256_loadu_pd(STAGE1B_4X_COLS[5].as_ptr());
    let c6 = _mm256_loadu_pd(STAGE1B_4X_COLS[6].as_ptr());
    let c7 = _mm256_loadu_pd(STAGE1B_4X_COLS[7].as_ptr());
    let c8 = _mm256_loadu_pd(STAGE1B_4X_COLS[8].as_ptr());
    let c9 = _mm256_loadu_pd(STAGE1B_4X_COLS[9].as_ptr());
    let c10 = _mm256_loadu_pd(STAGE1B_4X_COLS[10].as_ptr());
    let c11 = _mm256_loadu_pd(STAGE1B_4X_COLS[11].as_ptr());
    let c12 = _mm256_loadu_pd(STAGE1B_4X_COLS[12].as_ptr());
    let c13 = _mm256_loadu_pd(STAGE1B_4X_COLS[13].as_ptr());
    let c14 = _mm256_loadu_pd(STAGE1B_4X_COLS[14].as_ptr());
    let c15 = _mm256_loadu_pd(STAGE1B_4X_COLS[15].as_ptr());

    let src_ptr = pcm.as_ptr();
    let dst_ptr = out.as_mut_ptr();
    let mut n = n_begin;
    let mut d = dst_offset;

    // 2x-unrolled AVX2+FMA loop: emits 8 upsampled 1.4112 MHz samples per iteration
    while n + 1 < n_limit {
        let p = src_ptr.add(n - 7);
        let x0 = _mm256_set1_pd(*p);
        let x1 = _mm256_set1_pd(*p.add(1));
        let mut a0 = _mm256_mul_pd(x0, c0);
        let mut a1 = _mm256_mul_pd(x1, c0);

        let x2 = _mm256_set1_pd(*p.add(2));
        a0 = _mm256_fmadd_pd(x1, c1, a0);
        a1 = _mm256_fmadd_pd(x2, c1, a1);

        let x3 = _mm256_set1_pd(*p.add(3));
        a0 = _mm256_fmadd_pd(x2, c2, a0);
        a1 = _mm256_fmadd_pd(x3, c2, a1);

        let x4 = _mm256_set1_pd(*p.add(4));
        a0 = _mm256_fmadd_pd(x3, c3, a0);
        a1 = _mm256_fmadd_pd(x4, c3, a1);

        let x5 = _mm256_set1_pd(*p.add(5));
        a0 = _mm256_fmadd_pd(x4, c4, a0);
        a1 = _mm256_fmadd_pd(x5, c4, a1);

        let x6 = _mm256_set1_pd(*p.add(6));
        a0 = _mm256_fmadd_pd(x5, c5, a0);
        a1 = _mm256_fmadd_pd(x6, c5, a1);

        let x7 = _mm256_set1_pd(*p.add(7));
        a0 = _mm256_fmadd_pd(x6, c6, a0);
        a1 = _mm256_fmadd_pd(x7, c6, a1);

        let x8 = _mm256_set1_pd(*p.add(8));
        a0 = _mm256_fmadd_pd(x7, c7, a0);
        a1 = _mm256_fmadd_pd(x8, c7, a1);

        let x9 = _mm256_set1_pd(*p.add(9));
        a0 = _mm256_fmadd_pd(x8, c8, a0);
        a1 = _mm256_fmadd_pd(x9, c8, a1);

        let x10 = _mm256_set1_pd(*p.add(10));
        a0 = _mm256_fmadd_pd(x9, c9, a0);
        a1 = _mm256_fmadd_pd(x10, c9, a1);

        let x11 = _mm256_set1_pd(*p.add(11));
        a0 = _mm256_fmadd_pd(x10, c10, a0);
        a1 = _mm256_fmadd_pd(x11, c10, a1);

        let x12 = _mm256_set1_pd(*p.add(12));
        a0 = _mm256_fmadd_pd(x11, c11, a0);
        a1 = _mm256_fmadd_pd(x12, c11, a1);

        let x13 = _mm256_set1_pd(*p.add(13));
        a0 = _mm256_fmadd_pd(x12, c12, a0);
        a1 = _mm256_fmadd_pd(x13, c12, a1);

        let x14 = _mm256_set1_pd(*p.add(14));
        a0 = _mm256_fmadd_pd(x13, c13, a0);
        a1 = _mm256_fmadd_pd(x14, c13, a1);

        let x15 = _mm256_set1_pd(*p.add(15));
        a0 = _mm256_fmadd_pd(x14, c14, a0);
        a1 = _mm256_fmadd_pd(x15, c14, a1);

        let x16 = _mm256_set1_pd(*p.add(16));
        a0 = _mm256_fmadd_pd(x15, c15, a0);
        a1 = _mm256_fmadd_pd(x16, c15, a1);

        _mm256_storeu_pd(dst_ptr.add(d), a0);
        _mm256_storeu_pd(dst_ptr.add(d + 4), a1);
        n += 2;
        d += 8;
    }

    while n < n_limit {
        let p = src_ptr.add(n - 7);
        let mut a0 = _mm256_mul_pd(_mm256_set1_pd(*p), c0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(1)), c1, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(2)), c2, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(3)), c3, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(4)), c4, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(5)), c5, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(6)), c6, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(7)), c7, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(8)), c8, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(9)), c9, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(10)), c10, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(11)), c11, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(12)), c12, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(13)), c13, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(14)), c14, a0);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(*p.add(15)), c15, a0);
        _mm256_storeu_pd(dst_ptr.add(d), a0);
        n += 1;
        d += 4;
    }
}

/// ARM64 NEON + FMA Stage-1B 4x polyphase FIR interior kernel.
/// Uses 4 independent `float64x2_t` accumulators (2x unrolled, emitting 8 f64/iter)
/// to saturate Apple Silicon's 4-wide NEON FMA pipelines.
#[cfg(target_arch = "aarch64")]
unsafe fn upsample_stage1b_4x_interior_neon(
    pcm: &[f64],
    n_begin: usize,
    n_limit: usize,
    dst_offset: usize,
    out: &mut [f64],
) {
    use std::arch::aarch64::*;
    let mut clo = [vdupq_n_f64(0.0); 16];
    let mut chi = [vdupq_n_f64(0.0); 16];
    for j in 0..16 {
        clo[j] = vld1q_f64(STAGE1B_4X_COLS[j].as_ptr());
        chi[j] = vld1q_f64(STAGE1B_4X_COLS[j].as_ptr().add(2));
    }

    let src_ptr = pcm.as_ptr();
    let dst_ptr = out.as_mut_ptr();
    let mut n = n_begin;
    let mut d = dst_offset;

    while n + 1 < n_limit {
        let p = src_ptr.add(n - 7);
        let x0 = vdupq_n_f64(*p);
        let mut a0_lo = vmulq_f64(x0, clo[0]);
        let mut a0_hi = vmulq_f64(x0, chi[0]);

        let x1 = vdupq_n_f64(*p.add(1));
        let mut a1_lo = vmulq_f64(x1, clo[0]);
        let mut a1_hi = vmulq_f64(x1, chi[0]);
        a0_lo = vfmaq_f64(a0_lo, x1, clo[1]);
        a0_hi = vfmaq_f64(a0_hi, x1, chi[1]);

        for j in 1..15 {
            let xj = vdupq_n_f64(*p.add(j + 1));
            a1_lo = vfmaq_f64(a1_lo, xj, clo[j]);
            a1_hi = vfmaq_f64(a1_hi, xj, chi[j]);
            a0_lo = vfmaq_f64(a0_lo, xj, clo[j + 1]);
            a0_hi = vfmaq_f64(a0_hi, xj, chi[j + 1]);
        }

        let x16 = vdupq_n_f64(*p.add(16));
        a1_lo = vfmaq_f64(a1_lo, x16, clo[15]);
        a1_hi = vfmaq_f64(a1_hi, x16, chi[15]);

        vst1q_f64(dst_ptr.add(d), a0_lo);
        vst1q_f64(dst_ptr.add(d + 2), a0_hi);
        vst1q_f64(dst_ptr.add(d + 4), a1_lo);
        vst1q_f64(dst_ptr.add(d + 6), a1_hi);
        n += 2;
        d += 8;
    }

    while n < n_limit {
        let p = src_ptr.add(n - 7);
        let x0 = vdupq_n_f64(*p);
        let mut a0_lo = vmulq_f64(x0, clo[0]);
        let mut a0_hi = vmulq_f64(x0, chi[0]);
        for j in 1..16 {
            let xj = vdupq_n_f64(*p.add(j));
            a0_lo = vfmaq_f64(a0_lo, xj, clo[j]);
            a0_hi = vfmaq_f64(a0_hi, xj, chi[j]);
        }
        vst1q_f64(dst_ptr.add(d), a0_lo);
        vst1q_f64(dst_ptr.add(d + 2), a0_hi);
        n += 1;
        d += 4;
    }
}

/// Stage-1B 4x polyphase FIR upsampler (`352.8 kHz -> 1.4112 MHz` or `176.4 kHz -> 705.6 kHz`).
/// Suppresses the 330.75 kHz / 705.6 kHz / 1.058 MHz Stage-1 ultrasonic images by > 135 dB
/// while leaving the 22.58 MHz per-bit modulator inner loop on ultra-fast 3-addition forward differences.
pub fn upsample_stage1b_4x_slice(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    total_bytes: usize,
    w_period: usize,
) -> Option<(Vec<f64>, usize, usize)> {
    if in_len == 0 || w_period < 8 || (w_period & 3) != 0 {
        return None;
    }
    let w_sub = w_period >> 2;
    let end_bit = start_bit + total_bytes * 8;
    let s1b_min = (start_bit / w_sub).saturating_sub(1);
    let s1b_max = (end_bit / w_sub) + 3;
    let n_start = s1b_min >> 2;
    let n_end = ((s1b_max >> 2) + 1).max(n_start + 1);
    let count_in = n_end - n_start;
    let mut out = vec![0.0f64; count_in * 4];

    let int_begin = n_start.max(7).min(n_end);
    let int_limit = in_len.saturating_sub(8).max(int_begin).min(n_end);

    let eval_edge_sample = |n: usize, dst: &mut [f64]| {
        let max_idx = in_len as isize - 1;
        let mut acc0 = 0.0;
        let mut acc1 = 0.0;
        let mut acc2 = 0.0;
        let mut acc3 = 0.0;
        for j in 0..16 {
            let idx = (n as isize + j as isize - 7).clamp(0, max_idx) as usize;
            let x = pcm[idx];
            let col = &STAGE1B_4X_COLS[j];
            acc0 += x * col[0];
            acc1 += x * col[1];
            acc2 += x * col[2];
            acc3 += x * col[3];
        }
        dst[0] = acc0;
        dst[1] = acc1;
        dst[2] = acc2;
        dst[3] = acc3;
    };

    for n in n_start..int_begin {
        let d = (n - n_start) * 4;
        eval_edge_sample(n, &mut out[d..d + 4]);
    }

    if int_limit > int_begin {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                upsample_stage1b_4x_interior_avx2(pcm, int_begin, int_limit, (int_begin - n_start) * 4, &mut out);
            }
        } else {
            for n in int_begin..int_limit {
                let d = (n - n_start) * 4;
                eval_edge_sample(n, &mut out[d..d + 4]);
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            upsample_stage1b_4x_interior_neon(pcm, int_begin, int_limit, (int_begin - n_start) * 4, &mut out);
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        for n in int_begin..int_limit {
            let d = (n - n_start) * 4;
            eval_edge_sample(n, &mut out[d..d + 4]);
        }
    }

    for n in int_limit..n_end {
        let d = (n - n_start) * 4;
        eval_edge_sample(n, &mut out[d..d + 4]);
    }

    Some((out, start_bit - n_start * w_period, w_sub))
}

#[inline(always)]
fn next_reg_hp_gauss(rng: &mut Xoshiro256PlusPlus, prev_gauss: &mut f64) -> f64 {
    let x = rng.next_u64();
    let sum = (x as i16 as i32)
        + ((x >> 16) as i16 as i32)
        + ((x >> 32) as i16 as i32)
        + ((x >> 48) as i16 as i32);
    let g = (sum as f64) * DSD_GAUSS_CLT_SCALE;
    let hp = (g - *prev_gauss) * std::f64::consts::FRAC_1_SQRT_2;
    *prev_gauss = g;
    hp
}

#[inline(always)]
fn next_reg_hp_gauss_trellis(rng: &mut Xoshiro256PlusPlus, prev_gauss: &mut f64) -> f64 {
    let x = rng.next_u64();
    let sum = (x as i16 as i32)
        + ((x >> 16) as i16 as i32)
        + ((x >> 32) as i16 as i32)
        + ((x >> 48) as i16 as i32);
    let g = (sum as f64) * DSD_TRELLIS_GAUSS_CLT_SCALE;
    let hp = (g - *prev_gauss) * std::f64::consts::FRAC_1_SQRT_2;
    *prev_gauss = g;
    hp
}

fn modulate_channel5(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    num_blocks: usize,
    inv_ratio: f64,
    p: Ciff5Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    gf: Option<&FirFilter>,
    poly_phases: Option<&PolyphaseBank>,
    phase_name: &str,
    w_period: usize,
    st: &mut ChanState5,
    ch_out: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime-checked AVX2 + FMA support
        unsafe {
            modulate_channel5_avx2(
                pcm, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, ditherer, gf, poly_phases, phase_name,
                w_period, st, ch_out,
            );
        }
        return;
    }
    modulate_channel5_core(
        pcm, in_len, start_bit, num_blocks, inv_ratio, p,
        dither_type, ditherer, gf, poly_phases, phase_name,
        w_period, st, ch_out,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn modulate_channel5_avx2(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    num_blocks: usize,
    inv_ratio: f64,
    p: Ciff5Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    gf: Option<&FirFilter>,
    poly_phases: Option<&PolyphaseBank>,
    phase_name: &str,
    w_period: usize,
    st: &mut ChanState5,
    ch_out: &mut [u8],
) {
    modulate_channel5_core(
        pcm, in_len, start_bit, num_blocks, inv_ratio, p,
        dither_type, ditherer, gf, poly_phases, phase_name,
        w_period, st, ch_out,
    );
}

#[inline(always)]
fn modulate_channel5_core(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    num_blocks: usize,
    inv_ratio: f64,
    p: Ciff5Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    gf: Option<&FirFilter>,
    poly_phases: Option<&PolyphaseBank>,
    phase_name: &str,
    w_period: usize,
    st: &mut ChanState5,
    ch_out: &mut [u8],
) {
    let c1 = CIFFR_5_C[0]; let c2 = CIFFR_5_C[1]; let c3 = CIFFR_5_C[2]; let c4 = CIFFR_5_C[3]; let c5 = CIFFR_5_C[4];
    let g1 = p.g1; let g2 = p.g2;
    let leak = p.leak;
    let a1 = p.a[0]; let a2 = p.a[1]; let a3 = p.a[2]; let a4 = p.a[3]; let a5 = p.a[4];
    let scale = CIFFR_5_SCALE;
    let clamp = CIFFR_5_CLAMP;

    let mut s1 = st.s1; let mut s2 = st.s2; let mut s3 = st.s3; let mut s4 = st.s4; let mut s5 = st.s5; let mut y = st.y;
    let total_bytes = num_blocks * DSD_BLOCK_SIZE;

    if gf.is_none() && w_period > 0 {
        let s1b_stage = upsample_stage1b_4x_slice(pcm, in_len, start_bit, total_bytes, w_period);
        let (pcm, in_len, start_bit, w_period) = if let Some((ref buf, sb, wp)) = s1b_stage {
            (buf.as_slice(), buf.len(), sb, wp)
        } else {
            (pcm, in_len, start_bit, w_period)
        };
        // Ultra-fast Forward-Difference Quintic + Register-local PRNG + Per-byte stability guard
        let inv_w = 1.0 / w_period as f64;
        let mut cur_idx = start_bit / w_period;
        let mut cur_phi = start_bit - cur_idx * w_period;
        let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5) =
            load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
        for _ in 0..cur_phi {
            r0 += r1;
            r1 += r2;
            r2 += r3;
            r3 += r4;
            r4 += r5;
        }
        let mut rng = ditherer.rng;
        let mut prev_gauss = ditherer.prev_gauss;
        let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
        let use_no_dither = matches!(dither_type, DitherType::None);

        for byte_idx in 0..total_bytes {
            let mut byte_val = 0u8;
            for bit in 0..8 {
                let u = r0;
                r0 += r1;
                r1 += r2;
                r2 += r3;
                r3 += r4;
                r4 += r5;

                cur_phi += 1;
                if cur_phi == w_period {
                    cur_phi = 0;
                    cur_idx += 1;
                    let d = load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
                    r0 = d.0; r1 = d.1; r2 = d.2; r3 = d.3; r4 = d.4; r5 = d.5;
                }

                s1 = s1 * leak + c1 * (u - y);
                s2 = s2 * leak + c2 * s1 - g1 * s3;
                s3 = s3 * leak + c3 * s2;
                s4 = s4 * leak + c4 * s3 - g2 * s5;
                s5 = s5 * leak + c5 * s4;

                let dither = if use_fast_gauss {
                    next_reg_hp_gauss(&mut rng, &mut prev_gauss)
                } else if use_no_dither {
                    0.0
                } else {
                    ditherer.next_dither(dither_type)
                };
                let sigma = u + a1 * s1 + a2 * s2 + a3 * s3 + a4 * s4 + a5 * s5 + dither;
                let is_pos = sigma >= 0.0;
                y = if is_pos { 1.0 } else { -1.0 };
                // Sony DSF Spec v1.01 (bits_per_sample = 1): LSB-first (bit 0 = earliest sample)
                byte_val |= (is_pos as u8) << bit;
            }
            if s1.abs() > clamp || s5.abs() > clamp || !s5.is_finite() {
                s1 = s1.clamp(-clamp, clamp);
                s2 = s2.clamp(-clamp, clamp);
                s3 = s3.clamp(-clamp, clamp);
                s4 = s4.clamp(-clamp, clamp);
                s5 = s5.clamp(-clamp, clamp);
            }
            ch_out[byte_idx] = byte_val;
        }

        if use_fast_gauss {
            ditherer.rng = rng;
            ditherer.prev_gauss = prev_gauss;
        }
        st.s1 = s1; st.s2 = s2; st.s3 = s3; st.s4 = s4; st.s5 = s5; st.y = y;
        return;
    }

    // General path (FIR or non-integer ratio Hermite)
    let ratio = 1.0 / inv_ratio;
    let is_min_phase = phase_name.contains("min");
    for byte_idx in 0..total_bytes {
        let mut byte_val = 0u8;
        let base_sample = start_bit + (byte_idx << 3);
        for bit in 0..8 {
            let out_idx = base_sample + bit;
            let raw = if let Some(gf_ref) = gf {
                if let Some(phases) = poly_phases {
                    let phi = out_idx % phases.p;
                    let entry = &phases.entries[phi];
                    let k_base = entry.k0 + (out_idx / phases.p) as i32 * phases.q as i32;
                    let t = entry.t;
                    if k_base >= 0 && (k_base as usize + t) <= in_len {
                        let mut acc = 0.0;
                        let start = k_base as usize;
                        for j in 0..t {
                            acc += pcm[start + j] * entry.g[j];
                        }
                        acc
                    } else {
                        fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                    }
                } else {
                    fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                }
            } else {
                let t_src = out_idx as f64 * inv_ratio;
                let idx = t_src.floor() as usize;
                let frac = t_src - idx as f64;
                let p1 = if idx < in_len { pcm[idx] } else { 0.0 };
                let p2 = if idx + 1 < in_len { pcm[idx + 1] } else { 0.0 };
                let p0 = if idx > 0 && idx - 1 < in_len { pcm[idx - 1] } else { p1 };
                let p3 = if idx + 2 < in_len { pcm[idx + 2] } else { p2 };
                if is_min_phase {
                    interpolate_minimum(p0, p1, p2, p3, frac)
                } else {
                    interpolate_linear(p0, p1, p2, p3, frac)
                }
            };

            let u = raw * scale;
            s1 = (s1 * leak + c1 * (u - y)).clamp(-clamp, clamp);
            s2 = (s2 * leak + c2 * s1 - g1 * s3).clamp(-clamp, clamp);
            s3 = (s3 * leak + c3 * s2).clamp(-clamp, clamp);
            s4 = (s4 * leak + c4 * s3 - g2 * s5).clamp(-clamp, clamp);
            s5 = (s5 * leak + c5 * s4).clamp(-clamp, clamp);

            let dither = ditherer.next_dither(dither_type);
            let sigma = u + a1 * s1 + a2 * s2 + a3 * s3 + a4 * s4 + a5 * s5 + dither;
            let is_pos = sigma >= 0.0;
            y = if is_pos { 1.0 } else { -1.0 };
            // Sony DSF Spec v1.01 (bits_per_sample = 1): LSB-first (bit 0 = earliest sample)
            byte_val |= (is_pos as u8) << bit;
        }
        ch_out[byte_idx] = byte_val;
    }

    st.s1 = s1; st.s2 = s2; st.s3 = s3; st.s4 = s4; st.s5 = s5; st.y = y;
}

fn modulate_channel7(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    num_blocks: usize,
    inv_ratio: f64,
    p: Ciff7Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    gf: Option<&FirFilter>,
    poly_phases: Option<&PolyphaseBank>,
    phase_name: &str,
    w_period: usize,
    st: &mut ChanState7,
    ch_out: &mut [u8],
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: runtime-checked AVX2 + FMA support
        unsafe {
            modulate_channel7_avx2(
                pcm, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, ditherer, gf, poly_phases, phase_name,
                w_period, st, ch_out,
            );
        }
        return;
    }
    modulate_channel7_core(
        pcm, in_len, start_bit, num_blocks, inv_ratio, p,
        dither_type, ditherer, gf, poly_phases, phase_name,
        w_period, st, ch_out,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn modulate_channel7_avx2(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    num_blocks: usize,
    inv_ratio: f64,
    p: Ciff7Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    gf: Option<&FirFilter>,
    poly_phases: Option<&PolyphaseBank>,
    phase_name: &str,
    w_period: usize,
    st: &mut ChanState7,
    ch_out: &mut [u8],
) {
    modulate_channel7_core(
        pcm, in_len, start_bit, num_blocks, inv_ratio, p,
        dither_type, ditherer, gf, poly_phases, phase_name,
        w_period, st, ch_out,
    );
}

#[inline(always)]
fn modulate_channel7_core(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    num_blocks: usize,
    inv_ratio: f64,
    p: Ciff7Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    gf: Option<&FirFilter>,
    poly_phases: Option<&PolyphaseBank>,
    phase_name: &str,
    w_period: usize,
    st: &mut ChanState7,
    ch_out: &mut [u8],
) {
    let c1 = CIFFR_7_C[0]; let c2 = CIFFR_7_C[1]; let c3 = CIFFR_7_C[2]; let c4 = CIFFR_7_C[3];
    let c5 = CIFFR_7_C[4]; let c6 = CIFFR_7_C[5]; let c7 = CIFFR_7_C[6];
    let g1 = p.g1; let g2 = p.g2; let g3 = p.g3;
    let leak = p.leak;
    let a1 = p.a[0]; let a2 = p.a[1]; let a3 = p.a[2]; let a4 = p.a[3]; let a5 = p.a[4]; let a6 = p.a[5]; let a7 = p.a[6];
    let scale = CIFFR_7_SCALE;
    let clamp = CIFFR_7_CLAMP;

    let mut s1 = st.s1; let mut s2 = st.s2; let mut s3 = st.s3; let mut s4 = st.s4;
    let mut s5 = st.s5; let mut s6 = st.s6; let mut s7 = st.s7; let mut y = st.y;
    let total_bytes = num_blocks * DSD_BLOCK_SIZE;

    if gf.is_none() && w_period > 0 {
        let s1b_stage = upsample_stage1b_4x_slice(pcm, in_len, start_bit, total_bytes, w_period);
        let (pcm, in_len, start_bit, w_period) = if let Some((ref buf, sb, wp)) = s1b_stage {
            (buf.as_slice(), buf.len(), sb, wp)
        } else {
            (pcm, in_len, start_bit, w_period)
        };
        // Ultra-fast Forward-Difference Quintic + Register-local PRNG + Per-byte stability guard
        let inv_w = 1.0 / w_period as f64;
        let mut cur_idx = start_bit / w_period;
        let mut cur_phi = start_bit - cur_idx * w_period;
        let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5) =
            load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
        for _ in 0..cur_phi {
            r0 += r1;
            r1 += r2;
            r2 += r3;
            r3 += r4;
            r4 += r5;
        }
        let mut rng = ditherer.rng;
        let mut prev_gauss = ditherer.prev_gauss;
        let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
        let use_no_dither = matches!(dither_type, DitherType::None);

        for byte_idx in 0..total_bytes {
            let mut byte_val = 0u8;
            for bit in 0..8 {
                let u = r0;
                r0 += r1;
                r1 += r2;
                r2 += r3;
                r3 += r4;
                r4 += r5;

                cur_phi += 1;
                if cur_phi == w_period {
                    cur_phi = 0;
                    cur_idx += 1;
                    let d = load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
                    r0 = d.0; r1 = d.1; r2 = d.2; r3 = d.3; r4 = d.4; r5 = d.5;
                }

                s1 = s1 * leak + c1 * (u - y);
                s2 = s2 * leak + c2 * s1 - g1 * s3;
                s3 = s3 * leak + c3 * s2;
                s4 = s4 * leak + c4 * s3 - g2 * s5;
                s5 = s5 * leak + c5 * s4;
                s6 = s6 * leak + c6 * s5 - g3 * s7;
                s7 = s7 * leak + c7 * s6;

                let dither = if use_fast_gauss {
                    next_reg_hp_gauss(&mut rng, &mut prev_gauss)
                } else if use_no_dither {
                    0.0
                } else {
                    ditherer.next_dither(dither_type)
                };
                let sigma = u + a1 * s1 + a2 * s2 + a3 * s3 + a4 * s4 + a5 * s5 + a6 * s6 + a7 * s7 + dither;
                let is_pos = sigma >= 0.0;
                y = if is_pos { 1.0 } else { -1.0 };
                // Sony DSF Spec v1.01 (bits_per_sample = 1): LSB-first (bit 0 = earliest sample)
                byte_val |= (is_pos as u8) << bit;
            }
            if s1.abs() > clamp || s7.abs() > clamp || !s7.is_finite() {
                s1 = s1.clamp(-clamp, clamp);
                s2 = s2.clamp(-clamp, clamp);
                s3 = s3.clamp(-clamp, clamp);
                s4 = s4.clamp(-clamp, clamp);
                s5 = s5.clamp(-clamp, clamp);
                s6 = s6.clamp(-clamp, clamp);
                s7 = s7.clamp(-clamp, clamp);
            }
            ch_out[byte_idx] = byte_val;
        }

        if use_fast_gauss {
            ditherer.rng = rng;
            ditherer.prev_gauss = prev_gauss;
        }
        st.s1 = s1; st.s2 = s2; st.s3 = s3; st.s4 = s4;
        st.s5 = s5; st.s6 = s6; st.s7 = s7; st.y = y;
        return;
    }

    // General path (FIR or non-integer ratio Hermite)
    let ratio = 1.0 / inv_ratio;
    let is_min_phase = phase_name.contains("min");
    for byte_idx in 0..total_bytes {
        let mut byte_val = 0u8;
        let base_sample = start_bit + (byte_idx << 3);
        for bit in 0..8 {
            let out_idx = base_sample + bit;
            let raw = if let Some(gf_ref) = gf {
                if let Some(phases) = poly_phases {
                    let phi = out_idx % phases.p;
                    let entry = &phases.entries[phi];
                    let k_base = entry.k0 + (out_idx / phases.p) as i32 * phases.q as i32;
                    let t = entry.t;
                    if k_base >= 0 && (k_base as usize + t) <= in_len {
                        let mut acc = 0.0;
                        let start = k_base as usize;
                        for j in 0..t {
                            acc += pcm[start + j] * entry.g[j];
                        }
                        acc
                    } else {
                        fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                    }
                } else {
                    fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                }
            } else {
                let t_src = out_idx as f64 * inv_ratio;
                let idx = t_src.floor() as usize;
                let frac = t_src - idx as f64;
                let p1 = if idx < in_len { pcm[idx] } else { 0.0 };
                let p2 = if idx + 1 < in_len { pcm[idx + 1] } else { 0.0 };
                let p0 = if idx > 0 && idx - 1 < in_len { pcm[idx - 1] } else { p1 };
                let p3 = if idx + 2 < in_len { pcm[idx + 2] } else { p2 };
                if is_min_phase {
                    interpolate_minimum(p0, p1, p2, p3, frac)
                } else {
                    interpolate_linear(p0, p1, p2, p3, frac)
                }
            };

            let u = raw * scale;
            s1 = (s1 * leak + c1 * (u - y)).clamp(-clamp, clamp);
            s2 = (s2 * leak + c2 * s1 - g1 * s3).clamp(-clamp, clamp);
            s3 = (s3 * leak + c3 * s2).clamp(-clamp, clamp);
            s4 = (s4 * leak + c4 * s3 - g2 * s5).clamp(-clamp, clamp);
            s5 = (s5 * leak + c5 * s4).clamp(-clamp, clamp);
            s6 = (s6 * leak + c6 * s5 - g3 * s7).clamp(-clamp, clamp);
            s7 = (s7 * leak + c7 * s6).clamp(-clamp, clamp);

            let dither = ditherer.next_dither(dither_type);
            let sigma = u + a1 * s1 + a2 * s2 + a3 * s3 + a4 * s4 + a5 * s5 + a6 * s6 + a7 * s7 + dither;
            let is_pos = sigma >= 0.0;
            y = if is_pos { 1.0 } else { -1.0 };
            // Sony DSF Spec v1.01 (bits_per_sample = 1): LSB-first (bit 0 = earliest sample)
            byte_val |= (is_pos as u8) << bit;
        }
        ch_out[byte_idx] = byte_val;
    }

    st.s1 = s1; st.s2 = s2; st.s3 = s3; st.s4 = s4;
    st.s5 = s5; st.s6 = s6; st.s7 = s7; st.y = y;
}

impl DsdModulator {
    pub fn new(order: u8, phase_name: &str, dither: DitherType, gf: Option<FirFilter>) -> Self {
        let poly_phases = gf.as_ref().and_then(|f| f.poly_phases.clone().or_else(|| crate::fir::build_fir_phases(f)));
        Self {
            order: match order {
                7 => 7,
                50 => 50, // ASDM5EC (5th-order H_inf=1.88 M=4/L=32 Trellis Enhanced Correction)
                55 => 55, // ASDM5EC-super 512+fs (5th-order dual-band asymmetric 14.5k/36kHz M=4/L=32 Trellis)
                70 => 70, // ASDM7EC (7th-order H_inf=1.78 M=4/L=32 Trellis Enhanced Correction)
                75 => 75, // ASDM7EC-super 512+fs (7th-order dual-band asymmetric 9.5k/18.5k/38kHz M=4/L=32 Trellis)
                78 => 78, // ASDM7EC-ul (7th-order Ultra-Light H_inf=1.58/1.56 M=2/L=16 128-bit XMM Trellis)
                79 => 79, // Trellis7-M8 (Experimental M=8/L=64 Lookahead 7th-order Trellis with anti-ISI)
                _ => 5,
            },
            dither_type: dither,
            dsd_ditherer: DsdDitherer::new(),
            gf,
            poly_phases,
            phase_name: phase_name.to_string(),
            dsd_rate: None,
            s1_l: 0.0, s2_l: 0.0, s3_l: 0.0, s4_l: 0.0, s5_l: 0.0, y_l: 0.0,
            s1_r: 0.0, s2_r: 0.0, s3_r: 0.0, s4_r: 0.0, s5_r: 0.0, y_r: 0.0,
            s6_l: 0.0, s7_l: 0.0,
            s6_r: 0.0, s7_r: 0.0,
            beam5_l: TrellisPath5::init_beam(),
            beam5_r: TrellisPath5::init_beam(),
            beam7_l: TrellisPath7::init_beam(),
            beam7_r: TrellisPath7::init_beam(),
            beam7_ul_l: TrellisPath7::init_beam_ul(),
            beam7_ul_r: TrellisPath7::init_beam_ul(),
            beam7_m8_l: TrellisPath7::init_beam_m8(),
            beam7_m8_r: TrellisPath7::init_beam_m8(),
            left_out: Vec::new(),
            right_out: Vec::new(),
            lane_worker: None,
        }
    }

    /// Explicitly set the target DSD sample rate so resonator notch coefficients match the true OSR
    /// even when the PCM input has already been pre-upsampled (e.g. 352.8 kHz / 384 kHz Stage 1).
    pub fn set_dsd_rate(&mut self, dsd_rate: u32) {
        self.dsd_rate = Some(dsd_rate);
    }

    pub fn reset_state(&mut self) {
        self.dsd_ditherer = DsdDitherer::new();
        self.s1_l = 0.0; self.s2_l = 0.0; self.s3_l = 0.0; self.s4_l = 0.0; self.s5_l = 0.0; self.y_l = 0.0;
        self.s1_r = 0.0; self.s2_r = 0.0; self.s3_r = 0.0; self.s4_r = 0.0; self.s5_r = 0.0; self.y_r = 0.0;
        self.s6_l = 0.0; self.s7_l = 0.0;
        self.s6_r = 0.0; self.s7_r = 0.0;
        self.beam5_l = TrellisPath5::init_beam();
        self.beam5_r = TrellisPath5::init_beam();
        self.beam7_l = TrellisPath7::init_beam();
        self.beam7_r = TrellisPath7::init_beam();
        self.beam7_ul_l = TrellisPath7::init_beam_ul();
        self.beam7_ul_r = TrellisPath7::init_beam_ul();
        self.beam7_m8_l = TrellisPath7::init_beam_m8();
        self.beam7_m8_r = TrellisPath7::init_beam_m8();
    }

    /// Process input PCM stereo arrays (length `in_len`), modulating `num_blocks` DSF channel blocks (4096 bytes each).
    /// Output buffer format: interleaved block pairs (4096 bytes Left, 4096 bytes Right) for each block.
    pub fn run_blocks(
        &mut self,
        left: &[f64],
        right: &[f64],
        in_len: usize,
        start_bit: usize,
        num_blocks: usize,
        inv_ratio: f64,
        out: &mut [u8],
    ) {
        if num_blocks == 0 {
            return;
        }
        match self.order {
            7 => self.run_blocks7(left, right, in_len, start_bit, num_blocks, inv_ratio, out),
            50 | 55 => self.run_blocks5_ec(left, right, in_len, start_bit, num_blocks, inv_ratio, out),
            70 | 75 => self.run_blocks7_ec(left, right, in_len, start_bit, num_blocks, inv_ratio, out),
            78 => self.run_blocks7_ec_ul(left, right, in_len, start_bit, num_blocks, inv_ratio, out),
            79 => self.run_blocks7_trellis_m8(left, right, in_len, start_bit, num_blocks, inv_ratio, out),
            _ => self.run_blocks5(left, right, in_len, start_bit, num_blocks, inv_ratio, out),
        }
    }

    fn run_blocks5(
        &mut self,
        left: &[f64],
        right: &[f64],
        in_len: usize,
        start_bit: usize,
        num_blocks: usize,
        inv_ratio: f64,
        out: &mut [u8],
    ) {
        let osr = self.dsd_rate.map(|r| r as f64 / 44100.0).unwrap_or_else(|| 1.0 / inv_ratio);
        let p = get_ciff5_params_for_osr(osr);

        let ratio = 1.0 / inv_ratio;
        let is_exact_frac = (ratio - ratio.round()).abs() < 1e-9;
        let w_period = if is_exact_frac && ratio >= 1.0 && ratio <= 1024.0 { ratio.round() as usize } else { 0 };

        let mut st_l = ChanState5 { s1: self.s1_l, s2: self.s2_l, s3: self.s3_l, s4: self.s4_l, s5: self.s5_l, y: self.y_l };
        let mut st_r = ChanState5 { s1: self.s1_r, s2: self.s2_r, s3: self.s3_r, s4: self.s4_r, s5: self.s5_r, y: self.y_r };

        let ch_bytes = num_blocks * DSD_BLOCK_SIZE;
        self.left_out.resize(ch_bytes, 0);
        self.right_out.resize(ch_bytes, 0);
        if num_blocks >= 2 && self.lane_worker.is_none() {
            self.lane_worker = Some(DsdLaneWorker::spawn());
        }
        let left_out = self.left_out.as_mut_slice();
        let right_out = self.right_out.as_mut_slice();

        let dither_type = self.dither_type;
        let gf = self.gf.as_ref();
        let poly_phases = self.poly_phases.as_ref();
        let phase_name = self.phase_name.as_str();
        let dither_l = &mut self.dsd_ditherer.left;
        let dither_r = &mut self.dsd_ditherer.right;

        if num_blocks >= 2 {
            if let Some(worker) = self.lane_worker.as_ref() {
                worker.run_parallel(
                    || {
                        modulate_channel5(
                            left, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_l, gf, poly_phases, phase_name,
                            w_period, &mut st_l, left_out,
                        );
                    },
                    || {
                        modulate_channel5(
                            right, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_r, gf, poly_phases, phase_name,
                            w_period, &mut st_r, right_out,
                        );
                    },
                );
            }
        } else {
            modulate_channel5(
                left, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_l, gf, poly_phases, phase_name,
                w_period, &mut st_l, left_out,
            );
            modulate_channel5(
                right, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_r, gf, poly_phases, phase_name,
                w_period, &mut st_r, right_out,
            );
        }

        for b in 0..num_blocks {
            let src_off = b * DSD_BLOCK_SIZE;
            let dst_off = b * 2 * DSD_BLOCK_SIZE;
            out[dst_off..dst_off + DSD_BLOCK_SIZE].copy_from_slice(&left_out[src_off..src_off + DSD_BLOCK_SIZE]);
            out[dst_off + DSD_BLOCK_SIZE..dst_off + 2 * DSD_BLOCK_SIZE].copy_from_slice(&right_out[src_off..src_off + DSD_BLOCK_SIZE]);
        }

        self.s1_l = st_l.s1; self.s2_l = st_l.s2; self.s3_l = st_l.s3; self.s4_l = st_l.s4; self.s5_l = st_l.s5; self.y_l = st_l.y;
        self.s1_r = st_r.s1; self.s2_r = st_r.s2; self.s3_r = st_r.s3; self.s4_r = st_r.s4; self.s5_r = st_r.s5; self.y_r = st_r.y;
    }

    fn run_blocks7(
        &mut self,
        left: &[f64],
        right: &[f64],
        in_len: usize,
        start_bit: usize,
        num_blocks: usize,
        inv_ratio: f64,
        out: &mut [u8],
    ) {
        let osr = self.dsd_rate.map(|r| r as f64 / 44100.0).unwrap_or_else(|| 1.0 / inv_ratio);
        let p = get_ciff7_params_for_osr(osr);

        let ratio = 1.0 / inv_ratio;
        let is_exact_frac = (ratio - ratio.round()).abs() < 1e-9;
        let w_period = if is_exact_frac && ratio >= 1.0 && ratio <= 1024.0 { ratio.round() as usize } else { 0 };

        let mut st_l = ChanState7 {
            s1: self.s1_l, s2: self.s2_l, s3: self.s3_l, s4: self.s4_l,
            s5: self.s5_l, s6: self.s6_l, s7: self.s7_l, y: self.y_l,
        };
        let mut st_r = ChanState7 {
            s1: self.s1_r, s2: self.s2_r, s3: self.s3_r, s4: self.s4_r,
            s5: self.s5_r, s6: self.s6_r, s7: self.s7_r, y: self.y_r,
        };

        let ch_bytes = num_blocks * DSD_BLOCK_SIZE;
        self.left_out.resize(ch_bytes, 0);
        self.right_out.resize(ch_bytes, 0);
        if num_blocks >= 2 && self.lane_worker.is_none() {
            self.lane_worker = Some(DsdLaneWorker::spawn());
        }
        let left_out = self.left_out.as_mut_slice();
        let right_out = self.right_out.as_mut_slice();

        let dither_type = self.dither_type;
        let gf = self.gf.as_ref();
        let poly_phases = self.poly_phases.as_ref();
        let phase_name = self.phase_name.as_str();
        let dither_l = &mut self.dsd_ditherer.left;
        let dither_r = &mut self.dsd_ditherer.right;

        if num_blocks >= 2 {
            if let Some(worker) = self.lane_worker.as_ref() {
                worker.run_parallel(
                    || {
                        modulate_channel7(
                            left, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_l, gf, poly_phases, phase_name,
                            w_period, &mut st_l, left_out,
                        );
                    },
                    || {
                        modulate_channel7(
                            right, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_r, gf, poly_phases, phase_name,
                            w_period, &mut st_r, right_out,
                        );
                    },
                );
            }
        } else {
            modulate_channel7(
                left, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_l, gf, poly_phases, phase_name,
                w_period, &mut st_l, left_out,
            );
            modulate_channel7(
                right, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_r, gf, poly_phases, phase_name,
                w_period, &mut st_r, right_out,
            );
        }

        for b in 0..num_blocks {
            let src_off = b * DSD_BLOCK_SIZE;
            let dst_off = b * 2 * DSD_BLOCK_SIZE;
            out[dst_off..dst_off + DSD_BLOCK_SIZE].copy_from_slice(&left_out[src_off..src_off + DSD_BLOCK_SIZE]);
            out[dst_off + DSD_BLOCK_SIZE..dst_off + 2 * DSD_BLOCK_SIZE].copy_from_slice(&right_out[src_off..src_off + DSD_BLOCK_SIZE]);
        }

        self.s1_l = st_l.s1; self.s2_l = st_l.s2; self.s3_l = st_l.s3; self.s4_l = st_l.s4;
        self.s5_l = st_l.s5; self.s6_l = st_l.s6; self.s7_l = st_l.s7; self.y_l = st_l.y;

        self.s1_r = st_r.s1; self.s2_r = st_r.s2; self.s3_r = st_r.s3; self.s4_r = st_r.s4;
        self.s5_r = st_r.s5; self.s6_r = st_r.s6; self.s7_r = st_r.s7; self.y_r = st_r.y;
    }

    fn run_blocks5_ec(
        &mut self,
        left: &[f64],
        right: &[f64],
        in_len: usize,
        start_bit: usize,
        num_blocks: usize,
        inv_ratio: f64,
        out: &mut [u8],
    ) {
        let osr = self.dsd_rate.map(|r| r as f64 / 44100.0).unwrap_or_else(|| 1.0 / inv_ratio);
        let p = if self.order == 55 {
            get_asdm5ec_super512_params_for_osr(osr)
        } else {
            get_asdm5ec_params_for_osr(osr)
        };

        let ratio = 1.0 / inv_ratio;
        let is_exact_frac = (ratio - ratio.round()).abs() < 1e-9;
        let w_period = if is_exact_frac && ratio >= 1.0 && ratio <= 1024.0 { ratio.round() as usize } else { 0 };

        let mut beam_l = self.beam5_l;
        let mut beam_r = self.beam5_r;

        let ch_bytes = num_blocks * DSD_BLOCK_SIZE;
        self.left_out.resize(ch_bytes, 0);
        self.right_out.resize(ch_bytes, 0);
        if num_blocks >= 2 && self.lane_worker.is_none() {
            self.lane_worker = Some(DsdLaneWorker::spawn());
        }
        let left_out = self.left_out.as_mut_slice();
        let right_out = self.right_out.as_mut_slice();

        let dither_type = self.dither_type;
        let gf = self.gf.as_ref();
        let poly_phases = self.poly_phases.as_ref();
        let phase_name = self.phase_name.as_str();
        let dither_l = &mut self.dsd_ditherer.left;
        let dither_r = &mut self.dsd_ditherer.right;

        if num_blocks >= 2 {
            if let Some(worker) = self.lane_worker.as_ref() {
                worker.run_parallel(
                    || {
                        modulate_channel5_ec(
                            left, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_l, gf, poly_phases, phase_name,
                            w_period, &mut beam_l, left_out,
                        );
                    },
                    || {
                        modulate_channel5_ec(
                            right, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_r, gf, poly_phases, phase_name,
                            w_period, &mut beam_r, right_out,
                        );
                    },
                );
            }
        } else {
            modulate_channel5_ec(
                left, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_l, gf, poly_phases, phase_name,
                w_period, &mut beam_l, left_out,
            );
            modulate_channel5_ec(
                right, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_r, gf, poly_phases, phase_name,
                w_period, &mut beam_r, right_out,
            );
        }

        for b in 0..num_blocks {
            let src_off = b * DSD_BLOCK_SIZE;
            let dst_off = b * 2 * DSD_BLOCK_SIZE;
            out[dst_off..dst_off + DSD_BLOCK_SIZE].copy_from_slice(&left_out[src_off..src_off + DSD_BLOCK_SIZE]);
            out[dst_off + DSD_BLOCK_SIZE..dst_off + 2 * DSD_BLOCK_SIZE].copy_from_slice(&right_out[src_off..src_off + DSD_BLOCK_SIZE]);
        }

        self.beam5_l = beam_l;
        self.beam5_r = beam_r;
        self.s1_l = beam_l[0].s1; self.s2_l = beam_l[0].s2; self.s3_l = beam_l[0].s3;
        self.s4_l = beam_l[0].s4; self.s5_l = beam_l[0].s5; self.y_l = beam_l[0].y;
        self.s1_r = beam_r[0].s1; self.s2_r = beam_r[0].s2; self.s3_r = beam_r[0].s3;
        self.s4_r = beam_r[0].s4; self.s5_r = beam_r[0].s5; self.y_r = beam_r[0].y;
    }

    fn run_blocks7_ec(
        &mut self,
        left: &[f64],
        right: &[f64],
        in_len: usize,
        start_bit: usize,
        num_blocks: usize,
        inv_ratio: f64,
        out: &mut [u8],
    ) {
        let osr = self.dsd_rate.map(|r| r as f64 / 44100.0).unwrap_or_else(|| 1.0 / inv_ratio);
        let p = if self.order == 75 {
            get_asdm7ec_super512_params_for_osr(osr)
        } else {
            get_asdm7ec_params_for_osr(osr)
        };

        let ratio = 1.0 / inv_ratio;
        let is_exact_frac = (ratio - ratio.round()).abs() < 1e-9;
        let w_period = if is_exact_frac && ratio >= 1.0 && ratio <= 1024.0 { ratio.round() as usize } else { 0 };

        let mut beam_l = self.beam7_l;
        let mut beam_r = self.beam7_r;

        let ch_bytes = num_blocks * DSD_BLOCK_SIZE;
        self.left_out.resize(ch_bytes, 0);
        self.right_out.resize(ch_bytes, 0);
        if num_blocks >= 2 && self.lane_worker.is_none() {
            self.lane_worker = Some(DsdLaneWorker::spawn());
        }
        let left_out = self.left_out.as_mut_slice();
        let right_out = self.right_out.as_mut_slice();

        let dither_type = self.dither_type;
        let gf = self.gf.as_ref();
        let poly_phases = self.poly_phases.as_ref();
        let phase_name = self.phase_name.as_str();
        let dither_l = &mut self.dsd_ditherer.left;
        let dither_r = &mut self.dsd_ditherer.right;

        if num_blocks >= 2 {
            if let Some(worker) = self.lane_worker.as_ref() {
                worker.run_parallel(
                    || {
                        modulate_channel7_ec(
                            left, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_l, gf, poly_phases, phase_name,
                            w_period, &mut beam_l, left_out,
                        );
                    },
                    || {
                        modulate_channel7_ec(
                            right, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_r, gf, poly_phases, phase_name,
                            w_period, &mut beam_r, right_out,
                        );
                    },
                );
            }
        } else {
            modulate_channel7_ec(
                left, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_l, gf, poly_phases, phase_name,
                w_period, &mut beam_l, left_out,
            );
            modulate_channel7_ec(
                right, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_r, gf, poly_phases, phase_name,
                w_period, &mut beam_r, right_out,
            );
        }

        for b in 0..num_blocks {
            let src_off = b * DSD_BLOCK_SIZE;
            let dst_off = b * 2 * DSD_BLOCK_SIZE;
            out[dst_off..dst_off + DSD_BLOCK_SIZE].copy_from_slice(&left_out[src_off..src_off + DSD_BLOCK_SIZE]);
            out[dst_off + DSD_BLOCK_SIZE..dst_off + 2 * DSD_BLOCK_SIZE].copy_from_slice(&right_out[src_off..src_off + DSD_BLOCK_SIZE]);
        }

        self.beam7_l = beam_l;
        self.beam7_r = beam_r;
        self.s1_l = beam_l[0].s1; self.s2_l = beam_l[0].s2; self.s3_l = beam_l[0].s3; self.s4_l = beam_l[0].s4;
        self.s5_l = beam_l[0].s5; self.s6_l = beam_l[0].s6; self.s7_l = beam_l[0].s7; self.y_l = beam_l[0].y;
        self.s1_r = beam_r[0].s1; self.s2_r = beam_r[0].s2; self.s3_r = beam_r[0].s3; self.s4_r = beam_r[0].s4;
        self.s5_r = beam_r[0].s5; self.s6_r = beam_r[0].s6; self.s7_r = beam_r[0].s7; self.y_r = beam_r[0].y;
    }

    fn run_blocks7_ec_ul(
        &mut self,
        left: &[f64],
        right: &[f64],
        in_len: usize,
        start_bit: usize,
        num_blocks: usize,
        inv_ratio: f64,
        out: &mut [u8],
    ) {
        let osr = self.dsd_rate.map(|r| r as f64 / 44100.0).unwrap_or_else(|| 1.0 / inv_ratio);
        let p = get_asdm7ec_ul_params_for_osr(osr);

        let ratio = 1.0 / inv_ratio;
        let is_exact_frac = (ratio - ratio.round()).abs() < 1e-9;
        let w_period = if is_exact_frac && ratio >= 1.0 && ratio <= 1024.0 { ratio.round() as usize } else { 0 };

        let mut beam_l = self.beam7_ul_l;
        let mut beam_r = self.beam7_ul_r;

        let ch_bytes = num_blocks * DSD_BLOCK_SIZE;
        self.left_out.resize(ch_bytes, 0);
        self.right_out.resize(ch_bytes, 0);
        if num_blocks >= 2 && self.lane_worker.is_none() {
            self.lane_worker = Some(DsdLaneWorker::spawn());
        }
        let left_out = self.left_out.as_mut_slice();
        let right_out = self.right_out.as_mut_slice();

        let dither_type = self.dither_type;
        let gf = self.gf.as_ref();
        let poly_phases = self.poly_phases.as_ref();
        let phase_name = self.phase_name.as_str();
        let dither_l = &mut self.dsd_ditherer.left;
        let dither_r = &mut self.dsd_ditherer.right;

        if num_blocks >= 2 {
            if let Some(worker) = self.lane_worker.as_ref() {
                worker.run_parallel(
                    || {
                        modulate_channel7_ec_ul(
                            left, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_l, gf, poly_phases, phase_name,
                            w_period, &mut beam_l, left_out,
                        );
                    },
                    || {
                        modulate_channel7_ec_ul(
                            right, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_r, gf, poly_phases, phase_name,
                            w_period, &mut beam_r, right_out,
                        );
                    },
                );
            }
        } else {
            modulate_channel7_ec_ul(
                left, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_l, gf, poly_phases, phase_name,
                w_period, &mut beam_l, left_out,
            );
            modulate_channel7_ec_ul(
                right, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_r, gf, poly_phases, phase_name,
                w_period, &mut beam_r, right_out,
            );
        }

        for b in 0..num_blocks {
            let src_off = b * DSD_BLOCK_SIZE;
            let dst_off = b * 2 * DSD_BLOCK_SIZE;
            out[dst_off..dst_off + DSD_BLOCK_SIZE].copy_from_slice(&left_out[src_off..src_off + DSD_BLOCK_SIZE]);
            out[dst_off + DSD_BLOCK_SIZE..dst_off + 2 * DSD_BLOCK_SIZE].copy_from_slice(&right_out[src_off..src_off + DSD_BLOCK_SIZE]);
        }

        self.beam7_ul_l = beam_l;
        self.beam7_ul_r = beam_r;
        self.s1_l = beam_l[0].s1; self.s2_l = beam_l[0].s2; self.s3_l = beam_l[0].s3; self.s4_l = beam_l[0].s4;
        self.s5_l = beam_l[0].s5; self.s6_l = beam_l[0].s6; self.s7_l = beam_l[0].s7; self.y_l = beam_l[0].y;
        self.s1_r = beam_r[0].s1; self.s2_r = beam_r[0].s2; self.s3_r = beam_r[0].s3; self.s4_r = beam_r[0].s4;
        self.s5_r = beam_r[0].s5; self.s6_r = beam_r[0].s6; self.s7_r = beam_r[0].s7; self.y_r = beam_r[0].y;
    }

    fn run_blocks7_trellis_m8(
        &mut self,
        left: &[f64],
        right: &[f64],
        in_len: usize,
        start_bit: usize,
        num_blocks: usize,
        inv_ratio: f64,
        out: &mut [u8],
    ) {
        let osr = self.dsd_rate.map(|r| r as f64 / 44100.0).unwrap_or_else(|| 1.0 / inv_ratio);
        let p = get_trellis7_m8_super_params_for_osr(osr);

        let ratio = 1.0 / inv_ratio;
        let is_exact_frac = (ratio - ratio.round()).abs() < 1e-9;
        let w_period = if is_exact_frac && ratio >= 1.0 && ratio <= 1024.0 { ratio.round() as usize } else { 0 };

        let mut beam_l = self.beam7_m8_l;
        let mut beam_r = self.beam7_m8_r;

        let ch_bytes = num_blocks * DSD_BLOCK_SIZE;
        self.left_out.resize(ch_bytes, 0);
        self.right_out.resize(ch_bytes, 0);
        if num_blocks >= 2 && self.lane_worker.is_none() {
            self.lane_worker = Some(DsdLaneWorker::spawn());
        }
        let left_out = self.left_out.as_mut_slice();
        let right_out = self.right_out.as_mut_slice();

        let dither_type = self.dither_type;
        let gf = self.gf.as_ref();
        let poly_phases = self.poly_phases.as_ref();
        let phase_name = self.phase_name.as_str();
        let dither_l = &mut self.dsd_ditherer.left;
        let dither_r = &mut self.dsd_ditherer.right;

        if num_blocks >= 2 {
            if let Some(worker) = self.lane_worker.as_ref() {
                worker.run_parallel(
                    || {
                        modulate_channel7_trellis_m8(
                            left, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_l, gf, poly_phases, phase_name,
                            w_period, &mut beam_l, left_out,
                        );
                    },
                    || {
                        modulate_channel7_trellis_m8(
                            right, in_len, start_bit, num_blocks, inv_ratio, p,
                            dither_type, dither_r, gf, poly_phases, phase_name,
                            w_period, &mut beam_r, right_out,
                        );
                    },
                );
            }
        } else {
            modulate_channel7_trellis_m8(
                left, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_l, gf, poly_phases, phase_name,
                w_period, &mut beam_l, left_out,
            );
            modulate_channel7_trellis_m8(
                right, in_len, start_bit, num_blocks, inv_ratio, p,
                dither_type, dither_r, gf, poly_phases, phase_name,
                w_period, &mut beam_r, right_out,
            );
        }

        for b in 0..num_blocks {
            let src_off = b * DSD_BLOCK_SIZE;
            let dst_off = b * 2 * DSD_BLOCK_SIZE;
            out[dst_off..dst_off + DSD_BLOCK_SIZE].copy_from_slice(&left_out[src_off..src_off + DSD_BLOCK_SIZE]);
            out[dst_off + DSD_BLOCK_SIZE..dst_off + 2 * DSD_BLOCK_SIZE].copy_from_slice(&right_out[src_off..src_off + DSD_BLOCK_SIZE]);
        }

        self.beam7_m8_l = beam_l;
        self.beam7_m8_r = beam_r;
        self.s1_l = beam_l[0].s1; self.s2_l = beam_l[0].s2; self.s3_l = beam_l[0].s3; self.s4_l = beam_l[0].s4;
        self.s5_l = beam_l[0].s5; self.s6_l = beam_l[0].s6; self.s7_l = beam_l[0].s7; self.y_l = beam_l[0].y;
        self.s1_r = beam_r[0].s1; self.s2_r = beam_r[0].s2; self.s3_r = beam_r[0].s3; self.s4_r = beam_r[0].s4;
        self.s5_r = beam_r[0].s5; self.s6_r = beam_r[0].s6; self.s7_r = beam_r[0].s7; self.y_r = beam_r[0].y;
    }
}

/// Stateful M-Algorithm (Beam-Search) Trellis step for ASDM5EC (M = 4 paths, L = 32 lookahead depth).
/// Minimizes accumulated (1/NTF)*(u - y) energy across the Trellis horizon, stabilizing H_inf = 1.85 NTF.
#[inline(always)]
fn trellis_step5(beam: &mut [TrellisPath5; EC_BEAM_WIDTH], u: f64, dither: f64, p: &Ciff5Coeffs) -> u8 {
    let c1 = CIFFR_5_C[0]; let c2 = CIFFR_5_C[1]; let c3 = CIFFR_5_C[2]; let c4 = CIFFR_5_C[3]; let c5 = CIFFR_5_C[4];
    let a1 = p.a[0]; let a2 = p.a[1]; let a3 = p.a[2]; let a4 = p.a[3]; let a5 = p.a[4];
    let g1 = p.g1; let g2 = p.g2;
    let leak = p.leak;

    let mut ns1 = [0.0f64; EC_BEAM_WIDTH];
    let mut ns2 = [0.0f64; EC_BEAM_WIDTH];
    let mut ns3 = [0.0f64; EC_BEAM_WIDTH];
    let mut ns4 = [0.0f64; EC_BEAM_WIDTH];
    let mut ns5 = [0.0f64; EC_BEAM_WIDTH];
    let mut nbits = [0u64; EC_BEAM_WIDTH];
    let mut costs = [1e30f64; EC_BEAM_WIDTH * 2];

    for k in 0..EC_BEAM_WIDTH {
        let path = &beam[k];
        if path.cost >= 1e29 {
            continue;
        }
        let s1 = path.s1 * leak + c1 * (u - path.y);
        let s2 = path.s2 * leak + c2 * s1 - g1 * path.s3;
        let s3 = path.s3 * leak + c3 * s2;
        let s4 = path.s4 * leak + c4 * s3 - g2 * path.s5;
        let s5 = path.s5 * leak + c5 * s4;
        let sigma = u + a1 * s1 + a2 * s2 + a3 * s3 + a4 * s4 + a5 * s5 + dither;

        let ex4 = (s4.abs() - 1.35).max(0.0);
        let ex5 = (s5.abs() - 1.35).max(0.0);
        let pen = 2.0 * (ex4 * ex4 + ex5 * ex5);

        let e_pos = sigma - 1.0;
        let e_neg = sigma + 1.0;
        let base = path.cost + pen;
        ns1[k] = s1; ns2[k] = s2; ns3[k] = s3; ns4[k] = s4; ns5[k] = s5;
        nbits[k] = path.bits << 1;
        costs[2 * k] = base + e_pos * e_pos;
        costs[2 * k + 1] = base + e_neg * e_neg;
    }

    for out_i in 0..EC_BEAM_WIDTH {
        let mut best_j = 0;
        let mut best_c = costs[0];
        for j in 1..(EC_BEAM_WIDTH * 2) {
            if costs[j] < best_c {
                best_c = costs[j];
                best_j = j;
            }
        }
        costs[best_j] = f64::INFINITY;
        let pk = best_j >> 1;
        let is_pos = (best_j & 1) == 0;
        beam[out_i] = TrellisPath5 {
            s1: ns1[pk], s2: ns2[pk], s3: ns3[pk], s4: ns4[pk], s5: ns5[pk],
            y: if is_pos { 1.0 } else { -1.0 },
            cost: best_c,
            bits: nbits[pk] | (is_pos as u64),
        };
    }

    let out_bit = ((beam[0].bits >> (EC_TRACEBACK - 1)) & 1) as u8;
    for path in beam.iter_mut().skip(1) {
        if (((path.bits >> (EC_TRACEBACK - 1)) & 1) as u8) != out_bit {
            path.cost = 1e30;
        }
    }
    out_bit
}

/// Stateful M-Algorithm (Beam-Search) Trellis step for ASDM7EC (M = 4 paths, L = 32 lookahead depth).
/// Minimizes accumulated (1/NTF)*(u - y) energy across the Trellis horizon, stabilizing H_inf = 1.75 NTF.
#[inline(always)]
fn trellis_step7(beam: &mut [TrellisPath7; EC_BEAM_WIDTH], u: f64, dither: f64, p: &Ciff7Coeffs) -> u8 {
    let c1 = CIFFR_7_C[0]; let c2 = CIFFR_7_C[1]; let c3 = CIFFR_7_C[2]; let c4 = CIFFR_7_C[3];
    let c5 = CIFFR_7_C[4]; let c6 = CIFFR_7_C[5]; let c7 = CIFFR_7_C[6];
    let a1 = p.a[0]; let a2 = p.a[1]; let a3 = p.a[2]; let a4 = p.a[3];
    let a5 = p.a[4]; let a6 = p.a[5]; let a7 = p.a[6];
    let g1 = p.g1; let g2 = p.g2; let g3 = p.g3;
    let leak = p.leak;

    let mut ns1 = [0.0f64; EC_BEAM_WIDTH];
    let mut ns2 = [0.0f64; EC_BEAM_WIDTH];
    let mut ns3 = [0.0f64; EC_BEAM_WIDTH];
    let mut ns4 = [0.0f64; EC_BEAM_WIDTH];
    let mut ns5 = [0.0f64; EC_BEAM_WIDTH];
    let mut ns6 = [0.0f64; EC_BEAM_WIDTH];
    let mut ns7 = [0.0f64; EC_BEAM_WIDTH];
    let mut nbits = [0u64; EC_BEAM_WIDTH];
    let mut costs = [1e30f64; EC_BEAM_WIDTH * 2];

    for k in 0..EC_BEAM_WIDTH {
        let path = &beam[k];
        if path.cost >= 1e29 {
            continue;
        }
        let s1 = path.s1 * leak + c1 * (u - path.y);
        let s2 = path.s2 * leak + c2 * s1 - g1 * path.s3;
        let s3 = path.s3 * leak + c3 * s2;
        let s4 = path.s4 * leak + c4 * s3 - g2 * path.s5;
        let s5 = path.s5 * leak + c5 * s4;
        let s6 = path.s6 * leak + c6 * s5 - g3 * path.s7;
        let s7 = path.s7 * leak + c7 * s6;
        let sigma = u + a1 * s1 + a2 * s2 + a3 * s3 + a4 * s4 + a5 * s5 + a6 * s6 + a7 * s7 + dither;

        let ex4 = (s4.abs() - 1.15).max(0.0);
        let ex5 = (s5.abs() - 1.15).max(0.0);
        let ex6 = (s6.abs() - 1.15).max(0.0);
        let ex7 = (s7.abs() - 1.15).max(0.0);
        let pen = 4.0 * (ex4 * ex4 + ex5 * ex5 + ex6 * ex6 + ex7 * ex7);

        let e_pos = sigma - 1.0;
        let e_neg = sigma + 1.0;
        let base = path.cost + pen;
        ns1[k] = s1; ns2[k] = s2; ns3[k] = s3; ns4[k] = s4;
        ns5[k] = s5; ns6[k] = s6; ns7[k] = s7;
        nbits[k] = path.bits << 1;
        costs[2 * k] = base + e_pos * e_pos;
        costs[2 * k + 1] = base + e_neg * e_neg;
    }

    for out_i in 0..EC_BEAM_WIDTH {
        let mut best_j = 0;
        let mut best_c = costs[0];
        for j in 1..(EC_BEAM_WIDTH * 2) {
            if costs[j] < best_c {
                best_c = costs[j];
                best_j = j;
            }
        }
        costs[best_j] = f64::INFINITY;
        let pk = best_j >> 1;
        let is_pos = (best_j & 1) == 0;
        beam[out_i] = TrellisPath7 {
            s1: ns1[pk], s2: ns2[pk], s3: ns3[pk], s4: ns4[pk],
            s5: ns5[pk], s6: ns6[pk], s7: ns7[pk],
            y: if is_pos { 1.0 } else { -1.0 },
            cost: best_c,
            bits: nbits[pk] | (is_pos as u64),
        };
    }

    let out_bit = ((beam[0].bits >> (EC_TRACEBACK - 1)) & 1) as u8;
    for path in beam.iter_mut().skip(1) {
        if (((path.bits >> (EC_TRACEBACK - 1)) & 1) as u8) != out_bit {
            path.cost = 1e30;
        }
    }
    out_bit
}

#[allow(clippy::too_many_arguments)]
fn modulate_channel5_ec(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    num_blocks: usize,
    inv_ratio: f64,
    p: Ciff5Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    gf: Option<&FirFilter>,
    poly_phases: Option<&PolyphaseBank>,
    phase_name: &str,
    w_period: usize,
    beam: &mut [TrellisPath5; EC_BEAM_WIDTH],
    ch_out: &mut [u8],
) {
    let total_bytes = num_blocks * DSD_BLOCK_SIZE;
    let scale = CIFFR_5_SCALE;
    let clamp = CIFFR_5_CLAMP;
    let ratio = 1.0 / inv_ratio;
    let is_min_phase = phase_name.contains("min");

    let mut rng = ditherer.rng;
        let mut prev_gauss = ditherer.prev_gauss;
    let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
    let use_no_dither = matches!(dither_type, DitherType::None);

    if gf.is_none() && w_period > 0 {
        let s1b_stage = upsample_stage1b_4x_slice(pcm, in_len, start_bit, total_bytes, w_period);
        let (pcm, in_len, start_bit, w_period) = if let Some((ref buf, sb, wp)) = s1b_stage {
            (buf.as_slice(), buf.len(), sb, wp)
        } else {
            (pcm, in_len, start_bit, w_period)
        };
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: runtime-checked AVX2 + FMA support
            unsafe {
                modulate_channel5_ec_avx2(
                    pcm, in_len, start_bit, total_bytes, p,
                    dither_type, ditherer, w_period, beam, ch_out,
                );
            }
            return;
        }
        let inv_w = 1.0 / w_period as f64;
        let mut cur_idx = start_bit / w_period;
        let mut cur_phi = start_bit - cur_idx * w_period;
        let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5) =
            load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
        for _ in 0..cur_phi {
            r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
        }

        for byte_idx in 0..total_bytes {
            let mut byte_val = 0u8;
            for bit in 0..8 {
                let u = r0;
                r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
                cur_phi += 1;
                if cur_phi == w_period {
                    cur_phi = 0;
                    cur_idx += 1;
                    let d = load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
                    r0 = d.0; r1 = d.1; r2 = d.2; r3 = d.3; r4 = d.4; r5 = d.5;
                }

                let dither = if use_fast_gauss {
                    next_reg_hp_gauss_trellis(&mut rng, &mut prev_gauss)
                } else if use_no_dither {
                    0.0
                } else {
                    ditherer.next_dither(dither_type)
                };
                let b = trellis_step5(beam, u, dither, &p);
                byte_val |= b << bit;
            }
            let base_cost = beam[0].cost;
            for path in beam.iter_mut() {
                if path.cost < 1e29 {
                    path.cost -= base_cost;
                }
                if path.s1.abs() > clamp || path.s5.abs() > clamp || !path.s5.is_finite() {
                    path.s1 = path.s1.clamp(-clamp, clamp);
                    path.s2 = path.s2.clamp(-clamp, clamp);
                    path.s3 = path.s3.clamp(-clamp, clamp);
                    path.s4 = path.s4.clamp(-clamp, clamp);
                    path.s5 = path.s5.clamp(-clamp, clamp);
                }
            }
            ch_out[byte_idx] = byte_val;
        }
    } else {
        for byte_idx in 0..total_bytes {
            let mut byte_val = 0u8;
            let base_sample = start_bit + (byte_idx << 3);
            for bit in 0..8 {
                let out_idx = base_sample + bit;
                let raw = if let Some(gf_ref) = gf {
                    if let Some(phases) = poly_phases {
                        let phi = out_idx % phases.p;
                        let entry = &phases.entries[phi];
                        let k_base = entry.k0 + (out_idx / phases.p) as i32 * phases.q as i32;
                        let t = entry.t;
                        if k_base >= 0 && (k_base as usize + t) <= in_len {
                            let mut acc = 0.0;
                            let start = k_base as usize;
                            for j in 0..t {
                                acc += pcm[start + j] * entry.g[j];
                            }
                            acc
                        } else {
                            fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                        }
                    } else {
                        fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                    }
                } else {
                    let t_src = out_idx as f64 * inv_ratio;
                    let k = t_src.floor() as usize;
                    let frac = t_src - k as f64;
                    let p1 = if k < in_len { pcm[k] } else { 0.0 };
                    let p2 = if k + 1 < in_len { pcm[k + 1] } else { 0.0 };
                    let p0 = if k > 0 && k - 1 < in_len { pcm[k - 1] } else { p1 };
                    let p3 = if k + 2 < in_len { pcm[k + 2] } else { p2 };
                    if is_min_phase {
                        interpolate_minimum(p0, p1, p2, p3, frac)
                    } else {
                        interpolate_linear(p0, p1, p2, p3, frac)
                    }
                };
                let u = raw * scale;
                let dither = if use_fast_gauss {
                    next_reg_hp_gauss_trellis(&mut rng, &mut prev_gauss)
                } else if use_no_dither {
                    0.0
                } else {
                    ditherer.next_dither(dither_type)
                };
                let b = trellis_step5(beam, u, dither, &p);
                byte_val |= b << bit;
            }
            let base_cost = beam[0].cost;
            for path in beam.iter_mut() {
                if path.cost < 1e29 {
                    path.cost -= base_cost;
                }
                if path.s1.abs() > clamp || path.s5.abs() > clamp || !path.s5.is_finite() {
                    path.s1 = path.s1.clamp(-clamp, clamp);
                    path.s2 = path.s2.clamp(-clamp, clamp);
                    path.s3 = path.s3.clamp(-clamp, clamp);
                    path.s4 = path.s4.clamp(-clamp, clamp);
                    path.s5 = path.s5.clamp(-clamp, clamp);
                }
            }
            ch_out[byte_idx] = byte_val;
        }
    }

    if use_fast_gauss {
        ditherer.rng = rng;
        ditherer.prev_gauss = prev_gauss;
    }
}

#[allow(clippy::too_many_arguments)]
fn modulate_channel7_ec(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    num_blocks: usize,
    inv_ratio: f64,
    p: Ciff7Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    gf: Option<&FirFilter>,
    poly_phases: Option<&PolyphaseBank>,
    phase_name: &str,
    w_period: usize,
    beam: &mut [TrellisPath7; EC_BEAM_WIDTH],
    ch_out: &mut [u8],
) {
    let total_bytes = num_blocks * DSD_BLOCK_SIZE;
    let scale = CIFFR_7_SCALE;
    let clamp = CIFFR_7_CLAMP;
    let ratio = 1.0 / inv_ratio;
    let is_min_phase = phase_name.contains("min");

    let mut rng = ditherer.rng;
        let mut prev_gauss = ditherer.prev_gauss;
    let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
    let use_no_dither = matches!(dither_type, DitherType::None);

    if gf.is_none() && w_period > 0 {
        let s1b_stage = upsample_stage1b_4x_slice(pcm, in_len, start_bit, total_bytes, w_period);
        let (pcm, in_len, start_bit, w_period) = if let Some((ref buf, sb, wp)) = s1b_stage {
            (buf.as_slice(), buf.len(), sb, wp)
        } else {
            (pcm, in_len, start_bit, w_period)
        };
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: runtime-checked AVX2 + FMA support
            unsafe {
                modulate_channel7_ec_avx2(
                    pcm, in_len, start_bit, total_bytes, p,
                    dither_type, ditherer, w_period, beam, ch_out,
                );
            }
            return;
        }
        let inv_w = 1.0 / w_period as f64;
        let mut cur_idx = start_bit / w_period;
        let mut cur_phi = start_bit - cur_idx * w_period;
        let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5) =
            load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
        for _ in 0..cur_phi {
            r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
        }

        for byte_idx in 0..total_bytes {
            let mut byte_val = 0u8;
            for bit in 0..8 {
                let u = r0;
                r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
                cur_phi += 1;
                if cur_phi == w_period {
                    cur_phi = 0;
                    cur_idx += 1;
                    let d = load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
                    r0 = d.0; r1 = d.1; r2 = d.2; r3 = d.3; r4 = d.4; r5 = d.5;
                }

                let dither = if use_fast_gauss {
                    next_reg_hp_gauss_trellis(&mut rng, &mut prev_gauss)
                } else if use_no_dither {
                    0.0
                } else {
                    ditherer.next_dither(dither_type)
                };
                let b = trellis_step7(beam, u, dither, &p);
                byte_val |= b << bit;
            }
            let base_cost = beam[0].cost;
            for path in beam.iter_mut() {
                if path.cost < 1e29 {
                    path.cost -= base_cost;
                }
                if path.s1.abs() > clamp || path.s7.abs() > clamp || !path.s7.is_finite() {
                    path.s1 = path.s1.clamp(-clamp, clamp);
                    path.s2 = path.s2.clamp(-clamp, clamp);
                    path.s3 = path.s3.clamp(-clamp, clamp);
                    path.s4 = path.s4.clamp(-clamp, clamp);
                    path.s5 = path.s5.clamp(-clamp, clamp);
                    path.s6 = path.s6.clamp(-clamp, clamp);
                    path.s7 = path.s7.clamp(-clamp, clamp);
                }
            }
            ch_out[byte_idx] = byte_val;
        }
    } else {
        for byte_idx in 0..total_bytes {
            let mut byte_val = 0u8;
            let base_sample = start_bit + (byte_idx << 3);
            for bit in 0..8 {
                let out_idx = base_sample + bit;
                let raw = if let Some(gf_ref) = gf {
                    if let Some(phases) = poly_phases {
                        let phi = out_idx % phases.p;
                        let entry = &phases.entries[phi];
                        let k_base = entry.k0 + (out_idx / phases.p) as i32 * phases.q as i32;
                        let t = entry.t;
                        if k_base >= 0 && (k_base as usize + t) <= in_len {
                            let mut acc = 0.0;
                            let start = k_base as usize;
                            for j in 0..t {
                                acc += pcm[start + j] * entry.g[j];
                            }
                            acc
                        } else {
                            fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                        }
                    } else {
                        fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                    }
                } else {
                    let t_src = out_idx as f64 * inv_ratio;
                    let k = t_src.floor() as usize;
                    let frac = t_src - k as f64;
                    let p1 = if k < in_len { pcm[k] } else { 0.0 };
                    let p2 = if k + 1 < in_len { pcm[k + 1] } else { 0.0 };
                    let p0 = if k > 0 && k - 1 < in_len { pcm[k - 1] } else { p1 };
                    let p3 = if k + 2 < in_len { pcm[k + 2] } else { p2 };
                    if is_min_phase {
                        interpolate_minimum(p0, p1, p2, p3, frac)
                    } else {
                        interpolate_linear(p0, p1, p2, p3, frac)
                    }
                };
                let u = raw * scale;
                let dither = if use_fast_gauss {
                    next_reg_hp_gauss_trellis(&mut rng, &mut prev_gauss)
                } else if use_no_dither {
                    0.0
                } else {
                    ditherer.next_dither(dither_type)
                };
                let b = trellis_step7(beam, u, dither, &p);
                byte_val |= b << bit;
            }
            let base_cost = beam[0].cost;
            for path in beam.iter_mut() {
                if path.cost < 1e29 {
                    path.cost -= base_cost;
                }
                if path.s1.abs() > clamp || path.s7.abs() > clamp || !path.s7.is_finite() {
                    path.s1 = path.s1.clamp(-clamp, clamp);
                    path.s2 = path.s2.clamp(-clamp, clamp);
                    path.s3 = path.s3.clamp(-clamp, clamp);
                    path.s4 = path.s4.clamp(-clamp, clamp);
                    path.s5 = path.s5.clamp(-clamp, clamp);
                    path.s6 = path.s6.clamp(-clamp, clamp);
                    path.s7 = path.s7.clamp(-clamp, clamp);
                }
            }
            ch_out[byte_idx] = byte_val;
        }
    }

    if use_fast_gauss {
        ditherer.rng = rng;
        ditherer.prev_gauss = prev_gauss;
    }
}

#[cfg(target_arch = "x86_64")]
const LANE_PERM_64: [i64; 4] = [
    0x0000_0001_0000_0000u64 as i64,
    0x0000_0003_0000_0002u64 as i64,
    0x0000_0005_0000_0004u64 as i64,
    0x0000_0007_0000_0006u64 as i64,
];

#[cfg(target_arch = "x86_64")]
const Y_MASK_LUT: [[f64; 4]; 16] = [
    [-1.0, -1.0, -1.0, -1.0], [ 1.0, -1.0, -1.0, -1.0], [-1.0,  1.0, -1.0, -1.0], [ 1.0,  1.0, -1.0, -1.0],
    [-1.0, -1.0,  1.0, -1.0], [ 1.0, -1.0,  1.0, -1.0], [-1.0,  1.0,  1.0, -1.0], [ 1.0,  1.0,  1.0, -1.0],
    [-1.0, -1.0, -1.0,  1.0], [ 1.0, -1.0, -1.0,  1.0], [-1.0,  1.0, -1.0,  1.0], [ 1.0,  1.0, -1.0,  1.0],
    [-1.0, -1.0,  1.0,  1.0], [ 1.0, -1.0,  1.0,  1.0], [-1.0,  1.0,  1.0,  1.0], [ 1.0,  1.0,  1.0,  1.0],
];

#[cfg(target_arch = "x86_64")]
const Y_BIT_LUT: [[i64; 4]; 16] = [
    [0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0],
    [0, 0, 1, 0], [1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 1, 0],
    [0, 0, 0, 1], [1, 0, 0, 1], [0, 1, 0, 1], [1, 1, 0, 1],
    [0, 0, 1, 1], [1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1],
];

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn cmp_swap_u64(a: &mut u64, b: &mut u64) {
    let x = *a;
    let y = *b;
    *a = x.min(y);
    *b = x.max(y);
}

/// Ultra-fast branchless Batcher bitonic half-cleaner on u64-packed (f32_bits << 3 | idx).
/// For non-negative f32 costs, IEEE-754 bit order is strictly monotonic; returns 4 winning indices (0..7)
/// with result[0] guaranteed to be the global minimum.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn select_top4_of_8_fast(pos_bits: [u32; 4], neg_bits: [u32; 4]) -> [usize; 4] {
    let mut l0 = ((pos_bits[0] as u64) << 3) | 0;
    let mut l1 = ((pos_bits[1] as u64) << 3) | 1;
    let mut l2 = ((pos_bits[2] as u64) << 3) | 2;
    let mut l3 = ((pos_bits[3] as u64) << 3) | 3;
    let mut h0 = ((neg_bits[0] as u64) << 3) | 4;
    let mut h1 = ((neg_bits[1] as u64) << 3) | 5;
    let mut h2 = ((neg_bits[2] as u64) << 3) | 6;
    let mut h3 = ((neg_bits[3] as u64) << 3) | 7;

    // 4 parent-pair comparisons
    cmp_swap_u64(&mut l0, &mut h0);
    cmp_swap_u64(&mut l1, &mut h1);
    cmp_swap_u64(&mut l2, &mut h2);
    cmp_swap_u64(&mut l3, &mut h3);

    // 5-op sorting network on l0..l3
    cmp_swap_u64(&mut l0, &mut l1);
    cmp_swap_u64(&mut l2, &mut l3);
    cmp_swap_u64(&mut l0, &mut l2);
    cmp_swap_u64(&mut l1, &mut l3);
    cmp_swap_u64(&mut l1, &mut l2);

    // 5-op sorting network on h0..h3
    cmp_swap_u64(&mut h0, &mut h1);
    cmp_swap_u64(&mut h2, &mut h3);
    cmp_swap_u64(&mut h0, &mut h2);
    cmp_swap_u64(&mut h1, &mut h3);
    cmp_swap_u64(&mut h1, &mut h2);

    // 3-op bitonic merge
    let w0 = l0;
    let w1 = l1.min(h2);
    let w2 = l2.min(h1);
    let w3 = l3.min(h0);
    [(w0 & 7) as usize, (w1 & 7) as usize, (w2 & 7) as usize, (w3 & 7) as usize]
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn cmp_swap_idx(v: &mut [u64; 8], i: usize, j: usize) {
    let x = v[i];
    let y = v[j];
    v[i] = x.min(y);
    v[j] = x.max(y);
}

/// Optimal 19-comparator Batcher Odd-Even Merge sorting network for 8 packed `u64` keys.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn sort8_u64(v: &mut [u64; 8]) {
    cmp_swap_idx(v, 0, 1);
    cmp_swap_idx(v, 2, 3);
    cmp_swap_idx(v, 4, 5);
    cmp_swap_idx(v, 6, 7);

    cmp_swap_idx(v, 0, 2);
    cmp_swap_idx(v, 1, 3);
    cmp_swap_idx(v, 4, 6);
    cmp_swap_idx(v, 5, 7);
    cmp_swap_idx(v, 1, 2);
    cmp_swap_idx(v, 5, 6);

    cmp_swap_idx(v, 0, 4);
    cmp_swap_idx(v, 1, 5);
    cmp_swap_idx(v, 2, 6);
    cmp_swap_idx(v, 3, 7);
    cmp_swap_idx(v, 2, 4);
    cmp_swap_idx(v, 3, 5);
    cmp_swap_idx(v, 1, 2);
    cmp_swap_idx(v, 3, 4);
    cmp_swap_idx(v, 5, 6);
}

/// Branchless Batcher top-8 selection across 16 packed `(f32_bits << 4 | idx)` keys.
/// Indices: `0..4` = `pos_a`, `4..8` = `pos_b`, `8..12` = `neg_a`, `12..16` = `neg_b`.
/// Guarantees `result[0]` is the exact global minimum across all 16 candidates.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn select_top8_of_16_fast(
    pos_a: [u32; 4],
    pos_b: [u32; 4],
    neg_a: [u32; 4],
    neg_b: [u32; 4],
) -> [usize; 8] {
    let mut h0 = [
        ((pos_a[0] as u64) << 4) | 0,
        ((pos_a[1] as u64) << 4) | 1,
        ((pos_a[2] as u64) << 4) | 2,
        ((pos_a[3] as u64) << 4) | 3,
        ((pos_b[0] as u64) << 4) | 4,
        ((pos_b[1] as u64) << 4) | 5,
        ((pos_b[2] as u64) << 4) | 6,
        ((pos_b[3] as u64) << 4) | 7,
    ];
    let mut h1 = [
        ((neg_a[0] as u64) << 4) | 8,
        ((neg_a[1] as u64) << 4) | 9,
        ((neg_a[2] as u64) << 4) | 10,
        ((neg_a[3] as u64) << 4) | 11,
        ((neg_b[0] as u64) << 4) | 12,
        ((neg_b[1] as u64) << 4) | 13,
        ((neg_b[2] as u64) << 4) | 14,
        ((neg_b[3] as u64) << 4) | 15,
    ];
    sort8_u64(&mut h0);
    sort8_u64(&mut h1);

    let mut c = [
        h0[0].min(h1[7]),
        h0[1].min(h1[6]),
        h0[2].min(h1[5]),
        h0[3].min(h1[4]),
        h0[4].min(h1[3]),
        h0[5].min(h1[2]),
        h0[6].min(h1[1]),
        h0[7].min(h1[0]),
    ];
    cmp_swap_idx(&mut c, 0, 1);
    cmp_swap_idx(&mut c, 2, 3);
    cmp_swap_idx(&mut c, 4, 5);
    cmp_swap_idx(&mut c, 6, 7);
    cmp_swap_idx(&mut c, 0, 2);
    cmp_swap_idx(&mut c, 4, 6);
    cmp_swap_idx(&mut c, 0, 4);

    [
        (c[0] & 15) as usize,
        (c[1] & 15) as usize,
        (c[2] & 15) as usize,
        (c[3] & 15) as usize,
        (c[4] & 15) as usize,
        (c[5] & 15) as usize,
        (c[6] & 15) as usize,
        (c[7] & 15) as usize,
    ]
}

/// AVX2 + FMA 4-wide SoA Trellis kernel for ASDM5EC (M = 4 paths in parallel YMM registers, L = 32).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn modulate_channel5_ec_avx2(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    total_bytes: usize,
    p: Ciff5Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    w_period: usize,
    beam: &mut [TrellisPath5; EC_BEAM_WIDTH],
    ch_out: &mut [u8],
) {
    use std::arch::x86_64::*;

    let scale = CIFFR_5_SCALE;
    let clamp = CIFFR_5_CLAMP;
    let inv_w = 1.0 / w_period as f64;
    let mut cur_idx = start_bit / w_period;
    let mut cur_phi = start_bit - cur_idx * w_period;
    let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5) =
        load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
    for _ in 0..cur_phi {
        r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
    }

    let mut rng = ditherer.rng;
        let mut prev_gauss = ditherer.prev_gauss;
    let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
    let use_no_dither = matches!(dither_type, DitherType::None);

    // Load SoA state into YMM registers (lane 0..3 = beam[0..3])
    let mut vs1 = _mm256_setr_pd(beam[0].s1, beam[1].s1, beam[2].s1, beam[3].s1);
    let mut vs2 = _mm256_setr_pd(beam[0].s2, beam[1].s2, beam[2].s2, beam[3].s2);
    let mut vs3 = _mm256_setr_pd(beam[0].s3, beam[1].s3, beam[2].s3, beam[3].s3);
    let mut vs4 = _mm256_setr_pd(beam[0].s4, beam[1].s4, beam[2].s4, beam[3].s4);
    let mut vs5 = _mm256_setr_pd(beam[0].s5, beam[1].s5, beam[2].s5, beam[3].s5);
    let mut vy = _mm256_setr_pd(beam[0].y, beam[1].y, beam[2].y, beam[3].y);
    let mut vcost = _mm256_setr_pd(
        beam[0].cost.min(1e20),
        beam[1].cost.min(1e20),
        beam[2].cost.min(1e20),
        beam[3].cost.min(1e20),
    );
    let mut vbits = _mm256_setr_epi64x(
        beam[0].bits as i64,
        beam[1].bits as i64,
        beam[2].bits as i64,
        beam[3].bits as i64,
    );

    let vleak = _mm256_set1_pd(p.leak);
    let vc1 = _mm256_set1_pd(CIFFR_5_C[0]);
    let vc2 = _mm256_set1_pd(CIFFR_5_C[1]);
    let vc3 = _mm256_set1_pd(CIFFR_5_C[2]);
    let vc4 = _mm256_set1_pd(CIFFR_5_C[3]);
    let vc5 = _mm256_set1_pd(CIFFR_5_C[4]);
    let vg1 = _mm256_set1_pd(p.g1);
    let vg2 = _mm256_set1_pd(p.g2);
    let va1 = _mm256_set1_pd(p.a[0]);
    let va2 = _mm256_set1_pd(p.a[1]);
    let va3 = _mm256_set1_pd(p.a[2]);
    let va4 = _mm256_set1_pd(p.a[3]);
    let va5 = _mm256_set1_pd(p.a[4]);
    let vone = _mm256_set1_pd(1.0);
    let vzero = _mm256_setzero_pd();
    let vpen_w = _mm256_set1_pd(3.0);
    let vthresh = _mm256_set1_pd(1.15);
    let vprune_cost = _mm256_set1_pd(1e20);
    let vsign_mask = _mm256_set1_pd(-0.0);
    let vclamp_pos = _mm256_set1_pd(clamp);
    let vclamp_neg = _mm256_set1_pd(-clamp);

    let mut pos_bits = [0u32; 4];
    let mut neg_bits = [0u32; 4];

    for byte_idx in 0..total_bytes {
        let mut byte_val = 0u8;
        for bit in 0..8 {
            let u = r0;
            r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
            cur_phi += 1;
            if cur_phi == w_period {
                cur_phi = 0;
                cur_idx += 1;
                let d = load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
                r0 = d.0; r1 = d.1; r2 = d.2; r3 = d.3; r4 = d.4; r5 = d.5;
            }

            let dither = if use_fast_gauss {
                next_reg_hp_gauss_trellis(&mut rng, &mut prev_gauss)
            } else if use_no_dither {
                0.0
            } else {
                ditherer.next_dither(dither_type)
            };

            // Precompute leaked states & resonator feedback bases off the critical serial chain
            let vu = _mm256_set1_pd(u);
            let s1_base = _mm256_mul_pd(vs1, vleak);
            let s2_base = _mm256_fnmadd_pd(vg1, vs3, _mm256_mul_pd(vs2, vleak));
            let s3_base = _mm256_mul_pd(vs3, vleak);
            let s4_base = _mm256_fnmadd_pd(vg2, vs5, _mm256_mul_pd(vs4, vleak));
            let s5_base = _mm256_mul_pd(vs5, vleak);

            // Single-FMA serial integrator update chain
            let ns1 = _mm256_fmadd_pd(vc1, _mm256_sub_pd(vu, vy), s1_base);
            let ns2 = _mm256_fmadd_pd(vc2, ns1, s2_base);
            let ns3 = _mm256_fmadd_pd(vc3, ns2, s3_base);
            let ns4 = _mm256_fmadd_pd(vc4, ns3, s4_base);
            let ns5 = _mm256_fmadd_pd(vc5, ns4, s5_base);

            // Dual-tree parallel FMA accumulation for sigma
            let sig_a = _mm256_fmadd_pd(va3, ns3, _mm256_fmadd_pd(va1, ns1, _mm256_set1_pd(u + dither)));
            let sig_b = _mm256_fmadd_pd(va4, ns4, _mm256_mul_pd(va2, ns2));
            let sigma = _mm256_fmadd_pd(va5, ns5, _mm256_add_pd(sig_a, sig_b));

            // Dual-stage adaptive state energy barrier (s4, s5 > 1.35)
            let ex4 = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns4), vthresh), vzero);
            let ex5 = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns5), vthresh), vzero);
            let ex_sq = _mm256_fmadd_pd(ex4, ex4, _mm256_mul_pd(ex5, ex5));
            let base = _mm256_fmadd_pd(vpen_w, ex_sq, vcost);

            let e_pos = _mm256_sub_pd(sigma, vone);
            let e_neg = _mm256_add_pd(sigma, vone);
            let vc_pos = _mm256_fmadd_pd(e_pos, e_pos, base);
            let vc_neg = _mm256_fmadd_pd(e_neg, e_neg, base);

            _mm_storeu_si128(pos_bits.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_pos)));
            _mm_storeu_si128(neg_bits.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_neg)));

            let w = select_top4_of_8_fast(pos_bits, neg_bits);
            let p0 = w[0] & 3;
            let p1 = w[1] & 3;
            let p2 = w[2] & 3;
            let p3 = w[3] & 3;

            let vperm = _mm256_setr_epi64x(
                LANE_PERM_64[p0],
                LANE_PERM_64[p1],
                LANE_PERM_64[p2],
                LANE_PERM_64[p3],
            );
            vs1 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns1), vperm));
            vs2 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns2), vperm));
            vs3 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns3), vperm));
            vs4 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns4), vperm));
            vs5 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns5), vperm));

            let b0 = ((w[0] & 4) == 0) as usize;
            let b1 = ((w[1] & 4) == 0) as usize;
            let b2 = ((w[2] & 4) == 0) as usize;
            let b3 = ((w[3] & 4) == 0) as usize;
            let y_mask = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
            vy = _mm256_loadu_pd(Y_MASK_LUT[y_mask].as_ptr());

            let vcp_perm = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(vc_pos), vperm));
            let vcn_perm = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(vc_neg), vperm));
            let vcost_sel = _mm256_blendv_pd(vcp_perm, vcn_perm, vy);

            // In-register YMM 64-bit path history shift & branchless ancestor pruning
            let vbits_perm = _mm256_permutevar8x32_epi32(vbits, vperm);
            let vnew_bits = _mm256_loadu_si256(Y_BIT_LUT[y_mask].as_ptr() as *const __m256i);
            vbits = _mm256_or_si256(_mm256_add_epi64(vbits_perm, vbits_perm), vnew_bits);

            let vanc_sign = _mm256_castsi256_pd(_mm256_slli_epi64(vbits, (64 - EC_TRACEBACK) as i32));
            let out_bit = (_mm256_movemask_pd(vanc_sign) & 1) as u8;
            byte_val |= out_bit << bit;

            let vanc0 = _mm256_permute4x64_pd(vanc_sign, 0x00);
            let vprune_mask = _mm256_xor_pd(vanc_sign, vanc0);
            vcost = _mm256_blendv_pd(vcost_sel, vprune_cost, vprune_mask);
        }

        // Per-byte cost re-zeroing (clamped >= 0.0 for monotonic f32 bit sorting) and rare stability clamp
        let base_c = _mm256_broadcastsd_pd(_mm256_castpd256_pd128(vcost));
        vcost = _mm256_max_pd(_mm256_sub_pd(vcost, base_c), vzero);

        let abs1 = _mm256_andnot_pd(vsign_mask, vs1);
        let abs5 = _mm256_andnot_pd(vsign_mask, vs5);
        let ov = _mm256_or_pd(
            _mm256_cmp_pd(abs1, vclamp_pos, _CMP_GT_OQ),
            _mm256_cmp_pd(abs5, vclamp_pos, _CMP_GT_OQ),
        );
        if _mm256_movemask_pd(ov) != 0 {
            vs1 = _mm256_min_pd(_mm256_max_pd(vs1, vclamp_neg), vclamp_pos);
            vs2 = _mm256_min_pd(_mm256_max_pd(vs2, vclamp_neg), vclamp_pos);
            vs3 = _mm256_min_pd(_mm256_max_pd(vs3, vclamp_neg), vclamp_pos);
            vs4 = _mm256_min_pd(_mm256_max_pd(vs4, vclamp_neg), vclamp_pos);
            vs5 = _mm256_min_pd(_mm256_max_pd(vs5, vclamp_neg), vclamp_pos);
        }
        ch_out[byte_idx] = byte_val;
    }

    if use_fast_gauss {
        ditherer.rng = rng;
        ditherer.prev_gauss = prev_gauss;
    }

    let mut a1 = [0.0f64; 4]; let mut a2 = [0.0f64; 4]; let mut a3 = [0.0f64; 4];
    let mut a4 = [0.0f64; 4]; let mut a5 = [0.0f64; 4];
    let mut ay = [0.0f64; 4]; let mut ac = [0.0f64; 4]; let mut ab = [0u64; 4];
    _mm256_storeu_pd(a1.as_mut_ptr(), vs1);
    _mm256_storeu_pd(a2.as_mut_ptr(), vs2);
    _mm256_storeu_pd(a3.as_mut_ptr(), vs3);
    _mm256_storeu_pd(a4.as_mut_ptr(), vs4);
    _mm256_storeu_pd(a5.as_mut_ptr(), vs5);
    _mm256_storeu_pd(ay.as_mut_ptr(), vy);
    _mm256_storeu_pd(ac.as_mut_ptr(), vcost);
    _mm256_storeu_si256(ab.as_mut_ptr() as *mut __m256i, vbits);
    for k in 0..4 {
        beam[k] = TrellisPath5 {
            s1: a1[k], s2: a2[k], s3: a3[k], s4: a4[k], s5: a5[k],
            y: ay[k],
            cost: if ac[k] >= 1e19 { 1e30 } else { ac[k] },
            bits: ab[k],
        };
    }
}

/// AVX2 + FMA 4-wide SoA Trellis kernel for ASDM7EC (M = 4 paths in parallel YMM registers, L = 32).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn modulate_channel7_ec_avx2(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    total_bytes: usize,
    p: Ciff7Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    w_period: usize,
    beam: &mut [TrellisPath7; EC_BEAM_WIDTH],
    ch_out: &mut [u8],
) {
    use std::arch::x86_64::*;

    let scale = CIFFR_7_SCALE;
    let clamp = CIFFR_7_CLAMP;
    let inv_w = 1.0 / w_period as f64;
    let mut cur_idx = start_bit / w_period;
    let mut cur_phi = start_bit - cur_idx * w_period;
    let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5) =
        load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
    for _ in 0..cur_phi {
        r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
    }

    let mut rng = ditherer.rng;
        let mut prev_gauss = ditherer.prev_gauss;
    let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
    let use_no_dither = matches!(dither_type, DitherType::None);

    let mut vs1 = _mm256_setr_pd(beam[0].s1, beam[1].s1, beam[2].s1, beam[3].s1);
    let mut vs2 = _mm256_setr_pd(beam[0].s2, beam[1].s2, beam[2].s2, beam[3].s2);
    let mut vs3 = _mm256_setr_pd(beam[0].s3, beam[1].s3, beam[2].s3, beam[3].s3);
    let mut vs4 = _mm256_setr_pd(beam[0].s4, beam[1].s4, beam[2].s4, beam[3].s4);
    let mut vs5 = _mm256_setr_pd(beam[0].s5, beam[1].s5, beam[2].s5, beam[3].s5);
    let mut vs6 = _mm256_setr_pd(beam[0].s6, beam[1].s6, beam[2].s6, beam[3].s6);
    let mut vs7 = _mm256_setr_pd(beam[0].s7, beam[1].s7, beam[2].s7, beam[3].s7);
    let mut vy = _mm256_setr_pd(beam[0].y, beam[1].y, beam[2].y, beam[3].y);
    let mut vcost = _mm256_setr_pd(
        beam[0].cost.min(1e20),
        beam[1].cost.min(1e20),
        beam[2].cost.min(1e20),
        beam[3].cost.min(1e20),
    );
    let mut vbits = _mm256_setr_epi64x(
        beam[0].bits as i64,
        beam[1].bits as i64,
        beam[2].bits as i64,
        beam[3].bits as i64,
    );

    let vleak = _mm256_set1_pd(p.leak);
    let vc1 = _mm256_set1_pd(CIFFR_7_C[0]);
    let vc2 = _mm256_set1_pd(CIFFR_7_C[1]);
    let vc3 = _mm256_set1_pd(CIFFR_7_C[2]);
    let vc4 = _mm256_set1_pd(CIFFR_7_C[3]);
    let vc5 = _mm256_set1_pd(CIFFR_7_C[4]);
    let vc6 = _mm256_set1_pd(CIFFR_7_C[5]);
    let vc7 = _mm256_set1_pd(CIFFR_7_C[6]);
    let vg1 = _mm256_set1_pd(p.g1);
    let vg2 = _mm256_set1_pd(p.g2);
    let vg3 = _mm256_set1_pd(p.g3);
    let va1 = _mm256_set1_pd(p.a[0]);
    let va2 = _mm256_set1_pd(p.a[1]);
    let va3 = _mm256_set1_pd(p.a[2]);
    let va4 = _mm256_set1_pd(p.a[3]);
    let va5 = _mm256_set1_pd(p.a[4]);
    let va6 = _mm256_set1_pd(p.a[5]);
    let va7 = _mm256_set1_pd(p.a[6]);
    let vone = _mm256_set1_pd(1.0);
    let vzero = _mm256_setzero_pd();
    let vpen_w = _mm256_set1_pd(3.0);
    let vthresh = _mm256_set1_pd(1.15);
    let vprune_cost = _mm256_set1_pd(1e20);
    let vsign_mask = _mm256_set1_pd(-0.0);
    let vclamp_pos = _mm256_set1_pd(clamp);
    let vclamp_neg = _mm256_set1_pd(-clamp);

    let mut pos_bits = [0u32; 4];
    let mut neg_bits = [0u32; 4];

    for byte_idx in 0..total_bytes {
        let mut byte_val = 0u8;
        for bit in 0..8 {
            let u = r0;
            r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
            cur_phi += 1;
            if cur_phi == w_period {
                cur_phi = 0;
                cur_idx += 1;
                let d = load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
                r0 = d.0; r1 = d.1; r2 = d.2; r3 = d.3; r4 = d.4; r5 = d.5;
            }

            let dither = if use_fast_gauss {
                next_reg_hp_gauss_trellis(&mut rng, &mut prev_gauss)
            } else if use_no_dither {
                0.0
            } else {
                ditherer.next_dither(dither_type)
            };

            // Precompute leaked states & resonator feedback bases in parallel off the critical serial chain
            let vu = _mm256_set1_pd(u);
            let s1_base = _mm256_mul_pd(vs1, vleak);
            let s2_base = _mm256_fnmadd_pd(vg1, vs3, _mm256_mul_pd(vs2, vleak));
            let s3_base = _mm256_mul_pd(vs3, vleak);
            let s4_base = _mm256_fnmadd_pd(vg2, vs5, _mm256_mul_pd(vs4, vleak));
            let s5_base = _mm256_mul_pd(vs5, vleak);
            let s6_base = _mm256_fnmadd_pd(vg3, vs7, _mm256_mul_pd(vs6, vleak));
            let s7_base = _mm256_mul_pd(vs7, vleak);

            // Single-FMA serial integrator update chain (1 FMA per stage instead of 3 serial ops)
            let ns1 = _mm256_fmadd_pd(vc1, _mm256_sub_pd(vu, vy), s1_base);
            let ns2 = _mm256_fmadd_pd(vc2, ns1, s2_base);
            let ns3 = _mm256_fmadd_pd(vc3, ns2, s3_base);
            let ns4 = _mm256_fmadd_pd(vc4, ns3, s4_base);
            let ns5 = _mm256_fmadd_pd(vc5, ns4, s5_base);
            let ns6 = _mm256_fmadd_pd(vc6, ns5, s6_base);
            let ns7 = _mm256_fmadd_pd(vc7, ns6, s7_base);

            // Dual-tree parallel FMA accumulation for sigma
            let sig_a = _mm256_fmadd_pd(va5, ns5, _mm256_fmadd_pd(va3, ns3, _mm256_fmadd_pd(va1, ns1, _mm256_set1_pd(u + dither))));
            let sig_b = _mm256_fmadd_pd(va6, ns6, _mm256_fmadd_pd(va4, ns4, _mm256_mul_pd(va2, ns2)));
            let sigma = _mm256_fmadd_pd(va7, ns7, _mm256_add_pd(sig_a, sig_b));

            // Multi-stage adaptive state energy barrier (s5, s6, s7 > 1.35) for 0 dBFS full-scale stability
            let ex5 = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns5), vthresh), vzero);
            let ex6 = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns6), vthresh), vzero);
            let ex7 = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns7), vthresh), vzero);
            let ex_sq = _mm256_fmadd_pd(ex5, ex5, _mm256_fmadd_pd(ex6, ex6, _mm256_mul_pd(ex7, ex7)));
            let base = _mm256_fmadd_pd(vpen_w, ex_sq, vcost);

            let e_pos = _mm256_sub_pd(sigma, vone);
            let e_neg = _mm256_add_pd(sigma, vone);
            let vc_pos = _mm256_fmadd_pd(e_pos, e_pos, base);
            let vc_neg = _mm256_fmadd_pd(e_neg, e_neg, base);

            _mm_storeu_si128(pos_bits.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_pos)));
            _mm_storeu_si128(neg_bits.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_neg)));

            let w = select_top4_of_8_fast(pos_bits, neg_bits);
            let p0 = w[0] & 3;
            let p1 = w[1] & 3;
            let p2 = w[2] & 3;
            let p3 = w[3] & 3;

            let vperm = _mm256_setr_epi64x(
                LANE_PERM_64[p0],
                LANE_PERM_64[p1],
                LANE_PERM_64[p2],
                LANE_PERM_64[p3],
            );
            vs1 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns1), vperm));
            vs2 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns2), vperm));
            vs3 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns3), vperm));
            vs4 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns4), vperm));
            vs5 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns5), vperm));
            vs6 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns6), vperm));
            vs7 = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(ns7), vperm));

            let b0 = ((w[0] & 4) == 0) as usize;
            let b1 = ((w[1] & 4) == 0) as usize;
            let b2 = ((w[2] & 4) == 0) as usize;
            let b3 = ((w[3] & 4) == 0) as usize;
            let y_mask = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3);
            vy = _mm256_loadu_pd(Y_MASK_LUT[y_mask].as_ptr());

            // Permute vc_pos & vc_neg directly in YMM registers (eliminates c_all store-to-load stall)
            let vcp_perm = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(vc_pos), vperm));
            let vcn_perm = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(vc_neg), vperm));
            let vcost_sel = _mm256_blendv_pd(vcp_perm, vcn_perm, vy);

            // In-register YMM 64-bit path history shift & branchless ancestor pruning
            let vbits_perm = _mm256_permutevar8x32_epi32(vbits, vperm);
            let vnew_bits = _mm256_loadu_si256(Y_BIT_LUT[y_mask].as_ptr() as *const __m256i);
            vbits = _mm256_or_si256(_mm256_add_epi64(vbits_perm, vbits_perm), vnew_bits);

            let vanc_sign = _mm256_castsi256_pd(_mm256_slli_epi64(vbits, (64 - EC_TRACEBACK) as i32));
            let out_bit = (_mm256_movemask_pd(vanc_sign) & 1) as u8;
            byte_val |= out_bit << bit;

            let vanc0 = _mm256_permute4x64_pd(vanc_sign, 0x00);
            let vprune_mask = _mm256_xor_pd(vanc_sign, vanc0);
            vcost = _mm256_blendv_pd(vcost_sel, vprune_cost, vprune_mask);
        }

        let base_c = _mm256_broadcastsd_pd(_mm256_castpd256_pd128(vcost));
        vcost = _mm256_max_pd(_mm256_sub_pd(vcost, base_c), vzero);

        let abs1 = _mm256_andnot_pd(vsign_mask, vs1);
        let abs7 = _mm256_andnot_pd(vsign_mask, vs7);
        let ov = _mm256_or_pd(
            _mm256_cmp_pd(abs1, vclamp_pos, _CMP_GT_OQ),
            _mm256_cmp_pd(abs7, vclamp_pos, _CMP_GT_OQ),
        );
        if _mm256_movemask_pd(ov) != 0 {
            vs1 = _mm256_min_pd(_mm256_max_pd(vs1, vclamp_neg), vclamp_pos);
            vs2 = _mm256_min_pd(_mm256_max_pd(vs2, vclamp_neg), vclamp_pos);
            vs3 = _mm256_min_pd(_mm256_max_pd(vs3, vclamp_neg), vclamp_pos);
            vs4 = _mm256_min_pd(_mm256_max_pd(vs4, vclamp_neg), vclamp_pos);
            vs5 = _mm256_min_pd(_mm256_max_pd(vs5, vclamp_neg), vclamp_pos);
            vs6 = _mm256_min_pd(_mm256_max_pd(vs6, vclamp_neg), vclamp_pos);
            vs7 = _mm256_min_pd(_mm256_max_pd(vs7, vclamp_neg), vclamp_pos);
        }
        ch_out[byte_idx] = byte_val;
    }

    if use_fast_gauss {
        ditherer.rng = rng;
        ditherer.prev_gauss = prev_gauss;
    }

    let mut a1 = [0.0f64; 4]; let mut a2 = [0.0f64; 4]; let mut a3 = [0.0f64; 4];
    let mut a4 = [0.0f64; 4]; let mut a5 = [0.0f64; 4]; let mut a6 = [0.0f64; 4];
    let mut a7 = [0.0f64; 4]; let mut ay = [0.0f64; 4]; let mut ac = [0.0f64; 4]; let mut ab = [0u64; 4];
    _mm256_storeu_pd(a1.as_mut_ptr(), vs1);
    _mm256_storeu_pd(a2.as_mut_ptr(), vs2);
    _mm256_storeu_pd(a3.as_mut_ptr(), vs3);
    _mm256_storeu_pd(a4.as_mut_ptr(), vs4);
    _mm256_storeu_pd(a5.as_mut_ptr(), vs5);
    _mm256_storeu_pd(a6.as_mut_ptr(), vs6);
    _mm256_storeu_pd(a7.as_mut_ptr(), vs7);
    _mm256_storeu_pd(ay.as_mut_ptr(), vy);
    _mm256_storeu_pd(ac.as_mut_ptr(), vcost);
    _mm256_storeu_si256(ab.as_mut_ptr() as *mut __m256i, vbits);
    for k in 0..4 {
        beam[k] = TrellisPath7 {
            s1: a1[k], s2: a2[k], s3: a3[k], s4: a4[k],
            s5: a5[k], s6: a6[k], s7: a7[k],
            y: ay[k],
            cost: if ac[k] >= 1e19 { 1e30 } else { ac[k] },
            bits: ab[k],
        };
    }
}

/// Dual-group (`2 × 4-wide __m256d`) AVX2 + FMA SoA Trellis kernel for `Trellis7-M8` (`M = 8`, `L = 64`, anti-ISI).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn modulate_channel7_trellis_m8_avx2(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    total_bytes: usize,
    p: Ciff7Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    w_period: usize,
    beam: &mut [TrellisPath7; TRELLIS7_M8_BEAM_WIDTH],
    ch_out: &mut [u8],
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn gather_m8_pair(
        va: __m256d,
        vb: __m256d,
        vperm_a: __m256i,
        vperm_b: __m256i,
        vsrc_a: __m256d,
        vsrc_b: __m256d,
    ) -> (__m256d, __m256d) {
        let a_from_a = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(va), vperm_a));
        let a_from_b = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(vb), vperm_a));
        let b_from_a = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(va), vperm_b));
        let b_from_b = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(vb), vperm_b));
        (
            _mm256_blendv_pd(a_from_a, a_from_b, vsrc_a),
            _mm256_blendv_pd(b_from_a, b_from_b, vsrc_b),
        )
    }

    let scale = CIFFR_7_SCALE;
    let clamp = CIFFR_7_CLAMP;
    let inv_w = 1.0 / w_period as f64;
    let mut cur_idx = start_bit / w_period;
    let mut cur_phi = start_bit - cur_idx * w_period;
    let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5) =
        load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
    for _ in 0..cur_phi {
        r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
    }

    let mut rng = ditherer.rng;
        let mut prev_gauss = ditherer.prev_gauss;
    let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
    let use_no_dither = matches!(dither_type, DitherType::None);

    let mut vs1_a = _mm256_setr_pd(beam[0].s1, beam[1].s1, beam[2].s1, beam[3].s1);
    let mut vs2_a = _mm256_setr_pd(beam[0].s2, beam[1].s2, beam[2].s2, beam[3].s2);
    let mut vs3_a = _mm256_setr_pd(beam[0].s3, beam[1].s3, beam[2].s3, beam[3].s3);
    let mut vs4_a = _mm256_setr_pd(beam[0].s4, beam[1].s4, beam[2].s4, beam[3].s4);
    let mut vs5_a = _mm256_setr_pd(beam[0].s5, beam[1].s5, beam[2].s5, beam[3].s5);
    let mut vs6_a = _mm256_setr_pd(beam[0].s6, beam[1].s6, beam[2].s6, beam[3].s6);
    let mut vs7_a = _mm256_setr_pd(beam[0].s7, beam[1].s7, beam[2].s7, beam[3].s7);
    let mut vy_a = _mm256_setr_pd(beam[0].y, beam[1].y, beam[2].y, beam[3].y);
    let mut vcost_a = _mm256_setr_pd(
        beam[0].cost.min(1e20),
        beam[1].cost.min(1e20),
        beam[2].cost.min(1e20),
        beam[3].cost.min(1e20),
    );
    let mut vbits_a = _mm256_setr_epi64x(
        beam[0].bits as i64,
        beam[1].bits as i64,
        beam[2].bits as i64,
        beam[3].bits as i64,
    );

    let mut vs1_b = _mm256_setr_pd(beam[4].s1, beam[5].s1, beam[6].s1, beam[7].s1);
    let mut vs2_b = _mm256_setr_pd(beam[4].s2, beam[5].s2, beam[6].s2, beam[7].s2);
    let mut vs3_b = _mm256_setr_pd(beam[4].s3, beam[5].s3, beam[6].s3, beam[7].s3);
    let mut vs4_b = _mm256_setr_pd(beam[4].s4, beam[5].s4, beam[6].s4, beam[7].s4);
    let mut vs5_b = _mm256_setr_pd(beam[4].s5, beam[5].s5, beam[6].s5, beam[7].s5);
    let mut vs6_b = _mm256_setr_pd(beam[4].s6, beam[5].s6, beam[6].s6, beam[7].s6);
    let mut vs7_b = _mm256_setr_pd(beam[4].s7, beam[5].s7, beam[6].s7, beam[7].s7);
    let mut vy_b = _mm256_setr_pd(beam[4].y, beam[5].y, beam[6].y, beam[7].y);
    let mut vcost_b = _mm256_setr_pd(
        beam[4].cost.min(1e20),
        beam[5].cost.min(1e20),
        beam[6].cost.min(1e20),
        beam[7].cost.min(1e20),
    );
    let mut vbits_b = _mm256_setr_epi64x(
        beam[4].bits as i64,
        beam[5].bits as i64,
        beam[6].bits as i64,
        beam[7].bits as i64,
    );

    let vleak = _mm256_set1_pd(p.leak);
    let vc1 = _mm256_set1_pd(CIFFR_7_C[0]);
    let vc2 = _mm256_set1_pd(CIFFR_7_C[1]);
    let vc3 = _mm256_set1_pd(CIFFR_7_C[2]);
    let vc4 = _mm256_set1_pd(CIFFR_7_C[3]);
    let vc5 = _mm256_set1_pd(CIFFR_7_C[4]);
    let vc6 = _mm256_set1_pd(CIFFR_7_C[5]);
    let vc7 = _mm256_set1_pd(CIFFR_7_C[6]);
    let vg1 = _mm256_set1_pd(p.g1);
    let vg2 = _mm256_set1_pd(p.g2);
    let vg3 = _mm256_set1_pd(p.g3);
    let va1 = _mm256_set1_pd(p.a[0]);
    let va2 = _mm256_set1_pd(p.a[1]);
    let va3 = _mm256_set1_pd(p.a[2]);
    let va4 = _mm256_set1_pd(p.a[3]);
    let va5 = _mm256_set1_pd(p.a[4]);
    let va6 = _mm256_set1_pd(p.a[5]);
    let va7 = _mm256_set1_pd(p.a[6]);
    let vone = _mm256_set1_pd(1.0);
    let vzero = _mm256_setzero_pd();
    let vpen_w = _mm256_set1_pd(4.0);
    let vthresh = _mm256_set1_pd(1.15);
    let visi = _mm256_set1_pd(TRELLIS7_M8_ISI_PENALTY);
    let vprune_cost = _mm256_set1_pd(1e20);
    let vsign_mask = _mm256_set1_pd(-0.0);
    let vclamp_pos = _mm256_set1_pd(clamp);
    let vclamp_neg = _mm256_set1_pd(-clamp);

    let mut pos_a = [0u32; 4];
    let mut pos_b = [0u32; 4];
    let mut neg_a = [0u32; 4];
    let mut neg_b = [0u32; 4];

    for byte_idx in 0..total_bytes {
        let mut byte_val = 0u8;
        for bit in 0..8 {
            let u = r0;
            r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
            cur_phi += 1;
            if cur_phi == w_period {
                cur_phi = 0;
                cur_idx += 1;
                let d = load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
                r0 = d.0; r1 = d.1; r2 = d.2; r3 = d.3; r4 = d.4; r5 = d.5;
            }

            let dither = if use_fast_gauss {
                next_reg_hp_gauss_trellis(&mut rng, &mut prev_gauss)
            } else if use_no_dither {
                0.0
            } else {
                ditherer.next_dither(dither_type)
            };

            let vu = _mm256_set1_pd(u);
            let s1_base_a = _mm256_mul_pd(vs1_a, vleak);
            let s1_base_b = _mm256_mul_pd(vs1_b, vleak);
            let s2_base_a = _mm256_fnmadd_pd(vg1, vs3_a, _mm256_mul_pd(vs2_a, vleak));
            let s2_base_b = _mm256_fnmadd_pd(vg1, vs3_b, _mm256_mul_pd(vs2_b, vleak));
            let s3_base_a = _mm256_mul_pd(vs3_a, vleak);
            let s3_base_b = _mm256_mul_pd(vs3_b, vleak);
            let s4_base_a = _mm256_fnmadd_pd(vg2, vs5_a, _mm256_mul_pd(vs4_a, vleak));
            let s4_base_b = _mm256_fnmadd_pd(vg2, vs5_b, _mm256_mul_pd(vs4_b, vleak));
            let s5_base_a = _mm256_mul_pd(vs5_a, vleak);
            let s5_base_b = _mm256_mul_pd(vs5_b, vleak);
            let s6_base_a = _mm256_fnmadd_pd(vg3, vs7_a, _mm256_mul_pd(vs6_a, vleak));
            let s6_base_b = _mm256_fnmadd_pd(vg3, vs7_b, _mm256_mul_pd(vs6_b, vleak));
            let s7_base_a = _mm256_mul_pd(vs7_a, vleak);
            let s7_base_b = _mm256_mul_pd(vs7_b, vleak);

            let ns1_a = _mm256_fmadd_pd(vc1, _mm256_sub_pd(vu, vy_a), s1_base_a);
            let ns1_b = _mm256_fmadd_pd(vc1, _mm256_sub_pd(vu, vy_b), s1_base_b);
            let ns2_a = _mm256_fmadd_pd(vc2, ns1_a, s2_base_a);
            let ns2_b = _mm256_fmadd_pd(vc2, ns1_b, s2_base_b);
            let ns3_a = _mm256_fmadd_pd(vc3, ns2_a, s3_base_a);
            let ns3_b = _mm256_fmadd_pd(vc3, ns2_b, s3_base_b);
            let ns4_a = _mm256_fmadd_pd(vc4, ns3_a, s4_base_a);
            let ns4_b = _mm256_fmadd_pd(vc4, ns3_b, s4_base_b);
            let ns5_a = _mm256_fmadd_pd(vc5, ns4_a, s5_base_a);
            let ns5_b = _mm256_fmadd_pd(vc5, ns4_b, s5_base_b);
            let ns6_a = _mm256_fmadd_pd(vc6, ns5_a, s6_base_a);
            let ns6_b = _mm256_fmadd_pd(vc6, ns5_b, s6_base_b);
            let ns7_a = _mm256_fmadd_pd(vc7, ns6_a, s7_base_a);
            let ns7_b = _mm256_fmadd_pd(vc7, ns6_b, s7_base_b);

            let vud = _mm256_set1_pd(u + dither);
            let sig_a0 = _mm256_fmadd_pd(va5, ns5_a, _mm256_fmadd_pd(va3, ns3_a, _mm256_fmadd_pd(va1, ns1_a, vud)));
            let sig_a1 = _mm256_fmadd_pd(va6, ns6_a, _mm256_fmadd_pd(va4, ns4_a, _mm256_mul_pd(va2, ns2_a)));
            let sigma_a = _mm256_fmadd_pd(va7, ns7_a, _mm256_add_pd(sig_a0, sig_a1));

            let sig_b0 = _mm256_fmadd_pd(va5, ns5_b, _mm256_fmadd_pd(va3, ns3_b, _mm256_fmadd_pd(va1, ns1_b, vud)));
            let sig_b1 = _mm256_fmadd_pd(va6, ns6_b, _mm256_fmadd_pd(va4, ns4_b, _mm256_mul_pd(va2, ns2_b)));
            let sigma_b = _mm256_fmadd_pd(va7, ns7_b, _mm256_add_pd(sig_b0, sig_b1));

            let ex4_a = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns4_a), vthresh), vzero);
            let ex5_a = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns5_a), vthresh), vzero);
            let ex6_a = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns6_a), vthresh), vzero);
            let ex7_a = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns7_a), vthresh), vzero);
            let ex_sq_a = _mm256_fmadd_pd(
                ex4_a, ex4_a,
                _mm256_fmadd_pd(ex5_a, ex5_a, _mm256_fmadd_pd(ex6_a, ex6_a, _mm256_mul_pd(ex7_a, ex7_a))),
            );
            let base_a = _mm256_fmadd_pd(vpen_w, ex_sq_a, vcost_a);

            let ex4_b = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns4_b), vthresh), vzero);
            let ex5_b = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns5_b), vthresh), vzero);
            let ex6_b = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns6_b), vthresh), vzero);
            let ex7_b = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns7_b), vthresh), vzero);
            let ex_sq_b = _mm256_fmadd_pd(
                ex4_b, ex4_b,
                _mm256_fmadd_pd(ex5_b, ex5_b, _mm256_fmadd_pd(ex6_b, ex6_b, _mm256_mul_pd(ex7_b, ex7_b))),
            );
            let base_b = _mm256_fmadd_pd(vpen_w, ex_sq_b, vcost_b);

            let trans_pos_a = _mm256_blendv_pd(vzero, visi, vy_a);
            let trans_neg_a = _mm256_blendv_pd(visi, vzero, vy_a);
            let trans_pos_b = _mm256_blendv_pd(vzero, visi, vy_b);
            let trans_neg_b = _mm256_blendv_pd(visi, vzero, vy_b);

            let e_pos_a = _mm256_sub_pd(sigma_a, vone);
            let e_neg_a = _mm256_add_pd(sigma_a, vone);
            let vc_pos_a = _mm256_fmadd_pd(e_pos_a, e_pos_a, _mm256_add_pd(base_a, trans_pos_a));
            let vc_neg_a = _mm256_fmadd_pd(e_neg_a, e_neg_a, _mm256_add_pd(base_a, trans_neg_a));

            let e_pos_b = _mm256_sub_pd(sigma_b, vone);
            let e_neg_b = _mm256_add_pd(sigma_b, vone);
            let vc_pos_b = _mm256_fmadd_pd(e_pos_b, e_pos_b, _mm256_add_pd(base_b, trans_pos_b));
            let vc_neg_b = _mm256_fmadd_pd(e_neg_b, e_neg_b, _mm256_add_pd(base_b, trans_neg_b));

            _mm_storeu_si128(pos_a.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_pos_a)));
            _mm_storeu_si128(pos_b.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_pos_b)));
            _mm_storeu_si128(neg_a.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_neg_a)));
            _mm_storeu_si128(neg_b.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_neg_b)));

            let w = select_top8_of_16_fast(pos_a, pos_b, neg_a, neg_b);

            let vperm_a = _mm256_setr_epi64x(
                LANE_PERM_64[w[0] & 3],
                LANE_PERM_64[w[1] & 3],
                LANE_PERM_64[w[2] & 3],
                LANE_PERM_64[w[3] & 3],
            );
            let vperm_b = _mm256_setr_epi64x(
                LANE_PERM_64[w[4] & 3],
                LANE_PERM_64[w[5] & 3],
                LANE_PERM_64[w[6] & 3],
                LANE_PERM_64[w[7] & 3],
            );
            let src_a_mask = (((w[0] & 4) == 0) as usize)
                | ((((w[1] & 4) == 0) as usize) << 1)
                | ((((w[2] & 4) == 0) as usize) << 2)
                | ((((w[3] & 4) == 0) as usize) << 3);
            let src_b_mask = (((w[4] & 4) == 0) as usize)
                | ((((w[5] & 4) == 0) as usize) << 1)
                | ((((w[6] & 4) == 0) as usize) << 2)
                | ((((w[7] & 4) == 0) as usize) << 3);
            let vsrc_a = _mm256_loadu_pd(Y_MASK_LUT[src_a_mask].as_ptr());
            let vsrc_b = _mm256_loadu_pd(Y_MASK_LUT[src_b_mask].as_ptr());

            (vs1_a, vs1_b) = gather_m8_pair(ns1_a, ns1_b, vperm_a, vperm_b, vsrc_a, vsrc_b);
            (vs2_a, vs2_b) = gather_m8_pair(ns2_a, ns2_b, vperm_a, vperm_b, vsrc_a, vsrc_b);
            (vs3_a, vs3_b) = gather_m8_pair(ns3_a, ns3_b, vperm_a, vperm_b, vsrc_a, vsrc_b);
            (vs4_a, vs4_b) = gather_m8_pair(ns4_a, ns4_b, vperm_a, vperm_b, vsrc_a, vsrc_b);
            (vs5_a, vs5_b) = gather_m8_pair(ns5_a, ns5_b, vperm_a, vperm_b, vsrc_a, vsrc_b);
            (vs6_a, vs6_b) = gather_m8_pair(ns6_a, ns6_b, vperm_a, vperm_b, vsrc_a, vsrc_b);
            (vs7_a, vs7_b) = gather_m8_pair(ns7_a, ns7_b, vperm_a, vperm_b, vsrc_a, vsrc_b);

            let y_mask_a = (((w[0] & 8) == 0) as usize)
                | ((((w[1] & 8) == 0) as usize) << 1)
                | ((((w[2] & 8) == 0) as usize) << 2)
                | ((((w[3] & 8) == 0) as usize) << 3);
            let y_mask_b = (((w[4] & 8) == 0) as usize)
                | ((((w[5] & 8) == 0) as usize) << 1)
                | ((((w[6] & 8) == 0) as usize) << 2)
                | ((((w[7] & 8) == 0) as usize) << 3);
            vy_a = _mm256_loadu_pd(Y_MASK_LUT[y_mask_a].as_ptr());
            vy_b = _mm256_loadu_pd(Y_MASK_LUT[y_mask_b].as_ptr());

            let (vcp_a, vcp_b) = gather_m8_pair(vc_pos_a, vc_pos_b, vperm_a, vperm_b, vsrc_a, vsrc_b);
            let (vcn_a, vcn_b) = gather_m8_pair(vc_neg_a, vc_neg_b, vperm_a, vperm_b, vsrc_a, vsrc_b);
            let vcost_sel_a = _mm256_blendv_pd(vcp_a, vcn_a, vy_a);
            let vcost_sel_b = _mm256_blendv_pd(vcp_b, vcn_b, vy_b);

            let (vbits_perm_a_pd, vbits_perm_b_pd) = gather_m8_pair(
                _mm256_castsi256_pd(vbits_a),
                _mm256_castsi256_pd(vbits_b),
                vperm_a,
                vperm_b,
                vsrc_a,
                vsrc_b,
            );
            let vbits_perm_a = _mm256_castpd_si256(vbits_perm_a_pd);
            let vbits_perm_b = _mm256_castpd_si256(vbits_perm_b_pd);
            let vnew_bits_a = _mm256_loadu_si256(Y_BIT_LUT[y_mask_a].as_ptr() as *const __m256i);
            let vnew_bits_b = _mm256_loadu_si256(Y_BIT_LUT[y_mask_b].as_ptr() as *const __m256i);
            vbits_a = _mm256_or_si256(_mm256_add_epi64(vbits_perm_a, vbits_perm_a), vnew_bits_a);
            vbits_b = _mm256_or_si256(_mm256_add_epi64(vbits_perm_b, vbits_perm_b), vnew_bits_b);

            let vanc_sign_a = _mm256_castsi256_pd(vbits_a);
            let vanc_sign_b = _mm256_castsi256_pd(vbits_b);
            let out_bit = (_mm256_movemask_pd(vanc_sign_a) & 1) as u8;
            byte_val |= out_bit << bit;

            let vanc0 = _mm256_permute4x64_pd(vanc_sign_a, 0x00);
            vcost_a = _mm256_blendv_pd(vcost_sel_a, vprune_cost, _mm256_xor_pd(vanc_sign_a, vanc0));
            vcost_b = _mm256_blendv_pd(vcost_sel_b, vprune_cost, _mm256_xor_pd(vanc_sign_b, vanc0));
        }

        let base_c = _mm256_broadcastsd_pd(_mm256_castpd256_pd128(vcost_a));
        vcost_a = _mm256_max_pd(_mm256_sub_pd(vcost_a, base_c), vzero);
        vcost_b = _mm256_max_pd(_mm256_sub_pd(vcost_b, base_c), vzero);

        let ov = _mm256_or_pd(
            _mm256_or_pd(
                _mm256_cmp_pd(_mm256_andnot_pd(vsign_mask, vs1_a), vclamp_pos, _CMP_GT_OQ),
                _mm256_cmp_pd(_mm256_andnot_pd(vsign_mask, vs7_a), vclamp_pos, _CMP_GT_OQ),
            ),
            _mm256_or_pd(
                _mm256_cmp_pd(_mm256_andnot_pd(vsign_mask, vs1_b), vclamp_pos, _CMP_GT_OQ),
                _mm256_cmp_pd(_mm256_andnot_pd(vsign_mask, vs7_b), vclamp_pos, _CMP_GT_OQ),
            ),
        );
        if _mm256_movemask_pd(ov) != 0 {
            vs1_a = _mm256_min_pd(_mm256_max_pd(vs1_a, vclamp_neg), vclamp_pos);
            vs2_a = _mm256_min_pd(_mm256_max_pd(vs2_a, vclamp_neg), vclamp_pos);
            vs3_a = _mm256_min_pd(_mm256_max_pd(vs3_a, vclamp_neg), vclamp_pos);
            vs4_a = _mm256_min_pd(_mm256_max_pd(vs4_a, vclamp_neg), vclamp_pos);
            vs5_a = _mm256_min_pd(_mm256_max_pd(vs5_a, vclamp_neg), vclamp_pos);
            vs6_a = _mm256_min_pd(_mm256_max_pd(vs6_a, vclamp_neg), vclamp_pos);
            vs7_a = _mm256_min_pd(_mm256_max_pd(vs7_a, vclamp_neg), vclamp_pos);
            vs1_b = _mm256_min_pd(_mm256_max_pd(vs1_b, vclamp_neg), vclamp_pos);
            vs2_b = _mm256_min_pd(_mm256_max_pd(vs2_b, vclamp_neg), vclamp_pos);
            vs3_b = _mm256_min_pd(_mm256_max_pd(vs3_b, vclamp_neg), vclamp_pos);
            vs4_b = _mm256_min_pd(_mm256_max_pd(vs4_b, vclamp_neg), vclamp_pos);
            vs5_b = _mm256_min_pd(_mm256_max_pd(vs5_b, vclamp_neg), vclamp_pos);
            vs6_b = _mm256_min_pd(_mm256_max_pd(vs6_b, vclamp_neg), vclamp_pos);
            vs7_b = _mm256_min_pd(_mm256_max_pd(vs7_b, vclamp_neg), vclamp_pos);
        }
        ch_out[byte_idx] = byte_val;
    }

    if use_fast_gauss {
        ditherer.rng = rng;
        ditherer.prev_gauss = prev_gauss;
    }

    let mut a1 = [0.0f64; 8]; let mut a2 = [0.0f64; 8]; let mut a3 = [0.0f64; 8];
    let mut a4 = [0.0f64; 8]; let mut a5 = [0.0f64; 8]; let mut a6 = [0.0f64; 8];
    let mut a7 = [0.0f64; 8]; let mut ay = [0.0f64; 8]; let mut ac = [0.0f64; 8]; let mut ab = [0u64; 8];
    _mm256_storeu_pd(a1.as_mut_ptr(), vs1_a); _mm256_storeu_pd(a1[4..].as_mut_ptr(), vs1_b);
    _mm256_storeu_pd(a2.as_mut_ptr(), vs2_a); _mm256_storeu_pd(a2[4..].as_mut_ptr(), vs2_b);
    _mm256_storeu_pd(a3.as_mut_ptr(), vs3_a); _mm256_storeu_pd(a3[4..].as_mut_ptr(), vs3_b);
    _mm256_storeu_pd(a4.as_mut_ptr(), vs4_a); _mm256_storeu_pd(a4[4..].as_mut_ptr(), vs4_b);
    _mm256_storeu_pd(a5.as_mut_ptr(), vs5_a); _mm256_storeu_pd(a5[4..].as_mut_ptr(), vs5_b);
    _mm256_storeu_pd(a6.as_mut_ptr(), vs6_a); _mm256_storeu_pd(a6[4..].as_mut_ptr(), vs6_b);
    _mm256_storeu_pd(a7.as_mut_ptr(), vs7_a); _mm256_storeu_pd(a7[4..].as_mut_ptr(), vs7_b);
    _mm256_storeu_pd(ay.as_mut_ptr(), vy_a);  _mm256_storeu_pd(ay[4..].as_mut_ptr(), vy_b);
    _mm256_storeu_pd(ac.as_mut_ptr(), vcost_a); _mm256_storeu_pd(ac[4..].as_mut_ptr(), vcost_b);
    _mm256_storeu_si256(ab.as_mut_ptr() as *mut __m256i, vbits_a);
    _mm256_storeu_si256(ab[4..].as_mut_ptr() as *mut __m256i, vbits_b);
    for k in 0..8 {
        beam[k] = TrellisPath7 {
            s1: a1[k], s2: a2[k], s3: a3[k], s4: a4[k],
            s5: a5[k], s6: a6[k], s7: a7[k],
            y: ay[k],
            cost: if ac[k] >= 1e19 { 1e30 } else { ac[k] },
            bits: ab[k],
        };
    }
}

/// Stateful M-Algorithm (Beam-Search) scalar Trellis step for `ASDM7EC-ul` (`M = 2`, `L = 16`).
#[inline(always)]
fn trellis_step7_ul(beam: &mut [TrellisPath7; EC_UL_BEAM_WIDTH], u: f64, dither: f64, p: &Ciff7Coeffs) -> u8 {
    let c1 = CIFFR_7_C[0]; let c2 = CIFFR_7_C[1]; let c3 = CIFFR_7_C[2]; let c4 = CIFFR_7_C[3];
    let c5 = CIFFR_7_C[4]; let c6 = CIFFR_7_C[5]; let c7 = CIFFR_7_C[6];
    let a1 = p.a[0]; let a2 = p.a[1]; let a3 = p.a[2]; let a4 = p.a[3];
    let a5 = p.a[4]; let a6 = p.a[5]; let a7 = p.a[6];
    let g1 = p.g1; let g2 = p.g2; let g3 = p.g3;

    let mut ns1 = [0.0f64; EC_UL_BEAM_WIDTH];
    let mut ns2 = [0.0f64; EC_UL_BEAM_WIDTH];
    let mut ns3 = [0.0f64; EC_UL_BEAM_WIDTH];
    let mut ns4 = [0.0f64; EC_UL_BEAM_WIDTH];
    let mut ns5 = [0.0f64; EC_UL_BEAM_WIDTH];
    let mut ns6 = [0.0f64; EC_UL_BEAM_WIDTH];
    let mut ns7 = [0.0f64; EC_UL_BEAM_WIDTH];
    let mut nbits = [0u64; EC_UL_BEAM_WIDTH];
    let mut costs = [1e30f64; EC_UL_BEAM_WIDTH * 2];
    let leak = p.leak;

    for k in 0..EC_UL_BEAM_WIDTH {
        let path = &beam[k];
        if path.cost >= 1e29 {
            continue;
        }
        let s1 = path.s1 * leak + c1 * (u - path.y);
        let s2 = path.s2 * leak + c2 * s1 - g1 * path.s3;
        let s3 = path.s3 * leak + c3 * s2;
        let s4 = path.s4 * leak + c4 * s3 - g2 * path.s5;
        let s5 = path.s5 * leak + c5 * s4;
        let s6 = path.s6 * leak + c6 * s5 - g3 * path.s7;
        let s7 = path.s7 * leak + c7 * s6;
        let sigma = u + a1 * s1 + a2 * s2 + a3 * s3 + a4 * s4 + a5 * s5 + a6 * s6 + a7 * s7 + dither;

        let ex4 = (s4.abs() - 1.15).max(0.0);
        let ex5 = (s5.abs() - 1.15).max(0.0);
        let ex6 = (s6.abs() - 1.15).max(0.0);
        let ex7 = (s7.abs() - 1.15).max(0.0);
        let pen = 4.0 * (ex4 * ex4 + ex5 * ex5 + ex6 * ex6 + ex7 * ex7);

        let e_pos = sigma - 1.0;
        let e_neg = sigma + 1.0;
        let base = path.cost + pen;
        ns1[k] = s1; ns2[k] = s2; ns3[k] = s3; ns4[k] = s4;
        ns5[k] = s5; ns6[k] = s6; ns7[k] = s7;
        nbits[k] = path.bits << 1;
        costs[2 * k] = base + e_pos * e_pos;
        costs[2 * k + 1] = base + e_neg * e_neg;
    }

    for out_i in 0..EC_UL_BEAM_WIDTH {
        let mut best_j = 0;
        let mut best_c = costs[0];
        for j in 1..(EC_UL_BEAM_WIDTH * 2) {
            if costs[j] < best_c {
                best_c = costs[j];
                best_j = j;
            }
        }
        costs[best_j] = f64::INFINITY;
        let pk = best_j >> 1;
        let is_pos = (best_j & 1) == 0;
        beam[out_i] = TrellisPath7 {
            s1: ns1[pk], s2: ns2[pk], s3: ns3[pk], s4: ns4[pk],
            s5: ns5[pk], s6: ns6[pk], s7: ns7[pk],
            y: if is_pos { 1.0 } else { -1.0 },
            cost: best_c,
            bits: nbits[pk] | (is_pos as u64),
        };
    }

    let out_bit = ((beam[0].bits >> (EC_UL_TRACEBACK - 1)) & 1) as u8;
    for path in beam.iter_mut().skip(1) {
        if (((path.bits >> (EC_UL_TRACEBACK - 1)) & 1) as u8) != out_bit {
            path.cost = 1e30;
        }
    }
    out_bit
}

#[allow(clippy::too_many_arguments)]
fn modulate_channel7_ec_ul(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    num_blocks: usize,
    inv_ratio: f64,
    p: Ciff7Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    gf: Option<&FirFilter>,
    poly_phases: Option<&PolyphaseBank>,
    phase_name: &str,
    w_period: usize,
    beam: &mut [TrellisPath7; EC_UL_BEAM_WIDTH],
    ch_out: &mut [u8],
) {
    let ratio = 1.0 / inv_ratio;
    let is_min_phase = phase_name == "minimum";
    let scale = CIFFR_7_SCALE;
    let clamp = CIFFR_7_CLAMP;
    let total_bytes = num_blocks * DSD_BLOCK_SIZE;
    let mut rng = ditherer.rng;
        let mut prev_gauss = ditherer.prev_gauss;
    let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
    let use_no_dither = matches!(dither_type, DitherType::None);

    if gf.is_none() && w_period > 0 {
        let s1b_stage = upsample_stage1b_4x_slice(pcm, in_len, start_bit, total_bytes, w_period);
        let (pcm, in_len, start_bit, w_period) = if let Some((ref buf, sb, wp)) = s1b_stage {
            (buf.as_slice(), buf.len(), sb, wp)
        } else {
            (pcm, in_len, start_bit, w_period)
        };
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                modulate_channel7_ec_ul_avx2(
                    pcm, in_len, start_bit, total_bytes, p,
                    dither_type, ditherer, w_period, beam, ch_out,
                );
            }
            return;
        }
        let inv_w = 1.0 / w_period as f64;
        let mut cur_idx = start_bit / w_period;
        let mut cur_phi = start_bit - cur_idx * w_period;
        let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5) =
            load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
        for _ in 0..cur_phi {
            r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
        }

        for byte_idx in 0..total_bytes {
            let mut byte_val = 0u8;
            for bit in 0..8 {
                let u = r0;
                r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
                cur_phi += 1;
                if cur_phi == w_period {
                    cur_phi = 0;
                    cur_idx += 1;
                    let d = load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
                    r0 = d.0; r1 = d.1; r2 = d.2; r3 = d.3; r4 = d.4; r5 = d.5;
                }

                let dither = if use_fast_gauss {
                    next_reg_hp_gauss(&mut rng, &mut prev_gauss)
                } else if use_no_dither {
                    0.0
                } else {
                    ditherer.next_dither(dither_type)
                };
                let b = trellis_step7_ul(beam, u, dither, &p);
                byte_val |= b << bit;
            }
            let base_cost = beam[0].cost;
            for path in beam.iter_mut() {
                if path.cost < 1e29 {
                    path.cost -= base_cost;
                }
                if path.s1.abs() > clamp || path.s7.abs() > clamp || !path.s7.is_finite() {
                    path.s1 = path.s1.clamp(-clamp, clamp);
                    path.s2 = path.s2.clamp(-clamp, clamp);
                    path.s3 = path.s3.clamp(-clamp, clamp);
                    path.s4 = path.s4.clamp(-clamp, clamp);
                    path.s5 = path.s5.clamp(-clamp, clamp);
                    path.s6 = path.s6.clamp(-clamp, clamp);
                    path.s7 = path.s7.clamp(-clamp, clamp);
                }
            }
            ch_out[byte_idx] = byte_val;
        }
    } else {
        for byte_idx in 0..total_bytes {
            let mut byte_val = 0u8;
            let base_sample = start_bit + (byte_idx << 3);
            for bit in 0..8 {
                let out_idx = base_sample + bit;
                let raw = if let Some(gf_ref) = gf {
                    if let Some(phases) = poly_phases {
                        let phi = out_idx % phases.p;
                        let entry = &phases.entries[phi];
                        let k_base = entry.k0 + (out_idx / phases.p) as i32 * phases.q as i32;
                        let t = entry.t;
                        if k_base >= 0 && (k_base as usize + t) <= in_len {
                            let mut acc = 0.0;
                            let start = k_base as usize;
                            for j in 0..t {
                                acc += pcm[start + j] * entry.g[j];
                            }
                            acc
                        } else {
                            fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                        }
                    } else {
                        fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                    }
                } else {
                    let t_src = out_idx as f64 * inv_ratio;
                    let k = t_src.floor() as usize;
                    let frac = t_src - k as f64;
                    let p1 = if k < in_len { pcm[k] } else { 0.0 };
                    let p2 = if k + 1 < in_len { pcm[k + 1] } else { 0.0 };
                    let p0 = if k > 0 && k - 1 < in_len { pcm[k - 1] } else { p1 };
                    let p3 = if k + 2 < in_len { pcm[k + 2] } else { p2 };
                    if is_min_phase {
                        interpolate_minimum(p0, p1, p2, p3, frac)
                    } else {
                        interpolate_linear(p0, p1, p2, p3, frac)
                    }
                };
                let u = raw * scale;
                let dither = if use_fast_gauss {
                    next_reg_hp_gauss(&mut rng, &mut prev_gauss)
                } else if use_no_dither {
                    0.0
                } else {
                    ditherer.next_dither(dither_type)
                };
                let b = trellis_step7_ul(beam, u, dither, &p);
                byte_val |= b << bit;
            }
            let base_cost = beam[0].cost;
            for path in beam.iter_mut() {
                if path.cost < 1e29 {
                    path.cost -= base_cost;
                }
                if path.s1.abs() > clamp || path.s7.abs() > clamp || !path.s7.is_finite() {
                    path.s1 = path.s1.clamp(-clamp, clamp);
                    path.s2 = path.s2.clamp(-clamp, clamp);
                    path.s3 = path.s3.clamp(-clamp, clamp);
                    path.s4 = path.s4.clamp(-clamp, clamp);
                    path.s5 = path.s5.clamp(-clamp, clamp);
                    path.s6 = path.s6.clamp(-clamp, clamp);
                    path.s7 = path.s7.clamp(-clamp, clamp);
                }
            }
            ch_out[byte_idx] = byte_val;
        }
    }

    if use_fast_gauss {
        ditherer.rng = rng;
        ditherer.prev_gauss = prev_gauss;
    }
}

/// Experimental M=8 / L=64 lookahead M-algorithm Trellis step for 7th-order CIFF resonator
/// with anti-ISI transition-smoothing regularization (`TRELLIS7_M8_ISI_PENALTY`).
#[inline(always)]
fn trellis_step7_m8(beam: &mut [TrellisPath7; TRELLIS7_M8_BEAM_WIDTH], u: f64, dither: f64, p: &Ciff7Coeffs) -> u8 {
    let c1 = CIFFR_7_C[0]; let c2 = CIFFR_7_C[1]; let c3 = CIFFR_7_C[2]; let c4 = CIFFR_7_C[3];
    let c5 = CIFFR_7_C[4]; let c6 = CIFFR_7_C[5]; let c7 = CIFFR_7_C[6];
    let a1 = p.a[0]; let a2 = p.a[1]; let a3 = p.a[2]; let a4 = p.a[3];
    let a5 = p.a[4]; let a6 = p.a[5]; let a7 = p.a[6];
    let g1 = p.g1; let g2 = p.g2; let g3 = p.g3;
    let leak = p.leak;

    let mut ns1 = [0.0f64; TRELLIS7_M8_BEAM_WIDTH];
    let mut ns2 = [0.0f64; TRELLIS7_M8_BEAM_WIDTH];
    let mut ns3 = [0.0f64; TRELLIS7_M8_BEAM_WIDTH];
    let mut ns4 = [0.0f64; TRELLIS7_M8_BEAM_WIDTH];
    let mut ns5 = [0.0f64; TRELLIS7_M8_BEAM_WIDTH];
    let mut ns6 = [0.0f64; TRELLIS7_M8_BEAM_WIDTH];
    let mut ns7 = [0.0f64; TRELLIS7_M8_BEAM_WIDTH];
    let mut nbits = [0u64; TRELLIS7_M8_BEAM_WIDTH];
    let mut costs = [1e30f64; TRELLIS7_M8_BEAM_WIDTH * 2];

    for k in 0..TRELLIS7_M8_BEAM_WIDTH {
        let path = &beam[k];
        if path.cost >= 1e29 {
            continue;
        }
        let s1 = path.s1 * leak + c1 * (u - path.y);
        let s2 = path.s2 * leak + c2 * s1 - g1 * path.s3;
        let s3 = path.s3 * leak + c3 * s2;
        let s4 = path.s4 * leak + c4 * s3 - g2 * path.s5;
        let s5 = path.s5 * leak + c5 * s4;
        let s6 = path.s6 * leak + c6 * s5 - g3 * path.s7;
        let s7 = path.s7 * leak + c7 * s6;
        let sigma = u + a1 * s1 + a2 * s2 + a3 * s3 + a4 * s4 + a5 * s5 + a6 * s6 + a7 * s7 + dither;

        let ex4 = (s4.abs() - 1.15).max(0.0);
        let ex5 = (s5.abs() - 1.15).max(0.0);
        let ex6 = (s6.abs() - 1.15).max(0.0);
        let ex7 = (s7.abs() - 1.15).max(0.0);
        let pen = 4.0 * (ex4 * ex4 + ex5 * ex5 + ex6 * ex6 + ex7 * ex7);

        let trans_pos = if path.y < 0.0 { TRELLIS7_M8_ISI_PENALTY } else { 0.0 };
        let trans_neg = if path.y > 0.0 { TRELLIS7_M8_ISI_PENALTY } else { 0.0 };
        let e_pos = sigma - 1.0;
        let e_neg = sigma + 1.0;
        let base = path.cost + pen;
        ns1[k] = s1; ns2[k] = s2; ns3[k] = s3; ns4[k] = s4;
        ns5[k] = s5; ns6[k] = s6; ns7[k] = s7;
        nbits[k] = path.bits << 1;
        costs[2 * k] = base + e_pos * e_pos + trans_pos;
        costs[2 * k + 1] = base + e_neg * e_neg + trans_neg;
    }

    for out_i in 0..TRELLIS7_M8_BEAM_WIDTH {
        let mut best_j = 0;
        let mut best_c = costs[0];
        for j in 1..(TRELLIS7_M8_BEAM_WIDTH * 2) {
            if costs[j] < best_c {
                best_c = costs[j];
                best_j = j;
            }
        }
        costs[best_j] = f64::INFINITY;
        let pk = best_j >> 1;
        let is_pos = (best_j & 1) == 0;
        beam[out_i] = TrellisPath7 {
            s1: ns1[pk], s2: ns2[pk], s3: ns3[pk], s4: ns4[pk],
            s5: ns5[pk], s6: ns6[pk], s7: ns7[pk],
            y: if is_pos { 1.0 } else { -1.0 },
            cost: best_c,
            bits: nbits[pk] | (is_pos as u64),
        };
    }

    let out_bit = ((beam[0].bits >> (TRELLIS7_M8_TRACEBACK - 1)) & 1) as u8;
    for path in beam.iter_mut().skip(1) {
        if (((path.bits >> (TRELLIS7_M8_TRACEBACK - 1)) & 1) as u8) != out_bit {
            path.cost = 1e30;
        }
    }
    out_bit
}

#[inline(always)]
fn normalize_and_clamp_beam7<const N: usize>(beam: &mut [TrellisPath7; N], clamp: f64) {
    let base_cost = beam[0].cost;
    for path in beam.iter_mut() {
        if path.cost < 1e29 {
            path.cost -= base_cost;
        }
        if path.s1.abs() > clamp || path.s7.abs() > clamp || !path.s7.is_finite() {
            path.s1 = path.s1.clamp(-clamp, clamp);
            path.s2 = path.s2.clamp(-clamp, clamp);
            path.s3 = path.s3.clamp(-clamp, clamp);
            path.s4 = path.s4.clamp(-clamp, clamp);
            path.s5 = path.s5.clamp(-clamp, clamp);
            path.s6 = path.s6.clamp(-clamp, clamp);
            path.s7 = path.s7.clamp(-clamp, clamp);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn modulate_channel7_trellis_m8(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    num_blocks: usize,
    inv_ratio: f64,
    p: Ciff7Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    gf: Option<&FirFilter>,
    poly_phases: Option<&PolyphaseBank>,
    phase_name: &str,
    w_period: usize,
    beam: &mut [TrellisPath7; TRELLIS7_M8_BEAM_WIDTH],
    ch_out: &mut [u8],
) {
    let total_bytes = num_blocks * DSD_BLOCK_SIZE;
    let scale = CIFFR_7_SCALE;
    let clamp = CIFFR_7_CLAMP;
    let ratio = 1.0 / inv_ratio;
    let is_min_phase = phase_name.contains("min");

    let mut rng = ditherer.rng;
        let mut prev_gauss = ditherer.prev_gauss;
    let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
    let use_no_dither = matches!(dither_type, DitherType::None);

    if gf.is_none() && w_period > 0 {
        let s1b_stage = upsample_stage1b_4x_slice(pcm, in_len, start_bit, total_bytes, w_period);
        let (pcm, in_len, start_bit, w_period) = if let Some((ref buf, sb, wp)) = s1b_stage {
            (buf.as_slice(), buf.len(), sb, wp)
        } else {
            (pcm, in_len, start_bit, w_period)
        };
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: runtime-checked AVX2 + FMA support
            unsafe {
                modulate_channel7_trellis_m8_avx2(
                    pcm, in_len, start_bit, total_bytes, p,
                    dither_type, ditherer, w_period, beam, ch_out,
                );
            }
            return;
        }
        let inv_w = 1.0 / w_period as f64;
        let mut cur_idx = start_bit / w_period;
        let mut cur_phi = start_bit - cur_idx * w_period;
        let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5) =
            load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
        for _ in 0..cur_phi {
            r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
        }

        for byte_idx in 0..total_bytes {
            let mut byte_val = 0u8;
            for bit in 0..8 {
                let u = r0;
                r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
                cur_phi += 1;
                if cur_phi == w_period {
                    cur_phi = 0;
                    cur_idx += 1;
                    let d = load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
                    r0 = d.0; r1 = d.1; r2 = d.2; r3 = d.3; r4 = d.4; r5 = d.5;
                }

                let dither = if use_fast_gauss {
                    next_reg_hp_gauss_trellis(&mut rng, &mut prev_gauss)
                } else if use_no_dither {
                    0.0
                } else {
                    ditherer.next_dither(dither_type)
                };
                let b = trellis_step7_m8(beam, u, dither, &p);
                byte_val |= b << bit;
            }
            normalize_and_clamp_beam7(beam, clamp);
            ch_out[byte_idx] = byte_val;
        }
    } else {
        for byte_idx in 0..total_bytes {
            let mut byte_val = 0u8;
            let base_sample = start_bit + (byte_idx << 3);
            for bit in 0..8 {
                let out_idx = base_sample + bit;
                let raw = if let Some(gf_ref) = gf {
                    if let Some(phases) = poly_phases {
                        let phi = out_idx % phases.p;
                        let entry = &phases.entries[phi];
                        let k_base = entry.k0 + (out_idx / phases.p) as i32 * phases.q as i32;
                        let t = entry.t;
                        if k_base >= 0 && (k_base as usize + t) <= in_len {
                            let mut acc = 0.0;
                            let start = k_base as usize;
                            for j in 0..t {
                                acc += pcm[start + j] * entry.g[j];
                            }
                            acc
                        } else {
                            fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                        }
                    } else {
                        fir_sample(pcm, in_len, out_idx, ratio, gf_ref)
                    }
                } else {
                    let t_src = out_idx as f64 * inv_ratio;
                    let k = t_src.floor() as usize;
                    let frac = t_src - k as f64;
                    let p1 = if k < in_len { pcm[k] } else { 0.0 };
                    let p2 = if k + 1 < in_len { pcm[k + 1] } else { 0.0 };
                    let p0 = if k > 0 && k - 1 < in_len { pcm[k - 1] } else { p1 };
                    let p3 = if k + 2 < in_len { pcm[k + 2] } else { p2 };
                    if is_min_phase {
                        interpolate_minimum(p0, p1, p2, p3, frac)
                    } else {
                        interpolate_linear(p0, p1, p2, p3, frac)
                    }
                };
                let u = raw * scale;
                let dither = if use_fast_gauss {
                    next_reg_hp_gauss_trellis(&mut rng, &mut prev_gauss)
                } else if use_no_dither {
                    0.0
                } else {
                    ditherer.next_dither(dither_type)
                };
                let b = trellis_step7_m8(beam, u, dither, &p);
                byte_val |= b << bit;
            }
            normalize_and_clamp_beam7(beam, clamp);
            ch_out[byte_idx] = byte_val;
        }
    }

    if use_fast_gauss {
        ditherer.rng = rng;
        ditherer.prev_gauss = prev_gauss;
    }
}

/// Ultra-Light 128-bit XMM (VEX AVX2+FMA) `ASDM7EC-ul` kernel (`M = 2` beam width, `L = 16` lookahead depth).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn modulate_channel7_ec_ul_avx2(
    pcm: &[f64],
    in_len: usize,
    start_bit: usize,
    total_bytes: usize,
    p: Ciff7Coeffs,
    dither_type: DitherType,
    ditherer: &mut DsdChannelDither,
    w_period: usize,
    beam: &mut [TrellisPath7; EC_UL_BEAM_WIDTH],
    ch_out: &mut [u8],
) {
    use std::arch::x86_64::*;

    let scale = CIFFR_7_SCALE;
    let clamp = CIFFR_7_CLAMP;
    let inv_w = 1.0 / w_period as f64;
    let mut cur_idx = start_bit / w_period;
    let mut cur_phi = start_bit - cur_idx * w_period;
    let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5) =
        load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
    for _ in 0..cur_phi {
        r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
    }

    let mut rng = ditherer.rng;
        let mut prev_gauss = ditherer.prev_gauss;
    let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
    let use_no_dither = matches!(dither_type, DitherType::None);

    let mut vs1 = _mm_setr_pd(beam[0].s1, beam[1].s1);
    let mut vs2 = _mm_setr_pd(beam[0].s2, beam[1].s2);
    let mut vs3 = _mm_setr_pd(beam[0].s3, beam[1].s3);
    let mut vs4 = _mm_setr_pd(beam[0].s4, beam[1].s4);
    let mut vs5 = _mm_setr_pd(beam[0].s5, beam[1].s5);
    let mut vs6 = _mm_setr_pd(beam[0].s6, beam[1].s6);
    let mut vs7 = _mm_setr_pd(beam[0].s7, beam[1].s7);
    let mut vy = _mm_setr_pd(beam[0].y, beam[1].y);
    let mut vcost = _mm_setr_pd(beam[0].cost.min(1e20), beam[1].cost.min(1e20));
    let mut bits0 = beam[0].bits;
    let mut bits1 = beam[1].bits;

    let vleak = _mm_set1_pd(p.leak);
    let vc1 = _mm_set1_pd(CIFFR_7_C[0]);
    let vc2 = _mm_set1_pd(CIFFR_7_C[1]);
    let vc3 = _mm_set1_pd(CIFFR_7_C[2]);
    let vc4 = _mm_set1_pd(CIFFR_7_C[3]);
    let vc5 = _mm_set1_pd(CIFFR_7_C[4]);
    let vc6 = _mm_set1_pd(CIFFR_7_C[5]);
    let vc7 = _mm_set1_pd(CIFFR_7_C[6]);
    let vg1 = _mm_set1_pd(p.g1);
    let vg2 = _mm_set1_pd(p.g2);
    let vg3 = _mm_set1_pd(p.g3);
    let va1 = _mm_set1_pd(p.a[0]);
    let va2 = _mm_set1_pd(p.a[1]);
    let va3 = _mm_set1_pd(p.a[2]);
    let va4 = _mm_set1_pd(p.a[3]);
    let va5 = _mm_set1_pd(p.a[4]);
    let va6 = _mm_set1_pd(p.a[5]);
    let va7 = _mm_set1_pd(p.a[6]);
    let vone = _mm_set1_pd(1.0);
    let vzero = _mm_setzero_pd();
    let vpen_w = _mm_set1_pd(3.0);
    let vthresh = _mm_set1_pd(1.20);
    let vsign_mask = _mm_set1_pd(-0.0);
    let vclamp_pos = _mm_set1_pd(clamp);
    let vclamp_neg = _mm_set1_pd(-clamp);

    for byte_idx in 0..total_bytes {
        let mut byte_val = 0u8;
        for bit in 0..8 {
            let u = r0;
            r0 += r1; r1 += r2; r2 += r3; r3 += r4; r4 += r5;
            cur_phi += 1;
            if cur_phi == w_period {
                cur_phi = 0;
                cur_idx += 1;
                let d = load_quintic_forward_diffs(pcm, in_len, cur_idx, inv_w, scale);
                r0 = d.0; r1 = d.1; r2 = d.2; r3 = d.3; r4 = d.4; r5 = d.5;
            }

            let dither = if use_fast_gauss {
                next_reg_hp_gauss(&mut rng, &mut prev_gauss)
            } else if use_no_dither {
                0.0
            } else {
                ditherer.next_dither(dither_type)
            };

            let vu = _mm_set1_pd(u);
            let s1_base = _mm_mul_pd(vs1, vleak);
            let s2_base = _mm_fnmadd_pd(vg1, vs3, _mm_mul_pd(vs2, vleak));
            let s3_base = _mm_mul_pd(vs3, vleak);
            let s4_base = _mm_fnmadd_pd(vg2, vs5, _mm_mul_pd(vs4, vleak));
            let s5_base = _mm_mul_pd(vs5, vleak);
            let s6_base = _mm_fnmadd_pd(vg3, vs7, _mm_mul_pd(vs6, vleak));
            let s7_base = _mm_mul_pd(vs7, vleak);

            let ns1 = _mm_fmadd_pd(vc1, _mm_sub_pd(vu, vy), s1_base);
            let ns2 = _mm_fmadd_pd(vc2, ns1, s2_base);
            let ns3 = _mm_fmadd_pd(vc3, ns2, s3_base);
            let ns4 = _mm_fmadd_pd(vc4, ns3, s4_base);
            let ns5 = _mm_fmadd_pd(vc5, ns4, s5_base);
            let ns6 = _mm_fmadd_pd(vc6, ns5, s6_base);
            let ns7 = _mm_fmadd_pd(vc7, ns6, s7_base);

            let sig_a = _mm_fmadd_pd(va5, ns5, _mm_fmadd_pd(va3, ns3, _mm_fmadd_pd(va1, ns1, _mm_set1_pd(u + dither))));
            let sig_b = _mm_fmadd_pd(va6, ns6, _mm_fmadd_pd(va4, ns4, _mm_mul_pd(va2, ns2)));
            let sigma = _mm_fmadd_pd(va7, ns7, _mm_add_pd(sig_a, sig_b));

            let ex4 = _mm_max_pd(_mm_sub_pd(_mm_andnot_pd(vsign_mask, ns4), vthresh), vzero);
            let ex5 = _mm_max_pd(_mm_sub_pd(_mm_andnot_pd(vsign_mask, ns5), vthresh), vzero);
            let ex6 = _mm_max_pd(_mm_sub_pd(_mm_andnot_pd(vsign_mask, ns6), vthresh), vzero);
            let ex7 = _mm_max_pd(_mm_sub_pd(_mm_andnot_pd(vsign_mask, ns7), vthresh), vzero);
            let ex_sq = _mm_fmadd_pd(ex4, ex4, _mm_fmadd_pd(ex5, ex5, _mm_fmadd_pd(ex6, ex6, _mm_mul_pd(ex7, ex7))));
            let base = _mm_fmadd_pd(vpen_w, ex_sq, vcost);

            let e_pos = _mm_sub_pd(sigma, vone);
            let e_neg = _mm_add_pd(sigma, vone);
            let vc_pos = _mm_fmadd_pd(e_pos, e_pos, base);
            let vc_neg = _mm_fmadd_pd(e_neg, e_neg, base);

            let pos0 = _mm_cvtsd_f64(vc_pos);
            let pos1 = _mm_cvtsd_f64(_mm_unpackhi_pd(vc_pos, vc_pos));
            let neg0 = _mm_cvtsd_f64(vc_neg);
            let neg1 = _mm_cvtsd_f64(_mm_unpackhi_pd(vc_neg, vc_neg));

            let (b0_c, b0_pos, s0_c) = if pos0 <= neg0 {
                (pos0, true, neg0)
            } else {
                (neg0, false, pos0)
            };
            let (b1_c, b1_pos, s1_c) = if pos1 <= neg1 {
                (pos1, true, neg1)
            } else {
                (neg1, false, pos1)
            };
            let (p0, y0_pos, c0, p1, y1_pos, mut c1) = if b0_c <= b1_c {
                if b1_c <= s0_c {
                    (0usize, b0_pos, b0_c, 1usize, b1_pos, b1_c)
                } else {
                    (0usize, b0_pos, b0_c, 0usize, !b0_pos, s0_c)
                }
            } else if b0_c <= s1_c {
                (1usize, b1_pos, b1_c, 0usize, b0_pos, b0_c)
            } else {
                (1usize, b1_pos, b1_c, 1usize, !b1_pos, s1_c)
            };

            const XMM_PERM_MASK_LUT: [[i64; 2]; 4] = [
                [ 0, -1], // mode 0: (p0=0, p1=0) -> [orig0, swap1] = [ns0, ns0]
                [-1, -1], // mode 1: (p0=1, p1=0) -> [swap0, swap1] = [ns1, ns0]
                [ 0,  0], // mode 2: (p0=0, p1=1) -> [orig0, orig1] = [ns0, ns1]
                [-1,  0], // mode 3: (p0=1, p1=1) -> [swap0, orig1] = [ns1, ns1]
            ];
            let vpm = _mm_castsi128_pd(_mm_loadu_si128(
                XMM_PERM_MASK_LUT[p0 | (p1 << 1)].as_ptr() as *const __m128i,
            ));
            vs1 = _mm_blendv_pd(ns1, _mm_shuffle_pd::<1>(ns1, ns1), vpm);
            vs2 = _mm_blendv_pd(ns2, _mm_shuffle_pd::<1>(ns2, ns2), vpm);
            vs3 = _mm_blendv_pd(ns3, _mm_shuffle_pd::<1>(ns3, ns3), vpm);
            vs4 = _mm_blendv_pd(ns4, _mm_shuffle_pd::<1>(ns4, ns4), vpm);
            vs5 = _mm_blendv_pd(ns5, _mm_shuffle_pd::<1>(ns5, ns5), vpm);
            vs6 = _mm_blendv_pd(ns6, _mm_shuffle_pd::<1>(ns6, ns6), vpm);
            vs7 = _mm_blendv_pd(ns7, _mm_shuffle_pd::<1>(ns7, ns7), vpm);

            let par0 = bits0;
            let par1 = bits1;
            bits0 = ((if p0 == 0 { par0 } else { par1 }) << 1) | (y0_pos as u64);
            bits1 = ((if p1 == 0 { par0 } else { par1 }) << 1) | (y1_pos as u64);
            let out_bit = ((bits0 >> (EC_UL_TRACEBACK - 1)) & 1) as u8;
            byte_val |= out_bit << bit;
            if (((bits1 >> (EC_UL_TRACEBACK - 1)) & 1) as u8) != out_bit {
                c1 = 1e20;
            }
            vy = _mm_setr_pd(if y0_pos { 1.0 } else { -1.0 }, if y1_pos { 1.0 } else { -1.0 });
            vcost = _mm_setr_pd(c0, c1);
        }

        let base_c = _mm_movedup_pd(vcost);
        vcost = _mm_max_pd(_mm_sub_pd(vcost, base_c), vzero);

        let ov = _mm_or_pd(
            _mm_cmpgt_pd(_mm_andnot_pd(vsign_mask, vs1), vclamp_pos),
            _mm_cmpgt_pd(_mm_andnot_pd(vsign_mask, vs7), vclamp_pos),
        );
        if _mm_movemask_pd(ov) != 0 {
            vs1 = _mm_min_pd(_mm_max_pd(vs1, vclamp_neg), vclamp_pos);
            vs2 = _mm_min_pd(_mm_max_pd(vs2, vclamp_neg), vclamp_pos);
            vs3 = _mm_min_pd(_mm_max_pd(vs3, vclamp_neg), vclamp_pos);
            vs4 = _mm_min_pd(_mm_max_pd(vs4, vclamp_neg), vclamp_pos);
            vs5 = _mm_min_pd(_mm_max_pd(vs5, vclamp_neg), vclamp_pos);
            vs6 = _mm_min_pd(_mm_max_pd(vs6, vclamp_neg), vclamp_pos);
            vs7 = _mm_min_pd(_mm_max_pd(vs7, vclamp_neg), vclamp_pos);
        }
        ch_out[byte_idx] = byte_val;
    }

    if use_fast_gauss {
        ditherer.rng = rng;
        ditherer.prev_gauss = prev_gauss;
    }

    let mut a1 = [0.0f64; 2]; let mut a2 = [0.0f64; 2]; let mut a3 = [0.0f64; 2];
    let mut a4 = [0.0f64; 2]; let mut a5 = [0.0f64; 2]; let mut a6 = [0.0f64; 2];
    let mut a7 = [0.0f64; 2]; let mut ay = [0.0f64; 2]; let mut ac = [0.0f64; 2];
    _mm_storeu_pd(a1.as_mut_ptr(), vs1);
    _mm_storeu_pd(a2.as_mut_ptr(), vs2);
    _mm_storeu_pd(a3.as_mut_ptr(), vs3);
    _mm_storeu_pd(a4.as_mut_ptr(), vs4);
    _mm_storeu_pd(a5.as_mut_ptr(), vs5);
    _mm_storeu_pd(a6.as_mut_ptr(), vs6);
    _mm_storeu_pd(a7.as_mut_ptr(), vs7);
    _mm_storeu_pd(ay.as_mut_ptr(), vy);
    _mm_storeu_pd(ac.as_mut_ptr(), vcost);
    let bs = [bits0, bits1];
    for k in 0..2 {
        beam[k] = TrellisPath7 {
            s1: a1[k], s2: a2[k], s3: a3[k], s4: a4[k],
            s5: a5[k], s6: a6[k], s7: a7[k],
            y: ay[k],
            cost: if ac[k] >= 1e19 { 1e30 } else { ac[k] },
            bits: bs[k],
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_cubic_hermite_ref(
        pcm: &[f64],
        in_len: usize,
        cur_idx: usize,
        inv_w: f64,
        scale: f64,
    ) -> (f64, f64, f64, f64) {
        let p1 = if cur_idx < in_len { soft_knee_dsd_msa(pcm[cur_idx]) } else { 0.0 };
        let p2 = if cur_idx + 1 < in_len { soft_knee_dsd_msa(pcm[cur_idx + 1]) } else { 0.0 };
        let p0 = if cur_idx > 0 && cur_idx - 1 < in_len { soft_knee_dsd_msa(pcm[cur_idx - 1]) } else { p1 };
        let p3 = if cur_idx + 2 < in_len { soft_knee_dsd_msa(pcm[cur_idx + 2]) } else { p2 };
        let m1 = 0.5 * (p2 - p0);
        let m2 = 0.5 * (p3 - p1);
        let cap_a = 2.0 * p1 - 2.0 * p2 + m1 + m2;
        let cap_b = -3.0 * p1 + 3.0 * p2 - 2.0 * m1 - m2;
        let cap_c = m1;
        let cap_d = p1;
        let h = inv_w;
        let a = scale * cap_a * h * h * h;
        let b = scale * cap_b * h * h;
        let c = scale * cap_c * h;
        let d = scale * cap_d;
        (d, a + b + c, 6.0 * a + 2.0 * b, 6.0 * a)
    }

    #[test]
    fn test_quintic_forward_diffs_accuracy_and_image_suppression() {
        // 100 kHz high-frequency tone at 1.4112 MHz Stage-1B -> 22.5792 MHz (w = 16)
        let fs_in = 1_411_200.0;
        let w = 16usize;
        let n_in = 256usize;
        let pcm: Vec<f64> = (0..n_in)
            .map(|i| 0.4 * (2.0 * PI * 100_000.0 * (i as f64) / fs_in).sin())
            .collect();

        // Check exact knot continuity and compare RMS error vs ideal sine at DSD512 rate
        let fs_out = fs_in * w as f64;
        let scale = 1.0;
        let mut cubic_err_sq = 0.0;
        let mut quintic_err_sq = 0.0;
        let start_k = 32usize;
        let end_k = 200usize;
        for idx in start_k..end_k {
            let (mut c0, mut c1, mut c2, c3) =
                load_cubic_hermite_ref(&pcm, n_in, idx, 1.0 / w as f64, scale);
            let (mut q0, mut q1, mut q2, mut q3, mut q4, q5) =
                load_quintic_forward_diffs(&pcm, n_in, idx, 1.0 / w as f64, scale);
            assert!((q0 - soft_knee_dsd_msa(pcm[idx])).abs() < 1e-12);
            for phi in 0..w {
                let sample_pos = (idx * w + phi) as f64 / fs_out;
                let ideal = 0.4 * (2.0 * PI * 100_000.0 * sample_pos).sin();
                cubic_err_sq += (c0 - ideal).powi(2);
                quintic_err_sq += (q0 - ideal).powi(2);
                c0 += c1; c1 += c2; c2 += c3;
                q0 += q1; q1 += q2; q2 += q3; q3 += q4; q4 += q5;
            }
        }
        let imp_db = 10.0 * (cubic_err_sq / quintic_err_sq.max(1e-30)).log10();
        assert!(
            imp_db > 22.0,
            "Quintic 5th-order error reduction must exceed 22 dB over Cubic Hermite at 100 kHz (got {:.2} dB)",
            imp_db
        );
    }

    fn eval_dsd_20khz_snr_and_isi(order: u8, dsd_rate: u32, num_blocks: usize, amp: f64) -> (f64, f64, f64, f64, f64) {
        let src_rate = 352_800.0;
        let fft_n = (num_blocks - 1) * DSD_SAMPLES_PER_BLOCK;
        let fft_n = fft_n.next_power_of_two() / 2; // e.g. 65536 at 4 blocks, 131072 at 8 blocks
        let sig_bin = ((1000.0 * fft_n as f64) / dsd_rate as f64).round().max(1.0) as usize;
        let freq = sig_bin as f64 * dsd_rate as f64 / fft_n as f64;
        let total_dsd = num_blocks * DSD_SAMPLES_PER_BLOCK;
        let src_dec = (dsd_rate as usize / 352_800).max(1);
        let n_src = total_dsd / src_dec + 64;
        let left: Vec<f64> = (0..n_src)
            .map(|i| amp * (2.0 * PI * freq * (i as f64) / src_rate).sin())
            .collect();
        let right = left.clone();

        let mut modulator = DsdModulator::new(order, "precise-linear", DitherType::Gauss, None);
        modulator.set_dsd_rate(dsd_rate);
        let mut out = vec![0u8; DSD_BLOCK_SIZE * 2 * num_blocks];
        let t0 = std::time::Instant::now();
        modulator.run_blocks(&left, &right, n_src, 0, num_blocks, src_rate / dsd_rate as f64, &mut out);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(modulator.s1_l.is_finite() && modulator.s7_l.is_finite());
        assert!(
            modulator.s1_l.abs() < 8.0 && modulator.s7_l.abs() < 8.0,
            "order={} rate={} amp={} s1={:.3} s7={:.3}",
            order, dsd_rate, amp, modulator.s1_l, modulator.s7_l
        );

        let mut bits = Vec::with_capacity(total_dsd);
        let mut transitions = 0usize;
        let mut prev_bit = 0.0f64;
        for b in 0..num_blocks {
            let off = b * 2 * DSD_BLOCK_SIZE;
            for i in 0..DSD_BLOCK_SIZE {
                let byte = out[off + i];
                for bit in 0..8 {
                    let v = if (byte >> bit) & 1 == 1 { 1.0 } else { -1.0 };
                    if !bits.is_empty() && v != prev_bit {
                        transitions += 1;
                    }
                    prev_bit = v;
                    bits.push(v);
                }
            }
        }
        let transition_rate = transitions as f64 / bits.len() as f64;

        // Measure true 20 Hz - 20 kHz in-band SNR and 20-50 / 50-100 kHz ultrasonic noise directly on 1-bit DSD stream
        let start = bits.len() - fft_n;
        let mut planner = rustfft::FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(fft_n);
        let mut buf: Vec<rustfft::num_complex::Complex<f64>> = (0..fft_n)
            .map(|i| {
                let s = (PI * i as f64 / fft_n as f64).sin();
                let s2 = s * s;
                let win = s2 * s2 * s2;
                rustfft::num_complex::Complex::new(bits[start + i] * win, 0.0)
            })
            .collect();
        fft.process(&mut buf);

        let df = dsd_rate as f64 / fft_n as f64;
        let min_bin = (20.0 / df).ceil() as usize;
        let max_aud_bin = ((20_000.0 / df).floor() as usize).min(fft_n / 2 - 1);
        let max_50k_bin = ((50_000.0 / df).floor() as usize).min(fft_n / 2 - 1);
        let max_100k_bin = ((100_000.0 / df).floor() as usize).min(fft_n / 2 - 1);
        let mut sig_pow = 0.0;
        let mut noise_pow = 0.0;
        for bin in min_bin..=max_aud_bin {
            let pwr = buf[bin].norm_sqr();
            if bin >= sig_bin.saturating_sub(4) && bin <= sig_bin + 4 {
                sig_pow += pwr;
            } else {
                noise_pow += pwr;
            }
        }
        let mut ult_20_50_pow = 0.0;
        for bin in (max_aud_bin + 1)..=max_50k_bin {
            ult_20_50_pow += buf[bin].norm_sqr();
        }
        let mut ult_50_100_pow = 0.0;
        for bin in (max_50k_bin + 1)..=max_100k_bin {
            ult_50_100_pow += buf[bin].norm_sqr();
        }
        let snr_db = 10.0 * (sig_pow / noise_pow.max(1e-30)).log10();
        let ult_20_50k_db = 10.0 * (ult_20_50_pow / sig_pow.max(1e-30)).log10();
        let ult_50_100k_db = 10.0 * (ult_50_100_pow / sig_pow.max(1e-30)).log10();
        (snr_db, ult_20_50k_db, ult_50_100k_db, transition_rate, elapsed_ms)
    }

    #[test]
    fn test_trellis7_m8_dsd64_dsd128_snr_stability_and_isi() {
        #[cfg(target_arch = "x86_64")]
        {
            let pa = [100u32, 20, 50, 10];
            let pb = [5, 80, 15, 30];
            let na = [90, 2, 70, 40];
            let nb = [60, 25, 1, 12];
            let top = select_top8_of_16_fast(pa, pb, na, nb);
            let all = [100u32, 20, 50, 10, 5, 80, 15, 30, 90, 2, 70, 40, 60, 25, 1, 12];
            assert_eq!(top[0], 14); // value 1 is minimum
            let mut chosen: Vec<u32> = top.iter().map(|&i| all[i]).collect();
            chosen.sort();
            assert_eq!(chosen, vec![1, 2, 5, 10, 12, 15, 20, 25]);
        }

        let rates = [
            ("DSD64", 2_822_400u32, 4usize),
            ("DSD128", 5_644_800, 8),
            ("DSD256", 11_289_600, 8),
            ("DSD512", 22_579_200, 8),
        ];

        for (label, rate, blocks) in rates {
            let (snr_s, u20_50_s, u50_100_s, isi_s, ms_s) = eval_dsd_20khz_snr_and_isi(75, rate, blocks, 0.5);
            let (snr_m8, u20_50_m8, u50_100_m8, isi_m8, ms_m8) = eval_dsd_20khz_snr_and_isi(79, rate, blocks, 0.5);
            println!(
                "{} -6dBFS | ASDM7EC-super512+: SNR={:.2}dB 20-50k={:.2}dB 50-100k={:.2}dB trans={:.4} ({:.2}ms) | Trellis7-M8: SNR={:.2}dB 20-50k={:.2}dB 50-100k={:.2}dB trans={:.4} ({:.2}ms)",
                label, snr_s, u20_50_s, u50_100_s, isi_s, ms_s, snr_m8, u20_50_m8, u50_100_m8, isi_m8, ms_m8
            );
            assert!(
                snr_m8 > snr_s,
                "{} Trellis7-M8 audible SNR ({:.2} dB) must surpass ASDM7EC-super ({:.2} dB)",
                label, snr_m8, snr_s
            );
            assert!(
                u20_50_m8 < u20_50_s,
                "{} Trellis7-M8 20-50kHz ultrasonic noise ({:.2} dB) must be lower than ASDM7EC-super ({:.2} dB)",
                label, u20_50_m8, u20_50_s
            );
            assert!(
                u50_100_m8 < u50_100_s,
                "{} Trellis7-M8 50-100kHz ultrasonic noise ({:.2} dB) must be lower than ASDM7EC-super ({:.2} dB)",
                label, u50_100_m8, u50_100_s
            );
            assert!(
                isi_m8 < isi_s,
                "{} Trellis7-M8 transition rate ({:.4}) must be lower than ASDM7EC-super ({:.4})",
                label, isi_m8, isi_s
            );
        }

        // +2.26 dB SACD (amp=0.65) & 0 dBFS (amp=1.0, soft-knee) stability check across DSD64..DSD512
        for (label, rate, blocks) in rates {
            let (snr_hi_s, _, _, _, _) = eval_dsd_20khz_snr_and_isi(75, rate, blocks, 0.65);
            let (snr_hi_m8, u20_50_hi_m8, _, _, _) = eval_dsd_20khz_snr_and_isi(79, rate, blocks, 0.65);
            let (snr_0db_m8, _, _, _, _) = eval_dsd_20khz_snr_and_isi(79, rate, blocks, 1.0);
            println!(
                "{} High-level | +2.26dB SACD: super512+={:.2}dB Trellis7-M8={:.2}dB (20-50k={:.2}dB) | 0dBFS soft-knee={:.2}dB",
                label, snr_hi_s, snr_hi_m8, u20_50_hi_m8, snr_0db_m8
            );
            assert!(snr_hi_m8 > 100.0, "{} +2.26dB SACD unstable: {:.2} dB", label, snr_hi_m8);
            assert!(snr_0db_m8 > 15.0, "{} 0dBFS soft-knee unstable: {:.2} dB", label, snr_0db_m8);
        }
    }
}

