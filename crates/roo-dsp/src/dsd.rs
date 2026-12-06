use std::f64::consts::PI;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use serde::{Deserialize, Serialize};
use crate::fir::{fir_sample, interpolate_linear, interpolate_minimum, FirFilter, PolyphaseBank};
pub use crate::dither::{DitherType, DsdChannelDither, DsdDitherer};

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

#[derive(Clone, Copy)]
pub struct Ciff5Coeffs {
    pub g1: f64,
    pub g2: f64,
    pub a: [f64; 5],
}

pub fn get_ciff5_params(inv_ratio: f64) -> Ciff5Coeffs {
    get_ciff5_params_for_osr(1.0 / inv_ratio)
}

pub fn get_ciff5_params_for_osr(ratio: f64) -> Ciff5Coeffs {
    if ratio >= 384.0 {
        // dsd512
        Ciff5Coeffs {
            g1: 2.6753e-5,
            g2: 1.8678e-4,
            a: [1.167550, 0.882446, 0.571927, 0.330361, 0.211115],
        }
    } else if ratio >= 192.0 {
        // dsd256
        Ciff5Coeffs {
            g1: 1.0701e-4,
            g2: 7.4710e-4,
            a: [1.167598, 0.882338, 0.571526, 0.329978, 0.210111],
        }
    } else if ratio >= 96.0 {
        // dsd128
        Ciff5Coeffs {
            g1: 4.2805e-4,
            g2: 2.9883e-3,
            a: [1.167792, 0.881907, 0.569920, 0.328447, 0.206106],
        }
    } else {
        // dsd64
        Ciff5Coeffs {
            g1: 1.7121e-3,
            g2: 1.1952e-2,
            a: [1.168565, 0.880190, 0.563485, 0.322320, 0.190215],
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
}

pub fn get_ciff7_params(inv_ratio: f64) -> Ciff7Coeffs {
    get_ciff7_params_for_osr(1.0 / inv_ratio)
}

pub fn get_ciff7_params_for_osr(ratio: f64) -> Ciff7Coeffs {
    if ratio >= 384.0 {
        // dsd512
        Ciff7Coeffs {
            g1: 1.9437e-5,
            g2: 9.4667e-5,
            g3: 2.9441e-4,
            a: [1.388919, 1.223895, 1.003589, 0.595969, 0.380464, 0.162117, 0.072051],
        }
    } else if ratio >= 192.0 {
        // dsd256
        Ciff7Coeffs {
            g1: 7.7748e-5,
            g2: 3.7867e-4,
            g3: 1.1776e-3,
            a: [1.389009, 1.223628, 1.002543, 0.594685, 0.378470, 0.161060, 0.070423],
        }
    } else if ratio >= 96.0 {
        // dsd128
        Ciff7Coeffs {
            g1: 3.1099e-4,
            g2: 1.5146e-3,
            g3: 4.7103e-3,
            a: [1.389371, 1.222558, 0.998359, 0.589548, 0.370519, 0.156853, 0.064007],
        }
    } else {
        // dsd64
        Ciff7Coeffs {
            g1: 1.2439e-3,
            g2: 6.0581e-3,
            g3: 1.8839e-2,
            a: [1.390815, 1.218295, 0.981571, 0.568986, 0.339084, 0.140386, 0.039812],
        }
    }
}

/// High-H_inf (H_inf = 1.88) CIFF-5 NTF coefficients dedicated to ASDM5EC M-algorithm Trellis modulator.
/// Greedy 1-bit quantizers diverge at this aggressive NTF, whereas our 32-step M=4 AVX2 Trellis
/// with dual-stage state energy regularization keeps it unconditionally stable even at 0 dBFS.
pub fn get_asdm5ec_params_for_osr(ratio: f64) -> Ciff5Coeffs {
    if ratio >= 384.0 {
        // dsd512
        Ciff5Coeffs {
            g1: 2.245248e-5,
            g2: 1.695662e-4,
            a: [1.434143, 1.452935, 1.320624, 1.108829, 1.093854],
        }
    } else if ratio >= 192.0 {
        // dsd256
        Ciff5Coeffs {
            g1: 8.980970e-5,
            g2: 6.782604e-4,
            a: [1.434172, 1.452893, 1.320277, 1.108385, 1.091812],
        }
    } else if ratio >= 96.0 {
        // dsd128
        Ciff5Coeffs {
            g1: 3.592356e-4,
            g2: 2.712973e-3,
            a: [1.434289, 1.452725, 1.318891, 1.106610, 1.083653],
        }
    } else {
        // dsd64
        Ciff5Coeffs {
            g1: 1.436891e-3,
            g2: 1.085079e-2,
            a: [1.434756, 1.452053, 1.313343, 1.099502, 1.051106],
        }
    }
}

/// Dual-band asymmetric `512+fs` CIFF-5 NTF coefficients dedicated to
/// `ASDM5EC-super 512+fs` (order = 55, H_inf = 1.82).
/// Places 1 resonator notch in the audible band (14.5 kHz at DSD512+, 13.8 kHz at DSD256)
/// and 1 wideband resonator notch in the ultrasonic band (36.0 kHz at DSD512+, 28.0 kHz at DSD256),
/// slashing 20..50 kHz ultrasonic noise while keeping 5th-order AVX2 throughput (~1.75x at DSD512)
/// and rock-solid stability even at 0 dBFS full-scale input.
pub fn get_asdm5ec_super512_params_for_osr(ratio: f64) -> Ciff5Coeffs {
    if ratio >= 384.0 {
        // dsd512+ (dual-band asymmetric notches: 14.5 kHz / 36.0 kHz)
        Ciff5Coeffs {
            g1: 4.070222e-5,
            g2: 6.690410e-4,
            a: [1.396243, 1.358436, 1.176763, 0.935918, 0.863994],
        }
    } else if ratio >= 192.0 {
        // dsd256 (dual-band asymmetric notches: 13.8 kHz / 28.0 kHz)
        Ciff5Coeffs {
            g1: 1.474683e-4,
            g2: 1.618895e-3,
            a: [1.396299, 1.358348, 1.176154, 0.935098, 0.860567],
        }
    } else if ratio >= 96.0 {
        // dsd128 (11.8 kHz / 21.5 kHz fallback)
        Ciff5Coeffs {
            g1: 4.312811e-4,
            g2: 3.817926e-3,
            a: [1.396433, 1.358138, 1.174658, 0.933216, 0.852665],
        }
    } else {
        // dsd64 (10.8 kHz / 18.5 kHz fallback)
        Ciff5Coeffs {
            g1: 1.445071e-3,
            g2: 1.130612e-2,
            a: [1.396894, 1.357414, 1.169449, 0.926825, 0.825868],
        }
    }
}

/// High-H_inf (H_inf = 1.78) CIFF-7 NTF coefficients dedicated to ASDM7EC M-algorithm Trellis modulator.
/// Enables deep 7th-order noise shaping (~21 dB lower audio-band NTF floor than H_inf=1.50),
/// remaining rock-solid stable even at 0 dBFS full-scale input.
pub fn get_asdm7ec_params_for_osr(ratio: f64) -> Ciff7Coeffs {
    if ratio >= 384.0 {
        // dsd512
        Ciff7Coeffs {
            g1: 1.700599e-5,
            g2: 8.515906e-5,
            g3: 2.790184e-4,
            a: [1.710978, 2.011336, 2.278203, 1.907427, 1.745530, 1.084353, 0.722267],
        }
    } else if ratio >= 192.0 {
        // dsd256
        Ciff7Coeffs {
            g1: 6.802387e-5,
            g2: 3.406348e-4,
            g3: 1.116066e-3,
            a: [1.711037, 2.011212, 2.277294, 1.905833, 1.741688, 1.081467, 0.715273],
        }
    } else if ratio >= 96.0 {
        // dsd128
        Ciff7Coeffs {
            g1: 2.720941e-4,
            g2: 1.362516e-3,
            g3: 4.464138e-3,
            a: [1.711274, 2.010715, 2.273657, 1.899451, 1.726334, 1.069939, 0.687462],
        }
    } else {
        // dsd64
        Ciff7Coeffs {
            g1: 1.088354e-3,
            g2: 5.449693e-3,
            g3: 1.785456e-2,
            a: [1.712221, 2.008736, 2.259085, 1.873889, 1.665155, 1.024164, 0.578791],
        }
    }
}

/// Dual-band asymmetric `512+fs` CIFF-7 NTF coefficients dedicated to
/// `ASDM7EC-super 512+fs` (order = 75, H_inf = 1.75).
/// Places 2 Chebyshev resonator notches in the audible band (9.5 kHz & 18.5 kHz) and
/// 1 wideband resonator notch in the ultrasonic band (38.0 kHz at DSD512+, 31.0 kHz at DSD256),
/// preserving ~252+ dB audible-band SNR while simultaneously crushing 20..50 kHz ultrasonic noise.
pub fn get_asdm7ec_super512_params_for_osr(ratio: f64) -> Ciff7Coeffs {
    if ratio >= 384.0 {
        // dsd512+ (dual-band asymmetric notches: 9.5 kHz / 18.5 kHz / 38.0 kHz)
        Ciff7Coeffs {
            g1: 2.329530e-5,
            g2: 1.325120e-4,
            g3: 1.118165e-3,
            a: [1.683733, 1.933274, 2.131229, 1.732776, 1.536566, 0.922766, 0.588928],
        }
    } else if ratio >= 192.0 {
        // dsd256 (dual-band asymmetric notches: 9.2 kHz / 18.2 kHz / 31.0 kHz)
        Ciff7Coeffs {
            g1: 8.738886e-5,
            g2: 5.129933e-4,
            g3: 2.976564e-3,
            a: [1.683848, 1.933024, 2.129569, 1.729706, 1.529691, 0.916768, 0.575189],
        }
    } else if ratio >= 96.0 {
        // dsd128 (8.5 kHz / 16.5 kHz / 23.0 kHz fallback)
        Ciff7Coeffs {
            g1: 2.983843e-4,
            g2: 1.686508e-3,
            g3: 6.553821e-3,
            a: [1.684115, 1.932440, 2.125576, 1.722810, 1.513680, 0.905502, 0.549150],
        }
    } else {
        // dsd64 (8.1 kHz / 14.8 kHz / 19.0 kHz fallback)
        Ciff7Coeffs {
            g1: 1.088917e-3,
            g2: 5.447765e-3,
            g3: 1.785050e-2,
            a: [1.684979, 1.930560, 2.112443, 1.700959, 1.463056, 0.870272, 0.468807],
        }
    }
}

/// Ultra-Linear dual-band asymmetric CIFF-7 NTF coefficients dedicated to
/// `ASDM7EC-ul` (`order = 78`, `M = 8` beam width, `L = 48` traceback depth).
/// Targets H_inf = 1.83 at DSD256/DSD512 (with conservative H_inf = 1.80 at DSD128/DSD64)
/// and places deeper audio/ultrasonic resonator notches (up to 40 kHz at DSD512)
/// while preserving rock-solid stability under 0 dBFS full-scale stress.
pub fn get_asdm7ec_ul_params_for_osr(ratio: f64) -> Ciff7Coeffs {
    if ratio >= 384.0 {
        // dsd512 (H_inf = 1.83, notches: 9.5 kHz / 18.5 kHz / 40.0 kHz)
        Ciff7Coeffs {
            g1: 2.329530e-5,
            g2: 1.325120e-4,
            g3: 1.238962e-3,
            a: [1.753545, 2.137572, 2.524407, 2.210695, 2.120823, 1.384222, 0.967448],
        }
    } else if ratio >= 192.0 {
        // dsd256 (H_inf = 1.83, notches: 9.2 kHz / 18.2 kHz / 32.0 kHz)
        Ciff7Coeffs {
            g1: 8.738886e-5,
            g2: 5.129933e-4,
            g3: 3.171693e-3,
            a: [1.753653, 2.137361, 2.522764, 2.207392, 2.112685, 1.376468, 0.947773],
        }
    } else if ratio >= 96.0 {
        // dsd128 (H_inf = 1.80, notches: 8.5 kHz / 16.5 kHz / 24.0 kHz)
        Ciff7Coeffs {
            g1: 2.983843e-4,
            g2: 1.686508e-3,
            g3: 7.136073e-3,
            a: [1.728835, 2.061551, 2.370181, 2.014894, 1.862561, 1.174609, 0.755652],
        }
    } else {
        // dsd64 (H_inf = 1.80, notches: 8.1 kHz / 14.8 kHz / 19.2 kHz)
        Ciff7Coeffs {
            g1: 1.083826e-3,
            g2: 5.427212e-3,
            g3: 1.826665e-2,
            a: [1.729643, 2.059908, 2.357398, 1.992650, 1.807458, 1.134770, 0.658335],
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
pub const EC_UL_BEAM_WIDTH: usize = 8;
pub const EC_UL_TRACEBACK: u32 = 48;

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
}

pub struct DsdModulator {
    pub order: u8, // 5, 7, 50 (ASDM5EC), 55, 70 (ASDM7EC), 75, 78 (ASDM7EC-ul)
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
fn next_reg_gauss(prng: &mut u64) -> f64 {
    let mut x = *prng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *prng = x;
    let sum = (x as i16 as i32)
        + ((x >> 16) as i16 as i32)
        + ((x >> 32) as i16 as i32)
        + ((x >> 48) as i16 as i32);
    (sum as f64) * DSD_GAUSS_CLT_SCALE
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
        let mut prng = if ditherer.prng1 == 0 { 0x9e37_79b9_7f4a_7c15 } else { ditherer.prng1 };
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

                s1 = s1 * 0.999999 + c1 * (u - y);
                s2 = s2 * 0.999999 + c2 * s1 - g1 * s3;
                s3 = s3 * 0.999999 + c3 * s2;
                s4 = s4 * 0.999999 + c4 * s3 - g2 * s5;
                s5 = s5 * 0.999999 + c5 * s4;

                let dither = if use_fast_gauss {
                    next_reg_gauss(&mut prng)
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
            ditherer.prng1 = prng;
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
            s1 = (s1 * 0.999999 + c1 * (u - y)).clamp(-clamp, clamp);
            s2 = (s2 * 0.999999 + c2 * s1 - g1 * s3).clamp(-clamp, clamp);
            s3 = (s3 * 0.999999 + c3 * s2).clamp(-clamp, clamp);
            s4 = (s4 * 0.999999 + c4 * s3 - g2 * s5).clamp(-clamp, clamp);
            s5 = (s5 * 0.999999 + c5 * s4).clamp(-clamp, clamp);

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
        let mut prng = if ditherer.prng1 == 0 { 0x9e37_79b9_7f4a_7c15 } else { ditherer.prng1 };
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

                s1 = s1 * 0.999999 + c1 * (u - y);
                s2 = s2 * 0.999999 + c2 * s1 - g1 * s3;
                s3 = s3 * 0.999999 + c3 * s2;
                s4 = s4 * 0.999999 + c4 * s3 - g2 * s5;
                s5 = s5 * 0.999999 + c5 * s4;
                s6 = s6 * 0.999999 + c6 * s5 - g3 * s7;
                s7 = s7 * 0.999999 + c7 * s6;

                let dither = if use_fast_gauss {
                    next_reg_gauss(&mut prng)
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
            ditherer.prng1 = prng;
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
            s1 = (s1 * 0.999999 + c1 * (u - y)).clamp(-clamp, clamp);
            s2 = (s2 * 0.999999 + c2 * s1 - g1 * s3).clamp(-clamp, clamp);
            s3 = (s3 * 0.999999 + c3 * s2).clamp(-clamp, clamp);
            s4 = (s4 * 0.999999 + c4 * s3 - g2 * s5).clamp(-clamp, clamp);
            s5 = (s5 * 0.999999 + c5 * s4).clamp(-clamp, clamp);
            s6 = (s6 * 0.999999 + c6 * s5 - g3 * s7).clamp(-clamp, clamp);
            s7 = (s7 * 0.999999 + c7 * s6).clamp(-clamp, clamp);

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
                78 => 78, // ASDM7EC-ul (7th-order Ultra-Linear H_inf=1.90 M=8/L=48 Trellis)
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
}

/// Stateful M-Algorithm (Beam-Search) Trellis step for ASDM5EC (M = 4 paths, L = 32 lookahead depth).
/// Minimizes accumulated (1/NTF)*(u - y) energy across the Trellis horizon, stabilizing H_inf = 1.85 NTF.
#[inline(always)]
fn trellis_step5(beam: &mut [TrellisPath5; EC_BEAM_WIDTH], u: f64, dither: f64, p: &Ciff5Coeffs) -> u8 {
    let c1 = CIFFR_5_C[0]; let c2 = CIFFR_5_C[1]; let c3 = CIFFR_5_C[2]; let c4 = CIFFR_5_C[3]; let c5 = CIFFR_5_C[4];
    let a1 = p.a[0]; let a2 = p.a[1]; let a3 = p.a[2]; let a4 = p.a[3]; let a5 = p.a[4];
    let g1 = p.g1; let g2 = p.g2;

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
        let s1 = path.s1 * 0.999999 + c1 * (u - path.y);
        let s2 = path.s2 * 0.999999 + c2 * s1 - g1 * path.s3;
        let s3 = path.s3 * 0.999999 + c3 * s2;
        let s4 = path.s4 * 0.999999 + c4 * s3 - g2 * path.s5;
        let s5 = path.s5 * 0.999999 + c5 * s4;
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
        let s1 = path.s1 * 0.999999 + c1 * (u - path.y);
        let s2 = path.s2 * 0.999999 + c2 * s1 - g1 * path.s3;
        let s3 = path.s3 * 0.999999 + c3 * s2;
        let s4 = path.s4 * 0.999999 + c4 * s3 - g2 * path.s5;
        let s5 = path.s5 * 0.999999 + c5 * s4;
        let s6 = path.s6 * 0.999999 + c6 * s5 - g3 * path.s7;
        let s7 = path.s7 * 0.999999 + c7 * s6;
        let sigma = u + a1 * s1 + a2 * s2 + a3 * s3 + a4 * s4 + a5 * s5 + a6 * s6 + a7 * s7 + dither;

        let ex5 = (s5.abs() - 1.35).max(0.0);
        let ex6 = (s6.abs() - 1.35).max(0.0);
        let ex7 = (s7.abs() - 1.35).max(0.0);
        let pen = 2.0 * (ex5 * ex5 + ex6 * ex6 + ex7 * ex7);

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

    let mut prng = if ditherer.prng1 == 0 { 0x9e37_79b9_7f4a_7c15 } else { ditherer.prng1 };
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
                    next_reg_gauss(&mut prng)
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
                    next_reg_gauss(&mut prng)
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
        ditherer.prng1 = prng;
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

    let mut prng = if ditherer.prng1 == 0 { 0x9e37_79b9_7f4a_7c15 } else { ditherer.prng1 };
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
                    next_reg_gauss(&mut prng)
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
                    next_reg_gauss(&mut prng)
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
        ditherer.prng1 = prng;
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

    let mut prng = if ditherer.prng1 == 0 { 0x9e37_79b9_7f4a_7c15 } else { ditherer.prng1 };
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

    let vleak = _mm256_set1_pd(0.999999);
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
                next_reg_gauss(&mut prng)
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
        ditherer.prng1 = prng;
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

    let mut prng = if ditherer.prng1 == 0 { 0x9e37_79b9_7f4a_7c15 } else { ditherer.prng1 };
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

    let vleak = _mm256_set1_pd(0.999999);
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
                next_reg_gauss(&mut prng)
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
        ditherer.prng1 = prng;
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

/// Stateful M-Algorithm (Beam-Search) scalar Trellis step for `ASDM7EC-ul` (`M = 8`, `L = 48`).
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

    for k in 0..EC_UL_BEAM_WIDTH {
        let path = &beam[k];
        if path.cost >= 1e29 {
            continue;
        }
        let s1 = path.s1 * 0.999999 + c1 * (u - path.y);
        let s2 = path.s2 * 0.999999 + c2 * s1 - g1 * path.s3;
        let s3 = path.s3 * 0.999999 + c3 * s2;
        let s4 = path.s4 * 0.999999 + c4 * s3 - g2 * path.s5;
        let s5 = path.s5 * 0.999999 + c5 * s4;
        let s6 = path.s6 * 0.999999 + c6 * s5 - g3 * path.s7;
        let s7 = path.s7 * 0.999999 + c7 * s6;
        let sigma = u + a1 * s1 + a2 * s2 + a3 * s3 + a4 * s4 + a5 * s5 + a6 * s6 + a7 * s7 + dither;

        let ex4 = (s4.abs() - 1.15).max(0.0);
        let ex5 = (s5.abs() - 1.15).max(0.0);
        let ex6 = (s6.abs() - 1.15).max(0.0);
        let ex7 = (s7.abs() - 1.15).max(0.0);
        let pen = 3.0 * (ex4 * ex4 + ex5 * ex5 + ex6 * ex6 + ex7 * ex7);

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
    let mut prng = if ditherer.prng1 == 0 { 0x9e37_79b9_7f4a_7c15 } else { ditherer.prng1 };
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
                    next_reg_gauss(&mut prng)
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
                    next_reg_gauss(&mut prng)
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
        ditherer.prng1 = prng;
    }
}

#[cfg(target_arch = "x86_64")]
const HI_BLEND_LUT: [[i64; 4]; 16] = [
    [ 0,  0,  0,  0], [-1,  0,  0,  0], [ 0, -1,  0,  0], [-1, -1,  0,  0],
    [ 0,  0, -1,  0], [-1,  0, -1,  0], [ 0, -1, -1,  0], [-1, -1, -1,  0],
    [ 0,  0,  0, -1], [-1,  0,  0, -1], [ 0, -1,  0, -1], [-1, -1,  0, -1],
    [ 0,  0, -1, -1], [-1,  0, -1, -1], [ 0, -1, -1, -1], [-1, -1, -1, -1],
];

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn cswap_arr(a: &mut [u64; 8], i: usize, j: usize) {
    let x = a[i];
    let y = a[j];
    a[i] = x.min(y);
    a[j] = x.max(y);
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn sort8_u64(a: &mut [u64; 8]) {
    cswap_arr(a, 0, 1);
    cswap_arr(a, 3, 2);
    cswap_arr(a, 4, 5);
    cswap_arr(a, 7, 6);

    cswap_arr(a, 0, 2);
    cswap_arr(a, 1, 3);
    cswap_arr(a, 0, 1);
    cswap_arr(a, 2, 3);

    cswap_arr(a, 6, 4);
    cswap_arr(a, 7, 5);
    cswap_arr(a, 5, 4);
    cswap_arr(a, 7, 6);

    cswap_arr(a, 0, 4);
    cswap_arr(a, 1, 5);
    cswap_arr(a, 2, 6);
    cswap_arr(a, 3, 7);

    cswap_arr(a, 0, 2);
    cswap_arr(a, 1, 3);
    cswap_arr(a, 4, 6);
    cswap_arr(a, 5, 7);

    cswap_arr(a, 0, 1);
    cswap_arr(a, 2, 3);
    cswap_arr(a, 4, 5);
    cswap_arr(a, 6, 7);
}

/// Exact branchless 68-op Batcher bitonic Top-8-of-16 selector on u64-packed `(f32_bits << 4 | idx)`.
/// Returns the 8 lowest-cost indices (0..15) in strictly ascending cost order (`result[0]` = global minimum).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn select_top8_of_16_fast(
    pos_lo: [u32; 4],
    neg_lo: [u32; 4],
    pos_hi: [u32; 4],
    neg_hi: [u32; 4],
) -> [usize; 8] {
    let mut a = [
        ((pos_lo[0] as u64) << 4) | 0,
        ((pos_lo[1] as u64) << 4) | 1,
        ((pos_lo[2] as u64) << 4) | 2,
        ((pos_lo[3] as u64) << 4) | 3,
        ((neg_lo[0] as u64) << 4) | 4,
        ((neg_lo[1] as u64) << 4) | 5,
        ((neg_lo[2] as u64) << 4) | 6,
        ((neg_lo[3] as u64) << 4) | 7,
    ];
    let mut b = [
        ((pos_hi[0] as u64) << 4) | 8,
        ((pos_hi[1] as u64) << 4) | 9,
        ((pos_hi[2] as u64) << 4) | 10,
        ((pos_hi[3] as u64) << 4) | 11,
        ((neg_hi[0] as u64) << 4) | 12,
        ((neg_hi[1] as u64) << 4) | 13,
        ((neg_hi[2] as u64) << 4) | 14,
        ((neg_hi[3] as u64) << 4) | 15,
    ];
    sort8_u64(&mut a);
    sort8_u64(&mut b);

    let mut m = [
        a[0].min(b[7]),
        a[1].min(b[6]),
        a[2].min(b[5]),
        a[3].min(b[4]),
        a[4].min(b[3]),
        a[5].min(b[2]),
        a[6].min(b[1]),
        a[7].min(b[0]),
    ];
    cswap_arr(&mut m, 0, 4);
    cswap_arr(&mut m, 1, 5);
    cswap_arr(&mut m, 2, 6);
    cswap_arr(&mut m, 3, 7);

    cswap_arr(&mut m, 0, 2);
    cswap_arr(&mut m, 1, 3);
    cswap_arr(&mut m, 4, 6);
    cswap_arr(&mut m, 5, 7);

    cswap_arr(&mut m, 0, 1);
    cswap_arr(&mut m, 2, 3);
    cswap_arr(&mut m, 4, 5);
    cswap_arr(&mut m, 6, 7);

    [
        (m[0] & 15) as usize, (m[1] & 15) as usize, (m[2] & 15) as usize, (m[3] & 15) as usize,
        (m[4] & 15) as usize, (m[5] & 15) as usize, (m[6] & 15) as usize, (m[7] & 15) as usize,
    ]
}

/// Dual-YMM AVX2+FMA `ASDM7EC-ul` kernel (`M = 8` beam width, `L = 48` lookahead depth).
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

    let mut prng = if ditherer.prng1 == 0 { 0x9e37_79b9_7f4a_7c15 } else { ditherer.prng1 };
    let use_fast_gauss = matches!(dither_type, DitherType::Gauss);
    let use_no_dither = matches!(dither_type, DitherType::None);

    let mut vs1_lo = _mm256_setr_pd(beam[0].s1, beam[1].s1, beam[2].s1, beam[3].s1);
    let mut vs2_lo = _mm256_setr_pd(beam[0].s2, beam[1].s2, beam[2].s2, beam[3].s2);
    let mut vs3_lo = _mm256_setr_pd(beam[0].s3, beam[1].s3, beam[2].s3, beam[3].s3);
    let mut vs4_lo = _mm256_setr_pd(beam[0].s4, beam[1].s4, beam[2].s4, beam[3].s4);
    let mut vs5_lo = _mm256_setr_pd(beam[0].s5, beam[1].s5, beam[2].s5, beam[3].s5);
    let mut vs6_lo = _mm256_setr_pd(beam[0].s6, beam[1].s6, beam[2].s6, beam[3].s6);
    let mut vs7_lo = _mm256_setr_pd(beam[0].s7, beam[1].s7, beam[2].s7, beam[3].s7);
    let mut vy_lo = _mm256_setr_pd(beam[0].y, beam[1].y, beam[2].y, beam[3].y);
    let mut vcost_lo = _mm256_setr_pd(
        beam[0].cost.min(1e20), beam[1].cost.min(1e20),
        beam[2].cost.min(1e20), beam[3].cost.min(1e20),
    );
    let mut vbits_lo = _mm256_setr_epi64x(
        beam[0].bits as i64, beam[1].bits as i64, beam[2].bits as i64, beam[3].bits as i64,
    );

    let mut vs1_hi = _mm256_setr_pd(beam[4].s1, beam[5].s1, beam[6].s1, beam[7].s1);
    let mut vs2_hi = _mm256_setr_pd(beam[4].s2, beam[5].s2, beam[6].s2, beam[7].s2);
    let mut vs3_hi = _mm256_setr_pd(beam[4].s3, beam[5].s3, beam[6].s3, beam[7].s3);
    let mut vs4_hi = _mm256_setr_pd(beam[4].s4, beam[5].s4, beam[6].s4, beam[7].s4);
    let mut vs5_hi = _mm256_setr_pd(beam[4].s5, beam[5].s5, beam[6].s5, beam[7].s5);
    let mut vs6_hi = _mm256_setr_pd(beam[4].s6, beam[5].s6, beam[6].s6, beam[7].s6);
    let mut vs7_hi = _mm256_setr_pd(beam[4].s7, beam[5].s7, beam[6].s7, beam[7].s7);
    let mut vy_hi = _mm256_setr_pd(beam[4].y, beam[5].y, beam[6].y, beam[7].y);
    let mut vcost_hi = _mm256_setr_pd(
        beam[4].cost.min(1e20), beam[5].cost.min(1e20),
        beam[6].cost.min(1e20), beam[7].cost.min(1e20),
    );
    let mut vbits_hi = _mm256_setr_epi64x(
        beam[4].bits as i64, beam[5].bits as i64, beam[6].bits as i64, beam[7].bits as i64,
    );

    let vleak = _mm256_set1_pd(0.999999);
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

    let mut pos_lo_bits = [0u32; 4];
    let mut neg_lo_bits = [0u32; 4];
    let mut pos_hi_bits = [0u32; 4];
    let mut neg_hi_bits = [0u32; 4];

    #[inline(always)]
    unsafe fn perm_blend_pd(
        lo: __m256d,
        hi: __m256d,
        vperm_lo: __m256i,
        vhi_lo: __m256d,
        vperm_hi: __m256i,
        vhi_hi: __m256d,
    ) -> (__m256d, __m256d) {
        let li = _mm256_castpd_si256(lo);
        let hi_i = _mm256_castpd_si256(hi);
        let out_lo = _mm256_blendv_pd(
            _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(li, vperm_lo)),
            _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(hi_i, vperm_lo)),
            vhi_lo,
        );
        let out_hi = _mm256_blendv_pd(
            _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(li, vperm_hi)),
            _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(hi_i, vperm_hi)),
            vhi_hi,
        );
        (out_lo, out_hi)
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
                next_reg_gauss(&mut prng)
            } else if use_no_dither {
                0.0
            } else {
                ditherer.next_dither(dither_type)
            };

            let vu = _mm256_set1_pd(u);
            let vud = _mm256_set1_pd(u + dither);

            // Parallel leaked state bases (lo + hi interleaved for dual FMA issue)
            let s1_base_lo = _mm256_mul_pd(vs1_lo, vleak);
            let s1_base_hi = _mm256_mul_pd(vs1_hi, vleak);
            let s2_base_lo = _mm256_fnmadd_pd(vg1, vs3_lo, _mm256_mul_pd(vs2_lo, vleak));
            let s2_base_hi = _mm256_fnmadd_pd(vg1, vs3_hi, _mm256_mul_pd(vs2_hi, vleak));
            let s3_base_lo = _mm256_mul_pd(vs3_lo, vleak);
            let s3_base_hi = _mm256_mul_pd(vs3_hi, vleak);
            let s4_base_lo = _mm256_fnmadd_pd(vg2, vs5_lo, _mm256_mul_pd(vs4_lo, vleak));
            let s4_base_hi = _mm256_fnmadd_pd(vg2, vs5_hi, _mm256_mul_pd(vs4_hi, vleak));
            let s5_base_lo = _mm256_mul_pd(vs5_lo, vleak);
            let s5_base_hi = _mm256_mul_pd(vs5_hi, vleak);
            let s6_base_lo = _mm256_fnmadd_pd(vg3, vs7_lo, _mm256_mul_pd(vs6_lo, vleak));
            let s6_base_hi = _mm256_fnmadd_pd(vg3, vs7_hi, _mm256_mul_pd(vs6_hi, vleak));
            let s7_base_lo = _mm256_mul_pd(vs7_lo, vleak);
            let s7_base_hi = _mm256_mul_pd(vs7_hi, vleak);

            let ns1_lo = _mm256_fmadd_pd(vc1, _mm256_sub_pd(vu, vy_lo), s1_base_lo);
            let ns1_hi = _mm256_fmadd_pd(vc1, _mm256_sub_pd(vu, vy_hi), s1_base_hi);
            let ns2_lo = _mm256_fmadd_pd(vc2, ns1_lo, s2_base_lo);
            let ns2_hi = _mm256_fmadd_pd(vc2, ns1_hi, s2_base_hi);
            let ns3_lo = _mm256_fmadd_pd(vc3, ns2_lo, s3_base_lo);
            let ns3_hi = _mm256_fmadd_pd(vc3, ns2_hi, s3_base_hi);
            let ns4_lo = _mm256_fmadd_pd(vc4, ns3_lo, s4_base_lo);
            let ns4_hi = _mm256_fmadd_pd(vc4, ns3_hi, s4_base_hi);
            let ns5_lo = _mm256_fmadd_pd(vc5, ns4_lo, s5_base_lo);
            let ns5_hi = _mm256_fmadd_pd(vc5, ns4_hi, s5_base_hi);
            let ns6_lo = _mm256_fmadd_pd(vc6, ns5_lo, s6_base_lo);
            let ns6_hi = _mm256_fmadd_pd(vc6, ns5_hi, s6_base_hi);
            let ns7_lo = _mm256_fmadd_pd(vc7, ns6_lo, s7_base_lo);
            let ns7_hi = _mm256_fmadd_pd(vc7, ns6_hi, s7_base_hi);

            let sig_a_lo = _mm256_fmadd_pd(va5, ns5_lo, _mm256_fmadd_pd(va3, ns3_lo, _mm256_fmadd_pd(va1, ns1_lo, vud)));
            let sig_b_lo = _mm256_fmadd_pd(va6, ns6_lo, _mm256_fmadd_pd(va4, ns4_lo, _mm256_mul_pd(va2, ns2_lo)));
            let sigma_lo = _mm256_fmadd_pd(va7, ns7_lo, _mm256_add_pd(sig_a_lo, sig_b_lo));

            let sig_a_hi = _mm256_fmadd_pd(va5, ns5_hi, _mm256_fmadd_pd(va3, ns3_hi, _mm256_fmadd_pd(va1, ns1_hi, vud)));
            let sig_b_hi = _mm256_fmadd_pd(va6, ns6_hi, _mm256_fmadd_pd(va4, ns4_hi, _mm256_mul_pd(va2, ns2_hi)));
            let sigma_hi = _mm256_fmadd_pd(va7, ns7_hi, _mm256_add_pd(sig_a_hi, sig_b_hi));

            // Multi-stage adaptive energy barrier (s4..s7 > 1.35) stabilizes H_inf=1.90 at 0 dBFS
            let ex4_lo = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns4_lo), vthresh), vzero);
            let ex5_lo = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns5_lo), vthresh), vzero);
            let ex6_lo = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns6_lo), vthresh), vzero);
            let ex7_lo = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns7_lo), vthresh), vzero);
            let ex_sq_lo = _mm256_fmadd_pd(ex4_lo, ex4_lo, _mm256_fmadd_pd(ex5_lo, ex5_lo, _mm256_fmadd_pd(ex6_lo, ex6_lo, _mm256_mul_pd(ex7_lo, ex7_lo))));
            let base_lo = _mm256_fmadd_pd(vpen_w, ex_sq_lo, vcost_lo);

            let ex4_hi = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns4_hi), vthresh), vzero);
            let ex5_hi = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns5_hi), vthresh), vzero);
            let ex6_hi = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns6_hi), vthresh), vzero);
            let ex7_hi = _mm256_max_pd(_mm256_sub_pd(_mm256_andnot_pd(vsign_mask, ns7_hi), vthresh), vzero);
            let ex_sq_hi = _mm256_fmadd_pd(ex4_hi, ex4_hi, _mm256_fmadd_pd(ex5_hi, ex5_hi, _mm256_fmadd_pd(ex6_hi, ex6_hi, _mm256_mul_pd(ex7_hi, ex7_hi))));
            let base_hi = _mm256_fmadd_pd(vpen_w, ex_sq_hi, vcost_hi);

            let e_pos_lo = _mm256_sub_pd(sigma_lo, vone);
            let e_neg_lo = _mm256_add_pd(sigma_lo, vone);
            let vc_pos_lo = _mm256_fmadd_pd(e_pos_lo, e_pos_lo, base_lo);
            let vc_neg_lo = _mm256_fmadd_pd(e_neg_lo, e_neg_lo, base_lo);

            let e_pos_hi = _mm256_sub_pd(sigma_hi, vone);
            let e_neg_hi = _mm256_add_pd(sigma_hi, vone);
            let vc_pos_hi = _mm256_fmadd_pd(e_pos_hi, e_pos_hi, base_hi);
            let vc_neg_hi = _mm256_fmadd_pd(e_neg_hi, e_neg_hi, base_hi);

            _mm_storeu_si128(pos_lo_bits.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_pos_lo)));
            _mm_storeu_si128(neg_lo_bits.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_neg_lo)));
            _mm_storeu_si128(pos_hi_bits.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_pos_hi)));
            _mm_storeu_si128(neg_hi_bits.as_mut_ptr() as *mut __m128i, _mm_castps_si128(_mm256_cvtpd_ps(vc_neg_hi)));

            let w = select_top8_of_16_fast(pos_lo_bits, neg_lo_bits, pos_hi_bits, neg_hi_bits);

            let vperm_lo = _mm256_setr_epi64x(
                LANE_PERM_64[w[0] & 3], LANE_PERM_64[w[1] & 3],
                LANE_PERM_64[w[2] & 3], LANE_PERM_64[w[3] & 3],
            );
            let vperm_hi = _mm256_setr_epi64x(
                LANE_PERM_64[w[4] & 3], LANE_PERM_64[w[5] & 3],
                LANE_PERM_64[w[6] & 3], LANE_PERM_64[w[7] & 3],
            );

            let hi_mask_lo = (((w[0] & 8) != 0) as usize)
                | ((((w[1] & 8) != 0) as usize) << 1)
                | ((((w[2] & 8) != 0) as usize) << 2)
                | ((((w[3] & 8) != 0) as usize) << 3);
            let hi_mask_hi = (((w[4] & 8) != 0) as usize)
                | ((((w[5] & 8) != 0) as usize) << 1)
                | ((((w[6] & 8) != 0) as usize) << 2)
                | ((((w[7] & 8) != 0) as usize) << 3);
            let vhi_lo = _mm256_castsi256_pd(_mm256_loadu_si256(HI_BLEND_LUT[hi_mask_lo].as_ptr() as *const __m256i));
            let vhi_hi = _mm256_castsi256_pd(_mm256_loadu_si256(HI_BLEND_LUT[hi_mask_hi].as_ptr() as *const __m256i));

            (vs1_lo, vs1_hi) = perm_blend_pd(ns1_lo, ns1_hi, vperm_lo, vhi_lo, vperm_hi, vhi_hi);
            (vs2_lo, vs2_hi) = perm_blend_pd(ns2_lo, ns2_hi, vperm_lo, vhi_lo, vperm_hi, vhi_hi);
            (vs3_lo, vs3_hi) = perm_blend_pd(ns3_lo, ns3_hi, vperm_lo, vhi_lo, vperm_hi, vhi_hi);
            (vs4_lo, vs4_hi) = perm_blend_pd(ns4_lo, ns4_hi, vperm_lo, vhi_lo, vperm_hi, vhi_hi);
            (vs5_lo, vs5_hi) = perm_blend_pd(ns5_lo, ns5_hi, vperm_lo, vhi_lo, vperm_hi, vhi_hi);
            (vs6_lo, vs6_hi) = perm_blend_pd(ns6_lo, ns6_hi, vperm_lo, vhi_lo, vperm_hi, vhi_hi);
            (vs7_lo, vs7_hi) = perm_blend_pd(ns7_lo, ns7_hi, vperm_lo, vhi_lo, vperm_hi, vhi_hi);

            let y_mask_lo = (((w[0] & 4) == 0) as usize)
                | ((((w[1] & 4) == 0) as usize) << 1)
                | ((((w[2] & 4) == 0) as usize) << 2)
                | ((((w[3] & 4) == 0) as usize) << 3);
            let y_mask_hi = (((w[4] & 4) == 0) as usize)
                | ((((w[5] & 4) == 0) as usize) << 1)
                | ((((w[6] & 4) == 0) as usize) << 2)
                | ((((w[7] & 4) == 0) as usize) << 3);
            vy_lo = _mm256_loadu_pd(Y_MASK_LUT[y_mask_lo].as_ptr());
            vy_hi = _mm256_loadu_pd(Y_MASK_LUT[y_mask_hi].as_ptr());

            let (vcp_lo, vcp_hi) = perm_blend_pd(vc_pos_lo, vc_pos_hi, vperm_lo, vhi_lo, vperm_hi, vhi_hi);
            let (vcn_lo, vcn_hi) = perm_blend_pd(vc_neg_lo, vc_neg_hi, vperm_lo, vhi_lo, vperm_hi, vhi_hi);
            let vcost_sel_lo = _mm256_blendv_pd(vcp_lo, vcn_lo, vy_lo);
            let vcost_sel_hi = _mm256_blendv_pd(vcp_hi, vcn_hi, vy_hi);

            let (vb_lo_pd, vb_hi_pd) = perm_blend_pd(
                _mm256_castsi256_pd(vbits_lo),
                _mm256_castsi256_pd(vbits_hi),
                vperm_lo,
                vhi_lo,
                vperm_hi,
                vhi_hi,
            );
            let vbits_perm_lo = _mm256_castpd_si256(vb_lo_pd);
            let vbits_perm_hi = _mm256_castpd_si256(vb_hi_pd);
            let vnew_bits_lo = _mm256_loadu_si256(Y_BIT_LUT[y_mask_lo].as_ptr() as *const __m256i);
            let vnew_bits_hi = _mm256_loadu_si256(Y_BIT_LUT[y_mask_hi].as_ptr() as *const __m256i);
            vbits_lo = _mm256_or_si256(_mm256_add_epi64(vbits_perm_lo, vbits_perm_lo), vnew_bits_lo);
            vbits_hi = _mm256_or_si256(_mm256_add_epi64(vbits_perm_hi, vbits_perm_hi), vnew_bits_hi);

            let vanc_sign_lo = _mm256_castsi256_pd(_mm256_slli_epi64(vbits_lo, (64 - EC_UL_TRACEBACK) as i32));
            let vanc_sign_hi = _mm256_castsi256_pd(_mm256_slli_epi64(vbits_hi, (64 - EC_UL_TRACEBACK) as i32));
            let out_bit = (_mm256_movemask_pd(vanc_sign_lo) & 1) as u8;
            byte_val |= out_bit << bit;

            let vanc0 = _mm256_permute4x64_pd(vanc_sign_lo, 0x00);
            vcost_lo = _mm256_blendv_pd(vcost_sel_lo, vprune_cost, _mm256_xor_pd(vanc_sign_lo, vanc0));
            vcost_hi = _mm256_blendv_pd(vcost_sel_hi, vprune_cost, _mm256_xor_pd(vanc_sign_hi, vanc0));
        }

        let base_c = _mm256_broadcastsd_pd(_mm256_castpd256_pd128(vcost_lo));
        vcost_lo = _mm256_max_pd(_mm256_sub_pd(vcost_lo, base_c), vzero);
        vcost_hi = _mm256_max_pd(_mm256_sub_pd(vcost_hi, base_c), vzero);

        let ov = _mm256_or_pd(
            _mm256_or_pd(
                _mm256_cmp_pd(_mm256_andnot_pd(vsign_mask, vs1_lo), vclamp_pos, _CMP_GT_OQ),
                _mm256_cmp_pd(_mm256_andnot_pd(vsign_mask, vs7_lo), vclamp_pos, _CMP_GT_OQ),
            ),
            _mm256_or_pd(
                _mm256_cmp_pd(_mm256_andnot_pd(vsign_mask, vs1_hi), vclamp_pos, _CMP_GT_OQ),
                _mm256_cmp_pd(_mm256_andnot_pd(vsign_mask, vs7_hi), vclamp_pos, _CMP_GT_OQ),
            ),
        );
        if _mm256_movemask_pd(ov) != 0 {
            vs1_lo = _mm256_min_pd(_mm256_max_pd(vs1_lo, vclamp_neg), vclamp_pos);
            vs2_lo = _mm256_min_pd(_mm256_max_pd(vs2_lo, vclamp_neg), vclamp_pos);
            vs3_lo = _mm256_min_pd(_mm256_max_pd(vs3_lo, vclamp_neg), vclamp_pos);
            vs4_lo = _mm256_min_pd(_mm256_max_pd(vs4_lo, vclamp_neg), vclamp_pos);
            vs5_lo = _mm256_min_pd(_mm256_max_pd(vs5_lo, vclamp_neg), vclamp_pos);
            vs6_lo = _mm256_min_pd(_mm256_max_pd(vs6_lo, vclamp_neg), vclamp_pos);
            vs7_lo = _mm256_min_pd(_mm256_max_pd(vs7_lo, vclamp_neg), vclamp_pos);
            vs1_hi = _mm256_min_pd(_mm256_max_pd(vs1_hi, vclamp_neg), vclamp_pos);
            vs2_hi = _mm256_min_pd(_mm256_max_pd(vs2_hi, vclamp_neg), vclamp_pos);
            vs3_hi = _mm256_min_pd(_mm256_max_pd(vs3_hi, vclamp_neg), vclamp_pos);
            vs4_hi = _mm256_min_pd(_mm256_max_pd(vs4_hi, vclamp_neg), vclamp_pos);
            vs5_hi = _mm256_min_pd(_mm256_max_pd(vs5_hi, vclamp_neg), vclamp_pos);
            vs6_hi = _mm256_min_pd(_mm256_max_pd(vs6_hi, vclamp_neg), vclamp_pos);
            vs7_hi = _mm256_min_pd(_mm256_max_pd(vs7_hi, vclamp_neg), vclamp_pos);
        }
        ch_out[byte_idx] = byte_val;
    }

    if use_fast_gauss {
        ditherer.prng1 = prng;
    }

    #[inline(always)]
    unsafe fn store_half(
        s1: __m256d, s2: __m256d, s3: __m256d, s4: __m256d,
        s5: __m256d, s6: __m256d, s7: __m256d,
        y: __m256d, cost: __m256d, bits: __m256i,
        dst: &mut [TrellisPath7],
    ) {
        let mut a1 = [0.0f64; 4]; let mut a2 = [0.0f64; 4]; let mut a3 = [0.0f64; 4];
        let mut a4 = [0.0f64; 4]; let mut a5 = [0.0f64; 4]; let mut a6 = [0.0f64; 4];
        let mut a7 = [0.0f64; 4]; let mut ay = [0.0f64; 4]; let mut ac = [0.0f64; 4]; let mut ab = [0u64; 4];
        _mm256_storeu_pd(a1.as_mut_ptr(), s1);
        _mm256_storeu_pd(a2.as_mut_ptr(), s2);
        _mm256_storeu_pd(a3.as_mut_ptr(), s3);
        _mm256_storeu_pd(a4.as_mut_ptr(), s4);
        _mm256_storeu_pd(a5.as_mut_ptr(), s5);
        _mm256_storeu_pd(a6.as_mut_ptr(), s6);
        _mm256_storeu_pd(a7.as_mut_ptr(), s7);
        _mm256_storeu_pd(ay.as_mut_ptr(), y);
        _mm256_storeu_pd(ac.as_mut_ptr(), cost);
        _mm256_storeu_si256(ab.as_mut_ptr() as *mut __m256i, bits);
        for k in 0..4 {
            dst[k] = TrellisPath7 {
                s1: a1[k], s2: a2[k], s3: a3[k], s4: a4[k],
                s5: a5[k], s6: a6[k], s7: a7[k],
                y: ay[k],
                cost: if ac[k] >= 1e19 { 1e30 } else { ac[k] },
                bits: ab[k],
            };
        }
    }

    store_half(vs1_lo, vs2_lo, vs3_lo, vs4_lo, vs5_lo, vs6_lo, vs7_lo, vy_lo, vcost_lo, vbits_lo, &mut beam[..4]);
    store_half(vs1_hi, vs2_hi, vs3_hi, vs4_hi, vs5_hi, vs6_hi, vs7_hi, vy_hi, vcost_hi, vbits_hi, &mut beam[4..]);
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
}

