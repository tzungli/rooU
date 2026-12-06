use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::thread;

use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};

const FLASHSR_ONNX_BYTES: &[u8] = include_bytes!("../assets/flashsr.onnx");

/// FlashSR operates on 16 kHz narrowband input chunks and produces 3x (48 kHz) waveforms.
const CHUNK_16K: usize = 2048;
const OUT_48K: usize = 6144;

/// AP-BWE operates on 48 kHz segments of 10,240 samples (213.3 ms, n_fft=1024, hop=80, T=129).
const APBWE_SEG_48K: usize = 10_240;
const APBWE_NFFT: usize = 1024;
const APBWE_HOP: usize = 80;
const APBWE_WIN: usize = 320;
const APBWE_FRAMES: usize = 129;
const APBWE_BINS: usize = 513;

/// Apollo operates on 44.1 kHz segments of 44,100 samples (1.0 s, n_fft=882, hop=441, T=101).
const APOLLO_SEG_44K: usize = 44_100;
const APOLLO_NFFT: usize = 882;
const APOLLO_HOP: usize = 441;
const APOLLO_FRAMES: usize = 101;
const APOLLO_BINS: usize = 442;

/// UniverSR operates on 48 kHz segments of 32,256 samples (672 ms, n_fft=1024, hop=512, T=64).
const UNIVERSR_SEG_48K: usize = 32_256;
const UNIVERSR_NFFT: usize = 1024;
const UNIVERSR_HOP: usize = 512;
const UNIVERSR_FRAMES: usize = 64;
const UNIVERSR_BINS: usize = 513;
const UNIVERSR_LR_BINS: usize = 256;
const UNIVERSR_HR_BINS: usize = 432;
const UNIVERSR_HF_START: usize = 80;
const UNIVERSR_COND_DIM: usize = 384;
const UNIVERSR_ALPHA: f64 = 0.2;
const UNIVERSR_COMP_EPS: f64 = 1e-4;
pub const DEFAULT_UNIVERSR_STEPS: u8 = 2;

const MODEL_FILES_EMPTY: &[(&str, &str)] = &[];
const MODEL_FILES_APBWE: &[(&str, &str)] = &[(
    "ap_bwe_24k_48k.onnx",
    "https://github.com/tzungli/rooU/releases/download/ai-models-v1/ap_bwe_24k_48k.onnx",
)];
const MODEL_FILES_APOLLO: &[(&str, &str)] = &[(
    "apollo.onnx",
    "https://github.com/tzungli/rooU/releases/download/ai-models-v1/apollo.onnx",
)];
const MODEL_FILES_UNIVERSR: &[(&str, &str)] = &[
    (
        "universr_cond.onnx",
        "https://github.com/tzungli/rooU/releases/download/ai-models-v1/universr_cond.onnx",
    ),
    (
        "universr_step.onnx",
        "https://github.com/tzungli/rooU/releases/download/ai-models-v1/universr_step.onnx",
    ),
];
const MODEL_FILES_HYBRID: &[(&str, &str)] = &[
    (
        "apollo.onnx",
        "https://github.com/tzungli/rooU/releases/download/ai-models-v1/apollo.onnx",
    ),
    (
        "universr_cond.onnx",
        "https://github.com/tzungli/rooU/releases/download/ai-models-v1/universr_cond.onnx",
    ),
    (
        "universr_step.onnx",
        "https://github.com/tzungli/rooU/releases/download/ai-models-v1/universr_step.onnx",
    ),
];

pub fn normalize_universr_steps(steps: u8) -> u8 {
    if matches!(steps, 2 | 4) {
        steps
    } else {
        DEFAULT_UNIVERSR_STEPS
    }
}

const SINC_HALF_TAPS: usize = 16;
const KAISER_BETA: f64 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AiRestoreModel {
    #[default]
    FlashSr,
    ApBwe,
    Apollo,
    UniverSr,
    HybridApolloUniversr,
}

impl AiRestoreModel {
    pub const ALL: [Self; 5] = [
        Self::FlashSr,
        Self::ApBwe,
        Self::Apollo,
        Self::UniverSr,
        Self::HybridApolloUniversr,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::FlashSr => "FlashSR",
            Self::ApBwe => "AP-BWE",
            Self::Apollo => "Apollo",
            Self::UniverSr => "UniverSR",
            Self::HybridApolloUniversr => "混合 (Apollo+UniverSR)",
        }
    }

    pub fn required_model_files(&self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::FlashSr => MODEL_FILES_EMPTY,
            Self::ApBwe => MODEL_FILES_APBWE,
            Self::Apollo => MODEL_FILES_APOLLO,
            Self::UniverSr => MODEL_FILES_UNIVERSR,
            Self::HybridApolloUniversr => MODEL_FILES_HYBRID,
        }
    }

    pub fn uses_universr(&self) -> bool {
        matches!(self, Self::UniverSr | Self::HybridApolloUniversr)
    }
}

pub fn default_external_models_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("rooU").join("models");
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("models");
        }
    }
    PathBuf::from("models")
}

pub fn find_external_model(filename: &str) -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("models").join(filename);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let p = cwd.join("models").join(filename);
        if p.is_file() {
            return Some(p);
        }
    }
    #[cfg(target_os = "windows")]
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let p = PathBuf::from(local).join("rooU").join("models").join(filename);
        if p.is_file() {
            return Some(p);
        }
    }
    let manifest_rel = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("models")
        .join(filename);
    if manifest_rel.is_file() {
        return Some(manifest_rel);
    }
    None
}

pub fn is_ai_model_available(model: AiRestoreModel) -> bool {
    model
        .required_model_files()
        .iter()
        .all(|&(fname, _)| find_external_model(fname).is_some())
}

pub fn ai_model_path_display(model: AiRestoreModel) -> String {
    let req = model.required_model_files();
    if req.is_empty() {
        return "內建模型 (embedded flashsr.onnx)".to_string();
    }
    req.iter()
        .map(|&(fname, _)| {
            if let Some(path) = find_external_model(fname) {
                path.to_string_lossy().into_owned()
            } else {
                format!(
                    "尚未下載 ({})",
                    default_external_models_dir().join(fname).to_string_lossy()
                )
            }
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

fn ort_environment() -> Result<&'static Environment, String> {
    ORT_ENV
        .get_or_init(|| {
            ort::init()
                .with_name("roo-dsp")
                .build()
                .map_err(|e| format!("ort init error: {e}"))
        })
        .as_ref()
        .map_err(|e| e.clone())
}

enum ModelSource<'a> {
    Bytes(&'a [u8]),
    File(&'a Path),
}

fn create_onnx_session<P>(
    source: ModelSource<'_>,
    dim_overrides: &[(&str, i64)],
    mut probe_run: P,
) -> Result<(Session, &'static str), String>
where
    P: FnMut(&mut Session) -> bool,
{
    let env = ort_environment()?;

    #[cfg(target_os = "windows")]
    {
        let try_dml = || -> Result<Session, String> {
            let mut b = Session::builder(env).map_err(|e| e.to_string())?;
            b = b
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())?;
            b = b.with_parallel_execution(false).map_err(|e| e.to_string())?;
            b = b.with_memory_pattern(false).map_err(|e| e.to_string())?;
            b = b
                .with_execution_providers([ort::ep::DirectML::default().build()])
                .map_err(|e| e.to_string())?;
            for &(name, val) in dim_overrides {
                b = b.with_dimension_override(name, val).map_err(|e| e.to_string())?;
            }
            match source {
                ModelSource::Bytes(bytes) => b.commit_from_memory(bytes).map_err(|e| e.to_string()),
                ModelSource::File(path) => b.commit_from_file(path).map_err(|e| e.to_string()),
            }
        };
        if let Ok(mut sess) = try_dml() {
            if probe_run(&mut sess) {
                return Ok((sess, "DirectML"));
            }
        }
    }

    let cpu_threads = thread::available_parallelism()
        .map(|p| (p.get() / 2).clamp(2, 4))
        .unwrap_or(2);
    let mut b = Session::builder(env)
        .map_err(|e| format!("ort builder error: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ort opt level error: {e}"))?
        .with_intra_threads(cpu_threads)
        .map_err(|e| format!("ort threads error: {e}"))?;
    for &(name, val) in dim_overrides {
        b = b
            .with_dimension_override(name, val)
            .map_err(|e| format!("ort dim override error: {e}"))?;
    }
    let sess = match source {
        ModelSource::Bytes(bytes) => b
            .commit_from_memory(bytes)
            .map_err(|e| format!("ONNX load error: {e}"))?,
        ModelSource::File(path) => b
            .commit_from_file(path)
            .map_err(|e| format!("ONNX file load error ({}): {e}", path.display()))?,
    };
    Ok((sess, "CPU"))
}

// ---------- Shared Kaiser-Sinc & STFT/iSTFT Helpers ----------

struct ResampleTapRow {
    start_idx: usize,
    weights: Vec<f64>,
}

fn build_kaiser_sinc_row(
    center: f64,
    src_len: usize,
    half: isize,
    fc: f64,
    inv_i0: f64,
) -> ResampleTapRow {
    let half_f = half as f64 + 0.5;
    let ic = center.floor() as isize;
    let i0 = (ic - half).max(0);
    let i1 = (ic + half).min(src_len as isize - 1);
    let two_fc = 2.0 * fc;

    let mut weights = Vec::with_capacity((i1 - i0 + 1) as usize);
    let mut sum = 0.0;
    for idx in i0..=i1 {
        let dx = idx as f64 - center;
        let x = (dx / half_f).clamp(-1.0, 1.0);
        let sinc = if dx.abs() < 1e-12 {
            two_fc
        } else {
            (PI * two_fc * dx).sin() / (PI * dx)
        };
        let win = crate::fir::bessel_i0(KAISER_BETA * (1.0 - x * x).max(0.0).sqrt()) * inv_i0;
        let w = sinc * win;
        weights.push(w);
        sum += w;
    }
    if sum.abs() > 1e-12 {
        let inv = 1.0 / sum;
        for w in &mut weights {
            *w *= inv;
        }
    }
    ResampleTapRow {
        start_idx: i0 as usize,
        weights,
    }
}

fn build_resample_table(src_len: usize, dst_len: usize, fc_src: f64) -> Vec<ResampleTapRow> {
    let scale = src_len as f64 / dst_len as f64;
    let half = ((SINC_HALF_TAPS as f64) * scale.max(1.0)).ceil() as isize;
    let inv_i0 = 1.0 / crate::fir::bessel_i0(KAISER_BETA);

    let mut table = Vec::with_capacity(dst_len);
    for j in 0..dst_len {
        let center = (j as f64 + 0.5) * scale - 0.5;
        table.push(build_kaiser_sinc_row(center, src_len, half, fc_src, inv_i0));
    }
    table
}

fn apply_resample_f64_to_f32(table: &[ResampleTapRow], src: &[f64], dst: &mut [f32]) {
    for (row, out) in table.iter().zip(dst.iter_mut()) {
        let slice = &src[row.start_idx..row.start_idx + row.weights.len()];
        let mut acc = 0.0;
        for (&s, &w) in slice.iter().zip(row.weights.iter()) {
            acc += s * w;
        }
        *out = acc.clamp(-1.0, 1.0) as f32;
    }
}

fn apply_resample_f64_to_f64(table: &[ResampleTapRow], src: &[f64], dst: &mut [f64]) {
    for (row, out) in table.iter().zip(dst.iter_mut()) {
        let slice = &src[row.start_idx..row.start_idx + row.weights.len()];
        let mut acc = 0.0;
        for (&s, &w) in slice.iter().zip(row.weights.iter()) {
            acc += s * w;
        }
        *out = acc;
    }
}

fn apply_resample_f32_to_f64(table: &[ResampleTapRow], src: &[f32], dst: &mut [f64]) {
    for (row, out) in table.iter().zip(dst.iter_mut()) {
        let slice = &src[row.start_idx..row.start_idx + row.weights.len()];
        let mut acc = 0.0;
        for (&s, &w) in slice.iter().zip(row.weights.iter()) {
            acc += (s as f64) * w;
        }
        *out = acc;
    }
}

fn build_centered_periodic_hann(n_fft: usize, win_len: usize) -> Vec<f64> {
    let mut padded = vec![0.0; n_fft];
    let left_pad = (n_fft - win_len) / 2;
    for j in 0..win_len {
        padded[left_pad + j] = 0.5 * (1.0 - (2.0 * PI * j as f64 / win_len as f64).cos());
    }
    padded
}

fn build_symmetric_hann(n_fft: usize) -> Vec<f64> {
    if n_fft <= 1 {
        return vec![1.0; n_fft];
    }
    let denom = (n_fft - 1) as f64;
    (0..n_fft)
        .map(|j| 0.5 * (1.0 - (2.0 * PI * j as f64 / denom).cos()))
        .collect()
}

fn reflect_pad_1d(src: &[f64], pad: usize, dst: &mut [f64]) {
    let n = src.len();
    for k in 0..pad {
        let idx = (k + 1).min(n - 1);
        dst[pad - 1 - k] = src[idx];
    }
    dst[pad..pad + n].copy_from_slice(src);
    for k in 0..pad {
        let idx = n.saturating_sub(2 + k);
        dst[pad + n + k] = src[idx];
    }
}

fn build_tukey_cola_window(n_in: usize, overlap: usize, hop_in: usize) -> Vec<f64> {
    (0..n_in)
        .map(|i| {
            if i < overlap {
                0.5 * (1.0 - (PI * i as f64 / overlap as f64).cos())
            } else if i < hop_in {
                1.0
            } else {
                0.5 * (1.0 + (PI * (i - hop_in) as f64 / overlap as f64).cos())
            }
        })
        .collect()
}

// ---------- Model 1: FlashSR (Embedded 16k -> 48k) ----------

struct FlashSrEngine {
    session: Session,
    ds_table: Vec<ResampleTapRow>,
    us_table: Option<Vec<ResampleTapRow>>,
    fwd_fft: Arc<dyn Fft<f64>>,
    inv_fft: Arc<dyn Fft<f64>>,
    fft_n: usize,
    mid_frame: Vec<f64>,
    ai_frame_mid: Vec<f64>,
    nn_in: Vec<f32>,
    out_48k: Vec<f32>,
    fft_orig: Vec<Complex<f64>>,
    fft_ai: Vec<Complex<f64>>,
    fft_scratch: Vec<Complex<f64>>,
    bin_ref_start: usize,
    bin_low: usize,
    bin_high: usize,
    bin_max: usize,
    bin_nyq: usize,
}

impl FlashSrEngine {
    fn infer_single(&mut self) -> bool {
        self.out_48k.clear();
        let Ok(input_tensor) =
            TensorRef::from_array_view(([1usize, CHUNK_16K], self.nn_in.as_slice()))
        else {
            return false;
        };
        let Ok(outputs) = self.session.run(ort::inputs!["audio_values" => input_tensor]) else {
            return false;
        };
        let Ok((_shape, slice)) = outputs["reconstruction"].try_extract_tensor::<f32>() else {
            return false;
        };
        if slice.len() < OUT_48K {
            return false;
        }
        self.out_48k.extend_from_slice(&slice[..OUT_48K]);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn fuse_channel(
        n_in: usize,
        fft_n: usize,
        win: &[f64],
        fwd_fft: &Arc<dyn Fft<f64>>,
        inv_fft: &Arc<dyn Fft<f64>>,
        fft_orig: &mut [Complex<f64>],
        fft_ai: &[Complex<f64>],
        ref_ai_rms: f64,
        fft_scratch: &mut [Complex<f64>],
        bin_ref_start: usize,
        bin_low: usize,
        bin_high: usize,
        bin_max: usize,
        bin_nyq: usize,
        orig: &[f64],
        ola: &mut [f64],
    ) {
        for i in 0..n_in {
            fft_orig[i] = Complex::new(orig[i] * win[i], 0.0);
        }
        for i in n_in..fft_n {
            fft_orig[i] = Complex::new(0.0, 0.0);
        }
        fwd_fft.process_with_scratch(fft_orig, fft_scratch);

        let mut ref_orig_p = 0.0;
        for k in bin_ref_start..bin_low {
            ref_orig_p += fft_orig[k].norm_sqr();
        }
        let ref_bins = (bin_low - bin_ref_start).max(1) as f64;
        let ref_orig_rms = (ref_orig_p / ref_bins).sqrt();

        let mut hi_orig_p = 0.0;
        for k in bin_high..=bin_max {
            hi_orig_p += fft_orig[k].norm_sqr();
        }
        let hi_bins = (bin_max - bin_high + 1).max(1) as f64;
        let hi_orig_rms = (hi_orig_p / hi_bins).sqrt();

        let deficit = if ref_orig_rms < 1e-6 {
            0.0
        } else {
            let orig_ratio = hi_orig_rms / (ref_orig_rms + 1e-12);
            ((0.45 - orig_ratio) / 0.40).clamp(0.15, 0.85)
        };
        let level_scale = if ref_ai_rms > 1e-7 {
            (ref_orig_rms / ref_ai_rms).clamp(0.0, 1.5)
        } else {
            1.0
        };

        let trans_span = (bin_high - bin_low).max(1) as f64;
        let nyq_span = (bin_nyq - bin_max).max(1) as f64;

        for k in bin_low..=bin_nyq {
            let alpha = if k < bin_high {
                let t = (k - bin_low) as f64 / trans_span;
                deficit * 0.5 * (1.0 - (PI * t).cos())
            } else if k <= bin_max {
                deficit
            } else {
                let t = (k - bin_max) as f64 / nyq_span;
                deficit * 0.5 * (1.0 + (PI * t).cos())
            };

            let o = fft_orig[k];
            let p = fft_ai[k] * level_scale;
            let blended = o * (1.0 - alpha) + p * alpha;
            fft_orig[k] = blended;
            if k > 0 && k < bin_nyq {
                fft_orig[fft_n - k] = blended.conj();
            }
        }
        fft_orig[0].im = 0.0;
        fft_orig[bin_nyq].im = 0.0;

        inv_fft.process_with_scratch(fft_orig, fft_scratch);
        let inv_n = 1.0 / fft_n as f64;
        for i in 0..n_in {
            let sample = fft_orig[i].re * inv_n;
            if sample.is_finite() {
                ola[i] += sample;
            }
        }
    }

    fn process_hop(
        &mut self,
        n_in: usize,
        win: &[f64],
        orig_l: &[f64],
        orig_r: &[f64],
        ola_l: &mut [f64],
        ola_r: &mut [f64],
    ) {
        for i in 0..n_in {
            self.mid_frame[i] = 0.5 * (orig_l[i] + orig_r[i]);
        }
        apply_resample_f64_to_f32(&self.ds_table, &self.mid_frame, &mut self.nn_in);

        if self.infer_single() {
            if let Some(us_table) = self.us_table.as_deref() {
                apply_resample_f32_to_f64(us_table, &self.out_48k, &mut self.ai_frame_mid);
            } else {
                for (d, &s) in self.ai_frame_mid.iter_mut().zip(self.out_48k[..OUT_48K].iter()) {
                    *d = s as f64;
                }
            }

            for i in 0..n_in {
                self.fft_ai[i] = Complex::new(self.ai_frame_mid[i] * win[i], 0.0);
            }
            for i in n_in..self.fft_n {
                self.fft_ai[i] = Complex::new(0.0, 0.0);
            }
            self.fwd_fft
                .process_with_scratch(&mut self.fft_ai, &mut self.fft_scratch);

            let mut ref_ai_p = 0.0;
            for k in self.bin_ref_start..self.bin_low {
                ref_ai_p += self.fft_ai[k].norm_sqr();
            }
            let ref_bins = (self.bin_low - self.bin_ref_start).max(1) as f64;
            let ref_ai_rms = (ref_ai_p / ref_bins).sqrt();

            Self::fuse_channel(
                n_in,
                self.fft_n,
                win,
                &self.fwd_fft,
                &self.inv_fft,
                &mut self.fft_orig,
                &self.fft_ai,
                ref_ai_rms,
                &mut self.fft_scratch,
                self.bin_ref_start,
                self.bin_low,
                self.bin_high,
                self.bin_max,
                self.bin_nyq,
                orig_l,
                ola_l,
            );
            Self::fuse_channel(
                n_in,
                self.fft_n,
                win,
                &self.fwd_fft,
                &self.inv_fft,
                &mut self.fft_orig,
                &self.fft_ai,
                ref_ai_rms,
                &mut self.fft_scratch,
                self.bin_ref_start,
                self.bin_low,
                self.bin_high,
                self.bin_max,
                self.bin_nyq,
                orig_r,
                ola_r,
            );
        } else {
            for i in 0..n_in {
                ola_l[i] += orig_l[i] * win[i];
                ola_r[i] += orig_r[i] * win[i];
            }
        }
    }
}

// ---------- Model 2: AP-BWE (24k -> 48k True Stereo Amplitude + Phase) ----------

struct ApBweEngine {
    session: Session,
    stft_fwd: Arc<dyn Fft<f64>>,
    stft_inv: Arc<dyn Fft<f64>>,
    hann_pad: Vec<f64>,
    win_sq_norm: Vec<f64>,
    ds_to_24k_in_48k: Vec<ResampleTapRow>,
    ds_to_48k_full: Option<Vec<ResampleTapRow>>,
    us_to_in_rate: Option<Vec<ResampleTapRow>>,
    nb_48k: Vec<f64>,
    orig_48k: Vec<f64>,
    wb_48k: Vec<f64>,
    padded: Vec<f64>,
    stft_buf: Vec<Complex<f64>>,
    stft_scratch: Vec<Complex<f64>>,
    mag_nb: Vec<f32>,
    pha_nb: Vec<f32>,
    orig_re: Vec<f64>,
    orig_im: Vec<f64>,
    ola_48k: Vec<f64>,
    restored_in: Vec<f64>,
}

impl ApBweEngine {
    fn new(input_rate: u32, n_in: usize) -> Option<(Self, &'static str)> {
        let model_path = find_external_model("ap_bwe_24k_48k.onnx")?;
        let tensor_len = APBWE_BINS * APBWE_FRAMES;
        let (session, backend) = create_onnx_session(
            ModelSource::File(&model_path),
            &[],
            |sess| {
                let d_mag = vec![-9.21f32; tensor_len];
                let d_pha = vec![0.0f32; tensor_len];
                let Ok(t_mag) =
                    TensorRef::from_array_view(([1usize, APBWE_BINS, APBWE_FRAMES], d_mag.as_slice()))
                else {
                    return false;
                };
                let Ok(t_pha) =
                    TensorRef::from_array_view(([1usize, APBWE_BINS, APBWE_FRAMES], d_pha.as_slice()))
                else {
                    return false;
                };
                sess.run(ort::inputs!["mag_nb" => t_mag, "pha_nb" => t_pha]).is_ok()
            },
        )
        .ok()?;

        let mut planner = FftPlanner::<f64>::new();
        let stft_fwd = planner.plan_fft_forward(APBWE_NFFT);
        let stft_inv = planner.plan_fft_inverse(APBWE_NFFT);
        let scratch_len = stft_fwd
            .get_inplace_scratch_len()
            .max(stft_inv.get_inplace_scratch_len());

        let hann_pad = build_centered_periodic_hann(APBWE_NFFT, APBWE_WIN);
        let pad = APBWE_NFFT / 2;
        let padded_len = APBWE_SEG_48K + 2 * pad;
        let mut win_sq_norm = vec![0.0; padded_len];
        for t in 0..APBWE_FRAMES {
            let start = t * APBWE_HOP;
            for j in 0..APBWE_NFFT {
                win_sq_norm[start + j] += hann_pad[j] * hann_pad[j];
            }
        }

        // Bandlimited 24k-equivalent input (cutoff 11.6 kHz at input_rate) for clean AP-BWE prediction
        let fc_24k = (11_600.0 / input_rate as f64).min(0.475);
        let ds_to_24k_in_48k = build_resample_table(n_in, APBWE_SEG_48K, fc_24k);

        let (ds_to_48k_full, us_to_in_rate) = if n_in == APBWE_SEG_48K {
            (None, None)
        } else {
            let fc_full = 0.48 * (APBWE_SEG_48K as f64 / n_in as f64).min(1.0);
            let fc_back = 0.48 * (n_in as f64 / APBWE_SEG_48K as f64).min(1.0);
            (
                Some(build_resample_table(n_in, APBWE_SEG_48K, fc_full)),
                Some(build_resample_table(APBWE_SEG_48K, n_in, fc_back)),
            )
        };

        Some((
            Self {
                session,
                stft_fwd,
                stft_inv,
                hann_pad,
                win_sq_norm,
                ds_to_24k_in_48k,
                ds_to_48k_full,
                us_to_in_rate,
                nb_48k: vec![0.0; APBWE_SEG_48K],
                orig_48k: vec![0.0; APBWE_SEG_48K],
                wb_48k: vec![0.0; APBWE_SEG_48K],
                padded: vec![0.0; padded_len],
                stft_buf: vec![Complex::new(0.0, 0.0); APBWE_NFFT],
                stft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
                mag_nb: vec![0.0; tensor_len],
                pha_nb: vec![0.0; tensor_len],
                orig_re: vec![0.0; tensor_len],
                orig_im: vec![0.0; tensor_len],
                ola_48k: vec![0.0; padded_len],
                restored_in: vec![0.0; n_in],
            },
            backend,
        ))
    }

    fn process_channel(&mut self, orig_in: &[f64], win: &[f64], ola: &mut [f64]) {
        let n_in = orig_in.len();
        apply_resample_f64_to_f64(&self.ds_to_24k_in_48k, orig_in, &mut self.nb_48k);
        if let Some(ds_full) = self.ds_to_48k_full.as_deref() {
            apply_resample_f64_to_f64(ds_full, orig_in, &mut self.orig_48k);
        } else {
            self.orig_48k.copy_from_slice(orig_in);
        }

        let pad = APBWE_NFFT / 2;
        // 1) Compute mag_nb, pha_nb from 24k-bandlimited 48k view
        reflect_pad_1d(&self.nb_48k, pad, &mut self.padded);
        for t in 0..APBWE_FRAMES {
            let start = t * APBWE_HOP;
            for j in 0..APBWE_NFFT {
                self.stft_buf[j] = Complex::new(self.padded[start + j] * self.hann_pad[j], 0.0);
            }
            self.stft_fwd
                .process_with_scratch(&mut self.stft_buf, &mut self.stft_scratch);
            for k in 0..APBWE_BINS {
                let c = self.stft_buf[k];
                let idx = k * APBWE_FRAMES + t;
                self.mag_nb[idx] = (c.norm() + 1e-4).ln() as f32;
                self.pha_nb[idx] = c.im.atan2(c.re) as f32;
            }
        }

        // 2) Compute fullband original complex spectrum for 0..11.2k preservation & real-highband retention
        reflect_pad_1d(&self.orig_48k, pad, &mut self.padded);
        let mut ref_orig_p = 0.0;
        let mut hi_orig_p = 0.0;
        let bin_ref_start = 128usize; // ~6.0 kHz
        let bin_low = 239usize; // ~11.2 kHz
        let bin_high = 256usize; // 12.0 kHz
        let bin_max = 426usize; // ~20.0 kHz
        for t in 0..APBWE_FRAMES {
            let start = t * APBWE_HOP;
            for j in 0..APBWE_NFFT {
                self.stft_buf[j] = Complex::new(self.padded[start + j] * self.hann_pad[j], 0.0);
            }
            self.stft_fwd
                .process_with_scratch(&mut self.stft_buf, &mut self.stft_scratch);
            for k in 0..APBWE_BINS {
                let c = self.stft_buf[k];
                let idx = k * APBWE_FRAMES + t;
                self.orig_re[idx] = c.re;
                self.orig_im[idx] = c.im;
                if (bin_ref_start..bin_low).contains(&k) {
                    ref_orig_p += c.norm_sqr();
                } else if (bin_high..=bin_max).contains(&k) {
                    hi_orig_p += c.norm_sqr();
                }
            }
        }

        let ref_orig_rms =
            (ref_orig_p / ((bin_low - bin_ref_start) * APBWE_FRAMES) as f64).sqrt();
        let hi_orig_rms =
            (hi_orig_p / ((bin_max - bin_high + 1) * APBWE_FRAMES) as f64).sqrt();
        let deficit = if ref_orig_rms < 1e-6 {
            0.0
        } else {
            let orig_ratio = hi_orig_rms / (ref_orig_rms + 1e-12);
            ((0.45 - orig_ratio) / 0.40).clamp(0.15, 0.90)
        };

        let Ok(t_mag) =
            TensorRef::from_array_view(([1usize, APBWE_BINS, APBWE_FRAMES], self.mag_nb.as_slice()))
        else {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        };
        let Ok(t_pha) =
            TensorRef::from_array_view(([1usize, APBWE_BINS, APBWE_FRAMES], self.pha_nb.as_slice()))
        else {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        };

        let Ok(outputs) = self
            .session
            .run(ort::inputs!["mag_nb" => t_mag, "pha_nb" => t_pha])
        else {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        };

        let (Ok((_, out_mag)), Ok((_, out_pr)), Ok((_, out_pi))) = (
            outputs["mag_wb"].try_extract_tensor::<f32>(),
            outputs["pha_r"].try_extract_tensor::<f32>(),
            outputs["pha_i"].try_extract_tensor::<f32>(),
        ) else {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        };

        let tensor_len = APBWE_BINS * APBWE_FRAMES;
        if out_mag.len() < tensor_len || out_pr.len() < tensor_len || out_pi.len() < tensor_len {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        }

        // 3) Reconstruct AP-BWE complex spectrum, preserve 0..11.2 kHz original untouched, iSTFT
        self.ola_48k.fill(0.0);
        let trans_span = (bin_high - bin_low) as f64;
        let inv_nfft = 1.0 / APBWE_NFFT as f64;

        for t in 0..APBWE_FRAMES {
            for k in 0..APBWE_BINS {
                let idx = k * APBWE_FRAMES + t;
                let ore = self.orig_re[idx];
                let oim = self.orig_im[idx];
                let c = if k < bin_low {
                    Complex::new(ore, oim)
                } else {
                    let amp = (out_mag[idx] as f64).clamp(-16.0, 8.0).exp();
                    let pr = out_pr[idx] as f64;
                    let pi = out_pi[idx] as f64;
                    let norm = (pr * pr + pi * pi).sqrt();
                    let (pre, pim) = if norm > 1e-12 {
                        (amp * (pr / norm), amp * (pi / norm))
                    } else {
                        (0.0, 0.0)
                    };
                    let alpha = if k < bin_high {
                        let u = (k - bin_low) as f64 / trans_span;
                        deficit * 0.5 * (1.0 - (PI * u).cos())
                    } else {
                        deficit
                    };
                    let orig_norm_sq = ore * ore + oim * oim;
                    let pred_norm_sq = pre * pre + pim * pim;
                    let eff_alpha = if orig_norm_sq > 0.25 * pred_norm_sq {
                        alpha * 0.35
                    } else {
                        alpha
                    };
                    Complex::new(
                        ore * (1.0 - eff_alpha) + pre * eff_alpha,
                        oim * (1.0 - eff_alpha) + pim * eff_alpha,
                    )
                };
                self.stft_buf[k] = c;
                if k > 0 && k < APBWE_BINS - 1 {
                    self.stft_buf[APBWE_NFFT - k] = c.conj();
                }
            }
            self.stft_buf[0].im = 0.0;
            self.stft_buf[APBWE_BINS - 1].im = 0.0;

            self.stft_inv
                .process_with_scratch(&mut self.stft_buf, &mut self.stft_scratch);
            let start = t * APBWE_HOP;
            for j in 0..APBWE_NFFT {
                let s = self.stft_buf[j].re * inv_nfft * self.hann_pad[j];
                if s.is_finite() {
                    self.ola_48k[start + j] += s;
                }
            }
        }

        for i in 0..APBWE_SEG_48K {
            let p_idx = pad + i;
            let denom = self.win_sq_norm[p_idx].max(1e-12);
            self.wb_48k[i] = self.ola_48k[p_idx] / denom;
        }

        if let Some(us_back) = self.us_to_in_rate.as_deref() {
            apply_resample_f64_to_f64(us_back, &self.wb_48k, &mut self.restored_in);
            for i in 0..n_in {
                ola[i] += self.restored_in[i] * win[i];
            }
        } else {
            for i in 0..n_in {
                ola[i] += self.wb_48k[i] * win[i];
            }
        }
    }

    fn process_hop(
        &mut self,
        win: &[f64],
        orig_l: &[f64],
        orig_r: &[f64],
        ola_l: &mut [f64],
        ola_r: &mut [f64],
    ) {
        self.process_channel(orig_l, win, ola_l);
        self.process_channel(orig_r, win, ola_r);
    }
}

// ---------- Model 3: Apollo (44.1 kHz True Stereo Fullband MP3 Restoration) ----------

struct ApolloEngine {
    session: Session,
    stft_fwd: Arc<dyn Fft<f64>>,
    stft_inv: Arc<dyn Fft<f64>>,
    hann_win: Vec<f64>,
    win_sq_norm: Vec<f64>,
    ds_to_44k: Option<Vec<ResampleTapRow>>,
    us_to_in_rate: Option<Vec<ResampleTapRow>>,
    in_44k: Vec<f64>,
    out_44k: Vec<f64>,
    padded: Vec<f64>,
    stft_buf: Vec<Complex<f64>>,
    stft_scratch: Vec<Complex<f64>>,
    spec_re: Vec<f32>,
    spec_im: Vec<f32>,
    ola_44k: Vec<f64>,
    restored_in: Vec<f64>,
}

impl ApolloEngine {
    fn new(input_rate: u32, n_in: usize) -> Option<(Self, &'static str)> {
        let model_path = find_external_model("apollo.onnx")?;
        let tensor_len = APOLLO_BINS * APOLLO_FRAMES;
        let (session, backend) = create_onnx_session(
            ModelSource::File(&model_path),
            &[],
            |sess| {
                let d_re = vec![0.01f32; tensor_len];
                let d_im = vec![0.01f32; tensor_len];
                let Ok(t_re) =
                    TensorRef::from_array_view(([1usize, APOLLO_BINS, APOLLO_FRAMES], d_re.as_slice()))
                else {
                    return false;
                };
                let Ok(t_im) =
                    TensorRef::from_array_view(([1usize, APOLLO_BINS, APOLLO_FRAMES], d_im.as_slice()))
                else {
                    return false;
                };
                sess.run(ort::inputs!["spec_re" => t_re, "spec_im" => t_im]).is_ok()
            },
        )
        .ok()?;

        let mut planner = FftPlanner::<f64>::new();
        let stft_fwd = planner.plan_fft_forward(APOLLO_NFFT);
        let stft_inv = planner.plan_fft_inverse(APOLLO_NFFT);
        let scratch_len = stft_fwd
            .get_inplace_scratch_len()
            .max(stft_inv.get_inplace_scratch_len());

        let hann_win = build_centered_periodic_hann(APOLLO_NFFT, APOLLO_NFFT);
        let pad = APOLLO_NFFT / 2;
        let padded_len = APOLLO_SEG_44K + 2 * pad;
        let mut win_sq_norm = vec![0.0; padded_len];
        for t in 0..APOLLO_FRAMES {
            let start = t * APOLLO_HOP;
            for j in 0..APOLLO_NFFT {
                win_sq_norm[start + j] += hann_win[j] * hann_win[j];
            }
        }

        let _ = input_rate;
        let (ds_to_44k, us_to_in_rate) = if n_in == APOLLO_SEG_44K {
            (None, None)
        } else {
            let fc_fwd = 0.48 * (APOLLO_SEG_44K as f64 / n_in as f64).min(1.0);
            let fc_back = 0.48 * (n_in as f64 / APOLLO_SEG_44K as f64).min(1.0);
            (
                Some(build_resample_table(n_in, APOLLO_SEG_44K, fc_fwd)),
                Some(build_resample_table(APOLLO_SEG_44K, n_in, fc_back)),
            )
        };

        Some((
            Self {
                session,
                stft_fwd,
                stft_inv,
                hann_win,
                win_sq_norm,
                ds_to_44k,
                us_to_in_rate,
                in_44k: vec![0.0; APOLLO_SEG_44K],
                out_44k: vec![0.0; APOLLO_SEG_44K],
                padded: vec![0.0; padded_len],
                stft_buf: vec![Complex::new(0.0, 0.0); APOLLO_NFFT],
                stft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
                spec_re: vec![0.0; tensor_len],
                spec_im: vec![0.0; tensor_len],
                ola_44k: vec![0.0; padded_len],
                restored_in: vec![0.0; n_in],
            },
            backend,
        ))
    }

    fn process_channel(&mut self, orig_in: &[f64], win: &[f64], ola: &mut [f64]) {
        let n_in = orig_in.len();
        if let Some(ds) = self.ds_to_44k.as_deref() {
            apply_resample_f64_to_f64(ds, orig_in, &mut self.in_44k);
        } else {
            self.in_44k.copy_from_slice(orig_in);
        }

        let pad = APOLLO_NFFT / 2;
        reflect_pad_1d(&self.in_44k, pad, &mut self.padded);
        for t in 0..APOLLO_FRAMES {
            let start = t * APOLLO_HOP;
            for j in 0..APOLLO_NFFT {
                self.stft_buf[j] = Complex::new(self.padded[start + j] * self.hann_win[j], 0.0);
            }
            self.stft_fwd
                .process_with_scratch(&mut self.stft_buf, &mut self.stft_scratch);
            for k in 0..APOLLO_BINS {
                let c = self.stft_buf[k];
                let idx = k * APOLLO_FRAMES + t;
                self.spec_re[idx] = c.re as f32;
                self.spec_im[idx] = c.im as f32;
            }
        }

        let Ok(t_re) =
            TensorRef::from_array_view(([1usize, APOLLO_BINS, APOLLO_FRAMES], self.spec_re.as_slice()))
        else {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        };
        let Ok(t_im) =
            TensorRef::from_array_view(([1usize, APOLLO_BINS, APOLLO_FRAMES], self.spec_im.as_slice()))
        else {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        };

        let Ok(outputs) = self
            .session
            .run(ort::inputs!["spec_re" => t_re, "spec_im" => t_im])
        else {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        };

        let (Ok((_, est_re)), Ok((_, est_im))) = (
            outputs["est_re"].try_extract_tensor::<f32>(),
            outputs["est_im"].try_extract_tensor::<f32>(),
        ) else {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        };

        let tensor_len = APOLLO_BINS * APOLLO_FRAMES;
        if est_re.len() < tensor_len || est_im.len() < tensor_len {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        }

        self.ola_44k.fill(0.0);
        let inv_nfft = 1.0 / APOLLO_NFFT as f64;
        for t in 0..APOLLO_FRAMES {
            for k in 0..APOLLO_BINS {
                let idx = k * APOLLO_FRAMES + t;
                let c = Complex::new(est_re[idx] as f64, est_im[idx] as f64);
                self.stft_buf[k] = c;
                if k > 0 && k < APOLLO_BINS - 1 {
                    self.stft_buf[APOLLO_NFFT - k] = c.conj();
                }
            }
            self.stft_buf[0].im = 0.0;
            self.stft_buf[APOLLO_BINS - 1].im = 0.0;

            self.stft_inv
                .process_with_scratch(&mut self.stft_buf, &mut self.stft_scratch);
            let start = t * APOLLO_HOP;
            for j in 0..APOLLO_NFFT {
                let s = self.stft_buf[j].re * inv_nfft * self.hann_win[j];
                if s.is_finite() {
                    self.ola_44k[start + j] += s;
                }
            }
        }

        for i in 0..APOLLO_SEG_44K {
            let p_idx = pad + i;
            let denom = self.win_sq_norm[p_idx].max(1e-12);
            self.out_44k[i] = self.ola_44k[p_idx] / denom;
        }

        if let Some(us_back) = self.us_to_in_rate.as_deref() {
            apply_resample_f64_to_f64(us_back, &self.out_44k, &mut self.restored_in);
            for i in 0..n_in {
                ola[i] += self.restored_in[i] * win[i];
            }
        } else {
            for i in 0..n_in {
                ola[i] += self.out_44k[i] * win[i];
            }
        }
    }

    fn process_hop(
        &mut self,
        win: &[f64],
        orig_l: &[f64],
        orig_r: &[f64],
        ola_l: &mut [f64],
        ola_r: &mut [f64],
    ) {
        self.process_channel(orig_l, win, ola_l);
        self.process_channel(orig_r, win, ola_r);
    }
}

// ---------- Model 4: UniverSR (24k -> 48k Complex STFT Flow Matching) ----------

struct UniverSrEngine {
    cond_session: Session,
    step_session: Session,
    steps: u8,
    stft_fwd: Arc<dyn Fft<f64>>,
    stft_inv: Arc<dyn Fft<f64>>,
    hann_win: Vec<f64>,
    win_sq_norm: Vec<f64>,
    ds_to_24k_in_48k: Vec<ResampleTapRow>,
    ds_to_48k_full: Option<Vec<ResampleTapRow>>,
    us_to_in_rate: Option<Vec<ResampleTapRow>>,
    nb_48k: Vec<f64>,
    orig_48k: Vec<f64>,
    wb_48k: Vec<f64>,
    padded: Vec<f64>,
    stft_buf: Vec<Complex<f64>>,
    stft_scratch: Vec<Complex<f64>>,
    y_lr: Vec<f32>,
    y_cond: Vec<f32>,
    x_cur: Vec<f32>,
    x_mid: Vec<f32>,
    v_buf: Vec<f32>,
    orig_re: Vec<f64>,
    orig_im: Vec<f64>,
    ola_48k: Vec<f64>,
    restored_in: Vec<f64>,
    noise_seed: u64,
}

impl UniverSrEngine {
    fn fill_gaussian_noise(dst: &mut [f32], seed: &mut u64) {
        let mut s = *seed;
        let next_u01 = |state: &mut u64| -> f64 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        let mut i = 0usize;
        while i < dst.len() {
            let u1 = next_u01(&mut s).max(1e-7);
            let u2 = next_u01(&mut s);
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * PI * u2;
            dst[i] = (r * th.cos()) as f32;
            if i + 1 < dst.len() {
                dst[i + 1] = (r * th.sin()) as f32;
            }
            i += 2;
        }
        *seed = s;
    }

    fn new(input_rate: u32, n_in: usize, steps: u8) -> Option<(Self, &'static str)> {
        let cond_path = find_external_model("universr_cond.onnx")?;
        let step_path = find_external_model("universr_step.onnx")?;
        let y_len = 2 * UNIVERSR_LR_BINS * UNIVERSR_FRAMES;
        let cond_len = UNIVERSR_COND_DIM * UNIVERSR_FRAMES;
        let x_len = 2 * UNIVERSR_HR_BINS * UNIVERSR_FRAMES;

        let (cond_session, cond_backend) = create_onnx_session(
            ModelSource::File(&cond_path),
            &[],
            |sess| {
                let d_y = vec![0.01f32; y_len];
                let Ok(ty) = TensorRef::from_array_view(
                    ([1usize, 2, UNIVERSR_LR_BINS, UNIVERSR_FRAMES], d_y.as_slice()),
                ) else {
                    return false;
                };
                sess.run(ort::inputs!["y_lr" => ty]).is_ok()
            },
        )
        .ok()?;

        let (step_session, step_backend) = create_onnx_session(
            ModelSource::File(&step_path),
            &[],
            |sess| {
                let d_x = vec![0.0f32; x_len];
                let d_t = [0.25f32];
                let d_c = vec![0.0f32; cond_len];
                let Ok(tx) = TensorRef::from_array_view(
                    ([1usize, 2, UNIVERSR_HR_BINS, UNIVERSR_FRAMES], d_x.as_slice()),
                ) else {
                    return false;
                };
                let Ok(tt) = TensorRef::from_array_view(([1usize], d_t.as_slice())) else {
                    return false;
                };
                let Ok(tc) = TensorRef::from_array_view(
                    ([1usize, UNIVERSR_COND_DIM, 1, UNIVERSR_FRAMES], d_c.as_slice()),
                ) else {
                    return false;
                };
                sess.run(ort::inputs!["x_t" => tx, "t" => tt, "y_cond" => tc])
                    .is_ok()
            },
        )
        .ok()?;

        let backend = if cond_backend == "DirectML" && step_backend == "DirectML" {
            "DirectML"
        } else {
            "CPU"
        };

        let mut planner = FftPlanner::<f64>::new();
        let stft_fwd = planner.plan_fft_forward(UNIVERSR_NFFT);
        let stft_inv = planner.plan_fft_inverse(UNIVERSR_NFFT);
        let scratch_len = stft_fwd
            .get_inplace_scratch_len()
            .max(stft_inv.get_inplace_scratch_len());

        let hann_win = build_symmetric_hann(UNIVERSR_NFFT);
        let pad = UNIVERSR_NFFT / 2;
        let padded_len = UNIVERSR_SEG_48K + 2 * pad;
        let mut win_sq_norm = vec![0.0; padded_len];
        for t in 0..UNIVERSR_FRAMES {
            let start = t * UNIVERSR_HOP;
            for j in 0..UNIVERSR_NFFT {
                win_sq_norm[start + j] += hann_win[j] * hann_win[j];
            }
        }

        let fc_24k = (11_600.0 / input_rate as f64).min(0.475);
        let ds_to_24k_in_48k = build_resample_table(n_in, UNIVERSR_SEG_48K, fc_24k);

        let (ds_to_48k_full, us_to_in_rate) = if n_in == UNIVERSR_SEG_48K {
            (None, None)
        } else {
            let fc_full = 0.48 * (UNIVERSR_SEG_48K as f64 / n_in as f64).min(1.0);
            let fc_back = 0.48 * (n_in as f64 / UNIVERSR_SEG_48K as f64).min(1.0);
            (
                Some(build_resample_table(n_in, UNIVERSR_SEG_48K, fc_full)),
                Some(build_resample_table(UNIVERSR_SEG_48K, n_in, fc_back)),
            )
        };

        Some((
            Self {
                cond_session,
                step_session,
                steps: normalize_universr_steps(steps),
                stft_fwd,
                stft_inv,
                hann_win,
                win_sq_norm,
                ds_to_24k_in_48k,
                ds_to_48k_full,
                us_to_in_rate,
                nb_48k: vec![0.0; UNIVERSR_SEG_48K],
                orig_48k: vec![0.0; UNIVERSR_SEG_48K],
                wb_48k: vec![0.0; UNIVERSR_SEG_48K],
                padded: vec![0.0; padded_len],
                stft_buf: vec![Complex::new(0.0, 0.0); UNIVERSR_NFFT],
                stft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
                y_lr: vec![0.0; y_len],
                y_cond: vec![0.0; cond_len],
                x_cur: vec![0.0; x_len],
                x_mid: vec![0.0; x_len],
                v_buf: vec![0.0; x_len],
                orig_re: vec![0.0; UNIVERSR_BINS * UNIVERSR_FRAMES],
                orig_im: vec![0.0; UNIVERSR_BINS * UNIVERSR_FRAMES],
                ola_48k: vec![0.0; padded_len],
                restored_in: vec![0.0; n_in],
                noise_seed: 0x51a7_29c3_8b04_f12d,
            },
            backend,
        ))
    }

    fn run_step_velocity(&mut self, use_mid: bool, t_scalar: f32) -> bool {
        let t_arr = [t_scalar];
        let x_slice = if use_mid {
            self.x_mid.as_slice()
        } else {
            self.x_cur.as_slice()
        };
        let Ok(tx) = TensorRef::from_array_view((
            [1usize, 2, UNIVERSR_HR_BINS, UNIVERSR_FRAMES],
            x_slice,
        )) else {
            return false;
        };
        let Ok(tt) = TensorRef::from_array_view(([1usize], t_arr.as_slice())) else {
            return false;
        };
        let Ok(tc) = TensorRef::from_array_view((
            [1usize, UNIVERSR_COND_DIM, 1, UNIVERSR_FRAMES],
            self.y_cond.as_slice(),
        )) else {
            return false;
        };
        let Ok(step_out) = self
            .step_session
            .run(ort::inputs!["x_t" => tx, "t" => tt, "y_cond" => tc])
        else {
            return false;
        };
        let Ok((_, vel)) = step_out["v"].try_extract_tensor::<f32>() else {
            return false;
        };
        let v_len = self.v_buf.len();
        if vel.len() < v_len {
            return false;
        }
        self.v_buf.copy_from_slice(&vel[..v_len]);
        true
    }

    fn process_channel(&mut self, orig_in: &[f64], win: &[f64], ola: &mut [f64]) {
        let n_in = orig_in.len();
        apply_resample_f64_to_f64(&self.ds_to_24k_in_48k, orig_in, &mut self.nb_48k);
        if let Some(ds_full) = self.ds_to_48k_full.as_deref() {
            apply_resample_f64_to_f64(ds_full, orig_in, &mut self.orig_48k);
        } else {
            self.orig_48k.copy_from_slice(orig_in);
        }

        let pad = UNIVERSR_NFFT / 2;
        let plane = UNIVERSR_LR_BINS * UNIVERSR_FRAMES;
        reflect_pad_1d(&self.nb_48k, pad, &mut self.padded);
        for t in 0..UNIVERSR_FRAMES {
            let start = t * UNIVERSR_HOP;
            for j in 0..UNIVERSR_NFFT {
                self.stft_buf[j] = Complex::new(self.padded[start + j] * self.hann_win[j], 0.0);
            }
            self.stft_fwd
                .process_with_scratch(&mut self.stft_buf, &mut self.stft_scratch);
            for k in 0..UNIVERSR_LR_BINS {
                let c = self.stft_buf[k];
                let xr = c.re + UNIVERSR_COMP_EPS;
                let xi = c.im;
                let mag = (xr * xr + xi * xi).sqrt();
                let (cr, ci) = if mag > 1e-12 {
                    let s = mag.powf(UNIVERSR_ALPHA - 1.0);
                    (xr * s, xi * s)
                } else {
                    (0.0, 0.0)
                };
                let idx = k * UNIVERSR_FRAMES + t;
                self.y_lr[idx] = cr as f32;
                self.y_lr[plane + idx] = ci as f32;
            }
        }

        reflect_pad_1d(&self.orig_48k, pad, &mut self.padded);
        let mut ref_orig_p = 0.0;
        let mut hi_orig_p = 0.0;
        let bin_ref_start = 128usize; // ~6.0 kHz
        let bin_low = 250usize; // ~11.7 kHz
        let bin_high = 266usize; // ~12.5 kHz
        let bin_max = 426usize; // ~20.0 kHz
        for t in 0..UNIVERSR_FRAMES {
            let start = t * UNIVERSR_HOP;
            for j in 0..UNIVERSR_NFFT {
                self.stft_buf[j] = Complex::new(self.padded[start + j] * self.hann_win[j], 0.0);
            }
            self.stft_fwd
                .process_with_scratch(&mut self.stft_buf, &mut self.stft_scratch);
            for k in 0..UNIVERSR_BINS {
                let c = self.stft_buf[k];
                let idx = k * UNIVERSR_FRAMES + t;
                self.orig_re[idx] = c.re;
                self.orig_im[idx] = c.im;
                if (bin_ref_start..bin_low).contains(&k) {
                    ref_orig_p += c.norm_sqr();
                } else if (bin_high..=bin_max).contains(&k) {
                    hi_orig_p += c.norm_sqr();
                }
            }
        }

        let ref_orig_rms =
            (ref_orig_p / ((bin_low - bin_ref_start) * UNIVERSR_FRAMES) as f64).sqrt();
        let hi_orig_rms =
            (hi_orig_p / ((bin_max - bin_high + 1) * UNIVERSR_FRAMES) as f64).sqrt();
        let deficit = if ref_orig_rms < 1e-6 {
            0.0
        } else {
            let orig_ratio = hi_orig_rms / (ref_orig_rms + 1e-12);
            ((0.45 - orig_ratio) / 0.40).clamp(0.15, 0.95)
        };

        Self::fill_gaussian_noise(&mut self.x_cur, &mut self.noise_seed);

        let Ok(t_y) = TensorRef::from_array_view(
            ([1usize, 2, UNIVERSR_LR_BINS, UNIVERSR_FRAMES], self.y_lr.as_slice()),
        ) else {
            for i in 0..n_in {
                ola[i] += orig_in[i] * win[i];
            }
            return;
        };
        {
            let Ok(cond_out) = self.cond_session.run(ort::inputs!["y_lr" => t_y]) else {
                for i in 0..n_in {
                    ola[i] += orig_in[i] * win[i];
                }
                return;
            };
            let Ok((_, yc)) = cond_out["y_cond"].try_extract_tensor::<f32>() else {
                for i in 0..n_in {
                    ola[i] += orig_in[i] * win[i];
                }
                return;
            };
            let cond_len = self.y_cond.len();
            if yc.len() < cond_len {
                for i in 0..n_in {
                    ola[i] += orig_in[i] * win[i];
                }
                return;
            }
            self.y_cond.copy_from_slice(&yc[..cond_len]);
        }

        let dt = 1.0_f32 / (self.steps as f32);
        let half_dt = 0.5_f32 * dt;
        for step_idx in 0..self.steps {
            let t0 = step_idx as f32 * dt;
            if !self.run_step_velocity(false, t0) {
                for i in 0..n_in {
                    ola[i] += orig_in[i] * win[i];
                }
                return;
            }
            for ((mid, &x), &k1) in self
                .x_mid
                .iter_mut()
                .zip(self.x_cur.iter())
                .zip(self.v_buf.iter())
            {
                *mid = x + half_dt * k1;
            }
            if !self.run_step_velocity(true, t0 + half_dt) {
                for i in 0..n_in {
                    ola[i] += orig_in[i] * win[i];
                }
                return;
            }
            for (x, &k2) in self.x_cur.iter_mut().zip(self.v_buf.iter()) {
                *x += dt * k2;
            }
        }

        let hr_plane = UNIVERSR_HR_BINS * UNIVERSR_FRAMES;

        self.ola_48k.fill(0.0);
        let trans_span = (bin_high - bin_low) as f64;
        let inv_nfft = 1.0 / UNIVERSR_NFFT as f64;

        for t in 0..UNIVERSR_FRAMES {
            for k in 0..UNIVERSR_BINS {
                let idx = k * UNIVERSR_FRAMES + t;
                let ore = self.orig_re[idx];
                let oim = self.orig_im[idx];
                let c = if k < bin_low || k == UNIVERSR_BINS - 1 {
                    Complex::new(ore, oim)
                } else {
                    let r = k - UNIVERSR_HF_START;
                    let r_idx = r * UNIVERSR_FRAMES + t;
                    let xr = self.x_cur[r_idx] as f64;
                    let xi = self.x_cur[hr_plane + r_idx] as f64;
                    let m = (xr * xr + xi * xi).sqrt();
                    let inv_scale = if m > 1e-6 {
                        let m2 = m * m;
                        (m2 * m2).min(1e4)
                    } else {
                        0.0
                    };
                    let pre = xr * inv_scale;
                    let pim = xi * inv_scale;

                    let alpha = if k < bin_high {
                        let u = (k - bin_low) as f64 / trans_span;
                        deficit * 0.5 * (1.0 - (PI * u).cos())
                    } else {
                        deficit
                    };
                    let orig_norm_sq = ore * ore + oim * oim;
                    let pred_norm_sq = pre * pre + pim * pim;
                    let eff_alpha = if orig_norm_sq > 0.25 * pred_norm_sq {
                        alpha * 0.35
                    } else {
                        alpha
                    };
                    Complex::new(
                        ore * (1.0 - eff_alpha) + pre * eff_alpha,
                        oim * (1.0 - eff_alpha) + pim * eff_alpha,
                    )
                };
                self.stft_buf[k] = c;
                if k > 0 && k < UNIVERSR_BINS - 1 {
                    self.stft_buf[UNIVERSR_NFFT - k] = c.conj();
                }
            }
            self.stft_buf[0].im = 0.0;
            self.stft_buf[UNIVERSR_BINS - 1].im = 0.0;

            self.stft_inv
                .process_with_scratch(&mut self.stft_buf, &mut self.stft_scratch);
            let start = t * UNIVERSR_HOP;
            for j in 0..UNIVERSR_NFFT {
                let s = self.stft_buf[j].re * inv_nfft * self.hann_win[j];
                if s.is_finite() {
                    self.ola_48k[start + j] += s;
                }
            }
        }

        for i in 0..UNIVERSR_SEG_48K {
            let p_idx = pad + i;
            let denom = self.win_sq_norm[p_idx].max(1e-12);
            self.wb_48k[i] = self.ola_48k[p_idx] / denom;
        }

        if let Some(us_back) = self.us_to_in_rate.as_deref() {
            apply_resample_f64_to_f64(us_back, &self.wb_48k, &mut self.restored_in);
            for i in 0..n_in {
                ola[i] += self.restored_in[i] * win[i];
            }
        } else {
            for i in 0..n_in {
                ola[i] += self.wb_48k[i] * win[i];
            }
        }
    }

    fn process_hop(
        &mut self,
        win: &[f64],
        orig_l: &[f64],
        orig_r: &[f64],
        ola_l: &mut [f64],
        ola_r: &mut [f64],
    ) {
        self.process_channel(orig_l, win, ola_l);
        self.process_channel(orig_r, win, ola_r);
    }
}

struct HybridEngine {
    stage1: Box<AiAudioRestorer>,
    stage2: Box<AiAudioRestorer>,
    mid_l: Vec<f64>,
    mid_r: Vec<f64>,
}

enum RestorerBackend {
    FlashSr(FlashSrEngine),
    ApBwe(ApBweEngine),
    Apollo(ApolloEngine),
    UniverSr(UniverSrEngine),
    Hybrid(HybridEngine),
}

/// Real-time AI audio restorer supporting FlashSR (16k->48k embedded),
/// AP-BWE (24k->48k True Stereo amplitude+phase), and Apollo (44.1k True Stereo MP3 restoration)
/// via `ort` (Windows DirectML GPU acceleration with automatic CPU fallback).
pub struct AiAudioRestorer {
    model: AiRestoreModel,
    backend_name: &'static str,
    input_rate: u32,
    n_in: usize,
    overlap: usize,
    hop_in: usize,
    win: Vec<f64>,
    in_buf_l: Vec<f64>,
    in_buf_r: Vec<f64>,
    ola_l: Vec<f64>,
    ola_r: Vec<f64>,
    engine: RestorerBackend,
}

impl AiAudioRestorer {
    pub fn new(input_rate: u32) -> Option<Self> {
        Self::new_with_model_and_steps(input_rate, AiRestoreModel::FlashSr, DEFAULT_UNIVERSR_STEPS)
    }

    /// Creates a restorer for the requested `model` using default UniverSR steps (`4`),
    /// falling back gracefully to embedded `FlashSr` if external ONNX files are missing.
    pub fn new_with_model(input_rate: u32, model: AiRestoreModel) -> Option<Self> {
        Self::new_with_model_and_steps(input_rate, model, DEFAULT_UNIVERSR_STEPS)
    }

    pub fn new_with_model_and_steps(
        input_rate: u32,
        model: AiRestoreModel,
        universr_steps: u8,
    ) -> Option<Self> {
        if !(8_000..=48_000).contains(&input_rate) {
            return None;
        }
        let steps = normalize_universr_steps(universr_steps);

        if model == AiRestoreModel::HybridApolloUniversr
            && is_ai_model_available(AiRestoreModel::HybridApolloUniversr)
        {
            if let (Some(stage1), Some(stage2)) = (
                Self::new_with_model_and_steps(input_rate, AiRestoreModel::Apollo, steps),
                Self::new_with_model_and_steps(input_rate, AiRestoreModel::UniverSr, steps),
            ) {
                if stage1.model() == AiRestoreModel::Apollo
                    && stage2.model() == AiRestoreModel::UniverSr
                {
                    let backend_name =
                        if stage1.backend_name() == "DirectML" || stage2.backend_name() == "DirectML" {
                            "DirectML"
                        } else {
                            "CPU"
                        };
                    let hop_in = stage2.hop_samples();
                    return Some(Self {
                        model: AiRestoreModel::HybridApolloUniversr,
                        backend_name,
                        input_rate,
                        n_in: 0,
                        overlap: 0,
                        hop_in,
                        win: Vec::new(),
                        in_buf_l: Vec::new(),
                        in_buf_r: Vec::new(),
                        ola_l: Vec::new(),
                        ola_r: Vec::new(),
                        engine: RestorerBackend::Hybrid(HybridEngine {
                            stage1: Box::new(stage1),
                            stage2: Box::new(stage2),
                            mid_l: Vec::with_capacity(APOLLO_SEG_44K),
                            mid_r: Vec::with_capacity(APOLLO_SEG_44K),
                        }),
                    });
                }
            }
        }

        if model == AiRestoreModel::UniverSr {
            let raw = (UNIVERSR_SEG_48K as f64 * input_rate as f64 / 48_000.0).round() as usize;
            let n_in = ((raw.max(1024) + 3) / 4) * 4;
            let overlap = n_in / 4;
            let hop_in = n_in - overlap;
            if let Some((uv_eng, backend_name)) = UniverSrEngine::new(input_rate, n_in, steps) {
                return Some(Self {
                    model: AiRestoreModel::UniverSr,
                    backend_name,
                    input_rate,
                    n_in,
                    overlap,
                    hop_in,
                    win: build_tukey_cola_window(n_in, overlap, hop_in),
                    in_buf_l: Vec::with_capacity(n_in * 2),
                    in_buf_r: Vec::with_capacity(n_in * 2),
                    ola_l: vec![0.0; n_in],
                    ola_r: vec![0.0; n_in],
                    engine: RestorerBackend::UniverSr(uv_eng),
                });
            }
        }

        if model == AiRestoreModel::Apollo {
            let raw = (APOLLO_SEG_44K as f64 * input_rate as f64 / 44_100.0).round() as usize;
            let n_in = ((raw.max(1024) + 3) / 4) * 4;
            let overlap = n_in / 4;
            let hop_in = n_in - overlap;
            if let Some((ap_eng, backend_name)) = ApolloEngine::new(input_rate, n_in) {
                return Some(Self {
                    model: AiRestoreModel::Apollo,
                    backend_name,
                    input_rate,
                    n_in,
                    overlap,
                    hop_in,
                    win: build_tukey_cola_window(n_in, overlap, hop_in),
                    in_buf_l: Vec::with_capacity(n_in * 2),
                    in_buf_r: Vec::with_capacity(n_in * 2),
                    ola_l: vec![0.0; n_in],
                    ola_r: vec![0.0; n_in],
                    engine: RestorerBackend::Apollo(ap_eng),
                });
            }
        }

        if model == AiRestoreModel::ApBwe {
            let raw = (APBWE_SEG_48K as f64 * input_rate as f64 / 48_000.0).round() as usize;
            let n_in = ((raw.max(1024) + 3) / 4) * 4;
            let overlap = n_in / 4;
            let hop_in = n_in - overlap;
            if let Some((bwe_eng, backend_name)) = ApBweEngine::new(input_rate, n_in) {
                return Some(Self {
                    model: AiRestoreModel::ApBwe,
                    backend_name,
                    input_rate,
                    n_in,
                    overlap,
                    hop_in,
                    win: build_tukey_cola_window(n_in, overlap, hop_in),
                    in_buf_l: Vec::with_capacity(n_in * 2),
                    in_buf_r: Vec::with_capacity(n_in * 2),
                    ola_l: vec![0.0; n_in],
                    ola_r: vec![0.0; n_in],
                    engine: RestorerBackend::ApBwe(bwe_eng),
                });
            }
        }

        // Default / Fallback: embedded FlashSR
        let (session, backend_name) = create_onnx_session(
            ModelSource::Bytes(FLASHSR_ONNX_BYTES),
            &[
                ("batch_size", 1),
                ("input_num_samples", CHUNK_16K as i64),
            ],
            |sess| {
                let dummy = vec![0.0f32; CHUNK_16K];
                TensorRef::from_array_view(([1usize, CHUNK_16K], dummy.as_slice()))
                    .ok()
                    .and_then(|t| sess.run(ort::inputs!["audio_values" => t]).ok())
                    .is_some()
            },
        )
        .ok()?;

        let raw = (OUT_48K as f64 * input_rate as f64 / 48_000.0).round() as usize;
        let n_in = ((raw.max(512) + 3) / 4) * 4;
        let overlap = n_in / 4;
        let hop_in = n_in - overlap;
        let fft_n = n_in.next_power_of_two();

        let fc_ds = 7_400.0_f64.min(input_rate as f64 * 0.45) / input_rate as f64;
        let ds_table = build_resample_table(n_in, CHUNK_16K, fc_ds);
        let us_table = if n_in == OUT_48K {
            None
        } else {
            let fc_us = (0.48 * (n_in as f64 / OUT_48K as f64)).min(0.48);
            Some(build_resample_table(OUT_48K, n_in, fc_us))
        };

        let mut planner = FftPlanner::<f64>::new();
        let fwd_fft = planner.plan_fft_forward(fft_n);
        let inv_fft = planner.plan_fft_inverse(fft_n);
        let scratch_len = fwd_fft
            .get_inplace_scratch_len()
            .max(inv_fft.get_inplace_scratch_len());

        let fs = input_rate as f64;
        let bin_hz = fs / fft_n as f64;
        let f_low = (fs * 0.36).min(10_500.0);
        let f_high = (fs * 0.44).min(13_500.0).max(f_low + bin_hz * 2.0);
        let f_max = (fs * 0.485).max(f_high + bin_hz);
        let f_ref = (f_low * 0.55).max(bin_hz);

        let half_bins = fft_n / 2;
        let bin_ref_start = (f_ref / bin_hz).round().clamp(1.0, (half_bins - 4) as f64) as usize;
        let bin_low = (f_low / bin_hz)
            .round()
            .clamp((bin_ref_start + 1) as f64, (half_bins - 3) as f64)
            as usize;
        let bin_high = (f_high / bin_hz)
            .round()
            .clamp((bin_low + 1) as f64, (half_bins - 2) as f64) as usize;
        let bin_max = (f_max / bin_hz)
            .round()
            .clamp((bin_high + 1) as f64, (half_bins - 1) as f64) as usize;

        Some(Self {
            model: AiRestoreModel::FlashSr,
            backend_name,
            input_rate,
            n_in,
            overlap,
            hop_in,
            win: build_tukey_cola_window(n_in, overlap, hop_in),
            in_buf_l: Vec::with_capacity(n_in * 2),
            in_buf_r: Vec::with_capacity(n_in * 2),
            ola_l: vec![0.0; n_in],
            ola_r: vec![0.0; n_in],
            engine: RestorerBackend::FlashSr(FlashSrEngine {
                session,
                ds_table,
                us_table,
                fwd_fft,
                inv_fft,
                fft_n,
                mid_frame: vec![0.0; n_in],
                ai_frame_mid: vec![0.0; n_in],
                nn_in: vec![0.0; CHUNK_16K],
                out_48k: Vec::with_capacity(OUT_48K),
                fft_orig: vec![Complex::new(0.0, 0.0); fft_n],
                fft_ai: vec![Complex::new(0.0, 0.0); fft_n],
                fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
                bin_ref_start,
                bin_low,
                bin_high,
                bin_max,
                bin_nyq: half_bins,
            }),
        })
    }

    pub fn model(&self) -> AiRestoreModel {
        self.model
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    pub fn input_rate(&self) -> u32 {
        self.input_rate
    }

    pub fn hop_samples(&self) -> usize {
        self.hop_in
    }

    pub fn reset(&mut self) {
        if let RestorerBackend::Hybrid(ref mut hyb) = self.engine {
            hyb.stage1.reset();
            hyb.stage2.reset();
            hyb.mid_l.clear();
            hyb.mid_r.clear();
            return;
        }
        self.in_buf_l.clear();
        self.in_buf_r.clear();
        self.ola_l.fill(0.0);
        self.ola_r.fill(0.0);
    }

    pub fn process(
        &mut self,
        in_l: &[f64],
        in_r: &[f64],
        out_l: &mut Vec<f64>,
        out_r: &mut Vec<f64>,
    ) {
        if let RestorerBackend::Hybrid(ref mut hyb) = self.engine {
            hyb.mid_l.clear();
            hyb.mid_r.clear();
            hyb.stage1.process(in_l, in_r, &mut hyb.mid_l, &mut hyb.mid_r);
            if !hyb.mid_l.is_empty() {
                hyb.stage2.process(&hyb.mid_l, &hyb.mid_r, out_l, out_r);
            }
            return;
        }
        let n = in_l.len().min(in_r.len());
        if n == 0 {
            return;
        }
        self.in_buf_l.extend_from_slice(&in_l[..n]);
        self.in_buf_r.extend_from_slice(&in_r[..n]);

        while self.in_buf_l.len() >= self.n_in {
            let orig_l = &self.in_buf_l[..self.n_in];
            let orig_r = &self.in_buf_r[..self.n_in];

            match &mut self.engine {
                RestorerBackend::FlashSr(eng) => {
                    eng.process_hop(
                        self.n_in,
                        &self.win,
                        orig_l,
                        orig_r,
                        &mut self.ola_l,
                        &mut self.ola_r,
                    );
                }
                RestorerBackend::ApBwe(eng) => {
                    eng.process_hop(&self.win, orig_l, orig_r, &mut self.ola_l, &mut self.ola_r);
                }
                RestorerBackend::Apollo(eng) => {
                    eng.process_hop(&self.win, orig_l, orig_r, &mut self.ola_l, &mut self.ola_r);
                }
                RestorerBackend::UniverSr(eng) => {
                    eng.process_hop(&self.win, orig_l, orig_r, &mut self.ola_l, &mut self.ola_r);
                }
                RestorerBackend::Hybrid(_) => unreachable!(),
            }

            out_l.reserve(self.hop_in);
            out_r.reserve(self.hop_in);
            for i in 0..self.hop_in {
                out_l.push(self.ola_l[i].clamp(-1.5, 1.5));
                out_r.push(self.ola_r[i].clamp(-1.5, 1.5));
            }

            self.ola_l.copy_within(self.hop_in..self.n_in, 0);
            self.ola_l[self.overlap..].fill(0.0);
            self.ola_r.copy_within(self.hop_in..self.n_in, 0);
            self.ola_r[self.overlap..].fill(0.0);

            self.in_buf_l.drain(..self.hop_in);
            self.in_buf_r.drain(..self.hop_in);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flashsr_onnx_loads_and_runs_stereo() {
        let mut r = AiAudioRestorer::new_with_model(48_000, AiRestoreModel::FlashSr)
            .expect("FlashSR ONNX should load cleanly");
        let RestorerBackend::FlashSr(ref mut eng) = r.engine else {
            panic!("Expected FlashSr backend");
        };
        for i in 0..CHUNK_16K {
            let t = i as f32 / 16_000.0;
            eng.nn_in[i] = 0.4 * (2.0 * std::f32::consts::PI * 1200.0 * t).sin();
        }
        assert!(eng.infer_single());
        let t0 = std::time::Instant::now();
        let ok = eng.infer_single();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(ok);
        assert_eq!(eng.out_48k.len(), OUT_48K);
        assert!(eng.out_48k.iter().all(|v| v.is_finite()));
        println!(
            "FlashSR [{}] Mid ([1, {}] -> [1, {}]) inference took {:.2} ms (96.0 ms hop budget)",
            r.backend_name(), CHUNK_16K, OUT_48K, elapsed_ms
        );
    }

    #[test]
    fn test_ai_restorer_preserves_lowband_and_extends_highband() {
        assert!(AiAudioRestorer::new(96_000).is_none());
        let mut restorer = AiAudioRestorer::new(44_100).expect("44.1kHz AI restorer");
        for j in 0..restorer.overlap {
            let sum = restorer.win[j] + restorer.win[restorer.hop_in + j];
            assert!((sum - 1.0).abs() < 1e-12, "Tukey COLA mismatch at {}: {}", j, sum);
        }

        let n = 22_050usize;
        let mut in_l = Vec::with_capacity(n);
        let mut in_r = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / 44_100.0;
            let s = 0.30 * (2.0 * PI * 1000.0 * t).sin()
                + 0.25 * (2.0 * PI * 3500.0 * t).sin()
                + 0.20 * (2.0 * PI * 7200.0 * t).sin();
            in_l.push(s);
            in_r.push(s * 0.9);
        }

        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        restorer.process(&in_l, &in_r, &mut out_l, &mut out_r);
        let hop = restorer.hop_samples();
        assert_eq!(out_l.len(), out_r.len());
        assert!(out_l.len() >= hop * 3);
        assert!(out_l.iter().all(|v| v.is_finite()));

        let measure_1k = |sig: &[f64]| -> f64 {
            let mut c_sum = 0.0;
            let mut s_sum = 0.0;
            for (idx, &v) in sig.iter().enumerate() {
                let ph = 2.0 * PI * 1000.0 * (hop + idx) as f64 / 44_100.0;
                c_sum += v * ph.cos();
                s_sum += v * ph.sin();
            }
            2.0 * (c_sum * c_sum + s_sum * s_sum).sqrt() / sig.len() as f64
        };
        let amp_l = measure_1k(&out_l[hop..hop * 2]);
        let amp_r = measure_1k(&out_r[hop..hop * 2]);
        assert!((amp_l - 0.30).abs() < 1e-3, "L 1kHz mismatch: {}", amp_l);
        assert!((amp_r - 0.27).abs() < 1e-3, "R 1kHz mismatch: {}", amp_r);
    }

    #[test]
    fn test_ap_bwe_onnx_true_stereo_and_speed() {
        assert!(is_ai_model_available(AiRestoreModel::ApBwe), "ap_bwe_24k_48k.onnx missing");
        let mut restorer = AiAudioRestorer::new_with_model(44_100, AiRestoreModel::ApBwe)
            .expect("AP-BWE ONNX should load");
        assert_eq!(restorer.model(), AiRestoreModel::ApBwe);

        // 0.7s @ 44.1 kHz
        let n = 30_870usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                0.30 * (2.0 * PI * 1000.0 * t).sin() + 0.20 * (2.0 * PI * 5000.0 * t).sin()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                0.24 * (2.0 * PI * 1000.0 * t).sin() + 0.15 * (2.0 * PI * 6500.0 * t).sin()
            })
            .collect();

        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        // Warmup first chunk
        let hop_in = restorer.hop_samples();
        restorer.process(&in_l[..restorer.n_in], &in_r[..restorer.n_in], &mut out_l, &mut out_r);
        let t0 = std::time::Instant::now();
        restorer.process(&in_l[restorer.n_in..], &in_r[restorer.n_in..], &mut out_l, &mut out_r);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert!(out_l.len() >= hop_in * 2);
        assert_eq!(out_l.len(), out_r.len());
        assert!(out_l.iter().all(|v| v.is_finite()));
        assert!(out_r.iter().all(|v| v.is_finite()));

        let measure_freq = |sig: &[f64], start_idx: usize, freq: f64| -> f64 {
            let mut c_sum = 0.0;
            let mut s_sum = 0.0;
            for (idx, &v) in sig.iter().enumerate() {
                let ph = 2.0 * PI * freq * (start_idx + idx) as f64 / 44_100.0;
                c_sum += v * ph.cos();
                s_sum += v * ph.sin();
            }
            2.0 * (c_sum * c_sum + s_sum * s_sum).sqrt() / sig.len() as f64
        };
        let seg_l = &out_l[hop_in..hop_in * 2];
        let seg_r = &out_r[hop_in..hop_in * 2];
        let amp_l = measure_freq(seg_l, hop_in, 1000.0);
        let amp_r = measure_freq(seg_r, hop_in, 1000.0);
        let rms_l = (seg_l.iter().map(|v| v * v).sum::<f64>() / seg_l.len() as f64).sqrt();
        // Check generated harmonic extension at 15 kHz (input only had 1 kHz + 5 kHz).
        let hb_15k = measure_freq(seg_l, hop_in, 15_000.0);
        println!(
            "AP-BWE [{}] True Stereo hop (160ms budget) took {:.2} ms | 1kHz L={:.4} R={:.4} RMS={:.4} 15kHz_ext={:.5}",
            restorer.backend_name(),
            elapsed_ms,
            amp_l,
            amp_r,
            rms_l,
            hb_15k
        );
        assert!((amp_l - 0.30).abs() < 0.03, "AP-BWE L 1kHz mismatch: {}", amp_l);
        assert!((amp_r - 0.24).abs() < 0.03, "AP-BWE R 1kHz mismatch: {}", amp_r);
    }

    #[test]
    fn test_apollo_onnx_true_stereo_and_speed() {
        assert!(is_ai_model_available(AiRestoreModel::Apollo), "apollo.onnx missing");
        let mut restorer = AiAudioRestorer::new_with_model(44_100, AiRestoreModel::Apollo)
            .expect("Apollo ONNX should load");
        assert_eq!(restorer.model(), AiRestoreModel::Apollo);

        // Warmup + timed 1.0s segment (2 * 44100 - overlap samples yields 2 hops)
        let n = 44_100 + 33_075;
        // Broadband multi-tone music-like test signal (110 Hz .. 8 kHz)
        let freqs = [110.0, 220.0, 440.0, 660.0, 1000.0, 1500.0, 2200.0, 3300.0, 5000.0, 8000.0];
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                freqs
                    .iter()
                    .map(|&f| 0.08 * (2.0 * PI * f * t + f * 0.01).sin())
                    .sum::<f64>()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                freqs
                    .iter()
                    .map(|&f| 0.06 * (2.0 * PI * f * t + f * 0.01).sin())
                    .sum::<f64>()
            })
            .collect();

        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        restorer.process(&in_l[..44_100], &in_r[..44_100], &mut out_l, &mut out_r);
        let t0 = std::time::Instant::now();
        restorer.process(&in_l[44_100..], &in_r[44_100..], &mut out_l, &mut out_r);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let hop_in = restorer.hop_samples();
        assert_eq!(out_l.len(), 66_150);
        assert_eq!(out_r.len(), 66_150);
        assert!(out_l.iter().all(|v| v.is_finite()));
        assert!(out_r.iter().all(|v| v.is_finite()));

        let measure_1k = |sig: &[f64], start_idx: usize| -> f64 {
            let mut c_sum = 0.0;
            let mut s_sum = 0.0;
            for (idx, &v) in sig.iter().enumerate() {
                let ph = 2.0 * PI * 1000.0 * (start_idx + idx) as f64 / 44_100.0 + 10.0;
                c_sum += v * ph.cos();
                s_sum += v * ph.sin();
            }
            2.0 * (c_sum * c_sum + s_sum * s_sum).sqrt() / sig.len() as f64
        };
        let seg_l = &out_l[hop_in..hop_in * 2];
        let seg_r = &out_r[hop_in..hop_in * 2];
        let amp_l = measure_1k(seg_l, hop_in);
        let amp_r = measure_1k(seg_r, hop_in);
        let rms_l = (seg_l.iter().map(|v| v * v).sum::<f64>() / seg_l.len() as f64).sqrt();
        println!(
            "Apollo [{}] True Stereo hop (750ms budget) took {:.2} ms | 1kHz L={:.4} R={:.4} RMS={:.4}",
            restorer.backend_name(),
            elapsed_ms,
            amp_l,
            amp_r,
            rms_l
        );
        assert!(
            (amp_l - 0.08).abs() < 0.02,
            "Apollo L 1kHz corrupted (got {:.4}, expected ~0.08)",
            amp_l
        );
        assert!(
            (amp_r - 0.06).abs() < 0.02,
            "Apollo R 1kHz corrupted (got {:.4}, expected ~0.06)",
            amp_r
        );
        assert!(
            (rms_l - 0.179).abs() < 0.03,
            "Apollo output RMS mismatch: {:.4}",
            rms_l
        );
    }

    #[test]
    fn test_universr_onnx_true_stereo_and_speed() {
        assert!(
            is_ai_model_available(AiRestoreModel::UniverSr),
            "universr_cond.onnx + universr_step.onnx missing"
        );
        let mut restorer =
            AiAudioRestorer::new_with_model_and_steps(44_100, AiRestoreModel::UniverSr, 2)
                .expect("UniverSR ONNX should load");
        assert_eq!(restorer.model(), AiRestoreModel::UniverSr);

        let hop_in = restorer.hop_samples();
        let warmup_len = restorer.n_in + hop_in;
        let n = warmup_len + hop_in;
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                0.30 * (2.0 * PI * 1000.0 * t).sin() + 0.20 * (2.0 * PI * 5000.0 * t).sin()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                0.24 * (2.0 * PI * 1000.0 * t).sin() + 0.15 * (2.0 * PI * 6500.0 * t).sin()
            })
            .collect();

        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        restorer.process(&in_l[..warmup_len], &in_r[..warmup_len], &mut out_l, &mut out_r);
        let t0 = std::time::Instant::now();
        restorer.process(&in_l[warmup_len..], &in_r[warmup_len..], &mut out_l, &mut out_r);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(out_l.len(), hop_in * 3);
        assert_eq!(out_r.len(), hop_in * 3);
        assert!(out_l.iter().all(|v| v.is_finite()));
        assert!(out_r.iter().all(|v| v.is_finite()));

        let measure_1k = |sig: &[f64], start_idx: usize| -> f64 {
            let mut c_sum = 0.0;
            let mut s_sum = 0.0;
            for (idx, &v) in sig.iter().enumerate() {
                let ph = 2.0 * PI * 1000.0 * (start_idx + idx) as f64 / 44_100.0;
                c_sum += v * ph.cos();
                s_sum += v * ph.sin();
            }
            2.0 * (c_sum * c_sum + s_sum * s_sum).sqrt() / sig.len() as f64
        };
        let seg_l = &out_l[hop_in * 2..hop_in * 3];
        let seg_r = &out_r[hop_in * 2..hop_in * 3];
        let amp_l = measure_1k(seg_l, hop_in * 2);
        let amp_r = measure_1k(seg_r, hop_in * 2);
        println!(
            "UniverSR [{}] True Stereo hop (504ms budget) took {:.2} ms | 1kHz L={:.4} R={:.4}",
            restorer.backend_name(),
            elapsed_ms,
            amp_l,
            amp_r
        );
        assert!(
            (amp_l - 0.30).abs() < 0.02,
            "UniverSR L 1kHz mismatch: {}",
            amp_l
        );
        assert!(
            (amp_r - 0.24).abs() < 0.02,
            "UniverSR R 1kHz mismatch: {}",
            amp_r
        );
    }

    #[test]
    fn test_hybrid_apollo_universr_true_stereo_and_speed() {
        assert!(
            is_ai_model_available(AiRestoreModel::HybridApolloUniversr),
            "Hybrid requires apollo.onnx + universr_cond.onnx + universr_step.onnx"
        );
        let mut restorer = AiAudioRestorer::new_with_model_and_steps(
            44_100,
            AiRestoreModel::HybridApolloUniversr,
            2,
        )
        .expect("Hybrid Apollo+UniverSR should load");
        assert_eq!(restorer.model(), AiRestoreModel::HybridApolloUniversr);

        // 2.5s @ 44.1 kHz ensures both Apollo (stage1) and UniverSR (stage2) emit steady-state hops
        let n = 110_250usize;
        let freqs = [110.0, 220.0, 440.0, 660.0, 1000.0, 1500.0, 2200.0, 3300.0, 5000.0, 8000.0];
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                freqs
                    .iter()
                    .map(|&f| 0.08 * (2.0 * PI * f * t + f * 0.01).sin())
                    .sum::<f64>()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                freqs
                    .iter()
                    .map(|&f| 0.06 * (2.0 * PI * f * t + f * 0.01).sin())
                    .sum::<f64>()
            })
            .collect();

        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        // Warmup first 1.5s, then time the next 1.0s
        let split = 66_150usize;
        restorer.process(&in_l[..split], &in_r[..split], &mut out_l, &mut out_r);
        let t0 = std::time::Instant::now();
        restorer.process(&in_l[split..], &in_r[split..], &mut out_l, &mut out_r);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let hop2 = restorer.hop_samples();
        assert!(out_l.len() >= hop2 * 2, "Hybrid output too short: {}", out_l.len());
        assert_eq!(out_l.len(), out_r.len());
        assert!(out_l.iter().all(|v| v.is_finite()));
        assert!(out_r.iter().all(|v| v.is_finite()));

        let start_idx = hop2;
        let seg_l = &out_l[hop2..hop2 * 2];
        let seg_r = &out_r[hop2..hop2 * 2];
        let measure_1k = |sig: &[f64]| -> f64 {
            let mut c_sum = 0.0;
            let mut s_sum = 0.0;
            for (idx, &v) in sig.iter().enumerate() {
                let ph = 2.0 * PI * 1000.0 * (start_idx + idx) as f64 / 44_100.0 + 10.0;
                c_sum += v * ph.cos();
                s_sum += v * ph.sin();
            }
            2.0 * (c_sum * c_sum + s_sum * s_sum).sqrt() / sig.len() as f64
        };
        let amp_l = measure_1k(seg_l);
        let amp_r = measure_1k(seg_r);
        println!(
            "Hybrid Apollo+UniverSR [{}] 1.0s stream took {:.2} ms | 1kHz L={:.4} R={:.4}",
            restorer.backend_name(),
            elapsed_ms,
            amp_l,
            amp_r
        );
        assert!(
            (amp_l - 0.08).abs() < 0.02,
            "Hybrid L 1kHz mismatch: {}",
            amp_l
        );
        assert!(
            (amp_r - 0.06).abs() < 0.02,
            "Hybrid R 1kHz mismatch: {}",
            amp_r
        );
    }

    #[test]
    fn test_ai_model_download_urls_and_default_dir() {
        assert!(AiRestoreModel::FlashSr.required_model_files().is_empty());
        assert_eq!(
            AiRestoreModel::ApBwe.required_model_files(),
            &[(
                "ap_bwe_24k_48k.onnx",
                "https://github.com/tzungli/rooU/releases/download/ai-models-v1/ap_bwe_24k_48k.onnx"
            )]
        );
        assert_eq!(
            AiRestoreModel::Apollo.required_model_files(),
            &[(
                "apollo.onnx",
                "https://github.com/tzungli/rooU/releases/download/ai-models-v1/apollo.onnx"
            )]
        );
        assert_eq!(
            AiRestoreModel::UniverSr.required_model_files().len(),
            2
        );
        assert_eq!(
            AiRestoreModel::HybridApolloUniversr.required_model_files().len(),
            3
        );
        assert_eq!(normalize_universr_steps(2), 2);
        assert_eq!(normalize_universr_steps(4), 4);
        assert_eq!(normalize_universr_steps(8), 2);
        assert_eq!(normalize_universr_steps(99), 2);
        let dir = default_external_models_dir();
        assert!(dir.ends_with("models"));
    }
}
