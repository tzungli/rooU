use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};
use std::thread;

use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

const FLASHSR_ONNX_BYTES: &[u8] = include_bytes!("../assets/flashsr.onnx");

/// FlashSR operates on 16 kHz narrowband input chunks and produces 3x (48 kHz) waveforms.
/// 2048 @ 16 kHz = 128 ms window; with 25% overlap (512) and 75% advance (1536), each hop is 96 ms.
const CHUNK_16K: usize = 2048;
const OUT_48K: usize = 6144;
const SINC_HALF_TAPS: usize = 16;
const KAISER_BETA: f64 = 10.0;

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

fn create_flashsr_session() -> Result<(Session, &'static str), String> {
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
            b = b
                .with_dimension_override("batch_size", 1)
                .map_err(|e| e.to_string())?;
            b = b
                .with_dimension_override("input_num_samples", CHUNK_16K as i64)
                .map_err(|e| e.to_string())?;
            b.commit_from_memory(FLASHSR_ONNX_BYTES)
                .map_err(|e| e.to_string())
        };
        if let Ok(mut sess) = try_dml() {
            // Probe DirectML with a dummy run so unsupported ops/drivers fall back cleanly to CPU.
            let dummy = vec![0.0f32; CHUNK_16K];
            if let Ok(t) = TensorRef::from_array_view(([1usize, CHUNK_16K], dummy.as_slice())) {
                if sess.run(ort::inputs!["audio_values" => t]).is_ok() {
                    return Ok((sess, "DirectML"));
                }
            }
        }
    }

    let cpu_threads = thread::available_parallelism()
        .map(|p| (p.get() / 2).clamp(2, 4))
        .unwrap_or(2);
    let sess = Session::builder(env)
        .map_err(|e| format!("ort builder error: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ort opt level error: {e}"))?
        .with_intra_threads(cpu_threads)
        .map_err(|e| format!("ort threads error: {e}"))?
        .with_dimension_override("batch_size", 1)
        .map_err(|e| format!("ort dim batch error: {e}"))?
        .with_dimension_override("input_num_samples", CHUNK_16K as i64)
        .map_err(|e| format!("ort dim len error: {e}"))?
        .commit_from_memory(FLASHSR_ONNX_BYTES)
        .map_err(|e| format!("FlashSR ONNX load error: {e}"))?;
    Ok((sess, "CPU"))
}

/// Precomputed sparse anti-aliased Kaiser-windowed sinc tap row.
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

fn build_downsample_table(n_in: usize, input_rate: u32) -> Vec<ResampleTapRow> {
    let fs = input_rate as f64;
    let cutoff = 7_400.0_f64.min(fs * 0.45);
    let fc = cutoff / fs;
    let ratio = n_in as f64 / CHUNK_16K as f64;
    let half = ((SINC_HALF_TAPS as f64) * (ratio / 3.0).max(1.0)).ceil() as isize;
    let inv_i0 = 1.0 / crate::fir::bessel_i0(KAISER_BETA);

    let mut table = Vec::with_capacity(CHUNK_16K);
    for j in 0..CHUNK_16K {
        let center = (j as f64 + 0.5) * ratio - 0.5;
        table.push(build_kaiser_sinc_row(center, n_in, half, fc, inv_i0));
    }
    table
}

fn build_upsample_table(n_in: usize) -> Option<Vec<ResampleTapRow>> {
    if n_in == OUT_48K {
        return None;
    }
    let scale = OUT_48K as f64 / n_in as f64;
    let fc = (0.48 * (n_in as f64 / OUT_48K as f64)).min(0.48);
    let half = SINC_HALF_TAPS as isize;
    let inv_i0 = 1.0 / crate::fir::bessel_i0(KAISER_BETA);

    let mut table = Vec::with_capacity(n_in);
    for i in 0..n_in {
        let center = (i as f64 + 0.5) * scale - 0.5;
        table.push(build_kaiser_sinc_row(center, OUT_48K, half, fc, inv_i0));
    }
    Some(table)
}

fn resample_48k_to_input_frame(
    us_table: Option<&[ResampleTapRow]>,
    src_48k: &[f32],
    n_in: usize,
    dst: &mut [f64],
) {
    let Some(table) = us_table else {
        for (d, &s) in dst[..n_in].iter_mut().zip(src_48k[..OUT_48K].iter()) {
            *d = s as f64;
        }
        return;
    };
    for (row, d) in table.iter().zip(dst[..n_in].iter_mut()) {
        let slice = &src_48k[row.start_idx..row.start_idx + row.weights.len()];
        let mut acc = 0.0;
        for (&s, &w) in slice.iter().zip(row.weights.iter()) {
            acc += (s as f64) * w;
        }
        *d = acc;
    }
}

fn infer_flashsr_single(session: &mut Session, nn_in: &[f32], out_48k: &mut Vec<f32>) -> bool {
    out_48k.clear();
    let Ok(input_tensor) = TensorRef::from_array_view(([1usize, CHUNK_16K], nn_in)) else {
        return false;
    };
    let Ok(outputs) = session.run(ort::inputs!["audio_values" => input_tensor]) else {
        return false;
    };
    let Ok((_shape, slice)) = outputs["reconstruction"].try_extract_tensor::<f32>() else {
        return false;
    };
    if slice.len() < OUT_48K {
        return false;
    }
    out_48k.extend_from_slice(&slice[..OUT_48K]);
    true
}

/// Real-time lightweight AI audio restorer powered by FlashSR (16kHz -> 48kHz) via `ort`
/// (Windows DirectML GPU acceleration with automatic CPU fallback).
///
/// Uses a 25%-overlap Tukey COLA window (`hop = 96 ms`), single-session Mid-channel AI synthesis
/// to halve neural compute, and split-band STFT/iSTFT fusion:
/// - `0..f_low` (below ~10.5 kHz) stays 100% original bit-transparent stereo L/R waveform.
/// - `f_low..nyquist` adaptively blends FlashSR's predicted complex spectrum scaled independently
///   to each channel's mid-high reference level when compressed rolloff/cutoff is detected.
pub struct AiAudioRestorer {
    session: Session,
    backend_name: &'static str,
    input_rate: u32,
    n_in: usize,
    overlap: usize,
    hop_in: usize,
    fft_n: usize,
    win: Vec<f64>,
    ds_table: Vec<ResampleTapRow>,
    us_table: Option<Vec<ResampleTapRow>>,
    fwd_fft: Arc<dyn Fft<f64>>,
    inv_fft: Arc<dyn Fft<f64>>,
    in_buf_l: Vec<f64>,
    in_buf_r: Vec<f64>,
    ola_l: Vec<f64>,
    ola_r: Vec<f64>,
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

impl AiAudioRestorer {
    /// Returns `None` if `input_rate` is already Hi-Res (`> 48_000 Hz`), out of range (`< 8_000 Hz`),
    /// or if the bundled FlashSR ONNX model fails to initialize.
    pub fn new(input_rate: u32) -> Option<Self> {
        if !(8_000..=48_000).contains(&input_rate) {
            return None;
        }
        let (session, backend_name) = create_flashsr_session().ok()?;

        // Choose `n_in` divisible by 4, proportional to `OUT_48K` (6144 @ 48 kHz),
        // so overlap = n_in / 4 (25%) and hop_in = 3 * n_in / 4 (75%) satisfy exact Tukey COLA.
        let raw = (OUT_48K as f64 * input_rate as f64 / 48_000.0).round() as usize;
        let n_in = ((raw.max(512) + 3) / 4) * 4;
        let overlap = n_in / 4;
        let hop_in = n_in - overlap;
        let fft_n = n_in.next_power_of_two();

        let win: Vec<f64> = (0..n_in)
            .map(|i| {
                if i < overlap {
                    0.5 * (1.0 - (PI * i as f64 / overlap as f64).cos())
                } else if i < hop_in {
                    1.0
                } else {
                    0.5 * (1.0 + (PI * (i - hop_in) as f64 / overlap as f64).cos())
                }
            })
            .collect();

        let ds_table = build_downsample_table(n_in, input_rate);
        let us_table = build_upsample_table(n_in);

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
            session,
            backend_name,
            input_rate,
            n_in,
            overlap,
            hop_in,
            fft_n,
            win,
            ds_table,
            us_table,
            fwd_fft,
            inv_fft,
            in_buf_l: Vec::with_capacity(n_in * 2),
            in_buf_r: Vec::with_capacity(n_in * 2),
            ola_l: vec![0.0; n_in],
            ola_r: vec![0.0; n_in],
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
        })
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
        self.in_buf_l.clear();
        self.in_buf_r.clear();
        self.ola_l.fill(0.0);
        self.ola_r.fill(0.0);
    }

    fn downsample_frame_to_16k(ds_table: &[ResampleTapRow], src: &[f64], dst: &mut [f32]) {
        for (row, out) in ds_table.iter().zip(dst[..CHUNK_16K].iter_mut()) {
            let slice = &src[row.start_idx..row.start_idx + row.weights.len()];
            let mut acc = 0.0;
            for (&s, &w) in slice.iter().zip(row.weights.iter()) {
                acc += s * w;
            }
            *out = acc.clamp(-1.0, 1.0) as f32;
        }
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
            let a = fft_ai[k] * level_scale;
            let fused = Complex::new(
                o.re * (1.0 - alpha) + a.re * alpha,
                o.im * (1.0 - alpha) + a.im * alpha,
            );
            fft_orig[k] = fused;
            if k > 0 && k < bin_nyq {
                fft_orig[fft_n - k] = fused.conj();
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

    pub fn process(
        &mut self,
        in_l: &[f64],
        in_r: &[f64],
        out_l: &mut Vec<f64>,
        out_r: &mut Vec<f64>,
    ) {
        let n = in_l.len().min(in_r.len());
        if n == 0 {
            return;
        }
        self.in_buf_l.extend_from_slice(&in_l[..n]);
        self.in_buf_r.extend_from_slice(&in_r[..n]);

        while self.in_buf_l.len() >= self.n_in {
            let orig_l = &self.in_buf_l[..self.n_in];
            let orig_r = &self.in_buf_r[..self.n_in];

            for i in 0..self.n_in {
                self.mid_frame[i] = 0.5 * (orig_l[i] + orig_r[i]);
            }
            Self::downsample_frame_to_16k(&self.ds_table, &self.mid_frame, &mut self.nn_in);

            let ok_infer = infer_flashsr_single(&mut self.session, &self.nn_in, &mut self.out_48k);

            if ok_infer {
                resample_48k_to_input_frame(
                    self.us_table.as_deref(),
                    &self.out_48k,
                    self.n_in,
                    &mut self.ai_frame_mid,
                );

                for i in 0..self.n_in {
                    self.fft_ai[i] = Complex::new(self.ai_frame_mid[i] * self.win[i], 0.0);
                }
                for i in self.n_in..self.fft_n {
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
                    self.n_in,
                    self.fft_n,
                    &self.win,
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
                    &mut self.ola_l,
                );
                Self::fuse_channel(
                    self.n_in,
                    self.fft_n,
                    &self.win,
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
                    &mut self.ola_r,
                );
            } else {
                for i in 0..self.n_in {
                    self.ola_l[i] += orig_l[i] * self.win[i];
                    self.ola_r[i] += orig_r[i] * self.win[i];
                }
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
        let (mut session, backend) =
            create_flashsr_session().expect("FlashSR ONNX should load cleanly");
        let mut input_mid = vec![0.0f32; CHUNK_16K];
        for i in 0..CHUNK_16K {
            let t = i as f32 / 16_000.0;
            input_mid[i] = 0.4 * (2.0 * std::f32::consts::PI * 1200.0 * t).sin();
        }
        let mut out_48k = Vec::with_capacity(OUT_48K);

        // Warmup run
        assert!(infer_flashsr_single(&mut session, &input_mid, &mut out_48k));

        let t0 = std::time::Instant::now();
        let ok = infer_flashsr_single(&mut session, &input_mid, &mut out_48k);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert!(ok);
        assert_eq!(out_48k.len(), OUT_48K);
        assert!(out_48k.iter().all(|v| v.is_finite()));
        assert!(out_48k.iter().any(|&v| v.abs() > 1e-4));
        println!(
            "FlashSR [{}] Mid ([1, {}] -> [1, {}]) inference took {:.2} ms (96.0 ms hop budget)",
            backend, CHUNK_16K, OUT_48K, elapsed_ms
        );
        #[cfg(not(debug_assertions))]
        assert!(
            elapsed_ms < 50.0,
            "Mid inference too slow for real-time 96ms hop on [{}]: {:.2} ms",
            backend,
            elapsed_ms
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

        // Feed 0.5s of rich harmonic signal band-limited below 10 kHz (L=1.0x, R=0.9x)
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
        assert!(out_l.len() >= hop * 3, "Expected >= 3 hops, got {}", out_l.len());
        assert!(out_l.iter().all(|v| v.is_finite()));

        // Verify 1 kHz fundamental amplitude in hop 1 [hop..hop*2] preserves stereo L=0.30, R=0.27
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
        assert!((amp_l - 0.30).abs() < 0.03, "L 1kHz expected ~0.30, got {}", amp_l);
        assert!((amp_r - 0.27).abs() < 0.03, "R 1kHz expected ~0.27, got {}", amp_r);

        // Verify extended high-band energy (>14 kHz) exists in output
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(4096);
        let mut spec: Vec<Complex<f64>> = out_l[hop..hop + 4096]
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / 4096.0).cos());
                Complex::new(v * w, 0.0)
            })
            .collect();
        fft.process(&mut spec);
        let bin_14k = (14_000.0 * 4096.0 / 44_100.0) as usize;
        let bin_20k = (20_000.0 * 4096.0 / 44_100.0) as usize;
        let hi_energy: f64 = spec[bin_14k..=bin_20k].iter().map(|c| c.norm_sqr()).sum();
        println!(
            "AI Restorer [{}] L_1k={:.4}, R_1k={:.4}, >14kHz restored energy={:.4e}",
            restorer.backend_name(),
            amp_l,
            amp_r,
            hi_energy
        );
        assert!(hi_energy > 1e-6, "Expected restored energy above 14 kHz");
    }
}
