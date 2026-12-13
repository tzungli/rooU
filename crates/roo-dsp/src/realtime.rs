use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Condvar, LazyLock, Mutex, RwLock};
use std::thread::{self, JoinHandle};

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};

use crate::convolution::{load_ir_wav, ConvolutionEngine};
use crate::dither::{DitherType, PcmChannelDither};
use crate::dsd::{get_dsd_rate_for_family, DsdModulator};
use crate::peq::{PeqBand, PeqChain, PeqState};
use crate::replaygain::AdaptiveHeadroomLimiter;
use crate::fir::{
    bessel_i0, build_fir_phases, build_gauss_filter, polyphase_dot_product, FirFilter, PolyphaseBank,
};
use crate::registry::REGISTRY;
use crate::sinc_m::{
    get_or_build_sinc_kernel, SincLongPreset, SincMKernel, POLY_EXT3_TAPS_PER_PHASE,
    SINC_L_TAPS_PER_PHASE, SINC_M_TAPS_PER_PHASE,
};

const DSD_LEAD_PAD: usize = 8;
const DSD_TAIL_PAD: usize = 10;

fn default_dsd_order() -> u8 {
    5
}

fn default_true() -> bool {
    true
}

/// Shared configuration for real-time streaming DSP (AirPlay receiver, WASAPI capture, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RealtimeDspConfig {
    pub enabled: bool,
    pub target_rate: u32,
    pub filter_name: String,
    pub headroom_db: f64,
    #[serde(default)]
    pub dsd_mode: String,
    #[serde(default = "default_dsd_order")]
    pub dsd_order: u8,
    #[serde(default)]
    pub dsd_48k: bool,
    #[serde(default)]
    pub dither_type: DitherType,
    #[serde(default)]
    pub ai_restore_enabled: bool,
    #[serde(default)]
    pub ai_restore_model: crate::ai_restore::AiRestoreModel,
    #[serde(default = "default_universr_steps")]
    pub universr_steps: u8,
    #[serde(default)]
    pub ai_use_cuda: bool,
    #[serde(default = "default_true")]
    pub adaptive_headroom: bool,
    #[serde(default)]
    pub peq_bands: Vec<PeqBand>,
    #[serde(default)]
    pub peq_pre_gain_db: f64,
    #[serde(default)]
    pub convolution_ir_path: Option<String>,
}

fn default_universr_steps() -> u8 {
    crate::ai_restore::DEFAULT_UNIVERSR_STEPS
}

impl Default for RealtimeDspConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            target_rate: 44_100,
            filter_name: "gauss".to_string(),
            headroom_db: -3.0,
            dsd_mode: String::new(),
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::Gauss,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            peq_bands: Vec::new(),
            peq_pre_gain_db: 0.0,
            convolution_ir_path: None,
        }
    }
}

const SINC_HALF: usize = 128;
const SINC_TAPS: usize = SINC_HALF * 2;
const SINC_PHASES: usize = 2048;
const SINC_BETA: f64 = 16.0;

static SINC_RESAMPLER_CACHE: LazyLock<RwLock<HashMap<u32, Arc<Vec<f64>>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

fn get_or_build_sinc_table(fc: f64) -> Arc<Vec<f64>> {
    let key = (fc * 1_000_000.0).round() as u32;
    if let Some(cached) = SINC_RESAMPLER_CACHE
        .read()
        .ok()
        .and_then(|r| r.get(&key).cloned())
    {
        return cached;
    }

    let inv_i0 = 1.0 / bessel_i0(SINC_BETA);
    let half_f = SINC_HALF as f64;
    let center_base = (SINC_HALF - 1) as f64;
    let two_fc = 2.0 * fc;
    let mut table = Vec::with_capacity((SINC_PHASES + 1) * SINC_TAPS);

    for p in 0..=SINC_PHASES {
        let mu = p as f64 / SINC_PHASES as f64;
        let row_start = table.len();
        let mut sum = 0.0;
        for k in 0..SINC_TAPS {
            let dx = (k as f64 - center_base) - mu;
            let x = dx / half_f;
            let w = if x.abs() >= 1.0 {
                0.0
            } else {
                let sinc = if dx.abs() < 1e-12 {
                    two_fc
                } else {
                    (PI * two_fc * dx).sin() / (PI * dx)
                };
                let win = bessel_i0(SINC_BETA * (1.0 - x * x).max(0.0).sqrt()) * inv_i0;
                sinc * win
            };
            table.push(w);
            sum += w;
        }
        if sum.abs() > 1e-12 {
            let inv_sum = 1.0 / sum;
            for w in &mut table[row_start..row_start + SINC_TAPS] {
                *w *= inv_sum;
            }
        }
    }

    let arc = Arc::new(table);
    if let Ok(mut w) = SINC_RESAMPLER_CACHE.write() {
        if w.len() >= 32 {
            w.clear();
        }
        w.insert(key, Arc::clone(&arc));
    }
    arc
}

/// Stateful 256-tap × 2048-phase Kaiser-windowed Sinc resampler (β = 16.0, >155 dB alias rejection)
/// for continuous stereo `f64` chunks and adaptive ASRC clock-drift compensation.
pub struct StreamingSincResampler {
    in_rate: u32,
    out_rate: u32,
    base_step: f64,
    step: f64,
    pos: f64,
    allow_fractional_at_unity: bool,
    table: Arc<Vec<f64>>,
    hist_l: Vec<f64>,
    hist_r: Vec<f64>,
}

pub type StreamingHermiteResampler = StreamingSincResampler;

impl StreamingSincResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let ir = in_rate.max(8000);
        let or = out_rate.max(8000);
        let base_step = ir as f64 / or as f64;
        let nyq_limit = 0.5_f64.min(0.5 / base_step);
        let fc = if base_step <= 1.005 {
            0.485_f64.min(nyq_limit * 0.97)
        } else {
            (nyq_limit - 0.033).max(nyq_limit * 0.85)
        };
        Self {
            in_rate: ir,
            out_rate: or,
            base_step,
            step: base_step,
            pos: (SINC_HALF - 1) as f64,
            allow_fractional_at_unity: false,
            table: get_or_build_sinc_table(fc),
            hist_l: vec![0.0; SINC_TAPS - 1],
            hist_r: vec![0.0; SINC_TAPS - 1],
        }
    }

    pub fn new_drift_compensator(sample_rate: u32) -> Self {
        let mut r = Self::new(sample_rate, sample_rate);
        r.allow_fractional_at_unity = true;
        r
    }

    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    /// Fine-tune step ratio (`trim > 1.0` consumes input faster / emits fewer output samples;
    /// `trim < 1.0` consumes input slower / emits more output samples) without resetting filter history.
    pub fn set_step_trim(&mut self, trim: f64) {
        self.step = self.base_step * trim.clamp(0.997, 1.003);
        if (trim - 1.0).abs() >= 1e-9 {
            self.allow_fractional_at_unity = true;
        }
    }

    pub fn step(&self) -> f64 {
        self.step
    }

    pub fn reset(&mut self) {
        self.pos = (SINC_HALF - 1) as f64;
        self.step = self.base_step;
        self.hist_l.resize(SINC_TAPS - 1, 0.0);
        self.hist_l.fill(0.0);
        self.hist_r.resize(SINC_TAPS - 1, 0.0);
        self.hist_r.fill(0.0);
    }

    pub fn process(&mut self, in_l: &[f64], in_r: &[f64], out_l: &mut Vec<f64>, out_r: &mut Vec<f64>) {
        let n = in_l.len().min(in_r.len());
        if n == 0 {
            return;
        }
        if self.in_rate == self.out_rate && !self.allow_fractional_at_unity {
            out_l.extend_from_slice(&in_l[..n]);
            out_r.extend_from_slice(&in_r[..n]);
            return;
        }

        self.hist_l.extend_from_slice(&in_l[..n]);
        self.hist_r.extend_from_slice(&in_r[..n]);

        let est_out = ((n as f64) / self.step).ceil() as usize + 4;
        out_l.reserve(est_out);
        out_r.reserve(est_out);

        let len = self.hist_l.len();
        let table = &*self.table;
        let phases_f = SINC_PHASES as f64;
        while (self.pos.floor() as usize) + 1 + SINC_HALF <= len {
            let idx = self.pos.floor() as usize;
            let mu = self.pos - idx as f64;
            let start = idx + 1 - SINC_HALF;
            let end = start + SINC_TAPS;

            let p_f = mu * phases_f;
            let p0 = (p_f.floor() as usize).min(SINC_PHASES - 1);
            let frac = p_f - p0 as f64;

            let off0 = p0 * SINC_TAPS;
            let off1 = off0 + SINC_TAPS;
            let row0 = &table[off0..off0 + SINC_TAPS];
            let row1 = &table[off1..off1 + SINC_TAPS];

            let win_l = &self.hist_l[start..end];
            let sl0 = polyphase_dot_product(win_l, row0);
            let sl1 = polyphase_dot_product(win_l, row1);
            out_l.push(sl0 + frac * (sl1 - sl0));

            let win_r = &self.hist_r[start..end];
            let sr0 = polyphase_dot_product(win_r, row0);
            let sr1 = polyphase_dot_product(win_r, row1);
            out_r.push(sr0 + frac * (sr1 - sr0));

            self.pos += self.step;
        }

        let consumed = (self.pos.floor() as usize).saturating_sub(SINC_HALF - 1);
        if consumed > 0 && consumed < len {
            self.hist_l.drain(..consumed);
            self.hist_r.drain(..consumed);
            self.pos -= consumed as f64;
        }
    }
}

#[derive(Clone)]
enum WorkerBank {
    FromFilter(Arc<FirFilter>),
    Standalone(Arc<PolyphaseBank>),
}

impl WorkerBank {
    #[inline]
    fn as_bank(&self) -> Option<&PolyphaseBank> {
        match self {
            Self::FromFilter(f) => f.poly_phases.as_ref(),
            Self::Standalone(b) => Some(b.as_ref()),
        }
    }
}

struct StereoJob {
    bank: WorkerBank,
    factor: usize,
    pad: usize,
    n: usize,
    total_gain: f64,
    pad_buf: Vec<f64>,
    out_buf: Vec<f64>,
}

struct StereoWorkerState {
    pending: Option<StereoJob>,
    done: Option<(Vec<f64>, Vec<f64>)>,
    shutdown: bool,
}

struct StereoConvolveWorker {
    state: Arc<(Mutex<StereoWorkerState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

enum PhaseSpectraSource {
    Owned(Vec<Vec<Complex<f64>>>),
    Sinc(Arc<SincMKernel>),
}

impl PhaseSpectraSource {
    #[inline]
    fn phase(&self, phi: usize) -> &[Complex<f64>] {
        match self {
            Self::Owned(v) => &v[phi],
            Self::Sinc(k) => &k.phase_spectra[phi],
        }
    }
}

/// Complex-packed stereo Polyphase FFT Overlap-Save resampler.
///
/// Packs Left into the real component and Right into the imaginary component so one forward FFT
/// transforms both channels simultaneously (`O(N log N)` vs time-domain `O(N * taps)`), while
/// preserving bit-accurate mathematical equivalence (`< 1e-12`) to `convolve_channel`, and also
/// powers real-time `poly-ext3`, `sinc-M` (~1M taps), and `sinc-L` (~2.1M taps) via shared
/// cached kernels (`SINC_M_KERNEL_CACHE`).
struct PolyphaseFftBank {
    factor: usize,
    max_taps: usize,
    overlap: usize,
    fft_n: usize,
    block_len: usize,
    min_hop: usize,
    spectra: PhaseSpectraSource,
    fwd_fft: Arc<dyn Fft<f64>>,
    inv_fft: Arc<dyn Fft<f64>>,
    fft_in: Vec<Complex<f64>>,
    fft_work: Vec<Complex<f64>>,
    fft_scratch: Vec<Complex<f64>>,
    pending_l: Vec<f64>,
    pending_r: Vec<f64>,
    scratch_run_l: Vec<f64>,
    scratch_run_r: Vec<f64>,
    parallel_works: Vec<Vec<Complex<f64>>>,
    parallel_scratches: Vec<Vec<Complex<f64>>>,
}

impl PolyphaseFftBank {
    fn new(bank: &PolyphaseBank, factor: usize, max_taps: usize) -> Option<Self> {
        if factor <= 1 || max_taps < 2 || bank.entries.len() < factor {
            return None;
        }
        let overlap = max_taps - 1;
        let fft_n = (max_taps * 4).next_power_of_two().clamp(1024, 8192);
        if fft_n <= overlap {
            return None;
        }
        let block_len = fft_n - overlap;

        let mut planner = FftPlanner::<f64>::new();
        let fwd_fft = planner.plan_fft_forward(fft_n);
        let inv_fft = planner.plan_fft_inverse(fft_n);
        let scratch_len = fwd_fft
            .get_inplace_scratch_len()
            .max(inv_fft.get_inplace_scratch_len());
        let mut fft_scratch = vec![Complex::new(0.0, 0.0); scratch_len];

        let inv_n = 1.0 / fft_n as f64;
        let mut phase_spectra = Vec::with_capacity(factor);
        for phi in 0..factor {
            let entry = &bank.entries[phi];
            let t = entry.t.min(max_taps);
            let mut spec = vec![Complex::new(0.0, 0.0); fft_n];
            for k in 0..t {
                // Reverse g so linear convolution aligns with pad_in[max_taps + i - m] * h[m]
                spec[k].re = entry.g[t - 1 - k] * inv_n;
            }
            fwd_fft.process_with_scratch(&mut spec, &mut fft_scratch);
            phase_spectra.push(spec);
        }

        Some(Self {
            factor,
            max_taps,
            overlap,
            fft_n,
            block_len,
            min_hop: 1,
            spectra: PhaseSpectraSource::Owned(phase_spectra),
            fwd_fft,
            inv_fft,
            fft_in: vec![Complex::new(0.0, 0.0); fft_n],
            fft_work: vec![Complex::new(0.0, 0.0); fft_n],
            fft_scratch,
            pending_l: Vec::new(),
            pending_r: Vec::new(),
            scratch_run_l: Vec::new(),
            scratch_run_r: Vec::new(),
            parallel_works: Vec::new(),
            parallel_scratches: Vec::new(),
        })
    }

    fn from_sinc_preset(preset: SincLongPreset, factor: usize) -> Option<Self> {
        if !(2..=32).contains(&factor) {
            return None;
        }
        let max_taps = preset.taps_per_phase();
        let overlap = max_taps - 1;
        let fft_n = preset.fft_size();
        if fft_n <= overlap {
            return None;
        }
        let block_len = fft_n - overlap;
        let min_hop = match preset {
            SincLongPreset::PolyExt3 => 1,
            SincLongPreset::SincM => 4096,
            SincLongPreset::SincL => 8192,
        };
        let kernel = get_or_build_sinc_kernel(factor, preset);
        let fwd_fft = Arc::clone(&kernel.fft_fwd);
        let inv_fft = Arc::clone(&kernel.fft_inv);
        let scratch_len = fwd_fft
            .get_inplace_scratch_len()
            .max(inv_fft.get_inplace_scratch_len());

        let num_workers = if fft_n >= 16_384 && factor >= 2 {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(2)
                .clamp(1, factor)
        } else {
            0
        };
        let parallel_works = (0..num_workers)
            .map(|_| vec![Complex::new(0.0, 0.0); fft_n])
            .collect();
        let parallel_scratches = (0..num_workers)
            .map(|_| vec![Complex::new(0.0, 0.0); scratch_len])
            .collect();

        Some(Self {
            factor,
            max_taps,
            overlap,
            fft_n,
            block_len,
            min_hop,
            spectra: PhaseSpectraSource::Sinc(kernel),
            fwd_fft,
            inv_fft,
            fft_in: vec![Complex::new(0.0, 0.0); fft_n],
            fft_work: vec![Complex::new(0.0, 0.0); fft_n],
            fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            pending_l: Vec::with_capacity(min_hop * 2),
            pending_r: Vec::with_capacity(min_hop * 2),
            scratch_run_l: Vec::with_capacity(min_hop * 2),
            scratch_run_r: Vec::with_capacity(min_hop * 2),
            parallel_works,
            parallel_scratches,
        })
    }

    fn reset(&mut self) {
        self.pending_l.clear();
        self.pending_r.clear();
    }

    fn process_stereo(
        &mut self,
        hist_l: &mut [f64],
        hist_r: &mut [f64],
        in_l: &[f64],
        in_r: &[f64],
        total_gain: f64,
        out_l: &mut Vec<f64>,
        out_r: &mut Vec<f64>,
    ) {
        let raw_total = in_l.len().min(in_r.len());
        if raw_total == 0 {
            return;
        }

        let (src_l, src_r): (&[f64], &[f64]) = if self.min_hop > 1 {
            self.pending_l.extend_from_slice(&in_l[..raw_total]);
            self.pending_r.extend_from_slice(&in_r[..raw_total]);
            if self.pending_l.len() < self.min_hop {
                return;
            }
            self.scratch_run_l.clear();
            self.scratch_run_r.clear();
            std::mem::swap(&mut self.scratch_run_l, &mut self.pending_l);
            std::mem::swap(&mut self.scratch_run_r, &mut self.pending_r);
            (&self.scratch_run_l, &self.scratch_run_r)
        } else {
            (&in_l[..raw_total], &in_r[..raw_total])
        };

        let total = src_l.len().min(src_r.len());
        out_l.reserve(total * self.factor);
        out_r.reserve(total * self.factor);

        let mut offset = 0usize;
        while offset < total {
            let chunk_len = (total - offset).min(self.block_len);
            let chunk_l = &src_l[offset..offset + chunk_len];
            let chunk_r = &src_r[offset..offset + chunk_len];

            // Prefix = last `overlap = max_taps - 1` samples from history (`hist[1..max_taps]`)
            let ov = self.overlap;
            for k in 0..ov {
                self.fft_in[k] = Complex::new(hist_l[k + 1], hist_r[k + 1]);
            }
            for i in 0..chunk_len {
                self.fft_in[ov + i] = Complex::new(chunk_l[i], chunk_r[i]);
            }
            self.fft_in[ov + chunk_len..self.fft_n].fill(Complex::new(0.0, 0.0));

            self.fwd_fft
                .process_with_scratch(&mut self.fft_in, &mut self.fft_scratch);

            let base_out = out_l.len();
            let new_out = chunk_len * self.factor;
            out_l.resize(base_out + new_out, 0.0);
            out_r.resize(base_out + new_out, 0.0);

            let num_workers = self.parallel_works.len();
            if num_workers > 1 && self.factor >= 2 {
                let factor = self.factor;
                let fft_n = self.fft_n;
                let chunk_size = (factor + num_workers - 1) / num_workers;
                let fft_in_ref: &[Complex<f64>] = &self.fft_in;
                let spectra_ref = &self.spectra;
                let inv_fft_ref = &self.inv_fft;
                let dst_l_addr = out_l[base_out..base_out + new_out].as_mut_ptr() as usize;
                let dst_r_addr = out_r[base_out..base_out + new_out].as_mut_ptr() as usize;

                thread::scope(|s| {
                    for (w_idx, (work, scratch)) in self
                        .parallel_works
                        .iter_mut()
                        .zip(self.parallel_scratches.iter_mut())
                        .enumerate()
                    {
                        let phi_start = w_idx * chunk_size;
                        if phi_start >= factor {
                            break;
                        }
                        let phi_end = (phi_start + chunk_size).min(factor);
                        s.spawn(move || {
                            let dl = dst_l_addr as *mut f64;
                            let dr = dst_r_addr as *mut f64;
                            for phi in phi_start..phi_end {
                                let h_spec = spectra_ref.phase(phi);
                                for k in 0..fft_n {
                                    work[k] = fft_in_ref[k] * h_spec[k];
                                }
                                inv_fft_ref.process_with_scratch(work, scratch);
                                unsafe {
                                    for i in 0..chunk_len {
                                        let c = work[ov + i];
                                        let out_idx = i * factor + phi;
                                        *dl.add(out_idx) = c.re * total_gain;
                                        *dr.add(out_idx) = c.im * total_gain;
                                    }
                                }
                            }
                        });
                    }
                });
            } else {
                for phi in 0..self.factor {
                    let h_spec = self.spectra.phase(phi);
                    for k in 0..self.fft_n {
                        self.fft_work[k] = self.fft_in[k] * h_spec[k];
                    }
                    self.inv_fft
                        .process_with_scratch(&mut self.fft_work, &mut self.fft_scratch);

                    let dst_l = &mut out_l[base_out..base_out + new_out];
                    let dst_r = &mut out_r[base_out..base_out + new_out];
                    for i in 0..chunk_len {
                        let c = self.fft_work[ov + i];
                        let out_idx = i * self.factor + phi;
                        dst_l[out_idx] = c.re * total_gain;
                        dst_r[out_idx] = c.im * total_gain;
                    }
                }
            }

            if chunk_len >= self.max_taps {
                hist_l.copy_from_slice(&chunk_l[chunk_len - self.max_taps..]);
                hist_r.copy_from_slice(&chunk_r[chunk_len - self.max_taps..]);
            } else {
                let keep = self.max_taps - chunk_len;
                hist_l.copy_within(chunk_len..self.max_taps, 0);
                hist_l[keep..].copy_from_slice(chunk_l);
                hist_r.copy_within(chunk_len..self.max_taps, 0);
                hist_r[keep..].copy_from_slice(chunk_r);
            }

            offset += chunk_len;
        }
    }
}

impl StereoConvolveWorker {
    fn spawn() -> Self {
        let state = Arc::new((
            Mutex::new(StereoWorkerState {
                pending: None,
                done: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_state = Arc::clone(&state);
        let handle = thread::Builder::new()
            .name("roo-dsp-ch-l".to_string())
            .spawn(move || {
                crate::set_macos_dsp_thread_qos();
                let (lock, cvar) = &*worker_state;
                loop {
                    let job = {
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.pending.is_none() && !guard.shutdown {
                            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        if guard.shutdown {
                            break;
                        }
                        guard.pending.take()
                    };
                    if let Some(mut job) = job {
                        job.out_buf.clear();
                        if let Some(bank) = job.bank.as_bank() {
                            convolve_channel(
                                bank,
                                job.factor,
                                job.pad,
                                job.n,
                                job.total_gain,
                                &job.pad_buf,
                                &mut job.out_buf,
                            );
                        }
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        guard.done = Some((job.pad_buf, job.out_buf));
                        cvar.notify_all();
                    }
                }
            })
            .ok();

        Self { state, handle }
    }

    fn dispatch(&self, job: StereoJob) -> Result<(), StereoJob> {
        if self.handle.is_none() {
            return Err(job);
        }
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.shutdown {
            return Err(job);
        }
        guard.done = None;
        guard.pending = Some(job);
        cvar.notify_all();
        Ok(())
    }

    fn wait_done(&self) -> (Vec<f64>, Vec<f64>) {
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(res) = guard.done.take() {
                return res;
            }
            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for StereoConvolveWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.state;
        {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Resolve user/UI filter names into canonical FIR filter IDs safe for real-time polyphase DSP.
pub fn resolve_realtime_filter_id(filter_name: &str) -> &str {
    let trimmed = filter_name.trim();
    if trimmed.starts_with("uf-") {
        return trimmed;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "precise-linear" | "linear" | "pure-flat" => "precise-linear",
        "precise-min" | "minimum" => "precise-min",
        "smooth-linear" | "intermediate" => "smooth-linear",
        "smooth-min" | "gauss-min" => "smooth-min",
        "gauss-short" | "poly-sinc-gauss-short" => "gauss-short",
        "gauss-long" | "poly-sinc-gauss-long" => "gauss-long",
        "gauss-mp" | "poly-sinc-gauss-mp" => "gauss-mp",
        "gauss-xla" | "poly-sinc-gauss-xla" => "gauss-xla",
        "poly-ext2" | "hqp-ps-ext2" => "poly-ext2",
        "poly-ext3" | "poly-sinc-ext3" | "hqp-ps-ext3" => "poly-ext3",
        "sinc-m" | "hqp-sinc-m" => "sinc-m",
        "sinc-l" | "hqp-sinc-l" => "sinc-l",
        "gauss" | "" => "gauss",
        s if s.contains("sinc-l") => "sinc-l",
        s if s.contains("sinc-m") => "sinc-m",
        s if s.contains("ext3") => "poly-ext3",
        s if s.contains("ext2") => "poly-ext2",
        s if s.contains("gauss-xla") => "gauss-xla",
        s if s.contains("gauss-short") => "gauss-short",
        s if s.contains("gauss-mp") => "gauss-mp",
        s if s.contains("gauss-long") => "gauss-long",
        s if s.contains("smooth") && s.contains("linear") => "smooth-linear",
        s if s.contains("smooth") => "smooth-min",
        s if s.contains("precise") && s.contains("min") => "precise-min",
        s if s.contains("precise") || s.contains("linear") => "precise-linear",
        _ => "gauss",
    }
}

static GAUSS_REALTIME_CACHE: std::sync::LazyLock<
    std::sync::RwLock<std::collections::HashMap<(u64, u64), Arc<FirFilter>>>,
> = std::sync::LazyLock::new(|| std::sync::RwLock::new(std::collections::HashMap::new()));

fn get_or_build_realtime_bank(fs_out: f64, fs_in: f64, filter_name: &str) -> Option<(WorkerBank, usize)> {
    let resolved = resolve_realtime_filter_id(filter_name);
    let filter_arc = if resolved == "gauss" {
        let key = (fs_out.round() as u64, fs_in.round() as u64);
        let cached = GAUSS_REALTIME_CACHE
            .read()
            .ok()
            .and_then(|r| r.get(&key).cloned());
        if let Some(f) = cached {
            f
        } else {
            let built = Arc::new(build_gauss_filter(fs_out, fs_in, true));
            if let Ok(mut w) = GAUSS_REALTIME_CACHE.write() {
                if w.len() >= 16 {
                    w.clear();
                }
                w.insert(key, Arc::clone(&built));
            }
            built
        }
    } else {
        REGISTRY
            .build_filter_arc(fs_out, fs_in, resolved)
            .unwrap_or_else(|| Arc::new(build_gauss_filter(fs_out, fs_in, true)))
    };

    let worker_bank = if filter_arc.poly_phases.is_some() {
        WorkerBank::FromFilter(filter_arc)
    } else {
        let built_bank = build_fir_phases(&filter_arc)?;
        WorkerBank::Standalone(Arc::new(built_bank))
    };

    let max_taps = worker_bank
        .as_bank()
        .map(|b| b.entries.iter().map(|e| e.t).max().unwrap_or(0))
        .unwrap_or(0);
    Some((worker_bank, max_taps))
}

/// Unified real-time polyphase FIR upsampler + optional Sigma-Delta DSD modulator.
///
/// Reuses `Arc`-cached FIR polyphase banks directly, runs heavy FIR L/R convolution in parallel,
/// supports dynamic clock-drift trim (ASRC), and maintains internal scratch buffers so continuous
/// packet processing avoids per-packet heap allocations.
pub struct RealtimeDspPipeline {
    factor: usize,
    input_rate: u32,
    output_rate: u32,
    dsd_rate: u32,
    headroom_gain: f64,
    dc_block_enabled: bool,
    dc_r: f64,
    dc_norm: f64,
    dc_x_l: f64,
    dc_y_l: f64,
    dc_x_r: f64,
    dc_y_r: f64,
    scratch_dc_l: Vec<f64>,
    scratch_dc_r: Vec<f64>,
    dither_type: DitherType,
    pcm_dither_l: PcmChannelDither,
    pcm_dither_r: PcmChannelDither,
    adaptive_limiter: Option<AdaptiveHeadroomLimiter>,
    peq: Option<(PeqChain, PeqState)>,
    convolver: Option<ConvolutionEngine>,
    scratch_peq_l: Vec<f64>,
    scratch_peq_r: Vec<f64>,
    scratch_conv_l: Vec<f64>,
    scratch_conv_r: Vec<f64>,
    pre_resampler: Option<StreamingSincResampler>,
    post_resampler: Option<StreamingSincResampler>,
    drift_resampler: Option<StreamingSincResampler>,
    drift_ppm: f64,
    ai_restorer: Option<crate::ai_restore::AiAudioRestorer>,
    scratch_ai_l: Vec<f64>,
    scratch_ai_r: Vec<f64>,
    bank: Option<WorkerBank>,
    fft_bank: Option<PolyphaseFftBank>,
    hist_l: Vec<f64>,
    hist_r: Vec<f64>,
    max_taps: usize,
    dsd_mod: Option<DsdModulator>,
    dsd_stage2_ratio: usize,
    dsd_samples_per_block: usize,
    s1_buf_l: Vec<f64>,
    s1_buf_r: Vec<f64>,
    scratch_pre_l: Vec<f64>,
    scratch_pre_r: Vec<f64>,
    scratch_pad_l: Vec<f64>,
    scratch_pad_r: Vec<f64>,
    scratch_s1_l: Vec<f64>,
    scratch_s1_r: Vec<f64>,
    scratch_worker_out_l: Vec<f64>,
    stereo_worker: Option<StereoConvolveWorker>,
}

impl RealtimeDspPipeline {
    /// Compute Stage-1 DSD upsample plan:
    /// `(stage1_out_rate, factor, need_pre_resample, need_post_resample, is_48k_dsd)`.
    ///
    /// - 44.1k family -> direct integer upsample to 352.8 kHz (standard 44.1k DSD).
    /// - 48k family (48k/96k/192k/384k) with `dsd_48k = true` -> pure integer upsample to 384 kHz
    ///   and native 48k-family DSD (`3.072 / 6.144 / 12.288 / 24.576 MHz`), zero fractional resampling.
    /// - 48k family with `dsd_48k = false` -> pure integer main-filter upsample to 384 kHz,
    ///   followed by 128-tap Kaiser-Sinc conversion 384 kHz -> 352.8 kHz for standard 44.1k DSD DACs.
    fn compute_dsd_stage1_plan(base_in: u32, dsd_48k: bool) -> (u32, usize, bool, bool, bool) {
        let direct_factor = if 352_800 % base_in == 0 {
            352_800 / base_in
        } else {
            0
        };
        if matches!(direct_factor, 1 | 2 | 4 | 8) {
            return (352_800, direct_factor as usize, false, false, false);
        }
        let factor_384 = if 384_000 % base_in == 0 {
            384_000 / base_in
        } else {
            0
        };
        if matches!(factor_384, 1 | 2 | 4 | 8) {
            if dsd_48k {
                return (384_000, factor_384 as usize, false, false, true);
            }
            return (384_000, factor_384 as usize, false, true, false);
        }
        (352_800, 8, true, false, false)
    }

    /// Compute `(output_rate, dsd_rate, stage1_factor, need_pre_resample)` for a given input rate.
    pub fn compute_rates(input_rate: u32, cfg: &RealtimeDspConfig) -> (u32, u32, usize, bool) {
        let base_in = input_rate.max(8000);
        if cfg.enabled && !cfg.dsd_mode.trim().is_empty() {
            let (_stage1_out, factor, need_pre, need_post, is_48k_dsd) =
                Self::compute_dsd_stage1_plan(base_in, cfg.dsd_48k);
            let dsd_rate = get_dsd_rate_for_family(cfg.dsd_mode.trim(), is_48k_dsd);
            let output_rate = if is_48k_dsd { 384_000 } else { 352_800 };
            return (output_rate, dsd_rate, factor, need_pre || need_post);
        }

        if !cfg.enabled || cfg.target_rate <= base_in {
            return (base_in, 0, 1, false);
        }

        let target = cfg.target_rate.min(768_000);
        let raw_factor = ((target as f64) / (base_in as f64)).round() as u32;
        let candidates = [16u32, 8, 4, 2, 1];
        let mut chosen = 1u32;
        for f in candidates {
            if raw_factor >= f && base_in.saturating_mul(f) <= 768_000 {
                chosen = f;
                break;
            }
        }
        (base_in.saturating_mul(chosen), 0, chosen as usize, false)
    }

    pub fn new(input_rate: u32, cfg: &RealtimeDspConfig) -> Self {
        let base_in = input_rate.max(8000);
        let (output_rate, dsd_rate, factor, _) = Self::compute_rates(base_in, cfg);
        let (stage1_out_rate, need_pre_resample, need_post_resample) = if dsd_rate > 0 {
            let (s1_out, _f, pre, post, _is48k) =
                Self::compute_dsd_stage1_plan(base_in, cfg.dsd_48k);
            (s1_out, pre, post)
        } else {
            (output_rate, false, false)
        };
        let headroom_gain = if cfg.enabled {
            10.0f64.powf(cfg.headroom_db.clamp(-12.0, 0.0) / 20.0)
        } else {
            1.0
        };

        let pre_resampler = if need_pre_resample {
            Some(StreamingSincResampler::new(base_in, 44_100))
        } else {
            None
        };
        let post_resampler = if need_post_resample {
            Some(StreamingSincResampler::new(stage1_out_rate, 352_800))
        } else {
            None
        };
        let stage1_in_rate = if need_pre_resample { 44_100 } else { base_in };

        let dither_type = if cfg.enabled {
            cfg.dither_type
        } else {
            DitherType::None
        };
        let dc_block_enabled = cfg.enabled;

        let (dsd_mod, dsd_stage2_ratio, dsd_samples_per_block, s1_buf_l, s1_buf_r) = if dsd_rate > 0 {
            let mut m = DsdModulator::new(cfg.dsd_order, &cfg.filter_name, dither_type, None);
            m.set_dsd_rate(dsd_rate);
            let s2_ratio = (dsd_rate / output_rate).max(1) as usize;
            let spb = (32_768 / s2_ratio).max(1);
            (
                Some(m),
                s2_ratio,
                spb,
                vec![0.0f64; DSD_LEAD_PAD],
                vec![0.0f64; DSD_LEAD_PAD],
            )
        } else {
            (None, 0, 0, Vec::new(), Vec::new())
        };

        let ai_restorer = if cfg.enabled && cfg.ai_restore_enabled {
            crate::ai_restore::AiAudioRestorer::new_with_options(
                base_in,
                cfg.ai_restore_model,
                cfg.universr_steps,
                cfg.ai_use_cuda,
            )
        } else {
            None
        };
        let pcm_dither_l = PcmChannelDither::with_sample_rate(0x5a17_1932_74a8_b3c1, 0x3f98_2c41_d7e0_95a2, output_rate as f64);
        let pcm_dither_r = PcmChannelDither::with_sample_rate(0x8e24_61ab_903f_47d3, 0xc4b1_0875_29e6_114a, output_rate as f64);
        let adaptive_limiter = if cfg.enabled && cfg.adaptive_headroom {
            let target_db = if dsd_rate > 0 { -3.75 } else { -0.5 };
            Some(AdaptiveHeadroomLimiter::with_target_db(output_rate as f64, target_db))
        } else {
            None
        };
        let peq = if cfg.enabled && !cfg.peq_bands.is_empty() {
            let chain = PeqChain::new(base_in as f64, cfg.peq_pre_gain_db, &cfg.peq_bands);
            let st = chain.create_state();
            Some((chain, st))
        } else {
            None
        };
        let convolver = if cfg.enabled {
            cfg.convolution_ir_path
                .as_deref()
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .and_then(|p| match load_ir_wav(p, base_in) {
                    Ok((ir_l, ir_r)) => ConvolutionEngine::new(base_in as f64, &ir_l, &ir_r),
                    Err(e) => {
                        eprintln!("[roo-dsp] Skipping convolution IR '{}': {}", p, e);
                        None
                    }
                })
        } else {
            None
        };

        let dc_r = (-2.0 * PI * 1.5 / (base_in.max(1) as f64)).exp();
        let dc_norm = 0.5 * (1.0 + dc_r);

        if factor <= 1 {
            let s1_cap = if dsd_rate == 0 || need_post_resample { 4096 } else { 0 };
            return Self {
                factor: 1,
                input_rate: base_in,
                output_rate,
                dsd_rate,
                headroom_gain,
                dc_block_enabled,
                dc_r,
                dc_norm,
                dc_x_l: 0.0,
                dc_y_l: 0.0,
                dc_x_r: 0.0,
                dc_y_r: 0.0,
                scratch_dc_l: Vec::with_capacity(if dc_block_enabled { 2048 } else { 0 }),
                scratch_dc_r: Vec::with_capacity(if dc_block_enabled { 2048 } else { 0 }),
                dither_type,
                pcm_dither_l,
                pcm_dither_r,
                adaptive_limiter,
                peq,
                convolver,
                scratch_peq_l: Vec::new(),
                scratch_peq_r: Vec::new(),
                scratch_conv_l: Vec::new(),
                scratch_conv_r: Vec::new(),
                pre_resampler,
                post_resampler,
                drift_resampler: None,
                drift_ppm: 0.0,
                ai_restorer,
                scratch_ai_l: Vec::new(),
                scratch_ai_r: Vec::new(),
                bank: None,
                fft_bank: None,
                hist_l: Vec::new(),
                hist_r: Vec::new(),
                max_taps: 0,
                dsd_mod,
                dsd_stage2_ratio,
                dsd_samples_per_block,
                s1_buf_l,
                s1_buf_r,
                scratch_pre_l: Vec::with_capacity(2048),
                scratch_pre_r: Vec::with_capacity(2048),
                scratch_pad_l: Vec::new(),
                scratch_pad_r: Vec::new(),
                scratch_s1_l: Vec::with_capacity(s1_cap),
                scratch_s1_r: Vec::with_capacity(s1_cap),
                scratch_worker_out_l: Vec::new(),
                stereo_worker: None,
            };
        }

        let fs_out = stage1_out_rate as f64;
        let fs_in = stage1_in_rate as f64;
        let resolved_id = resolve_realtime_filter_id(&cfg.filter_name);
        let (bank, fft_bank, max_taps) = match resolved_id {
            "sinc-m" => (
                None,
                PolyphaseFftBank::from_sinc_preset(SincLongPreset::SincM, factor),
                SINC_M_TAPS_PER_PHASE,
            ),
            "sinc-l" => (
                None,
                PolyphaseFftBank::from_sinc_preset(SincLongPreset::SincL, factor),
                SINC_L_TAPS_PER_PHASE,
            ),
            "poly-ext3" => (
                None,
                PolyphaseFftBank::from_sinc_preset(SincLongPreset::PolyExt3, factor),
                POLY_EXT3_TAPS_PER_PHASE,
            ),
            _ => {
                let (bank, max_taps) = get_or_build_realtime_bank(fs_out, fs_in, &cfg.filter_name)
                    .map(|(b, t)| (Some(b), t))
                    .unwrap_or((None, 0));
                let fft_bank = if factor > 1 && max_taps >= 128 {
                    bank.as_ref()
                        .and_then(|wb| wb.as_bank())
                        .and_then(|pb| PolyphaseFftBank::new(pb, factor, max_taps))
                } else {
                    None
                };
                (bank, fft_bank, max_taps)
            }
        };

        Self {
            factor,
            input_rate: base_in,
            output_rate,
            dsd_rate,
            headroom_gain,
            dc_block_enabled,
            dc_r,
            dc_norm,
            dc_x_l: 0.0,
            dc_y_l: 0.0,
            dc_x_r: 0.0,
            dc_y_r: 0.0,
            scratch_dc_l: Vec::with_capacity(if dc_block_enabled { 2048 } else { 0 }),
            scratch_dc_r: Vec::with_capacity(if dc_block_enabled { 2048 } else { 0 }),
            dither_type,
            pcm_dither_l,
            pcm_dither_r,
            adaptive_limiter,
            peq,
            convolver,
            scratch_peq_l: Vec::new(),
            scratch_peq_r: Vec::new(),
            scratch_conv_l: Vec::new(),
            scratch_conv_r: Vec::new(),
            pre_resampler,
            post_resampler,
            drift_resampler: None,
            drift_ppm: 0.0,
            ai_restorer,
            scratch_ai_l: Vec::new(),
            scratch_ai_r: Vec::new(),
            bank,
            fft_bank,
            hist_l: vec![0.0f64; max_taps],
            hist_r: vec![0.0f64; max_taps],
            max_taps,
            dsd_mod,
            dsd_stage2_ratio,
            dsd_samples_per_block,
            s1_buf_l,
            s1_buf_r,
            scratch_pre_l: Vec::with_capacity(2048),
            scratch_pre_r: Vec::with_capacity(2048),
            scratch_pad_l: Vec::with_capacity(max_taps + 2048),
            scratch_pad_r: Vec::with_capacity(max_taps + 2048),
            scratch_s1_l: Vec::with_capacity(if dsd_rate == 0 || need_post_resample { 4096 } else { 0 }),
            scratch_s1_r: Vec::with_capacity(if dsd_rate == 0 || need_post_resample { 4096 } else { 0 }),
            scratch_worker_out_l: Vec::with_capacity(if dsd_rate == 0 { 4096 } else { 4096 }),
            stereo_worker: None,
        }
    }

    pub fn input_rate(&self) -> u32 {
        self.input_rate
    }

    pub fn output_rate(&self) -> u32 {
        self.output_rate
    }

    pub fn dsd_rate(&self) -> u32 {
        self.dsd_rate
    }

    pub fn ai_restore_active(&self) -> bool {
        self.ai_restorer.is_some()
    }

    pub fn ai_restore_using_gpu(&self) -> bool {
        self.ai_restorer
            .as_ref()
            .is_some_and(|ai| matches!(ai.backend_name(), "CUDA" | "DirectML"))
    }

    pub fn ai_restore_backend(&self) -> &'static str {
        self.ai_restorer
            .as_ref()
            .map(|ai| {
                if ai.is_hires_bypassed() {
                    "Hi-Res 原音"
                } else {
                    ai.backend_name()
                }
            })
            .unwrap_or("")
    }

    pub fn headroom_gain(&self) -> f64 {
        self.headroom_gain
    }

    pub fn adaptive_attenuation_db(&self) -> f64 {
        self.adaptive_limiter
            .as_ref()
            .map(|l| l.current_attenuation_db())
            .unwrap_or(0.0)
    }

    pub fn reset_hires_detector(&mut self) {
        if let Some(ai) = self.ai_restorer.as_mut() {
            ai.reset_hires_detector();
        }
    }

    pub fn max_taps(&self) -> usize {
        self.max_taps
    }

    pub fn clock_drift_ppm(&self) -> f64 {
        self.drift_ppm
    }

    /// Apply smooth adaptive clock-drift trim (ASRC) in parts-per-million (`-1500..=1500`).
    /// `+ppm` consumes input slightly faster (fewer output frames when downstream queue fills);
    /// `-ppm` consumes input slightly slower (more output frames when downstream queue drains).
    pub fn set_clock_drift_ppm(&mut self, ppm: f64) {
        let clamped = ppm.clamp(-1500.0, 1500.0);
        self.drift_ppm = clamped;
        let trim = 1.0 + clamped * 1e-6;
        if let Some(post) = self.post_resampler.as_mut() {
            post.set_step_trim(trim);
            return;
        }
        if let Some(pre) = self.pre_resampler.as_mut() {
            pre.set_step_trim(trim);
            return;
        }
        if let Some(drift) = self.drift_resampler.as_mut() {
            drift.set_step_trim(trim);
        } else if clamped.abs() >= 0.25 {
            let mut drift = StreamingSincResampler::new_drift_compensator(self.input_rate);
            drift.set_step_trim(trim);
            self.drift_resampler = Some(drift);
        }
    }

    pub fn reset(&mut self) {
        self.hist_l.fill(0.0);
        self.hist_r.fill(0.0);
        self.dc_x_l = 0.0;
        self.dc_y_l = 0.0;
        self.dc_x_r = 0.0;
        self.dc_y_r = 0.0;
        self.drift_ppm = 0.0;
        if let Some(pre) = self.pre_resampler.as_mut() {
            pre.reset();
        }
        if let Some(post) = self.post_resampler.as_mut() {
            post.reset();
        }
        if let Some(drift) = self.drift_resampler.as_mut() {
            drift.reset();
        }
        if let Some(ai) = self.ai_restorer.as_mut() {
            ai.reset();
        }
        if let Some(fft) = self.fft_bank.as_mut() {
            fft.reset();
        }
        self.pcm_dither_l = PcmChannelDither::with_sample_rate(0x5a17_1932_74a8_b3c1, 0x3f98_2c41_d7e0_95a2, self.output_rate as f64);
        self.pcm_dither_r = PcmChannelDither::with_sample_rate(0x8e24_61ab_903f_47d3, 0xc4b1_0875_29e6_114a, self.output_rate as f64);
        if let Some(lim) = self.adaptive_limiter.as_mut() {
            lim.reset();
        }
        if let Some((chain, st)) = self.peq.as_mut() {
            *st = chain.create_state();
        }
        if let Some(conv) = self.convolver.as_mut() {
            conv.reset();
        }
        if let Some(m) = self.dsd_mod.as_mut() {
            m.reset_state();
            self.s1_buf_l.clear();
            self.s1_buf_l.resize(DSD_LEAD_PAD, 0.0);
            self.s1_buf_r.clear();
            self.s1_buf_r.resize(DSD_LEAD_PAD, 0.0);
        }
    }

    fn run_stage1(&mut self, in_l: &[f64], in_r: &[f64], total_gain: f64, into_dsd_buf: bool) -> bool {
        let n = in_l.len().min(in_r.len());
        if n == 0 {
            return false;
        }
        let (dc_l, dc_r_sl): (&[f64], &[f64]) = if self.dc_block_enabled {
            self.scratch_dc_l.clear();
            self.scratch_dc_r.clear();
            self.scratch_dc_l.reserve(n);
            self.scratch_dc_r.reserve(n);
            let dc_r = self.dc_r;
            let dc_norm = self.dc_norm;
            let mut xl = self.dc_x_l;
            let mut yl = self.dc_y_l;
            let mut xr = self.dc_x_r;
            let mut yr = self.dc_y_r;
            for i in 0..n {
                let inl = in_l[i];
                let outl = inl - xl + dc_r * yl;
                xl = inl;
                yl = outl;
                self.scratch_dc_l.push(outl * dc_norm);

                let inr = in_r[i];
                let outr = inr - xr + dc_r * yr;
                xr = inr;
                yr = outr;
                self.scratch_dc_r.push(outr * dc_norm);
            }
            self.dc_x_l = xl;
            self.dc_y_l = yl;
            self.dc_x_r = xr;
            self.dc_y_r = yr;
            (&self.scratch_dc_l[..n], &self.scratch_dc_r[..n])
        } else {
            (&in_l[..n], &in_r[..n])
        };

        let (ai_l, ai_r): (&[f64], &[f64]) = if let Some(ai) = self.ai_restorer.as_mut() {
            self.scratch_ai_l.clear();
            self.scratch_ai_r.clear();
            ai.process(dc_l, dc_r_sl, &mut self.scratch_ai_l, &mut self.scratch_ai_r);
            if self.scratch_ai_l.is_empty() {
                return false;
            }
            (&self.scratch_ai_l, &self.scratch_ai_r)
        } else {
            (dc_l, dc_r_sl)
        };

        let (peq_l, peq_r): (&[f64], &[f64]) = if let Some((chain, st)) = self.peq.as_mut() {
            let m = ai_l.len().min(ai_r.len());
            self.scratch_peq_l.clear();
            self.scratch_peq_r.clear();
            self.scratch_peq_l.reserve(m);
            self.scratch_peq_r.reserve(m);
            for i in 0..m {
                let (ol, or) = chain.process_pair(st, ai_l[i], ai_r[i]);
                self.scratch_peq_l.push(ol);
                self.scratch_peq_r.push(or);
            }
            (&self.scratch_peq_l, &self.scratch_peq_r)
        } else {
            (ai_l, ai_r)
        };

        let (corr_l, corr_r): (&[f64], &[f64]) = if let Some(conv) = self.convolver.as_mut() {
            let m = peq_l.len().min(peq_r.len());
            self.scratch_conv_l.clear();
            self.scratch_conv_r.clear();
            self.scratch_conv_l.reserve(m);
            self.scratch_conv_r.reserve(m);
            for i in 0..m {
                let (ol, or) = conv.process_pair(peq_l[i], peq_r[i]);
                self.scratch_conv_l.push(ol);
                self.scratch_conv_r.push(or);
            }
            (&self.scratch_conv_l, &self.scratch_conv_r)
        } else {
            (peq_l, peq_r)
        };

        let resampler = self.pre_resampler.as_mut().or(self.drift_resampler.as_mut());
        let (stage_l, stage_r): (&[f64], &[f64]) = if let Some(r) = resampler {
            self.scratch_pre_l.clear();
            self.scratch_pre_r.clear();
            r.process(corr_l, corr_r, &mut self.scratch_pre_l, &mut self.scratch_pre_r);
            if self.scratch_pre_l.is_empty() {
                return false;
            }
            (&self.scratch_pre_l, &self.scratch_pre_r)
        } else {
            (corr_l, corr_r)
        };

        let use_post_dsd = into_dsd_buf && self.post_resampler.is_some();
        let (out_l, out_r) = if into_dsd_buf && !use_post_dsd {
            (&mut self.s1_buf_l, &mut self.s1_buf_r)
        } else {
            self.scratch_s1_l.clear();
            self.scratch_s1_r.clear();
            (&mut self.scratch_s1_l, &mut self.scratch_s1_r)
        };

        if let Some(fft_bank) = self.fft_bank.as_mut() {
            fft_bank.process_stereo(
                &mut self.hist_l,
                &mut self.hist_r,
                stage_l,
                stage_r,
                total_gain,
                out_l,
                out_r,
            );
        } else {
            upsample_stage1_f64(
                self.factor,
                self.bank.as_ref(),
                self.max_taps,
                &mut self.hist_l,
                &mut self.hist_r,
                &mut self.scratch_pad_l,
                &mut self.scratch_pad_r,
                &mut self.scratch_worker_out_l,
                &mut self.stereo_worker,
                stage_l,
                stage_r,
                total_gain,
                out_l,
                out_r,
            );
        }
        if use_post_dsd {
            if let Some(post) = self.post_resampler.as_mut() {
                if !self.scratch_s1_l.is_empty() {
                    post.process(
                        &self.scratch_s1_l,
                        &self.scratch_s1_r,
                        &mut self.s1_buf_l,
                        &mut self.s1_buf_r,
                    );
                }
            }
        }
        true
    }

    /// Process input stereo `f64` frames into an existing buffer (`out_bytes` is cleared first).
    pub fn process_to_output_into(
        &mut self,
        in_l: &[f64],
        in_r: &[f64],
        volume_gain: f64,
        out_bytes: &mut Vec<u8>,
    ) {
        out_bytes.clear();
        let n = in_l.len().min(in_r.len());
        if n == 0 {
            return;
        }

        if self.dsd_mod.is_none() || self.dsd_rate == 0 {
            self.process_to_pcm24_into(&in_l[..n], &in_r[..n], volume_gain, out_bytes);
            return;
        }

        let total_gain = self.headroom_gain * volume_gain;
        let prev_s1_len = self.s1_buf_l.len();
        if !self.run_stage1(&in_l[..n], &in_r[..n], total_gain, true) {
            return;
        }
        if let Some(lim) = self.adaptive_limiter.as_mut() {
            if self.s1_buf_l.len() > prev_s1_len {
                lim.process_stereo(
                    &mut self.s1_buf_l[prev_s1_len..],
                    &mut self.s1_buf_r[prev_s1_len..],
                );
            }
        }

        let avail = self.s1_buf_l.len().saturating_sub(DSD_LEAD_PAD + DSD_TAIL_PAD);
        let n_blocks = avail / self.dsd_samples_per_block;
        if n_blocks == 0 {
            return;
        }

        out_bytes.resize(n_blocks * 8192, 0);
        let s2_ratio = self.dsd_stage2_ratio;
        let inv_ratio = 1.0 / s2_ratio as f64;
        if let Some(m) = self.dsd_mod.as_mut() {
            m.run_blocks(
                &self.s1_buf_l,
                &self.s1_buf_r,
                self.s1_buf_l.len(),
                DSD_LEAD_PAD * s2_ratio,
                n_blocks,
                inv_ratio,
                out_bytes,
            );
        }
        let consumed = n_blocks * self.dsd_samples_per_block;
        self.s1_buf_l.drain(..consumed);
        self.s1_buf_r.drain(..consumed);
    }

    /// Process input stereo `f64` frames into either 24-bit PCM or interleaved 4096-byte DSF blocks.
    pub fn process_to_output(&mut self, in_l: &[f64], in_r: &[f64], volume_gain: f64) -> Vec<u8> {
        let mut out = Vec::new();
        self.process_to_output_into(in_l, in_r, volume_gain, &mut out);
        out
    }

    /// Upsample stereo `f64` input frames and pack into `out_bytes` as 24-bit PCM (`out_bytes` is cleared first).
    pub fn process_to_pcm24_into(
        &mut self,
        in_l: &[f64],
        in_r: &[f64],
        volume_gain: f64,
        out_bytes: &mut Vec<u8>,
    ) {
        out_bytes.clear();
        let total_gain = self.headroom_gain * volume_gain;
        if !self.run_stage1(in_l, in_r, total_gain, false) {
            return;
        }
        if let Some(lim) = self.adaptive_limiter.as_mut() {
            lim.process_stereo(&mut self.scratch_s1_l, &mut self.scratch_s1_r);
        }

        out_bytes.reserve(self.scratch_s1_l.len() * 6);
        for i in 0..self.scratch_s1_l.len() {
            let ql = self.pcm_dither_l.quantize_24bit(self.scratch_s1_l[i], self.dither_type);
            let qr = self.pcm_dither_r.quantize_24bit(self.scratch_s1_r[i], self.dither_type);
            out_bytes.extend_from_slice(&ql.to_le_bytes()[0..3]);
            out_bytes.extend_from_slice(&qr.to_le_bytes()[0..3]);
        }
    }

    /// Upsample stereo `f64` input frames and pack into `out_bytes` as true 32-bit signed LE PCM
    /// (`8 bytes/frame`, 4 bytes L + 4 bytes R). Falls back to 1-bit DSD bytes when `dsd_mod` is active.
    pub fn process_to_pcm32_into(
        &mut self,
        in_l: &[f64],
        in_r: &[f64],
        volume_gain: f64,
        out_bytes: &mut Vec<u8>,
    ) {
        if self.dsd_mod.is_some() && self.dsd_rate > 0 {
            self.process_to_output_into(in_l, in_r, volume_gain, out_bytes);
            return;
        }
        out_bytes.clear();
        let total_gain = self.headroom_gain * volume_gain;
        if !self.run_stage1(in_l, in_r, total_gain, false) {
            return;
        }
        if let Some(lim) = self.adaptive_limiter.as_mut() {
            lim.process_stereo(&mut self.scratch_s1_l, &mut self.scratch_s1_r);
        }

        out_bytes.reserve(self.scratch_s1_l.len() * 8);
        for i in 0..self.scratch_s1_l.len() {
            let ql = self.pcm_dither_l.quantize_32bit(self.scratch_s1_l[i], self.dither_type);
            let qr = self.pcm_dither_r.quantize_32bit(self.scratch_s1_r[i], self.dither_type);
            out_bytes.extend_from_slice(&ql.to_le_bytes());
            out_bytes.extend_from_slice(&qr.to_le_bytes());
        }
    }

    /// Upsample stereo `f64` input frames and pack as 24-bit signed little-endian stereo PCM.
    pub fn process_to_pcm24(&mut self, in_l: &[f64], in_r: &[f64], volume_gain: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(in_l.len().min(in_r.len()) * self.factor * 6);
        self.process_to_pcm24_into(in_l, in_r, volume_gain, &mut out);
        out
    }
}

#[inline]
fn convolve_channel(
    bank: &PolyphaseBank,
    factor: usize,
    pad: usize,
    n: usize,
    total_gain: f64,
    pad_in: &[f64],
    out: &mut Vec<f64>,
) {
    out.reserve(n * factor);
    for i in 0..n {
        let base = pad + i;
        for phi in 0..factor {
            let entry = &bank.entries[phi];
            let t = entry.t;
            if t == 0 || base + 1 < t {
                out.push(0.0);
                continue;
            }
            let start = base + 1 - t;
            out.push(polyphase_dot_product(&pad_in[start..start + t], &entry.g) * total_gain);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn upsample_stage1_f64(
    factor: usize,
    bank: Option<&WorkerBank>,
    max_taps: usize,
    hist_l: &mut [f64],
    hist_r: &mut [f64],
    pad_l: &mut Vec<f64>,
    pad_r: &mut Vec<f64>,
    worker_out_l: &mut Vec<f64>,
    stereo_worker: &mut Option<StereoConvolveWorker>,
    in_l: &[f64],
    in_r: &[f64],
    total_gain: f64,
    out_l: &mut Vec<f64>,
    out_r: &mut Vec<f64>,
) {
    let n = in_l.len().min(in_r.len());
    if n == 0 {
        return;
    }
    let Some(worker_bank) = bank.filter(|b| factor > 1 && max_taps > 0 && b.as_bank().is_some()) else {
        out_l.reserve(n);
        out_r.reserve(n);
        for i in 0..n {
            out_l.push(in_l[i] * total_gain);
            out_r.push(in_r[i] * total_gain);
        }
        return;
    };
    let poly_bank = worker_bank.as_bank().unwrap();

    let pad = max_taps;
    pad_l.clear();
    pad_r.clear();
    pad_l.reserve(pad + n);
    pad_r.reserve(pad + n);
    pad_l.extend_from_slice(hist_l);
    pad_l.extend_from_slice(&in_l[..n]);
    pad_r.extend_from_slice(hist_r);
    pad_r.extend_from_slice(&in_r[..n]);

    // Parallelize Left/Right convolution on heavy FIR filters (>= 128 taps)
    if max_taps >= 128 && n >= 256 {
        let worker = stereo_worker.get_or_insert_with(StereoConvolveWorker::spawn);
        let pad_job = std::mem::take(pad_l);
        let out_job = std::mem::take(worker_out_l);
        match worker.dispatch(StereoJob {
            bank: worker_bank.clone(),
            factor,
            pad,
            n,
            total_gain,
            pad_buf: pad_job,
            out_buf: out_job,
        }) {
            Ok(()) => {
                convolve_channel(poly_bank, factor, pad, n, total_gain, pad_r, out_r);
                let (done_pad_l, mut done_out_l) = worker.wait_done();
                *pad_l = done_pad_l;
                if out_l.is_empty() {
                    std::mem::swap(out_l, &mut done_out_l);
                } else {
                    out_l.extend_from_slice(&done_out_l);
                }
                *worker_out_l = done_out_l;
                let keep_start = pad_l.len() - pad;
                hist_l.copy_from_slice(&pad_l[keep_start..]);
                hist_r.copy_from_slice(&pad_r[keep_start..]);
                return;
            }
            Err(rejected) => {
                *pad_l = rejected.pad_buf;
                *worker_out_l = rejected.out_buf;
            }
        }
    }

    convolve_channel(poly_bank, factor, pad, n, total_gain, pad_l, out_l);
    convolve_channel(poly_bank, factor, pad, n, total_gain, pad_r, out_r);

    let keep_start = pad_l.len() - pad;
    hist_l.copy_from_slice(&pad_l[keep_start..]);
    hist_r.copy_from_slice(&pad_r[keep_start..]);
}

#[inline(always)]
pub fn push_pcm24_sample(out: &mut Vec<u8>, v: f64) {
    let clamped = v.clamp(-1.0, 0.99999988);
    let q = (clamped * 8_388_607.0).round() as i32;
    let b = q.to_le_bytes();
    out.push(b[0]);
    out.push(b[1]);
    out.push(b[2]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_realtime_pipeline_44k1_to_176k4_pcm() {
        let cfg = RealtimeDspConfig {
            enabled: true,
            target_rate: 176_400,
            filter_name: "gauss".to_string(),
            headroom_db: -3.0,
            dsd_mode: String::new(),
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::Gauss,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        };
        let mut dsp = RealtimeDspPipeline::new(44_100, &cfg);
        assert_eq!(dsp.input_rate(), 44_100);
        assert_eq!(dsp.output_rate(), 176_400);
        assert_eq!(dsp.dsd_rate(), 0);
        let in_l: Vec<f64> = (0..352)
            .map(|i| 0.5 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 44_100.0).sin())
            .collect();
        let pcm24 = dsp.process_to_pcm24(&in_l, &in_l, 1.0);
        assert_eq!(pcm24.len(), 352 * 4 * 6);
        assert!(pcm24.iter().any(|&b| b != 0));
    }

    #[test]
    fn test_realtime_pipeline_48k_to_192k_pcm() {
        let cfg = RealtimeDspConfig {
            enabled: true,
            target_rate: 192_000,
            filter_name: "gauss".to_string(),
            headroom_db: -3.0,
            dsd_mode: String::new(),
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::Gauss,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        };
        let mut dsp = RealtimeDspPipeline::new(48_000, &cfg);
        assert_eq!(dsp.input_rate(), 48_000);
        assert_eq!(dsp.output_rate(), 192_000);
        let in_l = vec![0.25f64; 480];
        let in_r = vec![-0.25f64; 480];
        let out = dsp.process_to_output(&in_l, &in_r, 1.0);
        assert_eq!(out.len(), 1920 * 6);
    }

    #[test]
    fn test_realtime_pipeline_48k_to_dsd64() {
        let cfg = RealtimeDspConfig {
            enabled: true,
            target_rate: 352_800,
            filter_name: "gauss".to_string(),
            headroom_db: -3.0,
            dsd_mode: "dsd64".to_string(),
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::Gauss,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        };
        let mut dsp = RealtimeDspPipeline::new(48_000, &cfg);
        assert_eq!(dsp.output_rate(), 352_800);
        assert_eq!(dsp.dsd_rate(), 2_822_400);

        let mut total_bytes = 0usize;
        for _ in 0..15 {
            let in_l = vec![0.2f64; 480];
            let in_r = vec![-0.2f64; 480];
            let out = dsp.process_to_output(&in_l, &in_r, 1.0);
            assert_eq!(out.len() % 8192, 0);
            total_bytes += out.len();
        }
        assert!(total_bytes >= 8192);
    }

    #[test]
    fn test_realtime_pipeline_44k1_to_dsd256_and_reset() {
        let cfg = RealtimeDspConfig {
            enabled: true,
            target_rate: 352_800,
            filter_name: "gauss".to_string(),
            headroom_db: -3.0,
            dsd_mode: "dsd256".to_string(),
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::Gauss,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        };
        let mut dsp = RealtimeDspPipeline::new(44_100, &cfg);
        assert_eq!(dsp.dsd_rate(), 11_289_600);
        let in_l: Vec<f64> = (0..352)
            .map(|i| 0.5 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 44_100.0).sin())
            .collect();
        let out = dsp.process_to_output(&in_l, &in_l, 1.0);
        assert!(out.len() >= 8192);
        assert_eq!(out.len() % 8192, 0);

        dsp.reset();
        let out_after_reset = dsp.process_to_output(&in_l, &in_l, 1.0);
        assert!(out_after_reset.len() >= 8192);
        assert_eq!(out_after_reset.len() % 8192, 0);
    }

    #[test]
    fn test_resolve_realtime_filter_id_bugfixes() {
        assert_eq!(resolve_realtime_filter_id("smooth-linear"), "smooth-linear");
        assert_eq!(resolve_realtime_filter_id("smooth-min"), "smooth-min");
        assert_eq!(resolve_realtime_filter_id("precise-min"), "precise-min");
        assert_eq!(resolve_realtime_filter_id("precise-linear"), "precise-linear");
        assert_eq!(resolve_realtime_filter_id("gauss-short"), "gauss-short");
        assert_eq!(resolve_realtime_filter_id("poly-sinc-gauss-short"), "gauss-short");
        assert_eq!(resolve_realtime_filter_id("gauss-long"), "gauss-long");
        assert_eq!(resolve_realtime_filter_id("poly-sinc-gauss-long"), "gauss-long");
        assert_eq!(resolve_realtime_filter_id("gauss-mp"), "gauss-mp");
        assert_eq!(resolve_realtime_filter_id("poly-sinc-gauss-mp"), "gauss-mp");
        assert_eq!(resolve_realtime_filter_id("poly-ext3"), "poly-ext3");
        assert_eq!(resolve_realtime_filter_id("sinc-m"), "sinc-m");
        assert_eq!(resolve_realtime_filter_id("sinc-l"), "sinc-l");
        assert_eq!(resolve_realtime_filter_id("uf-slot1"), "uf-slot1");
        assert_eq!(resolve_realtime_filter_id("gauss"), "gauss");
    }

    #[test]
    fn test_realtime_pipeline_heavy_fir_parallel_lr() {
        let cfg = RealtimeDspConfig {
            enabled: true,
            target_rate: 176_400,
            filter_name: "poly-ext2".to_string(),
            headroom_db: -3.0,
            dsd_mode: String::new(),
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::None,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        };
        let mut dsp = RealtimeDspPipeline::new(44_100, &cfg);
        assert!(dsp.max_taps() >= 128);
        let in_l: Vec<f64> = (0..352)
            .map(|i| 0.4 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 44_100.0).sin())
            .collect();
        let mut out_buf = Vec::new();
        dsp.process_to_output_into(&in_l, &in_l, 1.0, &mut out_buf);
        assert_eq!(out_buf.len(), 352 * 4 * 6);
        // Verify Left and Right companion threads produced identical PCM24 output
        for frame in out_buf.chunks_exact(6) {
            assert_eq!(&frame[0..3], &frame[3..6]);
        }
    }

    #[test]
    fn test_realtime_pipeline_clock_drift_asrc() {
        let cfg = RealtimeDspConfig {
            enabled: true,
            target_rate: 176_400,
            filter_name: "gauss".to_string(),
            headroom_db: -3.0,
            dsd_mode: String::new(),
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::Gauss,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        };
        let in_sig: Vec<f64> = (0..4410)
            .map(|i| 0.3 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 44_100.0).sin())
            .collect();

        let mut dsp_fast = RealtimeDspPipeline::new(44_100, &cfg);
        dsp_fast.set_clock_drift_ppm(1000.0);
        let out_fewer = dsp_fast.process_to_output(&in_sig, &in_sig, 1.0);

        let mut dsp_slow = RealtimeDspPipeline::new(44_100, &cfg);
        dsp_slow.set_clock_drift_ppm(-1000.0);
        let out_more = dsp_slow.process_to_output(&in_sig, &in_sig, 1.0);

        assert!(out_more.len() > out_fewer.len());
        assert_eq!(out_more.len() % 6, 0);
        assert_eq!(out_fewer.len() % 6, 0);
    }

    #[test]
    fn test_realtime_pipeline_with_ai_restore_44k1_to_176k4() {
        let cfg = RealtimeDspConfig {
            enabled: true,
            target_rate: 176_400,
            filter_name: "gauss".to_string(),
            headroom_db: -3.0,
            dsd_mode: String::new(),
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::Gauss,
            ai_restore_enabled: true,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        };
        let mut dsp = RealtimeDspPipeline::new(44_100, &cfg);
        assert_eq!(dsp.output_rate(), 176_400);
        assert!(dsp.ai_restore_active());
        assert!(!RealtimeDspPipeline::new(768_000, &cfg).ai_restore_active());
        assert!(!RealtimeDspPipeline::new(768_000, &cfg).ai_restore_using_gpu());
        let in_l: Vec<f64> = (0..16_000)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                0.35 * (2.0 * std::f64::consts::PI * 1000.0 * t).sin()
                    + 0.20 * (2.0 * std::f64::consts::PI * 4500.0 * t).sin()
            })
            .collect();
        let out = dsp.process_to_pcm24(&in_l, &in_l, 1.0);
        assert!(!out.is_empty());
        assert_eq!(out.len() % 6, 0);
        assert!(out.iter().any(|&b| b != 0));
    }

    #[test]
    fn test_realtime_polyphase_fft_matches_time_domain_and_speed() {
        let cfg = RealtimeDspConfig {
            enabled: true,
            target_rate: 176_400,
            filter_name: "poly-ext2".to_string(),
            headroom_db: -3.0,
            dsd_mode: String::new(),
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::None,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        };
        let mut fft_dsp = RealtimeDspPipeline::new(44_100, &cfg);
        assert!(fft_dsp.fft_bank.is_some());

        let (bank, max_taps) = get_or_build_realtime_bank(176_400.0, 44_100.0, "poly-ext2").unwrap();
        let poly_bank = bank.as_bank().unwrap();

        let n = 44_100usize;
        let in_l: Vec<f64> = (0..n)
            .map(|i| 0.45 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 44_100.0).sin())
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| 0.35 * (2.0 * std::f64::consts::PI * 3500.0 * i as f64 / 44_100.0).cos())
            .collect();

        // Compare chunked streaming (352 + 2048 + rest) against time-domain convolve_channel
        let mut hist_l_td = vec![0.0f64; max_taps];
        let mut hist_r_td = vec![0.0f64; max_taps];
        let mut pad_l = Vec::new();
        let mut pad_r = Vec::new();
        let mut w_out_l = Vec::new();
        let mut td_worker = None;
        let mut td_l = Vec::new();
        let mut td_r = Vec::new();
        let mut fft_l = Vec::new();
        let mut fft_r = Vec::new();

        let gain = fft_dsp.headroom_gain();
        let mut pos = 0usize;
        let mut step_idx = 0usize;
        while pos < n {
            let chunk = if step_idx % 2 == 0 { 352 } else { 2048 }.min(n - pos);
            upsample_stage1_f64(
                4,
                Some(&bank),
                max_taps,
                &mut hist_l_td,
                &mut hist_r_td,
                &mut pad_l,
                &mut pad_r,
                &mut w_out_l,
                &mut td_worker,
                &in_l[pos..pos + chunk],
                &in_r[pos..pos + chunk],
                gain,
                &mut td_l,
                &mut td_r,
            );
            fft_dsp.fft_bank.as_mut().unwrap().process_stereo(
                &mut fft_dsp.hist_l,
                &mut fft_dsp.hist_r,
                &in_l[pos..pos + chunk],
                &in_r[pos..pos + chunk],
                gain,
                &mut fft_l,
                &mut fft_r,
            );
            pos += chunk;
            step_idx += 1;
        }

        assert_eq!(fft_l.len(), td_l.len());
        assert_eq!(fft_r.len(), td_r.len());
        let max_err_l = fft_l.iter().zip(td_l.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let max_err_r = fft_r.iter().zip(td_r.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_err_l < 1e-11, "FFT vs TD L max error too high: {}", max_err_l);
        assert!(max_err_r < 1e-11, "FFT vs TD R max error too high: {}", max_err_r);

        // Speed benchmark: 1.0s stereo (44.1k -> 176.4k, 1281-tap poly-ext2)
        let mut out_td_l = Vec::new();
        let mut out_td_r = Vec::new();
        let mut p_in_l = vec![0.0f64; max_taps + n];
        let mut p_in_r = vec![0.0f64; max_taps + n];
        p_in_l[max_taps..].copy_from_slice(&in_l);
        p_in_r[max_taps..].copy_from_slice(&in_r);
        let t_td = std::time::Instant::now();
        convolve_channel(poly_bank, 4, max_taps, n, 0.7, &p_in_l, &mut out_td_l);
        convolve_channel(poly_bank, 4, max_taps, n, 0.7, &p_in_r, &mut out_td_r);
        let td_ms = t_td.elapsed().as_secs_f64() * 1000.0;

        fft_dsp.reset();
        let t_fft = std::time::Instant::now();
        fft_l.clear();
        fft_r.clear();
        fft_dsp.fft_bank.as_mut().unwrap().process_stereo(
            &mut fft_dsp.hist_l,
            &mut fft_dsp.hist_r,
            &in_l,
            &in_r,
            0.7,
            &mut fft_l,
            &mut fft_r,
        );
        let fft_ms = t_fft.elapsed().as_secs_f64() * 1000.0;
        println!(
            "poly-ext2 44.1k->176.4k (1.0s stereo, 1281 taps): time-domain={:.2}ms, FFT overlap-save={:.2}ms ({:.1}x speedup), max_err={:.2e}",
            td_ms, fft_ms, td_ms / fft_ms.max(0.01), max_err_l.max(max_err_r)
        );
    }

    #[test]
    fn test_realtime_pipeline_sinc_m_and_dither_modes() {
        let in_l: Vec<f64> = (0..44_100)
            .map(|i| 0.4 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 44_100.0).sin())
            .collect();
        for dt in [
            DitherType::Gauss,
            DitherType::Tpdf,
            DitherType::HpTpdf,
            DitherType::NoiseShaped,
            DitherType::None,
        ] {
            let cfg = RealtimeDspConfig {
                enabled: true,
                target_rate: 176_400,
                filter_name: "sinc-m".to_string(),
                headroom_db: -3.0,
                dsd_mode: String::new(),
                dsd_order: 5,
            dsd_48k: false,
                dither_type: dt,
                ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
            };
            let mut dsp = RealtimeDspPipeline::new(44_100, &cfg);
            let out = dsp.process_to_pcm24(&in_l, &in_l, 1.0);
            assert_eq!(out.len(), 44_100 * 4 * 6);
            assert!(out.iter().any(|&b| b != 0));
        }
    }

    fn measure_tone_snr_and_gain_db(samples: &[f64], fs: f64, tone_hz: f64, expected_amp: f64) -> (f64, f64) {
        let n = 16_384usize;
        assert!(samples.len() >= n);
        let slice = &samples[samples.len() - n..];

        let half = n / 2;
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n);
        let mut buf: Vec<Complex<f64>> = Vec::with_capacity(n);
        let mut ref_buf: Vec<Complex<f64>> = Vec::with_capacity(n);
        let beta = 18.0;
        let inv_i0 = 1.0 / bessel_i0(beta);
        let half_f = (n - 1) as f64 * 0.5;
        for i in 0..n {
            let x = (i as f64 - half_f) / half_f;
            let w = bessel_i0(beta * (1.0 - x * x).max(0.0).sqrt()) * inv_i0;
            buf.push(Complex::new(slice[i] * w, 0.0));
            let ref_s = expected_amp * (2.0 * PI * tone_hz * i as f64 / fs).sin();
            ref_buf.push(Complex::new(ref_s * w, 0.0));
        }
        fft.process(&mut buf);
        fft.process(&mut ref_buf);

        let expected_bin = ((tone_hz / fs) * n as f64).round() as usize;
        let search_lo = expected_bin.saturating_sub(12).max(12);
        let search_hi = (expected_bin + 12).min(half - 12);
        let mut k_peak = search_lo;
        let mut best_p = -1.0;
        for k in search_lo..=search_hi {
            let p = buf[k].norm_sqr();
            if p > best_p {
                best_p = p;
                k_peak = k;
            }
        }

        let mut sig_p = 0.0;
        let mut ref_p = 0.0;
        for k in (k_peak.saturating_sub(9))..=(k_peak + 9).min(half - 1) {
            sig_p += buf[k].norm_sqr();
            ref_p += ref_buf[k].norm_sqr();
        }
        let mut noise_p = 0.0;
        for k in 12..half {
            if k.abs_diff(k_peak) > 10 {
                noise_p += buf[k].norm_sqr();
            }
        }

        let snr_db = 10.0 * (sig_p / noise_p.max(1e-30)).log10();
        let gain_db = 10.0 * (sig_p / ref_p.max(1e-30)).log10();
        (snr_db, gain_db)
    }

    #[test]
    fn test_kaiser_sinc_asrc_100ppm_snr_and_flatness() {
        let fs = 44_100.0;
        let tone_hz = 19_000.0;
        let amp = 0.5;
        let total_in = 32_768usize;
        let in_sig: Vec<f64> = (0..total_in)
            .map(|i| amp * (2.0 * PI * tone_hz * i as f64 / fs).sin())
            .collect();

        let mut resampler = StreamingSincResampler::new_drift_compensator(44_100);
        resampler.set_step_trim(1.0 + 100.0 * 1e-6);
        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        for chunk in in_sig.chunks(512) {
            resampler.process(chunk, chunk, &mut out_l, &mut out_r);
        }

        let effective_fs = fs / resampler.step();
        let (snr_db, gain_db) = measure_tone_snr_and_gain_db(&out_l, effective_fs, tone_hz, amp);
        println!(
            "ASRC +100ppm @ 19kHz/44.1k: SNR={:.2} dB, passband_gain={:+.4} dB",
            snr_db, gain_db
        );
        assert!(snr_db > 115.0, "ASRC SNR too low: {:.2} dB", snr_db);
        assert!(gain_db.abs() < 0.05, "ASRC passband droop too high: {:.4} dB", gain_db);
    }

    #[test]
    fn test_kaiser_sinc_384k_to_352k8_hires_snr_and_flatness() {
        let total_in = 32_768usize;
        for (tone_hz, label) in [(20_000.0, "20kHz"), (40_000.0, "40kHz Hi-Res")] {
            let amp = 0.5;
            let in_sig: Vec<f64> = (0..total_in)
                .map(|i| amp * (2.0 * PI * tone_hz * i as f64 / 384_000.0).sin())
                .collect();

            let mut resampler = StreamingSincResampler::new(384_000, 352_800);
            let mut out_l = Vec::new();
            let mut out_r = Vec::new();
            for chunk in in_sig.chunks(2048) {
                resampler.process(chunk, chunk, &mut out_l, &mut out_r);
            }

            let (snr_db, gain_db) = measure_tone_snr_and_gain_db(&out_l, 352_800.0, tone_hz, amp);
            println!(
                "Kaiser-Sinc 384k->352.8k @ {}: SNR={:.2} dB, passband_gain={:+.4} dB",
                label, snr_db, gain_db
            );
            assert!(snr_db > 120.0, "384k->352.8k {} SNR too low: {:.2} dB", label, snr_db);
            assert!(
                gain_db.abs() < 0.01,
                "384k->352.8k {} passband gain error too high: {:.4} dB",
                label,
                gain_db
            );
        }
    }

    #[test]
    fn test_48k_and_96k_integer_384k_to_dsd64_poly_ext2() {
        for (in_rate, tone_hz) in [(48_000u32, 20_000.0), (96_000u32, 35_000.0)] {
            let cfg = RealtimeDspConfig {
                enabled: true,
                target_rate: 352_800,
                filter_name: "poly-ext2".to_string(),
                headroom_db: -3.0,
                dsd_mode: "dsd64".to_string(),
                dsd_order: 5,
            dsd_48k: false,
                dither_type: DitherType::Gauss,
                ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
            };
            let (out_rate, dsd_rate, factor, need_resamp) =
                RealtimeDspPipeline::compute_rates(in_rate, &cfg);
            assert_eq!(out_rate, 352_800);
            assert_eq!(dsd_rate, 2_822_400);
            assert_eq!(factor, (384_000 / in_rate) as usize);
            assert!(need_resamp);

            let mut dsp = RealtimeDspPipeline::new(in_rate, &cfg);
            assert!(dsp.post_resampler.is_some());
            assert!(dsp.pre_resampler.is_none());

            let total_samples = in_rate as usize / 2; // 0.5s
            let in_sig: Vec<f64> = (0..total_samples)
                .map(|i| 0.35 * (2.0 * PI * tone_hz * i as f64 / in_rate as f64).sin())
                .collect();

            let t0 = std::time::Instant::now();
            let mut dsd_bytes = Vec::new();
            for chunk in in_sig.chunks(2048) {
                let out = dsp.process_to_output(chunk, chunk, 1.0);
                assert_eq!(out.len() % 8192, 0);
                dsd_bytes.extend_from_slice(&out);
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "{}Hz ({}Hz tone) -> 384k (poly-ext2 {}x) -> 352.8k -> DSD64: {} bytes in {:.2} ms (0.5s stereo)",
                in_rate,
                tone_hz,
                factor,
                dsd_bytes.len(),
                elapsed_ms
            );
            assert!(dsd_bytes.len() >= 40 * 8192);

            // Decode LSB-first DSD bytes on Left channel (4096 bytes/block interleaved L/R) and verify tone peak
            let mut bit_pcm = Vec::new();
            for block in dsd_bytes.chunks_exact(8192) {
                for &b in &block[..4096] {
                    for bit in 0..8 {
                        bit_pcm.push(if ((b >> bit) & 1) != 0 { 1.0 } else { -1.0 });
                    }
                }
            }
            let n_fft = 262_144usize;
            assert!(bit_pcm.len() >= n_fft);
            let slice = &bit_pcm[bit_pcm.len() - n_fft..];
            let mut planner = FftPlanner::<f64>::new();
            let fft = planner.plan_fft_forward(n_fft);
            let mut buf: Vec<Complex<f64>> = slice
                .iter()
                .enumerate()
                .map(|(i, &s)| {
                    let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / n_fft as f64).cos());
                    Complex::new(s * w, 0.0)
                })
                .collect();
            fft.process(&mut buf);
            let bin_tone = ((tone_hz / 2_822_400.0) * n_fft as f64).round() as usize;
            let tone_p = (bin_tone - 4..=bin_tone + 4)
                .map(|k| buf[k].norm_sqr())
                .fold(0.0f64, f64::max);
            let mut noise_sum = 0.0;
            let mut noise_cnt = 0usize;
            let passband_end = ((40_000.0 / 2_822_400.0) * n_fft as f64).round() as usize;
            for k in 10..passband_end {
                if k.abs_diff(bin_tone) > 8 {
                    noise_sum += buf[k].norm_sqr();
                    noise_cnt += 1;
                }
            }
            let avg_bin_noise = (noise_sum / noise_cnt.max(1) as f64).max(1e-30);
            let tone_above_floor_db = 10.0 * (tone_p / avg_bin_noise).log10();
            println!(
                "  DSD64 decoded {}Hz tone above noise floor: {:.2} dB",
                tone_hz, tone_above_floor_db
            );
            assert!(
                tone_above_floor_db > 65.0,
                "Expected strong {}Hz tone in DSD64 stream, got {:.2} dB",
                tone_hz,
                tone_above_floor_db
            );
        }
    }

    #[test]
    fn test_48k_native_dsd_rates_and_pure_integer_sinc_m() {
        for (mode, exp_dsd_rate) in [
            ("dsd64", 3_072_000u32),
            ("dsd128", 6_144_000u32),
            ("dsd256", 12_288_000u32),
            ("dsd512", 24_576_000u32),
        ] {
            for (in_rate, exp_factor) in [(48_000u32, 8usize), (96_000, 4), (192_000, 2)] {
                let cfg = RealtimeDspConfig {
                    enabled: true,
                    target_rate: 384_000,
                    filter_name: "sinc-m".to_string(),
                    headroom_db: -3.0,
                    dsd_mode: mode.to_string(),
                    dsd_order: 5,
                    dsd_48k: true,
                    dither_type: DitherType::Gauss,
                    ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
                };
                let (out_rate, dsd_rate, factor, need_resamp) =
                    RealtimeDspPipeline::compute_rates(in_rate, &cfg);
                assert_eq!(out_rate, 384_000);
                assert_eq!(dsd_rate, exp_dsd_rate);
                assert_eq!(factor, exp_factor);
                assert!(!need_resamp);
            }
        }

        // Adaptive family matching: 44.1 kHz input stays pure-integer 44.1k DSD even when dsd_48k=true
        let cfg_44k = RealtimeDspConfig {
            enabled: true,
            target_rate: 352_800,
            filter_name: "sinc-m".to_string(),
            headroom_db: -3.0,
            dsd_mode: "dsd64".to_string(),
            dsd_order: 5,
            dsd_48k: true,
            dither_type: DitherType::Gauss,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        };
        let (out_44k, dsd_44k, factor_44k, resamp_44k) =
            RealtimeDspPipeline::compute_rates(44_100, &cfg_44k);
        assert_eq!(out_44k, 352_800);
        assert_eq!(dsd_44k, 2_822_400);
        assert_eq!(factor_44k, 8);
        assert!(!resamp_44k);

        // End-to-end 48 kHz (20 kHz tone) -> 384 kHz (sinc-m 8x) -> DSD64x48 (3.072 MHz)
        let cfg_run = RealtimeDspConfig {
            enabled: true,
            target_rate: 384_000,
            filter_name: "sinc-m".to_string(),
            headroom_db: -3.0,
            dsd_mode: "dsd64".to_string(),
            dsd_order: 5,
            dsd_48k: true,
            dither_type: DitherType::Gauss,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: true,
            ..Default::default()
        };
        let mut dsp = RealtimeDspPipeline::new(48_000, &cfg_run);
        assert_eq!(dsp.output_rate(), 384_000);
        assert_eq!(dsp.dsd_rate(), 3_072_000);
        assert!(dsp.pre_resampler.is_none());
        assert!(dsp.post_resampler.is_none());

        let total_samples = 48_000usize; // 1.0s @ 48kHz
        let tone_hz = 20_000.0;
        let in_sig: Vec<f64> = (0..total_samples)
            .map(|i| 0.35 * (2.0 * PI * tone_hz * i as f64 / 48_000.0).sin())
            .collect();
        let t0 = std::time::Instant::now();
        let mut dsd_bytes = Vec::new();
        for chunk in in_sig.chunks(2048) {
            let out = dsp.process_to_output(chunk, chunk, 1.0);
            assert_eq!(out.len() % 8192, 0);
            dsd_bytes.extend_from_slice(&out);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "Native 48k DSD64x48 (3.072 MHz, sinc-m 8x, 1.0s stereo): {} bytes in {:.2} ms",
            dsd_bytes.len(),
            elapsed_ms
        );
        assert!(dsd_bytes.len() >= 80 * 8192);

        let mut bit_pcm = Vec::new();
        for block in dsd_bytes.chunks_exact(8192) {
            for &b in &block[..4096] {
                for bit in 0..8 {
                    bit_pcm.push(if ((b >> bit) & 1) != 0 { 1.0 } else { -1.0 });
                }
            }
        }
        let n_fft = 262_144usize;
        assert!(bit_pcm.len() >= n_fft);
        let slice = &bit_pcm[bit_pcm.len() - n_fft..];
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n_fft);
        let mut buf: Vec<Complex<f64>> = slice
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / n_fft as f64).cos());
                Complex::new(s * w, 0.0)
            })
            .collect();
        fft.process(&mut buf);
        let bin_tone = ((tone_hz / 3_072_000.0) * n_fft as f64).round() as usize;
        let tone_p = (bin_tone - 4..=bin_tone + 4)
            .map(|k| buf[k].norm_sqr())
            .fold(0.0f64, f64::max);
        let mut noise_sum = 0.0;
        let mut noise_cnt = 0usize;
        let passband_end = ((24_000.0 / 3_072_000.0) * n_fft as f64).round() as usize;
        for k in 10..passband_end {
            if k.abs_diff(bin_tone) > 8 {
                noise_sum += buf[k].norm_sqr();
                noise_cnt += 1;
            }
        }
        let avg_bin_noise = (noise_sum / noise_cnt.max(1) as f64).max(1e-30);
        let tone_above_floor_db = 10.0 * (tone_p / avg_bin_noise).log10();
        println!(
            "  DSD64x48 decoded 20kHz tone above noise floor: {:.2} dB",
            tone_above_floor_db
        );
        assert!(
            tone_above_floor_db > 65.0,
            "Expected strong 20kHz tone in DSD64x48 stream, got {:.2} dB",
            tone_above_floor_db
        );
    }

    #[test]
    fn test_dc_blocker_and_gauss_xla_apodizing_filter() {
        // 1) DC offset rejected while 20 Hz and 1 kHz pass flat
        let cfg = RealtimeDspConfig {
            enabled: true,
            target_rate: 176_400,
            filter_name: "gauss-xla".to_string(),
            headroom_db: 0.0,
            dsd_mode: String::new(),
            dsd_order: 5,
            dsd_48k: false,
            dither_type: DitherType::None,
            ai_restore_enabled: false,
            ai_restore_model: crate::ai_restore::AiRestoreModel::FlashSr,
            universr_steps: crate::ai_restore::DEFAULT_UNIVERSR_STEPS,
            ai_use_cuda: false,
            adaptive_headroom: false,
            ..Default::default()
        };
        let mut dsp = RealtimeDspPipeline::new(44_100, &cfg);
        assert!(dsp.fft_bank.is_some(), "gauss-xla should use PolyphaseFftBank");

        // Feed 1.2s of DC (+0.05) + 1 kHz tone (0.25) so 1.5 Hz DC blocker settles
        let total = 44_100 + 8_820;
        let in_sig: Vec<f64> = (0..total)
            .map(|i| 0.05 + 0.25 * (2.0 * PI * 1000.0 * i as f64 / 44_100.0).sin())
            .collect();
        let mut out_l = Vec::new();
        for chunk in in_sig.chunks(2048) {
            if dsp.run_stage1(chunk, chunk, 1.0, false) {
                out_l.extend_from_slice(&dsp.scratch_s1_l);
            }
        }
        let tail = &out_l[out_l.len() - 44_100..];
        let mean_dc = tail.iter().sum::<f64>() / tail.len() as f64;
        assert!(
            mean_dc.abs() < 1e-4,
            "DC offset must be suppressed (< -54 dB), got mean_dc={:.6}",
            mean_dc
        );

        // 2) Verify gauss-xla passband & apodizing stopband at 44.1k -> 176.4k
        let f = crate::fir::build_hq_poly_sinc_gauss_xla_filter(176_400.0, 44_100.0);
        let resp = |freq_hz: f64| -> f64 {
            let mut re = 0.0;
            let mut im = 0.0;
            for (idx, &v) in f.h[..f.taps].iter().enumerate() {
                let k = idx as f64 - ((f.taps - 1) as f64 * 0.5);
                let ang = 2.0 * PI * freq_hz * k / f.fs_out;
                re += v * ang.cos();
                im += v * ang.sin();
            }
            20.0 * (re.hypot(im) / f.ratio).max(1e-12).log10()
        };
        assert!(resp(18_000.0).abs() < 0.01);
        assert!(resp(21_000.0) < -140.0, "expected pre-Nyquist apodizing <-140 dB, got {:.2}", resp(21_000.0));
        assert!(resp(22_050.0) < -160.0, "expected Nyquist <-160 dB, got {:.2}", resp(22_050.0));
    }

    #[test]
    fn test_bit_perfect_bypass_when_dsp_disabled() {
        let cfg = RealtimeDspConfig {
            enabled: false,
            target_rate: 384_000,
            filter_name: "sinc-m".to_string(),
            headroom_db: -6.0,
            dsd_mode: "dsd256".to_string(),
            dither_type: DitherType::NoiseShaped,
            ai_restore_enabled: true,
            adaptive_headroom: true,
            peq_bands: vec![PeqBand {
                filter_type: crate::peq::BiquadType::Peaking,
                f0: 1000.0,
                gain_db: 6.0,
                q: 1.0,
            }],
            peq_pre_gain_db: -6.0,
            ..Default::default()
        };
        let mut dsp = RealtimeDspPipeline::new(44_100, &cfg);
        assert_eq!(dsp.output_rate(), 44_100);
        assert_eq!(dsp.dsd_rate(), 0);
        assert!(!dsp.dc_block_enabled);
        assert_eq!(dsp.dither_type, DitherType::None);
        assert_eq!(dsp.headroom_gain(), 1.0);
        assert!(dsp.peq.is_none());
        assert!(dsp.convolver.is_none());
        assert!(dsp.ai_restorer.is_none());

        // Constant +0.5 DC offset must pass through completely unaltered bit-for-bit!
        let in_l = [0.5_f64, -0.25, 0.0, 0.125];
        let in_r = [-0.5_f64, 0.25, 0.0, -0.125];

        let mut out24 = Vec::new();
        dsp.process_to_pcm24_into(&in_l, &in_r, 1.0, &mut out24);
        assert_eq!(out24.len(), 4 * 6);
        for (idx, (&l, &r)) in in_l.iter().zip(in_r.iter()).enumerate() {
            let b = &out24[idx * 6..idx * 6 + 6];
            let ql = ((b[2] as i8 as i32) << 16) | ((b[1] as i32) << 8) | (b[0] as i32);
            let qr = ((b[5] as i8 as i32) << 16) | ((b[4] as i32) << 8) | (b[3] as i32);
            assert_eq!(ql, (l * 8_388_607.0).round() as i32);
            assert_eq!(qr, (r * 8_388_607.0).round() as i32);
        }

        let mut out32 = Vec::new();
        dsp.process_to_pcm32_into(&in_l, &in_r, 1.0, &mut out32);
        assert_eq!(out32.len(), 4 * 8);
        for (idx, (&l, &r)) in in_l.iter().zip(in_r.iter()).enumerate() {
            let b = &out32[idx * 8..idx * 8 + 8];
            let ql = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let qr = i32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            assert_eq!(ql, (l * 2_147_483_647.0).round() as i32);
            assert_eq!(qr, (r * 2_147_483_647.0).round() as i32);
        }
    }

    #[test]
    fn test_realtime_pipeline_peq_and_convolution_wired() {
        // 1) PEQ: +6 dB peaking boost at 1 kHz vs 0 dB pre-gain
        let cfg_peq = RealtimeDspConfig {
            enabled: true,
            target_rate: 48_000,
            filter_name: "gauss".to_string(),
            headroom_db: 0.0,
            dither_type: DitherType::None,
            adaptive_headroom: false,
            peq_bands: vec![PeqBand {
                filter_type: crate::peq::BiquadType::Peaking,
                f0: 1000.0,
                gain_db: 6.0,
                q: 1.0,
            }],
            peq_pre_gain_db: 0.0,
            ..Default::default()
        };
        let mut dsp_peq = RealtimeDspPipeline::new(48_000, &cfg_peq);
        assert!(dsp_peq.peq.is_some());

        let sig_1k: Vec<f64> = (0..16_384)
            .map(|i| 0.2 * (2.0 * PI * 1000.0 * i as f64 / 48_000.0).sin())
            .collect();
        assert!(dsp_peq.run_stage1(&sig_1k, &sig_1k, 1.0, false));
        let rms = (dsp_peq.scratch_s1_l[8192..]
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            / 8192.0)
            .sqrt();
        let expected_rms = (0.2 / 2.0f64.sqrt()) * 10.0f64.powf(6.0 / 20.0);
        assert!(
            (rms / expected_rms - 1.0).abs() < 0.03,
            "PEQ 1kHz +6 dB gain mismatch: rms={:.5}, expected={:.5}",
            rms,
            expected_rms
        );

        // 2) Convolution IR WAV wired into RealtimeDspPipeline (0.5x scaling impulse)
        let tmp = std::env::temp_dir().join(format!("roo_rt_ir_{}.wav", std::process::id()));
        let ir = [0.5f32, 0.0, 0.0, 0.0];
        let data_bytes = (ir.len() * 4) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&3u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&32u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for s in ir {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(&tmp, &wav).unwrap();

        let cfg_conv = RealtimeDspConfig {
            enabled: true,
            target_rate: 48_000,
            filter_name: "gauss".to_string(),
            headroom_db: 0.0,
            dither_type: DitherType::None,
            adaptive_headroom: false,
            convolution_ir_path: Some(tmp.to_string_lossy().to_string()),
            ..Default::default()
        };
        let mut dsp_conv = RealtimeDspPipeline::new(48_000, &cfg_conv);
        let _ = std::fs::remove_file(&tmp);
        assert!(dsp_conv.convolver.is_some());
        assert!(dsp_conv.run_stage1(&sig_1k, &sig_1k, 1.0, false));
        let conv_rms = (dsp_conv.scratch_s1_l[8192..]
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            / 8192.0)
            .sqrt();
        let half_rms = (0.2 / 2.0f64.sqrt()) * 0.5;
        assert!(
            (conv_rms / half_rms - 1.0).abs() < 0.03,
            "Convolution 0.5x IR RMS mismatch: got={:.5}, expected={:.5}",
            conv_rms,
            half_rms
        );
    }

    #[test]
    fn test_pcm_768k_16x_compute_rates_and_32bit_output() {
        let cfg = RealtimeDspConfig {
            enabled: true,
            target_rate: 768_000,
            filter_name: "gauss-short".to_string(),
            headroom_db: -1.5,
            dither_type: DitherType::NoiseShaped,
            adaptive_headroom: false,
            ..Default::default()
        };

        assert_eq!(RealtimeDspPipeline::compute_rates(44_100, &cfg), (705_600, 0, 16, false));
        assert_eq!(RealtimeDspPipeline::compute_rates(48_000, &cfg), (768_000, 0, 16, false));
        assert_eq!(RealtimeDspPipeline::compute_rates(96_000, &cfg), (768_000, 0, 8, false));
        assert_eq!(RealtimeDspPipeline::compute_rates(384_000, &cfg), (768_000, 0, 2, false));

        let mut dsp = RealtimeDspPipeline::new(48_000, &cfg);
        assert_eq!(dsp.output_rate(), 768_000);
        assert_eq!(dsp.factor, 16);

        let n_in = 1024;
        let mut in_l = Vec::with_capacity(n_in);
        let mut in_r = Vec::with_capacity(n_in);
        for i in 0..n_in {
            let phase = 2.0 * PI * 1000.0 * (i as f64) / 48_000.0;
            in_l.push(0.4 * phase.sin());
            in_r.push(0.4 * phase.cos());
        }

        let mut out_bytes = Vec::new();
        dsp.process_to_pcm32_into(&in_l, &in_r, 1.0, &mut out_bytes);
        assert_eq!(out_bytes.len(), n_in * 16 * 8);

        let mut non_zero = 0usize;
        for frame in out_bytes.chunks_exact(8) {
            let l = i32::from_le_bytes(frame[0..4].try_into().unwrap());
            let r = i32::from_le_bytes(frame[4..8].try_into().unwrap());
            if l != 0 || r != 0 {
                non_zero += 1;
            }
        }
        assert!(non_zero > n_in * 12, "expected populated 768k 32-bit stereo frames, got {}", non_zero);
    }
}
