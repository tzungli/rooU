use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};

use crate::dither::DitherType;
use crate::dsd::{get_dsd_rate, DsdModulator};
use crate::fir::{
    build_fir_phases, build_gauss_filter, polyphase_dot_product, FirFilter, PolyphaseBank,
};
use crate::registry::REGISTRY;

const DSD_LEAD_PAD: usize = 8;
const DSD_TAIL_PAD: usize = 10;

fn default_dsd_order() -> u8 {
    5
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
    pub ai_restore_enabled: bool,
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
            ai_restore_enabled: false,
        }
    }
}

/// Stateful 4-point Catmull-Rom cubic Hermite resampler for continuous stereo `f64` chunks.
pub struct StreamingHermiteResampler {
    in_rate: u32,
    out_rate: u32,
    base_step: f64,
    step: f64,
    pos: f64,
    allow_fractional_at_unity: bool,
    hist_l: Vec<f64>,
    hist_r: Vec<f64>,
}

impl StreamingHermiteResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let ir = in_rate.max(8000);
        let or = out_rate.max(8000);
        let base_step = ir as f64 / or as f64;
        Self {
            in_rate: ir,
            out_rate: or,
            base_step,
            step: base_step,
            pos: 1.0,
            allow_fractional_at_unity: false,
            hist_l: vec![0.0, 0.0, 0.0],
            hist_r: vec![0.0, 0.0, 0.0],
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
        self.pos = 1.0;
        self.step = self.base_step;
        self.hist_l.resize(3, 0.0);
        self.hist_l.fill(0.0);
        self.hist_r.resize(3, 0.0);
        self.hist_r.fill(0.0);
    }

    #[inline(always)]
    fn hermite4(y0: f64, y1: f64, y2: f64, y3: f64, mu: f64) -> f64 {
        let mu2 = mu * mu;
        let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
        let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let a2 = -0.5 * y0 + 0.5 * y2;
        let a3 = y1;
        ((a0 * mu + a1) * mu2) + (a2 * mu + a3)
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

        let len = self.hist_l.len();
        while self.pos + 2.0 < len as f64 {
            let idx = self.pos.floor() as usize;
            let mu = self.pos - idx as f64;
            let sl = Self::hermite4(
                self.hist_l[idx - 1],
                self.hist_l[idx],
                self.hist_l[idx + 1],
                self.hist_l[idx + 2],
                mu,
            );
            let sr = Self::hermite4(
                self.hist_r[idx - 1],
                self.hist_r[idx],
                self.hist_r[idx + 1],
                self.hist_r[idx + 2],
                mu,
            );
            out_l.push(sl);
            out_r.push(sr);
            self.pos += self.step;
        }

        let consumed = (self.pos.floor() as usize).saturating_sub(1);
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
        "gauss-long" | "poly-sinc-gauss-long" => "gauss-long",
        // poly-ext3 has 4097 input taps per sample; map to 1281-tap poly-ext2 in real-time mode.
        "poly-ext2" | "hqp-ps-ext2" | "poly-ext3" | "poly-sinc-ext3" | "hqp-ps-ext3"
        | "sinc-m" | "hqp-sinc-m" | "sinc-l" | "hqp-sinc-l" => "poly-ext2",
        "gauss" | "" => "gauss",
        s if s.contains("ext3") || s.contains("ext2") || s.contains("sinc-m") || s.contains("sinc-l") => "poly-ext2",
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
    pre_resampler: Option<StreamingHermiteResampler>,
    drift_resampler: Option<StreamingHermiteResampler>,
    drift_ppm: f64,
    ai_restorer: Option<crate::ai_restore::AiAudioRestorer>,
    scratch_ai_l: Vec<f64>,
    scratch_ai_r: Vec<f64>,
    bank: Option<WorkerBank>,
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
    /// Compute `(output_rate, dsd_rate, stage1_factor, need_pre_resample)` for a given input rate.
    pub fn compute_rates(input_rate: u32, cfg: &RealtimeDspConfig) -> (u32, u32, usize, bool) {
        let base_in = input_rate.max(8000);
        let dsd_rate = if cfg.enabled && !cfg.dsd_mode.trim().is_empty() {
            get_dsd_rate(cfg.dsd_mode.trim())
        } else {
            0
        };
        if dsd_rate > 0 {
            let direct_factor = if 352_800 % base_in == 0 {
                352_800 / base_in
            } else {
                0
            };
            if matches!(direct_factor, 1 | 2 | 4 | 8) {
                return (352_800, dsd_rate, direct_factor as usize, false);
            }
            return (352_800, dsd_rate, 8, true);
        }

        if !cfg.enabled || cfg.target_rate <= base_in {
            return (base_in, 0, 1, false);
        }

        let target = cfg.target_rate.min(384_000);
        let raw_factor = ((target as f64) / (base_in as f64)).round() as u32;
        let candidates = [8u32, 4, 2, 1];
        let mut chosen = 1u32;
        for f in candidates {
            if raw_factor >= f && base_in.saturating_mul(f) <= 384_000 {
                chosen = f;
                break;
            }
        }
        (base_in.saturating_mul(chosen), 0, chosen as usize, false)
    }

    pub fn new(input_rate: u32, cfg: &RealtimeDspConfig) -> Self {
        let base_in = input_rate.max(8000);
        let (output_rate, dsd_rate, factor, need_pre_resample) = Self::compute_rates(base_in, cfg);
        let headroom_gain = if cfg.enabled {
            10.0f64.powf(cfg.headroom_db.clamp(-12.0, 0.0) / 20.0)
        } else {
            1.0
        };

        let pre_resampler = if need_pre_resample {
            Some(StreamingHermiteResampler::new(base_in, 44_100))
        } else {
            None
        };
        let stage1_in_rate = if need_pre_resample { 44_100 } else { base_in };

        let (dsd_mod, dsd_stage2_ratio, dsd_samples_per_block, s1_buf_l, s1_buf_r) = if dsd_rate > 0 {
            let mut m = DsdModulator::new(cfg.dsd_order, &cfg.filter_name, DitherType::Tpdf, None);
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

        let ai_restorer = if cfg.ai_restore_enabled {
            crate::ai_restore::AiAudioRestorer::new(base_in)
        } else {
            None
        };

        if factor <= 1 {
            return Self {
                factor: 1,
                input_rate: base_in,
                output_rate,
                dsd_rate,
                headroom_gain,
                pre_resampler,
                drift_resampler: None,
                drift_ppm: 0.0,
                ai_restorer,
                scratch_ai_l: Vec::new(),
                scratch_ai_r: Vec::new(),
                bank: None,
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
                scratch_s1_l: Vec::with_capacity(2048),
                scratch_s1_r: Vec::with_capacity(2048),
                scratch_worker_out_l: Vec::new(),
                stereo_worker: None,
            };
        }

        let fs_out = output_rate as f64;
        let fs_in = stage1_in_rate as f64;
        let (bank, max_taps) = get_or_build_realtime_bank(fs_out, fs_in, &cfg.filter_name)
            .map(|(b, t)| (Some(b), t))
            .unwrap_or((None, 0));

        Self {
            factor,
            input_rate: base_in,
            output_rate,
            dsd_rate,
            headroom_gain,
            pre_resampler,
            drift_resampler: None,
            drift_ppm: 0.0,
            ai_restorer,
            scratch_ai_l: Vec::new(),
            scratch_ai_r: Vec::new(),
            bank,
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
            scratch_s1_l: Vec::with_capacity(if dsd_rate == 0 { 4096 } else { 0 }),
            scratch_s1_r: Vec::with_capacity(if dsd_rate == 0 { 4096 } else { 0 }),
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

    pub fn headroom_gain(&self) -> f64 {
        self.headroom_gain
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
        if let Some(pre) = self.pre_resampler.as_mut() {
            pre.set_step_trim(trim);
            return;
        }
        if let Some(drift) = self.drift_resampler.as_mut() {
            drift.set_step_trim(trim);
        } else if clamped.abs() >= 5.0 {
            let mut drift = StreamingHermiteResampler::new_drift_compensator(self.input_rate);
            drift.set_step_trim(trim);
            self.drift_resampler = Some(drift);
        }
    }

    pub fn reset(&mut self) {
        self.hist_l.fill(0.0);
        self.hist_r.fill(0.0);
        self.drift_ppm = 0.0;
        if let Some(pre) = self.pre_resampler.as_mut() {
            pre.reset();
        }
        if let Some(drift) = self.drift_resampler.as_mut() {
            drift.reset();
        }
        if let Some(ai) = self.ai_restorer.as_mut() {
            ai.reset();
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
        let (ai_l, ai_r): (&[f64], &[f64]) = if let Some(ai) = self.ai_restorer.as_mut() {
            self.scratch_ai_l.clear();
            self.scratch_ai_r.clear();
            ai.process(&in_l[..n], &in_r[..n], &mut self.scratch_ai_l, &mut self.scratch_ai_r);
            if self.scratch_ai_l.is_empty() {
                return false;
            }
            (&self.scratch_ai_l, &self.scratch_ai_r)
        } else {
            (&in_l[..n], &in_r[..n])
        };

        let resampler = self.pre_resampler.as_mut().or(self.drift_resampler.as_mut());
        let (stage_l, stage_r): (&[f64], &[f64]) = if let Some(r) = resampler {
            self.scratch_pre_l.clear();
            self.scratch_pre_r.clear();
            r.process(ai_l, ai_r, &mut self.scratch_pre_l, &mut self.scratch_pre_r);
            if self.scratch_pre_l.is_empty() {
                return false;
            }
            (&self.scratch_pre_l, &self.scratch_pre_r)
        } else {
            (ai_l, ai_r)
        };

        let (out_l, out_r) = if into_dsd_buf {
            (&mut self.s1_buf_l, &mut self.s1_buf_r)
        } else {
            self.scratch_s1_l.clear();
            self.scratch_s1_r.clear();
            (&mut self.scratch_s1_l, &mut self.scratch_s1_r)
        };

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
        if !self.run_stage1(&in_l[..n], &in_r[..n], total_gain, true) {
            return;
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

    /// Upsample stereo `f64` input frames and pack into `out_bytes` (`out_bytes` is cleared first).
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

        out_bytes.reserve(self.scratch_s1_l.len() * 6);
        for i in 0..self.scratch_s1_l.len() {
            push_pcm24_sample(out_bytes, self.scratch_s1_l[i]);
            push_pcm24_sample(out_bytes, self.scratch_s1_r[i]);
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
            ai_restore_enabled: false,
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
            ai_restore_enabled: false,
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
            ai_restore_enabled: false,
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
            ai_restore_enabled: false,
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
        assert_eq!(resolve_realtime_filter_id("gauss-long"), "gauss-long");
        assert_eq!(resolve_realtime_filter_id("poly-sinc-gauss-long"), "gauss-long");
        assert_eq!(resolve_realtime_filter_id("poly-ext3"), "poly-ext2");
        assert_eq!(resolve_realtime_filter_id("sinc-l"), "poly-ext2");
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
            ai_restore_enabled: false,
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
            ai_restore_enabled: false,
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
            ai_restore_enabled: true,
        };
        let mut dsp = RealtimeDspPipeline::new(44_100, &cfg);
        assert_eq!(dsp.output_rate(), 176_400);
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
}
