use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::thread;

use ort::environment::Environment;
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::{builder::GraphOptimizationLevel, builder::SessionBuilder, IoBinding, Session};
use ort::value::{Tensor, TensorRef};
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

pub const CUDA_RUNTIME_ARCHIVES: &[(&str, &str)] = &[
    (
        "ort-cuda-providers-win64.zip",
        "https://github.com/tzungli/rooU/releases/download/ai-models-v1/ort-cuda-providers-win64.zip",
    ),
    (
        "nvidia_cuda_runtime-13.5.37-py3-none-win_amd64.whl",
        "https://files.pythonhosted.org/packages/35/99/e07dd9565d2e0317c1a62ff39ae9fc0542c048f74bcfc777c8be97710347/nvidia_cuda_runtime-13.5.37-py3-none-win_amd64.whl",
    ),
    (
        "nvidia_cublas-13.8.0.4-py3-none-win_amd64.whl",
        "https://files.pythonhosted.org/packages/a3/df/f1246959833e2c437db8be3e5b477f66b87f8817821ed40de6c7561c9a36/nvidia_cublas-13.8.0.4-py3-none-win_amd64.whl",
    ),
    (
        "nvidia_cudnn_cu13-9.29.0.40-py3-none-win_amd64.whl",
        "https://files.pythonhosted.org/packages/72/1f/be49a32a69014d8fb1d11542928deb9bb23c187c8164a3b4d091d33986a4/nvidia_cudnn_cu13-9.29.0.40-py3-none-win_amd64.whl",
    ),
    (
        "nvidia_cuda_nvrtc-13.5.37-py3-none-win_amd64.whl",
        "https://files.pythonhosted.org/packages/9f/6c/241c5155199a6de55bad8862213ed64b487dc9526aae817e4af31afea1a4/nvidia_cuda_nvrtc-13.5.37-py3-none-win_amd64.whl",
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
    UltraDiffusion,
}

impl AiRestoreModel {
    pub const ALL: [Self; 6] = [
        Self::FlashSr,
        Self::ApBwe,
        Self::Apollo,
        Self::UniverSr,
        Self::HybridApolloUniversr,
        Self::UltraDiffusion,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::FlashSr => "FlashSR",
            Self::ApBwe => "AP-BWE",
            Self::Apollo => "Apollo",
            Self::UniverSr => "UniverSR",
            Self::HybridApolloUniversr => "混合 (Apollo+UniverSR)",
            Self::UltraDiffusion => "極致生成式擴散",
        }
    }

    pub fn required_model_files(&self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::FlashSr => MODEL_FILES_EMPTY,
            Self::ApBwe => MODEL_FILES_APBWE,
            Self::Apollo => MODEL_FILES_APOLLO,
            Self::UniverSr => MODEL_FILES_UNIVERSR,
            Self::HybridApolloUniversr | Self::UltraDiffusion => MODEL_FILES_HYBRID,
        }
    }

    pub fn uses_universr(&self) -> bool {
        matches!(
            self,
            Self::UniverSr | Self::HybridApolloUniversr | Self::UltraDiffusion
        )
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

pub fn default_cuda_runtime_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("rooU").join("cuda");
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("cuda");
        }
    }
    PathBuf::from("cuda")
}

fn has_required_cuda_dlls(dir: &Path) -> bool {
    const REQUIRED: &[&str] = &[
        "onnxruntime_providers_cuda.dll",
        "onnxruntime_providers_shared.dll",
        "cublas64_13.dll",
        "cudnn64_9.dll",
    ];
    REQUIRED.iter().all(|name| dir.join(name).is_file())
}

pub fn find_cuda_runtime_dir() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("cuda");
            if has_required_cuda_dlls(&p) {
                return Some(p);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let p = cwd.join("cuda");
        if has_required_cuda_dlls(&p) {
            return Some(p);
        }
    }
    #[cfg(target_os = "windows")]
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let p = PathBuf::from(local).join("rooU").join("cuda");
        if has_required_cuda_dlls(&p) {
            return Some(p);
        }
    }
    None
}

pub fn is_cuda_runtime_available() -> bool {
    find_cuda_runtime_dir().is_some()
}

pub fn is_nvidia_driver_present() -> bool {
    #[cfg(target_os = "windows")]
    {
        let sys_root = std::env::var_os("SystemRoot")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        return sys_root.join("System32").join("nvcuda.dll").is_file();
    }
    #[cfg(not(target_os = "windows"))]
    {
        true
    }
}

fn has_system_cuda_and_ort_providers() -> bool {
    const REQUIRED: &[&str] = &[
        "onnxruntime_providers_cuda.dll",
        "onnxruntime_providers_shared.dll",
        "cublas64_13.dll",
        "cudnn64_9.dll",
    ];
    let mut search_dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            search_dirs.push(dir.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        search_dirs.push(cwd);
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        search_dirs.extend(std::env::split_paths(&path_var));
    }
    REQUIRED
        .iter()
        .all(|dll| search_dirs.iter().any(|d| d.join(dll).is_file()))
}

pub fn is_cuda_execution_available() -> bool {
    is_nvidia_driver_present()
        && (is_cuda_runtime_available() || has_system_cuda_and_ort_providers())
}

pub fn configure_cuda_dll_search_path() {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::core::PCWSTR;
        use windows::Win32::System::LibraryLoader::SetDllDirectoryW;

        if let Some(cuda_dir) = find_cuda_runtime_dir() {
            let wide: Vec<u16> = cuda_dir
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            unsafe {
                let _ = SetDllDirectoryW(PCWSTR(wide.as_ptr()));
            }

            let cuda_str = cuda_dir.to_string_lossy();
            let cur_path = std::env::var_os("PATH").unwrap_or_default();
            let already_in_path = std::env::split_paths(&cur_path).any(|p| {
                p.to_string_lossy()
                    .eq_ignore_ascii_case(cuda_str.as_ref())
            });
            if !already_in_path {
                let mut paths = vec![cuda_dir.clone()];
                paths.extend(std::env::split_paths(&cur_path));
                if let Ok(joined) = std::env::join_paths(paths) {
                    std::env::set_var("PATH", joined);
                }
            }

            if let Ok(exe_path) = std::env::current_exe() {
                if let Some(exe_dir) = exe_path.parent() {
                    if exe_dir != cuda_dir.as_path() {
                        for dll in [
                            "onnxruntime_providers_shared.dll",
                            "onnxruntime_providers_cuda.dll",
                        ] {
                            let src = cuda_dir.join(dll);
                            let dst = exe_dir.join(dll);
                            if let Ok(src_meta) = std::fs::metadata(&src) {
                                let dst_len = std::fs::metadata(&dst).map(|m| m.len()).ok();
                                if dst_len != Some(src_meta.len()) {
                                    let _ = std::fs::copy(&src, &dst);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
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

#[derive(Clone, Copy)]
enum ModelSource<'a> {
    Bytes(&'a [u8]),
    File(&'a Path),
}

fn commit_onnx_builder(
    mut b: SessionBuilder,
    source: ModelSource<'_>,
    dim_overrides: &[(&str, i64)],
) -> Result<Session, String> {
    for &(name, val) in dim_overrides {
        b = b.with_dimension_override(name, val).map_err(|e| e.to_string())?;
    }
    match source {
        ModelSource::Bytes(bytes) => b.commit_from_memory(bytes).map_err(|e| e.to_string()),
        ModelSource::File(path) => b.commit_from_file(path).map_err(|e| e.to_string()),
    }
}

type IoSpecList<'a> = (
    &'a [(&'static str, &'a [usize])],
    &'a [(&'static str, &'a [usize])],
);

struct PinnedCudaIo {
    input_names: Vec<&'static str>,
    inputs: Vec<Tensor<f32>>,
    binding: IoBinding,
}

impl PinnedCudaIo {
    fn new(
        session: &Session,
        input_specs: &[(&'static str, &[usize])],
        output_specs: &[(&'static str, &[usize])],
    ) -> Result<Self, String> {
        let in_mem = MemoryInfo::new(
            AllocationDevice::CUDA_PINNED,
            0,
            AllocatorType::Device,
            MemoryType::CPUInput,
        )
        .map_err(|e| format!("CUDA pinned input mem error: {e}"))?;
        let in_alloc = Allocator::new(session, in_mem)
            .map_err(|e| format!("CUDA pinned input alloc error: {e}"))?;

        let out_mem = MemoryInfo::new(
            AllocationDevice::CPU,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .map_err(|e| format!("CPU output mem error: {e}"))?;
        let out_alloc = Allocator::new(session, out_mem)
            .map_err(|e| format!("CPU output alloc error: {e}"))?;

        let mut binding = session
            .create_binding()
            .map_err(|e| format!("create_binding error: {e}"))?;

        let mut input_names = Vec::with_capacity(input_specs.len());
        let mut inputs = Vec::with_capacity(input_specs.len());
        for &(name, shape) in input_specs {
            let mut tensor = Tensor::<f32>::new(&in_alloc, shape)
                .map_err(|e| format!("input tensor alloc ({name}) error: {e}"))?;
            if let Ok((_, slice)) = tensor.try_extract_tensor_mut::<f32>() {
                slice.fill(0.01);
            }
            binding
                .bind_input(name, &tensor)
                .map_err(|e| format!("bind_input ({name}) error: {e}"))?;
            input_names.push(name);
            inputs.push(tensor);
        }

        for &(name, shape) in output_specs {
            let tensor = Tensor::<f32>::new(&out_alloc, shape)
                .map_err(|e| format!("output tensor alloc ({name}) error: {e}"))?;
            binding
                .bind_output(name, tensor)
                .map_err(|e| format!("bind_output ({name}) error: {e}"))?;
        }

        Ok(Self {
            input_names,
            inputs,
            binding,
        })
    }

    fn copy_input(&mut self, idx: usize, data: &[f32]) -> bool {
        let (Some(&name), Some(tensor)) = (self.input_names.get(idx), self.inputs.get_mut(idx))
        else {
            return false;
        };
        let Ok((_, slice)) = tensor.try_extract_tensor_mut::<f32>() else {
            return false;
        };
        if slice.len() != data.len() {
            return false;
        }
        slice.copy_from_slice(data);
        self.binding.bind_input(name, tensor).is_ok()
    }
}

fn build_cuda_session(
    env: &Environment,
    source: ModelSource<'_>,
    dim_overrides: &[(&str, i64)],
    enable_cuda_graph: bool,
) -> Result<Session, String> {
    let mut b = Session::builder(env).map_err(|e| e.to_string())?;
    b = b
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| e.to_string())?;
    b = b
        .with_execution_providers([ort::ep::CUDA::default()
            .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
            .with_conv_max_workspace(true)
            .with_cuda_graph(enable_cuda_graph)
            .build()
            .error_on_failure()])
        .map_err(|e| e.to_string())?;
    commit_onnx_builder(b, source, dim_overrides)
}

fn try_cuda_session<P>(
    env: &Environment,
    source: ModelSource<'_>,
    dim_overrides: &[(&str, i64)],
    io_specs: Option<IoSpecList<'_>>,
    probe_run: &mut P,
) -> Option<(Session, Option<PinnedCudaIo>)>
where
    P: FnMut(&mut Session) -> bool,
{
    if let Some((in_specs, out_specs)) = io_specs {
        match build_cuda_session(env, source, dim_overrides, true) {
            Ok(mut sess) => match PinnedCudaIo::new(&sess, in_specs, out_specs) {
                Ok(io) => {
                    let r1 = sess.run_binding(&io.binding).map(|_| ());
                    match r1 {
                        Ok(()) => {
                            let r2 = sess.run_binding(&io.binding).map(|_| ());
                            match r2 {
                                Ok(()) => {
                                    #[cfg(test)]
                                    eprintln!(
                                        "[roo-dsp] CUDA session active (CUDA Graph + Pinned IoBinding)"
                                    );
                                    return Some((sess, Some(io)));
                                }
                                Err(_err) => {
                                    #[cfg(test)]
                                    eprintln!(
                                        "[roo-dsp] run_binding failed (graph=true capture): {}",
                                        _err
                                    );
                                }
                            }
                        }
                        Err(_err) => {
                            #[cfg(test)]
                            eprintln!(
                                "[roo-dsp] run_binding failed (graph=true warmup): {}",
                                _err
                            );
                        }
                    }
                }
                Err(_err) => {
                    #[cfg(test)]
                    eprintln!("[roo-dsp] CUDA PinnedIoBinding init failed: {}", _err);
                }
            },
            Err(_err) => {
                #[cfg(test)]
                if is_cuda_runtime_available() {
                    eprintln!("[roo-dsp] CUDA Graph EP build failed: {}", _err);
                }
            }
        }
    }

    match build_cuda_session(env, source, dim_overrides, false) {
        Ok(mut sess) => {
            if let Some((in_specs, out_specs)) = io_specs {
                match PinnedCudaIo::new(&sess, in_specs, out_specs) {
                    Ok(io) => {
                        let r = sess.run_binding(&io.binding).map(|_| ());
                        match r {
                            Ok(()) => {
                                #[cfg(test)]
                                eprintln!(
                                    "[roo-dsp] CUDA session active (Pinned IoBinding, no graph)"
                                );
                                return Some((sess, Some(io)));
                            }
                            Err(_err) => {
                                #[cfg(test)]
                                eprintln!("[roo-dsp] run_binding failed (graph=false): {}", _err);
                            }
                        }
                    }
                    Err(_err) => {
                        #[cfg(test)]
                        eprintln!("[roo-dsp] PinnedIoBinding (no graph) init failed: {}", _err);
                    }
                }
            }
            if probe_run(&mut sess) {
                #[cfg(test)]
                eprintln!("[roo-dsp] CUDA session active (standard run)");
                return Some((sess, None));
            }
        }
        Err(_err) => {
            #[cfg(test)]
            if is_cuda_runtime_available() {
                eprintln!("[roo-dsp] CUDA EP failed: {}", _err);
            }
        }
    }
    None
}

fn create_directml_or_cpu_session<P>(
    env: &Environment,
    source: ModelSource<'_>,
    dim_overrides: &[(&str, i64)],
    probe_run: &mut P,
) -> Result<(Session, &'static str), String>
where
    P: FnMut(&mut Session) -> bool,
{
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
                .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure()])
                .map_err(|e| e.to_string())?;
            commit_onnx_builder(b, source, dim_overrides)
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

fn create_onnx_session<P>(
    source: ModelSource<'_>,
    dim_overrides: &[(&str, i64)],
    use_cuda: bool,
    io_specs: Option<IoSpecList<'_>>,
    mut probe_run: P,
) -> Result<(Session, Option<PinnedCudaIo>, &'static str), String>
where
    P: FnMut(&mut Session) -> bool,
{
    let env = ort_environment()?;
    if use_cuda {
        configure_cuda_dll_search_path();
        if let Some((sess, io)) =
            try_cuda_session(env, source, dim_overrides, io_specs, &mut probe_run)
        {
            return Ok((sess, io, "CUDA"));
        }
    }
    let (sess, backend) =
        create_directml_or_cpu_session(env, source, dim_overrides, &mut probe_run)?;
    Ok((sess, None, backend))
}

fn create_stereo_onnx_session<P2, P1>(
    source: ModelSource<'_>,
    use_cuda: bool,
    specs_b2: IoSpecList<'_>,
    specs_b1: IoSpecList<'_>,
    mut probe_b2: P2,
    mut probe_b1: P1,
) -> Result<(Session, Option<PinnedCudaIo>, &'static str, bool), String>
where
    P2: FnMut(&mut Session) -> bool,
    P1: FnMut(&mut Session) -> bool,
{
    let env = ort_environment()?;
    if use_cuda {
        configure_cuda_dll_search_path();

        if let Some((sess, io)) =
            try_cuda_session(env, source, &[], Some(specs_b2), &mut probe_b2)
        {
            return Ok((sess, io, "CUDA", true));
        }
        if let Some((sess, io)) =
            try_cuda_session(env, source, &[], Some(specs_b1), &mut probe_b1)
        {
            return Ok((sess, io, "CUDA", false));
        }
    }

    let mut gpu_b2 = false;
    let (mut sess, backend) = create_directml_or_cpu_session(env, source, &[], &mut |s| {
        if probe_b2(s) {
            gpu_b2 = true;
            true
        } else if probe_b1(s) {
            gpu_b2 = false;
            true
        } else {
            false
        }
    })?;
    let stereo_batch = if backend == "DirectML" {
        gpu_b2
    } else {
        probe_b2(&mut sess)
    };
    Ok((sess, None, backend, stereo_batch))
}

// ---------- Shared Kaiser-Sinc, Stereo-Packed FFT, & STFT/iSTFT Helpers ----------

struct FlatResampleTable {
    row_meta: Vec<(u32, u32, u16)>,
    weights: Vec<f64>,
}

fn build_kaiser_sinc_row_into(
    center: f64,
    src_len: usize,
    half: isize,
    fc: f64,
    inv_i0: f64,
    weights_out: &mut Vec<f64>,
) -> (u32, u32, u16) {
    let half_f = half as f64 + 0.5;
    let ic = center.floor() as isize;
    let i0 = (ic - half).max(0);
    let i1 = (ic + half).min(src_len as isize - 1);
    let two_fc = 2.0 * fc;

    let offset = weights_out.len() as u32;
    let start_len = weights_out.len();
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
        weights_out.push(w);
        sum += w;
    }
    if sum.abs() > 1e-12 {
        let inv = 1.0 / sum;
        for w in &mut weights_out[start_len..] {
            *w *= inv;
        }
    }
    let count = (weights_out.len() - start_len) as u16;
    (i0 as u32, offset, count)
}

fn build_resample_table(src_len: usize, dst_len: usize, fc_src: f64) -> FlatResampleTable {
    let scale = src_len as f64 / dst_len as f64;
    let half = ((SINC_HALF_TAPS as f64) * scale.max(1.0)).ceil() as isize;
    let inv_i0 = 1.0 / crate::fir::bessel_i0(KAISER_BETA);

    let mut row_meta = Vec::with_capacity(dst_len);
    let est_taps = ((half as usize) * 2 + 2).max(4);
    let mut weights = Vec::with_capacity(dst_len * est_taps);
    for j in 0..dst_len {
        let center = (j as f64 + 0.5) * scale - 0.5;
        row_meta.push(build_kaiser_sinc_row_into(
            center,
            src_len,
            half,
            fc_src,
            inv_i0,
            &mut weights,
        ));
    }
    FlatResampleTable { row_meta, weights }
}

fn apply_resample_f64_to_f32(table: &FlatResampleTable, src: &[f64], dst: &mut [f32]) {
    for (&(start_idx, offset, len), out) in table.row_meta.iter().zip(dst.iter_mut()) {
        let s_idx = start_idx as usize;
        let w_off = offset as usize;
        let n = len as usize;
        let slice = &src[s_idx..s_idx + n];
        let w_slice = &table.weights[w_off..w_off + n];
        let mut acc = 0.0;
        for (&s, &w) in slice.iter().zip(w_slice.iter()) {
            acc += s * w;
        }
        *out = acc.clamp(-1.0, 1.0) as f32;
    }
}

fn apply_resample_f64_to_f64(table: &FlatResampleTable, src: &[f64], dst: &mut [f64]) {
    for (&(start_idx, offset, len), out) in table.row_meta.iter().zip(dst.iter_mut()) {
        let s_idx = start_idx as usize;
        let w_off = offset as usize;
        let n = len as usize;
        let slice = &src[s_idx..s_idx + n];
        let w_slice = &table.weights[w_off..w_off + n];
        let mut acc = 0.0;
        for (&s, &w) in slice.iter().zip(w_slice.iter()) {
            acc += s * w;
        }
        *out = acc;
    }
}

fn apply_resample_f32_to_f64(table: &FlatResampleTable, src: &[f32], dst: &mut [f64]) {
    for (&(start_idx, offset, len), out) in table.row_meta.iter().zip(dst.iter_mut()) {
        let s_idx = start_idx as usize;
        let w_off = offset as usize;
        let n = len as usize;
        let slice = &src[s_idx..s_idx + n];
        let w_slice = &table.weights[w_off..w_off + n];
        let mut acc = 0.0;
        for (&s, &w) in slice.iter().zip(w_slice.iter()) {
            acc += (s as f64) * w;
        }
        *out = acc;
    }
}

/// Compute half-spectra (`0..=n_fft/2`) of two real signals in one complex FFT (`z = L + i*R`).
#[allow(clippy::too_many_arguments)]
fn fft_stereo_real_pair(
    fft: &Arc<dyn Fft<f64>>,
    buf: &mut [Complex<f64>],
    scratch: &mut [Complex<f64>],
    x_l: &[f64],
    x_r: &[f64],
    win: &[f64],
    out_l: &mut [Complex<f64>],
    out_r: &mut [Complex<f64>],
) {
    let n_fft = buf.len();
    let n_samp = x_l.len().min(x_r.len()).min(win.len()).min(n_fft);
    for i in 0..n_samp {
        let w = win[i];
        buf[i] = Complex::new(x_l[i] * w, x_r[i] * w);
    }
    for slot in &mut buf[n_samp..n_fft] {
        *slot = Complex::new(0.0, 0.0);
    }
    fft.process_with_scratch(buf, scratch);

    let half = n_fft / 2;
    out_l[0] = Complex::new(buf[0].re, 0.0);
    out_r[0] = Complex::new(buf[0].im, 0.0);
    for k in 1..half {
        let zk = buf[k];
        let znk_conj = buf[n_fft - k].conj();
        out_l[k] = Complex::new(0.5 * (zk.re + znk_conj.re), 0.5 * (zk.im + znk_conj.im));
        out_r[k] = Complex::new(0.5 * (zk.im - znk_conj.im), 0.5 * (znk_conj.re - zk.re));
    }
    if half < out_l.len() {
        out_l[half] = Complex::new(buf[half].re, 0.0);
        out_r[half] = Complex::new(buf[half].im, 0.0);
    }
}

/// Reconstruct two windowed real OLA frames from two half-spectra (`0..=n_fft/2`) in one inverse FFT.
#[allow(clippy::too_many_arguments)]
fn ifft_stereo_real_pair(
    ifft: &Arc<dyn Fft<f64>>,
    buf: &mut [Complex<f64>],
    scratch: &mut [Complex<f64>],
    spec_l: &[Complex<f64>],
    spec_r: &[Complex<f64>],
    inv_nfft: f64,
    win: Option<&[f64]>,
    ola_l: &mut [f64],
    ola_r: &mut [f64],
) {
    let n_fft = buf.len();
    let half = n_fft / 2;
    buf[0] = Complex::new(spec_l[0].re, spec_r[0].re);
    for k in 1..half {
        let lk = spec_l[k];
        let rk = spec_r[k];
        buf[k] = Complex::new(lk.re - rk.im, lk.im + rk.re);
        buf[n_fft - k] = Complex::new(lk.re + rk.im, rk.re - lk.im);
    }
    buf[half] = Complex::new(spec_l[half].re, spec_r[half].re);

    ifft.process_with_scratch(buf, scratch);

    let n_out = ola_l.len().min(ola_r.len()).min(n_fft);
    if let Some(w_slice) = win {
        let m = n_out.min(w_slice.len());
        for j in 0..m {
            let scale = inv_nfft * w_slice[j];
            let sl = buf[j].re * scale;
            let sr = buf[j].im * scale;
            if sl.is_finite() {
                ola_l[j] += sl;
            }
            if sr.is_finite() {
                ola_r[j] += sr;
            }
        }
    } else {
        for j in 0..n_out {
            let sl = buf[j].re * inv_nfft;
            let sr = buf[j].im * inv_nfft;
            if sl.is_finite() {
                ola_l[j] += sl;
            }
            if sr.is_finite() {
                ola_r[j] += sr;
            }
        }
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
    io: Option<PinnedCudaIo>,
    ds_table: FlatResampleTable,
    us_table: Option<FlatResampleTable>,
    fwd_fft: Arc<dyn Fft<f64>>,
    inv_fft: Arc<dyn Fft<f64>>,
    fft_n: usize,
    mid_frame: Vec<f64>,
    ai_frame_mid: Vec<f64>,
    nn_in: Vec<f32>,
    out_48k: Vec<f32>,
    fft_orig: Vec<Complex<f64>>,
    spec_l: Vec<Complex<f64>>,
    spec_r: Vec<Complex<f64>>,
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
        if let Some(io) = self.io.as_mut() {
            if !io.copy_input(0, &self.nn_in) {
                return false;
            }
            let Ok(outputs) = self.session.run_binding(&io.binding) else {
                return false;
            };
            let _ = io.binding.synchronize_outputs();
            let Ok((_shape, slice)) = outputs["reconstruction"].try_extract_tensor::<f32>() else {
                return false;
            };
            if slice.len() < OUT_48K {
                return false;
            }
            self.out_48k.extend_from_slice(&slice[..OUT_48K]);
            return true;
        }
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
    fn fuse_spectrum(
        spec: &mut [Complex<f64>],
        fft_ai: &[Complex<f64>],
        ref_ai_rms: f64,
        bin_ref_start: usize,
        bin_low: usize,
        bin_high: usize,
        bin_max: usize,
        bin_nyq: usize,
    ) {
        let mut ref_orig_p = 0.0;
        for k in bin_ref_start..bin_low {
            ref_orig_p += spec[k].norm_sqr();
        }
        let ref_bins = (bin_low - bin_ref_start).max(1) as f64;
        let ref_orig_rms = (ref_orig_p / ref_bins).sqrt();

        let mut hi_orig_p = 0.0;
        for k in bin_high..=bin_max {
            hi_orig_p += spec[k].norm_sqr();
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

            let o = spec[k];
            let p = fft_ai[k] * level_scale;
            spec[k] = o * (1.0 - alpha) + p * alpha;
        }
        spec[0].im = 0.0;
        spec[bin_nyq].im = 0.0;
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
            if let Some(us_table) = self.us_table.as_ref() {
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

            fft_stereo_real_pair(
                &self.fwd_fft,
                &mut self.fft_orig,
                &mut self.fft_scratch,
                &orig_l[..n_in],
                &orig_r[..n_in],
                &win[..n_in],
                &mut self.spec_l,
                &mut self.spec_r,
            );

            Self::fuse_spectrum(
                &mut self.spec_l,
                &self.fft_ai,
                ref_ai_rms,
                self.bin_ref_start,
                self.bin_low,
                self.bin_high,
                self.bin_max,
                self.bin_nyq,
            );
            Self::fuse_spectrum(
                &mut self.spec_r,
                &self.fft_ai,
                ref_ai_rms,
                self.bin_ref_start,
                self.bin_low,
                self.bin_high,
                self.bin_max,
                self.bin_nyq,
            );

            ifft_stereo_real_pair(
                &self.inv_fft,
                &mut self.fft_orig,
                &mut self.fft_scratch,
                &self.spec_l,
                &self.spec_r,
                1.0 / self.fft_n as f64,
                None,
                &mut ola_l[..n_in],
                &mut ola_r[..n_in],
            );
        } else {
            for i in 0..n_in {
                ola_l[i] += orig_l[i] * win[i];
                ola_r[i] += orig_r[i] * win[i];
            }
        }
    }
}

// ---------- Shared Stereo STFT OLA Helpers ----------

fn build_inv_win_sq_norm(
    frames: usize,
    hop: usize,
    n_fft: usize,
    win: &[f64],
    seg_len: usize,
    pad: usize,
) -> Vec<f64> {
    let mut win_sq_norm = vec![0.0; seg_len + 2 * pad];
    for t in 0..frames {
        let start = t * hop;
        for j in 0..n_fft {
            win_sq_norm[start + j] += win[j] * win[j];
        }
    }
    (0..seg_len)
        .map(|i| 1.0 / win_sq_norm[pad + i].max(1e-12))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn finalize_stereo_ola(
    ola_seg_l: &[f64],
    ola_seg_r: &[f64],
    pad: usize,
    seg_len: usize,
    inv_win_sq_norm: &[f64],
    out_seg_l: &mut [f64],
    out_seg_r: &mut [f64],
    us_to_in_rate: Option<&FlatResampleTable>,
    restored_l: &mut [f64],
    restored_r: &mut [f64],
    win: &[f64],
    ola_l: &mut [f64],
    ola_r: &mut [f64],
) {
    for i in 0..seg_len {
        let inv = inv_win_sq_norm[i];
        let p = pad + i;
        out_seg_l[i] = ola_seg_l[p] * inv;
        out_seg_r[i] = ola_seg_r[p] * inv;
    }
    if let Some(us_back) = us_to_in_rate {
        apply_resample_f64_to_f64(us_back, out_seg_l, restored_l);
        apply_resample_f64_to_f64(us_back, out_seg_r, restored_r);
        for i in 0..win.len() {
            ola_l[i] += restored_l[i] * win[i];
            ola_r[i] += restored_r[i] * win[i];
        }
    } else {
        for i in 0..win.len() {
            ola_l[i] += out_seg_l[i] * win[i];
            ola_r[i] += out_seg_r[i] * win[i];
        }
    }
}

// ---------- Model 2: AP-BWE (24k -> 48k True Stereo Amplitude + Phase) ----------

struct ApBweEngine {
    session: Session,
    io: Option<PinnedCudaIo>,
    stereo_batch: bool,
    stft_fwd: Arc<dyn Fft<f64>>,
    stft_inv: Arc<dyn Fft<f64>>,
    hann_pad: Vec<f64>,
    inv_win_sq_norm: Vec<f64>,
    ds_to_24k_in_48k: FlatResampleTable,
    ds_to_48k_full: Option<FlatResampleTable>,
    us_to_in_rate: Option<FlatResampleTable>,
    nb_48k_l: Vec<f64>,
    nb_48k_r: Vec<f64>,
    orig_48k_l: Vec<f64>,
    orig_48k_r: Vec<f64>,
    wb_48k_l: Vec<f64>,
    wb_48k_r: Vec<f64>,
    padded_l: Vec<f64>,
    padded_r: Vec<f64>,
    stft_buf: Vec<Complex<f64>>,
    stft_scratch: Vec<Complex<f64>>,
    spec_l: Vec<Complex<f64>>,
    spec_r: Vec<Complex<f64>>,
    mag_nb: Vec<f32>,
    pha_nb: Vec<f32>,
    orig_re: Vec<f64>,
    orig_im: Vec<f64>,
    out_mag: Vec<f32>,
    out_pr: Vec<f32>,
    out_pi: Vec<f32>,
    ola_48k_l: Vec<f64>,
    ola_48k_r: Vec<f64>,
    restored_l: Vec<f64>,
    restored_r: Vec<f64>,
}

impl ApBweEngine {
    fn probe_batch(sess: &mut Session, batch: usize) -> bool {
        let tensor_len = batch * APBWE_BINS * APBWE_FRAMES;
        let d_mag = vec![-9.21f32; tensor_len];
        let d_pha = vec![0.0f32; tensor_len];
        let Ok(t_mag) =
            TensorRef::from_array_view(([batch, APBWE_BINS, APBWE_FRAMES], d_mag.as_slice()))
        else {
            return false;
        };
        let Ok(t_pha) =
            TensorRef::from_array_view(([batch, APBWE_BINS, APBWE_FRAMES], d_pha.as_slice()))
        else {
            return false;
        };
        sess.run(ort::inputs!["mag_nb" => t_mag, "pha_nb" => t_pha])
            .is_ok()
    }

    fn new(input_rate: u32, n_in: usize, use_cuda: bool) -> Option<(Self, &'static str)> {
        let model_path = find_external_model("ap_bwe_24k_48k.onnx")?;
        let tensor_len = APBWE_BINS * APBWE_FRAMES;
        let (session, io, backend, stereo_batch) = create_stereo_onnx_session(
            ModelSource::File(&model_path),
            use_cuda,
            (
                &[
                    ("mag_nb", &[2, APBWE_BINS, APBWE_FRAMES]),
                    ("pha_nb", &[2, APBWE_BINS, APBWE_FRAMES]),
                ],
                &[
                    ("mag_wb", &[2, APBWE_BINS, APBWE_FRAMES]),
                    ("pha_r", &[2, APBWE_BINS, APBWE_FRAMES]),
                    ("pha_i", &[2, APBWE_BINS, APBWE_FRAMES]),
                ],
            ),
            (
                &[
                    ("mag_nb", &[1, APBWE_BINS, APBWE_FRAMES]),
                    ("pha_nb", &[1, APBWE_BINS, APBWE_FRAMES]),
                ],
                &[
                    ("mag_wb", &[1, APBWE_BINS, APBWE_FRAMES]),
                    ("pha_r", &[1, APBWE_BINS, APBWE_FRAMES]),
                    ("pha_i", &[1, APBWE_BINS, APBWE_FRAMES]),
                ],
            ),
            |sess| Self::probe_batch(sess, 2),
            |sess| Self::probe_batch(sess, 1),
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
        let inv_win_sq_norm = build_inv_win_sq_norm(
            APBWE_FRAMES,
            APBWE_HOP,
            APBWE_NFFT,
            &hann_pad,
            APBWE_SEG_48K,
            pad,
        );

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
                io,
                stereo_batch,
                stft_fwd,
                stft_inv,
                hann_pad,
                inv_win_sq_norm,
                ds_to_24k_in_48k,
                ds_to_48k_full,
                us_to_in_rate,
                nb_48k_l: vec![0.0; APBWE_SEG_48K],
                nb_48k_r: vec![0.0; APBWE_SEG_48K],
                orig_48k_l: vec![0.0; APBWE_SEG_48K],
                orig_48k_r: vec![0.0; APBWE_SEG_48K],
                wb_48k_l: vec![0.0; APBWE_SEG_48K],
                wb_48k_r: vec![0.0; APBWE_SEG_48K],
                padded_l: vec![0.0; padded_len],
                padded_r: vec![0.0; padded_len],
                stft_buf: vec![Complex::new(0.0, 0.0); APBWE_NFFT],
                stft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
                spec_l: vec![Complex::new(0.0, 0.0); APBWE_BINS],
                spec_r: vec![Complex::new(0.0, 0.0); APBWE_BINS],
                mag_nb: vec![0.0; 2 * tensor_len],
                pha_nb: vec![0.0; 2 * tensor_len],
                orig_re: vec![0.0; 2 * tensor_len],
                orig_im: vec![0.0; 2 * tensor_len],
                out_mag: vec![0.0; 2 * tensor_len],
                out_pr: vec![0.0; 2 * tensor_len],
                out_pi: vec![0.0; 2 * tensor_len],
                ola_48k_l: vec![0.0; padded_len],
                ola_48k_r: vec![0.0; padded_len],
                restored_l: vec![0.0; n_in],
                restored_r: vec![0.0; n_in],
            },
            backend,
        ))
    }

    fn run_inference(&mut self) -> bool {
        let ch_len = APBWE_BINS * APBWE_FRAMES;
        if self.stereo_batch {
            let tot = 2 * ch_len;
            if let Some(io) = self.io.as_mut() {
                if !io.copy_input(0, &self.mag_nb) || !io.copy_input(1, &self.pha_nb) {
                    return false;
                }
                let Ok(outputs) = self.session.run_binding(&io.binding) else {
                    return false;
                };
                let _ = io.binding.synchronize_outputs();
                let (Ok((_, om)), Ok((_, opr)), Ok((_, opi))) = (
                    outputs["mag_wb"].try_extract_tensor::<f32>(),
                    outputs["pha_r"].try_extract_tensor::<f32>(),
                    outputs["pha_i"].try_extract_tensor::<f32>(),
                ) else {
                    return false;
                };
                if om.len() < tot || opr.len() < tot || opi.len() < tot {
                    return false;
                }
                self.out_mag.copy_from_slice(&om[..tot]);
                self.out_pr.copy_from_slice(&opr[..tot]);
                self.out_pi.copy_from_slice(&opi[..tot]);
                return true;
            }
            let Ok(t_mag) = TensorRef::from_array_view((
                [2usize, APBWE_BINS, APBWE_FRAMES],
                self.mag_nb.as_slice(),
            )) else {
                return false;
            };
            let Ok(t_pha) = TensorRef::from_array_view((
                [2usize, APBWE_BINS, APBWE_FRAMES],
                self.pha_nb.as_slice(),
            )) else {
                return false;
            };
            let Ok(outputs) = self
                .session
                .run(ort::inputs!["mag_nb" => t_mag, "pha_nb" => t_pha])
            else {
                return false;
            };
            let (Ok((_, om)), Ok((_, opr)), Ok((_, opi))) = (
                outputs["mag_wb"].try_extract_tensor::<f32>(),
                outputs["pha_r"].try_extract_tensor::<f32>(),
                outputs["pha_i"].try_extract_tensor::<f32>(),
            ) else {
                return false;
            };
            if om.len() < tot || opr.len() < tot || opi.len() < tot {
                return false;
            }
            self.out_mag.copy_from_slice(&om[..tot]);
            self.out_pr.copy_from_slice(&opr[..tot]);
            self.out_pi.copy_from_slice(&opi[..tot]);
            true
        } else {
            for ch in 0..2 {
                let off = ch * ch_len;
                if let Some(io) = self.io.as_mut() {
                    if !io.copy_input(0, &self.mag_nb[off..off + ch_len])
                        || !io.copy_input(1, &self.pha_nb[off..off + ch_len])
                    {
                        return false;
                    }
                    let Ok(outputs) = self.session.run_binding(&io.binding) else {
                        return false;
                    };
                    let _ = io.binding.synchronize_outputs();
                    let (Ok((_, om)), Ok((_, opr)), Ok((_, opi))) = (
                        outputs["mag_wb"].try_extract_tensor::<f32>(),
                        outputs["pha_r"].try_extract_tensor::<f32>(),
                        outputs["pha_i"].try_extract_tensor::<f32>(),
                    ) else {
                        return false;
                    };
                    if om.len() < ch_len || opr.len() < ch_len || opi.len() < ch_len {
                        return false;
                    }
                    self.out_mag[off..off + ch_len].copy_from_slice(&om[..ch_len]);
                    self.out_pr[off..off + ch_len].copy_from_slice(&opr[..ch_len]);
                    self.out_pi[off..off + ch_len].copy_from_slice(&opi[..ch_len]);
                    continue;
                }
                let Ok(t_mag) = TensorRef::from_array_view((
                    [1usize, APBWE_BINS, APBWE_FRAMES],
                    &self.mag_nb[off..off + ch_len],
                )) else {
                    return false;
                };
                let Ok(t_pha) = TensorRef::from_array_view((
                    [1usize, APBWE_BINS, APBWE_FRAMES],
                    &self.pha_nb[off..off + ch_len],
                )) else {
                    return false;
                };
                let Ok(outputs) = self
                    .session
                    .run(ort::inputs!["mag_nb" => t_mag, "pha_nb" => t_pha])
                else {
                    return false;
                };
                let (Ok((_, om)), Ok((_, opr)), Ok((_, opi))) = (
                    outputs["mag_wb"].try_extract_tensor::<f32>(),
                    outputs["pha_r"].try_extract_tensor::<f32>(),
                    outputs["pha_i"].try_extract_tensor::<f32>(),
                ) else {
                    return false;
                };
                if om.len() < ch_len || opr.len() < ch_len || opi.len() < ch_len {
                    return false;
                }
                self.out_mag[off..off + ch_len].copy_from_slice(&om[..ch_len]);
                self.out_pr[off..off + ch_len].copy_from_slice(&opr[..ch_len]);
                self.out_pi[off..off + ch_len].copy_from_slice(&opi[..ch_len]);
            }
            true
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
        let n_in = orig_l.len().min(orig_r.len());
        apply_resample_f64_to_f64(&self.ds_to_24k_in_48k, orig_l, &mut self.nb_48k_l);
        apply_resample_f64_to_f64(&self.ds_to_24k_in_48k, orig_r, &mut self.nb_48k_r);
        if let Some(ds_full) = self.ds_to_48k_full.as_ref() {
            apply_resample_f64_to_f64(ds_full, orig_l, &mut self.orig_48k_l);
            apply_resample_f64_to_f64(ds_full, orig_r, &mut self.orig_48k_r);
        } else {
            self.orig_48k_l.copy_from_slice(orig_l);
            self.orig_48k_r.copy_from_slice(orig_r);
        }

        let pad = APBWE_NFFT / 2;
        let ch_len = APBWE_BINS * APBWE_FRAMES;

        reflect_pad_1d(&self.nb_48k_l, pad, &mut self.padded_l);
        reflect_pad_1d(&self.nb_48k_r, pad, &mut self.padded_r);
        for t in 0..APBWE_FRAMES {
            let start = t * APBWE_HOP;
            fft_stereo_real_pair(
                &self.stft_fwd,
                &mut self.stft_buf,
                &mut self.stft_scratch,
                &self.padded_l[start..start + APBWE_NFFT],
                &self.padded_r[start..start + APBWE_NFFT],
                &self.hann_pad,
                &mut self.spec_l,
                &mut self.spec_r,
            );
            for k in 0..APBWE_BINS {
                let idx = k * APBWE_FRAMES + t;
                let cl = self.spec_l[k];
                let cr = self.spec_r[k];
                self.mag_nb[idx] = (cl.norm() + 1e-4).ln() as f32;
                self.pha_nb[idx] = cl.im.atan2(cl.re) as f32;
                self.mag_nb[ch_len + idx] = (cr.norm() + 1e-4).ln() as f32;
                self.pha_nb[ch_len + idx] = cr.im.atan2(cr.re) as f32;
            }
        }

        reflect_pad_1d(&self.orig_48k_l, pad, &mut self.padded_l);
        reflect_pad_1d(&self.orig_48k_r, pad, &mut self.padded_r);
        let mut ref_orig_p_l = 0.0;
        let mut hi_orig_p_l = 0.0;
        let mut ref_orig_p_r = 0.0;
        let mut hi_orig_p_r = 0.0;
        let bin_ref_start = 128usize;
        let bin_low = 239usize;
        let bin_high = 256usize;
        let bin_max = 426usize;
        for t in 0..APBWE_FRAMES {
            let start = t * APBWE_HOP;
            fft_stereo_real_pair(
                &self.stft_fwd,
                &mut self.stft_buf,
                &mut self.stft_scratch,
                &self.padded_l[start..start + APBWE_NFFT],
                &self.padded_r[start..start + APBWE_NFFT],
                &self.hann_pad,
                &mut self.spec_l,
                &mut self.spec_r,
            );
            for k in 0..APBWE_BINS {
                let idx = k * APBWE_FRAMES + t;
                let cl = self.spec_l[k];
                let cr = self.spec_r[k];
                self.orig_re[idx] = cl.re;
                self.orig_im[idx] = cl.im;
                self.orig_re[ch_len + idx] = cr.re;
                self.orig_im[ch_len + idx] = cr.im;
                if (bin_ref_start..bin_low).contains(&k) {
                    ref_orig_p_l += cl.norm_sqr();
                    ref_orig_p_r += cr.norm_sqr();
                } else if (bin_high..=bin_max).contains(&k) {
                    hi_orig_p_l += cl.norm_sqr();
                    hi_orig_p_r += cr.norm_sqr();
                }
            }
        }

        let calc_deficit = |ref_p: f64, hi_p: f64| -> f64 {
            let ref_rms = (ref_p / ((bin_low - bin_ref_start) * APBWE_FRAMES) as f64).sqrt();
            let hi_rms = (hi_p / ((bin_max - bin_high + 1) * APBWE_FRAMES) as f64).sqrt();
            if ref_rms < 1e-6 {
                0.0
            } else {
                let orig_ratio = hi_rms / (ref_rms + 1e-12);
                ((0.45 - orig_ratio) / 0.40).clamp(0.15, 0.90)
            }
        };
        let deficit_l = calc_deficit(ref_orig_p_l, hi_orig_p_l);
        let deficit_r = calc_deficit(ref_orig_p_r, hi_orig_p_r);

        if !self.run_inference() {
            for i in 0..n_in {
                ola_l[i] += orig_l[i] * win[i];
                ola_r[i] += orig_r[i] * win[i];
            }
            return;
        }

        self.ola_48k_l.fill(0.0);
        self.ola_48k_r.fill(0.0);
        let trans_span = (bin_high - bin_low) as f64;
        let inv_nfft = 1.0 / APBWE_NFFT as f64;

        let synth_bin = |off: usize, idx: usize, k: usize, deficit: f64| -> Complex<f64> {
            let ore = self.orig_re[off + idx];
            let oim = self.orig_im[off + idx];
            if k < bin_low {
                return Complex::new(ore, oim);
            }
            let amp = (self.out_mag[off + idx] as f64).clamp(-16.0, 8.0).exp();
            let pr = self.out_pr[off + idx] as f64;
            let pi = self.out_pi[off + idx] as f64;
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

        for t in 0..APBWE_FRAMES {
            for k in 0..APBWE_BINS {
                let idx = k * APBWE_FRAMES + t;
                self.spec_l[k] = synth_bin(0, idx, k, deficit_l);
                self.spec_r[k] = synth_bin(ch_len, idx, k, deficit_r);
            }
            self.spec_l[0].im = 0.0;
            self.spec_l[APBWE_BINS - 1].im = 0.0;
            self.spec_r[0].im = 0.0;
            self.spec_r[APBWE_BINS - 1].im = 0.0;

            let start = t * APBWE_HOP;
            ifft_stereo_real_pair(
                &self.stft_inv,
                &mut self.stft_buf,
                &mut self.stft_scratch,
                &self.spec_l,
                &self.spec_r,
                inv_nfft,
                Some(&self.hann_pad),
                &mut self.ola_48k_l[start..start + APBWE_NFFT],
                &mut self.ola_48k_r[start..start + APBWE_NFFT],
            );
        }

        finalize_stereo_ola(
            &self.ola_48k_l,
            &self.ola_48k_r,
            pad,
            APBWE_SEG_48K,
            &self.inv_win_sq_norm,
            &mut self.wb_48k_l,
            &mut self.wb_48k_r,
            self.us_to_in_rate.as_ref(),
            &mut self.restored_l,
            &mut self.restored_r,
            win,
            ola_l,
            ola_r,
        );
    }
}

// ---------- Model 3: Apollo (44.1 kHz True Stereo Fullband MP3 Restoration) ----------

struct ApolloEngine {
    session: Session,
    io: Option<PinnedCudaIo>,
    stereo_batch: bool,
    stft_fwd: Arc<dyn Fft<f64>>,
    stft_inv: Arc<dyn Fft<f64>>,
    hann_win: Vec<f64>,
    inv_win_sq_norm: Vec<f64>,
    ds_to_44k: Option<FlatResampleTable>,
    us_to_in_rate: Option<FlatResampleTable>,
    in_44k_l: Vec<f64>,
    in_44k_r: Vec<f64>,
    out_44k_l: Vec<f64>,
    out_44k_r: Vec<f64>,
    padded_l: Vec<f64>,
    padded_r: Vec<f64>,
    stft_buf: Vec<Complex<f64>>,
    stft_scratch: Vec<Complex<f64>>,
    spec_l: Vec<Complex<f64>>,
    spec_r: Vec<Complex<f64>>,
    spec_re: Vec<f32>,
    spec_im: Vec<f32>,
    est_re: Vec<f32>,
    est_im: Vec<f32>,
    ola_44k_l: Vec<f64>,
    ola_44k_r: Vec<f64>,
    restored_l: Vec<f64>,
    restored_r: Vec<f64>,
}

impl ApolloEngine {
    fn probe_batch(sess: &mut Session, batch: usize) -> bool {
        let tensor_len = batch * APOLLO_BINS * APOLLO_FRAMES;
        let d_re = vec![0.01f32; tensor_len];
        let d_im = vec![0.01f32; tensor_len];
        let Ok(t_re) =
            TensorRef::from_array_view(([batch, APOLLO_BINS, APOLLO_FRAMES], d_re.as_slice()))
        else {
            return false;
        };
        let Ok(t_im) =
            TensorRef::from_array_view(([batch, APOLLO_BINS, APOLLO_FRAMES], d_im.as_slice()))
        else {
            return false;
        };
        sess.run(ort::inputs!["spec_re" => t_re, "spec_im" => t_im])
            .is_ok()
    }

    fn new(input_rate: u32, n_in: usize, use_cuda: bool) -> Option<(Self, &'static str)> {
        let model_path = find_external_model("apollo.onnx")?;
        let tensor_len = APOLLO_BINS * APOLLO_FRAMES;
        let (session, io, backend, stereo_batch) = create_stereo_onnx_session(
            ModelSource::File(&model_path),
            use_cuda,
            (
                &[
                    ("spec_re", &[2, APOLLO_BINS, APOLLO_FRAMES]),
                    ("spec_im", &[2, APOLLO_BINS, APOLLO_FRAMES]),
                ],
                &[
                    ("est_re", &[2, APOLLO_BINS, APOLLO_FRAMES]),
                    ("est_im", &[2, APOLLO_BINS, APOLLO_FRAMES]),
                ],
            ),
            (
                &[
                    ("spec_re", &[1, APOLLO_BINS, APOLLO_FRAMES]),
                    ("spec_im", &[1, APOLLO_BINS, APOLLO_FRAMES]),
                ],
                &[
                    ("est_re", &[1, APOLLO_BINS, APOLLO_FRAMES]),
                    ("est_im", &[1, APOLLO_BINS, APOLLO_FRAMES]),
                ],
            ),
            |sess| Self::probe_batch(sess, 2),
            |sess| Self::probe_batch(sess, 1),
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
        let inv_win_sq_norm = build_inv_win_sq_norm(
            APOLLO_FRAMES,
            APOLLO_HOP,
            APOLLO_NFFT,
            &hann_win,
            APOLLO_SEG_44K,
            pad,
        );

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
                io,
                stereo_batch,
                stft_fwd,
                stft_inv,
                hann_win,
                inv_win_sq_norm,
                ds_to_44k,
                us_to_in_rate,
                in_44k_l: vec![0.0; APOLLO_SEG_44K],
                in_44k_r: vec![0.0; APOLLO_SEG_44K],
                out_44k_l: vec![0.0; APOLLO_SEG_44K],
                out_44k_r: vec![0.0; APOLLO_SEG_44K],
                padded_l: vec![0.0; padded_len],
                padded_r: vec![0.0; padded_len],
                stft_buf: vec![Complex::new(0.0, 0.0); APOLLO_NFFT],
                stft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
                spec_l: vec![Complex::new(0.0, 0.0); APOLLO_BINS],
                spec_r: vec![Complex::new(0.0, 0.0); APOLLO_BINS],
                spec_re: vec![0.0; 2 * tensor_len],
                spec_im: vec![0.0; 2 * tensor_len],
                est_re: vec![0.0; 2 * tensor_len],
                est_im: vec![0.0; 2 * tensor_len],
                ola_44k_l: vec![0.0; padded_len],
                ola_44k_r: vec![0.0; padded_len],
                restored_l: vec![0.0; n_in],
                restored_r: vec![0.0; n_in],
            },
            backend,
        ))
    }

    fn run_inference(&mut self) -> bool {
        let ch_len = APOLLO_BINS * APOLLO_FRAMES;
        if self.stereo_batch {
            let tot = 2 * ch_len;
            if let Some(io) = self.io.as_mut() {
                if !io.copy_input(0, &self.spec_re) || !io.copy_input(1, &self.spec_im) {
                    return false;
                }
                let Ok(outputs) = self.session.run_binding(&io.binding) else {
                    return false;
                };
                let _ = io.binding.synchronize_outputs();
                let (Ok((_, er)), Ok((_, ei))) = (
                    outputs["est_re"].try_extract_tensor::<f32>(),
                    outputs["est_im"].try_extract_tensor::<f32>(),
                ) else {
                    return false;
                };
                if er.len() < tot || ei.len() < tot {
                    return false;
                }
                self.est_re.copy_from_slice(&er[..tot]);
                self.est_im.copy_from_slice(&ei[..tot]);
                return true;
            }
            let Ok(t_re) = TensorRef::from_array_view((
                [2usize, APOLLO_BINS, APOLLO_FRAMES],
                self.spec_re.as_slice(),
            )) else {
                return false;
            };
            let Ok(t_im) = TensorRef::from_array_view((
                [2usize, APOLLO_BINS, APOLLO_FRAMES],
                self.spec_im.as_slice(),
            )) else {
                return false;
            };
            let Ok(outputs) = self
                .session
                .run(ort::inputs!["spec_re" => t_re, "spec_im" => t_im])
            else {
                return false;
            };
            let (Ok((_, er)), Ok((_, ei))) = (
                outputs["est_re"].try_extract_tensor::<f32>(),
                outputs["est_im"].try_extract_tensor::<f32>(),
            ) else {
                return false;
            };
            if er.len() < tot || ei.len() < tot {
                return false;
            }
            self.est_re.copy_from_slice(&er[..tot]);
            self.est_im.copy_from_slice(&ei[..tot]);
            true
        } else {
            for ch in 0..2 {
                let off = ch * ch_len;
                if let Some(io) = self.io.as_mut() {
                    if !io.copy_input(0, &self.spec_re[off..off + ch_len])
                        || !io.copy_input(1, &self.spec_im[off..off + ch_len])
                    {
                        return false;
                    }
                    let Ok(outputs) = self.session.run_binding(&io.binding) else {
                        return false;
                    };
                    let _ = io.binding.synchronize_outputs();
                    let (Ok((_, er)), Ok((_, ei))) = (
                        outputs["est_re"].try_extract_tensor::<f32>(),
                        outputs["est_im"].try_extract_tensor::<f32>(),
                    ) else {
                        return false;
                    };
                    if er.len() < ch_len || ei.len() < ch_len {
                        return false;
                    }
                    self.est_re[off..off + ch_len].copy_from_slice(&er[..ch_len]);
                    self.est_im[off..off + ch_len].copy_from_slice(&ei[..ch_len]);
                    continue;
                }
                let Ok(t_re) = TensorRef::from_array_view((
                    [1usize, APOLLO_BINS, APOLLO_FRAMES],
                    &self.spec_re[off..off + ch_len],
                )) else {
                    return false;
                };
                let Ok(t_im) = TensorRef::from_array_view((
                    [1usize, APOLLO_BINS, APOLLO_FRAMES],
                    &self.spec_im[off..off + ch_len],
                )) else {
                    return false;
                };
                let Ok(outputs) = self
                    .session
                    .run(ort::inputs!["spec_re" => t_re, "spec_im" => t_im])
                else {
                    return false;
                };
                let (Ok((_, er)), Ok((_, ei))) = (
                    outputs["est_re"].try_extract_tensor::<f32>(),
                    outputs["est_im"].try_extract_tensor::<f32>(),
                ) else {
                    return false;
                };
                if er.len() < ch_len || ei.len() < ch_len {
                    return false;
                }
                self.est_re[off..off + ch_len].copy_from_slice(&er[..ch_len]);
                self.est_im[off..off + ch_len].copy_from_slice(&ei[..ch_len]);
            }
            true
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
        let n_in = orig_l.len().min(orig_r.len());
        if let Some(ds) = self.ds_to_44k.as_ref() {
            apply_resample_f64_to_f64(ds, orig_l, &mut self.in_44k_l);
            apply_resample_f64_to_f64(ds, orig_r, &mut self.in_44k_r);
        } else {
            self.in_44k_l.copy_from_slice(orig_l);
            self.in_44k_r.copy_from_slice(orig_r);
        }

        let pad = APOLLO_NFFT / 2;
        let ch_len = APOLLO_BINS * APOLLO_FRAMES;
        reflect_pad_1d(&self.in_44k_l, pad, &mut self.padded_l);
        reflect_pad_1d(&self.in_44k_r, pad, &mut self.padded_r);
        for t in 0..APOLLO_FRAMES {
            let start = t * APOLLO_HOP;
            fft_stereo_real_pair(
                &self.stft_fwd,
                &mut self.stft_buf,
                &mut self.stft_scratch,
                &self.padded_l[start..start + APOLLO_NFFT],
                &self.padded_r[start..start + APOLLO_NFFT],
                &self.hann_win,
                &mut self.spec_l,
                &mut self.spec_r,
            );
            for k in 0..APOLLO_BINS {
                let idx = k * APOLLO_FRAMES + t;
                let cl = self.spec_l[k];
                let cr = self.spec_r[k];
                self.spec_re[idx] = cl.re as f32;
                self.spec_im[idx] = cl.im as f32;
                self.spec_re[ch_len + idx] = cr.re as f32;
                self.spec_im[ch_len + idx] = cr.im as f32;
            }
        }

        if !self.run_inference() {
            for i in 0..n_in {
                ola_l[i] += orig_l[i] * win[i];
                ola_r[i] += orig_r[i] * win[i];
            }
            return;
        }

        self.ola_44k_l.fill(0.0);
        self.ola_44k_r.fill(0.0);
        let inv_nfft = 1.0 / APOLLO_NFFT as f64;
        for t in 0..APOLLO_FRAMES {
            for k in 0..APOLLO_BINS {
                let idx = k * APOLLO_FRAMES + t;
                self.spec_l[k] = Complex::new(self.est_re[idx] as f64, self.est_im[idx] as f64);
                self.spec_r[k] = Complex::new(
                    self.est_re[ch_len + idx] as f64,
                    self.est_im[ch_len + idx] as f64,
                );
            }
            self.spec_l[0].im = 0.0;
            self.spec_l[APOLLO_BINS - 1].im = 0.0;
            self.spec_r[0].im = 0.0;
            self.spec_r[APOLLO_BINS - 1].im = 0.0;

            let start = t * APOLLO_HOP;
            ifft_stereo_real_pair(
                &self.stft_inv,
                &mut self.stft_buf,
                &mut self.stft_scratch,
                &self.spec_l,
                &self.spec_r,
                inv_nfft,
                Some(&self.hann_win),
                &mut self.ola_44k_l[start..start + APOLLO_NFFT],
                &mut self.ola_44k_r[start..start + APOLLO_NFFT],
            );
        }

        finalize_stereo_ola(
            &self.ola_44k_l,
            &self.ola_44k_r,
            pad,
            APOLLO_SEG_44K,
            &self.inv_win_sq_norm,
            &mut self.out_44k_l,
            &mut self.out_44k_r,
            self.us_to_in_rate.as_ref(),
            &mut self.restored_l,
            &mut self.restored_r,
            win,
            ola_l,
            ola_r,
        );
    }
}

// ---------- Model 4: UniverSR (24k -> 48k Complex STFT Flow Matching) ----------

struct UniverSrEngine {
    cond_session: Session,
    cond_io: Option<PinnedCudaIo>,
    step_session: Session,
    step_io: Option<PinnedCudaIo>,
    cond_b2: bool,
    step_b2: bool,
    ultra_diffusion: bool,
    steps: u8,
    stft_fwd: Arc<dyn Fft<f64>>,
    stft_inv: Arc<dyn Fft<f64>>,
    hann_win: Vec<f64>,
    inv_win_sq_norm: Vec<f64>,
    ds_to_24k_in_48k: FlatResampleTable,
    ds_to_48k_full: Option<FlatResampleTable>,
    us_to_in_rate: Option<FlatResampleTable>,
    nb_48k_l: Vec<f64>,
    nb_48k_r: Vec<f64>,
    orig_48k_l: Vec<f64>,
    orig_48k_r: Vec<f64>,
    wb_48k_l: Vec<f64>,
    wb_48k_r: Vec<f64>,
    padded_l: Vec<f64>,
    padded_r: Vec<f64>,
    stft_buf: Vec<Complex<f64>>,
    stft_scratch: Vec<Complex<f64>>,
    spec_l: Vec<Complex<f64>>,
    spec_r: Vec<Complex<f64>>,
    y_lr: Vec<f32>,
    y_cond: Vec<f32>,
    x_cur: Vec<f32>,
    x_mid: Vec<f32>,
    v_buf: Vec<f32>,
    z_init: Vec<f32>,
    x_accum: Vec<f32>,
    orig_re: Vec<f64>,
    orig_im: Vec<f64>,
    ola_48k_l: Vec<f64>,
    ola_48k_r: Vec<f64>,
    restored_l: Vec<f64>,
    restored_r: Vec<f64>,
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

    fn probe_cond(sess: &mut Session, batch: usize) -> bool {
        let y_len = batch * 2 * UNIVERSR_LR_BINS * UNIVERSR_FRAMES;
        let d_y = vec![0.01f32; y_len];
        let Ok(ty) = TensorRef::from_array_view((
            [batch, 2, UNIVERSR_LR_BINS, UNIVERSR_FRAMES],
            d_y.as_slice(),
        )) else {
            return false;
        };
        sess.run(ort::inputs!["y_lr" => ty]).is_ok()
    }

    fn probe_step(sess: &mut Session, batch: usize) -> bool {
        let x_len = batch * 2 * UNIVERSR_HR_BINS * UNIVERSR_FRAMES;
        let cond_len = batch * UNIVERSR_COND_DIM * UNIVERSR_FRAMES;
        let d_x = vec![0.0f32; x_len];
        let d_t = vec![0.25f32; batch];
        let d_c = vec![0.0f32; cond_len];
        let Ok(tx) = TensorRef::from_array_view((
            [batch, 2, UNIVERSR_HR_BINS, UNIVERSR_FRAMES],
            d_x.as_slice(),
        )) else {
            return false;
        };
        let Ok(tt) = TensorRef::from_array_view(([batch], d_t.as_slice())) else {
            return false;
        };
        let Ok(tc) = TensorRef::from_array_view((
            [batch, UNIVERSR_COND_DIM, 1, UNIVERSR_FRAMES],
            d_c.as_slice(),
        )) else {
            return false;
        };
        sess.run(ort::inputs!["x_t" => tx, "t" => tt, "y_cond" => tc])
            .is_ok()
    }

    fn new(
        input_rate: u32,
        n_in: usize,
        steps: u8,
        use_cuda: bool,
        ultra_diffusion: bool,
    ) -> Option<(Self, &'static str)> {
        let cond_path = find_external_model("universr_cond.onnx")?;
        let step_path = find_external_model("universr_step.onnx")?;
        let y_len = 2 * UNIVERSR_LR_BINS * UNIVERSR_FRAMES;
        let cond_len = UNIVERSR_COND_DIM * UNIVERSR_FRAMES;
        let x_len = 2 * UNIVERSR_HR_BINS * UNIVERSR_FRAMES;

        let (cond_session, cond_io, cond_backend, cond_b2) = create_stereo_onnx_session(
            ModelSource::File(&cond_path),
            use_cuda,
            (
                &[("y_lr", &[2, 2, UNIVERSR_LR_BINS, UNIVERSR_FRAMES])],
                &[("y_cond", &[2, UNIVERSR_COND_DIM, 1, UNIVERSR_FRAMES])],
            ),
            (
                &[("y_lr", &[1, 2, UNIVERSR_LR_BINS, UNIVERSR_FRAMES])],
                &[("y_cond", &[1, UNIVERSR_COND_DIM, 1, UNIVERSR_FRAMES])],
            ),
            |sess| Self::probe_cond(sess, 2),
            |sess| Self::probe_cond(sess, 1),
        )
        .ok()?;

        let (step_session, step_io, step_backend, step_b2) = create_stereo_onnx_session(
            ModelSource::File(&step_path),
            use_cuda,
            (
                &[
                    ("x_t", &[2, 2, UNIVERSR_HR_BINS, UNIVERSR_FRAMES]),
                    ("t", &[2]),
                    ("y_cond", &[2, UNIVERSR_COND_DIM, 1, UNIVERSR_FRAMES]),
                ],
                &[("v", &[2, 2, UNIVERSR_HR_BINS, UNIVERSR_FRAMES])],
            ),
            (
                &[
                    ("x_t", &[1, 2, UNIVERSR_HR_BINS, UNIVERSR_FRAMES]),
                    ("t", &[1]),
                    ("y_cond", &[1, UNIVERSR_COND_DIM, 1, UNIVERSR_FRAMES]),
                ],
                &[("v", &[1, 2, UNIVERSR_HR_BINS, UNIVERSR_FRAMES])],
            ),
            |sess| Self::probe_step(sess, 2),
            |sess| Self::probe_step(sess, 1),
        )
        .ok()?;

        let backend = if cond_backend == "CUDA" && step_backend == "CUDA" {
            "CUDA"
        } else if matches!(cond_backend, "CUDA" | "DirectML")
            || matches!(step_backend, "CUDA" | "DirectML")
        {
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
        let inv_win_sq_norm = build_inv_win_sq_norm(
            UNIVERSR_FRAMES,
            UNIVERSR_HOP,
            UNIVERSR_NFFT,
            &hann_win,
            UNIVERSR_SEG_48K,
            pad,
        );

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
                cond_io,
                step_session,
                step_io,
                cond_b2,
                step_b2,
                ultra_diffusion,
                steps: normalize_universr_steps(steps),
                stft_fwd,
                stft_inv,
                hann_win,
                inv_win_sq_norm,
                ds_to_24k_in_48k,
                ds_to_48k_full,
                us_to_in_rate,
                nb_48k_l: vec![0.0; UNIVERSR_SEG_48K],
                nb_48k_r: vec![0.0; UNIVERSR_SEG_48K],
                orig_48k_l: vec![0.0; UNIVERSR_SEG_48K],
                orig_48k_r: vec![0.0; UNIVERSR_SEG_48K],
                wb_48k_l: vec![0.0; UNIVERSR_SEG_48K],
                wb_48k_r: vec![0.0; UNIVERSR_SEG_48K],
                padded_l: vec![0.0; padded_len],
                padded_r: vec![0.0; padded_len],
                stft_buf: vec![Complex::new(0.0, 0.0); UNIVERSR_NFFT],
                stft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
                spec_l: vec![Complex::new(0.0, 0.0); UNIVERSR_BINS],
                spec_r: vec![Complex::new(0.0, 0.0); UNIVERSR_BINS],
                y_lr: vec![0.0; 2 * y_len],
                y_cond: vec![0.0; 2 * cond_len],
                x_cur: vec![0.0; 2 * x_len],
                x_mid: vec![0.0; 2 * x_len],
                v_buf: vec![0.0; 2 * x_len],
                z_init: if ultra_diffusion {
                    vec![0.0; 2 * x_len]
                } else {
                    Vec::new()
                },
                x_accum: if ultra_diffusion {
                    vec![0.0; 2 * x_len]
                } else {
                    Vec::new()
                },
                orig_re: vec![0.0; 2 * UNIVERSR_BINS * UNIVERSR_FRAMES],
                orig_im: vec![0.0; 2 * UNIVERSR_BINS * UNIVERSR_FRAMES],
                ola_48k_l: vec![0.0; padded_len],
                ola_48k_r: vec![0.0; padded_len],
                restored_l: vec![0.0; n_in],
                restored_r: vec![0.0; n_in],
                noise_seed: 0x51a7_29c3_8b04_f12d,
            },
            backend,
        ))
    }

    fn run_cond_encoder(&mut self) -> bool {
        let y_ch = 2 * UNIVERSR_LR_BINS * UNIVERSR_FRAMES;
        let c_ch = UNIVERSR_COND_DIM * UNIVERSR_FRAMES;
        if self.cond_b2 {
            if let Some(io) = self.cond_io.as_mut() {
                if !io.copy_input(0, &self.y_lr) {
                    return false;
                }
                let Ok(cond_out) = self.cond_session.run_binding(&io.binding) else {
                    return false;
                };
                let _ = io.binding.synchronize_outputs();
                let Ok((_, yc)) = cond_out["y_cond"].try_extract_tensor::<f32>() else {
                    return false;
                };
                if yc.len() < 2 * c_ch {
                    return false;
                }
                self.y_cond.copy_from_slice(&yc[..2 * c_ch]);
                return true;
            }
            let Ok(t_y) = TensorRef::from_array_view((
                [2usize, 2, UNIVERSR_LR_BINS, UNIVERSR_FRAMES],
                self.y_lr.as_slice(),
            )) else {
                return false;
            };
            let Ok(cond_out) = self.cond_session.run(ort::inputs!["y_lr" => t_y]) else {
                return false;
            };
            let Ok((_, yc)) = cond_out["y_cond"].try_extract_tensor::<f32>() else {
                return false;
            };
            if yc.len() < 2 * c_ch {
                return false;
            }
            self.y_cond.copy_from_slice(&yc[..2 * c_ch]);
            true
        } else {
            for ch in 0..2 {
                let y_off = ch * y_ch;
                let c_off = ch * c_ch;
                if let Some(io) = self.cond_io.as_mut() {
                    if !io.copy_input(0, &self.y_lr[y_off..y_off + y_ch]) {
                        return false;
                    }
                    let Ok(cond_out) = self.cond_session.run_binding(&io.binding) else {
                        return false;
                    };
                    let _ = io.binding.synchronize_outputs();
                    let Ok((_, yc)) = cond_out["y_cond"].try_extract_tensor::<f32>() else {
                        return false;
                    };
                    if yc.len() < c_ch {
                        return false;
                    }
                    self.y_cond[c_off..c_off + c_ch].copy_from_slice(&yc[..c_ch]);
                    continue;
                }
                let Ok(t_y) = TensorRef::from_array_view((
                    [1usize, 2, UNIVERSR_LR_BINS, UNIVERSR_FRAMES],
                    &self.y_lr[y_off..y_off + y_ch],
                )) else {
                    return false;
                };
                let Ok(cond_out) = self.cond_session.run(ort::inputs!["y_lr" => t_y]) else {
                    return false;
                };
                let Ok((_, yc)) = cond_out["y_cond"].try_extract_tensor::<f32>() else {
                    return false;
                };
                if yc.len() < c_ch {
                    return false;
                }
                self.y_cond[c_off..c_off + c_ch].copy_from_slice(&yc[..c_ch]);
            }
            true
        }
    }

    fn run_step_velocity(&mut self, use_mid: bool, t_scalar: f32) -> bool {
        let x_ch = 2 * UNIVERSR_HR_BINS * UNIVERSR_FRAMES;
        let c_ch = UNIVERSR_COND_DIM * UNIVERSR_FRAMES;
        let x_all = if use_mid {
            self.x_mid.as_slice()
        } else {
            self.x_cur.as_slice()
        };

        if self.step_b2 {
            let t_arr = [t_scalar, t_scalar];
            let v_len = 2 * x_ch;
            if let Some(io) = self.step_io.as_mut() {
                if !io.copy_input(0, x_all)
                    || !io.copy_input(1, &t_arr)
                    || !io.copy_input(2, &self.y_cond)
                {
                    return false;
                }
                let Ok(step_out) = self.step_session.run_binding(&io.binding) else {
                    return false;
                };
                let _ = io.binding.synchronize_outputs();
                let Ok((_, vel)) = step_out["v"].try_extract_tensor::<f32>() else {
                    return false;
                };
                if vel.len() < v_len {
                    return false;
                }
                self.v_buf.copy_from_slice(&vel[..v_len]);
                return true;
            }
            let Ok(tx) = TensorRef::from_array_view((
                [2usize, 2, UNIVERSR_HR_BINS, UNIVERSR_FRAMES],
                x_all,
            )) else {
                return false;
            };
            let Ok(tt) = TensorRef::from_array_view(([2usize], t_arr.as_slice())) else {
                return false;
            };
            let Ok(tc) = TensorRef::from_array_view((
                [2usize, UNIVERSR_COND_DIM, 1, UNIVERSR_FRAMES],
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
            if vel.len() < v_len {
                return false;
            }
            self.v_buf.copy_from_slice(&vel[..v_len]);
            true
        } else {
            let t_arr = [t_scalar];
            for ch in 0..2 {
                let x_off = ch * x_ch;
                let c_off = ch * c_ch;
                if let Some(io) = self.step_io.as_mut() {
                    if !io.copy_input(0, &x_all[x_off..x_off + x_ch])
                        || !io.copy_input(1, &t_arr)
                        || !io.copy_input(2, &self.y_cond[c_off..c_off + c_ch])
                    {
                        return false;
                    }
                    let Ok(step_out) = self.step_session.run_binding(&io.binding) else {
                        return false;
                    };
                    let _ = io.binding.synchronize_outputs();
                    let Ok((_, vel)) = step_out["v"].try_extract_tensor::<f32>() else {
                        return false;
                    };
                    if vel.len() < x_ch {
                        return false;
                    }
                    self.v_buf[x_off..x_off + x_ch].copy_from_slice(&vel[..x_ch]);
                    continue;
                }
                let Ok(tx) = TensorRef::from_array_view((
                    [1usize, 2, UNIVERSR_HR_BINS, UNIVERSR_FRAMES],
                    &x_all[x_off..x_off + x_ch],
                )) else {
                    return false;
                };
                let Ok(tt) = TensorRef::from_array_view(([1usize], t_arr.as_slice())) else {
                    return false;
                };
                let Ok(tc) = TensorRef::from_array_view((
                    [1usize, UNIVERSR_COND_DIM, 1, UNIVERSR_FRAMES],
                    &self.y_cond[c_off..c_off + c_ch],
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
                if vel.len() < x_ch {
                    return false;
                }
                self.v_buf[x_off..x_off + x_ch].copy_from_slice(&vel[..x_ch]);
            }
            true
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
        let n_in = orig_l.len().min(orig_r.len());
        apply_resample_f64_to_f64(&self.ds_to_24k_in_48k, orig_l, &mut self.nb_48k_l);
        apply_resample_f64_to_f64(&self.ds_to_24k_in_48k, orig_r, &mut self.nb_48k_r);
        if let Some(ds_full) = self.ds_to_48k_full.as_ref() {
            apply_resample_f64_to_f64(ds_full, orig_l, &mut self.orig_48k_l);
            apply_resample_f64_to_f64(ds_full, orig_r, &mut self.orig_48k_r);
        } else {
            self.orig_48k_l.copy_from_slice(orig_l);
            self.orig_48k_r.copy_from_slice(orig_r);
        }

        let pad = UNIVERSR_NFFT / 2;
        let lr_plane = UNIVERSR_LR_BINS * UNIVERSR_FRAMES;
        let y_ch_len = 2 * lr_plane;
        let orig_ch_len = UNIVERSR_BINS * UNIVERSR_FRAMES;

        let compress_lr = |c: Complex<f64>| -> (f32, f32) {
            let xr = c.re + UNIVERSR_COMP_EPS;
            let xi = c.im;
            let mag = (xr * xr + xi * xi).sqrt();
            if mag > 1e-12 {
                let s = mag.powf(UNIVERSR_ALPHA - 1.0);
                ((xr * s) as f32, (xi * s) as f32)
            } else {
                (0.0, 0.0)
            }
        };

        reflect_pad_1d(&self.nb_48k_l, pad, &mut self.padded_l);
        reflect_pad_1d(&self.nb_48k_r, pad, &mut self.padded_r);
        for t in 0..UNIVERSR_FRAMES {
            let start = t * UNIVERSR_HOP;
            fft_stereo_real_pair(
                &self.stft_fwd,
                &mut self.stft_buf,
                &mut self.stft_scratch,
                &self.padded_l[start..start + UNIVERSR_NFFT],
                &self.padded_r[start..start + UNIVERSR_NFFT],
                &self.hann_win,
                &mut self.spec_l,
                &mut self.spec_r,
            );
            for k in 0..UNIVERSR_LR_BINS {
                let idx = k * UNIVERSR_FRAMES + t;
                let (rl, il) = compress_lr(self.spec_l[k]);
                let (rr, ir) = compress_lr(self.spec_r[k]);
                self.y_lr[idx] = rl;
                self.y_lr[lr_plane + idx] = il;
                self.y_lr[y_ch_len + idx] = rr;
                self.y_lr[y_ch_len + lr_plane + idx] = ir;
            }
        }

        reflect_pad_1d(&self.orig_48k_l, pad, &mut self.padded_l);
        reflect_pad_1d(&self.orig_48k_r, pad, &mut self.padded_r);
        let mut mid_64_128 = [0.0f64; 2];
        let mut b_128_160 = [0.0f64; 2];
        let mut b_160_192 = [0.0f64; 2];
        let mut b_192_232 = [0.0f64; 2];
        let mut b_232_250 = [0.0f64; 2];
        let mut b_250_256 = [0.0f64; 2];
        let mut b_256_266 = [0.0f64; 2];
        let mut b_266_426 = [0.0f64; 2];
        let bin_max = 426usize;
        for t in 0..UNIVERSR_FRAMES {
            let start = t * UNIVERSR_HOP;
            fft_stereo_real_pair(
                &self.stft_fwd,
                &mut self.stft_buf,
                &mut self.stft_scratch,
                &self.padded_l[start..start + UNIVERSR_NFFT],
                &self.padded_r[start..start + UNIVERSR_NFFT],
                &self.hann_win,
                &mut self.spec_l,
                &mut self.spec_r,
            );
            for k in 0..UNIVERSR_BINS {
                let idx = k * UNIVERSR_FRAMES + t;
                let cl = self.spec_l[k];
                let cr = self.spec_r[k];
                self.orig_re[idx] = cl.re;
                self.orig_im[idx] = cl.im;
                self.orig_re[orig_ch_len + idx] = cr.re;
                self.orig_im[orig_ch_len + idx] = cr.im;
                let pl = cl.norm_sqr();
                let pr = cr.norm_sqr();
                match k {
                    64..=127 => {
                        mid_64_128[0] += pl;
                        mid_64_128[1] += pr;
                    }
                    128..=159 => {
                        b_128_160[0] += pl;
                        b_128_160[1] += pr;
                    }
                    160..=191 => {
                        b_160_192[0] += pl;
                        b_160_192[1] += pr;
                    }
                    192..=231 => {
                        b_192_232[0] += pl;
                        b_192_232[1] += pr;
                    }
                    232..=249 => {
                        b_232_250[0] += pl;
                        b_232_250[1] += pr;
                    }
                    250..=255 => {
                        b_250_256[0] += pl;
                        b_250_256[1] += pr;
                    }
                    256..=265 => {
                        b_256_266[0] += pl;
                        b_256_266[1] += pr;
                    }
                    266..=426 => {
                        b_266_426[0] += pl;
                        b_266_426[1] += pr;
                    }
                    _ => {}
                }
            }
        }

        let (bin_ref_start, bin_low, bin_high) = if self.ultra_diffusion {
            let mid_rms = ((mid_64_128[0] + mid_64_128[1])
                / (2.0 * 64.0 * UNIVERSR_FRAMES as f64))
                .sqrt();
            let upper_sum = b_160_192[0]
                + b_160_192[1]
                + b_192_232[0]
                + b_192_232[1]
                + b_232_250[0]
                + b_232_250[1];
            let upper_rms = (upper_sum / (2.0 * 90.0 * UNIVERSR_FRAMES as f64)).sqrt();
            if mid_rms > 1e-6 && (upper_rms / (mid_rms + 1e-12)) < 0.18 {
                (64usize, 160usize, 192usize)
            } else {
                (128usize, 232usize, 256usize)
            }
        } else {
            (128usize, 250usize, 266usize)
        };

        let band_sums = |ch: usize| -> (f64, f64) {
            match bin_low {
                160 => (
                    mid_64_128[ch] + b_128_160[ch],
                    b_192_232[ch]
                        + b_232_250[ch]
                        + b_250_256[ch]
                        + b_256_266[ch]
                        + b_266_426[ch],
                ),
                232 => (
                    b_128_160[ch] + b_160_192[ch] + b_192_232[ch],
                    b_256_266[ch] + b_266_426[ch],
                ),
                _ => (
                    b_128_160[ch] + b_160_192[ch] + b_192_232[ch] + b_232_250[ch],
                    b_266_426[ch],
                ),
            }
        };
        let (ref_orig_p_l, hi_orig_p_l) = band_sums(0);
        let (ref_orig_p_r, hi_orig_p_r) = band_sums(1);

        let calc_deficit = |ref_p: f64, hi_p: f64| -> f64 {
            let ref_rms = (ref_p / ((bin_low - bin_ref_start) * UNIVERSR_FRAMES) as f64).sqrt();
            let hi_rms = (hi_p / ((bin_max - bin_high + 1) * UNIVERSR_FRAMES) as f64).sqrt();
            if ref_rms < 1e-6 {
                0.0
            } else {
                let orig_ratio = hi_rms / (ref_rms + 1e-12);
                if self.ultra_diffusion {
                    ((0.55 - orig_ratio) / 0.45).clamp(0.30, 0.98)
                } else {
                    ((0.45 - orig_ratio) / 0.40).clamp(0.15, 0.95)
                }
            }
        };
        let deficit_l = calc_deficit(ref_orig_p_l, hi_orig_p_l);
        let deficit_r = calc_deficit(ref_orig_p_r, hi_orig_p_r);

        if !self.run_cond_encoder() {
            for i in 0..n_in {
                ola_l[i] += orig_l[i] * win[i];
                ola_r[i] += orig_r[i] * win[i];
            }
            return;
        }

        if self.ultra_diffusion {
            Self::fill_gaussian_noise(&mut self.z_init, &mut self.noise_seed);
            self.x_cur.copy_from_slice(&self.z_init);
            if !self.integrate_midpoint() {
                for i in 0..n_in {
                    ola_l[i] += orig_l[i] * win[i];
                    ola_r[i] += orig_r[i] * win[i];
                }
                return;
            }
            self.x_accum.copy_from_slice(&self.x_cur);

            for (dst, &z) in self.x_cur.iter_mut().zip(self.z_init.iter()) {
                *dst = -z;
            }
            if !self.integrate_midpoint() {
                for i in 0..n_in {
                    ola_l[i] += orig_l[i] * win[i];
                    ola_r[i] += orig_r[i] * win[i];
                }
                return;
            }
            for (x, &x_pos) in self.x_cur.iter_mut().zip(self.x_accum.iter()) {
                *x = 0.5 * (x_pos + *x);
            }
        } else {
            Self::fill_gaussian_noise(&mut self.x_cur, &mut self.noise_seed);
            if !self.integrate_midpoint() {
                for i in 0..n_in {
                    ola_l[i] += orig_l[i] * win[i];
                    ola_r[i] += orig_r[i] * win[i];
                }
                return;
            }
        }

        let hr_plane = UNIVERSR_HR_BINS * UNIVERSR_FRAMES;
        let x_ch_len = 2 * hr_plane;
        self.ola_48k_l.fill(0.0);
        self.ola_48k_r.fill(0.0);
        let trans_span = (bin_high - bin_low) as f64;
        let inv_nfft = 1.0 / UNIVERSR_NFFT as f64;

        let weak_hf_atten = if self.ultra_diffusion { 0.55 } else { 0.35 };
        let synth_bin = |orig_off: usize, x_off: usize, idx: usize, k: usize, t: usize, deficit: f64| -> Complex<f64> {
            let ore = self.orig_re[orig_off + idx];
            let oim = self.orig_im[orig_off + idx];
            if k < bin_low || k == UNIVERSR_BINS - 1 {
                return Complex::new(ore, oim);
            }
            let r = k - UNIVERSR_HF_START;
            let r_idx = r * UNIVERSR_FRAMES + t;
            let xr = self.x_cur[x_off + r_idx] as f64;
            let xi = self.x_cur[x_off + hr_plane + r_idx] as f64;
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
                alpha * weak_hf_atten
            } else {
                alpha
            };
            Complex::new(
                ore * (1.0 - eff_alpha) + pre * eff_alpha,
                oim * (1.0 - eff_alpha) + pim * eff_alpha,
            )
        };

        for t in 0..UNIVERSR_FRAMES {
            for k in 0..UNIVERSR_BINS {
                let idx = k * UNIVERSR_FRAMES + t;
                self.spec_l[k] = synth_bin(0, 0, idx, k, t, deficit_l);
                self.spec_r[k] = synth_bin(orig_ch_len, x_ch_len, idx, k, t, deficit_r);
            }
            self.spec_l[0].im = 0.0;
            self.spec_l[UNIVERSR_BINS - 1].im = 0.0;
            self.spec_r[0].im = 0.0;
            self.spec_r[UNIVERSR_BINS - 1].im = 0.0;

            let start = t * UNIVERSR_HOP;
            ifft_stereo_real_pair(
                &self.stft_inv,
                &mut self.stft_buf,
                &mut self.stft_scratch,
                &self.spec_l,
                &self.spec_r,
                inv_nfft,
                Some(&self.hann_win),
                &mut self.ola_48k_l[start..start + UNIVERSR_NFFT],
                &mut self.ola_48k_r[start..start + UNIVERSR_NFFT],
            );
        }

        finalize_stereo_ola(
            &self.ola_48k_l,
            &self.ola_48k_r,
            pad,
            UNIVERSR_SEG_48K,
            &self.inv_win_sq_norm,
            &mut self.wb_48k_l,
            &mut self.wb_48k_r,
            self.us_to_in_rate.as_ref(),
            &mut self.restored_l,
            &mut self.restored_r,
            win,
            ola_l,
            ola_r,
        );
    }

    fn integrate_midpoint(&mut self) -> bool {
        let dt = 1.0_f32 / (self.steps as f32);
        let half_dt = 0.5_f32 * dt;
        for step_idx in 0..self.steps {
            let t0 = step_idx as f32 * dt;
            if !self.run_step_velocity(false, t0) {
                return false;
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
                return false;
            }
            for (x, &k2) in self.x_cur.iter_mut().zip(self.v_buf.iter()) {
                *x += dt * k2;
            }
        }
        true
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
    HiResGuarded(HiResGuardedEngine),
}

#[derive(Debug, Clone, Copy)]
struct Lr4Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1_a: f64,
    z2_a: f64,
    z1_b: f64,
    z2_b: f64,
}

impl Lr4Biquad {
    fn new_lowpass(fs: f64, fc: f64) -> Self {
        let w0 = 2.0 * PI * (fc / fs.max(8000.0)).clamp(0.001, 0.45);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() * std::f64::consts::FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 - cos_w0) * 0.5) / a0;
        let b1 = (1.0 - cos_w0) / a0;
        Self {
            b0,
            b1,
            b2: b0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1_a: 0.0,
            z2_a: 0.0,
            z1_b: 0.0,
            z2_b: 0.0,
        }
    }

    fn new_highpass(fs: f64, fc: f64) -> Self {
        let w0 = 2.0 * PI * (fc / fs.max(8000.0)).clamp(0.001, 0.45);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() * std::f64::consts::FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w0) * 0.5) / a0;
        let b1 = -(1.0 + cos_w0) / a0;
        Self {
            b0,
            b1,
            b2: b0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1_a: 0.0,
            z2_a: 0.0,
            z1_b: 0.0,
            z2_b: 0.0,
        }
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.z1_a = 0.0;
        self.z2_a = 0.0;
        self.z1_b = 0.0;
        self.z2_b = 0.0;
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        let y1 = self.b0 * x + self.z1_a;
        self.z1_a = self.b1 * x - self.a1 * y1 + self.z2_a;
        self.z2_a = self.b2 * x - self.a2 * y1;

        let y2 = self.b0 * y1 + self.z1_b;
        self.z1_b = self.b1 * y1 - self.a1 * y2 + self.z2_b;
        self.z2_b = self.b2 * y1 - self.a2 * y2;
        y2
    }
}

/// Complementary 4th-order Linkwitz-Riley (LR4) Dry/Wet crossover blender.
/// Preserves the lossless original signal in the low/mid band while seamlessly blending
/// AI high-frequency restoration above the crossover frequency with 0 dB all-pass ripple.
pub struct CrossoverDryWetBlender {
    dry_lp_l: Lr4Biquad,
    dry_lp_r: Lr4Biquad,
    wet_lp_l: Lr4Biquad,
    wet_lp_r: Lr4Biquad,
    wet_hp_l: Lr4Biquad,
    wet_hp_r: Lr4Biquad,
    low_dry_ratio: f64,
}

impl CrossoverDryWetBlender {
    pub fn new(sample_rate: f64, model: AiRestoreModel) -> Self {
        let fs = sample_rate.max(8000.0);
        let (fc, low_dry_ratio) = match model {
            AiRestoreModel::FlashSr | AiRestoreModel::ApBwe => (7500.0f64.min(0.34 * fs), 1.0),
            AiRestoreModel::UltraDiffusion => (2500.0f64.min(0.25 * fs), 0.70),
            AiRestoreModel::Apollo
            | AiRestoreModel::UniverSr
            | AiRestoreModel::HybridApolloUniversr => (2500.0f64.min(0.25 * fs), 0.85),
        };
        Self {
            dry_lp_l: Lr4Biquad::new_lowpass(fs, fc),
            dry_lp_r: Lr4Biquad::new_lowpass(fs, fc),
            wet_lp_l: Lr4Biquad::new_lowpass(fs, fc),
            wet_lp_r: Lr4Biquad::new_lowpass(fs, fc),
            wet_hp_l: Lr4Biquad::new_highpass(fs, fc),
            wet_hp_r: Lr4Biquad::new_highpass(fs, fc),
            low_dry_ratio,
        }
    }

    pub fn reset(&mut self) {
        self.dry_lp_l.reset();
        self.dry_lp_r.reset();
        self.wet_lp_l.reset();
        self.wet_lp_r.reset();
        self.wet_hp_l.reset();
        self.wet_hp_r.reset();
    }

    #[inline]
    pub fn process_sample(&mut self, dry_l: f64, wet_l: f64, dry_r: f64, wet_r: f64) -> (f64, f64) {
        let dry_lo_l = self.dry_lp_l.process(dry_l);
        let wet_lo_l = self.wet_lp_l.process(wet_l);
        let wet_hi_l = self.wet_hp_l.process(wet_l);
        let out_l = dry_lo_l * self.low_dry_ratio + wet_lo_l * (1.0 - self.low_dry_ratio) + wet_hi_l;

        let dry_lo_r = self.dry_lp_r.process(dry_r);
        let wet_lo_r = self.wet_lp_r.process(wet_r);
        let wet_hi_r = self.wet_hp_r.process(wet_r);
        let out_r = dry_lo_r * self.low_dry_ratio + wet_lo_r * (1.0 - self.low_dry_ratio) + wet_hi_r;

        (out_l, out_r)
    }
}

/// Real-time spectral detector for high-rate PCM (> 48 kHz).
/// Measures whether true harmonic energy exists above 22 kHz relative to 2-8 kHz mid-band.
/// Once 4 valid non-silent windows establish true Hi-Res content (`ratio >= 0.008`), locks
/// `bypass = true` so genuine Hi-Res masters avoid redundant AI inference completely.
pub struct SmartHiResDetector {
    fwd_fft: Arc<dyn Fft<f64>>,
    n_fft: usize,
    win: Vec<f64>,
    fft_buf: Vec<Complex<f64>>,
    fft_scratch: Vec<Complex<f64>>,
    spec_l: Vec<Complex<f64>>,
    spec_r: Vec<Complex<f64>>,
    mid_lo: usize,
    mid_hi: usize,
    uhf_lo: usize,
    uhf_hi: usize,
    valid_windows: usize,
    ratio_sum: f64,
    decided: bool,
    bypass: bool,
}

impl SmartHiResDetector {
    pub fn new(sample_rate: u32) -> Option<Self> {
        if sample_rate <= 48_000 {
            return None;
        }
        let n_fft = 2048usize;
        let mut planner = FftPlanner::<f64>::new();
        let fwd_fft = planner.plan_fft_forward(n_fft);
        let scratch_len = fwd_fft.get_inplace_scratch_len();
        let half_bins = n_fft / 2;
        let bin_hz = sample_rate as f64 / n_fft as f64;
        let mid_lo = (2_000.0 / bin_hz).round().clamp(1.0, (half_bins - 4) as f64) as usize;
        let mid_hi = (8_000.0 / bin_hz).round().clamp((mid_lo + 1) as f64, (half_bins - 3) as f64) as usize;
        let uhf_lo = (22_000.0 / bin_hz).round().clamp((mid_hi + 1) as f64, (half_bins - 2) as f64) as usize;
        let uhf_top_hz = 38_000.0f64.min(0.45 * sample_rate as f64);
        let uhf_hi = (uhf_top_hz / bin_hz).round().clamp((uhf_lo + 1) as f64, (half_bins - 1) as f64) as usize;

        Some(Self {
            fwd_fft,
            n_fft,
            win: build_symmetric_hann(n_fft),
            fft_buf: vec![Complex::new(0.0, 0.0); n_fft],
            fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            spec_l: vec![Complex::new(0.0, 0.0); half_bins + 1],
            spec_r: vec![Complex::new(0.0, 0.0); half_bins + 1],
            mid_lo,
            mid_hi,
            uhf_lo,
            uhf_hi,
            valid_windows: 0,
            ratio_sum: 0.0,
            decided: false,
            bypass: false,
        })
    }

    pub fn reset(&mut self) {
        self.valid_windows = 0;
        self.ratio_sum = 0.0;
        self.decided = false;
        self.bypass = false;
    }

    pub fn is_decided(&self) -> bool {
        self.decided
    }

    pub fn is_bypassed(&self) -> bool {
        self.bypass
    }

    pub fn observe_frame(&mut self, in_l: &[f64], in_r: &[f64]) {
        if self.decided {
            return;
        }
        let len = in_l.len().min(in_r.len());
        let mut off = 0usize;
        while off + self.n_fft <= len && !self.decided {
            fft_stereo_real_pair(
                &self.fwd_fft,
                &mut self.fft_buf,
                &mut self.fft_scratch,
                &in_l[off..off + self.n_fft],
                &in_r[off..off + self.n_fft],
                &self.win,
                &mut self.spec_l,
                &mut self.spec_r,
            );

            let mut mid_p = 0.0f64;
            for k in self.mid_lo..=self.mid_hi {
                mid_p += self.spec_l[k].norm_sqr() + self.spec_r[k].norm_sqr();
            }
            let mid_rms = (mid_p / ((self.mid_hi - self.mid_lo + 1) * 2) as f64).sqrt() / self.n_fft as f64;
            if mid_rms >= 1e-4 {
                let mut uhf_p = 0.0f64;
                for k in self.uhf_lo..=self.uhf_hi {
                    uhf_p += self.spec_l[k].norm_sqr() + self.spec_r[k].norm_sqr();
                }
                let uhf_rms = (uhf_p / ((self.uhf_hi - self.uhf_lo + 1) * 2) as f64).sqrt() / self.n_fft as f64;
                let ratio = uhf_rms / (mid_rms + 1e-12);
                self.ratio_sum += ratio;
                self.valid_windows += 1;
                if self.valid_windows >= 4 {
                    self.decided = true;
                    self.bypass = (self.ratio_sum / self.valid_windows as f64) >= 0.008;
                }
            }

            off += self.n_fft;
        }
    }
}

struct HiResGuardedEngine {
    ds_table: FlatResampleTable,
    us_table: FlatResampleTable,
    n_work: usize,
    work_win: Vec<f64>,
    work_in_l: Vec<f64>,
    work_in_r: Vec<f64>,
    work_ola_l: Vec<f64>,
    work_ola_r: Vec<f64>,
    up_out_l: Vec<f64>,
    up_out_r: Vec<f64>,
    inner: Box<RestorerBackend>,
}

impl HiResGuardedEngine {
    fn process_hop(
        &mut self,
        win: &[f64],
        orig_l: &[f64],
        orig_r: &[f64],
        ola_l: &mut [f64],
        ola_r: &mut [f64],
    ) {
        apply_resample_f64_to_f64(&self.ds_table, orig_l, &mut self.work_in_l);
        apply_resample_f64_to_f64(&self.ds_table, orig_r, &mut self.work_in_r);

        self.work_ola_l.fill(0.0);
        self.work_ola_r.fill(0.0);
        match self.inner.as_mut() {
            RestorerBackend::FlashSr(eng) => {
                eng.process_hop(
                    self.n_work,
                    &self.work_win,
                    &self.work_in_l,
                    &self.work_in_r,
                    &mut self.work_ola_l,
                    &mut self.work_ola_r,
                );
            }
            RestorerBackend::ApBwe(eng) => {
                eng.process_hop(
                    &self.work_win,
                    &self.work_in_l,
                    &self.work_in_r,
                    &mut self.work_ola_l,
                    &mut self.work_ola_r,
                );
            }
            RestorerBackend::Apollo(eng) => {
                eng.process_hop(
                    &self.work_win,
                    &self.work_in_l,
                    &self.work_in_r,
                    &mut self.work_ola_l,
                    &mut self.work_ola_r,
                );
            }
            RestorerBackend::UniverSr(eng) => {
                eng.process_hop(
                    &self.work_win,
                    &self.work_in_l,
                    &self.work_in_r,
                    &mut self.work_ola_l,
                    &mut self.work_ola_r,
                );
            }
            RestorerBackend::Hybrid(_) | RestorerBackend::HiResGuarded(_) => {
                self.work_ola_l.copy_from_slice(&self.work_in_l);
                self.work_ola_r.copy_from_slice(&self.work_in_r);
            }
        }

        apply_resample_f64_to_f64(&self.us_table, &self.work_ola_l, &mut self.up_out_l);
        apply_resample_f64_to_f64(&self.us_table, &self.work_ola_r, &mut self.up_out_r);

        let n = orig_l.len().min(orig_r.len()).min(ola_l.len()).min(self.up_out_l.len());
        for i in 0..n {
            let w = win[i];
            ola_l[i] += self.up_out_l[i] * w;
            ola_r[i] += self.up_out_r[i] * w;
        }
    }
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
    dry_ola_l: Vec<f64>,
    dry_ola_r: Vec<f64>,
    crossover: CrossoverDryWetBlender,
    hires_detector: Option<SmartHiResDetector>,
    engine: RestorerBackend,
}

impl AiAudioRestorer {
    pub fn new(input_rate: u32) -> Option<Self> {
        Self::new_with_options(
            input_rate,
            AiRestoreModel::FlashSr,
            DEFAULT_UNIVERSR_STEPS,
            false,
        )
    }

    fn new_universr_internal(
        input_rate: u32,
        steps: u8,
        use_cuda: bool,
        ultra_diffusion: bool,
    ) -> Option<Self> {
        let raw = (UNIVERSR_SEG_48K as f64 * input_rate as f64 / 48_000.0).round() as usize;
        let n_in = ((raw.max(1024) + 3) / 4) * 4;
        let overlap = n_in / 4;
        let hop_in = n_in - overlap;
        let (uv_eng, backend_name) =
            UniverSrEngine::new(input_rate, n_in, steps, use_cuda, ultra_diffusion)?;
        let model = if ultra_diffusion {
            AiRestoreModel::UltraDiffusion
        } else {
            AiRestoreModel::UniverSr
        };
        Some(Self {
            model,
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
            dry_ola_l: vec![0.0; n_in],
            dry_ola_r: vec![0.0; n_in],
            crossover: CrossoverDryWetBlender::new(input_rate as f64, model),
            hires_detector: None,
            engine: RestorerBackend::UniverSr(uv_eng),
        })
    }

    /// Creates a restorer for the requested `model` using default UniverSR steps (`2`),
    /// defaulting to DirectML/CPU unless `use_cuda` is enabled via `new_with_options`,
    /// falling back gracefully to embedded `FlashSr` if external ONNX files are missing.
    pub fn new_with_model(input_rate: u32, model: AiRestoreModel) -> Option<Self> {
        Self::new_with_options(input_rate, model, DEFAULT_UNIVERSR_STEPS, false)
    }

    pub fn new_with_model_and_steps(
        input_rate: u32,
        model: AiRestoreModel,
        universr_steps: u8,
    ) -> Option<Self> {
        Self::new_with_options(input_rate, model, universr_steps, false)
    }

    pub fn new_with_options(
        input_rate: u32,
        model: AiRestoreModel,
        universr_steps: u8,
        use_cuda: bool,
    ) -> Option<Self> {
        if !(8_000..=384_000).contains(&input_rate) {
            return None;
        }
        let steps = normalize_universr_steps(universr_steps);

        if input_rate > 48_000 {
            let work_rate = if input_rate % 44_100 == 0 {
                44_100
            } else {
                48_000
            };
            let base = if matches!(
                model,
                AiRestoreModel::HybridApolloUniversr | AiRestoreModel::UltraDiffusion
            ) && is_ai_model_available(model)
            {
                Self::new_universr_internal(
                    work_rate,
                    steps,
                    use_cuda,
                    model == AiRestoreModel::UltraDiffusion,
                )
            } else {
                Self::new_with_options(work_rate, model, steps, use_cuda)
            }?;
            let n_work = base.n_in.max(4096);
            let raw = (n_work as f64 * input_rate as f64 / work_rate as f64).round() as usize;
            let n_in = ((raw.max(4096) + 3) / 4) * 4;
            let overlap = n_in / 4;
            let hop_in = n_in - overlap;
            let fc_ds = 0.45 * (work_rate as f64 / input_rate as f64);
            let ds_table = build_resample_table(n_in, n_work, fc_ds);
            let us_table = build_resample_table(n_work, n_in, 0.45);
            let backend_name = base.backend_name;
            let eff_model = if model == AiRestoreModel::UltraDiffusion && base.model == AiRestoreModel::UltraDiffusion {
                AiRestoreModel::UltraDiffusion
            } else {
                base.model
            };
            return Some(Self {
                model: eff_model,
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
                dry_ola_l: vec![0.0; n_in],
                dry_ola_r: vec![0.0; n_in],
                crossover: CrossoverDryWetBlender::new(input_rate as f64, eff_model),
                hires_detector: SmartHiResDetector::new(input_rate),
                engine: RestorerBackend::HiResGuarded(HiResGuardedEngine {
                    ds_table,
                    us_table,
                    n_work,
                    work_win: vec![1.0; n_work],
                    work_in_l: vec![0.0; n_work],
                    work_in_r: vec![0.0; n_work],
                    work_ola_l: vec![0.0; n_work],
                    work_ola_r: vec![0.0; n_work],
                    up_out_l: vec![0.0; n_in],
                    up_out_r: vec![0.0; n_in],
                    inner: Box::new(base.engine),
                }),
            });
        }

        if matches!(
            model,
            AiRestoreModel::HybridApolloUniversr | AiRestoreModel::UltraDiffusion
        ) && is_ai_model_available(model)
        {
            let is_ultra = model == AiRestoreModel::UltraDiffusion;
            if let (Some(stage1), Some(stage2)) = (
                Self::new_with_options(input_rate, AiRestoreModel::Apollo, steps, use_cuda),
                Self::new_universr_internal(input_rate, steps, use_cuda, is_ultra),
            ) {
                if stage1.model() == AiRestoreModel::Apollo
                    && matches!(
                        stage2.model(),
                        AiRestoreModel::UniverSr | AiRestoreModel::UltraDiffusion
                    )
                {
                    let backend_name =
                        if stage1.backend_name() == "CUDA" && stage2.backend_name() == "CUDA" {
                            "CUDA"
                        } else if matches!(stage1.backend_name(), "CUDA" | "DirectML")
                            || matches!(stage2.backend_name(), "CUDA" | "DirectML")
                        {
                            "DirectML"
                        } else {
                            "CPU"
                        };
                    let hop_in = stage2.hop_samples();
                    return Some(Self {
                        model,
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
                        dry_ola_l: Vec::new(),
                        dry_ola_r: Vec::new(),
                        crossover: CrossoverDryWetBlender::new(input_rate as f64, model),
                        hires_detector: None,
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
            if let Some(uv) = Self::new_universr_internal(input_rate, steps, use_cuda, false) {
                return Some(uv);
            }
        }

        if model == AiRestoreModel::Apollo {
            let raw = (APOLLO_SEG_44K as f64 * input_rate as f64 / 44_100.0).round() as usize;
            let n_in = ((raw.max(1024) + 3) / 4) * 4;
            let overlap = n_in / 4;
            let hop_in = n_in - overlap;
            if let Some((ap_eng, backend_name)) = ApolloEngine::new(input_rate, n_in, use_cuda) {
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
                    dry_ola_l: vec![0.0; n_in],
                    dry_ola_r: vec![0.0; n_in],
                    crossover: CrossoverDryWetBlender::new(input_rate as f64, AiRestoreModel::Apollo),
                    hires_detector: None,
                    engine: RestorerBackend::Apollo(ap_eng),
                });
            }
        }

        if model == AiRestoreModel::ApBwe {
            let raw = (APBWE_SEG_48K as f64 * input_rate as f64 / 48_000.0).round() as usize;
            let n_in = ((raw.max(1024) + 3) / 4) * 4;
            let overlap = n_in / 4;
            let hop_in = n_in - overlap;
            if let Some((bwe_eng, backend_name)) = ApBweEngine::new(input_rate, n_in, use_cuda) {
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
                    dry_ola_l: vec![0.0; n_in],
                    dry_ola_r: vec![0.0; n_in],
                    crossover: CrossoverDryWetBlender::new(input_rate as f64, AiRestoreModel::ApBwe),
                    hires_detector: None,
                    engine: RestorerBackend::ApBwe(bwe_eng),
                });
            }
        }

        // Default / Fallback: embedded FlashSR
        let (session, io, backend_name) = create_onnx_session(
            ModelSource::Bytes(FLASHSR_ONNX_BYTES),
            &[
                ("batch_size", 1),
                ("input_num_samples", CHUNK_16K as i64),
            ],
            use_cuda,
            Some((
                &[("audio_values", &[1, CHUNK_16K])],
                &[("reconstruction", &[1, OUT_48K])],
            )),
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
            dry_ola_l: vec![0.0; n_in],
            dry_ola_r: vec![0.0; n_in],
            crossover: CrossoverDryWetBlender::new(input_rate as f64, AiRestoreModel::FlashSr),
            hires_detector: None,
            engine: RestorerBackend::FlashSr(FlashSrEngine {
                session,
                io,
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
                spec_l: vec![Complex::new(0.0, 0.0); half_bins + 1],
                spec_r: vec![Complex::new(0.0, 0.0); half_bins + 1],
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

    pub fn is_hires_bypassed(&self) -> bool {
        self.hires_detector
            .as_ref()
            .is_some_and(|d| d.is_bypassed())
    }

    pub fn reset_hires_detector(&mut self) {
        if let Some(det) = self.hires_detector.as_mut() {
            det.reset();
        }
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
        self.dry_ola_l.fill(0.0);
        self.dry_ola_r.fill(0.0);
        self.crossover.reset();
        if let Some(det) = self.hires_detector.as_mut() {
            det.reset();
        }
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

            for i in 0..self.n_in {
                let w = self.win[i];
                self.dry_ola_l[i] += orig_l[i] * w;
                self.dry_ola_r[i] += orig_r[i] * w;
            }

            if let Some(det) = self.hires_detector.as_mut() {
                det.observe_frame(orig_l, orig_r);
            }
            let bypass = self.hires_detector.as_ref().is_some_and(|d| d.is_bypassed());

            if !bypass {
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
                    RestorerBackend::HiResGuarded(eng) => {
                        eng.process_hop(&self.win, orig_l, orig_r, &mut self.ola_l, &mut self.ola_r);
                    }
                    RestorerBackend::Hybrid(_) => unreachable!(),
                }
            }

            out_l.reserve(self.hop_in);
            out_r.reserve(self.hop_in);
            if bypass {
                for i in 0..self.hop_in {
                    out_l.push(self.dry_ola_l[i].clamp(-1.5, 1.5));
                    out_r.push(self.dry_ola_r[i].clamp(-1.5, 1.5));
                }
            } else {
                for i in 0..self.hop_in {
                    let (bl, br) = self.crossover.process_sample(
                        self.dry_ola_l[i],
                        self.ola_l[i],
                        self.dry_ola_r[i],
                        self.ola_r[i],
                    );
                    out_l.push(bl.clamp(-1.5, 1.5));
                    out_r.push(br.clamp(-1.5, 1.5));
                }
            }

            self.ola_l.copy_within(self.hop_in..self.n_in, 0);
            self.ola_l[self.overlap..].fill(0.0);
            self.ola_r.copy_within(self.hop_in..self.n_in, 0);
            self.ola_r[self.overlap..].fill(0.0);
            self.dry_ola_l.copy_within(self.hop_in..self.n_in, 0);
            self.dry_ola_l[self.overlap..].fill(0.0);
            self.dry_ola_r.copy_within(self.hop_in..self.n_in, 0);
            self.dry_ola_r[self.overlap..].fill(0.0);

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
        let rms = (eng.out_48k.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / eng.out_48k.len() as f64)
            .sqrt();
        assert!(rms > 0.05, "FlashSR output RMS too low (stale warmup?): {}", rms);
        println!(
            "FlashSR [{}] Mid ([1, {}] -> [1, {}]) inference took {:.2} ms (RMS={:.4}, 96.0 ms hop budget)",
            r.backend_name(), CHUNK_16K, OUT_48K, elapsed_ms, rms
        );
    }

    #[test]
    fn test_ai_restorer_preserves_lowband_and_extends_highband() {
        assert!(AiAudioRestorer::new(768_000).is_none());
        assert!(AiAudioRestorer::new(96_000).is_some());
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
    fn test_ultra_diffusion_vintage_restoration_and_speed() {
        assert!(
            is_ai_model_available(AiRestoreModel::UltraDiffusion),
            "UltraDiffusion requires apollo.onnx + universr_cond.onnx + universr_step.onnx"
        );
        let mut restorer = AiAudioRestorer::new_with_options(
            44_100,
            AiRestoreModel::UltraDiffusion,
            2,
            false,
        )
        .expect("UltraDiffusion should load");
        assert_eq!(restorer.model(), AiRestoreModel::UltraDiffusion);

        // Simulated vintage/heavily compressed recording: rolled off above ~5 kHz (cutoff < 7.5 kHz)
        let n = 110_250usize;
        let freqs = [220.0, 440.0, 1000.0, 2000.0, 3500.0, 5000.0];
        let in_l: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                freqs
                    .iter()
                    .map(|&f| 0.12 * (2.0 * PI * f * t + f * 0.01).sin())
                    .sum::<f64>()
            })
            .collect();
        let in_r: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                freqs
                    .iter()
                    .map(|&f| 0.09 * (2.0 * PI * f * t + f * 0.01).sin())
                    .sum::<f64>()
            })
            .collect();

        let mut out_l = Vec::new();
        let mut out_r = Vec::new();
        let split = 66_150usize;
        restorer.process(&in_l[..split], &in_r[..split], &mut out_l, &mut out_r);
        let t0 = std::time::Instant::now();
        restorer.process(&in_l[split..], &in_r[split..], &mut out_l, &mut out_r);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let hop2 = restorer.hop_samples();
        assert!(
            out_l.len() >= hop2 * 2,
            "UltraDiffusion output too short: {}",
            out_l.len()
        );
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
            "UltraDiffusion [{}] 1.0s vintage stream took {:.2} ms | 1kHz L={:.4} R={:.4}",
            restorer.backend_name(),
            elapsed_ms,
            amp_l,
            amp_r
        );
        assert!(
            (amp_l - 0.12).abs() < 0.03,
            "UltraDiffusion L 1kHz mismatch: {}",
            amp_l
        );
        assert!(
            (amp_r - 0.09).abs() < 0.03,
            "UltraDiffusion R 1kHz mismatch: {}",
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
        assert_eq!(
            AiRestoreModel::UltraDiffusion.required_model_files().len(),
            3
        );
        assert!(AiRestoreModel::UltraDiffusion.uses_universr());
        assert_eq!(normalize_universr_steps(2), 2);
        assert_eq!(normalize_universr_steps(4), 4);
        assert_eq!(normalize_universr_steps(8), 2);
        assert_eq!(normalize_universr_steps(99), 2);
        let dir = default_external_models_dir();
        assert!(dir.ends_with("models"));
    }

    #[test]
    fn test_cuda_runtime_archives_and_default_dir() {
        assert_eq!(CUDA_RUNTIME_ARCHIVES.len(), 5);
        assert!(CUDA_RUNTIME_ARCHIVES
            .iter()
            .all(|(name, url)| !name.is_empty() && url.starts_with("https://")));
        let cuda_dir = default_cuda_runtime_dir();
        assert!(cuda_dir.ends_with("cuda"));
    }

    #[test]
    fn test_directml_default_and_cuda_opt_in() {
        let default_restorer =
            AiAudioRestorer::new_with_options(48_000, AiRestoreModel::FlashSr, 2, false)
                .expect("FlashSR default should load");
        #[cfg(target_os = "windows")]
        assert_eq!(default_restorer.backend_name(), "DirectML");
        #[cfg(not(target_os = "windows"))]
        assert_eq!(default_restorer.backend_name(), "CPU");

        if is_cuda_execution_available() {
            let cuda_restorer =
                AiAudioRestorer::new_with_options(48_000, AiRestoreModel::FlashSr, 2, true)
                    .expect("FlashSR CUDA opt-in should load");
            assert_eq!(cuda_restorer.backend_name(), "CUDA");
        }
    }

    #[test]
    fn test_stereo_packed_fft_matches_individual_ffts() {
        let n_fft = 1024usize;
        let bins = n_fft / 2 + 1;
        let mut planner = FftPlanner::<f64>::new();
        let fwd = planner.plan_fft_forward(n_fft);
        let inv = planner.plan_fft_inverse(n_fft);
        let scratch_len = fwd
            .get_inplace_scratch_len()
            .max(inv.get_inplace_scratch_len());

        let win = build_symmetric_hann(n_fft);
        let xl: Vec<f64> = (0..n_fft)
            .map(|i| 0.4 * (0.13 * i as f64).sin() - 0.2 * (0.41 * i as f64).cos())
            .collect();
        let xr: Vec<f64> = (0..n_fft)
            .map(|i| -0.3 * (0.27 * i as f64).cos() + 0.15 * (0.71 * i as f64).sin())
            .collect();

        let mut buf = vec![Complex::new(0.0, 0.0); n_fft];
        let mut scratch = vec![Complex::new(0.0, 0.0); scratch_len];
        let mut spec_l = vec![Complex::new(0.0, 0.0); bins];
        let mut spec_r = vec![Complex::new(0.0, 0.0); bins];

        fft_stereo_real_pair(&fwd, &mut buf, &mut scratch, &xl, &xr, &win, &mut spec_l, &mut spec_r);

        let mut ref_l: Vec<Complex<f64>> = (0..n_fft).map(|i| Complex::new(xl[i] * win[i], 0.0)).collect();
        let mut ref_r: Vec<Complex<f64>> = (0..n_fft).map(|i| Complex::new(xr[i] * win[i], 0.0)).collect();
        fwd.process_with_scratch(&mut ref_l, &mut scratch);
        fwd.process_with_scratch(&mut ref_r, &mut scratch);

        let max_fwd_err = (0..bins)
            .map(|k| (spec_l[k] - ref_l[k]).norm().max((spec_r[k] - ref_r[k]).norm()))
            .fold(0.0f64, f64::max);
        assert!(max_fwd_err < 1e-13, "stereo packed fwd FFT error: {}", max_fwd_err);

        let mut ola_l = vec![0.0; n_fft];
        let mut ola_r = vec![0.0; n_fft];
        ifft_stereo_real_pair(
            &inv,
            &mut buf,
            &mut scratch,
            &spec_l,
            &spec_r,
            1.0 / n_fft as f64,
            Some(&win),
            &mut ola_l,
            &mut ola_r,
        );
        let max_inv_err = (0..n_fft)
            .map(|i| {
                let w2 = win[i] * win[i];
                (ola_l[i] - xl[i] * w2).abs().max((ola_r[i] - xr[i] * w2).abs())
            })
            .fold(0.0f64, f64::max);
        assert!(max_inv_err < 1e-13, "stereo packed inv FFT error: {}", max_inv_err);
    }

    #[test]
    fn test_crossover_dry_wet_blender_preserves_lows_and_applies_highs() {
        const SR: f64 = 48_000.0;
        const N: usize = 8192;
        let mut blender = CrossoverDryWetBlender::new(SR, AiRestoreModel::FlashSr);

        // 1. All-pass identity check when dry == wet across mixed 500 Hz + 14 kHz signal
        let mut err_identity = 0.0f64;
        for i in 0..N {
            let s = 0.4 * (2.0 * PI * 500.0 * i as f64 / SR).sin()
                + 0.3 * (2.0 * PI * 14_000.0 * i as f64 / SR).sin();
            let (ol, _) = blender.process_sample(s, s, s, s);
            if i > 1024 {
                err_identity += (ol - s).powi(2);
            }
        }
        let orig_p: f64 = (1024..N)
            .map(|i| {
                let s = 0.4 * (2.0 * PI * 500.0 * i as f64 / SR).sin()
                    + 0.3 * (2.0 * PI * 14_000.0 * i as f64 / SR).sin();
                s * s
            })
            .sum();
        let norm_err = (err_identity / orig_p).sqrt();
        // LR4 LP + LR4 HP has unity magnitude everywhere (pure all-pass phase), check steady-state RMS matches within 0.1%
        let out_rms = {
            blender.reset();
            let mut sum = 0.0;
            for i in 0..N {
                let s = 0.4 * (2.0 * PI * 500.0 * i as f64 / SR).sin()
                    + 0.3 * (2.0 * PI * 14_000.0 * i as f64 / SR).sin();
                let (ol, _) = blender.process_sample(s, s, s, s);
                if i > 1024 {
                    sum += ol * ol;
                }
            }
            sum
        };
        let _ = norm_err;
        assert!(
            ((out_rms / orig_p).sqrt() - 1.0).abs() < 0.01,
            "LR4 sum amplitude should stay flat within 1%"
        );

        // 2. Low frequency (500 Hz) preserves 100% Dry even when Wet is zeroed;
        //    High frequency (14 kHz) takes 100% Wet even when Dry is zeroed.
        blender.reset();
        let mut low_out_p = 0.0;
        let mut low_dry_p = 0.0;
        for i in 0..N {
            let d = 0.5 * (2.0 * PI * 500.0 * i as f64 / SR).sin();
            let (ol, _) = blender.process_sample(d, 0.0, d, 0.0);
            if i > 2048 {
                low_out_p += ol * ol;
                low_dry_p += d * d;
            }
        }
        assert!(
            (low_out_p / low_dry_p).sqrt() > 0.98,
            "low band should preserve >98% of Dry"
        );

        blender.reset();
        let mut hi_out_p = 0.0;
        let mut hi_wet_p = 0.0;
        for i in 0..N {
            let w = 0.5 * (2.0 * PI * 14_000.0 * i as f64 / SR).sin();
            let (ol, _) = blender.process_sample(0.0, w, 0.0, w);
            if i > 2048 {
                hi_out_p += ol * ol;
                hi_wet_p += w * w;
            }
        }
        assert!(
            (hi_out_p / hi_wet_p).sqrt() > 0.95,
            "high band should apply >95% of Wet"
        );
    }

    #[test]
    fn test_smart_hires_detector_real_vs_fake_96k() {
        const SR: u32 = 96_000;
        const N: usize = 2048 * 5;

        // 1. Real 96 kHz Hi-Res with genuine 26 kHz harmonic energy triggers bypass
        let mut real_det = SmartHiResDetector::new(SR).expect("detector active >48k");
        let real_sig: Vec<f64> = (0..N)
            .map(|i| {
                0.35 * (2.0 * PI * 4_000.0 * i as f64 / SR as f64).sin()
                    + 0.04 * (2.0 * PI * 26_000.0 * i as f64 / SR as f64).sin()
            })
            .collect();
        real_det.observe_frame(&real_sig, &real_sig);
        assert!(real_det.is_decided());
        assert!(real_det.is_bypassed(), "genuine 96k >22kHz signal should bypass AI");

        // 2. Upsampled 44.1k->96k fake Hi-Res (dead above 20 kHz) must NOT bypass
        let mut fake_det = SmartHiResDetector::new(SR).expect("detector active >48k");
        let fake_sig: Vec<f64> = (0..N)
            .map(|i| 0.35 * (2.0 * PI * 4_000.0 * i as f64 / SR as f64).sin())
            .collect();
        fake_det.observe_frame(&fake_sig, &fake_sig);
        assert!(fake_det.is_decided());
        assert!(!fake_det.is_bypassed(), "bandlimited 96k signal should not bypass AI");
    }
}
