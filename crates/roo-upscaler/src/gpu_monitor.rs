use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

fn extract_gpu_engine_key(instance_name: &str) -> &str {
    if let Some(pos) = instance_name.find("_luid_") {
        &instance_name[pos + 1..]
    } else if let Some(pos) = instance_name.find("luid_") {
        &instance_name[pos..]
    } else {
        instance_name
    }
}

pub fn aggregate_gpu_engine_utilization<'a, I>(samples: I) -> u8
where
    I: IntoIterator<Item = (&'a str, f64)>,
{
    let mut per_engine: HashMap<&'a str, f64> = HashMap::new();
    for (name, val) in samples {
        if !val.is_finite() || val < 0.0 {
            continue;
        }
        let key = extract_gpu_engine_key(name);
        *per_engine.entry(key).or_insert(0.0) += val;
    }
    let max_pct = per_engine.into_values().fold(0.0_f64, f64::max);
    max_pct.clamp(0.0, 100.0).round() as u8
}

pub fn compute_process_cpu_utilization_pct(
    prev_proc_kernel: u64,
    prev_proc_user: u64,
    prev_sys_kernel: u64,
    prev_sys_user: u64,
    cur_proc_kernel: u64,
    cur_proc_user: u64,
    cur_sys_kernel: u64,
    cur_sys_user: u64,
) -> Option<u8> {
    let d_proc_kernel = cur_proc_kernel.checked_sub(prev_proc_kernel)?;
    let d_proc_user = cur_proc_user.checked_sub(prev_proc_user)?;
    let d_sys_kernel = cur_sys_kernel.checked_sub(prev_sys_kernel)?;
    let d_sys_user = cur_sys_user.checked_sub(prev_sys_user)?;
    let sys_total = d_sys_kernel.saturating_add(d_sys_user);
    if sys_total == 0 {
        return None;
    }
    let proc_total = d_proc_kernel.saturating_add(d_proc_user);
    let pct = ((proc_total as f64 / sys_total as f64) * 100.0)
        .clamp(0.0, 100.0)
        .round() as u8;
    Some(pct)
}

pub struct GpuMonitor {
    utilization_pct: Arc<AtomicU8>,
    available: Arc<AtomicBool>,
    cpu_utilization_pct: Arc<AtomicU8>,
    cpu_available: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    cpu_worker: Option<JoinHandle<()>>,
}

impl GpuMonitor {
    pub fn start() -> Self {
        let utilization_pct = Arc::new(AtomicU8::new(0));
        let available = Arc::new(AtomicBool::new(false));
        let cpu_utilization_pct = Arc::new(AtomicU8::new(0));
        let cpu_available = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::new(AtomicBool::new(false));

        #[cfg(target_os = "windows")]
        let worker = {
            let util = Arc::clone(&utilization_pct);
            let avail = Arc::clone(&available);
            let stop = Arc::clone(&stop_flag);
            thread::Builder::new()
                .name("roo-gpu-mon".to_string())
                .spawn(move || win_pdh_loop(util, avail, stop))
                .ok()
        };
        #[cfg(not(target_os = "windows"))]
        let worker = None;

        #[cfg(target_os = "windows")]
        let cpu_worker = {
            let cpu_util = Arc::clone(&cpu_utilization_pct);
            let cpu_avail = Arc::clone(&cpu_available);
            let stop = Arc::clone(&stop_flag);
            thread::Builder::new()
                .name("roo-cpu-mon".to_string())
                .spawn(move || win_cpu_loop(cpu_util, cpu_avail, stop))
                .ok()
        };
        #[cfg(not(target_os = "windows"))]
        let cpu_worker = None;

        Self {
            utilization_pct,
            available,
            cpu_utilization_pct,
            cpu_available,
            stop_flag,
            worker,
            cpu_worker,
        }
    }

    pub fn current_utilization_pct(&self) -> Option<u8> {
        if self.available.load(Ordering::Relaxed) {
            Some(self.utilization_pct.load(Ordering::Relaxed))
        } else {
            None
        }
    }

    pub fn current_cpu_utilization_pct(&self) -> Option<u8> {
        if self.cpu_available.load(Ordering::Relaxed) {
            Some(self.cpu_utilization_pct.load(Ordering::Relaxed))
        } else {
            None
        }
    }
}

impl Drop for GpuMonitor {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        if let Some(h) = self.cpu_worker.take() {
            let _ = h.join();
        }
    }
}

#[cfg(target_os = "windows")]
fn win_cpu_loop(util: Arc<AtomicU8>, avail: Arc<AtomicBool>, stop: Arc<AtomicBool>) {
    use windows::core::{s, w};
    use windows::Win32::Foundation::FreeLibrary;
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RawFileTime {
        low: u32,
        high: u32,
    }

    impl RawFileTime {
        fn to_u64(self) -> u64 {
            ((self.high as u64) << 32) | (self.low as u64)
        }
    }

    type FnGetSystemTimes =
        unsafe extern "system" fn(*mut RawFileTime, *mut RawFileTime, *mut RawFileTime) -> i32;
    type FnGetCurrentProcess = unsafe extern "system" fn() -> *mut core::ffi::c_void;
    type FnGetProcessTimes = unsafe extern "system" fn(
        *mut core::ffi::c_void,
        *mut RawFileTime,
        *mut RawFileTime,
        *mut RawFileTime,
        *mut RawFileTime,
    ) -> i32;

    let Ok(hmod) = (unsafe { LoadLibraryW(w!("kernel32.dll")) }) else {
        return;
    };
    let get_system_times: Option<FnGetSystemTimes> = unsafe {
        GetProcAddress(hmod, s!("GetSystemTimes")).map(|f| std::mem::transmute(f))
    };
    let get_current_process: Option<FnGetCurrentProcess> = unsafe {
        GetProcAddress(hmod, s!("GetCurrentProcess")).map(|f| std::mem::transmute(f))
    };
    let get_process_times: Option<FnGetProcessTimes> = unsafe {
        GetProcAddress(hmod, s!("GetProcessTimes")).map(|f| std::mem::transmute(f))
    };
    let (Some(get_system_times), Some(get_current_process), Some(get_process_times)) =
        (get_system_times, get_current_process, get_process_times)
    else {
        unsafe {
            let _ = FreeLibrary(hmod);
        }
        return;
    };

    let proc_handle = unsafe { get_current_process() };

    let sample_times = || -> Option<(u64, u64, u64, u64)> {
        let mut sys_idle = RawFileTime::default();
        let mut sys_kernel = RawFileTime::default();
        let mut sys_user = RawFileTime::default();
        let ok_sys = unsafe { get_system_times(&mut sys_idle, &mut sys_kernel, &mut sys_user) };

        let mut proc_creation = RawFileTime::default();
        let mut proc_exit = RawFileTime::default();
        let mut proc_kernel = RawFileTime::default();
        let mut proc_user = RawFileTime::default();
        let ok_proc = unsafe {
            get_process_times(
                proc_handle,
                &mut proc_creation,
                &mut proc_exit,
                &mut proc_kernel,
                &mut proc_user,
            )
        };
        if ok_sys == 0 || ok_proc == 0 {
            None
        } else {
            Some((
                proc_kernel.to_u64(),
                proc_user.to_u64(),
                sys_kernel.to_u64(),
                sys_user.to_u64(),
            ))
        }
    };

    let Some(mut prev) = sample_times() else {
        unsafe {
            let _ = FreeLibrary(hmod);
        }
        return;
    };

    while !stop.load(Ordering::Relaxed) {
        for _ in 0..10 {
            if stop.load(Ordering::Relaxed) {
                unsafe {
                    let _ = FreeLibrary(hmod);
                }
                return;
            }
            thread::sleep(Duration::from_millis(100));
        }

        if let Some(cur) = sample_times() {
            if let Some(pct) = compute_process_cpu_utilization_pct(
                prev.0, prev.1, prev.2, prev.3, cur.0, cur.1, cur.2, cur.3,
            ) {
                util.store(pct, Ordering::Relaxed);
                avail.store(true, Ordering::Relaxed);
            }
            prev = cur;
        }
    }

    unsafe {
        let _ = FreeLibrary(hmod);
    }
}

#[cfg(target_os = "windows")]
fn win_pdh_loop(util: Arc<AtomicU8>, avail: Arc<AtomicBool>, stop: Arc<AtomicBool>) {
    use windows::core::{s, w, PCSTR, PCWSTR};
    use windows::Win32::Foundation::FreeLibrary;
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
    const PDH_MORE_DATA: i32 = 0x8000_07D2_u32 as i32;

    #[repr(C)]
    union PdhFmtValueUnion {
        long_value: i32,
        double_value: f64,
        large_value: i64,
        ansi_string: *mut u8,
        wide_string: *mut u16,
    }

    #[repr(C)]
    struct PdhFmtCounterValue {
        c_status: u32,
        val: PdhFmtValueUnion,
    }

    #[repr(C)]
    struct PdhFmtCounterValueItemW {
        sz_name: *mut u16,
        fmt_value: PdhFmtCounterValue,
    }

    type PdhOpenQueryWFn = unsafe extern "system" fn(*const u16, usize, *mut usize) -> i32;
    type PdhAddEnglishCounterWFn =
        unsafe extern "system" fn(usize, *const u16, usize, *mut usize) -> i32;
    type PdhCollectQueryDataFn = unsafe extern "system" fn(usize) -> i32;
    type PdhGetFormattedCounterArrayWFn =
        unsafe extern "system" fn(usize, u32, *mut u32, *mut u32, *mut u8) -> i32;
    type PdhCloseQueryFn = unsafe extern "system" fn(usize) -> i32;

    let Ok(hmod) = (unsafe { LoadLibraryW(w!("pdh.dll")) }) else {
        return;
    };
    let (Some(p_open), Some(p_add), Some(p_collect), Some(p_array), Some(p_close)) = (unsafe {
        (
            GetProcAddress(hmod, PCSTR(s!("PdhOpenQueryW").as_ptr())),
            GetProcAddress(hmod, PCSTR(s!("PdhAddEnglishCounterW").as_ptr())),
            GetProcAddress(hmod, PCSTR(s!("PdhCollectQueryData").as_ptr())),
            GetProcAddress(hmod, PCSTR(s!("PdhGetFormattedCounterArrayW").as_ptr())),
            GetProcAddress(hmod, PCSTR(s!("PdhCloseQuery").as_ptr())),
        )
    }) else {
        unsafe {
            let _ = FreeLibrary(hmod);
        }
        return;
    };

    let pdh_open: PdhOpenQueryWFn = unsafe { std::mem::transmute(p_open) };
    let pdh_add: PdhAddEnglishCounterWFn = unsafe { std::mem::transmute(p_add) };
    let pdh_collect: PdhCollectQueryDataFn = unsafe { std::mem::transmute(p_collect) };
    let pdh_array: PdhGetFormattedCounterArrayWFn = unsafe { std::mem::transmute(p_array) };
    let pdh_close: PdhCloseQueryFn = unsafe { std::mem::transmute(p_close) };

    let mut query: usize = 0;
    if unsafe { pdh_open(std::ptr::null(), 0, &mut query) } != 0 || query == 0 {
        unsafe {
            let _ = FreeLibrary(hmod);
        }
        return;
    }

    let counter_path: PCWSTR = w!(r"\GPU Engine(*)\Utilization Percentage");
    let mut counter: usize = 0;
    if unsafe { pdh_add(query, counter_path.as_ptr(), 0, &mut counter) } != 0 || counter == 0 {
        unsafe {
            pdh_close(query);
            let _ = FreeLibrary(hmod);
        }
        return;
    }

    let _ = unsafe { pdh_collect(query) };
    avail.store(true, Ordering::Relaxed);

    let mut buf: Vec<u8> = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(1000));
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if unsafe { pdh_collect(query) } != 0 {
            continue;
        }

        let mut buf_size: u32 = buf.len() as u32;
        let mut item_count: u32 = 0;
        let mut status = unsafe {
            pdh_array(
                counter,
                PDH_FMT_DOUBLE,
                &mut buf_size,
                &mut item_count,
                if buf.is_empty() {
                    std::ptr::null_mut()
                } else {
                    buf.as_mut_ptr()
                },
            )
        };
        if status == PDH_MORE_DATA {
            let needed = (buf_size as usize).max(4096) + 1024;
            buf.resize(needed, 0);
            buf_size = buf.len() as u32;
            item_count = 0;
            status = unsafe {
                pdh_array(
                    counter,
                    PDH_FMT_DOUBLE,
                    &mut buf_size,
                    &mut item_count,
                    buf.as_mut_ptr(),
                )
            };
        }
        if status != 0 || item_count == 0 {
            if status == 0 {
                util.store(0, Ordering::Relaxed);
            }
            continue;
        }

        let item_size = std::mem::size_of::<PdhFmtCounterValueItemW>();
        if (item_count as usize).saturating_mul(item_size) > buf.len() {
            continue;
        }
        let items = unsafe {
            std::slice::from_raw_parts(
                buf.as_ptr() as *const PdhFmtCounterValueItemW,
                item_count as usize,
            )
        };
        let mut pairs: Vec<(String, f64)> = Vec::with_capacity(items.len());
        for item in items {
            if item.fmt_value.c_status > 1 || item.sz_name.is_null() {
                continue;
            }
            let val = unsafe { item.fmt_value.val.double_value };
            if !val.is_finite() || val <= 0.0 {
                continue;
            }
            // Safe bounded wide-string read (max 512 UTF-16 code units)
            let mut len = 0usize;
            while len < 512 && unsafe { *item.sz_name.add(len) } != 0 {
                len += 1;
            }
            let wide = unsafe { std::slice::from_raw_parts(item.sz_name, len) };
            pairs.push((String::from_utf16_lossy(wide), val));
        }

        let pct = aggregate_gpu_engine_utilization(pairs.iter().map(|(k, v)| (k.as_str(), *v)));
        util.store(pct, Ordering::Relaxed);
    }

    unsafe {
        pdh_close(query);
        let _ = FreeLibrary(hmod);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aggregate_gpu_engine_utilization_picks_max_engine() {
        let samples = [
            ("pid_100_luid_0x0_phys_0_eng_0_engtype_3d", 4.2),
            ("pid_200_luid_0x0_phys_0_eng_0_engtype_3d", 1.8),
            ("pid_300_luid_0x0_phys_0_eng_4_engtype_compute", 22.4),
            ("pid_400_luid_0x0_phys_0_eng_4_engtype_compute", 5.3),
        ];
        // eng_0 = 6.0, eng_4 = 27.7 -> rounds to 28%
        assert_eq!(aggregate_gpu_engine_utilization(samples), 28);
        assert_eq!(aggregate_gpu_engine_utilization([]), 0);
    }

    #[test]
    fn test_compute_cpu_utilization_pct() {
        // proc delta = 45 + 105 = 150 ticks, sys delta = 800 + 200 = 1000 ticks => 15%
        assert_eq!(
            compute_process_cpu_utilization_pct(100, 200, 2000, 500, 145, 305, 2800, 700),
            Some(15)
        );
        // Idle process = 0%
        assert_eq!(
            compute_process_cpu_utilization_pct(100, 200, 2000, 500, 100, 200, 2800, 700),
            Some(0)
        );
        assert_eq!(
            compute_process_cpu_utilization_pct(100, 100, 100, 100, 100, 100, 100, 100),
            None
        );
    }
}
