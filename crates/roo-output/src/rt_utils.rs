#[cfg(target_os = "windows")]
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(target_os = "windows")]
use windows::core::{s, w, PCSTR, PCWSTR};
#[cfg(target_os = "windows")]
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

#[cfg(target_os = "windows")]
extern "system" {
    fn VirtualLock(lp_address: *const c_void, dw_size: usize) -> i32;
    fn VirtualUnlock(lp_address: *const c_void, dw_size: usize) -> i32;
}

/// Single-Producer Single-Consumer lock-free byte ring buffer backed by a fixed power-of-2
/// allocation (page-locked into physical RAM via `VirtualLock` on Windows).
pub(crate) struct SpscByteRing {
    buf: Box<[u8]>,
    mask: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
    #[cfg(target_os = "windows")]
    locked: bool,
}

impl SpscByteRing {
    pub(crate) fn new(min_cap: usize) -> Self {
        let cap = min_cap.max(64 * 1024).next_power_of_two();
        let buf = vec![0u8; cap].into_boxed_slice();
        #[cfg(target_os = "windows")]
        let locked = unsafe { VirtualLock(buf.as_ptr() as *const c_void, cap) != 0 };
        Self {
            buf,
            mask: cap - 1,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            #[cfg(target_os = "windows")]
            locked,
        }
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Safe to call from either producer or consumer for approximate fill level.
    #[inline]
    pub(crate) fn readable_len(&self) -> usize {
        let h = self.head.load(Ordering::Acquire);
        let t = self.tail.load(Ordering::Acquire);
        h.wrapping_sub(t)
    }

    #[inline]
    pub(crate) fn writable_len(&self) -> usize {
        self.capacity().saturating_sub(self.readable_len())
    }

    /// Producer-only: push up to free bytes, returns bytes actually written.
    pub(crate) fn push_slice(&self, src: &[u8]) -> usize {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        let used = head.wrapping_sub(tail);
        let free = self.capacity().saturating_sub(used);
        let n = src.len().min(free);
        if n == 0 {
            return 0;
        }
        let start = head & self.mask;
        let first = n.min(self.capacity() - start);
        unsafe {
            let base = self.buf.as_ptr() as *mut u8;
            std::ptr::copy_nonoverlapping(src.as_ptr(), base.add(start), first);
            if n > first {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(first), base, n - first);
            }
        }
        self.head.store(head.wrapping_add(n), Ordering::Release);
        n
    }

    /// Consumer-only: borrow up to `max_len` readable bytes as at most two contiguous slices.
    #[inline]
    pub(crate) unsafe fn peek_slices(&self, max_len: usize) -> (&[u8], &[u8]) {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let avail = head.wrapping_sub(tail).min(max_len);
        if avail == 0 {
            return (&[], &[]);
        }
        let start = tail & self.mask;
        let first = avail.min(self.capacity() - start);
        let base = self.buf.as_ptr();
        let s1 = std::slice::from_raw_parts(base.add(start), first);
        let s2 = if avail > first {
            std::slice::from_raw_parts(base, avail - first)
        } else {
            &[]
        };
        (s1, s2)
    }

    /// Consumer-only: advance read pointer by `count` bytes after consuming peeked slices.
    #[inline]
    pub(crate) fn advance_read(&self, count: usize) {
        let tail = self.tail.load(Ordering::Relaxed);
        self.tail.store(tail.wrapping_add(count), Ordering::Release);
    }

    /// Consumer-only: copy frame-aligned bytes out into `dst` and advance tail.
    pub(crate) fn pop_aligned(&self, bytes_per_frame: usize, dst: &mut [u8]) -> usize {
        let max_bytes = (dst.len() / bytes_per_frame) * bytes_per_frame;
        if max_bytes == 0 {
            return 0;
        }
        let aligned = unsafe {
            let (s1, s2) = self.peek_slices(max_bytes);
            let total = s1.len() + s2.len();
            let aligned = (total / bytes_per_frame) * bytes_per_frame;
            if aligned == 0 {
                return 0;
            }
            let first = aligned.min(s1.len());
            dst[..first].copy_from_slice(&s1[..first]);
            if aligned > first {
                dst[first..aligned].copy_from_slice(&s2[..aligned - first]);
            }
            aligned
        };
        self.advance_read(aligned);
        aligned
    }

    /// Consumer-only: discard all currently queued bytes (safe during seek handshake).
    #[inline]
    pub(crate) fn drain_consumer(&self) {
        let head = self.head.load(Ordering::Acquire);
        self.tail.store(head, Ordering::Release);
    }
}

#[cfg(target_os = "windows")]
impl Drop for SpscByteRing {
    fn drop(&mut self) {
        if self.locked {
            unsafe {
                let _ = VirtualUnlock(self.buf.as_ptr() as *const c_void, self.buf.len());
            }
        }
    }
}

/// Registers the calling real-time audio thread with Windows Multimedia Class Scheduler Service
/// (`Pro Audio`) for glitch-free scheduling priority, and automatically reverts on drop.
#[cfg(target_os = "windows")]
pub(crate) struct MmcssGuard {
    handle: usize,
    revert_fn: Option<unsafe extern "system" fn(usize) -> i32>,
}

#[cfg(target_os = "windows")]
impl MmcssGuard {
    pub(crate) fn enter() -> Self {
        type SetFn = unsafe extern "system" fn(PCWSTR, *mut u32) -> usize;
        type RevertFn = unsafe extern "system" fn(usize) -> i32;
        unsafe {
            let Ok(hmod) = LoadLibraryW(w!("avrt.dll")) else {
                return Self {
                    handle: 0,
                    revert_fn: None,
                };
            };
            let set_sym = GetProcAddress(hmod, PCSTR(s!("AvSetMmThreadCharacteristicsW").as_ptr()));
            let rev_sym = GetProcAddress(hmod, PCSTR(s!("AvRevertMmThreadCharacteristics").as_ptr()));
            let (Some(set_raw), Some(rev_raw)) = (set_sym, rev_sym) else {
                return Self {
                    handle: 0,
                    revert_fn: None,
                };
            };
            let set_fn: SetFn = std::mem::transmute(set_raw);
            let revert_fn: RevertFn = std::mem::transmute(rev_raw);
            let mut task_idx = 0u32;
            let handle = set_fn(w!("Pro Audio"), &mut task_idx);
            Self {
                handle,
                revert_fn: Some(revert_fn),
            }
        }
    }
}

#[cfg(target_os = "windows")]
impl Drop for MmcssGuard {
    fn drop(&mut self) {
        if self.handle != 0 {
            if let Some(rev) = self.revert_fn {
                unsafe {
                    let _ = rev(self.handle);
                }
            }
        }
    }
}

/// Smooth ~3 ms linear de-click gain envelope for start/pause/resume transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeclickState {
    Steady,
    FadeIn { pos: usize, total: usize },
    FadeOut { pos: usize, total: usize },
    Muted,
}

#[derive(Debug, Clone)]
pub(crate) struct DeclickRamp {
    state: DeclickState,
    ramp_frames: usize,
}

impl DeclickRamp {
    pub(crate) fn new(sample_rate: u32, start_with_fade_in: bool) -> Self {
        let ramp_frames = ((sample_rate as usize).saturating_mul(3) / 1000).clamp(32, 4096);
        let state = if start_with_fade_in {
            DeclickState::FadeIn {
                pos: 0,
                total: ramp_frames,
            }
        } else {
            DeclickState::Steady
        };
        Self { state, ramp_frames }
    }

    #[inline]
    pub(crate) fn trigger_fade_in(&mut self) {
        if !matches!(self.state, DeclickState::Steady | DeclickState::FadeIn { .. }) {
            self.state = DeclickState::FadeIn {
                pos: 0,
                total: self.ramp_frames,
            };
        }
    }

    #[inline]
    pub(crate) fn trigger_fade_out(&mut self) {
        if matches!(self.state, DeclickState::Steady | DeclickState::FadeIn { .. }) {
            self.state = DeclickState::FadeOut {
                pos: 0,
                total: self.ramp_frames,
            };
        }
    }

    #[inline]
    pub(crate) fn is_muted(&self) -> bool {
        matches!(self.state, DeclickState::Muted)
    }

    #[inline]
    pub(crate) fn next_gain(&mut self) -> f64 {
        match self.state {
            DeclickState::Steady => 1.0,
            DeclickState::Muted => 0.0,
            DeclickState::FadeIn { pos, total } => {
                let g = (pos as f64) / (total.max(1) as f64);
                let next = pos + 1;
                if next >= total {
                    self.state = DeclickState::Steady;
                } else {
                    self.state = DeclickState::FadeIn { pos: next, total };
                }
                g
            }
            DeclickState::FadeOut { pos, total } => {
                let g = 1.0 - (pos as f64) / (total.max(1) as f64);
                let next = pos + 1;
                if next >= total {
                    self.state = DeclickState::Muted;
                } else {
                    self.state = DeclickState::FadeOut { pos: next, total };
                }
                g
            }
        }
    }

    /// Apply ramp in-place to interleaved stereo `i32` LE byte frames (8 bytes/frame).
    pub(crate) fn apply_i32_le_bytes(&mut self, buf: &mut [u8], frames: usize) {
        if matches!(self.state, DeclickState::Steady) {
            return;
        }
        let n = frames.min(buf.len() / 8);
        for f in 0..n {
            let g = self.next_gain();
            if (g - 1.0).abs() < 1e-12 {
                continue;
            }
            let base = f * 8;
            let l = i32::from_le_bytes([buf[base], buf[base + 1], buf[base + 2], buf[base + 3]]);
            let r = i32::from_le_bytes([buf[base + 4], buf[base + 5], buf[base + 6], buf[base + 7]]);
            let ql = ((l as f64) * g).round().clamp(i32::MIN as f64, i32::MAX as f64) as i32;
            let qr = ((r as f64) * g).round().clamp(i32::MIN as f64, i32::MAX as f64) as i32;
            buf[base..base + 4].copy_from_slice(&ql.to_le_bytes());
            buf[base + 4..base + 8].copy_from_slice(&qr.to_le_bytes());
        }
    }

    /// Apply ramp in-place to interleaved stereo 24-bit LE packed byte frames (6 bytes/frame).
    pub(crate) fn apply_24le_bytes(&mut self, buf: &mut [u8], frames: usize) {
        if matches!(self.state, DeclickState::Steady) {
            return;
        }
        let n = frames.min(buf.len() / 6);
        for f in 0..n {
            let g = self.next_gain();
            if (g - 1.0).abs() < 1e-12 {
                continue;
            }
            let base = f * 6;
            let l = ((buf[base + 2] as i8 as i32) << 16)
                | ((buf[base + 1] as i32) << 8)
                | (buf[base] as i32);
            let r = ((buf[base + 5] as i8 as i32) << 16)
                | ((buf[base + 4] as i32) << 8)
                | (buf[base + 3] as i32);
            let ql = ((l as f64) * g).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
            let qr = ((r as f64) * g).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
            let lb = ql.to_le_bytes();
            let rb = qr.to_le_bytes();
            buf[base] = lb[0];
            buf[base + 1] = lb[1];
            buf[base + 2] = lb[2];
            buf[base + 3] = rb[0];
            buf[base + 4] = rb[1];
            buf[base + 5] = rb[2];
        }
    }

    /// Apply ramp in-place to interleaved stereo `f32` LE byte frames (8 bytes/frame).
    pub(crate) fn apply_f32_le_bytes(&mut self, buf: &mut [u8], frames: usize) {
        if matches!(self.state, DeclickState::Steady) {
            return;
        }
        let n = frames.min(buf.len() / 8);
        for f in 0..n {
            let g = self.next_gain() as f32;
            if (g - 1.0).abs() < 1e-7 {
                continue;
            }
            let base = f * 8;
            let l = f32::from_le_bytes([buf[base], buf[base + 1], buf[base + 2], buf[base + 3]]) * g;
            let r = f32::from_le_bytes([buf[base + 4], buf[base + 5], buf[base + 6], buf[base + 7]]) * g;
            buf[base..base + 4].copy_from_slice(&l.to_le_bytes());
            buf[base + 4..base + 8].copy_from_slice(&r.to_le_bytes());
        }
    }
}
