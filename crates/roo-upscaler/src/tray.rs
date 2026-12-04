//! Windows System Tray (工作列通知區) helper for "關閉至工作列" support.

use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayEvent {
    RestoreWindow,
}

const DEFAULT_SINGLE_INSTANCE_MUTEX: &str = "Local\\rooUpscaler_SingleInstance_Mutex";

/// Process-lifetime OS mutex guard preventing duplicate rooUpscaler instances.
pub struct SingleInstanceGuard {
    #[cfg(target_os = "windows")]
    handle_raw: isize,
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        win32::close_mutex_handle(self.handle_raw);
    }
}

pub fn try_acquire_single_instance() -> Option<SingleInstanceGuard> {
    try_acquire_single_instance_named(DEFAULT_SINGLE_INSTANCE_MUTEX)
}

pub fn try_acquire_single_instance_named(name: &str) -> Option<SingleInstanceGuard> {
    #[cfg(target_os = "windows")]
    {
        win32::create_named_mutex(name).map(|handle_raw| SingleInstanceGuard { handle_raw })
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = name;
        Some(SingleInstanceGuard {})
    }
}

pub fn activate_existing_instance() {
    #[cfg(target_os = "windows")]
    win32::notify_existing_tray_window();
}

#[derive(Clone)]
pub struct TrayController {
    target_hwnd: Arc<AtomicIsize>,
    tray_hwnd: Arc<AtomicIsize>,
    close_to_tray: Arc<AtomicBool>,
    force_quit: Arc<AtomicBool>,
    events_rx: Arc<Mutex<mpsc::Receiver<TrayEvent>>>,
    #[cfg(target_os = "windows")]
    worker: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl TrayController {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let target_hwnd = Arc::new(AtomicIsize::new(0));
        let tray_hwnd = Arc::new(AtomicIsize::new(0));
        let close_to_tray = Arc::new(AtomicBool::new(false));
        let force_quit = Arc::new(AtomicBool::new(false));

        #[cfg(target_os = "windows")]
        let worker = {
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let worker_target = Arc::clone(&target_hwnd);
            let worker_tray = Arc::clone(&tray_hwnd);
            let worker_enabled = Arc::clone(&close_to_tray);
            let worker_force_quit = Arc::clone(&force_quit);
            let handle = win32::spawn_tray_thread(
                worker_target,
                worker_tray,
                worker_enabled,
                worker_force_quit,
                tx,
                ready_tx,
            );
            if handle.is_some() {
                let _ = ready_rx.recv_timeout(std::time::Duration::from_secs(2));
            }
            Arc::new(Mutex::new(handle))
        };

        #[cfg(not(target_os = "windows"))]
        let _ = tx;

        Self {
            target_hwnd,
            tray_hwnd,
            close_to_tray,
            force_quit,
            events_rx: Arc::new(Mutex::new(rx)),
            #[cfg(target_os = "windows")]
            worker,
        }
    }

    pub fn set_target_hwnd(&self, hwnd: isize) {
        self.target_hwnd.store(hwnd, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub fn is_close_to_tray(&self) -> bool {
        self.close_to_tray.load(Ordering::Acquire)
    }

    pub fn set_close_to_tray(&self, enabled: bool) {
        self.close_to_tray.store(enabled, Ordering::SeqCst);
        #[cfg(target_os = "windows")]
        win32::post_sync_tray(self.tray_hwnd.load(Ordering::Acquire));
    }

    /// Returns `true` when window close should be hidden to tray instead of quitting.
    pub fn intercept_window_close(&self) -> bool {
        if self.close_to_tray.load(Ordering::Acquire) && !self.force_quit.load(Ordering::Acquire) {
            #[cfg(target_os = "windows")]
            {
                let hwnd = self.target_hwnd.load(Ordering::Acquire);
                if hwnd != 0 {
                    win32::post_sync_tray(self.tray_hwnd.load(Ordering::Acquire));
                    win32::hide_window(hwnd);
                    return true;
                }
            }
        }
        false
    }

    pub fn drain_restore_requested(&self) -> bool {
        let mut restore = false;
        if let Ok(rx) = self.events_rx.try_lock() {
            while let Ok(ev) = rx.try_recv() {
                if ev == TrayEvent::RestoreWindow {
                    restore = true;
                }
            }
        }
        restore
    }

    pub fn shutdown(&self) {
        self.force_quit.store(true, Ordering::SeqCst);
        #[cfg(target_os = "windows")]
        {
            win32::post_shutdown(self.tray_hwnd.load(Ordering::Acquire));
            if let Ok(mut guard) = self.worker.lock() {
                if let Some(h) = guard.take() {
                    let _ = h.join();
                }
            }
        }
    }
}

#[cfg(target_os = "windows")]
mod win32 {
    use super::TrayEvent;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
    use std::sync::{mpsc, Arc};
    use std::thread::JoinHandle;
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, HINSTANCE, HWND, LPARAM, LRESULT,
        POINT, WPARAM,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::Threading::CreateMutexW;
    use windows::Win32::UI::Shell::{
        Shell_NotifyIconW, NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NOTIFYICONDATAW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AllowSetForegroundWindow, AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW,
        DestroyIcon, DestroyMenu, DestroyWindow, DispatchMessageW, FindWindowW, GetCursorPos,
        GetMessageW, GetWindowLongPtrW, LoadIconW, PostMessageW, PostQuitMessage, RegisterClassW,
        RegisterWindowMessageW, SetForegroundWindow, SetWindowLongPtrW, ShowWindow, TrackPopupMenu,
        TranslateMessage, ASFW_ANY, CREATESTRUCTW, GWLP_USERDATA, HICON, IDI_APPLICATION,
        MF_SEPARATOR, MF_STRING, MSG, SW_HIDE, SW_RESTORE, SW_SHOW, TPM_BOTTOMALIGN, TPM_LEFTALIGN,
        TPM_RETURNCMD, TPM_RIGHTBUTTON, WM_APP, WM_CLOSE, WM_CONTEXTMENU, WM_LBUTTONDBLCLK,
        WM_LBUTTONUP, WM_NCCREATE, WM_NCDESTROY, WM_NULL, WM_RBUTTONUP, WNDCLASSW,
        WS_EX_TOOLWINDOW, WS_OVERLAPPED,
    };

    const TRAY_WINDOW_CLASS: &str = "rooUpscalerTrayMsgWindow";
    const WM_TRAYICON: u32 = WM_APP + 1;
    const WM_SYNC_TRAY: u32 = WM_APP + 2;
    const WM_SHUTDOWN_TRAY: u32 = WM_APP + 3;
    const WM_RESTORE_EXISTING: u32 = WM_APP + 4;
    const TRAY_ICON_ID: u32 = 1;
    const IDM_RESTORE: u32 = 1001;
    const IDM_EXIT: u32 = 1002;

    fn wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub fn create_named_mutex(name: &str) -> Option<isize> {
        let wide = wide_null(name);
        unsafe {
            let Ok(handle) = CreateMutexW(None, false, PCWSTR(wide.as_ptr())) else {
                return None;
            };
            if GetLastError() == ERROR_ALREADY_EXISTS {
                let _ = CloseHandle(handle);
                return None;
            }
            Some(handle.0 as isize)
        }
    }

    pub fn close_mutex_handle(handle_raw: isize) {
        if handle_raw != 0 {
            unsafe {
                let _ = CloseHandle(HANDLE(handle_raw as *mut c_void));
            }
        }
    }

    pub fn notify_existing_tray_window() {
        let class_w = wide_null(TRAY_WINDOW_CLASS);
        unsafe {
            let _ = AllowSetForegroundWindow(ASFW_ANY);
            if let Ok(hwnd) = FindWindowW(PCWSTR(class_w.as_ptr()), PCWSTR::null()) {
                let _ = PostMessageW(hwnd, WM_RESTORE_EXISTING, WPARAM(0), LPARAM(0));
            }
        }
    }

    pub fn hide_window(hwnd_raw: isize) {
        if hwnd_raw != 0 {
            unsafe {
                let _ = ShowWindow(HWND(hwnd_raw as *mut c_void), SW_HIDE);
            }
        }
    }

    pub fn restore_window(hwnd_raw: isize) {
        if hwnd_raw != 0 {
            unsafe {
                let hwnd = HWND(hwnd_raw as *mut c_void);
                let _ = ShowWindow(hwnd, SW_SHOW);
                let _ = ShowWindow(hwnd, SW_RESTORE);
                let _ = SetForegroundWindow(hwnd);
            }
        }
    }

    pub fn post_sync_tray(tray_hwnd_raw: isize) {
        if tray_hwnd_raw != 0 {
            unsafe {
                let _ = PostMessageW(
                    HWND(tray_hwnd_raw as *mut c_void),
                    WM_SYNC_TRAY,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
    }

    pub fn post_shutdown(tray_hwnd_raw: isize) {
        if tray_hwnd_raw != 0 {
            unsafe {
                let _ = PostMessageW(
                    HWND(tray_hwnd_raw as *mut c_void),
                    WM_SHUTDOWN_TRAY,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
    }

    struct TrayThreadState {
        target_hwnd: Arc<AtomicIsize>,
        enabled: Arc<AtomicBool>,
        force_quit: Arc<AtomicBool>,
        tx: mpsc::Sender<TrayEvent>,
        icon: HICON,
        icon_added: bool,
        taskbar_created_msg: u32,
    }

    impl TrayThreadState {
        fn build_nid(&self, hwnd: HWND) -> NOTIFYICONDATAW {
            let mut nid = NOTIFYICONDATAW::default();
            nid.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
            nid.hWnd = hwnd;
            nid.uID = TRAY_ICON_ID;
            nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            nid.uCallbackMessage = WM_TRAYICON;
            nid.hIcon = self.icon;
            let tip = "rooUpscaler";
            for (dst, src) in nid.szTip.iter_mut().zip(tip.encode_utf16()) {
                *dst = src;
            }
            nid
        }

        fn sync_icon(&mut self, hwnd: HWND) {
            let want = self.enabled.load(Ordering::Acquire) && !self.force_quit.load(Ordering::Acquire);
            if want && !self.icon_added {
                let nid = self.build_nid(hwnd);
                unsafe {
                    if Shell_NotifyIconW(NIM_ADD, &nid).as_bool() {
                        self.icon_added = true;
                    }
                }
            } else if !want && self.icon_added {
                self.remove_icon(hwnd);
            }
        }

        fn remove_icon(&mut self, hwnd: HWND) {
            if self.icon_added {
                let nid = self.build_nid(hwnd);
                unsafe {
                    let _ = Shell_NotifyIconW(NIM_DELETE, &nid);
                }
                self.icon_added = false;
            }
        }

        fn show_context_menu(&self, hwnd: HWND) {
            unsafe {
                let Ok(menu) = CreatePopupMenu() else {
                    return;
                };
                let restore_lbl = wide_null("顯示視窗");
                let exit_lbl = wide_null("結束程式");
                let _ = AppendMenuW(
                    menu,
                    MF_STRING,
                    IDM_RESTORE as usize,
                    PCWSTR(restore_lbl.as_ptr()),
                );
                let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
                let _ = AppendMenuW(menu, MF_STRING, IDM_EXIT as usize, PCWSTR(exit_lbl.as_ptr()));

                let mut pt = POINT::default();
                let _ = GetCursorPos(&mut pt);
                let _ = SetForegroundWindow(hwnd);

                let selected = TrackPopupMenu(
                    menu,
                    TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_LEFTALIGN | TPM_BOTTOMALIGN,
                    pt.x,
                    pt.y,
                    0,
                    hwnd,
                    None,
                );
                let _ = PostMessageW(hwnd, WM_NULL, WPARAM(0), LPARAM(0));
                let _ = DestroyMenu(menu);

                let cmd = selected.0 as u32;
                if cmd == IDM_RESTORE {
                    restore_window(self.target_hwnd.load(Ordering::Acquire));
                    let _ = self.tx.send(TrayEvent::RestoreWindow);
                } else if cmd == IDM_EXIT {
                    self.force_quit.store(true, Ordering::SeqCst);
                    let target = self.target_hwnd.load(Ordering::Acquire);
                    if target != 0 {
                        let _ = PostMessageW(
                            HWND(target as *mut c_void),
                            WM_CLOSE,
                            WPARAM(0),
                            LPARAM(0),
                        );
                    }
                }
            }
        }
    }

    pub fn spawn_tray_thread(
        target_hwnd: Arc<AtomicIsize>,
        tray_hwnd_out: Arc<AtomicIsize>,
        enabled: Arc<AtomicBool>,
        force_quit: Arc<AtomicBool>,
        tx: mpsc::Sender<TrayEvent>,
        ready_tx: mpsc::SyncSender<isize>,
    ) -> Option<JoinHandle<()>> {
        std::thread::Builder::new()
            .name("roo-tray".to_string())
            .spawn(move || unsafe {
                let Ok(hmod) = GetModuleHandleW(None) else {
                    let _ = ready_tx.send(0);
                    return;
                };
                let hinst = HINSTANCE(hmod.0);
                let icon = LoadIconW(hinst, PCWSTR(1usize as *const u16))
                    .or_else(|_| LoadIconW(None, IDI_APPLICATION))
                    .unwrap_or_default();

                let class_name = wide_null(TRAY_WINDOW_CLASS);
                let title = wide_null("rooUpscalerTray");

                let wc = WNDCLASSW {
                    lpfnWndProc: Some(tray_wnd_proc),
                    hInstance: hinst,
                    lpszClassName: PCWSTR(class_name.as_ptr()),
                    ..Default::default()
                };
                RegisterClassW(&wc);

                let taskbar_msg_name = wide_null("TaskbarCreated");
                let taskbar_created_msg = RegisterWindowMessageW(PCWSTR(taskbar_msg_name.as_ptr()));

                let state = Box::new(TrayThreadState {
                    target_hwnd,
                    enabled,
                    force_quit: Arc::clone(&force_quit),
                    tx,
                    icon,
                    icon_added: false,
                    taskbar_created_msg,
                });
                let state_ptr = Box::into_raw(state);

                let Ok(hwnd) = CreateWindowExW(
                    WS_EX_TOOLWINDOW,
                    PCWSTR(class_name.as_ptr()),
                    PCWSTR(title.as_ptr()),
                    WS_OVERLAPPED,
                    0,
                    0,
                    0,
                    0,
                    None,
                    None,
                    hinst,
                    Some(state_ptr as *const c_void),
                ) else {
                    let _ = Box::from_raw(state_ptr);
                    let _ = ready_tx.send(0);
                    return;
                };

                tray_hwnd_out.store(hwnd.0 as isize, Ordering::SeqCst);
                let _ = ready_tx.send(hwnd.0 as isize);

                if force_quit.load(Ordering::Acquire) {
                    let _ = PostMessageW(hwnd, WM_SHUTDOWN_TRAY, WPARAM(0), LPARAM(0));
                } else {
                    let _ = PostMessageW(hwnd, WM_SYNC_TRAY, WPARAM(0), LPARAM(0));
                }

                let mut msg = MSG::default();
                while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }

                tray_hwnd_out.store(0, Ordering::SeqCst);
                if !icon.is_invalid() {
                    let _ = DestroyIcon(icon);
                }
            })
            .ok()
    }

    unsafe extern "system" fn tray_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_NCCREATE {
            let cs = &*(lparam.0 as *const CREATESTRUCTW);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, cs.lpCreateParams as isize);
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }

        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut TrayThreadState;
        if ptr.is_null() {
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }

        if msg == WM_SHUTDOWN_TRAY {
            (&mut *ptr).remove_icon(hwnd);
            let _ = DestroyWindow(hwnd);
            PostQuitMessage(0);
            return LRESULT(0);
        }

        if msg == WM_NCDESTROY {
            (&mut *ptr).remove_icon(hwnd);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            drop(Box::from_raw(ptr));
            return DefWindowProcW(hwnd, msg, wparam, lparam);
        }

        let state = &mut *ptr;

        if state.taskbar_created_msg != 0 && msg == state.taskbar_created_msg {
            state.icon_added = false;
            state.sync_icon(hwnd);
            return LRESULT(0);
        }

        match msg {
            WM_SYNC_TRAY => {
                state.sync_icon(hwnd);
                LRESULT(0)
            }
            WM_RESTORE_EXISTING => {
                restore_window(state.target_hwnd.load(Ordering::Acquire));
                let _ = state.tx.send(TrayEvent::RestoreWindow);
                LRESULT(0)
            }
            WM_TRAYICON => {
                let mouse_msg = (lparam.0 as u32) & 0xFFFF;
                if mouse_msg == WM_LBUTTONUP || mouse_msg == WM_LBUTTONDBLCLK {
                    restore_window(state.target_hwnd.load(Ordering::Acquire));
                    let _ = state.tx.send(TrayEvent::RestoreWindow);
                } else if mouse_msg == WM_RBUTTONUP || mouse_msg == WM_CONTEXTMENU {
                    state.show_context_menu(hwnd);
                }
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tray_intercept_close_respects_toggle() {
        let tray = TrayController::new();
        assert!(!tray.is_close_to_tray());
        assert!(!tray.intercept_window_close());

        tray.set_close_to_tray(true);
        assert!(tray.is_close_to_tray());
        // With target_hwnd == 0 in headless unit tests, intercept returns false safely
        assert!(!tray.intercept_window_close());
        tray.shutdown();
    }

    #[test]
    fn single_instance_mutex_allows_only_one_holder() {
        let name = format!(
            "Local\\rooU_unit_test_mutex_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let guard1 = try_acquire_single_instance_named(&name);
        assert!(guard1.is_some());
        assert!(try_acquire_single_instance_named(&name).is_none());
        drop(guard1);
        assert!(try_acquire_single_instance_named(&name).is_some());
    }
}
