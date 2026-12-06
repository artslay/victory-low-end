#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(not(windows))]
fn main() {
    eprintln!("VIctory Launcher is a Windows-only application.");
}

#[cfg(windows)]
mod app {
    // Win32 ABI declarations are intentionally explicit rather than wrapped in a UI framework.
    #![allow(clippy::all)]
    use std::ffi::c_void;
    use std::fs::{self, File};
    use std::io::Read;
    use std::mem::{size_of, zeroed};
    use std::os::windows::ffi::OsStringExt;
    use std::os::windows::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Stdio};
    use std::time::{SystemTime, UNIX_EPOCH};

    type Hwnd = *mut c_void;
    type Hinstance = *mut c_void;
    type Hmenu = *mut c_void;
    type Hicon = *mut c_void;
    type Hcursor = *mut c_void;
    type Hbrush = *mut c_void;
    type WndProc = Option<unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize>;

    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF0000;
    const WS_CHILD: u32 = 0x40000000;
    const WS_VISIBLE: u32 = 0x10000000;
    const WS_TABSTOP: u32 = 0x00010000;
    const WS_BORDER: u32 = 0x00800000;
    const WS_VSCROLL: u32 = 0x00200000;
    const WS_EX_CLIENTEDGE: u32 = 0x00000200;
    const ES_AUTOHSCROLL: u32 = 0x0080;
    const ES_MULTILINE: u32 = 0x0004;
    const ES_AUTOVSCROLL: u32 = 0x0040;
    const ES_READONLY: u32 = 0x0800;
    const CBS_DROPDOWNLIST: u32 = 0x0003;
    const BS_AUTOCHECKBOX: u32 = 0x0003;
    const BM_GETCHECK: u32 = 0x00F0;
    const BM_SETCHECK: u32 = 0x00F1;
    const BST_CHECKED: isize = 1;
    const BST_UNCHECKED: isize = 0;
    const WM_CREATE: u32 = 0x0001;
    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const WM_SIZE: u32 = 0x0005;
    const WM_COMMAND: u32 = 0x0111;
    const WM_TIMER: u32 = 0x0113;
    const WM_NCCREATE: u32 = 0x0081;
    const GWLP_USERDATA: i32 = -21;
    const SW_SHOWNORMAL: i32 = 1;
    const CB_ADDSTRING: u32 = 0x0143;
    const CB_GETCURSEL: u32 = 0x0147;
    const CB_GETLBTEXT: u32 = 0x0148;
    const CB_GETLBTEXTLEN: u32 = 0x0149;
    const CB_SETCURSEL: u32 = 0x014E;
    const CBN_SELCHANGE: u16 = 1;
    const EN_CHANGE: u16 = 0x0300;
    const WM_SETFONT: u32 = 0x0030;
    const DEFAULT_GUI_FONT: i32 = 17;
    const PBS_MARQUEE: u32 = 0x0008;
    const PBM_SETMARQUEE: u32 = 0x040A;
    const SW_HIDE: i32 = 0;
    const SW_SHOW: i32 = 5;
    const EM_SETSEL: u32 = 0x00B1;
    const EM_REPLACESEL: u32 = 0x00C2;
    const EM_SCROLLCARET: u32 = 0x00B7;
    const EM_SETLIMITTEXT: u32 = 0x00C5;
    const MB_OK: u32 = 0x0000;
    const MB_ICONERROR: u32 = 0x0010;
    const OFN_FILEMUSTEXIST: u32 = 0x1000;
    const OFN_PATHMUSTEXIST: u32 = 0x0800;
    const OFN_NOCHANGEDIR: u32 = 0x0008;
    const CREATE_NO_WINDOW: u32 = 0x08000000;

    const ID_TITLE: u16 = 1;
    const ID_GAME_LABEL: u16 = 2;
    const ID_GAME: u16 = 3;
    const ID_BROWSE: u16 = 4;
    const ID_CONSOLE_LABEL: u16 = 5;
    const ID_CONSOLE: u16 = 6;
    const ID_LAUNCH: u16 = 7;
    const ID_STATUS: u16 = 8;
    const ID_LOG_LABEL: u16 = 9;
    const ID_LOG: u16 = 10;
    const ID_OUTPUT_LABEL: u16 = 11;
    const ID_OUTPUT: u16 = 12;
    const ID_WATCHDOG: u16 = 13;
    const ID_PRECOMPILE: u16 = 14;
    const ID_PROGRESS: u16 = 15;
    const ID_FRAMEGEN_LABEL: u16 = 16;
    const ID_FRAMEGEN: u16 = 17;
    const ID_SKIP_MOVIES: u16 = 18;
    const ID_RENDER_SCALE_LABEL: u16 = 19;
    const ID_RENDER_SCALE: u16 = 20;
    const ID_AMBIENT: u16 = 21;
    const ID_FSR: u16 = 22;
    const ID_FSR_DIR_LABEL: u16 = 23;
    const ID_FSR_DIR: u16 = 24;
    const ID_FSR_BROWSE: u16 = 25;

    #[allow(dead_code)]
    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        point: Point,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }


    #[repr(C)]
    struct WndClassW {
        style: u32,
        wnd_proc: WndProc,
        cls_extra: i32,
        wnd_extra: i32,
        instance: Hinstance,
        icon: Hicon,
        cursor: Hcursor,
        background: Hbrush,
        menu_name: *const u16,
        class_name: *const u16,
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct CreateStructW {
        create_params: *mut c_void,
        instance: Hinstance,
        menu: Hmenu,
        parent: Hwnd,
        cy: i32,
        cx: i32,
        y: i32,
        x: i32,
        style: i32,
        name: *const u16,
        class: *const u16,
        ex_style: u32,
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct OpenFileNameW {
        struct_size: u32,
        owner: Hwnd,
        instance: Hinstance,
        filter: *const u16,
        custom_filter: *mut u16,
        max_custom_filter: u32,
        filter_index: u32,
        file: *mut u16,
        max_file: u32,
        file_title: *mut u16,
        max_file_title: u32,
        initial_dir: *const u16,
        title: *const u16,
        flags: u32,
        file_offset: u16,
        file_extension: u16,
        default_extension: *const u16,
        custom_data: isize,
        hook: Option<unsafe extern "system" fn(Hwnd, u32, usize, isize) -> usize>,
        template_name: *const u16,
        reserved: *mut c_void,
        reserved_value: u32,
        flags_ex: u32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassW(class: *const WndClassW) -> u16;
        fn CreateWindowExW(ex_style: u32, class: *const u16, title: *const u16, style: u32,
            x: i32, y: i32, width: i32, height: i32, parent: Hwnd, menu: Hmenu,
            instance: Hinstance, param: *mut c_void) -> Hwnd;
        fn DefWindowProcW(hwnd: Hwnd, message: u32, w_param: usize, l_param: isize) -> isize;
        fn ShowWindow(hwnd: Hwnd, command: i32) -> i32;
        fn UpdateWindow(hwnd: Hwnd) -> i32;
        fn GetMessageW(message: *mut Msg, hwnd: Hwnd, min: u32, max: u32) -> i32;
        fn TranslateMessage(message: *const Msg) -> i32;
        fn DispatchMessageW(message: *const Msg) -> isize;
        fn PostQuitMessage(code: i32);
        fn SetWindowLongPtrW(hwnd: Hwnd, index: i32, value: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: Hwnd, index: i32) -> isize;
        fn SetWindowTextW(hwnd: Hwnd, text: *const u16) -> i32;
        fn GetWindowTextW(hwnd: Hwnd, text: *mut u16, max: i32) -> i32;
        fn GetWindowTextLengthW(hwnd: Hwnd) -> i32;
        fn SendMessageW(hwnd: Hwnd, message: u32, w_param: usize, l_param: isize) -> isize;
        fn MoveWindow(hwnd: Hwnd, x: i32, y: i32, width: i32, height: i32, repaint: i32) -> i32;
        fn EnableWindow(hwnd: Hwnd, enabled: i32) -> i32;
        fn GetDlgItem(hwnd: Hwnd, id: i32) -> Hwnd;
        fn GetClientRect(hwnd: Hwnd, rect: *mut Rect) -> i32;
        fn MessageBoxW(hwnd: Hwnd, text: *const u16, caption: *const u16, kind: u32) -> i32;
        fn LoadCursorW(instance: Hinstance, name: *const u16) -> Hcursor;
        fn SetTimer(hwnd: Hwnd, id: usize, interval: u32, callback: *mut c_void) -> usize;
        fn KillTimer(hwnd: Hwnd, id: usize) -> i32;
    }

    #[repr(C)]
    struct MemoryStatusEx {
        length: u32, memory_load: u32, total_phys: u64, avail_phys: u64,
        total_page_file: u64, avail_page_file: u64, total_virtual: u64,
        avail_virtual: u64, avail_extended_virtual: u64,
    }

    #[repr(C)]
    struct ProcessMemoryCountersEx {
        cb: u32, page_fault_count: u32, peak_working_set_size: usize,
        working_set_size: usize, quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize, quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize, pagefile_usage: usize,
        peak_pagefile_usage: usize, private_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> Hinstance;
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
        fn OpenProcess(access: u32, inherit: i32, process_id: u32) -> Hwnd;
        fn CloseHandle(handle: Hwnd) -> i32;
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }

    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(process: Hwnd, counters: *mut ProcessMemoryCountersEx, size: u32) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn GetStockObject(object: i32) -> *mut c_void;
    }

    #[link(name = "comctl32")]
    unsafe extern "system" {
        fn InitCommonControls();
    }

    #[link(name = "comdlg32")]
    unsafe extern "system" {
        fn GetOpenFileNameW(dialog: *mut OpenFileNameW) -> i32;
    }

    struct AppState {
        hwnd: Hwnd,
        instance: Hinstance,
        game_edit: Hwnd,
        console_combo: Hwnd,
        output_combo: Hwnd,
        render_scale_combo: Hwnd,
        watchdog_check: Hwnd,
        framegen_combo: Hwnd,
        skip_movies_check: Hwnd,
        ambient_check: Hwnd,
        fsr_check: Hwnd,
        fsr_dir_edit: Hwnd,
        fsr_browse: Hwnd,
        launch_button: Hwnd,
        precompile_button: Hwnd,
        status: Hwnd,
        progress: Hwnd,
        log: Hwnd,
        root: PathBuf,
        settings_path: PathBuf,
        settings_ready: bool,
        settings_dirty: bool,
        child: Option<Child>,
        warm_child: Option<Child>,
        warm_log_reader: Option<File>,
        warm_log_pending: Vec<u8>,
        warm_log_path: Option<PathBuf>,
        warm_resume: bool,
        shader_child: Option<Child>,
        shader_log_reader: Option<File>,
        shader_log_pending: Vec<u8>,
        watchdog_pressure_samples: u8,
        watchdog_triggered: bool,
    }

    fn wide(value: &str) -> Vec<u16> {
        value.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn set_text(hwnd: Hwnd, value: &str) {
        if hwnd.is_null() { return; }
        let value = wide(value);
        unsafe { SetWindowTextW(hwnd, value.as_ptr()); }
    }

    fn get_text(hwnd: Hwnd) -> String {
        if hwnd.is_null() { return String::new(); }
        let len = unsafe { GetWindowTextLengthW(hwnd) }.max(0) as usize;
        let mut buffer = vec![0u16; len + 1];
        let count = unsafe { GetWindowTextW(hwnd, buffer.as_mut_ptr(), buffer.len() as i32) };
        String::from_utf16_lossy(&buffer[..count.max(0) as usize])
    }

    #[derive(Clone, Debug)]
    struct LauncherSettings {
        game_exe: String,
        profile: usize,
        output_mode: usize,
        render_scale: usize,
        watchdog: bool,
        frame_generation: usize,
        skip_movies: bool,
        ambient: bool,
        fsr: bool,
        fsr_directory: String,
    }

    impl Default for LauncherSettings {
        fn default() -> Self {
            Self {
                game_exe: String::new(),
                profile: 0,
                output_mode: 2,
                render_scale: 0,
                watchdog: true,
                frame_generation: 0,
                skip_movies: false,
                ambient: false,
                fsr: false,
                fsr_directory: String::new(),
            }
        }
    }

    fn encode_setting(value: &str) -> String {
        let mut encoded = String::with_capacity(value.len());
        for byte in value.as_bytes() {
            if byte.is_ascii_alphanumeric() || b"-_./:\\ ".contains(byte) {
                encoded.push(*byte as char);
            } else {
                encoded.push_str(&format!("%{byte:02X}"));
            }
        }
        encoded
    }

    fn decode_setting(value: &str) -> String {
        let bytes = value.as_bytes();
        let mut decoded = Vec::with_capacity(bytes.len());
        let mut index = 0;
        while index < bytes.len() {
            if bytes[index] == b'%' && index + 2 < bytes.len() {
                let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).unwrap_or("");
                if let Ok(byte) = u8::from_str_radix(hex, 16) {
                    decoded.push(byte);
                    index += 3;
                    continue;
                }
            }
            decoded.push(bytes[index]);
            index += 1;
        }
        String::from_utf8_lossy(&decoded).into_owned()
    }

    fn load_launcher_settings(path: &Path) -> LauncherSettings {
        let mut settings = LauncherSettings::default();
        let Ok(contents) = fs::read_to_string(path) else { return settings; };
        for line in contents.lines() {
            let Some((key, raw_value)) = line.split_once('=') else { continue; };
            let value = decode_setting(raw_value.trim());
            match key.trim() {
                "game_exe" => settings.game_exe = value,
                "profile" => settings.profile = value.parse::<usize>().ok().filter(|v| *v <= 1).unwrap_or(settings.profile),
                "output_mode" => settings.output_mode = value.parse::<usize>().ok().filter(|v| *v <= 3).unwrap_or(settings.output_mode),
                "render_scale" => settings.render_scale = value.parse::<usize>().ok().filter(|v| *v <= 3).unwrap_or(settings.render_scale),
                "watchdog" => settings.watchdog = value == "1",
                "frame_generation" => settings.frame_generation = value.parse::<usize>().ok().filter(|v| *v <= 2).unwrap_or(settings.frame_generation),
                "skip_movies" => settings.skip_movies = value == "1",
                "ambient" => settings.ambient = value == "1",
                "fsr" => settings.fsr = value == "1",
                "fsr_directory" => settings.fsr_directory = value,
                _ => {}
            }
        }
        settings
    }

    fn save_launcher_settings(path: &Path, settings: &LauncherSettings) -> Result<(), String> {
        let parent = path.parent().ok_or_else(|| "Некорректный путь настроек лаунчера.".to_owned())?;
        fs::create_dir_all(parent).map_err(|e| format!("Не удалось создать {}: {e}", parent.display()))?;
        let contents = format!(
            "version=1\ngame_exe={}\nprofile={}\noutput_mode={}\nrender_scale={}\nwatchdog={}\nframe_generation={}\nskip_movies={}\nambient={}\nfsr={}\nfsr_directory={}\n",
            encode_setting(&settings.game_exe),
            settings.profile,
            settings.output_mode,
            settings.render_scale,
            u8::from(settings.watchdog),
            settings.frame_generation,
            u8::from(settings.skip_movies),
            u8::from(settings.ambient),
            u8::from(settings.fsr),
            encode_setting(&settings.fsr_directory),
        );

        // Replace the previous file only after the new contents are complete.
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        let temporary = path.with_file_name(format!("launcher.ini.tmp-{nonce}"));
        fs::write(&temporary, contents)
            .map_err(|e| format!("Не удалось записать временные настройки {}: {e}", temporary.display()))?;
        let from = wide(&temporary.to_string_lossy());
        let to = wide(&path.to_string_lossy());
        if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0x1 | 0x8) } == 0 {
            let error = std::io::Error::last_os_error();
            let _ = fs::remove_file(&temporary);
            return Err(format!("Не удалось обновить настройки {}: {error}", path.display()));
        }
        Ok(())
    }

    #[cfg(test)]
    mod launcher_settings_tests {
        use super::{decode_setting, encode_setting};

        #[test]
        fn setting_values_round_trip_paths_and_special_characters() {
            let value = "F:\\Games\\VIctory = test%\\моя игра\\game.exe";
            assert_eq!(decode_setting(&encode_setting(value)), value);
        }

        #[test]
        fn setting_values_round_trip_line_breaks() {
            let value = "first line\nsecond line\rthird line";
            assert_eq!(decode_setting(&encode_setting(value)), value);
        }
    }

    fn append_log(state: &AppState, line: &str) {
        if state.log.is_null() { return; }
        let text = wide(&format!("{line}\r\n"));
        let end = unsafe { GetWindowTextLengthW(state.log) }.max(0) as usize;
        unsafe {
            SendMessageW(state.log, EM_SETSEL, end, end as isize);
            SendMessageW(state.log, EM_REPLACESEL, 0, text.as_ptr() as isize);
            SendMessageW(state.log, EM_SCROLLCARET, 0, 0);
        }
    }

    fn strip_ansi(value: &str) -> String {
        let mut output = String::with_capacity(value.len());
        let mut chars = value.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch != '\x1b' {
                output.push(ch);
                continue;
            }
            match chars.next() {
                Some('[') => {
                    // CSI: parameters/intermediates end at a byte in 0x40..=0x7e.
                    for next in chars.by_ref() {
                        if ('@'..='~').contains(&next) { break; }
                    }
                }
                Some(']') => {
                    // OSC: terminated by BEL or ESC backslash.
                    while let Some(next) = chars.next() {
                        if next == '\x07' { break; }
                        if next == '\x1b' {
                            if chars.peek() == Some(&'\\') { chars.next(); }
                            break;
                        }
                    }
                }
                Some(_) | None => {}
            }
        }
        output
    }

    /// Append newly written shader-precompile output to the visible launcher
    /// log. Keep incomplete lines between timer ticks so UTF-8 and line
    /// boundaries are never split; strip terminal colour sequences.
    fn poll_shader_output(state: &mut AppState, flush: bool) {
        let mut bytes = Vec::new();
        let read_error = match state.shader_log_reader.as_mut() {
            Some(reader) => reader.read_to_end(&mut bytes).err().map(|e| e.to_string()),
            None => None,
        };
        if let Some(error) = read_error {
            state.shader_log_reader = None;
            append_log(state, &format!("Не удалось читать журнал компиляции шейдеров: {error}"));
        }

        let mut pending = std::mem::take(&mut state.shader_log_pending);
        pending.extend_from_slice(&bytes);
        let mut lines = Vec::new();
        let mut start = 0usize;
        for (index, byte) in pending.iter().enumerate() {
            if *byte == b'\n' {
                let mut end = index;
                if end > start && pending[end - 1] == b'\r' { end -= 1; }
                lines.push(String::from_utf8_lossy(&pending[start..end]).into_owned());
                start = index + 1;
            }
        }
        if flush {
            if start < pending.len() {
                let mut end = pending.len();
                if end > start && pending[end - 1] == b'\r' { end -= 1; }
                lines.push(String::from_utf8_lossy(&pending[start..end]).into_owned());
            }
        } else if start < pending.len() {
            state.shader_log_pending.extend_from_slice(&pending[start..]);
        }
        for line in lines {
            let line = strip_ansi(&line);
            if let Some(count) = line
                .split_once(" shaders in the cache")
                .and_then(|(count, _)| count.trim().parse::<usize>().ok())
            {
                set_text(state.status, &format!("Компиляция шейдеров: обработано {count}"));
            }
            append_log(state, &line);
        }
    }

    fn poll_warm_output(state: &mut AppState, flush: bool) {
        let mut bytes = Vec::new();
        let read_error = match state.warm_log_reader.as_mut() {
            Some(reader) => reader.read_to_end(&mut bytes).err().map(|error| error.to_string()),
            None => None,
        };
        if let Some(error) = read_error {
            state.warm_log_reader = None;
            append_log(state, &format!("Не удалось читать журнал prewarm: {error}"));
        }

        let mut pending = std::mem::take(&mut state.warm_log_pending);
        pending.extend_from_slice(&bytes);
        let mut lines = Vec::new();
        let mut start = 0usize;
        for (index, byte) in pending.iter().enumerate() {
            if *byte == b'\n' {
                let mut end = index;
                if end > start && pending[end - 1] == b'\r' { end -= 1; }
                lines.push(String::from_utf8_lossy(&pending[start..end]).into_owned());
                start = index + 1;
            }
        }
        if flush {
            if start < pending.len() {
                let mut end = pending.len();
                if end > start && pending[end - 1] == b'\r' { end -= 1; }
                lines.push(String::from_utf8_lossy(&pending[start..end]).into_owned());
            }
        } else if start < pending.len() {
            state.warm_log_pending.extend_from_slice(&pending[start..]);
        }
        for line in lines {
            let line = strip_ansi(&line);
            if line.contains("pipelines known") || line.contains(" of ") {
                set_text(state.status, &format!("Prewarm: {line}"));
            }
            append_log(state, &format!("Prewarm: {line}"));
        }
    }

    fn set_shader_progress(state: &AppState, active: bool) {
        if state.progress.is_null() {
            return;
        }
        unsafe {
            if active {
                // A marquee is an indeterminate activity indicator: shader
                // discovery and de-duplication do not expose a total count.
                SendMessageW(state.progress, PBM_SETMARQUEE, 1, 30);
                ShowWindow(state.progress, SW_SHOW);
            } else {
                SendMessageW(state.progress, PBM_SETMARQUEE, 0, 0);
                ShowWindow(state.progress, SW_HIDE);
            }
        }
    }

    fn error_box(hwnd: Hwnd, message: &str) {
        let text = wide(message);
        let title = wide("VIctory Launcher");
        unsafe { MessageBoxW(hwnd, text.as_ptr(), title.as_ptr(), MB_OK | MB_ICONERROR); }
    }

    fn control(state: &AppState, id: u16, class: &str, caption: &str, style: u32, ex_style: u32) -> Hwnd {
        // A CBS_DROPDOWNLIST window's height includes the closed control
        // and the popup list area. Creating it at 10 px and later resizing
        // it to 30 px leaves no usable area for the drop-down list.
        let initial_height = if class == "COMBOBOX" { 160 } else { 10 };
        let class = wide(class);
        let caption = wide(caption);
        unsafe {
            CreateWindowExW(ex_style, class.as_ptr(), caption.as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | style, 0, 0, 180, initial_height,
                state.hwnd, id as usize as Hmenu, state.instance, std::ptr::null_mut())
        }
    }

    fn add_combo(hwnd: Hwnd, caption: &str) {
        let value = wide(caption);
        unsafe { SendMessageW(hwnd, CB_ADDSTRING, 0, value.as_ptr() as isize); }
    }

    fn apply_control_font(state: &AppState) {
        let font = unsafe { GetStockObject(DEFAULT_GUI_FONT) };
        if font.is_null() {
            return;
        }
        for id in [
            ID_TITLE, ID_GAME_LABEL, ID_GAME, ID_BROWSE, ID_CONSOLE_LABEL,
            ID_CONSOLE, ID_OUTPUT_LABEL, ID_OUTPUT, ID_RENDER_SCALE_LABEL,
            ID_RENDER_SCALE, ID_WATCHDOG, ID_PRECOMPILE,
            ID_FRAMEGEN_LABEL, ID_FRAMEGEN, ID_SKIP_MOVIES,
            ID_AMBIENT, ID_FSR, ID_FSR_DIR_LABEL, ID_FSR_DIR, ID_FSR_BROWSE,
            ID_LAUNCH, ID_STATUS, ID_LOG_LABEL, ID_LOG,
        ] {
            let hwnd = unsafe { GetDlgItem(state.hwnd, i32::from(id)) };
            if !hwnd.is_null() {
                unsafe { SendMessageW(hwnd, WM_SETFONT, font as usize, 1); }
            }
        }
    }

    fn build_controls(state: &mut AppState) {
        control(state, ID_TITLE, "STATIC", "VICTORY LOW-END", 0, 0);
        control(state, ID_GAME_LABEL, "STATIC", "Исполняемый файл игры:", 0, 0);
        state.game_edit = control(state, ID_GAME, "EDIT", "", WS_BORDER | ES_AUTOHSCROLL, WS_EX_CLIENTEDGE);
        control(state, ID_BROWSE, "BUTTON", "Обзор...", 0, 0);
        control(state, ID_CONSOLE_LABEL, "STATIC", "Профиль:", 0, 0);
        state.console_combo = control(state, ID_CONSOLE, "COMBOBOX", "", CBS_DROPDOWNLIST | WS_VSCROLL, 0);
        add_combo(state.console_combo, "Series S (8 GB)");
        add_combo(state.console_combo, "Series X");
        unsafe { SendMessageW(state.console_combo, CB_SETCURSEL, 0, 0); }
        control(state, ID_OUTPUT_LABEL, "STATIC", "Разрешение:", 0, 0);
        state.output_combo = control(state, ID_OUTPUT, "COMBOBOX", "", CBS_DROPDOWNLIST | WS_VSCROLL, 0);
        for mode in ["1280x720", "1664x936", "1920x1080", "2560x1440"] { add_combo(state.output_combo, mode); }
        unsafe { SendMessageW(state.output_combo, CB_SETCURSEL, 2, 0); }
        control(state, ID_RENDER_SCALE_LABEL, "STATIC", "Масштаб рендера:", 0, 0);
        state.render_scale_combo = control(state, ID_RENDER_SCALE, "COMBOBOX", "", CBS_DROPDOWNLIST | WS_VSCROLL, 0);
        for scale in ["67% (по умолчанию)", "75%", "85%", "100%"] { add_combo(state.render_scale_combo, scale); }
        unsafe { SendMessageW(state.render_scale_combo, CB_SETCURSEL, 0, 0); }
        state.watchdog_check = control(state, ID_WATCHDOG, "BUTTON", "RAM watchdog (защита от нехватки памяти)", BS_AUTOCHECKBOX, 0);
        unsafe { SendMessageW(state.watchdog_check, BM_SETCHECK, BST_CHECKED as usize, 0); }
        control(state, ID_FRAMEGEN_LABEL, "STATIC", "Генерация кадров:", 0, 0);
        state.framegen_combo = control(state, ID_FRAMEGEN, "COMBOBOX", "", CBS_DROPDOWNLIST | WS_VSCROLL, 0);
        add_combo(state.framegen_combo, "Выключена");
        add_combo(state.framegen_combo, "Same-card 2x (RX 5700 XT)");
        add_combo(state.framegen_combo, "Same-card 3x (RX 5700 XT)");
        unsafe { SendMessageW(state.framegen_combo, CB_SETCURSEL, 0, 0); }
        state.skip_movies_check = control(state, ID_SKIP_MOVIES, "BUTTON", "Пропустить первый вступительный ролик (Bink)", BS_AUTOCHECKBOX, 0);
        unsafe { SendMessageW(state.skip_movies_check, BM_SETCHECK, BST_UNCHECKED as usize, 0); }
        state.ambient_check = control(state, ID_AMBIENT, "BUTTON", "Непрямое освещение (ambient light)", BS_AUTOCHECKBOX, 0);
        unsafe { SendMessageW(state.ambient_check, BM_SETCHECK, BST_UNCHECKED as usize, 0); }
        state.fsr_check = control(state, ID_FSR, "BUTTON", "AMD FSR (host bridge)", BS_AUTOCHECKBOX, 0);
        unsafe { SendMessageW(state.fsr_check, BM_SETCHECK, BST_UNCHECKED as usize, 0); }
        control(state, ID_FSR_DIR_LABEL, "STATIC", "Каталог AMD FSR SDK:", 0, 0);
        state.fsr_dir_edit = control(state, ID_FSR_DIR, "EDIT", "", WS_BORDER | ES_AUTOHSCROLL, WS_EX_CLIENTEDGE);
        state.fsr_browse = control(state, ID_FSR_BROWSE, "BUTTON", "Выбрать loader...", 0, 0);
        state.precompile_button = control(state, ID_PRECOMPILE, "BUTTON", "Компиляция шейдеров", 0, 0);
        state.launch_button = control(state, ID_LAUNCH, "BUTTON", "Запустить игру", 0, 0);
        state.status = control(state, ID_STATUS, "STATIC", "Готово к запуску", 0, 0);
        state.progress = control(
            state, ID_PROGRESS, "msctls_progress32", "", PBS_MARQUEE, 0,
        );
        unsafe { ShowWindow(state.progress, SW_HIDE); }
        control(state, ID_LOG_LABEL, "STATIC", "Журнал запуска:", 0, 0);
        state.log = control(state, ID_LOG, "EDIT", "", WS_BORDER | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY | WS_VSCROLL, WS_EX_CLIENTEDGE);
        unsafe { SendMessageW(state.log, EM_SETLIMITTEXT, 1_000_000, 0); }
        apply_launcher_settings(state);
        apply_control_font(state);
        update_render_scale_availability(state);

        if let Some(game) = std::env::args_os().nth(1).map(PathBuf::from).filter(|p| p.is_file()) {
            // A command-line path takes priority over the saved launcher path.
            set_text(state.game_edit, &game.to_string_lossy());
        } else if get_text(state.game_edit).trim().is_empty() {
            if let Some(game) = discover_game(&state.root) {
                set_text(state.game_edit, &game.to_string_lossy());
                append_log(state, &format!("Найдена игра: {}", game.display()));
            } else {
                append_log(state, "Выберите EXE игры кнопкой «Обзор...». ");
            }
        }
        append_log(state, &format!("Runtime: {}", state.root.display()));
        append_log(state, &format!("Настройки лаунчера: {}", state.settings_path.display()));
        layout(state);
        state.settings_ready = true;
        unsafe { SetTimer(state.hwnd, 1, 500, std::ptr::null_mut()); }
    }

    fn move_control(state: &AppState, id: u16, x: i32, y: i32, width: i32, height: i32) {
        let hwnd = unsafe { GetDlgItem(state.hwnd, i32::from(id)) };
        if !hwnd.is_null() {
            unsafe { MoveWindow(hwnd, x, y, width.max(1), height.max(1), 1); }
        }
    }

    fn layout(state: &AppState) {
        if state.hwnd.is_null() { return; }
        let mut rect = Rect { left: 0, top: 0, right: 0, bottom: 0 };
        unsafe { GetClientRect(state.hwnd, &mut rect); }
        let width = (rect.right - rect.left).max(1);
        let height = (rect.bottom - rect.top).max(1);
        let margin = 22;
        let browse_width = 92;
        let game_width = (width - margin * 2 - browse_width - 8).max(140);
        move_control(state, ID_TITLE, margin, 16, 300, 30);
        move_control(state, ID_GAME_LABEL, margin, 58, 240, 22);
        move_control(state, ID_GAME, margin, 82, game_width, 30);
        move_control(state, ID_BROWSE, margin + game_width + 8, 81, browse_width, 32);
        move_control(state, ID_CONSOLE_LABEL, margin, 128, 80, 22);
        // Keep enough window height allocated for the drop-down list.
        // Only the closed selection field is visible until the user opens it.
        move_control(state, ID_CONSOLE, margin + 82, 124, 180, 160);
        move_control(state, ID_OUTPUT_LABEL, margin + 285, 128, 82, 22);
        move_control(state, ID_OUTPUT, margin + 370, 124, 150, 160);
        move_control(state, ID_RENDER_SCALE_LABEL, margin, 168, 145, 22);
        move_control(state, ID_RENDER_SCALE, margin + 150, 164, 135, 160);
        move_control(state, ID_WATCHDOG, margin + 305, 168, 405, 24);
        move_control(state, ID_FRAMEGEN_LABEL, margin, 199, 125, 22);
        move_control(state, ID_FRAMEGEN, margin + 130, 195, 220, 160);
        move_control(state, ID_SKIP_MOVIES, margin + 365, 199, 350, 24);
        move_control(state, ID_AMBIENT, margin, 232, 300, 24);
        move_control(state, ID_FSR, margin + 315, 232, 260, 24);
        move_control(state, ID_FSR_DIR_LABEL, margin, 264, 112, 22);
        move_control(state, ID_FSR_DIR, margin + 118, 260, (width - margin * 2 - 118 - 112).max(180), 30);
        move_control(state, ID_FSR_BROWSE, width - margin - 112, 259, 112, 32);
        move_control(state, ID_PRECOMPILE, margin, 302, 190, 36);
        move_control(state, ID_LAUNCH, width - margin - 180, 302, 180, 36);
        move_control(state, ID_STATUS, margin, 345, width - margin * 2, 24);
        move_control(state, ID_PROGRESS, margin, 372, width - margin * 2, 12);
        move_control(state, ID_LOG_LABEL, margin, 391, width - margin * 2, 20);
        move_control(state, ID_LOG, margin, 414, width - margin * 2, (height - 431).max(64));
    }

    fn find_root(start: &Path) -> PathBuf {
        for path in start.ancestors() {
            if path.join(".victory-root").is_file()
                || path.join("target/diag/victory.exe").is_file()
                || path.join("target/release/victory.exe").is_file()
            { return path.to_path_buf(); }
        }
        start.to_path_buf()
    }

    fn discover_game(root: &Path) -> Option<PathBuf> {
        let mut candidates = vec![
            root.join("game_scarlett_master.exe"),
            root.join("Game/game_scarlett_master.exe"),
            root.join("Game/game.exe"),
        ];
        if let Some(parent) = root.parent() {
            candidates.push(parent.join("Game/game_scarlett_master.exe"));
        }
        candidates.into_iter().find(|p| p.is_file())
    }

    fn is_inside_repository(path: &Path) -> bool {
        path.ancestors().any(|ancestor| {
            ancestor.join(".victory-root").is_file()
                || ancestor.join(".git").exists()
                || (ancestor.join("Cargo.toml").is_file() && ancestor.join("docs/asset-policy.md").is_file())
        })
    }

    fn local_data_dir() -> Result<PathBuf, String> {
        let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
            .or_else(|| std::env::var_os("USERPROFILE").map(|p| PathBuf::from(p).join("AppData/Local")))
            .ok_or_else(|| "Не удалось определить LOCALAPPDATA или USERPROFILE.".to_owned())?;
        Ok(base.join("VIctory"))
    }

    fn toml_string(path: &Path) -> String {
        let escaped = path.to_string_lossy().replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\r', "\\r");
        format!("\"{escaped}\"")
    }

    fn write_config(path: &Path, game_dir: &Path, cache: &Path, data: &Path) -> Result<(), String> {
        let parent = path.parent().ok_or_else(|| "Некорректный путь victory.toml.".to_owned())?;
        fs::create_dir_all(parent).map_err(|e| format!("Не удалось создать {}: {e}", parent.display()))?;
        let contents = format!("[paths]\ngame_dir = {}\ncache_dir = {}\ndata_dir = {}\n",
            toml_string(game_dir), toml_string(cache), toml_string(data));
        fs::write(path, contents).map_err(|e| format!("Не удалось записать {}: {e}", path.display()))
    }

    fn combo_index(hwnd: Hwnd) -> usize {
        unsafe { SendMessageW(hwnd, CB_GETCURSEL, 0, 0).max(0) as usize }
    }

    fn launcher_settings_from_controls(state: &AppState) -> LauncherSettings {
        LauncherSettings {
            game_exe: get_text(state.game_edit),
            profile: combo_index(state.console_combo).min(1),
            output_mode: combo_index(state.output_combo).min(3),
            render_scale: combo_index(state.render_scale_combo).min(3),
            watchdog: watchdog_enabled(state),
            frame_generation: combo_index(state.framegen_combo).min(2),
            skip_movies: unsafe { SendMessageW(state.skip_movies_check, BM_GETCHECK, 0, 0) == BST_CHECKED },
            ambient: ambient_enabled(state),
            fsr: unsafe { SendMessageW(state.fsr_check, BM_GETCHECK, 0, 0) == BST_CHECKED },
            fsr_directory: get_text(state.fsr_dir_edit),
        }
    }

    fn apply_launcher_settings(state: &AppState) {
        let settings = load_launcher_settings(&state.settings_path);
        set_text(state.game_edit, &settings.game_exe);
        unsafe {
            SendMessageW(state.console_combo, CB_SETCURSEL, settings.profile, 0);
            SendMessageW(state.output_combo, CB_SETCURSEL, settings.output_mode, 0);
            SendMessageW(state.render_scale_combo, CB_SETCURSEL, settings.render_scale, 0);
            SendMessageW(state.framegen_combo, CB_SETCURSEL, settings.frame_generation, 0);
            SendMessageW(state.watchdog_check, BM_SETCHECK, if settings.watchdog { BST_CHECKED as usize } else { BST_UNCHECKED as usize }, 0);
            SendMessageW(state.skip_movies_check, BM_SETCHECK, if settings.skip_movies { BST_CHECKED as usize } else { BST_UNCHECKED as usize }, 0);
            SendMessageW(state.ambient_check, BM_SETCHECK, if settings.ambient { BST_CHECKED as usize } else { BST_UNCHECKED as usize }, 0);
            SendMessageW(state.fsr_check, BM_SETCHECK, if settings.fsr { BST_CHECKED as usize } else { BST_UNCHECKED as usize }, 0);
        }
        set_text(state.fsr_dir_edit, &settings.fsr_directory);
        if settings.fsr_directory.is_empty() {
            if let Some(dir) = std::env::var_os("VICTORY_FIDELITYFX_DIR") {
                set_text(state.fsr_dir_edit, &PathBuf::from(dir).to_string_lossy());
            }
        }
    }

    fn flush_launcher_settings(state: &mut AppState, force: bool) {
        if !force && !state.settings_dirty { return; }
        let settings = launcher_settings_from_controls(state);
        state.settings_dirty = false;
        if let Err(error) = save_launcher_settings(&state.settings_path, &settings) {
            append_log(state, &format!("Не удалось сохранить настройки лаунчера: {error}"));
        }
    }

    fn update_render_scale_availability(state: &AppState) {
        // Both Series profiles use the same signature-checked native-scale
        // hook. The FSR bridge is offered only for Series S, where the title
        // normally selects FidelityFX and the host upscaler can replace it.
        let series_s = combo_index(state.console_combo) == 0;
        let fsr_selected = unsafe {
            SendMessageW(state.fsr_check, BM_GETCHECK, 0, 0) == BST_CHECKED
        };
        unsafe {
            EnableWindow(state.render_scale_combo, 1);
            let scale_label = GetDlgItem(state.hwnd, i32::from(ID_RENDER_SCALE_LABEL));
            EnableWindow(scale_label, 1);
            let enabled = if series_s { 1 } else { 0 };
            EnableWindow(state.fsr_check, enabled);
            let path_enabled = if series_s && fsr_selected { 1 } else { 0 };
            EnableWindow(state.fsr_dir_edit, path_enabled);
            EnableWindow(state.fsr_browse, path_enabled);
            let fsr_label = GetDlgItem(state.hwnd, i32::from(ID_FSR_DIR_LABEL));
            EnableWindow(fsr_label, path_enabled);
        }
    }

    fn ambient_enabled(state: &AppState) -> bool {
        unsafe { SendMessageW(state.ambient_check, BM_GETCHECK, 0, 0) == BST_CHECKED }
    }

    fn fsr_enabled(state: &AppState) -> bool {
        let checked: bool =
            unsafe { SendMessageW(state.fsr_check, BM_GETCHECK, 0, 0) } == BST_CHECKED;
        let profile_index: usize = combo_index(state.console_combo);
        checked && profile_index == 0usize
    }

    fn without_verbatim_prefix(value: &str) -> String {
        let Some(path) = value.strip_prefix("\\\\?\\") else {
            return value.to_owned();
        };
        if let Some(unc) = path.strip_prefix("UNC\\") {
            format!("\\\\{unc}")
        } else {
            path.to_owned()
        }
    }

    fn selected_fsr_dir(state: &AppState) -> Result<PathBuf, String> {
        let entered = get_text(state.fsr_dir_edit);
        let text = entered.trim().trim_matches('"');
        if text.is_empty() {
            return Err("Для AMD FSR укажите каталог SDK, в котором находятся amd_fidelityfx_loader_dx12.dll и amd_fidelityfx_upscaler_dx12.dll.".to_owned());
        }

        // Do not call canonicalize() here: on Windows it adds the \\?\ verbatim
        // prefix. Keep the normal drive/UNC form for AMD's DLL loader.
        let entered_path = PathBuf::from(without_verbatim_prefix(text));
        let dir = if entered_path.is_absolute() {
            entered_path
        } else {
            state.root.join(entered_path)
        };
        let loader = dir.join("amd_fidelityfx_loader_dx12.dll");
        let upscaler = dir.join("amd_fidelityfx_upscaler_dx12.dll");
        if !loader.is_file() {
            return Err(format!("Не найден AMD FidelityFX API loader:\n{}", loader.display()));
        }
        if !upscaler.is_file() {
            return Err(format!("Не найден FSR upscaler provider:\n{}", upscaler.display()));
        }
        Ok(dir)
    }

    #[cfg(test)]
    mod fsr_path_tests {
        use super::without_verbatim_prefix;

        #[test]
        fn strips_extended_drive_prefix() {
            assert_eq!(
                without_verbatim_prefix(r"\\?\G:\GTA.6.Recomp-InsaneRamZes\victory\fidelityfx"),
                r"G:\GTA.6.Recomp-InsaneRamZes\victory\fidelityfx"
            );
        }

        #[test]
        fn converts_extended_unc_prefix() {
            assert_eq!(
                without_verbatim_prefix(r"\\?\UNC\server\share\fsr"),
                r"\\server\share\fsr"
            );
        }

        #[test]
        fn leaves_regular_paths_unchanged() {
            assert_eq!(
                without_verbatim_prefix(r"G:\Games\fidelityfx"),
                r"G:\Games\fidelityfx"
            );
        }
    }

    fn combo_text(hwnd: Hwnd) -> String {
        if hwnd.is_null() {
            return String::new();
        }
        let selected = unsafe { SendMessageW(hwnd, CB_GETCURSEL, 0, 0) };
        if selected < 0 {
            return String::new();
        }
        let length = unsafe {
            SendMessageW(hwnd, CB_GETLBTEXTLEN, selected as usize, 0)
        };
        if length < 0 {
            return String::new();
        }
        let mut buffer = vec![0u16; length as usize + 1];
        let copied = unsafe {
            SendMessageW(hwnd, CB_GETLBTEXT, selected as usize, buffer.as_mut_ptr() as isize)
        };
        if copied < 0 {
            return String::new();
        }
        String::from_utf16_lossy(&buffer[..copied as usize])
    }

    fn watchdog_enabled(state: &AppState) -> bool {
        unsafe { SendMessageW(state.watchdog_check, BM_GETCHECK, 0, 0) == BST_CHECKED }
    }

    fn memory_pressure(pid: u32) -> Option<String> {
        const GIB: u64 = 1024 * 1024 * 1024;
        let mut status = MemoryStatusEx {
            length: size_of::<MemoryStatusEx>() as u32, memory_load: 0,
            total_phys: 0, avail_phys: 0, total_page_file: 0, avail_page_file: 0,
            total_virtual: 0, avail_virtual: 0, avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 { return None; }

        let mut private_bytes = None;
        let process = unsafe { OpenProcess(0x0410, 0, pid) };
        if !process.is_null() {
            let mut counters: ProcessMemoryCountersEx = unsafe { zeroed() };
            counters.cb = size_of::<ProcessMemoryCountersEx>() as u32;
            if unsafe { GetProcessMemoryInfo(process, &mut counters, counters.cb) } != 0 {
                private_bytes = Some(counters.private_usage as u64);
            }
            unsafe { CloseHandle(process); }
        }

        let mut reasons = Vec::new();
        if status.avail_phys < 1536 * 1024 * 1024 {
            reasons.push(format!("свободно RAM {:.2} GiB", status.avail_phys as f64 / GIB as f64));
        }
        if status.memory_load >= 95 { reasons.push(format!("занято физической памяти {}%", status.memory_load)); }
        if let Some(bytes) = private_bytes && bytes > 27 * GIB {
            reasons.push(format!("private bytes процесса {:.2} GiB", bytes as f64 / GIB as f64));
        }
        (!reasons.is_empty()).then(|| reasons.join("; "))
    }

    fn prepare_user_dirs() -> Result<(PathBuf, PathBuf, PathBuf, PathBuf), String> {
        let local = local_data_dir()?;
        let cache = local.join("cache");
        let data = local.join("data");
        let logs = local.join("logs");
        if [&cache, &data, &logs].iter().any(|p| is_inside_repository(p)) {
            return Err("Каталог пользовательских данных оказался внутри репозитория.".to_owned());
        }
        for dir in [&cache, &data, &logs] {
            fs::create_dir_all(dir).map_err(|e| format!("Не удалось создать {}: {e}", dir.display()))?;
        }
        Ok((cache, data, logs, local.join("victory.toml")))
    }

    fn selected_game(state: &AppState) -> Result<(PathBuf, PathBuf), String> {
        let input = get_text(state.game_edit);
        let path = PathBuf::from(input.trim());
        let path = if path.is_relative() { state.root.join(path) } else { path };
        if !path.is_file() { return Err("Укажите существующий EXE-файл игры.".to_owned()); }
        let game = path.canonicalize().unwrap_or(path);
        if is_inside_repository(&game) {
            return Err("Игра должна находиться вне исходного репозитория Victory.".to_owned());
        }
        let game_dir = game.parent().ok_or_else(|| "Не удалось определить папку игры.".to_owned())?.to_path_buf();
        Ok((game, game_dir))
    }

    fn kill_process_tree(child: &mut Child) {
        let pid = child.id().to_string();
        // The warm command launches its own worker processes. Kill the whole
        // tree when the launcher closes, not only the parent process.
        let _ = Command::new("taskkill.exe")
            .args(["/PID", &pid, "/T", "/F"])
            .creation_flags(CREATE_NO_WINDOW)
            .status();
        let _ = child.kill();
    }

    fn precompile_shaders(state: &mut AppState) {
        flush_launcher_settings(state, true);
        if state.shader_child.is_some() { return; }
        if state.warm_child.is_some() {
            error_box(state.hwnd, "Дождитесь завершения предварительной компиляции pipeline перед shader precompile.");
            return;
        }
        if state.child.is_some() {
            error_box(state.hwnd, "Сначала завершите игру: precompile использует тот же shader cache.");
            return;
        }
        let (game, game_dir) = match selected_game(state) { Ok(v) => v, Err(e) => { error_box(state.hwnd, &e); return; } };
        let runtime = state.root.join("target").join("diag").join("victory.exe");
        if !runtime.is_file() {
            error_box(state.hwnd, &format!("Runtime не найден:\n{}\n\nСначала соберите проект.", runtime.display()));
            return;
        }
        let (cache, data, logs, config) = match prepare_user_dirs() { Ok(v) => v, Err(e) => { error_box(state.hwnd, &e); return; } };
        if let Err(e) = write_config(&config, &game_dir, &cache, &data) { error_box(state.hwnd, &e); return; }
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let log_path = logs.join(format!("shader_precompile_{stamp}.log"));
        let stdout = match File::create(&log_path) { Ok(f) => f, Err(e) => { error_box(state.hwnd, &format!("{}: {e}", log_path.display())); return; } };
        let stderr = match stdout.try_clone() { Ok(f) => f, Err(e) => { error_box(state.hwnd, &format!("Не удалось открыть журнал: {e}")); return; } };
        let log_reader = match File::open(&log_path) {
            Ok(file) => file,
            Err(e) => { error_box(state.hwnd, &format!("Не удалось открыть журнал для отображения: {e}")); return; }
        };
        let mut command = Command::new(&runtime);
        command.arg("shaders").arg(&game_dir).arg("--jobs").arg("4")
            .current_dir(&state.root).stdout(Stdio::from(stdout)).stderr(Stdio::from(stderr))
            .creation_flags(CREATE_NO_WINDOW)
            .env("VICTORY_CONFIG", &config).env("VICTORY_GAME_DIR", &game_dir)
            .env("VICTORY_CACHE_DIR", &cache).env("VICTORY_DATA_DIR", &data).env("VICTORY_LOG", "info")
            // RX 5700 XT (RDNA1): wave lanes 32..64, mesh tier 0. Keep
            // translation fingerprint aligned with the runtime's compute fallback.
            .env("VICTORY_HOST_MAX_WAVE", "64")
            .env("VICTORY_HOST_MIN_WAVE", "32")
            .env("VICTORY_HOST_RDNA", "1")
            .env("VICTORY_EMULATE_MESH", "1");
        match command.spawn() {
            Ok(child) => {
                let pid = child.id();
                state.shader_child = Some(child);
                state.shader_log_reader = Some(log_reader);
                set_shader_progress(state, true);
                state.shader_log_pending.clear();
                unsafe { EnableWindow(state.precompile_button, 0); EnableWindow(state.launch_button, 0); }
                set_text(state.status, &format!("Компиляция шейдеров запущена (PID {pid})"));
                append_log(state, &format!("Shader precompile: {}", game.display()));
                append_log(state, &format!("Cache: {}", cache.display()));
                append_log(state, "Host caps: AMD RDNA1, wave lanes 32..64, software mesh fallback");
                append_log(state, &format!("Журнал компиляции: {}", log_path.display()));
            }
            Err(e) => { error_box(state.hwnd, &format!("Не удалось запустить компиляцию шейдеров: {e}")); append_log(state, &format!("Ошибка shader precompile: {e}")); }
        }
    }

    fn spawn_known_pipeline_warm(
        runtime: &Path,
        game_dir: &Path,
        cache: &Path,
        data: &Path,
        config: &Path,
        logs: &Path,
        root: &Path,
    ) -> Result<Option<(Child, File, PathBuf)>, String> {
        let known = cache.join("pipelines").join("known-pipelines.bin");
        let known_bytes = match fs::metadata(&known) {
            Ok(metadata) => metadata.len(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(format!("Не удалось проверить {}: {error}", known.display())),
        };
        if known_bytes < 4 {
            return Ok(None);
        }

        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let log_path = logs.join(format!("pipeline_warm_{stamp}.log"));
        let stdout = File::create(&log_path)
            .map_err(|error| format!("{}: {error}", log_path.display()))?;
        let stderr = stdout.try_clone()
            .map_err(|error| format!("Не удалось открыть журнал prewarm: {error}"))?;
        let reader = File::open(&log_path)
            .map_err(|error| format!("Не удалось открыть журнал prewarm для чтения: {error}"))?;

        let mut command = Command::new(runtime);
        command.arg("warm").arg("--jobs").arg("2")
            .current_dir(root)
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(stderr))
            .creation_flags(CREATE_NO_WINDOW);
        // Match the main runtime's environment policy. Keep the Windows
        // process environment but clear inherited tuning flags before
        // installing the same translation-affecting values as the game.
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy().to_ascii_uppercase();
            if name.starts_with("VICTORY_") || name.starts_with("MIMALLOC_") {
                command.env_remove(key);
            }
        }
        command.env("VICTORY_CONFIG", config)
            .env("VICTORY_GAME_DIR", game_dir)
            .env("VICTORY_CACHE_DIR", cache)
            .env("VICTORY_DATA_DIR", data)
            .env("VICTORY_LOG", "info")
            .env("VICTORY_RT_MISS", "1")
            .env("VICTORY_D3D12_BACKGROUND", "0");
        let child = command.spawn()
            .map_err(|error| format!("Не удалось запустить offline pipeline warmup: {error}"))?;
        Ok(Some((child, reader, log_path)))
    }

    fn launch_game(state: &mut AppState) {
        flush_launcher_settings(state, true);
        if state.child.is_some() || state.warm_child.is_some() { return; }
        let resume_after_warm = std::mem::replace(&mut state.warm_resume, false);
        if state.shader_child.is_some() {
            error_box(state.hwnd, "Дождитесь завершения компиляции шейдеров перед запуском игры.");
            return;
        }
        let (game, game_dir) = match selected_game(state) { Ok(v) => v, Err(e) => { error_box(state.hwnd, &e); return; } };
        let game_dir = game_dir.as_path();
        let build = "diag";
        let console = if combo_index(state.console_combo) == 1 { "series-x" } else { "series-s" };
        let console_label = if console == "series-x" { "Series X" } else { "Series S (8 GB)" };
        let runtime = state.root.join("target").join(build).join("victory.exe");
        if !runtime.is_file() {
            error_box(state.hwnd, &format!("Runtime не найден:\\n{}\\n\\nСначала выполните scripts\\\\build-local.ps1 или scripts\\\\build-zip.ps1.", runtime.display()));
            return;
        }
        let (cache, data, logs, config) = match prepare_user_dirs() { Ok(v) => v, Err(e) => { error_box(state.hwnd, &e); return; } };
        if let Err(e) = write_config(&config, game_dir, &cache, &data) { error_box(state.hwnd, &e); return; }
        let display_mode = combo_text(state.output_combo);
        let render_scale_mode = combo_index(state.render_scale_combo);
        let framegen_mode = combo_index(state.framegen_combo);
        if !["1280x720", "1664x936", "1920x1080", "2560x1440"].contains(&display_mode.as_str()) {
            error_box(state.hwnd, "Не удалось прочитать выбранное разрешение. Выберите значение в списке и повторите запуск.");
            return;
        }
        let render_scale = match render_scale_mode {
            0 => "0.6666667", // Explicit 2/3; supported by both title upscalers.
            1 => "0.75",
            2 => "0.85",
            3 => "1.0",
            _ => {
                error_box(state.hwnd, "Не удалось прочитать масштаб рендера. Выберите значение в списке и повторите запуск.");
                return;
            }
        };
        let ambient = ambient_enabled(state);
        let use_fsr = fsr_enabled(state);
        let fsr_dir = if use_fsr {
            match selected_fsr_dir(state) {
                Ok(dir) => Some(dir),
                Err(e) => { error_box(state.hwnd, &e); return; }
            }
        } else {
            None
        };

        let prewarm_note = if resume_after_warm {
            "Prewarm завершён; запускаю игру.".to_owned()
        } else {
            match spawn_known_pipeline_warm(&runtime, game_dir, &cache, &data, &config, &logs, &state.root) {
                Ok(Some((child, reader, log_path))) => {
                    let pid = child.id();
                    state.warm_child = Some(child);
                    state.warm_log_reader = Some(reader);
                    state.warm_log_pending.clear();
                    state.warm_log_path = Some(log_path.clone());
                    set_shader_progress(state, true);
                    set_text(state.status, &format!("Предварительная компиляция pipeline (PID {pid})"));
                    append_log(state, "До запуска игры компилирую все ранее сохранённые title pipelines.");
                    append_log(state, "Ранние PSO обрабатываются первыми; новые для первого запуска останутся runtime fallback.");
                    append_log(state, &format!("Журнал prewarm: {}", log_path.display()));
                    unsafe {
                        EnableWindow(state.launch_button, 0);
                        EnableWindow(state.precompile_button, 0);
                    }
                    return;
                }
                Ok(None) => {
                    "Prewarm пропущен: база title pipelines пока пуста; первый запуск сформирует её.".to_owned()
                }
                Err(error) => {
                    append_log(state, &format!("Prewarm не запущен, продолжаю обычный запуск: {error}"));
                    "Prewarm не выполнен; новые PSO будут подготовлены во время загрузки.".to_owned()
                }
            }
        };

        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let stdout_path = logs.join(format!("run_{stamp}.log"));
        let stderr_path = logs.join(format!("run_{stamp}.err.log"));
        let stdout = match File::create(&stdout_path) { Ok(f) => f, Err(e) => { error_box(state.hwnd, &format!("{}: {e}", stdout_path.display())); return; } };
        let stderr = match File::create(&stderr_path) { Ok(f) => f, Err(e) => { error_box(state.hwnd, &format!("{}: {e}", stderr_path.display())); return; } };

        let keep_amd_glass_prepass = std::env::var_os("VICTORY_AMD_GLASS_PREPASS")
            .is_some_and(|value| value.to_string_lossy() == "1");
        let mut command = Command::new(&runtime);
        command.arg("run").arg(&game).arg("--console").arg(console).arg("--execute")
            .current_dir(&state.root).stdout(Stdio::from(stdout)).stderr(Stdio::from(stderr))
            .creation_flags(CREATE_NO_WINDOW);
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy().to_ascii_uppercase();
            if name.starts_with("VICTORY_") || name.starts_with("MIMALLOC_") {
                command.env_remove(key);
            }
        }
        command.env("VICTORY_CONFIG", &config)
            .env("VICTORY_GAME_DIR", game_dir)
            .env("VICTORY_CACHE_DIR", &cache)
            .env("VICTORY_DATA_DIR", &data)
            .env("VICTORY_LOG", "info")
            .env("VICTORY_RT_MISS", "1")
            .env("VICTORY_MEMORY_CARD_MB", "512")
            .env("VICTORY_COMPILER_GUARD", "1")
            // Record the exact title pipeline descriptions so the next launch
            // can compile their host PSOs before executing the title.
            .env("VICTORY_PIPELINE_BOOK", "1")
            .env("VICTORY_DISPLAY_MODE", &display_mode)
            .env("VICTORY_OUTPUT", &display_mode)
            // Match the optimized non-Safe profile from scripts/play.ps1.
            // Keep the launcher's selected resolution, upscaler and memory
            // budget above; only install the renderer's performance switches.
            .env("VICTORY_TEXTURE_NO_WAIT", "1")
            .env("VICTORY_RELAY", "2")
            .env("VICTORY_WIDE_BACK", "1")
            .env("VICTORY_CARD_REHASH_RUNS", "1")
            .env("VICTORY_JOIN_COPIES", "1")
            .env("VICTORY_INDIRECT_WINDOW", "1")
            .env("VICTORY_RELAY_COPY", "1")
            .env("VICTORY_CARD_STEPS", "2")
            .env("VICTORY_INDIRECT_BATCH", "2")
            .env("VICTORY_MAP_THREADS", "1")
            .env("VICTORY_TITLE_PRIORITIES", "0")
            .env("VICTORY_CARD_AWAKE", "0")
            .env("VICTORY_SHOW_AFTER", "1")
            .env("VICTORY_PORT_CONSTANTS", "0")
            // Keep D3D12 driver-side background PSO/shader work from competing
            // with the title's CPU command preparation during gameplay.
            .env("VICTORY_D3D12_BACKGROUND", "0")
            // Spend the 8 GB card's limited 256 MiB buffer-copy budget on
            // sizeable shader-written buffers instead of many tiny ones.
            .env("VICTORY_CARD_BUFFERS_MIN_MB", "1")
            // Move list translation and submission off the title's recording
            // threads. The runtime validates relay/cut prerequisites before
            // it starts these workers and reports a warning if they are absent.
            .env("VICTORY_THIN", "1")
            .env("VICTORY_JOIN_PARTS", "8")
            .env("VICTORY_UPLOAD_AHEAD", "1")
            .env("VICTORY_ASYNC_SUBMIT", "1")
            .env("VICTORY_PORT_GUARD", "1")
            .env("VICTORY_PORT_JOURNAL", "1")
            // Mark descriptor slots at the title stores; missed sites are still
            // covered by the renderer port's periodic write-watch fallback.
            .env("VICTORY_PORT_DESCRIPTORS", "1")
            .env("VICTORY_CARD_TOUCHED", "1")
            .env("VICTORY_CARD_COMPARE_EVERY", "30");
        if keep_amd_glass_prepass {
            command.env("VICTORY_AMD_GLASS_PREPASS", "1");
        }
        if ambient {
            command.env("VICTORY_AMBIENT", "1");
        }
        if use_fsr {
            // The console title imports the Xbox FidelityFX loader ABI.
            // VIctory's HLE translates it to AMD's PC loader and records the
            // provider dispatch into the title's host D3D12 command list.
            command.env("VICTORY_FSR_PC", "1")
                .env("VICTORY_FIDELITYFX_DIR", fsr_dir.as_ref().expect("FSR directory validated"))
                .env("VICTORY_UPSCALER", "7")
                // A separate name keeps the legacy fixed-offset FFX patch
                // out of the way; title_patch applies the signature-scanned
                // render-size hook after the host provider has been loaded.
                .env("VICTORY_FSR_SCALE", render_scale);
        } else {
            command.env("VICTORY_RENDER_SCALE", render_scale);
            if console == "series-s" {
                // Native Series S FidelityFX is not a host DXIL path. Keep
                // the title's own temporal upscaler unless PC FSR is selected.
                command.env("VICTORY_OWN_UPSCALER", "1");
            }
        }
        // Same-card interpolation is opt-in. The native render path remains unchanged.
        match framegen_mode {
            1 => {
                command.env("VICTORY_IGPU_FG", "2")
                    .env("VICTORY_IGPU_FG_DEVICE", "same");
            }
            2 => {
                command.env("VICTORY_IGPU_FG", "3")
                    .env("VICTORY_IGPU_FG_DEVICE", "same");
            }
            _ => {}
        }
        let skip_movies = unsafe {
            SendMessageW(state.skip_movies_check, BM_GETCHECK, 0, 0)
        } == BST_CHECKED as isize;
        if skip_movies {
            // The runtime wraps BinkWait/BinkNextFrame for non-looping movies.
            command.env("VICTORY_SKIP_MOVIES", "first");
        }

        match command.spawn() {
            Ok(child) => {
                let pid = child.id();
                state.child = Some(child);
                unsafe { EnableWindow(state.launch_button, 0); }
                set_text(state.status, &format!("Runtime запущен (PID {pid})"));
                append_log(state, &format!("Игра: {}", game.display()));
                state.watchdog_pressure_samples = 0;
                state.watchdog_triggered = false;
                append_log(state, &format!("Runtime: {} ({build}, {console})", runtime.display()));
                append_log(state, &format!("Профиль: {console_label}"));
                append_log(state, &format!("Разрешение вывода игры: {display_mode}"));
                append_log(state, "Профиль производительности: optimized (scripts/play.ps1, не Safe).");
                append_log(state, "Pipeline book: VICTORY_PIPELINE_BOOK=1 — сохраняю все известные описания PSO для prewarm перед следующим запуском.");
                append_log(state, &prewarm_note);
                append_log(state, "Renderer workers: VICTORY_THIN=1, VICTORY_ASYNC_SUBMIT=1, VICTORY_RELAY=2.");
                append_log(state, "Optimizations: JOIN_PARTS=8, UPLOAD_AHEAD=1, PORT_GUARD=1, PORT_JOURNAL=1, CARD_TOUCHED=1, CARD_COMPARE_EVERY=30.");
                append_log(state, "D3D12 driver background shader/PSO work: disabled (VICTORY_D3D12_BACKGROUND=0). Set it to 1 to restore the driver default.");
                append_log(state, "VRAM buffer policy: shader-written title buffers >=1 MiB are preferred for GPU-side tracking (VICTORY_CARD_BUFFERS_MIN_MB=1).");
                if use_fsr {
                    append_log(state, &format!("Апскейлер: AMD FidelityFX FSR через host bridge (VICTORY_FSR_PC=1, VICTORY_UPSCALER=7)."));
                    append_log(state, &format!("FSR SDK: {}", fsr_dir.as_ref().expect("validated FSR directory").display()));
                    append_log(state, &format!("Масштаб FSR: {} (VICTORY_FSR_SCALE={render_scale}).", match render_scale_mode {
                        0 => "67%", 1 => "75%", 2 => "85%", 3 => "100%", _ => "неизвестно"
                    }));
                } else {
                    append_log(state, &format!(
                        "Масштаб рендера: {} (VICTORY_RENDER_SCALE={render_scale}).",
                        match render_scale_mode {
                            0 => "67%", 1 => "75%", 2 => "85%", 3 => "100%", _ => "неизвестное значение"
                        }
                    ));
                    append_log(state, if console == "series-s" {
                        "Апскейлер: собственный temporal upscaler (VICTORY_OWN_UPSCALER=1); PC FSR отключён."
                    } else {
                        "Апскейлер: собственный temporal upscaler Series X."
                    });
                }
                append_log(state, if ambient {
                    "Непрямое освещение: включено (VICTORY_AMBIENT=1)."
                } else {
                    "Непрямое освещение: выключено (переключатель лаунчера снят)."
                });
                append_log(state, match framegen_mode {
                    1 => "Frame Generation: same-card 2x; отображаемые кадры интерполируются, simulation FPS не меняется.",
                    2 => "Frame Generation: same-card 3x; отображаемые кадры интерполируются, simulation FPS не меняется.",
                    _ => "Frame Generation: выключена.",
                });
                append_log(state, if skip_movies {
                    "Пропуск Bink-видео включён: будет пропущен первый нелупящийся ролик."
                } else {
                    "Пропуск Bink-видео выключен."
                });
                append_log(state, &format!("RAM watchdog: {}", if watchdog_enabled(state) { "включён (3 последовательных критических замера)" } else { "выключен" }));
                append_log(state, &format!("stdout: {}", stdout_path.display()));
                append_log(state, &format!("stderr: {}", stderr_path.display()));
            }
            Err(e) => { error_box(state.hwnd, &format!("Не удалось запустить runtime: {e}")); append_log(state, &format!("Ошибка запуска: {e}")); }
        }
    }

    fn browse_game(state: &AppState) {
        let mut buffer = vec![0u16; 32_768];
        let filter: Vec<u16> = "Исполняемые файлы (*.exe)\0*.exe\0Все файлы (*.*)\0*.*\0\0".encode_utf16().collect();
        let title = wide("Выберите исполняемый файл игры");
        let mut dialog: OpenFileNameW = unsafe { zeroed() };
        dialog.struct_size = size_of::<OpenFileNameW>() as u32;
        dialog.owner = state.hwnd;
        dialog.filter = filter.as_ptr();
        dialog.filter_index = 1;
        dialog.file = buffer.as_mut_ptr();
        dialog.max_file = buffer.len() as u32;
        dialog.title = title.as_ptr();
        dialog.flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if unsafe { GetOpenFileNameW(&mut dialog) } != 0 {
            let end = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
            let path = std::ffi::OsString::from_wide(&buffer[..end]);
            set_text(state.game_edit, &PathBuf::from(path).to_string_lossy());
        }
    }

    fn browse_fsr(state: &AppState) {
        let mut buffer = vec![0u16; 32_768];
        let filter: Vec<u16> =
            "AMD FidelityFX loader (amd_fidelityfx_loader_dx12.dll)\0amd_fidelityfx_loader_dx12.dll\0Все файлы (*.*)\0*.*\0\0"
                .encode_utf16()
                .collect();
        let title = wide("Выберите amd_fidelityfx_loader_dx12.dll из каталога AMD FSR SDK");
        let mut dialog: OpenFileNameW = unsafe { zeroed() };
        dialog.struct_size = size_of::<OpenFileNameW>() as u32;
        dialog.owner = state.hwnd;
        dialog.filter = filter.as_ptr();
        dialog.filter_index = 1;
        dialog.file = buffer.as_mut_ptr();
        dialog.max_file = buffer.len() as u32;
        dialog.title = title.as_ptr();
        dialog.flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
        if unsafe { GetOpenFileNameW(&mut dialog) } != 0 {
            let end = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
            let selected = PathBuf::from(std::ffi::OsString::from_wide(&buffer[..end]));
            if !selected
                .file_name()
                .is_some_and(|name| name.to_string_lossy().eq_ignore_ascii_case("amd_fidelityfx_loader_dx12.dll"))
            {
                error_box(
                    state.hwnd,
                    "Выберите именно amd_fidelityfx_loader_dx12.dll. Рядом должен находиться amd_fidelityfx_upscaler_dx12.dll.",
                );
                return;
            }
            if let Some(dir) = selected.parent() {
                set_text(state.fsr_dir_edit, &dir.to_string_lossy());
            }
        }
    }

    fn poll_child(state: &mut AppState) {
        // Stream compiler and pipeline-prewarm output into the GUI log.
        poll_shader_output(state, false);
        poll_warm_output(state, false);

        if watchdog_enabled(state) && !state.watchdog_triggered {
            if let Some(pid) = state.child.as_ref().map(Child::id) {
                if let Some(reason) = memory_pressure(pid) {
                    state.watchdog_pressure_samples = state.watchdog_pressure_samples.saturating_add(1);
                    if state.watchdog_pressure_samples >= 3 {
                        state.watchdog_triggered = true;
                        append_log(state, &format!("RAM WATCHDOG: критическое давление памяти подтверждено 3 раза: {reason}"));
                        append_log(state, "RAM WATCHDOG: завершаю runtime, чтобы не допустить системного OOM/зависания Windows.");
                        set_text(state.status, "RAM watchdog: остановка игры из-за критической нехватки памяти");
                        if let Some(child) = state.child.as_mut() {
                            if let Err(e) = child.kill() { append_log(state, &format!("RAM watchdog: не удалось остановить runtime: {e}")); }
                        }
                    }
                } else { state.watchdog_pressure_samples = 0; }
            } else { state.watchdog_pressure_samples = 0; }
        } else if !watchdog_enabled(state) { state.watchdog_pressure_samples = 0; }

        let result = match state.child.as_mut() {
            Some(child) => match child.try_wait() { Ok(Some(s)) => Some(Ok(s.code().unwrap_or(-1))), Ok(None) => None, Err(e) => Some(Err(e.to_string())) },
            None => None,
        };
        if let Some(result) = result {
            state.child = None;
            state.watchdog_pressure_samples = 0;
            unsafe { EnableWindow(state.launch_button, 1); }
            match result {
                Ok(code) => {
                    if state.watchdog_triggered {
                        append_log(state, "Runtime остановлен RAM watchdog.");
                        set_text(state.status, "Игра остановлена RAM watchdog");
                    } else {
                        set_text(state.status, &format!("Runtime завершился (код {code})"));
                        append_log(state, &format!("Код завершения: {code}"));
                    }
                    state.watchdog_triggered = false;
                }
                Err(e) => { set_text(state.status, "Ошибка проверки процесса"); append_log(state, &format!("Ошибка: {e}")); }
            }
        }

        let shader_result = match state.shader_child.as_mut() {
            Some(child) => match child.try_wait() { Ok(Some(s)) => Some(Ok(s.code().unwrap_or(-1))), Ok(None) => None, Err(e) => Some(Err(e.to_string())) },
            None => None,
        };
        if let Some(result) = shader_result {
            set_shader_progress(state, false);
            // The process has exited and closed its output handles; drain the
            // final bytes before releasing the reader and reporting the exit.
            poll_shader_output(state, true);
            state.shader_log_reader = None;
            state.shader_child = None;
            unsafe { EnableWindow(state.precompile_button, 1); EnableWindow(state.launch_button, 1); }
            match result {
                Ok(0) => { set_text(state.status, "Компиляция шейдеров завершена"); append_log(state, "Shader precompile завершился успешно."); }
                Ok(code) => {
                    set_text(state.status, &format!("Ошибка компиляции шейдеров (код {code})"));
                    append_log(state, &format!("Shader precompile завершился с кодом {code}. Проверьте shader_precompile_*.log."));
                }
                Err(e) => { set_text(state.status, "Ошибка проверки компиляции шейдеров"); append_log(state, &format!("Ошибка ожидания shader precompile: {e}")); }
            }
        }

        let warm_result = match state.warm_child.as_mut() {
            Some(child) => match child.try_wait() {
                Ok(Some(status)) => Some(Ok(status.code().unwrap_or(-1))),
                Ok(None) => None,
                Err(error) => Some(Err(error.to_string())),
            },
            None => None,
        };
        if let Some(result) = warm_result {
            poll_warm_output(state, true);
            state.warm_log_reader = None;
            state.warm_log_pending.clear();
            state.warm_child = None;
            state.warm_log_path = None;
            set_shader_progress(state, false);
            unsafe {
                EnableWindow(state.precompile_button, 1);
                EnableWindow(state.launch_button, 1);
            }
            match result {
                Ok(0) => {
                    append_log(state, "Offline pipeline warmup завершён; запускаю игру.");
                    set_text(state.status, "Пайплайны подготовлены; запускаю игру");
                }
                Ok(code) => {
                    append_log(state, &format!("Offline pipeline warmup завершился с кодом {code}; запускаю игру с runtime PSO fallback."));
                    set_text(state.status, "Prewarm не полностью завершён; запускаю игру");
                }
                Err(error) => {
                    append_log(state, &format!("Ошибка ожидания offline pipeline warmup: {error}; запускаю игру с runtime PSO fallback."));
                    set_text(state.status, "Ошибка prewarm; запускаю игру");
                }
            }
            state.warm_resume = true;
            launch_game(state);
            return;
        }
    }

    unsafe extern "system" fn window_proc(hwnd: Hwnd, message: u32, w_param: usize, l_param: isize) -> isize {
        if message == WM_NCCREATE {
            let create = unsafe { &*(l_param as *const CreateStructW) };
            unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, create.create_params as isize); }
        }
        let pointer = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut AppState;
        if pointer.is_null() { return unsafe { DefWindowProcW(hwnd, message, w_param, l_param) }; }
        let state = unsafe { &mut *pointer };
        match message {
            WM_CREATE => { state.hwnd = hwnd; build_controls(state); 0 }
            WM_SIZE => { layout(state); 0 }
            WM_COMMAND => {
                let id = (w_param & 0xFFFF) as u16;
                let notification = ((w_param >> 16) & 0xFFFF) as u16;
                match id {
                    ID_BROWSE => browse_game(state),
                    ID_CONSOLE | ID_FSR => update_render_scale_availability(state),
                    ID_FSR_BROWSE => browse_fsr(state),
                    ID_LAUNCH => launch_game(state),
                    ID_PRECOMPILE => precompile_shaders(state),
                    _ => {}
                }
                let persisted_change = match id {
                    ID_GAME | ID_FSR_DIR => notification == EN_CHANGE,
                    ID_CONSOLE | ID_OUTPUT | ID_RENDER_SCALE | ID_FRAMEGEN => notification == CBN_SELCHANGE,
                    ID_WATCHDOG | ID_SKIP_MOVIES | ID_AMBIENT | ID_FSR => notification == 0,
                    _ => false,
                };
                if state.settings_ready && persisted_change {
                    state.settings_dirty = true;
                }
                0
            }
            WM_TIMER => { flush_launcher_settings(state, false); poll_child(state); 0 }
            WM_CLOSE => {
                flush_launcher_settings(state, true);
                unsafe { DefWindowProcW(hwnd, message, w_param, l_param) }
            }
            WM_DESTROY => {
                if let Some(child) = state.child.as_mut() { let _ = child.kill(); }
                if let Some(child) = state.shader_child.as_mut() { let _ = child.kill(); }
                if let Some(child) = state.warm_child.as_mut() { kill_process_tree(child); }
                unsafe { KillTimer(hwnd, 1); SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0); drop(Box::from_raw(pointer)); PostQuitMessage(0); }
                0
            }
            _ => unsafe { DefWindowProcW(hwnd, message, w_param, l_param) },
        }
    }

    pub fn run() {
        let launcher = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("VIctoryLauncher.exe"));
        let launcher_dir = launcher.parent().unwrap_or(Path::new(".")).to_path_buf();
        let root = find_root(&launcher_dir);
        let settings_path = match local_data_dir() {
            Ok(directory) => directory.join("launcher.ini"),
            Err(error) => {
                error_box(std::ptr::null_mut(), &format!("Не удалось определить каталог настроек лаунчера: {error}"));
                return;
            }
        };
        let instance = unsafe { GetModuleHandleW(std::ptr::null()) };
        let class_name = wide("VIctoryLowEndLauncherWindow");
        let title = wide("VICTORY LOW-END");
        unsafe { InitCommonControls(); }
        let cursor = unsafe { LoadCursorW(std::ptr::null_mut(), 32512usize as *const u16) };
        let class = WndClassW {
            style: 0, wnd_proc: Some(window_proc), cls_extra: 0, wnd_extra: 0,
            instance, icon: std::ptr::null_mut(), cursor, background: 16usize as Hbrush,
            menu_name: std::ptr::null(), class_name: class_name.as_ptr(),
        };
        if unsafe { RegisterClassW(&class) } == 0 { error_box(std::ptr::null_mut(), "Не удалось зарегистрировать окно лаунчера."); return; }
        let state = AppState {
            hwnd: std::ptr::null_mut(), instance, game_edit: std::ptr::null_mut(),
            console_combo: std::ptr::null_mut(), output_combo: std::ptr::null_mut(),
            render_scale_combo: std::ptr::null_mut(), watchdog_check: std::ptr::null_mut(),
            framegen_combo: std::ptr::null_mut(),
            skip_movies_check: std::ptr::null_mut(),
            ambient_check: std::ptr::null_mut(), fsr_check: std::ptr::null_mut(),
            fsr_dir_edit: std::ptr::null_mut(), fsr_browse: std::ptr::null_mut(),
            launch_button: std::ptr::null_mut(),
            precompile_button: std::ptr::null_mut(), status: std::ptr::null_mut(),
            progress: std::ptr::null_mut(), log: std::ptr::null_mut(),
            root, settings_path, settings_ready: false, settings_dirty: false,
            child: None, warm_child: None, warm_log_reader: None,
            warm_log_pending: Vec::new(), warm_log_path: None, warm_resume: false,
            shader_child: None, shader_log_reader: None, shader_log_pending: Vec::new(),
            watchdog_pressure_samples: 0, watchdog_triggered: false,
        };
        let raw = Box::into_raw(Box::new(state));
        let hwnd = unsafe { CreateWindowExW(0, class_name.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            100, 100, 800, 700, std::ptr::null_mut(), std::ptr::null_mut(), instance, raw as *mut c_void) };
        if hwnd.is_null() { unsafe { drop(Box::from_raw(raw)); } error_box(std::ptr::null_mut(), "Не удалось создать окно лаунчера."); return; }
        unsafe { ShowWindow(hwnd, SW_SHOWNORMAL); UpdateWindow(hwnd); }
        let mut message: Msg = unsafe { zeroed() };
        loop {
            let result = unsafe { GetMessageW(&mut message, std::ptr::null_mut(), 0, 0) };
            if result <= 0 { break; }
            unsafe { TranslateMessage(&message); DispatchMessageW(&message); }
        }
    }
}

#[cfg(windows)]
fn main() {
    app::run();
}
