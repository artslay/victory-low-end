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
    const WM_CREATE: u32 = 0x0001;
    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_COMMAND: u32 = 0x0111;
    const WM_TIMER: u32 = 0x0113;
    const WM_NCCREATE: u32 = 0x0081;
    const GWLP_USERDATA: i32 = -21;
    const SW_SHOWNORMAL: i32 = 1;
    const CB_ADDSTRING: u32 = 0x0143;
    const CB_GETCURSEL: u32 = 0x0147;
    const CB_SETCURSEL: u32 = 0x014E;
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

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> Hinstance;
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
        launch_button: Hwnd,
        status: Hwnd,
        log: Hwnd,
        root: PathBuf,
        child: Option<Child>,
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

    fn error_box(hwnd: Hwnd, message: &str) {
        let text = wide(message);
        let title = wide("VIctory Launcher");
        unsafe { MessageBoxW(hwnd, text.as_ptr(), title.as_ptr(), MB_OK | MB_ICONERROR); }
    }

    fn control(state: &AppState, id: u16, class: &str, caption: &str, style: u32, ex_style: u32) -> Hwnd {
        let class = wide(class);
        let caption = wide(caption);
        unsafe {
            CreateWindowExW(ex_style, class.as_ptr(), caption.as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | style, 0, 0, 10, 10,
                state.hwnd, id as usize as Hmenu, state.instance, std::ptr::null_mut())
        }
    }

    fn add_combo(hwnd: Hwnd, caption: &str) {
        let value = wide(caption);
        unsafe { SendMessageW(hwnd, CB_ADDSTRING, 0, value.as_ptr() as isize); }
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
        state.launch_button = control(state, ID_LAUNCH, "BUTTON", "Запустить игру", 0, 0);
        state.status = control(state, ID_STATUS, "STATIC", "Готово к запуску", 0, 0);
        control(state, ID_LOG_LABEL, "STATIC", "Журнал запуска:", 0, 0);
        state.log = control(state, ID_LOG, "EDIT", "", WS_BORDER | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY | WS_VSCROLL, WS_EX_CLIENTEDGE);
        unsafe { SendMessageW(state.log, EM_SETLIMITTEXT, 1_000_000, 0); }

        if let Some(game) = std::env::args_os().nth(1).map(PathBuf::from).filter(|p| p.is_file()) {
            set_text(state.game_edit, &game.to_string_lossy());
        } else if let Some(game) = discover_game(&state.root) {
            set_text(state.game_edit, &game.to_string_lossy());
            append_log(state, &format!("Найдена игра: {}", game.display()));
        } else {
            append_log(state, "Выберите EXE игры кнопкой «Обзор...». ");
        }
        append_log(state, &format!("Runtime: {}", state.root.display()));
        layout(state);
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
        move_control(state, ID_CONSOLE, margin + 82, 124, 180, 30);
        move_control(state, ID_LAUNCH, width - margin - 180, 170, 180, 38);
        move_control(state, ID_STATUS, margin, 177, width - margin * 2 - 200, 26);
        move_control(state, ID_LOG_LABEL, margin, 218, width - margin * 2, 20);
        move_control(state, ID_LOG, margin, 241, width - margin * 2, (height - 258).max(80));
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

    fn launch_game(state: &mut AppState) {
        if state.child.is_some() { return; }
        let input = get_text(state.game_edit);
        let path = PathBuf::from(input.trim());
        let path = if path.is_relative() { state.root.join(path) } else { path };
        if !path.is_file() { error_box(state.hwnd, "Укажите существующий EXE-файл игры."); return; }
        let game = path.canonicalize().unwrap_or(path);
        if is_inside_repository(&game) {
            error_box(state.hwnd, "Игра должна находиться вне исходного репозитория Victory.");
            return;
        }
        let Some(game_dir) = game.parent() else { error_box(state.hwnd, "Не удалось определить папку игры."); return; };
        let build = "diag";
        let console = if combo_index(state.console_combo) == 1 { "series-x" } else { "series-s" };
        let runtime = state.root.join("target").join(build).join("victory.exe");
        if !runtime.is_file() {
            error_box(state.hwnd, &format!("Runtime не найден:\n{}\n\nСначала выполните scripts\\build-local.ps1 или scripts\\build-zip.ps1.", runtime.display()));
            return;
        }
        let local = match local_data_dir() { Ok(p) => p, Err(e) => { error_box(state.hwnd, &e); return; } };
        let cache = local.join("cache");
        let data = local.join("data");
        let logs = local.join("logs");
        if [&cache, &data, &logs].iter().any(|p| is_inside_repository(p)) {
            error_box(state.hwnd, "Каталог пользовательских данных оказался внутри репозитория.");
            return;
        }
        for dir in [&cache, &data, &logs] {
            if let Err(e) = fs::create_dir_all(dir) { error_box(state.hwnd, &format!("Не удалось создать {}: {e}", dir.display())); return; }
        }
        let config = local.join("victory.toml");
        if let Err(e) = write_config(&config, game_dir, &cache, &data) { error_box(state.hwnd, &e); return; }
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let stdout_path = logs.join(format!("run_{stamp}.log"));
        let stderr_path = logs.join(format!("run_{stamp}.err.log"));
        let stdout = match File::create(&stdout_path) { Ok(f) => f, Err(e) => { error_box(state.hwnd, &format!("{}: {e}", stdout_path.display())); return; } };
        let stderr = match File::create(&stderr_path) { Ok(f) => f, Err(e) => { error_box(state.hwnd, &format!("{}: {e}", stderr_path.display())); return; } };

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
            .env("VICTORY_DISPLAY_MODE", "1920x1080")
            .env("VICTORY_WINDOW_MAX", "1600x900");

        match command.spawn() {
            Ok(child) => {
                let pid = child.id();
                state.child = Some(child);
                unsafe { EnableWindow(state.launch_button, 0); }
                set_text(state.status, &format!("Runtime запущен (PID {pid})"));
                append_log(state, &format!("Игра: {}", game.display()));
                append_log(state, &format!("Runtime: {} ({build}, {console})", runtime.display()));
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

    fn poll_child(state: &mut AppState) {
        let result = match state.child.as_mut() {
            Some(child) => match child.try_wait() { Ok(Some(s)) => Some(Ok(s.code().unwrap_or(-1))), Ok(None) => None, Err(e) => Some(Err(e.to_string())) },
            None => None,
        };
        if let Some(result) = result {
            state.child = None;
            unsafe { EnableWindow(state.launch_button, 1); }
            match result {
                Ok(code) => { set_text(state.status, &format!("Runtime завершился (код {code})")); append_log(state, &format!("Код завершения: {code}")); }
                Err(e) => { set_text(state.status, "Ошибка проверки процесса"); append_log(state, &format!("Ошибка: {e}")); }
            }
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
                match (w_param & 0xFFFF) as u16 { ID_BROWSE => browse_game(state), ID_LAUNCH => launch_game(state), _ => {} }
                0
            }
            WM_TIMER => { poll_child(state); 0 }
            WM_DESTROY => {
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
        let instance = unsafe { GetModuleHandleW(std::ptr::null()) };
        let class_name = wide("VIctoryLowEndLauncherWindow");
        let title = wide("VICTORY LOW-END");
        let cursor = unsafe { LoadCursorW(std::ptr::null_mut(), 32512usize as *const u16) };
        let class = WndClassW {
            style: 0, wnd_proc: Some(window_proc), cls_extra: 0, wnd_extra: 0,
            instance, icon: std::ptr::null_mut(), cursor, background: 16usize as Hbrush,
            menu_name: std::ptr::null(), class_name: class_name.as_ptr(),
        };
        if unsafe { RegisterClassW(&class) } == 0 { error_box(std::ptr::null_mut(), "Не удалось зарегистрировать окно лаунчера."); return; }
        let state = AppState {
            hwnd: std::ptr::null_mut(), instance, game_edit: std::ptr::null_mut(),
            console_combo: std::ptr::null_mut(), launch_button: std::ptr::null_mut(),
            status: std::ptr::null_mut(), log: std::ptr::null_mut(), root, child: None,
        };
        let raw = Box::into_raw(Box::new(state));
        let hwnd = unsafe { CreateWindowExW(0, class_name.as_ptr(), title.as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            100, 100, 760, 540, std::ptr::null_mut(), std::ptr::null_mut(), instance, raw as *mut c_void) };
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
