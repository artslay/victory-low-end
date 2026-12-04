//! Per-thread OS CPU accounting (`VICTORY_THREAD_CPU=1`, env var, default OFF).
//!
//! Snapshots every thread of the current process once per second on the
//! frame-rate cadence using `CreateToolhelp32Snapshot` + `GetThreadTimes` +
//! `GetThreadDescription` + `NtQueryInformationThread(Win32StartAddress)` and
//! reports exact CPU time (`user + kernel`, ms/frame and `% of N cores`)
//! grouped by thread role, plus the top 6 hottest individual threads.
//!
//! Zero overhead when `VICTORY_THREAD_CPU` is unset or `0`.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetThreadDescription, GetThreadTimes, OpenThread,
    THREAD_QUERY_INFORMATION, THREAD_QUERY_LIMITED_INFORMATION,
};

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQueryInformationThread(
        thread: *mut std::ffi::c_void,
        class: i32,
        out: *mut std::ffi::c_void,
        len: u32,
        returned: *mut u32,
    ) -> i32;
}

/// Whether `VICTORY_THREAD_CPU=1` is enabled (env var, default OFF).
#[inline(always)]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_THREAD_CPU"))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
enum Group {
    Title = 0,
    List = 1,
    Submit = 2,
    Helpers = 3,
    HeapSync = 4,
    Pipe = 5,
    Driver = 6,
    Other = 7,
}

const GROUP_COUNT: usize = 8;

fn filetime_to_u64(ft: FILETIME) -> u64 {
    (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime)
}

fn module_basename_for(addr: usize, cache: &mut HashMap<usize, String>) -> String {
    if addr == 0 {
        return String::new();
    }
    if let Some(cached) = cache.get(&addr) {
        return cached.clone();
    }
    let mut hmod: windows_sys::Win32::Foundation::HMODULE = std::ptr::null_mut();
    // SAFETY: read-only address-to-module lookup with UNCHANGED_REFCOUNT.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr as *const u16,
            &mut hmod,
        ) != 0
    };
    let name = if ok && !hmod.is_null() {
        let mut buf = [0u16; 260];
        // SAFETY: valid HMODULE and stack buffer.
        let n = unsafe { GetModuleFileNameW(hmod, buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if n > 0 && n <= buf.len() {
            let full = String::from_utf16_lossy(&buf[..n]);
            full.rsplit(['\\', '/']).next().unwrap_or(&full).to_ascii_lowercase()
        } else {
            String::new()
        }
    } else {
        // Private virtual memory (e.g. loader-mapped Xbox title image).
        "<title-mem>".to_owned()
    };
    if cache.len() < 4096 {
        cache.insert(addr, name.clone());
    }
    name
}

fn is_driver_or_system_dll(module_lc: &str) -> bool {
    module_lc.starts_with("amdxc")
        || module_lc.starts_with("amdxx")
        || module_lc.starts_with("amdxn")
        || module_lc.starts_with("amdvlk")
        || module_lc.starts_with("amdihk")
        || module_lc.starts_with("atidxx")
        || module_lc.starts_with("aticfx")
        || module_lc.starts_with("atiumd")
        || module_lc.starts_with("atiu9p")
        || module_lc.starts_with("atig6")
        || module_lc.starts_with("d3d12")
        || module_lc.starts_with("d3d11")
        || module_lc.starts_with("dxgi")
        || module_lc.starts_with("dxcore")
        || module_lc.starts_with("dcomp")
        || module_lc.starts_with("dwmapi")
        || module_lc.starts_with("nvwgf")
        || module_lc.starts_with("nvd3d")
        || module_lc.starts_with("nvldd")
        || module_lc.starts_with("ntdll")
        || module_lc.starts_with("kernel32")
        || module_lc.starts_with("kernelbase")
        || module_lc.starts_with("ucrtbase")
        || module_lc.starts_with("msvcrt")
        || module_lc.starts_with("msvcp")
        || module_lc.starts_with("combase")
        || module_lc.starts_with("ole32")
        || module_lc.starts_with("rpcrt4")
        || module_lc.starts_with("sechost")
        || module_lc.starts_with("win32u")
        || module_lc.starts_with("user32")
        || module_lc.starts_with("gdi32")
        || module_lc.starts_with("mmdevapi")
        || module_lc.starts_with("audioses")
        || module_lc.starts_with("winmm")
        || module_lc.starts_with("avrt")
        || module_lc.starts_with("xaudio")
}

/// Normalizes a helper thread name into a compact role bucket for the
/// `helpers=[...]` breakdown (e.g. `victory-views-2` -> `"views"`).
fn helper_role(name: &str) -> &str {
    let n = name.trim();
    if n.starts_with("victory-views-") {
        "views"
    } else if n.starts_with("victory-records-") {
        "records"
    } else if n.starts_with("victory-wide-") {
        "wide"
    } else if n.starts_with("victory-land-") || n.starts_with("land-") {
        "land"
    } else if n.starts_with("victory-under-") || n.starts_with("under-") {
        "under"
    } else if n.starts_with("dstorage ") {
        "dstorage"
    } else if n.starts_with("mapping ") || n.starts_with("map-") {
        "map"
    } else if n.starts_with("uploads ahead ") {
        "uploads"
    } else if n == "victory-aside" || n.starts_with("victory-aside-") {
        "aside"
    } else if n == "victory-meter" {
        "meter"
    } else if n == "victory-ask-early" {
        "ask-early"
    } else if n == "victory XMA decoder" || n.starts_with("victory XMA") {
        "xma"
    } else if let Some(rest) = n.strip_prefix("victory-") {
        rest
    } else if let Some(rest) = n.strip_prefix("victory ") {
        rest
    } else if !n.is_empty() {
        n
    } else {
        "helper"
    }
}

fn classify_thread(name: &str, module_lc: &str) -> Group {
    let n = name.trim();
    if n.starts_with("victory-list-") {
        return Group::List;
    }
    if n == "victory-heap-sync" {
        return Group::HeapSync;
    }
    if matches!(
        n,
        "victory-submit"
            | "victory-send"
            | "victory-relay"
            | "victory-late-wait"
            | "victory-page-maps"
            | "victory-card-clock"
    ) {
        return Group::Submit;
    }
    if n.starts_with("victory-pipeline")
        || matches!(n, "victory-known" | "victory-library-trim" | "victory-skips")
    {
        return Group::Pipe;
    }
    if n.starts_with("victory-wide-")
        || n.starts_with("victory-views-")
        || n.starts_with("victory-records-")
        || n.starts_with("victory-land-")
        || n.starts_with("victory-under-")
        || n.starts_with("dstorage ")
        || n.starts_with("land-")
        || n.starts_with("map-")
        || n.starts_with("under-")
        || n.starts_with("view-")
        || n.starts_with("mapping ")
        || n.starts_with("uploads ahead ")
        || matches!(
            n,
            "victory-ask-early"
                | "victory-picked"
                | "victory-aside"
                | "victory-meter"
                | "slot check"
                | "pop watch"
                | "card accounting"
                | "victory-memory-map"
                | "victory-image-watch"
                | "victory-sample"
                | "victory-timeline"
        )
    {
        return Group::Helpers;
    }
    if n.starts_with("victory-") || n.starts_with("victory ") {
        return Group::Helpers;
    }
    // Threads started in driver or Windows system DLLs (unless explicitly named by title).
    if is_driver_or_system_dll(module_lc) && n.is_empty() {
        return Group::Driver;
    }
    // Non-empty non-Victory name (RAGE/title threads), or loader-mapped title memory,
    // or HLE-spawned title threads started via victory.exe's thread trampoline.
    if module_lc == "<title-mem>" || !n.is_empty() {
        return if is_driver_or_system_dll(module_lc) {
            Group::Driver
        } else {
            Group::Title
        };
    }
    if module_lc.starts_with("victory") {
        // HLE CreateThread trampoline lives inside victory.exe when unnamed.
        return Group::Title;
    }
    Group::Other
}

struct PrevState {
    at: Instant,
    ticks: u32,
    /// `tid -> (user_100ns, kernel_100ns)`
    times: HashMap<u32, (u64, u64)>,
    modules: HashMap<usize, String>,
}

static STATE: Mutex<Option<PrevState>> = Mutex::new(None);

/// Emits one per-thread CPU breakdown line at the frame-rate cadence (1 line/sec).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    /// `ThreadQuerySetWin32StartAddress`.
    const START_ADDR_CLASS: i32 = 9;

    let now = Instant::now();
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let first = guard.is_none();
    let state = guard.get_or_insert_with(|| PrevState {
        at: now,
        ticks: 0,
        times: HashMap::new(),
        modules: HashMap::new(),
    });
    state.ticks = state.ticks.saturating_add(1);
    let log_inventory = state.ticks == 60;

    let wall_ms = now.duration_since(state.at).as_secs_f64() * 1000.0;
    state.at = now;

    let mut cur_times: HashMap<u32, (u64, u64)> = HashMap::with_capacity(state.times.len().max(64));
    let mut group_100ns = [0u64; GROUP_COUNT];
    let mut total_user_100ns = 0u64;
    let mut total_kern_100ns = 0u64;
    let mut active_threads = 0u32;
    let mut top: Vec<(u64, String, Group)> = Vec::new();
    let mut helper_roles: HashMap<String, u64> = HashMap::new();
    let mut drv_modules: HashMap<String, u64> = HashMap::new();
    let mut inv_modules: HashMap<(u8, String), u32> = HashMap::new();

    // SAFETY: standard Win32 toolhelp snapshot + per-thread query on current process.
    unsafe {
        let own = GetCurrentProcessId();
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return;
        }
        let mut entry = THREADENTRY32 {
            dwSize: size_of::<THREADENTRY32>() as u32,
            ..Default::default()
        };
        let mut more = Thread32First(snap, &mut entry) != 0;
        while more {
            if entry.th32OwnerProcessID == own {
                let tid = entry.th32ThreadID;
                // `NtQueryInformationThread(ThreadQuerySetWin32StartAddress)` requires
                // `THREAD_QUERY_INFORMATION`; fall back to limited info only if denied.
                let mut h = OpenThread(THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, tid);
                if h.is_null() {
                    h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid);
                }
                if !h.is_null() {
                    let mut c = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                    let mut e = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                    let mut k = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                    let mut u = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
                    if GetThreadTimes(h, &mut c, &mut e, &mut k, &mut u) != 0 {
                        let user = filetime_to_u64(u);
                        let kern = filetime_to_u64(k);
                        cur_times.insert(tid, (user, kern));
                        if !first {
                            let (pu, pk) = state.times.get(&tid).copied().unwrap_or((0, 0));
                            let du = user.saturating_sub(pu);
                            let dk = kern.saturating_sub(pk);
                            let dt = du + dk;
                            if dt > 0 || log_inventory {
                                let mut name_ptr = std::ptr::null_mut();
                                let mut name = String::new();
                                if GetThreadDescription(h, &mut name_ptr) >= 0 && !name_ptr.is_null() {
                                    let len = (0..).take_while(|&i| *name_ptr.add(i) != 0).count();
                                    name = String::from_utf16_lossy(std::slice::from_raw_parts(name_ptr, len));
                                    LocalFree(name_ptr.cast());
                                }
                                let mut start = 0usize;
                                let status = NtQueryInformationThread(
                                    h,
                                    START_ADDR_CLASS,
                                    (&raw mut start).cast(),
                                    size_of::<usize>() as u32,
                                    std::ptr::null_mut(),
                                );
                                let module = if status >= 0 && start != 0 {
                                    module_basename_for(start, &mut state.modules)
                                } else {
                                    String::new()
                                };
                                let grp = classify_thread(&name, &module);
                                if log_inventory {
                                    let m = if module.is_empty() { "<none>".to_owned() } else { module.clone() };
                                    *inv_modules.entry((grp as u8, m)).or_insert(0) += 1;
                                }
                                if dt > 0 {
                                    active_threads += 1;
                                    total_user_100ns += du;
                                    total_kern_100ns += dk;
                                    group_100ns[grp as usize] += dt;
                                    if grp == Group::Helpers {
                                        *helper_roles.entry(helper_role(&name).to_owned()).or_insert(0) += dt;
                                    } else if grp == Group::Driver && !module.is_empty() {
                                        *drv_modules.entry(module.clone()).or_insert(0) += dt;
                                    }
                                    let label = if !name.is_empty() {
                                        name
                                    } else if !module.is_empty() {
                                        format!("tid{tid}@{module}")
                                    } else {
                                        format!("tid{tid}")
                                    };
                                    top.push((dt, label, grp));
                                }
                            }
                        }
                    }
                    CloseHandle(h);
                }
            }
            more = Thread32Next(snap, &mut entry) != 0;
        }
        CloseHandle(snap);
    }

    state.times = cur_times;
    if first || wall_ms <= 1.0 {
        return;
    }

    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get) as f64;
    let cpu_capacity_ms = wall_ms * cores;
    let to_ms_per_frame = |t100ns: u64| (t100ns as f64) / (10_000.0 * frames);
    let to_pct = |t100ns: u64| ((t100ns as f64) / 10_000.0) * 100.0 / cpu_capacity_ms;

    let total_100ns = total_user_100ns + total_kern_100ns;
    top.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let top_str: String = top
        .iter()
        .take(6)
        .map(|(dt, label, _)| format!("{label}={:.1}", to_ms_per_frame(*dt)))
        .collect::<Vec<_>>()
        .join(", ");

    let mut helper_vec: Vec<(u64, String)> = helper_roles.into_iter().map(|(k, v)| (v, k)).collect();
    helper_vec.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let helpers_str: String = helper_vec
        .iter()
        .take(6)
        .map(|(dt, role)| format!("{role}={:.1}", to_ms_per_frame(*dt)))
        .collect::<Vec<_>>()
        .join(", ");

    let mut drv_vec: Vec<(u64, String)> = drv_modules.into_iter().map(|(k, v)| (v, k)).collect();
    drv_vec.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let drv_str: String = drv_vec
        .iter()
        .take(3)
        .map(|(dt, m)| format!("{m}={:.1}", to_ms_per_frame(*dt)))
        .collect::<Vec<_>>()
        .join(", ");

    let g = |grp: Group| {
        let v = group_100ns[grp as usize];
        (to_ms_per_frame(v), to_pct(v))
    };
    let (ti_m, ti_p) = g(Group::Title);
    let (li_m, li_p) = g(Group::List);
    let (su_m, su_p) = g(Group::Submit);
    let (he_m, he_p) = g(Group::Helpers);
    let (hs_m, hs_p) = g(Group::HeapSync);
    let (pi_m, pi_p) = g(Group::Pipe);
    let (dr_m, dr_p) = g(Group::Driver);
    let (ot_m, ot_p) = g(Group::Other);

    tracing::info!(
        "thread cpu (VICTORY_THREAD_CPU=1, {}c, active={active_threads}): \
         total {:.1} ms/f ({:.1}% of {}c, user {:.1}, kern {:.1}) | \
         title {ti_m:.1} ({ti_p:.1}%) | list {li_m:.1} ({li_p:.1}%) | \
         submit {su_m:.1} ({su_p:.1}%) | helpers {he_m:.1} ({he_p:.1}%) | \
         heapSync {hs_m:.1} ({hs_p:.1}%) | pipe {pi_m:.1} ({pi_p:.1}%) | \
         drv {dr_m:.1} ({dr_p:.1}%) | other {ot_m:.1} ({ot_p:.1}%) | \
         top=[{top_str}] | helpers=[{helpers_str}] | drv=[{drv_str}]",
        cores as usize,
        to_ms_per_frame(total_100ns),
        to_pct(total_100ns),
        cores as usize,
        to_ms_per_frame(total_user_100ns),
        to_ms_per_frame(total_kern_100ns),
    );
    if log_inventory && !inv_modules.is_empty() {
        const NAMES: [&str; GROUP_COUNT] = ["title", "list", "submit", "helpers", "heapSync", "pipe", "drv", "other"];
        let mut items: Vec<(u32, &str, String)> = inv_modules
            .into_iter()
            .map(|((g, m), c)| (c, NAMES.get(g as usize).copied().unwrap_or("?"), m))
            .collect();
        items.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let summary: String = items
            .iter()
            .map(|(c, g, m)| format!("{g}:{m}x{c}"))
            .collect::<Vec<_>>()
            .join(", ");
        tracing::info!("thread cpu inventory (all {} process threads): [{summary}]", state.times.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_classification_buckets_all_roles() {
        assert_eq!(classify_thread("victory-list-0", "victory.exe"), Group::List);
        assert_eq!(classify_thread("victory-submit", "victory.exe"), Group::Submit);
        assert_eq!(classify_thread("victory-send", "victory.exe"), Group::Submit);
        assert_eq!(classify_thread("victory-relay", "victory.exe"), Group::Submit);
        assert_eq!(classify_thread("victory-heap-sync", "victory.exe"), Group::HeapSync);
        assert_eq!(classify_thread("victory-wide-2", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("victory-views-1", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("victory-records-2", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("victory-land-1", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("victory-under-1", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("victory-aside", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("victory-meter", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("victory XMA decoder", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("dstorage 1", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("land-1", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("mapping 0", "victory.exe"), Group::Helpers);
        assert_eq!(classify_thread("victory-pipeline-watch", "victory.exe"), Group::Pipe);
        assert_eq!(classify_thread("", "amdxc64.dll"), Group::Driver);
        assert_eq!(classify_thread("", "d3d12core.dll"), Group::Driver);
        assert_eq!(classify_thread("", "ntdll.dll"), Group::Driver);
        assert_eq!(classify_thread("RenderThread", "<title-mem>"), Group::Title);
        assert_eq!(classify_thread("", "<title-mem>"), Group::Title);
        assert_eq!(classify_thread("", "victory.exe"), Group::Title);
        assert_eq!(classify_thread("SysDependency", "victory.exe"), Group::Title);
        assert_eq!(helper_role("victory-views-2"), "views");
        assert_eq!(helper_role("victory-records-0"), "records");
        assert_eq!(helper_role("victory-aside"), "aside");
        assert_eq!(helper_role("victory XMA decoder"), "xma");
        assert_eq!(helper_role("dstorage 3"), "dstorage");
    }

    #[test]
    fn start_address_query_succeeds_with_query_information() {
        use windows_sys::Win32::System::Threading::GetCurrentThreadId;
        const START_ADDR_CLASS: i32 = 9;
        // SAFETY: querying our own thread's start address via THREAD_QUERY_INFORMATION.
        unsafe {
            let tid = GetCurrentThreadId();
            let h = OpenThread(THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, tid);
            assert!(!h.is_null(), "OpenThread(THREAD_QUERY_INFORMATION) failed");
            let mut start = 0usize;
            let status = NtQueryInformationThread(
                h,
                START_ADDR_CLASS,
                (&raw mut start).cast(),
                size_of::<usize>() as u32,
                std::ptr::null_mut(),
            );
            CloseHandle(h);
            assert!(status >= 0, "NtQueryInformationThread failed with status {status:#x}");
            assert_ne!(start, 0, "Win32StartAddress was 0");
            let mut cache = HashMap::new();
            let module = module_basename_for(start, &mut cache);
            assert!(!module.is_empty(), "module basename should resolve for current thread");
        }
    }
}
