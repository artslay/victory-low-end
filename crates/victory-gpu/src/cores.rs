//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are upstream's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id, its efficiency
/// class (higher is faster), its core (which two of them may share), and its
/// logical processor index.
fn cpu_sets_full() -> Vec<(u32, u8, u8, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass, set.CoreIndex, set.LogicalProcessorIndex));
        }
        at += info.Size as usize;
    }
    sets
}

/// One logical processor from each physical core, preferring the fastest
/// efficiency class. The title's soft-affinity scheduler uses these as
/// distinct physical-core targets.
pub fn title_physical_cores() -> &'static [(u32, u8)] {
    static CORES: std::sync::OnceLock<Vec<(u32, u8)>> = std::sync::OnceLock::new();
    CORES.get_or_init(|| {
        let records = cpu_sets_full();
        let fastest = records.iter().map(|record| record.1).max().unwrap_or(0);
        // Keep the submitting thread's reserved physical core out of the
        // title's ideal-processor rotation when VICTORY_LANE_CORE is active.
        let reserved = one_core(&cpu_sets())
            .filter(|_| lane_core())
            .map_or_else(Vec::new, |(own, _)| own);
        let mut seen = Vec::new();
        let mut cores = Vec::new();
        for &(id, class, core, logical_processor) in &records {
            if class == fastest && !reserved.contains(&id) && !seen.contains(&core) {
                seen.push(core);
                cores.push((id, logical_processor));
            }
        }
        tracing::info!(cores = ?cores, reserved = ?reserved, "one logical processor per physical core for title threads");
        cores
    }).as_slice()
}

fn cpu_sets() -> Vec<(u32, u8, u8)> {
    cpu_sets_full().into_iter().map(|(id, eff, core, _)| (id, eff, core)).collect()
}

/// Logical processors of group 0 that the title pinned threads onto.
static TITLE_ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_LIVE_PLACE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether `victory-list` threads move to slow cores left by the title
/// (`VICTORY_PLACE_APART=1` or live `@place_apart=1`, default OFF).
fn place_apart() -> bool {
    crate::live_off!(crate::switch::LiveFlag::PlaceApart, "VICTORY_PLACE_APART")
}

/// Whether `victory-submit` moves to fast cores left by the title
/// (`VICTORY_PLACE_LANE=1` or live `@place_lane=1`, default OFF).
fn place_lane() -> bool {
    crate::live_off!(crate::switch::LiveFlag::PlaceLane, "VICTORY_PLACE_LANE")
}

fn left_of(sets: &[(u32, u8, u8, u8)], asked: u64, fast: Option<bool>) -> Vec<u32> {
    if asked == 0 {
        return Vec::new();
    }
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    sets.iter()
        .filter(|c| (c.3 >= 64 || asked >> c.3 & 1 == 0) && fast.is_none_or(|f| (c.1 == best) == f))
        .map(|c| c.0)
        .collect()
}

/// Records the title's `SetThreadGroupAffinity` mask and re-places registered
/// threads when `VICTORY_PLACE_APART` or `VICTORY_PLACE_LANE` is enabled.
pub fn title_affinity(mask: usize, group: u16) {
    use std::sync::atomic::Ordering::Relaxed;
    if group != 0 {
        return;
    }
    static SEEN: std::sync::Mutex<Vec<(u64, u32)>> = std::sync::Mutex::new(Vec::new());
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        match seen.iter_mut().find(|s| s.0 == mask as u64) {
            Some(s) => s.1 += 1,
            None => {
                seen.push((mask as u64, 1));
                tracing::info!(mask = format_args!("{mask:#x}"), "the title pins a thread to these processors, the first time");
            }
        }
    }
    let full = cpu_sets_full();
    let all = full.iter().filter(|c| c.3 < 64).fold(0u64, |acc, c| acc | 1 << c.3);
    if all == 0 || (mask as u64 & all) == all {
        return;
    }
    let was = TITLE_ASKED.fetch_or(mask as u64, Relaxed);
    if (was | mask as u64) != was && (place_apart() || place_lane()) {
        place_again();
    }
}

/// Called after `skip.txt` is re-read; re-applies thread placement if
/// `@place_apart` or `@place_lane` changed.
pub(crate) fn live_updated() {
    use std::sync::atomic::Ordering::Relaxed;
    let bits = u8::from(place_apart()) | (u8::from(place_lane()) << 1);
    if LAST_LIVE_PLACE.swap(bits, Relaxed) != bits {
        place_again();
    }
}

/// The bytes of the last-level cache each processor set of group 0 shares,
/// by set id (none known: empty).
fn l3_of_sets() -> Vec<(u32, u32)> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, GetSystemCpuSetInformation, RelationCache, SYSTEM_CPU_SET_INFORMATION,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // The largest cache of each logical processor of group 0, by its index.
    let mut by_processor = [0u32; 64];
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes) };
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()) };
        if info.Size == 0 {
            break;
        }
        if info.Relationship == RelationCache {
            // SAFETY: a cache record (asked for), with at least its first group mask.
            let cache = unsafe { &info.Anonymous.Cache };
            let mask = unsafe { cache.Anonymous.GroupMask };
            if mask.Group == 0 {
                for (p, size) in by_processor.iter_mut().enumerate() {
                    if mask.Mask >> p & 1 != 0 {
                        *size = (*size).max(cache.CacheSize);
                    }
                }
            }
        }
        at += info.Size as usize;
    }
    // Processor indices to set ids.
    let mut bytes = 0u32;
    // SAFETY: as for `cpu_sets`.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sizes = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 && let Some(&size) = by_processor.get(set.LogicalProcessorIndex as usize) {
            sizes.push((set.Id, size));
        }
        at += info.Size as usize;
    }
    sizes
}

/// Whether the cores of the largest last-level cache count as the fast
/// ones where all cores are of one class (`VICTORY_CACHE_CORES=0`: not).
/// On a processor with two core complexes of which one has the stacked cache
/// (Ryzen 7900X3D, 7950X3D, 9900X3D, 9950X3D) every core reports the same
/// efficiency class, so nothing was asked for: our threads ran on either
/// complex. Their work (compares, hashes, copies of tens of megabytes a
/// frame) is the kind the larger cache serves. Nothing changes on a processor
/// whose caches are all alike, or with two kinds of cores.
fn cache_cores() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_CACHE_CORES") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CACHE_CORES").is_none_or(|v| v != "0"))
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_by_class(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets on the largest last-level cache (`l3`: bytes by set id), if
/// another one is smaller and the largest serves at least eight sets.
fn fast_by_cache(sets: &[(u32, u8, u8)], l3: &[(u32, u32)]) -> Vec<u32> {
    let size = |id: u32| l3.iter().find(|s| s.0 == id).map_or(0, |s| s.1);
    let sizes: Vec<u32> = sets.iter().map(|s| size(s.0)).collect();
    let (Some(&most), Some(&least)) = (sizes.iter().max(), sizes.iter().min()) else {
        return Vec::new();
    };
    if least == 0 || least == most {
        return Vec::new();
    }
    let fast: Vec<u32> = sets.iter().filter(|s| size(s.0) == most).map(|s| s.0).collect();
    if fast.len() < 8 { Vec::new() } else { fast }
}

/// The fast sets: those of the fastest class if there are slower ones, else
/// those of the largest cache ([`cache_cores`]). `now`: as things are at this
/// moment (else whether there could be any, for threads to ask at all).
fn fast_sets(sets: &[(u32, u8, u8)], now: bool) -> Vec<u32> {
    let by_class = fast_by_class(sets);
    if !by_class.is_empty() || (now && !cache_cores()) {
        return by_class;
    }
    static L3: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    fast_by_cache(sets, L3.get_or_init(l3_of_sets))
}

fn fast_of(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    fast_sets(sets, true)
}

/// The sets of one fast core of the last, and all the others, for
/// [`lane_core`]; `None` with fewer than six fast cores.
fn one_core(sets: &[(u32, u8, u8)]) -> Option<(Vec<u32>, Vec<u32>)> {
    let best = sets.iter().map(|c| c.1).max()?;
    let mut cores: Vec<u8> = sets.iter().filter(|c| c.1 == best).map(|c| c.2).collect();
    cores.sort_unstable();
    cores.dedup();
    let core = *cores.last().filter(|_| cores.len() >= 6)?;
    let of = |own: bool| sets.iter().filter(|c| (c.2 == core) == own).map(|c| c.0).collect();
    Some((of(true), of(false)))
}

/// Whether the submitting thread has a fast core to itself, as far as this
/// process goes (`VICTORY_LANE_CORE=1`): nothing else of it runs on the
/// core's two threads. It was the one a frame waited for (94 % of it in a
/// street), and shared its core's units with whatever ran beside it.
fn lane_core() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LANE_CORE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LANE_CORE").is_some_and(|v| v == "1"))
}

/// Threads that asked: a handle of each, and whether it is the submitting one.
static ASKED: std::sync::Mutex<Vec<(usize, bool)>> = std::sync::Mutex::new(Vec::new());

/// What the threads of the process, and those that asked, are told now
/// ([`lane_core`], which may have changed).
pub(crate) fn settle() {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessDefaultCpuSets, SetThreadSelectedCpuSets};
    if stage() == 0 {
        return;
    }
    let sets = cpu_sets();
    let fast = fast_of(&sets);
    let one = one_core(&sets).filter(|_| lane_core());
    let others: &[u32] = one.as_ref().map_or(&[], |o| &o.1);
    let null = std::ptr::null::<u32>();
    // SAFETY: our own process and the system's own set ids (none: all).
    unsafe {
        let at = if others.is_empty() { null } else { others.as_ptr() };
        SetProcessDefaultCpuSets(GetCurrentProcess(), at, others.len() as u32);
    }
    let helpers: Vec<u32> = match &one {
        Some((own, _)) => fast.iter().copied().filter(|id| !own.contains(id)).collect(),
        None => fast.clone(),
    };
    for &(thread, lane) in ASKED.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let sets = match &one {
            Some((own, _)) if lane => own,
            _ => &helpers,
        };
        // SAFETY: a handle kept open, and the system's own set ids.
        unsafe { SetThreadSelectedCpuSets(thread as _, sets.as_ptr(), sets.len() as u32) };
    }
    tracing::info!(on = one.is_some(), core = ?one.as_ref().map(|o| &o.0), "the submitting thread has a core of its own (VICTORY_LANE_CORE)");
    tracing::info!(
        fast = fast.len(),
        of = sets.len(),
        by_cache = fast_by_class(&sets).is_empty() && !fast.is_empty(),
        threads = ASKED.lock().unwrap_or_else(|e| e.into_inner()).len(),
        "our threads' processors (VICTORY_CACHE_CORES)"
    );
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// Registered threads for `VICTORY_PLACE_APART` / `VICTORY_PLACE_LANE`:
/// `(handle, stage, name)`.
static PLACED: std::sync::Mutex<Vec<(usize, u32, String)>> = std::sync::Mutex::new(Vec::new());

fn place_again() {
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Threading::SetThreadSelectedCpuSets;
    let full = cpu_sets_full();
    let asked = TITLE_ASKED.load(Relaxed);
    let apart = place_apart();
    let lane = place_lane();
    if !apart && !lane {
        settle();
        return;
    }
    let slow_left = if apart && asked != 0 { left_of(&full, asked, Some(false)) } else { Vec::new() };
    let fast_left = if lane && asked != 0 { left_of(&full, asked, Some(true)) } else { Vec::new() };
    let placed = PLACED.lock().unwrap_or_else(|e| e.into_inner());
    for (handle, _from, what) in placed.iter() {
        let target: Option<&[u32]> = match what.as_str() {
            "victory-list" if apart && !slow_left.is_empty() => Some(&slow_left),
            "victory-submit" if lane && !fast_left.is_empty() => Some(&fast_left),
            _ => None,
        };
        if let Some(ids) = target {
            // SAFETY: open thread handle and system-provided CPU set IDs.
            unsafe { SetThreadSelectedCpuSets(*handle as _, ids.as_ptr(), ids.len() as u32) };
        }
    }
    tracing::info!(
        threads = placed.len(),
        apart,
        lane,
        slow_left = slow_left.len(),
        fast_left = fast_left.len(),
        title = format_args!("{asked:#x}"),
        "our threads are placed again (VICTORY_PLACE_*)"
    );
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThreadId, OpenThread, THREAD_SET_LIMITED_INFORMATION,
    };
    // Always register `victory-list` and `victory-submit` so live `@place_apart` /
    // `@place_lane` can place them even on homogeneous CPUs or stage < 3.
    let register_for_place = what == "victory-list" || what == "victory-submit";
    let mut handle = std::ptr::null_mut();
    if register_for_place {
        // SAFETY: our own thread; handle kept open for process lifetime.
        handle = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
        if !handle.is_null() {
            PLACED.lock().unwrap_or_else(|e| e.into_inner()).push((handle as usize, from, what.to_string()));
            if place_apart() || place_lane() {
                place_again();
            }
        }
    }
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        // (whether there can be fast sets at all: `VICTORY_CACHE_CORES` may
        // change while the title runs, and `settle` follows it)
        (fast_sets(&sets, false), sets.len())
    });
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    let thread = if !handle.is_null() {
        handle
    } else {
        // SAFETY: our own thread; the handle stays open.
        unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) }
    };
    if thread.is_null() {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
        return;
    }
    ASKED.lock().unwrap_or_else(|e| e.into_inner()).push((thread as usize, what == "victory-submit"));
    settle();
    if place_apart() || place_lane() {
        place_again();
    }
    tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
}

/// Whether submit-lane helper threads (`victory-wide`, `land` pools,
/// `victory-heap-sync`, `victory-aside`) run at `THREAD_PRIORITY_ABOVE_NORMAL`
/// (`VICTORY_HELPER_PRIORITY=1` or live `@helper_priority=1`; default OFF).
fn helpers_raised() -> bool {
    crate::live_off!(crate::switch::LiveFlag::HelperPriority, "VICTORY_HELPER_PRIORITY")
}

/// Tracks and updates a helper thread's Windows priority when
/// [`helpers_raised`] flips at runtime (via `@helper_priority=0|1`).
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = helpers_raised();
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: current thread handle.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

/// CPU-count-derived worker thread profile (`VICTORY_CPU_PROFILE=1`; env-only,
/// default OFF). Any explicit `VICTORY_*_THREADS` / `VICTORY_DSTORAGE_WORKERS`
/// env var still overrides its respective field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuProfile {
    pub cpus: usize,
    pub thin: usize,
    pub land: usize,
    pub map: usize,
    pub wide: usize,
    pub under: usize,
    pub view_records: usize,
    pub view_make: usize,
    pub dstorage: usize,
}

impl CpuProfile {
    pub const fn for_cpus(cpus: usize) -> Self {
        match cpus {
            0..=4 => Self {
                cpus,
                thin: 2,
                land: 1,
                map: 2,
                wide: 1,
                under: 2,
                view_records: 2,
                view_make: 2,
                dstorage: 2,
            },
            5..=6 => Self {
                cpus,
                thin: 4,
                land: 2,
                map: 4,
                wide: 2,
                under: 3,
                view_records: 3,
                view_make: 2,
                dstorage: 3,
            },
            7..=8 => Self {
                cpus,
                thin: 4,
                land: 2,
                map: 4,
                wide: 2,
                under: 4,
                view_records: 4,
                view_make: 3,
                dstorage: 4,
            },
            9..=12 => Self {
                cpus,
                thin: 6,
                land: 3,
                map: 6,
                wide: 3,
                under: 4,
                view_records: 4,
                view_make: 3,
                dstorage: 6,
            },
            13..=16 => Self {
                cpus,
                thin: 8,
                land: 3,
                map: 8,
                wide: 4,
                under: 6,
                view_records: 6,
                view_make: 4,
                dstorage: 8,
            },
            _ => Self {
                cpus,
                thin: 8,
                land: 4,
                map: 8,
                wide: 6,
                under: 6,
                view_records: 6,
                view_make: 4,
                dstorage: 8,
            },
        }
    }
}

/// Returns the active [`CpuProfile`] when `VICTORY_CPU_PROFILE=1` is set, or
/// `None` (stock defaults unchanged) when unset/0.
pub fn cpu_profile() -> Option<CpuProfile> {
    static PROFILE: std::sync::OnceLock<Option<CpuProfile>> = std::sync::OnceLock::new();
    *PROFILE.get_or_init(|| {
        if !std::env::var_os("VICTORY_CPU_PROFILE").is_some_and(|v| v == "1") {
            return None;
        }
        let cpus = std::thread::available_parallelism().map_or(6, |n| n.get());
        let p = CpuProfile::for_cpus(cpus);
        tracing::info!(
            cpus = p.cpus,
            thin = p.thin,
            land = p.land,
            map = p.map,
            wide = p.wide,
            under = p.under,
            view_records = p.view_records,
            view_make = p.view_make,
            dstorage = p.dstorage,
            "CPU-count thread profile active (VICTORY_CPU_PROFILE=1)"
        );
        Some(p)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_by_class(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]), [256, 257]);
        assert!(fast_by_class(&[(256, 0, 0), (257, 0, 1)]).is_empty());
        assert!(one_core(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]).is_none());
        let eight: Vec<(u32, u8, u8)> = (0..16).map(|n| (n, 1, n as u8 / 2 * 2)).chain((16..24).map(|n| (n, 0, n as u8))).collect();
        let (own, others) = one_core(&eight).unwrap();
        assert_eq!((own, others.len()), (vec![14, 15], 22));
        assert!(fast_by_class(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    const MB: u32 = 1 << 20;

    /// `n` sets of one class, two to a core, from id 256.
    fn alike(n: u32) -> Vec<(u32, u8, u8)> {
        (0..n).map(|i| (256 + i, 0, (i / 2) as u8)).collect()
    }

    #[test]
    fn the_largest_cache_is_fast_only_where_the_caches_differ() {
        // Two complexes, one with the stacked cache (9950X3D: 16 sets each).
        let sets = alike(32);
        let l3: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, if i < 16 { 96 * MB } else { 32 * MB })).collect();
        assert_eq!(fast_by_cache(&sets, &l3), (256..272).collect::<Vec<_>>());
        // The stacked cache on the second complex: that one.
        let flipped: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, if i < 16 { 32 * MB } else { 96 * MB })).collect();
        assert_eq!(fast_by_cache(&sets, &flipped), (272..288).collect::<Vec<_>>());
        // Two complexes alike (9950X): nothing.
        let even: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, 32 * MB)).collect();
        assert!(fast_by_cache(&sets, &even).is_empty());
        // One complex (7800X3D, 9800X3D): nothing.
        let one: Vec<(u32, u32)> = (0..16).map(|i| (256 + i, 96 * MB)).collect();
        assert!(fast_by_cache(&alike(16), &one).is_empty());
        // Caches not known: nothing.
        assert!(fast_by_cache(&sets, &[]).is_empty());
        assert!(fast_by_cache(&sets, &l3[..16]).is_empty());
        // A larger cache of under eight sets: nothing.
        let few: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, if i < 4 { 64 * MB } else { 32 * MB })).collect();
        assert!(fast_by_cache(&sets, &few).is_empty());
    }

    #[test]
    fn two_kinds_of_cores_still_go_by_their_class() {
        // Eight fast cores (two sets each) and eight slow ones, the caches
        // told to differ too: the class decides, whatever the caches say.
        let sets: Vec<(u32, u8, u8)> =
            (0..16).map(|n| (n, 1, n as u8 / 2 * 2)).chain((16..24).map(|n| (n, 0, n as u8))).collect();
        assert_eq!(fast_sets(&sets, true), (0..16).collect::<Vec<_>>());
        assert_eq!(fast_sets(&sets, false), (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn cpu_profile_scales_cleanly_across_core_counts() {
        let p4 = CpuProfile::for_cpus(4);
        assert_eq!((p4.thin, p4.land, p4.map, p4.wide, p4.under, p4.view_records, p4.view_make, p4.dstorage), (2, 1, 2, 1, 2, 2, 2, 2));
        let p6 = CpuProfile::for_cpus(6);
        assert_eq!((p6.thin, p6.land, p6.map, p6.wide, p6.under, p6.view_records, p6.view_make, p6.dstorage), (4, 2, 4, 2, 3, 3, 2, 3));
        let p8 = CpuProfile::for_cpus(8);
        assert_eq!((p8.thin, p8.land, p8.map, p8.wide, p8.under, p8.view_records, p8.view_make, p8.dstorage), (4, 2, 4, 2, 4, 4, 3, 4));
        let p12 = CpuProfile::for_cpus(12);
        assert_eq!((p12.thin, p12.land, p12.map, p12.wide, p12.under, p12.view_records, p12.view_make, p12.dstorage), (6, 3, 6, 3, 4, 4, 3, 6));
        let p16 = CpuProfile::for_cpus(16);
        assert_eq!((p16.thin, p16.land, p16.map, p16.wide, p16.under, p16.view_records, p16.view_make, p16.dstorage), (8, 3, 8, 4, 6, 6, 4, 8));
        let p24 = CpuProfile::for_cpus(24);
        assert_eq!((p24.thin, p24.land, p24.map, p24.wide, p24.under, p24.view_records, p24.view_make, p24.dstorage), (8, 4, 8, 6, 6, 6, 4, 8));
    }
}
