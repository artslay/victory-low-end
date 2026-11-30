//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
    cpu_set_records().into_iter().map(|(id, class, _, _)| (id, class)).collect()
}

/// [`cpu_sets`] with each set's core (two SMT siblings share one) and logical processor.
fn cpu_set_records() -> Vec<(u32, u8, u8, u8)> {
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

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// `(set id, logical processor)` of the first set of each core of the fastest
/// class: where the title's threads are steered (`VICTORY_TITLE_AFFINITY`),
/// one per core instead of two on SMT siblings. RAZDA4A-XEN 4aa59e69.
pub fn title_physical_cores() -> &'static [(u32, u8)] {
    static CORES: std::sync::OnceLock<Vec<(u32, u8)>> = std::sync::OnceLock::new();
    CORES.get_or_init(|| {
        // Not the core kept for the submitting thread (`VICTORY_SUBMIT_CORE`):
        // the title's ideals there would pull it back onto that core.
        let mut cores = physical_of(&cpu_set_records());
        cores.retain(|c| !reserved().is_some_and(|r| r.sets.contains(&c.0)));
        tracing::info!(cores = ?cores, "one processor per core for the title's threads (VICTORY_TITLE_AFFINITY)");
        cores
    })
}

fn physical_of(records: &[(u32, u8, u8, u8)]) -> Vec<(u32, u8)> {
    let best = records.iter().map(|r| r.1).max().unwrap_or(0);
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for &(id, class, core, lp) in records {
        if class == best && !seen.contains(&core) {
            seen.push(core);
            out.push((id, lp));
        }
    }
    out
}

/// The core kept for the submitting thread, `VICTORY_SUBMIT_CORE=1` (off
/// unless asked, for A/B): its sets, the one that thread is given first.
struct Reserved {
    sets: Vec<u32>,
}

/// The last core of the fastest class (away from processor 0 and its
/// interrupts), if there are at least three: the rest still need two.
fn reserve_of(records: &[(u32, u8, u8, u8)]) -> Option<Reserved> {
    let best = records.iter().map(|r| r.1).max()?;
    let cores = physical_of(records).len();
    let core = records.iter().filter(|r| r.1 == best).map(|r| r.2).next_back()?;
    (cores >= 3).then(|| Reserved { sets: records.iter().filter(|r| r.2 == core).map(|r| r.0).collect() })
}

fn reserved() -> Option<&'static Reserved> {
    static RESERVED: std::sync::OnceLock<Option<Reserved>> = std::sync::OnceLock::new();
    RESERVED
        .get_or_init(|| {
            std::env::var_os("VICTORY_SUBMIT_CORE").is_some_and(|v| v == "1").then(|| reserve_of(&cpu_set_records())).flatten()
        })
        .as_ref()
}

/// `VICTORY_SUBMIT_CORE=1`: the submitting thread, the one a heavy frame
/// waits on and busy all of it, runs alone on a core of its own instead of
/// sharing one with an SMT sibling most of the time (about 0.6 of its solo
/// speed then). Every other thread of the process is kept off that core, but
/// the wide threads, which it waits on, are given its sibling. Called by the
/// submitting thread itself, once. (Sets are a preference the scheduler keeps
/// unless nothing of them is free; hard affinity a title asks for wins.)
pub(crate) fn take_core_for_submit() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, SetProcessDefaultCpuSets, SetThreadSelectedCpuSets,
    };
    let Some(r) = reserved() else { return };
    let others: Vec<u32> = cpu_set_records().iter().map(|x| x.0).filter(|id| !r.sets.contains(id)).collect();
    // SAFETY: our own process and thread, and the system's own set ids.
    let ok = unsafe {
        SetProcessDefaultCpuSets(GetCurrentProcess(), others.as_ptr(), others.len() as u32) != 0
            && SetThreadSelectedCpuSets(GetCurrentThread(), r.sets.as_ptr(), 1) != 0
    };
    if ok {
        tracing::info!(submit = r.sets[0], wide_too = ?&r.sets[1..], rest = ?others, "the submitting thread has a core of its own (VICTORY_SUBMIT_CORE=1)");
    } else {
        tracing::warn!(error = %std::io::Error::last_os_error(), "the submitting thread could not be given a core of its own");
    }
}

/// `VICTORY_SUBMIT_CORE=1`: a wide thread may run on the submitting thread's
/// SMT sibling as well as everywhere else the rest runs, but not where the
/// submitting thread does.
pub(crate) fn keep_wide_beside_submit() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    let Some(r) = reserved() else { return };
    let (fast, _) = fast();
    let base: Vec<u32> = if stage() >= 2 && !fast.is_empty() { fast.clone() } else { cpu_sets().iter().map(|c| c.0).collect() };
    let sets: Vec<u32> = base.into_iter().filter(|&id| id != r.sets[0]).collect();
    // SAFETY: our own thread and a list of the system's own set ids.
    if unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), sets.as_ptr(), sets.len() as u32) } == 0 {
        tracing::warn!(error = %std::io::Error::last_os_error(), "a wide thread could not be kept beside the submitting thread");
    }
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

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if stage() < from {
        return;
    }
    let (fast, of) = fast();
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // Not the core kept for the submitting thread, which would override the
    // process's default sets ([`take_core_for_submit`]).
    let fast: Vec<u32> = fast.iter().copied().filter(|id| !reserved().is_some_and(|r| r.sets.contains(id))).collect();
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

/// The fast cores' sets ([`fast_of`]) and how many sets there are.
fn fast() -> &'static (Vec<u32>, usize) {
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    FAST.get_or_init(|| {
        let sets = cpu_sets();
        (fast_of(&sets), sets.len())
    })
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY`, on unless `0`; `VICTORY_AB` can flip it while
/// the title runs): above normal, ahead of the title's threads and of the
/// threads that translate lists. They are the threads that spread its work
/// (`shadow::wide`, the pools of `land`), the one that makes the heaps'
/// records and the one that passes over the heap's views beside the lists.
///
/// On a processor with six cores (i5-12400F, 12 threads) the title's threads
/// and eight translating lists kept every core busy, and the submitting
/// thread (above normal since `queue::behind`) stood waiting for helpers at
/// normal priority that were not running. Measured with `VICTORY_AB` in one
/// run (run10, Series S at 540p, medians of 5-second windows in the world,
/// off / on): 8.6 / 9.6 fps, refreshes 23.1 / 17.6 ms a frame, waiting for
/// the heaps' records 6.2 / 2.5 ms, the card idle behind the submitting
/// thread 24.7 / 13.2 ms. Lowering the translating threads below normal as
/// well made each list call about 5 % slower, with no clear gain of its own.
fn helpers_raised() -> bool {
    crate::toggled!("VICTORY_HELPER_PRIORITY")
}

/// Whether the thread that lands flights (`host::relay_worker`) runs at the
/// submitting thread's priority too (`VICTORY_RELAY_PRIORITY`, off unless set
/// and not `0`; with `VICTORY_AB` naming it, on in its phases on).
///
/// Off because only inferred: a landing took 78 ms a frame of wall for some
/// 10 ms of processor (one line of the log, 4C/8T), so it stood for the rest,
/// on the card or for want of a processor, and the submitting thread waits for
/// it (4.5 to 9 ms of settles a frame from 7,000 draws). Which, is for an A/B.
fn relay_raised() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_RELAY_PRIORITY") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_RELAY_PRIORITY"))
}

/// A helper's priority ([`helpers_raised`], [`relay_raised`]). [`Self::keep`]
/// is called before each piece of work; it asks the system only when the
/// switch has changed.
pub(crate) struct Priority {
    raised: fn() -> bool,
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        Self::by(helpers_raised)
    }

    pub(crate) fn of_relay() -> Self {
        Self::by(relay_raised)
    }

    fn by(raised: fn() -> bool) -> Self {
        let mut priority = Self { raised, applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = (self.raised)();
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_of(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_of(&[]).is_empty());
        // 4C/8T (i7-4790): siblings share a core; one set per core.
        let smt: Vec<(u32, u8, u8, u8)> = (0..8).map(|i| (256 + i, 0, (i / 2) as u8, i as u8)).collect();
        assert_eq!(physical_of(&smt), [(256, 0), (258, 2), (260, 4), (262, 6)]);
        // Hybrid: only the fastest class.
        assert_eq!(physical_of(&[(256, 1, 0, 0), (257, 1, 0, 1), (258, 0, 1, 2)]), [(256, 0)]);
        // The last core, both siblings, the first for the submitting thread.
        assert_eq!(reserve_of(&smt).unwrap().sets, [262, 263]);
        // Hybrid: the last fast core, not a slow one.
        let hybrid = [(256, 1, 0, 0), (257, 1, 0, 1), (258, 1, 1, 2), (259, 1, 2, 3), (260, 1, 2, 4), (261, 0, 3, 5)];
        assert_eq!(reserve_of(&hybrid).unwrap().sets, [259, 260]);
        // Too few cores to give one away.
        assert!(reserve_of(&smt[..4]).is_none());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    #[test]
    fn a_priority_goes_by_its_own_switch_there_and_back() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        static ON: AtomicBool = AtomicBool::new(false);
        std::thread::spawn(|| {
            // SAFETY: our own thread.
            let now = || unsafe { GetThreadPriority(GetCurrentThread()) };
            let before = now();
            let mut priority = Priority::by(|| ON.load(Relaxed));
            // Off: as a thread is made.
            assert_eq!((before, now()), (THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_NORMAL));
            ON.store(true, Relaxed);
            priority.keep();
            assert_eq!(now(), THREAD_PRIORITY_ABOVE_NORMAL);
            ON.store(false, Relaxed);
            priority.keep();
            assert_eq!(now(), THREAD_PRIORITY_NORMAL);
            // The relay's is off unless asked.
            if std::env::var_os("VICTORY_RELAY_PRIORITY").is_none() && std::env::var_os("VICTORY_AB").is_none() {
                Priority::of_relay();
                assert_eq!(now(), THREAD_PRIORITY_NORMAL);
            }
        })
        .join()
        .unwrap();
    }
}
