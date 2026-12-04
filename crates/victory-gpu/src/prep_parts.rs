//! Cheap per-frame breakdown of CPU "preparing" and recording time
//! (`VICTORY_PREP_PARTS=1`, default off).
//!
//! Uses `QueryPerformanceCounter` and thread-local accumulators flushed at
//! coarse boundaries (submission end, thin-list chunk end, present, heap sync)
//! to avoid per-call cross-thread atomic contention and per-call logging.
//! Emits one log line per second at the frame-rate cadence.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};

/// Breakdown buckets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum Part {
    // Recording (CPU time across recording / thin-list worker threads).
    RecState = 0,
    RecDrawIndexed = 1,
    RecDispatch = 2,
    RecIndirect = 3,
    RecMeshFallback = 4,

    // Submission / preparing (submit + sender thread).
    HeapSync = 5,
    Watch = 6,
    Copies = 7,
    TexUpload = 8,
    SweepOther = 9,

    // Waits.
    WaitFence = 10,
    WaitHeap = 11,
    WaitPresent = 12,

    // Direct3D12 ExecuteCommandLists + Signal.
    ExecuteCommandLists = 13,

    // Disjoint sub-parts inside `RecState` (excluding any nested `flush_emu_batch`).
    RecReset = 14,
    RecClose = 15,
    RecCloseWait = 16,
    RecTargets = 17,
    RecBarriers = 18,
    RecCopies = 19,

    // Orthogonal sub-parts inside recording draws/dispatches/indirect/meshEmu.
    SubTables = 20,
    SubBindStage = 21,
    SubEmuFlush = 22,
    SubEmuClamp = 23,
    SubEarlyTex = 24,

    // Sub-parts inside `State::tables()` (orthogonal breakdown of `SubTables`).
    TblDirect = 25,
    TblHash = 26,
    TblAlloc = 27,
    TblListedHit = 28,
    TblListedMiss = 29,
    TblCbv = 30,
    TblMakeAt = 31,
    TblCopyFlush = 32,

    // Blocking waits incurred by recording (`victory-list-*`) threads.
    RecWaitPso = 33,
    RecWaitShadow = 34,
    RecWaitTex = 35,
    RecWaitWatch = 36,
    RecWaitDesc = 37,
    RecWaitPool = 38,
    RecWaitAlloc = 39,
}

const COUNT: usize = 40;

/// Per-frame `State::tables()` activity counts when `VICTORY_PREP_PARTS=1`:
/// `[fresh_hits, fresh_misses, slots_total, listed_hits, listed_misses]`.
static TBL_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[inline(always)]
pub(crate) fn add_tbl_count(idx: usize, n: u64) {
    if on() && n != 0 {
        TBL_COUNTS[idx].fetch_add(n, Relaxed);
    }
}

pub(crate) const TBL_FRESH_HIT: usize = 0;
pub(crate) const TBL_FRESH_MISS: usize = 1;
pub(crate) const TBL_SLOTS: usize = 2;
pub(crate) const TBL_LISTED_HIT: usize = 3;
pub(crate) const TBL_LISTED_MISS: usize = 4;

static TOTALS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
/// Recording chunk wall-time QPC ticks and OS CPU 100-ns ticks (to split `rec` into `cpu` vs `wait`).
static REC_WALL_TICKS: AtomicU64 = AtomicU64::new(0);
static REC_CPU_100NS: AtomicU64 = AtomicU64::new(0);

/// Current thread OS CPU time (`kernel + user`, 100-ns units), or `0` when `VICTORY_PREP_PARTS` is OFF.
#[inline(always)]
pub(crate) fn thread_cpu_start() -> u64 {
    if !on() {
        return 0;
    }
    thread_cpu_now()
}

#[inline(always)]
fn thread_cpu_now() -> u64 {
    let mut c = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut e = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut k = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut u = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    // SAFETY: plain current-thread CPU time query.
    if unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) } == 0 {
        return 0;
    }
    let kt = (u64::from(k.dwHighDateTime) << 32) | u64::from(k.dwLowDateTime);
    let ut = (u64::from(u.dwHighDateTime) << 32) | u64::from(u.dwLowDateTime);
    kt.wrapping_add(ut)
}

/// Records a thin-list recording chunk's wall QPC ticks and OS thread CPU 100-ns delta.
#[inline(always)]
pub(crate) fn add_rec_cpu_wall(wall_ticks: u64, cpu_since_100ns: u64) {
    if wall_ticks != 0 {
        REC_WALL_TICKS.fetch_add(wall_ticks, Relaxed);
    }
    if cpu_since_100ns != 0 {
        let dt = thread_cpu_now().saturating_sub(cpu_since_100ns);
        if dt != 0 {
            REC_CPU_100NS.fetch_add(dt, Relaxed);
        }
    }
}

thread_local! {
    static LOCAL: Cell<[u64; COUNT]> = const { Cell::new([0; COUNT]) };
    static REC_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Monotonic sum of draw/dispatch/indirect/meshEmu ticks on this thread.
    /// Never reset by `flush_local()`, so mid-chunk `list::close()` flushes
    /// can never cause `RecState` to double-count nested draws.
    static SUB_MONOTONIC: Cell<u64> = const { Cell::new(0) };
    /// True while this thread is executing a `thin::Recording::run()` chunk.
    static IN_REC: Cell<bool> = const { Cell::new(false) };
}

/// RAII guard marking the current thread as inside a thin-list recording chunk
/// so contended-lock / condvar waits are attributed to `rec waits per frame`.
pub(crate) struct RecGuard(bool);

#[inline(always)]
pub(crate) fn enter_rec() -> RecGuard {
    let prev = IN_REC.with(|c| c.replace(true));
    RecGuard(prev)
}

impl Drop for RecGuard {
    #[inline(always)]
    fn drop(&mut self) {
        IN_REC.with(|c| c.set(self.0));
    }
}

/// Measures a blocking wait or contended lock acquisition ONLY when
/// `VICTORY_PREP_PARTS=1` AND the current thread is inside recording (`IN_REC`).
#[inline(always)]
pub(crate) fn rec_wait<T>(part: Part, f: impl FnOnce() -> T) -> T {
    if !on() || !IN_REC.with(Cell::get) {
        return f();
    }
    let since = qpc();
    let out = f();
    add_ticks(part, qpc().saturating_sub(since));
    out
}

/// Whether `VICTORY_PREP_PARTS=1` is enabled (env var, default off).
#[inline(always)]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PREP_PARTS"))
}

#[inline(always)]
fn freq() -> f64 {
    static FREQ: OnceLock<f64> = OnceLock::new();
    *FREQ.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: plain QPC frequency query.
        unsafe { QueryPerformanceFrequency(&mut f) };
        (f.max(1)) as f64
    })
}

/// Current QPC ticks, or `0` when disabled.
#[inline(always)]
pub(crate) fn start() -> u64 {
    if !on() {
        return 0;
    }
    qpc()
}

#[inline(always)]
fn qpc() -> u64 {
    let mut t = 0i64;
    // SAFETY: plain QPC query.
    unsafe { QueryPerformanceCounter(&mut t) };
    t as u64
}

/// Adds elapsed QPC ticks since `since` into the thread-local bucket `part`.
#[inline(always)]
pub(crate) fn stop(part: Part, since: u64) {
    if since == 0 {
        return;
    }
    let dt = qpc().saturating_sub(since);
    add_ticks(part, dt);
}

#[inline(always)]
fn is_rec_sub(part: Part) -> bool {
    matches!(
        part,
        Part::RecDrawIndexed | Part::RecDispatch | Part::RecIndirect | Part::RecMeshFallback
    )
}

/// Adds raw QPC ticks into the thread-local bucket `part`.
#[inline(always)]
pub(crate) fn add_ticks(part: Part, ticks: u64) {
    if ticks == 0 {
        return;
    }
    LOCAL.with(|cell| {
        let mut arr = cell.get();
        arr[part as usize] = arr[part as usize].wrapping_add(ticks);
        cell.set(arr);
    });
    if is_rec_sub(part) {
        SUB_MONOTONIC.with(|s| s.set(s.get().wrapping_add(ticks)));
    }
}

/// Returns the monotonic per-thread tick sum of the draw/dispatch/indirect/mesh
/// recording buckets so `RecState` (and `Scope::state_sub`) can subtract nested
/// draw time without double-counting even across `flush_local()`.
#[inline(always)]
pub(crate) fn rec_sub_ticks() -> u64 {
    if !on() {
        return 0;
    }
    SUB_MONOTONIC.with(Cell::get)
}

/// Flushes this thread's accumulated ticks into the global counters.
#[inline]
pub(crate) fn flush_local() {
    if !on() {
        return;
    }
    LOCAL.with(|cell| {
        let arr = cell.replace([0; COUNT]);
        for (i, &ticks) in arr.iter().enumerate() {
            if ticks != 0 {
                TOTALS[i].fetch_add(ticks, Relaxed);
            }
        }
    });
}

/// RAII scope guard for a single bucket (flushes into thread-local on drop).
pub(crate) struct Scope {
    part: Part,
    since: u64,
    sub_before: u64,
    rec: bool,
    state_sub: bool,
    flush: bool,
}

impl Scope {
    /// Plain thread-local scope (for orthogonal sub-parts like `SubTables`,
    /// `SubBindStage`, `SubEmuFlush`, `RecClose`, `RecCloseWait`).
    #[inline(always)]
    pub(crate) fn plain(part: Part) -> Self {
        Self { part, since: start(), sub_before: 0, rec: false, state_sub: false, flush: false }
    }

    /// Disjoint `RecState` sub-part scope: automatically subtracts any nested
    /// draw/meshEmu ticks (such as `flush_emu_batch` triggered by `targets` or
    /// `barrier`) so sub-parts never double-count `RecMeshFallback`.
    #[inline(always)]
    pub(crate) fn state_sub(part: Part) -> Self {
        let since = start();
        let sub_before = if since != 0 { SUB_MONOTONIC.with(Cell::get) } else { 0 };
        Self { part, since, sub_before, rec: false, state_sub: true, flush: false }
    }

    /// Scope that also flushes this thread's local counters on drop (useful
    /// on background worker threads like heap-sync or texture refresh).
    #[inline(always)]
    pub(crate) fn flushed(part: Part) -> Self {
        Self { part, since: start(), sub_before: 0, rec: false, state_sub: false, flush: true }
    }

    /// Outermost-only recording scope (prevents double-counting when e.g.
    /// `execute_indirect` or `dispatch_emulated_mesh` calls `flush_emu_batch`).
    #[inline(always)]
    pub(crate) fn rec(part: Part) -> Self {
        if !on() {
            return Self { part, since: 0, sub_before: 0, rec: false, state_sub: false, flush: false };
        }
        let depth = REC_DEPTH.with(|d| {
            let cur = d.get();
            d.set(cur + 1);
            cur
        });
        Self { part, since: if depth == 0 { qpc() } else { 0 }, sub_before: 0, rec: true, state_sub: false, flush: false }
    }
}

impl Drop for Scope {
    #[inline(always)]
    fn drop(&mut self) {
        if self.rec {
            REC_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
        if self.since != 0 {
            let dt = qpc().saturating_sub(self.since);
            let dt = if self.state_sub {
                let sub = SUB_MONOTONIC.with(Cell::get).wrapping_sub(self.sub_before);
                dt.saturating_sub(sub)
            } else {
                dt
            };
            add_ticks(self.part, dt);
        }
        if self.flush && self.since != 0 {
            flush_local();
        }
    }
}

/// Emits per-frame breakdown lines at the frame-rate cadence (1 line/sec).
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let scale = 1000.0 / (freq() * frames);
    let ms = |p: Part| TOTALS[p as usize].swap(0, Relaxed) as f64 * scale;

    let rec_state = ms(Part::RecState);
    let rec_draw = ms(Part::RecDrawIndexed);
    let rec_disp = ms(Part::RecDispatch);
    let rec_ind = ms(Part::RecIndirect);
    let rec_mesh = ms(Part::RecMeshFallback);
    let rec_total = rec_state + rec_draw + rec_disp + rec_ind + rec_mesh;
    let rec_wall = REC_WALL_TICKS.swap(0, Relaxed) as f64 * scale;
    let rec_cpu = REC_CPU_100NS.swap(0, Relaxed) as f64 / (10_000.0 * frames);
    let rec_wait = (rec_wall - rec_cpu).max(0.0);

    let heap_sync = ms(Part::HeapSync);
    let watch = ms(Part::Watch);
    let copies = ms(Part::Copies);
    let tex_up = ms(Part::TexUpload);
    let sweep = ms(Part::SweepOther);

    let wait_fence = ms(Part::WaitFence);
    let wait_heap = ms(Part::WaitHeap);
    let wait_present = ms(Part::WaitPresent);
    let ecl = ms(Part::ExecuteCommandLists);

    let st_reset = ms(Part::RecReset);
    let st_close_all = ms(Part::RecClose);
    let st_close_wait = ms(Part::RecCloseWait);
    let st_close = (st_close_all - st_close_wait).max(0.0);
    let st_targets = ms(Part::RecTargets);
    let st_barriers = ms(Part::RecBarriers);
    let st_copies = ms(Part::RecCopies);
    let st_other = (rec_state - (st_reset + st_close_all + st_targets + st_barriers + st_copies)).max(0.0);

    let sub_tables = ms(Part::SubTables);
    let sub_bind_all = ms(Part::SubBindStage);
    let sub_bind_other = (sub_bind_all - sub_tables).max(0.0);
    let sub_emu_flush = ms(Part::SubEmuFlush);
    let sub_emu_clamp = ms(Part::SubEmuClamp);
    let sub_early_tex = ms(Part::SubEarlyTex);

    tracing::info!(
        "prep parts per frame (VICTORY_PREP_PARTS=1): \
         rec {rec_total:.1} ms (cpu {rec_cpu:.1}, wait {rec_wait:.1} | state {rec_state:.1}, drawIdx {rec_draw:.1}, disp {rec_disp:.1}, ind {rec_ind:.1}, meshEmu {rec_mesh:.1}) | \
         prep: watch {watch:.1}, copies {copies:.1}, texUp {tex_up:.1}, heapSync {heap_sync:.1}, sweep {sweep:.1} | \
         waits: fence {wait_fence:.1}, heap {wait_heap:.1}, present {wait_present:.1} | \
         ecl {ecl:.1}"
    );
    tracing::info!(
        "rec parts per frame (VICTORY_PREP_PARTS=1): \
         state {rec_state:.1} (reset {st_reset:.1}, closeWait {st_close_wait:.1}, close {st_close:.1}, targets {st_targets:.1}, barriers {st_barriers:.1}, copies {st_copies:.1}, other {st_other:.1}) | \
         draws/bind: tables {sub_tables:.1}, bindOther {sub_bind_other:.1}, emuFlush {sub_emu_flush:.1}, emuClamp {sub_emu_clamp:.1}, earlyTex {sub_early_tex:.1}"
    );
    let tbl_direct = ms(Part::TblDirect);
    let tbl_hash = ms(Part::TblHash);
    let tbl_alloc = ms(Part::TblAlloc);
    let tbl_lhit = ms(Part::TblListedHit);
    let tbl_lmiss = ms(Part::TblListedMiss);
    let tbl_cbv = ms(Part::TblCbv);
    let tbl_makeat = ms(Part::TblMakeAt);
    let tbl_flush = ms(Part::TblCopyFlush);
    let tbl_other = (sub_tables - (tbl_direct + tbl_hash + tbl_alloc + tbl_lhit + tbl_lmiss + tbl_cbv + tbl_makeat + tbl_flush)).max(0.0);
    let c_fhit = TBL_COUNTS[TBL_FRESH_HIT].swap(0, Relaxed) as f64 / frames;
    let c_fmiss = TBL_COUNTS[TBL_FRESH_MISS].swap(0, Relaxed) as f64 / frames;
    let c_slots = TBL_COUNTS[TBL_SLOTS].swap(0, Relaxed) as f64 / frames;
    let c_lhit = TBL_COUNTS[TBL_LISTED_HIT].swap(0, Relaxed) as f64 / frames;
    let c_lmiss = TBL_COUNTS[TBL_LISTED_MISS].swap(0, Relaxed) as f64 / frames;
    tracing::info!(
        "tables parts per frame (VICTORY_PREP_PARTS=1): \
         total {sub_tables:.1} (direct {tbl_direct:.1}, hash {tbl_hash:.1}, alloc {tbl_alloc:.1}, listedHit {tbl_lhit:.1}, listedMiss {tbl_lmiss:.1}, cbv {tbl_cbv:.1}, makeAt {tbl_makeat:.1}, copyFlush {tbl_flush:.1}, other {tbl_other:.1}) | \
         fresh {c_fhit:.0}h/{c_fmiss:.0}m ({c_slots:.0} slots/f), listed {c_lhit:.0}h/{c_lmiss:.0}m"
    );
    let rw_pso = ms(Part::RecWaitPso);
    let rw_shadow = ms(Part::RecWaitShadow);
    let rw_tex = ms(Part::RecWaitTex);
    let rw_watch = ms(Part::RecWaitWatch);
    let rw_desc = ms(Part::RecWaitDesc);
    let rw_pool = ms(Part::RecWaitPool);
    let rw_alloc = ms(Part::RecWaitAlloc);
    let rw_known = st_close_wait + rw_pso + rw_shadow + rw_tex + rw_watch + rw_desc + rw_pool + rw_alloc;
    let rw_other = (rec_wait - rw_known).max(0.0);
    tracing::info!(
        "rec waits per frame (VICTORY_PREP_PARTS=1): \
         total {rec_wait:.1} ms | aside {st_close_wait:.1}, pso {rw_pso:.1}, shadowLock {rw_shadow:.1}, texLock {rw_tex:.1}, watchLock {rw_watch:.1}, descLock {rw_desc:.1}, poolLock {rw_pool:.1}, allocWait {rw_alloc:.1}, sched/other {rw_other:.1}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub_monotonic_survives_mid_chunk_flush_local() {
        let before = SUB_MONOTONIC.with(Cell::get);
        add_ticks(Part::RecMeshFallback, 500);
        // Simulate `list::close()` flushing thread-local accumulators before
        // `thin::Recording::run()` reads `rec_sub_ticks()` at chunk end.
        LOCAL.with(|cell| cell.set([0; COUNT]));
        let after = SUB_MONOTONIC.with(Cell::get);
        assert_eq!(after.wrapping_sub(before), 500);
        let chunk_ticks = 600u64;
        let state_ticks = chunk_ticks.saturating_sub(after.wrapping_sub(before));
        assert_eq!(state_ticks, 100);
    }
}
