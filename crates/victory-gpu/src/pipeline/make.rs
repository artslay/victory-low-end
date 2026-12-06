//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; upstream
//! 18e57db8 found the same).

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// Taken by a worker from [`Queue::slow`].
    was_slow: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// A graphics PSO was compiled ahead of use and released after the
    /// driver library stored it; its first draw must queue a library reload.
    prewarmed: AtomicBool,
    /// The worker is synchronizing an unasked graphics PSO's release with
    /// first-use queueing; start() must take QUEUE before returning early.
    releasing: AtomicBool,
    /// The first frame-budgeted request was dropped while this PSO compiled.
    /// A second request waits for the result instead of dropping forever.
    dropped_once: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]).
    screen: bool,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        Pending {
            screen: graphics.as_ref().is_some_and(|g| g.screen_pass()),
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            made: OnceLock::new(),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            prewarmed: AtomicBool::new(false),
            releasing: AtomicBool::new(false),
            dropped_once: AtomicBool::new(false),
        }
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    /// Compute PSOs and the title's one-shot bake/LUT pixel shaders must not
    /// lose their only dispatch/draw when the frame wait budget expires.
    fn lasting(&self) -> bool {
        self.graphics.is_none()
            || self.shaders.iter().any(|shader| {
                shader.stage == "pixel"
                    && crate::draw::BAKE_PIXEL_SHADERS.contains(&shader.hash.as_str())
            })
    }

    fn make(&self) {
        // Not through `OnceLock::get_or_init`: a worker the driver's compiler
        // crashed under stays inside the call for good (see [`guard_start`]),
        // and anyone else asking would wait for it forever.
        if self.made.get().is_none() {
            if amd_glass_left_out(&self.shaders) {
                tracing::info!(
                    pipeline = %self.key,
                    shader = AMD_GLASS_PREPASS,
                    reason = "AMD amdxc64 breakable-glass alpha-prepass workaround (VICTORY_AMD_GLASS_PREPASS=1 keeps it)",
                    "pipeline: left out"
                );
                let _ = self.made.set(None);
                let (lock, done) = &DONE;
                let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                done.notify_all();
                return;
            }
            let made = if is_bad_key(&self.key) {
                SKIPPED_BAD.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(key = self.key, shaders = ?self.shaders, "not made: the driver's compiler crashed on it before");
                None
            } else {
                let _building = crate::timeline::span("pipeline: build a host pipeline");
                let began = Instant::now();
                let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
                super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
                made
            };

            // LARP's VRAM-saving path: an unasked graphics PSO can be dropped
            // after it has been stored in the host Pipeline Library. Its
            // first real draw queues it again and loads it from that library.
            // Compute PSOs stay resident, failed builds stay memoised, and
            // graphics PSOs stay resident unless the library proved it can
            // reload every PSO it accepted this run.
            let can_release = made.is_some()
                && self.graphics.is_some()
                && workers()
                && super::library::can_reload();
            if can_release {
                // Publish this before taking QUEUE. A first-use start racing
                // the decision either wins this lock (so used is observed),
                // or waits and requeues after RELEASED is published.
                self.releasing.store(true, Ordering::SeqCst);
                let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                if should_release_unasked_graphics(
                    made.is_some(),
                    self.graphics.is_some(),
                    true,
                    true,
                    self.used.load(Ordering::SeqCst),
                ) {
                    self.prewarmed.store(true, Ordering::SeqCst);
                    self.queue_state.store(RELEASED, Ordering::Relaxed);
                    RELEASED_PSO_COUNT.fetch_add(1, Ordering::Relaxed);
                    self.releasing.store(false, Ordering::SeqCst);
                    drop(made);
                } else {
                    let _ = self.made.set(made);
                    self.releasing.store(false, Ordering::SeqCst);
                }
            } else {
                let _ = self.made.set(made);
            }
        }
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Identical title pipeline states share one pending/compiled host pipeline.
/// Weak entries allow the last released title object to release its PSO too,
/// while overlapping duplicates still avoid duplicate queue work and builds.
static SHARED: Mutex<Option<HashMap<String, Weak<Pending>>>> = Mutex::new(None);

/// Returns the live pending pipeline with the same shader and graphics-state key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    let shared = shared.get_or_insert_with(HashMap::new);
    if let Some(existing) = shared.get(&p.key).and_then(Weak::upgrade) {
        return existing;
    }
    let key = p.key.clone();
    let p = Arc::new(p);
    shared.insert(key, Arc::downgrade(&p));
    p
}

/// Whether a completed graphics PSO can be released without a later driver compile.
fn should_release_unasked_graphics(
    has_pipeline: bool,
    has_graphics_state: bool,
    cache_reloadable: bool,
    has_workers: bool,
    used: bool,
) -> bool {
    has_pipeline && has_graphics_state && cache_reloadable && has_workers && !used
}

/// Pipelines not made for being on the list of those the driver's compiler
/// crashes on.
static SKIPPED_BAD: AtomicU64 = AtomicU64::new(0);
/// Graphics PSOs made ahead, successfully stored in the driver library, and
/// released before first use to reduce the live D3D12 PSO footprint.
static RELEASED_PSO_COUNT: AtomicU64 = AtomicU64::new(0);

/// The keys of the pipelines the driver's compiler crashed on
/// (`warm-bad.txt` beside the pipeline library, one key to a line, then
/// anything; `#` begins a comment), loaded on first use. `VICTORY_WARM_BAD=0`
/// leaves the file unread.
static BAD_KEYS: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);

fn bad_keys<R>(f: impl FnOnce(&mut std::collections::HashSet<String>) -> R) -> R {
    let mut keys = BAD_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(|| {
        if std::env::var_os("VICTORY_WARM_BAD").is_some_and(|v| v == "0") {
            return Default::default();
        }
        let listed = super::library::folder()
            .and_then(|d| std::fs::read_to_string(d.join("warm-bad.txt")).ok())
            .unwrap_or_default();
        listed
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .filter_map(|l| l.split_whitespace().next())
            .map(str::to_owned)
            .collect()
    });
    f(keys)
}

fn is_bad_key(key: &str) -> bool {
    bad_keys(|keys| keys.contains(key))
}

/// Whether the driver's compiler crashes are caught
/// (`VICTORY_COMPILER_GUARD=0`: not).
fn guard_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPILER_GUARD").is_none_or(|v| v != "0"))
}

/// Worker threads that can be told apart by the guard, over the run.
const MAX_SLOTS: usize = 128;
/// Per worker slot: its compile crashed (set in the handler), where.
static CRASHED: [AtomicBool; MAX_SLOTS] = [const { AtomicBool::new(false) }; MAX_SLOTS];
static FAULT_ADDR: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static FAULT_RIP: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// The event the handler signals (a Win32 handle).
static CRASH_EVENT: AtomicUsize = AtomicUsize::new(0);
/// What each slot's worker is making, and whether it takes passes over the
/// screen alone. Never locked by the handler.
static ACTIVE_JOBS: Mutex<Vec<Option<(Arc<Pending>, bool)>>> = Mutex::new(Vec::new());

thread_local! {
    /// This worker's slot (`usize::MAX`: none).
    static WORKER_SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    /// Whether this thread is inside the compile of a pipeline.
    static COMPILING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A worker's compile of `p`: noted for the guard while it lasts.
struct Compile {
    slot: usize,
}

impl Compile {
    fn begin(slot: usize, p: &Arc<Pending>, screens_only: bool) -> Compile {
        if slot < MAX_SLOTS && guard_on() {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if jobs.len() < MAX_SLOTS {
                jobs.resize(MAX_SLOTS, None);
            }
            jobs[slot] = Some((p.clone(), screens_only));
            COMPILING.set(true);
        }
        Compile { slot }
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        if COMPILING.replace(false) && self.slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = jobs.get_mut(self.slot) {
                *job = None;
            }
        }
    }
}

/// Installs the handler for the driver's compiler crashing (AMD's does on an
/// RX 9070 XT, and not on the same pipelines in every run: an access of the
/// first pages in `amdxc64.dll`) and the thread that deals with what it
/// left. The handler does the least there is: it notes where, signals, and
/// leaves the worker asleep for good. No allocation, no lock, no file: the
/// crash may have been under any of them. The watcher puts the pipeline on
/// the list of those left out (`warm-bad.txt`), says it is not made, gives
/// the worker's place in the counts back and starts another worker.
fn guard_start() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    use windows_sys::Win32::System::Threading::CreateEventW;
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !guard_on() {
        return;
    }
    ONCE.call_once(|| {
        // SAFETY: an unnamed auto-reset event, no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            tracing::warn!("no event for the driver's compiler crashes: they are not caught");
            return;
        }
        CRASH_EVENT.store(event as usize, Ordering::Release);
        let spawned = std::thread::Builder::new().name("victory-pipeline-watch".into()).spawn(watch);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the driver's compiler crashes: they are not caught");
            return;
        }
        // SAFETY: a handler that lives as long as the process.
        unsafe {
            AddVectoredExceptionHandler(1, Some(compiler_crashed));
        }
        tracing::info!("the driver's compiler crashing on a worker is caught (VICTORY_COMPILER_GUARD=0: not)");
    });
}

/// The handler: a worker inside a compile read or wrote one of the first
/// pages. See [`guard_start`].
unsafe extern "system" fn compiler_crashed(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::System::Threading::{SetEvent, Sleep};
    const ACCESS_VIOLATION: i32 = 0xc000_0005_u32 as i32;
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes a live record.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != ACCESS_VIOLATION || record.NumberParameters < 2 || record.ExceptionInformation[1] >= 0x10000 {
        return CONTINUE_SEARCH;
    }
    if !COMPILING.try_with(|c| c.get()).unwrap_or(false) {
        return CONTINUE_SEARCH;
    }
    let slot = WORKER_SLOT.try_with(|s| s.get()).unwrap_or(usize::MAX);
    if slot >= MAX_SLOTS {
        return CONTINUE_SEARCH;
    }
    let _ = COMPILING.try_with(|c| c.set(false));
    FAULT_ADDR[slot].store(record.ExceptionInformation[1] as u64, Ordering::Relaxed);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the system passes a live context.
    FAULT_RIP[slot].store(unsafe { (*(*info).ContextRecord).Rip }, Ordering::Relaxed);
    CRASHED[slot].store(true, Ordering::Release);
    let event = CRASH_EVENT.load(Ordering::Acquire);
    if event != 0 {
        // SAFETY: the event lives as long as the process.
        unsafe { SetEvent(event as windows_sys::Win32::Foundation::HANDLE) };
    }
    loop {
        // SAFETY: a plain sleep.
        unsafe { Sleep(u32::MAX - 1) };
    }
}

/// The thread that deals with the workers the compiler crashed under.
fn watch() {
    use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};
    loop {
        let event = CRASH_EVENT.load(Ordering::Acquire);
        // SAFETY: the event lives as long as the process.
        unsafe { WaitForSingleObject(event as windows_sys::Win32::Foundation::HANDLE, INFINITE) };
        for slot in 0..MAX_SLOTS {
            if CRASHED[slot].swap(false, Ordering::AcqRel) {
                lost(slot);
            }
        }
    }
}

/// The worker at `slot` is gone with the pipeline it was making.
fn lost(slot: usize) {
    let job = {
        let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.get_mut(slot).and_then(Option::take)
    };
    let Some((p, screens_only)) = job else {
        return;
    };
    tracing::error!(
        key = p.key,
        shaders = ?p.shaders,
        rip = format_args!("{:#x}", FAULT_RIP[slot].load(Ordering::Relaxed)),
        address = format_args!("{:#x}", FAULT_ADDR[slot].load(Ordering::Relaxed)),
        "the driver's compiler crashed making a pipeline: it is left out, the worker is replaced"
    );
    let known = bad_keys(|keys| !keys.insert(p.key.clone()));
    if !known && let Some(dir) = super::library::folder() {
        use std::io::Write;
        let file = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("warm-bad.txt"));
        if let Ok(mut f) = file {
            let _ = writeln!(f, "{} ended the compiler in a run: {:?}", p.key, p.shaders);
        }
    }
    let _ = p.made.set(None);
    if p.was_slow.swap(false, Ordering::Relaxed) {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        queue.slow_now = queue.slow_now.saturating_sub(1);
        AVAILABLE.notify_all();
    }
    {
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
    if finish_progress_item() == 0 {
        drained();
    }
    if !spawn_worker(screens_only) {
        tracing::warn!("no worker to take the place of the one the compiler crashed under");
    }
}

/// Why a pipeline has no host pipeline: its shaders that failed translation,
/// else `"host refused PSO: ..."` or `"being made"`; `None` if it has one.
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some(format!("being made: {}", hashes(p))),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                let all: Vec<String> = p
                    .shaders
                    .iter()
                    .map(|s| format!("{} {}", s.stage, s.hash))
                    .collect();
                format!("host refused PSO: {}", all.join(" + "))
            } else {
                format!("translate failed: {}", failed.join(" + "))
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting set while the title runs: the line `@pipewait=<ms>` of the skip
/// file (0 to 20,000; `u64::MAX`: none given, the variable's budget holds).
/// Longer: fewer draws left out for a pipeline not made yet (missing faces,
/// hair, objects), a hitch in their place; shorter: the other way round.
static LIVE_WAIT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Takes the line `@pipewait=<ms>` of the skip file.
pub(crate) fn read_live_wait(text: &str) {
    let ms = text
        .lines()
        .find_map(|l| l.trim().strip_prefix("@pipewait=")?.trim().parse::<f64>().ok())
        .filter(|ms| ms.is_finite() && (0.0..=20_000.0).contains(ms))
        .map_or(u64::MAX, |ms| ms.round() as u64);
    let old = LIVE_WAIT_MS.swap(ms, std::sync::atomic::Ordering::Relaxed);
    if old != ms && ms != u64::MAX {
        tracing::info!(millis = ms, "host pipeline wait budget per frame (@pipewait)");
    }
}

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    let live = LIVE_WAIT_MS.load(std::sync::atomic::Ordering::Relaxed);
    if live != u64::MAX {
        return Duration::from_millis(live);
    }
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// Whether steady-state live pipeline wait caps (Hydra `94d147a`) are enabled
/// (`@pso_fast_wait=1` or `VICTORY_PSO_FAST_WAIT=1`, default OFF).
fn pso_fast_wait_on() -> bool {
    crate::live_off!(crate::switch::LiveFlag::PsoFastWait, "VICTORY_PSO_FAST_WAIT")
}

/// Waiting allowed per title frame for ordinary raster/mesh pipelines
/// (`p.graphics.is_some() && !p.screen`) when `@pso_fast_wait=1` is enabled
/// (`VICTORY_RASTER_WAIT_MS`, default 4 ms).
fn raster_wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_RASTER_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(4);
        Duration::from_millis(millis).min(wait_budget())
    })
}

/// As [`wait_budget`], for passes over the screen (`VICTORY_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_SCREEN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// Number of initial world frames that keep the full boot wait budgets for
/// compute (`500 ms`) and screen (`10 s`) pipelines before switching to live
/// caps under `@pso_fast_wait=1` (`VICTORY_PIPELINE_BOOT_FRAMES`, default `180`;
/// `0` disables steady-state capping).
fn boot_frames() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    *FRAMES.get_or_init(|| {
        std::env::var("VICTORY_PIPELINE_BOOT_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(180)
    })
}

/// Steady-state compute pipeline wait budget after [`boot_frames`] under
/// `@pso_fast_wait=1` (`VICTORY_COMPUTE_LIVE_WAIT_MS`, default `12 ms`; `0`
/// keeps full [`wait_budget`]).
fn compute_live_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_COMPUTE_LIVE_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(12);
        if millis == 0 {
            wait_budget()
        } else {
            Duration::from_millis(millis).min(wait_budget())
        }
    })
}

/// Steady-state screen pipeline wait budget after [`boot_frames`] under
/// `@pso_fast_wait=1` (`VICTORY_SCREEN_LIVE_WAIT_MS`, default `24 ms`; `0`
/// keeps full [`screen_budget`]).
fn screen_live_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_SCREEN_LIVE_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(24);
        if millis == 0 {
            screen_budget()
        } else {
            Duration::from_millis(millis).min(screen_budget())
        }
    })
}

/// First presented frame that sees a real world pipeline burst (`WAITING >= 16`),
/// so 1,000+ menu/loading frames at 30 fps do not exhaust `VICTORY_PIPELINE_BOOT_FRAMES`
/// before the world's first frame arrives.
static WORLD_START_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

fn world_frame_offset(frame: u64, waiting: u64) -> Option<u64> {
    let mut start = WORLD_START_FRAME.load(Ordering::Relaxed);
    if start == u64::MAX && waiting >= 16 {
        match WORLD_START_FRAME.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => {
                start = frame;
                tracing::info!(frame, waiting, "world pipeline boot window started");
            }
            Err(prev) => start = prev,
        }
    }
    (start != u64::MAX).then(|| frame.saturating_sub(start))
}

fn effective_wait_slot_and_budget(
    fast_wait: bool,
    screen: bool,
    raster: bool,
    scene_input: bool,
    world_frame: Option<u64>,
    waiting: u64,
    boot: u64,
    compute_boot: Duration,
    compute_live: Duration,
    screen_boot: Duration,
    screen_live: Duration,
    raster_budget: Duration,
) -> (usize, Duration) {
    if !fast_wait {
        return if screen { (1, screen_boot) } else { (0, compute_boot) };
    }
    let live = boot > 0 && world_frame.is_some_and(|wf| wf >= boot) && !scene_input;
    if screen {
        // Keep the full screen-pass budget during world boot AND whenever a large
        // burst of pipelines (> 50) is compiling so one-off lighting/exposure bakes
        // are never dropped permanently.
        let cap = live && waiting <= 50;
        (1usize, if cap { screen_live } else { screen_boot })
    } else if raster {
        if live {
            (2usize, raster_budget)
        } else {
            (0usize, compute_boot)
        }
    } else {
        (0usize, if live { compute_live } else { compute_boot })
    }
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// Pipelines queued and not made yet (queued + currently compiling).
static WAITING: AtomicU64 = AtomicU64::new(0);
/// Internal D3D12 helper PSOs/shaders being compiled outside the title-PSO queue.
static EXTERNAL_WAITING: AtomicU64 = AtomicU64::new(0);
/// All pipeline and helper jobs completed or rejected since process start.
static FINISHED: AtomicU64 = AtomicU64::new(0);
/// FINISHED when the current non-empty batch began.
static BATCH_FROM: AtomicU64 = AtomicU64::new(0);
/// Library counters when the current batch began; used to distinguish cache loads.
static BATCH_MADE_FROM: AtomicU64 = AtomicU64::new(0);
static BATCH_LOADED_FROM: AtomicU64 = AtomicU64::new(0);
/// Monotonic identity for batches, including bursts completed between presents.
static BATCH_ID: AtomicU64 = AtomicU64::new(0);
/// Nonzero when at least one internal/helper compile belongs to this batch.
static BATCH_EXTERNAL: AtomicU64 = AtomicU64::new(0);
/// Serializes only the empty -> non-empty transition, not every queued PSO.
static PROGRESS_LOCK: Mutex<()> = Mutex::new(());

fn begin_progress_batch() {
    BATCH_FROM.store(FINISHED.load(Ordering::Relaxed), Ordering::Relaxed);
    BATCH_MADE_FROM.store(super::library::MADE.load(Ordering::Relaxed), Ordering::Relaxed);
    BATCH_LOADED_FROM.store(super::library::LOADED.load(Ordering::Relaxed), Ordering::Relaxed);
    BATCH_EXTERNAL.store(0, Ordering::Relaxed);
    BATCH_ID.fetch_add(1, Ordering::Relaxed);
}

/// Accounts for one newly queued title pipeline. A batch begins only when both
/// the title queue and helper-compile count were empty; the normal queue path
/// retains its compare-exchange fast path.
fn begin_progress_item() -> u64 {
    loop {
        let pending = WAITING.load(Ordering::Relaxed);
        if pending == 0 {
            let _progress = PROGRESS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if WAITING.load(Ordering::Relaxed) != 0 {
                continue;
            }
            if EXTERNAL_WAITING.load(Ordering::Relaxed) == 0
                && !HOLD_INPUT.load(Ordering::Relaxed)
            {
                begin_progress_batch();
            }
            return WAITING.fetch_add(1, Ordering::Relaxed) + 1;
        }
        if let Ok(next) = WAITING.compare_exchange_weak(
            pending,
            pending + 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            return next + 1;
        }
    }
}

/// Accounts for an internal PSO/shader job that is created outside the regular
/// title-pipeline worker queue. It participates in the visible batch but does
/// not affect worker scheduling or frame-wait budgets.
fn begin_external_progress_item() -> u64 {
    let _progress = PROGRESS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if WAITING.load(Ordering::Relaxed) == 0
        && EXTERNAL_WAITING.load(Ordering::Relaxed) == 0
        && !HOLD_INPUT.load(Ordering::Relaxed)
    {
        begin_progress_batch();
    }
    BATCH_EXTERNAL.fetch_add(1, Ordering::Relaxed);
    let external = EXTERNAL_WAITING.fetch_add(1, Ordering::Relaxed) + 1;
    let pending = WAITING.load(Ordering::Relaxed) + external;
    PEAK.fetch_max(pending, Ordering::Relaxed);
    pending
}

/// Marks one title-queue job finished, including a quarantined compiler failure.
fn finish_progress_item() -> u64 {
    FINISHED.fetch_add(1, Ordering::Relaxed);
    let queue_left = WAITING.fetch_sub(1, Ordering::Relaxed) - 1;
    queue_left + EXTERNAL_WAITING.load(Ordering::Relaxed)
}

/// Marks one internal/helper compile finished.
fn finish_external_progress_item() -> u64 {
    FINISHED.fetch_add(1, Ordering::Relaxed);
    let external_left = EXTERNAL_WAITING.fetch_sub(1, Ordering::Relaxed) - 1;
    external_left + WAITING.load(Ordering::Relaxed)
}

/// Stable progress snapshot for the top-of-screen banner. A completed batch
/// remains identifiable until the next batch starts, so work that finishes
/// between presents can still be displayed on the next frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProgressState {
    pub batch_id: u64,
    pub made: u64,
    pub total: u64,
    pub pending: u64,
    pub loading_cached: bool,
    pub external: bool,
}

pub(crate) fn progress_state() -> ProgressState {
    let pending = WAITING.load(Ordering::Relaxed)
        + EXTERNAL_WAITING.load(Ordering::Relaxed);
    let finished = FINISHED.load(Ordering::Relaxed);
    let batch_from = BATCH_FROM.load(Ordering::Relaxed);
    let (made, total, pending) = progress_values(finished, batch_from, pending);
    let made_psos = super::library::MADE
        .load(Ordering::Relaxed)
        .saturating_sub(BATCH_MADE_FROM.load(Ordering::Relaxed));
    let loaded_psos = super::library::LOADED
        .load(Ordering::Relaxed)
        .saturating_sub(BATCH_LOADED_FROM.load(Ordering::Relaxed));
    let external = BATCH_EXTERNAL.load(Ordering::Relaxed) != 0;
    ProgressState {
        batch_id: BATCH_ID.load(Ordering::Relaxed),
        made,
        total,
        pending,
        loading_cached: loaded_psos > 0 && made_psos == 0 && !external,
        external,
    }
}

/// The actual queue's current batch, including internal helper compiles.
pub(crate) fn progress() -> (u64, u64, u64) {
    let progress = progress_state();
    (progress.made, progress.total, progress.pending)
}

/// The title's menu is kept input-neutral while the initial PSO batch is made.
static HOLD_INPUT: AtomicBool = AtomicBool::new(false);
static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);
const HOLD_EMPTY: Duration = Duration::from_secs(3);

pub(crate) fn holding_input() -> bool {
    HOLD_INPUT.load(Ordering::Relaxed)
}

/// The saved pipeline catalogue has been read and every usable entry queued.
pub(crate) fn listed_queue_finished() {
    LISTED_QUEUED.store(true, Ordering::Release);
}

/// Starts catalogue warming on the first title pipeline creation, then queues
/// every pipeline the title creates. This is the in-process equivalent of
/// LARP's make::created/listed path; no separate victory warm process is used.
pub(crate) fn created(p: &Arc<Pending>) {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        {
            let _progress = PROGRESS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if WAITING.load(Ordering::Relaxed) == 0
                && EXTERNAL_WAITING.load(Ordering::Relaxed) == 0
            {
                begin_progress_batch();
            }
            HOLD_INPUT.store(true, Ordering::Release);
            LISTED_QUEUED.store(false, Ordering::Release);
        }
        start_progress_reporting();
        super::known::queue_known();
    });
    queue_listed(p);
}

/// Queue a pipeline restored from the previous run's catalogue.
pub(crate) fn queue_listed(p: &Arc<Pending>) {
    if !p.shaders.is_empty() {
        start(p, EARLY);
    }
}

/// Emits the real queue counts for the launcher and releases the menu hold
/// after the catalogue is queued and the queue has remained empty for 3 s.
fn start_progress_reporting() {
    static STARTED: OnceLock<bool> = OnceLock::new();
    let _ = STARTED.get_or_init(|| {
        let spawned = std::thread::Builder::new()
            .name("victory-pipeline-progress".into())
            .spawn(|| {
                let mut last = None;
                let mut empty_since: Option<Instant> = None;
                loop {
                    std::thread::sleep(Duration::from_millis(250));
                    let state = progress_state();
                    if state.pending == 0 {
                        if HOLD_INPUT.load(Ordering::Relaxed)
                            && LISTED_QUEUED.load(Ordering::Acquire)
                        {
                            let since = *empty_since.get_or_insert_with(Instant::now);
                            if since.elapsed() >= HOLD_EMPTY {
                                HOLD_INPUT.store(false, Ordering::Release);
                                tracing::info!(
                                    made = state.made,
                                    total = state.total,
                                    "pipeline menu hold released: the initial PSO queue is empty"
                                );
                            }
                        }
                    } else {
                        empty_since = None;
                    }

                    let holding = HOLD_INPUT.load(Ordering::Acquire);
                    let current = (state.batch_id, state.made, state.total, state.pending, holding);
                    if state.total > 0 && last != Some(current) {
                        println!(
                            "VICTORY_PIPELINE_PROGRESS {} {} {} {} {}",
                            state.batch_id,
                            state.made,
                            state.total,
                            state.pending,
                            u8::from(holding)
                        );
                        let _ = std::io::stdout().flush();
                        last = Some(current);
                    }
                }
            });
        if let Err(error) = spawned {
            HOLD_INPUT.store(false, Ordering::Release);
            tracing::warn!(error = %error, "pipeline progress thread could not start; menu input is not held");
            false
        } else {
            true
        }
    });
}

/// An RAII marker for internal shaders/PSOs made outside the title-pipeline queue.
pub(crate) struct ExternalCompileGuard {
    name: &'static str,
    started: Instant,
}

pub(crate) fn external_compile_job(name: &'static str) -> ExternalCompileGuard {
    let pending = begin_external_progress_item();
    tracing::info!(
        job = name,
        batch = BATCH_ID.load(Ordering::Relaxed),
        pending,
        "internal D3D12 shader/pipeline work started"
    );
    ExternalCompileGuard { name, started: Instant::now() }
}

impl Drop for ExternalCompileGuard {
    fn drop(&mut self) {
        let pending = finish_external_progress_item();
        tracing::info!(
            job = self.name,
            ms = self.started.elapsed().as_secs_f64() * 1000.0,
            pending,
            "internal D3D12 shader/pipeline work finished"
        );
        if pending == 0 {
            drained();
        } else {
            super::library::save(false);
        }
    }
}

fn progress_values(finished: u64, batch_from: u64, pending: u64) -> (u64, u64, u64) {
    let made = finished.saturating_sub(batch_from);
    (made, made.saturating_add(pending), pending)
}

/// Pipelines queued and not made yet (for existing wait and diagnostics paths).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.swap(true, Ordering::SeqCst) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        if p.dropped_once.swap(false, Ordering::Relaxed) {
            // A previous frame already dropped this draw/dispatch. Do not
            // keep dropping it forever while the same PSO is still compiling.
            wait_full(p);
        } else {
            wait(p, crate::frame::current());
            if p.made.get().is_none() {
                p.dropped_once.store(true, Ordering::Relaxed);
                if p.lasting() {
                    // Compute pipelines and the title's one-shot bake/LUT
                    // pixel shaders feed persistent data; their first use
                    // must finish even when the frame budget is exhausted.
                    wait_full(p);
                    p.dropped_once.store(false, Ordering::Relaxed);
                }
            }
        }
    }
    p.made.get()?.as_ref()
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.made.get().is_none() {
        let _progress = external_compile_job("synchronous title pipeline (BVH builder)");
        p.make();
    }
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    if !p.prewarmed.load(Ordering::SeqCst)
        && !p.shaders.is_empty()
        && super::library::wanted_early(&p.key)
    {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

thread_local! {
    /// Per-thread fallback for `VICTORY_PIPELINE_WAIT_SHARED=0`.
    static LOCAL_SPENT: std::cell::RefCell<[(u64, Duration); 3]> =
        const { std::cell::RefCell::new([(u64::MAX, Duration::ZERO); 3]) };
}

/// Runs a wait with the frame's remaining budget, accounting actual elapsed
/// time after the wait rather than reserving the entire remainder while a
/// recording thread sleeps. Shared mode accounts across threads; the explicit
/// opt-out retains independent per-thread budgets.
fn run_with_frame_budget(
    spent_lock: &Mutex<(u64, Duration)>,
    slot: usize,
    budget: Duration,
    frame: u64,
    shared: bool,
    f: impl FnOnce(Duration),
) {
    let left = if shared {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        budget.saturating_sub(spent.1)
    } else {
        LOCAL_SPENT.with_borrow_mut(|spent| {
            if spent[slot].0 != frame {
                spent[slot] = (frame, Duration::ZERO);
            }
            budget.saturating_sub(spent[slot].1)
        })
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    f(left);
    let waited = started.elapsed();
    if shared {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            spent.1 = spent.1.saturating_add(waited);
        }
    } else {
        LOCAL_SPENT.with_borrow_mut(|spent| {
            if spent[slot].0 == frame {
                spent[slot].1 = spent[slot].1.saturating_add(waited);
            }
        });
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, waited.as_micros() as u64);
}

/// Waits for `p` while frame `frame` has budget left.
/// Waits without a frame budget for a pipeline whose previous draw was
/// dropped, or whose compute/bake output would otherwise be permanently lost.
fn wait_full(p: &Arc<Pending>) {
    bump(p);
    let started = Instant::now();
    let mut warned = Instant::now();
    let waiting = crate::timeline::span("pipeline: unbudgeted wait for a one-time PSO");
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        held = crate::prep_parts::rec_wait(crate::prep_parts::Part::RecWaitPso, || {
            done.wait_timeout(held, Duration::from_secs(1))
                .unwrap_or_else(|e| e.into_inner())
                .0
        });
        if warned.elapsed() >= Duration::from_secs(60) {
            tracing::warn!(
                shaders = ?p.shaders,
                key = %p.key,
                "still waiting for a one-time or previously dropped pipeline"
            );
            warned = Instant::now();
        }
    }
    drop(held);
    waiting.end();
    let elapsed = started.elapsed();
    if elapsed >= Duration::from_millis(100) {
        tracing::info!(
            ms = elapsed.as_secs_f64() * 1000.0,
            shaders = ?p.shaders,
            "pipeline first use waited without the frame budget to preserve a one-time pass"
        );
    }
}

fn wait(p: &Arc<Pending>, frame: u64) {
    // This pipeline has a live draw waiting for it. Move it ahead of unasked
    // requested work if no worker has claimed it yet.
    bump(p);
    let screen = p.screen && screens_first();
    let raster = !screen && p.graphics.is_some();
    let scene_input = p.shaders.iter().any(|s| s.ambient.is_some() || s.probe.is_some());
    let waiting_now = WAITING.load(Ordering::Relaxed);
    let world_frame = world_frame_offset(frame, waiting_now);
    let (slot, budget) = effective_wait_slot_and_budget(
        pso_fast_wait_on(),
        screen,
        raster,
        scene_input,
        world_frame,
        waiting_now,
        boot_frames(),
        wait_budget(),
        compute_live_budget(),
        screen_budget(),
        screen_live_budget(),
        raster_wait_budget(),
    );
    if budget.is_zero() {
        return;
    }
    // The frame budget is independent for compute, screen and raster work.
    static SPENT: [Mutex<(u64, Duration)>; 3] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 3];
    let spent_of = &SPENT[slot];
    let waiting = crate::timeline::span("pipeline: first use waits for a host pipeline");
    run_with_frame_budget(spent_of, slot, budget, frame, shared_budget(), |left| {
        let started = Instant::now();
        let (lock, done) = &DONE;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        while p.made.get().is_none() {
            let rest = left.saturating_sub(started.elapsed());
            if rest.is_zero() {
                break;
            }
            held = crate::prep_parts::rec_wait(crate::prep_parts::Part::RecWaitPso, || {
                done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0
            });
        }
        drop(held);
        let waited = started.elapsed().min(left);
        if screen && waited > Duration::from_millis(500) {
            tracing::info!(
                ms = waited.as_millis() as u64,
                made = p.made.get().is_some(),
                shaders = ?p.shaders,
                "a pass over the screen was waited for (VICTORY_SCREEN_WAIT_MS=0: dropped past half a second a frame)"
            );
        }
    });
    waiting.end();
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;
/// A graphics PSO was built and cached, then released before first use.
const RELEASED: u8 = 4;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for: a quarter of them. On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
/// `VICTORY_PIPELINE_SLOW=0`: in the order the title creates them, as before.
fn asked_workers() -> Option<usize> {
    std::env::var("VICTORY_PIPELINE_WORKERS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
}

fn slow_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        if std::env::var_os("VICTORY_PIPELINE_SLOW").is_some_and(|v| v == "0") {
            usize::MAX
        } else {
            (worker_count(asked_workers(), std::thread::available_parallelism().map_or(2, |n| n.get())) / 4).max(1)
        }
    })
}

struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_as(p, priority, slow_limit() != usize::MAX && super::library::slow(&p.key))
    }

    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED && p.screen && screens_first() {
            self.screen.push_back(p.clone());
        } else if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if slow {
            self.slow.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// Moves a requested PSO to the front of the request queue without
    /// adding a duplicate. Screen/early/slow queues retain their own order.
    fn bump(&mut self, p: &Arc<Pending>) {
        if p.queue_state.load(Ordering::Relaxed) != REQUESTED
            || (p.screen && screens_first())
        {
            return;
        }
        if self.requested.front().is_some_and(|front| Arc::ptr_eq(front, p)) {
            return;
        }
        let entry = if self.requested.back().is_some_and(|back| Arc::ptr_eq(back, p)) {
            self.requested.pop_back()
        } else if let Some(pos) = self.requested.iter().position(|q| Arc::ptr_eq(q, p)) {
            self.requested.remove(pos)
        } else {
            None
        };
        self.requested.push_front(entry.unwrap_or_else(|| p.clone()));
    }

    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        // An early entry can have been promoted and claimed already.
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>| {
            std::iter::from_fn(|| list.pop_front()).find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        };
        let mut p = self.screen.pop_front();
        if p.is_none() && !screens_only {
            p = self.requested.pop_front().or_else(|| unclaimed(&mut self.early));
            if p.is_none() && self.slow_now < slow_limit {
                p = unclaimed(&mut self.slow);
                if let Some(p) = &p {
                    p.was_slow.store(true, Ordering::Relaxed);
                    self.slow_now += 1;
                }
            }
        }
        let p = p?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

/// Promotes a PSO that an active draw is waiting for, if a worker has not
/// claimed it. Screen work remains under its dedicated priority queue.
fn bump(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    queue.bump(p);
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    let state = p.queue_state.load(Ordering::Relaxed);
    if state >= priority
        && state != RELEASED
        && !p.releasing.load(Ordering::SeqCst)
    {
        return;
    }
    if !workers() {
        let previous = p.queue_state.swap(MAKING, Ordering::Relaxed);
        if previous == NOT_QUEUED || previous == RELEASED {
            let count = begin_progress_item();
            PEAK.fetch_max(count, Ordering::Relaxed);
            p.make();
            if finish_progress_item() == 0 {
                drained();
            } else {
                super::library::save(false);
            }
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    // A concurrent prewarm may have released this PSO while the first draw
    // waited for QUEUE. Turn that state back into a fresh queue item.
    if p.queue_state.load(Ordering::Relaxed) == RELEASED {
        p.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
    }
    // A duplicate title object can call early() just before the releasing
    // worker publishes prewarmed; recheck it under the same queue lock.
    if priority == EARLY && p.prewarmed.load(Ordering::SeqCst) {
        return;
    }
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(begin_progress_item(), Ordering::Relaxed);
        }
        // (One woken could be a worker that takes passes over the screen
        // alone: it would leave the pipeline to nobody.)
        AVAILABLE.notify_all();
    }
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

fn next(screens_only: bool) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop(screens_only, slow_limit()) {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// How many workers make pipelines: `asked` (`VICTORY_PIPELINE_WORKERS`, 1 to
/// 64), else two thirds of the logical processors, 2 to 16. They run below the
/// title's own threads, and a cold cache queues hundreds at once.
fn worker_count(asked: Option<usize>, processors: usize) -> usize {
    match asked {
        Some(n) => n.clamp(1, 64),
        None => (processors * 2 / 3).clamp(2, 16),
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = worker_count(
            asked_workers(),
            std::thread::available_parallelism().map_or(2, |n| n.get()),
        );
        let screens = if screens_first() {
            std::env::var("VICTORY_PIPELINE_SCREEN_WORKERS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(SCREEN_WORKERS)
                .min(8)
        } else {
            0
        };
        tracing::info!(workers, screens, "pipeline workers");
        guard_start();
        for i in 0..workers + screens {
            if spawn_worker(i >= workers) {
                running = true;
            }
        }
        running
    })
}

/// Starts one worker: one for passes over the screen alone, or one of the
/// others.
fn spawn_worker(screens_only: bool) -> bool {
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let spawned = std::thread::Builder::new()
        .name(format!("victory-pipelines-{slot}"))
        .spawn(move || {
            WORKER_SLOT.set(slot);
            // Below the title's own threads (loading, recording),
            // and the streaming one, which is below normal itself
            // (`VICTORY_PIPELINE_LOWEST=0`: level with it, as before).
            let lowest = !screens_only && std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let priority = if lowest { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL };
                let _ = SetThreadPriority(GetCurrentThread(), priority);
            }
            loop {
                let p = next(screens_only);
                {
                    // (If the compiler crashes in here this thread never
                    // returns: `lost` does what follows for it.)
                    let _compile = Compile::begin(slot, &p, screens_only);
                    p.make();
                }
                if p.was_slow.swap(false, Ordering::Relaxed) {
                    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    queue.slow_now = queue.slow_now.saturating_sub(1);
                    AVAILABLE.notify_all();
                }
                if finish_progress_item() == 0 {
                    drained();
                } else {
                    super::library::save(false);
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no pipeline worker");
        false
    } else {
        true
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            released_unasked_graphics = RELEASED_PSO_COUNT.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_counts_only_the_current_non_empty_queue_batch() {
        assert_eq!(progress_values(51_455, 0, 9_164), (51_455, 60_619, 9_164));
        // Once the queue drains, the next batch starts from the new finished count.
        assert_eq!(progress_values(51_455, 51_455, 0), (0, 0, 0));
        assert_eq!(progress_values(51_462, 51_455, 3), (7, 10, 3));
    }

    #[test]
    fn only_unasked_cached_graphics_pipelines_are_released() {
        assert!(should_release_unasked_graphics(true, true, true, true, false));
        assert!(!should_release_unasked_graphics(false, true, true, true, false));
        assert!(!should_release_unasked_graphics(true, false, true, true, false));
        assert!(!should_release_unasked_graphics(true, true, false, true, false));
        assert!(!should_release_unasked_graphics(true, true, true, false, false));
        assert!(!should_release_unasked_graphics(true, true, true, true, true));
    }

    #[test]
    fn identical_pipeline_keys_share_one_live_pending_state() {
        let first = shared(Pending::new(Vec::new(), None));
        let second = shared(Pending::new(Vec::new(), None));
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn worker_count_follows_the_processors_and_the_switch() {
        assert_eq!(worker_count(None, 1), 2);
        assert_eq!(worker_count(None, 24), 16);
        assert_eq!(worker_count(None, 64), 16);
        assert_eq!(worker_count(Some(0), 24), 1);
        assert_eq!(worker_count(Some(20), 24), 20);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A pipeline the compiler crashed on is not made again: no compile.
    #[test]
    fn a_pipeline_on_the_bad_list_is_not_compiled() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "bad-pipeline-test".to_owned();
        bad_keys(|keys| keys.insert(p.key.clone()));
        let before = SKIPPED_BAD.load(Ordering::Relaxed);
        p.make();
        assert!(matches!(p.made.get(), Some(None)));
        assert!(SKIPPED_BAD.load(Ordering::Relaxed) > before);
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    #[test]
    fn live_gameplay_caps_compute_and_screen_waits_after_boot() {
        let c_boot = Duration::from_millis(500);
        let c_live = Duration::from_millis(12);
        let s_boot = Duration::from_millis(10_000);
        let s_live = Duration::from_millis(24);
        let r = Duration::from_millis(4);
        // Default OFF keeps stock budgets regardless of world frame.
        assert_eq!(effective_wait_slot_and_budget(false, false, false, false, Some(200), 0, 180, c_boot, c_live, s_boot, s_live, r), (0, c_boot));
        assert_eq!(effective_wait_slot_and_budget(false, true, false, false, Some(200), 0, 180, c_boot, c_live, s_boot, s_live, r), (1, s_boot));
        assert_eq!(effective_wait_slot_and_budget(false, false, true, false, Some(200), 0, 180, c_boot, c_live, s_boot, s_live, r), (0, c_boot));
        // Menu/loading frames (`world_frame = None`) and first 180 world frames keep full boot budgets.
        assert_eq!(effective_wait_slot_and_budget(true, false, false, false, None, 2, 180, c_boot, c_live, s_boot, s_live, r), (0, c_boot));
        assert_eq!(effective_wait_slot_and_budget(true, true, false, false, None, 2, 180, c_boot, c_live, s_boot, s_live, r), (1, s_boot));
        assert_eq!(effective_wait_slot_and_budget(true, false, true, false, None, 2, 180, c_boot, c_live, s_boot, s_live, r), (0, c_boot));
        assert_eq!(effective_wait_slot_and_budget(true, false, false, false, Some(50), 100, 180, c_boot, c_live, s_boot, s_live, r), (0, c_boot));
        assert_eq!(effective_wait_slot_and_budget(true, true, false, false, Some(50), 100, 180, c_boot, c_live, s_boot, s_live, r), (1, s_boot));
        assert_eq!(effective_wait_slot_and_budget(true, false, true, false, Some(50), 100, 180, c_boot, c_live, s_boot, s_live, r), (0, c_boot));
        // Live steady-state caps ordinary compute/screen/raster passes, preserving scene_input.
        assert_eq!(effective_wait_slot_and_budget(true, false, false, false, Some(200), 5, 180, c_boot, c_live, s_boot, s_live, r), (0, c_live));
        assert_eq!(effective_wait_slot_and_budget(true, true, false, false, Some(200), 5, 180, c_boot, c_live, s_boot, s_live, r), (1, s_live));
        assert_eq!(effective_wait_slot_and_budget(true, false, false, true, Some(200), 5, 180, c_boot, c_live, s_boot, s_live, r), (0, c_boot));
        assert_eq!(effective_wait_slot_and_budget(true, false, true, false, Some(200), 5, 180, c_boot, c_live, s_boot, s_live, r), (2, r));
        // Large post-load burst (`waiting > 50`) preserves full screen budget so one-off lighting bakes are never dropped.
        assert_eq!(effective_wait_slot_and_budget(true, true, false, false, Some(200), 80, 180, c_boot, c_live, s_boot, s_live, r), (1, s_boot));
        // boot=0 disables live capping.
        assert_eq!(effective_wait_slot_and_budget(true, false, false, false, Some(200), 5, 0, c_boot, c_live, s_boot, s_live, r), (0, c_boot));
    }
}

/// Breakable-glass alpha-prepass shader that can crash AMD's amdxc64 compiler.
/// Skip only this pipeline on AMD, matching LARP's upstream workaround.
/// Set VICTORY_AMD_GLASS_PREPASS=1 to keep the original pass.
const AMD_GLASS_PREPASS: &str = "cad3ecfdcdcf2a7d";

fn amd_glass_left_out(shaders: &[Arc<Shader>]) -> bool {
    static KEEP: OnceLock<bool> = OnceLock::new();
    if *KEEP.get_or_init(|| {
        std::env::var_os("VICTORY_AMD_GLASS_PREPASS")
            .is_some_and(|value| value.to_string_lossy() == "1")
    }) {
        return false;
    }

    static IS_AMD: OnceLock<bool> = OnceLock::new();
    let is_amd = *IS_AMD.get_or_init(|| crate::host::host().is_some_and(|host| host.is_amd()));
    is_amd && shaders.iter().any(|shader| shader.hash.eq_ignore_ascii_case(AMD_GLASS_PREPASS))
}
