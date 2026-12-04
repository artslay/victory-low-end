//! The `VICTORY_*` on/off switches (`VICTORY_D3D12_DEBUG=1` and its siblings)
//! and live `@<name>=0|1` overrides parsed from `VICTORY_SKIP_FILE` (`skip.txt`).

use std::ffi::OsStr;
#[cfg(windows)]
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};

/// Whether a switch's value turns it on: it is set, and is not `0`.
///
/// A switch used to be on whenever its variable existed, so `VICTORY_D3D12_WARP=0` (typed to switch it off, or left
/// over from comparing two runs) still selected the software adapter. Any other value keeps the old meaning.
fn value_is_on(value: Option<&OsStr>) -> bool {
    value.is_some_and(|v| v != "0")
}

/// Whether the environment variable `name` switches something on.
pub(crate) fn on(name: &str) -> bool {
    value_is_on(std::env::var_os(name).as_deref())
}

/// Tri-state environment variable override: `None` if unset, `Some(false)` if
/// `"0"`, `Some(true)` for any other value.
#[cfg(windows)]
pub(crate) fn env_override(name: &str) -> Option<bool> {
    std::env::var_os(name).map(|v| v != "0")
}

/// Live-togglable boolean switches readable at runtime from `@<key>=0|1` lines
/// in `%LOCALAPPDATA%\victory-rx580\skip.txt` (`VICTORY_SKIP_FILE`), falling
/// back to their `VICTORY_<ENV>` environment variable and then the v0.2.8
/// fps-wave defaults pack (guarded by `VICTORY_FPS_WAVE=0` / `@fps_wave=0`).
///
/// Encoding in `LIVE_FLAGS`: `0` = unset in skip.txt, `1` = forced OFF
/// (`@key=0`), `2` = forced ON (`@key=1`).
#[cfg(windows)]
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum LiveFlag {
    PageMapAside = 0,
    TakeUnlocked = 1,
    PortGuard = 2,
    WideWake = 3,
    PlaceApart = 4,
    PlaceLane = 5,
    IndirectBatch8 = 6,
    MeshPacked = 7,
    PreciseBarriers = 8,
    PlacedMirror = 9,
    PlacedTitle = 10,
    RefreshBatch = 11,
    WatchWords = 12,
    HelperPriority = 13,
    ClampPool = 14,
    PoolTight = 15,
    // Task 11 follow-up + Task 14 switches:
    PreludeOfflineBatch = 16,
    StateCache = 17,
    PortAllHeaps = 18,
    SimdCopyBack = 19,
    SubmitCoalesce = 20,
    PortJournal = 21,
    AskNoReset = 22,
    AskSpread = 23,
    // Task 15 (Project-Echidna / Kachow) switches:
    GuardBatch = 24,
    HeapPassLite = 25,
    LazyLists = 26,
    // Task 14 Round 2 switches:
    KeepDedup = 27,
    ShadowMru = 28,
    EmuArena = 29,
    DescCopyBatch = 30,
    ParallelGather = 31,
    // Task 14 Round 3 switches (recording CPU crusher):
    ResetReuse = 32,
    TargetsFast = 33,
    ThinLockBatch = 34,
    TableFastHash = 35,
    // Task 17 (newest forks mine: ReVIctory, Hydra, Dark-Victory, Neo):
    LockfreePools = 36,
    ShadowFastLocks = 37,
    ViewsFastKey = 38,
    PsoFastWait = 39,
    DropNoopRefresh = 40,
    DepthTwinUav = 41,
    // Task 18 (structural recording wins):
    CbvDedup = 42,
    MeshMultiEi = 43,
    // Task 19 (State::tables structural wins):
    FrameViewCache = 44,
    TableContentDedup = 45,
    // Task 22 (Wyrchik tips — exact fence/value waits):
    ExactFenceWait = 46,
}

#[cfg(windows)]
const LIVE_COUNT: usize = 47;

#[cfg(windows)]
const LIVE_KEYS: [(&str, LiveFlag); LIVE_COUNT] = [
    ("page_map_aside", LiveFlag::PageMapAside),
    ("take_unlocked", LiveFlag::TakeUnlocked),
    ("port_guard", LiveFlag::PortGuard),
    ("wide_wake", LiveFlag::WideWake),
    ("place_apart", LiveFlag::PlaceApart),
    ("place_lane", LiveFlag::PlaceLane),
    ("indirect_batch8", LiveFlag::IndirectBatch8),
    ("mesh_packed", LiveFlag::MeshPacked),
    ("precise_barriers", LiveFlag::PreciseBarriers),
    ("placed_mirror", LiveFlag::PlacedMirror),
    ("placed_title", LiveFlag::PlacedTitle),
    ("refresh_batch", LiveFlag::RefreshBatch),
    ("watch_words", LiveFlag::WatchWords),
    ("helper_priority", LiveFlag::HelperPriority),
    ("clamp_pool", LiveFlag::ClampPool),
    ("pool_tight", LiveFlag::PoolTight),
    ("prelude_offline_batch", LiveFlag::PreludeOfflineBatch),
    ("state_cache", LiveFlag::StateCache),
    ("port_all_heaps", LiveFlag::PortAllHeaps),
    ("simd_copy_back", LiveFlag::SimdCopyBack),
    ("submit_coalesce", LiveFlag::SubmitCoalesce),
    ("port_journal", LiveFlag::PortJournal),
    ("ask_noreset", LiveFlag::AskNoReset),
    ("ask_spread", LiveFlag::AskSpread),
    ("guard_batch", LiveFlag::GuardBatch),
    ("heap_pass_lite", LiveFlag::HeapPassLite),
    ("lazy_lists", LiveFlag::LazyLists),
    ("keep_dedup", LiveFlag::KeepDedup),
    ("shadow_mru", LiveFlag::ShadowMru),
    ("emu_arena", LiveFlag::EmuArena),
    ("desc_copy_batch", LiveFlag::DescCopyBatch),
    ("parallel_gather", LiveFlag::ParallelGather),
    ("reset_reuse", LiveFlag::ResetReuse),
    ("targets_fast", LiveFlag::TargetsFast),
    ("thin_lock_batch", LiveFlag::ThinLockBatch),
    ("table_fast_hash", LiveFlag::TableFastHash),
    ("lockfree_pools", LiveFlag::LockfreePools),
    ("shadow_fast_locks", LiveFlag::ShadowFastLocks),
    ("views_fast_key", LiveFlag::ViewsFastKey),
    ("pso_fast_wait", LiveFlag::PsoFastWait),
    ("drop_noop_refresh", LiveFlag::DropNoopRefresh),
    ("depth_twin_uav", LiveFlag::DepthTwinUav),
    ("cbv_dedup", LiveFlag::CbvDedup),
    ("mesh_multi_ei", LiveFlag::MeshMultiEi),
    ("frame_view_cache", LiveFlag::FrameViewCache),
    ("table_content_dedup", LiveFlag::TableContentDedup),
    ("exact_fence_wait", LiveFlag::ExactFenceWait),
];

/// Which v0.2.8 fps-wave default group a live flag belongs to.
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DefaultGroup {
    None,
    Cpu,
    Gpu,
}

#[cfg(windows)]
impl LiveFlag {
    /// Which v0.2.8 fps-wave default group this flag belongs to (`Cpu` = 28
    /// live CPU switches, `Gpu` = 5 live GPU switches, `None` = stays OFF by
    /// default).
    #[inline(always)]
    pub(crate) const fn default_group(self) -> DefaultGroup {
        match self {
            // Live CPU group (28 switches):
            Self::PageMapAside
            | Self::TakeUnlocked
            | Self::PortGuard
            | Self::WideWake
            | Self::PlaceApart
            | Self::PlaceLane
            | Self::RefreshBatch
            | Self::WatchWords
            | Self::GuardBatch
            | Self::HeapPassLite
            | Self::LazyLists
            | Self::PreludeOfflineBatch
            | Self::SimdCopyBack
            | Self::StateCache
            | Self::SubmitCoalesce
            | Self::ResetReuse
            | Self::KeepDedup
            | Self::ShadowMru
            | Self::EmuArena
            | Self::DescCopyBatch
            | Self::ParallelGather
            | Self::LockfreePools
            | Self::ShadowFastLocks
            | Self::ViewsFastKey
            | Self::PsoFastWait
            | Self::DropNoopRefresh
            | Self::DepthTwinUav
            | Self::CbvDedup => DefaultGroup::Cpu,
            // Live GPU group (5 switches):
            Self::PreciseBarriers
            | Self::IndirectBatch8
            | Self::PlacedMirror
            | Self::PoolTight
            | Self::PlacedTitle => DefaultGroup::Gpu,
            _ => DefaultGroup::None,
        }
    }

    /// Whether this flag is part of the v0.2.8 fps-wave default-ON pack.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) const fn default_on(self) -> bool {
        !matches!(self.default_group(), DefaultGroup::None)
    }

    /// The `VICTORY_*` environment variable controlling this flag (used for
    /// startup resolved-state reporting).
    pub(crate) const fn env_name(self) -> Option<&'static str> {
        Some(match self {
            Self::PageMapAside => "VICTORY_PAGE_MAP_ASIDE",
            Self::TakeUnlocked => "VICTORY_TAKE_UNLOCKED",
            Self::PortGuard => "VICTORY_PORT_GUARD",
            Self::WideWake => "VICTORY_WIDE_WAKE",
            Self::PlaceApart => "VICTORY_PLACE_APART",
            Self::PlaceLane => "VICTORY_PLACE_LANE",
            Self::RefreshBatch => "VICTORY_REFRESH_BATCH",
            Self::WatchWords => "VICTORY_WATCH_WORDS",
            Self::GuardBatch => "VICTORY_GUARD_BATCH",
            Self::HeapPassLite => "VICTORY_HEAP_PASS_LITE",
            Self::LazyLists => "VICTORY_LAZY_LISTS",
            Self::PreludeOfflineBatch => "VICTORY_PRELUDE_OFFLINE_BATCH",
            Self::SimdCopyBack => "VICTORY_SIMD_COPYBACK",
            Self::StateCache => "VICTORY_STATE_CACHE",
            Self::SubmitCoalesce => "VICTORY_SUBMIT_COALESCE",
            Self::ResetReuse => "VICTORY_RESET_REUSE",
            Self::KeepDedup => "VICTORY_KEEP_DEDUP",
            Self::ShadowMru => "VICTORY_SHADOW_MRU",
            Self::EmuArena => "VICTORY_EMU_ARENA",
            Self::DescCopyBatch => "VICTORY_DESC_COPY_BATCH",
            Self::ParallelGather => "VICTORY_PARALLEL_GATHER",
            Self::LockfreePools => "VICTORY_LOCKFREE_POOLS",
            Self::ShadowFastLocks => "VICTORY_SHADOW_FAST_LOCKS",
            Self::ViewsFastKey => "VICTORY_VIEWS_FAST_KEY",
            Self::PsoFastWait => "VICTORY_PSO_FAST_WAIT",
            Self::DropNoopRefresh => "VICTORY_DROP_NOOP_REFRESH",
            Self::DepthTwinUav => "VICTORY_DEPTH_TWIN_UAV",
            Self::CbvDedup => "VICTORY_CBV_DEDUP",
            Self::PreciseBarriers => "VICTORY_PRECISE_BARRIERS",
            Self::IndirectBatch8 => "VICTORY_INDIRECT_BATCH8",
            Self::PlacedMirror => "VICTORY_PLACED_MIRROR",
            Self::PoolTight => "VICTORY_POOL_TIGHT",
            Self::PlacedTitle => "VICTORY_PLACED_TITLE",
            _ => return None,
        })
    }
}

#[cfg(windows)]
static LIVE_FLAGS: [AtomicU8; LIVE_COUNT] = [const { AtomicU8::new(0) }; LIVE_COUNT];

/// Master & group live overrides in `skip.txt`:
/// `0` = unset (fall through to env), `1` = forced OFF (`=0`), `2` = forced ON (`=1`).
#[cfg(windows)]
static LIVE_FPS_WAVE: AtomicU8 = AtomicU8::new(0);
#[cfg(windows)]
static LIVE_FPS_WAVE_CPU: AtomicU8 = AtomicU8::new(0);
#[cfg(windows)]
static LIVE_FPS_WAVE_GPU: AtomicU8 = AtomicU8::new(0);
#[cfg(windows)]
static LIVE_FPS_WAVE_HOST: AtomicU8 = AtomicU8::new(0);

/// Live integer override for `VICTORY_LATE_WAIT_LISTS` (`@late_wait_lists=<N>`
/// in `skip.txt`; `0` = unset, fall back to env/default 256).
#[cfg(windows)]
static LIVE_LATE_WAIT_LISTS: AtomicUsize = AtomicUsize::new(0);

/// Cached `VICTORY_FPS_WAVE` master env check (default ON unless `"0"`).
#[cfg(windows)]
#[inline(always)]
fn fps_wave_env_on() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var_os("VICTORY_FPS_WAVE").is_none_or(|v| v != "0"))
}

/// Cached `VICTORY_FPS_WAVE_CPU` group env override (`None` = inherit master).
#[cfg(windows)]
#[inline(always)]
fn fps_wave_cpu_env() -> Option<bool> {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| env_override("VICTORY_FPS_WAVE_CPU"))
}

/// Cached `VICTORY_FPS_WAVE_GPU` group env override (`None` = inherit master).
#[cfg(windows)]
#[inline(always)]
fn fps_wave_gpu_env() -> Option<bool> {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| env_override("VICTORY_FPS_WAVE_GPU"))
}

/// Cached `VICTORY_FPS_WAVE_HOST` group env override (`None` = inherit master).
#[cfg(windows)]
#[inline(always)]
fn fps_wave_host_env() -> Option<bool> {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| env_override("VICTORY_FPS_WAVE_HOST"))
}

/// Whether the master fps-wave switch is currently ON (`@fps_wave` > `VICTORY_FPS_WAVE` > ON).
#[cfg(windows)]
#[inline(always)]
pub(crate) fn fps_wave_on() -> bool {
    match LIVE_FPS_WAVE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => fps_wave_env_on(),
    }
}

/// Resolved CPU group state (`@fps_wave_cpu` > `VICTORY_FPS_WAVE_CPU` > master).
#[cfg(windows)]
#[inline(always)]
pub(crate) fn fps_wave_cpu_on() -> bool {
    match LIVE_FPS_WAVE_CPU.load(Relaxed) {
        2 => true,
        1 => false,
        _ => fps_wave_cpu_env().unwrap_or_else(fps_wave_on),
    }
}

/// Resolved GPU group state (`@fps_wave_gpu` > `VICTORY_FPS_WAVE_GPU` > master).
#[cfg(windows)]
#[inline(always)]
pub(crate) fn fps_wave_gpu_on() -> bool {
    match LIVE_FPS_WAVE_GPU.load(Relaxed) {
        2 => true,
        1 => false,
        _ => fps_wave_gpu_env().unwrap_or_else(fps_wave_on),
    }
}

/// Resolved HOST group state (`@fps_wave_host` > `VICTORY_FPS_WAVE_HOST` > master).
#[cfg(windows)]
#[inline(always)]
pub(crate) fn fps_wave_host_on() -> bool {
    match LIVE_FPS_WAVE_HOST.load(Relaxed) {
        2 => true,
        1 => false,
        _ => fps_wave_host_env().unwrap_or_else(fps_wave_on),
    }
}

/// Parses `@<key>=0|1`, `@fps_wave=0|1`, `@fps_wave_cpu=0|1`,
/// `@fps_wave_gpu=0|1`, `@fps_wave_host=0|1`, and `@late_wait_lists=<N>` lines
/// from `VICTORY_SKIP_FILE` (`skip.txt`).
#[cfg(windows)]
pub(crate) fn read_live(text: &str) {
    let mut vals = [0u8; LIVE_COUNT];
    let mut fps_wave = 0u8;
    let mut fps_wave_cpu = 0u8;
    let mut fps_wave_gpu = 0u8;
    let mut fps_wave_host = 0u8;
    let mut late_lists = 0usize;
    for line in text.lines() {
        let Some(rest) = line.trim().strip_prefix('@') else { continue };
        let Some((k, v)) = rest.split_once('=') else { continue };
        let k = k.trim();
        let v = v.trim();
        if k.eq_ignore_ascii_case("late_wait_lists") {
            if let Ok(n) = v.parse::<usize>()
                && n > 0
            {
                late_lists = n.clamp(1, 4096);
            }
            continue;
        }
        let parsed = match v {
            "1" | "on" | "true" => 2u8,
            "0" | "off" | "false" => 1u8,
            _ => continue,
        };
        if k.eq_ignore_ascii_case("fps_wave") {
            fps_wave = parsed;
            continue;
        }
        if k.eq_ignore_ascii_case("fps_wave_cpu") {
            fps_wave_cpu = parsed;
            continue;
        }
        if k.eq_ignore_ascii_case("fps_wave_gpu") {
            fps_wave_gpu = parsed;
            continue;
        }
        if k.eq_ignore_ascii_case("fps_wave_host") {
            fps_wave_host = parsed;
            continue;
        }
        for &(key, flag) in &LIVE_KEYS {
            if k.eq_ignore_ascii_case(key) {
                vals[flag as usize] = parsed;
                break;
            }
        }
    }
    for (slot, val) in LIVE_FLAGS.iter().zip(vals) {
        slot.store(val, Relaxed);
    }
    let c_master = LIVE_FPS_WAVE.swap(fps_wave, Relaxed) != fps_wave;
    let c_cpu = LIVE_FPS_WAVE_CPU.swap(fps_wave_cpu, Relaxed) != fps_wave_cpu;
    let c_gpu = LIVE_FPS_WAVE_GPU.swap(fps_wave_gpu, Relaxed) != fps_wave_gpu;
    let c_host = LIVE_FPS_WAVE_HOST.swap(fps_wave_host, Relaxed) != fps_wave_host;
    if c_master || c_cpu || c_gpu || c_host {
        let yn = |b: bool| if b { "ON" } else { "OFF" };
        tracing::info!(
            "fps-wave live switches updated (skip.txt): master={} cpu={} gpu={} host={}",
            yn(fps_wave_on()),
            yn(fps_wave_cpu_on()),
            yn(fps_wave_gpu_on()),
            yn(fps_wave_host_on()),
        );
    }
    LIVE_LATE_WAIT_LISTS.store(late_lists, Relaxed);
}

/// Logs one startup line announcing the resolved v0.2.8 fps-wave master,
/// group (`VICTORY_FPS_WAVE_CPU`, `VICTORY_FPS_WAVE_GPU`,
/// `VICTORY_FPS_WAVE_HOST`), and per-switch state.
#[cfg(windows)]
pub(crate) fn log_startup_defaults() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // Peek at `VICTORY_SKIP_FILE` once so startup logging reflects any
        // initial `@fps_wave*` / `@<name>` overrides before `skips_read()` runs.
        if let Some(path) = std::env::var_os("VICTORY_SKIP_FILE").filter(|v| !v.is_empty())
            && let Ok(text) = std::fs::read_to_string(path)
        {
            read_live(&text);
        }
        let yn = |b: bool| if b { "ON" } else { "OFF" };
        let master = fps_wave_on();
        let cpu_g = fps_wave_cpu_on();
        let gpu_g = fps_wave_gpu_on();
        let host_g = fps_wave_host_on();

        let mut cpu_on = Vec::new();
        let mut cpu_off = Vec::new();
        let mut gpu_on = Vec::new();
        let mut gpu_off = Vec::new();
        for &(key, flag) in &LIVE_KEYS {
            let group = flag.default_group();
            if group == DefaultGroup::None {
                continue;
            }
            let env_ov = flag.env_name().and_then(|env| {
                if flag == LiveFlag::PortGuard {
                    std::env::var(env).ok().map(|v| v.trim() == "1")
                } else {
                    env_override(env)
                }
            });
            let active = resolve_live(flag, env_ov);
            match (group, active) {
                (DefaultGroup::Cpu, true) => cpu_on.push(key),
                (DefaultGroup::Cpu, false) => cpu_off.push(key),
                (DefaultGroup::Gpu, true) => gpu_on.push(key),
                (DefaultGroup::Gpu, false) => gpu_off.push(key),
                _ => {}
            }
        }
        let host_vars = ["VICTORY_PATCH_SSE4A", "VICTORY_UNWATCHED_CPU", "VICTORY_FLIGHT_DEDUP"];
        let mut host_on = Vec::new();
        let mut host_off = Vec::new();
        for &env in &host_vars {
            let active = match env_override(env) {
                Some(on) => on,
                None => host_g,
            };
            if active {
                host_on.push(env);
            } else {
                host_off.push(env);
            }
        }
        let total_on = cpu_on.len() + gpu_on.len() + host_on.len();
        let cpu_tot = cpu_on.len() + cpu_off.len();
        let gpu_tot = gpu_on.len() + gpu_off.len();
        let host_tot = host_on.len() + host_off.len();
        if total_on > 0 {
            let mut off_note = String::new();
            if !cpu_off.is_empty() && cpu_g {
                off_note.push_str(&format!(", cpu_off=[{}]", cpu_off.join(", ")));
            }
            if !gpu_off.is_empty() && gpu_g {
                off_note.push_str(&format!(", gpu_off=[{}]", gpu_off.join(", ")));
            }
            if !host_off.is_empty() && host_g {
                off_note.push_str(&format!(", host_off=[{}]", host_off.join(", ")));
            }
            tracing::info!(
                "fps-wave defaults ON (VICTORY_FPS_WAVE=0 to turn off): master={} cpu={} ({}/{}) gpu={} ({}/{}) host={} ({}/{}){} | cpu=[{}], gpu=[{}], host=[{}]",
                yn(master),
                yn(cpu_g),
                cpu_on.len(),
                cpu_tot,
                yn(gpu_g),
                gpu_on.len(),
                gpu_tot,
                yn(host_g),
                host_on.len(),
                host_tot,
                off_note,
                cpu_on.join(", "),
                gpu_on.join(", "),
                host_on.join(", "),
            );
        } else {
            tracing::info!(
                "fps-wave defaults OFF (VICTORY_FPS_WAVE=0 / @fps_wave=0): master={} cpu={} (0/{}) gpu={} (0/{}) host={} (0/{}) — v0.2.7 defaults active",
                yn(master),
                yn(cpu_g),
                cpu_tot,
                yn(gpu_g),
                gpu_tot,
                yn(host_g),
                host_tot,
            );
        }
    });
}

/// Live `@late_wait_lists=<N>` override if set (> 0), else `None`.
#[cfg(windows)]
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn live_late_wait_lists() -> Option<usize> {
    let n = LIVE_LATE_WAIT_LISTS.load(Relaxed);
    (n > 0).then_some(n)
}

/// Fast-path live switch check. If `@<key>` is set in `skip.txt`, that value
/// wins immediately; otherwise returns `env_default`.
#[cfg(windows)]
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn live_or(flag: LiveFlag, env_default: bool) -> bool {
    match LIVE_FLAGS[flag as usize].load(Relaxed) {
        2 => true,
        1 => false,
        _ => env_default,
    }
}

/// Full live switch resolution with precedence:
/// 1. Explicit per-flag `@<key>=0|1` in `skip.txt`
/// 2. Explicit per-flag `VICTORY_<ENV>=0|1` env var (`Some(bool)`)
/// 3. Group switch (`@fps_wave_cpu|gpu` > `VICTORY_FPS_WAVE_CPU|GPU`)
/// 4. Master switch (`@fps_wave` > `VICTORY_FPS_WAVE`)
/// 5. Built-in default (`true` for v0.2.8 pack flags, `false` for all others).
#[cfg(windows)]
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn resolve_live(flag: LiveFlag, env_ov: Option<bool>) -> bool {
    match LIVE_FLAGS[flag as usize].load(Relaxed) {
        2 => true,
        1 => false,
        _ => match env_ov {
            Some(on) => on,
            None => match flag.default_group() {
                DefaultGroup::Cpu => fps_wave_cpu_on(),
                DefaultGroup::Gpu => fps_wave_gpu_on(),
                DefaultGroup::None => false,
            },
        },
    }
}

/// Live-overridable switch: checks `@<key>` in `skip.txt`, then cached
/// `VICTORY_<ENV>` env var, then group switch (`VICTORY_FPS_WAVE_CPU|GPU`),
/// then master switch (`VICTORY_FPS_WAVE`), then built-in default.
#[cfg(windows)]
#[macro_export]
#[doc(hidden)]
macro_rules! live_off {
    ($flag:expr, $env:literal) => {{
        static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let env_ov = *ENV.get_or_init(|| $crate::switch::env_override($env));
        $crate::switch::resolve_live($flag, env_ov)
    }};
}

/// A switch that is on unless its variable is `0`, read once; with
/// `VICTORY_AB` naming it (diagnostics builds, `crate::ab`), on and off while
/// the title runs.
#[cfg(windows)]
#[macro_export]
#[doc(hidden)]
macro_rules! toggled {
    ($name:literal) => {{
        #[cfg(feature = "diagnostics")]
        {
            static BIT: std::sync::OnceLock<Result<bool, u32>> = std::sync::OnceLock::new();
            match BIT.get_or_init(|| match $crate::ab::bit($name) {
                Some(bit) => Err(bit),
                None => Ok(std::env::var_os($name).is_none_or(|v| v != "0")),
            }) {
                Ok(on) => *on,
                Err(bit) => $crate::ab::on(*bit),
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var_os($name).is_none_or(|v| v != "0"))
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::value_is_on;
    use std::ffi::OsStr;

    #[test]
    fn unset_is_off() {
        assert!(!value_is_on(None));
    }

    #[test]
    fn zero_is_off() {
        assert!(!value_is_on(Some(OsStr::new("0"))));
    }

    #[test]
    fn one_is_on() {
        assert!(value_is_on(Some(OsStr::new("1"))));
    }

    #[test]
    fn other_values_keep_their_old_meaning() {
        // Documented as `=1`; anything else that was on before stays on: only `0` is new.
        for value in ["", "true", "yes", "2", "00", " 0", "0 "] {
            assert!(value_is_on(Some(OsStr::new(value))), "{value:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn live_flags_parse_and_override() {
        use super::{DefaultGroup, LIVE_KEYS, LiveFlag, fps_wave_host_on, live_or, read_live, resolve_live};

        // Verify exact v0.2.8 defaults pack membership (28 CPU + 5 GPU = 33).
        let cpu_count = LIVE_KEYS
            .iter()
            .filter(|&&(_, f)| f.default_group() == DefaultGroup::Cpu)
            .count();
        let gpu_count = LIVE_KEYS
            .iter()
            .filter(|&&(_, f)| f.default_group() == DefaultGroup::Gpu)
            .count();
        assert_eq!(cpu_count, 28);
        assert_eq!(gpu_count, 5);
        for &(_, flag) in &LIVE_KEYS {
            if flag.default_on() {
                assert!(flag.env_name().is_some(), "{flag:?} missing env_name()");
            }
        }
        for stay_off in [
            LiveFlag::MeshPacked,
            LiveFlag::MeshMultiEi,
            LiveFlag::HelperPriority,
            LiveFlag::PortAllHeaps,
            LiveFlag::FrameViewCache,
            LiveFlag::TableContentDedup,
            LiveFlag::ExactFenceWait,
        ] {
            assert!(!stay_off.default_on(), "{stay_off:?} must stay default OFF");
        }

        // Legacy live_or behavior + per-flag overrides.
        read_live(
            "@watch_words=1\n@placed_mirror=0\n@lockfree_pools=1\n@shadow_fast_locks=1\n@views_fast_key=1\n@pso_fast_wait=1\n@drop_noop_refresh=1\n@depth_twin_uav=1\n",
        );
        assert!(live_or(LiveFlag::WatchWords, false));
        assert!(!live_or(LiveFlag::PlacedMirror, true));
        assert!(!live_or(LiveFlag::TakeUnlocked, false));
        assert!(live_or(LiveFlag::LockfreePools, false));
        assert!(live_or(LiveFlag::ShadowFastLocks, false));
        assert!(live_or(LiveFlag::ViewsFastKey, false));
        assert!(live_or(LiveFlag::PsoFastWait, false));
        assert!(live_or(LiveFlag::DropNoopRefresh, false));
        assert!(live_or(LiveFlag::DepthTwinUav, false));

        // Master OFF + CPU group ON + per-flag override on GPU & CPU:
        // Precedence: single > group > master > built-in default.
        read_live("@fps_wave=0\n@fps_wave_cpu=1\n@cbv_dedup=0\n@precise_barriers=1\n");
        assert!(resolve_live(LiveFlag::WatchWords, None)); // CPU group ON beats master OFF
        assert!(!resolve_live(LiveFlag::CbvDedup, None)); // single @cbv_dedup=0 beats CPU group ON
        assert!(!resolve_live(LiveFlag::TakeUnlocked, Some(false))); // single env=0 beats CPU group ON
        assert!(!resolve_live(LiveFlag::PoolTight, None)); // GPU inherits master OFF
        assert!(resolve_live(LiveFlag::PreciseBarriers, None)); // single @precise_barriers=1 beats GPU/master OFF
        assert!(resolve_live(LiveFlag::PlacedMirror, Some(true))); // single env=1 beats GPU/master OFF
        assert!(!fps_wave_host_on()); // HOST inherits master OFF
        assert!(!resolve_live(LiveFlag::MeshPacked, None)); // non-default stays OFF

        // Master ON + GPU group OFF + HOST group OFF:
        read_live("@fps_wave=1\n@fps_wave_gpu=0\n@fps_wave_host=0\n");
        assert!(resolve_live(LiveFlag::WatchWords, None));
        assert!(resolve_live(LiveFlag::CbvDedup, None));
        assert!(!resolve_live(LiveFlag::PreciseBarriers, None));
        assert!(!resolve_live(LiveFlag::PoolTight, None));
        assert!(!fps_wave_host_on());
        assert!(!resolve_live(LiveFlag::FrameViewCache, None));
        assert!(!resolve_live(LiveFlag::TableContentDedup, None));

        // Master OFF + HOST group ON:
        read_live("@fps_wave=0\n@fps_wave_host=1\n");
        assert!(fps_wave_host_on());
        assert!(!resolve_live(LiveFlag::WatchWords, None));
        assert!(!resolve_live(LiveFlag::PreciseBarriers, None));

        // Reset clean state.
        read_live("");
        assert!(!live_or(LiveFlag::WatchWords, false));
        assert!(!live_or(LiveFlag::LockfreePools, false));
        assert!(!live_or(LiveFlag::PsoFastWait, false));
    }
}
