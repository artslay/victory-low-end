//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

/// Maximum number of concurrent CS->GFX emulated mesh slots in the Polaris
/// batch ring (`VICTORY_MESH_BATCH`, default 8, clamped `1..=16`).
pub(crate) const MESH_EMU_MAX_SLOTS: usize = 16;

/// Number of emulated indirect mesh draws batched together (CS0..CSn -> 1
/// batched UAV->SRV barrier -> GFX0..GFXn) before flushing (`VICTORY_MESH_BATCH`,
/// default 8; set `1` to disable batching and allocate a single 32 MiB slot).
pub(crate) fn mesh_batch_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_MESH_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(1, MESH_EMU_MAX_SLOTS)
    })
}

/// Bytes of one emulated mesh slot: `VICTORY_MESH_SLOT_MB=<8..64>` (default
/// 8, or 32 where there is one slot). A draw's groups past what its slot
/// holds are dropped without a word: whole models vanish where the count of
/// the groups a draw asks for goes over it and back (container stacks in
/// the port, 2026-11-29: up to 1,248 asked for in a frame line, about 170 to
/// 340 fit).
fn mesh_slot_bytes(slots: usize) -> u64 {
    static MB: OnceLock<Option<u64>> = OnceLock::new();
    let set = *MB.get_or_init(|| std::env::var("VICTORY_MESH_SLOT_MB").ok()?.trim().parse::<u64>().ok());
    match set {
        Some(mb) => mb.clamp(8, 64) << 20,
        None if slots <= 1 => 32 << 20,
        None => 8 << 20,
    }
}

/// One line a second of what holds the card's memory (`VRAM census`), for
/// small cards: the budget and use the system reports, the title textures'
/// host copies (alive, bytes, let go as idle since the start), the texture
/// pool's blocks and what of them textures hold, textures taken level by
/// level (tiles given, their heaps), render targets and twins, card copies
/// of title buffers, and whether new textures have room.
#[cfg(windows)]
fn vram_census() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(host) = host() else {
        return;
    };
    let mb = |b: u64| b >> 20;
    let [budget, used, shared_budget, shared] = host.video_memory().unwrap_or_default();
    let k = |i: usize| crate::resource::KINDS[i].load(Relaxed);
    let all_tex = crate::resource::HOST_TEXTURES[1].load(Relaxed);
    let pool_blocks = crate::pool::memory()[0] << 20;
    let pool_free = crate::pool::texture_room();
    let t = |i: usize| crate::tiles::STATS[i].load(Relaxed);
    let [buf, bvh] = crate::shadow::vram_breakdown();
    let over_line = crate::resource::over_vram_line(budget, used, crate::resource::vram_margin_bytes());
    let mem = Some([budget, used, shared_budget, shared]);
    tracing::info!(
        "VRAM census: budget {} MB, in use {} MB (shared {} MB, over the line by {} MB); title textures {} alive {} MB ({} let go as idle so far, {} MB; {} made again); \
         texture pool {} MB in blocks, {} MB free in them; level by level {} textures, {} MB given of {} MB in heaps (whole {} MB); \
         host textures in all {} {} MB (targets and twins {} MB); card buffer copies {} MB, by address {} MB; \
         room for new textures {} (dedicated {})",
        mb(budget),
        mb(used),
        mb(shared),
        mb(over_line),
        k(0),
        mb(k(1)),
        k(2),
        mb(k(3)),
        k(4),
        mb(pool_blocks),
        mb(pool_free),
        t(0),
        mb(t(2)),
        mb(t(3)),
        mb(t(1)),
        crate::resource::HOST_TEXTURES[0].load(Relaxed),
        mb(all_tex),
        mb(all_tex.saturating_sub(k(1))),
        mb(buf),
        mb(bvh),
        // (With the shared budget: 0 there always said no, L0 overflow or not.)
        crate::resource::room(mem),
        crate::resource::dedicated_room(mem),
    );
    if crate::ledger::on() {
        crate::ledger::log(used);
    }
}

/// The most of the card's memory taken as this process's budget, in bytes,
/// whatever the system gives (`VICTORY_VRAM_BUDGET_MB=<n>`, 2048 at least;
/// not given: the system's budget). Textures, card copies of title buffers
/// and the room kept for render targets are sized from the budget, so a
/// smaller one keeps a 4 GB card from filling to the point where the system
/// moves its memory into the PC's; on a bigger card it stands in for a small
/// one in tests. (From readmet3xt-lab/foxhound, GPL-3.0-or-later.)
pub(crate) fn vram_budget_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let mb = std::env::var("VICTORY_VRAM_BUDGET_MB").ok()?.trim().parse::<u64>().ok()?;
        let mb = mb.max(2048);
        tracing::info!(mb, "the card's memory: no more than this is taken as the budget (VICTORY_VRAM_BUDGET_MB)");
        Some(mb << 20)
    })
}

/// Bytes of one emulated mesh slot: `VICTORY_MESH_SLOT_MB=<8..64>` (default
/// 8, or 32 where there is one slot). A draw's groups past what its slot
/// holds are dropped without a word: whole models vanish where the count of
/// the groups a draw asks for goes over it and back (container stacks in
/// the port, 2026-11-29: up to 1,248 asked for in a frame line, about 170 to
/// 340 fit).
fn mesh_slot_bytes(slots: usize) -> u64 {
    static MB: OnceLock<Option<u64>> = OnceLock::new();
    let set = *MB.get_or_init(|| std::env::var("VICTORY_MESH_SLOT_MB").ok()?.trim().parse::<u64>().ok());
pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// Shader-visible heaps of one slot, bound where a list sets no view or
    /// no sampler heap ([`fallback_heaps`]).
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
    mesh_emu: OnceLock<Option<MeshEmuBuffers>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<std::collections::VecDeque<(u64, Retired)>> = Mutex::new(std::collections::VecDeque::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
#[allow(dead_code)]
enum Retired {
    Any(Box<dyn std::any::Any>),
    /// What a descriptor slot showed: 20,000 a frame, without a box each.
    Resource(ID3D12Resource),
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25. For what is noted tens of thousands of
/// times a frame and read in tenths of a second.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((coarse_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// How long host copies of textures the title fills must have been idle to
/// be let go, in milliseconds, and how many bytes of them go at most (the
/// longest idle first): none but those of ten minutes while what is in use
/// of the card (`used`: without what our own blocks have free, with what is
/// kept free for others) is under 88 % of its budget, else enough to come
/// down to 85 %. `VICTORY_TEXTURE_KEEP=0`: [`vram_idle_ms`]' older rule,
/// all that are idle; `=1`: that rule with its two longer times.
///
/// (By those times everything idle for 2.5 s went from 75 % of the budget
/// on: 61,000 of them in the first 300 s of session play-1125-0203, at 78 to
/// 80 %, of which 13,000 were made and uploaded again.)
pub(crate) fn vram_keep(budget: u64, used: u64) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 1_500;
    if budget == 0 {
        return (IDLE_MS, u64::MAX);
    }
    let share = |percent: u64| budget / 100 * percent;
    if used < share(88) {
        (KEPT_MS, u64::MAX)
    } else if used < share(95) {
        (IDLE_MS, used - share(85))
    } else {
        (SHORT_MS, used - share(85))
    }
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
///
/// With room on the card nothing has to go: in session play-1125-0127 88,000
/// of them (31 GB) went after 5 s with 7 GB of the card free, and 24,700
/// (12 GB) had to be made and uploaded again.
/// `VICTORY_TEXTURE_KEEP=0`: 5 s there too, as before.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_KEEP").is_none_or(|v| v != "0"));
    vram_idle_for(video_memory, keep)
}

fn vram_idle_for(video_memory: Option<[u64; 4]>, keep: bool) -> u64 {
    const KEPT_MS: u64 = 600_000;
    const LONG_MS: u64 = 30_000;
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else if !keep {
        NORMAL_MS
    } else if used_pct >= 68 {
        LONG_MS
    } else {
        KEPT_MS
    }
}

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `VICTORY_WAIT_RESIDENT=0`: as before). A heap or
/// resource of the default kind is resident once it is made, but its
/// mapping into the card's address space is work of the system's that runs
/// later: only lists sent after it wait for it. Lists sent before run on,
/// and read our descriptor heaps as they are: a slot that shows a texture
/// in a new block is a page fault for them until the block is mapped. The
/// device losses of the night of 2026-11-25 were that (run n08: the fault
/// lay in a texture made in the same tenth of a second, in a new block).
fn wait_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0"))
}

/// The flag memory is made with that [`resident`] waits for.
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() { D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT } else { D3D12_HEAP_FLAG_NONE }
}

/// Whether `Host::upload_buffer` and `HostList::upload` staging buffers are
/// created resident directly (`D3D12_HEAP_FLAG_NONE`) without the
/// `CREATE_NOT_RESIDENT` + `MakeResident()` kernel stall
/// (`VICTORY_UPLOAD_RESIDENT=1`; off by default).
fn upload_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_UPLOAD_RESIDENT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("upload and list staging buffers created resident directly (VICTORY_UPLOAD_RESIDENT=1)");
        }
        on
    })
}

/// A queue of its own that new memory is waited for with ([`mapped`]).
struct Aside {
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    event: windows::Win32::Foundation::HANDLE,
    value: u64,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}
// SAFETY: D3D12 objects are free-threaded, the event is waited on by one
// thread at a time (the lock).
unsafe impl Send for Aside {}

/// New memory of the card is mapped into its address space when this
/// returns: a copy of a few bytes is sent to a queue of ours after the
/// memory was made, which the system starts only when all mappings asked
/// for so far are done, and waited for. (`MakeResident` came back before
/// that: run n11 was lost as n08 was with it alone.) Best done off a hot
/// path: a tenth of a millisecond to some.
pub(crate) fn mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    static ASIDE: Mutex<Option<Aside>> = Mutex::new(None);
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let mut aside = ASIDE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain object creation; the objects the list names are kept.
    unsafe {
        if aside.is_none() {
            let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )?;
                made.ok_or_else(windows::core::Error::empty)
            };
            let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.CopyBufferRegion(&to, 0, &from, 0, 16);
            list.Close()?;
            *aside = Some(Aside {
                queue,
                list: list.cast()?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: CreateEventW(None, false, false, None)?,
                value: 0,
                _keep: (allocator, [from, to]),
            });
        }
        let Some(a) = aside.as_mut() else { return Ok(()) };
        a.queue.ExecuteCommandLists(&[Some(a.list.clone())]);
        a.value += 1;
        a.queue.Signal(&a.fence, a.value)?;
        if a.fence.GetCompletedValue() < a.value {
            a.fence.SetEventOnCompletion(a.value, a.event)?;
            WaitForSingleObject(a.event, INFINITE);
        }
    }
    let us = started.elapsed().as_micros() as u64;
    CHURN_US[CHURN_AT.with(|at| at.get()[1])].fetch_add(us, Ordering::Relaxed);
    MAPPED[0].fetch_add(1, Ordering::Relaxed);
    MAPPED[1].fetch_add(us, Ordering::Relaxed);
    MAPPED[2].fetch_max(us, Ordering::Relaxed);
    let n = MAPPED[0].load(Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        tracing::info!(
            "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    Ok(())
}

/// Maximum wave lane count reported by the host GPU (`D3D12_OPTIONS1::WaveLaneCountMax`).
/// 32 on NVIDIA, 64 on AMD.
static HOST_MAX_WAVE: AtomicU32 = AtomicU32::new(0);

/// Whether the host GPU has a max wave size of 32 (NVIDIA).
#[inline]
pub(crate) fn is_wave32_host() -> bool {
    HOST_MAX_WAVE.load(Ordering::Relaxed) == 32
}

/// Times, microseconds and the longest of [`mapped`].
static MAPPED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The residency priority `VICTORY_RESIDENCY_PRIORITY=1` (off otherwise, all
/// of it normal) gives a resource: high for committed render targets, depth
/// and unordered access in the card's own memory. Past its budget Windows
/// pages the card's memory, and with every priority normal it pages what
/// every frame reads and writes again. Port of VIctory-NVIDIA 7db15942b; off
/// unless asked as a tester with 16 GB of RAM saw the device removed.
fn residency_priority(flags: D3D12_RESOURCE_FLAGS, kind: D3D12_HEAP_TYPE) -> Option<D3D12_RESIDENCY_PRIORITY> {
    let written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
        | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    (kind == D3D12_HEAP_TYPE_DEFAULT && (flags & written).0 != 0).then_some(D3D12_RESIDENCY_PRIORITY_HIGH)
}

/// Gives new memory its priority ([`residency_priority`]). A hint only:
/// failures are counted and change nothing.
fn prioritise(device: &ID3D12Device, object: &impl Interface) {
    static ON: OnceLock<bool> = OnceLock::new();
    static COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_RESIDENCY_PRIORITY").is_some_and(|v| v == "1")) {
        return;
    }
    let Ok(resource) = object.cast::<ID3D12Resource>() else { return };
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: a live resource; fails for reserved ones.
    if unsafe { resource.GetHeapProperties(Some(&mut heap), None) }.is_err() {
        return;
    }
    // SAFETY: a live resource.
    let flags = unsafe { resource.GetDesc() }.Flags;
    let Some(priority) = residency_priority(flags, heap.Type) else { return };
    let (Ok(device1), Ok(pageable)) = (device.cast::<ID3D12Device1>(), resource.cast::<ID3D12Pageable>()) else {
        return;
    };
    // SAFETY: one live object and one priority.
    let set = unsafe { device1.SetResidencyPriority(1, [Some(pageable)].as_ptr(), &priority) };
    let n = COUNTS[usize::from(set.is_err())].fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(1000) {
        let [given, refused] = [0, 1].map(|i| COUNTS[i].load(Ordering::Relaxed));
        tracing::info!(given, refused, "high residency priority for what the card writes (VICTORY_RESIDENCY_PRIORITY=1)");
    }
}

/// New memory (made with [`not_resident`]) is resident when this returns.
pub(crate) fn resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    let kind = churn(object);
    prioritise(device, object);
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let object: ID3D12Pageable = object.cast()?;
    // SAFETY: a live heap or resource of the device's.
    let made = unsafe { device.MakeResident(&[Some(object)]) };
    let us = started.elapsed().as_micros() as u64;
    CHURN_US[kind].fetch_add(us, Ordering::Relaxed);
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    made
}

/// Times, microseconds and the longest of [`resident`].
static RESIDENT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Memory made since the last [`churn_line`], by kind ([`CHURN_KINDS`]) and
/// making thread (the names in [`CHURN_NAMES`], the last for all others),
/// and what [`resident`] and [`mapped`] waited for each kind (microseconds).
/// All of it is made through [`resident`]: one place counts it all.
static CHURN: [[std::sync::atomic::AtomicU64; CHURN_THREADS]; CHURN_KINDS.len()] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; CHURN_THREADS] }; CHURN_KINDS.len()];
static CHURN_US: [std::sync::atomic::AtomicU64; CHURN_KINDS.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; CHURN_KINDS.len()];
const CHURN_KINDS: [&str; 7] = [
    "upload buffers",
    "write-back upload buffers",
    "shared buffers",
    "card buffers the CPU maps",
    "card buffers",
    "blocks of textures",
    "host textures",
];
const CHURN_THREADS: usize = 12;
static CHURN_NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());
thread_local! {
    /// The thread's place in [`CHURN`] (`usize::MAX`: not looked up yet) and
    /// the kind it made last, which the [`mapped`] after it waits for.
    static CHURN_AT: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([usize::MAX, 0]) };
}
/// What [`retire`] was given since the last [`churn_line`]: descriptor
/// slots' old resources, host copies of title memory, host textures (and
/// anything else); then the objects [`bury`] dropped; then the slots' old
/// resources whose slot was made null, and the resources [`retire_resource`]
/// found already waiting ([`retire_once`]).
pub(crate) static RETIRED_KINDS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Counts new memory in [`CHURN`] and returns its kind.
fn churn(object: &impl Interface) -> usize {
    let kind = match object.cast::<ID3D12Resource>() {
        // Only blocks of textures are made as heaps.
        Err(_) => 5,
        // SAFETY: plain queries of a live resource.
        Ok(r) => unsafe {
            let desc = r.GetDesc();
            let mut heap = D3D12_HEAP_PROPERTIES::default();
            if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
                6
            } else if r.GetHeapProperties(Some(&raw mut heap), None).is_err() {
                4
            } else {
                match heap.Type {
                    D3D12_HEAP_TYPE_UPLOAD => 0,
                    D3D12_HEAP_TYPE_CUSTOM if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) => 2,
                    D3D12_HEAP_TYPE_CUSTOM => 1,
                    D3D12_HEAP_TYPE_GPU_UPLOAD => 3,
                    _ => 4,
                }
            }
        },
    };
    let slot = CHURN_AT.with(|at| {
        let [mut slot, _] = at.get();
        if slot == usize::MAX {
            let name = std::thread::current().name().map_or_else(|| format!("thread {}", thread_id()), str::to_owned);
            let mut names = CHURN_NAMES.lock().unwrap_or_else(|e| e.into_inner());
            slot = names.iter().position(|n| *n == name).unwrap_or_else(|| {
                if names.len() < CHURN_THREADS - 1 {
                    names.push(name);
                    names.len() - 1
                } else {
                    CHURN_THREADS - 1
                }
            });
        }
        at.set([slot, kind]);
        slot
    });
    CHURN[kind][slot].fetch_add(1, Ordering::Relaxed);
    kind
}

/// Says per frame, since the last time, the memory made by kind with the
/// threads that made it and the waits for it, and what was let go: whether
/// one kind is made and buried again every frame.
fn churn_line() {
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::frame::current();
    let frames = now.saturating_sub(LAST.swap(now, Ordering::Relaxed)).max(1) as f64;
    let names = CHURN_NAMES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut made = Vec::new();
    for (kind, what) in CHURN_KINDS.iter().enumerate() {
        let by: Vec<u64> = CHURN[kind].iter().map(|n| n.swap(0, Ordering::Relaxed)).collect();
        let us = CHURN_US[kind].swap(0, Ordering::Relaxed);
        let all: u64 = by.iter().sum();
        if all == 0 {
            continue;
        }
        let threads: Vec<String> = by
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(i, &n)| format!("{} {:.1}", names.get(i).map_or("others", String::as_str), n as f64 / frames))
            .collect();
        made.push(format!(
            "{what} {:.1}, {:.1} ms waited ({})",
            all as f64 / frames,
            us as f64 / 1e3 / frames,
            threads.join(", ")
        ));
    }
    let [slots, copies, textures, buried, nulled, once] =
        [0, 1, 2, 3, 4, 5].map(|i| RETIRED_KINDS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let [held_made, held_taken, held_freed] = [0, 1, 2].map(|i| HELD_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let held_kept = HELD_SPARE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|s| s.bytes).sum::<u64>() >> 20;
    let [backs_made, backs_reused] = [0, 1].map(|i| READ_BACK_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let [unlocked_made, unlocked_found] =
        [0, 1].map(|i| crate::shadow::MADE_UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "memory made per frame ({frames:.0} frames, VICTORY_WAIT_RESIDENT=0: not waited for): {}; let go per frame: \
         {slots:.1} old resources of descriptor slots ({nulled:.1} of slots made null, {once:.1} already waiting and let go at once), {copies:.1} host copies of title memory, {textures:.1} host \
         textures and others; {buried:.1} dropped after their submissions; lists' uploads and big scratch \
         (VICTORY_BUFFER_POOL): {held_made:.1} made, {held_taken:.1} taken from those kept, {held_freed:.1} let go, \
         {held_kept} MB kept; read-back buffers (VICTORY_READBACK_POOL) {backs_made:.1} made, {backs_reused:.1} reused; \
         title buffer copies made outside the map's lock {unlocked_made:.1}, found made by another thread meanwhile \
         {unlocked_found:.1} (VICTORY_SHADOW_MAKE_UNLOCKED)",
        if made.is_empty() { "none".to_owned() } else { made.join("; ") }
    );
}

/// Whether memory the card was given stays with it while there is room (on
/// by default; `VICTORY_KEEP_FREED=0`: it is given back as before). A shader
/// that reads past a view (a raw load through a typed, structured or
/// constant buffer view has no end on AMD: `indirect::tests::raw_loads_past_views`)
/// or through a slot that shows wrong data reads whatever lies there, and
/// nothing happens; where memory was given back it is a page fault, and the
/// device is lost. Both losses of 2026-11-25 were reads in memory given back
/// seconds before (a block of textures; a list's scratch and a window of
/// title memory). Kept are: empty blocks of textures ([`crate::pool`]) below
/// 85 % of the card's budget, windows of title memory and staging buffers
/// for five minutes with 12 GiB of the PC's memory free, and 1 GiB of
/// scratch chunks.
pub(crate) fn keep_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_FREED").is_none_or(|v| v != "0"))
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
/// With plenty of it five minutes ([`keep_freed`]).
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    ram_idle_for(avail_phys, keep_freed())
}

fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const KEPT_MS: u64 = 300_000;
    if keep && avail_phys.is_some_and(|avail| avail >= 12 * GIB) {
        return KEPT_MS;
    }
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `VICTORY_SWEEP=0` keeps everything, as before.
fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    crate::pool::room(host().and_then(|h| h.video_memory()));
    crate::pipeline::trim_library();
    crate::shadow::let_go_idle();
    crate::texture::let_go_idle();
    crate::resource::let_go_idle();
    crate::resource::compact();
    crate::descriptor::host::bump_view_cache_epoch();
}

/// The number of the newest submission begun, and of the newest of which all
/// before it have finished too.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// Approximate count of objects waiting in `RETIRED` across all shards so
/// async `bury()` can fall back to synchronous draining if a burst piles up.
static RETIRED_PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    // (Those the title made and the host has not begun get the next numbers.)
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    RETIRED_KINDS[if std::any::type_name::<T>().contains("shadow::") { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((started, Retired::Any(Box::new(object))));
}

/// [`retire`] for a resource.
pub(crate) fn retire_resource(object: ID3D12Resource) {
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    RETIRED_KINDS[0].fetch_add(1, Ordering::Relaxed);
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    let started = if retire_once() { started.next_multiple_of(RETIRE_ROUND) } else { started };
    if retire_once() && RETIRED_BY.with_borrow_mut(|by| already_waiting(by, object.as_raw() as usize, started)) {
        RETIRED_KINDS[5].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push_back((started, Retired::Resource(object)));
}

/// Whether a resource this thread retired already, for as late a submission,
/// is let go at once instead of waiting again: the entry waiting keeps it
/// alive as long (or [`bury`] dropped it, and then it is due anyway, so an
/// address used again is safe too). On by default: descriptor slots retire
/// their old resource at every draw's slot (~82,000 a frame, the same
/// textures and scratch chunks over and over), each a lock and a release on
/// the relay. Submission numbers are rounded up to [`RETIRE_ROUND`] for it.
/// `VICTORY_RETIRE_ONCE=0`: each waits, as before.
fn retire_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RETIRE_ONCE").is_none_or(|v| v != "0"))
}

/// Submissions a retired resource may wait longer than it has to with
/// [`retire_once`] (~90 a frame, past the 64 of [`bury_lag`]), so that most
/// of a frame's retirements of it find one waiting.
const RETIRE_ROUND: u64 = 8;

/// Whether the object at `at` is in `by` waiting for `started` or later;
/// if not, it is from now on.
fn already_waiting(by: &mut [(usize, u64)], at: usize, started: u64) -> bool {
    let entry = &mut by[(at >> 4 ^ at >> 14) % by.len()];
    let waits = entry.0 == at && entry.1 >= started;
    if !waits {
        *entry = (at, started);
    }
    waits
}

thread_local! {
    /// The resources this thread retired lately, by address, with the
    /// submission they wait for ([`retire_once`]).
    static RETIRED_BY: std::cell::RefCell<[(usize, u64); 512]> = const { std::cell::RefCell::new([(0, 0); 512]) };
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, about two frames: the device
/// losses of the night of 2026-11-25 were page faults in memory nothing of
/// ours named any more, at no command in particular. Objects let go while
/// nothing runs wait as well: lists recorded and not yet sent may name
/// them. What a host list that ran sent ahead held waits the same
/// ([`land`]). `VICTORY_BURY_LAG=0`: not.
pub(crate) fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| std::env::var("VICTORY_BURY_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(64))
}

/// Whether retired D3D12 resources are dropped asynchronously on a bounded
/// background reaper thread (`VICTORY_BURY_ASYNC=1`; off by default so main
/// drops synchronously on landing). When enabled, wakes `victory-bury` every
/// ~16 ms and still drains synchronously immediately on `critical_commit()`
/// or when > 256 objects are pending.
fn bury_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BURY_ASYNC").is_some_and(|v| v == "1");
        if on {
            tracing::info!("bounded async bury reaper active (VICTORY_BURY_ASYNC=1)");
        }
        on
    })
}

fn bury_now(finished: u64) {
    let finished = finished.saturating_sub(bury_lag());
    let mut done: Vec<(u64, Retired)> = Vec::new();
    for part in &RETIRED {
        let mut retired = part.lock().unwrap_or_else(|e| e.into_inner());
        let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
        if n > 0 {
            done.extend(retired.drain(..n));
        }
    }
    if !done.is_empty() {
        let _ = RETIRED_PENDING.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            Some(cur.saturating_sub(done.len()))
        });
    }
    drop(done);
}

/// Drops what waited for submissions up to `finished` ([`bury_lag`]). The
/// numbers come in order, but for threads that overtake each other: one of
/// those is dropped a little later than it could be.
fn bury(finished: u64) {
    BURIED.fetch_max(finished, Ordering::AcqRel);
        RETIRED_KINDS[5].fetch_add(1, Ordering::Relaxed);
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
        if n == 0 {
            return;
        }
        retired.drain(..n).collect()
    };
    RETIRED_KINDS[3].fetch_add(done.len() as u64, Ordering::Relaxed);
    drop(done);
}

/// The newest number [`bury`] was called for.
static BURIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// With [`relay`]: retired objects are dropped by the helper thread when it
/// is poked after a landing, not by the thread that lands, which wakes the
/// waiters only after it (37-64 ms a frame in heavy scenes). If the helper
/// has not caught up with the landing before, the relay drops them itself,
/// so nothing piles up. `VICTORY_BURY_ASIDE=0`: the relay always does.
fn bury_aside() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BURY_ASIDE").is_none_or(|v| v != "0"))
}

/// With [`relay`]: a landing tells the title's fences once the bytes it
/// reads are in (shaders' writes merged, read-backs, bottom-of-pipe
/// writes), and gives back the flights' card plans, our lists and their
/// descriptor slots after, not before each fence (they held its frame
/// limiter 12-22 ms a frame). On by default: nothing of what moves is
/// title memory, and it is all still ours until the landing ends.
/// `VICTORY_TELL_EARLY=0`: flight by flight, before the fences behind it.
fn tell_early() -> bool {
    crate::toggled!("VICTORY_TELL_EARLY")
}

/// The landed lists are reset and given back by the helper thread, which
/// is poked at every landing, not also by the submitting thread after each
/// submission sent ahead; it still does it when the helper has fallen 32
/// landings behind, so the idle lists do not run out (a list made new costs
/// far more). `VICTORY_LAND_ASIDE=0`: the submitting thread always does.
fn land_aside() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_ASIDE").is_none_or(|v| v != "0"))
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !(trail_on() || dred_any()) || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
    if dred_any() {
        let data = host().map(|h| h.removal_data(&[])).unwrap_or_default();
        tracing::error!("device-removed data{}", if data.is_empty() { "; none" } else { &data });
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] = [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// The host GPU if it is made already.
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get()?.as_ref()
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

fn create() -> windows::core::Result<Host> {
    crate::switch::log_startup_defaults();
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("VICTORY_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_any() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                if dred_on() || dred_light() {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    breadcrumbs = dred_on() || dred_light(),
                    markers = dred_on(),
                    "crash tracing on (device-removed data)"
                );
            } else {
                tracing::warn!("crash tracing asked for and not there: no device-removed data settings");
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        // Static samplers in the cache's order, before any pipeline has one.
        crate::pipeline::samplers::prime(&device);
        // Before anything is made with it (`VICTORY_RECORD`).
        #[cfg(feature = "diagnostics")]
        crate::replay::record::from_env(&device);
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host wave lanes");
            HOST_MAX_WAVE.store(o1.WaveLaneCountMax, Ordering::Relaxed);
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            // (RDNA has waves of 32 and 64, the vendor's older cards of 64 alone.)
            let amd = crate::indirect::amd(&device);
            victory_shader::emit::set_host_rdna(amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64);
        }
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
        if o1.WaveLaneCountMax == 32 {
            let cache_tag = if !mesh_supported {
                "WAVE32_CS_V4+WAVE32_MS_V2"
            } else {
                "WAVE32_CS_V4"
            };
            tracing::info!(
                cache_tag,
                wave32_ms_emu = !mesh_supported,
                mesh_fast = victory_shader::emit::mesh_fast_on(),
                mesh_full = victory_shader::emit::mesh_full_on(),
                mesh_oob_cull = victory_shader::emit::mesh_oob_cull_on(),
                pascal_bary = victory_shader::emit::pascal_bary_on(),
                pair_meet = victory_shader::emit::pair_meetings(),
                lds_lockstep = victory_shader::emit::lds_lockstep_enabled(),
                exact64 = victory_shader::emit::exact64_default_on(),
                wave_folded = victory_shader::emit::wave_folded_on(),
                single_wave = victory_shader::emit::single_wave_enabled(),
                lds_regions = victory_shader::emit::lds_regions_enabled(),
                local_any = victory_shader::emit::local_any_enabled(),
                wave_retire = std::env::var_os("VICTORY_WAVE_RETIRE").is_none_or(|v| v != "0"),
                wave_wide = std::env::var("VICTORY_WAVE_WIDE").unwrap_or_else(|_| "last".to_owned()),
                "wave32 compute/emulated-mesh lowering active for console wave64 shaders (WaveLaneCountMax=32)"
            );
        }
        if crate::shadow::exact_pool_on() || crate::descriptor::host::skip_unused_twins_on() {
            tracing::info!(
                exact_pool = crate::shadow::exact_pool_on(),
                skip_unused_twins = crate::descriptor::host::skip_unused_twins_on(),
                max_wave = o1.WaveLaneCountMax,
                "NVIDIA / wave32 exact-view pool switches active (VICTORY_EXACT_POOL, VICTORY_SKIP_UNUSED_TWINS)"
            );
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        if let Some(desc) = adapter.as_ref().and_then(|a| a.GetDesc1().ok()) {
            let name = String::from_utf16_lossy(&desc.Description);
            tracing::info!(
                adapter = name.trim_end_matches('\0'),
                vendor = format_args!("{:#06x}", desc.VendorId),
                device = format_args!("{:#06x}", desc.DeviceId),
                vram_mb = desc.DedicatedVideoMemory >> 20,
                "host D3D12 adapter"
            );
        }
        if let Some(adapter) = adapter.as_ref() {
            segments::log(adapter);
        }
        tracing::info!("host D3D12 device ready");
        crate::upload::reserve_early();
        Ok(Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            adapter,
            fallback_view: OnceLock::new(),
            fallback_sampler: OnceLock::new(),
            mesh_emu: OnceLock::new(),
        })
    }
}

impl Host {
    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        let adapter = self.adapter.as_ref();
        // SAFETY: a plain query.
        adapter.map_or(0, |a| unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0))
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    /// High residency priority for what the card writes in its own memory.
    #[test]
    fn memory_the_card_writes_is_kept_first() {
        use windows::Win32::Graphics::Direct3D12::*;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        for flags in [D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, uav] {
            assert_eq!(super::residency_priority(flags, D3D12_HEAP_TYPE_DEFAULT), Some(D3D12_RESIDENCY_PRIORITY_HIGH));
        }
        assert_eq!(super::residency_priority(D3D12_RESOURCE_FLAG_NONE, D3D12_HEAP_TYPE_DEFAULT), None);
        assert_eq!(super::residency_priority(uav, D3D12_HEAP_TYPE_CUSTOM), None);
    }

    /// A list that is reset holds no clamp buffers: they are spare, for the
    /// next list, each once.
    #[test]
    fn lists_give_their_clamp_buffers_back() {
        use windows::core::Interface;
        let Some(list) = super::host().and_then(|h| h.new_list().ok()) else {
            return;
        };
        let mut held: Vec<usize> = (0..super::batches_a_buffer() + 1).map(|_| list.batch_place().unwrap().0.as_raw() as usize).collect();
        held.dedup();
        assert_eq!(held.len(), 2, "one past a buffer's batches takes another");
        held.push(list.indirect_scratch(20).unwrap().as_raw() as usize);
        let big = list.indirect_scratch(super::clamp_bytes() + 1).unwrap();
        list.close();
        list.reset();
        if !super::clamp_pool() {
            return;
        }
        assert!(list.batch_args.lock().unwrap().0.is_empty());
        assert_eq!(list.indirect_scratch(20).unwrap(), big, "more arguments than the usual stay");
        let spares: Vec<usize> = super::CLAMP_SPARES.lock().unwrap().iter().map(|b| b.as_raw() as usize).collect();
        // (Other tests' lists may have taken some; the arguments the bigger
        // ones replaced are freed, not spare.)
        assert!([held[0], held[1]].iter().any(|h| spares.contains(h)));
        assert!(held.iter().all(|h| spares.iter().filter(|s| *s == h).count() <= 1));
    }

    /// A list of ours is found by its name, with the debug layer's note or not.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_list_is_found_by_the_number_in_its_name() {
        assert_eq!(super::list_number("victory host list 7"), Some(7));
        assert_eq!(super::list_number("victory host list 158 (debug layer indirect)"), Some(158));
        assert_eq!(super::list_number("victory host list 7x"), None);
        assert_eq!(super::list_number("victory host list 7 x"), None);
        assert_eq!(super::list_number("another list 7"), None);
        assert_eq!(super::list_number(""), None);
    }

    /// What is there of a range some of whose pages are not: those bytes,
    /// counted, and zeros for the rest, whatever the buffer held.
    #[test]
    fn what_is_there_is_read_and_the_rest_is_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 0x8_0000;
        // SAFETY: a reservation of ours; only committed pages are written.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
            for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
                assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.add(from).write_bytes(0x5a, len);
            }
            // From an address inside a page, as textures are packed.
            let mut out = vec![0x77u8; SIZE - 0x300];
            assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
            for (i, &b) in out.iter().enumerate() {
                let from = i + 0x300;
                let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
                assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
            }
            // All there: one read.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
            assert!(out.iter().all(|&b| b == 0x5a));
            // Nothing there.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
            assert!(out.iter().all(|&b| b == 0));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn relay_copy_runs_joins_adjacent_pieces_of_one_copy_only() {
        let (a, b) = (std::sync::Arc::new(1u32), std::sync::Arc::new(2u32));
        let pieces = vec![
            (a.clone(), 0x0000, 0x10000, 0),
            (a.clone(), 0x10000, 0x20000, 0x10000),
            (a.clone(), 0x30000, 0x40000, 0x20000),
            (b.clone(), 0x40000, 0x50000, 0x30000),
        ];
        let joined: Vec<_> = super::relay_copy_runs(&pieces, true).map(|(s, lo, hi, at)| (*s, lo, hi, at)).collect();
        assert_eq!(joined, [(1, 0, 0x20000, 0), (1, 0x30000, 0x40000, 0x20000), (2, 0x40000, 0x50000, 0x30000)]);
        assert_eq!(super::relay_copy_runs(&pieces, false).count(), 4);
    }

    /// Zeros for a title destination that went meanwhile are no fault.
    #[test]
    fn zeros_where_nothing_is_are_lost() {
        use windows_sys::Win32::System::Memory::*;
        // SAFETY: a reservation of ours, its first page committed.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(7, 4096);
            super::zero(at, 4096);
            assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
            super::zero(at.add(4096), 4096);
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }
}

/// The batches of clamped records in one scratch buffer
/// ([`HostList::batch_place`]): with [`clamp_pool`] as many as stay under
/// 64 KiB, from where on the driver takes 256 KiB of the card a buffer
/// (measured on an RX 7600: 65,280 bytes take 64 KiB, 65,536 take 256).
fn batches_a_buffer() -> u32 {
    if clamp_pool() { 7 } else { 8 }
}

/// The bytes of a clamp buffer: of batches, and of most lists' arguments.
fn clamp_bytes() -> u64 {
    use crate::indirect::batch::{JOBS, SLOT};
    u64::from(batches_a_buffer() * JOBS * SLOT)
}

/// Clamp buffers of lists that have run ([`HostList::give_clamp_buffers`]),
/// in the common state, for the next list that clamps.
static CLAMP_SPARES: Mutex<Vec<ID3D12Resource>> = Mutex::new(Vec::new());
/// The most of them kept: past what the lists in the air hold at once.
const CLAMP_SPARES_MOST: usize = 1024;
/// Clamp buffers alive, held by lists and spare.
static CLAMP_LIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Clamp buffers alive and, of those, spare; host lists alive.
pub(crate) fn clamp_memory() -> [u64; 3] {
    let spare = CLAMP_SPARES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64;
    [CLAMP_LIVE.load(Ordering::Relaxed), spare, ALIVE[0].load(Ordering::Relaxed)]
}

/// Whether lists share their clamps' card buffers, of [`clamp_bytes`]
/// (`VICTORY_CLAMP_POOL=0`: of 64 KiB, and each list keeps those of its
/// busiest recording for good: the lists made 8,400 card buffers in ten
/// minutes and 12,600 in twenty, on a card of 8 GB that was 1 GB past its
/// budget). Port of trustno1 e6bda107e, with the arguments.
fn clamp_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLAMP_POOL").is_none_or(|v| v != "0"))
}

/// A clamp buffer: a spare one, or made.
fn clamp_buffer(what: &'static str) -> Option<ID3D12Resource> {
    let spare = CLAMP_SPARES.lock().unwrap_or_else(|e| e.into_inner()).pop();
    if spare.is_some() {
        return spare;
    }
    let made = host()?.uav_buffer(clamp_bytes())?;
    name(&made, || what.to_owned());
    CLAMP_LIVE.fetch_add(1, Ordering::Relaxed);
    Some(made)
}

impl Drop for HostList {
    fn drop(&mut self) {
        self.give_clamp_buffers();
    }
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    /// The allocator its recording is in: from [`take_allocator`] at its
    /// reset, back to the pool when it is parked ([`HostList::park`]); none
    /// while parked.
    allocator: Mutex<Option<std::sync::Arc<Slot>>>,
    /// The allocator its prelude was last recorded in, given back with the
    /// list's own ([`allocator_pool`]).
    prelude_allocator: Mutex<Option<std::sync::Arc<Slot>>>,
    pub(crate) list: ID3D12GraphicsCommandList,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<ByCopy<TwinUse>>,
    /// The list that runs those transitions just before this one, made
    /// when the list first has such transitions ([`lazy_prelude`]). Its
    /// allocator is `prelude_allocator`, taken when it is recorded.
    prelude: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// What its indirect executions ran, for the report of a removed device.
    #[cfg(feature = "diagnostics")]
    indirects: indirects::Shared,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    epoch: std::sync::atomic::AtomicU64,
    /// As `epoch`, but not moved by a texture's first use in the list for
    /// reading only: that changes nothing a draw already made ready had
    /// read (RAZDA4A-XEN 491bbc73).
    write_epoch: std::sync::atomic::AtomicU64,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Mutex<Vec<Note>>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// What a list's prelude does ([`HostList::prelude_work`]), decided at
/// submission and recorded before the list is sent: into the list's own
/// prelude (allocator, list), the transitions to the copy states, the copies
/// between depth textures and their twins (depth texture, twin, whether into
/// the twin), and the transitions to the states the list starts with.
struct PreludeWork {
    allocator: std::sync::Arc<Slot>,
    list: ID3D12GraphicsCommandList,
    to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    syncs: Vec<(std::sync::Arc<crate::resource::HostTexture>, std::sync::Arc<crate::resource::Twin>, bool)>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
}

impl PreludeWork {
    /// Records and closes the prelude. Its host list is not executing: a
    /// title list's host side comes back to be recorded only after the flight
    /// that ran it landed ([`crate::list::recycle`]), and this one is sent
    /// after this. The textures are the list's, which holds them until then.
    fn record(self) {
        let PreludeWork { allocator, list, to_copy, syncs, barriers } = self;
        // SAFETY: as above.
        let recorded = unsafe {
            (|| {
                list.Reset(&allocator.allocator, None)?;
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    record_twin_copy(&list, &depth.texture, twin, *colour);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                list.Close()
            })()
        };
        allocator.closed();
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
    }
}

/// Whether the preludes of a submission that the sending thread sends
/// ([`split_send`]) are recorded by that thread, before it sends the lists
/// (`VICTORY_PRELUDE_OFF_LINE=0`: by the submitting thread, as before).
/// What they do is still decided by the submitting thread, in the order of
/// the submissions: the textures' states and the twins' sides.
///
/// Their allocators' and lists' resets, the barriers, the twins' copies and
/// the closes were 6.6 % of the submitting thread's samples in the Series S
/// cell (noop-mc3-prof2), some 2.3 ms a frame, with the sender idle for 20 ms
/// and more.
fn prelude_off_line() -> bool {
    crate::toggled!("VICTORY_PRELUDE_OFF_LINE")
}

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

/// Whether each submission's preludes are recorded into a single pooled
/// submission-scoped `ID3D12CommandAllocator` (`VICTORY_PRELUDE_BATCH=1`;
/// off by default so `VICTORY_LAZY_PRELUDE`, `VICTORY_PRELUDE_OFF_LINE`, and
/// `VICTORY_ALLOCATOR_POOL` remain unchanged). Also lowers the minimum send
/// buffer allocation from 8 MiB to 512 KiB unless `VICTORY_SEND_MIN_KB` is set.
pub(super) fn prelude_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PRELUDE_BATCH").is_some_and(|v| v == "1");
        if on {
            tracing::info!("submission-scoped PreludeBatch pool active (VICTORY_PRELUDE_BATCH=1)");
        }
        on
    })
}

/// Unifies `VICTORY_PRELUDE_BATCH=1` with `VICTORY_PRELUDE_OFF_LINE`: when on
/// (`VICTORY_PRELUDE_OFFLINE_BATCH=1` or live `@prelude_offline_batch=1`,
/// default OFF), batched prelude command lists are planned on the submitting
/// thread in submission order, then recorded/closed on `victory-send` using
/// the pooled `PreludeBatch` allocator.
fn prelude_offline_batch() -> bool {
    crate::live_off!(crate::switch::LiveFlag::PreludeOfflineBatch, "VICTORY_PRELUDE_OFFLINE_BATCH")
}

/// A list's planned prelude work, computed sequentially in submission order.
struct PreludePlan {
    aliasing: Vec<D3D12_RESOURCE_BARRIER>,
    to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    syncs: Vec<(std::sync::Arc<crate::resource::HostTexture>, std::sync::Arc<crate::resource::Twin>, bool)>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
}

// SAFETY: `D3D12_RESOURCE_BARRIER` borrows `ID3D12Resource` pointers kept alive
// by `HostList::states`, `syncs`, and `uploads` for the duration of `Host::submit`
// (and until the flight lands and recycles its lists for off-line recording).
unsafe impl Send for PreludePlan {}
unsafe impl Sync for PreludePlan {}

/// A submission-scoped prelude command allocator shared across all prelude
/// command lists of one submission (recorded sequentially so at most one list
/// is open on `allocator` at any instant), recycled after `bury_lag()`
/// submissions complete.
struct PreludeBatch {
    allocator: ID3D12CommandAllocator,
    lists: Vec<ID3D12GraphicsCommandList>,
    kept: Vec<ID3D12Resource>,
}

// SAFETY: D3D12 command allocators and command lists are free-threaded;
// returned batches are gated by `bury_lag()` before reuse.
unsafe impl Send for PreludeBatch {}

const PRELUDE_BATCH_MOST: usize = 48;
static PRELUDE_BATCHES: Mutex<std::collections::VecDeque<(u64, PreludeBatch)>> =
    Mutex::new(std::collections::VecDeque::new());

fn take_prelude_batch() -> Option<PreludeBatch> {
    let safe = FINISHED.load(Ordering::Acquire).saturating_sub(bury_lag());
    let mut spare = PRELUDE_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
    if spare.front().is_some_and(|(at, _)| *at <= safe) {
        let (_, batch) = spare.pop_front()?;
        return Some(batch);
    }
    None
}

fn give_prelude_batch(at: u64, batch: PreludeBatch) {
    let mut spare = PRELUDE_BATCHES.lock().unwrap_or_else(|e| e.into_inner());
    if spare.len() < PRELUDE_BATCH_MOST {
        spare.push_back((at, batch));
    } else {
        drop(spare);
        retire(batch);
    }
}

/// Whether host lists share their command allocators (by default;
/// `VICTORY_ALLOCATOR_POOL=0`: each list and prelude keeps its own, as
/// before). On the RX 580 driver every allocator that recorded holds
/// at least about 1 MB of write-combined memory shared with the card, and
/// keeps what it grew to over its resets (measured, scratchpad wctest: 1000
/// lists of 10 copies, one allocator each, 1062 MB; 3000 such lists recorded
/// one after another on 4 allocators, some 250 MB; a released allocator's
/// memory is taken by the next ones made). Every host list and prelude kept
/// its own: 1419 lists and 951 preludes after ten minutes of play (simo35),
/// beside some 3-4 GB of 32 MB write-combined blocks. With the pool lists
/// record one after another into shared allocators ([`Slot`]): a closed
/// list's allocator goes on to the next list without a reset, and is reset
/// once no list recorded in it is held any more.
fn allocator_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // On by default (`VICTORY_ALLOCATOR_POOL=0`: each list its own, as
    // before): same flags, 2.5 min of play, simo45 against simo44: private
    // memory 20.0 -> 16.3 GB, memory shared with the card 7.3 -> 4.3 GB (the
    // system's budget for it on a 16 GB PC is about 7.7 GB). simo45, without
    // the pool, hung like the runs with it: the hangs are older.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALLOCATOR_POOL").is_none_or(|v| v != "0"))
}

/// The most lists recorded into one allocator between its resets
/// (`VICTORY_ALLOCATOR_APPENDS`): an allocator grows by what its lists
/// recorded and keeps that size, so one that is never free long enough to
/// be reset is not given more.
fn allocator_appends() -> u32 {
    static MOST: OnceLock<u32> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_ALLOCATOR_APPENDS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(32).max(1)
    })
}

/// A direct command allocator lists record into, one at a time. Each list
/// recorded in it holds it (an `Arc`) until the list is reset, parked or
/// dropped, all after its submissions ran; with the pool the pool holds it
/// too ([`SLOTS`]), so a count of one means nothing recorded in it is held
/// and it may be reset.
pub(crate) struct Slot {
    allocator: ID3D12CommandAllocator,
    /// A list is recording into it now (from its reset to its close).
    recording: std::sync::atomic::AtomicBool,
    /// Lists recorded into it since its last reset.
    appends: std::sync::atomic::AtomicU32,
    /// The host fence value the card must have passed before a reset, set
    /// when it was first seen free (0: not seen free since taken).
    free_after: std::sync::atomic::AtomicU64,
}

/// The highest host fence value signalled so far ([`signaled`]).
static SIGNALED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The host queue was asked to signal its fence with `value`, after the
/// lists before it.
pub(crate) fn signaled(value: u64) {
    SIGNALED.fetch_max(value, Ordering::Release);
}

impl Slot {
    fn made(device: &ID3D12Device) -> windows::core::Result<Self> {
        ALLOCATOR_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        // SAFETY: plain object creation.
        let allocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }?;
        Ok(Slot {
            allocator,
            recording: std::sync::atomic::AtomicBool::new(true),
            appends: std::sync::atomic::AtomicU32::new(1),
            free_after: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// The list recording into it was closed: the next list may record here.
    fn closed(&self) {
        self.recording.store(false, Ordering::Release);
    }
}

/// Every shared allocator ([`allocator_pool`]).
static SLOTS: Mutex<Vec<std::sync::Arc<Slot>>> = Mutex::new(Vec::new());

/// Allocators made; reset for reuse once free; given to a list after another
/// without a reset.
pub(crate) static ALLOCATOR_COUNTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// An allocator to record a new list into, marked as recording: without the
/// pool a new one; with it one no list holds (reset), else one whose last
/// list was closed and that took fewer than [`allocator_appends`] lists,
/// else a new one.
fn take_allocator(device: &ID3D12Device) -> windows::core::Result<std::sync::Arc<Slot>> {
    if !allocator_pool() {
        return Slot::made(device).map(std::sync::Arc::new);
    }
    let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    // Only the pool holds it: nothing can name it but through the pool (whose
    // lock this is). Its lists were let go after their runs, but as a guard
    // against one let go early it is reset only once the card has passed a
    // fence signalled after it was first seen free (two ahead: one may be
    // between its lists and its signal).
    let done = host().map_or(0, |h| unsafe { h.fence.GetCompletedValue() });
    let ahead = SIGNALED.load(Ordering::Acquire) + 2;
    let mut free = None;
    for slot in slots.iter().filter(|s| std::sync::Arc::strong_count(s) == 1) {
        match slot.free_after.load(Ordering::Relaxed) {
            0 => slot.free_after.store(ahead, Ordering::Relaxed),
            after if done >= after && free.is_none() => free = Some(slot),
            _ => {}
        }
    }
    if let Some(slot) = free {
        // SAFETY: no list records into it and what was recorded has run.
        if unsafe { slot.allocator.Reset() }.is_ok() {
            slot.recording.store(true, Ordering::Relaxed);
            slot.appends.store(1, Ordering::Relaxed);
            slot.free_after.store(0, Ordering::Relaxed);
            ALLOCATOR_COUNTS[1].fetch_add(1, Ordering::Relaxed);
            return Ok(slot.clone());
        }
    }
    let most = allocator_appends();
    if let Some(slot) = slots
        .iter()
        .find(|s| !s.recording.load(Ordering::Acquire) && s.appends.load(Ordering::Relaxed) < most)
    {
        slot.recording.store(true, Ordering::Relaxed);
        slot.appends.fetch_add(1, Ordering::Relaxed);
        slot.free_after.store(0, Ordering::Relaxed);
        ALLOCATOR_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        return Ok(slot.clone());
    }
    let slot = std::sync::Arc::new(Slot::made(device)?);
    slots.push(slot.clone());
    Ok(slot)
}

/// Shared allocators there are, and of them free now (no list holds one).
pub(crate) fn pooled_allocators() -> (usize, usize) {
    let slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    (slots.len(), slots.iter().filter(|s| std::sync::Arc::strong_count(s) == 1).count())
}

pub(crate) fn send_ram_census_stats() -> (usize, u64, u64) {
    send::ram_census_stats()
}

pub(crate) fn panel_forgotten_stats() -> [u64; 2] {
    panel::forgotten_stats()
}

/// Starts a recording in `held`'s allocator: without the pool the list's own,
/// reset (made the first time); with it the one held so far is let go (its
/// recording has run) and another taken. The allocator to reset the list
/// with; the caller closes the list and then [`Slot::closed`].
fn begin_recording(
    device: &ID3D12Device,
    held: &Mutex<Option<std::sync::Arc<Slot>>>,
) -> windows::core::Result<std::sync::Arc<Slot>> {
    let mut held = held.lock().unwrap_or_else(|e| e.into_inner());
    if !allocator_pool()
        && let Some(slot) = held.as_ref()
    {
        // SAFETY: the list's last submission ran; only its list records here.
        unsafe { slot.allocator.Reset() }?;
        return Ok(slot.clone());
    }
    *held = None;
    let slot = crate::prep_parts::rec_wait(crate::prep_parts::Part::RecWaitAlloc, || {
        take_allocator(device)
    })?;
    *held = Some(slot.clone());
    Ok(slot)
}

/// A closed prelude list; its allocator goes to `slot`.
fn make_prelude_list(
    device: &ID3D12Device,
    slot: &Mutex<Option<std::sync::Arc<Slot>>>,
) -> Option<ID3D12GraphicsCommandList> {
    // SAFETY: plain object creation; the allocator records nothing else now
    // (a list's prelude is made and recorded at its submission).
    let made: windows::core::Result<ID3D12GraphicsCommandList> = (|| unsafe {
        let s = begin_recording(device, slot)?;
        let list: windows::core::Result<ID3D12GraphicsCommandList> =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &s.allocator, None);
        let list = list.and_then(|l| l.Close().map(|()| l));
        s.closed();
        list
    })();
    LISTS[1].fetch_add(1, Ordering::Relaxed);
    match made {
        Ok(list) => Some(list),
        Err(e) => {
            tracing::warn!(error = %e, "no host list for a prelude");
            None
        }
    }
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = ByCopy<(u32, u32, std::sync::Arc<crate::resource::HostTexture>)>;

/// What a host list that ran still held for its commands
/// ([`HostList::take_held`]), kept through [`retire`].
pub(crate) struct Held {
    _deferred: Deferred,
    _states: States,
    _twins: ByCopy<TwinUse>,
    _coming: Option<(usize, std::sync::Arc<aside::Coming>)>,
}

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles a host shader, retrying through DXC if the first compiler
/// refuses it or leaves out a requested root signature.
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use std::ffi::CStr;
    use windows::Win32::Foundation::E_INVALIDARG;
    // SAFETY: callers pass non-null NUL-terminated shader entry and profile names.
    let entry = unsafe { CStr::from_ptr(entry.as_ptr().cast()) }.to_str();
    let target = unsafe { CStr::from_ptr(target.as_ptr().cast()) }.to_str();
    let (Ok(entry), Ok(target)) = (entry, target) else {
        return Err(windows::core::Error::from_hresult(E_INVALIDARG));
    };
    crate::dxc::compile(source, entry, target)
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: it is for a list that
/// records nothing of the title's after it.
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED") && !dred_faults() && !dred_light())
}

/// Breadcrumbs and the faulting address, but no markers and no texts
/// (`VICTORY_D3D12_DRED=light`): which list a removed device stopped in, at
/// which of its commands, and the pipelines the list binds; formatting a text
/// for every command is what makes the whole of it slow.
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light")
    })
}

/// Any of the three.
pub(crate) fn dred_any() -> bool {
    dred_on() || dred_light() || dred_faults()
}

/// Whether only the faulting address of a removed device is kept
/// (`VICTORY_D3D12_DRED=faults`): no breadcrumbs, no markers and no texts, so
/// it costs next to nothing and can stay on while the title is played (in
/// release builds too: a rare loss shows up there, not in a diagnostics run).
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults"))
}

/// The lists alive while device-removed data is on, by the number their name
/// ends in, with their marker texts and the pipelines they bind: a report made
/// on another thread than the one that submits has no lists of its own.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
static LIST_NOTES: Mutex<
    std::collections::BTreeMap<
        u32,
        (
            std::sync::Weak<Mutex<Vec<Note>>>,
            std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>,
            std::sync::Weak<Mutex<indirects::Indirects>>,
        ),
    >,
> = Mutex::new(std::collections::BTreeMap::new());

/// The number in the name of a list of ours ("victory host list 7", which the
/// debug layer ends with a note of its own in brackets).
#[cfg(feature = "diagnostics")]
fn list_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("victory host list ")?;
    let digits = rest.split(' ').next()?;
    (rest.len() == digits.len() || rest[digits.len()..].starts_with(" (")).then(|| digits.parse().ok()).flatten()
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For [`mesh_dips`]: the groups indirect mesh dispatches asked for, and the list runs whose
/// notes were taken, since the last present; and the same of the frame before.
static FRAME_MESH: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `VICTORY_MESH_DIPS=1` (off by default; diagnostics, a line only when it fires): a warning for
/// each frame whose indirect mesh dispatches asked for less than half the groups the frame
/// before did (of at least 2000), with the frame number and both counts. The geometry the card
/// culls itself (walls, floors, most props) goes through those dispatches, the characters
/// partly not: a frame in which the walls vanish while the characters stay shows here as a dip
/// if the culling's output or the dispatches' arguments were empty, and does not if the
/// arguments were right and the walls were lost after them. The counts are the lists' budget
/// notes, taken when a list is next submitted, so a dip lands a frame or so after the frame it
/// belongs to; `runs` says how many list runs were counted (a dip with as many runs as before is
/// not a list that was merely counted late). A camera cut to a smaller view dips too.
fn mesh_dips() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MESH_DIPS").is_some_and(|v| v == "1"))
}

/// [`mesh_dips`] at a present.
fn mesh_dip_check() {
    if !mesh_dips() {
        return;
    }
    let groups = FRAME_MESH[0].swap(0, Ordering::Relaxed);
    let runs = FRAME_MESH[1].swap(0, Ordering::Relaxed);
    let before = FRAME_MESH[2].swap(groups, Ordering::Relaxed);
    let runs_before = FRAME_MESH[3].swap(runs, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if before >= 2000 && groups * 2 < before && SAID.fetch_add(1, Ordering::Relaxed) < 500 {
        tracing::warn!(
            frame = crate::frame::current(),
            groups,
            before,
            runs,
            runs_before,
            "a frame's indirect mesh dispatches asked for less than half the groups of the frame before (VICTORY_MESH_DIPS=1)"
        );
    }
}

/// Indirect records that ran empty for want of their list's budget, and the
/// largest cost of one (told from 2^22 on), likewise.
static BUDGET_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CARD_BUDGET").is_none_or(|v| v != "0"))
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING"))
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on), or for
/// the frame recorder (`VICTORY_RECORD`).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if crate::ledger::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::ledger::add(&resource, &text);
        return name_known(object, move || text);
    }
    name_known(object, text);
}

/// [`name`] after the ledger.
fn name_known(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::book::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::book::made(&resource, || text.clone());
        return name_it(object, || text);
    }
    name_it(object, text);
}

fn name_it(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::replay::record::on() {
        let text = text();
        crate::replay::record::name(object, &text);
        if dred_any()
            && let Ok(object) = object.cast::<ID3D12Object>()
        {
            // SAFETY: a plain call on a live object.
            let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text)) };
        }
        return;
    }
    if dred_any()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping, and its cached GPU virtual address.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;
/// The same with [`keep_freed`].
const SPARE_KEPT: u64 = 1 << 30;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }

    /// Takes out the oldest kept things until `size` more bytes fit under
    /// `most` and fewer than `count` are kept, so sizes that never come
    /// back do not hold the room for good.
    fn make_room(&mut self, size: u64, most: u64, count: usize) -> Vec<T> {
        let mut out = Vec::new();
        while !self.kept.is_empty() && (self.bytes + size > most || self.kept.len() >= count) {
            let (thing, s) = self.kept.remove(0);
            self.bytes -= s;
            out.push(thing);
        }
        out
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A read-back buffer no list holds ([`READ_BACKS`]).
struct ReadBack(ID3D12Resource);

// SAFETY: a D3D12 resource (free-threaded), which no list holds any more.
unsafe impl Send for ReadBack {}

/// Read-back buffers of lists that were reset, by size, for the next
/// [`Host::read_back_buffer`] of the same size ([`read_back_pool`]).
static READ_BACKS: Mutex<Spare<ReadBack>> = Mutex::new(Spare::new());
/// The most bytes kept in [`READ_BACKS`].
const READ_BACKS_MOST: u64 = 32 << 20;
/// Since the last [`churn_line`]: read-back buffers made, and taken from
/// [`READ_BACKS`].
static READ_BACK_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the read-back buffers a list held (textures copied back,
/// [`crate::texback`], and the title's read backs) are kept when it is
/// reset and given to the next read back of the same size, zeroed. Each was
/// made anew, a paging wait at its creation (run s3: most of it in
/// `WaitForSynchronizationObjectFromCpu`), about ten a frame on the list
/// threads. `VICTORY_READBACK_POOL=0`: made and let go as before.
fn read_back_pool() -> bool {
    crate::toggled!("VICTORY_READBACK_POOL")
}

/// A list was reset or dropped: its read-back buffers go to [`READ_BACKS`],
/// but those something else still references and those past
/// [`READ_BACKS_MOST`].
fn give_read_backs(buffers: impl Iterator<Item = ID3D12Resource>) {
    if !read_back_pool() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = READ_BACKS.lock().unwrap_or_else(|e| e.into_inner());
        for buffer in buffers {
            if references(&buffer) > 1 {
                freed.push(ReadBack(buffer));
                continue;
            }
            // SAFETY: a live buffer.
            let width = unsafe { buffer.GetDesc() }.Width;
            if width <= READ_BACKS_MOST {
                // At most 64 kept: each takes 64 KiB of memory however small.
                freed.extend(spare.make_room(width, READ_BACKS_MOST, 64));
            }
            freed.extend(spare.give(ReadBack(buffer), width, READ_BACKS_MOST));
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Whether [`HostList`] scratch chunks use CPU write-back (`L0`) memory
/// instead of write-combined upload memory (on by default;
/// `VICTORY_SCRATCH_WB=0`: write-combined upload heap, as before).
/// Scratch chunks hold a small hot working set (~4–12 MiB of constant buffers,
/// draw arguments and uniforms) that fits in L3/3D V-Cache, cutting batch fill
/// and command translation latency while staying coherent for GPU reads.
fn scratch_wb() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_WB").is_none_or(|v| v != "0"))
}

/// A scratch chunk of `size` bytes or more: one kept ([`SPARE`]) or a new
/// one; and its size, which the list uses whole and gives back.
fn take_chunk(host: &Host, size: u64) -> Option<(Chunk, u64)> {
    if scratch_pool()
        && let Some((chunk, size)) = take_kept(&mut SPARE.lock().unwrap_or_else(|e| e.into_inner()), size, scratch_any_size())
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some((chunk, size));
    }
    let (buffer, data) = if scratch_wb() {
        host.writeback_upload_buffer(size).or_else(|| host.upload_buffer(size))?
    } else {
        host.upload_buffer(size)?
    };
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    let chunk = Chunk {
        buffer,
        data: data as usize,
        gpu,
    };
    Some((chunk, size))
}

/// A kept thing for a list that asks for `size` bytes, and its size: one of
/// that size, else, for a small first chunk with `any`, a kept 4 MiB one.
/// Without that, while the kept chunks were all 4 MiB ones, every small
/// first chunk was made new (a write-back upload buffer, 20-25 a frame with
/// 15-29 ms waited) and as many came back past the bound and were freed.
fn take_kept<T>(spare: &mut Spare<T>, size: u64, any: bool) -> Option<(T, u64)> {
    spare.take(size).map(|c| (c, size)).or_else(|| {
        (any && size == SCRATCH_FIRST)
            .then(|| spare.take(SCRATCH_CHUNK).map(|c| (c, SCRATCH_CHUNK)))
            .flatten()
    })
}

/// Whether a list's small first chunk may be a kept 4 MiB one
/// (`VICTORY_SCRATCH_ANY_SIZE`, on; `=0`: only one of its own size).
fn scratch_any_size() -> bool {
    crate::toggled!("VICTORY_SCRATCH_ANY_SIZE")
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            let back = if scratch_pool() {
                spare.give(chunk, size, if keep_freed() { SPARE_KEPT } else { SPARE_MOST })
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Kinds of the buffers a list holds until it is reset ([`held_buffer`]):
/// upload heap, write-back upload ([`scratch_wb`]), shared (with
/// [`card_steps`] the card may fill a list's upload).
const HELD_UPLOAD: usize = 0;
const HELD_WRITEBACK: usize = 1;
const HELD_SHARED: usize = 2;

/// Buffers lists held, by kind, that nothing else references since their
/// list was reset (its submissions ran, [`bury_lag`] later: as its scratch
/// chunks), kept for the next of the same kind and size.
static HELD_SPARE: Mutex<[Spare<Chunk>; 3]> = Mutex::new([const { Spare::new() }; 3]);
/// The most bytes of all kinds kept in [`HELD_SPARE`].
const HELD_MOST: u64 = 256 << 20;
/// Since the last [`churn_line`]: held buffers made, taken from
/// [`HELD_SPARE`], and let go at a reset (still referenced, or past
/// [`HELD_MOST`]).
static HELD_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether lists' uploads and scratch too big for a chunk are kept when the
/// list is reset and given to the next list that asks for one of the same
/// kind and size (rounded up to a power of two), as scratch chunks are: each
/// was made anew, 8-13 write-back upload buffers and some shared ones per
/// frame on the list threads, each waited for at `MakeResident` (11-21 ms a
/// frame among them, run s4). On by default: they are reused only after the
/// reset that let them go before, and only with no other reference.
/// `VICTORY_BUFFER_POOL=0`: made at their size and let go at the reset, as
/// before.
fn buffer_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUFFER_POOL").is_none_or(|v| v != "0"))
}

/// A mapped buffer of `kind` and at least `size` bytes for a list to hold
/// until it is reset: one kept ([`HELD_SPARE`]) or a new one; with its bytes.
fn held_buffer(host: &Host, kind: usize, size: u64) -> Option<(Chunk, u64)> {
    let size = if buffer_pool() {
        let size = size.max(64 << 10).next_power_of_two();
        if let Some(chunk) = HELD_SPARE.lock().unwrap_or_else(|e| e.into_inner())[kind].take(size) {
            HELD_STATS[1].fetch_add(1, Ordering::Relaxed);
            return Some((chunk, size));
        }
        size
    } else {
        size
    };
    let (buffer, data) = match kind {
        HELD_WRITEBACK => host.writeback_upload_buffer(size).or_else(|| host.upload_buffer(size))?,
        HELD_SHARED => host.shared_buffer(size)?,
        _ => host.upload_buffer(size)?,
    };
    HELD_STATS[0].fetch_add(1, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some((Chunk { buffer, data: data as usize, gpu }, size))
}

/// A list was reset or dropped: the buffers it held go to [`HELD_SPARE`],
/// but those something else still references (a descriptor slot, the
/// caller) and those past [`HELD_MOST`].
fn give_held(held: Vec<(Chunk, u64, usize)>) {
    if held.is_empty() || !buffer_pool() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = HELD_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size, kind) in held {
            let others = spare.iter().map(|s| s.bytes).sum::<u64>() - spare[kind].bytes;
            let back = if references(&chunk.buffer) > 1 {
                Some(chunk)
            } else {
                spare[kind].give(chunk, size, HELD_MOST.saturating_sub(others))
            };
            if let Some(chunk) = back {
                HELD_STATS[2].fetch_add(1, Ordering::Relaxed);
                freed.push(chunk);
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// Lists of `sync` and of `check` already reset, by the thread that
    /// resets them once their plan is done ([`card_before_aside`]).
    sync_ready: Vec<Prelude>,
    check_ready: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, odd where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
    /// The timestamps of [`card_pass_time`], if it is on and they could be
    /// made.
    stamps: Option<CardStamps>,
    /// With [`heat_on`]: the fence signalled behind each cover (a compare of
    /// owed pieces, [`heat`]) and the last value given.
    cover: Option<(ID3D12Fence, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

impl CardWork {
    /// A list of `check` (or of `sync`) for a plan, and whether it is reset
    /// already. One the resetting thread has not come to yet is taken from
    /// it (the caller resets it) before the caller makes a new one, so few
    /// more lists are made than before (only when the one being reset that
    /// moment was the last). `None`: make one.
    fn take(&mut self, check: bool) -> Option<(Prelude, bool)> {
        let (ready, given) = if check { (&mut self.check_ready, &mut self.check) } else { (&mut self.sync_ready, &mut self.sync) };
        if let Some(list) = ready.pop() {
            return Some((list, true));
        }
        if let Some(list) = given.pop() {
            return Some((list, false));
        }
        let mut resetting = RESETTING.lock().unwrap_or_else(|e| e.into_inner());
        let at = resetting.iter().rposition(|g| g.0 == check)?;
        Some((resetting.swap_remove(at).1, false))
    }
}

/// Whether the lists of [`CardWork`] are reset by a thread of their own once
/// their plan is done, not by the submitting thread when a plan takes them
/// (`VICTORY_CARD_BEFORE_ASIDE=0`: there, as before). Two resets a round of
/// `card_before`, each a slow call into D3D12Core (profile r8: 142 samples
/// for a handful a frame in the light scene; ~28 rounds a frame in heavy
/// ones), and nothing needs them done before the next plan takes the list.
fn card_before_aside() -> bool {
    crate::toggled!("VICTORY_CARD_BEFORE_ASIDE")
}

/// A list of [`CardWork`] given back by its plan (`true`: one of `check`),
/// not reset yet.
struct Given(bool, Prelude);

// SAFETY: D3D12 objects, used by one thread at a time: whoever took it out
// of [`RESETTING`] or [`CardWork`].
unsafe impl Send for Given {}

/// The lists given back for the resetting thread ([`reset_given`]). Taken
/// after [`CARD_WORK`] where both are held.
static RESETTING: Mutex<Vec<Given>> = Mutex::new(Vec::new());
static RESET_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`card_before_aside`]: `list`, whose plan is done, goes to the
/// resetting thread.
fn give_to_reset(check: bool, list: Prelude) {
    RESETTING.lock().unwrap_or_else(|e| e.into_inner()).push(Given(check, list));
    RESET_MOVED.notify_one();
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-card-reset".into()).spawn(reset_given);
    });
}

/// The resetting thread: each list given back is reset (outside every lock)
/// and goes back to [`CardWork`] ready for the next plan.
fn reset_given() {
    loop {
        let Given(check, list) = {
            let mut given = RESETTING.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(g) = given.pop() {
                    break g;
                }
                given = RESET_MOVED.wait(given).unwrap_or_else(|e| e.into_inner());
            }
        };
        let (allocator, command) = &list;
        // SAFETY: the list's plan is done: it has run on the card.
        let reset = unsafe { allocator.Reset().and_then(|()| command.Reset(allocator, None)) }.is_ok();
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            continue;
        };
        // (One that failed is reset again when taken, which then says why.)
        match (check, reset) {
            (true, true) => work.check_ready.push(list),
            (true, false) => work.check.push(list),
            (false, true) => work.sync_ready.push(list),
            (false, false) => work.sync.push(list),
        }
    }
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB (or 65,280 bytes), and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// A piece's 64 threads walk it side by side, each every 64th 16 bytes, and
/// one of them hashes their 64 hashes: 64 steps after one another. One thread
/// walked the piece before, 4,096 steps; the passes took 24.8 ms of a frame's
/// 82 on the card (capture replay1, 405 of them), most of it waiting for
/// those steps.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    // Eight loads at once: one after the other, each waits for memory.
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u) return;
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        // The flag, and above it 31 bits of the hash (`torn`).
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at + id.x * 4u, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    torn::hash(bytes)
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold.
///
/// # Safety
/// The list is open with the compare's root signature, pipeline and buffers
/// set, and the pieces lie in the buffer.
unsafe fn card_pass(list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32) {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether our lists for copies in the card's memory are timed on the card
/// (`VICTORY_CARD_PASS_TIME=0` leaves it out; on by default): two
/// timestamps around the compare after a submission's lists (from behind
/// its barrier, which waits for the title's work, to its last pass) and two
/// around the list that sends what changed up and hashes it again, read
/// when the submission is done with. The frame-rate line gives the card's
/// milliseconds a frame in each: what these passes cost is otherwise only
/// an estimate from the bytes they read (some 500 MB a frame walking in the
/// prison), and it is what every change to them is to be weighed by.
///
/// What it adds: four timestamps and two resolves of 16 bytes a submission.
fn card_pass_time() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_PASS_TIME").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, in timestamp ticks ([`card_pass_time`]):
/// the lists that send up and hash, the compares, and the number of each
/// timed.
static CARD_TICKS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the list that sends up to copies in the card's memory and hashes
/// what it sent is timed in two parts as well (`VICTORY_CARD_PASS_SPLIT=1`;
/// off by default; with [`card_pass_time`]): the copies and scatters of the
/// sends, and the barrier and hash passes behind them. A measurement only:
/// walking in the prison these lists took 3.4-3.9 ms of the card a frame for
/// some 350 copy commands (31 MB), 52,000 words scattered and 330 hash
/// passes over 560 pieces (37 MB read), and which of them costs it is not
/// known. Two pairs of timestamps more a send.
fn card_pass_split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_PASS_SPLIT").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, with [`card_pass_split`]: ticks in the
/// sends, ticks in the hash passes, lists timed.
static SPLIT_TICKS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The queue's timestamp ticks a second (0 until known).
static CARD_TICK_RATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The timestamps of [`card_pass_time`]: a heap of [`CardStamps::PAIRS`]
/// pairs, taken in turn, and where they are resolved to.
pub(crate) struct CardStamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The mapping of `back` (readback memory, mapped for good).
    data: usize,
    /// Pairs handed out so far: pair `n` is slot `n % PAIRS`.
    next: u64,
}

impl CardStamps {
    pub(crate) const PAIRS: u64 = 512;

    pub(crate) fn make(device: &ID3D12Device) -> Option<CardStamps> {
        let count = (Self::PAIRS * 2) as u32;
        let mut heap: Option<ID3D12QueryHeap> = None;
        let mut back: Option<ID3D12Resource> = None;
        let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(count) * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut data = std::ptr::null_mut();
        // SAFETY: plain object creation, and the mapping of a readback
        // buffer of ours (it stays mapped while it lives).
        unsafe {
            device
                .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 }, &mut heap)
                .ok()?;
            device
                .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
                .ok()?;
            let back = back?;
            back.Map(0, None, Some(&mut data)).ok()?;
            if data.is_null() {
                return None;
            }
            Some(CardStamps { heap: heap?, back, data: data as usize, next: 0 })
        }
    }

    /// A pair for one list: its number.
    pub(crate) fn take(&mut self) -> u64 {
        self.next += 1;
        self.next - 1
    }

    /// The first timestamp of pair `n`, into `list`.
    ///
    /// # Safety
    /// An open list of the queue the stamps are timed on.
    pub(crate) unsafe fn begin(&self, list: &ID3D12GraphicsCommandList, n: u64) {
        let slot = (n % Self::PAIRS * 2) as u32;
        // SAFETY: the caller's; the slot lies in the heap.
        unsafe { list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot) };
    }

    /// The second timestamp of pair `n`, and both resolved.
    ///
    /// # Safety
    /// As [`CardStamps::begin`], after it in the same list.
    pub(crate) unsafe fn end(&self, list: &ID3D12GraphicsCommandList, n: u64) {
        let slot = (n % Self::PAIRS * 2) as u32;
        // SAFETY: the caller's; the slots lie in the heap and the buffer.
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot + 1);
            list.ResolveQueryData(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot, 2, &self.back, u64::from(slot) * 8);
        }
    }

    /// The ticks between the two timestamps of pair `n`, if they are still
    /// its own (not handed out again since) and in order.
    ///
    /// # Safety
    /// The list that took pair `n` has run.
    pub(crate) unsafe fn ticks(&self, n: u64) -> Option<u64> {
        if self.next.saturating_sub(n) > Self::PAIRS {
            return None;
        }
        let slot = (n % Self::PAIRS * 2) as usize;
        // SAFETY: the caller's; inside the mapping, which the resolve wrote.
        let (a, b) = unsafe {
            let at = (self.data as *const u64).add(slot);
            (at.read_volatile(), at.add(1).read_volatile())
        };
        (b >= a && a != 0).then(|| b - a)
    }
}

// SAFETY: D3D12 objects (free-threaded) and a persistent mapping, used only
// under the lock of `CardWork`.
unsafe impl Send for CardStamps {}

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
    /// Looked at by `crate::picked`, and not declared: what is found changed
    /// there was written through a view nobody declared. Not landed.
    picked: bool,
    /// Of a cover ([`heat`]): the first submission that owed the piece; 0
    /// for a declared range.
    owed_since: u64,
    /// With [`lean_on`]: pieces left by earlier compares that this
    /// submission's sends hash again, compared ahead of the sends in a list
    /// of their own (`heat::Lean::ahead`), not by the compare after its lists.
    ahead: bool,
}

impl CardPlan {
    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results.
    fn picked_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.picked) {
            let changed = (0..r.span.pieces).find(|p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
            if let Some(p) = changed {
                crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
            }
        }
    }
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    sent_as: u64,
    /// With [`upcheck`]: the look at what it sent up.
    looks: Option<upcheck::Looks>,
    /// With [`send`]: the memory its sends come from.
    sends: Option<send::Memory>,
    /// With [`card_pass_time`]: the timestamp pairs its lists took, and
    /// whether each is the compare's.
    stamped: Vec<(u64, bool)>,
    /// With [`card_pass_split`]: the pairs around the sends and around the
    /// hash passes of its list that sends up.
    split: Option<(u64, u64)>,
    /// The submission it is for (of a cover the thread that lands flights
    /// made: the last one started then).
    number: u64,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
    /// Reads a CPU-written linear movie plane into a per-list upload buffer.
    Plane((usize, usize), Box<dyn Fn() + Send>),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Buffers of [`held_buffer`], with their bytes and kind.
    uploads: Vec<(Chunk, u64, usize)>,
    /// Standalone upload footprints kept through this list's fence (movie planes).
    plane_uploads: Vec<(Chunk, u64)>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Deduplication set for [`HostList::keep`] when `VICTORY_KEEP_DEDUP` /
    /// `@keep_dedup=1` is active (keyed by COM interface pointer).
    kept_seen: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// The pipelines [`HostList::bind_pipeline`] kept, by address.
    bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    gpu_written: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    filled: std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Aliased dynamic CBV slots (`@cbv_dedup=1`): primary `(heap, slot)` ->
    /// additional `(heap, slot)`s sharing the same `Step::Fill` upload bytes so
    /// `card_steps` redirects every alias slot if a GPU flight wrote the source.
    cbv_aliases: std::collections::HashMap<(usize, u32), Vec<(usize, u32)>, std::hash::BuildHasherDefault<AddressHash>>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Last GPU source copied into each aliased host texture in this list.
    texture_aliases: ByCopy<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    indirect_readable: usize,
    /// Title memory shaders of this recording were declared to write, through
    /// any host copy of it ([`ShaderSpans`]).
    shader_spans: ShaderSpans,
    /// Declarations of shader writes in this recording so far.
    shader_marks: u64,
}

/// Adds the written range `span` with `mark` to `spans`: one already there
/// takes the newer mark (the title declares the same views draw after draw).
fn note_span(spans: &mut Vec<(usize, usize, u64)>, span: (usize, usize), mark: u64) {
    match spans.iter_mut().rev().find(|s| (s.0, s.1) == span) {
        Some(s) => s.2 = mark,
        None => spans.push((span.0, span.1, mark)),
    }
}

/// Whether a range of `spans` written after `mark` meets `[from, to)`.
fn written_since(spans: &[(usize, usize, u64)], (from, to): (usize, usize), mark: u64) -> bool {
    spans.iter().any(|&(a, b, m)| m > mark && a < to && from < b)
}

/// Title memory ranges declared written, each with the mark of its latest
/// declaration: by the 1 MiB pieces they meet, and those wider than
/// [`ShaderSpans::WIDE`] pieces in one list. By title address, not by host
/// copy: a culling pass may write through another copy of the bytes than the
/// one the arguments are read from (ScarlettPort d508077).
#[derive(Default)]
struct ShaderSpans {
    pieces: std::collections::HashMap<usize, Vec<(usize, usize, u64)>, std::hash::BuildHasherDefault<AddressHash>>,
    wide: Vec<(usize, usize, u64)>,
}

impl ShaderSpans {
    const PIECE: usize = 1 << 20;
    const WIDE: usize = 16;

    fn note(&mut self, (from, to): (usize, usize), mark: u64) {
        if to <= from {
            return;
        }
        let (first, last) = (from / Self::PIECE, (to - 1) / Self::PIECE);
        if last - first >= Self::WIDE {
            note_span(&mut self.wide, (from, to), mark);
            return;
        }
        for piece in first..=last {
            note_span(self.pieces.entry(piece).or_default(), (from, to), mark);
        }
    }

    fn since(&self, (from, to): (usize, usize), mark: u64) -> bool {
        if to <= from {
            return false;
        }
        written_since(&self.wide, (from, to), mark)
            || (from / Self::PIECE..=(to - 1) / Self::PIECE)
                .any(|piece| self.pieces.get(&piece).is_some_and(|spans| written_since(spans, (from, to), mark)))
    }
}

#[cfg(test)]
mod shader_span_tests {
    use super::{ShaderSpans, note_span, written_since};

    #[test]
    fn spans_are_found_by_address_across_pieces() {
        let mut spans = ShaderSpans::default();
        spans.note((0x10_0000 - 8, 0x10_0000 + 8), 1);
        spans.note((0, 64 << 20), 2);
        assert!(spans.since((0x10_0000, 0x10_0004), 0));
        assert!(spans.since((0xff_fff8, 0xff_fffc), 0));
        assert!(!spans.since((0x10_0000, 0x10_0004), 2));
        assert!(spans.since((5 << 20, (5 << 20) + 4), 1), "the wide span");
        assert!(!spans.since((65 << 20, (65 << 20) + 4), 0));
    }

    #[test]
    fn writes_after_a_mark_are_told_from_those_before() {
        let mut spans = Vec::new();
        note_span(&mut spans, (0x100, 0x200), 1);
        note_span(&mut spans, (0x400, 0x500), 2);
        assert!(!written_since(&spans, (0x100, 0x110), 1), "written at the mark, not after");
        assert!(written_since(&spans, (0x100, 0x110), 0));
        assert!(written_since(&spans, (0x4f0, 0x600), 1));
        assert!(!written_since(&spans, (0x200, 0x400), 0), "between the ranges");
        note_span(&mut spans, (0x100, 0x200), 3);
        assert_eq!(spans.len(), 2);
        assert!(written_since(&spans, (0x1f0, 0x1f4), 2));
    }
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: Chunk, size: u64, kind: usize) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push((buffer, size, kind));
    }

    /// Clears all collections in place (preserving heap capacities across list
    /// resets) when `VICTORY_RESET_REUSE` / `@reset_reuse=1` is active.
    fn clear_reuse(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
        self.copies.clear();
        self.uploads.clear();
        self.upload_bytes = 0;
        self.kept.clear();
        self.kept_seen.clear();
        self.bound.clear();
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
        self.cbv_aliases.clear();
        self.textures.clear();
        self.writes.clear();
        self.backs.clear();
        self.back_wanted.clear();
        self.texture_backs.clear();
        self.budget_zeroed = false;
        self.indirect_readable = 0;
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    fn title_written(&mut self) {
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.plane_uploads));
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
        // Fields drop only after this returns: a Step::Fill's buffer clone
        // (card steps) would make give_held see 2 references and let every
        // upload go (RAZDA4A 6dcc3202).
        self.copies.clear();
        self.kept.clear();
        give_held(std::mem::take(&mut self.uploads));
        if !self.texture_backs.is_empty() || !self.backs.is_empty() {
            give_read_backs(self.texture_backs.drain(..).map(|b| b.buffer).chain(self.backs.drain(..).map(|(b, ..)| b)));
        }
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// Whether the pieces the relay fetches from the card's memory come over the
/// card's copy queue (`VICTORY_RELAY_COPY=1`) and not over the queue that
/// draws.
///
/// On the drawing queue a fetch runs behind whatever was sent meanwhile,
/// and with the relay that is most of a frame: the thread that lands flights
/// stood 48 ms of a 120 ms frame waiting for seven fetches of 94 MB in all,
/// a few milliseconds of copying, and everything that waits for a landing
/// (the title's fences, reads of memory flights may write) waited with it.
///
/// What changes: the fetch runs when its flights are done and beside later
/// submissions, so of the sends of title bytes it is only known to have run
/// behind those its own flights ran behind (`CardPlan::sent_as`). Bytes sent
/// later are left out of the merge (`Shadow::card_merge_relay`): they are
/// the title's, newer than what the flights wrote. A later flight's bytes
/// may be in what is fetched, as before.
/// Which queue the relay uses to fetch pieces from the card's memory
/// (`VICTORY_RELAY_COPY`):
/// - unset or `0`: the drawing queue (Direct; default, unchanged).
/// - `1`: the card's Copy queue (`D3D12_COMMAND_LIST_TYPE_COPY`).
/// - `2` (or `compute`): an async Compute queue (`D3D12_COMMAND_LIST_TYPE_COMPUTE`),
///   bypassing Direct-queue waits without using the SDMA Copy engine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RelayCopyQueue {
    Direct,
    Copy,
    Compute,
}

fn parse_relay_copy_mode(raw: Option<&str>) -> RelayCopyQueue {
    match raw.map(str::trim) {
        Some("1") => RelayCopyQueue::Copy,
        Some("2") | Some("compute") => RelayCopyQueue::Compute,
        _ => RelayCopyQueue::Direct,
    }
}

fn relay_copy_mode() -> RelayCopyQueue {
    static MODE: OnceLock<RelayCopyQueue> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_relay_copy_mode(std::env::var("VICTORY_RELAY_COPY").ok().as_deref());
        if mode == RelayCopyQueue::Compute {
            tracing::info!("relay card readbacks use an async compute queue (VICTORY_RELAY_COPY=2)");
        }
        mode
    })
}

fn relay_copy() -> bool {
#[cfg(test)]
    *ON.get_or_init(|| match std::env::var_os("VICTORY_RELAY_COPY") {
        Some(v) => v != "0",
        None => relay_exact(),
    })
}

/// The relay's fetches with adjacent pieces of one copy joined into one
/// `CopyBufferRegion` (`VICTORY_RELAY_COPY_RUNS=0`: one per piece); the
/// pieces stay as they are for the merges. RAZDA4A-XEN 314a6e5a.
fn relay_copy_runs<T>(
    pieces: &[(std::sync::Arc<T>, usize, usize, u64)],
    join: bool,
) -> impl Iterator<Item = (&T, usize, usize, u64)> {
    pieces
        .chunk_by(move |l, r| {
            join && std::sync::Arc::ptr_eq(&l.0, &r.0) && l.2 == r.1 && l.3.checked_add((l.2 - l.1) as u64) == Some(r.3)
        })
        .map(|run| (run[0].0.as_ref(), run[0].1, run[run.len() - 1].2, run[0].3))
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Waits for landings given up with the line empty ([`relay_wait`]), since
/// the start.
static RELAY_IDLE_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<u64>], completed: u64) -> usize {
    line.iter().position(|f| f.is_some_and(|f| f > completed)).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range, in order: all
/// of them flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> Vec<(usize, u32)> {
    let mut pieces: Vec<(usize, u32)> = flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    pieces
}

/// Whether compares read only the declared pieces found changed lately
/// ([`heat`], `VICTORY_CARD_COMPARE_HOT=<D>`; off by default). Only with
/// [`relay`], whose landing thread holds back the flights that owe pieces.
///
/// With [`relay_copy`] too. There a landing's fetch runs at once on the copy
/// queue, beside whatever the drawing queue is still at, and its merge leaves
/// out the title's bytes of sends it is not known to run behind
/// (`CardPlan::sent_as`, `Shadow::card_merge_relay`). A cover's fetch waits for
/// the cover fence, so it runs behind the cover and the flights before it, but
/// not behind its submission's own sends, which come after the cover: a cover
/// is given the sends before them. That it runs beside later flights, which may
/// be at its pieces, is what every fetch on the copy queue meets
/// (`VICTORY_FETCH_CHECK`): a piece a later flight writes is that flight's to
/// look at again, by its compare or by its cover, against the hash the cover
/// stored.
fn heat_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heat::deadline().is_some() && relay();
        if heat::deadline().is_some() {
            tracing::info!(
                on,
                deadline = heat::deadline(),
                hot = heat::hot_span(),
                copy_queue = relay_copy(),
                "compares of copies in the card's memory read only pieces found changed lately (VICTORY_CARD_COMPARE_HOT; \
                 needs the relay)"
            );
        }
        on
    })
}

/// Whether declared ranges are read whole only once in so many submissions
/// ([`heat::every`], `VICTORY_CARD_COMPARE_EVERY=<D>`; off by default).
/// With the relay, whose compares store the hashes they make, and not with
/// [`heat_on`].
fn lean_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heat::every().is_some() && relay() && !heat_on();
        if heat::every().is_some() {
            tracing::info!(
                on,
                every = heat::every(),
                hot = heat::hot_span(),
                ahead = heat::ahead_on(),
                "compares read a declared range whole once in so many submissions and its pieces found changed lately between \
                 (VICTORY_CARD_COMPARE_EVERY; needs the relay, not with VICTORY_CARD_COMPARE_HOT); the pieces they left that \
                 sends hash again are compared ahead of the sends (VICTORY_CARD_COMPARE_EVERY_AHEAD=0: not)"
            );
        }
        on
    })
}

/// The book of [`lean_on`]. Taken after [`QUEUE_ORDER`] and [`CARD_WORK`]
/// where those are held, and by the thread that reads what compares found.
static LEAN: Mutex<Option<heat::Lean>> = Mutex::new(None);

/// Whether a flight that owes pieces is held back from landing until a
/// compare of them has run (`VICTORY_CARD_COMPARE_HOT_HOLD=0`: it lands, and
/// what a later compare finds lands when that has run, at most the deadline
/// of [`heat`] in submissions after the shader wrote it; on by default).
/// Held, every flight waits for the pieces it left for later and the saving
/// is only what several flights declare in common; not held, a piece no
/// shader has written lately is read once a deadline instead of with every
/// flight that declares it (the opening scene: a 182 MB buffer declared
/// whole by seven submissions a frame, 2.4 GB read a frame, 10 ms of the
/// card, for 34 pieces found changed).
fn heat_holds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_CARD_COMPARE_HOT_HOLD").is_none_or(|v| v != "0");
        if !on && heat_on() {
            tracing::info!("flights are not held back for the pieces they left for a later compare (VICTORY_CARD_COMPARE_HOT_HOLD=0)");
        }
        on
    })
}

/// The book of [`heat`]: the owed pieces, the covers on the card, what
/// compares found. Taken after [`QUEUE_ORDER`] and [`CARD_WORK`] where those
/// are held, and inside [`line`]'s lock by the thread that lands flights
/// (which then takes nothing else).
static HEAT: Mutex<Option<heat::Book<std::sync::Weak<crate::shadow::Shadow>, CardPlan>>> = Mutex::new(None);

/// Whether [`Host::card_before`] said covers are not landing (once).
static HEAT_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Pieces owed now ([`heat`]); 0 with it off.
fn heat_owed() -> usize {
    if !heat_on() {
        return 0;
    }
    HEAT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, heat::Book::owed)
}

/// The runs of pieces of `span` (of `shadow`) whose `chosen` says they are
/// read, each as the compare takes it: its first piece, its pieces, and the
/// offsets of the span the pieces hold.
fn chosen_parts(shadow: &crate::shadow::Shadow, span: &crate::shadow::CardSpan, chosen: &[bool]) -> Vec<crate::shadow::CardSpan> {
    let mut parts = Vec::new();
    let mut i = 0u32;
    while i < span.pieces {
        if !chosen.get(i as usize).copied().unwrap_or(true) {
            i += 1;
            continue;
        }
        let from = i;
        while i < span.pieces && chosen.get(i as usize).copied().unwrap_or(true) {
            i += 1;
        }
        parts.push(crate::shadow::CardSpan {
            from: shadow.card_piece(span, from).0 as u32,
            to: shadow.card_piece(span, i - 1).1 as u32,
            first: span.first + from,
            pieces: i - from,
            skew: span.skew,
        });
    }
    parts
}

#[cfg(test)]
mod relay_tests {
    use super::{RelayCopyQueue, flagged_pieces, landable, parse_relay_copy_mode};

    #[test]
    fn relay_copy_mode_parses_direct_copy_and_compute() {
        assert_eq!(parse_relay_copy_mode(None), RelayCopyQueue::Direct);
        assert_eq!(parse_relay_copy_mode(Some("")), RelayCopyQueue::Direct);
        assert_eq!(parse_relay_copy_mode(Some("0")), RelayCopyQueue::Direct);
        assert_eq!(parse_relay_copy_mode(Some("1")), RelayCopyQueue::Copy);
        assert_eq!(parse_relay_copy_mode(Some("2")), RelayCopyQueue::Compute);
        assert_eq!(parse_relay_copy_mode(Some(" 2 ")), RelayCopyQueue::Compute);
        assert_eq!(parse_relay_copy_mode(Some("compute")), RelayCopyQueue::Compute);
    }

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(&line, 4), 0);
        assert_eq!(landable(&line, 5), 3);
        assert_eq!(landable(&line, 6), 5);
        assert_eq!(landable(&line, u64::MAX), 5);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], 0), 2);
        assert_eq!(landable(&[None, Some(9), None], 8), 1);
        assert_eq!(landable(&[], 3), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], 5), 0);
        assert_eq!(landable(&line[3..], 6), 2);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
        let fetch = flagged_pieces(&flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
fn late_most() -> usize {
    if let Some(live) = crate::switch::live_late_wait_lists() {
        return live;
    }
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1)
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// What was taken off it to be done on the card.
    own: Option<card_steps::Taken>,
    /// Shared prelude allocator/lists for this submission (`VICTORY_PRELUDE_BATCH=1`).
    prelude_batch: Option<PreludeBatch>,
    /// Title-memory ranges written when its shader textures are copied back.
    texture_back_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Published ([`split_send`]): what the thread that sends it does.
    handoff: Option<Box<Handoff>>,
}

/// Whether more of a published submission is left to others than the line's
/// thread (on by default with [`split_send`]; `VICTORY_OFF_LINE=0`: as
/// before; switched by `VICTORY_AB` too): the slots its steps on the card
/// fill ([`card_steps::Slots`]) are written by [`sender`], and host lists
/// are closed when they are reset after running (`crate::list::recycle`),
/// not when one is taken for a title's list (`crate::list::detach`).
///
/// Why: the line's thread was 37 of a 39 ms frame (split-now-tl-3): 1.9 ms
/// of it the slots (11,000 a frame, 7 ms on all threads), 1.1 ms closing 127
/// new host lists a frame, each empty. The sender was idle 30 ms. Frames
/// 1.7 ms shorter (split-now-off2-1..3).
///
/// The slots, published: the sender writes them after the submission's
/// heaps' records and before its lists go to the queue, in the order
/// submissions were published, as the slots that wait for textures.
/// - Nothing of the preparing reads host heap slots (what a draw reads
///   through a table it made itself, when recorded), so the next
///   submission's preparing does not wait for them.
/// - Records the title copied before the submission are made first, and
///   the slot after them, as the card's fill comes after them on the
///   console. (Before, the line's thread wrote the slot first and the
///   records' round after it.) In the cell, no slot such a step fills had
///   its title record changed at all (`VICTORY_SLOT_ORDER_COUNT=1`,
///   split-now-cnt-1): the order changed nothing there.
/// - The title writes such a slot again only once the submission ran (its
///   fence), so no later record of its is written over.
/// - A slot two submissions fill is written in their order: both by the
///   sender, or the later one by the line's thread once every published
///   one was sent ([`wait_sent`]).
///
/// The lists: a list taken for a title's list is closed (its next call is a
/// reset). Reset and closed when it is given back, it is taken closed; one
/// taken open (new, or given back with this off) is closed as before, and
/// one taken closed to record into is reset again.
pub(crate) fn off_line() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_OFF_LINE") {
        return on && split_send();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OFF_LINE").is_none_or(|v| v != "0")) && split_send()
}

/// Whether a submission's preparing and its sending are done by two threads
/// in a row (on by default; `VICTORY_SUBMIT_SPLIT=0`: one thread does both,
/// as before): the line's thread prepares the next submission while
/// [`sender`] sends this one. Only with the relay's second stage, its
/// fetches on the copy queue and the sends taken at preparing
/// (`relay_exact`, `relay_copy`, `send::own`).
///
/// One thread did both, 45 of a 47 ms frame (timeline split-tl-1), some 7 ms
/// of it after the submission was prepared: the lists that send to copies
/// in the card's memory and the compare, the wait for the heaps' records,
/// the slots that wait for textures, the lists' sending. Nothing of the next
/// submission's preparing needs those.
///
/// The line's thread prepares as before, takes what goes up to copies in the
/// card's memory (`card_take`, numbered in the queue's order) and puts the
/// placed copies' bytes into their references. Then it *publishes* the
/// submission under the submission lock: its fence value, and its flight,
/// bottom-of-pipe writes and declared ranges in [`LINE`]; the rest goes to
/// [`SENDS`]. The sender takes them in that order, records what was taken
/// (`card_record`), gives the flight its compare plan, waits for the heaps'
/// records, sends the lists and signals the fence value.
///
/// What the next submission's preparing may assume of a published one:
/// - It is in the air. Whatever asks what flights write (the line's ranges,
///   the copies done on the card, bottom-of-pipe writes, `writes_pending`)
///   sees it, so the next one waits for it to land where it would have, or
///   has the card read behind it. Such a wait ends: the relay lands it once
///   the card reached its fence, and the sender needs nothing the waiter
///   holds (below).
/// - Its CPU work is done: title memory its steps wrote, its declared ranges
///   and snapshots, its bytes for copies in the card's memory (taken, so the
///   next one's refreshes of those CPU sides do not reach it), its placed
///   copies' references.
/// - Not done: nothing of it is on the queue, its compare plan is not made
///   (only [`Host::relay_land`] reads it, once the card ran it), its slots
///   that wait for textures are not made, nor (with [`off_line`]) the slots
///   its steps on the card fill.
///
/// Order: no submission of ours goes to the queue ahead of a published one.
/// Every other one (waited for, the present's copy) first waits, under the
/// submission lock, until every one published was sent ([`wait_sent`]), and
/// gets a higher fence value. The relay's fetches go to the copy queue and
/// know their order from their plans' numbers, not from the drawing queue.
///
/// Locks: the sender never takes the submission lock nor waits for the
/// line's thread, only for landings of flights it sent (`card_results_low`)
/// and for the heaps' records' thread. So a holder of the submission lock
/// may wait for published flights to land (a title's thread at a blocking
/// fence wait, a submission that is waited for, the line's thread).
///
/// A published submission is sent or the host fails: the sender alone takes
/// from [`SENDS`] and does every one; a failed send or signal, a lost card or
/// a panic on it is [`fail`], as on the one thread before.
fn split_send() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`); a
    // submission sent here first waits for those published.
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SUBMIT_SPLIT") {
        return on && relay_exact() && relay_copy() && send::own();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_SPLIT").is_none_or(|v| v != "0") && relay_exact() && relay_copy() && send::own())
}

/// What [`Host::submit`] took for copies in the card's memory, for
/// [`Host::card_record`].
struct CardTake {
    declared: Vec<Declared>,
    looked: Vec<crate::picked::Range>,
    sent_as: u64,
    dirty: Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    /// For each of `dirty`, its masks ([`crate::masked`]).
    masked: Vec<Vec<crate::masked::Masked>>,
    whole: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    own: Option<send::Own>,
}

/// A published submission ([`split_send`]), for [`sender`].
struct Handoff {
    /// Its number among the submissions started, and its fence value.
    number: u64,
    fence: u64,
    lists: Vec<Option<ID3D12CommandList>>,
    /// Where each run's lists begin in `lists`, and the runs at which
    /// another part begins.
    firsts: Vec<usize>,
    parts: Vec<usize>,
    take: Option<CardTake>,
    flown: bool,
    heaps: crate::descriptor::SyncedHeaps,
    /// The slots its steps on the card fill ([`off_line`]).
    slots: Option<card_steps::Slots>,
    /// Its lists' preludes, recorded by the sender ([`prelude_off_line`]).
    preludes: Vec<PreludeWork>,
    /// Batched prelude plans to record on the sender into a pooled
    /// `PreludeBatch` ([`prelude_offline_batch`]): `(slot_in_lists, plan, uploads)`.
    prelude_batch_work: Vec<(usize, PreludePlan, Vec<crate::texture::PreludeUpload>)>,
    /// The swap chain the sender presents behind it ([`present_off_line`]).
    present: Option<IDXGISwapChain3>,
}

// SAFETY: D3D12 objects are free-threaded; a handoff is touched by the
// thread that publishes it and then by the sender alone.
unsafe impl Send for Handoff {}

/// With [`split_send`]: the submissions published and not taken by [`sender`]
/// yet, oldest first; how many were published, and how many sent.
static SENDS: Mutex<(std::collections::VecDeque<Box<Handoff>>, u64, u64)> =
    Mutex::new((std::collections::VecDeque::new(), 0, 0));
static SENDS_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// The fence value of the last submission [`sender`] sent.
static SENT_FENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the last frame-rate line, of [`sender`]: submissions sent,
/// microseconds it worked, of them waiting for landings; microseconds other
/// submissions waited for it ([`wait_sent`]).
static SEND_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A submission is published ([`split_send`]): the sender sends it.
fn publish(handoff: Box<Handoff>) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-send".into()).spawn(sender) {
            fail(format_args!("no thread to send prepared submissions (VICTORY_SUBMIT_SPLIT): {e}"));
        }
        tracing::info!("submissions are sent by a thread of their own, the next one prepared meanwhile (VICTORY_SUBMIT_SPLIT=0: not)");
    });
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    sends.0.push_back(handoff);
    sends.1 += 1;
    drop(sends);
    SENDS_MOVED.notify_all();
}

/// Waits until [`sender`] has sent every submission published so far.
fn wait_sent() {
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    if sends.1 == sends.2 {
        return;
    }
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span("waiting for published submissions to be sent");
    while sends.1 != sends.2 {
        sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
    }
    SEND_STATS[3].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Whether the present's copy into the back buffer is published, and
/// [`sender`] makes the swap chain's Present behind it (on by default with
/// [`split_send`] and presents sent ahead, [`late_free_present`];
/// `VICTORY_PRESENT_OFF_LINE=0`: the present's thread sends the copy and
/// presents, as before).
///
/// Why: a submission that thread sends itself goes behind every one
/// published, so it waited for the sender ([`wait_sent`]): at the present,
/// 0.9 times and 1.42 ms a frame in the Series S cell (noop-mc3-tl), the
/// only such wait there; 1.0 to 1.35 ms with the preludes recorded by the
/// sender (noop-prel-ab1, noop-prel-ab2).
///
/// Who presents: the sender, behind the copy's lists and the signal of its
/// fence value, so the Present is behind the copy on the queue as before.
/// - The swap chain is called by one thread at a time. The sender calls
///   only Present. Every other call (`GetCurrentBackBufferIndex`,
///   `GetBuffer`, `ResizeBuffers`; the overlay and the panel make none, and
///   a window resized by the title keeps its buffers) is made under the
///   presenter's lock by a thread that first waited until every present
///   published was made ([`wait_presented`]).
/// - The back buffer a copy is recorded into is the current one, which
///   moves at a Present: that same wait.
/// - At most one present is published and not made: the next one waits for
///   it. That and the Present itself, which blocks the sender at DXGI's
///   frame latency as it blocked the present's thread, hold that thread
///   back: it runs ahead at most one present past where the Present held it
///   before. The flights in the air are held to [`late_most`] as before.
/// - The window: the title's, made and pumped by the title's thread that
///   called `CreateWindowExW` (victory-hle's `lifecycle`), or ours, made and
///   pumped by "victory-window", which waits for nothing. The swap chain is
///   windowed (DXGI's Alt+Enter off; full screen is the title's window
///   restyled by its own thread), so a Present makes no mode change. The
///   title's threads waited for the present's thread at presents and for
///   the sender at fences of published flights before this as well.
fn present_off_line() -> bool {
    crate::toggled!("VICTORY_PRESENT_OFF_LINE") && split_send()
}

/// Presents [`sender`] made ([`present_off_line`]).
static PRESENTS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Waits until [`sender`] has made `n` presents ([`present_off_line`]).
fn wait_presented(n: u64) {
    if PRESENTS_MADE.load(Ordering::Acquire) >= n {
        return;
    }
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span("waiting for the last present to be made");
    // The sender counts a present before it counts its submission sent,
    // which it does under this lock.
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    while PRESENTS_MADE.load(Ordering::Acquire) < n {
        sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
    }
    SEND_STATS[3].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// The thread that sends published submissions ([`split_send`]), in order.
fn sender() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    crate::cores::keep_on_fast_cores("victory-send");
    // It does work the line of the title's submissions waits for.
    crate::queue::no_drain_here();
    let Some(host) = host() else {
        return;
    };
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loop {
            let handoff = {
                let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(handoff) = sends.0.pop_front() {
                        break handoff;
                    }
                    sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
                }
            };
            host.send_published(*handoff);
            SENDS.lock().unwrap_or_else(|e| e.into_inner()).2 += 1;
            SENDS_MOVED.notify_all();
        }
    }));
    if ended.is_err() {
        // Nothing published would ever be sent, nor land.
        fail(format_args!("the thread that sends prepared submissions panicked (VICTORY_SUBMIT_SPLIT)"));
    }
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    own: Option<card_steps::Taken>,
    prelude_batch: Option<PreludeBatch>,
    texture_back_ranges: Vec<(usize, usize)>,
}

/// One thing in the line of what waits for the card, in order.
// A flight is the common case and lives here by value; boxing it would cost an allocation per
// submission for the rarer, smaller variants' sake.
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`card_steps`]: what the flights being landed write.
    landing: Vec<card_steps::Writer>,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    lists: 0,
    target: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    ranges.dedup_by(|next, previous| {
        if next.0 <= previous.1 {
            previous.1 = previous.1.max(next.1);
            return true;
        }
        false
    });
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let (written, copies) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copies(&line))
    };
    blocked_by(&written, runs, true).or_else(|| card_steps::copied_read(&copies, runs).then_some(WHY_READ))
}

/// Whether a small fill of upload memory, or copy of a title buffer, goes on without waiting for
/// flights when the title itself wrote the memory since they were given it
/// (`VICTORY_FILL_TITLE=1`; off by default).
///
/// The title's 174 MB heap is declared written as a whole (a root view has
/// no size), and the title keeps a ring of constants in it: one fill of 480
/// bytes a frame, at a new place each time, waited for every flight's
/// copy-back, some 30 ms of a 130 ms frame (run blame1: 38 of the 40 waits
/// named). The title writes those bytes just before the draw that reads
/// them, which takes the block's guard off ([`crate::watch::written_since_taken`]).
///
/// Or no shader's write went into that page in the last 600 frames
/// ([`crate::watch::landed_lately`]): the first alone left two thirds of
/// the wait, for constants at the end of a 64 KiB page that the title wrote
/// before the page was taken.
///
/// What can go wrong: a constant a flight's shader really writes, in a
/// block that the title (or an earlier flight's copy-back) also wrote, or
/// for the first time, is read as it was before that flight.
fn fill_is_titles(src: usize, len: usize) -> bool {
    const SMALL: usize = 64 << 10;
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_TITLE").is_some_and(|v| v == "1"));
    on && len <= SMALL && (crate::watch::written_since_taken(src, len) || !crate::watch::landed_lately(src, len, 600))
}

/// Whether a small placed copy (<= 64 KiB) into bytes that flights in the air
/// may write is taken for the title's own (`VICTORY_PLACED_TITLE=1` or live
/// `@placed_title=1`, default OFF): title memory takes it at submission so
/// CPU fills reading its destination do not stall waiting for every flight.
/// `VICTORY_PLACED_UNDECLARED=0` disables the undeclared-destination shortcut.
fn placed_is_titles(dst: usize, len: usize, declared: bool) -> bool {
    crate::live_off!(crate::switch::LiveFlag::PlacedTitle, "VICTORY_PLACED_TITLE")
        && placed_is_titles_rule(
            len,
            declared,
            || crate::toggled!("VICTORY_PLACED_UNDECLARED"),
            || crate::watch::landed_lately(dst, len, 600),
        )
}

/// Destination rule of [`placed_is_titles`], evaluating predicates lazily.
fn placed_is_titles_rule(
    len: usize,
    declared: bool,
    undeclared: impl FnOnce() -> bool,
    landed_lately: impl FnOnce() -> bool,
) -> bool {
    const SMALL: usize = 64 << 10;
    len <= SMALL && ((!declared && undeclared()) || !landed_lately())
}

/// Diagnostics: the waits for flights, by what waited, why it was not done
/// on the card ([`card_steps`]), its bytes, and the declared write it lies
/// in (start, bytes).
#[cfg(feature = "diagnostics")]
type Blamed = (&'static str, &'static str, usize, usize, usize);
/// How often and how long, and the address the last one read.
#[cfg(feature = "diagnostics")]
static BLAME: Mutex<Option<std::collections::HashMap<Blamed, (u64, u64, usize)>>> = Mutex::new(None);
/// What the wait that comes next is for, and why not on the card.
#[cfg(feature = "diagnostics")]
static BLAMED: Mutex<(Option<(Blamed, usize)>, &'static str)> = Mutex::new((None, ""));

/// Diagnostics: shader writes declared over a megabyte or more: the range
/// (from, to) and what declares it ([`wide_write`]): how often, and its
/// shaders.
#[cfg(feature = "diagnostics")]
static WIDE_WRITES: Mutex<Option<std::collections::HashMap<(usize, usize, usize), (u64, String)>>> = Mutex::new(None);

/// Diagnostics: a draw or dispatch declares that it writes `len` bytes at
/// `address`, through a root view of `pipeline`, a view in a table (0) or a
/// raw address (1).
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_write(address: u64, len: u64, pipeline: usize) {
    if len < 1 << 20 {
        return;
    }
    let mut all = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = all
        .get_or_insert_with(Default::default)
        .entry((address as usize, (address + len) as usize, pipeline))
        .or_insert_with(|| {
            let shaders = match pipeline {
                0 => "a view in a table".into(),
                1 => "a raw address".into(),
                p => crate::pipeline::host_pipeline(p as crate::object::This).map_or_else(String::new, |p| {
                    p.stages.iter().map(|s| s.shader.hash.to_string()).collect::<Vec<_>>().join("+")
                }),
            };
            (0, shaders)
        });
    e.0 += 1;
}

#[cfg(feature = "diagnostics")]
fn blame(kind: &'static str, written: &[(usize, usize)], at: usize, len: usize) {
    let i = written.partition_point(|r| r.1 <= at);
    let (from, to) = written.get(i).copied().unwrap_or((0, 0));
    let mut blamed = BLAMED.lock().unwrap_or_else(|e| e.into_inner());
    let why = blamed.1;
    blamed.0 = Some(((kind, why, len, from, to - from), at));
}

/// Why [`card_steps`] left the submission to the wait that comes next.
#[cfg(feature = "diagnostics")]
fn refused(why: &'static str) {
    *BLAMED.lock().unwrap_or_else(|e| e.into_inner()) = (None, why);
}

/// The wait that comes next is for these ranges ([`stale_under_flights`]).
#[cfg(feature = "diagnostics")]
fn blame_stale(stale: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
    if let Some((shadow, from, _)) = stale.first() {
        let (start, len) = shadow.span();
        let key = ("title memory changed under shader writes", crate::shadow::stale_why(), 0, start as usize, len as usize);
        BLAMED.lock().unwrap_or_else(|e| e.into_inner()).0 = Some((key, *from));
    }
}

/// The wait for what [`blame`] last named, or a wait of another reason than
/// title memory read, took `us`.
#[cfg(feature = "diagnostics")]
fn blamed(why: usize, us: u64) {
    let (named, refused) = std::mem::take(&mut *BLAMED.lock().unwrap_or_else(|e| e.into_inner()));
    let (key, at) = match (why, named) {
        (WHY_READ | WHY_STALE, Some(named)) => named,
        (WHY_READ, None) => (("a host copy of what a copy done on the card wrote", refused, 0, 0, 0), 0),
        _ => {
            let kind = match why {
                WHY_SYNC => "a synchronous submission, a present or the sweep",
                WHY_VALUE => "a memory value",
                WHY_STALE => "title memory changed under shader writes",
                WHY_RUN => "a step of ours",
                WHY_MOST => "lists in the air",
                WHY_FENCE => "a blocking fence wait",
                _ => "another reason",
            };
            ((kind, "", 0, 0, 0), 0)
        }
    };
    let mut all = BLAME.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry(key).or_default();
    *e = (e.0 + 1, e.1 + us, at);
}

/// For the frame-rate line: the five that waited longest.
#[cfg(feature = "diagnostics")]
fn log_blame(frames: f64) {
    let all = BLAME.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let wide = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, (_, us, _))| std::cmp::Reverse(*us));
    for ((kind, why, len, from, size), (n, us, at)) in all.into_iter().take(5) {
        // The passes that declare it written, the ones that do so most.
        let mut passes: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        for ((a, b, _), (n, shaders)) in &wide {
            if *a < at + len && at < *b {
                *passes.entry(shaders).or_default() += n;
            }
        }
        let mut passes: Vec<(&str, u64)> = passes.into_iter().collect();
        passes.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
        let passes: Vec<String> =
            passes.into_iter().take(5).map(|(shaders, n)| format!("{shaders} {:.1}x", n as f64 / frames)).collect();
        tracing::info!(
            "waited for flights, per frame: {:.1} ms in {:.2} waits for {kind} +{len:#x} (last at {at:#x}), in shader writes declared \
             over {from:#x}+{size:#x} (declared per frame over a megabyte or more there, by shader: {}){}{why}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            passes.join(", "),
            match (why.is_empty(), kind) {
                (true, _) => "",
                (_, "title memory changed under shader writes") => "; not put in under them: ",
                _ => "; not done on the card: ",
            },
        );
    }
}

/// Whether flights that write `written` stop a read of `len` bytes at `src`.
fn read_blocked(written: &[(usize, usize)], src: usize, len: usize) -> bool {
    touches(written, src, src + len) && !fill_is_titles(src, len)
}

/// Whether they stop a title buffer copy, and if so whether by its source.
fn copy_blocked(written: &[(usize, usize)], dst: usize, src: usize, len: usize) -> Option<bool> {
    let read = read_blocked(written, src, len);
    (read || touches(written, dst, dst + len)).then_some(read)
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
/// View-memory refresh ranges in `runs` for [`crate::watch::guard_ahead`]
/// (`VICTORY_GUARD_BATCH` / `@guard_batch=1`).
fn guarded_refreshes(runs: &[&HostList]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, at, len) = step
                && shadow.guarded_copy()
                && out.last() != Some(&(*at, *at + *len))
            {
                out.push((*at, *at + *len));
            }
        }
    }
    out
}

fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    // Destinations of copies at their place, if a step reads them.
    let mut placed: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    if let Some(_read) = copy_blocked(written, dst, src, len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            if _read {
                                blame("a buffer copy's source", written, src, len);
                            } else {
                                blame("a buffer copy's destination", written, dst, len);
                            }
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    if read_blocked(written, src, len) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a fill of upload memory", written, src, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a texture", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Plane((at, len), _) => {
                    if touches(written, at, at.saturating_add(len)) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a movie plane", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Run(_) => return Some(WHY_RUN),
                Step::Placed(p) => match p.waits(written) {
                    place::Waits::No => {}
                    place::Waits::ForReaders => placed.push((p.dst, p.dst + p.len)),
                    place::Waits::Yes => {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a buffer copy at its place", written, p.src, p.len);
                        }
                        return Some(WHY_READ);
                    }
                },
                Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(..) => {}
            }
        }
    }
    (!placed.is_empty() && place::read_by(runs, placed)).then_some(WHY_READ)
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList]) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    // Where each copy is in it, if shaders may be writing it (none begins to
    // while this runs): a frame has 20,000 refreshes of some 4,500 copies.
    let mut places: ByCopy<Option<usize>> = ByCopy::default();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, address, len) = step {
                let place = places.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| {
                    shadow.writes_pending().then(|| {
                        spans.push((shadow.clone(), *address, *address + *len));
                        spans.len() - 1
                    })
                });
                if let Some(i) = *place {
                    let s = &mut spans[i];
                    (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len));
                }
            }
        }
    }
    if late_exact() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. At most this
        // many changed runs go up to copies in the card's memory, each a
        // copy of its own there. With [`card_steps`] the pages of the
        // title's ring of constants come here too, which were waited for
        // before: hundreds of short runs each, at about 1.5 us a run.
        let mut runs_left = if card_steps::stage() > 0 { 4096 } else { 512 };
        spans.retain(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left));
        return spans;
    }
    spans.retain(|(shadow, from, to)| shadow.stale_under_writes(*from, *to - *from));
    spans
}

/// How many parts of submissions, and lists, the line's thread gives to the
/// host as one (`VICTORY_JOIN_PARTS=<n>`; off by default, 1; `VICTORY_JOIN_LISTS`,
/// 48).
///
/// The idea is fxceless/victory-fork's, commit 39731795 (GPL-3.0-or-later, as
/// this): the title's lists wait for memory values, which cuts a frame into
/// some 29 parts, each prepared on its own: the write watch asked, the heaps'
/// records, the title's bytes under the flights' writes, a list that sends
/// what changed and one that compares. (Run submit-1, the dorm, 12 of 28 parts
/// joined, eight at most: the thread works 51.4 ms a frame instead of 54.8, the
/// frame is 0.6 to 3 ms shorter.) What differs here: the parts are taken
/// off one queue's entries of the line (`crate::queue`), still go to the queue
/// in calls of their own, and everything they refresh is brought up to date in
/// front of the first ([`refresh_front`], without which a later part's title
/// bytes under an earlier part's declared writes would go missing).
pub(crate) fn joins() -> (usize, usize) {
    if ahead_of_writes() { joins_asked() } else { (1, 1) }
}

fn joins_asked() -> (usize, usize) {
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    let of = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let (parts, lists) = *MOST.get_or_init(|| (of("VICTORY_JOIN_PARTS").unwrap_or(1).max(1), of("VICTORY_JOIN_LISTS").unwrap_or(48).max(1)));
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_PARTS") {
        return (if on { 8 } else { 1 }, lists);
    }
    if parts == 1 && crate::live_off!(crate::switch::LiveFlag::SubmitCoalesce, "VICTORY_SUBMIT_COALESCE") {
        return (8, lists);
    }
    (parts, lists)
}

/// Whether the title memory a list's shader textures are copied back to
/// ([`crate::texback`]) counts as written by it until its submission lands,
/// like its other read backs: a part joined behind it no longer prepares its
/// CPU reads there before the bytes land, and the card's steps no longer take
/// a host copy's stale bytes of it ([`card_steps`]). Without it, sporadic
/// wrong data or flicker. `VICTORY_TEXTURE_BACK_ORDER=0`: as before.
fn texture_back_order() -> bool {
    crate::toggled!("VICTORY_TEXTURE_BACK_ORDER")
}

/// Whether the part `next` can be prepared together with `ahead`, which goes
/// before it and has not been sent: nothing done on the CPU for it reads what
/// those give their shaders, write back or write when they are done, and it
/// changes no title memory that they read ([`Step::Copy`], [`Step::Run`]).
pub(crate) fn joinable<'a>(ahead: impl Iterator<Item = &'a HostList>, next: &[&HostList]) -> bool {
    if next.iter().any(|l| l.deferred().copies.iter().any(|s| matches!(s, Step::Copy(..) | Step::Run(_)))) {
        return false;
    }
    let ahead: Vec<&HostList> = ahead.collect();
    let mut written: Vec<(usize, usize)> = declared_writes(&ahead).into_iter().flat_map(|(_, ranges)| ranges).collect();
    for list in &ahead {
        let deferred = list.deferred();
        written.extend(deferred.writes.iter().map(|&(at, _, bytes)| (at, at + bytes)));
        written.extend(deferred.backs.iter().map(|&(_, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row)));
        if texture_back_order() {
            written.extend(deferred.texture_backs.iter().map(crate::texback::Back::range));
        }
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, written);
    blocked_by(&joined, next, false).is_none()
}

/// Whether a bottom-of-pipe write of `list` meets `wait`.
pub(crate) fn will_meet(list: &HostList, wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    // The last write there says.
    let deferred = list.deferred();
    let last = deferred.writes.iter().rev().find(|(at, _, n)| *at < address + bytes && address < *at + *n);
    matches!(last, Some((at, crate::queue::Written::Value(v), n)) if *at == address && *n >= bytes && wait.holds_for(*v))
}

/// Lists and the order they run in.
type Run<T> = (Vec<T>, Vec<usize>);

/// `order`'s first `cut` places and the rest, each with the lists they name;
/// as it was if a list is named on both sides.
fn split<T>(lists: Vec<T>, order: Vec<usize>, cut: usize) -> Result<[Run<T>; 2], Run<T>> {
    let (first, second) = order.split_at(cut);
    if first.is_empty() || second.is_empty() || first.iter().any(|i| second.contains(i)) {
        return Err((lists, order));
    }
    let behind: Vec<bool> = (0..lists.len()).map(|i| second.contains(&i)).collect();
    let place = |i: usize| behind[..i].iter().filter(|&&b| b == behind[i]).count();
    let orders = [first, second].map(|half| half.iter().map(|&i| place(i)).collect::<Vec<_>>());
    let mut halves: [Vec<T>; 2] = [Vec::new(), Vec::new()];
    for (list, behind) in lists.into_iter().zip(&behind) {
        halves[usize::from(*behind)].push(list);
    }
    let [a, b] = halves;
    let [x, y] = orders;
    Ok([(a, x), (b, y)])
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// Whether exact per-fence / per-value waits are active (`@exact_fence_wait=1`
/// or `VICTORY_EXACT_FENCE_WAIT=1`, default OFF; credit Wyrchik).
///
/// When ON (with `relay()`), blocking fence waits (`SetEventOnCompletion(v, NULL)`),
/// memory-value waits (`late_met`), and `VICTORY_BVH_SIZES_WAIT=1` waits wake as
/// soon as the target fence/value/submission lands instead of draining all newer
/// unrelated GPU flights behind `host.submitted.lock()`.
#[inline(always)]
pub(crate) fn exact_fence_wait_on() -> bool {
    crate::live_off!(crate::switch::LiveFlag::ExactFenceWait, "VICTORY_EXACT_FENCE_WAIT")
}

/// Exact wait counters since the last frame-rate line:
/// `[0]` fence early wakeups, `[1]` value early wakeups, `[2]` newer flights skipped.
static EXACT_WAIT_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether any in-flight landing or queued item in `line` may write `[addr, end)`.
fn line_may_write(line: &Line, addr: usize, end: usize) -> bool {
    if touches(&line.written, addr, end) {
        return true;
    }
    line.in_hand
        .iter()
        .map(|&(at, _, n)| (at, n))
        .chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, _, n) => Some((*at, *n)),
            _ => None,
        }))
        .any(|(at, n)| at < end && addr < at.saturating_add(n))
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    if exact_fence_wait_on() && late() && relay() {
        let (addr, bytes) = wait.place();
        let end = addr.saturating_add(bytes);
        let early = std::cell::Cell::new(false);
        let skipped = std::cell::Cell::new(0usize);
        relay_wait(WHY_VALUE, |line| {
            let drained = line.line.is_empty() && !line.settling;
            if drained {
                return true;
            }
            if wait.met() || !line_may_write(line, addr, end) {
                let rem = line.line.iter().filter(|l| matches!(l, Late::Run(_))).count();
                if rem > 0 || line.settling {
                    early.set(true);
                    skipped.set(rem);
                }
                return true;
            }
            false
        });
        if early.get() {
            EXACT_WAIT_STATS[1].fetch_add(1, Ordering::Relaxed);
            EXACT_WAIT_STATS[2].fetch_add(skipped.get() as u64, Ordering::Relaxed);
        }
        return wait.met();
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// [`late_met`] without a wait for the card; `None`: it has to be waited for.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return Some(false);
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((at, what, n)),
            _ => None,
        }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return Some(true);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return Some(false);
        }
    }
    None
}

/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let _timed = crate::titletime::begin(crate::titletime::Kind::Settle);
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
#[allow(dead_code)]
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Waits for `fence` to reach `value` (blocking `SetEventOnCompletion(value, NULL)`).
/// With `@exact_fence_wait=1` and `relay()`, wakes as soon as `fence >= value`
/// without holding `host.submitted` or draining newer unrelated GPU flights.
pub(crate) fn settle_for_fence_value(fence: crate::object::This, value: u64) {
    if exact_fence_wait_on() && late() && relay() {
        let early = std::cell::Cell::new(false);
        let skipped = std::cell::Cell::new(0usize);
        relay_wait(WHY_FENCE, |line| {
            let drained = line.line.is_empty() && !line.settling;
            if drained {
                return true;
            }
            if crate::fence::completed(fence) >= value {
                let rem = line.line.iter().filter(|l| matches!(l, Late::Run(_))).count();
                if rem > 0 || line.settling {
                    early.set(true);
                    skipped.set(rem);
                }
                return true;
            }
            false
        });
        if early.get() {
            EXACT_WAIT_STATS[0].fetch_add(1, Ordering::Relaxed);
            EXACT_WAIT_STATS[2].fetch_add(skipped.get() as u64, Ordering::Relaxed);
        }
        return;
    }
    settle_now(WHY_FENCE);
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle_landed`): what
/// their commands named waits [`bury_lag`] submissions more ([`retire`]);
/// the lists and their allocators are used again at once.
fn land() {
    let landed = std::mem::take(&mut line().landed);
    for (lists, order) in landed {
        crate::list::recycle_landed(lists, &order);
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    crate::cores::keep_on_fast_cores("victory-late-wait");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            let mut helping = crate::timeline::span("helper: landed lists reset and given back");
            land();
            helping.next("helper: looking at what queues hold");
            crate::queue::release_held(false);
            // After what queues hold: a queue waiting on it is not held up
            // by the drops (tens of ms a frame in heavy scenes).
            if relay() && bury_aside() {
                helping.next("helper: retired objects dropped");
                bury(FINISHED.load(Ordering::Acquire));
            }
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        // SAFETY: our fence and event.
        unsafe {
            if host.fence.SetEventOnCompletion(target, event).is_ok() {
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                WaitForSingleObject(event, INFINITE);
            }
        }
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// Threads in [`relay_wait`] now.
static RELAY_WAITERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span(match why {
        WHY_SYNC => "waiting for landings: everything (a present, the sweep)",
        WHY_VALUE => "waiting for landings: a memory value",
        WHY_STALE => "waiting for landings: title memory changed under shader writes",
        WHY_READ => "waiting for landings: title memory read",
        WHY_MOST => "waiting for landings: lists in the air",
        WHY_FENCE => "waiting for landings: a blocking fence wait",
        _ => "waiting for landings: another reason",
    });
    // (The thread that lands flights then covers owed pieces at once, `heat`.)
    RELAY_WAITERS.fetch_add(1, Ordering::AcqRel);
    while !done(&line) {
        // Nothing left to land: no landing would wake this again (a range
        // still pending that no flight in the line holds). The caller
        // falls back to its own settle.
        if line.line.is_empty() && !line.settling {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            RELAY_IDLE_WAITS.fetch_add(1, Ordering::Relaxed);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(why, "a wait for landings found the line empty and its wait not met; given up (counted in idle waits)");
            }
            break;
        }
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    RELAY_WAITERS.fetch_sub(1, Ordering::AcqRel);
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    blamed(why, us);
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    /// With [`relay_copy`]: the card's copy queue, which `list` is for.
    queue: Option<ID3D12CommandQueue>,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
    /// Pieces caught while a later flight was writing them.
    suspects: torn::Suspects,
    /// What earlier fetches brought of flights not landed yet.
    had: crate::land::Had,
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    crate::cores::keep_on_fast_cores("victory-relay");
    // (The submitting thread waits for landings; `VICTORY_RELAY_PRIORITY`.)
    let mut priority = crate::cores::Priority::of_relay();
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch: Option<RelayFetch> = None;
    // With `heat_on`: the fence behind the compares of owed pieces. Made
    // with the card copies' work (`Host::card_ready`), which comes with the
    // first copy in the card's memory, after this thread started: asked for
    // until it is there. (Taken once here, it stayed missing for good in
    // run prisao-s-hotb, and flights landed without their covers.)
    let mut cover_fence: Option<ID3D12Fence> = None;
    /// What the thread does next, besides landing.
    enum Wait {
        /// The host's fence reaches the value (a flight has run).
        Card(u64),
        /// The cover fence reaches the value (`heat`).
        Cover(u64),
        /// A flight owes pieces nothing will cover soon: cover them.
        Force,
    }
    loop {
        priority.keep();
        if cover_fence.is_none() && heat_on() {
            cover_fence = host.card_cover_fence();
        }
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<u64>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some(flight.fence),
                        _ => None,
                    })
                    .collect();
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                let run = landable(&fences, completed);
                let mut n = run;
                // With `heat`: a flight that owes pieces lands no earlier
                // than a compare of them has run (and its results with it).
                let mut covers = Vec::new();
                let mut held = heat::Hold::Free;
                if heat_on() {
                    // Without the fence yet no cover counts as done: a flight
                    // that owes waits (`Wait::Cover` asks for it again).
                    // SAFETY: a plain query.
                    let done = cover_fence.as_ref().map_or(0, |fence| unsafe { fence.GetCompletedValue() });
                    let mut book = HEAT.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(book) = book.as_mut() {
                        let mut last = None;
                        for (i, item) in line.line[..run].iter().enumerate() {
                            if let Late::Run(flight) = item {
                                if heat_holds() {
                                    held = book.hold(flight.number, done);
                                }
                                if held != heat::Hold::Free {
                                    n = i;
                                    break;
                                }
                                last = Some(flight.number);
                            }
                        }
                        if let Some(last) = last.filter(|_| n > 0) {
                            covers = book.take_landed(last, done);
                        }
                    }
                }
                if n == 0 {
                    break Err(match held {
                        // The first thing is a flight the card has not run.
                        heat::Hold::Free => Wait::Card(fences[0].unwrap_or(0)),
                        heat::Hold::Cover(value) => Wait::Cover(value),
                        // Nothing more is coming that the card has not run,
                        // or someone waits for this: no point in waiting.
                        heat::Hold::Uncovered if run == fences.len() || RELAY_WAITERS.load(Ordering::Acquire) > 0 => Wait::Force,
                        // Later submissions may take the pieces when due.
                        heat::Hold::Uncovered => Wait::Card(fences[run..].iter().flatten().next().copied().unwrap_or(0)),
                    });
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                }
                break Ok((items, covers));
            }
        };
        match next {
            Ok((items, covers)) => host.relay_land(items, covers, &mut fetch),
            Err(Wait::Force) => {
                heat::count(heat::stat::HELD, 1);
                host.card_cover_all();
            }
            Err(Wait::Cover(value)) => {
                heat::count(heat::stat::HELD, 1);
                let waiting = std::time::Instant::now();
                // SAFETY: the cover fence and this thread's event.
                let waited = cover_fence.as_ref().map(|fence| unsafe {
                    fence.SetEventOnCompletion(value, event).map(|()| {
                        WaitForSingleObject(event, INFINITE);
                    })
                });
                if !matches!(waited, Some(Ok(()))) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                heat::count(heat::stat::HELD_US, waiting.elapsed().as_micros() as u64);
            }
            Err(Wait::Card(target)) => {
                let waiting = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                // SAFETY: the host's fence and this thread's event.
                let waited = unsafe {
                    host.fence.SetEventOnCompletion(target, event).map(|()| {
                        WaitForSingleObject(event, INFINITE);
                    })
                };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards). In two steps:
/// what is to be looked through and what of it differs ([`RelayBack::look`],
/// which needs nothing that the fetch from the card's memory brings), and
/// the merge.
struct RelayBack {
    work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    found: Option<Vec<Vec<(usize, usize)>>>,
}

fn relay_hand_back(back: &[Declared]) -> RelayBack {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        // Write-combined title memory (`crate::wc`): counted, and left out if
        // asked.
        let base = shadow.span().0 as usize;
        spans.retain(|&(from, to)| {
            let wc = crate::wc::overlap(base + from, to - from);
            crate::wc::count(crate::wc::SCAN, (to - from) as u64);
            crate::wc::count(crate::wc::SCAN_WC, wc as u64);
            if crate::wc::skip_on() && wc == to - from && wc > 0 {
                crate::wc::count(crate::wc::SKIPPED_SCAN, wc as u64);
                return false;
            }
            true
        });
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    RelayBack { work, found: None }
}

impl RelayBack {
    /// Looks the ranges through, once; its time counts as `stat`.
    fn look(&mut self, stat: usize) {
        if self.work.is_empty() || self.found.is_some() {
            return;
        }
        let scanning = std::time::Instant::now();
        // Looked through without a lock: a piece that changes meanwhile (a
        // later flight writing, the title's bytes going in) is found now or
        // by that flight's landing, and the merge looks again under the
        // lock.
        self.found = Some(crate::shadow::find_all(&self.work));
        crate::land::spent(stat, scanning);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    }

    /// What differs goes into title memory.
    fn merge(mut self) {
        use crate::land;
        self.look(land::stat::SCAN);
        let Some(found) = self.found else {
            return;
        };
        let merging = std::time::Instant::now();
        let mut written: Vec<u64> = Vec::new();
        if land::on() {
            // Pieces in the same block of title memory in one job, in order.
            let pieces: Vec<(usize, usize, usize)> =
                found.iter().enumerate().flat_map(|(i, found)| found.iter().map(move |&(at, n)| (i, at, n))).collect();
            let start = |i: usize| self.work[i].0.span().0 as usize;
            let mut order: Vec<usize> = (0..pieces.len()).collect();
            order.sort_by_key(|&p| (start(pieces[p].0) + pieces[p].1) / crate::land::BLOCK);
            let cut: Vec<(usize, usize)> = order.iter().map(|&p| (start(pieces[p].0) + pieces[p].1, pieces[p].2)).collect();
            let jobs = land::jobs(&cut);
            let put: Vec<std::sync::atomic::AtomicU64> = self.work.iter().map(|_| Default::default()).collect();
            if land::coalesce_on() {
                if !jobs.is_empty() {
                    let mut unique: Vec<(usize, &crate::shadow::Shadow, usize, usize)> = Vec::new();
                    for &(i, at, n) in &pieces {
                        let s = self.work[i].0.as_ref();
                        let ptr = std::sync::Arc::as_ptr(&self.work[i].0) as usize;
                        let end = at.saturating_add(n);
                        if let Some(entry) = unique.iter_mut().find(|e| e.0 == ptr) {
                            entry.2 = entry.2.min(at);
                            entry.3 = entry.3.max(end);
                        } else {
                            unique.push((ptr, s, at, end));
                        }
                    }
                    unique.sort_unstable_by_key(|&(ptr, ..)| ptr);
                    let prepared: Vec<(usize, Option<crate::shadow::BackLanding<'_>>)> = unique
                        .into_iter()
                        .map(|(ptr, s, lo, hi)| (ptr, crate::shadow::BackLanding::prepare(s, lo, hi)))
                        .collect();
                    land::each(jobs.len(), &|j| {
                        let working = std::time::Instant::now();
                        thread_local! {
                            static BATCH: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
                        }
                        land::Notes::with_reused(|notes| {
                            BATCH.with(|cell| {
                                let mut batch = cell.borrow_mut();
                                for run in order[jobs[j].clone()].chunk_by(|&a, &b| pieces[a].0 == pieces[b].0) {
                                    let i = pieces[run[0]].0;
                                    let ptr = std::sync::Arc::as_ptr(&self.work[i].0) as usize;
                                    let Ok(pos) = prepared.binary_search_by_key(&ptr, |&(p, _)| p) else { continue };
                                    let Some(landing) = prepared[pos].1.as_ref() else { continue };
                                    batch.clear();
                                    batch.extend(run.iter().map(|&p| (pieces[p].1, pieces[p].2)));
                                    put[i].fetch_add(landing.land_pieces(&batch, notes), Ordering::Relaxed);
                                }
                                batch.clear();
                            });
                            notes.flush();
                        });
                        land::spent(land::stat::BACK_ALL, working);
                    });
                    drop(prepared);
                }
            } else {
                land::each(jobs.len(), &|j| {
                    let working = std::time::Instant::now();
                    let mut notes = land::Notes::default();
                    for &p in &order[jobs[j].clone()] {
                        let (i, at, n) = pieces[p];
                        put[i].fetch_add(self.work[i].0.land_back(at, n, &mut notes), Ordering::Relaxed);
                    }
                    notes.flush();
                    land::spent(land::stat::BACK_ALL, working);
                });
            }
            land::count(land::stat::JOBS, jobs.len() as u64);
            written.extend(put.iter().map(|p| p.load(Ordering::Relaxed)));
        } else {
            let (mut now, mut title) = (Vec::new(), Vec::new());
            for ((shadow, ..), found) in self.work.iter().zip(found) {
                let merge = |(at, n)| shadow.relay_merge(at, n, &mut now, &mut title) as u64;
                written.push(found.into_iter().map(merge).sum());
            }
        }
        land::spent(land::stat::BACK, merging);
        for ((_, from, to), written) in self.work.iter().zip(written) {
            COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written as usize);
            let _ = (from, to);
        }
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let sends: Vec<f64> = SEND_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if sends[0] > 0.0 || split_send() {
        tracing::info!(
            "the thread that sends prepared submissions, per frame (VICTORY_SUBMIT_SPLIT): {:.1} sent, it worked {:.1} ms, \
             {:.1} of them waiting for landings; other submissions waited {:.1} ms for it",
            sends[0],
            sends[1] / 1000.0,
            sends[2] / 1000.0,
            sends[3] / 1000.0
        );
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if exact_fence_wait_on() {
            let ef = EXACT_WAIT_STATS[0].swap(0, Ordering::Relaxed);
            let ev = EXACT_WAIT_STATS[1].swap(0, Ordering::Relaxed);
            let skipped = EXACT_WAIT_STATS[2].swap(0, Ordering::Relaxed);
            if ef > 0 || ev > 0 {
                tracing::info!(
                    "exact_fence_wait (@exact_fence_wait=1): {ef} fence + {ev} value early wakeups ({skipped} newer flights skipped)"
                );
            }
        }
        let idle = RELAY_IDLE_WAITS.load(Ordering::Relaxed);
        if idle > 0 {
            tracing::info!("waits for landings given up with nothing left to land: {idle} since the start");
        }
        if send::own() {
            let t: Vec<f64> = send::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::info!(
                "bytes of submissions' own sent up per frame (VICTORY_SEND_OWN): {:.1} MB in {:.0} runs, {:.0} words in scatters, {:.0} \
                 masked pages with {:.0} words; {:.2} ms taking them out of the CPU sides",
                t[0] / (1 << 20) as f64,
                t[1],
                t[2],
                t[4],
                t[5],
                t[3] / 1000.0,
            );
        }
        let t: Vec<f64> = torn::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if t[0] > 0.0 {
            tracing::info!(
                "fetched pieces checked per frame (VICTORY_FETCH_CHECK): {:.1}, of which {:.2} were not what their flight ended                  with (caught while a later flight was at them, or title bytes went up meanwhile); {:.2} were found whole when                  fetched again",
                t[0],
                t[1],
                t[2],
            );
        }
    }
    crate::land::log(frames);
    crate::land::coalesce_line(frames);
    crate::copy_census::log(frames);
    crate::ram_census::log(frames);
    crate::texture::fill_ahead_line(frames);
    if place::on() {
        let t: Vec<f64> = place::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "title buffer copies at their place in the lists, per frame (VICTORY_COPIES_IN_PLACE): {:.1} of {:.1} KB, {:.1} of them out              of what shaders wrote; {:.2} copies into textures out of what shaders wrote",
            t[0],
            t[1] / 1024.0,
            t[2],
            t[3],
        );
    }
    card_steps::log(frames);
    crate::port::log(frames);
    crate::watch::port_guard_line(frames);
    if crate::watch::guard_batch() {
        let n = crate::watch::guard_ahead_counts(frames);
        tracing::info!(
            "view memory guarded ahead per frame (VICTORY_GUARD_BATCH): {:.1} batches, {:.1} ranges, {:.1} blocks written, {:.2} ms",
            n[0],
            n[1],
            n[2],
            n[3] / 1e6,
        );
    }
    crate::port_journal::line(frames);
    crate::picked::log(frames);
    crate::recomp_mem::log_five_seconds(frames);
    #[cfg(feature = "diagnostics")]
    log_blame(frames);
    if late_exact() {
        let [pages, runs, bytes, masked, words] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB; {masked:.0} masks of 4 KiB with {words:.0} words (VICTORY_UNDER_MASKS={})",
            bytes / (1 << 20) as f64,
            u8::from(crate::masked::on())
        );
    }
}

pub(crate) mod aside;
pub(crate) mod awake;
mod card_steps;
mod heat;
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) mod indirects;
mod panel;
mod place;
mod segments;
mod send;
pub(crate) use send::{goes_as_words, words_under};
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod upcheck;
#[cfg(feature = "diagnostics")]
mod stamps;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

#[cfg(test)]
mod late_tests {
    use super::{continues, join_ranges, touches};

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// See [`HostList::defer_gpu_write`].
fn declare_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DECLARE_ONCE").map_or(true, |v| v != "0"))
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    // Where each copy is in it, and the ranges seen: dispatches declare the
    // same ranges thousands of times a frame.
    let mut places: ByCopy<usize> = ByCopy::default();
    let mut seen = std::collections::HashSet::<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>::default();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                if !seen.insert((key, *address, *len)) {
                    continue;
                }
                let i = *places.entry(key).or_insert_with(|| {
                    back.push((shadow.clone(), Vec::new()));
                    back.len() - 1
                });
                back[i].1.push((*address, *address + *len));
            }
        }
    }
    back
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    let deferred = list.deferred();
    if !deferred.texture_backs.is_empty() {
        if crate::texback::parallel() {
            let refs: Vec<&crate::texback::Back> = deferred.texture_backs.iter().collect();
            crate::texback::land_batch(&refs);
        } else {
            for back in &deferred.texture_backs {
                crate::texback::land(back);
            }
        }
    }
    read_backs_non_texture(&deferred);
}

/// Runs read-backs across all lists of a completed flight, batching texture
/// readbacks across `crate::texback::land_batch` when `VICTORY_TEXBACK_PARALLEL=1`.
fn read_backs_flight(lists: &[crate::list::Detached], order: &[usize]) {
    if !crate::texback::parallel() || order.len() <= 1 {
        for &i in order {
            read_backs(lists[i].host());
        }
        return;
    }
    let guards: Vec<_> = order.iter().map(|&i| lists[i].host().deferred()).collect();
    let mut tex_refs: Vec<&crate::texback::Back> = Vec::new();
    for g in &guards {
        read_backs_non_texture(g);
        tex_refs.extend(g.texture_backs.iter());
    }
    if !tex_refs.is_empty() {
        crate::texback::land_batch(&tex_refs);
    }
}

fn read_backs_non_texture(deferred: &Deferred) {
    for (buffer, at, [row, rows, pitch]) in &deferred.backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                // The walls trace: what the title is handed (one row of at
                // most 24 values: its 5x1 and 1x1 float targets).
                if walls_trace() && *rows == 1 && *row <= 96 {
                    let mut values = [0f32; 24];
                    std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                    tracing::info!(
                        frame = crate::frame::current(),
                        to = format_args!("{:#x}", *at),
                        bytes = *row,
                        values = ?&values[..*row / 4],
                        "walls trace: a read-back lands in title memory"
                    );
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    /// Records every non-empty `PreludePlan` of one submission sequentially into
    /// a single pooled `PreludeBatch` (one `ID3D12CommandAllocator` shared across
    /// all prelude command lists in the submission; at most one list is open at
    /// any instant). Enabled behind `VICTORY_PRELUDE_BATCH=1`.
    fn record_prelude_batch(
        &self,
        runs: &[&HostList],
        plans: &[(Option<PreludePlan>, Vec<(crate::texture::PreludeUpload, bool)>)],
    ) -> Option<(PreludeBatch, Vec<Option<ID3D12CommandList>>)> {
        if plans.iter().all(|(p, _)| p.is_none()) {
            return None;
        }
        let mut batch = take_prelude_batch().unwrap_or_else(|| {
            // SAFETY: plain direct command allocator creation.
            let allocator: ID3D12CommandAllocator = unsafe {
                self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            }
            .unwrap_or_else(|e| fail(format_args!("no host allocator for a state prelude batch ({e})")));
            LISTS[1].fetch_add(1, Ordering::Relaxed);
            PreludeBatch { allocator, lists: Vec::new(), kept: Vec::new() }
        });
        let mut out: Vec<Option<ID3D12CommandList>> = vec![None; plans.len()];
        // SAFETY: `batch.allocator` completed at least `bury_lag()` submissions ago,
        // each list is closed before the next opens on `batch.allocator`, and every
        // referenced texture is kept alive by `HostList::states` / `plan.syncs` / `uploads`.
        let recorded: windows::core::Result<()> = unsafe {
            (|| {
                batch.allocator.Reset()?;
                batch.kept.clear();
                let mut used = 0usize;
                for (i, (plan, uploads)) in plans.iter().enumerate() {
                    let Some(plan) = plan else { continue };
                    let list: &ID3D12GraphicsCommandList = if used < batch.lists.len() {
                        let l = &batch.lists[used];
                        l.Reset(&batch.allocator, None)?;
                        l
                    } else {
                        let l: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                            0,
                            D3D12_COMMAND_LIST_TYPE_DIRECT,
                            &batch.allocator,
                            None,
                        )?;
                        batch.lists.push(l);
                        &batch.lists[used]
                    };
                    if !plan.aliasing.is_empty() {
                        list.ResourceBarrier(&plan.aliasing);
                    }
                    if !plan.to_copy.is_empty() {
                        list.ResourceBarrier(&plan.to_copy);
                    }
                    for (depth, twin, colour) in &plan.syncs {
                        record_twin_copy(list, &depth.texture, twin, *colour);
                    }
                    for (upload, _) in uploads {
                        upload.record(runs[i], list);
                    }
                    if !plan.barriers.is_empty() {
                        list.ResourceBarrier(&plan.barriers);
                    }
                    list.Close()?;
                    out[i] = list.cast().ok();
                    used += 1;
                }
                Ok(())
            })()
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude batch did not record ({e})"));
        }
        Some((batch, out))
    }

    /// Sender-thread counterpart of [`Self::record_prelude_batch`]: records
    /// pre-planned `(slot_in_lists, PreludePlan, uploads)` entries into a
    /// pooled `PreludeBatch` off the submitting thread (`@prelude_offline_batch=1`).
    fn record_prelude_batch_offline(
        &self,
        work: Vec<(usize, PreludePlan, Vec<crate::texture::PreludeUpload>)>,
    ) -> (PreludeBatch, Vec<(usize, Option<ID3D12CommandList>)>) {
        let mut batch = take_prelude_batch().unwrap_or_else(|| {
            // SAFETY: plain direct command allocator creation.
            let allocator: ID3D12CommandAllocator = unsafe {
                self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            }
            .unwrap_or_else(|e| fail(format_args!("no host allocator for an off-line prelude batch ({e})")));
            LISTS[1].fetch_add(1, Ordering::Relaxed);
            PreludeBatch { allocator, lists: Vec::new(), kept: Vec::new() }
        });
        let mut out: Vec<(usize, Option<ID3D12CommandList>)> = Vec::with_capacity(work.len());
        // SAFETY: `batch.allocator` completed at least `bury_lag()` submissions ago,
        // each list is closed before the next opens on `batch.allocator`, and every
        // referenced texture is kept alive by the flight's `HostList::states` /
        // `plan.syncs` / `uploads` (and any prefill upload buffer by `batch.kept`)
        // until after the flight lands.
        let recorded: windows::core::Result<()> = unsafe {
            (|| {
                batch.allocator.Reset()?;
                batch.kept.clear();
                for (used, (slot, plan, uploads)) in work.into_iter().enumerate() {
                    let list: &ID3D12GraphicsCommandList = if used < batch.lists.len() {
                        let l = &batch.lists[used];
                        l.Reset(&batch.allocator, None)?;
                        l
                    } else {
                        let l: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                            0,
                            D3D12_COMMAND_LIST_TYPE_DIRECT,
                            &batch.allocator,
                            None,
                        )?;
                        batch.lists.push(l);
                        &batch.lists[used]
                    };
                    if !plan.aliasing.is_empty() {
                        list.ResourceBarrier(&plan.aliasing);
                    }
                    if !plan.to_copy.is_empty() {
                        list.ResourceBarrier(&plan.to_copy);
                    }
                    for (depth, twin, colour) in &plan.syncs {
                        record_twin_copy(list, &depth.texture, twin, *colour);
                    }
                    for upload in &uploads {
                        upload.record_with_keep(list, |b| batch.kept.push(b.clone()));
                    }
                    if !plan.barriers.is_empty() {
                        list.ResourceBarrier(&plan.barriers);
                    }
                    list.Close()?;
                    out.push((slot, list.cast().ok()));
                }
                Ok(())
            })()
        };
        if let Err(e) = recorded {
            fail(format_args!("an off-line host state prelude batch did not record ({e})"));
        }
        (batch, out)
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator = take_allocator(&self.device)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator.allocator,
                None,
            )?;
            let prelude = OnceLock::new();
            let prelude_allocator = Mutex::new(None);
            if !lazy_prelude() {
                let _ = prelude.set(make_prelude_list(&self.device, &prelude_allocator));
            }
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            #[cfg(feature = "diagnostics")]
            let indirects = indirects::Shared::default();
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                        std::sync::Arc::downgrade(&indirects),
                    ),
                );
            }
            Ok(HostList {
                allocator: Mutex::new(Some(allocator)),
                prelude_allocator,
                list,
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                twins: Mutex::default(),
                prelude,
                pipelines,
                #[cfg(feature = "diagnostics")]
                indirects,
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                coming: Mutex::default(),
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                write_epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                _alive: Counted::new(),
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        let bytes = compile(CARD_COMPARE, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the root signature is inside the shader. The bytecode
        // and root signature remain live through pipeline creation.
        unsafe {
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, &bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::play::COMPARE.into());
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                sync_ready: Vec::new(),
                check_ready: Vec::new(),
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                taken: 0,
                out: 0,
                stamps: card_pass_time()
                    .then(|| {
                        let stamps = CardStamps::make(&self.device)?;
                        CARD_TICK_RATE.store(self.queue.GetTimestampFrequency().ok()?, Ordering::Relaxed);
                        Some(stamps)
                    })
                    .flatten(),
                cover: match heat_on() {
                    true => Some((self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?, 0)),
                    false => None,
                },
            })
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    /// `number`: the submission's number among those started.
    ///
    /// With [`heat_on`] the compare reads only the declared pieces found
    /// changed lately; the book in [`heat`] says which, and which pieces left
    /// out before a cover compares now, in a list of its own put on the queue
    /// ahead of this submission's sends and lists.
    fn card_before(&self, declared: &[Declared], picked: &crate::picked::Ranges, flown: bool, number: u64) -> Option<CardPlan> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return None;
        }
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let mut declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // Ranges whose 64 KiB pieces lie wholly in write-combined memory are left
        // out of landing by VICTORY_SKIP_WC_LAND=1, so skip GPU compare/before-hash
        // passes for them unless diagnostic upcheck needs them.
        if crate::wc::skip_compare() && !upcheck::on() {
            for (shadow, ranges) in &mut declared {
                let (copy_start, copy_len) = shadow.span();
                ranges.retain(|&(from, to)| {
                    if let Some(skipped) = crate::wc::skip_compare_span(copy_start as usize, copy_len as usize, from, to) {
                        crate::wc::count(crate::wc::SKIPPED_COMPARE, skipped as u64);
                        false
                    } else {
                        true
                    }
                });
            }
            declared.retain(|(_, ranges)| !ranges.is_empty());
        }
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).cloned().collect();
        let sent_as = match order {
            Some(order) => {
                *order += 1;
                *order
            }
            None => 0,
        };
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let (mut dirty, mut masked) = crate::shadow::card_dirty(sent_as);
        gathering.end();
        // (Owed pieces may be due: their cover is made below.)
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() && heat_owed() == 0 {
            return None;
        }
        if take_unlocked() {
            if !self.card_ready() {
                return None;
            }
        } else {
            CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?;
        }
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                    masked.push(Vec::new());
                }
            }
        }
        // The declared ranges, each byte once (the copy-back joins them):
        // the copy, the range, as the compare takes it, and whether the copy
        // has its hashes.
        let mut cards: Vec<(Arc<crate::shadow::Shadow>, (usize, usize), crate::shadow::CardSpan, bool)> = Vec::new();
        for (shadow, ranges) in &declared {
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = shadow.card_has_before();
            for (from, to) in spans {
                if let Some(span) = shadow.card_span(from, to) {
                    cards.push((shadow.clone(), (from, to), span, twin));
                }
            }
        }
        // With `heat_on`: per declared range with hashes, the pieces this
        // compare reads; and the owed pieces a cover compares now, ahead of
        // the sends (they hash pieces again) and of this submission's lists.
        let mut chosen: Vec<Option<Vec<bool>>> = vec![None; cards.len()];
        if let Some(deadline) = heat_on().then(heat::deadline).flatten() {
            let mut book = HEAT.lock().unwrap_or_else(|e| e.into_inner());
            let book = book.get_or_insert_with(Default::default);
            let index: Vec<usize> = (0..cards.len()).filter(|&i| cards[i].3).collect();
            let spans: Vec<heat::Span<std::sync::Weak<crate::shadow::Shadow>>> = index
                .iter()
                .map(|&i| {
                    let (shadow, _, span, _) = &cards[i];
                    heat::Span {
                        copy: shadow.id(),
                        handle: Arc::downgrade(shadow),
                        pieces: (0..span.pieces)
                            .map(|p| {
                                let (lo, hi) = shadow.card_piece(span, p);
                                (span.first + p, lo, hi)
                            })
                            .collect(),
                    }
                })
                .collect();
            // The pieces the sends below hash again, as they cut them (all
            // of a copy hashed whole).
            let rehashed: std::collections::HashMap<u64, Option<Vec<(u32, u32)>>> = dirty
                .iter()
                .map(|(shadow, ranges)| {
                    let runs = (!whole.iter().any(|s| Arc::ptr_eq(s, shadow))).then(|| {
                        ranges
                            .iter()
                            .map(|&(a, b)| {
                                let run = shadow.card_run(a, b);
                                (run.first, run.first + run.pieces)
                            })
                            .collect()
                    });
                    (shadow.id(), runs)
                })
                .collect();
            let again = |copy: u64, piece: u32| {
                rehashed.get(&copy).is_some_and(|runs| runs.as_ref().is_none_or(|r| r.iter().any(|&(a, b)| a <= piece && piece < b)))
            };
            let planned = book.plan(number, deadline, heat::hot_span(), &spans, &again, flown);
            for (i, c) in index.into_iter().zip(planned.chosen) {
                chosen[i] = Some(c);
            }
            // The cover runs ahead of this submission's sends (`sent_as`), so
            // of the title's bytes it is known to run behind only the sends
            // before. A fetch on the copy queue merges by that, and taking
            // `sent_as` would put this send's bytes, still old on the card,
            // over the title's (`heat::tests`, the second model).
            if !planned.covers.is_empty()
                && let Some((value, cover)) = self.card_cover(work, &planned.covers, number, sent_as.saturating_sub(1))
            {
                book.add_cover(value, &planned.covers, cover);
            }
            // Covers land with the flights that owed their pieces, a few
            // submissions after: many waiting, or an old one, means flights
            // land without them (their shaders' writes lost) or do not land.
            let (waiting, oldest) = book.waiting();
            if (waiting > 512 || oldest.is_some_and(|o| o + 4 * deadline + 256 < number)) && !HEAT_WARNED.swap(true, Ordering::Relaxed) {
                tracing::error!(
                    waiting,
                    oldest,
                    number,
                    "compares of owed pieces are not landing (VICTORY_CARD_COMPARE_HOT): what shaders wrote may be lost; \
                     turn the switch off"
                );
            }
        }
        // With `lean_on`: the pieces the sends below hash again that lie in a
        // declared range a compare left in part since its last whole read
        // (`heat::Lean::ahead`). Their stored hash may be from before a
        // shader wrote them, and the sends would take that write into it
        // where no compare finds it again. Asked first, before this
        // submission's own plan, and for every submission, flown or not: the
        // sends hash pieces again either way.
        let mut ahead: Vec<CardRange> = Vec::new();
        if lean_on() && heat::ahead_on() && !dirty.is_empty() {
            let mut lean = LEAN.lock().unwrap_or_else(|e| e.into_inner());
            let lean = lean.get_or_insert_with(Default::default);
            for (shadow, ranges) in &dirty {
                if !shadow.card_has_before() {
                    continue;
                }
                // As the hash passes below cut them (all of a copy hashed whole).
                let runs: Option<Vec<(u32, u32)>> = (!whole.iter().any(|s| Arc::ptr_eq(s, shadow))).then(|| {
                    ranges
                        .iter()
                        .map(|&(a, b)| {
                            let run = shadow.card_run(a, b);
                            (run.first, run.first + run.pieces)
                        })
                        .collect()
                });
                // Pieces that follow each other in one span.
                let mut spans: Vec<crate::shadow::CardSpan> = Vec::new();
                for (piece, from, to) in lean.ahead(shadow.id(), runs.as_deref()) {
                    let range = shadow.card_run(from as usize, to as usize);
                    if piece < range.first || piece - range.first >= range.pieces {
                        continue;
                    }
                    let (lo, hi) = shadow.card_piece(&range, piece - range.first);
                    if lo >= hi {
                        continue;
                    }
                    match spans.last_mut() {
                        Some(last) if last.first + last.pieces == piece && last.to as usize == lo => {
                            last.pieces += 1;
                            last.to = hi as u32;
                        }
                        _ => spans.push(shadow.card_run(lo, hi)),
                    }
                }
                let mut read = 0;
                for span in spans {
                    let room = u64::from(work.taken + span.pieces) * 4 <= work.differs.2;
                    let at = work.taken;
                    if room {
                        work.taken += span.pieces;
                        read += span.pieces;
                    } else {
                        // Fetched whole when this submission lands.
                        heat::LEAN_STATS[heat::lean_stat::AHEAD_UNCOMPARED].fetch_add(u64::from(span.pieces), Ordering::Relaxed);
                    }
                    let base = shadow.span().0 as usize;
                    ahead.push(CardRange {
                        shadow: shadow.clone(),
                        declared: (base + span.from as usize, base + span.to as usize),
                        span,
                        at,
                        compared: room,
                        picked: false,
                        owed_since: 0,
                        ahead: true,
                    });
                }
                if read > 0 {
                    compared_of(shadow.span(), read);
                }
            }
        }
        // With `lean_on`: a declared range with hashes is read whole once in
        // so many submissions, and in its hot pieces by the compares between.
        if flown && let Some(every) = lean_on().then(heat::every).flatten() {
            let mut lean = LEAN.lock().unwrap_or_else(|e| e.into_inner());
            let lean = lean.get_or_insert_with(Default::default);
            for (i, (shadow, _, span, twin)) in cards.iter().enumerate() {
                if *twin {
                    chosen[i] =
                        lean.plan(number, every, heat::hot_span(), shadow.id(), span.first, span.pieces, (span.from, span.to));
                }
            }
        }
                    let (i, at, n) = pieces[p];
        // The pieces of `ahead` are compared, storing their hashes, by a list
        // of ours put on the queue now: behind the submissions before, ahead
        // of this one's sends (the queue's order is held). Its results are
        // this plan's, read when it lands, as those of its own compare.
        if ahead.iter().any(|r| r.compared) {
            let Some((pre, ready)) = work.take(true).or_else(|| self.make_prelude().map(|p| (p, false))) else {
                fail(format_args!("no host list to compare pieces of host copies in the card's memory ahead of their sends"));
            };
            let (allocator, list) = &pre;
            // SAFETY: the list's last run finished (it came back with its
            // plan, done when its submission or landing has run); live
            // buffers (the ranges hold the copies); the compare's own root
            // signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    // (Reset already, by the resetting thread: `card_before_aside`.)
                    if !ready {
                        allocator.Reset()?;
                        list.Reset(allocator, None)?;
                    }
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for r in ahead.iter().filter(|r| r.compared) {
                        let (Some((_, Some(before), _)), size) = (r.shadow.card_sides(), r.shadow.card_hash_size()) else {
                            continue;
                        };
                        list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        card_pass(list, &r.span, size as u32, r.at, 2);
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("the compare of host copies in the card's memory ahead of their sends could not be sent ({e})"));
            }
            used.push((true, pre));
        }
        let mut stamped: Vec<(u64, bool)> = Vec::new();
        let mut split = None;
                    put[i].fetch_add(self.work[i].0.land_back(at, n, &mut notes), Ordering::Relaxed);
        // The bytes as they are now, whatever later submissions put there.
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let own = if send::own() { send::take(self, &dirty, &masked) } else { None };
        taking.end();
        Some(CardTake {
            declared,
            looked,
            sent_as,
            dirty,
            masked,
            whole,
            own,
        })
    }

    /// [`Host::card_before`]'s second half: the list that sends what was
    /// taken goes to the queue (`order`, if held, is let go once it is
    /// there), and the compare of the declared ranges is recorded.
    fn card_record(&self, take: CardTake, order: Option<std::sync::MutexGuard<'_, u64>>, flown: bool) -> Option<CardPlan> {
        use std::sync::Arc;
        let CardTake {
            declared,
            looked,
            sent_as,
            dirty,
            masked,
            whole,
            own,
        } = take;
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut looks = None;
        let mut up = None;
        if !dirty.is_empty() {
            let Some((sync, ready)) = work.take(false).or_else(|| self.make_prelude().map(|p| (p, false))) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            let stamp = work.stamps.as_mut().map(CardStamps::take);
            if let Some(n) = stamp {
                stamped.push((n, false));
            }
            // (`card_pass_split`: two pairs more, the sends and the passes.)
            let parts = stamp.and(card_pass_split().then(|| work.stamps.as_mut().map(|s| (s.take(), s.take()))).flatten());
            split = parts;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    // (Reset already, by the resetting thread: `card_before_aside`.)
                    if !ready {
                        allocator.Reset()?;
                        list.Reset(allocator, None)?;
                    }
                    if let (Some(stamps), Some(n)) = (&work.stamps, stamp) {
                        stamps.begin(list, n);
                    }
                    if let (Some(stamps), Some((sends, _))) = (&work.stamps, parts) {
                        stamps.begin(list, sends);
                    }
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    if let Some(own) = &own {
                        own.record(self, list, &dirty, |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)));
                    }
                    for (((shadow, ranges), pages), before) in dirty.iter().zip(&masked).zip(&befores) {
                        let Some((staging, _, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own.is_none() {
                            for &(a, b) in ranges {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                            }
                            let mut mask_runs = Vec::new();
                            for page in pages {
                                page.runs_in(0, usize::MAX, &mut mask_runs);
                            }
                            for (a, b) in mask_runs {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                            }
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum::<u64>()
                            + pages.iter().map(|p| 4 * u64::from(p.count())).sum::<u64>();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add((ranges.len() + pages.len()) as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        if own.is_none()
                            && before.is_some()
                            && (!ranges.is_empty()
                                || !pages.is_empty()
                                || (crate::toggled!("VICTORY_COPY_DEST_FIX")
                                    && looks.as_ref().is_some_and(|l| l.hold(shadow))))
                        {
                            sent.push(transition(
                                &shadow.buffer,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            ));
                        }
                    }
                    if let (Some(stamps), Some((sends, passes))) = (&work.stamps, parts) {
                        stamps.end(list, sends);
                        stamps.begin(list, passes);
                    }
                    if !sent.is_empty() {
                        list.ResourceBarrier(&sent);
                    }
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if send::own() {
                        let (Some(before_gpu), size) = (shadow.card_before_gpu(), shadow.card_hash_size()) else {
            tracing::info!(
                "bytes of submissions' own sent up per frame (VICTORY_SEND_OWN): {:.1} MB in {:.0} runs, {:.0} words in scatters; {:.2} ms \
                 taking them out of the CPU sides",
                t[0] / (1 << 20) as f64,
                t[1],
                t[2],
                t[3] / 1000.0,
            );
                        list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                        list.SetComputeRootUnorderedAccessView(2, before_gpu);
        if t[0] > 0.0 {
            tracing::info!(
                "fetched pieces checked per frame (VICTORY_FETCH_CHECK): {:.1}, of which {:.2} were not what their flight ended                  with (caught while a later flight was at them, or title bytes went up meanwhile); {:.2} were found whole when                  fetched again",
                t[0],
                t[1],
                t[2],
            );
        }
    }
    crate::land::log(frames);
    if place::on() {
                                }
                                runs
                            };
                            // The same pieces in fewer passes (`rehash_runs`).
                            let runs = if joins { crate::shadow::joined_piece_runs(runs) } else { runs };
                            CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                            CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                            for run in runs {
                                card_pass(list, &run, size as u32, 0, 0);
                            }
                        }
                    }
                    if let (Some(stamps), Some((_, passes))) = (&work.stamps, parts) {
                        stamps.end(list, passes);
                    }
                    if let (Some(stamps), Some(n)) = (&work.stamps, stamp) {
                        stamps.end(list, n);
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((false, sync));
        }
        drop(order);
        let mut plan = CardPlan {
            ranges: ahead,
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).collect(),
            lists: used,
            sent_as,
            looks,
            sends: own.map(send::Own::memory),
            stamped,
            split,
            number,
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        let mut at = work.taken;
        for ((shadow, declared, span, twin), chosen) in cards.iter().zip(chosen) {
            // The runs of pieces the compare reads: all of them, or with
            // `heat_on` those chosen (none may be).
            let parts = match chosen {
                Some(chosen) => chosen_parts(shadow, span, &chosen),
                None => vec![*span],
            };
            let mut read = 0;
            for part in parts {
                let compared = *twin && u64::from(at + part.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: *declared,
                    span: part,
                    at,
                    compared,
                    picked: false,
                    owed_since: 0,
                    ahead: false,
                });
                if compared {
                    at += part.pieces;
                    read += part.pieces;
                }
            }
            if read > 0 {
                compared_of(shadow.span(), read);
            }
        }
        for (shadow, from, len) in &looked {
            let twin = shadow.card_has_before();
            if let Some(span) = shadow.card_span(*from, from + len)
                && twin
                && u64::from(at + span.pieces) * 4 <= work.differs.2
            {
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (*from, from + len),
                    span,
                    at,
                    compared: true,
                    picked: true,
                    owed_since: 0,
                    ahead: false,
                });
                at += span.pieces;
            }
        }
        work.taken = at;
        if plan.ranges.iter().any(|r| r.compared && !r.ahead) {
            let Some((check, ready)) = work.take(true).or_else(|| self.make_prelude().map(|p| (p, false))) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            let stamp = work.stamps.as_mut().map(CardStamps::take);
            if let Some(n) = stamp {
                plan.stamped.push((n, true));
            }
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    // (Reset already, by the resetting thread: `card_before_aside`.)
                    if !ready {
                        allocator.Reset()?;
                        list.Reset(allocator, None)?;
                    }
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    // (From behind the barrier: the title's work is done.)
                    if let (Some(stamps), Some(n)) = (&work.stamps, stamp) {
                        stamps.begin(list, n);
                    }
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    // Ranges of one copy whose pieces and result places follow each other,
                    // in one mode, go in one pass (`VICTORY_CARD_COMPARE_JOIN=0`: a pass each).
                    let join = compare_join();
                    let mut pending: Option<(u64, u64, u32, crate::shadow::CardSpan, u32, u32)> = None;
                    let flush = |p: Option<(u64, u64, u32, crate::shadow::CardSpan, u32, u32)>| {
                        if let Some((buffer, before, size, span, at, mode)) = p {
                            list.SetComputeRootShaderResourceView(1, buffer);
                            list.SetComputeRootUnorderedAccessView(2, before);
                            card_pass(list, &span, size, at, mode);
                            CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                        }
                    };
                    // (Not the pieces compared ahead of the sends.)
                    for r in plan.ranges.iter().filter(|r| r.compared && !r.ahead) {
                        let (Some((_, Some(before), _)), size) = (r.shadow.card_sides(), r.shadow.card_hash_size()) else {
                            continue;
                        };
                        let (buffer, before_at) = (r.shadow.buffer.GetGPUVirtualAddress(), before.GetGPUVirtualAddress());
                        // (What is only looked at keeps its hashes: what
                        // changed there is the next declared range's to land.)
                        let mode = if flown && !r.picked { 2 } else { 1 };
                        if join
                            && let Some((b, h, s, span, at, m)) = pending.as_mut()
                            && *b == buffer
                            && *h == before_at
                            && *s == size as u32
                            && *m == mode
                            && span.skew == r.span.skew
                            && span.first + span.pieces == r.span.first
                            && *at + span.pieces == r.at
                        {
                            span.pieces += r.span.pieces;
                            span.to = r.span.to;
                            continue;
                        }
                        flush(pending.take());
                        pending = Some((buffer, before_at, size as u32, r.span, r.at, mode));
                    }
                    flush(pending.take());
                    if let (Some(stamps), Some(n)) = (&work.stamps, stamp) {
                        stamps.end(list, n);
                    }
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        work.out += 1;
        Some(plan)
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// A cover ([`heat`]): the owed pieces `taken` are compared on the card
    /// now, in a list of ours put on the queue at once (behind everything
    /// sent so far, ahead of whatever is sent next), storing the hashes it
    /// makes; then the cover fence is signalled. The caller holds
    /// [`QUEUE_ORDER`] and `work`'s lock; `sent_as`: the last send of title
    /// bytes on the queue ahead of the cover ([`heat_on`]). Gives the
    /// fence's value and the plan that lands what the compare flags (with the
    /// first flight that owed one of the pieces); `None` if no piece's copy
    /// is alive (nothing to land). Where the results have no room the pieces
    /// are fetched whole when they land, uncompared (value 0: done).
    fn card_cover(
        &self,
        work: &mut CardWork,
        taken: &[heat::Taken<std::sync::Weak<crate::shadow::Shadow>>],
        number: u64,
        sent_as: u64,
    ) -> Option<(u64, CardPlan)> {
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, u32, heat::Owed)> =
            taken.iter().filter_map(|(_, handle, piece, owed)| Some((handle.upgrade()?, *piece, *owed))).collect();
        if pieces.is_empty() {
            return None;
        }
        pieces.sort_by_key(|(shadow, piece, _)| (std::sync::Arc::as_ptr(shadow) as usize, *piece));
        let room = u64::from(work.taken) + pieces.len() as u64 <= work.differs.2 / 4;
        let mut at = work.taken;
        let ranges: Vec<CardRange> = pieces
            .iter()
            .map(|(shadow, piece, owed)| {
                let span = shadow.card_run(owed.lo, owed.hi);
                debug_assert_eq!((span.first, span.pieces), (*piece, 1));
                let r = CardRange {
                    shadow: shadow.clone(),
                    declared: (shadow.span().0 as usize + owed.lo, shadow.span().0 as usize + owed.hi),
                    span,
                    at,
                    compared: room,
                    picked: false,
                    owed_since: owed.first,
                    ahead: false,
                };
                if room {
                    at += 1;
                }
                r
            })
            .collect();
        let mut plan = CardPlan {
            ranges,
            check: None,
            _synced: Vec::new(),
            lists: Vec::new(),
            sent_as,
            looks: None,
            sends: None,
            stamped: Vec::new(),
            split: None,
            number,
        };
        work.out += 1;
        if !room {
            return Some((0, plan));
        }
        work.taken = at;
        let Some((fence, value)) = work.cover.as_mut().map(|(fence, value)| {
            *value += 1;
            (fence.clone(), *value)
        }) else {
            fail(format_args!("no fence for the compares of owed pieces (VICTORY_CARD_COMPARE_HOT)"));
        };
        let Some((cover, ready)) = work.take(true).or_else(|| self.make_prelude().map(|p| (p, false))) else {
            fail(format_args!("no host list for the compare of owed pieces of host copies in the card's memory"));
        };
        let stamp = work.stamps.as_mut().map(CardStamps::take);
        if let Some(n) = stamp {
            plan.stamped.push((n, true));
        }
        let (allocator, list) = &cover;
        // SAFETY: the list's last run finished (it came back with its plan,
        // which is done when its submission or landing has run); live buffers
        // (the plan holds the copies); the compare's own root signature; the
        // fence is ours.
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                // (Reset already, by the resetting thread: `card_before_aside`.)
                if !ready {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                }
                if let (Some(stamps), Some(n)) = (&work.stamps, stamp) {
                    stamps.begin(list, n);
                }
                list.SetComputeRootSignature(&work.root);
                list.SetPipelineState(&work.pso);
                list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                // Pieces of one copy that follow each other in one pass; a
                // copy's pieces count as one compare of it.
                let mut i = 0;
                let mut read: Option<(usize, (u64, u64), u32)> = None;
                while i < plan.ranges.len() {
                    let r = &plan.ranges[i];
                    let mut j = i + 1;
                    while j < plan.ranges.len()
                        && std::sync::Arc::ptr_eq(&plan.ranges[j].shadow, &r.shadow)
                        && plan.ranges[j].span.first == r.span.first + (j - i) as u32
                    {
                        j += 1;
                    }
                    if let (Some((_, Some(before), _)), size) = (r.shadow.card_sides(), r.shadow.card_hash_size()) {
                        let run = crate::shadow::CardSpan { pieces: (j - i) as u32, ..r.span };
                        list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        card_pass(list, &run, size as u32, r.at, 2);
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                        let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                        match read.as_mut() {
                            Some((c, _, n)) if *c == copy => *n += run.pieces,
                            _ => {
                                if let Some((_, of, n)) = read.replace((copy, r.shadow.span(), run.pieces)) {
                                    compared_of(of, n);
                                }
                            }
                        }
                    }
                    i = j;
                }
                if let Some((_, of, n)) = read.take() {
                    compared_of(of, n);
                }
                if let (Some(stamps), Some(n)) = (&work.stamps, stamp) {
                    stamps.end(list, n);
                }
                list.Close()?;
                self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                self.queue.Signal(&fence, value)?;
                Ok(())
            })()
        };
        if let Err(e) = recorded {
            fail(format_args!("the compare of owed pieces of host copies in the card's memory could not be sent ({e})"));
        }
        plan.lists.push((true, cover));
        Some((value, plan))
    }

    /// The thread that lands flights holds one back that owes pieces no
    /// cover took, and nothing else will come to take them soon (the card has
    /// run the line, or a thread waits for landings): it covers every owed
    /// piece itself ([`heat`]).
    fn card_cover_all(&self) {
        let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
        let sent_as = *order;
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        let mut book = HEAT.lock().unwrap_or_else(|e| e.into_inner());
        let Some(book) = book.as_mut() else {
            return;
        };
        let taken = book.take_all();
        if taken.is_empty() {
            return;
        }
        heat::count(heat::stat::FORCED_LISTS, 1);
        if let Some((value, cover)) = self.card_cover(work, &taken, STARTED.load(Ordering::Acquire), sent_as) {
            book.add_cover(value, &taken, cover);
        }
    }

    /// The fence the covers are signalled on ([`heat`]), if there is one.
    fn card_cover_fence(&self) -> Option<ID3D12Fence> {
        CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|w| w.cover.as_ref().map(|c| c.0.clone()))
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        if let Some(stamps) = &work.stamps {
            if let Some((sends, passes)) = plan.split {
                // SAFETY: the plan's lists have run.
                if let (Some(sends), Some(passes)) = unsafe { (stamps.ticks(sends), stamps.ticks(passes)) } {
                    SPLIT_TICKS[0].fetch_add(sends, Ordering::Relaxed);
                    SPLIT_TICKS[1].fetch_add(passes, Ordering::Relaxed);
                    SPLIT_TICKS[2].fetch_add(1, Ordering::Relaxed);
                }
            }
            for &(n, check) in &plan.stamped {
                // SAFETY: the plan's lists have run.
                if let Some(ticks) = unsafe { stamps.ticks(n) } {
                    CARD_TICKS[usize::from(check)].fetch_add(ticks, Ordering::Relaxed);
                    CARD_TICKS[2 + usize::from(check)].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        // (Off the submitting and relay threads: `card_before_aside`.)
        let aside = card_before_aside();
        for (check, list) in plan.lists {
            if aside {
                give_to_reset(check, list);
            } else if check {
                work.check.push(list)
            } else {
                work.sync.push(list)
            }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        // SAFETY: plain object creation.
        let copying = match relay_copy_mode() {
            RelayCopyQueue::Direct => None,
            mode => Some(unsafe {
                (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                    let (list_type, priority) = match mode {
                        RelayCopyQueue::Compute => {
                            (D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0)
                        }
                        _ => (D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0),
                    };
                    let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(list_type)?;
                    let list: ID3D12GraphicsCommandList =
                        self.device.CreateCommandList(0, list_type, &allocator, None)?;
                    name(&list, || "victory card relay fetch".into());
                    list.Close()?;
                    let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: list_type,
                        Priority: priority,
                        ..Default::default()
                    })?;
                    Ok(((allocator, list), queue))
                })()
            }),
        };
        let (list, queue) = match copying {
            Some(Ok((list, queue))) => (list, Some(queue)),
            Some(Err(e)) => {
                tracing::warn!(error = %e, "no relay fetch queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                (self.make_prelude()?, None)
            }
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                fence,
                event,
                sent: 0,
                buffer: None,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    fn relay_card_back(&self, plans: &[(&CardPlan, u64)], fetch: &mut Option<RelayFetch>, meanwhile: &mut dyn FnMut()) {
        use crate::land;
        let gathering = std::time::Instant::now();
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
            fetch.had.landing(first);
        }
        // SAFETY: the mapping of the results. The compares of these plans
        // have run, and their dwords are given to no other plan before these
        // are done with (`card_done`).
        let differs = differs.map(|(differs, dwords)| unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) });
        if let Some(differs) = differs {
            // Pieces caught while a later flight was at them (`torn`).
            let suspects = fetch.as_ref().map(|f| &f.suspects);
            let mut seen = std::collections::HashSet::new();
            // What the compares found, for the book of `heat`.
            let mut book = heat_on().then(|| HEAT.lock().unwrap_or_else(|e| e.into_inner()));
            for &(plan, behind) in plans {
                plan.picked_found(differs);
                // A declared range read in parts (`heat`), and a cover's
                // pieces of one copy, count as one compare.
                let mut compare: Option<((usize, (usize, usize)), (u64, u64), u32)> = None;
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .filter(|r| !r.picked)
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| torn::flagged(d));
                            let wanted = suspects.map_or(flagged, |s| s.wanted((r.shadow.id(), r.span.first + p), flagged));
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, wanted)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    if upcheck::on() {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    for p in 0..r.span.pieces {
                        if fetched.binary_search(&(copy, r.span.first + p)).is_err() {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && !seen.contains(&(copy, lo, hi)) {
                            let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                            if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                land::count(land::stat::HAD, 1);
                                land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                if land::skip_on() {
                                    continue;
                                }
                            }
                            let title = r.shadow.span().0 as usize + lo;
                            let wc = crate::wc::overlap(title, hi - lo);
                            crate::wc::count(crate::wc::FETCH, (hi - lo) as u64);
                            crate::wc::count(crate::wc::FETCH_WC, wc as u64);
                            if crate::wc::skip_on() && wc == hi - lo {
                                crate::wc::count(crate::wc::SKIPPED_FETCH, wc as u64);
                                seen.insert((copy, lo, hi));
                                continue;
                            }
                            if upcheck::on() {
                                upcheck::fetched(r.shadow.id(), lo);
                            }
                            seen.insert((copy, lo, hi));
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                    if r.compared {
                        let changed: Vec<u32> = (0..r.span.pieces)
                            .filter(|&p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)))
                            .collect();
                        if r.ahead {
                            heat::LEAN_STATS[heat::lean_stat::AHEAD_FOUND].fetch_add(changed.len() as u64, Ordering::Relaxed);
                        }
                        if lean_on() && !changed.is_empty() {
                            let mut lean = LEAN.lock().unwrap_or_else(|e| e.into_inner());
                            let lean = lean.get_or_insert_with(Default::default);
                            for &p in &changed {
                                lean.found(r.shadow.id(), r.span.first + p, plan.number);
                            }
                        }
                        if let Some(book) = book.as_mut().and_then(|b| b.as_mut()) {
                            for &p in &changed {
                                book.found(r.shadow.id(), r.span.first + p, plan.number);
                            }
                            if r.owed_since > 0 && !changed.is_empty() {
                                heat::count(heat::stat::FOUND, changed.len() as u64);
                                heat::STATS[heat::stat::WAITED]
                                    .fetch_max(plan.number.saturating_sub(r.owed_since), Ordering::Relaxed);
                            }
                        }
                        let key = (copy, if r.owed_since > 0 { (0, 0) } else { r.declared });
                        match compare.as_mut() {
                            Some((k, _, n)) if *k == key => *n += changed.len() as u32,
                            _ => {
                                if let Some((_, of, n)) = compare.replace((key, r.shadow.span(), changed.len() as u32)) {
                                    found_of(of, n);
                                }
                            }
                        }
                    }
                }
                if let Some((_, of, n)) = compare.take() {
                    found_of(of, n);
                }
            }
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)).collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // On the copy queue a later flight may be at a piece while it is
        // fetched: the pieces come down whole, to be hashed.
        let check = (torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some()))
            .then(|| torn::Check::new(plans.iter().map(|p| p.0), differs.unwrap_or_default(), &mut pieces));
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            // The old one, too small, is let go first: its memory may be
            // what the new one needs (the last fetch on it was waited for).
            f.buffer = None;
            f.buffer = self.fetch_buffer(total);
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            if !crate::fetchmem::on() {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
            }
            // Not fatal: the pieces stay as they
            // were in title memory until a later fetch of them, and the sends
            // so far are older than that fetch, as when there is nothing to
            // fetch.
            crate::fetchmem::skipped("relay", total, pieces.len());
            let after = match f.queue.is_some() {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let copy_queue = f.queue.clone();
        let waiting = std::time::Instant::now();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the queue. On the copy queue, those landed here.
        let ahead = match copy_queue {
            Some(_) => 0,
            None => line().target,
        };
        static JOIN_RUNS: OnceLock<bool> = OnceLock::new();
        let join_runs = *JOIN_RUNS.get_or_init(|| std::env::var_os("VICTORY_RELAY_COPY_RUNS").is_none_or(|v| v != "0"));
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in relay_copy_runs(check.as_ref().map_or(&pieces[..], |c| &c.copies[..]), join_runs) {
                    list.CopyBufferRegion(&buffer, at, &shadow.buffer, lo as u64, (hi - lo) as u64);
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let _fetching = crate::timeline::span("landing: fetching pieces");
                if let Some(queue) = &copy_queue {
                    queue.ExecuteCommandLists(&lists);
                    queue.Signal(&fence, sent)?;
                    meanwhile();
                    fence.SetEventOnCompletion(sent, event)?;
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(None);
                    WaitForSingleObject(event, INFINITE);
                    return Ok(behind);
                }
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                meanwhile();
                fence.SetEventOnCompletion(sent, event)?;
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(None);
                WaitForSingleObject(event, INFINITE);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let merging = std::time::Instant::now();
        let _merging = crate::timeline::span("landing: merging fetched pieces");
        let mut written = 0;
        #[cfg(feature = "diagnostics")]
        if let Some(f) = fetch.as_ref() {
            let suspect = |shadow: &crate::shadow::Shadow, lo| f.suspects.wanted((shadow.id(), shadow.card_piece_of(lo)), false);
            let ranges = pieces.iter().filter(|(shadow, lo, ..)| suspect(shadow, *lo)).map(|(shadow, lo, hi, _)| {
                let start = shadow.span().0 as usize;
                (start + lo, start + hi)
            });
            crate::clobber::suspects(ranges, check.is_some());
        }
        if land::on() {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = land::jobs(&titles);
            let put = std::sync::atomic::AtomicU64::new(0);
            if land::coalesce_on() {
                let mut unique: Vec<(usize, &crate::shadow::Shadow, usize, usize)> = Vec::new();
                for (shadow, lo, hi, _) in &pieces {
                    let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                    if let Some(entry) = unique.iter_mut().find(|e| e.0 == ptr) {
                        entry.2 = entry.2.min(*lo);
                        entry.3 = entry.3.max(*hi);
                    } else {
                        unique.push((ptr, shadow.as_ref(), *lo, *hi));
                    }
                }
                unique.sort_unstable_by_key(|&(ptr, ..)| ptr);
                let prepared: Vec<(usize, Option<crate::shadow::CardLanding<'_>>)> = unique
                    .into_iter()
                    .map(|(ptr, shadow, lo, hi)| (ptr, crate::shadow::CardLanding::prepare(shadow, lo, hi, after)))
                    .collect();
                land::each(jobs.len(), &|j| {
                    let working = std::time::Instant::now();
                    if let Some(check) = &check {
                        for i in jobs[j].clone() {
                            // SAFETY: as below.
                            unsafe { check.look(i, data) };
                        }
                    }
                    thread_local! {
                        static ADDRESSED: std::cell::RefCell<Vec<(usize, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
                    }
                    land::Notes::with_reused(|notes| {
                        ADDRESSED.with(|cell| {
                            let mut addressed = cell.borrow_mut();
                            for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                                let ptr = std::sync::Arc::as_ptr(&run[0].0) as usize;
                                let Ok(pos) = prepared.binary_search_by_key(&ptr, |&(p, _)| p) else { continue };
                                let Some(landing) = prepared[pos].1.as_ref() else { continue };
                                addressed.clear();
                                addressed.extend(run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)));
                                // SAFETY: the mapping of the fetched bytes, `total` of
                                // them; the copy into it has run, and the next waits
                                // for this call.
                                put.fetch_add(unsafe { landing.land_pieces(&addressed, notes) }, Ordering::Relaxed);
                            }
                            addressed.clear();
                        });
                        notes.flush();
                    });
                    land::spent(land::stat::CARD_ALL, working);
                });
                drop(prepared);
            } else {
                land::each(jobs.len(), &|j| {
                    let working = std::time::Instant::now();
                    if let Some(check) = &check {
                        for i in jobs[j].clone() {
                            // SAFETY: as below.
                            unsafe { check.look(i, data) };
                        }
                    }
                    let mut notes = land::Notes::default();
                    for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                        let addressed: Vec<(usize, usize, usize)> =
                            run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)).collect();
                        // SAFETY: the mapping of the fetched bytes, `total` of
                        // them; the copy into it has run, and the next waits
                        // for this call.
                        put.fetch_add(unsafe { run[0].0.land_card(&addressed, after, &mut notes) }, Ordering::Relaxed);
                    }
                    notes.flush();
                    land::spent(land::stat::CARD_ALL, working);
                });
            }
            land::count(land::stat::JOBS, jobs.len() as u64);
            written = put.into_inner();
        } else {
            let mut title = Vec::new();
            for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                if let Some(check) = &check {
                    // SAFETY: as below.
                    unsafe { check.look(i, data) };
                }
                // SAFETY: the mapping of the fetched bytes, `total` of them;
                // the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                shadow.walls_merged(gpu.len(), merged);
                written += merged as u64;
            }
        }
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// Whether any GPU write copied back to title memory by `flights` overlaps
    /// a placed shader-visible descriptor heap, so subsequent stamped
    /// submissions wait for a heap-sync round begun after the landing completes.
    fn landed_touches_shader_heap(flights: &[&Flight]) -> bool {
        crate::descriptor::any_in_shader_heap(flights.iter().flat_map(|flight| {
            let back = flight.back.iter().flat_map(|(_, ranges)| ranges.iter().copied());
            let card = flight
                .card
                .iter()
                .flat_map(|card| card.ranges.iter().filter(|r| !r.picked).map(|r| r.declared));
            back.chain(card)
        }))
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    /// `covers`: compares of pieces these flights owed ([`heat`]), which
    /// have run: what they flagged lands with them.
    fn relay_land(&self, items: Vec<Late>, covers: Vec<CardPlan>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                // A cover ran behind every flight that owed its pieces: no
                // earlier fetch holds all of what it flags (`land::Had`).
                let plans: Vec<(&CardPlan, u64)> = flights
                    .iter()
                    .filter_map(|f| Some((f.card.as_ref()?, f.fence)))
                    .chain(covers.iter().map(|c| (c, u64::MAX)))
                    .collect();
                // (Each byte once: the ranges are joined.)
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in flight.back.iter().filter(|(shadow, _)| !shadow.carded()) {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => all.extend_from_slice(ranges),
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                let mut hand_back = relay_hand_back(&back);
                #[cfg(feature = "diagnostics")]
                crate::clobber::landing(flights.iter().map(|f| f.number).max().unwrap_or(0));
                stage.next("landing: copies in the card's memory");
                self.relay_card_back(&plans, fetch, &mut || {
                    if crate::land::on() {
                        let _looking = crate::timeline::span("landing: looking through copies, beside the fetch");
                        hand_back.look(crate::land::stat::SCAN_BESIDE);
                    }
                });
                stage.next("landing: copies in the PC's memory");
                hand_back.merge();
                if Self::landed_touches_shader_heap(&flights) {
                    crate::port_journal::prep_wrote();
                }
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // The covers' lists and results are free (they were merged above).
        for cover in covers {
            self.card_done(cover);
        }
        // In the order given: what tells the title the card is done.
        stage.next("landing: read-backs, telling the title");
        let mut last = 0;
        let mut landed = Vec::new();
        let batch_free = crate::descriptor::batch_free();
        let mut released_tables = Vec::new();
        let mut telling = std::time::Instant::now();
        // What the title does not read (the card's plan, our list, the
        // descriptor slots) is done with after every fence is told.
        let early = tell_early();
        let mut later = Vec::new();
        let mut done_with = |mut flight: Flight| {
            if let Some(card) = flight.card {
                self.card_done(card);
            }
            if let Some(own) = flight.own {
                own.landed();
            }
            // (Their submission has run: `Detached::release_tables`.)
            for detached in &mut flight.lists {
                detached.release_tables();
            }
            landed.push((flight.lists, flight.order));
        };
        for item in items {
            telling = match item {
                Late::Run(flight) => {
                    last = flight.number;
                    read_backs_flight(&flight.lists, &flight.order);
                    let read = crate::land::spent(crate::land::stat::READ_BACKS, telling);
                    if early {
                        later.push(flight);
                    } else {
                        done_with(flight);
                    }
                    crate::land::spent(crate::land::stat::LISTS, read)
                }
                Late::Write(at, what, bytes) => {
                    what.write(at as *mut u8, bytes);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
                Late::Signal(fence, value) => {
                    crate::fence::set(fence as crate::object::This, value);
                    #[cfg(feature = "diagnostics")]
                    crate::clobber::told();
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
            };
        }
        for flight in later {
            done_with(flight);
        }
        telling = crate::land::spent(crate::land::stat::LISTS, telling);
        if last > 0 {
            let behind = BURIED.load(Ordering::Acquire) < FINISHED.load(Ordering::Acquire);
            FINISHED.store(last, Ordering::Release);
            if !bury_aside() || behind {
                bury(last);
            }
        }
        stage.next("landing: the rest");
        self.log_messages();
        crate::land::spent(crate::land::stat::REST, telling);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                    ranges.extend(flight.texture_back_ranges.iter().copied());
                }
            }
            join_ranges(written, ranges);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs);
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            for p in 0..r.span.pieces {
                if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
            if r.compared {
                let changed = (0..r.span.pieces).filter(|&p| torn::flagged(differs[(r.at + p) as usize])).count();
                if r.ahead {
                    heat::LEAN_STATS[heat::lean_stat::AHEAD_FOUND].fetch_add(changed as u64, Ordering::Relaxed);
                }
                found_of(r.shadow.span(), changed as u32);
            }
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                work.fetched = None;
                work.fetched = self.fetch_buffer(total);
            }
            let Some((fetched, data, _)) = &work.fetched else {
                if !crate::fetchmem::on() {
                    fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
                }
                // Not fatal: nothing is merged, and
                // the pieces stay as they were in title memory until a later
                // fetch of them.
                crate::fetchmem::skipped("card back", total, pieces.len());
                return;
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    signaled(*submitted);
                    self.fence.SetEventOnCompletion(*submitted, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        let _ = self.submit(runs, &[], false, false, None);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts_stamped(lists, order, &[], None);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]).
    #[allow(dead_code)]
    pub(crate) fn execute_parts(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        self.execute_parts_stamped(lists, order, parts, None);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]). `heap_sync` is an
    /// optional enqueue-time heap-sync stamp (`descriptor::heap_sync_stamp`)
    /// so back-to-back queued submissions share a single sync round.
    pub(crate) fn execute_parts_stamped(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        parts: &[usize],
        heap_sync: Option<u64>,
    ) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        late_threads();
        if let Some(cut) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            card_steps::cut_for(&runs)
        } {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<usize> = parts.iter().copied().filter(|&p| p < cut).collect();
                    let second: Vec<usize> = parts.iter().filter(|&&p| p > cut).map(|p| p - cut).collect();
                    self.execute_parts_stamped(lists, order, &first, heap_sync);
                    self.execute_parts_stamped(more, behind, &second, heap_sync);
                }
                Err((lists, order)) => self.send_late(lists, order, parts, heap_sync),
            }
            return;
        }
        self.send_late(lists, order, parts, heap_sync);
    }

    fn send_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize], heap_sync: Option<u64>) {
        let apart = split_send();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, parts, true, apart, heap_sync)
        };
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        let this_fence = *submitted;
        let most = {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += order.len();
            *target = this_fence;
            items.push(Late::Run(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                own: sent.own,
                prelude_batch: sent.prelude_batch,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            *flying >= late_most()
        };
        // Published: in the air from here on; the sender sends it.
        if let Some(handoff) = sent.handoff {
            publish(handoff);
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        // An aperture segment near its limit: every flight lands before the
        // next is sent, as without sending ahead, and idle host lists past a
        // few go, their command memory with them ([`segments`]).
        let tight = self.adapter.as_ref().is_some_and(segments::tight);
        if tight {
            crate::list::trim_idle();
        }
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if sizes && exact_fence_wait_on() && relay() {
            relay_wait(WHY_READ, |line| {
                !line.settling && !line.line.iter().any(|l| matches!(l, Late::Run(f) if f.fence <= this_fence))
            });
        } else if sizes {
            self.settle(&mut submitted, WHY_READ);
        } else if tight {
            self.settle(&mut submitted, WHY_MOST);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        if land_aside() && line().landed.len() <= 32 {
            return;
        }
                    }
                    list.Close()?;
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        self.own_flight(list, false, None)
    }

    /// [`Host::execute_own`]; `published`: as a submission of the title's
    /// with [`split_send`], the sender sends it, and presents `present`
    /// behind it ([`present_off_line`]).
    fn own_flight(&self, list: &HostList, published: bool, present: Option<&IDXGISwapChain3>) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], &[], true, published, None) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += 1;
            *target = *submitted;
            items.push(Late::Run(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                prelude_batch: sent.prelude_batch,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
        }
        // Published: in the air from here on; the sender sends it.
        if let Some(mut handoff) = sent.handoff {
            handoff.present = present.cloned();
            publish(handoff);
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// [`sender`]: the rest of [`Host::submit`] for a published submission
    /// ([`split_send`]), without the submission lock.
    fn send_published(&self, mut h: Handoff) {
        let began = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let split = Split::begin();
        let mut stage = crate::timeline::span("sending: copies in the card's memory");
        // The compare's results start from the beginning only when no plan
        // is out: until the flights sent so far have landed (those published
        // behind them have none yet, and only this thread sends them).
        if h.flown && self.card_results_low() {
            let pp_wf = crate::prep_parts::start();
            let sent = SENT_FENCE.load(Ordering::Relaxed);
            let waiting = std::time::Instant::now();
            relay_wait(WHY_MOST, |line| {
                !line.settling && !line.line.iter().any(|l| matches!(l, Late::Run(f) if f.fence <= sent))
            });
            SEND_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_wf);
        }
        let pp_card = crate::prep_parts::start();
        let card = h.take.take().and_then(|take| self.card_record(take, None, h.flown));
        crate::prep_parts::stop(crate::prep_parts::Part::Copies, pp_card);
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            h.lists.push(Some(check));
        }
        // The lists' preludes are lists of the submission: recorded and
        // closed before any is sent.
        let mut recorded_pb: Option<PreludeBatch> = None;
        if !h.prelude_batch_work.is_empty() {
            stage.next("sending: the lists' batched preludes");
            let pp_pre = crate::prep_parts::start();
            let (pb, cmds) = self.record_prelude_batch_offline(std::mem::take(&mut h.prelude_batch_work));
            for (slot, cmd) in cmds {
                h.lists[slot] = cmd;
            }
            recorded_pb = Some(pb);
            crate::prep_parts::stop(crate::prep_parts::Part::TexUpload, pp_pre);
        }
        // The plan (and any off-line prelude batch) goes with its flight before
        // the card can reach it.
        if card.is_some() || recorded_pb.is_some() {
            let mut line = line();
            match line.line.iter_mut().find_map(|l| match l {
                Late::Run(f) if f.number == h.number => Some(f),
                _ => None,
            }) {
                Some(flight) => {
                    if let Some(card) = card {
                        flight.card = Some(card);
                    }
                    if let Some(pb) = recorded_pb {
                        flight.prelude_batch = Some(pb);
                    }
                }
                None => fail(format_args!("a published submission is not in the line (VICTORY_SUBMIT_SPLIT)")),
            }
        }
        #[cfg(feature = "diagnostics")]
        split.part(4);
        if !h.preludes.is_empty() {
            stage.next("sending: the lists' preludes");
            let pp_pre = crate::prep_parts::start();
            h.preludes.drain(..).for_each(PreludeWork::record);
            crate::prep_parts::stop(crate::prep_parts::Part::TexUpload, pp_pre);
        }
        stage.next("sending: waiting for the heaps' records");
        let pp_wh = crate::prep_parts::start();
        drop(h.heaps);
        crate::prep_parts::stop(crate::prep_parts::Part::WaitHeap, pp_wh);
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        let pp_hs = crate::prep_parts::start();
        crate::descriptor::make_waiting();
        // The slots its steps on the card fill, after the records.
        if let Some(slots) = h.slots.take() {
            stage.next("sending: the slots steps on the card fill");
            slots.write(true);
        }
        crate::prep_parts::stop(crate::prep_parts::Part::HeapSync, pp_hs);
        #[cfg(feature = "diagnostics")]
        split.part(15);
        stage.next("sending: the lists");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            h.lists.insert(0, Some(ahead));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        #[cfg(feature = "diagnostics")]
        if let Some([front, behind]) = self.span_lists() {
            h.lists.insert(0, Some(front));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        let cuts: Vec<usize> = h.parts.iter().filter_map(|&n| h.firsts.get(n).copied()).collect();
        let pp_ecl = crate::prep_parts::start();
        // SAFETY: closed lists; the fence is ours, and its value was given
        // under the submission lock, in the order of this thread's sends.
        let signalled = unsafe {
            let mut from = 0;
            for to in cuts.into_iter().chain([h.lists.len()]) {
                self.queue.ExecuteCommandLists(&h.lists[from..to]);
                from = to;
            }
            self.queue.Signal(&self.fence, h.fence)
        };
        crate::prep_parts::stop(crate::prep_parts::Part::ExecuteCommandLists, pp_ecl);
        signaled(h.fence);
        awake::sent(&self.device);
        #[cfg(feature = "diagnostics")]
        crate::timeline::sent(sending, h.fence, stamp);
        self.card_sent();
        if let Err(e) = signalled {
            fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
        }
        SENT_FENCE.store(h.fence, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        split.part(5);
        // The present behind its copy.
        if let Some(chain) = h.present.take() {
            stage.next("sending: the host's Present");
            let pp_pr = crate::prep_parts::start();
            // SAFETY: our swap chain; no other thread calls it until this
            // present is counted made ([`present_off_line`]).
            let _ = unsafe { chain.Present(0, DXGI_PRESENT(0)) };
            crate::prep_parts::stop(crate::prep_parts::Part::WaitPresent, pp_pr);
            PRESENTS_MADE.fetch_add(1, Ordering::Release);
        }
        SEND_STATS[0].fetch_add(1, Ordering::Relaxed);
        SEND_STATS[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        crate::prep_parts::flush_local();
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.lists = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                unsafe {
                    match self.fence.SetEventOnCompletion(*submitted, self.event) {
                        Ok(()) => {
                            working(false);
                            #[cfg(feature = "diagnostics")]
                            let _card = crate::timeline::card_wait(Some(*submitted));
                            WaitForSingleObject(self.event, INFINITE);
                            stood(waiting);
                            working(true);
                        }
                        Err(e) => tracing::warn!(error = %e, "submissions sent ahead not waited for"),
                    }
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                let flights_ref: Vec<&Flight> = items
                    .iter()
                    .filter_map(|i| match i {
                        Late::Run(f) => Some(f),
                        _ => None,
                    })
                    .collect();
                if Self::landed_touches_shader_heap(&flights_ref) {
                    crate::port_journal::prep_wrote();
                }
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            let batch_free = crate::descriptor::batch_free();
            let mut released_tables = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        read_backs_flight(&flight.lists, &flight.order);
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        if let Some(pb) = flight.prelude_batch {
                            give_prelude_batch(flight.number, pb);
                        }
                        if batch_free {
                            for detached in &mut flight.lists {
                                detached.drain_tables(&mut released_tables);
                            }
                        } else {
                            for detached in &mut flight.lists {
                                detached.release_tables();
                            }
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if !released_tables.is_empty() {
                crate::descriptor::release_dynamic_batch(&released_tables, false);
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |_| stale.iter().all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to)));
                crate::watch::ask_once(ranges);
                stale = stale_under_flights(runs);
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        crate::watch::ask_once(ranges);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    ///
    /// `publish` ([`split_send`], with `late`): the submission is prepared and
    /// published, and the thread that sends submissions sends it
    /// (`Sent::handoff`); else it is sent here, after every one published.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        parts: &[usize],
        late: bool,
        publish: bool,
        heap_sync: Option<u64>,
    ) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut stage = crate::timeline::span("submit: the submission lock");
        let pp_t = crate::prep_parts::start();
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // What goes to the queue from here goes behind what was published.
        if !publish {
            wait_sent();
        }
        crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_t);
        let was_working = working(true);
        submitting(1, runs.len());
        #[cfg(feature = "diagnostics")]
        let ahead = Split::begin();
        #[cfg(feature = "diagnostics")]
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        stage.next("submit: steps given to the card");
        let pp_t = crate::prep_parts::start();
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        let mut own = if late { self.card_steps(runs, publish && off_line()) } else { None };
        crate::prep_parts::stop(crate::prep_parts::Part::Copies, pp_t);
        #[cfg(feature = "diagnostics")]
        ahead.part(12);
        stage.next("submit: waiting for flights it reads from");
        let pp_t = crate::prep_parts::start();
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none()
            && let Some(why) = late_blocked(runs)
        {
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none() && !card_steps::copied_read(&card_steps::copies(line), runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
        }
        crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_t);
        #[cfg(feature = "diagnostics")]
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted.
        // Renderer port #7 (from renderer patch #4): the round asked for when
        // the title submitted it, if that is known (`crate::port_journal`),
        // otherwise the enqueue-time `heap_sync` stamp (`SyncRounds`).
        let pp_t = crate::prep_parts::start();
        let heaps_on = crate::port_journal::on();
        let heaps_synced = match crate::port_journal::needed() {
            0 => crate::descriptor::begin_sync_heaps_for(heap_sync),
            mark => crate::descriptor::begin_sync_heaps_after(mark),
        };
        crate::prep_parts::stop(crate::prep_parts::Part::HeapSync, pp_t);
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let parts: Vec<usize> = parts.iter().map(|&n| n + usize::from(own.is_some())).collect();
        stage.next("submit: the sweep");
        let pp_t = crate::prep_parts::start();
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + 1500 {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            self.settle(&mut submitted, WHY_SYNC);
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        crate::prep_parts::stop(crate::prep_parts::Part::SweepOther, pp_t);
        let behind = late && flying();
        stage.next("submit: gathering what to ask about");
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let mut batch = Batch::default();
        #[cfg(feature = "diagnostics")]
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // What the submission asks about and refreshes in front of its
        // steps, in one walk over them ([`one_walk`]).
        let pp_t = crate::prep_parts::start();
        let walked = (refresh_front() && one_walk()).then(|| batch.gather(runs, &parts));
        crate::prep_parts::stop(crate::prep_parts::Part::Copies, pp_t);
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        let pp_watch = crate::prep_parts::start();
        if crate::watch::once() {
            // Whether a copy is asked about is looked at once, at its first
            // refresh (`VICTORY_ASK_GATHER_ONCE`): looking at every step
            // reached into each copy for it, and that wait on memory was 5%
            // of the submitting thread (profile r8, the `asked_ahead` line).
            // The span of a copy not asked about is left out at the end.
            let gather_once = crate::toggled!("VICTORY_ASK_GATHER_ONCE");
            let mut spans: ByCopy<(bool, usize, usize)> = sized(&ASKED_COPIES);
            looks: None,
            sends: None,
            stamped: Vec::new(),
                        && (gather_once || shadow.asked_ahead())
            number,
                        let (from, to) = (*address, *address + *len);
        };
        work.out += 1;
                            .or_insert_with(|| (!gather_once || shadow.asked_ahead(), from, to));
                        *span = (span.0, span.1.min(from), span.2.max(to));
                    }
                    spans.into_values().collect()
                }
        let Some((fence, value)) = work.cover.as_mut().map(|(fence, value)| {
            held(&ASKED_COPIES, spans.len());
            let ranges: Vec<(usize, usize)> =
                spans.into_values().filter(|span| span.0).map(|span| (span.1, span.2)).collect();
            #[cfg(feature = "diagnostics")]
            SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
            stage.next("submit: asking the write watch");
            crate::watch::ask_once(&ranges);
            if crate::watch::guard_batch() && crate::watch::light() {
                stage.next("submit: guarding view memory ahead");
                crate::watch::guard_ahead(&guarded_refreshes(runs));
            }
            #[cfg(feature = "diagnostics")]
            split.part(0);
            stage.next("submit: title bytes under flights' writes");
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = if behind { stale_under_flights(runs) } else { Vec::new() };
            if !stale.is_empty() {
                crate::prep_parts::stop(crate::prep_parts::Part::Watch, pp_watch);
                let pp_wf = crate::prep_parts::start();
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &ranges);
                settled += settling.elapsed();
                crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_wf);
            } else {
                crate::prep_parts::stop(crate::prep_parts::Part::Watch, pp_watch);
            }
        } else if behind && !stale_under_flights(runs).is_empty() {
            crate::prep_parts::stop(crate::prep_parts::Part::Watch, pp_watch);
            let pp_wf = crate::prep_parts::start();
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            settled += settling.elapsed();
            crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_wf);
        } else {
            crate::prep_parts::stop(crate::prep_parts::Part::Watch, pp_watch);
        }
        #[cfg(feature = "diagnostics")]
        split.part(1);
        // What flights in the air may write.
        let air = line().written.clone();
        stage.next("submit: refreshes ahead of writes");
        let pp_copies = crate::prep_parts::start();
        if let Some(walked) = walked {
            batch.refresh_walked(walked);
        } else if refresh_front() {
            batch.refresh_front(runs, &parts);
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
        }
        stage.next("submit: the lists' steps");
        for list in runs {
            list.run_deferred(&mut batch, &air, |i| own.as_ref().is_some_and(|own| own.takes(list, i)));
                    if let (Some((_, Some(before), _)), size) = (r.shadow.card_sides(), r.shadow.card_hash_size()) {
            if let Some(prelude) = list.prelude() {
                        card_pass(list, &run, size as u32, r.at, 2);
            }
                        }
                    }
        batch.fill();
        stage.next("submit: the last refreshes");
        batch.flush();
        crate::watch::ask_once_end();
        #[cfg(feature = "diagnostics")]
        split.part(2);
        stage.next("submit: snapshots");
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        #[cfg(feature = "diagnostics")]
        split.part(3);
        stage.next("submit: copies in the card's memory");
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        // (Published: the thread that sends it waits, for the flights it sent.)
        if flown && !publish && self.card_results_low() {
            crate::prep_parts::stop(crate::prep_parts::Part::Copies, pp_tail);
            let pp_wf = crate::prep_parts::start();
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
            crate::prep_parts::stop(crate::prep_parts::Part::WaitFence, pp_wf);
        } else {
            crate::prep_parts::stop(crate::prep_parts::Part::Copies, pp_tail);
        }
        let pp_card = crate::prep_parts::start();
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        let mut picked = crate::picked::declare(runs);
        // Into write-combined title memory: the card keeps it
        // (`VICTORY_WC_NO_BACK`), as with `HostList::defer_gpu_write`.
        if crate::wc::no_back() {
            let mut kept = Vec::with_capacity(picked.written.len());
            for (shadow, at, len) in picked.written.drain(..) {
                let Some((from, to)) = crate::wc::skip_back(at, len, shadow.carded(), shadow.watched_known()) else {
                    kept.push((shadow, at, len));
                    continue;
                };
                shadow.card_owns(from, to - from);
                // The ends, in pages shared with other bytes: declared.
                for (a, e) in [(at, from), (to, at + len)] {
                    if a < e {
                        kept.push((shadow.clone(), a, e - a));
                    }
                }
            }
            picked.written = kept;
        }
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        let declared = declared_writes(runs);
        let card = self.card_before(&declared, &picked, flown, this_submission);
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        crate::prep_parts::stop(crate::prep_parts::Part::Copies, pp_card);
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        #[cfg(feature = "diagnostics")]
        split.part(4);
        if publish {
            // Its fence value now, under the lock: what is sent later, by
            // any thread, signals a higher one.
            *submitted += 1;
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(list.deferred().texture_backs.iter().map(crate::texback::Back::range));
            }
            let writes = runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            SUBMISSION_US[0].fetch_add(started.elapsed().saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let handoff = Handoff {
                number: this_submission,
                fence: *submitted,
                lists,
                firsts,
                parts,
                take,
                flown,
                heaps: heaps_synced,
                slots: own.as_mut().and_then(card_steps::Taken::slots),
                preludes,
                prelude_batch_work,
                present: None,
            };
            let sent = Sent {
                number: this_submission,
                card: None,
                back,
                own,
                prelude_batch,
                texture_back_ranges,
                writes,
                handoff: Some(Box::new(handoff)),
            };
            working(was_working);
            crate::prep_parts::flush_local();
            return Some((submitted, sent));
        }
        stage.next("submit: waiting for the heaps' records");
        let pp_wh = crate::prep_parts::start();
        let heaps_began = std::time::Instant::now();
        drop(heaps_synced);
        crate::port_journal::heaps_waited(heaps_began.elapsed().as_nanos() as u64, heaps_on);
        crate::prep_parts::stop(crate::prep_parts::Part::WaitHeap, pp_wh);
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        let pp_mw = crate::prep_parts::start();
        crate::descriptor::make_waiting();
        crate::prep_parts::stop(crate::prep_parts::Part::HeapSync, pp_mw);
        #[cfg(feature = "diagnostics")]
        split.part(15);
        let prepared = std::time::Instant::now();
        stage.next("submit: sending");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        if late {
            *submitted += 1;
            #[cfg(feature = "diagnostics")]
            if let Some([front, behind]) = self.span_lists() {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                firsts.iter_mut().for_each(|first| *first += 1);
            }
            let cuts: Vec<usize> = parts.iter().filter_map(|&n| firsts.get(n).copied()).collect();
            let pp_ecl = crate::prep_parts::start();
            // SAFETY: closed lists; the fence is ours.
            let signalled = unsafe {
                let mut from = 0;
                for to in cuts.into_iter().chain([lists.len()]) {
                    self.queue.ExecuteCommandLists(&lists[from..to]);
                    from = to;
                }
                self.queue.Signal(&self.fence, *submitted)
            };
            crate::prep_parts::stop(crate::prep_parts::Part::ExecuteCommandLists, pp_ecl);
            signaled(*submitted);
            awake::sent(&self.device);
            #[cfg(feature = "diagnostics")]
            crate::timeline::sent(sending, *submitted, stamp);
            self.card_sent();
            stage.next("submit: noting what is in the air");
            if let Err(e) = signalled {
                fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
            }
            #[cfg(feature = "diagnostics")]
            split.part(5);
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(list.deferred().texture_backs.iter().map(crate::texback::Back::range));
            }
            let writes = runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                own,
                prelude_batch,
                texture_back_ranges,
                writes,
                handoff: None,
            };
            working(was_working);
            crate::prep_parts::flush_local();
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        submitting(2, runs.len());
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            let pp_ecl = crate::prep_parts::start();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                self.card_sent();
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                crate::prep_parts::stop(crate::prep_parts::Part::ExecuteCommandLists, pp_ecl);
                signaled(*submitted);
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, *submitted, stamp);
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _card = crate::timeline::card_wait(Some(*submitted));
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        working(true);
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        if let Some(pb) = prelude_batch {
            give_prelude_batch(this_submission, pb);
        }
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        crate::prep_parts::flush_local();
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        stage.next("submit: copying back");
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                #[cfg(feature = "diagnostics")]
                text.push_str(&crate::book::at_loss(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null()).then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast()).to_string_lossy().into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n).map(|(notes, pipelines, _)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(feature = "diagnostics")]
                    let indirects = run.map(|r| r.indirects.clone()).or_else(|| {
                        let n = list_number(&named)?;
                        LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&n)?.2.upgrade()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(Option<()>, Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>)> = None;
                    #[cfg(feature = "diagnostics")]
                    let noted = run.map(|r| r.notes.clone()).or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run.map(|r| r.pipelines.clone()).or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(indirects) = indirects {
                        text.push_str(&indirects_around(history, done as usize, &indirects));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    /// Ensures `bufs.slots[slot]` is in `UNORDERED_ACCESS` on this list.
    pub(crate) fn emu_slot_to_uav(&self, slot: usize, bufs: &MeshEmuBuffers) {
        self.emu_slots_to_uav_batch(1u16 << slot, bufs);
    }

    /// Transitions all slots set in `mask` that are still in `UNORDERED_ACCESS`
    /// to `NON_PIXEL_SHADER_RESOURCE` in a single batched `ResourceBarrier`.
    pub(crate) fn emu_slots_to_srv_batch(&self, mask: u16, bufs: &MeshEmuBuffers) {
        let cur = self.emu_in_srv.load(Ordering::Relaxed);
        let need = mask & !cur;
        if need == 0 {
            return;
        }
        let mut barriers = Vec::with_capacity(need.count_ones() as usize);
        for (i, (buf, _)) in bufs.slots.iter().enumerate() {
            if need & (1u16 << i) != 0 {
                barriers.push(transition(
                    buf,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ));
            }
        }
        if !barriers.is_empty() {
            // SAFETY: open list with live DEFAULT-heap mesh emulation buffers.
            unsafe { self.list.ResourceBarrier(&barriers) };
            self.emu_in_srv.store(cur | need, Ordering::Relaxed);
        }
    }

    /// Transitions all slots set in `mask` that are currently in
    /// `NON_PIXEL_SHADER_RESOURCE` back to `UNORDERED_ACCESS` in a single
    /// batched `ResourceBarrier`.
    pub(crate) fn emu_slots_to_uav_batch(&self, mask: u16, bufs: &MeshEmuBuffers) {
        let cur = self.emu_in_srv.load(Ordering::Relaxed);
        let need = cur & mask;
        if need == 0 {
            return;
        }
        let mut barriers = Vec::with_capacity(need.count_ones() as usize);
        for (i, (buf, _)) in bufs.slots.iter().enumerate() {
            if need & (1u16 << i) != 0 {
                barriers.push(transition(
                    buf,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ));
            }
        }
        if !barriers.is_empty() {
            // SAFETY: open list with live DEFAULT-heap mesh emulation buffers.
            unsafe { self.list.ResourceBarrier(&barriers) };
            self.emu_in_srv.store(cur & !need, Ordering::Relaxed);
        }
    }

    /// Restores any mesh emulation ring slots left in `NON_PIXEL_SHADER_RESOURCE`
    /// back to `UNORDERED_ACCESS` before closing the command list, preserving
    /// the cross-list invariant that every slot begins and ends in UAV state.
    pub(crate) fn emu_slots_restore(&self) {
        if self.emu_in_srv.load(Ordering::Relaxed) != 0
            && let Some(bufs) = host().and_then(|h| h.mesh_emu_buffers())
        {
            self.emu_slots_to_uav_batch(u16::MAX, bufs);
        }
    }

    pub(crate) fn close(&self) {
        let _pp = crate::prep_parts::Scope::plain(crate::prep_parts::Part::RecClose);
        let _closing = crate::timeline::span("closing a host list");
        self.twins_to_depth();
        self.textures_back();
        let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((scratch, _)) = scratch {
            self.indirect_common(&scratch);
        }
        self.batches_common();
        self.card_budget_out();
        self.take_coming();
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        // The next list may record into its allocator ([`take_allocator`]).
        if let Some(slot) = self.allocator.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            slot.closed();
        }
    }

    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(&self, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        let at = self.deferred().copies.len();
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
    }

    /// The refreshes that were still to come are put among the steps.
    fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let found = {
            let _pp = crate::prep_parts::Scope::plain(crate::prep_parts::Part::RecCloseWait);
            coming.wait()
        };
        let mut deferred = self.deferred();
        let at = at.min(deferred.copies.len());
        deferred
            .copies
            .splice(at..at, found.into_iter().map(|(shadow, from, to)| Step::Refresh(shadow, from as usize, (to - from) as usize)));
    }

    /// Every submission of the list has run (it is reset or dropped) and
    /// its last recording left its clamps' buffers in the common state: the
    /// next list that clamps takes them. The clamps zero or write what they
    /// read of them.
    fn give_clamp_buffers(&self) {
        let mut given = {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            args.1 = 0;
            std::mem::take(&mut args.0)
        };
        let args = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).take_if(|a| a.1 == clamp_bytes());
        given.extend(args.map(|a| a.0));
        if given.is_empty() {
            return;
        }
        let mut spares = CLAMP_SPARES.lock().unwrap_or_else(|e| e.into_inner());
        let room = if clamp_pool() { CLAMP_SPARES_MOST.saturating_sub(spares.len()) } else { 0 };
        let gone = given.split_off(room.min(given.len()));
        spares.append(&mut given);
        drop(spares);
        // (Freed outside the lock.)
        CLAMP_LIVE.fetch_sub(gone.len() as u64, Ordering::Relaxed);
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self.forget();
        // Its prelude's allocator: the prelude ran with its last submission
        // (with the pool let go here; without it reset when next recorded).
        if allocator_pool() {
            *self.prelude_allocator.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        // SAFETY: the list is not executing; what its allocator holds ran.
        let reset = (|| unsafe {
            let slot = begin_recording(&host().ok_or_else(windows::core::Error::empty)?.device, &self.allocator)?;
            self.list.Reset(&slot.allocator, None)
        })();
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// For a closed list whose submissions have all run, kept idle: what a
    /// reset lets go, and its allocators are let go (with the pool). Its next
    /// reset takes one ([`HostList::reset`]); until then it must not run
    /// ([`HostList::parked`]). Whether it was parked (not without the pool).
    pub(crate) fn park(&self) -> bool {
        if !allocator_pool() {
            return false;
        }
        self.forget();
        for slot in [&self.allocator, &self.prelude_allocator] {
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        true
    }

    /// Whether the list gave its allocator back ([`HostList::park`]): it is
    /// closed and empty, and running it would run what its old allocator
    /// holds now, another list's commands.
    pub(crate) fn parked(&self) -> bool {
        self.allocator.lock().unwrap_or_else(|e| e.into_inner()).is_none()
    }

    /// The prelude's allocator, its recording begun ([`begin_recording`]),
    /// and its list, made when the list first needs one. The caller records,
    /// closes, then [`Slot::closed`].
    fn prelude_parts(&self) -> Option<(std::sync::Arc<Slot>, ID3D12GraphicsCommandList)> {
        let device = &host()?.device;
        let list = self.prelude.get_or_init(|| make_prelude_list(device, &self.prelude_allocator)).clone()?;
        let slot = begin_recording(device, &self.prelude_allocator).ok()?;
        Some((slot, list))
    }

    /// What a reset lets go of the list's recording, not its D3D12 objects.
    fn forget(&self) {
        self.use_id.store(next_epoch(), Ordering::Relaxed);
        self.title_written_epoch();
        self.changed_something();
        self._alive.used();
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if crate::live_off!(crate::switch::LiveFlag::ResetReuse, "VICTORY_RESET_REUSE") {
            self.deferred().clear_reuse();
        } else {
            *self.deferred() = Deferred::default();
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        if clamp_pool() {
            self.give_clamp_buffers();
        }
    }

    /// What the list holds for the commands it recorded: its deferred work,
    /// the host textures and twins it names, the refreshes still being
    /// found. Taken out to be kept through [`retire`] while the list itself
    /// is reset and used again ([`land`]); [`HostList::reset`] then finds
    /// them empty.
    pub(crate) fn take_held(&self) -> Held {
        Held {
            _deferred: std::mem::take(&mut *self.deferred()),
            _states: std::mem::take(&mut *self.states.lock().unwrap_or_else(|e| e.into_inner())),
            _twins: std::mem::take(&mut *self.twins.lock().unwrap_or_else(|e| e.into_inner())),
            _coming: self.coming.lock().unwrap_or_else(|e| e.into_inner()).take(),
        }
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed.
    pub(crate) fn changed_something(&self) {
        let e = next_epoch();
        self.epoch.store(e, Ordering::Relaxed);
        self.write_epoch.store(e, Ordering::Relaxed);
    }

        pub(crate) fn move_texture(
            &self,
            copy: &std::sync::Arc<crate::resource::HostTexture>,
            wanted: u32,
        ) -> Option<D3D12_RESOURCE_BARRIER> {
            let wanted = legal_for(copy.flags(), wanted);
            self.changed_something();
            let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
            let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert((wanted, wanted, copy.clone()));
                    None
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    let before = std::mem::replace(&mut o.get_mut().1, wanted);
                    (before != wanted).then_some(before)
                }
            }?;
            Some(transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            ))
        }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// See [`HostList::write_epoch`]'s field: what a draw's readiness is kept by.
    pub(crate) fn write_epoch(&self) -> u64 {
        self.write_epoch.load(Ordering::Relaxed)
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let copy = crate::resource::host_copy(resource)?;
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for(copy.flags(), wanted);
        // DEPTH_READ | NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE
        const READ_ONLY: u32 = 0x20 | 0x40 | 0x80;
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                if wanted != 0 && wanted & !READ_ONLY == 0 {
                    self.epoch.store(next_epoch(), Ordering::Relaxed);
                } else {
                    self.changed_something();
                }
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_for(copy.flags(), wanted);
        self.changed_something();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let was = (u.needs, u.behind, u.writing);
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => u.writing = true,
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        if was != (u.needs, u.behind, u.writing) || copy || colour {
            self.changed_something();
        }
        // shortcut: the depth plane's twin is not drawn into the plane
        // here: the pass sets a pipeline and a target of ours, which a list
        // still recording the title's commands cannot take. This use sees
        // the plane as it was; the pass runs when the list closes
        // (`twins_to_depth`). Counted.
        if copy && !colour && twin.plane.is_some() {
            u.late = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. Only
    /// for a list that records nothing of the title's afterwards
    /// (`record_plane_pass`).
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(&self.list, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    fn twins_to_depth(&self) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        self.changed_something();
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        if !deferred.back_wanted.iter().any(|target| target.owner() == resource as usize)
            && let Some(target) = crate::texback::Target::new(resource)
        {
            deferred.back_wanted.push(target);
        }
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for target in wanted {
            self.settle(&target.copy, COPY_SOURCE);
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
            self.changed_something();
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind.
    fn prelude(&self) -> Option<ID3D12CommandList> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        if twins.is_empty() && states.is_empty() {
            return None;
        }
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
        let mut syncs = Vec::new();
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
                }
            }
        }
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(&texture.texture, host_state(real), host_state(state)));
                    if !states.contains_key(&key) {
                        barriers.push(transition(&texture.texture, host_state(state), host_state(real)));
                    }
                }
            }
        }
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = copying.get(key).copied().unwrap_or(real);
            (real != *first).then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        if barriers.is_empty() && syncs.is_empty() {
            return None;
        }
        let Some((allocator, list)) = self.prelude_parts() else {
            fail(format_args!("no host list for a state prelude"));
        };
        Some(PreludeWork {
            allocator,
            list,
            to_copy,
            syncs,
            barriers,
        })
    }

    /// Plans the transitions, depth/twin syncs, and aliasing barriers needed
    /// before this list runs, updating global texture/twin states in submission
    /// order.
    fn plan_prelude(&self, uploads: &[(crate::texture::PreludeUpload, bool)]) -> Option<PreludePlan> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut aliasing = Vec::new();
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        if syncs.is_empty() && uploads.is_empty() {
            barriers.reserve(states.len().min(32));
            for (_, &(first, last, ref copy)) in states.iter() {
                let real = copy.state.swap(last, Ordering::Relaxed);
                if real != first {
                    barriers.push(transition(&copy.texture, host_state(real), host_state(first)));
                }
            }
        } else {
            let mut copying: ByCopy<u32> = std::collections::HashMap::with_capacity_and_hasher(
                (syncs.len() * 2 + uploads.len()).max(4),
                Default::default(),
            );
            for (depth, twin, colour) in &syncs {
                let (from, to) = if *colour {
                    (depth, &twin.colour)
                } else {
                    (&twin.colour, depth)
                };
                for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                    let key = std::sync::Arc::as_ptr(texture) as usize;
                    let real = texture.state.load(Ordering::Relaxed);
                    copying.insert(key, state);
                    if real != state {
                        to_copy.push(transition(
                            &texture.texture,
                            host_state(real),
                            host_state(state),
                        ));
                        if !states.contains_key(&key) {
                            barriers.push(transition(
                                &texture.texture,
                                host_state(state),
                                host_state(real),
                            ));
                        }
                    }
                }
            }
        stage.next("submit: steps given to the card");
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
            let real = if copying.is_empty() { real } else { copying.get(key).copied().unwrap_or(real) };
            }
            None => runs,
        };
        if barriers.is_empty() && syncs.is_empty() {
            return None;
        }
        Some(PreludePlan { aliasing, to_copy, syncs, barriers })
    }

    /// Transitions the textures this list uses from their real states to the
    /// states it starts in, and updates their real states to what it leaves
    /// them in (`None` if none needs changing); if the list uses a depth-buffer
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind. For
    /// title-written textures refreshed on this submission (`uploads`), it
    /// records `CopyTextureRegion` right before the list runs.
    fn prelude(&self, uploads: &[(crate::texture::PreludeUpload, bool)]) -> Option<ID3D12CommandList> {
        let PreludePlan { aliasing, to_copy, syncs, barriers } = self.plan_prelude(uploads)?;
        let Some((allocator, list)) = self.prelude_parts() else {
            fail(format_args!("no host list for a state prelude"));
        };
        let list = &list;
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live.
        let recorded = unsafe {
            (|| {
                list.Reset(&allocator.allocator, None)?;
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                list.Close()
            })()
        };
        allocator.closed();
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// With `VICTORY_GPU_TIMING` and `VICTORY_GPU_TIMING_AFTER=1` (off
    /// unless set): a note right behind a command, so that its time on the
    /// card ends there. A command's time otherwise runs to the next note,
    /// and takes in what the layer records between them without one (the
    /// next command's preludes, the title's barriers, copies): the timing
    /// run's 2-7 ms of `InstanceCullingCS_Tree_BatchCull` a dispatch could be
    /// either. What follows is then summed as `after [<pipeline>]`.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_after(&self, what: impl FnOnce() -> String) {
        static ON: OnceLock<bool> = OnceLock::new();
        if *ON.get_or_init(|| timing() && crate::switch::on("VICTORY_GPU_TIMING_AFTER")) {
            self.note(what, None);
        }
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(&self, pipeline: usize, name: &str, kind: u32, count: u32, user: &[u32]) {
        if dred_on() || dred_light() {
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).note(pipeline, name, kind, count, user);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// pipeline's address names no other).
    pub(crate) fn bind_pipeline(&self, name: &str, pso: &ID3D12PipelineState, root: &ID3D12RootSignature) {
        {
            let mut deferred = self.deferred();
            if !deferred.bound.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.title_written();
        self.title_written_epoch();
        self.changed_something();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, None));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows.
    pub(crate) fn defer_constants(&self, dst: *mut u8, src: *const u8, len: usize, slot: (usize, u32)) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, Some(card_steps::FillTo::Slot(slot.0, slot.1))));
    }

    /// Registers `alias` as sharing the constant upload of `primary` so
    /// `card_steps` redirects `alias` too if a GPU flight wrote the source
    /// (`@cbv_dedup=1`).
    pub(crate) fn defer_constant_alias(&self, primary: (usize, u32), alias: (usize, u32)) {
        self.deferred().cbv_aliases.entry(primary).or_default().push(alias);
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone()));
        self.deferred().copies.push(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Batched [`HostList::defer_refresh`]: queues all heap-pass refreshes
    /// under one lock without cloning `Arc<Shadow>` (`@heap_pass_lite=1`).
    pub(crate) fn defer_refreshes(&self, refreshes: Vec<crate::host::aside::Refresh>) {
        let mut deferred = self.deferred();
        deferred.refreshed.reserve(refreshes.len());
        deferred.copies.reserve(refreshes.len());
        for (shadow, from, to) in refreshes {
            if shadow.in_place() {
                continue;
            }
            let len = (to - from).min(shadow.left(from)) as usize;
            if len == 0 {
                continue;
            }
            let key = (std::sync::Arc::as_ptr(&shadow) as usize, from as usize, len);
            if deferred.refreshed.insert(key) {
                deferred.copies.push(Step::Refresh(shadow, from as usize, len));
            }
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `VICTORY_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        self.changed_something();
        if crate::draw::in_order() {
            let mut deferred = self.deferred();
            deferred.shader_marks += 1;
            let mark = deferred.shader_marks;
            deferred.shader_spans.note((address, address + len), mark);
        }
        let declare = |address: usize, len: usize| {
            let mut deferred = self.deferred();
            let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
            if deferred.gpu_written.insert(key) || !declare_once() {
                deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
            }
        };
        // Into write-combined title memory: the card keeps its whole pages,
        // they are not declared (`VICTORY_WC_NO_BACK`); the ends are.
        if let Some((from, to)) = crate::wc::skip_back(address, len, shadow.carded(), shadow.watched_known()) {
            shadow.card_owns(from, to - from);
            for (a, e) in [(address, from), (to, address + len)] {
                if a < e {
                    declare(a, e - a);
                }
            }
            return;
        }
        declare(address, len);
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset (with [`buffer_pool`] one kept: what it held before is not
    /// zeroed).
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it.
        let kind = if card_steps::stage() > 1 { HELD_SHARED } else { HELD_UPLOAD };
        let (chunk, held) = held_buffer(host, kind, size)?;
        name(&chunk.buffer, || format!("list upload {size:#x}"));
        let out = (chunk.buffer.clone(), chunk.data as *mut u8);
        self.deferred().hold_upload(chunk, held, kind);
        Some(out)
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (_, gpu, _, data) = self.scratch_alloc(len, false)?;
        Some((gpu, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, gpu, _, data) = self.scratch_alloc(len, true)?;
        Some((buffer?, gpu, data))
    }

    /// [`HostList::scratch`]: the buffer, the offset in it and the CPU
    /// pointer.
    fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, _, at, data) = self.scratch_alloc(len, true)?;
        Some((buffer?, at, data))
    }

    /// [`HostList::scratch`]: optional cloned buffer (only when `need_buffer`),
    /// GPU virtual address, byte offset in the buffer, and CPU pointer.
    fn scratch_alloc(&self, len: u64, need_buffer: bool) -> Option<(Option<ID3D12Resource>, u64, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let kind = if scratch_wb() { HELD_WRITEBACK } else { HELD_UPLOAD };
            let (chunk, held) = held_buffer(host, kind, len)?;
            name(&chunk.buffer, || format!("list scratch {len:#x}"));
            let out = (need_buffer.then(|| chunk.buffer.clone()), chunk.gpu, 0, chunk.data as *mut u8);
            self.deferred().hold_upload(chunk, held, kind);
            return Some(out);
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let (chunk, size) = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let chunk = &s.chunks[s.current].0;
        let at = s.used;
        let gpu = chunk.gpu + at;
        let ptr = (chunk.data + at as usize) as *mut u8;
        let out_buf = need_buffer.then(|| chunk.buffer.clone());
        s.used += len;
        Some((out_buf, gpu, at, ptr))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; the records refused, the
            // largest cost; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            let notes = Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                if mesh_dips() {
                    FRAME_MESH[0].fetch_add(u64::from(all), Ordering::Relaxed);
                    FRAME_MESH[1].fetch_add(1, Ordering::Relaxed);
                }
                let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                for k in 0..5 {
                    words.add(k).write_volatile(0);
                }
            });
            deferred.copies.push(Step::Host(notes, (0, 0)));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let (Some(Some(card)), Some(Some((mapped, _)))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, 4, card, 4, 16);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions of the list (and
    /// its resets, past [`clamp_bytes`]). Smaller buffers replaced mid-list
    /// stay alive until [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(clamp_bytes());
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let mut alloc = needed;
        let buffer = if needed == clamp_bytes() {
            clamp_buffer("indirect arguments")?
        } else {
            alloc = prev
                .saturating_mul(2)
                .max(needed)
                .next_multiple_of(64 << 10);
            let made = host()?.uav_buffer(alloc)?;
            name(&made, || format!("indirect arguments {alloc:#x}"));
            made
        };
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, cap)) = old {
            if cap == clamp_bytes() {
                // It goes at the reset, not to the spares.
                CLAMP_LIVE.fetch_sub(1, Ordering::Relaxed);
            }
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// the list holds until it is reset, the batch's place in it
    /// and the state the buffer is in. Every batch of a recording has a place
    /// of its own: the executions before it may still read theirs.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::{JOBS, SLOT};
        let per_buf = batches_a_buffer();
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, i) = ((args.1 / batches_a_buffer()) as usize, args.1 % batches_a_buffer());
        if buffer == args.0.len() {
            args.0.push(clamp_buffer("indirect batches")?);
        }
        args.1 += 1;
        // (Its first batch finds it as the recording before left it:
        // `batches_common`.)
        let state = if i == 0 { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT };
        Some((args.0[buffer].clone(), i * JOBS * SLOT, state))
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = std::mem::take(&mut args.1).div_ceil(batches_a_buffer()) as usize;
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live buffers this recording left in
            // `INDIRECT_ARGUMENT`.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// The shader writes declared in this recording so far: a later
    /// [`HostList::shader_written_since`] with it tells writes after now.
    pub(crate) fn shader_write_mark(&self) -> u64 {
        self.deferred().shader_marks
    }

    /// Whether shaders of this recording were declared to write any of the
    /// title memory `[address, address + len)` (through any host copy)
    /// after `mark`.
    pub(crate) fn shader_written_since(&self, address: u64, len: u64, mark: u64) -> bool {
        let deferred = self.deferred();
        deferred.shader_marks > mark && deferred.shader_spans.since((address as usize, (address + len) as usize), mark)
    }

    /// Keeps `object` alive until the list is reset.
    ///
    /// With `VICTORY_KEEP_DEDUP=1` (`@keep_dedup=1`, live, default OFF),
    /// deduplicates by raw COM pointer before `QueryInterface` / `AddRef` /
    /// `Vec::push` (eliminating tens of thousands of redundant ref-count ops
    /// per frame and on reset).
    pub(crate) fn keep(&self, object: &impl Interface) {
        if crate::live_off!(crate::switch::LiveFlag::KeepDedup, "VICTORY_KEEP_DEDUP") {
            let raw = object.as_raw() as usize;
            let mut deferred = self.deferred();
            if !deferred.kept_seen.insert(raw) {
                return;
            }
            if let Ok(object) = object.cast::<windows::core::IUnknown>() {
                deferred.kept.push(object);
            }
            return;
        }
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Keeps the objects of an emulated indirect mesh draw alive in one
    /// `Deferred` lock (deduplicated by raw COM pointer under `@keep_dedup=1`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn keep_emu_mesh(
        &self,
        bounded: &ID3D12Resource,
        out_buf: &ID3D12Resource,
        meta_buf: &ID3D12Resource,
        cs_pso: &ID3D12PipelineState,
        cs_root: &ID3D12RootSignature,
        disp_sig: &ID3D12CommandSignature,
        draw_sig: &ID3D12CommandSignature,
    ) {
        let dedup = crate::live_off!(crate::switch::LiveFlag::KeepDedup, "VICTORY_KEEP_DEDUP");
        let mut deferred = self.deferred();
        macro_rules! push_one {
            ($obj:expr) => {
                if !dedup || deferred.kept_seen.insert($obj.as_raw() as usize) {
                    deferred.kept.push($obj.clone().into());
                }
            };
        }
        push_one!(bounded);
        push_one!(out_buf);
        push_one!(meta_buf);
        push_one!(cs_pso);
        push_one!(cs_root);
        push_one!(disp_sig);
        push_one!(draw_sig);
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    pub(crate) fn alias_source_changed(&self, view: &ID3D12Resource, source: &ID3D12Resource) -> bool {
        let view = view.as_raw() as usize;
        let source = source.as_raw() as usize;
        self.deferred().texture_aliases.insert(view, source) != Some(source)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.title_written();
        drop(deferred);
        self.title_written_epoch();
        self.changed_something();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (0, 0)));
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
    }

    /// A copy source owned exclusively by this list until reset after its
    /// last execution. A different list can prepare its movie plane concurrently.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let (chunk, size) = take_chunk(host()?, size)?;
        let source = chunk.buffer.clone();
        let destination = chunk.data;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred.copies.push(Step::Plane(read, Box::new(move || fill(destination))));
        Some(source)
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]).
    fn run_deferred(&self, batch: &mut Batch, air: &[(usize, usize)], taken: impl Fn(usize) -> bool) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        for (i, step) in self.deferred().copies.iter().enumerate() {
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    batch.fill();
                    batch.title_written();
                    crate::port::copied(dst, src, len);
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // Raise the heap-sync floor *after* the copy lands in
                    // title memory so any round satisfying it sees the bytes.
                    if crate::descriptor::in_shader_heap(dst, len) {
                        crate::port_journal::prep_wrote();
                    }
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    (started, len)
                }
                &Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    crate::port::filled(src, len);
                    if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    }
                    let started = std::time::Instant::now();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    (started, len)
                }
                Step::Placed(p) => {
                    let started = std::time::Instant::now();
                    let free = !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    let titles = !free && p.titles(air);
                    batch.fill();
                    if free || titles {
                        batch.title_written();
                    }
                    if !free && !titles {
                        place::left_to_landing(p.dst, p.len);
                    }
                    if titles {
                        static TAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        let n = TAKEN.fetch_add(1, Ordering::Relaxed) + 1;
                        if n.is_power_of_two() {
                            tracing::info!(
                                n,
                                dst = format_args!("{:#x}", p.dst),
                                src = format_args!("{:#x}", p.src),
                                len = p.len,
                                "a copy at its place taken for the title's own under flights' declared writes (VICTORY_PLACED_TITLE)"
                            );
                        }
                    }
                    if let Some(bytes) = p.prepare(free, titles) {
                        batch.placed.push((p.shadow.clone(), p.dst, bytes));
                    }
                    // Raise the floor after `prepare` wrote title memory (non-free
                    // placed copies land via GPU copy-back and raise the floor there).
                    if (free || titles) && crate::descriptor::in_shader_heap(p.dst, p.len) {
                        crate::port_journal::prep_wrote();
                    }
                    (started, p.len)
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        refreshes += 1;
                        refreshed += *len as u64;
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work, _) => {
                    batch.fill();
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                    }
                    let _step = crate::timeline::span("a step of ours");
                    work();
                    if matches!(step, Step::Run(_)) {
                        // (It may write anywhere, a heap's records too;
                        // raise the floor after `work()` wrote title memory.)
                        crate::port_journal::prep_wrote();
                        // It wrote title memory, where is not known here: the
                        // submission's one asking ends, later refreshes ask anew.
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::Texture(staging) => {
                    if batch.texture_due(staging) {
                        batch.due.push(staging.clone());
                        if !wide_textures() {
                            batch.refresh_textures();
                        }
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let started = std::time::Instant::now();
                    fill();
                    PREPARING[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    continue;
                }
            };
            us += started.elapsed();
            bytes += copied as u64;
        }
        PREPARING[0].fetch_add(us.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes);
            add(C::RefreshBytes, refreshed);
            SPLIT[7].fetch_add(us.as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

/// The numbers of [`HostList::epoch`].
fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> = std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// The most copies a submission's table of them held lately: the copies it
/// asks the write watch about, and those refreshed in front of its steps.
/// Grown from empty by doubling, their rehash was 3.6% of the submitting
/// thread (profile r8). It falls by 1/32 a submission, some 32 a frame, so
/// a frame's big submission still sizes the next frame's.
static ASKED_COPIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static FRONT_COPIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A table made as big as `last` says such tables were lately.
fn sized<T>(last: &std::sync::atomic::AtomicUsize) -> ByCopy<T> {
    ByCopy::with_capacity_and_hasher(last.load(Ordering::Relaxed), Default::default())
}

/// Notes that a table of `last`'s held `n` copies.
fn held(last: &std::sync::atomic::AtomicUsize, n: usize) {
    let old = last.load(Ordering::Relaxed);
    last.store(n.max(old - old / 32), Ordering::Relaxed);
}

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// Since the last frame-rate line, nanoseconds of the submitting thread's
/// preparing: the write-watch asking for a submission; the title's bytes put
/// in under flights' writes; the lists' steps, the refreshes among them; the
/// snapshots; what goes to copies in the card's memory; the lists sent; and
/// of the steps: the refreshes, and the copies and fills (those with the
/// refreshes a copy of title memory flushes). Of the asking, which ranges it
/// is of. Of the refreshes, those before ranges are given to shaders, one
/// copy at a time: nanoseconds, and how many. Ahead of all that: the wait for
/// the submission lock, the steps done on the card planned ([`card_steps`]),
/// the flights waited for, the heaps' records and what is swept; and, at the
/// end, the wait for the heaps' records.
#[cfg(feature = "diagnostics")]
static SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Since the last frame-rate line: flushes of refreshes, their refreshes,
/// those known to copy nothing, and those done on several threads.
#[cfg(feature = "diagnostics")]
static FLUSHES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Counts into [`SPLIT`].
#[cfg(feature = "diagnostics")]
struct Split(std::cell::Cell<std::time::Instant>);

#[cfg(feature = "diagnostics")]
impl Split {
    fn begin() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()))
    }

    /// Nanoseconds since the last part.
    fn so_far(&self) -> u64 {
        self.0.get().elapsed().as_nanos() as u64
    }

    /// What came since the last part was part `i`.
    fn part(&self, i: usize) {
        let now = std::time::Instant::now();
        SPLIT[i].fetch_add((now - self.0.replace(now)).as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The split of the preparing, per frame, for the frame-rate line.
#[cfg(feature = "diagnostics")]
fn split_line(frames: f64) {
    let ms: Vec<f64> = SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let f: Vec<f64> = FLUSHES.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let e: Vec<f64> = crate::watch::early_asks().iter().map(|&n| n as f64 / frames).collect();
    let a: Vec<f64> = crate::watch::asks().iter().map(|&n| n as f64 / frames).collect();
    let h: Vec<f64> = crate::draw::HEAP_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let s: Vec<f64> = crate::shadow::send_stats().iter().map(|&n| n as f64 / frames).collect();
    tracing::info!(
        "preparing per frame, the submitting thread: {:.1} ms asking the write watch ({:.1} of them finding what to ask), {:.1} putting the title's bytes under flights' \
         writes, {:.1} in the lists' steps (refreshes {:.1} in {:.0} flushes of {:.0}, {:.0} of them known to copy nothing, {:.0} on \
         several threads, {:.1} one at a time in {:.0} before shader writes; copies and fills {:.1}, the refreshes before copies among them), {:.1} snapshots, {:.1} for copies in the \
         card's memory, {:.1} sending the lists (VICTORY_LIGHT_REFRESH is {}); ahead of these {:.1} waiting for the submission lock, {:.1} \
         planning steps done on the card, {:.1} waiting for flights, {:.1} the heaps' records and what is swept; at the end {:.1} waiting \
         for the heaps' records; asked early by a thread of its own {:.0} pieces of 2 MiB, {:.1} ms (VICTORY_ASK_EARLY)",
        ms[0],
        ms[8],
        ms[1],
        ms[2],
        ms[6],
        f[0],
        f[1],
        f[2],
        f[3],
        ms[9],
        ms[10] * 1e6,
        ms[7],
        ms[3],
        ms[4],
        ms[5],
        if crate::watch::light() { "on" } else { "off" },
        ms[11],
        ms[12],
        ms[13],
        ms[14],
        ms[15],
        e[0],
        e[1] / 1e3,
    );
    tracing::info!(
        "asking about title memory per frame, all threads: {:.0} kernel askings over {:.0} MB ({:.1} ms, {:.0} pages of 4 KiB found \
         written, {:.0} askings refused); {:.0} questions about holes; view ranges: {:.0} answered by their \
         bits, {:.0} by the guards whole, {:.0} block by block; {:.0} blocks made read-only, {:.0} opened by ourselves; {:.1} ms \
         waiting for the guards, {:.1} ms changing protections; pages taken for the card: {:.1} MB compared, {:.1} MB of them \
         as they were, {:.1} MB to go up in {:.0} runs (VICTORY_SEND_CHANGED)",
        a[0],
        a[1] / 1024.0,
        a[11] / 1e6,
        a[12],
        a[10],
        a[9],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7] / 1e6,
        a[8] / 1e6,
        s[0] / 1048576.0,
        s[1] / 1048576.0,
        s[2] / 1048576.0,
        s[3],
    );
    crate::watch::stamp_line(frames);
    let c: Vec<f64> = crate::shadow::SKIP_CHECKED.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c[0] > 0.0 {
        tracing::info!(
            "refreshes left out as copying nothing, checked per frame (VICTORY_REFRESH_CHECK=1): {:.0}, {:.1} MB compared, {:.1} blocks \
             found differing, {:.2} said stale; {:.1} left out by stamps where the journal would not have, {:.2} of them differing",
            c[0],
            c[1] / 1048576.0,
            c[2],
            c[3],
            c[4],
            c[5],
        );
    }
    tracing::info!(
        "the pass over the heap's views per frame: {:.1} ms looking at slots, {:.1} their copies' spans and refreshes, {:.1} textures; the \
         first two beside the recording (VICTORY_HEAP_PASS_ASIDE), {:.1} ms waited for at the lists' close",
        h[0],
        h[1],
        h[2],
        aside::WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
    );
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}

#[cfg(test)]
mod wide_refresh_tests {
    use super::wide_refresh_enabled;

    #[test]
    fn parallel_refresh_is_default_on_multicore_and_can_be_overridden() {
        assert!(wide_refresh_enabled(None, Some(4)));
        assert!(wide_refresh_enabled(None, Some(16)));
        assert!(!wide_refresh_enabled(None, Some(2)));
        assert!(!wide_refresh_enabled(None, None));
        assert!(wide_refresh_enabled(Some("1"), Some(1)));
        assert!(!wide_refresh_enabled(Some("0"), Some(16)));
        assert!(wide_refresh_enabled(Some("auto"), Some(4)));
    }
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: ByCopy<usize>,
    /// Staging buffers (by address) refreshed since the last title write,
    /// or due to be.
    textures: std::collections::HashSet<usize>,
    /// Those due ([`Batch::refresh_textures`]).
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    fills: Vec<(usize, usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_ahead`]).
    ahead: ByCopy<(usize, usize)>,
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    front: bool,
    /// With [`one_walk`], after [`Batch::refresh_walked`]: per copy, what was
    /// refreshed in front of the steps or found fresh there, which the steps
    /// need not refresh again until title memory is written.
    walked: Option<Walked>,
    /// With stamps ([`crate::watch::stamps_on`]): the submission's standing
    /// asking, by which a refresh its copy's stamp holds is left out
    /// ([`crate::shadow::Shadow::fresh`]).
    fresh: Option<crate::watch::Standing>,
}

/// Whether a submission's steps are walked once for what it asks about and
/// what it refreshes in front of them, and its copies' stamps looked at once
/// a copy (`VICTORY_ONE_WALK=0`: walked for each, and the stamps looked at
/// for each refresh step, in front and again in the lists' steps).
fn one_walk() -> bool {
    crate::toggled!("VICTORY_ONE_WALK")
}

/// What a submission's steps refresh, per copy, gathered in one walk over
/// them ([`Batch::gather`]).
#[derive(Default)]
struct Walked {
    /// Where each copy (by address) is in `copies`.
    index: ByCopy<usize>,
    copies: Vec<Walk>,
    /// Textures to bring up to date in front of the steps ([`wide_textures`]).
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
}

/// A copy as a submission's steps refresh it.
struct Walk {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// The span of all its refreshes, if the submission's asking asks about
    /// it ([`crate::shadow::Shadow::asked_ahead`]); empty for none yet.
    asked: Option<(usize, usize)>,
    /// What is refreshed in front of the steps, as [`front_spans`] has it:
    /// its refreshes up to its first write by shaders in each part.
    front: (usize, usize),
    /// The part that last gave it to shaders (0: none).
    given: u32,
}

impl Walked {
    /// Where `shadow` is in `copies`, put there if it was not.
    fn place(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> usize {
        let copies = &mut self.copies;
        *self.index.entry(std::sync::Arc::as_ptr(shadow) as usize).or_insert_with(|| {
            copies.push(Walk {
                shadow: shadow.clone(),
                asked: shadow.asked_ahead().then_some((usize::MAX, 0)),
                front: (usize::MAX, 0),
                given: 0,
            });
            copies.len() - 1
        })
    }

    /// A refresh of `[from, to)` of the copy at `i`, in part `part`: as the
    /// asking takes it, and as [`front_spans`] takes it.
    fn refreshed(&mut self, i: usize, from: usize, to: usize, part: u32) {
        let c = &mut self.copies[i];
        if let Some(asked) = &mut c.asked {
            *asked = (asked.0.min(from), asked.1.max(to));
        }
        if c.given != part {
            c.front = (c.front.0.min(from), c.front.1.max(to));
        }
    }

    /// The ranges the submission's asking asks about, a copy each.
    fn asked(&self) -> Vec<(usize, usize)> {
        self.copies.iter().filter_map(|c| c.asked.filter(|a| a.0 < a.1)).collect()
    }

    /// Whether `[from, to)` of the copy at `key` lies in what is done in
    /// front of the steps.
    fn holds(&self, key: usize, from: usize, to: usize) -> bool {
        self.index.get(&key).is_some_and(|&i| {
            let (a, b) = self.copies[i].front;
            a <= from && to <= b
        })
    }
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0") && wide_refresh() && crate::watch::light())
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes() && (joins_asked().0 > 1 || *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_FRONT")))
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// What a part refreshes of a copy it has given to its shaders stays where it
/// stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.
fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = sized(&FRONT_COPIES);
    // (Copy, from, to), in the order they come, and the part that gave it to
    // shaders last.
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }
    held(&FRONT_COPIES, at.len());
    spans.retain(|s| s.1 < s.2);
    spans
}

/// Steps of a submission's lists from which [`Batch::refresh_front`] makes
/// each list's part beside the submitting thread (renderer port #6).
const WIDE_PLAN_STEPS: usize = 4096;

/// One list's part of [`front_spans`] (renderer port #6, [`list_front`]).
#[derive(Default)]
struct ListFront {
    /// The copies it touches, in the order of their first touch, each with
    /// the span its refreshes cover before the list's first write of it by
    /// shaders (`usize::MAX, 0`: none) and whether it writes it: what
    /// [`join_fronts`] takes.
    copies: Vec<(usize, usize, usize, bool)>,
    /// The textures to bring up to date, in order.
    textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}

/// A list's steps as [`front_spans`] takes them, folded per copy
/// ([`ListFront`]).
fn list_front(steps: &[Step], textures: bool) -> ListFront {
    let mut staged: Vec<std::sync::Arc<crate::texture::Staging>> = Vec::new();
    let touches = steps.iter().filter_map(|step| match step {
        Step::Refresh(shadow, from, len) => Some(Touch::Refresh(std::sync::Arc::as_ptr(shadow) as usize, *from, *from + *len)),
        Step::GpuWrite(shadow, ..) => Some(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
        Step::Texture(staging) if textures => {
            staged.push(staging.clone());
            None
        }
        _ => None,
    });
    let copies = fold_touches(touches);
    ListFront { copies, textures: staged }
}

/// Touches of one list, per copy in the order of their first touch: the span
/// of its refreshes before its first write, and whether it is written.
fn fold_touches(touches: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize, bool)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut copies: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut last = usize::MAX;
    for touch in touches {
        let (key, range) = match touch {
            Touch::Refresh(key, from, to) => (key, Some((from, to))),
            Touch::Write(key) => (key, None),
            _ => continue,
        };
        // (Most come several times on end.)
        let i = if copies.get(last).is_some_and(|c| c.0 == key) {
            last
        } else {
            *at.entry(key).or_insert_with(|| {
                copies.push((key, usize::MAX, 0, false));
                copies.len() - 1
            })
        };
        last = i;
        let c = &mut copies[i];
        match range {
            Some((from, to)) if !c.3 => (c.1, c.2) = (c.1.min(from), c.2.max(to)),
            Some(_) => {}
            None => c.3 = true,
        }
    }
    copies
}

/// [`front_spans`] of the lists whose parts are `lists` ([`fold_touches`]), a
/// new part of the submission beginning at each of `parts`: the same spans,
/// in the same order (`front_tests`).
fn join_keys<'a>(lists: impl Iterator<Item = &'a [(usize, usize, usize, bool)]>, parts: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = sized(&FRONT_COPIES);
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let mut part = 1;
    for (n, copies) in lists.enumerate() {
        if parts.contains(&n) {
            part += 1;
        }
        for &(key, from, to, written) in copies {
            let i = *at.entry(key).or_insert_with(|| {
                spans.push((key, usize::MAX, 0));
                given.push(0);
                spans.len() - 1
            });
            // What the list refreshes before it writes the copy counts unless
            // an earlier list of this part gave the copy to shaders.
            if given[i] != part && from < to {
                (spans[i].1, spans[i].2) = (spans[i].1.min(from), spans[i].2.max(to));
            }
            if written {
                given[i] = part;
            }
        }
    }
    held(&FRONT_COPIES, at.len());
    spans.retain(|s| s.1 < s.2);
    spans
}

/// A copy by its address (`Arc::as_ptr`), which a submission's lists hold
/// (an `Arc` in their steps) while [`Batch::refresh_front`] uses it: not
/// counted again and let go there. Each count was an atomic on a line the
/// threads beside had just read, and with the table that found a key's
/// `Arc` some 3% of the submitting thread (profile r8).
#[derive(Clone, Copy)]
struct Lent(usize);

impl Lent {
    /// SAFETY: the copy at `key` lives as long as this is used.
    unsafe fn new(key: usize) -> Lent {
        Lent(key)
    }
}

impl std::ops::Deref for Lent {
    type Target = crate::shadow::Shadow;
    fn deref(&self) -> &crate::shadow::Shadow {
        // SAFETY: as promised to `Lent::new`.
        unsafe { &*(self.0 as *const crate::shadow::Shadow) }
    }
}

/// [`join_keys`] of the lists' parts, with their copies.
///
/// SAFETY: the lists whose steps the parts are outlive what is returned.
unsafe fn join_fronts(fronts: &[ListFront], parts: &[usize]) -> Vec<(Lent, usize, usize)> {
    join_keys(fronts.iter().map(|f| f.copies.as_slice()), parts)
        .into_iter()
        // SAFETY: a key is a copy one of the lists holds.
        .map(|(key, from, to)| (unsafe { Lent::new(key) }, from, to))
        .collect()
}

#[cfg(test)]
mod front_tests {
    use super::{Touch, fold_touches, front_spans, join_keys};

    /// Random submissions of lists (refreshes and shaders' writes of a few
    /// copies, new parts now and then): each list folded on its own and the
    /// folds joined in order give what the whole submission's touches give,
    /// span for span, in the same order (renderer port #6's planning).
    #[test]
    fn lists_folded_apart_and_joined_give_the_submissions_spans() {
        let mut seed = 0x9e37_79b9_u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let lists = 1 + next(8);
            let copies = 1 + next(6);
            let mut parts = Vec::new();
            let mut whole: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole.push(Touch::Part);
                }
                let mut mine: Vec<Touch> = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(5) == 0 {
                        mine.push(Touch::Write(key));
                        whole.push(Touch::Write(key));
                    } else {
                        let from = next(100);
                        let to = from + 1 + next(50);
                        mine.push(Touch::Refresh(key, from, to));
                        whole.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter()));
            }
            let want = front_spans(whole.into_iter());
            let got = join_keys(folds.iter().map(|f| f.as_slice()), &parts);
            assert_eq!(got, want, "parts {parts:?}");
        }
    }
}

/// What a step is to the copies' refreshes, for [`written_spans`].
enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written. (Only the tests give one: the host stops its steps there instead.)
    #[cfg_attr(not(test), allow(dead_code))]
    Title,
    Nothing,
    /// Another part of the submission begins.
    Part,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (From, to, given to shaders.)
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans.into_iter().filter(|(_, s)| s.2).map(|(copy, (from, to, _))| (copy, from, to)).collect()
}

#[cfg(test)]
mod written_spans_tests {
    use super::{Touch, front_spans, split, written_spans};

    #[test]
    fn everything_is_refreshed_in_front_but_what_a_part_gave_its_shaders() {
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let found = front_spans(
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                // (Around what the part's own shaders write.)
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                // The next part's bytes under the first one's writes.
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
            .into_iter(),
        );
        assert_eq!(found, [(1, 10, 40), (2, 0, 5), (4, 7, 9)]);
    }

    /// The one walk ([`super::Walked`]) takes from the same steps what
    /// `front_spans` takes, a copy each, and for the asking the span of all
    /// of a copy's refreshes.
    #[test]
    fn one_walk_takes_what_front_spans_and_the_asking_take() {
        use super::Walked;
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let steps = || {
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
        };
        // Copies 1 to 4 (never read: nothing is refreshed here).
        let copies: Vec<_> = (0..5).map(|k| crate::shadow::Shadow::unbacked(0x1000_0000 * (k + 1), std::ptr::null_mut(), 0x1000, false)).collect();
        let mut walked = Walked::default();
        let mut part = 1;
        for step in steps() {
            match step {
                Refresh(k, from, to) => {
                    let i = walked.place(&copies[k]);
                    walked.refreshed(i, from, to, part);
                }
                Write(k) => {
                    let i = walked.place(&copies[k]);
                    walked.copies[i].given = part;
                }
                Part => part += 1,
                Title | Nothing => {}
            }
        }
        let key = |k: usize| std::sync::Arc::as_ptr(&copies[k]) as usize;
        let mut front: Vec<_> = walked
            .copies
            .iter()
            .filter(|c| c.front.0 < c.front.1)
            .map(|c| ((1..5).find(|&k| std::sync::Arc::ptr_eq(&c.shadow, &copies[k])).unwrap(), c.front.0, c.front.1))
            .collect();
        front.sort_unstable();
        assert_eq!(front, front_spans(steps().into_iter()));
        let mut asked = walked.asked();
        asked.sort_unstable();
        assert_eq!(asked, [(0, 5), (0, 9), (0, 100), (1, 2)]);
        // What is done in front holds the ranges inside it, and no other.
        assert!(walked.holds(key(1), 12, 40) && !walked.holds(key(1), 0, 100) && !walked.holds(key(3), 1, 2));
    }

    #[test]
    fn a_submission_is_cut_between_its_lists() {
        // Lists c and e are in neither half's order: they go with the first.
        let Ok([first, second]) = split(vec!['a', 'b', 'c', 'd', 'e'], vec![1, 3, 0], 1) else {
            panic!("no list is named twice");
        };
        let run = |(lists, order): &(Vec<char>, Vec<usize>)| order.iter().map(|&i| lists[i]).collect::<String>();
        assert_eq!((run(&first), run(&second)), ("b".into(), "da".into()));
        assert_eq!(first.0.len() + second.0.len(), 5);
        assert!(split(vec!['a', 'b'], vec![0, 1, 0], 2).is_err());
        assert!(split(vec!['a', 'b'], vec![0, 1], 0).is_err());
    }

    #[test]
    fn what_is_written_is_refreshed_ahead_up_to_its_write_and_to_title_writes() {
        use Touch::{Nothing, Refresh, Title, Write};
        let mut found = written_spans(
            [
                Refresh(1, 10, 20),
                Refresh(2, 0, 5),
                Nothing,
                Refresh(1, 30, 40),
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Refresh(4, 7, 9),
                Write(4),
                Title,
                Write(2),
            ]
            .into_iter(),
        );
        found.sort_unstable();
        assert_eq!(found, [(1, 10, 40), (4, 7, 9)]);
    }
}

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh())
}

fn parallel_gather_on() -> bool {
    crate::live_off!(crate::switch::LiveFlag::ParallelGather, "VICTORY_PARALLEL_GATHER")
}

#[derive(Default)]
struct ListWalk {
    copies: Vec<(std::sync::Arc<crate::shadow::Shadow>, (usize, usize), (usize, usize), bool)>,
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
}

fn walk_list_steps(steps: &[Step], textures: bool) -> ListWalk {
    let mut index: ByCopy<usize> = ByCopy::default();
    let mut seen_tex: ByCopy<()> = ByCopy::default();
    let mut out = ListWalk::default();
    let mut last = usize::MAX;
    for step in steps {
        match step {
            Step::Refresh(shadow, at, len) => {
                let to = *at + *len;
                let i = match out.copies.get(last) {
                    Some(c) if std::sync::Arc::ptr_eq(&c.0, shadow) => last,
                    _ => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        *index.entry(key).or_insert_with(|| {
                            out.copies.push((shadow.clone(), (usize::MAX, 0), (usize::MAX, 0), false));
                            out.copies.len() - 1
                        })
                    }
                };
                last = i;
                let entry = &mut out.copies[i];
                entry.1 = (entry.1.0.min(*at), entry.1.1.max(to));
                if !entry.3 {
                    entry.2 = (entry.2.0.min(*at), entry.2.1.max(to));
                }
            }
            Step::GpuWrite(shadow, ..) => {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let i = *index.entry(key).or_insert_with(|| {
                    out.copies.push((shadow.clone(), (usize::MAX, 0), (usize::MAX, 0), false));
                    out.copies.len() - 1
                });
                out.copies[i].3 = true;
            }
            Step::Texture(upload) if textures => {
                let key = std::sync::Arc::as_ptr(&upload.staging) as usize;
                if seen_tex.insert(key, ()).is_none() {
                    out.due.push(upload.staging.clone());
                }
            }
            _ => {}
        }
    }
    out
}

impl Batch {
    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        // Done in front, or found fresh there ([`one_walk`]).
        if let Some(walked) = &self.walked
            && walked.holds(key, address, end)
        {
            return;
        }
        // (Ahead of the table: with stamps nearly all of them are fresh.)
        if let Some(standing) = &self.fresh
            && shadow.fresh(address, len, standing)
        {
            return;
        }
        if self.ahead.get(&key).is_some_and(|&(from, to)| from <= address && end <= to) {
            return;
        }
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        if !self.front {
            self.ahead.remove(&(std::sync::Arc::as_ptr(shadow) as usize));
        }
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
            Self::update(&shadow, from, to);
        }
        #[cfg(feature = "diagnostics")]
        {
            let ns = started.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
            SPLIT[10].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures.insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        self.flush();
        self.ahead.clear();
        self.walked = None;
        self.textures.clear();
    }

    /// The one walk over the steps of `runs` ([`one_walk`]), a new part of
    /// the submission beginning at each of `parts`, made before the
    /// submission's asking: per copy, the span its refreshes ask about and
    /// what is refreshed in front of the steps; and the textures due.
    ///
    /// With `VICTORY_PARALLEL_GATHER=1` (`@parallel_gather=1`, live, default
    /// OFF), collapses each list's steps in parallel on `victory-wide` when
    /// `runs.len() >= 2` and total steps >= 512, then merges the compact
    /// per-list summaries in exact submission order.
    fn gather(&mut self, runs: &[&HostList], parts: &[usize]) -> Walked {
        if parallel_gather_on() && wide_refresh() && runs.len() >= 2 {
            let total_steps: usize = runs.iter().map(|list| list.deferred().copies.len()).sum();
            if total_steps >= 512 {
                #[derive(Clone, Copy)]
                struct Lists(*const *const HostList, usize);
                // SAFETY: `runs` and all referenced `HostList`s outlive `wide_each`.
                unsafe impl Send for Lists {}
                unsafe impl Sync for Lists {}
                let lists: Vec<*const HostList> = runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
                let at = Lists(lists.as_ptr(), lists.len());
                let results: std::sync::Arc<Vec<std::sync::Mutex<Option<ListWalk>>>> =
                    std::sync::Arc::new((0..runs.len()).map(|_| std::sync::Mutex::new(None)).collect());
                let out = results.clone();
                let textures = wide_textures();
                crate::shadow::wide_each(runs.len(), move |n| {
                    let at = at;
                    // SAFETY: `n < at.1` and `list` is live for the duration of `wide_each`.
                    let list = unsafe { &**at.0.add(n) };
                    debug_assert!(n < at.1);
                    let walk = walk_list_steps(&list.deferred().copies, textures);
                    *out[n].lock().unwrap_or_else(|e| e.into_inner()) = Some(walk);
                });
                drop(lists);
                let mut walked = Walked::default();
                let mut part = 1u32;
                for (n, slot) in results.iter().enumerate() {
                    if parts.contains(&n) {
                        part += 1;
                    }
                    let Some(lw) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                        continue;
                    };
                    for (shadow, asked_span, front_span, wrote) in lw.copies {
                        let i = walked.place(&shadow);
                        let c = &mut walked.copies[i];
                        if let Some(asked) = &mut c.asked
                            && asked_span.0 < asked_span.1
                        {
                            *asked = (asked.0.min(asked_span.0), asked.1.max(asked_span.1));
                        }
                        if c.given != part && front_span.0 < front_span.1 {
                            c.front = (c.front.0.min(front_span.0), c.front.1.max(front_span.1));
                        }
                        if wrote {
                            c.given = part;
                        }
                    }
                    for staging in lw.due {
                        if self.texture_due(&staging) {
                            walked.due.push(staging);
                        }
                    }
                }
                return walked;
            }
        }
        let mut walked = Walked::default();
        let mut part = 1;
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                part += 1;
            }
            // The copy of the refresh before (most come several times on end).
            let mut last = usize::MAX;
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => {
                        let i = match walked.copies.get(last) {
                            Some(c) if std::sync::Arc::ptr_eq(&c.shadow, shadow) => last,
                            _ => walked.place(shadow),
                        };
                        last = i;
                        walked.refreshed(i, *at, *at + *len, part);
                    }
                    Step::GpuWrite(shadow, ..) => {
                        let i = walked.place(shadow);
                        walked.copies[i].given = part;
                    }
                    Step::Texture(upload) if wide_textures() => {
                        if self.texture_due(&upload.staging) {
                            walked.due.push(upload.staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        walked
    }

    /// [`Batch::refresh_front`] from the one walk ([`Batch::gather`]): each
    /// copy's stamp is looked at once, for all it refreshes in front, and
    /// what the steps would refresh of it there is known done.
    fn refresh_walked(&mut self, mut walked: Walked) {
        let fresh = crate::watch::stamps_on().then(crate::watch::standing);
        let due = std::mem::take(&mut walked.due);
        let mut spans = Vec::new();
        for c in &walked.copies {
            let (from, to) = c.front;
            if from >= to {
                continue;
            }
            if let Some(standing) = &fresh
                && c.shadow.fresh(from, to - from, standing)
            {
                continue;
            }
            spans.push((c.shadow.clone(), from, to));
        }
        self.front = true;
        self.fresh = fresh;
        self.walked = Some(walked);
        self.refresh_spans_do(spans, due);
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        let mut planning = crate::timeline::span("refreshes in front: the steps gathered");
        let mut due = Vec::new();
        let fresh = crate::watch::stamps_on().then(crate::watch::standing);
        // Renderer port #6: each list's part made on the threads beside, and
        // joined here in order (`list_front`, `join_fronts`): one submission
        // a frame has most of the frame's steps, 3-6 ms of this alone (run
        // guard-4).
        let steps: usize = runs.iter().map(|list| list.deferred().copies.len()).sum();
        if crate::watch::port_guard_plan() && runs.len() >= 2 && steps >= WIDE_PLAN_STEPS {
            #[derive(Clone, Copy)]
            struct Lists(*const *const HostList, usize);
            // SAFETY: the lists outlive the call, which waits for every job.
            unsafe impl Send for Lists {}
            unsafe impl Sync for Lists {}
            let lists: Vec<*const HostList> = runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
            let at = Lists(lists.as_ptr(), lists.len());
            let fronts: std::sync::Arc<Vec<std::sync::Mutex<Option<ListFront>>>> =
                std::sync::Arc::new((0..runs.len()).map(|_| std::sync::Mutex::new(None)).collect());
            let out = fronts.clone();
            let textures = wide_textures();
            crate::shadow::wide_each(runs.len(), move |n| {
                let at = at;
                // SAFETY: as above; a list's deferred steps are behind its lock.
                let list = unsafe { &**at.0.add(n) };
                debug_assert!(n < at.1);
                let front = list_front(&list.deferred().copies, textures);
                *out[n].lock().unwrap_or_else(|e| e.into_inner()) = Some(front);
            });
            drop(lists);
            planning.next("refreshes in front: the spans");
            let fronts: Vec<ListFront> = fronts.iter().map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()).collect();
            for front in &fronts {
                for staging in &front.textures {
                    if self.texture_due(staging) {
                        due.push(staging.clone());
                    }
                }
            }
            // SAFETY: `runs` outlive the call, and so the spans.
            let spans = unsafe { join_fronts(&fronts, parts) };
            self.refresh_spans(spans, due, planning);
            return;
        }
        let mut touches = Vec::new();
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                touches.push(Touch::Part);
            }
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => touches.push(Touch::Refresh(std::sync::Arc::as_ptr(shadow) as usize, *at, *at + *len)),
                    Step::GpuWrite(shadow, ..) => touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                    Step::Texture(staging) if wide_textures() => {
                        if self.texture_due(staging) {
                            due.push(staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        planning.next("refreshes in front: the spans");
        let spans: Vec<_> = front_spans(touches.into_iter())
            .into_iter()
            // SAFETY: a key is a copy one of `runs` holds, and they outlive the call.
            .map(|(key, from, to)| (unsafe { Lent::new(key) }, from, to))
            .collect();
        self.fresh = fresh;
        self.refresh_spans(spans, due, planning);
    }

    /// The rest of [`Batch::refresh_front`]: `spans` brought up to date in
    /// front, and the textures `due`.
    fn refresh_spans(
        &mut self,
        spans: Vec<(Lent, usize, usize)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
        planning: crate::timeline::Span,
    ) {
        planning.end();
        self.front = true;
        self.ahead.reserve(spans.len());
        for &(copy, from, to) in &spans {
            self.ahead.insert(copy.0, (from, to));
        }
        self.refresh_spans_do(spans, due);
    }

    /// Whether unchanged refresh spans are filtered out (in parallel when many)
    /// BEFORE `ask_ahead()` / `GetWriteWatch` asking (Dark-Victory `4ecf4d9`).
    /// Default OFF (`@drop_noop_refresh=1` or `VICTORY_DROP_NOOP_REFRESH=1`).
    fn drop_noop_refresh_on() -> bool {
        crate::live_off!(crate::switch::LiveFlag::DropNoopRefresh, "VICTORY_DROP_NOOP_REFRESH")
    }

    /// Drops refresh spans already known to copy nothing before `ask_ahead()`
    /// asks the kernel or workers are woken (in parallel when > 256).
    fn drop_noop(spans: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>) {
        if spans.is_empty() {
            return;
        }
        const PARALLEL: usize = 256;
        const GROUP: usize = 64;
        #[cfg(feature = "diagnostics")]
        let all = spans.len();
        if spans.len() > PARALLEL {
            use std::sync::atomic::AtomicBool;
            let shared = std::sync::Arc::new(std::mem::take(spans));
            let keep: std::sync::Arc<Vec<AtomicBool>> =
                std::sync::Arc::new((0..shared.len()).map(|_| AtomicBool::new(false)).collect());
            {
                let (shared, keep) = (shared.clone(), keep.clone());
                crate::shadow::wide_chunks(shared.len(), GROUP, move |range| {
                    for i in range {
                        let (shadow, from, to) = &shared[i];
                        keep[i].store(!shadow.nothing_new(*from, *to - *from), Ordering::Relaxed);
                    }
                });
            }
            let mut out = Vec::with_capacity(shared.len());
            for (i, span) in std::sync::Arc::try_unwrap(shared)
                .unwrap_or_else(|shared| (*shared).clone())
                .into_iter()
                .enumerate()
            {
                if keep[i].load(Ordering::Relaxed) {
                    out.push(span);
                }
            }
            *spans = out;
        } else {
            spans.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
        }
        #[cfg(feature = "diagnostics")]
        FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
    }

    /// Of [`Batch::refresh_front`]: `spans` (copy, from, to) and the textures
    /// `due` are brought up to date, on several threads.
    fn refresh_spans_do(
        &mut self,
        spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
    ) {
        #[cfg(feature = "diagnostics")]
        {
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        }
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));
        // Those known to copy nothing are said so here, unless they are very
        // many: then beside the others (or dropped in parallel ahead of
        // `ask_ahead()` under `@drop_noop_refresh=1`).
        const FEW: usize = 256;
        let mut spans = spans;
        let batch = crate::watch::refresh_batch();
        let drop_noop = Self::drop_noop_refresh_on();
        // (Renderer port #6: on the threads beside, whatever their number.)
        let many = spans.len() > FEW || crate::watch::port_guard_plan() && spans.len() + due.len() >= 4;
        if batch {
            let _known = crate::timeline::span("refreshes in front: batched no-op filter");
            let all = spans.len();
            if all <= FEW {
                let mut to_register = Vec::new();
                {
                    let journal = crate::watch::read_journal();
                    spans.retain(|(shadow, from, to)| !shadow.nothing_new_with(&journal, *from, *to - *from, &mut to_register));
                }
                if !to_register.is_empty() {
                    crate::shadow::Shadow::register_stamps(to_register);
                }
            } else {
                use std::sync::atomic::AtomicBool;
                let shared = std::sync::Arc::new(std::mem::take(&mut spans));
                let nothing: std::sync::Arc<Vec<AtomicBool>> = std::sync::Arc::new((0..all).map(|_| AtomicBool::new(false)).collect());
                {
                    let (shared, nothing) = (shared.clone(), nothing.clone());
                    crate::shadow::wide_chunks(all, 64, move |range| {
                        let mut to_register = Vec::new();
                        {
                            let journal = crate::watch::read_journal();
                            for i in range {
                                let (shadow, from, to) = &shared[i];
                                if shadow.nothing_new_with(&journal, *from, *to - *from, &mut to_register) {
                                    nothing[i].store(true, Ordering::Relaxed);
                                }
                            }
                        }
                        if !to_register.is_empty() {
                            crate::shadow::Shadow::register_stamps(to_register);
                        }
                    });
                }
                spans = std::sync::Arc::try_unwrap(shared).unwrap_or_else(|s| (*s).clone());
                let mut at = 0;
                spans.retain(|_| {
                    let keep = !nothing[at].load(Ordering::Relaxed);
                    at += 1;
                    keep
                });
            }
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
        } else if drop_noop {
            let _known = crate::timeline::span("refreshes in front: drop no-op spans");
            Self::drop_noop(&mut spans);
        } else if !many {
            let _known = crate::timeline::span("refreshes in front: those known to copy nothing");
            #[cfg(feature = "diagnostics")]
            let all = spans.len();
            spans.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
        }
        let ahead = spans.len() > 1;
        if ahead {
            let ranges: Vec<(usize, usize)> = spans.iter().filter(|r| r.0.asked_ahead()).map(|r| (r.1, r.2)).collect();
            crate::watch::ask_ahead(&ranges);
        }
        #[cfg(feature = "diagnostics")]
        FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
        crate::shadow::wide_each(spans.len() + due.len(), move |i| {
            // The textures first: they are the longer pieces.
            let Some(i) = i.checked_sub(due.len()) else {
                due[i].refresh();
                return;
            };
            let (shadow, from, to) = &spans[i];
            if !batch && !drop_noop && many && shadow.nothing_new(*from, *to - *from) {
                #[cfg(feature = "diagnostics")]
                FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                return;
            }
            Self::update(shadow, *from, *to);
        });
        if ahead {
            crate::watch::ask_ahead_done();
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed)).iter().zip(before).map(|(now, was)| now.saturating_sub(was)).collect::<Vec<_>>();
        PREPARING[2].fetch_sub(summed[1], Ordering::Relaxed);
        PREPARING[0].fetch_sub(summed[0], Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    fn refresh_ahead(&mut self, runs: &[&HostList], taken: impl Fn(&HostList, usize) -> bool) {
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        'steps: for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                touches.push(match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        Touch::Refresh(key, *at, *at + *len)
                    }
                    Step::GpuWrite(shadow, ..) => Touch::Write(std::sync::Arc::as_ptr(shadow) as usize),
                    Step::Copy(..) if taken(list, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                    _ => Touch::Nothing,
                });
            }
        }
        let due: Vec<_> = written_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        for (shadow, from, to) in &due {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        #[cfg(feature = "diagnostics")]
        let began = std::time::Instant::now();
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        crate::shadow::wide_each(due.len(), move |i| {
            let (shadow, from, to) = &due[i];
            if !shadow.nothing_new(*from, *to - *from) {
                Self::update(shadow, *from, *to);
            }
        });
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            let ns = began.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// The fills noted are done.
    fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        if self.fills.len() < FEW {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            let fills = std::mem::take(&mut self.fills);
            crate::shadow::wide_each(fills.len().div_ceil(PART), move |i| {
                for &(dst, src, len) in fills.iter().skip(i * PART).take(PART) {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
        }
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    fn refresh_textures(&mut self) {
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let due = std::mem::take(&mut self.due);
        crate::shadow::wide_each(due.len(), move |i| due[i].refresh());
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
    }

    fn flush(&mut self) {
        self.refresh_textures();
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        let _flush = crate::timeline::span("refreshes of copies");
        self.flush_all();
        #[cfg(feature = "diagnostics")]
        {
            SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
        }
    }

    fn flush_all(&mut self) {
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
        const FEW: usize = 256;
        let light = crate::watch::light();
        // Renderer port #6: looked at on the threads beside, below.
        let beside = light && crate::watch::port_guard_plan() && wide_refresh() && self.refreshes.len() >= 4;
        let drop_noop = light && Self::drop_noop_refresh_on();
        if drop_noop {
            let started = std::time::Instant::now();
            Self::drop_noop(&mut self.refreshes);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        } else if light && self.refreshes.len() <= FEW && !beside {
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let all = self.refreshes.len();
            if crate::watch::refresh_batch() {
                let mut to_register = Vec::new();
                {
                    let journal = crate::watch::read_journal();
                    self.refreshes.retain(|(shadow, from, to)| {
                        !shadow.nothing_new_with(&journal, *from, *to - *from, &mut to_register)
                    });
                }
                if !to_register.is_empty() {
                    crate::shadow::Shadow::register_stamps(to_register);
                }
            } else {
                self.refreshes.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
            }
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - self.refreshes.len()) as u64, Ordering::Relaxed);
        }
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && self.refreshes.len() >= 4 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            if light {
                // A number to a free thread, not a job to each copy.
                let refreshes = std::mem::take(&mut self.refreshes);
                if crate::watch::refresh_batch() {
                    const CHUNK: usize = 32;
                    let check_noop = !drop_noop && (refreshes.len() > FEW || beside);
                    crate::shadow::wide_chunks(refreshes.len(), CHUNK, move |range| {
                        if !check_noop {
                            for i in range {
                                let (shadow, from, to) = &refreshes[i];
                                Self::update(shadow, *from, *to);
                            }
                            return;
                        }
                        let mut dirty = [0usize; CHUNK];
                        let mut dirty_n = 0usize;
                        let mut to_register = Vec::new();
                        #[cfg(feature = "diagnostics")]
                        let mut skipped = 0u64;
                        {
                            let journal = crate::watch::read_journal();
                            for i in range {
                                let (shadow, from, to) = &refreshes[i];
                                let noop = shadow.nothing_new_with(&journal, *from, *to - *from, &mut to_register);
                                #[cfg(feature = "diagnostics")]
                                if noop {
                                    skipped += 1;
                                }
                                if !noop {
                                    dirty[dirty_n] = i;
                                    dirty_n += 1;
                                }
                            }
                        }
                        if !to_register.is_empty() {
                            crate::shadow::Shadow::register_stamps(to_register);
                        }
                        #[cfg(feature = "diagnostics")]
                        if skipped > 0 {
                            FLUSHES[2].fetch_add(skipped, Ordering::Relaxed);
                        }
                        for &i in &dirty[..dirty_n] {
                            let (shadow, from, to) = &refreshes[i];
                            Self::update(shadow, *from, *to);
                        }
                    });
                } else {
                    crate::shadow::wide_each(refreshes.len(), move |i| {
                        let (shadow, from, to) = &refreshes[i];
                        if !drop_noop && (refreshes.len() > FEW || beside) && shadow.nothing_new(*from, *to - *from) {
                            #[cfg(feature = "diagnostics")]
                            FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                        Self::update(shadow, *from, *to);
                    });
                }
            } else {
                let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                    .refreshes
                    .drain(..)
                    .map(|(shadow, from, to)| Box::new(move || Self::update(&shadow, from, to)) as Box<dyn FnOnce() + Send>)
                    .collect();
                crate::shadow::wide_run(jobs);
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded.
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let since = crate::watch::changes();
    // (A title destination that is away only while the runtime changes a
    // mapping beside it is written when that is done.)
    let whole = read(src, dst, len) || title_dst && crate::watch::again_after_change(since, || read(src, dst, len));
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        crate::watch::lost("a copy of the title's", dst as usize, len);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    zero(to, n);
                }
            });
        }
    });
}

/// Zeros at `to`, in one 4 KiB page or two. It may be title memory (the
/// destination of a title's copy), which can go between the question whether
/// it is there and this.
fn zero(to: *mut u8, n: usize) {
    static ZEROS: [u8; 4096] = [0; 4096];
    if n <= ZEROS.len() && crate::safecopy::on() {
        // SAFETY: a destination that is not there fails the copy.
        if !unsafe { crate::safecopy::copy(to, ZEROS.as_ptr(), n) } {
            crate::watch::lost("zeros", to as usize, n);
        }
        return;
    }
    // SAFETY: inside the destination, which is mapped.
    unsafe { to.write_bytes(0, n) };
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads what is there of the `dst.len()` bytes of title memory at `src`,
/// zeros for the rest; returns how many bytes were there. Safe while the
/// runtime remaps title memory (the kernel, or a copy that takes the fault,
/// reads). What the runtime's record says is mapped is read in one go each,
/// and by pieces where that fails; memory it has no record of by pieces.
pub(crate) fn read_there(src: *const u8, dst: &mut [u8]) -> usize {
    dst.fill(0);
    let (start, len) = (src as usize, dst.len());
    let mut got = 0;
    let mut runs = crate::inplace::shown_runs(start, len);
    if runs.is_empty() {
        runs.push((start, len));
    }
    for (at, n) in runs {
        let piece = &mut dst[at - start..at - start + n];
        if read_into(at as *const u8, piece) {
            got += n;
            continue;
        }
        // (What failed may have written its first pages.)
        piece.fill(0);
        for_pieces(at, n, 64 << 10, |from, n| {
            let piece = &mut dst[from - start..from - start + n];
            if read_into(from as *const u8, piece) {
                got += n;
                return;
            }
            piece.fill(0);
            for_pieces(from, n, 4 << 10, |from, n| {
                let piece = &mut dst[from - start..from - start + n];
                if read_into(from as *const u8, piece) {
                    got += n;
                } else {
                    piece.fill(0);
                }
            });
        });
    }
    got
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if crate::safecopy::on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes;
        // a source page that is not there fails the copy.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let direct = direct_writes();
    let since = crate::watch::changes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        if crate::safecopy::on() {
            // SAFETY: the source is ours; a destination page that is not
            // there, or not writable, fails the copy.
            return unsafe { crate::safecopy::copy(at as *mut u8, from, n) };
        }
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if write(at, n) {
                    return;
                }
                // The kernel's write (`VICTORY_SAFE_COPY=0`) fails where a
                // refresh guarded the block again since the caller opened
                // it; and any where the runtime was changing a mapping.
                crate::watch::writing(at, n);
                if !write(at, n) && !crate::watch::again_after_change(since, || write(at, n)) {
                    crate::watch::lost("a host copy's bytes", at, n);
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// A buffer in the upload heap, mapped for writing.
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let kept = if read_back_pool() { READ_BACKS.lock().unwrap_or_else(|e| e.into_inner()).take(size.max(1)) } else { None };
        if let Some(ReadBack(buffer)) = kept {
            // A committed buffer is born zeroed, and a copy may write less
            // than its reader reads (`list::read_back` with a source box):
            // a kept one is zeroed, as a new one is.
            let mut data = std::ptr::null_mut();
            // SAFETY: a read-back buffer no list holds, of `size` bytes.
            unsafe {
                if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                    std::ptr::write_bytes(data.cast::<u8>(), 0, size.max(1) as usize);
                    buffer.Unmap(0, None);
                    READ_BACK_STATS[1].fetch_add(1, Ordering::Relaxed);
                    return Some(buffer);
                }
            }
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let create = |buffer: &mut Option<ID3D12Resource>| {
            // SAFETY: plain creation of a read-back buffer.
            unsafe {
                self.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    buffer,
                )
            }
        };
        let mut made = create(&mut buffer);
        if made.is_err() && crate::fetchmem::on() {
            // A small buffer must not cost the title its life: one more try after a moment, while the card
            // retires what it holds; the caller goes on without a read back.
            std::thread::sleep(std::time::Duration::from_millis(5));
            buffer = None;
            made = create(&mut buffer);
        }
        match made {
            Ok(()) => {
                READ_BACK_STATS[0].fetch_add(1, Ordering::Relaxed);
                buffer
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        let direct = upload_resident();
        let flags = if direct { D3D12_HEAP_FLAG_NONE } else { not_resident() };
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    flags,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    if !direct {
                        resident(&self.device, b)?;
                    }
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "an upload buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }

    /// CPU-cached (`WRITE_BACK`, `L0`) read-only GPU buffer in `COMMON` state
    /// (implicitly promotable to `COPY_SOURCE` / `SRV` / `CBV` and decaying
    /// back to `COMMON` after each submission). Lets CPU upload fills hit L3
    /// cache instead of bypassing it through write-combined `UPLOAD` memory.
    pub(crate) fn writeback_upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU write-back L0 buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    resident(&self.device, b)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "a write-back upload buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no write-back upload buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;

/// A plane of a present: its host texture, the host state it is in and
/// stays in, and the part of it that is shown (left, top, right, bottom;
/// `None`: all of it).
pub(crate) type Shown<'a> = (&'a ID3D12Resource, u32, Option<[u32; 4]>);

/// The pass that shows a present of several planes, as the console's
/// display does: one triangle over the back buffer for each plane, bottom
/// first, the part of the plane that is shown stretched over it with a
/// smooth filter. A plane over the first is blended by its alpha, its
/// colour taken as already multiplied by it (what blending into a cleared
/// plane leaves there); the first is drawn solid.
const COMPOSE: &str = r#"
#define RS "RootConstants(num32BitConstants = 5, b0), DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter = FILTER_MIN_MAG_LINEAR_MIP_POINT, addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP, visibility = SHADER_VISIBILITY_PIXEL)"
cbuffer shown : register(b0) {
    float2 origin;
    float2 extent;
    float solid;
};
Texture2D<float4> plane : register(t0);
SamplerState smooth : register(s0);
struct Corner {
    float4 at : SV_Position;
    float2 uv : TEXCOORD;
};
Corner corner(uint i : SV_VertexID) {
    Corner c;
    float2 p = float2(float(i & 1) * 2.0, float(i >> 1) * 2.0);
    c.at = float4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
    c.uv = origin + p * extent;
    return c;
}
[RootSignature(RS)]
float4 layer(Corner c) : SV_Target {
    float4 colour = plane.Sample(smooth, c.uv);
    colour.a = max(colour.a, solid);
    return colour;
}
"#;

/// The compose pass's root signature and pipeline for a back buffer of
/// `format`, made when first needed (`None`: the host refused).
fn compose_pipeline(format: DXGI_FORMAT) -> Option<PlanePipeline> {
    static MADE: Mutex<Vec<(i32, Option<PlanePipeline>)>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, pipeline)) = made.iter().find(|m| m.0 == format.0) {
        return pipeline.clone();
    }
    let make = || -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(COMPOSE, s!("corner"), s!("vs_5_1"))?;
        let ps = compile(COMPOSE, s!("layer"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        targets[0] = format;
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: targets,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    };
    let pipeline = match make() {
        Ok(pipeline) => Some(pipeline),
        Err(e) => {
            tracing::warn!(
                error = %e,
                format = format.0,
                "no pipeline to compose a present's planes: the first plane alone is shown"
            );
            None
        }
    };
    made.push((format.0, pipeline.clone()));
    pipeline
}

/// What [`COMPOSE`] is told of a plane: where in the texture (0..1) the
/// part shown starts and how far it reaches. The whole texture unless
/// `part` names a part inside one of `width` by `height`.
fn shown_part(part: Option<[u32; 4]>, width: u32, height: u32) -> [f32; 4] {
    match part {
        Some([left, top, right, bottom])
            if left < right && top < bottom && right <= width && bottom <= height =>
        {
            let (w, h) = (width as f32, height as f32);
            [left as f32 / w, top as f32 / h, (right - left) as f32 / w, (bottom - top) as f32 / h]
        }
        _ => [0.0, 0.0, 1.0, 1.0],
    }
}

#[cfg(test)]
#[test]
fn a_plane_is_shown_whole_unless_a_part_inside_it_is_named() {
    assert_eq!(shown_part(None, 1920, 1080), [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(shown_part(Some([0, 0, 960, 540]), 1920, 1080), [0.0, 0.0, 0.5, 0.5]);
    assert_eq!(shown_part(Some([480, 270, 1920, 1080]), 1920, 1080), [0.25, 0.25, 0.75, 0.75]);
    // Empty, inside out or past the texture: not a part of it.
    assert_eq!(shown_part(Some([0, 0, 0, 0]), 1920, 1080), [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(shown_part(Some([8, 8, 4, 4]), 1920, 1080), [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(shown_part(Some([0, 0, 3840, 2160]), 1920, 1080), [0.0, 0.0, 1.0, 1.0]);
}

#[cfg(test)]
#[test]
fn card_compare_pipeline_builds() {
    if let Some(host) = host() {
        host.make_card_work()
            .map(|_| ())
            .expect("card memory compare pipeline on the host D3D12 device");
    }
}

/// On the host device (none: nothing is checked): a plane with no alpha
/// under a half-clear one of another size comes out as the first, solid,
/// with the second's colour added over half of it.
#[cfg(all(test, feature = "diagnostics"))]
#[test]
fn planes_are_composed_bottom_first() {
    let Some(host) = host() else {
        return;
    };
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    assert!(composes(format), "the compose pass's shaders and pipeline");
    let target = D3D12_RESOURCE_STATE_RENDER_TARGET;
    let texture = |width: u64, height: u32| -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, target, None, &mut made)
                .expect("a texture");
        }
        made.expect("a texture")
    };
    let (bottom, top, back) = (texture(4, 4), texture(8, 8), texture(8, 8));
    let list = host.new_list().expect("a host list");
    let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    // SAFETY: an open list of ours and live textures in the states named.
    let (buffer, footprint) = unsafe {
        let l = &list.list;
        l.ClearRenderTargetView(host.rtv(Some(&bottom), None), &[0.2, 0.4, 0.6, 0.0], None);
        l.ClearRenderTargetView(host.rtv(Some(&top), None), &[0.4, 0.0, 0.2, 0.5], None);
        l.ClearRenderTargetView(host.rtv(Some(&back), None), &[1.0, 1.0, 1.0, 1.0], None);
        l.ResourceBarrier(&[transition(&bottom, target, read), transition(&top, target, read)]);
        let planes = [(&bottom, read.0 as u32, None), (&top, read.0 as u32, Some([0, 0, 4, 4]))];
        record_compose(l, &back, (8, 8, format), &planes);
        l.ResourceBarrier(&[transition(&back, target, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        crate::capture::read_back(&host.device, l, &back).expect("a readback buffer")
    };
    list.close();
    host.execute(&[&list]);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy has run; the buffer holds the 8 rows of the footprint.
    let pixels: Vec<[u8; 4]> = unsafe {
        buffer.Map(0, None, Some(&mut data)).expect("the readback buffer mapped");
        let at = |x: usize, y: usize| {
            data.cast::<u8>()
                .add(footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize + x * 4)
                .cast::<[u8; 4]>()
                .read_unaligned()
        };
        [(0, 0), (7, 0), (0, 7), (7, 7), (3, 4)].map(|(x, y)| at(x, y)).to_vec()
    };
    // 0.2 * 0.5 + 0.4, 0.4 * 0.5, 0.6 * 0.5 + 0.2, of 255.
    for [r, g, b, _] in pixels {
        assert!(r.abs_diff(128) <= 2 && g.abs_diff(51) <= 2 && b.abs_diff(128) <= 2, "{r} {g} {b}");
    }
}

/// Records into `list` the [`COMPOSE`] pass: `planes`, bottom first and
/// readable by pixel shaders, into `back`, a render target of `width` by
/// `height` in `format` (one [`composes`] for). It is for a list that
/// records nothing else that draws.
///
/// shortcut: a plane's typeless format is read as the plain one of its
/// family and one already typed as it is, into a back buffer of the plain
/// format: planes in an sRGB format would need the back buffer's sRGB view.
fn record_compose(
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    (width, height, format): (u32, u32, DXGI_FORMAT),
    planes: &[Shown],
) {
    // The views ring of the depth planes' pass: a heap of ours like any.
    let (Some(host), Some(pass), Some((root, pipeline))) =
        (host(), plane_pass(), compose_pipeline(format))
    else {
        return;
    };
    let target = host.rtv(Some(back), None);
    // SAFETY: an open list; slots of our heap; live resources and objects
    // (the pass's own live as long as the process).
    unsafe {
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: width as f32,
            Height: height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        }]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        for (i, &(texture, _, part)) in planes.iter().enumerate() {
            let of = texture.GetDesc();
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: swap_format(of.Format).filter(|_| typeless(of.Format)).unwrap_or(of.Format),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            host.device.CreateShaderResourceView(texture, Some(&view), cpu);
            let [x, y, w, h] = shown_part(part, of.Width as u32, of.Height);
            let shown = [x, y, w, h, if i == 0 { 1.0 } else { 0.0 }];
            list.SetGraphicsRoot32BitConstants(0, 5, shown.as_ptr().cast(), 0);
            list.SetGraphicsRootDescriptorTable(1, gpu);
            list.DrawInstanced(3, 1, 0, 0);
        }
    }
}

/// Whether [`record_compose`] can draw into a back buffer of `format`.
fn composes(format: DXGI_FORMAT) -> bool {
    plane_pass().is_some() && compose_pipeline(format).is_some()
}

/// Whether a format is one of the typeless ones a present plane comes in
/// (those [`swap_format`] knows).
fn typeless(format: DXGI_FORMAT) -> bool {
    matches!(format.0, 9 | 23 | 27 | 90)
}

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    /// Presents published, which the sender makes in order
    /// ([`present_off_line`]).
    published: u64,
    hwnd: HWND,
    meter: Meter,
    /// AMD frame generation, when on: `swap_chain` is then its proxy.
    framegen: Option<crate::framegen::Presentation>,
    panel: panel::Panel,
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            caption: None,
        }
    }

    /// Whether the next frame counted makes the frame-rate line.
    fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        mesh_dip_check();
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        let unrun = crate::list::unrun_line(frames);
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let refused = BUDGET_NOTES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        let biggest = BUDGET_NOTES[1].swap(0, Ordering::Relaxed);
        tracing::info!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame; {refused:.2} indirect records a frame ran empty for want of their list's budget (2^27), the largest cost of one {biggest} (0: under 2^22)"
        );
        crate::shadow::exact_line(frames);
        crate::descriptor::sync_line(frames);
        late_line(frames);
        // (Not in it: without submissions sent ahead copies are put back too.)
        #[cfg(feature = "diagnostics")]
        crate::clobber::log(frames);
        crate::queue::behind_line(frames);
        crate::titletime::line(frames);
        card_clock_line(frames, ms);
        #[cfg(feature = "diagnostics")]
        spans::line(frames);
        crate::shadow::back_line(frames);
        crate::wc::line(frames);
        #[cfg(feature = "diagnostics")]
        split_line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let [sync_ticks, check_ticks, syncs, checks] = [0, 1, 2, 3].map(|i| CARD_TICKS[i].swap(0, Ordering::Relaxed));
            let rate = CARD_TICK_RATE.load(Ordering::Relaxed).max(1) as f64;
            let timed = if syncs + checks > 0 {
                format!(
                    "; on the card (VICTORY_CARD_PASS_TIME=0 leaves this out) {:.2} ms in {:.1} sends with their hash passes, \
                     {:.2} ms in {:.1} compares (from behind the barrier to the last pass)",
                    sync_ticks as f64 / rate * 1e3 / frames,
                    syncs as f64 / frames,
                    check_ticks as f64 / rate * 1e3 / frames,
                    checks as f64 / frames
                )
            } else {
                String::new()
            };
            let [sends, hashes, split] = [0, 1, 2].map(|i| SPLIT_TICKS[i].swap(0, Ordering::Relaxed));
            let timed = if split > 0 {
                format!(
                    "{timed}; of those sends (VICTORY_CARD_PASS_SPLIT, {:.1} timed) {:.2} ms in their copies and scatters, \
                     {:.2} ms in the barrier and hash passes behind them",
                    split as f64 / frames,
                    sends as f64 / rate * 1e3 / frames,
                    hashes as f64 / rate * 1e3 / frames
                )
            } else {
                timed
            };
            if passes + compares > 0.0 {
                tracing::info!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes{timed}",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
        }
        compared_line(frames);
        heat::line(frames);
        heat::lean_line(frames);
        {
            let [own, asking, still, all] =
                [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
            if all >= 1.0 {
                tracing::info!(
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            let [through, left, filled, short] =
                [0, 1, 2, 3].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if through + left + filled > 0.0 {
                tracing::info!(
                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there), \
                     {filled:.1} first fillings from the pages there (VICTORY_TEXTURE_FILL=0: left empty), {short:.1} of them \
                     with less than was mapped (looked at again)"
                );
            }
        }
        {
            let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            churn_line();
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            crate::tiles::status();
            {
                let [queued, due, away, partly, oldest] =
                    [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest written {oldest} frames ago), \
                     {away} waiting for their memory, {partly} uploaded in part; since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                     {} made slots found unmapped and made null, {} lock takings skipped as the slot was not in the queue \
                     (VICTORY_QUEUE_BITS)",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed),
                    crate::descriptor::host::QUEUE_SKIPS.load(Ordering::Relaxed)
                );
            }
            if crate::resource::held_only() {
                let [copies, bytes, grown, whole, capped, saved] =
                    [0, 1, 2, 3, 4, 5].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                let [flipped, missed] = [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                     levels viewed alone ({} MB on the card, {} MB of title memory whole), {capped} of them without larger levels a \
                     view shows (VICTORY_TEXTURE_MAX; about {} MB left out), {grown} replaced by one with more levels, \
                     {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                     out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free; \
                     {} looks for textures to let go, {:.2} ms each, the longest {:.1}",
                    bytes >> 20,
                    whole >> 20,
                    saved >> 20,
                    crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                    crate::pool::texture_room() >> 20,
                    crate::resource::SWEPT_US[0].load(Ordering::Relaxed),
                    crate::resource::SWEPT_US[1].load(Ordering::Relaxed) as f64
                        / 1e3
                        / crate::resource::SWEPT_US[0].load(Ordering::Relaxed).max(1) as f64,
                    crate::resource::SWEPT_US[2].load(Ordering::Relaxed) as f64 / 1e3
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] = [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] =
                    [0, 1, 2, 3].map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                tracing::info!(
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                    bytes >> 20,
                    if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                    if mode & 4 != 0 { "told as well" } else { "counted only" },
                    if mode & 2 != 0 { "made due again" } else { "left as they were" }
                );
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made) and \
                 {indirect:.0} indirect{unrun}; heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{} ({} copies made of views off their buffer's elements); depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::shadow::OWN_MADE.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            #[cfg(feature = "diagnostics")]
            {
                let put = [0, 1, 2, 3].map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::info!(
                    "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                    put[0],
                    put[1],
                    put[2] / 1e6,
                    put[3]
                );
                traffic::line(self.copy_stats_frames as f64);
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        if self.caption.is_none() {
            // This fork's name in place of the title's own caption (its code name).
            self.caption = Some(CAPTION.encode_utf16().collect());
        }
        let Some(caption) = &self.caption else { return };
        let text = format!(" | VIctory {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                static ICON: std::sync::Once = std::sync::Once::new();
                                ICON.call_once(|| set_title_icon(HWND(hwnd as *mut _)));
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

/// The name the window's caption starts with.
const CAPTION: &str = "Brazil";

static TITLE_DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// The folder of the title's files, for its own logo as the window's icon.
pub fn set_title_dir(dir: &std::path::Path) {
    let _ = TITLE_DIR.set(dir.to_path_buf());
}

/// The logo a title's `MicrosoftGame.config` names (`attribute="file"`), in `dir`.
fn title_logo(dir: &std::path::Path, attribute: &str) -> Option<std::path::PathBuf> {
    let config = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case("MicrosoftGame.config"))?;
    let text = std::fs::read_to_string(config.path()).ok()?;
    let at = text.find(&format!("{attribute}=\""))? + attribute.len() + 2;
    let name = &text[at..at + text[at..].find('"')?];
    Some(dir.join(name))
}

/// Gives the window the title's own logo as its icon (title bar and taskbar),
/// read from the user's files: nothing of the title's is in this tree.
fn set_title_icon(hwnd: HWND) {
    // VICTORY_ICON names a PNG shown instead of the title's own logos.
    let own = std::env::var_os("VICTORY_ICON").and_then(|p| std::fs::read(p).ok());
    for (attribute, which) in [("Square150x150Logo", ICON_BIG), ("Square44x44Logo", ICON_SMALL)] {
        let logo = || title_logo(TITLE_DIR.get()?, attribute).and_then(|p| std::fs::read(p).ok());
        let Some(png) = own.clone().or_else(logo) else {
            continue;
        };
        // SAFETY: PNG bytes of that length; a PNG is a valid icon image since Vista.
        let icon = unsafe { CreateIconFromResourceEx(&png, true, 0x0003_0000, 0, 0, LR_DEFAULTCOLOR) };
        if let Ok(icon) = icon {
            // SAFETY: a window handle and an icon that lives for the run.
            unsafe { SendMessageW(hwnd, WM_SETICON, Some(WPARAM(which as usize)), Some(LPARAM(icon.0 as isize))) };
        }
    }
}

#[cfg(test)]
#[test]
fn title_logo_is_read_from_the_config() {
    let dir = std::env::temp_dir().join(format!("victory-logo-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("MicrosoftGame.Config"), r#"<Game><ShellVisuals Square150x150Logo="big.png" Square44x44Logo="small.png"/></Game>"#).unwrap();
    assert_eq!(title_logo(&dir, "Square150x150Logo"), Some(dir.join("big.png")));
    assert_eq!(title_logo(&dir, "Square44x44Logo"), Some(dir.join("small.png")));
    assert_eq!(title_logo(&dir, "StoreLogo"), None);
    let _ = std::fs::remove_dir_all(&dir);
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on). `None` if nothing was
    /// shown; else, in diagnostics builds, whether the frame was black.
    pub(crate) fn present(&self, texture: &ID3D12Resource, state: u32, frame: u64) -> Option<bool> {
        slow_frame(frame);
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = swap_format(desc.Format) else {
            tracing::warn!(format = desc.Format.0, "cannot present this format");
            return None;
        };
        let (width, height) = (desc.Width as u32, desc.Height);
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let p = self.ready_presenter(&mut presenter, width, height, format, frame)?;
        let state = D3D12_RESOURCE_STATES(state as i32);
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            let list = &copy.list;
            list.ResourceBarrier(&[
                transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
            ]);
            list.CopyResource(&back, texture);
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame)
                .then(|| crate::capture::read_back(&self.device, list, texture))
                .flatten();
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() { None } else { crate::capture::probe(&self.device, list, texture) };
            #[cfg(feature = "diagnostics")]
            let watched = crate::popwatch::take(&self.device, list, texture);
            p.panel.draw(self, copy, &back, (width, height), format);
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            list.ResourceBarrier(&[
                transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state),
                transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ),
            ]);
            // Frame generation reads the upscale's depth, motion and the
            // HUD-less base scene recorded in this list, before Present
            // inserts the generated frames.
            let generated = match &mut p.framegen {
                Some(fg) => {
                    let hudless =
                        fg.capture_hudless(&self.device, copy, texture, state, [width, height]);
                    fg.prepare(&p.swap_chain, &self.device, copy, [width, height], frame, hudless.as_ref())
                }
                None => false,
            };
            copy.close();
            // Published, the sender also presents behind it (for Direct swap chain).
            let handed = slot.is_some() && present_off_line() && matches!(&p.output, PresentOutput::Direct(_));
            let flown = match slot {
                Some(i) => {
                    let flown = if handed {
                        let sc = match &p.output {
                            PresentOutput::Direct(sc) => sc,
                            _ => unreachable!(),
                        };
                        self.own_flight(copy, true, Some(sc))
                    } else {
                        self.execute_own(copy)
                    };
                    p.published += u64::from(handed);
                    p.ahead[i].1 = flown;
                    flown
                }
                None => {
                    self.execute(&[copy]);
                    0
                }
            };
            #[cfg(feature = "diagnostics")]
            if let Some(taken) = watched {
                crate::popwatch::sent(taken, flown, frame);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = flown;
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            #[cfg(feature = "diagnostics")]
            crate::replay::record::present(texture, state);
            let mut showing = crate::timeline::span("the host's Present");
            let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
            if generated && let Some(fg) = &mut p.framegen {
                fg.presented(&p.swap_chain, frame);
            }
            showing.next("the frame meter");
            p.panel.frame(p.meter.line_due());
            p.meter.frame(p.hwnd);
            showing.end();
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// The swap chain, made on first use and its buffers made again for
    /// another size or format. `None` if the host refused.
    fn ready_presenter<'a>(
        &self,
        presenter: &'a mut Option<Presenter>,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        frame: u64,
    ) -> Option<&'a mut Presenter> {
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // The proxy's queued frames hold its buffers too.
            if let Some(fg) = &mut p.framegen {
                fg.disable(&p.swap_chain);
            }
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(BUFFERS, width, height, format, DXGI_SWAP_CHAIN_FLAG(0))
            };
            match resized {
                Ok(()) => {
                    (p.width, p.height, p.format) = (width, height, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        Some(p)
    }

    /// Shows `planes`, bottom first, each in its host state and staying in
    /// it, as frame `frame`: one is shown as [`Host::present`] shows it;
    /// several are drawn into a back buffer as large as the largest of them
    /// ([`COMPOSE`]), as the console's display does. Told it runs on a
    /// Series S the title presents so: the world in a 1920x1080 plane and
    /// the interface (loading artwork, films, the HUD) in a 3840x2160 one,
    /// and the first plane alone was an empty picture. `None` if nothing
    /// was shown; else, in diagnostics builds, whether the frame was black.
    ///
    /// shortcut: a composed frame is not sent ahead, is not read for the
    /// look at black frames, and has no panel drawn over it.
    pub(crate) fn present_planes(&self, planes: &[Shown], frame: u64) -> Option<bool> {
        let &(first, first_state, _) = planes.first()?;
        if planes.len() == 1 {
            return self.present(first, first_state, frame);
        }
        // SAFETY: live resources.
        let descs: Vec<D3D12_RESOURCE_DESC> = planes.iter().map(|(t, ..)| unsafe { t.GetDesc() }).collect();
        let largest = descs.iter().max_by_key(|d| d.Width * u64::from(d.Height))?;
        // At the display mode the title was told (VICTORY_DISPLAY_MODE), not
        // the 3840x2160 interface plane's size: a 4K chain (and 4K frame
        // generation) filled an 8 GB card for a 1080p picture.
        let (dw, dh) = crate::dxgi::display_size();
        let (width, height) = ((largest.Width as u32).min(dw), largest.Height.min(dh));
        let format = swap_format(descs[0].Format);
        let Some(format) = format.filter(|f| composes(*f)) else {
            return self.present(first, first_state, frame);
        };
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let p = self.ready_presenter(&mut presenter, width, height, format, frame)?;
        let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        // Each plane to the pixel shader and back (none when it is there already).
        let moves = |to_read: bool| -> Vec<D3D12_RESOURCE_BARRIER> {
            planes
                .iter()
                .filter(|(_, state, _)| D3D12_RESOURCE_STATES(*state as i32) != read)
                .map(|(texture, state, _)| {
                    let state = D3D12_RESOURCE_STATES(*state as i32);
                    if to_read { transition(texture, state, read) } else { transition(texture, read, state) }
                })
                .collect()
        };
        // SAFETY: our swap chain and list, and live plane textures in the states named.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead like a single plane ([`late_free_present`]): the
            // synchronous way settled every flight at each present, some
            // 20 ms of a 95 ms Series S frame with the submitting thread
            // standing. A saved frame is read back at once, the old way.
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            let list = &copy.list;
            let mut before = moves(true);
            before.push(transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
            list.ResourceBarrier(&before);
            record_compose(list, &back, (width, height, format), planes);
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame).then(|| {
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let read_back = crate::capture::read_back(&self.device, list, &back);
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
                read_back
            });
            let mut after = moves(false);
            // The panel over the composed planes (the title shows two).
            if p.panel.wants() {
                list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST)]);
                p.panel.draw(self, copy, &back, (width, height), format);
                after.push(transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT));
            } else {
                after.push(transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT));
            }
            list.ResourceBarrier(&after);
            // Frame generation as in `present`; the first plane is the scene
            // without the interface, its HUD-less input.
            let generated = match &mut p.framegen {
                Some(fg) => {
                    let state = D3D12_RESOURCE_STATES(first_state as i32);
                    let hudless = fg.capture_hudless(&self.device, copy, first, state, [width, height]);
                    fg.prepare(&p.swap_chain, &self.device, copy, [width, height], frame, hudless.as_ref())
                }
                None => false,
            };
            copy.close();
            match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                }
                None => self.execute(&[copy]),
            }
            #[cfg(feature = "diagnostics")]
            if let Some(Some((buffer, footprint))) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
            if generated && let Some(fg) = &mut p.framegen {
                fg.presented(&p.swap_chain, frame);
            }
            p.panel.frame(p.meter.line_due());
            p.meter.frame(p.hwnd);
        }
        Some(false)
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
        self.flush_all();
            let fg_try = crate::framegen::enabled()
                .then(|| {
                    crate::framegen::Presentation::create(&factory, &self.device, &self.queue, hwnd, &desc)
                })
                .flatten();
            let (swap_chain, framegen) = match fg_try {
                Some((chain, fg)) => (chain, Some(fg)),
                None => (
                    factory
                        .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                        .cast::<IDXGISwapChain3>()?,
                    None,
                ),
            };
        #[cfg(feature = "diagnostics")]
        {
            SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
                swap_chain,
    }

    fn flush_all(&mut self) {
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
                framegen,
        let light = crate::watch::light();
        // Renderer port #6: looked at on the threads beside, below.
        let beside = light && crate::watch::port_guard_plan() && wide_refresh() && self.refreshes.len() >= 4;
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let [own, shared] = self.sample_video_memory();
        let (own, shared) = (own?, shared?);
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Sample the local and non-local segments independently for the panel.
    fn sample_video_memory(&self) -> [Option<DXGI_QUERY_VIDEO_MEMORY_INFO>; 2] {
        let groups = self.query_video_memory_groups();
        let [Some(own), Some(shared)] = groups else { return groups };
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        groups
    }

    fn query_video_memory_groups(&self) -> [Option<DXGI_QUERY_VIDEO_MEMORY_INFO>; 2] {
        [DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL].map(|segment| {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: DXGI writes the result to the live structure.
            unsafe { self.adapter.as_ref()?.QueryVideoMemoryInfo(0, segment, &mut info) }.ok()?;
            Some(info)
        })
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let [own, shared] = self.query_video_memory_groups();
        let (own, shared) = (own?, shared?);
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer to fetch `total` bytes into: the usual size (16 MiB steps)
    /// while the PC has room, smaller ones when host memory pressure
    /// is on or the system turns it down, and one more try of the
    /// least after a moment (the card retires what it holds meanwhile).
    /// `None` only when not even the least fits: the caller skips the fetch
    /// (`crate::fetchmem::skipped`). The buffer, its mapping and its size.
    fn fetch_buffer(&self, total: u64) -> Option<(ID3D12Resource, usize, u64)> {
        crate::fetchmem::buffer(
            total,
            crate::residency::pressured(),
            |size| self.shared_buffer(size),
            || std::thread::sleep(std::time::Duration::from_millis(5)),
        )
        .map(|((buffer, data), size)| (buffer, data as usize, size))
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.shared_buffer_inner(size, true)
    }

    /// As [`Host::shared_buffer`], created resident directly without a
    /// separate `MakeResident()` / `mapped()` round-trip, for short-lived list
    /// staging copies (`VICTORY_UPLOAD_RESIDENT=1`).
    pub(crate) fn shared_buffer_local(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.shared_buffer_inner(size, false)
    }

    fn shared_buffer_inner(&self, size: u64, explicit_resident: bool) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        let flags = if explicit_resident { not_resident() } else { D3D12_HEAP_FLAG_NONE };
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    flags,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    if explicit_resident {
                        resident(&self.device, b)?;
                        mapped(&self.device)?;
                    }
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "a shared buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, and a system and driver
    /// that offer it); logged once.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS16,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.GPUUploadHeapSupported.as_bool();
            tracing::info!(supported, "card memory the CPU maps");
            supported
        })
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    pub(crate) fn mapped_card_buffer(&self, size: u64, written: bool) -> Option<(ID3D12Resource, *mut u8)> {
        if !self.mapped_card_memory() {
            return None;
        }
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    resident(&self.device, b)?;
                    mapped(&self.device)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                not_resident(),
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        #[cfg(feature = "diagnostics")]
        if let Some(b) = &buffer {
            crate::book::made(b, || "an unordered access buffer".into());
        }
        let made = made.and_then(|()| buffer.as_ref().map_or(Ok(()), |b| resident(&self.device, b))).and_then(|()| mapped(&self.device));
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
/// For a list that stopped at command `done`: what the indirect executions
/// there ran, from the one before it to the next barrier (four at most), and
/// what the heap slots their user data names hold now.
#[cfg(feature = "diagnostics")]
fn indirects_around(history: &[D3D12_AUTO_BREADCRUMB_OP], done: usize, all: &indirects::Shared) -> String {
    let indirect = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT;
    let all = all.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let mut shown = 0;
    let mesh = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH;
    for (at, op) in history.iter().enumerate().skip(done.saturating_sub(1)) {
        if shown == 4 || (at > done && *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER) {
            break;
        }
        if !indirect(op) && !mesh(op) {
            continue;
        }
        shown += 1;
        let direct = mesh(op);
        let nth = if direct { indirects::before(history, at, mesh) } else { indirects::before(history, at, indirect) };
        let Some((what, words)) = all.nth(nth, direct) else {
            continue;
        };
        text.push_str(&format!("; command {at} ran {what}"));
        for (word, slot, what) in crate::descriptor::host::describe_slots(words) {
            text.push_str(&format!(", word {word} slot {slot}: {what}"));
        }
    }
    text
}

fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("VIctory"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(!text.contains("thing 4 done"), "the oldest entries are dropped");
    }
}

#[cfg(test)]
mod spare {
    use super::Spare;

    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit.
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.give(1, 4, 10), None);
        assert_eq!(spare.give(2, 1, 10), None);
        assert_eq!(spare.give(3, 4, 10), None);
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(spare.give(4, 4, 10), Some(4));
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }

    /// Making room takes out the oldest first, for bytes and for count.
    #[test]
    fn making_room_takes_out_the_oldest() {
        let mut spare: Spare<u32> = Spare::new();
        for (thing, size) in [(1, 4), (2, 3), (3, 2)] {
            assert_eq!(spare.give(thing, size, 10), None);
        }
        assert_eq!(spare.make_room(1, 10, 8), Vec::<u32>::new(), "it fits");
        assert_eq!(spare.make_room(4, 10, 8), vec![1]);
        assert_eq!(spare.bytes, 5);
        assert_eq!(spare.make_room(1, 10, 1), vec![2, 3], "count");
        assert_eq!(spare.bytes, 0);
        assert_eq!(spare.make_room(11, 10, 8), Vec::<u32>::new(), "empty");
    }

    /// A list's small first chunk takes a kept 4 MiB one when none of its
    /// own size is kept (`VICTORY_SCRATCH_ANY_SIZE`), and says so by its
    /// size; a kept small one comes first, other sizes take only their own.
    #[test]
    fn a_small_first_chunk_takes_a_kept_4_mib_one() {
        use super::{SCRATCH_CHUNK, SCRATCH_FIRST, take_kept};
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.give(1, SCRATCH_CHUNK, u64::MAX), None);
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, false), None, "switched off: its own size only");
        assert_eq!(take_kept(&mut spare, 8 << 20, true), None, "only the small first chunk");
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true), Some((1, SCRATCH_CHUNK)));
        assert_eq!(spare.bytes, 0);
        // A kept small one is taken before a 4 MiB one.
        assert_eq!(spare.give(2, SCRATCH_CHUNK, u64::MAX), None);
        assert_eq!(spare.give(3, SCRATCH_FIRST, u64::MAX), None);
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true), Some((3, SCRATCH_FIRST)));
        assert_eq!(take_kept(&mut spare, SCRATCH_CHUNK, true), Some((2, SCRATCH_CHUNK)));
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true), None);
    }

    /// A buffer a list held comes back to the next list asking for its kind
    /// and size only once nothing else references it.
    #[test]
    fn held_buffers_come_back_only_unreferenced() {
        use super::{HELD_SHARED, give_held, held_buffer};
        use windows::core::Interface;
        let Some(host) = super::host() else {
            return; // no host GPU here
        };
        let size = 3 << 20;
        let (a, held) = held_buffer(host, HELD_SHARED, size).unwrap();
        assert_eq!(held, 4 << 20);
        let (raw, kept) = (a.buffer.as_raw() as usize, a.buffer.clone());
        give_held(vec![(a, held, HELD_SHARED)]);
        let (b, _) = held_buffer(host, HELD_SHARED, size).unwrap();
        assert_ne!(b.buffer.as_raw() as usize, raw, "a buffer still referenced is not kept");
        drop(kept);
        let raw = b.buffer.as_raw() as usize;
        give_held(vec![(b, held, HELD_SHARED)]);
        let (c, _) = held_buffer(host, HELD_SHARED, size).unwrap();
        assert_eq!(c.buffer.as_raw() as usize, raw);
    }

    /// A read-back buffer a list held comes back to the next read back of
    /// its size only once nothing else references it, and zeroed.
    #[test]
    fn read_back_buffers_come_back_zeroed_only_unreferenced() {
        use super::give_read_backs;
        use windows::core::Interface;
        let Some(host) = super::host() else {
            return; // no host GPU here
        };
        let size = 70000;
        let a = host.read_back_buffer(size).unwrap();
        let mut data = std::ptr::null_mut();
        // SAFETY: our read-back buffer of `size` bytes.
        unsafe {
            a.Map(0, None, Some(&mut data)).unwrap();
            std::ptr::write_bytes(data.cast::<u8>(), 0xab, size as usize);
            a.Unmap(0, None);
        }
        let (raw, kept) = (a.as_raw() as usize, a.clone());
        give_read_backs(std::iter::once(a));
        let b = host.read_back_buffer(size).unwrap();
        assert_ne!(b.as_raw() as usize, raw, "a buffer still referenced is not kept");
        give_read_backs(std::iter::once(kept));
        // Kept, so alive: a new buffer cannot come at its address.
        assert!(super::READ_BACKS.lock().unwrap().kept.iter().any(|(b, _)| b.0.as_raw() as usize == raw));
        let c = host.read_back_buffer(size).unwrap();
        assert_eq!(c.as_raw() as usize, raw);
        // SAFETY: as above.
        let zeroed = unsafe {
            c.Map(0, None, Some(&mut data)).unwrap();
            let zeroed = std::slice::from_raw_parts(data.cast::<u8>(), size as usize).iter().all(|&b| b == 0);
            c.Unmap(0, None);
            zeroed
        };
        assert!(zeroed, "a kept buffer comes back zeroed");
    }
}

#[cfg(test)]
mod refresh_tests {
    use super::Batch;
    use crate::shadow::Shadow;
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE,
        VirtualAlloc,
    };

    const PAGE: usize = 64 << 10;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Title memory for the tests (never given back: copies of it stay in
    /// the guards): write-watched, or a view of a section.
    fn title(len: usize, view: bool) -> usize {
        // SAFETY: plain allocations.
        let at = unsafe {
            if view {
                let section =
                    CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
                // As the runtime tells of it.
                crate::title_memory_section(section as usize, len as u64, true);
                crate::title_memory_remapped(at, len);
                crate::title_memory_view(at, len, section as usize, 0);
                at
            } else {
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize
            }
        };
        assert_ne!(at, 0);
        at
    }

    /// Title memory of `blocks` pages in a placeholder, one view to a page,
    /// and every fourth page not there: as a title that streams has it.
    fn with_holes(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS,
            VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a placeholder and a section of our own.
        unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(at, 0);
            let len = blocks * PAGE;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
            for block in (0..blocks).filter(|b| b % 4 != 3) {
                let to = at + block * PAGE;
                VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    to as *const _,
                    (block * PAGE) as u64,
                    PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, to);
                crate::title_memory_remapped(to, PAGE);
            }
            at
        }
    }

    fn memory(len: usize) -> *mut u8 {
        // SAFETY: a plain allocation.
        unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    // Held by what asks as a submission does: one at a time, as submissions
    // are.
    use crate::watch::SUBMITTING as ONE;

    /// Prepares as a submission does: one asking for all the ranges, the
    /// refreshes in several flushes, the asking's end.
    fn submission(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let asked: Vec<(usize, usize)> = ranges.iter().filter(|r| !r.0.unwatched()).map(|r| (r.1, r.1 + r.2)).collect();
        crate::watch::ask_once(&asked);
        let mut batch = Batch {
            // (As `Batch::refresh_front` sets it.)
            fresh: crate::watch::stamps_on().then(crate::watch::standing),
            ..Batch::default()
        };
        for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
            for (shadow, at, len) in part {
                batch.add(shadow, *at, *len);
            }
            batch.flush();
        }
        crate::watch::ask_once_end();
    }

    /// Whatever is written where, by the title or by us, and whichever
    /// copies (of both kinds of memory, over one another, none on a page
    /// line) are refreshed in which ranges: a refreshed range holds what
    /// title memory holds.
    #[test]
    fn refreshed_ranges_hold_title_memory() {
        refreshed_ranges(0x1234_5678_9ABC_DEF1);
    }

    /// The same, with the refreshes that copies' stamps say are fresh left
    /// out (`VICTORY_REFRESH_STAMPS`).
    #[test]
    fn refreshed_ranges_hold_title_memory_with_stamps() {
        crate::watch::STAMPS_FORCED.store(true, std::sync::atomic::Ordering::Relaxed);
        refreshed_ranges(0x0F1E_2D3C_4B5A_6978);
    }

    fn refreshed_ranges(seed: u64) {
        // SAFETY (all blocks): title memory and copies of the test's own,
        // written by this thread and, in `Batch::flush`, by the threads that
        // refresh, which are done when it returns.
        let mut random = Random(seed);
        const LEN: usize = 24 * PAGE;
        let regions = [title(LEN, false), title(LEN, true)];
        let mut copies = Vec::new();
        for &region in &regions {
            for (from, to) in [(0, LEN), (100, LEN - 5000), (3 * PAGE + 777, 9 * PAGE + 10), (8 * PAGE, 8 * PAGE + 300), (PAGE, 20 * PAGE)] {
                let data = memory(to - from);
                copies.push((Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data));
            }
        }
        let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
        for round in 0..600 {
            for _ in 0..random.below(4) {
                let at = regions[random.below(2)] + random.below(LEN - 64);
                let n = 1 + random.below(60);
                if random.below(3) == 0 {
                    // What shaders wrote.
                    let was: Vec<u8> = (0..n).map(|i| byte(at + i)).collect();
                    let now: Vec<u8> = was.iter().map(|b| if random.below(2) == 0 { *b } else { random.below(256) as u8 }).collect();
                    Shadow::put(at, &was, &now);
                    assert!(now.iter().enumerate().all(|(i, &b)| byte(at + i) == b), "not put");
                    continue;
                }
                for i in 0..n {
                    unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
                }
            }
            let mut ranges = Vec::new();
            for (shadow, _) in &copies {
                if random.below(3) == 0 {
                    continue;
                }
                let (start, len) = shadow.span();
                let (start, len) = (start as usize, len as usize);
                // Often the range of the time before, as a list's is.
                let from = if random.below(2) == 0 { 0 } else { random.below(len) };
                let n = if random.below(2) == 0 { len - from } else { 1 + random.below(len - from) };
                ranges.push((shadow.clone(), start + from, n));
            }
            if ranges.is_empty() {
                continue;
            }
            let flushes = 1 + random.below(3);
            submission(&ranges, flushes);
            for (shadow, at, n) in &ranges {
                let data = copies.iter().find(|c| Arc::ptr_eq(&c.0, shadow)).unwrap().1;
                let start = shadow.span().0 as usize;
                let same = unsafe {
                    std::slice::from_raw_parts(*at as *const u8, *n) == std::slice::from_raw_parts(data.add(at - start), *n)
                };
                assert!(same, "round {round}: {at:#x}+{n:#x} of a copy at {start:#x}; first byte {}", byte(*at));
            }
        }
    }

    /// A copy in the card's memory, with the card's side and the sends to it
    /// played by the test.
    struct Carded {
        shadow: Arc<Shadow>,
        data: usize,
        start: usize,
        len: usize,
        /// The last send, the last send every fetch to come is behind, and
        /// the card's bytes: the queue's order is the order it is locked in.
        card: std::sync::Mutex<(u64, u64, Vec<u8>)>,
        /// Whether a flight that writes it has not landed.
        flying: std::sync::atomic::AtomicBool,
        /// The dword of each eight its shaders write.
        class: usize,
    }

    impl Carded {
        fn new(start: usize, len: usize, class: usize) -> Carded {
            let data = memory(len);
            Carded {
                shadow: Shadow::unbacked(start as u64, data, len as u64, true),
                data: data as usize,
                start,
                len,
                card: std::sync::Mutex::new((0, 0, vec![0; len])),
                flying: std::sync::atomic::AtomicBool::new(false),
                class,
            }
        }

        /// What changed on the CPU's side goes up.
        fn send(&self) {
            let mut card = self.card.lock().unwrap();
            card.0 += 1;
            let (number, merged) = (card.0, card.1);
            for (a, b) in self.shadow.send_up(number, merged) {
                // SAFETY: the copy's bytes; nothing writes those that are to
                // go up.
                unsafe { std::ptr::copy_nonoverlapping((self.data + a) as *const u8, card.2[a..b].as_mut_ptr(), b - a) };
            }
        }
    }

    /// Everything at once: the title writes its memory on two threads, the
    /// submitting thread puts its bytes in under shader writes
    /// (`Shadow::merge_under_writes`), refreshes copies that overlap (two in
    /// the card's memory, one not), sends up what changed and declares what
    /// the next flight's shaders write, and what flights wrote is landed
    /// meanwhile (`crate::land`, beside the guards). When all of it stands
    /// still and the copies are refreshed once more, each of them, and the
    /// card's side of those that have one, hold what title memory holds, and
    /// title memory what was written last.
    ///
    /// Into the first copy shaders write besides through a view nobody
    /// declared, words the title does not write: nothing that goes up ever
    /// puts an older value over those.
    ///
    /// (It fails in the first rounds if `landed_beside` notes nothing, or
    /// only takes the block out of the guards' clean ones and leaves its bit,
    /// or if a fault leaves the bit; in some thousand rounds,
    /// `VICTORY_TEST_ROUNDS`, if what is landed is noted before it is in.)
    #[test]
    fn landings_title_writes_and_light_refreshes_at_once() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        assert!(crate::safecopy::on());
        const LEN: usize = 24 * PAGE;
        let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
        let region = title(LEN, true);
        let dword = |at: usize| unsafe { &*((region + at) as *const AtomicU32) };
        let carded = [Carded::new(region, LEN, 3), Carded::new(region + 4 * PAGE + 1000, LEN - 6 * PAGE - 4, 5)];
        let plain = {
            let (start, len) = (region + 700, LEN - 9000);
            let data = memory(len);
            (Shadow::unbacked(start as u64, data, len as u64, false), start, len, data as usize)
        };
        // What was last written so, by offset.
        let mut undeclared = std::collections::HashMap::new();
        let exact = std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0");
        let stop = AtomicBool::new(false);
        // Also when an assertion fails on one of the threads.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        // Held shared by who writes title memory, alone while it is looked at.
        let still = std::sync::RwLock::new(());
        let (fly, flights) = std::sync::mpsc::channel::<(usize, Vec<(usize, usize)>, u32)>();
        std::thread::scope(|s| {
            for t in 0..2usize {
                let (stop, still) = (&stop, &still);
                s.spawn(move || {
                    let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                    let mut value = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        {
                            let _moving = still.read().unwrap();
                            for _ in 0..3 {
                                value += 1;
                                // Of each eight dwords, one a thread.
                                let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                                dword(at).store(value, Ordering::Relaxed);
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_micros(20));
                    }
                });
            }
            // Lands flights.
            {
                let (carded, stop) = (&carded, &stop);
                s.spawn(move || {
                    let _stop = Stop(stop);
                    while let Ok((which, ranges, value)) = flights.recv() {
                        let c = &carded[which];
                        // Fetched: the card's bytes, behind every send so far.
                        let (after, now) = {
                            let card = c.card.lock().unwrap();
                            (card.0, card.2.clone())
                        };
                        // By piece: 64 KiB of title memory.
                        let mut pieces = Vec::new();
                        for &(from, to) in &ranges {
                            let mut at = from;
                            while at < to {
                                let next = ((c.start + at) / PAGE * PAGE + PAGE - c.start).min(to);
                                pieces.push((at, next, now.as_ptr() as usize + at));
                                at = next;
                            }
                        }
                        let parts: Vec<_> = pieces.chunks(3).collect();
                        crate::land::each(parts.len(), &|i| {
                            let mut notes = crate::land::Notes::default();
                            // SAFETY: the bytes of `now`; each piece once.
                            unsafe { c.shadow.land_card(parts[i], after, &mut notes) };
                            notes.flush();
                        });
                        for &(from, to) in &ranges {
                            for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                                // (The next fetch may have brought more.)
                                assert!(dword(c.start - region + at).load(Ordering::Relaxed) >= value, "not landed");
                            }
                        }
                        let done: Vec<_> = ranges.iter().map(|&(a, b)| (c.start + a, c.start + b)).collect();
                        c.shadow.copy_back_done(&done);
                        c.card.lock().unwrap().1 = after;
                        c.flying.store(false, Ordering::Release);
                    }
                });
            }
            let _stop = Stop(&stop);
            let mut random = Random(0xABCD_EF01_2345_6789);
            let check = |round: usize, random: &mut Random, quiet: bool| {
                for c in &carded {
                    if c.shadow.writes_pending() {
                        let mut runs = usize::MAX;
                        assert!(!c.shadow.merge_under_writes(c.start, c.len, &mut runs), "round {round}");
                    }
                }
                let mut ranges = Vec::new();
                for (shadow, start, len) in
                    carded.iter().map(|c| (&c.shadow, c.start, c.len)).chain([(&plain.0, plain.1, plain.2)])
                {
                    // All of it, or a part; often the same part.
                    let (from, n) = match random.below(3) {
                        _ if quiet => (0, len),
                        0 => (0, len),
                        1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                        _ => {
                            let from = random.below(len / 4) * 4;
                            (from, (4 + random.below((len - from) / 4) * 4).min(len - from))
                        }
                    };
                    ranges.push((shadow.clone(), start + from, n));
                }
                submission(&ranges, 1 + random.below(3));
                carded.iter().for_each(Carded::send);
            };
            let mut value = 1u32;
            for round in 0..rounds {
                check(round, &mut random, false);
                if exact {
                    let c = &carded[0];
                    let mut card = c.card.lock().unwrap();
                    for _ in 0..40 {
                        value += 1;
                        let at = random.below(LEN / 32) * 32 + 4 * 6;
                        card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                        undeclared.insert(at, value);
                    }
                }
                // The flight of this submission: its shaders' writes.
                for (which, c) in carded.iter().enumerate() {
                    if c.flying.swap(true, Ordering::Acquire) {
                        continue;
                    }
                    value += 1;
                    let mut ranges: Vec<(usize, usize)> = Vec::new();
                    let first = random.below(6) * PAGE / 2;
                    for k in 0..2 {
                        let from = first + k * 9 * PAGE + 4 * random.below(9000);
                        let to = (from + 4 * (1 + random.below(7 * PAGE / 4))).min(c.len);
                        if from < to {
                            ranges.push((from, to));
                        }
                    }
                    for &(from, to) in &ranges {
                        c.shadow.writing(c.start + from, to - from);
                    }
                    {
                        let mut card = c.card.lock().unwrap();
                        for &(from, to) in &ranges {
                            for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                                card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                            }
                        }
                    }
                    fly.send((which, ranges, value)).unwrap();
                }
                if round % 20 != 19 {
                    continue;
                }
                // Still: no flight in the air, no title write.
                let _still = still.write().unwrap();
                while carded.iter().any(|c| c.flying.load(Ordering::Acquire)) {
                    assert!(!stop.load(Ordering::Relaxed), "the landing thread failed");
                    std::thread::yield_now();
                }
                check(round, &mut random, true);
                // SAFETY: the test's own memory, written by nobody now.
                let bytes = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(at as *const u8, len) };
                let first = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
                for c in &carded {
                    let (held, there) = (bytes(c.data, c.len), bytes(c.start, c.len));
                    assert_eq!(first(held, there), None, "round {round}: a card copy's CPU side (class {})", c.class);
                    let card = c.card.lock().unwrap();
                    let mut side = card.2.clone();
                    if c.class == carded[0].class {
                        // (They may have been landed meanwhile, by a flight
                        // that declared their range, and may not.)
                        for (&at, &value) in &undeclared {
                            let on_card = u32::from_le_bytes(side[at..at + 4].try_into().unwrap());
                            assert_eq!(on_card, value, "round {round}: an older value at {at:#x}");
                            side[at..at + 4].copy_from_slice(&there[at..at + 4]);
                        }
                    }
                    assert_eq!(first(&side, there), None, "round {round}: a card copy's card side (class {})", c.class);
                }
                assert_eq!(first(bytes(plain.3, plain.2), bytes(plain.1, plain.2)), None, "round {round}: the other copy");
            }
            drop(fly);
        });
    }

    /// The title's bytes put in under shader writes, for a copy of 174 MB
    /// whose shader writes were declared as 40 ranges that overlap, with 12
    /// pages written since. Run with `--ignored --nocapture`, and with
    /// `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn bytes_under_overlapping_ranges() {
        const BIG: usize = 174 << 20;
        let big = title(BIG, true);
        // SAFETY (both): the test's own memory.
        unsafe { std::ptr::write_bytes(big as *mut u8, 1, BIG) };
        let copy = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        copy.update(big, BIG);
        copy.take_dirty();
        for i in 0..40 {
            copy.writing(big + i * 5920, BIG - i * 5920);
        }
        let mut best = f64::MAX;
        for round in 0..30 {
            for i in 0..12 {
                unsafe { ((big + (i * 211 + round) % 2700 * PAGE + 64) as *mut u8).write_volatile(round as u8) };
            }
            let started = std::time::Instant::now();
            let mut runs = usize::MAX;
            assert!(!copy.merge_under_writes(big, BIG, &mut runs));
            best = best.min(started.elapsed().as_secs_f64() * 1e3);
            copy.take_dirty();
        }
        println!("VICTORY_LIGHT_REFRESH {}: best {best:.3} ms", crate::watch::light());
    }

    /// Stamps (`VICTORY_REFRESH_STAMPS`): once a look found nothing new in a
    /// copy, its refreshes are left out with nothing asked; what the title
    /// writes, what is landed, a title copy of ours, each ends that until
    /// the copy took it; and a refresh left out keeps what shaders wrote.
    #[test]
    fn refreshes_left_out_by_stamps_hold_title_memory() {
        crate::watch::STAMPS_FORCED.store(true, std::sync::atomic::Ordering::Relaxed);
        for view in [false, true] {
            const LEN: usize = 4 * PAGE;
            let region = title(LEN, view);
            // SAFETY (all blocks): the test's own memory.
            unsafe { std::ptr::write_bytes(region as *mut u8, 1, LEN) };
            let data = memory(LEN);
            let copy = Shadow::unbacked(region as u64, data, LEN as u64, false);
            let whole = [(copy.clone(), region, LEN)];
            let same = |from: usize, to: usize| unsafe {
                std::slice::from_raw_parts((region + from) as *const u8, to - from) == std::slice::from_raw_parts(data.add(from), to - from)
            };
            // Whether a refresh of it would be left out now, by a submission's
            // asking (again if a test beside ended it).
            let fresh = || {
                (0..100).any(|_| {
                    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
                    crate::watch::ask_once(&[(region, region + LEN)]);
                    let fresh = copy.fresh(region, LEN, &crate::watch::standing());
                    crate::watch::ask_once_end();
                    fresh
                })
            };
            let settle = || {
                for _ in 0..3 {
                    submission(&whole, 1);
                }
                assert!(same(0, LEN), "view {view}");
                assert!(fresh(), "view {view}: never stamped");
            };
            settle();
            // The title writes.
            unsafe { ((region + 2 * PAGE + 5) as *mut u8).write_volatile(9) };
            assert!(!fresh(), "view {view}: the title wrote");
            submission(&whole, 1);
            assert!(same(0, LEN), "view {view}: after the title wrote");
            settle();
            // What shaders wrote is landed.
            let was: Vec<u8> = (0..16).map(|i| unsafe { ((region + PAGE + 64 + i) as *const u8).read() }).collect();
            Shadow::put(region + PAGE + 64, &was, &[7; 16]);
            assert!(!fresh(), "view {view}: landed");
            submission(&whole, 1);
            assert!(same(0, LEN), "view {view}: after the landing");
            settle();
            // A title copy of ours while the submission's asking stands: the
            // note takes the stamp. (Again if a test beside ended the asking
            // before it. View memory is not asked about: the asking stands
            // by write-watched memory beside it.)
            let mut told = false;
            let watched = title(PAGE, false);
            for round in 0..100 {
                if round > 0 {
                    settle();
                }
                let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
                crate::watch::ask_once(&[(region, region + LEN), (watched, watched + PAGE)]);
                unsafe { std::ptr::write_bytes((region + 3 * PAGE + 10) as *mut u8, 5 + round as u8, 4) };
                crate::watch::wrote(region + 3 * PAGE + 10, 4);
                told = !copy.stamped(0, LEN);
                crate::watch::ask_once_end();
                if told {
                    break;
                }
            }
            assert!(told, "view {view}: our copy was not told");
            submission(&whole, 1);
            assert!(same(0, LEN), "view {view}: after our copy");
            settle();
            // Shaders write a range of the copy: left out, the refresh keeps
            // their bytes, and the title's as they are beside them.
            copy.writing(region + PAGE, 64);
            unsafe { std::ptr::write_bytes(data.add(PAGE), 3, 64) };
            assert!(fresh(), "view {view}: nothing new for shader writes");
            submission(&whole, 1);
            assert!(unsafe { std::slice::from_raw_parts(data.add(PAGE), 64) }.iter().all(|&b| b == 3));
            assert!(same(0, PAGE) && same(PAGE + 64, LEN), "view {view}: beside shader writes");
        }
    }

    /// A range nothing wrote is known to be as it was, at its ends too, and
    /// is so no more once something wrote it.
    #[test]
    fn unchanged_ranges_are_known() {
        for view in [false, true] {
            let region = title(8 * PAGE, view);
            // (A page read for the first time counts as written.)
            // SAFETY: the test's own memory.
            unsafe { std::ptr::write_bytes(region as *mut u8, 1, 8 * PAGE) };
            let data = memory(8 * PAGE);
            let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
            // Ends in the middle of pages.
            let (at, len) = (region + 500, 5 * PAGE);
            let look = |expected: bool, what: &str| {
                // The submission's one asking, which takes two ranges. (Again
                // if a submission of another test ended it.)
                let mut known = false;
                for _ in 0..100 {
                    crate::watch::ask_once(&[(at, at + len), (region + 7 * PAGE, region + 8 * PAGE)]);
                    known = copy.nothing_new(at, len);
                    if known || !expected {
                        break;
                    }
                }
                assert_eq!(known, expected, "view {view}: {what}");
                let copied = copy.update(at, len);
                crate::watch::ask_once_end();
                copied
            };
            assert_eq!(look(false, "never taken"), len);
            assert_eq!(look(true, "taken"), 0);
            assert_eq!(look(true, "taken"), 0);
            // SAFETY: the test's own memory.
            unsafe { ((region + 600) as *mut u8).write_volatile(1) };
            // (The kernel names the 4 KiB, the guards only the block.)
            assert_eq!(look(false, "written at its end"), if view { PAGE } else { 4096 } - 500);
            assert_eq!(look(true, "taken again"), 0);
            // Found as it was and not refreshed (what was found is kept,
            // `crate::watch::Same`), then written: no longer as it was.
            let asked = [(at, at + len), (region + 7 * PAGE, region + 8 * PAGE)];
            let mut known = false;
            for _ in 0..100 {
                crate::watch::ask_once(&asked);
                known = copy.nothing_new(at, len) && copy.nothing_new(at, len);
                crate::watch::ask_once_end();
                if known {
                    break;
                }
            }
            assert!(known, "view {view}: found twice");
            // SAFETY: as above.
            unsafe { ((region + 2 * PAGE) as *mut u8).write_volatile(2) };
            crate::watch::ask_once(&asked);
            assert!(!copy.nothing_new(at, len), "view {view}: written after it was found");
            crate::watch::ask_once_end();
            assert_eq!(look(false, "written in its middle"), if view { PAGE } else { 4096 });
            // Outside the range, on its last page.
            // SAFETY: as above.
            unsafe { ((region + 5 * PAGE + 600) as *mut u8).write_volatile(1) };
            assert_eq!(look(false, "written on its last page"), 500);
            // A longer range was never taken whole.
            assert!(!copy.nothing_new(region, 6 * PAGE));
        }
    }

    /// Of a copy in the card's memory only the dwords title memory changed go
    /// up, and none beside them, not even between two in 64 bytes; a page
    /// never taken goes up whole.
    #[test]
    fn only_what_differs_goes_up() {
        let region = title(4 * PAGE, true);
        let data = memory(4 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, true);
        copy.update(region, 4 * PAGE);
        assert_eq!(copy.take_dirty(), [(0, 4 * PAGE)], "all of it, though zeros are no change");
        // What the relay does: shader writes into title memory, and into the
        // CPU's side.
        crate::watch::landing(region + PAGE + 640, 64);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes((region + PAGE + 640) as *mut u8, 7, 64);
            std::ptr::write_bytes(data.add(PAGE + 640), 7, 64);
        }
        copy.update(region, 4 * PAGE);
        let again = copy.take_dirty();
        // SAFETY: as above.
        unsafe {
            ((region + 2 * PAGE + 129) as *mut u8).write_volatile(9);
            ((region + 2 * PAGE + 136) as *mut u32).write_volatile(9);
            ((region + 2 * PAGE + 140) as *mut u32).write_volatile(9);
            // The value that was there.
            ((region + 2 * PAGE + 132) as *mut u32).write_volatile(0);
        }
        copy.update(region, 4 * PAGE);
        let written = copy.take_dirty();
        if std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0") {
            assert_eq!(again, []);
            assert_eq!(written, [(2 * PAGE + 128, 2 * PAGE + 132), (2 * PAGE + 136, 2 * PAGE + 144)]);
        } else {
            assert_eq!(again, [(PAGE, 2 * PAGE)]);
            assert_eq!(written, [(2 * PAGE, 3 * PAGE)]);
        }
        // SAFETY: as above.
        assert_eq!(unsafe { data.add(2 * PAGE + 129).read() }, 9);
    }

    /// The refreshes of a frame as run record-1 had them: 30 submissions, the
    /// first with a copy for each of 4,400 ranges, the others with 60 and a
    /// big copy that 55 landed pieces and 9 title writes opened, while a
    /// thread lands what shaders wrote. Run with `--ignored --nocapture`,
    /// and with `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn frame_of_refreshes() {
        let mut random = Random(0x9876_5432_1234_5671);
        const EACH: usize = 224 << 10;
        const BIG: usize = 174 << 20;
        let watched = title(3000 * EACH, false);
        // `VICTORY_BENCH_HOLES=0`: views without holes.
        let holes = std::env::var_os("VICTORY_BENCH_HOLES").is_none_or(|v| v != "0");
        let views = if holes { with_holes(1400 * EACH / PAGE) } else { title(1400 * EACH, true) };
        let there = |at: usize| !holes || (at - views) / PAGE % 4 != 3;
        let big = title(BIG, true);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes(watched as *mut u8, 1, 3000 * EACH);
            for at in (views..views + 1400 * EACH).step_by(PAGE).filter(|&at| there(at)) {
                std::ptr::write_bytes(at as *mut u8, 1, PAGE);
            }
            std::ptr::write_bytes(big as *mut u8, 1, BIG);
        }
        let mut small = Vec::new();
        for i in 0..4400 {
            let (start, at) = if i < 3000 { (watched, i * EACH) } else { (views, (i - 3000) * EACH) };
            let data = memory(EACH);
            // The range views read, not all of the copy.
            small.push((Shadow::unbacked((start + at) as u64, data, EACH as u64, false), start + at + 4000, EACH - 9000));
        }
        let heap = (Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true), big, BIG);
        // The same memory, as another copy: what is landed is landed through
        // it, and the refreshes are of the first.
        let lands = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        let (mut best, mut asking) = ([f64::MAX; 2], [0f64; 2]);
        let (mut sum, mut landing) = (0.0, 0.0);
        const FRAMES: usize = 12;
        for frame in 0..FRAMES {
            let mut took = [0f64; 2];
            for i in 0..30 {
                // The title's writes, and the relay's beside the submission.
                for _ in 0..9 {
                    let at = views + random.below(1400 * EACH / 8) * 8;
                    if there(at) {
                        // SAFETY: the test's own memory.
                        unsafe { (at as *mut u64).write_volatile(frame as u64) };
                    }
                }
                for _ in 0..60 {
                    let at = watched + random.below(3000 * EACH / 8) * 8;
                    // SAFETY: the test's own memory.
                    unsafe { (at as *mut u64).write_volatile(frame as u64) };
                }
                let first = random.below(BIG / PAGE - 60);
                let lands = lands.clone();
                let land = std::thread::spawn(move || {
                    let now = vec![frame as u8 ^ i as u8 ^ 0x55; PAGE];
                    let started = std::time::Instant::now();
                    for pieces in (first..first + 55).collect::<Vec<_>>().chunks(4) {
                        let pieces: Vec<_> =
                            pieces.iter().map(|p| (p * PAGE + 8, (p + 1) * PAGE - 8, now.as_ptr() as usize)).collect();
                        let mut notes = crate::land::Notes::default();
                        // SAFETY: the bytes of `now`; nothing else lands here.
                        unsafe { lands.land_card(&pieces, 0, &mut notes) };
                        notes.flush();
                    }
                    started.elapsed().as_secs_f64() * 1e3
                });
                let ranges: Vec<(Arc<Shadow>, usize, usize)> = if i == 0 {
                    small.iter().cloned().chain([heap.clone()]).collect()
                } else {
                    (0..60).map(|_| small[random.below(4400)].clone()).chain([heap.clone()]).collect()
                };
                let started = std::time::Instant::now();
                submission(&ranges, 3);
                took[usize::from(i != 0)] += started.elapsed().as_secs_f64() * 1e3;
                let put = land.join().unwrap();
                if frame >= 2 {
                    landing += put;
                }
                heap.0.take_dirty();
            }
            if frame >= 2 {
                sum += took[0] + took[1];
                for k in 0..2 {
                    best[k] = best[k].min(took[k]);
                    asking[k] += took[k];
                }
            }
        }
        println!(
            "VICTORY_LIGHT_REFRESH {}: a frame's refreshes {:.2} ms in the mean; the submission of all copies {:.2} (best {:.2}), the 29 \
             others {:.2} (best {:.2}); the landing thread's puts {:.2}",
            crate::watch::light(),
            sum / (FRAMES - 2) as f64,
            asking[0] / (FRAMES - 2) as f64,
            best[0],
            asking[1] / (FRAMES - 2) as f64,
            best[1],
            landing / (FRAMES - 2) as f64,
        );
        #[cfg(feature = "diagnostics")]
        println!("per frame, as `crate::watch::asks`: {:?}", crate::watch::asks().map(|n| n / FRAMES as u64));
    }
}

#[cfg(test)]
mod retire_once {
    #[test]
    fn a_resource_waits_once_per_submission() {
        let mut by = [(0, 0); 512];
        assert!(!super::already_waiting(&mut by, 0x1000, 8));
        assert!(super::already_waiting(&mut by, 0x1000, 8));
        // An earlier submission is covered by the later one waiting ...
        assert!(super::already_waiting(&mut by, 0x1000, 0));
        // ... a later one is not, and waits itself.
        assert!(!super::already_waiting(&mut by, 0x1000, 16));
        assert!(super::already_waiting(&mut by, 0x1000, 16));
        assert!(!super::already_waiting(&mut by, 0x2000, 16));
    }
}

#[cfg(test)]
mod batch {   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::Batch;
    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn vram_idle_ms_scales_with_pressure() {
        let vram_idle_ms = |memory| super::vram_idle_for(memory, false);
        let keeps = |memory| super::vram_idle_for(memory, true);
        let gib = 1024 * 1024 * 1024;
        assert_eq!(keeps(Some([100, 67, 0, 0])), 600_000);
        assert_eq!(keeps(Some([100, 68, 0, 0])), 30_000);
        assert_eq!(keeps(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(keeps(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(keeps(None), 5_000);
        // Normal (< 75%)
        assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
        // Moderate (75%..85%)
        assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
        // High (>= 85%, including over-budget)
        assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
        // Missing or zero budget falls back to normal
        assert_eq!(vram_idle_ms(None), 5_000);
        assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
    }

    #[test]
    fn textures_are_kept_while_the_card_has_room() {
        use super::vram_keep;
        let gib = 1 << 30;
        assert_eq!(vram_keep(100 * gib, 87 * gib).0, 600_000);
        // Past it: the longest idle ones, enough to come down to 85 %.
        let (ms, bytes) = vram_keep(100 * gib, 90 * gib);
        assert_eq!((ms, bytes), (5_000, 5 * gib));
        assert_eq!(vram_keep(100 * gib, 120 * gib), (1_500, 35 * gib));
        assert_eq!(vram_keep(0, 7).0, 5_000);
    }

    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        let ram_idle_ms = |avail| super::ram_idle_for(avail, false);
        assert_eq!(super::ram_idle_for(Some(12 << 30), true), 300_000);
        assert_eq!(super::ram_idle_for(Some((12 << 30) - 1), true), 10_000);
        assert_eq!(super::ram_idle_for(None, true), 10_000);
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 4 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
        // Moderate (2 GiB..4 GiB)
        assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }

    /// New memory is counted under its own kind.
    #[test]
    fn churn_counts_memory_by_kind() {
        let Some(host) = super::host() else {
            return; // no host GPU here
        };
        let count = |kind: usize| -> u64 { super::CHURN[kind].iter().map(|n| n.load(std::sync::atomic::Ordering::Relaxed)).sum() };
        let before = [0, 2, 4].map(count);
        let _made = (host.upload_buffer(4096), host.shared_buffer(4096), host.uav_buffer(4096));
        let after = [0, 2, 4].map(count);
        for i in 0..3 {
            assert!(after[i] > before[i], "kind {i}: {before:?} -> {after:?}");
        }
    }
}


/// Since the last frame-rate line, by copy in the card's memory (the title buffer's address and
/// length): the pieces of 64 KiB the card compared of it after submissions whose shaders may
/// write it, how many such compares (declared ranges), the pieces those compares found changed,
/// and the compares that found no piece changed.
static COMPARED_OF: Mutex<Option<std::collections::HashMap<(u64, u64), [u64; 4]>>> = Mutex::new(None);

/// A submission has `pieces` of the copy of the title buffer `copy` compared on the card.
fn compared_of(copy: (u64, u64), pieces: u32) {
    let mut by = COMPARED_OF.lock().unwrap_or_else(|e| e.into_inner());
    let e = by.get_or_insert_with(Default::default).entry(copy).or_insert([0; 4]);
    e[0] += u64::from(pieces);
    e[1] += 1;
}

/// The compare of a declared range of the copy of the title buffer `copy` found `changed` of
/// its pieces changed (read when its submission is landed). Says, for [`compared_line`], how
/// much of what the card reads finds anything: a copy compared twice a frame whose second
/// compare finds nothing is the case a compare left to the last declaration would save.
fn found_of(copy: (u64, u64), changed: u32) {
    let mut by = COMPARED_OF.lock().unwrap_or_else(|e| e.into_inner());
    let e = by.get_or_insert_with(Default::default).entry(copy).or_insert([0; 4]);
    e[2] += u64::from(changed);
    e[3] += u64::from(changed == 0);
}

/// The copies the card compares most of, a frame: which title buffers the declared writes of
/// shaders make it read through, how many times over, and how much of it was found changed.
fn compared_line(frames: f64) {
    let by = COMPARED_OF.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut by: Vec<_> = by.into_iter().flatten().collect();
    if by.is_empty() {
        return;
    }
    by.sort_by_key(|&(_, [pieces, ..])| std::cmp::Reverse(pieces));
    let all: u64 = by.iter().map(|&(_, [pieces, ..])| pieces).sum();
    let found: u64 = by.iter().map(|&(_, [_, _, found, _])| found).sum();
    let top: Vec<String> = by
        .iter()
        .take(8)
        .map(|&((start, len), [pieces, times, found, empty])| {
            format!(
                "{start:#x}+{:.1} MB: {:.0} pieces in {:.1} compares, {:.0} found changed, {:.1} compares finding nothing",
                len as f64 / 1e6,
                pieces as f64 / frames,
                times as f64 / frames,
                found as f64 / frames,
                empty as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "pieces of 64 KiB compared on the card per frame, by copy: {:.0} in {} copies ({:.0} MB read a frame), {:.0} of them \
         found changed; the most: {}",
        all as f64 / frames,
        by.len(),
        all as f64 * 65536.0 / 1e6 / frames,
        found as f64 / frames,
        top.join("; ")
    );
}

/// Whether the compares of ranges of one copy in the card's memory whose
/// pieces and result places follow each other go in one pass
/// (`VICTORY_CARD_COMPARE_JOIN=0`: a pass each). Some 390 compare passes a
/// frame walking in the prison, each one dispatch.
fn compare_join() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_COMPARE_JOIN").is_none_or(|v| v != "0"))
}

/// A frame that took long, said in the log on its own (the frame line every few seconds only gives
/// the mean, and a single hitch disappears in it): over 100 ms a warning, over 500 ms an error,
/// with the time since the last present and the pipelines still being made (a first draw with a
/// new pipeline is the usual cause of one). The 33 ms the title asks for (30 fps) is the goal.
fn slow_frame(frame: u64) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let now = std::time::Instant::now();
    let before = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(now);
    let Some(before) = before else { return };
    let ms = now.duration_since(before).as_secs_f64() * 1e3;
    if ms > 500.0 {
        tracing::error!(frame, ms = format_args!("{ms:.0}"), "slow frame: {ms:.0} ms (30 fps is 33 ms)");
    } else if ms > 100.0 {
        tracing::warn!(frame, ms = format_args!("{ms:.0}"), "slow frame: {ms:.0} ms (30 fps is 33 ms)");
    }
}