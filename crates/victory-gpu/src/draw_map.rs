//! One-frame draw and dispatch breakdown (`VICTORY_DRAW_MAP=<file>`).
//!
//! Off by default with zero per-frame cost (a single relaxed atomic load on the
//! draw path, and zero work once the single frame has been written).
//!
//! When `VICTORY_DRAW_MAP=<path>` is set, the profiler arms on the first
//! present and waits for either:
//! - pressing **F9**, or
//! - creating `<path>.trigger` (deleted automatically when consumed).
//!
//! It then records the **next complete frame** (all draws, indirects, mesh
//! draws, and compute dispatches between two consecutive presents), writes the
//! top 40 groups sorted by call count to `<path>`, and stops permanently.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use crate::object::This;
use crate::pipeline::host::HostPipeline;

const UNINIT: u8 = 0;
const OFF: u8 = 1;
const ARMED: u8 = 2;
const RECORDING: u8 = 3;
const DONE: u8 = 4;

static STATE: AtomicU8 = AtomicU8::new(UNINIT);
static OUTPUT_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
static TRIGGER_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
static F9_WAS_DOWN: AtomicBool = AtomicBool::new(false);
static RECORD_START_FRAME: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Eq, PartialEq, Hash)]
struct GroupKey {
    kind: &'static str,
    rt_set: String,
    depth_only: bool,
    viewport: (u32, u32),
    has_ps: bool,
    mesh_hash: String,
    pso: String,
    pix: String,
}

#[derive(Default, Clone)]
struct GroupStats {
    calls: u64,
    dispatches: u64,
    tris: u64,
    verts: u64,
    indirect_counted: u64,
    /// Occlusion query slots of this group's draws (`VICTORY_DRAW_MAP_PIXELS`).
    queries: Vec<Vec<u32>>,
}

// ---- Pixels per draw (`VICTORY_DRAW_MAP_PIXELS=1`, with `VICTORY_DRAW_MAP`) ----
//
// In the captured frame every draw is wrapped in an occlusion query (samples
// that passed the depth/stencil test = pixels it wrote, no MSAA here), resolved
// right after into a mapped readback buffer. The report is written a few
// presents later, when the GPU has run the frame: how many draws covered how
// few pixels, i.e. what a small-object cull could remove.

const QUERIES: u32 = 1 << 16;
/// Presents to wait after the captured frame before reading the queries.
const QUERY_WAIT: u64 = 12;
/// Never resolved (draw dropped after the slot was taken, or slot overflow).
const UNRESOLVED: u64 = u64::MAX;

struct Queries {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    mapped: *mut u64,
}
// SAFETY: D3D12 objects are free-threaded; the mapping is read only after the
// GPU finished (QUERY_WAIT presents) and written once at creation.
unsafe impl Send for Queries {}
unsafe impl Sync for Queries {}

static QUERY_OBJ: OnceLock<Option<Queries>> = OnceLock::new();
static NEXT_QUERY: AtomicU32 = AtomicU32::new(0);
thread_local! {
    /// The query of the draw just recorded on this thread, taken by `record`.
    static LAST_QUERY: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

fn pixels_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DRAW_MAP_PIXELS").is_some_and(|v| v == "1"))
}

fn queries() -> Option<&'static Queries> {
    QUERY_OBJ
        .get_or_init(|| {
            let made = make_queries();
            match &made {
                Some(_) => tracing::info!(slots = QUERIES, "VICTORY_DRAW_MAP_PIXELS: occlusion queries ready"),
                None => tracing::warn!("VICTORY_DRAW_MAP_PIXELS: could not make the occlusion queries"),
            }
            made
        })
        .as_ref()
}

fn make_queries() -> Option<Queries> {
    let device = &crate::host::host()?.device;
    let size = u64::from(QUERIES) * 8;
    // SAFETY: plain object creation and a persistent map of a readback buffer.
    unsafe {
        let mut heap: Option<ID3D12QueryHeap> = None;
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION, Count: QUERIES, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        let mut readback: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: size,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .ok()?;
        let readback = readback?;
        let mut data = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut data)).ok()?;
        let mapped = data.cast::<u64>();
        std::slice::from_raw_parts_mut(mapped, QUERIES as usize).fill(UNRESOLVED);
        Some(Queries { heap: heap?, readback, mapped })
    }
}

/// A query slot for a draw of the captured frame, if pixels are measured.
pub(crate) fn alloc_query() -> Option<u32> {
    if !is_recording() || !pixels_on() {
        return None;
    }
    queries()?;
    let q = NEXT_QUERY.fetch_add(1, Ordering::Relaxed);
    (q < QUERIES).then_some(q)
}

/// Starts counting the pixels of the next draw in slot `q` (none: nothing).
pub(crate) fn query_begin_at(l: &ID3D12GraphicsCommandList, q: Option<u32>) {
    if let (Some(q), Some(Some(o))) = (q, QUERY_OBJ.get()) {
        // SAFETY: an open direct list; the heap lives for the process.
        unsafe { l.BeginQuery(&o.heap, D3D12_QUERY_TYPE_OCCLUSION, q) };
    }
}

/// `alloc_query` + `query_begin_at`.
pub(crate) fn query_begin(l: &ID3D12GraphicsCommandList) -> Option<u32> {
    let q = alloc_query();
    query_begin_at(l, q);
    q
}

/// Ends slot `q` after its draw and resolves it; the next `record` on this
/// thread takes it.
pub(crate) fn query_end(l: &ID3D12GraphicsCommandList, q: Option<u32>) {
    if let (Some(q), Some(Some(o))) = (q, QUERY_OBJ.get()) {
        // SAFETY: an open direct list, the query begun in it; the readback
        // buffer stays in COPY_DEST for its whole life.
        unsafe {
            l.EndQuery(&o.heap, D3D12_QUERY_TYPE_OCCLUSION, q);
            l.ResolveQueryData(&o.heap, D3D12_QUERY_TYPE_OCCLUSION, q, 1, &o.readback, u64::from(q) * 8);
        }
        LAST_QUERY.with(|c| c.borrow_mut().push(q));
    }
}

/// Ends and resolves slot `q` of a batched draw (its `record` took the slot
/// when the draw was queued).
pub(crate) fn query_end_only(l: &ID3D12GraphicsCommandList, q: Option<u32>) {
    if let (Some(q), Some(Some(o))) = (q, QUERY_OBJ.get()) {
        // SAFETY: as in `query_end`.
        unsafe {
            l.EndQuery(&o.heap, D3D12_QUERY_TYPE_OCCLUSION, q);
            l.ResolveQueryData(&o.heap, D3D12_QUERY_TYPE_OCCLUSION, q, 1, &o.readback, u64::from(q) * 8);
        }
    }
}
/// Hands a slot taken now (a batched draw that runs later) to the next `record`.
pub(crate) fn set_last_query(q: Option<u32>) {
    if let Some(q) = q {
        LAST_QUERY.with(|c| c.borrow_mut().push(q));
    }
}

fn pixels_of(q: u32) -> u64 {
    match QUERY_OBJ.get() {
        // SAFETY: inside the mapped buffer; read after the GPU ran the frame.
        Some(Some(o)) if q < QUERIES => unsafe { std::ptr::read_volatile(o.mapped.add(q as usize)) },
        _ => UNRESOLVED,
    }
}

/// Captured frame waiting for its queries: (start, end frame, capture).
static PENDING: Mutex<Option<(u64, u64, Capture)>> = Mutex::new(None);

#[derive(Default)]
struct Capture {
    groups: HashMap<GroupKey, GroupStats>,
    total_draws: u64,
    total_dispatches: u64,
    total_indirect_calls: u64,
}

static CAPTURE: Mutex<Option<Capture>> = Mutex::new(None);

fn init_once() -> u8 {
    let path = OUTPUT_PATH.get_or_init(|| {
        std::env::var_os("VICTORY_DRAW_MAP")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    let Some(path) = path.as_ref() else {
        STATE.store(OFF, Ordering::Relaxed);
        return OFF;
    };
    let trigger = TRIGGER_PATH.get_or_init(|| {
        let mut s = path.as_os_str().to_os_string();
        s.push(".trigger");
        Some(PathBuf::from(s))
    });
    let trig_disp = trigger
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    tracing::info!(
        out = %path.display(),
        trigger = %trig_disp,
        "VICTORY_DRAW_MAP armed: press F9 or create trigger file to dump next complete frame"
    );
    // Clear any stale edge state on F9 before arming.
    let _ = f9_pressed();
    STATE.store(ARMED, Ordering::Release);
    ARMED
}

fn f9_pressed() -> bool {
    const VK_F9: i32 = 0x78;
    // SAFETY: Win32 GetAsyncKeyState is safe to query with a virtual key code.
    let raw = unsafe { windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState(VK_F9) };
    let down = (raw as u16 & 0x8000) != 0;
    let was = F9_WAS_DOWN.swap(down, Ordering::Relaxed);
    let edge_bit = (raw as u16 & 0x0001) != 0;
    (down && !was) || edge_bit
}

fn trigger_fired() -> Option<&'static str> {
    if f9_pressed() {
        return Some("F9");
    }
    if let Some(Some(trig)) = TRIGGER_PATH.get()
        && trig.exists()
    {
        let _ = std::fs::remove_file(trig);
        return Some("trigger-file");
    }
    None
}

/// Fast-path check for the draw/dispatch hot paths (single relaxed load).
#[inline(always)]
pub(crate) fn is_recording() -> bool {
    STATE.load(Ordering::Relaxed) == RECORDING
}

// ---- Draw skip test (`VICTORY_DRAW_SKIP_FILE=<file>` holding a percentage) ----
//
// A measuring switch, not a feature: skips that share of draws (spread by a
// hash of a running number) as early as the draw paths allow, to see what
// leaving out the empty draws (77% in a street frame) could give at most. The
// file is read every 30 presents, so it is changed live.

static SKIP_PCT: AtomicU32 = AtomicU32::new(0);
static SKIP_SEQ: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Whether to leave out this draw (the skip test).
#[inline]
pub(crate) fn skip_draw() -> bool {
    let pct = SKIP_PCT.load(Ordering::Relaxed);
    if pct == 0 {
        return false;
    }
    let n = SKIP_SEQ.fetch_add(1, Ordering::Relaxed);
    let h = (n.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) % 100;
    let skip = h < u64::from(pct);
    if skip {
        SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
    skip
}

fn poll_skip_file(frame: u64) {
    static FILE: OnceLock<Option<PathBuf>> = OnceLock::new();
    let Some(path) = FILE
        .get_or_init(|| std::env::var_os("VICTORY_DRAW_SKIP_FILE").filter(|v| !v.is_empty()).map(PathBuf::from))
        .as_ref()
    else {
        return;
    };
    if frame % 30 != 0 {
        return;
    }
    let pct = std::fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0)
        .min(100);
    let old = SKIP_PCT.swap(pct, Ordering::Relaxed);
    let skipped = SKIPPED.swap(0, Ordering::Relaxed);
    if old != pct || frame % 300 == 0 {
        tracing::info!(frame, pct, was = old, skipped_since_last = skipped, "draw skip test");
    }
}

/// Called once per presented frame from `queue::show_planes`.
pub(crate) fn on_present(frame: u64) {
    poll_skip_file(frame);
    let st = match STATE.load(Ordering::Relaxed) {
        UNINIT => init_once(),
        other => other,
    };
    if st == OFF {
        return;
    }
    if st == DONE {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if pending.as_ref().is_some_and(|(_, end, _)| frame >= end + QUERY_WAIT)
            && let (Some((start, end, cap)), Some(Some(path))) = (pending.take(), OUTPUT_PATH.get())
        {
            write_report(path, start, end, cap);
        }
        return;
    }
    if st == ARMED {
        if let Some(how) = trigger_fired() {
            {
                let mut guard = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
                *guard = Some(Capture::default());
            }
            RECORD_START_FRAME.store(frame, Ordering::Relaxed);
            BURST_LEFT.store(burst_len(), Ordering::Relaxed);
            STATE.store(RECORDING, Ordering::Release);
            tracing::info!(frame, trigger = how, "VICTORY_DRAW_MAP recording next complete frame");
        }
        return;
    }
    if st == RECORDING {
        let pixels = pixels_on() && QUERY_OBJ.get().is_some_and(Option::is_some);
        let left = BURST_LEFT.load(Ordering::Relaxed).saturating_sub(1);
        BURST_LEFT.store(left, Ordering::Relaxed);
        let captured = {
            let mut guard = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
            let cap = guard.take();
            if !pixels && left > 0 {
                // Burst: the next frame is recorded at once.
                *guard = Some(Capture::default());
            }
            cap
        };
        let start = RECORD_START_FRAME.load(Ordering::Relaxed);
        if pixels {
            // Single frame; the queries are read once the GPU has run it.
            STATE.store(DONE, Ordering::Release);
            if let Some(cap) = captured {
                *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((start, frame, cap));
            }
            return;
        }
        if left > 0 {
            RECORD_START_FRAME.store(frame, Ordering::Relaxed);
        } else {
            // Re-armed: the next F9 / trigger file records another burst.
            STATE.store(ARMED, Ordering::Release);
        }
        if let (Some(cap), Some(Some(path))) = (captured, OUTPUT_PATH.get()) {
            let n = BURST_SEQ.fetch_add(1, Ordering::Relaxed);
            let mut s = path.as_os_str().to_os_string();
            s.push(format!(".{n:03}"));
            write_report(&PathBuf::from(s), start, frame, cap);
        }
    }
}

/// Frames still to record in the current burst (`VICTORY_DRAW_MAP_BURST`,
/// default 8) and the running number of written frames (file suffix).
static BURST_LEFT: AtomicU32 = AtomicU32::new(0);
static BURST_SEQ: AtomicU32 = AtomicU32::new(0);

fn burst_len() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_DRAW_MAP_BURST")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(8)
            .clamp(1, 64)
    })
}

/// Records one draw, mesh draw, indirect execution, or compute dispatch during
/// the single captured frame. Callers gate on `is_recording()` first.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    kind: &'static str,
    targets: &[usize],
    depth: usize,
    depth_read_only: bool,
    viewports: &[D3D12_VIEWPORT],
    p: Option<&HostPipeline>,
    pipeline_raw: usize,
    dispatches: u64,
    tris: u64,
    verts: u64,
    indirect_counted: bool,
) {
    let query = LAST_QUERY.with(|c| std::mem::take(&mut *c.borrow_mut()));
    if !is_recording() {
        return;
    }
    let rt_set = describe_targets(targets, depth, depth_read_only);
    let depth_only = targets.is_empty() && depth != 0;
    let viewport = viewports
        .first()
        .map(|v| (v.Width as u32, v.Height as u32))
        .unwrap_or((0, 0));
    let (has_ps, mesh_hash, pso) = match p {
        Some(hp) => {
            let has_ps = hp.stages.iter().any(|s| s.shader.stage == "pixel");
            let mesh_hash = hp
                .mesh_emu
                .as_ref()
                .map(|e| e.cs_stage.shader.hash.clone())
                .or_else(|| {
                    hp.stages
                        .iter()
                        .find(|s| s.shader.stage == "mesh")
                        .map(|s| s.shader.hash.clone())
                })
                .unwrap_or_else(|| "-".to_owned());
            let mut stages = String::new();
            if let Some(emu) = &hp.mesh_emu {
                let _ = write!(stages, "ms:{}", emu.cs_stage.shader.hash);
            }
            for s in &hp.stages {
                if !stages.is_empty() {
                    stages.push(' ');
                }
                let tag = match s.shader.stage {
                    "vertex" => "vs",
                    "pixel" => "ps",
                    "mesh" => "ms",
                    "compute" => "cs",
                    other => other,
                };
                let _ = write!(stages, "{tag}:{}", s.shader.hash);
            }
            if stages.is_empty() {
                stages = format!("pso:{pipeline_raw:#x}");
            }
            let pso_id = hp.name.split_whitespace().next().unwrap_or("-");
            let pso = format!("{stages} [{pso_id}]");
            (has_ps, mesh_hash, pso)
        }
        None => (false, "-".to_owned(), format!("pso:{pipeline_raw:#x}")),
    };

    let key = GroupKey {
        kind,
        rt_set,
        depth_only,
        viewport,
        has_ps,
        mesh_hash,
        pso,
        pix: "-".to_owned(),
    };

    let mut guard = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(cap) = guard.as_mut() else {
        return;
    };
    if kind == "dispatch" || kind == "ind_disp" {
        cap.total_dispatches += 1;
    } else {
        cap.total_draws += 1;
    }
    if kind.starts_with("ind_") {
        cap.total_indirect_calls += 1;
    }
    let e = cap.groups.entry(key).or_default();
    e.calls += 1;
    e.dispatches += dispatches;
    e.tris += tris;
    e.verts += verts;
    if indirect_counted {
        e.indirect_counted += 1;
    }
    if !query.is_empty() {
        e.queries.push(query);
    }
}

fn describe_targets(targets: &[usize], depth: usize, depth_read_only: bool) -> String {
    let mut out = String::new();
    if targets.is_empty() {
        if depth != 0 {
            out.push_str("DEPTH_ONLY");
        } else {
            out.push_str("NO_RT");
        }
    } else {
        let _ = write!(out, "{}x[", targets.len());
        for (i, &r) in targets.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&describe_tex(r));
        }
        out.push(']');
    }
    if depth != 0 {
        let mode = if depth_read_only { "R" } else { "W" };
        let _ = write!(out, "+D({mode}):{}", describe_tex(depth));
    }
    out
}

fn describe_tex(resource: usize) -> String {
    let Some(tex) = crate::resource::host_resource(resource as This) else {
        return "null".to_owned();
    };
    // SAFETY: live ID3D12Resource returned by host_resource.
    let desc = unsafe { tex.GetDesc() };
    format!("{} {}x{}", fmt_short(desc.Format), desc.Width, desc.Height)
}

fn fmt_short(fmt: DXGI_FORMAT) -> &'static str {
    match fmt.0 {
        2 => "R32G32B32A32F",
        10 => "R16G16B16A16F",
        11 => "R16G16B16A16UN",
        16 => "R32G32F",
        24 => "R10G10B10A2UN",
        26 => "R11G11B10F",
        28 => "R8G8B8A8UN",
        29 => "R8G8B8A8_SRGB",
        30 => "R8G8B8A8UI",
        34 => "R16G16F",
        35 => "R16G16UN",
        40 => "D32F",
        41 => "R32F",
        42 => "R32UI",
        45 => "D24S8",
        49 => "R8G8UN",
        54 => "R16F",
        55 => "D16UN",
        56 => "R16UN",
        61 => "R8UN",
        62 => "R8UI",
        87 => "B8G8R8A8UN",
        91 => "B8G8R8A8_SRGB",
        20 => "D32S8",
        39 => "R32T",
        19 => "R32G8X24T",
        _ => "FMT?",
    }
}

/// Pixel-count bucket upper bounds (exclusive); the last bucket is open.
const BUCKETS: [u64; 7] = [1, 16, 64, 256, 1024, 4096, 16384];
const BUCKET_NAMES: [&str; 8] = ["0", "1-15", "16-63", "64-255", "256-1k", "1k-4k", "4k-16k", "16k+"];

fn bucket(px: u64) -> usize {
    BUCKETS.iter().position(|&b| px < b).unwrap_or(BUCKETS.len())
}

/// Histograms of pixels per draw (all, colour, depth only), and the groups
/// with the most tiny draws.
fn pixel_report(text: &mut String, rows: &[(GroupKey, GroupStats)]) {
    // [all, colour, depth only] x buckets, plus unresolved
    let mut hist = [[0u64; 8]; 3];
    let mut unresolved = [0u64; 3];
    let mut per_group: Vec<(usize, u64, u64, u64)> = Vec::new(); // (row, measured, under 64, median)
    for (i, (k, s)) in rows.iter().enumerate() {
        let class = if k.depth_only { 2 } else { 1 };
        let mut px: Vec<u64> = Vec::with_capacity(s.queries.len());
        for qs in &s.queries {
            // a draw made of several host draws (emulated mesh chunks): their sum
            let p = qs.iter().try_fold(0u64, |sum, &q| match pixels_of(q) {
                UNRESOLVED => None,
                p => Some(sum + p),
            });
            let Some(p) = p else {
                unresolved[0] += 1;
                unresolved[class] += 1;
                continue;
            };
            let b = bucket(p);
            hist[0][b] += 1;
            hist[class][b] += 1;
            px.push(p);
        }
        if !px.is_empty() {
            px.sort_unstable();
            let under = px.iter().filter(|&&p| p < 64).count() as u64;
            per_group.push((i, px.len() as u64, under, px[px.len() / 2]));
        }
    }
    let _ = writeln!(text);
    let _ = writeln!(text, "# PIXELS PER DRAW (occlusion query = samples that passed depth/stencil; 0 = fully hidden or off screen)");
    let _ = writeln!(text, "class      | measured | unresolved | {}", BUCKET_NAMES.map(|n| format!("{n:>7}")).join(" | "));
    for (c, name) in ["all", "colour", "depth only"].iter().enumerate() {
        let measured: u64 = hist[c].iter().sum();
        let cells: Vec<String> = hist[c]
            .iter()
            .map(|&n| {
                let pct = if measured > 0 { n as f64 * 100.0 / measured as f64 } else { 0.0 };
                format!("{n:>4} {pct:>2.0}%")
            })
            .collect();
        let _ = writeln!(text, "{name:<10} | {measured:>8} | {:>10} | {}", unresolved[c], cells.join(" | "));
    }
    let tiny: u64 = hist[0][..3].iter().sum();
    let measured: u64 = hist[0].iter().sum();
    let _ = writeln!(
        text,
        "# draws under 64 px: {tiny} of {measured} ({:.1}%), of them fully hidden/off screen (0 px): {}",
        if measured > 0 { tiny as f64 * 100.0 / measured as f64 } else { 0.0 },
        hist[0][0]
    );
    per_group.sort_by(|a, b| b.2.cmp(&a.2));
    let _ = writeln!(text);
    let _ = writeln!(text, "# groups with the most draws under 64 px");
    let _ = writeln!(text, "under64 | measured | median_px | kind           | donly | viewport   | rt_set | pso");
    for &(i, n, under, median) in per_group.iter().take(30) {
        let (k, _) = &rows[i];
        let _ = writeln!(
            text,
            "{under:>7} | {n:>8} | {median:>9} | {:<14} | {:<5} | {:<10} | {} | {}",
            k.kind,
            if k.depth_only { "Y" } else { "N" },
            format!("{}x{}", k.viewport.0, k.viewport.1),
            k.rt_set,
            k.pso,
        );
    }
}

fn write_report(path: &PathBuf, start_frame: u64, end_frame: u64, cap: Capture) {
    let mut rows: Vec<(GroupKey, GroupStats)> = cap.groups.into_iter().collect();
    rows.sort_by(|a, b| {
        b.1.calls
            .cmp(&a.1.calls)
            .then_with(|| b.1.dispatches.cmp(&a.1.dispatches))
            .then_with(|| b.1.tris.cmp(&a.1.tris))
    });
    let unique = rows.len();
    let mut text = String::with_capacity(8192);
    let _ = writeln!(
        text,
        "# VICTORY_DRAW_MAP one-frame breakdown (frames {start_frame} -> {end_frame})"
    );
    let _ = writeln!(
        text,
        "# total_draws={} total_dispatches={} total_indirect_calls={} unique_groups={} showing_top={}",
        cap.total_draws,
        cap.total_dispatches,
        cap.total_indirect_calls,
        unique,
        unique.min(40),
    );
    let _ = writeln!(
        text,
        "rank | calls | dispatches | approx_tris | approx_verts | cnt_ind | kind           | donly | ps | viewport   | mesh_hash        | pix | rt_set | pso"
    );
    let _ = writeln!(
        text,
        "-----+-------+------------+-------------+--------------+---------+----------------+-------+----+------------+------------------+-----+--------+----"
    );
    for (idx, (k, s)) in rows.iter().take(40).enumerate() {
        let vp = format!("{}x{}", k.viewport.0, k.viewport.1);
        let _ = writeln!(
            text,
            "{:>4} | {:>5} | {:>10} | {:>11} | {:>12} | {:>7} | {:<14} | {:<5} | {:<2} | {:<10} | {:<16} | {:<3} | {} | {}",
            idx + 1,
            s.calls,
            s.dispatches,
            s.tris,
            s.verts,
            s.indirect_counted,
            k.kind,
            if k.depth_only { "Y" } else { "N" },
            if k.has_ps { "Y" } else { "N" },
            vp,
            k.mesh_hash,
            k.pix,
            k.rt_set,
            k.pso,
        );
    }
    if rows.iter().any(|(_, s)| !s.queries.is_empty()) {
        pixel_report(&mut text, &rows);
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::write(path, text) {
        Ok(()) => tracing::info!(
            out = %path.display(),
            start_frame,
            end_frame,
            draws = cap.total_draws,
            dispatches = cap.total_dispatches,
            unique_groups = unique,
            "VICTORY_DRAW_MAP wrote one-frame breakdown (stopped)"
        ),
        Err(e) => tracing::warn!(
            out = %path.display(),
            error = %e,
            "VICTORY_DRAW_MAP failed to write breakdown"
        ),
    }
}
