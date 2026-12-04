//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::{EmulatedMeshPipeline, HostPipeline, Stage};

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While a stage's tables are walked: whether that stage is a pixel
    /// program of the characters' G-buffer pass (`Shader::peds`).
    #[cfg(feature = "diagnostics")]
    static PED_STAGE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// Whether a draw of the title's bake finds its own sources up to date
/// whatever the pass ahead of it got to ([`State::bring_bake_sources`];
/// `VICTORY_BAKE_SOURCES=0`: the pass alone, as before).
fn bake_sources_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_SOURCES").is_none_or(|v| v != "0"))
}

/// Whether the flights in the air are settled before a bake's constants and
/// records are read on the CPU (`VICTORY_BAKE_SETTLE=0`: no): flights may
/// still be writing them, and skin showed colour noise like TV static.
fn bake_settle() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_SETTLE").is_none_or(|v| v != "0"))
}

/// The counts [`State::bring_bake_sources`] keeps, since the start: bake
/// draws; sources found; of them, already what title memory holds; slots
/// that showed something else; textures without a host copy yet; textures
/// the host writes, whose slots were made; sources whose memory is not
/// mapped; host copies that held other bytes; those that could not be made.
const BAKE_SOURCE_COUNTS: usize = 9;
static BAKE_SOURCES: [AtomicU64; BAKE_SOURCE_COUNTS] = [const { AtomicU64::new(0) }; BAKE_SOURCE_COUNTS];

/// The records of its decorations a bake reads ([`State::bake_sources`]),
/// from the words of a constant buffer of its: the first and the end record
/// at byte 0x78, if they make a range of at most 256 records.
fn bake_record_range(constants: &[u32]) -> Option<(u32, u32)> {
    const RANGE_AT: usize = 0x78 / 4;
    const MOST_RECORDS: u32 = 256;
    match constants.get(RANGE_AT..RANGE_AT + 2) {
        // (first == end: a bake with no decorations, no record is read.)
        Some(&[first, end]) if end >= first && (end, first) != (0, 0) && end - first <= MOST_RECORDS => Some((first, end)),
        _ => None,
    }
}

/// The slot numbers among `words` (each once, in the order they come: the
/// constants' first, at most 1,024): those not 0 that `names_texture` says
/// hold a texture view.
fn bake_candidates(words: Vec<u32>, names_texture: impl Fn(u32) -> bool) -> Vec<u32> {
    const MOST_SOURCES: usize = 1024;
    let mut seen = std::collections::HashSet::new();
    words
        .into_iter()
        .filter(|&w| w != 0 && seen.insert(w) && names_texture(w))
        .take(MOST_SOURCES)
        .collect()
}

/// Says why a bake's source could not be brought up to date (the first
/// 64 times): the bake reads it as it stands.
fn bake_source_failed(index: u32, view: &View, why: &str) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 64 {
        let text: String = format!("{view:?}").chars().take(200).collect();
        tracing::warn!(slot = index, frame = crate::frame::current(), "a decoration bake's source was not brought up to date: {why}; {text}");
    }
}

/// Adds one bake's counts to [`BAKE_SOURCES`] and says them: every bake
/// that found a source not up to date (the first 256), and the totals at
/// bakes 1, 2, 4, 8 ...
fn note_bake_sources(n: [u64; BAKE_SOURCE_COUNTS]) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let all: Vec<u64> = BAKE_SOURCES
        .iter()
        .zip(n)
        .map(|(total, one)| total.fetch_add(one, Ordering::Relaxed) + one)
        .collect();
    let stale = n[3] + n[4] + n[5] + n[7];
    if stale > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 256 {
        tracing::info!(
            frame,
            sources = n[1],
            current = n[2],
            showed_something_else = n[3],
            no_host_copy = n[4],
            other_bytes = n[7],
            host_written_made = n[5],
            not_mapped = n[6],
            failed = n[8],
            "a decoration bake's sources were not what title memory holds: brought up to date before the bake (VICTORY_BAKE_SOURCES=0: not)"
        );
    }
    if all[0].is_power_of_two() {
        tracing::info!(
            bakes = all[0],
            sources = all[1],
            current = all[2],
            showed_something_else = all[3],
            no_host_copy = all[4],
            other_bytes = all[7],
            host_written_made = all[5],
            not_mapped = all[6],
            failed = all[8],
            "decoration bakes' sources, since the start"
        );
    }
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// Whether `shader` is a program of the title's decoration bake.
fn bake_shader(shader: &crate::pipeline::Shader) -> bool {
    shader.bakes || BAKE_PIXEL_SHADERS.contains(&shader.hash.as_str())
}

/// Whether a draw with the title pipeline `pipeline` bound gets the pass of
/// its own ahead of a bake ([`State::early_textures`]): written-down lists
/// (`crate::list::thin`) translate such draws at the title's call.
pub(crate) fn bake_pipeline(pipeline: This) -> bool {
    (early_budgets().1 > 0 || bake_sources_on()) && crate::pipeline::shaders_any(pipeline, bake_shader)
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
    /// For emulated-mesh single-record windows (`EMU_MESH_KIND`): custom vertex
    /// count per instance (`+48` sub-slot) and max clamped group capacity.
    emu_verts: u32,
    emu_cap: u32,
}

/// Whether an indirect execution whose arguments shaders of its list were
/// declared to write after the open batch or window was clamped drops that
/// batch or window, so its record is clamped right before it runs
/// (`VICTORY_INDIRECT_ORDER`, on by default; `=0`: from the batch or window
/// as any other; ScarlettPort d508077, after avatarmanz's
/// PORT_CONSTANTS_ORDER).
///
/// A batch or window clamps records ahead, in the pass recorded where it was
/// opened. A batch ends only on what is known to store to buffers, so records
/// written in between by other means (declared writes of a shader that is not
/// seen to store, card copies) were read before they were written: the
/// execution drew an earlier frame's records, or none, and trees and far
/// objects went for a moment and came back. (Arguments read in place are
/// [`in_place_order`]'s.)
pub(crate) fn in_order() -> bool {
    crate::toggled!("VICTORY_INDIRECT_ORDER")
}

/// Indirect executions since the start, and those [`in_order`] clamped anew.
static IN_ORDER_SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Counts an indirect execution for [`in_order`]; every 16,384th logs both counts.
fn in_order_note(late: bool) {
    let all = IN_ORDER_SEEN[0].fetch_add(1, Ordering::Relaxed) + 1;
    let late = IN_ORDER_SEEN[1].fetch_add(u64::from(late), Ordering::Relaxed) + u64::from(late);
    if all.is_multiple_of(16_384) {
        tracing::info!(
            "indirect executions so far: {all}, {late} clamped anew as their arguments were written after their batch or window (VICTORY_INDIRECT_ORDER {})",
            if in_order() { "on" } else { "off" }
        );
    }
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions whose arguments or count lie in title memory
/// the card reads in place (renderer port 1, `VICTORY_PORT_CONSTANTS=1`) are
/// clamped alone, right before they run (`VICTORY_PORT_CONSTANTS_ORDER=1`; off
/// by default here: in batches and windows as any other).
///
/// A batch or a window clamps records ahead: in the pass recorded where it
/// was opened, before the commands between it and the execution that reads
/// the record. For a host copy that is fine, its bytes are the title's of
/// the submission. Where the card reads the title's memory in place, the
/// records the title's culling passes write between the two are read before
/// they are written: the execution draws the records of an earlier frame,
/// or none. With port 1 on, palms and trees in the boat mission's cutscene
/// were missing for runs of frames while the camera moved, and with ports 1
/// and 5 off they were not (avatarmanz/VIctory-7900XTX 631400f5, its runs
/// pop-5 and pop-10 to pop-13), where it costs about 2-5 ms a frame.
///
/// Off by default in this tree: on an RTX 4060 Ti, walking in the prison,
/// it clamps 464 executions a frame alone, each a compute dispatch between
/// two waits in the middle of the draws, and the frame went from 43.5 ms
/// (23.0 fps) to 52.1 ms (19.2 fps), all of it the submitting thread's wait
/// for the card (1.6 to 11.7 ms). The dip alarm (`VICTORY_MESH_DIPS`) fired
/// as often with it as without (about 200 times a minute in the cutscene)
/// and the flicker measured on the recordings was the same (runs
/// prisao-s-tudo1, prisao-s-ordem0 and prisao-s-ordem1 of 27 Nov).
/// `VICTORY_INDIRECT_TRUST=1` reads such records in order at no cost.
/// With `VICTORY_AB` naming the switch (diagnostics builds): on in its phases on.
fn in_place_order() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_PORT_CONSTANTS_ORDER")) {
            return crate::ab::on(bit);
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_CONSTANTS_ORDER").is_some_and(|v| v == "1"))
}

/// With [`in_place_order`]: such executions never in a batch (unset or
/// `VICTORY_PORT_CONSTANTS_ORDER_ALONE=1`: the palms stayed in every frame,
/// avatarmanz's run pop-14). `=0`: in a batch opened after the last shader
/// that may write buffers; not enough there, the palms still came and went
/// (run pop-15).
fn in_place_alone() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_CONSTANTS_ORDER_ALONE").is_none_or(|v| v != "0"))
}

static IN_PLACE_RANGES: std::sync::Mutex<std::collections::BTreeMap<u64, [u64; 3]>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
/// Whether batched emulated-mesh draw bindings use the reusable flat arena on
/// `State` (`VICTORY_EMU_ARENA=1` or live `@emu_arena=1`; default OFF),
/// eliminating per-draw `Vec<GfxBind>` / `Vec<u32>` / `emu_batch` heap
/// allocations on RX 580.
fn emu_arena_on() -> bool {
    crate::live_off!(crate::switch::LiveFlag::EmuArena, "VICTORY_EMU_ARENA")
}

/// Whether emulated indirect mesh draws coalesce consecutive identical-binding
/// packed draws into multi-draw `ExecuteIndirect(N)` (both CS and GFX) and skip
/// redundant per-draw pipeline/keep/ctrl/meta bindings (`VICTORY_MESH_MULTI_EI=1`
/// or live `@mesh_multi_ei=1`; default OFF).
#[inline]
fn mesh_multi_ei_on() -> bool {
    crate::live_off!(crate::switch::LiveFlag::MeshMultiEi, "VICTORY_MESH_MULTI_EI")
}

/// Task 18/19 live diagnostic counters:
/// - `CBV_DEDUP_STATS`: `[hits, misses, saved_bytes]`
/// - `MESH_MULTI_EI_STATS`: `[draws, cs_eis, gfx_eis, pso_runs]`
/// - `TABLE_DEDUP_STATS`: `[hits, misses]`
static CBV_DEDUP_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static MESH_MULTI_EI_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static TABLE_DEDUP_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether content-addressed per-list descriptor table deduplication
/// (`@table_content_dedup=1` / `VICTORY_TABLE_CONTENT_DEDUP=1`) is enabled.
/// Default OFF.
fn table_content_dedup_on() -> bool {
    crate::live_off!(
        crate::switch::LiveFlag::TableContentDedup,
        "VICTORY_TABLE_CONTENT_DEDUP"
    )
}

/// Emits 1-line/sec diagnostic summaries for `@cbv_dedup=1`,
/// `@table_content_dedup=1`, and `@mesh_multi_ei=1` when active.
pub(crate) fn task18_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let ch = CBV_DEDUP_STATS[0].swap(0, Ordering::Relaxed);
    let cm = CBV_DEDUP_STATS[1].swap(0, Ordering::Relaxed);
    let cb = CBV_DEDUP_STATS[2].swap(0, Ordering::Relaxed);
    if ch + cm > 0 {
        let total = (ch + cm) as f64;
        tracing::info!(
            "cbv_dedup per frame (@cbv_dedup=1): {:.0} hits / {:.0} total ({:.1}% hit), {:.1} KB scratch+fill saved",
            ch as f64 / frames,
            total / frames,
            (ch as f64) * 100.0 / total,
            (cb as f64) / (1024.0 * frames),
        );
    }
    let th = TABLE_DEDUP_STATS[0].swap(0, Ordering::Relaxed);
    let tm = TABLE_DEDUP_STATS[1].swap(0, Ordering::Relaxed);
    if th + tm > 0 {
        let total = (th + tm) as f64;
        tracing::info!(
            "table_content_dedup per frame (@table_content_dedup=1): {:.0} hits / {:.0} total ({:.1}% hit)",
            th as f64 / frames,
            total / frames,
            (th as f64) * 100.0 / total,
        );
    }
    let md = MESH_MULTI_EI_STATS[0].swap(0, Ordering::Relaxed);
    let mcs = MESH_MULTI_EI_STATS[1].swap(0, Ordering::Relaxed);
    let mgfx = MESH_MULTI_EI_STATS[2].swap(0, Ordering::Relaxed);
    let mpso = MESH_MULTI_EI_STATS[3].swap(0, Ordering::Relaxed);
    if md > 0 {
        tracing::info!(
            "mesh_multi_ei per frame (@mesh_multi_ei=1): {:.0} draws -> {:.0} CS EIs ({:.2} draws/EI), {:.0} GFX EIs ({:.2} draws/EI), same-PSO runs {:.0} ({:.2} draws/run)",
            md as f64 / frames,
            mcs as f64 / frames,
            md as f64 / (mcs.max(1) as f64),
            mgfx as f64 / frames,
            md as f64 / (mgfx.max(1) as f64),
            mpso as f64 / frames,
            md as f64 / (mpso.max(1) as f64),
        );
    }
}

#[derive(Clone, Copy)]
enum FlatGfxBind {
    Constants { param: u32, start: u32, len: u16 },
    Cbv { param: u32, gpu: u64 },
    Srv { param: u32, gpu: u64 },
    Uav { param: u32, gpu: u64 },
    Table { param: u32, handle: D3D12_GPU_DESCRIPTOR_HANDLE },
}

fn flat_binds_eq(
    a_binds: &[FlatGfxBind],
    a_consts: &[u32],
    b_binds: &[FlatGfxBind],
    b_consts: &[u32],
) -> bool {
    if a_binds.len() != b_binds.len() {
        return false;
    }
    for (&x, &y) in a_binds.iter().zip(b_binds) {
        match (x, y) {
            (
                FlatGfxBind::Constants { param: p1, start: s1, len: l1 },
                FlatGfxBind::Constants { param: p2, start: s2, len: l2 },
            ) => {
                if p1 != p2 || l1 != l2 {
                    return false;
                }
                let c1 = &a_consts[s1 as usize..s1 as usize + usize::from(l1)];
                let c2 = &b_consts[s2 as usize..s2 as usize + usize::from(l2)];
                if c1 != c2 {
                    return false;
                }
            }
            (FlatGfxBind::Cbv { param: p1, gpu: g1 }, FlatGfxBind::Cbv { param: p2, gpu: g2 })
            | (FlatGfxBind::Srv { param: p1, gpu: g1 }, FlatGfxBind::Srv { param: p2, gpu: g2 })
            | (FlatGfxBind::Uav { param: p1, gpu: g1 }, FlatGfxBind::Uav { param: p2, gpu: g2 }) => {
                if p1 != p2 || g1 != g2 {
                    return false;
                }
            }
            (
                FlatGfxBind::Table { param: p1, handle: h1 },
                FlatGfxBind::Table { param: p2, handle: h2 },
            ) => {
                if p1 != p2 || h1.ptr != h2.ptr {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}


/// An indirect execution of `kind` with its arguments at `arguments` in place.
fn in_place_indirect(arguments: u64, kind: u32) {
    IN_PLACE_INDIRECT[0].fetch_add(1, Ordering::Relaxed);
    IN_PLACE_INDIRECT[1].fetch_add(u64::from(in_place_order()), Ordering::Relaxed);
    let slot = match kind {
}

/// With the frame line: indirect executions with arguments in place per
/// frame over `frames`, and the ranges most of them came from.
pub(crate) fn in_place_indirect_line(frames: f64) {
    let [all, alone] = [0, 1].map(|i| IN_PLACE_INDIRECT[i].swap(0, Ordering::Relaxed));
    if all == 0 {
        return;
    }
    let ranges = std::mem::take(&mut *IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner()));
    let mut by: Vec<(u64, [u64; 3])> = ranges.into_iter().collect();
    by.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
    let top: Vec<String> = by
        .iter()
        .take(6)
        .map(|(mb, n)| format!("{:#x}+1MiB: {:.0} draws {:.0} dispatches {:.0} mesh", mb << 20, n[0] as f64 / frames, n[1] as f64 / frames, n[2] as f64 / frames))
        .collect();
    tracing::info!(
        "renderer port 1: indirect executions with arguments or count in place per frame: {:.0}, of them {:.0} clamped after every shader write before them (VICTORY_PORT_CONSTANTS_ORDER); from {} ranges of 1 MiB, the busiest: {}",
        all as f64 / frames,
        alone as f64 / frames,
        by.len(),
        top.join("; ")
    );
}

/// Deferred compute dispatch half of a packed emulated-mesh draw when
/// `@mesh_multi_ei=1` coalesces consecutive identical-binding dispatches.
struct PendingCsDispatch {
    cs_root: ID3D12RootSignature,
    cs_pso: ID3D12PipelineState,
    cs_ctrl_param: u32,
    cs_out_uav_param: u32,
    cs_meta_uav_param: u32,
    capacity: u32,
    disp_sig: ID3D12CommandSignature,
    disp_sig_64: Option<ID3D12CommandSignature>,
    cs_offset: u64,
    cs_flat_binds: (u32, u16),
}

pub(crate) fn in_place_indirect_line(frames: f64) {
/// recorded into `MeshEmuBuffers::slots[slot]` (or deferred in `cs` when
/// `@mesh_multi_ei=1`) and whose graphics draw is deferred until the batch
/// flushes.
        return;
    /// Pixel count slot of the captured frame (`crate::draw_map`).
    query: Option<u32>,
    }
    /// True when this draw was GPU-bump-allocated via `Record::MeshPacked`:
    /// `draw_sig` sets `vs_srv_param` inline from the clamped argument buffer.
    packed: bool,
    /// Optional deferred CS dispatch for `@mesh_multi_ei=1` packed waves.
    cs: Option<PendingCsDispatch>,
    let ranges = std::mem::take(&mut *IN_PLACE_RANGES.lock().unwrap_or_else(|e| e.into_inner()));
    let mut by: Vec<(u64, [u64; 3])> = ranges.into_iter().collect();
    by.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
    let top: Vec<String> = by
    /// Stride-64 `[RootSRV, Draw]` signature for multi-draw `ExecuteIndirect(N)`.
    draw_sig_64: Option<ID3D12CommandSignature>,
        .iter()
    /// Exclusive byte end of `bounded`'s batch region (bounds-check for stride-64 EI).
    bounded_limit: u64,
        .take(6)
        .map(|(mb, n)| {
    /// `(start, len)` into `State::emu_flat_binds` when captured via `@emu_arena=1`
    /// or `@mesh_multi_ei=1`.
    flat_binds: (u32, u16),
            format!(
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_INDIRECT_TRUST")) {
            return crate::ab::on(bit) && crate::frame::current() >= from.max(1);
        }
    }
    from > 0 && crate::frame::current() >= from
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// Whether emulated mesh draws' records are clamped in those batches too
/// (`VICTORY_MESH_CLAMP_BATCH=0`: each on its own or in windows, as before).
fn mesh_batches() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MESH_CLAMP_BATCH").is_none_or(|v| v != "0"))
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
    /// The list's shader write mark when it was opened ([`in_order`]).
    opened: u64,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let cap = if crate::indirect::batch::batch8_on() || crate::indirect::batch::mesh_packed_on() {
        crate::indirect::batch::SOURCES_8
    } else {
        crate::indirect::batch::SOURCES
    };
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(cap)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

/// Whether redundant D3D12 command-list state calls (`Set*Root*`,
/// `IASetVertexBuffers`, `IASetIndexBuffer`) are elided via a per-`State`
/// cache (`VICTORY_STATE_CACHE=1` or live `@state_cache=1`; default OFF).
fn state_cache_on() -> bool {
    crate::live_off!(crate::switch::LiveFlag::StateCache, "VICTORY_STATE_CACHE")
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum CachedRoot {
    #[default]
    Empty,
    Cbv(u64),
    Srv(u64),
    Uav(u64),
    Table(u64),
    Constants([u32; 16], u8),
}

struct HostStateCache {
    active: bool,
    root_epoch: [u64; 2],
    roots: [[(u64, CachedRoot); 32]; 2],
    ia_vb_count: usize,
    ia_vbs: [(u64, u32, u32); 32],
    ia_ib: Option<(u64, u32, i32)>,
}

impl Default for HostStateCache {
    fn default() -> Self {
        Self {
            active: false,
            root_epoch: [1, 1],
            roots: [[(0, CachedRoot::Empty); 32]; 2],
            ia_vb_count: 0,
            ia_vbs: [(0, 0, 0); 32],
            ia_ib: None,
        }
    }
}

impl HostStateCache {
    #[inline(always)]
    fn invalidate_roots(&mut self, compute: bool) {
        let k = usize::from(compute);
        self.root_epoch[k] = self.root_epoch[k].wrapping_add(1);
        if self.root_epoch[k] == 0 {
            self.root_epoch[k] = 1;
            self.roots[k] = [(0, CachedRoot::Empty); 32];
        }
    }

    #[inline(always)]
    fn invalidate_vbs(&mut self) {
        self.ia_vb_count = 0;
    }

    #[inline(always)]
    fn invalidate_all(&mut self) {
        self.invalidate_roots(false);
        self.invalidate_roots(true);
        self.ia_vb_count = 0;
        self.ia_ib = None;
    }

    #[inline(always)]
    fn sync_active(&mut self) -> bool {
        if state_cache_on() {
            self.active = true;
            true
        } else {
            if self.active {
                self.invalidate_all();
                self.active = false;
            }
            false
        }
    }

    #[inline(always)]
    fn hit_or_set_root(&mut self, compute: bool, param: u32, val: CachedRoot) -> bool {
        if !self.sync_active() {
            return false;
        }
        let Some(slot) = self.roots[usize::from(compute)].get_mut(param as usize) else {
            return false;
        };
        let epoch = self.root_epoch[usize::from(compute)];
        if slot.0 == epoch && slot.1 == val {
            return true;
        }
        *slot = (epoch, val);
        false
    }

    #[inline(always)]
    fn clear_root_slot(&mut self, compute: bool, param: u32) {
        if let Some(slot) = self.roots[usize::from(compute)].get_mut(param as usize) {
            slot.0 = 0;
        }
    }

    #[inline(always)]
    fn hit_or_set_vbs(&mut self, views: &[D3D12_VERTEX_BUFFER_VIEW]) -> bool {
        if !self.sync_active() {
            return false;
        }
        let n = views.len();
        if n == 0 || n > self.ia_vbs.len() {
            self.ia_vb_count = 0;
            return false;
        }
        if self.ia_vb_count == n
            && views
                .iter()
                .zip(&self.ia_vbs[..n])
                .all(|(v, &(loc, sz, st))| v.BufferLocation == loc && v.SizeInBytes == sz && v.StrideInBytes == st)
        {
            return true;
        }
        self.ia_vb_count = n;
        for (dst, v) in self.ia_vbs[..n].iter_mut().zip(views) {
            *dst = (v.BufferLocation, v.SizeInBytes, v.StrideInBytes);
        }
        false
    }

    #[inline(always)]
    fn hit_or_set_ib(&mut self, view: &D3D12_INDEX_BUFFER_VIEW) -> bool {
        if !self.sync_active() {
            return false;
        }
        let key = (view.BufferLocation, view.SizeInBytes, view.Format.0);
        if self.ia_ib == Some(key) {
            return true;
        }
        self.ia_ib = Some(key);
        false
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// `OMSetSampleMaskX`'s mask when it leaves samples out (`None`: all).
    sample_mask: Option<u64>,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// Whether `targets` have already been transitioned to `RENDER_TARGET`
    /// since the last `set_targets`, `synced`, or `reset`.
    targets_synced: bool,
    /// Last host state transitioned for `depth` (0 when invalidated).
    last_depth_state: u32,
    /// The list's state epoch when the two above were last true: any move
    /// of a texture since (a copy, a resolve, a host upscale) checks again.
    synced_epoch: u64,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Content-addressed tables made afresh in this list (`@table_content_dedup=1`):
    /// `(heap_ptr, slot_count, h0, h1, cbv_epoch) -> (last_table_va, FreshTable)`.
    fresh_tables_content: std::collections::HashMap<(usize, u32, u64, u64, u64), (u64, FreshTable), std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    a_consts: &[u32],
    b_binds: &[FlatGfxBind],
    b_consts: &[u32],
) -> bool {
    if a_binds.len() != b_binds.len() {
    /// Reusable swap buffer for `emu_batch` when `@emu_arena=1` is active.
    emu_batch_scratch: Vec<PendingEmuDraw>,
    /// Reusable flat binding & root-constant arenas for `@emu_arena=1` / `@mesh_multi_ei=1`.
    emu_flat_binds: Vec<FlatGfxBind>,
    emu_flat_consts: Vec<u32>,
    /// Reusable flat compute binding & constant arenas for `@mesh_multi_ei=1`.
    emu_cs_flat_binds: Vec<FlatGfxBind>,
    emu_cs_flat_consts: Vec<u32>,
    /// Per-list local dedup for emulated-mesh `bind_pipeline` & `keep_emu_mesh`
    /// (avoids unconditional `list.deferred` mutex acquisitions on repeated draws).
    emu_last_bound_pso: usize,
    emu_last_kept: [usize; 5],
    /// True while `emu_batch` holds `VICTORY_MESH_PACKED` GPU-bump-allocated draws.
    emu_packed: bool,
    /// Conservative CPU-side byte estimate of the current packed mesh wave.
    emu_packed_est: u64,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// Shader resource views read through tables not made afresh, by their
    /// record ([`srv_slot`]), as last brought up to date in this list
    /// ([`State::table_entry`]); made on first use.
    srv_ready: Option<Box<[SrvReady; 1024]>>,
    /// [`SRV_READY_SEEN`] of this list, added once when it goes (not an
    /// atomic add per view on the busy list threads).
    srv_ready_seen: [u64; 2],
}

/// A shader resource view a draw of the list brought up to date
/// ([`State::srv_ready`]): its record, the list's write epoch then, the
/// depth target the draw only tested, whether the view was of that target,
/// and whether it is a texture view.
#[derive(Clone, Copy, Default)]
struct SrvReady {
    words: [u32; 3],
    epoch: u64,
    tested: usize,
    depth: bool,
    texture: bool,
}

/// Where record `words` is kept in [`State::srv_ready`].
fn srv_slot(words: [u32; 3]) -> usize {
    // (Placed views' low address bits are all zero: a multiplication spreads them.)
    ((u64::from(words[2]) << 32 | u64::from(words[1])).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize
}

impl Drop for State {
    fn drop(&mut self) {
        self.count_srv_ready();
///
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if crate::descriptor::batch_free() {
            let mut released = Vec::new();
            self.drain_tables(&mut released);
            crate::descriptor::release_dynamic_batch(&released, false);
            return;
        }
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.fresh_tables.clear();
        self.fresh_tables_content.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }

    /// Moves this list's dynamic slot allocations into `out` so a whole
    /// submission landing can release them under a single heap lock.
    pub(crate) fn drain_tables(&mut self, out: &mut Vec<(usize, u32, u32)>) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        out.extend(self.dynamic.drain(..));
        self.fresh_tables.clear();
        self.fresh_tables_content.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The genuine (non-skip) draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Genuine draws, mesh dispatches and dispatches recorded but not run on the
/// host (excluding intentional `skip.txt` and RT-builder-off skips) since the
/// last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

/// Draws/dispatches/indirects intentionally skipped by `skip.txt` /
/// `VICTORY_SKIP_PIPELINES` since the last call.
pub(crate) fn take_skipped_by_list() -> u64 {
    SKIPPED_BY_LIST.swap(0, Ordering::Relaxed)
}

/// Current counter of draws/dispatches/indirects intentionally skipped by the
/// skip list since [`take_skipped_by_list`].
#[allow(dead_code)]
pub(crate) fn skipped_by_list_now() -> u64 {
    SKIPPED_BY_LIST.load(Ordering::Relaxed)
}

/// RT structure-builder dispatches skipped because the builder is off.
pub(crate) fn take_skipped_builder() -> u64 {
    SKIPPED_BUILDER.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
///
/// Packed: slots run to some 1.2 million but only some 180,000 hold a view,
/// and walking them all by slot was a fifth of the aside thread (29 MB of
/// empty entries a pass). The spans made from them do not depend on order.
struct HeapRanges<T> {
    /// Per slot, where it is in `dense` (`u32::MAX`: no view).
    index: Vec<u32>,
    /// The slots with a view, in no order.
    dense: Vec<(u32, (T, u64, u64))>,
}

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self { index: Vec::new(), dense: Vec::new() }
    }
}

impl<T> HeapRanges<T> {
    fn clear(&mut self) {
        self.index.fill(u32::MAX);
        self.dense.clear();
    }

    fn remove(&mut self, slot: usize) {
        let Some(at) = self.index.get_mut(slot) else { return };
        let at = std::mem::replace(at, u32::MAX);
        if at == u32::MAX {
            return;
        }
        self.dense.swap_remove(at as usize);
        // The last one took its place.
        if let Some(&(moved, _)) = self.dense.get(at as usize) {
            self.index[moved as usize] = at;
        }
    }

    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let Some(range) = range else {
            self.remove(slot as usize);
        self.tables_gone = true;
        };
        let at = slot as usize;
        if at >= self.index.len() {
            self.index.resize(at + 1, u32::MAX);
        }
        match self.index[at] {
            u32::MAX => {
                self.index[at] = self.dense.len() as u32;
                self.dense.push((slot, range));
            }
            i => self.dense[i as usize].1 = range,
        }
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        for slot in (part as usize..self.index.len()).step_by(parts as usize) {
            self.remove(slot);
        }
    }

    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.dense.iter().map(|(_, r)| r)
    }

    #[cfg(test)]
    fn is_none(&self, slot: u32) -> bool {
        self.index.get(slot as usize).is_none_or(|&at| at == u32::MAX)
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.is_none(slot), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// Taking slots out of the middle keeps every other slot's range its own.
    #[test]
    fn a_slot_keeps_its_range_when_others_go() {
        let mut ranges = HeapRanges::default();
        for slot in 0..100u32 {
            ranges.set(slot, Some(((), u64::from(slot), 0)));
        }
        ranges.forget_part(1, 3);
        ranges.set(50, Some(((), 500, 0)));
        ranges.set(0, None);
        for slot in 0..100u32 {
            let gone = slot == 0 || slot % 3 == 1;
            assert_eq!(ranges.is_none(slot), gone, "slot {slot}");
            if !gone {
                let want = if slot == 50 { 500 } else { u64::from(slot) };
                assert_eq!(ranges.dense[ranges.index[slot as usize] as usize], (slot, ((), want, 0)));
            }
        }
        assert_eq!(ranges.ranges().count(), 100 - 1 - 33);
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);
static SKIPPED_BY_LIST: AtomicU64 = AtomicU64::new(0);
static SKIPPED_BUILDER: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find_root(address)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    type Ranges = HeapRanges<std::sync::Arc<crate::shadow::Shadow>>;
    static RANGES: std::sync::Mutex<Option<std::collections::HashMap<usize, (u64, Ranges)>>> =
        std::sync::Mutex::new(None);
    let mut kept = RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let (passes, ranges) = kept
        .get_or_insert_with(Default::default)
        .entry(std::ptr::from_ref(host) as usize)
        .or_insert_with(|| (0, HeapRanges::default()));
    if lite {
        ranges.sync_from_ranges();
    } else {
        ranges.synced = false;
    }
    let spread = heap_spread();
    let all = *passes == 0 || (*passes % HEAP_ROUND == 0 && !spread);
    let mut swept = None;
    let slots = if all {
        ranges.clear();
        host.buffer_slots()
    } else if spread {
        let (part, parts) = ((*passes % HEAP_ROUND) as u32, HEAP_ROUND as u32);

        let mut slots = host.buffer_slots_of(part, parts);
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    } else {
        host.buffer_changes()
    };
    *passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return None;
        }
        let view = host.mirror(index, heap.handle(index)?, true)?;
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    crate::land::each_view(false, parts.len(), &|n| {
        let looked: Vec<_> = parts[n].iter().map(|&index| (index, look(index))).collect();
        // (After each piece while the device lives: a cheap query.)
        if alive
            && let Some(why) = crate::descriptor::host::device_removed()
            && !GONE.swap(true, Ordering::Relaxed)
        {
            let last: Vec<String> = parts[n]
                .iter()
                .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                .map(|s| s.chars().take(200).collect())
                .collect();
            tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
            crate::host::log_removal_context();
        }
        let _ = found[n].set(looked);
    });
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        if lite {
            ranges.set_tracked(index, range);
        } else {
            ranges.ranges.set(index, range);
        }
    }
    if let Some(part) = swept {
        ranges.forget_unseen(part, &slots);
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
    drop(kept);
/// (`VICTORY_HEAP_RECHECK=0`: no).
    // Memory that is not write-watched is copied whole by every refresh.
    static WHOLE: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> = std::sync::Mutex::new(None);
    let mut whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
    let whole = whole.get_or_insert_with(Default::default);
    let mut found;
/// uploaded in part, and the frames the oldest due one has waited.
        if shadow.unwatched() {
            // By the copy's number: a copy made where one let go was
            // (`shadow::let_go_idle`) has never been refreshed.
            let key = shadow.id() as usize;
            // `VICTORY_UNWATCHED_FRAMES` sets the interval (1: every frame).
            static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            let every = *EVERY.get_or_init(|| {
                std::env::var("VICTORY_UNWATCHED_FRAMES")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1)
            });
            match whole.get(&key) {
                Some(&last) if frame < last + every => continue,
                _ => {
                    whole.insert(key, frame);
                }
            }
        }
        (views, copies, bytes)
    } else {
        // Legacy full-scan rebuild over all active slots.
        let mut spans: crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = Default::default();
        let mut views = 0u32;
        for (shadow, from, to) in ranges.ranges.ranges() {
            views += 1;
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            let span = spans.entry(key).or_insert_with(|| (shadow.clone(), *from, *to));
            span.1 = span.1.min(*from);
            span.2 = span.2.max(*to);
        }
        let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
        let copies = spans.len();
        found = Vec::with_capacity(copies);
        for (shadow, from, to) in spans.values() {
            if every > 1 && shadow.unwatched() {
                let id = shadow.id();
                if let Some(&(last, low, high)) = unwatched.get(&id)
                    && frame >= last && frame - last < every && low <= *from && *to <= high
                {
                    next_unwatched.insert(id, (last, low, high));
                    continue;
                }
                next_unwatched.insert(id, (frame, *from, *to));
            }
            found.push((shadow.clone(), *from, (*to).min(*from + shadow.left(*from))));
        }
        (views, copies, bytes)
    };
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    /// Adds this list's [`State::srv_ready_seen`] to [`SRV_READY_SEEN`].
    fn count_srv_ready(&mut self) {
        for (seen, n) in SRV_READY_SEEN.iter().zip(std::mem::take(&mut self.srv_ready_seen)) {
            if n > 0 {
                seen.fetch_add(n, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        self.count_srv_ready();
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.pipeline = pipeline as usize;
        // A reset list draws every sample again, as on the console.
        self.sample_mask = None;
        self.heaps = [0; 2];
        self.graphics.clear();
        self.compute.clear();
        self.vertex = Default::default();
        self.index = IndexView::default();
        self.targets.clear();
        self.depth = 0;
        self.depth_state = 0;
        self.targets_synced = false;
        self.last_depth_state = 0;
        self.topology = 0;
        self.topology_set = false;
        self.target_handles.clear();
        self.depth_handle = 0;
        self.targets_set = false;
        self.host_targets = None;
        self.viewports.clear();
        self.scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.window = None;
        self.batch = None;
        #[cfg(feature = "diagnostics")]
        self.user.clear();
        self.ambient_tables.clear();
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.fresh_tables.clear();
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = false;
        self.recording = 0;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// `OMSetSampleMaskX(mask)`: the mask later draws are made under
    /// ([`State::pixel_mask`]).
    pub(crate) fn set_sample_mask(&mut self, mask: u64) {
        self.sample_mask = (mask != u64::MAX).then_some(mask);
    }

    /// The pixels of each 2x2 quad the sample mask keeps, as the masked
    /// pixel shaders read them (`victory_shader::emit::USER_PIXEL_MASK`):
    /// bit `i` is sample 0 of pixel `i` (16 mask bits a pixel). `None` when
    /// it keeps all four.
    fn pixel_mask(&self) -> Option<u32> {
        let mask = self.sample_mask?;
        let pixels = (0..4).fold(0, |m, i| m | (((mask >> (16 * i)) & 1) as u32) << i);
        (pixels != 0xf).then_some(pixels)
    }

    /// Whether the draw can be left out: under a sample mask that keeps no
    /// pixel the console shades nothing, and with no shader storing to
    /// buffers (vertex stores would still run there) nothing is lost.
    fn masked_out(&self) -> bool {
        self.pixel_mask() == Some(0)
            && crate::pipeline::host_pipeline(self.pipeline as This)
                .is_some_and(|p| !p.stages.iter().any(|stage| stage.translated().stores))
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets_synced = false;
        self.last_depth_state = 0;
        self.targets.clear();
        let mut views = Vec::with_capacity(handles.len());
        let mut keys = Vec::with_capacity(handles.len());
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        let now = (keys, dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key())));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"))
            && self.host_targets.as_ref() == Some(&now)
        {
            return;
        }
        self.host_targets = Some(now);
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        if views.len() <= 8 {
            let mut rtvs = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
            for (dst, &(texture, ref desc)) in rtvs.iter_mut().zip(views.iter()) {
                *dst = host.rtv(texture, desc.as_ref());
            }
            // SAFETY: an open list; the views were just made.
            unsafe {
                list.list.OMSetRenderTargets(
                    views.len() as u32,
                    (!views.is_empty()).then_some(rtvs.as_ptr()),
                    false,
                    dsv.as_ref().map(std::ptr::from_ref),
                )
            };
        } else {
            let rtvs: Vec<_> = views.iter().map(|(texture, desc)| host.rtv(*texture, desc.as_ref())).collect();
            // SAFETY: an open list; the views were just made.
            unsafe {
                list.list.OMSetRenderTargets(
                    rtvs.len() as u32,
                    (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                    false,
                    dsv.as_ref().map(std::ptr::from_ref),
                )
            };
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    /// A host compute library bound its own pipeline, root signature and heaps
    /// (frame generation runs its own passes).
    pub(crate) fn external_compute(&mut self) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
    }

    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        self.targets_ready.set(None);
        self.heap_buffers_done.set((0, 0));
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == victory_shader::emit::USER_PIXEL_MASK {
            return self.pixel_mask().unwrap_or(0xf);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == victory_shader::emit::USER_GROUPS_X {
            return self.dispatch_grid.map_or(0, |[x, _, _]| x);
        }
        if kind == victory_shader::emit::USER_GROUPS_Y {
            return self.dispatch_grid.map_or(0, |[_, y, _]| y);
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        // Under a sample mask: the pipeline whose pixel shader discards the
        // pixels it leaves out, once made (the plain one meanwhile).
        let masked = self
            .pixel_mask()
            .and_then(|_| crate::pipeline::host_pipeline_masked(self.pipeline as This));
        let Some(p) = masked.or_else(|| crate::pipeline::host_pipeline(self.pipeline as This)) else {
            return false;
        };
        if p.mesh_emu.is_some() {
            return false;
        }
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 && !self.state_cache.hit_or_set_vbs(&views[..count]) {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                Format: DXGI_FORMAT(v.format as i32),
            };
            if !self.state_cache.hit_or_set_ib(&view) {
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { l.IASetIndexBuffer(Some(&view)) };
            }
        }
        const RENDER_TARGET: u32 = 0x4;
        if self.synced_epoch != list.epoch() {
            self.targets_synced = false;
            self.last_depth_state = 0;
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
        if !self.targets_synced {
            for &t in &self.targets {
                crate::list::ensure_state(list, t as This, RENDER_TARGET);
            }
            self.targets_synced = true;
        }
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
        } else {
            if state != self.last_depth_state {
                crate::list::ensure_state(list, self.depth as This, state);
                self.last_depth_state = state;
            }
        }
        self.synced_epoch = list.epoch();
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        self.bind_grid(list, p, compute, None)
    }

    fn bind_grid(&mut self, list: &HostList, p: &HostPipeline, compute: bool, grid: Option<[u32; 3]>) -> bool {
        self.dispatch_grid = grid;
        let ok = self.bind_inner(list, p, compute);
        self.dispatch_grid = None;
        ok
    }

    fn bind_inner(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let heaps: Vec<Option<ID3D12DescriptorHeap>> = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
                .map(|h| Some(h.heap.clone()))
                .collect();
            heaps.iter().flatten().for_each(|h| list.keep(h));
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
            self.state_cache.invalidate_roots(compute);
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            #[cfg(feature = "diagnostics")]
            PED_STAGE.set(stage.shader.peds);
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let made = self.tables(
                list,
                &t.used,
                &t.host.root_indexed_views,
                &t.host.half_views,
                compute,
            );
            STORES.set(true);
            #[cfg(feature = "diagnostics")]
            PED_STAGE.set(false);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
    fn clear_window(&mut self, list: &HostList) {
        self.flush_emu_batch(list);
        self.window = None;
    }

    /// Flushes all queued Polaris batched CS->GFX emulated mesh draws:
    /// transitions their `MeshEmuBuffers::slots` from `UNORDERED_ACCESS` to
    /// `NON_PIXEL_SHADER_RESOURCE` in a single batched barrier, sets target
    /// states / topology / mesh scissor once, and replays all graphics draws
    /// back-to-back.
    pub(crate) fn flush_emu_batch(&mut self, list: &HostList) {
        if self.emu_batch.is_empty() {
            return;
        }
        let _pp_sub = crate::prep_parts::Scope::plain(crate::prep_parts::Part::SubBindStage);
        let _pp = crate::prep_parts::Scope::rec(crate::prep_parts::Part::RecMeshFallback);
        let _pp_sub = crate::prep_parts::Scope::plain(crate::prep_parts::Part::SubEmuFlush);
        let reuse = emu_arena_on() || mesh_multi_ei_on();
        let multi_ei = mesh_multi_ei_on();
        let mut batch = if reuse {
            let mut b = std::mem::take(&mut self.emu_batch_scratch);
            b.clear();
            std::mem::swap(&mut self.emu_batch, &mut b);
            b
        } else {
            std::mem::take(&mut self.emu_batch)
        };
        self.emu_packed = false;
        self.emu_packed_est = 0;
        let Some(bufs) = crate::host::host().and_then(|h| h.mesh_emu_buffers()) else {
            batch.clear();
            if reuse {
                self.emu_batch_scratch = batch;
            }
            self.emu_flat_binds.clear();
            self.emu_flat_consts.clear();
            self.emu_cs_flat_binds.clear();
            self.emu_cs_flat_consts.clear();
            return;
        };
        let l = &list.list;
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
        // Heaps first: a root signature with directly indexed heaps must be
                    } else {
                        self.state_cache.clear_root_slot(*dst_compute, param);
                        false
                    };
                    if !hit {
                        unsafe {
                            if *dst_compute {
                                l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                            } else {
                                l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                            }
                        }
                    }
                }
                BindTarget::CaptureArena => {
                    let start = self.emu_flat_consts.len() as u32;
                    self.emu_flat_consts.extend_from_slice(values);
                    self.emu_flat_binds.push(FlatGfxBind::Constants {
                        param,
                        start,
                        len: values.len() as u16,
                    });
                }
                BindTarget::CaptureCsArena => {
                    let start = self.emu_cs_flat_consts.len() as u32;
                    self.emu_cs_flat_consts.extend_from_slice(values);
                    self.emu_cs_flat_binds.push(FlatGfxBind::Constants {
                        param,
                        start,
                        len: values.len() as u16,
                    });
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
                                }
                            }
                            BindTarget::CaptureArena => {
                                self.emu_flat_binds.push(FlatGfxBind::Srv {
                                    param,
                                    gpu: m.directory,
                                });
                            }
                            BindTarget::CaptureCsArena => {
                                self.emu_cs_flat_binds.push(FlatGfxBind::Srv {
                                    param,
                                    gpu: m.directory,
                                });
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
            STORES.set(t.stores);
            #[cfg(feature = "diagnostics")]
            PED_STAGE.set(stage.shader.peds);
                                }
                            }
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                        }
                    }
                    BindTarget::CaptureArena => {
                        if srv {
                            self.emu_flat_binds.push(FlatGfxBind::Srv { param, gpu });
                        } else {
                            self.emu_flat_binds.push(FlatGfxBind::Cbv { param, gpu });
                        }
                    }
                    BindTarget::CaptureCsArena => {
                        if srv {
                            self.emu_cs_flat_binds.push(FlatGfxBind::Srv { param, gpu });
                        } else {
                            self.emu_cs_flat_binds.push(FlatGfxBind::Cbv { param, gpu });
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                            }
                        }
                        BindTarget::CaptureArena => {
                            self.emu_flat_binds.push(FlatGfxBind::Uav {
                                param,
                                gpu: m.faults,
                            });
                        }
                        BindTarget::CaptureCsArena => {
                            self.emu_cs_flat_binds.push(FlatGfxBind::Uav {
                                param,
                                gpu: m.faults,
                            });
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, self.pipeline);
                s.gpu_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find_root(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let uid = list.use_id();
        let (done_id, done_gpu) = self.heap_buffers_done.get();
        if done_id == uid && done_gpu != 0 {
            return Some(done_gpu);
        }
        let _pp_sub = crate::prep_parts::Scope::plain(crate::prep_parts::Part::SubEarlyTex);
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        self.heap_buffers_done.set((uid, gpu));
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| heap.host().map(|host| heap_buffer_pass(heap, host, frame)))
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            let found = heap_buffer_pass(heap, host, frame);
            if heap_pass_lite() {
                list.defer_refreshes(found);
            } else {
                for (shadow, from, to) in found {
                    shadow.refresh(list, from, to - from);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        self.heap_textures(list, heap, host);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// The bound heap that holds views.
    fn view_heap(&self) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
    }

    /// The title slots a draw of the title's bake can pick textures from.
    ///
    /// The bake programs (`PS_BakeDecorations_*`, `PS_DecorationBlend_*`,
    /// from their native code) name no texture in a table: the skin's own
    /// texture is the heap slot at byte 0x20 of the constants at table 1,
    /// and each decoration's textures are slots named in its record of the
    /// structured buffer at table 1 (304 bytes a record), the records from
    /// the one the constants hold at 0x78 to the one at 0x7c. So: every
    /// word of the draw's constants (root and table) and of the records of
    /// its buffers that is the number of a slot holding a texture view. The
    /// records of a buffer are those the constants' words at 0x78 and 0x7c
    /// name when they make a range of a few records inside it; else its
    /// first 64 KiB. A word that is a slot number by chance costs one look
    /// at that texture's memory (and its upload if the card's copy is not
    /// what that memory holds).
    fn bake_sources(&self, p: &HostPipeline, heap: &crate::descriptor::Heap) -> Vec<u32> {
        const MOST_BYTES: u64 = 64 << 10;
        let read = |address: u64, len: u64, words: &mut Vec<u32>| {
            let mut bytes = vec![0u8; (len.min(MOST_BYTES) as usize) & !3];
            if !bytes.is_empty() && crate::host::read_into(address as *const u8, &mut bytes) {
                words.extend(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
            }
        };
        let roots = self.roots_ref(false);
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut words = Vec::new();
        // (Vertex or mesh stage, then the pixel stage: the one that samples.)
        let last = p.stages.len().saturating_sub(1);
        for (i, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            // Constants first: they say which records the buffers' are.
            let mut range = None;
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Cbv) {
                let Some(View::Constant(address, size)) = entry(u.slot, u.table_offset_dwords) else {
                    continue;
                };
                let from = words.len();
                read(address, u64::from(size), &mut words);
                range = bake_record_range(&words[from..]).or(range);
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Constants) {
                if let Some(Root::Constants(constants)) = roots.get(usize::from(u.slot)) {
                    words.extend_from_slice(constants);
                }
            }
            // The pixel stage's buffers alone: a mesh stage's are vertices and
            // meshlets, whose small integers would name slots by the hundred.
            if i != last {
                continue;
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Srv) {
                let Some((address, len)) = entry(u.slot, u.table_offset_dwords)
                    .as_ref()
                    .and_then(crate::descriptor::host::buffer_range)
                else {
                    continue;
                };
                let stride = u64::from(u.stride);
                match range {
                    Some((first, end)) if stride > 0 && u64::from(end) * stride <= len => {
                        let at = u64::from(first) * stride;
                        read(address + at, u64::from(end - first) * stride, &mut words);
                    }
                    _ => read(address, len, &mut words),
                }
            }
        }
        // (Not a null view: slot 1 and others hold views of no resource,
        // which small numbers among the words name all the time.)
        bake_candidates(words, |w| {
            heap.handle(w).and_then(crate::descriptor::view).as_ref().is_some_and(|view| {
                crate::descriptor::host::is_texture_view(view) && !matches!(view, View::Shader(0, _))
            })
        })
    }

    /// Before a draw of the title's bake: every slot it can pick a texture
    /// from ([`State::bake_sources`]) shows that texture as title memory
    /// holds it now, whatever the pass over the queue got to. That pass
    /// serves due slots newest write first within a budget, refuses new
    /// host copies while the card has no room (and holds such slots back
    /// for about four seconds), and does not look at a slot it served
    /// before unless something told of a change: a bake that ran with one
    /// of its sources missed baked that slot's stand-in or the texture's
    /// old bytes, for good (1,025 refused ahead of a bake on an 8 GB card:
    /// a blotched face). Here a source whose host copy was not filled from
    /// the bytes its memory holds now (`crate::texture::unchanged`) is
    /// uploaded by `list`, ahead of the draw, whatever the card's room and
    /// the pass's budget, and its slot made from its present view.
    /// shortcut: with levels on demand (`crate::tiles`) a full card still
    /// gives an upload's levels no tiles; ask for them here if that is ever
    /// on by default.
    fn bring_bake_sources(&self, list: &HostList, p: &HostPipeline) {
        let Some(heap) = self.view_heap() else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        if bake_settle() {
            crate::host::settle_for_fence();
        }
        const MOST_MADE: u32 = 64;
        let mut made = 0;
        let mut n = [0u64; BAKE_SOURCE_COUNTS];
        n[0] = 1;
        for index in self.bake_sources(p, heap) {
            let Some(handle) = heap.handle(index) else { continue };
            let Some(view) = crate::descriptor::view(handle) else { continue };
            n[1] += 1;
            let mut first = 0;
            if let View::Placed(false, words, desc) = &view {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(words, first).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    // Not there (yet): what the console reads there is no
                    // texture either.
                    n[6] += 1;
                    continue;
                }
            }
            let placed = crate::descriptor::host::placed_texture(&view);
            let Some(&View::Shader(resource, _)) = placed.as_ref().or(Some(&view)) else {
                n[8] += 1;
                bake_source_failed(index, &view, "no texture could be made for it");
                continue;
            };
            let resource = resource as This;
            let had_copy = crate::resource::made_copy(resource).is_some();
            if !had_copy {
                // A target a number names by chance holds nothing yet: its
                // slot is made when something uses it.
                if !crate::resource::title_fills(resource) {
                    continue;
                }
                // Records read by guess name other characters' textures too.
                made += 1;
                if made > MOST_MADE && !crate::resource::room_lately() {
                    n[8] += 1;
                    bake_source_failed(index, &view, "too many new copies for a card without room");
                    continue;
                }
            }
            let Some(texture) = crate::resource::host_resource(resource) else {
                n[8] += 1;
                bake_source_failed(index, &view, "the host has no copy of it (refused)");
                continue;
            };
            // A view placed in the memory of a texture the host writes, in
            // another format: `readable` copies that texture's texels into
            // it on the host, no upload. And a texture the host renders to,
            // writes or copied into: its contents are the host's own. The
            // slot only has to show either.
            let alias = crate::resource::alias_of(resource).is_some();
            if alias {
                readable(list, ResourceType::Srv, &view);
            }
            if alias || !crate::texture::title_written(texture) || crate::texture::host_wrote(resource as usize) {
                if host.texture_slot_made_from(index, handle) {
                    n[2] += 1;
                } else {
                    n[5] += 1;
                    host.texture_slot_remake(index, handle);
                }
                continue;
            }
            let shown = host.texture_slot_shows(index, handle, texture);
            // (The pass may have recorded its upload in this list already.)
            let same = crate::texture::upload_listed(list, resource, first) || crate::texture::unchanged(resource, first);
            if same && shown {
                n[2] += 1;
                continue;
            }
            // Why it is not what the bake must read: the texture has no
            // host copy yet; the slot shows something else; its host copy
            // holds other bytes than its memory now.
            n[if !had_copy { 4 } else if !shown { 3 } else { 7 }] += 1;
            if !same {
                let was_staged = crate::texture::is_staged(resource);
                crate::texture::BAKING.set(true);
                readable(list, ResourceType::Srv, &view);
                crate::texture::BAKING.set(false);
                if !was_staged {
                    crate::texture::unstage(resource);
                }
                if !crate::texture::upload_listed(list, resource, first) {
                    n[8] += 1;
                    bake_source_failed(
                        index,
                        &view,
                        "no upload was recorded (no console layout, an XOR mode, or no staging buffer)",
                    );
                    continue;
                }
            }
            if !shown {
                host.texture_slot_remake(index, handle);
            }
        }
        note_bake_sources(n);
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them. A bake's
    /// own sources follow, whatever the pass did or left.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let _pp_sub = crate::prep_parts::Scope::plain(crate::prep_parts::Part::SubEarlyTex);
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0 && !bake_sources_on()) {
            return;
        }
        let bake = p.stages.iter().any(|s| bake_shader(&s.shader));
        self.early_pass(list, bake && bake_ms > 0);
        if bake && bake_sources_on() {
            self.bring_bake_sources(list, p);
        }
    }

    /// The pass of [`State::early_textures`].
    fn early_pass(&self, list: &HostList, bake: bool) {
        let (early_ms, bake_ms) = early_budgets();
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        if bake && left == 0 {
            // A bake draw with none of the frame's time left gets no pass.
            static SPENT_OUT: AtomicU64 = AtomicU64::new(0);
            let n = SPENT_OUT.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 64 || n.is_power_of_two() {
                let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
                tracing::warn!(
                    frame,
                    queued_at_the_last_pass = slots,
                    due_at_the_last_pass = due,
                    draws_so = n,
                    "a bake draw gets no texture pass: the frame's bakes have used their time (VICTORY_BAKE_TEXTURES_MS)"
                );
            }
        }
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self.view_heap() else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        if bake && !first && bake_exact() {
            let (writes, noted) = host.texture_news();
            if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                return;
            }
        }
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some(budget));
        crate::texture::BAKING.set(bake && bake_exact());
        self.heap_textures(list, heap, host);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => staging_budget_per_frame(memory.map(|[budget, ..]| budget)),
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        if room {
            host.texture_slots_room(frame);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        host.texture_slots_short(frame);
        // The slots of textures whose first level with memory (levels on
        // demand), or whose host copy for one with more levels, changed since
        // the last pass are made again from it; those whose new view's upload
        // has run are made from that.
        host.texture_views_remade();
        host.texture_slots_flip();
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        let baking = crate::texture::BAKING.get();
        let (mut due, census) = host.texture_slots_due(frame, if baking { 1 << 16 } else { 4096 });
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            let known: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _) = host.texture_slots_due(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|(index, _)| !known.contains(index)));
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let (per_frame, span) = if catchup && on_time >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        let began = std::time::Instant::now();
        BAKE_SERVED.store(0, Ordering::Relaxed);
        let mut served = true;
        // For the line of a bake's pass that left slots (below): how many
        // were due, how many it did not reach, and which bound ended it.
        let all = due.len();
        let uploaded_before = HEAP_TEXTURES.load(Ordering::Relaxed);
        let mut left = (0, "");
        for (at, (index, write)) in due.into_iter().enumerate() {
            let out_of_bytes = SPENT.load(Ordering::Relaxed) >= bytes_at_most;
            if out_of_bytes || began.elapsed() > span {
                served = false;
                left = (all - at, if out_of_bytes { "bytes" } else { "time" });
                break;
            }
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            if let Some((at, len, print, looks, uploaded)) = host.texture_slot_checked(index) {
                if crate::texture::fingerprint(at, len) == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                        Some(wait) => {
                            host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks + 1, uploaded)
                        }
                        None => host.texture_slot_done(index, write, None),
                    }
                    continue;
                }
                if recheck_soon() {
                    again_in = 1;
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            if let Some(View::Placed(false, resource, desc)) = heap.handle(index).and_then(crate::descriptor::view) {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(&desc);
                let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                if mapped < len {
                    if mapped <= host.texture_slot_mapped(index) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            // Its host copy was let go to be made again in another block
            // (`crate::resource::compact`, `VICTORY_TEXTURE_COMPACT=1`).
            let moved = host.texture_slot_moved(index);
            if !room {
                let has_its_texture = moved
                    || reupload_when_full()
                        && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
                if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let shows_other = !baking
                && (moved
                    || crate::resource::held_only()
                        && heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle)));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let safe_show = crate::resource::safe_texture_show();
            let late = !shows_other
                && !baking
                && (crate::descriptor::host::show_after() || safe_show)
                && heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle));
            let view = heap.handle(index).and_then(|handle| {
                if shows_other || late { crate::descriptor::view(handle) } else { host.mirror(index, handle, true) }
            });
            let at_once = || {
                if late && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once();
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let texture = crate::resource::host_resource(resource);
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                at_once();
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let same = !tabled && crate::texture::unchanged(resource, first);
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if shows_other && let Some(handle) = heap.handle(index) {
                    if moved {
                        host.texture_slot_flip(list, index, handle);
                        host.texture_slot_moved_done(index);
                    } else {
                        let _ = host.mirror(index, handle, true);
                    }
                }
                // Its bytes are in, or on the way there in a list before.
                let pending = crate::resource::texture_upload_pending_after(resource);
                let wait_upload = pending.is_some()
                    || (!safe_show && texture.is_some_and(crate::pool::fresh));
                if late && wait_upload && !crate::texture::ahead::there(resource) {
                    if let Some(handle) = heap.handle(index) {
                        if let Some(after) = pending.filter(|&a| a != u64::MAX) {
                            host.texture_slot_show_after_submission(after, index, handle);
                        } else {
                            host.texture_slot_show_after(list, index, handle);
                        }
                    }
                } else {
                    at_once();
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                match memory {
                    Some((at, len)) => {
                        let print = crate::texture::fingerprint(at, len);
                        host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
                    }
                    None => host.texture_slot_done(index, write, again),
                }
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                if let Some(handle) = heap.handle(index) {
                    host.texture_slot_show_ahead(job, index, handle);
                }
                if let Taken::New(job) = ahead {
                    crate::texture::ahead::send(job);
                }
            }
            let late = late && ahead.is_none();
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                readable(list, sampled.kind, view);
                crate::texture::PICKING.set(None);
            }
            if shows_other && let Some(handle) = heap.handle(index) {
                host.texture_slot_flip(list, index, handle);
                if moved {
                    host.texture_slot_moved_done(index);
                }
            }
            if late && let Some(handle) = heap.handle(index) {
                host.texture_slot_show_after(list, index, handle);
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return;
            }
            let (bytes, whole) = crate::texture::staged(resource, there.is_none()).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let print = crate::texture::fingerprint(at, len);
                    host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
                }
                None => host.texture_slot_done(index, write, again),
            }
        }
        if baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        // What a bake samples and does not find is baked wrong for the run
        // (blocks of noise on a character's clothes in one launch of seven):
        // the log says when its pass did not bring every due slot up to date.
        if baking && (!served || refused > 0) {
            static LEFT: AtomicU64 = AtomicU64::new(0);
            let n = LEFT.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 64 || n.is_power_of_two() {
                tracing::warn!(
                    frame,
                    due = all,
                    not_reached = left.0,
                    ended_by = left.1,
                    refused_for_room = refused,
                    uploaded = HEAP_TEXTURES.load(Ordering::Relaxed).saturating_sub(uploaded_before),
                    ms = began.elapsed().as_millis() as u64,
                    passes_so = n,
                    "the pass ahead of a bake draw left due textures as they were: the bake may sample what is not on the card"
                );
            }
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        if crate::pipeline::is_skipped(self.pipeline as This) {
            SKIPPED_BY_LIST.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            if skip_clear::on() {
                self.clear_skipped_outputs(list);
            }
            return;
        }
        if crate::pipeline::skips_rt_skin(self.pipeline as This) {
            once!("passes that only serve rays are left out (VICTORY_RT_MISS=1, builder off; VICTORY_RT_SKIN, VICTORY_RT_RESOLVE, VICTORY_ACTIVATE_RAYS =1 run them)");
            return;
        }
        if crate::pipeline::bvh_input_skipped(self.pipeline as This) {
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            SKIPPED_BUILDER.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_real_drop(self.pipeline as This, "dispatch no pipeline");
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if !self.bind_grid(list, p, true, Some([x, y, z])) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_real_drop(self.pipeline as This, "dispatch bind failed");
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
            }
        }
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        #[cfg(feature = "diagnostics")]
        list.note_after(|| format!("after {}", p.name));
        self.buffers_written();
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        // An empty dispatch wrote nothing for the stand-in to follow (trustno1 89c56d3).
        if ![x, y, z].contains(&0) {
            self.after_dispatch(list, p);
        }
    }

    /// The pass of ours that follows a dispatch of `p`, if one does
    /// (`crate::ambient`): it replaces the list's compute state.
    fn after_dispatch(&mut self, list: &HostList, p: &HostPipeline) {
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::wanted(role)
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, LAMP_TABLE, LIGHT, RADIANCE, Role, STENCIL, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let Some(heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()
        else {
            return false;
        };
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let resource = match crate::descriptor::view(table + u64::from(offset) * 4)? {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            Some((desc, heap.gpu_handle((start + offset * 4) / 32), resource))
        };
        if role == Role::Gather {
            // Each place the light from behind may be written to, once an
            // image: the program's own register there, of a format that form
            // of the light can have.
            let mut cleared = Vec::new();
            let mut recorded = false;
            for (slot, offset, register) in crate::ambient::BACKLIGHT {
                let ours = t.used.iter().any(|u| {
                    u.kind == ResourceType::Uav
                        && u.root == RootType::Table
                        && (u.slot, u.table_offset_dwords, u.lower_bound) == (slot, offset, register)
                });
                let Some((of, image, resource)) = entry(ResourceType::Uav, (slot, offset)).filter(|_| ours) else {
                    continue;
                };
                let plane = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                let Some(form) = crate::ambient::backlight_form(offset, of.Format.0).filter(|_| plane) else {
                    continue;
                };
                if cleared.contains(&resource) {
                    continue;
                }
                cleared.push(resource);
                if !crate::ambient::clear_backlight(list, image, [of.Width as u32, of.Height], form, offset) {
                    break;
                }
                recorded = true;
            }
            if !recorded {
                once!("translucent surfaces' light from behind left as it is: another image or other tables");
            }
            return recorded;
        }
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::LampShadows => LAMP_TABLE,
            Role::Gather => return false,
        };
        let image = entry(ResourceType::Uav, at);
        let depth = match role {
            Role::Resolve => entry(ResourceType::Srv, crate::ambient::depth_at()),
            Role::Radiance | Role::Air | Role::LampShadows | Role::Gather => image,
        };
        let (Some((of, image, _)), Some((seen, depth, _))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            return false;
        };
        // (R32_UINT holding R9G9B9E5, or the shadow-mask table's words;
        // R11G11B10_FLOAT.)
        let format = if matches!(role, Role::Resolve | Role::LampShadows) { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format || (seen.Width, seen.Height) != (of.Width, of.Height) || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            return false;
        }
        if role == Role::Resolve && crate::ambient::neutral_after(list, &of, image) {
            return true;
        }
        // The stencil plane, for raising only what is inside a room.
        let stencil = match role {
            Role::Resolve => entry(ResourceType::Srv, STENCIL).map(|(_, handle, _)| handle),
            _ => None,
        };
        crate::ambient::after(list, role, &Views {
            image,
            depth,
            stencil,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
        })
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        if crate::draw_map::skip_draw() {
            return;
        }
        if crate::pipeline::is_skipped(self.pipeline as This) {
            SKIPPED_BY_LIST.fetch_add(1, Ordering::Relaxed);
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
                crate::pipeline::note_real_drop(self.pipeline as This, "mesh_emu dropped");
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        let last = if per_heap { &host.buffer_frame } else { &FRAME };
        if last.swap(frame, Ordering::Relaxed) == frame {
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    // SAFETY: an open list with everything set.
                    let q = crate::draw_map::query_begin(&list.list);
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
                        list.note_after(|| format!("after {}", p.name));
                    }
                    self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    if crate::draw_map::is_recording() {
                        self.record_draw_map(
                            "mesh",
                            crate::pipeline::host_pipeline(self.pipeline as This),
                            u64::from(x.min(65_535)),
                            0,
                            0,
                            false,
                        );
                    }
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_real_drop(self.pipeline as This, "mesh dropped");
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
        let _pp = crate::prep_parts::Scope::rec(crate::prep_parts::Part::RecMeshFallback);
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let _pp_sub = crate::prep_parts::Scope::plain(crate::prep_parts::Part::SubEarlyTex);
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0
            && p.stages.iter().any(|s| BAKE_PIXEL_SHADERS.contains(&s.shader.hash.as_str()));
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        if bake && !first && bake_exact() {
            let (writes, noted) = host.texture_news();
            if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                return;
            }
        }
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
                    self.state_cache.invalidate_roots(true);
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some((budget.0, budget.1, bake)));
        crate::texture::BAKING.set(bake && bake_exact());
        self.heap_textures(list, heap, host);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }
                self.state_cache.clear_root_slot(true, emu.cs_out_uav_param);
                self.state_cache.clear_root_slot(true, emu.cs_meta_uav_param);

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
                    self.state_cache.invalidate_roots(false);
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                self.state_cache.clear_root_slot(false, emu.vs_srv_param);
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                _ => None,
            let q = crate::draw_map::query_begin(l);
            // SAFETY: an open list with pass-through VS SRV, RT/DS states, and TRIANGLELIST topology set.
            unsafe { l.DrawInstanced(emu.max_primitives * 3, chunk, 0, 0) };
            crate::draw_map::query_end(l, q);
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        if crate::draw_map::is_recording() {
            let tris = u64::from(x) * u64::from(emu.max_primitives);
            self.record_draw_map("mesh_emu", Some(p), u64::from(x), tris, tris * 3, false);
        }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }
    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&mut self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        // SAFETY: a descriptor slot in title memory.
        let words = (u.kind == ResourceType::Srv && srv_ready()).then(|| unsafe { (handle as *const [u32; 3]).read_unaligned() });
        // The same view brought up to date in this list, and nothing written
        // or moved since: what `readable` would do is done. (A view the
        // title released since names nothing, whatever its record says.)
        if let Some(words) = words
            && let Some(known) = self.srv_ready.as_ref().map(|ready| ready[srv_slot(words)])
            && known.words == words
            && known.epoch == list.write_epoch()
            && known.tested == TESTED_DEPTH.get().0
            && crate::descriptor::is_view_live(words[1], words[2])
        {
            self.srv_ready_seen[0] += 1;
            if !host.is_quick_made(index, words) {
                host.mirror(index, handle, true);
            }
            if known.depth {
                TESTED_DEPTH.set((known.tested, true));
            }
            if known.texture {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
            return;
        }
        if let Some(view) = host.mirror(index, handle, true) {
            let tested = TESTED_DEPTH.get();
            TESTED_DEPTH.set((tested.0, false));
            readable(list, u.kind, &view);
            let depth = TESTED_DEPTH.get().1;
            TESTED_DEPTH.set((tested.0, tested.1 || depth));
            let texture = crate::descriptor::host::is_texture_view(&view);
            if let Some(words) = words {
                self.srv_ready_seen[1] += 1;
                // (The epoch as it is now: what this changed itself it need
                // not do again.)
                self.srv_ready.get_or_insert_with(|| Box::new([SrvReady::default(); 1024]))[srv_slot(words)] =
                    SrvReady { words, epoch: list.write_epoch(), tested: tested.0, depth, texture };
            }
            // Up to date by this draw: not the texture pass's to make.
            if texture {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    ///
    /// `half`: the table descriptors the shader moves sixteen bits a
    /// channel as unsigned integers (`HostShader::half_views`). A table
    /// with a 16-bit float or signed buffer view at one of them is made
    /// afresh as well, with that view in the unsigned format of the same
    /// layout (`descriptor::host::half_view`): the title's own slot keeps
    /// the title's format for the shaders that read it as floats.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        half: &[(u8, u32)],
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        let mut fresh: Few<u8, 16> = Few::default();
        for u in used.iter().filter(tables).filter(|u| u.kind == ResourceType::Cbv) {
            if !fresh.contains(&u.slot) {
                fresh.push(u.slot);
            }
        }
        // The view shown in place of the title's at dword `at` of the table
        // in root parameter `slot`, if the shader moves halves there and
        // the title's view is a 16-bit float or signed buffer view.
        let halved = |state: &Self, slot: u8, at: u32| -> Option<View> {
            if !half.contains(&(slot, at)) {
                return None;
            }
            let Some(&Root::Table(table)) = state.roots_ref(compute).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::host::half_view(&crate::descriptor::view(table + u64::from(at) * 4)?)
        };
        for &(slot, at) in half {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let Some(view) = crate::descriptor::view(table + u64::from(at) * 4) else {
                continue;
            };
            if crate::descriptor::host::half_view(&view).is_some() {
                if !fresh.contains(&slot) {
                    fresh.push(slot);
                }
            } else if let Some(format) = crate::descriptor::host::half_inexact(&view) {
                once!(
                    format,
                    "a shader moves a buffer's 16-bit channels as integers through a view whose values the console converts: they are read and written unconverted"
                );
            }
        }
        // Tables reaching past a host heap smaller than the title's (the
        // host's limit, 1,000,000 views on NVIDIA) are made afresh too: the
        // title's slots there have no host slot of their own.
        for u in used.iter().filter(tables) {
            if fresh.contains(&u.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            if index >= host.count() {
                fresh.push(u.slot);
            }
        }
        fresh.sort_unstable();
        for u in used.iter().filter(tables) {
            if !fresh.contains(&u.slot) {
                self.table_entry(list, u, compute);
            }
        }
        let mut made = Few::default();
        for &slot in fresh.iter() {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            // (Their places among `used`.)
            let mut places: Few<u16, 32> = Few::default();
            for (i, _) in used.iter().enumerate().filter(|(_, u)| tables(u) && u.slot == slot) {
                places.push(i as u16);
            }
            let entries = || places.iter().map(|&i| &used[usize::from(i)]);
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Vec<u32> = indexed
                .iter()
                .filter(|index| index.table_slot == slot)
                .map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                })
                .collect();
            // The descriptors the shader moves halves through are made too,
            // and the table reaches them: they may lie past the range starts
            // the entries give (a range of several views names only its
            // first; review on #927).
            selected.extend(
                half.iter()
                    .filter(|&&(s, _)| s == slot)
                    .map(|&(_, at)| at / 8),
            );
            selected.sort_unstable();
            selected.dedup();
            let n = entries()
                .map(|u| u.table_offset_dwords / 8)
                .chain(selected.last().copied())
                .max()
                .unwrap_or(0)
                + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let cbv_epoch = if group.has_cbv {
                if in_place_cbv { list.epoch() } else { list.title_epoch() }
            } else {
                0
            };
            // The table and what its entries hold (record words).
            let pp_hash = crate::prep_parts::start();
            let (h0, h1) = {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                    // (Another table than the same slots made for a shader
                    // that reads them in the title's formats.)
                    h.add([u32::from(half.contains(&(slot, k * 8))), 0, 0]);
                }
                h.pair()
            };
            let key = (table, n, h0);
            let ckey = (heap_ptr, n, h0, h1, cbv_epoch);
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = (used.as_ptr() as usize, used.len(), STORES.get(), TESTED_DEPTH.get().0);
            let known_hit = if content_dedup {
                if let Some((last_table_va, known)) = self.fresh_tables_content.get_mut(&ckey) {
                    TABLE_DEDUP_STATS[0].fetch_add(1, Ordering::Relaxed);
                    if *last_table_va != table {
                        *last_table_va = table;
                        if let Some(title) = heap.index(table).filter(|f| f + n <= host.count()) {
                            for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                                host.slot_tabled(title + k);
                            }
                        }
                    }
                    Some(known)
                } else {
                    None
                }
            } else {
                self.fresh_tables.get_mut(&key)
            };
            if let Some(known) = known_hit {
                let first = known.first;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && entries().all(|u| u.kind != ResourceType::Uav);
                if once
                    && known.epoch == list.write_epoch()
                    && let Some((_, depth)) = known.ready.iter().find(|(r, _)| *r == reader)
                {
                    if *depth {
                        TESTED_DEPTH.set((reader.3, true));
                    }
                    crate::prep_parts::add_tbl_count(crate::prep_parts::TBL_FRESH_HIT, 1);
                    crate::prep_parts::stop(crate::prep_parts::Part::TblHash, pp_hash);
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                for u in entries().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u.kind, &view);
                    }
                }
                for k in selected {
                    if entries().any(|u| u.table_offset_dwords / 8 == k) {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
                    let epoch = list.write_epoch();
            return;
        }
        if let Some(view) = host.mirror(index, handle, true) {
                    }
                }
                crate::prep_parts::add_tbl_count(crate::prep_parts::TBL_FRESH_HIT, 1);
                crate::prep_parts::stop(crate::prep_parts::Part::TblHash, pp_hash);
                made.push((slot, first * 32));
                continue;
            }
            if content_dedup {
                TABLE_DEDUP_STATS[1].fetch_add(1, Ordering::Relaxed);
            }
            crate::prep_parts::add_tbl_count(crate::prep_parts::TBL_FRESH_MISS, 1);
            crate::prep_parts::stop(crate::prep_parts::Part::TblHash, pp_hash);
            let pp_alloc = crate::prep_parts::start();
            let Some(first) = host.dynamic(n) else {
                crate::prep_parts::stop(crate::prep_parts::Part::TblAlloc, pp_alloc);
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            if content_dedup {
                self.fresh_tables_content
                    .insert(ckey, (table, FreshTable { first, epoch: 0, ready: Vec::new() }));
            } else {
                self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
            }
            self.dynamic.push((heap_ptr, first, n));
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                for k in (0..n).filter(|&k| n <= 64 || entries().any(|u| u.table_offset_dwords / 8 == k)) {
                    host.slot_tabled(title + k);
                }
            }
            crate::prep_parts::stop(crate::prep_parts::Part::TblAlloc, pp_alloc);
            crate::prep_parts::add_tbl_count(crate::prep_parts::TBL_SLOTS, u64::from(n));
            let list_views = crate::descriptor::host::list_views();
            let cbv_dedup = crate::descriptor::host::cbv_dedup_on();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            let batch_copies = (list_views && crate::descriptor::host::desc_copy_batch_on()) || cbv_dedup;
            let mut copy_batch = crate::descriptor::host::DescCopyBatch::default();
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let pp_slot = crate::prep_parts::start();
                // A view this list has made before: its descriptor copied,
                // and nothing more if nothing changed in the list since.
                if list_views
                    && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
                    && let Some((mut listed, cache_hit)) = host.make_listed(
                        recording,
                        words,
                        index,
                        batch_copies.then_some(&mut copy_batch),
                    )
                {
                    let kind = entries()
                        .find(|u| u.table_offset_dwords / 8 == k)
                        .map(|u| u.kind)
                        .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
                    let was = (listed.ready, listed.tabled);
                    if let Some(kind) = kind {
                        let tested = TESTED_DEPTH.get();
                        if kind == ResourceType::Srv && listed.ready.0 == list.write_epoch() && listed.ready.1 == tested.0 {
                fresh.push(u.slot);
                                TESTED_DEPTH.set((tested.0, true));
                            }
                        } else if let Some(view) = crate::descriptor::host::listed_view(recording, words) {
                            TESTED_DEPTH.set((tested.0, false));
                            readable(list, kind, &view);
                            let depth = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((tested.0, tested.1 || depth));
                            if kind == ResourceType::Srv {
                                listed.ready = (list.write_epoch(), tested.0, depth);
                            }
                        }
                    }
                    if let Some(title) = title_first
                        && listed.texture
                        && listed.tabled != Some((recording, title + k, kind.is_some()))
                    {
                        listed.tabled = Some((recording, title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                    if was != (listed.ready, listed.tabled) {
                        crate::descriptor::host::note_listed(recording, words, listed);
                    }
                    if cache_hit {
                        crate::prep_parts::add_tbl_count(crate::prep_parts::TBL_LISTED_HIT, 1);
                        crate::prep_parts::stop(crate::prep_parts::Part::TblListedHit, pp_slot);
                    } else {
                        crate::prep_parts::add_tbl_count(crate::prep_parts::TBL_LISTED_MISS, 1);
                        crate::prep_parts::stop(crate::prep_parts::Part::TblListedMiss, pp_slot);
                    }
                    continue;
                }
                let used = entries().find(|u| u.table_offset_dwords / 8 == k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        if !handled && cbv_dedup {
                            let epoch = if in_place_cbv { list.epoch() } else { list.title_epoch() };
                            if let Some(primary) = host.try_listed_constant(
                                recording,
                                epoch,
                                heap_ptr,
                                address,
                                size,
                                index,
                                Some(&mut copy_batch),
                            ) {
                                list.defer_constant_alias((heap_ptr, primary), (heap_ptr, index));
                                CBV_DEDUP_STATS[0].fetch_add(1, Ordering::Relaxed);
                                CBV_DEDUP_STATS[2].fetch_add(u64::from(size), Ordering::Relaxed);
                            } else if let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) {
                                let slot = (heap_ptr, index);
                                list.defer_constants(to, address as *const u8, size as usize, slot);
                                host.constant_at_listed(
                                    recording,
                                    epoch,
                                    heap_ptr,
                                    address,
                                    size,
                                    index,
                                    &buffer,
                                    gpu,
                                    Some(&mut copy_batch),
                                );
                                CBV_DEDUP_STATS[1].fetch_add(1, Ordering::Relaxed);
                            } else {
                                host.make_null(index);
                            }
                            handled = true;
                        }
                        if !handled {
                            if let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) {
                                let slot = (heap_ptr, index);
                                list.defer_constants(to, address as *const u8, size as usize, slot);
                                host.constant_at(index, &buffer, gpu, size);
                            } else {
                                host.make_null(index);
                            }
                        }
                        crate::prep_parts::stop(crate::prep_parts::Part::TblCbv, pp_slot);
                    }
                    Some(view) => {
                        match halved(self, slot, k * 8) {
                            Some(shown) => host.make_at(index, &shown),
                            None => host.make_at(index, &view),
                        }
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            readable(list, kind, &view);
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                        crate::prep_parts::stop(crate::prep_parts::Part::TblMakeAt, pp_slot);
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                        crate::prep_parts::stop(crate::prep_parts::Part::TblMakeAt, pp_slot);
                    }
                }
            }
            let pp_flush = crate::prep_parts::start();
            copy_batch.flush();
            crate::prep_parts::stop(crate::prep_parts::Part::TblCopyFlush, pp_flush);
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    // shortcut: not called, so ML frame generation (FSR 4) gets no camera; wire it when a card that has it is at hand.
    #[allow(dead_code)]
    fn record_framegen_camera(&self, list: &HostList, pipeline: &HostPipeline) {
        if !crate::framegen::ml_enabled() {
            return;
        }
        // The confirmed 1.0.2.1 velocity pass, identified by both shaders.
        if !pipeline.stages.iter().any(|s| s.shader.hash == "4adcfeaa24ae6450")
            || !pipeline.stages.iter().any(|s| s.shader.hash == "9ab96b7a002d6ac8")
        {
            return;
        }
        let Some(Root::Table(table)) = self.roots_ref(false).get(1) else { return };
        let Some(handle) = table.checked_add(8 * 4) else { return };
        let Some(View::Constant(address, size)) = crate::descriptor::view(handle) else { return };
        let Some(viewport) = self.viewports.first() else { return };
        crate::framegen::camera::record(list, address, size, [viewport.Width, viewport.Height]);
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        if self.masked_out() {
            return;
        }
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            let q = crate::draw_map::query_begin(&list.list);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
            DRAWN.fetch_add(1, Ordering::Relaxed);
            if crate::draw_map::is_recording() {
                let verts = u64::from(count) * u64::from(instances);
                self.record_draw_map(
                    "draw",
                    crate::pipeline::host_pipeline(self.pipeline as This),
                    0,
                    verts / 3,
                    verts,
                    false,
                );
            }
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_real_drop(self.pipeline as This, "draw dropped");
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
            self.state_cache.invalidate_vbs();
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        if self.masked_out() {
            return;
        }
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            let q = crate::draw_map::query_begin(&list.list);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
            DRAWN.fetch_add(1, Ordering::Relaxed);
            if crate::draw_map::is_recording() {
                let verts = u64::from(indices) * u64::from(instances);
                self.record_draw_map(
                    "indexed",
                    crate::pipeline::host_pipeline(self.pipeline as This),
                    0,
                    verts / 3,
                    verts,
                    false,
                );
            }
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_real_drop(self.pipeline as This, "draw_indexed dropped");
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    #[inline(never)]
    fn record_draw_map(
        &self,
        kind: &'static str,
        p: Option<&HostPipeline>,
        dispatches: u64,
        tris: u64,
        verts: u64,
        indirect_counted: bool,
    ) {
        crate::draw_map::record(
            kind,
            &self.targets,
            self.depth,
            self.depth_state == DEPTH_READ,
            &self.viewports,
            p,
            self.pipeline,
            dispatches,
            tris,
            verts,
            indirect_counted,
        );
    }
}

impl State {
    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        match &mut self.batch {
            Some(batch) if batches() == 2 => batch.wrote = true,
            batch => *batch = None,
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, p: Option<&HostPipeline>) {
        list.mark_gpu_work();
        if p.is_none_or(|p| {
            p.stages.iter().any(|stage| stage.translated().stores)
                || p.mesh_emu.as_ref().is_some_and(|e| e.cs_stage.translated().stores)
        }) {
            list.mark_uav_dirty();
            self.batch = None;
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.batch = None;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        self.targets_synced = false;
        self.last_depth_state = 0;
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]). `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        (kind, last): (u32, u32),
    ) -> Option<(ID3D12Resource, u64)> {
        let _pp_sub = crate::prep_parts::Scope::plain(crate::prep_parts::Part::SubEmuClamp);
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place_emu(id, offset, kind, last)
        {
            return Some((b.scratch.clone(), at));
        }
        self.batch = None;
        let opened = list.shader_write_mark();
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = table.place_emu(id, offset, kind, last)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false, opened });
        Some((scratch, at))
    }

    /// Places a `MESH_PACKED_KIND` (GPU bump-allocated) job into the current
    /// extended 8-source batch or opens a new one (`VICTORY_MESH_PACKED=1`).
    fn batched_mesh_packed(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        scratch_gpu: u64,
        scratch_bytes: u64,
        vertices: u16,
        group_blocks: u16,
    ) -> Option<(ID3D12Resource, u64, u64)> {
        let _pp_sub = crate::prep_parts::Scope::plain(crate::prep_parts::Part::SubEmuClamp);
        const BATCH_USE: usize = usize::MAX - 0x78;
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        self.synced();
        let wave_reset = self.emu_batch.is_empty() || !self.emu_packed;
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && b.table.is_extended()
        {
            b.table.set_mesh_scratch(scratch_gpu, scratch_bytes);
            if let Some(at) = b.table.place_mesh_packed(id, offset, vertices, group_blocks, wave_reset) {
                return Some((b.scratch.clone(), at, b.table.limit()));
            }
        }
        self.batch = None;
        // Opening a new clamp batch resets the GPU bump cursor on the next wave,
        // so flush any pending packed wave first so its GFX draws finish reading.
        self.flush_emu_batch(list);
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        if !table.is_extended() {
            return None;
        }
        table.set_mesh_scratch(scratch_gpu, scratch_bytes);
        let at = table.place_mesh_packed(id, offset, vertices, group_blocks, true)?;
        let limit = table.limit();
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at, limit))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        use crate::list::{Unrun, unrun};
        // Skip before the argument clamp can mutate the indirect buffer.
        if crate::pipeline::is_skipped(self.pipeline as This) {
            SKIPPED_BY_LIST.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return true;
        }
        if crate::pipeline::skips_rt_skin(self.pipeline as This) {
            return unrun(kind, Unrun::RtSkin);
        }
        if crate::pipeline::bvh_input_skipped(self.pipeline as This) {
            return unrun(kind, Unrun::BvhInput);
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return unrun(kind, Unrun::Builder);
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        // The skip test (`crate::draw_map::skip_draw`): draws only.
        if kind != DISPATCH && crate::draw_map::skip_draw() {
            return true;
        }
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            crate::pipeline::note_real_drop(self.pipeline as This, "indirect no pipeline");
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return unrun(kind, Unrun::NoPipeline);
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return unrun(kind, Unrun::Mismatch);
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return unrun(kind, Unrun::Arguments);
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return unrun(kind, Unrun::Count);
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return unrun(kind, Unrun::NoSignature);
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return unrun(kind, Unrun::MeshOff);
        }
        // Renderer port 1: arguments (or their count) in the title's memory
        // read in place ([`in_place_order`]): clamped alone, right before
        // their execution, after a wait for every earlier shader write.
        let in_place = args.in_place() || counter.as_ref().is_some_and(|(s, _)| s.in_place());
        if in_place {
            in_place_indirect(arguments, kind);
        }
        let ordered = in_place && in_place_order();
        // Alone (`VICTORY_PORT_CONSTANTS_ORDER_ALONE=1`): no batch at all.
        // Else a batch that a shader writing buffers was recorded after is
        // not used: a new one is opened here, after it (what
        // `VICTORY_INDIRECT_BATCH=1` does for every batch).
        let alone = ordered && in_place_alone();
        if ordered {
            if alone || self.batch.as_ref().is_some_and(|b| b.wrote) {
                self.batch = None;
            }
            self.window = None;
        }
        // Arguments shaders of this list were declared to write after the
        // open batch or window was clamped: neither is used, the record is
        // clamped here, after those writes ([`in_order`]).
        let late = in_order() && {
            let since = |opened: u64| list.shader_written_since(arguments, len, opened);
            self.batch.as_ref().is_some_and(|b| since(b.opened)) || self.window.as_ref().is_some_and(|w| since(w.opened))
        };
        if late {
            self.batch = None;
            self.window = None;
        }
        in_order_note(late);
        // The record as it is (`trusts_records`).
        let trusted = trusts_records() && max == 1 && count.is_none();
        // One record without a count: clamped in a batch (`batches`).
        // Emulated mesh draws too ([`mesh_batches`]): a clamp of their own was
        // a dispatch between two full waits, and ended the CS->GFX ring's
        // batch before it was full.
        let in_batch = !alone && batches() > 0 && max == 1 && count.is_none();
        let stores_early = p.stages.iter().any(|stage| stage.translated().stores)
            || p.mesh_emu.as_ref().is_some_and(|e| e.cs_stage.translated().stores);
        if crate::indirect::batch::mesh_packed_on()
            && in_batch
            && mesh_batches()
            && !stores_early
            && let Some((bufs, capacity, verts)) = emu_single_info
            && let Some(emu) = &p.mesh_emu
            && let Some(vertices) = u16::try_from(verts).ok().filter(|&v| v > 0)
            && let Some(group_blocks) = u16::try_from(u64::from(emu.group_stride_bytes).div_ceil(256)).ok().filter(|&b| b > 0)
            && let (Some(p_disp_sig), Some(p_draw_sig)) = (
                packed_dispatch_signature(&emu.cs_root, emu.cs_out_uav_param),
                packed_draw_signature(&p.root, emu.vs_srv_param),
            )
        {
            let est = (u64::from(emu.group_stride_bytes) * 192)
                .max(512 << 10)
                .min(bufs.out_size);
            if !self.emu_batch.is_empty()
                && (!self.emu_packed || self.emu_batch.len() >= 192 || self.emu_packed_est + est > bufs.out_size)
            {
                self.flush_emu_batch(list);
            }
            self.window = None;
            args.refresh(list, arguments, len);
            if let Some((bounded, at, bounded_limit)) = self.batched_mesh_packed(
                list,
                &args,
                arguments,
                bufs.out_gpu,
                bufs.out_size,
                vertices,
                group_blocks,
            ) {
                let multi_ei = mesh_multi_ei_on();
                if self.emu_batch.is_empty() {
                    list.emu_slot_to_uav(0, bufs);
                    self.emu_packed = true;
                    self.emu_packed_est = 0;
                }
                self.early_textures(list, p, false);
                if crate::host::walls_trace() {
                    self.walls_census(p, false);
                }
                let need_view_heap = !emu.cs_stage.root_uavs.is_empty()
                    || !emu.cs_stage.root_srvs.is_empty()
                    || p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty());
                self.ensure_descriptor_heaps(list, need_view_heap);
                let l = &list.list;
                let cs_root_raw = emu.cs_root.as_raw() as usize;
                let cs_pso_raw = emu.cs_pso.as_raw() as usize;
                let deferred_cs = if multi_ei {
                    let cs_b_start = self.emu_cs_flat_binds.len() as u32;
                    let cs_c_start = self.emu_cs_flat_consts.len();
                    if !self.bind_stage(list, &emu.cs_stage, false, &mut BindTarget::CaptureCsArena) {
                        self.emu_cs_flat_binds.truncate(cs_b_start as usize);
                        self.emu_cs_flat_consts.truncate(cs_c_start);
                        return false;
                    }
                    let cs_b_len = (self.emu_cs_flat_binds.len() as u32 - cs_b_start) as u16;
                    let disp_sig_64 = packed_dispatch_signature_64(&emu.cs_root, emu.cs_out_uav_param);
                    Some(PendingCsDispatch {
                        cs_root: emu.cs_root.clone(),
                        cs_pso: emu.cs_pso.clone(),
                        cs_ctrl_param: emu.cs_ctrl_param,
                        cs_out_uav_param: emu.cs_out_uav_param,
                        cs_meta_uav_param: emu.cs_meta_uav_param,
                        capacity,
                        disp_sig: p_disp_sig.clone(),
                        disp_sig_64,
                        cs_offset: at,
                        cs_flat_binds: (cs_b_start, cs_b_len),
                    })
                } else {
                    // SAFETY: open list with live emulated-mesh compute pipeline and root signature.
                    unsafe {
                        if self.host_roots[1] != cs_root_raw {
                            l.SetComputeRootSignature(&emu.cs_root);
                            self.host_roots[1] = cs_root_raw;
                            self.state_cache.invalidate_roots(true);
                        }
                        if self.host_pipeline != cs_pso_raw {
                            l.SetPipelineState(&emu.cs_pso);
                            self.host_pipeline = cs_pso_raw;
                        }
                    }
                    if !self.bind_stage(list, &emu.cs_stage, false, &mut BindTarget::Immediate { dst_compute: true }) {
                        return false;
                    }
                    None
                };
                if crate::toggled!("VICTORY_MESH_BATCH_SYNC") {
                    list.twins_written();
                }
                let tested = if self.depth_state == DEPTH_READ { self.depth } else { 0 };
                TESTED_DEPTH.set((tested, false));
                let (gfx_binds, flat_binds) = if emu_arena_on() || multi_ei {
                    let b_start = self.emu_flat_binds.len() as u32;
                    let c_start = self.emu_flat_consts.len();
                    for stage in &p.stages {
                        if !self.bind_stage(list, stage, false, &mut BindTarget::CaptureArena) {
                            self.emu_flat_binds.truncate(b_start as usize);
                            self.emu_flat_consts.truncate(c_start);
                            if let Some(cs) = deferred_cs {
                                self.emu_cs_flat_binds.truncate(cs.cs_flat_binds.0 as usize);
                            }
                            return false;
                        }
                    }
                    let b_len = (self.emu_flat_binds.len() as u32 - b_start) as u16;
                    (Vec::new(), (b_start, b_len))
                } else {
                    let mut gfx_binds = Vec::with_capacity(8);
                    for stage in &p.stages {
                        if !self.bind_stage(list, stage, false, &mut BindTarget::Capture(&mut gfx_binds)) {
                            return false;
                        }
                    }
                    (gfx_binds, (0, 0))
                };
                if crate::toggled!("VICTORY_MESH_BATCH_SYNC") {
                    list.twins_written();
                }
                let depth_read = TESTED_DEPTH.get().1;
                if deferred_cs.is_none() {
                    let ctrl = [0u32, capacity, 0, 0];
                    // SAFETY: `p_disp_sig` binds `emu.cs_out_uav_param` from the bump-allocated
                    // GPU VA at `at + 0` and dispatches `(gx, gy, gz)` from `at + 8`.
                    unsafe {
                        l.SetComputeRoot32BitConstants(emu.cs_ctrl_param, 4, ctrl.as_ptr().cast(), 0);
                        l.SetComputeRootUnorderedAccessView(emu.cs_meta_uav_param, bufs.meta_gpu);
                        self.state_cache.clear_root_slot(true, emu.cs_out_uav_param);
                        self.state_cache.clear_root_slot(true, emu.cs_meta_uav_param);
                        l.ExecuteIndirect(&p_disp_sig, 1, &bounded, at, None, 0);
                    }
                }
                let draw_sig_64 = if multi_ei {
                    packed_draw_signature_64(&p.root, emu.vs_srv_param)
                } else {
                    None
                };
                #[cfg(feature = "diagnostics")]
                let note = self.op_text(format!("emulated packed mesh max {max} at {arguments:#x}"), false);
                let pso_raw = p.pso.as_raw() as usize;
                if !multi_ei || self.emu_last_bound_pso != pso_raw {
                    list.bind_pipeline(&p.name, &p.pso, &p.root);
                    self.emu_last_bound_pso = pso_raw;
                }
                let keep_key = [
                    bounded.as_raw() as usize,
                    bufs.out_buf.as_raw() as usize,
                    cs_pso_raw,
                    p_disp_sig.as_raw() as usize,
                    p_draw_sig.as_raw() as usize,
                ];
                if !multi_ei || self.emu_last_kept != keep_key {
                    list.keep_emu_mesh(
                        &bounded,
                        &bufs.out_buf,
                        &bufs.meta_buf,
                        &emu.cs_pso,
                        &emu.cs_root,
                        &p_disp_sig,
                        &p_draw_sig,
                    );
                    if let Some(ref cs) = deferred_cs
                        && let Some(ref s64) = cs.disp_sig_64
                    {
                        list.keep(s64);
                    }
                    if let Some(ref s64) = draw_sig_64 {
                        list.keep(s64);
                    }
                    self.emu_last_kept = keep_key;
                }
                let query = crate::draw_map::alloc_query();
                crate::draw_map::set_last_query(query);
                self.emu_packed_est = self.emu_packed_est.saturating_add(est);
                self.emu_batch.push(PendingEmuDraw {
                    query,
                    slot: 0,
                    packed: true,
                    cs: deferred_cs,
                    gfx_root: p.root.clone(),
                    gfx_pso: p.pso.clone(),
                    vs_srv_param: emu.vs_srv_param,
                    draw_sig: p_draw_sig,
                    draw_sig_64,
                    bounded,
                    bounded_limit,
                    draw_offset: at + crate::indirect::batch::MESH_PACKED_DRAW_OFFSET,
                    binds: gfx_binds,
                    flat_binds,
                    depth_read,
                    #[cfg(feature = "diagnostics")]
                    note,
                    #[cfg(feature = "diagnostics")]
                    pipeline_raw: self.pipeline,
                });
                if crate::toggled!("VICTORY_MESH_BATCH_SYNC") {
                    self.drew(list, Some(p));
                } else {
                    list.mark_uav_dirty();
                }
                DRAWN.fetch_add(1, Ordering::Relaxed);
                if crate::draw_map::is_recording() {
                    self.record_draw_map("ind_mesh_packed", Some(p), u64::from(max), 0, 0, false);
                }
                return true;
            }
        }
        let batch = if let Some((_, capacity, verts)) = emu_single_info {
            // A record's place in a batch is its own: its vertices are in the
            // record, in the slot that size reads.
            match crate::indirect::batch::emu(verts, capacity) {
                Some(last) if in_batch && mesh_batches() => {
                    args.refresh(list, arguments, len);
                    self.batched(list, &args, arguments, (crate::indirect::EMU_MESH_KIND, last))
                        .map(|(s, at)| (s, at, emu_draw_suboffset(verts, verts).unwrap_or(48)))
                }
                _ => None,
            }
        } else if !is_emu_mesh && in_batch {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, (kind, 0)).map(|(s, at)| (s, at, 0))
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let clamp_kind = if emu_single {
            crate::indirect::EMU_MESH_KIND
        } else {
            kind
        };
        let stores = p.stages.iter().any(|stage| stage.translated().stores)
            || p.mesh_emu
                .as_ref()
                .is_some_and(|e| e.cs_stage.translated().stores);
        let windowed = windows()
            && !trusted
            && !ordered
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        let (bounded, at) = match batch.or(hit) {
            Some(hit) => hit,
            None if trusted => {
                args.refresh(list, arguments, len);
                (args.buffer.clone(), offset)
            }
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                let opened = list.shader_write_mark();
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
            return false;
        }
        if crate::pipeline::skips_rt_skin(self.pipeline as This) {
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return unrun(kind, Unrun::Unbounded);
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                    opened,
                });
                (bounded, 0)
            }
        };
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

                    if self.emu_packed || self.emu_batch.len() >= batch_limit {
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
                            self.state_cache.invalidate_roots(true);
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
                    if crate::toggled!("VICTORY_MESH_BATCH_SYNC") {
                        list.twins_written();
                    }
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                    let (gfx_binds, flat_binds) = if emu_arena_on() {
                        let b_start = self.emu_flat_binds.len() as u32;
                        let c_start = self.emu_flat_consts.len();
                        for stage in &p.stages {
                            if !self.bind_stage(list, stage, false, &mut BindTarget::CaptureArena) {
                                self.emu_flat_binds.truncate(b_start as usize);
                                self.emu_flat_consts.truncate(c_start);
                                return false;
                            }
                continue;
                        let b_len = (self.emu_flat_binds.len() as u32 - b_start) as u16;
                        (Vec::new(), (b_start, b_len))
                    } else {
                        let mut gfx_binds = Vec::with_capacity(8);
                        for stage in &p.stages {
                            if !self.bind_stage(
                                list,
                                stage,
                                false,
                                &mut BindTarget::Capture(&mut gfx_binds),
                            ) {
                                return false;
                            }
                        }
                        (gfx_binds, (0, 0))
                    };
                    if crate::toggled!("VICTORY_MESH_BATCH_SYNC") {
                        list.twins_written();
            };
            let range = match &view {
                    let multi_ei = mesh_multi_ei_on();
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
                        if multi_ei {
                            let mut ctrl_buf = [0u32; 16];
                            ctrl_buf[..4].copy_from_slice(&ctrl);
                            if !self.state_cache.hit_or_set_root(true, emu.cs_ctrl_param, CachedRoot::Constants(ctrl_buf, 4)) {
                                l.SetComputeRoot32BitConstants(emu.cs_ctrl_param, 4, ctrl.as_ptr().cast(), 0);
                            }
                            if !self.state_cache.hit_or_set_root(true, emu.cs_out_uav_param, CachedRoot::Uav(slot_gpu)) {
                                l.SetComputeRootUnorderedAccessView(emu.cs_out_uav_param, slot_gpu);
                            }
                            if !self.state_cache.hit_or_set_root(true, emu.cs_meta_uav_param, CachedRoot::Uav(bufs.meta_gpu)) {
                                l.SetComputeRootUnorderedAccessView(emu.cs_meta_uav_param, bufs.meta_gpu);
                            }
                        } else {
                            l.SetComputeRoot32BitConstants(
                                emu.cs_ctrl_param,
                                4,
                                ctrl.as_ptr().cast(),
                                0,
                            );
                            l.SetComputeRootUnorderedAccessView(emu.cs_out_uav_param, slot_gpu);
                            l.SetComputeRootUnorderedAccessView(emu.cs_meta_uav_param, bufs.meta_gpu);
                            self.state_cache.clear_root_slot(true, emu.cs_out_uav_param);
                            self.state_cache.clear_root_slot(true, emu.cs_meta_uav_param);
                        }
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                    let pso_raw = p.pso.as_raw() as usize;
                    if !multi_ei || self.emu_last_bound_pso != pso_raw {
                        list.bind_pipeline(&p.name, &p.pso, &p.root);
                        self.emu_last_bound_pso = pso_raw;
                    }
                    let keep_key = [
                        bounded.as_raw() as usize,
                        slot_buf.as_raw() as usize,
                        cs_pso_raw,
                        dispatch_sig.as_raw() as usize,
                        draw_sig.as_raw() as usize,
                    ];
                    if !multi_ei || self.emu_last_kept != keep_key {
                        list.keep_emu_mesh(
                            &bounded,
                            slot_buf,
                            &bufs.meta_buf,
                            &emu.cs_pso,
                            &emu.cs_root,
                            &dispatch_sig,
                            &draw_sig,
                        );
                        self.emu_last_kept = keep_key;
                    }
                    let query = crate::draw_map::alloc_query();
                    crate::draw_map::set_last_query(query);
                }
                        query,
            }
                        packed: false,
                        cs: None,
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
                        draw_sig_64: None,
        if let Some(at) = material
                        bounded_limit: 0,
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
                        flat_binds,
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
                    if crate::toggled!("VICTORY_MESH_BATCH_SYNC") {
                        self.drew(list, Some(p));
                    } else {
                        list.mark_uav_dirty();
                    }
            if at + 1936 + 512 <= len {
                    if crate::draw_map::is_recording() {
                        self.record_draw_map("ind_mesh_batch", Some(p), u64::from(max), 0, 0, false);
                    }
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
                        self.state_cache.invalidate_roots(true);
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    self.state_cache.clear_root_slot(true, emu.cs_out_uav_param);
                    self.state_cache.clear_root_slot(true, emu.cs_meta_uav_param);
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
                        self.state_cache.invalidate_roots(false);
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        if crate::draw_map::skip_draw() {
            return;
        }
        if crate::pipeline::is_skipped(self.pipeline as This) {
            SKIPPED_BY_LIST.fetch_add(1, Ordering::Relaxed);
            return;
                self.state_cache.clear_root_slot(false, emu.vs_srv_param);
        }
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
            && let Some(emu) = &p.mesh_emu
                let q = crate::draw_map::query_begin(l);
                // SAFETY: open list with pass-through VS SRV, pre-clamped DrawArguments at `at + draw_sub`.
                unsafe { l.ExecuteIndirect(&draw_sig, 1, &bounded, at + draw_sub, None, 0) };
                crate::draw_map::query_end(l, q);
        {
            if !self.dispatch_emulated_mesh(list, p, emu, x) {
                DROPPED.fetch_add(1, Ordering::Relaxed);
                crate::pipeline::note_real_drop(self.pipeline as This, "mesh_emu dropped");
                #[cfg(feature = "diagnostics")]
                dropped(self.pipeline);
            }
            return;
        }
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                list.keep_emu_mesh(
                    &bounded,
                    &bufs.out_buf,
                    &bufs.meta_buf,
                    &emu.cs_pso,
                    &emu.cs_root,
                    &dispatch_sig,
                    &draw_sig,
                );
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                if crate::draw_map::is_recording() {
                    self.record_draw_map("ind_mesh_emu", Some(p), u64::from(max), 0, 0, false);
                }
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    // SAFETY: an open list with everything set.
                    let q = crate::draw_map::query_begin(&list.list);
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    crate::draw_map::query_end(&list.list, q);
                    self.drew(list, crate::pipeline::host_pipeline(self.pipeline as This));
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    if crate::draw_map::is_recording() {
                        self.record_draw_map(
                            "mesh",
                            crate::pipeline::host_pipeline(self.pipeline as This),
                            u64::from(x.min(65_535)),
                            0,
                            0,
                            false,
                        );
                    }
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_real_drop(self.pipeline as This, "mesh dropped");
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    fn dispatch_emulated_mesh(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        emu: &EmulatedMeshPipeline,
        x: u32,
    ) -> bool {
        let _pp = crate::prep_parts::Scope::rec(crate::prep_parts::Part::RecMeshFallback);
        if crate::pipeline::is_skipped(self.pipeline as This) {
            self.state_cache.invalidate_roots(true);
            return false;
        }
        if mesh_test() == 1 || !mesh_kept(self.pipeline) {
            return false;
        }
        if x == 0 {
            return true;
        }
        let Some(bufs) = crate::host::host().and_then(|h| h.mesh_emu_buffers()) else {
            return false;
        };
        let capacity = u64::from(emu.group_stride_bytes)
            .checked_div(1)
            .filter(|&s| s > 0)
            .and_then(|s| u32::try_from(bufs.out_size / s).ok())
            .unwrap_or(0)
                self.state_cache.clear_root_slot(true, emu.cs_out_uav_param);
                self.state_cache.clear_root_slot(true, emu.cs_meta_uav_param);
            .min(65535);
        if capacity == 0 {
            once!(emu.group_stride_bytes, "emulated mesh group stride exceeds scratch capacity");
            return false;
        }
        self.flush_emu_batch(list);
        list.emu_slot_to_uav(0, bufs);
        self.early_textures(list, p, false);
        if crate::host::walls_trace() {
            self.walls_census(p, false);
        }
        let need_view_heap = !emu.cs_stage.root_uavs.is_empty()
            || !emu.cs_stage.root_srvs.is_empty()
            || p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty());
        self.ensure_descriptor_heaps(list, need_view_heap);
        list.bind_pipeline(&p.name, &p.pso, &p.root);
        list.keep(&bufs.out_buf);
        list.keep(&bufs.meta_buf);
        list.keep(&emu.cs_pso);
        list.keep(&emu.cs_root);
        let l = &list.list;
        let cs_root_raw = emu.cs_root.as_raw() as usize;
        let cs_pso_raw = emu.cs_pso.as_raw() as usize;
        let gfx_root_raw = p.root.as_raw() as usize;
        let gfx_pso_raw = p.pso.as_raw() as usize;
        let needs_topo = !(self.topology_set && host_topology(self.topology) == 4);
        let mut done = 0u32;
        while done < x {
            let chunk = (x - done).min(capacity);
            let ctrl = [done, capacity, 0, 0];
            // SAFETY: an open list with live emulated-mesh compute root signature and PSO.
            unsafe {
                if self.host_roots[1] != cs_root_raw {
                    l.SetComputeRootSignature(&emu.cs_root);
                    self.host_roots[1] = cs_root_raw;
                    self.state_cache.invalidate_roots(true);
                }
                if self.host_pipeline != cs_pso_raw {
                    l.SetPipelineState(&emu.cs_pso);
                    self.host_pipeline = cs_pso_raw;
                }
            }
                    self.state_cache.invalidate_roots(false);
            if !self.bind_stage(
                list,
                &emu.cs_stage,
                false,
                &mut BindTarget::Immediate { dst_compute: true },
            ) {
                return false;
            }
            list.twins_written();
            // SAFETY: an open list, valid root parameters, and live DEFAULT-heap scratch buffer.
            unsafe {
                l.SetComputeRoot32BitConstants(emu.cs_ctrl_param, 4, ctrl.as_ptr().cast(), 0);
                l.SetComputeRootUnorderedAccessView(emu.cs_out_uav_param, bufs.out_gpu);
                l.SetComputeRootUnorderedAccessView(emu.cs_meta_uav_param, bufs.meta_gpu);
                self.state_cache.clear_root_slot(true, emu.cs_out_uav_param);
                self.state_cache.clear_root_slot(true, emu.cs_meta_uav_param);
                l.Dispatch(chunk, 1, 1);
                l.ResourceBarrier(&[transition(
                    &bufs.out_buf,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )]);
            }
            let tested = if self.depth_state == DEPTH_READ {
                self.depth
            } else {
                0
            };
            TESTED_DEPTH.set((tested, false));
            // SAFETY: an open list with live graphics root signature and PSO.
            unsafe {
                if self.host_roots[0] != gfx_root_raw {
                    l.SetGraphicsRootSignature(&p.root);
                    self.host_roots[0] = gfx_root_raw;
                    self.state_cache.invalidate_roots(false);
                }
                if self.host_pipeline != gfx_pso_raw {
                    l.SetPipelineState(&p.pso);
                    self.host_pipeline = gfx_pso_raw;
                }
            }
            for stage in &p.stages {
                self.state_cache.clear_root_slot(false, emu.vs_srv_param);
                if !self.bind_stage(
                    list,
                    stage,
                    &mut BindTarget::Immediate { dst_compute: false },
            let q = crate::draw_map::query_begin(l);
            // SAFETY: open list, pass-through VS SRV + indirect draw args + TRIANGLELIST topology set.
            unsafe { l.ExecuteIndirect(&draw_sig, 1, &bufs.meta_buf, 0, None, 0) };
            crate::draw_map::query_end(l, q);
                ) {
                    // SAFETY: keep scratch buffer in UNORDERED_ACCESS between commands.
                    unsafe {
                        l.ResourceBarrier(&[transition(
                            &bufs.out_buf,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        )]);
                    }
                    return false;
                }
            }
            list.twins_written();
            self.set_target_states(list);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("emulated mesh {chunk} (+{done})"), false));
            self.mesh_scissor(list, true);
            // SAFETY: an open list with pass-through VS SRV, RT/DS states, and TRIANGLELIST topology set.
            unsafe {
                l.SetGraphicsRootShaderResourceView(emu.vs_srv_param, bufs.out_gpu);
                self.state_cache.clear_root_slot(false, emu.vs_srv_param);
                if needs_topo {
                    l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
                }
            }
            let q = crate::draw_map::query_begin(l);
            // SAFETY: an open list with pass-through VS SRV, RT/DS states, and TRIANGLELIST topology set.
            unsafe { l.DrawInstanced(emu.max_primitives * 3, chunk, 0, 0) };
            crate::draw_map::query_end(l, q);
            if crate::draw_map::is_recording() {
                self.record_draw_map(
                    "ind_mesh_emu",
                    Some(p),
                    u64::from(max),
                    0,
                    0,
                    counter.is_some(),
                );
            }
            self.mesh_scissor(list, false);
            // SAFETY: restore scratch buffer to UNORDERED_ACCESS.
            unsafe {
                l.ResourceBarrier(&[transition(
                    &bufs.out_buf,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return unrun(kind, Unrun::Unprepared);
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        let q = if kind == DISPATCH { None } else { crate::draw_map::query_begin(&list.list) };
        // SAFETY: as above.
        unsafe {
            list.list.ExecuteIndirect(
                &signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        #[cfg(feature = "diagnostics")]
        list.note_after(|| format!("after {}", p.name));
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            list.mark_uav_dirty();
            self.buffers_written();
        } else {
            self.drew(Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            // The lamps' shadow-mask table is last written by an indirect
            // dispatch, and the final gather runs this way too (the other
            // passes follow direct ones only, as before).
            use crate::ambient::Role;
            if matches!(p.stages.first().and_then(|s| s.shader.ambient), Some(Role::LampShadows | Role::Gather)) {
                self.after_dispatch(list, p);
            }
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if crate::draw_map::is_recording() {
            let k = match kind {
                DRAW => "ind_draw",
                INDEXED => "ind_idx",
                MESH => "ind_mesh",
                _ => "ind_disp",
            };
            self.record_draw_map(k, Some(p), u64::from(max), 0, 0, counter.is_some());
        }
        true
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Bytes needed for [`victory_shader::emit::SLOT_WAVE_SCRATCH`] for a dispatch of `grid`
/// groups, capped at 256 MiB (`None` on overflow or exceeding the cap).
fn wave_scratch_bytes(grid: [u32; 3]) -> Option<u64> {
    if grid.contains(&0) {
        return Some(0);
    }
    grid.into_iter()
        .try_fold(u64::from(victory_shader::emit::WAVE_SCRATCH_BYTES), |bytes, groups| {
            bytes.checked_mul(u64::from(groups))
        })
        .filter(|&bytes| bytes <= 1 << 28)
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn wave_scratch_checks_grid_before_allocating() {
        assert_eq!(wave_scratch_bytes([2, 3, 4]), Some(24 * 512));
        assert_eq!(wave_scratch_bytes([u32::MAX, u32::MAX, 0]), Some(0));
        assert_eq!(wave_scratch_bytes([512, 1024, 1]), Some(1 << 28));
        assert_eq!(wave_scratch_bytes([513, 1024, 1]), None);
        assert_eq!(wave_scratch_bytes([u32::MAX; 3]), None);
    }

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Command signature for `VICTORY_MESH_PACKED` compute dispatch:
/// `[RootUAV(uav_param), Dispatch]` (`stride` = 20 for single, 64 for multi-draw EI).
fn packed_dispatch_signature_stride(
    root: &ID3D12RootSignature,
    uav_param: u32,
    stride: u32,
) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<(usize, u32, u32), ID3D12CommandSignature>>> =
        std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let key = (root.as_raw() as usize, uav_param, stride);
    if let Some(s) = MADE.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Some(s.clone());
    }
    let args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                UnorderedAccessView: D3D12_INDIRECT_ARGUMENT_DESC_0_4 { RootParameterIndex: uav_param },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            ..Default::default()
        },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: args.len() as u32,
        pArgumentDescs: args.as_ptr(),
        NodeMask: 0,
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
    // SAFETY: valid two-argument descriptor paired with the matching root signature.
    let res = unsafe { crate::host::host()?.device.CreateCommandSignature(&desc, root, &mut sig) };
    if let Err(e) = res {
        once!(error = %e, uav_param, stride, "packed mesh dispatch command signature refused");
        return None;
    }
    let sig = sig?;
    MADE.lock().unwrap_or_else(|e| e.into_inner()).insert(key, sig.clone());
    Some(sig)
}

fn packed_dispatch_signature(root: &ID3D12RootSignature, uav_param: u32) -> Option<ID3D12CommandSignature> {
    packed_dispatch_signature_stride(root, uav_param, 20)
}

fn packed_dispatch_signature_64(root: &ID3D12RootSignature, uav_param: u32) -> Option<ID3D12CommandSignature> {
    packed_dispatch_signature_stride(root, uav_param, crate::indirect::batch::SLOT)
}

/// Command signature for `VICTORY_MESH_PACKED` graphics draw:
/// `[RootSRV(srv_param), Draw]` (`stride` = 24 for single, 64 for multi-draw EI).
fn packed_draw_signature_stride(
    root: &ID3D12RootSignature,
    srv_param: u32,
    stride: u32,
) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<(usize, u32, u32), ID3D12CommandSignature>>> =
        std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let key = (root.as_raw() as usize, srv_param, stride);
    if let Some(s) = MADE.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Some(s.clone());
    }
    let args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                ShaderResourceView: D3D12_INDIRECT_ARGUMENT_DESC_0_3 { RootParameterIndex: srv_param },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            ..Default::default()
        },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: args.len() as u32,
        pArgumentDescs: args.as_ptr(),
        NodeMask: 0,
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
    // SAFETY: valid two-argument descriptor paired with the matching root signature.
    let res = unsafe { crate::host::host()?.device.CreateCommandSignature(&desc, root, &mut sig) };
    if let Err(e) = res {
        once!(error = %e, srv_param, stride, "packed mesh draw command signature refused");
        return None;
    }
    let sig = sig?;
    MADE.lock().unwrap_or_else(|e| e.into_inner()).insert(key, sig.clone());
    Some(sig)
}

fn packed_draw_signature(root: &ID3D12RootSignature, srv_param: u32) -> Option<ID3D12CommandSignature> {
    packed_draw_signature_stride(root, srv_param, 24)
}

fn packed_draw_signature_64(root: &ID3D12RootSignature, srv_param: u32) -> Option<ID3D12CommandSignature> {
    packed_draw_signature_stride(root, srv_param, crate::indirect::batch::SLOT)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<((usize, usize, bool, usize), bool)>,
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// Whether a draw reading a shader resource view through a table the
/// title's slots serve skips bringing it up to date when a draw before it
/// in the list did and nothing was written or moved since, as
/// [`ready_once`] for tables made afresh (`VICTORY_SRV_READY=0`: every
/// draw does; RAZDA4A-XEN 491bbc73).
fn srv_ready() -> bool {
    crate::toggled!("VICTORY_SRV_READY")
}

/// Since the last frame line, of [`srv_ready`]: views found ready, views
/// brought up to date.
pub(crate) static SRV_READY_SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

                    r[6],
                    r[8],
#[derive(Default)]
struct RecordHash(u64, u64);

impl RecordHash {
    #[inline]
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
        let second = fold(
            self.1 ^ words.rotate_left(17) ^ 0x9e37_79b9_7f4a_7c15,
            0xbf58_476d_1ce4_e5b9 ^ (u64::from(c) << 32) ^ first,
        );
        self.1 = fold(second ^ 0x94d0_49bb_1331_11eb, 0xd6e8_feb8_6659_fd93 ^ self.1.rotate_left(31)) ^ second;
    }

    #[inline]
    fn pair(&self) -> (u64, u64) {
        (self.0, self.1)
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    const UNORDERED_ACCESS: u32 = 0x8;
    // Where the title placed a texture it names by memory (logged with what
    // a character's draw reads: ops lines name such views by address).
    #[cfg(feature = "diagnostics")]
    let placed_at = match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            Some(u64::from(desc[10]) | u64::from(desc[11]) << 32)
        }
        _ => None,
    };
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(address, len, 0);
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source));
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            // Depth textures a program reads through a table (the lamps'
            // cached shadow maps that `shadowSmartBlit:CS_DepthCopy` copies
            // every frame are never written in it) are saved too.
            #[cfg(feature = "diagnostics")]
            crate::capture::note_read_depth(*resource as This);
            // What a character's G-buffer draw samples (the guard's arm
            // that shows a normal map's blue).
            #[cfg(feature = "diagnostics")]
            if PED_STAGE.get() {
                crate::capture::note_ped_read(*resource as This, placed_at);
            }
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::staging_budget_per_frame;

    /// Each pixel's sample 0 bit (16 mask bits a pixel) picks its quad bit;
    /// a mask that keeps all four pixels, or all samples, masks nothing.
    #[test]
    fn sample_mask_picks_each_pixels_sample_0() {
        let mut s = super::State::default();
        let mut pixel_mask = |mask| {
            s.set_sample_mask(mask);
            s.pixel_mask()
        };
        assert_eq!(pixel_mask(u64::MAX), None);
        assert_eq!(pixel_mask(0x0001_0001_0001_0001), None);
        assert_eq!(pixel_mask(0x0000_ffff_ffff_0000), Some(0b0110));
        assert_eq!(pixel_mask(0xffff_0000_0000_ffff), Some(0b1001));
        assert_eq!(pixel_mask(0xfffe_fffe_fffe_0001), Some(0b0001));
        assert_eq!(pixel_mask(0), Some(0));
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }

    /// The bake's decoration records: the range at byte 0x78 of its
    /// constants, only a plausible one.
    #[test]
    fn a_bakes_record_range_is_read_at_0x78() {
        use super::bake_record_range;
        let mut constants = vec![0u32; 0x80 / 4];
        assert_eq!(bake_record_range(&constants), None);
        constants[0x78 / 4] = 3;
        constants[0x7c / 4] = 7;
        assert_eq!(bake_record_range(&constants), Some((3, 7)));
        // Empty (no records), reversed, implausibly long, or not there.
        constants[0x7c / 4] = 3;
        assert_eq!(bake_record_range(&constants), Some((3, 3)));
        constants[0x7c / 4] = 2;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 257;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 256;
        assert_eq!(bake_record_range(&constants), Some((3, 259)));
        assert_eq!(bake_record_range(&constants[..0x78 / 4 + 1]), None);
    }

    /// Slot numbers among a bake's words: each once in the order they come,
    /// not 0, only those that hold a texture view, at most 1,024.
    #[test]
    fn bake_candidates_are_texture_slots_once() {
        use super::bake_candidates;
        let words = vec![12, 0, 9, 12, 0x3f80_0000, 5, 9, 7];
        assert_eq!(bake_candidates(words, |w| w < 1000 && w != 7), vec![12, 9, 5]);
        let many: Vec<u32> = (1..3000).rev().collect();
        let got = bake_candidates(many, |_| true);
        assert_eq!(got.len(), 1024);
        assert_eq!(got.first(), Some(&2999));
        assert!(bake_candidates(vec![0, 0], |_| true).is_empty());
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }

    #[cfg(windows)]
    #[test]
    fn flat_binds_eq_distinguishes_constants_and_handles() {
        use super::{FlatGfxBind, flat_binds_eq};
        let consts = [1u32, 2, 3, 1, 2, 3, 1, 2, 4];
        let a = [
            FlatGfxBind::Constants { param: 0, start: 0, len: 3 },
            FlatGfxBind::Cbv { param: 1, gpu: 0x1000 },
        ];
        let b = [
            FlatGfxBind::Constants { param: 0, start: 3, len: 3 },
            FlatGfxBind::Cbv { param: 1, gpu: 0x1000 },
        ];
        let c = [
            FlatGfxBind::Constants { param: 0, start: 6, len: 3 },
            FlatGfxBind::Cbv { param: 1, gpu: 0x1000 },
        ];
        let d = [
            FlatGfxBind::Constants { param: 0, start: 0, len: 3 },
            FlatGfxBind::Cbv { param: 1, gpu: 0x2000 },
        ];
        assert!(flat_binds_eq(&a, &consts, &b, &consts));
        assert!(!flat_binds_eq(&a, &consts, &c, &consts));
        assert!(!flat_binds_eq(&a, &consts, &d, &consts));
    }

    #[test]
    fn record_hash_pair_and_view_cache_epoch() {
        let mut h1 = RecordHash::default();
        h1.add([1, 2, 3]);
        h1.add([4, 5, 6]);
        let mut h2 = RecordHash::default();
        h2.add([1, 2, 3]);
        h2.add([4, 5, 7]);
        let mut h3 = RecordHash::default();
        h3.add([4, 5, 6]);
        h3.add([1, 2, 3]);
        assert_ne!(h1.pair().0, h1.pair().1);
        assert_ne!(h1.pair(), h2.pair());
        assert_ne!(h1.pair(), h3.pair());
        #[cfg(windows)]
        {
            let before = crate::descriptor::host::view_cache_epoch();
            crate::descriptor::host::bump_view_cache_epoch();
            assert!(crate::descriptor::host::view_cache_epoch() > before);
        }
    }
}
