//! Renderer port #1: the title's 32-bit graphics heap as the card's own
//! memory (`VICTORY_PORT_CONSTANTS`, off by default).
//!
//! What the title does (game_scarlett_master.exe, the routine at image
//! +0x1e86440, reached at its start): one `XMemVirtualAlloc` of the five
//! sizes it is given together (kind 0x42000: a reservation of 64 KiB
//! pages, flags 7: graphics memory below 4 GiB, 185 MB at 0x34310000 in
//! every run so far), split into five placeholders (`VirtualFree` with
//! `MEM_PRESERVE_PLACEHOLDER`), each turned into graphics memory of its own
//! protection (`XMemVirtualAlloc`, kind 0x20406000, flags 0x27); then ONE
//! `XMemAllocatePhysicalPages` for all their pages and five
//! `XMemMapPhysicalPages`, in order, each from the next page of that one
//! array. `xmem` makes one section of all the pages, so the whole
//! reservation is one stretch of one section: views that follow one
//! another in memory and in the section alike. The title's 174 MB buffer at
//! 0x34e10000 (where its ring of constants lies, and what the skinning
//! passes write through one view of all of it) is in it; it is never
//! tile-mapped (`CopyPageMappings` maps the GPU heap's pages, not these).
//!
//! What the layer did with it: a host copy in the card's memory, the title's
//! writes found and sent up (17 MB a frame in ~600 pieces), what shaders
//! wrote fetched back and merged, and every constant buffer read out of it
//! (~6,000 fills a frame) either waited for flights or done on the card
//! from the copy.
//!
//! What is done here instead: the stretch is mapped once more, at an
//! address of ours (a view of the same section: the same physical pages),
//! and opened as a host heap there (`OpenExistingHeapFromAddress1`); title
//! buffers and windows of title memory in it are buffers placed in that
//! heap ([`crate::shadow::Shadow`]'s in-place form): the card reads and
//! writes the title's bytes where the title wrote them. Nothing is tracked,
//! sent up, fetched back or compared for it, and no compare or hash pass
//! of ours ever runs over it (they are for copies in the card's memory:
//! one such pass over memory shared with the PC removed the device on
//! another tree). No tile mapping is ever made into this heap (that removes
//! the device).
//!
//! Why our own view: a heap opened from an address holds the pages it was
//! opened on: the title could not unmap, decommit or protect them while it
//! stands. Opened on our view, the title's own views stay free to change.
//! When the title maps other pages at such an address, what is in place
//! there is let go (`crate::inplace::title_memory_freeing`) and the region
//! forgotten; the view of ours stays (shortcut: it is never unmapped, a
//! few hundred MB of address space at most).
//!
//! What it assumes: the CPU steps of ours that read this memory at
//! submission (fills of constant buffers, the title's buffer copies done on
//! the CPU) read what the title's CPU wrote, not what a submission still in
//! the air writes there: in place nothing tells the flights' writes, so
//! nothing waits for them. The title's constants are its CPU's; how many
//! such steps there are is on the frame-rate line ([`log`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::Win32::System::Memory as mem;

use crate::inplace::{Placed, cover, stretch};

const K64: u64 = 64 << 10;

/// The ported memory lies below this: the title's graphics memory for
/// 32-bit addresses, which only that heap is.
const LOW: u64 = 1 << 32;

/// The most bytes of one region: its pages are locked into the PC's memory
/// while the heap stands.
const MOST: u64 = 512 << 20;

/// `VICTORY_PORT_ALL_HEAPS`: extends Renderer Port #1 beyond the 32-bit
/// graphics heap (`< 4 GiB`) to non-tile-mapped 64-bit section stretches
/// (zero-copy `OpenExistingHeapFromAddress1` up to `VICTORY_PORT_MAX_MB`,
/// default `1024` MiB).
/// - `0` / unset: off (default).
/// - `1`: `< 4 GiB` (all sizes) + `>= 4 GiB` loose windows and non-card buffers
///   (keeps large `>= 16 MiB` static VRAM buffers in GDDR5 on 8 GB cards).
/// - `2` / `all`: `< 4 GiB` + all `>= 4 GiB` non-tile-mapped buffers and windows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AllHeapsMode {
    Off,
    HostOnly,
    All,
}

fn all_heaps_mode() -> AllHeapsMode {
    static MODE: std::sync::OnceLock<AllHeapsMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PORT_ALL_HEAPS").ok().as_deref().map(str::trim) {
        Some("1") => AllHeapsMode::HostOnly,
        Some("2" | "all" | "ALL") => AllHeapsMode::All,
        _ => AllHeapsMode::Off,
    })
}

pub(crate) fn all_heaps() -> bool {
    all_heaps_mode() != AllHeapsMode::Off
}

pub(crate) fn all_heaps_include_big() -> bool {
    all_heaps_mode() == AllHeapsMode::All
}

fn max_total_bytes() -> u64 {
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let mb = std::env::var("VICTORY_PORT_MAX_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024)
            .max(64);
        mb.saturating_mul(1 << 20)
    })
}

/// `VICTORY_PORT_SMALL_MB=<MB>` (default `0` = off): selectively ports non-tile-mapped
/// 64-bit buffers and windows of size `<= N MiB` (integer or decimal, e.g. `1`, `4`, `0.5`)
/// in place via `OpenExistingHeapFromAddress1` (up to `VICTORY_PORT_MAX_MB`), keeping larger
/// GPU-hot buffers in GDDR5 VRAM.
fn small_max_bytes() -> u64 {
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VICTORY_PORT_SMALL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|&mb| mb.is_finite() && mb > 0.0)
            .map_or(0, |mb| (mb * (1u64 << 20) as f64) as u64)
    })
}

/// `VICTORY_PORT_REGIONS=<hex>[+<mb>],...` (default unset/off): selectively ports specific
/// census-approved title address ranges (hex start, optional `+<MB>` span; without `+<MB>`,
/// matches any buffer/window containing that start address) in place via
/// `OpenExistingHeapFromAddress1` (Windows 10 + RX 580 safe).
fn selected_regions() -> &'static [(u64, u64)] {
    static LIST: std::sync::OnceLock<Vec<(u64, u64)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let Ok(raw) = std::env::var("VICTORY_PORT_REGIONS") else {
            return Vec::new();
        };
        parse_selected_regions(&raw)
    })
}

fn parse_selected_regions(raw: &str) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for item in raw.split([',', ';']) {
        let s = item.trim();
        if s.is_empty() {
            continue;
        }
        let (addr_s, span_mb) = match s.split_once('+') {
            Some((a, b)) => {
                let Some(mb) = b.trim().trim_end_matches(['m', 'M', 'b', 'B']).parse::<u64>().ok() else {
                    continue;
                };
                if mb == 0 {
                    continue;
                }
                (a.trim(), Some(mb))
            }
            None => (s, None),
        };
        let clean = addr_s.strip_prefix("0x").or_else(|| addr_s.strip_prefix("0X")).unwrap_or(addr_s);
        let Ok(start) = u64::from_str_radix(clean, 16) else {
            continue;
        };
        let end = match span_mb {
            Some(mb) => start.saturating_add(mb.saturating_mul(1 << 20)),
            None => start.saturating_add(1),
        };
        out.push((start, end));
    }
    out
}

fn matches_selected_region(at: u64, end: u64) -> bool {
    let list = selected_regions();
    !list.is_empty() && list.iter().any(|&(lo, hi)| at < hi && end > lo)
}

fn selective_on() -> bool {
    !selected_regions().is_empty() || small_max_bytes() > 0
}

/// `VICTORY_PORT_CONSTANTS`: `1` turns renderer port #1 on (title buffers
/// and windows of title memory in the title's 32-bit graphics memory, view
/// memory that is one stretch of a section, used in place); unset or
/// anything else: off, everything as before. Also enabled automatically when
/// `VICTORY_PORT_ALL_HEAPS`, `VICTORY_PORT_REGIONS`, or `VICTORY_PORT_SMALL_MB` is set.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Read once, here: the switch of renderer port #1.
    *ON.get_or_init(|| {
        std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1")
            || all_heaps()
            || selective_on()
    })
}

/// Sorted, non-overlapping virtual address ranges touched by
/// `CopyPageMappingsBatchX` (tile-mapped GPU heaps). Never opened as a host
/// heap under `VICTORY_PORT_ALL_HEAPS` because tile mappings into an opened
/// heap remove the D3D12 device.
static TILED_RANGES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static TILED_BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn insert_tiled_range(ranges: &mut Vec<(u64, u64)>, at: u64, end: u64) {
    if at >= end {
        return;
    }
    let pos = ranges.partition_point(|r| r.1 < at);
    let mut lo = at;
    let mut hi = end;
    let mut remove_end = pos;
    while remove_end < ranges.len() && ranges[remove_end].0 <= hi {
        lo = lo.min(ranges[remove_end].0);
        hi = hi.max(ranges[remove_end].1);
        remove_end += 1;
    }
    ranges.splice(pos..remove_end, std::iter::once((lo, hi)));
}

fn overlaps_tiled(ranges: &[(u64, u64)], at: u64, end: u64) -> bool {
    if at >= end || ranges.is_empty() {
        return false;
    }
    let pos = ranges.partition_point(|r| r.1 <= at);
    pos < ranges.len() && ranges[pos].0 < end
}

/// Records `[at, at + len)` as tile-mapped so `VICTORY_PORT_ALL_HEAPS` never
/// opens a host heap over it, and immediately forgets any already-opened
/// region or placed shadow overlapping it.
pub(crate) fn note_tiled(at: u64, len: u64) {
    if len == 0 || !(all_heaps() || selective_on() || crate::copy_census::on()) {
        return;
    }
    let end = at.saturating_add(len);
    {
        let mut ranges = TILED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        insert_tiled_range(&mut ranges, at, end);
        let lo = ranges.first().map_or(0, |r| r.0);
        let hi = ranges.last().map_or(0, |r| r.1);
        TILED_BOUNDS[0].store(lo, Ordering::Relaxed);
        TILED_BOUNDS[1].store(hi, Ordering::Relaxed);
    }
    if touches(at as usize, len as usize) {
        crate::inplace::title_memory_freeing(at as usize, len as usize);
    }
}

pub(crate) fn is_tiled_range(at: u64, len: u64) -> bool {
    let Some(end) = at.checked_add(len.max(1)) else {
        return false;
    };
    is_tiled(at, end)
}

fn is_tiled(at: u64, end: u64) -> bool {
    let hi = TILED_BOUNDS[1].load(Ordering::Relaxed);
    if hi == 0 || at >= hi || end <= TILED_BOUNDS[0].load(Ordering::Relaxed) {
        return false;
    }
    let ranges = TILED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    overlaps_tiled(&ranges, at, end)
}

/// A stretch of title memory opened as a heap through a view of ours.
struct Region {
    start: u64,
    end: u64,
    heap: ID3D12Heap,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Region {}

static REGIONS: Mutex<Vec<Region>> = Mutex::new(Vec::new());

/// The lowest start and highest end of every region (both 0: none), for a
/// quick look on the paths that run thousands of times a frame.
static BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the start: regions opened, their bytes; title buffers and windows
/// placed; refused because the memory is not one stretch of a section,
/// not committed, refused by the host; regions forgotten because the title
/// mapped other pages there. Then, since the last line: fills read out of
/// ported memory on the CPU, their bytes, buffer copies on the CPU that
/// touch it, their bytes.
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// Whether `[at, at + len)` may be ported: in the title's 32-bit graphics
/// memory, or (under `VICTORY_PORT_ALL_HEAPS=1|2`, `VICTORY_PORT_REGIONS`, or
/// `VICTORY_PORT_SMALL_MB`) a non-tile-mapped range matching the policy.
pub(crate) fn wanted(at: u64, len: u64) -> bool {
    let Some(end) = at.checked_add(len) else { return false };
    if len == 0 {
        return false;
    }
    if all_heaps() {
        return !is_tiled(at, end);
    }
    let constants_on = std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1");
    if constants_on && end <= LOW {
        return true;
    }
    if selective_on() && !is_tiled(at, end) {
        if matches_selected_region(at, end) {
            return true;
        }
        let small = small_max_bytes();
        if small > 0 && len <= small {
            return true;
        }
    }
    false
}

/// Title memory `[start, start + len)` in place, if [`wanted`] and the
/// memory is one stretch of a section: a buffer placed in the region's
/// heap. `None` leaves the caller to do what it did before.
///
/// When `big` is `true` (a large `>= 16 MiB` buffer that `cards` would keep in
/// local VRAM), `< 4 GiB` ranges are still ported (32-bit constant ring), while
/// `>= 4 GiB` ranges stay in VRAM unless `VICTORY_PORT_ALL_HEAPS=2` or
/// explicitly listed in `VICTORY_PORT_REGIONS`.
pub(crate) fn place_for(start: u64, len: u64, window: bool, big: bool) -> Option<Placed> {
    if !wanted(start, len) {
        return None;
    }
    if big
        && start.saturating_add(len) > LOW
        && !all_heaps_include_big()
        && !matches_selected_region(start, start.saturating_add(len))
    {
        return None;
    }
    let host = crate::host::host()?;
    match place_in(&host.device, start, len) {
        Ok(placed) => {
            crate::inplace::counted(window, len);
            let n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 32 || n.is_power_of_two() {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    len,
                    window,
                    "renderer port 1: title memory in place, read and written by the card where the title has it"
                );
            }
            Some(placed)
        }
        Err((at, why)) => {
            let n = STATS[at].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(start = format_args!("{start:#x}"), len, window, why, "renderer port 1: title memory not in place, a copy as before");
            }
            None
        }
    }
}

/// [`place_for`]'s work: the region holding the pages of `[start, start +
/// len)`, opened if none does, and a buffer placed in it. `Err` with the
/// statistic to count and why.
pub(crate) fn place_in(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, (usize, String)> {
    let at = start & !(K64 - 1);
    let end = (start + len.max(1)).next_multiple_of(K64);
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let i = match regions.iter().position(|r| r.start <= at && end <= r.end) {
        Some(i) => i,
        None => {
            let live_bytes: u64 = regions.iter().map(|r| r.end - r.start).sum();
            let region = open_region(device, at, end, live_bytes)?;
            regions.push(region);
            let n = regions.len() - 1;
            let r = &regions[n];
            STATS[0].fetch_add(1, Ordering::Relaxed);
            STATS[1].fetch_add(r.end - r.start, Ordering::Relaxed);
            bounds(&regions);
            n
        }
    };
    let region = &regions[i];
    let buffer = crate::inplace::place(device, &region.heap, at - region.start, end - at).map_err(|e| (6, format!("no buffer placed in the region: {e}")))?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap: region.heap.clone(), gpu, bias: start - at })
}

/// Opens the stretch around `[at, end)` (64 KiB aligned) as a heap through
/// a view of ours of the same pages.
fn open_region(device: &ID3D12Device, at: u64, end: u64, live_bytes: u64) -> Result<Region, (usize, String)> {
    let Some((first, bytes, section, offset)) = stretch(at as usize, (end - at) as usize) else {
        return Err((3, format!("not one stretch of a section: {:?}", cover(at as usize, (end - at) as usize))));
    };
    // The whole stretch, kept to what may be ported: the next buffer in it
    // finds the region made.
    let (mut first, mut bytes, mut offset) = (first as u64, bytes as u64, offset);
    if !all_heaps() && first < LOW && first + bytes > LOW {
        bytes = LOW.saturating_sub(first);
    }
    let shrink_to_asked = |first: &mut u64, bytes: &mut u64, offset: &mut u64| {
        *offset += at - *first;
        *first = at;
        *bytes = end - at;
    };
    if bytes > MOST {
        // Only what was asked for.
        shrink_to_asked(&mut first, &mut bytes, &mut offset);
    }
    if all_heaps() || selective_on() {
        // In selective mode (VICTORY_PORT_REGIONS / VICTORY_PORT_SMALL_MB) without
        // ALL_HEAPS, only open the requested `[at, end)` range for `>= 4 GiB`
        // allocations (or `< 4 GiB` when VICTORY_PORT_CONSTANTS=1 is off) so
        // selecting one small/census-picked region does not lock a huge stretch.
        let constants_on = std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1");
        if selective_on() && !all_heaps() && !(constants_on && end <= LOW) && (first < at || first + bytes > end) {
            shrink_to_asked(&mut first, &mut bytes, &mut offset);
        }
        // Never open a stretch that overlaps a tile-mapped range; fall back to
        // just the requested `[at, end)` if the surrounding stretch touches one.
        if is_tiled(first, first.saturating_add(bytes)) {
            shrink_to_asked(&mut first, &mut bytes, &mut offset);
            if is_tiled(first, first.saturating_add(bytes)) {
                return Err((3, "range overlaps tile-mapped GPU memory".to_owned()));
            }
        }
        // Keep total locked RAM bounded by `VICTORY_PORT_MAX_MB` (default 1024 MiB).
        let cap = max_total_bytes();
        if live_bytes.saturating_add(bytes) > cap {
            shrink_to_asked(&mut first, &mut bytes, &mut offset);
            if live_bytes.saturating_add(bytes) > cap {
                return Err((3, format!("over VICTORY_PORT_MAX_MB ({} MB live + {} KB)", live_bytes >> 20, bytes >> 10)));
            }
        }
    }
    if bytes > MOST {
        return Err((3, format!("{bytes:#x} bytes, over the most of a region")));
    }
    if first > at || first + bytes < end || offset % K64 != 0 {
        return Err((3, format!("the stretch {first:#x}+{bytes:#x} does not hold it")));
    }
    // SAFETY: the section of a view the title has; the runtime keeps its
    // handle open while a view of it is there, and the range is inside it.
    let view = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, (offset >> 32) as u32, offset as u32, bytes as usize) }.Value as usize;
    if view == 0 {
        return Err((5, format!("no view of the stretch: {}", std::io::Error::last_os_error())));
    }
    let unmap = || {
        // SAFETY: our own view, nothing opened on it.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    };
    if !committed(view, bytes as usize) {
        unmap();
        return Err((4, "pages of the stretch are not committed".to_owned()));
    }
    match crate::inplace::open(device, crate::inplace::From::Part(view, bytes as usize)) {
        Ok(heap) => {
            tracing::info!(
                start = format_args!("{first:#x}"),
                bytes,
                section = format_args!("{section:#x}"),
                offset = format_args!("{offset:#x}"),
                view = format_args!("{view:#x}"),
                "renderer port 1: a stretch of the title's graphics memory opened as a host heap through a view of ours"
            );
            // shortcut: the view stays mapped for good (the heap holds its
            // pages while anything names it).
            Ok(Region { start: first, end: first + bytes, heap })
        }
        Err(e) => {
            unmap();
            Err((5, format!("refused by the host: {e}")))
        }
    }
}

/// Whether every page of `[at, at + len)` is committed.
fn committed(at: usize, len: usize) -> bool {
    let mut here = at;
    while here < at + len {
        // SAFETY: plain data filled in by the query.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { mem::VirtualQuery(here as *const _, &mut info, size_of_val(&info)) } == 0 || info.State != mem::MEM_COMMIT {
            return false;
        }
        here = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    }
    true
}

fn bounds(regions: &[Region]) {
    let lo = regions.iter().map(|r| r.start).min().unwrap_or(0);
    let hi = regions.iter().map(|r| r.end).max().unwrap_or(0);
    BOUNDS[0].store(lo, Ordering::Relaxed);
    BOUNDS[1].store(hi, Ordering::Relaxed);
}

/// The title maps other pages at `[at, at + len)`: the regions over it are
/// forgotten (what is placed in them is let go by the caller).
pub(crate) fn forget(at: usize, len: usize) {
    let (at, end) = (at as u64, (at as u64).saturating_add(len as u64));
    if BOUNDS[1].load(Ordering::Relaxed) <= at || BOUNDS[0].load(Ordering::Relaxed) >= end {
        return;
    }
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let before = regions.len();
    regions.retain(|r| r.end <= at || r.start >= end);
    STATS[7].fetch_add((before - regions.len()) as u64, Ordering::Relaxed);
    bounds(&regions);
}

/// Whether `[at, at + len)` touches ported memory (a quick look).
fn touches(at: usize, len: usize) -> bool {
    let hi = BOUNDS[1].load(Ordering::Relaxed);
    hi != 0 && (at as u64) < hi && (at as u64).saturating_add(len as u64) > BOUNDS[0].load(Ordering::Relaxed)
}

/// A fill of upload memory read `len` bytes at `src` on the CPU.
pub(crate) fn filled(src: usize, len: usize) {
    if touches(src, len) {
        STATS[9].fetch_add(1, Ordering::Relaxed);
        STATS[10].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// A title buffer copy was done on the CPU.
pub(crate) fn copied(dst: usize, src: usize, len: usize) {
    if touches(dst, len) || touches(src, len) {
        STATS[11].fetch_add(1, Ordering::Relaxed);
        STATS[12].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// For the frame-rate line: what is in place, and what of ours read or
/// wrote it on the CPU per frame.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let per: Vec<f64> = STATS[9..].iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let mut parts: Vec<String> = Vec::new();
    match all_heaps_mode() {
        AllHeapsMode::Off => {}
        AllHeapsMode::HostOnly => parts.push("VICTORY_PORT_ALL_HEAPS=1".to_owned()),
        AllHeapsMode::All => parts.push("VICTORY_PORT_ALL_HEAPS=2".to_owned()),
    }
    if std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1") {
        parts.push("VICTORY_PORT_CONSTANTS=1".to_owned());
    }
    if !selected_regions().is_empty() {
        parts.push(format!("VICTORY_PORT_REGIONS({})", selected_regions().len()));
    }
    let small = small_max_bytes();
    if small > 0 {
        parts.push(format!("VICTORY_PORT_SMALL_MB={:.2}", small as f64 / (1024.0 * 1024.0)));
    }
    let label = if parts.is_empty() { "VICTORY_PORT_CONSTANTS=1".to_owned() } else { parts.join("+") };
    tracing::info!(
        "renderer port 1 ({label}): {} regions of the title's graphics memory in place ({} MB), {} title buffers and windows placed in them \
         (no host copy, nothing sent up or fetched back for them); per frame on the CPU: {:.0} fills read out of them ({:.1} KB), {:.1} buffer copies \
         touching them ({:.1} KB); since the start refused: {} not one stretch of a section, {} not committed, {} by the host, {} no buffer; {} regions \
         forgotten (other pages mapped there)",
        s[0],
        s[1] >> 20,
        s[2],
        per[0],
        per[1] / 1024.0,
        per[2],
        per[3] / 1024.0,
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the title's 32-bit memory is asked for.
    #[test]
    fn only_memory_below_4_gib_is_wanted_with_the_switch() {
        // The switch is read once from the environment; tests do not set
        // it, so nothing is wanted.
        if !on() {
            assert!(!wanted(0x3431_0000, 0x1000));
        }
        let low = |at: u64, len: u64| at.checked_add(len).is_some_and(|end| end <= LOW && len > 0);
        assert!(low(0x34e1_0000, 0xae0_0000));
        assert!(!low(0xffff_0000, 0x2_0000));
        assert!(!low(0xe_1c80_0000, 0x1000));
        assert!(!low(u64::MAX, 2));
    }

    #[test]
    fn tiled_ranges_merge_and_exclude_overlaps() {
        let mut ranges = Vec::new();
        insert_tiled_range(&mut ranges, 0x2000_0000, 0x2010_0000);
        insert_tiled_range(&mut ranges, 0x2020_0000, 0x2030_0000);
        assert_eq!(ranges, vec![(0x2000_0000, 0x2010_0000), (0x2020_0000, 0x2030_0000)]);
        assert!(!overlaps_tiled(&ranges, 0x1ff0_0000, 0x2000_0000));
        assert!(overlaps_tiled(&ranges, 0x1ff0_0000, 0x2000_0001));
        assert!(!overlaps_tiled(&ranges, 0x2010_0000, 0x2020_0000));
        assert!(overlaps_tiled(&ranges, 0x2008_0000, 0x2028_0000));
        // Bridge the gap — merges into one interval.
        insert_tiled_range(&mut ranges, 0x2010_0000, 0x2020_0000);
        assert_eq!(ranges, vec![(0x2000_0000, 0x2030_0000)]);
        assert!(overlaps_tiled(&ranges, 0x2015_0000, 0x2016_0000));
    }

    #[test]
    fn selected_regions_parser_handles_hex_and_optional_mb_span() {
        let parsed = parse_selected_regions("0x34e00000+192, e1c00000, 0x200000000+64m, nope, 0x1000+0");
        assert_eq!(
            parsed,
            vec![
                (0x34e0_0000, 0x34e0_0000 + (192 << 20)),
                (0xe1c0_0000, 0xe1c0_0001),
                (0x2_0000_0000, 0x2_0000_0000 + (64 << 20)),
            ]
        );
    }

    /// A stretch of a reserved section, mapped as `xmem` maps physical
    /// pages (views of consecutive pages in turn, committed), is opened
    /// through a view of ours: the card reads the bytes the title's views
    /// show, at the buffer's offset, and its writes show in them; a second
    /// buffer in the stretch is placed in the same region.
    #[test]
    fn warp_a_stretch_of_a_reserved_section_is_used_in_place_through_a_view_of_ours() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        if windows::core::Interface::cast::<ID3D12Device13>(&device).is_err() {
            return;
        }
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section, placeholder and views made
        // here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                8 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let hole = mem::VirtualAlloc2(process, std::ptr::null(), 8 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0)
                .cast::<u8>();
            assert!(!hole.is_null());
            // Two views, pages 0..3 and 3..8 of the section, in turn.
            mem::VirtualFree(hole.cast(), 3 * K, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
            let mut views = Vec::new();
            for (page, n) in [(0usize, 3usize), (3, 5)] {
                let view = mem::MapViewOfFile3(section, process, hole.add(page * K).cast(), (page * K) as u64, n * K, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
                assert!(!mem::VirtualAlloc(view.Value, n * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
                crate::inplace::title_memory_view(view.Value as usize, n * K, section as usize, (page * K) as u64);
                views.push(view);
            }
            let base = hole as u64;
            let (start, len) = (base + K as u64 + 0x40, 5 * K as u64);
            let placed = place_in(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x40);
            let mut rig = crate::inplace::Rig::new(&device).unwrap();
            for (i, b) in std::slice::from_raw_parts_mut(start as *mut u8, len as usize).iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(got == std::slice::from_raw_parts(start as *const u8, len as usize), "the card reads the title's bytes, across both views");
            rig.store(&placed.buffer, placed.bias + 3 * K as u64, &[0x5a; 256]).unwrap();
            assert!(std::slice::from_raw_parts((start + 3 * K as u64) as *const u8, 256).iter().all(|&b| b == 0x5a), "the card's write shows in the title's view");
            // Another buffer in the same stretch: the same region.
            let regions = REGIONS.lock().unwrap().len();
            let second = place_in(&device, base + 6 * K as u64, 100).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(REGIONS.lock().unwrap().len(), regions, "one region for the stretch");
            assert_eq!(second.bias, 0);
            // The title's views may change under the heap.
            drop((placed, second));
            forget(base as usize, 8 * K);
            for view in views {
                assert!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0, "the title's own view can be unmapped");
            }
            crate::inplace::views_gone(base as usize, 8 * K);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            mem::VirtualFree(hole.add(3 * K).cast(), 0, mem::MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }
}
