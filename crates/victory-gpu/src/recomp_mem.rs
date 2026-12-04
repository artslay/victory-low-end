//! Title-driven GPU resource memory classification fed by surgical
//! recompilation of `vic_AllocResourceMemoryFromHeap0or2` (`+0x2474690`) and
//! `vic_FreeResourceMemoryFromHeap0or2` (`+0x1086b0`).
//!
//! Each Heap 0 (cached) or Heap 2 (write-combined) resource allocation tells
//! `victory-gpu` its exact `(address, len, cpu_access, heap_bits)`:
//!
//! - `cpu_access == 0`: GPU-only (optional initial `memcpy` before first use;
//!   never CPU-written afterwards and never CPU-read).
//! - `cpu_access == 1`: CPU-write only (upload/dynamic; never CPU-read).
//! - `cpu_access == 2`: CPU-read (readback ring / readback accessor).
//! - `cpu_access == 3`: CPU-read + CPU-write (e.g., water simulation textures).
//!
//! Unregistered memory (any allocation that bypassed `Heap0or2`) is treated
//! conservatively and keeps full tracking/readback.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Mutex, RwLock};

/// Active readback classification mode:
/// - `0`: off (pass-through)
/// - `1`: conservative GPU-only (`cpu_access == 0`, 4 KiB-isolated or dedicated buffer)
///        + texture readback filter (`(cpu_access & 2) == 0`)
/// - `2`: aggressive (`(cpu_access & 2) == 0` for all buffers and textures)
static MODE: AtomicU8 = AtomicU8::new(0);
static ANY: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(1);

/// Per-1-MiB VA bucket generation counters (`bucket = (addr >> 20) & 255`).
/// Unrelated `on_free` / `on_alloc` churn only bumps the 1–2 buckets touched by
/// that allocation instead of invalidating every `Shadow` and TLS cache globally.
const BUCKETS: usize = 256;
const BUCKET_SHIFT: u32 = 20;
static BUCKET_GEN: [AtomicU64; BUCKETS] = [const { AtomicU64::new(1) }; BUCKETS];
/// Per-1-MiB VA bucket count of live page-isolated `cpu_access == 0` allocations
/// whose `synced == true`. Lets `is_gpu_only_range_synced` fast-return `false`
/// in one relaxed load for buckets with no synced sub-allocations.
static SYNCED_IN_BUCKET: [AtomicU32; BUCKETS] = [const { AtomicU32::new(0) }; BUCKETS];

#[inline(always)]
fn bucket_of(addr: u64) -> usize {
    ((addr >> BUCKET_SHIFT) as usize) & (BUCKETS - 1)
}

/// Calls `f` once for every unique bucket index covered by `[start, end)`.
#[inline]
fn for_each_bucket(start: u64, end: u64, mut f: impl FnMut(usize)) {
    if start >= end {
        return;
    }
    let first = start >> BUCKET_SHIFT;
    let last = (end - 1) >> BUCKET_SHIFT;
    let count = (last - first + 1).min(BUCKETS as u64);
    for k in 0..count {
        f(((first + k) as usize) & (BUCKETS - 1));
    }
}

#[inline]
fn bump_buckets(start: u64, end: u64) {
    for_each_bucket(start, end, |b| {
        BUCKET_GEN[b].fetch_add(1, Release);
    });
}

#[inline]
fn adjust_synced_buckets(start: u64, end: u64, add: bool) {
    for_each_bucket(start, end, |b| {
        if add {
            SYNCED_IN_BUCKET[b].fetch_add(1, Release);
        } else {
            SYNCED_IN_BUCKET[b].fetch_sub(1, Release);
        }
    });
}

/// Returns a monotonic generation token covering all 1 MiB buckets of
/// `[start, start + len)` (up to 8 MiB), or `None` if wider than 8 buckets.
/// Since each bucket counter only ever increases, their wrapping sum strictly
/// changes whenever any touched bucket changes.
#[inline(always)]
pub(crate) fn range_bucket_gen(start: u64, len: u64) -> Option<u64> {
    if len == 0 {
        return None;
    }
    let end = start.checked_add(len)?;
    let b0 = start >> BUCKET_SHIFT;
    let b1 = (end - 1) >> BUCKET_SHIFT;
    let count = b1 - b0 + 1;
    if count == 1 {
        return Some(BUCKET_GEN[(b0 as usize) & (BUCKETS - 1)].load(Acquire));
    }
    if count > 8 {
        return None;
    }
    let mut sum = 0u64;
    for k in 0..count {
        sum = sum.wrapping_add(BUCKET_GEN[((b0 + k) as usize) & (BUCKETS - 1)].load(Acquire));
    }
    Some(sum)
}

/// One live title allocation in Heap 0 or Heap 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllocEntry {
    start: u64,
    end: u64,
    cpu_access: u8,
    heap_bits: u8,
    /// True once a `Shadow::update` has synced the full `[start, end)` of this
    /// `cpu_access == 0` allocation (reset on `invalidate_synced` / `on_alloc`
    /// / `on_free`). Enables sub-range refresh skipping even inside large
    /// multi-allocation Heap 0/2 buffers and windows.
    synced: bool,
}

impl AllocEntry {
    #[inline(always)]
    fn page_isolated(self) -> bool {
        (self.start & 0xfff) == 0 && (self.end & 0xfff) == 0
    }

    #[inline(always)]
    fn eligible_no_readback(self, mode: u8, dedicated_buf: bool, buf_start: u64, buf_len: u64) -> bool {
        if (self.cpu_access & 2) != 0 {
            // Explicitly CPU-readable: NEVER skip readback!
            return false;
        }
        match mode {
            1 => {
                self.cpu_access == 0
                    && (self.page_isolated()
                        || (dedicated_buf
                            && self.start <= buf_start
                            && buf_start.checked_add(buf_len).is_some_and(|e| self.end >= e)))
            }
            2 => true,
            _ => false,
        }
    }
}

static ALLOCS: RwLock<BTreeMap<u64, AllocEntry>> = RwLock::new(BTreeMap::new());

/// Live allocation counts and bytes by `cpu_access` (`0..4`).
static LIVE_COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static LIVE_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Per-5s delta counters (swapped to 0 on log):
/// - `[0]`: buffer `gpu_writes` fully skipped (calls)
/// - `[1]`: buffer `gpu_writes` skipped bytes
/// - `[2]`: buffer `gpu_writes` kept (calls)
/// - `[3]`: buffer `gpu_writes` kept because `cpu_access & 2 != 0` (calls)
/// - `[4]`: buffer `gpu_writes` kept because unaligned/cpu_write in mode 1 (calls)
/// - `[5]`: buffer `gpu_writes` partial sub-range splits (calls)
/// - `[6]`: dedicated `cpu_access == 0` post-init `Shadow::update` skipped (calls)
/// - `[7]`: `texback::wanted` skipped (explicit `cpu_access & 2 == 0`)
/// - `[8]`: `texback::wanted` kept (`cpu_access & 2 != 0`)
/// - `[9]`: `texback::wanted` kept (unregistered)
/// - `[10]`: `picked::declare` shadows skipped
/// - `[11]`: sub-range `cpu_access == 0` post-init refreshes skipped
static PERIOD: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// Periodic 5-second log callbacks registered by `apps/victory` (e.g.
/// `victory_loader::recomp::log_periodic`).
static PERIODIC_LOGS: Mutex<Vec<fn(f64)>> = Mutex::new(Vec::new());

/// Sets the active classification mode (`0` = off, `1` = conservative, `2` = aggressive).
pub fn set_mode(mode: u8) {
    MODE.store(mode.min(2), Release);
    GENERATION.fetch_add(1, Release);
    for b in &BUCKET_GEN {
        b.fetch_add(1, Release);
    }
}

/// Returns the active classification mode.
#[inline(always)]
pub fn mode() -> u8 {
    MODE.load(Relaxed)
}

/// Registers a callback invoked every 5 seconds on `victory-gpu`'s meter thread
/// with the number of frames elapsed in that window.
pub fn register_periodic_log(cb: fn(f64)) {
    PERIODIC_LOGS.lock().unwrap_or_else(|e| e.into_inner()).push(cb);
}

// ---------------------------------------------------------------------------
// Thread-local 8-slot direct cache (zero locks on hot gpu_writes/update paths).

#[derive(Clone, Copy)]
struct Cached {
    start: u64,
    end: u64,
    cpu_access: u8,
    heap_bits: u8,
    synced: bool,
    valid: bool,
}

impl Cached {
    const EMPTY: Self = Self { start: 0, end: 0, cpu_access: 0, heap_bits: 0, synced: false, valid: false };
}

#[derive(Clone, Copy)]
struct LocalCache {
    epoch: u64,
    next: usize,
    entries: [Cached; 8],
}

impl LocalCache {
    const EMPTY: Self = Self { epoch: 0, next: 0, entries: [Cached::EMPTY; 8] };
}

thread_local! {
    static CACHE: Cell<LocalCache> = const { Cell::new(LocalCache::EMPTY) };
}

#[inline(always)]
fn cache_lookup(addr: u64, end: u64, epoch: u64) -> Option<AllocEntry> {
    CACHE
        .try_with(|cell| {
            let c = cell.get();
            if c.epoch != epoch {
                return None;
            }
            for e in c.entries {
                if e.valid && e.start <= addr && end <= e.end {
                    return Some(AllocEntry {
                        start: e.start,
                        end: e.end,
                        cpu_access: e.cpu_access,
                        heap_bits: e.heap_bits,
                        synced: e.synced,
                    });
                }
            }
            None
        })
        .ok()
        .flatten()
}

#[inline(always)]
fn cache_insert(entry: AllocEntry, epoch: u64) {
    let _ = CACHE.try_with(|cell| {
        let mut c = cell.get();
        if c.epoch != epoch {
            c = LocalCache { epoch, next: 0, entries: [Cached::EMPTY; 8] };
        }
        let slot = c.next & 7;
        c.entries[slot] = Cached {
            start: entry.start,
            end: entry.end,
            cpu_access: entry.cpu_access,
            heap_bits: entry.heap_bits,
            synced: entry.synced,
            valid: true,
        };
        c.next = (slot + 1) & 7;
        cell.set(c);
    });
}

// ---------------------------------------------------------------------------
// Allocation / free registration callbacks (called from recomp/mem.rs).

/// Records a Heap 0/2 resource allocation `[addr, addr + len)` with its title
/// `cpu_access` (`0..=3`) and `heap_bits`.
///
/// Self-healing: removes any stale overlapping ranges first (in case an
/// allocation was reclaimed outside `vic_FreeResourceMemoryFromHeap0or2`).
pub extern "system" fn on_alloc(addr: u64, len: u64, cpu_access: u8, heap_bits: u8) {
    if addr == 0 || len == 0 {
        return;
    }
    let Some(end) = addr.checked_add(len) else {
        return;
    };
    let access = cpu_access & 3;
    let entry = AllocEntry { start: addr, end, cpu_access: access, heap_bits, synced: false };

    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    let mut removed_any = false;

    // Remove any entry whose start < end and whose end > addr.
    let mut stale = Vec::new();
    if let Some((&prev_k, &prev_v)) = map.range(..addr).next_back()
        && prev_v.end > addr
    {
        stale.push(prev_k);
    }
    for (&k, _) in map.range(addr..end) {
        stale.push(k);
    }
    for k in stale {
        if let Some(old) = map.remove(&k) {
            let idx = (old.cpu_access & 3) as usize;
            LIVE_COUNT[idx].fetch_sub(1, Relaxed);
            LIVE_BYTES[idx].fetch_sub(old.end - old.start, Relaxed);
            if old.synced {
                adjust_synced_buckets(old.start, old.end, false);
            }
            bump_buckets(old.start, old.end);
            removed_any = true;
        }
    }

    map.insert(addr, entry);
    LIVE_COUNT[access as usize].fetch_add(1, Relaxed);
    LIVE_BYTES[access as usize].fetch_add(len, Relaxed);
    bump_buckets(addr, end);
    if removed_any {
        GENERATION.fetch_add(1, Release);
    }
    ANY.store(true, Release);
}

/// Removes a Heap 0/2 resource allocation starting at `addr` and invalidates
/// thread-local lookup caches.
pub extern "system" fn on_free(addr: u64) {
    if addr == 0 || !ANY.load(Acquire) {
        return;
    }
    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(old) = map.remove(&addr) {
        let idx = (old.cpu_access & 3) as usize;
        LIVE_COUNT[idx].fetch_sub(1, Relaxed);
        LIVE_BYTES[idx].fetch_sub(old.end - old.start, Relaxed);
        if old.synced {
            adjust_synced_buckets(old.start, old.end, false);
        }
        bump_buckets(old.start, old.end);
        GENERATION.fetch_add(1, Release);
    }
}

// ---------------------------------------------------------------------------
// Queries used by `shadow.rs`, `texback.rs`, and `picked.rs`.

/// Result of classifying a shader UAV write `[address, address + len)`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum WriteFilter {
    /// Entire write is GPU-only / no-readback: skip `defer_gpu_write`.
    SkipAll,
    /// Keep the entire `[address, address + len)` write as before.
    KeepWhole,
    /// Wide mixed UAV write: emit `defer_gpu_write` only for these sub-ranges
    /// `(start, end)` that are NOT eligible GPU-only allocations.
    KeepSubranges(Vec<(usize, usize)>),
}

/// Classifies a shader UAV write `[address, address + len)` on a `Shadow`
/// covering `[buf_start, buf_start + buf_len)`.
pub(crate) fn filter_gpu_write(
    address: u64,
    len: u64,
    dedicated_buf: bool,
    buf_start: u64,
    buf_len: u64,
) -> WriteFilter {
    let m = MODE.load(Relaxed);
    if m == 0 || len == 0 || !ANY.load(Acquire) {
        return WriteFilter::KeepWhole;
    }
    let Some(end) = address.checked_add(len) else {
        return WriteFilter::KeepWhole;
    };

    // Fast path: thread-local 4-slot cache (zero locks!).
    let epoch = GENERATION.load(Acquire);
    if let Some(entry) = cache_lookup(address, end, epoch) {
        return classify_single(entry, m, dedicated_buf, buf_start, buf_len, len);
    }

    let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());

    // Check if a single entry covers the whole [address, end).
    if let Some((_, &entry)) = map.range(..=address).next_back()
        && entry.end >= end
    {
        drop(map);
        cache_insert(entry, epoch);
        return classify_single(entry, m, dedicated_buf, buf_start, buf_len, len);
    }

    // Otherwise check all overlapping entries in [address, end) and subtract
    // only eligible no-readback intervals (preserving any CpuReadback or
    // unregistered gaps).
    let mut keep: Vec<(usize, usize)> = Vec::new();
    let mut cursor = address;
    let mut skipped_bytes = 0u64;

    // Candidate overlapping from before `address`.
    let first_start = map
        .range(..address)
        .next_back()
        .filter(|(_, v)| v.end > address)
        .map_or(address, |(&k, _)| k);

    for (_, &entry) in map.range(first_start..end) {
        if entry.end <= cursor {
            continue;
        }
        if entry.start >= end {
            break;
        }
        if entry.eligible_no_readback(m, dedicated_buf, buf_start, buf_len) {
            let cut_lo = entry.start.max(cursor);
            let cut_hi = entry.end.min(end);
            if cut_lo > cursor {
                keep.push((cursor as usize, cut_lo as usize));
            }
            skipped_bytes += cut_hi - cut_lo;
            cursor = cut_hi;
        }
    }
    drop(map);

    if skipped_bytes == 0 {
        PERIOD[2].fetch_add(1, Relaxed);
        return WriteFilter::KeepWhole;
    }
    if cursor < end {
        keep.push((cursor as usize, end as usize));
    }
    if keep.is_empty() {
        PERIOD[0].fetch_add(1, Relaxed);
        PERIOD[1].fetch_add(len, Relaxed);
        WriteFilter::SkipAll
    } else {
        PERIOD[5].fetch_add(1, Relaxed);
        PERIOD[1].fetch_add(skipped_bytes, Relaxed);
        WriteFilter::KeepSubranges(keep)
    }
}

#[inline(always)]
fn classify_single(
    entry: AllocEntry,
    mode: u8,
    dedicated_buf: bool,
    buf_start: u64,
    buf_len: u64,
    len: u64,
) -> WriteFilter {
    if entry.eligible_no_readback(mode, dedicated_buf, buf_start, buf_len) {
        PERIOD[0].fetch_add(1, Relaxed);
        PERIOD[1].fetch_add(len, Relaxed);
        WriteFilter::SkipAll
    } else {
        PERIOD[2].fetch_add(1, Relaxed);
        if (entry.cpu_access & 2) != 0 {
            PERIOD[3].fetch_add(1, Relaxed);
        } else {
            PERIOD[4].fetch_add(1, Relaxed);
        }
        WriteFilter::KeepWhole
    }
}

/// Whether a dedicated (`!window`) `Shadow` covering `[start, start + len)` is
/// wholly inside a registered `cpu_access == 0` (GPU-only) allocation.
///
/// Used to skip post-initial-upload `Shadow::update` refreshes (preventing
/// neighbor 4 KiB page writes from clobbering GPU bytes and avoiding
/// `GetWriteWatch` on GPU-only buffers) and to filter `picked::declare`.
pub(crate) fn is_gpu_only_dedicated(start: u64, len: u64) -> bool {
    if MODE.load(Relaxed) == 0 || len == 0 || !ANY.load(Acquire) {
        return false;
    }
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let epoch = GENERATION.load(Acquire);
    if let Some(entry) = cache_lookup(start, end, epoch) {
        return entry.cpu_access == 0;
    }
    let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
    let hit = map.range(..=start).next_back().and_then(|(_, &e)| (e.end >= end).then_some(e));
    drop(map);
    if let Some(entry) = hit {
        cache_insert(entry, epoch);
        entry.cpu_access == 0
    } else {
        false
    }
}

/// Counts one skipped post-init refresh on a dedicated GPU-only buffer.
#[inline(always)]
pub(crate) fn note_refresh_skipped() {
    PERIOD[6].fetch_add(1, Relaxed);
}

/// Whether `[start, start + len)` lies wholly inside a 4 KiB-isolated
/// `cpu_access == 0` (GPU-only) Heap 0/2 allocation that has already completed
/// a full initial `Shadow::update` (`synced == true`).
///
/// Works for sub-allocations inside large multi-buffer Heap 0/2 slabs and
/// windows (not only single-buffer dedicated shadows).
pub(crate) fn is_gpu_only_range_synced(start: u64, len: u64) -> bool {
    if MODE.load(Relaxed) == 0 || len == 0 || !ANY.load(Acquire) {
        return false;
    }
    // Single relaxed load fast-rejects 98%+ of ranges whose 1 MiB VA bucket has
    // zero synced page-isolated GPU-only sub-allocations.
    if SYNCED_IN_BUCKET[bucket_of(start)].load(Relaxed) == 0 {
        return false;
    }
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let epoch = GENERATION.load(Acquire);
    if let Some(entry) = cache_lookup(start, end, epoch) {
        if entry.cpu_access == 0 && entry.synced && entry.page_isolated() {
            PERIOD[11].fetch_add(1, Relaxed);
            return true;
        }
        return false;
    }
    let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
    let hit = map
        .range(..=start)
        .next_back()
        .and_then(|(_, &e)| (e.end >= end).then_some(e));
    drop(map);
    if let Some(entry) = hit {
        cache_insert(entry, epoch);
        if entry.cpu_access == 0 && entry.synced && entry.page_isolated() {
            PERIOD[11].fetch_add(1, Relaxed);
            return true;
        }
    }
    false
}

/// Marks any 4 KiB-isolated `cpu_access == 0` allocations wholly contained in
/// `[from, to)` as initially synced after `Shadow::update` finishes.
///
/// Takes only a read lock on the common steady-state path when nothing in
/// `[from, to)` needs transitioning from `synced = false` to `true`.
pub(crate) fn mark_gpu_only_synced(from: u64, to: u64) {
    if MODE.load(Relaxed) == 0 || from >= to || !ANY.load(Acquire) {
        return;
    }
    let any_unsynced = {
        let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
        map.range(from..to)
            .any(|(_, e)| e.end <= to && e.cpu_access == 0 && !e.synced && e.page_isolated())
    };
    if !any_unsynced {
        return;
    }
    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    let mut changed = false;
    for (_, e) in map.range_mut(from..to) {
        if e.end <= to && e.cpu_access == 0 && !e.synced && e.page_isolated() {
            e.synced = true;
            adjust_synced_buckets(e.start, e.end, true);
            bump_buckets(e.start, e.end);
            changed = true;
        }
    }
    if changed {
        GENERATION.fetch_add(1, Release);
    }
}

/// Clears `synced` on any registered allocation overlapping `[addr, addr + len)`
/// whenever host/kernel code writes title memory (`Step::Copy`,
/// `watch::title_memory_written`), guaranteeing subsequent refreshes always
/// pick up newly streamed or copied data.
pub(crate) fn invalidate_synced(addr: u64, len: u64) {
    if len == 0 || !ANY.load(Acquire) {
        return;
    }
    let Some(end) = addr.checked_add(len) else {
        return;
    };
    // Fast-reject if none of the touched 1 MiB buckets hold any synced entry.
    let mut any_bucket = false;
    for_each_bucket(addr, end, |b| {
        if SYNCED_IN_BUCKET[b].load(Relaxed) != 0 {
            any_bucket = true;
        }
    });
    if !any_bucket {
        return;
    }
    let any_synced = {
        let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
        let prev_hit = map
            .range(..addr)
            .next_back()
            .is_some_and(|(_, e)| e.end > addr && e.synced);
        prev_hit || map.range(addr..end).any(|(_, e)| e.synced)
    };
    if !any_synced {
        return;
    }
    let mut map = ALLOCS.write().unwrap_or_else(|e| e.into_inner());
    let mut changed = false;
    if let Some((_, prev)) = map.range_mut(..addr).next_back()
        && prev.end > addr
        && prev.synced
    {
        prev.synced = false;
        adjust_synced_buckets(prev.start, prev.end, false);
        bump_buckets(prev.start, prev.end);
        changed = true;
    }
    for (_, e) in map.range_mut(addr..end) {
        if e.synced {
            e.synced = false;
            adjust_synced_buckets(e.start, e.end, false);
            bump_buckets(e.start, e.end);
            changed = true;
        }
    }
    if changed {
        GENERATION.fetch_add(1, Release);
    }
}

/// Whether `picked::declare` can safely skip declaring `Shadow` covering
/// `[start, start + len)`.
pub(crate) fn skip_picked(start: u64, len: u64, dedicated_buf: bool) -> bool {
    let m = MODE.load(Relaxed);
    if m == 0 || len == 0 || !ANY.load(Acquire) {
        return false;
    }
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
    let hit = map.range(..=start).next_back().and_then(|(_, &e)| (e.end >= end).then_some(e));
    drop(map);
    if let Some(entry) = hit
        && entry.eligible_no_readback(m, dedicated_buf, start, len)
    {
        PERIOD[10].fetch_add(1, Relaxed);
        return true;
    }
    false
}

/// Whether `texback::wanted` should skip texture readback for a texture placed
/// at title virtual address `addr`.
///
/// Conservative: returns `true` ONLY if `addr` lies inside a registered Heap 0/2
/// allocation with `(cpu_access & 2) == 0`. Water sim textures (`cpu_access=3`),
/// 64x64 readback accessors (`cpu_access=2`), and unregistered textures return
/// `false` (keep readback).
pub(crate) fn skip_texture_readback(addr: u64) -> bool {
    if MODE.load(Relaxed) == 0 || addr == 0 || !ANY.load(Acquire) {
        return false;
    }
    let epoch = GENERATION.load(Acquire);
    let hit = if let Some(entry) = cache_lookup(addr, addr.saturating_add(1), epoch) {
        Some(entry)
    } else {
        let map = ALLOCS.read().unwrap_or_else(|e| e.into_inner());
        let found = map.range(..=addr).next_back().and_then(|(_, &e)| (e.end > addr).then_some(e));
        drop(map);
        if let Some(e) = found {
            cache_insert(e, epoch);
        }
        found
    };
    match hit {
        Some(e) if (e.cpu_access & 2) == 0 => {
            PERIOD[7].fetch_add(1, Relaxed);
            true
        }
        Some(_) => {
            PERIOD[8].fetch_add(1, Relaxed);
            false
        }
        None => {
            PERIOD[9].fetch_add(1, Relaxed);
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Periodic 5-second telemetry (invoked from `host.rs` `Meter::frame`).

pub(crate) fn log_five_seconds(frames: f64) {
    let cbs: Vec<fn(f64)> = PERIODIC_LOGS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for cb in cbs {
        cb(frames);
    }

    let m = MODE.load(Relaxed);
    if m == 0 || !ANY.load(Acquire) {
        return;
    }
    let p: [u64; 12] = std::array::from_fn(|i| PERIOD[i].swap(0, Relaxed));
    let f = frames.max(1.0);
    let lc: [u64; 4] = std::array::from_fn(|i| LIVE_COUNT[i].load(Relaxed));
    let lb: [u64; 4] = std::array::from_fn(|i| LIVE_BYTES[i].load(Relaxed) >> 20);
    tracing::info!(
        "surgical recomp [readback={m}] per frame: gpu_writes skipped {:.0} ({:.2} MB) / split {:.0} / kept {:.0} (cpu_read {:.0}, unaligned/write {:.0}), post-init refreshes skipped {:.0} (+{:.0} subrange), picked skipped {:.0}, texback skipped {:.0} / kept {:.0} (+{:.0} unknown); live heap0/2 allocs by cpu_access [gpu_only={} ({} MB), write={} ({} MB), read={} ({} MB), rw={} ({} MB)]",
        p[0] as f64 / f,
        p[1] as f64 / (1 << 20) as f64 / f,
        p[5] as f64 / f,
        p[2] as f64 / f,
        p[3] as f64 / f,
        p[4] as f64 / f,
        p[6] as f64 / f,
        p[11] as f64 / f,
        p[10] as f64 / f,
        p[7] as f64 / f,
        p[8] as f64 / f,
        p[9] as f64 / f,
        lc[0], lb[0],
        lc[1], lb[1],
        lc[2], lb[2],
        lc[3], lb[3],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn reset(mode: u8) {
        ALLOCS.write().unwrap().clear();
        for i in 0..4 {
            LIVE_COUNT[i].store(0, Relaxed);
            LIVE_BYTES[i].store(0, Relaxed);
        }
        for b in &SYNCED_IN_BUCKET {
            b.store(0, Relaxed);
        }
        for b in &BUCKET_GEN {
            b.fetch_add(1, Release);
        }
        ANY.store(false, Release);
        MODE.store(mode, Release);
        GENERATION.fetch_add(1, Release);
    }

    #[test]
    fn mode1_skips_gpu_only_page_isolated_and_dedicated_but_keeps_cpu_readback() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset(1);

        // 1. Page-isolated GPU-only buffer (cpu_access=0, 4 KiB aligned).
        on_alloc(0xd8000_0000, 0x28000, 0, 1);
        // 2. Unaligned GPU-only buffer (cpu_access=0, not 4 KiB aligned).
        on_alloc(0xd8010_0100, 0x800, 0, 1);
        // 3. CPU-write-only buffer (cpu_access=1, 4 KiB aligned).
        on_alloc(0xd8020_0000, 0x10000, 1, 1);
        // 4. CPU-readback ring buffer in Heap 2 WC (cpu_access=2).
        on_alloc(0xd8030_0000, 0x4000, 2, 1);
        // 5. Water sim texture (cpu_access=3).
        on_alloc(0xd8040_0000, 0x40000, 3, 1);

        // Page-isolated GPU-only skipped even inside a LOOSE window.
        assert_eq!(filter_gpu_write(0xd8000_0000, 0x28000, false, 0xd8000_0000, 0x400000), WriteFilter::SkipAll);
        // Unaligned GPU-only: kept in a LOOSE window, skipped for a dedicated buffer.
        assert_eq!(filter_gpu_write(0xd8010_0100, 0x800, false, 0xd8000_0000, 0x400000), WriteFilter::KeepWhole);
        assert_eq!(filter_gpu_write(0xd8010_0100, 0x800, true, 0xd8010_0100, 0x800), WriteFilter::SkipAll);
        // CPU-write-only kept in Mode 1.
        assert_eq!(filter_gpu_write(0xd8020_0000, 0x10000, true, 0xd8020_0000, 0x10000), WriteFilter::KeepWhole);
        // CPU-readback ALWAYS kept.
        assert_eq!(filter_gpu_write(0xd8030_0000, 0x4000, true, 0xd8030_0000, 0x4000), WriteFilter::KeepWhole);
        // Unregistered ALWAYS kept.
        assert_eq!(filter_gpu_write(0xd9999_0000, 0x4000, true, 0xd9999_0000, 0x4000), WriteFilter::KeepWhole);

        // Texture readback filter: skips cpu_access 0 & 1, keeps 2, 3, and unknown.
        assert!(skip_texture_readback(0xd8000_0000));
        assert!(skip_texture_readback(0xd8020_0000));
        assert!(!skip_texture_readback(0xd8030_0000));
        assert!(!skip_texture_readback(0xd8040_0000));
        assert!(!skip_texture_readback(0xd9999_0000));

        // Free invalidates cache immediately so re-use is never misclassified.
        on_free(0xd8000_0000);
        assert_eq!(filter_gpu_write(0xd8000_0000, 0x28000, false, 0xd8000_0000, 0x400000), WriteFilter::KeepWhole);
        assert!(!skip_texture_readback(0xd8000_0000));
    }

    #[test]
    fn wide_mixed_uav_subtracts_only_gpu_only_and_preserves_cpu_readback() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset(1);

        // Layout inside [0xd5000_0000 .. 0xd5004_0000):
        //   [0x0000..0x1000): GPU-only (skip)
        //   [0x1000..0x2000): CPU-readback (KEEP!)
        //   [0x2000..0x3000): GPU-only (skip)
        //   [0x3000..0x4000): unregistered (KEEP!)
        on_alloc(0xd5000_0000, 0x1000, 0, 1);
        on_alloc(0xd5000_1000, 0x1000, 2, 1);
        on_alloc(0xd5000_2000, 0x1000, 0, 1);

        assert_eq!(
            filter_gpu_write(0xd5000_0000, 0x4000, false, 0xd5000_0000, 0x400000),
            WriteFilter::KeepSubranges(vec![
                (0xd5000_1000, 0xd5000_2000),
                (0xd5000_3000, 0xd5000_4000),
            ])
        );
    }

    #[test]
    fn stale_overlap_on_realloc_self_heals_and_mode2_skips_write_only() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset(2);

        on_alloc(0xd6000_0000, 0x4000, 0, 1);
        assert_eq!(filter_gpu_write(0xd6000_0000, 0x4000, false, 0xd6000_0000, 0x400000), WriteFilter::SkipAll);

        // Re-allocated as CPU-readback without prior on_free -> must self-heal!
        on_alloc(0xd6000_0000, 0x4000, 2, 1);
        assert_eq!(filter_gpu_write(0xd6000_0000, 0x4000, false, 0xd6000_0000, 0x400000), WriteFilter::KeepWhole);

        // Mode 2 skips cpu_access=1 (CPU-write only) readbacks too.
        on_alloc(0xd6010_0100, 0x200, 1, 1);
        assert_eq!(filter_gpu_write(0xd6010_0100, 0x200, false, 0xd6000_0000, 0x400000), WriteFilter::SkipAll);
    }

    #[test]
    fn subrange_gpu_only_sync_tracks_and_invalidates_on_write() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset(1);

        // Two page-isolated GPU-only sub-allocations and one CPU-writable one
        // inside a big heap slab.
        on_alloc(0xd7000_0000, 0x4000, 0, 1);
        on_alloc(0xd7000_4000, 0x4000, 0, 1);
        on_alloc(0xd7000_8000, 0x4000, 1, 1);
        // Unaligned GPU-only sub-allocation (not page-isolated -> never skipped).
        on_alloc(0xd7000_c100, 0x800, 0, 1);

        // Before initial sync, nothing is skipped.
        assert!(!is_gpu_only_range_synced(0xd7000_0000, 0x4000));
        assert!(!is_gpu_only_range_synced(0xd7000_4000, 0x2000));

        // Partial update covering only half of alloc 1 must NOT mark it synced.
        mark_gpu_only_synced(0xd7000_0000, 0xd7000_2000);
        assert!(!is_gpu_only_range_synced(0xd7000_0000, 0x2000));

        // Full update covering alloc 1 and alloc 2 marks both synced, leaves
        // cpu_access=1 and unaligned untouched.
        mark_gpu_only_synced(0xd7000_0000, 0xd7001_0000);
        assert!(is_gpu_only_range_synced(0xd7000_0000, 0x4000));
        assert!(is_gpu_only_range_synced(0xd7000_4000, 0x2000));
        assert!(!is_gpu_only_range_synced(0xd7000_8000, 0x4000));
        assert!(!is_gpu_only_range_synced(0xd7000_c100, 0x800));

        // Host copy / DirectStorage write overlapping alloc 1 invalidates ONLY
        // alloc 1; alloc 2 stays synced.
        invalidate_synced(0xd7000_1000, 0x100);
        assert!(!is_gpu_only_range_synced(0xd7000_0000, 0x4000));
        assert!(is_gpu_only_range_synced(0xd7000_4000, 0x4000));

        // Freeing alloc 2 invalidates it immediately.
        on_free(0xd7000_4000);
        assert!(!is_gpu_only_range_synced(0xd7000_4000, 0x4000));
    }
}
