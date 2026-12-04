//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// Whether texture readbacks use parallel `land::each` tiling, `thread_local!`
/// scratch buffers, and a `bury_lag`-gated readback buffer pool
/// (`VICTORY_TEXBACK_PARALLEL=1`; off by default).
pub(crate) fn parallel() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TEXBACK_PARALLEL").is_some_and(|v| v == "1");
        if on {
            tracing::info!("parallel zero-alloc texture readbacks active (VICTORY_TEXBACK_PARALLEL=1)");
        }
        on
    })
}

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    if kinds.is_empty() || !crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k)) {
        return false;
    }
    // Surgical recomp [mem]: skip readback when the title explicitly allocated
    // this texture with `(cpu_access & 2) == 0` (no CPU read).
    if let Some((ptr, _)) = crate::resource::texture_memory(resource)
        && crate::recomp_mem::skip_texture_readback(ptr as u64)
    {
        return false;
    }
    true
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

static TICKETS: RwLock<Vec<Weak<Ticket>>> = RwLock::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

struct SpareReadback {
    ready_after: u64,
    size: u64,
    buffer: ID3D12Resource,
}

// SAFETY: D3D12 resources are free-threaded; entries are only reused after
// `ready_after` plus `bury_lag()` submissions have completed.
unsafe impl Send for SpareReadback {}

const SPARE_MAX_BYTES: u64 = 16 << 20;
const SPARE_MAX_ONE: u64 = 2 << 20;
static SPARE_READBACKS: Mutex<(Vec<SpareReadback>, u64)> = Mutex::new((Vec::new(), 0));

fn take_readback(host: &crate::host::Host, total: u64) -> Option<(ID3D12Resource, u64)> {
    if parallel() {
        let (_, finished) = crate::host::submissions();
        let safe_at = finished.saturating_sub(crate::host::bury_lag());
        let max_size = total.saturating_mul(2).max(64 << 10);
        let mut pool = SPARE_READBACKS.lock().unwrap_or_else(|e| e.into_inner());
        let mut best: Option<usize> = None;
        for (i, entry) in pool.0.iter().enumerate() {
            if entry.ready_after <= safe_at && entry.size >= total && entry.size <= max_size {
                if best.is_none_or(|b| entry.size < pool.0[b].size) {
                    best = Some(i);
                }
            }
        }
        if let Some(i) = best {
            let entry = pool.0.swap_remove(i);
            pool.1 = pool.1.saturating_sub(entry.size);
            return Some((entry.buffer, entry.size));
        }
    }
    let buffer = host.read_back_buffer(total)?;
    Some((buffer, total))
}

pub(crate) fn trim_spare() {
    let dropped = {
        let mut pool = SPARE_READBACKS.lock().unwrap_or_else(|e| e.into_inner());
        pool.1 = 0;
        std::mem::take(&mut pool.0)
    };
    drop(dropped);
}

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true) });
    let mut tickets = TICKETS.write().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.write().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let _mapping = crate::watch::title_memory_reading();
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self { copy, layout, ticket })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: Option<ID3D12Resource>,
    buffer_size: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Drop for Back {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        if parallel() && self.buffer_size <= SPARE_MAX_ONE && !crate::residency::pressured() {
            let (started, _) = crate::host::submissions();
            let ready_after = started.saturating_add(crate::queue::queued());
            let mut pool = SPARE_READBACKS.lock().unwrap_or_else(|e| e.into_inner());
            if pool.1 + self.buffer_size <= SPARE_MAX_BYTES {
                pool.1 += self.buffer_size;
                pool.0.push(SpareReadback {
                    ready_after,
                    size: self.buffer_size,
                    buffer,
                });
                return;
            }
        }
        drop(buffer);
    }
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let (buffer, buffer_size) = take_readback(host, total)?;
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(Back {
        buffer: Some(buffer),
        buffer_size,
        footprints,
        rows,
        mips,
        layout: target.layout,
        ticket: target.ticket,
    })
}

fn ranges_disjoint(ranges: &[(usize, usize)]) -> bool {
    for i in 0..ranges.len() {
        let (a0, a1) = ranges[i];
        for &(b0, b1) in &ranges[(i + 1)..] {
            if a0 < b1 && b0 < a1 {
                return false;
            }
        }
    }
    true
}

/// Lands a batch of texture readbacks, parallelizing across `land::each`
/// when `VICTORY_TEXBACK_PARALLEL=1` and all target title ranges are pairwise
/// disjoint.
pub(crate) fn land_batch(backs: &[&Back]) {
    if backs.is_empty() {
        return;
    }
    if !parallel() || backs.len() == 1 {
        for &back in backs {
            land(back);
        }
        return;
    }
    let ranges: Vec<(usize, usize)> = backs.iter().map(|b| b.range()).collect();
    if !ranges_disjoint(&ranges) {
        for &back in backs {
            land(back);
        }
        return;
    }
    #[derive(Clone, Copy)]
    struct SyncBackPtr(*const Back);
    // SAFETY: D3D12 readback resources are free-threaded, `backs` outlives the
    // synchronous `land::each` call, and every entry writes a pairwise-disjoint
    // title address range.
    unsafe impl Send for SyncBackPtr {}
    unsafe impl Sync for SyncBackPtr {}
    let ptrs: Vec<SyncBackPtr> = backs.iter().map(|&b| SyncBackPtr(b)).collect();
    crate::land::each(ptrs.len(), &|i| {
        // SAFETY: `i < ptrs.len()` and `backs` remains alive for `land::each`.
        land(unsafe { &*ptrs[i].0 });
    });
}

fn land_into(back: &Back, buffer: &ID3D12Resource, at: usize, size: usize, tiled: &mut Vec<u8>) {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    tiled.resize(size, 0);
    // Keep title bytes the subresources do not cover.
    if !crate::host::read_into(at as *const u8, tiled) {
        return;
    }
    let mut data = std::ptr::null_mut();
    // SAFETY: our read-back buffer, written by the list that has run.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            return;
        }
    }
    for (i, (footprint, &rows)) in back.footprints.iter().zip(&back.rows).enumerate() {
        let (mip, slice) = (i as u32 % back.mips, i as u32 / back.mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let len = pitch * rows as usize * f.Depth as usize;
        // SAFETY: the subresource's part of the mapped buffer.
        let linear = unsafe { std::slice::from_raw_parts(data.cast::<u8>().add(footprint.Offset as usize), len) };
        if let Err(e) = back.layout.tile(tiled, mip, slice, linear, pitch, pitch * rows as usize) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
            // SAFETY: mapped above.
            unsafe { buffer.Unmap(0, None) };
            return;
        }
    }
    // SAFETY: mapped above.
    unsafe { buffer.Unmap(0, None) };
    crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(copied, bytes = size, "texture readback landed");
    }
}

/// Once the list has run, tile its texels back into the same title allocation.
pub(crate) fn land(back: &Back) {
    static STALE: AtomicU64 = AtomicU64::new(0);
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let Some(buffer) = back.buffer.as_ref() else {
        return;
    };
    let _mapping = crate::watch::title_memory_reading();
    let _ticket_guard = TICKETS.read().unwrap_or_else(|e| e.into_inner());
    if !back.ticket.valid.load(Ordering::Acquire) {
        let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_power_of_two() {
            tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
        }
        return;
    }
    let (at, end) = back.range();
    let size = end - at;
    if parallel() {
        SCRATCH.with(|cell| {
            let mut tiled = cell.borrow_mut();
            land_into(back, buffer, at, size, &mut tiled);
            if tiled.capacity() > (4 << 20) {
                *tiled = Vec::new();
            }
        });
    } else {
        let mut tiled = Vec::new();
        land_into(back, buffer, at, size, &mut tiled);
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }

    #[test]
    fn disjoint_ranges_detects_overlaps() {
        assert!(ranges_disjoint(&[(0x1000, 0x2000), (0x2000, 0x3000), (0x5000, 0x6000)]));
        assert!(!ranges_disjoint(&[(0x1000, 0x2000), (0x1800, 0x2800)]));
        assert!(!ranges_disjoint(&[(0x1000, 0x3000), (0x1200, 0x1400)]));
    }
}
