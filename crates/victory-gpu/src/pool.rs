//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a default pool block (`VICTORY_POOL_BLOCK_MB` overrides, 8..=64 MiB);
/// pieces of more than half of one are not pooled (with blocks made ahead,
/// [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them on 24 GB cards.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);
/// Whether dedicated VRAM is at or above `budget - VICTORY_VRAM_MARGIN_MB`
/// (only active when `VICTORY_VRAM_MARGIN_MB > 0`): stops placing into sparse
/// (>50% empty) blocks, refuses growing new dedicated blocks, and returns
/// emptied blocks immediately with 0 spares.
static OVER_LINE: AtomicBool = AtomicBool::new(false);

fn block_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("VICTORY_POOL_BLOCK_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(BLOCK, |mb| mb.clamp(8, 64) << 20)
    })
}

fn spare_kept_override() -> Option<usize> {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_POOL_SPARE_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(SPARE, SPARE_KEPT))
    })
}

fn staging_kept() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_POOL_STAGING_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(STAGING_KEPT, |n| n.clamp(1, 16))
    })
}

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`], capped to ~128 MiB
/// on 8 GiB cards or `VICTORY_POOL_SPARE_BLOCKS`), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let margin = crate::resource::vram_margin_bytes();
    let over_line = margin > 0
        && memory.is_some_and(|[budget, used, ..]| {
            budget > 0 && crate::resource::over_vram_line(budget, used, margin) > 0
        });
    OVER_LINE.store(over_line, Ordering::Relaxed);
    if !crate::residency::on() {
        let limit = if over_line { 0 } else { spares(memory, crate::host::keep_freed()) };
        SPARES.store(limit, Ordering::Relaxed);
        if over_line {
            let tick = now();
            if let Ok(mut pool) = TEXTURES.try_lock() {
                pool.drain_sparse = true;
                pool.reclaim(tick, 0, true);
            }
        } else if let Ok(mut pool) = TEXTURES.try_lock() {
            pool.drain_sparse = false;
        }
        return;
    }
    // (`VICTORY_RESIDENCY=1`, upstream c64fc9b4/e94d277a: fewer
    // spares while the system is short of memory, and idle blocks let go now,
    // not at the pool's next allocation.)
    let pressure = crate::residency::pressured();
    let limit = if over_line { 0 } else { spares(memory, crate::host::keep_freed() && !pressure) };
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    if let Ok(mut pool) = TEXTURES.try_lock() {
        pool.drain_sparse = over_line;
        pool.reclaim(tick, limit, true);
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else if crate::residency::staging_limits_on() && crate::residency::limited_host_ram() {
            // `cool_fox` #150 (`2c7a83fd`, `VICTORY_STAGING_LIMITS=1`): 32 GB RAM or less -> at most 2 spare blocks.
            2
        } else {
            limit.min(staging_kept())
        };
        let before = pool.blocks();
        pool.reclaim(tick, staging_limit, true);
        if crate::residency::staging_limits_on() {
            let trimmed = before.saturating_sub(pool.blocks()) as u64;
            if trimmed > 0 {
                crate::residency::note_staging_limit_trim(trimmed, trimmed.saturating_mul(pool.block));
            }
        }
    }
    if let Ok(mut pool) = EXACT_BUFFERS.try_lock() {
        let exact_limit = if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            limit.min(EXACT_SPARES)
        };
        pool.reclaim(tick, exact_limit, true);
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    spares_for(memory, keep, block_bytes(), spare_kept_override())
}

fn spares_for(memory: Option<[u64; 4]>, keep: bool, block: u64, cap: Option<usize>) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => {
            // Keep synthetic unit-test budgets (< 512 MiB) uncapped; cap real <= 9 GiB GPUs at ~128 MiB of idle blocks.
            let auto_cap = if (512 << 20..=9 << 30).contains(&budget) {
                ((128u64 << 20) / block.max(1)).clamp(SPARE as u64, 8) as usize
            } else {
                SPARE_KEPT
            };
            cap.unwrap_or(auto_cap)
        }
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// A place for `len` bytes at a multiple of `align`: `(hole_size, start, aligned_at)`.
    /// Picks the smallest fitting range when `tight`, else the lowest.
    fn place(&self, len: u64, align: u64, tight: bool) -> Option<(u64, u64, u64)> {
        let mut places = self.0.iter().filter_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((size, start, at))
        });
        if tight { places.min() } else { places.next() }
    }

    /// Takes a place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64, tight: bool) -> Option<u64> {
        let (size, start, at) = self.place(len, align, tight)?;
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// Bytes of `free` (pieces resting are not in it yet).
    free_bytes: u64,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
    /// Being emptied (`VICTORY_TEXTURE_COMPACT=1`, `Pool::drain`): nothing new
    /// is cut from it, and it goes back to the card as soon as it is empty.
    drain: bool,
    /// When it began to be emptied (ms), and until when it is not chosen
    /// again after it did not empty in time.
    drain_at: u64,
    drain_not_before: u64,
}

struct Pool<B> {
    /// Bytes per block in this pool.
    block: u64,
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    /// No new block is asked for before this time after one was refused
    /// ([`Pool::grow`]).
    retry_growth_at: u64,
    /// Pieces are cut from the fullest block that has room, not the first
    /// ([`fullest`]).
    fullest: bool,
    /// When over the hard VRAM margin line: never place into sparse (>50%
    /// empty) blocks and never allocate new blocks, letting sparse blocks drain
    /// to empty and be returned immediately.
    drain_sparse: bool,
}

/// Whether textures go to the fullest block with room (`VICTORY_POOL_FULLEST=1`,
/// the 4 GB profile). First-fit spread new textures over blocks that idle
/// textures had left sparse, so they never emptied and stayed on the card:
/// run 122110 (12-01, 3.4 GB budget) held 1,696 MB of 16 MB blocks with
/// 757 MB free inside them. Fullest first lets the sparse ones drain and go.
fn fullest() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_FULLEST").is_some_and(|v| v != "0"))
}

/// Whether texture pieces are cut from the tightest hole across all eligible
/// blocks (`VICTORY_POOL_TIGHT=1` or live `@pool_tight=1`; default OFF).
fn tightest() -> bool {
    crate::live_off!(crate::switch::LiveFlag::PoolTight, "VICTORY_POOL_TIGHT")
}

impl<B: Clone> Pool<B> {
    #[cfg(test)]
    const fn new(most: usize) -> Pool<B> {
        Self::with_block(most, BLOCK)
    }

    const fn with_block(most: usize, block: u64) -> Pool<B> {
        Pool {
            block,
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            retry_growth_at: 0,
            fullest: false,
            drain_sparse: false,
        }
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        let block_bytes = self.block;
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { block_bytes } else { block_bytes / 2 } {
            return None;
        }
        self.rested(now);
        let tight = tightest();
        let mut found = None;
        if tight {
            let max_free = if self.drain_sparse { block_bytes / 2 } else { u64::MAX };
            let mut order: Vec<(u64, usize)> = self
                .blocks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    let b = b.as_ref()?;
                    (!b.drain && ripe.is(b) && b.free_bytes >= len && b.free_bytes <= max_free)
                        .then_some((if self.fullest || self.drain_sparse { b.free_bytes } else { i as u64 }, i))
                })
                .collect();
            if self.fullest || self.drain_sparse {
                order.sort_unstable();
            }
            let mut best: Option<(u64, usize)> = None;
            for (_, i) in order {
                if let Some(block) = self.blocks[i].as_ref()
                    && let Some((size, ..)) = block.free.place(len, align, true)
                    && best.is_none_or(|(least, _)| size < least)
                {
                    best = Some((size, i));
                    if size == len {
                        break;
                    }
                }
            }
            found = best.and_then(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align, true)?)));
        } else if self.fullest || self.drain_sparse {
            // Least free first; empty blocks (spares, made ahead) last.
            // When `drain_sparse` is active, skip sparse blocks (>50% empty) so
            // they drain to 100% free and are returned to DXGI.
            let max_free = if self.drain_sparse { block_bytes / 2 } else { u64::MAX };
            let mut order: Vec<(u64, usize)> = self
                .blocks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    let b = b.as_ref()?;
                    (!b.drain && ripe.is(b) && b.free_bytes >= len && b.free_bytes <= max_free)
                        .then_some((b.free_bytes, i))
                })
                .collect();
            order.sort_unstable();
            found = order.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align, false)?)));
        } else {
            for (i, block) in self.blocks.iter_mut().enumerate() {
                if let Some(block) = block
                    && !block.drain
                    && ripe.is(block)
                    && let Some(start) = block.free.take(len, align, false)
                {
                    found = Some((i, start));
                    break;
                }
            }
        }
        if found.is_none() && ripe.ahead > 0 && !self.drain_sparse {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> = self
                .blocks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| Some((b.as_ref().filter(|b| !b.drain)?.made, i)))
                .collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align, tight)?)));
        }
        let (i, start) = match found {
            Some(found) => found,
            None if self.drain_sparse => return None,
            None => {
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, ripe.started);
                (i, self.blocks[i].as_mut()?.free.take(len, align, false)?)
            }
        };
        if ripe.ahead > 0 && !self.drain_sparse {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(block_bytes)).count();
            if empty < ripe.ahead
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, ripe.started);
            }
        }
        let block = self.blocks[i].as_mut()?;
        block.free_bytes -= len;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    /// A new block from `make`, unless one was refused less than 500 ms ago
    /// (upstream 08e4574d: a refused 64 MiB block is not asked for
    /// again for each small texture; the blocks there are still used).
    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block {
            memory,
            free: Ranges::new(self.block),
            free_bytes: self.block,
            used_to: 0,
            made,
            since: crate::host::now_ms(),
            drain: false,
            drain_at: 0,
            drain_not_before: 0,
        });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    /// [`Pool::rested`] with at most `limit` empty blocks kept; `sweep`: the
    /// empty blocks are looked at even if no piece came back.
    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let block_bytes = self.block;
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                block.free_bytes += piece.len;
                any |= block.free.whole(block_bytes);
            }
        }
        // A block that was being emptied (`VICTORY_TEXTURE_COMPACT=1`) and is
        // now empty goes back to the card immediately.
        for block in &mut self.blocks {
            if block.as_ref().is_some_and(|b| b.drain && b.free.whole(block_bytes)) {
                *block = None;
                DRAINED[0].fetch_add(1, Ordering::Relaxed);
                DRAINED[2].fetch_add(block_bytes, Ordering::Relaxed);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        if sweep || any || most < self.spare {
            self.spare = most;
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(block_bytes)) {
                    spare += 1;
                    if spare > most {
                        *block = None;
                    }
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    /// Picks blocks to empty, the ones with the least in them first, and says
    /// which are being emptied (`cool_fox` `78ceb765`, `VICTORY_TEXTURE_COMPACT=1`).
    fn drain(&mut self, now: u64, most: u64, least: u64, pinned: &std::collections::HashSet<usize>) -> Vec<usize> {
        let size = self.block;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let Some(block) = block else { continue };
            if block.drain && pinned.contains(&i) {
                block.drain = false;
            }
            if block.drain && now.saturating_sub(block.drain_at) > DRAIN_GIVE_UP_MS {
                block.drain = false;
                block.drain_not_before = now + DRAIN_LEFT_ALONE_MS;
                DRAINED[1].fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut used: Vec<(usize, u64, bool, bool)> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                b.as_ref()
                    .filter(|b| !b.free.whole(size))
                    .map(|b| (i, size.saturating_sub(b.free_bytes), b.drain, now >= b.drain_not_before && !pinned.contains(&i)))
            })
            .collect();
        let free: u64 = used.iter().map(|b| size - b.1).sum();
        let mut out: Vec<usize> = used.iter().filter(|b| b.2).map(|b| b.0).collect();
        if free < least {
            return out;
        }
        let mut taken = out.len() as u64 * size;
        let mut moving: u64 = used.iter().filter(|b| b.2).map(|b| b.1).sum();
        let mut room: u64 = used.iter().filter(|b| !b.2).map(|b| size - b.1).sum::<u64>() / 2;
        used.sort_unstable_by_key(|b| (b.1, std::cmp::Reverse(b.0)));
        for &(i, bytes, drain, may) in &used {
            if drain || !may {
                continue;
            }
            let left = room.saturating_sub((size - bytes) / 2);
            if taken + size > most || moving + bytes > left {
                break;
            }
            taken += size;
            moving += bytes;
            room = left;
            if let Some(block) = self.blocks[i].as_mut() {
                block.drain = true;
                block.drain_at = now;
                out.push(i);
            }
        }
        out
    }
}

const DRAIN_GIVE_UP_MS: u64 = 15_000;
const DRAIN_LEFT_ALONE_MS: u64 = 120_000;

/// Texture blocks emptied and given back to the card ([`drain_blocks`]),
/// blocks it gave up emptying, and total bytes returned to the card.
pub(crate) static DRAINED: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: std::sync::LazyLock<Mutex<Pool<ID3D12Heap>>> = std::sync::LazyLock::new(|| {
    let mut pool = Pool::with_block(spare_kept_override().unwrap_or(SPARE_KEPT), block_bytes());
    pool.fullest = fullest();
    Mutex::new(pool)
});
static STAGING: std::sync::LazyLock<Mutex<Pool<Upload>>> = std::sync::LazyLock::new(|| {
    Mutex::new(Pool::with_block(staging_kept(), block_bytes()))
});

/// Bytes per resident L0 write-back heap block for per-view exact buffer
/// copies (`shadow::exact`): 16 MiB holds 256 x 64 KiB placed buffers,
/// replacing 256 per-buffer `MakeResident` + `mapped()` waits with 1.
const EXACT_BLOCK: u64 = 16 << 20;
/// Maximum idle 16 MiB exact-buffer heap blocks retained (128 MiB cap).
const EXACT_SPARES: usize = 8;

static EXACT_BUFFERS: std::sync::LazyLock<Mutex<Pool<ID3D12Heap>>> = std::sync::LazyLock::new(|| {
    Mutex::new(Pool::with_block(EXACT_SPARES, EXACT_BLOCK))
});

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.try_lock() {
        Ok(g) => g,
        Err(_) => crate::prep_parts::rec_wait(crate::prep_parts::Part::RecWaitPool, || {
            m.lock().unwrap_or_else(|e| e.into_inner())
        }),
    }
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    (lock(&TEXTURES).blocks() as u64 * block_bytes()).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
pub(crate) fn memory() -> [u64; 2] {
    let block_mb = block_bytes() >> 20;
    [lock(&TEXTURES).blocks() as u64 * block_mb, lock(&STAGING).blocks() as u64 * block_mb]
}

/// Bytes of live resident 16 MiB exact-buffer pool heaps (`EXACT_BUFFERS`).
pub(crate) fn exact_pool_bytes() -> u64 {
    lock(&EXACT_BUFFERS).blocks() as u64 * EXACT_BLOCK
}

/// [`Pool::drain`] of the texture blocks (`VICTORY_TEXTURE_COMPACT=1`).
pub(crate) fn drain_blocks(most: u64, least: u64, pinned: &std::collections::HashSet<usize>) -> Vec<usize> {
    let mut pool = lock(&TEXTURES);
    let now = now();
    pool.rested(now);
    pool.drain(now, most, least, pinned)
}

/// No texture block is being emptied any more: they take textures again.
pub(crate) fn drain_stop() {
    for block in lock(&TEXTURES).blocks.iter_mut().flatten() {
        block.drain = false;
    }
}

/// The place in the texture pool of the block `texture` lies in; `None`: in none.
pub(crate) fn block_of(texture: &ID3D12Resource) -> Option<usize> {
    PLACED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(texture.as_raw() as usize))
        .copied()
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let block = block_bytes();
    let (piece, memory, again) = lock(&STAGING).take(bytes, 512, now(), || {
        // (`VICTORY_RESIDENCY=1`: no new block for a texture picked by index
        // while commit is short; those a draw samples now still get one.)
        let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
        if speculative && !crate::residency::allow_staging_growth(false) {
            return None;
        }
        let (buffer, data) = host.upload_buffer(block)?;
        crate::host::name(&buffer, || "staging of textures (a block)".into());
        Some(Upload(buffer, data))
    })?;
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
/// Live pooled (`CreatePlacedResource`) textures: committed textures such as
/// L0 shared-DDR5 overflow textures are NOT in this set and must not receive
/// `D3D12_RESOURCE_BARRIER_TYPE_ALIASING`.
/// (Each with the block it lies in.)
static PLACED: std::sync::LazyLock<std::sync::RwLock<std::collections::HashMap<usize, usize>>> =
    std::sync::LazyLock::new(Default::default);

/// Whether `texture` was placed inside a `pool.rs` block (`CreatePlacedResource`).
pub(crate) fn is_placed(texture: &ID3D12Resource) -> bool {
    PLACED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&(texture.as_raw() as usize))
}

/// Whether the 4 GB placement is on ([`fullest`]): the idle sweep then lets
/// go of textures in the sparsest blocks first ([`block_free`]).
pub(crate) fn fullest_on() -> bool {
    on() && fullest()
}

/// For each host texture of `textures` (raw pointers), the free bytes of the
/// block it lies in; one in no block counts as a whole free block (letting it
/// go gives all its bytes back at once). Letting go of a texture in a full
/// block gives the card nothing back; in a sparse one it may empty the block.
pub(crate) fn block_free(textures: &[usize]) -> Vec<u64> {
    let block = block_bytes();
    let placed = PLACED.read().unwrap_or_else(|e| e.into_inner());
    let pool = lock(&TEXTURES);
    textures
        .iter()
        .map(|raw| {
            placed
                .get(raw)
                .and_then(|&i| pool.blocks.get(i)?.as_ref())
                .map_or(block, |b| b.free_bytes)
        })
        .collect()
}

#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    raw: usize,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            PLACED.write().unwrap_or_else(|e| e.into_inner()).remove(&gone.raw);
            HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
            lock(&TEXTURES).give(gone.piece, now());
        }
        left
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it (`VICTORY_POOL_SMALL=1`; otherwise
/// at multiples of 64 KiB, as every other texture).
///
/// The two device losses of the night of 2026-11-25 with the pool in the
/// report (runs steps-ab2 and start-3) faulted in the same kind of texture:
/// 256x256, block-compressed, 7 levels, placed at a 4 KiB multiple that is no
/// 64 KiB one (offsets 0x406000 and 0x3fe6000 of their blocks), never used
/// before, read by the card the moment its slot was made; the descriptor's
/// base of both lies 0xa000 into the piece, on a 64 KiB multiple, and its
/// first level of 32 KiB from there ends 0x2000 past the piece. Why the card
/// faulted there is not proven; textures at 64 KiB multiples have none of
/// that, for some memory (at most 60 KiB a small texture).
fn small_placement() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL").is_none_or(|v| v != "0"))
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly.
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            // (Debug only: it assumes a texture's address is its block's
            // start and its piece's offset, which this driver does not
            // keep: 56 false alarms in run pool-1.)
            tracing::debug!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

pub(crate) fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    let finished = crate::host::submissions().1;
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
pub(crate) fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index ([`crate::descriptor::host::show_new_later`]).
/// Every device loss with the pool in the report (runs n08, n11, n15,
/// steps-ab2, start-3 and the user's play-1125-2107) was a page fault at the
/// first byte of a texture made that very millisecond, its title slot
/// changed "at once" while lists sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// Wyrchik RAM audit item #11: `SetPrivateDataInterface` failures in
/// `give_back_with` / `give_back_exact` (count and permanently pinned bytes).
static RECLAIM_FAIL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn reclaim_fail_stats() -> [u64; 2] {
    [RECLAIM_FAIL[0].load(Ordering::Relaxed), RECLAIM_FAIL[1].load(Ordering::Relaxed)]
}

/// Makes `texture` give `piece` back when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let raw = texture.as_raw() as usize;
    let made = Box::into_raw(Box::new(Reclaim {
        methods: &RECLAIM.0,
        references: AtomicU32::new(1),
        piece,
        raw,
    }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            RECLAIM_FAIL[0].fetch_add(1, Ordering::Relaxed);
            RECLAIM_FAIL[1].fetch_add(piece.len, Ordering::Relaxed);
            std::mem::forget(object);
        } else {
            PLACED.write().unwrap_or_else(|e| e.into_inner()).insert(raw, piece.block);
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (strictly `< 64 KiB` and `<= 128x128`, excluding the 256x256 BC 7-mip
    // 64 KiB textures that faulted at non-64 KiB offsets on AMD RDNA) and
    // [`small_placement`] is on; 64 KiB each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    let try_small = small_placement() && d.Width <= 128 && d.Height <= 128 && d.DepthOrArraySize == 1;
    d.Alignment = if try_small { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment || (try_small && info.SizeInBytes >= (64 << 10)) {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    let block_size = block_bytes();
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again) = lock(&TEXTURES).take_ripe(info.SizeInBytes, info.Alignment.max(1), now(), Ripe::now(), || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: block_size,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            let [local_budget, local_used, shared_budget, shared_used] =
                crate::host::host().and_then(|host| host.video_memory()).unwrap_or_default();
            tracing::error!(
                hresult = format_args!("{:#010x}", e.code().0 as u32),
                error = %e,
                requested_heap_bytes = block_size,
                local_budget_mb = local_budget >> 20,
                local_usage_mb = local_used >> 20,
                shared_budget_mb = shared_budget >> 20,
                shared_usage_mb = shared_used >> 20,
                "D3D12 texture pool heap creation failed"
            );
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        {
            tracing::warn!(error = %e, "a block of texture memory is not resident");
            return None;
        }
        heap
    })?;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(&made, piece);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                where_the_card_reads(&heap, &made, piece);
                crate::book::block(&heap, &made, piece.start, block_size);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(&TEXTURES).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        (Err(e), _) => {
            crate::residency::allocation_error(&e);
            tracing::error!(
                hresult = format_args!("{:#010x}", e.code().0 as u32),
                error = %e,
                requested_bytes = info.SizeInBytes,
                piece_bytes = piece.len,
                block_bytes = block_size,
                desc = ?d,
                "CreatePlacedResource failed for a pooled texture"
            );
            lock(&TEXTURES).give(piece, now());
            None
        }
        (Ok(()), None) => {
            tracing::warn!(
                requested_bytes = info.SizeInBytes,
                piece_bytes = piece.len,
                block_bytes = block_size,
                desc = ?d,
                "CreatePlacedResource returned success without a texture"
            );
            lock(&TEXTURES).give(piece, now());
            None
        }
    }
}

#[repr(C)]
struct ExactReclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
}

static EXACT_RECLAIM: Methods =
    Methods([exact_query as *const (), exact_add_ref as *const (), exact_release as *const ()]);

unsafe extern "system" fn exact_query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            exact_add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn exact_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<ExactReclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn exact_release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference returns the piece to `EXACT_BUFFERS` with REST cooldown.
    unsafe {
        let left = (*this.cast::<ExactReclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<ExactReclaim>());
            lock(&EXACT_BUFFERS).give(gone.piece, now());
        }
        left
    }
}

/// Makes placed exact-view `buffer` return `piece` to `EXACT_BUFFERS` when its
/// final COM reference drops (after every Shadow, descriptor slot, and command list).
fn give_back_exact(buffer: &ID3D12Resource, piece: Piece) {
    const KEY: GUID = GUID::from_u128(0x9c4a7b1e_3d82_4f65_a1c9_2e5b8d0f4a71);
    let made = Box::into_raw(Box::new(ExactReclaim {
        methods: &EXACT_RECLAIM.0,
        references: AtomicU32::new(1),
        piece,
    }));
    // SAFETY: COM object with 1 ref dropped at end; `buffer` takes its own ref.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if buffer.SetPrivateDataInterface(&KEY, &object).is_err() {
            RECLAIM_FAIL[0].fetch_add(1, Ordering::Relaxed);
            RECLAIM_FAIL[1].fetch_add(piece.len, Ordering::Relaxed);
            std::mem::forget(object);
        }
    }
}

/// Allocates a CPU-mapped write-back L0 UAV-capable buffer of `size` bytes
/// (matching `Host::shared_buffer`) placed inside a shared already-resident
/// 16 MiB `ID3D12Heap`, avoiding per-buffer `MakeResident` + `mapped()` waits.
/// Returns `None` for oversized views (> 8 MiB) or on driver refusal so the
/// caller can fall back to `Host::shared_buffer`.
pub(crate) fn exact_buffer(device: &ID3D12Device, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let align = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    let width = size.max(1);
    let placed_len = width.next_multiple_of(align);
    if placed_len > EXACT_BLOCK / 2 {
        return None;
    }
    let (piece, heap, _again) = lock(&EXACT_BUFFERS).take(placed_len, align, now(), || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: EXACT_BLOCK,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
            Alignment: align,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation for buffer-only L0 write-back pool.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, "no block of exact-view buffer memory");
            return None;
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        {
            tracing::warn!(error = %e, "a block of exact-view buffer memory is not resident");
            return None;
        }
        heap
    })?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: `piece` is exclusively owned in `heap` which stays alive while any piece is taken.
    let res = unsafe {
        device
            .CreatePlacedResource(&heap, piece.start, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
            .and_then(|()| {
                let b = made.as_ref().ok_or_else(windows::core::Error::empty)?;
                b.Map(0, None, Some(&mut data))
            })
    };
    match (res, made) {
        (Ok(()), Some(buffer)) => {
            give_back_exact(&buffer, piece);
            Some((buffer, data.cast()))
        }
        (Err(e), _) => {
            static ONCE_FAIL: std::sync::Once = std::sync::Once::new();
            ONCE_FAIL.call_once(|| {
                tracing::warn!(
                    error = %e,
                    size,
                    "placed exact-view buffer failed; falling back to committed shared_buffer"
                );
            });
            lock(&EXACT_BUFFERS).give(piece, now());
            None
        }
        _ => {
            lock(&EXACT_BUFFERS).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_buffer_pool_places_maps_and_reclaims_on_drop() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        // Oversized views (> EXACT_BLOCK / 2) cleanly decline so caller falls back.
        assert!(exact_buffer(&host.device, EXACT_BLOCK / 2 + 256).is_none());

        let resting_before = lock(&EXACT_BUFFERS).resting.len();
        let mut live = Vec::new();
        let mut gpus = std::collections::HashSet::new();
        for i in 0u8..8 {
            let size = 256u64 * u64::from(i + 1);
            let (buf, ptr) = exact_buffer(&host.device, size).expect("placed exact buffer");
            // SAFETY: freshly mapped buffer of `size` bytes.
            unsafe {
                let d = buf.GetDesc();
                assert_eq!(d.Width, size);
                assert!(d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0);
                let gpu = buf.GetGPUVirtualAddress();
                assert_eq!(gpu % 65536, 0, "placed buffer must be 64 KiB aligned");
                assert!(gpus.insert(gpu), "each live placed buffer must have a distinct GPU VA");
                std::ptr::write_bytes(ptr, 0xA0u8.wrapping_add(i), size as usize);
                assert_eq!(*ptr, 0xA0u8.wrapping_add(i));
                assert_eq!(*ptr.add(size as usize - 1), 0xA0u8.wrapping_add(i));
            }
            // Private-data reclaim object must not inflate the buffer's own COM refcount.
            assert_eq!(crate::host::references(&buf), 1);
            live.push(buf);
        }
        // All 8 buffers fit in a single 16 MiB heap block.
        assert!(lock(&EXACT_BUFFERS).blocks() >= 1);
        drop(live);
        assert!(
            lock(&EXACT_BUFFERS).resting.len() >= resting_before + 8,
            "dropping placed exact buffers must return all 8 pieces to the resting queue"
        );
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || {
            calls.set(calls.get() + 1);
            None
        };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn fullest_first_lets_sparse_blocks_drain() {
        let block = 16u64 << 20;
        let mut pool: Pool<u32> = Pool::with_block(0, block);
        pool.fullest = true;
        let next = std::cell::Cell::new(0u32);
        let make = || {
            next.set(next.get() + 1);
            Some(next.get())
        };
        let mb = 1u64 << 20;
        // Block 0 full, block 1 half full.
        let a: Vec<Piece> = (0..16).map(|_| pool.take(mb, 65536, 0, make).unwrap().0).collect();
        let b: Vec<Piece> = (0..8).map(|_| pool.take(mb, 65536, 0, make).unwrap().0).collect();
        assert!(a.iter().all(|p| p.block == 0) && b.iter().all(|p| p.block == 1));
        // Most of block 0 goes idle: 12 MB free there, 8 MB in block 1.
        for p in &a[..12] {
            pool.give(*p, 0);
        }
        pool.rested(REST);
        assert_eq!(pool.blocks[0].as_ref().unwrap().free_bytes, 12 * mb);
        assert_eq!(pool.blocks[1].as_ref().unwrap().free_bytes, 8 * mb);
        // New pieces fill block 1 (fuller), not the sparse block 0 first-fit would pick.
        let c = pool.take(mb, 65536, REST, make).unwrap().0;
        assert_eq!(c.block, 1);
        // Block 0's last pieces go: it is let go.
        for p in &a[12..] {
            pool.give(*p, REST);
        }
        pool.rested(2 * REST);
        assert!(pool.blocks[0].is_none());
        assert_eq!(pool.blocks(), 1);
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64, false), Some(0));
        assert_eq!(r.take(100, 64, false), Some(128));
        assert_eq!(r.take(28, 4, false), Some(100));
        assert_eq!(r.take(2000, 4, false), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
        let hole = || Ranges(BTreeMap::from([(0, 512), (600, 64)]));
        assert_eq!(hole().take(64, 4, true), Some(600));
        assert_eq!(hole().take(64, 4, false), Some(0));
        assert_eq!(hole().take(64, 64, true), Some(0));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn eight_gib_card_caps_idle_spare_blocks() {
        let eight_gib = 8u64 << 30;
        let twenty_four_gib = 24u64 << 30;
        assert_eq!(spares_for(Some([eight_gib, 4 << 30, 0, 0]), true, 16 << 20, None), 8);
        assert_eq!(spares_for(Some([eight_gib, 4 << 30, 0, 0]), true, BLOCK, None), 2);
        assert_eq!(spares_for(Some([eight_gib, 4 << 30, 0, 0]), true, 16 << 20, Some(4)), 4);
        assert_eq!(spares_for(Some([twenty_four_gib, 4 << 30, 0, 0]), true, 16 << 20, None), SPARE_KEPT);
    }

    #[test]
    fn pool_supports_16_mib_blocks_cleanly() {
        let block = 16u64 << 20;
        let mut pool: Pool<u32> = Pool::with_block(4, block);
        let next = std::cell::Cell::new(0u32);
        let make = || {
            next.set(next.get() + 1);
            Some(next.get())
        };
        let (a, m1, again) = pool.take_ripe(4 << 20, 65536, 0, Ripe::ALL, make).unwrap();
        assert!(!again);
        assert_eq!(m1, 1);
        let (b, m2, _) = pool.take_ripe(4 << 20, 65536, 0, Ripe::ALL, make).unwrap();
        assert_eq!(m2, 1);
        pool.give(a, 10);
        pool.give(b, 10);
        pool.reclaim(10 + REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// A texture placed in a heap holds no reference to it that its count
    /// shows (this host, 2026-11-25: 1 before placing, 1 with the texture):
    /// the pool must not count on one, and does not (a block goes only with
    /// every piece back and rested, [`Pool::rested`]). Said here, and the
    /// count is the same again once the texture went.
    #[test]
    fn a_placed_texture_holds_its_heap() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: 1 << 20,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe { host.device.CreateHeap(&desc, &mut heap) }.unwrap();
        let heap = heap.unwrap();
        let before = crate::host::references(&heap);
        let texture_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a live heap, a valid description.
        unsafe { host.device.CreatePlacedResource(&heap, 0, &texture_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }.unwrap();
        let made = made.unwrap();
        let held = crate::host::references(&heap);
        println!("heap references: {before} before placing, {held} with a texture in it");
        assert!(held >= before);
        drop(made);
        assert_eq!(crate::host::references(&heap), before);
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    #[test]
    fn placed_textures_are_distinguished_from_committed_ones() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        if let Some(t) = unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) } {
            let raw = t.as_raw() as usize;
            assert!(is_placed(&t));
            drop(t);
            assert!(!PLACED.read().unwrap().contains_key(&raw));
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut committed: Option<ID3D12Resource> = None;
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut committed,
            )
        }
        .unwrap();
        let c = committed.unwrap();
        assert!(!is_placed(&c));
    }

    #[test]
    fn drain_sparse_skips_half_empty_blocks_and_never_grows() {
        const MIB: u64 = 1 << 20;
        let mut pool: Pool<usize> = Pool::with_block(2, 16 * MIB);
        let made = std::cell::Cell::new(0usize);
        let mut make = || {
            let n = made.get() + 1;
            made.set(n);
            Some(n)
        };
        // Block 0: 10 MiB used (6 MiB free <= 50% -> dense).
        let (p0, _, _) = pool.take(8 * MIB, 64 << 10, 0, &mut make).unwrap();
        let (_p0b, _, _) = pool.take(2 * MIB, 64 << 10, 0, &mut make).unwrap();
        // Block 1: 8 MiB + 7 MiB = 15 MiB (neither fits in Block 0's 6 MiB free),
        // then free 8 MiB -> 7 MiB used, 9 MiB free (> 50% -> sparse).
        let (p1, _, _) = pool.take(8 * MIB, 64 << 10, 0, &mut make).unwrap();
        let (p1b, _, _) = pool.take(7 * MIB, 64 << 10, 0, &mut make).unwrap();
        assert_eq!(p1.block, p1b.block);
        pool.give(p1, 0);
        pool.reclaim(REST + 1, 2, true);
        assert_eq!(pool.blocks(), 2);
        assert_eq!(made.get(), 2);

        // Over the VRAM line: dense block 0 still accepts a 4 MiB piece,
        // sparse block 1 is skipped, and no new block is grown.
        pool.drain_sparse = true;
        let (dense_fit, _, _) = pool.take(4 * MIB, 64 << 10, REST + 2, &mut make).unwrap();
        assert_eq!(dense_fit.block, p0.block);
        // A 4 MiB piece no longer fits in dense block 0 (only 2 MiB free),
        // and sparse block 1 (9 MiB free) must NOT be refilled or grown past.
        assert!(pool.take(4 * MIB, 64 << 10, REST + 2, &mut make).is_none());
        assert_eq!(made.get(), 2, "must not allocate a new block while over the line");

        // Once sparse block 1's last piece rests and is reclaimed with 0 spares,
        // the empty block is returned immediately.
        pool.give(p1b, REST + 2);
        pool.reclaim(2 * REST + 3, 0, true);
        assert_eq!(pool.blocks(), 1, "emptied sparse block returned immediately with 0 spares");
    }

    #[test]
    fn the_emptiest_blocks_are_emptied_and_given_back() {
        fn make_pool() -> (Pool<u32>, Vec<Vec<Piece>>) {
            let mut pool: Pool<u32> = Pool::new(1);
            let quarter = pool.block / 4;
            let mut made = 0;
            let mut pieces: Vec<Vec<Piece>> = (0..4).map(|_| Vec::new()).collect();
            for _ in 0..16 {
                let piece = pool
                    .take(quarter, 1, 0, || {
                        made += 1;
                        Some(made)
                    })
                    .unwrap()
                    .0;
                pieces[piece.block].push(piece);
            }
            assert_eq!(pool.blocks(), 4);
            for block in 1..4 {
                for extra in pieces[block].split_off(1) {
                    let b = pool.blocks[extra.block].as_mut().unwrap();
                    b.free.give(extra.start, extra.len);
                    b.free_bytes += extra.len;
                }
            }
            (pool, pieces)
        }
        let none = std::collections::HashSet::new();
        let (mut p, mut pieces) = make_pool();
        let size = p.block;
        assert!(p.drain(1000, size, 16 * size, &none).is_empty());
        assert_eq!(p.drain(1000, size, 0, &none), [3]);
        assert_eq!(p.drain(1000, 4 * size, 0, &none), [3]);
        let (piece, ..) = p.take(size / 4, 1, 1000, || None).unwrap();
        assert_eq!(piece.block, 1);
        p.give(pieces[3].pop().unwrap(), 1000);
        p.reclaim(1000 + REST + 1, 8, true);
        assert!(p.blocks[3].is_none());

        let (mut p, _) = make_pool();
        assert_eq!(p.drain(1000, size, 0, &std::collections::HashSet::from([3])), [2]);
        let late = 1000 + DRAIN_GIVE_UP_MS + 1;
        assert_eq!(p.drain(late, size, 0, &none), [3]);
        assert!(!p.blocks[2].as_ref().unwrap().drain);
        assert_eq!(p.drain(late + 1, size, 0, &std::collections::HashSet::from([3])), [1]);
        assert!(!p.blocks[3].as_ref().unwrap().drain);
    }
}
