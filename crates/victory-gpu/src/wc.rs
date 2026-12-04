//! Title memory the CPU reaches write-combined or uncached (the console's
//! protection bits 0x400 and 0x200, which the runtime drops on the host).
//!
//! On the console a title does not read such memory with the CPU (it is
//! slow to read there): what shaders write into it is for the card. Here the
//! relay still lands every flight's writes there (`crate::land`), looking
//! through copies in the PC's memory and fetching card copies' pieces.
//!
//! Counted by default (the landing line); `VICTORY_SKIP_WC_LAND=1` leaves
//! pieces wholly in such memory out of the landing (an experiment: a later
//! refresh could send the title's stale bytes there up over what the card
//! wrote, if the title's copy is not kept up to date by other means).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// The console's protection bits: uncached, write-combined.
const NOCACHE: u32 = 0x200;
const WRITECOMBINE: u32 = 0x400;

/// Sorted, merged ranges: from, to.
static RANGES: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

/// Since the last landing line: bytes looked through in copies in the PC's
/// memory, of them in such memory; bytes fetched from card copies, of them
/// in such memory; bytes left out of landings; and bytes whose GPU compare
/// passes were skipped.
pub(crate) static BYTES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(crate) const SCAN: usize = 0;
pub(crate) const SCAN_WC: usize = 1;
pub(crate) const FETCH: usize = 2;
pub(crate) const FETCH_WC: usize = 3;
pub(crate) const SKIPPED_SCAN: usize = 4;
pub(crate) const SKIPPED_FETCH: usize = 5;
pub(crate) const SKIPPED_COMPARE: usize = 6;

/// `VICTORY_SKIP_WC_LAND=1`.
pub(crate) fn skip_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SKIP_WC_LAND").is_some_and(|v| v == "1"))
}

/// Whether GPU compare/hash passes are also skipped for ranges whose 64 KiB
/// pieces lie wholly in write-combined memory (`VICTORY_SKIP_WC_LAND=1` and
/// `VICTORY_SKIP_WC_COMPARE` not `0`).
pub(crate) fn skip_compare() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    skip_on() && *ON.get_or_init(|| std::env::var_os("VICTORY_SKIP_WC_COMPARE").is_none_or(|v| v != "0"))
}

/// The runtime gave the title `[at, at + len)` with the console's
/// protection `protect`.
pub fn title_memory_protection(at: usize, len: usize, protect: u32) {
    if at == 0 || len == 0 || protect & (NOCACHE | WRITECOMBINE) == 0 {
        return;
    }
    let (from, to) = (at, at.saturating_add(len));
    let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
    // Merge with every range it touches.
    let first = ranges.partition_point(|r| r.1 < from);
    let mut last = first;
    let (mut lo, mut hi) = (from, to);
    while last < ranges.len() && ranges[last].0 <= to {
        lo = lo.min(ranges[last].0);
        hi = hi.max(ranges[last].1);
        last += 1;
    }
    ranges.splice(first..last, [(lo, hi)]);
    let total: usize = ranges.iter().map(|r| r.1 - r.0).sum();
    tracing::info!(
        "title memory the CPU reaches write-combined or uncached: {at:#x}+{len:#x} (protection {protect:#x}); {} ranges, {} MB in all",
        ranges.len(),
        total >> 20
    );
}

/// `[from, to)` is no longer committed/allocated: drop it from the tracked
/// ranges so a later reuse at the same address starts fresh.
pub(crate) fn title_memory_freed(from: usize, to: usize) {
    if from >= to {
        return;
    }
    let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
    if ranges.is_empty() {
        return;
    }
    let first = ranges.partition_point(|r| r.1 <= from);
    if first == ranges.len() || ranges[first].0 >= to {
        return;
    }
    let mut last = first;
    while last < ranges.len() && ranges[last].0 < to {
        last += 1;
    }
    let left = (ranges[first].0 < from).then_some((ranges[first].0, from));
    let right = (ranges[last - 1].1 > to).then_some((to, ranges[last - 1].1));
    let keep: Vec<(usize, usize)> = left.into_iter().chain(right).collect();
    ranges.splice(first..last, keep);
}

/// Bytes of `[at, at + len)` in such memory.
pub(crate) fn overlap(at: usize, len: usize) -> usize {
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    if ranges.is_empty() {
        return 0;
    }
    let to = at.saturating_add(len);
    let mut i = ranges.partition_point(|r| r.1 <= at);
    let mut n = 0;
    while i < ranges.len() && ranges[i].0 < to {
        n += ranges[i].1.min(to) - ranges[i].0.max(at);
        i += 1;
    }
    n
}

/// Whether all of `[at, at + len)` is such memory.
pub(crate) fn whole(at: usize, len: usize) -> bool {
    len > 0 && overlap(at, len) == len
}

/// Whether every 64 KiB piece covering `[from, to)` within `[copy_start, copy_start + copy_len)`
/// lies wholly in write-combined/uncached memory; returns the piece-aligned byte count if so.
pub(crate) fn skip_compare_span(copy_start: usize, copy_len: usize, from: usize, to: usize) -> Option<usize> {
    const PIECE: usize = 1 << 16;
    let copy_end = copy_start.saturating_add(copy_len);
    let lo = from.max(copy_start);
    let hi = to.min(copy_end);
    if lo >= hi {
        return None;
    }
    let p_lo = (lo & !(PIECE - 1)).max(copy_start);
    let p_hi = hi.next_multiple_of(PIECE).min(copy_end);
    whole(p_lo, p_hi - p_lo).then_some(p_hi - p_lo)
}

pub(crate) fn count(which: usize, n: u64) {
    BYTES[which].fetch_add(n, Ordering::Relaxed);
}

/// For the landing line.
pub(crate) fn log(frames: f64) {
    let b: Vec<f64> = BYTES.iter().map(|b| b.swap(0, Ordering::Relaxed) as f64 / frames / (1 << 20) as f64).collect();
    if b[SCAN] == 0.0 && b[FETCH] == 0.0 && b[SKIPPED_COMPARE] == 0.0 {
        return;
    }
    tracing::info!(
        "landing into write-combined title memory per frame: looked through {:.1} MB in copies in the PC's memory, {:.1} MB of it \
         write-combined; fetched {:.1} MB of card copies' pieces, {:.1} MB of it write-combined; left out {:.1} + {:.1} MB \
         (VICTORY_SKIP_WC_LAND={}); skipped {:.1} MB GPU compares (VICTORY_SKIP_WC_COMPARE={})",
        b[SCAN],
        b[SCAN_WC],
        b[FETCH],
        b[FETCH_WC],
        b[SKIPPED_SCAN],
        b[SKIPPED_FETCH],
        u8::from(skip_on()),
        b[SKIPPED_COMPARE],
        u8::from(skip_compare()),
    );
}

#[cfg(test)]
mod tests {
    use super::{skip_compare_span, title_memory_freed, title_memory_protection};

    #[test]
    fn skip_compare_span_checks_piece_aligned_wc_coverage() {
        let base = 0x7f00_1000_0000usize;
        title_memory_protection(base, 0x2_0000, 0x2404);
        // Wholly inside WC (unaligned copy inside WC region).
        assert_eq!(skip_compare_span(base + 0x100, 0x1_0000, base + 0x200, base + 0x5000), Some(0x1_0000));
        // Straddling start before WC is not skipped.
        assert_eq!(skip_compare_span(base - 0x1_0000, 0x3_0000, base - 0x100, base + 0x1000), None);
        // Inside WC piece of a mixed copy is skipped.
        assert_eq!(skip_compare_span(base - 0x1_0000, 0x3_0000, base + 0x100, base + 0x2000), Some(0x1_0000));
        title_memory_freed(base, base + 0x2_0000);
        assert_eq!(skip_compare_span(base, 0x2_0000, base, base + 0x1000), None);
    }
}
