//! `VICTORY_WC_NO_BACK=1` (off by default): what shaders write into title
//! memory the title asked for as write-combined is not copied back into it.
//! The card's side keeps it, as a PC title keeps what its GPU writes: the
//! console's CPU does not read such memory back (razda-dev's belorx_8 run:
//! all 46 MB a frame of the copy-back went there). Such a range is not
//! declared as written at all (no snapshot, no compare, no copy back); it is
//! noted as the card's ([`crate::shadow::Shadow::card_owns`]) so that a
//! refresh of a copy whose writes are not watched does not put the title's
//! old bytes over it. Where the copy is watched, pages the CPU writes are
//! still sent up: its newer bytes win, as they do today.
//!
//! Ranges under `VICTORY_WC_NO_BACK_MIN_KB` (1024 by default) are copied
//! back as before: the few results the title's CPU does read (the walls'
//! culling, small read-outs) are small, and fxceless saw near-black
//! cutscenes with no floor at all.
//!
//! Ported from razda-dev (4672385, `wc.rs`), without its stats of every
//! copy by kind (`VICTORY_WC_STATS`), its census and `VICTORY_WC_KEEP_STORES`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// The console's protection bit for write-combined CPU access.
const WRITE_COMBINED: u32 = 0x400;

pub(crate) fn no_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_WC_NO_BACK: shaders' writes into write-combined title memory of {} KiB and more stay on the card", no_back_min() >> 10);
        }
        on
    })
}

fn no_back_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1024) << 10
    })
}

/// Declarations left to the card and their bytes; small ones kept and their
/// bytes; bytes kept because the copy is not known to be watched, or is not
/// in the card's memory; refreshes that left card ranges out (the memory
/// not watched) and their bytes. Taken by [`line`].
static SKIPPED: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// A refresh left out `bytes` the card keeps, the memory not being watched.
pub(crate) fn unwatched(bytes: u64) {
    SKIPPED[6].fetch_add(1, Ordering::Relaxed);
    SKIPPED[7].fetch_add(bytes, Ordering::Relaxed);
}

/// Whether shaders' writes to `[address, address + len)` stay on the card
/// ([`no_back`]): the whole range lies in write-combined title memory and
/// is not small, and its copy is in the card's memory (`carded`) and known
/// to be write-watched (`watched`). Where the memory is not watched a
/// refresh cannot tell what the CPU wrote, and would either put title
/// memory's older bytes over the card's or never send the CPU's up; a copy
/// in host memory holds what shaders wrote itself, and a refresh of a part
/// the CPU wrote goes over it. Those are copied back as before.
///
/// Gives the part that stays on the card: the whole 64 KiB pages of the
/// range. A refresh takes a page it holds only in part again every time,
/// written or not (`Shadow::copy_stale`); with nothing copied back that
/// would put title memory's old bytes over what shaders wrote at the ends.
/// The caller declares the ends as before.
pub(crate) fn skip_back(address: usize, len: usize, carded: bool, watched: bool) -> Option<(usize, usize)> {
    if !no_back() || len == 0 || !write_combined(address) || !write_combined(address + len - 1) {
        return None;
    }
    let count = |i: usize, len: usize| {
        SKIPPED[i].fetch_add(1, Ordering::Relaxed);
        SKIPPED[i + 1].fetch_add(len as u64, Ordering::Relaxed);
    };
    let (from, to) = (address.next_multiple_of(crate::watch::PAGE), (address + len) / crate::watch::PAGE * crate::watch::PAGE);
    if len < no_back_min() || from >= to {
        count(2, len);
        return None;
    }
    if !carded || !watched {
        SKIPPED[if carded { 4 } else { 5 }].fetch_add(len as u64, Ordering::Relaxed);
        return None;
    }
    count(0, to - from);
    Some((from, to))
}

/// A set of disjoint `[start, end)` ranges, joined where they touch.
#[derive(Default)]
pub(crate) struct Ranges(BTreeMap<usize, usize>);

impl Ranges {
    pub(crate) fn add(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let (mut from, mut to) = (from, to);
        // One that starts before and reaches `from` is joined.
        if let Some((&s, &e)) = self.0.range(..=from).next_back()
            && e >= from
        {
            if e >= to {
                return;
            }
            from = s;
        }
        let inside: Vec<usize> = self.0.range(from..=to).map(|(&s, _)| s).collect();
        for s in inside {
            if let Some(e) = self.0.remove(&s) {
                to = to.max(e);
            }
        }
        self.0.insert(from, to);
    }

    /// The ranges that overlap `[from, to)`.
    pub(crate) fn overlapping(&self, from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let first = self.0.range(..from).next_back().filter(|(_, e)| **e > from).map(|(&s, &e)| (s, e));
        first.into_iter().chain(self.0.range(from..to).map(|(&s, &e)| (s, e)))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Start of a range -> (end, write-combined); ranges never overlap.
fn ranges() -> &'static RwLock<BTreeMap<usize, (usize, bool)>> {
    static RANGES: OnceLock<RwLock<BTreeMap<usize, (usize, bool)>>> = OnceLock::new();
    RANGES.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// The title asked for `[at, at + len)` with the console's `protect`
/// (reserved, committed or allocated): the newest word on that range.
pub fn title_memory_protection(at: usize, len: usize, protect: u32) {
    if !no_back() || at == 0 || len == 0 {
        return;
    }
    let mut map = ranges().write().unwrap_or_else(|e| e.into_inner());
    insert(&mut map, at, at.saturating_add(len), protect & WRITE_COMBINED != 0);
}

/// Puts `[from, to)` as `wc`, cutting what it overlaps.
fn insert(map: &mut BTreeMap<usize, (usize, bool)>, from: usize, to: usize, wc: bool) {
    // A range that starts before `from` and reaches into it keeps its head
    // (and its tail past `to`, if it reaches past).
    if let Some((&start, &(end, k))) = map.range(..from).next_back()
        && end > from
    {
        map.insert(start, (from, k));
        if end > to {
            map.insert(to, (end, k));
        }
    }
    // Ranges that start inside go; the last may keep its tail.
    let inside: Vec<usize> = map.range(from..to).map(|(&s, _)| s).collect();
    for start in inside {
        if let Some((end, k)) = map.remove(&start)
            && end > to
        {
            map.insert(to, (end, k));
        }
    }
    map.insert(from, (to, wc));
}

fn write_combined(address: usize) -> bool {
    let map = ranges().read().unwrap_or_else(|e| e.into_inner());
    matches!(map.range(..=address).next_back(), Some((_, &(end, true))) if address < end)
}

/// With the frame-rate line: what was left to the card since the last one.
pub(crate) fn line(frames: f64) {
    if !no_back() {
        return;
    }
    let [n, bytes, small, small_bytes, kept_unwatched, kept_uncarded, unwatched, unwatched_bytes] =
        std::array::from_fn(|i| SKIPPED[i].swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    tracing::info!(
        "shaders' writes into write-combined title memory left on the card (VICTORY_WC_NO_BACK, under {} KiB kept), \
         per frame: {n:.0} declarations, {:.1} MB declared (a range counted each time it is declared); \
         small ones kept and copied back as before: {small:.0}, {:.1} MB declared; \
         kept as before, the copy not known to be watched: {:.1} MB, not in the card's memory: {:.1} MB declared; \
         refreshes that left them out, the memory not watched: {unwatched:.1}, {:.2} MB",
        no_back_min() >> 10,
        bytes / 1e6,
        small_bytes / 1e6,
        kept_unwatched / 1e6,
        kept_uncarded / 1e6,
        unwatched_bytes / 1e6
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newest_protection_wins_and_cuts_older_ranges() {
        let mut map = BTreeMap::new();
        insert(&mut map, 0x1000, 0x9000, false);
        insert(&mut map, 0x3000, 0x5000, true);
        let got: Vec<_> = map.iter().map(|(&s, &(e, k))| (s, e, k)).collect();
        assert_eq!(got, [(0x1000, 0x3000, false), (0x3000, 0x5000, true), (0x5000, 0x9000, false)]);
        insert(&mut map, 0x2000, 0x6000, false);
        let got: Vec<_> = map.iter().map(|(&s, &(e, k))| (s, e, k)).collect();
        assert_eq!(got, [(0x1000, 0x2000, false), (0x2000, 0x6000, false), (0x6000, 0x9000, false)]);
    }

    #[test]
    fn ranges_join_and_answer_overlaps() {
        let mut r = Ranges::default();
        r.add(10, 20);
        r.add(30, 40);
        r.add(20, 25);
        r.add(12, 15);
        assert_eq!(r.0.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), [(10, 25), (30, 40)]);
        assert_eq!(r.overlapping(0, 11).collect::<Vec<_>>(), [(10, 25)]);
        assert_eq!(r.overlapping(25, 30).collect::<Vec<_>>(), Vec::<(usize, usize)>::new());
        assert_eq!(r.overlapping(24, 31).collect::<Vec<_>>(), [(10, 25), (30, 40)]);
        r.add(5, 50);
        assert_eq!(r.0.iter().map(|(&s, &e)| (s, e)).collect::<Vec<_>>(), [(5, 50)]);
    }
}
