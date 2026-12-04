//! Diagnostics: title writes a landing is about to lose (`VICTORY_CLOBBER=1`).
//!
//! A merge puts every byte the card changed into title memory, whatever is
//! there ([`crate::safecopy::merge`]). Here the bytes are looked at just
//! before: where the card's is new (not what `held` has) and title memory's
//! is neither what `held` has nor the card's, the title wrote it since
//! `held` was taken, and that write is about to go. Counted for the
//! frame-rate line, the last places kept for a crash report ([`near`]).
//! Nothing that is written changes.
//!
//! What it cannot see:
//! - a title write `held` has taken already (`Shadow::merge_page_under_writes`,
//!   a refresh): the title's byte is then what `held` has, as where the title
//!   wrote nothing, and what the card puts there passes for a plain result.
//!   So no loss counted does not clear the landings;
//! - a title write after the look and before the store (the merge reads
//!   title memory again itself, dwords at a time), or of the value `held` or
//!   the card has;
//! - who wrote: title memory that another copy of the same bytes landed in,
//!   and that this copy has not taken yet, counts too;
//! - bottom-of-pipe writes, read-back of textures and buffer copies, which
//!   are no merges, and copies put back by `Shadow::copy_back_with`, which
//!   keeps the title's byte where both wrote;
//! - the title's other views of the same pages: the addresses are the ones
//!   the copy stands for.
//!
//! Each lost byte is told as one of [`CLASSES`], by what landings put in
//! that very byte of title memory (kept by byte, [`Line`]):
//! - overlap: title memory still has what the last landing to change it put
//!   there, and that was another copy's: this copy had not taken it (or the
//!   title wrote the same value again since: not told apart);
//! - title alone: no landing changed it, or title memory has another byte
//!   now than the last one put there. So the title wrote it, or what writes
//!   title memory for it and is no landing (bottom-of-pipe writes,
//!   read-backs, buffer copies, DirectStorage, placed copies);
//! - unknown: the rest. It is what this copy itself put there, or one no
//!   longer known; the landings there were forgotten (the oldest are, see
//!   [`LINES`]); a landing by another view put the same; the memory is in
//!   place for the card too, or a lock was busy ([`crate::shadow::live_in`]).

#![allow(dead_code)]
// This forensic probe is an opt-in hook set; call sites are added only when a specific memory-landing path is instrumented.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};

/// The unit of the places kept.
const LINE: usize = 64;
/// Places kept.
const KEPT: usize = 64;
/// How far from a register's address a place is still told, and the most
/// bytes of one place.
const NEAR: usize = 64 << 10;
/// The unit of the hottest places, how many are kept (of all kinds, and
/// [`LOW`]'s always: there are only so many), how many of a kind are told,
/// and how often.
const PAGE: usize = 4096;
const HOT: usize = 4096;
const TOP: usize = 12;
const TOP_MS: u64 = 60_000;
/// The title's low graphics heap, where the counters it crashed over lie.
const LOW: std::ops::Range<usize> = 0x2d73_0000..0x3853_0000;
/// Lines whose landings are kept, a shard, twice (in 150 MB at most, of 64
/// shards): what a hash table of 8192 holds.
const LINES: usize = 7168;

const PLAIN: usize = 0;
const SUSPECT: usize = 1;
const OTHER: usize = 2;
const KINDS: [&str; 3] = ["plain landing", "piece whose last fetch was suspect", "other"];
const ALONE: usize = 0;
const OVERLAP: usize = 1;
const UNKNOWN: usize = 2;
const CLASSES: [&str; 3] = ["title alone", "overlap", "unknown"];
/// Said where no fetch was ever checked: none can be suspect then.
const UNCHECKED: &str = "suspect fetches not checked (VICTORY_FETCH_CHECK=1 does, on the copy queue)";

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLOBBER").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: pieces compared; per kind, pieces with a
/// lost write, and the bytes by class.
static LOOKED: AtomicU64 = AtomicU64::new(0);
static LOST: [[AtomicU64; 4]; 3] = [const { [const { AtomicU64::new(0) }; 4] }; 3];

/// What landings put in title memory.
static LANDINGS: LazyLock<[Mutex<Landings>; 64]> = LazyLock::new(|| std::array::from_fn(|_| Mutex::default()));

/// Whether fetches are checked (`crate::host`'s `torn`).
static CHECKED: AtomicBool = AtomicBool::new(false);

/// When the relay last told the title a fence (`crate::host::now_ms`).
static TOLD: AtomicU64 = AtomicU64::new(0);

/// The landing under way (there is one at a time): its last flight, and the
/// title ranges of its pieces whose last fetch was suspect.
static LANDING: Mutex<(u64, Vec<(usize, usize)>)> = Mutex::new((0, Vec::new()));

static RING: Mutex<Ring> = Mutex::new(Ring::new());

/// What landings put in 64 bytes of title memory; a bit for each byte.
#[derive(Clone, Copy)]
struct Line {
    /// What the last landing to change it put there.
    bytes: [u8; LINE],
    /// By whom (the copy's number), and what of it.
    by: [(u64, u64); 3],
    /// By a copy that is not in `by`.
    more: u64,
    /// Landings there were forgotten.
    gone: u64,
}

impl Line {
    fn put(&mut self, id: u64, bits: u64, from: usize, now: &[u8]) {
        for (i, &n) in now.iter().enumerate().filter(|(i, _)| bits >> (from + i) & 1 != 0) {
            self.bytes[from + i] = n;
        }
        self.by.iter_mut().for_each(|by| by.1 &= !bits);
        self.gone &= !bits;
        self.more &= !bits;
        match self.by.iter_mut().find(|by| by.0 == id || by.1 == 0).filter(|_| id != 0) {
            Some(by) => *by = (id, by.1 | bits),
            None => self.more |= bits,
        }
    }

    /// The class of byte `i`, which title memory has as `t`, for copy `me`.
    fn class(&self, i: usize, t: u8, me: u64) -> usize {
        let of = |bits: u64| bits >> i & 1 != 0;
        match self.by.iter().find(|by| of(by.1)) {
            _ if of(self.gone) => UNKNOWN,
            None if !of(self.more) => ALONE,
            _ if self.bytes[i] != t => ALONE,
            Some(&(id, _)) if me != 0 && id != me => OVERLAP,
            _ => UNKNOWN,
        }
    }
}

/// Lines by title address: the newest, and those before them; and by page
/// the lines forgotten since the start (a bit each; there is only so much
/// title memory).
#[derive(Default)]
struct Landings {
    young: HashMap<usize, Line>,
    old: HashMap<usize, Line>,
    gone: HashMap<usize, u64>,
}

impl Landings {
    fn line(&self, at: usize) -> Line {
        self.young.get(&at).or_else(|| self.old.get(&at)).copied().unwrap_or_else(|| {
            let gone = self.gone.get(&(at / PAGE)).is_some_and(|lines| lines >> (at % PAGE / LINE) & 1 != 0);
            Line { bytes: [0; LINE], by: [(0, 0); 3], more: 0, gone: if gone { u64::MAX } else { 0 } }
        })
    }

    /// A line that is not among the newest (any more).
    fn keep(&mut self, at: usize, line: Line) {
        if self.young.len() >= LINES {
            let forgotten = std::mem::replace(&mut self.old, std::mem::take(&mut self.young));
            for at in forgotten.into_keys().filter(|at| !self.old.contains_key(at)) {
                *self.gone.entry(at / PAGE).or_default() |= 1 << (at % PAGE / LINE);
            }
        }
        self.young.insert(at, line);
    }
}

fn landings(at: usize) -> std::sync::MutexGuard<'static, Landings> {
    LANDINGS[at / (16 * PAGE) % LANDINGS.len()].lock().unwrap_or_else(|e| e.into_inner())
}

/// Copy `id` is about to land `now` at `at`: what it changes is kept.
fn landed(id: u64, at: usize, now: &[u8], held: &[u8], title: &[u8]) {
    let mut from = 0;
    while from < now.len() {
        let first = (at + from) % LINE;
        let to = (from + LINE - first).min(now.len());
        if now[from..to] != held[from..to] {
            // (Title memory that has the byte already: the landing is not why.)
            let bits = (from..to).filter(|&i| now[i] != held[i] && now[i] != title[i]).fold(0, |bits, i| bits | 1 << (first + i - from));
            if bits != 0 {
                let line = at + from - first;
                let mut shard = landings(line);
                if let Some(there) = shard.young.get_mut(&line) {
                    there.put(id, bits, first, &now[from..to]);
                } else {
                    let mut there = shard.line(line);
                    there.put(id, bits, first, &now[from..to]);
                    shard.keep(line, there);
                }
            }
        }
        from = to;
    }
}

/// Copy `id` is about to make title memory at `at`, now `was`, `put`.
pub(crate) fn put(id: u64, at: usize, put: &[u8], was: &[u8]) {
    if on() {
        landed(id, at, put, was, was);
    }
}

/// The bytes lost at `at` (in one page) by class, before copy `me` lands
/// there, and where that copy is kept.
fn explain(at: usize, now: &[u8], held: &[u8], title: &[u8], me: u64) -> ([u64; 3], &'static str) {
    let page = at / PAGE * PAGE;
    let (mut region, mut known) = ("copy", true);
    known &= crate::shadow::live_in(page, page + PAGE, &mut |what, shadow| {
        if shadow.id() == me {
            region = what;
        }
        // The card writes title memory itself there, if it does.
        known &= !shadow.in_place();
    });
    // The same memory at other addresses.
    let block = at / (16 * PAGE) * (16 * PAGE);
    let elsewhere: Vec<usize> = crate::inplace::shown_elsewhere(block, page + PAGE).into_iter().flat_map(|(_, views)| views).collect();
    for view in &elsewhere {
        let there = view + (page - block);
        known &= crate::shadow::live_in(there, there + PAGE, &mut |_, shadow| known &= !shadow.in_place());
    }
    let line_at = |line: usize| landings(line).line(line);
    let mut bytes = [0; 3];
    let mut kept: Option<(usize, Line, Vec<Line>)> = None;
    for (i, &t) in title.iter().enumerate() {
        if now[i] == held[i] || t == held[i] || t == now[i] {
            continue;
        }
        let byte = (at + i) % LINE;
        let line = at + i - byte;
        let (_, here, others) = match &mut kept {
            Some(kept) if kept.0 == line => kept,
            kept => kept.insert((line, line_at(line), elsewhere.iter().map(|view| line_at(view + (line - block))).collect())),
        };
        let class = here.class(byte, t, me);
        // (A landing that put the same by another view may be why.)
        let sure = known && others.iter().all(|other| other.class(byte, t, me) == ALONE);
        bytes[if class == ALONE && !sure { UNKNOWN } else { class }] += 1;
    }
    (bytes, region)
}

fn by_class([alone, overlap, unknown]: [u64; 3]) -> String {
    format!("{} {alone}, {} {overlap}, {} {unknown}", CLASSES[ALONE], CLASSES[OVERLAP], CLASSES[UNKNOWN])
}

/// A page that lost title writes.
#[derive(Clone, Copy)]
struct Hot {
    /// By class.
    bytes: [u64; 3],
    times: u64,
    /// `crate::host::now_ms`.
    first: u64,
    last: u64,
    /// The last loss: its first line, and the copy that landed.
    at: usize,
    copy: (&'static str, u64, u64),
}

impl Hot {
    fn line(&self, kind: usize, page: usize, now: u64) -> String {
        let [first, last, now] = [self.first, self.last, now].map(|ms| ms as f64 / 1e3);
        let (what, start, len) = self.copy;
        format!(
            "{:#x}{}: {} bytes ({}) in {} times, {first:.1} s to {last:.1} s (now {now:.1} s), last from {:#x}, {}, {what} {start:#x}+{len:#x}",
            page * PAGE,
            if LOW.contains(&(page * PAGE)) { " (low graphics heap)" } else { "" },
            self.bytes.iter().sum::<u64>(),
            by_class(self.bytes),
            self.times,
            self.at,
            KINDS[kind],
        )
    }
}

#[derive(Clone, Copy)]
struct Event {
    /// Whole lines: all that was joined here.
    at: usize,
    len: usize,
    /// The last of it: whole lines, and the bytes lost of them.
    last: (usize, usize, u64),
    flight: u64,
    kind: usize,
    /// When, and how long after the last fence told (none yet).
    ms: u64,
    since_told: Option<u64>,
    times: u64,
}

/// The last [`KEPT`] places, the last one last. One that touches a place
/// kept joins it (up to [`NEAR`] bytes) and moves it there instead of taking
/// another's room: a stretch comes a page at a time, and one the title and
/// the card write every frame would leave nothing else.
struct Ring {
    places: VecDeque<Event>,
    /// Since the start; and the places that made room.
    events: u64,
    dropped: u64,
    /// By kind and page, the first [`HOT`] of them and [`LOW`]'s; and the losses in others.
    hot: BTreeMap<(usize, usize), Hot>,
    cold: u64,
}

impl Ring {
    const fn new() -> Ring {
        Ring { places: VecDeque::new(), events: 0, dropped: 0, hot: BTreeMap::new(), cold: 0 }
    }

    fn heat(&mut self, kind: usize, at: usize, bytes: [u64; 3], ms: u64, copy: (&'static str, u64, u64)) {
        let key = (kind, at / PAGE);
        if self.hot.len() >= HOT && !LOW.contains(&at) && !self.hot.contains_key(&key) {
            self.cold += 1;
            return;
        }
        let hot = self.hot.entry(key).or_insert(Hot { bytes: [0; 3], times: 0, first: ms, last: ms, at, copy });
        (0..3).for_each(|class| hot.bytes[class] += bytes[class]);
        hot.times += 1;
        (hot.last, hot.at, hot.copy) = (ms, at, copy);
    }

    /// The [`TOP`] hottest pages of each kind, a line each.
    fn top(&self, now: u64) -> String {
        let mut text = String::new();
        for (kind, name) in KINDS.iter().enumerate() {
            let mut pages: Vec<_> = self.hot.range((kind, 0)..=(kind, usize::MAX)).collect();
            if pages.is_empty() {
                continue;
            }
            pages.sort_by_key(|(_, hot)| std::cmp::Reverse(hot.bytes.iter().sum::<u64>()));
            text.push_str(&format!(
                "  title writes lost to landings, the hottest of {} pages, {name} ({} losses of any kind in pages not kept):\n",
                pages.len(),
                self.cold
            ));
            for (&(kind, page), hot) in pages.into_iter().take(TOP) {
                text.push_str(&format!("    {}\n", hot.line(kind, page, now)));
            }
        }
        text
    }

    fn push(&mut self, mut event: Event) {
        self.events += 1;
        let joined = |e: &Event| (e.at.min(event.at), (e.at + e.len).max(event.at + event.len));
        let touches = |e: &Event| {
            let (from, to) = joined(e);
            e.kind == event.kind && to - from <= (e.len + event.len).min(NEAR)
        };
        if let Some(i) = self.places.iter().position(touches)
            && let Some(again) = self.places.remove(i)
        {
            let (from, to) = joined(&again);
            (event.at, event.len) = (from, to - from);
            event.times += again.times;
        } else if self.places.len() == KEPT {
            self.places.pop_front();
            self.dropped += 1;
        }
        self.places.push_back(event);
    }

    /// What is kept, then the places near `addresses`, a line each, the last
    /// one first.
    fn near(&self, addresses: &[usize], now: u64, checked: bool) -> String {
        // (Any place that made room was last seen before every one kept.)
        let since = match self.places.front() {
            Some(e) if self.dropped > 0 => format!("only the last {} ms are here", now.saturating_sub(e.ms)),
            _ => "all since the start are here".into(),
        };
        let mut text = format!(
            "  title writes lost to landings: {} seen, {} places kept, {} dropped for newer ones: {since}; a write the copy had taken \
             before is never seen{}{}\n",
            self.events,
            self.places.len(),
            self.dropped,
            if checked { "" } else { "; " },
            if checked { "" } else { UNCHECKED },
        );
        let mut none = true;
        for e in self.places.iter().rev() {
            let away = |a: usize| e.at.saturating_sub(a).max(a.saturating_sub(e.at + e.len - 1));
            let Some(&address) = addresses.iter().min_by_key(|&&a| away(a)) else {
                continue;
            };
            if away(address) <= NEAR {
                none = false;
                let told = e.since_told.map_or("no fence told before".into(), |ms| format!("{ms} ms after some fence was last told"));
                text.push_str(&format!(
                    "  title write lost to a landing: {:#x}+{:#x} ({} times; last {:#x}+{:#x}, {} bytes of it, {} ms ago, {}, in a landing \
                     of flights up to {} (0: not the relay's), {told}), {:#x} from {address:#x}\n",
                    e.at,
                    e.len,
                    e.times,
                    e.last.0,
                    e.last.1,
                    e.last.2,
                    now.saturating_sub(e.ms),
                    KINDS[e.kind],
                    e.flight,
                    away(address),
                ));
            }
        }
        if none {
            text.push_str("  title writes lost to landings: none of the places kept is near a register\n");
        }
        for (&(kind, page), hot) in &self.hot {
            let at = page * PAGE;
            let away = |a: usize| at.saturating_sub(a).max(a.saturating_sub(at + PAGE - 1));
            if let Some(&address) = addresses.iter().min_by_key(|&&a| away(a)).filter(|&&a| away(a) <= NEAR) {
                let line = hot.line(kind, page, now);
                text.push_str(&format!("  title writes lost to landings, page {line}, {:#x} from {address:#x}\n", away(address)));
            }
        }
        text.push_str(&self.top(now));
        text
    }
}

/// For a crash report: the kept places and pages near `addresses`, and the
/// hottest pages; nothing if this is off. The lock is not waited for (the thread that faulted may hold it).
pub fn near(addresses: &[usize]) -> String {
    if !on() {
        return String::new();
    }
    RING.try_lock().map_or("  title writes lost to landings: the places kept were in use, not read\n".into(), |ring| {
        ring.near(addresses, crate::host::now_ms(), CHECKED.load(Relaxed))
    })
}

/// A landing begins; `flight` is the last of it.
pub(crate) fn landing(flight: u64) {
    if on() {
        *LANDING.lock().unwrap_or_else(|e| e.into_inner()) = (flight, Vec::new());
    }
}

/// The title ranges of the landing's pieces whose last fetch was suspect;
/// `checked`: its own fetch is checked.
pub(crate) fn suspects(ranges: impl Iterator<Item = (usize, usize)>, checked: bool) {
    if on() {
        CHECKED.fetch_or(checked, Relaxed);
        LANDING.lock().unwrap_or_else(|e| e.into_inner()).1 = ranges.collect();
    }
}

/// The relay told the title a fence.
pub(crate) fn told() {
    if on() {
        TOLD.store(crate::host::now_ms(), Relaxed);
    }
}

/// The bytes about to be lost at `at`, of one length all three, as (first
/// line, bytes of the lines, lost bytes) per stretch of lines that have some.
fn lost(at: usize, now: &[u8], held: &[u8], title: &[u8]) -> Vec<(usize, usize, u64)> {
    let mut found: Vec<(usize, usize, u64)> = Vec::new();
    let mut from = 0;
    while from < now.len() {
        let to = (from + LINE - (at + from) % LINE).min(now.len());
        let each = now[from..to].iter().zip(&held[from..to]).zip(&title[from..to]);
        // (No branch, at most 64 of them: the compiler does 16 at a time.)
        let bytes: u8 = each.map(|((n, h), t)| u8::from((n != h) & (t != h) & (t != n))).sum();
        if bytes > 0 {
            let line = (at + from) / LINE * LINE;
            match found.last_mut() {
                Some(f) if f.0 + f.1 == line => *f = (f.0, f.1 + LINE, f.2 + u64::from(bytes)),
                _ => found.push((line, LINE, u64::from(bytes))),
            }
        }
        from = to;
    }
    found
}

/// The look at one piece; counted when it goes, if the card had anything new.
pub(crate) struct Look {
    card: bool,
    new: bool,
    kind: usize,
    /// Bytes lost, by class.
    bytes: [u64; 3],
    /// The copy's number (0: not known), its title address and bytes.
    copy: (u64, u64, u64),
}

impl Look {
    /// `card`: the piece was fetched from a copy in the card's memory by the
    /// relay (else of kind "other"); `copy`: what lands. None if this is off.
    pub(crate) fn begin(card: bool, copy: Option<&crate::shadow::Shadow>) -> Option<Look> {
        on().then(|| {
            let copy = copy.map_or((0, 0, 0), |s| (s.id(), s.span().0, s.span().1));
            Look { card, new: false, kind: OTHER, bytes: [0; 3], copy }
        })
    }

    /// What is about to be merged at title address `at`.
    pub(crate) fn compare(&mut self, at: usize, now: &[u8], held: &[u8], title: &[u8]) {
        let mut from = 0;
        while from < now.len() {
            let to = (from + PAGE - (at + from) % PAGE).min(now.len());
            self.compare_page(at + from, &now[from..to], &held[from..to], &title[from..to]);
            from = to;
        }
    }

    /// [`Look::compare`] in one page.
    fn compare_page(&mut self, at: usize, now: &[u8], held: &[u8], title: &[u8]) {
        if now == held {
            return;
        }
        self.new = true;
        let (id, start, len) = self.copy;
        let found = lost(at, now, held, title);
        // (Before this landing is kept: it would be the last one there.)
        let explained = found.first().map(|&(first, ..)| (first, explain(at, now, held, title, id)));
        landed(id, at, now, held, title);
        let Some((first, (bytes, region))) = explained else {
            return;
        };
        let flight = {
            let landing = LANDING.lock().unwrap_or_else(|e| e.into_inner());
            if self.card {
                // shortcut: by title address, so the bytes of another copy of a suspect's count as suspect too
                let suspect = landing.1.iter().any(|&(a, b)| (a..b).contains(&at));
                self.kind = if suspect { SUSPECT } else { PLAIN };
            }
            landing.0
        };
        let ms = crate::host::now_ms();
        let told = TOLD.load(Relaxed);
        let since_told = (told > 0).then(|| ms.saturating_sub(told));
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        ring.heat(self.kind, first, bytes, ms, (region, start, len));
        (0..3).for_each(|class| self.bytes[class] += bytes[class]);
        for (at, len, bytes) in found {
            ring.push(Event { at, len, last: (at, len, bytes), flight, kind: self.kind, ms, since_told, times: 1 });
        }
    }

    /// [`Look::compare`] of `n` bytes, at most a page, whose title memory is
    /// read at `title` (the address the merge uses), as the merge reads it.
    /// False if title memory is not there: to be looked at again before a
    /// merge that is done again.
    ///
    /// # Safety
    /// `now` and `held` as [`crate::safecopy::merge`]'s, `title` as
    /// [`crate::safecopy::copy`]'s source.
    pub(crate) unsafe fn page(&mut self, at: usize, title: *const u8, now: *const u8, held: *const u8, n: usize) -> bool {
        // SAFETY: the caller's. `now` is copied, as the card may be writing
        // it (then the merge may see other bytes than these).
        unsafe {
            if n > 4096 || !crate::safecopy::differ(now, held, n) {
                return true;
            }
            let (mut card, mut there) = ([0u8; 4096], [0u8; 4096]);
            std::ptr::copy_nonoverlapping(now, card.as_mut_ptr(), n);
            let mapped = crate::safecopy::copy(there.as_mut_ptr(), title, n);
            if mapped {
                self.compare(at, &card[..n], std::slice::from_raw_parts(held, n), &there[..n]);
            }
            mapped
        }
    }
}

impl Drop for Look {
    fn drop(&mut self) {
        LOOKED.fetch_add(u64::from(self.new), Relaxed);
        if self.bytes != [0; 3] {
            LOST[self.kind][0].fetch_add(1, Relaxed);
            (0..3).for_each(|class| _ = LOST[self.kind][1 + class].fetch_add(self.bytes[class], Relaxed));
        }
    }
}

/// The frame-rate line.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let looked = LOOKED.swap(0, Relaxed) as f64 / frames;
    // (The whole counts too: a few bytes in five seconds are 0.0 a frame.)
    let mut total = [0; 3];
    let [plain, suspect, other]: [String; 3] = std::array::from_fn(|kind| {
        let [pieces, classes @ ..] = LOST[kind].each_ref().map(|n| n.swap(0, Relaxed));
        (0..3).for_each(|class| total[class] += classes[class]);
        let bytes: u64 = classes.iter().sum();
        if kind == SUSPECT && !CHECKED.load(Relaxed) {
            return UNCHECKED.into();
        }
        let (a, b) = (pieces as f64 / frames, bytes as f64 / frames);
        format!("{} {pieces} pieces {bytes} bytes ({a:.2} and {b:.1} a frame; {})", KINDS[kind], by_class(classes))
    });
    tracing::info!(
        "title writes lost to landings since the last line (VICTORY_CLOBBER=1; only writes the copy had not taken yet; {looked:.0} pieces \
         with something new compared a frame, every one): {plain}; {suspect}; {other}; all bytes by class: {} (title alone: no landing put \
         that byte, so the title or a runtime write that is no landing did; overlap: another copy's landing did, or the title the same value)",
        by_class(total)
    );
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now >= NEXT.load(Relaxed) {
        NEXT.store(now + TOP_MS, Relaxed);
        let top = RING.lock().unwrap_or_else(|e| e.into_inner()).top(now);
        if !top.is_empty() {
            tracing::info!("the hottest pages since the start (VICTORY_CLOBBER=1):\n{top}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only what all three differ in, by lines of title memory.
    #[test]
    fn a_write_is_lost_where_card_held_and_title_all_differ() {
        // Not at a line's start: the first line has 52 bytes of it.
        let at = 0x3320_180c;
        let held = [1u8; 300];
        let (mut now, mut title) = (held, held);
        now[0] = 2; // The card alone.
        title[1] = 3; // The title alone.
        (now[2], title[2]) = (4, 4); // Both, the same.
        assert!(lost(at, &now, &held, &title).is_empty());
        // Both, not the same: the line's last and the next one's first, then
        // one far on, the last byte of all.
        for i in [51, 52, 299] {
            (now[i], title[i]) = (5, 6);
        }
        assert_eq!(lost(at, &now, &held, &title), [(0x3320_1800, 128, 2), (0x3320_1900, 64, 1)]);
        // All of a line: 64 still fit the count.
        assert_eq!(lost(0x1000, &[5; 64], &[1; 64], &[6; 64]), [(0x1000, 64, 64)]);
    }

    /// A page is read as the merge reads it: none of it counts where title
    /// memory is not there.
    #[test]
    fn a_page_is_looked_at_where_title_memory_is_there() {
        assert!(crate::safecopy::on());
        let (now, held, title) = ([7u8; 100], [1u8; 100], [3u8; 100]);
        let mut look = Look { card: true, new: false, kind: OTHER, bytes: [0; 3], copy: (0, 0, 0) };
        // SAFETY: arrays of 100 bytes; nothing is ever at address 16.
        unsafe {
            assert!(look.page(0x7001_0000, title.as_ptr(), held.as_ptr(), held.as_ptr(), 100));
            assert!(!look.page(0x7001_0000, std::ptr::without_provenance(16), now.as_ptr(), held.as_ptr(), 100));
            assert_eq!((look.bytes, look.new), ([0; 3], false));
            assert!(look.page(0x7001_0000, title.as_ptr(), now.as_ptr(), held.as_ptr(), 100));
        }
        // (Their class is not looked at: other tests may hold the tables.)
        assert_eq!((look.bytes.iter().sum(), look.new, look.kind), (100u64, true, PLAIN));
    }

    fn event(at: usize) -> Event {
        Event { at, len: 64, last: (at, 64, 4), flight: 9, kind: SUSPECT, ms: 100, since_told: Some(3), times: 1 }
    }

    /// What landings put in a byte is kept by copy, until it is forgotten.
    #[test]
    fn lost_bytes_are_classed_by_what_landings_put_there() {
        let mut line = Landings::default().line(0);
        line.put(2, 0b1111, 0, &[3; 4]);
        line.put(3, 0b1100, 2, &[4; 2]);
        let classes = |line: &Line, t| [0, 1, 2, 3, 4].map(|i| line.class(i, t, 1));
        // Another copy's byte: what it put there, and nobody after it.
        assert_eq!(classes(&line, 3), [OVERLAP, OVERLAP, ALONE, ALONE, ALONE]);
        assert_eq!(classes(&line, 4), [ALONE, ALONE, OVERLAP, OVERLAP, ALONE]);
        // This copy's own, or whose is not known.
        assert_eq!((line.class(0, 3, 2), line.class(0, 3, 0), line.class(0, 5, 2)), (UNKNOWN, UNKNOWN, ALONE));
        line.put(0, 0b1, 0, &[3]);
        assert_eq!(classes(&line, 3)[..2], [UNKNOWN, OVERLAP]);
        // A fourth has no room, until one of the three has nothing left there.
        line.put(4, 0b1_0000, 4, &[3]);
        line.put(5, 0b10_0000, 5, &[3]);
        assert_eq!((line.more, line.class(5, 3, 1), line.class(5, 4, 1)), (0b10_0001, UNKNOWN, ALONE));
        line.put(5, 0b1100, 2, &[3; 2]);
        assert_eq!(classes(&line, 3), [UNKNOWN, OVERLAP, OVERLAP, OVERLAP, OVERLAP]);

        // The oldest are forgotten: not known there, until one lands again.
        let mut shard = Landings::default();
        (0..=2 * LINES).for_each(|i| shard.keep(i * LINE, line));
        assert_eq!((shard.young.len(), shard.old.len()), (1, LINES));
        let mut first = shard.line(0);
        assert_eq!((classes(&first, 3), shard.line(LINES * LINE).gone, shard.line((2 * LINES + 1) * LINE).gone), ([UNKNOWN; 5], 0, 0));
        first.put(2, 1, 0, &[3]);
        assert_eq!(classes(&first, 3)[..2], [OVERLAP, UNKNOWN]);
        // One kept again meanwhile is not forgotten.
        shard.keep(LINES * LINE, line);
        (0..LINES).for_each(|i| shard.keep((3 * LINES + i) * LINE, line));
        assert_eq!((shard.line(LINES * LINE).gone, shard.line((LINES + 1) * LINE).gone), (0, u64::MAX));
    }

    /// Two copies of the same bytes: what the other one landed is overlap,
    /// what the title wrote beside it in the same 64 bytes is not.
    #[test]
    fn a_title_write_beside_another_copys_landing_is_the_titles() {
        let at = 0x6200_0ff0;
        let mut title = [0u8; 64];
        // Copy 2 lands floats, over two lines; then the title writes a
        // counter before them, which copy 2 takes.
        let mut floats = title;
        floats[12..20].fill(7);
        landed(2, at, &floats, &title, &title);
        title = floats;
        title[4] = 5;
        // Copy 1 lands over both, having taken neither; in one part or two.
        let (now, held) = ([9u8; 64], [0u8; 64]);
        let class = |from: usize, to: usize| {
            let [alone, overlap, unknown] = explain(at + from, &now[from..to], &held[from..to], &title[from..to], 1).0;
            // (Other tests hold the tables now and then: not known then.)
            [alone + unknown, overlap]
        };
        assert_eq!((class(0, 16), class(16, 64)), ([1, 4], [0, 4]));
        landed(1, at, &now[..8], &held[..8], &title[..8]);
        assert_eq!(class(8, 16), [0, 4]);
        // What title memory has already is no landing's.
        landed(1, at + 16, &title[16..20], &held[16..20], &title[16..20]);
        assert_eq!(class(16, 20), [0, 4]);
    }

    /// The hottest pages of a kind, most bytes first, and those near.
    #[test]
    fn the_hottest_pages_are_told() {
        let mut ring = Ring::new();
        assert_eq!(ring.top(0), "");
        for page in 0..TOP + 2 {
            ring.heat(PLAIN, 0x5000_0000 + page * PAGE, [0, 0, 1 + page as u64], 1000, ("window", 0x5000_0000, 0x40_0000));
        }
        ring.heat(PLAIN, 0x3320_1800, [100, 0, 0], 1500, ("buffer", 0x2d73_0000, 0xae0_0000));
        ring.heat(PLAIN, 0x3320_1840, [0, 3, 0], 61_500, ("buffer", 0x2d73_0000, 0xae0_0000));
        let top = ring.top(62_000);
        let lines: Vec<&str> = top.lines().collect();
        assert_eq!(lines.len(), 1 + TOP);
        assert!(lines[0].ends_with("the hottest of 15 pages, plain landing (0 losses of any kind in pages not kept):"));
        assert_eq!(
            lines[1],
            "    0x33201000 (low graphics heap): 103 bytes (title alone 100, overlap 3, unknown 0) in 2 times, 1.5 s to 61.5 s (now 62.0 s), \
             last from 0x33201840, plain landing, buffer 0x2d730000+0xae00000"
        );
        assert!(lines[2].starts_with("    0x5000d000: 14 bytes (title alone 0, overlap 0, unknown 14)"));
        let near = ring.near(&[0x3321_1fff], 62_000, true);
        assert!(near.contains("title writes lost to landings, page 0x33201000 (low") && near.contains(", 0x10000 from 0x33211fff\n"));
        assert!(near.ends_with(&top) && !ring.near(&[0x3321_2000], 0, true).contains(", page "));
        // No room for another page: counted.
        for page in 0..HOT {
            ring.heat(OTHER, page * PAGE, [1, 0, 0], 0, ("copy", 0, 0));
        }
        assert_eq!((ring.hot.len(), ring.cold), (HOT, 15));
        // Of the low graphics heap: always.
        ring.heat(OTHER, LOW.start, [1, 0, 0], 0, ("copy", 0, 0));
        assert_eq!((ring.hot.len(), ring.cold), (HOT + 1, 15));
    }

    #[test]
    fn the_ring_keeps_the_last_places_and_tells_those_near() {
        let mut ring = Ring::new();
        for i in 0..KEPT {
            ring.push(event(0x1000_0000 + i * 0x10_0000));
        }
        assert!(ring.near(&[], 350, true).contains(" 64 seen, 64 places kept, 0 dropped for newer ones: all since the start are here;"));
        ring.push(event(0x1000_0000 + KEPT * 0x10_0000));
        // The first one made room; the second, seen again, is the last now.
        assert_eq!((ring.places.len(), ring.places[0].at), (KEPT, 0x1010_0000));
        ring.push(event(0x1010_0000));
        assert_eq!((ring.places.len(), ring.places[0].at, ring.places[KEPT - 1].times), (KEPT, 0x1020_0000, 2));
        let text = ring.near(&[8, 0x1010_0040 + 15, usize::MAX], 350, false);
        assert_eq!(
            text,
            "  title writes lost to landings: 66 seen, 64 places kept, 1 dropped for newer ones: only the last 250 ms are here; a write \
             the copy had taken before is never seen; suspect fetches not checked (VICTORY_FETCH_CHECK=1 does, on the copy queue)\n  \
             title write lost to a landing: 0x10100000+0x40 (2 times; last 0x10100000+0x40, 4 bytes of it, 250 ms ago, piece whose last \
             fetch was suspect, in a landing of flights up to 9 (0: not the relay's), 3 ms after some fence was last told), 0x10 from \
             0x1010004f\n"
        );
        assert!(ring.near(&[0x1010_0020], 350, true).contains(" 0x0 from 0x10100020"));
        for none in [&[0x1010_0000 - NEAR - 1][..], &[]] {
            assert!(ring.near(none, 350, true).ends_with(" never seen\n  title writes lost to landings: none of the places kept is near a register\n"));
        }
    }

    /// A stretch that comes a page at a time is one place, up to a limit.
    #[test]
    fn what_touches_a_place_kept_joins_it() {
        let mut ring = Ring::new();
        for page in 0..2 * NEAR / 4096 {
            ring.push(Event { len: 4096, ..event(0x1000_0000 + page * 4096) });
        }
        // (Part of the second one again: nothing is lost of it.)
        ring.push(event(0x1001_0040));
        let places: Vec<_> = ring.places.iter().map(|e| (e.at, e.len, e.last.0, e.times)).collect();
        assert_eq!(places, [(0x1000_0000, NEAR, 0x1000_f000, 16), (0x1001_0000, NEAR, 0x1001_0040, 17)]);
        // Another kind's, and one line apart.
        ring.push(Event { kind: PLAIN, ..event(0x1000_0000) });
        ring.push(event(0x1002_0040));
        assert_eq!((ring.places.len(), ring.events, ring.dropped), (4, 35, 0));
    }

    /// What a page costs (ignored: a measurement).
    #[test]
    #[ignore]
    fn look_costs() {
        assert!(crate::safecopy::on());
        const PAGES: usize = 24 << 8;
        let (mut now, held, title) = (vec![1u8; PAGES << 12], vec![1u8; PAGES << 12], vec![1u8; PAGES << 12]);
        for what in ["equal", "new", "new and lost"] {
            let title = if what == "new and lost" { vec![3u8; PAGES << 12] } else { title.clone() };
            if what != "equal" {
                now.iter_mut().step_by(256).for_each(|b| *b = 2);
            }
            let mut best = f64::MAX;
            for _ in 0..5 {
                let started = std::time::Instant::now();
                let mut look = Look { card: true, new: false, kind: OTHER, bytes: [0; 3], copy: (1, 0, 0) };
                for p in (0..PAGES).map(|p| p << 12) {
                    // SAFETY: a page of each.
                    unsafe { look.page(title.as_ptr().addr() + p, title.as_ptr().add(p), now.as_ptr().add(p), held.as_ptr().add(p), 4096) };
                }
                best = best.min(started.elapsed().as_secs_f64());
            }
            println!("{what}: {:.0} ns a page", best * 1e9 / PAGES as f64);
        }
    }
}
