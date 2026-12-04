//! What holds the card's memory, by name (`VICTORY_VRAM_LEDGER=1`; off by
//! default): every resource the host names (`host::name`) is counted with
//! its bytes under its name with the digits left out, on the card (default
//! heap) or in the PC's memory, until it goes. Every ten seconds the largest
//! names are logged ([`log`]). For 4 GB cards: which of our resources fill
//! the card when the overlay says "other". What no one names is not here;
//! the census line's "in use" against the ledger's sum says how much.
//!
//! Textures cut from pool blocks are counted both as the block's heap (if
//! named) and as themselves; the pool's blocks are on the census line.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VRAM_LEDGER").is_some_and(|v| v == "1"))
}

#[derive(Default, Clone, Copy)]
struct Sum {
    count: u64,
    bytes: u64,
}

#[derive(Default)]
struct Ledger {
    /// By (name without digits, on the card).
    by_name: HashMap<(String, bool), Sum>,
    /// By object: the key it was counted under and its bytes.
    by_object: HashMap<usize, ((String, bool), u64)>,
}

static LEDGER: Mutex<Option<Ledger>> = Mutex::new(None);

fn with<T>(f: impl FnOnce(&mut Ledger) -> T) -> T {
    f(LEDGER.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Ledger::default))
}

/// `text` with every run of digits as one `#`, at most 60 characters.
fn kind(text: &str) -> String {
    let mut out = String::with_capacity(text.len().min(60));
    let mut digit = false;
    for c in text.chars() {
        if c.is_ascii_digit() {
            if !digit {
                out.push('#');
            }
            digit = true;
        } else {
            out.push(c);
            digit = false;
        }
        if out.len() >= 60 {
            break;
        }
    }
    out
}

/// Counts `resource` under `text` until it goes.
pub(crate) fn add(resource: &ID3D12Resource, text: &str) {
    let Ok(object) = resource.cast::<ID3D12Object>() else { return };
    let raw = object.as_raw() as usize;
    // SAFETY: a live resource.
    let desc = unsafe { resource.GetDesc() };
    let bytes = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Width
    } else {
        crate::host::made_host()
            // SAFETY: a plain query.
            .map_or(0, |h| unsafe { h.device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes)
    };
    if bytes == 0 || bytes == u64::MAX {
        return;
    }
    // Placed and reserved resources fail the query: their heap is not
    // known here, counted as the card's.
    let mut props = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: plain query into our structure.
    let card = unsafe { resource.GetHeapProperties(Some(&mut props), None) }.is_err()
        || match props.Type {
            D3D12_HEAP_TYPE_DEFAULT => true,
            D3D12_HEAP_TYPE_CUSTOM => props.MemoryPoolPreference == D3D12_MEMORY_POOL_L1,
            _ => false,
        };
    let key = (kind(text), card);
    let first = with(|l| {
        if let Some((old, old_bytes)) = l.by_object.remove(&raw) {
            // Named again: moved to the new name.
            if let Some(s) = l.by_name.get_mut(&old) {
                s.count = s.count.saturating_sub(1);
                s.bytes = s.bytes.saturating_sub(old_bytes);
            }
            l.by_object.insert(raw, (key.clone(), bytes));
            let s = l.by_name.entry(key).or_default();
            s.count += 1;
            s.bytes += bytes;
            false
        } else {
            l.by_object.insert(raw, (key.clone(), bytes));
            let s = l.by_name.entry(key).or_default();
            s.count += 1;
            s.bytes += bytes;
            true
        }
    });
    if first {
        watch(&object, raw);
    }
}

fn gone(raw: usize) {
    with(|l| {
        if let Some((key, bytes)) = l.by_object.remove(&raw)
            && let Some(s) = l.by_name.get_mut(&key)
        {
            s.count = s.count.saturating_sub(1);
            s.bytes = s.bytes.saturating_sub(bytes);
        }
    });
}

/// Logs the largest names on the card and in the PC's memory, every ten
/// seconds at most; `used` is what the system says the card holds for us.
pub(crate) fn log(used: u64) {
    use std::sync::atomic::AtomicU64;
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now.saturating_sub(last) < 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let (mut card, mut pc): (Vec<_>, Vec<_>) = with(|l| {
        l.by_name.iter().filter(|(_, s)| s.count > 0).map(|((n, c), s)| (n.clone(), *c, *s)).partition(|(_, c, _)| *c)
    });
    card.sort_by(|a, b| b.2.bytes.cmp(&a.2.bytes));
    pc.sort_by(|a, b| b.2.bytes.cmp(&a.2.bytes));
    let total = |v: &[(String, bool, Sum)]| v.iter().map(|(_, _, s)| s.bytes).sum::<u64>();
    let list = |v: &[(String, bool, Sum)], most: usize| {
        v.iter()
            .take(most)
            .map(|(n, _, s)| format!("{} MB {}x \"{}\"", s.bytes >> 20, s.count, n))
            .collect::<Vec<_>>()
            .join("; ")
    };
    let card_total = total(&card);
    tracing::info!(
        "VRAM ledger: the card holds {} MB for us, named resources on it {} MB, unnamed or not ours about {} MB; largest on the card: {}",
        used >> 20,
        card_total >> 20,
        used.saturating_sub(card_total) >> 20,
        list(&card, 18)
    );
    tracing::info!("VRAM ledger, in the PC's memory: {} MB named; largest: {}", total(&pc) >> 20, list(&pc, 8));
}

#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    object: usize,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}
static NOTICE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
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
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Notice>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Notice>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let notice = Box::from_raw(this.cast::<Notice>());
            gone(notice.object);
        }
        left
    }
}

/// Has the ledger told when `object` goes: an object of ours in its
/// private data, released with it.
fn watch(object: &ID3D12Object, raw: usize) {
    const KEY: GUID = GUID::from_u128(0x7e4b2a91_3c6d_4f08_a1b2_9d5e60c3f417);
    let notice = Box::into_raw(Box::new(Notice { methods: &NOTICE.0, references: AtomicU32::new(1), object: raw }));
    // SAFETY: a COM object of ours with one reference, which this drops; the
    // object takes its own.
    unsafe {
        let notice = IUnknown::from_raw(notice.cast());
        if object.SetPrivateDataInterface(&KEY, &notice).is_err() {
            drop(notice);
        }
    }
}
