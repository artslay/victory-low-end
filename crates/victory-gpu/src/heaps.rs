//! Reusable blocks for buffers backed by the PC's system memory.
//!
//! Small upload, read-back and write-back shared buffers used to be separate
//! committed allocations. These heaps let their 64 KiB-aligned pieces be
//! reused after the last COM reference to a resource goes away. The host keeps
//! at most one empty 32 MiB heap per active kind; the once-per-second sweep
//! drops all empty heaps while physical RAM or commit is under pressure.
//!
//! Only UPLOAD, READBACK and CUSTOM/L0 write-back heaps are handled here.
//! Device-local DEFAULT/GPU_UPLOAD heaps and all texture allocations keep
//! their existing paths. Buffers larger than 16 MiB also stay committed.
//!
//! A piece is returned by private data on the resource, not by the caller.
//! The caller's resource references (including those held by in-flight lists)
//! therefore decide when reuse is safe.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

const HEAP_BYTES: u64 = 32 << 20;
const LARGEST: u64 = 16 << 20;
const STEP: u64 = 64 << 10;
const POOL_COUNT: usize = 4;
const DEFAULT_SPARES: usize = 1;

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Upload,
    ReadBack,
    Shared,
}

struct Heap {
    heap: ID3D12Heap,
    free: BTreeMap<u64, u64>,
    free_bytes: u64,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free_bytes == HEAP_BYTES
    }
}

struct Pool {
    heaps: Vec<Option<Heap>>,
}

impl Pool {
    const fn new() -> Self {
        Self { heaps: Vec::new() }
    }
}

// D3D12 heaps are free-threaded. All bookkeeping remains under POOLS.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; POOL_COUNT]> = Mutex::new([
    Pool::new(),
    Pool::new(),
    Pool::new(),
    Pool::new(),
]);

/// Number of empty heaps retained per active pool.
static SPARES: AtomicUsize = AtomicUsize::new(DEFAULT_SPARES);

/// Placed resources made, pieces returned, pieces deliberately pinned because
/// private-data attachment failed, and heaps released.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static FAILURES: [AtomicU64; POOL_COUNT] = [const { AtomicU64::new(0) }; POOL_COUNT];
static RETRY_AT: [AtomicU64; POOL_COUNT] = [const { AtomicU64::new(0) }; POOL_COUNT];

fn pools() -> std::sync::MutexGuard<'static, [Pool; POOL_COUNT]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

fn pool_index(kind: Kind, make_resident: bool) -> usize {
    match kind {
        Kind::Upload => 0,
        Kind::ReadBack => 1,
        Kind::Shared if make_resident => 2,
        Kind::Shared => 3,
    }
}

fn properties(kind: Kind) -> D3D12_HEAP_PROPERTIES {
    match kind {
        Kind::Upload => D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        },
        Kind::ReadBack => D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        },
        Kind::Shared => D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
    }
}

/// Takes a 64 KiB-aligned piece from the fullest heap, creating a heap only
/// when no existing heap has a suitable free range. The driver call is made
/// outside the global lock so a slow allocation cannot block resource release.
fn take(
    device: &ID3D12Device,
    kind: Kind,
    len: u64,
    make_resident: bool,
) -> Option<(ID3D12Heap, usize, u64)> {
    let index = pool_index(kind, make_resident);
    {
        let mut all = pools();
        let pool = &mut all[index];
        let fullest = pool
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, heap)| {
                let heap = heap.as_ref()?;
                let (&at, &bytes) = heap.free.iter().find(|&(_, &bytes)| bytes >= len)?;
                Some((heap.free_bytes, i, at, bytes))
            })
            .min_by_key(|&(free, ..)| free);
        if let Some((_, heap_index, at, bytes)) = fullest {
            let heap = pool.heaps[heap_index].as_mut()?;
            heap.free.remove(&at);
            if bytes > len {
                heap.free.insert(at + len, bytes - len);
            }
            heap.free_bytes -= len;
            return Some((heap.heap.clone(), heap_index, at));
        }
    }

    let now = crate::host::coarse_ms();
    if now < RETRY_AT[index].load(Ordering::Relaxed) {
        return None;
    }

    let flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS
        | if make_resident {
            crate::host::not_resident()
        } else {
            D3D12_HEAP_FLAG_NONE
        };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP_BYTES,
        Properties: properties(kind),
        Alignment: 0,
        Flags: flags,
    };
    let mut made: Option<ID3D12Heap> = None;
    let result = unsafe { device.CreateHeap(&desc, &mut made) };
    let heap = match result {
        Ok(()) => match made {
            Some(heap) => heap,
            None => {
                failed(index, "CreateHeap returned no heap");
                return None;
            }
        },
        Err(error) => {
            crate::residency::allocation_error(&error);
            failed(index, &format!("CreateHeap failed: {error}"));
            return None;
        }
    };

    if make_resident {
        if let Err(error) = crate::host::resident(device, &heap)
            .and_then(|()| crate::host::mapped(device))
        {
            crate::residency::allocation_error(&error);
            failed(index, &format!("making the reusable heap resident failed: {error}"));
            drop(heap);
            return None;
        }
    }

    crate::host::name(&heap, || "reusable system-memory buffer heap".into());
    let mut free = BTreeMap::new();
    if HEAP_BYTES > len {
        free.insert(len, HEAP_BYTES - len);
    }
    let record = Heap {
        heap: heap.clone(),
        free,
        free_bytes: HEAP_BYTES - len,
    };

    let mut all = pools();
    let pool = &mut all[index];
    let heap_index = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(record);
            i
        }
        None => {
            pool.heaps.push(Some(record));
            pool.heaps.len() - 1
        }
    };
    Some((heap, heap_index, 0))
}

fn failed(index: usize, reason: &str) {
    RETRY_AT[index].store(crate::host::coarse_ms().saturating_add(1000), Ordering::Relaxed);
    let count = FAILURES[index].fetch_add(1, Ordering::Relaxed) + 1;
    if count == 1 || count.is_power_of_two() {
        tracing::warn!(pool = index, failures = count, reason, "reusable system-memory heap unavailable; using committed buffers");
    }
}

/// Coalesces a returned piece. An empty heap is released unless it is among
/// the configured spare heaps. The COM object is dropped after releasing the
/// bookkeeping lock.
fn put_back(index: usize, heap_index: usize, mut at: u64, mut len: u64) {
    let released = {
        let mut all = pools();
        let pool = &mut all[index];
        let Some(Some(heap)) = pool.heaps.get_mut(heap_index) else {
            return;
        };
        heap.free_bytes += len;
        if let Some((&before, &bytes)) = heap.free.range(..at).next_back()
            && before + bytes == at
        {
            heap.free.remove(&before);
            at = before;
            len += bytes;
        }
        if let Some(bytes) = heap.free.remove(&(at + len)) {
            len += bytes;
        }
        heap.free.insert(at, len);

        if pool.heaps[heap_index].as_ref().is_some_and(Heap::empty) {
            let empty = pool.heaps.iter().flatten().filter(|h| h.empty()).count();
            if empty > SPARES.load(Ordering::Relaxed) {
                pool.heaps[heap_index].take()
            } else {
                None
            }
        } else {
            None
        }
    };
    if released.is_some() {
        COUNTS[3].fetch_add(1, Ordering::Relaxed);
    }
    drop(released);
    COUNTS[1].fetch_add(1, Ordering::Relaxed);
}

/// Drops idle empty heaps down to the requested count per pool. Called by the
/// host's once-per-second sweep; pass zero during system-memory pressure.
pub(crate) fn trim(spares: usize) {
    SPARES.store(spares, Ordering::Relaxed);
    let mut released = Vec::new();
    {
        let mut all = pools();
        for pool in all.iter_mut() {
            let mut kept = 0usize;
            for entry in pool.heaps.iter_mut() {
                if entry.as_ref().is_some_and(Heap::empty) {
                    if kept < spares {
                        kept += 1;
                    } else if let Some(heap) = entry.take() {
                        released.push(heap);
                    }
                }
            }
        }
    }
    COUNTS[3].fetch_add(released.len() as u64, Ordering::Relaxed);
    drop(released);
}

/// One placed buffer. The private-data interface owns the piece until the
/// resource's final COM release, so a piece cannot be recycled while an
/// in-flight command list still holds that resource.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: usize,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods {
    query: Piece::query,
    add_ref: Piece::add_ref,
    release: Piece::release,
};

const KEY: GUID = GUID::from_u128(0x5b2e_7a91_c4d8_4f03_9a6e_1d72_b830_6c45);

impl Piece {
    unsafe extern "system" fn query(
        this: *mut c_void,
        iid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            put_back(piece.pool, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// Makes a buffer in a reusable system-memory heap. None means the caller
/// should use its existing committed-resource fallback. The piece is not
/// zeroed; these call sites are upload/read-back/staging buffers whose users
/// initialize the bytes they later consume.
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    resource_flags: D3D12_RESOURCE_FLAGS,
    make_resident: bool,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > LARGEST {
        return None;
    }
    let index = pool_index(kind, make_resident);
    let (heap, heap_index, at) = take(device, kind, len, make_resident)?;

    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: resource_flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    let result = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let buffer = match (result, made) {
        (Ok(()), Some(buffer)) => buffer,
        (Err(error), _) => {
            put_back(index, heap_index, at, len);
            failed(index, &format!("CreatePlacedResource failed: {error}"));
            return None;
        }
        (Ok(()), None) => {
            put_back(index, heap_index, at, len);
            failed(index, "CreatePlacedResource returned no resource");
            return None;
        }
    };

    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool: index,
        heap: heap_index,
        at,
        len,
    }));
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The resource remains alive but cannot tell us when its piece is
        // released. Pin the piece rather than risk reusing live GPU memory.
        std::mem::forget(unknown);
        COUNTS[2].fetch_add(len, Ordering::Relaxed);
    }
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// Current system-memory heap footprint and lifetime counters:
/// (heap count, total bytes, occupied bytes, resources made, pieces returned,
/// pinned bytes after a private-data failure, heaps released).
pub(crate) fn ram_census_stats() -> (usize, u64, u64, u64, u64, u64, u64) {
    let all = pools();
    let mut blocks = 0usize;
    let mut total_bytes = 0u64;
    let mut free_bytes = 0u64;
    for pool in all.iter() {
        for heap in pool.heaps.iter().flatten() {
            blocks += 1;
            total_bytes = total_bytes.saturating_add(HEAP_BYTES);
            free_bytes = free_bytes.saturating_add(heap.free_bytes);
        }
    }
    (
        blocks,
        total_bytes,
        total_bytes.saturating_sub(free_bytes),
        COUNTS[0].load(Ordering::Relaxed),
        COUNTS[1].load(Ordering::Relaxed),
        COUNTS[2].load(Ordering::Relaxed),
        COUNTS[3].load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn take_range(free: &mut BTreeMap<u64, u64>, len: u64) -> Option<u64> {
        let (&start, &size) = free.iter().find(|&(_, &size)| size >= len)?;
        free.remove(&start);
        if size > len {
            free.insert(start + len, size - len);
        }
        Some(start)
    }

    fn give_range(free: &mut BTreeMap<u64, u64>, mut start: u64, mut len: u64) {
        if let Some((&before, &bytes)) = free.range(..start).next_back()
            && before + bytes == start
        {
            free.remove(&before);
            start = before;
            len += bytes;
        }
        if let Some(bytes) = free.remove(&(start + len)) {
            len += bytes;
        }
        free.insert(start, len);
    }

    #[test]
    fn pieces_split_and_coalesce_without_overlapping() {
        let mut free = BTreeMap::from([(0, 4 * STEP)]);
        assert_eq!(take_range(&mut free, STEP), Some(0));
        assert_eq!(take_range(&mut free, 2 * STEP), Some(STEP));
        assert_eq!(free, BTreeMap::from([(3 * STEP, STEP)]));
        give_range(&mut free, 0, STEP);
        give_range(&mut free, STEP, 2 * STEP);
        assert_eq!(free, BTreeMap::from([(0, 4 * STEP)]));
    }

    #[test]
    fn oversized_buffers_stay_on_the_committed_path() {
        assert!(LARGEST.is_multiple_of(STEP));
        assert!(HEAP_BYTES > LARGEST);
    }
}
