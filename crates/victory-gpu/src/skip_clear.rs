//! `VICTORY_SKIP_CLEAR=1`: the images a skipped dispatch would have written
//! are cleared to "nothing here" (see `draw::State::clear_skipped_outputs`).
//!
//! Skipping the clouds and fog programs (the mod menu's fog groups) saves
//! 15-25 ms a frame on an RX 580, but their volume is then never written and
//! the passes that still read it (translucent glass takes the air's light
//! behind it) show coloured garbage that builds up. Cleared, the volume says
//! "no light in the air, all light through": glass is plain glass.
//!
//! A clear needs the view in a heap the shaders do not see as well: a ring of
//! such views is kept here, written just before each clear (the clear reads
//! it when it is recorded).

use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_SKIP_CLEAR");
        if on {
            tracing::info!("skipped dispatches clear the images they would write (VICTORY_SKIP_CLEAR)");
        }
        on
    })
}

/// The value an image of this description is cleared to, if it is one this
/// clears: a plain (not array) 2D or 3D float or normalized image the
/// shaders may write.
pub(crate) fn value(desc: &D3D12_RESOURCE_DESC) -> Option<[f32; 4]> {
    // Only volumes (the air's light the glass reads). 2D images are left:
    // among them the sky's transmittance table and the clouds' shadow map,
    // which cleared to 0 put out the sun (a black screen, run simo61).
    let volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    if !volume || (desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) == 0 {
        return None;
    }
    match desc.Format {
        // Light scattered in the air, or its density: none.
        DXGI_FORMAT_R11G11B10_FLOAT
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R8G8B8A8_UNORM => Some([0.0; 4]),
        // Scattered light with transmittance in alpha: none, all through.
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT => Some([0.0, 0.0, 0.0, 1.0]),
        // Coloured transmittance (unorm, 0-1): all light through.
        DXGI_FORMAT_R10G10B10A2_UNORM => Some([1.0; 4]),
        _ => None,
    }
}

/// Whether `resource` was not cleared yet this frame (and is now counted).
pub(crate) fn first_this_frame(resource: usize) -> bool {
    static SEEN: Mutex<(u64, Option<HashSet<usize>>)> = Mutex::new((u64::MAX, None));
    let frame = crate::frame::current();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.0 != frame {
        seen.0 = frame;
        seen.1.get_or_insert_with(HashSet::new).clear();
    }
    seen.1.get_or_insert_with(HashSet::new).insert(resource)
}

struct Ring {
    heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
}

// SAFETY: the heap is only written through `cpu_view`, one slot at a time
// (slots taken by an atomic counter); D3D12 heaps are free-threaded.
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

const RING: u32 = 4096;

fn ring() -> Option<&'static Ring> {
    static RING_HEAP: OnceLock<Option<Ring>> = OnceLock::new();
    RING_HEAP
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: a live device; a heap the shaders do not see.
            unsafe {
                let heap: ID3D12DescriptorHeap = host
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: RING,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                        NodeMask: 0,
                    })
                    .ok()?;
                let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
                Some(Ring { heap, start, step })
            }
        })
        .as_ref()
}

/// The whole image's unordered view, written to the next slot of the ring.
pub(crate) fn cpu_view(resource: &ID3D12Resource, desc: &D3D12_RESOURCE_DESC) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let ring = ring()?;
    let _ = &ring.heap;
    let slot = NEXT.fetch_add(1, Ordering::Relaxed) % RING;
    let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: ring.start + slot as usize * ring.step };
    let view = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: desc.Format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: u32::MAX },
            },
        }
    } else {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: desc.Format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        }
    };
    let host = crate::host::host()?;
    // SAFETY: a live resource that allows unordered access (`value`), a slot
    // of our own heap.
    unsafe { host.device.CreateUnorderedAccessView(resource, None, Some(&view), cpu) };
    Some(cpu)
}

/// Logs each (program, place) once: what it holds and whether it is cleared.
pub(crate) fn note(program: &str, at: (u8, u32), desc: &D3D12_RESOURCE_DESC, cleared: bool) {
    static SEEN: Mutex<Option<HashSet<(String, u8, u32)>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.get_or_insert_with(HashSet::new).insert((program.to_owned(), at.0, at.1)) {
        return;
    }
    tracing::info!(
        program,
        slot = at.0,
        offset = at.1,
        format = desc.Format.0,
        dimension = desc.Dimension.0,
        width = desc.Width,
        height = desc.Height,
        depth = desc.DepthOrArraySize,
        cleared,
        "skip clear"
    );
}
