//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod lightprobe;
#[cfg(windows)]
mod texlate;
#[cfg(windows)]
mod texstore;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "clobber-diagnostics"))]
pub mod clobber;
#[cfg(windows)]
mod copy_census;
pub mod ram_census;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
pub mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
#[cfg(windows)]
mod draw_map;
pub mod dxgi;
#[cfg(windows)]
pub mod external;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod ledger;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod igpu_fg;
#[cfg(all(windows, feature = "framegen"))]
mod framegen;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod masked;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
pub mod port_descriptors;
#[cfg(windows)]
mod port_journal;
#[cfg(windows)]
mod land;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(windows)]
mod prep_parts;
#[cfg(windows)]
mod thread_cpu;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
mod fetchmem;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod skip_clear;
#[cfg(windows)]
mod tiles;
pub mod signature;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(all(windows, feature = "title-timing"))]
pub mod titletime;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
pub mod recomp_mem;
#[cfg(windows)]
mod texback;
#[cfg(windows)]
mod wc;
#[cfg(windows)]
pub use wc::title_memory_protection;

#[cfg(windows)]
pub use host::{on_failure, set_title_dir};
pub use pipeline::{bvh_builder_enabled, skip_bvh_builder_rt_off};

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}
#[cfg(windows)]
pub use cores::title_affinity;
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use watch::{
    kernel_writing, title_memory_allocated, title_memory_freed, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_splitting, title_memory_unmapping, title_memory_written,
    writing as kernel_will_write,
};

/// Sound given while the title runs (0: as `VICTORY_AUDIO` says, 1: off, 2:
/// on), by the line `@audio=<0|1>` of the file `VICTORY_SKIP_FILE` names.
static LIVE_AUDIO: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The line `@audio=<0|1>` of `text`.
pub(crate) fn read_live_audio(text: &str) {
    let given = text.lines().find_map(|l| l.trim().strip_prefix("@audio=")?.trim().parse::<u8>().ok());
    let v = match given {
        Some(0) => 1,
        Some(1) => 2,
        _ => 0,
    };
    LIVE_AUDIO.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether audio decoding (XMA + Opus APU) is enabled (`VICTORY_AUDIO=off|0`
/// disables decoding and outputs silence without stalling the title).
pub fn audio_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match LIVE_AUDIO.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_AUDIO").map_or(true, |v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        });
        if !on {
            tracing::info!("VICTORY_AUDIO=off: XMA + Opus decoding skipped (silence fast path)");
        }
        on
    })
}

/// CPU-count-derived worker thread profile (`VICTORY_CPU_PROFILE=1`; default OFF).
#[cfg(windows)]
pub use cores::{CpuProfile, cpu_profile};
