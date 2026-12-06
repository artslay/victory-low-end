//! One-line RAM & VRAM census (`VICTORY_RAM_CENSUS=1`, default OFF).
//!
//! Measures all 13 items from Wyrchik's RAM audit (credit: Wyrchik) alongside
//! the 4 ported `cool_fox` VRAM switches (`VICTORY_TEXTURE_DROP_MIPS`,
//! `VICTORY_TEXTURE_COMPACT`, `VICTORY_CARD_BUFFERS_OVER_LINE`,
//! `VICTORY_STAGING_LIMITS`) and process/DXGI totals, so a single run shows
//! which items exceed ~100 MB before turning any fix switch on by default.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const PAGE_BYTES: u64 = 64 << 10;

/// Whether the periodic RAM/VRAM census line is enabled (`VICTORY_RAM_CENSUS=1`; default OFF).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAM_CENSUS").is_some_and(|v| v == "1"))
}

fn period_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_RAM_CENSUS_SEC")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(10)
            .clamp(1, 300)
            * 1000
    })
}

/// Wyrchik items #8 & #9 (`victory-hle::modules::xmem` physical-page counters, in 64 KiB pages):
/// `[0] live_committed`, `[1] live_freed_still_committed`, `[2] mem_reset_done`,
/// `[3] mem_reset_skipped_alias`, `[4] mem_reset_skipped_no_window`.
static XMEM: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub fn note_xmem_commit(pages: u64) {
    if pages > 0 {
        XMEM[0].fetch_add(pages, Ordering::Relaxed);
    }
}

pub fn note_xmem_freed_committed(pages: u64) {
    if pages > 0 {
        XMEM[1].fetch_add(pages, Ordering::Relaxed);
    }
}

pub fn note_xmem_section_closed(committed_pages: u64, freed_committed_pages: u64) {
    if committed_pages > 0 {
        let _ = XMEM[0].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some(v.saturating_sub(committed_pages))
        });
    }
    if freed_committed_pages > 0 {
        let _ = XMEM[1].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some(v.saturating_sub(freed_committed_pages))
        });
    }
}

pub fn note_xmem_reset_done(pages: u64) {
    if pages > 0 {
        XMEM[2].fetch_add(pages, Ordering::Relaxed);
    }
}

pub fn note_xmem_reset_skip_alias(pages: u64) {
    if pages > 0 {
        XMEM[3].fetch_add(pages, Ordering::Relaxed);
    }
}

pub fn note_xmem_reset_skip_nowin(pages: u64) {
    if pages > 0 {
        XMEM[4].fetch_add(pages, Ordering::Relaxed);
    }
}

pub(crate) fn xmem_snapshot() -> [u64; 5] {
    [
        XMEM[0].load(Ordering::Relaxed) * PAGE_BYTES,
        XMEM[1].load(Ordering::Relaxed) * PAGE_BYTES,
        XMEM[2].load(Ordering::Relaxed) * PAGE_BYTES,
        XMEM[3].load(Ordering::Relaxed) * PAGE_BYTES,
        XMEM[4].load(Ordering::Relaxed) * PAGE_BYTES,
    ]
}

#[cfg(windows)]
fn process_memory_bytes() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.PagefileUsage as u64, c.WorkingSetSize as u64)
}

#[cfg(windows)]
fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

/// Emits one compact RAM + VRAM census line every `VICTORY_RAM_CENSUS_SEC` (default 10 s)
/// when `VICTORY_RAM_CENSUS=1` is set. No-op with zero work when off.
#[cfg(windows)]
pub(crate) fn log(_frames: f64) {
    if !on() {
        return;
    }
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let prev = LAST_MS.load(Ordering::Relaxed);
    if prev != 0 && now.saturating_sub(prev) < period_ms() {
        return;
    }
    if LAST_MS
        .compare_exchange(prev, now.max(1), Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }

    let (proc_priv, proc_ws) = process_memory_bytes();
    let [vram_budget, vram_used, _, vram_shared] =
        crate::host::made_host().and_then(|h| h.video_memory()).unwrap_or_default();

    // [1] host.rs command allocator pool
    let (alloc_total, alloc_free) = crate::host::pooled_allocators();
    // [2] shadow.rs windows + exact cache + [4] snapshot pool
    let sh = crate::shadow::ram_census_stats();
    let exact_pool = crate::pool::exact_pool_bytes();
    // [3] host/send.rs SEND_OWN buffers
    let (send_spare_n, send_spare_bytes, send_live_bytes) = crate::host::send_ram_census_stats();
    // [5] texture.rs staging & [6] per-thread read buffers
    let (stage_n, stage_bytes, stage_idle_n, stage_idle_bytes, read_buf_bytes) =
        crate::texture::ram_census_stats();
    let [tex_pool_mb, stage_pool_mb] = crate::pool::memory();
    // [7] pipeline.rs shader containers + translated DXIL + PSO library blob
    let pipe = crate::pipeline::kept();
    // [8] & [9] xmem.rs sections / MEM_RESET alias skips
    let xmem = xmem_snapshot();
    // [10] memory.rs by-address 64 MiB arenas
    let (arenas_tot, arenas_empty, arenas_bytes, arenas_used_bytes) = crate::memory::ram_census_stats();
    // [11] pool.rs SetPrivateDataInterface failures
    let reclaim_fail = crate::pool::reclaim_fail_stats();
    // [12] panel.rs forgotten buffers
    let panel_forget = crate::host::panel_forgotten_stats();
    // [13] port_descriptors.rs Box::leak bytes
    let port_leak = crate::port_descriptors::leaked_stats();
    // [14] reusable UPLOAD / READBACK / CUSTOM L0 heaps for system RAM.
    let (sys_heap_blocks, sys_heap_bytes, sys_heap_used, sys_heap_made, sys_heap_returned, sys_heap_pinned, sys_heap_released) =
        crate::heaps::ram_census_stats();

    // cool_fox VRAM switches
    let drop_mips_saved = crate::resource::dropped_mip_saved_bytes();
    let compact_moved = crate::resource::COMPACTED[1].load(Ordering::Relaxed);
    let compact_blocks = crate::pool::DRAINED[0].load(Ordering::Relaxed);
    let compact_freed = crate::pool::DRAINED[2].load(Ordering::Relaxed);
    let card_over_line = crate::shadow::card_over_line_bytes();
    let stage_lim = crate::residency::staging_limit_stats();

    tracing::info!(
        "RAM/VRAM census (VICTORY_RAM_CENSUS=1, Wyrchik 1-13 + cool_fox VRAM): \
         proc_priv={:.0}MB ws={:.0}MB vram={:.0}/{:.0}MB(sh={:.0}MB,texpool={}MB) | \
         [1]alloc={}(free={}) \
         [2]win={:.0}MB(n={},4m={:.0}MB/{},idle5s={:.0}MB/{},idle30s={:.0}MB/{},elig={:.0}MB/{},upload={:.0}MB,default={:.0}MB,ret={:.0}MB/{},cap_ev={:.0}MB,reuse={:.0}MB) exact={:.1}MB(n={},pool={:.0}MB,cap_evict={:.1}MB) \
         [3]send={:.0}MB(spare={:.0}MB,n={}) \
         [4]snap={:.0}MB(n={}) \
         [5]stage={:.0}MB(n={},pool={}MB,idle10s={:.0}MB/{}) \
         [6]readbuf={:.1}MB \
         [7]shader={:.1}+{:.1}+pso{:.1}MB \
         [8]xmem_freed_comm={:.0}/{:.0}MB \
         [9]mem_reset_skip_alias={:.0}MB(done={:.0}MB,nowin={:.0}MB) \
         [10]arena={:.0}MB(used={:.1}MB,empty={}/{}) \
         [11]reclaim_fail={}({:.2}MB) \
         [12]panel_forget={}({:.2}MB) \
         [13]port_desc_leak={}({:.2}MB) | \
         vram_sw: drop_mips_saved={:.0}MB compact_freed={:.0}MB(blks={},moved={:.0}MB) \
         card_over_line={:.0}MB stage_lim_trim={:.0}MB(blks={},grow_blk={}) \
         [14]sysheap={:.0}/{:.0}MB(blocks={},made={},returned={},pinned={:.0}MB,released={})",
        mb(proc_priv),
        mb(proc_ws),
        mb(vram_used),
        mb(vram_budget),
        mb(vram_shared),
        tex_pool_mb,
        alloc_total,
        alloc_free,
        mb(sh.loose_bytes),
        sh.loose_count,
        mb(sh.loose_4m_bytes),
        sh.loose_4m_count,
        mb(sh.loose_idle5s_bytes),
        sh.loose_idle5s_count,
        mb(sh.loose_idle30s_bytes),
        sh.loose_idle30s_count,
        mb(sh.loose_elig_bytes),
        sh.loose_elig_count,
        mb(sh.loose_upload_bytes),
        mb(sh.loose_default_bytes),
        mb(sh.loose_retired_bytes),
        sh.loose_retired_count,
        mb(sh.loose_cap_evicted_bytes),
        mb(sh.loose_reuse_saved_bytes),
        mb(sh.exact_bytes),
        sh.exact_count,
        mb(exact_pool),
        mb(sh.exact_cap_evicted_bytes),
        mb(send_live_bytes),
        mb(send_spare_bytes),
        send_spare_n,
        mb(sh.snapshot_bytes),
        sh.snapshot_count,
        mb(stage_bytes),
        stage_n,
        stage_pool_mb,
        mb(stage_idle_bytes),
        stage_idle_n,
        mb(read_buf_bytes),
        mb(pipe[1]),
        mb(pipe[3]),
        mb(pipe[4]),
        mb(xmem[1]),
        mb(xmem[0]),
        mb(xmem[3]),
        mb(xmem[2]),
        mb(xmem[4]),
        mb(arenas_bytes),
        mb(arenas_used_bytes),
        arenas_empty,
        arenas_tot,
        reclaim_fail[0],
        mb(reclaim_fail[1]),
        panel_forget[0],
        mb(panel_forget[1]),
        port_leak[0],
        mb(port_leak[1]),
        mb(drop_mips_saved),
        mb(compact_freed),
        compact_blocks,
        mb(compact_moved),
        mb(card_over_line),
        mb(stage_lim[2]),
        stage_lim[1],
        stage_lim[0],
        mb(sys_heap_used),
        mb(sys_heap_bytes),
        sys_heap_blocks,
        sys_heap_made,
        sys_heap_returned,
        mb(sys_heap_pinned),
        sys_heap_released,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xmem_counters_track_commit_free_alias_and_close() {
        let before = xmem_snapshot();
        note_xmem_commit(10);
        note_xmem_freed_committed(4);
        note_xmem_reset_done(3);
        note_xmem_reset_skip_alias(1);
        let mid = xmem_snapshot();
        assert_eq!(mid[0] - before[0], 10 * PAGE_BYTES);
        assert_eq!(mid[1] - before[1], 4 * PAGE_BYTES);
        assert_eq!(mid[2] - before[2], 3 * PAGE_BYTES);
        assert_eq!(mid[3] - before[3], 1 * PAGE_BYTES);

        note_xmem_section_closed(10, 4);
        let after = xmem_snapshot();
        assert_eq!(after[0], before[0]);
        assert_eq!(after[1], before[1]);
    }
}
