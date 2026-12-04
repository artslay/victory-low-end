//! Clamps of many executions in one pass: the arguments of every indirect
//! execution between two points where they may change are bounded together,
//! at the first of them.
//!
//! The executions that come after it are not known yet when the pass is
//! recorded, so it reads what to clamp from a table of jobs in upload
//! memory, which the CPU goes on filling while the list is recorded: the
//! pass is as wide as the table and its threads past the count do nothing.
//! An execution that asks for a record already in the table (the title's
//! tile classes) reads the same clamped one.
//!
//! What the records charge the list's budget is as for records clamped
//! alone, times the executions that read them.

use windows::Win32::Graphics::Direct3D12::*;

use super::{Clamp, uav_barrier};
use crate::host::transition;

/// The jobs of one pass.
pub(crate) const JOBS: u32 = 256;
/// The bytes of its table in upload memory: the count, then the jobs.
pub(crate) const TABLE: u64 = 16 + 16 * JOBS as u64;
/// The bytes of a clamped record's place in the scratch buffer (an emulated
/// mesh record's `super::EMU_MESH_SLOT_BYTES`).
pub(crate) const SLOT: u32 = 64;
/// The draw half of a packed emulated-mesh job follows `[RootUAV(u64), Dispatch(12)]`.
pub(crate) const MESH_PACKED_DRAW_OFFSET: u64 = 24;
/// The source buffers a legacy pass can read (default).
pub(crate) const SOURCES: usize = 4;
/// The source buffers an expanded 8-source pass can read (`VICTORY_INDIRECT_BATCH8=1`).
pub(crate) const SOURCES_8: usize = 8;
/// The most executions charged by one job: the most a record costs (2^26)
/// as often still fits 32 bits.
pub(crate) const TIMES: u32 = 31;

/// Whether batched indirect clamping uses 8 source buffers and a single 256-thread
/// group (`VICTORY_INDIRECT_BATCH8=1` or live `@indirect_batch8=1`, default OFF).
/// Ported from deVIant (`HANDOFF.md`: 107.80 -> 101.70 ms/frame).
pub(crate) fn batch8_on() -> bool {
    crate::live_off!(crate::switch::LiveFlag::IndirectBatch8, "VICTORY_INDIRECT_BATCH8")
}

/// Whether emulated indirect mesh draws use `Record::MeshPacked` GPU bump
/// allocation into a shared scratch buffer (`VICTORY_MESH_PACKED=1` or live
/// `@mesh_packed=1`, default OFF). Ported from deVIant.
pub(crate) fn mesh_packed_on() -> bool {
    crate::live_off!(crate::switch::LiveFlag::MeshPacked, "VICTORY_MESH_PACKED")
}

pub(crate) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), UAV(u0), UAV(u1)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
// The count, 12 bytes of nothing, then per job: source (bits 0-1), kind
// (4-7), words (8-11) and the executions that read it (16-31); the
// record's offset in the source; its place in the scratch buffer; of an
// emulated mesh record (kind 11) the vertices of a group (bits 0-15) and the
// most groups that run (16-31).
ByteAddressBuffer jobs : register(t4);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
static const uint GROUPS = 1u << 20;
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint largest_asked;
groupshared uint all_asked;
uint load(uint source, uint at) {
    if (source == 0) return src0.Load(at);
    if (source == 1) return src1.Load(at);
    if (source == 2) return src2.Load(at);
    return src3.Load(at);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint count = jobs.Load(0);
    bool active = id.x < count;
    uint4 job = uint4(0, 0, 0, 0);
    uint record[5] = {0, 0, 0, 0, 0};
    uint cost = 0;
    uint asked = 0;
    uint kind = 0;
    uint words = 0;
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
    }
    // As the clamp of one execution (`super::SOURCE`) bounds them.
    if (active) {
        job = jobs.Load4(16 + id.x * 16);
        kind = (job.x >> 4) & 15;
        words = min((job.x >> 8) & 15, 5);
        for (uint w = 0; w < words; w++) {
            record[w] = load(job.x & 3, job.y + w * 4);
        }
        if (kind <= 1) {
            if (record[0] >= 1u << 23) {
                record[0] = 0;
                record[1] = 0;
            }
            record[1] = min(record[1], (1u << 26) / max(record[0], 1u));
            cost = record[0] * record[1];
        } else if (kind == 2) {
            uint3 g = uint3(record[0], record[1], record[2]);
            g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
            if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0, 0, 0);
            }
            cost = g.x * g.y * g.z * 64u;
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
        } else {
            // The console supplies only X for mesh dispatches (e.g. (1593, 0, 0)
            // for terrain/sand tessellation; Y and Z are unused/zero).
            uint x = record[0];
            if (x <= 65535u) {
                asked = x;
                uint gx = (kind == 11) ? min(x, job.w >> 16) : x;
                if (kind == 11 && gx == 0u) {
                    record[0] = 0u;
                    record[1] = 0u;
                    record[2] = 0u;
                } else {
                    record[0] = gx;
                    record[1] = 1u;
                    record[2] = 1u;
                    cost = gx * 128u;
                }
            } else {
                record[0] = 0u;
                record[1] = 0u;
                record[2] = 0u;
            }
        }
        cost *= job.x >> 16;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 2) {
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    uint first = id.x - gi;
    uint n = count > first ? min(64u, count - first) : 0u;
    if (gi == 0 && n > 0) {
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        uint refused = 0;
        uint biggest = 0;
        for (uint k = 0; k < n; k++) {
            uint c = costs[k];
            uint fit = 1;
            if (c > 0) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                refused += 1 - fit;
                biggest = max(biggest, c);
            }
            fits[k] = fit;
        }
        // Diagnostics: the records that run empty for want of budget, and
        // the largest cost there was (small ones are not told).
        uint told;
        if (refused > 0) {
            budget.InterlockedAdd(12, refused, told);
        }
        if (biggest >= (1u << 22)) {
            budget.InterlockedMax(16, biggest, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0 && all_asked > 0) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        budget.InterlockedAdd(8, all_asked, was);
    }
    if (!active) {
        return;
    }
    if (fits[gi] == 0) {
        record[0] = 0;
        record[1] = 0;
        if (kind > 1) {
            record[2] = 0;
        }
    }
    for (uint s = 0; s < words; s++) {
        dst_args.Store(job.z + s * 4, record[s]);
    }
    if (kind == 11) {
        dst_args.Store(job.z + 12, 0u);
        dst_args.Store4(job.z + 16, uint4(192u, record[0], 0u, 0u));
        dst_args.Store4(job.z + 32, uint4(384u, record[0], 0u, 0u));
        dst_args.Store4(job.z + 48, uint4(job.w & 0xffffu, record[0], 0u, 0u));
    }
}
"#;

/// 8-source, single-workgroup (256 threads = 4 GCN wave64s) batch clamp shader
/// supporting all standard indirect kinds, `EMU_MESH_KIND` (11), and
/// `MESH_PACKED_KIND` (12) GPU bump-allocated mesh expansion scratch.
/// Ported from deVIant.
pub(crate) const SOURCE_8: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), SRV(t5), SRV(t6), SRV(t7), SRV(t8), UAV(u0), UAV(u1)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
ByteAddressBuffer src4 : register(t4);
ByteAddressBuffer src5 : register(t5);
ByteAddressBuffer src6 : register(t6);
ByteAddressBuffer src7 : register(t7);
// Header (16 bytes): job count, mesh scratch GPU VA lo/hi, mesh scratch capacity in 256B blocks.
// Per job: source (bits 0-3), kind (4-7), words (8-11), times/wave_reset (16-31);
// offset in source; destination offset in scratch; last word (verts|cap or verts|group_blocks).
ByteAddressBuffer jobs : register(t8);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
static const uint GROUPS = 1u << 20;
groupshared uint costs[256];
groupshared uint fits[256];
groupshared uint mesh_need_blocks[256];
groupshared uint mesh_offset_blocks[256];
groupshared uint mesh_wave_reset[256];
groupshared uint largest_asked;
groupshared uint all_asked;
uint load(uint source, uint at) {
    switch (source) {
    case 0: return src0.Load(at);
    case 1: return src1.Load(at);
    case 2: return src2.Load(at);
    case 3: return src3.Load(at);
    case 4: return src4.Load(at);
    case 5: return src5.Load(at);
    case 6: return src6.Load(at);
    default: return src7.Load(at);
    }
}
[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint4 hdr = jobs.Load4(0);
    uint count = hdr.x;
    bool active = id.x < count;
    uint4 job = uint4(0, 0, 0, 0);
    uint record[5] = {0, 0, 0, 0, 0};
    uint cost = 0;
    uint asked = 0;
    uint kind = 0;
    uint words = 0;
    uint need_blocks = 0;
    uint wave_reset = 0;
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
    }
    if (active) {
        job = jobs.Load4(16 + id.x * 16);
        kind = (job.x >> 4) & 15;
        words = min((job.x >> 8) & 15, 5);
        for (uint w = 0; w < words; w++) {
            record[w] = load(job.x & 15, job.y + w * 4);
        }
        if (kind <= 1) {
            if (record[0] >= 1u << 23) {
                record[0] = 0;
                record[1] = 0;
            }
            record[1] = min(record[1], (1u << 26) / max(record[0], 1u));
            cost = record[0] * record[1];
        } else if (kind == 2) {
            uint3 g = uint3(record[0], record[1], record[2]);
            g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
            if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0, 0, 0);
            }
            cost = g.x * g.y * g.z * 64u;
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
        } else {
            // The console supplies only X for mesh dispatches (e.g. (1593, 0, 0)
            // for terrain/sand tessellation; Y and Z are unused/zero).
            uint x = record[0];
            if (x <= 65535u) {
                asked = x;
                uint gx = (kind == 11) ? min(x, job.w >> 16) : x;
                if (kind == 12) {
                    wave_reset = job.x >> 16;
                    uint gblocks = job.w >> 16;
                    if (gblocks > 0 && hdr.w >= gblocks) {
                        gx = min(gx, hdr.w / gblocks);
                    }
                    need_blocks = (gx > 0 && gblocks > 0)
                        ? ((gx <= 0xffffffffu / gblocks) ? (gx * gblocks) : 0xffffffffu)
                        : 0u;
                }
                if ((kind == 11 || kind == 12) && gx == 0u) {
                    record[0] = 0u;
                    record[1] = 0u;
                    record[2] = 0u;
                } else {
                    record[0] = gx;
                    record[1] = 1u;
                    record[2] = 1u;
                    cost = gx * 128u;
                }
            } else {
                if (kind == 12) {
                    wave_reset = job.x >> 16;
                }
                record[0] = 0u;
                record[1] = 0u;
                record[2] = 0u;
            }
        }
        cost *= (kind == 12) ? 1u : (job.x >> 16);
    }
    costs[gi] = cost;
    mesh_need_blocks[gi] = need_blocks;
    mesh_wave_reset[gi] = wave_reset;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 2) {
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    uint first = id.x - gi;
    uint n = count > first ? min(256u, count - first) : 0u;
    if (gi == 0 && n > 0) {
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        uint refused = 0;
        uint biggest = 0;
        for (uint k = 0; k < n; k++) {
            uint c = costs[k];
            uint fit = 1;
            if (c > 0) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                refused += 1 - fit;
                biggest = max(biggest, c);
            }
            fits[k] = fit;
        }
        uint cursor = 0;
        for (uint k = 0; k < n; k++) {
            if (mesh_wave_reset[k] != 0) {
                cursor = 0;
            }
            uint nb = mesh_need_blocks[k];
            if (nb > 0 && fits[k] != 0) {
                if (nb <= hdr.w && cursor <= hdr.w - nb) {
                    mesh_offset_blocks[k] = cursor;
                    cursor += nb;
                } else {
                    fits[k] = 0;
                    mesh_offset_blocks[k] = 0;
                }
            } else {
                mesh_offset_blocks[k] = 0;
            }
        }
        uint told;
        if (refused > 0) {
            budget.InterlockedAdd(12, refused, told);
        }
        if (biggest >= (1u << 22)) {
            budget.InterlockedMax(16, biggest, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0 && all_asked > 0) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        budget.InterlockedAdd(8, all_asked, was);
    }
    if (!active) {
        return;
    }
    if (fits[gi] == 0) {
        record[0] = 0;
        record[1] = 0;
        if (kind > 1) {
            record[2] = 0;
        }
    }
    if (kind == 12) {
        uint instances = record[0] * record[1] * record[2];
        uint ob = mesh_offset_blocks[gi];
        uint off_lo = ob << 8;
        uint off_hi = ob >> 24;
        uint addr_lo = hdr.y + off_lo;
        uint carry = (addr_lo < hdr.y) ? 1u : 0u;
        uint addr_hi = hdr.z + off_hi + carry;
        dst_args.Store4(job.z + 0, uint4(addr_lo, addr_hi, record[0], record[1]));
        dst_args.Store(job.z + 16, record[2]);
        dst_args.Store4(job.z + 24, uint4(addr_lo, addr_hi, job.w & 65535u, instances));
        dst_args.Store2(job.z + 40, uint2(0, 0));
    } else {
        for (uint s = 0; s < words; s++) {
            dst_args.Store(job.z + s * 4, record[s]);
        }
        if (kind == 11) {
            dst_args.Store(job.z + 12, 0u);
            dst_args.Store4(job.z + 16, uint4(192u, record[0], 0u, 0u));
            dst_args.Store4(job.z + 32, uint4(384u, record[0], 0u, 0u));
            dst_args.Store4(job.z + 48, uint4(job.w & 0xffffu, record[0], 0u, 0u));
        }
    }
}
"#;

/// The words of a record of `kind` (PC argument numbering).
pub(crate) fn words(kind: u32) -> Option<u32> {
    super::min_stride(kind).map(|bytes| bytes / 4)
}

/// A job's first word.
pub(crate) fn job(source: u32, kind: u32, times: u32) -> u32 {
    source | (kind << 4) | (words(kind).unwrap_or(0) << 8) | (times << 16)
}

/// The last word of an emulated mesh record's job: the vertices of one of its
/// groups and the most groups that run. `None` if they do not fit.
pub(crate) fn emu(verts: u32, capacity: u32) -> Option<u32> {
    (verts <= 0xffff).then(|| verts | capacity.min(65_535) << 16)
}

/// The jobs of a pass as the CPU fills them ([`SOURCE`]), and where it
/// keeps which record is where.
#[derive(Default)]
pub(crate) struct Table {
    /// The table in upload memory ([`TABLE`] bytes).
    at: usize,
    /// The place of the first clamped record in the scratch buffer.
    base: u32,
    /// The host copies it can read, by number (`0`: none).
    sources: [u64; SOURCES_8],
    /// Active source count (`4` for legacy pass, `8` for `SOURCE_8`).
    source_count: usize,
    /// Whether this table targets the 8-source/256-thread pass (`SOURCE_8`).
    extended: bool,
    /// How many executions each job is charged for so far.
    times: Vec<u32>,
    /// The job of a record (source, offset, kind, [`emu`]).
    known: std::collections::HashMap<(u32, u32, u32, u32), u32>,
}

impl Table {
    /// A legacy 4-source table at `at`, with no job yet.
    ///
    /// # Safety
    /// `at` is [`TABLE`] bytes of mapped upload memory, 4-byte aligned, that
    /// live until the list that reads them is recorded and is not run
    /// before.
    pub(crate) unsafe fn new(at: *mut u8, base: u32, sources: [u64; SOURCES]) -> Table {
        let mut s = [0u64; SOURCES_8];
        s[..SOURCES].copy_from_slice(&sources);
        // SAFETY: the caller's.
        unsafe { at.cast::<u32>().write_volatile(0) };
        Table { at: at as usize, base, sources: s, source_count: SOURCES, extended: false, ..Table::default() }
    }

    /// An extended 8-source table at `at` (supports `SOURCE_8` and `MESH_PACKED_KIND`).
    ///
    /// # Safety
    /// Same as [`Table::new`].
    pub(crate) unsafe fn new8(at: *mut u8, base: u32, sources: [u64; SOURCES_8]) -> Table {
        // SAFETY: the caller's; zero header (count + mesh scratch VA/cap).
        unsafe {
            let p = at.cast::<u32>();
            p.write_volatile(0);
            p.add(1).write_volatile(0);
            p.add(2).write_volatile(0);
            p.add(3).write_volatile(0);
        }
        Table { at: at as usize, base, sources, source_count: SOURCES_8, extended: true, ..Table::default() }
    }

    /// Whether this table was opened with `SOURCE_8` (required for `MESH_PACKED_KIND`).
    #[allow(dead_code)]
    pub(crate) fn is_extended(&self) -> bool {
        self.extended
    }

    /// Exclusive byte end of this table's scratch region in `dst_args`.
    #[inline]
    pub(crate) fn limit(&self) -> u64 {
        u64::from(self.base + JOBS * SLOT)
    }

    /// Configures the shared mesh expansion scratch buffer GPU VA and capacity
    /// (in bytes; converted to 256-byte blocks in the table header).
    #[allow(dead_code)]
    pub(crate) fn set_mesh_scratch(&mut self, gpu_va: u64, bytes: u64) {
        let blocks = u32::try_from(bytes / 256).unwrap_or(u32::MAX);
        // SAFETY: header words 1..=3 inside upload table.
        unsafe {
            let p = self.at as *mut u32;
            p.add(1).write_volatile(gpu_va as u32);
            p.add(2).write_volatile((gpu_va >> 32) as u32);
            p.add(3).write_volatile(blocks);
        }
    }

    /// Places a non-deduplicated `MESH_PACKED_KIND` (kind 12) job into an
    /// extended 8-source table. Returns its scratch offset on success.
    #[allow(dead_code)]
    pub(crate) fn place_mesh_packed(
        &mut self,
        id: u64,
        offset: u64,
        vertices: u16,
        group_blocks: u16,
        wave_reset: bool,
    ) -> Option<u64> {
        if !self.extended {
            return None;
        }
        let source = self.sources[..self.source_count].iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(12)?;
        let i = self.times.len() as u32;
        if i == JOBS {
            return None;
        }
        self.times.push(1);
        let word0 = source | (super::MESH_PACKED_KIND << 4) | (3u32 << 8) | (u32::from(wave_reset) << 16);
        let word3 = u32::from(vertices) | (u32::from(group_blocks) << 16);
        let dst_off = self.base + i * SLOT;
        // SAFETY: inside the table: fewer than `JOBS` jobs before it.
        unsafe {
            let table = self.at as *mut u32;
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(word0);
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(dst_off);
            to.add(3).write_volatile(word3);
            table.write_volatile(i + 1);
        }
        Some(u64::from(dst_off))
    }

    /// The place in the scratch buffer of the record of `kind` at `offset`
    /// of the host copy `id`, once the pass has run: a job of it is added if
    /// there is none. `None` if the pass cannot read that copy or has no
    /// room for another job.
    pub(crate) fn place(&mut self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        self.place_emu(id, offset, kind, 0)
    }

    /// [`Table::place`] with a job's last word ([`emu`]; 0 for every kind but
    /// an emulated mesh record's).
    pub(crate) fn place_emu(&mut self, id: u64, offset: u64, kind: u32, last: u32) -> Option<u64> {
        let source = self.sources[..self.source_count].iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        let key = (source, offset, kind, last);
        let table = self.at as *mut u32;
        let place = |i: u32| u64::from(self.base + i * SLOT);
        if let Some(&i) = self.known.get(&key)
            && self.times[i as usize] < TIMES
        {
            self.times[i as usize] += 1;
            // SAFETY: the job's own word of the table ([`Table::new`]).
            unsafe { table.add(4 + 4 * i as usize).write_volatile(job(source, kind, self.times[i as usize])) };
            return Some(place(i));
        }
        let i = self.times.len() as u32;
        if i == JOBS {
            return None;
        }
        self.times.push(1);
        self.known.insert(key, i);
        // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(self.base + i * SLOT);
            to.add(3).write_volatile(last);
            table.write_volatile(i + 1);
        }
        Some(place(i))
    }
}

/// Records the pass over the table at `jobs` (a host address) into `dst`,
/// which is in state `before` and left in `INDIRECT_ARGUMENT`: after every
/// earlier shader write (the title's argument passes), before what reads
/// the clamped records.
pub(super) fn record(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
) {
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    // SAFETY: an open list; our root signature and pipeline; live buffers:
    // the sources and the table are read in the common state (promoted).
    unsafe {
        l.ResourceBarrier(&[
            uav_barrier(),
            transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(JOBS.div_ceil(64), 1, 1);
        // Nothing else the pass writes is read before the next full wait
        // (the budget, by the next pass): only the records have to be there.
        l.ResourceBarrier(&[after]);
    }
}

/// Records the extended 8-source, single-workgroup (256 threads) clamp pass.
pub(super) fn record8(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES_8],
    jobs: u64,
) {
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    // SAFETY: an open list; our root signature and pipeline; live buffers.
    unsafe {
        l.ResourceBarrier(&[
            uav_barrier(),
            transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES_8 as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES_8 as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES_8 as u32 + 2, budget);
        l.Dispatch(JOBS.div_ceil(256), 1, 1);
        l.ResourceBarrier(&[after]);
    }
}
