//! Per-region/pool copy and copy-back census (`VICTORY_COPY_CENSUS=1`, default OFF).
//!
//! Zero overhead when off (single `OnceLock<bool>` check). When enabled, counts per
//! host-copy region `(start, len)`:
//! - CPU -> GPU bytes copied per frame and how often the region changed;
//! - GPU -> CPU bytes copied back / landed per frame;
//! - GPU binds/reads (`shadow::find` hits) per frame;
//! - region classification (`<4G` vs `>=4G`, `card`/`sys`/`inplace`, `sec`/`priv`,
//!   `wc`/`wb`, `tiled`/`free`) and PCIe in-place suitability verdict
//!   (`GOOD-INPLACE`, `ALREADY-INPLACE`, `TILED-NO-INPLACE`, `BACK-HEAVY`, `GPU-HOT-VRAM`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// `VICTORY_COPY_CENSUS=1` (default OFF).
#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPY_CENSUS").is_some_and(|v| v == "1"))
}

#[derive(Default)]
struct Entry {
    copy_bytes: u64,
    copy_changes: u64,
    back_bytes: u64,
    back_ops: u64,
    gpu_binds: u64,
    card: bool,
    in_place: bool,
}

static TABLE: OnceLock<Mutex<HashMap<(u64, u64), Entry>>> = OnceLock::new();
static TOTALS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn table() -> &'static Mutex<HashMap<(u64, u64), Entry>> {
    TABLE.get_or_init(|| Mutex::new(HashMap::with_capacity(256)))
}

#[inline]
pub(crate) fn note_copy(start: u64, len: u64, bytes: usize, card: bool, in_place: bool) {
    if !on() || bytes == 0 {
        return;
    }
    let b = bytes as u64;
    TOTALS[0].fetch_add(b, Relaxed);
    TOTALS[1].fetch_add(1, Relaxed);
    let mut map = table().lock().unwrap_or_else(|e| e.into_inner());
    let e = map.entry((start, len)).or_default();
    e.copy_bytes += b;
    e.copy_changes += 1;
    e.card = card;
    e.in_place = in_place;
}

#[inline]
pub(crate) fn note_back(start: u64, len: u64, bytes: u64, card: bool) {
    if !on() || bytes == 0 {
        return;
    }
    TOTALS[2].fetch_add(bytes, Relaxed);
    TOTALS[3].fetch_add(1, Relaxed);
    let mut map = table().lock().unwrap_or_else(|e| e.into_inner());
    let e = map.entry((start, len)).or_default();
    e.back_bytes += bytes;
    e.back_ops += 1;
    e.card = card;
}

#[inline]
pub(crate) fn note_bind(start: u64, len: u64, card: bool, in_place: bool) {
    if !on() {
        return;
    }
    TOTALS[4].fetch_add(1, Relaxed);
    let mut map = table().lock().unwrap_or_else(|e| e.into_inner());
    let e = map.entry((start, len)).or_default();
    e.gpu_binds += 1;
    e.card = card;
    e.in_place = in_place;
}

/// Classifies a region for Win10/RX580 PCIe in-place suitability (`OpenExistingHeapFromAddress1`).
fn classify(
    len: u64,
    in_place: bool,
    tiled: bool,
    openable: bool,
    copy_mb: f64,
    changes: f64,
    back_mb: f64,
    binds: f64,
) -> &'static str {
    if in_place {
        return "ALREADY-INPLACE";
    }
    if tiled {
        return "TILED-NO-INPLACE";
    }
    let small = len <= (32 << 20);
    let cpu_written = copy_mb >= 0.05 && changes >= 0.5;
    let low_fanout = binds <= (changes.max(1.0) * 12.0) && binds < 250.0;
    if openable && small && cpu_written && low_fanout {
        return "GOOD-INPLACE";
    }
    if back_mb >= 0.25 && back_mb >= copy_mb {
        return "BACK-HEAVY";
    }
    if binds >= 250.0 || (!small && copy_mb < 0.5) {
        return "GPU-HOT-VRAM";
    }
    if openable && small && (copy_mb > 0.0 || back_mb > 0.0) {
        return "MAYBE-INPLACE";
    }
    "KEEP-COPY"
}

/// Logs the per-region copy / copy-back / GPU-read census on the frame-rate cadence.
pub(crate) fn log(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let copy_mb_total = TOTALS[0].swap(0, Relaxed) as f64 / frames / (1 << 20) as f64;
    let copy_chg_total = TOTALS[1].swap(0, Relaxed) as f64 / frames;
    let back_mb_total = TOTALS[2].swap(0, Relaxed) as f64 / frames / (1 << 20) as f64;
    let back_ops_total = TOTALS[3].swap(0, Relaxed) as f64 / frames;
    let binds_total = TOTALS[4].swap(0, Relaxed) as f64 / frames;
    let snapshot = {
        let mut map = table().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *map)
    };
    if snapshot.is_empty() {
        return;
    }
    let mut rows: Vec<((u64, u64), Entry)> = snapshot.into_iter().collect();
    rows.sort_by_key(|(_, e)| std::cmp::Reverse(e.copy_bytes.saturating_add(e.back_bytes)));

    let mut good_mb = 0.0;
    let mut good_addrs: Vec<String> = Vec::new();
    let mut lines: Vec<String> = Vec::with_capacity(16);
    for ((start, len), e) in rows.iter().take(16) {
        let copy_mb = e.copy_bytes as f64 / frames / (1 << 20) as f64;
        let chg = e.copy_changes as f64 / frames;
        let back_mb = e.back_bytes as f64 / frames / (1 << 20) as f64;
        let binds = e.gpu_binds as f64 / frames;
        let tiled = crate::port::is_tiled_range(*start, *len);
        let section = crate::inplace::stretch(*start as usize, *len as usize).is_some();
        let wc = crate::wc::whole(*start as usize, *len as usize);
        let verdict = classify(*len, e.in_place, tiled, section, copy_mb, chg, back_mb, binds);
        if verdict == "GOOD-INPLACE" {
            good_mb += copy_mb + back_mb;
            if good_addrs.len() < 8 {
                good_addrs.push(format!("{start:#x}"));
            }
        }
        let place = if e.in_place {
            "inplace"
        } else if e.card {
            "vram"
        } else {
            "sys"
        };
        let zone = if start.saturating_add(*len) <= (1u64 << 32) { "<4G" } else { ">=4G" };
        let mem = if section { "sec" } else { "priv" };
        let cache = if wc { "wc" } else { "wb" };
        lines.push(format!(
            "{start:#x}+{:.1}M[{zone},{place},{mem},{cache}] up={copy_mb:.2}M({chg:.0}/f) back={back_mb:.2}M binds={binds:.0}/f =>{verdict}",
            *len as f64 / (1 << 20) as f64,
        ));
    }
    tracing::info!(
        "copy census (VICTORY_COPY_CENSUS=1) per frame: {} active regions | total up={copy_mb_total:.2} MB ({copy_chg_total:.0} chg), \
         back={back_mb_total:.2} MB ({back_ops_total:.0} ops), binds={binds_total:.0} | GOOD-INPLACE={good_mb:.2} MB/f [{}] | top: {}",
        rows.len(),
        good_addrs.join(","),
        lines.join(" ; "),
    );
}

#[cfg(test)]
mod tests {
    use super::classify;

    #[test]
    fn classifies_pcie_inplace_candidates_vs_vram_hot_and_tiled() {
        assert_eq!(classify(4 << 20, false, false, true, 1.5, 4.0, 0.2, 8.0), "GOOD-INPLACE");
        assert_eq!(classify(4 << 20, true, false, true, 0.0, 0.0, 0.0, 50.0), "ALREADY-INPLACE");
        assert_eq!(classify(4 << 20, false, true, true, 2.0, 4.0, 0.0, 4.0), "TILED-NO-INPLACE");
        assert_eq!(classify(128 << 20, false, false, true, 0.1, 1.0, 0.0, 800.0), "GPU-HOT-VRAM");
        assert_eq!(classify(64 << 20, false, false, false, 0.2, 1.0, 4.5, 10.0), "BACK-HEAVY");
    }
}
