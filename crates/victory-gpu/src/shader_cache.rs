//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator's
//! version ([`victory_shader::TRANSLATOR_VERSION`]) and by its settings.
//! A rebuild that leaves the version keeps every translation: the store
//! grows by the shaders a change made translate, not by a whole new set
//! each build (16 GB of sets of earlier builds had piled up when the key
//! was the translator's source). Entries go through `victory-pipeline`'s
//! content-addressed cache, which writes them atomically; an entry that
//! does not read back is translated again.
//!
//! Each entry also names the build of the translator that made it (the
//! BLAKE3 of its sources, `build.rs`). One of an earlier build is served
//! as it is, and counted; `victory shaders` ([`precompile`]) translates it
//! again, keeps the new one and says how many came out different (then
//! the version should have been bumped). `VICTORY_SHADER_FRESH=1` does the
//! same in a run; `VICTORY_SHADER_KEY=source` keys by the translator's
//! source as before (a separate set for each build).
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too, and [`FORMAT`] bumped.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The encoding of entries ([`encode`]), part of the key.
const FORMAT: u32 = 3;
/// Packed append-only shader store filename inside the shader cache directory.
const PACK_FILE: &str = "shaders-pack.bin";

use victory_pipeline::{Cache, CacheKey, Converter};
use victory_shader::emit::{HostShader, MeshEmulation, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static PACK: OnceLock<ShaderPack> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Hits on entries an earlier build of the translator made (served as they
/// are, or when refreshing translated again); of those translated again,
/// how many came out different.
static STALE: AtomicU64 = AtomicU64::new(0);
static REFRESHED: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);

/// The build of the translator (the BLAKE3 of its sources, `build.rs`).
const SOURCE: &str = env!("VICTORY_TRANSLATOR");

/// How cached translations are keyed (`VICTORY_SHADER_KEY`).
fn keyed_by_source() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADER_KEY").is_ok_and(|v| v == "source"))
}

/// Whether a run translates entries of an earlier build again
/// (`VICTORY_SHADER_FRESH=1`; [`precompile`] always does).
fn refresh_in_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_FRESH").is_some_and(|v| v == "1"))
}

/// Whether the packed append-only shader store (`shaders-pack.bin`) is active.
/// On by default (`ReVIctory 5ccd6e46`); set `VICTORY_SHADER_PACK=0` to use loose files only.
fn pack_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_PACK").is_none_or(|v| v != "0"))
}

/// Read-only memory-mapped snapshot of `shaders-pack.bin` at startup.
#[cfg(windows)]
struct MappedRead {
    at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    _file: File,
}

#[cfg(windows)]
// SAFETY: read-only memory view backed by an open file handle.
unsafe impl Send for MappedRead {}
#[cfg(windows)]
// SAFETY: read-only memory view backed by an open file handle.
unsafe impl Sync for MappedRead {}

#[cfg(windows)]
impl MappedRead {
    fn open(path: &Path) -> Option<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY,
        };
        let file = File::open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if len == 0 {
            return None;
        }
        // SAFETY: `file` is open and kept alive in `_file` until after unmap.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
            CloseHandle(mapping);
            at
        };
        (!at.Value.is_null()).then_some(Self { at, len, _file: file })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `at` maps `len` readable bytes until dropped.
        unsafe { std::slice::from_raw_parts(self.at.Value.cast::<u8>(), self.len) }
    }
}

#[cfg(windows)]
impl Drop for MappedRead {
    fn drop(&mut self) {
        // SAFETY: `at` was returned by `MapViewOfFile`.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// Single append-only packed file storing encoded `VSH3` shaders:
/// `[key: 32 bytes][len: u32 LE][payload: len bytes]`.
///
/// Eliminates tens of thousands of individual NTFS file opens/renames (and
/// per-file Windows Defender scans) during shader precompile and game startup
/// while staying 100% backwards-compatible with loose files.
struct ShaderPack {
    #[cfg(windows)]
    mapped: Option<MappedRead>,
    reader: File,
    writer: Mutex<(File, u64)>,
    index: RwLock<HashMap<[u8; 32], (u64, u32)>>,
}

impl ShaderPack {
    fn open(dir: &Path) -> std::io::Result<Self> {
        let path = dir.join(PACK_FILE);
        let writer_file = OpenOptions::new().create(true).append(true).open(&path)?;
        let reader = File::open(&path)?;
        let file_len = reader.metadata()?.len();

        #[cfg(windows)]
        let mapped = MappedRead::open(&path);

        let mut index = HashMap::new();
        let mut valid_end = 0u64;
        #[cfg(windows)]
        let scanned_mapped = if let Some(ref m) = mapped {
            let data = m.bytes();
            let mut at = 0usize;
            while at + 36 <= data.len() {
                let len = u32::from_le_bytes([data[at + 32], data[at + 33], data[at + 34], data[at + 35]]) as usize;
                let payload_start = at + 36;
                let Some(record_end) = payload_start.checked_add(len) else { break };
                if record_end > data.len() {
                    break;
                }
                let mut key = [0u8; 32];
                key.copy_from_slice(&data[at..at + 32]);
                index.insert(key, (payload_start as u64, len as u32));
                at = record_end;
            }
            valid_end = at as u64;
            true
        } else {
            false
        };
        #[cfg(not(windows))]
        let scanned_mapped = false;

        if !scanned_mapped && file_len > 0 {
            use std::io::{BufReader, Read};
            let mut r = BufReader::new(File::open(&path)?);
            let mut at = 0u64;
            let mut hdr = [0u8; 36];
            while r.read_exact(&mut hdr).is_ok() {
                let len = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]);
                let payload_start = at + 36;
                let Some(record_end) = payload_start.checked_add(u64::from(len)) else { break };
                if record_end > file_len || r.seek_relative(i64::from(len)).is_err() {
                    break;
                }
                let mut key = [0u8; 32];
                key.copy_from_slice(&hdr[..32]);
                index.insert(key, (payload_start, len));
                at = record_end;
            }
            valid_end = at;
        }

        let eof = file_len.max(valid_end);
        tracing::info!(
            entries = index.len(),
            bytes = file_len,
            "packed shader cache ready"
        );
        Ok(Self {
            #[cfg(windows)]
            mapped,
            reader,
            writer: Mutex::new((writer_file, eof)),
            index: RwLock::new(index),
        })
    }

    fn key_for(build: &[u8; 32], container: &[u8]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(build);
        h.update(container);
        *h.finalize().as_bytes()
    }

    fn get_decoded(&self, key: &[u8; 32]) -> Option<(HostShader, Vec<u8>)> {
        let (off, len) = {
            let idx = self.index.read().unwrap_or_else(|e| e.into_inner());
            *idx.get(key)?
        };
        #[cfg(windows)]
        if let Some(ref m) = self.mapped {
            let end = (off as usize).checked_add(len as usize)?;
            if end <= m.len {
                return decode(&m.bytes()[off as usize..end]);
            }
        }
        let mut buf = vec![0u8; len as usize];
        self.read_at(off, &mut buf).ok()?;
        decode(&buf)
    }

    fn read_at(&self, mut off: u64, mut dst: &mut [u8]) -> std::io::Result<()> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            while !dst.is_empty() {
                let n = self.reader.seek_read(dst, off)?;
                if n == 0 {
                    return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"));
                }
                off += n as u64;
                dst = &mut dst[n..];
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            use std::os::unix::fs::FileExt;
            while !dst.is_empty() {
                let n = self.reader.read_at(dst, off)?;
                if n == 0 {
                    return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"));
                }
                off += n as u64;
                dst = &mut dst[n..];
            }
            Ok(())
        }
    }

    fn put(&self, key: [u8; 32], payload: &[u8]) {
        let Ok(len) = u32::try_from(payload.len()) else { return };
        let mut record = Vec::with_capacity(36 + payload.len());
        record.extend_from_slice(&key);
        record.extend_from_slice(&len.to_le_bytes());
        record.extend_from_slice(payload);
        let mut w = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let start = w.0.metadata().map_or(w.1, |m| m.len());
        if w.0.write_all(&record).is_ok() {
            let payload_off = start + 36;
            w.1 = start + record.len() as u64;
            drop(w);
            self.index.write().unwrap_or_else(|e| e.into_inner()).insert(key, (payload_off, len));
        }
    }
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir.clone()) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
            if pack_enabled() {
                match ShaderPack::open(&dir) {
                    Ok(pack) => {
                        let _ = PACK.set(pack);
                    }
                    Err(e) => tracing::warn!(error = %e, "packed shader cache unavailable; using loose files"),
                }
            }
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Since the start: entries of an earlier build of the translator met,
/// those of them translated again, and those that came out different.
pub fn stale_counts() -> (u64, u64, u64) {
    (STALE.load(Ordering::Relaxed), REFRESHED.load(Ordering::Relaxed), CHANGED.load(Ordering::Relaxed))
}

/// What identifies a translation beside its container: the translator's
/// version (or with `VICTORY_SHADER_KEY=source` its sources), the form of
/// entries, the settings it runs with, and what it was told of the host.
/// Not our executable: a rebuild of anything else used to translate every
/// shader again.
fn build() -> [u8; 32] {
    // Ensure the host device is probed so wave/mesh/barycentric targets are set before hashing.
    let _ = crate::host::host();
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = if keyed_by_source() {
            SOURCE.as_bytes().to_vec()
        } else {
            format!("version {}", victory_shader::TRANSLATOR_VERSION).into_bytes()
        };
        bytes.extend_from_slice(&FORMAT.to_le_bytes());
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Ray-node lowering returns misses instead of reading BVH data when enabled.
        // Keep the translations made with this setting separate on disk.
        if victory_shader::emit::rt_miss() {
            bytes.extend_from_slice(b"VICTORY_RT_MISS=1");
            if victory_shader::emit::shadow_rays_lit() {
                bytes.extend_from_slice(b"VICTORY_SHADOW_RAYS_LIT=1");
            }
        }
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a wave64 program:
        // without them here a run with `VICTORY_WAVE_WIDE=0` was
        // served the translations an earlier run of the same
        // executable had cached with the switch unset.
        for name in [
            "VICTORY_WAVE_WIDE",
            "VICTORY_WAVE_DEEP_SKIPS",
            "VICTORY_WAVE_OWN_BITS",
            "VICTORY_WAVE_LOCAL",
            "VICTORY_LDS_FLAGS",
            "VICTORY_F16_NEAREST",
            "VICTORY_HELPER_OWN",
            "VICTORY_FIRSTLANE_OWN",
            "VICTORY_FIRST_HALF",
            "VICTORY_STRICT_JOINS",
            "VICTORY_MESH_OUTPUT_STRICT",
            "VICTORY_BVH_FENCES",
            "VICTORY_BVH_BOUNDS",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        // Renderer port 5 (`VICTORY_PORT_CBV=1`): constant buffers read as raw
        // bytes. Only when on, so the translations cached without it keep
        // their key.
        if victory_shader::emit::constants_raw() {
            bytes.extend_from_slice(b"VICTORY_PORT_CBV=1");
        }
        // Pixel colour outputs held to the HDR range (`VICTORY_HDR_CLAMP=1`);
        // only when on, for the same reason.
        if victory_shader::emit::hdr_clamp() {
            bytes.extend_from_slice(b"VICTORY_HDR_CLAMP=1");
        }
        // `VICTORY_TABLE_SLOT_WORDS=1` (frozen faces, Drumroll): 16-bit typed
        // accesses through tables ask for their view's format kind. Only when
        // on, as above.
        if victory_shader::emit::table_slot_words() {
            bytes.extend_from_slice(b"VICTORY_TABLE_SLOT_WORDS=1");
        }
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    let host_cfg = victory_shader::emit::host_settings();
    for value in host_cfg {
        hash.update(&value.to_le_bytes());
    }
    // Invalidate pre-fix wave32 compute & emulated-mesh translations on
    // WaveLaneCountMax=32 hosts (NVIDIA) without touching AMD (`host_cfg[0] == 64`)
    // cache keys or versions. `WAVE32_MS_V2` is mixed only when `emulate_mesh`
    // (`host_cfg[5] != 0`) is active, so native-mesh NVIDIA caches stay hot too.
    if host_cfg[0] == 32 {
        hash.update(b"WAVE32_CS_V5");
        if host_cfg[5] != 0 {
            hash.update(b"WAVE32_MS_V2");
            // Non-default Task 31 A/B switches only: defaults leave the key
            // byte-identical, and AMD / native-mesh NVIDIA are never touched.
            if !victory_shader::emit::mesh_fast_on() {
                hash.update(b"VICTORY_MESH_FAST=0");
            }
            if !victory_shader::emit::mesh_full_on() {
                hash.update(b"VICTORY_MESH_FULL=0");
            }
            if !victory_shader::emit::mesh_oob_cull_on() {
                hash.update(b"VICTORY_MESH_OOB_CULL=0");
            }
            if victory_shader::emit::pascal_bary_on() {
                hash.update(b"VICTORY_PASCAL_BARY=1");
            }
        }
        // Non-default wave32 CS bisect switches only: defaults leave the key
        // byte-identical on both AMD and default wave32 NVIDIA hosts.
        if !victory_shader::emit::single_wave_enabled() {
            hash.update(b"VICTORY_WAVE_SINGLE_WAVE=0");
        }
        if !victory_shader::emit::lds_regions_enabled() {
            hash.update(b"VICTORY_LDS_REGIONS=0");
        }
        if !victory_shader::emit::local_any_enabled() {
            hash.update(b"VICTORY_WAVE_LOCAL_ANY=0");
        }
        if !victory_shader::emit::w32_exact_approx_enabled() {
            hash.update(b"VICTORY_W32_EXACT_APPROX=0");
        }
        if !victory_shader::emit::w32_dpp_rowmask_fix_on() {
            hash.update(b"VICTORY_W32_DPP_ROWMASK_FIX=0");
        }
        if !victory_shader::emit::w32_firstlane_fix_on() {
            hash.update(b"VICTORY_W32_FIRSTLANE_FIX=0");
        }
        for name in ["VICTORY_W32_PLAIN", "VICTORY_W32_FORCE_FOLD"] {
            if let Some(value) = std::env::var_os(name)
                && !value.is_empty()
            {
                hash.update(name.as_bytes());
                hash.update(b"=");
                hash.update(value.as_encoded_bytes());
                hash.update(&[0]);
            }
        }
        for name in [
            "VICTORY_PAIR_MEET",
            "VICTORY_PAIR_MEET_SKIP",
            "VICTORY_LDS_LOCKSTEP",
            "VICTORY_WAVE_RETIRE",
            "VICTORY_EXACT64",
            "VICTORY_WAVE_WIDE_FALLBACK_SKIP",
            "VICTORY_WAVE_FOLDED",
            "VICTORY_MINMAX_NONZERO",
            "VICTORY_MED3_CLAMP",
            "VICTORY_WAVE_STRICT_DIGESTS",
            "VICTORY_WAVE_NOLOCAL_DIGESTS",
            "VICTORY_WAVE_IDIOM_FIRST",
        ] {
            hash.update(name.as_bytes());
            hash.update(b"=");
            if let Some(value) = std::env::var_os(name) {
                hash.update(value.as_encoded_bytes());
            }
            hash.update(&[0]);
        }
    }
    // Emulated mesh shaders run in waves of 32 on hosts of at most 32 lanes
    // (v0.2.8): only their key changes, so AMD caches stay as they are and a
    // 32-lane host never gets its old refused WaveSize(64) translations back.
    if host_cfg[0] == 32 && victory_shader::emit::emulate_mesh() {
        hash.update(b"emulated mesh: waves of 32 on 32-lane hosts");
    }
    *hash.finalize().as_bytes()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Per-container cache key: keeps the existing key for every shader unaffected
/// by `VICTORY_EARLY_DEPTH`, and mixes `VICTORY_EARLY_DEPTH=1` ONLY for pixel
/// shaders whose `DB_SHADER_CONTROL` bit 12 triggers `ForceEarlyDepthStencil`.
fn key_for(container: &[u8]) -> [u8; 32] {
    let base = build();
    if victory_shader::emit::early_depth_affected(container) {
        let mut h = blake3::Hasher::new();
        h.update(&base);
        h.update(b"VICTORY_EARLY_DEPTH=1");
        *h.finalize().as_bytes()
    } else {
        base
    }
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    let translate = |c: &[u8]| {
        let hash = blake3::hash(c).to_hex();
        victory_shader::emit::with_shader(&hash[..16], || victory_shader::emit::translate(c))
            .map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => cached_with_pack(cache, PACK.get(), &key_for(container), SOURCE, container, translate, true)?,
        None => translate(container)?,
    };
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// Whether to profile actual (cache-miss) shader translations that take the SM 6.6 mesh
/// emulation path.
fn sm66_profile_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SM66_PROFILE").is_some_and(|v| v == "1"))
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let profile = sm66_profile_on();
    let translate = |c: &[u8]| {
        let hash = blake3::hash(c).to_hex();
        let started = profile.then(std::time::Instant::now);
        let _span = crate::timeline::span("shader: translate a cache-miss container");
        let result = victory_shader::emit::with_shader(&hash[..16], || victory_shader::emit::translate(c));
        if let (Some(started), Ok(shader)) = (started, &result)
            && let Some(emu) = &shader.mesh_emulation
        {
            let (emulated, lowered, still_wave64, fast, full) =
                victory_shader::emit::wave32_mesh_stats();
            let host = victory_shader::emit::host_settings();
            tracing::info!(
                hash = %&hash[..16],
                translation_us = started.elapsed().as_micros() as u64,
                container_bytes = c.len(),
                compute_dxil_bytes = shader.dxil.len(),
                pass_through_vs_dxil_bytes = emu.vs_dxil.len(),
                max_vertices = emu.max_vertices,
                max_primitives = emu.max_primitives,
                group_stride_bytes = emu.group_stride_bytes,
                host_wave_min = host[1],
                host_wave_max = host[0],
                wave32_stats_applicable = host[0] == 32,
                wave32_emulated = emulated,
                wave32_lowered = lowered,
                wave32_still_64 = still_wave64,
                wave32_fast = fast,
                wave32_full = full,
                "SM6.6 mesh-emulation translation profile"
            );
        }
        result.map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => cached_with_pack(cache, PACK.get(), &key_for(container), SOURCE, container, translate, refresh_in_runs()),
        None => translate(container),
    }
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<'a, F> {
    translate: F,
    /// The build of the translator, written into the entry.
    source: &'a str,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<'_, F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        Ok(encode(&shader, self.source))
    }
}

/// `refresh`: an entry an earlier build of the translator made is
/// translated again (and replaced) rather than served.
#[cfg(test)]
fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    cached_by(cache, build, SOURCE, container, translate, refresh)
}

/// Looks up or translates a shader through `pack` (zero-syscall mapped pack
/// store) when available, falling back to reading (and promoting) legacy loose
/// files from `cache`, and writing new translations directly into `pack`.
fn cached_with_pack(
    cache: &Cache,
    pack: Option<&ShaderPack>,
    build: &[u8; 32],
    source: &str,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    let Some(pack) = pack else {
        return cached_by(cache, build, source, container, translate, refresh);
    };
    let key = ShaderPack::key_for(build, container);
    let mut old: Option<HostShader> = None;

    // 1. Fast path: memory-mapped / indexed packed store (zero file opens).
    if let Some((shader, made_by)) = pack.get_decoded(&key) {
        if made_by == source.as_bytes() {
            HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(shader);
        }
        STALE.fetch_add(1, Ordering::Relaxed);
        if !refresh {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::info!("shader translations of an earlier build of the translator (same version) are served; `victory shaders` translates them again");
            }
            HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(shader);
        }
        old = Some(shader);
    }

    // 2. Legacy loose-file fallback: read existing loose file & promote into pack.
    if old.is_none() {
        let input = [&build[..], container].concat();
        let probe = Translate {
            translate: &translate,
            source,
            ran: AtomicBool::new(false),
        };
        let legacy_path = cache.path_for(&CacheKey::new(&probe, &input));
        if legacy_path.is_file()
            && let Ok(raw) = std::fs::read(&legacy_path)
            && let Some((shader, made_by)) = decode(&raw)
        {
            if made_by == source.as_bytes() {
                pack.put(key, &raw);
                HITS.fetch_add(1, Ordering::Relaxed);
                return Ok(shader);
            }
            STALE.fetch_add(1, Ordering::Relaxed);
            if !refresh {
                pack.put(key, &raw);
                HITS.fetch_add(1, Ordering::Relaxed);
                return Ok(shader);
            }
            old = Some(shader);
        }
    }

    // 3. Cache miss (or refresh of stale entry): translate once and append to pack.
    let shader = translate(container)?;
    let encoded = encode(&shader, source);
    pack.put(key, &encoded);
    if let Some(prev) = old {
        REFRESHED.fetch_add(1, Ordering::Relaxed);
        if prev != shader {
            CHANGED.fetch_add(1, Ordering::Relaxed);
        }
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    Ok(shader)
}

/// [`cached`] with the build of the translator given (`source`).
fn cached_by(
    cache: &Cache,
    build: &[u8; 32],
    source: &str,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        source,
        ran: AtomicBool::new(false),
    };
    let mut old: Option<HostShader> = None;
    for _ in 0..3 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some((shader, made_by)) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let ran = converter.ran.load(Ordering::Relaxed);
            if !ran && made_by != source.as_bytes() {
                STALE.fetch_add(1, Ordering::Relaxed);
                if refresh && old.is_none() {
                    // Translated again in its place; what came out before
                    // is what the new one is compared with.
                    tracing::debug!(path = %path.display(), "shader cache entry of an earlier translator; translating again");
                    old = Some(shader);
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::info!("shader translations of an earlier build of the translator (same version) are served; `victory shaders` translates them again");
                }
            }
            if let Some(old) = old.take() {
                REFRESHED.fetch_add(1, Ordering::Relaxed);
                if old != shader {
                    CHANGED.fetch_add(1, Ordering::Relaxed);
                }
            }
            let (counter, what) = if ran {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH3";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists, after the build of the
/// translator that made the entry (`source`, length-prefixed).
fn encode(s: &HostShader, source: &str) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    word(&mut out, source.len() as u32);
    out.extend(source.as_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    match &s.mesh_emulation {
        Some(emu) => {
            word(&mut out, 1);
            word(&mut out, emu.vs_dxil.len() as u32);
            out.extend(&emu.vs_dxil);
            word(&mut out, emu.max_vertices);
            word(&mut out, emu.max_primitives);
            word(&mut out, emu.group_stride_bytes);
        }
        None => word(&mut out, 0),
    }
    out
}

/// The shader and the build of the translator that made it.
fn decode(bytes: &[u8]) -> Option<(HostShader, Vec<u8>)> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let made_by = r.list()?;
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let mesh_emulation = match r.word()? {
        0 => None,
        1 => Some(MeshEmulation {
            vs_dxil: r.list()?,
            max_vertices: r.word()?,
            max_primitives: r.word()?,
            group_stride_bytes: r.word()?,
        }),
        _ => return None,
    };
    r.0.is_empty().then_some((
        HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        mesh_emulation,
        },
        made_by,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            mesh_emulation: None,
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH3 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail, false).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader(), "made by");
        assert_eq!(decode(&bytes), Some((shader(), b"made by".to_vec())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        // Entries of the encoding before the translator's build was in them.
        let mut v1 = bytes.clone();
        v1[3] = b'1';
        assert_eq!(decode(&v1), None);

        let mut emu_shader = shader();
        emu_shader.mesh_emulation = Some(MeshEmulation {
            vs_dxil: vec![1, 2, 3, 4],
            max_vertices: 64,
            max_primitives: 84,
            group_stride_bytes: 4096,
        });
        let emu_bytes = encode(&emu_shader, "made by");
        assert_eq!(decode(&emu_bytes), Some((emu_shader, b"made by".to_vec())));
    }

    /// An entry an earlier build of the translator made, under the same
    /// version: served as it is; when refreshing translated again in its
    /// place, and a different result counted.
    #[test]
    fn entries_of_an_earlier_translator_are_served_or_refreshed() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [9u8; 32];
        let container = b"a container of an earlier build".as_slice();
        let runs = AtomicU64::new(0);
        let old = || {
            let mut s = shader();
            s.dxil = b"the old translation".to_vec();
            s
        };
        let first = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(old())
        };
        assert_eq!(cached_by(&cache, &build, "build a", container, first, false), Ok(old()));
        let now = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        let (stale, refreshed, changed) = stale_counts();
        // The next build, same version: the old translation, not translated.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, false), Ok(old()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // Refreshing: translated again and kept.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, true), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // Now the entry is this build's: served when refreshing too.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, true), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // (Other tests count too; these at least.)
        let (s, r, c) = stale_counts();
        assert!(s >= stale + 2 && r > refreshed && c > changed, "{s} {r} {c}");
    }

    #[test]
    fn packed_shader_cache_roundtrips_promotes_legacy_and_refreshes() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [11u8; 32];
        let legacy_container = b"legacy loose shader".as_slice();
        let new_container = b"packed only shader".as_slice();

        let runs = AtomicU64::new(0);
        let make_old = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            let mut s = shader();
            s.dxil = b"v1 dxil".to_vec();
            Ok(s)
        };
        assert!(cached_by(&cache, &build, "src-a", legacy_container, make_old, false).is_ok());
        assert_eq!(runs.load(Ordering::Relaxed), 1);

        let pack = ShaderPack::open(dir.path()).unwrap();
        let got = cached_with_pack(&cache, Some(&pack), &build, "src-a", legacy_container, make_old, false).unwrap();
        assert_eq!(got.dxil, b"v1 dxil");
        assert_eq!(runs.load(Ordering::Relaxed), 1, "legacy loose file promoted without re-translating");

        let make_new = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached_with_pack(&cache, Some(&pack), &build, "src-a", new_container, make_new, false),
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        assert_eq!(
            cached_with_pack(&cache, Some(&pack), &build, "src-a", new_container, make_new, false),
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        drop(pack);
        let pack2 = ShaderPack::open(dir.path()).unwrap();
        assert_eq!(
            cached_with_pack(&cache, Some(&pack2), &build, "src-a", new_container, make_new, false),
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);
    }
}
