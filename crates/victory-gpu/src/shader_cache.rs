//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, CacheKey, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static PACK: OnceLock<ShaderPack> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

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

fn mix_switch(
    bytes: &mut Vec<u8>,
    name: &str,
    read: impl FnOnce(&str) -> Option<std::ffi::OsString>,
) {
    bytes.extend_from_slice(name.as_bytes());
    bytes.push(b'=');
    if let Some(value) = read(name) {
        bytes.extend_from_slice(value.as_encoded_bytes());
    }
    bytes.push(0);
}

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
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
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&limit.to_le_bytes());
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
            "VICTORY_GUARDED_DESCRIPTORS",
            "VICTORY_WAVE_WIDE_FOR",
            "VICTORY_WAVE_EARLY_OUTS",
            "VICTORY_WAVE_SELECTIVE_SKIPS",
            "VICTORY_WAVE_EARLY_OUTS_EXCHANGE",
            "VICTORY_WAVE_ATOMICS",
            "VICTORY_F16_NEAREST",
            "VICTORY_HELPER_OWN",
            "VICTORY_FIRSTLANE_OWN",
            "VICTORY_FIRST_HALF",
            "VICTORY_STRICT_JOINS",
            "VICTORY_MESH_OUTPUT_STRICT",
            "VICTORY_BVH_FENCES",
            "VICTORY_BVH_BOUNDS",
            // Opt-in Wave32 LDS hazard analysis and write-only compatibility switch.
            "VICTORY_LDS_ANALYZE",
            "VICTORY_LDS_WRITE_ONLY_OK",
            // Whether the ray-tracing node test always misses.
            "VICTORY_RT_MISS",
        ] {
            mix_switch(&mut bytes, name, |n| std::env::var_os(n));
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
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
    host_shader(container)?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    host_shader_as(container, false)
}

/// The translation of a pixel shader container for draws under the
/// console's sample mask (`victory_shader::emit::with_pixel_mask`), cached
/// apart from its plain one.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn host_shader_masked(container: &[u8]) -> Result<HostShader, String> {
    host_shader_as(container, true)
}

fn host_shader_as(container: &[u8], masked: bool) -> Result<HostShader, String> {
    let translate = |c: &[u8]| {
        let run = || victory_shader::emit::with_wide_first(wide_first(c), || victory_shader::emit::translate(c));
        if masked { victory_shader::emit::with_pixel_mask(run) } else { run() }.map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => {
            let mut build = build();
            let mut also = |what: &[u8]| build = *blake3::Hasher::new().update(&build).update(what).finalize().as_bytes();
            if masked {
                also(b"pixel-mask");
            }
            // (here and not in `build`: `VICTORY_SHADOW_RAYS_LIT` changes these programs alone)
            if victory_shader::emit::occludes_shadow_rays(container) {
                also(b"shadow-rays-occluded");
            }
            cached(cache, &build, container, translate)
        }
        None => translate(container),
    }
}

/// Whether `container` is one of the programs named in `VICTORY_WAVE_WIDE_FOR` (hashes as the
/// log names shaders, or their beginnings, separated by commas): those take the exact wave-wide
/// form before the approximate ones (`victory_shader::emit::with_wide_first`).
fn wide_first(container: &[u8]) -> bool {
    static FOR: OnceLock<Vec<String>> = OnceLock::new();
    let named = FOR.get_or_init(|| {
        std::env::var("VICTORY_WAVE_WIDE_FOR")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_lowercase())
            .filter(|h| !h.is_empty())
            .collect()
    });
    if named.is_empty() {
        return false;
    }
    let hash = blake3::hash(container).to_hex();
    named.iter().any(|h| hash.starts_with(h.as_str()))
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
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
        Ok(encode(&shader))
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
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

const MAGIC: &[u8; 4] = b"VSH1";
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

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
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

fn decode(bytes: &[u8]) -> Option<HostShader> {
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
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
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
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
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

    #[test]
    fn lds_switches_change_translation_key() {
        let hash_with = |analyze: Option<&str>, write_only: Option<&str>| {
            let mut bytes = Vec::new();
            for name in ["VICTORY_LDS_ANALYZE", "VICTORY_LDS_WRITE_ONLY_OK"] {
                mix_switch(&mut bytes, name, |n| match n {
                    "VICTORY_LDS_ANALYZE" => analyze.map(std::ffi::OsString::from),
                    "VICTORY_LDS_WRITE_ONLY_OK" => write_only.map(std::ffi::OsString::from),
                    _ => None,
                });
            }
            *blake3::hash(&bytes).as_bytes()
        };
        let k_default = hash_with(None, None);
        let k_analyze = hash_with(Some("1"), None);
        let k_both = hash_with(Some("1"), Some("1"));
        assert_ne!(k_default, k_analyze);
        assert_ne!(k_analyze, k_both);
        assert_ne!(k_default, k_both);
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
