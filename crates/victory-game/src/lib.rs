//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures). What may and may not be stored here
//! is defined in docs/asset-policy.md.

pub mod sgd5;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Package files required by this executable, with paths relative to
    /// the executable's folder.
    pub required_files: &'static [RequiredFile],
}

/// A package file that the title requires, relative to its folder
/// (`/`-separated), with its size in a known working copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequiredFile {
    pub path: &'static str,
    pub size: u64,
    /// A 64-bit texture-store key this exact title build resolves during startup.
    /// When present, the package check verifies it in the TTPF hash index.
    pub expected_texture_hash: Option<u64>,
    /// What happens when the file is absent.
    pub without: &'static str,
}

/// A required package file that exists but fails a content check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidFile {
    pub file: &'static RequiredFile,
    pub reason: &'static str,
}

/// What is wrong with a package's required files: those not there, invalid
/// in content, or whose size differs from a known working copy.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PackageCheck {
    pub missing: Vec<&'static RequiredFile>,
    pub invalid: Vec<InvalidFile>,
    pub other_size: Vec<(&'static RequiredFile, u64)>,
}

/// Builds we support. File requirements are attached only to an exact
/// executable hash; other title builds are not guessed.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master (930.048.020)",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    // The title resolves this graphics-store key during startup. Checking
    // only the file size is insufficient: a same-sized TTPF from another
    // package can still lack the key and trigger the title's INT3 at +0x3e42541.
    required_files: &[RequiredFile {
        path: "data/ttdb/graphics/ttdb_graphics.ttpf",
        size: 34_411_776,
        expected_texture_hash: Some(0xf98c_39ca_2f0c_d62a),
        without: "the title stops at its own breakpoint +0x3e42541 while loading",
    }],
}];

/// A required file that exists at the expected length but cannot be read or
/// consists entirely of zeroes. This catches an interrupted-download result.
fn unreadable_or_all_zero(path: &std::path::Path) -> bool {
    use std::io::Read;

    let Ok(mut file) = std::fs::File::open(path) else {
        return true;
    };
    let mut buffer = [0u8; 64 * 1024];
    let mut read_any = false;
    loop {
        let n = match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => return true,
        };
        read_any = true;
        if buffer[..n].iter().any(|&byte| byte != 0) {
            return false;
        }
    }
    !read_any
}

/// Checks the RDS5/ETPF index for a specific 64-bit texture key.
///
/// RDS5 stores an aligned ETPF index after its chunk table. The index has
/// one 16-byte descriptor per texture, followed by the sorted u64 hash list.
/// This reads only the headers and hash list; the large pixel payload is not
/// decompressed or copied.
fn ttp_store_has_hash(
    path: &std::path::Path,
    expected: u64,
) -> Result<bool, &'static str> {
    use std::io::{Read, Seek, SeekFrom};

    let mut file = std::fs::File::open(path).map_err(|_| "file is not readable")?;
    let file_size = file
        .metadata()
        .map_err(|_| "file metadata cannot be read")?
        .len();

    let mut header = [0u8; 24];
    file.read_exact(&mut header)
        .map_err(|_| "truncated RDS5 header")?;
    if &header[..4] != b"RDS5" {
        return Err("invalid RDS5 header");
    }

    let chunk_entries = u64::from(u32::from_le_bytes(header[4..8].try_into().unwrap()));
    if chunk_entries == 0 {
        return Err("invalid RDS5 chunk-table count");
    }
    let table_bytes = chunk_entries
        .checked_mul(8)
        .ok_or("RDS5 chunk-table size overflow")?;
    let etpf_offset = 0x10u64
        .checked_add(table_bytes)
        .and_then(|offset| offset.checked_add(0xff))
        .map(|offset| offset & !0xff)
        .ok_or("RDS5 index offset overflow")?;

    if etpf_offset.checked_add(16).is_none_or(|end| end > file_size) {
        return Err("truncated ETPF index header");
    }
    file.seek(SeekFrom::Start(etpf_offset))
        .map_err(|_| "cannot seek to ETPF index")?;
    let mut index = [0u8; 16];
    file.read_exact(&mut index)
        .map_err(|_| "truncated ETPF index header")?;
    if &index[..4] != b"ETPF" {
        return Err("missing ETPF index");
    }
    let version = u32::from_le_bytes(index[4..8].try_into().unwrap());
    if version != 0x27a {
        return Err("unsupported ETPF index version");
    }
    let texture_count = u64::from(u32::from_le_bytes(index[8..12].try_into().unwrap()));
    if texture_count == 0 {
        return Err("empty ETPF texture index");
    }

    let descriptor_bytes = texture_count
        .checked_mul(16)
        .ok_or("ETPF descriptor table size overflow")?;
    let hash_bytes = texture_count
        .checked_mul(8)
        .ok_or("ETPF hash table size overflow")?;
    let hash_offset = etpf_offset
        .checked_add(16)
        .and_then(|offset| offset.checked_add(descriptor_bytes))
        .ok_or("ETPF hash table offset overflow")?;
    let hash_end = hash_offset
        .checked_add(hash_bytes)
        .ok_or("ETPF hash table size overflow")?;
    if hash_end > file_size {
        return Err("truncated ETPF texture/hash tables");
    }

    file.seek(SeekFrom::Start(hash_offset))
        .map_err(|_| "cannot seek to ETPF hash table")?;
    let mut found = false;
    let mut previous = None;
    for _ in 0..texture_count {
        let mut bytes = [0u8; 8];
        file.read_exact(&mut bytes)
            .map_err(|_| "truncated ETPF hash table")?;
        let hash = u64::from_le_bytes(bytes);
        if previous.is_some_and(|last| hash < last) {
            return Err("ETPF texture hashes are not sorted");
        }
        found |= hash == expected;
        previous = Some(hash);
    }
    Ok(found)
}

/// Returns a concise reason why a required file's contents are invalid.
fn invalid_reason(path: &std::path::Path, required: &RequiredFile) -> Option<&'static str> {
    if unreadable_or_all_zero(path) {
        return Some("unreadable or entirely zeroed");
    }
    if let Some(hash) = required.expected_texture_hash {
        match ttp_store_has_hash(path, hash) {
            Ok(true) => {}
            Ok(false) => return Some("required TTD key is missing from the ETPF index"),
            Err(reason) => return Some(reason),
        }
    }
    None
}

/// Checks the build's required files in the package folder `dir`.
pub fn check_package(build: &'static KnownBuild, dir: &std::path::Path) -> PackageCheck {
    let mut check = PackageCheck::default();
    for file in build.required_files {
        let path = file
            .path
            .split('/')
            .fold(dir.to_path_buf(), |p, part| p.join(part));
        match std::fs::metadata(&path) {
            Ok(m) if m.is_file() && m.len() == file.size => {
                if let Some(reason) = invalid_reason(&path, file) {
                    check.invalid.push(InvalidFile { file, reason });
                }
            }
            Ok(m) if m.is_file() => check.other_size.push((file, m.len())),
            _ => check.missing.push(file),
        }
    }
    check
}

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn write_ttp_store(path: &std::path::Path, size: u64, hash: u64) {
        use std::io::{Seek, SeekFrom, Write};

        let mut file = std::fs::File::create(path).unwrap();
        file.set_len(size).unwrap();
        let mut header = [0u8; 24];
        header[..4].copy_from_slice(b"RDS5");
        header[4..8].copy_from_slice(&2u32.to_le_bytes());
        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&[0u8; 8]).unwrap(); // one minimal chunk-table entry

        file.seek(SeekFrom::Start(0x100)).unwrap();
        let mut index = [0u8; 16];
        index[..4].copy_from_slice(b"ETPF");
        index[4..8].copy_from_slice(&0x27au32.to_le_bytes());
        index[8..12].copy_from_slice(&1u32.to_le_bytes());
        file.write_all(&index).unwrap();
        file.write_all(&[0u8; 16]).unwrap(); // one descriptor
        file.write_all(&hash.to_le_bytes()).unwrap();
    }

    fn package(suffix: &str, size: Option<u64>) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "victory-game-package-{}-{id}-{suffix}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        if let Some(size) = size {
            let path = KNOWN_BUILDS[0].required_files[0]
                .path
                .split('/')
                .fold(dir.clone(), |p, part| p.join(part));
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let expected = KNOWN_BUILDS[0].required_files[0]
                .expected_texture_hash
                .unwrap();
            if size == KNOWN_BUILDS[0].required_files[0].size {
                write_ttp_store(&path, size, expected);
            } else {
                let mut file = std::fs::File::create(path).unwrap();
                file.set_len(size).unwrap();
                use std::io::Write;
                file.write_all(&[1]).unwrap();
            }
        }
        dir
    }

    #[test]
    fn known_builds_are_well_formed() {
        for build in KNOWN_BUILDS {
            assert_eq!(build.blake3.len(), 64);
            assert!(build.blake3.bytes().all(|b| b.is_ascii_hexdigit()));
            assert_eq!(
                identify(&build.blake3.to_uppercase()).map(|b| b.label),
                Some(build.label)
            );
            for file in build.required_files {
                assert!(
                    !file.path.starts_with('/')
                        && !file.path.contains('\\')
                        && !file.path.contains(".."),
                    "{}",
                    file.path
                );
                assert!(file.size > 0 && !file.without.is_empty(), "{}", file.path);
            }
        }
        assert!(identify("00").is_none());
    }

    #[test]
    fn a_complete_package_passes() {
        let build = &KNOWN_BUILDS[0];
        let dir = package("complete", Some(build.required_files[0].size));
        assert_eq!(check_package(build, &dir), PackageCheck::default());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_or_wrong_sized_file_is_reported() {
        let build = &KNOWN_BUILDS[0];
        let missing = package("missing", None);
        let check = check_package(build, &missing);
        assert_eq!(check.missing.len(), 1);
        assert!(check.invalid.is_empty());
        assert!(check.other_size.is_empty());
        let _ = std::fs::remove_dir_all(&missing);

        let wrong = package("wrong", Some(build.required_files[0].size / 2));
        let check = check_package(build, &wrong);
        assert!(check.missing.is_empty());
        assert!(check.invalid.is_empty());
        assert_eq!(check.other_size, [(&build.required_files[0], build.required_files[0].size / 2)]);
        let _ = std::fs::remove_dir_all(&wrong);
    }

    #[test]
    fn a_right_sized_zeroed_database_is_rejected() {
        let build = &KNOWN_BUILDS[0];
        let dir = package("zeroed", None);
        let path = build.required_files[0]
            .path
            .split('/')
            .fold(dir.clone(), |p, part| p.join(part));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::File::create(path)
            .unwrap()
            .set_len(build.required_files[0].size)
            .unwrap();

        let check = check_package(build, &dir);
        assert!(check.missing.is_empty());
        assert_eq!(check.invalid.len(), 1);
        assert_eq!(check.invalid[0].file, &build.required_files[0]);
        assert_eq!(check.invalid[0].reason, "unreadable or entirely zeroed");
        assert!(check.other_size.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_same_sized_ttp_store_without_the_required_key_is_rejected() {
        let build = &KNOWN_BUILDS[0];
        let dir = package("wrong-key", None);
        let path = build.required_files[0]
            .path
            .split('/')
            .fold(dir.clone(), |p, part| p.join(part));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        write_ttp_store(
            &path,
            build.required_files[0].size,
            0x0123_4567_89ab_cdef,
        );

        let check = check_package(build, &dir);
        assert_eq!(check.invalid.len(), 1);
        assert_eq!(
            check.invalid[0].reason,
            "required TTD key is missing from the ETPF index"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
