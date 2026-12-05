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
    /// What happens when the file is absent.
    pub without: &'static str,
}

/// What is wrong with a package's required files: those not there, and
/// those whose size differs from a known working copy.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PackageCheck {
    pub missing: Vec<&'static RequiredFile>,
    pub other_size: Vec<(&'static RequiredFile, u64)>,
}

/// Builds we support. File requirements are attached only to an exact
/// executable hash; other title builds are not guessed.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master (930.048.020)",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    // The title resolves a graphics TTD key during the opening. A package
    // without this database (for example one with ttdb_peds/props and
    // textures_loose but no graphics database) reaches its own INT3 at
    // +0x3e42541 instead of reporting the missing asset.
    required_files: &[RequiredFile {
        path: "data/ttdb/graphics/ttdb_graphics.ttpf",
        size: 34_411_776,
        without: "the title stops at its own breakpoint +0x3e42541 while loading",
    }],
}];

/// Checks the build's required files in the package folder `dir`.
pub fn check_package(build: &'static KnownBuild, dir: &std::path::Path) -> PackageCheck {
    let mut check = PackageCheck::default();
    for file in build.required_files {
        let path = file
            .path
            .split('/')
            .fold(dir.to_path_buf(), |p, part| p.join(part));
        match std::fs::metadata(&path) {
            Ok(m) if m.is_file() && m.len() == file.size => {}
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
            std::fs::File::create(path).unwrap().set_len(size).unwrap();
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
                        && !file.path.contains('\\\\')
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
        assert!(check.other_size.is_empty());
        let _ = std::fs::remove_dir_all(&missing);

        let wrong = package("wrong", Some(build.required_files[0].size / 2));
        let check = check_package(build, &wrong);
        assert!(check.missing.is_empty());
        assert_eq!(check.other_size, [(&build.required_files[0], build.required_files[0].size / 2)]);
        let _ = std::fs::remove_dir_all(&wrong);
    }
}
