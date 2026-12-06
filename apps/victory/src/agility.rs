//! Selects the D3D12 Agility SDK runtime before the delay-loaded D3D12 DLL
//! is first used.
//!
//! The DXIL emitter needs Shader Model 6.6 for directly indexed descriptor
//! heaps. The bundled Agility SDK is 1.620.x. On a machine with a different
//! runtime in D3D12\, choose that runtime's own version instead of asking the
//! loader for a mismatched one. VICTORY_AGILITY=0 selects the system runtime,
//! which is useful when diagnosing driver/runtime faults.
//!
//! If the bundled DLL is absent or not an Agility SDK build, the system
//! runtime is selected. build.rs delay-loads d3d12.dll so this decision is
//! made before the loader reads the two exported values.

use std::sync::atomic::{AtomicU32, Ordering};

/// The version of the runtime in D3D12\ (package 1.620.2), or the version
/// selected by choose before d3d12.dll is loaded.
#[unsafe(no_mangle)]
#[used]
#[allow(non_upper_case_globals)]
pub static D3D12SDKVersion: AtomicU32 = AtomicU32::new(620);

/// Selects the runtime version matching the DLL beside the executable, or
/// the OS runtime when no bundled Agility DLL is present.
pub fn choose() {
    let use_system = std::env::var("VICTORY_AGILITY")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "system"));
    let core = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("D3D12").join("D3D12Core.dll")));
    let bytes = core.as_ref().and_then(|p| std::fs::read(p).ok());

    let (version, why) = match (use_system, bytes.as_deref().map(agility_version)) {
        (true, _) => (os_runtime(), "VICTORY_AGILITY=0"),
        (false, None) => (os_runtime(), "no bundled D3D12Core.dll"),
        (false, Some(None)) => (os_runtime(), "bundled D3D12Core.dll has no Agility file version"),
        (false, Some(Some(620))) => (620, "bundled D3D12Core.dll"),
        (false, Some(Some(version))) => (version, "bundled D3D12Core.dll version"),
    };

    D3D12SDKVersion.store(version, Ordering::Relaxed);
    eprintln!("D3D12 runtime: requesting SDK version {version} ({why})");
}

/// The Agility SDK version in a D3D12Core.dll file version
/// (1.<sdk>.<patch>.0), read from its VS_FIXEDFILEINFO.
fn agility_version(dll: &[u8]) -> Option<u32> {
    let signature = 0xFEEF_04BD_u32.to_le_bytes();
    let at = dll.windows(4).position(|w| w == signature)?;
    let most = u32::from_le_bytes(dll.get(at + 8..at + 12)?.try_into().ok()?);
    let (major, minor) = (most >> 16, most & 0xffff);
    (major == 1 && minor >= 600).then_some(minor)
}

/// The version exported by Windows' own System32\D3D12Core.dll.
/// Version 4 is used when the system file cannot be inspected.
fn os_runtime() -> u32 {
    let system = std::env::var_os("SystemRoot")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| r"C:\Windows".into());
    std::fs::read(system.join("System32").join("D3D12Core.dll"))
        .ok()
        .and_then(|dll| exported_sdk_version(&dll))
        // Wine exports the symbol as code instead of a version data value.
        .filter(|v| (4..10_000).contains(v))
        .unwrap_or(4)
}

/// Reads the D3D12SDKVersion data export from a PE32+ D3D12Core.dll.
fn exported_sdk_version(dll: &[u8]) -> Option<u32> {
    let u16_at = |at: usize| Some(u16::from_le_bytes(dll.get(at..at.checked_add(2)?)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(dll.get(at..at.checked_add(4)?)?.try_into().ok()?));

    let pe = usize::try_from(u32_at(0x3c)?).ok()?;
    if dll.get(pe..pe.checked_add(4)?)? != b"PE\0\0" {
        return None;
    }
    let sections = usize::from(u16_at(pe.checked_add(6)?)?);
    let optional = pe.checked_add(24)?;
    let optional_size = usize::from(u16_at(pe.checked_add(20)?)?);
    let table = optional.checked_add(optional_size)?;
    // PE32+ only; the export data directory starts at offset 112.
    if u16_at(optional)? != 0x20b || optional_size < 120 {
        return None;
    }

    let offset = |rva: u32| -> Option<usize> {
        for i in 0..sections {
            let section = table.checked_add(i.checked_mul(40)?)?;
            let size = u32_at(section.checked_add(8)?)?;
            let va = u32_at(section.checked_add(12)?)?;
            let raw_size = u32_at(section.checked_add(16)?)?;
            let raw = u32_at(section.checked_add(20)?)?;
            let end = va.checked_add(size.max(raw_size))?;
            if va <= rva && rva < end {
                let file_offset = u64::from(raw) + u64::from(rva - va);
                return usize::try_from(file_offset).ok();
            }
        }
        None
    };

    let export_rva = u32_at(optional.checked_add(112)?)?;
    let exports = offset(export_rva)?;
    // IMAGE_EXPORT_DIRECTORY: NumberOfFunctions, NumberOfNames, and arrays.
    let functions = usize::try_from(u32_at(exports.checked_add(20)?)?).ok()?;
    let count = usize::try_from(u32_at(exports.checked_add(24)?)?).ok()?;
    let functions_at = offset(u32_at(exports.checked_add(28)?)?)?;
    let names_at = offset(u32_at(exports.checked_add(32)?)?)?;
    let ordinals_at = offset(u32_at(exports.checked_add(36)?)?)?;

    (0..count).find_map(|i| {
        let name_rva = u32_at(names_at.checked_add(i.checked_mul(4)?)?)?;
        let name = offset(name_rva)?;
        if dll.get(name..name.checked_add(16)?)? != b"D3D12SDKVersion\0" {
            return None;
        }
        let ordinal = usize::from(u16_at(ordinals_at.checked_add(i.checked_mul(2)?)?)?);
        if ordinal >= functions {
            return None;
        }
        let value_rva = u32_at(functions_at.checked_add(ordinal.checked_mul(4)?)?)?;
        let value = offset(value_rva)?;
        u32_at(value)
    })
}

/// The path export read by D3D12 (const char*).
#[repr(transparent)]
pub struct SdkPath(*const u8);

// SAFETY: the pointer addresses a static NUL-terminated string.
unsafe impl Sync for SdkPath {}

#[unsafe(no_mangle)]
#[used]
#[allow(non_upper_case_globals)]
pub static D3D12SDKPath: SdkPath = SdkPath(c".\\D3D12\\".as_ptr().cast());

#[cfg(test)]
mod tests {
    use super::*;

    fn fixed(major: u32, minor: u32) -> Vec<u8> {
        let mut bytes = vec![0u8; 32];
        bytes.extend_from_slice(&0xFEEF_04BD_u32.to_le_bytes());
        bytes.extend_from_slice(&0x0001_0000_u32.to_le_bytes());
        bytes.extend_from_slice(&((major << 16) | minor).to_le_bytes());
        bytes.extend_from_slice(&0x0002_0000_u32.to_le_bytes());
        bytes
    }

    #[test]
    fn agility_runtimes_are_read_from_their_file_versions() {
        assert_eq!(agility_version(&fixed(1, 620)), Some(620));
        assert_eq!(agility_version(&fixed(1, 619)), Some(619));
        assert_eq!(agility_version(&fixed(1, 614)), Some(614));
    }

    #[test]
    fn a_system_file_version_is_not_an_agility_runtime() {
        assert_eq!(agility_version(&fixed(10, 0)), None);
        assert_eq!(agility_version(b"no version here"), None);
    }

    fn pe_with_sdk_export(version: u32) -> Vec<u8> {
        fn u16_at(bytes: &mut [u8], at: usize, value: u16) {
            bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
        }
        fn u32_at(bytes: &mut [u8], at: usize, value: u32) {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }

        let mut dll = vec![0u8; 0x500];
        let pe = 0x80;
        let optional = pe + 24;
        let section = optional + 0xf0;
        dll[0..2].copy_from_slice(b"MZ");
        u32_at(&mut dll, 0x3c, pe as u32);
        dll[pe..pe + 4].copy_from_slice(b"PE\0\0");
        u16_at(&mut dll, pe + 6, 1);
        u16_at(&mut dll, pe + 20, 0xf0);
        u16_at(&mut dll, optional, 0x20b);
        u32_at(&mut dll, optional + 112, 0x1000);
        u32_at(&mut dll, optional + 116, 0x100);

        // One section maps RVA 0x1000..0x12ff to file offset 0x200..0x4ff.
        u32_at(&mut dll, section + 8, 0x300);
        u32_at(&mut dll, section + 12, 0x1000);
        u32_at(&mut dll, section + 16, 0x300);
        u32_at(&mut dll, section + 20, 0x200);

        let export = 0x200;
        u32_at(&mut dll, export + 20, 1);
        u32_at(&mut dll, export + 24, 1);
        u32_at(&mut dll, export + 28, 0x1040);
        u32_at(&mut dll, export + 32, 0x1044);
        u32_at(&mut dll, export + 36, 0x1048);
        u32_at(&mut dll, 0x240, 0x1050);
        u32_at(&mut dll, 0x244, 0x1060);
        u16_at(&mut dll, 0x248, 0);
        u32_at(&mut dll, 0x250, version);
        dll[0x260..0x270].copy_from_slice(b"D3D12SDKVersion\0");
        dll
    }

    #[test]
    fn reads_the_sdk_version_from_a_pe_data_export() {
        assert_eq!(exported_sdk_version(&pe_with_sdk_export(620)), Some(620));
        assert_eq!(exported_sdk_version(&pe_with_sdk_export(4)), Some(4));
    }

    #[test]
    fn invalid_or_truncated_pe_files_are_rejected() {
        assert_eq!(exported_sdk_version(&[0u8; 256]), None);
        assert_eq!(exported_sdk_version(b"MZ"), None);
    }
}
