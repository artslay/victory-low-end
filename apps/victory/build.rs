fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    // The Agility SDK reads these data exports from the executable when
    // d3d12.dll is loaded. no_mangle preserves the COFF symbol names, but
    // does not add them to the PE export directory; explicitly export both
    // symbols from the final Windows executable.
    //
    // Delay-load d3d12.dll so agility.rs can select the matching runtime
    // before the loader reads D3D12SDKVersion and D3D12SDKPath.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
}
