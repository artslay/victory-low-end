fn main() {
    println!("cargo:rerun-if-changed=VIctoryLauncher.manifest");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let manifest = std::path::PathBuf::from(
            std::env::var_os("CARGO_MANIFEST_DIR").expect("Cargo sets CARGO_MANIFEST_DIR"),
        )
        .join("VIctoryLauncher.manifest");

        // PBS_MARQUEE and PBM_SETMARQUEE are provided by Common Controls 6.0.
        // Embed the activation context in this executable so the native
        // progress bar can use its marquee animation on supported Windows.
        println!("cargo:rustc-link-arg-bin=VIctoryLauncher=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-bin=VIctoryLauncher=/MANIFESTINPUT:{}",
            manifest.display()
        );
    }
}
