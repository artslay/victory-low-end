fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    // The Agility SDK exports are read when d3d12.dll is loaded. Delay-load
    // it so apps/victory/src/agility.rs can select a matching runtime first.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
}
