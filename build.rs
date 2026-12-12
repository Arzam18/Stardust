// Compiles Fathom, the Syzygy tablebase prober, when the `syzygy` feature is on.
fn main() {
    println!("cargo:rerun-if-changed=fathom");
    #[cfg(feature = "syzygy")]
    {
        let mut build = cc::Build::new();
        build.file("fathom/tbprobe.c").include("fathom").opt_level(3).warnings(false);
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
            build.flag("-mmacosx-version-min=11.0"); // the version Rust links for
        }
        if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
            build.flag("/std:c11").flag("/experimental:c11atomics");
        }
        build.compile("fathom");
    }
}
