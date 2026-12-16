fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=src/metal_bridge.mm");
        println!("cargo:rerun-if-changed=src/metal_bridge.h");
        cc::Build::new()
            .file("src/metal_bridge.mm")
            .cpp(true)
            .no_default_flags(true)
            .flag("-fobjc-arc")
            .flag("-fobjc-exceptions")
            .compile("motionforge_metal_bridge");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
