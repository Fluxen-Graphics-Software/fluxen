fn main() {
    let openexr = pkg_config::Config::new()
        .probe("OpenEXR")
        .expect("OpenEXR development files are required to build motionforge-exr-sys");

    let mut build = cc::Build::new();
    build.cpp(true).file("src/openexr_bridge.cpp");
    for include in openexr.include_paths {
        build.include(include);
    }
    build
        .flag_if_supported("-std=c++17")
        .compile("motionforge_exr_bridge");
    println!("cargo:rerun-if-changed=src/openexr_bridge.cpp");
}
