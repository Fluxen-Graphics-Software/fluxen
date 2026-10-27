use std::{env, path::PathBuf};

#[test]
fn configured_runtime_path_is_a_regular_file() {
    let configured = env::var_os("MOTIONFORGE_ONNX_RUNTIME").map(PathBuf::from);
    match configured {
        Some(path) => assert!(
            path.is_file(),
            "MOTIONFORGE_ONNX_RUNTIME must point to a regular shared-library file: {}",
            path.display()
        ),
        None if env::var_os("MOTIONFORGE_REQUIRE_ONNX").is_some() => {
            panic!("MOTIONFORGE_REQUIRE_ONNX=1 requires MOTIONFORGE_ONNX_RUNTIME")
        }
        None => eprintln!(
            "SKIP: MOTIONFORGE_ONNX_RUNTIME is not configured; runtime configuration is optional"
        ),
    }
}
