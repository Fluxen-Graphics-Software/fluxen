use std::{fs, path::PathBuf, thread, time::Duration};

use motionforge::{StorageBufferBinding, StorageBufferDescriptor, StorageComputePass, WgpuBackend};

const ELEMENTS: u32 = 37;
macro_rules! try_string {
    ($expression:expr) => {
        $expression.map_err(|error| error.to_string())?
    };
}
const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> values: array<u32>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&values)) { values[id.x] = id.x * 3u + 1u; }
}
"#;

fn main() -> Result<(), String> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("gpu_storage");
    let output = root.join("output");
    try_string!(fs::create_dir_all(&output));
    let mut backend = try_string!(WgpuBackend::new());
    let descriptor = StorageBufferDescriptor::storage_with_copy_src(u64::from(ELEMENTS * 4));
    let buffer = try_string!(backend.create_storage_buffer(descriptor));
    let pass = try_string!(StorageComputePass::new(
        "storage fill",
        SHADER,
        [StorageBufferBinding::read_write(&buffer)],
        [3, 1, 1],
    ));
    let (_submission, mut ticket) =
        try_string!(backend.execute_storage_compute_iterations_with_readback(
            &pass,
            &buffer,
            0..u64::from(ELEMENTS * 4),
            2,
        ));
    let readback = loop {
        if let Some(readback) = try_string!(backend.poll_buffer_readback(&mut ticket)) {
            break readback;
        }
        thread::sleep(Duration::from_millis(1));
    };
    let values = try_string!(readback.into_u32s());
    if values.len() != ELEMENTS as usize || values[36] != 109 {
        return Err("storage buffer output failed semantic verification".into());
    }
    let histogram = try_string!(backend.histogram_rgba8(&[
        0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 255, 0, 255, 0, 255,
    ]));
    if histogram.iter().sum::<u32>() != 4 {
        return Err("GPU histogram output failed semantic verification".into());
    }
    try_string!(fs::write(
        output.join("metrics.txt"),
        format!(
            "elements={} last={} iterations=2 histogram_samples={}\n",
            values.len(),
            values[36],
            histogram.iter().sum::<u32>()
        ),
    ));
    println!("gpu storage example wrote {} values", values.len());
    Ok(())
}
