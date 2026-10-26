use std::{fs, path::PathBuf, thread, time::Duration};

use motionforge::{StorageBufferBinding, StorageBufferDescriptor, StorageComputePass, WgpuBackend};

const ELEMENTS: u32 = 37;
const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read_write> values: array<u32>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&values)) { values[id.x] = id.x * 3u + 1u; }
}
"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("gpu_storage");
    let output = root.join("output");
    fs::create_dir_all(&output)?;
    let mut backend = WgpuBackend::new()?;
    let descriptor = StorageBufferDescriptor::storage_with_copy_src(u64::from(ELEMENTS * 4));
    let buffer = backend.create_storage_buffer(descriptor)?;
    let pass = StorageComputePass::new(
        "storage fill",
        SHADER,
        [StorageBufferBinding::read_write(&buffer)],
        [3, 1, 1],
    )?;
    let (_submission, mut ticket) = backend.execute_storage_compute_iterations_with_readback(
        &pass,
        &buffer,
        0..u64::from(ELEMENTS * 4),
        2,
    )?;
    let readback = loop {
        if let Some(readback) = backend.poll_buffer_readback(&mut ticket)? {
            break readback;
        }
        thread::sleep(Duration::from_millis(1));
    };
    let values = readback.into_u32s()?;
    if values.len() != ELEMENTS as usize || values[36] != 109 {
        return Err("storage buffer output failed semantic verification".into());
    }
    let histogram = backend.histogram_rgba8(&[
        0, 0, 0, 255, 255, 255, 255, 255, 255, 0, 0, 255, 0, 255, 0, 255,
    ])?;
    if histogram.iter().sum::<u32>() != 4 {
        return Err("GPU histogram output failed semantic verification".into());
    }
    fs::write(
        output.join("metrics.txt"),
        format!(
            "elements={} last={} iterations=2 histogram_samples={}\n",
            values.len(),
            values[36],
            histogram.iter().sum::<u32>()
        ),
    )?;
    println!("gpu storage example wrote {} values", values.len());
    Ok(())
}
