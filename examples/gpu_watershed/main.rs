use std::{fs, path::PathBuf};

use motionforge::{
    GpuWatershedConfig, GpuWatershedTiePolicy, StorageBufferDescriptor, StorageBufferUsage,
    WgpuBackend,
};

const WIDTH: u32 = 32;
const HEIGHT: u32 = 20;
const UNLABELED: u32 = u32::MAX;
macro_rules! try_string {
    ($expression:expr) => {
        $expression.map_err(|error| error.to_string())?
    };
}
fn bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn main() -> Result<(), String> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("gpu_watershed");
    let output = root.join("output");
    try_string!(fs::create_dir_all(&output));
    let config = try_string!(GpuWatershedConfig::new(WIDTH, HEIGHT, 32))
        .with_tie_policy(GpuWatershedTiePolicy::LowestMarker);
    let mut backend = try_string!(WgpuBackend::new());
    let labels_descriptor = StorageBufferDescriptor {
        size: u64::from(WIDTH * HEIGHT * 4),
        usage: StorageBufferUsage::STORAGE
            .union(StorageBufferUsage::COPY_DST)
            .union(StorageBufferUsage::COPY_SRC),
    };
    let labels = try_string!(backend.create_storage_buffer(labels_descriptor));
    let foreground = try_string!(backend.create_storage_buffer(StorageBufferDescriptor {
        size: labels.size(),
        usage: StorageBufferUsage::STORAGE.union(StorageBufferUsage::COPY_DST),
    }));
    let dimensions = try_string!(backend.create_storage_buffer(StorageBufferDescriptor {
        size: 12,
        usage: StorageBufferUsage::STORAGE.union(StorageBufferUsage::COPY_DST),
    }));
    let mut label_values = vec![UNLABELED; (WIDTH * HEIGHT) as usize];
    label_values[(HEIGHT / 2 * WIDTH + 3) as usize] = 1;
    label_values[(HEIGHT / 2 * WIDTH + WIDTH - 4) as usize] = 2;
    try_string!(backend.write_storage_buffer(&labels, &bytes(&label_values)));
    try_string!(backend.write_storage_buffer(&foreground, &bytes(&vec![1; label_values.len()])));
    try_string!(backend.write_storage_buffer(
        &dimensions,
        &bytes(&[WIDTH, HEIGHT, config.tie_policy_word()]),
    ));
    let report = try_string!(backend.execute_watershed_with_report(
        &labels,
        &foreground,
        &dimensions,
        config
    ));
    if report.unlabeled != 0 || !report.converged {
        return Err("GPU watershed did not label the foreground".into());
    }
    try_string!(fs::write(
        output.join("metrics.txt"),
        format!(
            "pixels={} unlabeled={} converged={} iterations={} tie_policy={:?}\n",
            report.labels.len(),
            report.unlabeled,
            report.converged,
            report.iterations,
            config.tie_policy
        ),
    ));
    println!("gpu watershed labeled {} pixels", report.labels.len());
    Ok(())
}
