#!/usr/bin/env bash
set -euo pipefail

workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
consumer_dir="$(mktemp -d "${TMPDIR:-/tmp}/motionforge-consumer.XXXXXX")"
trap 'rm -rf "$consumer_dir"' EXIT

mkdir -p "$consumer_dir/src"
cat > "$consumer_dir/Cargo.toml" <<EOF
[package]
name = "fluxen-external-consumer-check"
version = "0.0.0"
edition = "2024"

[dependencies]
fluxen = { path = "$workspace_root/crates/fluxen", default-features = false, features = ["wgpu", "scientific"] }
EOF

awk '
    /^## Process a frame$/ { section = 1 }
    section && /^```rust$/ { snippet = 1; next }
    snippet && /^```$/ { exit }
    snippet { print }
' "$workspace_root/crates/fluxen/README.md" > "$consumer_dir/src/first_frame.rs"

cat > "$consumer_dir/src/main.rs" <<'EOF'
include!("first_frame.rs");

fn main() -> Result<(), Box<dyn std::error::Error>> {
    use fluxen::graph::ProcessingSessionError;
    use fluxen::scientific::{BinaryMask, distance_transform};
    use fluxen::wgpu::WgpuBackendError;

    let mask = BinaryMask::new(2, 1, vec![1, 0])?;
    let distances = distance_transform(&mask, [1.0, 1.0])?;
    assert_eq!(distances.values(), &[1.0, 0.0]);
    match process_first_frame() {
        Ok(frame) => {
            assert_eq!(frame.index, 7);
            assert_eq!(frame.timestamp, Timestamp(0.28));
            assert_eq!(frame.image.pixels, [255, 255, 255, 64, 255, 255, 255, 128, 0, 0, 0, 255]);
        }
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
            && matches!(error.downcast_ref::<ProcessingSessionError>(),
                        Some(ProcessingSessionError::Backend(WgpuBackendError::Context(_)))) =>
        {
            eprintln!("SKIP external consumer GPU execution ({error})");
        }
        Err(error) => return Err(error),
    }
    Ok(())
}
EOF

CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$workspace_root/target}" \
    cargo run --manifest-path "$consumer_dir/Cargo.toml"
