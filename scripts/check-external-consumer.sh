#!/usr/bin/env bash
set -euo pipefail

workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
consumer_dir="$(mktemp -d "${TMPDIR:-/tmp}/motionforge-consumer.XXXXXX")"
trap 'rm -rf "$consumer_dir"' EXIT

mkdir -p "$consumer_dir/src"
cat > "$consumer_dir/Cargo.toml" <<EOF
[package]
name = "motionforge-external-consumer-check"
version = "0.0.0"
edition = "2024"

[dependencies]
motionforge = { path = "$workspace_root/crates/motionforge", default-features = false, features = ["wgpu", "scientific"] }
EOF

cat > "$consumer_dir/src/main.rs" <<'EOF'
use motionforge::graph::RenderGraph;
use motionforge::scientific::{BinaryMask, distance_transform};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _graph = RenderGraph::new();
    let mask = BinaryMask::new(2, 1, vec![1, 0])?;
    let distances = distance_transform(&mask, [1.0, 1.0])?;
    assert_eq!(distances.values(), &[1.0, 0.0]);
    Ok(())
}
EOF

cargo check --manifest-path "$consumer_dir/Cargo.toml"
