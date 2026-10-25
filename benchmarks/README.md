# MotionForge benchmark harness

Run `cargo run -p motionforge-benchmarks --release` inside the Nix development shell.

The harness reports the backend, dimensions, iteration count, warmup duration, measured duration,
and an output checksum. It is a regression harness, not a portable performance claim: record the
GPU, OS, build profile, and `MOTIONFORGE_BENCH_ITERATIONS` value with any comparison.
