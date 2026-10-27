# MotionForge benchmark harness

Run `make bench` or `cargo run -p motionforge-benchmarks --release` inside the Nix development
shell. Set `MOTIONFORGE_BENCH_ITERATIONS` to control the measured frame count, for example:

```sh
MOTIONFORGE_BENCH_ITERATIONS=128 \
  nix develop --command cargo run -p motionforge-benchmarks --release
```

The harness emits five measurements for the same `1920x1080` RGBA8 frame and nine-effect chain:

- `graph_build` measures CPU graph construction and validation without GPU work. Its iteration
  count can be controlled with `MOTIONFORGE_BENCH_GRAPH_ITERATIONS`.
- `gpu_no_readback` reuses one validated plan and measures upload, compute, command submission,
  and completion without staging the output back to the host.
- `session_with_readback` measures the bounded streaming session, including asynchronous output
  readback and packed host pixels.
- `high_level_sync` measures one public `GraphSession::process` call at a time, including
  synchronous readback.
- `high_level` measures the public `GraphSession::process_frames` path. It automatically keeps
  several submissions in flight, like the lower-level session, while preserving the graph/session
  API.
  It uses a shorter sample count to keep the host fixture allocation bounded.

The engine automatically fuses compatible color stages and reuses the validated graph plan,
upload/readback allocations, and texture views across frames. These are regression measurements,
not portable performance claims: record the GPU, OS, build profile, and both iteration variables
with any comparison.
