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

## Object contour baseline

Run the deterministic cell-edge contour workloads with a GPU from the Nix development shell:

```sh
MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo run -p motionforge-benchmarks --release --bin object_contours
```

The harness reports graph construction/validation time, cold and warmed GPU submission plus final
readback time, declared dispatch count, output ring and vertex counts, fixed readback bytes, and
estimated storage bytes for a 640x360 rectangle, ring, checkerboard, island field, thin snake, and disk. Set
`MOTIONFORGE_CONTOUR_BENCH_FULL_HD=1` to repeat those workloads at 1920x1080; this can require
substantial adapter memory and should be treated as an explicit stress run. Timings include
readback and vary by adapter; compare runs on the same machine and retain each fixture's semantic
validation alongside any performance change.

On the development Mac GPU used for the current baseline, the packed 3-word edge output measured
13.1–17.2 ms warm GPU submit plus readback at 640x360 across the six cases (five-sample medians).
The same workloads read back 11,059,200 bytes, use an estimated 36,864,000 bytes of contour
storage, and declare 48 passes. Two repeated benchmark batches showed about 1–2 ms of timing noise.
The previous 4-word output read back 14,745,600 bytes, so packing reduces transfer volume by 25%;
available before/after timings do not establish a consistent end-to-end latency improvement.
These numbers are machine-specific and are not a real-time guarantee.

## ONNX host-staged benchmark

Run the deterministic Add-plus-ReLU model through both the CPU provider alone and the complete
GPU-prefix/readback/provider/upload/GPU-suffix route:

```sh
MOTIONFORGE_REQUIRE_ONNX=1 MOTIONFORGE_REQUIRE_GPU=1 \
  nix develop --command cargo run -p motionforge-benchmarks --release --bin onnx_host_staged
```

The benchmark reports model load and backend initialization separately from warm processing, plus
GPU submissions, provider calls, transfer bytes, and host copy count. On the current development
GPU at 640x360, three release runs measured provider-only warm latency at 0.85–0.87 ms (ORT
inference 0.68 ms, tensor conversion 0.17 ms). Full host-staged processing measured 7.4–10.4 ms
warm median. Each frame used two GPU submissions, one CPU provider invocation, 7,372,800 bytes of
readback, 3,686,400 bytes of upload, and three host copies. Model load was 48–124 ms and backend
initialization 23–34 ms. These are device-specific results for the synthetic Add-plus-ReLU model,
not general ONNX performance claims. Strict environment variables make unavailable ORT/GPU
prerequisites fail rather than silently skip.

## Similarity registration baseline

Measure CPU registration on the checked-in 15-frame multifocus fixture in an optimized build:

```sh
MOTIONFORGE_REGISTRATION_BENCH_SAMPLES=5 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin similarity_registration
```

The benchmark separates fixture decode and proxy creation from repeated single-pair estimates and
the concurrent 14-pair batch. It reports median and p95, worker count, confidence, overlap, and
iteration counts. The exact image set and estimator settings match `examples/multifocus`; compare
repeated runs on the same machine and build profile. This is a benchmark, not a timing-threshold
test, and the CPU/GPU output and registration-quality checks in `make examples-quality` remain
required for algorithm changes.
