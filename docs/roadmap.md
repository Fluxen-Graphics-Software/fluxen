# MotionForge Development Roadmap

The roadmap is deliberately incremental. Every phase must leave a runnable artifact and
evidence. A later phase may refine an earlier API, but no phase should build a speculative
framework for work that has not yet been measured.

## Phase 0 — Foundation and contracts

Goal: make the project understandable and establish the smallest stable vocabulary.

Deliverables:

- target crate map and dependency direction from `docs/architecture.md`;
- `FrameDesc`, `PixelFormat`, color metadata, timestamps, and frame identity;
- neutral resource descriptors, opaque handles, usage flags, and error conventions;
- `Backend`/`Executor` contract with one encoder and one submission;
- graph-local IDs and a validated `RenderPlan`;
- a CPU/reference test backend or deterministic reference functions where practical;
- challenger review and one architecture decision record.

Exit criteria:

- neutral crates compile without wgpu or FFmpeg dependencies;
- a backend can own concrete resource types through associated types;
- the contract describes who owns resources and when a frame may be reused;
- no public abstraction mirrors the complete wgpu command surface.

## Phase 1 — First GPU vertical slice: blur

Goal: prove that the abstraction can execute useful GPU work efficiently.

Pipeline:

```text
host frame → upload → horizontal blur → vertical blur → output/readback
```

Deliverables:

- headless `motionforge-wgpu` context and adapter selection;
- WGSL blur kernels and a small CPU reference;
- one command encoder for both dispatches and one submission;
- transient buffer/texture reuse across multiple frames;
- asynchronous readback API, even if the first CLI consumer uses it simply;
- correctness test on a tiny image and a throughput benchmark.

Exit criteria:

- GPU output matches the reference within an explicit tolerance;
- repeated frames do not allocate pipelines every frame;
- benchmark reports submission count, readback stalls, and allocation behavior.

## Phase 2 — Render plan and effect chain

Goal: make multiple effects composable without coupling them to wgpu.

Deliverables:

- neutral `RenderPlan` and pass/resource declarations;
- `EffectNode` boundary for heterogeneous CLI chains;
- typed algorithm path for backend-specialized implementations;
- executor validation for resource hazards and illegal pass ordering;
- a second simple effect, such as gain, copy, or color transform.

Exit criteria:

- two effects can be chained with no intermediate CPU round-trip;
- effects never submit independently;
- the same plan can be inspected in tests without requiring a physical GPU.

## Phase 3 — Resource and pipeline performance

Goal: remove repeated per-frame overhead revealed by Phase 1 and 2 measurements.

Deliverables:

- descriptor-complete transient resource pool;
- shader module and pipeline cache with deterministic keys;
- staging/upload ring or equivalent backend-owned transfer strategy;
- double-buffered or ring-buffered asynchronous readback;
- instrumentation for CPU time, GPU time, copies, allocations, and stalls.

The first safe descriptor-keyed transient pool is implemented in `motionforge-wgpu`; it retires
resources after completed readback. Non-blocking tickets remain for the next iteration.

Exit criteria:

- cache hits and pool reuse are observable in tests/telemetry;
- no synchronization is hidden behind an innocent-looking effect API;
- a benchmark compares cold-start and steady-state throughput.

## Phase 4 — Temporal primitives

Goal: introduce the time axis as a first-class library feature.

Deliverables:

- bounded frame history/ring buffer;
- motion-vector and timestamp contracts;
- phase correlation/cross-correlation prototype;
- warp and deformation operation;
- explicit CPU sparse-work boundary for feature matching/RANSAC.

Exit criteria:

- history retention is bounded and testable;
- temporal state does not leak across independent streams;
- motion/warp results have small deterministic fixtures.

## Phase 5 — First complete effect: stabilization

Goal: deliver the first compelling end-to-end temporal effect.

Deliverables:

- motion estimation;
- trajectory smoothing;
- crop/scale policy;
- temporal warp;
- CLI command and sample input/output documentation.

Exit criteria:

- a short sample video runs through the CLI;
- output is visually inspectable and numerically smoke-tested;
- performance characteristics and known quality limits are documented.

## Phase 6 — Effect expansion

Implement in this order, guided by the primitives and measurements:

1. deflicker;
2. temporal denoise;
3. rolling-shutter correction;
4. video-aware color grading;
5. frame interpolation with occlusion handling.

Each effect gets its own brief, reference fixture, quality limitations, and benchmark. Do not
add all effect names to the public API before their execution and state contracts exist.

## Deferred tracks

These are intentionally not part of the initial implementation loop:

- CPU production backend;
- native Metal backend;
- WASM packaging/demo;
- broad feature-detection framework;
- crates.io publication and compatibility polish;
- a Buck2 build.

They remain viable because the neutral contracts use associated backend types and keep
algorithms independent of the stock wgpu implementation.
