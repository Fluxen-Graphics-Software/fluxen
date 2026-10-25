<div align="center">

<img src="assets/logo.jpg" alt="MotionForge logo" width="220">

# MotionForge

### GPU-powered temporal image and video processing in Rust

<p>
  <a href="https://codeberg.org/sacrilegewastaken/motionforge"><img src="https://img.shields.io/badge/source-Codeberg-2185d0?style=for-the-badge&logo=codeberg&logoColor=white" alt="Source on Codeberg"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-2f80ed?style=for-the-badge" alt="GPL-3.0 license"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-2024-ed5a29?style=for-the-badge&logo=rust&logoColor=white" alt="Rust 2024"></a>
  <a href="https://wgpu.rs"><img src="https://img.shields.io/badge/GPU-wgpu-40b4c4?style=for-the-badge" alt="wgpu backend"></a>
</p>

<p><strong>Temporal effects.</strong> <strong>Backend-neutral graphs.</strong> <strong>Static dispatch.</strong></p>

[Overview](#overview) · [Quick start](#quick-start) · [API levels](#api-levels) · [Effects](#built-in-capabilities) · [Benchmarks](#benchmarks) · [Examples](#examples) · [Architecture](#architecture)

</div>

> **Status: experimental / pre-0.1.** MotionForge is usable for experiments, demos, research
> and early integrations. The public API may change before the first stable release.

## Overview

MotionForge is a Rust library for processing **sequences of frames** on the GPU. It sits between
general-purpose computer-vision frameworks and 3D post-processing stacks: the input is a video or
camera timeline, not a game-engine G-buffer, and temporal behavior is a first-class concern.

The library combines:

- a convenient high-level effect pipeline for application code;
- a pipelined batch API that automatically overlaps several GPU frames;
- a bounded streaming session for hosts that need explicit scheduling;
- a backend-neutral render graph for custom effects and runtimes;
- wgpu and native Metal execution paths;
- professional color, compositing, EXR, VFR and temporal-processing primitives.

Pixel-heavy work runs through compute shaders. Sparse and sequential work, such as RANSAC over
feature matches, remains on the CPU where it is more appropriate.

## Quick start

MotionForge is not published as a stable crates.io release yet. Use the repository dependency while
the project is pre-0.1:

```sh
cargo add motionforge --git https://codeberg.org/sacrilegewastaken/motionforge
```

The default features enable the wgpu backend and FFmpeg transport. To keep the dependency surface
minimal, disable defaults and opt into only what the application needs:

```toml
[dependencies]
motionforge = { git = "https://codeberg.org/sacrilegewastaken/motionforge", default-features = false, features = ["wgpu"] }
```

FFmpeg/OpenEXR support requires native development libraries. The repository provides a
reproducible environment through Nix:

```sh
nix develop
```

## API levels

All examples and application code depend only on the `motionforge` facade. Internal workspace
crates are implementation details.

### High-level: convenient composition

Use `Pipeline` when the application owns `ImageBuffer` values and wants the shortest path to a GPU
effect chain.

```rust,no_run
use motionforge::{GaussianBlur, GaussianBlurEffect, ImageBuffer, Pipeline};

let mut pipeline = Pipeline::wgpu()?;
pipeline.push(GaussianBlurEffect::new(
    GaussianBlur::new(3, 1.2).expect("literal blur configuration is valid"),
));

// One frame: latency-oriented and immediately blocking.
let output: ImageBuffer = pipeline.process(input_frame)?;
# Ok::<(), motionforge::PipelineError>(())
```

For a sequence, use `process_frames`:

```rust,no_run
let outputs = pipeline.process_frames(input_frames)?;
# Ok::<(), motionforge::PipelineError>(())
```

`process_frames` is blocking from the caller's perspective, but stateless frames are submitted
with bounded GPU overlap and returned in input order. Temporal chains automatically use ordered
processing. `process` is the right choice for still images, previews and interactive controls;
`process_frames` is the right choice for video throughput.

The high-level engine automatically caches compiled graph plans, selects executable pointwise
fusion where it is safe, reuses backend allocations, and invalidates cached state when the effect
chain changes. Applications do not need to choose these optimizations manually.

### Mid-level: own scheduling

Use `WgpuProcessingSession` when the host needs explicit frame descriptors, bounded polling,
decoder integration, or direct control over submission order.

```rust,no_run
use motionforge::{EffectChain, GaussianBlur, GaussianBlurEffect, WgpuProcessingSession};

let mut effects = EffectChain::new();
effects.push(GaussianBlurEffect::new(
    GaussianBlur::new(3, 1.2).expect("literal blur configuration is valid"),
));

let mut session = WgpuProcessingSession::new(effects, 3)?;
session.submit(frame_descriptor, rgba8_pixels)?;
let completed_frames = session.finish()?;
# Ok::<(), motionforge::ProcessingSessionError>(())
```

### Low-level: graph and backend contracts

Use `motionforge::gpu` when implementing custom multi-pass effects, importing external resources,
inspecting plans, controlling optimization, or integrating an application-owned backend.

```rust,no_run
use motionforge::{gpu::RenderGraph, Executor, WgpuBackend};

let mut graph = RenderGraph::new();
let input = graph
    .import_texture(frame_descriptor.image)
    .expect("frame descriptor is valid");
graph
    .add_upload(input, rgba8_pixels)
    .expect("upload matches the imported texture");
let plan = graph.finish().expect("graph is valid");

let mut executor = Executor::new(WgpuBackend::new().expect("wgpu backend is available"));
executor.execute(&frame_descriptor, &plan)?;
# Ok::<(), motionforge::WgpuBackendError>(())
```

The levels are additive: high-level code can move down to the graph API for a specialized pass,
while the public `FrameProcessor` contract allows an application-owned runtime without changing
effect composition.

## Built-in capabilities

| Area | Current support |
| --- | --- |
| Color | Levels, exposure, gamma, curves, lift/gamma/gain, white balance, saturation, vibrance, hue rotation, LUT3D, HDR transfer functions and profiles |
| Image effects | Gaussian blur, Sobel, sharpen, affine/bilinear/projective warp, rolling-shutter correction |
| Temporal processing | Temporal blend, denoise, deflicker, interpolation contracts, stabilization, motion estimation, frame history and scheduling |
| Compositing | Photoshop-style blend modes, opacity, alpha modes, masks and layer-oriented graph operations |
| Optical effects | Procedural multi-source optical flares, occlusion, confidence maps and animation |
| Formats | RGBA8, RGBA16, RGBA16Float, RGBA32Float, 3D textures and custom WGSL resources |
| Professional IO | Flat/tiled/multipart/deep EXR, named channels, metadata, packet-level VFR and FFmpeg transport |
| Backends | wgpu by default, native Metal on macOS, backend-neutral graph contracts for future runtimes |

Custom effects can be declared through the public `ShaderEffect` API:

```rust,no_run
use motionforge::{ImageBuffer, Pipeline, ShaderEffect};

let mut pipeline = Pipeline::wgpu()?;
pipeline.push(
    ShaderEffect::new("my.invert", MY_WGSL)
        .with_parameters(vec![0; 16])
        .with_workgroup_size([16, 16, 1]),
);
let output: ImageBuffer = pipeline.process(input)?;
# Ok::<(), motionforge::PipelineError>(())
```

Custom nodes may also implement the public `EffectNode` trait when they need more control over
resources, output formats, graph metadata or temporal requirements.

## Benchmarks

The repository contains a reproducible wgpu Full HD benchmark for a nine-effect chain. Run it in
the Nix development shell:

```sh
MOTIONFORGE_BENCH_ITERATIONS=128 \
  nix develop --command cargo run -p motionforge-benchmarks --release
```

Observed range across repeated `1920x1080` RGBA8 runs, with 128 measured iterations and 64
high-level batch iterations:

| Path | Throughput | Frame time |
| --- | ---: | ---: |
| `graph_build` | ≈2,750–2,925 FPS | ≈0.34–0.36 ms |
| `gpu_no_readback` | ≈350–457 FPS | ≈2.19–2.83 ms |
| `session_with_readback` | ≈299–347 FPS | ≈2.88–3.35 ms |
| `high_level_sync` | ≈157–190 FPS | ≈5.28–6.35 ms |
| `high_level` / `process_frames` | ≈285–309 FPS | ≈3.24–3.51 ms |

`process_frames` reaches nearly the throughput of the mid-level session while keeping the public
API at the high level. `process` is intentionally latency-oriented and waits for one readback per
call. These are regression measurements from one machine, not universal hardware claims; repeat
the benchmark several times when comparing changes.

## Examples

Every example depends only on `motionforge` and contains its source plus input/output fixtures.
The suite covers:

- blur, Sobel, custom WGSL, warping and 3D volume processing;
- professional color management, curves, LUTs and post-correction;
- temporal blend, denoise, interpolation and rolling-shutter references;
- Photoshop-style compositing and optical flares;
- semantic descriptors, ROI/tile contracts and memory budgets;
- flat, tiled, multipart and deep EXR transport;
- VFR packet timestamps and automatic frame-rate detection.

Run the complete example quality gate:

```sh
make examples-quality
```

The verifier checks semantic output behavior, not only whether an image file exists. It catches
grayscale collapse, unexpected blur, channel swaps, temporal ordering errors, EXR topology
changes and timestamp regressions.

## Architecture

```text
application / CLI
        │
        ▼
motionforge facade
  ├── high-level Pipeline / process_frames
  ├── effects and algorithms
  ├── neutral RenderGraph / RenderPlan
  └── IO and format models
        │
        ▼
static execution boundary
  ├── wgpu backend: pools, pipeline cache, readback and batching
  └── Metal backend: native bridge and MSL execution
```

The graph is backend-neutral; effects declare work but never submit GPU commands. Backend choice
is static at the execution boundary, while heterogeneous effect storage is limited to graph
construction. Associated types and backend-owned resources keep the hot path free from per-pixel
dynamic dispatch.

The target architecture and invariants are documented in [docs/architecture.md](docs/architecture.md).
The public import policy is documented in [docs/public-api.md](docs/public-api.md).

## Development quality gates

```sh
nix develop --command cargo fmt --all -- --check
nix develop --command cargo test --workspace --all-targets
nix develop --command cargo clippy --workspace --all-targets -- -D warnings
nix develop --command cargo run -p motionforge-examples --bin verify-examples
```

The repository uses test-first slices, deterministic CPU references, executable GPU checks,
integration tests, example verification and visual-oracle review for image-processing changes.

## Project status and roadmap

The project is currently pre-0.1. The first public milestone focuses on a fast, composable 2D
video/image library with a stable high-level facade and an extensible graph underneath.

Planned follow-up work includes broader kernel specialization, more automatic graph scheduling,
decoder-to-GPU transport improvements, expanded backend coverage, and a future WASM target. The
existing API is intentionally allowed to evolve before 1.0.

## License

MotionForge is available under the [GNU General Public License v3.0](LICENSE).

The copyright holder also offers a separate commercial license for proprietary products and
closed-source distribution. See [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md) for the terms and
contact [Levchishin Leonid](mailto:leonidwastaken@gmail.com) for a signed agreement.
