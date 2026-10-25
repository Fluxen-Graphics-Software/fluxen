# MotionForge

[![License: GPLv3](https://img.shields.io/badge/license-GPLv3-blue?style=flat-square)](LICENSE)
![Status: experimental](https://img.shields.io/badge/status-experimental-orange?style=flat-square)
[![Rust: 2024 edition](https://img.shields.io/badge/rust-2024%20edition-dea584?style=flat-square&logo=rust&logoColor=white)](https://doc.rust-lang.org/edition-guide/rust-2024/index.html)
[![Built with wgpu](https://img.shields.io/badge/gpu-wgpu-40b4c4?style=flat-square)](https://wgpu.rs)

<!-- Add once the crate is published and CI runs:
[![crates.io](https://img.shields.io/crates/v/motionforge?style=flat-square)](https://crates.io/crates/motionforge)
[![docs.rs](https://img.shields.io/docsrs/motionforge?style=flat-square)](https://docs.rs/motionforge)
-->

GPU-accelerated **temporal** video processing in Rust — stabilization, denoising,
deflicker, frame interpolation — as a library and an ffmpeg-style CLI.

> **Status: early development.** The first GPU effects (Gaussian blur and Sobel), CLI output,
> cache streaming, and media validation path are implemented. APIs will break without warning
> until `0.2`.

## What it is

MotionForge processes **sequences of frames**, not isolated images and not 3D
scenes. Its input is what a camera or a video file gives you — RGB frames with a
time axis — and the effects it implements are the ones that only make sense when
the previous frames are available: motion estimation, temporal accumulation,
trajectory smoothing, optical flow.

Everything pixel-heavy runs on the GPU through compute shaders. The sparse,
sequential parts of an algorithm (RANSAC over matched features, for example) stay
on the CPU, where they belong.

## Choose your API level

MotionForge exposes three deliberately different levels of control. All examples depend only
on the `motionforge` facade.

### High-level: compose and process frames

Use `Pipeline` when the application owns decoded RGBA8 frames and wants the shortest path to a
GPU effect chain.

```rust,no_run
use motionforge::{GaussianBlur, GaussianBlurEffect, ImageBuffer, Pipeline};

let mut pipeline = Pipeline::wgpu()?;
let blur = GaussianBlur::new(3, 1.2).expect("valid blur configuration");
pipeline.push(GaussianBlurEffect::new(blur));
let output: ImageBuffer = pipeline.process(input_frame)?;
# Ok::<(), motionforge::PipelineError>(())
```

`Pipeline` owns effect composition and GPU upload/execute/readback. For long-running streams,
use the bounded `WgpuProcessingSession` instead of blocking on every frame.

### Mid-level: own the session and scheduling

Use `WgpuProcessingSession` when the application needs bounded in-flight work, ordered polling,
explicit frame descriptors, or its own decode loop.

```rust,no_run
use motionforge::{EffectChain, GaussianBlurEffect, WgpuProcessingSession};

let mut effects = EffectChain::new();
effects.push(GaussianBlurEffect::new(/* validated blur config */));
let mut session = WgpuProcessingSession::new(effects, 3)?;
session.submit(frame_descriptor, rgba8_pixels)?;
let completed = session.finish()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

### Low-level: build and inspect the render graph

Use `gpu` when implementing a custom multi-pass effect, importing external resources, controlling
plan optimization, or integrating a custom backend.

```rust,no_run
use motionforge::{gpu::RenderGraph, Executor, WgpuBackend};

let mut graph = RenderGraph::new();
let input = graph.import_texture(frame_descriptor.image)?;
graph.add_upload(input, rgba8_pixels)?;
let plan = graph.finish()?;
let mut executor = Executor::new(WgpuBackend::new()?);
executor.execute(&frame_descriptor, &plan)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

The levels are additive: high-level code can move down to the graph API for a specialized pass,
while the neutral `FrameProcessor` contract allows an application-owned runtime without changing
effect composition.

## License

MotionForge is available under the GNU General Public License v3.0; see [LICENSE](LICENSE).

The copyright holder also offers a separate commercial license for proprietary products and
closed-source distribution. See [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md) for the current
commercial licensing terms and contact [Levchishin Leonid](mailto:leonidwastaken@gmail.com) for a
signed agreement.
