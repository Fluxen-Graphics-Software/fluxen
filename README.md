<div align="center">

<img src="assets/logo.jpg" alt="Fluxen logo" width="220">

# Fluxen

### GPU-powered temporal image and video processing in Rust

<p>
  <a href="https://codeberg.org/sacrilegewastaken/fluxen"><img src="https://img.shields.io/badge/source-Codeberg-2185d0?style=for-the-badge&logo=codeberg&logoColor=white" alt="Source on Codeberg"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-2f80ed?style=for-the-badge" alt="GPL-3.0-or-later license"></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-2024-ed5a29?style=for-the-badge&logo=rust&logoColor=white" alt="Rust 2024"></a>
  <a href="https://wgpu.rs"><img src="https://img.shields.io/badge/GPU-wgpu-40b4c4?style=for-the-badge" alt="wgpu backend"></a>
</p>

<p><strong>Temporal effects.</strong> <strong>Backend-neutral graphs.</strong> <strong>Static dispatch.</strong></p>

[Overview](#overview) · [Quick start](#quick-start) · [Application API](#application-api) · [Effects](#built-in-capabilities) · [Benchmarks](#benchmarks) · [Examples](#examples) · [Quality Gates](#quality-gates) · [Architecture](#architecture)

</div>

> **Status: experimental 0.1.0 development; no release has been published.** Fluxen is
> usable for experiments, demos, research and early integrations. The public API may change before
> the first stable release.

## Overview

Fluxen is a Rust library for processing **sequences of frames** on the GPU. It sits between
general-purpose computer-vision frameworks and 3D post-processing stacks: the input is a video or
camera timeline, not a game-engine G-buffer, and temporal behavior is a first-class concern.

Applications build one `RenderGraph`, compile it into an immutable `RenderPlan`, and run it
through `GraphSession`. The graph is the composition API for linear effects, branching,
compositing, temporal operations, and multi-input processing. The session owns execution state,
uploads, bounded in-flight work, and readback.

The library combines:

- a backend-neutral render graph for application pipelines and custom effects;
- a bounded `GraphSession` that can overlap several GPU frames;
- explicit executor contracts for advanced hosts that need custom scheduling;
- wgpu and native Metal execution paths;
- professional color, compositing, EXR, VFR and temporal-processing primitives.

Pixel-heavy work runs through compute shaders. Sparse and sequential work, such as RANSAC over
feature matches, remains on the CPU where it is more appropriate.

## Quick start

Fluxen 0.1.0 is under experimental development and has not been published to crates.io. Use
the repository dependency until a release is available:

```sh
cargo add fluxen --git https://codeberg.org/sacrilegewastaken/fluxen
```

The default features enable the wgpu backend and FFmpeg transport. To keep the dependency surface
minimal, disable defaults and opt into only what the application needs:

```toml
[dependencies]
fluxen = { git = "https://codeberg.org/sacrilegewastaken/fluxen", default-features = false, features = ["wgpu"] }
```

FFmpeg/OpenEXR support requires native development libraries. The repository provides a
reproducible environment through Nix:

```sh
nix develop
```

## Migrating from MotionForge

The public package and Rust crate have been renamed from `motionforge` to `fluxen`.
Change the dependency key in `Cargo.toml` and replace imports such as
`motionforge::graph::RenderGraph` with `fluxen::graph::RenderGraph`. Internal
workspace packages use the `fluxen-` prefix. The repository is now named `fluxen`, and the facade source is in `crates/fluxen`. Existing `mforge` CLI commands,
`MOTIONFORGE_*` environment variables, and serialized `motionforge.*` identifiers
remain unchanged.

## Application API

All examples and application code depend only on the `fluxen` facade. Internal workspace
crates are implementation details.

Build a `RenderGraph`, attach the effects and compositing nodes you need, then execute it through
`GraphSession`. Use the same graph for a single frame, a sequence, or a temporal pipeline.

```rust,no_run
use fluxen::algorithms::GaussianBlur;
use fluxen::graph::{BlurNode, RenderGraph};
use fluxen::GraphSession;

let mut graph = RenderGraph::new();
let input = graph.import_texture(frame.descriptor().image)?;
graph.add_upload(input, frame.image.pixels.clone())?;
let output = graph.attach(BlurNode::new(
    input,
    GaussianBlur::new(3, 1.2)?,
))?;
let mut session = GraphSession::new(graph, input, output, 3)?;

let output = session.process_frame(frame)?;
# Ok::<(), fluxen::GraphError>(())
```

For a sequence, reuse the same session and call `process_frames`:

```rust,no_run
let outputs = session.process_frames(input_frames)?;
# Ok::<(), fluxen::ProcessingSessionError>(())
```

`process_frame` is the latency-oriented convenience operation. `process_frames` and
`process_stream` retain input order while using bounded GPU overlap. Temporal graphs use the same
session and keep history state at the session boundary.

The session caches compiled graph plans, applies supported pointwise fusion, reuses backend
allocations, and updates cached state when the graph changes. Applications do not need to choose
these optimizations manually.

### Advanced backend integration

Most applications should use `GraphSession`. Use the lower-level executor surface only when
integrating an application-owned backend or when direct control of plan execution is required.
Graph construction, custom multi-pass effects, external resources, and plan inspection remain
available through `fluxen::graph`.

```rust,no_run
use fluxen::graph::RenderGraph;
use fluxen::{Executor, WgpuBackend};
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
# Ok::<(), fluxen::WgpuBackendError>(())
```

`RenderGraph` is the single composition API and `GraphSession` is the standard execution/session
API. Advanced integrations can execute the immutable `RenderPlan` directly through `Executor<B>`.
`EffectChain` is only a reusable unary-effect adapter; it is not a separate pipeline or execution
API.

## Built-in capabilities

| Area | Current support |
| --- | --- |
| Color | Levels, exposure, gamma, curves, lift/gamma/gain, white balance, saturation, vibrance, hue rotation, LUT3D, HDR transfer functions and profiles |
| Image effects | Gaussian blur, Sobel, sharpen, affine/bilinear/projective warp, rolling-shutter correction |
| Multi-image graph nodes | `ShuffleNode` for RGBA channel routing, `MultifocusNode` for focus stacks, `PanoramaNode` for unordered translation-only captures, and `BlendNode` for independent image layers |
| Object markers | GPU object selection, mask cleanup, distance fields, marker generation, watershed labels and contour output |
| Temporal processing | Temporal blend, denoise, deflicker, interpolation contracts, stabilization, motion estimation, frame history and scheduling |
| Compositing | Photoshop-style blend modes, opacity, alpha modes, masks and layer-oriented graph operations |
| Optical effects | Procedural multi-source optical flares, occlusion, confidence maps and animation |
| Inference | Optional ONNX Runtime graph operations with named tensors and explicit host-staged provider boundaries |
| Scientific processing | CPU Euclidean distance transforms, calibrated metrics, registration, tracking and volumes; local uncompressed U16 grayscale OME-TIFF and one-scale OME-Zarr adapters |
| Formats | RGBA8, RGBA16, RGBA16Float, RGBA32Float, 3D textures and custom WGSL resources |
| Professional IO | Flat/tiled/multipart/deep EXR, named channels, metadata, packet-level VFR writing and FFmpeg transport |
| Backends | wgpu by default, native Metal on macOS, backend-neutral graph contracts for future runtimes |

Multi-image nodes are attached to the same `RenderGraph` as other operations. `PanoramaNode::new`
accepts captures in arbitrary order and performs pair matching, pose solving, validation, and
weighted stitching on the GPU. Its current contract is translation-only with same-size power-of-two
inputs, a connected overlap graph, and a caller-selected output canvas. `MultifocusNode` accepts
owned RGBA8 frames; registration and crop preparation run synchronously on the CPU before GPU
warping and fusion. See the [panorama example](examples/panorama/README.md) and
[public API guide](docs/public-api.md#gpu-translation-panorama) for details and limits.

Custom effects can be declared through the public `ShaderEffect` API:

```rust,no_run
use fluxen::effects::ShaderEffect;
use fluxen::graph::{GraphNode, RenderGraph, ShaderNode};

let mut graph = RenderGraph::new();
let input_texture = graph.import_texture(frame.descriptor().image)?;
graph.add_upload(input_texture, frame.image.pixels.clone())?;
let output = graph.attach(ShaderNode::new(
    input_texture,
    ShaderEffect::new("my.invert", MY_WGSL)
        .with_parameters(vec![0; 16])
        .with_workgroup_size([16, 16, 1]),
))?;
let mut session = fluxen::GraphSession::new(graph, input_texture, output, 2)?;
let output_frame = session.process_frame(frame)?;
# Ok::<(), fluxen::GraphError>(())
```

Custom nodes may also implement the public `EffectNode` trait when they need more control over
resources, output formats, graph metadata or temporal requirements.

## Benchmarks

The repository contains reproducible benchmarks for the nine-effect frame pipeline, Object Marker
contours and full segmentation, unordered Panorama source-count scaling, CPU Multifocus registration,
scientific distance transforms, and ONNX host-staged inference. Run the frame-pipeline benchmark in
the Nix development shell:

```sh
MOTIONFORGE_BENCH_ITERATIONS=128 \
  nix develop --command cargo run -p fluxen-benchmarks --release
```

Observed range across repeated `1920x1080` RGBA8 runs, with 128 measured iterations and 64
batched-frame iterations:

| Measured stage | Throughput | Time per frame |
| --- | ---: | ---: |
| Graph build and validation | ≈2,750–2,925 FPS | ≈0.34–0.36 ms |
| GPU execution without readback | ≈350–457 FPS | ≈2.19–2.83 ms |
| Bounded session with readback | ≈299–347 FPS | ≈2.88–3.35 ms |
| One frame, synchronous readback | ≈157–190 FPS | ≈5.28–6.35 ms |
| Batched frames with GPU overlap | ≈285–309 FPS | ≈3.24–3.51 ms |

These are regression measurements from one machine, not universal hardware claims; repeat the
benchmark several times when comparing changes.

### Object Marker contour pipeline

The contour benchmark exercises rectangle, hole, checkerboard, island, thin-snake, and disk masks
at `640x360`:

```sh
MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo run -p fluxen-benchmarks --release --bin object_contours
```

Warm GPU processing plus readback measured **13.1–17.2 ms** across the six cases on the current
development GPU. The packed output transfers 11.06 MB per mask, 25% less than the prior format;
the benchmark has not shown a consistent overall time reduction. Set
`MOTIONFORGE_CONTOUR_BENCH_FULL_HD=1` for a `1920x1080` stress run. Current full-HD rectangle
timing is about 502 ms, so this path is not presented as real-time processing.

### Object Marker complete segmentation

The graph-native Object Marker benchmark includes thresholding, distance/marker generation,
connected components, watershed, contour generation, readback, and ring decoding:

```sh
make bench-object-marker
```

At the default 256-round budget on an Apple M1 Pro, release medians were 62/86 ms for sparse/grid
masks at 640x360 and 377/570 ms at 1920x1080. All cases converged with the same label/ring counts;
Full HD uses 107.8 MB readback. The Full HD timings are about 6x below the earlier 512-round
baseline; see [benchmark methodology and limitations](benchmarks/README.md).

### Panorama source-count scaling

The shuffled unordered panorama benchmark covers 2–9 same-size 512x512 inputs:

```sh
make bench-panorama-scaling
```

The nine-source Apple M1 Pro release median is 0.800 s for registration, pose solving, blending
dispatches, and layout readback, down from 12.616 s after source feature reuse. The graph remains
one submission; it uses 18 MiB of transient per-source feature buffers. Final stitched pixels are
checked separately by `make examples-quality`.

### ONNX host-staged inference

The ONNX benchmark separates CPU provider inference from the complete GPU-prefix, host readback,
CPU provider, upload, and GPU-suffix path. It uses a deterministic Add-plus-ReLU model at `640x360`:

```sh
MOTIONFORGE_REQUIRE_ONNX=1 MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo run -p fluxen-benchmarks --release --bin onnx_host_staged
```

Across three release runs, provider-only warm latency was **0.85–0.87 ms**. The full host-staged
path measured **7.4–10.4 ms** warm median, with two GPU submissions, one CPU provider invocation,
7.37 MB readback, 3.69 MB upload, and three host copies. These device-specific measurements do
not claim zero-copy or general ONNX model performance. See [benchmarks/README.md](benchmarks/README.md)
for methodology and additional measurements.

## Examples

Every example depends only on `fluxen` and contains its source plus input/output fixtures.
The suite covers:

- blur, Sobel, custom WGSL, warping and 3D volume processing;
- 15-image multifocus, shuffled nine-image panorama, and GPU Object Marker segmentation;
- GPU channel Shuffle with two named synchronized image inputs;
- professional color management, curves, LUTs and post-correction;
- temporal blend, denoise, interpolation and rolling-shutter references;
- Photoshop-style compositing and optical flares;
- scientific segmentation and optional ONNX host-staged inference;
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

## Command-line tool

The workspace CLI executable is `mforge` (package: `fluxen-cli`). Build it and inspect the
commands and currently available filters without starting a GPU backend:

```sh
nix develop --command cargo build -p fluxen-cli --bin mforge
nix develop --command cargo run -p fluxen-cli -- filters
```

The legacy video and image-sequence commands support Gaussian Blur and Sobel:

```sh
nix develop --command cargo run -p fluxen-cli -- video input.mp4 cache/stem \
  --output output.mp4 --blur 2,1.2 --sobel
```

`mforge --help` lists the available commands. The filter catalogue lists only operations that this
CLI build can currently execute.

### Interactive node editor

Run `mforge` in an interactive terminal to open the node editor. Non-interactive invocations keep
printing help. Open a saved graph and bind its invocation-local media paths like this:

```sh
mforge tui graph.mfg -i base='frames/frame-%03d.png'
```

The editor can also start with a blank graph. Press `i` and enter `LABEL=PATH` to add a source.
Use `n`, `e`, `h`, or `b` to add Gaussian Blur, Sobel, Shuffle, or Blend. New nodes connect to the selected
node output or selected source. The canvas can edit Blur radius, sigma, Blend mode/opacity, and matte fit/offset, rename output
labels, select mapped outputs, arrange nodes, and save the graph. Only operations listed by
`mforge filters` are available as executable nodes.

Mouse controls drag nodes and connect an output socket to an input socket. Keyboard controls are
shown in the footer: Tab selects nodes, arrow keys move the selection, `o` selects an output,
`1`/`2`/`3` select an input, `B` cycles Blend mode, `F` cycles matte fit, uppercase `I/J/K/L` move the matte one output pixel, `[`/`]` adjust Blur radius or Blend opacity, `c` connects, `r` reconnects, `x` disconnects, `d` deletes a removable
node, `m` toggles its output map, `l` renames its output, `z`/`y` undo and redo, and `v` validates
the graph. `p` previews the selected node output; the viewer shows a full-frame half-block image
from the first input frame, and `Esc` returns to the canvas. Preview execution uses the production
`RenderGraph`/`GraphSession` path and includes unsaved edits. Multi-input video preview uses the
same primary-PTS sampler and default-clear policy as headless rendering; numbered sequences retain
their lockstep rules. `w` saves; `S` saves to a path; `F5` runs the
current graph without saving; `F6` requests cooperative cancellation; `q` exits. On Blend nodes, `B`
cycles the supported standalone blend modes, `F` cycles matte fit, uppercase `I/J/K/L` move the matte,
and `[`/`]` adjust opacity in 0.05 steps. An optional third input supplies the matte. The editor
supports image alpha and grayscale coverage, and the CLI also accepts categorical label mattes.
The mouse wheel pans and `+`/`-` changes zoom.

Graph semantics and stable node IDs are saved in `.mfg`; node positions and viewport are saved
beside it in `.mfg.ui.json`. Input file paths remain invocation-local and are not stored. Editing,
layout, and validation do not initialize a GPU. For an interactive render, press `F5` and enter a
video path such as `output.mp4` or a new directory for a numbered PNG sequence. Sequence output is
published as a whole directory and an existing target directory is rejected without modification.
Video output is staged beside its destination and published after successful encoding. `F6` stops
new frame submissions, drains GPU work already in flight, and removes staged output; it cannot
interrupt an active GPU dispatch. The status header shows processed frame count and elapsed wall
time, not per-node GPU timing. After a run, the TUI keeps a one-shot result summary with outcome,
completed/known-total frames, and end-to-end host elapsed time. Press `R` to explicitly save a
versioned JSON report. It contains those run facts and a structural graph summary (source count,
node count, built-in operation names); paths, labels, parameters, media metadata, and raw error text
are omitted. The report includes measured stages, adapter identity, and resource counters
when available. Unavailable measurements are `null`. Saving requires a new destination.

The equivalent headless filtergraph command remains available:

```sh
mforge --filter-complex-file graph.mfg -i base='frames/frame-%03d.png' \
  --fps 25/1 -o 'output/frame-%03d.png'
```

The TUI can execute its current unsaved graph through the same production graph runner as the
headless command and preview the selected intermediate output. The viewer supports Unicode half
blocks and optional terminal graphics protocols. The [CLI guide](docs/cli.md) documents Viewer
controls, run reports, and repeatable benchmark history.

The root filtergraph options parse and validate a graph without opening its inputs or starting a
backend when `--print-graph` is selected. The graph form accepts named inputs, FFmpeg-style chains,
and explicit output maps:

```sh
nix develop --command cargo run -p fluxen-cli -- \
  -i base=input.png \
  -filter-complex '[base]blur=radius=3:sigma=1.25,sobel[edges]' \
  -map '[edges]' --print-graph
```

The filtergraph supports GPU layer blending with `[background][foreground]blend=mode=screen:opacity=0.8[out]`.
Add an optional RGBA8 alpha matte as the third input. Its extent may differ from the layers:

```sh
mforge -i base='base-%03d.png' -i foreground='foreground-%03d.png' \
  -i matte='matte-%03d.png' --fps 25/1 \
  -filter-complex '[base][foreground][matte]blend=mode=screen:opacity=0.8[out]' \
  -map '[out]' -o 'composite-%03d.png'
```

The matte's alpha channel multiplies foreground alpha; its RGB channels are ignored. Blend accepts
synchronized RGBA8 numbered sequences and explicitly marked still images, and composes with other
graph operations. Base and foreground must match in size, while each input keeps a stable size across
frames. `mask-fit` supports `native`
(1:1, centered), `contain` (preserve the full matte), `cover` (preserve aspect ratio and crop), and
`stretch`; all are centered before signed integer `mask-x`/`mask-y` offsets are applied in output
pixels. Sampling is bilinear at pixel centers and contributes zero alpha outside the matte. `native`
with zero offset is the default and preserves same-size behavior. For example:

```sh
mforge -i base='base-%03d.png' -i foreground='foreground-%03d.png' \
  -i matte='matte-%03d.png' --fps 25/1 \
  -filter-complex '[base][foreground][matte]blend=mode=screen:mask-fit=contain:mask-x=40:mask-y=-12[out]' \
  -map '[out]' -o 'composite-%03d.png'
```

Mark a single-image secondary input with `still:` to broadcast it over a moving primary source. The
primary video or numbered sequence determines output timing and length; stillness is never inferred
from a one-frame video. The prefix currently accepts PNG, JPEG, TIFF, BMP, and WebP stills that decode
to exactly one RGBA8 frame. For example, use a still overlay or a still matte:

```sh
mforge -i base='shot.mp4' -i foreground=still:overlay.png \
  -filter-complex '[base][foreground]blend=mode=screen:opacity=0.8[out]' \
  -map '[out]' -o 'composite-%03d.png'

mforge -i base='shot.mp4' -i foreground='foreground-%03d.png' \
  -i matte=still:matte.png \
  -filter-complex '[base][foreground][matte]blend=mode=screen:mask-fit=contain[out]' \
  -map '[out]' -o 'masked-%03d.png'
```

Multiple moving video inputs are aligned by absolute presentation timestamps (PTS). The primary
input sets output timing; each secondary selects its latest frame at or before the primary PTS.
Before the secondary's first frame and at or after its declared end, the default `clear` policy
supplies transparent RGBA pixels (so a matte contributes zero). Numbered sequences retain their
existing lockstep frame-count/index/PTS contract, and video cannot be mixed with a moving sequence
in one synchronized graph. The standalone CLI does not expose the library's group-only
`PassThrough` mode.

Choose a secondary video's out-of-range behavior with a repeatable `--input-policy label=policy`:

```sh
mforge -i base='shot.mp4' -i foreground='foreground.mp4' --input-policy foreground=hold -filter-complex '[base][foreground]blend=mode=screen[out]' -map '[out]' -o 'composite-%03d.png'
```

Policies are `clear` (default), `hold` (extend the first/last decoded frame), `loop` (repeat the
secondary interval `[first PTS, end PTS)`; before its first PTS, it clears), and `trim` (stop primary
rendering at the earliest trimmed secondary end). `hold` can operate without reliable end metadata;
`clear`, `loop`, and `trim` require the decoder to report an exact source end PTS. This metadata may
be unavailable for cached inputs and multi-stream files whose audio duration exceeds the video duration; those policies
fail before creating output rather than guessing from EOF or frame rate. Decoded video frames must
have finite, strictly increasing PTS. Multiple moving video inputs share the primary's absolute PTS
timeline; there is no implicit start-time normalization. The primary must be CFR at its resolved
output rate because this CLI path writes CFR video/sequence outputs; irregular primary PTS are
rejected and VFR primary output is not supported yet. VFR secondary inputs are supported.
Compact syntax is also accepted as `blend=mode:screen,opacity:0.8`; printed and saved graph bodies
use the canonical FFmpeg-style `key=value` form. Opacity defaults to `1` when omitted.

The filtergraph also supports Nuke-style RGBA Shuffle routing from one or two ordered image inputs,
including black and white constants. One-input Shuffle and multi-input Shuffle over synchronized,
same-rate numbered PNG sequences execute on the GPU through `RenderGraph` and `GraphSession`:

```sh
mforge -i base='base-%03d.png' -i detail='detail-%03d.png' \
  --fps 25/1 \
  -filter-complex '[base][detail]shuffle=red=secondary.blue:green=primary.alpha:blue=black:alpha=white[out]' \
  -map '[out]' -o shuffled-%03d.png
```

For multi-input sequence execution, bind both inputs to numbered PNG patterns with the same frame
count. Moving videos use the PTS synchronization and `--input-policy` rules above.

Single-input Gaussian Blur and Sobel filtergraphs also execute through `RenderGraph` and a reusable
`GraphSession`. For example, process a numbered PNG sequence and write another sequence:

```sh
nix develop --command cargo run -p fluxen-cli -- \
  -i base='examples/blur/input/frame-%03d.png' --fps 25/1 \
  -vf 'blur=radius=3:sigma=1.2,sobel' -map '[out]' \
  -o '/tmp/mforge-%03d.png'
```

The CLI also exposes composable `exposure=stops=…` and deterministic Exposure keyframes through
`--animation` sidecars or repeatable `--keyframe` options. See the [CLI guide](docs/cli.md) for the
schema, interpolation, time domains, and runnable example.

Long graphs can be stored in a `.mfg` file and run with fresh per-invocation source paths. Versioned
documents keep stable node IDs and default output maps in a metadata comment while leaving the
FFmpeg-style body readable. Input paths are never saved. Legacy graph text without a metadata
header is accepted; if it has no `-map`, terminal graph outputs are inferred in body order.

```text
# mforge-document: {"schema_version":1,"inputs":["base"],"nodes":[{"id":"blur-node","output":"soft"}],"outputs":["soft"]}
[base]blur=radius=3:sigma=1.2[soft]
```

```sh
mforge --filter-complex-file graph.mfg -i base='frames-%03d.png' \
  --fps 25/1 -o '/tmp/soft-%03d.png'
```

The saved `outputs` are used by default; repeat `-map '[label]'` to override them for one run.
`--filter-complex-file -` reads the graph document from standard input. Loading requires one `-i`
binding for each declared input label, in the same order.

Pair each `-map` with an `-o` path in declaration order. Inputs containing an FFmpeg
`%` sequence pattern are read as numbered image sequences; other unprefixed inputs are treated as
video. Prefix a secondary still path with `still:` to broadcast it across the primary moving source.
Use `--fps`/`-r` to declare the rate of numbered sequence inputs (default `25/1`; video inputs ignore
this option). Multiple moving sequence inputs require matching frame counts and synchronized indices/PTS;
multiple moving video inputs synchronize by absolute PTS using the primary clock. The existing Blend
matte-only extent exception still applies. Timestamp-synchronized graph output is staged, so a PTS,
decode, or cancellation failure does not publish a partial result. Sequence frame counts are checked
before rendering. Outputs containing a `%` pattern are numbered PNG sequences. A bare `.png`
path accepts exactly one frame. Video paths select the corresponding video container.
Use `--dry-run` to inspect resolved destinations and the logical plan without writing artifacts.

An omitted intermediate link label in an FFmpeg comma chain is generated in source order using the
`node-NNNN.image` form. Generation skips bracketed labels already present in the expression, input
labels, and maps. Link labels describe connections in the readable graph body; versioned `.mfg`
documents store separate stable node IDs in the metadata header.
The `Mapped outputs` summary follows the graph text and lists outputs in `-map` order. The summary
is CLI output metadata, not part of the graph syntax. `--print-graph` parses and validates without
opening inputs or starting a GPU backend; it does not render the graph.

## Architecture

```text
application / CLI
        │
        ▼
fluxen facade
  ├── GraphSession / process_frames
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

## Quality Gates

Fluxen checks changes at several levels: behavior and API contracts, Rust quality, GPU and
media execution, example output, visual inspection, and performance. Gates apply when relevant to
the change; a hardware or provider skip must be reported as a skip, never as a pass.

### Standard automated checks

Run the repository's standard local CI set inside the Nix development environment:

```sh
nix develop --command make ci
```

`make ci` runs:

- `cargo fmt --all -- --check` to enforce formatting;
- workspace Clippy with warnings denied;
- unit and integration tests for all non-example workspace crates and targets; example binaries are
  validated by the separate example-quality gate because their Cargo test harnesses contain no
  tests;
- `make examples-quality` for runnable examples and decoded-pixel assertions;
- `make check-external-consumer` to verify that a fresh downstream crate can use the public
  `fluxen` facade.

Behavior changes follow test-first development: add a focused failing contract test or reproducible
fixture, observe the failure when the environment permits, implement the change, then rerun focused
and workspace checks. Facade tests import Fluxen APIs only from `fluxen`. Graph tests
check declared resources, dependencies, shader identity, parameters, workgroups, and metadata;
backend tests compare execution with an independent CPU reference. IO round trips check decoded
pixels, frame order, timestamps/rate, and produced artifacts. Temporal and streaming changes also
check ordering, history, and reset behavior.

### GPU and optional-provider checks

GPU tests may skip when no compatible adapter is available in a normal developer run. Require GPU
execution explicitly with:

```sh
nix develop --command make test-gpu-required
```

This target sets `MOTIONFORGE_REQUIRE_GPU=1` for the wgpu crate tests. The variable makes GPU
availability mandatory: a missing adapter or skipped required execution fails the gate. Set the
target backend when the test needs a specific adapter, for example `WGPU_BACKEND=metal` on macOS.
For required GPU coverage across workspace tests, run:

```sh
nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 make test
```

Run `make examples-quality` as well to execute all example binaries and verify their decoded-pixel
behavior; `make ci` runs both gates.

FFmpeg, codec, platform, and ONNX Runtime prerequisites apply to their respective tests. Set
`MOTIONFORGE_REQUIRE_ONNX=1` when ONNX Runtime execution is mandatory; otherwise report unavailable
prerequisites as skips.

### Example and visual checks

Every public visual effect needs a runnable example with an effect-specific fixture and a semantic
pixel check. Run the suite with:

```sh
nix develop --command make examples-quality
```

The verifier checks decoded input/output pixels and observable behavior, not merely process exit or
file creation. For image, video, and temporal changes, automated pixel checks are followed by a
visual-oracle review of representative input/output frames. Inspect edges, color and alpha,
contrast, artifacts, and temporal consistency as applicable, and record the observed result in the
handoff or audit. Visual review complements the automated tests; it does not replace them.

### Performance and allocation checks

Performance claims require reproducible release benchmarks on a named workload and machine, exact
output/quality parity, and end-to-end timing. Report warmups, samples, latency distribution,
backend, transfers, and relevant allocation/resource counters. A short counterbalanced pilot can
reject a candidate but does not establish a production win; use the balanced release comparison for
promotion. The benchmark harness and workload-specific commands are documented in
[benchmarks/README.md](benchmarks/README.md).

For each public effect or processing capability, the external comparison gate selects exactly one
direct implementation from OpenCV or Halide, based on semantic and workload fit. Both sides must
use speed-oriented release configurations on matched hardware. First require output/quality parity
and no material Fluxen slowdown; then investigate credible opportunities for significant
speedups. A new or materially changed public capability cannot close this gate without its direct
benchmark. Do not benchmark both libraries for the same capability. Comparator coverage for
existing capabilities is being added incrementally; there is not yet one command that runs a
complete OpenCV/Halide comparison suite for every public capability, so current benchmark results
must not be read as a library-wide performance-parity claim.

### Documentation checks

Public API changes update the facade guide and affected examples; behavior or architecture changes
update the relevant stable documentation. Build API docs with
`nix develop --command cargo doc --workspace --no-deps` when documentation or public signatures
change. This documentation build is not part of `make ci`.

## Project status and roadmap

The project is in experimental 0.1.0 development. The initial scope is a composable 2D video/image
library with a graph-first facade; the public API can evolve before the first stable release.

Planned follow-up work includes broader kernel specialization, more automatic graph scheduling,
decoder-to-GPU transport improvements, expanded backend coverage, and a future WASM target. The
existing API is intentionally allowed to evolve before 1.0.

## License

Fluxen is available worldwide under the [GNU General Public License version 3 or any later version](LICENSE).
The English text in `LICENSE` is the controlling license text; translations and summaries are
informational only.

The copyright holder also offers a separate commercial license for proprietary products and
closed-source distribution. See [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md) for the terms and
contact [Levchishin Leonid](mailto:leonidwastaken@gmail.com) for a signed agreement.
