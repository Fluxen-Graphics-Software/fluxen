# MotionForge Implementation Roadmap

## Autonomous roadmap 1–6 progress

The first production slice for EXR metadata, flat-layout policy, HDR shader output, bounded wgpu
processing sessions, and the reproducible benchmark harness is implemented and verified. Native
multipart/deep EXR transport and packet-level VFR encoding are now implemented behind the public
facade. The supported EXR matrix includes flat/deep scanline and one-level tiled parts with
half/float channels and portable metadata.

This roadmap describes the implementation path from the current GPU video library to a
reusable engine for professional ImageJ/Nuke-like applications. MotionForge remains an engine
and library, not a GUI application or a scene-based game engine.

Every phase must produce a runnable artifact, focused tests, and a measurable contract. A phase
is not complete because its types compile; GPU work requires executable validation, and a
performance claim requires a benchmark or instrumentation evidence.

## Product boundary

MotionForge owns:

- backend-neutral resources, graphs, scheduling, and effect contracts;
- 2D images, frame sequences, temporal history, masks, fields, volumes, and LUTs;
- GPU algorithms, CPU references, color management, and deterministic graph execution;
- streaming IO adapters and a headless CLI;
- extension points for Rust effects and portable shader effects.

MotionForge does not own in the initial product:

- windows, widgets, node editors, or application state management;
- cameras, meshes, materials, G-buffers, or a game-engine renderer;
- a general computer-vision framework;
- a proprietary plugin ABI before the graph and resource contracts stabilize.

The eventual professional application can be built above MotionForge:

```text
GUI / batch service / CLI
            |
document + node graph + parameters + undo/redo
            |
MotionForge execution engine
            |
RenderGraph -> RenderPlan -> Executor<Backend>
            |
wgpu / future Metal / future CPU / future WASM
```

## Working rules

1. Public application code depends only on `motionforge`.
2. Neutral crates do not depend on wgpu, FFmpeg, window systems, or platform APIs.
3. Effects declare graph work; they never submit, wait, or allocate backend resources directly.
4. Every public effect has a deterministic reference path or a reproducible fixture.
5. Every GPU feature has a headless validation test when the environment provides an adapter.
6. Every performance optimization records submissions, allocations, copies, stalls, or timings.
7. API additions are additive until a deliberate versioned cleanup; no speculative trait method is
   added only because a future backend might need it.
8. Each slice is implemented test-first: failing contract, minimal implementation, focused test,
   workspace verification, and documentation update.
9. Every visual effect has a public-facade example with owned fixtures and semantic pixel checks;
   successful process exit or output-file existence is not sufficient evidence.

## Current baseline

Already implemented:

- neutral 1D/2D/3D resource descriptors and graph-local handles;
- validated `RenderPlan`, compute passes, uploads, and shader source transport;
- static `Executor<B>` boundary and one-submit graph execution;
- wgpu pooling, pipeline caching, custom WGSL, asynchronous readback tickets;
- blur, Sobel, typed color controls, fused `ColorGradeEffect`, and custom `ShaderEffect`;
- RGBA8 3D texture upload, D3 compute execution, and layered readback;
- public facade-only examples and CLI integration tests.
- explicit color profiles and transfer functions (Linear, sRGB, PQ, HLG), deterministic profile
  conversion, and the first standalone professional tone-curve effect.

The current implementation is still a vertical-slice prototype. APIs may be reorganized while
preserving the application-facing `motionforge` facade.

## Phase 1 — Spatial dispatch contract

Goal: make portable shader effects describe 2D and 3D work without duplicating effect APIs.

Deliverables:

- `DispatchShape` or equivalent semantic dispatch descriptor;
- dimension-aware input/output validation in `EffectContext`;
- a portable unary shader path for D2 and D3 textures;
- explicit workgroup calculation from `Extent` and `[u32; 3]`;
- dimension-specific shader binding contracts documented in the facade;
- tests for D2 compatibility, D3 graph construction, invalid dimension mixing, and zero extents;
- a public `examples/volume` custom-shader example.

Exit criteria:

- existing 2D effects compile without API changes;
- one public custom effect can process a 3D texture through the facade;
- a D3 GPU test uploads, dispatches, reads back, and validates at least two layers;
- no effect or example imports an internal crate.

Status: complete. `DispatchShape`, public D3 `ShaderEffect` construction, D3 GPU validation, and
the facade-only volume example are implemented.

## Phase 2 — Professional color pipeline and 3D LUT

Goal: make the color system useful for serious grading rather than isolated RGB controls.

Deliverables:

- `.cube` parser with domain/range validation and deterministic errors;
- `Lut1d` and `Lut3d` semantic data types;
- 3D LUT texture upload and cache ownership in the backend;
- an explicit shader binding layout for sampled 3D LUTs, without breaking unary shaders;
- `ColorGrade` support for LUT placement and color-space metadata;
- linear-light conversion helpers and explicit transfer-function policy;
- tests for identity LUT, known color swatches, malformed files, and GPU sampling;
- examples for a `.cube` color grade.

Status: complete for the current RGBA8 slice. Normalized `.cube` parsing, CPU trilinear sampling, `Lut3dEffect`, optional
LUT placement inside the fused `ColorGradeEffect`, the 2D-input/3D-LUT binding layout, GPU
validation, `examples/lut`, explicit `Linear`/`Srgb` transfer-function conversion, domain
mapping, and frame/cache color metadata propagation are implemented.

Exit criteria:

- a known LUT produces numerically validated output on CPU and GPU;
- sRGB/linear behavior is explicit in the API and documented;
- LUT resources are cached and reused across frames;
- a grade can be represented as one fused pass where the binding layout permits it.

## Phase 3 — Execution performance and frame slots

Goal: process long streams without hidden synchronization or per-frame allocation churn.

Deliverables:

- non-blocking CLI readback through submission-scoped `ReadbackTicket` with slot leases;
- explicit frame-slot ownership with bounded application-level in-flight depth;
- upload/staging ring or equivalent transfer reuse;
- pipeline cache keys including shader identity, source revision, binding layout, and dimension;
- descriptor-complete transient texture pool metrics;
- counters for submissions, dispatches, copies, pool hits/misses, readback stalls, and CPU/GPU time;
- cold-start versus steady-state benchmark for 1080p and 4K frame sequences.

Status: substantially complete for the current vertical slice. The wgpu backend supports
multiple in-flight frame slots, submission-scoped readback, transient pooling, source-aware
pipeline cache keys, and the CLI drains frames asynchronously. A benchmark/counters pass remains
before calling this phase fully complete.

The current backend also validates readback extents, aligns uniform allocations to 16 bytes, and
supports format-aware RGBA8/RGBA16/RGBA16Float/RGBA32Float custom compute resources.

`TraceBackend` now provides deterministic executor contract tests. The optional macOS native Metal
backend now uses a dedicated Objective-C++ C ABI bridge rather than the Rust `metal` crate. It
supports the neutral D2/D3 and four-format resource contract, four auxiliary sampled resources,
native MSL pipeline caching, runtime WGSL-to-MSL translation through Naga, and passing bridge-level
WGSL upload/compute/readback tests. Native
shaders use the `motionforge_main` entry point.
All concrete backends now expose `BackendCapabilities`, allowing hosts and algorithms to select
formats, dimensions, auxiliary resources, and native shader paths before building a plan.

Exit criteria:

- frame N+1 can be submitted while frame N readback is pending;
- the CLI does not call blocking `map_async` in the per-frame hot path;
- repeated processing shows observable pipeline and pool reuse;
- benchmark output is checked into documentation, not only printed locally.

The next performance slice adds measured counters and a checked-in benchmark harness. Capability
queries remain separate from performance instrumentation so they stay cheap during graph
construction.

## Phase 4 — Data model for professional applications

Goal: define the resources that ImageJ/Nuke-like tools actually manipulate.

Deliverables:

- semantic types for `Image`, `FrameSequence`, `Volume`, `Mask`, `Depth`, `FlowField`, and `Lut`;
- format descriptors for normalized, integer, half-float, float, planar, and multi-channel data;
- channel roles and metadata: color, alpha, depth, mask, motion, confidence, labels;
- ROI and bounds types with coordinate-space documentation;
- tile/chunk descriptors independent of the backend allocation strategy;
- explicit conversion nodes for format, channel count, premultiplication, and color space;
- memory budget and allocation-failure errors.

Exit criteria:

- a graph can distinguish color pixels from masks, depth, and motion fields;
- conversion behavior is deterministic and tested;
- a large logical image can be represented without requiring one contiguous host allocation;
- metadata survives graph composition and serialization tests.

Current progress: the semantic image/channel model, flow-field convention, ROI clipping, tile
halo descriptor, and memory-budget error contract are implemented in the neutral core. Graph
metadata propagation and a deterministic `TileGrid` window scheduler are implemented as well.
The `blur_rgba8_tiled` CPU correctness oracle now compares partial-grid output against the full
frame reference and makes halo requirements explicit. `ColorConversion` now provides a tested
RGBA8 reference and graph conversion node for explicit sRGB/linear and alpha-mode transitions,
including semantic metadata updates. GPU tiled execution, ROI propagation, global reductions,
broader format conversion, and serialized metadata remain open.

### Near-term track — Professional EXR IO

EXR is added as a professional-IO track using the same temporal `Frame` envelope as video, with a
specialized payload rather than an EXR-specific optional field. The packed video path remains
optimized through `PackedImage`; professional still-image containers use document/plane/channel
types built on the existing `ImageDesc`, `ImageKind`, `ChannelRole`, `PixelFormat`, color metadata,
and ROI contracts.

Implementation order:

1. EXR contract spike: evaluate the Rust EXR implementation or native OpenEXR adapter, define
   supported compression/scanline/tile policies, and record the dependency and licensing decision;
2. single-part single-layer HDR EXR: read and write RGB/RGBA half-float and float channels without
   clamping, preserve alpha interpretation, dimensions, channel names, color metadata, and finite
   values, and prove a pixel-accurate round trip against an independent reference;
3. unified `FramePayload` API: keep `Frame` as the temporal envelope, add fast `PackedImage` and
   `ImageDocument` payloads, and make flattening a document into packed pixels explicit and lossy;
4. public `ImageDocument`/`ImagePlane`/`ImageChannel` API: represent named channels and planes
   without exposing decoder-native handles;
5. multi-layer and multipart EXR: map named layer prefixes and parts to independent planes, retain
   channel types and metadata, and expose deterministic layer ordering. The native OpenEXR bridge
   covers ordered scanline/tiled flat/deep parts and preserves variable deep sample counts;
6. EXR GPU integration: upload selected planes/channels to graph resources, process HDR values,
   and write them back without an implicit RGBA8 conversion;
7. advanced formats later: mipmap/ripmap tiled levels, arbitrary custom attributes, cryptomatte
   conventions, and compression/plugin-specific metadata outside the portable model.

The first flat-document EXR slice is implemented: it has a public-facade example, deterministic
input/output fixtures, half/float round-trip tests, HDR-above-one assertions, alpha and
channel-name checks, malformed-document errors, and visual-oracle review. The API can represent
and read multiple flat named layers and native ordered flat/deep scanline/tiled parts with half or
float channels. Mipmap/ripmap levels and arbitrary custom attributes remain outside the portable
model. FFmpeg fallback remains a preview/convenience path and is not the MotionForge EXR transport.

## Phase 5 — Tiled and ROI execution

Goal: support images larger than VRAM and interactive partial updates.

Deliverables:

- tile scheduler with halo/overlap requirements for spatial effects;
- ROI propagation through pointwise, neighborhood, and global effects;
- border policies: clamp, mirror, wrap, constant, and transparent;
- tile-local temporary resource reuse;
- global reduction contract for histograms, statistics, and auto-exposure;
- correctness fixtures comparing tiled output with full-frame output;
- benchmark for large still images and sparse ROI updates.

Exit criteria:

- tiled blur/sharpen output matches untiled output within documented tolerance;
- ROI processing does not recompute unrelated tiles;
- halo size is part of the effect contract, not a backend guess;
- global effects declare when they require a full-image reduction.

## Phase 6 — Graph optimization and cache

Goal: turn a user-authored effect chain into an efficient execution plan.

Deliverables:

- immutable graph nodes with stable semantic IDs;
- pass fusion for compatible pointwise color operations;
- dead-node and unused-output elimination;
- resource lifetime analysis and aliasing opportunities;
- graph cache keys based on node configuration, input descriptors, shader revision, and backend capabilities;
- explain/debug output showing why a pass was fused, retained, or recomputed;
- regression tests ensuring optimization preserves output.

Exit criteria:

- `ColorGrade` and equivalent pointwise chains produce one pass where legal;
- custom shaders with unknown side effects are never fused unsafely;
- cache invalidation reacts to parameter, shader, descriptor, and LUT changes;
- optimized and unoptimized plans are numerically equivalent.

Current progress: `RenderPlan::optimize_for` performs deterministic backward liveness analysis
and removes passes unrelated to a selected output. `RenderPlan::cache_key` includes resource
descriptors and semantic metadata, pass parameters, shader identities and sources, and backend
capabilities. The optimizer reports retained versus original passes and leaves execution order
unchanged. Fusion, alias analysis, explain output, and numerical equivalence fixtures remain
open.

## Phase 7 — Temporal foundation

Goal: make time a first-class input without baking temporal assumptions into every effect.

Deliverables:

- bounded `FrameHistory` and explicit reset semantics;
- timestamps, frame indices, discontinuities, and dropped-frame policy;
- temporal resource lifetime and GPU-resident history policy;
- motion-vector and confidence-field contracts;
- phase correlation and cross-correlation;
- image warp, deformation, and resampling primitives;
- deterministic temporal fixtures with scene cuts and repeated timestamps.

Exit criteria:

- an effect cannot accidentally read history from a previous stream;
- history memory is bounded and observable;
- motion/warp primitives have CPU references and GPU validation;
- temporal effects declare latency and lookahead requirements.

Current progress: integer translation, subpixel bilinear translation, and 2x3 affine deformation
all have CPU references, neutral graph builders, public effect nodes, WGSL implementations, and
headless wgpu validation. `ProjectiveWarp` now extends the sampling contract to a validated 3x3
homography with CPU, graph, public-effect, WGSL, and headless wgpu validation. Persistent GPU
history is now represented by a bounded wgpu-owned texture ring with explicit reset generations
and copy operations.
The public `TemporalRequirements` contract now lets effects declare bounded history, lookahead,
latency, and discontinuity policy. `EffectChain` combines these requirements with explicit
maximum-history/lookahead, additive latency, and strongest-policy semantics. `FrameTimeline` and
the public `TimelineStream` decorator now classify start, continuous, and discontinuous frames by
index and timestamp while retaining no pixel data. The wgpu backend now has a bounded persistent
`GpuHistory` ring with reset generations and explicit active-frame copy-in/copy-out operations.
`RenderGraph::import_history_texture` and
`RenderPlan::history_textures` now mark read-only history inputs, while wgpu `bind_history`
resolves the latest persistent slot during plan materialization and has an end-to-end sampled
shader fixture. `TemporalBlendEffect` is the first temporal graph node and uses
`EffectChain::build_with_history` to consume that resource without exposing backend handles.
The neutral `TemporalScheduler` maps `FrameTimeline` observations to explicit start, continue,
reset, hold, or reject actions for hosts.
`GpuTemporalSession` now bridges that policy to the wgpu-owned ring: it handles first-frame and
reset bypass, binds initialized history, and commits the completed frame for the next iteration.
Neutral `MotionFieldDesc` and `ConfidenceFieldDesc` contracts now make vector direction, units,
extent, normalized confidence, and validity semantics explicit. `TranslationEstimate` also exposes
its result as a semantic `MotionVector` plus confidence accessor without breaking the existing
integer API. `fft_2d`/`ifft_2d` provide a validated radix-2 CPU reference, and
`phase_correlate_rgba8` uses it to estimate periodic translations with the established motion
convention. The wgpu execution contract now permits representation-changing passes with
independent input/output formats, and `Fft2d` now emits a graph-native radix-2 GPU plan with
explicit bit-reversal and row/column ping-pong stages over RGBA32Float complex data.
`PhaseCorrelation` now composes RGBA8 luminance conversion, dual GPU FFTs, normalized cross-power,
and inverse FFT into one graph; strict wgpu readback finds the expected translation peak.
`translation_from_correlation_surface` provides typed peak/confidence extraction from the GPU
RGBA32Float readback. `dense_optical_flow_rgba8` now provides the deterministic Lucas–Kanade
CPU oracle with semantic subpixel vectors and confidence. `DenseOpticalFlow` now emits the
corresponding two-input RGBA8-to-RGBA32Float GPU pass with strict representative-pixel validation.
The tiled CPU dense-flow path now consumes `TileGrid`, enforces the gradient halo, writes only tile
cores, and is covered by a partial-grid equivalence test. Backend tile dispatch, ROI propagation,
automatic host orchestration, and scene-cut-aware effects remain open.

## Phase 8 — First professional effects

Goal: ship effects that demonstrate MotionForge's temporal advantage.

Implementation order:

1. stabilization: motion estimation, trajectory smoothing, crop/scale policy, warp;
2. layer compositing: two-input blend modes, opacity, masks, and alpha-safe composition;
3. deflicker: luminance statistics, temporal smoothing, scene-cut reset;
4. temporal denoise: motion-compensated accumulation and confidence weighting;
5. rolling-shutter correction: row-time model and per-row warp;
6. frame interpolation: optical flow, occlusion handling, and fallback policy;
7. video-aware color grading: temporal consistency and shot-level adaptation.

### Layer compositing contract

Layer composition is a first-class two-input operation because it is required by both Photoshop-
style image workflows and Nuke-like node graphs. The planned public API is intentionally compact:

```rust
let blend = BlendEffect::new(Blend::new(BlendMode::Screen, 0.75)?);
let output = blend.build_layers(&mut context, background, foreground)?;
```

The `BlendMode` enum covers the complete Photoshop mode family without exposing backend bindings.
The current implementation provides all modes listed below, including host-only modes such as
`PassThrough`.

The implementation defines these invariants:

- RGB math is performed on the channel representation supplied to the blend node; callers that
  require linear-light equations place the existing color-conversion node before compositing;
  a future metadata-aware overload can enforce this policy at graph construction time;
- opacity is validated in `[0, 1]` and applied to the foreground contribution;
- straight and premultiplied alpha are handled explicitly, never inferred from raw channels;
- optional masks are sampled as a declared auxiliary resource, not smuggled through uniforms;
- CPU reference output and WGSL output use the same numerical formulas and edge-case policy;
- the graph node reads background and foreground and writes exactly one output, allowing a host
  to represent a layer stack without creating one bespoke effect type per blend mode.

The complete Photoshop-compatible enum is implemented rather than exposed as a partial mode subset:
`Normal`, `Dissolve`, `Behind`, `Clear`, `Add`, `Multiply`, `Screen`, `Darken`, `Lighten`,
`ColorBurn`, `LinearBurn`, `DarkerColor`, `ColorDodge`, `LinearDodge`, `LighterColor`,
`Overlay`, `SoftLight`, `HardLight`, `VividLight`, `LinearLight`, `PinLight`, `HardMix`,
`Difference`, `Exclusion`, `Subtract`, `Divide`, `Hue`, `Saturation`, `Color`, `Luminosity`,
and `PassThrough`. `Add` is retained as a convenient library alias for additive compositing;
Photoshop exposes the equivalent lightening operation as `Linear Dodge (Add)`. `Behind`, `Clear`,
and `PassThrough` are retained with explicit host semantics because Photoshop restricts them to
specific tools or layer groups. Blend modes belong in `imaging-algorithms` plus
`motionforge-effects`/the public facade, while layer ordering, masks, visibility, and
serialization belong to the later document/node-host phases.

Every effect must define:

- parameter model and valid ranges;
- history and latency requirements;
- CPU/reference behavior;
- quality limitations and failure cases;
- GPU/CPU metrics and a visual fixture;
- CLI and library examples only after the contract is stable.

Current progress: `TrajectoryPoint`, `smooth_trajectory`, and `stabilization_corrections` provide
the first deterministic stabilization building block. A complete stabilizer still needs
cumulative motion estimation, crop/scale policy, temporal confidence, and a host runner that
applies the scheduler action to GPU history.

## Phase 9 — Node graph and document model

Goal: provide the engine contracts needed by a future Nuke-like application without building its UI.

Deliverables:

- stable node identity and typed input/output ports;
- node schemas with parameter metadata, defaults, ranges, units, and animation flags;
- graph serialization format with schema versioning and migration policy;
- parameter keyframes, interpolation, expressions, and deterministic evaluation;
- dependency tracking and dirty-region invalidation;
- preview quality versus final quality policy;
- undo/redo-friendly immutable document operations;
- graph inspection and explain APIs for UI clients.

Exit criteria:

- a document can be saved, loaded, migrated, and reproduced;
- changing one parameter invalidates only dependent nodes/tiles;
- UI code can inspect ports and parameters without depending on internal crates;
- the same document can run through CLI and a future GUI host.

## Phase 10 — Plugin and extension ecosystem

Goal: let users add serious custom functionality without exposing backend internals by default.

Deliverables:

- stable portable Rust effect trait and versioned extension prelude;
- custom WGSL effect schema with declared resources and binding layouts;
- capability negotiation for dimensions, formats, subgroup features, and storage textures;
- safe native backend escape hatch behind an explicit advanced module;
- plugin packaging and manifest format;
- sandbox/WASM option only after the portable contract is stable;
- compatibility tests for plugin manifests and serialized node schemas.

Exit criteria:

- a plugin can provide a node, parameters, shaders, references, and documentation;
- unsupported backend capabilities fail during graph validation with useful diagnostics;
- application code does not need to know the physical crate that implements a node;
- plugin ABI/version policy is documented before external publication.

## Phase 11 — Product hosts

Goal: build applications on the engine without contaminating the engine API.

Possible hosts:

- `motionforge-cli`: batch video/image/volume processing;
- a headless render service for pipelines and automation;
- a Nuke-like compositor with node graph, viewer, timeline, and caching;
- an ImageJ-like analysis host with measurements, masks, ROIs, labels, and plugins.

The GUI host should consume the public facade and document APIs. It should not require
`motionforge-wgpu` types, direct wgpu handles, or internal graph structures except through an
explicit advanced integration layer.

## Deferred backend tracks

These should begin only after the graph, resource, and scheduling contracts are exercised:

- CPU reference/production backend;
- native Metal backend where wgpu is insufficient;
- WASM/WebGPU packaging;
- multi-GPU scheduling;
- remote execution and distributed tile rendering.

They remain feasible because backend selection is static at the executor boundary and neutral
resource contracts do not expose wgpu types.

## Milestone gates

### Engine alpha

- D2/D3 graph execution;
- custom shader extension;
- fused color grade;
- LUT support;
- async frame slots;
- examples and public facade tests.

### Processing beta

- tiled ROI execution;
- temporal history and stabilization;
- denoise/deflicker primitives;
- graph optimization and cache metrics;
- reproducible CLI pipelines.

### Platform beta

- serialized node documents;
- parameter animation and invalidation;
- plugin manifest and capability negotiation;
- one headless host and one experimental GUI host.

### Professional foundation

- stable document/schema policy;
- benchmarked large-image and long-video processing;
- robust color management and LUT workflow;
- failure diagnostics, cancellation, progress, and recovery;
- compatibility and licensing policy for external plugins.
