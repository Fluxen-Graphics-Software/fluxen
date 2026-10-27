# MotionForge Status

## 2026-10-26 temporal pipeline and graph adapter slice

The core facade now has a media-independent `Frame` containing an `ImageBuffer`, decode index,
and presentation timestamp. `Pipeline::process_frame` preserves that metadata, while
`Pipeline::process_stream` forwards completed frames incrementally to a caller-owned sink.
`ImageBuffer::from_raw` accepts every declared packed pixel format for transport and descriptor
construction; the stock wgpu processor still reports unsupported formats instead of silently
converting them.

`motionforge::graph::UnaryNode` adapts standard unary effects to the shared `GraphNode` protocol.
Graph hosts can now compose a normal effect without calling `EffectChain::build` directly, while
ordinary sequential applications continue to use `Pipeline`.

## 2026-10-26 second API consolidation audit

The high-level pipeline now uses the canonical `motionforge::effects` namespace in its public
generic bounds, while the old flat re-exports remain source-compatible for pre-0.1 callers.
`Pipeline::process_frames` is defined on the backend-neutral `FrameProcessor` contract, with the
stock wgpu processor overriding it to retain bounded in-flight submission and readback. A
feature-off test proves that a caller-owned processor can use the same pipeline without compiling
the wgpu backend.

The audit found no concrete workspace-crate paths in the facade's public signatures. Remaining
`add_to_graph`, `apply_rgba8`, and specialized `build_*` methods are deliberate lower-level
algorithm contracts re-exported under `motionforge::algorithms`; they are not additional normal
composition models. Unary graph composition is covered by `motionforge::graph::UnaryNode`, layer
composition by `BlendNode`, and multi-resource operations remain direct graph nodes. A future
pre-1.0 cleanup may reduce individual algorithm builder aliases, but removing them now would
discard useful backend-neutral construction hooks without reducing the two normal entry points.

## 2026-10-26 global API routing audit

The application-facing examples now follow the two-surface rule. Unary effects use `Pipeline`,
including color grading, LUT, custom WGSL, optical flare, warp, Sobel, and stabilization. Graph
examples use `motionforge::graph::RenderGraph` for blending, ONNX, descriptors, FFT, volumes,
temporal history, and explicit low-level execution. The sequence helper converts decoded packed
frames into `ImageBuffer` values and routes them through `WgpuPipeline`, so ordinary examples no
longer assemble an executor and graph by hand.

`EffectChain` remains only where it is an implementation detail of `Pipeline`, a deliberate
advanced transport/custom-processor contract, or a graph-construction helper for specialized
multi-pass and temporal examples. It is not presented as a third normal application model.

## 2026-10-26 canonical public API consolidation

The public usage model is now intentionally reduced to two normal entry points: `Pipeline` for
unary image/video processing and `motionforge::graph::RenderGraph` for multi-input, multi-output,
external, and custom GPU operations. `EffectChain`, `WgpuProcessingSession`, and `FrameProcessor`
remain available under `motionforge::advanced` for backend and transport integrations, but are not
the recommended application surface. `motionforge::gpu` is a transitional alias; new examples and
documentation use `motionforge::graph`.

`BlendNode` is the canonical graph-level compositing helper. Color-grade effects remain ordinary
`Pipeline` effects. ONNX remains a graph node and no `InferenceEffect` abstraction is planned.

## 2026-10-26 ONNX first-class graph and provider planning slice

`InferenceNode::add_to_graph` now creates ordinary public-facade tensor resources and an
`ExternalInferencePass`, so ONNX graph construction no longer requires manually assembling the
neutral pass. The optional ONNX adapter exposes a shape-specialized `CompiledInferencePlan` and
reusable `InferencePlanCache`; executor reports now state whether the plan was reused. The
`motionforge-onnx` crate supports opt-in `cuda`, `tensorrt`, and `webgpu` feature-gated provider
registration in addition to the existing CPU/CoreML paths. Provider registration failures remain
typed and no provider feature is enabled by default. `examples/onnx_segmentation` now builds and
validates an ONNX graph using only `motionforge` imports, and the full examples quality gate
verifies it. S5/S6 and provider-registration S7 are complete. Physical S8 zero-copy is not claimed:
the current implementation still has no proven shared allocator/device/synchronization bridge
between native `wgpu` and ONNX Runtime. S8 remains gated on a real provider integration test that
records zero host payload copies.

The graph builder now rejects an ONNX binding/layout mismatch before recording the external pass;
the public example uses a matching NCHW descriptor. Strict workspace tests, workspace clippy,
feature-off compilation, and `make examples-quality` pass after this validation tightening. S9 is
complete as a validation and feature-boundary slice, while provider-specific production readiness
and physical S8 interop remain explicitly open.

## 2026-10-26 ONNX facade cleanup

The normal facade no longer exposes `InferenceNode`, `InferenceGraphNode`, runtime executors,
plan/cache keys, or the adapter ABI label. `OnnxModel::inference()` is now the model-bound graph
builder: it accepts graph tensor IDs, declares named output descriptors, returns
`InferenceOutputs`, and implements the shared `motionforge::graph::GraphNode` attachment protocol.
Typed `InferenceBuildError` and output lookup errors preserve failure categories. The legacy
adapter types remain internal to the optional ONNX crate while direct execution and the constrained
image `InferenceEffect` adapter are migrated in the next slice.

## 2026-10-26 ONNX Runtime CoreML provider

The optional `coreml` feature in `motionforge-onnx` enables only `ort/coreml`; the facade exposes
it through the opt-in `onnx-coreml` feature. CPU remains the default and CoreML is registered only
when an explicit CoreML policy requests it and the supplied ONNX Runtime advertises
`CoreMLExecutionProvider`. Required requests produce typed feature, availability, or registration
errors; preferred policies may fall back to CPU and expose that decision. Successful CoreML
sessions remain explicitly `HostStaging` with one input and one output copy. This is hardware-
accelerated provider selection, not device interop or zero-copy. Evidence is recorded in
`docs/audits/2026-10-26/onnx-zero-copy/g3-coreml-implementation.md`.

## 2026-10-26 ONNX CPU host-staging negotiation integration

The real CPU `OnnxExternalExecutor` now consumes the neutral zero-copy negotiation contract. It
advertises only host and backend-staging memory, with no native device allocation, provider I/O
binding, or cross-API synchronization capability. Strict graph `DeviceInterop` requests fail with
a typed interop error before input packing or `Session::run`; preferred requests return an
explicit `HostStaging` decision with one input and one output copy. `InferenceReport` exposes the
requested/actual provider and placement, fallback state, and copy counts. The existing real CPU
ONNX Runtime session and runtime environment behavior are unchanged. Evidence is recorded in
`docs/audits/2026-10-26/onnx-zero-copy/g1-g2-implementation.md`.

## 2026-10-26 ONNX RenderGraph zero-copy G0 contract

The neutral `motionforge::gpu` surface now exposes typed interop negotiation without claiming a
physical zero-copy implementation. `DeviceIdentity`, provider capabilities, memory/allocation
identities, synchronization tokens, leases, I/O binding plans, and execution reports are value
types with no `ort`, wgpu, Dawn, Metal, or native-handle dependency. Required requests reject a
capability gap; preferred requests report an explicit `HostStaging` fallback. Graph tensor
metadata accepts shared-external declarations for validation, but `RenderGraph::validate_zero_copy`
still rejects execution until a concrete adapter supplies and proves provider capabilities.

The contract covers exact device identity, contiguous aligned F32/NHWC binding validation,
allocation lifetime, backend/provider completion ordering, allocation identity, copy counts, and
interop cache identity. This is G0 only: no CPU adapter changes, physical import, I/O binding,
GPU provider, or zero-copy claim was added. Evidence is recorded in
`docs/audits/2026-10-26/onnx-zero-copy/`.

## 2026-10-26 ONNX RenderGraph G2 CPU provider

G2 completes the first real executable external provider. `motionforge-onnx` now implements the
neutral host-staged executor contract with an optional ONNX Runtime CPU adapter. The adapter owns
`ort` privately, loads a user-supplied runtime through `MOTIONFORGE_ONNX_RUNTIME` or normal runtime
discovery, performs real `Session::run`, and returns typed `HostTensorPayload` values through
`SegmentedExecutor::execute_host_staged`. `RuntimeConfig::from_env` parses
`MOTIONFORGE_ONNX_PROVIDER` and `MOTIONFORGE_REQUIRE_ONNX`; missing or incompatible runtime
libraries are typed failures, while non-strict integration tests report an explicit skip.

The checked-in test fixture generator creates a valid deterministic `Add(bias=1) -> Relu` ONNX
model. With ONNX Runtime 1.27.1 and `api-27`, the provider test executes both direct inference and
the full neutral RenderGraph segmented path, verifying `[-2, 2] -> [0, 3]`. The graph contract
still accepts only static contiguous F32 host/staging tensors. Device interop, provider-specific
I/O binding, GPU execution providers, and physical zero-copy remain deferred; no `ort` dependency
crosses neutral crates.
Evidence is recorded in `docs/audits/2026-10-26/onnx-render-graph/g2-implementation.md`.

## 2026-10-26 ONNX RenderGraph G0 neutral contract

`motionforge::gpu` exposes typed graph-owned tensor resources and `Pass::ExternalInference` without
importing `ort` or any concrete provider SDK. The contract accepts only static, contiguous `F32`
tensors in `Host` or `BackendStaging` memory; symbolic shapes, provider-owned/shared memory,
non-contiguous strides, and other scalar types are visible in the API and rejected with typed
errors until a lowering supports them. External passes carry model/signature identity, named
bindings, provider policy, and placement policy. Tensor resources participate in dependency
ordering, output liveness, and render-plan cache identity.

G1 adds `RenderPlan::segments` and the neutral `SegmentedExecutor`/`ExternalPassExecutor` contract.
It explicitly orders GPU submission, staging readback, external invocation, staging upload, lease
retirement, and the GPU suffix. `TraceExternalExecutor` proves this order and failure behavior
without a runtime or GPU. Plans without external passes retain the existing one-submit
`Executor` fast path. This is still an orchestration contract: it does not claim real staging
copies or ONNX Runtime execution; those remain G2. Evidence is in
`docs/audits/2026-10-26/onnx-render-graph/g0-implementation.md` and `g1-implementation.md`.

## 2026-10-26 scientific track S4 workflow references

The optional `scientific` facade now has four explicit namespaces below
`motionforge::scientific`: `metrics`, `registration`, `tracking`, and `volume`. The backend-neutral
CPU reference layer defines the hard semantics needed to validate scientific workflows: Dice/IoU
score two empty masks as one and a single empty mask as zero; boundary F1 uses a physical inclusive
tolerance; Hausdorff is zero for two empty sets and infinity for exactly one empty set. Bounded
integer translation registration maps moving coordinates into a calibrated reference space with
deterministic score ties. One-to-one tracking reports stable IDs, links, observed births, and
observed adjacent-frame deaths. The volume foundation includes owned binary volumes, 6/18/26
components, and spacing/origin-aware 3D region measurements.

`examples/scientific_workflow` is a public-facade-only fixture that writes semantic JSON and CSV
artifacts for probability thresholding, components, metrics, tracking, registration, and volume
measurements. It explicitly records `InferenceNode` as the executable external staging adapter:
G1 adds a neutral segmented graph orchestration contract and deterministic trace executor, while
G2 now provides a real CPU host-staged provider. No GPU scientific kernel, direct ONNX
interop, 3D watershed/morphology/distance transform/deconvolution, affine/deformable registration,
surface extraction, Arrow/Parquet, or Python bindings is claimed. Evidence is recorded in
`docs/audits/2026-10-26/scientific-track/s4-implementation.md`.

## 2026-10-26 scientific track S3 dataset and format adapters

The optional `scientific` facade exposes backend-neutral `motionforge::dataset` contracts for
canonical `T,C,Z,Y,X` metadata, physical calibration, bounded chunk geometry, deterministic
scheduling, and cross-tile label reconciliation. The optional `ome-tiff` and `ome-zarr` facade
features now add real file adapters through `motionforge::io`, without making either adapter a
default dependency.

`ome-tiff` writes/reads a valid multi-IFD OME-TIFF subset: uncompressed `uint16` grayscale planes,
`XYZCT` OME-XML, physical spacing, and origin plane positions. `ome-zarr` writes/reads a valid
Zarr v2 directory with `.zgroup`, `.zattrs` OME-NGFF 0.4 multiscales metadata, `0/.zarray`, and
uncompressed little-endian C-order chunk files. Both adapters reject unsupported scalar types and
storage modes with typed errors. OME-TIFF cannot preserve a logical `ChunkShape`; its read model
uses one `Y,X` plane per chunk, while OME-Zarr preserves the declared chunk shape.

`examples/scientific_formats` creates deterministic U16 OME-TIFF and OME-Zarr artifacts and the
example verifier reads both back through the public facade to compare pixels, dimensions, scalar
type, and physical calibration. S4 workflows remain unstarted. Evidence is in
`docs/audits/2026-10-26/scientific-track/s3-adapter-implementation.md`.

## 2026-10-26 scientific track S2 ONNX inference foundation

The optional `onnx` facade feature now isolates a new `motionforge-onnx` adapter from the default
build. It owns MotionForge `Tensor` values, explicit `NCHW`/`NHWC`/`CHW`/`HWC` conversions, model
SHA-256 descriptors, typed provider policies, host-staging placement, transfer/inference metrics,
and typed runtime failures. The first executable runtime path uses the current `ort 2.0.0-rc.15`
API with `default-features = false`, `load-dynamic`, and `api-27`; it loads a user-provided ONNX
Runtime shared library and never downloads binaries during a normal Cargo build. Required providers
fail explicitly, while preferred fallback is visible in the report. `OnnxExternalExecutor` connects
the adapter to the neutral segmented graph through typed host payloads. No `ort` type or error
crosses the facade or neutral crates, and direct device interop is explicitly unsupported until
ownership and synchronization contracts exist.

`examples/onnx_segmentation` is a deterministic policy/staging example with no model weights. It
records an explicit runtime skip rather than claiming inference coverage. Actual model execution is
covered by the generated Add/Relu fixture in provider integration tests and is available through
`OnnxModel::load`/`OnnxExternalExecutor` when a compatible runtime and separately licensed model
are supplied. S3 now has its adapter-independent dataset/chunk foundation; S4 is unchanged.
Evidence is in
`docs/audits/2026-10-26/scientific-track/s2-implementation.md`.

## 2026-10-26 scientific track S1 segmentation foundations

The first scientific slice is implemented behind the optional `scientific` facade feature. The
backend-neutral core now validates scalar types, named axes, tensor layouts/strides, physical
calibration, and affine coordinate metadata. The new `motionforge-science` crate owns typed
`BinaryMask`, normalized `ProbabilityMap`, canonical `LabelImage`, deterministic 2D 4/8-connected
components, spacing-aware Euclidean distance transforms, boundary sidecars, and calibration-aware
`RegionTable` measurements with stable CSV output. No ONNX, OME-TIFF/Zarr, tracking, 3D, or
backend-specific type was added. `examples/scientific_segmentation` produces owned input/output
fixtures and structured labels, distances, boundaries, CSV, and metrics; the public verifier
checks their semantics.

Focused S1 evidence is recorded in
`docs/audits/2026-10-26/scientific-track/s1-implementation.md`.

## 2026-10-26 GPU storage, reduction, and async execution slice

The neutral graph now supports validated byte-addressable storage resources, uploads, storage
bindings, dependency ordering, cache keys, and trace execution. The wgpu backend allocates and
recycles storage buffers, caches standalone WGSL storage pipelines/layouts, batches dispatches in
one command submission, and exposes typed asynchronous `u32`/`f32` readback tickets. A bounded
iteration API repeats a storage dispatch without host synchronization, which is the primitive for
future wavefront effects. The `gpu-storage` example verifies 37 non-aligned elements, two bounded
iterations, and real GPU readback through the public facade.

GPU statistics now have an executable RGBA8 mixed graph: texture upload, atomic partial histogram,
reduction, equalization LUT construction, and texture output are encoded in one backend submission.
`MixedComputePass` is the neutral texture/storage ABI; the wgpu backend caches its layouts and
pipelines by binding/access state. `GpuStatisticsPlan::into_equalization_graph` exposes the
complete path and `classic_processing` writes a real `gpu-equalize` artifact. Auto-levels still
uses the existing percentile plan until its uniform-bearing storage stages receive the same
graph treatment. The wgpu backend also exposes a real storage-only `histogram_rgba8` path with
GPU atomic accumulation and typed async readback; it is covered by the `gpu-storage` example.
A bounded GPU watershed wavefront shader now has explicit lowest/highest-marker tie policies and
`execute_watershed_with_report` returns labels, budget, unlabeled count, and a stability report
from one additional bounded probe round. The 32x20 example verifies `converged=true`. Metal
rejects storage-buffer and mixed graph passes explicitly rather than silently falling back.
Evidence is in
`docs/audits/2026-10-26/gpu-storage-statistics/implementation.md`.

## 2026-10-26 classic image-processing slice

The public facade now exposes a deterministic classic-processing reference layer for the first
four phases of the ImageJ-style feature expansion. Gray transformations include grayscale,
negative, fixed and adaptive thresholding, Laplacian edges, and named pseudocolor palettes.
Geometry includes crop, nearest/bilinear resize, exact flips, and quarter-turn rotation with
explicit output extents. Morphology includes binary and grayscale dilation/erosion, opening,
closing, gradient, top-hat, and black-hat operations with explicit channel, alpha, and border
policies. Statistics include encoded/linear-light brightness and RGB histograms, equalization,
percentile auto-levels/contrast, brightness alignment, and HDR-safe float alignment.

Marker-based binary watershed is available as a bounded deterministic CPU reference with explicit
labels, boundaries, connectivity, convergence, and typed validation errors. These reductions and
iterative label propagation deliberately remain host-side until the neutral storage-buffer,
reduction, and iterative-dispatch contracts are finalized; no silent GPU fallback is advertised.
The `classic-processing` example produces one PNG per operation plus histogram/watershed metrics,
and `verify-examples` compares representative outputs against the same public reference APIs,
checks dimensions and sample conservation, and rejects missing convergence evidence. The new
integration test imports only `motionforge`. GPU pointwise shader variants for the classic
operations remain a follow-up slice rather than pretending these CPU references are GPU paths.

## 2026-10-26 execution-path performance slice

The benchmark harness now reports separate CPU graph-build, GPU execution without readback, and
bounded-session-with-readback measurements for the same FHD nine-effect workload. The benchmark
README documents the dimensions, iteration controls, and interpretation limits. The wgpu session
now appends the texture-to-buffer copy to the processing command encoder, avoiding a second GPU
submission per frame. Per-frame texture views are created once per frame resource instead of once
per pass, shader source materialization is deferred until a pipeline cache miss, and plan texture
metadata uses O(1) graph-local ID lookup. Readback exposes `poll_readback_into` for callers that
can reuse host output storage, and the mapped staging buffer is copied directly into the packed
destination without an intermediate mapped-range allocation. Frame resource containers are also
reused after completion, preserving their capacity instead of reallocating per submission. The
FHD benchmark improved the session readback path from roughly 303 FPS to roughly 347 FPS on the
recorded machine; values are
regression evidence rather than portable hardware claims. CLI orchestration remains unchanged by
design in this slice. The post-change visual review inspected `examples/blur/{input,output}/frame-001.png`,
`examples/color/{input,output}/frame-001.png`, `examples/warp/{input,output}/frame-001.png`, and
`examples/optical_flare/{input,output}/frame-001.png`; intended blur, color change, preserved warp
detail, and configured flare sources were visible without grayscale collapse or new global blur.

The high-level `Pipeline::wgpu()` path now transfers the owned `ImageBuffer` payload into the
graph without cloning it and uses the combined execution/readback submission. Stateless effect
chains also cache their validated compiled graph automatically and apply the existing executable
typed pointwise fusion before caching; changing the chain or resetting the pipeline invalidates
that cache, while temporal chains stay on the safe rebuild path. Its
benchmark case reports the convenience-path cost separately from the reusable streaming session;
the synchronous single-frame result is approximately 157–190 FPS, while the new facade-only
batched path reaches approximately 285–309 FPS versus approximately 299–347 FPS for the reusable
streaming session. The
existing facade pipeline tests cover ordered batching, compiled-plan fusion, and cache
invalidation.

Packed `FrameEnvelope` values now also expose consuming `into_packed` accessors. Streaming hosts
can move decoder-owned pixel allocations directly into an owned session submission instead of
borrowing and copying them first; the existing borrowed accessors remain available for inspection.

## 2026-10-25 neutral CPU buffer slice

`motionforge::frame::ImageBuffer` is now a backend- and media-independent validated CPU buffer.
It can be constructed and passed to graph code with `--no-default-features`; `PackedImage` in the
FFmpeg facade remains a compatibility re-export of the same type. `FrameEnvelope::Document` stays
in the IO layer because it carries EXR/named-channel semantics. Native zero-copy GPU resource
imports remain a separate backend-specific slice. Evidence is in
`docs/audits/2026-10-25-frame-buffer/`.

## 2026-10-25 public facade organization slice

The `motionforge` facade now has canonical `prelude`, `algorithms`, `algorithms::shaders`,
`effects`, `gpu`, `color`, `io`, `wgpu`, and `metal` namespaces. They are facade-owned re-export
modules, so downstream code still depends only on `motionforge` and no runtime or per-dispatch
overhead is introduced. The small prelude contains pipeline construction/execution types rather
than every algorithm. Existing flat re-exports remain available as a pre-1.0 compatibility layer.
The namespace integration test builds and executes a blur graph through the trace backend, and
`docs/public-api.md` records the import policy.

## 2026-10-25 professional color-management slice

The public facade now exposes explicit `ColorProfile` and `ColorTransform` contracts without
changing the neutral `ColorMetadata` layout. Profiles model Rec. 709, Rec. 2020, and Display P3
primaries, full/limited range, alpha interpretation, and Linear/sRGB/PQ/HLG transfer functions.
The deterministic host transform covers primary conversion, range expansion/compression, HDR
transfer curves, and alpha preservation; the color-conversion WGSL path accepts the same PQ/HLG
transfer modes. `Curves` and `CurvesEffect` add a validated five-anchor per-channel tone-curve
operation with CPU reference and WGSL execution. `examples/color_management` and the shared
quality gate exercise the public profile API, while `examples/color` now includes curves after
the fused grade. `examples/color_management` now processes a float HDR EXR plane directly,
preserves out-of-range float values, and emits before/after tone-mapped previews with a strong
per-channel curve. `Sharpen`/`SharpenEffect` add a validated 3x3 unsharp-mask path and the
`post_correction` example composes it with Curves. No plugin work was performed.

## 2026-10-25 examples coverage slice

The public examples now cover the full current facade feature set. In addition to the existing
GPU effects, professional color, LUT, temporal graph, compositing, motion, warp, tiles, volume,
optical flare, and EXR examples, the suite includes standalone temporal blend/denoise/interpolation/
rolling-shutter references, semantic descriptor and tile lowering contracts, and exact packet-level
VFR output. `make examples-quality` runs all registered examples, and `verify-examples` checks
reference pixels, EXR topology, descriptor invariants, and FFprobe packet PTS. Examples depend only
on `motionforge`; generated media remains under per-example `input/` and `output/` directories.

## 2026-10-25 native transport slice

Native transport now covers the two production gaps from the previous audit. `VideoPacketWriter`
encodes caller-supplied monotonically increasing timestamps directly through libavcodec/libavformat
and keeps the rational time-base contract; the FFV1/NUT integration fixture verifies packet PTS for
`0`, `1/7`, and `5/7` without staging image files. The existing concat-based `VideoVfr` path
remains a compatibility fallback for environments that only need a simple file workflow.

`motionforge-exr-sys` is an internal OpenEXR 3 C++ bridge. `MultipartImageDocument` and
`DeepImageLayer` preserve ordered part identity, named channels, per-pixel deep sample counts, and
sample values through a narrow owned-buffer ABI. The facade re-exports only MotionForge models;
OpenEXR headers and bridge types do not leak into examples or applications. A facade example and
the example verifier round-trip a flat part plus a deep part. Flat scanline/tiled and deep
scanline/deep-tiled parts support half and float channels, portable owner/comments/pixel-aspect
metadata, and deterministic part ordering. The complete supported matrix is covered by a mixed
multipart round-trip fixture and the facade example.

## 2026-10-25 production-gap slice

The graph optimizer now has an executable typed fusion path for exposure followed by gamma:
`RenderPlan::fuse_pointwise` emits a fused WGSL module and `Executor::execute_optimized` runs it.
The wgpu quality gate compares fused and unfused output byte-for-byte on RGBA8.

Tile lowering now produces a validated backend-neutral `TileExecutionPlan` from a `TileGrid` and
ROI, including halo-preserving source windows. This is intentionally a schedule contract, not a
fake replay of full-frame shaders; backend execution still needs a tile-coordinate shader ABI.

Flat tiled EXR writing/reading is now explicit through `ImageDocument::write_tiled`; native
multipart transport additionally covers flat/deep scanline and one-level tiled parts with half and
float channels. The older Rust `exr` adapter remains the compatibility path for single-document
flat files, while the native bridge owns the complete supported multipart/deep matrix.

`Output::VideoVfr` now materializes timestamped frames and invokes FFmpeg's concat demuxer with
per-frame durations. The round-trip test verifies irregular VFR timing at the writer's declared
time-base precision; the existing CFR writer remains strict and rejects irregular PTS.

Detailed evidence and the remaining backend/EXR follow-up are in
`docs/audits/2026-10-25-production-gaps/`.

## 2026-10-25 next-slice update

The EXR float processing slice now has a validated plane reconstruction/replacement API,
single-envelope stream/sink transport, flat multi-layer round-trip coverage, and a
CLI Gaussian-blur path that executes a selected EXR plane on wgpu as RGBA32Float before writing
the document back. An unconditional exposure-shader clamp was removed after the new HDR readback
test caught it. Metadata attributes and cache/writer envelope migration are complete. Deep/tiled/
multipart EXR and sustained async benchmarks remain explicitly
open; details and evidence are in `docs/audits/2026-10-25-envelope-migration/`.

The autonomous roadmap 1–6 slice adds portable EXR owner/comments/pixel-aspect metadata, an
explicit flat-only EXR feature policy, HDR-safe output behavior for standard color shaders, a
bounded ordered `WgpuProcessingSession`, and a release benchmark harness under `benchmarks/`.
The detailed handoff is in `docs/audits/2026-10-25-roadmap-1-6/`.

## Current state

`WgpuProcessingSession` automatically caches the validated render-plan topology for chains whose
`TemporalRequirements` are identity and whose input `TextureDesc` remains unchanged. Each frame
replaces only the upload payload and reuses its allocation; backend frame slots, readback tickets,
and temporal chains retain their existing ownership and synchronization behavior. A non-stateless
chain intentionally follows the rebuild path so temporal effects cannot observe a stale compiled
graph.

The high-level facade now exposes `motionforge::pipeline::Pipeline<P>` and the public
`FrameProcessor` extension boundary. `Pipeline::wgpu()` constructs a `WgpuPipeline` that composes
effects and processes caller-owned `ImageBuffer` values without graph IDs or backend resource
types. `WgpuProcessingSession` remains the bounded streaming path, while `motionforge::gpu`
continues to provide the low-level graph/executor API for custom passes and backend integrations.

The target architecture is fixed in `docs/architecture.md` and ADR 0001. Existing crate
boundaries and APIs are considered provisional and may be reorganized to match that baseline.
The first neutral foundation is implemented: spatial descriptors, 1D/2D/3D validation,
graph-local texture IDs, external resource imports, compute pass declarations, plan validation,
and a generic executor with one-submit batching tests. `motionforge-algorithms` now contains a
validated CPU Gaussian-blur reference, workgroup sizing, initial WGSL shader assets, and a graph
builder that emits the two blur passes. `motionforge-wgpu` now provides GPU readback validation
through the plan-driven `WgpuBackend`; the obsolete standalone blur runner has been removed.
`motionforge-fx` now provides an object-safe heterogeneous effect chain, and the
CLI accepts `--blur` and `--sobel` GPU processing options. The wgpu backend owns resources in
explicit per-submission frame slots, retires and reuses transient textures by complete descriptor,
supports multiple in-flight frames, and exposes submission-scoped non-blocking readback tickets.
`motionforge-algorithms` also contains a Sobel graph primitive,
WGSL shader, and host reference implementation.
The CLI now uses typed `clap` arguments and writes processed video or image-sequence output.
Nix provides the FFmpeg development environment, and the repository has integration tests for
algorithm references, raw-frame cache streams, CLI parsing, and the public facade. Direct library
examples now live under `examples/blur/` and `examples/sobel/`; they contain source code and
input/output fixture locations only, while executable media validation belongs outside the
examples tree. `EffectContext` and `ShaderEffect` now provide a public portable extension point:
custom WGSL is carried by the neutral render plan and compiled by the selected backend.
The public facade also exposes professional color-correction primitives: standalone Gamma,
temperature/tint WhiteBalance, three-way LiftGammaGain, Saturation, Vibrance, and HueRotate,
alongside Levels, Exposure, and BrightnessContrast. Each has a deterministic RGBA8 reference
implementation, a typed effect node, and a WGSL execution path.
`ColorGrade` and `ColorGradeEffect` combine these compatible controls into one 128-byte uniform
payload and one GPU dispatch, while the individual nodes remain available for explicit ordering.
The first 3D resource slice is now executable: D3 graph uploads, dimension-specific wgpu bind
layouts/pipelines, and layered readback are covered by headless compute tests. The stock wgpu
backend now supports RGBA8, RGBA16, RGBA16Float, and RGBA32Float resources with format-aware
custom WGSL bindings. `DispatchShape` and `ShaderEffect` now expose the same D2/D3 unary shader
contract through the public facade, and `examples/volume` exercises it without internal crate
imports.
The first LUT slice is also implemented: normalized `.cube` parsing, CPU trilinear reference,
`Lut3dEffect`, optional LUT placement inside the fused `ColorGradeEffect`, a dedicated
2D-input/3D-LUT binding layout, GPU validation, and `examples/lut`. Explicit transfer-function
policy is now explicit through `TransferFunction::{Linear,Srgb}`; `.cube` domain mapping is
preserved in the CPU and GPU uniform contract. Decoded frames and raw caches preserve color
metadata and source frame rate.
`TraceBackend` is available through `motionforge::testing` for backend-neutral executor tests.
The optional macOS `motionforge-metal` backend now uses the dedicated `motionforge-metal-sys`
Objective-C++ bridge instead of the Rust `metal` crate. It owns the same neutral executor contract
as wgpu, supports D2/D3 and the four current RGBA formats, accepts up to four additional sampled
resources, caches native MSL pipelines, and has a bridge-level upload/compute/submission/readback
integration test. When a graph carries WGSL, Metal translates it to MSL through Naga at pipeline
creation time; all 27 checked-in production shader assets pass this translation quality gate.
Explicit MSL registration remains available for backend-specific tuned kernels.
All concrete backends now expose the neutral `BackendCapabilities` contract. Trace advertises the
full semantic model for graph tests, wgpu advertises D2/D3 and the four current formats, and
Metal advertises D2/D3, the four current formats, four auxiliary sampled resources, native MSL,
and the same WGSL shader path as wgpu through runtime translation.
Image-sequence inputs now accept `FrameRateSpec::Auto`; this delegates rate selection to the
demuxer and exposes the resolved constant rate through `FrameStream::frame_rate()`.
Long-running stream consumers now have a backend-neutral `CancellationToken`, `Progress`, and
`ProgressReporter` contract. `FrameStream::next_envelope_controlled` provides cooperative
cancellation and progress reporting while preserving the original streaming API.
The first temporal foundation slice now includes generic bounded `FrameHistory<T>` storage with
oldest-entry eviction, explicit reset, and a generation counter for stream isolation. It is
paired with the GPU-resident history contract described below.
`motionforge-algorithms` now also provides a deterministic RGBA8 luminance cross-correlation
translation reference with explicit displacement direction and confidence score. A graph-native
radix-2 GPU FFT now emits bit-reversal and row/column ping-pong stages over RGBA32Float complex
data, with strict wgpu readback comparison against the CPU oracle. `PhaseCorrelation` now builds
the complete GPU conversion, dual-FFT, cross-power, and inverse-FFT graph; strict wgpu validation
finds a translated-frame peak. `translation_from_correlation_surface` now provides typed
peak/confidence extraction and validates RGBA32Float readback shape. The deterministic
`dense_optical_flow_rgba8` Lucas–Kanade reference now produces a semantic dense field with
subpixel vectors and confidence values. `DenseOpticalFlow` now emits the corresponding two-input
RGBA8-to-RGBA32Float GPU pass, with strict readback comparison at a representative pixel.
The next temporal primitive is now complete as well:
`TranslationWarp` has a transparent-border RGBA8 CPU
reference, a backend-neutral one-pass graph builder, a WGSL implementation, a composable
`TranslationWarpEffect`, and headless wgpu validation against the reference output. The warp
contract now also includes `BilinearTranslationWarp`, a non-breaking subpixel variant with a
deterministic transparent-border CPU reference, public effect node, WGSL implementation, and
GPU validation within one byte of the reference output. `AffineWarp` now generalizes that same
sampling contract to a 2x3 output-to-input transform for rotation, scale, shear, and translation,
with CPU, graph, public-effect, and GPU validation.
The neutral core now also exposes the first professional data-model slice: semantic `ImageDesc`
and `ChannelRole` metadata, typed `ImageKind` values for color/mask/depth/flow/labels, clipped
`Roi`, halo-aware `TileShape`, and explicit `MemoryBudget` checks. These types remain independent
of graph allocation and backend handles, so tiled execution can be added without changing the
application-facing facade. `TextureDesc::byte_size` and budget-aware validation now connect the
semantic memory contract to concrete packed resource sizing without allocating anything.
`RenderGraph::create_image` and `import_image` now carry that semantic descriptor into
`TextureResource` and immutable `RenderPlan` values, while legacy texture-only graph construction
continues to use `None` metadata. Phase 5 now has a neutral `TileGrid` scheduler contract with
row-major tile iteration, core/source windows, edge padding, and explicit clamp/mirror/wrap/
constant/transparent border policies; it does not allocate one backend resource per tile.
The first tiled correctness slice is executable as `blur_rgba8_tiled`: it consumes `TileGrid`,
requires a kernel-sized halo, and matches the full-frame clamp reference on a partial tile grid.
The tiled path also exposes explicit border sampling policies for deterministic CPU fixtures.
`dense_optical_flow_rgba8_tiled` now schedules Lucas–Kanade work over partial tile grids, requires
the gradient-sized halo, writes only tile cores, and matches the full-frame field exactly.
`trajectory_from_dense_motion` now reduces consecutive fields into a confidence-weighted camera
trajectory for the stabilization pipeline. GPU
tile dispatch and backend-side ROI propagation remain next. The color-conversion primitive now provides an
explicit sRGB/linear and straight/premultiplied-alpha contract, a deterministic RGBA8 CPU
reference, a stable uniform payload, and a graph node that updates propagated color metadata.
Portable `EffectContext` shader passes now preserve `ImageDesc` kind, channel roles, color
metadata, and extent when creating their outputs, so custom effects do not silently erase the
semantic model.
The first Phase 6 slice is also executable: `RenderPlan::optimize_for` removes dead passes by
backward liveness from a selected output, and `RenderPlan::cache_key` covers descriptors,
semantic metadata, pass payloads, shader sources, and backend capabilities. Both contracts have
neutral unit tests; pass fusion and resource aliasing remain deliberately unclaimed until their
correctness conditions are represented explicitly.
Phase 7 now has a public temporal scheduling contract: `TemporalRequirements` describes history,
lookahead, latency, and discontinuity policy, while `EffectChain` aggregates those requirements
without exposing backend details. GPU history, timestamp discontinuity tracking, and the first
temporal effect are now implemented; host-level orchestration remains the active gap. The warp
family now includes validated projective 3x3
homographies with CPU reference, graph builder, public effect, WGSL implementation, and wgpu
output validation. `FrameTimeline` plus the facade-only `TimelineStream` now provide tested
index/timestamp discontinuity classification and explicit reset generations without retaining
frame pixels. The wgpu facade now exposes `GpuHistory`, a backend-owned bounded texture ring that
survives transient frame-slot recycling and has real GPU copy validation; history bindings into
compute graphs are now available through `RenderGraph::import_history_texture` plus
`WgpuBackend::bind_history`. History inputs are read-only graph resources, remain out of the
transient pool, and have an end-to-end GPU sampled-copy test. `TemporalBlendEffect` is the first
graph-native temporal effect: it declares one frame of reset-on-discontinuity history, consumes
a bound history ID, and has CPU/reference, graph, facade, and shader-contract tests. Automatic
host orchestration that rotates a `GpuHistory`, handles first-frame initialization, and applies
timeline resets is the next temporal slice.
`GpuTemporalSession` now provides that host-side bridge: it applies `TemporalScheduler`, resets
or binds the ring, reports whether the current graph may consume history, and commits the finished
frame back into the ring without exposing native texture handles.
The neutral `TemporalScheduler` now centralizes that policy: it maps timeline observations to
start, continue, reset-history, hold-history, or reject actions and increments a generation on
automatic resets. A GPU host can apply the action to `GpuHistory` without duplicating timestamp
and discontinuity logic.
The first stabilization building block is now available as `TrajectoryPoint`, validated
`smooth_trajectory`, and `stabilization_corrections`; it deliberately remains independent from
warp execution so trajectory policy can be benchmarked and replaced without changing the effect
API.
Layer compositing now has a public two-input `BlendEffect`/`BlendMode` contract covering the full
Photoshop mode family, including HSL modes and explicit `Behind`/`Clear`/`PassThrough` semantics.
Opacity and straight-alpha source-over behavior have deterministic CPU references, WGSL execution,
public facade tests, and GPU validation across every mode. Optional masks and layer-stack document
semantics remain later host concerns.
The cleanup implementation has now extracted all 25 production WGSL assets from Rust literals into
checked-in shader files while keeping internal shader access through `include_str!`. The
algorithm blend contract and temporal/compositing effect contracts are separate Rust modules, and
the wgpu compute-pipeline cache uses a typed key covering shader, dimensions, format, extra resource
dimensions, and source hash. Production writer lifecycle assumptions now return typed errors rather
than panicking at the FFmpeg stdin boundary. The effects crate now also isolates color effects in a
dedicated module while preserving its root re-export surface.

The second quality round has completed its analysis and first implementation pass. The dedicated
test role is `.agents/test-implementer.md`. Graph contracts now assert resources and payloads,
all checked-in WGSL assets pass Naga validation, and a facade-only graph executes through the
public trace backend. Strict GPU availability is available through `MOTIONFORGE_REQUIRE_GPU=1`.
The remaining gaps and follow-up work are recorded in
`docs/audits/2026-10-25-test-round-2/implementation-report.md`.

The first clean-room optical-flare slice is now implemented. `LensFlare` provides validated
normalized sources, glow/halo elements, and a deterministic RGBA8 CPU reference. `LensFlareEffect`
builds a backend-neutral portable WGSL pass and is re-exported by the `motionforge` facade. The
checked-in shader is covered by Naga validation, a complete graph contract test, a facade-only
integration test, and a wgpu example that transforms four real input frames. The clean-room
challenger, architecture, render, test, implementation, and handoff reports live under
`docs/audits/2026-10-25-optical-flare/`. HDR accumulation, extra element types, occlusion,
tracking, animation, textures, and 3D projection remain explicit follow-up phases rather than
being hidden behind the first RGBA8 slice.

Phase B now adds ring, streak, ghost, iris, and starburst primitives to the same validated CPU
reference and portable WGSL pass. One pass accepts up to eight procedural element records, and
the optical-flare example exercises the complete family. Naga validation, focused tests, the
full workspace suite, Metal translation, and real wgpu/FFmpeg output all pass. Stable user-owned
element IDs, HDR accumulation, and external texture inputs remain intentionally separate follow-up
contracts.

Phase C adds explicit `FlareOutput::{Rgba8, Rgba16Float, Rgba32Float}` policy and a neutral graph
helper for passes whose output format differs from the input. `LensFlareEffect` now requests that
format without exposing backend handles. The float resource contract is covered by fx tests, while
full numeric HDR readback above one is now covered by the wgpu quality gate.

The HDR gate caught and fixed an unconditional shader clamp: RGBA8 output clamps to one, while
RGBA16Float/RGBA32Float preserve linear energy above one. A 1x1 wgpu integration fixture now
reads back a float flare channel greater than one. Full workspace tests, Metal translation, and
format checks remain green.

Phase D adds graph-local external occlusion mattes for lens flares. `FlareOcclusion` validates a
threshold, softness, and luminance/alpha channel policy; the CPU reference applies the same
monotonic smoothstep visibility rule used by the checked-in occluded WGSL kernel. `LensFlareEffect`
accepts a public `TextureId` binding and selects a separate shader pass without exposing backend
handles or requiring a second effect-specific executor. The occluded shader preserves the existing
procedural element layout and supports the same HDR output flag. Naga validation, fx graph tests,
facade-only API tests, and a real wgpu 1x1 matte readback all pass, including a fully occluded
white matte producing a black flare output.

Phase E adds stable user-owned `FlareElementId` values without changing the existing
`FlareElement` enum constructors. `LensFlare::new_with_ids` validates duplicate IDs, while the
legacy `LensFlare::new` remains source-compatible with deterministic positional IDs. The new
`FlareAnimation` contract provides seeded sine/value-noise flicker, per-element shimmer, and a
border trigger evaluated from explicit `FlareFrame` metadata. Animation is resolved before the
existing one-pass parameter payload is emitted, so it adds no dispatches, backend handles, or
hidden global state. CPU reference, graph payload, facade-only, and example coverage all pass.

Phase F adds backend-neutral luminance source tracking as a separate contract from flare
rasterization. `LuminanceTracking` validates threshold, softness, scan scale, source limit, and
temporal stabilization. `detect_luminance_sources_rgba8` finds deterministic local bright-region
maxima with bounded output; `LuminanceTracker` matches each new source to the nearest previous
source, smooths its normalized position, and exposes `reset()` for stream boundaries. Results are
typed `TrackedFlareSource` values and can be applied explicitly through `LensFlare::with_source`.
CPU detection/stabilization tests and a facade-only integration test pass; no GPU readback or
effect-owned detector was introduced.

Phase G adds the first GPU source-extraction and batched-rendering slice. `LuminanceSourceExtraction`
emits one RGBA32Float graph resource containing confidence and luminance channels from an RGBA8
frame. `FlareSourceSet` validates up to eight source points, and `LensFlareEffect` renders the
complete procedural element stack for all sources in one dispatch through a dedicated WGSL
layout. Naga validation, graph/facade contracts, wgpu extraction readback, and wgpu multi-source
execution all pass.

Phase H closes the multi-source occlusion slice. RGBA8 external mattes now work with the batched
renderer, while `SourceConfidenceReduction` turns an RGBA32Float confidence map into a compact
graph-local `8x1` visibility texture. The confidence texture is consumed by a dedicated
multi-source shader without CPU readback or backend handles in the effect API. HDR output policy,
alpha/luminance matte selection, Naga validation, facade contracts, and real wgpu execution are
covered. Matte and confidence inputs are intentionally mutually exclusive so the graph has one
unambiguous visibility policy per flare effect.

## Active slice

Continue building temporal primitives on the same graph contract. The CLI keeps up to two GPU
submissions in flight and drains submission-scoped readbacks in order. The working roadmap is in
`docs/roadmap.md`.

The project-wide architecture review is recorded in
`docs/audits/2026-10-25-project-review.md`. Visual examples now have a behavior quality gate:
`make examples-quality` runs every registered example and verifies decoded input/output pixels
with effect-specific assertions. New visual effects must add an owned example and verifier rule
before they are considered complete. The verifier also compares blur, Sobel, tiled blur, and
translation warp outputs with independent public CPU references using bounded per-channel error,
so valid-looking PNGs with coordinate, binding, edge-workgroup, or intermediate-texture artifacts
do not pass silently.

The first flat OpenEXR document slice is implemented behind the public facade. `ImageDocument`,
`ImageLayer`, `ImageChannel`, and `ExrSampleType` support validated named layers and half/float
planar channels, including HDR values above one and alpha. A facade-only EXR example has
deterministic input/output fixtures and participates in `verify-examples`; malformed documents,
mixed precision, and round-trip behavior are covered by tests. The existing packed `Frame` remains
unchanged until the planned `FramePayload::{Packed, Document}` integration is backed by explicit
flattening and GPU plane contracts. Deep/multipart/tiled EXR, metadata preservation, and direct HDR
plane processing remain open. Evidence is in `docs/audits/2026-10-25-exr/implementation-report.md`.

The EXR document is now also available through `FrameEnvelope` and
`FramePayload::{Packed, Document}`. `PackedImage` preserves the allocation-efficient video path,
while document-to-packed conversion is explicit and returns a typed error instead of flattening.
The pre-1.0 envelope migration is complete: streams and sinks use `FrameEnvelope` exclusively,
while packed caches and the FFmpeg writer reject document payloads rather than flattening them.
Evidence is in `docs/audits/2026-10-25-envelope-migration/implementation-report.md`.

The autonomous roadmap 1–7 pass added a validated `StabilizationTransform` with explicit
transparent/zoom crop policy and a graph-native `StabilizationEffect`; the motion example now
executes that transform on real frames. `TileGrid::windows_for_roi` selects only intersecting
core tiles while preserving halo source windows. The graph exposes conservative
`pointwise_fusion_candidates` diagnostics and never treats unknown custom WGSL as fusible.
`ImageDocument::capabilities` reports the current flat-only EXR adapter explicitly. Temporal
coverage now includes host-measured `Deflicker`, thresholded `TemporalDenoiseEffect`, a two-input
`FrameInterpolationEffect`, and per-row `RollingShutterEffect`, each with CPU/reference or WGSL
contracts. `BlendEffect::build_layers_with_mask` applies reusable alpha masks in a separate graph
pass before every existing blend mode; the blend example exercises that path.

The remaining production gaps are deliberate: GPU tile lowering/ROI dispatch, executable WGSL
pass fusion (the current optimizer only reports safe candidates), multipart/tiled/deep EXR IO,
motion-compensated rather than threshold-only denoise/interpolation, and timestamp-preserving VFR
encoding. They remain tracked in `docs/audits/2026-10-25-roadmap-1-7/implementation-report.md`.

## Deferred decisions

- GPU integration tests need a CI or developer machine policy for adapters and headless mode.
- The exact physical split between `motionforge-graph` and `motionforge-backend` may wait until
  the first vertical slice proves the boundary.
- Full workspace tests require the repository Nix devShell because `ffmpeg-sys-next` needs FFmpeg
  headers, libraries, and pkg-config metadata.

## Next actions

1. Integrate `ImageDocument` into the planned `FramePayload` envelope, keeping packed video as the
   zero-overhead fast path and making document flattening explicit and lossy.
2. Use `trajectory_from_dense_motion` and the existing smoothing/correction contract as the motion
   source for the first stabilization effect, then add its explicit crop/scale policy and tiled ROI
   contract.
3. Add optional blend masks and layer-stack semantics on top of the completed blend modes.
4. Measure fused color-grade execution against explicit multi-pass composition.
5. Add timestamp-aware muxing for true VFR output and a broader color metadata model.
6. Extend native Metal beyond the initial RGBA8 D2 slice using the capability contract as the
   compatibility boundary.
