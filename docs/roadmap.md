# Fluxen Implementation Roadmap

For the release sequence and acceptance criteria, start with the
[Fluxen 1.0 stabilization plan](roadmap-1.0.md). The development version now
prepares the upload for a [single frame input](../crates/fluxen/README.md#process-a-frame)
and exposes [tile schedules](public-api.md#executable-tile-abi) through `fluxen::graph`.
Planning, [frame execution](../crates/gpu/execution.rs) and
[external operations](../crates/gpu/segmented.rs) now have separate modules.
The next step is to share validation between session preflight and construction.
The phases below describe the wider product direction. The scientific S-series
below is separate from the session milestones in the stabilization plan.

The [Fluxen and Fluxen Studio roadmap](fluxen-studio-roadmap.md) connects engine
work to editable shots, the Studio redesign, tracking and camera reconstruction.

## Correctness scope for 0.1.2

The current library work covers graph output retention, RGBA8 intermediate precision, typed
session failures, named temporal nodes, per-frame media metadata, timestamped output, scientific
calibration and tracking. The [public guide](public-api.md) describes the supported inputs,
including cache v5 compatibility and the 32-byte Levels uniform. The
[numerical register](numerical-validation.md) records the scope of validation per operation.

Upgrade readers before sharing new frame caches. Fluxen 0.1.2 can still read v4 caches and
writes v5 to preserve color metadata per frame. Rebuild saved 36-byte Levels parameter blocks
with `Levels::parameters()` to use the 32-byte layout.

Before expanding production claims, exercise the same cases across additional GPU families,
qualify individual codec and container combinations, and establish repeatable hosted checks for
minimal, default and optional feature builds. Explicit mixed calibration units require caller
normalization. Broader precision, native provider interop and the long-term facade migration
remain separate work.

## Autonomous roadmap 1–6 progress

The first production slice for EXR metadata, flat-layout policy, HDR shader output, bounded wgpu
processing sessions, and the reproducible benchmark harness is implemented and verified. Native
multipart/deep EXR transport and packet-level VFR encoding are now implemented behind the public
facade. The supported EXR matrix includes flat/deep scanline and one-level tiled parts with
half/float channels and portable metadata.

The 0.1 readiness/performance pass converted scientific Euclidean distance to exact O(P) CPU work,
reduced nine-source unordered Panorama registration about 15.8x through per-source GPU feature
reuse, and reduced default-budget full-HD Object Marker latency about 6x with tile-local component
propagation and parallel status checks. `make ci` and strict-GPU workspace tests passed in this validation.
The [Fluxen package](https://crates.io/crates/fluxen) and its sibling crates are available on
crates.io. Hosted CI remains an open gate.

This roadmap describes the implementation path from the current GPU video library to a
reusable engine for professional ImageJ/Nuke-like applications. Fluxen remains an engine
and library, not a GUI application or a scene-based game engine.

Every phase must produce a runnable artifact, focused tests, and a measurable contract. A phase
is not complete because its types compile; GPU work requires executable validation, and a
performance claim requires a benchmark or instrumentation evidence.

## Product boundary

Fluxen owns:

- backend-neutral resources, graphs, scheduling, and effect contracts;
- 2D images, frame sequences, temporal history, masks, fields, volumes, and LUTs;
- GPU algorithms, CPU references, color management, and deterministic graph execution;
- streaming IO adapters and a headless CLI;
- extension points for Rust effects and portable shader effects.

Fluxen does not own in the initial product:

- windows, widgets, node editors, or application state management;
- cameras, meshes, materials, G-buffers, or a game-engine renderer;
- a general-purpose computer-vision framework or model zoo; scientific imaging support is
  intentionally limited to graph-integrated preprocessing, inference, segmentation, and
  measurement workflows;
- a proprietary plugin ABI before the graph and resource contracts stabilize.

The eventual professional application can be built above Fluxen:

```text
GUI / batch service / CLI
            |
document + node graph + parameters + undo/redo
            |
Fluxen execution engine
            |
RenderGraph -> RenderPlan -> Executor<Backend>
            |
wgpu / future Metal / future CPU / future WASM
```

## Working rules

1. Public application code depends only on `fluxen`.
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
preserving the application-facing `fluxen` facade.

### Multifocus foundation

The graph supports multiscale GPU focus fusion for arbitrary-size stacks of same-size, pre-aligned
RGBA8 frames. The complete registered operation is now available through
`fluxen::graph::MultifocusNode` and `RenderGraph::attach`. The node accepts owned `ImageBuffer`
frames plus typed settings; attachment synchronously estimates transforms/crop on CPU, then adds
uploads, native GPU affine warps, six-level focus fusion, and optional contrast/sharpen passes. It
does not submit GPU work. Keep `FocusStack` as the lower-level primitive for callers with
pre-aligned graph textures. The public example now attaches one node instead of manually composing
the algorithm stages.

The CPU estimator uses a phase-correlation translation seed with score/ambiguity gates and preserves
the exhaustive search as fallback. On the supplied 15-frame fixture, release 14-pair batch latency
improved from 1.213s median / 1.239s p95 to 0.634s / 0.635s on eight workers (about 1.9x); uncertain
first-pair registration uses the unchanged exhaustive fallback. The earlier 40s measurement was a
sequential debug run. A GPU similarity search remains a promising experiment, but its runtime
transforms determine tight crop extents before plan compilation. It needs either a fixed output
canvas or an explicit staged-control/replan contract; do not represent it as a one-plan GPU node
without resolving that dependency.

The measured example builds 291 passes in one submission; 122 logical allocation slots and 92 peak
live resources are planner evidence, not physical VRAM measurements. Current output passes the
independent native CPU oracle (max channel error 5), edge-support 0.920, closure 1.747px, and
detail-energy +80.1% gates. Strict GPU tests and `make examples-quality` pass. This estimator is not
ITK parity and cannot remove parallax or subject motion. The public contract is documented in `docs/public-api.md`; runnable behavior is covered by the
Multifocus example and its verifier.

The same node is available in the `mforge` filtergraph and TUI. The CLI accepts ordered external
`still:` inputs, borrows retained CPU pixels for registration, binds their imported textures to
`MultifocusNode`, and executes the composed graph
through `GraphSession` without adding static duplicate uploads. The output composes with downstream
nodes; registration still requires CPU source pixels, so moving inputs and upstream graph outputs
are not accepted as Multifocus inputs. Required-Metal CLI and facade contracts plus the 15-image
example pass. The release CLI meets the full-path OpenCV threshold on the 15-capture JPEG fixture
on Apple M1 Pro with Metal. The measured paired ratio was 0.954 across 31 pairs. See the
[benchmark contract](../benchmarks/README.md#fifteen-capture-multifocus-versus-opencv).

### Semantic graph-node APIs

The semantic nodes for Object Marker, Multifocus, and Panorama use the same
`GraphNode`/`RenderGraph::attach` model. Object Marker uses `ObjectMarkerNode::new(input)` or
`ObjectMarkerNode::with_config(input, config)` and returns graph-local label/status and optional
contour resources. Readback and ring decoding remain explicit through `GraphSession`. Multifocus
accepts owned RGBA8 images and performs CPU registration/crop preparation before declaring GPU
warps and fusion. Panorama accepts graph-local textures in arbitrary order and registers all pairs
on GPU. Each capability's accepted inputs, failure results, and non-goals are documented in
`docs/public-api.md` and its verification report.

Object Marker also exposes `ObjectMarkerComponentSolver::ResidentTiled` as an explicit opt-in for
8-connected CCL. It uses fixed 16×16 tiles and full-frame O(P) resources; `Synchronous` remains an
explicit compatibility option; `PointerJumping` is the default and its configured initial component
chunk is 32 rounds. Release parity and latency measurements justify the default and the tiled opt-in
on tested workloads, but do not establish a cross-device speed or physical-memory guarantee. The
public API also provides capacity-one paged watershed and complete OOC GraphSession routes. Paged
mode retains O(P) upstream/readback/label payloads; OOC quotas bound accounted logical payload, not
physical process/device memory or disk reservation. Every route remains constrained by checked
index domains, descriptor limits, page constraints, adapter capabilities, and caller quotas. See
`docs/public-api.md` for the route-specific envelope and typed preflight behavior.

### Panorama foundation (superseded by the unordered implementation)

The original adjacent-capture description and seven-input fixture are historical. The current
`PanoramaNode` performs unordered all-pairs registration, GPU pose solving, redundant-edge checks,
and weighted accumulation for arbitrary runtime source counts in one graph submission. Its
acceptance fixture contains nine shuffled 512×512 crops and checks every caller-order placement,
output pixels, exclusive markers, and all six joins. Inputs must be same-size RGBA8 images with
power-of-two dimensions of at least 8×8, a connected overlap graph, distinct translation matches,
and at least 30% common area for accepted pairs. The caller supplies fixed canvas bounds; pair
registration is O(N²). Rotation, scale, perspective, general-photo SIFT/RANSAC, parallax handling,
exposure correction, Graph Cut, and multiband blending remain outside this slice. See `docs/public-api.md` and the runnable Panorama example for the supported contract and fixture.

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
including semantic metadata updates. Native GPU tiled execution is implemented for the bounded
wgpu/Metal execution contracts; ROI propagation, global reductions, broader
format conversion, and serialized metadata remain open.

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
model. FFmpeg fallback remains a preview/convenience path and is not the Fluxen EXR transport.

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

## Near-term track — Scientific imaging and graph-integrated ML

This is a parallel product track built on Phases 4–6, not a replacement for the temporal video
roadmap. Its purpose is to make Fluxen useful for microscopy, industrial inspection, and
scientific image analysis without turning the project into a general computer-vision framework.
The differentiator is one typed graph spanning GPU preprocessing, optional neural inference, GPU
postprocessing, and object measurements instead of separate OpenCV/scikit-image/inference/CPU
pipelines connected by ad-hoc copies.

### S1 — Segmentation foundations (P0)

Goal: make segmentation masks and object measurements first-class Fluxen data.

Deliverables:

- semantic `BinaryMask`, `ProbabilityMap`, and `LabelImage` types with explicit bit depth,
  connectivity, background label, and physical calibration;
- connected-components labeling with deterministic 2D connectivity and a 3D extension point;
- distance transform with pixel/voxel spacing-aware metrics;
- the existing morphology and bounded watershed contracts extended for mask/label workflows,
  reconstruction, configurable tie policy, and convergence reporting;
- a neutral `RegionTable`/measurement model with typed columns and stable object IDs;
- area, centroid, bounding box, perimeter, circularity, eccentricity, Feret diameter, and
  per-channel mean/min/max/std intensity measurements;
- CPU reference implementations and GPU plans where reductions and storage resources provide a
  measurable benefit;
- CSV export first, with Arrow/Parquet as a format milestone after the table schema stabilizes;
- an end-to-end public example: mask -> distance transform -> watershed -> components ->
  measurements -> CSV.

Exit criteria:

- tiled and untiled labeling produce equivalent canonical labels after deterministic relabeling;
- physical units are preserved in measurements and never inferred from pixel counts alone;
- region-table output is reproducible across CPU reference and GPU execution;
- the example verifier checks labels, object counts, measurements, and output schema rather than
  only checking that a file exists.

### S2 — ONNX inference node (P0)

Status: G0 neutral graph contracts and G1 segmented execution are complete. G2 now provides the
first real executable provider: optional ONNX Runtime CPU through explicit HostStaging. The adapter
loads a user-supplied runtime, performs `Session::run`, and returns typed host payloads through
`SegmentedExecutor::execute_host_staged`. A generated deterministic Add/Relu fixture proves both
direct inference and the full RenderGraph boundary. Runtime absence is a typed skip unless
`MOTIONFORGE_REQUIRE_ONNX=1` is set, in which case it is a failure. No device interop, I/O binding,
or zero-copy is claimed. Tensor ownership, explicit layout conversion, model hashing, provider
policy, runtime loading, typed errors, and transfer metrics are available through the
`fluxen::inference` facade namespace. S3 has the backend-neutral dataset/chunk contract
slice; S4 remains unchanged.

Goal: execute external ONNX models as optional nodes in the existing graph pipeline.

Design constraints:

- ONNX support is an optional feature and crate; the default library remains usable without an
  ONNX Runtime installation or provider-specific SDK;
- start with a correctness-first CPU/staging path using `ort`, explicit tensor conversion, and
  typed layouts (`NCHW`, `NHWC`, `CHW`, and `HWC` where applicable);
- model loading, input/output names, dynamic shapes, scalar types, normalization, channel order,
  and output selection are represented in a validated model-bound `OnnxModel::inference` contract;
- the inference node declares device placement and transfer boundaries in the graph instead of
  pretending that a `wgpu::Texture` can be passed directly to an arbitrary execution provider;
- provider-specific I/O binding is an optimization layer, not part of the neutral graph contract.

Implementation order:

1. CPU reference inference fixture and deterministic tensor-layout conversions; **complete**;
2. typed host-staging transfer from Fluxen resources to ONNX Runtime and back, with transfer
   metrics; **complete for the neutral segmented boundary and CPU provider**;
3. provider selection/capability reporting for CPU, CUDA, TensorRT, DirectML, CoreML, OpenVINO,
   and WebGPU where the installed `ort` build exposes them; **CPU and opt-in CoreML host staging
   are complete**;
4. provider-specific I/O binding for the first supported deployment target;
5. direct interop only after explicit ownership, synchronization, allocator, and failure contracts
   exist for a concrete backend pair.

Exit criteria:

- a U-Net-like segmentation fixture runs through preprocessing -> inference -> mask postprocessing;
- CPU/staging output is numerically checked against an independent ONNX reference;
- provider and transfer metrics are visible to callers;
- disabling the feature removes ONNX dependencies and leaves the rest of the workspace buildable;
- no public API exposes `ort` session or execution-provider types from the neutral facade.

CoreML is available only through `fluxen-onnx/coreml` and `fluxen/onnx-coreml`. It is
registered only for an explicit CoreML request after runtime capability discovery. Its input and
output boundary remains host-staged; CoreML acceleration must not be described as zero-copy.

### S3 — Scientific data engine (P1)

Status: the adapter-independent foundation and deliberately narrow real adapters are implemented.
`fluxen::dataset` exposes canonical `T,C,Z,Y,X` metadata, physical calibration, bounded chunk
geometry, deterministic row-major scheduling, residency/prefetch metrics, and an in-memory
reader/writer contract. `ome-tiff` and `ome-zarr` are opt-in facade features: the first supports
multi-IFD `uint16` grayscale OME-TIFF with `XYZCT` metadata, and the second supports a local
single-scale uncompressed `uint16` OME-NGFF 0.4/Zarr v2 directory. `OmeZarrDataset` adds metadata-only
open, one-chunk read/write, and bounded row-major processing with calibration preservation;
`examples/scientific_chunked` verifies the contract. Multi-scale, compressed, remote, label-aware,
and broad third-party interoperability remain explicit follow-ups.

Goal: process multidimensional datasets that do not fit in VRAM or host memory.

Remaining deliverables:

- OME-TIFF support beyond the current uncompressed U16 grayscale `XYZCT` subset, including
  BigTIFF, tiles, compression, and foreign metadata variants;
- OME-Zarr multiscale pyramids, labels, compressors/filters, broader NGFF metadata variants, and
  asynchronous remote/chunk-store access;
- `Volume` execution over chunked storage with bounded GPU residency and asynchronous prefetch;
- automatic tiling and stitching with overlap/halo policies;
- cross-tile label reconciliation and deterministic union-find/ID remapping for connected
  components and watershed;
- explicit voxel spacing, origin, affine calibration, and channel/time metadata;
- examples using a 16-bit microscopy fixture and an OME-Zarr pyramid, with output data kept small
  and reproducible.

Exit criteria:

- a dataset larger than the configured GPU budget is processed without allocating a full-frame
  GPU resource;
- tiled inference and postprocessing match a reference run within documented tolerances;
- labels crossing tile boundaries are merged without duplicate or disappearing objects;
- physical coordinates survive read -> process -> write round trips.

### S4 — Scientific workflows and validation (P1/P2)

Status: the first deterministic host-reference workflow layer is implemented under
`fluxen::scientific`. It provides calibrated 2D translation registration, one-to-one object
tracking, Dice/IoU/boundary-F1/Hausdorff metrics with explicit empty and spacing semantics, and
real 3D 6/18/26 connected components with calibrated volume measurements. The
`scientific-workflow` example verifies thresholding, segmentation metrics, tracking, registration,
and 3D measurements through JSON/CSV artifacts. It explicitly labels ONNX as an external staging
boundary rather than a graph node. A CPU Euclidean distance transform is implemented; its scalability optimization remains a follow-up roadmap item. GPU lowering,
affine/deformable registration, 3D morphology and watershed, deconvolution, surface extraction,
Arrow/Parquet, and Python bindings remain follow-up work.

Goal: turn the primitives into useful, benchmarked workflows rather than a list of algorithms.

Implementation order:

1. image registration for multichannel and time-lapse data;
2. object tracking over `LabelImage`/`RegionTable`, reusing temporal history and motion fields;
3. segmentation metrics: Dice, IoU, boundary F1, and Hausdorff variants;
4. 3D morphology, volumetric connected components, 3D watershed, spacing-aware distance
   transforms, and volume/surface measurements;
5. deconvolution and feature detection/matching as P2 extensions;
6. spatial measurements, Arrow/Parquet export, and Python/napari integration after the Rust API
   and schema are stable.

Reference and quality gates:

The operation-level numerical contract and evidence register is maintained in
[`docs/numerical-validation.md`](numerical-validation.md). Update it as scientific operators are
implemented or materially changed; entries distinguish specified tolerances from observed errors
and tested adapters from untested ones.

- every scientific operator has a deterministic fixture, boundary-condition tests, and a CPU
  reference before GPU optimization;
- representative outputs are checked against scikit-image, ITK, or an independent numerical
  implementation where semantics overlap;
- precision tolerance, connectivity, tie policy, physical spacing, and label canonicalization are
  part of each operator's contract;
- a benchmark measures end-to-end throughput, peak memory, transfer time, and numerical agreement
  for `16-bit microscopy -> preprocessing -> ONNX segmentation -> components -> measurements`;
- model weights and third-party datasets are never bundled unless their licenses explicitly permit
  redistribution.

The scientific track does not make any particular model architecture part of Fluxen. U-Net,
YOLO, Cellpose, and similar models are integration fixtures or user-supplied ONNX artifacts; model
licenses and training-data restrictions remain the responsibility of the distributor.

### S5–S9 — ONNX full-citizen execution slice

This slice makes ONNX a first-class graph operation while preserving the neutral-core boundary.
It is intentionally separate from the scientific algorithm roadmap: the same graph node can serve
microscopy, industrial inspection, and temporal video workflows.

#### S5 — First-class graph construction

Status: complete for model-bound graph construction. `OnnxModel::inference` provides a builder
that creates named graph outputs and an `ExternalInferencePass` through the public `fluxen`
facade. Applications do not assemble the internal pass vocabulary or import
`fluxen-gpu`/`fluxen-onnx` to describe a model. Host-staged execution remains explicit;
provider-native device execution and zero-copy are not implied.

Exit criteria:

- a facade-only integration test builds and validates an ONNX node;
- imported inputs and produced outputs have explicit ownership and descriptor contracts;
- no runtime or provider handle appears in the neutral graph API.

#### S6 — Reusable plans and session boundaries

Status: complete for static F32 tensors internally. The optional adapter keeps the
model/provider/placement/shape/ABI-keyed plan cache private to its runtime boundary and reports
plan reuse without exposing the cache container in the facade.
Shape validation and byte-size overflow are typed failures before the inference hot path.

Exit criteria:

- the same model and shape reuse a plan;
- changing model, provider, placement, shape, or adapter ABI changes the cache identity;
- runtime absence remains a typed, explicit skip unless strict mode is enabled.

#### S7 — Provider capability and feature boundary

Status: provider registration is implemented behind opt-in `coreml`, `cuda`, `tensorrt`, and
`webgpu` features. CPU remains the default. CoreML is executable as a host-staged provider when
the runtime advertises it; CUDA/TensorRT/WebGPU registration is compile-time available but still
requires provider-specific runtime validation on matching hardware.

Exit criteria:

- provider selection is reported per invocation;
- unavailable or disabled providers produce typed errors;
- enabling ONNX remains optional and does not add runtime/provider dependencies to the default
  build.

#### S8 — Physical zero-copy provider adapter

Status: intentionally open. The neutral `DeviceInterop` contract and preferred host-staging
fallback are complete, but Fluxen does not claim physical zero-copy. Completion requires one
real provider adapter with a shared allocation/allocator contract, exact device identity,
completion synchronization, lifetime leases, provider I/O binding, and an integration test that
counts zero host payload copies for both input and output. `wgpu` resource visibility or a provider
enum alone is not evidence of zero-copy.

Implementation order:

1. choose one concrete deployment pair and document its allocator and synchronization ABI;
2. implement provider-owned device bindings in a dedicated adapter crate;
3. add a matching backend interop bridge and asynchronous completion lease;
4. run the same model through staged and interop paths and compare outputs, copies, and lifetime
   behavior on real hardware;
5. keep host staging as the explicit fallback for unsupported adapters.

#### S9 — Production validation and provider expansion

Status: foundation complete; physical-provider validation remains open. The public example builds
the graph and records the selected policy without bundling model weights. The workspace quality
gate validates facade-only examples, typed error paths, feature-off builds, strict CPU ONNX
execution when a runtime is supplied, and the explicit no-zero-copy claim.

Remaining work is provider-specific, not more neutral abstraction: a real CUDA/TensorRT/WebGPU
provider benchmark, a physical zero-copy example, and end-to-end scientific segmentation with a
user-supplied model. No provider is marked production-ready until it has a matching hardware test,
copy-count evidence, numerical comparison, and a memory-lifetime stress test.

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
unchanged. Bounded semantic fusion, logical/resource-handle reuse, explainable allocation
reports, and numerical equivalence fixtures are implemented. Driver-level physical aliasing,
broader fusion coverage, and provider-native zero-copy remain open.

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

Goal: ship effects that demonstrate Fluxen's temporal advantage.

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
- an optional same-extent RGBA8 matte is a declared auxiliary graph resource; its alpha channel
  multiplies foreground alpha before the blend pass;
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
`fluxen-effects`/the public facade, while layer ordering, masks, visibility, and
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

Current CLI host progress: `mforge` now provides a terminal node canvas over the versioned graph
document, edits and runs unsaved graphs through `RenderGraph`/`GraphSession`, and previews the
selected graph output. The preview supports numbered PNG sequence and video ordinal navigation
and preserves a video's actual decoded frame index and presentation timestamp. On Unix, for one
self-contained local primary video with optional still inputs, the Viewer retains a sequential decoder and up to 64 MiB
of recently decoded pixel payload. Forward steps continue decoding from the cursor, and a backward
step can reuse a retained frame. Numbered sequences and graphs with multiple moving inputs still
decode from the beginning per request. Sequence PTS currently follows the preview's 25 fps
interpretation. The Viewer jumps to a requested ordinal, using verified, bounded keyframe replay
for eligible local, single-stream FFV1 Matroska sources. Other sources use sequential decoding.
Playback follows decoded timestamps and terminal rendering readiness. Still-image previews stay
on frame zero. The terminal image protocol can be selected explicitly. Exact repeated
still-PNG previews reuse bounded decoded-source and rendered-result
CPU caches; a bounded LRU retains selected standard 2D outputs across branches in one exact
graph/source namespace and hashes the exact input bytes. The Viewer can render eligible Exposure
and Sobel graphs at Half quality. In Full quality a mouse marquee requests an exact ROI. An
eligible single-input Exposure chain with at most one Sobel renders on a smaller graph texture,
while other supported graphs execute at full extent and read back the selected region. F5 and
headless renders use full resolution. A sanitized, versioned JSON render report can include
source dimensions and rate, adapter identity, measured host stages, and logical graph-session
submission, copy and byte counts. GPU kernel timings and physical VRAM counters remain unavailable.
Panorama is now available as an arbitrary-input filtergraph/TUI node for explicit still
capture sets. The CLI preserves caller label order, executes one graph/session submission, validates
the node's layout/status buffer before publishing a one-frame PNG sequence, and supports downstream
graph operations. TUI ports use stable indexed input IDs. Moving Panorama inputs remain unsupported.
The nine-capture CLI path is covered by a required-Metal media contract and decoded-pixel CPU
oracle. Static Lens Flare is also available in the filtergraph and TUI through the existing
`OpticalFlareNode`; its versioned scene snapshot survives graph save/load, and its typed inspector
edits sources, every element field, limits, ordering, and undo/redo. Required-Metal tests and the
example gate compare raw Lens Flare and Lens Flare→Sobel against CPU references. The optional
CLI bundle reduces cold static Lens Flare time on the tested Metal host. The nine-capture
Panorama release bundle meets the paired OpenCV threshold at a measured ratio of 0.947 over
31 pairs. The static one-Glow Lens Flare workload remains above the threshold against OpenCV
with in-process PNG output. Animated and multi-element Lens Flare scenes are outside that
measurement. Lens Flare
primary-source X/Y animation now uses two opt-in scalar slots on the existing pass and per-frame
GraphSession snapshots. The TUI edits these tracks through the existing stable-ID sidecar and
undo/redo model; the animated sequence example is checked against per-frame CPU references. Other
Lens Flare sources, element parameters, and procedural flicker remain static.

Object Marker is now editable as a typed terminal node in the TUI. Labels and optional contours map
independently, cannot connect to image-only inputs, and can be rendered from F5 to per-output
destinations without storing paths in the graph document. F5 collects destinations in map order,
validates artifact extensions and duplicate paths before GPU setup, and stages the group for
no-clobber publication. F6 drains submitted GPU work before canceling publication. The TUI currently
requires an all-still graph for typed artifacts. F5 and the headless runner can publish mapped PNG
images, labels, and contours from one session batch. Preview displays selected image branches.

`GraphSession` now accepts immutable per-frame parameter snapshots for explicitly registered scalar
`f32` slots on the standard wgpu texture path. Animatable Exposure is the first opt-in node. The
snapshot stays attached to its in-flight frame, does not rebuild the graph, and its slots survive
pointwise fusion. The CLI now exposes Exposure as a composable filter and supports versioned sidecar
and inline keyframes bound to stable document IDs. It evaluates presentation-time and exact
frame-index tracks against the submitted primary descriptor while reusing the compiled graph and
session. The TUI authors keyframes and evaluates them for the selected Viewer output at the decoded
frame index and PTS. Vector-valued slots and native Metal session snapshots remain unimplemented.

The `process`, `blend`, `multifocus`, and `panorama` convenience commands use the same validated
graph runner and staged destination publication as the existing compositing path.
The executable catalogue also includes multi-input `Blend`: the same graph syntax supports two
layers plus an optional differently sized RGBA8 alpha matte, and the TUI exposes its mode, opacity,
fit, offset, and three semantic input ports. `BlendMaskFit` provides native, contain, cover, and stretch
with centered bilinear alpha sampling on GPU. The shared runner executes it through `BlendNode` and
`GraphSession`; input payloads are checked against their own extents, and graph nodes define cross-input
extent constraints. Matte sampling is fused into the Blend pass, avoiding a full-resolution
intermediate texture. Secondary still-image broadcast is implemented with explicit `still:` source
bindings; a moving primary determines timing, frame count, and duration. Video/VFR alignment across
multiple moving inputs and secondary EOF behavior are implemented in the CLI: moving videos share
the primary's absolute PTS clock, while numbered sequences retain lockstep synchronization. Secondary
video inputs default to transparent clear outside their frame interval; explicit `clear`, `hold`,
`loop`, and `trim` policies are available through `--input-policy`. Clear/loop/trim require exact
source-end metadata. Default video and sequence output uses constant frame spacing. The generic
graph runner also supports explicit `--vfr` FFV1 Matroska output with exact millisecond primary PTS
and a validated end timestamp, including trim. Video renders can copy audio from the primary
or a named local source, mute audio, or mix named inputs into bounded PCM on the output timeline.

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

- `fluxen-cli`: batch video/image/volume processing;
- a headless render service for pipelines and automation;
- a Nuke-like compositor with node graph, viewer, timeline, and caching;
- an ImageJ-like analysis host with measurements, masks, ROIs, labels, and plugins.

The GUI host should consume the public facade and document APIs. It should not require
`fluxen-wgpu` types, direct wgpu handles, or internal graph structures except through an
explicit advanced integration layer.

The proposed system context, application subsystems, persistence, node packages, acquisition, and
measurement boundaries are described in the [Scientific Imaging Workbench architecture set](architecture/index.md).
That document set is an architecture proposal; its camera, package-management, desktop persistence,
and Python-runtime contracts are not implementation-completion claims.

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
