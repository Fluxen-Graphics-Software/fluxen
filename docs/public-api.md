# Public API guide

Applications depend on the `motionforge` crate only. Workspace crate names such as
`motionforge-algorithms` and `motionforge-wgpu` are implementation details and must not appear in
application, CLI, or example manifests.

The canonical imports are grouped by responsibility:

```rust
use motionforge::algorithms::GaussianBlur;
use motionforge::effects::GaussianBlurEffect;
use motionforge::graph::{Executor, RenderGraph};
use motionforge::prelude::{FrameDesc, TextureDesc, TextureUsage};
use motionforge::frame::{Frame, ImageBuffer};
```

Use the focused namespaces below when a pipeline grows beyond a small example:

- `prelude` — common graph, semantic descriptor, executor, and optional stream types;
- `algorithms` — reusable algorithm contracts, reference implementations, and graph builders;
- `algorithms::shaders` — checked-in WGSL sources for custom or backend-specific effects;
- `effects` — typed unary effect nodes and `ShaderEffect` used by graph nodes;
- `graph` — the canonical neutral graph, plan, executor, IDs, capabilities, optimization/lifetime contracts, allocation
  planning types, and typed
  external-inference declarations. `TensorDescriptor`, `HostTensorPayload`,
  `ExternalInferencePass`, segmented host-staged execution, provider policy, and the G0 interop
  contract are neutral graph vocabulary. The interop contract exposes opaque device/allocation
  identities, synchronization, leases, binding plans, lifetime inspection, and copy-count reports;
  it does not expose
  provider handles or claim physical zero-copy. `TraceBackend` and `TraceExternalExecutor` are deterministic
  testing adapter; the optional ONNX CPU adapter is exposed separately through `inference` and
  keeps `ort` private;
- `color` — profiles, transfer functions, professional color controls, and color effects;
- `io` — optional FFmpeg/video transport, EXR document models, and feature-gated OME-TIFF/
  OME-Zarr scientific dataset adapters;
- `wgpu` / `metal` — concrete backend construction;
- `testing` — deterministic trace backend for graph and effect contract tests.
- `frame` — media-independent CPU-owned buffers for callers that supply their own pixels.

## Spatial graph effects

Spatial image effects attach to `RenderGraph` with a graph-local input texture and a typed
operation config. The graph derives input format and extent from that texture; blur, Sobel, sharpen,
translation, bilinear warp, and projective warp preserve the input extent. For example:

```rust
use motionforge::algorithms::{AffineWarp, GaussianBlur};
use motionforge::graph::{AffineWarpNode, BlurNode, RenderGraph, SobelNode};
use motionforge::prelude::{Extent, TextureDesc, TextureUsage};

let mut graph = RenderGraph::new();
let input = graph.import_texture(TextureDesc::rgba8_2d(
    1920,
    1080,
    TextureUsage::SAMPLED | TextureUsage::COPY_DST,
))?;
let blurred = graph.attach(BlurNode::new(input, GaussianBlur::new(3, 1.2)?))?;
let edges = graph.attach(SobelNode::new(blurred))?;
let warped = graph.attach(AffineWarpNode::new(edges, AffineWarp::identity()))?;
```

Affine warp preserves the input extent by default. Set an explicit extent when the warp should crop
or change the output canvas:

```rust
let cropped = graph.attach(
    AffineWarpNode::new(input, transform).with_output_extent(Extent::new_2d(1280, 720)),
)?;
```

The explicit output extent changes only the declared output descriptor, workgroups, and warp
parameters; it does not add an intermediate image or a graph pass. Host-buffer references such as
`motionforge::algorithms::warp_rgba8_affine_to_extent` and CPU geometry such as `crop_rgba8` and
`resize_rgba8` remain direct algorithm calls and do not submit GPU work.

## Scientific distance images

`motionforge::scientific::distance_transform` returns a `DistanceImage2d` containing the image
extent, validated `[x, y]` spacing, and row-major distance values. Read pixels through `values()`;
use `into_values()` to move the existing allocation into an API that accepts a `Vec<f64>`.
Spacing retains the caller's units, and distances are reported in those same units.
The exact anisotropic Euclidean transform uses a separable O(P) CPU algorithm and preserves
positive infinity when the mask has no background pixels. The calculation is a host algorithm;
there is no implicit graph upload or GPU submission.

This is a pre-1.0 migration from `Vec<f64>`: use `distance.values()` instead of iterating the
returned value directly. `distance_transform_with_config` returns the same typed image.

## GPU focus stacking

`motionforge::algorithms::FocusStack` adds a multiscale focus-stack pipeline to an existing
`RenderGraph`. It accepts two or more D2 RGBA8 textures with matching extents. The graph converts
them to float, builds Gaussian pyramids, computes Laplacian bands, derives local focus weights,
accumulates the weighted bands, and reconstructs an RGBA8 result. All image processing passes run
through the selected graph executor; inputs are not read back between pyramid stages. Use
`motionforge::algorithms::focus_stack_rgba8` as a deterministic CPU reference for validation.
The output alpha channel is preserved from the first input frame.

The input textures must already be aligned and describe a static scene. `FocusStack` remains the
low-level fusion primitive for callers that already own graph-local textures.

For owned RGBA8 frames that need registration, crop, fusion, and post-processing, attach one
`motionforge::graph::MultifocusNode`:

```rust
use motionforge::graph::{MultifocusNode, RenderGraph};

let mut graph = RenderGraph::new();
let output = graph.attach(
    MultifocusNode::new(images)
        .with_maximum_iterations(200)
        .with_automatic_crop(true)
        .with_sharpness(1.0)
        .with_contrast_enhancement(false),
)?;
let output_texture = output.texture;
let output_extent = output.extent;
```

The defaults match these settings: 200 maximum similarity-refinement rounds, automatic common crop
with a 1.5% inward inset, six focus levels, sharpen amount 1.0, and contrast enhancement disabled.
`MultifocusOutput` includes the output texture and extent, inherited color metadata, crop origin,
safe crop scale, CPU proxy/registration/crop `preparation_duration`, and one cumulative
output-to-input transform with confidence, overlap, and actual iteration count for each source
frame. This duration excludes graph lowering and GPU execution; measure those separately through
the graph/session execution boundary. Invalid sharpness is rejected before CPU registration begins.
Inputs must share an extent and color metadata and use RGBA8.
Registration compares RGB luminance; alpha does not participate in transform estimation. No input
color conversion is performed, and the returned `color` value is metadata for the caller to
associate with the output texture.

Attachment performs CPU similarity registration and crop calculation synchronously so the output
extent is known before graph compilation. It then moves the source pixel buffers into graph uploads
and declares the affine warps, GPU focus fusion, sharpening, and optional percentile auto-levels.
Attachment does not submit GPU work; graph compilation and execution remain with `RenderGraph` and
its executor. The registration estimator is deterministic and bounded, but is not equivalent to an
ITK optimizer and does not correct parallax or moving subjects. The crop-aware warp maps output
coordinates to each source; `warp_rgba8_affine_to_extent` and `focus_stack_rgba8` remain independent
CPU references. The `examples/multifocus/` fixture exercises the complete 15-frame operation.

## GPU object marker autosplit

`motionforge::graph::ObjectMarkerNode` packages the existing graph-native binary-mask autosplit
stages behind `RenderGraph::attach`:

```rust
use motionforge::graph::{ObjectMarkerNode, RenderGraph};

let mut graph = RenderGraph::new();
let result = graph.attach(ObjectMarkerNode::new(foreground_mask))?;
let labels_and_status = result.labels_and_status;
let optional_contours = result.contours;
```

The input is a 2D RGBA8 mask. Defaults match the example: threshold 128 on encoded luminance,
elliptical opening with radius 1, peak radius 2, 256 iterations for component and watershed
propagation, and label-separated contour edge output enabled. `ObjectMarkerConfig` can select the
red channel instead of luminance and a rectangular opening instead of an ellipse, alongside the
existing threshold, radius, iteration, contour, and component-solver settings. The default
`ObjectMarkerComponentSolver::Synchronous` preserves the current finite-round intermediate labels.
The opt-in `PointerJumping` solver propagates neighbor minima with parent-pointer jumps; converged
labels match the canonical row-major components, but intermediate labels differ from synchronous
mode. In both modes, nonzero output status means the component budget was exhausted and labels must
not be consumed as complete. Invalid radius/budget values and
contour extents over
`MAX_GPU_OBJECT_CONTOUR_EDGE_PIXELS` (2,796,202 pixels) are rejected before graph mutation.

Component labeling (foreground and marker masks) and watershed propagation have independent
iteration settings, both defaulting to 256 and each validated in `1..=4096`. The component setting
is a finite-round cap. For `ObjectMarkerNode`, the watershed setting controls the initial chunk;
`GraphSession` checks the GPU status and repeats bounded chunks until propagation is stable. The
extent-derived universal round bound is `width * height`, so graph size stays bounded as image size
grows. Direct low-level `add_object_watershed_to_graph` calls retain finite-budget behavior. The former
`iteration_budget` field was replaced; migrate it to both new fields to preserve the previous
behavior, or tune them independently when the output status confirms convergence.

To try pointer jumping in the full example, run it with
`MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER=pointer-jump`. Its default example budget is 64 rounds;
override that with `MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS`. This mode is an opt-in
performance candidate and has no logarithmic worst-case round guarantee; exhaustion remains
observable through the existing status word.

The exact GPU distance transform always uses separable O(P) passes. Row and column batches reuse
one scratch buffer sized to fit the portable 128 MiB storage binding limit. The graph remains GPU
resident; explicit texture readback is still subject to the backend's maximum readback-buffer size.
Contour output has its separate extent cap above.

This node accepts a graph-local mask so callers can reuse graph resources and avoid an implicit
upload. The convenience is in declaring the established stage sequence as one typed `GraphNode`;
composition, execution, and readback still use `RenderGraph` and `GraphSession`. Existing callers of
individual `motionforge::algorithms` builders need no migration and can keep composing custom stages.

`labels_and_status` is a GPU buffer containing one `u32` per pixel and a trailing watershed status
word. The component-labeling status is consumed by later GPU stages; the final watershed status
must still be inspected by the caller after explicit `GraphSession` readback. Optional contour output
is only a graph buffer descriptor. Decoded host rings do not exist at attachment time: include both
the contour buffer range and labels/status buffer in explicit outputs, then call
`GpuObjectContourEdges::decode` after readback. Intermediate masks, distances, peaks, and labels stay
GPU-resident, with no implicit submission or readback. This is the deterministic synchronous
wavefront implementation, not OpenCV watershed parity; callers must treat a nonzero status as an
incomplete or failed segmentation. Low-level functions remain available under `motionforge::algorithms`.

## GPU translation panorama

Pass captures in any order and attach `PanoramaNode` to the existing graph:

```rust
let panorama = graph.attach(
    PanoramaNode::new(images)
        .canvas(PanoramaCanvas::new(Extent::new_2d(896, 896), (0, 0))?)
        .feather_width(48),
)?;
```

The node registers image pairs, validates their overlap with luminance and local high-pass
correlation, solves source poses using full-resolution content scores, and checks redundant matches.
A contradictory edge weaker than the solved path is discarded; an equally strong or stronger
contradiction returns a typed status. The node then accumulates weighted RGBA and geometric feather
weights through storage-buffer passes followed by one normalization pass. Every image contributes
alpha as well as color. All work is declared in one `RenderGraph`; attach performs no submission,
pixel readback, or host-side image processing. Source images are uploaded once by the caller and the
plan executes in one submission.

`PanoramaNodeOutput` contains the output texture, fixed extent/origin, `source_count`, and a storage
`layout` buffer. Read the layout only when host diagnostics or placements are needed, then call
`PanoramaReadback::decode_buffer(bytes, source_count)`. Its little-endian header contains a typed
status and u32 source/pair index, followed by signed canvas-relative x/y positions. Disconnected or
inconsistent registration returns a typed status; a canvas-bounds failure has no valid placement
list. Any runtime failure makes the output transparent rather than clipping silently.

The node accepts any runtime source count, subject to quadratic all-pairs work and the selected
backend's storage-binding and device-memory limits; it has no fixed four-image limit. Inputs must be
same-size RGBA8 images with power-of-two dimensions of at least 8×8. Their overlap graph must be
connected, with distinct integer phase-correlation matches and at least 30% common area for each
accepted pair. The caller supplies fixed canvas bounds because exact output bounds depend on
registration results. Storage buffers use at least WebGPU's guaranteed 128 MiB binding limit, while
actual adapters may expose lower limits.

The lower-level `PanoramaRegistration`, `PanoramaGridAlignment`, and `PanoramaStitch` operations
remain available for custom compositions and staged exact-union output. That staged path explicitly
reads registration controls and reuploads source images into a later graph. The semantic node is
translation-only; it does not provide SIFT/RANSAC, rotation, scale, perspective, exposure correction,
Graph Cut, multiband blending, parallax correction, or arbitrary real-photo robustness. All-pairs
registration costs O(N²) pair comparisons. See `examples/panorama/` and
`docs/audits/2026-10-29/panorama-unordered/` for the shuffled fixture and acceptance evidence.

The neutral allocation planner is available from both `motionforge::graph` and the facade root.
`RenderPlan::allocation_plan()` returns typed `AllocationResource`, `ResourceAllocation`, and
`AllocationSlot` records grouped by `AllocationClass`, with deterministic `AllocationSlotId`
values and `ResourceLifetime` intervals. The result is a backend-neutral scheduling contract: it
identifies compatible non-overlapping transient resources, but does not claim physical GPU memory
aliasing. Backends remain responsible for usage compatibility, synchronization, and ownership.

Allocation evidence has three distinct levels and must not be collapsed into one reuse counter:

- `AllocationReuseLevel::LogicalSlot` means that the neutral planner assigned compatible,
  non-overlapping resources to one logical transient slot.
- `AllocationReuseLevel::ResourceHandle` means that a concrete backend reused its own completed
  resource handle, either by applying a planned non-overlapping transient slot in one execution or
  by reusing a pooled `wgpu::Texture` or storage buffer from a completed execution.
- `AllocationReuseLevel::PhysicalMemory` means that the backend proved driver-managed memory
  aliasing. This is a stronger claim than handle reuse and requires backend-specific allocation,
  synchronization, and lifetime evidence.

`Executor::allocation_capabilities()` reports which backend capabilities are proven, and
`Executor::allocation_report()` returns the observed counts. `ReportValue::Unavailable` is used
when a metric is not supported or has not been observed, so an unavailable value is never
mistaken for an observed zero. For the current `WgpuBackend`:

- logical slot reuse is reported from the compiled neutral allocation plan;
- resource-handle reuse is available and includes planned transient texture-slot reuse for
  `WgpuBackend::execute_with_output_readbacks` plus completed texture and storage-buffer pool reuse;
- physical-memory aliasing is explicitly unavailable with
  `AllocationCapabilityUnavailable::Unsupported`, so physical-memory reuse is not reported.

`execute_with_output_readbacks` pins every requested texture through its same-submission copy. A
requested texture receives a unique handle even when its logical allocation slot is shared; other
transient textures in that slot can reuse one handle according to their non-overlapping lifetimes.
Unrequested transient textures may be overwritten by a later logical resource that shares their
slot. A late `begin_readback_for_submission` for such an ID returns the typed
`WgpuBackendError::TransientTextureAliased`; add every texture needed after submit to the output
request list to pin it. Pinned requested IDs remain valid for later readback. The ordinary delayed
readback path does not enable within-plan aliasing.

The wgpu backend therefore supports safe pooled handle reuse, not native driver-memory aliasing.
This API does not claim native heap/suballocation control or cross-API allocation import.

### Executable tile ABI

`RenderPlan::lower_tiles_with_border` is the graph-first tile lowering API. It returns a validated
`TileExecutionPlan` with deterministic pass-major/row-major `TileDispatch` records. A dispatch
contains the logical pass index, tile index, core ROI, source ROI and halo, image extent, border
policy, compatibility class, and workgroup dimensions. `TileExecutionPlan::validate` checks these
fields against the immutable render plan before execution.

`Executor::execute_tiles` is the advanced backend escape hatch for this ABI. It validates the
schedule, gives the backend the explicit tile dispatches, and submits only if the backend accepts
the tile-coordinate contract. `TraceBackend` records one `EncodeTileDispatch` event per dispatch
and is useful for deterministic graph tests. The neutral ABI has two compatibility classes:
`Pointwise` and `HaloAware { halo }`. Shader identifiers use
`motionforge.tileable.halo<N>.<name>` for a declared neighborhood radius; the tile grid must
provide at least that halo.

The wgpu backend executes the current ABI for D2 `Rgba8` texture passes with one matching input
and output, `Clamp` borders, and one submission for the complete schedule. A registered pointwise
WGSL source receives the tile block at group 0 binding 2. The 48-byte block contains core and
source ROI origins/extents, image extent, and border policy. Built-in Gaussian horizontal and
vertical tile shaders use a 304-byte block that additionally carries the radius and packed blur
weights. The wgpu implementation covers the partial-tile pointwise path and the two-pass Gaussian
halo path; both have adapter-gated differential tests against independent CPU references.

Native Metal implements the same neutral ABI for registered MSL tile shaders through
`MetalBackend::register_tile_msl`. Metal binds ordinary pass parameters at buffer index 2 and a
stable 96-byte tile parameter block at buffer index 3. That block carries core/source ROIs, edge
padding, image extent, encoded border policy, required halo, and constant-border color. Metal
dispatches the declared core with the ABI workgroup size and keeps all tile dispatches in one
command buffer. The ABI encodes Clamp, Mirror, Wrap, Constant, and Transparent border policies;
the checked-in native tests currently validate Clamp pointwise and halo behavior.

Both backends require a dedicated tile-coordinate shader contract and never replay the ordinary
full-frame shader. Missing or incompatible sources, non-supported formats, unsupported pass
shapes, and unsupported border/feature combinations return typed errors. wgpu reports
`WgpuBackendError::UnsupportedTileExecution` with the rejected pass index and label; Metal
reports `MetalError::MissingTileShader` for an unregistered dedicated source and typed
`UnsupportedTileExecution` for an incompatible pass. The current native wgpu limits are D2/Rgba8,
Clamp borders, texture-only passes, no history or tensor-conversion steps, and no arbitrary
multi-input tile ABI.

### Semantic pointwise fusion

Pointwise shader fusion is an opt-in semantic optimization of the immutable render plan. The
neutral graph implementation associates a WGSL module with a typed `PointwiseSemantics` contract:

```rust
graph.register_pointwise_wgsl(
    ShaderId::new("studio.exposure"),
    exposure_wgsl,
    PointwiseSemantics::for_operation(PointwiseOperation::Exposure),
)?;
```

The registration contract is available through `motionforge::graph`, so custom semantic
registration does not require an implementation-crate dependency. The source remains the
ordinary execution source; fusion uses the typed semantic contract and never parses or
concatenates arbitrary WGSL.

The contract describes the operation, channel masks, alpha behavior, numeric domain, precision,
parameter-block size, auxiliary resources, side effects, and explicit barrier status. The source
is retained for normal execution; fusion does not inspect or concatenate arbitrary WGSL. The
supported semantic operation vocabulary is `Exposure`, `Gamma`, `Levels`, `ColorMatrix`, `Clamp`,
and `TransferFunction`. Built-in MotionForge pointwise shader identities have conservative
default semantics; custom shader identities need explicit registration.

`RenderPlan::validate_pointwise_fusion` is the rejection boundary. Two passes must be adjacent,
single-input/single-output compute passes connected by one intermediate texture, with matching
formats and workgroups, compatible channel flow, alpha behavior, numeric domain, precision, and
parameter sizes. Auxiliary resources, side effects, explicit barriers, uploads, buffer or mixed
passes, external inference, temporal/reduction operations, unknown semantics, and incompatible
resource metadata remain barriers. This conservative contract prevents an optimizer from
silently changing sampling, ordering, alpha, or color-domain behavior.

`RenderPlan::fuse_pointwise` generates a supported semantic WGSL module, preserves the operation
order and parameter blocks, replaces the compatible pass group with one compute pass, and records
a `FusionReport`. `TraceBackend` exposes the executable neutral proof as
`TraceEvent::EncodeFusedPointwise`, including generated shader identity and operation order.

The current wgpu evidence is intentionally narrower than the neutral API: real adapter tests
compare fused and unfused results for exposure-plus-gamma and execute the identity-LUT color-grade
case. This does not claim universal fusion for every semantic operation, format, precision,
custom WGSL module, or GPU adapter. Provider zero-copy, tile-coordinate execution, and unrelated
global/reduction operations are separate runtime concerns and are not implied by this API.

Use `RenderGraph` as the composition API for every pipeline shape. `RenderGraph::attach` accepts
any `GraphNode`, while `EffectChainNode` represents a reusable linear segment of unary effects:

```rust
let mut graph = RenderGraph::new();
let preprocessed = graph.attach(
    EffectChainNode::new(input)
        .with_effect(blur)
        .with_effect(color_grade),
)?;
let composited = graph.attach(BlendNode::new(preprocessed, overlay, blend))?;
let output = graph.attach(EffectChainNode::new(composited).with_effect(sharpen))?;
```

Graph construction records neutral resources and passes. `RenderPlan` is the immutable compiled
graph. `GraphSession` owns the wgpu runtime concerns for a graph: upload replacement, bounded
in-flight submissions, ordered asynchronous readback, and synchronous `process` convenience.
The texture session accepts packed 2D RGBA8, RGBA16Float, and RGBA32Float resources, so HDR
processing does not require a separate execution API.
`RenderGraph` is the sole composition API. `GraphSession` is the high-level wgpu execution
surface for uploads, bounded submissions, ordered readback, streaming, and temporal state.
`EffectChain` remains available under `motionforge::advanced` only as a reusable unary-effect
adapter; it is not a second composition or execution model.

The canonical plan inspection surface is `RenderPlan::steps()`. It preserves ordinary passes and
image/tensor conversions in one deterministic order through typed `PlanStep` and `StepId` values.
`passes()` remains a compatibility projection containing ordinary passes, while `segments()` and
`gpu_subplan()` preserve conversion steps for ordered executors. `Backend::execute_tensor_conversion`
receives the validated `TensorConversionExecution` ABI; `TraceBackend` records it as an executable
ordered event. The wgpu host-staged adapter now owns the concrete RGBA32Float readback and upload
boundary for `SegmentedExecutor`; unsupported formats and layouts return typed errors. No
conversion is silently skipped or reported as zero-copy.
Named `GraphInputs` and `GraphOutputs` store typed bindings in insertion order and reject empty or
duplicate names without relying on map iteration order. `OutputBinding::with_buffer_range` can bind
a validated byte range of a buffer output when a graph produces a compact result inside a larger
scratch allocation; range offsets and sizes must satisfy the buffer alignment contract.
`ExecutionReport` uses `ReportValue` so
an unavailable measurement is distinct from an observed zero. The neutral graph does not
manufacture runtime metrics before an executor has actually run.

Layer compositing is a graph operation because it consumes independent resources:

```rust
use motionforge::algorithms::{Blend, BlendMode};
use motionforge::graph::{BlendNode, GraphNode, RenderGraph};

let config = Blend::new(BlendMode::Screen, 0.75)?;
let output = BlendNode::new(background, foreground, config)
    .with_mask(mask)
    .attach(&mut graph)?;
```

ONNX follows the same graph rule: it is a multi-input/multi-output graph node, not an
`EffectNode` or an `InferenceEffect`.

Standard unary effects can also be attached directly to a graph when a host is already building
other graph operations. `UnaryNode` remains a migration adapter; direct built-in nodes are the
preferred surface:

```rust
use motionforge::algorithms::GaussianBlur;
use motionforge::effects::GaussianBlurEffect;
use motionforge::graph::{GraphNode, RenderGraph, UnaryNode};

let mut graph = RenderGraph::new();
let output = UnaryNode::new(input, GaussianBlurEffect::new(GaussianBlur::new(3, 1.2)?))
    .attach(&mut graph)?;
```

Grayscale RGBA8 morphology uses a direct graph node with an explicit typed operation. Binary
morphology remains a reference-only operation until its threshold semantics have a dedicated GPU
lowering; attempting to attach it returns a typed error instead of silently changing the result.

```rust
use motionforge::algorithms::{GrayscaleMorphologyConfig, MorphologyConfig, MorphologyOperation,
    MorphologyRadius};
use motionforge::graph::{GraphNode, MorphologyNode};

let config = MorphologyConfig::from(GrayscaleMorphologyConfig::new(MorphologyRadius::square(1)?));
let dilated = MorphologyNode::new(input, config, MorphologyOperation::Dilate)
    .attach(&mut graph)?;
```

Algorithm-backed motion, transform, temporal, and flare-tracking operations use named facade
nodes when their neutral implementation already exposes an attachable graph builder:

```rust
use motionforge::graph::{
    DenseOpticalFlowNode, FftNode, PhaseCorrelationNode, RenderGraph, RollingShutterNode,
    StabilizationNode, TemporalDenoiseNode,
};

let flow = graph.attach(DenseOpticalFlowNode::new(reference, current, 1920, 1080, 2)?)?;
let flow_texture = flow.texture;
let vector_semantics = flow.field;
let confidence_semantics = flow.confidence;
let shift_surface = graph.attach(PhaseCorrelationNode::new(reference, current, 1024, 1024)?)?;
let spectrum = graph.attach(FftNode::forward(float_image, 1024, 1024)?)?;
let corrected = graph.attach(RollingShutterNode::new(input, rolling_model))?;
let stabilized = graph.attach(StabilizationNode::new(corrected, stabilization))?;
let denoised = graph.attach(
    TemporalDenoiseNode::new(stabilized, denoise_config).with_history(history),
)?;
```

These nodes are facade adapters only: they delegate once to the existing algorithm/effect
builder, preserve its shader identity, resource formats, parameters, and workgroups, and never
submit GPU work while the graph is being assembled. `UnaryAlgorithmNode<O>` is available for a
custom unary operation that implements `UnaryGraphOperation`; multi-input and auxiliary-resource
operations keep named types so their resource topology remains visible.

`DenseOpticalFlowNode` returns `DenseOpticalFlowOutput`: a graph-local RGBA32Float texture and typed
field metadata. Its channels are `(dx, dy, confidence, 1.0)`. The vector maps a reference-frame
pixel to its location in the current frame, measured in source pixels per frame; confidence is
normalized to `[0, 1]`. Border and singular-window pixels contain `(0, 0, 0, 1)`. The texture stays
GPU-resident and can feed later graph nodes without conversion. This pre-1.0 return-type change
requires callers that previously used the node result as a `TextureId` to use `output.texture`;
other metadata is available through `output.field`, `output.confidence`, and `output.pixel_format`.

`FlareSourceExtractionNode` and `FlareVisibilityNode` expose the confidence-map and source-set
stages used by lens-flare tracking. GPU statistics and bounded watershed also have direct graph
nodes, but their buffer-shaped contracts remain explicit:

The pre-1.0 statistics node constructors no longer take an extent and pixel format already
declared by the input texture. Migrate `EqualizationNode::new(input, extent, format, config)` to
`EqualizationNode::new(input, config)`, `AutoLevelsNode::new(input, extent, format, config)` to
`AutoLevelsNode::new(input, config)`, and `HistogramNode::new(input, extent, format)` to
`HistogramNode::new(input)`. Remove the constructor-level `?`; descriptor and configuration errors
are returned by `RenderGraph::attach` as `StatisticsGraphError` before graph mutation.

```rust
use motionforge::graph::{AutoLevelsNode, EqualizationNode, HistogramNode, WatershedNode};
use motionforge::{AutoLevelsGpuConfig, EqualizationConfig, GpuWatershedConfig};

let equalized = graph.attach(EqualizationNode::new(input, EqualizationConfig))?;
let auto_levels = graph.attach(AutoLevelsNode::new(
    input,
    AutoLevelsGpuConfig::new(0.05, 0.95)?,
))?;
let histogram = graph.attach(HistogramNode::new(input))?;
let labels = graph.attach(WatershedNode::new(
    markers,
    foreground,
    GpuWatershedConfig::new(1920, 1080, 64)?,
))?;
```

The CPU lens-flare reference accepts any number of procedural elements. The current GPU shader
supports at most `algorithms::MAX_GPU_FLARE_ELEMENTS` (8); `OpticalFlareNode` returns
`motionforge::advanced::EffectError::TooManyFlareElements` before changing the graph when that
limit is exceeded. It never silently drops configured elements.

`EqualizationNode` returns the output image plus its histogram, partial-histogram, and LUT
buffers. `AutoLevelsNode` uses the same typed multi-stage graph contract, but builds a percentile
stretch LUT from the GPU brightness histogram; its percentile range is validated before graph
mutation and its output is an RGBA8 texture. `HistogramNode` returns its two storage buffers
rather than hiding them behind a texture ID. `WatershedNode` reuses the caller-owned marker buffer in place and returns its bounded budget
and tie policy with the label buffer. It does not expose a convergence report: the checked-in
wavefront shader has no convergence reduction stage, so callers must not interpret the iteration
budget as convergence. These nodes declare and validate neutral GPU work; execution still depends
on an executor that supports the corresponding storage/mixed passes. CPU statistics and scientific
analysis remain separate reference contracts, not disguised GPU nodes.

`EffectChainNode` is a public graph-level adapter for a linear effect chain; it avoids exposing
`EffectChain::build` as the required application composition mechanism.

For a graph that should be executed repeatedly, include an upload pass and use `GraphSession`:

```rust,no_run
let mut session = motionforge::GraphSession::new(graph, input, output, 3)?;
session.submit_borrowed(frame_descriptor, &pixels)?;
let processed = session.finish()?.remove(0);
# Ok::<(), motionforge::ProcessingSessionError>(())
```

The session compiles and applies safe plan optimization automatically. The ordinary constructors
are texture-only and reject external-provider passes rather than staging them implicitly. For the
bounded host-staged contract, use `GraphSession::new_host_staged` and
`GraphSession::process_host_staged`: it accepts one 2D RGBA32Float graph with static contiguous
F32/NHWC host tensors, requires an explicit final `ImageToTensor` conversion, and returns the
processed frame together with `SegmentedExecutionReport`. The method uses the same backend for
the GPU prefix and suffix and reports the required host copies; it does not claim zero-copy.
`process_frames` keeps bounded overlap and ordered results for the texture-only path, while
`process_stream` forwards completed frames incrementally to the sink.

Temporal graphs use the bounded session constructor. The first runtime slice intentionally allows
one in-flight frame and one history frame so GPU history publication cannot race a later frame:

```rust,ignore
let mut session = motionforge::GraphSession::new_temporal(
    graph,
    input,
    output,
    1,
    Some(1.0 / 30.0),
    0.0001,
    motionforge::TemporalRequirements::new(
        1,
        0,
        0,
        motionforge::DiscontinuityPolicy::ResetHistory,
    ),
)?;
let result = session.process(frame_descriptor, pixels)?;
assert!(result.temporal.is_some());
```

The first or reset frame uses a GPU `SeedFromInput` copy. The output-to-history copy is submitted
with the frame, but its slot is not published until submission completion. Lookahead, latency,
and multi-frame history are not part of this constructor; host-staged tensor/ONNX execution has
the separate bounded constructor described above.

The old flat `motionforge::{Type, ...}` paths remain available while the project is pre-1.0.
New code should use `graph`, `effects`, and `prelude`; `gpu` is a transitional alias for older
advanced integrations. `RenderGraph` is the sole composition API and `GraphSession` is the
high-level execution/session API.

The optional `onnx` feature exposes model-bound inference through `motionforge::inference`.
The normal graph path starts from the loaded model and returns named graph tensors:

```rust
use motionforge::graph::{RenderGraph, TensorDescriptor, TensorMemory, TensorResource, TensorShape};
use motionforge::inference::{OnnxModel, ProviderKind, ProviderPolicy, RuntimeConfig};

let model = OnnxModel::load("segmentation.onnx", RuntimeConfig::default())?;
let descriptor = TensorDescriptor {
    scalar: motionforge::ScalarType::F32,
    shape: TensorShape::Static(vec![1, 1, 512, 512]),
    layout: motionforge::TensorLayout::NCHW,
    strides: vec![1_048_576, 1_048_576, 2_048, 4],
    alignment: 16,
    memory: TensorMemory::Host,
};
let mut graph = RenderGraph::new();
let mut input = TensorResource::new("image", descriptor.clone());
input.external = true;
let input = graph.import_tensor(input)?;
let outputs = model
    .inference()
    .input("image", input)
    .output("mask", descriptor)
    .provider(ProviderPolicy::preferred(vec![ProviderKind::Cuda, ProviderKind::Cpu]))
    .attach(&mut graph)?;
let mask = outputs.tensor("mask")?;
let plan = graph.finish()?;
```

`OnnxModel::run("input", &tensor)` is the convenience path for single-input models. Generic
multi-input/multi-output models stay graph operations. Runtime sessions, plan caches, ABI labels,
staging payloads, and concrete executors are implementation details and are not part of the
normal facade API.

The executable CPU provider path is feature-gated and host-staged: a backend-aware segmented
executor submits the GPU prefix, reads a validated RGBA32Float/NHWC/F32 tensor, invokes ONNX
Runtime's CPU session, uploads the returned payload, and submits the GPU suffix. The adapter
reports provider selection, fallback, inference timing, and input/output transfer bytes through
its typed inference report; the segmented executor reports submissions, provider invocations, and
host copy bytes. This path requires an externally supplied ONNX Runtime dynamic library through
`MOTIONFORGE_ONNX_RUNTIME` or runtime discovery. The repository Nix development shell provides
`pkgs.onnxruntime` and exports a discovered `libonnxruntime*` shared library through that variable
without hardcoding a platform-specific filename. Tests skip with an explicit reason when the
runtime or GPU is unavailable, unless `MOTIONFORGE_REQUIRE_ONNX=1` or
`MOTIONFORGE_REQUIRE_GPU=1` makes that prerequisite mandatory.

Low-level host-staged integrations can use `motionforge::inference::InferenceNode`,
`TensorBinding`, and `OnnxExternalExecutor` with `SegmentedExecutor`. The model-bound
`OnnxModel::inference()` builder remains the normal graph-construction API; these adapter types are
for hosts that explicitly own segmented execution and its synchronization boundary.

The optional CUDA zero-copy proof boundary is exposed as
`motionforge::inference::{CudaZeroCopyRuntime, CudaZeroCopyCertificate, CudaZeroCopyError}` and
is also available through `motionforge::graph` for graph/runtime integrations. Runtime discovery
is provider-specific and does not manufacture a CUDA device, load a missing provider, or import
wgpu allocations. Normal discovery returns an explicit unavailable result when the CUDA provider
runtime is absent; `MOTIONFORGE_REQUIRE_ZERO_COPY=1` turns that result into a typed failure.
`CudaZeroCopyCertificate` can be issued only after an adapter supplies matching CUDA device and
allocation identities, provider I/O-binding capabilities, shared leases, backend/provider CUDA
event completion, and a zero-host-copy report. The certificate is not evidence that the current
wgpu host-staged path is zero-copy: that path deliberately reports its readback/upload copies.
The checked-in CUDA contract test uses synthetic capability values to validate rejection and error
propagation; real CUDA provider/device execution is an environmental prerequisite and is not
claimed by the default build.

### ONNX migration before 0.1

The old adapter-shaped ONNX API is no longer part of the normal `motionforge` facade. Migrate
callers as follows:

- `InferenceNode::new(...).add_to_graph(...)` becomes
  `model.inference().input(...).output(...).attach(&mut graph)`;
- manual `ModelDescriptor` and `TensorBinding` construction becomes model-bound builder input and
  output declarations;
- single-input direct execution becomes `model.run("input", &tensor)`;
- runtime plans, caches, ABI values, and staging executors are no longer application concerns.

The model-bound builder is also the atomic graph boundary: invalid input or output declarations
are rejected before graph resources are committed.

`onnx-coreml` is a separate opt-in feature: it registers ONNX Runtime's CoreML execution
provider only for an explicit CoreML request after runtime capability discovery. CoreML remains
host-staged with one input and one output copy; it is hardware-accelerated provider selection,
not device interop or zero-copy.

### HSL object selection

`motionforge::algorithms::HslThreshold` declares a graph compute pass producing an opaque binary RGBA8 mask. Hue ranges use degrees and can wrap across zero; saturation and lightness use normalized inclusive ranges. Selection uses floating-point HSL from encoded RGB and does not guarantee OpenCV integer rounding parity. The graph remains responsible for execution; `examples/object_marker` demonstrates the mask. This operation alone does not extract objects or perform autosplit.

`motionforge::algorithms::GaussianAdaptiveThreshold` adds an inverted local Gaussian threshold pass with clamp borders, a radius of 1–15 and an offset in 8-bit luminance units. It computes floating-point luminance and weights; OpenCV rounding equivalence is not asserted. The direct 2D kernel has work proportional to the neighborhood area and has not been benchmarked.

`BinaryMorphologyConfig::add_elliptical_to_graph` lowers binary morphology with rounded elliptical row extents and supports primitive, opening, closing, gradient, top-hat, and black-hat transforms. It uses the existing border, channel, and alpha policies.

With the `scientific` feature, `motionforge::scientific::fill_holes` fills host masks using four-connected exterior background. `object_contours` extracts eight-connected external polygons in pixel-center coordinates, omits nested contours, simplifies them and filters polygons below three square pixels. GPU-produced masks require explicit readback and conversion to `BinaryMask`. Vertex parity with AS/OpenCV is not guaranteed.

GPU object segmentation primitives are available in `motionforge::algorithms` as graph builders:
`add_object_distance_to_graph`, `add_object_peaks_to_graph`, `add_object_components_to_graph`,
`add_object_marker_fallback_to_graph`, `add_object_watershed_to_graph`,
`add_object_watershed_to_graph_until_converged`, and
`add_object_fill_holes_to_graph`. Their work stays in the supplied `RenderGraph`. Distance is
exact Euclidean in floating-point precision rather than OpenCV's mask-5 approximation; its alpha
channel carries the foreground mask. The peak stage uses Gaussian sigma 1 and elliptical local
maxima. Component propagation uses a caller-supplied finite iteration budget; the low-level
watershed builder does too, while the `ObjectMarkerNode` path continues bounded chunks through
`GraphSession`. Checked buffers expose convergence, and callers must reject nonzero statuses. A
failed hole-fill component check returns a black image plus a nonzero status, not a valid empty
result. The synchronous
four-connected watershed uses explicit boundaries and preserves foreground extent; it is not an
OpenCV queue-equivalent implementation. `examples/object_marker` demonstrates the graph and
checks its final result. The direct distance scans and quadratic-radius neighborhood, as well as
single-invocation convergence reductions, have not been benchmarked for production-scale images.
Runtime repeat chunks keep graph size independent of the full convergence bound; the matched
performance impact of status readbacks has not been measured. `add_object_contour_edges_to_graph` emits directed
pixel-cell boundary edges into a fixed-capacity GPU buffer, computes successor cycles, canonical
IDs, ranks, and lossless corner compaction on GPU, and supports up to
`MAX_GPU_OBJECT_CONTOUR_EDGE_PIXELS` (2,796,202) pixels under the current 128 MiB storage-binding
budget. Internal ping-pong records pack edge state into successor indices and use three `u32` words
per edge slot; the final two-word-per-slot wire format is unchanged. `add_object_label_contour_edges_to_graph` uses the same pipeline with a converged watershed
label buffer and returns separate rings for each foreground label. Include the contour buffer and
label buffer in one ordered graph output batch, then call
`GpuObjectContourEdges::decode(edge_words, Some(label_words))`. Binary masks use
`decode(edge_words, None)`. Decoding validates records and serializes GPU-computed geometry and
order, then computes signed integer area from the returned cell corners. It does not infer or repair
geometry. Both paths include hole rings and use cell-corner
coordinates; diagonal foreground cells remain separate rings. The old pixel-center external and
label polygon builders were removed. This pre-1.0 migration changes geometry and returns all rings
instead of only external polygons; callers must migrate to the new graph builders and update
expected winding/area semantics. OpenCV vertex parity and universal artifact freedom are not
claimed. The pre-0.1 `GpuObjectContourEdges.buffer` wire format changed from three to two `u32`
words per pixel-side slot; consumers that inspect or serialize this low-level buffer directly must
update their record stride. `GpuObjectContourEdges::decode` and `GpuContourRing` retain their
semantic contract. On the current adapter, the Object Marker full-HD examples complete at 377 ms
(sparse objects) and 570 ms (grid islands) with contours enabled; see the benchmark section for
readback sizes and measurement conditions. These local measurements are not real-time guarantees.

The low-level iterative component and watershed graph builders accept budgets of 1 through
`MAX_OBJECT_GRAPH_ITERATIONS` (4096); larger or zero values return
`ObjectThresholdError::InvalidIterationBudget` before adding passes. The high-level watershed node
uses that same bound for its initial chunk, then lets `GraphSession` repeat a fixed-size GPU chunk
until the status becomes terminal. This bounds graph construction while GPU execution time still
depends on mask topology and the number of propagation rounds.
`add_object_watershed_to_graph_until_converged` declares the same runtime continuation region for
custom graphs; automatic continuation requires `GraphSession`, while direct executor use runs the
declared initial and repeat chunks once and must inspect the status itself.
