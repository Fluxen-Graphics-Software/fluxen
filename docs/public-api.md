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
  resource handle, such as a pooled `wgpu::Texture` or storage buffer.
- `AllocationReuseLevel::PhysicalMemory` means that the backend proved driver-managed memory
  aliasing. This is a stronger claim than handle reuse and requires backend-specific allocation,
  synchronization, and lifetime evidence.

`Executor::allocation_capabilities()` reports which backend capabilities are proven, and
`Executor::allocation_report()` returns the observed counts. `ReportValue::Unavailable` is used
when a metric is not supported or has not been observed, so an unavailable value is never
mistaken for an observed zero. For the current `WgpuBackend`:

- logical slot reuse is reported from the compiled neutral allocation plan;
- resource-handle reuse is available and comes from completed transient texture and storage-buffer
  pool reuse across executions;
- physical-memory aliasing is explicitly unavailable with
  `AllocationCapabilityUnavailable::Unsupported`, so physical-memory reuse is not reported.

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

`FlareSourceExtractionNode` and `FlareVisibilityNode` expose the confidence-map and source-set
stages used by lens-flare tracking. GPU statistics and bounded watershed also have direct graph
nodes, but their buffer-shaped contracts remain explicit:

```rust
use motionforge::graph::{AutoLevelsNode, EqualizationNode, HistogramNode, WatershedNode};
use motionforge::{AutoLevelsGpuConfig, EqualizationConfig, GpuWatershedConfig};

let equalized = graph.attach(EqualizationNode::new(
    input,
    motionforge::Extent::new_2d(1920, 1080),
    motionforge::PixelFormat::Rgba8,
    EqualizationConfig,
)?)?;
let auto_levels = graph.attach(AutoLevelsNode::new(
    input,
    motionforge::Extent::new_2d(1920, 1080),
    motionforge::PixelFormat::Rgba8,
    AutoLevelsGpuConfig::new(0.05, 0.95)?,
)?)?;
let histogram = graph.attach(HistogramNode::new(
    input,
    motionforge::Extent::new_2d(1920, 1080),
    motionforge::PixelFormat::Rgba8,
)?)?;
let labels = graph.attach(WatershedNode::new(
    markers,
    foreground,
    GpuWatershedConfig::new(1920, 1080, 64)?,
))?;
```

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
`add_object_marker_fallback_to_graph`, `add_object_watershed_to_graph`, and
`add_object_fill_holes_to_graph`. Their work stays in the supplied `RenderGraph`. Distance is
exact Euclidean in floating-point precision rather than OpenCV's mask-5 approximation; its alpha
channel carries the foreground mask. The peak stage uses Gaussian sigma 1 and elliptical local
maxima. Component propagation and watershed use caller-supplied fixed iteration budgets; checked
buffers expose convergence and callers must reject nonzero statuses. A failed hole-fill component
check returns a black image plus a nonzero status, not a valid empty result. The synchronous
four-connected watershed uses explicit boundaries and preserves foreground extent; it is not an
OpenCV queue-equivalent implementation. `examples/object_marker` demonstrates the graph and
checks its final result. The direct distance scans and quadratic-radius neighborhood, as well as
single-invocation convergence reductions and graph-size growth with iteration budgets, have not
been benchmarked for production-scale images. `add_object_contour_edges_to_graph` emits directed
pixel-cell boundary edges into a fixed-capacity GPU buffer, computes successor cycles, canonical
IDs, ranks, signed integer areas, and lossless corner compaction on GPU, and supports up to
`MAX_GPU_OBJECT_CONTOUR_EDGE_PIXELS` (2,097,152) pixels under the current 128 MiB storage-binding
budget. `add_object_label_contour_edges_to_graph` uses the same pipeline with a converged watershed
label buffer and returns separate rings for each foreground label. Include the contour buffer and
label buffer in one ordered graph output batch, then call
`GpuObjectContourEdges::decode(edge_words, Some(label_words))`. Binary masks use
`decode(edge_words, None)`. Decoding validates records and serializes GPU-computed geometry and
order; it does not infer or repair geometry. Both paths include hole rings and use cell-corner
coordinates; diagonal foreground cells remain separate rings. The old pixel-center external and
label polygon builders were removed. This pre-1.0 migration changes geometry and returns all rings
instead of only external polygons; callers must migrate to the new graph builders and update
expected winding/area semantics. OpenCV vertex parity and universal artifact freedom are not
claimed. On the current adapter, a solid rectangle completed at 640x360 in about 81 ms with a
14,745,600-byte buffer and at 1920x1080 in about 502 ms with a 132,710,400-byte buffer. These
measurements demonstrate supported dimensions, not real-time throughput.

Iterative component and watershed stages accept budgets of 1 through
`MAX_OBJECT_GRAPH_ITERATIONS` (4096); larger or zero values return
`ObjectThresholdError::InvalidIterationBudget` before adding passes. This bound limits graph
construction, not GPU execution time or memory, and a status of zero is still required at output.
