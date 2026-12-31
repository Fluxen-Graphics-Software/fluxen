# Fluxen Target Architecture

Status: accepted design baseline. The current Rust code is an experimental prototype and may
be reorganized freely to match this document.

Fluxen is a backend-independent execution framework for temporal image and video
processing. Its first product is a fast 2D video CLI, but its core resource and execution model
must also support 3D textures, volumes, compute workloads, and future compositing operations.

Fluxen is not a general computer-vision framework and is not a 3D game post-processing
stack. It owns temporal processing semantics and a backend-neutral execution graph.

The `fluxen` package is the sole application-facing crate. The other workspace packages are
private implementation layers behind its re-exports; CLI code, examples, and downstream users do
not depend on those package names directly. The project is pre-1.0, so
the application-facing API may take breaking steps when they remove a compatibility layer or
produce a materially cleaner contract. Such changes require an audit, updated facade tests, and
an explicit migration note.

The facade's canonical public paths are grouped by responsibility: `prelude` for small common
graph imports, `algorithms` for reusable algorithm contracts and shader assets, `effects` for typed
unary effects, `graph` for neutral graph/executor contracts, `color` for color-management controls,
and feature-gated `io`, `wgpu`, and `metal` modules for media and concrete backends. `gpu` is
retained only as a transitional alias for older advanced integrations. `RenderGraph` is the sole
composition API and `GraphSession` is the high-level execution/session API.
The historical flat re-exports remain as a pre-1.0 compatibility layer; they are not the preferred
shape for new examples or applications.

## Host-side scene and animation inputs

The public algorithms namespace includes stateless frame sampling and
calibrated camera reconstruction. Callers own authored keys, observations
and temporal state. The library evaluates the requested frame and returns
parameter values or a pose for graph inputs. Scene geometry preparation
and CPU rasterization share an explicit camera and metric depth convention.
They use borrowed textures and caller-owned buffers. These contracts require
no GPU session or editor state. GPU work continues through RenderGraph.

Point review preserves the measured evidence separately from manual
corrections. Interval repair partitions frames around protected anchors,
checks the loader's fingerprints and returns a complete batch. The caller
controls cancellation, verifies that the result still belongs to the same
source and project revision and publishes the replacement in one edit.
Dense automatic tracking admits work before decoding. Its explicit spacing
policy governs detector packing and publication checks. The matcher and
frame traversal are shared across policies. Experimental coarse diagnostics
share validated buffer layouts and dispatch. Normalized scores and unsigned
integer moments have distinct kernels and readback contracts. The executor
owns submission. These probes leave production point selection on the CPU.
Camera bootstrap partitions
validated measured pairs into disjoint fit, ranking and confirmation groups.
The selector evaluates the chosen pose on confirmation data once. Editors
own approval of proposed fit IDs and exclusion of stale results.
Scene inspection uses the same card basis and projection convention as
rendering. Reprojection evaluates supplied poses without fitting them again.
The Viewer owns a separate inspection camera. Placing a card requires an
explicit graph edit using the proposed transform.

The animation module borrows validated scalar keys for repeated evaluation.
An edit consumes an immutable snapshot and returns a candidate key sequence
for each participating channel. The library bounds shared time and value
offsets and owns all segment evaluation and Bézier control constraints.
Hosts map channels to producer IDs, supply compatible parameter ranges,
check project storage limits and publish the complete edit in one transaction.
The Inspector, plot, preview and export can use the same sample at the
source frame after retiming.

For an authored orbit, the scene algorithms return a new camera preserving
the camera-space position of world zero. The caller decides whether to
commit the pose and owns history, selection and animation policy.

## Architectural principles

1. Core crates contain no wgpu, FFmpeg, window-system, or platform-specific types.
2. Logical resources are separate from backend-owned allocations.
3. Effects declare work in a backend-neutral graph; they do not submit commands.
4. Backend selection is static at the execution boundary: `Executor<B>` is monomorphized.
5. Dynamic dispatch is allowed for heterogeneous graph construction, never for per-pixel work.
6. The neutral API describes semantic operations, not every command in a particular GPU API.
7. Allocation, pooling, pipeline caching, synchronization, and submission belong to the backend
   runtime.
8. Every GPU algorithm has a small deterministic reference path or fixture for validation.
9. Temporal state is explicit, bounded, owned by the effect or processing session, and resettable.
10. 2D video is the first domain, not a special case that constrains the whole resource model.
11. `GraphSession` may select and cache an optimized execution plan automatically, but must
    invalidate it when effect configuration changes and must not reuse stateless plans for temporal
    chains. Batch APIs may keep stateless submissions in flight while preserving ordered results;
    synchronous single-frame APIs remain latency-oriented.

The shared numerical contract, oracle, tolerance, edge-case, and per-device evidence policy is
maintained in [`docs/numerical-validation.md`](numerical-validation.md). It distinguishes
mathematical/reference evidence from GPU execution evidence and does not imply coverage for
untested adapters.

The proposed scientific-imaging desktop host and its subsystem boundaries are documented in the
[Scientific Imaging Workbench architecture set](architecture/index.md). Those documents separate
application responsibilities (documents, undo, node packages, camera acquisition and ruler
calibration) from Fluxen graph and execution contracts. They do not claim that proposed host
features are implemented.

## Target workspace

The existing workspace may be renamed and split. The target package layout is:

```text
fluxen-core       semantic data model, formats, spatial descriptors, timestamps, errors
fluxen-graph      logical resources, passes, RenderGraph, RenderPlan, validation
fluxen-backend    Backend trait, Executor contract, capabilities, tickets, custom passes
fluxen-wgpu       stock wgpu backend, pools, shader/pipeline cache, async transfers
fluxen-metal      native macOS Metal backend and MSL escape hatch
fluxen-algorithms reusable GPU algorithms and WGSL, independent of the wgpu implementation
fluxen-effects    temporal effect nodes and advanced unary adapters
fluxen-io         FFmpeg and image/video transport adapters
fluxen-cli        CLI, configuration, backend selection, input/output orchestration
```

The first implementation may keep `fluxen-graph` and `fluxen-backend` in the current
`fluxen-gpu` package if splitting them would slow down the vertical slice. The dependency
direction is mandatory even if the physical crate split is postponed:

```text
core ← graph ← backend ← wgpu
  ↑      ↑       ↑
  └──── algorithms ────┐
  └──── effects ───────┤
  └──── io ────────────┘
```

`fluxen-core` must not depend on IO. The public facade may offer optional convenience
features, but the default core build must remain lightweight and backend-neutral.

Image-sequence transport accepts either an explicit `FrameRate` or `FrameRateSpec::Auto`. Auto
does not infer timing from frame numbers; it omits the explicit demuxer option and reports the
backend-resolved rate through `FrameStream::frame_rate()`. For variable-rate output, the staged
`FrameWriter` uses distinct millisecond starts and one image per frame. The streaming timed
FFV1 packet writer also accepts the explicit end of the last presentation interval.

Long-running consumers use a cloneable `CancellationToken` and a small `Progress` snapshot sent
to a caller-owned `ProgressReporter`. `FrameStream::next_envelope_controlled` checks cancellation
between decode operations and reports completed frame indices; it does not introduce a UI,
threading, or async-runtime dependency into the library.

Temporal host state uses generic bounded `FrameHistory<T>` storage. It evicts oldest entries at a
fixed capacity and increments a generation on `reset()`, making stream boundaries observable to
effects and hosts. The type intentionally does not own backend resources; GPU-resident history
will be represented by a graph/session contract once lifetime and synchronization rules are fixed.

## Spatial resource model

The core uses a general spatial descriptor without pretending that every operation is 3D:

```rust
pub struct Extent {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

pub enum ResourceDimension {
    D1,
    D2,
    D3,
}

pub struct TextureDesc {
    pub dimension: ResourceDimension,
    pub extent: Extent,
    pub format: PixelFormat,
    pub usage: TextureUsage,
    pub mip_levels: u32,
    pub array_layers: u32,
}
```

Video frames are semantic 2D inputs:

```rust
pub struct FrameDesc {
    pub image: TextureDesc,
    pub color: ColorMetadata,
    pub timestamp: Timestamp,
    pub index: u64,
}
```

They are not the only resource kind. Future 3D features can use the same graph with volume
textures, 3D views, storage buffers, and depth-aware operations. The first version does not
need a scene graph, camera system, mesh system, or game-engine material model.

Professional image hosts use `ImageDesc` for semantic metadata above `TextureDesc`. It records an
`ImageKind`, packed `ChannelRole` values, and color/alpha interpretation without taking ownership
of a backend allocation. `Roi` is an integer pixel-space region with explicit clipping, while
`TileShape` records the tile's neighborhood halo. These contracts are inputs to future tiled
scheduling; they do not imply that every effect must be tiled or that a backend must allocate
one resource per tile. `TextureDesc::byte_size` provides a checked packed-size estimate, and
`MemoryBudget` allows hosts to reject oversized descriptors before graph execution.
Graphs may opt into propagation with `create_image` or `import_image`; texture-only callers retain
the lightweight `None` metadata path. Backends consume the physical descriptor and may ignore
semantic metadata, while hosts and future graph optimizers can inspect it from `RenderPlan`.
The portable `EffectContext` also copies this semantic metadata across unary shader outputs while
upgrading only the physical usage flags needed for the new pass. Custom effects therefore remain
backend-neutral without forcing callers to manually rebuild descriptors for every node.

Before execution, hosts may call `RenderPlan::optimize_for` with the logical output they need.
The optimizer walks dependencies backwards, removes unrelated uploads/dispatches, and preserves
the original order of retained passes. `RenderPlan::cache_key` is a non-cryptographic cache
index over the complete plan and backend capability set; it is intentionally not a serialized
document identifier.

Temporal effects declare scheduling needs through `TemporalRequirements` rather than reaching into
the executor. The contract covers prior-frame history, future-frame lookahead, output latency, and
the response to discontinuities. The advanced `EffectChain` compatibility adapter combines
sequential effect requirements while recording their work into a caller-owned `RenderGraph`; it
takes the maximum storage window, sums latency, and chooses the strongest discontinuity policy to
give hosts a bounded allocation and buffering contract before execution begins. It does not own a
separate composition or execution path.

Spatial resampling progresses from integer translation through bilinear affine transforms to
`ProjectiveWarp`, which maps integer output pixel centers to input coordinates through a
row-major 3x3 homography. `ProjectiveWarp::new` and the host sampler validate the matrix.
Graph callers should use the checked constructor before attaching the warp.
CPU and WGSL return transparent black when the absolute per-pixel denominator is at most
`f32::EPSILON` (2⁻²³). This absolute cutoff applies to the supplied coefficients, so rescaling
a matrix can change which pixels pass the guard. Each out-of-bounds bilinear tap contributes zero.
The host bilinear translation, affine and projective samplers discard fully exterior footprints
before computing neighboring indices. A base index of −1 can still contribute through the
next tap. Bounds always refer to the source image, including when the output extent differs.

`ProjectiveWarp::from_quads` fits two clockwise sets of corresponding pixel centers in f64.
It composes the input square-to-quad matrix with the inverse output frame and normalizes at
the origin. It checks the stored f32 transform before returning it. The denominator is affine,
so a positive lower bound at the four raster corners excludes a pole inside the rectangle.
The result carries no extent. Refit if the output size changes. The existing node still samples
the whole image and preserves the input extent.

`PlanarFit` estimates a single homography on the host from 4 to 32 eligible observations.
It sorts by stable ID, evaluates every well-conditioned four-point subset and returns
bidirectional residuals for all observations. The unordered fit allows interior points.
It shares signed projective frame construction with the clockwise four-pin path.
The application owns observation selection and the minimum support for accepting motion.
Each call to `PlanarFit::warp` checks one sampling direction and extent using the same
raster checks as `from_quads`. Only the resulting `ProjectiveWarp` enters the graph.
The executor retains submission and resource ownership.

Stream continuity is tracked separately from pixel storage. `FrameTimeline` checks that the
decode index advances by exactly one and that timestamps follow the fixed or variable rate
contract. The index can advance from `u64::MAX - 1` to `u64::MAX`. No index can directly
follow `u64::MAX` without a gap. A reset starts a new generation. A `TimelineStream` reports
the same classification for packed frames. Its one-based progress count saturates at
`u64::MAX` independently of continuity.

Persistent GPU history is deliberately separate from transient frame slots. `GpuHistory` owns a
bounded ring of physical textures, tracks the newest slot and reset generation, and exposes only
descriptor/slot metadata through the facade. `WgpuBackend` records explicit copies between an
active frame resource and the ring, allowing future graph binding contracts to be added without
making transient pool lifetime or raw wgpu handles part of neutral effects.
Graphs declare a history input with `import_history_texture`; the resulting logical ID is listed
in `RenderPlan::history_textures` and cannot be written by a compute pass. The wgpu host binds a
`GpuHistory` snapshot to that ID before execution. This keeps history lifetime explicit at the
host/backend boundary while allowing ordinary shader `reads` to consume the newest slot.
`EffectChain::build_with_history` supplies that logical ID to temporal effects, and
`TemporalBlendEffect` is the reference implementation; the host still owns ring rotation,
first-frame policy, and timeline-driven reset orchestration.
`TemporalScheduler` centralizes the timeline-to-action policy so those host decisions remain
consistent across the CLI, render services, and future GUI hosts.
The wgpu-only `GpuTemporalSession` is the concrete host bridge: it owns the persistent ring and
coordinates bind/commit operations, while neutral effects still see only logical history IDs.

`TileGrid` enumerates regular tiles in row-major order and exposes both the output `core` ROI and
the in-bounds `source` ROI needed by a halo operation. Missing edge pixels are reported as explicit
padding; the operation chooses a `BorderPolicy` rather than the scheduler silently inventing one.
The deterministic `blur_rgba8_tiled` reference validates the contract by requiring a halo at least
as large as the blur radius and comparing tiled output with the full-frame clamp implementation.
The neutral `TilePassCompatibility` contract now distinguishes pointwise and declared halo-aware
passes. Native Metal consumes that contract through dedicated registered MSL tile kernels and
executes the core ROI with explicit tile uniforms. The wgpu backend supports registered pointwise
and two-pass Gaussian tile shaders for matching D2 RGBA8 textures with Clamp borders. Other tile
layouts require a separate backend contract and validation.

Color boundaries are explicit through `ColorConversion`. The conversion contract separates RGB
transfer functions from alpha interpretation: premultiplied input is unpremultiplied before
linear-light conversion, and output premultiplication is applied after encoding. The same
contract is available as a deterministic RGBA8 host reference and as a graph pass, where an
existing `ImageDesc` keeps its kind and channel roles while receiving the converted color/alpha
metadata. This prevents an effect chain from silently mixing encoded and linear values.

Layer compositing is modeled as one two-input graph operation with a typed `BlendMode`, validated
opacity, explicit alpha mode, and an optional RGBA8 alpha matte with its own fit.
Named color sources may have distinct upload sizes when an explicit affine warp
aligns their extents before each Blend. For mixed sizes the session traces
the selected plan once in execution order and then follows the connected
Blend layers back to their uploads. Only colors establish a connection
to the primary during the forward pass. The reverse pass includes the
full matte subtree, including nested Blends and unary transforms. The current RGBA8 blend node
operates on the channel representation supplied by its inputs; callers can place the existing
color-conversion node before it when linear-light equations are required. A metadata-aware blend
overload will enforce that policy at graph construction time. This keeps Photoshop-style layer
behavior reusable for CLI pipelines and future node hosts without adding one effect type for every
blend mode.

Logical resources use opaque IDs:

```rust
pub struct TextureId(u32);
pub struct BufferId(u32);
pub struct ViewId(u32);
pub struct PassId(u32);
```

The IDs are valid only in their graph/session. They are not handles to `wgpu::Texture` and do
not expose allocation or synchronization details.

## Graph and plan

### Scalar planes and materialized graph copies

Named AOVs are an ordered semantic set over ordinary graph texture resources; they are not
`ImageDesc.channels`, texture array layers, or a new executor resource. Native `R16Float` and
`R32Float` formats represent scalar samples without RGBA padding. Format support is distinct from
usage support: a backend may allow scalar upload, copy, and readback while rejecting storage
binding for a requested format. Such a request returns a typed capability error rather than
silently padding or dispatching through the CPU.

Selecting a named plane and merging disjoint plane sets are metadata/resource-reference operations
that preserve `TextureId`s and create no GPU resources, graph passes, dispatches, or pixel copies.
They may allocate host memory for owned plane metadata; selection returns a borrowed plane.
`NamedPlaneSet` requires at least one nonempty, exact-case unique name, binds every texture to one
graph, and accepts only scalar R16Float/R32Float 2D textures with one mip, one array layer, and a
shared extent. A requested
physical copy is a first-class `RenderGraph` pass with a distinct destination allocation; it participates in graph
dependency culling, resource lifetime/allocation accounting, execution reporting, and backend
lowering. Copy requires compatible format and extent and explicit copy usages. The planned phase-3
flat EXR adapter must use per-plane descriptors and a shared frame timestamp/index; it must not force
heterogeneous scalar inputs through the single-image `FrameDesc` contract or hide RGBA conversion.
Multipart, deep, integer, and mismatched-window channels remain explicitly unsupported for graph
execution until separately designed. Backend readback is a transfer boundary rather than a graph
pass: WGPU adds physical `COPY_SRC` for its public readback API, while Metal uses a native blit
without a logical copy-source usage. This preserves direct backend readback without granting
shader-storage or render usages to textures.

## Scientific dataset boundary

The scientific data track uses `fluxen-science` for adapter-independent dataset metadata and
chunk scheduling. `DatasetDesc` is a logical descriptor over canonical `T,C,Z,Y,X` axes and owns
neither a full-frame buffer nor a backend handle. `ChunkShape`, `ChunkCoord`, and `ChunkBounds`
describe clipped requests; `ChunkReader` and `ChunkWriter` are the only payload transport
contracts in this slice. The in-memory implementation exists for deterministic tests and does
not imply that production adapters are available.

`ChunkScheduler` is a bounded host policy. It emits row-major requests and records demand,
prefetch, cache, eviction, and peak-residency metrics. It may be replaced by an asynchronous
adapter later without changing dataset metadata or label semantics. The scheduler's residency
budget is a contract and must not be implemented by allocating a full dataset on the GPU.

Spatial overlap is represented separately from multidimensional chunk coordinates. Label tiles use
global 2D bounds and deterministic union-find reconciliation; canonical IDs are assigned by the
first global pixel coordinate, so tile arrival order cannot change object identity. Optional
`fluxen-io` OME adapters translate file metadata into these contracts rather than leaking
parser or storage types into the facade. The initial OME-TIFF subset is multi-IFD uncompressed
`uint16` grayscale with `XYZCT` OME-XML; its logical read chunk is one `Y,X` plane because TIFF
does not preserve `ChunkShape`. The initial OME-Zarr subset is one-scale, uncompressed C-order
little-endian `uint16` Zarr v2 with OME-NGFF 0.4 multiscales metadata and preserves its declared
chunk shape. `OmeZarrDataset` opens metadata without reading payloads, reads and writes one padded
chunk at a time, and offers deterministic row-major processing with a bounded one-payload
residency contract. The legacy full-frame convenience adapter remains separate. Compression,
pyramids, labels, remote stores, and broad third-party metadata support remain outside this
contract.

## Scientific workflow boundary

`fluxen-science` also owns the deterministic host-reference workflow contracts layered over
the S1 values. Segmentation metrics operate on same-extent binary masks: Dice and IoU score two
empty masks as `1.0` and exactly one empty mask as `0.0`; boundary F1 uses four-neighbour
foreground boundaries and an inclusive tolerance in physical units; Hausdorff is zero for two
empty sets and infinite when only one set is empty. These rules are public semantics, not an
implementation accident.

The first registration primitive is a bounded integer moving-to-reference translation search over
finite scalar images. It requires matching extents, units, and spacing, returns a physical
translation that includes both image origins, and resolves equal scores by shortest displacement
then row-major shift. It does not resample or claim affine/deformable registration.

Object tracking consumes matching `LabelImage`/`RegionTable` pairs and performs deterministic
one-to-one greedy association. Maximum-overlap association orders candidates by IoU, physical
centroid distance, stable track ID, and canonical labels. Births and deaths describe observed
adjacent-frame appearances/disappearances; tracks present in the final input frame remain open,
because the finite input provides no later frame from which to infer a death.

The first 3D contract is an owned binary volume with 6/18/26-connected components and calibrated
voxel-volume/centroid measurements. It deliberately does not imply 3D watershed, morphology,
distance transforms, deconvolution, surface extraction, or GPU volume execution. Those operators
need their own convergence, halo, and resource-residency contracts.

The neutral graph represents external inference through typed tensor resources and
`Pass::ExternalInference`. This vocabulary has no dependency on `ort`, CoreML, `wgpu`, or another
provider SDK. Host-staged lowering accepts only contiguous static `F32` tensors in host or
backend-staging memory. The separate G0 interop contract adds opaque device/allocation identity,
capability negotiation, synchronization tokens, leases, and binding reports; it may describe
shared-external tensor metadata but cannot execute it. A required request fails on any missing
proof, while a preferred request reports an explicit host-staging fallback. Symbolic shapes,
provider-owned memory, native handles, and physical zero-copy remain provider-specific lowerings.

[`RenderPlan::segments`](../crates/gpu/segmented.rs) splits ordinary passes at external
barriers. `SegmentedExecutor<B, E>` coordinates the backend and external provider.
`ExternalResourceLease` retains the bound tensor IDs during the provider call.
On success the executor records `StagingUpload`, retires the lease and continues.
On [provider failure](../crates/fluxen/tests/segmented_execution.rs) it retires the
lease and returns a partial report without submitting the remaining GPU work.

`execute_host_staged` accepts typed `HostTensorPayload` values directly. The CPU
ONNX adapter keeps `ort` private and returns host payloads from `Session::run`.
With `execute_host_staged_with_bridge`, the bridge prepares readback on the current
encoder before submission and polls for the bytes after completion. The
`StagingUpload` event marks the handoff of host results. For a tensor-to-image
conversion, the bridge encodes the upload on the next GPU segment. The executor
owns submission throughout. Plans without an external operation can use
`Executor::execute` for one ordinary submission.

Effects build a graph in two stages:

```text
EffectNode(s) → RenderGraph → validated RenderPlan → Executor<B>
```

`RenderGraph` owns logical resource declarations and pass dependencies. `RenderPlan` is an
immutable validated representation suitable for backend execution and inspection in tests.

### Decision on render plan storage

The builder owns each declared operation once. Its append-only schedule records a pass ID
or a conversion index. The declaration position supplies the step ID. Compilation orders
pass dependencies and conversion barriers together, then moves passes into execution order.
Initial upload vectors are trimmed to their payload length for session admission. Later
frame replacements retain their actual capacity.

The finished plan owns each operation once. Its ordered schedule contains stable step IDs
and private slots pointing to the pass or conversion array. Resolving a step borrows the
operation. The [public migration guide](public-api.md#borrowed-plan-steps) covers callers
of the earlier slice interface.

| View | Order and identity | Return type |
| --- | --- | --- |
| `passes()` | Executable ordinary passes only | `&[Pass]` |
| `pass_ids()` | Same positions as ordinary passes, including ID gaps after pruning | `&[PassId]` |
| `tensor_conversions()` | Surviving declarations in attachment order | `&[TensorConversionPass]` |
| `steps()` | Complete execution order including conversions | `PlanSteps<'_>` yielding `PlanStep<'_>` |

An alternative stores operations directly in ordered steps. It also removes duplicate uploads,
but ordinary passes separated by conversions cannot form a contiguous slice. Recovering the
other views would require filtering, separate indices or copies. Keeping the ordinary pass
slice supports reversed prefix searches and positional access without materializing another
list. The cost of the chosen design is maintaining valid positions across structural edits.

For example, declaring a copy before its source upload and pruning an unrelated pass can
leave pass IDs `[2, 0]` and step IDs `[2, 0, 3]`. The final conversion has no pass ID.
Use dense positions only inside the current plan. A pass ID or step ID retains graph provenance
and never doubles as an array offset. A conversion can execute before an earlier declaration,
so its position must refer back to the declaration independently of its execution position.

Pruning and subplan extraction compact owners in their original order and remap schedule
slots. Fusion updates pass positions after every group, before inspecting the next pair.
The schedule retains external barriers, parameter bindings and graph-local identities.
Slot positions stay out of cache keys. Taking or replacing an upload mutates only the
owning pass. Replacing an upload with the same length preserves the cache key.

Session accounting charges each upload once per owning plan, including spare capacity.
A selectable source and the reusable pool may hold separate allocations. These estimates
cover retained payloads. Cloning a plan or creating a subplan can still allocate storage.

### Neutral pass vocabulary

The initial neutral pass vocabulary is intentionally small:

- upload host data to a resource;
- compute pass;
- copy/resolve/readback;
- clear/fill;
- composite or raster pass when a real use case requires it;
- explicitly marked backend-native custom pass.
- typed external inference boundary with tensor inputs and outputs.

The resource model already permits D3 textures and the stock wgpu backend executes RGBA8,
RGBA16, RGBA16Float, and RGBA32Float D2/D3 compute resources with independent input/output
format-aware bind layouts and layered readback. Additional sampled inputs currently share the
primary input format. Portable effects still
use the 2D unary helper until a generalized spatial dispatch contract is introduced; this keeps
the first volume extension explicit rather than silently changing the video-effect API.

Each pass declares read/write access and resource views. The graph validates hazards and can
topologically order independent work. The backend may fuse, reorder, alias, or lower passes
when semantics permit.

Effects never call `submit`, wait for a GPU fence, or directly allocate a backend resource.

The graph-first public API owns composition in `RenderGraph`. `GraphNode` is the general
extension contract, while `EffectNode` remains the stateful unary-effect contract adapted by
graph helpers such as `EffectChainNode`. `RenderGraph::attach` records a configured node into the
neutral graph; it never dispatches or submits work. The immutable `RenderPlan` is the only input to
backend execution, so fusion, lifetime analysis, tile lowering, and external barriers can inspect
the complete graph before execution.

`RenderGraph` is the sole public composition model. `GraphSession` owns graph upload,
execution, readback, bounded submission ordering, streaming, batching, and temporal state for a
compiled graph. Backend-specific `Executor` APIs remain available under the advanced facade for
custom runtimes. No compatibility composition layer is retained: a linear effect chain is simply
a graph segment, and multi-input operations are explicit graph nodes.

Each session owns either a local executor or a single out-of-core Object Marker
worker. The worker manages its own backend. Its session exposes no local adapter
or idle pool, even after the caller receives the terminal result. Paged Object
Marker processing uses a local executor and retains its separate phase state.

A paged buffer stream owns the page size, a weak reference to the caller's
current page and the ordered terminal events. Each pending frame has its own
byte cursor and cancellation flag. A live page blocks the next delivery.
The last copy releases the GPU slot, while the unread completion still
occupies session capacity. Cancellation preserves that completion and marks
only frames that are still pending.

The optimized plan retains the selected texture IDs. A fused dispatch can discard an
intermediate write only if its sole reader is the next operation and the intermediate is
private to that pair. The check covers named outputs, additional readers, history, tensor
conversions and repeat regions. Eligible kernels reproduce clipping and quantization at each
original RGBA8 boundary. Per-frame parameter slots follow the fused operation offsets.

Synchronous processing starts with an empty queue. A busy call leaves the queue and the
caller's iterator untouched. Full-frame drains check output compatibility before polling.
Named batches keep the input descriptor. Owned image results use the selected output's
declared color metadata or inherit the input color for a plain texture.

Frame-oriented sessions may bind an ordered `GraphInputs` set of dynamic 2D textures. One
`GraphSessionInput` payload is submitted for each binding in that exact order, with one shared frame
descriptor. The host synchronizes source streams before submission; the session validates the full
batch before replacing any upload and keeps its existing bounded FIFO behavior.
`new_with_inputs` checks alignment across inputs, including the recognized Blend paths.
`new_with_independent_inputs` shares the same preparation and delegates coordinate mapping
to the graph. Every submitted payload still has to match its own declared texture.
The two constructors share the executor, resource accounting and retirement path.

Selected-output regional readback is also a `GraphSession` concern. The session validates named
source-pixel ROIs and the backend copies only those rectangles into bounded staging buffers; the
compiled graph still executes at full extent. A `TextureRegion` result carries the full source
descriptor and requested ROI so compact bytes cannot be mistaken for a complete texture. Graph-wide
ROI propagation and proxy rendering require separate contracts for dependencies, border halos, and
scale-sensitive operations.

Each new or materially changed application-facing behavior declares its primary integration
boundary. Processing that users should compose with other operations is represented by graph
inputs, outputs, dependencies, and resources in `RenderGraph` and the resulting `RenderPlan`.
`GraphSession` may manage execution, streaming, or lifecycle for that graph, but does not define a
second composition model. Builders, descriptors, configuration, results, errors, and utilities may
live in their domain facade namespaces as supporting APIs; external IO, provider, decoder, transport,
and custom-runtime adapters may remain outside graph composition when their behavior is not a
composable processing operation. The architecture decision states why such behavior is outside the
graph and defines ownership, copying, synchronization, lifetime, errors, and fallback as relevant.

Portable effect authors normally use the public `EffectNode` and `EffectContext` APIs. The
context exposes validated unary shader dispatch, typed-bytes parameters, and graph-local output
creation without requiring direct access to backend objects. `ShaderEffect` registers WGSL in the
neutral plan; the selected backend owns compilation and pipeline caching. Direct `RenderGraph`
construction is part of the public `fluxen::graph` namespace, including for multi-pass or
unusual graph effects. The advanced facade namespace remains for custom execution and backend/host
integrations that need a distinct runtime boundary. A `ShaderPass` can declare auxiliary sampled
resources for temporal history, masks, or
LUTs; the stock wgpu backend currently supports up to four additional D2 resources, and one D3
resource for a 2D-input LUT pass.

## Backend and execution model

The public backend contract is high-level and statically selected:

```rust
pub trait Backend {
    type Error: std::error::Error + Send + Sync + 'static;
    type Encoder;
    type Submission;

    fn begin_frame(&mut self, frame: &FrameDesc) -> Result<Self::Encoder, Self::Error>;
    fn execute_plan(
        &mut self,
        plan: &RenderPlan,
        encoder: &mut Self::Encoder,
    ) -> Result<(), Self::Error>;
    fn submit(&mut self, encoder: Self::Encoder) -> Result<Self::Submission, Self::Error>;
}
```

Backend-native texture, buffer, and pipeline types remain implementation details of the selected
backend. They can be exposed by an advanced backend-specific extension without widening the
neutral execution trait.

`Executor<B>` owns a concrete backend and provides session-level scheduling, frame submission,
resource lifetime, and completion handling. The stock wgpu backend assigns every encoder and
submission an explicit bounded frame slot, so independent frames may remain in flight concurrently;
readback tickets retain a lease on their owning slot until mapping completes rather than relying on
an implicit global texture map. The default backend limit is three slots and can be configured by
the application.
There is no `dyn Backend` in the hot execution path.

The trait must not mirror every wgpu operation. A backend is free to interpret the plan using
its own command model. Associated types remain available for backend-native integrations and
typed algorithms.

Backends also expose a lightweight `BackendCapabilities` value. It describes supported resource
dimensions, pixel formats, the maximum number of additional sampled resources, and whether
explicitly registered native shader sources are accepted. Hosts and algorithms can use this
query before selecting a format or binding shape. The trait provides a conservative default so
adding the query does not break existing third-party backend implementations.

`TraceBackend` is exposed through `fluxen::testing` for deterministic contract tests. It
records frame, pass, and submission boundaries without allocating a GPU resource. The native
Metal backend is an optional macOS implementation that validates the same executor contract through
`fluxen-metal-sys`, a narrow Objective-C++ C ABI bridge. Rust owns graph orchestration and
resource lifetimes while the bridge owns Metal objects. WGSL is translated to MSL through Naga by
default, while explicit native MSL registration remains an escape hatch for tuned kernels.

The observation filter operates on a single measured frame before fitting.
It is a CPU analysis input, independent of render passes. The codec owns
the v1 layout and validates results against the immutable original rows.
The optional interpreter executes one supplied module in a fresh instance.
The host owns package identity, authorization, graph reachability, frame
evidence, revocation and publication. No module can mutate a graph.

## Extension levels

### Portable effect

Implement an object-safe `EffectNode` that declares graph operations. This is the normal path
for temporal effects and CLI composition.

### Typed algorithm

Implement a generic algorithm API when specialization is useful:

```rust
pub fn blur<B: Backend>(
    ctx: &mut AlgorithmContext<'_, B>,
    input: TextureRef,
    output: TextureRef,
    settings: BlurSettings,
) -> Result<(), B::Error>;
```

This path is for algorithm authors and can use associated backend types without forcing every
effect or CLI command to be generic over an effect tuple.

### Native custom pass

An advanced user can add a backend-native pass through an explicitly non-portable API:

```rust
pub trait NativePass<B: Backend> {
    fn encode(
        &self,
        backend: &mut B,
        encoder: &mut B::Encoder,
    ) -> Result<(), B::Error>;
}
```

The stock wgpu backend may expose a wgpu-specific custom-pass adapter. This is an escape hatch,
not a requirement imposed on CPU or future backends.

The initial wgpu backend also supports registering custom compute WGSL by logical shader ID.
A texture-only `ComputePass` uses slots 0, 1 and 2 for the first sampled input, write-only
storage output and uniform buffer. Additional sampled inputs start at slot 3. The 2D
layout cache includes one to four RGBA8 reads with an R32Float write and one R32Float
read with an RGBA8 write. A custom shader declares the matching storage format.
The cache key includes input and output formats and the ordered extra dimensions.
Uniform payloads are
rounded to the device's 16-byte binding alignment. Replacing a source invalidates its cached
pipeline. Broader binding schemas and fully native pass recording remain explicit future
extensions rather than hidden conventions.

## Effect and temporal state

The CLI may compose heterogeneous effects:

```rust
Vec<Box<dyn EffectNode>>
```

This is host-side configuration, not a public composition API. The host records the selected
effects into one `RenderGraph` and executes its resulting plan. The dynamic call occurs while
building a plan; it is not in shader execution or per-pixel code.

An effect owns its state and can be reset between streams:

```rust
pub trait EffectNode {
    fn reset(&mut self);
    fn build(
        &mut self,
        ctx: &mut GraphContext,
        input: FrameRef,
    ) -> Result<FrameRef, EffectError>;
}
```

Temporal history is bounded and policy-driven. The logical history may contain previous frames,
motion fields, scalar statistics, or feature tracks. The backend decides whether those values
remain on the device or are read back to host memory.

The bounded wgpu session seeds one history slot from the current input and publishes the
output copy after completion. Input, history and output must agree on dimensionality, extent,
pixel format, mip count and layers. Each role validates its own usage flags. Rejecting a
discontinuity leaves the last accepted timeline position and generation intact.

## Memory, caching, and synchronization

The backend runtime owns:

- transient texture and buffer pools;
- persistent temporal allocations;
- shader-module and pipeline caches;
- upload/staging rings;
- asynchronous readback slots;
- submission tickets and completion polling.

Effects request descriptors and lifetimes, not allocations. Pool keys must include every field
that affects compatibility. Pipeline keys must include shader identity, entry point, layout,
formats, constants, and all other compilation-relevant state. The native Metal backend checks
plan WGSL on reuse, invalidates a registered MSL pipeline when its source is replaced and
keeps tile kernels in a separate cache.

The normal frame path is:

```text
decode/upload N → encode all passes N → submit N
decode/upload N+1 → encode all passes N+1 → submit N+1
readback N completes asynchronously
```

No effect may force a blocking readback. A CLI may choose a simple blocking drain at shutdown,
but that policy belongs to the runtime/application layer.

## Algorithms and shaders

`fluxen-algorithms` contains semantic algorithms and their shader assets. It may depend on
the neutral backend contract but not on `fluxen-wgpu` for its normal path.

Initial order:

1. copy/fill and format conversion;
2. Gaussian blur and Sobel gradient;
3. warp/deformation;
4. phase correlation/cross-correlation;
5. optical flow;
6. feature matching plus explicit CPU RANSAC boundary;
7. FFT only when a measured algorithm requires it.

The current temporal warp primitive is intentionally small and composable: `TranslationWarp`
samples an integer offset with transparent-black border handling. Its CPU implementation is the
deterministic reference, while its graph builder emits one portable compute pass and registers
the WGSL asset. `TranslationWarpEffect` exposes the same operation through the effect-chain API;
neither layer submits GPU work independently of the executor. More general deformation and
interpolation should build on this contract rather than introduce backend-specific image types.
`BilinearTranslationWarp` adds subpixel offsets without changing the integer API. It uses explicit
bilinear sampling with transparent-black out-of-bounds taps, so stabilization and interpolation
can share a predictable border policy across CPU references and GPU backends.
`AffineWarp` generalizes the same contract to a 2x3 output-to-input transform and is the intended
building block for rotation, scale, shear, and crop/scale compensation. Use `ProjectiveWarp`
for perspective transforms with a position-dependent denominator.

Shaders are identified by stable logical IDs and source/version hashes. Pipeline compilation is
lazy. Shader source replacement invalidates dependent pipeline entries.

## IO and CLI boundary

`fluxen-io` converts video/image sources into canonical host frames and writes outputs. Its
optional scientific adapters convert OME metadata and scalar payloads into `ScientificDatasetFile`
without introducing a GPU handle. It does not know how a GPU pass works. Upload is represented as
an explicit graph operation so the runtime can batch and overlap transfers.

For [local FFV1 decoding](public-api.md#local-ffv1-decoding), the adapter
opens a regular file and supplies its handle to the Matroska demuxer through
custom AVIO. No path is passed to the demuxer. Its secondary-open callback
returns an error. The input owns the file until the format context closes.
This path skips stream probing and ordinal seek setup. It takes dimensions
from the track header and color from each decoded frame.

Flat EXR admission runs after header validation and before the first pixel
is decoded on the open reader. The caller checks retained inputs and staged
planes alongside the graph payload. A shared Read counts once. A second
channel mapping of the same file has its own packed input. Grade consumes
straight RGBA32Float with no display conversion. A reviewed template
replaces selected RGB samples only after validating every destination.
A depth export carries its own linear R32Float plane in meters. Display
statistics, preview comparisons and display transforms do not feed Write.

Professional EXR IO shares the temporal envelope with `FrameStream` but not the packed payload.
The public shape is a single `FrameEnvelope` abstraction with specialized payloads:

```rust
pub struct FrameEnvelope {
    pub index: u64,
    pub pts_seconds: f64,
    pub payload: FramePayload,
}

pub enum FramePayload {
    Packed(PackedImage),
    Document(ImageDocument),
}
```

`PackedImage` keeps the allocation-free fast path for ordinary video. `ImageDocument` represents
explicit image planes, channel names/roles, pixel formats, color/alpha metadata, and deterministic
layer ordering for EXR and future professional containers. A document-to-packed conversion is
explicit and may discard layers, channels, precision, or metadata. The EXR adapter must not route
HDR or multi-layer data through the RGBA8 FFmpeg path. Decoder/writer implementations remain
private behind `fluxen` re-exports, and the enum branch occurs at the IO/GPU boundary before
specialized processing paths.

The first implementation slice ships `ImageDocument` through `FrameEnvelope` with
`FramePayload::{Packed, Document}`. The envelope is the only stream and sink transport. The obsolete packed `Frame` compatibility adapter was removed
before stabilization. Packed caches and FFmpeg writers explicitly reject document payloads until
dedicated document sinks exist.

The CLI chooses a concrete backend at the application boundary. Its argument and document loader
produces a typed filtergraph. The CLI lowers that graph against host frame descriptors to a
`RenderGraph` and input bindings. Parsing and lowering need neither a media decoder nor a live
GPU. The host runner opens the sources, submits frames through a `GraphSession`, and routes completed
readbacks to the selected artifact writers.

The current media runner uses FFmpeg for video transport. Constant-rate output validates frame
spacing. Explicit VFR output uses timestamp-aware FFV1 Matroska writing and validates the final
endpoint. The single-file no-overwrite publisher shared by reports and native EXR stages the
artifact beside its destination and publishes it from the completed staging file.

## First implementation slice

The first implementation is not the whole architecture. It validates the architecture with:

```text
RGBA8 host frame
  → upload
  → horizontal compute blur
  → vertical compute blur
  → asynchronous submission-scoped readback
```

It must exercise `FrameDesc`, logical texture IDs, graph construction, plan validation,
`Executor<fluxen_wgpu::WgpuBackend>`, one encoder per frame slot, submission completion,
pipeline caching, and
transient resource reuse. If this slice exposes a bad abstraction, the baseline is revised
before temporal effects are added.

## Explicit non-goals for the initial release

- complete 3D scene or game-engine framework;
- general-purpose CV feature catalog;
- runtime backend polymorphism in the hot path;
- CPU production backend;
- native Metal backend;
- WASM packaging;
- Buck2 build;
- a public API for every possible GPU command.
