# MotionForge Target Architecture

Status: accepted design baseline. The current Rust code is an experimental prototype and may
be reorganized freely to match this document.

MotionForge is a backend-independent execution framework for temporal image and video
processing. Its first product is a fast 2D video CLI, but its core resource and execution model
must also support 3D textures, volumes, compute workloads, and future compositing operations.

MotionForge is not a general computer-vision framework and is not a 3D game post-processing
stack. It owns temporal processing semantics and a backend-neutral execution graph.

The `motionforge` package is the sole application-facing crate. The other workspace packages are
private implementation layers behind its re-exports; CLI code, examples, and downstream users do
not depend on those package names directly.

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

## Target workspace

The existing workspace may be renamed and split. The target package layout is:

```text
motionforge-core       semantic data model, formats, spatial descriptors, timestamps, errors
motionforge-graph      logical resources, passes, RenderGraph, RenderPlan, validation
motionforge-backend    Backend trait, Executor contract, capabilities, tickets, custom passes
motionforge-wgpu       stock wgpu backend, pools, shader/pipeline cache, async transfers
motionforge-algorithms reusable GPU algorithms and WGSL, independent of the wgpu implementation
motionforge-effects    temporal effects and effect-chain composition
motionforge-io         FFmpeg and image/video transport adapters
motionforge-cli        CLI, configuration, backend selection, input/output orchestration
```

The first implementation may keep `motionforge-graph` and `motionforge-backend` in the current
`motionforge-gpu` package if splitting them would slow down the vertical slice. The dependency
direction is mandatory even if the physical crate split is postponed:

```text
core ← graph ← backend ← wgpu
  ↑      ↑       ↑
  └──── algorithms ────┐
  └──── effects ───────┤
  └──── io ────────────┘
```

`motionforge-core` must not depend on IO. The public facade may offer optional convenience
features, but the default core build must remain lightweight and backend-neutral.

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

Effects build a graph in two stages:

```text
EffectNode(s) → RenderGraph → validated RenderPlan → Executor<B>
```

`RenderGraph` owns logical resource declarations and pass dependencies. `RenderPlan` is an
immutable validated representation suitable for backend execution and inspection in tests.

The initial neutral pass vocabulary is intentionally small:

- upload host data to a resource;
- compute pass;
- copy/resolve/readback;
- clear/fill;
- composite or raster pass when a real use case requires it;
- explicitly marked backend-native custom pass.

Each pass declares read/write access and resource views. The graph validates hazards and can
topologically order independent work. The backend may fuse, reorder, alias, or lower passes
when semantics permit.

Effects never call `submit`, wait for a GPU fence, or directly allocate a backend resource.

## Backend and execution model

The public backend contract is high-level and statically selected:

```rust
pub trait Backend {
    type Error: std::error::Error + Send + Sync + 'static;
    type Encoder;
    type Texture;
    type Buffer;
    type Pipeline;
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

`Executor<B>` owns a concrete backend and provides session-level scheduling, frame submission,
resource lifetime, and completion handling. There is no `dyn Backend` in the hot execution path.

The trait must not mirror every wgpu operation. A backend is free to interpret the plan using
its own command model. Associated types remain available for backend-native integrations and
typed algorithms.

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
Registered sources use the initial three-binding contract (sampled input texture, write-only
RGBA8 storage output, uniform parameter buffer). Replacing a source invalidates its cached
pipeline. Broader binding schemas and fully native pass recording remain explicit future
extensions rather than hidden conventions.

## Effect and temporal state

The CLI may compose heterogeneous effects:

```rust
Vec<Box<dyn EffectNode>>
```

The dynamic call occurs while building a plan. It is not in shader execution or per-pixel code.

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
formats, constants, and all other compilation-relevant state.

The normal frame path is:

```text
decode/upload N → encode all passes N → submit N
decode/upload N+1 → encode all passes N+1 → submit N+1
readback N completes asynchronously
```

No effect may force a blocking readback. A CLI may choose a simple blocking drain at shutdown,
but that policy belongs to the runtime/application layer.

## Algorithms and shaders

`motionforge-algorithms` contains semantic algorithms and their shader assets. It may depend on
the neutral backend contract but not on `motionforge-wgpu` for its normal path.

Initial order:

1. copy/fill and format conversion;
2. Gaussian blur and Sobel gradient;
3. warp/deformation;
4. phase correlation/cross-correlation;
5. optical flow;
6. feature matching plus explicit CPU RANSAC boundary;
7. FFT only when a measured algorithm requires it.

Shaders are identified by stable logical IDs and source/version hashes. Pipeline compilation is
lazy. Shader source replacement invalidates dependent pipeline entries.

## IO and CLI boundary

`motionforge-io` converts video/image sources into canonical host frames and writes outputs. It
does not know how a GPU pass works. Upload is represented as an explicit graph operation so the
runtime can batch and overlap transfers.

The CLI chooses a concrete backend at the application boundary and translates command-line
effect configuration into an effect chain. The library remains usable without the CLI.

The first CLI execution path accepts a video/sequence source, builds a graph per decoded frame,
executes a selected effect chain through `Executor<WgpuBackend>`, and reads the processed frame
back to host memory. Output encoding remains the next IO slice; the graph/runtime boundary is
already independent of that policy.

## First implementation slice

The first implementation is not the whole architecture. It validates the architecture with:

```text
RGBA8 host frame
  → upload
  → horizontal compute blur
  → vertical compute blur
  → asynchronous readback
```

It must exercise `FrameDesc`, logical texture IDs, graph construction, plan validation,
`Executor<motionforge_wgpu::Backend>`, one encoder, one submission, pipeline caching, and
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
