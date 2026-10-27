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
- `pipeline` — the canonical high-level effect composition and frame-processing API;
- `algorithms` — reusable algorithm contracts, reference implementations, and graph builders;
- `algorithms::shaders` — checked-in WGSL sources for custom or backend-specific effects;
- `effects` — typed unary effect nodes and `ShaderEffect` used by `Pipeline`;
- `graph` — the canonical neutral graph, plan, executor, IDs, capabilities, optimization contracts, and typed
  external-inference declarations. `TensorDescriptor`, `HostTensorPayload`,
  `ExternalInferencePass`, segmented host-staged execution, provider policy, and the G0 interop
  contract are neutral graph vocabulary. The interop contract exposes opaque device/allocation
  identities, synchronization, leases, binding plans, and copy-count reports; it does not expose
  provider handles or claim physical zero-copy. `TraceExternalExecutor` is a deterministic
  testing adapter; the optional ONNX CPU adapter is exposed separately through `inference` and
  keeps `ort` private;
- `color` — profiles, transfer functions, professional color controls, and color effects;
- `io` — optional FFmpeg/video transport, EXR document models, and feature-gated OME-TIFF/
  OME-Zarr scientific dataset adapters;
- `wgpu` / `metal` — concrete backend construction;
- `testing` — deterministic trace backend for graph and effect contract tests.
- `frame` — media-independent CPU-owned buffers for callers that supply their own pixels.

Use `pipeline::Pipeline` for the convenient path from owned image or temporal frame values to
processed frames. `Pipeline::process` is the latency-oriented image operation and waits for its
readback. `Pipeline::process_frame` preserves `Frame` index and timestamp metadata. For bounded
batch throughput, the stock wgpu processor's `Pipeline::process_frames` submits stateless images
with GPU overlap and returns them in order; custom processors may override the same method with
their own scheduling policy, while the backend-neutral default is sequential. `Pipeline::process_stream`
forwards completed temporal frames to a caller-owned sink, so video applications do not need to
accumulate an entire result vector. Temporal chains use ordered processing automatically.
`Pipeline::wgpu()` constructs the stock `WgpuPipeline`. `RenderGraph` is the only other normal
entry point and is used for multi-input, multi-output, external, and custom graph operations.
`WgpuProcessingSession`, `EffectChain`, and `FrameProcessor` remain available under
`motionforge::advanced` for backend and decoder integrations.

Unary effects, including `ColorGradeEffect`, belong in `Pipeline`. Layer compositing is a graph
operation because it consumes independent resources:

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
other graph operations:

```rust
use motionforge::algorithms::GaussianBlur;
use motionforge::effects::GaussianBlurEffect;
use motionforge::graph::{GraphNode, RenderGraph, UnaryNode};

let mut graph = RenderGraph::new();
let output = UnaryNode::new(input, GaussianBlurEffect::new(GaussianBlur::new(3, 1.2)?))
    .attach(&mut graph)?;
```

This adapter is the graph-level equivalent of `Pipeline::push`; it avoids exposing
`EffectChain::build` as the required composition mechanism.

The old flat `motionforge::{Type, ...}` paths remain available while the project is pre-1.0.
New code should use `pipeline`, `effects`, and `graph`; `gpu` is a transitional alias for older
advanced integrations.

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
