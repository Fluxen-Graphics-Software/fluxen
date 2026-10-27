# Graph-First API Implementation Plan

Status: implementation baseline reached; backend-specific follow-ups are tracked explicitly below.
This document is the implementation contract for the unified graph API. The neutral graph and the
wgpu texture session are production-tested slices; provider-native zero-copy and physical aliasing
remain backend capability work and must not be represented as completed by neutral metadata alone.

The detailed sequence for closing the remaining seven runtime gaps is maintained in
`docs/plans/graph-runtime-completion.md`.

### Completion matrix

| Phase | Current state | Evidence | Remaining boundary |
| --- | --- | --- | --- |
| 1. Graph-node convergence | Complete for the current public node families | `RenderGraph::attach`, provenance/rollback tests, direct-node examples | New algorithms still need their own node adapters as they are added |
| 2. GraphSession parity | Complete for the supported 2D texture/buffer graph contract, bounded temporal execution, unified ordered multi-output readback, executable tensor conversion ordering, and bounded host-staged external execution | async session tests, temporal tests, multi-output/buffer readback tests, GraphSession host-staged tests, ONNX acceptance, examples quality gate | provider-native device tensor execution and broader tensor layouts/providers remain capability work |
| 3. Production graph execution | Complete for neutral pruning, typed pointwise fusion with explain/metrics, unified logical texture+buffer lifetime planning, pooling hooks, automatic full-frame/tiled selection, and bounded native tile dispatch | optimizer/wgpu/Metal tests, fusion explanation tests, fused-vs-unfused gate, allocation-planning tests, native tile regression fixtures, alias-candidate tests | broader tile formats/borders, arbitrary WGSL fusion, driver-level physical aliasing, and provider-native zero-copy require concrete backend/provider proof |

The last column is intentional: these are not safe to “close” by claiming that a logical plan
inspection or a host staging path is physical GPU aliasing or zero-copy.

## 1. Accepted API decision

`RenderGraph` is the single composition surface. Every operation that contributes work to a
render or compute graph is attached through the same protocol:

```rust
let blurred = graph.attach(BlurNode::new(input, 5.0))?;
let composited = graph.attach(BlendNode::new(blurred, overlay, BlendMode::Screen))?;
```

The public `GraphNode` trait is the extension boundary:

```rust
pub trait GraphNode {
    type Output;
    type Error: Error + Send + Sync + 'static;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error>;
}
```

The trait is generic at the call site and therefore does not add dynamic dispatch to graph
construction or GPU execution. The graph stores a neutral internal IR; backend execution uses
internal enums and typed resource records. Public enums are not used as the extensibility
boundary because they would make every new built-in or user-defined node a facade change.

`EffectChainNode` is not part of the conceptual model. It remains temporarily as a convenience
adapter for composing several unary effects, but new API design must not require it. Built-in
effects, ONNX operations, blend operations, conversions, and user-defined nodes should be
attachable directly when their resource inputs are explicit.

## 2. Resource-handle semantics

The result of `graph.attach` is a graph-local logical resource handle, not an executed node and
not a backend allocation:

```rust
let blurred: TextureId = graph.attach(BlurNode::new(input, 5.0))?;
```

The handle can be consumed by another node. It carries graph identity and resource kind, while
the graph owns dependencies, validation, lifetimes, and eventual lowering.

Resource kinds remain distinct:

- `TextureId` represents image/volume resources;
- `BufferId` represents byte-addressable GPU resources;
- `TensorId` represents model/external-operation tensors.

There must be no implicit `TextureId` to `TensorId` conversion. A future ONNX convenience API may
insert a declared `ImageToTensorNode`, but it must make layout, scalar type, color interpretation,
normalization, and copy/placement behavior inspectable in the graph. The inverse boundary is an
explicit `TensorToImageNode` or an equivalent typed conversion node.

`ImageToTensorNode` is designed around a zero-copy-first contract. The preferred and strict GPU
policy must require the tensor to remain in device-local memory and be exposed to the inference
provider through a compatible view, shared allocation, or provider-native binding. The node must
not silently perform a GPU-to-CPU readback, CPU conversion, and upload. Such a path is a staging
fallback, not an implementation of the normal conversion contract.

When the selected backend/provider cannot prove compatible allocation identity, layout, lifetime,
and synchronization, graph compilation must fail with a typed interop error under the strict
policy. A caller may explicitly request `AllowHostStaging` for providers where correctness is
more important than transfer cost; that choice must be visible in the graph and in execution
metrics. The default GPU pipeline must not make that choice on the user's behalf.

The accurate ONNX composition shape is therefore currently:

```rust
let blurred: TextureId = graph.attach(BlurNode::new(input, 5.0))?;
let tensor: TensorId = graph.attach(
    ImageToTensorNode::new(blurred, TensorDescriptor::f32_nchw(...))?,
)?;
let outputs = graph.attach(
    model.inference()
        .input("image", tensor)
        .output("mask", mask_descriptor),
)?;
```

`model.inference(blurred)` is allowed only as future syntactic sugar for this explicit conversion
when the API can preserve all tensor and transfer semantics. It must not silently reinterpret an
image as a tensor or claim zero-copy where the backend has to stage data.

## 3. Design constraints

1. `attach` records declarations only. It never dispatches, submits, waits, maps, or performs
   provider inference.
2. A failed attachment must leave the graph observably unchanged. This requires transactional
   graph mutation or pre-validation before the first mutation.
3. Graph construction may be heterogeneous and extensible; execution must remain backend-owned,
   statically selected where possible, and free of per-pixel trait-object dispatch.
4. The optimizer sees the complete neutral graph, not individual Rust node types. It may fuse,
   tile, alias, reorder, or eliminate work only when declared semantics permit it.
5. Custom nodes are barriers by default. Opting into fusion or reordering requires explicit,
   validated optimization metadata.
6. External operations such as ONNX, readback, temporal history, native passes, and provider
   synchronization are explicit barriers unless a backend lowering proves otherwise.
7. Typed resource descriptors and typed errors are mandatory. No implicit conversion, `Box<dyn
   Error>`, or backend type may leak through the facade.
8. Temporal state belongs to the effect/session contract, not to a transient graph resource ID.
9. `RenderGraph` is the sole composition API and `GraphSession` is its high-level runtime;
   linear effect chains are graph segments.

## 4. Implementation phases

### Phase 1 — Public graph-node convergence

Phase 1 establishes the public composition model. Runtime execution belongs to `GraphSession` and
the backend executor, not to graph construction.

#### 1.1 — General `GraphNode` contract

- Keep `GraphNode` as the public extension boundary with associated `Output` and typed `Error`.
- Keep `RenderGraph::attach<N: GraphNode>` generic and statically dispatched.
- Ensure `attach` records declarations only: no dispatch, submit, wait, map, provider call, or
  backend allocation may happen during graph construction.
- Keep heterogeneous execution in the neutral internal IR (`Pass`, resources, typed IDs), not in
  a public closed node enum.
- Make custom nodes possible without adding a MotionForge facade variant for every user type.
- Define the contract for graph-local handles, graph identity, output ownership, and multi-output
  result types.

#### 1.2 — Direct built-in node surface

- Add direct `GraphNode` implementations or graph-bound constructors for standard unary effects.
- Make blur, Sobel, color conversion, curves, levels, LUT, warp, morphology, optical flare,
  noise, sharpen, and other image effects attachable without requiring `EffectChainNode`.
- Make `BlendNode`, ONNX operations, image/tensor conversions, temporal resources, and custom
  shader nodes use the same `attach` entry point.
- Keep effect configuration reusable for temporal/high-level sessions without introducing hidden
  graph state or a hidden current-resource cursor.
- Require every input resource to be explicit so branches and joins remain unambiguous.
- Preserve separate `TextureId`, `TensorId`, and `BufferId` types; no implicit cross-kind casts.

#### 1.3 — Compatibility adapters

- Keep `UnaryNode` and `EffectChainNode` only as migration/advanced adapters while direct nodes are
  being implemented.
- Do not add new public composition features to `EffectChain` during this phase.
- Mark adapters as non-canonical in documentation and examples.
- Remove them from the normal surface only after direct node coverage and graph-session parity.

#### 1.4 — Phase 1 examples and tests

- Add a facade-only example for `blur → blend → color` without `EffectChainNode`.
- Add a branching and joining graph example proving that resource handles, not implicit cursor
  state, connect nodes.
- Add a custom `GraphNode` example with a typed error and no internal-crate imports.
- Test that `attach` returns graph-local handles and that handles from another graph are rejected.
- Test unary, multi-input, multi-output, external, and custom-node attachment.
- Test that failed validation does not leave observable graph mutations.
- Add plan-inspection assertions for resource dependencies, pass order, and output liveness.

### Phase 2 — GraphSession runtime parity

`GraphSession` is the runtime counterpart of `RenderGraph`. It owns scheduling and backend work
without moving side effects into the graph builder.

`RenderGraph` remains declarative: it does not upload, submit, wait, read back, or own the frame
loop. The application model is the pair `RenderGraph + GraphSession`.

### Phase 2 workstreams

#### 2.1 — Session contract and runtime parity

- Define graph input/output binding descriptors, ownership, upload policy, readback policy, and a
  typed `GraphSession` builder.
- Move upload, plan compilation, cache invalidation, allocation pooling, bounded in-flight
  submissions, asynchronous readback, and ordered completion into `GraphSession`.
- Provide synchronous `process`/`process_frame` and bounded `submit`/`poll` operations over the
  same graph and immutable plan.
- Provide ordered `process_frames` and streaming APIs with caller-owned sinks and cancellation.
- Preserve frame index, timestamp, color metadata, pixel format, and stream discontinuity
  semantics without putting those concerns into the neutral graph IR.
- Define session-owned temporal state, reset behavior, history resource lifetime, first-frame
  policy, and output latency.
- Keep backend selection static at the session/executor boundary; do not reintroduce a runtime
  `dyn Backend` hot path.
- Separate declaration, plan compilation, submission, synchronization, and readback errors with
  typed error variants.
- Add contract tests before moving implementation code, then compare output, ordering, memory use,
  copy counts, and throughput against the graph/session implementation.

The session must support both latency-oriented and throughput-oriented policies over one graph:

```rust
let result = session.process_frame(frame)?;

session.submit(frame_a)?;
session.submit(frame_b)?;
let first = session.poll()?;
```

These are execution policies, not separate composition APIs.

#### 2.2 — Explicit cross-resource conversion nodes

- Define `ImageToTensorNode` and `TensorToImageNode` in the neutral graph layer.
- Specify layout, scalar type, channel order, normalization, color metadata, alignment, strides,
  memory placement, and tensor shape.
- Make zero-copy device interop the strict GPU path: compatible allocation/view identity,
  provider binding, lifetime ownership, queue ordering, and completion synchronization must all
  be proven.
- Distinguish a logical conversion from a physical copy. Metadata conversion alone must never be
  reported as zero-copy.
- Reject unsupported implicit paths during attachment or plan compilation with typed errors.
- Keep host staging as an explicit opt-in policy with visible fallback decisions and input/output
  copy counts.
- Add provider capability negotiation for device identity, allocation identity, supported layouts,
  external-memory binding, and synchronization primitives.
- Add a proof-oriented fixture that fails when the conversion path records a host payload copy,
  even if the numerical output is correct.
- Add an ONNX example that visibly includes conversion nodes and reports placement decisions.

#### 2.3 — Transactional graph contracts

- Make `RenderGraph::attach` atomic for validation failures, including multi-output nodes.
- Define graph identity checks for handles passed between graphs and sessions.
- Decide whether atomicity uses snapshots, a staging builder, or pre-validation before mutation.
- Standardize multi-output result types such as `InferenceOutputs` and region-analysis tables.
- Add tests for rollback, duplicate bindings, invalid descriptors, foreign handles, and partial
  failure.

#### 2.4 — Neutral optimization and backend integration

- Add pass/resource optimization metadata independent of concrete effect types.
- Define pointwise, neighborhood, reduction, layout conversion, external, temporal, custom, and
  hard-barrier classes.
- Treat custom nodes as barriers by default; fusion or reordering requires explicit validated
  metadata.
- Move safe fusion decisions from effect-specific code into graph-plan optimization.
- Preserve color-space, alpha interpretation, precision, layout, zero-copy, and synchronization
  semantics through fusion.
- Ensure blend, ONNX, readback, temporal history, native passes, and provider boundaries remain
  barriers unless a backend lowering proves equivalence.
- Make backend scheduling choose optimized lowering automatically; callers do not choose a fused
  or unfused implementation manually.
- Validate plan cache keys against graph topology, resource descriptors, backend capabilities,
  shader identity, node configuration, and temporal requirements.
- Add plan-inspection tests proving that compatible pointwise nodes can combine while blend,
  ONNX, readback, and temporal boundaries cannot be crossed incorrectly.

#### 2.5 — Migrate applications and quality gates

- Convert every normal example and the CLI to graph construction plus `GraphSession`.
- Convert custom shader, blend, ONNX, scientific, temporal, EXR, and stream examples to the same
  session model.
- Document the custom-node contract and add a facade-only custom node example.
- Add graph integration tests for every public node family, including multi-output and temporal
  cases.
- Add copy/artifact checks for unexpected host transfers, invalid resource transitions, incorrect
  aliasing, and plan-cache reuse.
- Run workspace tests, feature-off tests, clippy, examples quality, benchmarks, and visual oracle
  checks for every image-affecting example.
- Compare graph/session output against independent CPU references and existing graph-session tests.
- Record benchmark baselines for single-frame latency, batched throughput, memory residency,
  readback latency, and staging/zero-copy placement.

#### 2.6 — Completed removal migration

The replacement pair is now complete and the obsolete composition layer has been removed:

```rust
let mut graph = RenderGraph::new();
let input = graph.import_texture(frame.descriptor().image)?;
graph.add_upload(input, frame.image.pixels.clone())?;
let output = graph.attach(BlurNode::new(input, 5.0))?;
let mut session = GraphSession::new(graph, input, output, 3)?;
let result = session.process_frame(frame)?;
```

- `Pipeline`, `WgpuPipeline`, `PipelineError`, `FrameProcessor`, and `WgpuProcessingSession` are
  removed from the facade and implementation crate.
- `EffectChainNode` and `UnaryNode` are public graph-building adapters for existing unary effect
  implementations; they are not a second public composition model.
- Effect-chain-specific execution is gone; neutral graph optimization owns fusion and scheduling.
- `legacy_api_removed` proves the old names are absent from the facade.
- The graph/session benchmark and examples quality gate cover the migration without a benchmark
  regression.
- Custom processors and temporal effects are documented as direct `GraphNode` implementations.

### Phase 3 — Production graph execution

Phase 2 establishes correctness and runtime parity. Phase 3 hardens the graph executor for the
performance target of MotionForge. It must improve lowering and scheduling without adding public
execution variants that force users to choose between fused, tiled, cached, or zero-copy paths.
`GraphSession` and the selected backend choose those paths from the complete plan, resource
descriptors, backend capabilities, provider capabilities, and memory budget.

#### 3.1 — Complete neutral plan optimizer

- Make optimization operate on the complete immutable `RenderPlan`, never on individual Rust
  node types or effect-chain implementation details.
- Implement dependency-aware dead-pass elimination and output-focused plan pruning.
- Add validated optimization metadata for pointwise, neighborhood, reduction, layout conversion,
  external, temporal, custom, and hard-barrier passes.
- Preserve color space, alpha interpretation, precision, tensor layout, temporal ordering, and
  synchronization semantics through every optimization.
- Keep Blend, ONNX, readback, temporal history, native passes, and unknown custom nodes as hard
  barriers unless a backend lowering proves an equivalent transformation.

#### 3.2 — Executable shader fusion

- Fuse compatible pointwise passes into one executable backend operation, not just a metadata flag.
- Build stable fusion keys from shader identity, entry points, bindings, formats, constants,
  color semantics, and backend capabilities.
- Reject fusion when workgroup shape, precision, auxiliary resources, barriers, or side effects
  make the transformation unsafe.
- Cache compiled fused pipelines and invalidate them when source, configuration, layout, or
  capabilities change.
- Add tests that inspect the lowered plan and execute fused output against an unfused reference.

#### 3.3 — Resource lifetime, aliasing, and pooling

- Compute resource lifetimes from the optimized dependency graph.
- Alias non-overlapping intermediate textures and buffers when format, usage, dimensions, and
  synchronization permits it.
- Integrate backend-owned texture/buffer pools without leaking backend handles into neutral IR.
- Ensure temporal/history resources are never aliased with transient resources while live.
- Add allocation-count, peak-residency, and alias-safety tests.

#### 3.4 — Tile and ROI lowering

- Lower eligible operations to tiles automatically when image size, ROI, halo, or memory budget
  makes full-frame execution undesirable.
- Preserve halo, border policy, color behavior, and numerical results across tile boundaries.
- Keep reductions, global statistics, FFT, temporal history, and external inference explicit when
  they require full-frame or cross-tile coordination.
- Add stitching and seam-artifact tests, including the existing tiles regression fixture.
- Make tile size and overlap backend decisions; users specify semantic ROI/quality constraints,
  not backend workgroup details.

#### 3.5 — Zero-copy and external-provider lowering

- Preserve device-local placement across graph segments whenever allocation/view identity,
  provider binding, lifetime, and synchronization can be proven.
- Add provider-specific lowering only behind capability negotiation; the neutral graph must remain
  independent of `wgpu`, ONNX Runtime, CUDA, Metal, or native handles.
- Make strict zero-copy paths fail with typed interop errors rather than silently staging through
  the CPU.
- Keep host staging explicit and report input/output copies, placement, synchronization, and
  fallback decisions in execution metrics.
- Add a real provider integration fixture that proves zero host payload copies, not merely equal
  numerical output.

#### 3.6 — Automatic scheduling and observability

- Let `GraphSession` select fused/unfused, tiled/full-frame, pooled/fresh, and zero-copy/staged
  lowerings automatically.
- Preserve bounded in-flight execution and ordered completion while overlapping independent work.
- Add plan cache keys for topology, descriptors, backend capabilities, shader identity, node
  configuration, memory policy, and temporal requirements.
- Add execution traces for submissions, barriers, copies, allocations, aliasing, provider calls,
  and readback tickets.
- Expose typed diagnostics and profiling snapshots without making them part of the hot-path API.

#### 3.7 — Phase 3 quality gate

- Compare fused execution against an unfused reference for pixels, precision, alpha, and color
  management.
- Verify that incompatible operations never cross a fusion or scheduling barrier.
- Verify that optimized plans produce no unexpected CPU/GPU transfers.
- Verify tile lowering against full-frame output for blur, warp, color, morphology, and custom
  shader examples.
- Measure single-frame latency, batched throughput, peak memory, allocation count, readback
  latency, synchronization stalls, and copy counts.
- Require no regression against the best Phase 2 path, or record and justify it.
- Run workspace tests, clippy, examples quality, artifact checks, benchmarks, and the visual
  oracle for every affected image example.

## 5. Non-goals for this plan

- Replacing the neutral graph with a public closed enum.
- Hiding image/tensor conversion behind undocumented magic.
- Treating CPU staging as an acceptable default implementation of `ImageToTensorNode`.
- Claiming universal zero-copy across unrelated GPU APIs without a concrete allocation and
  synchronization bridge.
- Making ONNX a special effect API separate from ordinary graph nodes.
- Adding runtime polymorphism to the GPU execution hot path.
- Rebuilding the entire resource model before the explicit conversion slice is validated.

## 6. Acceptance criteria

- A user can compose unary, multi-input, external, custom, and temporal operations through
  `RenderGraph::attach`.
- The same graph can contain branches and joins without a hidden current-node cursor.
- Resource-kind mismatches are rejected at graph construction with typed errors.
- An ONNX pipeline exposes conversion and staging semantics in its graph representation.
- The strict GPU `ImageToTensorNode` path proves zero host payload copies or fails with a typed
  interop error; it never silently falls back to staging.
- Any explicitly permitted staging path reports its input/output copies and placement decision.
- Optimization occurs after graph construction and never changes observable color, alpha,
  precision, temporal, or synchronization behavior.
- No ordinary example imports an internal workspace crate.
- Every phase adds focused contract tests and applicable examples before it is considered closed.

## 7. Open decisions to resolve during implementation

- Whether direct effect constructors take `TextureId` or whether a small `bind(input)` builder is
  more reusable across graph and session APIs.
- Whether graph-owned tensor resources should eventually share a generalized `ResourceId` while
  retaining compile-time typed views.
- Which optimization metadata is stable enough for the first public custom-node contract.
- Whether transactional attachment should use graph snapshots, a staging builder, or a two-pass
  validation protocol without making large graph construction allocations.
- Whether stateful temporal effects should expose a `TemporalGraphNode` contract or be created by
  a session-owned node factory that injects history resources during graph compilation.
- Whether `GraphSession` should be a generic facade over `Executor<B>` or expose a smaller
  backend-neutral session trait with concrete backend aliases.
