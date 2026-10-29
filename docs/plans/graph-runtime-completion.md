# Graph Runtime Completion Plan

Status: slices 0–6 are complete within their explicitly bounded contracts; slice 7 remains open
for a provider-specific zero-copy proof. No item in this document is complete beyond the runtime
evidence and quality gates recorded for its bounded scope. Metadata, synthetic provider
capabilities, trace-only events, and CPU-only tile references are not implementation evidence.

This plan records the seven graph-runtime gaps and the boundaries of their current closures:

1. unified typed multi-output execution;
2. executable tensor-conversion ordering;
3. real `wgpu -> ONNX CPU -> wgpu` host staging;
4. backend physical resource reuse;
5. executable tile dispatch;
6. generalized semantic shader fusion;
7. one provider-specific zero-copy adapter.

The existing `docs/plans/graph-first-api.md` remains the public API decision record. This
document is the implementation plan for the remaining backend/runtime work.

## Non-negotiable architecture

- Keep `TextureId`, `BufferId`, and `TensorId` as distinct typed handles.
- Keep `RenderGraph` declarative and side-effect free.
- Keep backend selection static at the execution boundary; do not add `dyn Backend` to the hot
  path.
- Unify execution internally through an ordered plan-step representation, not through a public
  closed enum of all node types.
- Keep `RenderGraph` as the sole composition API and `GraphSession` as the high-level runtime.
- Never call host staging, logical slot reuse, or provider capability metadata zero-copy or
  physical aliasing without runtime proof.
- No `Box<dyn Error>` or `dyn Error` in application-facing contracts. Existing boxed zero-copy
  errors are Slice 0 debt and must be replaced with typed variants.

## Dependency graph

```text
Slice 0: ordered IR + typed outputs/reports/errors
   ├── Slice 1: unified multi-output GraphSession
   ├── Slice 2: executable tensor conversions
   │      └── Slice 3: real wgpu -> ONNX CPU -> wgpu
   ├── Slice 4: physical allocation reuse
   ├── Slice 5: executable tile ABI
   └── Slice 6: generalized semantic fusion
              
Slice 3 + concrete backend feasibility spike
   └── Slice 7: provider-specific zero-copy

Every slice ──> Slice 8: examples, benchmarks, verifier, visual oracle, docs
```

Slices 1, 4, 5, and 6 may be developed in separate branches after Slice 0, but integration is
serialized because they all affect plan execution, allocation, and reporting.

## Slice 0 — Contract freeze

Owner: core implementer plus test implementer.

### Ordered execution IR

Add an internal canonical ordered representation:

```rust
enum PlanStep {
    Pass { id: StepId, pass: Pass },
    TensorConversion { id: StepId, conversion: TensorConversionPass },
}
```

`RenderPlan::steps()` becomes the canonical executor view. `passes()` remains temporarily as a
compatibility projection. Conversion steps must participate in dependency edges, output pruning,
lifetime analysis, segmentation, and cache identity.

External inference remains a pass but is an explicit barrier. A conversion may not move across an
external, temporal, readback, or native barrier.

### Unified binding and result contracts

Introduce typed session-level contracts without erasing resource kinds:

```rust
struct GraphInputs { /* named typed bindings */ }
struct GraphOutputs { /* deterministic ordered OutputBinding values */ }
```

`OutputValue` is intentionally deferred. Slice 0 only needs the typed, deterministic
`OutputResource`/`OutputBinding` selection contract; it does not yet own runtime result payloads,
descriptors, leases, or frame metadata. Adding an enum before those ownership semantics exist
would create a second result model without executable behavior. The later unified session slice
must introduce the smallest result type that is backed by real readback tickets and can preserve
those contracts. A public runtime result must not use `Any`, untyped byte blobs without
descriptors, or a `HashMap` whose iteration order becomes output order.

### Unified execution report

Add one report model shared by GPU-only and segmented execution:

```rust
struct ExecutionReport {
    submissions: usize,
    host_input_bytes: u64,
    host_output_bytes: u64,
    gpu_copy_count: usize,
    host_copy_count: usize,
    allocations: AllocationReport,
    fusion: FusionExecutionReport,
    tiling: TileExecutionReport,
    provider: ProviderExecutionReport,
}
```

Unsupported measurements must be represented as unavailable, not as zero.

### Typed error cleanup

Replace `GraphError::ZeroCopy(Box<ZeroCopyError>)` with a typed zero-copy error variant or a
typed conversion at the public boundary. Audit all public signatures for dynamic error types.

### Slice 0 gates

- conversion ordering inspection test;
- deterministic output ordering test;
- duplicate/foreign/unknown output rejection;
- transactional graph rollback;
- report distinguishes unavailable from zero;
- no dynamic backend/provider type in neutral crates;
- no `Box<dyn Error>`/`dyn Error` in facade signatures.

## Slice 1 — Unified multi-output GraphSession

Owner: wgpu/session implementer.

Replace the current separate texture and buffer runtime paths with one internal execution
boundary. Preserve existing convenience constructors as wrappers over it.

Required behavior:

- texture + buffer outputs in one graph execution;
- deterministic named output ordering;
- one GPU submission for a GPU-only graph;
- one completion boundary with multiple typed readback tickets;
- ordered asynchronous completion;
- frame metadata retained for every output batch;
- failure of one output retires the complete batch safely;
- texture, buffer, and future tensor output policies share one binding model.

Acceptance fixtures:

1. texture input -> texture output;
2. texture input -> buffer output;
3. texture input -> texture + buffer output;
4. buffer input -> buffer output;
5. non-aligned dimensions and partial workgroups;
6. independent CPU reference for every payload;
7. submission count proves no per-output submission.

## Slice 2 — Executable tensor conversions

Owners: core first, then wgpu.

Implement `ImageToTensor` and `TensorToImage` as ordered execution operations. Start with static,
contiguous F32 tensors and explicit layouts; reject unsupported shape, stride, scalar, alignment,
color, and placement combinations with typed errors.

Required graph:

```text
upload texture
-> GPU prefix
-> ImageToTensor
-> ExternalInference barrier
-> TensorToImage
-> GPU suffix
-> output readback
```

Conversions must be visible in plan inspection and must affect pruning, lifetimes, cache keys,
copy policy, and segment boundaries.

Gates:

- exact ordered step test;
- conversion descriptor and layout tests;
- invalid conversion rollback;
- conversion cannot cross external or temporal barriers;
- no conversion is reported as zero-copy unless an adapter proves it.

## Slice 3 — Real host-staged wgpu/ONNX/wgpu

Owners: wgpu and ONNX implementers.

Add a backend-aware tensor bridge. The executor, not the caller, must materialize tensor payloads:

```rust
trait HostTensorBridge<B> {
    type Error;

    fn read_tensor(&mut self, backend: &mut B, tensor: TensorId)
        -> Result<HostTensorPayload, Self::Error>;
    fn write_tensor(&mut self, backend: &mut B, tensor: TensorId,
        payload: &HostTensorPayload) -> Result<(), Self::Error>;
}
```

The real path is explicitly multi-boundary:

```text
GPU prefix submission
-> actual wgpu readback
-> HostTensorPayload validation
-> ONNX CPU Session::run
-> actual tensor upload
-> GPU suffix submission
-> output readback
```

Acceptance requires a deterministic Add/ReLU model, an independent CPU reference, actual bytes
produced by the GPU prefix, actual ONNX invocation, actual upload into the suffix, exact transfer
metrics, and a provider-failure test proving that the suffix is not submitted.

`execution=skipped` is not a successful runtime example once this slice is introduced. Required
CI uses `MOTIONFORGE_REQUIRE_GPU=1` and `MOTIONFORGE_REQUIRE_ONNX=1`.

## Slice 4 — Physical allocation reuse

Owner: wgpu implementer.

Use the existing neutral `AllocationPlan` to materialize backend-owned physical resource slots.
The first honest target is physical resource identity/reuse and allocation telemetry, not an
unsupported claim about driver-level VRAM placement.

Rules:

- no external or history aliasing;
- no overlapping lifetime aliasing;
- exact descriptor, usage, layout, and synchronization compatibility;
- completion before a slot returns to the pool;
- unsupported physical aliasing returns a typed capability result.

Gates compare unaliased and reused execution, verify actual resource identity/count, and compare
output bytes against an independent reference. The report must distinguish logical slot reuse,
physical resource reuse, and physical memory reuse.

## Slice 5 — Executable tile dispatch

Owners: algorithm and wgpu implementers.

Start with one neighborhood shader family: blur. Add a validated tile ABI carrying tile index,
core ROI, source ROI, halo, image extent, and border policy. The shader reads the source window and
writes only the core region.

The neutral plan now chooses full-frame or tiled execution automatically under an explicit
`AutoTilePolicy::max_output_bytes` output-size threshold and emits a validated `ExecutionSelection`.
It is not a graph-wide or physical GPU memory budget. Backend execution still must
consume the tile ABI and emit real dispatch telemetry. Global statistics, FFT, temporal, external,
and reduction passes remain full-frame barriers in this slice.

Gates use 13x9 and 17x11 fixtures, partial workgroups, all supported border policies, and compare
full-frame GPU, tiled GPU, and CPU reference outputs. They specifically check seams, missing
pixels, duplicate writes, halos, and unexpected blur.

## Slice 6 — Generalized semantic shader fusion

Owners: core, algorithm, and wgpu implementers.

Do not concatenate arbitrary WGSL. Introduce a restricted semantic pointwise IR with validated
ABI metadata: operation identity, precision, alpha behavior, color space, parameter layout,
auxiliary resources, workgroup shape, and side effects.

Initial compatible set: exposure, gamma, levels, color matrix, clamp, and transfer function.
Custom WGSL without explicit fusion metadata remains a barrier.

Gates compare CPU reference, unfused GPU, and fused GPU for RGBA8/RGBA16F/RGBA32F, alpha, color
metadata, 1x1, non-aligned extents, parameter changes, source changes, and cache invalidation.
Blend, external, temporal, reduction, readback, custom, unknown, and incompatible operations
must remain barriers. `RenderPlan::explain_pointwise_fusion` and `FusionReport` provide the
barrier and pass-count evidence for this bounded optimizer; arbitrary WGSL remains unsupported.

## Slice 7 — One provider-specific zero-copy adapter

Owners: provider and concrete backend implementers.

Do not attempt universal zero-copy. First run a feasibility spike for native Metal/CoreML and
CUDA/TensorRT. Exclude WebGPU as the first proof until shared device/context and allocation
identity are demonstrated.

The adapter must prove, at runtime:

- allocation identity;
- device identity;
- provider I/O binding;
- live lease ownership;
- backend -> provider synchronization;
- provider -> backend synchronization;
- completion before retirement;
- zero host payload bytes and zero host payload copies.

`Required` fails with a typed interop error when any proof is missing. `Preferred` reports an
explicit host-staging fallback. Synthetic capability tests remain contract tests only.

## Slice 8 — Integration and release gates

After every slice:

- focused test-first contract tests;
- facade-only integration test;
- `cargo fmt --check`;
- workspace clippy with `-D warnings`;
- `cargo test --workspace --all-targets`;
- required GPU/ONNX gates under environment variables;
- `make examples-quality`;
- visual oracle for blur/warp/color/ONNX image outputs;
- benchmark baseline for latency, throughput, submissions, copies, allocations, and peak
  residency where available;
- update `docs/status.md`, this plan, and migration notes.

## Definition of done

Phase 2 is complete only when Slices 0–3 pass with real runtime evidence. Phase 3 is complete
only when Slices 4–7 pass with backend/provider evidence. The completion matrix in
`docs/plans/graph-first-api.md` must not be changed to “complete” before these gates pass.

## Explicit non-goals

- universal zero-copy across all GPU APIs;
- all ONNX providers in the first adapter;
- arbitrary WGSL fusion;
- exact driver VRAM measurement where the backend cannot expose it;
- full 3D tiling/fusion;
- implicit image/tensor conversion;
- adding a second high-level composition API beside `RenderGraph` and `GraphSession`;
- replacing typed handles with an untyped public resource ID.
