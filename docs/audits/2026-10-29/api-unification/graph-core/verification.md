# Graph Core API and Rollback Audit

## Scope

Audit implementation-plan phase 7 against the graph-core capability audit. Check graph-node
attachment rollback across every `RenderGraph`-owned resource/pass collection and remove redundant
statistics-node input descriptors while preserving typed errors and graph behavior.

## Findings

### Transactional attachment

`RenderGraph::attach` captures a `GraphCheckpoint` containing the graph identity and lengths for
all nine append-only collections: textures, buffers, tensors, passes, execution steps, tensor
conversions, shader sources, pointwise semantics, and history texture IDs. It also snapshots the
graph identity. On failure, each collection is truncated back to its checkpoint length. Existing
values and upload allocations are not cloned or reconstructed.

Before this audit, rollback tests covered representative texture/compute/shader rollback, upload,
buffer, and history behavior, but not the complete set of pass/resource variants and pointwise
semantics in one attachment. `crates/gpu/gpu_tests.rs` now contains a failing node that appends:

- transient/imported/semantic/history textures;
- transient and imported buffers and a tensor upload;
- created and imported tensors;
- image-to-tensor conversion;
- texture upload, buffer upload, compute, buffer compute, mixed compute, and external inference
  passes;
- a pointwise shader source/semantic declaration whose source already existed before attachment.

The contract asserts failed attach returns the sentinel error, restores the original graph identity
and every collection count, preserves the pre-existing upload and shader, and leaves a valid plan
with no leaked resources, pass, conversion, semantic metadata, or history ID. The existing
allocation test continues to measure attachment overhead with a 16 MiB pre-existing upload.

### Descriptor/configuration normalization

Most direct effect nodes already accept a graph-local `TextureId` plus operation settings and
derive physical input descriptors during attachment. One bounded redundant-config cluster remains:
`EqualizationNode::new`, `AutoLevelsNode::new`, and `HistogramNode::new` take `extent` and `format`
alongside an input `TextureId`, even though `RenderGraph` owns that descriptor. Their current plans
are prebuilt in the constructor and attachment validates the input matches the supplied
descriptor. This permits mismatches that could be eliminated by deriving the descriptor during
attachment, but it changes constructor validation/error timing and the `GraphNode::Error` contract.
The low-level `GpuStatisticsGraphBuilder::new(extent, format)` remains useful and should remain
available for direct plan construction.

`TensorToImageNode` is not an equivalent simplification candidate: callers still choose output
format, color interpretation, and usage while the node validates extent against tensor shape.
`ImageToTensorNode`'s explicit tensor descriptor defines layout, scalar type, memory, and strides;
its checked extent duplication is part of that explicit conversion ABI.

The coordinator approved normalization for the three statistics graph nodes. Their constructors
now take only input and meaningful operation settings; descriptor lookup and plan construction
happen during `attach`, before graph mutation. `StatisticsGraphError` preserves graph errors and
wraps `StatisticsGpuError` for unsupported format/extent and invalid percentile settings. The
standalone `GpuStatisticsGraphBuilder(extent, format)` remains unchanged for explicit plan authors.
This changes when descriptor/configuration errors are reported (from fallible node construction to
fallible `RenderGraph::attach`) but adds no pass, submission, input copy, or backend operation.

Migration: `EqualizationNode::new(input, extent, format, config)` becomes
`EqualizationNode::new(input, config)`; `AutoLevelsNode::new(input, extent, format, config)` becomes
`AutoLevelsNode::new(input, config)`; `HistogramNode::new(input, extent, format)` becomes
`HistogramNode::new(input)`. Remove `?` from the constructors; retain `?` on `graph.attach(...)`.

## Verification

- Test-first: comprehensive rollback and statistics descriptor contracts were added before
  production changes. The stats test initially failed to compile against the old constructors;
  after implementation, an invalid public `AutoLevelsGpuConfig` literal exposed that the
  lower-level builder does not validate fields. Attach-time validation was added before mutation.
- `nix develop --command cargo fmt --all -- --check`: passed in the integrated API-unification verification.
- `nix develop --command cargo test -p motionforge-gpu graph_attach_rollback_covers_every_owned_resource_and_step_collection`:
  passed (1 test). The first compile exposed and corrected a borrow in the new fixture only.
- `nix develop --command cargo test -p motionforge-gpu`: passed, 99 tests across unit,
  allocation, host staging, ONNX graph, and segmented execution targets.
- `nix develop --command cargo test -p motionforge --test statistics_nodes`: passed, 9 tests.
- `nix develop --command cargo test -p motionforge --features onnx --test statistics_nodes`:
  passed, 9 tests.
- `nix develop --command cargo clippy -p motionforge --test statistics_nodes -- -D warnings`:
  passed.
- `nix develop --command cargo test -p motionforge`: passed default-feature unit, integration,
  and doc tests. The ONNX-only facade integration target correctly runs zero tests without the
  `onnx` feature after adding its crate-level feature gate.
- Fresh `nix develop --command cargo test -p motionforge --tests`: passed, 157 tests. ONNX-gated
  runtime/model/inference targets correctly ran zero tests without that feature.
- `nix develop --command cargo test -p motionforge --doc --features onnx`: passed (zero doc tests).
  A previous combined ONNX test invocation transiently failed rustdoc with `can't find crate for
  motionforge_wgpu`; the isolated doc invocation reproduced no failure.
- `nix develop --command cargo test -p motionforge --features onnx --tests`: passed, 162 tests.
  This includes the ONNX runtime/model facade tests, statistics nodes (9), Object Marker (27),
  Panorama (5), and the repaired ColorGrade, temporal-history, and BlendNode contracts. Feature-
  gated scientific targets ran zero tests because their separate feature was not enabled; this is
  an intentional feature selection, not an environmental skip.
- `nix develop --command cargo run -p motionforge-examples --bin classic-processing`: passed and
  generated the showcase outputs. This API-only change does not alter rendered pixels; no visual
  algorithm was changed.
- No GPU device execution was needed for rollback or statistics graph construction contracts.

## Decision

Normalize the three graph-node constructors. Graph-owned format and extent are derived at attach;
the standalone `GpuStatisticsGraphBuilder` remains explicit. Constructor validation errors now
surface from `RenderGraph::attach`, preserving typed graph and statistics errors and transactional
behavior. The change introduces no copies, passes, submissions, or backend work.
