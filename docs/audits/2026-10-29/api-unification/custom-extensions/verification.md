# Custom extension API disposition

## Verdict

The custom extension routes are separated by responsibility and already compose through one
`RenderGraph`. Keep `ShaderEffect`/`ShaderNode` for a simple unary shader, `EffectNode` with
`EffectContext` for reusable or temporal unary behavior, and `GraphNode` for named multi-resource,
multi-output, or custom graph operations. No new extension wrapper is needed.

## Evidence

- `ShaderEffect` uses the standard unary bindings (sampled input, storage output, uniform payload)
  and defaults to a 16x16x1 workgroup. It keeps shader source, identity, parameters, and dispatch
  shape explicit. Empty parameters and invalid shapes return typed `EffectError`s during graph
  construction; backend WGSL compilation and device binding limits remain execution-time errors.
- `ShaderNode` attaches the unary effect through `RenderGraph::attach`. `EffectContext` can declare
  extra sampled resources and explicit output descriptors for lower-level portable effect work.
  Neither path owns a backend or submits GPU work.
- `EffectNode` is object-safe and stateful, with reset and temporal requirements. `TemporalNode`
  checks for required history before building. Multi-input and multi-output work belongs to
  `GraphNode`, whose typed `Output` and `Error` preserve resource/result contracts.
- `RenderGraph::attach` checkpoints graph collection lengths before invoking `GraphNode::attach`
  and restores them on error. The checkpoint truncates append-only graph state without cloning
  existing upload payloads. Facade tests verify metadata for a custom node and rollback for a
  foreign graph-local texture ID.
- Facade-only tests cover custom shader declarations, `ShaderEffect` availability, and graph
  outputs; the custom shader example and verifier exercise observable pixels. The custom processor
  example demonstrates a handwritten `GraphNode` through the ordinary graph/session route.

## Retained boundaries

- `ShaderEffect`'s uniform payload is opaque bytes: Rust cannot prove its WGSL struct layout,
  alignment, or binding agreement. This is an explicit shader-author responsibility; adding a
  universal serialization/reflection layer would add machinery without a concrete shared schema.
- `ShaderNode` implements the standard unary binding convention. Arbitrary resource layouts require
  `EffectContext`/`ShaderPass` or a custom `GraphNode`; API docs should not imply reflection or
  automatic binding inference.
- Graph hazard validation does not compile WGSL or prove that shader bindings match declared
  resources. Shader module and pipeline creation are backend operations; this audit did not add a
  malformed-WGSL execution test, so it makes no claim about that runtime error's typed detail.
- `RenderGraph::attach` is the canonical transactional entry. Direct calls to an implementation's
  `GraphNode::attach` bypass the wrapper checkpoint; custom nodes should be attached through the
  graph API. The trait contract itself also requires failed implementations not to leave mutations.
- `EffectNode` is intentionally unary and stateful; independent resources and multiple outputs
  remain `GraphNode` territory. `EffectChain` remains a graph adapter, not another scheduler.

## Verification

Existing source evidence: `crates/motionforge/tests/direct_nodes.rs`,
`crates/motionforge/tests/public_api.rs`, `crates/fx/fx_tests.rs`, and
`crates/wgpu/backend_tests.rs`; runnable example coverage is in `examples/custom_shader`,
`examples/custom_processor`, and `examples/verify.rs`.

- `nix develop --command cargo test -p motionforge --test direct_nodes --test public_api --test graph_session` — 21 direct-node, 28 facade, and 24 session tests passed. This covers custom node declaration/rollback, custom shader facade access, and the ordinary extension runtime route.
- `nix develop --command cargo clippy -p motionforge --tests -- -D warnings` — passed.
