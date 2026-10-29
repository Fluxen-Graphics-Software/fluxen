# Spatial effects API disposition

## Audit outcome

The canonical `BlurNode`, `SobelNode`, `SharpenNode`, translation warp, bilinear warp, affine warp,
and projective warp constructors already use graph-local `TextureId`s and typed operation configs.
They do not ask callers to repeat input width, height, or format: each operation reads that metadata
from `RenderGraph`. The examples and direct-node facade tests use this concise pattern. No geometry
arguments were safe to remove from these constructors.

A concrete affine geometry gap remained. The canonical `AffineWarpNode::new(input, transform)` used
the input extent, while the same existing `AffineWarp` operation exposed
`add_to_graph_with_extent(graph, input, output_extent)` for crop/canvas changes. Callers had to
leave the canonical `graph.attach(node)` route to use that existing behavior. Added
`AffineWarpNode::with_output_extent(Extent)` as an operation-specific option. The default still
uses the input descriptor; only callers requesting a different output geometry supply an extent.
This does not add a pass, intermediate, copy, submission, or backend dependency.

Other possible changes were rejected for this slice:

- No general resize/crop/flip graph-node family was added. Existing host geometry functions have
  explicit buffer-and-extent contracts, and no additional GPU geometry use case was evidenced by the
  audit or current examples.
- No explicit output extent was added to translation, bilinear, or projective warp nodes. Those
  existing operations preserve extent, and a geometry override needs its own proven semantics.
- No duplicate width/height/format parameters were removed because the canonical unary nodes already
  derive them from graph resources.

## Test-first contract

Added facade tests in `crates/motionforge/tests/affine_warp_extent.rs` before implementation. The red
run failed to compile because `AffineWarpNode` did not provide `with_output_extent`. The tests now
cover:

- explicit 37x29 input and 31x23 output descriptors;
- affine shader identity, input/output resource edges, full dimension and transform parameter bytes,
  and 2x2 workgroups;
- default output extent inferred from the input;
- typed rejection of RGBA32Float input and transactional graph rollback;
- existing direct-algorithm explicit-extent and CPU-reference tests.

## Verification

- Test-first RED:
  `cargo test -p motionforge --no-default-features --features wgpu --test affine_warp_extent`
  failed to compile because `AffineWarpNode::with_output_extent` was absent.
- `cargo test -p motionforge --no-default-features --features wgpu --test affine_warp_extent --test direct_nodes`
  passed: 5 affine-extent/CPU-reference contracts and 16 direct-node contracts.
- `cargo clippy -p motionforge --no-default-features --features wgpu --test affine_warp_extent --test direct_nodes -- -D warnings`
  passed.
- `cargo fmt --all -- --check` passed. This required formatting one pre-existing line wrap in
  `crates/motionforge/tests/panorama_facade.rs`; no semantics changed there.
- GPU backend execution and visual-oracle inspection were not rerun. The node delegates to the
  same `AffineWarp::add_to_graph_with_extent` path already used by the underlying algorithm, and
  this change adds no shader or pixel behavior. Existing `crates/wgpu/backend_tests.rs` tests cover
  affine GPU execution against the CPU reference for matching and distinct partial-workgroup
  extents, but that backend suite was not executed in this slice.
- Existing `crates/wgpu/backend_tests.rs` contains independent GPU tests for same-extent affine
  warp and a distinct partial-workgroup output extent. They exercise the underlying low-level path;
  they were not run as part of this API-only adapter change.

## API and performance boundary

`AffineWarpNode::new(input, transform)` preserves existing behavior and derives the output extent.
`AffineWarpNode::new(input, transform).with_output_extent(extent)` is an additive pre-1.0 graph
configuration. It routes to the existing low-level graph declaration and therefore retains its one
compute pass, shader, sampling behavior, and typed `EffectError::Graph` rejection contract. The API
guide documents when to use the explicit extent. CPU warp references and host crop/resize operations
remain direct algorithm calls.
