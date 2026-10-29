# Dense optical-flow output verification

## Test-first contract

The facade integration test was extended first to assert the desired `.texture`, typed vector and
confidence descriptors, format, resource dependencies, parameters, and workgroups. Its RED run
failed with compiler errors because the node still returned raw `TextureId`.

## Results

- `nix develop --command cargo test -p motionforge --test algorithm_nodes motion_nodes_preserve_explicit_input_topology_and_metadata` — passed.
- `MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo test -p motionforge-wgpu gpu_dense_optical_flow_matches_cpu_at_a_representative_pixel` — passed on the required GPU adapter; the RGBA32Float GPU sample matched the independent CPU flow reference within the existing tolerance.
- `cargo test -p motionforge-algorithms dense_optical_flow_estimates_a_small_translation` — passed; the current frame shifted right by one pixel produced positive `dx` near one.
- `cargo fmt --check` — passed after formatting.
- `nix develop --command cargo clippy -p motionforge --test algorithm_nodes -- -D warnings` — passed.
- Strict GPU and CPU sign checks confirm the documented direction and units. The change declares
  the same shader pass and resources; no backend or shader behavior changed.
- Existing independent CPU evidence: `dense_optical_flow_estimates_a_small_translation` in
  `crates/algorithms/algorithms_tests.rs` shifts the current fixture right by one pixel and asserts
  positive `dx` near one, near-zero `dy`, and normalized nonzero confidence.

## Consumer audit and migration

`rg` found `DenseOpticalFlowNode` used only by `crates/motionforge/tests/algorithm_nodes.rs` and the
public API snippet. The snippet now unwraps `.texture` for graph-resource use and demonstrates the
field/confidence descriptors. The direct algorithm builder and other graph APIs remain unchanged.

## Cost and boundary

The node still declares exactly the existing single Lucas–Kanade compute pass. Metadata is derived
from its output texture descriptor. No uploads, readbacks, extra copies, submissions, or new shader
work are introduced. The output texture remains available for downstream graph consumers.
