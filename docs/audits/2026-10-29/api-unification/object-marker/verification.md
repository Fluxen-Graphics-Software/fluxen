# Object Marker verification

## Contract and implementation

`ObjectMarkerNode` declares the existing autosplit stages through `RenderGraph::attach`. Its defaults
match the example: threshold 128, radius-1 elliptical opening, peak radius 2, 256 iterations, and
labeled contour output. The output exposes one `labels_and_status` buffer plus optional contour
storage metadata; ring decoding remains an explicit post-readback operation.

The facade test was added before production implementation. Its first run failed to compile because
the node/error exports did not yet exist (RED). The final test checks that invalid iteration budget
returns the typed error before mutation and that the graph remains usable, validates the expected
label buffer size and contour linkage, and checks stage resource edges, shader identities, selected
parameters and workgroups, and propagation counts. It proves the configured peak radius and
iteration budget reach the composed stages. Independent low-level contracts are covered by
`elliptical_opening_declares_order_and_shape`, `gpu_distance_declares_two_graph_stages`,
`adaptive_threshold_declares_resource_and_uniform_contract`,
`gpu_watershed_reports_boundary_and_convergence`, and
`gpu_autosplit_pipeline_separates_touching_disks` in
`crates/motionforge/tests/object_marker.rs`.

## Verification results

- `cargo test -p motionforge --no-default-features --test object_marker_node`: passed, 1 test.
- `MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo test -p motionforge --test object_marker_node --test object_marker`:
  passed, 27 tests after the stronger graph contract assertions; GPU availability was mandatory and
  all existing Object Marker GPU tests executed.
- `cargo clippy -p motionforge --no-default-features --lib -- -D warnings`: passed.
- `cargo clippy -p motionforge --no-default-features --test object_marker_node -- -D warnings`:
  passed.
- `cargo fmt --check`: passed after formatting the shared workspace files.
- `nix develop --command make examples-quality`: not independently confirmed. A duplicate example-quality
  run already existed in the shared process list and was left running; this agent canceled its own
  duplicate run to avoid Cargo-lock contention. Generated Object Marker autosplit artifacts are present
  at `examples/object_marker/output/autosplit-001.png` and
  `examples/object_marker/output/autosplit-contours-001.png`; the verifier result for the remaining run
  must be confirmed by its owner.
- `nix develop --command cargo clippy -p motionforge --all-targets -- -D warnings`: blocked by concurrent
  Statistics API changes in `crates/motionforge/algorithm_nodes.rs` and stale `tests/statistics_nodes.rs`
  callers (constructor arity and error-variant mismatches). This does not involve Object Marker code.
  The targeted Object Marker test clippy passed separately; the successful library clippy includes
  the changed production module.

## Visual oracle

Inspected `examples/object_marker/input/autosplit-001.png`,
`examples/object_marker/output/autosplit-001.png`, and
`examples/object_marker/output/autosplit-contours-001.png`. The touching white disks become two
distinct, solid red/blue labels with a narrow shared boundary; both contours track the disk edges.
No extra blur, halos, clipping, color leakage, or partial-workgroup seams are visible. Also inspected
`input/holes-001.png`, `output/holes-001.png`, and `output/boundary-001.png` at the tiny fixture extent:
the interior hole is filled and the boundary remains a one-pixel outline; the tiny dimensions limit
fine visual assessment, while existing pixel/GPU assertions cover the behavior. No kernel changed.
