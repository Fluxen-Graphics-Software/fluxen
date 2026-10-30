# Object Marker theoretical-performance audit verification

## Result

No segmentation algorithm or shader changed in this slice. The facade now exposes independent
component and watershed iteration budgets; default values remain 256 and both retain the exact
existing finite-budget recurrence. Exact O(P) distance transform already meets the asymptotic work
lower bound; the remaining dominant graph structure is fixed-budget CCL and watershed propagation.
Replacing those passes requires a separately specified solver/execution contract.

The installed Apple Metal adapter passed strict GPU integration tests. The full Object Marker
release benchmark completed with 3 warmups and 11 samples. Labels-only medians were 50.019 ms and
51.996 ms at 640x360, and 223.401 ms and 232.969 ms at 1920x1080 (sparse/grid). Contour medians
were 58.612 ms and 59.095 ms at 640x360, and 291.235 ms and 301.692 ms at 1920x1080. Contour and
labels-only outputs were bitwise identical for all four fixtures. Raw samples and p95 values are
included in the paired command result recorded in the task transcript; see the table in
`decision.md` for medians and p95.

Test-first evidence: facade tests first failed to compile for the new independent budget fields,
then for `mask_source` and `cleanup_shape` before implementation. The passing facade plan test proves
3 component rounds create six CCL propagation passes, seven watershed rounds create seven
watershed passes, zero budgets reject transactionally, luminance/ellipse remain defaults, and
red-channel/rectangle settings change the exact morphology uniform fields. A strict Metal execution
with a pure-red foreground block proves luminance leaves it background while red-channel mode
detects and converges the component.

An independent-budget benchmark smoke run (3 warmups / 3 samples, Metal) tested component/watershed
budgets 256/128. The 640x360 sparse and grid fixtures completed with status 0; the Full HD sparse
fixture correctly failed with `InvalidLabelStatus { status: 1 }`, proving the reduced watershed
budget is insufficient for that topology. The 256/256 rerun completed all four fixtures with status
0 and bitwise-identical contour and labels-only labels. Its 3-sample medians were 52.324/52.948 ms
labels-only at 640x360 and 227.806/237.691 ms at Full HD (sparse/grid); contour medians were
57.645/59.554 ms and 297.991/313.329 ms respectively. These short smoke samples verify routing and
status handling, not a before/after speedup.

## Commands

- `nix develop --command env WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 cargo run -p motionforge-benchmarks --release --bin object_marker_pipeline` — passed; all four workloads produced nonempty labels, status 0, and matching contour/labels-only labels.
- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test -p motionforge --no-default-features --features wgpu --test object_marker_node -- --nocapture` — passed, 11/11; no GPU skips.
- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test -p motionforge --no-default-features --features wgpu --test object_marker -- --nocapture` — passed, 28/28; Metal contour executions included 640x360 and 1920x1080.
- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test -p motionforge --no-default-features --features wgpu --test object_marker_node gpu_object_marker_mask_source_selects_luminance_or_red_channel -- --nocapture` — passed on Metal; actual GPU output distinguishes the two source policies.
- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal make ci` — passed on the pointer-jump implementation: formatting, warnings-denied workspace Clippy, workspace/all-target tests, 69 WGPU backend tests, all registered examples and decoded-pixel verifier, and a fresh external facade consumer. Object Marker had 30 algorithm tests and 15 node tests; no GPU skips.
- `nix develop --command cargo fmt --check` — passed.
- `nix develop --command cargo clippy --workspace --all-targets -- -D warnings` — passed.
- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal make examples-quality` — passed before the final source/shape options; the subsequent strict `make ci` reran all examples and the verifier successfully against the final tree.

## Pointer-jump CCL experiment

The legacy synchronous solver remains the default. `ObjectMarkerComponentSolver::PointerJumping`
is opt-in and uses the same status word: zero means exact canonical labels, one means its configured
round budget ended while labels were still changing. The new graph builder has a focused plan
contract, and the facade test runs the full Object Marker node with both solvers and requires
bitwise-identical converged labels.

Test-first evidence: the new facade tests initially failed to compile because
`add_object_components_pointer_jump_to_graph` did not exist. After implementation, the strict GPU
test and full-node comparison passed on Metal. The independent CPU reference also passed every
one of the 65,536 possible 4x4 masks. Metal fixtures additionally covered empty/full masks,
checkerboards, an 8-connected diagonal, a one-tile snake, a cross-tile snake, fragmented partial
workgroups, and typed exhaustion. The 33x33 cross-tile snake exhausts at 24 rounds and converges at
48, demonstrating that this algorithm has no small universal round bound.

The full pipeline benchmark used 3 warmups and 11 samples. In the pointer-jump run, each fixture's
labels-only result was compared bit-for-bit with a synchronous 256-round reference in the same
command. All eight executions reported status 0 and exact label equality:

| Fixture | Sync reference median / p95 (ms) | Pointer jump median / p95 (ms) | Graph passes (sync → jump) |
|---|---:|---:|---:|
| Sparse 640x360 | 56.350 / 60.082 | 20.155 / 25.101 | 793 → 329 |
| Grid 640x360 | 87.447 / 96.978 | 20.063 / 21.421 | 793 → 329 |
| Sparse 1920x1080 | 248.719 / 266.014 | 56.363 / 59.091 | 793 → 329 |
| Grid 1920x1080 | 668.690 / 762.806 | 71.492 / 75.075 | 793 → 329 |

With contours enabled, pointer-jump medians were 31.338, 31.077, 146.424, and 153.717 ms for the
same fixture order, with p95 35.147, 33.698, 150.692, and 157.009 ms; graph passes were 376/376/
382/382 versus 840/840/846/846. A separate sequential synchronous contour run was highly noisy
(medians 113.691, 143.093, 556.136, and 796.994 ms), so the contour timings are directional rather
than a paired A/B claim. The benchmark runs were not interleaved, and GPU timing varied between
separate commands. Re-run interleaved on each target adapter before changing the default.

The object-marker showcase was run with pointer jumping. A 32-round override correctly returned
status 2 because a disk component had not converged; at 64 rounds the example completed with
status 0. Direct inspection of
`examples/object_marker/output/autosplit-contours-001.png` showed both touching disks intact and a
continuous separator contour, with no stray regions, clipping, or visible artifacts. The subsequent
`verify-examples` run passed all registered cases against this artifact set, including the
pointer-jump showcase pixels.

Commands:

- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test -p motionforge --no-default-features --features wgpu --test object_marker_node object_components_pointer_jump -- --nocapture` — passed on Metal.
- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test -p motionforge --no-default-features --features wgpu --test object_marker_node gpu_object_marker_mask_source_selects_luminance_or_red_channel -- --nocapture` — passed; full node outputs match for both solvers.
- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER=pointer-jump MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS=64 cargo run -p motionforge-examples --bin object-marker` — passed; generated the visual-oracle artifact.
- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo run -p motionforge-examples --bin verify-examples` — passed all registered pixel and semantic checks against the candidate artifact set.
- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER=pointer-jump MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS=24 MOTIONFORGE_OBJECT_MARKER_WATERSHED_ITERATIONS=256 MOTIONFORGE_OBJECT_MARKER_BENCH_SAMPLES=11 cargo run --release -p motionforge-benchmarks --bin object_marker_pipeline` — passed; all candidate statuses converged and all labels matched the synchronous reference.

## Universality and configurability verdict

The behavior is well-covered for current semantics, but the API is not universal. It accepts only
RGBA8 2D input; component, hole-fill, and watershed connectivity are fixed; Gaussian distance
smoothing is fixed at sigma 1; cleanup and peak radii are capped at 250; iteration budget is capped
at 4096; contour storage is capped at 2,796,202 pixels. Adapter-specific texture extent, buffer,
dispatch, allocation, and output-readback limits also apply. The test suite exercises finite
budgets, independent flood-fill/recurrence oracles, serpentine topology, contour capacity, and
large GPU resources, but does not establish support for other formats, 3D input, arbitrary
connectivity combinations, unbounded contours, or every GPU vendor.

No claim of a global theoretical latency maximum or universal backend support is made. CPU/GPU
papers provide candidate algorithm families, not proof that they are optimal on this WGSL/Metal
path. The Q=2 exact watershed candidate was previously measured slower end-to-end and remains
rejected. Further acceleration should begin with a separately benchmarked block-equivalence CCL
design and an independent watershed algorithm study.

## Visual oracle

The new pointer-jump WGSL path was inspected through the actual Object Marker example at a successful
64-round budget. `examples/object_marker/output/autosplit-contours-001.png` shows both touching disks
intact and a continuous green separator contour, without stray regions, clipping, or visible edge
artifacts. The verifier compared the artifact's decoded pixels and semantic contour assertions.
The full strict `make ci` passed before the final example-budget default changed from 32 to 64; the
example was then explicitly run at 64 and the full `verify-examples` command passed against those
outputs. The default synchronous visual path remains unchanged. Red-channel behavior was checked on
a chromatic GPU mask by exact labels/status; rectangle mode is covered by graph uniforms and shared
morphology GPU tests.
