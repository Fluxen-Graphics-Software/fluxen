# Object Marker 8-connected local-label cap decision

## Challenge result: rejected

The proposed 30→15 cap is unsafe for arbitrary masks. The 15-step Chebyshev diameter applies to a
fully occupied 16×16 grid, but the foreground mask creates an induced graph with holes and narrow
paths. The added one-pixel serpentine contains 135 foreground pixels and has a 134-edge path
within one tile.
No external-tile seed shortens propagation in that case. Capping local relaxation at 15 can change
intermediate labels and the observable convergence status for a finite public iteration budget.
Dense tiles may already use the `changed` early exit, so the expected speed benefit is also
uncertain.

No production change is authorized by this decision. Add the single-tile serpentine to the
independent component GPU oracle and explicitly retain the 4-connected hole-fill coverage. A cap
candidate may be reconsidered only with an algorithmic proof that accounts for foreground topology,
exact labels/status at every supported budget, and a full Metal benchmark win.

## Correctness and benchmark baseline

`gpu_object_components_match_independent_eight_connected_flood_fill` compares converged labels and
status against a CPU flood-fill oracle. Extend it with a single-tile serpentine and tile-boundary
fixtures; low iteration budgets need the staged CPU recurrence to compare intermediate labels/status
exactly. Retain the hole-fill four-connectivity tests and verify its 30-round path remains unchanged.

The pre-change 3-warmup/11-sample full Object Marker baseline (M1 Pro Metal, release, default
budget 256) is in `watershed-qstep-decision.md`; the execution medians were 48.644–86.736 ms at
640×360 and 215.089–506.975 ms at 1920×1080, depending on output and mask. Reuse its exact sparse
objects/grid-islands inputs. Compare all labels, statuses, rings, median/p95, and raw samples.
Keep the cap only if repeated full-pipeline measurements improve without p95 regression; a local
iteration bound or source inspection alone is not performance evidence.

## Test-first evidence

Added a full 16×16 tile and a full 19×17 partial-tile mask to
`gpu_object_components_match_independent_eight_connected_flood_fill`. Added
`gpu_object_components_preserve_finite_budget_on_one_tile_serpentine`, which executes one global
iteration and compares every output label with an independent CPU implementation of the current
30 synchronous local relaxation rounds; it also asserts status 1. This specifically observes the
finite-budget behavior that a 15-round cap would change. Existing 4-connected hole-fill coverage
was not changed.

Strict Metal runs before any production change:

```sh
MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge --no-default-features --features wgpu \
  --test object_marker_node gpu_object_components_preserve_finite_budget_on_one_tile_serpentine -- --nocapture
MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge --no-default-features --features wgpu \
  --test object_marker_node gpu_object_components_match_independent_eight_connected_flood_fill -- --nocapture
MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge --no-default-features --features wgpu \
  --test object_marker gpu_hole_fill_uses_four_connected_background -- --nocapture
```

Results: all three tests passed (1/1 each); `cargo fmt --all -- --check` passed. The tests cover the
legacy implementation and serve as exactness guards for any future topology-aware replacement.

## Risks and rejected approaches

The graph still statically schedules all global propagation passes. Q=2 tiled watershed was exact
but made the full path 11.7–26.7% slower, demonstrating that fewer dispatches do not guarantee a
faster pipeline. Block-based GPU CCL papers are candidate sources, not Metal performance evidence.
The next larger design is local component IDs plus compact cross-tile equivalence merging, with
explicit handling for multiple foreground components per tile and deterministic canonical labels.

Primary sources and applicability notes: Kalentev et al.,
https://doi.org/10.1016/j.jpdc.2010.10.012; Bolelli et al.,
https://doi.org/10.1109/TPDS.2024.3434357; Asad et al.,
https://doi.org/10.1109/TIP.2018.2851445. These support alternative GPU CCL designs but do not
prove this fixed local-round cap is faster on Metal.
