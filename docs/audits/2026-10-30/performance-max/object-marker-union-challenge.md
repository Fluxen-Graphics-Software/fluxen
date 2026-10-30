# Object Marker tiled union-find candidate challenge

## Decision

Do not replace the current connected-component propagation with a converged tile-local
component/union solver under the existing API contract. The design is plausible for a new solver,
but it does not preserve the observable finite-budget recurrence and status word. No production
implementation is started.

## Contract blocker

`add_object_components_to_graph` accepts a bounded iteration count and returns one canonical
row-major label per foreground pixel plus status indicating whether the latest recurrence rounds
changed labels. The new strict GPU test
`gpu_object_components_preserve_finite_budget_on_one_tile_serpentine` compares every label after
one outer budget unit against an independent CPU implementation of the existing 30 local
synchronous rounds and asserts non-convergence.

A union-find solver can produce the same labels after convergence, but it necessarily has different
intermediate labels and a different convergence point. Keeping the same signature while changing
the meaning of `iterations` is a behavioral break. Replaying the legacy recurrence to recover the
old status would likely remove much of the speed benefit. The current optimization objective keeps
this finite-budget contract, so the drop-in proposal is rejected.

## Candidate design and bounds

A future design could assign local component IDs within each 16×16 tile, emit foreground
equivalences across tile edges/corners, hook roots monotonically toward the smallest global pixel
index, pointer-jump to closure, then expand each tile-local ID to the canonical one-based row-major
label. It must include diagonal tile-corner links for 8-connectivity and omit them for 4-connectivity.

One local-component slot per pixel (256 per tile) is the safe worst-case capacity. A 16×16 tile can
contain 64 isolated 8-connected pixels or 128 isolated 4-connected checkerboard pixels. At 1920×1080
there are 8,160 tiles; a 256-entry `u32` parent array per tile is about 8 MiB before edge maps,
canonical roots, and output. Any fixed edge capacity needs a proof and an explicit overflow result;
silent truncation is unacceptable. Union parent updates need race-safe monotone hooking and a
bounded convergence proof; WGSL cannot use a global spin barrier inside one dispatch.

The current 30 local rounds are not a proven upper bound for arbitrary induced foreground topology:
the new exact oracle contains a 16×16 one-pixel serpentine with 134 edges. A replacement must
label this and long cross-tile snakes exactly, or report a typed budget-exhaustion status.

## Falsifiers if the contract is deliberately revised

Before implementing a new converged solver, decide and document the semantic migration for
`iterations` and its status. Then add a CPU flood-fill oracle comparing every label/status for both
connectivities, checkerboards/capacity extrema, one- and multi-tile snakes, diagonal corner joins
and non-joins, partial tiles, 1×1, empty/full, and deterministic randomized masks. Compare low
budgets against the revised documented semantics. Run strict Metal benchmarks at 640×360 and
1920×1080, including graph construction, dispatches, intermediate memory, readback, median/p95, and
output equivalence.

## Literature boundary

GPU CCL papers motivate block-local labels, equivalence resolution, and pattern-diverse evaluation;
their CUDA measurements do not prove correctness or speed for this graph backend. Sources:

- Kalentev et al., https://doi.org/10.1016/j.jpdc.2010.10.012
- Asad et al., https://doi.org/10.1109/TIP.2018.2851445
- Bolelli et al., https://doi.org/10.1109/TPDS.2024.3434357
