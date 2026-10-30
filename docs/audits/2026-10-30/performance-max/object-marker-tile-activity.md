# Object Marker tile-activity candidate decision

## Decision

Reject tile-activity tracking as the default CCL implementation. It preserves exact finite-budget
outputs, but matched Metal measurements show material regressions for large connected objects and
in the complete pipeline. The production path has been restored to the original recurrence. Keep
the new multi-tile finite-budget CPU oracle as regression coverage for later CCL work.

## Correctness contract

The candidate stored a changed flag for each 16x16 workgroup and skipped a workgroup when it and its
neighbors were inactive. A new independent CPU recurrence compared every label and final status on a
33x33 cross-tile fixture at budgets 1, 2, 3, and 5. Strict Metal GPU results matched all labels and
status. Existing one-tile serpentine and converged flood-fill tests also passed. Correctness was not
the reason for rejection.

## Matched results

The candidate and original paths used the same release binary setup, Apple M1 Pro Metal adapter,
3 warmups, 11 measured samples, 256 component/watershed budgets, source fixtures, CPU output checks,
and graph/readback boundaries. The candidate was measured first, then the original shader and graph
builder were restored and measured. Only the per-tile activity buffers and skip/accounting code
differed.

### Isolated CCL stage

| Extent | Original median / p95 | Tile activity median / p95 | Change in median |
|---|---:|---:|---:|
| 640x360 | 21.888 / 23.750 ms | 23.608 / 24.724 ms | +7.9% |
| 1920x1080 | 103.679 / 104.780 ms | 110.250 / 111.600 ms | +6.3% |

### Complete Object Marker graph plus readback

| Fixture | Output | Original median | Tile activity median | Change |
|---|---|---:|---:|---:|
| Sparse 640x360 | Labels | 50.606 ms | 60.618 ms | +19.8% |
| Grid 640x360 | Labels | 78.830 ms | 63.122 ms | -19.9% |
| Sparse 1920x1080 | Labels | 214.500 ms | 254.940 ms | +18.9% |
| Grid 1920x1080 | Labels | 418.935 ms | 266.500 ms | -36.4% |
| Sparse 640x360 | Contours | 58.597 ms | 68.699 ms | +17.2% |
| Grid 640x360 | Contours | 86.110 ms | 71.510 ms | -17.0% |
| Sparse 1920x1080 | Contours | 284.118 ms | 341.836 ms | +20.3% |
| Grid 1920x1080 | Contours | 486.854 ms | 353.922 ms | -27.3% |

The tiled skip helps many compact components but hurts the sparse large-object fixture. It is not a
safe unconditional default. The existing API has no measured topology descriptor that can select a
profitable route without performing additional GPU work, and adding a speculative selector would
not make the candidate faster on its own.

## Verification and next direction

- `gpu_object_components_preserve_cross_tile_finite_budget_recurrence`: passed on required Metal
  for budgets 1, 2, 3, and 5; exact labels and status matched the independent CPU recurrence.
- `object_marker_pipeline` with each implementation: all four fixtures completed at status 0;
  labels-only and contour labels were bitwise identical within each run.
- The tile-activity implementation and its graph-shape test have been removed from production.
- The finite-budget CPU oracle remains for future optimizations.

The next candidate should reduce work in the existing CCL kernel without allocating activity maps
or changing schedule semantics. Any candidate must beat the original implementation on both sparse
large-object and fragmented-grid workloads and improve the complete graph, not only the isolated
stage. Block-local union/equivalence remains a separate convergence-contract design because it
does not preserve the current finite-budget recurrence.
