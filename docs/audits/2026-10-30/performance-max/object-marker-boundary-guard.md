# Object Marker CCL boundary-guard candidate

## Decision

Reject the shader boundary guard and retain the original inter-tile neighbor loop. The candidate is
semantically exact and improves isolated component-stage timing, but repeated full-pipeline Metal
benchmarks did not show a stable end-to-end win; several measured paths regressed. The isolated
stage result alone is not sufficient to retain a change to a visual production path.

## Hypothesis and correctness

Only invocations at local X/Y coordinates 0 or 15 can read a neighbor from another 16x16 tile. The
candidate guarded the existing cross-tile neighbor loop with that condition, avoiding the loop for
tile-interior pixels. The boundary test was run against the exact multi-tile finite-budget CPU
recurrence and the existing one-tile serpentine, converged flood-fill, and partial-tile GPU cases.
All strict Metal tests passed with identical labels and status.

## Isolated stage measurements

Both runs used the same 3 warmups / 11 samples Metal stage benchmark, exact CPU outputs, source
graph, and budget:

| Extent | Original median / p95 | Boundary guard median / p95 | Change |
|---|---:|---:|---:|
| 640x360 | 21.888 / 23.750 ms | 19.899 / 23.518 ms | -9.1% |
| 1920x1080 | 103.679 / 104.780 ms | 92.222 / 93.355 ms | -11.0% |

## Complete-pipeline evidence

The matched benchmark used the same fixtures and compared 11-sample median GPU execution plus
readback at 640x360 and 1920x1080, with and without contours. Baseline A, candidate, baseline B,
candidate medians (milliseconds) were:

| Fixture | Output | Baseline A | Candidate | Baseline B | Candidate repeat |
|---|---|---:|---:|---:|---:|
| Sparse 640x360 | Labels | 50.606 | 55.331 | 50.230 | 58.070 |
| Grid 640x360 | Labels | 78.830 | 73.058 | 77.267 | 81.067 |
| Sparse 1920x1080 | Labels | 214.500 | 220.039 | 215.416 | 224.968 |
| Grid 1920x1080 | Labels | 418.935 | 418.198 | 455.973 | 456.822 |
| Sparse 640x360 | Contours | 58.597 | 54.490 | 57.876 | 64.725 |
| Grid 640x360 | Contours | 86.110 | 79.906 | 85.226 | 98.165 |
| Sparse 1920x1080 | Contours | 284.118 | 286.412 | 289.625 | 296.641 |
| Grid 1920x1080 | Contours | 486.854 | 492.914 | 486.560 | 527.647 |

Large run-to-run variation and contradictory before/after results mean the apparent isolated-stage
gain does not transfer reliably to the whole operation. The second candidate run regressed every
labels-only case against its adjacent baseline; both Full HD sparse cases regressed in both
candidate runs. Candidate contour medians were also mixed and regressed on repeated Full HD grid
measurements. No end-to-end performance win is established, so the shader was restored.

## Verification

- `gpu_object_components_preserve_cross_tile_finite_budget_recurrence`: required Metal, passed at
  budgets 1, 2, 3, and 5 with exact CPU label/status equality.
- `gpu_object_components` Metal tests: all four component tests passed for the candidate.
- `object_marker_pipeline` baseline and candidate: all four fixtures returned status 0, and labels
  from contour and labels-only paths were bitwise identical within each run.
- Production shader is back to the original neighbor loop. The exact multi-tile CPU recurrence test
  remains to guard future implementations.

## Next candidate

The component stage is still the largest isolated cost. Candidate work should target the recurrence
and static 256-pass schedule, not stop at a local instruction-count reduction. Any next solver must
retain the observable finite-budget result or explicitly introduce a separate convergence contract,
and it must win on complete sparse-object and fragmented-grid pipelines.
