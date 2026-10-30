# Exact Q=2 watershed decision

## Decision

Prototype two synchronous four-neighbor watershed recurrence steps inside a workgroup tile with a
two-pixel halo. Keep the existing global propagation shader for the tail: group only
`floor((budget - 2) / 2)` pairs of iterations when `budget > 2`, then execute the remaining two or
three rounds with the old shader. This preserves the final `current` and `previous` states consumed
by the convergence check. Budgets 1 and 2 stay entirely on the existing path. Do not import the
block-asynchronous literature algorithm; in-place or asynchronous updates would change collision
semantics.

Each tile must load a stable snapshot, ping-pong workgroup arrays for both internal rounds, update
only the shrinking region with sufficient halo, preserve conflict sentinel `u32::MAX`, and have
all lanes reach every barrier. Image coordinates outside the frame behave as absent neighbors.
No new public type or alternate API is introduced; the optimization stays inside
`add_object_watershed_to_graph` and its WGSL lowering.

## Baseline and correctness gate

The test-first strict Metal contract `gpu_object_watershed_matches_synchronous_cpu_reference_across_tiles_and_budgets`
compares every output label and status word against an independent CPU recurrence for nine masks
and budgets 1, 2, 3, 5, and 64. It passed on the pre-change graph. It covers partial 16x16 tiles,
long and narrow channels, two/three-front collisions, disconnected, empty/full, and deterministic
irregular masks.

Before this optimization, the required Metal Object Marker benchmark (3 warmups, 11 samples,
budget 256) measured the full graph plus output readback as follows:

| Fixture | Contours median / p95 | Labels-only median / p95 | Passes contour / labels |
| --- | ---: | ---: | ---: |
| Sparse 640x360 | 58.789 / 62.043 ms | 48.644 / 50.050 ms | 840 / 793 |
| Grid 640x360 | 86.736 / 89.281 ms | 75.066 / 76.136 ms | 840 / 793 |
| Sparse 1920x1080 | 307.568 / 333.609 ms | 215.089 / 217.243 ms | 846 / 793 |
| Grid 1920x1080 | 506.975 / 535.619 ms | 390.795 / 422.678 ms | 846 / 793 |

The fixture and iteration budget are unchanged; label output matched between labels-only and contour
modes. At most the watershed portion is reduced: 256 propagation passes become 129, so the total
graph does not halve because two component-labeling stages remain unchanged.

## Acceptance

Run the exact CPU-oracle contract and the full strict GPU test suite. Run the same 3-warmup,
11-sample benchmark on all four extent/pattern pairs and both output modes. Record exact labels,
status, pass count, median, p95, decode/readback, and complete graph time. Keep Q=2 only if all
labels/status match and repeated full-pipeline runs improve without a meaningful small-input or p95
regression. Otherwise revert the grouped path and preserve the oracle as future coverage.

After acceptance, run `make examples-quality` and inspect Object Marker output and edge artifacts
with the visual oracle. The present operation has no changed public contract or visual target.

## Q=2 prototype result: rejected

The exact test passed, but the 11-sample Metal benchmark showed a repeatable slowdown in all eight
extent/pattern/output combinations. The implementation reduced 256 propagation rounds to 129
watershed passes (overall contour passes 840/846→713/719; labels-only 793→666), but the additional
workgroup-memory traffic and barriers cost more than the saved global dispatches.

| Fixture | Mode | Legacy median / p95 ms | Q=2 median / p95 ms | Median regression |
| --- | --- | ---: | ---: | ---: |
| Sparse 640x360 | Contours | 58.789 / 62.043 | 73.099 / 75.348 | 24.3% slower |
| Sparse 640x360 | Labels | 48.644 / 50.050 | 60.200 / 62.095 | 23.8% slower |
| Grid 640x360 | Contours | 86.736 / 89.281 | 109.895 / 125.510 | 26.7% slower |
| Grid 640x360 | Labels | 75.066 / 76.136 | 83.823 / 88.956 | 11.7% slower |
| Sparse 1920x1080 | Contours | 307.568 / 333.609 | 367.375 / 369.403 | 19.5% slower |
| Sparse 1920x1080 | Labels | 215.089 / 217.243 | 267.213 / 269.936 | 24.2% slower |
| Grid 1920x1080 | Contours | 506.975 / 535.619 | 569.056 / 574.116 | 12.2% slower |
| Grid 1920x1080 | Labels | 390.795 / 422.678 | 455.416 / 477.144 | 16.5% slower |

All labels-only and contour labels matched; status was converged and ring/label counts were
unchanged. Because latency regressed at both resolutions and p95 also regressed, the Q=2 production
shader and graph lowering were reverted. The exact CPU-oracle GPU contract remains as reusable
coverage. A larger Q or different tiling scheme needs a fresh stage-level hypothesis and must beat
the legacy path before replacing it.

Raw milliseconds from each 11-sample run, in benchmark output order:

```text
baseline sparse 640 contours: [58.479583, 62.042542, 59.436667, 59.743833, 58.484042, 61.579583, 59.517958, 58.682708, 58.789125, 58.141, 57.479542]
Q=2 sparse 640 contours:      [70.065458, 74.700333, 70.353208, 74.556667, 75.348084, 73.970541, 73.098541, 72.108709, 71.720291, 74.353833, 71.768792]
baseline sparse 640 labels:   [48.543167, 47.992541, 48.967041, 47.748042, 49.133375, 48.095708, 48.718041, 48.643958, 48.268250, 50.050375, 48.715792]
Q=2 sparse 640 labels:        [59.449375, 62.094625, 58.800291, 59.332667, 58.669709, 60.200375, 60.422792, 60.463125, 57.399917, 61.824375, 60.225791]
baseline grid 640 contours:   [86.168250, 86.081792, 87.490625, 87.029542, 86.582459, 89.281375, 86.736375, 85.801667, 87.323500, 86.930833, 86.419209]
Q=2 grid 640 contours:        [107.325417, 109.895084, 123.270584, 125.510375, 122.148917, 107.035792, 111.419250, 117.781083, 105.711333, 105.711167, 103.277791]
baseline grid 640 labels:     [76.135584, 75.981750, 74.411791, 74.806291, 76.133959, 75.872875, 75.066333, 75.658042, 74.203041, 72.953083, 73.226334]
Q=2 grid 640 labels:          [88.956417, 88.755667, 87.369291, 83.751041, 87.899541, 87.421875, 83.822708, 79.533583, 82.222332, 79.083584, 78.834417]
baseline sparse 1920 contours:[304.912416, 303.531625, 305.619625, 307.067375, 317.298500, 309.184000, 313.152750, 307.567666, 303.019750, 333.609000, 315.551417]
Q=2 sparse 1920 contours:     [367.375041, 363.230708, 368.341667, 365.979375, 367.058875, 365.157292, 363.791875, 368.280959, 369.403291, 369.345875, 368.535167]
baseline sparse 1920 labels:  [213.233583, 215.167042, 210.966666, 213.804458, 216.710083, 217.243291, 215.089000, 211.957750, 216.435750, 214.918708, 216.406333]
Q=2 sparse 1920 labels:       [267.328958, 267.212959, 268.373707, 268.138458, 262.215833, 268.238875, 263.185083, 265.852416, 263.494750, 265.172500, 269.935917]
baseline grid 1920 contours:  [501.816166, 502.148291, 506.975417, 504.150500, 508.141207, 510.400375, 535.619333, 521.215291, 520.365209, 505.589041, 475.852457]
Q=2 grid 1920 contours:       [573.178125, 568.600208, 560.898334, 555.999792, 549.311625, 569.055750, 573.404041, 568.545792, 571.847333, 573.278875, 574.115541]
baseline grid 1920 labels:    [386.135875, 383.028500, 391.305500, 390.241833, 390.794792, 418.007625, 385.921417, 388.702000, 418.504125, 419.071250, 422.677958]
Q=2 grid 1920 labels:         [477.144125, 457.809208, 470.464916, 465.708000, 455.416375, 454.606958, 450.933458, 449.270916, 453.779500, 457.442000, 454.870500]
```

Command for both profiles: `MOTIONFORGE_REQUIRE_GPU=1 MOTIONFORGE_OBJECT_MARKER_BENCH_SAMPLES=11 cargo run --release -p motionforge-benchmarks --bin object_marker_pipeline`; three warmups are fixed by the harness. Both runs used the Apple M1 Pro Metal adapter and the same release workspace state apart from the Q=2 prototype.

## Literature

Block-asynchronous GPU watershed papers motivate reducing global barriers but are not a drop-in
semantic match. The local Q-step implementation remains synchronous and must pass exact seam
checks. Primary references: Quesada-Barriuso et al.,
https://doi.org/10.1016/j.compeleceng.2013.04.020 and
https://doi.org/10.1109/ISPA.2012.19. Detailed implementation analysis is in
`object-marker-pipeline-analysis.md`; test coverage is in `watershed-qstep-test-design.md`.
