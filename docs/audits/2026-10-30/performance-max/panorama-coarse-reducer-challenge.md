# Panorama coarse reducer challenge

## Verdict

The current `panorama_unordered_coarse_reduce_wgsl.wgsl` is a clear serial-work hotspot, but the
first experiment should preserve the one-dispatch graph shape. A multi-dispatch hierarchy is not
yet justified by the score-map sizes or end-to-end evidence.

At 1024x1024 source size, `COARSE_SCALE = 8` makes 128x128 thumbnails and a 256x256 score surface
(65,536 candidate scores). The reducer scans each score twice, or 131,072 reads per pair; at N=9,
36 pair reductions scan about 4.72 million score values. At 4096x4096 source size, the score surface
is 1024x1024 and each lane in a 256-lane one-workgroup candidate would scan 4096 entries per pass.
Use the actual source extent, not the fixed canvas extent, when extrapolating these counts.

## Findings

### Medium — extra global reduction passes may cost more than the serial scan

`crates/algorithms/panorama.rs` currently adds one `COARSE_REDUCE_SHADER` pass per pair with a
single `[1, 1, 1]` dispatch. Replacing it with tile partials, a global peak, masked runner-up
partials, and a final reduction would add several dependent graph dispatches and scratch resources
to every pair. With 36 pairs at N=9, dispatch overhead multiplies; the existing benchmark already
shows many per-pair graph passes. Measure the full N=2/3/4/6/9 paths before accepting any added
dispatches.

**Smallest correction:** first prototype a single 256-lane workgroup reduction. Each lane scans a
linear stride of the entire score map to produce a local `(score, row-major index)` maximum. A
workgroup barrier plus deterministic shared reduction selects the global peak; after the barrier,
the lanes rescan their stride, exclude the exact wrapped Chebyshev-radius neighborhood, reduce the
runner-up, and lane zero writes the existing RGBA control record. This preserves the existing
one-pass resource/graph topology, uses a small fixed shared-memory footprint, and exposes up to 256
way parallelism without requiring cross-workgroup synchronization.

**Falsifier:** benchmark the complete graph at the same warm-up/sample counts and verify lower
median and p95 at 512² and 1024², plus the largest supported extent. If one-workgroup loops become
too long at larger maps, only then test a hierarchical variant and include its extra pass count in
the comparison.

### High — peak ties must keep the current row-major winner exactly

The serial code uses strict `score > peak`, then on exact equality selects the earlier row-major
coordinate. A parallel reduction that only reduces scores or lets workgroup scheduling choose the
winner can change `(dx,dy)` on flat, periodic, or repeated-texture maps, which affects ambiguity
classification and downstream graph decisions.

**Smallest correction:** reduce the lexicographic key `(-score, linear_index)` by explicit
comparison: greater score wins, exact equal score selects the lower linear index. Keep the sampled
`f32` score unchanged and write that exact loaded value; do not average, sum, or recompute scores.

**Falsifier:** strict GPU compare the complete four-channel registration record bitwise against an
independent CPU reducer on all checked-in pair controls, including all-equal, periodic, tied maxima,
and deterministic random finite score maps.

### High — runner-up filtering uses wrapped Chebyshev distance around the selected peak

The current second scan excludes every score whose toroidal coordinate distance is within
`params.radius` in the max norm. A non-wrapped radius, Manhattan distance, or exclusion around a
tile-local peak changes ambiguity ratios, particularly for peaks near map edges. The runner-up is
the maximum remaining score; it does not need a coordinate tie-break.

**Smallest correction:** use the exact existing expression for `wrapped_dx`, `wrapped_dy`, and
`max(wrapped_dx, wrapped_dy) <= radius` after the global peak is fixed. Preserve the `-MAX` initial
value when no candidate survives.

**Falsifier:** include edge peaks, dimensions smaller than the suppression diameter, invalid
sentinel candidates, and multiple equal runner-up values in the bitwise CPU/GPU contract.

### Medium — barriers and tails are correctness-sensitive

One workgroup can cover non-power-of-two score extents by linear-stride loops, but every invocation
must reach every workgroup barrier. Tail invocations must contribute the exact identity value and a
non-winning index rather than return early. Current production coarse extents are derived from
source dimensions divisible by eight; they are not guaranteed power-of-two.

**Smallest correction:** use a fixed workgroup size, identity initialization for out-of-range
lanes, and uniform barriers outside conditionals. Validate with non-power-of-two maps and
dimensions requiring partial final strides.

## Scope and limits

The reducer only reads finite NCC scores produced from RGBA8 textures. The NCC shader returns a
finite sentinel for invalid overlap or low texture, so NaN behavior is not part of the current
input domain. Keep checking this premise if input formats or scoring math change. A group-wide
reduction preserves exact sampled score bits; floating-point aggregation is unnecessary.

This is a candidate review, not proof of a speedup. Required evidence is a Metal GPU A/B, exact
pair-control oracle, full graph timings including placement readback, pass/resource accounting,
and the panorama pixel/seam oracle. The existing benchmark excludes final stitched-image readback,
so it cannot alone establish complete artifact latency.
