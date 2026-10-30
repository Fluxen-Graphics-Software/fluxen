# Panorama coarse reducer decision

## Decision

Prototype one 256-lane workgroup in the existing coarse reducer pass. Do not add cross-workgroup
or multi-dispatch scratch stages in this slice. Each lane scans a deterministic linear stride of
the score map and maintains a lexicographic maximum `(score descending, row-major index ascending)`.
Reduce the peak in workgroup memory, then rescan each lane's stride with the existing toroidal
Chebyshev exclusion and reduce the runner-up. Lane zero writes the existing `(dx, dy, peak,
runner_up)` record. Every lane must reach every barrier; out-of-range elements use the existing
finite `-MAX` sentinel.

This preserves graph resources, output format, score arithmetic, public API, and pass count. It is
an experiment until strict Metal A/B demonstrates repeated full-path median and p95 improvement
without meaningful small-input regression. The 1024x1024 source case has a 256x256 score map
(65,536 entries), scanned twice per pair; N=9 gives 36 pair reductions. The score-map harness
currently verifies exact control values against a CPU reference for ties, wraparound, flat data,
partial extents, and deterministic negative scores.

## Rejected alternatives

Do not replace NCC with phase correlation: the checked-in shuffled fixture matched only 15/36
control pairs in the cached 64px case. Do not lower NCC samples or alter cooperative score
arithmetic: those experiments changed pair outcomes or ambiguity. Do not add a multi-pass hierarchy
until the one-pass candidate is measured; extra barriers dispatches multiply by 36 pair edges.

## Acceptance and rollback

The candidate must pass `panorama_reduction` exact GPU output checks, strict `panorama_node` GPU
tests, `make examples-quality`, and the visual oracle. Run the same Metal benchmark baseline and
candidate with at least 3 warmups and 11 samples at N=2/3/4/6/9 on 512px sources and N=9 on 1024px
sources, recording pass count, raw samples, median, p95, placement checksum, and pixel checksum.
The current benchmark reads layout but not final stitched pixels; add a pixel-readback timing or
report its absence and keep the existing semantic/pixel oracle. Revert the production candidate if
exactness fails or if repeated end-to-end measurements do not show a useful win.

## Ownership

The algorithm and WGSL remain under `crates/algorithms/panorama.rs` and
`crates/algorithms/shaders/panorama_unordered_coarse_reduce_wgsl.wgsl`. Tests stay behind the
existing `motionforge` facade in `crates/motionforge/tests/panorama_reduction.rs`. No public API,
backend routing, or provider-specific execution is introduced.
