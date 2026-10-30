# Panorama parallel-reduction test design

## Observable boundary

`PanoramaNode` exposes stitched pixels and its public layout/status readback. Its coarse pair
reducer's intermediate `(dx, dy, peak, runner-up)` tuple is private. The existing facade GPU suite
already observes important downstream classifications: flat and periodic pairs remain ambiguous,
overlap just above 30% is accepted at the expected placement, the shuffled nine-source example
recovers caller-order poses, inconsistent cycles fail closed, and rendered pixels match a CPU
weighted-RGBA oracle.

These tests catch changed decisions and visible output, but they cannot prove bitwise equality of
the hidden peak/runner-up tuple. Do not claim raw reducer-bit parity from the facade suite alone.

## Implemented GPU contract

Added `crates/motionforge/tests/panorama_reduction.rs`, a facade-only GPU graph harness that
registers and executes the production coarse reduction shader with deterministic RGBA32Float score
maps. It reads the reducer's four-channel record and compares `dx`, `dy`, and the bit patterns of
peak and runner-up against an independent serial CPU implementation. No public diagnostic API was
added.

Cases include `1x1`, `2x3`, `7x5`, and `19x11`, covering an empty runner-up after wrapped-radius
exclusion, an all-flat map, equal edge maxima with the row-major winner, negative values, and
deterministic pseudo-random scores. The current production shader passed all exact comparisons on
the required Metal adapter:

```sh
MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge --no-default-features --features wgpu --test panorama_reduction -- --nocapture
```

Result: 1 passed, 0 failed; 4.71 seconds. NaN remains outside the reducer's finite NCC input
contract. The harness should be extended to execute every pass if a future implementation changes
the reducer into a multi-dispatch subgraph.

## Existing integration contracts to retain

Run `crates/motionforge/tests/panorama_node.rs` with required GPU. Its cases cover flat/repetitive
ambiguity, just-over-threshold overlap, 512px off-grid registration, nine shuffled sources, weak
false-edge rejection, and inconsistent redundant pair validation. `make examples-quality` checks
the checked-in panorama pixels and seams. Extend these only when a concrete untested public outcome
is identified; do not duplicate them to imply raw score verification.

## Performance falsifier

Benchmark baseline and candidate using the same Metal adapter, fixtures, graph, 3 warmups, and at
least 11 timed samples. Include layout and final output pixel readbacks. Report raw samples, median,
p95, pass count, registration time when measurable, and stable placement/pixel checksums. Accept a
parallel reducer only if all direct score-map cases match exactly, all existing public GPU cases
pass, and repeated N=9 full-path measurements show a win exceeding noise without meaningful
small-N regression. The single-thread pass count or a lower asymptotic reduction depth alone does
not demonstrate a speedup.

## Sources and implementation evidence

The current kernel is `crates/algorithms/shaders/panorama_unordered_coarse_reduce_wgsl.wgsl` and
executes one invocation that scans the score surface twice. `crates/algorithms/panorama.rs`
registers it once per unordered source pair. Existing facade coverage is in
`crates/motionforge/tests/panorama_node.rs`; complete-path measurements are in
`docs/audits/2026-10-30/performance-max/findings.md` and rejected candidate details are in
`docs/audits/2026-10-30/panorama-coarse-ncc-layout/verification.md`.
