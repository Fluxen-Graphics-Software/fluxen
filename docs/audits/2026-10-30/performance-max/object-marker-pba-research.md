# Object Marker PBA/PBA+ Research

## Scope and decision

This is a read-only algorithm study for the Object Marker distance transform. It compares the
current exact separable Felzenszwalb–Huttenlocher (FH) implementation with Parallel Banding
Algorithm (PBA/PBA+), and recommends a falsifiable prototype plan. No production files or
benchmarks were changed or run for this study.

**Recommendation:** PBA+ is a credible experimental candidate for a generalized rectangular
WGSL path, especially at Full HD, but available evidence does not justify replacing FH or asserting
it will be faster on Metal. Keep FH as the exact production baseline and test PBA+ behind an
experimental graph-lowering branch only after a stage-isolated benchmark and exact CPU oracle are
ready.

## Current MotionForge path

`add_object_distance_to_graph` selects the FH path when both axes are at most 2048, with the exact
scan path retained for larger extents. FH dispatches two graph passes:

1. One invocation per row performs left/right sweeps and stores horizontal squared distance.
2. One invocation per column builds/evaluates the vertical lower envelope and writes the final
   distance while preserving the foreground alpha contract.

The total algorithmic work is O(width × height), but each invocation walks a full row or column
serially. At 640×360, the row pass has only 360 workgroups, and the column pass has 1920 groups of
8 lanes whose lanes execute dependent per-column envelope work. This leaves a plausible occupancy
and SIMD-utilization opportunity for a pixel-parallel band algorithm. Conversely, FH has only two
global pass boundaries and compact O(P) scratch, which strongly favors it at small sizes.

Current complete graph plus readback medians on an M1 Pro Metal device show FH beats the previous
scan path by about 3.9–5.9% at 640×360 and 14.3–27.2% at 1920×1080 for the checked sparse/grid
fixtures. This is a full Object Marker pipeline benchmark, not a distance-stage measurement; the
whole graph takes roughly 47–476 ms depending on extent and mode, and contains hundreds of passes.
Therefore an EDT speedup must be measured separately and again end-to-end to establish whether it
matters to users.

## What the primary sources establish

- Cao et al., *Parallel Banding Algorithm to Compute Exact Distance Transform with the GPU*, I3D
  2010, present an exact EDT that partitions into bands and merges them, with linear total work,
  GPU parallelism, and regular memory access. The authors' source code uses transposes to make
  column-wise accesses coalesced.
- Zheng and Tan's PBA+ addendum reports that PBA+ fuses transpose work into phases 1 and 3 using
  workgroup shared memory, replaces repeated floating-point dominance comparisons with integer
  arithmetic, and changes phase 3 scheduling to avoid block-wide waiting. It also reports that a
  theoretically logarithmic prefix propagation was slower than a short loop plus one kernel launch
  for the tested parameter ranges. This is directly relevant to WGSL: minimizing dispatch count
  and synchronization can beat a lower asymptotic depth.
- PBA+ parameters (`m1`, `m2`, `m3`) were tuned per Nvidia GPU and input size. The published
  measurements are CUDA results on GTX 1070/980 Ti/1080 Ti, mostly square power-of-two extents;
  they are not evidence of a Metal/M1 Pro win. The author repository identifies itself as CUDA and
  publishes an MIT license.
- Felzenszwalb and Huttenlocher, *Distance Transforms of Sampled Functions*, Theory of Computing 8
  (2012), prove the exact lower-envelope transform with linear total work. MotionForge's FH path
  is therefore not an asymptotically inferior brute-force method; PBA+'s potential advantage is
  exposing more independent GPU work and improving access/coalescing, at the cost of more complex
  band reconciliation and often more synchronization or memory traffic.

Sources:

- Cao et al., original PBA paper: <https://doi.org/10.1145/1730804.1730818>
- NUS PBA page and PBA+ author addendum: <https://www.comp.nus.edu.sg/~tants/pba.html>
- PBA+ reference repository and license: <https://github.com/orzzzjq/Parallel-Banding-Algorithm-plus>
- Felzenszwalb and Huttenlocher: <https://doi.org/10.4086/toc.2012.v008a019>

## Rectangular WGSL feasibility

The algorithmic idea generalizes to rectangular dimensions: band heights and coordinates can be
computed independently from width and height, and workgroup bounds can use separate axis lengths.
The hard part is translating the authors' tuned CUDA topology, not a mathematical requirement that
the image be square. A WGSL implementation should avoid square padding: padding 1920×1080 to
2048² roughly doubles pixel work and storage; padding 640×360 to 1024² is about 4.55× the actual
pixel count. Such padding would likely erase the intended advantage.

A plausible exact rectangular design is:

1. **Band-local nearest-site phase:** process pixels in parallel within rectangular tiles/bands and
   encode nearest seed coordinates (or a sentinel). Use independent `width`, `height`, row stride,
   band counts, and edge guards. A workgroup-local tile transpose can write a transposed layout
   without a separate full-image transpose pass.
2. **Band merge / proximate-site phase:** compute the exact candidate sites required for each
   column across adjacent bands, using integer dominance tests and explicit bounds. Avoid global
   atomics and avoid iterative compact-and-repeat removal: the PBA+ authors describe a worst-case
   O(n log n) behavior for that simpler strategy.
3. **Distance evaluation phase:** independently evaluate each output pixel from the ordered
   candidate set and compute integer squared Euclidean distance, then convert once to `f32` and
   take the square root for the existing output contract.

This likely needs at least three dispatches; depending on how the phase-1 transpose and phase-2
compaction are lowered, it may need four or more. Every dispatch boundary adds scheduling and
intermediate traffic compared with FH's two passes. PBA+ reference code's fused transposes depend
on workgroup shared memory and a distinct input/output global buffer; WGSL can express workgroup
memory and barriers, but the exact tile shape and Metal occupancy limits must be measured rather
than copied from CUDA constants.

At 1920×1080, a 32-bit per-pixel site-coordinate buffer is about 15.8 MiB; two ping-pong site
buffers are about 31.6 MiB, before band-boundary records and output. A packed coordinate/sentinel
representation could reduce this, but bit budgets and sentinel states need checked arithmetic and
dimension limits. FH currently uses about 8.3 MiB row scratch, 16.6 MiB envelope scratch, a 31.6
MiB RGBA32Float intermediate, and a 31.6 MiB output. PBA+'s reported O(128n) extra top/bottom band
storage is small relative to the image for its own tuned configurations, but a WGSL generalization
may need extra ping-pong buffers. Memory traffic, not just capacity, is decisive.

The existing API boundary is suitable: PBA+ would remain graph passes registered by
`add_object_distance_to_graph`; it must not submit work itself, read back to CPU, or introduce a
backend-specific public API. Keep larger-than-2048 handling exact and observable. Do not silently
route unsupported rectangular sizes to an approximate algorithm.

## Performance hypotheses and risks

| Hypothesis | Why it could help | Main risk / falsifier |
| --- | --- | --- |
| Pixel-parallel band phases improve occupancy at Full HD | FH serializes each complete row/column in one invocation | More graph dispatches and global memory passes outweigh parallelism |
| Integer dominance and packed site coordinates reduce ALU/bandwidth | PBA+ uses integer comparisons and compact sites | WGSL integer instruction throughput or unpack cost is unfavorable on Metal |
| Fused tiled transpose improves coalescing | The author implementation explicitly uses transpose for coalesced column access and fuses it into phases | Tile barriers/shared-memory pressure reduce active workgroups; Metal compiler layout differs |
| PBA+ gains more at large sizes than 640×360 | Fixed dispatch overhead is amortized across more pixels | Object Marker total runtime is dominated by later graph passes; end-to-end gain is negligible |
| Tuning rectangular band parameters beats fixed square-derived constants | independent dimensions permit less wasted work | Highly mask-density-dependent candidate counts or degenerate bands cause variable runtime/overflow |

PBA+ cannot be called “maximum speed” from literature numbers alone. Published reference timings
are from older discrete Nvidia CUDA GPUs, while MotionForge runs WGSL on integrated Apple Metal.
Only a matched local benchmark on the target adapter can decide.

## Exact contract and falsification tests

Before production changes, extend or reuse the public-facade GPU oracle in
`crates/motionforge/tests/object_marker.rs`. Compare every RGBA32Float channel to an independent
CPU brute-force nearest-background EDT. Test at least:

- 1×1 all-foreground (infinite distance) and all-background (zero distance), 1×N and N×1;
- non-square partial workgroups such as 17×3, 31×33, 257×65, 640×360, and 1920×1080;
- dimensions around every band and tile boundary, including widths/heights not divisible by tile,
  band, or workgroup sizes;
- deterministic empty, singleton, dense, sparse, checkerboard, diagonal, and adversarial masks
  that create long candidate envelopes or dominance chains;
- red threshold boundary 127/128; output G/B zero, output alpha preserved, foreground/background
  policy unchanged, and exact distance tolerance explicitly chosen (prefer exact squared integer
  comparison before square-root tolerance);
- extents at/over the current 2048 routing boundary and all fallback metadata; no unsupported
  rectangular extent may silently use an approximation;
- graph metadata assertions for all pass shader identities, resources, bindings, parameters,
  workgroups, scratch capacities, and the absence of backend-specific execution or readback.

The proposal is falsified for production if any pixel differs from the CPU oracle, any accepted
dimension overflows coordinates/squared distances, Metal validation reports a workgroup race or
resource hazard, PBA+ regresses the full Object Marker pipeline, or repeated matched EDT timings
fail to show a stable win after warmups. A meaningful acceptance bar should require a repeatable
EDT-stage improvement and a non-regressing full graph result across both sparse and grid fixtures;
for a multi-pass algorithm, target at least 10% stage improvement and at least 3% end-to-end
improvement at Full HD before taking on its added complexity. Report median and p95 with run order
alternated to limit thermal/order bias.

## Recommended test-first prototype plan

1. Add a benchmark mode for **distance-only graph execution** using the same mask generator,
   adapter requirement, warmup/sample discipline, and readback path as
   `benchmarks/src/bin/object_marker_pipeline.rs`. Keep existing complete-graph cases and report
   both latency classes. Do not benchmark FH and PBA+ in long separate blocks; alternate the order.
2. Add PBA+ graph metadata and facade oracle tests first. The first test should fail because no PBA+
   lowering exists. Include adversarial rectangular dimensions and boundary dimensions before
   implementing the shaders.
3. Implement a neutral graph-only WGSL prototype with independent rectangular bounds, exact
   integer candidate comparisons, checked resource-size arithmetic, explicit no-background
   behavior, and typed/reachable existing output semantics. Retain FH as the runtime path until
   benchmark evidence is stable.
4. Run focused tests on Metal with `MOTIONFORGE_REQUIRE_GPU=1`, then run the backend-neutral wgpu
   CPU-oracle path when its adapter exists. Environmental skips must be reported as skips, not
   passes. Run `cargo fmt --check`, focused facade tests, and `make examples-quality` if production
   routing changes the visible Object Marker output.
5. Compare stage and complete graph results for 640×360 and 1920×1080 sparse/grid fixtures with
   repeated alternating runs, medians, p95, and exact output comparisons. Inspect representative
   output visually if routing changes. Promote only resolutions where PBA+ is demonstrably faster;
   otherwise retain FH and record the negative result.

Suggested commands after the implementation exists (not run as part of this read-only study):

```sh
MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge --test object_marker object_distance
MOTIONFORGE_REQUIRE_GPU=1 cargo run -p motionforge-benchmarks --bin object_marker_pipeline
MOTIONFORGE_REQUIRE_GPU=1 MOTIONFORGE_OBJECT_MARKER_BENCH_SAMPLES=21 cargo run -p motionforge-benchmarks --bin object_marker_pipeline
cargo fmt --check
make examples-quality
```

## Intake and limitations

Repository status, architecture, agent workflow, and analyst/challenger/test/algorithm/wgpu role
instructions were read. The current FH decision audit and the Object Marker implementation/tests
were inspected. No source was edited, and no benchmark or test was run, to avoid competing with
the active workspace verification.

The public PBA+ repository is CUDA-oriented. Its published page gives the algorithmic decisions,
parameter tables, performance data, and license, but the browser-rendered source view did not expose
the implementation files needed to verify every CUDA-specific dimension limit. Therefore this
report treats rectangular WGSL support as a feasible generalization that must be designed and
proved, not as a feature already supplied by the author code.
