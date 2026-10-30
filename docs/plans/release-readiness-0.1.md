# MotionForge 0.1 Readiness and Performance Plan

## Goal

Make the documented 0.1 scope dependable and as fast as evidence supports. Preserve the graph-first
facade and backend-neutral boundaries. Optimize end-to-end work, including copies and synchronization,
instead of treating GPU dispatch as an end in itself.

The detailed starting audit is `docs/audits/2026-10-29/release-readiness-0.1/report.md`.
The broader cross-library performance comparison is tracked separately in
[`performance-competitiveness.md`](performance-competitiveness.md).

## Progress

| Package | State | Evidence |
| --- | --- | --- |
| P0 — scalable scientific distance transform | Implemented and integrated gates pass | Workspace tests include 11/11 focused facade cases, exhaustive 3x3 masks, independent brute-force oracle, and 1024x768 ordinary/extreme-anisotropy analytic fixtures. Old 1024x768 implementation exceeded a 5-second timeout. `make ci` and strict-GPU workspace tests passed. |
| P1 — supported contract documentation | Updated and coordinator reviewed | README, examples README, roadmap, status, public API, benchmark notes, and this plan were reconciled against current APIs and evidence. |
| P2 — packaging and release gates | Blocked for crates.io release; local validation passes | Fresh external facade consumer passed. `cargo package -p motionforge --no-verify --allow-dirty` fails because `motionforge-algorithms` is not published; the facade's sibling implementation crates must be published first or the project must choose Git/workspace distribution. No hosted CI workflow is configured; `make ci` is locally reproducible. |
| P3 — GPU-heavy feature profiling | Panorama/Object Marker measured; scientific tables and components optimized; ONNX host conversion optimized; Multifocus and representative ONNX profiling continue | Panorama source feature reuse gives about 15.8x over the old N=9 512² baseline; the nine-source 1024² shuffled placement test passes. A coarse-luminance cache experiment was rejected because it failed to show a reliable win at both resolutions. Object Marker now reads one-third fewer contour bytes and removes the repeated area buffer; strict GPU fixtures and the example gate pass. Scientific 2D/3D region measurement is one-pass; 2D/3D component traversal avoids one heap vector per visited cell and measured 1.7–2.5x faster on checked patterns. ONNX model-bound graph calls borrow aligned F32 input bytes, eliminating a 3.69 MB temporary conversion buffer per 640x360 call; a matched run measured 0.423→0.331 ms provider-call median, but full staged timing is too noisy for a speedup claim. Multifocus profiles show four expensive CPU fallback pairs; representative ONNX model benchmarks remain open. |

Multifocus and representative ONNX follow-up: current evidence does not yet justify broad
algorithm or provider rewrites. The
Multifocus profile measured four of 14 pairs at 0.505–0.632 s each on eight workers; the other ten
were 0.059–0.062 s. A concurrent batch measured 0.966 s median / 1.409 s p95. The deterministic
phase-seeded synthetic case took 75.4 ms, while rotation-plus-scale fallback took 265.7 ms. The
exhaustive search evaluates about 301,401 coarse transform candidates at 160x120. GPU registration
would need a staged result/replan boundary because crop dimensions and warp declarations are
currently resolved synchronously before graph execution. ONNX's synthetic Add+ReLU case measures
0.85–0.87 ms provider-only versus 7.4–10.4 ms end-to-end, with 7,372,800 B readback, 3,686,400 B
upload, two GPU submissions, and three host copies. A safe aligned-input path now removes the
temporary 3,686,400-byte F32 conversion buffer in model-bound graph execution, with an owned
native-endian fallback for unaligned bytes. A matched run reduced provider-call median from
0.423 ms to 0.331 ms and conversion from 127 us to below 1 us at displayed precision; full staged
medians were 7.708 ms and 6.889 ms, but host variance is too large to claim a reliable end-to-end
latency improvement. Broader representative model/provider measurements remain open; no
provider-native or physical zero-copy claim is supported. Details are in `benchmarks/README.md`
and `docs/audits/2026-10-29/release-readiness-0.1/onnx-borrowed-input.md`. Connected-component
traversal now enumerates 2D/3D neighbors in place instead of allocating a small `Vec` for every
visited cell; deterministic oracle coverage and exact benchmark comparisons passed. The measured
results are 1.7–2.5x for three 512x512 2D patterns and 1.17x for a 64x64x16 3D pattern. See
`docs/audits/2026-10-29/release-readiness-0.1/connected-components.md`.

The checked feature configurations so far are `--no-default-features`, `wgpu` only, `onnx` only,
`metal` only, the default workspace configuration, and the external `wgpu,scientific` facade
consumer. Provider-specific ONNX accelerators and the complete optional IO feature combinations
still need a release matrix.

The first release benchmark on Apple M1 Pro / Darwin arm64, five-sample release medians, measured
1920x1080 at 11.7 ms (single seed), 11.7 ms (sparse grid), and 23.2 ms (checkerboard). The exact
large-fixture test suite completes in 0.36 s after adding both dominant-axis extreme-spacing cases.
The algorithm uses O(P) work for ordinary and extreme finite anisotropy; the extreme path chooses
nearest active dominant-axis lines and evaluates both equidistant candidates before measuring the
other axis.

Panorama's optimized N=9 case (512x512 sources, 896x896 canvas) measures 799.689 ms versus
12,615.878 ms in the recorded baseline, about 15.8x faster. It adds nine feature passes and 18 MiB
of graph-local storage, retains one submission, and keeps the same 9,437,184 upload bytes and
88-byte layout readback. Strict GPU panorama tests passed 22/22; `make examples-quality` passed its
independent weighted-RGBA oracle, four marker and six overlap-seam checks. Visual review of
`examples/panorama/input/frame-001.png` and `examples/panorama/output/frame-001.png` found the
colored structure preserved with continuous joins and no visible gaps, doubled edges, or seams.

A strict-GPU scaling run with three measured samples retained exact doubled placements for the
shuffled N=9 scene at 1024x1024 and a 1792x1792 canvas. Median layout execution/readback was
868.414 ms at 512² and 1,813.746 ms at 1024², with 238 passes, 9/36 MiB uploads, 18/72 MiB source
feature buffers, and 88-byte layout readback. A later five-sample baseline rerun measured 839.119 ms
at 512² and 1,773.108 ms at 1024². A per-thumbnail coarse-luminance cache experiment preserved all
22 strict GPU Panorama tests and measured 832.158 ms / 1,761.552 ms at those sizes. Differences of
0.8% / 0.7% do not establish a win over observed run-to-run variation, so the extra nine passes and
buffers were removed. Its analysis and rejection evidence are in
`docs/audits/2026-10-29/release-readiness-0.1/panorama-coarse-luminance.md`.

Object Marker visual review of `examples/object_marker/input/autosplit-001.png`,
`examples/object_marker/output/autosplit-001.png`, and
`examples/object_marker/output/autosplit-contours-001.png` found the two touching disks split into
separate red/blue regions with the shared boundary visible and the expected outer contours intact.
The input's synthetic binary edge remains sharp; no new holes, clipped regions, or isolated contour
fragments were visible. The full example verifier passed its pixel, area, winding, label-separation,
and vertex-count assertions.

The contour wire format now stores two `u32` values per edge slot rather than three. GPU cycle ID,
rank, and corner geometry are unchanged; `GpuObjectContourEdges::decode` computes exact signed area
from the ordered integer corners. This removes the redundant area buffer and area accumulation pass,
and reduces fixed contour readback by one third. At 640x360, the six-case contour harness reads
7,372,800 bytes versus the previous 11,059,200 and measures 12.6–15.8 ms. On full-HD Object Marker
the total readback is now 74,649,604 bytes versus 107,827,204; labels match bitwise, and strict GPU
fixtures preserve cycle IDs, ordering, holes, saddles, labels, and areas. Repeated full-HD end-to-end
medians ranged 363–447 ms sparse and 555–670 ms grid, overlapping the prior 377/570 ms run, so a
repeatable latency improvement is not claimed. The pre-1.0 wire-format migration is described in
`docs/public-api.md`; the implementation decision and test-first evidence are in
`docs/audits/2026-10-29/release-readiness-0.1/object-contour-serialization.md`.

Integrated validation after the changes: `nix develop --command make ci` passed formatting,
workspace Clippy with warnings denied, all workspace/all-target tests, all registered example
pixel checks, and the fresh external facade consumer. A separate
`MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo test --workspace --all-targets` also passed;
the Metal GPU adapter was available, so required GPU tests were executed rather than skipped.

Object Marker with tiled connected-component labeling and parallel component/watershed convergence
checks returns status 0 at the default 256-round budget on the tested 320x320 disk and both full-HD
benchmark patterns. Before compact contour serialization, release medians at the default budget
were 62/86 ms for 640x360 sparse/grid and 377/570 ms for 1920x1080. The current plan has 842/848
passes and readback is 8,294,404/74,649,604 bytes. The earlier 512-round baseline measured 403/910
ms and 2,362/3,378 ms,
respectively. The new output retains ring and label counts and finishes about 6x faster at full HD.
Smaller 8- and 4-round local caps did not improve end-to-end time and were rejected. Strict GPU
status tests cover 0–4, including status precedence; exact component labels match an independent
CPU flood-fill oracle.

Scientific 2D/3D region tables previously scanned the complete label image once per ID, making valid
sparse IDs up to `u32::MAX - 1` effectively unbounded. A test-first one-pass aggregation now handles
all observed IDs, keeps a 32 MiB cap on direct-index scratch, sorts sparse results numerically, and
checks 2D cell perimeter without per-pixel neighbor-vector allocations. Exact facade fixtures pass.
On Apple M1 Pro release medians, 9,216-label 2D and 8,192-label 3D cases improved 233x and 178x
against a same-process previous-algorithm reference; one-region latency improved or stayed within
the measured range. Evidence is in
`docs/audits/2026-10-29/release-readiness-0.1/region-table-scaling.md` and the `region_tables`
benchmark section.

## Non-goals

- Claim general photo panorama stitching, OpenCV/ITK parity, timestamp-preserving VFR encoding,
  physical ONNX zero-copy, or general remote/compressed/pyramidal OME-Zarr support unless those
  capabilities are implemented and proven separately.
- Rewrite CPU reference implementations to call optimized production code.
- Add a second composition API or backend-specific types to neutral APIs.
- Move work to GPU without measuring total latency, transfer bytes, synchronization, and quality.
- Commit or publish without an explicit request.

## Architecture decision for the first slice

Replace the scientific Euclidean distance transform's per-foreground-pixel scan of the whole mask
(O(P²)) with a separable exact weighted squared-distance transform in `motionforge-science`
(O(P)). Seed background pixels at zero and foreground at infinity, apply a one-dimensional lower-
envelope transform horizontally and vertically using the caller's `[x, y]` spacing, and take the
square root once per output pixel. Keep the public API and units unchanged. Preserve zero on
background and positive infinity for an all-foreground mask, matching current behavior. Keep the
brute-force formulation only in test code as an independent oracle for small masks.

Numerical safety is part of the contract: finite positive spacing is currently accepted. Avoid
intermediate overflow for large but representable distances; test extreme anisotropy and select a
typed range error only if exact output cannot be preserved without changing the documented API.
GPU work is not part of this first implementation: no existing facade graph node consumes this
scientific result, and the CPU algorithmic defect must be removed and benchmarked first.

## Architecture decisions for performance slices

### Object Marker connected components

The original 1920x1080 sparse two-disk benchmark returned status 2 at the default 256-round
budget; isolated 320x320 component labeling returned status 1 at that budget. The accepted CCL
optimization performs synchronous tile-local label propagation using workgroup memory, then
cross-tile propagation with exact minimum row-major labels. Parallel component and watershed check
passes compare/copy pixels by tile, emit per-tile flags, and reduce those flags in a small
workgroup. Status and boundary semantics remain exact; pathological component geometry can still
exhaust the caller's budget. Default-budget full-HD fixtures now converge in 843/849 rather than
1,614 passes. Ring/label counts and all readback byte counts match the prior successful baseline,
while full-HD latency falls about 6x. Do not increase the default budget as a performance fix.

### Panorama pair validation

The N=9, 512x512 run takes 12.616 seconds with 36 pair comparisons and 229 graph passes. The
per-pair full-resolution content validator repeats the same clamped luminance/high-pass calculation
for every source pair. The first experiment computes two f32 features (luminance and high-pass) once
per source into a graph-local storage buffer, then reuses those buffers in pair validation. This
keeps the translation score math and pair acceptance semantics unchanged while adding
`source_count * width * height * 8` bytes of transient feature storage. It is accepted only if exact
translations/status/layout, existing stitched-pixel oracles, visual checks, and end-to-end N=9
latency pass. The separate coarse NCC candidate count remains a measured follow-up; its shader
currently samples luminance only and does not perform the high-pass stencil.

## Work packages

### P0 — Exact scalable scientific distance transform

- Add facade contract coverage before production changes: tiny and degenerate masks, anisotropic
  spacing, background/all-background/all-foreground behavior, invalid spacing, and an analytic
  large case.
- Demonstrate the old path does not finish the large case under a bounded timeout; avoid a
  machine-sensitive timing assertion inside the test suite.
- Implement weighted separable EDT and compare against an independent brute-force oracle.
- Add a release benchmark over increasing dimensions and representative mask densities.
- Record complexity, timings, and numerical tolerance in this plan's audit report.

### P1 — Make the supported 0.1 contract consistent

- Reconcile README, `examples/README.md`, roadmap, status, public API, and feature docs.
- Document exact Panorama, Object Marker, Multifocus, ONNX, VFR, EXR, and scientific data contracts
  and non-goals in one consistent vocabulary.
- Remove stale API names and superseded implementation descriptions without deleting useful history.
- Define a concise release checklist and identify unsupported feature combinations explicitly.

### P2 — Prove consumption and release gates

- Build an external consumer from a fresh directory using only the `motionforge` facade.
- Validate default and supported feature combinations without workspace-only path assumptions.
- Decide/document internal crate distribution: publish dependencies in order or use a packaging
  approach that preserves the single public facade. Current package dry-run evidence requires
  sibling crates to exist in the selected registry before publishing `motionforge`. If crates.io
  is selected, the inspected workspace dependency DAG gives this order: `motionforge-core`,
  `motionforge-exr-sys`, `motionforge-metal-sys`; then `motionforge-gpu`, `motionforge-science`;
  then `motionforge-algorithms`; then `motionforge-wgpu`, `motionforge-fx`, `motionforge-io`,
  `motionforge-metal`; then `motionforge-onnx`; and `motionforge` last. No crates were published.
- Add reproducible hosted CI for formatting, lint, workspace tests, examples quality, and strict GPU
  policy; distinguish hardware-dependent jobs from portable jobs. The local `make ci` target passes,
  but no hosted workflow/runner configuration exists yet.

### P3 — Profile and optimize GPU-heavy features

- Object Marker: benchmark complete segmentation by resolution, foreground density, object count,
  contour complexity, and iteration budget; report dispatch time and readback bytes/time separately.
  Evaluate compact contour readback only with exact ring/topology/order equivalence.
- Panorama: benchmark source counts and resolutions; split coarse matching, refinement, pose solve,
  accumulation/resolve, pass count, and total latency. Keep shuffled arbitrary-order and independent
  pixel-oracle cases. Reduce pair/pass work only when output and error contracts remain intact.
- Multifocus: profile preparation, graph lowering, upload, GPU execution, and output separately.
  Compare current CPU registration with staged GPU control only by time-to-final-output and output
  quality, including extra readback/synchronization/replanning.
- ONNX: profile provider-only and full staged pipeline on a representative model, counting bytes
  and copies. Pursue provider interop only with real lifetime, synchronization, device-identity,
  and copy-count proof.
- Classic/statistical algorithms: benchmark by image size and label count; retain CPU references and
  favor algorithmic improvements before GPU migration.

### P4 — Release readiness review

- Close all P0-P2 items and complete agreed P3 measurements.
- Update `docs/status.md` and the release checklist with pass/fail/skipped evidence.
- No 0.1 production-readiness claim until supported behavior, packaging, and release gates agree.

## Stop criteria

A work package is complete only when its behavior has a pre-existing or newly added contract test,
all applicable test and example gates pass, performance claims have reproducible measurements, and
known limits are documented. A GPU migration is accepted only when it improves end-to-end latency or
throughput on representative workloads without correctness or visual regressions. If GPU execution
is not faster, retain the faster algorithmic path and record the measurement. The release review
may call the product experimental 0.1 while clearly excluding capabilities that are not promised.

## Required evidence

- Focused failing contract and pre-change result for behavior changes.
- Independent CPU oracle for GPU algorithms; independent brute-force oracle for optimized EDT.
- `cargo fmt --all -- --check`, workspace Clippy with warnings denied, focused and workspace tests.
- `make examples-quality` for affected visual features and visual oracle review for changed output.
- Required-GPU run when the environment provides an adapter; report skips distinctly.
- Release-mode benchmarks with device, dimensions, input density/count, warm-up, repetitions,
  median/tail latency, copies/readback bytes, submissions, and output correctness.
- External-consumer build and documented feature matrix before release readiness.

## Initial priority and handoffs

1. P0 is the first vertical slice. The initial audit and independent challenge both identify it as
   the highest-confidence performance defect.
2. P1/P2 follow after the P0 test contract and implementation are integrated.
3. P3 is divided into disjoint benchmark/optimization slices only after each baseline is executable.
4. The coordinator reviews every handoff and repeats integrated verification; agent reports alone
   are not completion evidence.
