# MotionForge benchmark harness

Run `make bench` or `cargo run -p motionforge-benchmarks --release` inside the Nix development
shell. Set `MOTIONFORGE_BENCH_ITERATIONS` to control the measured frame count, for example:

```sh
MOTIONFORGE_BENCH_ITERATIONS=128 \
  nix develop --command cargo run -p motionforge-benchmarks --release
```

The harness emits five measurements for the same `1920x1080` RGBA8 frame and nine-effect chain:

- `graph_build` measures CPU graph construction and validation without GPU work. Its iteration
  count can be controlled with `MOTIONFORGE_BENCH_GRAPH_ITERATIONS`.
- `gpu_no_readback` reuses one validated plan and measures upload, compute, command submission,
  and completion without staging the output back to the host.
- `session_with_readback` measures the bounded streaming session, including asynchronous output
  readback and packed host pixels.
- `high_level_sync` measures one public `GraphSession::process` call at a time, including
  synchronous readback.
- `high_level` measures the public `GraphSession::process_frames` path. It automatically keeps
  several submissions in flight, like the lower-level session, while preserving the graph/session
  API.
  It uses a shorter sample count to keep the host fixture allocation bounded.

The engine automatically fuses compatible color stages and reuses the validated graph plan,
upload/readback allocations, and texture views across frames. These are regression measurements,
not portable performance claims: record the GPU, OS, build profile, and both iteration variables
with any comparison.

## Object contour baseline

Run the deterministic cell-edge contour workloads with a GPU from the Nix development shell:

```sh
MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo run -p motionforge-benchmarks --release --bin object_contours
```

The harness reports graph construction/validation time, cold and warmed GPU submission plus final
readback time, declared dispatch count, output ring and vertex counts, fixed readback bytes, and
estimated storage bytes for a 640x360 rectangle, ring, checkerboard, island field, thin snake, and disk. Set
`MOTIONFORGE_CONTOUR_BENCH_FULL_HD=1` to repeat those workloads at 1920x1080; this can require
substantial adapter memory and should be treated as an explicit stress run. Timings include
readback and vary by adapter; compare runs on the same machine and retain each fixture's semantic
validation alongside any performance change.

The current two-word wire format measured 13.2–15.9 ms warm GPU submit plus readback at 640x360
across six cases (five-sample medians). Each case reads back 7,372,800 bytes, estimates
33,177,600 bytes of contour storage, and declares 48 passes. The previous three-word format read
back 11,059,200 bytes; the current format reduces fixed contour transfer by one third without
changing ordered rings. Before/after latency ranges overlap, so the demonstrated gain is lower
transfer volume and removal of the redundant per-edge area buffer, not a portable latency claim.
These numbers are machine-specific and are not a real-time guarantee.

## ONNX host-staged benchmark

Run the deterministic Add-plus-ReLU model through both the CPU provider alone and the complete
GPU-prefix/readback/provider/upload/GPU-suffix route:

```sh
MOTIONFORGE_REQUIRE_ONNX=1 MOTIONFORGE_REQUIRE_GPU=1 \
  nix develop --command cargo run -p motionforge-benchmarks --release --bin onnx_host_staged
```

The benchmark reports model load and backend initialization separately from warm processing, plus
GPU submissions, provider calls, transfer bytes, and host copy count. On the current development
GPU at 640x360, three release runs measured provider-only warm latency at 0.85–0.87 ms (ORT
inference 0.68 ms, tensor conversion 0.17 ms). Full host-staged processing measured 7.4–10.4 ms
warm median. Each frame used two GPU submissions, one CPU provider invocation, 7,372,800 bytes of
readback, 3,686,400 bytes of upload, and three host copies. Model load was 48–124 ms and backend
initialization 23–34 ms. These are device-specific results for the synthetic Add-plus-ReLU model,
not general ONNX performance claims. Strict environment variables make unavailable ORT/GPU
prerequisites fail rather than silently skip.

The model-bound `InferenceOpBuilder` path was profiled separately to isolate host tensor
preparation. On the same deterministic 640x360 Add-plus-ReLU workload, a matched old-code/new-code
run reduced provider-call median from 0.423 ms to 0.331 ms and conversion median from 127 us to
below 1 us at the benchmark's displayed precision. Temporary input materialization fell from
3,686,400 bytes per call to zero for aligned host payloads. Full staged medians in that single
comparison were 7.708 ms before and 6.889 ms after; run-to-run variance is too large to claim a
repeatable end-to-end speedup. Unaligned payloads retain a safe native-endian copy path. This is a
host-copy optimization, not provider-native GPU interop or zero-copy.

## Similarity registration baseline

Measure CPU registration on the checked-in 15-frame multifocus fixture in an optimized build:

```sh
MOTIONFORGE_REGISTRATION_BENCH_SAMPLES=5 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin similarity_registration
```

The benchmark separates fixture decode and proxy creation from repeated estimates of all 14 pairs
and the concurrent batch. It reports median and p95, worker count, confidence, overlap, and
iteration counts. The exact image set and estimator settings match `examples/multifocus`; compare
repeated runs on the same machine and build profile. This is a benchmark, not a timing-threshold
test, and the CPU/GPU output and registration-quality checks in `make examples-quality` remain
required for algorithm changes.

On an Apple M1 Pro, Darwin arm64, release build, eight workers, four of the 14 adjacent pairs took
0.505–0.632 s median and used 110–200 refinement rounds; the other ten took about 0.059–0.062 s
and 22 rounds. The concurrent 14-pair batch measured 0.966 s median / 1.409 s p95 in that run.
Deterministic synthetic checks measured the phase-seeded case at 75.4 ms / 22 rounds and the
rotation-plus-scale fallback at 265.7 ms / 66 rounds, both within 1.25 px mapped-transform RMS.
Low texture and periodic ambiguity return typed errors. The fallback evaluates about 301,401
coarse transform candidates at the 160x120 proxy size; this is derived from the search loops, not a
stage-timer measurement. Registration and crop happen synchronously before graph execution, so
moving registration to GPU would need a staged result/replan boundary. These measurements identify
the CPU fallback as the largest known Multifocus preparation hotspot; no GPU rewrite is accepted
without measuring time-to-final-output and preserving transform quality.

## Dense Lucas–Kanade optical flow baseline

Measure the current CPU implementation against a separate direct-window reference:

```sh
nix develop --command cargo run --release -p motionforge-benchmarks --bin dense_optical_flow
```

The deterministic translated-texture cases cover 320x240 at radii 1, 2, 3, 4, 5, and 9, plus
640x360 at radii 1–5. Each complete field is checked against the independent direct reference
before timing, including zero-confidence borders, component tolerances, and singular
classification. The reference estimates its `O(P·r²)` work first and skips a case above 50 million
sample operations. Each implementation gets one warmup and five timed samples; output includes
median, p95, raw samples, maximum component errors, singularity flips, and estimated luminance,
output, and row-ring scratch bytes. These CPU measurements make no GPU speed claim.

On the current Apple M1 Pro development host, the direct route remained selected through radius 4.
The separable CPU row-ring path at radius 5 measured 17.03 ms → 0.608 ms at 320x240 and 53.02 ms
→ 1.850 ms at 640x360 (direct reference → MotionForge), with maximum dx/dy/confidence errors of
`1.30e-4 / 1.51e-4 / 1.55e-5` and `2.28e-4 / 3.30e-4 / 2.09e-5`, respectively. No singular
classification flips occurred. Scratch was 90 KiB and 180 KiB. At 320x240 radius 9, latency was
46.40 ms → 0.593 ms with 150 KiB scratch. A radius-4 candidate was rejected: its 640x360 `dy`
error reached `5.179e-4`, above the established `5e-4 + 5e-4·|expected|` contract. This local
crossover and the tested translated texture do not establish performance on all image content or
devices; near-threshold windows conservatively fall back to direct accumulation.

## Scientific Euclidean distance transform

Measure the exact anisotropic CPU distance transform at increasing resolutions and foreground
densities:

```sh
MOTIONFORGE_EDT_BENCH_SAMPLES=5 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin scientific_distance_transform
```

The deterministic cases are a single background seed, a sparse background grid, and a checkerboard
at 256x256, 512x512, 1024x768, and 1920x1080. Mask construction is outside the timed section. The
reported median covers the complete transform, including output allocation; the checksum samples
the result to expose accidental empty or unchanged output. This is a CPU algorithm benchmark, not
a GPU comparison. Record the CPU, OS, build profile, and sample count when comparing results.

The optimized baseline on an Apple M1 Pro (Darwin arm64, release build, five samples) measured the
1920x1080 transform at 11.7 ms for one background seed, 11.7 ms for a sparse grid, and 23.2 ms for
a checkerboard. The 1024x768 cases measured 6.8–10.0 ms. Before optimization, the 1024x768
single-seed contract exceeded a five-second timeout; after optimization the focused test suite
completes in under half a second, including normal and extreme-anisotropy large fixtures. The
separable algorithm reuses the output image as intermediate storage, avoiding a second full-size
f64 buffer. The timings are local baselines, not portable guarantees.

## Scientific segmentation metrics

Measure pairwise reference and MotionForge Hausdorff, Boundary F1, and combined evaluation across
empty, sparse, blob, moderate-density, and checkerboard masks:

```sh
nix develop --command cargo run --release -p motionforge-benchmarks --bin scientific_metrics
```

The matched direct oracle is capped at 20 million estimated comparisons. Above that bound, the
benchmark skips the oracle but still records production Hausdorff timings with an explicit status.
Boundary F1 uses a row-indexed exact range lookup in production; the general benchmark still caps
its pairwise reference and combined evaluation at 20 million boundary-pair comparisons and reports
those skips explicitly. Matched cases run five warmups
and 25 alternating samples. Candidate-only cases use three samples without warmup. Results include
median, p95, and raw samples. This isolates CPU metric algorithms; it does not measure GPU placement
or transfer costs. The 256x256 density sweep brackets the current Hausdorff pairwise/EDT crossover:
in the latest local run, 1/64 measured 1.515/1.516 ms (direct/hybrid), while 1/32 measured
5.477/2.436 ms. Preserve correctness fixtures and compare repeated runs on the same host before
changing the 24-comparisons-per-pixel dispatch threshold.

### Boundary F1 range-lookup crossover

Compare the exact pairwise oracle with the production row-indexed lookup and dispatch fallback:

```sh
nix develop --command cargo run --release -p motionforge-benchmarks --bin scientific_boundary_f1
```

Each case checks exact score equality before timing and includes boundary extraction and index
construction in the operation. With one warmup and three samples on the current host, dense random
256×256 Boundary F1 fell from 1,302 ms to 8.37 ms; 128×128 checkerboard fell from 91.4 ms to
0.82 ms. The measured direct/index floor is 4,096 pair comparisons per direction. Near the image
diagonal, pairwise early-exit becomes cheaper; full-image tolerance returns the exact score directly.
The thresholds are host-specific, and full methodology/raw samples are recorded in the audit report.

## Scientific region-table scaling

Run the 2D and 3D measurements against the previous per-label scan reference:

```sh
MOTIONFORGE_REGION_TABLE_WARMUPS=1 MOTIONFORGE_REGION_TABLE_SAMPLES=7 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin region_tables
```

The benchmark compares complete records before timing and reports baseline and one-pass median/p95
for one region, block regions, and one label per pixel/voxel. The independent reference preserves
the previous per-label scan formulation and is intentionally limited to modest inputs. Sparse-ID
correctness, including IDs near `u32::MAX`, is covered by facade integration tests and is not run
through the dense-ID reference benchmark.

On Apple M1 Pro / Darwin arm64, release, one warmup and seven measured samples, 2D 96x96 with 9,216
unique labels fell from 27.702 ms to 0.119 ms (233x), while 3D 32x32x8 with 8,192 labels fell from
21.885 ms to 0.123 ms (178x). Sixteen-block 256x256 2D fell from 0.531 ms to 0.272 ms, and 12-region
64x64x16 3D from 0.585 ms to 0.293 ms. One-region cases measured 0.205 to 0.177 ms in 2D and 0.134
to 0.090 ms in 3D. Every benchmark record matched exactly, including IDs, counts, centroids, bounds,
perimeters, and circularity. These local medians are a scaling result, not a portable timing promise.

## Scientific connected-components scaling

Measure 2D connected-component labeling for dense, checkerboard, and deterministic-noise masks,
plus 3D 26-connectivity on a deterministic-noise volume:

```sh
nix develop --command cargo run --release -p motionforge-benchmarks --bin science_components
```

The old allocating-neighbor traversal is retained only as a benchmark reference; each case asserts
exact canonical-label equality before timing. Apple M1 Pro / Darwin arm64, 512x512 2D fixtures,
64x64x16 3D fixture, one warmup and five samples: 2D medians improved from 7.541 to 3.093 ms
(dense), 3.823 to 1.556 ms (checkerboard), and 9.563 to 5.727 ms (noise). The 3D noise case
improved from 6.355 to 5.447 ms. The production traversal visits neighbors directly without
allocating a `Vec` for every visited pixel or voxel. Results are device-specific and the operation
remains a CPU API.

## Object Marker complete GPU pipeline

Run the full graph and readback benchmark on an adapter:

```sh
make bench-object-marker
```

The benchmark uses the public node's default 32-round component and 256-round watershed budgets. Set
`MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS` and
`MOTIONFORGE_OBJECT_MARKER_WATERSHED_ITERATIONS` independently to tune those stages. The legacy
`MOTIONFORGE_OBJECT_MARKER_ITERATIONS` value remains a fallback for both; explicit per-stage values
take precedence. Set `MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER=pointer-jump` to select the
library-default exact-on-convergence component solver; `synchronous` selects the Jacobi baseline.
The standalone benchmark defaults to `synchronous`, while the library defaults to `PointerJumping`.
Always validate status and labels when changing solver or budget. The earlier baseline numbers
below came from the pre-optimization implementation.

The benchmark checks sparse disks and a grid of islands at 640x360 and 1920x1080. It reports graph
build, session compilation, complete GPU plus readback, CPU contour decode, pass count, readback
bytes, rings, labels, watershed status, per-sample GPU submission, poll-call and GPU-copy counts,
and median CPU time spent inside `poll_outputs_completed`. Polling sleeps 500 microseconds between
attempts by default to avoid measuring a busy-spin loop; set
`MOTIONFORGE_OBJECT_MARKER_BENCH_POLL_INTERVAL_US` to adjust the interval. Each workload has three
warmups and eleven measured samples by default; set `MOTIONFORGE_OBJECT_MARKER_BENCH_SAMPLES` for
longer runs. The configured propagation budget defaults to 256 and the component budget to 32. A
small initial watershed setting can exercise runtime continuation, but those
measurements must be compared with matched samples because the initial and repeated chunks perform
different amounts of speculative work.

The initial Apple M1 Pro release baseline used 512 rounds: medians at 640x360 were 403 ms for two
disks and 910 ms for the island grid. At 1920x1080 they were 2.36 s and 3.38 s, with 1,614 graph
passes and 107,827,204 bytes read back. The grid run emitted 1,947 rings and 1,948 labels. Before
the connected-component optimization, the Full HD sparse-disk fixture returned nonzero convergence
status at the public default budget of 256.

With tiled connected-component and parallel convergence checks at the default budget of 256,
release medians were 62/86 ms for 640x360 sparse/grid and approximately 377/570 ms for 1920x1080
sparse/grid before contour serialization compaction. The compact two-word edge format reduced
full-graph readback to 8,294,404/74,649,604 bytes, with labels bitwise identical and ring counts
2/209 and 2/1,947. Current plans contain 842/848 passes. Repeated Full HD runs ranged from
363–447 ms sparse and 555–670 ms grid, overlapping the prior timing; do not claim a repeatable
latency win from this change. Compared with the earlier 512-round
baseline, full-HD execution is about 6x faster while the new default-budget graph uses roughly half
the propagation passes and now converges on these fixtures. These are local measurements, not
real-time guarantees. Keep strict GPU contract tests and independently checked contour output with
any optimization.

### PointerJumping paired release measurements (2026-11-03)

Apple M1 Pro / Metal release run with five warmups, 31 counterbalanced pairs, contours enabled,
and the public defaults (`component_iterations=32`, `watershed_iterations=256`). The timer covers
complete `GraphSession` GPU execution plus readback; CPU contour decode is excluded. Exact labels
and decoded rings matched in every workload. PointerJumping reduced median latency throughout this
matrix. The 640x360 sparse paired p95 ratio is above 1, so its paired tail is noisy despite lower
standalone median and p95.

| Fixture | Synchronous median / p95 (ms) | PointerJumping median / p95 (ms) | Paired ratio median / p95 |
|---|---:|---:|---:|
| 640x360 sparse | 34.041 / 38.031 | 31.865 / 36.303 | 0.916 / 1.190 |
| 640x360 grid | 37.551 / 40.623 | 32.386 / 35.336 | 0.870 / 0.967 |
| 1920x1080 sparse | 121.968 / 134.469 | 103.287 / 114.484 | 0.839 / 0.895 |
| 1920x1080 grid | 154.800 / 171.479 | 117.105 / 126.986 | 0.756 / 0.778 |

Run this paired solver comparison with:

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal \
MOTIONFORGE_OBJECT_MARKER_COMPARE_SOLVERS=1 \
MOTIONFORGE_OBJECT_MARKER_BENCH_SAMPLES=31 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin object_marker_pipeline
```

These are device-specific observations, not portable performance guarantees.

### 4K production auto-route A/B (2026-11-03)

Apple M1 Pro / Metal release run at 3840x2160 with 480x64 source pages, contours enabled, five
warmups, and 31 measured pairs per fixture. This compares `ProductionAuto` with
`ProductionAutoBaseline` using complete end-to-end `GraphSession` timings, including execution,
readback, and contour processing. Exact labels and decoded rings matched in every pair; production
auto selected `full_frame_hybrid` throughout both workloads.

| Fixture | Baseline median / p95 (ms) | Production auto median / p95 (ms) | Paired route ratio median / p95 |
|---|---:|---:|---:|
| 3840x2160 sparse | 2527.707 / 2590.322 | 410.356 / 467.773 | 0.164 / 0.185 |
| 3840x2160 checkerboard | 8159.942 / 9279.637 | 688.420 / 852.987 | 0.082 / 0.098 |

These are about 6.1x and 12.2x lower paired median latency on the measured fixtures. This is a
benchmark-specific comparison, not a cross-device guarantee or a physical RSS/scratch-I/O
measurement.

```sh
MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal \
MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_HYBRID_AB=1 \
MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_AUTO_ROUTE_AB=1 \
MOTIONFORGE_OBJECT_MARKER_OOC_WIDTH=3840 MOTIONFORGE_OBJECT_MARKER_OOC_HEIGHT=2160 \
MOTIONFORGE_OBJECT_MARKER_OOC_CASES=sparse,checkerboard \
MOTIONFORGE_OBJECT_MARKER_OOC_WARMUPS=5 MOTIONFORGE_OBJECT_MARKER_OOC_SAMPLES=31 \
MOTIONFORGE_OBJECT_MARKER_OOC_CONTOURS=1 \
MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_WIDTH=480 \
MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_HEIGHT=64 \
  nix develop --command cargo run --release -p motionforge-benchmarks --no-default-features \
    --features full-frame-hybrid-candidate-bench --bin object_marker_out_of_core_compare
```

## Object Marker stage diagnostics

Run isolated public GPU algorithms on the required Metal backend:

```sh
make bench-object-marker-stages
```

The harness profiles the exact GPU distance stage and 8-connected components on the sparse-disk
input, plus watershed on that foreground with deterministic precomputed marker/component buffers.
All run at 640x360 and 1920x1080; components and watershed use the exact 256-round finite-budget
contract. Distance additionally runs at 2049x1025, 3840x2160, and 4096x4097; the last extent
forces multiple column batches beyond the former 128 MiB scratch threshold. The first extents
compare every output channel against the CPU scientific EDT. The largest extent exceeds the
adapter's maximum single readback buffer, so a deterministic GPU validator compares every output
pixel and channel with the independent analytic reference for a mask whose background is the first
row and column, then reads back only the mismatch count. It reports distance dispatches separately
from its two validation passes. The report includes declared upload payload, readback size, median,
p95, and raw samples; the large-extent timing includes validation overhead.

This is a kernel-stage diagnostic, not a decomposition of the complete node's latency. In
particular, watershed inputs are precomputed and do not come from ObjectMarker's preceding blur,
distance, peak, and component graph. Uploads and buffer lifetimes also differ from the integrated
graph. Do not add stage times to estimate full-pipeline time or use this synthetic watershed case
to claim pipeline-level speedups. The complete `bench-object-marker` benchmark remains the source
for end-to-end comparisons. Scratch is a logical byte count derived from the stage's declared
intermediate/output buffers; backend physical aliasing and peak VRAM are not claimed.

## Panorama source-count scaling

Run the unordered panorama benchmark on an adapter:

```sh
make bench-panorama-scaling
```

The harness uses connected subsets of the checked-in 512x512 scene at N=2, 3, 4, 6, and 9, shuffles
caller order, and reports attach/lowering, plan pass count, input bytes, and execution plus layout
readback. It validates a Ready status and a placement for every input; `make examples-quality`
continues to check the final stitched pixels and seams.

The Apple M1 Pro release medians for three warmed executions were N=2: 446 ms/19 passes, N=3:
1.319 s/34, N=4: 1.775 s/54, N=6: 4.844 s/109, and N=9: 12.616 s/229. Pair comparisons grow from
1 to 36. A strict-GPU resolution-scaling run used the same shuffled N=9 scene at 512x512 and
1024x1024: medians were 839.119 ms and 1,773.108 ms (five samples), with 238 passes, 18 MiB and
72 MiB of source-feature buffers, and exactly doubled placements. The benchmark does not read back
the stitched image, so these values isolate registration,
pose solving, blending dispatches, and layout readback from image readback and file encoding. They
show that arbitrary-count/order works, but current larger stacks are slow and need further profiling.

Pair validation now computes `[luminance, high_pass]` once per source into a graph-local storage
buffer and reuses it across that source's pair comparisons. This adds 8 bytes per input pixel
(2 MiB per 512x512 source; 18 MiB total for N=9) and one GPU pass per source, with no host readback.
The two-float layout avoids the 16 bytes per pixel required by an RGBA32Float texture. Each feature
buffer is checked against the backend-neutral 128 MiB per-binding cap; each pair-validation pass
binds two source feature buffers, each separately subject to that cap.

After this change, five warmed release samples on the same Apple M1 Pro measured N=2: 27.826 ms/21
passes, N=3: 78.945 ms/37, N=4: 121.659 ms/58, N=6: 314.299 ms/115, and N=9: 799.689 ms/238. At
N=9, the median execution plus layout readback fell from 12.616 s to 0.800 s (about 15.8x), while
the graph gained nine per-source passes and retained the same upload and layout byte counts. All
cases returned Ready status and one placement per source. Strict GPU panorama tests also retained
the existing translation, layout, and independent stitched-pixel results. The benchmark still does
not measure final-image readback or encoding; the example pixel oracle remains a separate gate.

## GPU dense optical-flow path comparison

Run the strict matched direct-versus-production GPU benchmark on an available adapter:

```sh
MOTIONFORGE_REQUIRE_GPU=1 \
  nix develop --command cargo run --release -p motionforge-benchmarks --bin gpu_dense_optical_flow
```

The default sweep checks 640x360 radii 1, 3, 5, 9, and 16 on translated textured and low-contrast
frames. Set `MOTIONFORGE_GPU_FLOW_BENCH_FULL_HD=1` for 1920x1080 radii 5 and 9 on the textured
fixture. Add `MOTIONFORGE_GPU_FLOW_BENCH_FULL_HD_R16=1` to include the more expensive Full HD radius
16 case. `MOTIONFORGE_GPU_FLOW_BENCH_SAMPLES` overrides the default eleven paired measurements; each
path also gets one warmup.

The direct baseline is built manually from the exported shader and public `RenderGraph` API. The
production path uses `DenseOpticalFlow::add_to_graph`: it is one direct pass at radii 1 and 3, and
three separable passes at radius 5 and above. Before timing, the harness verifies upload order and
input/output/scratch descriptors; exact shader IDs, pass order, resource read/write relationships,
parameters, workgroups, and the complete output against an independent scalar CPU oracle. The
oracle check includes singular classification, border values, and alpha.

It reports graph construction and lowering separately, then alternating direct/production medians,
p95, and raw samples for completion without readback and for submission plus full texture readback.
Each timed run uploads two RGBA8 frames (`2 * width * height * 4` bytes); readback adds
`width * height * 16` bytes of RGBA32Float output. The three-pass path reports two full-size logical
RGBA32Float scratch maps (`2 * width * height * 16` bytes). These are end-to-end host-input graph
measurements, not isolated resident-kernel timings.

On an Apple M1 Pro using the strict Metal adapter, the eleven-sample release run confirmed the
production dispatch choice. At 640x360, direct/separable submit-to-ready medians were 2.203/1.306 ms
at r5, 5.204/1.776 ms at r9, and 11.089/1.932 ms at r16 for the textured fixture; low-contrast
results were 3.768/1.600, 4.449/1.546, and 12.003/1.865 ms. Including output readback, textured
medians were 2.168/1.414, 4.623/1.625, and 11.812/2.193 ms, respectively. At Full HD, textured
submit-to-ready medians were 15.266/7.677 ms at r5, 40.822/11.021 ms at r9, and 113.524/13.105 ms at
r16; with readback they were 17.962/10.016, 42.373/11.604, and 117.162/15.181 ms. The largest
observed component error against the independent scalar oracle was 2.63e-5, with no singular or
border mismatches. The separable graph's logical scratch is 7,372,800 bytes at 640x360 and
66,355,200 bytes at Full HD. These results support direct dispatch at r1/r3 and separable dispatch
at r>=5 on this adapter; other hardware must be measured independently.

### Historical workgroup-shared experiment — rejected

An earlier one-pass shader cached reference luma in 10,000 bytes of workgroup memory. It passed the
CPU field oracle but lost to the direct shader on every tested radius from 5 through 16 on the
Apple M1 Pro Metal adapter. In an eleven-sample release run, textured submit-to-ready medians were
2.252/12.027 ms at r=5, 5.604/12.416 ms at r=9, and 12.267/17.225 ms at r=16 (direct/workgroup).
Including output readback, those pairs were 2.651/11.727, 5.314/13.301, and 13.565/17.925 ms. The
workgroup implementation was therefore rejected for this adapter; these results do not predict
other GPU designs or devices.

## Performance maximum follow-up: Panorama, ONNX, Object Marker, and Multifocus

This section records matched or explicitly limited performance evidence for the current
optimization pass. All GPU timings are local Apple M1 Pro / Metal measurements and are not
cross-device guarantees.

### Panorama

Earlier exact NCC workgroup-layout and cooperative score-reduction candidates were rejected: one
did not improve complete-path timing and the other changed periodic-texture ambiguity. A newer
exact 256-lane reducer parallelizes only the peak and runner-up scans, preserving score generation,
tie order, and one dispatch per pair. A matched sequential release run (11 samples) reduced
512² N=2/3/4/6/9 median latency by 16.7/20.6/29.5/28.2/26.9%; 1024² N=9 fell 62.6% from 1,625.767
to 608.433 ms. All direct reducer controls matched the CPU oracle bitwise; strict Metal panorama
tests passed. Timings read back placements, not final pixels; `make examples-quality` checks the
rendered image and seams. See the [current performance audit](../docs/audits/2026-10-30/performance-max/findings.md)
and [rejected matcher/layout experiments](../docs/audits/2026-10-30/panorama-coarse-ncc-layout/verification.md).

### ONNX

Aligned host F32 input borrowing avoids a 3,686,400-byte temporary per 640x360 call. Replacing
per-element output byte expansion with a single native-endian slice copy improved isolated
3,686,400-byte output conversion from 107,119 ns to 97,083 ns median (15 samples, eight conversions
per sample, about 9.4%). A separate complete staged Add-plus-ReLU call measured 6.097 ms median,
two GPU submissions, 7,372,800 readback bytes, 3,686,400 upload bytes, and three host copies; it is
not paired with the old serializer and is not an end-to-end speedup claim. The graph adapter remains
HostStaging; provider-native I/O binding needs actual allocation, device, lifetime, and synchronization
proof. The direct `InferenceNode::run` path now also avoids MotionForge materialization for aligned
matching-layout F32 input. Strict ONNX Runtime tests pass; a new release run reported zero temporary
input bytes, 0.765 ms provider-only median, and 7.464 ms full staged median. That full-path number
was not measured against a paired old-code run, so it is not a time-speedup claim. See the
[performance findings](../docs/audits/2026-10-30/performance-max/findings.md) and
ONNX Runtime's [I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)
documentation.

The legacy graph adapter also borrows aligned F32 input bytes and moves the owned output byte
buffer into its host payload, removing two MotionForge-side full-tensor clones per invocation. Its
isolated 640x360 Add+ReLU benchmark (5 warmups, 31 samples, CPU provider) measured 0.824/0.933 ms
baseline medians and 0.712/0.692/0.712 ms after the change; the median of run medians fell from
0.879 ms to 0.712 ms (about 18.9%). Each run returned the same checksum. This small synthetic CPU
fixture is local evidence, not a general ONNX or GPU speedup; provider internals and GPU
HostStaging transfers remain unchanged. A subsequent strict release run measured 0.691 ms for this
adapter and 5.218 ms for the complete staged path; the latter is unpaired and is not attributed to
this change. See the [legacy host-copy audit](../docs/audits/2026-10-30/performance-max/onnx-legacy-host-copy.md).

### Object Marker

The exact separable Euclidean distance transform lowered full-graph execution plus readback median
by 3.9–5.9% at 640x360 and 14.3–27.2% at 1920x1080 across sparse/grid masks and contours/labels-only
outputs, with three warmups and eleven samples. Sparse Full HD contour mode fell from 368.085 to
288.930 ms; Full HD grid labels-only fell from 462.818 to 386.820 ms. Labels and contour fixtures
matched. Sharing one existing Gaussian blur removes two dispatches and one full-resolution RGBA32F
intermediate. Removing the distance-transform intermediate texture was rejected because its
estimated 33.2 MiB saving did not give a repeatable complete-path win. The exact method is
Felzenszwalb–Huttenlocher's linear-work transform
([paper](https://doi.org/10.4086/toc.2012.v008a019)), not GPU PBA. See the
[distance-transform design and measurements](../docs/audits/2026-10-30/performance-max/object-distance-design.md).
Current 256-round baseline timings (3 warmups, 11 samples, full graph and readback) are recorded in
the [Q-step watershed decision](../docs/audits/2026-10-30/performance-max/watershed-qstep-decision.md).
An exact synchronous two-round workgroup candidate is under test; no speedup is claimed until its
full-path A/B passes.

### Multifocus

Parallel exact scoring over disjoint coarse-candidate ranges preserves candidate order and every
score bit. A recent sequential release comparison reduced the direct 14-pair batch from 0.751 s
with one Rayon thread to 0.644 s with four, while full `MultifocusNode` preparation measured
0.760 s versus 0.775 s. So the registration batch can improve, but a public-node median speedup is
not established. A combined outer-pair and inner-candidate shared scheduler regressed node
preparation to 1.202 s and was reverted. See the
[Multifocus audit](../docs/audits/2026-10-30/multifocus-exact-scoring/verification.md).
