# Native multifocus quality/settings verification

## Delivered contract

- The example consumes all 15 checked-in 1280x960 JPEG originals.
- Only 160x120 CPU control proxies are resized. Their measured registration transforms are
  converted to native pixel coordinates with pixel-center offsets.
- Similarity refinement has an actual 200-round maximum and reports rounds used. Frame 1 is the
  identity baseline and reports zero.
- A shared valid crop keeps native 1:1 sampling and applies a 1.5% inward inset on every edge.
- The existing graph API declares one crop-aware GPU affine warp per source, six-level GPU focus
  fusion, and `SharpenNode(1.0)`. No contrast stage or disk mode is used.
- The manifest records confidence, overlap, actual iterations, final output-to-input matrices,
  and the crop extent for all 15 inputs.

## Architecture and challenge findings

The public API remains `RenderGraph`-first. `AffineWarp::add_to_graph_with_extent` is an extension
of the existing graph operation, and `SimilarityRegistrationConfig::with_maximum_iterations`
bounds existing host control work. No runner or standalone composition API was introduced. The
example uses only `motionforge` imports.

The first 120x90 proxy candidate produced 7.328px direct-vs-cumulative closure on the first three
images. Increasing the control proxy to 160x120 reduced the final verifier closure to 1.290px.
This evidence selected 160x120 for this fixture; higher proxy sizes were not benchmarked.

The 200 setting caps this estimator's total deterministic refinement rounds. It does not make the
custom estimator equivalent to ITK's optimizer. Several adjacent pairs reach the cap, so the count
is a real upper bound, not a convergence guarantee. Similarity registration still assumes a mostly
static scene and cannot remove parallax or subject motion. A strict native GPU run is required
because the 15-image pyramid has significant transient storage; planner slots are not physical
VRAM measurements.

## Test-first and verification evidence

Before production changes,
`cargo test -p motionforge --test affine_warp_extent --test similarity_registration` failed to
compile on the intentionally missing `add_to_graph_with_extent`,
`warp_rgba8_affine_to_extent`, `with_maximum_iterations`, and `iterations_used` APIs. After
implementation, the focused facade set passed:

```text
cargo test -p motionforge --test affine_warp_extent --test similarity_registration --test multifocus_facade
8 passed, 0 failed
```

Applicable gates:

| Gate | Result |
| --- | --- |
| `cargo fmt --all -- --check` | Passed |
| `cargo clippy --workspace --all-targets --all-features -- -D warnings` | Passed; only external OpenEXR C++ header warnings were printed |
| `MOTIONFORGE_REQUIRE_GPU=1 make test-gpu-required` | Passed, 63/63; adapter was mandatory and no GPU tests skipped |
| GPU crop warp 37x29 to 31x23 vs CPU reference | Passed within one channel level |
| 15-image native GPU backend test | Passed; FocusStack max error 1, sharpened output max error 5 (test tolerance 6) |
| `make examples-quality` | Passed; final verifier reported all registered examples |
| Native 15-image CPU oracle | Passed; max GPU/CPU channel error 5, below the verifier tolerance 6 |
| Crop extent | 1209x907, within 2% of supplied 1213x912 target |
| Direct-vs-cumulative closure | 1.290px maximum, below 2.0px |
| Adjacent edge support | 0.921, above 0.90 threshold |
| Detail energy | 6,009,491 mean aligned input to 10,844,224 output (+80.6%) |

The output manifest and decoded pixels were checked by `examples/verify.rs`; the verifier rebuilds
all 15 source warps with `warp_rgba8_affine_to_extent`, then runs the independent CPU
`focus_stack_rgba8` and `Sharpen::apply_rgba8` references. It also confirms full source alpha at every
crop sample, iteration counts, registration confidence/overlap, adjacent edge support, and direct
closure.

## Performance evidence

The initial sequential CPU proxy registration took 40.268s. The example now runs independent
adjacent-pair estimates concurrently using a scoped worker pool bounded by
`std::thread::available_parallelism()`, then composes results in deterministic frame order. A
representative rerun completed registration in 7.874s (about 5.1x faster); a prior run measured
7.242s. GPU execution measured 0.519s in the latest run (0.262s in the preceding run). The graph
still produces 291 passes, 122 logical allocation slots, and 92 peak live resources, and uploads
15 native RGBA8 frames (73,728,000 source bytes total). These are single-run measurements, not
steady-state benchmarks. Logical allocation slots do not establish physical VRAM consumption.

## Visual oracle

Inspected these decoded images at their native extents:

- `examples/multifocus/input/frame-001.jpg` (1280x960)
- `examples/multifocus/input/frame-015.jpg` (1280x960)
- `examples/multifocus/output/frame-001.png` (1209x907)
- `examples/multifocus/reference/pano_etalon.png` (1213x912)

The output preserves the microscope field composition and combines visible detail from the different
focus planes. Its crop has no transparent/black borders. I saw no obvious doubled edges, seams,
halos, or ringing. The output remains somewhat softer and lower in contrast than the supplied
reference, which may reflect differences between this Laplacian `FocusStack` and the legacy pyramid
implementation; contrast enhancement remains disabled to match the requested setting. The
reference is retained as a visual target, not treated as the CPU implementation oracle.

## Remaining boundary

CPU similarity registration is still the dominant stage at about 8s for this image set. The current
implementation is not ITK parity and cannot guarantee artifact-free output for parallax, moving
subjects, or ambiguous textures. The 200-round maximum is observable and tested, but pairs that
reach 200 may benefit from a future registration-quality/performance investigation.
