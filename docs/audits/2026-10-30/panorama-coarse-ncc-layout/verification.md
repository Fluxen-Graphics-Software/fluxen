# Panorama coarse NCC dispatch-layout experiment

## Goal and boundary

Reduce registration cost in the existing large-image PanoramaNode path without changing its
64x64 thumbnails, 128x128 candidate surface, 16x16 sample set per shift, confidence thresholds,
full-resolution overlap/content validator, or public RenderGraph API. The production behavior is
left unchanged if a candidate changes ambiguity decisions or fails to improve complete execution.

## Candidates

### Candidate B: cooperative sample reduction (rejected)

One 256-invocation workgroup handled 64 translation candidates. Four invocations per candidate each
computed 64 of the same 256 luminance samples, then a deterministic shared-memory reduction
combined four partial moment sets. Both interleaved and contiguous 64-sample partitions were tried.

The checked-in nine-frame shuffled panorama still reached the exact expected caller-order placements,
and a 31.25%-overlap pair passed. However, identical periodic input changed from the baseline's typed
`AmbiguousRegistration { edge: 0 }` to a confident false edge that ended as
`CanvasOutOfBounds { source: 1 }`. The changed f32 accumulation order therefore changes a safety
decision. Candidate B was rejected; the ambiguity threshold was not relaxed.

### Candidate C: larger candidate tile, original arithmetic (rejected)

The original per-candidate sequential 256-sample arithmetic was kept byte-for-byte. Candidate
workgroup size was changed from 8x8 to 16x16 and the host dispatch changed from
`ceil(score_extent/8)` to `ceil(score_extent/16)`. This reduces workgroup count per pair by 4x while
keeping the same number of invocations and every candidate score operation.

Strict Metal tests passed for flat and periodic ambiguity, 31.25% overlap, the checked-in shuffled
nine-source fixture with exact expected placements, and off-grid refinement. The complete
11-sample PanoramaNode benchmark showed no stable win, with a substantial regression at N=6.
Candidate C was reverted. The original 8x8 kernel and dispatch remain in production.

## GPU benchmark

Command, run once with the baseline and once with Candidate C:

```text
SDKROOT=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX26.4.sdk
CARGO_NET_OFFLINE=true MOTIONFORGE_REQUIRE_GPU=1 MOTIONFORGE_PANORAMA_BENCH_SAMPLES=11
cargo run --release -p motionforge-benchmarks --bin panorama_scaling
```

Each case includes one warmup and 11 timed complete graph executions with layout-buffer readback.
The benchmark was extended to report the median, nearest-rank p95 (the maximum for 11 samples), and
all sorted raw samples. Pass counts and placements/checksums matched between configurations. These
measurements are on the current macOS Metal host and should not be generalized to other adapters.

### 512x512 inputs

Times are milliseconds. `p95` uses nearest-rank selection from 11 sorted samples.

| Sources | Passes | Baseline median / p95 | Candidate C median / p95 | Median change |
|---:|---:|---:|---:|---:|
| 2 | 21 | 27.808 / 29.695 | 28.129 / 32.861 | +1.2% |
| 3 | 37 | 80.157 / 81.227 | 80.722 / 81.773 | +0.7% |
| 4 | 58 | 122.575 / 124.446 | 123.772 / 129.465 | +1.0% |
| 6 | 115 | 299.953 / 303.184 | 330.564 / 336.425 | +10.2% |
| 9 | 238 | 808.644 / 845.215 | 833.194 / 843.061 | +3.0% |

### 1024x1024 inputs, N=9

| Passes | Baseline median / p95 | Candidate C median / p95 | Median change |
|---:|---:|---:|---:|
| 238 | 1717.278 / 1827.939 | 1724.172 / 1742.700 | +0.4% |

Both benchmark runs confirmed that 1024x1024 placements exactly doubled the 512x512 baseline.
The observed Candidate C medians are equal or slower in all tested counts; N=6 regressed by about
10%. Fewer workgroups did not translate into a complete-call improvement. The candidate was
therefore reverted.

## Raw sorted GPU timings

Baseline, 512x512:

- N=2: `[26.217083, 26.956999999999997, 27.437416, 27.561791, 27.751082999999998, 27.807834, 27.874458, 28.027959000000003, 28.034084, 28.332666, 29.695]`
- N=3: `[79.450292, 79.634875, 79.858084, 80.033, 80.12075, 80.157458, 80.355459, 80.495417, 80.571875, 81.134458, 81.226958]`
- N=4: `[114.249916, 119.82425, 120.398166, 120.478667, 120.57725, 122.574542, 122.700583, 122.80525, 122.908334, 122.991375, 124.445542]`
- N=6: `[297.911917, 297.971917, 298.516791, 298.942417, 299.805334, 299.953375, 301.196791, 301.757208, 301.96975, 302.310708, 303.183708]`
- N=9: `[764.962917, 765.800792, 768.2155, 769.880083, 789.536459, 808.64375, 808.764292, 809.420625, 811.0855, 834.420791, 845.215292]`

Candidate C, 512x512:

- N=2: `[27.367167, 27.857083, 27.945042, 27.956209, 28.093292, 28.129, 28.605041, 28.9855, 29.22475, 31.122458, 32.86125]`
- N=3: `[79.971292, 79.981875, 80.050583, 80.10425, 80.56925, 80.722208, 80.780542, 80.830417, 80.849834, 81.283833, 81.773042]`
- N=4: `[121.34825, 121.975458, 122.9185, 123.106958, 123.391958, 123.772375, 125.407791, 126.383334, 128.229416, 128.932, 129.465]`
- N=6: `[323.965375, 325.614375, 325.839625, 326.467999, 327.109792, 330.564209, 332.027375, 333.2115, 335.726792, 336.342791, 336.424958]`
- N=9: `[821.937208, 824.467542, 824.548959, 825.57825, 828.214417, 833.194375, 833.2425, 833.601917, 838.125916, 838.56, 843.06125]`

Baseline, 1024x1024 N=9: `[1710.496417, 1712.21475, 1715.576917, 1715.790916, 1716.523541, 1717.2775, 1718.665417, 1721.354083, 1734.414083, 1744.887459, 1827.939209]`

Candidate C, 1024x1024 N=9: `[1639.507917, 1713.460375, 1719.4255, 1721.045625, 1721.361375, 1724.171542, 1726.406375, 1726.471458, 1726.792834, 1728.227875, 1742.699542]`

## Verification

- `cargo fmt --check`: passed after final edits.
- Focused graph metadata contract: passed on the reverted production layout.
- Strict `MOTIONFORGE_REQUIRE_GPU=1` coarse-path tests on Candidate C: passed for blank and periodic ambiguity, 31.25% overlap, the nine checked-in shuffled images and exact expected placements, and off-grid full-resolution refinement.
- A temporary strict Metal pair-control harness compared all 36 checked-in shuffled-source records for Candidate C against the saved baseline: `dx`, `dy`, validator score bits, and outcome matched bit-for-bit for 36/36 pairs.
- Candidate B strict GPU test: failed the periodic ambiguity contract; baseline and Candidate C both passed it.
- Candidate C N=2/3/4/6/9 and 1024 N=9 benchmarks: complete; no performance win, so reverted.
- Visual oracle: skipped; no output image effect or rendering behavior was changed, only registration dispatch and score evaluation.

## Final state

The Candidate B and C production changes were rejected and reverted. The benchmark's raw-sample and
p95 reporting, plus large-image ambiguity and overlap fixtures, remain as evidence and regression
coverage. No public API changed. No commit or push was made.
