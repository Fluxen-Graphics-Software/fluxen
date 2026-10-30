# Performance Maximum Phase Findings

## Current measured slice

Machine: Apple M1 Pro, macOS, release Cargo profile, Metal adapter for GPU runs. Direct Cargo
commands used the Xcode 26.4 SDK and offline dependency resolution. These are local measurements,
not cross-device claims.

### Panorama

Fresh `panorama_scaling` run: N=2/3/4/6/9 at 512x512 took 29.534/82.685/125.471/321.361/826.342 ms
for complete graph execution including source uploads and layout readback. N=9 at 1024x1024 took
1723.558 ms. Pass counts were 21/37/58/115/238. The 1024 layout exactly doubled the 512 layout.
These are three-sample medians; panorama pixels are computed but the stitched texture is not read
back. Graph build/lowering measured about 0.4-2.1 ms at 512 and 24.464/21.651 ms at 1024.

The coarse NCC shader scans 128x128 candidate translations per pair at 512 and 256x256 at 1024,
with 16x16 luminance sample pairs per candidate. Across N=9 this is approximately 151M and 604M
candidate/sample positions respectively (static work estimate, not a hardware profiler result).
An isolated 64x64 single-pair A/B harness on Metal measured existing phase correlation at 4.272 ms
median versus dense NCC at 8.034 ms (8 samples, submit plus 1x1 readback); both returned shift
(5,-3). Phase correlation used 61 graph passes versus 4 for the isolated NCC subgraph and needed
0.226 ms graph construction versus 0.018 ms. The first naive all-pairs FFT graph failed to map its
output; a later cached-spectrum graph did complete through N=9, so this initial failure was not
general to the candidate. The single-pair result is promising but not sufficient: a production
candidate must reuse each source's forward spectrum and preserve placement, ambiguity, low-texture,
overlap, and loop-closure behavior.
An expanded cached-spectrum harness on 64x64 deterministic crops found N=4 phase-naive/cached/NCC
medians of 19.273/21.299/41.536 ms and N=6 medians of 48.484/47.342/102.358 ms across 11 samples;
N=6 cached phase correlation cut registration graph passes from 894 to 384. At N=9, all 36 pair
controls mapped successfully: cached phase was 92.646/100.727 ms median/p95 versus NCC
245.678/248.175 ms, and all 36 dx/dy controls exactly matched when shifts stayed strictly inside
the half-period range. That result did not generalize. On the checked-in nine-frame set, NCC gave
171 passes and 713.830 ms median; cached phase64 gave 810 passes and 723.410 ms, with only 15/36
pair controls matching. Zero-padded phase128 gave 900 passes and 869.370 ms, with only 6/36
controls matching. The phase path changed acceptance/ambiguity/content-rejection classifications,
so it is rejected as a drop-in coarse matcher. Any future use must be a validated proposal with a
reliable NCC-equivalent verification and must still reduce total graph time.
Reducing NCC's 16x16 samples also failed exact matching on those fixtures: side 12 matched 21/36
pair controls and accepted only 8 pairs; side 8 matched 7/36 and accepted none. Their medians fell
to 620.650 ms and 337.240 ms from 958.690 ms in this noisy harness, but the altered outcomes
reject them. A workgroup-layout variant preserving all 256 samples passed the shuffled 9-frame
fixture and a 36/36 bitwise pair-control comparison, but did not improve complete-path timing:
N=2/3/4/6/9 at 512² measured 28.129/80.722/123.772/330.564/833.194 ms versus baseline
27.808/80.157/122.575/299.953/808.644; N=9 at 1024² measured 1724.172 versus 1717.278 ms.
It was reverted. A cooperative four-lane candidate did not preserve periodic ambiguity status and
was also reverted. Full samples, p95 values, and test evidence are in
`docs/audits/2026-10-30/panorama-coarse-ncc-layout/verification.md`.
Candidate generation is the highest-value algorithm hypothesis. Keep the current exact overlap,
content validation, pose consistency, and ambiguity checks as the oracle. Phase-correlation
proposals are supported by Reddy and Chatterji's Fourier-Mellin work, but this is not an equivalent
drop-in guarantee for the current integer-translation contract:
<https://doi.org/10.1109/83.506761>. Brown and Lowe's feature matching/RANSAC/bundle adjustment
panorama method has broader geometry and is not a fair direct runtime baseline:
<https://doi.org/10.1007/s11263-006-0002-3>.

The coarse reducer was changed from one serial invocation scanning the score map twice to one
256-lane workgroup with deterministic row-major argmax and wrapped-radius runner-up reduction. The
pass count and score-generation math are unchanged. The facade-only GPU contract reads the raw
four-channel reducer record and matches an independent CPU reference bit-for-bit across flat,
periodic/tied, wrapped-edge, partial-size, and deterministic random maps. Strict Metal
`panorama_reduction` and all 25 `panorama_node` tests passed. A sequential release A/B with 11
samples per case produced the following same-graph results; each value is median/p95 milliseconds.
The benchmark checks placement stability and checksums but still excludes final panorama pixel
readback, which remains covered by the strict GPU integration/example pixel oracles.

| Sources | Serial reducer | 256-lane reducer | Median change | p95 change |
| --- | ---: | ---: | ---: | ---: |
| 512² N=2 | 26.127 / 27.842 | 21.769 / 23.361 | 16.7% faster | 16.1% faster |
| 512² N=3 | 75.687 / 76.798 | 60.106 / 62.356 | 20.6% faster | 18.8% faster |
| 512² N=4 | 114.491 / 115.108 | 80.669 / 82.779 | 29.5% faster | 28.1% faster |
| 512² N=6 | 299.856 / 300.952 | 215.282 / 221.823 | 28.2% faster | 26.3% faster |
| 512² N=9 | 763.498 / 827.290 | 558.023 / 565.928 | 26.9% faster | 31.6% faster |
| 1024² N=9 | 1625.767 / 1742.880 | 608.433 / 890.467 | 62.6% faster | 48.9% faster |

The Full HD p95 contains two large outliers (810 and 890 ms), but remains below the serial
baseline. Re-run after the visual and workspace gates. The candidate workgroup size is fixed at
256, so devices with a lower `max_compute_workgroup_size_x` need an explicit compatibility path
before claiming portability across all adapters. Every raw 11-sample series is recorded in
`panorama-reducer-benchmark-samples.md`.

### ONNX

Output F32 materialization now uses an aligned byte-slice cast followed by one owned copy. An exact
native-endian bit-pattern contract covers negative zero, a NaN payload, and negative infinity.
Release conversion microbenchmark for 3,686,400 bytes: old per-element byte expansion median
107,119 ns; cast plus copy 97,083 ns across 15 samples x 8 copies (about 9.4% faster). This is
conversion-only. With the Nix-store ONNX Runtime library on `DYLD_LIBRARY_PATH`, the strict
host-staged GPU integration test passed and the complete 640x360 Add+ReLU path measured 6.097 ms
warm median over 15 samples (3 warmups), 2 GPU submissions, 7,372,800 readback bytes,
3,686,400 upload bytes, and 3 host copies. The result is not directly paired against the old
output materialization, so do not attribute the full-path change to that optimization. Existing
aligned-input borrowing removes a 3,686,400-byte temporary for the 640x360 RGBA F32 graph case.
ORT profiling and device-tensor/I/O-binding documentation require actual provider memory placement
for a no-copy claim:
<https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html>
<https://onnxruntime.ai/docs/performance/iobinding.html>

The direct `InferenceNode::run` path now shares the checked borrow-or-decode helper with graph
execution. A strict-runtime full `motionforge-onnx --all-targets` run passed, including direct
matching-layout and NCHW-to-NHWC conversion contracts and a real wgpu HostStaging test. A fresh
release run measured 0.765 ms median for direct CPU-provider inference (conversion metric below
0.001 ms) and 7.464 ms for the full HostStaging graph. These are not paired with the earlier
6.097 ms full-path baseline; report the proven reduction from 3,686,400 materialized input bytes
to zero, not a wall-time speedup. See `onnx-direct-input-tests.md` and
`onnx-direct-input-decision.md`.

### Object Marker

The graph shares one radius-4, sigma-1 blur between distance-peak extraction and marker fallback.
The graph contract verifies one horizontal/vertical Gaussian pair and the shared resource edges;
this removes two dispatches and one full-resolution RGBA32F intermediate. The distance transform
now uses an exact separable lower-envelope GPU method for extents with each axis <=2048, falling
back to the exact scan shader for larger axes. It keeps the public graph API and requires no host
readback. This is based on the linear-time method of Felzenszwalb and Huttenlocher, distinct from
PBA: <https://doi.org/10.4086/toc.2012.v008a019>.

Matched complete graph execution+readback benchmarks on Metal used 3 warmups and 11 measured
samples. Values are median/p95 milliseconds; output labels and contour fixtures matched:

| Fixture | Scan contour | Exact contour | Scan labels-only | Exact labels-only |
| --- | ---: | ---: | ---: | ---: |
| Sparse 640x360 | 59.881 / 61.098 | 56.988 / 57.660 | 49.935 / 50.610 | 46.999 / 48.047 |
| Grid 640x360 | 86.665 / 89.150 | 83.272 / 84.271 | 74.910 / 76.420 | 73.360 / 73.889 |
| Sparse 1920x1080 | 368.085 / 371.242 | 288.930 / 290.273 | 273.182 / 274.832 | 198.961 / 201.405 |
| Grid 1920x1080 | 555.381 / 561.802 | 476.116 / 485.177 | 462.818 / 463.425 | 386.820 / 393.324 |

That is 3.9-5.9% lower median at 640x360 and 14.3-27.2% at 1920x1080. The exact GPU oracle
checks all RGBA32Float channels against an independent brute-force CPU reference, including
threshold bytes 127/128, empty/full masks, ties, narrow images, partial groups, and both the
2048 candidate path and 2049 scan fallback. Removing the intermediate texture was rejected: it
saved an estimated 33.2 MiB at Full HD but did not yield a reproducible complete-path speedup.

A required-Metal isolated-stage run now measures the FH distance stage at 5.533 ms for 640x360 and
13.782 ms for 1920x1080, including RGBA32Float output readback. In the same run, 1920x1080
components took 109.626 ms and watershed with precomputed inputs took 32.247 ms. Each uses 259
dispatches under the existing static finite-budget contract; distance uses two. A prior run
measured components/watershed at 121.915/44.916 ms, so there is visible run variance. This makes
CCL the next algorithmic hotspot; PBA+ should wait until CCL work and full-pipeline timing are
addressed. The stage profile includes the CPU distance oracle, raw samples, and its synthetic
watershed-input caveat in `object-marker-stage-profile.md`.

### Multifocus

The fresh 11-sample pre-optimization baseline decoded 15 native 1280x960 JPEG frames and built
160x120 registration proxies. Slow adjacent pair medians were 0.492-0.585 s; ordinary pairs were
0.058-0.072 s. The 14-pair concurrent batch median was 1.122 s, p95 2.956 s. Synthetic phase-seed
was 61.844 ms; rotation-scale fallback was 235.095 ms. Reusing full-resolution luminance for the
proxy avoids repeating two frame-sized luminance conversions per registration. A matched 11-sample
run measured native 14-pair median 684→658 ms (3.8% nominal improvement), p95 795→688 ms; phase-seed
and rotation-scale fallback were effectively unchanged. This is a modest, fixture-specific gain,
not a broad speedup claim. The contract asserts bitwise-identical full-luma/proxy arrays.

A stride-6 search made the 14-pair batch 0.517 s versus 0.684 s, but the synthetic rotation-scale
case failed with `NoReliableMatch`; a stratified stride-8 search also failed transform fidelity.
Both candidates were reverted. Full 9x9 rotation/scale plus translation candidate search remains
the main slow path. Exact CPU parallel coarse-candidate scoring preserves candidate order and every
F32 score bit. A sequential release comparison measured the 14-pair batch at 0.751 s with one
Rayon thread and 0.644 s with four, while full `MultifocusNode` preparation was 0.760 s versus
0.775 s (same fingerprint `f40f9423f85a51d2`). Earlier runs showed a small Node win, but quiet
repeats do not establish it. Report the batch/helper result separately; do not claim a reliable
public-node speedup yet.

An exact affine-coefficient cache was then tested in two paired old/new runs and rejected:
batch/node medians were 0.705/0.682 s and 0.674/0.689 s on the old path, versus 0.839/0.958 s
and 0.637/0.632 s on the candidate. Fingerprints matched, but the candidate regressed sharply on
the first run and its p95 remained worse/noisier. Production code was removed; the exact-order
contract test remains. See `multifocus-affine-cache-decision.md`.

## Follow-up priority

1. Continue exact CPU Multifocus optimization, targeting slow exhaustive rotation/scale fallback
   pairs; the current candidate accelerates registration batches but has no stable full-node median
   win.
2. Verify Panorama's 256-lane reduction with the pixel oracle and visual review, then measure again
   on a supported-device matrix. Phase-correlation and lower-sample NCC alternatives remain rejected.
3. Continue Object Marker without changing its observable finite-budget CCL/watershed semantics.
   The exact Q=2 watershed prototype was 11.7–26.7% slower across all full-pipeline fixtures and
   was reverted; the 15-round CCL cap was rejected by a 134-edge one-tile foreground serpentine.
   Profile CCL and watershed stages independently before another production hypothesis. A
   block-equivalence solver is not a drop-in replacement because it changes intermediate labels
   and budget-status semantics. PBA+ remains a possible exact EDT experiment after stage profiling;
   compare against the current linear FH GPU path, preserve rectangular extents, and validate every
   distance value against the CPU oracle. Primary sources: [PBA paper](https://doi.org/10.1145/1730804.1730818)
   and [PBA/PBA+ implementation notes](https://www.comp.nus.edu.sg/~tants/pba.html).
4. Run ONNX profiling on a representative real model/provider when one is available; device interop
   remains out of scope until allocation ownership and synchronization can be proved.

The literature review is a source of candidates, not a claim that MotionForge's implementations are
globally optimal. For Multifocus, the reviewed methods trade focus-map quality, artifacts, and cost;
this slice only parallelizes the existing registration objective and preserves its exact results.
See the broad comparative study, [Multi-Focus Image Fusion: Algorithms, Evaluation, and a
Library](https://www.mdpi.com/2313-433X/6/7/60). For Panorama, phase correlation is a mathematical
proposal mechanism, while feature-based bundle adjustment changes the geometry and quality contract;
neither is a fair drop-in timing comparator without matching those semantics.

## Visual oracle

After `make examples-quality` passed, inspected `examples/multifocus/input/frame-001.jpg` with
`examples/multifocus/output/frame-001.png`: the output retains microscope composition and combines
detail from the focus stack without black crop borders, visible new seams, halos, or ringing. The
known softer/low-contrast appearance relative to the supplied reference remains a quality limitation,
not an artifact introduced by the parallel scoring change. Inspected
`examples/object_marker/output/autosplit-001.png` and
`examples/object_marker/output/autosplit-contours-001.png`: both touching disks remain separate,
with smooth circular labels and a continuous split boundary; no isolated specks or contour breaks
were visible. Inspected `examples/panorama/input/frame-001.png` and
`examples/panorama/output/frame-001.png` after the 256-lane reducer change: the stitched 3x3 scene
preserves all source markers and continuous grid features without visible gaps or doubled joins.
The output passes the weighted-RGBA pixel and seam oracle. No new visible visual artifact was
observed.
