# MotionForge Performance Competitiveness Plan

## Goal

Determine where MotionForge is already fast enough for its intended workloads and where it falls
behind mature image-processing and inference solutions. Establish reproducible, apples-to-apples
benchmarks before making cross-library claims. Optimize the complete user-visible path where it is
material, including synchronization, transfer, allocation, and output handling.

This plan complements [`release-readiness-0.1.md`](release-readiness-0.1.md), which tracks specific
release and implementation work. The current benchmark inventory and invocation commands live in
[`benchmarks/README.md`](../../benchmarks/README.md).

## Rules for comparison

- Do not compare timings unless algorithm semantics, input data, precision, output requirements,
  and timed boundary match. Different implementations may produce different answers while sharing
  a feature name.
- Keep algorithm-only and end-to-end measurements separate. End-to-end timing includes the costs
  the application pays: decode when in scope, upload, synchronization, readback, CPU processing,
  final output transfer, and encode when in scope.
- Compare CPU implementations on the same host and GPU implementations on the same device. Report
  the device, OS, compiler/runtime versions, provider, power mode when available, and all relevant
  settings. Do not compare an Apple GPU result directly with an NVIDIA CUDA result as a speed ratio.
- Include correctness or quality checks in every performance comparison. Exact label equality is
  appropriate for equivalent CCL; image algorithms with different semantics need documented
  tolerances and quality measurements.
- Report warmup, sample count, median, p95, and dispersion. Use enough samples to distinguish a
  change from run-to-run noise; preserve individual samples in machine-readable output.
- Benchmark small and large inputs. GPU launch overhead may make CPU faster for small workloads;
  peak throughput alone is not a universal dispatch rule.
- Avoid timing assertions in ordinary unit tests. Store repeatable benchmark baselines and use
  broad regression thresholds only in controlled performance CI.

## Current position

These are local Apple M1 Pro / Darwin arm64 results, not claims against another library:

| Capability | Current evidence | Assessment |
| --- | --- | --- |
| Euclidean distance transform | CPU, 1920x1080: 11.7 ms for single-seed/sparse-grid cases and 23.2 ms for checkerboard | Strong algorithmic result; throughput is about 43–85 images/s for this operation alone. Needs same-host reference-library measurements. |
| Region tables | 9,216 2D labels: 0.119 ms; 8,192 3D labels: 0.123 ms | Strong scaling result against the previous MotionForge algorithm; fixtures are small and synthetic, so not a broad library comparison. |
| Connected components | CPU, 512x512: 1.56–5.73 ms on checkerboard, dense, and deterministic-noise fixtures | Good standalone CPU baseline; compare against CPU libraries and a GPU implementation on matched inputs. |
| Object Marker | Full HD graph plus readback: 363–670 ms on sparse/grid fixtures; 842–848 graph passes and up to 74.6 MB readback | Weak for interactive full-HD use. Profile propagation, per-pass scheduling, contour output, and transfer separately before selecting the next optimization. |
| Panorama | Nine 512x512 inputs: 799.7 ms; nine 1024x1024 inputs: 1.77 s for layout execution/readback | Suitable for offline stitching; slow for interactive use. Current benchmark excludes final image readback and encoding. |
| Multifocus | Four of fourteen registration pairs: 0.505–0.632 s each; parallel batch: 0.966 s median / 1.409 s p95 | Largest known preparation bottleneck. Registration remains CPU-bound and synchronous before graph execution. |
| ONNX | Synthetic Add+ReLU host-staged pipeline: roughly 5–10 ms; 7.37 MB readback and 3.69 MB upload | Not enough to assess real inference performance. Requires representative models and provider-by-provider profiling. |

“Strong” here means promising relative to MotionForge's prior implementation or practical for a
stated workload. It does not mean faster than OpenCV, cuCIM, NPP, ITK, or ONNX Runtime.

## Comparison matrix

### CPU image and scientific algorithms

Compare equivalent operations with OpenCV, ITK, and SciPy/scikit-image where semantics align:

- exact Euclidean distance transform with the same foreground convention, spacing, precision,
  border behavior, and output type;
- connected components at 4/8 connectivity (2D) and 6/18/26 (3D), checking canonicalization;
- region count, centroid, bounds, perimeter, and physical calibration only when definitions match;
- classic morphology and adaptive threshold only with matched structuring element, border policy,
  quantization, and threshold rule.

Record both the primitive operation and any conversion required to move data into the comparator's
format. Exclude Python call overhead in one result and include it in a separate application-level
result if Python is a realistic deployment path.

### GPU primitives and segmentation

On a CUDA-capable host, compare supported equivalent operations with NVIDIA NPP and cuCIM; compare
OpenCV CUDA where its operation and semantics match. On Apple hardware, report MotionForge's Metal
path independently and compare only with available Apple-native implementations that expose an
equivalent operation.

For Object Marker and watershed, first define matching marker, connectivity, boundary, and
nonconvergence semantics. Report GPU execution, submissions/dispatches, bytes transferred, CPU
post-processing, and end-to-end time separately. A faster result with different segmentation
semantics is not a direct win.

### Panorama and registration

Compare PanoramaNode to OpenCV Stitcher only on scenes where both produce the same intended output
class. The current MotionForge path emphasizes unordered all-pairs translation/layout on a fixed
canvas; OpenCV panorama mode targets perspective-transformed photographs and spherical projection.
Document these differences and compare placement error, overlap/seam quality, and final output
alongside latency. Measure full output materialization and encoding as a separate end-to-end case.

For Multifocus registration, compare against a CPU reference with the same transform family,
search bounds, confidence gates, and crop behavior. Any GPU proposal must include control readback,
graph replanning, warp execution, and final output in its end-to-end number.

### ONNX

Use ONNX Runtime's performance/profiling tools and the same ORT build/provider where possible.
Benchmark at least one representative application model plus a small model, recording model load,
warm inference, operator/kernel profile, tensor preparation, input/output bytes, copies, provider,
and complete MotionForge graph latency. A generated Add+ReLU model remains a host-staging microbench
only. Do not claim GPU inference or zero-copy from a CPU-provider run.

## Work packages

### P0 — Make the benchmark harness comparable

- Add a common report format for machine, software versions, workload, timed boundary, warmups,
  samples, median/p95, bytes, copies, submissions, and correctness result.
- Store raw per-sample data in JSON or CSV next to the existing human-readable output.
- Add paired/interleaved baseline-vs-candidate timing where code paths are available in one process.
- Mark every benchmark as algorithm-only, graph execution, or end-to-end.
- Keep fixtures deterministic and publish how they were generated.

### P1 — CPU scientific comparison

- Add equivalent CPU baselines for distance transform, connected components, and region properties.
- Cover 512², 1080p, and a larger scientific volume, plus sparse, dense, checkerboard, and
  many-label patterns.
- Assert output equality or report the exact semantic discrepancy before comparing speed.
- Identify where MotionForge's O(P) or one-pass paths are already sufficient and avoid needless GPU
  migration for small workloads.

### P2 — GPU and Object Marker bottlenecks

- Split Object Marker into graph construction, compilation, GPU execution, readback, contour decode,
  and full end-to-end timings.
- Vary resolution, density, object count, contour complexity, and iteration budget.
- Measure submission count and per-pass count; determine whether convergence can be checked without
  unrolling hundreds of dependent passes while preserving a typed nonconvergence result.
- Run NPP/cuCIM/OpenCV CUDA comparisons only on compatible hardware and matching operations.

### P3 — Panorama and Multifocus

- For Panorama, vary source count and resolution and include final stitched-image readback. Preserve
  shuffled order, placement correctness, seam checks, and quality metrics.
- For Multifocus, split decode, registration, crop, graph lowering, upload, GPU fusion, output
  readback, and encode. Reproduce the four slow registration pairs individually.
- Prototype CPU candidate-search reductions and staged GPU registration only behind differential
  registration tests; accept only on complete time-to-final-output and quality.

### P4 — Representative ONNX comparison

- Select a real model representative of intended use, pin its checksum and input shape, and compare
  CPU and available providers.
- Use ORT profiling to separate operator and kernel work from MotionForge staging.
- Report p50/p95, throughput under batching, warm/cold costs, and memory/copy counts.
- Evaluate graph-level provider interop only when runtime/device identity, allocation ownership,
  synchronization, and copy evidence are real and testable.

### P5 — Controlled performance regression gates

- Establish machine-specific baselines for at least one supported CPU target and each maintained GPU
  backend.
- Add controlled CI performance jobs only where hardware, power state, and driver/runtime versions
  can be pinned sufficiently to make regression thresholds meaningful.
- Keep normal CI hardware-tolerant; publish skips separately from passes.
- Update README claims only from reproducible, documented comparisons.

## Priorities

1. Improve measurement consistency before making competitor-performance claims.
2. Profile and reduce full-HD Object Marker latency/readback, because it is currently hundreds of
   milliseconds and has hundreds of graph passes.
3. Reduce Multifocus registration tail latency, especially the four slow pairs.
4. Add real-model ONNX results; do not optimize the synthetic model beyond staging/copy costs.
5. Measure complete Panorama output cost and compare only workloads with aligned semantics.
6. Extend CPU-library and device-specific GPU comparisons to the scientific primitives.

## Exit criteria

This plan is complete when:

- each advertised performance-sensitive feature has a named workload, timed boundary, and
  reproducible baseline;
- at least the primary CPU and GPU capabilities have equivalent external-library measurements or a
  documented reason no comparable implementation exists;
- representative Object Marker, Panorama, Multifocus, and ONNX workloads have end-to-end numbers;
- all optimizations preserve their correctness/quality contracts and report transfer and
  synchronization costs;
- every public performance statement identifies its machine, workload, method, and limitations;
- no claim of general superiority is based solely on a comparison with MotionForge's previous code.

## External references

- [NVIDIA cuCIM performance overview](https://developer.nvidia.com/blog/?p=29953) — reports GPU image-operation comparisons with scikit-image and cautions that launch overhead changes the result for small images.
- [NVIDIA NPP distance transform](https://docs.nvidia.com/cuda/pdf/NPP_Library.pdf) — documents an exact GPU Euclidean distance transform using PBA+.
- [OpenCV Stitcher](https://docs.opencv.org/5.0/main_modules/classcv_1_1Stitcher.html) — documents panorama and scan modes and their geometric assumptions.
- [ONNX Runtime profiling tools](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html) — describes per-operator and GPU-kernel profiling.
- [GPU connected-components evaluation](https://publications.graphics.tudelft.nl/papers/121) — motivates testing across image patterns, component counts, and foreground fractions.
