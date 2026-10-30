# MotionForge Algorithm Efficiency and GPU Residency Plan

## Objective

Audit the efficiency of every application-facing capability implemented in this repository.
For each capability, determine whether its current algorithm and implementation are competitive
for the intended workload, whether CPU parallelism/SIMD or GPU execution fits the dataflow, and
what evidence would justify a change.

The audit compares MotionForge with the fastest relevant published approaches and mature
implementations where semantics match. It does not assume that a paper's reported speedup transfers
to MotionForge hardware, nor that GPU execution is faster after transfers and synchronization.
No implementation change is authorized by this plan alone; each optimization becomes its own
bounded, test-first slice with an independent correctness/quality contract.

This is the canonical merge of the former algorithm-efficiency and GPU-residency audit plans. It
covers both algorithmic improvement and placement decisions (CPU, GPU, or mixed execution) under
one evidence contract. Benchmark comparison methodology remains in
[`performance-competitiveness.md`](performance-competitiveness.md).

## Audit rules

- Include every public capability and the path that actually executes it: facade, graph node,
  session/host adapter, backend, examples, benchmarks, and CPU reference where present.
- Classify host work as CPU reference, CPU-only operation, active hot path, host control/metadata,
  decode/encode conversion, or unavoidable synchronization. A CPU reference is not an implicit
  runtime fallback.
- Analyze three independent dimensions for every algorithm: algorithmic method/complexity,
  implementation efficiency (memory locality, SIMD, allocations, dispatches, synchronization), and
  execution placement/parallelism (CPU threads, GPU, or mixed pipeline).
- Compare like with like: same mathematical definition, connectivity/border policy, precision,
  color/alpha model, output requirements, input distribution, and timed boundary. If semantics
  differ, report a quality/accuracy trade-off rather than a direct speed ratio.
- Use primary research papers for algorithmic alternatives and official implementation documents
  for production libraries. Link DOI, publisher, arXiv, or official documentation directly. Record
  publication year, claimed complexity, hardware, input scale, and limitations; never repeat a paper's
  speedup without its comparison conditions.
- Establish current reproducible MotionForge baselines before claiming a regression or improvement.
  Separate kernel/algorithm time from graph construction, compilation, upload, synchronization,
  readback, output materialization, decode, and encode.
- Profile before porting or rewriting. Include allocations, bytes moved, graph/pass count, launch and
  synchronization count, working-set size, and scaling behavior where measurable.
- Test representative small and large workloads and adversarial distributions, not only synthetic
  best cases. Preserve raw samples, warmup policy, machine/runtime details, median, p95, dispersion,
  and correctness/quality evidence.
- Do not weaken correctness, deterministic ordering, typed failure, color/precision behavior, or
  visual quality to obtain a faster number without an explicit documented quality contract.
- Keep `RenderGraph` as the only composition API, effects declarative, neutral crates backend-free,
  and CPU references available when they are part of the correctness contract.

## Coverage catalogue

This catalogue is exhaustive at the capability-family level. During Phase 0, analysts must expand
each family into a row for every public operation/configuration and link it to its defining symbols,
callers, tests, fixtures, benchmarks, and shader/pass implementations. New families found by search
must be added before the inventory is considered complete.

| Workstream | Capability families and principal code areas | Lead analysis |
| --- | --- | --- |
| Image kernels | Classic pixel transforms and thresholds; blur; Sobel/gradients; morphology; blend/compositing; color transforms, grading and LUTs; color management; statistics/histograms/equalization/levels; spatial translation/affine/projective warps; shader effects and pointwise fusion. `crates/algorithms/{classic,blur,morphology,blend,color,color_management,gpu_statistics}.rs`, `crates/fx/`, shader sources. | Parallel analyst: image kernels |
| Registration and temporal vision | FFT/phase correlation; dense optical flow; motion vectors and trajectory smoothing; stabilization and rolling-shutter correction; similarity registration; Multifocus alignment/fusion; Panorama registration/layout/stitch; optical-flare generation, detection and tracking; temporal blend/denoise/interpolation/deflicker. `crates/algorithms/{lib,multifocus,similarity_registration,panorama,flare,flare_tracking}.rs`, `crates/fx/{lib,temporal,color}.rs`. | Parallel analyst: registration/effects |
| Segmentation and scientific imaging | Exact distance transforms; 2D/3D connected components; region measurements; watershed; Object Marker distance/peaks/marker assignment/fill/boundaries/contours; scientific contour extraction; registration/tracking; segmentation metrics; volume operations; dataset chunk scheduling and metadata. `crates/algorithms/{statistics,gpu_watershed,object_marker}.rs`, `crates/science/`, `crates/core/scientific.rs`. | Parallel analyst: science/segmentation |
| Runtime and backend execution | Graph construction/validation/optimization; resource lifetimes/allocation reuse; fusion; tiling; dispatch/submission and pipeline caching; WGPU and Metal execution; host/device transfer and readback; session batching/streaming/temporal state; tracing/reporting. `crates/gpu/`, `crates/wgpu/`, `crates/metal/`, `crates/motionforge/{session,compositing,algorithm_nodes}.rs`, `crates/fx/`. | Coordinator |
| Inference and tensor integration | ONNX model loading/inference, tensor descriptors/conversions, provider selection, CPU host staging, provider-specific interop/zero-copy contracts. `crates/onnx/`, `crates/gpu/interop.rs`, graph/session external operations. | Coordinator |
| Media and scientific IO | Image/video decode and encode, pixel-format conversion, packet/frame writer, cache and stream scheduling, EXR/HDR planes, scientific formats/dataset adapters. `crates/io/`, `crates/exr-sys/`, relevant CLI paths. | Coordinator |

## Per-capability audit record

Each capability row in the resulting audit must contain:

1. **Contract and semantics:** public API, accepted inputs, outputs, error/convergence behavior,
   precision/color/metadata, determinism, and any known approximation.
2. **Reachable execution path:** facade/example/CLI caller through graph/session/backend or CPU
   implementation; whether the path is actually used in normal execution.
3. **Current implementation:** algorithm family, asymptotic work/memory, critical loops, parallel
   decomposition, allocations, memory access, kernel/pass count, synchronization and transfer.
4. **Best relevant known methods:** primary sources, publication facts, algorithmic complexity,
   intended semantics, reported scale/hardware, and why the method may or may not fit this workload.
5. **Matched baselines:** current MotionForge measurements plus external library/device baseline
   where feasible; clearly mark unavailable or non-comparable results.
6. **Finding:** bottleneck supported by profile/evidence, expected ceiling, implementation risk,
   semantic risk, and confidence level.
7. **Decision:** keep, tune CPU, parallelize/SIMD CPU, add/use GPU graph path, reduce transfer or
   passes, replace algorithm, or defer pending a named prerequisite.
8. **Falsification and acceptance:** reproducible workload, correctness oracle, benchmark boundary,
   and evidence that would disprove the recommendation.

## Phases

### Phase 0 — Full repository inventory

- Enumerate all public facade exports, graph node/effect types, algorithm functions, session and IO
  operations, optional features, concrete backend paths, examples, and benchmark targets.
- Expand the coverage catalogue into a capability checklist with an owner and evidence links.
- Trace callers so unused helpers and CPU references are not mistaken for production hot paths.
- Reconcile the checklist against `rg` results over exported symbols, shader registrations, examples,
  and tests. Mark excluded infrastructure/metadata explicitly with its reason.

### Phase 1 — Parallel code and literature audits

- Analyze disjoint workstreams in parallel. Every observation must identify code symbols and tests,
  not just crate names.
- Search primary papers for algorithm alternatives and official documentation/source for mature
  implementations. Challenge each source for semantic match and benchmark comparability.
- Produce severity-ranked findings without editing production code or treating an unmeasured
  hypothesis as a defect.
- Independently challenge synchronization, copies, data residency, CPU/GPU crossover, precision,
  numerical stability, adversarial input scaling, and API limitations.

### Phase 2 — Synthesis and benchmark design

- Merge duplicate findings and identify shared bottlenecks (for example, a slow graph may be
  limited by repeated barriers rather than its per-pixel algorithm).
- Select workloads from real checked-in examples plus deterministic scale/distribution fixtures.
- Define exact output/reference checks and separate algorithm-only from end-to-end timings.
- Establish the baseline command, environment, device/provider, sample policy, and machine-readable
  result format for each capability before optimization work starts.

### Phase 3 — Controlled experiments

- Rank candidates by measured user impact, achievable speedup, confidence, implementation risk,
  correctness risk, and portability.
- For each selected capability, compare the smallest relevant alternatives: improved current method,
  CPU parallel/SIMD implementation, GPU graph implementation, and published/library approach when
  a fair executable baseline exists.
- Keep experiments isolated and reversible. No speculative API layer or unrelated refactor.
- Run test-first correctness/quality validation, strict backend evidence where applicable, examples
  quality, and visual review for image effects.

GPU-specific acceptance rules for every experiment:

- Inputs should already be GPU-resident, or the benchmark must include upload and describe why the
  transfer is part of the intended user path.
- Keep intermediate data on GPU through downstream graph operations where possible. Include any
  compact control readback, synchronization, graph replan, final output readback, and encode cost.
- Do not route existing host APIs invisibly through a GPU. Use the existing `RenderGraph` and
  `GraphSession` boundaries; staged control/replanning requires its own architecture decision.
- Preserve CPU references as independent correctness oracles. Strict GPU execution is required to
  claim a GPU implementation; synthetic capabilities and host staging do not prove device execution
  or zero-copy.
- Distinguish an algorithm change (such as a different watershed, interpolation, or panorama model)
  from a placement change. Algorithm changes require an explicit quality contract and visual review.

### Phase 4 — Roadmap and closure

- Record each candidate as accepted optimization, CPU retained by evidence, already GPU-resident,
  semantically non-equivalent, or blocked by a named runtime/hardware/API boundary.
- Promote accepted candidates into bounded implementation plans with test, benchmark, artifact,
  performance, and visual-oracle acceptance criteria.
- Update `docs/status.md`, `docs/roadmap.md`, and the performance plan with evidence-backed
  priorities; do not claim “fastest in the world” unless a comparable published or executable
  benchmark supports that wording.

## Initial prioritized hypotheses from parallel review

The findings below are code-grounded hypotheses for the benchmark/design phase, not accepted
optimization claims. The cited papers establish candidate algorithm families, not expected speedups
on MotionForge hardware.

| Priority hypothesis | Evidence to investigate | Candidate methods / primary sources | Required falsification |
| --- | --- | --- | --- |
| P0: repeated neighborhood accumulation in dense Lucas–Kanade flow | CPU and WGSL compute structure-tensor sums independently for each output pixel; work grows approximately `O(P·r²)`. The flow path is GPU-capable already, so this is an algorithm/data-reuse issue, not a CPU-to-GPU port. | Precompute gradient products and separable box sums/integral images; compare with parallel integral-image LK ([JSME study](https://doi.org/10.1299/jsmermd.2013._2A2-J01_1)), eFOLKI ([Plyer et al.](https://doi.org/10.1007/s11554-014-0423-0)), and optionally DIS ([paper](https://arxiv.org/abs/1603.03590), with different quality semantics). | Flow endpoint/error and confidence agreement across radii, scales and known motion; include intermediate bytes and all passes. |
| P0: repeated neighborhood scans in morphology and adaptive threshold | CPU rectangular morphology and GPU morphology scan full neighborhoods; host adaptive threshold and Object Marker Gaussian adaptive threshold also repeat per-window work (`O(P·r²)`). Their border/kernel semantics differ. | Separable sliding min/max or block prefix/suffix morphology (van Herk/Gil-Werman, [DOI](https://doi.org/10.1016/0167-8655(92)90069-C)); summed-area tables for box adaptive threshold ([Bradley & Roth](https://doi.org/10.1080/2151237x.2007.10129236)); separable Gaussian for the distinct Gaussian threshold contract. | Radius/shape/border sweeps; exact mask/output agreement; count extra passes, temporary traffic, and CPU/GPU crossover. |
| P0: pairwise metric loops may dominate scientific evaluation | Hausdorff and boundary F1 currently search point sets pairwise (`O(F·G)` / `O(B₁·B₂)`). | Exact distance fields via separable linear-time EDT ([Felzenszwalb & Huttenlocher](https://toc.uchicago.edu/articles/v008a019/)). | Compare exact distances/metric values on sparse, dense and empty masks, preserving physical spacing and boundary definitions; sweep image size. |
| P1: scientific translation registration scales with search area | Current normalized-correlation search recomputes image work per candidate shift (`O(P·Sx·Sy)`); no dedicated baseline is listed. | Correlation surfaces / phase correlation or FFT approaches, only if normalization, overlap, score and tie-break semantics can be retained. | Exact shift/score on generated translations, noise, low texture and varying search windows; include upload/readback if GPU is tested. |
| P1: large-window cross-correlation may repeat full-image work | CPU normalized cross-correlation evaluates each candidate shift with repeated scans; the GPU phase-correlation path is a distinct algorithm/contract. | FFT correlation plus summed-area statistics where mathematically equivalent; Cooley–Tukey provides `O(P log P)` FFT ([paper](https://doi.org/10.1090/s0025-5718-1965-0178586-1)). | Compare selected shifts and scores under exact overlap/normalization rules; vary search size and image dimensions. |
| P1: contours have a compound cost and no isolated performance baseline | Scientific contour extraction includes CCL, hole fill, border tracing and closed Douglas–Peucker simplification; GPU Object Marker edge contours have a different contract. | Profile stages; assess simplification worst cases and Suzuki–Abe border following ([DOI](https://doi.org/10.1016/0734-189X(85)90016-7)). | Dense/noisy/checkerboard/thin contours, topology and area checks, per-stage timings; do not substitute Object Marker contours without contract proof. |
| P1: Multifocus fallback registration is CPU-bound | Four measured pairs take roughly 0.505–0.632 s versus about 0.059–0.062 s for the other ten. Crop/output extents must be known before current graph execution. | Batched GPU scoring with one compact result readback and staged graph planning; optionally Fourier–Mellin rotation/scale plus phase correlation ([Reddy & Chatterji](https://doi.org/10.1109/83.506761)). | Transform error, confidence/ambiguity classification, crop equivalence, and full 15-frame time through readback. |
| P1: Object Marker latency and Panorama all-pairs scale need decomposition | Object Marker currently runs hundreds of GPU passes with large contour/status readback; Panorama uses all-pairs registration (`N(N−1)/2`) and reported benchmark omits final image materialization. | Profile stage/pass/transfer costs before changing methods. For general panorama, Brown–Lowe ([author copy](https://www.cs.ubc.ca/~lowe/papers/07brown.pdf)) and multiresolution blending ([Burt–Adelson](https://cs.brown.edu/courses/cs129/2020_Fall/labs/lab_compositing/BurtAdelson_LaplacianPyramidBlending_1983.pdf)) have different geometric/quality contracts and are references, not drop-in speed comparators. | Full path across source count/resolution, output readback, placement and seam quality; adversarial segmentation patterns and decode/readback split. |
| P2: serial 3D labeling merits GPU-resident feasibility test | `connected_components_3d` is serial BFS over host memory (`O(V)`); current contract is host-owned, so naive GPU migration adds transfers. | Block-based GPU CCL ([Allegretti et al.](https://doi.org/10.1109/TPDS.2019.2934683)); exact connectivity/canonicalization must match. | 6/18/26 connectivity, varied component density, exact labels, and separately GPU-resident versus host end-to-end timing. |
| P2: watershed pass count may be more important than arithmetic | Object Marker has GPU component/watershed propagation and checks; current full-HD workloads issue hundreds of passes. | Compare bounded propagation with block/equivalence/frontier families; recent parallel watershed partitioning ([JPDC 2025](https://doi.org/10.1016/j.jpdc.2025.105140)) has different semantics until proven otherwise. | Preserve labels, boundaries, tie policy and typed nonconvergence; measure pass count, execution, transfer and output decode separately. |
| P1: CLI decode/execute/encode throughput is unmeasured | CLI decodes sequentially through FFmpeg software scaling, copies strided rows into packed host buffers, keeps three GPU frames in flight, then reads output back for CPU encoding. | Pipeline overlap, bounded queues, hardware decode/encode, and device interop are separate candidates; consult FFmpeg/vendor docs, not unrelated shader papers. | Stage timings plus full-file throughput/latency, varied codecs/pixel formats/resolutions/frame rates and queue depths; verify ordering/timestamps and bounded memory. |
| P1: scientific chunk IO exposes bounded but serial processing | OME-Zarr `process_chunks` is row-major and retains one payload at a time; `max_resident_chunks` is a bound, not worker concurrency. | Evaluate bounded read/compute/write pipelines and filesystem behavior before parallelizing callbacks. | Throughput and peak residency over chunk sizes/storage, while preserving deterministic reporting and failure/cancellation behavior. |
| P1: ONNX host-staged execution is copy/submission-bound in current microbench | Synthetic Add+ReLU path reports ~7.4–10.4 ms versus ~0.68 ms provider execution, 7.37 MB readback, 3.69 MB upload, and two GPU submissions. Graph executor path uses CPU provider; synthetic provider contracts are not proof of device-native inference. | Representative models and real provider profiling; only add provider-native interop after device identity, allocation ownership, synchronization, and copy behavior are executable and observed. | Separate cold load, warm provider kernel, tensor conversion, each transfer, submission and complete path for real representative models. |
| P2: runtime optimizations lack broad workload coverage | Graph fusion, plan pruning, allocation planning, tiling and batching exist. The existing runtime benchmark covers one fixed synthetic 1080p chain and does not sweep branching, format, pass count, warm/cold compile, temporal history, tiles, or outputs. | Benchmark scheduling and memory/dataflow choices empirically; use compiler/runtime research only when the optimization model maps to MotionForge's semantics. | Compare optimized/unoptimized plans with identical outputs; report compile time, submissions, allocations, physical evidence separately from logical slots, and throughput/latency. |

## GPU placement decision register

This register carries forward the explicit GPU-residency candidates and prevents a kernel port from
being treated as the default remedy:

| Candidate | Current placement | Decision rule |
| --- | --- | --- |
| Multifocus registration and crop control | Synchronous CPU before GPU fusion; graph output extents must be known before execution. | Test batched candidate scoring with one compact control readback and the full planning/replanning path. Retain CPU if control synchronization outweighs scoring savings. |
| Optical Flare source tracking | CPU local-maximum/top-k/stabilization helper; GPU luminance extraction/reduction exists. | Offload only if bounded candidates feed later GPU work, or one small readback beats the current host scan; preserve deterministic ties and reset behavior. |
| 3D connected components | Serial CPU BFS over host `VolumeMask`; measurements on host. | Consider a GPU-resident scientific graph contract for large volumes. Do not add hidden upload/readback to the host API. Preserve connectivity and canonical labels. |
| Object Marker contours | GPU segmentation and edge topology; host validates/groups GPU-produced records. | Profile transfer and decode separately. Compact output before porting serialization; retain host vectors where required by the result contract. |
| CPU image-reference helpers | Many operations have graph/GPU equivalents. | Trace actual consumers. Keep references; use graph-native operations for resident processing. Add kernels only for missing semantics or proven hot paths. |
| CPU watershed and brightness alignment | Host algorithms; GPU watershed/marker paths exist with potentially different semantics. | Define tie, connectivity, boundary, output and convergence semantics before claiming equivalence. |
| Decode/encode and ONNX providers | FFmpeg and inference providers own execution and copies. | Treat as IO/provider interoperability. Require runtime/device evidence, allocation ownership, synchronization, and complete-path measurements. |

Other early conclusions: simple per-pixel effects are generally `O(P)` and likely limited by bandwidth/dispatch rather than a missing asymptotically faster algorithm; optimize fusion and data residency first. Exact 2D EDT is already separable `O(P)` CPU work. Temporal stabilization controls operate on small metadata vectors. Dice/IoU are linear reductions. Panorama's core work and most Object Marker stages already run on GPU. These conclusions remain subject to the full inventory and profiles.

### Literature and comparison caveat

“Fastest in the world” is not a stable property independent of input distribution, precision,
hardware, data residency, output contract, and quality. The audit will compare algorithm families
and reproduce relevant published/library baselines when possible; it will not transfer paper
speedup claims directly to MotionForge. Every paper citation in the final audit must be checked for
primary-source validity and its reported hardware/input conditions.

## Definition of complete

The audit is complete only when:

- every capability discovered in Phase 0 has a filled audit record or an explicit no-compute/metadata
  exclusion;
- each recommended algorithmic alternative has a directly linked primary source and an explanation
  of semantic and hardware comparability;
- every performance conclusion is supported by source inspection plus a profile or reproducible
  measurement, or is clearly labeled an unverified hypothesis;
- all CPU/GPU and end-to-end boundaries, transfers, synchronization, and known quality trade-offs
  are recorded;
- the prioritized implementation roadmap names acceptance tests/fixtures, benchmarks, and required
  hardware for each selected slice;
- no implementation, test, or example result is presented as passing unless it was actually run.

## Current state

- Scope: full repository capability audit. Implementation proceeds in separately bounded slices.
- Workstreams: image kernels, registration/temporal vision, segmentation/scientific imaging, plus
  coordinator review of runtime, inference, and media IO.
- Existing benchmark baselines and methodology: [`performance-competitiveness.md`](performance-competitiveness.md)
  and [`../../benchmarks/README.md`](../../benchmarks/README.md).
- Parallel read-only analysis has identified initial candidates in dense flow, morphology,
  adaptive threshold, scientific metrics/registration/contours, Multifocus, and Object Marker.
- All four parallel read-only passes are complete. Runtime/inference/IO review additionally found
  missing end-to-end CLI and chunk-IO benchmarks, a synthetic CPU-provider-only ONNX benchmark, and
  limited breadth in runtime benchmark workloads.
- Final inventory reconciliation and the full audit's benchmark selection remain open; the
  parallel reports are candidate findings, not a completed repository-wide efficiency proof.
- First bounded implementation slice is complete: scientific Hausdorff uses pairwise scans for
  sparse sets and the existing exact CPU EDT above a measured conservative crossover. Its tests,
  benchmark, and decision evidence are in
  [`../audits/2026-10-29/algorithm-efficiency/`](../audits/2026-10-29/algorithm-efficiency/).
- Dense Boundary F1 was an O(B₁·B₂) hotspot (about 1.25 s for one random 50%-foreground 256×256
  call). An exact row-indexed range lookup is now implemented with a measured pairwise fallback;
  the dense matched median is 8.37 ms, with sparse and high-radius crossover evidence retained in
  [`../audits/2026-10-29/algorithm-efficiency/boundary-f1-range-lookup-verification.md`](../audits/2026-10-29/algorithm-efficiency/boundary-f1-range-lookup-verification.md).
  The architect challenge and falsifying tests remain documented in
  [`../audits/2026-10-29/algorithm-efficiency/boundary-f1-range-lookup-review.md`](../audits/2026-10-29/algorithm-efficiency/boundary-f1-range-lookup-review.md).
- The initial brief and independent challenge are retained at
  [`../audits/2026-10-29/algorithm-efficiency/brief.md`](../audits/2026-10-29/algorithm-efficiency/brief.md)
  and [`../audits/2026-10-29/algorithm-efficiency/challenge.md`](../audits/2026-10-29/algorithm-efficiency/challenge.md).
- The old standalone `gpu-residency-audit.md` has been merged into this canonical plan and removed.
- The exact Boundary F1 range lookup and direct/index crossover now preserve the inclusive threshold
  predicate; the dense 256×256 benchmark improved from about 1.25 s to 8.37 ms. Sparse, compact,
  checkerboard, and high-radius measurements are recorded in the follow-up verification report.
- Dense CPU Lucas–Kanade now selects a separable row-ring accumulation at radius >=5. Call-local
  scratch is `width * (2r+2) * 24` bytes; the direct path remains selected below radius 5 and for
  tiled calls. Release medians improved 28× at 320×240/r5 and 29× at 640×360/r5. A radius-4
  candidate exceeded the full-field tolerance at 640×360 and was rejected. The GPU shader received
  the CPU-parity border correction but still performs the original `O(P r²)` direct neighborhood
  scan. RGBA8 luma scale is now aligned with the byte-scale CPU oracle, and strict Metal tests cover
  full fields through radius 16, low contrast, singular windows, and borders. An 11-sample paired
  benchmark rejected the one-pass workgroup-shared luma candidate: it lost to direct at r=5/9/16
  for both tested fixtures and both completion/readback timings. A graph-native three-pass
  separable moment sum now runs for r>=5 using two GPU-resident RGBA32F maps (63.3 MiB scratch at
  1080p); direct remains at r1/r3. Strict Metal differential tests include a near-cutoff window,
  and an 11-sample release benchmark found the separable path faster at all tested r>=5 sizes:
  640x360 r5/r9/r16 submit-to-ready 2.203/1.306, 5.204/1.776, and 11.089/1.932 ms; Full HD r5/r9/r16
  15.266/7.677, 40.822/11.021, and 113.524/13.105 ms (direct/separable). The largest observed
  component error was 2.63e-5; outputs retained exact singular classification. Measurements include
  both frame uploads and are specific to the M1 Pro Metal adapter. No public API changed; the direct
  path remains for small radii. Evidence is in
  [`../audits/2026-10-30/algorithm-efficiency/dense-flow-gpu-experiment-brief.md`](../audits/2026-10-30/algorithm-efficiency/dense-flow-gpu-experiment-brief.md)
  and [`../audits/2026-10-30/algorithm-efficiency/dense-flow-gpu-decision.md`](../audits/2026-10-30/algorithm-efficiency/dense-flow-gpu-decision.md).
