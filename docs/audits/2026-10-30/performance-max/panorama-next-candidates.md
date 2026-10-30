# Panorama next performance candidates

## Scope and current contract

This is a read-only follow-up to the 2026-10-30 performance audit. The public behavior is an
unordered, arbitrary-count panorama: every source pair is registered, validated for overlap and
content, then used by the pose/consistency solver. Caller order must not determine the geometric
result. The current large-image route uses 64x64 thumbnails at 512x512 input and searches a
128x128 translation surface per pair. Each candidate uses the same 256 stratified luminance
samples and serial f32 accumulation. A deterministic reduction selects the top and runner-up;
full-resolution feature validation then applies overlap/content thresholds before pose solving.
The production API and full-resolution checks must remain unchanged for any scoring optimization.

The checked-in nine-image 512x512 scene is a 3x3 crop set submitted in shuffled order. Its verifier
checks expected placements, marker preservation, pixels, and seams. It is useful but not broad
coverage: it is chiefly textured, grid-aligned, and does not by itself cover large translations,
low texture, repeated patterns, partial overlap boundaries, or different device limits.

## Evidence from prior candidates

The current baseline is 238 graph passes for nine 512x512 inputs and 826.342 ms median on the
recorded M1 Pro Metal run; at 1024x1024, the same nine-source graph took 1723.558 ms. These timings
include uploads and layout readback, but do not read back the rendered panorama pixels. They are
local measurements, not portable performance claims. Details and raw samples are in
[`findings.md`](findings.md) and [`verification.md`](../panorama-coarse-ncc-layout/verification.md).

The experiment record rules out three tempting shortcuts as drop-in changes:

| Candidate | Evidence | Decision |
| --- | --- | --- |
| Cached phase correlation | On the checked-in set, only 15/36 pair controls matched NCC; it changed acceptance/ambiguity decisions. | Reject as replacement. May only return proposals if a separately proven guard preserves all current outcomes. |
| Fewer NCC samples (12x12 or 8x8) | Matched only 21/36 or 7/36 pair controls, with large changes in accepted edges. | Reject. The speed gain changes pose evidence. |
| Larger workgroups / cooperative reduction | 16x16 workgroups retained 36/36 bitwise controls but lost end-to-end at every tested source count; cooperative reduction changed a periodic input from ambiguous to falsely accepted. | Reject. Arithmetic ordering and whole-call timings are part of the contract. |

## Literature and applicability

The strongest directly relevant literature hypothesis is fast NCC using convolution/FFT for the
cross-correlation term, with running sums or integral-image methods for overlap-dependent
normalization. Ruiz et al. describe evaluating NCC at all offsets, use running sums for local means
and variances, and zero-pad before FFT so circular wrap does not contaminate ordinary correlation.
This is primary research on GPU image registration, but it handles large template/search regions
and microscopic registration; it does not establish a win for MotionForge's small 64x64 thumbnail
and 256-sample-per-shift score. [Ruiz et al., *Non-rigid Registration for Large Sets of Microscopic
Images on Graphics Processors*, DOI 10.1007/s11265-008-0208-4](https://doi.org/10.1007/s11265-008-0208-4)
and [paper PDF](https://www.nvidia.com/docs/IO/47905/JSPS-paper.pdf).

Kaso's FFT NCC treatment is another primary source for computing normalized cross-correlation with
FFT and comparing direct and FFT numerator strategies. It supports measuring a size-dependent
crossover, not assuming FFT is faster at this problem size. [Kaso, *Computation of the normalized
cross-correlation by fast Fourier transform*, PLOS ONE 13(9), 2018, DOI
10.1371/journal.pone.0203434](https://doi.org/10.1371/journal.pone.0203434).

Phase correlation remains unsuitable as a drop-in matcher here: the existing experiment already
shows materially different matches on the actual fixture, and its circular/periodic response can
alter ambiguity and overlap status. A proposal-plus-check scheme would need a conservative
completeness guarantee; merely validating the winning phase peak with the existing NCC validator
does not prove that the true NCC winner was proposed. Fourier-Mellin registration is relevant to
rotation/scale-invariant registration but is not an equivalent contract for this translation-only
edge scorer. [Reddy and Chatterji, *An FFT-Based Technique for Translation, Rotation, and Scale-
Invariant Image Registration*, IEEE TIP 5(8), 1996, DOI 10.1109/83.506761](https://doi.org/10.1109/83.506761).

## Recommended next candidate: batch the exact NCC pair work

**Severity / priority: P1, measurable architecture-level optimization hypothesis.** Keep the exact
candidate coordinates, all 256 samples, serial accumulation order, score comparisons, tie rules,
overlap threshold, full-resolution validator, and pose solver. Change only how the same work is
packed and dispatched: store compact thumbnails and pair descriptors in packed GPU buffers, and
evaluate pair index as a dispatch dimension (or in bounded batches). Then reduce each pair's score
surface deterministically and write its control/record into packed output storage. The validator
can also be batched if source feature buffers can be addressed without changing the score math.

The current per-edge route creates a score texture, launches one score dispatch, creates a 1x1
control texture, launches a serial two-scan reduction, packs the control, launches a mixed
validation pass, and creates a pair record. At nine sources that repeats for 36 edges. A packed
route may amortize per-pass/encoder/resource setup and reduce intermediate texture creation while
keeping each candidate's f32 arithmetic independent. The graph still declares all work; the backend
executor still owns submission. This adds no public API and is potentially safer than switching the
matching objective.

**Key risks:** a packed implementation could change floating-point order, textureLoad precision,
coordinates, tie order, or output packing; storage-buffer traffic/coalescing may cost more than the
saved dispatches; a single packed allocation can exceed device binding limits at large source counts
or dimensions. Do not silently clamp source count or switch matching behavior. Use explicit batching
at a device-limit boundary, or retain the current exact path for sizes where packed buffers do not
fit. Since graph build/lower was only ~0.4-2.1 ms at 512, most of the ~826 ms is not host graph
construction; a large speedup is not presumed.

### Falsifying contract tests

Before production implementation, add a focused test that fails if any pair's `dx`, `dy`, score
bits, runner-up bits, or typed outcome differs between baseline and candidate. First compare all 36
edges on the checked-in shuffled nine-frame fixture. Add deterministic fixtures for:

1. periodic/repeated patterns that must remain `AmbiguousRegistration`;
2. blank/near-constant imagery and insufficient-content rejection;
3. overlap immediately below, exactly at, and immediately above the 30% boundary;
4. positive and negative large translations and ties at the displacement wrap boundary;
5. asymmetric/non-square images and extents not divisible by 8;
6. disconnected pair graph, inconsistent loop closure, and shuffled caller order;
7. device buffer binding limits and a source count that forces multiple batches.

The candidate must preserve final pose coordinates and status, not merely return a visually plausible
panorama. On required Metal runs, compare the exact current pair-control/pose contract and run
`MOTIONFORGE_REQUIRE_GPU=1`. Add a portable shader/graph metadata assertion for resource layouts,
dispatch dimensions, and packed pair indexing. Keep a CPU reference for small exact candidate score
surfaces, including tie and ambiguity cases.

### Full-path performance plan

Use `benchmarks/src/bin/panorama_scaling.rs` and benchmark the same checked-in sources, source order,
build profile, adapter, and warmed state for baseline and candidate. Capture at least 3 warmups and
11 measured samples, sorted raw values, median/p95, pass count, graph build/lower time, registration
time if instrumentable without synchronization, source upload bytes, packed temporary bytes, and
final output dimensions. Cover N=2/3/4/6/9 at 512x512, N=9 at 1024x1024, and one non-divisible
rectangular case. Measure the complete node call through readback of both layout and final panorama
pixels so output/materialization costs are included; report registration-only diagnostics
separately. Require stable placement checksum and pixel/seam oracle. A candidate is accepted only if
it has zero contract mismatches and a repeatable end-to-end median win that exceeds run noise at the
large N=9 case without material regression in smaller supported cases. Record adapter and device
limits; do not generalize a Metal result to wgpu/Vulkan/DX12.

## Lower-priority research candidates

- **FFT NCC crossover experiment (P2):** implement only in an isolated harness first. Compare exact
  full overlap NCC against the current sparse 16x16 score to establish semantic differences and
  crossover sizes. Do not replace the production score until every pair outcome and pose contract
  is either preserved or the behavior change is deliberately specified and audited. The literature
  suggests FFT may win for large windows; it does not justify a 64x64 thumbnail replacement.
- **GPU profiling before algorithm changes (P1 diagnostic):** collect per-pass GPU timestamps or a
  capture-based profile to distinguish score sampling, serial reductions, repeated validation,
  graph/backend overhead, and final blending. Current benchmark wall time cannot identify the
  dominant kernel, and the 238-pass count alone is not evidence that dispatch overhead dominates.
- **Candidate pruning / branch-and-bound (P3):** only pursue with a mathematically safe upper bound
  on every unvisited NCC candidate, including the runner-up/ambiguity region. Approximate coarse
  pruning is not acceptable because an omitted candidate can change the selected pose or safety
  classification.

## Recommendation

Do not revive phase correlation, reduce sample count, or change workgroup geometry on current
evidence. First profile the complete path. If dispatch/resource overhead is a meaningful share,
prototype packed exact all-pair scoring and preserve per-candidate serial arithmetic bit-for-bit. If
NCC candidate work dominates, build a size-specific exact NCC crossover harness grounded in FFT
NCC literature, but keep the current score as oracle and reject any candidate that changes pair
ambiguity or pose results. No candidate is proven faster yet.
