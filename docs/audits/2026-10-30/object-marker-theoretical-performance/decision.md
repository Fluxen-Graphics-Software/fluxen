# Object Marker theoretical performance and configurability decision

## Goal and classification

Class: GPU algorithm/performance and public capability audit. Evaluate Object Marker against exact
GPU algorithm bounds and a workload/configuration matrix, then identify the highest-value safe
optimization without weakening output/status contracts.

The request for “no limits” is interpreted as removing arbitrary software caps where a portable,
exact design exists. It cannot remove finite device texture dimensions, storage bindings, address
space, memory, or data-dependent runtime. Those boundaries must remain checked and observable.

## Evidence and decision

Keep the current finite-budget component and synchronous watershed contracts. Their iteration count
is observable: component labels and watershed labels/status at a finite budget are tested against
their recurrences. Static `RenderPlan` schedules every pass before execution and cannot stop later
passes when a convergence flag becomes true. A replacement equivalence solver or runtime loop is a
separate architecture slice; silently substituting one would alter finite-budget results.

The exact separable Felzenszwalb–Huttenlocher distance transform is already O(P) work, which is
asymptotically optimal for reading and writing a P-pixel mask. Its graph lowering chunks scratch
below the portable 128 MiB binding limit. There is no asymptotic improvement to claim for this
stage; subsequent gains must reduce memory traffic, dispatch overhead, or constants and be measured
on each target backend.

Current warmed release baseline on the available Metal adapter, 3 warmups / 11 samples:

| Mask | Extent | Labels only median / p95 | Contours median / p95 |
|---|---:|---:|---:|
| Sparse | 640x360 | 50.019 / 52.484 ms | 58.612 / 61.173 ms |
| Grid | 640x360 | 51.996 / 53.498 ms | 59.095 / 62.605 ms |
| Sparse | 1920x1080 | 223.401 / 226.140 ms | 291.235 / 296.485 ms |
| Grid | 1920x1080 | 232.969 / 235.445 ms | 301.692 / 305.784 ms |

At the default 256 budget, the graph has 793 passes without contours and 840–846 with contours;
768 are iterative CCL/watershed propagation passes. Labels-only and contour labels are bitwise
identical in these fixtures. A previously tested exact Q=2 watershed tile experiment reduced pass
count but regressed full-pipeline median latency by 11.7–26.7%, so it was rejected. This is direct
evidence that fewer dispatches are not, by themselves, an optimization.

The synchronous finite-budget algorithm remains the default and is not changed. A distinct opt-in
pointer-jump CCL solver is now implemented with explicit exhaustion status and canonical
row-major labels on convergence. Its local Metal measurements look promising, but it has no
logarithmic worst-case round guarantee; it must not be described as universally convergent within a
small budget. Exact output and measured results are documented in
`pointer-jump-design.md` and `verification.md`. A block-local equivalence solver remains a separate
candidate if pointer-jump performance or adversarial round counts prove inadequate. Watershed
still needs an independent algorithm study because published path-reduction/partition methods do
not automatically preserve the current synchronous recurrence.

## Current configuration and limits

The facade exposes threshold, mask source, cleanup shape/radius, peak radius, independent component
and watershed iteration budgets, and contour toggle. It accepts RGBA8 2D input; threshold source
defaults to encoded luminance and can select red, cleanup defaults to an ellipse and can select a
rectangle. Components remain 8-connected; hole fill and watershed remain 4-connected. Distance
smoothing remains fixed at sigma 1. Configured cleanup and peak radii are limited to 1..=250;
iteration budgets are 1..=4096.
Contour intermediate storage is limited to 2,796,202 pixels for the portable binding budget. GPU
texture/dispatch/allocation and output readback limits are device/runtime-specific. These are
constraints, not evidence of universal format or topology support.

The matrix to verify includes 1x1, 1xN/Nx1, odd/non-square and partial workgroups; empty/full,
singleton, borders, holes, diagonal contacts, checkerboards, thin corridors and serpentine masks;
red threshold below/equal/above with unrelated green/blue/alpha; contour on/off; budgets 1/default/
maximum; radii 1/250; and checked dimension/capacity rejection. GPU execution is only claimed for
the installed Metal adapter. Unsupported input format/dimension and capacity failures remain typed.

## Risks and falsification

- A new CCL solver is unacceptable if it changes legacy finite-budget labels/status or fails to
  canonicalize component labels.
- A convergence mode is unacceptable if maximum work depends on an undocumented guess or if
  exhaustion can be reported as success.
- Configurable connectivity is unacceptable unless CCL, hole-fill, watershed, labels and contour
  topology contracts are independently specified and tested.
- Claims of universality are falsified by any unreported format, radius, extent, adapter, or readback
  boundary. Physical device maxima remain expected and must be reported, not disguised as support.
- A performance claim requires interleaved/matched complete-pipeline samples, identical output
  validation, and no material p95 regression.

## Literature boundary

- The exact separable EDT follows the Felzenszwalb–Huttenlocher linear-time distance-transform
  family. PBA's band/merge approach also targets exact GPU EDT and high parallelism, but its CUDA
  performance is not a WGSL/Metal result: [NUS Parallel Banding Algorithm](https://www.comp.nus.edu.sg/~tants/pba.html).
- GPU connected-components reviews find block-oriented families competitive on their evaluated
  CUDA devices and recommend varied topology benchmarks; this motivates a candidate, not a winner:
  [Bolelli et al., TPDS 2024](https://doi.org/10.1109/TPDS.2024.3434357), [Asad et al., TIP 2018](https://doi.org/10.1109/TIP.2018.2851445).
- Published watershed path-reduction and block-asynchronous methods have distinct update and
  boundary semantics. They are not drop-in proofs of bitwise equivalence to this synchronous
  recurrence: [Quesada-Barriuso et al.](https://doi.org/10.1016/j.compeleceng.2013.04.020).

## Bounded implementation slice

Split the facade node's shared iteration setting into independent component and watershed budgets.
This is a public pre-1.0 config change, not a change to either algorithm. Both defaults remain 256;
component budget applies to both component passes. The existing fixed recurrence, finite-budget
status, pass ordering, and output format remain unchanged. Each budget is validated before graph
mutation against the existing `1..=4096` algorithm bound. A facade plan test must prove that values
3 and 7 declare six component propagation passes and seven watershed propagation passes and that
invalid values leave the graph attachable. The migration is documented in `migration.md`.

The benchmark accepts separate environment variables so users can measure the stages independently;
the former single variable remains a compatibility fallback. No default latency gain is claimed;
the change makes stage-specific latency/convergence tuning explicit and measurable.

## Files and ownership

Algorithm implementation remains in `crates/algorithms/object_marker.rs` and its WGSL; public
config and validation belong in `crates/motionforge/algorithm_nodes.rs`; all consumer-facing paths
remain under `motionforge`. This slice changes only the public config routing and benchmark
controls; any solver replacement still requires a separate semantic contract and failing test.
