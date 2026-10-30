# Object Marker Pipeline Performance Analysis

## Scope and conclusion

This is a read-only analysis of performance beyond the already optimized exact separable
Felzenszwalb–Huttenlocher distance transform. No production files, tests, or benchmark files were
changed or run for this analysis.

The largest directly observable cost in the current graph is the fixed iteration expansion. With
the default budget of 256, `ObjectMarkerNode::attach` adds two connected-component propagation
loops and one watershed propagation loop. That declares **768 iterative passes** (256 per loop)
out of approximately 842–848 total passes in the full-resolution benchmark. The convergence
checks happen after each fixed loop and report status; they do not stop graph execution early.
Full-HD complete-pipeline measurements are approximately 199–555 ms depending on mask and output
mode. There is no stage-isolated timing in the existing benchmark, so the pass count establishes
the largest structural cost, not the exact fraction of wall time spent in each loop.

The safest high-value algorithm experiment is to batch multiple exact synchronous watershed
iterations into one GPU dispatch using a workgroup-local tile with a halo. The existing watershed
transition is a radius-one four-neighbor cellular automaton. A workgroup that loads a Q-pixel halo,
performs Q synchronous transitions in workgroup memory, and writes only its central tile can
reproduce Q global iterations exactly, while reducing global dispatch count by up to Q. This is a
candidate only: additional barriers, redundant halo computation, shared-memory footprint, and
occupancy can erase the expected gain. It must be tested against both an independent CPU oracle and
the current GPU output before adoption.

## Implementation and benchmark evidence

### Graph expansion

- `crates/motionforge/algorithm_nodes.rs:268-296` assembles the Object Marker graph. It invokes
  `add_object_components_to_graph` once for foreground components and once for marker components,
  then invokes `add_object_watershed_to_graph`.
- `crates/algorithms/object_marker.rs:431-566` creates an initialization pass, a statically
  unrolled `iterations` loop of `object_components_propagate` passes, and final convergence check
  and reduction passes for each component-labeling operation.
- `crates/algorithms/object_marker.rs:705-857` likewise creates a statically unrolled
  `iterations` loop of watershed propagation passes, followed by a check and status reduction.
- `crates/algorithms/shaders/object_components_propagate.wgsl` uses 16x16 workgroups and performs
  up to 30 label-relaxation rounds locally before importing minimum labels from adjacent tiles.
  Its global iteration is therefore a tile-boundary propagation step; it is not equivalent to
  several radius-one pixel steps and should not be grouped using the watershed halo design without
  a separate proof.
- `crates/algorithms/shaders/object_watershed_propagate.wgsl` uses 16x16 workgroups. Each
  foreground pixel with old label zero checks its four neighbors: one neighboring label propagates,
  conflicting labels produce `u32::MAX`, and nonzero labels remain unchanged. Each transition
  therefore depends only on the previous state within a one-pixel radius.
- `crates/algorithms/shaders/object_watershed_check.wgsl` compares current and previous propagation
  states, while `object_watershed_check_reduce.wgsl` combines per-group flags and writes the final
  status. The fixed propagation graph has already executed before these checks run.

The public config sets component and watershed iteration budgets to 256 by default
(`crates/motionforge/algorithm_nodes.rs`, `ObjectMarkerConfig::default`). The benchmark accepts
independent `MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS` and
`MOTIONFORGE_OBJECT_MARKER_WATERSHED_ITERATIONS` values, with the legacy
`MOTIONFORGE_OBJECT_MARKER_ITERATIONS` as a fallback for both
(`benchmarks/src/bin/object_marker_pipeline.rs`). The
current audit records 842–848 passes and full-HD full-pipeline medians from 199 ms through 555 ms,
with up to 74.6 MB readback. It also records that the exact FH distance transform improved the
previous scan implementation by 14.3–27.2% at Full HD, and that deleting an intermediate texture
did not produce a repeatable end-to-end latency win. See
`docs/audits/2026-10-30/performance-max/{brief.md,findings.md}` and
`benchmarks/src/bin/object_marker_pipeline.rs`.

The benchmark currently validates that watershed status is zero, labels are nonempty, and
contours exist when requested. It compares contour and labels-only labels for equality. That is
useful pipeline coverage but is not sufficient to validate a new iterative implementation against
all original labels or against an independent reference.

## Exact multi-step halo candidate

For a 16x16 output tile and a group size Q, load source state over a `(16 + 2Q) × (16 + 2Q)` tile.
Use two workgroup arrays for the ping-pong states and execute Q synchronous applications of the
existing four-neighbor transition, with a barrier between each transition. Write only the central
16x16 pixels. A radius-one local rule has a dependency cone of radius Q after Q rounds. Pixels
outside the loaded halo cannot affect the output core within those Q rounds, so the grouping can
preserve the same global result as Q separate whole-image dispatches, provided the halo initialization,
frame boundaries, and intermediate updates are implemented exactly.

This remains an inference from the local transition rule, not an implementation or measured win.
For any final group with a partial number of steps, pass the exact remaining round count or provide
a dedicated remainder variant. Preserve the current status contract: the final state, exhausted
budget behavior, and evidence that a transition changed the state must match the existing
`current`/`previous` check. An implementation must not silently reinterpret `iteration_budget` as
an approximate cap.

### Test-first acceptance plan

1. Before changing production WGSL, add a deterministic GPU contract for exact Q-step tiles against
   (a) an independent CPU implementation of the existing four-neighbor recurrence and (b) the
   current one-dispatch-per-step GPU path. Compare every output word, including background `1`,
   unreached `0`, marker labels, and conflict sentinel `u32::MAX`.
2. Exercise Q values 1, 2, 4, and 8; budgets below Q, divisible by Q, and with a remainder; 1x1,
   narrow and non-aligned extents; workgroup boundaries; frame edges; one-pixel corridors; holes;
   two- and multi-marker collisions; equal-distance fronts; empty marker input; and exhausted
   budgets.
3. Verify the final Object Marker status values for converged output, budget exhaustion, failed
   upstream component convergence, missing markers, and unreached foreground. Test the public
   `ObjectMarkerNode` contract through the `motionforge` facade.
4. Run strict Metal tests with `MOTIONFORGE_REQUIRE_GPU=1`; compare complete labels, status, contour
   ordering, and signed contour area with the existing output and independent references.
5. Run matched release benchmarks on identical fixtures, adapter, pipeline, and output mode. Use at
   least three warmups and eleven samples; report raw values, median, p95, per-stage timing, pass
   count, graph lowering, readback bytes, and full-node execution. Include 640x360 and 1920x1080,
   sparse and grid masks, labels-only and contour modes. Accept only a repeatable full-pipeline
   improvement with exact output equivalence and no material p95 regression.

A small 16x16-plus-halo tile is expected to need modest workgroup memory at Q=2 or Q=4, but the
actual WGSL compiler output, Metal occupancy, barriers, and tile load duplication must be measured.
Do not assume that the reduction in pass count yields a proportional reduction in latency.

## Literature and applicability

- Quesada-Barriuso, Heras, and Argüello, “Efficient 2D and 3D watershed on graphics processing
  unit: block-asynchronous approaches based on cellular automata,” *Computers & Electrical
  Engineering* 39(8), 2013. The paper studies reducing global synchronization with block-asynchronous
  cellular automata and explicitly treats block-boundary propagation artifacts, with a wavefront
  correction strategy. It supports exploring block-level execution, but does not prove that its
  asynchronous behavior is identical to MotionForge's synchronous label recurrence. The proposed
  halo approach deliberately retains synchronous transitions and needs its own exact oracle.
  [DOI: 10.1016/j.compeleceng.2013.04.020](https://doi.org/10.1016/j.compeleceng.2013.04.020)
- Quesada-Barriuso, Heras, and Argüello, “Efficient GPU Asynchronous Implementation of a Watershed
  Algorithm Based on Cellular Automata,” *10th IEEE International Symposium on Parallel and
  Distributed Processing with Applications*, 2012. This compares synchronous and asynchronous
  GPU cellular-automata watershed schemes and discusses synchronization reduction.
  [DOI: 10.1109/ISPA.2012.19](https://doi.org/10.1109/ISPA.2012.19)
- Kalentev et al., “Connected component labeling on a 2D grid using CUDA,” *Journal of Parallel and
  Distributed Computing* 71(4), 2011. It presents iterative row-column unification and label
  equivalence GPU algorithms; the row-column method uses local/shared-memory reduction. This is a
  relevant design space for a future replacement of the current tile-boundary minimum-label
  propagation, not evidence that a direct rewrite will be faster in WGSL/Metal.
  [DOI: 10.1016/j.jpdc.2010.10.012](https://doi.org/10.1016/j.jpdc.2010.10.012)
- Asad, Marroquim, and Souza, “On GPU Connected Components and Properties: A Systematic Evaluation
  of Connected Component Labeling Algorithms and Their Extension for Property Extraction,” *IEEE
  Transactions on Image Processing* 28(1), 2019. It emphasizes synthetic input-pattern benchmarks
  and data-dependent performance, supporting the use of multiple mask topologies instead of one
  sparse-object fixture.
  [DOI: 10.1109/TIP.2018.2851445](https://doi.org/10.1109/TIP.2018.2851445)
- Bolelli et al., “A State-of-the-Art Review With Code About Connected Components Labeling on GPUs,”
  *IEEE Transactions on Parallel and Distributed Systems* 37(4), 2024. The survey compares GPU CCL
  approaches and reports the importance of block-oriented methods across the evaluated platforms.
  It is a literature direction for the component stage; its CUDA results are not a Metal performance
  prediction.
  [Author publication page](https://iris.unimore.it/handle/11380/1349128)
- Felzenszwalb and Huttenlocher, “Distance Transforms of Sampled Functions,” *Theory of Computing*
  8, 2012. This is the exact linear-time lower-envelope method already used by the current distance
  transform; it is context rather than a new pipeline optimization proposal.
  [DOI: 10.4086/toc.2012.v008a019](https://doi.org/10.4086/toc.2012.v008a019)

These papers motivate experiments, but their CUDA results and distinct watershed/CCL contracts do
not establish a MotionForge win. The candidate is accepted only after exact Metal validation and a
matched full-node benchmark.
