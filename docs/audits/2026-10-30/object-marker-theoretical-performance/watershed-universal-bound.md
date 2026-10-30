# Object Marker watershed convergence bound

## Contract under study

This analysis concerns `add_object_watershed_to_graph` and its synchronous four-neighbor,
first-arrival recurrence. It does not claim parity with grayscale/hierarchical watershed algorithms.
The state is initialized once from the foreground and marker buffers. A zero foreground pixel can
become one basin label or the absorbing `u32::MAX` conflict boundary; every nonzero state is
absorbing. Background stays label 1. The check reports convergence only after one complete round
with no state changes.

## Universal bound

Let `F` be the number of foreground pixels. For each propagation round, a foreground pixel either
keeps its state or changes from zero to a nonzero label. No pixel changes back, and no nonzero
label changes afterward. Therefore there can be at most `F - M` changing rounds, where `M` is the
number of initially seeded foreground pixels. One additional round is sufficient to observe the
fixed point. Since `M >= 1` for a seeded run, `F` rounds suffice. With no marker, there are no
changes and the ordinary one-round status check reports the existing missing-marker state. Existing
upstream-error precedence is also unchanged.

The extent-only bound `W * H` is safe without knowing the mask. The tighter `F` bound requires a
foreground count, which this graph node does not currently receive on the host. The bound is sharp
up to the marker's initial state: a one-pixel-wide path with one marker at an endpoint has graph
diameter `F - 1`, assigns its far endpoint on round `F - 1`, and needs round `F` to observe stability.
No bound based only on `W + H`, a constant, or `log(W * H)` is valid for arbitrary masks because a
serpentine path can contain a linear fraction of the frame's pixels.

This is a round-count bound for the current recurrence, not an efficient execution strategy. A
fixed `RenderPlan` eagerly contains all requested passes and cannot stop after a GPU convergence
flag becomes zero. The low-level bounded graph helper still caps the fixed budget at 4096. The
high-level `ObjectMarkerNode` now uses runtime repeat metadata and `GraphSession` to repeat bounded
GPU chunks until status is terminal, without expanding the plan to `W * H` passes. See
`runtime-convergence-design.md` for implementation and verification evidence.

## Executable evidence

`gpu_object_watershed_foreground_pixel_count_is_a_sufficient_and_tight_round_bound` builds a
deterministic 17x17 serpentine with 161 foreground pixels and one marker at the first endpoint. The
independent CPU recurrence reports exhaustion at 160 rounds and convergence at 161. The required
Metal execution matches every CPU output word at both budgets. The fixture crosses partial and
complete 16x16 workgroups and falsifies a row/column-diameter bound.

Command:

```sh
nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test -p motionforge \
  --no-default-features --features wgpu --test object_marker_node \
  gpu_object_watershed_foreground_pixel_count_is_a_sufficient_and_tight_round_bound -- --nocapture
```

Result: passed on the required Metal adapter; exact labels and status matched the independent CPU
reference. Formatting passed after applying `cargo fmt --all`.

## Architecture decision

Keep the finite-budget API and its explicit exhaustion status. Do not silently replace the current
recurrence with an asynchronous or path-compressing watershed: those methods define different state
updates and require an independent semantic-equivalence proof. A later universal-convergence API
needs a scheduler/runtime boundary that repeats the propagation/check pair while the GPU status says
“changed”, with a caller-visible maximum-work limit, cancellation, and an explicit exhausted result.
The loop must stay inside the executor/session boundary so it does not perform per-iteration CPU
readback or rebuild the graph. That runtime control-flow feature is larger than this algorithm
slice; current graph passes and `GraphSession` do not expose a device-side conditional loop.

The next optimization experiment should compare such an executor-owned loop with the fixed-plan
baseline and count actual GPU dispatches through convergence. A worklist/frontier BFS is another
candidate, but conflict absorption and the existing unreached-pixel/status semantics must be proven
equivalent before it can replace the recurrence.

## Research boundary

GPU path-reducing/hierarchical watershed methods exploit different assumptions and label semantics;
their iteration properties are not a proof for this binary four-neighbor recurrence. For example,
the IPOL parallel thin watershed relates simultaneous growth to hierarchical flooding, while
Merrill, Garland, and Grimshaw describe work-efficient GPU graph traversal and note the difficulty
of traversal on graphs with non-trivial diameter. These motivate candidates for future work, not a
drop-in implementation or a universal constant-round bound:

- Chabardès et al., *A Parallel, O(n) Algorithm for an Unbiased, Thin Watershed* (2022),
  https://doi.org/10.5201/ipol.2022.215
- Merrill, Garland, and Grimshaw, *Scalable GPU Graph Traversal* (PPoPP 2012),
  https://research.nvidia.com/publication/2012-02_scalable-gpu-graph-traversal
- Yeghiazaryan and Voiculescu, *Path Reducing Watershed for the GPU* (2018),
  https://ora.ox.ac.uk/objects/uuid:3814f688-871a-4825-abcd-17454fcdc71f

The IPOL reference implementation is GPL-3.0-or-later; this audit uses the paper only for algorithm
comparison and does not copy its implementation.
