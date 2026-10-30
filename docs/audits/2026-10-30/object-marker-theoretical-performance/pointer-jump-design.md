# Object Marker pointer-jumping CCL experiment

## Goal and boundary

Test whether pointer-jump label propagation can replace hundreds of full-frame CCL dispatches
with a smaller configurable number while preserving exact *converged* component labels. The
existing `add_object_components_to_graph(..., iterations)` remains untouched: its finite-round
intermediate labels and status are observable and must stay exact.

This experiment is 8-connected binary CCL only. It does not change watershed, hole-fill's
4-connected CCL, contours, preprocessing, or the default Object Marker solver. It is an opt-in
candidate until strict correctness and matched complete-pipeline performance both pass.

## Candidate contract

Initialize each foreground pixel's parent label to its one-based row-major index; background is
zero. In each synchronous graph round, a foreground pixel takes the minimum of its current label,
its grandparent label, and each 8-connected foreground neighbor's label and grandparent label.
Every parent remains a foreground pixel in the same connected component, and labels decrease
monotonically. The direct-neighbor term ensures that a fixed point has equal labels across every
foreground edge; therefore a converged fixed point is the minimum row-major label of its component.

The graph statically schedules the caller's positive round budget. The appended status is zero
only when the final round made no changes, otherwise one. Exhaustion is not success and callers
must not consume partial labels as complete. Intermediate labels intentionally differ from the
legacy recurrence. The new solver is exposed through a distinct API/config selection and does not
change the existing mode's semantics.

The algorithm has a correctness argument for its fixed point, but this document does **not** claim
a logarithmic worst-case round bound. Direct neighbor propagation guarantees convergence in at
most the component graph diameter plus one rounds, which can be O(P) for a serpentine mask. The
optimization hypothesis is that grandparent pointer jumps reduce rounds on practical masks; only
measured fixtures can establish a backend-specific win. A budget below convergence returns status
1.

## Required tests and falsifiers

- GPU integration output equals an independent flood-fill oracle for empty/full masks, 1xN, Nx1,
  diagonal 8-connected components, a one-tile serpentine, multi-tile serpentine, checkerboard,
  partial workgroups, and deterministic fragmented masks.
- Low budgets return the independently calculated pointer-jump intermediate labels and status,
  rather than claiming convergence. The oracle uses the stated recurrence, not production shader
  logic.
- Graph contract asserts shader identity, input/output/status resources, workgroups, parameters,
  and configured round count.
- Existing legacy finite-budget tests continue to pass unchanged.
- Strict Metal A/B compares status, labels, full-pipeline median/p95, dispatch count, and scratch
  bytes at 640x360 and 1920x1080 for sparse and grid fixtures. Reject the candidate as a performance
  path if the complete node does not improve without a material p95 regression.

## Evidence boundary

A deterministic CPU prototype exhaustively checked every 4x4 mask for both 4- and 8-connectivity;
the maximum observed rounds were 9 and 7. A full foreground 4-connected snake at 16² through 256²
converged in 6 through 10 rounds, while a 33x33 one-pixel 8-connected cross-tile serpentine needed
37 rounds. This adversary already exceeds `2*ceil(log2(P))`; it falsifies a simple logarithmic
round claim. The opt-in mode therefore requires a caller-selected budget and reports exhaustion.
These are exploratory CPU results, not GPU performance evidence or a worst-case bound.

GPU CCL literature motivates pointer jumping and block-local/equivalence approaches but does not
predict WGSL/Metal performance:

- Burtscher et al., *A High-Performance Connected Components Implementation for GPUs*, HPDC 2018,
  https://userweb.cs.txstate.edu/~mb92/papers/hpdc18.pdf
- Bolelli et al., *A State-of-the-Art Review With Code About Connected Components Labeling on GPUs*,
  IEEE TPDS, https://doi.org/10.1109/TPDS.2024.3434357
- Asad et al., *On GPU Connected Components and Properties: A Systematic Evaluation of Connected
  Component Labeling Algorithms*, IEEE TIP, https://doi.org/10.1109/TIP.2018.2851445
