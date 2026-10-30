# Object Marker follow-up candidates after Q=2 rejection

## Evidence so far

The exact Q=2 watershed halo prototype matched the independent CPU labels/status oracle, but its
full graph plus readback regressed every measured workload despite reducing propagation graph
passes. Baseline → candidate medians from the matched 3-warmup/11-sample Metal run were:

| Fixture | Contours | Labels-only |
| --- | ---: | ---: |
| Sparse 640x360 | 58.789 → 73.099 ms (+24.3%) | 48.644 → 60.200 ms (+23.7%) |
| Grid 640x360 | 86.736 → 109.895 ms (+26.7%) | 75.066 → 83.823 ms (+11.7%) |
| Sparse 1920x1080 | 307.568 → 367.375 ms (+19.4%) | 215.089 → 267.213 ms (+24.2%) |
| Grid 1920x1080 | 506.975 → 569.056 ms (+12.2%) | 390.795 → 455.416 ms (+16.5%) |

The candidate reduced contour passes from 840/846 to 713/719 and labels-only passes from 793 to
666. The slower full path demonstrates that launch count alone did not predict runtime. The
production Q=2 path was reverted; the independent exact watershed CPU oracle remains.

## Rejected experiment: 8-connected local iteration cap

The proposed 30→15 cap was based on the full 16x16 tile's Chebyshev diameter, but the foreground
mask induces a graph with obstacles and narrow paths. A single-tile one-pixel serpentine can have a
path around 120 steps long. The 15-round cap could change intermediate labels and convergence
status for finite budgets, and dense tiles may already use the `changed` early exit. Do not
implement this cap without a bound that accounts for arbitrary foreground topology and exact
finite-budget semantics.

Add the one-tile serpentine as a falsifying fixture to the independent component GPU oracle. The
test should compare all labels/status against an independently implemented recurrence at low
budgets and after convergence; retain four-connected hole-fill coverage unchanged.

## Larger candidate: block-level component equivalence

The global graph still declares 256 full-resolution propagation passes per component operation.
Each pass reruns per-tile local relaxation over every workgroup, even though only tile-boundary
equivalences need to cross workgroups. A higher-risk architectural candidate is to label local tile
components, emit inter-tile equivalence edges, resolve roots, and expand canonical first-row-major
labels. Primary GPU CCL literature motivates this family, but independent challenge found it cannot
drop into the current contract unchanged: the public `iterations` parameter exposes exact finite-
budget recurrence labels and last-round convergence status. A union solver returns different
intermediate states. Replaying the old recurrence to recover these semantics likely erases the
speed benefit. Do not implement a new solver until the contract is preserved or an explicit
pre-1.0 semantic migration is deliberately designed and audited. The current goal keeps the
existing finite-budget API semantics.

The graph is static: the current final convergence check reports status after the unrolled passes
and cannot stop earlier dispatches. Do not add CPU polling/readback between propagation steps. A
runtime-conditional graph executor or a persistent globally synchronized shader is not present in
the current API and would be an architecture change.

## Primary literature boundary

Kalentev et al. compare Row-Col Unify and label-equivalence GPU CCL algorithms; their local/shared
memory reduction and label-equivalence schemes are relevant alternatives, but their CUDA/Tesla
measurements do not predict Metal performance here. Bolelli et al.'s 2024 state-of-the-art CCL
review reports block-based strategies as strong across their tested 2D/3D CUDA environments and
recommends pattern-diverse benchmarks; it does not establish a MotionForge-specific optimum.

- Kalentev et al., *Connected component labeling on a 2D grid using CUDA*,
  https://doi.org/10.1016/j.jpdc.2010.10.012
- Bolelli et al., *A State-of-the-Art Review With Code about Connected Components Labeling on GPUs*,
  https://doi.org/10.1109/TPDS.2024.3434357
- Asad et al., *On GPU Connected Components and Properties: A Systematic Evaluation...*,
  https://doi.org/10.1109/TIP.2018.2851445

Source context and prior Q=2 reports are in `object-marker-pipeline-analysis.md` and
`watershed-qstep-decision.md`.
