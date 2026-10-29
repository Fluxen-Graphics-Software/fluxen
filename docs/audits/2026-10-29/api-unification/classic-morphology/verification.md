# Classic processing and morphology API verification

## Verdict

Classic image helpers are explicit synchronous CPU references, while morphology graph nodes
declare GPU work through the graph. Keep those contracts distinct. The bounded watershed surfaces
also remain intentionally different algorithms; they do not promise CPU/GPU parity.

One concrete GPU result-contract bug was fixed: the standalone wgpu report returned the extra
convergence-probe state as its labels and counted that state as the result, despite reporting only
the configured iteration budget. The probe now affects only `converged`; labels and the unlabeled
count describe the state after exactly `max_iterations` rounds.

## API and implementation evidence

- Classic helpers in `crates/algorithms/classic.rs` validate extent/byte length and return owned
  RGBA8 vectors or `Rgba8Image` for extent-changing operations. They are direct CPU operations;
  the output allocation is visible in the return type.
- Morphology uses typed binary/grayscale configs, typed radius/channel/alpha/border policies,
  direct CPU references, and `MorphologyNode`/`MorphologyConfig` graph lowering. Graph attachment
  adds passes and does not submit GPU work. Existing CPU and wgpu tests include morphology
  primitive/composite behavior and partial workgroups.
- CPU `binary_watershed` performs bounded per-marker BFS, returns `Background`, `Basin`, `Boundary`,
  and `Unreached` labels, and reports whether any foreground remains unreached. Its equal-distance
  ties produce boundaries.
- Neutral `GpuWatershedConfig::add_to_graph` appends exactly the configured number of in-place
  wavefront passes and returns labels plus budget/tie-policy metadata; it does not claim
  convergence. The standalone wgpu executor runs the budget and one extra probe to observe
  stability.
- GPU and CPU watershed semantics differ: GPU wavefront propagation uses the configured marker
  tie priority and its current shader propagates four-neighbor labels in place. CPU BFS computes
  shortest distances and marks equal-distance competition as boundaries. Neither output should
  be described as OpenCV queue-watershed parity.

## Regression and verification

- Added `watershed_report_labels_stop_at_the_configured_budget` before changing production code.
  Its strict GPU RED run failed as expected: budget 1 returned `[1, 1, 1]` instead of the budget
  state `[1, 1, u32::MAX]`, showing the convergence probe leaked into output. After the fix, the
  strict GPU test passes, with `converged == false` and one unlabeled output pixel.
- The implementation still performs the same two submissions/readbacks (budget and one probe);
  no extra dispatch or copy was introduced. Only the report's selected labels/count changed to
  use the budget result.
- `MOTIONFORGE_REQUIRE_GPU=1 nix develop --command cargo test -p motionforge-wgpu watershed_report_labels_stop_at_the_configured_budget -- --nocapture` — passed on the required adapter.

## Remaining boundaries

- `GpuWatershedReport.unlabeled` counts `u32::MAX` values in the reported label buffer. The
  current method does not separately read the foreground mask to verify that every sentinel lies
  in foreground; callers should encode background labels explicitly if they need this count to
  equal unlabeled foreground pixels.
- `GpuWatershedConfig` and `MorphologyRadius` expose public fields, so callers can construct values
  that bypass their validating constructors. Most execution paths validate descriptors/resources,
  but this invariant should be tightened in a dedicated API slice rather than silently relying on
  constructor use.
- The graph-neutral watershed output intentionally cannot report convergence because its shader
  contract has no convergence reduction stage.
