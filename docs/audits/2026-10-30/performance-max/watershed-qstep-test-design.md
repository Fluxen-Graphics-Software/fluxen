# Exact Q-step watershed test design

## Existing test boundary

The public GPU boundary already exists and needs no API extension:

- `motionforge::algorithms::add_object_watershed_to_graph` declares the complete watershed
  iteration graph.
- `crates/motionforge/tests/object_marker_node.rs::execute_gpu_watershed_case` uploads a binary
  foreground texture plus marker/component buffers and reads back the label/status buffer through
  `GraphSession`.
- The helper currently hardcodes a 5x1 image. Its callers cover status precedence (budget
  exhausted, disconnected foreground, missing markers), but do not compare every label with an
  independent CPU reference.
- The default-node GPU test checks convergence, nonempty labels, a center pixel, and contour
  decoding. The benchmark checks nonempty output, zero status, and equality between labels-only and
  contour modes. Neither is a full watershed oracle.

The focused contract belongs in `crates/motionforge/tests/object_marker_node.rs`, importing all
MotionForge functionality from the facade. Generalize the existing helper to accept width and
height, keep `MOTIONFORGE_REQUIRE_GPU=1` as a mandatory GPU gate, and add a CPU reference that
returns the entire output label vector and status. No implementation-specific public seam is
needed: a changed `add_object_watershed_to_graph` lowering remains observable through its output.

## CPU oracle contract

The reference takes `(width, height, foreground, marker_labels, component_labels, budget)` and
constructs the initialization state from the API inputs: background is `1`, a foreground marker
gets `marker + 1`, and other foreground pixels start at `0`. It applies the four-neighbor
recurrence synchronously for the requested number of rounds using separate old/new vectors:

- Any old nonzero value, including `u32::MAX`, is absorbing.
- A zero pixel considers only in-bounds cardinal neighbors with labels greater than `1` other than
  `u32::MAX`.
- One unique owner propagates; two distinct owners produce the conflict sentinel `u32::MAX`; no
  owner leaves the pixel at zero.
- The final boundary pass marks a valid basin label as `u32::MAX` if an in-bounds cardinal neighbor
  has a smaller valid basin label.
- Status calculation compares the last and preceding iteration states and retains the existing
  precedence for budget exhaustion, unreached foreground, upstream component failure, and missing
  marker status.

The reference must be implemented as a simple host recurrence in test code, not by reading or
calling shader source. Compare **every** returned label and the appended status word, with the
fixture name, coordinates, expected value, and actual value in assertion diagnostics.

## Deterministic fixtures

Use small inputs so the oracle is cheap, but cross the production 16x16 workgroup boundaries and
exercise incomplete tiles:

| Case | Extent / layout | Required property |
| --- | --- | --- |
| Single marker, edge-reaching corridor | 19x17, foreground path crosses x/y=16 | Partial workgroups, image-edge halo, long propagation |
| Narrow horizontal and vertical channels | 35x3 and 3x35 | Thin domains, out-of-range halo reads, non-square tiles |
| Two equidistant fronts | 33x17 | Conflict ridge exactly on both sides of a workgroup boundary |
| Three fronts with unequal distances | 29x23 | Multi-front collision and stable boundary labels |
| Holes and disconnected component | 21x19 | Background remains `1`; unreached foreground/status behavior |
| Empty/all-background and full foreground | 17x17 | No marker and degenerate transition/status behavior |
| Deterministic irregular mask | 31x27 | Mixed seams, borders, and repeated conflict patterns |

For each relevant fixture, include propagation budgets `1`, `2`, `3`, `5`, and a sufficiently large
converged value such as `64`. These cover Q=2 groups, a non-multiple remainder, final one/two-step
tail handling, and exhaustion. Keep upstream marker/component status cases separate so their
status precedence remains easy to diagnose. Verify status `1` when the last transition is still
changing, status `3` for unreached foreground after convergence, status `4` for missing markers,
and status `2` for nonzero upstream status, using explicit fixtures where those states are
reachable.

## Baseline and candidate evidence

Before production changes, run the new contract against the existing one-dispatch-per-step graph on
strict Metal. It should establish exact current labels/status against the independent CPU oracle.
Then run the same contract after Q-step lowering. Because the output contract must remain identical,
the correctness test is expected to pass both versions; the performance falsifier is the matched
benchmark, not an arbitrary timing assertion in CI.

If possible, preserve a test-only legacy graph builder or baseline result generator during the
implementation experiment and compare candidate output to both the legacy GPU path and CPU oracle.
Do not add a public selector for Q or an alternate application API to make this comparison. If
retaining the old path would duplicate too much implementation, the independent CPU oracle plus
pre-change captured exact fixtures is sufficient for the acceptance test.

Required commands:

```sh
MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge --no-default-features \
  --features wgpu --test object_marker_node gpu_object_watershed
MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge --no-default-features \
  --features wgpu --test object_marker_node gpu_object_marker
```

The test harness must report GPU discovery/adapter errors as failures when
`MOTIONFORGE_REQUIRE_GPU=1`; normal developer runs may report environmental skips distinctly.

## Added baseline contract

Added `gpu_object_watershed_matches_synchronous_cpu_reference_across_tiles_and_budgets` to
`crates/motionforge/tests/object_marker_node.rs`. It compares every output label plus status against
a simple independent CPU recurrence across nine deterministic fixtures and budgets 1, 2, 3, 5,
and 64. The fixtures include a corridor crossing x/y=16, 35x3 and 3x35 channels, two-front and
three-front collisions, disconnected foreground, all-background/full-foreground input, and a
deterministic irregular mask. This passed against the legacy GPU implementation before any Q-step
production change:

```sh
MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge --no-default-features --features wgpu \
  --test object_marker_node \
  gpu_object_watershed_matches_synchronous_cpu_reference_across_tiles_and_budgets -- --nocapture
```

Result: 1 passed on the required Metal adapter, 5.22 seconds. `cargo fmt --all -- --check` passed.
The first oracle run found a test-only eager-subtraction underflow at an image edge; it was
corrected with wrapping index arithmetic and the strict GPU test passed on rerun. This contract is
independent of production shader code and is ready to guard a Q=2 lowering.

## Performance acceptance

Measure the old and candidate implementations with identical release build, GPU adapter, inputs,
output mode, and warm/cold policy. Include at least 3 warmups and 11 samples on 640x360 and
1920x1080 sparse-object and grid-island masks, both labels-only and contour output. Record graph
pass counts/lowering, execution median and p95, readback/decode, full-node end-to-end time, and
exact-label/status equality. A dispatch-count reduction alone is not a speedup. Reject the
candidate if full-pipeline median does not improve reproducibly, p95 materially regresses, or any
label/status differs.

For a Q=2 implementation, retain ordinary propagation for the final two rounds so the existing
`current` versus `previous` convergence check observes the same states. Budgets below or equal to
two must stay on the ordinary path. Test Q=2 first; only expand to larger Q after exactness and
full-pipeline timing pass. The 768-pass observation concerns the two component-label stages plus
watershed; Q-step watershed batching can reduce only one of those three loops.

## Risks that the contract must expose

- A workgroup barrier cannot be bypassed by out-of-range lanes. Tail lanes must participate in
  every barrier while guarding memory accesses.
- Each internal round must use one state snapshot (ping-pong workgroup arrays); in-place updates
  would become an asynchronous algorithm and can change front collisions.
- The halo radius must be at least the number of local rounds. Only the central tile is valid to
  write after the final local round.
- Frame boundaries act as absent neighbors, not background label `1`.
- `u32::MAX` is absorbing for existing conflict pixels and is ignored as a propagation owner.
- The output check needs the final two global states to preserve exhaustion status exactly; a
  grouped final tail must not erase that distinction.
- Shader validation is not GPU execution proof. Require the strict Metal test and full object
  pipeline benchmark.

## Literature boundary

The block-asynchronous GPU watershed papers motivate reducing global synchronization, but their
asynchronous/block-boundary behavior is not the MotionForge recurrence. The tested candidate must
retain synchronous local rounds and validate exact tile seams. See the primary references and
applicability discussion in
`docs/audits/2026-10-30/performance-max/object-marker-pipeline-analysis.md`:

- Quesada-Barriuso et al., https://doi.org/10.1016/j.compeleceng.2013.04.020
- Quesada-Barriuso et al., https://doi.org/10.1109/ISPA.2012.19
