# Object Marker runtime watershed convergence design

## Goal

Keep the application-facing `ObjectMarkerNode`, `ObjectMarkerConfig`, and `GraphSession` call
shapes while allowing the high-level node to continue watershed propagation beyond its initial
chunk, up to the proven extent-derived bound. Keep the low-level
`add_object_watershed_to_graph(..., iterations)` API bounded with unchanged finite-budget output.

## Contract test

The strict Metal regression in `crates/motionforge/tests/object_marker_node.rs` runs the existing
320x320 disk through `ObjectMarkerNode` with `watershed_iteration_budget: 1`. The high-level result
must converge (status 0), expose nonzero foreground basin labels, and decode contours. Before
implementation it failed with status 1, proving the old high-level path stopped after the configured
finite budget. A second strict test uses a 4097-pixel corridor and checks every output word against
the independent CPU recurrence, proving continuation beyond 4096 rounds.

## Selected design

Represent one safe-to-repeat watershed chunk as runtime metadata on the immutable graph plan. The
normal plan runs its existing setup and first chunk once. A chunk is even in propagation rounds, so
the ping-pong buffers have the same orientation at every repeat boundary. It includes the final
check/reduction and exposes the status buffer/offset as its continuation condition. `GraphSession`
keeps the high-level submission API and advances further chunks only after a completed GPU status
readback says status 1. Status 0, 2, 3, and 4 terminate. The maximum repeat count comes from the
checked image extent (`width * height`) plus one chunk of bounded overshoot. Up to four repeat
chunks are encoded into one submission before reading the status. Once a chunk starts with status
1, only status 0 or 3 can become terminal: missing markers or upstream failures would have taken
status precedence before continuation. Status 3 follows an unchanged recurrence and further chunks
are idempotent. This amortizes GPU/CPU synchronization without changing labels.

The low-level graph helper remains finite-budget and does not register a runtime loop. The public
Object Marker node registers the chunk metadata internally. `watershed_iteration_budget` controls
the initial propagation work; repeat chunks use an even quantum clamped to 64 through 256 rounds,
with at most four chunks per status readback.
Its field and validation remain source-compatible, but its high-level meaning changes from a total
work cap to an initial chunk setting. This semantic change is stated in `docs/public-api.md`.

The runtime loop must retain the original WGPU frame's logical buffers between submissions. A
retained-frame lease prevents the backend from recycling those buffers between chunks. Each
continuation submission reads only the four-byte status word; the final submission reads the
caller's requested outputs. `poll_outputs_completed` advances at most one submission per call and
returns `None` after scheduling a repeat group or the final suffix. It never waits synchronously
for convergence. The ordinary converged case still uses one graph submission and one output
readback.

## Rejected approaches

- Raising the fixed graph's iteration cap to `width * height` creates one pass per pixel and a
  potentially enormous immutable plan.
- A CPU loop around `GraphSession::submit_buffer` would make the documented asynchronous submit
  call block and could mix in-flight frame resources.
- Encoding a local asynchronous/block-asynchronous watershed in WGSL changes the current
  synchronous collision semantics without a proof of equivalence.
- Detecting shader IDs in `motionforge-wgpu` to infer Object Marker behavior leaks algorithm
  semantics into a concrete backend. The continuation region is explicit neutral plan metadata.

## Verification

- Add plan metadata tests for region bounds, pass identities, repeat body, even ping-pong parity,
  condition buffer and offset, and pruning preservation.
- Run the strict 320x320 high-level test above and the >4096-pixel runtime corridor test, comparing
  all labels/status with the independent CPU recurrence.
- Add two concurrent GraphSession frames to prove the retained frame slot is not reused by another
  in-flight frame.
- Run the strict Metal Object Marker suite, workspace `make ci`, examples-quality gate, and inspect
  the object-marker example output.
- The ordinary-converged and >4096-round paths are functionally verified. A matched timing study
  remains open; no speedup is claimed. Continuations add one four-byte status readback per chunk
  and can block the polling call for difficult masks.

## Verification results

- Focused 320x320 strict Metal high-level convergence test: passed; status is terminal and basin
  labels and contours are non-empty.
- Strict Metal 4097-pixel corridor test: passed; complete output exactly matches the CPU recurrence,
  two in-flight frames retain submission order, and each uses at most six GPU submissions rather
  than the previous 18.
- `MOTIONFORGE_REQUIRE_GPU=1 WGPU_BACKEND=metal make ci`: passed, including the strict workspace
  tests, `make examples-quality`, and external consumer check. Example quality verified all
  registered examples, including the Object Marker autosplit semantic checks.
- Visual oracle inspected `examples/object_marker/input/autosplit-001.png` and
  `examples/object_marker/output/autosplit-001.png` plus `autosplit-contours-001.png`. The input is
  two touching white disks on black; the output keeps the background black, separates the disks
  into red and blue basins, and traces both outer contours in green without visible spill into the
  background or a gap through the touching region. The showcase mask also preserves the expected
  five-object silhouette arrangement. No visual regression was observed.
- The first implementation test failed because optimized-plan liveness removed the initial status
  passes, so the runtime saw the zero-initialized status and returned all-zero labels. The optimizer
  now retains those passes and their transitive inputs.
- A test-first continuation-submission assertion then failed with `Available(18)` submissions for
  the 4097-pixel corridor. Grouping up to four repeat chunks per submission reduced that to at most
  six while preserving exact CPU output for both in-flight frames.
- The 4097-pixel corridor also checks that completed work is polled across at least as many calls
  as reported submissions. Strict Metal execution passed with exact CPU-reference labels for both
  in-flight frames. Runtime continuation and suffix submission are asynchronous, and each poll
  schedules no more than one submission.

## Performance sample

The release `object_marker_pipeline` benchmark ran on Apple Metal with three warmups and three
samples per case. This exploratory run is deliberately small and non-interleaved; it is not a
speedup claim. Polling sleeps 500 microseconds between attempts to avoid benchmark busy-spinning.
With `watershed_iteration_budget=1`, all four 640x360 and 1920x1080 sparse/grid fixtures returned
status 0 and bitwise-identical labels between contour and labels-only modes. They used three
submissions per output batch (initial graph, one grouped continuation, final contour or label
readback). At 1920x1080, sparse/grid labels-only medians were 240.5/471.9 ms; contour medians were
404.9/639.6 ms. Poll-call medians ranged from 343 to 954, with 9.0–20.3 ms of CPU time inside the
poll calls. The 256-round default used one submission in the prior matched-size run, with
labels-only medians of 242.9/470.6 ms and contour medians of 323.2/562.4 ms. These small,
non-interleaved runs show continuation is roughly latency-neutral for labels-only and slower for
contours on these fixtures; retain the established default and treat budget 1 as an adversarial
scheduling case. The benchmark now reports polling cadence and overhead alongside submission and
GPU-copy counts to support a longer matched study.

## Remaining limits

- Runtime continuation is currently supported for one registered repeat region per `GraphSession`;
  a plan with multiple regions returns a typed unsupported-capability error.
- The initial graph still reads requested outputs before the status is known. If continuation is
  needed, those initial output copies are discarded and the final suffix reads them again. Avoiding
  this duplicate work requires either a split initial submission or a more complex delayed-readback
  schedule. A matched full-pipeline timing study is still required before claiming a speedup.
- The extent-derived `width * height` bound is correct for this synchronous binary recurrence. It is
  not a general watershed guarantee and does not imply real-time completion.
