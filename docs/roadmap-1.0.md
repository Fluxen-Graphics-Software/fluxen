# Fluxen 1.0 stabilization plan

**Working plan for development after 0.1.2.**
The first stable release should let an application build a graph, process a long
sequence within declared limits, recover from failure and upgrade without
depending on implementation crates. The first release decision is which
contracts the project can maintain and verify.

**Next engine step** — unify session preparation. Compare preflight and construction
for each [session entry point](#session-lifecycle) before sharing their validation.
In parallel, continue the public signature inventory, define supported configurations
and measure the current engine.
Defer removal of compatibility paths until a downstream program
can migrate. Defer performance changes until the relevant cost is measured.

This plan covers the library and its shipped CLI. The [product roadmap](roadmap.md)
also includes longer-term capabilities. The [desktop workbench](architecture/index.md),
camera SDKs, a plugin ABI, distributed execution and new GPU backends can follow
independently. They do not determine the 1.0 date.

## What should stay stable

Keep the [existing architecture](architecture.md) and one application dependency,
[`fluxen`](../crates/fluxen/lib.rs). A review of the manifests found 15 workspace
members and 30 distinct internal production dependency edges counting optional
and platform-specific dependencies together. CLI, examples and benchmarks each
have one direct workspace dependency. Preserve that boundary.

| User journey | Contract to protect | What demonstrates it |
| --- | --- | --- |
| Build a custom effect and inspect a graph | `RenderGraph` composes operations. The executor owns submission. Low-level callers consume the graph with `finish()` to obtain a `RenderPlan`. | An external consumer implements a node, inspects borrowed steps and checks IDs, pass order, parameters and trace events without a GPU. |
| Process a video or select an output | With `wgpu`, give the unfinished graph to `GraphSession`. The session owns preparation, admission, execution and readback. | A consumer binds two inputs, animates a parameter, requests named outputs, saturates the queue, drains and restarts. Validate pixels, order and timestamps. |
| Process a large measurement dataset | Calibration, units and labels survive chunking. Paging has explicit reservations, progress and cancellation. | Compare resident and paged results, including objects across tile boundaries, interrupted writes and a rejected budget. |
| Automate rendering | Document CLI flags, exit behavior, machine-readable reports, cache versions and overwrite rules. | A clean installation loads a previous document, renders, reports progress, and preserves an existing destination on failure. |

Use the [public API guide](public-api.md) for current behavior. Every proposed
change below needs an explicit compatibility decision before it becomes a promise.

## Delivery order

Version numbers are planning checkpoints. They convey sequencing and carry no
publication dates. The engine track is sequential where ownership changes.
The API, qualification and measurement tracks start alongside it.

| Checkpoint | Deliverable and lead | Exit condition |
| --- | --- | --- |
| Already in the checkout | Queue coordination, tensor selection, tiny-sigma blur, feature fixes, retained upload accounting, conversion ordering, single-owner plan steps, private [schedule](../crates/gpu/schedule.rs) and [builder](../crates/gpu/builder.rs) | Keep regression coverage and carry the [borrowed-step migration](public-api.md#borrowed-plan-steps) into the next release notes. The checkout has moved beyond the published API. |
| 0.2 · P3 | Planning and execution now live in separate modules. Facade and release maintainers open F1 and R1. | Equivalent traces and allocation results, unchanged downstream paths, initial API and support inventories. |
| 0.3 · S1–S3 | Session and backend maintainers consolidate admission, execution state and retirement. | Each supported session mode passes its lifecycle matrix including failure and recovery. |
| 0.4 · F1–F4 | Facade maintainer completes the migration with CLI and example owners. | External callers compile and run with canonical imports and only the documented features. All removals have migration entries. |
| 0.5 through beta · H1–H5 | Subsystem owners finish changes that protect supported contracts. Profiling leads select measured improvements. | Cross-boundary assumptions have explicit tests. Each accepted optimization meets its declared target. Unnecessary structural work can wait. |
| 0.9 and RC · R1–R5 | Release maintainer and independent verifier repeat qualification on the actual candidate. | Every promised profile has current evidence. A clean consumer upgrades from 0.1.2 and the installed CLI passes its fixture. |

S1–S3 here refer to session lifecycle. The scientific imaging milestones in the
product roadmap use a separate numbering scheme.

## Graph ownership

The builder, schedule and [allocation](../crates/gpu/allocation.rs) modules share one neutral graph API.
The [optimizer](../crates/gpu/optimizer.rs) selects the dependencies of requested
outputs. [Pointwise fusion](../crates/gpu/fusion.rs) preserves intermediate RGBA8
stores. A [selected intermediate](../crates/fluxen/tests/graph_optimizer.rs)
must remain available for readback, even if its producer and consumer could
otherwise share a dispatch.
Keep [branching and sparse IDs](../crates/gpu/tests/allocation_planning.rs),
[typed facade contracts](../crates/fluxen/tests/namespaces.rs) and
[exact budget boundaries](../crates/fluxen/tests/graph_session.rs) covered.
Keep the allocation algorithm unchanged until a separate scaling experiment.
Include graph-local ID and slot limits in that experiment.

The [tile planner](../crates/gpu/tiling.rs) retains the public
[graph vocabulary](public-api.md#executable-tile-abi). Keep partial windows, pass order,
the inclusive output threshold and rejection of insufficient halos covered.
The [executor contract](../crates/fluxen/tests/executor.rs) covers borrowed backends,
encoder cleanup on failure and polling the same submission after a transient error.
The [frame executor](../crates/gpu/execution.rs) owns ordinary submissions.
[Segmented execution](../crates/gpu/segmented.rs) coordinates external barriers.
A [failed provider and retry](../crates/fluxen/tests/segmented_execution.rs)
exercise lease retirement and ordered submission of the remaining work.
When changing session preparation, compare selected outputs, conversion and
repeat order, cache identity, fusion barriers, history and readback ownership. Keep the [architecture map](architecture-map.md) and
[session workflow](../idef/processes/render/session.json) aligned. A discrepancy
stops that move and gets an isolated regression case.

## Session lifecycle

The [session implementation](../crates/fluxen/session.rs) owns a local executor
or a single worker, separate pending queues, a temporal runtime, readback selections,
page leases and specialized worker state. Several constructors initialize these
fields separately. The [single-texture budget paths](../crates/fluxen/tests/graph_session.rs)
now share preparation between preflight and construction. Both use the same
session setup after checking their respective limits. Single-buffer and named
outputs share [range validation](public-api.md#buffer-readback-admission)
before device creation. Frame, named and selectable sessions share the usage
check and fallible allocation for missing uploads. [Single-texture preflight](public-api.md#single-texture-preflight)
uses the same selected plan as ordinary construction. Out-of-core Object Marker
sessions release their pending slot on terminal delivery. Named RGBA8 inputs can
use explicit affine reformatting in [stacked Blends](../crates/fluxen/tests/blend_matte_session.rs)
and on matte branches assembled from multiple layers. A private buffer stream owner now tracks
the page lease and terminal events. [Capacity-two coverage](../crates/fluxen/tests/graph_session.rs)
checks cancellation with a held page and reuse after terminal delivery. Avoid a public constructor
for every combination of options.

| ID | Change | Acceptance |
| --- | --- | --- |
| S1 · preparation | Compare conventional, named, selectable, temporal, buffer, staged and Object Marker entry points. Extract shared validated preparation before device creation where possible. | Preflight and construction agree on duplicate or missing uploads, zero capacity, named inputs, invalid ranges, unsupported parameters and budgets. Preserve the explicit upload required by `GraphSession::new` and the automatic insertion of missing uploads by `new_with_inputs`. |
| S2 · state | Separate worker-only and executor-backed ownership privately. Keep independent options composable. Give paging, preview, history and accounting their own owners. | Invalid combinations fail before submission with typed errors. No double accounting of uploads, history or retained pools. Leased pages cannot be reused early. |
| S3 · retirement | Centralize ordered completion, cancellation, draining and reset wherever behavior is shared. Specify recovery after sink failure and partial submission. | At capacities one and two, a busy synchronous call leaves its iterator untouched. Failed binding preserves queue and selection. Check timestamp gaps, rejected frames, abandoned leases, cancellation during readback and subsequent reuse. |

Exercise dynamic switching separately with `new_with_selectable_outputs`.
Require `select_outputs` to reject a change while the queue is busy, then
switch after draining and verify graph resource identities and static uploads.

Run the [multi-input](../crates/fluxen/tests/graph_session_multi_input.rs),
[selection](../crates/fluxen/tests/graph_selectable_outputs.rs),
[session correctness](../crates/fluxen/tests/session_correctness.rs) and
[paged worker](../crates/fluxen/tests/object_marker_out_of_core_session.rs)
fixtures as appropriate. Compare real caller code before adding more constructors.
The single-input [frame path](../crates/fluxen/tests/frame_session.rs) already shares
upload preparation with named inputs. Preserve the explicit upload path for callers
that control pass placement. Custom graphs can opt into independent texture sizes
with `new_with_independent_inputs`. Keep the default alignment checks and test both
paths against the same graph when changing named input preparation.

## Public API and feature boundaries

**API simplicity is a release criterion.** Start each public change with the smallest
real caller. A first frame should take one graph, one reusable session and the actual
pixels. Keep placeholder buffers, manual backend setup and internal imports out of that
path. Test the [package example](../crates/fluxen/README.md#process-a-frame)
as an external consumer. Keep advanced controls discoverable in focused namespaces.
Require a concrete caller benefit before adding another way to perform the same task.

**F1 is in progress.** Build a machine-readable inventory for each supported
feature and target. Record canonical paths, re-exports, fields, enum variants,
trait bounds, feature conditions, error sources and all types required to
write a signature. Compare inventories in CI. A source scan cannot establish
that callers can name a return type. Compile downstream wrappers that do so.

| Current pressure point | Recommended decision before freeze | Proof |
| --- | --- | --- |
| `AllocationPlan::logical_alias_decision` | Preserve the new `graph` paths for `AllocationAliasDecision` and `AllocationAliasError`. | Name the full result type and match an overlapping lifetime failure with defaults off. |
| Neutral tensor descriptors use `ScalarType` and `TensorLayout`. A bridge also needs `HostTensorBridge` and `HostStagedExecutionWithBridge`. | Preserve the unconditional descriptor vocabulary in `graph` and bridge contracts in `advanced`. | A consumer implements a bridge without scientific or ONNX features. Check type identity again with optional features. |
| The [ONNX migration guide](public-api.md#onnx-migration-before-01) describes retirement of adapters still exported by `inference`. The [CLI](../crates/cli/onnx_cli.rs) uses a staging executor. | Prefer `OnnxModel` and named builder bindings. Classify lower-level executors and reachable descriptor, plan and decision types individually. | Compile typed wrappers, reject invalid bindings atomically, execute a staged CPU fixture and verify required-provider refusal. |
| Six facade namespaces re-export entire implementation modules. Candidate and fault-injection methods are feature-sensitive. | Replace globs with reviewed lists. Decide which public literals, exhaustive matches and implementation traits must remain extensible. Keep test hooks out of supported builds. | Check positive and negative consumer cases outside the workspace without development feature unification. |

**F2 migrates before F3 removes.** Publish an old path → replacement → feature
→ first affected version table, including changed semantics and runnable
examples. Move package and root READMEs, examples, CLI, benchmarks and facade
tests. Retain one compatibility fixture until removal. In F3 remove a flat
alias or `fluxen::gpu` only after every retained signature has a replacement.
Verify intentional compile failures for retired paths. Version technical
extension points that remain public, including those marked advanced.

The [bounded EXR reader](public-api.md#exr-edits-and-scientific-calibration)
keeps pixel, channel and optional sample limits together in `io::ExrReadLimits`.
Callers can opt in without changing existing flat reads.
[Local FFV1 decoding](public-api.md#local-ffv1-decoding) adds dimension checks
to a single-track sequential path through the existing frame stream.

**F4 decides dependency cost.** The [facade manifest](../crates/fluxen/Cargo.toml)
enables `wgpu` and `ffmpeg` by default. Both OME switches enable
[`fluxen-io`](../crates/io/Cargo.toml), which currently depends on FFmpeg and
OpenEXR unconditionally. Prefer independent TIFF and Zarr builds for scientific
users. Gate imports, dependencies, native bridges and exports together. Test
each alone in an environment without media SDKs, then both together and the
default media build. Preserve the [adapter tests](../crates/io/tests/scientific_adapter_contracts.rs)
and split the [combined facade coverage](../crates/fluxen/tests/scientific_io.rs).
If independence is too costly, document the actual prerequisites before RC.

## Subsystem ownership

Prioritize these extractions where the same rule is encoded in multiple places,
a supported combination is hard to test or a measured bottleneck crosses owners.
Separate file moves, changes to public behavior and optimization experiments.

| ID and owner | Smallest useful change | Regression boundary |
| --- | --- | --- |
| H1 · algorithms and facade | Separate FFT, correlation, flow and warps from [blur](../crates/algorithms/blur.rs). Move reusable Multifocus registration and crop preparation out of [graph adapters](../crates/fluxen/algorithm_nodes.rs). Keep graph IDs local. | Known transforms and crop, independent numerical references, unchanged imports and graph metadata. |
| H2 · graph and backend | Replace shader-name and byte-offset inference with declared workgroup and halo requirements. The [tile planner](../crates/gpu/tiling.rs) currently reads Gaussian radius from bytes 8–11. Keep native packing in the backend. Separate pool, upload and completion ownership. | Rename a shader, reject insufficient overlap, compare odd extents and clamp borders, retire delayed readbacks safely. Audit changes to public pass literals in F1 first. |
| H3 · CLI | Share names and defaults between [catalogue](../crates/cli/filter_catalogue.rs) and [parser](../crates/cli/filtergraph.rs). Separate preview lifecycle, timestamp sampling, publication and TUI workers from [main](../crates/cli/main.rs) and [TUI](../crates/cli/tui.rs). | Parse every catalogue example. Preserve stable ports, document migration, preview invalidation, headless output and cancellation. Verify a real interactive scenario for changed UI behavior. |
| H4 · IO and science | Isolate cache formats, timing, EXR and native handles from calibrated measurements. Define ownership of scratch files and publication on failure. | Read v4 and v5 caches, write v5, preserve color and alpha, VFR endpoints, flat and deep EXR, and explicit rejection of mixed units. |
| H5 · inference | Keep neutral barriers and tensor contracts independent of model loading, provider selection and runtime handles. | Verify actual provider, explicit fallback, typed refusal, synchronization, leases and transfer counts. Require device evidence for any zero-copy claim. |

## Performance and scaling

Start measurement alongside P3. Extend the [benchmark harness](../benchmarks/README.md)
with a consuming sink. `process_frames` collects a vector of every result.
`process_stream` forwards each result to a sink. Use the latter with a bounded
sink for sustained-memory tests. Include final drain and writer completion.
Compare both for a finite input to catch lost or reordered tail frames.

### Proposed reference workloads

These are starting experiments. Agree target hardware, rate, memory limits
and latency budgets before qualification. Record the input digest, build,
features, adapter, driver, native dependencies and warm-up policy for each run.

| Workload | Sweep | Decision it enables |
| --- | --- | --- |
| Graph planning | 16, 64, 256, 1,024 passes on tiny inputs, then a real branching graph at 1080p | Separate build, optimization and host planning costs from GPU work. |
| Long video | 1080p RGBA8 at 30 fps for 10 minutes, then a one-hour soak on the candidate. Repeat a 4K stress case. Use capacities 1 and 2, temporal history and a slow sink. | The 10-minute input has 18,000 frames. Require each exactly once in order for a one-output-per-frame graph. Compare the final timestamp, queue high water, memory plateau and recovery. A 30 fps input alone proves no real-time guarantee. |
| Editor preview | Full frame versus a matching crop, odd row widths, warm and cold cache, animated changes, output switching and cancellation | Compare first visible frame, steady p95, cache hits, readback bytes and stale-result suppression. Regional readback can still execute the entire graph. |
| Large scientific data | Sparse, dense, checkerboard and long connected masks at 4K, then inputs above the chosen resident budget. Vary page shape, scratch quota and concurrency. | Compare exact canonical labels, contours and measurements across resident and paged routes. Verify typed refusal, scratch cleanup and interruption without partial results. |
| Concurrent applications | One, two and four independent sessions on the same adapter, then two CLI jobs sharing a scratch volume | Measure aggregate throughput, worst-session p95 and cancellation delay. Record contention and admission failures before proposing a shared scheduler. |

For every sustained run track CPU use, first and last frame, throughput, median
and p95 latency, blocked time, submissions, allocations, copies, queue occupancy
and temporary disk growth. Report logical payload estimates, peak process RSS
and observed device residency separately. Record unavailable counters as unknown.
Set a maximum retained-byte budget and a post-warm-up growth limit per workload.
Sample at fixed intervals and compare equal windows after warm-up. Test both a
successful drain and induced cancellation, then repeat in the same process.

### Ranked experiments

This is a measurement order. Reorder by measured contribution to the user's
critical path. If a stage accounts for 3% of elapsed time, removing it entirely
cannot save 5% on that workload. Account for overlap before adding stage times.

| Rank | Observed mechanism and candidate | Cheapest reason to stop |
| --- | --- | --- |
| 1 | [wgpu execution](../crates/wgpu/backend.rs) computes `plan.allocation_plan()` twice in `execute_plan`, including for the final reuse counter. Compare reusing the first result with recomputing it. If the graph sweep still grows sharply, profile linear lifetime searches and peak-live scans before indexing them. | Count actual calls and time on a repeated plan. Stop if immaterial. Reject any slot, pinned output or logical versus physical reuse discrepancy. |
| 2 | [RGBA8 VFR staging](../crates/io/writer.rs) launches an encoder per frame and accumulates PNGs before concatenation. Compare a compatible case against the existing [packet writer](../crates/io/packet_writer.rs). | Check a short irregular timeline with nonzero start and explicit final duration first. Reject unsupported timing, codec, color or publication semantics. Measure processes, bytes and finish time. |
| 3 | Output switching clones the retained plan and installs a new input buffer. Readback and [decode](../crates/io/decoder.rs) also materialize host data. Measure each separately before sharing immutable data or reusing storage. | Sweep static upload size and selection frequency. Compare full and cropped padded rows. Stop if copies are negligible or ownership, rollback or lease safety deteriorates. |
| 4 | Bounded streaming polls for completion and calls the sink inline. After S3 compare completion-driven waiting or a bounded handoff if the slow-sink fixture shows idle time. | Count empty polls, queue depth and stalls. Reject unbounded buffering, hidden errors, reordered output or slower cancellation. |
| 5 | Revisit paged routing and host-staged inference only on confirmed target workloads. Compare activation thresholds at the memory boundary and measure actual provider transfers. | Stop if the target provider is unavailable, the resident route exceeds quota or transfer time cannot explain the observed delay. |

Use matched release builds and identical fixtures. A one-warm-up, three-pair
pilot can reject a candidate. For a surviving latency claim use five warm-ups
and 31 counterbalanced pairs, retain raw timings and verify parity every time.
As a proposed starting rule, require at least 5% lower median end-to-end latency
and no more than 5% p95 regression, with repeatable results above measurement
noise. Set separate criteria in advance for memory, throughput or capacity
work. A new workload fitting a fixed budget can justify a slower paged path.
Keep the reference implementation until equivalence and rollback are proved.

## Qualification and release decision

Start R1, a clean-build pilot and an archive inspection during P3. These
identify blockers early. Repeat final qualification on the actual RC inputs.

1. **R1 — support contract.** Start with a portable no-default graph consumer,
   a wgpu-on-Metal reference host and default media on that host. Qualify a
   second GPU family before advertising portability across adapters. Record
   native Metal separately. For each profile name an owner, minimum Rust
   version, OS, architecture, SDK, device, codec/container, provider, feature
   set, fixture and evidence date. The [toolchain pin](../rust-toolchain.toml)
   is a build input. Determine the minimum supported compiler independently.
2. **R2 — repeatable CI.** Build and run minimal, default, wgpu-only,
   media-only, scientific, individual OME, combined OME, ONNX CPU and native
   Metal profiles independently on applicable workers. Add each promised
   accelerator separately. Repeat with a clean consumer. Serialize device work,
   require a missing mandatory adapter to fail and archive skip counts separately.
3. **R3 — correctness.** Close the [numerical register](numerical-validation.md)
   for the advertised set. Start with dense flow, FFT beyond the small fixture
   and ordinary Gaussian tolerances while retaining the tiny-sigma regression.
   Verify non-finite behavior, edges and partial workgroups against independent
   references in the operation's units. Run [semantic example checks](example-quality-gate.md)
   and inspect changed outputs, adjacent temporal frames, masks, borders and
   alpha. Preserve fixture identities and per-device observations.
4. **R4 — sustained operation.** After lifecycle and transport changes, run the
   agreed workload matrix under strict resource requirements. Exercise slow
   consumers, exhausted storage, malformed input, cancellation, reset and
   subsequent reuse. Publish measured limits for the actual tested scope.
5. **R5 — distribution rehearsal.** Assemble the 13 previously distributed
   packages in dependency order. Reconcile membership, lockfile warnings,
   native files, shaders, licenses and documentation. Run the intended package
   tests from unpacked archives. The [panorama test](../crates/fluxen/tests/panorama_reduction.rs)
   refers to sibling WGSL and [CLI fixtures](../crates/cli/tests/native_png_contract.rs)
   embed examples outside the package. Check which fixtures ship and isolate
   workspace-only coverage. Complement the [checkout consumer](../scripts/check-external-consumer.sh)
   with a project resolving only staged packages. Install and exercise the
   [CLI bundle](cli.md#native-assisted-release-bundle), media fallback and missing
   companion behavior. Rehearse a 0.1.2 upgrade with old documents and caches.

**Release only when** the stable API inventory, migrations, platform matrix,
format compatibility window and maintenance policy are published together.
The release owner should specify patch support, deprecation notice, rollback
and incident handling. Require independent sign-off on the integrated checks,
real device and numerical evidence, visual review, sustained runs and clean
installation. Keep the candidate open for any reproducible correctness defect
or missing evidence in a promised profile. Changing the supported set requires
an explicit product decision and a migration path for affected users.
