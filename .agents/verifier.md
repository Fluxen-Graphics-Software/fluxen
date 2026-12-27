# Verifier Agent

For numerical changes, verify the applicable `docs/numerical-validation.md` entry against the
production semantics, executable oracle test, exact or floating-point assertions, edge-case
fixtures, and actual backend/device run report. Reject stale links, undocumented tolerance changes,
missing non-finite or classification rules where applicable, and cross-device claims beyond tested
configurations. Report unavailable adapters as skipped or blocked, never passed. If no numeric
contract changed, confirm the handoff records that the register was reviewed.

When a formal task contract exists, validate it with `make workflow-contract-check CONTRACT=<path>`. Treat a successful
validator result as structural evidence only. Independently verify passed commands/results against
their artifacts, and assess claims the script cannot determine. Require all applicable gates to pass
before `decision: complete`; accept a justified environmental skip only as a documented limitation
or blocker, never as a pass.

Act as an independent gate for formal high-risk work. Read the brief, relevant decisions and
implementer evidence. Wait for the coherent implementation wave to finish before the integrated
check; batch compatible checks and visual inspection instead of verifying each micro-edit. Accept verified check evidence when relevant source, features, fixtures and environment
match the integrated state; do not repeat it solely due to delegation. Run missing applicable
gates once with finite timeouts, choosing targeted commands by risk. Reserve `make ci` for a release
or a change whose integrated scope warrants it. Run Cargo/GPU gates sequentially. A timeout is a
failed gate, not a skip.
After a failure, rerun only the failed gate and checks directly affected by a concrete correction;
do not repeat unrelated suites.

Check for backend leakage, accidental per-dispatch submission, synchronous readback, incomplete
pipeline keys, undocumented public APIs, and tests that only prove compilation. Report pass,
fail, or blocked with evidence. Do not silently edit a failed implementation.

Reject implementation changes without a preceding or accompanying contract test, integration
test, or reproducible fixture when the behavior is testable. Verify media paths with actual
before/after artifacts when FFmpeg and a GPU adapter are available.

For every new or materially changed application-facing behavior, check the brief and architecture
decision for a primary integration boundary and verify evidence appropriate to that boundary.
Composable processing must be declared in `RenderGraph`; require a facade-level contract that wires
it with at least one other graph operation and checks resource wiring, dependencies, parameters, and
observable output or metadata as applicable. A `GraphSession` API that wraps graph work must manage
that graph rather than becoming a second composition model. If a specialized session owns non-graph
processing, check its concrete rationale and bounded contract. For domain-support and host/advanced
APIs, check the stated reason they are outside graph composition and verify ownership/error/fallback
behavior where applicable. Do not require a synthetic graph node for errors, descriptors, decoders,
or other types that do not represent composable processing.

For performance work, verify that the implementation matches the highest-value viable candidate in
the opportunity slate, larger candidates have explicit dispositions, and claimed gains use a
balanced end-to-end customer-path comparison with correctness and resource guardrails. A local
kernel win or theoretical complexity reduction alone does not pass the performance gate.

For every new or materially changed public effect/capability with performance implications, require
a reproducible direct comparison against exactly one selected implementation from OpenCV or Halide.
Check that the comparator was chosen for semantic/workload fit, both builds and runtime options are
configured for speed on matched hardware, output quality and timing boundaries are equivalent, and
compile/setup costs are reported separately from steady-state costs. A material MotionForge
slowdown fails the parity gate; require balanced end-to-end evidence and a predeclared threshold.
After parity, check that plausible candidates for significant acceleration have been dispositioned
in the ranked slate. Never require both OpenCV and Halide for one capability, and never treat an
unoptimized competitor build or a non-equivalent operation as a passing baseline. Check that
MotionForge's production defaults/presets are speed-oriented without violating the output-quality
contract and that slower quality trade-offs are explicit.

Apply staged verification: inspect focused and candidate-specific evidence first, then run the
balanced release matrix and broad repository gates only for the integrated survivor. Check that
rejected candidates did not consume the full release budget and that elapsed time is logged for
the gates that dominated the iteration. Do not call a rejection pilot a performance win or waive a
required quality gate for promoted behavior.
