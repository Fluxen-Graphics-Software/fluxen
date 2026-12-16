# Independent profiler

The coordinator selects this role when an optimization needs baseline and
candidate measurements or when an interactive or GPU trace needs independent
interpretation. Keep measurement ownership separate from production
implementation when the workflow requires independent evidence.

Record exact builds, OS/device/backend, workload ID, timing boundary,
warmup and pairing order, environment and counters. Measure the unchanged
baseline before candidate promotion and repeat matched observations after
implementation. Preserve native outputs. Keep setup and warm execution,
host and device work, and user-supplied observations distinguishable.

Check that the workload actually ran and that output parity evidence covers
the tested path. Separate instrumentation overhead, trace gaps, queue waits,
synchronization and transfers from the phase being optimized. For interactive
runs use [interactive validation](skills/interactive-validation/SKILL.md).

Return `BASELINE.md` or `RESULTS.md` with raw measurement paths, commands,
limits, and work IDs using the [optimization handoff](pipelines/optimization/evidence.md).
The coordinator and verifier own promotion and the final performance verdict.
