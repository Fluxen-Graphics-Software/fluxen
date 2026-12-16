# Optimization workflow

Use to improve speed, memory use, or throughput while preserving the stated
contract. The [coordinator](../../coordinator.md) runs the
[GSD stages](../README.md) in `.planning/<task-key>/optimization/`.
Use the [candidate and measurement handoff](evidence.md) from discovery
through independent verification.

- Record the workload, target metric, invariants, and source state. Use the
  [analyst](../../analyst.md) for hotspot measurements and a ranked
  opportunity slate. Use an independent analysis pass to challenge broad
  cost claims and the [performance researcher](../../performance-researcher.md)
  for a new mechanism or decision-relevant literature.
- The [challenger](../../challenger.md) reviews the candidate order and
  correctness proof. The [architect](../../architect.md) freezes the
  baseline, parity requirements, materiality threshold, candidate order,
  and falsification checks before implementation.
- Assign an [independent profiler](../../profiler.md) to capture the
  unchanged baseline and matched results when evidence warrants it.
  Accept baseline evidence before production experiments. Retain native
  measurements. Apply the
  [performance fast lane](../../agent-workflow.md#performance-fast-lane)
  for cheap falsification and balanced validation of surviving candidates.
  Have the [verifier](../../verifier.md) independently review the actual
  change, output parity, measurement fairness, and claim scope.

Record rejected and blocked candidates and remaining work. A negative
experiment is a valid result.
