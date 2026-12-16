# Optimization evidence

Use one stable work ID per hypothesis from discovery through the final
decision. Record candidate evidence and measurements under the assigned
role, wave and round. Retain historical candidates when assumptions,
workload or source state change.

| Responsibility | Typical handoff |
| --- | --- |
| Initial mapping and independent analysis | Findings, affected user scenarios, and candidate record |
| Challenger and architect | Candidate decision and rationale, parity invariants, cheapest falsifying check |
| Independent profiler | Unchanged baseline, matched candidate results, native measurements |
| Implementer | Candidate-scoped diff and focused correctness checks |
| Independent reviewer and verifier | Reviewed diff, parity, matched end-to-end data, remaining limitations |

Use `approve`, `measure-only`, `revise`, or `reject` in `decision` when a
decision has been issued. Add its Markdown source in `decisionFile`.
Production experiments require coordinator acceptance, a checked plan and
the applicable baseline; a measurement-only decision covers collection.

A handoff may supply `candidateFile`, an audit-relative JSON path with
`version: 1` and a `candidates` array. Use a unique `id` per candidate, and
include its workload, metric, phase/source, related IDs, and report reference.
Cite the same ID in the handoff. A `no-findings` report may use an empty
candidate array. Store rationale, uncertainty, and cost in the ranked slate.

## Paired observations

Keep raw samples, measurement order, baseline/candidate identities and
correctness artifacts. For already matched observations, use the small
[comparison helper](../../../scripts/compare_measurements.py):

```sh
python3 scripts/run_with_timeout.py --timeout-seconds 60 -- python3 scripts/compare_measurements.py measurement.json
```

```json
{
  "version": 1,
  "candidate": "w01-C01",
  "metric": "host-to-host latency",
  "unit": "ms",
  "better": "lower",
  "workload": "release fixture A",
  "environment": "same host, backend and release flags",
  "command": "record the actual replay command",
  "before": {"build": "baseline-id", "samples": [10, 11, 9]},
  "after": {"build": "candidate-id", "samples": [8, 9, 8]}
}
```

Supply equal-length arrays of positive finite observations in genuine
pair order. The helper reports phase medians, paired median improvement,
median absolute deviation, and improved-pair count. Three or four pairs
are labeled rejection-only. Larger samples remain descriptive and the
[performance gates](../../agent-workflow.md#performance-fast-lane) govern
promotion, output parity, balanced sampling, and the final verdict.

Keep user-provided traces distinct from local captures. Reconcile build,
fixture, units, device and capture boundary before comparing. When new
evidence changes the hypothesis, reopen the affected plan and rebaseline.
Continue independent work while waiting for an irreproducible observation.
