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

A discovery handoff must supply `candidateFile`, an audit-relative JSON path with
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

## Files and ownership

The root owns CONTEXT.md, MODELS.md, RESEARCH.md, PLAN.md, PLAN-CHECK.md,
INDEX.json and VERIFICATION.md. For every submission include the relevant
files below in the handoff's evidence. Use a fresh round for each subsequent
report, including baseline versus results and review before versus after edits.

| Owner | Required evidence |
| --- | --- |
| scout | MODULES.md, FINDINGS.md, candidates.json |
| deep-analyst | FINDINGS.md, candidates.json |
| reviewer | DECISIONS.md before edits, REVIEW.md for the resulting diff |
| profiler | BASELINE.md, then RESULTS.md, raw observations, probe and replay instructions |
| macos-ui-profiler | MACOS-PROFILE-REPORT.md and sanitized exports when applicable |
| implementer | CHANGES.md with checks and a candidate-scoped patch |
| validator | VALIDATION.md with independent commands and verdicts |

For each pass include searched targets, paths, symbols, revision and local
changes, evidence references, rejected alternatives, unknowns and gaps.
Checkpoint after each module, including interrupted or empty searches. Mark
partial coverage explicitly. Use an empty candidates array for no findings.
The root validates JSON, unique IDs, source references and report paths before
dispatch. Missing or malformed evidence goes back to the author.

## Candidate identity

Each `candidates.json` has this shape. Values here are illustrative.

```json
{
  "version": 1,
  "candidates": [
    {
      "id": "w01-S01",
      "module": "ExampleLibrary",
      "source": "crates/fx/lib.rs:42 example_operation",
      "scenario": "decode one frame",
      "metric": "wall time per frame",
      "related": [],
      "report": "handoffs/scout/w01/r01/FINDINGS.md#w01-s01"
    }
  ]
}
```

Use S for scout and D for deep analyst. Keep IDs through revisions and link
overlapping IDs in `related`. FINDINGS.md owns the mechanism, assumptions,
evidence, proposed experiment, invariants and risks. Label estimates as such.
The reviewer assigns `approve`, `measure-only`, `revise` or `reject` with reasons
and acceptance conditions for each ID. Only `approve` permits a production
experiment after the plan check and baseline.

Add `candidateFile` to each candidate's handoff entry. Point it to the
applicable `candidates.json` using the same ID. Preserve the latest reviewer
decision and `decisionFile` until superseded or invalidated. For an empty
pass use the assignment ID with `no-findings` and the empty candidate file.
Use `discovered`, `reviewed`, `baselined` and `implemented` for progress.
Use `verified` only for reviewed gains with preserved behavior in the named
scenario. Otherwise record `rejected`,
`reverted`, `inconclusive`, `blocked` or `awaiting-user-profile`. Preserve
failed attempts. Rework or safely remove unproven changes unless explicitly
retained for a user measurement. Never overwrite unrelated edits.

## User profiler feedback

At intake and after each change accept traces or numbers from the user. Save
sanitized observations in `handoffs/profiler/<wave>/<round>/USER.md` with provenance,
build, device, scenario, input, units and capture interval. Keep user evidence
separate from agent runs. Ask only for missing observations that require the
user's environment. Provide a compact replay request with the exact build,
fixture, actions, warm-up, repetitions, counter and requested export. Continue
all independent local work while waiting.

On receipt match the build and scenario, append evidence, re-rank pending IDs
and return contradictions to the profiler and reviewer. Repeat the affected
plan check, experiment and validation when the hypothesis changes. If local
timing improves while the user's scenario regresses, withhold the end-to-end
claim and investigate the difference. If the user cannot supply a needed
trace, report the verified local scope and the outstanding scenario separately.
