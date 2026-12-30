---
name: agent-handoffs
description: Record, accept, and resume delegated MotionForge work through role reports and indexed evidence.
---

# Agent handoffs

Every transfer, including read-only review, skill missions, retries and resume,
uses a report, manifest and index. Inline work without transfers keeps its normal
stage records. Before dispatch use [agent models](../agent-models/SKILL.md).
The root records effective settings in MODELS.md. Keep stable work IDs and
a single task_id matching task.json. Use distinct route IDs for mixed work.

## Assign

1. Use the original checkout's `.planning/<task-key>/<pipeline>/` as the audit root.
   Keep the scope, acceptance criteria, and task gates in `task.json`.
2. Record the assignment in the audit. Include the route and task ID, role, stable work IDs
   or reserved prefix, revision and relevant working-tree changes, question, accepted
   prerequisites with their work IDs and artifact paths, ownership, expected checks, and
   output paths. Give agents in isolated worktrees absolute paths into the original audit.
   The coordinator advances stages, assigns retries, and resolves conflicting reports.
3. Reserve `handoffs/<role>/w01/r01/` for the report and manifest. Use the role filename stem
   or assigned specialist name. Open a new wave for an independent batch and a new round for
   a retry or follow-up. Carry forward the same work ID for the same item. Use a fresh
   directory for each submission.

## Return

Write a Markdown report and a sibling `handoff.json`. Include the assigned scope, findings,
decisions and assumptions, source references, changed files, checks and outcomes, known gaps,
and the next action by work ID. Apply the role's evidence requirements from
[the workflow](../../agent-workflow.md). Keep logs, measurements, and other artifacts in their
native formats under the audit root. Remove secrets and sensitive trace data before transfer.

Use one manifest entry per work item. Each entry cites at least one Markdown report from the
submission directory. Use slash-separated paths relative to the audit root, without anchors.
Use the active route's progress statuses. Existing `complete`, `partial`, and `blocked` entries
remain valid in every route. Use the assigned ID even when the review found no issues.
A partial result is interim. A blocked result records the reproducible boundary.
Set both decision fields to null until a decision is recorded, then point `decisionFile`
at its Markdown record. Status records observed progress. The coordinator applies actual
decisions and checks task gates before advancing.

| Route | Progress statuses |
| --- | --- |
| General | `answered`, `no-findings`, `implemented`, `reviewed`, `verified` |
| Bug fix | `reproduced`, `red`, `implemented`, `green`, `reviewed`, `verified` |
| Feature | `implemented`, `reviewed`, `verified` |
| Optimization | `discovered`, `no-findings`, `reviewed`, `baselined`, `implemented`, `verified`, `rejected`, `reverted`, `inconclusive`, `awaiting-user-profile` |

```json
{
  "version": 1,
  "task_id": "2026-12-16-example",
  "entries": [
    {
      "id": "w01-analysis",
      "status": "answered",
      "decision": null,
      "decisionFile": null,
      "evidence": ["handoffs/investigator/w01/r01/REPORT.md"]
    }
  ]
}
```

Return both paths, the work IDs, and a short verdict. If the role cannot write files, return the
report and JSON in the response so the coordinator can save both verbatim. Preserve required
tool-native outputs and capture their actual results when the tool has its own output protocol.
Submit corrections in a new round and preserve previous submissions.

## Managed checks

For one managed check, the [launcher](../../coordination.md#launching-checks)
can create a draft with `export HANDLE ROUND_DIRECTORY --id WORK_ID`.
Inspect the command, log, inputs, skips and status. Complete REPORT.md, attach
sanitized artifacts and replace `needs-review` with the actual route status.
Verify task_id, candidate references and decisions. The draft cannot be indexed
until reviewed. For several checks attach separate receipt files to one report.
Preserve incomplete evidence and open a fresh round for corrections.

## Follow-up review

Give the reviewer a bounded question, source snapshot, affected files, checks,
risks and expected decision. For long work report supported decisions and
blockers at the agreed checkpoint, then continue independent work. On return
send the verified delta and adjacent code to the same eligible reviewer.
Reuse unaffected findings only while their base, contracts and dependencies
match. Reopen review for changed ownership, threading, feature flags, inputs
or scope. Keep every accepted submission immutable.

## Accept and resume

1. Compare the submission against the assignment. Verify the source state, work IDs, claims,
   commands, results, and required artifacts. The coordinator owns `task.json` and `INDEX.json`.
   An indexed result records acceptance as evidence. Task gates still require their own results.
2. Record the submission before dependent work starts. Serialize index writes.
   For independent submissions repeat `--record` in acceptance order. The
   helper rechecks history and publishes the entire wave only after every
   manifest and expectation passes. Replaying the
   same submission is safe, and the last accepted entry for an ID represents its current state.
   Record coordinator transitions with the same format under `handoffs/coordinator/<wave>/<round>/`.
3. Verify the index both on resume and at closure. Pass repeatable `--expect WORK_ID=STATUS`
   checks for the work being resumed or integrated. Resolve missing or superseded results.
   Check evidence freshness against current source and inputs. The helper checks indexed
   entries and file references. The coordinator verifies content and pipeline gates. For an
   older open task, capture existing evidence and limitations in a first recorded round.

Run from the original checkout and substitute the actual audit and handoff paths.

```sh
audit=.planning/example/general
python3 scripts/run_with_timeout.py --timeout-seconds 60 -- python3 scripts/index_handoffs.py "$audit" --record handoffs/investigator/w01/r01/handoff.json
python3 scripts/run_with_timeout.py --timeout-seconds 60 -- python3 scripts/index_handoffs.py "$audit" --expect w01-analysis=answered
make workflow-contract-check CONTRACT="$audit/task.json" COMMAND_TIMEOUT_SECONDS=60
```
