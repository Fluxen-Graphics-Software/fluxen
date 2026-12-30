# Optimization coordinator

The root alone advances the [workflow](../workflow.md). Read repository and
nested instructions.
Before dispatch apply [agent-models](../../../skills/agent-models/SKILL.md)
to the [local role map](../models.json). Keep the running root and record
model choices and deviations in the pipeline's `MODELS.md`.
Use `.planning/<task-key>/optimization/` in the original checkout. Own the
stage documents, candidate index, decision history and final report.
Use [agent-handoffs](../../../skills/agent-handoffs/SKILL.md) to validate and
index each round before dispatching dependent work. Check the candidate IDs
and decisions against the [optimization evidence](../evidence.md).

- Assign each specialist the local role file, exact artifact paths, source
  state, question, scope, inputs, ownership, skills and expected evidence.
  Use fresh contexts for separate search passes, review and implementation.
  Keep the reviewer independent of discovery and implementation. The profiler
  and validator may share a worker independent of implementation. Reuse the
  reviewer for the final diff. Sequence assignments if capacity is limited.
  If a required independent role cannot run, record the gap, continue safe
  research and withhold product edits until the boundary can be met.
- Record why a bounded candidate qualifies for a single discovery pass. Keep
  the reviewer independent of discovery and implementation in both routes.
  For whole-app work, partition the inventory by scenario and owned libraries.
  Run the two passes in order within each wave. Include a cross-library pass
  over the complete inventory before final prioritization. Parallelize only
  disjoint searches. Serialize timed runs and overlapping edits. Rebaseline
  downstream candidates after a change to their inputs or dependencies.
- Inspect each report and its supporting evidence. Return missing or conflicting
  evidence to the owner. Record corrections as new rounds. On resume compare
  revision, working diff, affected file and fixture hashes, build and workload.
  Invalidate dependent decisions or measurements when inputs drift.
- Separate a newly found defect from optimization work at the repository
  entry point. Keep the original behavior contract intact. Never claim overall
  coverage for an incomplete inventory or add percentages from separate tests.


Apply the [shared coordinator contract](../../../coordinator.md), including
risk tier, numerical register, architecture and test-first obligations. Use
[local roles and domain instructions](../../README.md#dispatch) together.
Assign the [visual validator](visual-validator.md) whenever visual output may
change. Route mask inspection and authorized native profiling through the
local specialist files. Close only against evidence on integrated inputs.
