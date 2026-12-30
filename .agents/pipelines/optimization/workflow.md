# Optimization workflow

Use for a request to reduce cost while preserving behavior, from one operation
to the entire application. The root follows the [coordinator](roles/coordinator.md).
Apply [agent-handoffs](../../skills/agent-handoffs/SKILL.md) with the
[optimization evidence requirements](evidence.md). Resolve the
[local role profiles](models.json) using [agent-models](../../skills/agent-models/SKILL.md)
and the [optimization dispatch notes](models.md).
Use [paired artifact replay](replay.md) for scientific region regressions.
Complete every applicable stage. A negative result is valid.
Use the [shared operating mode and local launcher](../../coordination.md).
The profiler defines and interprets each trial. The single launch coordinator
executes it. Preserve an independent attempt for every timed repetition.

## Intake and research

1. Record the request, checkout, source state including local edits, workload,
   target metric and direction, behavior to preserve, platforms, ticket context
   and any user traces in `CONTEXT.md`. If the request is broad, start from real
   product scenarios and identify assumptions. Check authorized model and dispatch
   capabilities. Record requested and effective settings in `MODELS.md`.
2. Dispatch the [scout](roles/scout.md) to map first-party libraries and search
   for low-risk local improvements. Require the inventory, written findings
   and candidate records before continuing.
3. Use a single discovery pass when the request names one operation and the
   scout identifies its owner, hot path, representative workload, observable
   invariants and a bounded experiment. Record the evidence and scope in
   `RESEARCH.md`. Otherwise dispatch a different [deep analyst](roles/deep-analyst.md)
   in fresh context and consolidate both saved passes there. Retain the second
   pass for broad or cross-module work and material uncertainty about the
   mechanism, scaling or correctness risks.
4. Dispatch an [independent reviewer](roles/reviewer.md) to challenge the
   evidence and proposed experiment. Record a decision for every candidate.
   If the review uncovers material uncertainty, expand the research before
   approval. Resolve revisions with the original authors and repeat review.
   Keep research read-only.

Apply the [performance fast lane](../../agent-workflow.md#performance-fast-lane).
Rank by measured whole-path ceiling and cheap falsifiers. Apply the
[research contract](../../performance-researcher.md) for new mechanisms.
Freeze parity, materiality, baseline and rollback conditions with the architect.
Preserve the rejection-only pilot and balanced final matrix where applicable.

## Plan and plan check

5. In `PLAN.md`, order approved experiments by measured opportunity, confidence,
   risk and dependencies. Name owners, source locations, skills, invariants,
   fixtures, builds, metrics, measurement order, checks, exact commands, expected
   evidence, success and rollback criteria. For possible visual changes assign the [visual validator](roles/visual-validator.md)
   and specify pairs, defects, thresholds and report.
   Include any measurement-only work requested by the reviewer.
6. In `PLAN-CHECK.md`, independently check goal coverage, dependencies, disjoint
   ownership, comparability and correctness proof. Verify each assignment is
   executable from the cited files in a fresh context. Reconcile every candidate
   with its decision. Resolve and recheck blockers before executing anything.

## Execute and verify

7. Dispatch the [profiler](roles/profiler.md) for an unchanged baseline and
   correctness reference. Use the independent [macOS UI profiler](roles/macos-ui-profiler.md)
   for separately authorized native runs. Limit claims to the evidence obtained.
   Submit measurement-only
   candidates for another review after collecting evidence. Update and recheck
   the plan before promotion. A missing usable baseline blocks that experiment.
8. Dispatch the [implementer](roles/implementer.md) only for approved, baselined
   work. Isolate changes by candidate. Repeat the same measurements with the
   profiler and have the [validator](roles/validator.md) independently check
   behavior, run validity and the scope of any gain. Have the reviewer check
   the actual diff and results before accepting. Repeat affected checks after edits.
9. Close each candidate or return it for revision. Process user profiler feedback
   through the [evidence loop](evidence.md#user-profiler-feedback). For broad
   work continue through all planned waves and measure the combined result.
   In `VERIFICATION.md` report coverage, decisions, exact checks, before/after
   values, uncertainty, trade-offs, remaining gaps and paths to all artifacts.
   If nothing qualifies, record why, leave product files unchanged and mark
   inapplicable execution steps explicitly. Never report a speculative speedup.
