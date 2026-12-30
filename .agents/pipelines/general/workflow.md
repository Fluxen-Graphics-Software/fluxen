# General GSD workflow

Use for investigation, documentation, maintenance and behavior-preserving
refactoring. The root follows the [general coordinator role](roles/coordinator.md).
Keep all stage records in `.planning/<task-key>/general/`. For small tasks a
compact inline path is available below.
Apply the [shared operating mode and local launcher](../../coordination.md).
Only the designated coordinator runs checks. Other agents request evidence.

For delegated work resolve [local role profiles](models.json) through
[agent-models](../../skills/agent-models/SKILL.md). Use [agent-handoffs](../../skills/agent-handoffs/SKILL.md).
For full-path or delegated work, track each question or deliverable under a
stable ID such as `w01-G01`. Record `answered`, `no-findings`, `partial`
or `blocked` for investigations. Link changes and checks for the same
deliverable as `implemented` and `verified`. Keep unsupported claims and
unresolved questions visible on resume.

## Compact path

Use for a bounded, low-risk investigation or documentation/maintenance task
with known scope, no delegation and no independent review required by another
rule. Inspect relevant instructions, sources and existing changes. Identify
the outcome, affected paths and checks before editing; resolve uncertainties
that block execution. Execute authorized work, inspect the final changes and
run applicable checks. Report findings, validation and remaining limitations.
Keep notes only when needed to preserve evidence or resume work; no separate
stage files or fixed headings are required.

Use the full path below when scope, risk, uncertainty, independent review or
delegation requires it. Reassess if the task grows. Domain skills, quality
gates and shared checkout coordination apply to both paths.

## Full path

1. **Intake — CONTEXT.md**. Record the question or change, checkout, scope,
   constraints, ticket context and open decisions.
2. **Research — RESEARCH.md**. Inspect relevant sources, instructions, local
   patterns and tests. Record paths, findings, constraints and uncertainties.
3. **Plan — PLAN.md**. State the goal, acceptance criteria, ordered steps,
   dependencies, ownership, relevant rules, source references, exact checks
   and expected evidence. For image work, assign the
   [visual validator](roles/visual-validator.md) for changed outputs. Specify input and
   output coverage, defects, thresholds or verdicts and report location if used.
4. **Plan check — PLAN-CHECK.md**. Independently check goal coverage, order,
   dependencies, ownership and validation. Confirm each assignment can start
   in a fresh context from the plan, rules and cited sources. Resolve blockers
   and repeat the check before execution.
5. **Execution**. Do only the planned work. Record supporting evidence and
   changes. Keep investigation read-only unless changes were requested.
6. **Verification — VERIFICATION.md or SUMMARY.md**. Run planned checks.
   Record commands, outcomes, review findings, risks and completion status.
   Enumerate the final artifacts in the report.
