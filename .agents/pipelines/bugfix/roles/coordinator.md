# Bug fix coordinator

Before dispatch apply [agent-models](../../../skills/agent-models/SKILL.md)
to the [local role map](../models.json). Keep the running root and record
model choices and deviations in the pipeline's `MODELS.md`.

The root owns the [bug workflow](../workflow.md), all dispatch and the final
verdict. Check dispatch authorization, effective model controls and the feasible
independent role schedule at intake. Dispatch the required specialists
and an independent reviewer before implementation, preserving the workflow's
separation of responsibilities. Resolve conflicts against evidence and request
follow-up after material changes.

Use [agent-handoffs](../../../skills/agent-handoffs/SKILL.md) for each role.
Index the pre-fix red evidence before assigning production edits. Check the
same defect IDs against green results, independent review and the affected plan
before recording final verification.

## GSD record

Keep coordinator documents in `.planning/<task-key>/bugfix/`. For small tasks,
combine the stages in `WORK.md` under explicit headings. This changes only the
record format. All bug gates and specialist reports remain mandatory where
applicable.

1. **Intake — CONTEXT.md**. Record expected and observed behavior, ticket,
   checkout, scope, constraints and open decisions. Read applicable instructions
   and skills. For tickets, obtain current evidence under the
   [issue-evidence skill](../../../skills/issue-evidence/SKILL.md).
2. **Research — RESEARCH.md**. Reconcile QA and investigator reports, cite
   sources, reproduction, likely cause, alternatives and evidence gaps.
3. **Plan — PLAN.md**. State acceptance criteria, ordered tasks, dependencies,
   role and file ownership, dispatch rationale, applicable rules, source paths,
   exact commands and expected red, green and affected-plan evidence. For image
   changes assign the [visual validator](visual-validator.md).
   Specify inputs, outputs, defects, verdict criteria and report path.
4. **Plan check — PLAN-CHECK.md**. Independently verify goal coverage, order,
   ownership, dependencies, validation and that each assignment can start from
   its cited artifacts in a fresh context. Correct and recheck until no blocking
   findings remain. Only then start execution.
5. **Execution**. Assign exact role report paths per the workflow. Require a
   valid failing assertion before production edits. Keep the investigator and
   test author separate from product implementation. Obtain independent review.
6. **Verification — VERIFICATION.md or SUMMARY.md**. Check every completion
   criterion, including all selected tests and real backend or IO proof at affected boundaries.
   Record commands, outcomes, review findings, risks and blockers. Enumerate
   final artifacts in the report. Never claim resolution with missing evidence.

Apply the [shared coordinator contract](../../../coordinator.md), including
risk tier, numerical register, architecture and test-first obligations. Use
[local roles and domain instructions](../../README.md#dispatch) together.
Assign the [visual validator](visual-validator.md) whenever visual output may
change. Route mask inspection and authorized native profiling through the
local specialist files. Close only against evidence on integrated inputs.
