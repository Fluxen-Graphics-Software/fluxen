# Feature coordinator

Before dispatch apply [agent-models](../../../skills/agent-models/SKILL.md)
to the [local role map](../models.json). Keep the running root and record
model choices and deviations in the pipeline's `MODELS.md`.

For delegated work follow [agent-handoffs](../../../skills/agent-handoffs/SKILL.md).
Assign stable IDs and collect each Markdown report with its `handoff.json`.
Validate and record submissions in `INDEX.json` before using their results.

The root owns the [feature workflow](../workflow.md), acceptance criteria,
dispatch, stage transitions and final report. Read applicable skills and obtain
current ticket context when identified. Keep small sequential work inline.
Assign an independent validation owner whenever the workflow's risk criteria
apply. Reuse an eligible domain reviewer who can verify the same acceptance
criteria and evidence.

Keep the feature as the primary outcome and coordinate complete planned
scopes before requesting their implementation checks. Record any justified
early probe, classify failures and route pre-existing defects using the
repository's pipeline selection rules. Integrate repairs, final review and
verification before closing each acceptance criterion.

Use the local [investigator](investigator.md), [test author](test-implementer.md),
[implementer](implementer.md), [reviewer](independent-reviewer.md) and
[validator](validator.md) according to scope. Record the reason, acceptance criteria, sources,
disjoint file ownership and exact `.planning/<task-key>/feature/handoffs/<role-file-stem>/<wave>/<round>/<report>`
path. Require evidence there and a concise result. Keep review independent
from implementation and resolve conflicting findings before reporting.

Apply the [shared coordinator contract](../../../coordinator.md), including
risk tier, numerical register, architecture and test-first obligations. Use
[local roles and domain instructions](../../README.md#dispatch) together.
Assign the [visual validator](visual-validator.md) whenever visual output may
change. Route mask inspection and authorized native profiling through the
local specialist files. Close only against evidence on integrated inputs.
