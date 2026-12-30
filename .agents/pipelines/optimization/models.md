# Optimization dispatch

Read [agent-models](../../skills/agent-models/SKILL.md) and use the
[optimization role map](models.json). Record the selected capability snapshot
and effective dispatch settings in the task's `MODELS.md`.

Use the scout profile for the first pass and critical for an applicable
independent second pass. Use deep for the second pass when the workload or existing
evidence identifies an unresolved cross-module hypothesis that needs a
broader search. Record the hypothesis and why the ordinary effort is
insufficient. The reviewer needs independent technical judgment. Both
profilers design experiments or interpret traces. The validator recomputes
statistics and checks correctness. These assignments require engineering
judgment beyond routine test execution.

If the selected model or mode is unavailable, record the in-tier fallback.
Apply the workflow's one-pass or two-pass criteria. When a second pass is
required, use a different analyst even if both use the same model.
