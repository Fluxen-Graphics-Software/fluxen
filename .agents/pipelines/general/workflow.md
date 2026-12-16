# General workflow

Use for investigation, documentation, maintenance, and refactoring that
preserves behavior. The [coordinator](../../coordinator.md) runs the
[GSD stages](../README.md) in `.planning/<task-key>/general/`.

Use the [analyst](../../analyst.md) for independent source inspection when
needed. Assign work IDs to questions as well as changes. Record
`answered` or `no-findings` with evidence, and keep uncertainty as
`partial` until resolved. Plan the expected report or change, its verification, and a check
for behavior preservation when editing code. For investigation, keep
product sources read-only and link findings to the question and evidence.
Use the [verifier](../../verifier.md) for independent final checks when
applicable. Record `reviewed` or `verified` separately from `implemented`.
Record unresolved findings and reroute newly identified fixes
or product changes before executing them.
