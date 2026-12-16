# Bug fix workflow

Use to restore expected behavior, including performance regressions.
The [coordinator](../../coordinator.md) runs the [GSD stages](../README.md)
in `.planning/<task-key>/bugfix/`. Confirm independent role dispatch is
available before implementation and report any missing required capability.

- Reconstruct the expected behavior from source, [issue evidence](../../skills/issue-evidence/SKILL.md), and
  reproduction. Use the [analyst](../../analyst.md) for an independent
  investigation and the [challenger](../../challenger.md) for risks in the
  proposed correction.
- Scope the plan to behavior needed for the fix. Assign the
  [test implementer](../../test-implementer.md) separately from the product
  implementer. Record the focused test failing for the reported defect
  before the owning implementer changes production behavior. A setup error
  or unrelated failure leaves the red gate open.
- Record the green rerun, an [independent review of the resulting diff](../../skills/implementation-review/SKILL.md), and
  [verification](../../verifier.md) with the applicable full test suite
  and affected backend, IO, platform, and example gates. Availability of
  a required resource and failures elsewhere in a required suite remain
  visible in the completion decision.

Track each defect by a stable work ID through `reproduced`, `red`,
`implemented`, `green`, `reviewed`, and `verified`. The coordinator accepts
prerequisite evidence before dispatch. Keep investigation and final review
separate from product implementation. Recheck material revisions for the
same work ID before closing it.
