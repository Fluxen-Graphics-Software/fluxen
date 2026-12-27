# Bug fix workflow

Use to restore expected behavior, including performance regressions.
The [coordinator](../../coordinator.md) runs the [GSD stages](../README.md)
in `.planning/<task-key>/bugfix/` when a formal record is applicable. T0/T1 may use
a concise inline plan; independent role dispatch is not mandatory for a local fix.

- Reconstruct the expected behavior from source, [issue evidence](../../skills/issue-evidence/SKILL.md), and
  reproduction. For T2/T3 or risk-sensitive work, use independent analysis and challenge;
  for a local T1 fix, the coordinator may perform these checks.
- Scope the plan to behavior needed for the fix. Assign the
  [test implementer](../../test-implementer.md) separately for T2/T3 when delegation is
  used. Record the focused test failing for the reported defect
  before the owning implementer changes production behavior. A setup error
  or unrelated failure leaves the red gate open.
- Record the green rerun, a diff review (independent for T2/T3), and
  [verification](../../verifier.md) with tests selected for affected behavior and backend,
  IO, platform, and example gates. Run the full suite when scope or release requires it. Availability of
  a required resource and failures elsewhere in a required suite remain
  visible in the completion decision.

For formal tasks, track each defect by work ID through `reproduced`, `red`, `implemented`,
`green`, `reviewed` and `verified`; a lightweight task can record these outcomes concisely.
The coordinator accepts prerequisite evidence before dispatch. For T2/T3 keep final review
independent from implementation; for T1 the coordinator may review the diff. Recheck material
revisions before closure.
