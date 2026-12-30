# Bug resolution

Use for defects and performance regressions, with or without a ticket. Follow
the [local coordinator](roles/coordinator.md), [GSD stages](../README.md),
[shared launcher](../../coordination.md) and [role profiles](models.json).
Give each independently testable symptom a stable ID such as `w01-B01`.

## Independent assignments

For every fix, including Fast work, the root checks lifecycle tools, permission
and model capabilities at intake. Dispatch bounded investigation, test authorship
and independent review before implementation. Reserve the reviewer for the final
diff. The product author may be the root but must be different from the investigator,
test author and final reviewer. Combine compatible QA and investigation or review
and validation. Sequence assignments if slots are limited. Keep review independent
of the work being judged. If the host cannot supply required separation, state
the missing capability and continue independent research. Keep dependent edits
pending. Only the root assigns work or advances stages.

## Evidence sequence

1. Have the [QA analyst](roles/issue-qa-analyst.md) reconstruct the report,
   discussion, attachments and CI evidence. The [investigator](roles/code-investigator.md)
   traces the cause and alternative explanations. Reconcile contradictions
   and record `reproduced` only from actual observations.
2. Check a scoped plan including a falsifier, state and resource boundaries,
   implementation ownership and affected checks. Assign a [fixture author](roles/fixture-implementer.md)
   for a missing provider seam. Add independent specialists for concurrency,
   ABI, numerical, platform, public contract or performance risks.
3. The [test author](roles/test-implementer.md) owns the regression and its
   configuration. Request a deterministic red run on unchanged production code.
   Index `red` only when the intended assertion fails. A setup error, timeout,
   unrelated failure or missing device leaves this step open.
4. Give the [implementer](roles/implementer.md) the accepted evidence. Record
   `implemented` for the scoped fix. Have the test author verify the same assertion
   on a fresh green run and record `green`. Never weaken or quarantine it.
5. The [independent reviewer](roles/independent-reviewer.md) checks QA, red,
   green and the integrated diff. Record `reviewed` with `approve` or `revise`
   and its decision file. Recheck material revisions.
6. The [validator](roles/validator.md) covers the affected plan including
   real GPU, IO and temporal evidence where required. For possible output
   changes require semantic examples then the [visual validator](roles/visual-validator.md).
   Include [mask inspection](roles/segmentation-visual-validator.md) when applicable.
   Use [native profiling](roles/macos-ui-profiler.md) for authorized interaction
   traces. For a performance regression retain matched baseline, parity and
   measurement evidence under the shared performance gates.
7. Record `verified` only after all required checks and independent decisions
   hold on the integrated inputs. Report cause, correction, role assignments,
   assertion names, counts, commands and remaining gaps. An unavailable required
   resource or unresolved blocking finding prevents a resolved claim.

Record each transfer under the [handoff protocol](../../skills/agent-handoffs/SKILL.md).
Do not bundle independent enhancements into the fix.
