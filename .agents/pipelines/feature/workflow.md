# Feature implementation

Use for new or intentionally changed behavior. The root follows the
[feature coordinator](roles/coordinator.md). Apply the shared gates and the GSD
steps below. For dispatch use
[agent-models](../../skills/agent-models/SKILL.md) with the
[local role profiles](models.json).
Apply the [shared operating mode and local launcher](../../coordination.md).
Implementers and validators request checks. Only the coordinator launches them.

Keep records in `.planning/<task-key>/feature/`. A small task may combine
the six stages under explicit headings in `WORK.md`.
For delegated work use [agent-handoffs](../../skills/agent-handoffs/SKILL.md).
Assign a stable ID such as `w01-F01` to each acceptance criterion. Keep that
ID from implementation through validation. Distinguish `implemented` from
`verified`, `partial` and `blocked`. Attach observed results for each scenario.
An untested criterion stays unverified.

Require [independent validation](roles/validator.md) for public APIs, shared
graph or backend contracts, formats, numerical and temporal behavior, IO,
cross-crate state or ownership, and platform-specific failure recovery. Name the affected
contracts, independent owner and evidence in the checked plan. An independent
domain reviewer may validate the same criteria. Keep straightforward local
changes inline when their checks prove the acceptance criteria.

1. **Intake — CONTEXT.md**. Record the intended behavior, scope, checkout,
   ticket context, constraints and open decisions.
2. **Research — RESEARCH.md**. Cite current behavior, affected interfaces,
   existing tests and unknowns. Identify affected Cargo features, facade imports,
   graph resources, stored formats, CLI paths and public interfaces, and the behavior to preserve.
3. **Plan — PLAN.md**. Define observable acceptance criteria, ordered tasks,
   dependencies, file owners, applicable rules, source paths, validation
   commands and expected results. In the existing criteria, cover each user
   scenario from its normal entry point to its outcome, including applicable
   boundaries, errors, repeat actions and persistence. Identify compatibility
   checks for affected existing data and interfaces. Reuse existing checks
   where they prove the behavior; follow the
   [test authoring policy](../../test-implementer.md)
   when adding coverage.

   Complete the whole requested feature before its main implementation checks.
   If a large request needs separate verification scopes, define cohesive
   scenarios, acceptance criteria and dependencies here before execution.
   For changed image outputs assign the [visual validator](roles/visual-validator.md) and specify coverage,
   defects, verdict criteria and report path.
4. **Plan check — PLAN-CHECK.md**. Independently check coverage, sequence,
   dependencies, ownership and evidence. Verify each task can start in a fresh
   context with the cited material. Resolve and recheck blockers before execution.
5. **Execution**. Record a focused failing test or fixture before changing
   behavior. Implement the complete planned scope, including necessary
   tests and integration. The coordinator confirms that all parts are
   connected and the planned criteria are implemented before requesting the
   main checks. Beyond the required red run use an early probe only to
   resolve a specific uncertainty needed to proceed; record its purpose and
   result. Once the scope is implemented, request the planned focused and
   integration checks through the shared launcher. Associate failures with
   affected criteria or existing behavior and determine whether the cause is
   implementation, test or environment. Fix confirmed causes introduced
   by the feature within this workflow and rerun the affected checks. Route
   pre-existing defects according to the
   [pipeline selection rules](../../../AGENTS.md#select-a-gsd-pipeline).
6. **Verification — VERIFICATION.md or SUMMARY.md**. Review the complete
   diff against the criteria for incomplete integration, temporary or unused
   code and unresolved findings. Update the [IDEF map](../../../docs/architecture-map.md#closeout), affected architecture and numerical records and evidence,
   and run the applicable final gates on the resulting inputs. Record checks,
   outcomes, review findings, limitations and status for each criterion.
   Reference existing launcher receipts for checks, including early probes,
   so their available timing data can be inspected later. List final artifacts
   in the report.
