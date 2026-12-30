# GSD stages

Select the [route](../../AGENTS.md#select-a-gsd-pipeline), read its workflow,
local coordinator and [session procedure](../coordination.md). Use a concise
inline plan or WORK.md for bounded solo T0/T1 work. Formal work includes
T2/T3, every delegation, isolated or resumable work and explicit requests.
Read the [shared coordinator contract](../coordinator.md), [delivery policy](../delivery-policy.md)
and [worktree skill](../skills/worktree/SKILL.md) for isolation.

## Dispatch

Resolve only roles in the active route's `roles/` directory using its `models.json`.
Supply the role file, scope, source state, exact input and output paths, acceptance IDs,
ownership, required evidence and accepted prerequisite states. Use disjoint writes.
Delegates do not spawn agents or choose a route. The root integrates decisions.
Shared Fluxen instructions supplement the local assignment. Include the relevant ones.

| Responsibility | Shared instructions |
| --- | --- |
| Investigation and plan challenge | [Analyst](../analyst.md), [challenger](../challenger.md), [architect](../architect.md) |
| Regression and fixture design | [Test implementer](../test-implementer.md) |
| Implementation by ownership | [Core](../core-implementer.md), [algorithms](../algorithm-implementer.md), [effects](../effects-implementer.md), [GPU](../wgpu-implementer.md), [IO and CLI](../io-cli-implementer.md) |
| Performance and scientific work | [Research](../performance-researcher.md), [literature](../scientific-paper-search.md), [profiler](../profiler.md) |
| Review and validation | [Review](../skills/implementation-review/SKILL.md), [verifier](../verifier.md), [visual oracle](../skills/motionforge-visual-oracle/SKILL.md) |

Keep test ownership separate where required. Assign plan challenge and
architecture decisions under the matching investigation or review role.
For T2/T3 keep independent plan and final review, plus all applicable
[Fluxen gates](../agent-workflow.md). Combine compatible read-only missions.
At intake, use the [IDEF index](../../idef/index.json) and trace affected contracts through [architecture](../../docs/architecture.md)
and the [numerical register](../../docs/numerical-validation.md). At closeout
follow the [map update procedure](../../docs/architecture-map.md#closeout).
Include contract and caller changes with source and test paths in handoffs.

## Stage records

Use `.planning/<task-key>/<pipeline>/` in the original checkout. Use the
ticket ID or a stable kebab-case label for the task key. The coordinator owns
stage transitions, `task.json`, and `INDEX.json`; delegates apply the
assigned route and role. Record every transfer using the
[handoff protocol](../skills/agent-handoffs/SKILL.md). Use a distinct contract ID for
each route when one task key contains multiple routes.

1. **Intake — CONTEXT.md.** Record the outcome, checkout and source state,
   scope, constraints, ticket context when supplied, and open questions.
   Classify the risk, create and validate `task.json`, and identify the
   roles and capabilities needed for the route. Record delegated settings
   with [agent models](../skills/agent-models/SKILL.md).
2. **Research — RESEARCH.md.** Inspect current code and evidence, establish
   the relevant contract, and record source locations, uncertainties, and
   the route's required investigation and test design.
3. **Plan — PLAN.md.** Write observable criteria, ordered steps, inputs,
   dependencies, file ownership, acceptance commands with finite timeouts,
   and expected evidence. Include architecture, numerical, GPU, example,
   visual, IO, temporal, and performance gates as applicable.
4. **Plan check — PLAN-CHECK.md.** Check goal coverage, ordering,
   prerequisites, ownership, and whether each assignment can run from the
   cited files in fresh context. Use an independent reviewer for T2/T3 or other risk-sensitive work, or when requested. Resolve blockers before implementation and show
   the user the planned change and gates when required by the root policy.
5. **Execution.** Follow the checked plan. Record exact commands and
   results, capture the initial failing test for a behavior change, and
   accept delegated evidence before starting dependent work. Each assignment
   names the accepted work IDs, expected states, and artifact paths needed
   to start. Use fresh assignments for follow-up reviews and retries.
6. **Verification — VERIFICATION.md.** Run applicable gates, check the
   integrated change and evidence, and record outcomes, limitations,
   artifacts, and completion state. Verify the handoff index when present
   and validate the task contract before closure.

A lightweight task may put its record in one `WORK.md` or keep it inline. On formal
resume, read the selected route, latest accepted evidence and task contract. Check required
current work states in the handoff index, confirm the source state, and resume from the first
incomplete stage. Revisit route and plan check when the scope changes. Apply the
[shared MotionForge gates](../agent-workflow.md) throughout.
