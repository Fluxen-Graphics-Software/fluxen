# GSD stages

Select a route from [AGENTS.md](../../AGENTS.md). The root adopts the
[coordinator role](../coordinator.md) and reads the route before research.
Use the current checkout by default and record its source state. When an
isolated checkout is selected, follow [Worktree](../skills/worktree/SKILL.md).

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
   cited files in fresh context. Use an independent reviewer for delegated
   or non-trivial work. Resolve blockers before implementation and show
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

A small inline General task may put the six headings in one `WORK.md`.
On resume, read the selected route, the latest accepted evidence, and the
task contract. Check required current work states in the handoff index,
confirm the source state, and resume from the first incomplete
stage. Revisit route and plan check when the scope changes. Apply the
[shared MotionForge gates](../agent-workflow.md) throughout.
