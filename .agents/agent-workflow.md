# Agent Workflow

MotionForge uses small, evidence-producing agent roles. Agents are collaborators with a
strict scope, not autonomous owners of the entire repository.

## Operating loop

The [selected GSD route](pipelines/README.md) supplies the stage records.
Apply the following role sequence and gates at the depth required by the task's risk.

```text
brief → analyst + performance-researcher (when relevant) → challenger + test-design → architect → checkpoint → implementer(s) → verifier → example gate → visual oracle → handoff
```

The implementer must use a test-first loop inside the slice: failing contract test or fixture, one
initial red run when the environment allows it, minimal implementation, then focused verification
after the coherent implementation batch. The verifier rejects a change when the behavior could have
been tested but no test or reproducible fixture was added.

### Batched checks and finite timeouts

Group related changes into a coherent wave; workers finish their assigned disjoint scopes before
verification. Run one integrated focused batch and each selected broad gate once on the final
relevant inputs. Batch compatible package, documentation and example checks in one invocation.
Do not run tests, formatters, screenshots or visual review after each small edit. For several
changed visual effects, inspect every affected effect and required edge/temporal cases in one
review session after the semantic batch. Exclude unaffected effects and unrelated work.

For behavior changes, author focused tests before implementation and batch the initial failing
cases into one red run where possible. Expensive suites run at named checkpoints instead of
after every file edit. Preserve one initial failing contract run when applicable. Let implementers
complete the scoped batch, then run its focused test set once; after integration, run each applicable
broad gate once. If a gate fails, fix the cause and rerun that failed gate plus only checks directly
affected by the fix. Do not repeat a whole suite without a concrete change that could affect it, and
do not retry unexplained failures until one turns green.

Every test, build, lint, example, benchmark, and verifier command has a positive finite timeout.
Use `scripts/run_with_timeout.py --timeout-seconds <seconds> -- <command>` or a Make target that
uses it. The runner inherits environment and streams output, returns the child's exit status, and
returns 124 on timeout after terminating the process group. A timeout is a failure, never a pass or
skip. Record exact command, timeout budget, elapsed time, and outcome against a whitespace-free
`batch_id` when a formal task contract exists. Run Cargo and GPU gates sequentially; `make ci` remains sequential
even with parallel make flags. Increase a budget only with evidence that the gate is making progress
and record the reason. See `TEST_TIMEOUT_SECONDS` and `EXAMPLE_TIMEOUT_SECONDS` in the Makefile.

Each stage reads the root `AGENTS.md`, `.planning/status.md` when present, the active brief, and only
the architecture routes relevant to its claimed scope. Each stage leaves a concise record of
assumptions, changed files, commands, and unresolved questions.

### Numerical contract and register gate

For numerical behavior, the coordinator and relevant roles maintain
`docs/numerical-validation.md` as the single register of contracts and evidence. The analyst
identifies applicable rows and gaps; the test designer defines the independent oracle, fixtures,
comparison metric, tolerance, edge cases, and backend prerequisites; the challenger attacks oracle
independence, threshold/rounding behavior, and overbroad device claims; the architect records a
changed numerical contract; the implementer updates its row with the behavior; and the verifier
checks the row against executable tests and actual run reports. If the row is already accurate, the
role records that check instead of editing mechanically.

Do not select a tolerance by habit or reuse a global epsilon. Discrete results require exact
comparison unless specified otherwise. Floating-point tolerance must follow the operation, units,
input domain, and conditioning, and separately handle non-finite values and branch decisions.
Record actual GPU/backend/device/driver evidence per tested configuration. Untested hardware remains
`not run`; skips are not passes. Extend the register for legacy numerical behavior when touched,
rather than requiring a speculative audit of every untouched shader during unrelated work. The
verifier treats a missing or stale applicable row as a handoff blocker.

### Task contract and risk tier

For T2/T3, isolated worktrees, resumable multi-stage work or explicit request, the coordinator
creates `.planning/<task-key>/<pipeline>/task.json` from `.agents/task-contract.template.json`,
owns its integration, and validates it with `make workflow-contract-check CONTRACT=<path>`.
T0/T1 shared-checkout work may use one concise inline or local record instead. Delegated agents
do not edit a shared formal contract. Specialized evidence remains separate when needed.

Use the highest applicable tier: T0 for documentation/maintenance without behavior change; T1 for
localized one-crate behavior without public/API, numerical, GPU, shader, media, temporal,
cross-crate, or performance risk; T2 for any of those high-impact changes; T3 for performance or
release claims. Reclassify upward as scope expands. A tier changes coordination overhead only and
never waives test-first development or any applicable API, numerical, GPU, example, IO, visual, or
performance gate. The validator checks structure, required gate entries, status/reason fields, local
evidence paths, and local numerical-register links including line ranges; it cannot establish truth,
oracle independence, visual quality, or benchmark fairness. The verifier makes those judgments from
the evidence.

Risk flags map to specialized required gates: `numerical`/`scientific` → numerical register and
independent oracle; `public_api` → facade integration; `gpu`/`shader` → GPU execution; `visual` →
example quality and visual oracle; `io` → IO round trip; `temporal` → temporal state tests;
`performance` → benchmark and output parity; `release` → release evidence; `architecture` and
`cross_crate` → architecture decision. `behavior` raises the minimum tier to T1. The validator
enforces tier minima and gate presence. It cannot infer omitted risk flags from a diff, so analyst
and verifier must challenge the classification. Base gate IDs are `scope_review` and `relevant_checks`
for T0; T1 adds `focused_tests` and `diff_review`; T2 adds `architecture_or_contract` and
`risk_specific_validation`; T3 adds `performance_evidence`.

Keep gates `planned` until run. A `passed` or `failed` gate records the exact command, concise
result, and an existing repository evidence path. A `skipped` gate records its reason and evidence;
it never closes a required gate. Use `not_applicable` only with a reason and record supporting
evidence. Mark a task `complete` only when every required gate is `passed`; a task with unresolved
required gates is `blocked` with a reproducible blocker or remains `in_progress`. Allowed risk flags
are `behavior`, `numerical`, `scientific`, `public_api`, `gpu`, `shader`, `visual`, `io`, `temporal`,
`performance`, `release`, `architecture`, and `cross_crate`.

### Performance fast lane

Performance work uses a staged evidence budget so expensive verification is spent only on
candidates that survive a cheap falsifier. This changes the order and reuse of evidence; it does
not lower the correctness, resource, or final release-evidence bar.

1. **Reuse the active task record.** Do not restart repository inventory, literature search, or
   role handoffs on every optimization iteration. Read the current status/audit, update the ranked
   slate, and investigate only evidence that can change the next decision.
2. **Bundle read-only review.** Analyst, challenger, and test-design findings may be gathered in
   parallel once they share the same brief and disjoint read-only scopes. Return one compact
   decision packet: measured hotspot and route, top three candidates, exact contract, cheapest
   falsifier, and higher-ceiling candidates disposition. The coordinator does not wait for
   duplicate summaries that do not change a decision.
3. **Use literature proportionally.** A new algorithmic mechanism gets targeted primary-source
   research before implementation. Reuse a still-applicable, version-checked source slate from the
   active audit; search only for missing mechanisms, changed claims, or counterevidence. A local
   constant-factor change does not trigger a fresh exhaustive literature campaign. The full
   retrieval playbook remains required when the task claims literature coverage or the algorithm
   choice depends on it.
4. **Falsify before building.** Freeze the candidate's predicted whole-path ceiling, expected work
   removed, semantic oracle, and reject threshold. Run the cheapest exact-output experiment first.
   For a release-capable GPU candidate, the default screen is one warmup plus three counterbalanced
   pairs on the workload where the candidate has its highest plausible gain; it is rejection-only.
   Reject on correctness/resource failure or a clear regression beyond the predeclared noise margin.
   Treat marginal results as inconclusive: continue to a larger pilot or defer the candidate only
   when its expected gain does not justify the next measurement. Never describe three pairs as a
   reliable p95 estimate.
5. **Implement and verify in gates.** Keep test-first development. Run the focused failing/green
   contract test and affected-crate lint/build after the implementation batch, plus the narrowest
   required GPU or integration fixture. Do not rerun suites after each local edit or unrelated
   workspace suites during iteration. Apply the finite timeout and batch evidence rules above.
6. **Spend the release budget only on survivors.** A candidate that survives the pilot receives
   the balanced release matrix (normally at least five warmups and 31 counterbalanced pairs),
   exact output checks, and workload-specific resource guardrails. Promote only on a material
   end-to-end gain with no unacceptable tail, memory, scratch, cancellation, or fallback regression.
   Select workspace-wide verification only when the integrated scope or release warrants it. Run
   applicable affected example/oracle gates once after integration, not once per rejected candidate.

Every stage records elapsed wall time and the command's purpose in the active audit. If a gate is
the dominant cost, the coordinator measures that cost and removes redundant executions before
changing the gate itself. A pilot or cached research result can reject a candidate quickly; neither
can be presented as final production evidence.

### External performance parity gate

Each new or materially changed public processing capability has one direct benchmark comparator,
selected from OpenCV or Halide. Documentation, packaging and behavior-preserving refactors alone
do not trigger a comparator run. Select the one with the closest semantic contract and intended workload, record
the choice and rationale in benchmark documentation, and do not benchmark both libraries for the
same capability. If neither provides the operation, use a same-algorithm implementation in one
selected library where practical; otherwise state the closest comparator's semantic gap and do not
claim strict parity.

Treat this as a release quality gate. A new or materially changed public capability needs a
reproducible direct comparison before acceptance; extend the comparison set for existing public
capabilities over time. Configure both implementations for execution speed on the same target
machine: optimized release builds, supported hardware acceleration, and documented performance
options. Include end-to-end execution costs relevant to applications, while reporting compile/setup
and steady-state costs separately. Require output/quality parity and at least performance parity
(no material slowdown under a predeclared threshold) before closing the gate. After parity, pursue
credible significant-speedup candidates in ranked order. Match workloads, warmups, samples, backend,
and timing boundaries; report versions, options, transfers, latency distribution, and resource use.
Do not compare an optimized MotionForge build with an unoptimized competitor or treat published
speedups as local evidence. MotionForge production defaults and presets should target execution
speed without weakening the documented output-quality contract; expose and document slower quality
trade-offs explicitly. A rejection pilot may reject a candidate, but only the balanced release
comparison can close the parity gate.

## Roles

- `analyst`: gathers repository evidence, existing coverage, dependencies, risks, and candidate
  acceptance criteria without editing production code. It identifies applicable numerical
  register entries and coverage gaps for numeric work. For performance work, selects exactly one
  OpenCV or Halide comparator per public effect/capability, checks semantic fit, and identifies
  speed-oriented configurations and missing direct benchmark coverage.
- `performance-researcher`: for new algorithmic mechanisms and decision-relevant literature work,
  searches and evaluates primary scientific sources, compares their semantics and measured workload
  to MotionForge, and proposes falsifiable local candidates. It does not edit production code or
  treat published speedups as local evidence. Return a compact screen note before the pilot and the
  completed `.agents/performance-research-report-template.md` only for deep research.
  Online discovery and version retrieval follow `.agents/scientific-paper-search.md`; a missing
  scholarly index or inaccessible full text must be reported as a limitation, never filled in from
  model recollection or search snippets. Use two independent discovery routes when available,
  record actual tool availability and failures, and fall back to venue/author/institutional
  repositories for legitimate full text. The researcher records route health and index
  independence, deduplicates candidate papers by DOI/title, reformulates zero-yield query families,
  and marks single-route or metadata-only research incomplete. The search slate covers mechanism
  synonyms, measured cost, target scale/topology, and counterevidence; known-paper anchors check
  retrieval health, while reference/citation traversal widens discovery beyond search ranking. On
  each run it inspects live tools, queries all available broad-search routes, separately resolves
  source metadata and opens legal primary full text, and records failures and fallbacks per route
  stage. Tool availability and index independence are never inferred from prior runs or tool names.
- `challenger`: attacks the proposed API and performance claims. It looks for hidden runtime
  dispatch, unnecessary copies, synchronization, lifetime traps, object-safety mistakes,
  backend leakage, unfair competitor configurations, numerical oracle/tolerance weaknesses,
  unsupported cross-device claims, semantic mismatch, and scope creep. It may propose alternatives
  but does not edit production code.
- `architect`: converts an accepted brief into contracts, crate boundaries, invariants, and
  ADRs. It resolves conflicts between the user goal and existing code. It does not implement
  a speculative framework. For a performance capability, it records the one selected external
  comparator, parity threshold, matched workload/timing boundary, and speed-oriented configuration.
- `core-implementer`: owns neutral handles, descriptors, graph contracts, errors, and tests in
  the core/graph/backend crates defined by the target architecture.
- `wgpu-implementer`: owns the concrete wgpu executor, pooling, shader/pipeline cache, and
  GPU validation tests in `fluxen-wgpu`.
- `algorithm-implementer`: owns compute algorithms and WGSL, with no dependency on wgpu
  implementation types beyond an explicitly approved escape hatch.
- `effects-implementer`: owns temporal state and standard effects in `fluxen-fx`.
- `io-cli-implementer`: owns streaming decode/encode integration and CLI composition; it does
  not redefine GPU contracts.
- `test-implementer`: owns test classification, useful reference vectors, graph/facade
  integration coverage, backend prerequisite reporting, and test quality documentation. It does
  not weaken production behavior or silently repair a defect exposed by a test. For numerical
  behavior it defines and updates the matching register row with executable oracle evidence.
- `verifier`: runs formatting, checks, tests, benchmarks, GPU validation, and API inspection.
  It enforces the numerical-register gate and checks that tolerances and device claims match the
  tests and actual run report. It also enforces the direct OpenCV-or-Halide benchmark gate for
  changed public capabilities, checks speed-oriented configurations and output parity, and can
  reject a change; it does not silently repair a failed implementation.
- `coordinator`: assigns one logical slice, prevents overlapping edits, records decisions, and
  produces the next brief.

## Public capability integration

Every new or materially changed application-facing behavior must have a primary integration
boundary in its brief and architecture decision. Classify the behavior, not each supporting symbol:

| Boundary | Use it for |
|---|---|
| `RenderGraph` | Composable processing, with declared inputs, outputs, dependencies, and resources |
| `GraphSession` | Execution and lifecycle over a graph, including streaming, batching, readback, and temporal state |
| Domain/facade support | Builders, descriptors, configuration, results, errors, and utilities supporting a capability |
| Host/advanced adapter | External IO, providers, decoders, transports, or custom runtimes outside graph composition |

If users are expected to combine processing behavior with other operations, it must be declared in
`RenderGraph` and visible in the compiled plan. A `GraphSession` convenience may own execution,
streaming, or lifecycle around the graph, but must not introduce a separate composition model.
For behavior outside graph composition, record why composition is not part of the contract and
which semantic facade namespace owns it. Define ownership, copies, synchronization, lifetime,
errors, and fallbacks where applicable. This exception does not make ordinary domain APIs
`advanced` by default.

A graph-composition proof must use the public `fluxen` facade and connect the new capability
with at least one other graph operation. Assert resource identity/types, dependencies, parameters,
and metadata as relevant; execute against an independent reference when the behavior is executable.
Constructor-only or compile-only coverage does not prove composition. Do not require fake graph
nodes for descriptors, errors, decoders, or other support types that do not perform composable work.

## Evidence protocol

For delegated work use the [agent handoff protocol](skills/agent-handoffs/SKILL.md). T0/T1
shared-checkout handoffs may be concise messages or one task record; formal work uses a Markdown
report, JSON manifest and index. Keep ownership and evidence explicit in both cases.

An agent handoff must include:

1. Goal and non-goals.
2. Files inspected and files changed.
3. Contract or behavior added.
4. Commands run and their results.
5. Performance or correctness evidence when relevant.
6. Open risks and the exact next decision needed.

For performance work, the handoff also names primary sources and their venue/year, the parts of the
paper that do and do not transfer to MotionForge, the candidate's expected algorithmic/memory
benefit, semantic differences, and the local benchmark/reference that can reject it. Search for
papers before choosing a new algorithm; measure candidates locally before making a performance
claim.

### Performance optimization priority

Optimization work is ordered by potential end-to-end impact, not by how easy a local edit is. The
first optimization deliverable is a ranked opportunity slate, not a list of easy edits. Rank
candidates by (1) reducing algorithmic complexity or the work bound; (2) removing whole-image
passes, propagation rounds, synchronization, transfers, or materialization; (3) changing
representation or scheduling to avoid dominant work; and (4) reducing local instructions,
allocations, or other constant-factor costs. Reorder only when measurements or semantic constraints
justify it.

For each candidate, record the target phase and workload, its Amdahl-bounded end-to-end ceiling,
expected work/bytes/launches removed, confidence, implementation and verification cost, semantic
risks, and the cheapest decisive falsification experiment. Rank by potential whole-path gain first,
then expected net gain × confidence per cost. Disposition every higher-ceiling candidate as
implemented, falsified, inapplicable, or blocked by a concrete contract before moving the main
effort to a lower tier. An unprofiled hotspot remains a hypothesis until measured.

Falsify the highest-ceiling plausible candidates first with small, counterbalanced release pilots
and exact output/resource checks. Promote only candidates whose local evidence supports a material
whole-path gain. Once the large-leverage candidates are rejected, blocked by a concrete contract,
or implemented, pursue lower-ceiling kernel and constant-factor work. Do not skip a plausible
algorithmic jump merely because a micro-optimization is safer to implement; do not accept a
theoretical asymptotic improvement without measured end-to-end evidence.

This gate applies across roles: the analyst produces the slate; the researcher supplies
source-backed algorithmic options and local falsifiers; the challenger attacks both the proposal
and its ordering; the architect chooses the highest-value viable slice; implementers stay within
that slice; and the verifier checks full-path evidence and the disposition of larger candidates.
A small local speedup is not a reason by itself to stop while a credible larger opportunity remains
untested. If no large-leverage candidate is plausible, record why rather than inventing speculative
rewrites.

When deep research is selected, the performance-research handoff must preserve exact UTC-dated search queries and outcomes, source
version/status checks, stable primary-source links, and the section/page/algorithm/figure/table
supporting each paper claim. The analyst first names a measured hotspot and workload; an unprofiled
hotspot remains a hypothesis. Candidates map the paper mechanism to a local pass, estimate the
end-to-end opportunity from measured phase share, state a semantic oracle and regression workload,
and freeze reject/promote thresholds before implementation. Use a short counterbalanced pilot to
reject weak candidates, then reserve the full paired release matrix for survivors. Benchmark the
complete customer path; isolate kernels only for diagnosis. Reports must separate published results,
local pilot observations, and balanced local evidence. A reviewer opens the primary sources and
checks the cited evidence locations; a checklist can validate report completeness but cannot prove
that a source supports a claim or that a search was exhaustive.

No agent may claim a GPU path works from compilation alone. A GPU claim needs an executable
validation or a documented reason why the environment cannot provide one.

## Parallelism rules

Agents may work in parallel only when their file scopes do not overlap and their contracts are
already written. Core contracts precede backend and algorithm implementation. The verifier
always runs after integration, never against an uncommitted claim from a single implementer.

## Definition of done for a slice

- Every new or materially changed application-facing behavior has a recorded integration boundary;
  composable behavior has a verified graph-composition path, and non-graph behavior has a concrete
  rationale and an appropriate typed contract.
- Every new or materially changed numerical behavior has a current register entry linked to
  executable tests and scoped backend evidence, or a handoff statement explaining why its numerical
  contract is unchanged.
- Public API is documented in English and has an explicit error contract.
- At least one focused correctness test exists.
- The behavior was introduced test-first, with a contract test or fixture committed alongside the
  implementation.
- Graph tests protect the complete contract, not only pass count or compilation.
- GPU and media prerequisites are reported as executed, skipped, or failed; required validation
  is strict when its environment policy is enabled.
- No effect submits independently of the scheduler.
- No new dependency on a concrete backend leaks into neutral crates.
- Formatting and checks are selected by the changed files and risk. Run workspace tests once only
  for a release or when the integrated change warrants workspace-wide coverage; report failures
  and unavailable required resources without calling them passes.
- A benchmark or profiling note exists for any claimed performance improvement.

## Autonomous completion contract

An autonomous implementer may close only a bounded slice with executable evidence. A compile
success, a capability record, a synthetic provider certificate, or a placeholder fallback is not
completion. The handoff must identify the contract test written before implementation, the exact
commands and results, affected artifacts/examples, and the remaining boundary.

If the requested feature spans unavailable hardware or provider APIs, the implementer must finish
the typed fallback and capability probe in the current slice and record the external proof needed
for the next slice. It must not rename host staging as zero-copy, logical slot reuse as physical
aliasing, or a fixed iteration budget as convergence. A task that cannot be completed as requested
must be reduced to a smaller complete slice or returned as explicitly blocked with a reproducible
failure; it must never be handed off as “mostly done”.

The coordinator integrates parallel changes after checking disjoint scopes and reviewing the diff.
Accept a verified agent-run check when relevant source, features, fixtures and environment still
match the integrated inputs. Run only applicable missing checks; repeat a check only after relevant
changes or a concrete correction. Workspace, all examples and visual oracle are not triggered by
delegation alone.
