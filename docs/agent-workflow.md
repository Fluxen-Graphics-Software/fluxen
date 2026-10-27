# Agent Workflow

MotionForge uses small, evidence-producing agent roles. Agents are collaborators with a
strict scope, not autonomous owners of the entire repository.

## Operating loop

```text
brief → analyst → challenger + test-design → architect → checkpoint → implementer(s) → verifier → example gate → visual oracle → handoff
```

The implementer must use a test-first loop inside the slice: failing contract test or fixture,
minimal implementation, focused verification, then broader verification. The verifier rejects a
change when the behavior could have been tested but no test or reproducible fixture was added.

Each stage reads the root `AGENTS.md`, `docs/status.md`, the active brief, and only the
architecture routes relevant to its claimed scope. Each stage leaves a concise record of
assumptions, changed files, commands, and unresolved questions.

## Roles

- `analyst`: gathers repository evidence, existing coverage, dependencies, risks, and candidate
  acceptance criteria without editing production code.
- `challenger`: attacks the proposed API and performance claims. It looks for hidden runtime
  dispatch, unnecessary copies, synchronization, lifetime traps, object-safety mistakes,
  backend leakage, and scope creep. It may propose alternatives but does not edit production
  code.
- `architect`: converts an accepted brief into contracts, crate boundaries, invariants, and
  ADRs. It resolves conflicts between the user goal and existing code. It does not implement
  a speculative framework.
- `core-implementer`: owns neutral handles, descriptors, graph contracts, errors, and tests in
  the core/graph/backend crates defined by the target architecture.
- `wgpu-implementer`: owns the concrete wgpu executor, pooling, shader/pipeline cache, and
  GPU validation tests in `motionforge-wgpu`.
- `algorithm-implementer`: owns compute algorithms and WGSL, with no dependency on wgpu
  implementation types beyond an explicitly approved escape hatch.
- `effects-implementer`: owns temporal state and standard effects in `motionforge-fx`.
- `io-cli-implementer`: owns streaming decode/encode integration and CLI composition; it does
  not redefine GPU contracts.
- `test-implementer`: owns test classification, useful reference vectors, graph/facade
  integration coverage, backend prerequisite reporting, and test quality documentation. It does
  not weaken production behavior or silently repair a defect exposed by a test.
- `verifier`: runs formatting, checks, tests, benchmarks, GPU validation, and API inspection.
  It can reject a change; it does not silently repair a failed implementation.
- `coordinator`: assigns one logical slice, prevents overlapping edits, records decisions, and
  produces the next brief.

## Evidence protocol

An agent handoff must include:

1. Goal and non-goals.
2. Files inspected and files changed.
3. Contract or behavior added.
4. Commands run and their results.
5. Performance or correctness evidence when relevant.
6. Open risks and the exact next decision needed.

No agent may claim a GPU path works from compilation alone. A GPU claim needs an executable
validation or a documented reason why the environment cannot provide one.

## Parallelism rules

Agents may work in parallel only when their file scopes do not overlap and their contracts are
already written. Core contracts precede backend and algorithm implementation. The verifier
always runs after integration, never against an uncommitted claim from a single implementer.

## Definition of done for a slice

- Public API is documented in English and has an explicit error contract.
- At least one focused correctness test exists.
- The behavior was introduced test-first, with a contract test or fixture committed alongside the
  implementation.
- Graph tests protect the complete contract, not only pass count or compilation.
- GPU and media prerequisites are reported as executed, skipped, or failed; required validation
  is strict when its environment policy is enabled.
- No effect submits independently of the scheduler.
- No new dependency on a concrete backend leaks into neutral crates.
- `cargo fmt --check` and `cargo test --workspace` pass, or the failure is recorded.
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

The coordinator integrates parallel changes only after checking disjoint scopes, reviewing the
diff, rerunning focused tests, and repeating the workspace, examples, and visual-oracle gates.
