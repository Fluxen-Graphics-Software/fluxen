# Fluxen agent map

This repository is a Rust workspace for backend-agnostic temporal GPU image processing.

Before changing code, inspect the relevant code and tests. For cross-crate, backend,
public API or architectural work, read `docs/architecture.md`; read `.planning/status.md`
when the task depends on the active slice. Read role and workflow files only when their
roles or risk-specific procedures are actually needed.

Because the `.planning/` status file is local-only, it may not exist in a fresh checkout. In that case, use the
roadmap and repository state for current work, and follow the delivery rules in this file and the
relevant `.agents/` role.

Use targeted search with `rg` and file discovery with `fd`; inspect structure with `tree`.
Keep changes small and aligned with the active slice. Neutral crates must not depend on a
concrete GPU backend. Effects must not submit GPU work independently of the executor.

## Select a GSD pipeline

Read the selected workflow and its local coordinator before research.
Choose by outcome, independently of a ticket number. Use the current checkout
unless the user selects isolation. Apply the [common stages](.agents/pipelines/README.md)
and [session coordination](.agents/coordination.md). Choose Fast, Standard or Deep
at intake. Keep low-risk solo T0/T1 work concise. Never waive a route's required
independence, regression or evidence because the task is small.

| Outcome | Route |
| --- | --- |
| Restore expected behavior, including a performance regression | [Bug fix](.agents/pipelines/bugfix/workflow.md) |
| Improve speed, memory use, or throughput while preserving behavior | [Optimization](.agents/pipelines/optimization/workflow.md) |
| Add or intentionally change behavior | [Feature](.agents/pipelines/feature/workflow.md) |
| Investigate, document, maintain, or refactor while preserving behavior | [General](.agents/pipelines/general/workflow.md) |

Keep the primary outcome through completion. Fix failures introduced by a
feature within that feature. Investigate uncertain origins first. Route a
pre-existing prerequisite defect through bugfix and resume the feature after
verification. Split other independent outcomes in dependency order. Record
the evidence, reason and dependency for each transition. Keep unrelated
defects separate. Continue authorized work while resolving scope questions.

The running root owns one route at a time, dispatch, integration and reporting.
Read the active `roles/coordinator.md` and `models.json` in that route.
Dispatch required independent roles automatically when the host permits.
Delegates follow the local role with the assigned Fluxen specialist contract.
They never reroute, spawn agents, advance stages or publish changes. For every
transfer use a Markdown report and `handoff.json`. The root validates and indexes
it before dependent work. Keep route records under
`.planning/<task-key>/<pipeline>/` in the original checkout.

Each independent session coordinator uses `python3 -B scripts/agent_coord.py sync TASK`
at intake, resume, before editing or launching and at handoff. Claim exact paths,
inspect conflicts and use one local launch owner across checkouts. Follow the
[check procedure](.agents/coordination.md#launching-checks). At closeout review
the integrated diff and status, refresh affected architecture and numerical
records, report verified results and limitations, then finish the session.

## IDEF architecture map

At planning time use the most specific lookup in the [IDEF index](idef/index.json).
Follow the relevant systems, processes, contracts and their callers. Confirm the
actual boundary in source and tests. During work record changes in ownership,
inputs, outputs, ordering and failures with source and test paths in handoffs.
At [closeout](docs/architecture-map.md#closeout) reconcile those notes with the
integrated diff. Update affected records, add newly discovered durable boundaries
and check their callers. Leave unrelated records alone. Run `make architecture-check`
for map or mapped contract changes. Use the [outgoing revision gate](docs/architecture-map.md#outgoing-revisions)
before pushing.

Use the [environment guide](AI-ENVIRONMENT.md) to check host capabilities.
Select [test tiers](.agents/test-tiers.md) by impact. Use the
[test recovery registry](.agents/test-revival.md) for multi-module test restoration,
the [boundary audit](.agents/boundary-audit.md) for dependencies and product identity,
and [paired replay](.agents/pipelines/optimization/replay.md) for scientific measurement regressions.
Run `make ci-wiring` after changing the launcher recipes, roles or skill links.

## Repository skills

| Skill | Read it |
| --- | --- |
| [Agent handoffs](.agents/skills/agent-handoffs/SKILL.md) | Before assigning, returning, accepting, or resuming delegated work |
| [Agent models](.agents/skills/agent-models/SKILL.md) | Before choosing dispatch settings or resuming with different agent capabilities |
| [Worktree](.agents/skills/worktree/SKILL.md) | When the task uses an isolated checkout |
| [Sapling operations](.agents/skills/sapling-operations/SKILL.md) | Before authorized history, bookmark, or checkout mutations |
| [MotionForge checks](.agents/skills/motionforge-checks/SKILL.md) | When selecting or running project gates |
| [Implementation review](.agents/skills/implementation-review/SKILL.md) | For independent post-change review |
| [Issue evidence](.agents/skills/issue-evidence/SKILL.md) | When reproducing a defect from an issue, QA report, or CI output |
| [Interactive validation](.agents/skills/interactive-validation/SKILL.md) | When verifying or diagnosing CLI, TUI, or preview interactions |
| [Rust policy](.agents/skills/rust-policy/SKILL.md) | Rust, shader, ABI, platform, packaging and public documentation changes |
| [External services](.agents/skills/external-services/SKILL.md) | Authenticated issue, CI, service or account evidence |
| [Visual oracle](.agents/skills/motionforge-visual-oracle/SKILL.md) | After semantic checks for every affected visual effect |
| [Branding policy](.agents/skills/branding-policy/SKILL.md) | Product identity, package metadata and distribution assets |
| [Build system](.agents/skills/build-system/SKILL.md) | Cargo, Make, platform builds, Nix and packaging |
| [Code safety](.agents/skills/code-safety/SKILL.md) | Resource ownership, threading, persistence, logging and failure handling |
| [Python compatibility](.agents/skills/python-compatibility/SKILL.md) | Python tools, serialized plans, evidence and migration |
| [Fluxen launch](.agents/skills/fluxen-launch/SKILL.md) | Launching the local CLI, TUI or preview |
| [macOS UI troubleshooting](.agents/skills/macos-ui-troubleshoot/SKILL.md) | Native automation, window, focus or permissions failures |
| [Rust documentation](.agents/skills/rust-docs/SKILL.md) | Writing or reviewing Rust and Markdown documentation |

## Documentation ownership

- Keep reusable agent workflow and role instructions in `.agents/`; these files are versioned and shared with the repository.
- Keep stable project documentation in `docs/`: user-facing API and usage contracts, architecture,
  supported behavior, developer guidance, and a current roadmap.
- Keep AI/agent working material in ignored `.planning/`: briefs, temporary plans, status logs, audit
  trails, research notes, raw benchmark output, and handoff reports. Never add temporary reports to
  `docs/` or link stable documentation to a file under `.planning/`.
- Check relevant stable docs when the change may affect them. Update stale behavior or contract
  claims with code and verification evidence; revisit only when later changes affect those claims.

## Public crate boundary

`fluxen` is the only public MotionForge library crate. `fluxen-core`,
`fluxen-algorithms`, `fluxen-fx`, `fluxen-gpu`, `fluxen-wgpu`, and
`fluxen-io` are implementation crates behind that facade. Application-facing crates such as
`fluxen-cli`, examples, integration fixtures, and documentation snippets must depend on and
import MotionForge APIs only from `fluxen` (apart from unrelated third-party dependencies
such as `clap`).

The facade may re-export implementation types with `pub use`, including namespaced advanced
surfaces such as `fluxen::graph` and `fluxen::wgpu`. Moving an implementation to a
different internal crate must not require changing application imports. Add or update a public
facade test when exposing a new application-facing capability. Do not add direct internal-crate
dependencies to consumers to avoid a re-export.

## Mandatory Fluxen Studio boundary

Every computational capability of Fluxen Studio belongs in the library and
must be independently usable through the public `fluxen` crate. This covers
all CPU and GPU implementations, shaders, media processing, image and color
operations, compositing, tracking, camera solving, 3D geometry, projection,
depth, rendering, animation evaluation and temporal sampling. The rule applies
to every node, tool, preview, export, CLI path, extension and fallback.

Before Studio implementation, identify the public contract and a standalone
consumer test. If the contract is missing, implement and verify it here first.
Provide the public symbol, feature set, tested source identity and evidence to
the Studio coordinator. No private crate dependency, duplicated implementation,
temporary app fallback or generic shader wrapper around Studio-owned math
qualifies. Test-only independent references are allowed.

Studio owns editing, project persistence, graph authoring, node bindings,
interaction, scheduling, presentation and host policy. Keep these outside
the library. Migrate every existing Studio-only computation to the facade,
verify downstream parity and remove the duplicate before extending it.
Integration, acceptance and release require matching library and Studio
evidence for every capability. This rule overrides earlier assignments.

### Explicit Studio graph inputs

Specify each operation's input types, roles, units, cardinality, optional
defaults and invalidation before implementing its Studio binding. A consumer
must obtain every required dependency through visible, persisted, typed
connections. Selection, a Viewer, cached output and a previous run cannot
supply a missing input. Publish derived data only against its connected
source and revision. Reject missing or stale dependencies at the affected
node and socket before starting work. Keep unrelated branches usable.

Treat interchangeable inputs as a collection. Provide one wide, labeled,
additive inlet for individual producers and compatible collections, with
visible counts, source inspection and per-source removal. Keep distinct
roles such as foreground/background or named corners on separate ports.
Specify order, duplicate handling, limits and compatibility in the public
operation contract. Keep port presentation and undoable wiring in Studio.

Require a connected example and downstream tests for insertion, an unrelated
Viewer, disconnection, undo and reopening. Test mixed individual and batch
sources, duplicate rejection, limits and independent removal for collections.
An explicit draft can be saved. Automatic insertion must connect as advertised
or leave the graph intact and explain how to connect it.

### Required compute parity check

For every new, changed or migrated computation, keep a reproducible fixture
that runs both a standalone public `fluxen` call and the actual Studio binding
on the same inputs. Match parameters, defaults, units, channel and color
conventions, frame times, execution features and source revisions. Exercise
each applicable path, including Viewer, Write and headless execution. Compare
at the same processing stage, before display mapping or file quantization,
and check any explicit conversion separately.

Assert matching values, metadata, temporal behavior and failure semantics.
Compare discrete results exactly. Justify any floating-point tolerance per
operation in Fluxen's numerical validation register. Retain an independent
reference for numerical correctness. Record the public symbol, Studio call
site, fixture, commands and results in the handoff. A missing library path,
an untested binding, a Studio-only implementation or an unexplained mismatch
blocks integration, acceptance and release. Fix shared behavior in Fluxen
and adapter errors in Studio, then rerun the affected parity checks.

## Test-first quality gate

Every behavior change follows test-first development:

1. Add or update a focused failing test, acceptance test, or reproducible fixture before editing
   production implementation.
2. Run that test and record the failure when the environment allows it.
3. Implement the smallest change that makes the test pass.
4. Run the focused test batch once after the coherent implementation batch. Select broader gates
   only when justified by affected behavior, cross-crate integration, release, or explicit user
   request. Run each selected gate at most once on the final integrated inputs. After failure,
   correct the cause and rerun only the failed gate and directly affected checks.

### Batch changes and checks

Group related edits in a coherent task or wave. Agents complete their disjoint file scopes before
the coordinator integrates them; review the combined diff and run each selected check once on the
integrated inputs. Do not run tests, formatting, examples, screenshots or visual review after each
file or small edit. Do not enlarge a batch with unrelated work merely to make it bigger.

For a behavior change, prepare the focused contract tests or fixture first and record an initial
red run when feasible. Batch related test cases into that run, implement the coherent change, then
run the focused green batch once. Preserve early cheap falsifiers for risky or performance-sensitive
candidates. After a failure or visual correction, rerun only the failed and directly affected checks;
a timeout is a failure. Scope each batch so a failure can still be diagnosed and rolled back.

For multiple changed visual effects, prepare their fixtures first, run the applicable semantic
checks as one final batch where tooling permits, then inspect each affected effect and its required
edge/temporal cases in one visual-review session. Do not repeat visual review per edit. Unchanged
visual behavior does not trigger screenshots, the visual oracle or `make examples-quality`.
An effect is affected if its output may change through shared shaders, backend, color conversion,
IO or other dependencies, even when its own source files are unchanged. Select representative
semantic and visual coverage for the actual dependency impact.

### Select checks by impact

- **Documentation, comments, or agent rules only:** check touched text, links, package inclusion,
  and changed code examples as applicable. Run rustdoc for affected packages when Rust docs
  change. Do not run workspace tests, GPU/IO suites, benchmarks, visual oracle or all examples.
- **Localized behavior:** run a focused failing/passing contract or fixture and relevant format or
  package-level lint. Do not default to the full workspace suite. Editing documentation in several
  crates alone does not constitute cross-crate behavioral risk.
- **Public, cross-crate, FFI, GPU, IO, numerical or temporal behavior:** additionally run the
  narrow facade, boundary, independent reference, round-trip, resource or state tests for the
  actual risk. Inspect changed visual output and run its semantic example checks. Preserve the
  numerical register and mandatory-resource policy where applicable.
- **Wide integration or release:** select broad workspace, lint, example and release gates once
  after integration when the changed surface or release contract warrants them. Performance
  claims require their existing parity and balanced measurement evidence.

Choose affected checks by reasoning from the diff and actual behavior: trace changed code paths,
callers, data and control flow, shared resources, configuration, fixtures and integration boundaries.
Use the bounded selector in the [checks skill](.agents/skills/motionforge-checks/SKILL.md) when
helpful for Cargo package candidates. Its graph neither determines semantic impact nor proves test
coverage; add affected checks it misses and omit graph candidates only with concrete reasoning.
Mark uncertain impact as a hypothesis and expand the targeted check when evidence requires it.

Before an expensive check, verify its required feature flags, GPU policy, SDK and native tools.
An agent's completed check counts if the coordinator verifies the command, result, source state,
features, fixtures and environment still match the integrated task. Do not rerun just because an
agent ran it. Do not invent tests for prose-only edits. Report a required unavailable check as a
limitation, never as passed. If a change after a check affects its inputs, rerun that check once.

Every test, build, lint, example, benchmark, and verifier command must have a finite wall-clock
timeout. Use `scripts/run_with_timeout.py --timeout-seconds <seconds> -- <command>` or a Make target
that invokes it. A timeout is a failed gate (exit 124), never a pass or environmental skip. Stop the
timed-out process group and preserve the exact command, timeout, elapsed time, and outcome in task
evidence. Run Cargo/GPU gates sequentially to avoid lock and device contention; the `ci` Make target
enforces this ordering. When a formal task contract exists, gate entries declare a whitespace-free `batch_id` and a
positive finite `timeout_seconds` budget.

Do not present an implementation-only change as complete when a test can express its contract.
For media or GPU work, include an executable fixture or integration test covering the actual
boundary, not only a unit test of helper math.

The dedicated test role is `.agents/test-implementer.md`. Its quality gate also requires:

- graph tests to assert resources, shader identity, parameters, workgroups, and metadata rather
  than only pass count or output identity;
- backend tests to compare readback with an independent CPU reference on a partial-workgroup or
  1x1 input and to report environmental skips separately from passes;
- facade integration tests to import only `fluxen`;
- IO tests to assert pixels, ordering, rate/timestamps, and artifacts through a real round trip;
- deterministic fixtures, explicit tolerances, contextual failure messages, and no duplicated
  implementation logic in expected values;
- removal of a test only with a written reason and surviving stronger coverage.

If `MOTIONFORGE_REQUIRE_GPU=1` is set, GPU availability is a mandatory quality gate. A normal
developer run may remain hardware-tolerant, but a green required-resource run must not hide a GPU
skip.

## Numerical correctness register

`docs/numerical-validation.md` is the canonical register for numerical behavior and evidence. Every
agent changing numerical code, shaders, scientific operators, formats, reductions, thresholds, or
boundary rules must update the affected row; untested devices remain unverified. Discrete outputs
are exact by default, and floating-point tolerances are operation-specific, justified, and never a
global epsilon. `.agents/agent-workflow.md` defines the per-role review sequence; the verifier blocks
stale evidence or claims broader than tested configurations.

Fluxen is published on crates.io and remains pre-1.0. Public API compatibility
is not a constraint: breaking changes are allowed when they materially simplify the architecture
or remove an obsolete compatibility layer. Each breaking change still requires an audit entry,
updated facade tests, and an explicit migration note. The repository's canonical implementation
workflow uses Sapling (`sl`) for status, history, commits, and pushes. Do not commit or push unless
the user explicitly requests it.

## Commit policy

Every explicitly authorized commit uses this subject format:

```text
<type>(<scope-or-#issue>): <short imperative description>
```

Use a lowercase type from `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `ci`,
`chore`, or `revert`. Use exactly one value in parentheses: a concise lowercase scope when no
tracker issue is assigned (for example, `object-marker`), or the issue number prefixed with `#`
when one is assigned (for example, `#1234`). Never invent an issue number or combine scope and
issue in the same parentheses. Keep the imperative subject concise (72 characters maximum) and
omit the final period.

Every commit must include a detailed body, even when the reason seems obvious. Use these headings:

```text
Context: <problem or goal and why it matters>

Changes: <behavior and design changes included in this commit>

Validation:
- <exact command and result>
- <skipped gate and concrete reason, if applicable>

Risks: <remaining limitation or "None known">

References: <issue, audit, ADR, or relevant path; use "None" when absent>
```

Examples:

```text
fix(object-marker): preserve typed cancellation errors
perf(#1234): avoid a duplicate mask pass
```

For performance commits, `Validation` must include the workload, paired baseline/candidate
latencies, sample method, output parity, and relevant resource counters; label pilots as exploratory.
Split unrelated concerns into separate logical commits. Use Sapling and pass the complete message
through `sl commit -l <message-file>` so the required body is preserved. This policy does not grant
commit or push authorization; the user must still explicitly request those operations.

The canonical application-facing import paths are the namespaces in `fluxen`: use
`prelude` for common pipeline types, `algorithms` for reusable algorithms and shader sources,
`effects` for graph effects, `gpu` for neutral execution contracts, `color` for color management,
and feature-gated `io`/`wgpu`/`metal` for transport and concrete backends. The historical flat
re-exports are a pre-1.0 compatibility layer. Examples and CLI code must depend only on the
`fluxen` facade and should use these namespaces in new code.

## Scope-specific contracts

- For public APIs, graph composition, visual effects or examples, read
  [public and visual contracts](.agents/public-contracts.md).
- For T2/T3, architecture, cross-crate, security, GPU, IO, numerical, temporal,
  performance or release work, read the [detailed delivery policy](.agents/delivery-policy.md).
- For solo T0/T1, use the selection matrix above and a concise inline record. Use the detailed
  policy only for the relevant risks. User instructions always take precedence.
