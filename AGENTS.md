# MotionForge agent map

This repository is a Rust workspace for backend-agnostic temporal GPU image processing.

Before changing code, read:

1. `.planning/status.md`, when present, for the active slice and blockers;
2. `docs/architecture.md` for crate boundaries and performance invariants;
3. `.agents/agent-workflow.md` for the shared repository workflow;
4. the relevant role file in `.agents/`.

Because the `.planning/` status file is local-only, it may not exist in a fresh checkout. In that case, use the
roadmap and repository state for current work, and follow the delivery rules in this file and the
relevant `.agents/` role.

Use targeted search with `rg` and file discovery with `fd`; inspect structure with `tree`.
Keep changes small and aligned with the active slice. Neutral crates must not depend on a
concrete GPU backend. Effects must not submit GPU work independently of the executor.

## Select a GSD pipeline

Choose by the requested outcome before research. Read the selected route, its coordinator
instructions, and the [common GSD stages](.agents/pipelines/README.md). Complete research,
planning, and plan check before implementation.

| Outcome | Route |
| --- | --- |
| Restore expected behavior, including a performance regression | [Bug fix](.agents/pipelines/bugfix/workflow.md) |
| Improve speed, memory use, or throughput while preserving behavior | [Optimization](.agents/pipelines/optimization/workflow.md) |
| Add or intentionally change behavior | [Feature](.agents/pipelines/feature/workflow.md) |
| Investigate, document, maintain, or refactor while preserving behavior | [General](.agents/pipelines/general/workflow.md) |

For mixed work, split independently testable outcomes and run their routes in dependency
order. Use bug fix for changes needed to restore the existing contract. Recheck the route
when evidence changes the scope. Keep each route's records in the original checkout under
`.planning/<task-key>/<pipeline>/`.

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

## Documentation ownership

- Keep reusable agent workflow and role instructions in `.agents/`; these files are versioned and shared with the repository.
- Keep stable project documentation in `docs/`: user-facing API and usage contracts, architecture,
  supported behavior, developer guidance, and a current roadmap.
- Keep AI/agent working material in ignored `.planning/`: briefs, temporary plans, status logs, audit
  trails, research notes, raw benchmark output, and handoff reports. Never add temporary reports to
  `docs/` or link stable documentation to a file under `.planning/`.
- Before and after a change, review the relevant stable docs. Update them when the implementation
  changes a documented contract or makes a claim stale; only document behavior supported by code
  and verification evidence. Agents should actively identify and correct documentation drift.

## Public crate boundary

`motionforge` is the only public MotionForge library crate. `motionforge-core`,
`motionforge-algorithms`, `motionforge-fx`, `motionforge-gpu`, `motionforge-wgpu`, and
`motionforge-io` are implementation crates behind that facade. Application-facing crates such as
`motionforge-cli`, examples, integration fixtures, and documentation snippets must depend on and
import MotionForge APIs only from `motionforge` (apart from unrelated third-party dependencies
such as `clap`).

The facade may re-export implementation types with `pub use`, including namespaced advanced
surfaces such as `motionforge::graph` and `motionforge::wgpu`. Moving an implementation to a
different internal crate must not require changing application imports. Add or update a public
facade test when exposing a new application-facing capability. Do not add direct internal-crate
dependencies to consumers to avoid a re-export.

## Test-first quality gate

Every behavior change follows test-first development:

1. Add or update a focused failing test, acceptance test, or reproducible fixture before editing
   production implementation.
2. Run that test and record the failure when the environment allows it.
3. Implement the smallest change that makes the test pass.
4. Run the focused test batch once after the coherent implementation batch, then each applicable
   broad integration/workspace gate once after integration. Do not rerun whole suites after each
   edit. After a gate fails, make a relevant correction and rerun only that failed gate and directly
   affected checks; record every attempt and outcome.

Every test, build, lint, example, benchmark, and verifier command must have a finite wall-clock
timeout. Use `scripts/run_with_timeout.py --timeout-seconds <seconds> -- <command>` or a Make target
that invokes it. A timeout is a failed gate (exit 124), never a pass or environmental skip. Stop the
timed-out process group and preserve the exact command, timeout, elapsed time, and outcome in task
evidence. Run Cargo/GPU gates sequentially to avoid lock and device contention; the `ci` Make target
enforces this ordering. Gate entries in task contracts declare a whitespace-free `batch_id` and a
positive finite `timeout_seconds` budget.

Do not present an implementation-only change as complete when a test can express its contract.
For media or GPU work, include an executable fixture or integration test covering the actual
boundary, not only a unit test of helper math.

The dedicated test role is `.agents/test-implementer.md`. Its quality gate also requires:

- graph tests to assert resources, shader identity, parameters, workgroups, and metadata rather
  than only pass count or output identity;
- backend tests to compare readback with an independent CPU reference on a partial-workgroup or
  1x1 input and to report environmental skips separately from passes;
- facade integration tests to import only `motionforge`;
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

The repository is pre-1.0 and has no published MotionForge release yet. Public API compatibility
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

The canonical application-facing import paths are the namespaces in `motionforge`: use
`prelude` for common pipeline types, `algorithms` for reusable algorithms and shader sources,
`effects` for graph effects, `gpu` for neutral execution contracts, `color` for color management,
and feature-gated `io`/`wgpu`/`metal` for transport and concrete backends. The historical flat
re-exports are a pre-1.0 compatibility layer. Examples and CLI code must depend only on the
`motionforge` facade and should use these namespaces in new code.

## Canonical API contract for agents

All new public API work must preserve the graph-first application model:

1. `motionforge::graph::RenderGraph` is the single composition API for sequential, branching,
   multi-input, multi-output, external, compositing, tensor, temporal, and custom operations.
   Graph nodes declare work; they never submit it themselves.
2. `RenderPlan` is the immutable compiled representation. `GraphSession` is the high-level
   execution/session facade for owned frames, streaming, batching, readback, and temporal state.
   Backend-specific `Executor` APIs remain advanced escape hatches.

The following routing is mandatory:

- A unary `EffectNode` is attached to a graph through the graph's unary adapter/helper. A linear
  chain is a graph segment, not a separate public execution model. Do not add another composition
  API alongside `RenderGraph`.
- Blending and layer compositing use `motionforge::graph::BlendNode` because they consume
  independent resources. Do not introduce one effect type per blend mode or hide a second input
  inside a unary effect.
- ONNX is a graph operation. Use the optional `motionforge::inference::OnnxModel` builder and
  attach named tensor inputs/outputs to `RenderGraph`. Do not add `InferenceEffect`, expose
  `ort` types, or make ONNX a special case in `EffectChain`.
- A custom portable effect implements the public `motionforge::effects::EffectNode` contract or
  uses `ShaderEffect` with declared shader resources. A custom execution/runtime integration uses
  a graph `Executor` only when it actually owns a different scheduling/backend boundary.
- `motionforge::advanced` is for backend, decoder, transport, and custom-runtime integrations;
  it is not a normal application entry point. `motionforge::gpu` is a transitional compatibility
  namespace; new examples and documentation use `motionforge::graph`.

API design rules:

- Every application-facing type, trait bound, error, and example import must be reachable from
  `motionforge`; implementation crate paths may be re-exported by the facade but must not leak
  into consumer manifests or public signatures.
- Add new names under the narrowest semantic namespace (`graph`, `effects`,
  `algorithms`, `color`, `io`, `inference`, or `scientific`). Do not add new root-level flat
  re-exports except when preserving an existing pre-1.0 path is explicitly useful.
- Prefer typed descriptors, typed errors, and explicit ownership/format/metadata contracts over
  `Box<dyn Error>`, opaque string errors, backend enums, or unvalidated byte slices.
- Keep `Frame` as the temporal envelope and keep payload-specific models behind explicit types
  such as `ImageBuffer`, `FramePayload`, `ImageDocument`, tensors, or volumes. Do not add
  media-format-specific optional fields to `Frame` merely to avoid designing a payload boundary.
- Neutral graph and algorithm APIs must not depend on wgpu, Metal, FFmpeg, ONNX Runtime, or
  platform handles. Backend/provider interop belongs behind feature-gated adapters and must state
  copy, synchronization, lifetime, and fallback behavior explicitly.
- Before adding an API, search for an existing graph node, resource, or session operation. If the
  operation does not fit the graph model, write an architecture decision explaining why it is a
  new resource, node, executor, or host integration rather than adding a second composition API.
- Public API changes require a facade integration test, updated `docs/public-api.md`, and an
  example when the behavior is visual, media-related, or user-facing. Breaking pre-1.0 cleanup
  is allowed only with a migration note and audit evidence.

### Public capability integration gate

For every new or materially changed application-facing behavior, the brief and architecture
decision must name its primary integration boundary and cite the existing API it extends or explain
why a new boundary is needed. Classify the behavior, not every supporting type:

- `RenderGraph`: composable processing, represented by graph operations/nodes and the resources
  they consume or produce;
- `GraphSession`: execution and lifecycle over a graph, such as upload, streaming, batching,
  readback, cancellation, or temporal state;
- domain/facade support: builders, descriptors, configuration, results, errors, or utilities that
  support a graph or session capability;
- host/advanced adapter: external IO, provider, decoder, transport, or custom-runtime integration
  whose contract is outside graph composition.

If a capability performs processing that users are expected to compose with other operations, it
must declare its inputs, outputs, and dependencies through `RenderGraph` so the behavior appears in
the compiled plan. A `GraphSession` convenience may manage execution or bounded streaming of that
graph, but must not hide an independent composition model. For behavior intentionally outside graph
composition, record why graph composition is not part of its contract, place it in the appropriate
semantic facade namespace, and define ownership, copy, synchronization, lifetime, error, and
fallback behavior where applicable. This exception does not by itself justify placing ordinary
domain APIs under `advanced`.

The verifier rejects a public capability without this boundary decision. For graph-composable
behavior, require a facade-level contract that wires the capability with at least one other graph
operation and asserts resource identity/types, dependencies, parameters, and observable output or
metadata as applicable. For a session behavior that wraps graph work, verify it manages a
`RenderGraph` without creating another composition API. If a specialized session owns non-graph
processing, verify the concrete rationale and its bounded contract. For host/advanced adapters,
verify the documented boundary and its ownership/error/fallback contract; do not demand a fake
graph node for a descriptor, error, decoder, or other non-composable support type.

All repository content is English-only. Chat communication may use the user's language.

## Example behavior quality gate

Every visual effect exposed by the public facade must have a runnable example with effect-specific
input and output fixtures. A graph-construction-only example is insufficient for a visual effect.
The example must import MotionForge APIs only from `motionforge`, use an observable input, write
output artifacts into its own directory, document intentional exceptions, and be covered by the
example verifier run through `make examples-quality`.

The verifier must compare decoded pixels from input and output. A successful process exit or a
different file hash is not evidence that a shader is correct. Each case needs a semantic assertion,
such as grayscale output, channel preservation, inversion, first-frame identity, or measured
luminance/energy change. Adding a visual effect without its example specification and behavior
assertion is a quality-gate failure.

Generated outputs may remain ignored by Git, but the command that recreates them and the checks
that validate them must stay in the repository. A verifier failure must not be weakened into a
pass-only graph test.

## Visual oracle review

Automated pixel checks do not replace visual inspection for image and video effects. Before
accepting a visual effect change, inspect representative input/output frames with the image viewer
available to the agent. Compare composition, edge behavior, color, contrast, texture, temporal
consistency, halos, ringing, banding, clipping, seams, and unexpected blur. Inspect at least one
representative frame for every changed visual effect; inspect both an ordinary frame and an edge
case when the effect has borders, history, HDR, masks, or multiple sources.

Record the visual oracle result in the handoff or review report. A visual review is evidence of
what was observed, not a replacement for CPU references, GPU tests, or the example quality gate.

## Task contract and risk tier

The coordinator creates a machine-readable contract at
`.planning/<task-key>/<pipeline>/task.json` from `.agents/task-contract.template.json` before
delegating work. The coordinator owns this file; delegated agents return evidence in scoped handoffs,
and the coordinator integrates it to avoid concurrent edits. The contract is the index for goal,
non-goals, scope, acceptance criteria, risk flags, required gates, and evidence. It does not replace
detailed plans, research reports, benchmark logs, visual reports, or role handoffs.

Before assigning, returning, accepting, or resuming delegated work, follow the
[agent handoff protocol](.agents/skills/agent-handoffs/SKILL.md). Pair each role report with
`handoff.json`; the coordinator reviews the evidence and records accepted handoffs in
the task audit's `INDEX.json` before dependent work starts.

Use the risk tiers defined in `.agents/agent-workflow.md`; choose the highest applicable tier and
escalate when scope expands. Tiers scale coordination effort, never correctness: they do not waive
test-first development or any applicable facade, numerical, GPU, example, IO, visual, or performance
gate. Run `make workflow-contract-check CONTRACT=.planning/<task-key>/<pipeline>/task.json` to check
contract structure, required gates, status/reason fields, local evidence paths, and numerical
register source links. The validator
cannot prove a command ran or judge oracle independence, visual quality, or performance fairness;
the verifier must review those claims. Fresh checkouts without local `.planning/` records are valid;
create a task contract when work starts.

## Strict delivery pipeline

Apply the following MotionForge delivery requirements within the selected GSD route. Every
non-trivial task follows them at the depth selected by its risk
tier. A task is not complete because the code compiles or because one implementer reports success.
The coordinator owns the handoffs and
must keep the evidence trail in the route directory when the task changes behavior,
architecture, shaders, media IO, or public API.

```text
brief
  → repository analysis
  → challenger + test analyst
  → architect decision and implementation plan
  → user summary/checkpoint
  → failing contract test or fixture
  → scoped implementer(s)
  → integration
  → verifier
  → example quality gate
  → visual oracle
  → final report and status update
```

### 1. Intake and analysis

Before proposing code changes, the coordinator must:

- read `.planning/status.md` when present and `.agents/agent-workflow.md`, plus
  `docs/architecture.md`, the relevant role files, and the current roadmap slice;
- inspect the repository with `tree`, `fd`, and targeted `rg` searches;
- write a concise brief containing the goal, non-goals, affected public contracts, risks, and
  acceptance criteria;
- create/update the task contract from `.agents/task-contract.template.json`, classify its risk tier,
  and run the contract validator before delegating; the contract is the canonical brief/index, not a
  replacement for specialized evidence reports;
- for each new or materially changed application-facing behavior, add its primary integration
  boundary (`RenderGraph`, `GraphSession`, domain/facade support, or host/advanced adapter), the
  composition scenario if applicable, and the concrete reason for any non-graph behavior;
- classify the task as API, architecture, algorithm/shader, effect, IO/CLI, performance, test,
  documentation, or maintenance work.

The analysis pass may use an economical model. It should produce evidence, code references,
dependency impact, candidate tests, and questions rather than making irreversible architectural
decisions. Cheap parallel analysis is encouraged when file scopes do not overlap.

For T0/T1 tasks, omit only pipeline stages that the classification makes inapplicable and record
that decision in the contract. T2/T3 tasks use the full pipeline and every applicable quality gate.
If the classification or risk flags change, update and revalidate the contract before continuing.

For non-trivial work, the coordinator should delegate at least one useful independent role pass
when agent capacity is available, then integrate and verify the result. Prefer parallel read-only
analysis, challenge, and test design when their scopes are disjoint. A simple one-step task may stay
single-agent; inability to delegate must be stated rather than implying agents were used.

For every algorithmic or performance task, the analyst identifies the measured local hotspot,
workload, baseline, and phase share, then produces a ranked opportunity slate. Reuse evidence in
the active audit across iterations. A local kernel/constant-factor candidate does not trigger a new
literature search. For a new algorithmic mechanism, the researcher performs a targeted primary-
source screen before the cheap local falsifier; complete the full multi-route, version-checked,
citation-aware research protocol only when the candidate survives, the user asks for literature
coverage, or the implementation choice depends on a literature claim. A screen must never be
presented as literature-complete research. Keep paper-reported results separate from local
measurements; literature findings only produce candidates with a local correctness oracle,
regression workload, and falsification benchmark. Never substitute remembered claims or search
snippets.

For deep research, inspect live tool availability, query available broad-search routes, distinguish
underlying indexes, resolve publication/version separately from discovery, and open publisher or
legitimate repository full text before detailed claims. Record exact queries, URLs, evidence
locations, exclusions, tool availability, and failures in
`.agents/performance-research-report-template.md`. Search mechanism synonyms, measured cost,
target scale/topology, and counterevidence; verify source versions and inspect citations for leading
sources. Missing routes or texts remain explicit limitations, not inferred successes.

For every optimization task, the analyst produces or updates a ranked opportunity slate before the
architect selects implementation work; involve the researcher when the slate contains a new
algorithmic mechanism or decision-relevant literature question. Prioritize lower algorithmic work bounds and
removing dominant passes, iterations, synchronization, transfers, or materialization; consider
local kernel and constant-factor tuning after higher-ceiling candidates have been tested, shown
inapplicable, implemented, or blocked by a recorded contract. Each candidate names its measured
target phase/workload, Amdahl-bounded end-to-end ceiling, expected work or traffic removed,
confidence, cost, semantic risk, and cheapest falsification experiment. The challenger reviews the
ordering, the architect selects from it, implementers stay within the selected candidate, and the
verifier checks full-path evidence and dispositions of larger candidates. Do not infer a bottleneck
without measurement or claim a qualitative performance jump without balanced local evidence.

### External performance parity gate

For every public effect or processing capability, maintain a direct performance comparison against
exactly one selected external library implementation: OpenCV or Halide. Choose the comparator whose
available API or implementation can most closely match the capability's semantics and workload;
record the selection and rationale in the benchmark documentation. Do not require both libraries
for one capability. If neither has a matching operation, implement the same algorithm and contract
within one selected library when practical, or record the closest valid comparator and its semantic
limits. Do not present a non-equivalent operation as parity.

The benchmark is a quality gate, not optional supporting evidence. New or materially changed public
capabilities need a reproducible comparator benchmark before acceptance. Expand coverage for existing
capabilities as benchmark work proceeds, and do not claim library-wide competitiveness until that
coverage exists. Use speed-oriented, production-realistic configurations for MotionForge and the
selected comparator: optimized release builds, the best supported execution backend for the target
machine, and documented performance options. A conservative/default comparator configuration is
not a fair baseline. Preserve semantic/output parity and report setup/compilation separately from
steady-state execution; include transfers and session/runtime costs that belong to the user-facing
path. MotionForge's documented production defaults and presets should target execution speed while
preserving the declared output-quality contract; slower quality-oriented choices must be explicit
and their trade-offs documented.

First meet performance parity: under matched conditions, MotionForge must not be materially slower
than the selected implementation, using a predeclared noise/materiality threshold and balanced
end-to-end measurements. A rejection pilot cannot close this gate. If MotionForge is slower, the
performance gate remains open and the opportunity
slate must prioritize the gap. Once parity is met, investigate credible candidates for significant
acceleration in ranked order; do not stop at a small kernel win while a larger end-to-end opportunity
remains plausible. Report exact output/quality parity, hardware, versions, build and backend options,
workload, samples, latency distribution, and relevant copies/resources. Never infer performance
parity from literature results or unrelated benchmark suites.

### 2. Challenge and test design

Before implementation, run the relevant roles from `.agents/`:

- `challenger` attacks abstraction overhead, synchronization, copies, lifetimes, backend leakage,
  precision/color semantics, API evolution, and scope creep;
- `test-implementer` defines the observable contract, test classification, independent reference,
  fixtures, tolerances, environmental prerequisites, and artifact checks;
- an analyst pass inspects existing code, tests, examples, benchmarks, and likely regressions.

The challenger and test analyst must report concrete findings with severity, evidence, a smallest
correction, and a falsifying test. They do not silently edit production code.

For a continuing performance campaign, bundle these disjoint read-only reviews against one brief
and return one decision packet rather than repeating sequential summaries. Use the cheapest exact
falsifier first: by default, one warmup plus three counterbalanced release pairs for a GPU candidate.
This pilot can reject but cannot prove a production win. Freeze parity, resource checks, and a
material-gain threshold before running it.

### 3. Architecture decision and user checkpoint

The `architect` reconciles the brief, analysis, challenge, and test plan into an implementation
plan. The plan must identify crate ownership, public API changes, resource/lifetime rules,
performance invariants, migration risks, files or modules to touch, and the exact verification
commands. For every public behavior, the plan must record its integration boundary and, when it is
composable, how applications attach and combine it in `RenderGraph`. A non-graph boundary needs a
specific rationale and typed ownership/error/fallback contract where applicable. Architecture
decisions belong in an ADR or the relevant architecture document.

In normal mode, show the user a concise summary of the findings, chosen design, alternatives
rejected, implementation phases, and quality gates before production implementation begins.

In autonomous mode, do not pause for approval: the coordinator selects the smallest design that
meets the contract, records the same summary and decision in the audit trail, and proceeds. A
materially better architecture may be implemented immediately when it reduces coupling, prevents
backend leakage, removes duplicated behavior, or makes the stated contract testable. Keep that
refactor within the task boundary and explicitly report it; do not use autonomy as permission for
unrelated cleanup or speculative frameworks.

### 4. Test-first implementation

The test role adds or updates a focused failing contract test, integration test, deterministic
fixture, or reproducible benchmark before production implementation whenever the behavior is
testable. Run it and preserve the failure evidence when the environment allows it. Then route the
implementation to the smallest owning role:

- `core-implementer` for neutral contracts and graph/resource semantics;
- `wgpu-implementer` for the wgpu executor, pooling, caching, readback, and GPU validation;
- `algorithm-implementer` for algorithms and WGSL;
- the effects implementer for temporal/effect state;
- the IO/CLI implementer for decode, encode, streaming, and composition.

Implementers must not widen the public boundary, add runtime backend dispatch, or submit GPU work
from an effect without an explicit architecture decision. Parallel implementation is allowed only
after contracts are written and file scopes are disjoint.

Do not spend the full verification budget on a candidate that fails its cheap falsifier. For a
surviving candidate, run focused correctness/lint/backend gates during implementation, the balanced
release matrix after the code is stable, and broad workspace/example/oracle gates once after
integration. The final handoff still reports every applicable verification layer; this staged order
removes duplicate runs rather than waiving required evidence.

### 5. Required verification layers

The coordinator must run every applicable layer and report `passed`, `failed`, or `skipped with
reason` for each:

1. formatting and linting (`cargo fmt --check`, workspace clippy with warnings denied);
2. focused unit and contract tests;
3. public-facade integration tests importing only `motionforge`;
4. graph/resource/shader metadata tests, including parameters and workgroups;
5. backend execution tests against an independent CPU reference, including a non-aligned or tiny
   input where applicable;
6. IO/media round-trip tests checking pixels, ordering, timestamps/rate, and artifacts;
7. temporal, streaming, and state-reset tests when history or frame sequencing is involved;
8. performance or allocation evidence for a claimed optimization;
9. `make examples-quality` for every affected visual effect;
10. the visual oracle review described below.

Environmental skips must never be presented as passes. If `MOTIONFORGE_REQUIRE_GPU=1` is set,
GPU execution is mandatory. FFmpeg, adapter, platform, and codec prerequisites must be named.

### 6. Example and oracle requirement

Every new or materially changed visual effect gets an example under `examples/<effect>/` with
effect-appropriate input fixtures, generated output policy, public `motionforge` imports only,
and a semantic verifier rule in `examples/verify.rs`. Effects may share a composed example only
when the composition still makes each effect's behavior observable and independently checkable.

After the automated example gate passes, invoke the `motionforge-visual-oracle` skill. Inspect
representative input/output images with the image viewer; inspect neighboring frames for temporal
effects. Check documented behavior, composition, edges, color/alpha, contrast, texture, clipping,
halos, ringing, banding, seams, isolated pixels, accidental blur/sharpening, and source/mask
placement. Distinguish fixture artifacts from newly introduced artifacts.

The visual review must record paths and concrete observations in the implementation or audit
report. If it finds a defect, add a deterministic assertion when possible, return to the owning
implementer, and rerun the affected pipeline. A changed hash, successful decode, or process exit
is never sufficient evidence of visual correctness.

### 7. Completion and handoff

The final report must include the goal, implementation summary, architectural changes, files
changed, tests and commands with results, environmental skips, visual-oracle evidence, performance
notes, remaining risks, and the next roadmap update. Update stable documentation in `docs/` when
behavior, API contracts, architecture, examples, or performance claims change. Keep the local working status in `.planning/status.md`; update
`docs/roadmap.md` or an ADR when the active slice or an architectural invariant changes.

Do not commit or push unless the user explicitly asks. A clean handoff means the verifier and
visual oracle have passed, or every blocker is explicitly documented with its reproduction and
the exact decision required to continue.

### 8. Autonomous completion discipline

Autonomous mode means closing the selected slice completely, not stopping after a plausible
implementation or a green compile. Every delegated task must end in one of two states:

- `complete`: the bounded contract is implemented, exercised by focused and integration tests,
  documented, and verified through the applicable example and oracle gates;
- `blocked`: the same externally reproducible blocker remains after at least three independent
  attempts, with the exact command, prerequisite, and typed runtime boundary recorded.

An agent must never hand off a stub, placeholder, silent fallback, unbounded `TODO`, ignored test,
or capability flag without executable proof or an explicit typed unsupported result. “Compiles”,
synthetic certificates, metadata, and “ready for later” API shapes are not completion evidence.
If the requested scope is too broad, reduce it to a smaller complete slice and update the plan;
do not leave a half-integrated feature.

Every handoff must name changed files, tests added before implementation, commands and results,
artifact/example evidence, performance or copy evidence when relevant, and the exact unresolved
boundary. The coordinator reviews the diff and reruns the gates; agent prose is not evidence by
itself. Parallel agents must have disjoint write scopes, followed by a fresh integrated workspace
verification pass.

For hardware-dependent work, implement the strongest executable backend-neutral contract first,
then add a real provider/backend proof when the required device and runtime exist. Never replace
missing proof with a fake provider, synthetic allocation identity, or a renamed host copy. A
hardware blocker is acceptable only when fallback behavior is typed, observable, tested, and
documented with a reproducible capability probe.

### Model-cost policy

Use the least expensive model that can produce reliable evidence for the stage:

- `gpt-6-luna` is the default economical model for repository inventory, targeted code search,
  test classification, fixture inspection, documentation consistency, and independent first-pass
  challenge;
- `gpt-6.1-terra` is the default strong model for architecture synthesis, public API changes,
  shader/resource lifetime decisions, performance trade-offs, conflict resolution, and final
  verification judgment.

Model tier never changes the quality gate. A cheap analysis is input to a stronger synthesis, not
a substitute for tests, independent references, executable examples, or visual inspection.
