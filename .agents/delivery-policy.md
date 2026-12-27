# Detailed delivery policy

## Task contract and risk tier

For T2/T3, isolated worktrees, resumable multi-stage work, or when explicitly requested, the
coordinator creates `.planning/<task-key>/<pipeline>/task.json` from
`.agents/task-contract.template.json` before delegating work. T0/T1 work may use a concise
inline or single-file record instead, including when delegated. The coordinator owns any formal
contract; delegated agents return evidence in scoped handoffs, and the coordinator integrates it
to avoid concurrent edits. The contract is the index for goal,
non-goals, scope, acceptance criteria, risk flags, required gates, and evidence. It does not replace
detailed plans, research reports, benchmark logs, visual reports, or role handoffs.

Follow the [agent handoff protocol](skills/agent-handoffs/SKILL.md) for delegated work.
For lightweight T0/T1 shared-checkout work, a concise result with ownership, evidence and
remaining risks is enough; formal report, JSON and indexed handoff are for T2/T3, isolated
worktrees and resumable multi-stage work.

Use the risk tiers defined in `.agents/agent-workflow.md`; choose the highest applicable tier and
escalate when scope expands. Tiers scale coordination effort, never correctness: they do not waive
test-first development or any applicable facade, numerical, GPU, example, IO, visual, or performance
gate. Run `make workflow-contract-check CONTRACT=.planning/<task-key>/<pipeline>/task.json` to check
contract structure, required gates, status/reason fields, local evidence paths, and numerical
register source links. The validator
cannot prove a command ran or judge oracle independence, visual quality, or performance fairness;
the verifier must review those claims. Fresh checkouts without local `.planning/` records are valid;
create a formal task contract only when the formal path above applies.

## Strict delivery pipeline

Apply the following MotionForge delivery requirements within the selected GSD route. Every
non-trivial task follows them at the depth selected by its risk
tier. A task is not complete because the code compiles or because one implementer reports success.
The coordinator owns handoffs. Keep a formal route evidence trail for T2/T3 or resumable work;
T1 changes may use a concise inline or single-file record.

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
- classify risk; for formal work create/update the task contract from `.agents/task-contract.template.json`
  and validate it before delegating. The contract indexes specialized evidence but does not replace it;
- for each new or materially changed application-facing behavior, add its primary integration
  boundary (`RenderGraph`, `GraphSession`, domain/facade support, or host/advanced adapter), the
  composition scenario if applicable, and the concrete reason for any non-graph behavior;
- classify the task as API, architecture, algorithm/shader, effect, IO/CLI, performance, test,
  documentation, or maintenance work.

The analysis pass may use an economical model. It should produce evidence, code references,
dependency impact, candidate tests, and questions rather than making irreversible architectural
decisions. Cheap parallel analysis is encouraged when file scopes do not overlap.

T0/T1 tasks may combine analysis, plan and verification in one concise record and may stay
single-agent. T2/T3 tasks use the full pipeline and every applicable quality gate. If risk flags
change, update the formal contract and revalidate it. Delegate only when it is useful or the user
requests it; parallel read-only reviews can share a brief. Keep write scopes disjoint.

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

For each new or materially changed public processing capability, maintain a direct performance
comparison against exactly one selected external library implementation: OpenCV or Halide.
Documentation, packaging and behavior-preserving refactors do not by themselves trigger a new
comparator benchmark; retain existing coverage and investigate performance regressions separately. Choose the comparator whose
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

Before T2/T3 implementation, cover the relevant roles from `.agents/`. A single independent
read-only pass may combine analysis, challenge and test design when its scope is clear; do not
spawn separate agents solely to satisfy role labels:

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
surviving candidate, run focused correctness/lint/backend gates during implementation and the
balanced release matrix after the code is stable. Select broad workspace checks based on scope or
release; run applicable affected example/oracle checks once after integration. The final handoff still reports every applicable verification layer; this staged order
removes duplicate runs rather than waiving required evidence.

### 5. Required verification layers

The coordinator must run every applicable layer and report `passed`, `failed`, or `skipped with
reason` for each:

1. formatting and linting appropriate to changed files and scope; workspace clippy when warranted;
2. focused unit and contract tests;
3. public-facade integration tests importing only `fluxen`;
4. graph/resource/shader metadata tests, including parameters and workgroups;
5. backend execution tests against an independent CPU reference, including a non-aligned or tiny
   input where applicable;
6. IO/media round-trip tests checking pixels, ordering, timestamps/rate, and artifacts;
7. temporal, streaming, and state-reset tests when history or frame sequencing is involved;
8. performance or allocation evidence for a claimed optimization;
9. semantic example verification for affected visual effects; run the full `make examples-quality`
   for a release or when shared example infrastructure or broad visual changes warrant it;
10. the visual oracle review described below.

Environmental skips must never be presented as passes. If `MOTIONFORGE_REQUIRE_GPU=1` is set,
GPU execution is mandatory. FFmpeg, adapter, platform, and codec prerequisites must be named.

### 6. Example and oracle requirement

Every new or materially changed visual effect gets an example under `examples/<effect>/` with
effect-appropriate input fixtures, generated output policy, public `fluxen` imports only,
and a semantic verifier rule in `examples/verify.rs`. Effects may share a composed example only
when the composition still makes each effect's behavior observable and independently checkable.

For a new or changed visual effect, after its applicable automated example check passes, invoke
the `motionforge-visual-oracle` skill. Inspect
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

Do not commit or push unless the user explicitly asks. A clean handoff means applicable checks
passed; a missing required resource or failed check is reported as a limitation or blocker, never
as a pass. The visual oracle is applicable only to changed visual behavior.

### 8. Autonomous completion discipline

Autonomous mode means completing the selected slice, not stopping after a plausible
implementation or a green compile. For a behavior-changing implementation, use these outcomes:

- `complete`: the bounded contract is implemented, exercised by focused and integration tests,
  documented, and verified through the applicable example and oracle gates;
- `blocked`: an external prerequisite or reproducible failure prevents further meaningful work;
  record the exact command and prerequisite. Do not repeat a deterministic failure solely to reach
  an arbitrary attempt count.

Read-only investigation, review and documentation instead finish with answered/reviewed outcomes
and evidence appropriate to their scope; they do not require implementation or integration tests.

An agent must never hand off a stub, placeholder, silent fallback, unbounded `TODO`, ignored test,
or capability flag without executable proof or an explicit typed unsupported result. “Compiles”,
synthetic certificates, metadata, and “ready for later” API shapes are not completion evidence.
If the requested scope is too broad, reduce it to a smaller complete slice and update the plan;
do not leave a half-integrated feature.

Every handoff must name changed files, tests added before implementation, commands and results,
artifact/example evidence, performance or copy evidence when relevant, and the exact unresolved
boundary. The coordinator reviews the diff and verifies evidence for applicable gates on the
integrated inputs. Reuse an agent's verified check when relevant source, features, fixtures and
environment are unchanged; rerun only checks affected by later changes or corrected failures.
Parallel agents must have disjoint write scopes. A workspace-wide run is selected by actual scope
or release requirements, not automatically by delegation.

For hardware-dependent work, implement the strongest executable backend-neutral contract first,
then add a real provider/backend proof when the required device and runtime exist. Never replace
missing proof with a fake provider, synthetic allocation identity, or a renamed host copy. A
hardware blocker is acceptable only when fallback behavior is typed, observable, tested, and
documented with a reproducible capability probe.

### Model-cost policy

Use the fewest roles and the least expensive available model that can reliably do the work.
Prefer a focused task context and combine independent read-only questions when useful. Inherit
the host model when overrides are unavailable or inappropriate; do not require a second model
just to repeat a role. Escalate judgment for architecture, unsafe/FFI, numerical and security
risks. Model choice does not waive applicable tests or independent review.
