# MotionForge agent map

This repository is a Rust workspace for backend-agnostic temporal GPU image processing.

Before changing code, read:

1. `docs/status.md` for the active slice and blockers;
2. `docs/architecture.md` for crate boundaries and performance invariants;
3. `docs/agent-workflow.md` for role scopes and handoff evidence;
4. the relevant role file in `.agents/`.

Use targeted search with `rg` and file discovery with `fd`; inspect structure with `tree`.
Keep changes small and aligned with the active slice. Neutral crates must not depend on a
concrete GPU backend. Effects must not submit GPU work independently of the executor.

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
4. Run the focused test, formatting, and the relevant workspace test set before handoff.

Do not present an implementation-only change as complete when a test can express its contract.
For media or GPU work, include an executable fixture or integration test covering the actual
boundary, not only a unit test of helper math.

The repository's canonical implementation workflow uses Sapling (`sl`) for status, history,
commits, and pushes. Do not commit or push unless the user explicitly requests it.

All repository content is English-only. Chat communication may use the user's language.
